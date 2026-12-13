"""Native STT (/v1/audio/transcriptions) and streaming TTS (/v1/audio/speech) routes.

Runs against the isolated, non-evicting ``AudioRouter`` child worker so audio
inference overlaps cleanly with LLM generation in the parent process without
entering the LLM LRU cache or the process-wide LLM ``GenerationGate``.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import logging
import mimetypes
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from .audio_acoustics import analyze_wav_acoustics, finalize_acoustics_with_transcript
from .audio_models import (
    DEFAULT_TTS_STREAMING_INTERVAL_S,
    DEFAULT_VOICE_ALIASES,
    audio_info,
    audio_runtime_available,
    is_coreai_audio,
    qwen3_builtin_speakers,
    resolve_tts_voice,
    validate_voice_name,
)
from .audio_router import AudioRouter, AudioWorkerError
from .coreai_router import CoreAIRouter
from .audio_worker import decode_wav_bytes
from .capabilities import config_dict
from .observability import record_event
from .perf_collector import AudioEvent, get_perf_collector
from .providers.abort import AbortEvent
from .request_registry import get_request_registry, resolve_request_id, track_request
from .utils import _download_remote_media
from .schema.audio import (
    MAX_REF_AUDIO_BYTES,
    MAX_REF_TEXT_CHARS,
    MAX_STT_AUDIO_BYTES,
    AudioRefSource,
    SpeechRequest,
    TranscriptionAcoustics,
    TranscriptionPerformance,
    TranscriptionResponse,
    VoiceDeleteResponse,
    VoiceRegisterResponse,
)

logger = logging.getLogger(__name__)

audio_api_router = APIRouter(prefix="/v1/audio", tags=["Audio"])

_ALLOWED_WAV_MIMES = frozenset({
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
})


def get_audio_router(request: Request) -> AudioRouter:
    audio_router = getattr(request.app.state, "audio_router", None)
    if audio_router is None:
        audio_router = AudioRouter()
        request.app.state.audio_router = audio_router
    return audio_router


def get_coreai_router(request: Request) -> CoreAIRouter:
    coreai_router = getattr(request.app.state, "coreai_router", None)
    if coreai_router is None:
        coreai_router = CoreAIRouter()
        request.app.state.coreai_router = coreai_router
    return coreai_router


def _looks_like_wav(raw: bytes) -> bool:
    return len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"


def _resolve_ref_audio_bytes(source: AudioRefSource) -> tuple[bytes, str]:
    """Decode base64 or fetch HTTP(S) ref_audio bytes with strict byte caps.

    Never opens local filesystem paths.
    """
    try:
        if source.type == "base64":
            data = base64.b64decode(source.data or "", validate=True)
            mime = source.media_type or "audio/wav"
        else:
            data, fetched_type = _download_remote_media(
                source.url or "", max_bytes=MAX_REF_AUDIO_BYTES, label="ref_audio", timeout=30
            )
            mime = source.media_type or fetched_type or "audio/wav"
    except (ValueError, OSError, binascii.Error) as exc:
        raise ValueError(f"cannot read ref_audio: {exc}") from exc

    if not data:
        raise ValueError("ref_audio payload is empty")
    if len(data) > MAX_REF_AUDIO_BYTES:
        raise ValueError(
            f"ref_audio exceeds {MAX_REF_AUDIO_BYTES // (1024 * 1024)} MiB limit"
        )
    suffix = mimetypes.guess_extension(mime) or ".wav"
    return data, suffix


@audio_api_router.post(
    "/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcribe Audio (STT)",
    description=(
        "Transcribe an uploaded WAV clip using an MLX (`mlx-audio`) or Apple "
        "Neural Engine (`coreai-ane`) STT model running in an isolated, "
        "non-evicting child worker subprocess, alongside stateless physical "
        "WAV `acoustics` measurements."
    ),
)
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    language: Optional[str] = Form(default=None),
):
    router = request.app.state.router_instance
    model_config = router.app_config.get_model_config(model)
    if model_config is None:
        raise HTTPException(status_code=404, detail=f"Unknown STT model: {model!r}")

    cfg = config_dict(model_config.config)
    info = audio_info(model_config.provider, cfg)
    if info is None or info.get("kind") != "stt":
        raise HTTPException(status_code=400, detail=f"Model {model!r} does not support STT transcriptions")

    raw = await file.read(MAX_STT_AUDIO_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=422, detail="Uploaded audio file is empty")
    if len(raw) > MAX_STT_AUDIO_BYTES:
        raise HTTPException(
            status_code=422,
            detail=f"Uploaded audio exceeds {MAX_STT_AUDIO_BYTES // (1024 * 1024)} MiB limit",
        )
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type and content_type not in _ALLOWED_WAV_MIMES and not _looks_like_wav(raw):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported audio content type {content_type!r}; send audio/wav",
        )
    if not _looks_like_wav(raw):
        raise HTTPException(status_code=422, detail="Audio file must be a valid RIFF/WAVE clip")

    stt_router = get_coreai_router(request) if is_coreai_audio(info) else get_audio_router(request)
    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="stt")
    abort = AbortEvent()
    abort.set_abort_callback(lambda: stt_router.cancel_request_sync(request_id))

    model_path = str(Path(str(cfg["model_path"])).expanduser())
    started = time.perf_counter()
    logger.debug(
        "[AUDIO] STT start %s model=%s bytes=%d lang=%s",
        request_id, model, len(raw), language,
    )
    try:
        with track_request(request_id, abort):
            result, raw_acoustics = await asyncio.gather(
                stt_router.transcribe(
                    request_id=request_id,
                    model_id=model,
                    model_path=model_path,
                    wav_bytes=raw,
                    language=(language.strip() or None) if isinstance(language, str) else None,
                ),
                asyncio.to_thread(analyze_wav_acoustics, raw),
            )
    except AudioWorkerError as exc:
        err_ms = (time.perf_counter() - started) * 1000.0
        logger.warning(
            "[AUDIO] STT error %s model=%s status=%d (%.1fms): %s",
            request_id, model, exc.status_code, err_ms, exc.detail,
        )
        get_perf_collector().record_audio_event(AudioEvent(
            timestamp=time.time(),
            kind="stt",
            model=model,
            success=False,
            latency_ms=err_ms,
        ))
        record_event(
            "audio_error",
            tier="events",
            min_level="minimal",
            source="audio",
            fields={
                "request_id": request_id,
                "kind": "stt",
                "model": model,
                "status": exc.status_code,
                "latency_ms": round(err_ms, 2),
                "error": str(exc.detail)[:200],
            },
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    perf = result.get("performance") or {}
    timings = result.get("timings") or {}
    latency_ms = float(perf.get("latency_ms", (time.perf_counter() - started) * 1000.0))
    rtf = float(perf.get("rtf", 0.0))
    duration_s = float(result.get("duration_s", 0.0))
    memory_mb = float(result.get("memory_mb") or 0.0)
    logger.info(
        "[AUDIO] STT %s model=%s dur=%.2fs latency=%.1fms rtf=%.3f rss=%.0fMB",
        request_id, model, duration_s, latency_ms, rtf, memory_mb,
    )

    get_perf_collector().record_audio_event(AudioEvent(
        timestamp=time.time(),
        kind="stt",
        model=model,
        success=True,
        latency_ms=latency_ms,
        audio_duration_s=duration_s,
        rtf=rtf,
        memory_mb=memory_mb,
        was_streaming=False,
    ))
    record_event(
        "audio_stt",
        tier="metrics",
        min_level="minimal",
        source="audio",
        fields={
            "request_id": request_id,
            "model": model,
            "duration_s": duration_s,
            "latency_ms": latency_ms,
            "rtf": rtf,
            "memory_mb": memory_mb,
        },
    )
    record_event(
        "audio_trace",
        tier="events",
        min_level="debug",
        source="audio",
        fields={
            "request_id": request_id,
            "kind": "stt",
            "model": model,
            "wav_bytes": len(raw),
            "duration_s": duration_s,
            "latency_ms": latency_ms,
            "rtf": rtf,
            **{k: timings[k] for k in ("decode_ms", "lock_wait_ms", "resample_ms", "infer_ms") if k in timings},
        },
    )

    transcript_text = str(result.get("text", ""))
    final_acoustics = finalize_acoustics_with_transcript(
        raw_acoustics,
        transcript_text=transcript_text,
        duration_s=duration_s,
    )
    body = TranscriptionResponse(
        text=transcript_text,
        language=str(result.get("language", language or "en")),
        duration_s=duration_s,
        performance=TranscriptionPerformance(
            latency_ms=latency_ms,
            rtf=rtf,
            model=model,
        ),
        acoustics=(
            TranscriptionAcoustics(**final_acoustics)
            if final_acoustics is not None
            else None
        ),
    )
    return Response(
        content=body.model_dump_json(),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


def _normalize_request_prosody(
    raw_map: Optional[dict[str, float | int]],
    *,
    info: dict,
    model_id: str,
    field_name: str,
) -> Optional[dict[str, float]]:
    """Validate and canonicalize ``prosody`` / ``prosody_end`` against ``info['prosody_axes']``.

    Returns ``None`` when ``raw_map is None`` (field omitted) and ``{}`` when
    an explicit empty or all-zero dict was supplied (preserving neutral
    trajectory endpoints like ``prosody={"stern": 0.9}, prosody_end={}``).
    """
    if raw_map is None:
        return None
    if not info.get("supports_prosody"):
        raise HTTPException(
            status_code=422,
            detail=f"Model {model_id!r} does not support prosody axis steering",
        )
    offered_axes = list(info.get("prosody_axes") or [])
    axis_map = {a.lower(): a for a in offered_axes}
    normalized: dict[str, float] = {}
    for raw_axis, raw_weight in raw_map.items():
        canonical = axis_map.get(raw_axis.strip().lower())
        if canonical is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unknown {field_name} axis {raw_axis!r} on {model_id!r}. "
                    f"Available prosody_axes: {offered_axes}"
                ),
            )
        if canonical in normalized:
            raise HTTPException(
                status_code=422,
                detail=f"Duplicate {field_name} axis {canonical!r} in request",
            )
        fw = float(raw_weight)
        if abs(fw) > 1e-6:
            normalized[canonical] = fw
    return normalized


@audio_api_router.post(
    "/speech",
    summary="Synthesize Speech (TTS)",
    description=(
        "Synthesize speech from text using an MLX TTS model running in an "
        "isolated, non-evicting child worker subprocess. Supports headerless "
        "streaming raw int16le mono PCM (`response_format='pcm'`, `stream=true`) "
        "and cooperative barge-in cancellation via `DELETE /v1/requests/{id}` "
        "or client disconnect."
    ),
)
async def create_speech(body: SpeechRequest, request: Request):
    router = request.app.state.router_instance
    model_config = router.app_config.get_model_config(body.model)
    if model_config is None:
        raise HTTPException(status_code=404, detail=f"Unknown TTS model: {body.model!r}")

    cfg = config_dict(model_config.config)
    info = audio_info(model_config.provider, cfg)
    if info is None or info.get("kind") != "tts":
        raise HTTPException(status_code=400, detail=f"Model {body.model!r} does not support TTS speech")

    if body.stream and not info.get("supports_streaming_pcm"):
        raise HTTPException(
            status_code=422,
            detail=f"Model {body.model!r} does not support streaming PCM output",
        )
    if body.ref_audio is not None and not info.get("supports_ref_audio"):
        raise HTTPException(
            status_code=422,
            detail=f"Model {body.model!r} does not support ref_audio voice cloning",
        )
    if body.instruct is not None and not info.get("supports_instruct"):
        raise HTTPException(
            status_code=422,
            detail=f"Model {body.model!r} does not support instruct style cues",
        )
    norm_prosody_start = _normalize_request_prosody(
        body.prosody, info=info, model_id=body.model, field_name="prosody"
    )
    norm_prosody_end = _normalize_request_prosody(
        body.prosody_end, info=info, model_id=body.model, field_name="prosody_end"
    )
    effective_prosody: Optional[dict[str, float]] = None
    effective_prosody_end: Optional[dict[str, float]] = None
    if norm_prosody_end is None:
        effective_prosody = norm_prosody_start or None
    else:
        start_dict = norm_prosody_start or {}
        if not start_dict and not norm_prosody_end:
            effective_prosody = None
            effective_prosody_end = None
        elif norm_prosody_end == start_dict:
            effective_prosody = start_dict or None
            effective_prosody_end = None
        else:
            effective_prosody = start_dict
            effective_prosody_end = norm_prosody_end
    if info.get("tts_model_type") == "voice_design" and not body.instruct:
        raise HTTPException(
            status_code=422,
            detail=f"VoiceDesign model {body.model!r} requires instruct",
        )
    if (
        body.ref_audio is not None
        and body.voice is not None
        and body.voice.strip().lower() not in DEFAULT_VOICE_ALIASES
    ):
        raise HTTPException(
            status_code=422,
            detail="Cannot combine an explicit named voice with ref_audio; use voice='default' or omit voice when cloning",
        )

    model_dir = Path(str(cfg["model_path"])).expanduser()
    try:
        resolved_voice = resolve_tts_voice(
            model_dir, info, body.voice, has_ref_audio=body.ref_audio is not None
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ref_audio_bytes: Optional[bytes] = None
    ref_audio_suffix = ".wav"
    if body.ref_audio is not None:
        try:
            ref_audio_bytes, ref_audio_suffix = await asyncio.to_thread(
                _resolve_ref_audio_bytes, body.ref_audio
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    audio_router = get_audio_router(request)
    if not audio_runtime_available() and type(audio_router) is AudioRouter:
        raise HTTPException(
            status_code=503,
            detail="Audio runtime requires mlx-audio>=0.6.9 on macOS.",
        )

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="tts")
    abort = AbortEvent()
    abort.set_abort_callback(lambda: audio_router.cancel_request_sync(request_id))

    effective_ref_text = body.ref_text if body.ref_text is not None else resolved_voice["ref_text"]
    effective_interval = (
        float(body.streaming_interval)
        if body.streaming_interval is not None
        else DEFAULT_TTS_STREAMING_INTERVAL_S
    )
    effective_language = body.language.strip() if body.language is not None else None
    started = time.perf_counter()
    logger.debug(
        "[AUDIO] TTS start %s model=%s mode=%s stream=%s fmt=%s chars=%d interval=%.2fs lang=%s "
        "instruct_chars=%d prosody=%s prosody_end=%s seed=%s",
        request_id,
        body.model,
        resolved_voice["mode"],
        body.stream,
        body.response_format,
        len(body.input),
        effective_interval,
        effective_language,
        len(body.instruct) if body.instruct else 0,
        effective_prosody,
        effective_prosody_end,
        body.seed,
    )

    # Register BEFORE opening the worker stream so DELETE /v1/requests/{id}
    # can cancel even while loading or awaiting the first codec step.
    registry = get_request_registry()
    registry.register(request_id, abort)
    try:
        header, events = await audio_router.open_speech_stream(
            request_id=request_id,
            model_id=body.model,
            model_path=str(model_dir),
            text=body.input,
            speaker=resolved_voice["speaker"],
            ref_audio_path=resolved_voice["ref_audio_path"],
            ref_audio_bytes=ref_audio_bytes,
            ref_audio_suffix=ref_audio_suffix,
            ref_text=effective_ref_text,
            instruct=body.instruct.strip() if body.instruct is not None else None,
            prosody=effective_prosody,
            prosody_end=effective_prosody_end,
            response_format=body.response_format,
            stream=body.stream,
            streaming_interval=effective_interval,
            language=effective_language,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            subtalker_temperature=body.subtalker_temperature,
            subtalker_top_k=body.subtalker_top_k,
            subtalker_top_p=body.subtalker_top_p,
            repetition_penalty=body.repetition_penalty,
            seed=body.seed,
        )
    except AudioWorkerError as exc:
        registry.unregister(request_id, abort)
        err_ms = (time.perf_counter() - started) * 1000.0
        logger.warning(
            "[AUDIO] TTS open error %s model=%s status=%d (%.1fms): %s",
            request_id, body.model, exc.status_code, err_ms, exc.detail,
        )
        get_perf_collector().record_audio_event(AudioEvent(
            timestamp=time.time(),
            kind="tts",
            model=body.model,
            success=False,
            latency_ms=err_ms,
            was_streaming=body.stream,
        ))
        record_event(
            "audio_error",
            tier="events",
            min_level="minimal",
            source="audio",
            fields={
                "request_id": request_id,
                "kind": "tts",
                "model": body.model,
                "status": exc.status_code,
                "latency_ms": round(err_ms, 2),
                "error": str(exc.detail)[:200],
            },
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception:
        registry.unregister(request_id, abort)
        raise

    sample_rate = int(header.get("sample_rate") or info.get("sample_rate") or 24000)
    channels = int(header.get("channels") or info.get("channels") or 1)
    voice_cache_hdr = str(header.get("voice_cache") or "na")
    base_headers = {
        "X-Audio-Sample-Rate": str(sample_rate),
        "X-Audio-Channels": str(channels),
        "X-Audio-Voice-Cache": voice_cache_hdr,
        "X-Request-ID": request_id,
    }

    if body.stream:
        async def _pcm_stream():
            first_chunk_ms: Optional[float] = None
            total_bytes = 0
            summary: dict = {}
            ok = False
            try:
                async for kind, payload in events:
                    if abort.is_set() or await request.is_disconnected():
                        await asyncio.to_thread(audio_router.cancel_request_sync, request_id)
                        break
                    if kind == "chunk":
                        if first_chunk_ms is None:
                            first_chunk_ms = (time.perf_counter() - started) * 1000.0
                        total_bytes += len(payload)
                        yield payload
                    elif kind == "done":
                        summary = payload or {}
                        ok = not summary.get("cancelled", False)
                        break
            except asyncio.CancelledError:
                await asyncio.to_thread(audio_router.cancel_request_sync, request_id)
                raise
            except AudioWorkerError as exc:
                logger.warning("[AUDIO] TTS stream error (%s): %s", request_id, exc.detail)
                if not abort.is_set():
                    # The 200 and part of the audio are already sent. Raising
                    # aborts the chunked body (no terminating chunk), so the
                    # client sees a truncated stream, not finished audio.
                    raise
            finally:
                try:
                    await events.aclose()
                except Exception:
                    pass
                registry.unregister(request_id, abort)

                total_ms = float(summary.get("total_ms") or (time.perf_counter() - started) * 1000.0)
                ttfa_ms = float(summary.get("ttfa_ms") or first_chunk_ms or total_ms)
                audio_s = float(
                    summary.get("audio_duration_s")
                    or ((total_bytes / 2.0) / float(sample_rate) if sample_rate > 0 else 0.0)
                )
                rtf = float(
                    summary.get("rtf")
                    or ((total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0)
                )
                memory_mb = float(summary.get("memory_mb") or header.get("memory_mb") or 0.0)
                voice_cache_val = str(summary.get("voice_cache") or voice_cache_hdr)
                logger.info(
                    "[AUDIO] TTS %s model=%s stream=True ttfa=%.1fms total=%.1fms dur=%.2fs "
                    "rtf=%.3f cancelled=%s voice_cache=%s rss=%.0fMB",
                    request_id,
                    body.model,
                    ttfa_ms,
                    total_ms,
                    audio_s,
                    rtf,
                    not ok,
                    voice_cache_val,
                    memory_mb,
                )
                get_perf_collector().record_audio_event(AudioEvent(
                    timestamp=time.time(),
                    kind="tts",
                    model=body.model,
                    success=ok,
                    latency_ms=total_ms,
                    ttfa_ms=ttfa_ms,
                    audio_duration_s=audio_s,
                    rtf=rtf,
                    memory_mb=memory_mb,
                    was_streaming=True,
                ))
                record_event(
                    "audio_tts",
                    tier="metrics",
                    min_level="minimal",
                    source="audio",
                    fields={
                        "request_id": request_id,
                        "model": body.model,
                        "stream": True,
                        "format": "pcm",
                        "ttfa_ms": round(ttfa_ms, 2),
                        "total_ms": round(total_ms, 2),
                        "audio_duration_s": round(audio_s, 4),
                        "rtf": round(rtf, 4),
                        "memory_mb": memory_mb,
                        "cancelled": not ok,
                    },
                )
                record_event(
                    "audio_trace",
                    tier="events",
                    min_level="debug",
                    source="audio",
                    fields={
                        "request_id": request_id,
                        "kind": "tts",
                        "model": body.model,
                        "voice_mode": resolved_voice["mode"],
                        "stream": True,
                        "ttfa_ms": round(ttfa_ms, 2),
                        "total_ms": round(total_ms, 2),
                        "chunks": int(summary.get("chunks") or 0),
                        "lock_wait_ms": float(summary.get("lock_wait_ms") or 0.0),
                        "voice_cache": voice_cache_val,
                        "cancelled": not ok,
                    },
                )

        return StreamingResponse(
            _pcm_stream(),
            media_type="audio/pcm",
            headers={
                **base_headers,
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming: collect complete PCM or WAV response.
    chunks: list[bytes] = []
    summary: dict = {}
    try:
        async for kind, payload in events:
            if abort.is_set():
                await asyncio.to_thread(audio_router.cancel_request_sync, request_id)
                raise HTTPException(status_code=409, detail="Speech request cancelled")
            if kind == "chunk":
                chunks.append(payload)
            elif kind == "done":
                summary = payload or {}
                break
    except AudioWorkerError as exc:
        get_perf_collector().record_audio_event(AudioEvent(
            timestamp=time.time(),
            kind="tts",
            model=body.model,
            success=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            was_streaming=False,
        ))
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    finally:
        try:
            await events.aclose()
        except Exception:
            pass
        registry.unregister(request_id, abort)

    out_bytes = b"".join(chunks)
    total_ms = float(summary.get("total_ms") or (time.perf_counter() - started) * 1000.0)
    audio_s = float(summary.get("audio_duration_s") or 0.0)
    rtf = float(summary.get("rtf") or ((total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0))
    memory_mb = float(summary.get("memory_mb") or 0.0)
    get_perf_collector().record_audio_event(AudioEvent(
        timestamp=time.time(),
        kind="tts",
        model=body.model,
        success=True,
        latency_ms=total_ms,
        ttfa_ms=total_ms,
        audio_duration_s=audio_s,
        rtf=rtf,
        memory_mb=memory_mb,
        was_streaming=False,
    ))
    record_event(
        "audio_tts",
        tier="metrics",
        min_level="minimal",
        source="audio",
        fields={
            "request_id": request_id,
            "model": body.model,
            "stream": False,
            "format": body.response_format,
            "ttfa_ms": round(total_ms, 2),
            "total_ms": round(total_ms, 2),
            "audio_duration_s": round(audio_s, 4),
            "rtf": round(rtf, 4),
            "memory_mb": memory_mb,
            "cancelled": False,
        },
    )

    media_type = "audio/wav" if body.response_format == "wav" else "audio/pcm"
    return Response(content=out_bytes, media_type=media_type, headers=base_headers)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError(f"Refusing to write voice file through symlink: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _safe_voice_paths(model_dir: Path, clean_name: str) -> tuple[Path, Path, Path]:
    """Return ``(voices_dir, wav_path, txt_path)``, refusing symlinks or path escape."""
    voices_dir = model_dir / "voices"
    if voices_dir.is_symlink():
        raise HTTPException(status_code=400, detail="Refusing to access symlinked voices directory")
    resolved_model_dir = model_dir.resolve()
    if voices_dir.exists() and not voices_dir.resolve().is_relative_to(resolved_model_dir):
        raise HTTPException(status_code=400, detail="Voices directory escapes model directory")
    wav_path = voices_dir / f"{clean_name}.wav"
    txt_path = voices_dir / f"{clean_name}.txt"
    if wav_path.is_symlink() or txt_path.is_symlink():
        raise HTTPException(status_code=400, detail=f"Refusing to access symlinked voice file {clean_name!r}")
    if voices_dir.exists():
        resolved_voices = voices_dir.resolve()
        if not wav_path.resolve().is_relative_to(resolved_voices) or not txt_path.resolve().is_relative_to(resolved_voices):
            raise HTTPException(status_code=400, detail=f"Voice path {clean_name!r} escapes voices directory")
    return voices_dir, wav_path, txt_path


@audio_api_router.post(
    "/voices",
    response_model=VoiceRegisterResponse,
    summary="Register Named Voice",
    description=(
        "Upload a reference WAV clip (and optional ref_text transcript) once under "
        "`<model_dir>/voices/<name>.wav` so subsequent `/v1/audio/speech` calls can "
        "reference it by `voice='<name>'` with zero per-clause base64 upload. "
        "Automatically invalidates any cached voice tensors in the audio worker."
    ),
)
async def register_voice(
    request: Request,
    model: str = Form(...),
    name: str = Form(...),
    file: UploadFile = File(...),
    ref_text: Optional[str] = Form(default=None),
    overwrite: bool = Form(default=True),
):
    router = request.app.state.router_instance
    model_config = router.app_config.get_model_config(model)
    if model_config is None:
        raise HTTPException(status_code=404, detail=f"Unknown TTS model: {model!r}")

    cfg = config_dict(model_config.config)
    info = audio_info(model_config.provider, cfg)
    if info is None or info.get("kind") != "tts":
        raise HTTPException(status_code=400, detail=f"Model {model!r} does not support TTS speech")
    if not info.get("supports_ref_audio"):
        raise HTTPException(
            status_code=422,
            detail=f"Model {model!r} does not support ref_audio voice cloning",
        )

    try:
        clean_name = validate_voice_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    clean_ref_text: Optional[str] = None
    if ref_text is not None:
        stripped = ref_text.strip()
        if not stripped:
            raise HTTPException(status_code=422, detail="ref_text must not be blank when provided")
        if len(stripped) > MAX_REF_TEXT_CHARS:
            raise HTTPException(
                status_code=422,
                detail=f"ref_text exceeds {MAX_REF_TEXT_CHARS} character limit",
            )
        clean_ref_text = stripped

    raw = await file.read(MAX_REF_AUDIO_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=422, detail="Uploaded voice audio file is empty")
    if len(raw) > MAX_REF_AUDIO_BYTES:
        raise HTTPException(
            status_code=422,
            detail=f"Uploaded voice audio exceeds {MAX_REF_AUDIO_BYTES // (1024 * 1024)} MiB limit",
        )
    if not _looks_like_wav(raw):
        raise HTTPException(status_code=422, detail="Voice audio file must be a valid RIFF/WAVE clip")

    try:
        samples, sample_rate = await asyncio.to_thread(decode_wav_bytes, raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if samples.size == 0 or sample_rate <= 0:
        raise HTTPException(status_code=422, detail="Voice audio contains no samples")
    duration_s = round(float(samples.size) / float(sample_rate), 4)

    model_dir = Path(str(cfg["model_path"])).expanduser()
    builtin_ci = {s.lower() for s in qwen3_builtin_speakers(model_dir)}
    if clean_name.lower() in builtin_ci:
        raise HTTPException(
            status_code=422,
            detail=f"Voice name {clean_name!r} is reserved by a built-in speaker on {model!r}",
        )
    voices_dir, wav_path, txt_path = _safe_voice_paths(model_dir, clean_name)

    existed = wav_path.is_file()
    if existed and not overwrite:
        raise HTTPException(
            status_code=409,
            detail=f"Voice {clean_name!r} already exists on {model!r} (set overwrite=true to replace)",
        )

    await asyncio.to_thread(_atomic_write_bytes, wav_path, raw)
    if clean_ref_text is not None:
        await asyncio.to_thread(_atomic_write_bytes, txt_path, clean_ref_text.encode("utf-8"))
    elif txt_path.is_file():
        try:
            txt_path.unlink()
        except OSError:
            pass

    audio_router = get_audio_router(request)
    if hasattr(audio_router, "invalidate_voice"):
        await audio_router.invalidate_voice(model_id=model, ref_audio_path=str(wav_path))

    sha256 = hashlib.sha256(raw).hexdigest()
    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="voice")
    logger.info(
        "[AUDIO] Registered voice %r on %r (%d bytes, %.2fs, %dHz, ref_text=%s, overwrite=%s)",
        clean_name, model, len(raw), duration_s, sample_rate, clean_ref_text is not None, existed,
    )
    body = VoiceRegisterResponse(
        model=model,
        name=clean_name,
        bytes=len(raw),
        duration_s=duration_s,
        sample_rate=int(sample_rate),
        has_ref_text=clean_ref_text is not None,
        sha256=sha256,
    )
    return Response(
        content=body.model_dump_json(),
        status_code=200 if existed else 201,
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


@audio_api_router.delete(
    "/voices/{model}/{name}",
    response_model=VoiceDeleteResponse,
    summary="Delete Named Voice",
    description="Delete a server-side named voice (`<model_dir>/voices/<name>.wav` and optional `.txt`) and evict it from the audio worker cache.",
)
async def delete_voice(model: str, name: str, request: Request):
    router = request.app.state.router_instance
    model_config = router.app_config.get_model_config(model)
    if model_config is None:
        raise HTTPException(status_code=404, detail=f"Unknown TTS model: {model!r}")

    cfg = config_dict(model_config.config)
    info = audio_info(model_config.provider, cfg)
    if info is None or info.get("kind") != "tts":
        raise HTTPException(status_code=400, detail=f"Model {model!r} does not support TTS speech")

    try:
        clean_name = validate_voice_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    model_dir = Path(str(cfg["model_path"])).expanduser()
    builtin_ci = {s.lower() for s in qwen3_builtin_speakers(model_dir)}
    if clean_name.lower() in builtin_ci:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot delete built-in speaker {clean_name!r} on {model!r}",
        )
    _, wav_path, txt_path = _safe_voice_paths(model_dir, clean_name)
    if not wav_path.is_file():
        raise HTTPException(status_code=404, detail=f"Voice {clean_name!r} not found on {model!r}")

    wav_path.unlink()
    if txt_path.is_file():
        try:
            txt_path.unlink()
        except OSError:
            pass

    audio_router = get_audio_router(request)
    if hasattr(audio_router, "invalidate_voice"):
        await audio_router.invalidate_voice(model_id=model, ref_audio_path=str(wav_path))

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="voice")
    logger.info("[AUDIO] Deleted voice %r from %r", clean_name, model)
    body = VoiceDeleteResponse(deleted=True, model=model, name=clean_name)
    return Response(
        content=body.model_dump_json(),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )
