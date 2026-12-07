"""Native STT (/v1/audio/transcriptions) and streaming TTS (/v1/audio/speech) routes.

Runs against the isolated, non-evicting ``AudioRouter`` child worker so audio
inference overlaps cleanly with LLM generation in the parent process without
entering the LLM LRU cache or the process-wide LLM ``GenerationGate``.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import mimetypes
import time
import urllib.request
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from .audio_models import (
    DEFAULT_TTS_STREAMING_INTERVAL_S,
    DEFAULT_VOICE_ALIASES,
    audio_info,
    audio_runtime_available,
    resolve_tts_voice,
)
from .audio_router import AudioRouter, AudioWorkerError
from .capabilities import config_dict
from .observability import record_event
from .perf_collector import AudioEvent, get_perf_collector
from .providers.abort import AbortEvent
from .request_registry import get_request_registry, resolve_request_id, track_request
from .schema.audio import (
    MAX_REF_AUDIO_BYTES,
    MAX_STT_AUDIO_BYTES,
    AudioRefSource,
    SpeechRequest,
    TranscriptionPerformance,
    TranscriptionResponse,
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
            url = source.url or ""
            with urllib.request.urlopen(url, timeout=30) as resp:
                if resp.url.split(":", 1)[0].lower() not in ("http", "https"):
                    raise ValueError("ref_audio redirect must use http or https")
                data = resp.read(MAX_REF_AUDIO_BYTES + 1)
                mime = source.media_type or resp.headers.get_content_type() or "audio/wav"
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
        "Transcribe an uploaded WAV clip using an MLX STT model running in "
        "an isolated, non-evicting child worker subprocess."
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

    audio_router = get_audio_router(request)
    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="stt")
    abort = AbortEvent()
    abort.set_abort_callback(lambda: audio_router.cancel_request_sync(request_id))

    model_path = str(Path(str(cfg["model_path"])).expanduser())
    started = time.perf_counter()
    try:
        with track_request(request_id, abort):
            result = await audio_router.transcribe(
                request_id=request_id,
                model_id=model,
                model_path=model_path,
                wav_bytes=raw,
                language=(language.strip() or None) if isinstance(language, str) else None,
            )
    except AudioWorkerError as exc:
        get_perf_collector().record_audio_event(AudioEvent(
            timestamp=time.time(),
            kind="stt",
            model=model,
            success=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        ))
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    perf = result.get("performance") or {}
    latency_ms = float(perf.get("latency_ms", (time.perf_counter() - started) * 1000.0))
    rtf = float(perf.get("rtf", 0.0))
    duration_s = float(result.get("duration_s", 0.0))
    memory_mb = float(result.get("memory_mb") or 0.0)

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

    body = TranscriptionResponse(
        text=str(result.get("text", "")),
        language=str(result.get("language", language or "en")),
        duration_s=duration_s,
        performance=TranscriptionPerformance(
            latency_ms=latency_ms,
            rtf=rtf,
            model=model,
        ),
    )
    return Response(
        content=body.model_dump_json(),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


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
            detail="Audio runtime requires optional [audio] extra: uv sync --extra audio",
        )

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="tts")
    abort = AbortEvent()
    abort.set_abort_callback(lambda: audio_router.cancel_request_sync(request_id))

    effective_ref_text = body.ref_text if body.ref_text is not None else resolved_voice["ref_text"]
    started = time.perf_counter()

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
            response_format=body.response_format,
            stream=body.stream,
            streaming_interval=DEFAULT_TTS_STREAMING_INTERVAL_S,
        )
    except AudioWorkerError as exc:
        registry.unregister(request_id, abort)
        get_perf_collector().record_audio_event(AudioEvent(
            timestamp=time.time(),
            kind="tts",
            model=body.model,
            success=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            was_streaming=body.stream,
        ))
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception:
        registry.unregister(request_id, abort)
        raise

    sample_rate = int(header.get("sample_rate") or info.get("sample_rate") or 24000)
    channels = int(header.get("channels") or info.get("channels") or 1)
    base_headers = {
        "X-Audio-Sample-Rate": str(sample_rate),
        "X-Audio-Channels": str(channels),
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
                memory_mb = float(summary.get("memory_mb") or 0.0)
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

        return StreamingResponse(
            _pcm_stream(),
            media_type="audio/pcm",
            headers=base_headers,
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
