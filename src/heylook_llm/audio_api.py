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
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from .audio_acoustics import analyze_wav_acoustics, finalize_acoustics_with_transcript
from .audio_models import (
    DEFAULT_TTS_STREAMING_INTERVAL_S,
    DEFAULT_VOICE_ALIASES,
    audio_info,
    audio_runtime_available,
    effective_audio_info,
    is_coreai_audio,
    resolve_tts_voice,
    validate_voice_name,
)
from .audio_router import AudioRouter, AudioWorkerError
from .coreai_router import CoreAIRouter, collect_coreai_models_from_config
from .audio_worker import decode_wav_bytes
from .capabilities import config_dict
from .db import (
    VoiceNameTaken,
    delete_voice as db_delete_voice,
    get_db,
    get_voice as db_get_voice,
    list_voices as db_list_voices,
    touch_voice_last_used,
    upsert_voice as db_upsert_voice,
)
from .observability import record_event
from .perf_collector import AudioEvent, get_perf_collector
from .providers.abort import AbortEvent
from .request_registry import resolve_request_id, track_request, tracked_stream
from .utils import _download_remote_media
from .voice_store import (
    VoiceRegistry,
    _ensure_safe_voice_target,
    get_voice_io_lock,
    max_managed_voices,
    max_managed_voices_bytes,
    unlink_voice_wav,
    validate_owner_app,
    voice_wav_path,
    write_voice_wav,
)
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
    VoiceItem,
    VoiceListResponse,
    VoiceRegisterResponse,
)

logger = logging.getLogger(__name__)
_BG_TASKS: set[asyncio.Task] = set()

audio_api_router = APIRouter(prefix="/v1/audio", tags=["Audio"])

_ALLOWED_WAV_MIMES = frozenset({
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
})


def get_audio_router(request: Optional[Request] = None, *, router=None) -> AudioRouter:
    app_state = getattr(getattr(request, "app", None), "state", None) if request is not None else None
    if router is None and app_state is not None:
        router = getattr(app_state, "router_instance", None)
    audio_router = (
        (getattr(app_state, "audio_router", None) if app_state is not None else None)
        or (getattr(router, "audio_router", None) if router is not None else None)
    )
    if audio_router is None:
        audio_router = AudioRouter()
    if app_state is not None:
        app_state.audio_router = audio_router
    if router is not None and getattr(router, "audio_router", None) is not audio_router:
        router.audio_router = audio_router
    return audio_router


def get_coreai_router(request: Optional[Request] = None, *, router=None) -> CoreAIRouter:
    app_state = getattr(getattr(request, "app", None), "state", None) if request is not None else None
    if router is None and app_state is not None:
        router = getattr(app_state, "router_instance", None)
    coreai_router = (
        (getattr(app_state, "coreai_router", None) if app_state is not None else None)
        or (getattr(router, "coreai_router", None) if router is not None else None)
    )
    if coreai_router is None:
        coreai_router = CoreAIRouter()
        if router is not None and getattr(router, "app_config", None) is not None:
            coreai_router.sync_registered_models(collect_coreai_models_from_config(router.app_config))
    if app_state is not None:
        app_state.coreai_router = coreai_router
    if router is not None and getattr(router, "coreai_router", None) is not coreai_router:
        router.coreai_router = coreai_router
    return coreai_router


def get_voice_registry(request: Request) -> VoiceRegistry:
    registry = getattr(request.app.state, "voice_registry", None)
    if registry is None:
        registry = VoiceRegistry()
        request.app.state.voice_registry = registry
    router = getattr(request.app.state, "router_instance", None)
    if router is not None and getattr(router, "voice_registry", None) is not registry:
        router.voice_registry = registry
    return registry


async def _ensure_voice_registry_loaded(request: Request) -> VoiceRegistry:
    registry = get_voice_registry(request)
    if not registry.is_loaded:
        db = getattr(request.app.state, "db", None)
        if db is not None:
            await registry.sync_from_db(db)
    return registry


def _all_builtin_tts_speakers(router) -> dict[str, tuple[str, str]]:
    """Map lowercased built-in speaker name -> (canonical_name, model_id) across all TTS models."""
    out: dict[str, tuple[str, str]] = {}
    for mc in getattr(router.app_config, "models", []):
        cfg = config_dict(mc.config)
        info = audio_info(mc.provider, cfg)
        if info is None or info.get("kind") != "tts":
            continue
        for spk in info.get("builtin_voices") or ():
            out.setdefault(spk.lower(), (spk, mc.id))
    return out


def _voice_dict_to_item(row: dict) -> VoiceItem:
    raw_acoustics = row.get("acoustics")
    acoustics = (
        TranscriptionAcoustics(**raw_acoustics)
        if isinstance(raw_acoustics, dict) and raw_acoustics
        else None
    )
    return VoiceItem(
        name=row["name"],
        bytes=int(row["byte_size"]),
        duration_s=float(row["duration_s"]),
        sample_rate=int(row["sample_rate"]),
        has_ref_text=bool(row.get("has_ref_text")),
        sha256=row["sha256"],
        owner_app=row.get("owner_app") or "user",
        acoustics=acoustics,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_used_at=row.get("last_used_at"),
    )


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
    from heylook_llm.subprocess_lifecycle import fire_and_forget_daemon

    abort.set_abort_callback(
        lambda: fire_and_forget_daemon(
            lambda: stt_router.cancel_request_sync(request_id),
            name=f"stt-cancel-{request_id[:12]}",
        )
    )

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
    except asyncio.CancelledError:
        abort.set()
        raise
    except AudioWorkerError as exc:
        err_ms = (time.perf_counter() - started) * 1000.0
        status_code = 409 if (exc.status_code == 499 or abort.is_set()) else exc.status_code
        if status_code == 409:
            logger.debug(
                "[AUDIO] STT cancelled %s model=%s (%.1fms): %s",
                request_id, model, err_ms, exc.detail,
            )
        else:
            logger.warning(
                "[AUDIO] STT error %s model=%s status=%d (%.1fms): %s",
                request_id, model, status_code, err_ms, exc.detail,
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
                "status": status_code,
                "latency_ms": round(err_ms, 2),
                "error": str(exc.detail)[:200],
            },
        )
        raise HTTPException(status_code=status_code, detail=exc.detail) from exc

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
    voice_registry = await _ensure_voice_registry_loaded(request)
    info = effective_audio_info(model_config.provider, cfg, model_id=body.model, router=router)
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
    managed_voices = voice_registry.snapshot() if info.get("supports_ref_audio") else None
    try:
        resolved_voice = resolve_tts_voice(
            info,
            body.voice,
            has_ref_audio=body.ref_audio is not None,
            managed_voices=managed_voices,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if resolved_voice["mode"] == "server_voice" and resolved_voice.get("voice_name"):
        db = getattr(request.app.state, "db", None)
        used_name = str(resolved_voice["voice_name"])
        if db is not None and voice_registry.should_touch_last_used(used_name):
            async def _touch_voice(target_db, target_name, target_reg):
                try:
                    await touch_voice_last_used(target_db, target_name)
                except Exception:
                    target_reg.clear_touch_throttle(target_name)
                    logger.debug("[AUDIO] Touch last_used_at failed for %r", target_name, exc_info=True)

            task = asyncio.create_task(_touch_voice(db, used_name, voice_registry))
            _BG_TASKS.add(task)
            task.add_done_callback(_BG_TASKS.discard)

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
    from heylook_llm.subprocess_lifecycle import fire_and_forget_daemon

    abort.set_abort_callback(
        lambda: fire_and_forget_daemon(
            lambda: audio_router.cancel_request_sync(request_id),
            name=f"tts-cancel-{request_id[:12]}",
        )
    )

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
    with track_request(request_id, abort):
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
            err_ms = (time.perf_counter() - started) * 1000.0
            if abort.is_set() or exc.status_code == 409:
                logger.debug(
                    "[AUDIO] TTS open cancelled %s model=%s status=%d (%.1fms): %s",
                    request_id, body.model, exc.status_code, err_ms, exc.detail,
                )
            else:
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
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                abort.set()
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
                    if abort.is_set() or exc.status_code == 409:
                        logger.debug("[AUDIO] TTS stream cancelled (%s): %s", request_id, exc.detail)
                    else:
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
                tracked_stream(_pcm_stream(), request_id, abort, on_close=events.aclose),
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
        except asyncio.CancelledError:
            abort.set()
            raise
        except AudioWorkerError as exc:
            status_code = 409 if abort.is_set() else exc.status_code
            get_perf_collector().record_audio_event(AudioEvent(
                timestamp=time.time(),
                kind="tts",
                model=body.model,
                success=False,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                was_streaming=False,
            ))
            raise HTTPException(status_code=status_code, detail=exc.detail) from exc
        finally:
            try:
                await events.aclose()
            except Exception:
                pass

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


@audio_api_router.get(
    "/voices",
    response_model=VoiceListResponse,
    summary="List Registered Voices",
    description=(
        "List all server-side managed voices stored under `data/voices/` and "
        "indexed in SQLite. Model-agnostic (shared across all cloning-capable "
        "TTS models) and optionally filterable by `owner_app`. Never exposes "
        "absolute filesystem paths."
    ),
)
async def list_voices_route(
    request: Request,
    owner_app: Optional[str] = Query(default=None, description="Optional owner_app filter"),
):
    db = get_db(request)
    clean_owner: Optional[str] = None
    if owner_app is not None:
        try:
            clean_owner = validate_owner_app(owner_app)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    rows = await db_list_voices(db, owner_app=clean_owner)
    registry = get_voice_registry(request)
    if clean_owner is None and not registry.is_loaded:
        registry.refresh_from_rows(rows)
    items = [_voice_dict_to_item(r) for r in rows]
    return VoiceListResponse(voices=items, total=len(items))


@audio_api_router.post(
    "/voices",
    response_model=VoiceRegisterResponse,
    summary="Register Named Voice",
    description=(
        "Upload a reference WAV clip (and optional ref_text transcript) once into "
        "the model-agnostic managed voice store (`data/voices/` + SQLite) so "
        "subsequent `/v1/audio/speech` calls on any cloning-capable TTS model can "
        "reference it by `voice='<name>'` with zero per-clause base64 upload. "
        "Computes stateless WAV `acoustics` and invalidates cached voice tensors "
        "across all loaded TTS models."
    ),
)
async def register_voice(
    request: Request,
    model: Optional[str] = Form(default=None),
    name: str = Form(...),
    file: UploadFile = File(...),
    ref_text: Optional[str] = Form(default=None),
    overwrite: bool = Form(default=True),
    owner_app: Optional[str] = Form(default=None),
):
    router = request.app.state.router_instance
    clean_model: Optional[str] = None
    if model is not None and model.strip():
        clean_model = model.strip()
        model_config = router.app_config.get_model_config(clean_model)
        if model_config is None:
            raise HTTPException(status_code=404, detail=f"Unknown TTS model: {clean_model!r}")
        cfg = config_dict(model_config.config)
        info = effective_audio_info(model_config.provider, cfg, model_id=clean_model, router=router)
        if info is None or info.get("kind") != "tts":
            raise HTTPException(status_code=400, detail=f"Model {clean_model!r} does not support TTS speech")
        if not info.get("supports_ref_audio"):
            raise HTTPException(
                status_code=422,
                detail=f"Model {clean_model!r} does not support ref_audio voice cloning",
            )

    try:
        clean_name = validate_voice_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        clean_owner = validate_owner_app(owner_app)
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

    all_builtins = _all_builtin_tts_speakers(router)
    collision = all_builtins.get(clean_name.lower())
    if collision is not None:
        _spk, spk_model = collision
        raise HTTPException(
            status_code=422,
            detail=f"Voice name {clean_name!r} is reserved by a built-in speaker on {spk_model!r}",
        )

    db = get_db(request)
    acoustics_dict = await asyncio.to_thread(
        analyze_wav_acoustics,
        raw,
        transcript_text=clean_ref_text or "",
        decoded=(samples, sample_rate),
    )
    sha256 = hashlib.sha256(raw).hexdigest()

    prev_owner: Optional[str] = None
    async with get_voice_io_lock(request):
        existing = await db_get_voice(db, clean_name)
        if existing is not None and not overwrite:
            raise HTTPException(
                status_code=409,
                detail=f"Voice {clean_name!r} already exists (set overwrite=true to replace)",
            )
        if existing is not None:
            prev_owner = str(existing.get("owner_app") or "user")

        all_voices = await db_list_voices(db)
        voice_limit = max_managed_voices()
        if existing is None and len(all_voices) >= voice_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Managed voice limit reached ({len(all_voices)}/{voice_limit}); "
                    "delete unused voices via DELETE /v1/audio/voices/{name} or raise HEYLOOK_MAX_VOICES."
                ),
            )

        # Compute projected unique content-addressed bytes after this upsert.
        sha_bytes: dict[str, int] = {}
        sha_ref_counts: dict[str, int] = {}
        for row in all_voices:
            r_sha = str(row.get("sha256") or "")
            if not r_sha:
                continue
            sha_bytes[r_sha] = int(row.get("byte_size") or 0)
            sha_ref_counts[r_sha] = sha_ref_counts.get(r_sha, 0) + 1
        if existing is not None:
            old_sha = str(existing.get("sha256") or "")
            if old_sha and old_sha != sha256 and sha_ref_counts.get(old_sha, 0) <= 1:
                sha_bytes.pop(old_sha, None)
        sha_bytes.setdefault(sha256, len(raw))
        projected_bytes = sum(sha_bytes.values())
        bytes_limit = max_managed_voices_bytes()
        if projected_bytes > bytes_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Managed voice storage limit exceeded ({projected_bytes} > {bytes_limit} bytes); "
                    "delete unused voices via DELETE /v1/audio/voices/{name} or raise HEYLOOK_MAX_VOICES_BYTES."
                ),
            )

        sha_existed_before = sha_ref_counts.get(sha256, 0) > 0
        try:
            wav_path = await asyncio.to_thread(write_voice_wav, sha256, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        db_mutated = False
        try:
            try:
                upserted = await db_upsert_voice(
                    db,
                    name=clean_name,
                    sha256=sha256,
                    byte_size=len(raw),
                    duration_s=duration_s,
                    sample_rate=int(sample_rate),
                    ref_text=clean_ref_text,
                    acoustics=acoustics_dict,
                    owner_app=clean_owner,
                    overwrite=overwrite,
                )
                db_mutated = True
            except VoiceNameTaken as exc:
                if not sha_existed_before:
                    try:
                        await asyncio.to_thread(unlink_voice_wav, sha256)
                    except Exception:
                        pass
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except BaseException:
                if not sha_existed_before:
                    try:
                        await asyncio.to_thread(unlink_voice_wav, sha256)
                    except Exception:
                        pass
                raise

            existed = bool(upserted["existed"])
            prev_sha = upserted.get("previous_sha256")
            prev_refs = int(upserted.get("previous_sha256_refs") or 0)
            if prev_sha and prev_sha != sha256 and prev_refs == 0:
                try:
                    await asyncio.to_thread(unlink_voice_wav, prev_sha)
                except Exception:
                    logger.debug("[AUDIO] Failed to unlink superseded voice wav %s", prev_sha, exc_info=True)
        finally:
            if db_mutated:
                registry = get_voice_registry(request)
                await registry.sync_from_db(db)

    if prev_owner is not None and prev_owner != clean_owner:
        logger.warning(
            "[AUDIO] Voice %r overwritten across owner_app (%s -> %s)",
            clean_name, prev_owner, clean_owner,
        )

    audio_router = get_audio_router(request)
    if hasattr(audio_router, "invalidate_voice"):
        await audio_router.invalidate_voice(model_id=None, ref_audio_path=str(wav_path))
        if prev_sha and prev_sha != sha256:
            prev_path = voice_wav_path(prev_sha).resolve()
            await audio_router.invalidate_voice(model_id=None, ref_audio_path=str(prev_path))

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="voice")
    logger.info(
        "[AUDIO] Registered voice %r (owner=%s, %d bytes, %.2fs, %dHz, ref_text=%s, overwrite=%s)",
        clean_name, clean_owner, len(raw), duration_s, sample_rate, clean_ref_text is not None, existed,
    )
    body = VoiceRegisterResponse(
        model=clean_model,
        name=clean_name,
        bytes=len(raw),
        duration_s=duration_s,
        sample_rate=int(sample_rate),
        has_ref_text=clean_ref_text is not None,
        sha256=sha256,
        owner_app=clean_owner,
        acoustics=(
            TranscriptionAcoustics(**acoustics_dict)
            if isinstance(acoustics_dict, dict) and acoustics_dict
            else None
        ),
    )
    return Response(
        content=body.model_dump_json(),
        status_code=200 if existed else 201,
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


async def _delete_managed_voice(
    request: Request, *, name: str, model: Optional[str] = None
) -> Response:
    router = request.app.state.router_instance
    if model is not None:
        model_config = router.app_config.get_model_config(model)
        if model_config is None:
            raise HTTPException(status_code=404, detail=f"Unknown TTS model: {model!r}")
        cfg = config_dict(model_config.config)
        info = effective_audio_info(model_config.provider, cfg, model_id=model, router=router)
        if info is None or info.get("kind") != "tts":
            raise HTTPException(status_code=400, detail=f"Model {model!r} does not support TTS speech")

    try:
        clean_name = validate_voice_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    all_builtins = _all_builtin_tts_speakers(router)
    collision = all_builtins.get(clean_name.lower())
    if collision is not None:
        _spk, spk_model = collision
        raise HTTPException(
            status_code=422,
            detail=f"Cannot delete built-in speaker {clean_name!r} on {spk_model!r}",
        )

    db = get_db(request)
    async with get_voice_io_lock(request):
        existing = await db_get_voice(db, clean_name)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Voice {clean_name!r} not found")

        sha256 = str(existing["sha256"])
        # Validate target path before mutating DB so symlink/escape refusal leaves DB intact.
        try:
            _base, _shard, wav_path_raw = _ensure_safe_voice_target(sha256)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_wav_str = str(wav_path_raw.resolve())
        db_mutated = False
        try:
            deleted = await db_delete_voice(db, clean_name)
            if deleted is None:
                raise HTTPException(status_code=404, detail=f"Voice {clean_name!r} not found")
            db_mutated = True

            voice = deleted["voice"]
            remaining_refs = int(deleted["remaining_sha256_refs"])

            if remaining_refs == 0:
                try:
                    await asyncio.to_thread(unlink_voice_wav, sha256)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if db_mutated:
                registry = get_voice_registry(request)
                await registry.sync_from_db(db)

    audio_router = get_audio_router(request)
    if hasattr(audio_router, "invalidate_voice"):
        await audio_router.invalidate_voice(
            model_id=None, ref_audio_path=resolved_wav_str
        )

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="voice")
    logger.info("[AUDIO] Deleted voice %r (remaining_sha_refs=%d)", voice["name"], remaining_refs)
    body = VoiceDeleteResponse(deleted=True, model=model, name=voice["name"])
    return Response(
        content=body.model_dump_json(),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


@audio_api_router.delete(
    "/voices/{name}",
    response_model=VoiceDeleteResponse,
    summary="Delete Named Voice",
    description=(
        "Delete a managed named voice globally, unlink its WAV if no other voice "
        "references the same content hash, and evict cached tensors across all "
        "loaded TTS models."
    ),
)
async def delete_voice_global(name: str, request: Request):
    return await _delete_managed_voice(request, name=name, model=None)


@audio_api_router.delete(
    "/voices/{model:path}/{name}",
    response_model=VoiceDeleteResponse,
    summary="Delete Named Voice (Model-Scoped Compat)",
    description=(
        "Delete a managed named voice (backward-compatible path accepting `{model}`). "
        "Voices are model-agnostic; deletes the voice globally and evicts cached "
        "tensors across all loaded TTS models."
    ),
)
async def delete_voice_with_model(model: str, name: str, request: Request):
    return await _delete_managed_voice(request, name=name, model=model)
