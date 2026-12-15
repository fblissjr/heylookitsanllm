"""Strict wire schemas for native STT (/v1/audio/transcriptions) and TTS (/v1/audio/speech)."""
from __future__ import annotations

import math
import re
from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from ..config import SEED_MAX

# Request limits enforced by the validators and published via engine.audio.limits.
# Derived in one place so discovery and validation never drift apart.
MAX_STT_AUDIO_BYTES = 32 * 1024 * 1024
MAX_REF_AUDIO_BYTES = 16 * 1024 * 1024
MAX_TTS_INPUT_CHARS = 8192
MAX_REF_TEXT_CHARS = 2048
MAX_INSTRUCT_CHARS = 512
MAX_VOICE_NAME_CHARS = 128
MAX_PROSODY_AXES = 16
MAX_PROSODY_AXIS_NAME_CHARS = 64
PROSODY_WEIGHT_MIN = -2.0
PROSODY_WEIGHT_MAX = 2.0
_PROSODY_AXIS_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")


def base64_chars(n_bytes: int) -> int:
    return (n_bytes + 2) // 3 * 4


def stt_limits() -> dict:
    return {
        "max_audio_bytes": MAX_STT_AUDIO_BYTES,
    }


STREAMING_INTERVAL_MIN_S = 0.08
STREAMING_INTERVAL_MAX_S = 2.0


def tts_limits() -> dict:
    return {
        "max_input_chars": MAX_TTS_INPUT_CHARS,
        "max_ref_audio_bytes": MAX_REF_AUDIO_BYTES,
        "max_ref_text_chars": MAX_REF_TEXT_CHARS,
        "max_instruct_chars": MAX_INSTRUCT_CHARS,
        "max_prosody_axes": MAX_PROSODY_AXES,
        "prosody_weight_min": PROSODY_WEIGHT_MIN,
        "prosody_weight_max": PROSODY_WEIGHT_MAX,
        "streaming_interval_min_s": STREAMING_INTERVAL_MIN_S,
        "streaming_interval_max_s": STREAMING_INTERVAL_MAX_S,
    }


class AudioRefSource(BaseModel):
    """Reference audio payload for voice cloning.

    Mirrors EmbeddingSource / AudioBlock's media policy: only base64 or
    HTTP(S) URL sources are accepted. Raw server filesystem paths are never
    accepted over the wire; server-side named voices use ``voice``.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["base64", "url"]
    media_type: Optional[str] = Field(default=None, max_length=128)
    data: Optional[str] = Field(
        default=None,
        max_length=base64_chars(MAX_REF_AUDIO_BYTES),
    )
    url: Optional[str] = Field(default=None, max_length=8192)

    @model_validator(mode="after")
    def _validate_payload(self) -> "AudioRefSource":
        if self.type == "base64":
            if not self.data or self.url is not None:
                raise ValueError("base64 ref_audio requires data and no url")
            if self.media_type is not None and not self.media_type.startswith("audio/"):
                raise ValueError("ref_audio media_type must be an audio/* MIME type")
        else:
            if not self.url or self.data is not None:
                raise ValueError("url ref_audio requires url and no data")
            scheme = urlsplit(self.url).scheme.lower()
            if scheme not in ("http", "https"):
                raise ValueError("url ref_audio requires an http or https URL (local paths are forbidden)")
            if self.media_type is not None and not self.media_type.startswith("audio/"):
                raise ValueError("ref_audio media_type must be an audio/* MIME type")
        return self


def _validate_prosody_mapping(
    mapping: dict[str, StrictFloat | StrictInt],
    field_name: str,
) -> None:
    if len(mapping) > MAX_PROSODY_AXES:
        raise ValueError(f"{field_name} supports at most {MAX_PROSODY_AXES} axes per request")
    for k, v in mapping.items():
        if (
            not isinstance(k, str)
            or len(k) > MAX_PROSODY_AXIS_NAME_CHARS
            or not _PROSODY_AXIS_RE.match(k)
        ):
            raise ValueError(f"Invalid {field_name} axis name: {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{field_name} weight for {k!r} must be a finite number")
        fv = float(v)
        if fv < PROSODY_WEIGHT_MIN or fv > PROSODY_WEIGHT_MAX:
            raise ValueError(
                f"{field_name} weight for {k!r} must be between "
                f"{PROSODY_WEIGHT_MIN} and {PROSODY_WEIGHT_MAX}"
            )


class SpeechRequest(BaseModel):
    """JSON body for POST /v1/audio/speech (strict extra='forbid')."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=256)
    input: str = Field(min_length=1, max_length=MAX_TTS_INPUT_CHARS)
    voice: Optional[str] = Field(default=None, max_length=MAX_VOICE_NAME_CHARS)
    response_format: Literal["pcm", "wav"] = Field(default="pcm")
    stream: bool = Field(default=True)
    ref_audio: Optional[AudioRefSource] = Field(default=None)
    ref_text: Optional[str] = Field(default=None, max_length=MAX_REF_TEXT_CHARS)
    instruct: Optional[str] = Field(default=None, max_length=MAX_INSTRUCT_CHARS)
    prosody: Optional[dict[str, StrictFloat | StrictInt]] = Field(default=None)
    prosody_end: Optional[dict[str, StrictFloat | StrictInt]] = Field(default=None)
    language: Optional[str] = Field(default=None, max_length=64)
    temperature: Optional[float] = Field(default=None, ge=0.05, le=2.0)
    top_k: Optional[StrictInt] = Field(
        default=None,
        ge=0,
        le=2048,
        description="Talker top-k cutoff (`0` disables top-k; omit for model default `50`).",
    )
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    subtalker_temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Code-predictor (codebooks 1..15) temperature (`0.0` = greedy acoustic "
            "texture for tighter timbre consistency; omit to inherit Talker `temperature` "
            "or checkpoint `subtalker_temperature`)."
        ),
    )
    subtalker_top_k: Optional[StrictInt] = Field(
        default=None,
        ge=0,
        le=2048,
        description=(
            "Code-predictor top-k cutoff (`0` disables; omit to inherit Talker `top_k` "
            "or checkpoint `subtalker_top_k`)."
        ),
    )
    subtalker_top_p: Optional[float] = Field(
        default=None,
        ge=0.05,
        le=1.0,
        description=(
            "Code-predictor nucleus threshold (omit to inherit Talker `top_p` or "
            "checkpoint `subtalker_top_p`)."
        ),
    )
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=3.0)
    streaming_interval: Optional[float] = Field(
        default=None, ge=STREAMING_INTERVAL_MIN_S, le=STREAMING_INTERVAL_MAX_S
    )
    seed: Optional[StrictInt] = Field(
        default=None,
        ge=0,
        le=SEED_MAX,
        description=(
            "Sampling seed, `0` to `4294967294`. Omit for a fresh random draw on each "
            "request; pass an integer for reproducible synthesis without mutating global "
            "RNG state or invalidating voice/prefix caches."
        ),
    )

    @model_validator(mode="after")
    def _validate_combinations(self) -> "SpeechRequest":
        if not self.input.strip():
            raise ValueError("input must contain non-whitespace text")
        if self.stream and self.response_format != "pcm":
            raise ValueError(
                "streaming speech supports response_format='pcm' only; "
                "set stream=false for response_format='wav'"
            )
        if self.ref_text is not None and self.ref_audio is None:
            raise ValueError("ref_text requires ref_audio")
        if self.ref_text is not None and not self.ref_text.strip():
            raise ValueError("ref_text must not be blank when provided")
        if self.instruct is not None and not self.instruct.strip():
            raise ValueError("instruct must not be blank when provided")
        if self.prosody is not None:
            _validate_prosody_mapping(self.prosody, "prosody")
        if self.prosody_end is not None:
            _validate_prosody_mapping(self.prosody_end, "prosody_end")
        if self.language is not None and not self.language.strip():
            raise ValueError("language must not be blank when provided")
        return self


class TranscriptionPerformance(BaseModel):
    latency_ms: float
    rtf: float
    model: str


class TranscriptionAcoustics(BaseModel):
    rms_db: float
    peak_db: float
    voiced_s: float
    voiced_ratio: float
    pause_ratio: float
    f0_median_hz: Optional[float] = Field(default=None)
    f0_iqr_st: Optional[float] = Field(default=None)
    hf_lf_db: Optional[float] = Field(default=None)
    words_per_sec: Optional[float] = Field(default=None)


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    duration_s: float
    performance: TranscriptionPerformance
    acoustics: Optional[TranscriptionAcoustics] = Field(default=None)


class VoiceRegisterResponse(BaseModel):
    model: Optional[str] = Field(default=None)
    name: str
    bytes: int
    duration_s: float
    sample_rate: int
    has_ref_text: bool
    sha256: str
    owner_app: str = Field(default="user")
    acoustics: Optional[TranscriptionAcoustics] = Field(default=None)


class VoiceItem(BaseModel):
    name: str
    bytes: int
    duration_s: float
    sample_rate: int
    has_ref_text: bool
    sha256: str
    owner_app: str = Field(default="user")
    acoustics: Optional[TranscriptionAcoustics] = Field(default=None)
    created_at: str
    updated_at: str
    last_used_at: Optional[str] = Field(default=None)


class VoiceListResponse(BaseModel):
    voices: list[VoiceItem] = Field(default_factory=list)
    total: int = Field(default=0)


class VoiceDeleteResponse(BaseModel):
    deleted: bool
    model: Optional[str] = Field(default=None)
    name: str
