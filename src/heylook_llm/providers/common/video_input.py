# src/heylook_llm/providers/common/video_input.py
"""Bounded video input preparation for MLX chat requests (Phase 4).

Supports two paths with zero ffmpeg overhead for frame bursts:
1. ``frames`` (zero-MP4 burst): decodes ordered frame data/image URLs in parallel
   via ``BatchVisionProcessor``, aligns mismatched frame dimensions cleanly to
   frame 0, stacks into a ``(T, 3, H, W)`` uint8 NumPy array handed directly to
   ``mlx_vlm.utils.prepare_inputs(..., videos=[arr], fps=[...], video_metadata=[...])``.
2. ``base64`` / ``url`` clip: decodes or SSRF-downloads bounded clip bytes
   (<= ``MAX_REMOTE_VIDEO_BYTES``) into a scoped ``TemporaryDirectory`` file
   deleted immediately after ``prepare_inputs`` finishes.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import mimetypes
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image

from ...utils import MAX_REMOTE_VIDEO_BYTES, _download_remote_media_bytes
from ..base import InvalidGenerationRequest


@dataclass(frozen=True)
class PreparedVideo:
    """One video input ready for ``mlx_vlm.utils.prepare_inputs``."""

    value: Any  # np.ndarray (T, 3, H, W) uint8 for frames, or str temp path for clip
    fps: float | None
    content_key: str
    is_frames: bool
    num_frames: int | None = None


def _decode_data_url_bytes(url: str) -> tuple[bytes, str]:
    header, _, payload = url.partition(",")
    if not payload or ";base64" not in header.lower():
        raise ValueError("video data URI must be base64-encoded")
    mime = header[5:].split(";", 1)[0].strip().lower() or "video/mp4"
    raw = base64.b64decode(payload, validate=True)
    return raw, mime


def _safe_video_suffix(media_type: str | None) -> str:
    mt = (media_type or "").split(";", 1)[0].strip().lower()
    if mt == "video/mp4":
        return ".mp4"
    if mt == "video/webm":
        return ".webm"
    if mt == "video/quicktime":
        return ".mov"
    if mt == "video/x-matroska":
        return ".mkv"
    ext = mimetypes.guess_extension(mt) if mt.startswith("video/") else None
    return ext if ext and ext.startswith(".") and len(ext) <= 6 else ".mp4"


def _frames_to_tchw(images: Sequence[Image.Image]) -> np.ndarray:
    if not images:
        raise ValueError("video frames list is empty")
    ref_w, ref_h = images[0].size
    arrays: list[np.ndarray] = []
    for img in images:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        if rgb.size != (ref_w, ref_h):
            rgb = rgb.resize((ref_w, ref_h), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.uint8)  # (H, W, 3)
        arrays.append(np.transpose(arr, (2, 0, 1)))  # (3, H, W)
    return np.stack(arrays, axis=0)  # (T, 3, H, W)


def _hash_video_payload(kind: str, raw: bytes, fps: float | None, extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(f"vid_v1:{kind}:{fps if fps is not None else 'default'}:{extra}:".encode("utf-8"))
    h.update(raw)
    return h.hexdigest()


@contextmanager
def prepare_video_inputs(
    video_parts: Sequence[Any],
    batch_vision_processor: Any,
    *,
    default_fps: float = 2.0,
) -> Iterator[list[PreparedVideo]]:
    """Decode ``InputVideo`` parts into arrays / scoped temp files for ``prepare_inputs``."""
    if not video_parts:
        yield []
        return

    with tempfile.TemporaryDirectory(prefix="heylook-video-") as tmp_dir:
        prepared: list[PreparedVideo] = []
        total_clip_bytes = 0
        total_frame_pixels = 0
        from ...utils import MAX_REQUEST_DECODED_PIXELS, PixelBudget

        frame_pixel_budget = PixelBudget(MAX_REQUEST_DECODED_PIXELS)

        for idx, vp in enumerate(video_parts):
            fps = getattr(vp, "fps", None)
            frames = getattr(vp, "frames", None)
            data = getattr(vp, "data", None)
            url = getattr(vp, "url", None)
            media_type = getattr(vp, "media_type", None)

            if frames:
                try:
                    try:
                        pil_frames = batch_vision_processor.load_images_parallel(
                            list(frames), pixel_budget=frame_pixel_budget
                        )
                    except TypeError:
                        pil_frames = batch_vision_processor.load_images_parallel(list(frames))
                    total_frame_pixels += sum(im.width * im.height for im in pil_frames)
                    if total_frame_pixels > MAX_REQUEST_DECODED_PIXELS:
                        raise ValueError(
                            f"Cumulative decoded video frame pixels ({total_frame_pixels:,}) "
                            f"exceeds request limit ({MAX_REQUEST_DECODED_PIXELS:,})"
                        )
                    arr = _frames_to_tchw(pil_frames)
                except Exception as exc:  # noqa: BLE001
                    raise InvalidGenerationRequest(
                        f"Video {idx + 1} frame(s) could not be decoded: {exc}"
                    ) from exc
                eff_fps = float(fps) if fps is not None else float(default_fps)
                key = _hash_video_payload(
                    "frames",
                    arr.tobytes(),
                    eff_fps,
                    extra=f"{arr.shape[0]}x{arr.shape[2]}x{arr.shape[3]}",
                )
                prepared.append(
                    PreparedVideo(
                        value=arr,
                        fps=eff_fps,
                        content_key=key,
                        is_frames=True,
                        num_frames=int(arr.shape[0]),
                    )
                )
                continue

            # Clip file path (base64, data URI, or SSRF-checked http(s) URL)
            try:
                if data:
                    raw = base64.b64decode(data, validate=True)
                    mt = media_type or "video/mp4"
                elif url and url.startswith("data:"):
                    raw, mt = _decode_data_url_bytes(url)
                elif url and (url.startswith("http://") or url.startswith("https://")):
                    raw = _download_remote_media_bytes(
                        url,
                        max_bytes=MAX_REMOTE_VIDEO_BYTES,
                        label="video",
                        timeout=30,
                    )
                    mt = media_type or "video/mp4"
                else:
                    raise ValueError(
                        "Unsupported video URL (local file paths are not allowed; "
                        "use frames, base64, data: URI, or http(s) URL)"
                    )
            except (ValueError, OSError, binascii.Error) as exc:
                raise InvalidGenerationRequest(
                    f"Video {idx + 1} could not be read: {exc}"
                ) from exc

            if not raw or len(raw) > MAX_REMOTE_VIDEO_BYTES:
                raise InvalidGenerationRequest(
                    f"Video {idx + 1} is empty or exceeds {MAX_REMOTE_VIDEO_BYTES // (1024 * 1024)} MiB limit"
                )
            total_clip_bytes += len(raw)
            if total_clip_bytes > MAX_REMOTE_VIDEO_BYTES * 2:
                raise InvalidGenerationRequest(
                    f"Total video payload exceeds {(MAX_REMOTE_VIDEO_BYTES * 2) // (1024 * 1024)} MiB limit"
                )

            suffix = _safe_video_suffix(mt)
            clip_path = Path(tmp_dir) / f"clip-{idx}{suffix}"
            clip_path.write_bytes(raw)
            key = _hash_video_payload("clip", raw, float(fps) if fps is not None else None)
            prepared.append(
                PreparedVideo(
                    value=str(clip_path),
                    fps=float(fps) if fps is not None else None,
                    content_key=key,
                    is_frames=False,
                    num_frames=None,
                )
            )
        yield prepared
