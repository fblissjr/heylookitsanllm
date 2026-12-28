# src/heylook_llm/models/_primitives/processor.py
"""Native multimodal processor utilities (zero ``mlx_vlm`` / ``providers/`` imports).

Replaces ``mlx_vlm.utils.{get_model_path,prepare_inputs,load_image,load_audio,
load_video,resolve_video_sampling,StoppingCriteria}``, ``mlx_vlm.prompt_utils.
apply_chat_template``, and ``gemma4_vision.trim_visual_padding``. MLX imports
stay lazy inside tensor-converting functions so pure-Python / CPU-only callers
can import formatting and path helpers without touching Metal.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, fields
from functools import lru_cache
import inspect
from io import BytesIO
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
from PIL import Image, ImageOps
import requests

from .detokenizer import NaiveStreamingDetokenizer, detokenizer_class_for_tokenizer

logger = logging.getLogger(__name__)

VISUAL_PATCH_KEYS: tuple[tuple[str, str], ...] = (
    ("pixel_values", "image_position_ids"),
    ("pixel_values_videos", "video_position_ids"),
)

_IMAGE_ITEM_TYPES = ("image", "image_url", "input_image")
_VIDEO_ITEM_TYPES = ("video", "input_video", "video_url")
_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")

# Message layout rules for owned native families (plus text-only fallback for
# everything else). Gemma 4 expects image markers before text and flattens
# assistant content to a string; Qwen / Mistral5 / Muse Glimmer expect
# image-first list content across roles.
_MODEL_MESSAGE_FORMAT: dict[str, str] = {
    "gemma4": "list_with_image_type_text",
    "gemma4_unified": "list_with_image_type_text",
    "embedding_gemma2": "list_with_image_type_text",
    "qwen3_5": "list_with_image_first",
    "qwen3_5_moe": "list_with_image_first",
    "qwen4": "list_with_image_first",
    "qwen4_exp": "list_with_image_first",
    "qwen4_moe": "list_with_image_first",
    "qwen3_vl": "list_with_image_first",
    "qwen3_vl_moe": "list_with_image_first",
    "qwen2_5_vl": "list_with_image_first",
    "qwen2_vl": "list_with_image",
    "mistral5": "list_with_image_first",
    "nemochonk": "list_with_image_first",
    "mistral_large5": "list_with_image_first",
    "muse_glimmer": "list_with_image_first",
    "pixtral": "list_with_image_type_text",
}

_VIDEO_CAPABLE_MODEL_TYPES = frozenset(
    {
        "gemma4",
        "gemma4_unified",
        "embedding_gemma2",
        "muse_glimmer",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4",
        "qwen4_exp",
        "qwen4_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen2_5_vl",
        "qwen2_vl",
    }
)


def resolve_model_path(
    path_or_repo: str | Path,
    *,
    revision: Optional[str] = None,
    force_download: bool = False,
) -> Path:
    """Resolve a local checkpoint path or download a Hugging Face repo snapshot."""
    candidate = Path(str(path_or_repo)).expanduser()
    if candidate.exists():
        return candidate
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            str(path_or_repo),
            revision=revision,
            force_download=force_download,
        )
    )


def load_chat_template(tokenizer: Any, model_path: str | Path) -> Any:
    """Apply a chat template file from ``model_path`` onto ``tokenizer`` when present."""
    model_dir = Path(model_path)
    chat_template_json = model_dir / "chat_template.json"
    chat_template_jinja = model_dir / "chat_template.jinja"

    if chat_template_json.is_file():
        template_data = json.loads(chat_template_json.read_text(encoding="utf-8"))
        tokenizer.chat_template = template_data["chat_template"]
    elif chat_template_jinja.is_file():
        tokenizer.chat_template = chat_template_jinja.read_text(encoding="utf-8")

    return tokenizer


def to_mlx(data: dict[str, Any]) -> dict[str, Any]:
    """Convert NumPy / array-like values in a processor output dict to ``mx.array``."""
    import mlx.core as mx

    result: dict[str, Any] = {}
    for key, value in data.items():
        if value is None or isinstance(value, mx.array):
            result[key] = value
        elif isinstance(value, np.ndarray):
            result[key] = mx.array(value)
        elif isinstance(value, list):
            try:
                result[key] = mx.array(np.array(value))
            except (ValueError, TypeError):
                result[key] = value
        else:
            result[key] = value
    return result


def resolve_eos_token_ids(eos_token_ids: Any, tokenizer: Any) -> List[int]:
    """Union configured EOS token ids with the tokenizer's own EOS ids."""
    resolved: List[int] = []
    for source in (
        eos_token_ids,
        getattr(tokenizer, "eos_token_ids", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(source, int):
            source = [source]
        if not isinstance(source, (list, tuple, set)):
            continue
        for token_id in source:
            if isinstance(token_id, int) and token_id not in resolved:
                resolved.append(token_id)
    return resolved


class StoppingCriteria:
    """EOS stopping criteria attached to native processors/tokenizers."""

    def __init__(
        self,
        eos_token_ids: Any,
        tokenizer: Any = None,
        additional_eos_token_ids: Optional[List[int]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.additional_eos_token_ids = list(
            dict.fromkeys(additional_eos_token_ids or ())
        )
        self.eos_token_ids: List[int] = []
        self.reset(eos_token_ids)

    def add_eos_token_ids(self, new_eos_token_ids: Union[int, str, List[Any], None] = None) -> None:
        if new_eos_token_ids is None:
            return
        if self.tokenizer is None:
            raise ValueError("Processor is not provided")
        if isinstance(new_eos_token_ids, (str, int)):
            new_eos_token_ids = [new_eos_token_ids]
        resolved = []
        for token in new_eos_token_ids:
            if isinstance(token, int):
                resolved.append(token)
            elif isinstance(token, str):
                resolved.append(
                    self.tokenizer.encode(" " + token, add_special_tokens=False)[-1]
                )
        self.eos_token_ids.extend(resolved)

    def reset(self, eos_token_ids: Any = None) -> None:
        resolved = resolve_eos_token_ids(eos_token_ids, self.tokenizer)
        resolved.extend(
            token_id
            for token_id in self.additional_eos_token_ids
            if token_id not in resolved
        )
        if getattr(self, "eos_token_ids", None) != resolved:
            self.eos_token_ids = resolved

    def __call__(self, input_ids: Any) -> bool:
        return input_ids in self.eos_token_ids


def attach_processor_detokenizer(
    processor: Any,
    model_path: str | Path,
    *,
    eos_token_ids: Any = None,
) -> Any:
    """Attach a streaming ``detokenizer`` and ``StoppingCriteria`` to ``processor``."""
    tokenizer_obj = (
        processor.tokenizer if hasattr(processor, "tokenizer") else processor
    )
    detokenizer_class = detokenizer_class_for_tokenizer(model_path, tokenizer_obj)
    if detokenizer_class is None:
        detokenizer_class = NaiveStreamingDetokenizer

    try:
        processor.detokenizer = detokenizer_class(tokenizer_obj)
    except AttributeError:
        return processor

    criteria = StoppingCriteria(
        eos_token_ids,
        tokenizer_obj,
        additional_eos_token_ids=getattr(processor, "additional_eos_token_ids", ()),
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.stopping_criteria = criteria
    else:
        processor.stopping_criteria = criteria
    return processor


def trim_visual_padding(inputs: Any) -> Any:
    """Drop trailing patch slots that no image or video frame uses (position id ``-1``)."""
    if not isinstance(inputs, dict):
        return inputs
    import mlx.core as mx

    if not isinstance(getattr(mx, "array", None), type):
        return inputs
    for values, positions in VISUAL_PATCH_KEYS:
        ids = inputs.get(positions)
        val = inputs.get(values)
        if (
            isinstance(ids, list)
            and isinstance(val, list)
            and len(ids) == len(val)
            and ids
        ):
            new_vals = list(val)
            new_ids = list(ids)
            changed = False
            for idx, (v_i, p_i) in enumerate(zip(val, ids)):
                if (
                    isinstance(p_i, mx.array)
                    and isinstance(v_i, mx.array)
                    and p_i.ndim in (2, 3)
                    and v_i.ndim == p_i.ndim
                    and v_i.shape[-2] == p_i.shape[-2]
                ):
                    n_i = int(mx.sum(mx.all(p_i != -1, axis=-1), axis=-1).max().item())
                    if 0 < n_i < p_i.shape[-2]:
                        new_vals[idx] = v_i[..., :n_i, :]
                        new_ids[idx] = p_i[..., :n_i, :]
                        changed = True
            if changed:
                inputs[values] = new_vals
                inputs[positions] = new_ids
            continue
        if (
            not isinstance(ids, mx.array)
            or not isinstance(val, mx.array)
            or ids.ndim not in (3, 4)
            or val.ndim != ids.ndim
            or val.shape[-2] != ids.shape[-2]
        ):
            continue
        n = int(mx.sum(mx.all(ids != -1, axis=-1), axis=-1).max().item())
        if 0 < n < ids.shape[-2]:
            inputs[values] = val[..., :n, :]
            inputs[positions] = ids[..., :n, :]
    return inputs


# ---------------------------------------------------------------------------
# Media loading & video sampling
# ---------------------------------------------------------------------------


def load_image(
    image_source: Union[str, Path, BytesIO, Image.Image],
    timeout: int = 10,
    *,
    mode: str = "RGB",
) -> Image.Image:
    """Load an image from a URL, file path, data URI, BytesIO, or PIL Image."""
    original_source = image_source
    try:
        if isinstance(image_source, Image.Image):
            image = image_source
        elif not isinstance(image_source, (str, Path, BytesIO)):
            raise ValueError(
                f"Unsupported image source type: {type(image_source).__name__}"
            )
        else:
            if isinstance(image_source, str) and image_source.startswith("data:image/"):
                if "," not in image_source:
                    raise ValueError(
                        "Invalid data URI format - missing comma separator"
                    )
                _, data = image_source.split(",", 1)
                image_source = BytesIO(base64.b64decode(data))
            if isinstance(image_source, str) and image_source.startswith(
                ("http://", "https://")
            ):
                with requests.get(
                    image_source, stream=True, timeout=timeout
                ) as response:
                    response.raise_for_status()
                    image_source = BytesIO(response.content)
            image = Image.open(image_source)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to load image from {original_source}: {exc}") from exc

    image = ImageOps.exif_transpose(image)
    return image.convert(mode)


def resize_image(img: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    if max_size[0] <= 0 or max_size[1] <= 0:
        raise ValueError("resize target dimensions must be positive")
    ratio = min(max_size[0] / img.width, max_size[1] / img.height)
    new_size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
    return img.resize(new_size)


def process_image(img: Any, resize_shape: Any, image_processor: Any) -> Image.Image:
    if isinstance(img, (str, Path)):
        img = load_image(img)
    if hasattr(img, "mode") and img.mode != "RGB":
        img = img.convert("RGB")
    if resize_shape is not None:
        if image_processor is not None and hasattr(image_processor, "preprocess") and hasattr(image_processor, "patch_size"):
            warnings.warn(
                f"resize_shape={resize_shape} is ignored because "
                f"{type(image_processor).__name__} handles its own image sizing."
            )
        else:
            img = resize_image(img, resize_shape)
    return img


def load_audio(file: Any, sr: int, timeout: int = 10) -> np.ndarray:
    """Decode audio from a URL, file path, or NumPy array into 1D float32 mono."""
    if isinstance(file, np.ndarray):
        audio = file.astype(np.float32, copy=False)
        return audio.mean(axis=1) if audio.ndim > 1 else audio

    from mlx_audio.audio_io import read as read_audio
    from mlx_audio.utils import resample_audio

    if isinstance(file, Path):
        file = str(file)
    if isinstance(file, str) and file.startswith(("http://", "https://")):
        try:
            response = requests.get(file, stream=True, timeout=timeout)
            response.raise_for_status()
            audio, sample_rate = read_audio(BytesIO(response.content), dtype="float32")
        except Exception as exc:
            raise ValueError(f"Failed to load audio from URL: {file}: {exc}") from exc
    else:
        audio, sample_rate = read_audio(file, dtype="float32")

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        source = file if isinstance(file, str) else "the audio data"
        raise ValueError(f"Decoding {source} returned no samples")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != sr:
        audio = resample_audio(audio, sample_rate, sr)
    return np.asarray(audio, dtype=np.float32)


@dataclass(frozen=True)
class VideoSampling:
    fps: Optional[float] = None
    nframes: Optional[int] = None
    min_frames: Optional[int] = None
    max_frames: Optional[int] = None
    frame_factor: Optional[int] = None

    def merge(self, fallback: "VideoSampling") -> "VideoSampling":
        return VideoSampling(
            **{
                f.name: (
                    getattr(self, f.name)
                    if getattr(self, f.name) is not None
                    else getattr(fallback, f.name)
                )
                for f in fields(self)
            }
        )


DEFAULT_VIDEO_SAMPLING = VideoSampling(
    fps=2.0, min_frames=4, max_frames=768, frame_factor=2
)
_VIDEO_SAMPLING_FIELDS = tuple(f.name for f in fields(VideoSampling))


@dataclass
class VideoMetadata:
    total_num_frames: int
    fps: float
    frames_indices: List[int]
    width: Optional[int] = None
    height: Optional[int] = None
    duration: Optional[float] = None

    @property
    def timestamps(self) -> List[float]:
        return [idx / self.fps for idx in self.frames_indices]

    @property
    def sampled_fps(self) -> float:
        return len(self.frames_indices) / max(self.total_num_frames, 1e-6) * self.fps


def load_video(
    video_path: str,
    sampling: Optional[VideoSampling] = None,
    frame_sampler: Any = None,
    **sampling_kwargs: Any,
) -> Tuple[np.ndarray, VideoMetadata]:
    """Read a video file as a ``(T, C, H, W)`` uint8 NumPy array with metadata."""
    import cv2

    if sampling_kwargs:
        unknown = set(sampling_kwargs) - set(_VIDEO_SAMPLING_FIELDS)
        if unknown:
            raise TypeError(
                f"load_video() got unexpected keyword arguments: {sorted(unknown)}"
            )
        sampling = (sampling or VideoSampling()).merge(VideoSampling(**sampling_kwargs))
    resolved = (sampling or VideoSampling()).merge(DEFAULT_VIDEO_SAMPLING)
    fps = resolved.fps
    nframes = resolved.nframes
    min_frames = resolved.min_frames
    max_frames = resolved.max_frames
    frame_factor = resolved.frame_factor

    if video_path.startswith("file://"):
        video_path = video_path[7:]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / video_fps

    def _round(n: float) -> int:
        return round(n / frame_factor) * frame_factor

    def _floor(n: float) -> int:
        return math.floor(n / frame_factor) * frame_factor

    def _ceil(n: float) -> int:
        return math.ceil(n / frame_factor) * frame_factor

    used_frame_sampler = False
    if nframes is not None:
        n = _round(nframes)
        indices = np.linspace(0, total_frames - 1, n).round().astype(int)
    elif frame_sampler is not None:
        used_frame_sampler = True
        source_metadata = VideoMetadata(
            total_num_frames=total_frames,
            fps=video_fps,
            frames_indices=list(range(total_frames)),
            width=width,
            height=height,
            duration=duration,
        )
        indices = np.asarray(
            frame_sampler(source_metadata, fps=fps, max_frames=max_frames), dtype=int
        ).reshape(-1)
        n = len(indices)
    else:
        lo = _ceil(min_frames)
        hi = _floor(min(max_frames, total_frames))
        n = total_frames / video_fps * fps
        n = min(max(n, lo), hi, total_frames)
        n = _floor(n)
        indices = np.linspace(0, total_frames - 1, n).round().astype(int)
    if not used_frame_sampler and not (frame_factor <= n <= total_frames):
        cap.release()
        raise ValueError(
            f"nframes must be in [{frame_factor}, {total_frames}], got {n}."
        )
    if n == 0 or np.any(indices < 0) or np.any(indices >= total_frames):
        cap.release()
        raise ValueError(
            f"Frame indices must be within a non-empty {total_frames}-frame video."
        )
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError("No frames read from the video.")

    video_np = np.transpose(np.stack(frames, axis=0), (0, 3, 1, 2))
    metadata = VideoMetadata(
        total_num_frames=total_frames,
        fps=video_fps,
        frames_indices=indices[: len(frames)].tolist(),
        height=int(video_np.shape[2]),
        width=int(video_np.shape[3]),
        duration=total_frames / video_fps,
    )
    return video_np, metadata


def processor_video_sampling(processor: Any) -> VideoSampling:
    component = getattr(processor, "video_processor", None)
    if component is None:
        return VideoSampling()
    for owner in (component, processor):
        hook = getattr(owner, "video_sampling_defaults", None)
        if callable(hook):
            declared = hook()
            return (
                declared
                if isinstance(declared, VideoSampling)
                else VideoSampling(**declared)
            )
    return VideoSampling(
        **{
            name: getattr(component, name, None)
            for name in ("fps", "min_frames", "max_frames")
        }
    )


def resolve_video_sampling(processor: Any, overrides: Dict[str, Any]) -> VideoSampling:
    explicit = VideoSampling(
        **{
            name: overrides.pop(name)
            for name in _VIDEO_SAMPLING_FIELDS
            if name in overrides
        }
    )
    return explicit.merge(processor_video_sampling(processor)).merge(
        DEFAULT_VIDEO_SAMPLING
    )


@lru_cache(maxsize=128)
def _tokenizer_length_kwargs(cls: type) -> set[str]:
    try:
        params = inspect.signature(cls.__call__).parameters.values()
    except (TypeError, ValueError):
        return set()
    names = {"truncation", "max_length"}
    if any(p.kind == p.VAR_KEYWORD for p in params):
        return names
    return names.intersection(
        p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def process_inputs(
    processor: Any,
    prompts: Any,
    images: Any = None,
    audio: Any = None,
    add_special_tokens: bool = False,
    padding: bool = True,
    padding_side: str = "left",
    return_tensors: str = "mlx",
    **kwargs: Any,
) -> Any:
    process_method = getattr(processor, "process", processor)
    parameters = inspect.signature(process_method).parameters

    args: dict[str, Any] = {
        "text": prompts,
        "images": images,
        "padding": padding,
        "return_tensors": return_tensors,
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if "padding_side" in parameters:
        args["padding_side"] = padding_side
    if "add_special_tokens" in parameters or has_var_kw:
        args["add_special_tokens"] = add_special_tokens

    for param in parameters:
        if param in kwargs:
            args[param] = kwargs.get(param, None)

    if has_var_kw:
        for key in (
            "min_pixels",
            "max_pixels",
            "resized_height",
            "resized_width",
            "max_soft_tokens",
            "max_image_tokens",
        ):
            if kwargs.get(key) is not None:
                args[key] = kwargs[key]

    if audio is not None and len(audio) > 0:
        if "audio" in parameters:
            args["audio"] = audio
        elif "audios" in parameters:
            args["audios"] = audio
        else:
            raise ValueError(
                f"Processor {processor.__class__.__name__} does not support audio parameter"
            )

    try:
        return process_method(**args)
    except TypeError as exc:
        if (
            "add_special_tokens" in args
            and "add_special_tokens" not in parameters
            and "add_special_tokens" in str(exc)
        ):
            retry = dict(args)
            retry.pop("add_special_tokens", None)
            return process_method(**retry)
        raise


def prepare_inputs(
    processor: Any,
    images: Any = None,
    audio: Any = None,
    videos: Any = None,
    prompts: Any = None,
    image_token_index: Optional[int] = None,
    resize_shape: Any = None,
    add_special_tokens: bool = False,
    padding: bool = True,
    padding_side: str = "left",
    pad_to_uniform_size: bool = False,
    return_tensors: str = "mlx",
    **kwargs: Any,
) -> dict[str, Any]:
    """Prepare text or multimodal inputs and convert array outputs to ``mx.array``."""
    import mlx.core as mx

    del image_token_index
    has_images = images is not None and (
        not hasattr(images, "__len__") or len(images) > 0
    )
    has_audio = audio is not None and (not hasattr(audio, "__len__") or len(audio) > 0)
    has_videos = videos is not None and (
        not hasattr(videos, "__len__") or len(videos) > 0
    )
    has_audio_out = kwargs.get("audio_out_codes") is not None

    if not has_images and not has_audio and not has_videos and not has_audio_out:
        tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        if padding and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        inputs = tokenizer(
            prompts,
            add_special_tokens=add_special_tokens,
            padding=padding,
            padding_side=padding_side,
            return_tensors=return_tensors,
            **{
                key: kwargs[key]
                for key in kwargs.keys() & _tokenizer_length_kwargs(type(tokenizer))
            },
        )
        input_ids = (
            inputs.input_ids
            if isinstance(inputs.input_ids, mx.array)
            else mx.array(inputs.input_ids)
        )
        mask = (
            inputs.attention_mask
            if isinstance(inputs.attention_mask, mx.array)
            else mx.array(inputs.attention_mask)
        )
        return {"input_ids": input_ids, "attention_mask": mask}

    if images is not None:
        if not isinstance(images, list):
            images = [images]
        image_processor = getattr(processor, "image_processor", None)
        images = [process_image(img, resize_shape, image_processor) for img in images]

        if len(images) > 1 and pad_to_uniform_size:
            target_size = None
            if image_processor is not None and hasattr(image_processor, "size"):
                size = image_processor.size
                if isinstance(size, tuple):
                    target_size = size
                elif isinstance(size, dict) and "height" in size and "width" in size:
                    target_size = (size["height"], size["width"])
                elif isinstance(size, int):
                    target_size = (size, size)

            if target_size is not None:
                images = [
                    img.resize(
                        (target_size[1], target_size[0]), Image.Resampling.BICUBIC
                    )
                    if img.size != (target_size[1], target_size[0])
                    else img
                    for img in images
                ]
            else:
                max_width = max(img.width for img in images)
                max_height = max(img.height for img in images)
                padded_images = []
                for img in images:
                    if img.width != max_width or img.height != max_height:
                        padded_img = Image.new(
                            "RGB", (max_width, max_height), (255, 255, 255)
                        )
                        padded_img.paste(
                            img,
                            ((max_width - img.width) // 2, (max_height - img.height) // 2),
                        )
                        padded_images.append(padded_img)
                    else:
                        padded_images.append(img)
                images = padded_images

    if audio is not None and len(audio) > 0:
        if not isinstance(audio, list):
            audio = [audio]
        if len(audio) > 1 and not getattr(processor, "supports_multiple_audio", False):
            logger.warning(
                "Single prompt with multiple audio files is not supported yet; using the first audio file."
            )
            audio = audio[:1]
        feature_extractor = getattr(processor, "feature_extractor", None)
        sr = (
            getattr(feature_extractor, "sampling_rate", 16000)
            if feature_extractor is not None
            else 16000
        )
        audio = [load_audio(audio_file, sr=sr) for audio_file in audio]

    video_fps = None
    supplied_video_metadata = kwargs.pop("video_metadata", None)
    video_metadata = None
    if has_videos:
        if not isinstance(videos, list):
            videos = [videos]
        sampling_overrides = {
            name: kwargs.pop(name) for name in _VIDEO_SAMPLING_FIELDS if name in kwargs
        }
        fps_values = sampling_overrides.get("fps")
        if isinstance(fps_values, (list, tuple)) and len(fps_values) != len(videos):
            raise ValueError(
                f"Received {len(fps_values)} fps values for {len(videos)} videos"
            )
        if supplied_video_metadata is not None and len(supplied_video_metadata) != len(
            videos
        ):
            raise ValueError("Expected one video_metadata entry per video.")
        component = getattr(processor, "video_processor", None)
        frame_sampler = (
            getattr(component, "sample_frames", None)
            if getattr(component, "sample_frames_in_loader", False)
            else None
        )
        loaded, video_fps, video_metadata = [], [], []
        for video_index, v in enumerate(videos):
            video_sampling_overrides = dict(sampling_overrides)
            if isinstance(fps_values, (list, tuple)):
                video_sampling_overrides["fps"] = fps_values[video_index]
            sampling = resolve_video_sampling(processor, video_sampling_overrides)
            if isinstance(v, (str, bytes, Path)):
                arr, metadata = load_video(
                    str(v), sampling, frame_sampler=frame_sampler
                )
                logger.info(
                    "video %s: sampled %d of %d frames at %.2f fps (source %.2f fps, %.1fs)",
                    v,
                    len(metadata.frames_indices),
                    metadata.total_num_frames,
                    metadata.sampled_fps,
                    metadata.fps,
                    metadata.duration,
                )
            else:
                arr = v
                metadata = VideoMetadata(
                    total_num_frames=len(v),
                    fps=sampling.fps,
                    frames_indices=list(range(len(v))),
                )
                if supplied_video_metadata is not None:
                    metadata = supplied_video_metadata[video_index]
                    if isinstance(metadata, dict):
                        metadata = VideoMetadata(**metadata)
            loaded.append(arr)
            video_fps.append(metadata.sampled_fps)
            video_metadata.append(metadata)
        videos = loaded

    if hasattr(processor, "tokenizer") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    extra: dict[str, Any] = {}
    if has_videos:
        extra["videos"] = videos
        if video_fps is not None:
            extra["fps"] = video_fps
        if video_metadata is not None:
            extra["video_metadata"] = video_metadata

    try:
        inputs = process_inputs(
            processor,
            prompts=prompts,
            images=images,
            audio=audio,
            add_special_tokens=add_special_tokens,
            padding=padding,
            padding_side=padding_side,
            return_tensors=return_tensors,
            **extra,
            **kwargs,
        )
    except Exception as exc:
        raise ValueError(f"Failed to process inputs with error: {exc}") from exc

    if "images" in inputs:
        inputs["pixel_values"] = inputs["images"]
        inputs.pop("images")

    model_inputs: dict[str, Any] = {}
    attention_mask = inputs.get("attention_mask")
    model_inputs["attention_mask"] = (
        attention_mask
        if attention_mask is None or isinstance(attention_mask, mx.array)
        else mx.array(attention_mask)
    )
    for key, value in inputs.items():
        if key not in model_inputs:
            if value is None or isinstance(value, (str, list, mx.array)):
                model_inputs[key] = value
            else:
                model_inputs[key] = mx.array(value)
    return model_inputs


# ---------------------------------------------------------------------------
# Multimodal chat-template message formatting (zero-MLX)
# ---------------------------------------------------------------------------


def extract_text_from_content(content: Any, *, strip: bool = True) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type", "") in (
                "text",
                "input_text",
                "output_text",
            ):
                text = item.get("text", "") or item.get("content", "")
                if text:
                    text_parts.append(text)
        joined = " ".join(text_parts)
        return joined.strip() if strip else joined
    return str(content) if content else ""


def _get_role_content(item: Any) -> Optional[tuple[str, Any]]:
    if isinstance(item, dict):
        return item.get("role", "user"), item.get("content")
    if hasattr(item, "role") and hasattr(item, "content"):
        return getattr(item, "role", "user"), getattr(item, "content", "")
    return None


def _content_media_count(content: Any, media_types: tuple[str, ...]) -> int:
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for item in content
        if isinstance(item, dict) and item.get("type") in media_types
    )


def _normalize_tool_message(message: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(message)
    tool_calls = normalized.get("tool_calls")
    if (
        normalized.get("role") == "assistant"
        and tool_calls
        and normalized.get("content") is None
    ):
        normalized["content"] = ""
    if tool_calls is None:
        return normalized
    normalized_calls = []
    for tool_call in tool_calls:
        tool_call = dict(tool_call) if isinstance(tool_call, dict) else tool_call
        if isinstance(tool_call, dict) and "function" in tool_call:
            function = dict(tool_call["function"])
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except (json.JSONDecodeError, TypeError):
                    function["arguments"] = {}
            tool_call["function"] = function
        normalized_calls.append(tool_call)
    normalized["tool_calls"] = normalized_calls
    return normalized


def _sort_tool_schema_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sort_tool_schema_keys(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return type(value)(_sort_tool_schema_keys(item) for item in value)
    return value


def _content_parts(prompt: Any, include_images: bool) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(prompt, list) or not include_images:
        text = extract_text_from_content(prompt)
        return [{"type": "text", "text": text, "content": text}], 0
    parts: list[dict[str, Any]] = []
    image_count = 0
    for item in prompt:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind in _IMAGE_ITEM_TYPES:
            parts.append({"type": "image"})
            image_count += 1
        elif kind in ("text", "input_text", "output_text"):
            text = item.get("text") or item.get("content", "")
            if text:
                parts.append({"type": "text", "text": text, "content": text})
    return parts, image_count


def _format_single_vlm_message(
    model_type: str,
    fmt: str,
    prompt: Any,
    role: str,
    *,
    skip_image_token: bool,
    skip_audio_token: bool,
    num_images: int,
    num_audios: int,
    **kwargs: Any,
) -> dict[str, Any]:
    if isinstance(prompt, list):
        explicit_images = _content_media_count(prompt, _IMAGE_ITEM_TYPES)
        if not explicit_images:
            prompt = extract_text_from_content(prompt)
        elif role == "user" and not skip_image_token:
            num_images = max(num_images, explicit_images)

    if model_type in _VIDEO_CAPABLE_MODEL_TYPES and kwargs.get("video"):
        videos = kwargs["video"]
        if not isinstance(videos, list):
            videos = [videos]
        max_pixels = kwargs.get("max_pixels", 224 * 224)
        fps = kwargs.get("fps", 1)
        fps_list = fps if isinstance(fps, list) else [fps] * len(videos)
        if len(fps_list) != len(videos):
            raise ValueError(
                f"Got {len(fps_list)} fps values for {len(videos)} videos."
            )
        content: list[dict[str, Any]] = [
            {"type": "video", "video": v, "max_pixels": max_pixels, "fps": f}
            for v, f in zip(videos, fps_list)
            if role == "user"
        ]
        prompt_parts, explicit_images = _content_parts(
            prompt, role == "user" and not skip_image_token
        )
        if role == "user" and not skip_image_token and num_images > explicit_images:
            content = [{"type": "image"}] * (num_images - explicit_images) + content
        if role == "user" and not skip_audio_token and num_audios > 0:
            content.extend([{"type": "audio"}] * num_audios)
        content.extend(prompt_parts)
        return {"role": role, "content": content}

    content, explicit_images = _content_parts(
        prompt, role == "user" and not skip_image_token
    )
    image_first = fmt in ("list_with_image_first", "list_with_image_type_text")
    if role == "user":
        if not skip_image_token and num_images > explicit_images:
            imgs = [{"type": "image"}] * (num_images - explicit_images)
            content = imgs + content if image_first else content + imgs
        if not skip_audio_token and num_audios > 0:
            auds = [{"type": "audio"}] * num_audios
            if fmt == "list_with_image_type_text":
                content = content + auds
            else:
                content = auds + content if image_first else content + auds

    if fmt == "list_with_image_type_text" and role == "assistant":
        first = content[0] if content else {}
        return {"role": role, "content": first.get("content", first.get("text", ""))}
    return {"role": role, "content": content}


def format_vlm_messages(
    config: Union[Dict[str, Any], Any],
    prompt: Union[str, Dict[str, Any], List[Any]],
    *,
    num_images: int = 0,
    num_audios: int = 0,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Normalize chat messages with model-appropriate image/audio/video markers."""
    cfg = config if isinstance(config, dict) else getattr(config, "__dict__", {})
    model_type = str(cfg.get("model_type") or "").lower()
    fmt = _MODEL_MESSAGE_FORMAT.get(model_type)

    if fmt is None:
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        if isinstance(prompt, dict):
            msg = _normalize_tool_message(prompt)
            msg["content"] = extract_text_from_content(msg.get("content", ""))
            return [msg]
        if isinstance(prompt, list):
            messages: List[Dict[str, Any]] = []
            for item in prompt:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif (rc := _get_role_content(item)) is not None:
                    role, content = rc
                    msg = (
                        _normalize_tool_message(item)
                        if isinstance(item, dict)
                        else {"role": role}
                    )
                    if role != "tool":
                        msg["content"] = extract_text_from_content(content)
                    messages.append(msg)
            return messages
        return [{"role": "user", "content": str(prompt)}]

    messages = []
    if isinstance(prompt, str):
        messages.append(
            _format_single_vlm_message(
                model_type,
                fmt,
                prompt,
                "user",
                skip_image_token=num_images == 0,
                skip_audio_token=num_audios == 0,
                num_images=num_images,
                num_audios=num_audios,
                **kwargs,
            )
        )
    elif isinstance(prompt, dict):
        role = prompt.get("role", "user")
        if "tool_calls" in prompt or "tool_call_id" in prompt or role == "tool":
            messages.append(_normalize_tool_message(prompt))
        else:
            messages.append(
                _format_single_vlm_message(
                    model_type,
                    fmt,
                    prompt["content"],
                    role,
                    skip_image_token=num_images == 0 or role in ("system", "assistant"),
                    skip_audio_token=num_audios == 0 or role in ("system", "assistant"),
                    num_images=num_images,
                    num_audios=num_audios,
                    **kwargs,
                )
            )
    elif isinstance(prompt, list):
        last_user_idx = -1
        explicit_image_counts = [0] * len(prompt)
        for i, p in enumerate(prompt):
            if isinstance(p, str):
                last_user_idx = i
            elif (rc := _get_role_content(p)) is not None:
                role, content = rc
                if role not in ("system", "assistant", "tool"):
                    last_user_idx = i
                if role not in ("system", "assistant") or (
                    isinstance(p, dict) and ("tool_calls" in p or "tool_call_id" in p)
                ):
                    explicit_image_counts[i] = _content_media_count(
                        content, _IMAGE_ITEM_TYPES
                    )
        remaining = max(num_images - sum(explicit_image_counts), 0)
        image_counts = list(explicit_image_counts)
        if remaining and last_user_idx >= 0:
            image_counts[last_user_idx] += remaining
        audio_counts = [0] * len(prompt)
        if last_user_idx >= 0:
            audio_counts[last_user_idx] = num_audios

        for i, p in enumerate(prompt):
            if isinstance(p, str):
                messages.append(
                    _format_single_vlm_message(
                        model_type,
                        fmt,
                        p,
                        "user",
                        skip_image_token=image_counts[i] == 0,
                        skip_audio_token=audio_counts[i] == 0,
                        num_images=image_counts[i],
                        num_audios=audio_counts[i],
                        **kwargs,
                    )
                )
            elif (rc := _get_role_content(p)) is not None:
                role, content = rc
                has_tool_meta = isinstance(p, dict) and (
                    "tool_calls" in p or "tool_call_id" in p or role == "tool"
                )
                if has_tool_meta:
                    messages.append(_normalize_tool_message(p))
                else:
                    msg = _format_single_vlm_message(
                        model_type,
                        fmt,
                        content,
                        role,
                        skip_image_token=image_counts[i] == 0
                        or role in ("system", "assistant"),
                        skip_audio_token=audio_counts[i] == 0
                        or role in ("system", "assistant"),
                        num_images=image_counts[i],
                        num_audios=audio_counts[i],
                        **kwargs,
                    )
                    if isinstance(p, dict) and isinstance(msg, dict):
                        msg.update({k: p[k] for k in _REASONING_KEYS if k in p})
                    messages.append(msg)
    return messages


def _render_plain_prompt(processor: Any, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    tok = getattr(processor, "tokenizer", None)
    image_token = getattr(processor, "image_token", None) or getattr(tok, "image_token", None) or "<image>"
    video_token = getattr(processor, "video_token", None) or getattr(tok, "video_token", None) or "<video>"

    def _flatten(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    t = item.get("type", "")
                    if t in ("image", "image_url", "input_image"):
                        parts.append(image_token)
                    elif t in ("video", "input_video", "video_url"):
                        parts.append(video_token)
                    elif t in ("audio", "input_audio"):
                        parts.append("<audio>")
                    else:
                        txt = item.get("text") or item.get("content") or ""
                        if txt:
                            parts.append(str(txt))
                elif item is not None:
                    parts.append(str(item))
            return " ".join(parts).strip()
        return str(content) if content is not None else ""

    lines = []
    for msg in messages:
        role = msg.get("role", "user") if isinstance(msg, dict) else "user"
        body = _flatten(msg.get("content", "") if isinstance(msg, dict) else msg)
        if len(messages) == 1 and role == "user":
            return body
        prefix = role.capitalize()
        lines.append(f"{prefix}: {body}" if body else f"{prefix}:")
    if add_generation_prompt:
        lines.append("Assistant:")
    return "\n".join(lines).strip()


def apply_chat_template(
    processor: Any,
    config: Union[Dict[str, Any], Any],
    prompt: Union[str, Dict[str, Any], List[Any]],
    add_generation_prompt: bool = True,
    return_messages: bool = False,
    num_images: int = 0,
    num_audios: int = 0,
    tokenize: bool = False,
    **kwargs: Any,
) -> Union[List[Dict[str, Any]], str, Any]:
    """Native replacement for ``mlx_vlm.prompt_utils.apply_chat_template``."""
    kwargs.pop("num_videos", None)
    messages = format_vlm_messages(
        config, prompt, num_images=num_images, num_audios=num_audios, **kwargs
    )
    if return_messages:
        return messages

    chat_template_override = kwargs.get("chat_template")
    target = None
    if (
        processor is not None
        and hasattr(processor, "apply_chat_template")
        and (
            chat_template_override is not None
            or getattr(processor, "chat_template", None) is not None
        )
    ):
        target = processor
    elif (
        processor is not None
        and hasattr(processor, "tokenizer")
        and hasattr(processor.tokenizer, "apply_chat_template")
        and (
            chat_template_override is not None
            or getattr(processor.tokenizer, "chat_template", None) is not None
        )
    ):
        target = processor.tokenizer

    if target is None:
        return _render_plain_prompt(processor, messages, add_generation_prompt)

    template_kwargs = dict(kwargs)
    if "tools" in template_kwargs:
        template_kwargs["tools"] = _sort_tool_schema_keys(template_kwargs["tools"])
    if template_kwargs.get("enable_thinking") is None:
        template_kwargs.pop("enable_thinking", None)
    if (
        "thinking_mode" not in template_kwargs
        and isinstance(template_kwargs.get("enable_thinking"), bool)
    ):
        for tpl in (
            chat_template_override,
            getattr(target, "chat_template", None),
            getattr(getattr(target, "tokenizer", None), "chat_template", None),
        ):
            if (isinstance(tpl, str) and "thinking_mode" in tpl) or (
                isinstance(tpl, dict)
                and any(isinstance(v, str) and "thinking_mode" in v for v in tpl.values())
            ):
                template_kwargs["thinking_mode"] = (
                    "enabled" if template_kwargs["enable_thinking"] else "disabled"
                )
                break
    template_kwargs.pop("video", None)
    template_kwargs.pop("fps", None)
    template_kwargs.pop("max_pixels", None)
    try:
        return target.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
    except ValueError as exc:
        msg = str(exc)
        if chat_template_override is None and (
            "chat_template is not set" in msg or "no template argument was passed" in msg
        ):
            return _render_plain_prompt(processor, messages, add_generation_prompt)
        raise


__all__ = [
    "DEFAULT_VIDEO_SAMPLING",
    "VISUAL_PATCH_KEYS",
    "StoppingCriteria",
    "VideoMetadata",
    "VideoSampling",
    "apply_chat_template",
    "attach_processor_detokenizer",
    "extract_text_from_content",
    "format_vlm_messages",
    "load_audio",
    "load_chat_template",
    "load_image",
    "load_video",
    "prepare_inputs",
    "process_image",
    "process_inputs",
    "processor_video_sampling",
    "resize_image",
    "resolve_eos_token_ids",
    "resolve_model_path",
    "resolve_video_sampling",
    "to_mlx",
    "trim_visual_padding",
]
