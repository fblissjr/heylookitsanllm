from dataclasses import dataclass, fields
import itertools
import json
import math
import re
from pathlib import Path
from typing import ClassVar, List, Optional, Union

import numpy as np
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import ImageProcessingMixin
from transformers.processing_utils import ProcessorMixin

from .._primitives.processor import load_chat_template, to_mlx
from .config import MuseGlimmerModelConfig as ModelConfig, video_pool_factor

_USER_CHANNEL_RE = re.compile(r"to\s*=\s*user\s*<\|message\|>")
_CHANNEL_END_RE = re.compile(r"<\|(?:eom|return|end)\|>")
_CHANNEL_MARKER_RE = re.compile(r"<\|[^>]*\|>")


def _extract_final_channel(text: str) -> str:
    matches = list(_USER_CHANNEL_RE.finditer(text))
    if not matches:
        return text
    body = text[matches[-1].end() :]
    body = _CHANNEL_END_RE.split(body, maxsplit=1)[0]
    body = _CHANNEL_MARKER_RE.sub("", body)
    return body.strip()


def expand_media(prompts: List[str], marker: str, replacements: List[str]) -> List[str]:
    count = sum(prompt.count(marker) for prompt in prompts)
    if count != len(replacements):
        raise ValueError(
            f"The text has {count} {marker} placeholders for {len(replacements)} inputs."
        )
    rep_iter = iter(replacements)
    expanded = []
    for prompt in prompts:
        parts = prompt.split(marker)
        expanded.append(
            parts[0] + "".join(next(rep_iter) + part for part in parts[1:])
        )
    return expanded


def video_replacements(
    marker: str,
    processor: "MuseGlimmerVideoProcessor",
    video_inputs: dict,
    compression_ratio: int = 1,
) -> List[str]:
    merge = processor.merge_size**2 * compression_ratio
    replacements = []
    for (_, height, width), times in zip(
        video_inputs["video_grid_thw"], video_inputs.pop("timestamps")
    ):
        tokens = marker * int(height * width // merge)
        groups = [
            processor.frame_timestamp_format.format(timestamp=t) + tokens
            for t in times
        ]
        replacements.append(
            "<|vid_start|>" + "<|vid_frame_separator|>".join(groups) + "<|vid_end|>"
        )
    return replacements


def _least_distortion_fit(
    i_nph: float,
    i_npw: float,
    *,
    img_h: int,
    img_w: int,
    patch_h: int,
    patch_w: int,
    min_tokens: int,
    max_tokens: int,
):
    rows = [math.floor(i_nph), math.ceil(i_nph)]
    cols = [math.floor(i_npw), math.ceil(i_npw)]
    candidates = [
        (h, w)
        for h, w in set(itertools.product(rows, cols))
        if h > 0 and w > 0 and min_tokens <= h * w <= max_tokens
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda c: abs((c[0] * patch_h) / (c[1] * patch_w) - (img_h / img_w)),
    )


def _least_distance_fit(
    i_nph: float,
    i_npw: float,
    *,
    patch_h: int,
    patch_w: int,
    min_tokens: int,
    max_tokens: int,
) -> tuple[int, int]:
    nph = np.arange(1, max_tokens + 1)
    npw_upper = np.floor(max_tokens / nph)
    npw_lower = np.ceil(min_tokens / nph)
    valid = npw_upper >= npw_lower
    if not valid.any():
        raise ValueError(
            f"No grid of tokens fits min_tokens={min_tokens} and max_tokens={max_tokens}."
        )
    npw = np.clip(i_npw, npw_lower, npw_upper)[valid]
    nph = nph[valid]
    l2 = ((nph - i_nph) * patch_h) ** 2 + ((npw - i_npw) * patch_w) ** 2
    idx = int(np.argmin(l2))
    return int(nph[idx]), int(npw[idx])


def _find_resize_target(
    img_h: int,
    img_w: int,
    *,
    patch_h: int,
    patch_w: int,
    min_tokens: int,
    max_tokens: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    i_nph = img_h / patch_h
    i_npw = img_w / patch_w
    ratio = (img_w / patch_w) / (img_h / patch_h)
    if i_nph * i_npw > max_tokens:
        i_nph = (max_tokens / ratio) ** 0.5
        i_npw = i_nph * ratio
    elif i_nph * i_npw < min_tokens:
        i_nph = (min_tokens / ratio) ** 0.5
        i_npw = i_nph * ratio
    bounds = {
        "patch_h": patch_h,
        "patch_w": patch_w,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
    }
    grid = _least_distortion_fit(i_nph, i_npw, img_h=img_h, img_w=img_w, **bounds)
    nph, npw = grid or _least_distance_fit(i_nph, i_npw, **bounds)
    return (nph * patch_h, npw * patch_w), (nph, npw)


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int):
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    candidates = set(
        itertools.product(
            (math.floor(ideal_h), math.ceil(ideal_h)),
            (math.floor(ideal_w), math.ceil(ideal_w)),
        )
    )
    candidates = [
        (h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    patch_h, patch_w = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return patch_h * patch_size, patch_w * patch_size


def _to_pil(image):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        if array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


class MuseGlimmerImageProcessor(ImageProcessingMixin):
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        max_image_tokens: int = 4096,
        image_mean: Optional[List[float]] = None,
        image_std: Optional[List[float]] = None,
        rescale_factor: float = 1 / 255.0,
        **kwargs,
    ):
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.max_image_tokens = max_image_tokens
        self.image_mean = image_mean or [0.5, 0.5, 0.5]
        self.image_std = image_std or [0.5, 0.5, 0.5]
        self.rescale_factor = rescale_factor

    def _process_one(self, image, *, max_image_tokens: Optional[int] = None):
        image = _to_pil(image)
        width, height = image.size
        eff_max = (
            self.max_image_tokens
            if max_image_tokens is None
            else max(1, int(max_image_tokens))
        )
        resized_h, resized_w = smart_resize(
            height,
            width,
            self.patch_size * self.merge_size,
            eff_max,
        )
        if (resized_w, resized_h) != (width, height):
            image = image.resize((resized_w, resized_h), resample=Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
        array *= self.rescale_factor
        mean = np.asarray(self.image_mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.image_std, dtype=np.float32)[:, None, None]
        array = (array - mean) / std

        channels = array.shape[0]
        grid_h = resized_h // self.patch_size
        grid_w = resized_w // self.patch_size
        patches = array.reshape(
            channels,
            grid_h,
            self.patch_size,
            grid_w,
            self.patch_size,
        ).transpose(1, 3, 0, 2, 4)
        patches = np.repeat(patches[:, :, None, ...], self.temporal_patch_size, axis=2)
        patches = patches.reshape(
            grid_h * grid_w,
            self.temporal_patch_size * channels * self.patch_size * self.patch_size,
        )
        return patches, [1, grid_h, grid_w]

    def __call__(self, images, max_image_tokens: Optional[int] = None, **kwargs):
        if not isinstance(images, list):
            images = [images]
        processed = [
            self._process_one(image, max_image_tokens=max_image_tokens)
            for image in images
        ]
        return {
            "pixel_values": np.concatenate([item[0] for item in processed], axis=0),
            "image_grid_thw": np.asarray(
                [item[1] for item in processed], dtype=np.int64
            ),
        }

    def preprocess(self, images, **kwargs):
        return self(images, **kwargs)


@dataclass
class MuseGlimmerVideoProcessor(ImageProcessingMixin):
    """NumPy/PIL video preprocessor for Muse Glimmer 1.5 temporal patch groups."""

    model_input_names: ClassVar[List[str]] = ["pixel_values_videos", "video_grid_thw"]
    sample_frames_in_loader: ClassVar[bool] = True

    patch_size: int = 14
    temporal_patch_size: int = 2
    merge_size: int = 2
    max_video_frame_tokens: int = 256
    num_frames: int = 600
    fps: float = 2.0
    video_compression_ratio: int = 1
    frame_timestamp_format: str = "Time: {timestamp:.1f}s"
    image_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: tuple[float, ...] = (0.5, 0.5, 0.5)

    def __post_init__(self) -> None:
        if (
            min(
                self.patch_size,
                self.temporal_patch_size,
                self.merge_size,
                self.max_video_frame_tokens,
                self.num_frames,
            )
            <= 0
        ):
            raise ValueError(
                "Video patch sizes and token/frame limits must be positive."
            )
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Video fps must be positive and finite.")
        video_pool_factor(self.video_compression_ratio)

    def video_sampling_defaults(self) -> dict:
        return {
            "fps": self.fps,
            "min_frames": 1,
            "max_frames": self.num_frames,
            "frame_factor": 1,
        }

    def sample_frames(self, metadata, fps=None, max_frames=None) -> np.ndarray:
        source_fps = metadata.fps if metadata.fps is not None else 24.0
        rate = self.fps if fps is None else fps
        limit = self.num_frames if max_frames is None else max_frames
        total = metadata.total_num_frames
        if (
            total <= 0
            or limit <= 0
            or not np.isfinite(rate)
            or rate <= 0
            or not np.isfinite(source_fps)
            or source_fps <= 0
        ):
            raise ValueError(
                "Video sampling requires positive frame counts and finite positive fps."
            )
        count = min(int(total * rate / source_fps), limit, total)
        count = max(
            min(self.temporal_patch_size, limit, total),
            count // self.temporal_patch_size * self.temporal_patch_size,
        )
        return np.linspace(0, total - 1, int(count)).astype(np.int64)

    @staticmethod
    def _clips(videos):
        if isinstance(videos, np.ndarray):
            return list(videos) if videos.ndim == 5 else [videos]
        videos = list(videos) if not isinstance(videos, (str, bytes)) else [videos]
        if videos and (
            isinstance(videos[0], Image.Image) or getattr(videos[0], "ndim", None) == 3
        ):
            return [videos]
        return videos

    @staticmethod
    def _frames(video):
        if isinstance(video, (str, bytes, Path)):
            raise TypeError("Use prepare_inputs() to decode video paths.")
        frames = []
        for frame in video:
            if isinstance(frame, Image.Image):
                frame = np.asarray(frame.convert("RGB"))
            else:
                frame = np.asarray(frame)
                if frame.ndim == 3 and frame.shape[0] == 3:
                    frame = frame.transpose(1, 2, 0)
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                raise ValueError("Video frames must be uint8 RGB arrays or PIL images.")
            frames.append(frame)
        if not frames or any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError("A video must contain nonempty frames of one size.")
        return frames

    @staticmethod
    def _timestamps(count: int, metadata, fps):
        if isinstance(metadata, dict):
            explicit = metadata.get("timestamps")
            indices = metadata.get("frames_indices", list(range(count)))
            source_fps = metadata.get("fps")
        else:
            indices = getattr(metadata, "frames_indices", None)
            explicit = (
                getattr(metadata, "timestamps", None)
                if metadata is not None and indices is None
                else None
            )
            if indices is None:
                indices = list(range(count))
            source_fps = getattr(metadata, "fps", None)
        if explicit is not None:
            timestamps = np.asarray(explicit, dtype=np.float64)
        else:
            rate = source_fps if source_fps is not None else fps
            if rate is None or not np.isfinite(rate) or rate <= 0:
                raise ValueError("Video fps must be positive and finite.")
            timestamps = np.asarray(indices, dtype=np.float64) / rate
        if timestamps.shape != (count,):
            raise ValueError("Video frame indices must match the decoded frame count.")
        if (
            not np.all(np.isfinite(timestamps))
            or np.any(timestamps < 0)
            or np.any(np.diff(timestamps) < 0)
        ):
            raise ValueError(
                "Video timestamps must be finite, nonnegative, and ordered."
            )
        return timestamps

    def _preprocess(self, frames):
        pool_factor = video_pool_factor(self.video_compression_ratio)
        height, width = frames[0].shape[:2]
        side = self.patch_size * self.merge_size * pool_factor
        (height, width), _ = _find_resize_target(
            height,
            width,
            patch_h=side,
            patch_w=side,
            min_tokens=1,
            max_tokens=self.max_video_frame_tokens,
        )
        pixels = (
            np.stack(
                [
                    np.asarray(
                        Image.fromarray(frame).resize(
                            (width, height), Image.Resampling.LANCZOS
                        ),
                        dtype=np.float32,
                    )
                    for frame in frames
                ]
            )
            / 255.0
        )
        pixels = (pixels - np.asarray(self.image_mean, dtype=np.float32)) / np.asarray(
            self.image_std, dtype=np.float32
        )
        pixels = pixels.transpose(0, 3, 1, 2)
        temporal, patch = self.temporal_patch_size, self.patch_size
        if padding := -len(pixels) % temporal:
            pixels = np.concatenate([pixels, np.repeat(pixels[-1:], padding, axis=0)])
        grid_t = len(pixels) // temporal
        grid_h = height // patch
        grid_w = width // patch
        pixels = pixels.reshape(grid_t, temporal, 3, grid_h, patch, grid_w, patch)
        pixels = pixels.transpose(0, 3, 5, 1, 2, 4, 6)
        return pixels.reshape(grid_t * grid_h * grid_w, temporal * 3 * patch**2), [
            grid_t,
            grid_h,
            grid_w,
        ]

    def __call__(self, videos, video_metadata=None, fps=None):
        clips = self._clips(videos)
        if not clips:
            raise ValueError("Video input contains no clips.")
        metadata = [None] * len(clips) if video_metadata is None else video_metadata
        rates = (
            fps
            if isinstance(fps, (list, tuple))
            else [fps if fps is not None else self.fps] * len(clips)
        )
        if len(metadata) != len(clips) or len(rates) != len(clips):
            raise ValueError("Expected one metadata entry and fps value per video.")
        pixels, grids, timestamps = [], [], []
        for clip, meta, rate in zip(clips, metadata, rates):
            frames = self._frames(clip)
            times = self._timestamps(len(frames), meta, rate)
            patches, grid = self._preprocess(frames)
            pixels.append(patches)
            grids.append(grid)
            timestamps.append(times[:: self.temporal_patch_size].tolist())
        return {
            "pixel_values_videos": np.concatenate(pixels),
            "video_grid_thw": np.asarray(grids, dtype=np.int64),
            "timestamps": timestamps,
        }

    def to_dict(self):
        data = super().to_dict()
        data.pop("image_processor_type", None)
        return data


class MuseGlimmerProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    valid_kwargs = ["chat_template"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def check_argument_for_proper_class(self, argument_name, argument):
        return type(argument)

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        config=None,
        **kwargs,
    ):
        self.image_token = "<|patch|>"
        self.image_start_token = "<|image_start|>"
        self.image_end_token = "<|image_end|>"
        self.video_token = "<|video|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        self.video_processor = kwargs.pop("video_processor", None)
        super().__init__(
            image_processor, tokenizer, chat_template=chat_template, **kwargs
        )
        self.config = config

    def __call__(
        self,
        images=None,
        text: Optional[Union[str, List[str]]] = None,
        add_special_tokens: bool = False,
        max_image_tokens: Optional[int] = None,
        videos=None,
        video_metadata=None,
        fps=None,
        **kwargs,
    ):
        text_list = list(text) if isinstance(text, list) else [text]
        media: dict = {}
        if images is not None:
            media.update(
                self.image_processor(images=images, max_image_tokens=max_image_tokens)
            )
            merge = self.image_processor.merge_size**2
            text_list = expand_media(
                text_list,
                self.image_token,
                [
                    self.image_start_token
                    + self.image_token * int(np.prod(grid) // merge)
                    + self.image_end_token
                    for grid in media["image_grid_thw"]
                ],
            )
        if videos is not None:
            if self.video_processor is None:
                raise ValueError("This Muse Glimmer checkpoint has no video processor.")
            media.update(
                self.video_processor(videos, video_metadata=video_metadata, fps=fps)
            )
            replacements = video_replacements(
                self.video_token,
                self.video_processor,
                media,
                self.video_processor.video_compression_ratio,
            )
            text_list = expand_media(text_list, self.video_token, replacements)

        return_tensors = kwargs.pop("return_tensors", None)
        text_inputs = self.tokenizer(
            text_list, add_special_tokens=add_special_tokens, **kwargs
        )
        data = to_mlx({**text_inputs, **media})
        return BatchFeature(data=data, tensor_type=return_tensors)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def clean_output(self, text: str) -> str:
        """Return only the final ``to=user`` channel body.

        Muse Glimmer emits a Harmony-style channel transcript (a ``to=self``
        reasoning channel followed by the ``to=user`` answer) whose markers are
        non-special and leak into decoded text, so keep just the answer.
        """
        return _extract_final_channel(text)

    def to_dict(self):
        output = super().to_dict()
        # The model config is not part of the processor config.
        output.pop("config", None)
        if self.video_processor is not None:
            output["video_processor"] = self.video_processor.to_dict()
        return output

    @property
    def model_input_names(self):
        return list(
            dict.fromkeys(
                self.tokenizer.model_input_names
                + self.image_processor.model_input_names
                + (
                    self.video_processor.model_input_names
                    if self.video_processor is not None
                    else []
                )
            )
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from transformers import AutoTokenizer, PreTrainedConfig

        kwargs.pop("use_fast", None)
        kwargs.pop("trust_remote_code", None)
        model_config = kwargs.pop("config", None)
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        load_chat_template(tokenizer, pretrained_model_name_or_path)

        if model_config is None:
            config_dict, _ = PreTrainedConfig.get_config_dict(
                pretrained_model_name_or_path, **kwargs
            )
            model_config = ModelConfig.from_dict(config_dict)
        elif isinstance(model_config, dict):
            model_config = ModelConfig.from_dict(model_config)

        config_path = Path(pretrained_model_name_or_path) / "processor_config.json"
        processor_config = (
            json.loads(config_path.read_text()) if config_path.exists() else {}
        )
        image_config = processor_config.get("image_processor", processor_config)
        image_processor = MuseGlimmerImageProcessor(
            patch_size=image_config.get("patch_size", 14),
            temporal_patch_size=image_config.get("temporal_patch_size", 2),
            merge_size=image_config.get("merge_size", 2),
            max_image_tokens=image_config.get("max_image_tokens", 4096),
            image_mean=image_config.get("image_mean", [0.5, 0.5, 0.5]),
            image_std=image_config.get("image_std", [0.5, 0.5, 0.5]),
            rescale_factor=image_config.get("rescale_factor", 1 / 255.0),
        )
        vision = model_config.vision_config
        video_config = processor_config.get("video_processor") or {}
        video_processor = None
        if video_config or vision.video_compression_ratio > 1:
            video_args = {
                f.name: video_config[f.name]
                for f in fields(MuseGlimmerVideoProcessor)
                if f.name in video_config
            }
            if "image_mean" in video_args and isinstance(video_args["image_mean"], list):
                video_args["image_mean"] = tuple(video_args["image_mean"])
            if "image_std" in video_args and isinstance(video_args["image_std"], list):
                video_args["image_std"] = tuple(video_args["image_std"])
            ratio = video_args.get(
                "video_compression_ratio", vision.video_compression_ratio
            )
            if ratio != vision.video_compression_ratio:
                raise ValueError(
                    "Processor and model video_compression_ratio must match."
                )
            video_args.update(
                patch_size=vision.patch_size,
                temporal_patch_size=vision.patch_temporal,
                merge_size=vision.merge_size,
                video_compression_ratio=ratio,
            )
            video_processor = MuseGlimmerVideoProcessor(**video_args)
        return cls(
            image_processor=image_processor,
            video_processor=video_processor,
            tokenizer=tokenizer,
            chat_template=getattr(tokenizer, "chat_template", None),
            config=model_config,
        )


def load_muse_glimmer_processor(model_dir):
    return MuseGlimmerProcessor.from_pretrained(str(model_dir))

