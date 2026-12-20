"""Self-contained Tekken v15 + Pixtral image processor for native Mistral 5.

Zero ``mlx_vlm`` or ``providers/`` imports. Builds a HuggingFace
``PreTrainedTokenizerFast`` directly from Mistral's ``tekken.json`` and expands
``[IMG]`` placeholders into patch grids (``[IMG]``, ``[IMG_BREAK]``, ``[IMG_END]``)
with area-interpolation resizing matching Mistral's reference processor.
"""

from __future__ import annotations

import base64
import inspect
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import PreTrainedTokenizerFast
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import ImageProcessingMixin
from transformers.image_utils import is_valid_image, load_image
from transformers.integrations.mistral import MistralConverter
from transformers.processing_utils import ProcessorMixin

from .template import MISTRAL5_CHAT_TEMPLATE

_DEFAULT_MEAN = [0.48145466, 0.4578275, 0.40821073]
_DEFAULT_STD = [0.26862954, 0.26130258, 0.27577711]


def _is_url(val: Any) -> bool:
    return isinstance(val, str) and val.startswith(("http://", "https://"))


def _is_single_image(val: Any) -> bool:
    return isinstance(val, (str, Image.Image, np.ndarray)) or is_valid_image(val)


def _flatten_images(images: Any) -> list[Any]:
    if images is None:
        return []
    if _is_single_image(images):
        return [images]
    if isinstance(images, (list, tuple)):
        flat: list[Any] = []
        for item in images:
            flat.extend(_flatten_images(item))
        return flat
    return [images]


def _image_counts_per_sample(images: Any) -> list[int]:
    if images is None:
        return []
    if _is_single_image(images):
        return [1]
    if not isinstance(images, (list, tuple)):
        return [1]
    if not images:
        return []
    if all(_is_single_image(im) for im in images):
        return [len(images)]
    return [len(_flatten_images(sample)) for sample in images]


def _split_image_sizes_by_sample(
    image_sizes: Any, images: Any
) -> list[list[tuple[int, int]]]:
    def _flatten_sizes(sizes: Any) -> list[tuple[int, int]]:
        if hasattr(sizes, "tolist"):
            sizes = sizes.tolist()
        if (
            isinstance(sizes, (list, tuple))
            and len(sizes) == 2
            and all(np.isscalar(d) for d in sizes)
        ):
            return [(int(sizes[0]), int(sizes[1]))]
        flat: list[tuple[int, int]] = []
        for item in sizes:
            flat.extend(_flatten_sizes(item))
        return flat

    flat_sizes = _flatten_sizes(image_sizes)
    grouped: list[list[tuple[int, int]]] = []
    start = 0
    for count in _image_counts_per_sample(images):
        grouped.append(flat_sizes[start : start + count])
        start += count
    return grouped


def _to_rgb_pil(image: Any) -> Image.Image:
    if isinstance(image, str):
        image = load_image(image) if _is_url(image) else Image.open(image)
    if isinstance(image, Image.Image):
        if image.mode == "RGB":
            return image
        # Composite transparent images over white (matching Mistral 5 reference).
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas

    array = np.asarray(image)
    if array.ndim == 2:
        return Image.fromarray(array.astype(np.uint8), mode="L").convert("RGB")
    if array.ndim != 3:
        raise ValueError(f"Expected image with 2 or 3 dimensions, got {array.ndim}.")
    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        rgba = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGBA")
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _resize_area(image: Image.Image, width: int, height: int) -> np.ndarray:
    if (width, height) == image.size:
        return np.asarray(image, dtype=np.float32)
    try:
        import cv2

        return cv2.resize(
            np.asarray(image, dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
    except ImportError:
        resized = image.resize((width, height), resample=Image.Resampling.BOX)
        return np.asarray(resized, dtype=np.float32)


def _to_mlx_dict(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in data.items():
        if isinstance(val, mx.array):
            out[key] = val
        elif isinstance(val, np.ndarray):
            arr = val.astype(np.float32) if val.dtype == np.float64 else val
            out[key] = mx.array(arr)
        elif key in ("input_ids", "attention_mask", "image_sizes") and isinstance(
            val, (list, tuple)
        ):
            out[key] = mx.array(val)
        else:
            out[key] = val
    return out


class Mistral5ImageProcessor(ImageProcessingMixin):
    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(
        self,
        size: Optional[dict[str, int]] = None,
        patch_size: int = 32,
        image_mean: Optional[Iterable[float]] = None,
        image_std: Optional[Iterable[float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.size = dict(size or {"longest_edge": 1540})
        self.patch_size = (
            int(patch_size["height"])
            if isinstance(patch_size, dict)
            else int(patch_size)
        )
        self.image_mean = list(image_mean or _DEFAULT_MEAN)
        self.image_std = list(image_std or _DEFAULT_STD)

    def __call__(self, images: Any, **kwargs: Any) -> BatchFeature:
        return self.preprocess(images, **kwargs)

    def preprocess(
        self,
        images: Any,
        patch_size: Optional[int] = None,
        max_image_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> BatchFeature:
        del kwargs
        eff_patch = int(patch_size or self.patch_size)
        longest = int(self.size.get("longest_edge", 1540))
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        token_cap = (
            int(max_image_tokens)
            if (max_image_tokens is not None and max_image_tokens > 0)
            else None
        )

        values: list[np.ndarray] = []
        sizes: list[tuple[int, int]] = []
        for raw_img in _flatten_images(images):
            pil_img = _to_rgb_pil(raw_img)
            scale = max(1.0, max(pil_img.size) / longest)
            w, h = (max(1, round(n / scale)) for n in pil_img.size)
            w, h = ((1 + (n - 1) // eff_patch) * eff_patch for n in (w, h))
            if token_cap is not None:
                gw, gh = w // eff_patch, h // eff_patch
                if gw * gh > token_cap:
                    aspect = w / h
                    scale_t = math.sqrt(token_cap / (gw * gh))
                    gw = max(1, round(gw * scale_t))
                    gh = max(1, round(gh * scale_t))
                    while gw * gh > token_cap and (gw > 1 or gh > 1):
                        if gw == 1:
                            gh -= 1
                        elif gh == 1:
                            gw -= 1
                        else:
                            err_w = abs(((gw - 1) / gh) - aspect)
                            err_h = abs((gw / (gh - 1)) - aspect)
                            if err_w <= err_h:
                                gw -= 1
                            else:
                                gh -= 1
                    w, h = gw * eff_patch, gh * eff_patch
            pixels = _resize_area(pil_img, w, h)
            pixels = (pixels / 255.0 - mean) / std
            values.append(pixels.transpose(2, 0, 1))
            sizes.append((h, w))

        if not values:
            raise ValueError("Mistral5ImageProcessor requires at least one image.")
        height, width = int(max(s[0] for s in sizes)), int(max(s[1] for s in sizes))
        padded = [
            np.pad(x, ((0, 0), (0, height - h), (0, width - w)))
            for x, (h, w) in zip(values, sizes)
        ]
        return BatchFeature(
            data={
                "pixel_values": np.stack(padded).astype(np.float32),
                "image_sizes": sizes,
            }
        )


class Mistral5Processor(ProcessorMixin):
    """Tekken v15 + Pixtral processor for native Mistral 5 checkpoints."""

    attributes = ["image_processor", "tokenizer"]
    valid_kwargs = ["chat_template", "patch_size", "spatial_merge_size"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        image_processor: Optional[Mistral5ImageProcessor] = None,
        tokenizer: Any = None,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        image_token: str = "[IMG]",
        image_break_token: str = "[IMG_BREAK]",
        image_end_token: str = "[IMG_END]",
        chat_template: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.image_token = image_token
        self.image_break_token = image_break_token
        self.image_end_token = image_end_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.image_break_token_id = tokenizer.convert_tokens_to_ids(
            self.image_break_token
        )
        self.image_end_token_id = tokenizer.convert_tokens_to_ids(self.image_end_token)
        super().__init__(
            image_processor,
            tokenizer,
            chat_template=chat_template or MISTRAL5_CHAT_TEMPLATE,
            **kwargs,
        )

    def __call__(
        self,
        images: Any = None,
        text: Any = None,
        add_special_tokens: bool = True,
        max_image_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> BatchFeature:
        if text is None and images is None:
            raise ValueError("You must provide either text or images.")

        if isinstance(text, str):
            text = [text]
        elif text is not None and not isinstance(text, list):
            raise ValueError(
                "Invalid input text. Please provide a string or a list of strings."
            )

        if images is not None and isinstance(text, list) and len(text) > 1:
            flat = _flatten_images(images)
            grouped: list[list[Any]] = []
            offset = 0
            for prompt in text:
                count = prompt.count(self.image_token)
                grouped.append(flat[offset : offset + count])
                offset += count
            if offset != len(flat):
                raise ValueError("Expected one image per Mistral 5 image placeholder")
            images = grouped

        image_inputs: dict[str, Any] = {}
        if images is not None:
            if _is_single_image(images):
                images = [[images]]
            elif isinstance(images, (list, tuple)) and images and _is_single_image(
                images[0]
            ):
                images = [list(images)]
            images = [
                [load_image(im) if _is_url(im) else im for im in sample]
                for sample in images
            ]
            merged_patch = self.patch_size * self.spatial_merge_size
            image_inputs = dict(
                self.image_processor(
                    images, patch_size=merged_patch, max_image_tokens=max_image_tokens
                )
            )

            if text is not None:
                sizes_by_sample = _split_image_sizes_by_sample(
                    image_inputs.get("image_sizes", []), images
                )
                expanded_prompts: list[str] = []
                for batch_idx, sample in enumerate(text):
                    if self.image_token in sample:
                        sample_sizes = (
                            sizes_by_sample[batch_idx]
                            if batch_idx < len(sizes_by_sample)
                            else []
                        )
                        parts = sample.split(self.image_token)
                        rebuilt = parts[0]
                        for img_idx in range(len(parts) - 1):
                            if img_idx < len(sample_sizes):
                                h, w = sample_sizes[img_idx]
                                num_h = h // merged_patch
                                num_w = w // merged_patch
                                rows = [self.image_token * num_w for _ in range(num_h)]
                                rebuilt += (
                                    self.image_break_token.join(rows)
                                    + self.image_end_token
                                )
                            else:
                                rebuilt += self.image_token
                            rebuilt += parts[img_idx + 1]
                        expanded_prompts.append(rebuilt)
                    else:
                        expanded_prompts.append(sample)
                text = expanded_prompts

        kwargs.pop("return_tensors", None)
        if text is not None:
            text_inputs = self.tokenizer(
                text, add_special_tokens=add_special_tokens, **kwargs
            )
            data = {**text_inputs, **image_inputs}
        else:
            data = image_inputs
        return BatchFeature(data=_to_mlx_dict(data))

    def batch_decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self) -> list[str]:
        tok_names = list(getattr(self.tokenizer, "model_input_names", []))
        img_names = list(getattr(self.image_processor, "model_input_names", []))
        return list(dict.fromkeys(tok_names + img_names + ["image_sizes"]))


def _convert_tekken(path: Path, data: dict[str, Any]):
    if "vocab_file" in inspect.signature(MistralConverter).parameters:
        return MistralConverter(vocab_file=str(path)).converted()

    # Older transformers versions accept an in-memory vocabulary.
    specials = {t["token_str"]: t["rank"] for t in data["special_tokens"]}
    vocab: dict[Any, int] = dict(specials)
    vocab.update(
        (base64.b64decode(t["token_bytes"]), t["rank"]) for t in data["vocab"]
    )
    return MistralConverter(
        vocab=vocab,
        pattern=data["config"]["pattern"],
        additional_special_tokens=list(specials),
    ).converted()


def load_mistral5_processor(model_path: str | Path) -> Mistral5Processor:
    """Build a ``Mistral5Processor`` directly from ``<model_path>/tekken.json``."""
    base = Path(model_path)
    tekken_path = base / "tekken.json"
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=_convert_tekken(tekken_path, data),
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=MISTRAL5_CHAT_TEMPLATE,
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
    )
    image_cfg = data.get("image") or {}
    max_edge = int(image_cfg.get("max_image_size", 1540))
    patch_size = int(image_cfg.get("image_patch_size", 16))
    merge_size = int(image_cfg.get("spatial_merge_size", 2))
    return Mistral5Processor(
        image_processor=Mistral5ImageProcessor(
            size={"longest_edge": max_edge},
            patch_size=patch_size * merge_size,
        ),
        tokenizer=tokenizer,
        patch_size=patch_size,
        spatial_merge_size=merge_size,
        chat_template=MISTRAL5_CHAT_TEMPLATE,
    )


__all__ = [
    "Mistral5ImageProcessor",
    "Mistral5Processor",
    "load_mistral5_processor",
]
