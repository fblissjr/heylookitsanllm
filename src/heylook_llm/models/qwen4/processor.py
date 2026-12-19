"""Native Qwen4 processor reusing ``Qwen3VLProcessor`` with ``tokenizer-compat`` fallback."""

from __future__ import annotations

from pathlib import Path

from .._primitives.processor import load_chat_template
from ..qwen3_5.processor import Qwen3VLProcessor


class Qwen4Processor(Qwen3VLProcessor):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if processor.chat_template is None:
            # Official Qwen4 checkpoints keep the Jinja template for string-based
            # generation in tokenizer-compat/, beside the native chat encoder.
            load_chat_template(
                processor.tokenizer,
                Path(pretrained_model_name_or_path) / "tokenizer-compat",
            )
            processor.chat_template = processor.tokenizer.chat_template
        return processor


def load_qwen4_processor(model_dir: str | Path) -> Qwen4Processor:
    return Qwen4Processor.from_pretrained(str(model_dir))


__all__ = ["Qwen4Processor", "load_qwen4_processor"]
