"""Bounded media ownership and vector validation shared by both engines."""
import base64
import binascii
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

from heylook_llm.schema.embeddings import (
    EmbeddingResult, EmbeddingVector, EmbeddingWindow, MEDIA_BYTES_BY_TYPE, MAX_REQUEST_MEDIA_BYTES,
)
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.utils import _download_remote_media_bytes
from .generation_gate import GenerationCancelled


def check_cancel(abort):
    if abort is not None and abort.is_set():
        raise GenerationCancelled("Embedding request cancelled")


@contextmanager
def resolved_items(request, info, abort):
    total = 0
    with tempfile.TemporaryDirectory(prefix="heylook-embedding-") as folder:
        items = []
        for index, item in enumerate(request.input):
            check_cancel(abort)
            prompt = ""
            if item.prompt_name is not None:
                if item.prompt_name not in info["prompts"]:
                    raise InvalidGenerationRequest(f"input[{index}]: unknown prompt_name {item.prompt_name!r}")
                prompt = info["prompts"][item.prompt_name]
            parts = []
            for block in item.content:
                if block.type not in info["modalities"]:
                    raise InvalidGenerationRequest(f"input[{index}]: model does not support {block.type}")
                if block.type == "text":
                    parts.append({"type": "text", "text": block.text})
                    continue
                source = block.source
                cap = MEDIA_BYTES_BY_TYPE[block.type]
                try:
                    if source.type == "base64":
                        data = base64.b64decode(source.data, validate=True)
                    else:
                        data = _download_remote_media_bytes(
                            source.url, max_bytes=cap, label=block.type, timeout=30
                        )
                except (ValueError, OSError, binascii.Error) as exc:
                    raise InvalidGenerationRequest(f"input[{index}]: cannot read {block.type}: {exc}") from exc
                total += len(data)
                if not data or len(data) > cap or total > MAX_REQUEST_MEDIA_BYTES:
                    raise InvalidGenerationRequest(f"input[{index}]: empty media or media byte limit exceeded")
                # Known MIME suffixes help the upstream decoder choose a container;
                # never use a caller-controlled path or arbitrary extension.
                import mimetypes
                suffix = mimetypes.guess_extension(source.media_type) or ".bin"
                path = Path(folder) / f"{index}-{len(parts)}{suffix}"
                path.write_bytes(data)
                part = {"type": block.type, "path": str(path), "media_type": source.media_type}
                if getattr(block, "windows", None) is not None:
                    part["windows"] = block.windows.model_dump()
                parts.append(part)
            items.append((prompt, parts))
        yield items


def finish(request, info, vectors, tokens):
    dimensions = request.dimensions or info["native_dimensions"]
    if dimensions not in info["dimensions"]:
        raise InvalidGenerationRequest(f"Unsupported dimensions: {dimensions}; choose {info['dimensions']}")
    if len(vectors) != len(request.input):
        raise RuntimeError("Embedding engine returned the wrong number of vectors")
    def final(index, vector):
        if len(vector) != info["native_dimensions"] or not all(math.isfinite(v) for v in vector):
            raise RuntimeError(f"input[{index}]: engine returned an invalid embedding")
        vector = vector[:dimensions]
        norm = math.sqrt(math.fsum(v * v for v in vector))
        if not norm:
            raise RuntimeError(f"input[{index}]: engine returned a zero embedding")
        return [v / norm for v in vector]

    data = []
    for index, out in enumerate(vectors):
        # An item whose video asked for windows comes back as {"embedding", "windows"}.
        vector, windows = (out["embedding"], out["windows"]) if isinstance(out, dict) else (out, None)
        data.append(EmbeddingVector(
            index=index, embedding=final(index, vector), prompt_name=request.input[index].prompt_name,
            windows=None if windows is None else [
                EmbeddingWindow(start=w["start"], end=w["end"], frame_times=w["frame_times"],
                                embedding=final(index, w["embedding"])) for w in windows]))
    return EmbeddingResult(model=request.model, dimensions=dimensions, data=data, input_tokens=tokens)


def validate_embedding_result(result: EmbeddingResult, *, expected_items: int, expected_dims: int) -> None:
    """Reject empty, wrong-width, non-finite (NaN/Inf), or zero-norm vectors from out-of-process workers."""
    if result.dimensions != expected_dims:
        raise ValueError(
            f"embedding engine returned dimensions={result.dimensions}, expected {expected_dims}"
        )
    if len(result.data) != expected_items:
        raise ValueError(
            f"embedding engine returned {len(result.data)} vectors, expected {expected_items}"
        )

    def _check_vec(label: str, vec: list[float]) -> None:
        if len(vec) != expected_dims or not all(math.isfinite(v) for v in vec):
            raise ValueError(f"{label}: engine returned an invalid (wrong-width or non-finite) embedding")
        norm = math.sqrt(math.fsum(v * v for v in vec))
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError(f"{label}: engine returned a zero-norm embedding")

    for row in result.data:
        _check_vec(f"input[{row.index}]", row.embedding)
        if row.windows is not None:
            for w_idx, win in enumerate(row.windows):
                _check_vec(f"input[{row.index}].windows[{w_idx}]", win.embedding)


_OOM_NEEDLES = (
    "out of memory",
    "kmtlcommandbuffererroroutofmemory",
    "insufficient memory",
    "unable to allocate",
    "failed to allocate",
    "iogpu",
    "metal::malloc",
    "resource limit",
)


def is_oom_error(exc: BaseException) -> bool:
    """True when an exception chain indicates transient Metal/ANE/host memory exhaustion."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or type(cur).__name__ == "OutOfMemoryError":
            return True
        msg = str(cur).lower()
        if any(needle in msg for needle in _OOM_NEEDLES):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def clear_mlx_cache_best_effort() -> None:
    """Release MLX Metal allocator cache after transient OOM without importing MLX if unused."""
    import sys

    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    clear_fn = getattr(mx, "clear_cache", None)
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            pass
