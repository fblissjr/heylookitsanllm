"""Native mlx-vlm embeddings, executed only on a leased pinned worker."""
from pathlib import Path

from heylook_llm.embedding_models import EMBEDDING_GEMMA2, read_json
from .base import InvalidGenerationRequest
from .common.embedding import check_cancel
from .common.gemma4_vision import bind_position_gather, trim_visual_padding


def load(provider):
    # Explicit /load uses the default executor too. Always build MLX state on
    # a persistent worker, even when the caller is not the embedding route.
    from heylook_llm.streaming_utils import _executor_pool
    executor = _executor_pool.acquire()
    try:
        executor.submit(_load, provider).result()
    finally:
        _executor_pool.release(executor)


def _load_embedding_gemma2_tf5(model_path: str):
    """Instantiate ``EmbeddingGemma2Processor`` under transformers >= 5.0 without global patches.

    Upstream ``mlx_vlm``'s ``EmbeddingGemma2Processor`` implements transformers 4.x's
    ``_get_arguments_from_pretrained`` hook, which transformers 5.x's ``ProcessorMixin.from_pretrained``
    replaced with ``_resolve_subprocessors`` (failing on custom ``EmbeddingGemma2ImageProcessor``).
    Stands down automatically once upstream ``EmbeddingGemma2Processor`` defines ``from_pretrained``
    or ``_resolve_subprocessors`` directly.
    """
    from transformers.processing_utils import ProcessorMixin
    from .common import mlx_vlm_adapter

    load_vlm = mlx_vlm_adapter.load_model_and_processor
    EmbeddingGemma2Processor = mlx_vlm_adapter.embedding_gemma2_processor_class()
    get_model_path = mlx_vlm_adapter.get_model_path
    load_weights = mlx_vlm_adapter.load_weights_only

    if (
        not hasattr(ProcessorMixin, "_resolve_subprocessors")
        or "from_pretrained" in EmbeddingGemma2Processor.__dict__
        or "_resolve_subprocessors" in EmbeddingGemma2Processor.__dict__
    ):
        return load_vlm(model_path)

    resolved_path = get_model_path(model_path)
    model = load_weights(resolved_path, False)
    proc_dict, _ = EmbeddingGemma2Processor.get_processor_dict(resolved_path)
    subprocs = EmbeddingGemma2Processor._get_arguments_from_pretrained(
        resolved_path, processor_dict=proc_dict
    )
    init_kw = {
        k: proc_dict[k]
        for k in ("image_seq_length", "audio_seq_length", "audio_ms_per_token", "chat_template")
        if k in proc_dict
    }
    if len(subprocs) >= 3:
        init_kw.setdefault("chat_template", getattr(subprocs[2], "chat_template", None))
    processor = EmbeddingGemma2Processor(*subprocs, **init_kw)
    if hasattr(model, "attach_processor"):
        model.attach_processor(processor)
    return model, processor


def _load(provider):
    import mlx.core as mx
    from .common import mlx_vlm_adapter
    from .common.mlx_stream import generation_stream

    load_model = mlx_vlm_adapter.load_model_and_processor
    model_path = provider.config["model_path"]
    with mx.stream(generation_stream):
        if read_json(Path(model_path) / "config.json").get("model_type") == EMBEDDING_GEMMA2["mlx"]:
            provider.model, provider.processor = _load_embedding_gemma2_tf5(model_path)
        else:
            provider.model, provider.processor = load_model(model_path)
        materialize_state(provider.model)
    bind_position_gather(provider.model)
    provider.context_length = provider.embedding["max_input_tokens"]


def materialize_state(model):
    """Detach every array from the loading worker's lazy stream graph."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    # parameters() excludes private buffers (e.g. rotary _frequencies).
    # Those are model state too, and inference may lease a different worker.
    mx.eval([value for _, value in tree_flatten(model.state) if isinstance(value, mx.array)])


def _messages(prompt, parts):
    content = [{"type": p["type"], **({"text": p["text"]} if p["type"] == "text"
               else {"url": p["path"]})} for p in parts]
    messages = ([{"role": "system", "content": prompt}] if prompt else [])
    messages.append({"role": "user", "content": content})
    return messages


def _render(provider, conversations, *, vision_tokens=None):
    processor_kwargs: dict = {"padding": True, "truncation": False}
    if vision_tokens is not None:
        processor_kwargs["images_kwargs"] = {"max_soft_tokens": vision_tokens}
    return provider.processor.apply_chat_template(
        conversations, tokenize=True, return_dict=True, return_tensors="mlx",
        load_audio_from_video=False, processor_kwargs=processor_kwargs,
    )


def _too_long(provider, index, length):
    return InvalidGenerationRequest(
        f"input[{index}]: expanded input has {length} tokens; limit is {provider.context_length}")


def _embed_one(provider, index, item, vectors, *, vision_tokens=None):
    import mlx.core as mx
    item_vt = vision_tokens if (vision_tokens is not None and any(p["type"] == "image" for p in item[1])) else None
    try:
        inputs = _render(provider, _messages(*item), vision_tokens=item_vt)
        length = int(inputs["input_ids"].shape[-1])
        if length > provider.context_length:
            raise _too_long(provider, index, length)
        output = provider.model(**trim_visual_padding(dict(inputs))).text_embeds
        mx.eval(output)
    except (ValueError, TypeError) as exc:
        raise InvalidGenerationRequest(f"input[{index}]: {exc}") from exc
    vectors[index] = output[0].tolist()
    return length


def _embed_audio_windows(provider, index, prompt, part, vectors, abort):
    """Slice an audio item into sliding <=30s windows with optional stride.

    For clips <= 30s returns whole-clip primary embedding plus per-window vectors
    (reusing the single window when one window covers the clip). For clips > 30s
    returns the L2-normalized mean of window vectors as the primary embedding.
    """
    import mlx.core as mx
    from .audio_windows import embed_audio_windows

    def forward(inputs):
        out = provider.model(**trim_visual_padding(inputs)).text_embeds
        mx.eval(out)
        return out[0].tolist()

    try:
        primary, windows, tokens = embed_audio_windows(
            provider, prompt, part, lambda: check_cancel(abort),
            lambda length: _too_long(provider, index, length), forward)
    except (ValueError, TypeError) as exc:
        raise InvalidGenerationRequest(f"input[{index}]: {exc}") from exc
    vectors[index] = {"embedding": primary, "windows": windows}
    return tokens


def _embed_video_windows(provider, index, prompt, part, vectors, abort):
    """Add per-window vectors beside the item's whole-video vector.

    The whole-video vector stays mlx-vlm's own sampling (the path the
    reference parity probe certifies); windows are extra vectors. A clip that
    fits one window still gets its own window forward: the window picker can
    land one frame away from upstream's sampler on fractional frame rates.
    """
    import mlx.core as mx
    from .video_windows import embed_windows

    def forward(inputs):
        out = provider.model(**trim_visual_padding(inputs)).text_embeds
        mx.eval(out)
        return out[0].tolist()
    try:
        windows, tokens = embed_windows(
            provider, prompt, part, lambda: check_cancel(abort),
            lambda length: _too_long(provider, index, length), forward)
    except (ValueError, TypeError) as exc:
        raise InvalidGenerationRequest(f"input[{index}]: {exc}") from exc
    vectors[index] = {"embedding": vectors[index], "windows": windows}
    return tokens


def _embed_text_rows(provider, rows, items, vectors, abort):
    """All text-only items in one render, then padded forwards in chunks.

    Each row's own length comes from its attention mask, so token counts and
    the context check equal the single-item path. A chunk holds consecutive
    rows while rows * longest row stays within one context of padded tokens.
    """
    import mlx.core as mx
    try:
        inputs = _render(provider, [_messages(*items[i]) for i in rows])
    except (ValueError, TypeError):
        return sum(_embed_one(provider, i, items[i], vectors) for i in rows)  # names the bad index
    lengths = [int(n) for n in inputs["attention_mask"].sum(axis=-1).tolist()]
    for i, n in zip(rows, lengths):
        if n > provider.context_length:
            raise _too_long(provider, i, n)
    left = getattr(provider.processor.tokenizer, "padding_side", "right") == "left"
    start = 0
    while start < len(rows):
        end, longest = start, 0
        while end < len(rows) and (end - start + 1) * max(longest, lengths[end]) <= provider.context_length:
            longest = max(longest, lengths[end]); end += 1
        end = max(end, start + 1)
        longest = max(lengths[start:end])
        cols = slice(-longest, None) if left else slice(0, longest)
        output = provider.model(input_ids=inputs["input_ids"][start:end, cols],
                                attention_mask=inputs["attention_mask"][start:end, cols]).text_embeds
        mx.eval(output)
        for i, vector in zip(rows[start:end], output.tolist()):
            vectors[i] = vector
        start = end
        check_cancel(abort)
    return sum(lengths)


def embed(provider, items, abort, *, vision_tokens=None):
    import mlx.core as mx
    from .common.mlx_stream import generation_stream
    vectors, tokens = [None] * len(items), 0
    text_rows = [i for i, (_, parts) in enumerate(items) if all(p["type"] == "text" for p in parts)]
    text_set = set(text_rows)
    # Text batches; media items stay one forward each, which bounds media
    # allocations and permits cancellation between them. Upstream handles
    # composition within each item.
    with mx.stream(generation_stream):
        check_cancel(abort)
        if text_rows:
            tokens += _embed_text_rows(provider, text_rows, items, vectors, abort)
        for index, item in enumerate(items):
            if index in text_set:
                continue
            check_cancel(abort)
            windowed = [p for p in item[1] if p.get("windows") is not None]
            if windowed and windowed[0]["type"] == "audio":
                tokens += _embed_audio_windows(provider, index, item[0], windowed[0], vectors, abort)
            else:
                tokens += _embed_one(provider, index, item, vectors, vision_tokens=vision_tokens)
                if windowed:
                    tokens += _embed_video_windows(provider, index, item[0], windowed[0], vectors, abort)
            check_cancel(abort)
    return vectors, tokens
