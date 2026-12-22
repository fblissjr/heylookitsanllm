# src/heylook_llm/providers/common/vlm_inputs.py
"""
Standalone VLM input preparation for vision requests.

Extracts image URLs from messages, loads images in parallel, and formats
the prompt using the VLM's chat template. Handles both ContentPart objects
and dict formats, with error recovery for template failures.

Previously embedded as VLMVisionStrategy._prepare_vlm_inputs_parallel().
"""

import inspect
import re
from typing import Any, List, Sequence, Tuple
import weakref

from PIL import Image

from .vision_resize import apply_image_budgets


def thinking_for_template(msg_dict: dict, template_info=None) -> dict:
    """Hand an assistant message's ``thinking`` to the chat template the way
    THIS template can take it (v1.79.63):

    - the template reads ``reasoning_content`` -> pass it under that key and
      let the template render (or drop) it: Qwen3.8 keeps every turn's
      reasoning, gemma-4 only tool-call turns' and strips channel markers
      from content;
    - a ``<think>``-marker template that does not -> reconstruct the tags
      into content (the pre-v1.79.63 behaviour, and still right for Qwen3);
    - anything else -> drop it. Baking ``<think>`` text into a gemma or
      harmony prompt is noise the model never emitted.

    ``template_info=None`` (no probe available) keeps the old reconstruction,
    so a caller without a probe gets the pre-v1.79.63 behaviour. The ``thinking``
    key never reaches the template either way.
    """
    thinking = msg_dict.get('thinking')
    if not thinking or msg_dict.get('role') != 'assistant':
        msg_dict.pop('thinking', None)
        return msg_dict
    if template_info is None or getattr(template_info, 'has_thinking_markers', False) \
            and not getattr(template_info, 'reads_reasoning_content', False):
        open_tag = getattr(template_info, 'thinking_open_tag', '<think>') or '<think>'
        close_tag = getattr(template_info, 'thinking_close_tag', '</think>') or '</think>'
        return _reconstruct_thinking(msg_dict, open_tag=open_tag, close_tag=close_tag)
    msg_dict.pop('thinking', None)
    if getattr(template_info, 'reads_reasoning_content', False):
        msg_dict['reasoning_content'] = thinking
    return msg_dict


def _reconstruct_thinking(
    msg_dict: dict, *, open_tag: str = "<think>", close_tag: str = "</think>"
) -> dict:
    """Reconstruct model-specific thinking tags in assistant message content.

    If an assistant message carries a 'thinking' field, prepend the model's
    thinking markers (e.g. ``<think>...</think>`` or ``[THINK]...[/THINK]``)
    so the tokenizer sees the full thinking block as part of the content.
    The 'thinking' key is removed from the dict so it does not leak into the
    chat template.
    """
    thinking = msg_dict.pop('thinking', None)
    if thinking and msg_dict.get('role') == 'assistant':
        content = msg_dict.get('content', '')
        if open_tag == "[THINK]":
            msg_dict['content'] = f"{open_tag}{thinking}{close_tag}{content}"
        else:
            msg_dict['content'] = f"{open_tag}\n{thinking}\n{close_tag}\n{content}"
    return msg_dict


def content_for_template(parts: list):
    """Content for ONE message, in the shape mlx-vlm / Jinja templates expect.

    A message carrying images or videos travels as BLOCK-form content with one
    bare ``{"type": "image"}`` / ``{"type": "video"}`` marker per media item in
    the exact order the message's parts were sent.

    Text-only messages keep travelling as a plain string, so a conversation
    with no media renders byte-identically to before this change.
    """
    blocks = []
    has_media = False
    for part in parts:
        if part.type == "image_url":
            blocks.append({"type": "image"})
            has_media = True
        elif part.type == "input_video":
            blocks.append({"type": "video"})
            has_media = True
        elif part.type == "text" and part.text:
            blocks.append({"type": "text", "text": part.text})
    if has_media:
        return blocks
    return " ".join(b["text"] for b in blocks)


def extract_video_parts(messages: List) -> list:
    """Collect ``InputVideo`` payloads from messages in exact marker order."""
    videos = []
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for part in content:
                if getattr(part, "type", None) == "input_video" and getattr(part, "input_video", None) is not None:
                    videos.append(part.input_video)
    return videos


def system_prefix_tokens(system_content: str | list, render, tokenize) -> list[int] | None:
    """The tokens every conversation that opens with this system message
    starts with, as the template in force renders them.

    The template is rendered twice, the system message followed by two
    different one-word user turns, and cut where the two token lists part.
    That is the system turn plus whatever the template puts before a user's
    words, found without knowing any family's role markers. The prefix cache
    snapshots there, so a new conversation with the same system prompt
    restores it (``vlm_engine.install_capture_policy``). None when the two
    renders share nothing."""
    renders = [render([{"role": "system", "content": system_content},
                       {"role": "user", "content": word}]) for word in ("a", "b")]
    a, b = (tokenize(r) for r in renders)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return list(a[:n]) or None


def leading_user_image_prefix_tokens(
    system_content: str | None,
    num_images: int,
    render,
    tokenize,
) -> list[int] | None:
    """Tokens shared by any conversation opening with ``system_content`` (if any)
    and ``num_images`` leading images on the first user turn (e.g. hoisted
    ``system_media`` on vision models without native system-role media).

    Uses the same two-word diff as ``system_prefix_tokens`` so a second chat
    reusing the same preset + reference image(s) restores past the image tokens.
    """
    if num_images <= 0:
        return None
    head = [{"role": "system", "content": system_content}] if system_content else []
    img_blocks = [{"type": "image"} for _ in range(num_images)]
    renders = [
        render([*head, {"role": "user", "content": [*img_blocks, {"type": "text", "text": word}]}])
        for word in ("a", "b")
    ]
    a, b = (tokenize(r) for r in renders)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return list(a[:n]) or None


def carry_message_extras(source: list, rebuilt: list) -> list:
    """``rebuilt`` (mlx-vlm's per-model message shapes) with every key of
    the matching ``source`` message it lacks put back.

    ``mlx_vlm.prompt_utils.apply_chat_template(return_messages=True)`` keeps
    only role and content, so ``reasoning_content`` (and anything else a
    template reads off a message) never reached the template on the VLM
    path. Same count and order in, same out; if mlx-vlm ever changes the
    count, the messages are returned untouched rather than mismatched.
    """
    if len(source) != len(rebuilt):
        return rebuilt
    for src, dst in zip(source, rebuilt):
        if not isinstance(src, dict) or not isinstance(dst, dict):
            continue
        for key, value in src.items():
            if key not in dst:
                dst[key] = value
    return rebuilt


def continue_from_generation_prompt(prompt, messages, render_generation_prompt):
    """A content continuation, rebuilt on the prompt the reply was generated
    under when the template's history render lost part of it.

    ``continue_final_message`` re-renders the partial reply as a HISTORY
    turn. Where a template's generation prompt adds something after the role
    header that its history render does not reproduce -- gemma-4 with
    thinking off opens and closes an empty thought channel there -- the model
    is asked to extend a turn shaped unlike the one it wrote, and the
    continuation degrades into repetition (fixed-seed A/B, 2026-09-23, record
    in internal/claude/w2/: with the channel restored it stays clean). So: if the
    generation prompt for the history before the reply EXTENDS everything
    the continuation render put before the reply's text, continue from the
    generation prompt plus that text -- exactly what the model saw. Anything
    else (the reply carries thinking, the render rewrote the text, a
    tokenized template) keeps the continuation render unchanged."""
    content = messages[-1].get("content") if messages else None
    if not isinstance(prompt, str) or not isinstance(content, str) or not content:
        return prompt
    if not prompt.endswith(content):
        return prompt
    head = prompt[: len(prompt) - len(content)]
    generation = render_generation_prompt(messages[:-1])
    if isinstance(generation, str) and generation != head and generation.startswith(head):
        return generation + content
    return prompt


_WARM_SENTINEL_A = "XQZ_WARM_SENTINEL_A"
_WARM_SENTINEL_B = "KPV_WARM_SENTINEL_B"


def _common_prefix_seq(a, b):
    n = min(len(a), len(b))
    cut = next((i for i in range(n) if a[i] != b[i]), n)
    return a[:cut]


def _append_sentinel_to_user_msg(msg: dict, sentinel: str) -> dict:
    out = dict(msg)
    content = out.get("content")
    if isinstance(content, list):
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
        if blocks and isinstance(blocks[-1], dict) and blocks[-1].get("type") == "text":
            blocks[-1] = {**blocks[-1], "text": (blocks[-1].get("text") or "") + sentinel}
        else:
            blocks.append({"type": "text", "text": sentinel})
        out["content"] = blocks
    else:
        out["content"] = (str(content) if content is not None else "") + sentinel
    return out


def render_warm_prompt(
    messages: list[dict],
    render_fn,
    *,
    open_final_user_turn: bool = False,
):
    """Render an exact cache-warm prefix using a two-sentinel common-prefix diff.

    Handles all three `POST /v1/cache/warm` shapes without relying on HF
    `continue_final_message` (which fails on image-only user turns and on
    `Qwen4VLProcessor`):
    - `open_final_user_turn=True`: leaves the trailing `user` turn open right
      after `<|vision_end|>` (or trailing user text) before `<|im_end|>\\n`.
    - `open_final_user_turn=False` with empty/non-user trailing message
      (e.g. system-only `[system]` or `[system, user, assistant]`): renders
      up to the start of the next `user` turn (`<|im_start|>user\\n`), even on
      templates (Qwen3.5) that raise when no user message is present.
    - `open_final_user_turn=False` with a trailing `user` message: renders
      normally with the generation prompt.
    """
    if open_final_user_turn:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("open_final_user_turn requires a trailing user message")
        msgs_a = [*messages[:-1], _append_sentinel_to_user_msg(messages[-1], _WARM_SENTINEL_A)]
        msgs_b = [*messages[:-1], _append_sentinel_to_user_msg(messages[-1], _WARM_SENTINEL_B)]
        return _common_prefix_seq(render_fn(msgs_a), render_fn(msgs_b))
    if not messages or messages[-1].get("role") != "user":
        msgs_a = [*messages, {"role": "user", "content": _WARM_SENTINEL_A}]
        msgs_b = [*messages, {"role": "user", "content": _WARM_SENTINEL_B}]
        return _common_prefix_seq(render_fn(msgs_a), render_fn(msgs_b))
    return render_fn(messages)


def prepare_vlm_inputs_parallel(
    messages: List,
    processor,
    config,
    batch_vision_processor,
    vlm_apply_chat_template_fn,
    enable_thinking=None,
    depth=None,
    preserve_thinking=None,
    template_info=None,
    continue_final_message: bool = False,
    tools=None,
    tool_choice=None,
    warm_only: bool = False,
    open_final_user_turn: bool = False,
) -> Tuple[List[Image.Image], str, bool, List[str]]:
    """Prepare VLM inputs with parallel image loading.

    Args:
        messages: List of ChatMessage objects (with .content, .role, etc.)
        processor: VLM processor (for tokenizer and chat template)
        config: Model config (model_type, etc.)
        batch_vision_processor: BatchVisionProcessor for parallel image loading
        vlm_apply_chat_template_fn: Function to apply VLM chat template
        enable_thinking: Template thinking toggle forwarded to the template
            function (None = leave the template to its default)
        continue_final_message: leave the final message's turn OPEN so
            generation finishes it.

    A template that cannot render these messages RAISES (whatever
    ``vlm_apply_chat_template_fn`` raises; it maps a continuation failure to a
    400 itself). Until v2.0.58 this function caught every exception and walked
    a ladder instead -- the tokenizer's template with a fresh generation
    prompt, then a bare ``role: content`` join -- so a broken template produced
    a confident answer to a prompt the model was never trained on, with one
    ERROR line in the log to show for it. Checked before removing: no installed
    mlx-vlm-routed model reached either rung.

    Returns:
        Tuple of (images, formatted_prompt, has_images, image_urls)
    """
    image_urls = []
    budgets = []
    has_images = False

    # First pass: collect image URLs in exact message/part order.
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            for part in content:
                if part.type == 'image_url':
                    image_urls.append(part.image_url.url)
                    budgets.append(getattr(part.image_url, "max_tokens", None))
                    has_images = True

    # Load all images in parallel
    if image_urls:
        try:
            images = apply_image_budgets(
                batch_vision_processor.load_images_parallel(image_urls), budgets, processor)
        except Exception as e:  # noqa: BLE001 - any unreadable image is the client's to fix
            from ..base import InvalidGenerationRequest
            raise InvalidGenerationRequest(f"An image in this request could not be read: {e}") from e
    else:
        images = []

    safe_messages, active_tools = build_vlm_template_messages(
        messages, template_info=template_info, tools=tools, tool_choice=tool_choice
    )

    # vlm_apply_chat_template performs the enable_thinking None-guard itself
    num_videos = len(extract_video_parts(messages))
    template_extra = {"tools": active_tools} if active_tools else {}
    if num_videos > 0:
        template_extra["num_videos"] = num_videos
    if warm_only:
        formatted_prompt = render_warm_prompt(
            safe_messages,
            lambda msgs: vlm_apply_chat_template_fn(
                processor, config, msgs, num_images=len(images),
                enable_thinking=enable_thinking,
                depth=depth,
                continue_final_message=False,
                **template_extra,
            ),
            open_final_user_turn=open_final_user_turn,
        )
    else:
        formatted_prompt = vlm_apply_chat_template_fn(
            processor, config, safe_messages, num_images=len(images),
            enable_thinking=enable_thinking,
            depth=depth,
            continue_final_message=continue_final_message,
            **template_extra,
        )
        if continue_final_message:
            # The final message is an assistant turn (no media), so the image
            # count is the same without it.
            formatted_prompt = continue_from_generation_prompt(
                formatted_prompt, safe_messages,
                lambda msgs: vlm_apply_chat_template_fn(
                    processor, config, msgs, num_images=len(images),
                    enable_thinking=enable_thinking, depth=depth,
                    continue_final_message=False, **template_extra))

    return images, formatted_prompt, has_images, image_urls


# ---------------------------------------------------------------------------
# Literal special-token protection (`parse_special=False` equivalent for MLX)
# ---------------------------------------------------------------------------

_SPECIAL_SCAN_CACHE: "weakref.WeakKeyDictionary[Any, tuple[tuple[str, ...], re.Pattern[str] | None]]" = (
    weakref.WeakKeyDictionary()
)
_SENTINEL_PREFIX = "\ue000HEYLOOK_LIT_"
_SENTINEL_SUFFIX = "\ue001"


def tokenizer_special_strings(tokenizer: Any) -> tuple[str, ...]:
    """Return every declared special control/media token string on ``tokenizer``, longest-first."""
    if tokenizer is None:
        return ()
    try:
        cached = _SPECIAL_SCAN_CACHE.get(tokenizer)
        if cached is not None:
            return cached[0]
    except TypeError:
        cached = None

    found: set[str] = set()
    decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(decoder, dict):
        for added in decoder.values():
            if getattr(added, "special", False):
                content = getattr(added, "content", None)
                if isinstance(content, str) and content:
                    found.add(content)
    all_specials = getattr(tokenizer, "all_special_tokens", None)
    if isinstance(all_specials, (list, tuple, set)):
        for tok in all_specials:
            if isinstance(tok, str) and tok:
                found.add(tok)

    ordered = tuple(sorted(found, key=len, reverse=True))
    pattern = re.compile("|".join(re.escape(s) for s in ordered)) if ordered else None
    try:
        _SPECIAL_SCAN_CACHE[tokenizer] = (ordered, pattern)
    except TypeError:
        pass
    return ordered


def _special_pattern(tokenizer: Any) -> re.Pattern[str] | None:
    if tokenizer is None:
        return None
    try:
        cached = _SPECIAL_SCAN_CACHE.get(tokenizer)
        if cached is not None:
            return cached[1]
    except TypeError:
        pass
    ordered = tokenizer_special_strings(tokenizer)
    try:
        cached = _SPECIAL_SCAN_CACHE.get(tokenizer)
        if cached is not None:
            return cached[1]
    except TypeError:
        pass
    return re.compile("|".join(re.escape(s) for s in ordered)) if ordered else None


def _encode_literal_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode literal user/corpus text without matching declared special tokens."""
    if not text:
        return []
    try:
        ids = tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
    except TypeError:
        ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(t) for t in ids]


def protect_messages_special_tokens(
    messages: Sequence[Any],
    tokenizer: Any,
    *,
    roles: tuple[str, ...] = ("user", "system", "tool"),
) -> tuple[list[Any], dict[str, str]]:
    """Substitute text segments containing literal special tokens with deterministic sentinels.

    Fast path: returns ``(list(messages), {})`` with zero message copies when no
    text in ``roles`` contains any declared special token string on ``tokenizer``.
    Supports both ``ChatMessage`` objects and plain ``dict`` messages.
    """
    pat = _special_pattern(tokenizer)
    if pat is None or not messages:
        return list(messages), {}

    role_set = set(roles)
    all_texts: list[str] = []
    any_hit = False
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if isinstance(content, str):
            all_texts.append(content)
            if role in role_set and pat.search(content):
                any_hit = True
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        t = part["text"]
                        all_texts.append(t)
                        if role in role_set and pat.search(t):
                            any_hit = True
                elif getattr(part, "type", None) == "text" and isinstance(getattr(part, "text", None), str):
                    t = part.text
                    all_texts.append(t)
                    if role in role_set and pat.search(t):
                        any_hit = True

    if not any_hit:
        return list(messages), {}

    protected_spans: dict[str, str] = {}
    counter = 0

    def _next_sentinel(raw_text: str) -> str:
        nonlocal counter
        while True:
            cand = f"{_SENTINEL_PREFIX}{counter}{_SENTINEL_SUFFIX}"
            counter += 1
            if cand not in protected_spans and all(cand not in t for t in all_texts):
                protected_spans[cand] = raw_text
                return cand

    out: list[Any] = []
    for msg in messages:
        is_dict = isinstance(msg, dict)
        role = msg.get("role") if is_dict else getattr(msg, "role", None)
        if role not in role_set:
            out.append(msg)
            continue
        content = msg.get("content") if is_dict else getattr(msg, "content", None)
        if isinstance(content, str):
            if pat.search(content):
                sentinel = _next_sentinel(content)
                if is_dict:
                    copied = dict(msg)
                    copied["content"] = sentinel
                    out.append(copied)
                else:
                    out.append(msg.model_copy(update={"content": sentinel}))
            else:
                out.append(msg)
        elif isinstance(content, list):
            changed = False
            new_parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text" and isinstance(part.get("text"), str) and pat.search(part["text"]):
                        p_copy = dict(part)
                        p_copy["text"] = _next_sentinel(part["text"])
                        new_parts.append(p_copy)
                        changed = True
                    else:
                        new_parts.append(part)
                elif (
                    getattr(part, "type", None) == "text"
                    and isinstance(getattr(part, "text", None), str)
                    and pat.search(part.text)
                ):
                    new_parts.append(part.model_copy(update={"text": _next_sentinel(part.text)}))
                    changed = True
                else:
                    new_parts.append(part)
            if changed:
                if is_dict:
                    copied = dict(msg)
                    copied["content"] = new_parts
                    out.append(copied)
                else:
                    out.append(msg.model_copy(update={"content": new_parts}))
            else:
                out.append(msg)
        else:
            out.append(msg)

    return out, protected_spans


def tokenize_protected_prompt(
    prompt: str,
    protected_spans: dict[str, str],
    tokenizer: Any,
) -> list[int]:
    """Tokenize ``prompt``, encoding sentinel spans with ``split_special_tokens=True``."""
    if not protected_spans:
        return [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]

    split_re = re.compile(
        "(" + "|".join(re.escape(s) for s in sorted(protected_spans, key=len, reverse=True)) + ")"
    )
    out: list[int] = []
    for piece in split_re.split(prompt):
        if not piece:
            continue
        raw = protected_spans.get(piece)
        if raw is not None:
            out.extend(_encode_literal_no_special(tokenizer, raw))
        else:
            out.extend(int(t) for t in tokenizer.encode(piece, add_special_tokens=False))
    return out


def splice_protected_vlm_inputs(
    inputs: dict[str, Any],
    protected_spans: dict[str, str],
    tokenizer: Any,
) -> dict[str, Any]:
    """Replace sentinel token subsequences in ``prepare_inputs`` output with literal tokens.

    Preserves real image/video placeholder expansions and updates aligned 1-D/2-D
    auxiliary tensors (``attention_mask``, ``mm_token_type_ids``, ``token_type_ids``).
    """
    if not protected_spans or "input_ids" not in inputs:
        return inputs

    raw_ids = inputs["input_ids"]
    if hasattr(raw_ids, "ndim"):
        was_1d = raw_ids.ndim == 1
    else:
        was_1d = not (isinstance(raw_ids, list) and bool(raw_ids) and isinstance(raw_ids[0], list))
    if hasattr(raw_ids, "tolist"):
        id_list = raw_ids.tolist()
    else:
        id_list = list(raw_ids)
    if not was_1d:
        if len(id_list) != 1:
            return inputs
        id_list = id_list[0]
    seq = [int(t) for t in id_list]

    def _to_1d_list(arr: Any) -> tuple[list[int], bool, Any]:
        if hasattr(arr, "ndim"):
            arr_1d = arr.ndim == 1
        else:
            arr_1d = not (isinstance(arr, list) and bool(arr) and isinstance(arr[0], list))
        vals = arr.tolist() if hasattr(arr, "tolist") else list(arr)
        if not arr_1d:
            vals = vals[0]
        return [int(v) for v in vals], arr_1d, getattr(arr, "dtype", None)

    aux_seqs: dict[str, tuple[list[int], bool, Any, int]] = {}
    for key, fill in (
        ("attention_mask", 1),
        ("mm_token_type_ids", 0),
        ("token_type_ids", 0),
    ):
        arr = inputs.get(key)
        if arr is not None:
            vals, arr_1d, dtype = _to_1d_list(arr)
            if len(vals) == len(seq):
                aux_seqs[key] = (vals, arr_1d, dtype, fill)

    changed = False
    for sentinel, raw_text in protected_spans.items():
        s_ids = [int(t) for t in tokenizer.encode(sentinel, add_special_tokens=False)]
        if not s_ids:
            continue
        rep_ids = _encode_literal_no_special(tokenizer, raw_text)
        m = len(s_ids)
        i = 0
        while i <= len(seq) - m:
            if seq[i : i + m] == s_ids:
                seq[i : i + m] = rep_ids
                for key, (vals, arr_1d, dtype, fill) in aux_seqs.items():
                    vals[i : i + m] = [fill] * len(rep_ids)
                i += len(rep_ids)
                changed = True
            else:
                i += 1

    if not changed:
        return inputs

    out = dict(inputs)
    if hasattr(raw_ids, "dtype") and type(raw_ids).__module__.startswith("mlx"):
        import mlx.core as mx

        out["input_ids"] = mx.array(seq if was_1d else [seq], dtype=raw_ids.dtype)
        for key, (vals, arr_1d, dtype, _) in aux_seqs.items():
            out[key] = mx.array(vals if arr_1d else [vals], dtype=dtype)
    else:
        out["input_ids"] = seq if was_1d else [seq]
        for key, (vals, arr_1d, _, _) in aux_seqs.items():
            out[key] = vals if arr_1d else [vals]
    return out


# ---------------------------------------------------------------------------
# Multimodal input normalization & **kwargs add_special_tokens forwarding
# ---------------------------------------------------------------------------


def build_vlm_template_messages(
    messages: Sequence[Any],
    *,
    template_info: Any = None,
    tools: Any = None,
    tool_choice: Any = None,
) -> tuple[list[dict[str, Any]], Any]:
    """Build normalized block-form message dicts + active tools for VLM chat templates."""
    from ...tool_calling import normalize_tool_calls_for_jinja, prepare_tool_choice_policy

    text_messages: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            msg_dict: dict[str, Any] = {
                "role": msg.role,
                "content": content_for_template(content),
            }
            if hasattr(msg, "thinking") and msg.thinking:
                msg_dict = thinking_for_template(
                    {**msg_dict, "thinking": msg.thinking}, template_info
                )
        elif isinstance(content, str):
            msg_dict = {"role": msg.role, "content": content}
            if hasattr(msg, "thinking") and msg.thinking:
                msg_dict = thinking_for_template(
                    {**msg_dict, "thinking": msg.thinking}, template_info
                )
        else:
            continue
        if getattr(msg, "tool_calls", None):
            msg_dict["tool_calls"] = normalize_tool_calls_for_jinja(msg.tool_calls)
        if getattr(msg, "tool_call_id", None):
            msg_dict["tool_call_id"] = msg.tool_call_id
        if getattr(msg, "name", None):
            msg_dict["name"] = msg.name
        text_messages.append(msg_dict)

    safe_messages: list[dict[str, Any]] = []
    for msg_d in text_messages:
        safe = dict(msg_d)
        if not isinstance(safe.get("role"), str):
            safe["role"] = str(safe.get("role"))
        if not isinstance(safe.get("content"), (str, list)):
            safe["content"] = str(safe.get("content"))
        safe_messages.append(safe)

    return prepare_tool_choice_policy(safe_messages, tools, tool_choice)


def _build_add_special_tokens_proxy(processor: Any, *, add_special_tokens: bool) -> Any:
    """Wrap a ``**kwargs`` processor so ``mlx_vlm.utils.process_inputs`` forwards
    ``add_special_tokens``.

    ``mlx_vlm.utils.process_inputs`` checks ``"add_special_tokens" in parameters``
    on ``inspect.signature(getattr(processor, "process", processor))`` and ignores
    ``**kwargs`` (``VAR_KEYWORD``). Processors like ``Gemma4Processor`` and
    ``MuseGlimmerProcessor`` therefore receive no ``add_special_tokens=False`` on
    multimodal turns, causing their tokenizer to prepend a second ``<bos>`` token
    (busting every text->image prefix cache lookup and corrupting vision prompts).
    """
    if processor is None or "unittest.mock" in type(processor).__module__:
        return processor
    has_process = callable(getattr(processor, "process", None))
    target = getattr(processor, "process", processor)
    if not callable(target):
        return processor
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return processor
    params = list(sig.parameters.values())
    if "add_special_tokens" in sig.parameters:
        return processor
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return processor

    new_params = []
    inserted = False
    for p in params:
        if p.kind == inspect.Parameter.VAR_KEYWORD and not inserted:
            new_params.append(
                inspect.Parameter(
                    "add_special_tokens",
                    inspect.Parameter.KEYWORD_ONLY,
                    default=add_special_tokens,
                )
            )
            inserted = True
        new_params.append(p)
    patched_sig = sig.replace(parameters=new_params)

    def _invoke(*args, **kwargs):
        try:
            return target(*args, **kwargs)
        except TypeError as exc:
            if "add_special_tokens" in kwargs and "add_special_tokens" in str(exc):
                retry = dict(kwargs)
                retry.pop("add_special_tokens", None)
                return target(*args, **retry)
            raise

    _invoke.__signature__ = patched_sig  # type: ignore[attr-defined]

    class _ProcessorForwardProxy:
        __slots__ = ("_proc", "_invoke")

        def __init__(self, proc, invoke):
            object.__setattr__(self, "_proc", proc)
            object.__setattr__(self, "_invoke", invoke)

        def __getattr__(self, name: str) -> Any:
            if name == "process" and has_process:
                return object.__getattribute__(self, "_invoke")
            return getattr(object.__getattribute__(self, "_proc"), name)

        def __call__(self, *args, **kwargs):
            return object.__getattribute__(self, "_invoke")(*args, **kwargs)

    if not has_process:
        class _CallableProxy(_ProcessorForwardProxy):
            __signature__ = patched_sig

        return _CallableProxy(processor, _invoke)
    return _ProcessorForwardProxy(processor, _invoke)


def _strip_spurious_leading_bos(
    inputs: dict[str, Any],
    processor: Any,
    prompts: Any,
) -> dict[str, Any]:
    """Strip a single duplicate leading BOS token if a processor ignored ``add_special_tokens=False``."""
    if not isinstance(inputs, dict) or "input_ids" not in inputs:
        return inputs
    if not isinstance(prompts, str) or not prompts:
        return inputs
    tokenizer = getattr(processor, "tokenizer", processor)
    bos_token = getattr(tokenizer, "bos_token", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if not isinstance(bos_token, str) or not bos_token or bos_id is None:
        return inputs
    if not prompts.startswith(bos_token) or prompts.startswith(bos_token + bos_token):
        return inputs

    raw_ids = inputs["input_ids"]
    seq_len = None
    first_two = None
    is_1d = False
    if hasattr(raw_ids, "ndim") and hasattr(raw_ids, "shape"):
        if raw_ids.ndim == 1 and int(raw_ids.shape[0]) >= 2:
            is_1d = True
            seq_len = int(raw_ids.shape[0])
            first_two = (int(raw_ids[0].item()), int(raw_ids[1].item()))
        elif raw_ids.ndim == 2 and int(raw_ids.shape[0]) == 1 and int(raw_ids.shape[1]) >= 2:
            seq_len = int(raw_ids.shape[1])
            first_two = (int(raw_ids[0, 0].item()), int(raw_ids[0, 1].item()))
    if first_two != (int(bos_id), int(bos_id)) or seq_len is None:
        return inputs

    out = dict(inputs)
    out["input_ids"] = raw_ids[1:] if is_1d else raw_ids[:, 1:]
    for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        arr = out.get(key)
        if arr is None or not hasattr(arr, "ndim") or not hasattr(arr, "shape"):
            continue
        if arr.ndim == 1 and int(arr.shape[0]) == seq_len:
            out[key] = arr[1:]
        elif arr.ndim == 2 and int(arr.shape[0]) == 1 and int(arr.shape[1]) == seq_len:
            out[key] = arr[:, 1:]
    return out


def _normalize_ragged_media_lists(inputs: dict[str, Any]) -> dict[str, Any]:
    """Convert ragged ``list[np.ndarray]`` media fields to ``list[mx.array]`` (float64-safe)."""
    if not isinstance(inputs, dict):
        return inputs
    import numpy as np

    try:
        import mlx.core as mx
    except ImportError:
        return inputs
    if not isinstance(getattr(mx, "array", None), type):
        return inputs

    out = inputs
    for key in (
        "pixel_values",
        "pixel_values_videos",
        "image_position_ids",
        "video_position_ids",
    ):
        val = out.get(key)
        if not isinstance(val, list) or not val:
            continue
        converted = []
        changed = False
        for item in val:
            if isinstance(item, np.ndarray):
                arr = item.astype(np.float32) if item.dtype == np.float64 else item
                converted.append(mx.array(arr))
                changed = True
            else:
                converted.append(item)
        if changed:
            if out is inputs:
                out = dict(inputs)
            out[key] = converted
    return out


def prepare_multimodal_inputs(
    processor: Any,
    *args: Any,
    prepare_fn,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run ``prepare_fn`` with ``add_special_tokens=False`` forwarding and ragged-list normalization."""
    add_special = kwargs.get("add_special_tokens", False)
    has_media = any(
        kwargs.get(k) is not None
        for k in ("images", "videos", "audio")
    )
    eff_processor = (
        _build_add_special_tokens_proxy(processor, add_special_tokens=bool(add_special))
        if has_media and add_special is False
        else processor
    )
    inputs = prepare_fn(eff_processor, *args, **kwargs)
    if has_media and add_special is False:
        prompts = kwargs.get("prompts")
        if prompts is None and args:
            prompts = args[0]
        inputs = _strip_spurious_leading_bos(inputs, processor, prompts)
    inputs = _normalize_ragged_media_lists(inputs)
    return inputs


# ---------------------------------------------------------------------------
# Prompt templating, thinking criteria & media-role guards (extracted from
# mlx_provider.py so image_plan.py, strategies, and unit tests stay zero-MLX)
# ---------------------------------------------------------------------------

def vlm_prepare_inputs(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Prepare VLM inputs with add_special_tokens forwarding and visual-padding trim."""
    from heylook_llm.models._primitives.processor import (
        prepare_inputs as _vlm_prepare_inputs,
        trim_visual_padding,
    )

    if args:
        proc, rest = args[0], args[1:]
        return trim_visual_padding(
            prepare_multimodal_inputs(proc, *rest, prepare_fn=_vlm_prepare_inputs, **kwargs)
        )
    if "processor" in kwargs:
        kw = dict(kwargs)
        proc = kw.pop("processor")
        return trim_visual_padding(
            prepare_multimodal_inputs(proc, prepare_fn=_vlm_prepare_inputs, **kw)
        )
    return trim_visual_padding(_vlm_prepare_inputs(*args, **kwargs))


def _resolve_enable_thinking(effective_request: dict) -> bool:
    """Explicit bool thinking switch materialized by the shared sampler cascade."""
    return bool(effective_request.get("enable_thinking"))


def _depth_kwargs(effective_request: dict, template_info: Any) -> dict | None:
    """``{variable: value}`` for the requested depth, using cached template controls."""
    from ...thinking_controls import depth_variable
    from .template_info import template_thinking_controls

    value = effective_request.get("reasoning_effort")
    if not value:
        return None
    return {depth_variable(template_thinking_controls(template_info)): value}


def _thinking_budget_criteria(request: Any, effective_request: dict, template_info: Any, tokenizer: Any):
    """Graceful thinking-budget criteria for this request, or None (plan W7)."""
    from ...reasoning_parser import starts_inside_thinking
    from .template_info import thinking_budget_close_sequence, validate_thinking_budget_support
    from .thinking_budget import GracefulThinkingBudgetCriteria
    from .thinking_phase import make_phase_session_from_template

    budget = effective_request.get("thinking_budget_tokens")
    raw_guard = effective_request.get("thinking_loop_guard")
    active_guard = raw_guard if raw_guard in ("standard", "strict") else None
    if not budget and active_guard is None:
        return None
    markers = validate_thinking_budget_support(
        template_info, budget=budget, loop_guard=active_guard, allow_channel_hop=True
    )
    close_seq = thinking_budget_close_sequence(template_info) if markers is None else None
    inject_fn = getattr(request, "starts_with_thinking_injection", None)
    starts_in_thinking = bool(inject_fn()) if callable(inject_fn) else request.resumes_thinking()
    if markers is None and close_seq is None:
        return None
    post_tool = bool(request.messages and request.messages[-1].role == "tool")
    if close_seq is not None:
        # Depth-only channel-hop templates (e.g. Muse 1.5) think by default even
        # when enable_thinking is omitted; only skip if explicitly disabled.
        effort = str(effective_request.get("reasoning_effort") or "").strip().lower()
        if effective_request.get("enable_thinking") is False or (
            not starts_in_thinking and effort in ("none", "off", "disabled")
        ):
            return None
        phase_session = make_phase_session_from_template(
            template_info,
            tokenizer,
            thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=starts_in_thinking,
            post_tool_response=post_tool,
        )
        if phase_session is None:
            return None
        return GracefulThinkingBudgetCriteria(
            tokenizer,
            int(budget) if budget else None,
            enable_thinking=True,
            close_sequence=close_seq,
            phase_session=phase_session,
            loop_guard=active_guard,
        )
    thinking = _resolve_enable_thinking(effective_request) or starts_in_thinking
    if not thinking:
        return None
    opener, closer = markers
    return GracefulThinkingBudgetCriteria(
        tokenizer,
        int(budget) if budget else None,
        thinking_end_token=closer,
        thinking_start_token=opener,
        enable_thinking=True,
        prompt_preopens_thinking=starts_inside_thinking(
            template_info,
            thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=starts_in_thinking,
            post_tool_response=post_tool,
        ),
        loop_guard=active_guard,
    )


def _end_thinking_criteria(request: Any, effective_request: dict, template_info: Any, tokenizer: Any):
    """Standby ``GracefulThinkingBudgetCriteria`` for mid-stream ``end_reasoning``."""
    from ...reasoning_parser import starts_inside_thinking
    from .template_info import thinking_budget_close_sequence, thinking_budget_markers
    from .thinking_budget import GracefulThinkingBudgetCriteria
    from .thinking_phase import make_phase_session_from_template

    if (
        effective_request.get("thinking_budget_tokens")
        or effective_request.get("thinking_loop_guard") in ("standard", "strict")
    ):
        return None
    markers = thinking_budget_markers(template_info)
    close_seq = thinking_budget_close_sequence(template_info) if markers is None else None
    if markers is None and close_seq is None:
        return None
    inject_fn = getattr(request, "starts_with_thinking_injection", None)
    starts_in_thinking = bool(inject_fn()) if callable(inject_fn) else request.resumes_thinking()
    post_tool = bool(request.messages and request.messages[-1].role == "tool")
    if close_seq is not None:
        effort = str(effective_request.get("reasoning_effort") or "").strip().lower()
        if effective_request.get("enable_thinking") is False or (
            not starts_in_thinking and effort in ("none", "off", "disabled")
        ):
            return None
        phase_session = make_phase_session_from_template(
            template_info,
            tokenizer,
            thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=starts_in_thinking,
            post_tool_response=post_tool,
        )
        if phase_session is None:
            return None
        return GracefulThinkingBudgetCriteria(
            tokenizer,
            0,
            enable_thinking=True,
            close_sequence=close_seq,
            phase_session=phase_session,
        )
    thinking = _resolve_enable_thinking(effective_request) or starts_in_thinking
    if not thinking:
        return None
    opener, closer = markers
    return GracefulThinkingBudgetCriteria(
        tokenizer,
        0,
        thinking_end_token=closer,
        thinking_start_token=opener,
        enable_thinking=True,
        prompt_preopens_thinking=starts_inside_thinking(
            template_info,
            thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=starts_in_thinking,
            post_tool_response=post_tool,
        ),
    )


def _thinking_resume(request: Any) -> str | None:
    """The partial thinking to RESUME, or None for every other request."""
    return request.messages[-1].thinking if request.resumes_thinking() else None


def _thinking_prefix(request: Any) -> str | None:
    """Caller-supplied opening thinking prefix, or None when unset/blank."""
    raw = getattr(request, "thinking_prefix", None)
    return raw if isinstance(raw, str) and raw.strip() else None


def _thinking_resume_opener(template_info: Any) -> str | None:
    """Delegate to the canonical owner ``template_info.thinking_resume_opener``."""
    from .template_info import thinking_resume_opener

    return thinking_resume_opener(template_info)


def _append_thinking_resume(prompt: str, thinking: str, template_info: Any) -> str:
    """Append partial ``thinking`` inside the family's open reasoning block."""
    from ..base import InvalidGenerationRequest
    from .template_info import thinking_resume_opener

    opener = thinking_resume_opener(template_info)
    if opener is None:
        raise InvalidGenerationRequest(
            "Resuming inside the thinking block is not supported for this "
            "model's template family yet -- edit the response box (even one "
            "word) to continue the answer instead, or regenerate."
        )
    head = prompt.rstrip()
    if head.endswith(opener.rstrip()):
        return head + "\n" + thinking.lstrip()
    return prompt + opener + thinking.lstrip()


def _apply_chat_template(
    tokenizer: Any,
    messages: Any,
    *,
    enable_thinking: Any,
    depth: Any,
    preserve_thinking: Any = None,
    continuing: bool,
    model_id: Any = None,
    tools: Any = None,
):
    """Render ``messages`` through ``tokenizer.apply_chat_template`` uniformly."""
    from ..base import InvalidGenerationRequest
    from .template_info import missing_template_error

    base_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": not continuing,
    }
    if continuing:
        base_kwargs["continue_final_message"] = True
    if tools:
        base_kwargs["tools"] = tools

    template_kwargs: dict[str, Any] = (
        {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    )
    if depth:
        template_kwargs.update(depth)
    if preserve_thinking is not None:
        template_kwargs["preserve_thinking"] = bool(preserve_thinking)

    try:
        try:
            return tokenizer.apply_chat_template(messages, **template_kwargs, **base_kwargs)
        except TypeError:
            try:
                return tokenizer.apply_chat_template(messages, **base_kwargs)
            except TypeError as te:
                if continuing:
                    raise InvalidGenerationRequest(
                        "This model's template stack cannot continue the "
                        "final message (continue_final_message unsupported)."
                    ) from te
                if tools:
                    raise InvalidGenerationRequest(
                        "This model's template stack cannot render tool definitions."
                    ) from te
                raise
    except ValueError as exc:
        err = missing_template_error(tokenizer, model_id)
        if err is not None:
            raise err from exc
        if continuing:
            raise InvalidGenerationRequest(
                f"Cannot continue the final message with this model's "
                f"chat template: {exc}"
            ) from exc
        raise


def vlm_apply_chat_template(
    processor: Any,
    config: Any,
    messages: Any,
    num_images: Any = None,
    enable_thinking: Any = None,
    depth: Any = None,
    preserve_thinking: Any = None,
    continue_final_message: bool = False,
    model_id: Any = None,
    tools: Any = None,
    num_videos: Any = None,
):
    """Apply chat template for VLM messages while preserving media & reasoning extras."""
    import logging as _logging

    from heylook_llm.models._primitives.processor import (
        apply_chat_template as _native_apply_chat_template,
    )

    num_images = num_images or 0
    num_videos = num_videos or 0

    def _is_image(item: Any) -> bool:
        return isinstance(item, dict) and item.get("type") in ("image", "image_url", "input_image")

    def _is_video(item: Any) -> bool:
        return isinstance(item, dict) and item.get("type") in ("video", "video_url", "input_video")

    def _is_media(item: Any) -> bool:
        return _is_image(item) or _is_video(item)

    has_system_media = any(
        m.get("role") == "system"
        and isinstance(m.get("content"), list)
        and any(_is_media(item) for item in m["content"])
        for m in messages
    )
    explicit_images = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for item in m["content"]
        if _is_image(item)
    )
    explicit_videos = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for item in m["content"]
        if _is_video(item)
    )
    if (
        (has_system_media or explicit_videos > 0)
        and explicit_images == num_images
        and explicit_videos == num_videos
    ):
        formatted_messages = [dict(m) for m in messages]
    else:
        mlx_vlm_kwargs: dict[str, Any] = {"num_images": num_images, "return_messages": True}
        if num_videos > 0:
            mlx_vlm_kwargs["num_videos"] = num_videos
        formatted_messages = _native_apply_chat_template(
            processor, config, messages, **mlx_vlm_kwargs
        )
        formatted_messages = carry_message_extras(messages, formatted_messages)

    tokenizer = getattr(processor, "tokenizer", processor)

    def render(msgs: Any):
        return _apply_chat_template(
            tokenizer,
            msgs,
            enable_thinking=enable_thinking,
            depth=depth,
            preserve_thinking=preserve_thinking,
            continuing=continue_final_message,
            model_id=model_id,
            tools=tools,
        )

    for msg in formatted_messages:
        content = msg.get("content")
        if isinstance(content, list) and not any(_is_media(i) for i in content):
            msg["content"] = "".join(
                (i.get("text") or i.get("content") or "") if isinstance(i, dict) else str(i)
                for i in content
            )

    if any(isinstance(m.get("content"), list) for m in formatted_messages):
        try:
            return render(formatted_messages)
        except Exception as exc:  # noqa: BLE001 - fallback below re-raises its own
            _logging.debug("structured chat content refused, flattening: %s", exc)

    image_token = getattr(processor, "image_token", getattr(tokenizer, "image_token", "<image>"))
    video_token = getattr(processor, "video_token", getattr(tokenizer, "video_token", "<video>"))
    for msg in formatted_messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get("type", "")
                    if item_type in ("text", "input_text"):
                        text = item.get("text", "") or item.get("content", "")
                        if text:
                            parts.append(text)
                    elif item_type in ("image", "image_url", "input_image"):
                        parts.append(image_token)
                    elif item_type in ("video", "video_url", "input_video"):
                        parts.append(video_token)
                elif isinstance(item, str):
                    parts.append(item)
            msg["content"] = " ".join(parts).strip() if parts else ""

    return render(formatted_messages)


def _has_audio_parts(messages: Any) -> bool:
    """True if any message carries an ``input_audio`` content part."""
    for message in messages:
        content = message.content
        if isinstance(content, list):
            for part in content:
                if getattr(part, "type", None) == "input_audio":
                    return True
    return False


def _has_video_parts(messages: Any) -> bool:
    """True if any message carries an ``input_video`` content part."""
    for message in messages:
        content = message.content
        if isinstance(content, list):
            for part in content:
                if getattr(part, "type", None) == "input_video":
                    return True
    return False


def _non_user_video_roles(messages: Any) -> list[str]:
    """Roles other than ``user`` carrying an ``input_video`` content part."""
    roles = []
    for message in messages:
        role = getattr(message, "role", None)
        if role == "user":
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, "type", None) == "input_video":
                roles.append(str(role))
                break
    return roles


def _non_user_image_roles(messages: Any, *, allow_system: bool = False) -> list[str]:
    """Roles not permitted to carry an image part, in order."""
    allowed = {"user", "system"} if allow_system else {"user"}
    roles = []
    for message in messages:
        role = getattr(message, "role", None)
        if role in allowed:
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, "type", None) == "image_url":
                roles.append(str(role))
                break
    return roles
