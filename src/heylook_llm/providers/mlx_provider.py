# src/heylook_llm/providers/mlx_provider.py
from __future__ import annotations

import gc
import logging
import json
import sys
import time
from pathlib import Path
from typing import Any, Generator, Dict, List, Optional, Tuple

import mlx.core as mx
from PIL import Image

from ..config import ChatRequest, ModelMetrics, MLX_RUNTIME_DEFAULT_FIELDS
from .abort import AbortEvent
from .base import BaseProvider, GenerationChunk, GenerationFailed, InvalidGenerationRequest, SamplingReport
# Layer-1 sampler floor -- provider-shared, defined in heylook_llm.samplers
# (the llama-server provider applies the same floor).
from ..capabilities import model_context_length
from ..samplers import load_vendor_sampling, resolve_effective_sampling_trace
from ..thinking_controls import detect as detect_thinking
from .common.samplers import build as build_sampler
from .common.gemma4_runtime import bind_gemma4_drafter, bind_gemma4_runtime
from .common.gemma4_vision import (
    bind_position_gather,
    bind_vision_pooler_fp32,
    trim_visual_padding,
)
from .common.qwen3_5_runtime import bind_qwen3_5_runtime
from .common.vlm_inputs import (
    carry_message_extras, continue_from_generation_prompt, thinking_for_template)
from .common.generation_core import continuation_detokenizer, detokenizer_source
from .common import mlx_stream, mlx_vlm_adapter, mlx_vlm_patches, vlm_engine
from ..models.registry import load_model_and_processor as vlm_load
from .common.mlx_vlm_adapter import (
    apply_chat_template as mlx_vlm_apply_chat_template,
    prepare_inputs as _vlm_prepare_inputs,
)
from .common.batch_vision import BatchVisionProcessor
from .common.vision_feature_cache import (
    VisionFeatureCache,
    per_image_content_keys,
)
from .common.loader_routing import (
    read_model_type,
    resolve_serves_vision,
    serves_video_for_config,
)
from .common.generation_gate import GenerationGate, GenerationCancelled, get_process_gate
from .common.template_info import (
    install_chat_template,
    missing_template_error,
    read_template_info,
    reply_follows_channel_hop,
    should_force_install,
    thinking_budget_markers,
)

# -- transformers 5.x compatibility patches (no torchvision) --
# On MLX-only setups, torchvision is absent and transformers assumes it is
# present when loading VLM processors. Two patches remain (verified still
# needed against transformers 5.5.4):
#   1. AutoVideoProcessor.from_pretrained hard-fails with ImportError
#   2. ProcessorMixin.__init__ rejects None for video_processor sub-processor
# Both make video-processor loading gracefully degrade to None.
# (Two earlier patches were removed 2026-07-06 as verified dead: the
# VIDEO_PROCESSOR_MAPPING_NAMES access is now backend-gated and raises before
# the patch can apply, and `from transformers.utils import auto_docstring`
# now binds the decorator function, not the submodule -- both no-oped.)
_log = logging.getLogger(__name__)


def vlm_prepare_inputs(*args, **kwargs):
    from .common.vlm_inputs import prepare_multimodal_inputs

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


def _apply_transformers_patches():
    try:
        from transformers.models.auto.video_processing_auto import AutoVideoProcessor
        _orig_vp_from_pretrained = AutoVideoProcessor.from_pretrained.__func__

        @classmethod
        def _soft_vp_from_pretrained(cls, *args, **kwargs):
            try:
                return _orig_vp_from_pretrained(cls, *args, **kwargs)
            except (ImportError, TypeError, ValueError):
                return None

        AutoVideoProcessor.from_pretrained = _soft_vp_from_pretrained
    except Exception as e:
        _log.debug("transformers patch 1 (AutoVideoProcessor) skipped: %s", e)

    try:
        from transformers import processing_utils as pu
        _orig_check = pu.ProcessorMixin.check_argument_for_proper_class

        def _lenient_check(self, attribute_name, arg):
            if arg is None and "video" in attribute_name:
                return None
            return _orig_check(self, attribute_name, arg)

        pu.ProcessorMixin.check_argument_for_proper_class = _lenient_check
    except Exception as e:
        _log.debug("transformers patch 2 (ProcessorMixin) skipped: %s", e)


_apply_transformers_patches()
del _apply_transformers_patches



# Process-global generation gate. There is ONE GPU, so generation must serialize
# across ALL loaded MLX models, not just within a single provider -- otherwise
# with max_loaded_models>1 two providers would run concurrent generations on the
# shared Metal command queue. Shared across every MLXProvider instance; the first
# provider created sets max_queue_depth (process-wide, documented in config).
def _get_generation_gate(max_waiting: int) -> "GenerationGate":
    # Moved to generation_gate.get_process_gate so the llama-server provider
    # can share it (v1.79.60). Kept as a name because tests and comments here
    # refer to it.
    return get_process_gate(max_waiting)


def _resolve_enable_thinking(effective_request: dict) -> bool:
    """The thinking flag this prompt is templated with.

    Read straight off the effective request: the shared cascade
    (``samplers.resolve_effective_sampling``) materializes ``enable_thinking``
    unconditionally, so the key is always present and already carries every
    layer -- request field, then model config. There is nothing left to
    resolve here.

    It must stay an explicit bool: an ABSENT kwarg hands the decision to the
    template's own default. Same value ``BaseProvider.effective_thinking``
    reports to the parser -- by construction now, not by two call sites
    agreeing to read the same thing.
    """
    return bool(effective_request.get("enable_thinking"))


def _depth_kwargs(effective_request: dict, template_info) -> dict | None:
    """``{variable: value}`` for the requested depth, named by the in-force
    template's own depth variable (plan W2: Muse's reasoning_strength,
    MiniMax's thinking_mode, ...). None when no depth is set."""
    from ..thinking_controls import depth_variable, detect

    value = effective_request.get("reasoning_effort")
    if not value:
        return None
    return {depth_variable(detect(getattr(template_info, "chat_template", None))): value}


def _thinking_budget_criteria(request: ChatRequest, effective_request: dict,
                              template_info, tokenizer):
    """Graceful thinking-budget criteria for this request, or None (plan W7).

    None when no budget was asked for, the model has no thinking format, or
    thinking is off: there is nothing to cap. A budget on a format the engine
    cannot force shut (harmony, Muse's recipient channels) is refused rather
    than ignored, whatever the switch says: those have no switch and always
    reason, so dropping the
    budget would let it think uncapped while the client believes it capped.
    The capability report never offers it there. The count starts where the
    parser starts reading thinking (``starts_inside_thinking``); a resumed
    thought's earlier text is not counted against the new budget. Once
    reasoning reaches the final 15% of ``thinking_budget_tokens`` (for budgets
    >= 32), ``GracefulThinkingBudgetCriteria`` closes cleanly at the next
    natural line break or sentence end instead of severing mid-word, falling
    back to a hard close one token past the budget (mlx-vlm's rule: the
    token that crosses it is still emitted).
    """
    budget = effective_request.get("thinking_budget_tokens")
    raw_guard = effective_request.get("thinking_loop_guard")
    active_guard = raw_guard if raw_guard in ("standard", "strict") else None
    if not budget and active_guard is None:
        return None
    markers = thinking_budget_markers(template_info)
    if markers is None and reply_follows_channel_hop(template_info):
        which = "thinking budget_tokens" if budget else "thinking_loop_guard"
        raise InvalidGenerationRequest(
            f"{which} is not supported for this model: its thinking "
            "format cannot be closed by the engine (it leaves the reasoning "
            "channel with a multi-token sequence)")
    thinking = _resolve_enable_thinking(effective_request) or request.resumes_thinking()
    if markers is None or not thinking:
        return None
    from .common.thinking_budget import GracefulThinkingBudgetCriteria
    from ..reasoning_parser import starts_inside_thinking

    opener, closer = markers
    post_tool = bool(request.messages and request.messages[-1].role == "tool")
    return GracefulThinkingBudgetCriteria(
        tokenizer, int(budget) if budget else None,
        thinking_end_token=closer, thinking_start_token=opener,
        enable_thinking=True,
        prompt_preopens_thinking=starts_inside_thinking(
            template_info, thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=request.resumes_thinking(),
            post_tool_response=post_tool),
        loop_guard=active_guard)


def _end_thinking_criteria(request: ChatRequest, effective_request: dict,
                           template_info, tokenizer):
    """Standby ``GracefulThinkingBudgetCriteria`` for mid-stream ``end_reasoning``
    signals when no upfront ``thinking_budget_tokens`` was set.

    Stays inactive until ``abort_event.pop_end_reasoning()`` fires so
    speculative decoding is not interrupted unless the user ends thinking.
    """
    if (
        effective_request.get("thinking_budget_tokens")
        or effective_request.get("thinking_loop_guard") in ("standard", "strict")
    ):
        return None
    markers = thinking_budget_markers(template_info)
    thinking = _resolve_enable_thinking(effective_request) or request.resumes_thinking()
    if markers is None or not thinking:
        return None
    from .common.thinking_budget import GracefulThinkingBudgetCriteria
    from ..reasoning_parser import starts_inside_thinking

    opener, closer = markers
    post_tool = bool(request.messages and request.messages[-1].role == "tool")
    return GracefulThinkingBudgetCriteria(
        tokenizer, 0, thinking_end_token=closer, thinking_start_token=opener,
        enable_thinking=True,
        prompt_preopens_thinking=starts_inside_thinking(
            template_info, thinking_enabled=True,
            continuing=request.is_continuation(),
            resumes_thinking=request.resumes_thinking(),
            post_tool_response=post_tool))


def _thinking_resume(request: ChatRequest) -> str | None:
    """The partial thinking to RESUME, or None for every other request.

    The decision is the request's own (``ChatRequest.resumes_thinking``, the
    one predicate the route's parser selection and the preview also read);
    this only hands back the trace when it says yes.
    """
    return request.messages[-1].thinking if request.resumes_thinking() else None


def _thinking_resume_opener(template_info) -> str | None:
    """The marker a mid-thought resume must re-open, by template family, or
    None when the family has no resumable block. Read off ModelTemplateInfo
    -- the same probe the reasoning parser is selected from, so the opener
    appended here is the one the parser will treat as already open.
    Every served family: the channel parsers take an
    initial-thinking state now, so the opener appended here is one the
    selected parser starts inside of.
    """
    if template_info is None:
        return None
    if getattr(template_info, "has_harmony_structure", False):
        return "<|channel|>analysis<|message|>"
    if getattr(template_info, "has_gemma_channel_structure", False):
        return "<|channel>thought\n"
    if getattr(template_info, "has_recipient_channel_structure", False):
        return " to=self<|message|>"
    if getattr(template_info, "has_message_frame_structure", False):
        return "<|message_model|><|content_thinking|>"
    if getattr(template_info, "has_thinking_markers", False):
        open_tag = getattr(template_info, "thinking_open_tag", "<think>") or "<think>"
        return open_tag if open_tag == "[THINK]" else f"{open_tag}\n"
    return None


def _append_thinking_resume(prompt: str, thinking: str, template_info) -> str:
    """``prompt`` (a fresh generation prompt, thinking ON) with the partial
    ``thinking`` appended INSIDE the block. If the template's generation
    prompt already opened the block (Qwen3.5+ pre-fills ``<think>``), the
    trace follows it directly; otherwise the opener is added first (Qwen3,
    whose model emits ``<think>`` itself)."""
    opener = _thinking_resume_opener(template_info)
    if opener is None:
        raise InvalidGenerationRequest(
            "Resuming inside the thinking block is not supported for this "
            "model's template family yet -- edit the response box (even one "
            "word) to continue the answer instead, or regenerate.")
    head = prompt.rstrip()
    if head.endswith(opener.rstrip()):
        return head + "\n" + thinking.lstrip()
    return prompt + opener + thinking.lstrip()


def _apply_chat_template(tokenizer, messages, *, enable_thinking, depth,
                         continuing: bool, model_id=None, tools=None):
    """Render ``messages`` through the tokenizer's chat template -- the ONE
    place that builds the kwargs and maps the failures, for the text path and
    the vision/VLM path alike.

    There were three hand-copies of this (text, VLM, batch) and they had
    drifted: only the text copy retried a narrow wrapper, only the text and
    batch copies named a missing template, the batch copy passed no
    ``enable_thinking`` at all (so mlx-lm silently injected True), and the VLM
    copy answered a TypeError by returning a ``role: content`` join -- a prompt
    with no template in it, handed to the model as if nothing had happened.

    ``enable_thinking`` None = omit the key (the template's own default);
    a bool is always sent.

    ``depth`` is ``{variable: value}`` for the template's own depth variable
    (``_depth_kwargs``; plan W2), or None to send nothing.

    ``continuing`` leaves the final message's turn OPEN so generation finishes
    it. transformers refuses ``continue_final_message`` together with
    ``add_generation_prompt``, hence the flip. A template stack that cannot
    continue is refused LOUDLY (400): rendering a closed turn instead would
    silently restart the message the caller asked to continue.
    """
    base_kwargs: dict = {"tokenize": False, "add_generation_prompt": not continuing}
    if continuing:
        base_kwargs["continue_final_message"] = True
    if tools:
        base_kwargs["tools"] = tools

    # Deliberately NOT in base_kwargs: the TypeError retry below re-passes
    # base_kwargs verbatim and drops only what is spelled out here, so a
    # wrapper with a narrow signature must be able to lose the depth variable
    # the same way it loses enable_thinking. In base_kwargs it would survive
    # the retry and fail it again. It is sent WHENEVER SET, never gated on
    # thinking: gpt-oss/harmony reads it unconditionally and has no
    # enable_thinking at all.
    template_kwargs: dict = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    if depth:
        template_kwargs.update(depth)

    try:
        try:
            return tokenizer.apply_chat_template(messages, **template_kwargs, **base_kwargs)
        except TypeError:
            # Can't tell WHICH kwarg the wrapper rejected; retry without the
            # template variables only. If continue_final_message itself is the
            # problem the retry fails the same way, and that is a refusal.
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
    except ValueError as e:
        # transformers raises a raw ValueError when the tokenizer has no chat
        # template at all; that message surfaces verbatim as the HTTP error
        # detail, so make it name the model and the fix. Decided from
        # tokenizer state, not upstream error prose.
        err = missing_template_error(tokenizer, model_id)
        if err is not None:
            raise err from e
        if continuing:
            # transformers also ValueErrors when the template rewrites the
            # final message so its content no longer ends the rendered text
            # -- user-actionable, not a server fault.
            raise InvalidGenerationRequest(
                f"Cannot continue the final message with this model's "
                f"chat template: {e}"
            ) from e
        raise


def vlm_apply_chat_template(processor, config, messages, num_images=None, enable_thinking=None,
                            depth=None,
                            continue_final_message=False, model_id=None, tools=None,
                            num_videos=None):
    """
    Apply chat template using mlx-vlm's prompt_utils.

    Uses mlx-vlm to build messages with image/video markers, then renders them
    through the tokenizer's own template so the template draws the media
    markup. Only a template that cannot render list content (mistral3,
    pixtral) gets it flattened to strings first.

    Args:
        processor: The model processor (contains tokenizer)
        config: Model config (contains model_type for proper formatting)
        messages: List of message dicts with 'role' and 'content'
        num_images: Number of images to add tokens for
        enable_thinking: Template thinking toggle. None = don't pass the kwarg
            (template default applies); a bool is forwarded to the template.
            Transformers passes extra kwargs through as template variables, so
            models without the variable ignore it.
        num_videos: Number of videos to add tokens for

    Returns:
        str: Formatted prompt string with proper media tokens
    """
    num_images = num_images or 0
    num_videos = num_videos or 0

    def _is_image(item) -> bool:
        return isinstance(item, dict) and item.get("type") in ("image", "image_url", "input_image")

    def _is_video(item) -> bool:
        return isinstance(item, dict) and item.get("type") in ("video", "video_url", "input_video")

    def _is_media(item) -> bool:
        return _is_image(item) or _is_video(item)

    # Bypass mlx-vlm's user-only media relocator when a `system` message
    # already carries explicit media markers (guarded upstream by
    # template_supports_system_media) OR when explicit video blocks are already
    # positioned in the messages. mlx_vlm_apply_chat_template only counts
    # markers on role=="user" and would move system media onto the last user
    # message. When explicit markers already account for every image and video,
    # hand the structured messages directly to the model's own Jinja template.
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
        # Step 1: let mlx-vlm insert image/video tokens into the messages structure
        mlx_vlm_kwargs = {"num_images": num_images, "return_messages": True}
        if num_videos > 0:
            mlx_vlm_kwargs["num_videos"] = num_videos
        formatted_messages = mlx_vlm_apply_chat_template(
            processor, config, messages, **mlx_vlm_kwargs
        )
        # mlx-vlm rebuilds every message as role + content only, so any other key
        # the template reads -- `reasoning_content` above all -- was dropped on
        # this path, silently: gemma-4's continued turn lost its thought and the
        # model was asked to extend a reply with no thought channel, which
        # degenerates. Carry the rest of each message across (one output message
        # per input, same order).
        formatted_messages = carry_message_extras(messages, formatted_messages)

    tokenizer = getattr(processor, "tokenizer", processor)

    def render(msgs):
        return _apply_chat_template(
            tokenizer, msgs, enable_thinking=enable_thinking,
            depth=depth, continuing=continue_final_message, model_id=model_id,
            tools=tools)

    # Step 2: the model's OWN template over mlx-vlm's structured content, so
    # the template draws its own image markup. Flattening first (below) was
    # the path for every model until 2026-09-24, and it hand-built that markup
    # as a bare image token: Qwen lost the <|vision_start|>/<|vision_end|> its
    # template wraps an image in -- and its mRoPE finds images by
    # vision_start, so image tokens got text positions -- and gemma-4 gained
    # a stray space after <|image|>. mlx-vlm's own rendering has neither.
    # A message with no image goes back to its plain string: mlx-vlm turns
    # every message into list form, and a list of one text item renders with
    # template artifacts (gemma-4 puts a space after each item, so a system
    # prompt became "Be brief. <turn|>") that the plain text never had.
    for msg in formatted_messages:
        content = msg.get("content")
        if isinstance(content, list) and not any(_is_media(i) for i in content):
            msg["content"] = "".join(
                (i.get("text") or i.get("content") or "") if isinstance(i, dict) else str(i)
                for i in content)

    if any(isinstance(m.get("content"), list) for m in formatted_messages):
        try:
            return render(formatted_messages)
        except Exception as e:  # noqa: BLE001 - the fallback below re-raises its own
            # Step 3: a template that cannot take list content (mistral3,
            # pixtral: "can only concatenate str") gets it flattened.
            logging.debug(f"structured chat content refused, flattening: {e}")

    image_token = getattr(processor, "image_token",
                          getattr(tokenizer, "image_token", "<image>"))
    video_token = getattr(processor, "video_token",
                          getattr(tokenizer, "video_token", "<video>"))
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

    # A template that still cannot take these messages RAISES. (It used to
    # return a "role: content" join here -- a prompt with no template in it.)
    return render(formatted_messages)


class UnifiedTextStrategy:
    """Every text request, on every MLX model (text-only and vision models
    alike): render the prompt (template path by ``is_vlm``, thinking,
    continuation shapes), tokenize with mlx-vlm's ``prepare_inputs``, and
    run it through ``vlm_engine`` (plan W10)."""

    def __init__(self, model_id=None, model_config=None, is_vlm=False,
                 template_info=None, context_length=None, owner=None):
        # The provider: its APC store and stop set are read at CALL time,
        # so clear_cache replacing the store is seen by the next request.
        self.owner = owner
        self.context_length = context_length  # the provider's, for the over-length guard
        self.model_id = model_id
        self.model_config = model_config or {}
        self.is_vlm = is_vlm
        # ModelTemplateInfo (or None): names the thinking opener a mid-thought
        # resume has to re-open -- see _thinking_resume_opener.
        self.template_info = template_info
        self._system_prefixes: dict = {}  # _system_prefixes' per-model cache

    def build_prompt(self, request: ChatRequest, effective_request: dict, model, processor):
        """The templated prompt for ``request``: a string, or (defensively)
        an already-tokenized list from a template stack that returns one.

        ONE builder for generation and for the prompt PREVIEW (v1.79.62), so
        what a user is shown is what the model is fed by construction.

        A continuation whose final assistant message carries thinking and NO
        content is a RESUME INSIDE THE THINKING BLOCK (a reply stopped
        mid-thought, then Save & Continue): the turn is rendered as a fresh
        generation prompt with thinking ON and the partial trace appended
        after the template's own opener, so the model's next token continues
        the reasoning. The closed-block reconstruction (`_reconstruct_thinking`)
        would instead present the fragment as FINISHED reasoning and start
        the answer -- which is what happened before, with the route then
        gluing the new trace onto the old one.
        """
        from ..tool_calling import prepare_tool_choice_policy

        tokenizer = getattr(processor, "tokenizer", processor)
        resume = _thinking_resume(request)
        source = request.messages[:-1] if resume is not None else request.messages
        messages_for_template = self._prepare_messages(source)
        messages_for_template, active_tools = prepare_tool_choice_policy(
            messages_for_template, request.tools, request.tool_choice
        )
        if request.warm_only:
            from .common.vlm_inputs import render_warm_prompt

            return render_warm_prompt(
                messages_for_template,
                lambda msgs: self._render_template(
                    msgs, tokenizer, processor, model, effective_request,
                    continuing=False,
                    resume_thinking=None,
                    tools=active_tools,
                ),
                open_final_user_turn=request.open_final_user_turn,
            )
        prompt = self._render_template(
            messages_for_template, tokenizer, processor, model, effective_request,
            continuing=request.is_continuation() and resume is None,
            resume_thinking=resume,
            tools=active_tools,
        )
        return prompt

    def render_prompt(self, request: ChatRequest, effective_request: dict, model, processor) -> str:
        """``build_prompt`` as the exact STRING the model sees (special
        tokens included). A tokenized result is decoded without skipping
        specials so the string still shows every marker."""
        prompt = self.build_prompt(request, effective_request, model, processor)
        if isinstance(prompt, str):
            return prompt
        tokenizer = getattr(processor, "tokenizer", processor)
        return tokenizer.decode(prompt, skip_special_tokens=False)

    def generate(self, request: ChatRequest, effective_request: dict, model, processor, abort_event: AbortEvent | None = None) -> Generator:
        """Render, tokenize the way mlx-vlm's own loop does (prepare_inputs),
        and run the request through vlm_engine (plan W10, A2)."""
        tokenizer = getattr(processor, "tokenizer", processor)
        from .common.vlm_inputs import (
            protect_messages_special_tokens,
            tokenize_protected_prompt,
        )

        safe_messages, protected_spans = protect_messages_special_tokens(
            request.messages, tokenizer
        )
        eff_req = (
            request.model_copy(update={"messages": safe_messages})
            if protected_spans
            else request
        )

        prompt = self.build_prompt(eff_req, effective_request, model, processor)
        if isinstance(prompt, str):
            if protected_spans:
                tok_ids = tokenize_protected_prompt(prompt, protected_spans, tokenizer)
                raw = {"input_ids": mx.array([tok_ids])}
            else:
                raw = vlm_prepare_inputs(processor, prompts=prompt)
        else:
            raw = {"input_ids": mx.array([list(prompt)])}
        input_ids = raw["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
            raw = {**raw, "input_ids": input_ids}
        sampler, processors = build_sampler(effective_request)
        shared = _system_prefixes(
            self._system_prefixes, eff_req,
            (_resolve_enable_thinking(effective_request), effective_request.get("reasoning_effort")),
            lambda msgs: self._render_template(msgs, tokenizer, processor, model, effective_request),
            processor,
            protected_spans=protected_spans)
        if not request.warm_only and not request.is_continuation():
            from ..tool_calling import prepare_tool_choice_policy
            from .common.turn_checkpoints import next_turn_checkpoint_positions

            prompt_list = input_ids.reshape(-1).tolist()
            prepared_msgs, active_tools = prepare_tool_choice_policy(
                self._prepare_messages(eff_req.messages),
                request.tools,
                request.tool_choice,
            )

            def _tokenize_probe(rendered):
                if not isinstance(rendered, str):
                    return list(rendered)
                if protected_spans:
                    return tokenize_protected_prompt(rendered, protected_spans, tokenizer)
                return vlm_prepare_inputs(processor, prompts=rendered)["input_ids"].reshape(-1).tolist()

            turn_positions = next_turn_checkpoint_positions(
                prepared_msgs,
                prompt_list,
                lambda msgs: self._render_template(
                    msgs, tokenizer, processor, model, effective_request,
                    continuing=False, resume_thinking=None, tools=active_tools,
                ),
                _tokenize_probe,
            )
            if turn_positions:
                shared = [*shared, *(prompt_list[:p] for p in turn_positions)]
        yield from vlm_engine.generate(
            model=model, processor=processor,
            apc_manager=getattr(self.owner, "_apc", None),
            input_ids=input_ids, raw_inputs=raw, shared_prefixes=shared,
            sampler=sampler,
            processors=processors,
            stop_tokens=getattr(self.owner, "_stop_tokens", ()),
            max_tokens=effective_request['max_tokens'],
            greedy=float(effective_request.get('temperature') or 0.0) == 0.0,
            abort_event=abort_event,
            # Both continuation shapes: a content prefill and a mid-thought
            # resume. The first token completes prefilled text either way.
            continuing=request.is_continuation(),
            context_length=self.context_length,
            prefill_step_size=effective_request.get('prefill_step_size'),
            model_id=self.model_id,
            detokenizer=(self.owner.streaming_detokenizer(request.is_continuation())
                         if self.owner is not None else None),
            thinking_budget=_thinking_budget_criteria(
                request, effective_request, self.template_info, tokenizer),
            end_thinking_criteria=_end_thinking_criteria(
                request, effective_request, self.template_info, tokenizer),
            draft=getattr(self.owner, "_draft", None),
            draft_block_size=effective_request.get('draft_block_size'),
            draft_max_context=effective_request.get('draft_max_context'),
            loop_contrast=effective_request.get('loop_contrast'),
            layer_contrast=effective_request.get('layer_contrast'),
            template_info=self.template_info,
            thinking_enabled=_resolve_enable_thinking(effective_request),
            resumes_thinking=request.resumes_thinking(),
            post_tool_response=bool(request.messages and request.messages[-1].role == "tool"),
            cache_prompt=request.cache_prompt,
        )

    def _prepare_messages(self, messages) -> list[dict]:
        """Prepare messages for template application. Shared for both paths."""
        from ..tool_calling import normalize_tool_calls_for_jinja

        messages_for_template = []
        for msg in messages:
            msg_dict = msg.model_dump(exclude_none=True)
            if isinstance(msg_dict.get('content'), list):
                text_parts = [part['text'] for part in msg_dict['content'] if part.get('type') == 'text']
                msg_dict['content'] = ' '.join(text_parts)
            if msg_dict.get('tool_calls'):
                msg_dict['tool_calls'] = normalize_tool_calls_for_jinja(msg_dict['tool_calls'])
            # Prior thinking, the way THIS template takes it: reasoning_content
            # where the template reads it (gemma-4, Qwen3+), reconstructed
            # <think> tags for a marker template that does not, nothing for a
            # family that has neither (v1.79.63 -- before, every family got
            # <think> text baked into content, gemma-4 included).
            msg_dict = thinking_for_template(msg_dict, self.template_info)
            messages_for_template.append(msg_dict)
        return messages_for_template

    def _render_template(self, messages, tokenizer, processor, model, effective_request,
                         continuing: bool = False, resume_thinking: str | None = None,
                         tools=None):
        """Dispatch template application based on is_vlm.

        Text-only: tokenizer.apply_chat_template with enable_thinking support.
        VLM text: vlm_apply_chat_template (uses processor + model config).

        ``continuing``: leave the final message's turn OPEN so generation
        finishes it (continue_final_message). Before this kwarg the trailing-
        assistant convention only suppressed the generation prompt, which
        still rendered the turn CLOSED -- the model saw a finished turn and
        nothing to continue.

        ``resume_thinking``: the partial trace to resume (see build_prompt).
        ``messages`` then EXCLUDES the message being resumed; the turn is
        rendered as a generation prompt with thinking forced ON and the
        trace appended after the opener. Mutually exclusive with
        ``continuing``.
        """
        enable_thinking = _resolve_enable_thinking(effective_request)
        if resume_thinking is not None:
            enable_thinking = True
        depth = _depth_kwargs(effective_request, self.template_info)

        def render(msgs, cont):
            if self.is_vlm:
                return vlm_apply_chat_template(
                    processor, model.config, msgs, num_images=0,
                    enable_thinking=enable_thinking,
                    depth=depth,
                    continue_final_message=cont, model_id=self.model_id,
                    tools=tools,
                )
            return _apply_chat_template(
                tokenizer, msgs, enable_thinking=enable_thinking,
                depth=depth, continuing=cont,
                model_id=self.model_id, tools=tools)

        prompt = render(messages, continuing)
        if continuing:
            prompt = continue_from_generation_prompt(
                prompt, messages, lambda msgs: render(msgs, False))

        if resume_thinking is not None:
            if not isinstance(prompt, str):
                raise InvalidGenerationRequest(
                    "Cannot resume inside the thinking block: this model's "
                    "template stack returns tokens, not text.")
            prompt = _append_thinking_resume(prompt, resume_thinking, self.template_info)
        return prompt

def _system_prefixes(
    cache: dict,
    request: ChatRequest,
    key: tuple,
    render,
    processor,
    *,
    system_images: list | None = None,
    system_image_keys: tuple[str, ...] = (),
    image_token_index: int | None = None,
    protected_spans: dict[str, str] | None = None,
) -> list[list[int]]:
    """``[tokens]`` a new conversation opening with this request's system
    message would share (``vlm_inputs.system_prefix_tokens``), or ``[]``.
    ``cache`` maps (system signature, ``key``) to the answer: the template and
    tokenizer are fixed per loaded model, so each system prompt (including any
    native system images) is derived once per thinking setting, not per request."""
    messages = request.messages
    if not messages or messages[0].role != "system":
        return []
    content = messages[0].content
    if system_images:
        from .common.vlm_inputs import content_for_template
        sys_content = content_for_template(content)
        sig = (
            tuple((b.get("type"), b.get("text")) for b in sys_content)
            if isinstance(sys_content, list)
            else sys_content
        )
        ck = (sig, system_image_keys, key)
    else:
        sys_content = content if isinstance(content, str) else " ".join(
            getattr(p, "text", "") for p in content if getattr(p, "type", None) == "text")
        ck = (sys_content, key)
    if ck not in cache:
        from .common.vlm_inputs import system_prefix_tokens

        def tokenize(prompt):
            if not isinstance(prompt, str):
                return list(prompt)
            tokenizer = getattr(processor, "tokenizer", processor)
            if system_images:
                inp = vlm_prepare_inputs(
                    processor,
                    images=system_images,
                    prompts=prompt,
                    image_token_index=image_token_index,
                )
                if protected_spans:
                    from .common.vlm_inputs import splice_protected_vlm_inputs
                    inp = splice_protected_vlm_inputs(inp, protected_spans, tokenizer)
                ids = inp["input_ids"]
            elif protected_spans:
                from .common.vlm_inputs import tokenize_protected_prompt
                return tokenize_protected_prompt(prompt, protected_spans, tokenizer)
            else:
                ids = vlm_prepare_inputs(processor, prompts=prompt)["input_ids"]
            return ids.reshape(-1).tolist()

        try:
            cache[ck] = system_prefix_tokens(sys_content, render, tokenize)
        except Exception as e:  # noqa: BLE001 - a template that refuses the probe shape
            # A reuse hint, not the request: the prompt renders on its own
            # path. Logged once per system prompt (the None is cached), and the
            # cost is visible per request as a miss in the CacheReport.
            logging.info(f"System-prompt checkpoint not derived: {e}")
            cache[ck] = None
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return [cache[ck]] if cache[ck] else []


def _leading_user_image_prefixes(
    cache: dict,
    request: ChatRequest,
    key: tuple,
    render,
    processor,
    *,
    images: list | None,
    image_keys: tuple[str, ...],
    image_token_index: int | None = None,
    protected_spans: dict[str, str] | None = None,
) -> list[list[int]]:
    """Extra APC checkpoint right after leading image blocks on the first user
    turn (e.g. hoisted ``system_media`` on vision models without native
    ``system_media``). Lets a second conversation sharing the same preset +
    reference image(s) skip both vision encoding and visual token prefill."""
    messages = request.messages
    if not messages or not images:
        return []
    sys_text: str | None = None
    first_user_idx = 0
    if messages[0].role == "system":
        if isinstance(messages[0].content, list) and any(
            getattr(p, "type", None) == "image_url" for p in messages[0].content
        ):
            return []  # native system_media already checkpointed by _system_prefixes
        sys_text = (
            messages[0].content
            if isinstance(messages[0].content, str)
            else " ".join(
                getattr(p, "text", "")
                for p in messages[0].content
                if getattr(p, "type", None) == "text"
            )
        )
        first_user_idx = 1
    if len(messages) <= first_user_idx or messages[first_user_idx].role != "user":
        return []
    first_content = messages[first_user_idx].content
    if not isinstance(first_content, list):
        return []
    n_lead = 0
    for p in first_content:
        if getattr(p, "type", None) == "image_url":
            n_lead += 1
        else:
            break
    if n_lead <= 0 or len(images) < n_lead:
        return []
    lead_images = images[:n_lead]
    lead_keys = (
        image_keys[:n_lead]
        if len(image_keys) >= n_lead
        else tuple((getattr(im, "size", None), getattr(im, "mode", None)) for im in lead_images)
    )
    ck = ("first_user_images", sys_text, n_lead, lead_keys, key)
    if ck not in cache:
        from .common.vlm_inputs import leading_user_image_prefix_tokens

        def tokenize(prompt):
            if not isinstance(prompt, str):
                return list(prompt)
            inp = vlm_prepare_inputs(
                processor,
                images=lead_images,
                prompts=prompt,
                image_token_index=image_token_index,
            )
            if protected_spans:
                from .common.vlm_inputs import splice_protected_vlm_inputs
                tokenizer = getattr(processor, "tokenizer", processor)
                inp = splice_protected_vlm_inputs(inp, protected_spans, tokenizer)
            ids = inp["input_ids"]
            return ids.reshape(-1).tolist()

        try:
            cache[ck] = leading_user_image_prefix_tokens(
                sys_text,
                n_lead,
                lambda msgs: render(msgs, n_lead),
                tokenize,
            )
        except Exception as e:  # noqa: BLE001 - reuse hint only, never breaks generation
            logging.info(f"Leading user-image checkpoint not derived: {e}")
            cache[ck] = None
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return [cache[ck]] if cache[ck] else []


def _has_audio_parts(messages) -> bool:
    """True if any message carries an input_audio content part.

    MLX loads gemma-4 audio models with skip_audio=True (the audio tower is
    stripped), so audio requests must fail LOUDLY here -- vlm_inputs would
    otherwise silently drop the part and answer text-only. Audio is served
    by provider="gguf" (llama-server).
    """
    for message in messages:
        content = message.content
        if isinstance(content, list):
            for part in content:
                if getattr(part, 'type', None) == 'input_audio':
                    return True
    return False


def _has_video_parts(messages) -> bool:
    """True if any message carries an input_video content part."""
    for message in messages:
        content = message.content
        if isinstance(content, list):
            for part in content:
                if getattr(part, 'type', None) == 'input_video':
                    return True
    return False


def _non_user_video_roles(messages) -> list[str]:
    """Roles other than ``user`` carrying an input_video content part."""
    roles = []
    for message in messages:
        role = getattr(message, 'role', None)
        if role == 'user':
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, 'type', None) == 'input_video':
                roles.append(str(role))
                break
    return roles


def _non_user_image_roles(messages, *, allow_system: bool = False) -> list[str]:
    """Roles not permitted to carry an image part, in order.

    mlx-vlm's ``prompt_utils`` only allocates media on ``user`` turns, so
    ``assistant`` and ``tool`` images would be silently relocated to the last
    user message. ``system`` images are permitted strictly when
    ``allow_system=True`` (runtime-probed ``supports_system_media``), in which
    case ``vlm_apply_chat_template`` bypasses mlx-vlm's relocator and hands
    structured blocks directly to the model's own Jinja template.
    """
    allowed = {"user", "system"} if allow_system else {"user"}
    roles = []
    for message in messages:
        role = getattr(message, 'role', None)
        if role in allowed:
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, 'type', None) == 'image_url':
                roles.append(str(role))
                break
    return roles



class VLMVisionStrategy:
    """Strategy for VLM requests with images.

    Renders the conversation with its images (``prepare_vlm_inputs``),
    builds the pixel tensors and the expanded prompt with mlx-vlm's
    ``prepare_inputs``, and hands the request to ``vlm_engine`` -- the same
    engine every MLX request runs on, prefix cache included (plan W10).

    Vision feature caching, keyed by the content of the request's images
    (``image_content_key``), so a turn with an unchanged image list skips the
    vision tower: the model is handed the cache as mlx-vlm's
    ``vision_cache``/``_image_key`` kwargs, the way mlx-vlm's server does,
    and looks up and stores its own tower output. They reach the embedding
    step only (``embed_extras``).
    """

    def __init__(self, model_config=None, template_info=None, model_id=None,
                 context_length=None, owner=None):
        self.owner = owner  # the provider (APC store, stop set), read per call
        self.model_config = model_config or {}
        self.template_info = template_info  # how history thinking is rendered
        self.model_id = model_id
        self.context_length = context_length  # the provider's, for the over-length guard
        self._batch_vision_processor = None
        self._vision_cache = VisionFeatureCache(max_entries=20)
        self._system_prefixes: dict = {}  # _system_prefixes' per-model cache

    def generate(self, request: ChatRequest, effective_request: dict, model, processor, abort_event: AbortEvent | None = None) -> Generator:
        sampler, processors = build_sampler(effective_request)

        # Per-request peak-memory scoping, and it has to start HERE: image
        # encoding is part of this request, so the engine is told not to
        # reset again (reset_peak=False).
        mx.reset_peak_memory()

        # Initialize batch vision processor for parallel image loading
        if self._batch_vision_processor is None:
            self._batch_vision_processor = BatchVisionProcessor(max_workers=4)

        # Prepare VLM inputs: extract images, format prompt with chat template
        # reasoning_effort rides the VISION path too. Without it the setting
        # worked on a text turn and silently reverted to the template default
        # the moment an image was attached -- same model, same conversation.
        #
        # Continuation takes the SAME two shapes as the text path
        # (UnifiedTextStrategy.build_prompt): a content prefill leaves the
        # final turn open through the template, and a mid-thought resume
        # renders everything BEFORE the message being resumed as a fresh
        # generation prompt with thinking on, then appends the partial trace
        # after the family's opener. Dropping that final message costs no
        # image: it is an assistant turn, and _non_user_image_roles has
        # already refused media anywhere but a user turn.
        resume = _thinking_resume(request)
        depth = _depth_kwargs(effective_request, self.template_info)
        tokenizer = getattr(processor, "tokenizer", processor)
        from .common.vlm_inputs import (
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )
        raw_source_messages = request.messages[:-1] if resume is not None else request.messages
        source_messages, protected_spans = protect_messages_special_tokens(
            raw_source_messages, tokenizer
        )
        images, formatted_prompt, _, _ = self._prepare_vlm_inputs_parallel(
            source_messages,
            processor, model.config,
            enable_thinking=True if resume is not None else _resolve_enable_thinking(effective_request),
            depth=depth,
            continue_final_message=request.is_continuation() and resume is None,
            tools=request.tools,
            tool_choice=request.tool_choice,
            warm_only=request.warm_only,
            open_final_user_turn=request.open_final_user_turn,
        )
        if resume is not None:
            formatted_prompt = _append_thinking_resume(formatted_prompt, resume, self.template_info)

        from .common.vlm_inputs import extract_video_parts
        from .common.video_input import prepare_video_inputs

        video_parts = extract_video_parts(source_messages)
        num_images = len(images) if images else 0
        num_videos = len(video_parts)
        model_type = getattr(model.config, 'model_type', 'unknown')
        if num_videos:
            logging.info(
                f"[VLM VISION] Processing {num_images} image(s), {num_videos} video(s) | Model: {model_type}"
            )
        else:
            logging.info(f"[VLM VISION] Processing {num_images} image(s) | Model: {model_type}")

        # Tokenize and prepare pixel values via mlx_vlm.utils.prepare_inputs.
        # This handles image_grid_thw and video_grid_thw for Qwen models automatically.
        image_token_index = getattr(model.config, 'image_token_index', None)
        per_video_keys: list[str] = []
        with prepare_video_inputs(video_parts, self._batch_vision_processor) as prepared_videos:
            prep_kwargs: dict = {
                "images": images if images else None,
                "prompts": formatted_prompt,
                "image_token_index": image_token_index,
            }
            if prepared_videos:
                prep_kwargs["videos"] = [pv.value for pv in prepared_videos]
                fps_list = [pv.fps for pv in prepared_videos]
                if any(f is not None for f in fps_list):
                    prep_kwargs["fps"] = fps_list
                per_video_keys = [pv.content_key for pv in prepared_videos]
            if not images and not prepared_videos and protected_spans:
                tok_ids = tokenize_protected_prompt(formatted_prompt, protected_spans, tokenizer)
                inputs = {"input_ids": mx.array([tok_ids])}
            else:
                inputs = vlm_prepare_inputs(processor, **prep_kwargs)
                if protected_spans:
                    inputs = splice_protected_vlm_inputs(inputs, protected_spans, tokenizer)

        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        pixel_values_videos = inputs.get("pixel_values_videos")
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        # Vision feature caching, the way mlx-vlm's own server does it: the
        # model is handed the cache and the request's image/video keys, and looks
        # up and stores its own tower output (qwen3_5, gemma4, deepseek_v4
        # and others read these; a model that reads neither ignores them).
        # They reach the EMBEDDING step only (embed_extras), never the
        # generator's prompt kwargs. heylook used to run `encode_image`
        # itself for models that have one, with pixels alone: that skipped
        # qwen3_5 (no encode_image) and fed deepseek_v4, gemma4_unified and
        # minimax_m3_vl the wrong arguments; every such model that reads the
        # cache does so itself (census 2026-09-25, sharp_edges).
        embed_extras = {}
        has_pv_img = pixel_values is not None and bool(images)
        has_pv_vid = pixel_values_videos is not None and bool(per_video_keys)
        if has_pv_img or has_pv_vid:
            per_keys = per_image_content_keys(images) if has_pv_img else []
            all_keys = list(per_keys) + list(per_video_keys if has_pv_vid else ())
            embed_extras = {
                "vision_cache": None if request.cache_prompt is False else self._vision_cache,
                "_image_key": "|".join(all_keys),
            }
            if has_pv_img:
                embed_extras["_per_image_keys"] = per_keys
            if has_pv_vid:
                embed_extras["_per_video_keys"] = list(per_video_keys)

        prompt_token_count = int(input_ids.shape[1])
        if self.context_length and prompt_token_count > self.context_length:
            raise InvalidGenerationRequest(
                f"Prompt is {prompt_token_count} tokens; {self.model_id or 'this model'} "
                f"has a context of {self.context_length} tokens. Shorten the "
                f"conversation, remove an image, or send a smaller one.")

        # The whole request runs on mlx-vlm's engine (plan W10, A2): the
        # prompt, images included, is prefilled there in chunks and restored
        # from APC across turns.
        raw = {**inputs, "input_ids": input_ids}
        enable_thinking = _resolve_enable_thinking(effective_request)
        reasoning_effort = effective_request.get("reasoning_effort")
        n_sys_images = 0
        if (
            request.messages
            and request.messages[0].role == "system"
            and isinstance(request.messages[0].content, list)
        ):
            n_sys_images = sum(
                1 for p in request.messages[0].content if getattr(p, "type", None) == "image_url"
            )
        sys_images = images[:n_sys_images] if n_sys_images and images else None
        sys_img_keys = (
            tuple(embed_extras.get("_per_image_keys", ())[:n_sys_images])
            if n_sys_images
            else ()
        )
        eff_prefix_req = (
            request.model_copy(update={"messages": source_messages})
            if protected_spans
            else request
        )
        shared = _system_prefixes(
            self._system_prefixes, eff_prefix_req, (enable_thinking, reasoning_effort),
            lambda msgs: vlm_apply_chat_template(
                processor, model.config, msgs, num_images=n_sys_images,
                enable_thinking=enable_thinking, depth=depth,
                model_id=self.model_id),
            processor,
            system_images=sys_images,
            system_image_keys=sys_img_keys,
            image_token_index=image_token_index,
            protected_spans=protected_spans,
        )
        if not n_sys_images and images:
            shared = shared + _leading_user_image_prefixes(
                self._system_prefixes,
                eff_prefix_req,
                (enable_thinking, reasoning_effort),
                lambda msgs, n_img: vlm_apply_chat_template(
                    processor, model.config, msgs, num_images=n_img,
                    enable_thinking=enable_thinking, depth=depth,
                    model_id=self.model_id),
                processor,
                images=images,
                image_keys=tuple(embed_extras.get("_per_image_keys", ())),
                image_token_index=image_token_index,
                protected_spans=protected_spans,
            )
        if (
            not request.warm_only
            and not request.is_continuation()
            and isinstance(formatted_prompt, str)
            and formatted_prompt
        ):
            from .common.turn_checkpoints import next_turn_checkpoint_positions_from_suffix
            from .common.vlm_inputs import build_vlm_template_messages

            prompt_list = input_ids.reshape(-1).tolist()
            prepared_msgs, active_tools = build_vlm_template_messages(
                source_messages,
                template_info=self.template_info,
                tools=request.tools,
                tool_choice=request.tool_choice,
            )
            media_ids = vlm_engine.multimodal_token_ids(model, processor)
            media_spans = (
                vlm_engine.find_media_spans(prompt_list, media_ids)
                if media_ids
                else ()
            )
            last_media_end = max((e for _, e in media_spans), default=0)
            turn_extra = {"tools": active_tools} if active_tools else {}
            if num_videos > 0:
                turn_extra["num_videos"] = num_videos

            def _tokenize_suffix(text_slice: str) -> list[int]:
                if protected_spans:
                    return tokenize_protected_prompt(text_slice, protected_spans, tokenizer)
                return [int(t) for t in tokenizer.encode(text_slice, add_special_tokens=False)]

            turn_positions = next_turn_checkpoint_positions_from_suffix(
                prepared_msgs,
                formatted_prompt,
                prompt_list,
                lambda msgs: vlm_apply_chat_template(
                    processor,
                    model.config,
                    msgs,
                    num_images=num_images,
                    enable_thinking=enable_thinking,
                    depth=depth,
                    continue_final_message=False,
                    model_id=self.model_id,
                    **turn_extra,
                ),
                _tokenize_suffix,
                min_pos=last_media_end,
            )
            if turn_positions:
                shared = [*shared, *(prompt_list[:p] for p in turn_positions)]
        yield from vlm_engine.generate(
            model=model, processor=processor,
            apc_manager=getattr(self.owner, "_apc", None),
            input_ids=input_ids, raw_inputs=raw, embed_extras=embed_extras,
            shared_prefixes=shared,
            sampler=sampler,
            processors=processors,
            stop_tokens=getattr(self.owner, "_stop_tokens", ()),
            max_tokens=effective_request['max_tokens'],
            greedy=float(effective_request.get('temperature') or 0.0) == 0.0,
            abort_event=abort_event,
            continuing=request.is_continuation(),
            prefill_step_size=effective_request.get('prefill_step_size'),
            model_id=self.model_id,
            # Reset at the top of this method: image encoding is part of
            # this request's peak.
            reset_peak=False,
            detokenizer=(self.owner.streaming_detokenizer(request.is_continuation())
                         if self.owner is not None else None),
            thinking_budget=_thinking_budget_criteria(
                request, effective_request, self.template_info,
                getattr(processor, "tokenizer", processor)),
            end_thinking_criteria=_end_thinking_criteria(
                request, effective_request, self.template_info,
                getattr(processor, "tokenizer", processor)),
            draft=getattr(self.owner, "_draft", None),
            draft_block_size=effective_request.get('draft_block_size'),
            draft_max_context=effective_request.get('draft_max_context'),
            loop_contrast=effective_request.get('loop_contrast'),
            layer_contrast=effective_request.get('layer_contrast'),
            template_info=self.template_info,
            thinking_enabled=_resolve_enable_thinking(effective_request),
            resumes_thinking=request.resumes_thinking(),
            post_tool_response=bool(request.messages and request.messages[-1].role == "tool"),
            cache_prompt=request.cache_prompt,
        )

    def _prepare_vlm_inputs_parallel(self, messages: List, processor, config,
                                     enable_thinking=None, depth=None,
                                     continue_final_message: bool = False,
                                     tools=None, tool_choice=None,
                                     warm_only: bool = False,
                                     open_final_user_turn: bool = False) -> Tuple[List[Image.Image], str, bool, List[str]]:
        """Prepare VLM inputs with parallel image loading. Delegates to standalone function."""
        from .common.vlm_inputs import prepare_vlm_inputs_parallel
        return prepare_vlm_inputs_parallel(
            messages, processor, config, self._batch_vision_processor,
            vlm_apply_chat_template, enable_thinking=enable_thinking,
            depth=depth, template_info=self.template_info,
            continue_final_message=continue_final_message,
            tools=tools, tool_choice=tool_choice,
            warm_only=warm_only,
            open_final_user_turn=open_final_user_turn,
        )


# The request fields DiffusionStrategy.generate reads: the raw temperature and
# max_tokens, and the thinking switch and depth it renders into the prompt.
# Every other sampler field is ignored by the denoising loop, and
# describe_observed publishes this list so a client hides those controls.
# Edit it with generate() below.
DIFFUSION_REQUEST_FIELDS = ("temperature", "max_tokens", "enable_thinking", "reasoning_effort")


class DiffusionStrategy:
    """Strategy for masked-diffusion LMs (diffusion_gemma and friends).

    Diffusion models are NOT autoregressive. They denoise a fixed-length
    canvas (``config.canvas_length``) over N steps instead of extending a
    sequence one token at a time. The autoregressive engine every other MLX
    request takes (``vlm_engine``) forwards the prompt, samples the last
    position, and repeats. Handed a diffusion checkpoint that samples one meaningless
    token which lands on an EOS almost immediately, so the request completes
    with zero emitted tokens and the client renders an empty reply. That is
    the bug this strategy exists to fix.

    Three things differ from the AR strategies:

    1. The engine is mlx-vlm's ``stream_diffusion_generate``, called DIRECTLY
       rather than via ``stream_diffusion_generate_from_kwargs``. The
       from_kwargs wrapper routes through ``_stream_model_diffusion_generate``,
       which collects the ENTIRE generation into a list (``on_result=emit``)
       before yielding any of it -- correct for a CLI, but on a streaming
       server it turns every request into full-duration dead air followed by
       a burst. The underlying generator streams token-by-token.
    2. The prompt cache is bypassed entirely -- this strategy never
       touches the global cache manager. The denoising loop owns its own KV
       cache (``diffusion_prefill_cache`` / ``model.make_cache``), and
       heylook's prompt cache assumes AR trim-to-a-prefix semantics that a
       canvas rewrite violates.
    3. Generation parameters come from the checkpoint's own
       ``config.generation_config`` -- canvas length, denoising steps, the
       entropy-bound sampler, confidence/stability thresholds and the linear
       temperature schedule are all resolved inside the engine. heylook's AR
       sampler cascade (GLOBAL_SAMPLER_FLOOR, samplers, presets) deliberately
       does NOT apply: top_p/top_k/repetition_penalty have no meaning for a
       canvas update. Only the two knobs a caller set EXPLICITLY on the
       request -- temperature and max_tokens -- override the checkpoint.

    Text is yielded RAW (``skip_special_token_ids=[]``) for the same reason
    VLMVisionStrategy yields its first token raw: gemma-4 opens reasoning with
    the structural marker ``<|channel>thought``, and the reasoning parser must
    see it. Parsers strip non-structural specials from routed text themselves.
    """

    def __init__(self, model_config=None, template_info=None):
        self.model_config = model_config or {}
        self.template_info = template_info
        self._batch_vision_processor = None

    def generate(self, request: ChatRequest, effective_request: dict, model, processor, abort_event: AbortEvent | None = None) -> Generator:
        stream_diffusion_generate = mlx_vlm_adapter.stream_diffusion_generate
        vlm_generation_stream = mlx_vlm_adapter.diffusion_generation_stream()
        vlm_wired_limit = mlx_vlm_adapter.diffusion_wired_limit

        tokenizer = getattr(processor, "tokenizer", processor)

        if self._batch_vision_processor is None:
            self._batch_vision_processor = BatchVisionProcessor(max_workers=4)

        # Same prompt construction as the VLM paths -- diffusion_gemma is a
        # VLM, so images ride the ordinary mlx-vlm input pipeline and the
        # denoising loop takes pixel_values/mm_token_type_ids directly.
        from .common.vlm_inputs import (
            prepare_vlm_inputs_parallel,
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )
        safe_messages, protected_spans = protect_messages_special_tokens(
            request.messages, tokenizer
        )
        images, formatted_prompt, has_images, _ = prepare_vlm_inputs_parallel(
            safe_messages, processor, model.config, self._batch_vision_processor,
            vlm_apply_chat_template,
            enable_thinking=_resolve_enable_thinking(effective_request),
            depth=_depth_kwargs(effective_request, self.template_info),
            template_info=self.template_info,
        )

        if not images and protected_spans:
            tok_ids = tokenize_protected_prompt(formatted_prompt, protected_spans, tokenizer)
            inputs = {"input_ids": mx.array([tok_ids])}
        else:
            inputs = vlm_prepare_inputs(
                processor,
                images=images if images else None,
                prompts=formatted_prompt,
                image_token_index=getattr(model.config, 'image_token_index', None),
            )
            if protected_spans:
                inputs = splice_protected_vlm_inputs(inputs, protected_spans, tokenizer)
        input_ids = inputs["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        # Checkpoint defaults unless the CALLER set the knob. effective_request
        # carries the AR sampler floor (its temperature and max_tokens),
        # which would silently override the checkpoint's own schedule and
        # 256-token canvas -- so read the raw request instead. max_tokens=0
        # makes the engine fall back to generation_config.max_new_tokens.
        temperature = request.temperature if request.temperature is not None else 0.0
        max_tokens = request.max_tokens if request.max_tokens is not None else 0

        logging.info(
            "[MLX DIFFUSION] canvas=%s images=%d temp=%s max_tokens=%s | Model: %s",
            getattr(model.config, 'canvas_length', '?'),
            len(images) if images else 0,
            temperature,
            max_tokens or "checkpoint",
            getattr(model.config, 'model_type', 'unknown'),
        )

        # Per-request peak-memory scoping (same contract as vlm_engine);
        # the engine reports mx.get_peak_memory() on every chunk.
        mx.reset_peak_memory()

        stream = stream_diffusion_generate(
            model,
            processor,
            tokenizer,
            input_ids,
            inputs.get("pixel_values"),
            inputs.get("attention_mask"),
            max_tokens=max_tokens,
            # Raw text: the reasoning parser needs the structural markers.
            skip_special_token_ids=[],
            temperature=temperature,
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
        )

        # stream_diffusion_generate manages mx.stream() itself but NOT the
        # wired limit -- from_kwargs owned that. Use mlx-vlm's stream here, not
        # heylook's: wired_limit synchronizes the stream it is handed on exit,
        # and the denoising loop ran on mlx-vlm's.
        try:
            with vlm_wired_limit(model, [vlm_generation_stream]):
                for chunk in stream:
                    if abort_event and abort_event.is_set():
                        logging.info("Generation aborted during diffusion denoising")
                        return
                    # Draft chunks are the in-progress canvas for terminal
                    # redraw (text="", canvas in draft_text). Never content.
                    # Not requested (diffusion_show_unmasking defaults off), so
                    # this is belt-and-braces.
                    if chunk.is_draft:
                        continue
                    yield GenerationChunk.from_engine(chunk)
        finally:
            stream.close()




class MLXProvider(BaseProvider):
    """
    MLX Provider: every model loads with mlx-vlm and generates through
    ``vlm_engine``. Strategies, built once at load, pick the request's shape:
    text (template path by ``is_vlm``), vision (images through mlx-vlm's
    ``prepare_inputs``), or a masked-diffusion model's denoising loop.
    """

    provider_name = "mlx"

    def __init__(self, model_id: str, config: Dict, verbose: bool):
        super().__init__(model_id, config, verbose)
        self.model = None
        self.processor = None
        # mlx-vlm's prefix cache for this model (vlm_engine), its mode, the
        # stop set resolved ONCE at load, and the last request's context.
        self._apc = None
        # The speculative drafter as (model, kind), loaded from
        # draft_model_path; None when there is none or it was skipped
        # (drafter_skipped says why).
        self._draft = None
        self.drafter_skipped = None
        self._prefix_snapshot_report = None
        self._stop_tokens = frozenset()
        self._context_used = None  # the last request's context; None until one ran
        # Served with vision? Declared modalities + whether mlx-vlm registers
        # the model_type; the capability report reads the same resolver. A
        # vision model mlx-vlm can't run as a VLM is served as text rather
        # than crashing at load. See common/loader_routing.py.
        self.is_vlm = resolve_serves_vision(
            self.config, lambda: read_model_type(self.config.get("model_path", "")))
        # Masked-diffusion checkpoint (canvas denoising, not AR). Decided at
        # load time from the loaded model -- see _detect_diffusion.
        self.is_diffusion = False

        # Pre-compile generation strategies (avoids runtime branching)
        self._strategies = {}

        # Vendor sampling layer (generation_config.json), lazy-read + cached
        # in _apply_model_defaults. None = not read yet; {} = none found.
        self._vendor_sampling = None

        # Serialize generation FIFO across concurrent requests. Process-global
        # (shared across all providers -- one GPU); queues in arrival order (no
        # preemption); check_capacity() rejects with ModelBusyError (-> 503)
        # once max_queue_depth are waiting. The abort signal is NOT stored here:
        # it is per-request (created/passed by create_chat_completion) so one
        # client's disconnect can't abort another client's generation.
        self._gen_gate = _get_generation_gate(
            int(self.config.get("max_queue_depth", 8))
        )
        self._keep_alive_registered = False

        # (_active_generations / _active_lock now live on BaseProvider, so the
        # router can ask EVERY provider the same question before a teardown --
        # they were MLX-only, which made a guard built on them cover half the
        # app. Re-initialising them here would be harmless but misleading.)

    def streaming_detokenizer(self, continuing: bool):
        """A reset streaming detokenizer for one request: mlx-lm's, vendored
        (primed at load by detokenizer_source), which streams per token where
        mlx-vlm's holds space-free text until the end, with the continuation
        seam seeded (continuation_detokenizer)."""
        tok = self.get_tokenizer()
        if tok is None:
            return None
        source = detokenizer_source(tok)
        with continuation_detokenizer(source, continuing):
            return source.detokenizer

    def describe_observed(self):
        """The engine contract's observed half: the template body installed
        at load, the prefix cache as built at load (vlm_engine), and whether
        the model decodes by diffusion (_detect_diffusion)."""
        from .contract import Fact, Observed

        decoding = {
            "mode": Fact(value="diffusion" if self.is_diffusion else "autoregressive",
                         provenance="observed",
                         source="mlx-vlm's diffusion check on the loaded model"),
            "request_fields": Fact(
                value=list(DIFFUSION_REQUEST_FIELDS) if self.is_diffusion else None,
                provenance="observed",
                source=("the denoising loop reads only these; every other sampler "
                        "field is ignored" if self.is_diffusion
                        else "every sampler field reaches the sampler")),
        }
        assignment = getattr(getattr(self, "model", None), "_pipeline_assignment", None)
        if assignment is not None and getattr(assignment, "world_size", 1) > 1:
            decoding["pipeline"] = Fact(
                value=(
                    f"rank {assignment.rank}/{assignment.world_size} "
                    f"(layers {assignment.start_layer}..{assignment.end_layer - 1} "
                    f"of {assignment.total_layers})"
                ),
                provenance="observed",
                source="asymmetric MLX pipeline sharding across distributed ranks",
            )
        elif getattr(self, "_pipeline_fallback_reason", None):
            decoding["pipeline"] = Fact(
                value="single-node (fallback)",
                provenance="observed",
                source=self._pipeline_fallback_reason,
            )

        from .common import b1_runner
        from .mlx_describe import _engine_build
        from heylook_llm.models._primitives.capabilities import (
            mlx_d512_sdpa_min_kl,
            mlx_has_native_gdn,
            mlx_sdpa_supports_window_size,
        )
        from heylook_llm.models._primitives.gated_delta import gdn_fused_conv_enabled
        from heylook_llm.models._primitives.gdp import (
            GatedDeltaProduct,
            gdp_inverse_kernel_enabled,
        )
        from heylook_llm.models._primitives.mxfp4 import (
            FP32OutputProjection,
            bf16_fp32_logits_kernel_enabled,
            expert_partition_reduce_kernel_enabled,
            mxfp4_sorted_kernel_enabled,
        )

        _is_native = bool(getattr(self.model, "_heylook_native_model", False))
        _native_mt = getattr(self.model, "_heylook_native_model_type", None)
        _sdpa_win = bool(mlx_sdpa_supports_window_size())
        _d512_kl = mlx_d512_sdpa_min_kl()
        decoding["model_backend"] = Fact(
            value="native" if _is_native else "mlx-vlm",
            provenance="observed",
            source=(
                f"heylook native pure-MLX model family ({_native_mt})"
                if _is_native and _native_mt
                else ("heylook native pure-MLX model family" if _is_native else "mlx-vlm model loader")
            ),
        )
        decoding["mlx_build"] = Fact(
            value=_engine_build(),
            provenance="observed",
            source="active mlx and mlx-vlm distributions in this server process",
        )
        decoding["sdpa_window_size"] = Fact(
            value=_sdpa_win,
            provenance="observed",
            source="mx.fast.scaled_dot_product_attention native Metal window_size support",
        )
        decoding["sdpa_d512"] = Fact(
            value=(f"min_kl={_d512_kl}" if _d512_kl is not None else "default"),
            provenance="observed",
            source="MLX head_dim=512 SDPA kernel threshold (MLX_SDPA_D512_MIN_KL)",
        )

        # Summarize active fused Metal kernels and load-time projection fusions on the loaded model.
        active_kernels: list[str] = []
        lm = getattr(self.model, "language_model", self.model)
        layers = getattr(getattr(lm, "model", lm), "layers", None) or ()
        if layers:
            if any(getattr(getattr(l, "experts", None), "_heylook_moe_fused_bound", False) for l in layers):
                active_kernels.append("gemma4_moe_fused")
            if any(getattr(getattr(l, "mlp", None), "_heylook_moe_fused_bound", False) for l in layers):
                active_kernels.append("qwen4_moe_fused")
            if any(getattr(getattr(l, "linear_attn", None), "_fused_in_proj_4", None) is not None for l in layers):
                active_kernels.append("fused_gdn_in_proj_4")
            elif any(getattr(getattr(l, "linear_attn", None), "_fused_qkv_z", None) is not None for l in layers):
                active_kernels.append("fused_gdn_in_proj_2x2")
            if any(getattr(getattr(l, "self_attn", None), "_fused_qkv", None) is not None for l in layers):
                active_kernels.append("fused_qkv")
            if any(getattr(getattr(l, "mlp", None), "_fused_gate_up", None) is not None for l in layers):
                active_kernels.append("fused_mlp")
            if any(
                getattr(l, "is_linear", False) and hasattr(l, "linear_attn")
                for l in layers
            ):
                if gdn_fused_conv_enabled():
                    active_kernels.append("gdn_fused_conv")
                if mlx_has_native_gdn():
                    active_kernels.append("native_gdn")
            if (
                gdp_inverse_kernel_enabled()
                and any(
                    isinstance(getattr(l, "attention", None), GatedDeltaProduct)
                    for l in layers
                )
            ):
                active_kernels.append("gdp_inverse")
            if (
                mxfp4_sorted_kernel_enabled()
                and any(
                    hasattr(getattr(l, "ffn", None), "experts")
                    for l in layers
                )
            ):
                active_kernels.append("mxfp4_sorted")
            if (
                expert_partition_reduce_kernel_enabled()
                and any(
                    getattr(
                        getattr(getattr(getattr(l, "ffn", None), "experts", None), "fc2", None),
                        "parts",
                        1,
                    )
                    > 1
                    for l in layers
                )
            ):
                active_kernels.append("expert_partition_reduce")
        if (
            bf16_fp32_logits_kernel_enabled()
            and isinstance(getattr(lm, "lm_head", None), FP32OutputProjection)
        ):
            active_kernels.append("bf16_fp32_logits")
        if (
            _sdpa_win
            and (
                bool(getattr(lm, "_heylook_uses_sdpa_window_size", False))
                or any(
                    int(getattr(getattr(l, "self_attn", None), "_heylook_sdpa_window_size", 0) or 0) > 0
                    for l in layers
                )
            )
        ):
            active_kernels.append("sdpa_window_size")
        extra_kernels_fn = getattr(lm, "observed_kernels", None)
        if callable(extra_kernels_fn):
            for tag in extra_kernels_fn() or ():
                if tag and tag not in active_kernels:
                    active_kernels.append(str(tag))
        decoding["kernels"] = Fact(
            value=active_kernels,
            provenance="observed",
            source="active load-time projection fusions and Metal fast paths on this loaded model",
        )

        if not self.is_diffusion:
            decoding["runner"] = Fact(
                value="b1_runner",
                provenance="observed",
                source=(
                    "heylook thin B=1 runner over heylook native model modules with zero-copy CoW prefix cache"
                    if _is_native
                    else "heylook thin B=1 runner with zero-copy CoW prefix cache"
                ),
            )
        ps = getattr(self, "_prefix_snapshot_report", None)
        if ps is not None:
            decoding["prefix_snapshot"] = Fact(
                value=f"{ps['filename']} ({ps['tokens']} tok)",
                provenance="observed",
                source=(
                    f"preloaded {ps['tokens']}-token prefix snapshot into B=1 CoW PrefixCacheStore "
                    f"({ps['layers']} layers, drafter={'yes' if ps.get('has_drafter') else 'no'})"
                ),
            )

        cache = {}
        vision_strategy = self._strategies.get("vision") if hasattr(self, "_strategies") else None
        vc = getattr(vision_strategy, "_vision_cache", None)
        if self._apc is not None:
            if b1_runner.model_prefix_cache_supported(self.model):
                has_rec = b1_runner.model_has_recurrent_cache(self.model)
                cache["reuse_mode"] = Fact(
                    value="cow_prefix_recurrent" if has_rec else "cow_prefix",
                    provenance="observed",
                    source=(
                        "heylook CoW prefix cache with interval checkpoints for non-trimmable recurrent layers"
                        if has_rec
                        else "heylook zero-copy CoW prefix cache (deferred post-gen storage + lazy rotating fallback)"
                    ),
                )
                cache["image_reuse"] = (
                    Fact(
                        value=True,
                        provenance="observed",
                        source="heylook CoW prefix cache reuses image turns via semantic hash salt",
                    )
                    if self.is_vlm
                    else Fact(
                        value=None,
                        provenance="not_applicable",
                        source="text-only model (no vision tower)",
                    )
                )
            else:
                cache["reuse_mode"] = Fact(
                    value="uncached",
                    provenance="observed",
                    source="model cache layout is not snapshottable by CoW PrefixCacheStore",
                )
                cache["image_reuse"] = (
                    Fact(
                        value=False,
                        provenance="observed",
                        source="prefix cache snapshots are inactive for this cache layout",
                    )
                    if self.is_vlm
                    else Fact(
                        value=None,
                        provenance="not_applicable",
                        source="text-only model (no vision tower)",
                    )
                )
            cache["memory_budget_bytes"] = Fact(
                value=int(self._apc.memory_max_bytes), provenance="observed",
                source=vlm_engine.APC_MEMORY_SOURCE)
            if self.is_vlm:
                from .common.vision_feature_cache import default_vision_cache_max_bytes

                vc_budget = int(vc._max_bytes) if vc is not None else int(default_vision_cache_max_bytes())
                cache["vision_cache_budget_bytes"] = Fact(
                    value=vc_budget,
                    provenance="observed",
                    source="per-image VisionFeatureCache byte ceiling on this loaded VLM",
                )
            else:
                cache["vision_cache_budget_bytes"] = Fact(
                    value=None,
                    provenance="not_applicable",
                    source="text-only model (no vision tower)",
                )

        spec_observed: dict[str, Any] = {"in_force": self._spec_in_force()}
        if self._draft is not None:
            drafter, _kind = self._draft
            native_draft = bool(getattr(drafter, "_heylook_native_drafter", False))
            spec_observed["drafter_backend"] = Fact(
                value="native" if native_draft else "mlx-vlm",
                provenance="observed",
                source="heylook native pure-MLX drafter" if native_draft else "mlx-vlm drafter",
            )
            eff_bs = b1_runner._resolve_draft_block_size(
                drafter, self.config.get("draft_block_size")
            )
            spec_observed["block_size"] = Fact(
                value=int(eff_bs),
                provenance="observed",
                source="resolved runtime draft block size (1 bonus + proposed draft tokens per round)",
            )
        else:
            spec_observed["drafter_backend"] = Fact(
                value=None, provenance="not_applicable", source="loaded without a drafter"
            )
            spec_observed["block_size"] = Fact(
                value=None, provenance="not_applicable", source="loaded without a drafter"
            )

        return Observed(loaded_template=self.loaded_chat_template, cache=cache,
                        decoding=decoding, speculative=spec_observed)

    def _spec_in_force(self):
        """Whether this loaded model drafts, and why not."""
        from .contract import Fact

        if self._draft is not None:
            drafter, kind = self._draft
            draft_path = Path(str(self.config.get("draft_model_path"))).expanduser()
            model_path = Path(str(self.config.get("model_path"))).expanduser()
            where = (f"built-in {kind} head"
                     if draft_path == model_path
                     else f"{kind} drafter {draft_path.name}")
            if kind in ("mtp", "dflash"):
                skipped_note = (
                    "structured output, logit bias, loop_contrast/layer_contrast > 0 or prompts "
                    "past draft_max_context run without it (penalties and thinking "
                    "budgets draft)"
                )
            else:
                skipped_note = (
                    "a request with a penalty, logit bias, structured output, "
                    "loop_contrast/layer_contrast > 0 or a prompt past draft_max_context runs "
                    "without it"
                )
            return Fact(value=True, provenance="observed", source=f"{where} loaded; {skipped_note}")
        return Fact(value=False, provenance="observed",
                    source=self.drafter_skipped or "loaded without a drafter")

    def load_model(self):
        if self.embedding:
            from .mlx_embeddings import load
            load(self)
            return
        model_path = self.config['model_path']

        from ..models.registry import resolve_loader_backend

        _backend, _canon_mt = resolve_loader_backend(model_path)
        if _backend == "native":
            logging.info(f"Loading model with heylook native ({_canon_mt}) from: {model_path}")
        else:
            logging.info(f"Loading model with mlx-vlm from: {model_path}")

        try:
            # Every MLX model, text-only included, loads and runs on mlx-vlm's
            # engine (plan W10, outcome A2).
            self.model, self.processor = self._load_vlm_with_fallback(model_path)
            bind_position_gather(self.model)
            bind_vision_pooler_fp32(self.model)
            bind_gemma4_runtime(self.model)
            bind_qwen3_5_runtime(self.model)

            # Stop-token completeness: raw HF tokenizers on the mlx-vlm path
            # don't absorb generation_config's eos list (gemma-4: <turn|>
            # missing -> generation runs past end-of-turn). mlx-lm loads
            # already carry the full set; the union is a no-op there.
            # NB the old decode()-level special-token hygiene patch is GONE
            # on purpose: it stripped the structural channel markers before
            # the reasoning parser could see them -- the parsers strip
            # declared specials from ROUTED text themselves (strip_tokens).
            from .common.stop_tokens import extend_eos_from_generation_config
            extend_eos_from_generation_config(self.get_tokenizer(), model_path)

            # Prime the detokenizer source HERE, where model_path is known:
            # streaming_detokenizer hands vlm_engine this source's streaming
            # detokenizer, and one built without the path takes the naive
            # detokenizer (quadratic per line, read-only `text` -- see
            # detokenizer_source).
            gen_tokenizer = self.get_tokenizer()
            if gen_tokenizer is not None:
                detokenizer_source(gen_tokenizer, model_path)
            # The stop set, resolved ONCE here and checked in vlm_engine's own
            # loop -- never added per request to the shared tokenizer.
            from .common.stop_tokens import resolve_stop_tokens
            self._stop_tokens = frozenset(resolve_stop_tokens(self.get_tokenizer()))

            # The context window, from the ONE resolver the admin row and
            # /v1/models read -- so the ceiling a client is shown is the one
            # vlm_engine refuses an over-length prompt against.
            self.context_length = model_context_length(
                "mlx", model_path, override=self.config.get("context_length"))

            # Read the model's chat template + tokenizer config (C4.5). The
            # resulting ModelTemplateInfo is the single source of truth for
            # output-parsing decisions: reasoning parser selection, strip-
            # tokens set, observability label. No hardcoded format lookup.
            self._template_info = read_template_info(
                Path(model_path),
                self.config.get("chat_template_source"),
            )
            import hashlib
            _body = self._template_info.chat_template or ""
            logging.info(
                "template: source=%s sha256=%s harmony=%s thinking=%s specials=%d (model=%s)",
                self._template_info.template_source,
                hashlib.sha256(_body.encode("utf-8")).hexdigest()[:12] if _body else "none",
                self._template_info.has_harmony_structure,
                self._template_info.has_thinking_markers,
                len(self._template_info.special_tokens),
                self.model_id,
            )
            # NOTE: the reasoning parser is instantiated PER REQUEST from
            # _template_info (api.py) -- parser buffers must never be shared
            # across requests. The strip-regex compile cost that once
            # justified a load-time instance is covered by the pattern cache
            # in reasoning_parser._compile_strip_pattern.
            # Explicit chat_template_source: registry entry is authoritative,
            # overwrite whatever the tokenizer loaded. Auto (unset or "auto"):
            # only fill a MISSING tokenizer template (e.g. chat_template.json-
            # only models that AutoTokenizer loads nothing for).
            tok = self.get_tokenizer()
            installed = install_chat_template(
                tok, self._template_info,
                force=should_force_install(
                    self._template_info,
                    self.config.get("chat_template_source"),
                ),
                # The vision render reads the PROCESSOR's template first --
                # see install_chat_template. Passing it is what makes an
                # override apply on the mlx-vlm path, not just mlx-lm's.
                processor=self.processor,
            )
            # What this process is actually rendering with, READ BACK off the
            # object rather than assumed from the ladder. Under auto,
            # install_chat_template returns early when the tokenizer already
            # has a template, so the ladder's answer can be a body this
            # process never installed -- asserting it would make `stale` say
            # "up to date" about a template the model is not using, which is
            # the same read-it/report-it/never-use-it failure the processor
            # targeting fixed for the override case. Holder chosen the way
            # mlx-vlm's get_chat_template chooses it: the processor when it
            # carries one, else the tokenizer.
            holder = (self.processor
                      if getattr(self.processor, "chat_template", None)
                      else tok)
            self.loaded_chat_template = getattr(holder, "chat_template", None) or None
            from ..tool_calling import infer_tool_parser_name
            self._tool_parser_name = infer_tool_parser_name(self.loaded_chat_template)
            # Warn only when NOTHING can render: no install happened and
            # neither holder carries a template.
            has_template = (
                installed
                or bool(getattr(tok, "chat_template", None))
                or bool(getattr(self.processor, "chat_template", None))
            )
            if not has_template:
                logging.warning(
                    "Model %s has NO chat template (no chat_template.jinja, no "
                    "tokenizer_config chat_template, no chat_template.json). "
                    "Chat requests will fail -- add a template file to the model "
                    "folder or set chat_template_source in heylook.toml.",
                    self.model_id,
                )

            # Diffusion detection must happen after load: the trait lives on
            # the loaded model's config, and the predicate is mlx-vlm's own so
            # heylook's routing can't drift from the engine's.
            if self.is_vlm and self.processor is not None:
                from .common.vision_resize import bind_zero_resample_fast_path
                bind_zero_resample_fast_path(self.processor)

            self.is_diffusion = self._detect_diffusion()
            if self.is_diffusion:
                logging.info(
                    "diffusion: %s is a masked-diffusion checkpoint "
                    "(canvas_length=%s) -- routing to the denoising engine, "
                    "not autoregressive generation",
                    self.model_id,
                    getattr(self.model.config, "canvas_length", "?"),
                )

            if not self.is_diffusion:
                from .common.ple_guard import verify_qwen4_ple_constants

                verify_qwen4_ple_constants(self.model)
                self._apc = vlm_engine.make_prefix_cache_store()
                pipe_grp = getattr(self, "_pipeline_group", None)
                if pipe_grp is not None and int(pipe_grp.size()) > 1:
                    from .common.mlx_pipeline import install_rank0_apc_sync

                    install_rank0_apc_sync(self._apc, group=pipe_grp)
                self._draft = self._load_drafter()
                self._prefix_snapshot_report = None
                snap_path = self.config.get("prefix_snapshot_path")
                if snap_path and self._apc is not None:
                    from .common import b1_runner
                    from heylook_llm.preset_snapshots import resolve_model_prefix_snapshot_path

                    resolved_snap = resolve_model_prefix_snapshot_path(
                        self.model_id,
                        snap_path,
                        self.config.get("model_path"),
                    )

                    _mt, _id_hashes, _layer_count = self._snapshot_identity()
                    store = b1_runner.get_or_create_b1_cache(self._apc)
                    if store is not None:
                        _qsa_cls = None
                        if getattr(self.model, "_heylook_native_model", False):
                            from ..models._primitives.caches import get_qsa_kv_cache_class

                            _qsa_cls = get_qsa_kv_cache_class()
                        self._prefix_snapshot_report = store.import_snapshot(
                            resolved_snap,
                            expected_model_type=_mt,
                            expected_template_sha256=_id_hashes["template_sha256"],
                            expected_config_sha256=_id_hashes["config_sha256"],
                            expected_tokenizer_sha256=_id_hashes["tokenizer_sha256"],
                            expected_adapter_sha256=_id_hashes["adapter_sha256"],
                            expected_layer_count=_layer_count,
                            qsa_cache_cls=_qsa_cls,
                        )
                    if self._prefix_snapshot_report is not None:
                        logging.info(
                            "prefix_snapshot: loaded %s (%d tokens, backend=%s, stored=%s)",
                            self._prefix_snapshot_report["filename"],
                            self._prefix_snapshot_report["tokens"],
                            self._prefix_snapshot_report.get("backend", "cow_prefix"),
                            self._prefix_snapshot_report["stored"],
                        )

            logging.info(f"Successfully loaded {'VLM' if self.is_vlm else 'LLM'} model")

            from .common.metal_keep_alive import get_process_metal_keep_alive

            ka = get_process_metal_keep_alive()
            if not getattr(self, "_keep_alive_registered", False):
                ka.register_model()
                self._keep_alive_registered = True
            ka.touch(self._gen_gate)

            # Debug model structure for KV cache optimization
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug("=== Model Structure Debug ===")
                if hasattr(self.model, '__dict__'):
                    logging.debug(f"Model attributes: {list(self.model.__dict__.keys())[:10]}...")
                if hasattr(self.model, 'config'):
                    logging.debug(f"Config type: {type(self.model.config)}")
                    if hasattr(self.model.config, '__dict__'):
                        logging.debug(f"Config attributes: {list(self.model.config.__dict__.keys())[:10]}...")
                    if hasattr(self.model.config, 'text_config'):
                        logging.debug(f"Text config type: {type(self.model.config.text_config)}")
                        if hasattr(self.model.config.text_config, '__dict__'):
                            text_attrs = list(self.model.config.text_config.__dict__.keys())
                            logging.debug(f"Text config attributes: {text_attrs[:15]}...")
                            # Log specific KV cache related attributes
                            tc = self.model.config.text_config
                            logging.debug(f"Text config details: num_hidden_layers={getattr(tc, 'num_hidden_layers', 'N/A')}, "
                                        f"num_attention_heads={getattr(tc, 'num_attention_heads', 'N/A')}, "
                                        f"hidden_size={getattr(tc, 'hidden_size', 'N/A')}")
                if hasattr(self.model, 'args'):
                    logging.debug(f"Args type: {type(self.model.args)}")
                    if hasattr(self.model.args, '__dict__'):
                        logging.debug(f"Args attributes: {list(self.model.args.__dict__.keys())[:10]}...")
                if hasattr(self.model, 'model_args'):
                    logging.debug(f"Model args: {self.model.model_args}")
                if hasattr(self.model, 'layers'):
                    logging.debug(f"Number of layers: {len(self.model.layers)}")
                    if len(self.model.layers) > 0:
                        logging.debug(f"First layer type: {type(self.model.layers[0])}")
                logging.debug("===========================")

        except Exception as e:
            pipe_grp = getattr(self, "_pipeline_group", None)
            if pipe_grp is not None:
                apc = getattr(self, "_apc", None)
                if apc is not None and getattr(apc, "_heylook_pipeline_sync_wrapped", False):
                    try:
                        from .common.mlx_pipeline import uninstall_rank0_apc_sync

                        uninstall_rank0_apc_sync(apc)
                    except Exception:
                        pass
                try:
                    from .common.mlx_pipeline import send_pipeline_unload

                    send_pipeline_unload(group=pipe_grp)
                except Exception as unwind_exc:
                    logging.debug("Pipeline unload after load failure skipped: %s", unwind_exc)
                self._pipeline_group = None
            logging.error(f"Failed to load model: {e}")
            raise e

        # Pre-compile generation strategies after model loading
        self._compile_strategies()

    def _load_drafter(self):
        """``(drafter, kind)`` from ``draft_model_path``, or None.

        A drafter never costs the model, as on gguf: one that will not load,
        or that mlx-vlm's own check says does not fit this model, is skipped
        with a warning and the model serves without it (``drafter_skipped``).
        """
        path = self.config.get("draft_model_path")
        if not path:
            return None
        name = Path(str(path)).name
        pipe_grp = getattr(self, "_pipeline_group", None)
        if pipe_grp is not None and int(pipe_grp.size()) > 1:
            self.drafter_skipped = (
                f"drafter {name} not used: distributed pipeline mode runs undrafted (B=1)"
            )
            logging.info(f"{self.model_id}: speculative decoding off: {self.drafter_skipped}")
            return None
        try:
            from .common import dflash_runtime
            dflash_runtime.install_dflash2_compat()
            from ..models.registry import (
                load_drafter as _load_drafter,
                validate_drafter_compatibility as _validate_drafter,
            )

            drafter, kind = _load_drafter(str(Path(str(path)).expanduser()))
            _validate_drafter(self.model, drafter, kind)
            bind_gemma4_drafter(drafter)
            if kind == "mtp":
                mlx_vlm_patches.bind_mtp_drafter(drafter)
            elif kind == "dflash":
                if not dflash_runtime.dflash_b1_supported(self.model, drafter):
                    raise ValueError(
                        f"dflash drafter {name} is not supported by b1_runner"
                    )
                dflash_runtime.maybe_quantize_dflash_drafter(drafter)
                dflash_runtime.bind_dflash_target(self.model, drafter, kind)
            else:
                raise ValueError(
                    f"drafter kind {kind!r} is not supported by b1_runner"
                )
        except Exception as e:  # noqa: BLE001 - any failure means serve without it
            self.drafter_skipped = f"drafter {name} not used: {e}"
            logging.warning(f"{self.model_id}: speculative decoding off: {self.drafter_skipped}")
            return None
        logging.info(f"{self.model_id}: speculative decoding on ({kind} drafter {name})")
        return drafter, kind

    def _detect_diffusion(self) -> bool:
        """Whether the loaded model needs the diffusion denoising engine.

        Delegates to mlx-vlm's own predicate rather than matching model_type,
        so a new diffusion architecture is picked up without a heylook change.
        It keys on the engine-driven trait (``config.canvas_length``, or a
        ``mask_token_id``) plus a callable ``language_model.generate``.

        Best-effort: a predicate failure must degrade to the AR path (today's
        behaviour) rather than fail the load.
        """
        try:
            return mlx_vlm_adapter.is_diffusion_model(self.model)
        except Exception:
            logging.debug(
                f"diffusion detection failed for {self.model_id}; assuming autoregressive",
                exc_info=True,
            )
            return False

    def _load_vlm_with_fallback(self, model_path):
        """Load VLM model with fallback strategies for common issues."""
        self._pipeline_group = None
        self._pipeline_fallback_reason = None
        pipeline_ratios = self.config.get("pipeline_ratios")
        if pipeline_ratios:
            from .common.mlx_pipeline import (
                PeerUnreachableError,
                enable_fast_metal_synch,
                install_rank0_step_coordinator,
                selective_pipeline_load,
            )
            enable_fast_metal_synch()
            pipeline_peers = self.config.get("pipeline_peers")
            try:
                model, processor = selective_pipeline_load(
                    model_path,
                    ratios=pipeline_ratios,
                    peers=pipeline_peers,
                    rank=0,
                    skip_audio=True,
                )
                self._pipeline_group = getattr(model, "_pipeline_group", None)
                install_rank0_step_coordinator(model, group=self._pipeline_group)
                return model, processor
            except PeerUnreachableError as exc:
                from heylook_llm import ram_fit

                fits_solo, solo_report = ram_fit.can_fallback_to_single_node(
                    dict(self.config), hard_working_set=True
                )
                ceiling_gb = solo_report.working_set_gb or solo_report.reclaimable_gb
                if not fits_solo:
                    raise RuntimeError(
                        f"[MLX] {self.model_id}: distributed pipeline worker is "
                        f"unreachable ({exc}), and solo weights + headroom "
                        f"({solo_report.weights_gb + solo_report.headroom_gb:.1f} GiB) "
                        f"exceed this host's {ceiling_gb:.1f} GiB ceiling. "
                        f"Start `scripts/mlx_pipeline_worker.py` on the peer Mac to load this model."
                    ) from exc
                self._pipeline_fallback_reason = (
                    f"distributed worker unreachable ({exc}); running single-node "
                    f"({solo_report.weights_gb:.1f} GiB solo fits {ceiling_gb:.1f} GiB ceiling)"
                )
                logging.warning(
                    f"[MLX] {self.model_id}: {self._pipeline_fallback_reason}"
                )

        # Strategy 1: Try with skip_audio=True (most common fix)
        try:
            logging.debug("Attempting VLM load with skip_audio=True")
            return vlm_load(model_path, skip_audio=True)
        except Exception as e:
            logging.debug(f"VLM load with skip_audio failed: {e}")

        # Strategy 2: Try standard loading
        try:
            logging.debug("Attempting standard VLM load")
            return vlm_load(model_path)
        except Exception as e:
            logging.debug(f"Standard VLM load failed: {e}")

            # Strategy 3: Handle specific weight mismatch errors
            if "language_model.lm_head.weight" in str(e):
                logging.info("Detected language_model.lm_head.weight error, applying model-specific fix")
                return self._load_vlm_with_weight_fix(model_path)
            else:
                raise e

    def _load_vlm_with_weight_fix(self, model_path):
        """Handle specific weight mismatch issues.

        mlx-vlm's load() has accepted ``strict`` directly since well before
        the pinned version (verified 0.6.3: ``load(..., strict=True, **kw)``),
        so the old TypeError fallback + load_model monkeypatch are gone.
        """
        try:
            logging.debug("Attempting VLM load with strict=False")
            return vlm_load(model_path, strict=False)
        except Exception as e:
            logging.error(f"All VLM loading strategies failed. Last error: {e}")
            raise

    def _compile_strategies(self):
        """Pre-compile generation strategies to avoid runtime branching."""
        # Unified text strategy handles both text-only and VLM text paths
        self._strategies['text'] = UnifiedTextStrategy(
            model_id=self.model_id,
            model_config=self.config,
            is_vlm=self.is_vlm,
            template_info=getattr(self, "_template_info", None),
            context_length=self.context_length,
            owner=self,
        )
        if self.is_vlm:
            self._strategies['vision'] = VLMVisionStrategy(
                model_config=self.config, template_info=getattr(self, "_template_info", None),
                model_id=self.model_id, context_length=self.context_length, owner=self)
        # Diffusion handles BOTH its text and vision requests -- the denoising
        # loop takes pixel_values directly, so there is no separate vision
        # split.
        if self.is_diffusion:
            self._strategies['diffusion'] = DiffusionStrategy(
                model_config=self.config, template_info=getattr(self, "_template_info", None))

    def _supports_system_media(self) -> bool:
        if not self.is_vlm:
            return False
        info = getattr(self, "_template_info", None)
        if info is not None:
            return bool(getattr(info, "supports_system_media", False))
        body = getattr(self, "loaded_chat_template", None)
        if body:
            from ..chat_template_files import template_supports_system_media
            return template_supports_system_media(body)
        return False

    def _serves_video(self) -> bool:
        if not self.is_vlm or self.is_diffusion:
            return False
        if not serves_video_for_config("mlx", self.config):
            return False
        return getattr(self.processor, "video_processor", None) is not None

    def _detect_images_optimized(self, messages: List) -> bool:
        """Single-pass scan for images with early termination."""
        for msg in messages:
            if isinstance(msg.content, list):
                for part in msg.content:
                    if part.type == 'image_url':
                        return True
        return False

    @property
    def thinking_capable(self) -> bool:
        """The served thinking capability, as capabilities.py derives it for
        MLX: the config's explicit enable_thinking, else the template probe
        (``supports_enable_thinking``). Same answer before and after load --
        the probe reads the template FILE, which is what the capability
        inference reads too."""
        if self.config.get("enable_thinking"):
            return True
        info = getattr(self, "_template_info", None)
        if info is None:
            from .common.template_info import read_template_info
            try:
                info = read_template_info(Path(self.config.get("model_path", "")),
                                          self.config.get("chat_template_source"))
            except Exception:
                return False
        return bool(getattr(info, "supports_enable_thinking", False))

    def render_prompt(self, request: ChatRequest) -> str:
        """The exact prompt string for ``request`` -- the text strategy's own
        builder, so a preview cannot drift from what generation feeds the
        model. Images in history are NOT represented (the vision strategy
        renders through mlx-vlm's prepare_inputs, which has no text-only
        rendering); the text template with the text parts is what shows.
        Templating only: no forward pass, no gate, no thread pinning."""
        with self.acquire_lease(op="render_prompt"):
            if self.processor is None:
                raise GenerationFailed(f"Model '{self.model_id}' is not loaded")
            effective_request = self._apply_model_defaults(request)
            strategy = self._strategies.get('text')
            if strategy is None:
                raise GenerationFailed(f"Model '{self.model_id}' has no text strategy")
            return strategy.render_prompt(request, effective_request, self.model, self.processor)

    def _apply_model_defaults_with_sampling(self, request: ChatRequest) -> tuple[dict, SamplingReport]:
        """Effective request config + sampling receipt: shared cascade + MLX runtime fields."""
        if self._vendor_sampling is None:
            self._vendor_sampling = load_vendor_sampling(self.config.get('model_path', ''))

        tinfo = getattr(self, "_template_info", None)
        tinfo_tmpl = getattr(tinfo, "chat_template", None)
        thinking_budget_capable = (
            bool(self.thinking_capable and thinking_budget_markers(tinfo) is not None)
            if tinfo_tmpl
            else None
        )
        trace = resolve_effective_sampling_trace(
            request, self.config, vendor=self._vendor_sampling,
            thinking_capable=self.thinking_capable,
            thinking=detect_thinking(tinfo_tmpl),
            thinking_budget_capable=thinking_budget_capable)
        merged_config = dict(trace.values)
        sampling_values = dict(trace.values)
        sampling_sources = dict(trace.sources)
        dropped = list(trace.dropped)

        for key in MLX_RUNTIME_DEFAULT_FIELDS:
            if key not in merged_config and key in self.config:
                merged_config[key] = self.config[key]

        if request.warm_only:
            merged_config["max_tokens"] = 0
            sampling_values["max_tokens"] = 0
            sampling_sources["max_tokens"] = "request"

        def _append_dropped_unique(entry: dict) -> None:
            pair = (entry.get("key"), entry.get("reason"))
            if not any((d.get("key"), d.get("reason")) == pair for d in dropped):
                dropped.append(entry)

        if self.is_diffusion:
            # Diffusion models only honor temperature/max_tokens when explicitly
            # requested, plus thinking controls from the template trace.
            kept_values: dict[str, Any] = {}
            kept_sources: dict[str, str] = {}
            for key in ("enable_thinking", "reasoning_effort"):
                if key in sampling_values:
                    kept_values[key] = sampling_values[key]
                    if key in sampling_sources:
                        kept_sources[key] = sampling_sources[key]
            if request.temperature is not None and "temperature" in sampling_values:
                kept_values["temperature"] = sampling_values["temperature"]
                kept_sources["temperature"] = sampling_sources.get("temperature", "request")
            if request.warm_only:
                kept_values["max_tokens"] = 0
                kept_sources["max_tokens"] = "request"
            elif request.max_tokens is not None and "max_tokens" in sampling_values:
                kept_values["max_tokens"] = sampling_values["max_tokens"]
                kept_sources["max_tokens"] = sampling_sources.get("max_tokens", "request")
            for key, src in sampling_sources.items():
                if key not in kept_values and src in ("model", "request"):
                    _append_dropped_unique({
                        "key": key,
                        "source": src,
                        "reason": "unsupported_capability",
                    })
            sampling_values = kept_values
            sampling_sources = kept_sources
        else:
            thinking_on = bool(merged_config.get("enable_thinking")) or request.resumes_thinking()
            if "thinking_budget_tokens" in sampling_values:
                budget_inactive_reason = None
                if thinking_budget_capable is False:
                    budget_inactive_reason = "unsupported_capability"
                elif not thinking_on:
                    budget_inactive_reason = "thinking_disabled"
                if budget_inactive_reason is not None:
                    # Keep merged_config["thinking_budget_tokens"] intact so
                    # channel-hop 400 guards still fire; only remove from receipt.
                    prev_source = sampling_sources.pop("thinking_budget_tokens", "request")
                    sampling_values.pop("thinking_budget_tokens", None)
                    _append_dropped_unique({
                        "key": "thinking_budget_tokens",
                        "source": prev_source,
                        "reason": budget_inactive_reason,
                    })
            if (
                "thinking_loop_guard" in sampling_values
                and merged_config.get("thinking_loop_guard") in ("standard", "strict")
            ):
                guard_inactive_reason = None
                if thinking_budget_capable is False:
                    guard_inactive_reason = "unsupported_capability"
                elif not thinking_on:
                    guard_inactive_reason = "thinking_disabled"
                if guard_inactive_reason is not None:
                    prev_source = sampling_sources.pop("thinking_loop_guard", "request")
                    sampling_values.pop("thinking_loop_guard", None)
                    _append_dropped_unique({
                        "key": "thinking_loop_guard",
                        "source": prev_source,
                        "reason": guard_inactive_reason,
                    })

        return merged_config, SamplingReport(
            values=sampling_values,
            sources=sampling_sources,
            dropped=tuple(dropped),
        )

    def _apply_model_defaults(self, request: ChatRequest) -> dict:
        """Effective request config: the shared cascade + MLX runtime fields."""
        return self._apply_model_defaults_with_sampling(request)[0]

    def check_capacity(self) -> None:
        """Reject (ModelBusyError -> 503) when the FIFO queue is already full.

        Lets HTTP entry points apply backpressure before committing to a
        response. Generation itself still queues via the gate; this only bounds
        how deep the queue is allowed to grow for externally-submitted requests.
        """
        self._gen_gate.check_capacity()

    def generation_queue_stats(self) -> dict:
        """Snapshot of the FIFO generation queue (active/waiting/capacity)."""
        return self._gen_gate.snapshot()

    def tool_extractor(self, tools: Optional[list[dict]]):
        """Return an incremental ``ToolCallStreamFilter`` backed by ``mlx_vlm.tools``."""
        if not tools:
            return None
        from ..tool_calling import (
            AtemToolStreamFilter,
            Qwen4ToolStreamFilter,
            ToolCallStreamFilter,
            infer_tool_parser_name,
        )

        parser_name = getattr(self, "_tool_parser_name", None) or infer_tool_parser_name(
            self.loaded_chat_template
        )
        if not parser_name:
            return None
        if parser_name == "qwen4":
            return Qwen4ToolStreamFilter(tools)
        if parser_name == "atem":
            return AtemToolStreamFilter(tools)
        tool_module = mlx_vlm_adapter.load_tool_module(parser_name)
        if tool_module is None:
            return None

        def _extract(span: str):
            res = mlx_vlm_adapter.process_tool_calls(span, tool_module, tools)
            return res.calls, res.remaining_text

        return ToolCallStreamFilter(
            tool_module.tool_call_start,
            tool_module.tool_call_end,
            _extract,
        )

    def create_chat_completion(self, request: ChatRequest, abort_event: "AbortEvent | None" = None) -> Generator:
        """Create chat completion using appropriate generation strategy."""
        with self.acquire_lease(op="generation"):
            yield from self._create_chat_completion_inner(request, abort_event)

    def _create_chat_completion_inner(self, request: ChatRequest, abort_event: "AbortEvent | None" = None) -> Generator:
            """
            Create chat completion using appropriate generation strategy.

            ``abort_event`` is the per-request cooperative cancel signal. The HTTP
            routes create one per request and share it with the streaming layer
            (which sets it on client disconnect); an internal caller may
            omit it and a fresh one is created. It is NOT a provider-level shared
            object -- that would let one client's disconnect abort another's
            in-flight generation.

            Path decision logic is pre-compiled and cached to minimize runtime overhead.
            """
            if self.embedding:
                raise InvalidGenerationRequest("Embedding models accept /v1/embeddings, not generation")
            if abort_event is None:
                abort_event = AbortEvent()

            # FIFO queue: wait our turn instead of preempting the in-flight
            # generation. Concurrent requests complete in arrival order rather
            # than cannibalizing each other. If the client already disconnected
            # (abort_event set by the streaming layer while we were queued), bail
            # out of the queue instead of waiting our turn to do pointless work.
            _queue_wait_start = time.perf_counter()
            try:
                self._gen_gate.acquire(cancel_check=abort_event.is_set)
            except GenerationCancelled:
                return
            queue_wait_ms = (time.perf_counter() - _queue_wait_start) * 1000.0

            # Count as active only AFTER acquiring -- a queued request is
            # 'waiting' (tracked by the gate), not 'active'. (Prevents safe
            # unload during generation; avoids double-counting with requests_queued.)
            with self._active_lock:
                self._active_generations += 1

            try:
                effective_request, sampling_report = self._apply_model_defaults_with_sampling(request)

                if self.verbose:
                    logging.debug(f"MLX effective request params: {json.dumps(effective_request, indent=2)}")

                # Add null check for processor before accessing tokenizer
                if self.processor is None:
                    raise GenerationFailed(f"Model processor not loaded for '{self.model_id}'")

                try:
                    has_images = self._detect_images_optimized(request.messages)
                    has_videos = _has_video_parts(request.messages)

                    if not self.is_vlm and has_images:
                        raise InvalidGenerationRequest(
                            f"Model '{self.model_id}' is text-only and cannot process images. "
                            f"Please use a vision model for image inputs."
                        )

                    if has_videos and not self._serves_video():
                        raise InvalidGenerationRequest(
                            f"Model '{self.model_id}' does not support video inputs on /v1/messages "
                            f"(requires a video-capable MLX VLM whose processor exposes video_processor; "
                            f"check `capabilities` for `video` or `engine.vision.supports_video`)."
                        )

                    if has_videos:
                        non_user_video_roles = _non_user_video_roles(request.messages)
                        if non_user_video_roles:
                            raise InvalidGenerationRequest(
                                f"Model '{self.model_id}' only supports video inputs on `user` messages "
                                f"(got video on {', '.join(sorted(set(non_user_video_roles)))})."
                            )

                    if _has_audio_parts(request.messages):
                        raise InvalidGenerationRequest(
                            f"Model '{self.model_id}' is served by the MLX provider, "
                            f"which does not support audio input (audio towers are "
                            f"skipped at load). Use a gguf model for audio."
                        )

                    non_user_image_roles = _non_user_image_roles(
                        request.messages, allow_system=self._supports_system_media()
                    )
                    if non_user_image_roles:
                        if set(non_user_image_roles) == {"system"}:
                            raise InvalidGenerationRequest(
                                f"Model '{self.model_id}' does not support media in system prompts: "
                                f"its chat template does not render image blocks in `system` turns "
                                f"(check `capabilities` for `system_media` or "
                                f"`engine.vision.supports_system_media`)."
                            )
                        raise InvalidGenerationRequest(
                            f"Model '{self.model_id}' is served by the MLX provider, "
                            f"which cannot place an image on a "
                            f"{', '.join(sorted(set(non_user_image_roles)))} message "
                            f"(the image would be silently moved to the latest user message). "
                            f"Use a gguf model or place the image on a user turn."
                        )

                    # A denoising engine has no turn to leave open at all.
                    # Refuse rather than silently restart the message. (Image
                    # history continues fine: VLMVisionStrategy leaves the
                    # final turn open through the same template kwarg the
                    # text path uses.)
                    if request.warm_only and self.is_diffusion:
                        raise InvalidGenerationRequest(
                            "POST /v1/cache/warm is not supported on diffusion models -- "
                            "denoising models do not keep an autoregressive KV prefix cache."
                        )

                    if request.is_continuation() and self.is_diffusion:
                        raise InvalidGenerationRequest(
                            "continue_final_message is not supported on "
                            "diffusion models -- a denoising engine has no "
                            "open turn to continue."
                        )

                    if request.tools:
                        if self.is_diffusion:
                            raise InvalidGenerationRequest(
                                "Tool calling is not supported on diffusion models."
                            )
                        from ..tool_calling import infer_tool_parser_name
                        parser_name = getattr(self, "_tool_parser_name", None) or infer_tool_parser_name(
                            self.loaded_chat_template
                        )
                        if not parser_name:
                            raise InvalidGenerationRequest(
                                f"Model '{self.model_id}' chat template does not support tool calling."
                            )

                    def _drop_receipt_once(rep: SamplingReport, key: str, reason: str) -> SamplingReport:
                        s_vals = dict(rep.values)
                        s_srcs = dict(rep.sources)
                        prev_src = s_srcs.pop(key, "model")
                        s_vals.pop(key, None)
                        already = any(
                            (d.get("key"), d.get("reason")) == (key, reason)
                            for d in rep.dropped
                        )
                        new_dropped = (
                            rep.dropped
                            if already
                            else rep.dropped + ({"key": key, "source": prev_src, "reason": reason},)
                        )
                        return SamplingReport(values=s_vals, sources=s_srcs, dropped=new_dropped)

                    loop_contrast = effective_request.get("loop_contrast")
                    if loop_contrast is not None and float(loop_contrast) > 0.0:
                        from .common.loop_cd import model_supports_loop_contrast

                        if self.is_diffusion or not model_supports_loop_contrast(self.model):
                            if request.loop_contrast is not None and float(request.loop_contrast) > 0.0:
                                raise InvalidGenerationRequest(
                                    f"Model '{self.model_id}' does not support loop_contrast decoding "
                                    "(requires a looped-transformer MLX model)."
                                )
                            logging.warning(
                                "stored loop_contrast=%s ignored on non-looped model '%s'",
                                loop_contrast,
                                self.model_id,
                            )
                            effective_request.pop("loop_contrast", None)
                            sampling_report = _drop_receipt_once(
                                sampling_report, "loop_contrast", "unsupported_capability"
                            )

                    layer_contrast = effective_request.get("layer_contrast")
                    if layer_contrast is not None and float(layer_contrast) > 0.0:
                        from .common.layer_cd import model_supports_layer_contrast

                        if self.is_diffusion or not model_supports_layer_contrast(self.model):
                            if request.layer_contrast is not None and float(request.layer_contrast) > 0.0:
                                raise InvalidGenerationRequest(
                                    f"Model '{self.model_id}' does not support layer_contrast decoding "
                                    "(requires a non-looped MLX transformer supporting layer capture)."
                                )
                            logging.warning(
                                "stored layer_contrast=%s ignored on unsupported model '%s'",
                                layer_contrast,
                                self.model_id,
                            )
                            effective_request.pop("layer_contrast", None)
                            sampling_report = _drop_receipt_once(
                                sampling_report, "layer_contrast", "unsupported_capability"
                            )

                    loop_guard = effective_request.get("thinking_loop_guard")
                    if loop_guard in ("standard", "strict"):
                        markers_ok = thinking_budget_markers(self._template_info) is not None
                        if self.is_diffusion or not markers_ok:
                            if request.thinking_loop_guard in ("standard", "strict"):
                                raise InvalidGenerationRequest(
                                    f"Model '{self.model_id}' does not support thinking_loop_guard "
                                    "(requires an autoregressive MLX model with a single-token thinking closer)."
                                )
                            logging.warning(
                                "stored thinking_loop_guard=%s ignored on unsupported model '%s'",
                                loop_guard,
                                self.model_id,
                            )
                            effective_request.pop("thinking_loop_guard", None)
                            sampling_report = _drop_receipt_once(
                                sampling_report, "thinking_loop_guard", "unsupported_capability"
                            )

                    # Diffusion first: the AR text/vision split does not apply
                    # to a denoising engine, which takes images inline.
                    if self.is_diffusion:
                        strategy = self._strategies['diffusion']
                        logging.info(f"[MLX STRATEGY] Diffusion path (images={has_images}) | Model: {self.model_id}")
                    elif self.is_vlm and (has_images or has_videos):
                        strategy = self._strategies['vision']
                        logging.info(
                            f"[MLX STRATEGY] Vision path (images={has_images}, videos={has_videos}) | Model: {self.model_id}"
                        )
                    else:
                        strategy = self._strategies['text']
                        logging.info(f"[MLX STRATEGY] Text path (vlm={self.is_vlm}) | Model: {self.model_id}")

                    # Tag the FIRST taggable chunk with the FIFO queue-wait time
                    # (constant per request -- the route carries it forward, so
                    # one tag suffices and avoids a per-token write in the hot
                    # loop). Use an explicit loop (not `yield from`) but close the
                    # inner generator in a finally so GeneratorExit still
                    # propagates -- the gate must release promptly on disconnect.
                    inner = strategy.generate(request, effective_request, self.model, self.processor, abort_event=abort_event)
                    tagged = False
                    try:
                        for chunk in inner:
                            if not tagged:
                                chunk.queue_wait_ms = queue_wait_ms
                                chunk.sampling = sampling_report
                                tagged = True
                            if getattr(chunk, "prompt_tokens", 0):
                                self._context_used = chunk.prompt_tokens + (chunk.generation_tokens or 0)
                            yield chunk
                    finally:
                        inner.close()

                except GenerationFailed:
                    raise
                except Exception as e:
                    logging.error(f"MLX model call failed: {e}", exc_info=True)

                    # Reset MLX state on error to prevent stream context issues
                    try:
                        gc.collect()
                        mx.synchronize()  # Synchronize any pending MLX operations
                    except Exception as cleanup_error:
                        logging.debug(f"Cleanup error (non-critical): {cleanup_error}")

                    raise GenerationFailed(f"MLX generation failed: {e}") from e
            finally:
                # Clear the MLX cache BEFORE decrementing _active_generations
                # and releasing _gen_gate so unload() cannot run del self.model
                # + gc.collect() + mx.clear_cache() concurrently with this thread.
                try:
                    mx.clear_cache()
                finally:
                    with self._active_lock:
                        self._active_generations = max(0, self._active_generations - 1)
                        if self._lease_holders == 0 and self._active_generations == 0:
                            self._lifecycle_cv.notify_all()
                    self._gen_gate.release()
                if getattr(self, "_keep_alive_registered", False):
                    from .common.metal_keep_alive import get_process_metal_keep_alive

                    get_process_metal_keep_alive().touch(self._gen_gate)

    def _get_context_capacity(self) -> int:
        """Max context window: the shared resolver's answer (config.json,
        read once at load) first, the loaded model's config object as the
        fallback for a checkpoint whose files did not say."""
        if self.context_length:
            return self.context_length
        if not hasattr(self.model, 'config'):
            return 32768  # Default fallback

        config = self.model.config
        if hasattr(config, 'max_position_embeddings'):
            return config.max_position_embeddings
        if hasattr(config, 'text_config') and hasattr(config.text_config, 'max_position_embeddings'):
            return config.text_config.max_position_embeddings
        if hasattr(config, 'max_seq_len'):
            return config.max_seq_len
        return 32768

    def _get_context_used(self) -> Optional[int]:
        """The last request's context (prompt plus generated tokens), or
        None before the first request."""
        return self._context_used

    def warmup(self) -> None:
        """Text-only JIT prime. See BaseProvider.warmup() for the contract.

        VLM vision-tower compilation is intentionally NOT exercised -- add a
        synthetic-image warmup once the request-events log shows VLM
        cold-start pain.
        """
        if self.embedding:
            return
        tok = self.get_tokenizer()
        if tok is None:
            logging.debug(f"warmup: {self.model_id} has no tokenizer; skipping")
            return

        dummy_text = "The quick brown fox jumps over the lazy dog. " * 3
        try:
            prompt_tokens = list(tok.encode(dummy_text))
        except Exception:
            logging.debug(f"warmup: {self.model_id} tokenizer.encode failed", exc_info=True)
            return
        if not prompt_tokens:
            return

        # Diffusion checkpoints must prime the denoising loop, not the AR
        # decode -- priming the path real requests DON'T take is how the VLM
        # LanguageModelOutput bug stayed hidden (see this docstring's warning).
        try:
            with self.acquire_lease(op="warmup"):
                self._gen_gate.acquire()
                try:
                    if self.is_diffusion:
                        self._warmup_diffusion(prompt_tokens)
                        return

                    # Through the SAME engine real requests use (vlm_engine), without the
                    # prefix cache, so warmup tokens never land in it.
                    t0 = time.time()
                    try:
                        ids = mx.array([prompt_tokens])
                        sampler, processors = build_sampler({"temperature": 0.0})
                        for _ in vlm_engine.generate(
                            model=self.model, processor=self.processor, apc_manager=None,
                            input_ids=ids, raw_inputs={"input_ids": ids},
                            sampler=sampler, processors=processors,
                            stop_tokens=self._stop_tokens, max_tokens=4, greedy=True,
                            model_id=self.model_id,
                        ):
                            pass
                    except Exception:
                        # Warmup is best-effort (see BaseProvider.warmup contract), but a
                        # failure means this model is never JIT-primed and the first real
                        # request pays the full compilation cost. Log at WARNING so a
                        # consistently-failing warmup is visible rather than buried -- this
                        # is how the VLM LanguageModelOutput bug stayed hidden.
                        logging.warning(
                            f"warmup: {self.model_id} failed to prime; first request will pay "
                            f"JIT compilation cost. Continuing without warmup.",
                            exc_info=True,
                        )
                        return
                    logging.info(f"warmup: {self.model_id} primed in {(time.time() - t0) * 1000:.0f}ms")
                finally:
                    mx.clear_cache()
                    self._gen_gate.release()
        except GenerationFailed:
            logging.debug(f"warmup: {self.model_id} skipped because model is unloading")
            return

    def _warmup_diffusion(self, prompt_tokens: list) -> None:
        """JIT-prime the denoising engine. Best-effort, same contract as warmup().

        Deliberately mirrors DiffusionStrategy's engine call rather than going
        through the strategy: no ChatRequest to synthesize, and warmup tokens
        must not touch conversation state. One short canvas is enough to
        compile the decoder forward, the softcap, and the canvas sampler.
        """
        stream_diffusion_generate = mlx_vlm_adapter.stream_diffusion_generate
        vlm_generation_stream = mlx_vlm_adapter.diffusion_generation_stream()
        vlm_wired_limit = mlx_vlm_adapter.diffusion_wired_limit

        t0 = time.time()
        try:
            input_ids = mx.array([prompt_tokens])
            stream = stream_diffusion_generate(
                self.model,
                self.processor,
                self.get_tokenizer(),
                input_ids,
                None,
                None,
                max_tokens=4,
                skip_special_token_ids=[],
                temperature=0.0,
            )
            try:
                with vlm_wired_limit(self.model, [vlm_generation_stream]):
                    for _ in stream:
                        pass
            finally:
                stream.close()
        except Exception:
            logging.warning(
                f"warmup: {self.model_id} failed to prime the diffusion engine; "
                f"first request will pay JIT compilation cost. Continuing without warmup.",
                exc_info=True,
            )
            return
        logging.info(f"warmup: {self.model_id} primed (diffusion) in {(time.time() - t0) * 1000:.0f}ms")

    def get_metrics(self) -> ModelMetrics:
        """Get current metrics for this model (context usage, memory, cache occupancy)."""
        try:
            context_used = self._get_context_used()
            context_capacity = self._get_context_capacity() or None
            prefix_cache_mb: Optional[float] = None
            prefix_cache_entries: Optional[int] = None
            b1_cache = None
            if self._apc is not None:
                b1_cache = getattr(self._apc, "_heylook_b1_cache", None) or self._apc
            if b1_cache is not None and callable(getattr(b1_cache, "stats_snapshot", None)):
                snap = b1_cache.stats_snapshot()
                if "total_bytes" in snap:
                    prefix_cache_mb = round(int(snap["total_bytes"]) / (1024 * 1024), 1)
                if "entries" in snap:
                    prefix_cache_entries = int(snap["entries"])
            vision_cache_mb: Optional[float] = None
            vision_cache_entries: Optional[int] = None
            vision_strategy = self._strategies.get("vision") if hasattr(self, "_strategies") else None
            vc = getattr(vision_strategy, "_vision_cache", None)
            if vc is not None and callable(getattr(vc, "stats", None)):
                vsnap = vc.stats()
                vision_cache_mb = round(vsnap["bytes"] / (1024 * 1024), 1)
                vision_cache_entries = int(vsnap["entries"])
            return ModelMetrics(
                context_used=context_used,
                context_capacity=context_capacity,
                context_percent=(round(context_used / context_capacity * 100, 1)
                                 if context_used is not None and context_capacity else None),
                memory_mb=round(mx.get_active_memory() / (1024 * 1024), 1),
                memory_source="MLX active memory of the whole server process",
                requests_active=self.active_generations,
                requests_queued=self._gen_gate.snapshot()["waiting"],
                prefix_cache_mb=prefix_cache_mb,
                prefix_cache_entries=prefix_cache_entries,
                vision_cache_mb=vision_cache_mb,
                vision_cache_entries=vision_cache_entries,
            )
        except Exception as e:
            logging.warning(f"Failed to get MLX metrics: {e}")
            return ModelMetrics(requests_active=self.active_generations)

    def _snapshot_identity(self) -> tuple[Optional[str], dict[str, Optional[str]], Optional[int]]:
        """Derive fail-closed snapshot identity hashes and cache layer count for this loaded model."""
        from ..preset_snapshots import compute_checkpoint_identity

        model_path = str(self.config.get("model_path") or "")
        tinfo = getattr(self, "_template_info", None)
        tpl_body = (tinfo.chat_template or "") if tinfo is not None else ""
        identity = compute_checkpoint_identity(
            model_path or None,
            template_body=tpl_body or None,
            adapter_path=self.config.get("adapter_path"),
        )
        model_type = read_model_type(model_path) if model_path else None
        layer_count: Optional[int] = None
        lm = getattr(self.model, "language_model", self.model) if getattr(self, "model", None) is not None else None
        make_cache = getattr(lm, "make_cache", None)
        if callable(make_cache):
            try:
                caches = make_cache()
                if isinstance(caches, (list, tuple)) and caches:
                    layer_count = len(caches)
            except Exception:
                layer_count = None
        return model_type, identity, layer_count

    def export_prefix_snapshot(self, out_path: Path | str) -> Dict[str, Any]:
        """Export the most recently cached prefix entry to a `.safetensors` file."""
        with self.acquire_lease(op="export_prefix_snapshot"):
            if getattr(self, "model", None) is None or self._apc is None:
                raise KeyError("prefix snapshot export: model or prefix cache not initialized")
            from .common import b1_runner

            self._gen_gate.acquire()
            try:
                model_type, identity, _ = self._snapshot_identity()
                store = b1_runner.get_or_create_b1_cache(self._apc)
                if store is None:
                    raise KeyError("prefix snapshot export: CoW PrefixCacheStore unavailable")
                exported = store.export_snapshot(
                    out_path,
                    model_id=self.model_id,
                    model_type=model_type,
                    template_sha256=identity["template_sha256"],
                    config_sha256=identity["config_sha256"],
                    tokenizer_sha256=identity["tokenizer_sha256"],
                    adapter_sha256=identity["adapter_sha256"],
                )
                exported["backend"] = "cow_prefix"
                return exported
            finally:
                self._gen_gate.release()

    def warm_and_export_prefix_snapshot(
        self,
        out_path: Path | str,
        *,
        system_prompt: str,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        preset_id: Optional[str] = None,
        prompt_sha256: Optional[str] = None,
        abort_event: Optional[AbortEvent] = None,
    ) -> Dict[str, Any]:
        """Prefill ONLY a system-prompt prefix and export it as ``heylook_prefix_snapshot_v1``.

        Uses longest-common-token-prefix over two distinct probe user messages so
        the captured boundary matches EVERY real chat template (including templates
        that require a user message or fold system text into the first user turn).
        """
        with self.acquire_lease(op="warm_and_export_prefix_snapshot"):
            if getattr(self, "model", None) is None or self._apc is None:
                raise KeyError("prefix snapshot warm: model or APC store not initialized")
            if self.is_diffusion:
                raise ValueError("Prefix snapshots are not supported on diffusion checkpoints")
            from .common import b1_runner

            tok = self.get_tokenizer()
            if tok is None:
                raise ValueError("Tokenizer unavailable for prefix snapshot warmup")

            eff_depth = reasoning_effort if reasoning_effort is not None else self.config.get("reasoning_effort")
            eff_think = enable_thinking if enable_thinking is not None else self.config.get("enable_thinking")
            tinfo = getattr(self, "_template_info", None)
            depth_kw = _depth_kwargs({"reasoning_effort": eff_depth}, tinfo)

            from .common.vlm_inputs import (
                protect_messages_special_tokens,
                tokenize_protected_prompt,
            )

            def _render_ids(probe_user: str) -> list[int]:
                msgs = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": probe_user},
                ]
                safe_msgs, spans = protect_messages_special_tokens(msgs, tok)
                rendered = _apply_chat_template(
                    tok,
                    safe_msgs,
                    enable_thinking=eff_think,
                    depth=depth_kw,
                    continuing=False,
                    model_id=self.model_id,
                )
                return tokenize_protected_prompt(rendered, spans, tok)

            ids_a = _render_ids("__HEYLOOK_PREFIX_PROBE_ALPHA__")
            ids_b = _render_ids("__HEYLOOK_PREFIX_PROBE_BETA__")
            n_common = 0
            limit = min(len(ids_a), len(ids_b))
            while n_common < limit and ids_a[n_common] == ids_b[n_common]:
                n_common += 1
            prefix_ids = ids_a[:n_common]
            if len(prefix_ids) < 16:
                raise ValueError(
                    f"System prompt shared prefix is too short ({len(prefix_ids)} tokens; need at least 16)"
                )

            lm = self.model.language_model
            model_type, identity, _ = self._snapshot_identity()
            step_size = int(self.config.get("prefill_step_size") or 1024)

            extra_meta: Dict[str, Any] = {"snapshot_backend": "cow_prefix"}
            if preset_id is not None:
                extra_meta["preset_id"] = preset_id
            if prompt_sha256 is not None:
                extra_meta["prompt_sha256"] = prompt_sha256

            vlm_generation_stream = mlx_stream.generation_stream

            extra_hash = vlm_engine.semantic_hash({}, self.model, getattr(self, "processor", None))

            # Counted, not only gated: unload and router eviction wait on the
            # active count and gate waiters, never on the gate holder.
            with self.generation_active():
                self._gen_gate.acquire(
                    cancel_check=abort_event.is_set if abort_event is not None else None
                )
                try:
                    with mx.stream(vlm_generation_stream):
                        if not b1_runner.model_prefix_cache_supported(self.model):
                            raise ValueError("Prefix snapshot warm: model cache layout is unsupported by PrefixCacheStore")
                        caches = b1_runner._make_model_cache(lm)
                        get_embeds = getattr(self.model, "get_input_embeddings", None)
                        rope_deltas = None
                        if callable(get_embeds):
                            full_inp = mx.array([prefix_ids], dtype=mx.int32)
                            embed = get_embeds(full_inp, None)
                            gen_kwargs = (
                                {k: v for k, v in embed.to_dict().items() if v is not None}
                                if hasattr(embed, "to_dict")
                                else {}
                            )
                            full_embeds = gen_kwargs.pop("inputs_embeds", None)
                            rope_deltas = gen_kwargs.get("rope_deltas")
                        else:
                            full_embeds = None
                            gen_kwargs = {}
                        pos = 0
                        while pos < len(prefix_ids):
                            if abort_event is not None and abort_event.is_set():
                                raise GenerationCancelled("Prefix snapshot warm cancelled")
                            chunk = prefix_ids[pos : pos + step_size]
                            inp = mx.array([chunk], dtype=mx.int32)
                            if full_embeds is not None:
                                chunk_embeds = full_embeds[:, pos : pos + len(chunk), :]
                                step_kw = b1_runner._slice_prompt_kwargs(
                                    gen_kwargs, full_len=len(prefix_ids), start=pos, stop=pos + len(chunk)
                                ) if hasattr(b1_runner, "_slice_prompt_kwargs") else {}
                                lm(inputs=inp, inputs_embeds=chunk_embeds, cache=caches, **step_kw)
                            else:
                                lm(inputs=inp, cache=caches)
                            mx.eval([c.state for c in caches if hasattr(c, "state")])
                            pos += len(chunk)

                        store = b1_runner.get_or_create_b1_cache(self._apc)
                        if store is None:
                            raise KeyError("prefix snapshot warm: CoW PrefixCacheStore unavailable")
                        if not store.store(prefix_ids, caches, extra_hash=extra_hash, rope_deltas=rope_deltas):
                            raise ValueError("Prefix snapshot exceeded PrefixCacheStore memory budget")
                        exported = store.export_snapshot(
                            out_path,
                            token_ids=prefix_ids,
                            extra_hash=extra_hash,
                            model_id=self.model_id,
                            model_type=model_type,
                            template_sha256=identity["template_sha256"],
                            config_sha256=identity["config_sha256"],
                            tokenizer_sha256=identity["tokenizer_sha256"],
                            adapter_sha256=identity["adapter_sha256"],
                            extra_manifest=extra_meta,
                        )
                        exported["backend"] = "cow_prefix"
                        return exported
                finally:
                    self._gen_gate.release()

    def import_prefix_snapshot(self, snap_path: Path | str) -> Dict[str, Any]:
        """Load a ``heylook_prefix_snapshot_v1`` ``.safetensors`` file into live memory."""
        with self.acquire_lease(op="import_prefix_snapshot"):
            if getattr(self, "model", None) is None or self._apc is None:
                raise KeyError("prefix snapshot import: model or prefix cache not initialized")
            from .common import b1_runner

            model_type, identity, layer_count = self._snapshot_identity()
            vlm_generation_stream = mlx_stream.generation_stream

            # Counted, not only gated: unload and router eviction wait on the
            # active count and gate waiters, never on the gate holder.
            with self.generation_active():
                self._gen_gate.acquire()
                try:
                    with mx.stream(vlm_generation_stream):
                        store = b1_runner.get_or_create_b1_cache(self._apc)
                        if store is None:
                            raise KeyError("prefix snapshot import: CoW PrefixCacheStore unavailable")
                        _qsa_cls = None
                        if getattr(self.model, "_heylook_native_model", False):
                            from ..models._primitives.caches import get_qsa_kv_cache_class

                            _qsa_cls = get_qsa_kv_cache_class()
                        return store.import_snapshot(
                            snap_path,
                            expected_model_type=model_type,
                            expected_template_sha256=identity["template_sha256"],
                            expected_config_sha256=identity["config_sha256"],
                            expected_tokenizer_sha256=identity["tokenizer_sha256"],
                            expected_adapter_sha256=identity["adapter_sha256"],
                            expected_layer_count=layer_count,
                            qsa_cache_cls=_qsa_cls,
                        )
                finally:
                    self._gen_gate.release()

    def clear_cache(self) -> bool:
        """Clear this model's prompt reuse: a fresh, empty prefix cache store and an
        empty vision feature cache. (Until 2026-09-24 the vision features
        survived a clear, so a "cold" image check after one still skipped the
        vision tower.)"""
        if getattr(self, "active_generations", 0) > 0:
            logging.warning(f"Skipping clear_cache for {self.model_id}: generation active")
            return False
        try:
            with self.acquire_lease():
                gate = getattr(self, "_gen_gate", None)
                acquired = False
                if gate is not None:
                    if not gate.try_acquire():
                        logging.warning(f"Skipping clear_cache for {self.model_id}: generation gate busy")
                        return False
                    acquired = True
                try:
                    old_apc = self._apc
                    if old_apc is not None:
                        try:
                            old_apc.clear()
                        except Exception:
                            pass
                        if getattr(old_apc, "_heylook_pipeline_sync_wrapped", False):
                            from .common.mlx_pipeline import uninstall_rank0_apc_sync

                            uninstall_rank0_apc_sync(old_apc)
                        self._apc = vlm_engine.make_prefix_cache_store()
                        if getattr(self, "_pipeline_group", None) is not None:
                            from .common.mlx_pipeline import install_rank0_apc_sync, send_pipeline_reset_cache

                            send_pipeline_reset_cache(group=self._pipeline_group)
                            install_rank0_apc_sync(self._apc, group=self._pipeline_group)
                    self._prefix_snapshot_report = None
                    vision = self._strategies.get("vision")
                    if vision is not None:
                        vision._vision_cache.clear()
                    old_apc = None
                    gc.collect()
                    mx.clear_cache()
                    logging.info(f"Cleared prompt cache for {self.model_id}")
                    return True
                except Exception as e:
                    logging.warning(f"Failed to clear cache for {self.model_id}: {e}")
                    return False
                finally:
                    if acquired and gate is not None:
                        gate.release()
        except GenerationFailed:
            logging.warning(f"Skipping clear_cache for {self.model_id}: provider draining or unloaded")
            return False

    def unload(self, *, drain: bool = True):
        """Cleanup with cache clearing and performance logging.

        Waits for generation traffic to drain before releasing model
        resources -- ACTIVE generations (Metal command buffer crashes on
        teardown mid-decode) AND gate WAITERS: the active counter is
        decremented BEFORE gate.release() admits the next waiter, so an
        active-only wait can free weights exactly as a woken waiter starts
        generating. Living here (not in router call sites) means every
        teardown path -- LRU eviction, clear_cache, explicit unload, idle
        unload -- inherits the guarantee.

        The gate is process-global, so with multiple loaded models this
        also waits out OTHER models' traffic: accepted conservatism,
        bounded by the same 30s force-unload cap as before.
        """
        if not drain and getattr(sys, "meta_path", None) is None:
            self._keep_alive_registered = False
            return

        if getattr(self, "_keep_alive_registered", False):
            self._keep_alive_registered = False
            try:
                from .common.metal_keep_alive import get_process_metal_keep_alive

                get_process_metal_keep_alive().unregister_model(wait=bool(drain))
            except ImportError:
                if drain:
                    raise

        if not drain:
            # Called from __del__, which must not block: the loop below polls
            # for up to 30s on whatever thread the GC happened to fire on.
            #
            # Skipping it does NOT keep the model loaded. A destructor that
            # returns early retains nothing -- the weights are released as it
            # returns, whatever it decided (see BaseProvider.__del__). What
            # the skip actually avoids is the poll, and the engine teardown at
            # the tail of this method (`gc.collect()` + `mx.clear_cache()`),
            # neither of which belongs on an arbitrary GC thread while another
            # may be mid-decode.
            #
            # Only THIS provider's counter is read. `generation_queue_stats()`
            # reports the PROCESS-GLOBAL gate, so its waiters can belong
            # entirely to another model -- and a warning naming this model for
            # someone else's traffic sends the reader after a bug that is not
            # there.
            with self._active_lock:
                active = self._active_generations
            if active:
                logging.warning(
                    f"{self.model_id} was garbage-collected with {active} active "
                    "generation(s). Its weights are released either way -- a "
                    "destructor cannot hold them -- so this is a dropped reference "
                    "or a leaked counter to go and find, not a teardown to tune."
                )
                return

        # Guard against __del__ on a partially initialized or __new__ instance.
        self._ensure_lifecycle()
        logging.info(f"Unloading MLX model: {self.model_id}")

        # Transition to draining immediately so no new caller can enter
        # generation/warmup/render/export behind us; when drain=True wait for
        # all lease holders, active generations, and gate waiters to clear.
        max_wait = 30.0
        if drain:
            drained = self.begin_drain(
                timeout=max_wait,
                extra_busy_check=lambda: bool(
                    (self.generation_queue_stats() or {}).get("active", 0)
                    or (self.generation_queue_stats() or {}).get("waiting", 0)
                ),
            )
            if not drained:
                stats = self.generation_queue_stats() or {}
                logging.warning(
                    f"Force unloading {self.model_id} after {max_wait:.0f}s "
                    f"with {self.active_generations} active / {stats.get('waiting', 0)} waiting generation(s)"
                )
        else:
            self.begin_drain(timeout=0.0)

        # Clear vision feature cache before dropping strategy references
        vision_strategy = self._strategies.get('vision')
        if vision_strategy is not None and hasattr(vision_strategy, '_vision_cache'):
            cache = vision_strategy._vision_cache
            if cache is not None:
                stats = cache.stats()
                if stats["hits"] + stats["misses"] > 0:
                    logging.info(
                        f"Vision feature cache stats: {stats['hits']} hits, "
                        f"{stats['misses']} misses, {stats['hit_rate']:.0%} hit rate"
                    )
                cache.clear()

        # Clear caches
        self._strategies.clear()
        old_apc = self._apc
        if old_apc is not None:
            try:
                old_apc.clear()
            except Exception:
                pass
            if getattr(old_apc, "_heylook_pipeline_sync_wrapped", False):
                try:
                    from .common.mlx_pipeline import uninstall_rank0_apc_sync

                    uninstall_rank0_apc_sync(old_apc)
                except Exception:
                    pass
        self._apc = None
        if self._draft is not None:
            try:
                from .common import dflash_runtime

                dflash_runtime.detach_drafter_target_refs(self._draft)
            except Exception:
                pass
        self._draft = None
        self._prefix_snapshot_report = None

        if drain and getattr(self, "_pipeline_group", None) is not None:
            try:
                from .common.mlx_pipeline import send_pipeline_unload

                send_pipeline_unload(group=self._pipeline_group)
            except Exception as exc:
                logging.debug(f"Pipeline unload notification skipped: {exc}")
            self._pipeline_group = None

        # Clean up models
        if hasattr(self, 'model'):
            lm_ref = getattr(self.model, "language_model", self.model)
            if lm_ref is not None:
                for attr in ("_heylook_coordinated_call", "_heylook_verify_dflash"):
                    if hasattr(lm_ref, attr):
                        try:
                            delattr(lm_ref, attr)
                        except Exception:
                            pass
            del self.model
        if hasattr(self, 'processor'):
            del self.processor

        if not drain:
            self.mark_unloaded()
            return

        gc.collect()
        gate = getattr(self, "_gen_gate", None)
        if gate is None:
            mx.clear_cache()
        elif gate.try_acquire():
            try:
                mx.clear_cache()
            finally:
                gate.release()
        else:
            logging.debug(
                f"Skipping mx.clear_cache() on unload of {self.model_id}: global generation gate busy"
            )
        self.mark_unloaded()
