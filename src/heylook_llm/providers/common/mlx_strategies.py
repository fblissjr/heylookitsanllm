# src/heylook_llm/providers/common/mlx_strategies.py
"""Generation strategies for MLX models: text and vision/video VLM.

Extracted from ``mlx_provider.py`` so request orchestration, prompt rendering,
and engine invocation live separately from provider lifecycle and loading.
"""
from __future__ import annotations

import logging
from typing import Any, Generator, List, Tuple

import mlx.core as mx
from PIL import Image

from ...config import ChatRequest
from ..abort import AbortEvent
from ..base import InvalidGenerationRequest
from . import vlm_engine
from .batch_vision import BatchVisionProcessor
from .fast_sampling import build_xtc_protected_mask
from .samplers import build as build_sampler
from .vision_feature_cache import VisionFeatureCache, per_image_content_keys
from .vision_resize import image_budget_processor_kwargs
from .vlm_inputs import (
    _append_thinking_resume,
    _apply_chat_template,
    _depth_kwargs,
    _end_thinking_criteria,
    _resolve_enable_thinking,
    _thinking_budget_criteria,
    _thinking_prefix,
    _thinking_resume,
    continue_from_generation_prompt,
    thinking_for_template,
    vlm_apply_chat_template,
    vlm_prepare_inputs,
)

__all__ = [
    "UnifiedTextStrategy",
    "VLMVisionStrategy",
]


def _resolve_vlm_prepare_inputs():
    """Honor monkeypatches on ``mlx_provider.vlm_prepare_inputs`` in tests."""
    import sys

    mod = sys.modules.get("heylook_llm.providers.mlx_provider")
    if mod is not None:
        fn = getattr(mod, "vlm_prepare_inputs", None)
        if callable(fn) and fn is not vlm_prepare_inputs:
            return fn
    return vlm_prepare_inputs


def _build_sampler_for_model(effective_request: dict, model, processor):
    xtc_prob = float(effective_request.get("xtc_probability") or 0.0)
    xtc_thr = effective_request.get("xtc_threshold")
    protected_mask = None
    if xtc_prob > 0.0 and (xtc_thr is None or float(xtc_thr) <= 0.5):
        lm = getattr(model, "language_model", model)
        cfg = getattr(lm, "config", None) or getattr(model, "config", None)
        vocab = getattr(cfg, "vocab_size", None)
        if isinstance(vocab, int) and vocab > 0:
            protected_mask = build_xtc_protected_mask(processor, model, vocab)
    return build_sampler(effective_request, protected_mask=protected_mask)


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
    image_budget_kwargs: dict | None = None,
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
        from .vlm_inputs import content_for_template

        sys_content = content_for_template(content)
        sig = (
            tuple((b.get("type"), b.get("text")) for b in sys_content)
            if isinstance(sys_content, list)
            else sys_content
        )
        ck = (sig, system_image_keys, key)
    else:
        sys_content = content if isinstance(content, str) else " ".join(
            getattr(p, "text", "") for p in content if getattr(p, "type", None) == "text"
        )
        ck = (sys_content, key)
    if ck not in cache:
        from .vlm_inputs import system_prefix_tokens

        prep_fn = _resolve_vlm_prepare_inputs()

        def tokenize(prompt):
            if not isinstance(prompt, str):
                return list(prompt)
            tokenizer = getattr(processor, "tokenizer", processor)
            if system_images:
                inp = prep_fn(
                    processor,
                    images=system_images,
                    prompts=prompt,
                    image_token_index=image_token_index,
                    **(image_budget_kwargs or {}),
                )
                if protected_spans:
                    from .vlm_inputs import splice_protected_vlm_inputs

                    inp = splice_protected_vlm_inputs(inp, protected_spans, tokenizer)
                ids = inp["input_ids"]
            elif protected_spans:
                from .vlm_inputs import tokenize_protected_prompt

                return tokenize_protected_prompt(prompt, protected_spans, tokenizer)
            else:
                ids = prep_fn(processor, prompts=prompt)["input_ids"]
            return ids.reshape(-1).tolist()

        try:
            cache[ck] = system_prefix_tokens(sys_content, render, tokenize)
        except Exception as e:  # noqa: BLE001 - a template that refuses the probe shape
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
    image_budget_kwargs: dict | None = None,
    protected_spans: dict[str, str] | None = None,
) -> list[list[int]]:
    """Extra APC checkpoint right after leading image blocks on the first user
    turn (e.g. hoisted ``system_media`` on vision models without native
    ``system_media``)."""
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
        from .vlm_inputs import leading_user_image_prefix_tokens

        prep_fn = _resolve_vlm_prepare_inputs()

        def tokenize(prompt):
            if not isinstance(prompt, str):
                return list(prompt)
            inp = prep_fn(
                processor,
                images=lead_images,
                prompts=prompt,
                image_token_index=image_token_index,
                **(image_budget_kwargs or {}),
            )
            if protected_spans:
                from .vlm_inputs import splice_protected_vlm_inputs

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


def _common_vlm_engine_kwargs(
    *,
    owner,
    request: ChatRequest,
    effective_request: dict,
    model_id,
    template_info,
    tokenizer,
    sampler,
    processors,
    abort_event,
) -> dict:
    """Shared ``vlm_engine.generate`` kwargs for text and vision AR strategies."""
    return {
        "apc_manager": getattr(owner, "_apc", None),
        "sampler": sampler,
        "processors": processors,
        "stop_tokens": getattr(owner, "_stop_tokens", ()),
        "max_tokens": effective_request["max_tokens"],
        "greedy": float(effective_request.get("temperature") or 0.0) == 0.0,
        "abort_event": abort_event,
        "continuing": request.is_continuation(),
        "prefill_step_size": effective_request.get("prefill_step_size"),
        "model_id": model_id,
        "detokenizer": (
            owner.streaming_detokenizer(request.is_continuation())
            if owner is not None
            else None
        ),
        "thinking_budget": _thinking_budget_criteria(
            request, effective_request, template_info, tokenizer
        ),
        "end_thinking_criteria": _end_thinking_criteria(
            request, effective_request, template_info, tokenizer
        ),
        "draft": getattr(owner, "_draft", None),
        "draft_block_size": effective_request.get("draft_block_size"),
        "draft_max_context": effective_request.get("draft_max_context"),
        "layer_contrast": effective_request.get("layer_contrast"),
        "template_info": template_info,
        "thinking_enabled": _resolve_enable_thinking(effective_request),
        "resumes_thinking": request.starts_with_thinking_injection(),
        "post_tool_response": bool(request.messages and request.messages[-1].role == "tool"),
        "cache_prompt": request.cache_prompt,
    }


class UnifiedTextStrategy:
    """Every text request, on every MLX model (text-only and vision models
    alike): render the prompt (template path by ``is_vlm``, thinking,
    continuation shapes), tokenize with ``vlm_prepare_inputs``, and run it
    through ``vlm_engine`` (plan W10)."""

    def __init__(
        self,
        model_id=None,
        model_config=None,
        is_vlm=False,
        template_info=None,
        context_length=None,
        owner=None,
    ):
        self.owner = owner
        self.context_length = context_length
        self.model_id = model_id
        self.model_config = model_config or {}
        self.is_vlm = is_vlm
        self.template_info = template_info
        self._system_prefixes: dict = {}

    def build_prompt(self, request: ChatRequest, effective_request: dict, model, processor):
        """The templated prompt for ``request`` (shared by generation and prompt preview)."""
        from ...tool_calling import prepare_tool_choice_policy

        tokenizer = getattr(processor, "tokenizer", processor)
        resume = _thinking_resume(request)
        prefix = _thinking_prefix(request)
        if resume is not None and prefix is not None:
            raise InvalidGenerationRequest(
                "`thinking.prefix` cannot be combined with a trailing assistant continuation."
            )
        thinking_inject = resume if resume is not None else prefix
        source = request.messages[:-1] if resume is not None else request.messages
        messages_for_template = self._prepare_messages(source)
        messages_for_template, active_tools = prepare_tool_choice_policy(
            messages_for_template, request.tools, request.tool_choice
        )
        if request.warm_only:
            from .vlm_inputs import render_warm_prompt

            if prefix is not None:
                if request.open_final_user_turn:
                    raise InvalidGenerationRequest(
                        "`thinking.prefix` cannot be combined with `open_final_user_turn=true`."
                    )
                if not messages_for_template or messages_for_template[-1].get("role") != "user":
                    raise InvalidGenerationRequest(
                        "`thinking.prefix` on /v1/cache/warm requires `messages` to end with a `user` message."
                    )
                return self._render_template(
                    messages_for_template, tokenizer, processor, model, effective_request,
                    continuing=False,
                    resume_thinking=prefix,
                    tools=active_tools,
                )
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
        return self._render_template(
            messages_for_template, tokenizer, processor, model, effective_request,
            continuing=request.is_continuation() and resume is None,
            resume_thinking=thinking_inject,
            tools=active_tools,
        )

    def render_prompt(self, request: ChatRequest, effective_request: dict, model, processor) -> str:
        """``build_prompt`` as the exact STRING the model sees (special tokens included)."""
        prompt = self.build_prompt(request, effective_request, model, processor)
        if isinstance(prompt, str):
            return prompt
        tokenizer = getattr(processor, "tokenizer", processor)
        return tokenizer.decode(prompt, skip_special_tokens=False)

    def generate(
        self,
        request: ChatRequest,
        effective_request: dict,
        model,
        processor,
        abort_event: AbortEvent | None = None,
    ) -> Generator:
        tokenizer = getattr(processor, "tokenizer", processor)
        from .vlm_inputs import (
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

        prep_fn = _resolve_vlm_prepare_inputs()
        prompt = self.build_prompt(eff_req, effective_request, model, processor)
        if isinstance(prompt, str):
            if protected_spans:
                tok_ids = tokenize_protected_prompt(prompt, protected_spans, tokenizer)
                raw = {"input_ids": mx.array([tok_ids])}
            else:
                raw = prep_fn(processor, prompts=prompt)
        else:
            raw = {"input_ids": mx.array([list(prompt)])}
        input_ids = raw["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
            raw = {**raw, "input_ids": input_ids}
        sampler, processors = _build_sampler_for_model(effective_request, model, processor)
        shared = _system_prefixes(
            self._system_prefixes,
            eff_req,
            (_resolve_enable_thinking(effective_request), effective_request.get("reasoning_effort")),
            lambda msgs: self._render_template(msgs, tokenizer, processor, model, effective_request),
            processor,
            protected_spans=protected_spans,
        )
        if not request.warm_only and not request.is_continuation():
            from ...tool_calling import prepare_tool_choice_policy
            from .turn_checkpoints import next_turn_checkpoint_positions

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
                return prep_fn(processor, prompts=rendered)["input_ids"].reshape(-1).tolist()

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
            model=model,
            processor=processor,
            input_ids=input_ids,
            raw_inputs=raw,
            shared_prefixes=shared,
            context_length=self.context_length,
            **_common_vlm_engine_kwargs(
                owner=self.owner,
                request=request,
                effective_request=effective_request,
                model_id=self.model_id,
                template_info=self.template_info,
                tokenizer=tokenizer,
                sampler=sampler,
                processors=processors,
                abort_event=abort_event,
            ),
        )

    def generate_branches(
        self,
        request: ChatRequest,
        effective_request: dict,
        arms,
        model,
        processor,
        abort_event: AbortEvent | None = None,
    ) -> Generator:
        from . import branch_runner
        from .vlm_inputs import protect_messages_special_tokens, tokenize_protected_prompt

        tokenizer = getattr(processor, "tokenizer", processor)
        safe_messages, protected_spans = protect_messages_special_tokens(
            request.messages, tokenizer
        )
        eff_req = (
            request.model_copy(update={"messages": safe_messages})
            if protected_spans
            else request
        )
        prep_fn = _resolve_vlm_prepare_inputs()
        prompt = self.build_prompt(eff_req, effective_request, model, processor)
        if isinstance(prompt, str):
            if protected_spans:
                tok_ids = tokenize_protected_prompt(prompt, protected_spans, tokenizer)
                raw = {"input_ids": mx.array([tok_ids])}
            else:
                raw = prep_fn(processor, prompts=prompt)
        else:
            raw = {"input_ids": mx.array([list(prompt)])}
        input_ids = raw["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
            raw = {**raw, "input_ids": input_ids}
        shared = _system_prefixes(
            self._system_prefixes,
            eff_req,
            (_resolve_enable_thinking(effective_request), effective_request.get("reasoning_effort")),
            lambda msgs: self._render_template(msgs, tokenizer, processor, model, effective_request),
            processor,
            protected_spans=protected_spans,
        )
        continuing = request.is_continuation()
        resume = _thinking_resume(request)
        prefix = _thinking_prefix(request)
        yield from branch_runner.generate_branches(
            model=model,
            processor=processor,
            apc_manager=getattr(self.owner, "_apc", None),
            input_ids=input_ids,
            raw_inputs=raw,
            arms=arms,
            detokenizer_factory=lambda: self.owner.streaming_detokenizer(continuing),
            stop_tokens=getattr(self.owner, "_stop_tokens", ()),
            abort_event=abort_event,
            context_length=self.context_length,
            prefill_step_size=effective_request.get("prefill_step_size"),
            model_id=self.model_id,
            shared_prefixes=shared,
            template_info=self.template_info,
            resumes_thinking=resume is not None or prefix is not None,
            continuing=continuing,
            cache_prompt=request.cache_prompt,
        )

    def _prepare_messages(self, messages) -> list[dict]:
        """Prepare messages for template application. Shared for both paths."""
        from ...tool_calling import normalize_tool_calls_for_jinja

        messages_for_template = []
        for msg in messages:
            msg_dict = msg.model_dump(exclude_none=True)
            if isinstance(msg_dict.get("content"), list):
                text_parts = [
                    part["text"] for part in msg_dict["content"] if part.get("type") == "text"
                ]
                msg_dict["content"] = " ".join(text_parts)
            if msg_dict.get("tool_calls"):
                msg_dict["tool_calls"] = normalize_tool_calls_for_jinja(msg_dict["tool_calls"])
            msg_dict = thinking_for_template(msg_dict, self.template_info)
            messages_for_template.append(msg_dict)
        return messages_for_template

    def _render_template(
        self,
        messages,
        tokenizer,
        processor,
        model,
        effective_request,
        continuing: bool = False,
        resume_thinking: str | None = None,
        tools=None,
    ):
        enable_thinking = _resolve_enable_thinking(effective_request)
        if resume_thinking is not None:
            enable_thinking = True
        depth = _depth_kwargs(effective_request, self.template_info)
        preserve_thinking = effective_request.get("preserve_thinking")

        def render(msgs, cont):
            if self.is_vlm:
                return vlm_apply_chat_template(
                    processor, model.config, msgs, num_images=0,
                    enable_thinking=enable_thinking,
                    depth=depth,
                    preserve_thinking=preserve_thinking,
                    continue_final_message=cont, model_id=self.model_id,
                    tools=tools,
                )
            return _apply_chat_template(
                tokenizer, msgs, enable_thinking=enable_thinking,
                depth=depth, preserve_thinking=preserve_thinking, continuing=cont,
                model_id=self.model_id, tools=tools,
            )

        prompt = render(messages, continuing)
        if continuing:
            prompt = continue_from_generation_prompt(
                prompt, messages, lambda msgs: render(msgs, False)
            )

        if resume_thinking is not None:
            if not isinstance(prompt, str):
                raise InvalidGenerationRequest(
                    "Cannot resume inside the thinking block: this model's "
                    "template stack returns tokens, not text."
                )
            prompt = _append_thinking_resume(prompt, resume_thinking, self.template_info)
        return prompt


class VLMVisionStrategy:
    """Strategy for VLM requests with images and/or videos."""

    def __init__(
        self,
        model_config=None,
        template_info=None,
        model_id=None,
        context_length=None,
        owner=None,
    ):
        self.owner = owner
        self.model_config = model_config or {}
        self.template_info = template_info
        self.model_id = model_id
        self.context_length = context_length
        self._batch_vision_processor = None
        self._vision_cache = VisionFeatureCache(max_entries=20)
        self._system_prefixes: dict = {}

    def generate(
        self,
        request: ChatRequest,
        effective_request: dict,
        model,
        processor,
        abort_event: AbortEvent | None = None,
    ) -> Generator:
        sampler, processors = _build_sampler_for_model(effective_request, model, processor)
        mx.reset_peak_memory()

        if self._batch_vision_processor is None:
            self._batch_vision_processor = BatchVisionProcessor(max_workers=4)

        resume = _thinking_resume(request)
        prefix = _thinking_prefix(request)
        if resume is not None and prefix is not None:
            raise InvalidGenerationRequest(
                "`thinking.prefix` cannot be combined with a trailing assistant continuation."
            )
        if request.warm_only and prefix is not None:
            if request.open_final_user_turn:
                raise InvalidGenerationRequest(
                    "`thinking.prefix` cannot be combined with `open_final_user_turn=true`."
                )
            if not request.messages or request.messages[-1].role != "user":
                raise InvalidGenerationRequest(
                    "`thinking.prefix` on /v1/cache/warm requires `messages` to end with a `user` message."
                )
        thinking_inject = resume if resume is not None else prefix
        depth = _depth_kwargs(effective_request, self.template_info)
        tokenizer = getattr(processor, "tokenizer", processor)
        from .vlm_inputs import (
            extract_video_parts,
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )
        from .video_input import extract_video_parts, prepare_video_inputs

        raw_source_messages = request.messages[:-1] if resume is not None else request.messages
        source_messages, protected_spans = protect_messages_special_tokens(
            raw_source_messages, tokenizer
        )
        preserve_thinking = effective_request.get("preserve_thinking")
        images, formatted_prompt, _, _ = self._prepare_vlm_inputs_parallel(
            source_messages,
            processor,
            model.config,
            enable_thinking=True if thinking_inject is not None else _resolve_enable_thinking(effective_request),
            depth=depth,
            preserve_thinking=preserve_thinking,
            continue_final_message=request.is_continuation() and resume is None,
            tools=request.tools,
            tool_choice=request.tool_choice,
            warm_only=request.warm_only and prefix is None,
            open_final_user_turn=request.open_final_user_turn,
        )
        if thinking_inject is not None:
            formatted_prompt = _append_thinking_resume(formatted_prompt, thinking_inject, self.template_info)

        video_parts = extract_video_parts(source_messages)
        num_images = len(images) if images else 0
        num_videos = len(video_parts)
        model_type = getattr(model.config, "model_type", "unknown")
        if num_videos:
            logging.info(
                f"[VLM VISION] Processing {num_images} image(s), {num_videos} video(s) | Model: {model_type}"
            )
        else:
            logging.info(f"[VLM VISION] Processing {num_images} image(s) | Model: {model_type}")

        prep_fn = _resolve_vlm_prepare_inputs()
        image_token_index = getattr(model.config, "image_token_index", None)
        image_max_tokens = effective_request.get("image_max_tokens")
        if image_max_tokens is None:
            image_max_tokens = self.model_config.get("image_max_tokens")
        budget_kwargs = image_budget_processor_kwargs(processor, image_max_tokens)
        per_video_keys: list[str] = []
        with prepare_video_inputs(video_parts, self._batch_vision_processor) as prepared_videos:
            prep_kwargs: dict = {
                "images": images if images else None,
                "prompts": formatted_prompt,
                "image_token_index": image_token_index,
                **budget_kwargs,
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
                inputs = prep_fn(processor, **prep_kwargs)
                if protected_spans:
                    inputs = splice_protected_vlm_inputs(inputs, protected_spans, tokenizer)

        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        pixel_values_videos = inputs.get("pixel_values_videos")
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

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
                f"conversation, remove an image, or send a smaller one."
            )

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
            self._system_prefixes,
            eff_prefix_req,
            (enable_thinking, reasoning_effort, image_max_tokens),
            lambda msgs: vlm_apply_chat_template(
                processor, model.config, msgs, num_images=n_sys_images,
                enable_thinking=enable_thinking, depth=depth,
                model_id=self.model_id,
            ),
            processor,
            system_images=sys_images,
            system_image_keys=sys_img_keys,
            image_token_index=image_token_index,
            image_budget_kwargs=budget_kwargs,
            protected_spans=protected_spans,
        )
        if not n_sys_images and images:
            shared = shared + _leading_user_image_prefixes(
                self._system_prefixes,
                eff_prefix_req,
                (enable_thinking, reasoning_effort, image_max_tokens),
                lambda msgs, n_img: vlm_apply_chat_template(
                    processor, model.config, msgs, num_images=n_img,
                    enable_thinking=enable_thinking, depth=depth,
                    model_id=self.model_id,
                ),
                processor,
                images=images,
                image_keys=tuple(embed_extras.get("_per_image_keys", ())),
                image_token_index=image_token_index,
                image_budget_kwargs=budget_kwargs,
                protected_spans=protected_spans,
            )
        if (
            not request.warm_only
            and not request.is_continuation()
            and isinstance(formatted_prompt, str)
            and formatted_prompt
        ):
            from .turn_checkpoints import next_turn_checkpoint_positions_from_suffix
            from .vlm_inputs import build_vlm_template_messages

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
                    preserve_thinking=preserve_thinking,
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
            model=model,
            processor=processor,
            input_ids=input_ids,
            raw_inputs=raw,
            embed_extras=embed_extras,
            shared_prefixes=shared,
            reset_peak=False,
            **_common_vlm_engine_kwargs(
                owner=self.owner,
                request=request,
                effective_request=effective_request,
                model_id=self.model_id,
                template_info=self.template_info,
                tokenizer=tokenizer,
                sampler=sampler,
                processors=processors,
                abort_event=abort_event,
            ),
        )

    def generate_branches(
        self,
        request: ChatRequest,
        effective_request: dict,
        arms,
        model,
        processor,
        abort_event: AbortEvent | None = None,
    ) -> Generator:
        from . import branch_runner
        from .video_input import extract_video_parts, prepare_video_inputs
        from .vlm_inputs import (
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )

        tokenizer = getattr(processor, "tokenizer", processor)
        depth = _depth_kwargs(effective_request, self.template_info)
        resume = _thinking_resume(request)
        prefix = _thinking_prefix(request)
        thinking_inject = resume if resume is not None else prefix
        raw_source_messages = request.messages[:-1] if resume is not None else request.messages
        source_messages, protected_spans = protect_messages_special_tokens(
            raw_source_messages, tokenizer
        )
        preserve_thinking = effective_request.get("preserve_thinking")
        images, formatted_prompt, _, _ = self._prepare_vlm_inputs_parallel(
            source_messages,
            processor,
            model.config,
            enable_thinking=True if thinking_inject is not None else _resolve_enable_thinking(effective_request),
            depth=depth,
            preserve_thinking=preserve_thinking,
            continue_final_message=request.is_continuation() and resume is None,
            tools=request.tools,
            tool_choice=request.tool_choice,
            warm_only=False,
            open_final_user_turn=False,
        )
        if thinking_inject is not None:
            formatted_prompt = _append_thinking_resume(formatted_prompt, thinking_inject, self.template_info)

        video_parts = extract_video_parts(source_messages)
        prep_fn = _resolve_vlm_prepare_inputs()
        image_token_index = getattr(model.config, "image_token_index", None)
        image_max_tokens = effective_request.get("image_max_tokens")
        if image_max_tokens is None:
            image_max_tokens = self.model_config.get("image_max_tokens")
        budget_kwargs = image_budget_processor_kwargs(processor, image_max_tokens)
        per_video_keys: list[str] = []
        with prepare_video_inputs(video_parts, self._batch_vision_processor) as prepared_videos:
            prep_kwargs: dict = {
                "images": images if images else None,
                "prompts": formatted_prompt,
                "image_token_index": image_token_index,
                **budget_kwargs,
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
                inputs = prep_fn(processor, **prep_kwargs)
                if protected_spans:
                    inputs = splice_protected_vlm_inputs(inputs, protected_spans, tokenizer)

        input_ids = inputs["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        pixel_values = inputs.get("pixel_values")
        pixel_values_videos = inputs.get("pixel_values_videos")
        embed_extras: dict = {}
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
        raw = {**inputs, "input_ids": input_ids}
        continuing = request.is_continuation()
        yield from branch_runner.generate_branches(
            model=model,
            processor=processor,
            apc_manager=getattr(self.owner, "_apc", None),
            input_ids=input_ids,
            raw_inputs=raw,
            arms=arms,
            detokenizer_factory=lambda: self.owner.streaming_detokenizer(continuing),
            stop_tokens=getattr(self.owner, "_stop_tokens", ()),
            embed_extras=embed_extras,
            abort_event=abort_event,
            context_length=self.context_length,
            prefill_step_size=effective_request.get("prefill_step_size"),
            model_id=self.model_id,
            template_info=self.template_info,
            resumes_thinking=thinking_inject is not None,
            continuing=continuing,
            cache_prompt=request.cache_prompt,
        )

    def _prepare_vlm_inputs_parallel(
        self,
        messages: List,
        processor,
        config,
        enable_thinking=None,
        depth=None,
        preserve_thinking=None,
        continue_final_message: bool = False,
        tools=None,
        tool_choice=None,
        warm_only: bool = False,
        open_final_user_turn: bool = False,
    ) -> Tuple[List[Image.Image], str, bool, List[str]]:
        from .vlm_inputs import prepare_vlm_inputs_parallel

        return prepare_vlm_inputs_parallel(
            messages,
            processor,
            config,
            self._batch_vision_processor,
            vlm_apply_chat_template,
            enable_thinking=enable_thinking,
            depth=depth,
            preserve_thinking=preserve_thinking,
            template_info=self.template_info,
            continue_final_message=continue_final_message,
            tools=tools,
            tool_choice=tool_choice,
            warm_only=warm_only,
            open_final_user_turn=open_final_user_turn,
        )


def apply_mlx_model_defaults_with_sampling(
    provider: Any, request: ChatRequest
) -> tuple[dict, Any]:
    """Resolve effective request config + ``SamplingReport`` for MLX."""
    from ...config import MLX_RUNTIME_DEFAULT_FIELDS
    from ...samplers import (
        drop_sampling_key,
        load_vendor_sampling,
        resolve_effective_sampling_trace,
    )
    from ..base import SamplingReport
    from .template_info import (
        mlx_supports_thinking_budget,
        template_thinking_controls,
        thinking_budget_close_sequence,
    )

    if provider._vendor_sampling is None:
        provider._vendor_sampling = load_vendor_sampling(provider.config.get("model_path", ""))

    tinfo = getattr(provider, "_template_info", None)
    tinfo_tmpl = getattr(tinfo, "chat_template", None)
    has_channel_close = thinking_budget_close_sequence(tinfo) is not None
    thinking_budget_capable = (
        bool((provider.thinking_capable or has_channel_close) and mlx_supports_thinking_budget(tinfo))
        if tinfo_tmpl
        else None
    )
    trace = resolve_effective_sampling_trace(
        request,
        provider.config,
        vendor=provider._vendor_sampling,
        thinking_capable=provider.thinking_capable,
        thinking=template_thinking_controls(tinfo_tmpl),
        thinking_budget_capable=thinking_budget_capable,
    )
    merged_config = dict(trace.values)
    sampling_values = dict(trace.values)
    sampling_sources = dict(trace.sources)
    dropped = list(trace.dropped)

    for key in MLX_RUNTIME_DEFAULT_FIELDS:
        if key not in merged_config and key in provider.config:
            merged_config[key] = provider.config[key]

    if request.warm_only:
        merged_config["max_tokens"] = 0
        sampling_values["max_tokens"] = 0
        sampling_sources["max_tokens"] = "request"

    effort_lower = str(merged_config.get("reasoning_effort") or "").strip().lower()
    thinking_on = (
        bool(merged_config.get("enable_thinking"))
        or request.starts_with_thinking_injection()
        or (
            has_channel_close
            and merged_config.get("enable_thinking") is not False
            and effort_lower not in ("none", "off", "disabled")
        )
    )
    if "thinking_budget_tokens" in sampling_values:
        reason = (
            "unsupported_capability"
            if thinking_budget_capable is False
            else ("thinking_disabled" if not thinking_on else None)
        )
        if reason is not None:
            drop_sampling_key(
                sampling_values, sampling_sources, dropped, "thinking_budget_tokens", reason
            )
    if (
        "thinking_loop_guard" in sampling_values
        and merged_config.get("thinking_loop_guard") in ("standard", "strict")
    ):
        reason = (
            "unsupported_capability"
            if thinking_budget_capable is False
            else ("thinking_disabled" if not thinking_on else None)
        )
        if reason is not None:
            drop_sampling_key(
                sampling_values, sampling_sources, dropped, "thinking_loop_guard", reason
            )

    return merged_config, SamplingReport(
        values=sampling_values, sources=sampling_sources, dropped=tuple(dropped)
    )


def validate_mlx_request_capabilities(
    provider: Any,
    request: ChatRequest,
    effective_request: dict,
    sampling_report: Any,
) -> tuple[bool, bool, Any]:
    """Pre-generation admission checks for media roles, tools, and decoding flags."""
    from ...samplers import drop_sampling_key
    from ...tool_calling import validate_tool_choice, validate_tools_request
    from ..base import InvalidGenerationRequest, SamplingReport
    from .layer_cd import model_supports_layer_contrast
    from .template_info import mlx_supports_thinking_budget, thinking_resume_opener
    from .vlm_inputs import (
        _has_audio_parts,
        _has_video_parts,
        _non_user_image_roles,
        _non_user_video_roles,
    )

    has_images = provider._detect_images_optimized(request.messages)
    has_videos = _has_video_parts(request.messages)
    if not provider.is_vlm and has_images:
        raise InvalidGenerationRequest(
            f"Model '{provider.model_id}' is text-only and cannot process images. "
            f"Please use a vision model for image inputs."
        )
    if has_videos and not provider._serves_video():
        raise InvalidGenerationRequest(
            f"Model '{provider.model_id}' does not support video inputs on /v1/messages "
            f"(requires a video-capable MLX VLM whose processor exposes video_processor; "
            f"check `capabilities` for `video` or `engine.vision.supports_video`)."
        )
    if has_videos:
        non_user_video_roles = _non_user_video_roles(request.messages)
        if non_user_video_roles:
            raise InvalidGenerationRequest(
                f"Model '{provider.model_id}' only supports video inputs on `user` messages "
                f"(got video on {', '.join(sorted(set(non_user_video_roles)))})."
            )
    if _has_audio_parts(request.messages):
        raise InvalidGenerationRequest(
            f"Model '{provider.model_id}' is served by the MLX provider, "
            f"which does not support audio input (audio towers are "
            f"skipped at load). Use a gguf model for audio."
        )
    non_user_image_roles = _non_user_image_roles(
        request.messages, allow_system=provider._supports_system_media()
    )
    if non_user_image_roles:
        if set(non_user_image_roles) == {"system"}:
            raise InvalidGenerationRequest(
                f"Model '{provider.model_id}' does not support media in system prompts: "
                f"its chat template does not render image blocks in `system` turns "
                f"(check `capabilities` for `system_media` or "
                f"`engine.vision.supports_system_media`)."
            )
        raise InvalidGenerationRequest(
            f"Model '{provider.model_id}' is served by the MLX provider, "
            f"which cannot place an image on a "
            f"{', '.join(sorted(set(non_user_image_roles)))} message "
            f"(the image would be silently moved to the latest user message). "
            f"Use a gguf model or place the image on a user turn."
        )
    if request.tools or request.tool_choice is not None:
        if request.tools and getattr(provider, "_tool_parser_name", None):
            validate_tool_choice(request.tools, request.tool_choice)
        else:
            validate_tools_request(
                provider.model_id,
                provider.loaded_chat_template,
                request.tools,
                request.tool_choice,
            )

    s_vals = dict(sampling_report.values)
    s_srcs = dict(sampling_report.sources)
    s_drop = list(sampling_report.dropped)

    for key, supported, err_detail in (
        (
            "layer_contrast",
            model_supports_layer_contrast(provider.model),
            "layer_contrast decoding (requires a supported MLX transformer with layer capture)",
        ),
    ):
        val = effective_request.get(key)
        if val is not None and float(val) > 0.0 and not supported:
            req_val = getattr(request, key, None)
            if req_val is not None and float(req_val) > 0.0:
                raise InvalidGenerationRequest(
                    f"Model '{provider.model_id}' does not support {err_detail}."
                )
            logging.warning(
                "stored %s=%s ignored on unsupported model '%s'", key, val, provider.model_id
            )
            effective_request.pop(key, None)
            drop_sampling_key(s_vals, s_srcs, s_drop, key, "unsupported_capability")

    loop_guard = effective_request.get("thinking_loop_guard")
    if loop_guard in ("standard", "strict"):
        markers_ok = mlx_supports_thinking_budget(provider._template_info)
        if not markers_ok:
            if request.thinking_loop_guard in ("standard", "strict"):
                raise InvalidGenerationRequest(
                    f"Model '{provider.model_id}' does not support thinking_loop_guard "
                    "(requires an autoregressive MLX model with a closeable thinking format)."
                )
            logging.warning(
                "stored thinking_loop_guard=%s ignored on unsupported model '%s'",
                loop_guard,
                provider.model_id,
            )
            effective_request.pop("thinking_loop_guard", None)
            drop_sampling_key(
                s_vals, s_srcs, s_drop, "thinking_loop_guard", "unsupported_capability"
            )

    prefix = _thinking_prefix(request)
    if prefix is not None:
        if request.enable_thinking is False:
            raise InvalidGenerationRequest(
                "`thinking.prefix` cannot be combined with `thinking: false` / `thinking.type='disabled'`."
            )
        if request.is_continuation():
            raise InvalidGenerationRequest(
                "`thinking.prefix` cannot be combined with a trailing assistant continuation."
            )
        if request.warm_only and request.open_final_user_turn:
            raise InvalidGenerationRequest(
                "`thinking.prefix` cannot be combined with `open_final_user_turn=true`."
            )
        if thinking_resume_opener(provider._template_info) is None:
            raise InvalidGenerationRequest(
                f"Model '{provider.model_id}' does not support `thinking.prefix` "
                "(no resumable thinking block marker in its chat template)."
            )

    return (
        has_images,
        has_videos,
        SamplingReport(values=s_vals, sources=s_srcs, dropped=tuple(s_drop)),
    )
