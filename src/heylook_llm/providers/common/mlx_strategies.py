# src/heylook_llm/providers/common/mlx_strategies.py
"""Generation strategies for MLX models: text, vision/video VLM, and diffusion.

Extracted from ``mlx_provider.py`` so request orchestration, prompt rendering,
and engine invocation live separately from provider lifecycle and loading.
"""
from __future__ import annotations

import logging
from typing import Any, Generator, List, Tuple

import mlx.core as mx
from PIL import Image

from ...config import ChatRequest
from ...samplers import DIFFUSION_REQUEST_FIELDS
from ..abort import AbortEvent
from ..base import GenerationChunk, InvalidGenerationRequest
from . import mlx_vlm_adapter, vlm_engine
from .batch_vision import BatchVisionProcessor
from .samplers import build as build_sampler
from .vision_feature_cache import VisionFeatureCache, per_image_content_keys
from .vlm_inputs import (
    _append_thinking_resume,
    _apply_chat_template,
    _depth_kwargs,
    _end_thinking_criteria,
    _resolve_enable_thinking,
    _thinking_budget_criteria,
    _thinking_resume,
    continue_from_generation_prompt,
    thinking_for_template,
    vlm_apply_chat_template,
    vlm_prepare_inputs,
)

__all__ = [
    "DIFFUSION_REQUEST_FIELDS",
    "DiffusionStrategy",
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
        "loop_contrast": effective_request.get("loop_contrast"),
        "layer_contrast": effective_request.get("layer_contrast"),
        "template_info": template_info,
        "thinking_enabled": _resolve_enable_thinking(effective_request),
        "resumes_thinking": request.resumes_thinking(),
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
        source = request.messages[:-1] if resume is not None else request.messages
        messages_for_template = self._prepare_messages(source)
        messages_for_template, active_tools = prepare_tool_choice_policy(
            messages_for_template, request.tools, request.tool_choice
        )
        if request.warm_only:
            from .vlm_inputs import render_warm_prompt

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
            resume_thinking=resume,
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
        sampler, processors = build_sampler(effective_request)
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
        sampler, processors = build_sampler(effective_request)
        mx.reset_peak_memory()

        if self._batch_vision_processor is None:
            self._batch_vision_processor = BatchVisionProcessor(max_workers=4)

        resume = _thinking_resume(request)
        depth = _depth_kwargs(effective_request, self.template_info)
        tokenizer = getattr(processor, "tokenizer", processor)
        from .vlm_inputs import (
            extract_video_parts,
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )
        from .video_input import prepare_video_inputs

        raw_source_messages = request.messages[:-1] if resume is not None else request.messages
        source_messages, protected_spans = protect_messages_special_tokens(
            raw_source_messages, tokenizer
        )
        images, formatted_prompt, _, _ = self._prepare_vlm_inputs_parallel(
            source_messages,
            processor,
            model.config,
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
            (enable_thinking, reasoning_effort),
            lambda msgs: vlm_apply_chat_template(
                processor, model.config, msgs, num_images=n_sys_images,
                enable_thinking=enable_thinking, depth=depth,
                model_id=self.model_id,
            ),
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
                    model_id=self.model_id,
                ),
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

    def _prepare_vlm_inputs_parallel(
        self,
        messages: List,
        processor,
        config,
        enable_thinking=None,
        depth=None,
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
            template_info=self.template_info,
            continue_final_message=continue_final_message,
            tools=tools,
            tool_choice=tool_choice,
            warm_only=warm_only,
            open_final_user_turn=open_final_user_turn,
        )


class DiffusionStrategy:
    """Strategy for masked-diffusion LMs (diffusion_gemma and friends)."""

    def __init__(self, model_config=None, template_info=None):
        self.model_config = model_config or {}
        self.template_info = template_info
        self._batch_vision_processor = None

    def generate(
        self,
        request: ChatRequest,
        effective_request: dict,
        model,
        processor,
        abort_event: AbortEvent | None = None,
    ) -> Generator:
        stream_diffusion_generate = mlx_vlm_adapter.stream_diffusion_generate
        vlm_generation_stream = mlx_vlm_adapter.diffusion_generation_stream()
        vlm_wired_limit = mlx_vlm_adapter.diffusion_wired_limit

        tokenizer = getattr(processor, "tokenizer", processor)

        if self._batch_vision_processor is None:
            self._batch_vision_processor = BatchVisionProcessor(max_workers=4)

        from .vlm_inputs import (
            prepare_vlm_inputs_parallel,
            protect_messages_special_tokens,
            splice_protected_vlm_inputs,
            tokenize_protected_prompt,
        )

        safe_messages, protected_spans = protect_messages_special_tokens(
            request.messages, tokenizer
        )
        images, formatted_prompt, _has_images, _ = prepare_vlm_inputs_parallel(
            safe_messages,
            processor,
            model.config,
            self._batch_vision_processor,
            vlm_apply_chat_template,
            enable_thinking=_resolve_enable_thinking(effective_request),
            depth=_depth_kwargs(effective_request, self.template_info),
            template_info=self.template_info,
        )

        prep_fn = _resolve_vlm_prepare_inputs()
        if not images and protected_spans:
            tok_ids = tokenize_protected_prompt(formatted_prompt, protected_spans, tokenizer)
            inputs = {"input_ids": mx.array([tok_ids])}
        else:
            inputs = prep_fn(
                processor,
                images=images if images else None,
                prompts=formatted_prompt,
                image_token_index=getattr(model.config, "image_token_index", None),
            )
            if protected_spans:
                inputs = splice_protected_vlm_inputs(inputs, protected_spans, tokenizer)
        input_ids = inputs["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        temperature = request.temperature if request.temperature is not None else 0.0
        max_tokens = request.max_tokens if request.max_tokens is not None else 0

        logging.info(
            "[MLX DIFFUSION] canvas=%s images=%d temp=%s max_tokens=%s | Model: %s",
            getattr(model.config, "canvas_length", "?"),
            len(images) if images else 0,
            temperature,
            max_tokens or "checkpoint",
            getattr(model.config, "model_type", "unknown"),
        )

        mx.reset_peak_memory()

        stream = stream_diffusion_generate(
            model,
            processor,
            tokenizer,
            input_ids,
            inputs.get("pixel_values"),
            inputs.get("attention_mask"),
            max_tokens=max_tokens,
            skip_special_token_ids=[],
            temperature=temperature,
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
        )

        try:
            with vlm_wired_limit(model, [vlm_generation_stream]):
                for chunk in stream:
                    if abort_event and abort_event.is_set():
                        logging.info("Generation aborted during diffusion denoising")
                        return
                    if chunk.is_draft:
                        continue
                    yield GenerationChunk.from_engine(chunk)
        finally:
            stream.close()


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
    from .template_info import template_thinking_controls, thinking_budget_markers

    if provider._vendor_sampling is None:
        provider._vendor_sampling = load_vendor_sampling(provider.config.get("model_path", ""))

    tinfo = getattr(provider, "_template_info", None)
    tinfo_tmpl = getattr(tinfo, "chat_template", None)
    thinking_budget_capable = (
        bool(provider.thinking_capable and thinking_budget_markers(tinfo) is not None)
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

    if provider.is_diffusion:
        kept_keys = {"enable_thinking", "reasoning_effort"}
        if request.temperature is not None:
            kept_keys.add("temperature")
        if request.warm_only or request.max_tokens is not None:
            kept_keys.add("max_tokens")
        for key in list(sampling_values):
            if key not in kept_keys:
                drop_sampling_key(
                    sampling_values,
                    sampling_sources,
                    dropped,
                    key,
                    "unsupported_capability",
                    record_sources=("model", "request"),
                )
    else:
        thinking_on = bool(merged_config.get("enable_thinking")) or request.resumes_thinking()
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
    """Pre-generation admission checks for media roles, tools, diffusion, and decoding flags."""
    from ...samplers import drop_sampling_key
    from ...tool_calling import validate_tool_choice, validate_tools_request
    from ..base import InvalidGenerationRequest, SamplingReport
    from .layer_cd import model_supports_layer_contrast
    from .loop_cd import model_supports_loop_contrast
    from .template_info import thinking_budget_markers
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
    if request.warm_only and provider.is_diffusion:
        raise InvalidGenerationRequest(
            "POST /v1/cache/warm is not supported on diffusion models -- "
            "denoising models do not keep an autoregressive KV prefix cache."
        )
    if request.is_continuation() and provider.is_diffusion:
        raise InvalidGenerationRequest(
            "continue_final_message is not supported on "
            "diffusion models -- a denoising engine has no open turn to continue."
        )
    if request.tools or request.tool_choice is not None:
        if request.tools and provider.is_diffusion:
            raise InvalidGenerationRequest("Tool calling is not supported on diffusion models.")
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
            "loop_contrast",
            not provider.is_diffusion and model_supports_loop_contrast(provider.model),
            "loop_contrast decoding (requires a looped-transformer MLX model)",
        ),
        (
            "layer_contrast",
            not provider.is_diffusion and model_supports_layer_contrast(provider.model),
            "layer_contrast decoding (requires a non-looped MLX transformer supporting layer capture)",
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
        markers_ok = thinking_budget_markers(provider._template_info) is not None
        if provider.is_diffusion or not markers_ok:
            if request.thinking_loop_guard in ("standard", "strict"):
                raise InvalidGenerationRequest(
                    f"Model '{provider.model_id}' does not support thinking_loop_guard "
                    "(requires an autoregressive MLX model with a single-token thinking closer)."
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

    return (
        has_images,
        has_videos,
        SamplingReport(values=s_vals, sources=s_srcs, dropped=tuple(s_drop)),
    )
