# src/heylook_llm/providers/mlx_provider.py
"""Thin MLX provider coordinator.

Model/drafter loading, warmup, metrics, and teardown live in
``common/mlx_loader.py``; prompt/media preprocessing in ``common/vlm_inputs.py``;
generation strategies and request admission in ``common/mlx_strategies.py``;
disk prefix snapshots in ``common/prefix_snapshots.py``; and the engine
contract (static + observed) in ``mlx_describe.py``.
"""
from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import mlx.core as mx

from .. import json_codec
from ..config import ChatRequest, ModelMetrics
from ..models.registry import load_model_and_processor as vlm_load
from ..tool_calling import (
    AtemToolStreamFilter,
    Qwen4ToolStreamFilter,
    ToolCallStreamFilter,
    infer_tool_parser_name,
)
from .abort import AbortEvent
from .base import (
    BaseProvider,
    GenerationFailed,
    InvalidGenerationRequest,
    SamplingReport,
    describe_oom_headroom,
)
from .common.embedding import is_oom_error
from .common.generation_core import continuation_detokenizer, detokenizer_source
from .common.generation_gate import GenerationCancelled, get_process_gate
from .common.loader_routing import (
    read_model_type,
    resolve_serves_vision,
    serves_video_for_config,
)
from .common.mlx_loader import (
    apply_transformers_patches,
    clear_mlx_cache,
    collect_mlx_metrics,
    load_mlx_drafter,
    load_mlx_model,
    load_vlm_with_fallback,
    unload_mlx_provider,
    warmup_mlx_provider,
)
from .common.mlx_strategies import (
    UnifiedTextStrategy,
    VLMVisionStrategy,
    apply_mlx_model_defaults_with_sampling,
    validate_mlx_request_capabilities,
)
from .common.prefix_snapshots import (
    export_prefix_snapshot as _export_prefix_snapshot,
    import_prefix_snapshot as _import_prefix_snapshot,
    snapshot_identity as _snapshot_identity,
    warm_and_export_prefix_snapshot as _warm_and_export_prefix_snapshot,
)
from .common.template_info import read_template_info
from .common.vlm_inputs import (
    _append_thinking_resume as _append_thinking_resume,
    _apply_chat_template as _apply_chat_template,
    _depth_kwargs as _depth_kwargs,
    _end_thinking_criteria as _end_thinking_criteria,
    _has_audio_parts as _has_audio_parts,
    _has_video_parts as _has_video_parts,
    _non_user_image_roles as _non_user_image_roles,
    _non_user_video_roles as _non_user_video_roles,
    _resolve_enable_thinking as _resolve_enable_thinking,
    _thinking_budget_criteria as _thinking_budget_criteria,
    _thinking_resume as _thinking_resume,
    _thinking_resume_opener as _thinking_resume_opener,
    vlm_apply_chat_template as vlm_apply_chat_template,
    vlm_prepare_inputs as vlm_prepare_inputs,
)
from .mlx_describe import _spec_in_force as _describe_spec_in_force, observe_mlx_provider

apply_transformers_patches()


class MLXProvider(BaseProvider):
    """MLX inference provider over native ``B=1`` modules and optional ``mlx-lm``."""

    provider_name = "mlx"

    def __init__(self, model_id: str, config: Dict, verbose: bool):
        super().__init__(model_id, config, verbose)
        self.model = None
        self.processor = None
        self._apc = None
        self._draft = None
        self.drafter_skipped = None
        self._prefix_snapshot_report = None
        self._stop_tokens = frozenset()
        self._context_used = None
        self.is_vlm = resolve_serves_vision(
            self.config, lambda: read_model_type(self.config.get("model_path", ""))
        )
        self._strategies: Dict[str, Any] = {}
        self._vendor_sampling = None
        self._gen_gate = get_process_gate(int(self.config.get("max_queue_depth", 8)))
        self._keep_alive_registered = False

    def streaming_detokenizer(self, continuing: bool):
        """Reset streaming detokenizer for one request with continuation seam seeded."""
        tok = self.get_tokenizer()
        if tok is None:
            return None
        source = detokenizer_source(tok)
        with continuation_detokenizer(source, continuing):
            return source.detokenizer

    def describe_observed(self):
        return observe_mlx_provider(self)

    def _spec_in_force(self):
        return _describe_spec_in_force(self)

    def load_model(self):
        load_mlx_model(self)

    def _load_drafter(self):
        return load_mlx_drafter(self)

    def _load_vlm_with_fallback(self, model_path):
        return load_vlm_with_fallback(self, model_path, vlm_load_fn=vlm_load)

    def _compile_strategies(self):
        tinfo = getattr(self, "_template_info", None)
        self._strategies["text"] = UnifiedTextStrategy(
            model_id=self.model_id,
            model_config=self.config,
            is_vlm=self.is_vlm,
            template_info=tinfo,
            context_length=self.context_length,
            owner=self,
        )
        if self.is_vlm:
            self._strategies["vision"] = VLMVisionStrategy(
                model_config=self.config,
                template_info=tinfo,
                model_id=self.model_id,
                context_length=self.context_length,
                owner=self,
            )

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
        if not self.is_vlm:
            return False
        if not serves_video_for_config("mlx", self.config):
            return False
        return getattr(self.processor, "video_processor", None) is not None

    def _detect_images_optimized(self, messages: List) -> bool:
        for msg in messages:
            if isinstance(msg.content, list):
                for part in msg.content:
                    if part.type == "image_url":
                        return True
        return False

    @property
    def thinking_capable(self) -> bool:
        if self.config.get("enable_thinking"):
            return True
        info = getattr(self, "_template_info", None)
        if info is None:
            try:
                info = read_template_info(
                    Path(self.config.get("model_path", "")),
                    self.config.get("chat_template_source"),
                )
            except Exception:
                return False
        return bool(getattr(info, "supports_enable_thinking", False))

    def render_prompt(self, request: ChatRequest) -> str:
        with self.acquire_lease(op="render_prompt"):
            if self.processor is None:
                raise GenerationFailed(f"Model '{self.model_id}' is not loaded")
            effective_request = self._apply_model_defaults(request)
            strategy = self._strategies.get("text")
            if strategy is None:
                raise GenerationFailed(f"Model '{self.model_id}' has no text strategy")
            return strategy.render_prompt(request, effective_request, self.model, self.processor)

    def _apply_model_defaults_with_sampling(
        self, request: ChatRequest
    ) -> tuple[dict, SamplingReport]:
        return apply_mlx_model_defaults_with_sampling(self, request)

    def _apply_model_defaults(self, request: ChatRequest) -> dict:
        return self._apply_model_defaults_with_sampling(request)[0]

    def check_capacity(self) -> None:
        self._gen_gate.check_capacity()

    def generation_queue_stats(self) -> dict:
        return self._gen_gate.snapshot()

    def tool_extractor(self, tools: Optional[list[dict]]):
        if not tools:
            return None
        parser_name = getattr(self, "_tool_parser_name", None) or infer_tool_parser_name(
            self.loaded_chat_template
        )
        if not parser_name:
            return None
        if parser_name == "qwen4":
            return Qwen4ToolStreamFilter(tools)
        if parser_name == "atem":
            return AtemToolStreamFilter(tools)
        from ..tool_parsers import load_tool_module, process_tool_calls

        try:
            tool_module = load_tool_module(parser_name)
        except ValueError:
            return None

        def _extract(span: str):
            res = process_tool_calls(span, tool_module, tools)
            return res.calls, res.remaining_text

        return ToolCallStreamFilter(
            tool_module.tool_call_start, tool_module.tool_call_end, _extract
        )

    def create_chat_completion(
        self, request: ChatRequest, abort_event: Optional[AbortEvent] = None
    ) -> Generator:
        with self.acquire_lease(op="generation"):
            yield from self._create_chat_completion_inner(request, abort_event)

    def _create_chat_completion_inner(
        self, request: ChatRequest, abort_event: Optional[AbortEvent] = None
    ) -> Generator:
        if self.embedding:
            raise InvalidGenerationRequest("Embedding models accept /v1/embeddings, not generation")
        if abort_event is None:
            abort_event = AbortEvent()

        queue_wait_start = time.perf_counter()
        try:
            self._gen_gate.acquire(cancel_check=abort_event.is_set)
        except GenerationCancelled:
            return
        queue_wait_ms = (time.perf_counter() - queue_wait_start) * 1000.0

        try:
            with self.generation_active():
                try:
                    effective_request, sampling_report = self._apply_model_defaults_with_sampling(
                        request
                    )
                    if self.verbose:
                        logging.debug(
                            "MLX effective request params: %s",
                            json_codec.dumps(effective_request, indent=2),
                        )
                    if self.processor is None:
                        raise GenerationFailed(f"Model processor not loaded for '{self.model_id}'")

                    has_images, has_videos, sampling_report = validate_mlx_request_capabilities(
                        self, request, effective_request, sampling_report
                    )
                    if self.is_vlm and (has_images or has_videos):
                        strategy = self._strategies["vision"]
                        logging.info(
                            f"[MLX STRATEGY] Vision path (images={has_images}, videos={has_videos}) | Model: {self.model_id}"
                        )
                    else:
                        strategy = self._strategies["text"]
                        logging.info(
                            f"[MLX STRATEGY] Text path (vlm={self.is_vlm}) | Model: {self.model_id}"
                        )

                    inner = strategy.generate(
                        request, effective_request, self.model, self.processor, abort_event=abort_event
                    )
                    tagged = False
                    try:
                        for chunk in inner:
                            if not tagged:
                                chunk.queue_wait_ms = queue_wait_ms
                                chunk.sampling = sampling_report
                                tagged = True
                            if getattr(chunk, "prompt_tokens", 0):
                                self._context_used = chunk.prompt_tokens + (
                                    chunk.generation_tokens or 0
                                )
                            yield chunk
                    finally:
                        inner.close()
                except GenerationFailed:
                    raise
                except Exception as exc:
                    logging.error(f"MLX model call failed: {exc}", exc_info=True)
                    try:
                        gc.collect()
                        mx.synchronize()
                    except Exception as cleanup_error:
                        logging.debug(f"Cleanup error (non-critical): {cleanup_error}")
                    if is_oom_error(exc):
                        raise GenerationFailed(
                            describe_oom_headroom(
                                self.model_id,
                                self.config,
                                engine_label="MLX",
                                raw_error=str(exc),
                                hard_working_set=True,
                            )
                        ) from exc
                    raise GenerationFailed(f"MLX generation failed: {exc}") from exc
                finally:
                    # Clear MLX allocator cache BEFORE _active_generations decrements
                    # and BEFORE _gen_gate.release() so unload() cannot overlap it.
                    mx.clear_cache()
        finally:
            self._gen_gate.release()
            if getattr(self, "_keep_alive_registered", False):
                from .common.metal_keep_alive import get_process_metal_keep_alive

                get_process_metal_keep_alive().touch(self._gen_gate)

    def create_branch_completion(
        self,
        request: ChatRequest,
        branch_overrides: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        abort_event: Optional[AbortEvent] = None,
    ) -> Generator:
        with self.acquire_lease(op="generation"):
            yield from self._create_branch_completion_inner(
                request, branch_overrides, abort_event
            )

    def _create_branch_completion_inner(
        self,
        request: ChatRequest,
        branch_overrides: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        abort_event: Optional[AbortEvent] = None,
    ) -> Generator:
        from .common.branch_runner import BranchArmConfig
        from ..samplers import GLOBAL_SAMPLER_FLOOR

        if self.embedding:
            raise InvalidGenerationRequest(
                "Embedding models accept /v1/embeddings, not generation"
            )
        if abort_event is None:
            abort_event = AbortEvent()

        queue_wait_start = time.perf_counter()
        try:
            self._gen_gate.acquire(cancel_check=abort_event.is_set)
        except GenerationCancelled:
            return
        queue_wait_ms = (time.perf_counter() - queue_wait_start) * 1000.0

        try:
            with self.generation_active():
                try:
                    effective_request, sampling_report = (
                        self._apply_model_defaults_with_sampling(request)
                    )
                    if self.processor is None:
                        raise GenerationFailed(
                            f"Model processor not loaded for '{self.model_id}'"
                        )
                    has_images, has_videos, sampling_report = (
                        validate_mlx_request_capabilities(
                            self, request, effective_request, sampling_report
                        )
                    )
                    lc = float(effective_request.get("layer_contrast") or 0.0)
                    if lc > 0.0:
                        raise InvalidGenerationRequest(
                            "Shared-prefix branch generation does not support layer_contrast > 0."
                        )
                    arms: list[BranchArmConfig] = []
                    base_enable_think = bool(effective_request.get("enable_thinking"))
                    base_budget = effective_request.get("thinking_budget_tokens")
                    base_loop_guard = effective_request.get("thinking_loop_guard")
                    for idx, raw_ov in enumerate(branch_overrides):
                        ov = {k: v for k, v in (raw_ov or {}).items() if v is not None}
                        merged = {**effective_request, **ov}
                        raw_stops = merged.get("stop_sequences") or ()
                        arms.append(
                            BranchArmConfig(
                                branch_index=idx,
                                max_tokens=int(
                                    merged.get("max_tokens", GLOBAL_SAMPLER_FLOOR["max_tokens"])
                                ),
                                temperature=float(
                                    merged.get("temperature", GLOBAL_SAMPLER_FLOOR["temperature"])
                                ),
                                top_p=float(merged.get("top_p", GLOBAL_SAMPLER_FLOOR["top_p"])),
                                top_k=int(merged.get("top_k", GLOBAL_SAMPLER_FLOOR["top_k"])),
                                min_p=float(merged.get("min_p", GLOBAL_SAMPLER_FLOOR["min_p"])),
                                top_n_sigma=float(
                                    merged.get("top_n_sigma", GLOBAL_SAMPLER_FLOOR["top_n_sigma"])
                                ),
                                xtc_probability=float(
                                    merged.get(
                                        "xtc_probability", GLOBAL_SAMPLER_FLOOR["xtc_probability"]
                                    )
                                ),
                                xtc_threshold=float(
                                    merged.get(
                                        "xtc_threshold", GLOBAL_SAMPLER_FLOOR["xtc_threshold"]
                                    )
                                ),
                                repetition_penalty=float(
                                    merged.get(
                                        "repetition_penalty",
                                        GLOBAL_SAMPLER_FLOOR["repetition_penalty"],
                                    )
                                ),
                                repetition_context_size=int(
                                    merged.get("repetition_context_size") or 20
                                ),
                                presence_penalty=float(
                                    merged.get(
                                        "presence_penalty",
                                        GLOBAL_SAMPLER_FLOOR["presence_penalty"],
                                    )
                                ),
                                seed=int(ov["seed"])
                                if "seed" in ov
                                else (
                                    int(merged["seed"])
                                    if merged.get("seed") is not None
                                    else None
                                ),
                                stop_sequences=tuple(str(s) for s in raw_stops),
                                thinking_budget_tokens=int(base_budget)
                                if base_budget is not None
                                else None,
                                thinking_loop_guard=base_loop_guard,
                                enable_thinking=base_enable_think,
                            )
                        )
                    strategy = (
                        self._strategies["vision"]
                        if (self.is_vlm and (has_images or has_videos))
                        else self._strategies["text"]
                    )
                    inner = strategy.generate_branches(
                        request,
                        effective_request,
                        arms,
                        self.model,
                        self.processor,
                        abort_event=abort_event,
                    )
                    tagged = False
                    try:
                        for chunk in inner:
                            if not tagged:
                                chunk.queue_wait_ms = queue_wait_ms
                                chunk.sampling = sampling_report
                                tagged = True
                            yield chunk
                    finally:
                        inner.close()
                except (GenerationFailed, InvalidGenerationRequest):
                    raise
                except Exception as exc:
                    logging.error("MLX branch call failed: %s", exc, exc_info=True)
                    raise GenerationFailed(f"MLX branch generation failed: {exc}") from exc
                finally:
                    mx.clear_cache()
        finally:
            self._gen_gate.release()
            if getattr(self, "_keep_alive_registered", False):
                from .common.metal_keep_alive import get_process_metal_keep_alive

                get_process_metal_keep_alive().touch(self._gen_gate)

    def _get_context_capacity(self) -> int:
        if self.context_length:
            return self.context_length
        if not hasattr(self.model, "config"):
            return 32768
        config = self.model.config
        if hasattr(config, "max_position_embeddings"):
            return config.max_position_embeddings
        if hasattr(config, "text_config") and hasattr(config.text_config, "max_position_embeddings"):
            return config.text_config.max_position_embeddings
        if hasattr(config, "max_seq_len"):
            return config.max_seq_len
        return 32768

    def _get_context_used(self) -> Optional[int]:
        return self._context_used

    def warmup(self) -> None:
        warmup_mlx_provider(self, clear_cache_fn=mx.clear_cache)

    def get_metrics(self) -> ModelMetrics:
        return collect_mlx_metrics(self)

    def _snapshot_identity(self):
        return _snapshot_identity(self)

    def export_prefix_snapshot(self, out_path: Path | str) -> Dict[str, Any]:
        return _export_prefix_snapshot(self, out_path)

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
        return _warm_and_export_prefix_snapshot(
            self,
            out_path,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preset_id=preset_id,
            prompt_sha256=prompt_sha256,
            abort_event=abort_event,
        )

    def import_prefix_snapshot(self, snap_path: Path | str) -> Dict[str, Any]:
        return _import_prefix_snapshot(self, snap_path)

    def clear_cache(self) -> bool:
        return clear_mlx_cache(self, gc_collect_fn=gc.collect, clear_cache_fn=mx.clear_cache)

    def unload(self, *, drain: bool = True):
        unload_mlx_provider(
            self, drain=drain, gc_collect_fn=gc.collect, clear_cache_fn=mx.clear_cache
        )
