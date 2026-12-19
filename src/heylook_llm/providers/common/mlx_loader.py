# src/heylook_llm/providers/common/mlx_loader.py
"""Model/drafter loading, transformers compat patches, warmup, and teardown for MLXProvider.

Extracted from ``mlx_provider.py`` so model lifecycle plumbing is isolated from
request admission, sampling, and strategy selection.
"""
from __future__ import annotations

import gc
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx

from ...capabilities import model_context_length
from ...models.registry import (
    load_drafter as _registry_load_drafter,
    load_model_and_processor as _vlm_load,
    resolve_loader_backend,
    validate_drafter_compatibility as _registry_validate_drafter,
)
from ...tool_calling import infer_tool_parser_name
from ..base import GenerationFailed
from . import mlx_vlm_adapter, mlx_vlm_patches, vlm_engine
from .gemma4_vision import bind_position_gather, bind_vision_pooler_fp32
from .generation_core import detokenizer_source
from .prefix_snapshots import preload_configured_snapshot
from .samplers import build as build_sampler
from .template_info import (
    JINJA,
    install_chat_template,
    read_template_info,
    should_force_install,
    sync_template_info_body,
)

_log = logging.getLogger(__name__)
_TRANSFORMERS_PATCHED = False


def apply_transformers_patches() -> None:
    """Apply transformers 5.x no-torchvision video-processor compatibility shims once."""
    global _TRANSFORMERS_PATCHED
    if _TRANSFORMERS_PATCHED:
        return
    _TRANSFORMERS_PATCHED = True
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
    except Exception as exc:
        _log.debug("transformers patch 1 (AutoVideoProcessor) skipped: %s", exc)

    try:
        from transformers import processing_utils as pu

        _orig_check = pu.ProcessorMixin.check_argument_for_proper_class

        def _lenient_check(self, attribute_name, arg):
            if arg is None and "video" in attribute_name:
                return None
            return _orig_check(self, attribute_name, arg)

        pu.ProcessorMixin.check_argument_for_proper_class = _lenient_check
    except Exception as exc:
        _log.debug("transformers patch 2 (ProcessorMixin) skipped: %s", exc)


def detect_diffusion(model: Any, model_id: str) -> bool:
    """Whether ``model`` needs the diffusion denoising engine."""
    try:
        return mlx_vlm_adapter.is_diffusion_model(model)
    except Exception:
        logging.debug(
            f"diffusion detection failed for {model_id}; assuming autoregressive",
            exc_info=True,
        )
        return False


def load_vlm_with_fallback(
    provider: Any,
    model_path: str,
    *,
    vlm_load_fn: Callable = _vlm_load,
):
    """Load MLX model + processor with pipeline, skip_audio, and strict=False fallbacks."""
    provider._pipeline_group = None
    provider._pipeline_fallback_reason = None
    pipeline_ratios = provider.config.get("pipeline_ratios")
    if pipeline_ratios:
        from .mlx_pipeline import (
            PeerUnreachableError,
            enable_fast_metal_synch,
            install_rank0_step_coordinator,
            selective_pipeline_load,
        )

        enable_fast_metal_synch()
        pipeline_peers = provider.config.get("pipeline_peers")
        try:
            model, processor = selective_pipeline_load(
                model_path,
                ratios=pipeline_ratios,
                peers=pipeline_peers,
                rank=0,
                skip_audio=True,
            )
            provider._pipeline_group = getattr(model, "_pipeline_group", None)
            install_rank0_step_coordinator(model, group=provider._pipeline_group)
            return model, processor
        except PeerUnreachableError as exc:
            from ... import ram_fit

            fits_solo, solo_report = ram_fit.can_fallback_to_single_node(
                dict(provider.config), hard_working_set=True
            )
            ceiling_gb = solo_report.working_set_gb or solo_report.reclaimable_gb
            if not fits_solo:
                raise RuntimeError(
                    f"[MLX] {provider.model_id}: distributed pipeline worker is "
                    f"unreachable ({exc}), and solo weights + headroom "
                    f"({solo_report.weights_gb + solo_report.headroom_gb:.1f} GiB) "
                    f"exceed this host's {ceiling_gb:.1f} GiB ceiling. "
                    f"Start `scripts/mlx_pipeline_worker.py` on the peer Mac to load this model."
                ) from exc
            provider._pipeline_fallback_reason = (
                f"distributed worker unreachable ({exc}); running single-node "
                f"({solo_report.weights_gb:.1f} GiB solo fits {ceiling_gb:.1f} GiB ceiling)"
            )
            logging.warning(
                f"[MLX] {provider.model_id}: {provider._pipeline_fallback_reason}"
            )

    try:
        logging.debug("Attempting VLM load with skip_audio=True")
        return vlm_load_fn(model_path, skip_audio=True)
    except Exception as exc:
        logging.debug(f"VLM load with skip_audio failed: {exc}")

    try:
        logging.debug("Attempting standard VLM load")
        return vlm_load_fn(model_path)
    except Exception as exc:
        logging.debug(f"Standard VLM load failed: {exc}")
        if "language_model.lm_head.weight" in str(exc):
            logging.info("Detected language_model.lm_head.weight error, retrying with strict=False")
            try:
                return vlm_load_fn(model_path, strict=False)
            except Exception as retry_exc:
                logging.error(f"All VLM loading strategies failed. Last error: {retry_exc}")
                raise
        raise


def load_mlx_drafter(provider: Any):
    """Load and bind ``(drafter, kind)`` from ``draft_model_path``, or return ``None``."""
    path = provider.config.get("draft_model_path")
    if not path:
        return None
    name = Path(str(path)).name
    pipe_grp = getattr(provider, "_pipeline_group", None)
    if pipe_grp is not None and int(pipe_grp.size()) > 1:
        provider.drafter_skipped = (
            f"drafter {name} not used: distributed pipeline mode runs undrafted (B=1)"
        )
        logging.info(f"{provider.model_id}: speculative decoding off: {provider.drafter_skipped}")
        return None
    try:
        from . import dflash_runtime
        from .gemma4_runtime import bind_gemma4_drafter

        dflash_runtime.install_dflash2_compat()
        drafter, kind = _registry_load_drafter(str(Path(str(path)).expanduser()))
        _registry_validate_drafter(provider.model, drafter, kind)
        bind_gemma4_drafter(drafter)
        if kind == "mtp":
            mlx_vlm_patches.bind_mtp_drafter(drafter)
        elif kind == "dflash":
            if not dflash_runtime.dflash_b1_supported(provider.model, drafter):
                raise ValueError(f"dflash drafter {name} is not supported by b1_runner")
            dflash_runtime.maybe_quantize_dflash_drafter(drafter)
            dflash_runtime.bind_dflash_target(provider.model, drafter, kind)
        else:
            raise ValueError(f"drafter kind {kind!r} is not supported by b1_runner")
    except Exception as exc:  # noqa: BLE001 - any failure means serve without it
        provider.drafter_skipped = f"drafter {name} not used: {exc}"
        logging.warning(f"{provider.model_id}: speculative decoding off: {provider.drafter_skipped}")
        return None
    logging.info(f"{provider.model_id}: speculative decoding on ({kind} drafter {name})")
    return drafter, kind


def load_mlx_model(
    provider: Any,
    *,
    bind_pos_gather: Callable = bind_position_gather,
) -> None:
    """Load MLX model, bind runtimes/templates/caches/drafters, and compile strategies."""
    apply_transformers_patches()
    if provider.embedding:
        from ..mlx_embeddings import load

        load(provider)
        return

    model_path = provider.config["model_path"]
    backend, canon_mt = resolve_loader_backend(model_path)
    if backend == "native":
        logging.info(f"Loading model with heylook native ({canon_mt}) from: {model_path}")
    else:
        logging.info(f"Loading model with mlx-vlm from: {model_path}")

    try:
        provider.model, provider.processor = provider._load_vlm_with_fallback(model_path)
        from .gemma4_runtime import bind_gemma4_runtime
        from .qwen3_5_runtime import bind_qwen3_5_runtime

        bind_pos_gather(provider.model)
        bind_vision_pooler_fp32(provider.model)
        bind_gemma4_runtime(provider.model)
        bind_qwen3_5_runtime(provider.model)

        from .stop_tokens import extend_eos_from_generation_config, resolve_stop_tokens

        extend_eos_from_generation_config(provider.get_tokenizer(), model_path)
        gen_tokenizer = provider.get_tokenizer()
        if gen_tokenizer is not None:
            detokenizer_source(gen_tokenizer, model_path)
        provider._stop_tokens = frozenset(resolve_stop_tokens(provider.get_tokenizer()))
        provider.context_length = model_context_length(
            "mlx", model_path, override=provider.config.get("context_length")
        )

        tpl_source = provider.config.get("chat_template_source")
        provider._template_info = read_template_info(Path(model_path), tpl_source)
        body = provider._template_info.chat_template or ""
        logging.info(
            "template: source=%s sha256=%s harmony=%s thinking=%s specials=%d (model=%s)",
            provider._template_info.template_source,
            hashlib.sha256(body.encode("utf-8")).hexdigest()[:12] if body else "none",
            provider._template_info.has_harmony_structure,
            provider._template_info.has_thinking_markers,
            len(provider._template_info.special_tokens),
            provider.model_id,
        )

        tok = provider.get_tokenizer()
        force_install = should_force_install(provider._template_info, tpl_source)
        if (
            not force_install
            and provider._template_info.template_source == JINJA
            and not getattr(provider.processor, "chat_template", None)
            and bool(getattr(tok, "chat_template", None))
            and getattr(tok, "chat_template", None) != provider._template_info.chat_template
        ):
            # When chat_template.jinja won the auto ladder on a model whose
            # processor holds no template, overwrite the tokenizer's lower-rung
            # tokenizer_config copy so loaded_chat_template and _template_info agree.
            force_install = True
        installed = install_chat_template(
            tok,
            provider._template_info,
            force=force_install,
            processor=provider.processor,
        )
        holder = (
            provider.processor
            if getattr(provider.processor, "chat_template", None)
            else tok
        )
        provider.loaded_chat_template = getattr(holder, "chat_template", None) or None
        if provider.loaded_chat_template:
            provider._template_info = sync_template_info_body(
                provider._template_info, provider.loaded_chat_template
            )
        provider._tool_parser_name = infer_tool_parser_name(provider.loaded_chat_template)

        has_template = (
            installed
            or bool(getattr(tok, "chat_template", None))
            or bool(getattr(provider.processor, "chat_template", None))
        )
        if not has_template:
            logging.warning(
                "Model %s has NO chat template (no chat_template.jinja, no "
                "tokenizer_config chat_template, no chat_template.json). "
                "Chat requests will fail -- add a template file to the model "
                "folder or set chat_template_source in heylook.toml.",
                provider.model_id,
            )

        if provider.is_vlm and provider.processor is not None:
            from .vision_resize import bind_zero_resample_fast_path

            bind_zero_resample_fast_path(provider.processor)

        provider.is_diffusion = provider._detect_diffusion()
        if provider.is_diffusion:
            logging.info(
                "diffusion: %s is a masked-diffusion checkpoint "
                "(canvas_length=%s) -- routing to the denoising engine, "
                "not autoregressive generation",
                provider.model_id,
                getattr(provider.model.config, "canvas_length", "?"),
            )

        if not provider.is_diffusion:
            from .ple_guard import verify_qwen4_ple_constants

            verify_qwen4_ple_constants(provider.model)
            provider._apc = vlm_engine.make_prefix_cache_store()
            pipe_grp = getattr(provider, "_pipeline_group", None)
            if pipe_grp is not None and int(pipe_grp.size()) > 1:
                from .mlx_pipeline import install_rank0_apc_sync

                install_rank0_apc_sync(provider._apc, group=pipe_grp)
            provider._draft = provider._load_drafter()
            provider._prefix_snapshot_report = preload_configured_snapshot(provider)

        logging.info(f"Successfully loaded {'VLM' if provider.is_vlm else 'LLM'} model")

        from .metal_keep_alive import get_process_metal_keep_alive

        ka = get_process_metal_keep_alive()
        if not getattr(provider, "_keep_alive_registered", False):
            ka.register_model()
            provider._keep_alive_registered = True
        ka.touch(provider._gen_gate)
    except Exception as exc:
        pipe_grp = getattr(provider, "_pipeline_group", None)
        if pipe_grp is not None:
            apc = getattr(provider, "_apc", None)
            if apc is not None and getattr(apc, "_heylook_pipeline_sync_wrapped", False):
                try:
                    from .mlx_pipeline import uninstall_rank0_apc_sync

                    uninstall_rank0_apc_sync(apc)
                except Exception:
                    pass
            try:
                from .mlx_pipeline import send_pipeline_unload

                send_pipeline_unload(group=pipe_grp)
            except Exception as unwind_exc:
                logging.debug("Pipeline unload after load failure skipped: %s", unwind_exc)
            provider._pipeline_group = None
        logging.error(f"Failed to load model: {exc}")
        raise

    provider._compile_strategies()


def warmup_diffusion(provider: Any, prompt_tokens: list) -> None:
    """JIT-prime the denoising engine. Best-effort."""
    stream_diffusion_generate = mlx_vlm_adapter.stream_diffusion_generate
    vlm_generation_stream = mlx_vlm_adapter.diffusion_generation_stream()
    vlm_wired_limit = mlx_vlm_adapter.diffusion_wired_limit

    t0 = time.time()
    try:
        input_ids = mx.array([prompt_tokens])
        stream = stream_diffusion_generate(
            provider.model,
            provider.processor,
            provider.get_tokenizer(),
            input_ids,
            None,
            None,
            max_tokens=4,
            skip_special_token_ids=[],
            temperature=0.0,
        )
        try:
            with vlm_wired_limit(provider.model, [vlm_generation_stream]):
                for _ in stream:
                    pass
        finally:
            stream.close()
    except Exception:
        logging.warning(
            f"warmup: {provider.model_id} failed to prime the diffusion engine; "
            f"first request will pay JIT compilation cost. Continuing without warmup.",
            exc_info=True,
        )
        return
    logging.info(f"warmup: {provider.model_id} primed (diffusion) in {(time.time() - t0) * 1000:.0f}ms")


def warmup_mlx_provider(provider: Any, *, clear_cache_fn: Callable = mx.clear_cache) -> None:
    """Text-only JIT prime for MLXProvider. See ``BaseProvider.warmup()``."""
    if provider.embedding:
        return
    tok = provider.get_tokenizer()
    if tok is None:
        logging.debug(f"warmup: {provider.model_id} has no tokenizer; skipping")
        return

    dummy_text = "The quick brown fox jumps over the lazy dog. " * 3
    try:
        prompt_tokens = list(tok.encode(dummy_text))
    except Exception:
        logging.debug(f"warmup: {provider.model_id} tokenizer.encode failed", exc_info=True)
        return
    if not prompt_tokens:
        return

    try:
        with provider.acquire_lease(op="warmup"):
            provider._gen_gate.acquire()
            try:
                if provider.is_diffusion:
                    provider._warmup_diffusion(prompt_tokens)
                    return

                t0 = time.time()
                try:
                    ids = mx.array([prompt_tokens])
                    sampler, processors = build_sampler({"temperature": 0.0})
                    for _ in vlm_engine.generate(
                        model=provider.model,
                        processor=provider.processor,
                        apc_manager=None,
                        input_ids=ids,
                        raw_inputs={"input_ids": ids},
                        sampler=sampler,
                        processors=processors,
                        stop_tokens=provider._stop_tokens,
                        max_tokens=4,
                        greedy=True,
                        model_id=provider.model_id,
                    ):
                        pass
                except Exception:
                    logging.warning(
                        f"warmup: {provider.model_id} failed to prime; first request will pay "
                        f"JIT compilation cost. Continuing without warmup.",
                        exc_info=True,
                    )
                    return
                logging.info(f"warmup: {provider.model_id} primed in {(time.time() - t0) * 1000:.0f}ms")
            finally:
                clear_cache_fn()
                provider._gen_gate.release()
    except GenerationFailed:
        logging.debug(f"warmup: {provider.model_id} skipped because model is unloading")
        return


def clear_mlx_cache(
    provider: Any,
    *,
    gc_collect_fn: Callable = gc.collect,
    clear_cache_fn: Callable = mx.clear_cache,
) -> bool:
    """Reset the prefix cache store, vision feature cache, and Metal buffer cache."""
    if getattr(provider, "active_generations", 0) > 0:
        logging.warning(f"Skipping clear_cache for {provider.model_id}: generation active")
        return False
    try:
        with provider.acquire_lease():
            gate = getattr(provider, "_gen_gate", None)
            acquired = False
            if gate is not None:
                if not gate.try_acquire():
                    logging.warning(f"Skipping clear_cache for {provider.model_id}: generation gate busy")
                    return False
                acquired = True
            try:
                old_apc = provider._apc
                if old_apc is not None:
                    try:
                        old_apc.clear()
                    except Exception:
                        pass
                    if getattr(old_apc, "_heylook_pipeline_sync_wrapped", False):
                        from .mlx_pipeline import uninstall_rank0_apc_sync

                        uninstall_rank0_apc_sync(old_apc)
                    provider._apc = vlm_engine.make_prefix_cache_store()
                    if getattr(provider, "_pipeline_group", None) is not None:
                        from .mlx_pipeline import install_rank0_apc_sync, send_pipeline_reset_cache

                        send_pipeline_reset_cache(group=provider._pipeline_group)
                        install_rank0_apc_sync(provider._apc, group=provider._pipeline_group)
                provider._prefix_snapshot_report = None
                vision = provider._strategies.get("vision")
                if vision is not None:
                    vision._vision_cache.clear()
                old_apc = None
                gc_collect_fn()
                clear_cache_fn()
                logging.info(f"Cleared prompt cache for {provider.model_id}")
                return True
            except Exception as exc:
                logging.warning(f"Failed to clear cache for {provider.model_id}: {exc}")
                return False
            finally:
                if acquired and gate is not None:
                    gate.release()
    except GenerationFailed:
        logging.warning(f"Skipping clear_cache for {provider.model_id}: provider draining or unloaded")
        return False


def unload_mlx_provider(
    provider: Any,
    *,
    drain: bool = True,
    gc_collect_fn: Callable = gc.collect,
    clear_cache_fn: Callable = mx.clear_cache,
) -> None:
    """Drain active work, release caches/drafter/weights, and free Metal buffers."""
    if not drain and getattr(sys, "meta_path", None) is None:
        provider._keep_alive_registered = False
        return

    if getattr(provider, "_keep_alive_registered", False):
        provider._keep_alive_registered = False
        try:
            from .metal_keep_alive import get_process_metal_keep_alive

            get_process_metal_keep_alive().unregister_model(wait=bool(drain))
        except ImportError:
            if drain:
                raise

    if not drain:
        with provider._active_lock:
            active = provider._active_generations
        if active:
            logging.warning(
                f"{provider.model_id} was garbage-collected with {active} active "
                "generation(s). Its weights are released either way -- a "
                "destructor cannot hold them -- so this is a dropped reference "
                "or a leaked counter to go and find, not a teardown to tune."
            )
            return

    provider._ensure_lifecycle()
    logging.info(f"Unloading MLX model: {provider.model_id}")

    max_wait = 30.0
    if drain:
        drained = provider.begin_drain(
            timeout=max_wait,
            extra_busy_check=lambda: bool(
                (provider.generation_queue_stats() or {}).get("active", 0)
                or (provider.generation_queue_stats() or {}).get("waiting", 0)
            ),
        )
        if not drained:
            stats = provider.generation_queue_stats() or {}
            logging.warning(
                f"Force unloading {provider.model_id} after {max_wait:.0f}s "
                f"with {provider.active_generations} active / {stats.get('waiting', 0)} waiting generation(s)"
            )
    else:
        provider.begin_drain(timeout=0.0)

    vision_strategy = provider._strategies.get("vision")
    if vision_strategy is not None and hasattr(vision_strategy, "_vision_cache"):
        cache = vision_strategy._vision_cache
        if cache is not None:
            stats = cache.stats()
            if stats["hits"] + stats["misses"] > 0:
                logging.info(
                    f"Vision feature cache stats: {stats['hits']} hits, "
                    f"{stats['misses']} misses, {stats['hit_rate']:.0%} hit rate"
                )
            cache.clear()

    provider._strategies.clear()
    old_apc = provider._apc
    if old_apc is not None:
        try:
            old_apc.clear()
        except Exception:
            pass
        if getattr(old_apc, "_heylook_pipeline_sync_wrapped", False):
            try:
                from .mlx_pipeline import uninstall_rank0_apc_sync

                uninstall_rank0_apc_sync(old_apc)
            except Exception:
                pass
    provider._apc = None
    if provider._draft is not None:
        try:
            from . import dflash_runtime

            dflash_runtime.detach_drafter_target_refs(provider._draft)
        except Exception:
            pass
    provider._draft = None
    provider._prefix_snapshot_report = None

    if drain and getattr(provider, "_pipeline_group", None) is not None:
        try:
            from .mlx_pipeline import send_pipeline_unload

            send_pipeline_unload(group=provider._pipeline_group)
        except Exception as exc:
            logging.debug(f"Pipeline unload notification skipped: {exc}")
        provider._pipeline_group = None

    if hasattr(provider, "model"):
        lm_ref = getattr(provider.model, "language_model", provider.model)
        if lm_ref is not None:
            for attr in ("_heylook_coordinated_call", "_heylook_verify_dflash"):
                if hasattr(lm_ref, attr):
                    try:
                        delattr(lm_ref, attr)
                    except Exception:
                        pass
        del provider.model
    if hasattr(provider, "processor"):
        del provider.processor

    if not drain:
        provider.mark_unloaded()
        return

    gc_collect_fn()
    gate = getattr(provider, "_gen_gate", None)
    if gate is None:
        clear_cache_fn()
    elif gate.try_acquire():
        try:
            clear_cache_fn()
        finally:
            gate.release()
    else:
        logging.debug(
            f"Skipping mx.clear_cache() on unload of {provider.model_id}: global generation gate busy"
        )
    provider.mark_unloaded()


def collect_mlx_metrics(provider: Any) -> Any:
    """Snapshot context usage, Metal active memory, and prefix/vision cache occupancy."""
    from ...config import ModelMetrics

    try:
        context_used = provider._get_context_used()
        context_capacity = provider._get_context_capacity() or None
        prefix_cache_mb: Optional[float] = None
        prefix_cache_entries: Optional[int] = None
        b1_cache = None
        if provider._apc is not None:
            b1_cache = getattr(provider._apc, "_heylook_b1_cache", None) or provider._apc
        if b1_cache is not None and callable(getattr(b1_cache, "stats_snapshot", None)):
            snap = b1_cache.stats_snapshot()
            if "total_bytes" in snap:
                prefix_cache_mb = round(int(snap["total_bytes"]) / (1024 * 1024), 1)
            if "entries" in snap:
                prefix_cache_entries = int(snap["entries"])
        vision_cache_mb: Optional[float] = None
        vision_cache_entries: Optional[int] = None
        vision_strategy = provider._strategies.get("vision") if hasattr(provider, "_strategies") else None
        vc = getattr(vision_strategy, "_vision_cache", None)
        if vc is not None and callable(getattr(vc, "stats", None)):
            vsnap = vc.stats()
            vision_cache_mb = round(vsnap["bytes"] / (1024 * 1024), 1)
            vision_cache_entries = int(vsnap["entries"])
        return ModelMetrics(
            context_used=context_used,
            context_capacity=context_capacity,
            context_percent=(
                round(context_used / context_capacity * 100, 1)
                if context_used is not None and context_capacity
                else None
            ),
            memory_mb=round(mx.get_active_memory() / (1024 * 1024), 1),
            memory_source="MLX active memory of the whole server process",
            requests_active=provider.active_generations,
            requests_queued=provider._gen_gate.snapshot()["waiting"],
            prefix_cache_mb=prefix_cache_mb,
            prefix_cache_entries=prefix_cache_entries,
            vision_cache_mb=vision_cache_mb,
            vision_cache_entries=vision_cache_entries,
        )
    except Exception as exc:
        logging.warning(f"Failed to get MLX metrics: {exc}")
        return ModelMetrics(requests_active=provider.active_generations)
