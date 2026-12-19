# src/heylook_llm/providers/common/prefix_snapshots.py
"""Prefix-snapshot identity, warm/export, and import helpers for MLXProvider.

Extracted from ``mlx_provider.py`` so disk snapshot serialization lives next to
``PrefixCacheStore`` and ``preset_snapshots`` rather than inside the provider
coordinator class.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import mlx.core as mx

from ..abort import AbortEvent
from . import b1_runner, mlx_stream, vlm_engine
from .generation_gate import GenerationCancelled
from .loader_routing import read_model_type
from .vlm_inputs import (
    _apply_chat_template,
    _depth_kwargs,
    protect_messages_special_tokens,
    tokenize_protected_prompt,
)


def snapshot_identity(
    provider: Any,
) -> tuple[Optional[str], dict[str, Optional[str]], Optional[int]]:
    """Derive fail-closed snapshot identity hashes and cache layer count."""
    from ...preset_snapshots import compute_checkpoint_identity

    model_path = str(provider.config.get("model_path") or "")
    tinfo = getattr(provider, "_template_info", None)
    tpl_body = (tinfo.chat_template or "") if tinfo is not None else ""
    identity = compute_checkpoint_identity(
        model_path or None,
        template_body=tpl_body or None,
        adapter_path=provider.config.get("adapter_path"),
    )
    model_type = read_model_type(model_path) if model_path else None
    layer_count: Optional[int] = None
    lm = (
        getattr(provider.model, "language_model", provider.model)
        if getattr(provider, "model", None) is not None
        else None
    )
    make_cache = getattr(lm, "make_cache", None)
    if callable(make_cache):
        try:
            caches = make_cache()
            if isinstance(caches, (list, tuple)) and caches:
                layer_count = len(caches)
        except Exception:
            layer_count = None
    return model_type, identity, layer_count


def _native_qsa_cache_class(model: Any):
    from ...models._primitives.protocol import is_native_model

    if is_native_model(model):
        from ...models._primitives.caches import get_qsa_kv_cache_class

        return get_qsa_kv_cache_class()
    return None


def preload_configured_snapshot(provider: Any) -> Optional[Dict[str, Any]]:
    """Import ``prefix_snapshot_path`` into ``provider._apc`` at load time."""
    snap_path = provider.config.get("prefix_snapshot_path")
    if not snap_path or provider._apc is None:
        return None
    from ...preset_snapshots import resolve_model_prefix_snapshot_path

    resolved_snap = resolve_model_prefix_snapshot_path(
        provider.model_id,
        snap_path,
        provider.config.get("model_path"),
    )
    mt, id_hashes, layer_count = snapshot_identity(provider)
    store = b1_runner.get_or_create_b1_cache(provider._apc)
    if store is None:
        return None
    report = store.import_snapshot(
        resolved_snap,
        expected_model_type=mt,
        expected_template_sha256=id_hashes["template_sha256"],
        expected_config_sha256=id_hashes["config_sha256"],
        expected_tokenizer_sha256=id_hashes["tokenizer_sha256"],
        expected_adapter_sha256=id_hashes["adapter_sha256"],
        expected_layer_count=layer_count,
        qsa_cache_cls=_native_qsa_cache_class(provider.model),
    )
    if report is not None:
        logging.info(
            "prefix_snapshot: loaded %s (%d tokens, backend=%s, stored=%s)",
            report["filename"],
            report["tokens"],
            report.get("backend", "cow_prefix"),
            report["stored"],
        )
    return report


def export_prefix_snapshot(provider: Any, out_path: Path | str) -> Dict[str, Any]:
    """Export the most recently cached prefix entry to a ``.safetensors`` file."""
    with provider.acquire_lease(op="export_prefix_snapshot"):
        if getattr(provider, "model", None) is None or provider._apc is None:
            raise KeyError("prefix snapshot export: model or prefix cache not initialized")

        provider._gen_gate.acquire()
        try:
            model_type, identity, _ = snapshot_identity(provider)
            store = b1_runner.get_or_create_b1_cache(provider._apc)
            if store is None:
                raise KeyError("prefix snapshot export: CoW PrefixCacheStore unavailable")
            exported = store.export_snapshot(
                out_path,
                model_id=provider.model_id,
                model_type=model_type,
                template_sha256=identity["template_sha256"],
                config_sha256=identity["config_sha256"],
                tokenizer_sha256=identity["tokenizer_sha256"],
                adapter_sha256=identity["adapter_sha256"],
            )
            exported["backend"] = "cow_prefix"
            return exported
        finally:
            provider._gen_gate.release()


def warm_and_export_prefix_snapshot(
    provider: Any,
    out_path: Path | str,
    *,
    system_prompt: str,
    reasoning_effort: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
    preset_id: Optional[str] = None,
    prompt_sha256: Optional[str] = None,
    abort_event: Optional[AbortEvent] = None,
) -> Dict[str, Any]:
    """Prefill ONLY a system-prompt prefix and export ``heylook_prefix_snapshot_v1``."""
    with provider.acquire_lease(op="warm_and_export_prefix_snapshot"):
        if getattr(provider, "model", None) is None or provider._apc is None:
            raise KeyError("prefix snapshot warm: model or APC store not initialized")
        if provider.is_diffusion:
            raise ValueError("Prefix snapshots are not supported on diffusion checkpoints")

        tok = provider.get_tokenizer()
        if tok is None:
            raise ValueError("Tokenizer unavailable for prefix snapshot warmup")

        eff_depth = (
            reasoning_effort
            if reasoning_effort is not None
            else provider.config.get("reasoning_effort")
        )
        eff_think = (
            enable_thinking
            if enable_thinking is not None
            else provider.config.get("enable_thinking")
        )
        tinfo = getattr(provider, "_template_info", None)
        depth_kw = _depth_kwargs({"reasoning_effort": eff_depth}, tinfo)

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
                model_id=provider.model_id,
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

        lm = provider.model.language_model
        model_type, identity, _ = snapshot_identity(provider)
        step_size = int(provider.config.get("prefill_step_size") or 1024)

        extra_meta: Dict[str, Any] = {"snapshot_backend": "cow_prefix"}
        if preset_id is not None:
            extra_meta["preset_id"] = preset_id
        if prompt_sha256 is not None:
            extra_meta["prompt_sha256"] = prompt_sha256

        vlm_generation_stream = mlx_stream.generation_stream
        extra_hash = vlm_engine.semantic_hash({}, provider.model, getattr(provider, "processor", None))

        with provider.generation_active():
            provider._gen_gate.acquire(
                cancel_check=abort_event.is_set if abort_event is not None else None
            )
            try:
                with mx.stream(vlm_generation_stream):
                    if not b1_runner.model_prefix_cache_supported(provider.model):
                        raise ValueError(
                            "Prefix snapshot warm: model cache layout is unsupported by PrefixCacheStore"
                        )
                    caches = b1_runner._make_model_cache(lm)
                    get_embeds = getattr(provider.model, "get_input_embeddings", None)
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
                            step_kw = (
                                b1_runner._slice_prompt_kwargs(
                                    gen_kwargs,
                                    full_len=len(prefix_ids),
                                    start=pos,
                                    stop=pos + len(chunk),
                                )
                                if hasattr(b1_runner, "_slice_prompt_kwargs")
                                else {}
                            )
                            lm(inputs=inp, inputs_embeds=chunk_embeds, cache=caches, **step_kw)
                        else:
                            lm(inputs=inp, cache=caches)
                        mx.eval([c.state for c in caches if hasattr(c, "state")])
                        pos += len(chunk)

                    store = b1_runner.get_or_create_b1_cache(provider._apc)
                    if store is None:
                        raise KeyError("prefix snapshot warm: CoW PrefixCacheStore unavailable")
                    if not store.store(prefix_ids, caches, extra_hash=extra_hash, rope_deltas=rope_deltas):
                        raise ValueError("Prefix snapshot exceeded PrefixCacheStore memory budget")
                    exported = store.export_snapshot(
                        out_path,
                        token_ids=prefix_ids,
                        extra_hash=extra_hash,
                        model_id=provider.model_id,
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
                provider._gen_gate.release()


def import_prefix_snapshot(provider: Any, snap_path: Path | str) -> Dict[str, Any]:
    """Load a ``heylook_prefix_snapshot_v1`` ``.safetensors`` file into live memory."""
    with provider.acquire_lease(op="import_prefix_snapshot"):
        if getattr(provider, "model", None) is None or provider._apc is None:
            raise KeyError("prefix snapshot import: model or prefix cache not initialized")

        model_type, identity, layer_count = snapshot_identity(provider)
        vlm_generation_stream = mlx_stream.generation_stream

        with provider.generation_active():
            provider._gen_gate.acquire()
            try:
                with mx.stream(vlm_generation_stream):
                    store = b1_runner.get_or_create_b1_cache(provider._apc)
                    if store is None:
                        raise KeyError("prefix snapshot import: CoW PrefixCacheStore unavailable")
                    return store.import_snapshot(
                        snap_path,
                        expected_model_type=model_type,
                        expected_template_sha256=identity["template_sha256"],
                        expected_config_sha256=identity["config_sha256"],
                        expected_tokenizer_sha256=identity["tokenizer_sha256"],
                        expected_adapter_sha256=identity["adapter_sha256"],
                        expected_layer_count=layer_count,
                        qsa_cache_cls=_native_qsa_cache_class(provider.model),
                    )
            finally:
                provider._gen_gate.release()
