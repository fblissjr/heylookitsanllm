"""Heylook-owned runtime optimizations for Gemma 4 target models and MTP drafters.

Speeds up both Gemma 4 31B-Dense and 26B-A4B MoE (with or without MTP) without
maintaining a fork of mlx-vlm:
- ``gemma4_qmv_multi`` / ``gemma4_qmv_fused``: dispatches multi-token
  verification projections (2 <= T <= 8) with wide output matrices (N >= 32768)
  through ``quantized_verifier``'s split-K QMV Metal kernels for both
  ``K=2816`` (26B) and ``K=5376`` (31B), bypassing upstream's ``K % 512 == 0``
  and ``QuantizedEmbedding`` exclusions. Fires on both models' 262k LM head
  and on 31B's 60 fused ``gate_proj + up_proj`` MLP pairs (43008 rows), while
  leaving narrow matrices on MLX's faster ``qmm`` path.
- Scalar RoPE offset on ``Attention`` layers: avoids per-layer
  ``mx.array(cache.offset)`` construction and CPU-GPU syncs for single-row
  unpadded caches, including transaction-safe delta tracking on
  ``BatchRotatingKVCache``.
- Cached pre-scaled norm weights on ``Router`` layers (26B MoE, 30 layers).
- Unpadded B=1 view extraction in ``LanguageModel.shared_kv_from_cache`` without
  ``left_padding.tolist()`` syncs.
- Dynamic-subclass ``Gemma4AssistantDraftModel.draft_block`` hoisting
  ``make_drafter_masks`` out of the K-step draft loop and keeping scalar
  positions free of ``.item()`` syncs across ``copy()``.
"""

import inspect
import logging
from typing import Any, Optional

from heylook_llm.models._primitives.kernels.linear_kernels import (
    ENV_8BIT_QMV,  # noqa: F401
    ENV_GEMMA4_8BIT_QMV,  # noqa: F401
    MAX_VERIFY_T,  # noqa: F401
    MIN_QMV_OUT_ROWS,
    MIN_VERIFY_T,  # noqa: F401
    N_TILE_ALIGNMENT,  # noqa: F401
    SUPPORTED_AFFINE_BITS,  # noqa: F401
    SUPPORTED_GROUP_SIZES,  # noqa: F401
    _NATIVE_8BIT_QMV_FASTER_CACHE,  # noqa: F401
    _NATIVE_8BIT_QMV_FOR_T_CACHE,  # noqa: F401
    _can_run_qmv,  # noqa: F401
    _has_additive_bias,  # noqa: F401
    _hoisted_8bit_qmv_kernel,  # noqa: F401
    _parse_8bit_qmv_override,  # noqa: F401
    _probe_8bit_qmv_min_ms,  # noqa: F401
    _quantized_module_spec,  # noqa: F401
    fuse_quantized_linears,
    native_8bit_qmv_beats_hoisted as _native_8bit_qmv_beats_hoisted,
    native_8bit_qmv_beats_hoisted_for_t,  # noqa: F401
    qmv_fused as gemma4_qmv_fused,
    qmv_multi as gemma4_qmv_multi,
    verified_one_expert_view as _verified_one_expert_view,  # noqa: F401
)

from .gemma4_vision import (
    _is_unpadded_single_row_batch_cache,
    bind_text_masks,
    mlx_sdpa_supports_window_size,
)
from .prefix_cache import detach_for_cache

_ATTENTION_CLASSES: dict[type, type] = {}
_MLP_CLASSES: dict[type, type] = {}
_ROUTER_CLASSES: dict[type, type] = {}
_DRAFTER_CLASSES: dict[type, type] = {}

_PATCH_SHARED_KV = "heylook#gemma4-shared-kv"
_PATCH_LOGITS = "heylook#gemma4-logits"
_PATCH_VERIFY_HIDDEN = "heylook#gemma4-verify-hidden"


def _is_mock(obj: Any) -> bool:
    return obj is None or "unittest.mock" in type(obj).__module__


def _scalar_rope_offset(cache):
    """Return an int RoPE offset for unpadded B=1 caches without array/sync churn.

    Keeps transaction rollback safety on ``BatchRotatingKVCache``: cached
    ``_heylook_rot_delta`` tracks ``offset[0] - _offset`` directly on the cache
    object rather than keying on ``id(left_padding)``, because
    ``_RotatingCacheTransaction.abort()`` clones array fields while keeping
    scalar fields intact.
    """
    if cache is None:
        return 0
    off = getattr(cache, "offset", None)
    if isinstance(off, int):
        return off

    import mlx.core as mx

    # If padded right-alignment lengths are active (B > 1 prompt processing),
    # invalidate any cached rotation delta before checking single-row eligibility.
    if getattr(cache, "_lengths", None) is not None:
        if hasattr(cache, "_heylook_rot_delta"):
            cache._heylook_rot_delta = None
        return mx.array(off)

    if not _is_unpadded_single_row_batch_cache(cache):
        if getattr(cache, "_heylook_rot_delta", None) is not None:
            cache._heylook_rot_delta = None
        return mx.array(off)

    # BatchKVCache (no max_size): unpadded B=1 holds offset == _idx algebraically.
    if not hasattr(cache, "max_size") and isinstance(getattr(cache, "_idx", None), int):
        return cache._idx

    rot_off = getattr(cache, "_offset", None)
    if hasattr(cache, "max_size") and isinstance(rot_off, int):
        delta = getattr(cache, "_heylook_rot_delta", None)
        if delta is None:
            if (
                cache.keys is None
                and not getattr(cache, "rotated", False)
                and rot_off == 0
            ):
                delta = 0
            else:
                delta = int(mx.array(off).reshape(-1)[0].item()) - rot_off
            cache._heylook_rot_delta = delta
        return rot_off + delta

    return mx.array(off)


def _attention_looks_compatible(attn) -> bool:
    cls = type(attn)
    try:
        params = tuple(inspect.signature(cls.__call__).parameters)
    except (TypeError, ValueError):
        return False
    if params[:6] != ("self", "x", "mask", "cache", "shared_kv", "offset"):
        return False
    required = ("q_proj", "o_proj", "q_norm", "rope", "use_k_eq_v", "n_heads", "n_kv_heads", "head_dim", "scale")
    if not all(hasattr(attn, attr) for attr in required):
        return False
    if hasattr(attn, "k_proj") and not getattr(attn, "kv_shared_only", False):
        if not (hasattr(attn, "k_norm") and hasattr(attn, "v_norm")):
            return False
        if not attn.use_k_eq_v and not hasattr(attn, "v_proj"):
            return False
    return True


def _try_fuse_attention_qkv(attn) -> bool:
    """Concatenate sibling bias-free QuantizedLinear Q/K(/V) weights into one buffer.

    Re-points each child projection's ``weight``, ``scales``, and ``biases`` to
    zero-copy slices of the fused buffer so peak weight memory stays flat while
    ``shared_kv is None`` runs a single ``mx.quantized_matmul`` instead of 2-3.
    """
    if getattr(attn, "kv_shared_only", False) or not hasattr(attn, "k_proj"):
        return False
    mods = (
        (attn.q_proj, attn.k_proj)
        if getattr(attn, "use_k_eq_v", False)
        else (attn.q_proj, attn.k_proj, getattr(attn, "v_proj", None))
    )
    if any(m is None for m in mods):
        return False
    fused = fuse_quantized_linears(mods, rebind_slices=True)
    if fused is None:
        return False
    attn._heylook_qkv_fused = (
        fused.weight,
        fused.scales,
        fused.biases,
        fused.splits,
        fused.group_size,
        fused.bits,
        fused.mode,
    )
    return True


def _bind_attention_subclass(attn, *, window_size: Optional[int] = None) -> bool:
    if not _attention_looks_compatible(attn):
        return False

    attn._heylook_sdpa_window_size = (
        int(window_size)
        if getattr(attn, "is_sliding", False)
        and isinstance(window_size, int)
        and window_size > 0
        else 0
    )
    if not hasattr(attn, "_heylook_qkv_fused"):
        _try_fuse_attention_qkv(attn)
    if getattr(attn, "_heylook_gemma4_attn", False):
        return True

    import mlx.core as mx
    from mlx_vlm.models import base as _mlx_vlm_base

    base_cls = type(attn)
    sub_cls = _ATTENTION_CLASSES.get(base_cls)
    if sub_cls is None:

        class _HeylookGemma4Attention(base_cls):
            def __call__(
                self,
                x,
                mask=None,
                cache=None,
                shared_kv=None,
                offset=None,
            ):
                batch_size, seq_len, _ = x.shape
                fused_qkv = (
                    getattr(self, "_heylook_qkv_fused", None)
                    if shared_kv is None
                    else None
                )
                if fused_qkv is not None:
                    fw, fs, fb, splits, gs, bits, mode = fused_qkv
                    qkv = mx.quantized_matmul(
                        x,
                        fw,
                        scales=fs,
                        biases=fb,
                        transpose=True,
                        group_size=gs,
                        bits=bits,
                        mode=mode,
                    )
                    parts = mx.split(qkv, splits, axis=-1)
                    queries = parts[0].reshape(
                        batch_size, seq_len, self.n_heads, self.head_dim
                    )
                    queries = self.q_norm(queries)
                    keys = parts[1].reshape(
                        batch_size, seq_len, self.n_kv_heads, self.head_dim
                    )
                    values = (
                        keys
                        if self.use_k_eq_v
                        else parts[2].reshape(
                            batch_size, seq_len, self.n_kv_heads, self.head_dim
                        )
                    )
                    offset = _scalar_rope_offset(cache)

                    keys = self.k_norm(keys).transpose(0, 2, 1, 3)
                    keys = self.rope(keys, offset=offset)

                    values = self.v_norm(values).transpose(0, 2, 1, 3)
                    if cache is not None:
                        keys, values = cache.update_and_fetch(keys, values)
                else:
                    queries = self.q_proj(x).reshape(
                        batch_size, seq_len, self.n_heads, self.head_dim
                    )
                    queries = self.q_norm(queries)

                    if shared_kv is not None:
                        keys, values = shared_kv
                    else:
                        keys = self.k_proj(x).reshape(
                            batch_size, seq_len, self.n_kv_heads, self.head_dim
                        )
                        if self.use_k_eq_v:
                            values = keys
                        else:
                            values = self.v_proj(x).reshape(
                                batch_size, seq_len, self.n_kv_heads, self.head_dim
                            )
                        offset = _scalar_rope_offset(cache)

                        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
                        keys = self.rope(keys, offset=offset)

                        values = self.v_norm(values).transpose(0, 2, 1, 3)
                        if cache is not None:
                            keys, values = cache.update_and_fetch(keys, values)

                queries = queries.transpose(0, 2, 1, 3)
                queries = self.rope(queries, offset=offset)

                sdpa_ws = getattr(self, "_heylook_sdpa_window_size", 0)
                if (
                    sdpa_ws > 0
                    and getattr(self, "is_sliding", False)
                    and isinstance(mask, str)
                    and mask == "causal"
                    and mlx_sdpa_supports_window_size()
                    and (
                        cache is None
                        or (
                            not hasattr(cache, "bits")
                            and not hasattr(cache, "decode_attention")
                        )
                    )
                ):
                    output = mx.fast.scaled_dot_product_attention(
                        queries,
                        keys,
                        values,
                        scale=self.scale,
                        mask="causal",
                        window_size=sdpa_ws,
                    )
                else:
                    output = _mlx_vlm_base.scaled_dot_product_attention(
                        queries, keys, values, cache=cache, scale=self.scale, mask=mask
                    )
                output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
                return self.o_proj(output), (keys, values), offset

        _HeylookGemma4Attention.__name__ = base_cls.__name__
        _HeylookGemma4Attention.__qualname__ = base_cls.__qualname__
        _HeylookGemma4Attention.__module__ = base_cls.__module__
        _ATTENTION_CLASSES[base_cls] = _HeylookGemma4Attention
        sub_cls = _HeylookGemma4Attention

    attn.__class__ = sub_cls
    attn._heylook_gemma4_attn = True
    return True


def _bind_mlp_subclass(
    mlp, *, min_out_rows: int, skip_8bit_qmv: bool = False
) -> bool:
    import mlx.nn as nn

    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if not (
        isinstance(gate_proj, nn.QuantizedLinear)
        and isinstance(up_proj, nn.QuantizedLinear)
        and down_proj is not None
    ):
        return False
    if (
        skip_8bit_qmv
        and getattr(gate_proj, "bits", None) == 8
        and getattr(up_proj, "bits", None) == 8
    ):
        return False
    total_n = int(gate_proj.weight.shape[0]) + int(up_proj.weight.shape[0])
    if total_n < min_out_rows:
        return False

    mlp._heylook_mlp_min_out_rows = min_out_rows
    if getattr(mlp, "_heylook_gemma4_mlp", False):
        return True

    try:
        from mlx_vlm.models.gemma4.language import geglu
    except ImportError:
        return False

    base_cls = type(mlp)
    sub_cls = _MLP_CLASSES.get(base_cls)
    if sub_cls is None:

        class _HeylookGemma4MLP(base_cls):
            def __call__(self, x):
                threshold = getattr(self, "_heylook_mlp_min_out_rows", MIN_QMV_OUT_ROWS)
                fused = gemma4_qmv_fused(
                    (self.gate_proj, self.up_proj), x, min_out_rows=threshold
                )
                if fused is not None:
                    gate, up = fused
                    return self.down_proj(geglu(gate, up))
                return super().__call__(x)

        _HeylookGemma4MLP.__name__ = base_cls.__name__
        _HeylookGemma4MLP.__qualname__ = base_cls.__qualname__
        _HeylookGemma4MLP.__module__ = base_cls.__module__
        _MLP_CLASSES[base_cls] = _HeylookGemma4MLP
        sub_cls = _HeylookGemma4MLP

    mlp.__class__ = sub_cls
    mlp._heylook_gemma4_mlp = True
    return True


def _bind_router_subclass(router) -> bool:
    if getattr(router, "_heylook_gemma4_router", False):
        return True
    required = ("eps", "proj", "scale", "per_expert_scale", "_root_size", "config")
    if not all(hasattr(router, attr) for attr in required) or not hasattr(
        router.config, "top_k_experts"
    ):
        return False

    import mlx.core as mx

    base_cls = type(router)
    sub_cls = _ROUTER_CLASSES.get(base_cls)
    if sub_cls is None:

        class _HeylookGemma4Router(base_cls):
            def __call__(self, x):
                scale = self.scale
                root_size = self._root_size
                if (
                    getattr(self, "_heylook_scale_id", None) != id(scale)
                    or getattr(self, "_heylook_root_size", None) != root_size
                ):
                    norm_weight = scale * root_size
                    detach_for_cache(norm_weight)
                    self._heylook_scaled_norm_weight = norm_weight
                    self._heylook_scale_id = id(scale)
                    self._heylook_root_size = root_size
                else:
                    norm_weight = self._heylook_scaled_norm_weight

                x = mx.fast.rms_norm(x, norm_weight, self.eps)
                expert_scores = self.proj(x)
                top_k = self.config.top_k_experts
                top_k_indices = mx.stop_gradient(
                    mx.argpartition(expert_scores, kth=-top_k, axis=-1)[..., -top_k:]
                )
                top_k_weights = mx.take_along_axis(
                    expert_scores, top_k_indices, axis=-1
                )
                top_k_weights = mx.softmax(top_k_weights, axis=-1, precise=True)
                top_k_weights = top_k_weights * self.per_expert_scale[top_k_indices]
                return top_k_indices, top_k_weights

        _HeylookGemma4Router.__name__ = base_cls.__name__
        _HeylookGemma4Router.__qualname__ = base_cls.__qualname__
        _HeylookGemma4Router.__module__ = base_cls.__module__
        _ROUTER_CLASSES[base_cls] = _HeylookGemma4Router
        sub_cls = _HeylookGemma4Router

    router.__class__ = sub_cls
    router._heylook_gemma4_router = True
    return True


def bind_gemma4_text_layers(
    text_model,
    *,
    min_out_rows: int = MIN_QMV_OUT_ROWS,
    skip_8bit_qmv: bool = False,
) -> bool:
    """Bind per-layer Gemma 4 Attention, wide MLP, and Router fast paths."""
    if _is_mock(text_model):
        return False
    layers = getattr(text_model, "layers", None)
    if not isinstance(layers, list) or not layers:
        return False

    window_size = getattr(text_model, "window_size", None)
    bound_any = False
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and ".gemma4." in type(attn).__module__:
            if _bind_attention_subclass(attn, window_size=window_size):
                bound_any = True
            else:
                logging.warning(
                    "gemma4 attention fast path stood down: unexpected Attention shape"
                )
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and ".gemma4." in type(mlp).__module__:
            if _bind_mlp_subclass(
                mlp, min_out_rows=min_out_rows, skip_8bit_qmv=skip_8bit_qmv
            ):
                bound_any = True
        router = getattr(layer, "router", None)
        if router is not None and ".gemma4." in type(router).__module__:
            if _bind_router_subclass(router):
                bound_any = True
            else:
                logging.warning(
                    "gemma4 router fast path stood down: unexpected Router shape"
                )
    return bound_any


def _bind_logits_from_hidden(
    lm, *, min_out_rows: int, skip_8bit_qmv: bool = False
) -> bool:
    text_model = getattr(lm, "model", None)
    embed = getattr(text_model, "embed_tokens", None)
    if embed is None:
        return False
    if skip_8bit_qmv and getattr(embed, "bits", None) == 8:
        return True

    lm._heylook_min_out_rows = min_out_rows
    current = getattr(lm, "logits_from_hidden", None)
    if getattr(getattr(current, "__func__", None), "_heylook_patch", None) == _PATCH_LOGITS:
        return True
    if not callable(current) or tuple(inspect.signature(current).parameters) != ("hidden",):
        return False
    try:
        from mlx_vlm.models.gemma4.language import logit_softcap
    except ImportError:
        return False

    def logits_from_hidden(self, hidden):
        threshold = getattr(self, "_heylook_min_out_rows", MIN_QMV_OUT_ROWS)
        logits = gemma4_qmv_multi(
            self.model.embed_tokens, hidden, min_out_rows=threshold
        )
        if logits is None:
            logits = self.model.embed_tokens.as_linear(hidden)
        if self.final_logit_softcapping is not None:
            logits = logit_softcap(self.final_logit_softcapping, logits)
        return logits

    from .weak_binding import bind_weak_method

    setattr(logits_from_hidden, "_heylook_patch", _PATCH_LOGITS)
    lm.logits_from_hidden = bind_weak_method(lm, logits_from_hidden)
    return True


def _extract_unpadded_single_row_kv(cache):
    import mlx.core as mx
    from mlx_vlm.models.cache import BatchRotatingKVCache

    if isinstance(cache, BatchRotatingKVCache):
        if cache.rotated:
            if cache.keys.shape[2] != cache.max_size:
                return None
            origin = cache._idx % cache.max_size
            if origin == 0:
                return cache.keys, cache.values
            return (
                mx.roll(cache.keys, -origin, axis=2),
                mx.roll(cache.values, -origin, axis=2),
            )
        end = cache._idx
        start = max(0, end - cache.max_size)
        return cache.keys[..., start:end, :], cache.values[..., start:end, :]
    return cache.keys[..., : cache._idx, :], cache.values[..., : cache._idx, :]


def slice_gemma4_maskless_swa(
    shared: dict[str, Any], *, position: int, window: Optional[int]
) -> dict[str, Any]:
    """Trim sliding-attention shared KV to ``window - 1`` once ``position > window``.

    Once decoded/prefill position exceeds ``sliding_window``, ``make_drafter_masks``
    maps ``local_query_offset = window`` over ``window`` keys and masks key index
    ``0`` to ``-inf`` (distance ``== window``). Slicing to ``window - 1`` keys drops
    only that masked-out slot so ``bidirectional_swa_mask`` returns ``None`` and SDPA
    runs maskless.
    """
    if not shared or not window or int(window) <= 1:
        return shared
    win = int(window)
    kv = shared.get("sliding_attention")
    if kv is None:
        return shared
    keys, values = kv
    if keys is None or values is None or int(position) <= win:
        return shared
    klen = int(keys.shape[2])
    keep = win - 1 if klen >= win else 0
    if not keep or klen == keep:
        return shared
    out = dict(shared)
    out["sliding_attention"] = (keys[..., -keep:, :], values[..., -keep:, :])
    return out


def _bind_shared_kv_from_cache(lm) -> bool:
    current = getattr(lm, "shared_kv_from_cache", None)
    if getattr(getattr(current, "__func__", None), "_heylook_patch", None) == _PATCH_SHARED_KV:
        return True
    if not callable(current) or tuple(inspect.signature(current).parameters) != ("caches",):
        return False

    from mlx_vlm.models.cache import (
        BatchKVCache,
        BatchRotatingKVCache,
        BufferedRotatingKVCache,
        KVCache,
        RotatingKVCache,
    )

    from .weak_binding import bind_weak_method, unwrap_upstream

    upstream_fn, upstream_needs_self = unwrap_upstream(lm, current)

    def _call_upstream(lm_self, caches):
        return upstream_fn(lm_self, caches) if upstream_needs_self else upstream_fn(caches)

    def shared_kv_from_cache(self, caches):
        selected = {
            layer.layer_type: cache
            for layer, cache in zip(self.model.layers, caches)
            if cache is not None
        }
        shared = {}
        for layer_type, cache in selected.items():
            if isinstance(cache, (BatchKVCache, BatchRotatingKVCache)):
                if cache.keys is None or cache.values is None:
                    continue
                if not _is_unpadded_single_row_batch_cache(cache):
                    return _call_upstream(self, caches)
                kv = _extract_unpadded_single_row_kv(cache)
                if kv is None:
                    return _call_upstream(self, caches)
                shared[layer_type] = kv
            elif isinstance(cache, BufferedRotatingKVCache):
                if int(getattr(cache, "keep", 0) or 0) != 0:
                    return _call_upstream(self, caches)
                if cache.keys is None or cache.values is None:
                    continue
                if isinstance(cache.keys, tuple) or isinstance(cache.values, tuple):
                    return _call_upstream(self, caches)
                end = int(cache._idx)
                start = max(0, end - int(cache.max_size))
                shared[layer_type] = (
                    cache.keys[..., start:end, :],
                    cache.values[..., start:end, :],
                )
            elif isinstance(cache, RotatingKVCache):
                if cache.keys is None or cache.values is None:
                    continue
                if isinstance(cache.keys, tuple) or isinstance(cache.values, tuple):
                    return _call_upstream(self, caches)
                keys, values = cache.state[:2]
                if keys is None or values is None:
                    continue
                keys = cache._temporal_order(keys)
                values = cache._temporal_order(values)
                max_sz = int(cache.max_size)
                shared[layer_type] = (
                    keys[..., -max_sz:, :],
                    values[..., -max_sz:, :],
                )
            elif isinstance(cache, KVCache):
                if cache.keys is None or cache.values is None:
                    continue
                if isinstance(cache.keys, tuple) or isinstance(cache.values, tuple):
                    return _call_upstream(self, caches)
                keys, values = cache.state[:2]
                if keys is None or values is None:
                    continue
                shared[layer_type] = (keys, values)
            else:
                return _call_upstream(self, caches)
        return shared

    setattr(shared_kv_from_cache, "_heylook_patch", _PATCH_SHARED_KV)
    setattr(shared_kv_from_cache, "_heylook_upstream", upstream_fn)
    lm.shared_kv_from_cache = bind_weak_method(lm, shared_kv_from_cache)
    return True


class _FastB1RotatingTransaction:
    """Zero-copy single-row BatchRotatingKVCache transaction for N > 1 verify."""

    def __init__(self, cache, length: int):
        import mlx.core as mx

        self.cache = cache
        self.length = int(length)
        self.update = cache.update_and_fetch
        if "update_and_fetch" in cache.__dict__:
            raise RuntimeError("A rotating cache transaction is already active.")
        self.original = {
            name: (
                mx.array(value)
                if isinstance(value, mx.array) and name not in ("keys", "values")
                else value
            )
            for name, value in cache.__dict__.items()
        }
        self._updates = []
        cache.update_and_fetch = self

    def __call__(self, keys, values):
        self._updates.append((keys, values))
        return self.update(keys, values)

    def validate(self, lengths):
        if len(set(lengths)) > 1:
            raise RuntimeError("This rotating cache requires uniform acceptance.")

    def abort(self):
        self.cache.__dict__.clear()
        self.cache.__dict__.update(self.original)
        self._updates.clear()

    def commit(self, lengths, length):
        import mlx.core as mx

        cache = self.cache
        if "update_and_fetch" in self.original:
            cache.update_and_fetch = self.original["update_and_fetch"]
        else:
            cache.__dict__.pop("update_and_fetch", None)
        keep = int(lengths[0]) if lengths else 0
        if (
            len(lengths) == 1
            and 1 <= keep <= length
            and len(self._updates) == 1
            and int(self._updates[0][0].shape[2]) == length
        ):
            drop = length - keep
            if drop > 0:
                new_idx = cache._idx - drop
                cache.keys = cache.keys[..., :new_idx, :]
                cache.values = cache.values[..., :new_idx, :]
                cache._idx = new_idx
                cache._offset -= drop
                cache.offset = cache.offset - drop
                cache.keys = mx.depends(cache.keys, (cache.left_padding, cache.offset))
            self._updates.clear()
            return
        updates = self._updates[:]
        self.abort()
        if keep <= 0:
            return
        ragged = len(set(lengths)) > 1
        if ragged:
            cache.prepare(
                lengths=lengths,
                right_padding=[max(lengths) - value for value in lengths],
            )
        rem = max(lengths)
        for keys, values in updates:
            count = min(rem, int(keys.shape[2]))
            if count:
                cache.update_and_fetch(keys[..., :count, :], values[..., :count, :])
                rem -= count
            if not rem:
                break
        if ragged:
            cache.finalize()


def _bind_speculative_verify_hidden(lm) -> bool:
    current = getattr(lm, "speculative_verify_hidden", None)
    if getattr(getattr(current, "__func__", None), "_heylook_patch", None) == _PATCH_VERIFY_HIDDEN:
        return True
    if not callable(current) or tuple(inspect.signature(current).parameters) != (
        "inputs",
        "cache",
    ):
        return False
    try:
        from mlx_vlm.models.cache import BatchRotatingKVCache, BufferedRotatingKVCache
        from mlx_vlm.speculative import cache_state as cs
    except ImportError:
        return False

    from .weak_binding import bind_weak_method, unwrap_upstream

    upstream_fn, upstream_needs_self = unwrap_upstream(lm, current)

    def speculative_verify_hidden(self, inputs, cache):
        length = int(inputs.shape[1]) if getattr(inputs, "ndim", 0) == 2 else 0
        if (
            getattr(inputs, "ndim", 0) == 2
            and int(inputs.shape[0]) == 1
            and length > 1
        ):
            leaves = tuple({id(c): c for c in cs.iter_leaf_caches(cache or ())}.values())
            if all(
                not isinstance(c, BatchRotatingKVCache)
                or (
                    type(c) is BatchRotatingKVCache
                    and getattr(c, "_lengths", None) is None
                    and "update_and_fetch" not in c.__dict__
                    and _is_unpadded_single_row_batch_cache(c)
                )
                for c in leaves
            ):
                entries = []
                positions = {}
                tx = cs.SpeculativeCacheTransaction(entries, positions, leaves, length)
                shared_kv = {}
                try:
                    for c in leaves:
                        start = getattr(c, "start_speculation", None)
                        if callable(start):
                            entries.append((c, start(length)))
                        elif type(c) is BatchRotatingKVCache:
                            tx._rotating[id(c)] = _FastB1RotatingTransaction(c, length)
                        elif isinstance(c, cs.RotatingKVCache) and not (
                            isinstance(c, BufferedRotatingKVCache)
                            and getattr(c, "keep", 0) == 0
                        ):
                            tx._rotating[id(c)] = cs._RotatingCacheTransaction(c)
                        else:
                            rp = cs._cache_position_reader(c)
                            if rp is not None and callable(getattr(c, "trim", None)):
                                positions[id(c)] = (c, rp, rp())
                    hidden = self.model(
                        inputs,
                        cache=cache,
                        shared_kv_sink=shared_kv,
                        skip_final_norm=True,
                    )
                    return hidden, shared_kv, tx
                except BaseException:
                    tx.abort()
                    raise
        return upstream_fn(self, inputs, cache) if upstream_needs_self else upstream_fn(inputs, cache)

    setattr(speculative_verify_hidden, "_heylook_patch", _PATCH_VERIFY_HIDDEN)
    setattr(speculative_verify_hidden, "_heylook_upstream", upstream_fn)
    lm.speculative_verify_hidden = bind_weak_method(lm, speculative_verify_hidden)
    return True


def bind_gemma4_runtime(
    model, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> bool:
    """Bind all heylook-owned Gemma 4 runtime optimizations onto a target model."""
    if getattr(model, "_heylook_native_model", False) or getattr(
        getattr(model, "language_model", None), "_heylook_native_model", False
    ):
        return bool(
            getattr(getattr(model, "language_model", None), "_heylook_gemma4_runtime", True)
        )
    bind_text_masks(model)

    import mlx.core as mx

    if not isinstance(getattr(mx, "array", None), type):
        return False
    lm = getattr(model, "language_model", None)
    text_model = getattr(lm, "model", None)
    if _is_mock(lm) or _is_mock(text_model):
        return False
    if ".gemma4." not in type(text_model).__module__:
        return False

    embed = getattr(text_model, "embed_tokens", None)
    skip_8bit_qmv = (
        min_out_rows == MIN_QMV_OUT_ROWS and _native_8bit_qmv_beats_hoisted(embed=embed)
    )
    if skip_8bit_qmv:
        logging.info(
            "gemma4 runtime: native MLX 8-bit quantized_matmul beat hoisted QMV on T=5 probe; "
            "using native path for 8-bit wide MLPs and LM head"
        )

    layers_ok = bind_gemma4_text_layers(
        text_model, min_out_rows=min_out_rows, skip_8bit_qmv=skip_8bit_qmv
    )
    logits_ok = _bind_logits_from_hidden(
        lm, min_out_rows=min_out_rows, skip_8bit_qmv=skip_8bit_qmv
    )
    kv_ok = _bind_shared_kv_from_cache(lm)
    verify_ok = _bind_speculative_verify_hidden(lm)
    if not (logits_ok and kv_ok):
        logging.warning(
            "gemma4 runtime fast path stood down on language_model (logits=%s, shared_kv=%s)",
            logits_ok,
            kv_ok,
        )
    lm._heylook_gemma4_runtime = bool(logits_ok)
    return bool(layers_ok or logits_ok or kv_ok or verify_ok)


def _drafter_looks_compatible(drafter) -> bool:
    try:
        params = tuple(inspect.signature(type(drafter).draft_block).parameters)
    except (TypeError, ValueError):
        return False
    if params != (
        "self",
        "last_bonus",
        "hidden",
        "cache",
        "block_size",
        "sampler",
        "token_dtype",
        "greedy",
    ):
        return False
    text_cfg = getattr(getattr(drafter, "config", None), "text_config", None)
    inner = getattr(drafter, "model", None)
    return (
        hasattr(drafter, "pre_projection")
        and hasattr(drafter, "post_projection")
        and hasattr(text_cfg, "sliding_window")
        and isinstance(getattr(inner, "layers", None), list)
        and callable(getattr(inner, "norm", None))
        and hasattr(inner, "embed_tokens")
    )


def bind_gemma4_drafter(
    drafter, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> bool:
    """Bind per-instance Gemma 4 MTP drafter optimizations via cached subclassing.

    Dynamic subclassing survives ``copy.copy(draft)`` in ``MTPBatch.__init__``
    without mutating upstream ``Gemma4AssistantDraftModel`` globally.
    """
    if _is_mock(drafter):
        return False
    if getattr(drafter, "_heylook_native_model", False):
        return True
    if ".gemma4_assistant." not in type(drafter).__module__:
        return False
    if getattr(drafter, "_heylook_gemma4_drafter", False):
        return True
    if not _drafter_looks_compatible(drafter):
        logging.warning(
            "gemma4 drafter fast path stood down: drafter is not the shape it was written for"
        )
        return False

    try:
        import mlx.core as mx
        from mlx_vlm.speculative.drafters.gemma4_assistant import masks as drafter_masks
    except ImportError:
        return False

    make_drafter_masks = getattr(drafter_masks, "make_drafter_masks", None)
    if not callable(make_drafter_masks):
        return False

    bind_gemma4_text_layers(drafter.model, min_out_rows=min_out_rows)

    base_cls = type(drafter)
    sub_cls = _DRAFTER_CLASSES.get(base_cls)
    if sub_cls is None:

        class _HeylookGemma4DraftModel(base_cls):
            def draft_block(
                self,
                last_bonus,
                hidden,
                cache,
                block_size: int,
                sampler,
                token_dtype: mx.Dtype = mx.int32,
                greedy: bool = False,
            ) -> mx.array:
                if hasattr(sampler, "_heylook_pending_draft"):
                    sampler._heylook_pending_draft = None
                eff_greedy = bool(greedy or getattr(sampler, "_heylook_greedy", False))
                pos = self._position
                is_single_pos = isinstance(pos, int) or getattr(pos, "shape", None) == (1,)
                is_single_bonus = (
                    isinstance(last_bonus, int)
                    or getattr(last_bonus, "shape", None) == (1,)
                )
                if (
                    self._shared_kv is None
                    or self._input_embed is None
                    or block_size <= 1
                    or not is_single_pos
                    or not is_single_bonus
                    or getattr(hidden, "shape", (0,))[0] != 1
                ):
                    return super().draft_block(
                        last_bonus,
                        hidden,
                        cache,
                        block_size,
                        sampler,
                        token_dtype=token_dtype,
                        greedy=eff_greedy,
                    )

                del cache
                pos_offset = pos if isinstance(pos, int) else int(pos.item())
                shared_kv = self._shared_kv
                tok = (
                    mx.array([[last_bonus]], dtype=token_dtype)
                    if isinstance(last_bonus, int)
                    else last_bonus[:, None].astype(token_dtype)
                )
                h_prev = hidden
                tokens = []
                q_rows = []
                masks = None
                sliding_window = self.config.text_config.sliding_window
                kv_valid_len = self._kv_valid_len

                for step in range(block_size - 1):
                    tok_embed = self._input_embed(tok) * self._input_embed_scale
                    inputs_embeds = mx.concatenate([tok_embed, h_prev], axis=-1)
                    h = self.pre_projection(inputs_embeds)
                    if masks is None:
                        masks = drafter_masks.make_drafter_masks(
                            shared_kv,
                            query_len=h.shape[1],
                            query_offset=pos_offset,
                            sliding_window=sliding_window,
                            dtype=h.dtype,
                            kv_valid_len=kv_valid_len,
                        )
                    for layer in self.model.layers:
                        h, _, _ = layer(
                            h,
                            mask=masks[layer.layer_type],
                            cache=None,
                            per_layer_input=None,
                            shared_kv=shared_kv[layer.layer_type],
                            offset=pos_offset,
                        )
                    h = self.model.norm(h)
                    h_prev = self.post_projection(h)
                    if eff_greedy and self.masked_embedding is not None:
                        tok = self.masked_embedding.argmax(
                            h, self.model.embed_tokens.weight
                        )
                    else:
                        logits = (
                            self._lm_head_fn(h)
                            if self._lm_head_fn is not None
                            else self.model.embed_tokens.as_linear(h)
                        )
                        if eff_greedy:
                            tok = mx.argmax(logits, axis=-1).astype(token_dtype)
                        else:
                            from .speculative_verify import sample_draft_from_logits

                            tok, q_entry = sample_draft_from_logits(
                                logits, sampler=sampler, token_dtype=token_dtype
                            )
                            if tok is not None:
                                if q_entry is not None:
                                    q_rows.append(q_entry)
                            else:
                                tok = sampler(logits)
                    tokens.append(tok)

                out_toks = mx.concatenate(tokens, axis=1)
                if q_rows:
                    from .samplers import stack_captured_q

                    q_mat = stack_captured_q(q_rows)
                    if q_mat is not None:
                        sampler._heylook_pending_draft = (out_toks, q_mat)
                return out_toks

        _HeylookGemma4DraftModel.__name__ = base_cls.__name__
        _HeylookGemma4DraftModel.__qualname__ = base_cls.__qualname__
        _HeylookGemma4DraftModel.__module__ = base_cls.__module__
        _DRAFTER_CLASSES[base_cls] = _HeylookGemma4DraftModel
        sub_cls = _HeylookGemma4DraftModel

    drafter.__class__ = sub_cls
    drafter._heylook_gemma4_drafter = True
    return True
