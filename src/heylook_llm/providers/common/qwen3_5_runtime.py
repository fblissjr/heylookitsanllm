"""Heylook-owned runtime optimizations for Qwen 3.5 / 3.8 models and vision towers.

Speeds up dense and MoE Qwen 3.5/3.8 checkpoints (with or without MTP) without
maintaining a fork of mlx-vlm:
- Fast B=1 speculative verify path: replaces upstream's ``T``-step SDPA
  concat loop with a single batched ``mask="causal"`` SDPA call (`sdpa_split`
  on Metal) and dispatches 8-bit affine projections adaptively per ``T`` via
  ``native_8bit_qmv_beats_hoisted_for_t`` (`_hoisted_8bit_qmv_kernel` when it
  beats native ``quantized_matmul``, native ``qmv_mma`` once ``T`` crosses the
  hardware threshold).
- Vision tower fast path (`qwen3_vl` / `qwen3_5`): keeps grid interpolation on
  GPU instead of 8 host ``.tolist()`` round-trips per call, precomputes rotary
  ``cos``/``sin`` and ``cu_seqlens`` splits once outside the 27-block loop, and
  avoids ``mx.split``/``mx.concatenate`` on single-image inputs.

Qwen4 (``qwen4_exp`` / ``qwen4_moe``) subclasses Qwen 3.5's gated-delta layers
and the Qwen3-VL vision tower, so it takes the vision fast path from here
(the gated-delta layers run mlx-vlm's own kernels). Its decoder layout differs (hyper-connection streams, sparse
attention with an indexer, an n-gram embedding layer), so the verify binding
and the suffix-embed shortcut are never attempted on it: see
``_bind_qwen4_shared``. Its own verify and decode path get five guarded
improvements: ``bind_qwen4_hc_verify`` keeps hyper-connection projections on
MLX's quantized matmul at load-time-proven row-exact widths;
``install_qwen4_qsa_trim_preserve`` keeps valid pooled QSA indexer blocks across
speculative trims; ``install_qwen4_qsa_single_rope`` drops the QSA indexer's
throwaway duplicate MRoPE launch; ``bind_qwen4_dense_verify_sdpa`` replaces the
per-token dense verify SDPA loop at ``2 < T <= rows`` where load-time checked
row-exact; and ``install_qwen4_ple_fast_path`` computes small-``T`` PLE n-gram
hashes on CPU and replaces per-shard scatter-adds with direct concatenation.
"""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache, wraps
import inspect
import logging
import os
from types import SimpleNamespace
from typing import Any, Optional

from .gemma4_runtime import (
    MAX_VERIFY_T,
    MIN_VERIFY_T,
    _has_additive_bias,
    gemma4_qmv_fused,
    gemma4_qmv_multi,
    native_8bit_qmv_beats_hoisted_for_t,
)

_PATCH_VERIFY = "heylook#qwen3_5-verify"
_PATCH_LOGITS = "heylook#qwen3_5-logits"
_PATCH_ARGMAX = "heylook#qwen3_5-argmax"
PATCH_QWEN4_HC_VERIFY = "heylook#qwen4-hc-verify"
QWEN4_HC_PARAMS = ("self", "module", "hidden_states")
# The projections of one hyper-connection module; the output mixer has no
# ``block_inject_weight``.
QWEN4_HC_PROJECTIONS = (
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
)
QWEN4_HC_ROWS_ATTR = "_heylook_hc_plain_rows"
QWEN4_HC_DTYPE_ATTR = "_heylook_hc_plain_dtype"
PATCH_QWEN4_HC_FUSED = "heylook#qwen4-hc-fused-down-inject"
QWEN4_HC_FUSED_ATTR = "_heylook_hc_fused"
QWEN4_HC_FUSED_ROWS_ATTR = "_heylook_hc_fused_rows"
QWEN4_HC_FUSED_DTYPE_ATTR = "_heylook_hc_fused_dtype"
PATCH_QWEN4_QSA_TRIM = "heylook#qwen4-qsa-trim"
PATCH_QWEN4_QSA_SINGLE_ROPE = "heylook#qwen4-qsa-single-rope"
PATCH_QWEN4_QSA_SELECT_FAST = "heylook#qwen4-qsa-select-fast"
PATCH_QWEN4_MTP_INDEX_SHARE = "heylook#qwen4-mtp-index-share"
PATCH_QWEN4_DENSE_VERIFY_SDPA = "heylook#qwen4-dense-verify-sdpa"
PATCH_QWEN4_PLE_FAST = "heylook#qwen4-ple-fast"
PATCH_NATIVE_GDN = "heylook#native-gated-delta"
QWEN4_SDPA_ROWS_ATTR = "_heylook_qsa_sdpa_rows"
QWEN4_SDPA_DTYPE_ATTR = "_heylook_qsa_sdpa_dtype"
QWEN4_ATTN_PARAMS = (
    "self",
    "attention",
    "x",
    "mask",
    "cache",
    "position_ids",
    "position_embeddings",
)

_QWEN_LM_MODULES = (
    ".qwen3_5.",
    ".qwen3_5_moe.",
    ".qwen3_5_text.",
    ".qwen3_5_moe_text.",
)
# Qwen4's language model lives in ``qwen4_exp`` for every Qwen4 model_type
# (``qwen4_moe`` re-exports it). Kept apart from ``_QWEN_LM_MODULES`` on
# purpose: that tuple also drives ``_bind_qwen3_5_verify``.
_QWEN4_LM_MODULES = (".qwen4_exp.",)
_QWEN4_VISION_MODULES = (".qwen4_exp.vision",)
_QWEN_VISION_MODULES = (
    ".qwen3_5.vision",
    ".qwen3_vl.vision",
    ".qwen3_5_moe.vision",
) + _QWEN4_VISION_MODULES

_VISION_CLASSES: dict[type, type] = {}


def _is_mock(obj: Any) -> bool:
    return obj is None or "unittest.mock" in type(obj).__module__


def _is_8bit_affine_unbiased(linear, x_dtype) -> bool:
    import mlx.nn as nn

    if not isinstance(linear, nn.QuantizedLinear):
        return False
    if (
        getattr(linear, "bits", None) != 8
        or getattr(linear, "mode", None) != "affine"
        or _has_additive_bias(linear)
    ):
        return False
    scales = getattr(linear, "scales", None)
    biases = getattr(linear, "biases", None)
    return (
        scales is not None
        and biases is not None
        and scales.dtype == x_dtype
        and biases.dtype == x_dtype
    )


def _verify_linear(verifier, linear, x, *, native_wins: bool):
    if _is_8bit_affine_unbiased(linear, x.dtype):
        if native_wins:
            return linear(x)
        out = gemma4_qmv_multi(linear, x, min_out_rows=1)
        if out is not None:
            return out
    return verifier._linear(linear, x)


def _verify_linears(verifier, linears, x, *, native_wins: bool):
    if len(linears) <= 4 and all(_is_8bit_affine_unbiased(l, x.dtype) for l in linears):
        if native_wins:
            return tuple(l(x) for l in linears)
        out = gemma4_qmv_fused(tuple(linears), x, min_out_rows=1)
        if out is not None:
            return out
    return verifier._linears(linears, x)


def _qwen3_5_lm_looks_compatible(lm) -> bool:
    if _is_mock(lm):
        return False
    mod = type(lm).__module__
    if not any(tag in mod for tag in _QWEN_LM_MODULES):
        return False
    for name, params in (
        ("speculative_verify_hidden", ("inputs", "cache")),
        ("speculative_logits_from_hidden", ("hidden",)),
        ("speculative_argmax_from_hidden", ("hidden",)),
    ):
        fn = getattr(lm, name, None)
        try:
            if not callable(fn) or tuple(inspect.signature(fn).parameters) != params:
                return False
        except (TypeError, ValueError):
            return False

    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None)
    if (
        inner is None
        or not isinstance(layers, list)
        or not layers
        or not callable(getattr(inner, "embed_tokens", None))
        or not callable(getattr(inner, "norm", None))
        or not isinstance(getattr(inner, "fa_idx", None), int)
        or not isinstance(getattr(inner, "ssm_idx", None), int)
        or getattr(lm, "args", None) is None
    ):
        return False

    for layer in layers:
        if not hasattr(layer, "is_linear"):
            return False
        if not all(
            hasattr(layer, attr)
            for attr in ("input_layernorm", "post_attention_layernorm", "mlp")
        ):
            return False
        if layer.is_linear:
            la = getattr(layer, "linear_attn", None)
            req = (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "conv_kernel_size",
                "conv_dim",
                "conv1d",
                "key_dim",
                "num_k_heads",
                "num_v_heads",
                "head_k_dim",
                "head_v_dim",
                "_normalize_qk",
                "A_log",
                "dt_bias",
                "norm",
                "out_proj",
            )
            if la is None or not all(hasattr(la, a) for a in req):
                return False
        else:
            sa = getattr(layer, "self_attn", None)
            req = (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "_prepare_projected_qkv",
                "scale",
                "rotary_emb",
            )
            if sa is None or not all(hasattr(sa, a) for a in req):
                return False
    return True


def _bind_qwen3_5_verify(lm) -> bool:
    if not _qwen3_5_lm_looks_compatible(lm):
        return False

    cur_verify = getattr(lm, "speculative_verify_hidden", None)
    if getattr(getattr(cur_verify, "__func__", None), "_heylook_patch", None) == _PATCH_VERIFY:
        return True

    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.activations import swiglu
        from mlx_vlm.models.base import (
            cache_position_offset,
            scaled_dot_product_attention,
        )
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from mlx_vlm.models.qwen3_5 import language as qwen_lang
        from mlx_vlm.speculative.cache_state import (
            iter_leaf_caches,
            start_speculative_cache,
        )
    except ImportError:
        return False

    verifier = getattr(qwen_lang, "_EXACT_SPECULATIVE_VERIFIER", None)
    advance_lengths_info = getattr(qwen_lang, "_qwen3_5_advance_lengths_info", None)
    gdn_update = getattr(qwen_lang, "gated_delta_update", None)
    if verifier is None or not callable(advance_lengths_info) or not callable(gdn_update):
        return False

    from .weak_binding import bind_weak_method, unwrap_upstream

    upstream_verify_fn, verify_needs_self = unwrap_upstream(lm, cur_verify)
    upstream_logits_fn, logits_needs_self = unwrap_upstream(lm, lm.speculative_logits_from_hidden)
    upstream_argmax_fn, argmax_needs_self = unwrap_upstream(lm, lm.speculative_argmax_from_hidden)

    def _can_run_fast_b1(lm_self, inputs, cache) -> bool:
        if (
            getattr(inputs, "ndim", 0) != 2
            or int(inputs.shape[0]) != 1
            or not (MIN_VERIFY_T <= int(inputs.shape[1]) <= MAX_VERIFY_T)
        ):
            return False
        if not cache or len(cache) != len(lm_self.model.layers):
            return False
        if getattr(lm_self, "_rope_deltas", None) is None:
            return False
        fa_idx = int(lm_self.model.fa_idx)
        if not (0 <= fa_idx < len(cache)) or cache[fa_idx] is None:
            return False
        for c in iter_leaf_caches(cache):
            if type(c) not in (KVCache, ArraysCache):
                return False
            if getattr(c, "bits", None) is not None:
                return False
            if getattr(c, "left_padding", None) is not None:
                return False
            if getattr(c, "_lengths", None) is not None:
                return False
        return True

    def _compute_verify_position_ids(lm_self, seq_len: int, fa_cache):
        cache_offset = int(cache_position_offset(fa_cache))
        rd = lm_self._rope_deltas
        if isinstance(rd, mx.array) and rd.ndim > 0 and int(rd.shape[0]) > 1:
            rd = rd[:1]
        delta = cache_offset + rd
        if isinstance(delta, mx.array):
            if delta.ndim == 0:
                delta = delta.reshape(1, 1)
            elif delta.ndim == 1:
                delta = delta[:, None]
        else:
            delta = mx.array(delta).reshape(1, 1)
        pos_ids = mx.arange(seq_len).reshape(1, -1) + delta
        stored_pos = getattr(lm_self, "_position_ids", None)
        if stored_pos is not None and getattr(stored_pos, "ndim", 0) == 3:
            pos_ids = mx.broadcast_to(pos_ids[None, ...], (3, 1, seq_len))
        return pos_ids

    def _pick_probe_module(lm_self):
        head = getattr(lm_self, "lm_head", None)
        if isinstance(head, nn.QuantizedLinear) and getattr(head, "bits", None) == 8:
            return head
        first_mlp = getattr(lm_self.model.layers[0], "mlp", None)
        gate_proj = getattr(first_mlp, "gate_proj", None)
        if isinstance(gate_proj, nn.QuantizedLinear) and getattr(gate_proj, "bits", None) == 8:
            return gate_proj
        return None

    def speculative_verify_hidden(self, inputs, cache):
        if not _can_run_fast_b1(self, inputs, cache):
            return (
                upstream_verify_fn(self, inputs, cache)
                if verify_needs_self
                else upstream_verify_fn(inputs, cache)
            )

        seq_len = int(inputs.shape[1])
        fa_cache = cache[self.model.fa_idx]
        position_ids = _compute_verify_position_ids(self, seq_len, fa_cache)

        probe_mod = _pick_probe_module(self)
        native_wins = (
            native_8bit_qmv_beats_hoisted_for_t(probe_mod, seq_len)
            if probe_mod is not None
            else False
        )

        tx = start_speculative_cache(cache, seq_len)
        try:
            h = self.model.embed_tokens(inputs)
            position_embeddings = None
            for layer in self.model.layers:
                if not layer.is_linear:
                    if not layer.self_attn.rotary_emb.fused_apply:
                        position_embeddings = layer.self_attn.rotary_emb(h, position_ids)
                    break

            for layer, layer_cache in zip(self.model.layers, cache):
                normed = layer.input_layernorm(h)
                if layer.is_linear:
                    la = layer.linear_attn
                    mixed_qkv, z, b, a = _verify_linears(
                        verifier,
                        (la.in_proj_qkv, la.in_proj_z, la.in_proj_b, la.in_proj_a),
                        normed,
                        native_wins=native_wins,
                    )
                    z = z.reshape(1, seq_len, -1, la.head_v_dim)
                    if layer_cache is not None and layer_cache[0] is not None:
                        conv_state = layer_cache[0]
                        if conv_state.shape[0] != 1:
                            conv_state = mx.zeros(
                                (1, la.conv_kernel_size - 1, la.conv_dim),
                                dtype=normed.dtype,
                            )
                    else:
                        conv_state = mx.zeros(
                            (1, la.conv_kernel_size - 1, la.conv_dim),
                            dtype=normed.dtype,
                        )
                    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
                    if layer_cache is not None:
                        layer_cache.update_window(
                            0, conv_input, la.conv_kernel_size - 1, lengths=layer_cache.lengths
                        )
                    conv_out = nn.silu(la.conv1d(conv_input))
                    q, k, v = [
                        val.reshape(1, seq_len, heads, width)
                        for val, heads, width in zip(
                            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                        )
                    ]
                    q, k = la._normalize_qk(q, k)
                    gdn_out, _ = gdn_update(
                        q,
                        k,
                        v,
                        a,
                        b,
                        la.A_log,
                        la.dt_bias,
                        mask=None,
                        use_kernel=not la.training,
                        cache=layer_cache,
                    )
                    if layer_cache is not None and hasattr(layer_cache, "advance"):
                        layer_cache.advance(seq_len)
                        advance_lengths_info(layer_cache, seq_len)
                    normed_gdn = la.norm(gdn_out, z).reshape(1, seq_len, -1)
                    residual = _verify_linear(
                        verifier, la.out_proj, normed_gdn, native_wins=native_wins
                    )
                else:
                    sa = layer.self_attn
                    q_proj_out, keys, values = _verify_linears(
                        verifier,
                        (sa.q_proj, sa.k_proj, sa.v_proj),
                        normed,
                        native_wins=native_wins,
                    )
                    queries, keys, values, gate, _ = sa._prepare_projected_qkv(
                        q_proj_out,
                        keys,
                        values,
                        layer_cache,
                        position_ids,
                        position_embeddings,
                        None,
                    )
                    attn_out = scaled_dot_product_attention(
                        queries,
                        keys,
                        values,
                        cache=layer_cache,
                        scale=sa.scale,
                        mask="causal",
                    )
                    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(1, seq_len, -1)
                    residual = _verify_linear(
                        verifier,
                        sa.o_proj,
                        attn_out * mx.sigmoid(gate),
                        native_wins=native_wins,
                    )

                h = h + residual
                mlp_in = layer.post_attention_layernorm(h)
                mlp = layer.mlp
                if (
                    not hasattr(mlp, "switch_mlp")
                    and hasattr(mlp, "gate_proj")
                    and hasattr(mlp, "up_proj")
                    and hasattr(mlp, "down_proj")
                ):
                    gate_out, up_out = _verify_linears(
                        verifier, (mlp.gate_proj, mlp.up_proj), mlp_in, native_wins=native_wins
                    )
                    mlp_out = _verify_linear(
                        verifier, mlp.down_proj, swiglu(gate_out, up_out), native_wins=native_wins
                    )
                else:
                    mlp_out = verifier._feed_forward(mlp, mlp_in)
                h = h + mlp_out

            return self.model.norm(h), {}, tx
        except BaseException:
            tx.abort()
            raise

    def _head_logits_b1_8bit(lm_self, hidden):
        if (
            getattr(lm_self.args, "tie_word_embeddings", True)
            or getattr(hidden, "ndim", 0) != 3
            or int(hidden.shape[0]) != 1
            or not (MIN_VERIFY_T <= int(hidden.shape[1]) <= MAX_VERIFY_T)
        ):
            return None
        head = getattr(lm_self, "lm_head", None)
        if not _is_8bit_affine_unbiased(head, hidden.dtype):
            return None
        seq_len = int(hidden.shape[1])
        if native_8bit_qmv_beats_hoisted_for_t(head, seq_len):
            return head(hidden)
        return gemma4_qmv_multi(head, hidden, min_out_rows=1)

    def speculative_logits_from_hidden(self, hidden):
        logits = _head_logits_b1_8bit(self, hidden)
        if logits is not None:
            return logits
        return upstream_logits_fn(self, hidden) if logits_needs_self else upstream_logits_fn(hidden)

    def speculative_argmax_from_hidden(self, hidden):
        logits = _head_logits_b1_8bit(self, hidden)
        if logits is not None:
            return mx.argmax(logits, axis=-1).astype(mx.int32)
        return upstream_argmax_fn(self, hidden) if argmax_needs_self else upstream_argmax_fn(hidden)

    setattr(speculative_verify_hidden, "_heylook_patch", _PATCH_VERIFY)
    setattr(speculative_verify_hidden, "_heylook_upstream", upstream_verify_fn)
    setattr(speculative_logits_from_hidden, "_heylook_patch", _PATCH_LOGITS)
    setattr(speculative_logits_from_hidden, "_heylook_upstream", upstream_logits_fn)
    setattr(speculative_argmax_from_hidden, "_heylook_patch", _PATCH_ARGMAX)
    setattr(speculative_argmax_from_hidden, "_heylook_upstream", upstream_argmax_fn)

    lm.speculative_verify_hidden = bind_weak_method(lm, speculative_verify_hidden)
    lm.speculative_logits_from_hidden = bind_weak_method(lm, speculative_logits_from_hidden)
    lm.speculative_argmax_from_hidden = bind_weak_method(lm, speculative_argmax_from_hidden)
    return True


def _vision_looks_compatible(vt) -> bool:
    if _is_mock(vt):
        return False
    if not any(tag in type(vt).__module__ for tag in _QWEN_VISION_MODULES):
        return False
    cls = type(vt)
    try:
        interp_params = tuple(inspect.signature(cls.fast_pos_embed_interpolate).parameters)
        call_params = tuple(inspect.signature(cls.__call__).parameters)
    except (TypeError, ValueError):
        return False
    if interp_params != ("self", "grid_thw") or call_params[:3] != (
        "self",
        "hidden_states",
        "grid_thw",
    ):
        return False
    req = (
        "patch_embed",
        "pos_embed",
        "rot_pos_emb",
        "blocks",
        "merger",
        "deepstack_visual_indexes",
        "deepstack_merger_list",
        "spatial_merge_size",
        "num_grid_per_side",
    )
    if not all(hasattr(vt, a) for a in req):
        return False
    for blk in getattr(vt, "blocks", ()):
        attn = getattr(blk, "attn", None)
        if (
            attn is None
            or not all(hasattr(blk, a) for a in ("norm1", "norm2", "mlp"))
            or not all(hasattr(attn, a) for a in ("qkv", "proj", "num_heads", "scale"))
        ):
            return False
    return True


def bind_qwen3_5_vision(model) -> bool:
    """Bind sync-free GPU grid interpolation and hoisted vision trig onto ``vision_tower``."""
    vt = getattr(model, "vision_tower", None)
    if vt is None or _is_mock(vt):
        return False
    if getattr(vt, "_heylook_qwen3_5_vision", False):
        return True
    if not _vision_looks_compatible(vt):
        return False

    try:
        from itertools import accumulate
        import mlx.core as mx
        from mlx_vlm.models.base import ensure_fused_sdpa
        from mlx_vlm.models.rope_utils import rotate_half
    except ImportError:
        return False

    base_cls = type(vt)
    sub_cls = _VISION_CLASSES.get(base_cls)
    if sub_cls is None:

        class _HeylookQwenVisionModel(base_cls):
            def fast_pos_embed_interpolate(self, grid_thw):
                grid_thw_list = grid_thw.tolist()
                if not grid_thw_list:
                    return super().fast_pos_embed_interpolate(grid_thw)

                idx_parts = [[] for _ in range(4)]
                weight_parts = [[] for _ in range(4)]
                num_grid = self.num_grid_per_side

                for _t, h, w in grid_thw_list:
                    h = int(h)
                    w = int(w)

                    h_idxs = mx.linspace(0, num_grid - 1, h)
                    w_idxs = mx.linspace(0, num_grid - 1, w)

                    h_idxs_floor = h_idxs.astype(mx.int32)
                    w_idxs_floor = w_idxs.astype(mx.int32)
                    h_idxs_ceil = mx.minimum(h_idxs_floor + 1, num_grid - 1)
                    w_idxs_ceil = mx.minimum(w_idxs_floor + 1, num_grid - 1)

                    dh = h_idxs - h_idxs_floor.astype(mx.float32)
                    dw = w_idxs - w_idxs_floor.astype(mx.float32)

                    base_h = h_idxs_floor * num_grid
                    base_h_ceil = h_idxs_ceil * num_grid

                    indices = (
                        (base_h[:, None] + w_idxs_floor[None, :]).reshape(-1),
                        (base_h[:, None] + w_idxs_ceil[None, :]).reshape(-1),
                        (base_h_ceil[:, None] + w_idxs_floor[None, :]).reshape(-1),
                        (base_h_ceil[:, None] + w_idxs_ceil[None, :]).reshape(-1),
                    )
                    weights = (
                        ((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1),
                        ((1 - dh)[:, None] * dw[None, :]).reshape(-1),
                        (dh[:, None] * (1 - dw)[None, :]).reshape(-1),
                        (dh[:, None] * dw[None, :]).reshape(-1),
                    )
                    for corner in range(4):
                        idx_parts[corner].append(indices[corner])
                        weight_parts[corner].append(weights[corner])

                idx_rows = [
                    parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                    for parts in idx_parts
                ]
                weight_rows = [
                    parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                    for parts in weight_parts
                ]
                idx_tensor = mx.stack(idx_rows, axis=0).astype(mx.int32)
                pos_embeds = self.pos_embed(idx_tensor)
                weight_tensor = mx.stack(weight_rows, axis=0).astype(pos_embeds.dtype)
                pos_embeds = pos_embeds * weight_tensor[:, :, None]
                patch_pos_embeds = (
                    pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
                )

                split_sizes = [int(h * w) for _t, h, w in grid_thw_list]
                if len(split_sizes) > 1:
                    split_indices = list(accumulate(split_sizes[:-1]))
                    patch_pos_embeds_split = mx.split(
                        patch_pos_embeds, split_indices, axis=0
                    )
                else:
                    patch_pos_embeds_split = [patch_pos_embeds]

                merge_size = self.spatial_merge_size
                patch_pos_embeds_permute = []
                for pos_embed, (t, h, w) in zip(patch_pos_embeds_split, grid_thw_list):
                    t, h, w = int(t), int(h), int(w)
                    feature_dim = pos_embed.shape[-1]
                    pos_embed = mx.tile(pos_embed, (t, 1))
                    pos_embed = pos_embed.reshape(t, h, w, feature_dim)
                    pos_embed = (
                        pos_embed.reshape(
                            t,
                            h // merge_size,
                            merge_size,
                            w // merge_size,
                            merge_size,
                            feature_dim,
                        )
                        .transpose(0, 1, 3, 2, 4, 5)
                        .reshape(-1, feature_dim)
                    )
                    patch_pos_embeds_permute.append(pos_embed)

                return mx.concatenate(patch_pos_embeds_permute)

            def __call__(self, hidden_states, grid_thw, **kwargs):
                hidden_states = self.patch_embed(hidden_states)
                pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
                hidden_states = hidden_states + pos_embeds
                rotary_pos_emb = self.rot_pos_emb(grid_thw)

                seq_len = hidden_states.shape[0]
                hidden_states = hidden_states.reshape(seq_len, -1)
                rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

                batch_size = grid_thw.shape[0]
                cu_seqlens = []
                for i in range(batch_size):
                    seq_len_i = grid_thw[i, 1] * grid_thw[i, 2]
                    cu_seqlens.append(mx.repeat(seq_len_i, int(grid_thw[i, 0])))
                cu_seqlens = mx.concatenate(cu_seqlens)
                cu_seqlens = mx.cumsum(cu_seqlens.astype(mx.int32), axis=0)
                cu_seqlens = mx.pad(
                    cu_seqlens, (1, 0), mode="constant", constant_values=0
                )

                # Hoist host sync + trig cos/sin out of every block's attention call.
                split_indices = cu_seqlens[1:-1].tolist()
                cos = mx.expand_dims(
                    mx.tile(mx.expand_dims(mx.cos(rotary_pos_emb), axis=1), (1, 1, 2)),
                    axis=0,
                )
                sin = mx.expand_dims(
                    mx.tile(mx.expand_dims(mx.sin(rotary_pos_emb), axis=1), (1, 1, 2)),
                    axis=0,
                )

                deepstack_set = set(self.deepstack_visual_indexes)
                deepstack_feature_lists = []
                for layer_num, blk in enumerate(self.blocks):
                    attn = blk.attn
                    qkv = (
                        attn.qkv(blk.norm1(hidden_states))
                        .reshape(seq_len, 3, attn.num_heads, -1)
                        .transpose(1, 0, 2, 3)
                    )
                    q, k, v = mx.split(qkv, 3)
                    q_dtype = q.dtype
                    q = ((q * cos) + (rotate_half(q) * sin)).astype(q_dtype)
                    k = ((k * cos) + (rotate_half(k) * sin)).astype(q_dtype)

                    q = q.transpose(0, 2, 1, 3)
                    k = k.transpose(0, 2, 1, 3)
                    v = v.transpose(0, 2, 1, 3)

                    if not split_indices:
                        attn_out = ensure_fused_sdpa(q, k, v, attn.scale)
                    else:
                        splits = [
                            mx.split(tensor, split_indices, axis=2)
                            for tensor in (q, k, v)
                        ]
                        attn_out = mx.concatenate(
                            [
                                ensure_fused_sdpa(qs, ks, vs, attn.scale)
                                for qs, ks, vs in zip(*splits)
                            ],
                            axis=2,
                        )
                    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(seq_len, -1)
                    hidden_states = hidden_states + attn.proj(attn_out)
                    hidden_states = hidden_states + blk.mlp(blk.norm2(hidden_states))

                    if layer_num in deepstack_set:
                        idx = self.deepstack_visual_indexes.index(layer_num)
                        deepstack_feature_lists.append(
                            self.deepstack_merger_list[idx](hidden_states)
                        )

                hidden_states = self.merger(hidden_states)
                return hidden_states, deepstack_feature_lists

        _HeylookQwenVisionModel.__name__ = base_cls.__name__
        _HeylookQwenVisionModel.__qualname__ = base_cls.__qualname__
        _HeylookQwenVisionModel.__module__ = base_cls.__module__
        _VISION_CLASSES[base_cls] = _HeylookQwenVisionModel
        sub_cls = _HeylookQwenVisionModel

    vt.__class__ = sub_cls
    vt._heylook_qwen3_5_vision = True
    return True


class _PlainProjections:
    """Stands in for upstream's verifier as ``self`` inside its own
    ``_hyper_connection``, so that body runs unchanged with every projection
    on the layer's own call (MLX's quantized matmul)."""

    @staticmethod
    def _linear(linear, x):
        return linear(x)


_PLAIN_PROJECTIONS = _PlainProjections()


def _qwen4_verifier():
    """Upstream's Qwen4 forward instance and its class, or ``(None, None)``."""
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return None, None
    verifier = getattr(q4, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
    return verifier, (type(verifier) if verifier is not None else None)


def install_qwen4_hc_plain_verify() -> bool:
    """Wrap upstream's Qwen4 ``_hyper_connection`` once, process-wide.

    The wrapper changes nothing for a module that ``bind_qwen4_hc_verify`` has
    not stamped: it is the stamp, set per loaded model after that model's own
    check, that selects the plain path, and only for a single row of batch, at
    a verify width the check covered, in the activation dtype it ran in (MLX
    picks its kernel by dtype too).
    """
    verifier, cls = _qwen4_verifier()
    upstream = getattr(cls, "_hyper_connection", None)
    if getattr(upstream, "_heylook_patch", None) == PATCH_QWEN4_HC_VERIFY:
        return True
    if (
        not callable(upstream)
        or tuple(inspect.signature(upstream).parameters) != QWEN4_HC_PARAMS
    ):
        if cls is not None:
            logging.warning(
                "%s stood down: qwen4_exp verifier _hyper_connection signature changed",
                PATCH_QWEN4_HC_VERIFY,
            )
        return False

    def _hyper_connection(self, module, hidden_states):
        fused = getattr(module, QWEN4_HC_FUSED_ATTR, None)
        fused_rows = getattr(module, QWEN4_HC_FUSED_ROWS_ATTR, 0)
        fused_dtype = getattr(module, QWEN4_HC_FUSED_DTYPE_ATTR, None)
        if (
            fused is not None
            and fused_rows
            and fused_dtype is not None
            and getattr(hidden_states, "ndim", 0) == 3
            and hidden_states.shape[0] == 1
            and 1 <= hidden_states.shape[1] <= fused_rows
            and hidden_states.dtype == fused_dtype
        ):
            plain_rows = getattr(module, QWEN4_HC_ROWS_ATTR, 0)
            plain_dtype = getattr(module, QWEN4_HC_DTYPE_ATTR, None)
            use_plain_up = bool(
                plain_rows
                and plain_dtype is not None
                and hidden_states.dtype == plain_dtype
            )
            return _run_qwen4_hc_fused(
                self,
                module,
                hidden_states,
                fused,
                plain_rows if use_plain_up else 0,
            )
        rows = getattr(module, QWEN4_HC_ROWS_ATTR, 0)
        checked = getattr(module, QWEN4_HC_DTYPE_ATTR, None)
        if (
            rows
            and checked is not None
            and getattr(hidden_states, "ndim", 0) == 3
            and hidden_states.shape[0] == 1
            and 1 < hidden_states.shape[1] <= rows
            and hidden_states.dtype == checked
        ):
            return upstream(_PLAIN_PROJECTIONS, module, hidden_states)
        return upstream(self, module, hidden_states)

    _hyper_connection._heylook_patch = PATCH_QWEN4_HC_VERIFY
    _hyper_connection._heylook_upstream = upstream
    cls._hyper_connection = _hyper_connection
    return True


def _qwen4_hc_modules(lm) -> list:
    inner = getattr(lm, "model", None)
    modules = []
    for layer in getattr(inner, "layers", None) or ():
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            module = getattr(layer, name, None)
            if module is not None:
                modules.append(module)
    mixer = getattr(inner, "hyper_connection_mixer", None)
    if mixer is not None:
        modules.append(mixer)
    return modules


def _qwen4_hc_exact_rows(verifier, upstream, modules, max_rows: int = MAX_VERIFY_T):
    """``(rows, dtype)``: the widest verify, up to ``max_rows``, at which the
    plain path gives every module the same bits as upstream's single-row path,
    and the activation dtype that was checked. ``(0, None)`` when none.

    Which Metal kernel MLX's quantized matmul picks depends on the row count,
    the layer's shape and bit width, and the GPU generation, so "row-exact" is
    a property of this checkpoint on this MLX build and machine, not of the
    architecture. It is therefore measured, on every module: each row of a
    random input through upstream's own single-token path (what sequential
    decode computes) against the same rows together through the plain path.
    A kernel that mixes rows differs on random data. The input is in the
    activation dtype, read off the module's norm weight: a quantized layer's
    ``scales`` are integers in the fp modes. Anything unexpected, including an
    upstream body that needs more of ``self`` than ``_linear``, reads as 0 and
    leaves upstream's dispatch in place.
    """
    import mlx.core as mx
    import mlx.nn as nn

    def outputs(result):
        return result if isinstance(result, tuple) else (result,)

    dtype = None
    try:
        per_width = {rows: [] for rows in range(MIN_VERIFY_T, max_rows + 1)}
        for index, module in enumerate(modules):
            projections = [
                module[name] for name in QWEN4_HC_PROJECTIONS if name in module
            ]
            if not projections or not all(
                isinstance(p, nn.QuantizedLinear) for p in projections
            ):
                return 0, None
            module_dtype = module.hc_norm.weight.dtype
            # ``Dtype == None`` raises in MLX, so no membership test here.
            if not mx.issubdtype(module_dtype, mx.floating) or (
                dtype is not None and dtype != module_dtype
            ):
                return 0, None
            dtype = module_dtype
            dims = int(module.hc_count) * int(module.hidden_size)
            # A private key: the global generator belongs to sampling.
            hidden = mx.random.normal(
                (1, max_rows, dims), key=mx.random.key(0x51E4 + index)
            ).astype(dtype)
            single = [
                outputs(upstream(verifier, module, hidden[:, i : i + 1]))
                for i in range(max_rows)
            ]
            for rows, checks in per_width.items():
                together = outputs(upstream(_PLAIN_PROJECTIONS, module, hidden[:, :rows]))
                for slot, got in enumerate(together):
                    want = mx.concatenate([single[i][slot] for i in range(rows)], axis=1)
                    checks.append(mx.array_equal(got, want))
        verdicts = {rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()}
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001 - any surprise means "not proven"
        logging.info("%s not bound: row check raised %r", PATCH_QWEN4_HC_VERIFY, exc)
        return 0, None
    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    return exact, (dtype if exact else None)


def bind_qwen4_hc_verify(lm) -> bool:
    """Keep a Qwen4 model's hyper-connection projections on MLX's quantized
    matmul during a multi-position verify, where that is bit-identical to
    sequential decode.

    Upstream's verifier sends every projection through exact-arithmetic
    kernels once there is more than one position. For the hyper-connection's
    three small projections that costs a fixed amount per call, paid on every
    hyper-connection of every layer, and it is what made a two-position
    verify cost nearly two decode steps. On the checkpoints checked, MLX's own
    matmul is already row-exact for these shapes at verify widths, and
    upstream's dispatch was the one that drifted from sequential decode
    (``sharp_edges.md``, Qwen4 hyper-connection verify). The stamp is per module and
    per loaded model, so another Qwen4 checkpoint in the process is judged by
    its own check.
    """
    modules = _qwen4_hc_modules(lm)
    if not modules or not install_qwen4_hc_plain_verify():
        return False
    verifier, cls = _qwen4_verifier()
    upstream = getattr(cls._hyper_connection, "_heylook_upstream", None)
    if upstream is None:
        return False
    rows, dtype = _qwen4_hc_exact_rows(verifier, upstream, modules)
    for module in modules:
        setattr(module, QWEN4_HC_ROWS_ATTR, rows)
        setattr(module, QWEN4_HC_DTYPE_ATTR, dtype)
    if rows < MIN_VERIFY_T:
        logging.info(
            "%s not bound: the plain path is not row-exact on this checkpoint",
            PATCH_QWEN4_HC_VERIFY,
        )
        return False
    logging.info(
        "%s bound: row-exact up to %d verify positions in %s",
        PATCH_QWEN4_HC_VERIFY,
        rows,
        dtype,
    )
    return True


@dataclass(slots=True)
class _FusedHCDownInject:
    """Non-Module container holding concatenated ``input_mix_weight_down`` +
    ``block_inject_weight`` quantized tensors (hidden from ``nn.Module.parameters``)."""

    weight: Any
    scales: Any
    biases: Any
    group_size: int
    bits: int
    mode: str
    down_out: int


@lru_cache(maxsize=None)
def _qwen4_hc_split_gates(hc_count: int, down_out: int):
    import mlx.core as mx
    import mlx.nn as nn

    @mx.compile
    def split_gates(raw):
        return (
            nn.silu(raw[..., :down_out] / hc_count),
            2 * mx.sigmoid(raw[..., down_out:] / hc_count),
        )

    return split_gates


def _run_qwen4_hc_fused(verifier_self, module, hidden_states, fused: _FusedHCDownInject, plain_rows: int):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import _qwen4_hyper_pointwise

    normed = module.hc_norm(hidden_states)
    raw = mx.quantized_matmul(
        normed,
        fused.weight,
        scales=fused.scales,
        biases=fused.biases,
        transpose=True,
        group_size=fused.group_size,
        bits=fused.bits,
        mode=fused.mode,
    )
    mix, injection = _qwen4_hc_split_gates(int(module.hc_count), fused.down_out)(raw)
    t_len = int(hidden_states.shape[1])
    if t_len == 1 or (plain_rows and t_len <= plain_rows):
        up_proj = module.input_mix_weight_up(mix)
    else:
        up_proj = verifier_self._linear(module.input_mix_weight_up, mix)
    _, mix_streams, _ = _qwen4_hyper_pointwise(int(module.hc_count), int(module.hidden_size))
    mixed = mix_streams(up_proj, normed)
    return mixed, hidden_states, injection


def _build_fused_hc_down_inject(module) -> Optional[_FusedHCDownInject]:
    import mlx.core as mx
    import mlx.nn as nn

    if "input_mix_weight_down" not in module or "block_inject_weight" not in module:
        return None
    down = module["input_mix_weight_down"]
    inj = module["block_inject_weight"]
    if not (isinstance(down, nn.QuantizedLinear) and isinstance(inj, nn.QuantizedLinear)):
        return None
    if _has_additive_bias(down) or _has_additive_bias(inj):
        return None
    if (
        int(down.bits) != int(inj.bits)
        or int(down.group_size) != int(inj.group_size)
        or str(getattr(down, "mode", "affine")) != str(getattr(inj, "mode", "affine"))
        or down.weight.shape[1] != inj.weight.shape[1]
        or down.scales.shape[1] != inj.scales.shape[1]
    ):
        return None
    down_b = getattr(down, "biases", None)
    inj_b = getattr(inj, "biases", None)
    if (down_b is None) != (inj_b is None):
        return None
    weight = mx.concatenate([down.weight, inj.weight], axis=0)
    scales = mx.concatenate([down.scales, inj.scales], axis=0)
    biases = mx.concatenate([down_b, inj_b], axis=0) if down_b is not None else None
    mx.eval(weight, scales, *( [biases] if biases is not None else () ))
    return _FusedHCDownInject(
        weight=weight,
        scales=scales,
        biases=biases,
        group_size=int(down.group_size),
        bits=int(down.bits),
        mode=str(getattr(down, "mode", "affine")),
        down_out=int(down.weight.shape[0]),
    )


def _qwen4_hc_fused_exact_rows(verifier, upstream, pairs: list[tuple[Any, _FusedHCDownInject]], max_rows: int = MAX_VERIFY_T):
    """Measure widest ``T`` in ``1..max_rows`` where fused ``down+inject`` is bit-identical
    to upstream's single-token ``_hyper_connection`` across every candidate module."""
    import mlx.core as mx

    dtype = None
    try:
        per_width = {rows: [] for rows in range(1, max_rows + 1)}
        for index, (module, fused) in enumerate(pairs):
            module_dtype = module.hc_norm.weight.dtype
            if not mx.issubdtype(module_dtype, mx.floating) or (
                dtype is not None and dtype != module_dtype
            ):
                return 0, None
            dtype = module_dtype
            dims = int(module.hc_count) * int(module.hidden_size)
            hidden = mx.random.normal(
                (1, max_rows, dims), key=mx.random.key(0x62F1 + index)
            ).astype(dtype)
            single = [
                upstream(verifier, module, hidden[:, i : i + 1])
                for i in range(max_rows)
            ]
            plain_rows = getattr(module, QWEN4_HC_ROWS_ATTR, 0)
            for rows, checks in per_width.items():
                together = _run_qwen4_hc_fused(
                    verifier,
                    module,
                    hidden[:, :rows],
                    fused,
                    plain_rows if plain_rows else 0,
                )
                for slot, got in enumerate(together):
                    want = mx.concatenate([single[i][slot] for i in range(rows)], axis=1)
                    checks.append(mx.array_equal(got, want))
        verdicts = {rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()}
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001
        logging.info("%s not bound: fused check raised %r", PATCH_QWEN4_HC_FUSED, exc)
        return 0, None

    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    return exact, (dtype if exact else None)


def bind_qwen4_hc_fused_down_inject(lm) -> bool:
    """Concatenate ``input_mix_weight_down`` + ``block_inject_weight`` at load time
    so decode and verify compute both projections + gates in one matmul + one
    compiled split-gate launch wherever load-time verified bit-identical."""
    modules = _qwen4_hc_modules(lm)
    if not modules or not install_qwen4_hc_plain_verify():
        return False
    verifier, cls = _qwen4_verifier()
    upstream = getattr(cls._hyper_connection, "_heylook_upstream", None)
    if upstream is None:
        return False
    pairs = []
    for module in modules:
        fused = _build_fused_hc_down_inject(module)
        if fused is not None:
            pairs.append((module, fused))
    if not pairs:
        return False
    rows, dtype = _qwen4_hc_fused_exact_rows(verifier, upstream, pairs)
    for module, fused in pairs:
        setattr(module, QWEN4_HC_FUSED_ATTR, fused if rows >= 1 else None)
        setattr(module, QWEN4_HC_FUSED_ROWS_ATTR, rows)
        setattr(module, QWEN4_HC_FUSED_DTYPE_ATTR, dtype)
    if rows < 1:
        logging.info(
            "%s not bound: fused down+inject is not bit-identical on this checkpoint",
            PATCH_QWEN4_HC_FUSED,
        )
        return False
    logging.info(
        "%s bound: fused down+inject exact up to %d positions across %d modules in %s",
        PATCH_QWEN4_HC_FUSED,
        rows,
        len(pairs),
        dtype,
    )
    return True


def install_qwen4_qsa_trim_preserve() -> bool:
    """Keep valid pooled QSA indexer blocks across ``QSAKVCache.trim``.

    Upstream's ``trim`` unconditionally clears ``index_block_keys``, forcing
    every partial speculative rejection past the sparse-attention budget to
    re-pool and re-RoPE all historical 4-token blocks. Complete blocks strictly
    below ``self.offset // ratio`` are invariant under tail trims.
    """
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False
    cache_cls = getattr(q4, "QSAKVCache", None)
    upstream = getattr(cache_cls, "trim", None)
    if getattr(upstream, "_heylook_patch", None) == PATCH_QWEN4_QSA_TRIM:
        return True
    if (
        not callable(upstream)
        or tuple(inspect.signature(upstream).parameters) != ("self", "n")
    ):
        if cache_cls is not None:
            logging.warning(
                "%s stood down: QSAKVCache.trim signature changed",
                PATCH_QWEN4_QSA_TRIM,
            )
        return False

    def _trim(self, n):
        prev_blocks = getattr(self, "index_block_keys", None)
        prev_ratio = getattr(self, "index_block_ratio", None)
        trimmed = upstream(self, n)
        if (
            prev_blocks is not None
            and prev_ratio is not None
            and int(prev_ratio) > 0
            and getattr(self, "index_keys", None) is not None
        ):
            valid_blocks = int(self.offset) // int(prev_ratio)
            if 0 < valid_blocks <= prev_blocks.shape[2]:
                self.index_block_keys = prev_blocks[:, :, :valid_blocks, :]
                self.index_block_ratio = prev_ratio
        return trimmed

    _trim._heylook_patch = PATCH_QWEN4_QSA_TRIM
    _trim._heylook_upstream = upstream
    cache_cls.trim = _trim
    return True


def install_qwen4_qsa_single_rope() -> bool:
    """Eliminate the duplicate throwaway MRoPE launch in ``Qwen4ExpQSAIndexer._apply_rope``."""
    try:
        from mlx_vlm.models import rope_utils as ru
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False
    indexer_cls = getattr(q4, "Qwen4ExpQSAIndexer", None)
    upstream = getattr(indexer_cls, "_apply_rope", None)
    if getattr(upstream, "_heylook_patch", None) == PATCH_QWEN4_QSA_SINGLE_ROPE:
        return True
    mrope_kernel_fn = getattr(ru, "_mrope_apply_kernel", None)
    if (
        not callable(upstream)
        or not callable(mrope_kernel_fn)
        or tuple(inspect.signature(upstream).parameters)
        != ("self", "x", "position_ids")
    ):
        if indexer_cls is not None:
            logging.warning(
                "%s stood down: Qwen4ExpQSAIndexer._apply_rope signature changed",
                PATCH_QWEN4_QSA_SINGLE_ROPE,
            )
        return False

    def _apply_rope(self, x, position_ids):
        rotary = getattr(self, "rotary_emb", None)
        if (
            rotary is not None
            and getattr(rotary, "fused_apply", False)
            and getattr(position_ids, "ndim", 0) in (2, 3)
            and getattr(x, "ndim", 0) == 4
        ):
            kernel = mrope_kernel_fn(rotary.dim, position_ids.ndim, rotary.pairing)
            if kernel is not None:
                inv_freq = rotary.inv_freq
                half_dim = inv_freq.shape[0]
                slots = half_dim + x.shape[-1] - half_dim * 2
                work_size = x.shape[0] * x.shape[1] * x.shape[2] * slots
                (out,) = kernel(
                    inputs=[x, position_ids, inv_freq, rotary.position_selector],
                    template=[("T", x.dtype)],
                    grid=(work_size, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[x.shape],
                    output_dtypes=[x.dtype],
                )
                return out
        return upstream(self, x, position_ids)

    _apply_rope._heylook_patch = PATCH_QWEN4_QSA_SINGLE_ROPE
    _apply_rope._heylook_upstream = upstream
    indexer_cls._apply_rope = _apply_rope
    return True


def _qwen4_qsa_attentions(lm) -> list:
    inner = getattr(lm, "model", None)
    attentions = []
    for layer in getattr(inner, "layers", None) or ():
        if getattr(layer, "is_linear", False):
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attentions.append(attn)
    return attentions


def install_qwen4_dense_verify_sdpa() -> bool:
    """Wrap ``Qwen4ExpBatchInvariantForward._attention`` (not the Qwen 3.5 base)
    so single-row dense verify widths ``2 < T <= rows`` use one causal-bool-masked
    SDPA call where a load-time check proves that bit-identical to sequential decode.
    """
    verifier, cls = _qwen4_verifier()
    if cls is None:
        return False
    own = cls.__dict__.get("_attention")
    if getattr(own, "_heylook_patch", None) == PATCH_QWEN4_DENSE_VERIFY_SDPA:
        return True
    upstream = getattr(cls, "_attention", None)
    if (
        not callable(upstream)
        or tuple(inspect.signature(upstream).parameters) != QWEN4_ATTN_PARAMS
    ):
        logging.warning(
            "%s stood down: qwen4_exp verifier _attention signature changed",
            PATCH_QWEN4_DENSE_VERIFY_SDPA,
        )
        return False

    try:
        from mlx_vlm.models.base import (
            kv_sequence_length,
            scaled_dot_product_attention,
        )
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False

    left_pad_fn = getattr(q4, "_qwen3_5_left_padding_info", None)
    import mlx.core as mx

    def _attention(
        self,
        attention,
        x,
        mask,
        cache,
        position_ids,
        position_embeddings,
    ):
        rows = getattr(attention, QWEN4_SDPA_ROWS_ATTR, 0)
        checked = getattr(attention, QWEN4_SDPA_DTYPE_ATTR, None)
        pad_info = left_pad_fn(cache) if callable(left_pad_fn) else None
        if (
            rows >= 3
            and checked is not None
            and getattr(x, "ndim", 0) == 3
            and x.shape[0] == 1
            and 2 < x.shape[1] <= rows
            and x.dtype == checked
            and (mask is None or (isinstance(mask, str) and mask == "causal"))
            and (pad_info is None or pad_info[1] == 0)
        ):
            batch, length, _ = x.shape
            q_proj_output, keys, values = self._linears(
                (attention.q_proj, attention.k_proj, attention.v_proj), x
            )
            queries, keys, values, gate, prep_mask = attention._prepare_projected_qkv(
                q_proj_output,
                keys,
                values,
                cache,
                position_ids,
                position_embeddings,
                mask,
            )
            key_length = kv_sequence_length(keys)
            prefix_length = key_length - length
            causal_mask = (
                mx.arange(key_length)[None, None, None, :]
                < (prefix_length + mx.arange(length) + 1)[None, None, :, None]
            )
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=causal_mask,
            )
            output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            return self._linear(attention.o_proj, output * mx.sigmoid(gate))
        return upstream(
            self,
            attention,
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
        )

    _attention._heylook_patch = PATCH_QWEN4_DENSE_VERIFY_SDPA
    _attention._heylook_upstream = upstream
    cls._attention = _attention
    return True


def _qwen4_dense_sdpa_exact_rows(attentions, max_rows: int = MAX_VERIFY_T):
    """``(rows, dtype)``: widest verify width ``3..max_rows`` where one
    causal-bool-masked SDPA call matches sequential 1-token SDPA bit for bit.
    Returns ``(0, None)`` when width 3 fails or any check raises.
    """
    import mlx.core as mx

    try:
        from mlx_vlm.models.base import scaled_dot_product_attention
    except ImportError:
        return 0, None

    if max_rows < 3 or not attentions:
        return 0, None

    dtype = None
    configs = set()
    try:
        for attn in attentions:
            mod_dtype = attn.q_norm.weight.dtype
            if not mx.issubdtype(mod_dtype, mx.floating) or (
                dtype is not None and dtype != mod_dtype
            ):
                return 0, None
            dtype = mod_dtype
            n_heads = getattr(attn, "num_attention_heads", None)
            if n_heads is None:
                n_heads = attn.num_heads
            configs.add(
                (
                    int(n_heads),
                    int(attn.num_key_value_heads),
                    int(attn.head_dim),
                    float(attn.scale),
                )
            )

        per_width = {rows: [] for rows in range(3, max_rows + 1)}
        for cfg_idx, (n_heads, n_kv_heads, head_dim, scale) in enumerate(sorted(configs)):
            for p_idx, prefix in enumerate((32, 256)):
                seed = 0x6A09 + cfg_idx * 17 + p_idx * 3
                q = mx.random.normal(
                    (1, n_heads, max_rows, head_dim), key=mx.random.key(seed)
                ).astype(dtype)
                k = mx.random.normal(
                    (1, n_kv_heads, prefix + max_rows, head_dim),
                    key=mx.random.key(seed + 1),
                ).astype(dtype)
                v = mx.random.normal(
                    (1, n_kv_heads, prefix + max_rows, head_dim),
                    key=mx.random.key(seed + 2),
                ).astype(dtype)
                single = [
                    scaled_dot_product_attention(
                        q[:, :, i : i + 1, :],
                        k[:, :, : prefix + i + 1, :],
                        v[:, :, : prefix + i + 1, :],
                        cache=None,
                        scale=scale,
                        mask=None,
                    )
                    for i in range(max_rows)
                ]
                for rows, checks in per_width.items():
                    key_len = prefix + rows
                    causal_mask = (
                        mx.arange(key_len)[None, None, None, :]
                        < (prefix + mx.arange(rows) + 1)[None, None, :, None]
                    )
                    got = scaled_dot_product_attention(
                        q[:, :, :rows, :],
                        k[:, :, :key_len, :],
                        v[:, :, :key_len, :],
                        cache=None,
                        scale=scale,
                        mask=causal_mask,
                    )
                    want = mx.concatenate(single[:rows], axis=2)
                    checks.append(mx.array_equal(got, want))

        verdicts = {rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()}
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001 - any surprise means "not proven"
        logging.info(
            "%s not bound: SDPA check raised %r", PATCH_QWEN4_DENSE_VERIFY_SDPA, exc
        )
        return 0, None

    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    if exact < 3:
        logging.info(
            "%s not bound: batched dense verify SDPA is not bit-identical on this build",
            PATCH_QWEN4_DENSE_VERIFY_SDPA,
        )
        return 0, None
    return exact, dtype


def bind_qwen4_dense_verify_sdpa(lm) -> bool:
    """Enable single-call causal-bool-masked dense SDPA for Qwen4 verify widths
    ``3..rows`` when the load-time check proves it bit-identical to sequential decode.
    """
    attentions = _qwen4_qsa_attentions(lm)
    if not attentions or not install_qwen4_dense_verify_sdpa():
        return False
    rows, dtype = _qwen4_dense_sdpa_exact_rows(attentions)
    for attn in attentions:
        setattr(attn, QWEN4_SDPA_ROWS_ATTR, rows)
        setattr(attn, QWEN4_SDPA_DTYPE_ATTR, dtype)
    if rows < 3:
        return False
    logging.info(
        "%s bound: single-call dense verify SDPA exact up to %d positions in %s",
        PATCH_QWEN4_DENSE_VERIFY_SDPA,
        rows,
        dtype,
    )
    return True


def _sharded_lookup_host_indices(sharded_emb, host_indices: list[int], out_shape: tuple[int, ...]):
    """Look up ``host_indices`` from ``ShardedEmbedding`` without ``mx.zeros`` +
    per-shard ``.at[pos].add(...)`` scatter loops."""
    import mlx.core as mx

    if not host_indices:
        empty = mx.array([], dtype=mx.int32)
        return sharded_emb.shards[0](empty).reshape(*out_shape, sharded_emb.dims)

    total_vocab = sharded_emb.shard_offsets[-1]
    if any(index < 0 or index >= total_vocab for index in host_indices):
        raise IndexError("embedding index is outside the sharded vocabulary")

    offsets = sharded_emb.shard_offsets
    shards = sharded_emb.shards
    shard_indices = [bisect_right(offsets, idx) - 1 for idx in host_indices]

    # Common T=1 case: every head hits a distinct shard -> direct gather + concat.
    if len(set(shard_indices)) == len(shard_indices):
        rows = [
            shards[s](mx.array([idx - offsets[s]], dtype=mx.int32))
            for s, idx in zip(shard_indices, host_indices)
        ]
        return mx.concatenate(rows, axis=0).reshape(*out_shape, sharded_emb.dims)

    # Multi-token case (T=2..4): group by shard once, concat once, reorder once.
    by_shard: dict[int, list[tuple[int, int]]] = {}
    for pos, (s, idx) in enumerate(zip(shard_indices, host_indices)):
        by_shard.setdefault(s, []).append((pos, idx - offsets[s]))

    chunks = []
    inv_perm = [0] * len(host_indices)
    cursor = 0
    for s, pairs in by_shard.items():
        local = mx.array([loc for _, loc in pairs], dtype=mx.int32)
        chunks.append(shards[s](local))
        for pos, _ in pairs:
            inv_perm[pos] = cursor
            cursor += 1
    stacked = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
    reordered = mx.take(stacked, mx.array(inv_perm, dtype=mx.int32), axis=0)
    return reordered.reshape(*out_shape, sharded_emb.dims)


MAX_PLE_FAST_T = 256


def install_qwen4_ple_fast_path() -> bool:
    """Compute small/medium-``T`` (``B=1, T<=MAX_PLE_FAST_T``) PLE n-gram hashes
    on CPU and gather directly from ``ShardedEmbedding`` without mid-forward
    ``mx.eval(flat)`` GPU syncs, GPU shift/cummax ops, or per-shard scatter-add
    loops, while preserving ``cache.update_window(3, ...)`` for speculative
    rollback and prefix snapshots."""
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False
    ngram_cls = getattr(q4, "Qwen4ExpNGramEmbedding", None)
    sharded_cls = getattr(q4, "ShardedEmbedding", None)
    upstream = getattr(ngram_cls, "__call__", None)
    if getattr(upstream, "_heylook_patch", None) == PATCH_QWEN4_PLE_FAST:
        return True
    if (
        not callable(upstream)
        or sharded_cls is None
        or tuple(inspect.signature(upstream).parameters)
        != ("self", "input_ids", "cache")
    ):
        if ngram_cls is not None:
            logging.warning(
                "%s stood down: Qwen4ExpNGramEmbedding.__call__ signature changed",
                PATCH_QWEN4_PLE_FAST,
            )
        return False

    import mlx.core as mx

    def _call(self, input_ids, cache):
        if (
            getattr(input_ids, "ndim", 0) != 2
            or input_ids.shape[0] != 1
            or not (1 <= input_ids.shape[1] <= MAX_PLE_FAST_T)
            or not isinstance(self.ngram_embedding, sharded_cls)
            or self.ngram_size < 2
            or (cache is not None and getattr(cache, "_lengths", None) is not None)
        ):
            return upstream(self, input_ids, cache)

        eos = int(self.eos_token_id)
        ctx_len = int(self.context_len)
        if cache is not None and cache[3] is not None:
            prev_ints = [int(v) for v in cache[3][0].tolist()]
        else:
            prev_ints = [eos] * ctx_len
        cur_ints = [int(v) for v in input_ids[0].tolist()]
        vocab_limit = int(self.unigram_vocab_size)
        if len(prev_ints) != ctx_len or any(
            t < 0 or t >= vocab_limit for t in prev_ints + cur_ints
        ):
            return upstream(self, input_ids, cache)

        history = prev_ints + cur_ints
        if cache is not None:
            cache.update_window(3, mx.array([history], dtype=mx.int64), ctx_len)

        consts = getattr(self, "_heylook_ple_consts", None)
        if consts is None:
            consts = (
                tuple(int(v) for v in self.layer_multipliers.tolist()),
                tuple(int(v) for v in self.ngram_heads_vocab_sizes.tolist()),
                tuple(int(v) for v in self.ngram_heads_offsets.tolist()),
            )
            self._heylook_ple_consts = consts
        multipliers, head_sizes, head_offsets = consts

        # Exact match to _shift_right_ignore_eos: previous_eos is strictly < pos.
        prev_eos = -1
        seg_starts = []
        for pos, tok in enumerate(history):
            seg_starts.append(prev_eos + 1)
            if tok == eos:
                prev_eos = pos

        ngram_size = int(self.ngram_size)
        heads_per_ngram = int(self.heads_per_ngram)
        host_indices: list[int] = []
        for p in range(ctx_len, len(history)):
            seg_start = seg_starts[p]
            shifted = [
                history[p - s] if (p - s >= seg_start and p - s >= 0) else eos
                for s in range(ngram_size)
            ]
            mixed = shifted[0] * multipliers[0]
            for ngram in range(2, ngram_size + 1):
                mixed ^= shifted[ngram - 1] * multipliers[ngram - 1]
                start = (ngram - 2) * heads_per_ngram
                for h in range(start, start + heads_per_ngram):
                    host_indices.append((mixed % head_sizes[h]) + head_offsets[h])

        t_len = len(cur_ints)
        embeddings = _sharded_lookup_host_indices(
            self.ngram_embedding, host_indices, (1, t_len, int(self.ngram_heads))
        )
        return embeddings.reshape(1, t_len, -1)

    _call._heylook_patch = PATCH_QWEN4_PLE_FAST
    _call._heylook_upstream = upstream
    ngram_cls.__call__ = _call
    return True


def _qwen4_env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


def install_qwen4_qsa_select_fast() -> bool:
    """Skip wasted QSA scoring/mask-building on short contexts (``<= block_topk``
    complete blocks) for multi-row prefill and verify (``seq_len >= 1``), and
    support round-scoped MTP ``IndexShare`` reuse past the sparse threshold.

    Short-context skip keeps ``cache.update_indexer`` up to date so later turns
    crossing the sparse boundary pool all historical blocks identically, while
    allowing ``bind_qwen4_dense_verify_sdpa`` to fire on ``T=3..4`` verify
    rounds instead of being disarmed by a redundant causal ``qsa_mask`` array.
    """
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False
    indexer_cls = getattr(q4, "Qwen4ExpQSAIndexer", None)
    upstream = getattr(indexer_cls, "select_from_projected", None)
    if getattr(upstream, "_heylook_patch", None) == PATCH_QWEN4_QSA_SELECT_FAST:
        return True
    left_pad_fn = getattr(q4, "_qwen3_5_left_padding_info", None)
    if (
        not callable(upstream)
        or not callable(left_pad_fn)
        or tuple(inspect.signature(upstream).parameters)
        != ("self", "qk", "cache", "position_ids")
    ):
        if indexer_cls is not None:
            logging.warning(
                "%s stood down: Qwen4ExpQSAIndexer.select_from_projected signature changed",
                PATCH_QWEN4_QSA_SELECT_FAST,
            )
        return False

    import mlx.core as mx

    def _select_from_projected(self, qk, cache, position_ids):
        batch, seq_len, _ = qk.shape
        padding_info = left_pad_fn(cache)
        zero_padding = padding_info is None or padding_info[1] == 0

        if zero_padding and _qwen4_env_enabled("HEYLOOK_QWEN4_QSA_SHORT_SKIP", True):
            if cache is None:
                if (int(seq_len) // self.compress_ratio) <= self.block_topk:
                    return None
            else:
                past_len = cache.offset
                past_index_len = getattr(cache, "index_offset", past_len)
                if isinstance(past_index_len, int):
                    key_len = past_index_len + int(seq_len)
                    if (key_len // self.compress_ratio) <= self.block_topk:
                        if position_ids is None:
                            position_ids = self._default_position_ids(batch, past_len, seq_len)
                        raw_keys = qk.reshape(
                            batch, seq_len, self.n_heads + self.kv_heads, self.head_dim
                        )[:, :, self.n_heads :].squeeze(2)
                        cache.update_indexer(raw_keys, position_ids)
                        return None

        if (
            zero_padding
            and batch == 1
            and seq_len == 1
            and cache is not None
            and getattr(self, "_heylook_index_share_active", False)
            and _qwen4_env_enabled("HEYLOOK_QWEN4_MTP_INDEX_SHARE", True)
        ):
            past_len = cache.offset
            past_index_len = getattr(cache, "index_offset", past_len)
            if isinstance(past_index_len, int):
                key_len = past_index_len + 1
                complete_count = key_len // self.compress_ratio
                saved = getattr(self, "_heylook_index_share_state", None)
                if saved is not None and saved[1] == complete_count:
                    if position_ids is None:
                        position_ids = self._default_position_ids(batch, past_len, seq_len)
                    raw_keys = qk.reshape(
                        batch, seq_len, self.n_heads + self.kv_heads, self.head_dim
                    )[:, :, self.n_heads :].squeeze(2)
                    cache.update_indexer(raw_keys, position_ids)
                    return SimpleNamespace(
                        selected_blocks=saved[0],
                        query_ends=mx.array([[key_len]], dtype=mx.int32),
                        complete_counts=mx.array([[complete_count]], dtype=mx.int32),
                        left_padding=mx.zeros((batch,), dtype=mx.int32),
                        key_len=key_len,
                        zero_padding=True,
                    )
                res = upstream(self, qk, cache, position_ids)
                if res is not None:
                    self._heylook_index_share_state = (res.selected_blocks, complete_count)
                return res

        return upstream(self, qk, cache, position_ids)

    _select_from_projected._heylook_patch = PATCH_QWEN4_QSA_SELECT_FAST
    _select_from_projected._heylook_upstream = upstream
    indexer_cls.select_from_projected = _select_from_projected
    return True


def install_qwen4_mtp_index_share() -> bool:
    """Scope QSA ``IndexShare`` to chained steps inside ``Qwen4ExpMTPDraftModel.draft_block``."""
    try:
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
            Qwen4ExpMTPDraftModel,
        )
    except ImportError:
        return False
    own = Qwen4ExpMTPDraftModel.__dict__.get("draft_block")
    if getattr(own, "_heylook_patch", None) == PATCH_QWEN4_MTP_INDEX_SHARE:
        return True
    upstream = getattr(Qwen4ExpMTPDraftModel, "draft_block", None)
    if not callable(upstream):
        return False
    params = tuple(inspect.signature(upstream).parameters)
    if params[:6] != (
        "self",
        "last_bonus",
        "hidden",
        "cache",
        "block_size",
        "sampler",
    ):
        logging.warning(
            "%s stood down: Qwen4ExpMTPDraftModel.draft_block signature changed",
            PATCH_QWEN4_MTP_INDEX_SHARE,
        )
        return False

    @wraps(upstream)
    def _draft_block(
        self,
        last_bonus,
        hidden,
        cache,
        block_size,
        sampler,
        *args,
        **kwargs,
    ):
        indexers = [
            getattr(getattr(layer, "self_attn", None), "indexer", None)
            for layer in (getattr(self, "layers", None) or ())
        ]
        indexers = [idx for idx in indexers if idx is not None]
        for idx in indexers:
            idx._heylook_index_share_active = True
            idx._heylook_index_share_state = None
        try:
            return upstream(
                self, last_bonus, hidden, cache, block_size, sampler, *args, **kwargs
            )
        finally:
            for idx in indexers:
                idx._heylook_index_share_active = False
                idx._heylook_index_share_state = None

    _draft_block._heylook_patch = PATCH_QWEN4_MTP_INDEX_SHARE
    _draft_block._heylook_upstream = upstream
    Qwen4ExpMTPDraftModel.draft_block = _draft_block
    return True


_NATIVE_GDN_CAPS: Optional[tuple[bool, bool, bool]] = None


def native_gdn_enabled() -> bool:
    """True unless ``HEYLOOK_NATIVE_GDN`` is explicitly turned off."""
    return _qwen4_env_enabled("HEYLOOK_NATIVE_GDN", default=True)


def _reset_native_gdn_caps_cache() -> None:
    global _NATIVE_GDN_CAPS
    _NATIVE_GDN_CAPS = None


def _native_gdn_caps() -> tuple[bool, bool, bool]:
    """Return ``(available, supports_mask, supports_intermediate_states)`` for ``mx.fast.gated_delta_update``."""
    global _NATIVE_GDN_CAPS
    if _NATIVE_GDN_CAPS is not None:
        return _NATIVE_GDN_CAPS
    try:
        import mlx.core as mx
    except Exception:
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    fn = getattr(getattr(mx, "fast", None), "gated_delta_update", None)
    if not callable(fn) or not mx.metal.is_available():
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    q = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    k = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    v = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    g = mx.ones((1, 2, 1), dtype=mx.float32)
    beta = mx.zeros((1, 2, 1), dtype=mx.float32)
    h0 = mx.zeros((1, 1, 32, 32), dtype=mx.float32)

    try:
        out, st = fn(q, k, v, g, beta, initial_state=h0)
        mx.eval(out, st)
    except Exception:
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    supports_mask = False
    try:
        m = mx.ones((1, 2), dtype=mx.bool_)
        out_m, st_m = fn(q, k, v, g, beta, initial_state=h0, mask=m)
        mx.eval(out_m, st_m)
        supports_mask = True
    except Exception:
        supports_mask = False

    supports_inter = False
    try:
        out_i, st_i = fn(q, k, v, g, beta, initial_state=h0, intermediate_states=True)
        mx.eval(out_i, st_i)
        supports_inter = tuple(st_i.shape) == (2, 1, 1, 32, 32)
    except Exception:
        supports_inter = False

    _NATIVE_GDN_CAPS = (True, supports_mask, supports_inter)
    return _NATIVE_GDN_CAPS


def _run_native_gdn(
    q,
    k,
    v,
    g,
    beta,
    state,
    mask=None,
    state_steps: Optional[int] = None,
):
    """Run ``mx.fast.gated_delta_update`` when available, or return ``None`` to fall back."""
    if not native_gdn_enabled():
        return None
    try:
        import mlx.core as mx
    except Exception:
        return None
    if mx.default_device() != mx.gpu:
        return None
    fn = getattr(getattr(mx, "fast", None), "gated_delta_update", None)
    if not callable(fn):
        return None

    avail, has_mask, has_inter = _native_gdn_caps()
    if not avail:
        return None
    if mask is not None and not has_mask:
        return None
    if state_steps is not None and state_steps > 0 and not has_inter:
        return None

    state_dtype = state.dtype if state is not None else mx.float32
    try:
        if state_steps is None:
            y, new_state = fn(q, k, v, g, beta, initial_state=state, mask=mask)
            if new_state.dtype != state_dtype:
                new_state = new_state.astype(state_dtype)
            return y, new_state
        if state_steps == 0:
            y, new_state = fn(q, k, v, g, beta, initial_state=state, mask=mask)
            if new_state.dtype != state_dtype:
                new_state = new_state.astype(state_dtype)
            empty = mx.zeros((q.shape[0], 0, *new_state.shape[1:]), dtype=state_dtype)
            return y, new_state, empty
        y, all_states = fn(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            mask=mask,
            intermediate_states=True,
        )
        final_state = all_states[-1]
        stacked = mx.swapaxes(all_states[:state_steps], 0, 1)
        if final_state.dtype != state_dtype:
            final_state = final_state.astype(state_dtype)
        if stacked.dtype != state_dtype:
            stacked = stacked.astype(state_dtype)
        return y, final_state, stacked
    except (TypeError, ValueError, RuntimeError):
        return None


def install_native_gated_delta() -> bool:
    """Route ``mlx_vlm`` Gated Delta Net kernels through native ``mx.fast.gated_delta_update``.

    Unlocks MLX's native NAX chunked prefill kernel, Metal mask support, and
    ``intermediate_states`` rollback capture while falling back cleanly to
    upstream ``mlx_vlm`` whenever disabled (``HEYLOOK_NATIVE_GDN=off``) or
    unsupported by the active MLX build.
    """
    avail, has_mask, has_inter = _native_gdn_caps()
    if not avail:
        return False

    patched_any = False

    try:
        from mlx_vlm.models.qwen3_5 import gated_delta as q35_gd
    except ImportError:
        q35_gd = None

    if q35_gd is not None:
        orig_kernel = getattr(q35_gd, "gated_delta_kernel", None)
        if callable(orig_kernel):
            if getattr(orig_kernel, "_heylook_patch", None) == PATCH_NATIVE_GDN:
                patched_any = True
            else:
                def _q35_native_kernel(q, k, v, g, beta, state, mask=None):
                    res = _run_native_gdn(q, k, v, g, beta, state, mask=mask, state_steps=None)
                    if res is not None:
                        return res
                    return orig_kernel(q, k, v, g, beta, state, mask)

                _q35_native_kernel._heylook_patch = PATCH_NATIVE_GDN
                _q35_native_kernel._heylook_upstream = orig_kernel
                q35_gd.gated_delta_kernel = _q35_native_kernel
                patched_any = True

        orig_with_states = getattr(q35_gd, "gated_delta_update_with_states", None)
        compute_g_beta = getattr(q35_gd, "_compute_g_beta", None)
        if callable(orig_with_states) and callable(compute_g_beta):
            if getattr(orig_with_states, "_heylook_patch", None) == PATCH_NATIVE_GDN:
                patched_any = True
            else:
                def _q35_native_with_states(
                    q,
                    k,
                    v,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    state=None,
                    mask=None,
                    use_kernel=True,
                    state_steps=None,
                ):
                    if use_kernel and native_gdn_enabled():
                        import mlx.core as mx

                        B, T, _Hk, Dk = k.shape
                        steps = T if state_steps is None else int(state_steps)
                        if 0 <= steps <= T and mx.default_device() == mx.gpu and mx.metal.is_available():
                            g, beta = compute_g_beta(A_log, a, b, dt_bias)
                            if g.ndim == 3:
                                init = (
                                    state
                                    if state is not None
                                    else mx.zeros((B, v.shape[-2], v.shape[-1], Dk), dtype=mx.float32)
                                )
                                res = _run_native_gdn(
                                    q, k, v, g, beta, init, mask=mask, state_steps=steps
                                )
                                if res is not None:
                                    return res
                    return orig_with_states(
                        q,
                        k,
                        v,
                        a,
                        b,
                        A_log,
                        dt_bias,
                        state=state,
                        mask=mask,
                        use_kernel=use_kernel,
                        state_steps=state_steps,
                    )

                _q35_native_with_states._heylook_patch = PATCH_NATIVE_GDN
                _q35_native_with_states._heylook_upstream = orig_with_states
                q35_gd.gated_delta_update_with_states = _q35_native_with_states
                patched_any = True

    try:
        from mlx_vlm.models import gated_delta as top_gd
    except ImportError:
        top_gd = None

    if top_gd is not None:
        orig_top = getattr(top_gd, "gated_delta_kernel", None)
        if callable(orig_top):
            if getattr(orig_top, "_heylook_patch", None) == PATCH_NATIVE_GDN:
                patched_any = True
            else:
                def _top_native_kernel(q, k, v, g, beta, state, mask=None, state_steps=None):
                    res = _run_native_gdn(
                        q, k, v, g, beta, state, mask=mask, state_steps=state_steps
                    )
                    if res is not None:
                        return res
                    return orig_top(q, k, v, g, beta, state, mask, state_steps)

                _top_native_kernel._heylook_patch = PATCH_NATIVE_GDN
                _top_native_kernel._heylook_upstream = orig_top
                top_gd.gated_delta_kernel = _top_native_kernel
                patched_any = True

    if patched_any:
        logging.info(
            "%s active (mask=%s, intermediate_states=%s)",
            PATCH_NATIVE_GDN,
            has_mask,
            has_inter,
        )
    return patched_any


def _bind_qwen4_shared(model, lm) -> bool:
    """Bind the pieces a Qwen4 model shares with Qwen 3.5, plus its own Wave 1
    decode/verify bindings, and nothing else.

    The vision tower subclasses Qwen3-VL's. The Qwen 3.5
    verify binding and ``_heylook_qwen3_5_suffix_embed`` assume Qwen 3.5's
    decoder layout and stay off.
    """
    gdn_ok = install_native_gated_delta()
    vision_ok = bind_qwen3_5_vision(model)
    hc_ok = bind_qwen4_hc_verify(lm)
    hc_fused_ok = bind_qwen4_hc_fused_down_inject(lm)
    trim_ok = install_qwen4_qsa_trim_preserve()
    rope_ok = install_qwen4_qsa_single_rope()
    qsa_select_ok = install_qwen4_qsa_select_fast()
    mtp_share_ok = install_qwen4_mtp_index_share()
    sdpa_ok = bind_qwen4_dense_verify_sdpa(lm)
    ple_ok = install_qwen4_ple_fast_path()
    from .qwen4_moe_kernels import bind_qwen4_moe_fused

    moe_ok = bind_qwen4_moe_fused(lm)
    inner = getattr(lm, "model", None)
    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
    suffix_ok = (
        getattr(inner, "embed_tokens", None) is not None
        and callable(getattr(lm, "get_rope_index", None))
        and not getattr(vision_cfg, "deepstack_visual_indexes", None)
    )
    if suffix_ok:
        lm._heylook_qwen4_suffix_embed = True
    bound = bool(
        gdn_ok
        or vision_ok
        or hc_ok
        or hc_fused_ok
        or trim_ok
        or rope_ok
        or qsa_select_ok
        or mtp_share_ok
        or sdpa_ok
        or ple_ok
        or moe_ok
        or suffix_ok
    )
    if bound:
        lm._heylook_qwen4_runtime = True
    return bound


def bind_qwen3_5_runtime(model) -> bool:
    """Bind all Heylook-owned Qwen 3.5 / 3.8 runtime optimizations onto ``model``.

    A Qwen4 model gets the shared subset only (``_bind_qwen4_shared``)."""
    if _is_mock(model):
        return False
    if getattr(model, "_heylook_native_model", False) or getattr(
        getattr(model, "language_model", None), "_heylook_native_model", False
    ):
        return bool(
            getattr(getattr(model, "language_model", None), "_heylook_qwen4_runtime", True)
        )
    lm = getattr(model, "language_model", None)
    if _is_mock(lm):
        return False
    lm_mod = type(lm).__module__
    if any(tag in lm_mod for tag in _QWEN4_LM_MODULES):
        return _bind_qwen4_shared(model, lm)
    if not any(tag in lm_mod for tag in _QWEN_LM_MODULES):
        return False

    gdn_ok = install_native_gated_delta()
    verify_ok = _bind_qwen3_5_verify(lm)
    vision_ok = bind_qwen3_5_vision(model)

    inner = getattr(lm, "model", None)
    model_mod = type(model).__module__
    if (
        getattr(inner, "embed_tokens", None) is not None
        and callable(getattr(lm, "get_rope_index", None))
        and (".qwen3_5." in model_mod or ".qwen3_5_moe." in model_mod or any(tag in lm_mod for tag in _QWEN_LM_MODULES))
    ):
        lm._heylook_qwen3_5_suffix_embed = True

    bound = bool(gdn_ok or verify_ok or vision_ok)
    if bound:
        lm._heylook_qwen3_5_runtime = True
    return bound
