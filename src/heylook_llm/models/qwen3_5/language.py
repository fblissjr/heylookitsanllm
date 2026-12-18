"""Pure-MLX ``B=1`` Qwen 3.5 / Qwen 3.8 language model (dense and MoE).

Zero ``mlx_vlm`` or ``providers/`` imports. Incorporates:
- Load-time 4-way GDN input projection fusion (``in_proj_qkv + in_proj_z +
  in_proj_b + in_proj_a``), 3-way FA QKV fusion (``q_proj + k_proj + v_proj``),
  and 2-way dense MLP fusion (``gate_proj + up_proj``) via
  ``fuse_quantized_linears(..., rebind_slices=True)`` (flat weight memory).
- Fused small-``T`` GDN ``Conv1d + SiLU + conv_state`` Metal kernel via
  ``GatedDeltaNetBase`` (off-switch: ``HEYLOOK_GDN_FUSED_CONV=0``).
- Native ``mx.fast.gated_delta_update`` NAX chunked prefill and rollback capture.
- Fused 2-launch Metal MoE kernel (``run_fused_qwen4_moe``) on quantized
  128+-expert MoE checkpoints.
- Single-launch batched causal SDPA on speculative verify and adaptive per-``T``
  4-bit/8-bit multi-token QMV on wide dense MLPs and the 248k LM head.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.attention import scaled_dot_product_attention
from .._primitives.caches import (
    ArraysCache,
    KVCache,
    create_attention_mask,
    rollback_speculative_cache as _native_rollback_speculative_cache,
    start_speculative_cache,
)
from .._primitives.gated_delta import GatedDeltaNetBase
from .._primitives.kernels.linear_kernels import (
    FusedQuantizedLinears,
    MAX_VERIFY_T,
    MIN_QMV_OUT_ROWS,
    MIN_VERIFY_T,
    fuse_quantized_linears,
    native_8bit_qmv_beats_hoisted_for_t,
    qmv_fused,
    qmv_multi,
)
from .._primitives.kernels.moe_kernels import (
    bind_native_qwen4_moe_fused,
    run_fused_qwen4_moe,
)
from .._primitives.moe import SwitchGLU
from .._primitives.protocol import LanguageModelOutput
from .._primitives.rope import apply_multimodal_rotary_pos_emb, build_mrope
from .config import Qwen3_5ModelConfig, Qwen3_5TextConfig


@partial(mx.compile, shapeless=True)
def swiglu(gate: mx.array, x: mx.array) -> mx.array:
    return nn.silu(gate) * x


@partial(mx.compile, shapeless=True)
def _apply_attn_gate(output: mx.array, gate: mx.array) -> mx.array:
    return output * mx.sigmoid(gate)


def _cache_position_offset(cache: Any) -> int:
    if cache is None:
        return 0
    off = getattr(cache, "offset", 0)
    if isinstance(off, mx.array):
        return int(off.max().item()) if off.ndim > 0 else int(off.item())
    return int(off or 0)


def _project_logits(
    hidden: mx.array, projection: Any, logits_to_keep: Any = None
) -> mx.array:
    if logits_to_keep is None:
        return projection(hidden)
    if isinstance(logits_to_keep, int):
        if logits_to_keep > 0 and hidden.shape[1] > logits_to_keep:
            hidden = hidden[:, -logits_to_keep:, :]
        return projection(hidden)
    return projection(hidden[:, logits_to_keep, :])


def _should_use_hoisted_qmv(mod: Any, seq_len: int) -> bool:
    bits = getattr(mod, "bits", None)
    if bits == 4:
        return True
    if bits == 8:
        return not native_8bit_qmv_beats_hoisted_for_t(mod, seq_len)
    return False


def _project_linear(mod: Any, x: mx.array) -> mx.array:
    seq_len = int(x.shape[1]) if x.ndim == 3 else 0
    if (
        MIN_VERIFY_T <= seq_len <= MAX_VERIFY_T
        and isinstance(mod, nn.QuantizedLinear)
        and _should_use_hoisted_qmv(mod, seq_len)
    ):
        qmv = qmv_multi(mod, x, min_out_rows=1)
        if qmv is not None:
            return qmv
    return mod(x)


def _project_fused(fused: FusedQuantizedLinears, x: mx.array) -> list[mx.array]:
    seq_len = int(x.shape[1]) if x.ndim == 3 else 0
    if MIN_VERIFY_T <= seq_len <= MAX_VERIFY_T and _should_use_hoisted_qmv(
        fused, seq_len
    ):
        qmv = qmv_multi(fused, x, min_out_rows=1)
        if qmv is not None:
            return list(mx.split(qmv, fused.splits, axis=-1))
    return list(fused.project(x))


class Qwen3_5MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self._fused_gate_up: Optional[FusedQuantizedLinears] = None

    def try_fuse_gate_up(self) -> bool:
        fused = fuse_quantized_linears(
            (self.gate_proj, self.up_proj), rebind_slices=True
        )
        self._fused_gate_up = fused
        return fused is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up is not None:
            gate, up = _project_fused(self._fused_gate_up, x)
            return _project_linear(self.down_proj, swiglu(gate, up))

        seq_len = int(x.shape[1]) if x.ndim == 3 else 0
        if (
            MIN_VERIFY_T <= seq_len <= MAX_VERIFY_T
            and isinstance(self.gate_proj, nn.QuantizedLinear)
            and _should_use_hoisted_qmv(self.gate_proj, seq_len)
        ):
            fused_qmv = qmv_fused((self.gate_proj, self.up_proj), x, min_out_rows=1)
            if fused_qmv is not None:
                return _project_linear(
                    self.down_proj, swiglu(fused_qmv[0], fused_qmv[1])
                )

        return _project_linear(
            self.down_proj, swiglu(self.gate_proj(x), self.up_proj(x))
        )


class Qwen3_5SparseMoeBlock(nn.Module):
    def __init__(self, args: Qwen3_5TextConfig) -> None:
        super().__init__()
        dim = args.hidden_size
        self.num_experts = int(args.num_experts)
        self.top_k = int(args.num_experts_per_tok)
        self.norm_topk_prob = bool(args.norm_topk_prob)

        self.gate = nn.Linear(dim, self.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            dim, int(args.moe_intermediate_size), self.num_experts
        )
        self.shared_expert = Qwen3_5MLP(
            dim, int(args.shared_expert_intermediate_size)
        )
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        fused = run_fused_qwen4_moe(self, x)
        if fused is not None:
            return fused

        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)

        shared_y = self.shared_expert(x)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        return y + shared_y


class Qwen3_5GatedDeltaNet(GatedDeltaNetBase):
    """Native Qwen 3.5/3.8 GDN with load-time 4-way (or 2+2) projection fusion."""

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__(config)
        self._fused_in_proj_4: Optional[FusedQuantizedLinears] = None
        self._fused_qkv_z: Optional[FusedQuantizedLinears] = None
        self._fused_b_a: Optional[FusedQuantizedLinears] = None

    def try_fuse_projections(self) -> bool:
        self._cached_conv_weight()
        fused4 = fuse_quantized_linears(
            (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a),
            rebind_slices=True,
        )
        if fused4 is not None:
            self._fused_in_proj_4 = fused4
            self._fused_qkv_z = None
            self._fused_b_a = None
            return True
        self._fused_in_proj_4 = None
        self._fused_qkv_z = fuse_quantized_linears(
            (self.in_proj_qkv, self.in_proj_z), rebind_slices=True
        )
        self._fused_b_a = fuse_quantized_linears(
            (self.in_proj_b, self.in_proj_a), rebind_slices=True
        )
        return self._fused_qkv_z is not None or self._fused_b_a is not None

    def _project_output(self, x: mx.array) -> mx.array:
        return _project_linear(self.out_proj, x)

    def _project_inputs(
        self, inputs: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        if self._fused_in_proj_4 is not None:
            qkv, z, b, a = _project_fused(self._fused_in_proj_4, inputs)
            return qkv, z, b, a
        if self._fused_qkv_z is not None:
            qkv, z = _project_fused(self._fused_qkv_z, inputs)
        else:
            qkv = _project_linear(self.in_proj_qkv, inputs)
            z = _project_linear(self.in_proj_z, inputs)
        if self._fused_b_a is not None:
            b, a = _project_fused(self._fused_b_a, inputs)
        else:
            b = _project_linear(self.in_proj_b, inputs)
            a = _project_linear(self.in_proj_a, inputs)
        return qkv, z, b, a


class Qwen3_5Attention(nn.Module):
    def __init__(self, args: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.num_key_value_heads = args.num_key_value_heads
        self.num_attention_heads = args.num_attention_heads
        self.head_dim = args.head_dim or (args.hidden_size // args.num_attention_heads)
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            args.hidden_size,
            self.num_attention_heads * self.head_dim * 2,
            bias=args.attention_bias,
        )
        self.k_proj = nn.Linear(
            args.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.v_proj = nn.Linear(
            args.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            args.hidden_size,
            bias=args.attention_bias,
        )

        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)

        rp = args.rope_parameters or {}
        rotary_dim = int(self.head_dim * float(rp.get("partial_rotary_factor", 0.25)))
        self.rotary_emb = build_mrope(
            rotary_dim,
            max_position_embeddings=args.max_position_embeddings,
            base=float(rp.get("rope_theta", 100000)),
            mrope_section=rp.get("mrope_section", (11, 11, 10)),
            rope_parameters=rp,
        )
        self._fused_qkv: Optional[FusedQuantizedLinears] = None

    def try_fuse_qkv(self) -> bool:
        fused = fuse_quantized_linears(
            (self.q_proj, self.k_proj, self.v_proj), rebind_slices=True
        )
        self._fused_qkv = fused
        return fused is not None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        if self._fused_qkv is not None:
            q_proj_output, keys, values = _project_fused(self._fused_qkv, x)
        else:
            q_proj_output = _project_linear(self.q_proj, x)
            keys = _project_linear(self.k_proj, x)
            values = _project_linear(self.v_proj, x)

        queries, gate = mx.split(
            q_proj_output.reshape(batch, seq_len, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, seq_len, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            keys.reshape(batch, seq_len, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(batch, seq_len, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        kv_seq_len = seq_len
        if position_ids is None:
            cache_offset = _cache_position_offset(cache) if cache is not None else 0
            kv_seq_len += cache_offset + 1
            pos = mx.arange(cache_offset, cache_offset + seq_len, dtype=mx.int32)
            position_ids = mx.broadcast_to(pos[None, None, :], (3, batch, seq_len))
        elif cache is not None:
            kv_seq_len += _cache_position_offset(cache) + 1

        if position_embeddings is None:
            queries, keys = self.rotary_emb.apply_rotary(
                queries, keys, position_ids, unsqueeze_dim=1
            )
        else:
            cos, sin = position_embeddings
            queries, keys = apply_multimodal_rotary_pos_emb(
                queries, keys, cos, sin, style="interleaved", unsqueeze_dim=1
            )

        if mask is not None and isinstance(mask, mx.array):
            mask = mask[..., : int(kv_seq_len)]

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        return _project_linear(self.o_proj, _apply_attn_gate(output, gate))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, args: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_linear = (layer_idx + 1) % args.full_attention_interval != 0
        if self.is_linear:
            self.linear_attn = Qwen3_5GatedDeltaNet(args)
        else:
            self.self_attn = Qwen3_5Attention(args)

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        if args.is_moe:
            self.mlp: nn.Module = Qwen3_5SparseMoeBlock(args)
        else:
            self.mlp = Qwen3_5MLP(args.hidden_size, int(args.intermediate_size))

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        if self.is_linear:
            r = self.linear_attn(self.input_layernorm(x), mask, cache)
        else:
            r = self.self_attn(
                self.input_layernorm(x),
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3_5Model(nn.Module):
    def __init__(self, args: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Qwen3_5DecoderLayer(args=args, layer_idx=i)
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ssm_idx = 0
        self.fa_idx = min(args.full_attention_interval - 1, max(0, len(self.layers) - 1))

    @property
    def execution_layers(self) -> list[Qwen3_5DecoderLayer]:
        return self.layers

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids: Optional[list[int]] = None,
        hidden_sink: Optional[list[mx.array]] = None,
    ) -> mx.array:
        del mask
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        layers = self.execution_layers
        if cache is None:
            cache = [None] * len(layers)

        fa_cache = cache[self.fa_idx] if self.fa_idx < len(cache) else None
        ssm_cache = cache[self.ssm_idx] if self.ssm_idx < len(cache) else None
        fa_mask = create_attention_mask(h, fa_cache)
        ssm_mask = (
            ssm_cache.make_mask(h.shape[1])
            if ssm_cache is not None and hasattr(ssm_cache, "make_mask")
            else None
        )

        position_embeddings = None
        if position_ids is not None:
            for layer in layers:
                if not layer.is_linear:
                    if not layer.self_attn.rotary_emb.fused_apply:
                        position_embeddings = layer.self_attn.rotary_emb(
                            h, position_ids
                        )
                    break

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        for i, (layer, c) in enumerate(zip(layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(
                h,
                mask=layer_mask,
                cache=c,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            if hidden_sink is not None and i in capture_set:
                hidden_sink.append(h)

        return self.norm(h)


class Qwen3_5LanguageModel(nn.Module):
    requires_uniform_batch_acceptance = True
    _heylook_native_model = True
    _heylook_qwen3_5_runtime = True
    _heylook_qwen3_5_suffix_embed = True

    def __init__(
        self,
        args: Qwen3_5TextConfig,
        config: Optional[Qwen3_5ModelConfig] = None,
    ) -> None:
        super().__init__()
        self.args = args
        self.config = config
        self.model_type = args.model_type
        self.model = Qwen3_5Model(args)
        self._position_ids: Optional[mx.array] = None
        self._rope_deltas: Optional[mx.array] = None

        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def bind_runtime_optimizations(self) -> bool:
        """Fuse GDN 4-way, FA QKV, dense MLP gate+up, and prebuild MoE plans."""
        bound = False
        moe_bound = bool(self.args.is_moe and bind_native_qwen4_moe_fused(self))
        if moe_bound:
            bound = True
        for idx, layer in enumerate(self.model.layers):
            layer_fused = False
            if layer.is_linear:
                if layer.linear_attn.try_fuse_projections():
                    bound = True
                    layer_fused = True
            else:
                if layer.self_attn.try_fuse_qkv():
                    bound = True
                    layer_fused = True
            if isinstance(layer.mlp, Qwen3_5MLP):
                if layer.mlp.try_fuse_gate_up():
                    bound = True
                    layer_fused = True
            elif isinstance(layer.mlp, Qwen3_5SparseMoeBlock):
                if not getattr(layer.mlp, "_heylook_moe_fused_bound", False):
                    if layer.mlp.shared_expert.try_fuse_gate_up():
                        bound = True
                        layer_fused = True
            if layer_fused and (idx + 1) % 4 == 0:
                mx.clear_cache()
        if bound:
            mx.clear_cache()
        return bound

    def chunked_prefill_policy(
        self,
        *,
        input_ids: Any = None,
        inputs_embeds: Any = None,
        prompt_cache: Any = None,
        draft_model: Any = None,
        draft_kind: Optional[str] = None,
        prefill_kwargs: Optional[dict[str, Any]] = None,
    ) -> bool:
        del input_ids, inputs_embeds, prompt_cache
        prefill_kwargs = prefill_kwargs or {}
        if draft_model is None:
            return True
        if draft_kind == "mtp":
            return bool(prefill_kwargs.get("return_hidden", False)) and bool(
                prefill_kwargs.get("return_shared_kv", False)
            )
        if draft_kind in ("dflash", "eagle3"):
            return prefill_kwargs.get("capture_layer_ids") is not None
        return draft_kind is None

    def rollback_speculative_cache(
        self,
        caches: list[Any],
        rollback_state: Any,
        accepted: Any,
        block_size: int,
    ) -> int:
        return _native_rollback_speculative_cache(
            caches, rollback_state, accepted, block_size
        )

    def get_rope_index(
        self,
        input_ids: mx.array,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array]:
        batch_size, seq_length = input_ids.shape
        if self.config is None or (image_grid_thw is None and video_grid_thw is None):
            if attention_mask is not None:
                position_ids = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
                max_position_ids = position_ids.max(axis=-1, keepdims=True)
                position_ids = mx.where(
                    attention_mask == 0, mx.ones_like(position_ids), position_ids
                )
                mrope_position_deltas = (
                    max_position_ids + 1 - attention_mask.sum(axis=-1, keepdims=True)
                )
            else:
                position_ids = mx.broadcast_to(
                    mx.arange(seq_length).reshape(1, -1), (batch_size, seq_length)
                )
                mrope_position_deltas = mx.zeros(
                    (batch_size, 1), dtype=input_ids.dtype
                )
            return position_ids, mrope_position_deltas

        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        # Expand each video grid (t, h, w) into t rows of (1, h, w), matching the
        # processor's per-temporal-group vision blocks.
        if video_grid_thw is not None:
            rows = []
            for thw in video_grid_thw.tolist():
                rows.extend([[1, thw[1], thw[2]]] * int(thw[0]))
            video_grid_thw = mx.array(rows, dtype=mx.int32)

        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = mx.ones_like(input_ids)
        position_ids = mx.ones(
            (3, batch_size, seq_length), dtype=input_ids.dtype
        )
        mrope_position_deltas = []
        image_index, video_index = 0, 0
        for i, row_ids in enumerate(total_input_ids):
            row_mask = attention_mask[i].tolist()
            input_tokens = [
                token
                for token, keep in zip(row_ids.tolist(), row_mask)
                if keep == 1
            ]
            vision_tokens = [
                input_tokens[idx + 1]
                for idx, token in enumerate(input_tokens[:-1])
                if token == vision_start_token_id
            ]
            image_nums = sum(token == image_token_id for token in vision_tokens)
            video_nums = sum(token == video_token_id for token in vision_tokens)
            llm_pos_ids_list: list[mx.array] = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums
            for _ in range(image_nums + video_nums):
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                if ed_image < ed_video:
                    t, h, w = (
                        image_grid_thw[image_index][0],
                        image_grid_thw[image_index][1],
                        image_grid_thw[image_index][2],
                    )
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t, h, w = (
                        video_grid_thw[video_index][0],
                        video_grid_thw[video_index][1],
                        video_grid_thw[video_index][2],
                    )
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t = int(t.item())
                llm_grid_h = int(h.item()) // spatial_merge_size
                llm_grid_w = int(w.item()) // spatial_merge_size
                text_len = ed - st
                st_idx = (
                    int(llm_pos_ids_list[-1].max().item()) + 1
                    if llm_pos_ids_list
                    else 0
                )
                index = mx.broadcast_to(mx.arange(text_len).reshape(1, text_len), (3, text_len))
                llm_pos_ids_list.append(index + st_idx)

                t_index = mx.broadcast_to(
                    mx.arange(llm_grid_t).reshape(llm_grid_t, 1),
                    (llm_grid_t, llm_grid_h * llm_grid_w),
                ).flatten()
                h_index = mx.broadcast_to(
                    mx.arange(llm_grid_h).reshape(1, llm_grid_h, 1),
                    (llm_grid_t, llm_grid_h, llm_grid_w),
                ).flatten()
                w_index = mx.broadcast_to(
                    mx.arange(llm_grid_w).reshape(1, 1, llm_grid_w),
                    (llm_grid_t, llm_grid_h, llm_grid_w),
                ).flatten()
                llm_pos_ids_list.append(
                    mx.stack([t_index, h_index, w_index]) + text_len + st_idx
                )
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w

            if st < len(input_tokens):
                st_idx = (
                    int(llm_pos_ids_list[-1].max().item()) + 1
                    if llm_pos_ids_list
                    else 0
                )
                text_len = len(input_tokens) - st
                t_index = mx.broadcast_to(
                    mx.arange(text_len).reshape(1, text_len), (3, text_len)
                )
                llm_pos_ids_list.append(t_index + st_idx)

            if not llm_pos_ids_list:
                mrope_position_deltas.append(0)
                continue

            llm_positions = mx.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
            compact_max_position = llm_positions.max()
            padded_positions = [[1] * seq_length for _ in range(3)]
            compact_positions = llm_positions.tolist()
            compact_idx = 0
            for col, keep in enumerate(row_mask):
                if keep == 1:
                    for dim in range(3):
                        padded_positions[dim][col] = compact_positions[dim][compact_idx]
                    compact_idx += 1
            llm_positions = mx.array(padded_positions, dtype=position_ids.dtype)
            mask_arr = mx.array(row_mask, dtype=mx.bool_)
            expanded_mask = mx.broadcast_to(
                mx.expand_dims(mask_arr, axis=0), (3, 1, seq_length)
            )
            expanded_positions = mx.expand_dims(llm_positions, axis=1)
            new_positions = mx.where(
                expanded_mask, expanded_positions, position_ids[:, i : i + 1, :]
            )
            position_ids = mx.concatenate(
                [position_ids[:, :i, :], new_positions, position_ids[:, i + 1 :, :]],
                axis=1,
            )
            mrope_position_deltas.append(compact_max_position + 1 - len(input_tokens))

        return position_ids, mx.array(mrope_position_deltas).reshape(-1, 1)

    def _resolve_position_ids(
        self,
        inputs: mx.array,
        cache: Optional[list[Any]],
        position_ids: Optional[mx.array],
        rope_deltas_kw: Optional[mx.array],
        image_grid_thw: Optional[mx.array],
        video_grid_thw: Optional[mx.array],
        rope_mask: Optional[mx.array],
    ) -> Optional[mx.array]:
        batch_size, seq_length = inputs.shape
        cache_offset = 0
        if cache and self.model.fa_idx < len(cache) and cache[self.model.fa_idx] is not None:
            cache_offset = _cache_position_offset(cache[self.model.fa_idx])

        if position_ids is not None:
            if position_ids.shape[-1] > seq_length:
                return position_ids[..., cache_offset : cache_offset + seq_length]
            return position_ids

        if rope_mask is not None and rope_mask.ndim != 2:
            return None

        if (
            (cache is not None and cache_offset == 0)
            or self._rope_deltas is None
            or cache is None
        ):
            if self._position_ids is not None:
                if (
                    self._position_ids.ndim == 3
                    and self._position_ids.shape[1] == batch_size
                    and self._position_ids.shape[-1] >= cache_offset + seq_length
                ):
                    return self._position_ids[
                        :, :, cache_offset : cache_offset + seq_length
                    ]
                if (
                    self._position_ids.ndim == 2
                    and self._position_ids.shape[0] == batch_size
                    and self._position_ids.shape[-1] >= cache_offset + seq_length
                ):
                    return self._position_ids[
                        :, cache_offset : cache_offset + seq_length
                    ]
            position_ids, rope_deltas = self.get_rope_index(
                inputs, image_grid_thw, video_grid_thw, rope_mask
            )
            if image_grid_thw is None and video_grid_thw is None:
                rope_deltas = mx.zeros((batch_size, 1), dtype=rope_deltas.dtype)
            self._rope_deltas = rope_deltas
            self._position_ids = position_ids
            return position_ids

        rope_deltas_src = (
            rope_deltas_kw if rope_deltas_kw is not None else self._rope_deltas
        )
        delta = mx.array(cache_offset + rope_deltas_src if cache is not None else 0)
        if delta.ndim == 0:
            delta = mx.expand_dims(delta, axis=0)
        if delta.shape[0] < batch_size:
            delta = mx.tile(delta, (batch_size, 1))
        else:
            delta = delta[:batch_size]
        pos = mx.broadcast_to(mx.arange(seq_length).reshape(1, -1), (batch_size, seq_length))
        pos = mx.add(pos, delta)
        if rope_deltas_kw is not None or (
            self._position_ids is not None and self._position_ids.ndim == 3
        ):
            pos = mx.broadcast_to(pos[None, ...], (3, batch_size, seq_length))
        return pos

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        position_ids = kwargs.pop("position_ids", None)
        pixel_values = kwargs.pop("pixel_values", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        attention_mask = kwargs.pop("attention_mask", None)
        capture_layer_ids = kwargs.pop("capture_layer_ids", None)
        speculative_verify = bool(kwargs.pop("speculative_verify", False))
        return_hidden = bool(kwargs.pop("return_hidden", False))
        return_shared_kv = bool(kwargs.pop("return_shared_kv", False))
        skip_logits = bool(kwargs.pop("skip_logits", False))
        rope_deltas_kw = kwargs.pop("rope_deltas", None)
        logits_to_keep = kwargs.pop("logits_to_keep", None)

        if (
            mask is None
            and attention_mask is not None
            and attention_mask.shape[-1] == inputs.shape[-1]
        ):
            mask = attention_mask
        if pixel_values is not None:
            self._rope_deltas = None
            self._position_ids = None
        if rope_deltas_kw is not None:
            self._rope_deltas = rope_deltas_kw

        rope_mask = mask
        if mask is not None and isinstance(mask, mx.array) and mask.shape[-1] != inputs.shape[-1]:
            rope_mask = None

        position_ids = self._resolve_position_ids(
            inputs,
            cache,
            position_ids,
            rope_deltas_kw,
            image_grid_thw,
            video_grid_thw,
            rope_mask if isinstance(rope_mask, mx.array) else None,
        )

        tx = None
        if speculative_verify and cache is not None:
            tx = start_speculative_cache(cache, int(inputs.shape[1]))

        try:
            hidden_sink: Optional[list[mx.array]] = (
                [] if capture_layer_ids is not None else None
            )
            out = self.model(
                inputs,
                inputs_embeds=inputs_embeds,
                cache=cache,
                position_ids=position_ids,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=hidden_sink,
            )
            if return_hidden:
                if hidden_sink is None:
                    hidden_sink = []
                hidden_sink.append(out)

            if skip_logits:
                logits = None
            else:
                logits = self._project_head(out, logits_to_keep=logits_to_keep)
        except BaseException:
            if tx is not None:
                tx.abort()
            raise

        return LanguageModelOutput(
            logits=logits,
            hidden_states=hidden_sink,
            gdn_states=tx,
            shared_kv_states={} if return_shared_kv else None,
        )

    def _project_head(
        self, hidden: mx.array, *, logits_to_keep: Any = None
    ) -> mx.array:
        if logits_to_keep is None:
            seq_len = int(hidden.shape[1]) if hidden.ndim == 3 else 0
            if MIN_VERIFY_T <= seq_len <= MAX_VERIFY_T:
                head = (
                    self.model.embed_tokens
                    if self.args.tie_word_embeddings
                    else self.lm_head
                )
                if isinstance(
                    head, (nn.QuantizedLinear, nn.QuantizedEmbedding)
                ) and _should_use_hoisted_qmv(head, seq_len):
                    qmv = qmv_multi(head, hidden, min_out_rows=MIN_QMV_OUT_ROWS)
                    if qmv is not None:
                        return qmv
        projection = (
            self.model.embed_tokens.as_linear
            if self.args.tie_word_embeddings
            else self.lm_head
        )
        return _project_logits(hidden, projection, logits_to_keep)

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self._project_head(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._project_head(hidden), axis=-1).astype(mx.int32)

    def speculative_verify_hidden(
        self, inputs: mx.array, cache: list[Any]
    ) -> tuple[mx.array, dict[str, Any], Any]:
        out = self(
            inputs,
            cache=cache,
            capture_layer_ids=[],
            speculative_verify=True,
            return_hidden=True,
            return_shared_kv=True,
            skip_logits=True,
        )
        return out.hidden_states[-1], out.shared_kv_states, out.gdn_states

    def speculative_verify_logits(
        self, inputs: mx.array, cache: list[Any], sampler: Any
    ) -> tuple[mx.array, dict[str, Any], Any, mx.array]:
        out = self(
            inputs,
            cache=cache,
            capture_layer_ids=[],
            speculative_verify=True,
            return_hidden=True,
            return_shared_kv=True,
        )
        try:
            return (
                out.hidden_states[-1],
                out.shared_kv_states,
                out.gdn_states,
                sampler(out.logits),
            )
        except BaseException:
            if out.gdn_states is not None:
                out.gdn_states.abort()
            raise

    @property
    def layers(self) -> list[Qwen3_5DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        return [
            ArraysCache(size=2) if layer.is_linear else KVCache()
            for layer in self.layers
        ]

    @property
    def head_dim(self) -> int:
        return self.args.head_dim or (
            self.args.hidden_size // self.args.num_attention_heads
        )

    @property
    def n_kv_heads(self) -> int:
        return self.args.num_key_value_heads

    @property
    def quant_predicate(self):
        if not self.args.is_moe:
            return None

        def predicate(path: str, _module: Any):
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    @property
    def cast_predicate(self):
        def predicate(path: str) -> bool:
            return not path.endswith("A_log")

        return predicate
