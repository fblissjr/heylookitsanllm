"""Owned MTP & DFlash speculative runtime helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Replaces every private
``mlx_vlm.speculative.mtp._mtp_*`` and ``mlx_vlm.speculative.dflash._dflash_verify``
dependency in ``speculative_session``, ``dflash_runtime``, and ``b1_runner``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .caches import (
    abort_speculative_round,
    commit_speculative_round,
    iter_leaf_caches,
    start_speculative_cache,
)
from .kernels.linear_kernels import quantized_head_logits
from .protocol import LanguageModelOutput
from .verify_linear import supports_quantization, target_verify_linear

DECODE_BLOCK_SIZE = 8


@dataclass
class MTPVerifyResult:
    hidden: Any
    shared_kv_states: dict[str, Any]
    target_tokens: Optional[mx.array] = None
    rollback_state: Any = None
    committed_shared_kv: Optional[dict[str, Any]] = None

    def abort(self) -> None:
        abort_speculative_round(self.rollback_state)

    def commit(
        self,
        model: Any,
        caches: list[Any],
        accepted: Any,
        block_size: int,
    ) -> None:
        shared_kv = getattr(model, "shared_kv_from_cache", None)
        if callable(shared_kv):
            self.shared_kv_states = {}
        commit_speculative_round(
            model, caches, self.rollback_state, accepted, block_size
        )
        if callable(shared_kv):
            self.committed_shared_kv = shared_kv(caches)


def release_shared_kv(draft: Any) -> None:
    release = getattr(draft, "release_shared_kv", None)
    if callable(release):
        release()


def slice_shared_kv_after_reject(
    shared_kv_states: dict[str, Any], rejected: int
) -> dict[str, Any]:
    if rejected <= 0:
        return shared_kv_states
    next_shared_kv: dict[str, Any] = {}
    for k, kv in shared_kv_states.items():
        keys, values = kv
        valid = int(keys.shape[-2]) - rejected
        if valid <= 0 or valid >= int(keys.shape[-2]):
            next_shared_kv[k] = (
                (keys, values)
                if valid >= int(keys.shape[-2])
                else (keys[..., :1, :], values[..., :1, :])
            )
        else:
            next_shared_kv[k] = (keys[..., :valid, :], values[..., :valid, :])
    return next_shared_kv


def slice_sliding_shared_kv(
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


def mtp_shared_kv_from_prompt_cache(
    lm: nn.Module, prompt_cache: list[Any]
) -> dict[str, Any]:
    layers = getattr(getattr(lm, "model", None), "layers", [])
    if len(prompt_cache) != len(layers):
        return {}
    shared_kv_states: dict[str, Any] = {}
    for layer, layer_cache in zip(layers, prompt_cache):
        if layer_cache is None or not hasattr(layer_cache, "state"):
            continue
        state = layer_cache.state
        if state is None or len(state) < 2:
            continue
        keys, values = state[:2]
        if keys is None or values is None:
            continue
        if (
            type(layer_cache).__name__ == "RotatingKVCache"
            and hasattr(layer_cache, "_temporal_order")
        ):
            keys = layer_cache._temporal_order(keys)
            values = layer_cache._temporal_order(values)
        shared_kv_states[layer.layer_type] = (keys, values)
    return shared_kv_states


def mtp_cache_offset(prompt_cache: Sequence[Any]) -> Any:
    entries = tuple(iter_leaf_caches(prompt_cache))
    for cache_entry in entries:
        offset = getattr(cache_entry, "offset", None)
        if offset is not None:
            return offset
    for cache_entry in entries:
        idx = getattr(cache_entry, "_idx", None)
        if idx is not None:
            return idx
    return 0


def mtp_cache_positions(
    prompt_cache: Sequence[Any], batch_size: int
) -> tuple[int, list[int]]:
    offset = mtp_cache_offset(prompt_cache)
    if isinstance(offset, mx.array):
        return int(offset.max().item()), [int(x) for x in offset.tolist()]
    max_offset = int(offset)
    return max_offset, [max_offset] * batch_size


def mtp_draft_position(kv_valid_len: Any) -> Any:
    if isinstance(kv_valid_len, int):
        return max(kv_valid_len - 1, 0)
    if isinstance(kv_valid_len, mx.array):
        return mx.maximum(kv_valid_len.astype(mx.int32) - 1, 0)
    return mx.maximum(mx.array(kv_valid_len, dtype=mx.int32) - 1, 0)


def _sampler_supports_positioned_target(sampler: Any) -> bool:
    return callable(getattr(sampler, "sample_target", None))


def mtp_draft_kwargs(
    draft_model: Any,
    greedy_sampling: bool,
    sampler: Optional[Any] = None,
) -> dict[str, bool]:
    greedy_draft = greedy_sampling or _sampler_supports_positioned_target(sampler)
    if greedy_draft and getattr(draft_model, "supports_greedy_draft_argmax", False):
        return {"greedy": True}
    return {}


def mtp_draft_hidden(lm: Any, hidden: mx.array) -> mx.array:
    prepare = getattr(lm, "speculative_draft_hidden", None)
    return prepare(hidden) if callable(prepare) else hidden


def mtp_logits_from_hidden(lm: Any, hidden: mx.array) -> mx.array:
    project = getattr(lm, "speculative_logits_from_hidden", None)
    if project is None:
        project = getattr(lm, "logits_from_hidden", None)
    if project is not None:
        return project(hidden)
    head = getattr(lm, "lm_head", None)
    if head is None:
        head = lm.model.embed_tokens.as_linear
        return head(hidden)
    return target_verify_linear(head, hidden)


def dflash_block_total(
    draft_model: Any, draft_block_size: Optional[int]
) -> int:
    if draft_block_size is not None:
        return int(draft_block_size)
    configured = int(draft_model.config.block_size)
    runtime = getattr(draft_model.config, "runtime_block_size", None)
    if runtime is None:
        runtime = getattr(draft_model, "default_runtime_block_size", None)
        return configured if runtime is None else max(1, int(runtime))
    return min(configured, max(1, int(runtime)))


def effective_mtp_block_size(
    requested_block_total: int,
    configured_block_total: int,
    accept_lens: Sequence[int],
    remaining_budget: int,
) -> int:
    block_total = min(requested_block_total, remaining_budget)
    configured_block_total = min(configured_block_total, block_total)
    if block_total <= configured_block_total or configured_block_total <= 1:
        return block_total
    if len(accept_lens) < 8:
        return configured_block_total
    recent = accept_lens[-32:]
    configured_draft_count = configured_block_total - 1
    hits = sum(1 for accepted in recent if accepted >= configured_draft_count)
    if (hits / len(recent)) < 0.65:
        return configured_block_total
    return block_total


def mtp_next_block_size(
    draft_model: Any,
    requested_block_total: int,
    configured_block_total: int,
    remaining_budget: int,
) -> int:
    if getattr(draft_model, "prefer_requested_block_size", False):
        return min(requested_block_total, remaining_budget)
    return effective_mtp_block_size(
        requested_block_total,
        configured_block_total,
        getattr(draft_model, "accept_lens", ()),
        remaining_budget,
    )


def speculative_prefill_kwargs(draft_kind: str, drafter: Any) -> dict[str, Any]:
    if draft_kind == "mtp":
        return {"return_hidden": True, "return_shared_kv": True}
    if draft_kind == "dflash":
        return {"capture_layer_ids": list(drafter.config.target_layer_ids)}
    if draft_kind == "eagle3":
        layer_ids = getattr(getattr(drafter, "config", None), "target_layer_ids", None)
        if layer_ids is not None:
            return {"capture_layer_ids": list(layer_ids)}
        raise ValueError("eagle3 drafter missing target_layer_ids")
    raise ValueError(
        f"Unknown draft_kind {draft_kind!r}. Supported: ['dflash', 'eagle3', 'mtp']"
    )


def speculative_hidden_state(draft_kind: str, outputs: Any) -> Optional[mx.array]:
    hidden = getattr(outputs, "hidden_states", None)
    if not hidden:
        return None
    if draft_kind == "mtp":
        return hidden[-1]
    if draft_kind in ("dflash", "eagle3"):
        return mx.concatenate(hidden, axis=-1)
    raise ValueError(
        f"Unknown draft_kind {draft_kind!r}. Supported: ['dflash', 'eagle3', 'mtp']"
    )


def verify_forward(
    model: Any, inputs: mx.array, cache: list[Any], **kwargs: Any
) -> tuple[Any, Any]:
    """Run ordinary short-block forwards inside one cache transaction."""
    transaction = start_speculative_cache(cache, int(inputs.shape[1]))
    try:
        outputs = [
            model(inputs[:, start : start + DECODE_BLOCK_SIZE], cache=cache, **kwargs)
            for start in range(0, int(inputs.shape[1]), DECODE_BLOCK_SIZE)
        ]
        if len(outputs) == 1:
            return outputs[0], transaction
        return (
            LanguageModelOutput(
                logits=(
                    None
                    if outputs[0].logits is None
                    else mx.concatenate([out.logits for out in outputs], axis=1)
                ),
                hidden_states=(
                    None
                    if outputs[0].hidden_states is None
                    else [
                        mx.concatenate(parts, axis=1)
                        for parts in zip(*(out.hidden_states for out in outputs))
                    ]
                ),
                shared_kv_states=outputs[-1].shared_kv_states,
            ),
            transaction,
        )
    except BaseException:
        transaction.abort()
        raise


def _mtp_verify_without_logits(
    lm: nn.Module, verify_input: mx.array, prompt_cache: list[Any]
) -> Optional[MTPVerifyResult]:
    verify_hidden = getattr(lm, "speculative_verify_hidden", None)
    if callable(verify_hidden):
        result = verify_hidden(verify_input, prompt_cache)
        if isinstance(result, tuple):
            if len(result) == 3:
                hidden, shared_kv_states, gdn_states = result
            elif len(result) == 2:
                hidden, shared_kv_states = result
                gdn_states = None
            else:
                raise ValueError(
                    "speculative_verify_hidden() must return "
                    "(hidden, shared_kv_states) or "
                    "(hidden, shared_kv_states, gdn_states)."
                )
        else:
            hidden = result
            shared_kv_states = {}
            gdn_states = None
        return MTPVerifyResult(
            hidden=hidden,
            shared_kv_states=shared_kv_states or {},
            rollback_state=gdn_states,
        )

    layers = getattr(getattr(lm, "model", None), "layers", [])
    if len(prompt_cache) == len(layers):
        hidden = lm.model(verify_input, cache=prompt_cache, skip_final_norm=True)
        shared_kv_states = mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
        if shared_kv_states:
            return MTPVerifyResult(hidden=hidden, shared_kv_states=shared_kv_states)

    shared_kv_sink: dict[str, Any] = {}
    hidden = lm.model(
        verify_input,
        cache=prompt_cache,
        shared_kv_sink=shared_kv_sink,
        skip_final_norm=True,
    )
    if not shared_kv_sink:
        return None
    return MTPVerifyResult(hidden=hidden, shared_kv_states=shared_kv_sink)


def _mtp_verify_with_model_method(
    lm: nn.Module,
    verify_input: mx.array,
    prompt_cache: list[Any],
    sampler: Callable[[mx.array], mx.array],
) -> Optional[MTPVerifyResult]:
    verify_logits = getattr(lm, "speculative_verify_logits", None)
    if not callable(verify_logits):
        return None
    result = verify_logits(verify_input, prompt_cache, sampler)
    if not isinstance(result, tuple) or len(result) != 4:
        raise ValueError(
            "speculative_verify_logits() must return "
            "(hidden, shared_kv_states, gdn_states, target_tokens)."
        )
    hidden, shared_kv_states, gdn_states, target_tokens = result
    return MTPVerifyResult(
        hidden=hidden,
        shared_kv_states=shared_kv_states or {},
        target_tokens=target_tokens,
        rollback_state=gdn_states,
    )


def mtp_verify_target(
    lm: nn.Module,
    verify_input: mx.array,
    prompt_cache: list[Any],
    sampler: Callable[[mx.array], mx.array],
    *,
    sample_target_tokens: bool = True,
) -> MTPVerifyResult:
    result: Optional[MTPVerifyResult] = None
    try:
        if sample_target_tokens:
            argmax_from_hidden = getattr(lm, "speculative_argmax_from_hidden", None)
            if callable(argmax_from_hidden):
                result = _mtp_verify_without_logits(lm, verify_input, prompt_cache)
                if result is not None:
                    target_tokens = argmax_from_hidden(result.hidden)
                    if target_tokens is None:
                        project = getattr(lm, "speculative_logits_from_hidden", None)
                        if not callable(project):
                            raise RuntimeError(
                                "Target argmax fallback requires hidden-to-logits projection."
                            )
                        target_tokens = sampler(project(result.hidden))
                    result.target_tokens = target_tokens
                    return result

            result = _mtp_verify_with_model_method(
                lm, verify_input, prompt_cache, sampler
            )
            if result is not None:
                return result

        if hasattr(lm, "speculative_logits_from_hidden"):
            result = _mtp_verify_without_logits(lm, verify_input, prompt_cache)
            if result is not None:
                return result

        legacy = callable(getattr(lm, "rollback_speculative_cache", None))
        forward_kwargs = dict(return_hidden=True, return_shared_kv=True)
        if legacy:
            verify_out = lm(verify_input, cache=prompt_cache, **forward_kwargs)
            transaction = verify_out.gdn_states
        else:
            verify_out, transaction = verify_forward(
                lm, verify_input, prompt_cache, skip_logits=True, **forward_kwargs
            )
        result = MTPVerifyResult(
            hidden=None, shared_kv_states={}, rollback_state=transaction
        )
        result.hidden = verify_out.hidden_states[-1]
        result.shared_kv_states = verify_out.shared_kv_states or {}
        if verify_out.logits is not None:
            result.target_tokens = sampler(verify_out.logits)
        elif sample_target_tokens:
            head = getattr(lm, "lm_head", None)
            if (
                head is not None
                and not hasattr(lm, "logits_from_hidden")
                and supports_quantization(head)
            ):
                result.target_tokens = mx.argmax(
                    quantized_head_logits(head, result.hidden), axis=-1
                ).astype(mx.int32)
            else:
                result.target_tokens = sampler(
                    mtp_logits_from_hidden(lm, result.hidden)
                )
        return result
    except BaseException:
        if result is not None:
            result.abort()
        raise


def dflash_verify(
    lm: Any,
    inputs: mx.array,
    cache: list[Any],
    capture_layer_ids: Sequence[int],
) -> tuple[Any, Any]:
    if callable(getattr(lm, "rollback_speculative_cache", None)):
        output = lm(
            inputs,
            cache=cache,
            capture_layer_ids=capture_layer_ids,
            speculative_verify=True,
        )
        return output, output.gdn_states
    return verify_forward(lm, inputs, cache, capture_layer_ids=capture_layer_ids)


__all__ = [
    "DECODE_BLOCK_SIZE",
    "MTPVerifyResult",
    "dflash_block_total",
    "dflash_verify",
    "effective_mtp_block_size",
    "mtp_cache_offset",
    "mtp_cache_positions",
    "mtp_draft_hidden",
    "mtp_draft_kwargs",
    "mtp_draft_position",
    "mtp_logits_from_hidden",
    "mtp_next_block_size",
    "mtp_shared_kv_from_prompt_cache",
    "mtp_verify_target",
    "release_shared_kv",
    "slice_shared_kv_after_reject",
    "slice_sliding_shared_kv",
    "speculative_hidden_state",
    "speculative_prefill_kwargs",
    "verify_forward",
]
