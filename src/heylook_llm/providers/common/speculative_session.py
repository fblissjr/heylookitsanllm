"""Owned single-row (B=1) speculative decoding session and stateful drafter prefiller.

Replaces ``mlx_vlm.speculative.mtp.MTPBatch`` inside ``b1_runner`` with a
direct single-row round driver that:
- clamps acceptance at ``stop_tokens`` BEFORE committing target/drafter caches
  (preventing post-EOS pollution of ``ArraysCache`` and ``KVCache``),
- keeps sampler state (pending draft distributions, penalty history) session-local
  instead of mutating attributes on the caller's ``sampler``,
- skips ``logsumexp`` reductions on greedy target verification when the target
  did not pre-sample ``target_tokens``, and
- feeds stateful MTP drafters (such as Qwen 3.8's ``Qwen3_5MTPDraftModel``)
  across chunked prefills, ``N-1``+``1`` recurrent splits, and warm cache hits.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import os
import time
from typing import Any, Optional

import mlx.core as mx

from .mlx_vlm_patches import _apply_mtp_penalties
from .samplers import (
    SparseDraftProbs,
    block_verify_dense,
    block_verify_sparse,
    leviathan_verify_sparse,
)


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


class MTPBlockSizer:
    """Adaptive per-round MTP verification block sizer (port of mlx-swift-lm #899).

    Estimates draft acceptance ``a`` over ~64 emitted tokens, prices each draft
    count by the lower median of its last 3 round durations (requiring at least
    2 samples so cold Metal JIT rounds cannot poison pricing), and picks the
    block size minimizing expected wall time per emitted token ``cost[d] / (1 + a + ... + a^d)``.
    Block size 1 is a plain target decode step with 0 drafts.
    """

    _MEMORY = 1.0 / 64.0
    _TIMED_ROUNDS = 3
    _MIN_TIMED_ROUNDS = 2

    def __init__(self, maximum_block_size: int) -> None:
        if maximum_block_size < 2:
            raise ValueError("MTPBlockSizer requires maximum_block_size >= 2")
        self.maximum_block_size = int(maximum_block_size)
        # Start drafting immediately at the configured ceiling so short replies
        # do not spend their first two rounds un-drafted; once the ceiling has
        # two timed rounds, unmeasured smaller sizes cost 0 and get probed.
        self.block_size = self.maximum_block_size
        self._kept = 0.0
        self._rejected = 0.0
        self._round_times: list[list[float]] = [[] for _ in range(self.maximum_block_size)]

    @property
    def acceptance(self) -> float:
        return (self._kept + 1.0) / (self._kept + self._rejected + 1.0)

    def record(self, *, drafted: int, accepted: int, duration: float) -> None:
        if drafted < 0 or drafted >= self.maximum_block_size:
            return
        fade = (1.0 - self._MEMORY) ** (accepted + 1)
        self._kept = self._kept * fade + float(accepted)
        self._rejected = self._rejected * fade + (1.0 if accepted < drafted else 0.0)
        times = self._round_times[drafted]
        times.append(max(0.0, float(duration)))
        if len(times) > self._TIMED_ROUNDS:
            del times[: len(times) - self._TIMED_ROUNDS]
        self.block_size = self._fastest_block_size()

    @classmethod
    def _lower_median(cls, durations: list[float]) -> Optional[float]:
        if len(durations) < cls._MIN_TIMED_ROUNDS:
            return None
        ordered = sorted(durations)
        return ordered[(len(ordered) - 1) // 2]

    def _round_costs(self) -> list[float]:
        timed: list[tuple[int, float]] = []
        for drafts, samples in enumerate(self._round_times):
            med = self._lower_median(samples)
            if med is not None:
                timed.append((drafts, med))

        costs: list[float] = []
        for drafts in range(self.maximum_block_size):
            lower = None
            upper = None
            for t_drafts, t_cost in timed:
                if t_drafts <= drafts:
                    lower = (t_drafts, t_cost)
                if t_drafts >= drafts and upper is None:
                    upper = (t_drafts, t_cost)
            if lower is not None and upper is not None and lower[0] < upper[0]:
                share = (drafts - lower[0]) / (upper[0] - lower[0])
                costs.append(lower[1] + (upper[1] - lower[1]) * share)
            elif lower is not None:
                costs.append(lower[1])
            else:
                costs.append(0.0)
        return costs

    def _fastest_block_size(self) -> int:
        costs = self._round_costs()
        if all(c == 0.0 for c in costs):
            return self.maximum_block_size
        acc = self.acceptance
        expected_tokens = 1.0
        reach = 1.0
        best_block = 1
        best_tpt = costs[0]
        for drafts in range(1, len(costs)):
            reach *= acc
            expected_tokens += reach
            tpt = costs[drafts] / expected_tokens
            if tpt < best_tpt:
                best_block = drafts + 1
                best_tpt = tpt
        return best_block


class _SessionSamplerProxy:
    """Session-local callable wrapper insulating the request sampler."""

    def __init__(self, sampler: Any, *, greedy: bool) -> None:
        self._base_sampler = sampler
        self._heylook_greedy = bool(greedy)
        self._heylook_spec_probs = (
            None if greedy else getattr(sampler, "_heylook_spec_probs", None)
        )
        self._heylook_sparse_spec_probs = (
            None if greedy else getattr(sampler, "_heylook_sparse_spec_probs", None)
        )
        self._heylook_sparse_spec_probs_checked = (
            None
            if greedy
            else getattr(sampler, "_heylook_sparse_spec_probs_checked", None)
        )
        self._heylook_rng = None if greedy else getattr(sampler, "_heylook_rng", None)
        self._heylook_pending_draft: Any = None
        self._heylook_captured_q: Optional[list[Any]] = None
        sample_target = getattr(sampler, "sample_target", None)
        if callable(sample_target):
            self.sample_target = sample_target

    def __call__(self, x: mx.array) -> mx.array:
        captured = self._heylook_captured_q
        if isinstance(captured, list) and callable(self._heylook_spec_probs):
            is_col3 = getattr(x, "ndim", 0) == 3 and x.shape[1] == 1
            flat = x[:, 0, :] if is_col3 else x
            rng = self._heylook_rng
            sparse_checked = self._heylook_sparse_spec_probs_checked
            if callable(sparse_checked):
                sparse = sparse_checked(flat, already_logprobs=False)
                if sparse is not None:
                    q_idx, q_p, q_scaled, _ = sparse
                    local = (
                        mx.random.categorical(q_scaled, key=rng.next_key())
                        if rng is not None
                        else mx.random.categorical(q_scaled)
                    )
                    tok = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
                    captured.append(SparseDraftProbs(q_idx, q_p, int(flat.shape[-1])))
                    return tok[:, None] if is_col3 else tok
            sparse_fn = self._heylook_sparse_spec_probs
            if callable(sparse_fn):
                sparse = sparse_fn(flat, already_logprobs=False)
                if sparse is not None:
                    q_idx, q_p, q_scaled = sparse
                    local = (
                        mx.random.categorical(q_scaled, key=rng.next_key())
                        if rng is not None
                        else mx.random.categorical(q_scaled)
                    )
                    tok = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
                    captured.append(SparseDraftProbs(q_idx, q_p, int(flat.shape[-1])))
                    return tok[:, None] if is_col3 else tok
            q_p, q_scaled = self._heylook_spec_probs(flat, already_logprobs=False)
            tok = (
                mx.random.categorical(q_scaled, key=rng.next_key())
                if rng is not None
                else mx.random.categorical(q_scaled)
            )
            captured.append(q_p)
            return tok[:, None] if is_col3 else tok
        if self._base_sampler is None:
            return mx.argmax(x, axis=-1)
        return self._base_sampler(x)

    def pop_pending_draft(self, draft_tokens: mx.array) -> Optional[Any]:
        pending = self._heylook_pending_draft
        self._heylook_pending_draft = None
        if (
            isinstance(pending, tuple)
            and len(pending) == 2
            and getattr(pending[0], "shape", None) == getattr(draft_tokens, "shape", None)
        ):
            q_obj = pending[1]
            if isinstance(q_obj, SparseDraftProbs):
                if int(q_obj.indices.shape[0]) == int(draft_tokens.shape[1]):
                    return q_obj
            elif (
                getattr(q_obj, "ndim", 0) == 2
                and int(q_obj.shape[0]) == int(draft_tokens.shape[1])
            ):
                return q_obj
        return None


def is_stateful_drafter(draft: Any) -> bool:
    """True when ``draft`` maintains an autoregressive KV cache (e.g. Qwen 3.8 MTP)."""
    return bool(
        draft is not None
        and callable(getattr(draft, "prefill_from_target_hidden", None))
        and callable(getattr(draft, "_forward_tokens", None))
        and callable(getattr(draft, "_set_seed_from_hidden", None))
        and hasattr(draft, "_cache")
    )


def _apply_thinking_budget_single(
    accepted: int,
    round_tokens: list[int],
    criteria: Any,
) -> tuple[int, list[int]]:
    if criteria is None or not round_tokens:
        return accepted, round_tokens
    constrained: list[int] = []
    for index, token in enumerate(round_tokens):
        forced = criteria.pop_forced_token_id()
        chosen = int(token) if forced is None else int(forced)
        criteria(chosen)
        constrained.append(chosen)
        if chosen != int(token):
            accepted = min(accepted, index)
            break
    return accepted, constrained


class StatefulDrafterPrefiller:
    """Feeds hidden states from prefill chunks or warm restores into stateful drafters."""

    def __init__(
        self,
        model: Any,
        draft: Any,
        *,
        token_dtype: mx.Dtype,
        greedy: bool,
        proxy_sampler: _SessionSamplerProxy,
        cached_len: int,
        restored_drafter_layers: Optional[list[Any]] = None,
        restored_last_hidden: Optional[mx.array] = None,
    ) -> None:
        self.token_dtype = token_dtype
        self.greedy = bool(greedy)
        self.proxy_sampler = proxy_sampler
        self.draft = copy(draft)
        self.draft.reset(model)
        self.pending_prev_hidden: Optional[mx.array] = None
        self.enabled = False

        if cached_len <= 0:
            self.draft._next_position = 0
            self.enabled = True
        elif (
            restored_drafter_layers is not None
            and restored_last_hidden is not None
            and len(restored_drafter_layers) == len(self.draft._cache)
            and len(restored_drafter_layers) > 0
            and int(getattr(restored_drafter_layers[0], "offset", -1)) == cached_len - 1
        ):
            self.draft._cache = restored_drafter_layers
            self.draft._next_position = cached_len - 1
            self.pending_prev_hidden = restored_last_hidden
            self.enabled = True

    def feed_chunk(self, chunk_ids: mx.array, chunk_hidden: Optional[mx.array]) -> None:
        if not self.enabled or chunk_hidden is None:
            return
        length = int(chunk_ids.shape[1])
        if length <= 0:
            return
        if self.pending_prev_hidden is None:
            if length > 1:
                self.draft._forward_tokens(
                    chunk_ids[:, 1:],
                    chunk_hidden[:, : length - 1, :],
                    self.token_dtype,
                )
            self.pending_prev_hidden = chunk_hidden[:, -1:, :]
        else:
            paired_h = (
                self.pending_prev_hidden
                if length == 1
                else mx.concatenate(
                    [self.pending_prev_hidden, chunk_hidden[:, : length - 1, :]],
                    axis=1,
                )
            )
            self.draft._forward_tokens(chunk_ids, paired_h, self.token_dtype)
            self.pending_prev_hidden = chunk_hidden[:, -1:, :]

    def cache_snapshot_args(self) -> dict[str, Any]:
        """Return kwargs for ``PrefixCacheStore.store`` capturing pre-bonus drafter state."""
        if (
            not self.enabled
            or self.pending_prev_hidden is None
            or not getattr(self.draft, "_cache", None)
        ):
            return {}
        offsets = [getattr(c, "offset", None) for c in self.draft._cache]
        if any(not isinstance(o, int) or o <= 0 for o in offsets) or len(set(offsets)) != 1:
            return {}
        return {
            "drafter_cache": self.draft._cache,
            "drafter_target_len": int(offsets[0]),
            "drafter_last_hidden": self.pending_prev_hidden,
        }

    def finish_with_first_token(self, first_tok: int, rng: Any) -> None:
        if not self.enabled or self.pending_prev_hidden is None:
            return
        first_arr = mx.array([[int(first_tok)]], dtype=self.token_dtype)

        def _advance_and_seed() -> None:
            out = self.draft._forward_tokens(
                first_arr, self.pending_prev_hidden, self.token_dtype
            )
            if isinstance(out, tuple):
                logits_hidden, pre_hc_hidden = out[0], out[1]
            else:
                logits_hidden = pre_hc_hidden = out
            capture_q = not self.greedy and callable(
                self.proxy_sampler._heylook_spec_probs
            )
            if capture_q:
                buf: list[mx.array] = []
                self.proxy_sampler._heylook_captured_q = buf
                try:
                    self.draft._set_seed_from_hidden(
                        logits_hidden[:, -1:, :], self.proxy_sampler, self.greedy
                    )
                finally:
                    self.proxy_sampler._heylook_captured_q = None
                self.draft._heylook_seed_q = buf[-1] if len(buf) == 1 else None
            else:
                if hasattr(self.draft, "_heylook_seed_q"):
                    self.draft._heylook_seed_q = None
                self.draft._set_seed_from_hidden(
                    logits_hidden[:, -1:, :], self.proxy_sampler, self.greedy
                )
            if isinstance(out, tuple):
                self.draft._seed_hidden = pre_hc_hidden[:, -1:, ...]

        rng.draft_call(_advance_and_seed)


@dataclass
class SpeculativeStepResult:
    """Committed outcome of a single B=1 speculative verification round."""

    emitted_tokens: list[int]
    committed_tokens: list[int]
    finish_reason: Optional[str]
    accepted_count: int
    stopped_on_eos: bool = False
    drafted_count: int = 0


class SpeculativeSession:
    """Owned single-row speculative decoder for B=1 generation."""

    def __init__(
        self,
        model: Any,
        draft: Any,
        prompt_cache: list[Any],
        hidden: Optional[mx.array],
        first_token: int,
        block_size: int,
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
        *,
        shared_kv_states: Optional[dict] = None,
        prompt_tokens: Optional[mx.array] = None,
        rope_deltas: Optional[mx.array] = None,
        penalty_processors: Optional[list[Any]] = None,
        gen_history: Optional[list[int]] = None,
        prefiller: Optional[StatefulDrafterPrefiller] = None,
    ) -> None:
        from mlx_vlm.speculative.common import (
            _SpeculativeSamplerRNG,
            _dflash_block_total,
        )
        from mlx_vlm.speculative.mtp import (
            _mtp_cache_positions,
            _mtp_draft_hidden,
            _mtp_draft_kwargs,
        )

        self.model = getattr(model, "language_model", model)
        self.base_draft = draft
        self.cache = prompt_cache
        self.sampler = sampler
        self.dtype = token_dtype
        self.greedy = bool(greedy)
        self.penalty_processors = list(penalty_processors or [])
        self.gen_history = gen_history
        self.proxy_sampler = (
            prefiller.proxy_sampler
            if prefiller is not None
            else _SessionSamplerProxy(sampler, greedy=self.greedy)
        )
        self.positioned = callable(getattr(sampler, "sample_target", None))
        self.block_size = _dflash_block_total(draft, block_size)
        self.configured_block_size = int(
            getattr(getattr(draft, "config", None), "block_size", self.block_size)
            or self.block_size
        )
        self._use_block_verify = _env_enabled("HEYLOOK_BLOCK_VERIFY", default=True)
        seeded = bool(getattr(sampler, "_heylook_seeded", False))
        adaptive_ok = (
            _env_enabled("HEYLOOK_MTP_ADAPTIVE_BLOCK", default=False)
            and self.block_size >= 2
            and not self.positioned
            and not seeded
            and not bool(getattr(draft, "prefer_requested_block_size", False))
        )
        self._block_sizer: Optional[MTPBlockSizer] = (
            MTPBlockSizer(self.block_size) if adaptive_ok else None
        )
        self.rope_deltas = rope_deltas
        _, positions = _mtp_cache_positions(prompt_cache, 1)
        self.position = int(positions[0])
        self.bonus = int(first_token)

        if prefiller is not None:
            self.draft = prefiller.draft
            self.rng = _SpeculativeSamplerRNG(
                self.draft, enabled=not self.greedy and not self.positioned
            )
            if prefiller.enabled:
                prefiller.finish_with_first_token(self.bonus, self.rng)
            self.last_committed_hidden = prefiller.pending_prev_hidden
        else:
            self.draft = copy(draft)
            self.draft.reset(model)
            self.rng = _SpeculativeSamplerRNG(
                self.draft, enabled=not self.greedy and not self.positioned
            )
            prefill = getattr(self.draft, "prefill_from_target_hidden", None)
            if (
                callable(prefill)
                and hidden is not None
                and prompt_tokens is not None
                and int(hidden.shape[1]) >= self.position
                and int(prompt_tokens.shape[1]) >= self.position
            ):
                self.rng.draft_call(
                    prefill,
                    prompt_tokens[:, -self.position :],
                    hidden[:, -self.position :],
                    self.bonus,
                    self.proxy_sampler,
                    self.dtype,
                    **_mtp_draft_kwargs(self.draft, self.greedy, self.proxy_sampler),
                )
            self.last_committed_hidden = (
                hidden[:, -1:] if hidden is not None else None
            )

        self.hidden = (
            _mtp_draft_hidden(self.model, hidden[:, -1:])
            if hidden is not None
            else None
        )
        shared_kv_fn = getattr(self.model, "shared_kv_from_cache", None)
        init_shared = (
            shared_kv_fn(prompt_cache)
            if callable(shared_kv_fn)
            else (shared_kv_states or {})
        )
        self._bind_shared(init_shared or {})

    def _bind_shared(self, shared: dict, *, rejected: int = 0) -> None:
        from mlx_vlm.speculative.mtp import (
            _mtp_draft_position,
            _slice_shared_kv_after_reject,
        )
        from .gemma4_runtime import slice_gemma4_maskless_swa

        sliced = _slice_shared_kv_after_reject(shared, rejected) if shared else {}
        if sliced and "sliding_attention" in sliced:
            text_cfg = getattr(getattr(self.draft, "config", None), "text_config", None)
            window = getattr(text_cfg, "sliding_window", None)
            if window:
                sliced = slice_gemma4_maskless_swa(
                    sliced, position=self.position, window=int(window)
                )
        self.draft.set_shared_kv(
            sliced,
            kv_offset=self.position,
            position=_mtp_draft_position(self.position),
            kv_valid_len=self.position,
            left_padding=None,
        )

    def _apply_penalties(self, logits_2d: mx.array, draft_list: list[int]) -> mx.array:
        if not self.penalty_processors or self.gen_history is None:
            return logits_2d
        return _apply_mtp_penalties(
            mx, logits_2d, draft_list, (self.penalty_processors, self.gen_history)
        )

    def _walk(
        self,
        verify: Any,
        proposals: mx.array,
        q_probs: Optional[mx.array],
        budget: int,
        base_position: int,
    ) -> tuple[int, list[int]]:
        from mlx_vlm.generate.common import generation_stream
        from mlx_vlm.speculative.common import _speculative_walk
        from mlx_vlm.speculative.mtp import _mtp_logits_from_hidden

        n_draft = int(proposals.shape[1])
        total_t = n_draft + 1

        if verify.target_tokens is not None:
            if n_draft == 0:
                mx.eval(verify.target_tokens)
                tok = int(verify.target_tokens.reshape(-1)[0].item())
                return 0, [tok][:budget]
            mx.async_eval(verify.target_tokens, verify.hidden)
            return _speculative_walk(proposals, verify.target_tokens, budget)

        draft_list = [int(tok) for tok in proposals[0].tolist()] if n_draft > 0 else []

        if self.greedy and not self.penalty_processors and not self.positioned:
            with mx.stream(generation_stream):
                logits = _mtp_logits_from_hidden(
                    self.model, verify.hidden[:, :total_t, :]
                )
                if logits.ndim == 3 and logits.shape[0] == 1:
                    logits = logits[0]
                target_tokens = mx.argmax(logits, axis=-1)
            mx.eval(target_tokens)
            if n_draft == 0:
                tok = int(target_tokens.reshape(-1)[0].item())
                return 0, [tok][:budget]
            return _speculative_walk(proposals, target_tokens[None, :], budget)

        spec_probs = self.proxy_sampler._heylook_spec_probs
        sparse_spec_probs = self.proxy_sampler._heylook_sparse_spec_probs
        sparse_checked = self.proxy_sampler._heylook_sparse_spec_probs_checked
        rng = self.proxy_sampler._heylook_rng
        if (
            n_draft > 0
            and not self.positioned
            and callable(spec_probs)
            and q_probs is not None
        ):
            def _run_dense_verify(penalized_logits: mx.array):
                q_dense = (
                    mx.put_along_axis(
                        mx.zeros(
                            (int(q_probs.indices.shape[0]), q_probs.vocab_size),
                            dtype=q_probs.probs.dtype,
                        ),
                        q_probs.indices,
                        q_probs.probs,
                        axis=-1,
                    )
                    if isinstance(q_probs, SparseDraftProbs)
                    else q_probs
                )
                p_probs, _ = spec_probs(penalized_logits, already_logprobs=False)
                if int(q_dense.shape[1]) != int(p_probs.shape[1]):
                    return None
                if self._use_block_verify:
                    return block_verify_dense(proposals[0], p_probs, q_dense, rng=rng)
                draft_1d = proposals[0].astype(mx.int32)
                p_sel = mx.take_along_axis(
                    p_probs[:n_draft], draft_1d[:, None], axis=-1
                ).squeeze(-1)
                q_sel = mx.take_along_axis(
                    q_dense, draft_1d[:, None], axis=-1
                ).squeeze(-1)
                u = (
                    mx.random.uniform(shape=(n_draft,), key=rng.next_key())
                    if rng is not None
                    else mx.random.uniform(shape=(n_draft,))
                )
                rej = (u * q_sel) >= p_sel
                rej_padded = mx.concatenate([rej, mx.array([True])])
                acc_i = mx.argmax(rej_padded.astype(mx.int32))
                q_padded = mx.concatenate(
                    [
                        q_dense,
                        mx.zeros((1, p_probs.shape[1]), dtype=p_probs.dtype),
                    ],
                    axis=0,
                )
                p_row = p_probs[acc_i]
                q_row = q_padded[acc_i]
                res = mx.maximum(p_row - q_row, 0.0)
                res_sum = mx.sum(res)
                chosen = mx.where(res_sum > 1e-12, res, p_row)
                log_dist = mx.where(chosen > 0, mx.log(chosen), -mx.inf)
                b_tok = (
                    mx.random.categorical(log_dist, key=rng.next_key())
                    if rng is not None
                    else mx.random.categorical(log_dist)
                )
                return acc_i, b_tok

            with mx.stream(generation_stream):
                logits = _mtp_logits_from_hidden(
                    self.model, verify.hidden[:, :total_t, :]
                )
                if logits.ndim == 3 and logits.shape[0] == 1:
                    logits = logits[0]
                logits = self._apply_penalties(logits, draft_list)
                run_leviathan = False
                exact_flag = None
                if isinstance(q_probs, SparseDraftProbs) and q_probs.vocab_size == int(logits.shape[-1]):
                    sparse_p = (
                        sparse_checked(logits, already_logprobs=False)
                        if callable(sparse_checked)
                        else (
                            (*sp, None)
                            if (
                                callable(sparse_spec_probs)
                                and (sp := sparse_spec_probs(logits, already_logprobs=False)) is not None
                            )
                            else None
                        )
                    )
                    if sparse_p is not None:
                        p_idx, p_val, _, exact_flag = sparse_p
                        verify_fn = (
                            block_verify_sparse
                            if self._use_block_verify
                            else leviathan_verify_sparse
                        )
                        acc_idx, bonus_tok = verify_fn(
                            proposals[0], p_idx, p_val, q_probs, rng=rng
                        )
                        run_leviathan = True
                if not run_leviathan:
                    dense_res = _run_dense_verify(logits)
                    if dense_res is not None:
                        acc_idx, bonus_tok = dense_res
                        run_leviathan = True
            if run_leviathan:
                if exact_flag is not None:
                    mx.eval(acc_idx, bonus_tok, exact_flag)
                    if not bool(exact_flag.item()):
                        with mx.stream(generation_stream):
                            dense_res = _run_dense_verify(logits)
                        if dense_res is not None:
                            acc_idx, bonus_tok = dense_res
                            mx.eval(acc_idx, bonus_tok)
                else:
                    mx.eval(acc_idx, bonus_tok)
                accepted = int(acc_idx.item())
                bonus = int(bonus_tok.item())
                new_tokens = draft_list[:accepted]
                if len(new_tokens) < budget:
                    new_tokens.append(bonus)
                return accepted, new_tokens[:budget]

            # Vocab width mismatch fallback computes logprobs only when needed.
            with mx.stream(generation_stream):
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            mx.eval(logprobs)
            accepted = 0
            new_tokens = []
            for pos in range(total_t):
                with mx.stream(generation_stream):
                    target_tok = self.sampler(logprobs[pos : pos + 1])
                mx.eval(target_tok)
                token = int(target_tok.reshape(-1).item())
                if pos < n_draft and token == draft_list[pos]:
                    accepted += 1
                    if len(new_tokens) < budget:
                        new_tokens.append(token)
                    continue
                if len(new_tokens) < budget:
                    new_tokens.append(token)
                break
            return accepted, new_tokens

        with mx.stream(generation_stream):
            logits = _mtp_logits_from_hidden(
                self.model, verify.hidden[:, :total_t, :]
            )
            if logits.ndim == 3 and logits.shape[0] == 1:
                logits = logits[0]
            logits = self._apply_penalties(logits, draft_list)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if self.positioned:
                positions = [int(base_position) + pos for pos in range(total_t)]
                target_tokens = self.sampler.sample_target(
                    logprobs,
                    row_ids=[0] * total_t,
                    positions=positions,
                )
            elif self.greedy:
                target_tokens = mx.argmax(logprobs, axis=-1)
            else:
                target_tokens = None

        if target_tokens is not None:
            mx.eval(target_tokens)
            if n_draft == 0:
                tok = int(target_tokens.reshape(-1)[0].item())
                return 0, [tok][:budget]
            return _speculative_walk(proposals, target_tokens[None, :], budget)

        mx.eval(logprobs)
        accepted = 0
        new_tokens: list[int] = []
        for pos in range(total_t):
            with mx.stream(generation_stream):
                target_tok = self.sampler(logprobs[pos : pos + 1])
            mx.eval(target_tok)
            token = int(target_tok.reshape(-1).item())
            if pos < n_draft and token == draft_list[pos]:
                accepted += 1
                if len(new_tokens) < budget:
                    new_tokens.append(token)
                continue
            if len(new_tokens) < budget:
                new_tokens.append(token)
            break
        return accepted, new_tokens

    def step(
        self,
        budget: int,
        position: int,
        *,
        stop_tokens: set[int],
        thinking_budget_criteria: Any = None,
    ) -> SpeculativeStepResult:
        from mlx_vlm.speculative.common import _record_speculative_round
        from mlx_vlm.speculative.mtp import (
            _mtp_draft_hidden,
            _mtp_draft_kwargs,
            _mtp_next_block_size,
            _mtp_verify_target,
            _release_shared_kv,
        )

        if budget <= 0:
            raise ValueError("SpeculativeSession.step requires positive token budget")

        round_start = time.perf_counter()
        if self._block_sizer is not None:
            chosen_block = self._block_sizer.block_size
            block_size = min(chosen_block, budget)
        else:
            chosen_block = _mtp_next_block_size(
                self.draft, self.block_size, self.configured_block_size, budget + 1
            )
            block_size = chosen_block
        if self.rope_deltas is not None:
            self.model._rope_deltas = self.rope_deltas
            self.model._position_ids = None

        verify = None
        draft_kw = _mtp_draft_kwargs(self.draft, self.greedy, self.proxy_sampler)
        budget_forced = False
        try:
            prev_bonus = int(self.bonus)
            if block_size <= 1:
                proposals = mx.zeros((1, 0), dtype=self.dtype)
                q_probs = None
                if hasattr(self.draft, "_round_appended"):
                    self.draft._round_appended = 0
                if hasattr(self.draft, "_heylook_seed_q"):
                    self.draft._heylook_seed_q = None
                if hasattr(self.draft, "_seed_token"):
                    self.draft._seed_token = None
                if hasattr(self.draft, "_seed_hidden"):
                    self.draft._seed_hidden = None
                _release_shared_kv(self.draft)
                verify_input = mx.array([[prev_bonus]], dtype=self.dtype)
            else:
                proposals = self.rng.draft_tokens(
                    self.draft.draft_block,
                    self.bonus,
                    self.hidden,
                    None,
                    block_size,
                    self.proxy_sampler,
                    self.dtype,
                    **draft_kw,
                )
                q_probs = self.proxy_sampler.pop_pending_draft(proposals)
                _release_shared_kv(self.draft)
                verify_input = mx.concatenate(
                    [mx.array([[prev_bonus]], dtype=self.dtype), proposals], axis=1
                )
            verify = _mtp_verify_target(
                self.model,
                verify_input,
                self.cache,
                self.sampler,
                sample_target_tokens=self.greedy and not self.penalty_processors,
            )
            self.rng.target_eval(verify.hidden, verify.target_tokens)

            accepted, round_tokens = self._walk(
                verify, proposals, q_probs, budget, position
            )
            if round_tokens:
                accepted = min(accepted, len(round_tokens) - 1)
            else:
                accepted = 0

            raw_accepted, raw_tokens = accepted, round_tokens
            accepted, round_tokens = _apply_thinking_budget_single(
                accepted, round_tokens, thinking_budget_criteria
            )
            budget_forced = (accepted != raw_accepted) or (round_tokens != raw_tokens)

            stop_idx: Optional[int] = None
            for idx, tok in enumerate(round_tokens):
                if int(tok) in stop_tokens:
                    stop_idx = idx
                    break

            if stop_idx is not None:
                emitted = [int(t) for t in round_tokens[:stop_idx]]
                commit_accepted = int(stop_idx)
                committed_tokens = [prev_bonus, *emitted]
                finish_reason: Optional[str] = "stop"
                draft_new_tokens: list[int] = []
                stopped_on_eos = True
            else:
                emitted = [int(t) for t in round_tokens]
                commit_accepted = int(accepted)
                committed_tokens = [prev_bonus, *emitted[:-1]] if emitted else [prev_bonus]
                finish_reason = "length" if len(emitted) >= budget else None
                draft_new_tokens = emitted
                stopped_on_eos = False

            self.rng.target_sampled(sync_draft=not self.positioned)
            accept_fn = getattr(self.draft, "accept_verified_tokens", None)
            if callable(accept_fn):
                self.rng.draft_call(
                    accept_fn,
                    verify.hidden,
                    proposals,
                    commit_accepted,
                    draft_new_tokens,
                    self.proxy_sampler,
                    self.dtype,
                    **draft_kw,
                )
            verify.commit(self.model, self.cache, [commit_accepted], block_size)
        except BaseException:
            if verify is not None:
                verify.abort()
            abort_draft = getattr(self.draft, "abort_draft_round", None)
            if callable(abort_draft):
                abort_draft()
            raise

        self.last_committed_hidden = verify.hidden[:, commit_accepted : commit_accepted + 1]
        self.hidden = _mtp_draft_hidden(self.model, self.last_committed_hidden)
        self.bonus = int(round_tokens[-1]) if round_tokens else prev_bonus
        self.position += commit_accepted + 1
        if finish_reason is None:
            if verify.committed_shared_kv is not None:
                self._bind_shared(verify.committed_shared_kv, rejected=0)
            else:
                self._bind_shared(
                    verify.shared_kv_states or {},
                    rejected=max(0, block_size - commit_accepted - 1),
                )
        else:
            _release_shared_kv(self.draft)

        _record_speculative_round(self.draft, commit_accepted, block_size - 1)
        _record_speculative_round(self.base_draft, commit_accepted, block_size - 1)
        if (
            self._block_sizer is not None
            and not stopped_on_eos
            and not budget_forced
            and block_size == chosen_block
        ):
            self._block_sizer.record(
                drafted=max(0, block_size - 1),
                accepted=commit_accepted,
                duration=time.perf_counter() - round_start,
            )
        return SpeculativeStepResult(
            emitted_tokens=emitted,
            committed_tokens=committed_tokens,
            finish_reason=finish_reason,
            accepted_count=commit_accepted,
            stopped_on_eos=stopped_on_eos,
            drafted_count=max(0, block_size - 1),
        )

    def drafter_cache_for_store(self, target_token_len: int) -> dict[str, Any]:
        """Return ``PrefixCacheStore.store`` kwargs for stateful drafter persistence."""
        if (
            not is_stateful_drafter(self.draft)
            or not getattr(self.draft, "_cache", None)
            or self.last_committed_hidden is None
            or target_token_len < 2
        ):
            return {}
        want = int(target_token_len) - 1
        offsets = [getattr(c, "offset", None) for c in self.draft._cache]
        if any(not isinstance(o, int) or o < want for o in offsets) or len(set(offsets)) != 1:
            return {}
        return {
            "drafter_cache": self.draft._cache,
            "drafter_trim_tail": int(offsets[0]) - want,
            "drafter_target_len": want,
            "drafter_last_hidden": self.last_committed_hidden,
        }


__all__ = [
    "MTPBlockSizer",
    "SpeculativeSession",
    "SpeculativeStepResult",
    "StatefulDrafterPrefiller",
    "is_stateful_drafter",
]
