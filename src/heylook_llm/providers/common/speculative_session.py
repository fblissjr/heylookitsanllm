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

from .speculative_verify import (
    apply_mtp_penalties,
    sample_draft_from_logits,
    verify_speculative_round,
)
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
            tok, q_entry = sample_draft_from_logits(x, sampler=self)
            if tok is not None:
                if q_entry is not None:
                    captured.append(q_entry)
                return tok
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
        return apply_mtp_penalties(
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

        with mx.stream(generation_stream):
            logits = _mtp_logits_from_hidden(
                self.model, verify.hidden[:, :total_t, :]
            )
            if logits.ndim == 3 and logits.shape[0] == 1:
                logits = logits[0]

        return verify_speculative_round(
            logits,
            proposals,
            q_probs,
            sampler=self.sampler,
            proxy_sampler=self.proxy_sampler,
            greedy=self.greedy,
            penalty_processors=self.penalty_processors,
            gen_history=self.gen_history,
            positioned=self.positioned,
            use_block_verify=self._use_block_verify,
            budget=budget,
            base_position=base_position,
        )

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
