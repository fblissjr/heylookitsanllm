"""Stateless speculative draft sampling and single-row verification walk.

Canonical home shared by ``speculative_session.py`` (MTP),
``dflash_runtime.py`` (DFlash), and ``gemma4_runtime.py`` (Gemma 4 drafter):

- ``apply_mtp_penalties``: per-position stateless penalty processor application.
- ``sample_draft_from_logits``: sparse-checked / sparse / dense draft sampling
  with ``RequestRNG`` key propagation and ``SparseDraftProbs`` capture.
- ``verify_speculative_round``: single-row Leviathan / block-verify / greedy /
  penalty / positioned target verification walk.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import mlx.core as mx

from .mlx_stream import generation_stream
from .samplers import (
    SparseDraftProbs,
    block_verify_dense,
    block_verify_sparse,
    leviathan_verify_sparse,
)


def _copy_rng_state() -> list[mx.array]:
    return [mx.array(state) for state in mx.random.state]


def _restore_rng_state(state: list[mx.array]) -> None:
    for i, value in enumerate(state):
        mx.random.state[i][:] = value


def _append_arrays(value: Any, arrays: list[mx.array]) -> None:
    if isinstance(value, mx.array):
        arrays.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _append_arrays(item, arrays)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _append_arrays(item, arrays)


def _draft_sampler_state_arrays(draft_model: Any) -> list[mx.array]:
    state_fn = getattr(draft_model, "draft_eval_state", None)
    if callable(state_fn):
        arrays: list[mx.array] = []
        _append_arrays(state_fn(), arrays)
        return arrays
    attrs = getattr(draft_model, "sampler_state_attrs", ("_seed_token",))
    if isinstance(attrs, str):
        attrs = (attrs,)
    arrays = []
    for attr in attrs:
        _append_arrays(getattr(draft_model, attr, None), arrays)
    return arrays


class _SpeculativeSamplerRNG:
    """Keep target and drafter sampler RNG streams independent."""

    def __init__(self, draft_model: Any, *, enabled: bool):
        self.draft_model = draft_model
        self.enabled = bool(enabled)
        self._target_rng_state = _copy_rng_state() if self.enabled else None
        self._draft_rng_state = _copy_rng_state() if self.enabled else None

    def draft_call(self, fn: Callable, *args: Any, **kwargs: Any):
        if not self.enabled:
            result = fn(*args, **kwargs)
            arrays: list[mx.array] = []
            _append_arrays(result, arrays)
            arrays.extend(_draft_sampler_state_arrays(self.draft_model))
            if arrays:
                mx.async_eval(*arrays)
            return result

        self._target_rng_state = _copy_rng_state()
        _restore_rng_state(self._draft_rng_state)
        result = fn(*args, **kwargs)
        arrays = _draft_sampler_state_arrays(self.draft_model)
        arrays.extend(mx.random.state)
        if arrays:
            mx.async_eval(*arrays)
        self._draft_rng_state = _copy_rng_state()
        _restore_rng_state(self._target_rng_state)
        return result

    def draft_tokens(self, fn: Callable, *args: Any, **kwargs: Any):
        if not self.enabled:
            result = fn(*args, **kwargs)
            arrays: list[mx.array] = []
            _append_arrays(result, arrays)
            if arrays:
                mx.async_eval(*arrays)
            return result

        self._target_rng_state = _copy_rng_state()
        _restore_rng_state(self._draft_rng_state)
        result = fn(*args, **kwargs)
        arrays = []
        _append_arrays(result, arrays)
        arrays.extend(_draft_sampler_state_arrays(self.draft_model))
        arrays.extend(mx.random.state)
        if arrays:
            mx.async_eval(*arrays)
        self._draft_rng_state = _copy_rng_state()
        _restore_rng_state(self._target_rng_state)
        return result

    def target_sampled(self, *, sync_draft: bool = False) -> None:
        if self.enabled:
            self._target_rng_state = _copy_rng_state()
            if sync_draft:
                self._draft_rng_state = _copy_rng_state()

    def sync_draft_to_target(self) -> None:
        if self.enabled:
            self._draft_rng_state = _copy_rng_state()

    def target_eval(self, *values: Any) -> None:
        arrays: list[mx.array] = []
        for value in values:
            _append_arrays(value, arrays)
        if self.enabled:
            arrays.extend(mx.random.state)
        if arrays:
            mx.async_eval(*arrays)


def _speculative_walk(
    draft_tokens: mx.array,
    target_tokens: mx.array,
    budget: int,
) -> tuple[int, list[int]]:
    """Exact-greedy speculative-decoding walk."""
    n_draft = int(draft_tokens.shape[1])
    draft_row = draft_tokens.reshape(-1).tolist()[:n_draft]
    target_row = target_tokens.reshape(-1).tolist()

    accepted = n_draft
    for i, (draft_tok, target_tok) in enumerate(zip(draft_row, target_row)):
        if draft_tok != target_tok:
            accepted = i
            break

    new_tokens = draft_row[:accepted] + target_row[accepted : accepted + 1]
    return accepted, new_tokens[:budget]


MAX_SPECULATIVE_HISTORY = 2048


def _record_speculative_round(
    draft_model: Any, accepted: float, draft_count: int
) -> None:
    accept_lens = getattr(draft_model, "accept_lens", None)
    if accept_lens is not None:
        accept_lens.append(accepted)
        if isinstance(accept_lens, list) and len(accept_lens) > MAX_SPECULATIVE_HISTORY:
            del accept_lens[:-MAX_SPECULATIVE_HISTORY]
    draft_lens = getattr(draft_model, "draft_lens", None)
    if draft_lens is not None:
        draft_lens.append(int(draft_count))
        if isinstance(draft_lens, list) and len(draft_lens) > MAX_SPECULATIVE_HISTORY:
            del draft_lens[:-MAX_SPECULATIVE_HISTORY]
    draft_model.speculative_total_rounds = (
        getattr(draft_model, "speculative_total_rounds", 0) + 1
    )
    draft_model.speculative_total_accepted = getattr(
        draft_model, "speculative_total_accepted", 0.0
    ) + float(accepted)
    draft_model.speculative_total_drafted = getattr(
        draft_model, "speculative_total_drafted", 0
    ) + int(draft_count)


def apply_mtp_penalties(mx_mod, logits_2d, draft_list: list[int], mtp_penalties):
    """Apply stateless per-position penalty processors over a verified slice."""
    if not (isinstance(mtp_penalties, tuple) and len(mtp_penalties) == 2):
        return logits_2d
    raw_procs, gen_history = mtp_penalties
    if not raw_procs:
        return logits_2d
    rows = []
    for pos in range(int(logits_2d.shape[0])):
        hist = gen_history + draft_list[:pos]
        row = logits_2d[pos : pos + 1]
        if hist:
            tok_arr = mx_mod.array(hist, dtype=mx_mod.int32)
            for proc in raw_procs:
                row = proc(tok_arr, row)
        rows.append(row)
    return mx_mod.concatenate(rows, axis=0)


def sample_draft_from_logits(
    logits: mx.array,
    *,
    sampler: Any,
    token_dtype: Any = None,
) -> tuple[Optional[mx.array], Any]:
    """Sample draft token(s) and capture proposal probabilities for verification.

    Accepts either 2D ``(T, V)`` or 3D ``(B, 1, V)`` logits. Returns
    ``(tokens, q_entry)`` where ``tokens`` matches the input batch/row shape
    (``(B, 1)`` for 3D ``(B, 1, V)`` or ``(T,)`` for 2D ``(T, V)``), or
    ``(None, None)`` when ``sampler`` exposes no speculative probability hooks.
    Always threads ``sampler._heylook_rng`` so seeded requests stay deterministic.
    """
    is_col3 = getattr(logits, "ndim", 0) == 3 and int(logits.shape[1]) == 1
    flat = logits[:, 0, :] if is_col3 else logits
    rng = getattr(sampler, "_heylook_rng", None)
    sparse_checked = getattr(sampler, "_heylook_sparse_spec_probs_checked", None)
    sparse_fn = getattr(sampler, "_heylook_sparse_spec_probs", None)
    spec_probs = getattr(sampler, "_heylook_spec_probs", None)

    def _draw_cat(scaled: mx.array) -> mx.array:
        return (
            mx.random.categorical(scaled, key=rng.next_key())
            if rng is not None
            else mx.random.categorical(scaled)
        )

    def _finish(tok: mx.array, q_entry: Any) -> tuple[mx.array, Any]:
        if is_col3 and tok.ndim == 1:
            tok = tok[:, None]
        if token_dtype is not None:
            tok = tok.astype(token_dtype)
        return tok, q_entry

    if callable(sparse_checked):
        sparse = sparse_checked(flat, already_logprobs=False)
        if sparse is not None:
            q_idx, q_p, q_scaled, _ = sparse
            local = _draw_cat(q_scaled)
            tok = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
            return _finish(tok, SparseDraftProbs(q_idx, q_p, int(flat.shape[-1])))

    if callable(sparse_fn):
        sparse = sparse_fn(flat, already_logprobs=False)
        if sparse is not None:
            q_idx, q_p, q_scaled = sparse
            local = _draw_cat(q_scaled)
            tok = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
            return _finish(tok, SparseDraftProbs(q_idx, q_p, int(flat.shape[-1])))

    if callable(spec_probs):
        q_p, q_scaled = spec_probs(flat, already_logprobs=False)
        tok = _draw_cat(q_scaled)
        return _finish(tok, q_p)

    return None, None


def verify_speculative_round(
    logits_2d: mx.array,
    proposals: mx.array,
    q_probs: Any,
    *,
    sampler: Any,
    proxy_sampler: Any,
    greedy: bool,
    penalty_processors: list[Any],
    gen_history: Optional[list[int]],
    positioned: bool,
    use_block_verify: bool,
    budget: int,
    base_position: int,
    reply_row_mask: Optional[mx.array] = None,
) -> tuple[int, list[int]]:
    """Run one single-row speculative verification walk over target ``logits_2d``.

    Returns ``(accepted_count, new_tokens)`` truncated to ``budget``.
    """
    n_draft = int(proposals.shape[1])
    total_t = n_draft + 1
    draft_list = [int(tok) for tok in proposals[0].tolist()] if n_draft > 0 else []

    if greedy and not penalty_processors and not positioned:
        with mx.stream(generation_stream):
            toks = mx.argmax(logits_2d, axis=-1)
        mx.eval(toks)
        if n_draft == 0:
            return 0, [int(toks.reshape(-1)[0].item())][:budget]
        return _speculative_walk(proposals, toks[None, :], budget)

    spec_probs = getattr(proxy_sampler, "_heylook_spec_probs", None)
    sparse_spec_probs = getattr(proxy_sampler, "_heylook_sparse_spec_probs", None)
    sparse_checked = getattr(proxy_sampler, "_heylook_sparse_spec_probs_checked", None)
    rng = getattr(proxy_sampler, "_heylook_rng", None)

    def _penalize(raw_logits: mx.array) -> mx.array:
        if not penalty_processors or gen_history is None:
            return raw_logits
        return apply_mtp_penalties(
            mx, raw_logits, draft_list, (penalty_processors, gen_history)
        )

    if (
        n_draft > 0
        and not positioned
        and callable(spec_probs)
        and q_probs is not None
    ):
        def _run_dense_verify(penalized_logits: mx.array):
            if isinstance(q_probs, SparseDraftProbs):
                q_sparse_bad = (~mx.isfinite(q_probs.probs)) | (q_probs.probs < 0.0)
                q_row_bad = mx.any(q_sparse_bad, axis=-1)
                q_sparse_clean = mx.where(q_sparse_bad, 0.0, q_probs.probs)
                q_dense = mx.put_along_axis(
                    mx.zeros(
                        (int(q_probs.indices.shape[0]), q_probs.vocab_size),
                        dtype=q_probs.probs.dtype,
                    ),
                    q_probs.indices,
                    q_sparse_clean,
                    axis=-1,
                )
                q_clean = q_dense
            else:
                q_dense = q_probs
                q_dense_bad = (~mx.isfinite(q_dense)) | (q_dense < 0.0)
                q_row_bad = mx.any(q_dense_bad, axis=-1)
                q_clean = mx.where(q_dense_bad, 0.0, q_dense)
            p_probs, _ = spec_probs(penalized_logits, already_logprobs=False)
            if int(q_dense.shape[1]) != int(p_probs.shape[1]):
                return None
            if use_block_verify:
                if isinstance(q_probs, SparseDraftProbs):
                    q_dense_for_block = mx.put_along_axis(
                        mx.zeros(
                            (int(q_probs.indices.shape[0]), q_probs.vocab_size),
                            dtype=q_probs.probs.dtype,
                        ),
                        q_probs.indices,
                        q_probs.probs,
                        axis=-1,
                    )
                    return block_verify_dense(
                        proposals[0], p_probs, q_dense_for_block, rng=rng
                    )
                return block_verify_dense(proposals[0], p_probs, q_dense, rng=rng)
            draft_1d = proposals[0].astype(mx.int32)
            p_sel = mx.take_along_axis(
                p_probs[:n_draft], draft_1d[:, None], axis=-1
            ).squeeze(-1)
            q_sel = mx.take_along_axis(
                q_clean, draft_1d[:, None], axis=-1
            ).squeeze(-1)
            u = (
                mx.random.uniform(shape=(n_draft,), key=rng.next_key())
                if rng is not None
                else mx.random.uniform(shape=(n_draft,))
            )
            rej = (~((u * q_sel) < p_sel)) | q_row_bad | (~mx.isfinite(p_sel)) | (p_sel < 0.0)
            rej_padded = mx.concatenate([rej, mx.array([True])])
            acc_i = mx.argmax(rej_padded.astype(mx.int32))
            q_padded = mx.concatenate(
                [
                    q_clean,
                    mx.zeros((1, p_probs.shape[1]), dtype=p_probs.dtype),
                ],
                axis=0,
            )
            q_bad_pad = mx.concatenate([q_row_bad, mx.array([False])], axis=0)
            p_row = p_probs[acc_i]
            q_row = q_padded[acc_i]
            res = mx.maximum(p_row - q_row, 0.0)
            res_sum = mx.sum(res)
            use_res = (~q_bad_pad[acc_i]) & mx.isfinite(res_sum) & (res_sum > 1e-12)
            chosen = mx.where(use_res, res, p_row)
            log_dist = mx.where(chosen > 0, mx.log(chosen), -mx.inf)
            b_tok = (
                mx.random.categorical(log_dist, key=rng.next_key())
                if rng is not None
                else mx.random.categorical(log_dist)
            )
            return acc_i, b_tok

        def _set_reply_mask(mask: Optional[mx.array]) -> None:
            if sampler is not None and hasattr(sampler, "_heylook_reply_row_mask"):
                sampler._heylook_reply_row_mask = mask
            if proxy_sampler is not None and hasattr(proxy_sampler, "_heylook_reply_row_mask"):
                proxy_sampler._heylook_reply_row_mask = mask

        with mx.stream(generation_stream):
            penalized = _penalize(logits_2d)
            run_leviathan = False
            exact_flag = None
            _set_reply_mask(reply_row_mask)
            try:
                if isinstance(q_probs, SparseDraftProbs) and q_probs.vocab_size == int(penalized.shape[-1]):
                    sparse_p = (
                        sparse_checked(penalized, already_logprobs=False)
                        if callable(sparse_checked)
                        else (
                            (*sp, None)
                            if (
                                callable(sparse_spec_probs)
                                and (sp := sparse_spec_probs(penalized, already_logprobs=False)) is not None
                            )
                            else None
                        )
                    )
                    if sparse_p is not None:
                        p_idx, p_val, _, exact_flag = sparse_p
                        verify_fn = (
                            block_verify_sparse
                            if use_block_verify
                            else leviathan_verify_sparse
                        )
                        acc_idx, bonus_tok = verify_fn(
                            proposals[0], p_idx, p_val, q_probs, rng=rng
                        )
                        run_leviathan = True
                if not run_leviathan:
                    dense_res = _run_dense_verify(penalized)
                    if dense_res is not None:
                        acc_idx, bonus_tok = dense_res
                        run_leviathan = True
            finally:
                _set_reply_mask(None)

        if run_leviathan:
            if exact_flag is not None:
                mx.eval(acc_idx, bonus_tok, exact_flag)
                if not bool(exact_flag.item()):
                    with mx.stream(generation_stream):
                        _set_reply_mask(reply_row_mask)
                        try:
                            dense_res = _run_dense_verify(penalized)
                        finally:
                            _set_reply_mask(None)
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
            logprobs = penalized - mx.logsumexp(penalized, axis=-1, keepdims=True)
        mx.eval(logprobs)
        accepted = 0
        new_tokens: list[int] = []
        for pos in range(total_t):
            row_mask = reply_row_mask[pos : pos + 1] if reply_row_mask is not None else None
            _set_reply_mask(row_mask)
            try:
                with mx.stream(generation_stream):
                    target_tok = sampler(logprobs[pos : pos + 1])
                mx.eval(target_tok)
            finally:
                _set_reply_mask(None)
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
        penalized = _penalize(logits_2d)
        logprobs = penalized - mx.logsumexp(penalized, axis=-1, keepdims=True)
        if positioned:
            positions = [int(base_position) + pos for pos in range(total_t)]
            target_tokens = sampler.sample_target(
                logprobs,
                row_ids=[0] * total_t,
                positions=positions,
            )
        elif greedy:
            target_tokens = mx.argmax(logprobs, axis=-1)
        else:
            target_tokens = None

    if target_tokens is not None:
        mx.eval(target_tokens)
        if n_draft == 0:
            return 0, [int(target_tokens.reshape(-1)[0].item())][:budget]
        return _speculative_walk(proposals, target_tokens[None, :], budget)

    mx.eval(logprobs)
    accepted = 0
    new_tokens = []
    for pos in range(total_t):
        row_mask = reply_row_mask[pos : pos + 1] if reply_row_mask is not None else None
        if sampler is not None and hasattr(sampler, "_heylook_reply_row_mask"):
            sampler._heylook_reply_row_mask = row_mask
        try:
            with mx.stream(generation_stream):
                target_tok = sampler(logprobs[pos : pos + 1])
            mx.eval(target_tok)
        finally:
            if sampler is not None and hasattr(sampler, "_heylook_reply_row_mask"):
                sampler._heylook_reply_row_mask = None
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
