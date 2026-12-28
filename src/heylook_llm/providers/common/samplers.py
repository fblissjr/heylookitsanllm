# src/heylook_llm/providers/common/samplers.py
"""
Why this file exists:
This module centralizes the creation of sampler and logits processor functions
for every MLX model, using mlx-vlm's ``sample_utils`` primitives. It acts as a
single source of truth for sampling logic across single-token decode, DFlash /
DSpark coupled sampling, and MTP Leviathan rejection sampling.

For ``temperature > 0``, temperature scaling runs BEFORE ``top_p`` / ``min_p``
/ ``top_k`` truncation (matching ``mlx_vlm.sample_utils.top_p_sampling``,
HuggingFace transformers, and vLLM). ``mlx_vlm.sample_utils.make_sampler``
applies ``top_p`` and ``min_p`` at unscaled T=1.0 before dividing by
temperature, which collapses peaked distributions to argmax when ``top_p < 1``
regardless of how high ``temperature`` is set. Normalizing before ``top_p``
also keeps raw-logit callers (such as DSpark/DFlash drafters) shift-invariant
with logprob callers (target verification and AR decode).

A key absent from ``params`` falls back to the shared sampler floor
(``heylook_llm.samplers.GLOBAL_SAMPLER_FLOOR``), never to a copy of some
engine's defaults: requests arrive through the cascade with every key set, so
only direct callers (warmup, scripts) ever reach a fallback.
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from ...samplers import GLOBAL_SAMPLER_FLOOR

MIN_SAMPLING_TEMPERATURE = 0.01
DEFAULT_REPETITION_CONTEXT_SIZE = 64


def clamp_temperature(temperature: float) -> float:
    """Clamp positive sampling temperatures, preserving zero for greedy decoding."""
    if 0 < temperature < MIN_SAMPLING_TEMPERATURE:
        return MIN_SAMPLING_TEMPERATURE
    return temperature


def _penalty_inputs(tokens, logits: mx.array, context_size: int):
    tokens = tokens[-context_size:]
    if not isinstance(tokens, mx.array):
        tokens = mx.array(tokens)
    vocab_size = logits.shape[-1]
    tokens = mx.where((tokens >= 0) & (tokens < vocab_size), tokens, vocab_size)
    return tokens, mx.pad(logits, [(0, 0), (0, 1)])


def make_repetition_penalty(
    penalty: float,
    context_size: int = DEFAULT_REPETITION_CONTEXT_SIZE,
):
    """Build a repetition penalty logits processor (Keskar et al. 2019)."""
    if penalty < 0 or not isinstance(penalty, (int, float)):
        raise ValueError(f"penalty must be a non-negative float, got {penalty}")

    def repetition_penalty_processor(tokens, logits):
        if len(tokens) > 0:
            tok_idx, padded = _penalty_inputs(tokens, logits, context_size)
            selected = padded[:, tok_idx]
            selected = mx.where(selected < 0, selected * penalty, selected / penalty)
            padded[:, tok_idx] = selected
            logits = padded[:, :-1]
        return logits

    return repetition_penalty_processor


def make_logits_processors(
    *,
    repetition_penalty: float | None = None,
    repetition_context_size: int = DEFAULT_REPETITION_CONTEXT_SIZE,
) -> list:
    """Build active stateless logits processors (omitting identity defaults)."""
    processors = []
    if repetition_penalty is not None and repetition_penalty not in (0, 1.0):
        processors.append(
            make_repetition_penalty(repetition_penalty, repetition_context_size)
        )
    return processors
from .fast_sampling import (
    RequestRNG,
    apply_min_p_logspace,
    apply_ss_xtc_logprobs,
    apply_top_n_sigma,
    apply_top_p_dense,
    fused_topk_logprobs,
    nucleus_support,
    nucleus_support_eligible,
)


def _sample_categorical(logits: mx.array, rng: RequestRNG | None = None) -> mx.array:
    if rng is not None:
        return mx.random.categorical(logits, key=rng.next_key())
    return mx.random.categorical(logits)


def _sample_uniform(shape: tuple[int, ...], rng: RequestRNG | None = None) -> mx.array:
    if rng is not None:
        return mx.random.uniform(shape=shape, key=rng.next_key())
    return mx.random.uniform(shape=shape)


@dataclass(frozen=True)
class SparseDraftProbs:
    """Compact top-K draft probability distribution for lossless Leviathan sampling.

    Stores only the ``K`` surviving token indices and probabilities per step
    (shape ``(n_steps, K)``) instead of scattering into a full-vocab
    ``(n_steps, V)`` float32 buffer.
    """

    indices: mx.array
    probs: mx.array
    vocab_size: int

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.indices.shape[0]), int(self.vocab_size))


def stack_captured_q(q_rows: list):
    """Stack per-step captured draft distributions (dense arrays or SparseDraftProbs)."""
    if not q_rows:
        return None
    if all(isinstance(r, SparseDraftProbs) for r in q_rows):
        vocab = q_rows[0].vocab_size
        if all(r.vocab_size == vocab for r in q_rows):
            idx = mx.concatenate([r.indices for r in q_rows], axis=0)
            probs = mx.concatenate([r.probs for r in q_rows], axis=0)
            mx.async_eval(idx, probs)
            return SparseDraftProbs(idx, probs, vocab)
    dense_rows = []
    for r in q_rows:
        if isinstance(r, SparseDraftProbs):
            row = mx.zeros((int(r.indices.shape[0]), r.vocab_size), dtype=r.probs.dtype)
            row = mx.put_along_axis(row, r.indices, r.probs, axis=-1)
            dense_rows.append(row)
        else:
            dense_rows.append(r)
    q_mat = mx.concatenate(dense_rows, axis=0)
    mx.async_eval(q_mat)
    return q_mat


def leviathan_verify_sparse(
    proposals_1d: mx.array,
    p_idx: mx.array,
    p_val: mx.array,
    q_sparse: SparseDraftProbs,
    *,
    rng: RequestRNG | None = None,
) -> tuple[mx.array, mx.array]:
    """Exact Leviathan rejection + residual bonus sampling on top-K support.

    ``proposals_1d`` has shape ``(n_draft,)``; ``p_idx``/``p_val`` have shape
    ``(n_draft + 1, K)``; ``q_sparse`` has shape ``(n_draft, K)``. Because
    ``max(p(x) - q(x), 0) == 0`` wherever ``p(x) == 0``, the residual
    distribution's support is always a subset of ``p_idx[acc_idx]``.
    """
    n_draft = int(proposals_1d.shape[0])
    d1 = proposals_1d.astype(p_idx.dtype)
    q_idx = q_sparse.indices.astype(p_idx.dtype)
    q_val = q_sparse.probs
    k_width = int(q_idx.shape[1])

    q_bad_elem = (~mx.isfinite(q_val)) | (q_val < 0.0)
    q_row_bad = mx.any(q_bad_elem, axis=-1)
    q_clean = mx.where(q_bad_elem, 0.0, q_val)
    p_sel = mx.sum(mx.where(p_idx[:n_draft] == d1[:, None], p_val[:n_draft], 0.0), axis=-1)
    q_sel = mx.sum(mx.where(q_idx == d1[:, None], q_clean, 0.0), axis=-1)
    u = _sample_uniform((n_draft,), rng)
    rej = (~((u * q_sel) < p_sel)) | q_row_bad | (~mx.isfinite(p_sel)) | (p_sel < 0.0)
    acc_idx = mx.argmax(mx.concatenate([rej, mx.array([True])]).astype(mx.int32))

    p_row_idx = p_idx[acc_idx]
    p_row_val = p_val[acc_idx]
    q_idx_pad = mx.concatenate([q_idx, mx.zeros((1, k_width), dtype=q_idx.dtype)], axis=0)
    q_val_pad = mx.concatenate([q_clean, mx.zeros((1, k_width), dtype=q_val.dtype)], axis=0)
    q_bad_pad = mx.concatenate([q_row_bad, mx.array([False])], axis=0)
    q_row_idx = q_idx_pad[acc_idx]
    q_row_val = q_val_pad[acc_idx]

    q_at_p = mx.sum(
        mx.where(p_row_idx[:, None] == q_row_idx[None, :], q_row_val[None, :], 0.0),
        axis=-1,
    )
    res = mx.maximum(p_row_val - q_at_p, 0.0)
    res_sum = mx.sum(res)
    use_res = (~q_bad_pad[acc_idx]) & mx.isfinite(res_sum) & (res_sum > 1e-12)
    chosen = mx.where(use_res, res, p_row_val)
    local_bonus = _sample_categorical(mx.where(chosen > 0, mx.log(chosen), -mx.inf), rng)
    bonus_tok = p_row_idx[local_bonus]
    return acc_idx, bonus_tok


def _block_prefix_ratios(
    p_sel: mx.array,
    q_sel: mx.array,
    n_draft: int,
    valid_rows: mx.array | None = None,
) -> mx.array:
    """Cumulative prefix ratios r_i = min(1, r_{i-1} * p_i / q_i) for Sun et al. block verify."""
    valid_q = (
        mx.isfinite(p_sel)
        & (p_sel >= 0.0)
        & mx.isfinite(q_sel)
        & (q_sel > 0.0)
        & (q_sel <= 1.0)
    )
    if valid_rows is not None:
        valid_q = valid_q & valid_rows
    safe_p = mx.where(valid_q, p_sel, 0.0)
    safe_q = mx.where(valid_q, q_sel, 1.0)
    ratios = mx.where(valid_q, safe_p / mx.maximum(safe_q, 1e-30), 0.0)
    r_list = []
    r_cur = mx.array(1.0, dtype=mx.float32)
    for i in range(n_draft):
        r_cur = mx.minimum(r_cur * ratios[i], 1.0)
        r_list.append(r_cur)
    return mx.stack(r_list, axis=0)


def _block_accept_probs(r_vec: mx.array, res_mass: mx.array | None) -> mx.array:
    """Prefix acceptance probabilities h_k (k=1..n_draft) for Algorithm 2 (arXiv:2403.10444)."""
    if res_mass is None:
        return r_vec
    r_sub = r_vec[:-1]
    denom = res_mass + (1.0 - r_sub)
    h_sub = mx.where(
        r_sub >= 1.0,
        1.0,
        mx.where(r_sub <= 0.0, 0.0, res_mass / mx.maximum(denom, 1e-30)),
    )
    return mx.concatenate([h_sub, r_vec[-1:]], axis=0)


def block_verify_dense(
    proposals_1d: mx.array,
    p_probs: mx.array,
    q_probs: mx.array,
    *,
    rng: RequestRNG | None = None,
) -> tuple[mx.array, mx.array]:
    """Lossless block verification (Sun et al., arXiv:2403.10444 Algorithm 2) on dense probs.

    Strictly matches the target distribution while accepting longer prefixes than
    token-wise Leviathan whenever later positions recover an early dip in p/q.
    """
    n_draft = int(proposals_1d.shape[0])
    d1 = proposals_1d.astype(mx.int32)
    q_bad_elem = (~mx.isfinite(q_probs)) | (q_probs < 0.0)
    q_row_bad = mx.any(q_bad_elem, axis=-1)
    q_clean = mx.where(q_bad_elem, 0.0, q_probs)
    p_sel = mx.take_along_axis(p_probs[:n_draft], d1[:, None], axis=-1).squeeze(-1)
    q_sel = mx.take_along_axis(q_clean, d1[:, None], axis=-1).squeeze(-1)
    r_vec = _block_prefix_ratios(p_sel, q_sel, n_draft, valid_rows=~q_row_bad)

    if n_draft > 1:
        res_mass = mx.sum(
            mx.maximum(r_vec[:-1, None] * p_probs[1:n_draft] - q_clean[1:n_draft], 0.0),
            axis=-1,
        )
    else:
        res_mass = None
    h_vec = _block_accept_probs(r_vec, res_mass)

    u = _sample_uniform((n_draft,), rng)
    ks = mx.arange(1, n_draft + 1, dtype=mx.int32)
    acc_idx = mx.max(mx.where(u < h_vec, ks, mx.array(0, dtype=mx.int32)))

    scale_table = mx.concatenate(
        [mx.array([1.0], dtype=mx.float32), r_vec[:-1], mx.array([1.0], dtype=mx.float32)],
        axis=0,
    )
    q_padded = mx.concatenate(
        [q_clean, mx.zeros((1, int(p_probs.shape[1])), dtype=p_probs.dtype)],
        axis=0,
    )
    q_bad_pad = mx.concatenate([q_row_bad, mx.array([False])], axis=0)
    p_row = p_probs[acc_idx]
    q_row = q_padded[acc_idx]
    res = mx.maximum(scale_table[acc_idx] * p_row - q_row, 0.0)
    res_sum = mx.sum(res)
    use_res = (~q_bad_pad[acc_idx]) & mx.isfinite(res_sum) & (res_sum > 1e-12)
    chosen = mx.where(use_res, res, p_row)
    bonus_tok = _sample_categorical(mx.where(chosen > 0, mx.log(chosen), -mx.inf), rng)
    return acc_idx, bonus_tok


def block_verify_sparse(
    proposals_1d: mx.array,
    p_idx: mx.array,
    p_val: mx.array,
    q_sparse: SparseDraftProbs,
    *,
    rng: RequestRNG | None = None,
) -> tuple[mx.array, mx.array]:
    """Lossless block verification (Sun et al., arXiv:2403.10444 Algorithm 2) on top-K support.

    Exact because ``max(r * p(x) - q(x), 0) == 0`` wherever ``p(x) == 0``, so every
    residual mass sum and bonus distribution lives strictly inside ``p_idx``.
    """
    n_draft = int(proposals_1d.shape[0])
    d1 = proposals_1d.astype(p_idx.dtype)
    q_idx = q_sparse.indices.astype(p_idx.dtype)
    q_val = q_sparse.probs
    k_width = int(q_idx.shape[1])
    q_bad_elem = (~mx.isfinite(q_val)) | (q_val < 0.0)
    q_row_bad = mx.any(q_bad_elem, axis=-1)
    q_clean = mx.where(q_bad_elem, 0.0, q_val)

    p_sel = mx.sum(mx.where(p_idx[:n_draft] == d1[:, None], p_val[:n_draft], 0.0), axis=-1)
    q_sel = mx.sum(mx.where(q_idx == d1[:, None], q_clean, 0.0), axis=-1)
    r_vec = _block_prefix_ratios(p_sel, q_sel, n_draft, valid_rows=~q_row_bad)

    if n_draft > 1:
        q_at_p_mid = mx.sum(
            mx.where(
                p_idx[1:n_draft, :, None] == q_idx[1:n_draft, None, :],
                q_clean[1:n_draft, None, :],
                0.0,
            ),
            axis=-1,
        )
        res_mass = mx.sum(
            mx.maximum(r_vec[:-1, None] * p_val[1:n_draft] - q_at_p_mid, 0.0),
            axis=-1,
        )
    else:
        res_mass = None
    h_vec = _block_accept_probs(r_vec, res_mass)

    u = _sample_uniform((n_draft,), rng)
    ks = mx.arange(1, n_draft + 1, dtype=mx.int32)
    acc_idx = mx.max(mx.where(u < h_vec, ks, mx.array(0, dtype=mx.int32)))

    scale_table = mx.concatenate(
        [mx.array([1.0], dtype=mx.float32), r_vec[:-1], mx.array([1.0], dtype=mx.float32)],
        axis=0,
    )
    p_row_idx = p_idx[acc_idx]
    p_row_val = p_val[acc_idx]
    q_idx_pad = mx.concatenate([q_idx, mx.zeros((1, k_width), dtype=q_idx.dtype)], axis=0)
    q_val_pad = mx.concatenate([q_clean, mx.zeros((1, k_width), dtype=q_val.dtype)], axis=0)
    q_bad_pad = mx.concatenate([q_row_bad, mx.array([False])], axis=0)
    q_row_idx = q_idx_pad[acc_idx]
    q_row_val = q_val_pad[acc_idx]

    q_at_p = mx.sum(
        mx.where(p_row_idx[:, None] == q_row_idx[None, :], q_row_val[None, :], 0.0),
        axis=-1,
    )
    res = mx.maximum(scale_table[acc_idx] * p_row_val - q_at_p, 0.0)
    res_sum = mx.sum(res)
    use_res = (~q_bad_pad[acc_idx]) & mx.isfinite(res_sum) & (res_sum > 1e-12)
    chosen = mx.where(use_res, res, p_row_val)
    local_bonus = _sample_categorical(mx.where(chosen > 0, mx.log(chosen), -mx.inf), rng)
    bonus_tok = p_row_idx[local_bonus]
    return acc_idx, bonus_tok


def _apply_presence_penalty(logits: mx.array, tokens: mx.array, penalty: float) -> mx.array:
    """Apply presence penalty via scatter-count -- zero GPU-CPU syncs."""
    vocab = logits.shape[-1]
    counts = mx.zeros((vocab,), dtype=logits.dtype).at[tokens].add(1.0)
    present = mx.minimum(counts, 1.0)
    return logits - penalty * present


def apply_presence_penalty_batch(
    logits: mx.array,
    per_row_tokens: list[list[int]],
    penalties: list[float],
    context_sizes: list[int] | None = None,
) -> mx.array:
    """Apply per-row presence penalty to 2D ``(B, V)`` logits with bounds-safe scatter."""
    batch, vocab = int(logits.shape[0]), int(logits.shape[-1])
    if batch == 0 or not any(p > 0.0 and toks for p, toks in zip(penalties, per_row_tokens)):
        return logits
    out_rows = []
    for row_i in range(batch):
        row = logits[row_i : row_i + 1]
        pen = float(penalties[row_i])
        toks = per_row_tokens[row_i]
        if pen > 0.0 and toks:
            if context_sizes is not None and context_sizes[row_i] > 0:
                toks = toks[-int(context_sizes[row_i]) :]
            idx = mx.array(toks, dtype=mx.int32)
            idx = mx.where((idx >= 0) & (idx < vocab), idx, vocab)
            counts = mx.zeros((vocab + 1,), dtype=logits.dtype).at[idx].add(1.0)[:vocab]
            row = row - pen * mx.minimum(counts, 1.0)
        out_rows.append(row)
    return mx.concatenate(out_rows, axis=0)


def apply_repetition_penalty_batch(
    logits: mx.array,
    per_row_tokens: list[list[int]],
    penalties: list[float],
    context_sizes: list[int] | None = None,
) -> mx.array:
    """Apply per-row multiplicative repetition penalty to 2D ``(B, V)`` logits."""
    batch, vocab = int(logits.shape[0]), int(logits.shape[-1])
    if batch == 0 or not any(p not in (0.0, 1.0) and toks for p, toks in zip(penalties, per_row_tokens)):
        return logits
    out_rows = []
    for row_i in range(batch):
        row = logits[row_i : row_i + 1]
        pen = float(penalties[row_i])
        toks = per_row_tokens[row_i]
        if pen not in (0.0, 1.0) and toks:
            window = int(context_sizes[row_i]) if (context_sizes is not None and context_sizes[row_i] > 0) else 20
            toks = toks[-window:]
            tok_idx = mx.array(toks, dtype=mx.int32)
            tok_idx = mx.where((tok_idx >= 0) & (tok_idx < vocab), tok_idx, vocab)
            padded = mx.pad(row, [(0, 0), (0, 1)])
            selected = padded[:, tok_idx]
            selected = mx.where(selected < 0, selected * pen, selected / pen)
            padded[:, tok_idx] = selected
            row = padded[:, :-1]
        out_rows.append(row)
    return mx.concatenate(out_rows, axis=0)


def make_presence_penalty_processor(
    penalty: float,
    context_size: int | None = None,
):
    """Create a presence penalty logits processor.

    Uses scatter-count instead of unique+gather: scatter 1s at each token
    position, clamp to binary, subtract penalty. Zero GPU-CPU syncs and
    fixed output shapes (vocab_size) for stable compilation.

    WHICH tokens it sees is not decided here: ``vlm_engine.generate`` wraps every
    processor in ``generation_core.generated_only``, so ``tokens`` is what this
    reply has generated and never the prompt. Called bare (tests, scripts) it
    penalises whatever it is handed.

    Args:
        penalty: Penalty value (0.0-2.0). Higher values discourage repetition more.
        context_size: Optional trailing token window (matching
            ``repetition_context_size`` on GGUF and ``branch_runner``).
            ``None`` or ``<= 0`` inspects all supplied tokens.

    Returns:
        A logits processor function, ``(tokens, logits) -> logits``.
    """
    window = int(context_size) if (context_size is not None and int(context_size) > 0) else None

    def processor(tokens: mx.array, logits: mx.array) -> mx.array:
        if penalty <= 0.0 or len(tokens) == 0:
            return logits
        if window is not None:
            tokens = tokens[-window:]
        return _apply_presence_penalty(logits, tokens, penalty)

    processor._heylook_mtp_safe = True
    return processor


def build(
    params: dict,
    *,
    protected_mask: mx.array | None = None,
) -> tuple[callable, list[callable]]:
    """
    Builds and returns a sampler function and a list of logits processors.

    Args:
        params: A dictionary of user-provided or default generation parameters.
        protected_mask: Optional 1-D ``(V,)`` boolean array marking tokens
            protected from ``SS_XTC`` exclusion (EOS, control, newline tokens).

    Returns:
        A tuple containing the configured sampler function and list of logits processors.
    """
    seed = params.get("seed")
    rng = RequestRNG(seed) if seed is not None else None

    temp = float(params.get("temperature", GLOBAL_SAMPLER_FLOOR["temperature"]) or 0.0)
    top_p = float(params.get("top_p", GLOBAL_SAMPLER_FLOOR["top_p"]) or 0.0)
    min_p = float(params.get("min_p", GLOBAL_SAMPLER_FLOOR["min_p"]) or 0.0)
    top_k = int(params.get("top_k", GLOBAL_SAMPLER_FLOOR["top_k"]) or 0)
    top_n_sigma = float(params.get("top_n_sigma", GLOBAL_SAMPLER_FLOOR["top_n_sigma"]) or 0.0)
    xtc_prob = float(params.get("xtc_probability", GLOBAL_SAMPLER_FLOOR["xtc_probability"]) or 0.0)
    raw_xtc_thr = params.get("xtc_threshold", GLOBAL_SAMPLER_FLOOR["xtc_threshold"])
    xtc_threshold = float(GLOBAL_SAMPLER_FLOOR["xtc_threshold"] if raw_xtc_thr is None else raw_xtc_thr)
    use_top_n_sigma = top_n_sigma > 0.0
    use_xtc = xtc_prob > 0.0 and xtc_threshold <= 0.5

    if temp <= 0.0:
        sampler = lambda x: mx.argmax(x, axis=-1)
        sampler._heylook_greedy = True
        sampler._heylook_seeded = seed is not None
        sampler._heylook_rng = None
        sampler._heylook_mtp_penalties = None
        sampler._heylook_uses_xtc = False
        sampler._heylook_reply_row_mask = None
    else:
        eff_temp = clamp_temperature(temp)
        inv_temp = 1.0 / eff_temp
        use_top_p = 0.0 < top_p < 1.0
        use_min_p = min_p != 0.0
        use_top_k = top_k > 0
        min_p_log = mx.log(mx.array(min_p, dtype=mx.float32)) if use_min_p else None

        def _pre_filter(x: mx.array) -> mx.array:
            return apply_top_n_sigma(x, top_n_sigma) if use_top_n_sigma else x

        def _apply_xtc(vals: mx.array, ids: mx.array | None) -> mx.array:
            if not use_xtc:
                return vals
            return apply_ss_xtc_logprobs(
                vals,
                ids,
                xtc_prob=xtc_prob,
                xtc_threshold=xtc_threshold,
                protected_mask=protected_mask,
                reply_row_mask=getattr(sampler, "_heylook_reply_row_mask", None),
            )

        def _sparse_top_k(x: mx.array):
            """Exact temp-first top-k/top-p/min-p/SS_XTC on only the top ``top_k`` tokens."""
            src = _pre_filter(x)
            sorted_idx, sorted_vals = fused_topk_logprobs(
                src, top_k, normalize=(use_top_p or use_xtc), inv_temp=inv_temp
            )
            if use_top_p:
                sorted_probs = mx.exp(sorted_vals)
                mass_above = mx.cumsum(sorted_probs, axis=-1, inclusive=False)
                num_kept = (mass_above < top_p).sum(axis=-1, keepdims=True).astype(mx.int32)
                cutoff = mx.take_along_axis(
                    sorted_vals, mx.maximum(num_kept - 1, 0), axis=-1
                )
                sorted_vals = mx.where(sorted_vals < cutoff, -mx.inf, sorted_vals)
            if min_p_log is not None:
                max_lp = sorted_vals[..., :1]
                sorted_vals = mx.where(
                    sorted_vals < max_lp + min_p_log, -mx.inf, sorted_vals
                )
            sorted_vals = _apply_xtc(sorted_vals, sorted_idx)
            return sorted_idx, sorted_vals

        def _scale_and_truncate(x: mx.array) -> mx.array:
            if use_top_k and top_k < x.shape[-1]:
                sorted_idx, sorted_vals = _sparse_top_k(x)
                out = mx.full(x.shape, -mx.inf, dtype=mx.float32)
                return mx.put_along_axis(out, sorted_idx, sorted_vals, axis=-1)
            scaled = _pre_filter(x).astype(mx.float32)
            if inv_temp != 1.0:
                scaled = mx.where(scaled > -mx.inf, scaled * inv_temp, scaled)
            if use_top_p or use_xtc:
                # Temperature-scaled logprobs before nucleus / SS_XTC truncation.
                scaled = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            if use_top_p:
                scaled = apply_top_p_dense(scaled, top_p)
            if use_min_p:
                scaled = apply_min_p_logspace(scaled, min_p)
            if use_xtc:
                scaled = _apply_xtc(scaled, None)
            return scaled

        def _sparse_spec_probs(logits_or_lp: mx.array, *, already_logprobs: bool = False):
            del already_logprobs
            if not (use_top_k and top_k < logits_or_lp.shape[-1]):
                return None
            sorted_idx, sorted_vals = _sparse_top_k(logits_or_lp)
            return sorted_idx, mx.softmax(sorted_vals, axis=-1), sorted_vals

        def _sparse_spec_probs_checked(
            logits_or_lp: mx.array, *, already_logprobs: bool = False
        ):
            """Return ``(ids, probs, masked_lp, exact)`` for sparse speculative verify."""
            del already_logprobs
            vocab = int(logits_or_lp.shape[-1])
            if use_top_k and top_k < vocab:
                sorted_idx, sorted_vals = _sparse_top_k(logits_or_lp)
                return sorted_idx, mx.softmax(sorted_vals, axis=-1), sorted_vals, None
            if nucleus_support_eligible(vocab, top_k=top_k, top_p=top_p):
                return nucleus_support(
                    _pre_filter(logits_or_lp),
                    top_p=top_p,
                    inv_temp=inv_temp,
                    min_p_log=min_p_log,
                    xtc_prob=xtc_prob if use_xtc else 0.0,
                    xtc_threshold=xtc_threshold,
                    protected_mask=protected_mask,
                    reply_row_mask=getattr(sampler, "_heylook_reply_row_mask", None),
                )
            return None

        def _spec_probs(logits_or_lp: mx.array, *, already_logprobs: bool = False):
            del already_logprobs
            if use_top_k and top_k < logits_or_lp.shape[-1]:
                sorted_idx, sorted_vals = _sparse_top_k(logits_or_lp)
                top_probs = mx.softmax(sorted_vals, axis=-1)
                probs = mx.zeros(logits_or_lp.shape, dtype=mx.float32)
                probs = mx.put_along_axis(probs, sorted_idx, top_probs, axis=-1)
                scaled = mx.full(logits_or_lp.shape, -mx.inf, dtype=mx.float32)
                scaled = mx.put_along_axis(scaled, sorted_idx, sorted_vals, axis=-1)
                return probs, scaled
            scaled = _scale_and_truncate(logits_or_lp)
            return mx.softmax(scaled, axis=-1), scaled

        def sampler(x: mx.array) -> mx.array:
            captured = getattr(sampler, "_heylook_captured_q", None)
            if isinstance(captured, list):
                is_col3 = getattr(x, "ndim", 0) == 3 and x.shape[1] == 1
                flat = x[:, 0, :] if is_col3 else x
                sparse = _sparse_spec_probs_checked(flat, already_logprobs=False)
                if sparse is not None:
                    q_idx, q_p, q_scaled, _ = sparse
                    local = _sample_categorical(q_scaled, rng)
                    tok = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
                    if is_col3:
                        tok = tok[:, None]
                    captured.append(SparseDraftProbs(q_idx, q_p, int(flat.shape[-1])))
                    return tok
                q_p, q_scaled = _spec_probs(flat, already_logprobs=False)
                tok = _sample_categorical(q_scaled, rng)
                if is_col3:
                    tok = tok[:, None]
                captured.append(q_p)
                return tok
            if use_top_k and top_k < x.shape[-1]:
                sorted_idx, sorted_vals = _sparse_top_k(x)
                local = _sample_categorical(sorted_vals, rng)
                return mx.take_along_axis(sorted_idx, local[..., None], axis=-1).squeeze(-1)
            return _sample_categorical(_scale_and_truncate(x), rng)

        sampler._heylook_greedy = False
        sampler._heylook_seeded = seed is not None
        sampler._heylook_rng = rng
        sampler._heylook_pending_draft = None
        sampler._heylook_captured_q = None
        sampler._heylook_mtp_penalties = None
        sampler._heylook_uses_xtc = use_xtc
        sampler._heylook_reply_row_mask = None
        sampler._heylook_spec_probs = _spec_probs
        if use_top_k:
            sampler._heylook_sparse_spec_probs = _sparse_spec_probs
        if use_top_k or use_top_p:
            sampler._heylook_sparse_spec_probs_checked = _sparse_spec_probs_checked

    # An OFF knob builds NO processor. mlx-vlm's make_logits_processors adds a
    # repetition processor for any value but 0, and the floor's "off" is 1.0
    # (an identity), so every request carried one -- and any logits
    # processor makes BatchGenerator._step read the previous tokens back
    # (`inputs.tolist()`) before the next forward, a GPU sync that breaks its
    # double buffering, and it cost decode rate on every MLX request
    # (measured: internal/claude/perf/throughput_2026-09-24/).
    rep_ctx = int(params.get("repetition_context_size") or DEFAULT_REPETITION_CONTEXT_SIZE)
    repetition_penalty = params.get("repetition_penalty", GLOBAL_SAMPLER_FLOOR["repetition_penalty"])
    processors = make_logits_processors(
        repetition_penalty=None if repetition_penalty == 1.0 else repetition_penalty,
        repetition_context_size=rep_ctx,
    )

    # Add presence penalty processor if specified
    presence_penalty = params.get("presence_penalty", GLOBAL_SAMPLER_FLOOR["presence_penalty"])
    if presence_penalty > 0.0:
        processors.append(make_presence_penalty_processor(presence_penalty, context_size=rep_ctx))

    for proc in processors:
        proc._heylook_mtp_safe = True

    return sampler, processors
