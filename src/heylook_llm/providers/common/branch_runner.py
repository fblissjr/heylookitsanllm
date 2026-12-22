"""Isolated single-user shared-prefix multi-branch runner (B = 2..8).

Prefills the shared prompt once at ``B = 1`` (reusing ``PrefixCacheStore`` and
``VisionFeatureCache``), forks the cache across ``B`` arms via ``fork_cache``,
and decodes lockstep ``(B_active, 1)`` steps with per-arm samplers, penalties,
detokenizers, budgets, PRNG streams, and active-row compaction on early EOS.

The prompt itself runs through the same ``PromptPass`` as chat; only the decode
loop is this module's own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import time
from typing import Any, Callable, Generator, Iterable, Optional, Sequence

import mlx.core as mx

from heylook_llm.models._primitives.caches import (
    fork_cache,
    select_cache_rows,
)
from heylook_llm.samplers import GLOBAL_SAMPLER_FLOOR

from ..base import CacheReport, InvalidGenerationRequest, SamplingReport
from .b1_runner import (
    _apply_forced_budget_check,
    _collect_stop_tokens,
    _generation_stream,
)
from .fast_sampling import (
    RequestRNG,
    _normalize_logprobs_safe,
    apply_ss_xtc_logprobs,
    apply_top_n_sigma,
    apply_top_p_dense,
    build_xtc_protected_mask,
    fused_topk_logprobs,
)
from .prefix_cache import cache_layout_supported
from .prompt_pass import PromptPass
from .samplers import (
    DEFAULT_REPETITION_CONTEXT_SIZE,
    apply_presence_penalty_batch,
    apply_repetition_penalty_batch,
    clamp_temperature,
)

MIN_BRANCH_BATCH = 2
MAX_BRANCH_BATCH = 8


@dataclass(frozen=True)
class BranchArmConfig:
    """Per-arm post-prefill decode configuration for ``generate_branches``."""

    branch_index: int
    max_tokens: int = int(GLOBAL_SAMPLER_FLOOR["max_tokens"])
    temperature: float = float(GLOBAL_SAMPLER_FLOOR["temperature"])
    top_p: float = float(GLOBAL_SAMPLER_FLOOR["top_p"])
    top_k: int = int(GLOBAL_SAMPLER_FLOOR["top_k"])
    min_p: float = float(GLOBAL_SAMPLER_FLOOR["min_p"])
    top_n_sigma: float = float(GLOBAL_SAMPLER_FLOOR["top_n_sigma"])
    xtc_probability: float = float(GLOBAL_SAMPLER_FLOOR["xtc_probability"])
    xtc_threshold: float = float(GLOBAL_SAMPLER_FLOOR["xtc_threshold"])
    repetition_penalty: float = float(GLOBAL_SAMPLER_FLOOR["repetition_penalty"])
    repetition_context_size: int = DEFAULT_REPETITION_CONTEXT_SIZE
    presence_penalty: float = float(GLOBAL_SAMPLER_FLOOR["presence_penalty"])
    seed: Optional[int] = None
    stop_sequences: tuple[str, ...] = ()
    thinking_budget_tokens: Optional[int] = None
    thinking_loop_guard: Optional[str] = None
    enable_thinking: bool = False


def build_branch_arm_configs(
    effective_request: dict[str, Any],
    branch_overrides: Sequence[dict[str, Any]],
) -> list[BranchArmConfig]:
    """Derive per-arm ``BranchArmConfig`` entries from merged request defaults and overrides."""
    base_enable_think = bool(effective_request.get("enable_thinking"))
    base_budget = effective_request.get("thinking_budget_tokens")
    base_loop_guard = effective_request.get("thinking_loop_guard")
    arms: list[BranchArmConfig] = []
    for idx, raw_ov in enumerate(branch_overrides):
        ov = {k: v for k, v in (raw_ov or {}).items() if v is not None}
        merged = {**effective_request, **ov}
        raw_stops = merged.get("stop_sequences") or ()
        seed_val = ov["seed"] if "seed" in ov else merged.get("seed")
        arms.append(
            BranchArmConfig(
                branch_index=idx,
                max_tokens=int(merged.get("max_tokens", GLOBAL_SAMPLER_FLOOR["max_tokens"])),
                temperature=float(merged.get("temperature", GLOBAL_SAMPLER_FLOOR["temperature"])),
                top_p=float(merged.get("top_p", GLOBAL_SAMPLER_FLOOR["top_p"])),
                top_k=int(merged.get("top_k", GLOBAL_SAMPLER_FLOOR["top_k"])),
                min_p=float(merged.get("min_p", GLOBAL_SAMPLER_FLOOR["min_p"])),
                top_n_sigma=float(merged.get("top_n_sigma", GLOBAL_SAMPLER_FLOOR["top_n_sigma"])),
                xtc_probability=float(
                    merged.get("xtc_probability", GLOBAL_SAMPLER_FLOOR["xtc_probability"])
                ),
                xtc_threshold=float(
                    merged.get("xtc_threshold", GLOBAL_SAMPLER_FLOOR["xtc_threshold"])
                ),
                repetition_penalty=float(
                    merged.get("repetition_penalty", GLOBAL_SAMPLER_FLOOR["repetition_penalty"])
                ),
                repetition_context_size=int(
                    merged.get("repetition_context_size") or DEFAULT_REPETITION_CONTEXT_SIZE
                ),
                presence_penalty=float(
                    merged.get("presence_penalty", GLOBAL_SAMPLER_FLOOR["presence_penalty"])
                ),
                seed=int(seed_val) if seed_val is not None else None,
                stop_sequences=tuple(str(s) for s in raw_stops),
                thinking_budget_tokens=int(base_budget) if base_budget is not None else None,
                thinking_loop_guard=base_loop_guard,
                enable_thinking=base_enable_think,
            )
        )
    return arms


@dataclass
class BranchGenerationChunk:
    """One streamed delta or terminal event tagged with immutable ``branch_index``."""

    branch_index: int
    text: str = ""
    token: Optional[int] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory: float = 0.0
    cache: Optional[CacheReport] = None
    queue_wait_ms: float = 0.0
    sampling: Optional[SamplingReport] = None
    decoding: Optional[Any] = None
    thinking_loop_broken_at: Optional[int] = None


@dataclass
class _ArmState:
    cfg: BranchArmConfig
    detokenizer: Any
    rng: Optional[RequestRNG]
    phase_session: Any
    budget_criteria: Any
    generated_tokens: list[int] = field(default_factory=list)
    emitted_count: int = 0
    pending_forced: Optional[int] = None
    finished: bool = False
    finish_reason: Optional[str] = None


def _build_arm_budget_criteria(
    arm: BranchArmConfig,
    tokenizer: Any,
    template_info: Any,
    *,
    resumes_thinking: bool,
) -> Any:
    budget = arm.thinking_budget_tokens
    loop_guard = arm.thinking_loop_guard if arm.thinking_loop_guard in ("standard", "strict") else None
    if (budget is None or budget <= 0) and loop_guard is None:
        return None
    from types import SimpleNamespace
    from .vlm_inputs import _thinking_budget_criteria

    req_shim = SimpleNamespace(
        is_continuation=lambda: resumes_thinking,
        messages=[],
        thinking_prefix=None,
    )
    eff = {
        "enable_thinking": bool(arm.enable_thinking or resumes_thinking),
        "thinking_budget_tokens": budget,
        "thinking_loop_guard": loop_guard,
    }
    return _thinking_budget_criteria(req_shim, eff, template_info, tokenizer)


def _sample_single_row_lp(
    row_logits: mx.array,
    arm: BranchArmConfig,
    *,
    protected_mask: Optional[mx.array],
    in_reply: bool,
) -> mx.array:
    """Compute filtered float32 log-probs for a single ``(1, V)`` row."""
    src = apply_top_n_sigma(row_logits, arm.top_n_sigma) if arm.top_n_sigma > 0.0 else row_logits
    eff_temp = clamp_temperature(arm.temperature)
    inv_temp = 1.0 / eff_temp
    use_top_p = 0.0 < arm.top_p < 1.0
    use_min_p = arm.min_p > 0.0
    use_top_k = arm.top_k > 0 and arm.top_k < int(src.shape[-1])
    use_xtc = arm.xtc_probability > 0.0 and arm.xtc_threshold <= 0.5 and in_reply

    if use_top_k:
        ids, vals = fused_topk_logprobs(
            src, arm.top_k, normalize=(use_top_p or use_xtc), inv_temp=inv_temp
        )
        if use_top_p:
            probs = mx.exp(vals)
            mass_above = mx.cumsum(probs, axis=-1, inclusive=False)
            num_kept = (mass_above < arm.top_p).sum(axis=-1, keepdims=True).astype(mx.int32)
            cutoff = mx.take_along_axis(vals, mx.maximum(num_kept - 1, 0), axis=-1)
            vals = mx.where(vals < cutoff, -mx.inf, vals)
        if use_min_p:
            min_p_log = mx.log(mx.array(float(arm.min_p), dtype=mx.float32))
            vals = mx.where(vals < vals[..., :1] + min_p_log, -mx.inf, vals)
        if use_xtc:
            vals = apply_ss_xtc_logprobs(
                vals,
                ids,
                xtc_prob=arm.xtc_probability,
                xtc_threshold=arm.xtc_threshold,
                protected_mask=protected_mask,
            )
        out = mx.full(src.shape, -mx.inf, dtype=mx.float32)
        return mx.put_along_axis(out, ids, vals, axis=-1)

    scaled = src.astype(mx.float32)
    if inv_temp != 1.0:
        scaled = mx.where(scaled > -mx.inf, scaled * inv_temp, scaled)
    if use_top_p or use_min_p or use_xtc:
        scaled = _normalize_logprobs_safe(scaled)
    if use_top_p:
        scaled = apply_top_p_dense(scaled, arm.top_p)
    if use_min_p:
        min_p_log = mx.log(mx.array(float(arm.min_p), dtype=mx.float32))
        scaled = mx.where(scaled < mx.max(scaled, axis=-1, keepdims=True) + min_p_log, -mx.inf, scaled)
    if use_xtc:
        scaled = apply_ss_xtc_logprobs(
            scaled,
            None,
            xtc_prob=arm.xtc_probability,
            xtc_threshold=arm.xtc_threshold,
            protected_mask=protected_mask,
        )
    return scaled


def _draw_from_logprobs(row_lp: mx.array, rng: Optional[RequestRNG]) -> mx.array:
    if rng is not None:
        return mx.random.categorical(row_lp, key=rng.next_key()).reshape(())
    return mx.random.categorical(row_lp).reshape(())


def _sample_branch_batch(
    logits: mx.array,
    states: list[_ArmState],
    *,
    protected_mask: Optional[mx.array],
) -> mx.array:
    """Sample one token per active branch row from ``(B_active, V)`` logits."""
    b_active = len(states)
    hist = [s.generated_tokens for s in states]
    rep_pens = [s.cfg.repetition_penalty for s in states]
    pres_pens = [s.cfg.presence_penalty for s in states]
    ctx_sizes = [
        max(1, int(s.cfg.repetition_context_size or DEFAULT_REPETITION_CONTEXT_SIZE))
        for s in states
    ]

    work = logits.astype(mx.float32)
    work = apply_repetition_penalty_batch(work, hist, rep_pens, ctx_sizes)
    work = apply_presence_penalty_batch(work, hist, pres_pens, ctx_sizes)

    n_sigmas = [float(s.cfg.top_n_sigma or 0.0) for s in states]
    has_sigma = any(v > 0.0 for v in n_sigmas)
    in_reply = [
        not bool(s.phase_session is not None and s.phase_session.in_thinking)
        for s in states
    ]

    greedy_mask = [s.cfg.temperature <= 0.0 for s in states]
    non_greedy_idx = [i for i, g in enumerate(greedy_mask) if not g]

    # Fast vectorized path when all non-greedy rows share top_k == 0 or one top_k > 0.
    results: list[Optional[mx.array]] = [None] * b_active
    for i, is_greedy in enumerate(greedy_mask):
        if is_greedy:
            results[i] = mx.argmax(work[i], axis=-1).reshape(())

    if non_greedy_idx:
        ng_states = [states[i] for i in non_greedy_idx]
        ng_k_set = {int(s.cfg.top_k or 0) for s in ng_states}
        vocab = int(work.shape[-1])
        use_vector_dense = len(ng_k_set) == 1 and 0 in ng_k_set
        use_vector_topk = (
            len(ng_k_set) == 1
            and next(iter(ng_k_set)) > 0
            and next(iter(ng_k_set)) < vocab
            and all(s.cfg.top_p >= 1.0 or s.cfg.top_p <= 0.0 for s in ng_states)
            and all(s.cfg.min_p <= 0.0 for s in ng_states)
        )

        if use_vector_dense:
            ng_idx_arr = mx.array(non_greedy_idx, dtype=mx.int32)
            sub = mx.take(work, ng_idx_arr, axis=0) if len(non_greedy_idx) != b_active else work
            if has_sigma:
                sig_arr = mx.array([n_sigmas[i] for i in non_greedy_idx], dtype=mx.float32)
                sub = apply_top_n_sigma(sub, sig_arr)
            inv_arr = mx.array(
                [1.0 / clamp_temperature(s.cfg.temperature) for s in ng_states],
                dtype=mx.float32,
            )[:, None]
            sub = mx.where(sub > -mx.inf, sub * inv_arr, sub)
            sub = _normalize_logprobs_safe(sub)
            top_p_set = {float(s.cfg.top_p) for s in ng_states}
            if any(0.0 < p < 1.0 for p in top_p_set):
                if len(top_p_set) == 1:
                    sub = apply_top_p_dense(sub, next(iter(top_p_set)))
                else:
                    rows_p = [
                        apply_top_p_dense(sub[r : r + 1], float(ng_states[r].cfg.top_p))
                        if 0.0 < ng_states[r].cfg.top_p < 1.0
                        else sub[r : r + 1]
                        for r in range(len(ng_states))
                    ]
                    sub = mx.concatenate(rows_p, axis=0)
            if any(s.cfg.min_p > 0.0 for s in ng_states):
                min_logs = mx.array(
                    [
                        math.log(float(s.cfg.min_p)) if s.cfg.min_p > 0.0 else -1e9
                        for s in ng_states
                    ],
                    dtype=mx.float32,
                )[:, None]
                row_max = mx.max(sub, axis=-1, keepdims=True)
                sub = mx.where(sub < row_max + min_logs, -mx.inf, sub)
            if any(s.cfg.xtc_probability > 0.0 and s.cfg.xtc_threshold <= 0.5 for s in ng_states):
                xtc_p = mx.array([float(s.cfg.xtc_probability) for s in ng_states], dtype=mx.float32)
                xtc_t = mx.array([float(s.cfg.xtc_threshold) for s in ng_states], dtype=mx.float32)
                rmask = mx.array([in_reply[i] for i in non_greedy_idx], dtype=mx.bool_)
                sub = apply_ss_xtc_logprobs(
                    sub,
                    None,
                    xtc_prob=xtc_p,
                    xtc_threshold=xtc_t,
                    protected_mask=protected_mask,
                    reply_row_mask=rmask,
                )
            for r, orig_i in enumerate(non_greedy_idx):
                results[orig_i] = _draw_from_logprobs(sub[r : r + 1], states[orig_i].rng)
        elif use_vector_topk:
            k_val = next(iter(ng_k_set))
            ng_idx_arr = mx.array(non_greedy_idx, dtype=mx.int32)
            sub = mx.take(work, ng_idx_arr, axis=0) if len(non_greedy_idx) != b_active else work
            if has_sigma:
                sig_arr = mx.array([n_sigmas[i] for i in non_greedy_idx], dtype=mx.float32)
                sub = apply_top_n_sigma(sub, sig_arr)
            inv_arr = mx.array(
                [1.0 / clamp_temperature(s.cfg.temperature) for s in ng_states],
                dtype=mx.float32,
            )
            use_xtc = any(
                s.cfg.xtc_probability > 0.0 and s.cfg.xtc_threshold <= 0.5 for s in ng_states
            )
            ids, vals = fused_topk_logprobs(sub, k_val, normalize=use_xtc, inv_temp=inv_arr)
            if use_xtc:
                xtc_p = mx.array([float(s.cfg.xtc_probability) for s in ng_states], dtype=mx.float32)
                xtc_t = mx.array([float(s.cfg.xtc_threshold) for s in ng_states], dtype=mx.float32)
                rmask = mx.array([in_reply[i] for i in non_greedy_idx], dtype=mx.bool_)
                vals = apply_ss_xtc_logprobs(
                    vals,
                    ids,
                    xtc_prob=xtc_p,
                    xtc_threshold=xtc_t,
                    protected_mask=protected_mask,
                    reply_row_mask=rmask,
                )
            for r, orig_i in enumerate(non_greedy_idx):
                local = _draw_from_logprobs(vals[r : r + 1], states[orig_i].rng)
                results[orig_i] = ids[r, local].reshape(())
        else:
            for orig_i in non_greedy_idx:
                row_lp = _sample_single_row_lp(
                    work[orig_i : orig_i + 1],
                    states[orig_i].cfg,
                    protected_mask=protected_mask,
                    in_reply=in_reply[orig_i],
                )
                results[orig_i] = _draw_from_logprobs(row_lp, states[orig_i].rng)

    return mx.stack([tok for tok in results if tok is not None], axis=0).astype(mx.int32)


def _step_detokenizer(state: _ArmState, tok: int) -> str:
    # ``last_segment`` consumes what it returns: read it once per token.
    state.detokenizer.add_token(tok)
    return state.detokenizer.last_segment


def _finalize_detokenizer(state: _ArmState) -> str:
    state.detokenizer.finalize()
    return state.detokenizer.last_segment


def generate_branches(
    *,
    model: Any,
    processor: Any,
    apc_manager: Any,
    input_ids: mx.array,
    raw_inputs: dict[str, Any],
    arms: Sequence[BranchArmConfig],
    detokenizer_factory: Callable[[], Any],
    stop_tokens: Iterable[int] = (),
    embed_extras: Optional[dict[str, Any]] = None,
    abort_event: Any = None,
    context_length: Optional[int] = None,
    prefill_step_size: Optional[int] = None,
    model_id: Optional[str] = None,
    reset_peak: bool = True,
    shared_prefixes: Iterable[list[int]] = (),
    template_info: Any = None,
    resumes_thinking: bool = False,
    continuing: bool = False,
    cache_prompt: Optional[bool] = None,
    shared_prefix_attention: Optional[bool] = None,
) -> Generator[BranchGenerationChunk, None, None]:
    """Run ``B = 2..8`` arms sharing one ``B = 1`` prefill with active-row compaction."""
    from . import thinking_phase as _thinking_phase

    b_count = len(arms)
    if b_count < MIN_BRANCH_BATCH or b_count > MAX_BRANCH_BATCH:
        raise InvalidGenerationRequest(
            f"generate_branches requires {MIN_BRANCH_BATCH}..{MAX_BRANCH_BATCH} arms, got {b_count}."
        )

    n = int(input_ids.size)
    if context_length and n > context_length:
        raise InvalidGenerationRequest(
            f"Prompt is {n} tokens; {model_id or 'this model'} has a context of {context_length} tokens."
        )
    if n == 0:
        raise InvalidGenerationRequest("generate_branches requires a non-empty prompt.")

    lm = model.language_model
    tokenizer = getattr(processor, "tokenizer", processor)
    stop = _collect_stop_tokens(stop_tokens, model, lm)
    if reset_peak:
        mx.reset_peak_memory()
    started = time.perf_counter()

    prompt = PromptPass(
        model=model,
        processor=processor,
        apc_manager=apc_manager,
        input_ids=input_ids,
        raw_inputs=raw_inputs,
        embed_extras=embed_extras,
        shared_prefixes=shared_prefixes,
        cache_prompt=cache_prompt,
        prefill_step_size=prefill_step_size,
        buffer_size=64,
        abort_event=abort_event,
    )
    use_xtc = any(
        a.xtc_probability > 0.0 and a.xtc_threshold <= 0.5 for a in arms
    )
    protected_mask = None
    if use_xtc:
        cfg_obj = getattr(lm, "config", None) or getattr(model, "config", None)
        vocab = getattr(cfg_obj, "vocab_size", None)
        if isinstance(vocab, int) and vocab > 0:
            protected_mask = build_xtc_protected_mask(processor, model, vocab)

    arm_states: list[_ArmState] = []
    for arm in arms:
        rng = RequestRNG(arm.seed) if arm.seed is not None else None
        phase_session = None
        if template_info is not None and (use_xtc or arm.enable_thinking or resumes_thinking):
            phase_session = _thinking_phase.make_phase_session_from_template(
                template_info,
                processor,
                thinking_enabled=bool(arm.enable_thinking or resumes_thinking),
                resumes_thinking=resumes_thinking,
            )
            if phase_session is not None:
                phase_session.finish_prefill()
        budget_crit = _build_arm_budget_criteria(
            arm, tokenizer, template_info, resumes_thinking=resumes_thinking
        )
        arm_states.append(
            _ArmState(
                cfg=arm,
                detokenizer=detokenizer_factory(),
                rng=rng,
                phase_session=phase_session,
                budget_criteria=budget_crit,
            )
        )

    with mx.stream(_generation_stream()):
        prompt.plan_media()
        prompt.restore()
        cached = prompt.cached
        if not cache_layout_supported(prompt.cache):
            raise InvalidGenerationRequest(
                f"Model '{model_id or 'unknown'}' cache layout does not support shared-prefix branching."
            )
        prefill_out = prompt.prefill()
        if prefill_out is None:  # stopped: keep what the prefill finished
            prompt.store_partial()
            prompt.touch_boundaries()
            if prompt.store is not None:
                prompt.store.compact_pending()
            return
        rope_deltas = prompt.rope_deltas
        logits_raw = prefill_out.logits if hasattr(prefill_out, "logits") else prefill_out
        first_logits = logits_raw[:, -1, :] if logits_raw.ndim == 3 else logits_raw
        mx.eval(first_logits, [c.state for c in prompt.cache])
        prompt.store_prompt()
        prompt.touch_boundaries()
        if prompt.store is not None:
            prompt.store.compact_pending()
        prompt.finish()

        prefill_elapsed = max(time.perf_counter() - started, 1e-6)
        prompt_tps = (n - cached) / prefill_elapsed if (n - cached) > 0 else 0.0
        cache_rep = prompt.report()

        # Fork B=1 cache into B active rows and drop donor references.
        use_shared_prefix = (
            True if shared_prefix_attention is None else bool(shared_prefix_attention)
        )
        prompt_cache = fork_cache(
            prompt.cache,
            b_count,
            consume_donor=True,
            shared_prefix=use_shared_prefix,
        )

        decode_start = time.perf_counter()
        active_states: list[_ArmState] = list(arm_states)
        cur_logits = mx.repeat(first_logits, b_count, axis=0)
        mx.eval(cur_logits)

        while active_states:
            if abort_event is not None and abort_event.is_set():
                for st in active_states:
                    tail = _finalize_detokenizer(st)
                    elapsed = max(time.perf_counter() - decode_start, 1e-6)
                    yield BranchGenerationChunk(
                        branch_index=st.cfg.branch_index,
                        text=tail,
                        finish_reason="abort",
                        prompt_tokens=n,
                        generation_tokens=st.emitted_count,
                        prompt_tps=prompt_tps,
                        generation_tps=st.emitted_count / elapsed,
                        peak_memory=mx.get_peak_memory() / 1e9,
                        cache=cache_rep,
                    )
                return

            non_forced_pos = [
                i for i, st in enumerate(active_states) if st.pending_forced is None
            ]
            sampled_map: dict[int, int] = {}
            if non_forced_pos:
                if len(non_forced_pos) == len(active_states):
                    sub_logits = cur_logits
                    sub_states = active_states
                else:
                    nf_idx = mx.array(non_forced_pos, dtype=mx.int32)
                    sub_logits = mx.take(cur_logits, nf_idx, axis=0)
                    sub_states = [active_states[i] for i in non_forced_pos]
                sampled = _sample_branch_batch(
                    sub_logits, sub_states, protected_mask=protected_mask
                )
                mx.eval(sampled)
                for pos_i, tok_v in zip(non_forced_pos, sampled.tolist()):
                    sampled_map[pos_i] = int(tok_v)

            keep_positions: list[int] = []
            next_active: list[_ArmState] = []
            next_input_ids: list[int] = []
            elapsed = max(time.perf_counter() - decode_start, 1e-6)
            peak_gb = mx.get_peak_memory() / 1e9

            for pos_i, st in enumerate(active_states):
                if st.pending_forced is not None:
                    tok = int(st.pending_forced)
                    st.pending_forced = None
                    was_forced = True
                else:
                    tok = sampled_map[pos_i]
                    was_forced = False
                if tok in stop and not was_forced:
                    tail = _finalize_detokenizer(st)
                    st.finished = True
                    st.finish_reason = "stop"
                    loop_broken = getattr(st.budget_criteria, "loop_broken_at", None)
                    yield BranchGenerationChunk(
                        branch_index=st.cfg.branch_index,
                        text=tail,
                        token=tok,
                        finish_reason="stop",
                        prompt_tokens=n,
                        generation_tokens=st.emitted_count,
                        prompt_tps=prompt_tps,
                        generation_tps=st.emitted_count / elapsed,
                        peak_memory=peak_gb,
                        cache=cache_rep,
                        thinking_loop_broken_at=loop_broken,
                    )
                    continue

                forced_after = _apply_forced_budget_check(st.budget_criteria, tok)
                if forced_after is not None and st.pending_forced is None:
                    st.pending_forced = int(forced_after)
                st.generated_tokens.append(tok)
                st.emitted_count += 1
                if st.phase_session is not None:
                    st.phase_session.observe_token(tok)
                hit_stop = tok in stop
                hit_cap = st.emitted_count >= st.cfg.max_tokens
                delta = _step_detokenizer(st, tok)
                if st.emitted_count == 1 and not continuing and delta.startswith(" "):
                    delta = delta.lstrip()
                if hit_stop or hit_cap:
                    delta += _finalize_detokenizer(st)
                    st.finished = True
                    st.finish_reason = "stop" if hit_stop else "length"
                    loop_broken = getattr(st.budget_criteria, "loop_broken_at", None)
                    yield BranchGenerationChunk(
                        branch_index=st.cfg.branch_index,
                        text=delta,
                        token=tok,
                        finish_reason=st.finish_reason,
                        prompt_tokens=n,
                        generation_tokens=st.emitted_count,
                        prompt_tps=prompt_tps,
                        generation_tps=st.emitted_count / elapsed,
                        peak_memory=peak_gb,
                        cache=cache_rep,
                        thinking_loop_broken_at=loop_broken,
                    )
                else:
                    yield BranchGenerationChunk(
                        branch_index=st.cfg.branch_index,
                        text=delta,
                        token=tok,
                        prompt_tokens=n,
                        generation_tokens=st.emitted_count,
                        prompt_tps=prompt_tps,
                        generation_tps=st.emitted_count / elapsed,
                        peak_memory=peak_gb,
                        cache=cache_rep,
                    )
                    keep_positions.append(pos_i)
                    next_active.append(st)
                    next_input_ids.append(tok)

            if not next_active:
                break

            if len(keep_positions) != len(active_states):
                prompt_cache = select_cache_rows(prompt_cache, keep_positions)
            active_states = next_active

            step_ids = mx.array([[t] for t in next_input_ids], dtype=mx.int32)
            fwd_kw: dict[str, Any] = {}
            if rope_deltas is not None:
                fwd_kw["rope_deltas"] = mx.broadcast_to(
                    rope_deltas[:1], (len(active_states), 1)
                )
            step_out = lm(step_ids, cache=prompt_cache, logits_to_keep=1, **fwd_kw)
            step_logits = step_out.logits if hasattr(step_out, "logits") else step_out
            cur_logits = step_logits[:, -1, :] if step_logits.ndim == 3 else step_logits
            mx.async_eval(cur_logits)
    logging.debug(
        "branch_runner finished %d arms (prompt=%d cached=%d)", b_count, n, cached
    )
