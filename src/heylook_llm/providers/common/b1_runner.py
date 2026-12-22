"""Single-row (B=1) MLX execution engine backed by Heylook's CoW prefix cache."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Generator, Iterable, Optional

import mlx.core as mx

from heylook_llm.models._primitives.caches import (
    uniform_cache_offset as _uniform_cache_offset,
)
from heylook_llm.models._primitives.protocol import model_runtime_capabilities

from ..base import GenerationChunk, InvalidGenerationRequest, SpecReport
from .dflash_runtime import (
    DFlashPrefiller,
    DFlashSession,
)
from .prefix_cache import capture_rotating_fallbacks_before_evict
from .prompt_pass import PromptPass, _is_mock_or_none
from .speculative_session import (
    SpeculativeSession,
    StatefulDrafterPrefiller,
    _SessionSamplerProxy,
    is_stateful_drafter,
)

def _generation_stream():
    from .mlx_stream import generation_stream

    return generation_stream


def _resolve_draft_block_size(
    draft_model: Any,
    draft_block_size: Optional[int],
    *,
    default: int = 5,
) -> int:
    """Resolve runtime draft block size matching mlx-vlm's _dflash_block_total.

    Explicit draft_block_size wins; otherwise honor config.runtime_block_size
    (clamped to config.block_size), then draft_model.default_runtime_block_size
    (e.g. 4 on Qwen4ExpMTPDraftModel whose config.block_size is 2), else
    config.block_size (or ``default``).
    """
    if draft_block_size is not None:
        return int(draft_block_size)
    cfg = getattr(draft_model, "config", None)
    configured = int(getattr(cfg, "block_size", default) or default)
    runtime = getattr(cfg, "runtime_block_size", None)
    if runtime is not None:
        return min(configured, max(1, int(runtime)))
    default_runtime = getattr(draft_model, "default_runtime_block_size", None)
    if default_runtime is not None:
        return max(1, int(default_runtime))
    return configured


def _buffer_rotating_size(draft_model: Any, draft_block_size: Optional[int]) -> int:
    if draft_model is None:
        return 256
    cfg = getattr(draft_model, "config", None)
    configured = int(getattr(cfg, "block_size", draft_block_size or 1) or 1)
    requested = _resolve_draft_block_size(draft_model, draft_block_size, default=1)
    raw = max(256, max(configured, requested) * 8)
    aligned = ((raw + 255) // 256) * 256
    return min(512, aligned)


def _should_use_buffered_rotating(lm: Any, *, drafting: bool) -> bool:
    if drafting:
        return True
    return bool(model_runtime_capabilities(lm).prefers_buffered_rotating)


def lookahead_enabled() -> bool:
    """Off switch for launching a decode step before the last token is read."""
    return os.environ.get("HEYLOOK_LOOKAHEAD", "1") != "0"


def _sample_next_token(
    logits: mx.array,
    sampler: Any,
    *,
    greedy: bool,
    active_processors: list,
    context_tokens: list[int],
    position: int,
) -> mx.array:
    if logits.ndim == 1:
        logits = logits[None, :]
    if active_processors:
        ctx_arr = mx.array(context_tokens)
        for proc in active_processors:
            logits = proc(ctx_arr, logits)

    if (
        greedy
        and not active_processors
        and (sampler is None or getattr(sampler, "_heylook_greedy", False))
    ):
        return mx.argmax(logits, axis=-1).reshape(1)

    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if sampler is None:
        return mx.argmax(logprobs, axis=-1).reshape(1)
    sample_target = getattr(sampler, "sample_target", None)
    if callable(sample_target):
        tok = sample_target(logprobs, row_ids=[0], positions=[position])
        return tok.reshape(1)
    return sampler(logprobs).reshape(1)


def _collect_stop_tokens(stop_tokens: Iterable[int], model: Any, lm: Any) -> set[int]:
    """Union caller stop tokens with model/LM config EOS ids (matching BatchGenerator)."""
    out = {int(t) for t in stop_tokens}
    configs = (
        getattr(model, "config", None),
        getattr(lm, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "language_config", None),
    )
    for cfg in configs:
        if cfg is None or _is_mock_or_none(cfg):
            continue
        raw = getattr(cfg, "eos_token_id", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            out.add(int(raw))
        elif isinstance(raw, (list, tuple, set, frozenset)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool):
                    out.add(int(item))
    return out


def _apply_forced_budget_check(criteria: Any, tok: int) -> Optional[int]:
    if criteria is None:
        return None
    criteria(tok)
    pop = getattr(criteria, "pop_forced_token_id", None)
    if callable(pop):
        return pop()
    return None


def _track_end_thinking_criteria(end_crit: Any, tok: int) -> None:
    if end_crit is None:
        return
    observe = getattr(end_crit, "observe_standby_token", None)
    if callable(observe):
        observe(tok)
        return
    if (
        not getattr(end_crit, "in_thinking", False)
        and getattr(end_crit, "thinking_start_token_id", None) is not None
        and tok == end_crit.thinking_start_token_id
    ):
        end_crit.in_thinking = True
    elif (
        getattr(end_crit, "in_thinking", False)
        and tok == getattr(end_crit, "thinking_end_token_id", None)
    ):
        end_crit.in_thinking = False


def generate_b1(
    *,
    model,
    processor,
    apc_manager,
    input_ids: mx.array,
    raw_inputs: dict,
    sampler,
    embed_extras: Optional[dict] = None,
    detokenizer=None,
    processors: list,
    stop_tokens: Iterable[int],
    max_tokens: int,
    greedy: bool = False,
    abort_event=None,
    continuing: bool = False,
    context_length: Optional[int] = None,
    prefill_step_size: Optional[int] = None,
    model_id: Optional[str] = None,
    reset_peak: bool = True,
    thinking_budget=None,
    end_thinking_criteria=None,
    shared_prefixes: Iterable[list[int]] = (),
    draft=None,
    draft_block_size: Optional[int] = None,
    draft_max_context: Optional[int] = None,
    layer_contrast: Optional[float] = None,
    template_info: Any = None,
    thinking_enabled: Optional[bool] = None,
    resumes_thinking: bool = False,
    post_tool_response: bool = False,
    cache_prompt: Optional[bool] = None,
) -> Generator[GenerationChunk, None, None]:
    """Single-row MLX generation path using zero-copy CoW prefix reuse."""
    from . import layer_cd as _layer_cd
    from . import thinking_phase as _thinking_phase
    from . import vlm_engine as _ve
    from .generation_core import generated_only

    n = int(input_ids.shape[-1])
    if context_length and n > context_length:
        raise InvalidGenerationRequest(
            f"Prompt is {n} tokens; {model_id or 'this model'} has a "
            f"context of {context_length} tokens. Shorten the conversation or the "
            f"system prompt."
        )

    lm = model.language_model
    phase_session: Any = None
    decode_lm = _layer_cd.wrap_language_model(
        lm,
        strength=layer_contrast,
        processor=processor,
        in_thinking_fn=lambda: bool(
            phase_session is not None
            and phase_session.in_thinking
            and (
                thinking_budget is None
                or bool(getattr(thinking_budget, "in_thinking", True))
            )
        ),
    )
    stop = _collect_stop_tokens(stop_tokens, model, lm)
    if reset_peak:
        mx.reset_peak_memory()
    started = time.perf_counter()

    active = generated_only(processors) or []
    drafting = False
    draft_blocked: Optional[str] = None
    if draft is not None:
        blocker_info = _ve.drafting_blocker_info(
            active,
            draft_kind=draft[1],
            prompt_tokens=n,
            draft_max_context=draft_max_context,
            layer_contrast=layer_contrast,
            b1_dflash_penalties=True,
            pipeline_parallel=bool(
                getattr(getattr(model, "_pipeline_assignment", None), "world_size", 1) > 1
            ),
        )
        if blocker_info is None:
            drafting = True
        else:
            draft_blocked, blocker = blocker_info
            logging.debug(f"{model_id}: not drafting this request: {blocker}")

    raw_procs: list[Any] = []
    mtp_gen_tokens: Optional[list[int]] = None
    eff_greedy = greedy
    if drafting and active:
        mtp_gen_tokens = []
        raw_procs = [getattr(p, "_heylook_raw_processor", p) for p in active]
        eff_greedy = False

    detok = detokenizer
    if detok is None:
        from heylook_llm.models._primitives.detokenizer import (
            NaiveStreamingDetokenizer,
        )

        tok = getattr(processor, "tokenizer", processor)
        detok = NaiveStreamingDetokenizer(tok)

    use_buf_rot = _should_use_buffered_rotating(lm, drafting=drafting)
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
        buffer_size=(
            _buffer_rotating_size(draft[0] if drafting else None, draft_block_size)
            if use_buf_rot
            else None
        ),
        abort_event=abort_event,
    )
    prompt_list = prompt.tokens
    b1_cache = prompt.store
    aborted = False
    finish = None
    generated = 0
    accepted = 0
    drafted = 0
    spec_rounds = 0
    spec_block_size: Optional[int] = None
    spec_round_emitted = 0
    spec_full_rounds = 0
    spec_hit_cap_rounds = 0
    accept_hist: dict[int, int] = {}
    prompt_cache: list[Any] = []
    cache_tokens = list(prompt_list)
    cache_aligned = True
    pregen_fallbacks: dict[int, Any] = {}
    has_uncaptured_rotating = False
    spec_session: Optional[Any] = None

    phase_criteria = thinking_budget or end_thinking_criteria
    usable_phase_criteria = (
        phase_criteria
        if (phase_criteria is not None and not getattr(phase_criteria, "disabled", False))
        else None
    )
    if (
        (layer_contrast is not None and float(layer_contrast) > 0.0)
        or bool(getattr(sampler, "_heylook_uses_xtc", False))
    ):
        if usable_phase_criteria is not None:
            phase_session = _thinking_phase.make_phase_session(usable_phase_criteria)
        elif template_info is not None:
            tok = getattr(processor, "tokenizer", processor)
            phase_session = _thinking_phase.make_phase_session_from_template(
                template_info,
                tok,
                thinking_enabled=bool(thinking_enabled or resumes_thinking),
                continuing=continuing,
                resumes_thinking=resumes_thinking,
                post_tool_response=post_tool_response,
            )
    decoding_rep = _ve.build_decoding_report(
        model=model,
        layer_contrast=layer_contrast,
        draft_blocked=draft_blocked,
        thinking_loop_guard=getattr(thinking_budget, "loop_guard", None),
    )
    try:
        with mx.stream(_generation_stream()):
            prompt.plan_media()
            if max_tokens <= 0 and prompt.already_stored():
                yield GenerationChunk(
                    text="",
                    token=None,
                    finish_reason="length",
                    prompt_tokens=n,
                    generation_tokens=0,
                    prompt_tps=0.0,
                    generation_tps=0.0,
                    peak_memory=mx.get_peak_memory() / 1e9,
                    cache=prompt.stored_report(),
                    decoding=decoding_rep,
                )
                return
            prompt.restore()
            prompt_cache = prompt.cache
            cached = prompt.cached
            has_uncaptured_rotating = b1_cache is not None and not prompt.has_recurrent

            spec_prefill_kw: dict[str, Any] = {}
            if drafting:
                from heylook_llm.models._primitives.speculative_ops import (
                    speculative_hidden_state,
                    speculative_prefill_kwargs,
                )

                spec_prefill_kw = speculative_prefill_kwargs(draft[1], draft[0])

            def _make_drafter(p: PromptPass) -> Any:
                if draft[1] == "dflash":
                    return DFlashPrefiller(
                        model,
                        draft[0],
                        cached_len=p.cached,
                        restored_drafter_layers=p.restored_drafter_layers,
                    )
                if not is_stateful_drafter(draft[0]):
                    return None
                return StatefulDrafterPrefiller(
                    model,
                    draft[0],
                    token_dtype=input_ids.dtype,
                    greedy=eff_greedy,
                    proxy_sampler=_SessionSamplerProxy(sampler, greedy=eff_greedy),
                    cached_len=p.cached,
                    restored_drafter_layers=p.restored_drafter_layers,
                    restored_last_hidden=p.restored_drafter_last_hidden,
                )

            prefill_out = prompt.prefill(
                draft=draft if drafting else None,
                make_drafter=_make_drafter if drafting else None,
                final_lm=decode_lm,
                final_kwargs=spec_prefill_kw,
            )
            if prefill_out is None:
                aborted = True
                return
            rope_deltas = prompt.rope_deltas
            drafter_state = prompt.drafter.eval_extras() if prompt.drafter is not None else []
            if max_tokens <= 0:
                mx.eval([c.state for c in prompt_cache], *drafter_state)
                first_tok = None
            else:
                raw_logits = (
                    prefill_out.logits if hasattr(prefill_out, "logits") else prefill_out
                )
                logits = raw_logits[:, -1, :]
                use_xtc_phase = phase_session is not None and bool(
                    getattr(sampler, "_heylook_uses_xtc", False)
                )
                if use_xtc_phase:
                    sampler._heylook_reply_row_mask = mx.array(
                        [[not phase_session.in_thinking]], dtype=mx.bool_
                    )
                try:
                    first_y = _sample_next_token(
                        logits,
                        sampler,
                        greedy=eff_greedy,
                        active_processors=[] if drafting else active,
                        context_tokens=prompt_list,
                        position=0,
                    )
                    mx.eval(first_y, [c.state for c in prompt_cache], *drafter_state)
                finally:
                    if use_xtc_phase:
                        sampler._heylook_reply_row_mask = None
                first_tok = int(first_y.item())
                if phase_session is not None:
                    phase_session.finish_prefill(first_tok)

            if prompt.has_recurrent:
                prompt.store_prompt()
            prefill_done_at = time.perf_counter()
            prompt.finish()
            cache_rep = prompt.report()

            def _emit_chunk(
                tok: Optional[int],
                *,
                is_last: bool,
                is_first: bool,
                fin: Optional[str],
                include_spec: bool = False,
            ) -> GenerationChunk:
                nonlocal generated
                text = ""
                if tok is not None:
                    generated += 1
                    detok.add_token(tok)
                    text = detok.last_segment
                if is_last and fin is not None:
                    detok.finalize()
                    text += detok.last_segment
                now = time.perf_counter()
                chunk = GenerationChunk(
                    text=text,
                    token=tok,
                    finish_reason=fin if is_last else None,
                    prompt_tokens=n,
                    generation_tokens=generated,
                    prompt_tps=(n - cached) / max(prefill_done_at - started, 1e-9),
                    generation_tps=(
                        generated / max(now - prefill_done_at, 1e-9) if generated else 0.0
                    ),
                    peak_memory=mx.get_peak_memory() / 1e9,
                )
                if drafting and ((is_last and fin is not None) or include_spec):
                    decode_elapsed = max(now - prefill_done_at, 1e-9)
                    chunk.spec = SpecReport(
                        accepted=accepted,
                        drafted=drafted or None,
                        emitted=generated,
                        rounds=spec_rounds or None,
                        accept_hist=(
                            tuple(sorted(accept_hist.items())) if accept_hist else None
                        ),
                        block_size=spec_block_size,
                        round_emitted=spec_round_emitted if spec_rounds else None,
                        full_rounds=spec_full_rounds if spec_rounds else None,
                        hit_cap_rounds=spec_hit_cap_rounds if spec_rounds else None,
                        rounds_per_second=(
                            spec_rounds / decode_elapsed if spec_rounds else None
                        ),
                    )
                if is_first:
                    if not continuing and chunk.text.startswith(" "):
                        chunk.text = chunk.text.lstrip()
                    chunk.cache = cache_rep
                    chunk.decoding = decoding_rep
                if is_last and fin is not None:
                    final_dec = _ve.finalize_decoding_report(decoding_rep, thinking_budget)
                    if final_dec is not None and final_dec is not decoding_rep:
                        chunk.decoding = final_dec
                return chunk

            # Handle zero-token cap and first token (never emit a stop token as text).
            if max_tokens <= 0:
                finish = "length"
                yield _emit_chunk(None, is_last=True, is_first=True, fin="length")
                return

            if first_tok in stop:
                finish = "stop"
                yield _emit_chunk(None, is_last=True, is_first=True, fin="stop")
                return

            if max_tokens == 1:
                finish = "length"
                if mtp_gen_tokens is not None:
                    mtp_gen_tokens.append(first_tok)
                yield _emit_chunk(first_tok, is_last=True, is_first=True, fin="length")
                return

            if mtp_gen_tokens is not None:
                mtp_gen_tokens.append(first_tok)
            if thinking_budget is not None:
                if drafting:
                    thinking_budget(first_tok)
                    pending_forced = None
                else:
                    pending_forced = _apply_forced_budget_check(thinking_budget, first_tok)
            else:
                pending_forced = None
                if end_thinking_criteria is not None:
                    _track_end_thinking_criteria(end_thinking_criteria, first_tok)
            yield _emit_chunk(first_tok, is_last=False, is_first=True, fin=None)

            pop_end_reasoning = getattr(abort_event, "pop_end_reasoning", None)

            if not drafting:
                fwd_kw = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
                active_budget = thinking_budget
                use_xtc_phase = phase_session is not None and bool(
                    getattr(sampler, "_heylook_uses_xtc", False)
                )
                # Penalties built by samplers.py are array math over the
                # reply's own tokens, so they can take one not yet read.
                array_procs = all(getattr(p, "_heylook_mtp_safe", False) for p in active)
                look_ahead = (
                    lookahead_enabled()
                    and array_procs
                    and not use_xtc_phase
                    and decode_lm is lm
                    and not prompt.has_recurrent
                )
                rng = getattr(sampler, "_heylook_rng", None)
                rng_mark = 0

                def _feed(prev: Any, position: int, *, sample: bool = True) -> Optional[mx.array]:
                    """Run ``prev`` (an int, or a sampled token not read yet)
                    and return the token after it, launched but not awaited."""
                    nonlocal has_uncaptured_rotating, rng_mark
                    if has_uncaptured_rotating:
                        has_uncaptured_rotating = capture_rotating_fallbacks_before_evict(
                            prompt_cache,
                            target_len=n,
                            incoming=1,
                            captured=pregen_fallbacks,
                        )
                    prev = (
                        prev.astype(input_ids.dtype)
                        if isinstance(prev, mx.array)
                        else mx.array([prev], dtype=input_ids.dtype)
                    )
                    out = decode_lm(prev.reshape(1, 1), cache=prompt_cache, **fwd_kw)
                    if not sample:
                        mx.async_eval([c.state for c in prompt_cache])
                        return None
                    logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :]
                    if active and array_procs:
                        reply = mx.concatenate(
                            [mx.array(reply_tokens, dtype=input_ids.dtype), prev]
                        )
                        for proc in active:
                            logits = getattr(proc, "_heylook_raw_processor", proc)(reply, logits)
                    if use_xtc_phase:
                        sampler._heylook_reply_row_mask = mx.array(
                            [[not phase_session.in_thinking]], dtype=mx.bool_
                        )
                    rng_mark = rng.mark() if rng is not None else 0
                    try:
                        y = _sample_next_token(
                            logits,
                            sampler,
                            greedy=eff_greedy,
                            active_processors=[] if array_procs else active,
                            context_tokens=cache_tokens,
                            position=position,
                        )
                        mx.async_eval(y)
                    finally:
                        if use_xtc_phase:
                            sampler._heylook_reply_row_mask = None
                    return y

                # ``cur`` is the next token to emit. With look-ahead the step
                # after it is launched before ``cur`` is read, so the GPU never
                # waits for Python; the price is that a stop token has already
                # been run, and is stored with the reply it closes.
                reply_tokens: list[int] = []
                cache_tokens.append(first_tok)
                cur: Any = _feed(first_tok, generated, sample=pending_forced is None)
                reply_tokens.append(first_tok)
                while generated < max_tokens:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        return
                    if pop_end_reasoning is not None and pop_end_reasoning():
                        crit = active_budget or end_thinking_criteria
                        if (
                            crit is not None
                            and getattr(crit, "in_thinking", False)
                            and not getattr(crit, "budget_exceeded", False)
                        ):
                            active_budget = crit
                            if hasattr(crit, "force_close"):
                                forced_tok = crit.force_close()
                                if pending_forced is None and forced_tok is not None:
                                    pending_forced = int(forced_tok)
                            else:
                                crit.thinking_budget = 0
                                crit.budget_exceeded = True
                                seq = getattr(crit, "_forced_sequence", None) or []
                                idx = int(getattr(crit, "_forced_index", 0) or 0)
                                if pending_forced is None and idx < len(seq):
                                    pending_forced = int(seq[idx])
                                    crit._forced_index = idx + 1
                    if pending_forced is not None:
                        if cur is not None and rng is not None:
                            rng.rewind(rng_mark)  # the draw it replaces never happened
                        cur, pending_forced = int(pending_forced), None

                    is_last = generated + 1 >= max_tokens
                    ahead = (
                        _feed(cur, generated + 1) if (look_ahead and not is_last) else None
                    )
                    tok = int(cur.item()) if isinstance(cur, mx.array) else int(cur)
                    if ahead is not None:
                        cache_tokens.append(tok)

                    if tok in stop:
                        finish = "stop"
                        yield _emit_chunk(None, is_last=True, is_first=False, fin="stop")
                        return

                    if active_budget is not None:
                        forced_after = _apply_forced_budget_check(active_budget, tok)
                        if forced_after is not None:
                            pending_forced = forced_after
                    elif end_thinking_criteria is not None:
                        _track_end_thinking_criteria(end_thinking_criteria, tok)
                    if phase_session is not None:
                        phase_session.observe_token(tok)

                    if is_last:
                        finish = "length"
                    yield _emit_chunk(
                        tok,
                        is_last=is_last,
                        is_first=False,
                        fin="length" if is_last else None,
                    )
                    if is_last:
                        return
                    if generated % 256 == 0:
                        mx.eval([c.state for c in prompt_cache])
                    if ahead is None:
                        if abort_event is not None and abort_event.is_set():
                            aborted = True
                            return
                        cache_tokens.append(tok)
                        ahead = _feed(tok, generated, sample=pending_forced is None)
                    reply_tokens.append(tok)
                    cur = ahead
            else:
                block_size = _resolve_draft_block_size(
                    draft[0], draft_block_size, default=5
                )
                spec_block_size = block_size
                if draft[1] == "dflash":
                    spec_session = DFlashSession(
                        model,
                        draft[0],
                        prompt_cache,
                        first_tok,
                        block_size,
                        sampler,
                        input_ids.dtype,
                        eff_greedy,
                        rope_deltas=rope_deltas,
                        penalty_processors=raw_procs if active else None,
                        gen_history=mtp_gen_tokens,
                        prefiller=prompt.drafter,
                        phase_session=phase_session,
                    )
                else:
                    spec_session = SpeculativeSession(
                        model,
                        draft[0],
                        prompt_cache,
                        speculative_hidden_state(draft[1], prefill_out),
                        first_tok,
                        block_size,
                        sampler,
                        input_ids.dtype,
                        eff_greedy,
                        shared_kv_states=getattr(prefill_out, "shared_kv_states", None),
                        prompt_tokens=input_ids,
                        rope_deltas=rope_deltas,
                        penalty_processors=raw_procs if active else None,
                        gen_history=mtp_gen_tokens,
                        prefiller=prompt.drafter,
                        phase_session=phase_session,
                    )
                active_crit = thinking_budget

                while generated < max_tokens:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        return
                    if pop_end_reasoning is not None and pop_end_reasoning():
                        crit = active_crit or end_thinking_criteria
                        if (
                            crit is not None
                            and getattr(crit, "in_thinking", False)
                            and not getattr(crit, "budget_exceeded", False)
                        ):
                            crit.thinking_budget = 0
                            crit.budget_exceeded = True
                            active_crit = crit

                    if has_uncaptured_rotating:
                        has_uncaptured_rotating = capture_rotating_fallbacks_before_evict(
                            prompt_cache,
                            target_len=n,
                            incoming=block_size + 1,
                            captured=pregen_fallbacks,
                        )
                    step_res = spec_session.step(
                        max_tokens - generated,
                        generated,
                        stop_tokens=stop,
                        thinking_budget_criteria=active_crit,
                    )
                    accepted += step_res.accepted_count
                    step_drafted = int(getattr(step_res, "drafted_count", 0) or 0)
                    drafted += step_drafted
                    spec_rounds += 1
                    spec_round_emitted += len(step_res.emitted_tokens)
                    if block_size > 1 and step_drafted == block_size - 1:
                        spec_full_rounds += 1
                        if step_res.accepted_count == step_drafted:
                            spec_hit_cap_rounds += 1
                    accept_hist[step_res.accepted_count] = (
                        accept_hist.get(step_res.accepted_count, 0) + 1
                    )

                    if step_res.committed_tokens and (
                        len(cache_tokens) + len(step_res.committed_tokens)
                        == spec_session.position
                    ):
                        cache_tokens.extend(step_res.committed_tokens)
                    else:
                        cache_aligned = False

                    toks = step_res.emitted_tokens
                    round_finish = step_res.finish_reason
                    if mtp_gen_tokens is not None and toks:
                        mtp_gen_tokens.extend(toks)
                    if active_crit is None and end_thinking_criteria is not None:
                        for tok in toks:
                            _track_end_thinking_criteria(end_thinking_criteria, tok)
                    if phase_session is not None and toks:
                        phase_session.observe_tokens(toks)

                    steps: list[Optional[int]] = toks if toks else [None]
                    for idx, step_tok in enumerate(steps):
                        is_last_in_round = idx == len(steps) - 1
                        is_final = is_last_in_round and round_finish is not None
                        if is_final:
                            finish = round_finish
                        yield _emit_chunk(
                            step_tok,
                            is_last=is_final,
                            is_first=False,
                            fin=round_finish if is_final else None,
                            include_spec=is_last_in_round,
                        )
                        if is_final:
                            return
    finally:
        if b1_cache is not None:
            prompt.touch_boundaries()
            with mx.stream(_generation_stream()):
                drafter_post_kw = (
                    spec_session.drafter_cache_for_store(len(cache_tokens))
                    if spec_session is not None
                    else {}
                )
                dflash_prompt_kw: dict[str, Any] = {}
                if isinstance(prompt.drafter, DFlashPrefiller):
                    dflash_prompt_kw = (
                        spec_session.drafter_cache_for_store(n)
                        if spec_session is not None
                        else prompt.drafter.cache_snapshot_args()
                    )
                post_eval_extras: list[Any] = []
                eval_drafter_cache = (
                    drafter_post_kw.get("drafter_cache")
                    or dflash_prompt_kw.get("drafter_cache")
                )
                if eval_drafter_cache:
                    post_eval_extras.extend(c.state for c in eval_drafter_cache)
                if drafter_post_kw.get("drafter_last_hidden") is not None:
                    post_eval_extras.append(drafter_post_kw["drafter_last_hidden"])

                full_salt = prompt.full_salt
                prompt.store_partial()
                if not prompt.has_recurrent and prompt_cache:
                    cur_off = _uniform_cache_offset(prompt_cache)
                    if cur_off is not None and cur_off >= n:
                        mx.eval([c.state for c in prompt_cache], *post_eval_extras)
                        will_store_postgen = (
                            not aborted
                            and generated > 0
                            and finish in ("stop", "length")
                            and cache_aligned
                            and len(cache_tokens) > n
                            and cur_off == len(cache_tokens)
                        )
                        b1_cache.store(
                            prompt_list,
                            prompt_cache,
                            extra_hash=full_salt,
                            trim_tail=0,
                            cache_trim_tail=cur_off - n,
                            rope_deltas=rope_deltas,
                            layer_fallbacks=pregen_fallbacks,
                            allow_kv_compact=not will_store_postgen,
                            **dflash_prompt_kw,
                        )
                        if will_store_postgen:
                            stored_postgen = b1_cache.store(
                                cache_tokens,
                                prompt_cache,
                                extra_hash=full_salt,
                                trim_tail=0,
                                cache_trim_tail=0,
                                rope_deltas=rope_deltas,
                                **drafter_post_kw,
                            )
                            if not stored_postgen:
                                b1_cache.rearm_compaction(
                                    prompt_list,
                                    extra_hash=full_salt,
                                )
                    pregen_fallbacks.clear()
                elif (
                    not aborted
                    and generated > 0
                    and finish in ("stop", "length")
                    and cache_aligned
                    and len(cache_tokens) > n
                    and _uniform_cache_offset(prompt_cache) == len(cache_tokens)
                ):
                    mx.eval([c.state for c in prompt_cache], *post_eval_extras)
                    b1_cache.store(
                        cache_tokens,
                        prompt_cache,
                        extra_hash=full_salt,
                        trim_tail=0,
                        rope_deltas=rope_deltas,
                        **drafter_post_kw,
                    )
                b1_cache.compact_pending()
        if aborted:
            try:
                mx.synchronize(_generation_stream())
            except Exception:
                logging.debug("b1_runner: aborted stream synchronize skipped", exc_info=True)
