"""Heylook-owned load-time drafter customizations over mlx-vlm.

Heylook owns these shims locally alongside upstream pins rather than
waiting on upstream merges or maintaining a fork. Each shim:

- checks the target method or symbol signature before binding, logging and
  standing down cleanly if an upstream bump changes the surface or adopts an
  equivalent native symbol;
- wraps upstream and falls through to it for every unmatched shape or condition;
- binds at model/drafter load time via dynamic per-instance subclasses that
  survive ``copy.copy``.
"""

import inspect
import logging

_MTP_DRAFTER_CLASSES: dict[type, type] = {}


def _method_accepts_greedy(cls: type, method_name: str) -> bool:
    fn = getattr(cls, method_name, None)
    if not callable(fn):
        return False
    try:
        return "greedy" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _with_effective_greedy(
    args: tuple,
    kwargs: dict,
    sampler,
    greedy_pos_index: int,
    accepts_greedy: bool,
):
    has_pos = len(args) > greedy_pos_index
    arg_greedy = bool(args[greedy_pos_index]) if has_pos else bool(kwargs.get("greedy", False))
    eff_greedy = bool(arg_greedy or getattr(sampler, "_heylook_greedy", False))
    if eff_greedy:
        if has_pos:
            args = (*args[:greedy_pos_index], True, *args[greedy_pos_index + 1 :])
        elif accepts_greedy:
            kwargs["greedy"] = True
    return eff_greedy, args, kwargs


def _run_with_q_capture(sampler, fn, *args, **kwargs):
    if isinstance(getattr(sampler, "_heylook_captured_q", None), list):
        return fn(*args, **kwargs), None
    buf = []
    sampler._heylook_captured_q = buf
    try:
        out = fn(*args, **kwargs)
    finally:
        sampler._heylook_captured_q = None
    return out, buf


def bind_mtp_drafter(drafter) -> bool:
    """Bind cross-family non-greedy distribution capture onto an MTP drafter.

    Gemma 4 assistant drafters are handled by ``gemma4_runtime.bind_gemma4_drafter``;
    this dynamic per-instance subclass handles every other ``mtp`` drafter (such
    as Qwen 3.5/3.8, ERNIE, GLM, Inkling) so single-row speculative rounds run
    Leviathan rejection sampling via ``sampler._heylook_pending_draft``.
    Survives ``copy.copy(draft)``.
    """
    if drafter is None or "unittest.mock" in type(drafter).__module__:
        return False
    if ".gemma4_assistant." in type(drafter).__module__:
        return False
    if getattr(drafter, "_heylook_mtp_drafter", False):
        return True

    base_cls = type(drafter)
    draft_fn = getattr(base_cls, "draft_block", None)
    reset_fn = getattr(base_cls, "reset", None)
    if not (callable(draft_fn) and callable(reset_fn)):
        return False
    try:
        params = tuple(inspect.signature(draft_fn).parameters)
    except (TypeError, ValueError):
        return False
    if params[:6] != (
        "self",
        "last_bonus",
        "hidden",
        "cache",
        "block_size",
        "sampler",
    ):
        logging.warning(
            "mtp drafter distribution capture stood down: unexpected draft_block signature"
        )
        return False

    sub_cls = _MTP_DRAFTER_CLASSES.get(base_cls)
    if sub_cls is None:
        has_prefill = callable(getattr(base_cls, "prefill_from_target_hidden", None))
        has_accept = callable(getattr(base_cls, "accept_verified_tokens", None))
        has_accept_batch = callable(getattr(base_cls, "accept_verified_tokens_batch", None))
        has_abort = callable(getattr(base_cls, "abort_draft_round", None))

        prefill_greedy = _method_accepts_greedy(base_cls, "prefill_from_target_hidden")
        accept_greedy = _method_accepts_greedy(base_cls, "accept_verified_tokens")
        accept_batch_greedy = _method_accepts_greedy(base_cls, "accept_verified_tokens_batch")
        draft_greedy = _method_accepts_greedy(base_cls, "draft_block")

        attrs: dict = {}

        def reset(self, *args, **kwargs):
            self._heylook_seed_q = None
            return base_cls.reset(self, *args, **kwargs)

        attrs["reset"] = reset

        if has_abort:

            def abort_draft_round(self, *args, **kwargs):
                self._heylook_seed_q = None
                return base_cls.abort_draft_round(self, *args, **kwargs)

            attrs["abort_draft_round"] = abort_draft_round

        if has_prefill:

            def prefill_from_target_hidden(
                self, input_ids, hidden, bonus_token, sampler, *args, **kwargs
            ):
                eff_greedy, args, kwargs = _with_effective_greedy(
                    args, kwargs, sampler, 1, prefill_greedy
                )
                if (
                    not eff_greedy
                    and getattr(hidden, "shape", (0,))[0] == 1
                    and callable(getattr(sampler, "_heylook_spec_probs", None))
                ):
                    out, buf = _run_with_q_capture(
                        sampler,
                        base_cls.prefill_from_target_hidden,
                        self,
                        input_ids,
                        hidden,
                        bonus_token,
                        sampler,
                        *args,
                        **kwargs,
                    )
                    if buf is not None:
                        self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
                    return out
                if not isinstance(getattr(sampler, "_heylook_captured_q", None), list):
                    self._heylook_seed_q = None
                return base_cls.prefill_from_target_hidden(
                    self, input_ids, hidden, bonus_token, sampler, *args, **kwargs
                )

            attrs["prefill_from_target_hidden"] = prefill_from_target_hidden

        if has_accept:

            def accept_verified_tokens(
                self, verify_hidden, draft_tokens, accepted, new_tokens, sampler, *args, **kwargs
            ):
                eff_greedy, args, kwargs = _with_effective_greedy(
                    args, kwargs, sampler, 1, accept_greedy
                )
                if (
                    not eff_greedy
                    and getattr(verify_hidden, "shape", (0,))[0] == 1
                    and callable(getattr(sampler, "_heylook_spec_probs", None))
                ):
                    out, buf = _run_with_q_capture(
                        sampler,
                        base_cls.accept_verified_tokens,
                        self,
                        verify_hidden,
                        draft_tokens,
                        accepted,
                        new_tokens,
                        sampler,
                        *args,
                        **kwargs,
                    )
                    if buf is not None:
                        self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
                    return out
                if not isinstance(getattr(sampler, "_heylook_captured_q", None), list):
                    self._heylook_seed_q = None
                return base_cls.accept_verified_tokens(
                    self, verify_hidden, draft_tokens, accepted, new_tokens, sampler, *args, **kwargs
                )

            attrs["accept_verified_tokens"] = accept_verified_tokens

        if has_accept_batch:

            def accept_verified_tokens_batch(
                self, verify_hidden, draft_tokens, accepted, new_tokens, sampler, *args, **kwargs
            ):
                eff_greedy, args, kwargs = _with_effective_greedy(
                    args, kwargs, sampler, 1, accept_batch_greedy
                )
                if (
                    not eff_greedy
                    and len(accepted) == 1
                    and callable(getattr(sampler, "_heylook_spec_probs", None))
                ):
                    out, buf = _run_with_q_capture(
                        sampler,
                        base_cls.accept_verified_tokens_batch,
                        self,
                        verify_hidden,
                        draft_tokens,
                        accepted,
                        new_tokens,
                        sampler,
                        *args,
                        **kwargs,
                    )
                    if buf is not None:
                        self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
                    return out
                if not isinstance(getattr(sampler, "_heylook_captured_q", None), list):
                    self._heylook_seed_q = None
                return base_cls.accept_verified_tokens_batch(
                    self, verify_hidden, draft_tokens, accepted, new_tokens, sampler, *args, **kwargs
                )

            attrs["accept_verified_tokens_batch"] = accept_verified_tokens_batch

        def draft_block(
            self, last_bonus, hidden, cache, block_size, sampler, *args, **kwargs
        ):
            if hasattr(sampler, "_heylook_pending_draft"):
                sampler._heylook_pending_draft = None
            eff_greedy, args, kwargs = _with_effective_greedy(
                args, kwargs, sampler, 1, draft_greedy
            )
            spec_probs = (
                None if eff_greedy else getattr(sampler, "_heylook_spec_probs", None)
            )
            had_seed = (
                getattr(self, "_seed_token", None) is not None
                and getattr(self, "_seed_hidden", None) is not None
            )
            seed_q = getattr(self, "_heylook_seed_q", None)
            self._heylook_seed_q = None
            if (
                not callable(spec_probs)
                or getattr(hidden, "shape", (0,))[0] != 1
                or int(block_size) <= 1
            ):
                return base_cls.draft_block(
                    self, last_bonus, hidden, cache, block_size, sampler, *args, **kwargs
                )

            out_toks, buf = _run_with_q_capture(
                sampler,
                base_cls.draft_block,
                self,
                last_bonus,
                hidden,
                cache,
                block_size,
                sampler,
                *args,
                **kwargs,
            )
            if buf is None:
                return out_toks
            if had_seed:
                q_rows = ([seed_q] + buf) if seed_q is not None else []
            else:
                q_rows = buf
            if (
                getattr(out_toks, "ndim", 0) == 2
                and int(out_toks.shape[0]) == 1
                and len(q_rows) == int(out_toks.shape[1])
                and int(out_toks.shape[1]) > 0
            ):
                from .samplers import stack_captured_q

                q_mat = stack_captured_q(q_rows)
                if q_mat is not None:
                    sampler._heylook_pending_draft = (out_toks, q_mat)
            return out_toks

        attrs["draft_block"] = draft_block
        sub_cls = type(base_cls.__name__, (base_cls,), attrs)
        sub_cls.__qualname__ = base_cls.__qualname__
        sub_cls.__module__ = base_cls.__module__
        _MTP_DRAFTER_CLASSES[base_cls] = sub_cls

    drafter.__class__ = sub_cls
    drafter._heylook_seed_q = None
    drafter._heylook_mtp_drafter = True
    return True
