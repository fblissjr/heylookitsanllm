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

# mlx-vlm#2899 / #2911: a Qwen4-MoE target (``qwen4_moe``, text
# ``qwen4_moe_text``) ships the Qwen4-Exp MTP head, and the two config classes
# parse its text config identically, but upstream registers the splitter and
# accepts the target only under the ``qwen4_exp`` spellings. So a head split
# with ``split_mtp --model-type qwen4_exp`` loads and is then refused, and a
# bundled head is never found. The carry has two additive halves, and both go
# quiet on their own once upstream lands either PR: the registry entries are
# written only where absent, and the target check only retries a refusal
# upstream itself raised. Drafted greedy output was compared against undrafted
# on the 35B before this was written; whether drafting is FASTER on a model
# with this few active parameters is a separate question for scripts/perf_ab.py.
PATCH_QWEN4_MOE_MTP = "mlx-vlm#2899"
QWEN4_MOE_MTP_ALIASES = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
}
QWEN4_MTP_DRAFTER_MODULE = ".qwen4_exp_mtp."
VALIDATE_TARGET_PARAMS = ("self", "target_model")
_QWEN4_MOE_TARGET_CLASSES: dict[type, type] = {}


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


def install_qwen4_moe_mtp_splitters() -> bool:
    """Let mlx-vlm find the MTP head bundled in a Qwen4-MoE checkpoint.

    Points each Qwen4-MoE ``model_type`` at the splitter upstream registers for
    its ``qwen4_exp`` spelling. Additive and idempotent: an entry upstream
    already has is left alone, so this is a no-op once mlx-vlm#2899 or #2911
    ships. True when it added an entry on this call.
    """
    try:
        from mlx_vlm.speculative.drafters import mtp_split
    except Exception:  # noqa: BLE001 - mlx-vlm absent or mocked
        return False
    registry = getattr(mtp_split, "MTP_SPLITTERS", None)
    if not isinstance(registry, dict):
        return False
    added = False
    for moe_type, exp_type in QWEN4_MOE_MTP_ALIASES.items():
        entry = registry.get(exp_type)
        if moe_type in registry or not isinstance(entry, str):
            continue
        registry[moe_type] = entry
        added = True
    return added


class _AliasedTargetArgs:
    """A target's config that answers ``model_type`` with its Qwen4-Exp alias
    and everything else from the real config."""

    __slots__ = ("_args", "_alias")

    def __init__(self, args, alias: str):
        self._args = args
        self._alias = alias

    def __getattr__(self, name):
        if name == "model_type":
            return self._alias
        return getattr(self._args, name)


class _AliasedTarget:
    __slots__ = ("args",)

    def __init__(self, args):
        self.args = args


def bind_qwen4_moe_mtp_target(drafter) -> bool:
    """Let a Qwen4-Exp MTP drafter accept a Qwen4-MoE target.

    mlx-vlm validates the pairing again inside every generation, so the fix
    has to live on the drafter: a dynamic per-instance subclass, like
    ``bind_mtp_drafter``, that survives ``copy.copy``. It calls upstream's
    check first and acts only when upstream refuses a Qwen4-MoE target, by
    repeating the same check with that target's ``model_type`` read as its
    ``qwen4_exp`` alias. Every other condition upstream checks (``hc_count``)
    still decides, and once upstream accepts the target the retry never runs.
    """
    if drafter is None or "unittest.mock" in type(drafter).__module__:
        return False
    if QWEN4_MTP_DRAFTER_MODULE not in type(drafter).__module__:
        return False
    if getattr(drafter, "_heylook_qwen4_moe_target", False):
        return True

    base_cls = type(drafter)
    validate_fn = getattr(base_cls, "validate_target_compatibility", None)
    try:
        params = tuple(inspect.signature(validate_fn).parameters) if callable(validate_fn) else ()
    except (TypeError, ValueError):
        params = ()
    if params != VALIDATE_TARGET_PARAMS:
        logging.warning(
            "qwen4_moe MTP target carry stood down: unexpected "
            "validate_target_compatibility signature"
        )
        return False

    sub_cls = _QWEN4_MOE_TARGET_CLASSES.get(base_cls)
    if sub_cls is None:

        def validate_target_compatibility(self, target_model) -> None:
            try:
                return validate_fn(self, target_model)
            except ValueError:
                target = getattr(target_model, "language_model", target_model)
                args = getattr(target, "args", None)
                alias = QWEN4_MOE_MTP_ALIASES.get(getattr(args, "model_type", None))
                if alias is None:
                    raise
            return validate_fn(self, _AliasedTarget(_AliasedTargetArgs(args, alias)))

        sub_cls = type(
            base_cls.__name__,
            (base_cls,),
            {"validate_target_compatibility": validate_target_compatibility},
        )
        sub_cls.__qualname__ = base_cls.__qualname__
        sub_cls.__module__ = base_cls.__module__
        _QWEN4_MOE_TARGET_CLASSES[base_cls] = sub_cls

    drafter.__class__ = sub_cls
    drafter._heylook_qwen4_moe_target = True
    return True
