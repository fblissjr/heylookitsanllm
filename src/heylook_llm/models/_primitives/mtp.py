"""Shared autoregressive MTP draft model base for ``B=1`` speculative decoding.

Zero ``mlx_vlm`` or ``providers/`` imports. Natively captures non-greedy draft
distributions (dense or sparse duck-typed ``SparseDraftProbs``) so native MTP
drafters never require runtime dynamic subclassing via ``bind_mtp_drafter``.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn


def _is_sparse_q(obj: Any) -> bool:
    return (
        hasattr(obj, "indices")
        and hasattr(obj, "probs")
        and hasattr(obj, "vocab_size")
    )


def _stack_captured_q(q_rows: list[Any]) -> Optional[Any]:
    if not q_rows:
        return None
    if all(_is_sparse_q(r) for r in q_rows):
        vocab = int(q_rows[0].vocab_size)
        if any(int(r.vocab_size) != vocab for r in q_rows):
            return None
        indices = mx.concatenate([r.indices for r in q_rows], axis=0)
        probs = mx.concatenate([r.probs for r in q_rows], axis=0)
        mx.async_eval(indices, probs)
        return type(q_rows[0])(indices=indices, probs=probs, vocab_size=vocab)
    if any(_is_sparse_q(r) for r in q_rows):
        return None
    q_mat = mx.concatenate(q_rows, axis=0)
    mx.async_eval(q_mat)
    return q_mat


def _run_with_q_capture(sampler: Any, fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, Optional[list[Any]]]:
    if isinstance(getattr(sampler, "_heylook_captured_q", None), list):
        return fn(*args, **kwargs), None
    buf: list[Any] = []
    sampler._heylook_captured_q = buf
    try:
        out = fn(*args, **kwargs)
    finally:
        sampler._heylook_captured_q = None
    return out, buf


class AutoregressiveMTPDraftModel(nn.Module):
    is_native_drafter = True
    is_stateful_mtp = True
    supports_greedy_draft_argmax = True
    prefer_requested_block_size = True
    requires_uniform_batch_acceptance = True
    _heylook_mtp_drafter = True

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self._input_embed: Any = None
        self._lm_head_fn: Any = None
        self._cache: list[Any] = []
        self._seed_token: Any = None
        self._seed_hidden: Any = None
        self._heylook_seed_q: Any = None
        self._next_position: Any = 0
        self._round_appended = 0
        self._draft_round = 0
        self.accept_lens: list[int] = []
        self.draft_lens: list[int] = []

    def bind(self, target_model: Any) -> "AutoregressiveMTPDraftModel":
        inner = None
        if hasattr(target_model, "embed_tokens"):
            inner = target_model
        elif hasattr(target_model, "model") and hasattr(
            target_model.model, "embed_tokens"
        ):
            inner = target_model.model
        elif (
            hasattr(target_model, "language_model")
            and hasattr(target_model.language_model, "model")
            and hasattr(target_model.language_model.model, "embed_tokens")
        ):
            inner = target_model.language_model.model
        if inner is None:
            raise AttributeError(
                f"Cannot find embed_tokens in {type(target_model).__name__}"
            )
        self._input_embed = inner.embed_tokens
        lm = getattr(target_model, "language_model", target_model)
        self._lm_head_fn = (
            getattr(target_model, "lm_head", None)
            or getattr(lm, "lm_head", None)
            or self._input_embed.as_linear
        )
        return self

    def make_cache(self) -> list[Any]:
        raise NotImplementedError

    @property
    def draft_cache(self) -> list[Any]:
        return self._cache

    def restore_draft_cache(
        self, layers: Optional[list[Any]], position: int
    ) -> bool:
        pos = int(position)
        if layers is None:
            if pos <= 0:
                self._next_position = 0
                return True
            return False
        if (
            pos >= 0
            and len(layers) == len(self._cache)
            and len(layers) > 0
            and int(getattr(layers[0], "offset", -1)) == pos
        ):
            self._cache = layers
            self._next_position = pos
            return True
        return False

    def prefill_chunk(
        self, tokens: mx.array, hidden: mx.array, token_dtype: mx.Dtype
    ) -> tuple[mx.array, mx.array]:
        return self._forward_tokens(tokens, hidden, token_dtype)

    def seed_from_first_token(
        self,
        first_token: int,
        prev_hidden: mx.array,
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
    ) -> None:
        first_arr = mx.array([[int(first_token)]], dtype=token_dtype)
        out = self._forward_tokens(first_arr, prev_hidden, token_dtype)
        logits_hidden, pre_hc_hidden = out[0], out[1]
        capture_q = not greedy and callable(
            getattr(sampler, "_heylook_spec_probs", None)
        )
        if capture_q:
            _, buf = _run_with_q_capture(
                sampler,
                self._set_seed_from_hidden,
                logits_hidden[:, -1:, :],
                sampler,
                greedy,
            )
            if buf is not None:
                self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
        else:
            self._heylook_seed_q = None
            self._set_seed_from_hidden(logits_hidden[:, -1:, :], sampler, greedy)
        self._seed_hidden = pre_hc_hidden[:, -1:, ...]

    def clear_round_state(self) -> None:
        self._round_appended = 0
        self._heylook_seed_q = None
        self._seed_token = None
        self._seed_hidden = None

    def snapshot_cache_state(
        self, pending_prev_hidden: Optional[mx.array]
    ) -> dict[str, Any]:
        if pending_prev_hidden is None or not self._cache:
            return {}
        offsets = [getattr(c, "offset", None) for c in self._cache]
        if any(not isinstance(o, int) or o <= 0 for o in offsets) or len(set(offsets)) != 1:
            return {}
        return {
            "drafter_cache": self._cache,
            "drafter_target_len": int(offsets[0]),
            "drafter_last_hidden": pending_prev_hidden,
        }

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: list[Any],
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        raise NotImplementedError

    def reset(self, target_model: Any) -> list[Any]:
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        self._draft_round = 0
        self._cache = self.make_cache()
        self._seed_token = None
        self._seed_hidden = None
        self._heylook_seed_q = None
        self._next_position = 0
        self._round_appended = 0
        return self._cache

    def abort_draft_round(self) -> None:
        if self._round_appended > 0:
            for cache in self._cache:
                trim = getattr(cache, "trim", None)
                if callable(trim):
                    trim(self._round_appended)
            self._next_position -= self._round_appended
            self._round_appended = 0
        self._seed_token = None
        self._seed_hidden = None
        self._heylook_seed_q = None

    def draft_eval_state(self) -> list[Any]:
        state: list[Any] = [self._seed_token, self._seed_hidden]
        for cache in self._cache:
            state.append(cache.state)
        return state

    def set_shared_kv(
        self,
        shared_kv_states: dict[str, Any],
        kv_offset: Any,
        position: Any = None,
        kv_valid_len: Any = None,
        left_padding: Any = None,
    ) -> None:
        del shared_kv_states, left_padding, position
        if kv_valid_len is None:
            kv_valid_len = kv_offset
        if not self._cache or self._cache[0].offset == 0:
            self._next_position = kv_valid_len

    def _position_ids(self, length: int = 1) -> mx.array:
        start = self._next_position
        pos = mx.arange(length, dtype=mx.int32)
        if isinstance(start, int):
            return (pos + start)[None, :]
        if isinstance(start, mx.array):
            return start.astype(mx.int32)[:, None] + pos[None, :]
        return mx.array(start, dtype=mx.int32)[:, None] + pos[None, :]

    def _forward_tokens(
        self,
        tokens: mx.array,
        hidden: mx.array,
        token_dtype: mx.Dtype,
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        token_embed = self._input_embed(tokens.astype(token_dtype))
        logits_hidden, pre_hc_hidden = self._forward_hidden(
            token_embed,
            hidden[:, : tokens.shape[1], ...],
            tokens,
            self._cache,
            **kwargs,
        )
        self._next_position += int(tokens.shape[1])
        return logits_hidden, pre_hc_hidden

    def _set_seed_from_hidden(
        self, hidden: mx.array, sampler: Any, greedy: bool
    ) -> None:
        logits = self._lm_head_fn(hidden)
        self._seed_token = mx.argmax(logits, axis=-1) if greedy else sampler(logits)
        self._seed_hidden = hidden

    def _prefill_impl(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token: Any,
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
    ) -> None:
        if input_ids.shape[1] == 0:
            return
        if isinstance(bonus_token, int):
            bonus = mx.array([[bonus_token]], dtype=token_dtype)
        else:
            bonus = bonus_token[:, None].astype(token_dtype)
        shifted = mx.concatenate([input_ids[:, 1:].astype(token_dtype), bonus], axis=1)
        self._next_position = 0
        logits_hidden, pre_hc_hidden = self._forward_tokens(
            shifted,
            hidden[:, : shifted.shape[1], ...],
            token_dtype,
        )
        self._set_seed_from_hidden(logits_hidden[:, -1:, :], sampler, greedy)
        self._seed_hidden = pre_hc_hidden[:, -1:, ...]

    def prefill_from_target_hidden(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token: Any,
        sampler: Any,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        eff_greedy = bool(greedy or getattr(sampler, "_heylook_greedy", False))
        if (
            not eff_greedy
            and getattr(input_ids, "shape", (0,))[0] == 1
            and callable(getattr(sampler, "_heylook_spec_probs", None))
        ):
            _, buf = _run_with_q_capture(
                sampler,
                self._prefill_impl,
                input_ids,
                hidden,
                bonus_token,
                sampler,
                token_dtype,
                eff_greedy,
            )
            if buf is not None:
                self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
            return
        if not isinstance(getattr(sampler, "_heylook_captured_q", None), list):
            self._heylook_seed_q = None
        self._prefill_impl(
            input_ids, hidden, bonus_token, sampler, token_dtype, eff_greedy
        )

    def _prepare_verified_cache(
        self, verify_hidden: Any, draft_tokens: Any, accepted: int, token_dtype: Any
    ) -> int:
        del verify_hidden, draft_tokens, token_dtype
        keep_appended = min(int(accepted), self._round_appended)
        trim = self._round_appended - keep_appended
        if trim > 0:
            for cache in self._cache:
                cache.trim(trim)
            self._next_position -= trim
        return keep_appended

    def _accept_impl(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: list[int],
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
    ) -> None:
        keep_appended = self._prepare_verified_cache(
            verify_hidden, draft_tokens, int(accepted), token_dtype
        )
        token_chunks = []
        hidden_chunks = []
        for draft_idx in range(keep_appended, int(accepted)):
            token_chunks.append(draft_tokens[:, draft_idx : draft_idx + 1])
            hidden_chunks.append(verify_hidden[:, draft_idx : draft_idx + 1, ...])
        if new_tokens:
            token_chunks.append(mx.array([[int(new_tokens[-1])]], dtype=token_dtype))
            hidden_chunks.append(
                verify_hidden[:, int(accepted) : int(accepted) + 1, ...]
            )
        if token_chunks:
            tokens = mx.concatenate(token_chunks, axis=1).astype(token_dtype)
            hiddens = mx.concatenate(hidden_chunks, axis=1)
            logits_hidden, pre_hc_hidden = self._forward_tokens(
                tokens, hiddens, token_dtype
            )
            self._set_seed_from_hidden(logits_hidden[:, -1:, :], sampler, greedy)
            self._seed_hidden = pre_hc_hidden[:, -1:, ...]
        self._round_appended = 0

    def accept_verified_tokens(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: list[int],
        sampler: Any,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        eff_greedy = bool(greedy or getattr(sampler, "_heylook_greedy", False))
        if (
            not eff_greedy
            and getattr(verify_hidden, "shape", (0,))[0] == 1
            and callable(getattr(sampler, "_heylook_spec_probs", None))
        ):
            _, buf = _run_with_q_capture(
                sampler,
                self._accept_impl,
                verify_hidden,
                draft_tokens,
                accepted,
                new_tokens,
                sampler,
                token_dtype,
                eff_greedy,
            )
            if buf is not None:
                self._heylook_seed_q = buf[-1] if len(buf) == 1 else None
            return
        if not isinstance(getattr(sampler, "_heylook_captured_q", None), list):
            self._heylook_seed_q = None
        self._accept_impl(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            sampler,
            token_dtype,
            eff_greedy,
        )

    def accept_verified_tokens_batch(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: list[int],
        new_tokens: list[list[int]],
        sampler: Any,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        self.accept_verified_tokens(
            verify_hidden,
            draft_tokens,
            int(accepted[0]),
            new_tokens[0],
            sampler,
            token_dtype,
            greedy,
        )

    def _draft_block_impl(
        self,
        last_bonus: Any,
        hidden: mx.array,
        block_size: int,
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
    ) -> mx.array:
        if isinstance(last_bonus, int):
            tok = mx.array([[last_bonus]], dtype=token_dtype)
        else:
            tok = last_bonus[:, None].astype(token_dtype)
        h_prev = hidden
        tokens: list[mx.array] = []
        self._round_appended = 0
        if self._seed_token is not None and self._seed_hidden is not None:
            tok = self._seed_token.astype(token_dtype)
            h_prev = self._seed_hidden
            tokens.append(tok)
            self._seed_token = None
            self._seed_hidden = None
        while len(tokens) < block_size - 1:
            logits_hidden, h_prev = self._forward_tokens(tok, h_prev, token_dtype)
            self._round_appended += 1
            logits = self._lm_head_fn(logits_hidden)
            tok = mx.argmax(logits, axis=-1) if greedy else sampler(logits)
            tokens.append(tok)
        self._draft_round += 1
        return mx.concatenate(tokens, axis=1)

    def draft_block(
        self,
        last_bonus: Any,
        hidden: mx.array,
        cache: Any,
        block_size: int,
        sampler: Any,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> mx.array:
        del cache
        if self._input_embed is None or self._lm_head_fn is None:
            raise RuntimeError("bind(target_model) must be called before draft_block().")
        if hasattr(sampler, "_heylook_pending_draft"):
            sampler._heylook_pending_draft = None

        eff_greedy = bool(greedy or getattr(sampler, "_heylook_greedy", False))
        spec_probs = (
            None if eff_greedy else getattr(sampler, "_heylook_spec_probs", None)
        )
        had_seed = self._seed_token is not None and self._seed_hidden is not None
        seed_q = self._heylook_seed_q
        self._heylook_seed_q = None

        if (
            not callable(spec_probs)
            or getattr(hidden, "shape", (0,))[0] != 1
            or int(block_size) <= 1
        ):
            return self._draft_block_impl(
                last_bonus, hidden, block_size, sampler, token_dtype, eff_greedy
            )

        out_toks, buf = _run_with_q_capture(
            sampler,
            self._draft_block_impl,
            last_bonus,
            hidden,
            block_size,
            sampler,
            token_dtype,
            eff_greedy,
        )
        if buf is None:
            return out_toks
        q_rows = ([seed_q] + buf) if (had_seed and seed_q is not None) else ([] if had_seed else buf)
        if (
            getattr(out_toks, "ndim", 0) == 2
            and int(out_toks.shape[0]) == 1
            and len(q_rows) == int(out_toks.shape[1])
            and int(out_toks.shape[1]) > 0
        ):
            q_mat = _stack_captured_q(q_rows)
            if q_mat is not None:
                sampler._heylook_pending_draft = (out_toks, q_mat)
        return out_toks


__all__ = ["AutoregressiveMTPDraftModel"]
