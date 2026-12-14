"""Signature-guarded MLX runtime overlays for Parakeet-TDT STT and Qwen3-TTS.

Bound inside the isolated ``audio_worker`` subprocess right after ``stt_load`` /
``tts_load`` so we unlock Day-1 TTFA / RTF / RSS improvements without forking
``mlx-audio``. Every overlay checks expected model attributes/shapes first and
stands down with a warning if an upstream ``mlx-audio`` update drifts.

Keep MLX imports lazy inside functions so Metal-free callers (unit tests,
route imports, OpenAPI generation) can import this module without touching GPU.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
import time
import types
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

_MLX_WORKER_CONFIGURED = False


def configure_audio_worker_mlx() -> None:
    """Configure a bounded Metal allocator cache once per audio worker process.

    Prevents per-request ``mx.clear_cache()`` thrashing while keeping the
    worker's buffer pool capped well below the host working set.
    """
    global _MLX_WORKER_CONFIGURED
    if _MLX_WORKER_CONFIGURED:
        return
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            working_set = int(mx.device_info().get("max_recommended_working_set_size", 0) or 0)
            if working_set > 0:
                limit = min(4 * 1024**3, max(512 * 1024**2, working_set // 8))
                mx.set_cache_limit(limit)
                logger.info(
                    "[AUDIO-RUNTIME] Set Metal cache limit to %.0f MB",
                    limit / (1024 * 1024),
                )
        _MLX_WORKER_CONFIGURED = True
    except Exception:
        logger.debug("[AUDIO-RUNTIME] Metal cache limit setup skipped", exc_info=True)


@contextmanager
def suppress_per_call_clear_cache() -> Iterator[None]:
    """Suppress ``mx.clear_cache()`` inside hot inference calls under ``_infer_lock``.

    ``mlx-audio`` calls ``mx.clear_cache()`` at the end of every TTS clause,
    flushing the Metal buffer pool back to the OS on every sentence. Because
    ``audio_worker`` runs in its own isolated child process and serializes
    inference under ``_infer_lock``, temporarily stubbing ``mx.clear_cache``
    during ``generate()`` eliminates buffer-pool thrash while leaving
    ``unload_model()``'s explicit ``mx.clear_cache()`` intact.
    """
    try:
        import mlx.core as mx
    except Exception:
        yield
        return

    real_clear = getattr(mx, "clear_cache", None)
    if not callable(real_clear):
        yield
        return

    mx.clear_cache = lambda: None  # type: ignore[assignment]
    try:
        yield
    finally:
        mx.clear_cache = real_clear  # type: ignore[assignment]


@contextmanager
def scoped_mlx_seed(seed: Optional[int]) -> Iterator[None]:
    """Temporarily seed MLX's thread-local RNG and restore its exact key on exit.

    Used only for the stock ``model.generate(...)`` fallback when a request sets
    ``seed`` without the Qwen3-TTS stateless overlay. The overlay paths use
    per-request ``RequestRNG`` keys and never touch ``mx.random.state``.
    """
    if seed is None:
        yield
        return
    try:
        import mlx.core as mx
    except Exception:
        yield
        return

    prev_u64: Optional[int] = None
    try:
        prev_key = mx.random.state[0]
        mx.eval(prev_key)
        prev_u64 = (int(prev_key[0].item()) << 32) | int(prev_key[1].item())
    except Exception:
        prev_u64 = None

    mx.random.seed(int(seed))
    try:
        yield
    finally:
        if prev_u64 is not None:
            mx.random.seed(prev_u64)


# ---------------------------------------------------------------------------
# Parakeet-TDT-0.6B-v3 Overlays (BatchNorm fold + BF16 cast + fast TDT decode)
# ---------------------------------------------------------------------------

def fold_conformer_batchnorm(model: Any) -> int:
    """Fold Conformer ``BatchNorm`` layers into preceding ``depthwise_conv``."""
    import mlx.core as mx
    import mlx.nn as nn

    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if not isinstance(layers, (list, tuple)):
        return 0

    folded = 0
    for block in layers:
        conv = getattr(block, "conv", None)
        if conv is None:
            continue
        bn = getattr(conv, "batch_norm", None)
        dw = getattr(conv, "depthwise_conv", None)
        if not isinstance(bn, nn.BatchNorm) or not isinstance(dw, nn.Conv1d):
            continue
        if not hasattr(bn, "running_mean") or not hasattr(bn, "running_var"):
            continue
        w = getattr(dw, "weight", None)
        if not isinstance(w, mx.array) or w.ndim != 3:
            continue
        channels = int(w.shape[0])
        rm = bn.running_mean.astype(mx.float32)
        rv = bn.running_var.astype(mx.float32)
        if rm.shape != (channels,) or rv.shape != (channels,):
            continue

        bn_w = bn.weight.astype(mx.float32) if getattr(bn, "weight", None) is not None else mx.ones((channels,), dtype=mx.float32)
        bn_b = bn.bias.astype(mx.float32) if getattr(bn, "bias", None) is not None else mx.zeros((channels,), dtype=mx.float32)
        eps = float(getattr(bn, "eps", 1e-5))
        scale = bn_w / mx.sqrt(rv + eps)

        new_w = (w.astype(mx.float32) * scale[:, None, None]).astype(w.dtype)
        dw_b = getattr(dw, "bias", None)
        if isinstance(dw_b, mx.array):
            new_b = ((dw_b.astype(mx.float32) - rm) * scale + bn_b).astype(dw_b.dtype)
        else:
            new_b = (-rm * scale + bn_b).astype(w.dtype)

        dw.weight = new_w
        dw.bias = new_b
        conv.batch_norm = nn.Identity()
        folded += 1

    if folded:
        mx.eval(model.parameters())
    return folded


def cast_model_bfloat16(model: Any) -> bool:
    """Cast all floating-point parameters in ``model`` to ``mx.bfloat16``."""
    import mlx.core as mx
    from mlx.utils import tree_map

    def _to_bf16(x: Any) -> Any:
        if isinstance(x, mx.array) and mx.issubdtype(x.dtype, mx.floating) and x.dtype != mx.bfloat16:
            return x.astype(mx.bfloat16)
        return x

    model.update(tree_map(_to_bf16, model.parameters()))
    mx.eval(model.parameters())
    return True


def bind_parakeet_runtime(model: Any) -> dict[str, Any]:
    """Bind BF16 + BatchNorm folding + blank-cached TDT decode on ``ParakeetTDT``.

    Stands down cleanly with a warning if the model is not a matching
    ``ParakeetTDT`` instance.
    """
    required = (
        "encoder",
        "decoder",
        "joint",
        "blank_id",
        "durations",
        "encoder_config",
        "preprocessor_config",
        "vocabulary",
    )
    if type(model).__name__ != "ParakeetTDT" or not all(hasattr(model, a) for a in required):
        logger.debug(
            "[AUDIO-RUNTIME] Parakeet overlay skipped for %s",
            type(model).__name__,
        )
        return {"applied": False, "reason": "model_type_mismatch"}

    try:
        import mlx.core as mx
        from mlx_audio.stt.models.parakeet import parakeet as parakeet_mod
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Parakeet overlay unavailable: %s", exc)
        return {"applied": False, "reason": str(exc)}

    bn_folded = 0
    try:
        bn_folded = fold_conformer_batchnorm(model)
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Parakeet BatchNorm fold skipped: %s", exc)

    bf16_ok = False
    try:
        bf16_ok = cast_model_bfloat16(model)
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Parakeet BF16 cast skipped: %s", exc)

    tdt_fast = False
    try:
        dec_pred = model.decoder.prediction
        joint = model.joint
        if (
            isinstance(dec_pred, dict)
            and "embed" in dec_pred
            and "dec_rnn" in dec_pred
            and hasattr(joint, "enc")
            and hasattr(joint, "pred")
            and hasattr(joint, "joint_net")
        ):
            def _pred_step(
                current_token: Any,
                hidden: Any,
                cell: Any,
                enc_dtype: Any,
            ) -> tuple[Any, Any, Any]:
                embedded = dec_pred["embed"](current_token)
                blank_mask = mx.expand_dims(current_token == model.blank_id, axis=-1)
                embedded = mx.where(blank_mask, mx.zeros_like(embedded), embedded)
                dec_out, (h_out, c_out) = dec_pred["dec_rnn"](embedded, (hidden, cell))
                dec_out = dec_out.astype(enc_dtype)
                h_out = h_out.astype(enc_dtype)
                c_out = c_out.astype(enc_dtype)
                pred_proj = joint.pred(dec_out)
                return pred_proj, h_out, c_out

            def _joint_step(enc_proj_t: Any, pred_proj: Any) -> tuple[Any, Any]:
                x = mx.expand_dims(enc_proj_t, 2) + mx.expand_dims(pred_proj, 1)
                for layer in joint.joint_net:
                    x = layer(x)
                pred_token = mx.argmax(x[0, 0, :, : model.blank_id + 1]).astype(mx.int32)
                decision = mx.argmax(x[0, 0, :, model.blank_id + 1 :]).astype(mx.int32)
                return pred_token, decision

            compiled_joint = mx.compile(_joint_step)

            def _fast_decode(self: Any, mel: Any) -> list[Any]:
                batch_size: int = mel.shape[0]
                if len(mel.shape) == 2:
                    batch_size = 1
                    mel = mx.expand_dims(mel, 0)

                batch_features, lengths = self.encoder(mel)
                # Pre-project all encoder frames once in a single batched GEMM.
                batch_enc_proj = self.joint.enc(batch_features)
                mx.eval(batch_enc_proj, lengths)

                enc_dtype = batch_features.dtype
                subsampling = self.encoder_config.subsampling_factor
                sr = self.preprocessor_config.sample_rate
                hop = self.preprocessor_config.hop_length
                time_scale = subsampling / sr * hop

                results = []
                for b in range(batch_size):
                    enc_proj = batch_enc_proj[b : b + 1]
                    max_length = int(lengths[b])

                    last_token = self.blank_id
                    hypothesis = []
                    t_idx = 0
                    new_symbols = 0
                    decoder_hidden = self._make_initial_decoder_state(1, enc_dtype)

                    # Compute initial predictor projection ONCE; only re-run LSTM
                    # when a non-blank token is emitted (blank frames reuse it).
                    cur_tok = mx.array([[last_token]], dtype=mx.int32)
                    pred_proj, next_h, next_c = _pred_step(
                        cur_tok, decoder_hidden[0], decoder_hidden[1], enc_dtype
                    )
                    mx.eval(pred_proj, next_h, next_c)

                    while t_idx < max_length:
                        enc_proj_t = enc_proj[:, t_idx : t_idx + 1]
                        pred_token, decision = compiled_joint(enc_proj_t, pred_proj)
                        mx.eval(pred_token, decision)

                        pred_token_i = int(pred_token)
                        decision_i = int(decision)
                        duration_i = self.durations[decision_i]

                        if pred_token_i != self.blank_id:
                            last_token = pred_token_i
                            decoder_hidden = (next_h, next_c)
                            if not parakeet_mod.tokenizer.is_special_token(
                                last_token, self.vocabulary
                            ):
                                hypothesis.append(
                                    parakeet_mod.AlignedToken(
                                        last_token,
                                        start=t_idx * time_scale,
                                        duration=duration_i * time_scale,
                                        text=parakeet_mod.tokenizer.decode(
                                            [last_token], self.vocabulary
                                        ),
                                    )
                                )
                            cur_tok = mx.array([[last_token]], dtype=mx.int32)
                            pred_proj, next_h, next_c = _pred_step(
                                cur_tok, decoder_hidden[0], decoder_hidden[1], enc_dtype
                            )
                            mx.eval(pred_proj, next_h, next_c)

                        t_idx += duration_i
                        new_symbols += 1

                        if duration_i != 0:
                            new_symbols = 0
                        elif self.max_symbols is not None and self.max_symbols <= new_symbols:
                            t_idx += 1
                            new_symbols = 0

                    results.append(
                        parakeet_mod.sentences_to_result(
                            parakeet_mod.tokens_to_sentences(hypothesis)
                        )
                    )
                return results

            model.decode = types.MethodType(_fast_decode, model)
            tdt_fast = True
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Parakeet fast TDT decode skipped: %s", exc)

    info = {
        "applied": bool(bf16_ok or bn_folded or tdt_fast),
        "bf16": bf16_ok,
        "bn_folded": bn_folded,
        "tdt_fast_decode": tdt_fast,
    }
    model._heylook_audio_runtime = info
    logger.info("[AUDIO-RUNTIME] Parakeet overlay bound: %s", info)
    return info


# ---------------------------------------------------------------------------
# Qwen3-TTS Overlays (PreparedVoiceCache + primed vocoder + eager chunk-1)
# ---------------------------------------------------------------------------

def make_voice_cache_key(
    *,
    ref_audio_path: Optional[str],
    ref_audio_sha256: Optional[str],
    ref_text: Optional[str],
) -> Optional[tuple[Any, ...]]:
    """Build a stable cache key for a server-side file or inline voice clip."""
    norm_text = ref_text or ""
    if ref_audio_path:
        try:
            st = os.stat(ref_audio_path)
            return ("file", os.path.abspath(ref_audio_path), st.st_mtime_ns, st.st_size, norm_text)
        except OSError:
            return ("file", os.path.abspath(ref_audio_path), 0, 0, norm_text)
    if ref_audio_sha256:
        return ("sha256", ref_audio_sha256, norm_text)
    return None


def make_speaker_embed_key(
    *,
    ref_audio_path: Optional[str],
    ref_audio_sha256: Optional[str],
) -> Optional[tuple[Any, ...]]:
    """Build a transcript-independent cache key for an x-vector speaker embedding."""
    if ref_audio_path:
        try:
            st = os.stat(ref_audio_path)
            return ("file", os.path.abspath(ref_audio_path), st.st_mtime_ns, st.st_size)
        except OSError:
            return ("file", os.path.abspath(ref_audio_path), 0, 0)
    if ref_audio_sha256:
        return ("sha256", ref_audio_sha256)
    return None


class PreparedVoiceCache:
    """Bounded LRU cache holding pre-computed voice-cloning tensors & vocoder state."""

    def __init__(self, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> Optional[dict[str, Any]]:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return entry
        self.misses += 1
        return None

    def put(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def invalidate_path(self, ref_audio_path: str) -> int:
        """Evict all cached entries associated with ``ref_audio_path``."""
        target = os.path.abspath(ref_audio_path)
        removed = 0
        for key in list(self._entries.keys()):
            if len(key) >= 2 and key[0] == "file" and key[1] == target:
                self._entries.pop(key, None)
                removed += 1
        return removed

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def snapshot_decoder_streaming_state(decoder: Any) -> dict[str, Any]:
    """Capture an immutable snapshot of ``speech_tokenizer.decoder`` streaming state."""
    import mlx.core as mx

    kv_layers: list[dict[str, Any]] = []
    t_cache = getattr(decoder, "_transformer_cache", None)
    if isinstance(t_cache, (list, tuple)):
        for c in t_cache:
            k = getattr(c, "keys", None)
            v = getattr(c, "values", None)
            if k is not None and v is not None:
                k_copy = mx.array(k)
                v_copy = mx.array(v)
                mx.eval(k_copy, v_copy)
            else:
                k_copy, v_copy = None, None
            kv_layers.append({
                "keys": k_copy,
                "values": v_copy,
                "offset": int(getattr(c, "offset", 0)),
                "idx": int(getattr(c, "_idx", 0)),
                "max_size": int(getattr(c, "max_size", 0)),
                "keep": int(getattr(c, "keep", 0)),
            })

    buffers: list[tuple[Any, str, Any]] = []
    for _, mod in decoder.named_modules():
        for attr in ("_buffer", "_overflow"):
            if hasattr(mod, attr):
                val = getattr(mod, attr)
                if isinstance(val, mx.array):
                    mx.eval(val)
                buffers.append((mod, attr, val))

    return {"kv_layers": kv_layers, "buffers": buffers}


def restore_decoder_streaming_state(decoder: Any, snapshot: dict[str, Any]) -> None:
    """Restore ``speech_tokenizer.decoder`` from a ``snapshot_decoder_streaming_state`` dict."""
    import mlx.core as mx

    decoder.reset_streaming_state()
    kv_layers = snapshot.get("kv_layers") or []
    if kv_layers:
        fresh_caches = decoder.pre_transformer.make_cache()
        for c, layer_snap in zip(fresh_caches, kv_layers):
            k = layer_snap["keys"]
            v = layer_snap["values"]
            c.keys = mx.array(k) if k is not None else None
            c.values = mx.array(v) if v is not None else None
            c.offset = layer_snap["offset"]
            if hasattr(c, "_idx"):
                c._idx = layer_snap["idx"]
        decoder._transformer_cache = fresh_caches

    for mod, attr, val in snapshot.get("buffers") or ():
        setattr(mod, attr, val)


class TalkerPrefixCache:
    """Bounded LRU cache of Qwen3-TTS Talker KV prefix states.

    Keyed by ``(mode, speaker, language, instruct)`` so repeated clauses in a
    multi-clause reply and recurring character moods skip re-prefilling the
    static ``instruct`` + role + codec prefix on every request.
    """

    def __init__(self, max_entries: int = 96) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> Optional[dict[str, Any]]:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return entry
        self.misses += 1
        return None

    def put(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def invalidate_path(self, ref_audio_path: str) -> int:
        """Evict any cached Talker prefix states derived from ``ref_audio_path``."""
        target = os.path.abspath(ref_audio_path)
        removed = 0
        for key, val in list(self._entries.items()):
            if isinstance(val, dict) and val.get("ref_audio_path") == target:
                self._entries.pop(key, None)
                removed += 1
        return removed

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def make_talker_prefix_key(
    *,
    mode: str,
    speaker: Optional[str],
    language: Optional[str],
    instruct: Optional[str],
) -> tuple[str, str, str, str]:
    """Build a canonical cache key for a Talker ``(speaker, language, instruct)`` prefix."""
    return (
        (mode or "custom_voice").strip().lower(),
        (speaker or "").strip().lower(),
        (language or "auto").strip().lower(),
        (instruct or "").strip(),
    )


def snapshot_talker_kv_cache(cache: list[Any]) -> list[tuple[Any, Any, int]]:
    """Capture trimmed, immutable ``(keys, values, offset)`` tuples for a Talker KV cache.

    Trimming to exact ``offset`` guarantees that restoring into a fresh ``KVCache``
    forces copy-on-write reallocation on the first ``update_and_fetch`` so the
    cached prefix snapshot is never mutated in place.
    """
    import mlx.core as mx

    snaps: list[tuple[Any, Any, int]] = []
    to_eval: list[Any] = []
    for c in cache:
        offset = int(getattr(c, "offset", 0))
        k = getattr(c, "keys", None)
        v = getattr(c, "values", None)
        if k is not None and v is not None and offset > 0:
            k_trim = mx.array(k[..., :offset, :])
            v_trim = mx.array(v[..., :offset, :])
            to_eval.append(k_trim)
            to_eval.append(v_trim)
            snaps.append((k_trim, v_trim, offset))
        else:
            snaps.append((None, None, 0))
    if to_eval:
        mx.eval(*to_eval)
    return snaps


def restore_talker_kv_cache(talker: Any, snaps: list[tuple[Any, Any, int]]) -> list[Any]:
    """Restore a fresh ``talker.make_cache()`` from ``snapshot_talker_kv_cache``."""
    fresh = talker.make_cache()
    for c, (k, v, offset) in zip(fresh, snaps):
        c.keys = k
        c.values = v
        c.offset = offset
    return fresh


def _build_compiled_code_predictor(model: Any) -> Optional[Any]:
    """Build a compiled 15-step Qwen3-TTS code-predictor + embedding-sum runner.

    Fuses all ``num_code_groups - 1`` residual codebook steps, sampling, and
    next-step ``codec_embed`` summation into a single ``@mx.compile`` graph,
    eliminating ~15x per-step Python dispatch overhead and 14 duplicate
    codebook embedding lookups per 80 ms frame. Returns ``None`` cleanly if the
    upstream ``mlx_audio`` model structure does not match.
    """
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except Exception:
        return None

    talker = getattr(model, "talker", None)
    cp = getattr(talker, "code_predictor", None)
    cp_model = getattr(cp, "model", None)
    layers = getattr(cp_model, "layers", None)
    rotary = getattr(cp_model, "rotary_emb", None)
    norm = getattr(cp_model, "norm", None)
    codec_emb = getattr(cp, "codec_embedding", None)
    lm_head = getattr(cp, "lm_head", None)
    cfg = getattr(getattr(model, "config", None), "talker_config", None)
    if (
        talker is None
        or cp is None
        or cp_model is None
        or not isinstance(layers, (list, tuple))
        or not layers
        or rotary is None
        or norm is None
        or not isinstance(codec_emb, (list, tuple))
        or not isinstance(lm_head, (list, tuple))
        or cfg is None
    ):
        return None

    num_groups = int(getattr(cfg, "num_code_groups", 0) or 0)
    if num_groups < 2 or len(codec_emb) < num_groups - 1 or len(lm_head) < num_groups - 1:
        return None

    small_to_mtp = getattr(cp, "small_to_mtp_projection", None)
    talker_emb = talker.get_input_embeddings()
    # Verify expected attention & MLP attributes on layer 0 before binding.
    l0 = layers[0]
    attn0 = getattr(l0, "self_attn", None)
    if not all(
        hasattr(attn0, a)
        for a in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "num_heads", "num_kv_heads", "head_dim", "scale")
    ) or not all(hasattr(l0, a) for a in ("input_layernorm", "post_attention_layernorm", "mlp")):
        return None

    compiled_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
    max_variants = 16

    # Pre-compute static RoPE tables for all code-predictor positions (0..num_groups-1).
    pos_all = mx.arange(num_groups, dtype=mx.int32)[None, :]
    probe_dtype = talker_emb.weight.dtype
    if small_to_mtp is not None and hasattr(small_to_mtp, "weight"):
        probe_dtype = small_to_mtp.weight.dtype
    cos_all_static, sin_all_static = rotary(mx.zeros((1, 1, 1), dtype=probe_dtype), pos_all)
    cos_all_static = mx.expand_dims(cos_all_static, axis=1)  # [1, 1, num_groups, head_dim]
    sin_all_static = mx.expand_dims(sin_all_static, axis=1)
    mx.eval(cos_all_static, sin_all_static)

    def _inline_rope(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
        half = q.shape[-1] // 2
        q_rot = mx.concatenate([-q[..., half:], q[..., :half]], axis=-1)
        k_rot = mx.concatenate([-k[..., half:], k[..., :half]], axis=-1)
        return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)

    def _get_runner(
        temperature: float, top_k: int, top_p: float, *, seeded: bool = False
    ) -> Any:
        greedy = temperature <= 0.0
        use_seeded = bool(seeded) and not greedy
        key = (
            greedy,
            use_seeded,
            0.0 if greedy else round(float(temperature), 6),
            int(top_k),
            round(float(top_p), 6),
        )
        fn = compiled_cache.get(key)
        if fn is not None:
            compiled_cache.move_to_end(key)
            return fn

        eff_temp = float(temperature)
        eff_top_k = int(top_k)
        eff_top_p = float(top_p)
        use_top_p = 0.0 < eff_top_p < 1.0

        def _run_steps(
            code_hidden: Any, next_token: Any, step_keys: Optional[Any]
        ) -> tuple[Any, Any]:
            code_0_embed = talker_emb(next_token)
            codec_embed_sum = code_0_embed
            code_tokens = [next_token]

            k_bufs: list[Any] = [None] * len(layers)
            v_bufs: list[Any] = [None] * len(layers)
            prev_embed = None

            for code_idx in range(num_groups - 1):
                if code_idx == 0:
                    code_input = mx.concatenate([code_hidden, code_0_embed], axis=1)
                    cos_step = cos_all_static[:, :, 0:2, :]
                    sin_step = sin_all_static[:, :, 0:2, :]
                    attn_mask: Any = "causal"
                else:
                    code_input = prev_embed
                    cos_step = cos_all_static[:, :, code_idx + 1 : code_idx + 2, :]
                    sin_step = sin_all_static[:, :, code_idx + 1 : code_idx + 2, :]
                    attn_mask = None

                x = small_to_mtp(code_input) if small_to_mtp is not None else code_input
                b, s, _ = x.shape

                for li, layer in enumerate(layers):
                    residual = x
                    h = layer.input_layernorm(x)
                    attn = layer.self_attn
                    q = attn.q_norm(attn.q_proj(h).reshape(b, s, attn.num_heads, attn.head_dim))
                    k = attn.k_norm(attn.k_proj(h).reshape(b, s, attn.num_kv_heads, attn.head_dim))
                    v = attn.v_proj(h).reshape(b, s, attn.num_kv_heads, attn.head_dim)
                    q = mx.transpose(q, (0, 2, 1, 3))
                    k = mx.transpose(k, (0, 2, 1, 3))
                    v = mx.transpose(v, (0, 2, 1, 3))
                    q, k = _inline_rope(q, k, cos_step, sin_step)
                    if code_idx == 0:
                        k_bufs[li] = k
                        v_bufs[li] = v
                    else:
                        k_bufs[li] = mx.concatenate([k_bufs[li], k], axis=2)
                        v_bufs[li] = mx.concatenate([v_bufs[li], v], axis=2)
                    out = mx.fast.scaled_dot_product_attention(
                        q, k_bufs[li], v_bufs[li], scale=attn.scale, mask=attn_mask
                    )
                    out = mx.transpose(out, (0, 2, 1, 3)).reshape(b, s, -1)
                    x = residual + attn.o_proj(out)
                    x = x + layer.mlp(layer.post_attention_layernorm(x))

                x = norm(x)
                step_logits = lm_head[code_idx](x)[:, -1, :]

                if greedy:
                    next_code = mx.argmax(step_logits, axis=-1, keepdims=True)
                else:
                    # Pure-MLX inline sampling (no nested @mx.compile).
                    sl = step_logits if eff_temp == 1.0 else (step_logits / eff_temp)
                    if eff_top_k > 0 and eff_top_k < sl.shape[-1]:
                        mask_idx = mx.argpartition(-sl, kth=eff_top_k - 1, axis=-1)[..., eff_top_k:]
                        sl = mx.put_along_axis(
                            sl, mask_idx, mx.array(-float("inf"), sl.dtype), axis=-1
                        )
                    if use_top_p:
                        logprobs = nn.log_softmax(sl, axis=-1)
                        probs = mx.exp(logprobs)
                        sorted_indices = mx.argsort(logprobs, axis=-1)
                        sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
                        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
                        inverse_indices = mx.put_along_axis(
                            mx.zeros_like(sorted_indices),
                            sorted_indices,
                            mx.arange(sorted_indices.shape[-1], dtype=sorted_indices.dtype),
                            axis=-1,
                        )
                        cumulative_probs = mx.take_along_axis(
                            cumulative_probs, inverse_indices, axis=-1
                        )
                        sl = mx.where(cumulative_probs > 1.0 - eff_top_p, sl, -float("inf"))
                    if step_keys is not None:
                        next_code = mx.random.categorical(sl, key=step_keys[code_idx])[:, None]
                    else:
                        next_code = mx.random.categorical(sl)[:, None]

                code_tokens.append(next_code)
                # Compute codebook embedding once: reused as step (code_idx+1) input and sum.
                emb_next = codec_emb[code_idx](next_code)
                codec_embed_sum = codec_embed_sum + emb_next
                prev_embed = emb_next

            all_codes = mx.concatenate(code_tokens, axis=1)
            return all_codes, codec_embed_sum

        if use_seeded:
            def _predict_impl_seeded(
                code_hidden: Any, next_token: Any, cp_key: Any
            ) -> tuple[Any, Any]:
                step_keys = mx.random.split(cp_key, num_groups - 1)
                return _run_steps(code_hidden, next_token, step_keys)

            compiled_fn = mx.compile(_predict_impl_seeded)
        else:
            def _predict_impl(code_hidden: Any, next_token: Any) -> tuple[Any, Any]:
                return _run_steps(code_hidden, next_token, None)

            if greedy:
                compiled_fn = mx.compile(_predict_impl)
            else:
                compiled_fn = mx.compile(
                    _predict_impl, inputs=mx.random.state, outputs=mx.random.state
                )
        compiled_cache[key] = compiled_fn
        while len(compiled_cache) > max_variants:
            compiled_cache.popitem(last=False)
        return compiled_fn

    def _run(
        code_hidden: Any,
        next_token: Any,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        rng_key: Optional[Any] = None,
    ) -> tuple[Any, Any]:
        if rng_key is not None and temperature > 0.0:
            return _get_runner(temperature, top_k, top_p, seeded=True)(
                code_hidden, next_token, rng_key
            )
        return _get_runner(temperature, top_k, top_p, seeded=False)(code_hidden, next_token)

    return _run


def _load_safetensors_speaker_encoder_tensors(shard_paths: list[str]) -> dict[str, Any]:
    """Read only ``speaker_encoder.*`` slices from safetensors shard(s) into MLX arrays.

    Seeks directly via the 8-byte safetensors header so grafting from a 3.85 GB
    sibling ``Base`` checkpoint reads only ~23 MB of ECAPA-TDNN weights off disk.
    """
    import mlx.core as mx
    import numpy as np

    tensors: dict[str, Any] = {}
    for shard in shard_paths:
        with open(shard, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
            base_offset = 8 + header_len
            has_prefixed = any(k.startswith("speaker_encoder.") for k in header if k != "__metadata__")
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                if has_prefixed and not key.startswith("speaker_encoder."):
                    continue
                norm_key = key if key.startswith("speaker_encoder.") else f"speaker_encoder.{key}"
                start, end = meta["data_offsets"]
                dtype_name = str(meta["dtype"]).upper()
                shape = tuple(int(d) for d in meta["shape"])
                f.seek(base_offset + int(start))
                raw = f.read(int(end) - int(start))
                if dtype_name == "BF16":
                    arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                    tensors[norm_key] = mx.array(arr_u16).view(mx.bfloat16)
                elif dtype_name == "F16":
                    arr_f16 = np.frombuffer(raw, dtype=np.float16).reshape(shape)
                    tensors[norm_key] = mx.array(arr_f16)
                elif dtype_name == "F32":
                    arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                    tensors[norm_key] = mx.array(arr_f32)
                else:
                    raise ValueError(f"Unsupported speaker_encoder tensor dtype {dtype_name!r} for {key}")
    return tensors


def _maybe_graft_custom_voice_speaker_encoder(
    model: Any,
    model_path: Optional[str],
) -> dict[str, Any]:
    """Attach ECAPA-TDNN ``speaker_encoder`` onto a ``CustomVoice`` checkpoint when available."""
    tts_type = str(getattr(getattr(model, "config", None), "tts_model_type", "") or "").lower()
    if tts_type != "custom_voice":
        return {"grafted": False}
    if getattr(model, "speaker_encoder", None) is not None:
        return {"grafted": False, "source": "bundled"}

    eff_path = model_path or getattr(getattr(model, "config", None), "model_path", None)
    if not eff_path:
        return {"grafted": False, "reason": "no_model_path"}

    from heylook_llm.audio_models import resolve_qwen3_speaker_encoder_source

    donor = resolve_qwen3_speaker_encoder_source(Path(str(eff_path)).expanduser())
    if donor is None:
        return {"grafted": False, "reason": "no_donor"}

    try:
        import mlx.core as mx
        from mlx_audio.tts.models.qwen3_tts.config import (
            Qwen3TTSSpeakerEncoderConfig,
            filter_dict_for_dataclass,
        )
        from mlx_audio.tts.models.qwen3_tts.speaker_encoder import Qwen3TTSSpeakerEncoder

        cfg_kwargs = filter_dict_for_dataclass(
            Qwen3TTSSpeakerEncoderConfig,
            dict(donor.get("speaker_encoder_config") or {}),
        )
        spk_cfg = Qwen3TTSSpeakerEncoderConfig(**cfg_kwargs)
        spk_enc = Qwen3TTSSpeakerEncoder(spk_cfg)
        raw_weights = _load_safetensors_speaker_encoder_tensors(list(donor["shard_paths"]))
        if not raw_weights:
            return {"grafted": False, "reason": "empty_donor_weights"}
        sanitized = Qwen3TTSSpeakerEncoder.sanitize(raw_weights)
        spk_enc.load_weights(list(sanitized.items()), strict=True)
        mx.eval(spk_enc.parameters())
        spk_enc.eval()
        model.speaker_encoder = spk_enc
        return {
            "grafted": True,
            "source": donor["source"],
            "tensors": len(sanitized),
            "enc_dim": int(spk_cfg.enc_dim),
        }
    except Exception as exc:
        logger.warning(
            "[AUDIO-RUNTIME] CustomVoice speaker_encoder graft skipped: %s",
            exc,
            exc_info=True,
        )
        return {"grafted": False, "reason": str(exc)}


def _derive_target_speaker_norm(model: Any) -> Optional[float]:
    """Derive mean L2 norm of built-in ``CustomVoice`` speaker rows from ``codec_embedding``."""
    try:
        import mlx.core as mx

        cfg = getattr(getattr(model, "config", None), "talker_config", None)
        spk_map = getattr(cfg, "spk_id", None)
        if not isinstance(spk_map, dict) or not spk_map:
            return None
        row_ids: list[int] = []
        for val in spk_map.values():
            if isinstance(val, (list, tuple)) and val:
                row_ids.append(int(val[0]))
            elif isinstance(val, int):
                row_ids.append(int(val))
        if not row_ids:
            return None
        emb_mod = model.talker.get_input_embeddings()
        rows = emb_mod(mx.array(row_ids, dtype=mx.int32)).astype(mx.float32)
        norms = mx.linalg.norm(rows, axis=-1)
        mean_norm = float(mx.mean(norms).item())
        return mean_norm if mean_norm > 0.0 else None
    except Exception:
        logger.debug("[AUDIO-RUNTIME] Could not derive target speaker norm", exc_info=True)
        return None


DEFAULT_PROSODY_MAX_REL_NORM = 0.032
DEFAULT_PROSODY_STACKED_INSTRUCT_MAX_REL_NORM = 0.018
DEFAULT_PROSODY_DECODE_START_GAIN = 0.90
DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN = 2.2


def _prosody_safe_max_tokens(base_max_tokens: int, n_text_tokens: int) -> int:
    """Text-scaled decode frame ceiling when prosody steering is active.

    Prevents stochastic sampling from looping into multi-second trailing
    chuckle/breath tails past EOS on short clauses without clipping speech
    (12.5 Hz codec: 48 frames = 3.84 s floor; 20 BPE tokens -> 152 frames = 12.16 s).
    """
    return min(int(base_max_tokens), max(48, int(n_text_tokens) * 6 + 32))


def _tts_safe_max_tokens(
    base_max_tokens: int,
    n_text_tokens: int,
    *,
    prosody_active: bool,
) -> int:
    """Text-scaled decode frame ceiling for CustomVoice / VoiceDesign Talker loops.

    Tighter under active prosody steering (delegating to ``_prosody_safe_max_tokens``),
    and a roomier guardrail on unsteered / ``instruct`` runs (64-frame / 5.12 s floor;
    4 BPE tokens -> 80 frames = 6.40 s; 20 tokens -> 208 frames = 16.64 s) so missed
    ``codec_eos`` on short neutral clauses cannot spiral to upstream's 2048-frame cap.
    """
    if prosody_active:
        return _prosody_safe_max_tokens(base_max_tokens, n_text_tokens)
    return min(int(base_max_tokens), max(64, int(n_text_tokens) * 8 + 48))


def _load_safetensors_prosody_pack(
    weights_path: str,
    pack_cfg: dict[str, Any],
    axes: list[str],
    *,
    source: str,
) -> dict[str, Any]:
    """Read a ``heylook_tts_prosody_axes_v1`` safetensors pack into float32/int32 NumPy arrays."""
    import numpy as np

    arrays: dict[str, Any] = {}
    with open(weights_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        base_offset = 8 + header_len
        for key in ("unit_vectors", "layer_scales", "layer_median_norms", "layer_indices"):
            meta = header[key]
            start, end = meta["data_offsets"]
            dtype_name = str(meta["dtype"]).upper()
            shape = tuple(int(d) for d in meta["shape"])
            f.seek(base_offset + int(start))
            raw = f.read(int(end) - int(start))
            if dtype_name == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                arrays[key] = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dtype_name == "F16":
                arrays[key] = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype_name == "F32":
                arrays[key] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype_name == "I32":
                arrays[key] = np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
            elif dtype_name == "I64":
                arrays[key] = np.frombuffer(raw, dtype=np.int64).reshape(shape).astype(np.int32)
            else:
                raise ValueError(f"Unsupported prosody pack dtype {dtype_name!r} for {key}")

    raw_fpt = float(pack_cfg.get("frames_per_text_token") or DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN)
    eff_fpt = (
        min(raw_fpt, DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN)
        if raw_fpt > 0.0
        else DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN
    )

    return {
        "source": source,
        "axes": list(axes),
        "axis_index": {a.lower(): idx for idx, a in enumerate(axes)},
        "unit_vectors": arrays["unit_vectors"],
        "layer_scales": arrays["layer_scales"],
        "layer_median_norms": arrays["layer_median_norms"],
        "layer_indices": arrays["layer_indices"],
        "max_total_rel_norm": float(pack_cfg.get("max_total_rel_norm") or DEFAULT_PROSODY_MAX_REL_NORM),
        "stacked_instruct_max_rel_norm": float(
            pack_cfg.get("stacked_instruct_max_rel_norm") or DEFAULT_PROSODY_STACKED_INSTRUCT_MAX_REL_NORM
        ),
        "decode_step_start_gain": float(
            pack_cfg.get("decode_step_start_gain") or DEFAULT_PROSODY_DECODE_START_GAIN
        ),
        "frames_per_text_token": eff_fpt,
    }


def _maybe_load_qwen3_prosody_pack(
    model: Any,
    model_path: Optional[str],
) -> Optional[dict[str, Any]]:
    """Load an ``L8..L20`` prosody steering pack onto ``CustomVoice`` / ``VoiceDesign`` if present."""
    tts_type = str(getattr(getattr(model, "config", None), "tts_model_type", "") or "").lower()
    if tts_type not in ("custom_voice", "voice_design"):
        return None
    eff_path = model_path or getattr(getattr(model, "config", None), "model_path", None)
    if not eff_path:
        return None

    from heylook_llm.audio_models import resolve_qwen3_prosody_axes_source

    resolved = resolve_qwen3_prosody_axes_source(Path(str(eff_path)).expanduser())
    if resolved is None:
        return None
    try:
        pack = _load_safetensors_prosody_pack(
            str(resolved["weights_path"]),
            dict(resolved.get("config") or {}),
            list(resolved["axes"]),
            source=str(resolved["source"]),
        )
        talker_layers = getattr(getattr(getattr(model, "talker", None), "model", None), "layers", None)
        if talker_layers is not None and any(
            li < 0 or li >= len(talker_layers) for li in pack["layer_indices"].tolist()
        ):
            logger.warning("[AUDIO-RUNTIME] Prosody pack layer indices exceed Talker layer count; skipping")
            return None
        return pack
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Could not load prosody pack: %s", exc, exc_info=True)
        return None


def _compile_prosody_layer_deltas(
    pack: Optional[dict[str, Any]],
    prosody: Optional[dict[str, float]],
    *,
    target_dtype: Any,
    stacked_with_instruct: bool = False,
) -> dict[int, Any]:
    """Combine continuous prosody weights into smooth L2-capped ``[1, 1, D]`` per-layer MLX deltas."""
    if not pack or not prosody:
        return {}
    import mlx.core as mx
    import numpy as np

    axis_index: dict[str, int] = pack["axis_index"]
    coeff = np.zeros((len(pack["axes"]),), dtype=np.float32)
    any_nonzero = False
    for raw_k, raw_v in prosody.items():
        idx = axis_index.get(str(raw_k).strip().lower())
        if idx is None:
            raise ValueError(
                f"Unknown prosody axis {raw_k!r}. Available prosody_axes: {pack['axes']}"
            )
        fv = float(raw_v)
        if abs(fv) > 1e-6:
            coeff[idx] = fv
            any_nonzero = True
    if not any_nonzero:
        return {}

    eff_scales = coeff[:, None] * pack["layer_scales"]
    raw_deltas = np.einsum("kl,kld->ld", eff_scales, pack["unit_vectors"])
    max_rel = (
        float(pack["stacked_instruct_max_rel_norm"])
        if stacked_with_instruct
        else float(pack["max_total_rel_norm"])
    )
    norms = np.linalg.norm(raw_deltas, axis=-1, keepdims=True)
    caps = (max_rel * pack["layer_median_norms"])[:, None]
    capped_norms = caps * np.tanh(norms / np.maximum(caps, 1e-8))
    capped_deltas = raw_deltas * (capped_norms / np.maximum(norms, 1e-8))

    out: dict[int, Any] = {}
    for pos, layer_id in enumerate(pack["layer_indices"].tolist()):
        out[int(layer_id)] = mx.array(capped_deltas[pos].reshape(1, 1, -1)).astype(target_dtype)
    mx.eval(*out.values())
    return out


def _compile_prosody_trajectory_deltas(
    pack: Optional[dict[str, Any]],
    prosody: Optional[dict[str, float]],
    prosody_end: Optional[dict[str, float]],
    *,
    target_dtype: Any,
    stacked_with_instruct: bool = False,
) -> tuple[dict[int, Any], Optional[dict[int, Any]]]:
    """Compile constant or ``prosody -> prosody_end`` endpoint deltas on matching layers.

    Both endpoints pass independently through ``_compile_prosody_layer_deltas``'s
    smooth ``tanh`` L2 ball of radius ``tau_l``, so by convexity every linear blend
    ``(1 - alpha) * start_l + alpha * end_l`` (`alpha in [0, 1]`) stays bounded by
    ``tau_l`` with zero per-step norm recomputation.
    """
    start_deltas = _compile_prosody_layer_deltas(
        pack,
        prosody,
        target_dtype=target_dtype,
        stacked_with_instruct=stacked_with_instruct,
    )
    if prosody_end is None:
        return start_deltas, None

    end_deltas = _compile_prosody_layer_deltas(
        pack,
        prosody_end,
        target_dtype=target_dtype,
        stacked_with_instruct=stacked_with_instruct,
    )
    if not start_deltas and not end_deltas:
        return {}, None

    import mlx.core as mx

    all_layers = sorted(set(start_deltas.keys()) | set(end_deltas.keys()))
    sample = next(iter(start_deltas.values() if start_deltas else end_deltas.values()))
    zero = mx.zeros_like(sample)
    mx.eval(zero)
    full_start = {li: start_deltas.get(li, zero) for li in all_layers}
    full_end = {li: end_deltas.get(li, zero) for li in all_layers}
    return full_start, full_end


class _ProsodySteerState:
    """Flat-top cubic text-horizon envelope (`g = g0 / (1 + (step / horizon)^3)`)
    plus linear trajectory progress ``alpha = clip(step / horizon, 0.0, 1.0)``.
    """

    __slots__ = ("decode_steps", "horizon", "start_gain")

    def __init__(
        self,
        *,
        n_text_tokens: int,
        start_gain: float = DEFAULT_PROSODY_DECODE_START_GAIN,
        frames_per_text_token: float = DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN,
    ) -> None:
        self.decode_steps: int = 0
        self.start_gain: float = float(start_gain)
        self.horizon: float = max(9.0, float(frames_per_text_token) * max(3, int(n_text_tokens)))

    def step_envelope(self, seq_len: int, is_first_steered_layer: bool) -> tuple[float, float]:
        if seq_len > 1:
            return 1.0, 0.0
        step_idx = self.decode_steps
        if is_first_steered_layer:
            self.decode_steps += 1
        u = step_idx / self.horizon
        alpha = 1.0 if u >= 1.0 else (0.0 if u <= 0.0 else u)
        return self.start_gain / (1.0 + (u * u * u)), alpha

    def gain(self, seq_len: int, is_first_steered_layer: bool) -> float:
        g, _ = self.step_envelope(seq_len, is_first_steered_layer)
        return g


class _ProsodySteeredLayer:
    """Ephemeral single-step wrapper applied around ``talker(...)`` (never held across ``yield``)."""

    __slots__ = ("_inner", "_delta", "_end_delta", "_state", "_is_first")

    def __init__(
        self,
        inner: Any,
        delta: Any,
        state: _ProsodySteerState,
        is_first: bool,
        end_delta: Optional[Any] = None,
    ) -> None:
        self._inner = inner
        self._delta = delta
        self._end_delta = end_delta
        self._state = state
        self._is_first = is_first

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(
        self,
        x: Any,
        position_embeddings: Any,
        mask: Any = None,
        cache: Any = None,
    ) -> Any:
        import mlx.core as mx

        out = self._inner(x, position_embeddings, mask, cache)
        g, alpha = self._state.step_envelope(int(out.shape[1]), self._is_first)
        if self._end_delta is None:
            if out.shape[1] > 2:
                # Full steering on lexical tokens + codec_bos onset; leave tts_eos [-2:-1] untouched for crisp EOS.
                lex_part = out[:, :-2, :] + self._delta
                eos_part = out[:, -2:-1, :]
                bos_part = out[:, -1:, :] + self._delta
                return mx.concatenate([lex_part, eos_part, bos_part], axis=1)
            return out + (self._delta * mx.array(g, dtype=out.dtype))

        if out.shape[1] > 2:
            n_lex = int(out.shape[1]) - 2
            if n_lex <= 1:
                half = mx.array(0.5, dtype=out.dtype)
                lex_delta = (self._delta * half) + (self._end_delta * half)
            else:
                alpha_lex = mx.linspace(0.0, 1.0, n_lex, dtype=out.dtype).reshape(1, n_lex, 1)
                one = mx.array(1.0, dtype=out.dtype)
                lex_delta = ((one - alpha_lex) * self._delta) + (alpha_lex * self._end_delta)
            lex_part = out[:, :-2, :] + lex_delta
            eos_part = out[:, -2:-1, :]
            bos_part = out[:, -1:, :] + self._delta
            return mx.concatenate([lex_part, eos_part, bos_part], axis=1)

        w_start = mx.array((1.0 - alpha) * g, dtype=out.dtype)
        w_end = mx.array(alpha * g, dtype=out.dtype)
        return out + (self._delta * w_start) + (self._end_delta * w_end)


@contextmanager
def _talker_prosody_step(
    talker_model: Any,
    layer_deltas: dict[int, Any],
    state: _ProsodySteerState,
    end_deltas: Optional[dict[int, Any]] = None,
) -> Iterator[None]:
    """Patch steered Talker layers strictly for one synchronous forward step."""
    layers = talker_model.layers
    sorted_ids = sorted(layer_deltas.keys())
    first_id = sorted_ids[0]
    orig = {li: layers[li] for li in sorted_ids}
    for li in sorted_ids:
        layers[li] = _ProsodySteeredLayer(
            orig[li],
            layer_deltas[li],
            state,
            li == first_id,
            end_delta=(end_deltas.get(li) if end_deltas is not None else None),
        )
    try:
        yield
    finally:
        for li, orig_layer in orig.items():
            layers[li] = orig_layer


def _resolve_subtalker_sampling(
    generate_config: Optional[dict[str, Any]],
    *,
    temperature: Optional[float],
    top_k: Optional[int],
    top_p: Optional[float],
    subtalker_temperature: Optional[float],
    subtalker_top_k: Optional[int],
    subtalker_top_p: Optional[float],
    eff_temp: float,
    eff_top_k: int,
    eff_top_p: float,
) -> tuple[float, int, float]:
    """Resolve Code Predictor (codebooks 1..15) sampling parameters.

    Precedence per knob:
      1. Explicit request ``subtalker_*`` (always wins, including ``0.0`` greedy).
      2. Explicit request Talker knob (preserves legacy callers that set ``temperature``
         expecting both Talker and Code Predictor to cool together).
      3. Checkpoint ``generation_config.json`` ``subtalker_*`` value if present.
      4. Resolved Talker fallback (``eff_temp`` / ``eff_top_k`` / ``eff_top_p``).
    """
    cfg = generate_config if isinstance(generate_config, dict) else {}

    if subtalker_temperature is not None:
        sub_temp = float(subtalker_temperature)
    elif temperature is not None:
        sub_temp = float(eff_temp)
    elif cfg.get("subtalker_temperature") is not None:
        sub_temp = float(cfg["subtalker_temperature"])
    else:
        sub_temp = float(eff_temp)

    if subtalker_top_k is not None:
        sub_top_k = int(subtalker_top_k)
    elif top_k is not None:
        sub_top_k = int(eff_top_k)
    elif cfg.get("subtalker_top_k") is not None:
        sub_top_k = int(cfg["subtalker_top_k"])
    else:
        sub_top_k = int(eff_top_k)

    if subtalker_top_p is not None:
        sub_top_p = float(subtalker_top_p)
    elif top_p is not None:
        sub_top_p = float(eff_top_p)
    elif cfg.get("subtalker_top_p") is not None:
        sub_top_p = float(cfg["subtalker_top_p"])
    else:
        sub_top_p = float(eff_top_p)

    return sub_temp, sub_top_k, sub_top_p


def _condition_speaker_embed_audio(audio: Any, sample_rate: int) -> Any:
    """Trim leading/trailing silence and RMS-normalize active speech for ECAPA-TDNN.

    Pure-NumPy conditioning applied only to the waveform copy fed into
    ``speaker_encoder`` on ``CustomVoice`` ``x_vector_only`` and ``Base`` ICL
    (``Base`` ICL keeps the untouched reference waveform for ``ref_codes`` and
    vocoder priming). Removes DC offset, trims edge silence when the active span
    stays >= 1.0 s, and normalizes active speech toward -18 dBFS with a -1 dBFS
    peak ceiling and +20 dB gain cap so quiet clips land in the ECAPA
    filterbank's trained energy range without boosting pure silence into hiss.
    """
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0, dtype=np.float32)
        else:
            arr = arr.mean(axis=-1, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return arr

    frame_len = max(1, int(round(sample_rate * 0.025)))
    n_frames = arr.size // frame_len
    if n_frames < 4:
        arr = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        peak = float(np.max(np.abs(arr)))
        if rms >= 0.002 and peak > 0.0:
            gain = min(0.125 / rms, 10.0, 0.89 / peak)
            return (arr * gain).astype(np.float32, copy=False)
        return arr.astype(np.float32, copy=False)

    # Compute per-frame AC RMS so zero-padded edges around a DC-biased speech
    # segment stay silent instead of inheriting a global mean shift.
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_ac = frames - np.mean(frames, axis=1, keepdims=True)
    frame_rms = np.sqrt(np.mean(frame_ac * frame_ac, axis=1) + 1e-12)
    peak_rms = float(np.max(frame_rms))
    if peak_rms < 1e-4:
        return (arr - float(np.mean(arr))).astype(np.float32, copy=False)

    noise_floor = float(np.percentile(frame_rms, 15))
    active_thresh = min(peak_rms * 0.5, max(noise_floor * 2.5, peak_rms * 0.12))
    active_mask = frame_rms >= active_thresh
    active_idx = np.flatnonzero(active_mask)

    min_keep = int(round(sample_rate * 1.0))
    kept = arr
    kept_rms = frame_rms
    kept_active_mask = active_mask
    if active_idx.size > 0 and arr.size > min_keep:
        start_f = max(0, int(active_idx[0]) - 4)
        end_f = min(n_frames, int(active_idx[-1]) + 5)
        start_s = start_f * frame_len
        end_s = min(arr.size, end_f * frame_len)
        if end_s - start_s >= min_keep:
            kept = arr[start_s:end_s]
            kept_rms = frame_rms[start_f:end_f]
            kept_active_mask = active_mask[start_f:end_f]

    kept = kept - float(np.mean(kept))

    if np.any(kept_active_mask):
        active_rms = float(np.sqrt(np.mean(kept_rms[kept_active_mask] ** 2) + 1e-12))
    else:
        active_rms = float(np.sqrt(np.mean(kept * kept) + 1e-12))

    peak = float(np.max(np.abs(kept)))
    if active_rms >= 0.002 and peak > 0.0:
        gain = min(0.125 / active_rms, 10.0, 0.89 / peak)
        kept = (kept * gain).astype(np.float32, copy=False)
    else:
        kept = kept.astype(np.float32, copy=False)
    return kept


def _split_speaker_embed_segments(
    audio_np: Any,
    sample_rate: int,
    *,
    long_clip_s: float = 8.0,
    seg_s: float = 6.0,
    hop_s: float = 4.0,
    max_segments: int = 6,
    min_active_ratio: float = 0.25,
) -> list[Any]:
    """Split conditioned clips > ``long_clip_s`` into overlapping speech segments.

    Clips <= ``long_clip_s`` run as a single ECAPA-TDNN pass. Longer clips are
    windowed into up to ``max_segments`` overlapping ``seg_s`` spans covering the
    full recording, dropping mostly-silent windows so averaging their unit
    embeddings stabilizes vocal timbre across pitch/intonation variation.
    """
    import numpy as np

    arr = np.asarray(audio_np, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or arr.size <= int(round(sample_rate * long_clip_s)):
        return [arr]

    seg_len = max(1, int(round(sample_rate * seg_s)))
    hop_len = max(1, int(round(sample_rate * hop_s)))
    if arr.size <= seg_len:
        return [arr]

    starts = list(range(0, arr.size - seg_len + 1, hop_len))
    last_start = arr.size - seg_len
    if not starts or (last_start - starts[-1]) >= seg_len // 2:
        starts.append(last_start)

    if len(starts) > max_segments:
        picks = np.linspace(0, len(starts) - 1, max_segments, dtype=int)
        starts = [starts[int(i)] for i in picks]

    frame_len = max(1, int(round(sample_rate * 0.025)))
    overall_rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    seg_thresh = max(0.008, overall_rms * 0.25)

    kept: list[Any] = []
    for st in starts:
        seg = arr[st : st + seg_len]
        nf = seg.size // frame_len
        if nf == 0:
            continue
        f_rms = np.sqrt(np.mean(seg[: nf * frame_len].reshape(nf, frame_len) ** 2, axis=1) + 1e-12)
        if float(np.mean(f_rms >= seg_thresh)) >= min_active_ratio:
            kept.append(seg)

    return kept if kept else [arr]


# Every name the Qwen3-TTS overlay below reads directly off the model, plus the
# ICL entry points and `generate` that identify a Qwen3-TTS Model (the worker's
# stock fallback calls `generate`). If upstream mlx-audio renames or removes one,
# the overlay stands down at bind, so the worker reports the runtime capabilities
# honestly, instead of binding and failing per request. `speaker_encoder` is left
# out: it is the graft target. tests/unit/test_audio.py derives the overlay's reads
# from this module's source and checks both this tuple and the installed Model.
QWEN3_TTS_REQUIRED_ATTRS = (
    "_decode_chunk",
    "_generate_icl",
    "_prepare_icl_generation_inputs",
    "_resolve_generation_options",
    "_sample_token",
    "config",
    "extract_speaker_embedding",
    "generate",
    "sample_rate",
    "speech_tokenizer",
    "supported_speakers",
    "talker",
    "tokenizer",
)


def bind_qwen3_tts_runtime(
    model: Any,
    *,
    model_path: Optional[str] = None,
) -> dict[str, Any]:
    """Attach ``PreparedVoiceCache``, ``TalkerPrefixCache``, compiled 15-step
    code predictor, eager chunk-1 streaming, and ``CustomVoice`` 1-DoF
    shell-normalized ``speaker_encoder`` cloning to Qwen3-TTS.

    Stands down cleanly on non-Qwen3-TTS or mock models.
    """
    missing = [a for a in QWEN3_TTS_REQUIRED_ATTRS if not hasattr(model, a)]
    if missing:
        if hasattr(model, "talker") and hasattr(model, "speech_tokenizer"):
            # A Qwen3-TTS model whose upstream class changed under the overlay.
            logger.warning(
                "[AUDIO-RUNTIME] Qwen3-TTS overlay skipped: %s lacks %s "
                "(renamed or removed in mlx-audio); stock generation only",
                type(model).__name__,
                missing,
            )
            return {"applied": False, "reason": "missing_attrs", "missing": missing}
        logger.debug(
            "[AUDIO-RUNTIME] Qwen3-TTS overlay skipped for %s",
            type(model).__name__,
        )
        return {"applied": False, "reason": "model_type_mismatch"}

    try:
        import mlx.core as mx
        from heylook_llm.providers.common.fast_sampling import RequestRNG
        from mlx_audio.lm.sample_utils import apply_top_k, categorical_sampling
        from mlx_audio.tts.models.base import GenerationResult
        from mlx_audio.tts.models.qwen3_tts.qwen3_tts import (
            _apply_probability_filters,
            format_duration,
        )
        from mlx_audio.utils import load_audio
    except Exception as exc:
        logger.warning("[AUDIO-RUNTIME] Qwen3-TTS overlay unavailable: %s", exc)
        return {"applied": False, "reason": str(exc)}

    voice_cache = PreparedVoiceCache(max_entries=32)
    speaker_embed_cache = PreparedVoiceCache(max_entries=64)
    prefix_cache = TalkerPrefixCache(max_entries=96)
    model._heylook_voice_cache = voice_cache
    model._heylook_speaker_embed_cache = speaker_embed_cache
    model._heylook_prefix_cache = prefix_cache

    graft_info = _maybe_graft_custom_voice_speaker_encoder(model, model_path)
    target_speaker_norm = _derive_target_speaker_norm(model)
    model._heylook_target_speaker_norm = target_speaker_norm
    prosody_pack = _maybe_load_qwen3_prosody_pack(model, model_path)
    model._heylook_prosody_pack = prosody_pack

    # Pre-allocate static suppress_tokens list + GPU index tensor once on the model.
    talker_cfg = getattr(getattr(model, "config", None), "talker_config", None)
    eos_token_id = getattr(talker_cfg, "codec_eos_token_id", None)
    vocab_size = getattr(talker_cfg, "vocab_size", None)
    if isinstance(vocab_size, int) and isinstance(eos_token_id, int) and vocab_size > 1024:
        model._heylook_suppress_tokens = [
            i for i in range(vocab_size - 1024, vocab_size) if i != eos_token_id
        ]
        suppress_idx_gpu = mx.array(model._heylook_suppress_tokens, dtype=mx.int32)[None, :]
        mx.eval(suppress_idx_gpu)
        model._heylook_suppress_idx = suppress_idx_gpu
    else:
        model._heylook_suppress_tokens = None
        model._heylook_suppress_idx = None

    compiled_code_predictor = _build_compiled_code_predictor(model)

    def _sample_talker_token(
        logits: Any,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        generated_tokens: Optional[list[int]],
        rng_key: Optional[Any] = None,
    ) -> Any:
        step_logits = logits[:, -1, :]
        suppress_idx = model._heylook_suppress_idx
        if suppress_idx is not None:
            step_logits = mx.put_along_axis(
                step_logits,
                suppress_idx,
                mx.array(float("-inf"), step_logits.dtype),
                axis=-1,
            )
        if generated_tokens and repetition_penalty != 1.0:
            recent = generated_tokens[-64:]
            unique_tokens = list(set(recent))
            valid_tokens = [t for t in unique_tokens if t < step_logits.shape[-1]]
            if valid_tokens:
                token_ids = mx.array(valid_tokens, dtype=mx.int32)
                selected = mx.take(step_logits, token_ids, axis=-1)
                penalized = mx.where(
                    selected < 0,
                    selected * repetition_penalty,
                    selected / repetition_penalty,
                )
                step_logits = mx.put_along_axis(step_logits, token_ids[None, :], penalized, axis=-1)

        if temperature <= 0:
            return mx.argmax(step_logits, axis=-1, keepdims=True)
        if temperature != 1.0:
            step_logits = step_logits / temperature
        if top_k > 0 and top_k < step_logits.shape[-1]:
            step_logits = apply_top_k(step_logits, top_k)
        step_logits = _apply_probability_filters(step_logits, top_p, 0.0)
        if rng_key is not None:
            return mx.random.categorical(step_logits, key=rng_key)[:, None]
        return categorical_sampling(step_logits, 1.0)[:, None]

    def _sample_code_token_seeded(
        logits: Any,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        rng_key: Any,
    ) -> Any:
        step_logits = logits[:, -1, :]
        if temperature <= 0:
            return mx.argmax(step_logits, axis=-1, keepdims=True)
        if temperature != 1.0:
            step_logits = step_logits / temperature
        if top_k > 0 and top_k < step_logits.shape[-1]:
            step_logits = apply_top_k(step_logits, top_k)
        step_logits = _apply_probability_filters(step_logits, top_p, 0.0)
        return mx.random.categorical(step_logits, key=rng_key)[:, None]

    def _predict_remaining_codes(
        code_hidden: Any,
        next_token: Any,
        code_cache: Any,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        rng_key: Optional[Any] = None,
    ) -> tuple[Any, Any]:
        if compiled_code_predictor is not None:
            return compiled_code_predictor(
                code_hidden,
                next_token,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng_key=rng_key,
            )

        cfg = model.config.talker_config
        code_tokens = [next_token]
        step_keys = (
            mx.random.split(rng_key, cfg.num_code_groups - 1)
            if (rng_key is not None and temperature > 0.0)
            else None
        )
        for c in code_cache:
            c.keys = None
            c.values = None
            c.offset = 0
        for code_idx in range(cfg.num_code_groups - 1):
            if code_idx == 0:
                code_0_embed = model.talker.get_input_embeddings()(next_token)
                code_input = mx.concatenate([code_hidden, code_0_embed], axis=1)
            else:
                code_input = model.talker.code_predictor.codec_embedding[code_idx - 1](
                    code_tokens[-1]
                )
            code_logits, code_cache, _ = model.talker.code_predictor(
                code_input,
                cache=code_cache,
                generation_step=code_idx,
            )
            if step_keys is not None:
                next_code = _sample_code_token_seeded(
                    code_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    rng_key=step_keys[code_idx],
                )
            else:
                next_code = model._sample_token(
                    code_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
            code_tokens.append(next_code)
        all_codes = mx.concatenate(code_tokens, axis=1)
        codec_embed = model.talker.get_input_embeddings()(next_token)
        for i, code in enumerate(code_tokens[1:]):
            codec_embed = codec_embed + model.talker.code_predictor.codec_embedding[i](code)
        return all_codes, codec_embed

    # Lazy static embedding cache (populated on first CustomVoice/VoiceDesign call
    # after tokenizer is guaranteed loaded).
    static_embeds_box: dict[str, Any] = {}

    def _get_static_embeds() -> dict[str, Any]:
        if static_embeds_box:
            return static_embeds_box
        cfg = model.config.talker_config
        tts_tokens = mx.array([[
            model.config.tts_bos_token_id,
            model.config.tts_eos_token_id,
            model.config.tts_pad_token_id,
        ]])
        tts_embeds = model.talker.text_projection(model.talker.get_text_embeddings()(tts_tokens))
        codec_suffix = model.talker.get_input_embeddings()(
            mx.array([[cfg.codec_pad_id, cfg.codec_bos_id]])
        )
        role_ids = mx.array(model.tokenizer.encode("<|im_start|>assistant\n"))[None, :3]
        role_embed = model.talker.text_projection(model.talker.get_text_embeddings()(role_ids))
        vals = {
            "tts_bos": tts_embeds[:, 0:1, :],
            "tts_eos": tts_embeds[:, 1:2, :],
            "tts_pad": tts_embeds[:, 2:3, :],
            "codec_pad": codec_suffix[:, :1, :],
            "codec_bos": codec_suffix[:, 1:, :],
            "codec_suffix": codec_suffix,
            "role_embed": role_embed,
        }
        mx.eval(*vals.values())
        static_embeds_box.update(vals)
        return static_embeds_box

    def _extract_conditioned_speaker_embed(ref_audio_mx: Any, *, mode: str = "x_vector") -> Any:
        sr = int(model.sample_rate)
        cond_np = _condition_speaker_embed_audio(ref_audio_mx, sr)
        segments = _split_speaker_embed_segments(cond_np, sr)
        if logger.isEnabledFor(logging.DEBUG):
            import numpy as np

            raw_np = np.asarray(ref_audio_mx, dtype=np.float32).reshape(-1)
            raw_s = float(raw_np.size) / float(sr) if sr > 0 else 0.0
            cond_s = float(cond_np.size) / float(sr) if sr > 0 else 0.0
            raw_rms = (
                float(np.sqrt(np.mean(np.square(raw_np - float(np.mean(raw_np))))))
                if raw_np.size > 0
                else 0.0
            )
            cond_rms = float(np.sqrt(np.mean(np.square(cond_np)))) if cond_np.size > 0 else 0.0
            gain_db = (
                20.0 * math.log10(cond_rms / raw_rms)
                if (raw_rms > 1e-6 and cond_rms > 1e-6)
                else 0.0
            )
            logger.debug(
                "[AUDIO-RUNTIME] speaker_embed_cond mode=%s %.2fs->%.2fs gain=%+.1fdB segments=%d",
                mode, raw_s, cond_s, gain_db, len(segments),
            )
        if len(segments) == 1:
            return model.extract_speaker_embedding(
                mx.array(segments[0], dtype=mx.float32)
            ).astype(mx.float32)
        unit_embs = []
        seg_norms = []
        for seg in segments:
            emb = model.extract_speaker_embedding(
                mx.array(seg, dtype=mx.float32)
            ).astype(mx.float32)
            emb_norm = mx.linalg.norm(emb, axis=-1, keepdims=True)
            seg_norms.append(emb_norm)
            unit_embs.append(emb / mx.maximum(emb_norm, 1e-6))
        avg_unit = mx.mean(mx.stack(unit_embs, axis=0), axis=0)
        avg_norm = mx.linalg.norm(avg_unit, axis=-1, keepdims=True)
        mean_seg_norm = mx.mean(mx.stack(seg_norms, axis=0), axis=0)
        return avg_unit * (mean_seg_norm / mx.maximum(avg_norm, 1e-6))

    def _get_or_prepare_custom_voice_speaker_embed(
        *,
        ref_audio_src: Any,
        speaker_cache_key: Optional[tuple[Any, ...]],
    ) -> tuple[Any, str, Optional[str], bool]:
        """Extract and 1-DoF shell-normalize (``A1a``) a speaker vector for ``CustomVoice``."""
        if getattr(model, "speaker_encoder", None) is None:
            raise ValueError("CustomVoice speaker_encoder is not available for voice cloning")

        ref_path_meta: Optional[str] = None
        if speaker_cache_key and len(speaker_cache_key) >= 2 and speaker_cache_key[0] == "file":
            ref_path_meta = str(speaker_cache_key[1])

        if speaker_cache_key is not None:
            digest = hashlib.sha256(repr(speaker_cache_key).encode("utf-8")).hexdigest()[:24]
            voice_token = f"clone:{digest}"
            cached_spk = speaker_embed_cache.get(speaker_cache_key)
            if cached_spk is not None:
                return cached_spk["speaker_embed"], voice_token, ref_path_meta, True
        else:
            voice_token = ""

        ref_audio_mx = load_audio(ref_audio_src, sample_rate=model.sample_rate)
        raw_emb = _extract_conditioned_speaker_embed(ref_audio_mx, mode="custom_x_vector")
        if target_speaker_norm is not None and target_speaker_norm > 0.0:
            raw_norm = mx.linalg.norm(raw_emb, axis=-1, keepdims=True)
            scaled_emb = raw_emb * (float(target_speaker_norm) / mx.maximum(raw_norm, 1e-6))
        else:
            scaled_emb = raw_emb
        target_dtype = model.talker.get_input_embeddings().weight.dtype
        spk_emb = scaled_emb.astype(target_dtype)
        mx.eval(spk_emb)

        if speaker_cache_key is not None:
            speaker_embed_cache.put(
                speaker_cache_key,
                {"speaker_embed": spk_emb, "ref_audio_path": ref_path_meta},
            )
        return spk_emb, voice_token, ref_path_meta, False

    def _get_or_prepare_talker_prefix(
        *,
        mode: str,
        speaker: Optional[str],
        language: str,
        instruct: Optional[str],
        custom_speaker_embed: Optional[Any] = None,
        voice_cache_token: Optional[str] = None,
        ref_audio_path_meta: Optional[str] = None,
    ) -> tuple[dict[str, Any], bool]:
        key_speaker = voice_cache_token if voice_cache_token else speaker
        use_cache = not (custom_speaker_embed is not None and not voice_cache_token)
        key = make_talker_prefix_key(
            mode=mode,
            speaker=key_speaker,
            language=language,
            instruct=instruct,
        )
        if use_cache:
            cached = prefix_cache.get(key)
            if cached is not None:
                return cached, True

        cfg = model.config.talker_config
        st = _get_static_embeds()
        tts_bos_embed = st["tts_bos"]
        tts_pad_embed = st["tts_pad"]
        codec_embed_suffix = st["codec_suffix"]
        role_embed = st["role_embed"]

        speaker_embed = custom_speaker_embed
        if speaker_embed is None and speaker and speaker.lower() in (cfg.spk_id or {}):
            raw_spk_id = cfg.spk_id[speaker.lower()]
            spk_id_int = int(raw_spk_id[0]) if isinstance(raw_spk_id, (list, tuple)) else int(raw_spk_id)
            spk_ids = mx.array([[spk_id_int]])
            speaker_embed = model.talker.get_input_embeddings()(spk_ids)

        language_id = None
        if language.lower() != "auto" and cfg.codec_language_id:
            if language.lower() in cfg.codec_language_id:
                language_id = cfg.codec_language_id[language.lower()]
        if (
            language.lower() in ("chinese", "auto")
            and custom_speaker_embed is None
            and speaker
            and speaker.lower() in (cfg.spk_is_dialect or {})
            and cfg.spk_is_dialect[speaker.lower()]
        ):
            dialect = cfg.spk_is_dialect[speaker.lower()]
            if dialect in (cfg.codec_language_id or {}):
                language_id = cfg.codec_language_id[dialect]

        if language_id is None:
            codec_prefill = [cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id]
        else:
            codec_prefill = [
                cfg.codec_think_id,
                cfg.codec_think_bos_id,
                language_id,
                cfg.codec_think_eos_id,
            ]

        codec_embed = model.talker.get_input_embeddings()(mx.array([codec_prefill]))
        if speaker_embed is not None:
            speaker_embed = speaker_embed.astype(codec_embed.dtype)
            codec_embed = mx.concatenate(
                [codec_embed, speaker_embed.reshape(1, 1, -1), codec_embed_suffix],
                axis=1,
            )
        else:
            codec_embed = mx.concatenate([codec_embed, codec_embed_suffix], axis=1)

        instruct_embed = None
        if instruct:
            instruct_text = f"<|im_start|>user\n{instruct}<|im_end|>\n"
            instruct_ids = mx.array(model.tokenizer.encode(instruct_text))[None, :]
            instruct_embed = model.talker.text_projection(
                model.talker.get_text_embeddings()(instruct_ids)
            )

        pad_count = codec_embed.shape[1] - 2
        pad_embeds = mx.broadcast_to(tts_pad_embed, (1, pad_count, tts_pad_embed.shape[-1]))
        combined_embed = mx.concatenate([pad_embeds, tts_bos_embed], axis=1) + codec_embed[:, :-1, :]

        if instruct_embed is not None:
            prefix_embeds = mx.concatenate([instruct_embed, role_embed, combined_embed], axis=1)
        else:
            prefix_embeds = mx.concatenate([role_embed, combined_embed], axis=1)

        p_cache = model.talker.make_cache()
        model.talker(prefix_embeds, mask="causal", cache=p_cache)
        kv_snaps = snapshot_talker_kv_cache(p_cache)
        entry: dict[str, Any] = {
            "kv_snaps": kv_snaps,
            "prefix_tokens": int(prefix_embeds.shape[1]),
        }
        if ref_audio_path_meta is not None:
            entry["ref_audio_path"] = ref_audio_path_meta
        if use_cache:
            prefix_cache.put(key, entry)
        return entry, False

    def _generate_custom_voice_cached(
        *,
        text: str,
        speaker: Optional[str] = None,
        ref_audio_src: Optional[Any] = None,
        speaker_cache_key: Optional[tuple[Any, ...]] = None,
        language: str = "auto",
        instruct: Optional[str] = None,
        prosody: Optional[dict[str, float]] = None,
        prosody_end: Optional[dict[str, float]] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        subtalker_temperature: Optional[float] = None,
        subtalker_top_k: Optional[int] = None,
        subtalker_top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        stream: bool = True,
        streaming_interval: float = 0.16,
        first_chunk_frames: int = 1,
    ) -> tuple[bool, Iterator[Any]]:
        tts_type = str(getattr(model.config, "tts_model_type", "") or "").lower()
        tts_size = str(getattr(model.config, "tts_model_size", "") or "").lower()
        custom_spk_emb = None
        voice_token: Optional[str] = None
        ref_path_meta: Optional[str] = None

        has_prosody_req = bool(prosody) or bool(prosody_end)
        if tts_type == "custom_voice":
            if tts_size == "0b6":
                instruct = None
            if has_prosody_req and model._heylook_prosody_pack is None:
                raise ValueError("Model does not have a prosody steering pack loaded")
            if ref_audio_src is not None:
                speaker = None
                mode = "custom_voice_clone"
                custom_spk_emb, voice_token, ref_path_meta, _ = _get_or_prepare_custom_voice_speaker_embed(
                    ref_audio_src=ref_audio_src,
                    speaker_cache_key=speaker_cache_key,
                )
            else:
                if not speaker or speaker.lower() not in [s.lower() for s in model.supported_speakers]:
                    raise ValueError(
                        f"Speaker '{speaker}' not supported. Available: {model.supported_speakers}"
                    )
                mode = "custom_voice"
        elif tts_type == "voice_design":
            if not instruct:
                raise ValueError("VoiceDesign model requires 'instruct' to describe the voice")
            if has_prosody_req and model._heylook_prosody_pack is None:
                raise ValueError("Model does not have a prosody steering pack loaded")
            speaker = None
            mode = "voice_design"
        else:
            raise ValueError(f"Unsupported tts_model_type for cached instruct path: {tts_type!r}")

        options = model._resolve_generation_options(
            temperature, max_tokens, top_k, top_p, repetition_penalty
        )
        eff_temp = options["temperature"]
        eff_max_tokens = options["max_tokens"]
        eff_top_k = options["top_k"]
        eff_top_p = options["top_p"]
        eff_rep = options["repetition_penalty"]
        sub_temp, sub_top_k, sub_top_p = _resolve_subtalker_sampling(
            getattr(model, "generate_config", None),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_k=subtalker_top_k,
            subtalker_top_p=subtalker_top_p,
            eff_temp=eff_temp,
            eff_top_k=eff_top_k,
            eff_top_p=eff_top_p,
        )

        active_prosody_deltas, active_prosody_end_deltas = _compile_prosody_trajectory_deltas(
            model._heylook_prosody_pack,
            prosody,
            prosody_end,
            target_dtype=model.talker.get_input_embeddings().weight.dtype,
            stacked_with_instruct=bool(instruct),
        )

        prepared, hit = _get_or_prepare_talker_prefix(
            mode=mode,
            speaker=speaker,
            language=language,
            instruct=instruct,
            custom_speaker_embed=custom_spk_emb,
            voice_cache_token=voice_token,
            ref_audio_path_meta=ref_path_meta,
        )

        def _gen() -> Iterator[Any]:
            st = _get_static_embeds()
            tts_eos_embed = st["tts_eos"]
            tts_pad_embed = st["tts_pad"]
            codec_pad_embed = st["codec_pad"]
            codec_bos_embed = st["codec_bos"]

            chat_text = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
            input_ids = mx.array(model.tokenizer.encode(chat_text))[None, :]
            text_ids = input_ids[:, 3:-5]
            n_text_tokens = int(text_ids.shape[1])
            prosody_state = (
                _ProsodySteerState(
                    n_text_tokens=n_text_tokens,
                    start_gain=float(model._heylook_prosody_pack["decode_step_start_gain"]),
                    frames_per_text_token=float(model._heylook_prosody_pack["frames_per_text_token"]),
                )
                if active_prosody_deltas and model._heylook_prosody_pack is not None
                else None
            )
            step_limit = _tts_safe_max_tokens(
                eff_max_tokens, n_text_tokens, prosody_active=(prosody_state is not None)
            )
            text_embed = model.talker.text_projection(model.talker.get_text_embeddings()(text_ids))
            full_text_embed = mx.concatenate([text_embed, tts_eos_embed], axis=1)
            suffix_embeds = mx.concatenate(
                [
                    full_text_embed + codec_pad_embed,
                    tts_pad_embed + codec_bos_embed,
                ],
                axis=1,
            )

            cache = restore_talker_kv_cache(model.talker, prepared["kv_snaps"])
            code_cache = None if compiled_code_predictor is not None else model.talker.code_predictor.make_cache()
            generated_codes: list[Any] = []
            generated_token_ids: list[int] = []
            talker_rng = RequestRNG(seed, domain="tts-talker") if seed is not None else None
            code_rng = RequestRNG(seed, domain="tts-code") if seed is not None else None
            cfg = model.config.talker_config
            eos_id = cfg.codec_eos_token_id

            if stream:
                steady_chunk = max(1, int(streaming_interval * 12.5))
                next_threshold = max(1, min(first_chunk_frames, steady_chunk))
                decoded_tokens = 0
                chunk_start_time = time.time()
                model.speech_tokenizer.decoder.reset_streaming_state()

            input_embeds = suffix_embeds
            for step in range(step_limit):
                # Explicit causal mask on multi-token suffix prefill over non-empty KV cache.
                mask_arg = "causal" if (step == 0 and input_embeds.shape[1] > 1) else None
                if active_prosody_deltas and prosody_state is not None:
                    with _talker_prosody_step(
                        model.talker.model,
                        active_prosody_deltas,
                        prosody_state,
                        end_deltas=active_prosody_end_deltas,
                    ):
                        logits, hidden = model.talker(input_embeds, mask=mask_arg, cache=cache)
                else:
                    logits, hidden = model.talker(input_embeds, mask=mask_arg, cache=cache)
                next_token = _sample_talker_token(
                    logits,
                    temperature=eff_temp,
                    top_k=eff_top_k,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    generated_tokens=(generated_token_ids if generated_token_ids else None),
                    rng_key=(talker_rng.next_key() if talker_rng is not None else None),
                )
                is_eos = next_token[0, 0] == eos_id
                all_codes, codec_embed = _predict_remaining_codes(
                    hidden[:, -1:, :],
                    next_token,
                    code_cache,
                    temperature=sub_temp,
                    top_k=sub_top_k,
                    top_p=sub_top_p,
                    rng_key=(code_rng.next_key() if code_rng is not None else None),
                )
                input_embeds = tts_pad_embed + codec_embed
                mx.eval(input_embeds, is_eos, all_codes)

                if is_eos.item():
                    break

                generated_token_ids.append(int(next_token[0, 0]))
                generated_codes.append(all_codes)

                if stream and len(generated_codes) - decoded_tokens >= next_threshold:
                    new_tokens = len(generated_codes) - decoded_tokens
                    codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                    codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                    wav = model.speech_tokenizer.decoder.streaming_step(codes_for_decoder)
                    audio_chunk = wav.squeeze(1)[0]
                    mx.eval(audio_chunk)

                    decoded_tokens = len(generated_codes)
                    next_threshold = steady_chunk
                    chunk_elapsed = time.time() - chunk_start_time
                    chunk_dur = audio_chunk.shape[0] / model.sample_rate
                    chunk_rtf = chunk_dur / chunk_elapsed if chunk_elapsed > 0 else 0
                    yield GenerationResult(
                        audio=audio_chunk,
                        samples=audio_chunk.shape[0],
                        sample_rate=model.sample_rate,
                        segment_idx=0,
                        token_count=new_tokens,
                        audio_duration=format_duration(chunk_dur),
                        real_time_factor=chunk_rtf,
                        prompt={
                            "tokens": new_tokens,
                            "tokens-per-sec": new_tokens / chunk_elapsed if chunk_elapsed > 0 else 0,
                        },
                        audio_samples={
                            "samples": audio_chunk.shape[0],
                            "samples-per-sec": audio_chunk.shape[0] / chunk_elapsed if chunk_elapsed > 0 else 0,
                        },
                        processing_time_seconds=chunk_elapsed,
                        peak_memory_usage=mx.get_peak_memory() / 1e9,
                        is_streaming_chunk=True,
                    )
                    chunk_start_time = time.time()

            if stream and generated_codes and len(generated_codes) > decoded_tokens:
                new_tokens = len(generated_codes) - decoded_tokens
                codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                wav = model.speech_tokenizer.decoder.streaming_step(codes_for_decoder)
                audio_chunk = wav.squeeze(1)[0]
                mx.eval(audio_chunk)
                chunk_elapsed = time.time() - chunk_start_time
                chunk_dur = audio_chunk.shape[0] / model.sample_rate
                yield GenerationResult(
                    audio=audio_chunk,
                    samples=audio_chunk.shape[0],
                    sample_rate=model.sample_rate,
                    segment_idx=0,
                    token_count=new_tokens,
                    audio_duration=format_duration(chunk_dur),
                    real_time_factor=chunk_dur / chunk_elapsed if chunk_elapsed > 0 else 0,
                    prompt={"tokens": new_tokens, "tokens-per-sec": 0},
                    audio_samples={"samples": audio_chunk.shape[0], "samples-per-sec": 0},
                    processing_time_seconds=chunk_elapsed,
                    peak_memory_usage=mx.get_peak_memory() / 1e9,
                    is_streaming_chunk=True,
                    is_final_chunk=True,
                )
            elif not stream and generated_codes:
                codes_all = mx.stack(generated_codes, axis=1)
                audio = model._decode_chunk(codes_all)
                dur = audio.shape[0] / model.sample_rate
                yield GenerationResult(
                    audio=audio,
                    samples=audio.shape[0],
                    sample_rate=model.sample_rate,
                    segment_idx=0,
                    token_count=len(generated_codes),
                    audio_duration=format_duration(dur),
                    real_time_factor=0.0,
                    prompt={"tokens": len(generated_codes), "tokens-per-sec": 0},
                    audio_samples={"samples": audio.shape[0], "samples-per-sec": 0},
                    processing_time_seconds=0.0,
                    peak_memory_usage=mx.get_peak_memory() / 1e9,
                )

        return hit, _gen()

    def _get_or_prepare_icl_voice(
        cache_key: tuple[Any, ...],
        ref_audio_src: Any,
        ref_text: str,
        streaming_context_size: int,
    ) -> tuple[dict[str, Any], bool]:
        cached = voice_cache.get(cache_key)
        if cached is not None:
            # Ensure primed vocoder snapshot exists for this streaming_context_size.
            if (
                streaming_context_size > 0
                and cached.get("primed_ctx") != streaming_context_size
                and cached["ref_codes"].shape[2] > 0
            ):
                dec = model.speech_tokenizer.decoder
                dec.reset_streaming_state()
                primer = cached["ref_codes"][:, :, -streaming_context_size:]
                mx.eval(dec.streaming_step(primer))
                cached["primed_decoder"] = snapshot_decoder_streaming_state(dec)
                cached["primed_ctx"] = streaming_context_size
            return cached, True

        ref_audio_mx = load_audio(ref_audio_src, sample_rate=model.sample_rate)
        audio_for_spk = ref_audio_mx
        if ref_audio_mx.ndim == 1:
            ref_in = ref_audio_mx[None, None, :]
        elif ref_audio_mx.ndim == 2:
            ref_in = ref_audio_mx[None, :]
        else:
            ref_in = ref_audio_mx

        ref_codes = model.speech_tokenizer.encode(ref_in)
        mx.eval(ref_codes)

        ref_chat = f"<|im_start|>assistant\n{ref_text}<|im_end|>\n"
        ref_ids = mx.array(model.tokenizer.encode(ref_chat))[None, :]
        ref_text_ids = ref_ids[:, 3:-2]

        cfg = model.config.talker_config
        first_cb_codes = ref_codes[:, 0, :]
        ref_codec_embed = model.talker.get_input_embeddings()(first_cb_codes)
        for i in range(cfg.num_code_groups - 1):
            cb_codes = ref_codes[:, i + 1, :]
            ref_codec_embed = ref_codec_embed + model.talker.code_predictor.codec_embedding[i](cb_codes)
        codec_bos_embed = model.talker.get_input_embeddings()(mx.array([[cfg.codec_bos_id]]))
        codec_embed_icl = mx.concatenate([codec_bos_embed, ref_codec_embed], axis=1)

        speaker_embed = None
        if model.speaker_encoder is not None:
            speaker_embed = _extract_conditioned_speaker_embed(audio_for_spk, mode="base_icl")

        mx.eval(ref_text_ids, codec_embed_icl)
        if speaker_embed is not None:
            mx.eval(speaker_embed)

        primed_decoder = None
        if streaming_context_size > 0 and ref_codes.shape[2] > 0:
            dec = model.speech_tokenizer.decoder
            dec.reset_streaming_state()
            primer = ref_codes[:, :, -streaming_context_size:]
            mx.eval(dec.streaming_step(primer))
            primed_decoder = snapshot_decoder_streaming_state(dec)

        entry = {
            "ref_audio": ref_audio_mx,
            "ref_codes": ref_codes,
            "ref_text_ids": ref_text_ids,
            "codec_embed_icl": codec_embed_icl,
            "speaker_embed": speaker_embed,
            "primed_decoder": primed_decoder,
            "primed_ctx": streaming_context_size if primed_decoder is not None else 0,
        }
        voice_cache.put(cache_key, entry)
        return entry, False

    def _build_icl_embeds_from_prepared(
        prepared: dict[str, Any],
        text: str,
        language: str,
    ) -> tuple[Any, Any, Any, Any]:
        cfg = model.config.talker_config
        target_chat = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        target_ids = mx.array(model.tokenizer.encode(target_chat))[None, :]
        text_ids = target_ids[:, 3:-5]

        tts_tokens = mx.array([[
            model.config.tts_bos_token_id,
            model.config.tts_eos_token_id,
            model.config.tts_pad_token_id,
        ]])
        tts_embeds = model.talker.text_projection(model.talker.get_text_embeddings()(tts_tokens))
        tts_bos_embed = tts_embeds[:, 0:1, :]
        tts_eos_embed = tts_embeds[:, 1:2, :]
        tts_pad_embed = tts_embeds[:, 2:3, :]

        combined_text_ids = mx.concatenate([prepared["ref_text_ids"], text_ids], axis=1)
        text_embed = model.talker.text_projection(model.talker.get_text_embeddings()(combined_text_ids))
        text_embed = mx.concatenate([text_embed, tts_eos_embed], axis=1)
        text_lens = text_embed.shape[1]

        codec_embed_icl = prepared["codec_embed_icl"]
        codec_lens = codec_embed_icl.shape[1]

        codec_pad_embed = model.talker.get_input_embeddings()(mx.array([[cfg.codec_pad_id]]))
        text_with_codec_pad = text_embed + mx.broadcast_to(
            codec_pad_embed, (1, text_lens, codec_pad_embed.shape[-1])
        )
        codec_with_text_pad = codec_embed_icl + mx.broadcast_to(
            tts_pad_embed, (1, codec_lens, tts_pad_embed.shape[-1])
        )
        icl_input_embed = mx.concatenate([text_with_codec_pad, codec_with_text_pad], axis=1)

        language_id = None
        if language.lower() != "auto" and cfg.codec_language_id:
            if language.lower() in cfg.codec_language_id:
                language_id = cfg.codec_language_id[language.lower()]

        if language_id is None:
            codec_prefill = [cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id]
        else:
            codec_prefill = [cfg.codec_think_id, cfg.codec_think_bos_id, language_id, cfg.codec_think_eos_id]

        codec_prefix_embed = model.talker.get_input_embeddings()(mx.array([codec_prefill]))
        codec_prefix_suffix = model.talker.get_input_embeddings()(
            mx.array([[cfg.codec_pad_id, cfg.codec_bos_id]])
        )
        speaker_embed = prepared["speaker_embed"]
        if speaker_embed is not None:
            spk = speaker_embed.astype(codec_prefix_embed.dtype)
            codec_prefix = mx.concatenate([codec_prefix_embed, spk.reshape(1, 1, -1), codec_prefix_suffix], axis=1)
        else:
            codec_prefix = mx.concatenate([codec_prefix_embed, codec_prefix_suffix], axis=1)

        role_embed = model.talker.text_projection(model.talker.get_text_embeddings()(target_ids[:, :3]))
        pad_count = codec_prefix.shape[1] - 2
        pad_embeds = mx.broadcast_to(tts_pad_embed, (1, pad_count, tts_pad_embed.shape[-1]))
        combined_prefix = mx.concatenate([pad_embeds, tts_bos_embed], axis=1) + codec_prefix[:, :-1, :]
        input_embeds = mx.concatenate([role_embed, combined_prefix, icl_input_embed], axis=1)
        return input_embeds, tts_pad_embed, tts_pad_embed, prepared["ref_codes"]

    def _generate_icl_cached(
        *,
        text: str,
        ref_audio_src: Any,
        ref_text: str,
        cache_key: tuple[Any, ...],
        language: str = "auto",
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        subtalker_temperature: Optional[float] = None,
        subtalker_top_k: Optional[int] = None,
        subtalker_top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        stream: bool = True,
        streaming_interval: float = 0.16,
        streaming_context_size: int = 25,
        first_chunk_frames: int = 1,
    ) -> tuple[bool, Iterator[Any]]:
        options = model._resolve_generation_options(
            temperature, max_tokens, top_k, top_p, repetition_penalty
        )
        eff_temp = options["temperature"]
        eff_max_tokens = options["max_tokens"]
        eff_top_k = options["top_k"]
        eff_top_p = options["top_p"]
        eff_rep = max(options["repetition_penalty"], 1.5)
        sub_temp, sub_top_k, sub_top_p = _resolve_subtalker_sampling(
            getattr(model, "generate_config", None),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_k=subtalker_top_k,
            subtalker_top_p=subtalker_top_p,
            eff_temp=eff_temp,
            eff_top_k=eff_top_k,
            eff_top_p=eff_top_p,
        )

        prepared, hit = _get_or_prepare_icl_voice(
            cache_key, ref_audio_src, ref_text, streaming_context_size if stream else 0
        )

        def _gen() -> Iterator[Any]:
            input_embeds, trailing_text_hidden, tts_pad_embed, ref_codes = _build_icl_embeds_from_prepared(
                prepared, text, language
            )
            target_token_count = len(model.tokenizer.encode(text))
            min_max_tokens = max(75, target_token_count * 6)
            effective_max_tokens = min(eff_max_tokens, min_max_tokens)

            cache = model.talker.make_cache()
            code_cache = None if compiled_code_predictor is not None else model.talker.code_predictor.make_cache()
            generated_codes = []
            generated_token_ids = []
            talker_rng = RequestRNG(seed, domain="tts-talker") if seed is not None else None
            code_rng = RequestRNG(seed, domain="tts-code") if seed is not None else None
            cfg = model.config.talker_config
            eos_id = cfg.codec_eos_token_id
            trailing_idx = 0

            if stream:
                steady_chunk = max(1, int(streaming_interval * 12.5))
                next_threshold = max(1, min(first_chunk_frames, steady_chunk))
                decoded_tokens = 0
                chunk_start_time = time.time()
                if prepared.get("primed_decoder") is not None:
                    restore_decoder_streaming_state(
                        model.speech_tokenizer.decoder, prepared["primed_decoder"]
                    )
                else:
                    model.speech_tokenizer.decoder.reset_streaming_state()

            for _ in range(effective_max_tokens):
                logits, hidden = model.talker(input_embeds, cache=cache)
                next_token = _sample_talker_token(
                    logits,
                    temperature=eff_temp,
                    top_k=eff_top_k,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    generated_tokens=(generated_token_ids if generated_token_ids else None),
                    rng_key=(talker_rng.next_key() if talker_rng is not None else None),
                )
                is_eos = next_token[0, 0] == eos_id
                all_codes, codec_embed = _predict_remaining_codes(
                    hidden[:, -1:, :],
                    next_token,
                    code_cache,
                    temperature=sub_temp,
                    top_k=sub_top_k,
                    top_p=sub_top_p,
                    rng_key=(code_rng.next_key() if code_rng is not None else None),
                )
                if trailing_idx < trailing_text_hidden.shape[1]:
                    text_embed = trailing_text_hidden[:, trailing_idx : trailing_idx + 1, :]
                    trailing_idx += 1
                else:
                    text_embed = tts_pad_embed

                input_embeds = text_embed + codec_embed
                mx.eval(input_embeds, is_eos, all_codes)

                if is_eos.item():
                    break

                generated_token_ids.append(int(next_token[0, 0]))
                generated_codes.append(all_codes)

                if stream and len(generated_codes) - decoded_tokens >= next_threshold:
                    new_tokens = len(generated_codes) - decoded_tokens
                    codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                    codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                    wav = model.speech_tokenizer.decoder.streaming_step(codes_for_decoder)
                    audio_chunk = wav.squeeze(1)[0]
                    mx.eval(audio_chunk)

                    decoded_tokens = len(generated_codes)
                    next_threshold = steady_chunk
                    chunk_elapsed = time.time() - chunk_start_time
                    chunk_dur = audio_chunk.shape[0] / model.sample_rate
                    chunk_rtf = chunk_dur / chunk_elapsed if chunk_elapsed > 0 else 0
                    yield GenerationResult(
                        audio=audio_chunk,
                        samples=audio_chunk.shape[0],
                        sample_rate=model.sample_rate,
                        segment_idx=0,
                        token_count=new_tokens,
                        audio_duration=format_duration(chunk_dur),
                        real_time_factor=chunk_rtf,
                        prompt={
                            "tokens": new_tokens,
                            "tokens-per-sec": new_tokens / chunk_elapsed if chunk_elapsed > 0 else 0,
                        },
                        audio_samples={
                            "samples": audio_chunk.shape[0],
                            "samples-per-sec": audio_chunk.shape[0] / chunk_elapsed if chunk_elapsed > 0 else 0,
                        },
                        processing_time_seconds=chunk_elapsed,
                        peak_memory_usage=mx.get_peak_memory() / 1e9,
                        is_streaming_chunk=True,
                    )
                    chunk_start_time = time.time()

            if stream and generated_codes and len(generated_codes) > decoded_tokens:
                new_tokens = len(generated_codes) - decoded_tokens
                codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                wav = model.speech_tokenizer.decoder.streaming_step(codes_for_decoder)
                audio_chunk = wav.squeeze(1)[0]
                mx.eval(audio_chunk)
                chunk_elapsed = time.time() - chunk_start_time
                chunk_dur = audio_chunk.shape[0] / model.sample_rate
                yield GenerationResult(
                    audio=audio_chunk,
                    samples=audio_chunk.shape[0],
                    sample_rate=model.sample_rate,
                    segment_idx=0,
                    token_count=new_tokens,
                    audio_duration=format_duration(chunk_dur),
                    real_time_factor=chunk_dur / chunk_elapsed if chunk_elapsed > 0 else 0,
                    prompt={"tokens": new_tokens, "tokens-per-sec": 0},
                    audio_samples={"samples": audio_chunk.shape[0], "samples-per-sec": 0},
                    processing_time_seconds=chunk_elapsed,
                    peak_memory_usage=mx.get_peak_memory() / 1e9,
                    is_streaming_chunk=True,
                    is_final_chunk=True,
                )
            elif not stream and generated_codes:
                codes_all = mx.stack(generated_codes, axis=1)
                # speech_tokenizer.encode returns [B, Q, T_ref]; decode expects [B, T_total, Q].
                ref_codes_btq = mx.transpose(ref_codes, (0, 2, 1))
                full_codes = mx.concatenate([ref_codes_btq, codes_all], axis=1)
                full_wav, _ = model.speech_tokenizer.decode(full_codes)
                ref_len = ref_codes_btq.shape[1]
                total_len = full_codes.shape[1]
                cut = int(ref_len / max(total_len, 1) * full_wav.shape[-1])
                audio = full_wav[0, cut:]
                mx.eval(audio)
                dur = audio.shape[0] / model.sample_rate
                yield GenerationResult(
                    audio=audio,
                    samples=audio.shape[0],
                    sample_rate=model.sample_rate,
                    segment_idx=0,
                    token_count=len(generated_codes),
                    audio_duration=format_duration(dur),
                    real_time_factor=0.0,
                    prompt={"tokens": len(generated_codes), "tokens-per-sec": 0},
                    audio_samples={"samples": audio.shape[0], "samples-per-sec": 0},
                    processing_time_seconds=0.0,
                    peak_memory_usage=mx.get_peak_memory() / 1e9,
                )

        return hit, _gen()

    model._heylook_generate_icl_cached = _generate_icl_cached
    model._heylook_generate_custom_voice_cached = _generate_custom_voice_cached
    info = {
        "applied": True,
        "voice_cache": True,
        "speaker_embed_cache": True,
        "prefix_cache": True,
        "compiled_code_predictor": compiled_code_predictor is not None,
        "suppress_preallocated": model._heylook_suppress_tokens is not None,
        "speaker_encoder_grafted": bool(graft_info.get("grafted")),
        "speaker_encoder_source": graft_info.get("source"),
        "target_speaker_norm": round(target_speaker_norm, 4) if target_speaker_norm else None,
        "prosody_axes": list(prosody_pack["axes"]) if prosody_pack is not None else [],
        "prosody_source": prosody_pack["source"] if prosody_pack is not None else None,
    }
    model._heylook_audio_runtime = info
    logger.info("[AUDIO-RUNTIME] Qwen3-TTS overlay bound: %s", info)
    return info
