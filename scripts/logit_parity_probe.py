#!/usr/bin/env python3
"""Teacher-forced per-position logit KL & top-1 parity probe across MLX checkpoints.

Feeds the exact same token stream (including positions past Gemma 4's 1,024-token
sliding window, using configurable prefill chunk sizes) sequentially through a
reference checkpoint and a candidate checkpoint (freeing reference weights before
loading candidate so 30B+ pairs stay well inside unified RAM).

Reports mean / median / p95 / max KL(P_ref || P_cand), top-1 agreement, top-5 hit,
and logit MAE / max-abs across all positions, pre-window (<1024), and post-window
(>=1024). Optionally compares ``HEYLOOK_DENSE_PREFILL=1`` vs ``0`` on the candidate.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Optional

try:
    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays()
except Exception:
    pass

import mlx.core as mx
import numpy as np

from heylook_llm.models.registry import load_model_and_processor

_DEFAULT_SAMPLE_TEXT = (
    "You are an expert systems engineer reviewing a lock-free ring buffer and a "
    "sliding-window attention kernel in C++ and Metal. Explain the memory ordering "
    "guarantees of acquire-release semantics, compare causal versus bidirectional "
    "sliding windows when context length exceeds 1024 tokens, and derive the exact "
    "RoPE angle formula for proportional rotary embeddings.\n\n"
    "In numerical linear algebra, affine group quantization maps each block of g "
    "weights onto an unsigned integer lattice q in [0, 2^b - 1] via w_hat = s * q + b. "
    "When a model is trained with quantization-aware training on a symmetric Q4_0 grid "
    "with codes in [-8, 7] and group size 32, storing bias = -8 * scale preserves the "
    "exact zero point and eliminates double rounding.\n\n"
    "Write a concise Python implementation of binary search over a monotonically "
    "increasing prefix-sum array, prove its loop invariant, and analyze edge cases "
    "including empty inputs, duplicate keys, and integer overflow in fixed-width "
    "32-bit arithmetic.\n\n"
)


def _resolve_model_path(spec: str) -> Path:
    p = Path(spec).expanduser()
    if p.is_dir():
        return p.resolve()
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from _inproc import resolve_config

    _prov, cfg = resolve_config(spec)
    return Path(cfg["model_path"]).expanduser().resolve()


def _build_token_ids(
    processor, text: str, target_len: int, *, use_chat_template: bool = True
) -> list[int]:
    tok = getattr(processor, "tokenizer", processor)
    if use_chat_template and hasattr(processor, "apply_chat_template") and getattr(
        processor, "chat_template", getattr(tok, "chat_template", None)
    ):
        # Repeat sample text into a multi-turn user/assistant conversation so
        # instruction-tuned models stay strictly in-distribution (with <bos> + turns).
        body = text
        while len(tok.encode(body, add_special_tokens=False)) < target_len + 64:
            body = body + "\n\n" + text
        msgs = [
            {"role": "user", "content": "Review the following systems notes and provide an exact analysis:\n\n" + body[: len(body) // 2]},
            {"role": "assistant", "content": body[len(body) // 2 :]},
        ]
        rendered = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        ids = [int(t) for t in tok.encode(rendered, add_special_tokens=False)]
        if len(ids) >= target_len:
            return ids[:target_len]
    chunk = tok.encode(text, add_special_tokens=False)
    if not chunk:
        raise ValueError("Tokenizer produced zero tokens from sample text.")
    bos = getattr(tok, "bos_token_id", None)
    ids = [int(bos)] if isinstance(bos, int) else []
    while len(ids) < target_len:
        ids.extend(int(t) for t in chunk)
    return ids[:target_len]


def _forward_chunked_logits(
    model,
    token_ids: list[int],
    *,
    chunk_size: int,
    eval_positions: list[int],
) -> np.ndarray:
    lm = getattr(model, "language_model", model)
    cache = lm.make_cache()
    n = len(token_ids)
    pos_set = set(eval_positions)
    collected: dict[int, np.ndarray] = {}
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x = mx.array([token_ids[start:end]], dtype=mx.int32)
        out = lm(x, cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        want_local = [p - start for p in range(start, end) if p in pos_set]
        if want_local:
            idx = mx.array(want_local, dtype=mx.int32)
            sel = logits[0, idx, :].astype(mx.float32)
            mx.eval(sel)
            arr = np.asarray(sel)
            for j, loc in enumerate(want_local):
                collected[start + loc] = arr[j].copy()
        else:
            mx.eval([c.state for c in cache if hasattr(c, "state")])
        del out, logits
    return np.stack([collected[p] for p in eval_positions], axis=0)


def compare_logits(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    """Compute per-position KL(P_ref || P_cand), top-1/top-5 agreement, and logit diffs."""
    ref64 = ref.astype(np.float64)
    cand64 = cand.astype(np.float64)
    ref_lse = np.logaddexp.reduce(ref64, axis=-1, keepdims=True)
    cand_lse = np.logaddexp.reduce(cand64, axis=-1, keepdims=True)
    log_p = ref64 - ref_lse
    log_q = cand64 - cand_lse
    p = np.exp(log_p)
    kl = np.maximum(np.sum(p * (log_p - log_q), axis=-1), 0.0)

    diff = np.abs(ref - cand)
    ref_top1 = np.argmax(ref, axis=-1)
    cand_top1 = np.argmax(cand, axis=-1)
    top1_agree = float(np.mean(ref_top1 == cand_top1))
    cand_top5 = np.argpartition(cand, -5, axis=-1)[:, -5:]
    top5_hit = float(
        np.mean([ref_top1[i] in cand_top5[i] for i in range(len(ref_top1))])
    )
    return {
        "positions": int(ref.shape[0]),
        "kl_mean": float(np.mean(kl)),
        "kl_median": float(np.median(kl)),
        "kl_p95": float(np.percentile(kl, 95)),
        "kl_max": float(np.max(kl)),
        "top1_agree": top1_agree,
        "top5_hit": top5_hit,
        "logit_mae": float(np.mean(diff)),
        "logit_max_abs": float(np.max(diff)),
    }


def _run_checkpoint(
    path: Path,
    token_ids: list[int],
    eval_positions: list[int],
    *,
    chunk_size: int,
    dense_prefill: Optional[str] = None,
) -> tuple[np.ndarray, float]:
    prev = os.environ.get("HEYLOOK_DENSE_PREFILL")
    if dense_prefill is not None:
        os.environ["HEYLOOK_DENSE_PREFILL"] = dense_prefill
    t0 = time.perf_counter()
    try:
        model, _proc = load_model_and_processor(
            path, lazy=False, strict=True, skip_vision=True
        )
        logits = _forward_chunked_logits(
            model, token_ids, chunk_size=chunk_size, eval_positions=eval_positions
        )
        elapsed = time.perf_counter() - t0
        del model, _proc
        gc.collect()
        mx.clear_cache()
        return logits, elapsed
    finally:
        if dense_prefill is not None:
            if prev is None:
                os.environ.pop("HEYLOOK_DENSE_PREFILL", None)
            else:
                os.environ["HEYLOOK_DENSE_PREFILL"] = prev


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="Reference model ID or checkpoint directory.")
    parser.add_argument("--cand", required=True, help="Candidate model ID or checkpoint directory.")
    parser.add_argument("--seq-len", type=int, default=1536, help="Total token stream length (default: 1536).")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size (default: 512).")
    parser.add_argument("--window-split", type=int, default=1024, help="Boundary splitting pre/post window stats.")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional UTF-8 prompt text file.")
    parser.add_argument("--raw", action="store_true", help="Skip chat template wrapping and feed raw tokenized text.")
    parser.add_argument("--check-dense-prefill", action="store_true", help="Also compare HEYLOOK_DENSE_PREFILL=1 vs 0 on cand.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args(argv)

    ref_path = _resolve_model_path(args.ref)
    cand_path = _resolve_model_path(args.cand)
    sample_text = (
        args.text_file.read_text(encoding="utf-8")
        if args.text_file is not None
        else _DEFAULT_SAMPLE_TEXT
    )

    # Load tokenizer via lazy model load on candidate, then free immediately.
    _m_tok, proc = load_model_and_processor(
        cand_path, lazy=True, strict=True, skip_vision=True
    )
    token_ids = _build_token_ids(
        proc, sample_text, args.seq_len, use_chat_template=not args.raw
    )
    del _m_tok, proc
    gc.collect()
    mx.clear_cache()

    eval_positions = sorted(
        set(
            list(range(16, min(256, args.seq_len), 8))
            + list(range(min(500, args.seq_len), min(560, args.seq_len), 4))
            + list(range(min(args.window_split - 4, args.seq_len), args.seq_len, 8))
        )
    )
    print(
        f"[logit_parity_probe] tokens={len(token_ids)} chunk_size={args.chunk_size} "
        f"eval_positions={len(eval_positions)}"
    )

    print(f"[1/2] ref:  {ref_path}")
    ref_logits, t_ref = _run_checkpoint(
        ref_path, token_ids, eval_positions, chunk_size=args.chunk_size
    )
    print(f"      done in {t_ref:.1f}s")

    print(f"[2/2] cand: {cand_path}")
    cand_logits, t_cand = _run_checkpoint(
        cand_path, token_ids, eval_positions, chunk_size=args.chunk_size
    )
    print(f"      done in {t_cand:.1f}s")

    short_mask = np.array([p < args.window_split for p in eval_positions])
    long_mask = ~short_mask
    report: dict[str, object] = {
        "ref": str(ref_path),
        "cand": str(cand_path),
        "seq_len": args.seq_len,
        "chunk_size": args.chunk_size,
        "window_split": args.window_split,
        "all": compare_logits(ref_logits, cand_logits),
    }
    if short_mask.any():
        report["pre_window"] = compare_logits(ref_logits[short_mask], cand_logits[short_mask])
    if long_mask.any():
        report["post_window"] = compare_logits(ref_logits[long_mask], cand_logits[long_mask])

    if args.check_dense_prefill:
        print("[extra] Checking HEYLOOK_DENSE_PREFILL=0 vs default on cand ...")
        cand_nodp, _ = _run_checkpoint(
            cand_path,
            token_ids,
            eval_positions,
            chunk_size=args.chunk_size,
            dense_prefill="0",
        )
        report["cand_dense_prefill_vs_qmm"] = compare_logits(cand_nodp, cand_logits)

    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
