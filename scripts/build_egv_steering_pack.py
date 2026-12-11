#!/usr/bin/env python3
"""Build architecture-native EGV (Entropy-Gradient Vector) steering packs for MLX models.

Adapts Kotodama's functional gradient steering recipe with zero contrasting prompts to both:
  - 4-stream Gated Residual (GR) models (Qwen4): writes at ``pre_gr_write_attn`` right
    before ``GR Write`` at target QSA layers, where learned scalar branch gates route
    sublayer outputs onto the 4 parallel residual highways.
  - Single-stream residual models (Gemma 4, etc.): writes at ``post_layer`` right after
    a target full-attention decoder layer.

Pipeline:
  1. Samples real model continuations across a domain-diverse prompt bank, split into
     disjoint ``sigma`` (covariance) and ``grad`` (functional gradient) halves.
  2. Captures target-site activations on ``sigma``, fits the descending covariance
     eigenspace ``U`` on band ``[16, 256)``, and optionally projects ``U`` orthogonal to
     the next full-attention layer's ``k_proj`` top right-singular subspace.
  3. Computes exact reverse-mode ``mx.grad`` of decode-only functional losses w.r.t.
     a broadcast site delta on ``grad``:
       - ``entropy``   (+V7):        mean next-token Shannon entropy ``H(p_t)``
       - ``anti_loop`` (-Vrepperp):  negated self-repetition mass, Gram-Schmidt perp to V7
       - ``brevity``   (+Veosperp2): ``log P(stop)``, Gram-Schmidt perp to span(V7, Vrepperp)
  4. Calibrates per-axis ``layer_scales`` to a matched symmetric KL budget and writes
     ``<model_dir>/steering_axes/{model.safetensors,config.json,egv_diagnostics.json}``
     in ``heylook_steering_axes_v1`` format.

Usage:
  uv run python scripts/build_egv_steering_pack.py --model gemma-4-26B-A4B-it-qat-4bit-g32 --status
  uv run python scripts/build_egv_steering_pack.py --model gemma-4-26B-A4B-it-qat-4bit-g32 --build --sync-siblings
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time
import tomllib
from typing import Any, Iterator, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from heylook_llm.providers.common.steering_axes import (  # noqa: E402
    DEFAULT_MAX_TOTAL_REL_NORM as DEFAULT_POST_LAYER_MAX_TOTAL_REL_NORM,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_MIN_WEIGHT,
    DEFAULT_SINGLE_AXIS_REL_NORM as DEFAULT_POST_LAYER_SINGLE_AXIS_REL_NORM,
    STEERING_AXES_FORMAT,
    WRITE_SITE_POST_LAYER,
    WRITE_SITE_PRE_GR_WRITE_ATTN,
    _extract_model_arch_facts,
    _is_non_generation_mlx_config,
    public_steering_contract,
    resolve_mlx_steering_axes_source,
)

DEFAULT_BAND: tuple[int, int] = (16, 256)
DEFAULT_FUNCTIONALS: tuple[str, ...] = ("entropy", "selfrep", "eos")
# Scaled relative to the single attention sublayer branch norm (typically 10-20x smaller
# than the 4-branch residual stream on Qwen4). Per-axis KL calibration sets layer_scales
# so slider weight w = +/-1.0 lands on TARGET_CALIBRATION_KL nats per axis.
DEFAULT_SINGLE_AXIS_REL_NORM = 1.35
DEFAULT_MAX_TOTAL_REL_NORM = 2.80
DEFAULT_TARGET_KL = 0.05
DEFAULT_FOCUS_PULLBACK_RANK = 16
RANDOM_SEED = 20261210
N_RANDOM_CONTROLS = 3

# English function words excluded from content-only selfrep so anti_loop targets
# lexical/phrase repetition rather than grammar glue or punctuation.
_SELFREP_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "been", "being", "have", "has", "had", "not", "but", "you", "your", "yours",
        "they", "them", "their", "theirs", "will", "would", "could", "should", "can",
        "may", "might", "shall", "into", "onto", "about", "over", "under", "more",
        "most", "some", "such", "than", "then", "there", "here", "when", "where",
        "what", "which", "who", "whom", "whose", "why", "how", "all", "any", "both",
        "each", "few", "other", "only", "also", "just", "very", "even", "still",
        "because", "while", "after", "before", "through", "between", "during",
        "without", "within", "since", "until", "its", "our", "ours", "his", "her",
        "hers", "she", "him", "one", "two", "out", "off", "too", "yet", "nor",
        "does", "did", "done", "doing", "now", "well", "much", "many", "like",
    }
)

# Functional -> (Kotodama vector symbol, served axis name, sign multiplier).
# +selfrep raises self-repetition mass, so +anti_loop = -Vrepperp suppresses loops.
FUNCTIONAL_SPEC: dict[str, tuple[str, str, float]] = {
    "entropy": ("V7", "entropy", 1.0),
    "selfrep": ("Vrep", "anti_loop", -1.0),
    "eos": ("Veos", "brevity", 1.0),
    "margin": ("Vmargin", "margin", 1.0),
    "repmass": ("Vrepmass", "anti_repmass", -1.0),
    "loglik": ("Vll", "loglik", 1.0),
    "typdev": ("Vtyp", "typdev", 1.0),
}

# 32 domain-diverse neutral prompts across 8 genres (4 per genre).
# Even indices feed the covariance (`sigma`) split; odd indices feed the `grad` split.
DEFAULT_PROMPTS: tuple[str, ...] = (
    # Systems & infrastructure
    "Explain how TCP congestion control adapts its window size when packet loss occurs.",
    "Walk through what happens on disk during a SQLite WAL checkpoint and why readers do not block.",
    "Compare write-through, write-back, and write-around CPU cache policies with concrete failure modes.",
    "How does a modern copying garbage collector avoid long stop-the-world pauses?",
    # Programming & algorithms
    "Write a concise explanation and Python example of an iterative topological sort with cycle detection.",
    "Explain how a B+ tree handles node splits during sequential versus random key insertions.",
    "Why do lock-free ring buffers rely on acquire-release memory ordering instead of relaxed atomics?",
    "Describe how to design an idempotent retry loop with jittered exponential backoff for an API worker.",
    # Quantitative & physics reasoning
    "Explain intuitively why the coupon collector problem scales like n log n rather than linearly.",
    "Why does increasing the altitude of a circular orbit decrease the satellite's orbital speed?",
    "Explain Bayes' theorem through a concrete medical screening test with a low base rate.",
    "Why does a bicycle stay upright more easily at speed than when moving very slowly?",
    # Technical critique & planning
    "Outline the main architectural tradeoffs between a modular monolith and microservices for a small team.",
    "What are the most common failure modes when migrating a live relational database schema with zero downtime?",
    "Give practical criteria for deciding when a Python service actually needs to be rewritten in a compiled language.",
    "How would you structure a postmortem for a cascading cache-stampede outage so the follow-up actions stick?",
    # Creative prose & narrative
    "Write a short opening scene set at a rain-soaked coastal ferry terminal just before the last boat leaves.",
    "Describe a bustling night market through the perspective of a retired watchmaker looking for a spare spring.",
    "Write a quiet dialogue between two astronauts noticing an unexpected reflection on the cupola glass.",
    "Describe an autumn storm rolling across a high desert canyon without using weather cliches.",
    # Practical craft & everyday science
    "Explain the chemistry behind why dark roast coffee tastes less acidic and more bitter than light roast.",
    "What changes inside bread dough during an overnight cold fermentation in the refrigerator?",
    "Why do cast-iron skillets hold heat evenly once preheated, even though iron conducts heat worse than aluminum?",
    "Explain how room acoustics and speaker placement affect bass response more than amplifier specs.",
    # Science, biology & history
    "Explain how myelination speeds up action potentials along an axon via saltatory conduction.",
    "How did the invention of the marine chronometer solve the problem of determining longitude at sea?",
    "Explain why optical diffraction places a fundamental limit on the angular resolution of any telescope.",
    "How do historical linguists reconstruct sounds in a proto-language that left no written records?",
    # Analytical Q&A & comparisons
    "Compare the strengths and blind spots of randomized controlled trials versus natural experiments.",
    "Why do large public infrastructure projects routinely underestimate both schedule and cost?",
    "What distinguishes a strong falsifiable scientific hypothesis from a post-hoc explanation?",
    "Explain how survivorship bias distorts lessons drawn from studying only successful companies.",
)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def resolve_mlx_model_dir(model_or_path: str, *, repo_root: Path = REPO) -> Path:
    """Resolve either an explicit directory path or a served MLX model ID from heylook.toml."""
    candidate = Path(model_or_path).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    from heylook_llm.mlx_overlay import activate_all_overlays
    from heylook_llm.model_registry import discover, merge_discovered

    activate_all_overlays(log=False)
    cfg_file = repo_root / "heylook.toml"
    if cfg_file.is_file():
        data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        for entry in merge_discovered(data, discover(data)).get("models", []):
            if entry.get("id") == model_or_path:
                raw_mp = (entry.get("config") or {}).get("model_path")
                if raw_mp:
                    resolved = Path(str(raw_mp)).expanduser()
                    if resolved.is_dir():
                        return resolved.resolve()
    raise FileNotFoundError(
        f"Could not resolve MLX model directory {model_or_path!r} on disk or in heylook.toml"
    )


def inspect_egv_status(model_dir: Path) -> dict[str, Any]:
    """Inspect a checkpoint's steering pack metadata offline (zero MLX imports)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type, hidden_size, num_layers = _extract_model_arch_facts(cfg)
    resolved = resolve_mlx_steering_axes_source(model_dir, cfg)
    public = public_steering_contract(resolved)
    sidecar = model_dir / "steering_axes" / "model.safetensors"
    diag_path = model_dir / "steering_axes" / "egv_diagnostics.json"
    return {
        "model_dir": str(model_dir),
        "model_type": model_type,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "supports_steering": resolved is not None,
        "steering_source": resolved["source"] if resolved else None,
        "write_site": resolved.get("write_site") if resolved else None,
        "sidecar_present": sidecar.is_file(),
        "sidecar_bytes": sidecar.stat().st_size if sidecar.is_file() else 0,
        "diagnostics_present": diag_path.is_file(),
        "engine_steering": public,
    }


def unit_vec(x: np.ndarray) -> np.ndarray:
    """Return a float32 unit vector; raise on non-finite or near-zero norm."""
    arr = np.asarray(x, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n <= 1e-12:
        raise ValueError(f"EGV vector has zero or non-finite norm ({n})")
    return (arr / n).astype(np.float32)


def fit_band_basis(
    activations: np.ndarray,
    *,
    band: tuple[int, int] = DEFAULT_BAND,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute descending covariance eigenvalues, band basis ``U[:, lo:hi]``, and median L2 norm."""
    X = np.asarray(activations, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"activations must be 2-D with >= 2 rows, got {X.shape}")
    n, d = X.shape
    lo, hi = int(band[0]), int(band[1])
    if not (0 <= lo < hi <= d):
        raise ValueError(f"band ({lo}, {hi}) outside [0, {d}]")
    mu = X.mean(axis=0)
    centered = X - mu
    cov = (centered.T @ centered) / max(n - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    med_norm = float(np.median(np.linalg.norm(X, axis=1)))
    return evals, evecs[:, lo:hi], med_norm


def project_band_orthogonal_to_subspace(
    U: np.ndarray,
    V_forbidden: np.ndarray,
    *,
    tol: float = 1e-6,
) -> np.ndarray:
    """Return an orthonormal basis for ``span(U)`` projected orthogonal to ``V_forbidden``.

    Used for SKOP focus-key pullback: removes directions aligned with the next
    QSA layer's top key/indexer singular vectors while staying strictly inside
    the safe covariance rank band ``U``.
    """
    U64 = np.asarray(U, dtype=np.float64)
    V64 = np.asarray(V_forbidden, dtype=np.float64)
    if V64.size == 0 or V64.shape[1] == 0:
        return U64
    if V64.ndim != 2 or V64.shape[0] != U64.shape[0]:
        raise ValueError(
            f"Subspace shape mismatch: U={U64.shape}, V_forbidden={V64.shape}"
        )
    # Orthonormalize V_forbidden first so projection is exact even if caller passed raw rows.
    Q_forb, _ = np.linalg.qr(V64, mode="reduced")
    U_proj = U64 - Q_forb @ (Q_forb.T @ U64)
    # Use SVD rather than QR so near-null projected columns are cleanly dropped.
    u_svd, s_svd, _ = np.linalg.svd(U_proj, full_matrices=False)
    keep = s_svd > tol
    if not np.any(keep):
        raise ValueError("Forbidden subspace annihilated the entire covariance band")
    return u_svd[:, keep]


def _dequantize_linear_weight_np(mod: Any) -> Optional[np.ndarray]:
    """Return float64 weight matrix ``[out_dim, in_dim]`` for a quantized or dense MLX linear."""
    import mlx.core as mx

    weight = getattr(mod, "weight", None)
    if weight is None:
        return None
    scales = getattr(mod, "scales", None)
    if scales is not None:
        biases = getattr(mod, "biases", None)
        gs = int(getattr(mod, "group_size", 64) or 64)
        bits = int(getattr(mod, "bits", 8) or 8)
        w = mx.dequantize(weight, scales, biases, group_size=gs, bits=bits).astype(mx.float32)
    else:
        w = weight.astype(mx.float32)
    mx.eval(w)
    arr = np.asarray(w, dtype=np.float64)
    return arr if arr.ndim == 2 else None


def _extract_next_qsa_focus_subspace(
    qmodel: Any,
    site: int,
    *,
    rank: int,
) -> tuple[Optional[int], Optional[np.ndarray]]:
    """Extract top-``rank`` right singular vectors of the next QSA layer's key/indexer projections."""
    if rank <= 0:
        return None, None
    layers = qmodel.layers
    next_qsa: Optional[int] = None
    for idx in range(site + 1, len(layers)):
        if not getattr(layers[idx], "is_linear", True):
            next_qsa = idx
            break
    if next_qsa is None:
        return None, None

    attn = getattr(layers[next_qsa], "self_attn", None)
    if attn is None:
        return None, None

    hidden_dim = int(qmodel.args.hidden_size)
    blocks: list[np.ndarray] = []
    for sub in (
        getattr(attn, "k_proj", None),
        getattr(getattr(attn, "indexer", None), "index_qk_proj", None),
    ):
        if sub is None:
            continue
        W = _dequantize_linear_weight_np(sub)
        if W is None or W.shape[1] != hidden_dim:
            continue
        frob = float(np.linalg.norm(W))
        if frob > 1e-12:
            blocks.append(W / frob)

    if not blocks:
        return None, None

    stacked = np.concatenate(blocks, axis=0)
    _, _, vt = np.linalg.svd(stacked, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    return next_qsa, vt[:k, :].T  # [hidden_dim, k]


def _invert_tanh_scale(
    target_rel_eff: float,
    *,
    single_axis_rel_norm: float,
    max_total_rel_norm: float,
) -> float:
    """Invert ``steering_axes``'s smooth tanh norm cap so ``w = 1.0`` lands on ``target_rel_eff``."""
    cap = float(max_total_rel_norm)
    eff = max(1e-6, min(float(target_rel_eff), 0.96 * cap))
    rel_raw = cap * math.atanh(eff / cap)
    return float(rel_raw / max(float(single_axis_rel_norm), 1e-8))


def _is_content_token_text(piece: str) -> bool:
    """True for substantive lexical tokens (excludes whitespace, punctuation, short glue, stopwords)."""
    if not piece:
        return False
    # Strip BPE space prefixes (SentencePiece U+2581, GPT-2 U+0120) and whitespace.
    cleaned = piece.replace("\u2581", " ").replace("\u0120", " ").strip()
    if not cleaned:
        return False
    # Strip surrounding punctuation/markdown wrappers.
    core = cleaned.strip(".,;:!?\"'()[]{}-—–/*_~<>`#$%^&+=|\\")
    if len(core) < 3:
        return False
    alpha_count = sum(1 for ch in core if ch.isalpha())
    if alpha_count < 2:
        return False
    if core.lower() in _SELFREP_STOPWORDS:
        return False
    return True


def _build_content_token_set(tokenizer: Any, token_ids: Sequence[int]) -> Optional[set[int]]:
    """Precompute the subset of ``token_ids`` whose decoded text is a content word."""
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None
    allowed: set[int] = set()
    for tid in set(int(t) for t in token_ids):
        try:
            piece = decode_fn([tid])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(piece, str) and _is_content_token_text(piece):
            allowed.add(tid)
    return allowed


def egv_diagnostics(G: np.ndarray, U: np.ndarray) -> dict[str, Any]:
    """Kotodama EGV diagnostics: ``band_mass``, ``pairwise_cos``, ``agree``, ``raw_norm``."""
    G64 = np.asarray(G, dtype=np.float64)
    U64 = np.asarray(U, dtype=np.float64)
    g = G64.mean(axis=0)
    raw_norm = float(np.linalg.norm(g))
    B = G64 @ U64
    B_norms = np.clip(np.linalg.norm(B, axis=1, keepdims=True), 1e-30, None)
    Bu = B / B_norms
    ref = U64.T @ g
    band_norm = float(np.linalg.norm(ref))
    band_mass = band_norm / max(raw_norm, 1e-30)
    n_seq = len(G64)
    agree_count = int((B @ ref > 0.0).sum())
    if n_seq > 1:
        iu = np.triu_indices(n_seq, 1)
        pairwise_cos = float((Bu @ Bu.T)[iu].mean())
    else:
        pairwise_cos = float("nan")
    return {
        "band_mass": round(band_mass, 4),
        "pairwise_cos": round(pairwise_cos, 4) if math.isfinite(pairwise_cos) else None,
        "agree": f"{agree_count}/{n_seq}",
        "agree_frac": round(agree_count / max(n_seq, 1), 4),
        "raw_norm": round(raw_norm, 6),
        "band_norm": round(band_norm, 6),
    }


def orthogonalize_egv_bank(
    raw_grads: dict[str, np.ndarray],
    U: np.ndarray,
    *,
    median_norm: float,
    seed: int = RANDOM_SEED,
    f_means: Optional[dict[str, float]] = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Project gradients into band ``U``, Gram-Schmidt orthogonalize, and emit diagnostics.

    Returns ``(axis_vectors, site_diag)`` where ``axis_vectors`` maps served axis names
    (``entropy``, ``anti_loop``, ``brevity``, ...) to unit float32 vectors oriented so
    positive slider weights move the named behavior upward.
    """
    U64 = np.asarray(U, dtype=np.float64)
    names = list(raw_grads.keys())
    band_vecs: dict[str, np.ndarray] = {}
    diag: dict[str, dict[str, Any]] = {}
    mean_grads: dict[str, np.ndarray] = {}

    for k in names:
        Gk = np.asarray(raw_grads[k], dtype=np.float64)
        g = Gk.mean(axis=0)
        mean_grads[k] = g
        band_vecs[k] = unit_vec(U64 @ (U64.T @ g))
        d_k = egv_diagnostics(Gk, U64)
        if f_means and k in f_means:
            d_k["F_mean"] = round(float(f_means[k]), 5)
        diag[FUNCTIONAL_SPEC[k][0]] = d_k

    cos_pairs = {
        f"{FUNCTIONAL_SPEC[a][0]}·{FUNCTIONAL_SPEC[b][0]}": round(
            float(band_vecs[a].astype(np.float64) @ band_vecs[b].astype(np.float64)), 4
        )
        for a, b in combinations(names, 2)
    }

    perp_vecs: dict[str, np.ndarray] = {}
    perp_meta: dict[str, dict[str, float]] = {}

    if "entropy" in band_vecs:
        v7 = band_vecs["entropy"].astype(np.float64)
        perp_vecs["entropy"] = band_vecs["entropy"]

        for k in names:
            if k == "entropy":
                continue
            vk = band_vecs[k].astype(np.float64)
            c1 = float(vk @ v7)
            r1 = vk - c1 * v7
            pn1 = float(np.linalg.norm(r1))
            if pn1 < 1e-6:
                raise ValueError(f"{FUNCTIONAL_SPEC[k][0]} collapses onto V7 (residual {pn1:.2e})")
            u1 = unit_vec(r1)
            perp_vecs[k] = u1
            perp_meta[FUNCTIONAL_SPEC[k][0]] = {
                "cos_to_V7": round(c1, 4),
                "perp_residual_fraction": round(pn1, 4),
            }

        if "selfrep" in band_vecs:
            vrep_perp = perp_vecs["selfrep"].astype(np.float64)
            for k in names:
                if k in ("entropy", "selfrep"):
                    continue
                vk = band_vecs[k].astype(np.float64)
                r = vk - float(vk @ v7) * v7
                c2 = float(r @ vrep_perp)
                r2 = r - c2 * vrep_perp
                pn2 = float(np.linalg.norm(r2))
                if pn2 < 1e-6:
                    raise ValueError(
                        f"{FUNCTIONAL_SPEC[k][0]} collapses onto span(V7, Vrepperp) (residual {pn2:.2e})"
                    )
                perp_vecs[k] = unit_vec(r2)
                pn1 = perp_meta[FUNCTIONAL_SPEC[k][0]]["perp_residual_fraction"]
                perp_meta[FUNCTIONAL_SPEC[k][0]].update(
                    {
                        "cos_perp_to_Vrepperp": round(c2 / max(pn1, 1e-12), 4),
                        "perp2_residual_fraction": round(pn2, 4),
                    }
                )
    else:
        for k in names:
            perp_vecs[k] = band_vecs[k]

    # Random matched-support controls in the exact same covariance band U.
    rng = np.random.default_rng(seed)
    rnd = [unit_vec(U64 @ rng.standard_normal(U64.shape[1])) for _ in range(N_RANDOM_CONTROLS)]
    rand_cos = {
        f"Rband{i}·{FUNCTIONAL_SPEC[k][0]}": round(
            float(r.astype(np.float64) @ band_vecs[k].astype(np.float64)), 4
        )
        for i, r in enumerate(rnd, 1)
        for k in names
    }

    axis_vectors: dict[str, np.ndarray] = {}
    first_order_response: dict[str, float] = {}
    for k in names:
        _sym, axis_name, sign = FUNCTIONAL_SPEC[k]
        signed_vec = unit_vec(sign * perp_vecs[k].astype(np.float64))
        axis_vectors[axis_name] = signed_vec
        # First-order dF / d(alpha) when adding alpha * median_norm * signed_vec.
        first_order_response[axis_name] = round(
            float(median_norm * (signed_vec.astype(np.float64) @ mean_grads[k])), 5
        )

    axis_cos = {
        f"{a}·{b}": round(
            float(axis_vectors[a].astype(np.float64) @ axis_vectors[b].astype(np.float64)), 6
        )
        for a, b in combinations(axis_vectors.keys(), 2)
    }

    site_diag = {
        "diagnostics": diag,
        "cos": cos_pairs,
        "perp": perp_meta,
        "axis_cos": axis_cos,
        "first_order_dF_per_alpha": first_order_response,
        "random_cos": rand_cos,
        "max_abs_random_cos": round(max((abs(v) for v in rand_cos.values()), default=0.0), 4),
    }
    return axis_vectors, site_diag


def default_qsa_sites(model_cfg: dict[str, Any]) -> list[int]:
    """Pick the single mid-upper QSA layer (~67.5% depth, e.g. L27/40 on Qwen4)."""
    tc = model_cfg.get("text_config") if isinstance(model_cfg.get("text_config"), dict) else model_cfg
    layer_types = tc.get("layer_types")
    num_layers = int(tc.get("num_hidden_layers") or 0)
    if isinstance(layer_types, list) and layer_types:
        full_attn = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        candidates = full_attn or [i for i, lt in enumerate(layer_types) if lt != "linear_attention"]
        if candidates:
            target = 0.675 * (len(layer_types) - 1)
            best = min(candidates, key=lambda i: abs(i - target))
            return [best]
    if num_layers > 0:
        return [int(round(0.675 * (num_layers - 1)))]
    return [27]


def _resolve_stop_token_ids(tokenizer: Any, model_cfg: dict[str, Any]) -> tuple[int, ...]:
    stops: set[int] = set()
    for candidate in (
        getattr(tokenizer, "eos_token_id", None),
        model_cfg.get("eos_token_id"),
        (model_cfg.get("text_config") or {}).get("eos_token_id")
        if isinstance(model_cfg.get("text_config"), dict)
        else None,
    ):
        if isinstance(candidate, int) and candidate >= 0:
            stops.add(int(candidate))
        elif isinstance(candidate, (list, tuple, set)):
            for tid in candidate:
                if isinstance(tid, int) and tid >= 0:
                    stops.add(int(tid))

    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<turn|>"):
            try:
                ids = encode_fn(tok_str, add_special_tokens=False)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int) and ids[0] >= 0:
                stops.add(int(ids[0]))
    if not stops:
        raise ValueError("Could not resolve any stop/EOS token IDs for f_eos")
    return tuple(sorted(stops))


@dataclass
class SampledSeq:
    split: str
    prompt_idx: int
    p: int
    ids: list[int]


def _save_samples(path: Path, seqs: Sequence[SampledSeq], tokenizer: Any) -> None:
    lines: list[str] = []
    for s in seqs:
        text = tokenizer.decode(s.ids[s.p :]) if hasattr(tokenizer, "decode") else ""
        lines.append(
            json.dumps(
                {
                    "split": s.split,
                    "prompt_idx": s.prompt_idx,
                    "p": s.p,
                    "ids": s.ids,
                    "text": text,
                },
                ensure_ascii=False,
            )
        )
    _atomic_write_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))


def _load_samples(
    path: Path,
    *,
    think_close_id: Optional[int] = None,
    max_total_len: int = 768,
    max_new: int = 192,
    min_new: int = 32,
) -> tuple[list[SampledSeq], list[SampledSeq]]:
    """Load disjoint ``(sigma, grad)`` splits from JSONL or post-``</think>`` rollout JSON.

    When pointed at a rollout archive (a JSON list of records containing ``ids``,
    ``prompt_len``, and optional ``refused`` / ``answer_tokens``), slices each
    non-refused rollout so ``p`` sits right after ``</think>`` (matching
    ``apply_in_thinking = False`` in production) and partitions alternating rows
    into disjoint ``sigma`` and ``grad`` halves.
    """
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        rows = json.loads(raw)
        usable: list[tuple[int, int, list[int]]] = []
        for idx, row in enumerate(rows):
            if row.get("refused"):
                continue
            ids = [int(x) for x in (row.get("ids") or [])]
            p = int(row.get("prompt_len") or 0)
            if not ids or p <= 0 or p >= len(ids):
                continue
            if think_close_id is not None and think_close_id in ids[p:]:
                close_pos = ids.index(think_close_id, p)
                ans_start = close_pos + 1
            else:
                ans_start = p
            ans_ids = ids[ans_start:]
            if len(ans_ids) < min_new:
                continue
            if max_new > 0 and len(ans_ids) > max_new:
                ans_ids = ans_ids[:max_new]
            prefix_ids = ids[:ans_start]
            if max_total_len > 0 and len(prefix_ids) + len(ans_ids) > max_total_len:
                # Preserve the prompt/think prefix only when it fits; skip huge runaway thinks.
                continue
            usable.append((idx, len(prefix_ids), prefix_ids + ans_ids))
        if len(usable) < 2:
            raise ValueError(
                f"Rollout archive {path} yielded only {len(usable)} post-think sequences >= {min_new} tokens"
            )
        sig = [
            SampledSeq(split="sigma", prompt_idx=i, p=p_i, ids=seq_ids)
            for k, (i, p_i, seq_ids) in enumerate(usable)
            if k % 2 == 0
        ]
        grd = [
            SampledSeq(split="grad", prompt_idx=i, p=p_i, ids=seq_ids)
            for k, (i, p_i, seq_ids) in enumerate(usable)
            if k % 2 == 1
        ]
        return sig, grd

    sig: list[SampledSeq] = []
    grd: list[SampledSeq] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        item = SampledSeq(
            split=str(row["split"]),
            prompt_idx=int(row["prompt_idx"]),
            p=int(row["p"]),
            ids=[int(x) for x in row["ids"]],
        )
        if item.split == "sigma":
            sig.append(item)
        elif item.split == "grad":
            grd.append(item)
    return sig, grd


@contextmanager
def _qwen4_differentiable_context(qmodel: Any) -> Iterator[None]:
    """Route non-differentiable custom Metal kernels to exact MLX equivalents during mx.grad."""
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import language as q35_lang
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from mlx_vlm.models.qwen4_exp import qsa_kernel as q4_qsa

    orig_gdu = q35_lang.gated_delta_update
    orig_row_proj = q4_lang._row_invariant_quantized_projection
    orig_plan = q4_qsa.select_qsa_execution_plan

    fa_layer = qmodel.layers[getattr(qmodel, "fa_idx", 0)]
    indexer = getattr(getattr(fa_layer, "self_attn", None), "indexer", None)
    indexer_cls = type(indexer) if indexer is not None else None
    orig_build_mask = getattr(indexer_cls, "build_mask", None) if indexer_cls is not None else None

    def _diff_gdu(*args, **kwargs):
        kwargs["use_kernel"] = False
        return orig_gdu(*args, **kwargs)

    def _diff_build_mask(self_idx, selection):
        selection.selected_blocks = mx.stop_gradient(selection.selected_blocks)
        return mx.stop_gradient(orig_build_mask(self_idx, selection))

    q35_lang.gated_delta_update = _diff_gdu
    q4_lang._row_invariant_quantized_projection = lambda linear, x: linear(x)
    q4_qsa.select_qsa_execution_plan = lambda *args, **kwargs: q4_qsa.QSAExecutionPlan.DENSE_MASKED
    if indexer_cls is not None and orig_build_mask is not None:
        indexer_cls.build_mask = _diff_build_mask

    try:
        yield
    finally:
        q35_lang.gated_delta_update = orig_gdu
        q4_lang._row_invariant_quantized_projection = orig_row_proj
        q4_qsa.select_qsa_execution_plan = orig_plan
        if indexer_cls is not None and orig_build_mask is not None:
            indexer_cls.build_mask = orig_build_mask


def _prepare_selfrep_tables(
    ids: list[int],
    p: int,
    *,
    include_prompt: bool = False,
    allowed_ids: Optional[set[int]] = None,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute compact gather indices and seen-mask for selfrep / repmass (zero scatter in VJP)."""
    t_len = len(ids)
    start = p - 1 if include_prompt else p
    if t_len - 1 <= start:
        return None
    prompt_set = set(ids[:p])
    gen = ids[start : t_len - 1]
    if include_prompt:
        cand = set(ids[: t_len - 1])
    else:
        cand = {tid for tid in gen if tid not in prompt_set}
    if allowed_ids is not None:
        cand = {tid for tid in cand if tid in allowed_ids}
    unique_ids = sorted(cand)
    if not unique_ids:
        return None

    id_to_col = {tid: j for j, tid in enumerate(unique_ids)}
    n_steps = len(gen)
    n_cols = len(unique_ids)
    seen = np.zeros((n_steps, n_cols), dtype=np.float32)
    cur = np.zeros(n_cols, dtype=np.float32)
    if include_prompt:
        for tid in prompt_set:
            j = id_to_col.get(tid)
            if j is not None:
                cur[j] = 1.0
    ok_rows: list[int] = []
    for step_i, tid in enumerate(gen):
        j = id_to_col.get(tid)
        if j is not None:
            cur[j] = 1.0
        seen[step_i] = cur
        if cur.sum() > 0.0:
            ok_rows.append(step_i)
    if not ok_rows:
        return None
    return (
        np.asarray(unique_ids, dtype=np.int32),
        seen[ok_rows],
        np.asarray(ok_rows, dtype=np.int32),
    )


def _eval_functional_mx(
    name: str,
    logits: Any,  # float32 mx.array [T, V]
    ids: list[int],
    p: int,
    *,
    stop_ids_mx: Any,
    selfrep_cache: Optional[tuple[Any, Any, Any]] = None,
    repmass_cache: Optional[tuple[Any, Any, Any]] = None,
) -> Any:
    """Compute differentiable scalar MLX functional on ``logits[T, V]`` (float32)."""
    import mlx.core as mx

    t_len = len(ids)
    if name == "entropy":
        sub = logits[p:]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        return mx.mean(-mx.sum(mx.exp(lp) * lp, axis=-1))

    if name == "selfrep":
        if selfrep_cache is None:
            raise ValueError("selfrep requires >= 1 generated non-prompt token")
        u_ids_mx, seen_mx, ok_mx = selfrep_cache
        sub = logits[p : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        ok_lp = mx.take(lp, ok_mx, axis=0)
        sub_p = mx.exp(mx.take(ok_lp, u_ids_mx, axis=-1))
        return mx.mean(mx.sum(sub_p * seen_mx, axis=-1))

    if name == "repmass":
        if repmass_cache is None:
            raise ValueError("repmass requires >= 1 generated token")
        u_ids_mx, seen_mx, ok_mx = repmass_cache
        sub = logits[p - 1 : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        ok_lp = mx.take(lp, ok_mx, axis=0)
        sub_p = mx.exp(mx.take(ok_lp, u_ids_mx, axis=-1))
        return mx.mean(mx.sum(sub_p * seen_mx, axis=-1))

    if name == "eos":
        sub = logits[p - 1 : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        stop_lp = mx.take(lp, stop_ids_mx, axis=-1)
        return mx.mean(mx.logsumexp(stop_lp, axis=-1))

    if name == "margin":
        sub = logits[p - 1 : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        lp_det = mx.stop_gradient(lp)
        top2 = mx.argpartition(lp_det, kth=-2, axis=-1)[:, -2:]
        top2_vals = mx.take_along_axis(lp, top2, axis=-1)
        hi = mx.maximum(top2_vals[:, 0], top2_vals[:, 1])
        lo = mx.minimum(top2_vals[:, 0], top2_vals[:, 1])
        return mx.mean(hi - lo)

    if name == "loglik":
        sub = logits[p - 1 : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        tgt = mx.array(ids[p:], dtype=mx.int32)[:, None]
        return mx.mean(mx.take_along_axis(lp, tgt, axis=-1).squeeze(-1))

    if name == "typdev":
        sub = logits[p - 1 : t_len - 1]
        lp = sub - mx.logsumexp(sub, axis=-1, keepdims=True)
        H = -mx.sum(mx.exp(lp) * lp, axis=-1)
        tgt = mx.array(ids[p:], dtype=mx.int32)[:, None]
        surp = -mx.take_along_axis(lp, tgt, axis=-1).squeeze(-1)
        return mx.mean(mx.abs(surp - H))

    raise ValueError(f"Unknown EGV functional: {name!r}")


def _sample_continuations_mlx(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    n_sigma: int,
    n_grad: int,
    max_new: int,
    min_new: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float = 0.05,
    stop_ids: tuple[int, ...],
    seed: int,
    draft_model: Any = None,
    draft_block_size: int = 2,
) -> tuple[list[SampledSeq], list[SampledSeq]]:
    """Sample real stock continuations into disjoint ``sigma`` and ``grad`` splits."""
    import mlx.core as mx
    from mlx_vlm.generate import generate_step

    stop_set = set(stop_ids)
    sigma_prompts = [(i, p) for i, p in enumerate(prompts) if i % 2 == 0]
    grad_prompts = [(i, p) for i, p in enumerate(prompts) if i % 2 == 1]
    if not sigma_prompts or not grad_prompts:
        raise ValueError("Need at least 2 prompts to form disjoint sigma and grad splits")

    def _run_split(
        split_name: str,
        pool: list[tuple[int, str]],
        target_n: int,
        split_seed: int,
    ) -> list[SampledSeq]:
        out: list[SampledSeq] = []
        attempt = 0
        max_attempts = max(target_n * 3, target_n + 8)
        while len(out) < target_n and attempt < max_attempts:
            prompt_idx, user_text = pool[attempt % len(pool)]
            mx.random.seed(split_seed + attempt * 1009)
            attempt += 1

            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            pids = tokenizer.encode(rendered, add_special_tokens=False)
            gen_ids: list[int] = []
            gen_kwargs: dict[str, Any] = {
                "max_tokens": int(max_new),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "min_p": float(min_p),
            }
            if draft_model is not None:
                gen_kwargs["draft_model"] = draft_model
                gen_kwargs["draft_kind"] = "mtp"
                gen_kwargs["draft_block_size"] = int(draft_block_size)

            for tok_id, _lp in generate_step(
                mx.array([pids], dtype=mx.int32),
                model,
                None,
                None,
                **gen_kwargs,
            ):
                tid = int(tok_id)
                if tid in stop_set:
                    break
                gen_ids.append(tid)
            if len(gen_ids) >= min_new:
                out.append(
                    SampledSeq(
                        split=split_name,
                        prompt_idx=prompt_idx,
                        p=len(pids),
                        ids=pids + gen_ids,
                    )
                )
            mx.clear_cache()
        if len(out) < target_n:
            raise RuntimeError(
                f"Split {split_name!r} only collected {len(out)}/{target_n} continuations >= {min_new} tokens"
            )
        return out

    sig = _run_split("sigma", sigma_prompts, n_sigma, seed)
    grd = _run_split("grad", grad_prompts, n_grad, seed + 100003)
    return sig, grd


def _collect_pre_gr_write_branches(
    lm: Any,
    qmodel: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
) -> dict[int, np.ndarray]:
    """Single-pass capture of pre-``GR Write`` attention branch activations at all ``sites``."""
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask

    site_set = set(sites)
    max_site = max(sites)
    buckets: dict[int, list[np.ndarray]] = {s: [] for s in sites}

    for seq in seqs:
        inputs = mx.array([seq.ids], dtype=mx.int32)
        cache = lm.make_cache()
        hidden = mx.tile(qmodel.embed_tokens(inputs), (1, 1, qmodel.args.hc_count))
        fa_mask = _create_qwen4_exp_attention_mask(hidden, cache[qmodel.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache[qmodel.ssm_idx])

        for idx in range(max_site + 1):
            layer = qmodel.layers[idx]
            lmask = ssm_mask if layer.is_linear else fa_mask
            if idx in site_set:
                if "ple" in layer:
                    hidden = hidden + layer.ple(hidden, inputs, cache[idx], lmask)
                mixed_a, hyper_a, inj_a = layer.attn_hyper_connection(hidden)
                if layer.is_linear:
                    branch_a = layer.linear_attn(mixed_a, mask=lmask, cache=cache[idx])
                else:
                    branch_a = layer.self_attn(
                        mixed_a, mask=lmask, cache=cache[idx], position_ids=None
                    )
                gen_b = branch_a[0, seq.p :, :].astype(mx.float32)
                mx.eval(gen_b)
                buckets[idx].append(np.asarray(gen_b, dtype=np.float64))
                if idx < max_site:
                    h_mid = hyper_a + (branch_a[..., None, :] * inj_a[..., None]).reshape(
                        *hyper_a.shape
                    )
                    mixed_m, hyper_m, inj_m = layer.mlp_hyper_connection(h_mid)
                    bm = layer.mlp(mixed_m)
                    hidden = hyper_m + (bm[..., None, :] * inj_m[..., None]).reshape(
                        *hyper_m.shape
                    )
            else:
                hidden = layer(hidden, inputs, lmask, cache[idx], None)
        del cache
        mx.clear_cache()

    return {s: np.concatenate(buckets[s], axis=0) for s in sites}


def _collect_site_gradients(
    lm: Any,
    qmodel: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
    functionals: Sequence[str],
    stop_ids: tuple[int, ...],
    *,
    tokenizer: Any = None,
    content_only_selfrep: bool = True,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, list[float]]]]:
    """Compute exact decode-only pre-``GR Write`` gradients ``dF/d(delta)`` for each site and functional."""
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask

    site_set = set(sites)
    max_site = max(sites)
    stop_ids_mx = mx.array(list(stop_ids), dtype=mx.int32)
    hidden_dim = int(qmodel.args.hidden_size)

    content_ids: Optional[set[int]] = None
    if content_only_selfrep and tokenizer is not None and (
        "selfrep" in functionals or "repmass" in functionals
    ):
        all_tids = [tid for seq in seqs for tid in seq.ids]
        content_ids = _build_content_token_set(tokenizer, all_tids)

    grads: dict[int, dict[str, list[np.ndarray]]] = {
        s: {f: [] for f in functionals} for s in sites
    }
    vals: dict[int, dict[str, list[float]]] = {
        s: {f: [] for f in functionals} for s in sites
    }

    with _qwen4_differentiable_context(qmodel):
        for seq_i, seq in enumerate(seqs):
            t0 = time.perf_counter()
            inputs = mx.array([seq.ids], dtype=mx.int32)
            t_len = len(seq.ids)
            decode_mask = (mx.arange(t_len) >= seq.p).astype(mx.float32)[None, :, None]

            selfrep_cache = None
            if "selfrep" in functionals:
                tbl = _prepare_selfrep_tables(
                    seq.ids, seq.p, include_prompt=False, allowed_ids=content_ids
                )
                if tbl is not None:
                    selfrep_cache = (
                        mx.array(tbl[0], dtype=mx.int32),
                        mx.array(tbl[1], dtype=mx.float32),
                        mx.array(tbl[2], dtype=mx.int32),
                    )
            repmass_cache = None
            if "repmass" in functionals:
                tbl = _prepare_selfrep_tables(
                    seq.ids, seq.p, include_prompt=True, allowed_ids=content_ids
                )
                if tbl is not None:
                    repmass_cache = (
                        mx.array(tbl[0], dtype=mx.int32),
                        mx.array(tbl[1], dtype=mx.float32),
                        mx.array(tbl[2], dtype=mx.int32),
                    )

            # One prefix pass captures frozen (branch_a, hyper_a, inj_a) for all target sites.
            cache_pre = lm.make_cache()
            hidden = mx.tile(qmodel.embed_tokens(inputs), (1, 1, qmodel.args.hc_count))
            fa_mask = _create_qwen4_exp_attention_mask(hidden, cache_pre[qmodel.fa_idx])
            ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache_pre[qmodel.ssm_idx])

            frozen_sites: dict[int, tuple[Any, Any, Any]] = {}
            for idx in range(max_site + 1):
                layer = qmodel.layers[idx]
                lmask = ssm_mask if layer.is_linear else fa_mask
                if idx in site_set:
                    if "ple" in layer:
                        hidden = hidden + layer.ple(hidden, inputs, cache_pre[idx], lmask)
                    mixed_a, hyper_a, inj_a = layer.attn_hyper_connection(hidden)
                    if layer.is_linear:
                        branch_a = layer.linear_attn(mixed_a, mask=lmask, cache=cache_pre[idx])
                    else:
                        branch_a = layer.self_attn(
                            mixed_a, mask=lmask, cache=cache_pre[idx], position_ids=None
                        )
                    mx.eval(branch_a, hyper_a, inj_a)
                    frozen_sites[idx] = (branch_a, hyper_a, inj_a)
                    if idx < max_site:
                        h_mid = hyper_a + (branch_a[..., None, :] * inj_a[..., None]).reshape(
                            *hyper_a.shape
                        )
                        mixed_m, hyper_m, inj_m = layer.mlp_hyper_connection(h_mid)
                        bm = layer.mlp(mixed_m)
                        hidden = hyper_m + (bm[..., None, :] * inj_m[..., None]).reshape(
                            *hyper_m.shape
                        )
                else:
                    hidden = layer(hidden, inputs, lmask, cache_pre[idx], None)
            del cache_pre

            zero_delta = mx.zeros((hidden_dim,), dtype=mx.float32)

            for site in sites:
                branch_a, hyper_a, inj_a = frozen_sites[site]
                layer_s = qmodel.layers[site]
                dmask = decode_mask.astype(branch_a.dtype)

                def _tail_logits(delta: Any) -> Any:
                    tail_cache = lm.make_cache()
                    b_mod = branch_a + dmask * delta.astype(branch_a.dtype)[None, None, :]
                    h = hyper_a + (b_mod[..., None, :] * inj_a[..., None]).reshape(*hyper_a.shape)
                    mixed_m, hyper_m, inj_m = layer_s.mlp_hyper_connection(h)
                    bm = layer_s.mlp(mixed_m)
                    h = hyper_m + (bm[..., None, :] * inj_m[..., None]).reshape(*hyper_m.shape)
                    for idx in range(site + 1, len(qmodel.layers)):
                        ly = qmodel.layers[idx]
                        lmask = ssm_mask if ly.is_linear else fa_mask
                        h = ly(h, inputs, lmask, tail_cache[idx], None)
                    out_h = qmodel.hyper_connection_mixer(h)
                    return lm.lm_head(out_h)[0].astype(mx.float32)

                for fname in functionals:
                    if fname == "selfrep" and selfrep_cache is None:
                        continue
                    if fname == "repmass" and repmass_cache is None:
                        continue

                    def _loss(delta: Any, _fname: str = fname) -> Any:
                        logits = _tail_logits(delta)
                        return _eval_functional_mx(
                            _fname,
                            logits,
                            seq.ids,
                            seq.p,
                            stop_ids_mx=stop_ids_mx,
                            selfrep_cache=selfrep_cache,
                            repmass_cache=repmass_cache,
                        )

                    val, g = mx.value_and_grad(_loss)(zero_delta)
                    mx.eval(val, g)
                    g_np = np.asarray(g, dtype=np.float64)
                    if not np.all(np.isfinite(g_np)):
                        raise FloatingPointError(
                            f"Non-finite EGV gradient for {fname} at L{site} on seq {seq_i}"
                        )
                    grads[site][fname].append(g_np)
                    vals[site][fname].append(float(val.item()))

            del frozen_sites
            mx.clear_cache()
            print(
                f"  [grad {seq_i + 1}/{len(seqs)}] T={t_len} gen={t_len - seq.p} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    stacked = {
        s: {f: np.stack(arrs, axis=0) for f, arrs in fdict.items() if arrs}
        for s, fdict in grads.items()
    }
    return stacked, vals


def _calibrate_axis_kl_scales(
    lm: Any,
    qmodel: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
    axis_names: Sequence[str],
    unit_vectors_np: np.ndarray,       # [K, L, D]
    layer_median_norms_np: np.ndarray, # [L]
    *,
    target_kl: float = DEFAULT_TARGET_KL,
    max_seqs: int = 6,
    min_rel_eff: float = 0.20,
    max_rel_eff: float = 4.50,
    n_bisect: int = 5,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Calibrate per-axis effective relative norm so ``w = +/-1.0`` hits ``target_kl`` nats."""
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask

    cal_seqs = list(seqs[: max(1, int(max_seqs))])
    min_site = min(sites)
    site_to_j = {s: j for j, s in enumerate(sites)}
    l_norm = float(math.sqrt(len(sites)))

    # Pre-run prefix once up to min_site and cache unsteered decode log-probs per seq.
    cached_rows: list[dict[str, Any]] = []
    for seq in cal_seqs:
        inputs = mx.array([seq.ids], dtype=mx.int32)
        t_len = len(seq.ids)
        decode_mask = (mx.arange(t_len) >= seq.p).astype(mx.float32)[None, :, None]
        cache_pre = lm.make_cache()
        hidden = mx.tile(qmodel.embed_tokens(inputs), (1, 1, qmodel.args.hc_count))
        fa_mask = _create_qwen4_exp_attention_mask(hidden, cache_pre[qmodel.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache_pre[qmodel.ssm_idx])

        for idx in range(min_site):
            ly = qmodel.layers[idx]
            lmask = ssm_mask if ly.is_linear else fa_mask
            hidden = ly(hidden, inputs, lmask, cache_pre[idx], None)
        mx.eval(hidden)
        h_start = hidden

        # Baseline tail pass (zero delta) to capture base decode log-probs.
        h_cur = h_start
        for idx in range(min_site, len(qmodel.layers)):
            ly = qmodel.layers[idx]
            lmask = ssm_mask if ly.is_linear else fa_mask
            h_cur = ly(h_cur, inputs, lmask, cache_pre[idx], None)
        base_logits = lm.lm_head(qmodel.hyper_connection_mixer(h_cur))[0, seq.p - 1 : -1, :].astype(mx.float32)
        base_lp = base_logits - mx.logsumexp(base_logits, axis=-1, keepdims=True)
        mx.eval(base_lp)
        del cache_pre

        cached_rows.append(
            {
                "seq": seq,
                "inputs": inputs,
                "decode_mask": decode_mask,
                "fa_mask": fa_mask,
                "ssm_mask": ssm_mask,
                "h_start": h_start,
                "base_lp": base_lp,
            }
        )

    def _mean_kl_for_axis(axis_i: int, signed_rel_eff: float) -> float:
        deltas_by_site: dict[int, Any] = {}
        for s, j in site_to_j.items():
            amp = (float(signed_rel_eff) / l_norm) * float(layer_median_norms_np[j])
            deltas_by_site[s] = mx.array(unit_vectors_np[axis_i, j] * amp, dtype=mx.float32)

        kls: list[float] = []
        for row in cached_rows:
            seq = row["seq"]
            inputs = row["inputs"]
            fa_mask = row["fa_mask"]
            ssm_mask = row["ssm_mask"]
            h = row["h_start"]
            tail_cache = lm.make_cache()
            for idx in range(min_site, len(qmodel.layers)):
                ly = qmodel.layers[idx]
                lmask = ssm_mask if ly.is_linear else fa_mask
                if idx in deltas_by_site:
                    if "ple" in ly:
                        h = h + ly.ple(h, inputs, tail_cache[idx], lmask)
                    mixed_a, hyper_a, inj_a = ly.attn_hyper_connection(h)
                    if ly.is_linear:
                        branch_a = ly.linear_attn(mixed_a, mask=lmask, cache=tail_cache[idx])
                    else:
                        branch_a = ly.self_attn(
                            mixed_a, mask=lmask, cache=tail_cache[idx], position_ids=None
                        )
                    dmask = row["decode_mask"].astype(branch_a.dtype)
                    delta = deltas_by_site[idx].astype(branch_a.dtype)[None, None, :]
                    b_mod = branch_a + dmask * delta
                    h_mid = hyper_a + (b_mod[..., None, :] * inj_a[..., None]).reshape(*hyper_a.shape)
                    mixed_m, hyper_m, inj_m = ly.mlp_hyper_connection(h_mid)
                    bm = ly.mlp(mixed_m)
                    h = hyper_m + (bm[..., None, :] * inj_m[..., None]).reshape(*hyper_m.shape)
                else:
                    h = ly(h, inputs, lmask, tail_cache[idx], None)
            logits = lm.lm_head(qmodel.hyper_connection_mixer(h))[0, seq.p - 1 : -1, :].astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.mean(mx.sum(mx.exp(lp) * (lp - row["base_lp"]), axis=-1))
            mx.eval(kl)
            kls.append(float(kl.item()))
            del tail_cache
        return float(np.mean(kls))

    rel_effs = np.ones((len(axis_names),), dtype=np.float32)
    cal_diag: dict[str, dict[str, float]] = {}

    for i, ax in enumerate(axis_names):
        def _sym_kl(r: float) -> tuple[float, float, float]:
            kp = _mean_kl_for_axis(i, +r)
            kn = _mean_kl_for_axis(i, -r)
            return 0.5 * (kp + kn), kp, kn

        # Probe midpoint 1.35 to establish a tight bracket before bisecting.
        probe_r = min(max_rel_eff, max(min_rel_eff, 1.35))
        kl_mid, kp_mid, kn_mid = _sym_kl(probe_r)
        if kl_mid >= target_kl:
            lo, hi = min_rel_eff, probe_r
            best_r, best_kl, best_kp, best_kn = probe_r, kl_mid, kp_mid, kn_mid
        else:
            lo = probe_r
            hi = min(max_rel_eff, probe_r * 2.0)
            kl_hi, kp_hi, kn_hi = _sym_kl(hi)
            if kl_hi < target_kl and hi < max_rel_eff:
                lo = hi
                hi = max_rel_eff
                kl_hi, kp_hi, kn_hi = _sym_kl(hi)
            best_r, best_kl, best_kp, best_kn = hi, kl_hi, kp_hi, kn_hi
            if kl_hi < target_kl:
                rel_effs[i] = float(hi)
                cal_diag[ax] = {
                    "target_kl": round(float(target_kl), 5),
                    "calibrated_rel_eff": round(float(hi), 4),
                    "kl_mean_w1": round(float(kl_hi), 5),
                    "kl_pos_w1": round(float(kp_hi), 5),
                    "kl_neg_w1": round(float(kn_hi), 5),
                }
                print(
                    f"  [KL cal {ax:10s}] hit cap rel_eff={hi:.3f} -> "
                    f"KL={kl_hi:.4f} (+{kp_hi:.4f}/-{kn_hi:.4f})",
                    flush=True,
                )
                continue

        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            km, kp, kn = _sym_kl(mid)
            best_r, best_kl, best_kp, best_kn = mid, km, kp, kn
            if km < target_kl:
                lo = mid
            else:
                hi = mid

        rel_effs[i] = float(best_r)
        cal_diag[ax] = {
            "target_kl": round(float(target_kl), 5),
            "calibrated_rel_eff": round(float(best_r), 4),
            "kl_mean_w1": round(float(best_kl), 5),
            "kl_pos_w1": round(float(best_kp), 5),
            "kl_neg_w1": round(float(best_kn), 5),
        }
        print(
            f"  [KL cal {ax:10s}] rel_eff={best_r:.3f} -> "
            f"KL={best_kl:.4f} (+{best_kp:.4f}/-{best_kn:.4f})",
            flush=True,
        )

    del cached_rows
    mx.clear_cache()
    return rel_effs, cal_diag


def _single_stream_embed_and_masks(text_model: Any, inputs: Any):
    """Compute initial hidden state, masks, optional per-layer inputs, and KV-sharing indices."""
    h = text_model.embed_tokens(inputs)
    embed_scale = getattr(text_model, "embed_scale", None)
    if embed_scale is not None:
        h = h * embed_scale
    n_layers = len(text_model.layers)

    per_layer_inputs: list[Any] = [None] * n_layers
    if getattr(text_model, "hidden_size_per_layer_input", 0):
        get_pli = getattr(text_model, "get_per_layer_inputs", None)
        proj_pli = getattr(text_model, "project_per_layer_inputs", None)
        if callable(get_pli) and callable(proj_pli):
            pli = proj_pli(h, get_pli(inputs))
            per_layer_inputs = [pli[:, :, i, :] for i in range(n_layers)]

    make_masks = getattr(text_model, "_make_masks", None)
    if callable(make_masks):
        masks = make_masks(h, [None] * n_layers)
    else:
        masks = ["causal"] * n_layers

    raw_prev = getattr(text_model, "previous_kvs", None)
    previous_kvs = list(raw_prev) if raw_prev is not None else list(range(n_layers))
    return h, masks, per_layer_inputs, previous_kvs


def _single_stream_layer_forward(
    layer: Any,
    h: Any,
    mask: Any,
    *,
    per_layer_input: Any = None,
    shared_kv: Any = None,
    offset: Any = None,
) -> tuple[Any, Any, Any]:
    """Run one single-stream decoder layer, preserving optional Gemma 4 ``(kvs, offset)``."""
    if per_layer_input is not None or shared_kv is not None or offset is not None:
        out = layer(
            h,
            mask,
            None,
            per_layer_input=per_layer_input,
            shared_kv=shared_kv,
            offset=offset,
        )
    else:
        out = layer(h, mask=mask, cache=None)
    if isinstance(out, tuple):
        return out[0], out[1], out[2]
    return out, None, None


def _single_stream_logits(lm: Any, text_model: Any, h: Any) -> Any:
    """Project final single-stream hidden states through norm + LM head (+ optional softcap)."""
    import mlx.core as mx

    norm_fn = getattr(text_model, "norm", None)
    if callable(norm_fn):
        h = norm_fn(h)
    logits_fn = getattr(lm, "logits_from_hidden", None)
    if callable(logits_fn):
        logits = logits_fn(h)
    elif hasattr(lm, "lm_head") and lm.lm_head is not None:
        logits = lm.lm_head(h)
    else:
        logits = text_model.embed_tokens.as_linear(h)
    return logits[0].astype(mx.float32)


def _extract_next_single_stream_focus_subspace(
    text_model: Any,
    site: int,
    *,
    rank: int,
) -> tuple[Optional[int], Optional[np.ndarray]]:
    """Extract top-``rank`` right singular vectors of the next full-attention layer's ``k_proj``."""
    if rank <= 0:
        return None, None
    layers = text_model.layers
    next_idx: Optional[int] = None
    for idx in range(site + 1, len(layers)):
        if getattr(layers[idx], "layer_type", "full_attention") == "full_attention":
            next_idx = idx
            break
    if next_idx is None and site + 1 < len(layers):
        next_idx = site + 1
    if next_idx is None:
        return None, None

    attn = getattr(layers[next_idx], "self_attn", None)
    k_proj = getattr(attn, "k_proj", None) if attn is not None else None
    W = _dequantize_linear_weight_np(k_proj) if k_proj is not None else None
    if W is None:
        return None, None
    frob = float(np.linalg.norm(W))
    if frob <= 1e-12:
        return None, None
    _, _, vt = np.linalg.svd(W / frob, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    return next_idx, vt[:k, :].T


def _collect_post_layer_residuals(
    lm: Any,
    text_model: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
) -> dict[int, np.ndarray]:
    """Capture single-stream ``post_layer`` decode residuals on ``sigma`` split."""
    import mlx.core as mx

    max_site = max(sites)
    site_set = set(sites)
    buckets: dict[int, list[np.ndarray]] = {s: [] for s in sites}

    for seq in seqs:
        inputs = mx.array([seq.ids], dtype=mx.int32)
        h, masks, plis, prev_kvs = _single_stream_embed_and_masks(text_model, inputs)
        intermediates: list[tuple[Any, Any]] = [(None, None)] * len(text_model.layers)
        for idx in range(max_site + 1):
            kvs_in, off_in = intermediates[prev_kvs[idx]]
            h, kvs_out, off_out = _single_stream_layer_forward(
                text_model.layers[idx],
                h,
                masks[idx],
                per_layer_input=plis[idx],
                shared_kv=kvs_in,
                offset=off_in,
            )
            intermediates[idx] = (kvs_out, off_out)
            if idx in site_set:
                dec = h[0, seq.p :].astype(mx.float32)
                mx.eval(dec)
                buckets[idx].append(np.asarray(dec, dtype=np.float32))
        mx.clear_cache()

    return {s: np.concatenate(buckets[s], axis=0) for s in sites}


def _collect_post_layer_gradients(
    lm: Any,
    text_model: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
    functionals: Sequence[str],
    stop_ids: tuple[int, ...],
    *,
    tokenizer: Any = None,
    content_only_selfrep: bool = True,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, list[float]]]]:
    """Compute exact decode-only functional gradients w.r.t. ``post_layer`` deltas."""
    import mlx.core as mx

    stop_ids_mx = mx.array(list(stop_ids), dtype=mx.int32)
    max_site = max(sites)
    site_set = set(sites)
    hidden_dim = int(getattr(getattr(text_model, "config", None), "hidden_size", 0) or 0)
    if hidden_dim <= 0:
        hidden_dim = int(text_model.embed_tokens.weight.shape[-1])
    content_ids: Optional[set[int]] = None
    if content_only_selfrep and tokenizer is not None and (
        "selfrep" in functionals or "repmass" in functionals
    ):
        all_tids = [tid for seq in seqs for tid in seq.ids]
        content_ids = _build_content_token_set(tokenizer, all_tids)

    grads: dict[int, dict[str, list[np.ndarray]]] = {
        s: {f: [] for f in functionals} for s in sites
    }
    vals: dict[int, dict[str, list[float]]] = {
        s: {f: [] for f in functionals} for s in sites
    }

    for seq_i, seq in enumerate(seqs):
        t0 = time.perf_counter()
        inputs = mx.array([seq.ids], dtype=mx.int32)
        t_len = len(seq.ids)
        decode_mask = (mx.arange(t_len) >= seq.p).astype(mx.float32)[None, :, None]

        selfrep_cache = None
        if "selfrep" in functionals:
            tbl = _prepare_selfrep_tables(
                seq.ids, seq.p, include_prompt=False, allowed_ids=content_ids
            )
            if tbl is not None:
                selfrep_cache = (
                    mx.array(tbl[0], dtype=mx.int32),
                    mx.array(tbl[1], dtype=mx.float32),
                    mx.array(tbl[2], dtype=mx.int32),
                )
        repmass_cache = None
        if "repmass" in functionals:
            tbl = _prepare_selfrep_tables(
                seq.ids, seq.p, include_prompt=True, allowed_ids=content_ids
            )
            if tbl is not None:
                repmass_cache = (
                    mx.array(tbl[0], dtype=mx.int32),
                    mx.array(tbl[1], dtype=mx.float32),
                    mx.array(tbl[2], dtype=mx.int32),
                )

        h, masks, plis, prev_kvs = _single_stream_embed_and_masks(text_model, inputs)
        intermediates_prefix: list[tuple[Any, Any]] = [(None, None)] * len(text_model.layers)
        frozen_sites: dict[int, tuple[Any, list[tuple[Any, Any]]]] = {}
        for idx in range(max_site + 1):
            kvs_in, off_in = intermediates_prefix[prev_kvs[idx]]
            h, kvs_out, off_out = _single_stream_layer_forward(
                text_model.layers[idx],
                h,
                masks[idx],
                per_layer_input=plis[idx],
                shared_kv=kvs_in,
                offset=off_in,
            )
            intermediates_prefix[idx] = (kvs_out, off_out)
            if idx in site_set:
                h_s = mx.stop_gradient(h)
                mx.eval(h_s)
                snap_inter: list[tuple[Any, Any]] = []
                for kv_pair in intermediates_prefix:
                    kv_t, off_t = kv_pair
                    if kv_t is not None:
                        kv_t = tuple(mx.stop_gradient(x) for x in kv_t)
                    snap_inter.append((kv_t, off_t))
                frozen_sites[idx] = (h_s, snap_inter)

        zero_delta = mx.zeros((hidden_dim,), dtype=mx.float32)

        for site in sites:
            h_site, inter_site = frozen_sites[site]
            dmask = decode_mask.astype(h_site.dtype)

            def _tail_logits(delta: Any) -> Any:
                h_cur = h_site + dmask * delta.astype(h_site.dtype)[None, None, :]
                inter_cur = list(inter_site)
                for idx in range(site + 1, len(text_model.layers)):
                    kvs_in, off_in = inter_cur[prev_kvs[idx]]
                    h_cur, kvs_out, off_out = _single_stream_layer_forward(
                        text_model.layers[idx],
                        h_cur,
                        masks[idx],
                        per_layer_input=plis[idx],
                        shared_kv=kvs_in,
                        offset=off_in,
                    )
                    inter_cur[idx] = (kvs_out, off_out)
                return _single_stream_logits(lm, text_model, h_cur)

            for fname in functionals:
                if fname == "selfrep" and selfrep_cache is None:
                    continue
                if fname == "repmass" and repmass_cache is None:
                    continue

                def _loss(delta: Any, _fname: str = fname) -> Any:
                    logits = _tail_logits(delta)
                    return _eval_functional_mx(
                        _fname,
                        logits,
                        seq.ids,
                        seq.p,
                        stop_ids_mx=stop_ids_mx,
                        selfrep_cache=selfrep_cache,
                        repmass_cache=repmass_cache,
                    )

                val, g = mx.value_and_grad(_loss)(zero_delta)
                mx.eval(val, g)
                g_np = np.asarray(g, dtype=np.float64)
                if not np.all(np.isfinite(g_np)):
                    raise FloatingPointError(
                        f"Non-finite EGV gradient for {fname} at L{site} on seq {seq_i}"
                    )
                grads[site][fname].append(g_np)
                vals[site][fname].append(float(val.item()))

        del frozen_sites
        mx.clear_cache()
        print(
            f"  [grad {seq_i + 1}/{len(seqs)}] T={t_len} gen={t_len - seq.p} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    stacked = {
        s: {f: np.stack(arrs, axis=0) for f, arrs in fdict.items() if arrs}
        for s, fdict in grads.items()
    }
    return stacked, vals


def _calibrate_post_layer_kl_scales(
    lm: Any,
    text_model: Any,
    seqs: Sequence[SampledSeq],
    sites: Sequence[int],
    axis_names: Sequence[str],
    unit_vectors_np: np.ndarray,
    layer_median_norms_np: np.ndarray,
    *,
    target_kl: float = DEFAULT_TARGET_KL,
    max_seqs: int = 6,
    min_rel_eff: float = 0.005,
    max_rel_eff: float = 0.35,
    n_bisect: int = 6,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Calibrate single-stream ``post_layer`` per-axis relative norm so ``w = +/-1.0`` hits ``target_kl``."""
    import mlx.core as mx

    cal_seqs = list(seqs[: max(1, int(max_seqs))])
    min_site = min(sites)
    site_to_j = {s: j for j, s in enumerate(sites)}
    l_norm = float(math.sqrt(len(sites)))

    cached_rows: list[dict[str, Any]] = []
    for seq in cal_seqs:
        inputs = mx.array([seq.ids], dtype=mx.int32)
        t_len = len(seq.ids)
        decode_mask = (mx.arange(t_len) >= seq.p).astype(mx.float32)[None, :, None]
        h, masks, plis, prev_kvs = _single_stream_embed_and_masks(text_model, inputs)
        inter_start: list[tuple[Any, Any]] = [(None, None)] * len(text_model.layers)
        for idx in range(min_site):
            kvs_in, off_in = inter_start[prev_kvs[idx]]
            h, kvs_out, off_out = _single_stream_layer_forward(
                text_model.layers[idx],
                h,
                masks[idx],
                per_layer_input=plis[idx],
                shared_kv=kvs_in,
                offset=off_in,
            )
            inter_start[idx] = (kvs_out, off_out)
        mx.eval(h)
        h_start = h

        h_cur = h_start
        inter_base = list(inter_start)
        for idx in range(min_site, len(text_model.layers)):
            kvs_in, off_in = inter_base[prev_kvs[idx]]
            h_cur, kvs_out, off_out = _single_stream_layer_forward(
                text_model.layers[idx],
                h_cur,
                masks[idx],
                per_layer_input=plis[idx],
                shared_kv=kvs_in,
                offset=off_in,
            )
            inter_base[idx] = (kvs_out, off_out)
        base_logits = _single_stream_logits(lm, text_model, h_cur)[seq.p - 1 : -1, :]
        base_lp = base_logits - mx.logsumexp(base_logits, axis=-1, keepdims=True)
        mx.eval(base_lp)
        cached_rows.append(
            {
                "seq": seq,
                "decode_mask": decode_mask,
                "masks": masks,
                "plis": plis,
                "prev_kvs": prev_kvs,
                "inter_start": inter_start,
                "h_start": h_start,
                "base_lp": base_lp,
            }
        )

    def _mean_kl_for_axis(axis_i: int, signed_rel_eff: float) -> float:
        deltas_by_site: dict[int, Any] = {}
        for s, j in site_to_j.items():
            amp = (float(signed_rel_eff) / l_norm) * float(layer_median_norms_np[j])
            deltas_by_site[s] = mx.array(unit_vectors_np[axis_i, j] * amp, dtype=mx.float32)

        kls: list[float] = []
        for row in cached_rows:
            seq = row["seq"]
            masks = row["masks"]
            plis = row["plis"]
            prev_kvs = row["prev_kvs"]
            inter_cur = list(row["inter_start"])
            h = row["h_start"]
            for idx in range(min_site, len(text_model.layers)):
                kvs_in, off_in = inter_cur[prev_kvs[idx]]
                h, kvs_out, off_out = _single_stream_layer_forward(
                    text_model.layers[idx],
                    h,
                    masks[idx],
                    per_layer_input=plis[idx],
                    shared_kv=kvs_in,
                    offset=off_in,
                )
                inter_cur[idx] = (kvs_out, off_out)
                if idx in deltas_by_site:
                    dmask = row["decode_mask"].astype(h.dtype)
                    delta = deltas_by_site[idx].astype(h.dtype)[None, None, :]
                    h = h + dmask * delta
            logits = _single_stream_logits(lm, text_model, h)[seq.p - 1 : -1, :]
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.mean(mx.sum(mx.exp(lp) * (lp - row["base_lp"]), axis=-1))
            mx.eval(kl)
            kls.append(float(kl.item()))
        return float(np.mean(kls))

    rel_effs = np.full((len(axis_names),), DEFAULT_POST_LAYER_SINGLE_AXIS_REL_NORM, dtype=np.float32)
    cal_diag: dict[str, dict[str, float]] = {}

    for i, ax in enumerate(axis_names):
        def _sym_kl(r: float) -> tuple[float, float, float]:
            kp = _mean_kl_for_axis(i, +r)
            kn = _mean_kl_for_axis(i, -r)
            return 0.5 * (kp + kn), kp, kn

        probe_r = min(max_rel_eff, max(min_rel_eff, 0.04))
        kl_mid, kp_mid, kn_mid = _sym_kl(probe_r)
        if kl_mid >= target_kl:
            lo, hi = min_rel_eff, probe_r
            best_r, best_kl, best_kp, best_kn = probe_r, kl_mid, kp_mid, kn_mid
        else:
            lo = probe_r
            hi = min(max_rel_eff, probe_r * 3.0)
            kl_hi, kp_hi, kn_hi = _sym_kl(hi)
            if kl_hi < target_kl and hi < max_rel_eff:
                lo = hi
                hi = max_rel_eff
                kl_hi, kp_hi, kn_hi = _sym_kl(hi)
            best_r, best_kl, best_kp, best_kn = hi, kl_hi, kp_hi, kn_hi
            if kl_hi < target_kl:
                rel_effs[i] = float(hi)
                cal_diag[ax] = {
                    "target_kl": round(float(target_kl), 5),
                    "calibrated_rel_eff": round(float(hi), 4),
                    "kl_mean_w1": round(float(kl_hi), 5),
                    "kl_pos_w1": round(float(kp_hi), 5),
                    "kl_neg_w1": round(float(kn_hi), 5),
                }
                print(
                    f"  [KL cal {ax:10s}] hit cap rel_eff={hi:.4f} -> "
                    f"KL={kl_hi:.4f} (+{kp_hi:.4f}/-{kn_hi:.4f})",
                    flush=True,
                )
                continue

        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            km, kp, kn = _sym_kl(mid)
            if abs(km - target_kl) < abs(best_kl - target_kl):
                best_r, best_kl, best_kp, best_kn = mid, km, kp, kn
            if km < target_kl:
                lo = mid
            else:
                hi = mid

        rel_effs[i] = float(best_r)
        cal_diag[ax] = {
            "target_kl": round(float(target_kl), 5),
            "calibrated_rel_eff": round(float(best_r), 4),
            "kl_mean_w1": round(float(best_kl), 5),
            "kl_pos_w1": round(float(best_kp), 5),
            "kl_neg_w1": round(float(best_kn), 5),
        }
        print(
            f"  [KL cal {ax:10s}] rel_eff={best_r:.4f} -> "
            f"KL={best_kl:.4f} (+{best_kp:.4f}/-{best_kn:.4f})",
            flush=True,
        )

    return rel_effs, cal_diag


def sync_steering_pack_to_siblings(
    model_dir: Path,
    *,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Copy ``<model_dir>/steering_axes/`` to architecture- and dimension-matched sibling dirs."""
    src_pack = model_dir / "steering_axes"
    if not (src_pack / "model.safetensors").is_file():
        raise FileNotFoundError(f"{model_dir.name!r} has no steering_axes/model.safetensors to sync")

    src_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    src_mt, src_dim, src_layers = _extract_model_arch_facts(src_cfg)
    results: list[dict[str, Any]] = []
    for sib in sorted(model_dir.parent.iterdir(), key=lambda p: p.name.lower()):
        if not sib.is_dir() or sib.resolve() == model_dir.resolve():
            continue
        sib_cfg_path = sib / "config.json"
        if not sib_cfg_path.is_file():
            continue
        try:
            sib_cfg = json.loads(sib_cfg_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if _is_non_generation_mlx_config(sib_cfg, sib):
            continue
        sib_mt, sib_dim, sib_layers = _extract_model_arch_facts(sib_cfg)
        if (sib_mt, sib_dim, sib_layers) != (src_mt, src_dim, src_layers):
            continue
        dest_pack = sib / "steering_axes"
        if (dest_pack / "model.safetensors").is_file() and not overwrite:
            results.append({"sibling": sib.name, "status": "already_present"})
            continue
        dest_pack.mkdir(parents=True, exist_ok=True)
        for fname in ("model.safetensors", "config.json", "egv_diagnostics.json"):
            sfile = src_pack / fname
            if sfile.is_file():
                _atomic_write_bytes(dest_pack / fname, sfile.read_bytes())
        results.append({"sibling": sib.name, "status": "synced"})
    return results


def build_egv_steering_pack(
    model_dir: Path,
    *,
    sites: Optional[Sequence[int]] = None,
    functionals: Sequence[str] = DEFAULT_FUNCTIONALS,
    band: tuple[int, int] = DEFAULT_BAND,
    n_sigma: int = 24,
    n_grad: int = 16,
    max_new: int = 160,
    min_new: int = 32,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.05,
    single_axis_rel_norm: float = DEFAULT_SINGLE_AXIS_REL_NORM,
    max_total_rel_norm: float = DEFAULT_MAX_TOTAL_REL_NORM,
    target_kl: float = DEFAULT_TARGET_KL,
    focus_pullback_rank: int = DEFAULT_FOCUS_PULLBACK_RANK,
    content_only_selfrep: bool = True,
    seed: int = 0,
    samples_path: Optional[Path] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and write an EGV ``pre_gr_write_attn`` steering pack on Metal."""
    out_dir = model_dir / "steering_axes"
    weights_path = out_dir / "model.safetensors"
    if weights_path.is_file() and not overwrite:
        return {
            "status": "already_present",
            "model_dir": str(model_dir),
            "weights_path": str(weights_path),
        }

    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)

    import mlx.core as mx
    from mlx_vlm import load as vlm_load

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type, hidden_size, num_layers = _extract_model_arch_facts(cfg)
    target_sites = sorted(int(s) for s in (sites if sites else default_qsa_sites(cfg)))
    if not target_sites or any(s < 0 or s >= num_layers for s in target_sites):
        raise ValueError(f"Invalid target sites {target_sites} for {num_layers}-layer model")

    func_list = list(dict.fromkeys(functionals))
    for f in func_list:
        if f not in FUNCTIONAL_SPEC:
            raise ValueError(f"Unknown functional {f!r}; expected one of {sorted(FUNCTIONAL_SPEC)}")

    t_load = time.perf_counter()
    model, processor = vlm_load(str(model_dir), lazy=False)
    tokenizer = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    qmodel = lm.model
    is_qwen4_hc = hasattr(qmodel.layers[target_sites[0]], "attn_hyper_connection")
    write_site = WRITE_SITE_PRE_GR_WRITE_ATTN if is_qwen4_hc else WRITE_SITE_POST_LAYER
    if not is_qwen4_hc:
        if single_axis_rel_norm == DEFAULT_SINGLE_AXIS_REL_NORM:
            single_axis_rel_norm = DEFAULT_POST_LAYER_SINGLE_AXIS_REL_NORM
        if max_total_rel_norm == DEFAULT_MAX_TOTAL_REL_NORM:
            max_total_rel_norm = DEFAULT_POST_LAYER_MAX_TOTAL_REL_NORM
    gen_cfg_path = model_dir / "generation_config.json"
    merged_stop_cfg = dict(cfg)
    if gen_cfg_path.is_file():
        try:
            gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            if gcfg.get("eos_token_id") is not None:
                merged_stop_cfg["eos_token_id"] = gcfg["eos_token_id"]
        except ValueError:
            pass
    stop_ids = _resolve_stop_token_ids(tokenizer, merged_stop_cfg)
    print(
        f"Loaded {model_dir.name} ({model_type}, {num_layers}L, D={hidden_size}, write_site={write_site}) in "
        f"{time.perf_counter() - t_load:.2f}s | sites={target_sites} | stops={stop_ids}",
        flush=True,
    )

    # Load optional draft model from model.heylook.toml to speed up continuation sampling.
    draft_model = None
    draft_block_size = 2
    model_toml = model_dir / "model.heylook.toml"
    if model_toml.is_file():
        try:
            mt_data = tomllib.loads(model_toml.read_text(encoding="utf-8"))
            raw_dp = mt_data.get("draft_model_path")
            if raw_dp:
                dp = (model_dir / str(raw_dp)).resolve()
                if dp.is_dir():
                    from mlx_vlm.speculative.drafters import load_drafter

                    loaded_draft = load_drafter(dp)
                    draft_model = loaded_draft[0] if isinstance(loaded_draft, tuple) else loaded_draft
                    draft_block_size = int(mt_data.get("draft_block_size", 2) or 2)
                    print(f"Using MTP drafter from {dp.name} (bs={draft_block_size}) for rollout sampling", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping optional drafter during sampling: {exc}", flush=True)

    # 1. Sample or reuse disjoint sigma / grad continuations.
    think_close_id: Optional[int] = None
    for close_tok in ("</think>", "<channel|>"):
        try:
            tc_ids = tokenizer.encode(close_tok, add_special_tokens=False)
            if len(tc_ids) == 1:
                think_close_id = int(tc_ids[0])
                break
        except Exception:  # noqa: BLE001
            continue

    t_samp = time.perf_counter()
    if samples_path is not None and samples_path.is_file():
        sig_seqs, grd_seqs = _load_samples(
            samples_path,
            think_close_id=think_close_id,
            max_new=max_new,
            min_new=min_new,
        )
        if n_sigma > 0 and len(sig_seqs) > n_sigma:
            sig_seqs = sig_seqs[:n_sigma]
        if n_grad > 0 and len(grd_seqs) > n_grad:
            grd_seqs = grd_seqs[:n_grad]
        print(
            f"Loaded cached samples from {samples_path} ({len(sig_seqs)} sigma, {len(grd_seqs)} grad)",
            flush=True,
        )
    else:
        sig_seqs, grd_seqs = _sample_continuations_mlx(
            model,
            tokenizer,
            DEFAULT_PROMPTS,
            n_sigma=n_sigma,
            n_grad=n_grad,
            max_new=max_new,
            min_new=min_new,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            stop_ids=stop_ids,
            seed=seed,
            draft_model=draft_model,
            draft_block_size=draft_block_size,
        )
        print(
            f"Sampled {len(sig_seqs)} sigma + {len(grd_seqs)} grad continuations in "
            f"{time.perf_counter() - t_samp:.1f}s "
            f"(mean new tok: {np.mean([len(s.ids) - s.p for s in sig_seqs]):.1f} / "
            f"{np.mean([len(s.ids) - s.p for s in grd_seqs]):.1f})",
            flush=True,
        )
        if samples_path is not None:
            _save_samples(samples_path, list(sig_seqs) + list(grd_seqs), tokenizer)
    del draft_model
    mx.clear_cache()

    # 2. Capture target-site covariance spectra on sigma split (+ optional SKOP focus pullback).
    t_spec = time.perf_counter()
    site_acts = (
        _collect_pre_gr_write_branches(lm, qmodel, sig_seqs, target_sites)
        if is_qwen4_hc
        else _collect_post_layer_residuals(lm, qmodel, sig_seqs, target_sites)
    )
    site_basis: dict[int, tuple[np.ndarray, np.ndarray, float, dict[str, Any]]] = {}
    for s in target_sites:
        evals, U, med_norm = fit_band_basis(site_acts[s], band=band)
        focus_meta: dict[str, Any] = {
            "focus_pullback_layer": None,
            "focus_pullback_rank": 0,
            "band_effective_dim": int(U.shape[1]),
        }
        if focus_pullback_rank > 0:
            next_qsa, v_focus = (
                _extract_next_qsa_focus_subspace(qmodel, s, rank=focus_pullback_rank)
                if is_qwen4_hc
                else _extract_next_single_stream_focus_subspace(
                    qmodel, s, rank=focus_pullback_rank
                )
            )
            if v_focus is not None:
                U = project_band_orthogonal_to_subspace(U, v_focus)
                focus_meta = {
                    "focus_pullback_layer": int(next_qsa),
                    "focus_pullback_rank": int(v_focus.shape[1]),
                    "band_effective_dim": int(U.shape[1]),
                }
        site_basis[s] = (evals, U, med_norm, focus_meta)
        lo, hi = band
        var_frac = float(evals[lo:hi].sum() / max(evals.sum(), 1e-30))
        print(
            f"  [sigma L{s}] n_tok={len(site_acts[s])} med_norm={med_norm:.3f} "
            f"band[{lo}:{hi}] var={var_frac:.3f} "
            f"focus_pullback=L{focus_meta['focus_pullback_layer']}(r={focus_meta['focus_pullback_rank']})",
            flush=True,
        )
    print(f"Covariance spectra done in {time.perf_counter() - t_spec:.1f}s", flush=True)

    # 3. Compute exact decode-only functional gradients on disjoint grad split.
    t_grad = time.perf_counter()
    site_grads, site_fvals = (
        _collect_site_gradients(
            lm,
            qmodel,
            grd_seqs,
            target_sites,
            func_list,
            stop_ids,
            tokenizer=tokenizer,
            content_only_selfrep=content_only_selfrep,
        )
        if is_qwen4_hc
        else _collect_post_layer_gradients(
            lm,
            qmodel,
            grd_seqs,
            target_sites,
            func_list,
            stop_ids,
            tokenizer=tokenizer,
            content_only_selfrep=content_only_selfrep,
        )
    )
    print(f"Gradients done in {time.perf_counter() - t_grad:.1f}s", flush=True)

    # 4. Band-project, Gram-Schmidt orthogonalize, and assemble heylook_steering_axes_v1 tensors.
    axis_names = [FUNCTIONAL_SPEC[f][1] for f in func_list]
    k_axes = len(axis_names)
    l_cnt = len(target_sites)

    unit_vectors_np = np.zeros((k_axes, l_cnt, hidden_size), dtype=np.float32)
    layer_scales_np = np.ones((k_axes, l_cnt), dtype=np.float32)
    layer_median_norms_np = np.zeros((l_cnt,), dtype=np.float32)
    layer_indices_np = np.asarray(target_sites, dtype=np.int32)

    sites_diag: dict[str, Any] = {}
    lo, hi = band
    for j, s in enumerate(target_sites):
        evals, U, med_norm, focus_meta = site_basis[s]
        layer_median_norms_np[j] = float(med_norm)
        f_means = {f: float(np.mean(site_fvals[s][f])) for f in func_list if site_fvals[s][f]}
        axis_vecs, s_diag = orthogonalize_egv_bank(
            site_grads[s],
            U,
            median_norm=med_norm,
            seed=RANDOM_SEED + s,
            f_means=f_means,
        )
        for i, ax in enumerate(axis_names):
            unit_vectors_np[i, j, :] = axis_vecs[ax]
        layer_obj = qmodel.layers[s]
        if is_qwen4_hc:
            layer_type_str = "linear_attention" if layer_obj.is_linear else "full_attention"
        else:
            layer_type_str = str(getattr(layer_obj, "layer_type", "full_attention"))
        sites_diag[str(s)] = {
            "layer": s,
            "layer_type": layer_type_str,
            "median_norm": round(med_norm, 4),
            "n_sigma_tokens": int(len(site_acts[s])),
            "n_grad_seqs": int(len(grd_seqs)),
            "band_var_fraction": round(float(evals[lo:hi].sum() / max(evals.sum(), 1e-30)), 4),
            "top_band_var_fraction": round(float(evals[:lo].sum() / max(evals.sum(), 1e-30)), 4),
            **focus_meta,
            **s_diag,
        }

    # 5. Per-axis KL calibration so w = +/-1.0 lands on a consistent KL budget per axis.
    eff_max_total_rel_norm = float(max_total_rel_norm)
    kl_cal_diag: dict[str, Any] = {}
    if target_kl > 0.0:
        t_cal = time.perf_counter()
        rel_effs, kl_cal_diag = (
            _calibrate_axis_kl_scales(
                lm,
                qmodel,
                grd_seqs,
                target_sites,
                axis_names,
                unit_vectors_np,
                layer_median_norms_np,
                target_kl=target_kl,
            )
            if is_qwen4_hc
            else _calibrate_post_layer_kl_scales(
                lm,
                qmodel,
                grd_seqs,
                target_sites,
                axis_names,
                unit_vectors_np,
                layer_median_norms_np,
                target_kl=target_kl,
            )
        )
        eff_max_total_rel_norm = max(eff_max_total_rel_norm, float(2.25 * float(np.max(rel_effs))))
        for i, ax in enumerate(axis_names):
            inv_scale = _invert_tanh_scale(
                float(rel_effs[i]),
                single_axis_rel_norm=single_axis_rel_norm,
                max_total_rel_norm=eff_max_total_rel_norm,
            ) / math.sqrt(l_cnt)
            layer_scales_np[i, :] = float(inv_scale)
            kl_cal_diag[ax]["layer_scale"] = round(float(inv_scale), 4)
        print(
            f"Per-axis KL calibration done in {time.perf_counter() - t_cal:.1f}s "
            f"(max_total_rel_norm={eff_max_total_rel_norm:.2f})",
            flush=True,
        )
    elif l_cnt > 1:
        layer_scales_np[:] = float(1.0 / math.sqrt(l_cnt))

    # Write safetensors atomically.
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_st = out_dir / f".model.tmp.{os.getpid()}.safetensors"
    try:
        mx.save_safetensors(
            str(tmp_st),
            {
                "unit_vectors": mx.array(unit_vectors_np, dtype=mx.float32),
                "layer_scales": mx.array(layer_scales_np, dtype=mx.float32),
                "layer_median_norms": mx.array(layer_median_norms_np, dtype=mx.float32),
                "layer_indices": mx.array(layer_indices_np, dtype=mx.int32),
            },
            metadata={
                "format": STEERING_AXES_FORMAT,
                "method": "egv_band_grad",
                "write_site": write_site,
                "base_model_type": model_type,
                "axes": ",".join(axis_names),
                "steer_layers": ",".join(str(i) for i in target_sites),
            },
        )
        os.replace(tmp_st, weights_path)
    finally:
        if tmp_st.exists():
            try:
                tmp_st.unlink()
            except OSError:
                pass

    pack_cfg = {
        "format": STEERING_AXES_FORMAT,
        "method": "egv_band_grad",
        "write_site": write_site,
        "base_model_type": model_type,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "axes": axis_names,
        "functionals": func_list,
        "steer_layers": target_sites,
        "band": [int(lo), int(hi)],
        "single_axis_rel_norm": float(single_axis_rel_norm),
        "max_total_rel_norm": float(eff_max_total_rel_norm),
        "min_weight": float(DEFAULT_MIN_WEIGHT),
        "max_weight": float(DEFAULT_MAX_WEIGHT),
        "apply_in_thinking": False,
        "n_sigma": len(sig_seqs),
        "n_grad": len(grd_seqs),
    }
    _atomic_write_bytes(
        out_dir / "config.json",
        (json.dumps(pack_cfg, indent=2) + "\n").encode("utf-8"),
    )

    diag_report = {
        "format": STEERING_AXES_FORMAT,
        "method": "egv_band_grad",
        "write_site": write_site,
        "model": model_dir.name,
        "axes": axis_names,
        "functionals": func_list,
        "band": [int(lo), int(hi)],
        "stop_ids": list(stop_ids),
        "content_only_selfrep": bool(content_only_selfrep),
        "focus_pullback_rank": int(focus_pullback_rank),
        "target_kl": float(target_kl),
        "kl_calibration": kl_cal_diag,
        "sampling": {
            "n_sigma": len(sig_seqs),
            "n_grad": len(grd_seqs),
            "max_new": max_new,
            "min_new": min_new,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "seed": seed,
        },
        "sites": sites_diag,
    }
    _atomic_write_bytes(
        out_dir / "egv_diagnostics.json",
        (json.dumps(diag_report, indent=2) + "\n").encode("utf-8"),
    )

    # Round-trip offline validation through heylook's loader contract.
    resolved = resolve_mlx_steering_axes_source(model_dir, cfg)
    if resolved is None or resolved.get("write_site") != write_site:
        raise RuntimeError("Written EGV steering pack failed offline discovery validation")

    return {
        "status": "built",
        "model_dir": str(model_dir),
        "weights_path": str(weights_path),
        "write_site": write_site,
        "axes": axis_names,
        "steer_layers": target_sites,
        "sites": sites_diag,
        "engine_steering": public_steering_contract(resolved),
    }


def _parse_sites(raw: str) -> list[int]:
    out = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("--sites requires at least one layer index")
    return out


def _parse_band(raw: str) -> tuple[int, int]:
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 2 or not (0 <= parts[0] < parts[1]):
        raise argparse.ArgumentTypeError("--band expects 'lo,hi' integers with 0 <= lo < hi")
    return parts[0], parts[1]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or inspect architecture-native pre-GR-Write EGV steering packs for MLX Qwen4."
    )
    parser.add_argument("--model", required=True, help="Served MLX model ID or checkpoint directory")
    parser.add_argument("--status", action="store_true", help="Inspect steering pack status offline")
    parser.add_argument("--build", action="store_true", help="Extract EGV steering_axes/ pack on Metal")
    parser.add_argument("--sync-siblings", action="store_true", help="Copy pack to matching sibling dirs")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing steering_axes/ pack")
    parser.add_argument("--sites", type=_parse_sites, default=None, help="Comma-separated layer indices (default: auto mid-upper QSA)")
    parser.add_argument(
        "--functionals",
        nargs="+",
        default=list(DEFAULT_FUNCTIONALS),
        choices=sorted(FUNCTIONAL_SPEC.keys()),
        help="Functionals to differentiate (default: entropy selfrep eos)",
    )
    parser.add_argument("--band", type=_parse_band, default=DEFAULT_BAND, help="Covariance rank band lo,hi (default: 16,256)")
    parser.add_argument("--n-sigma", type=int, default=24, help="Disjoint continuations for covariance basis")
    parser.add_argument("--n-grad", type=int, default=16, help="Disjoint continuations for functional gradients")
    parser.add_argument("--max-new", type=int, default=160, help="Max new tokens per rollout")
    parser.add_argument("--min-new", type=int, default=32, help="Min new tokens per rollout")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--single-axis-rel-norm", type=float, default=DEFAULT_SINGLE_AXIS_REL_NORM)
    parser.add_argument("--max-total-rel-norm", type=float, default=DEFAULT_MAX_TOTAL_REL_NORM)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=DEFAULT_TARGET_KL,
        help="Target decode KL (nats) at slider w=+/-1.0 (0 disables KL line search)",
    )
    parser.add_argument(
        "--focus-pullback-rank",
        type=int,
        default=DEFAULT_FOCUS_PULLBACK_RANK,
        help="Top singular directions of next QSA k_proj/indexer to remove from band (0 disables)",
    )
    parser.add_argument(
        "--raw-selfrep",
        action="store_true",
        help="Include punctuation/stopwords in selfrep instead of content-only tokens",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Optional JSONL SampledSeq file or rollout JSON array to load post-</think> samples",
    )
    args = parser.parse_args(argv)

    model_dir = resolve_mlx_model_dir(args.model)
    did_action = False
    out: dict[str, Any] = {}

    if args.build:
        did_action = True
        out["build"] = build_egv_steering_pack(
            model_dir,
            sites=args.sites,
            functionals=args.functionals,
            band=args.band,
            n_sigma=args.n_sigma,
            n_grad=args.n_grad,
            max_new=args.max_new,
            min_new=args.min_new,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            single_axis_rel_norm=args.single_axis_rel_norm,
            max_total_rel_norm=args.max_total_rel_norm,
            target_kl=args.target_kl,
            focus_pullback_rank=args.focus_pullback_rank,
            content_only_selfrep=not args.raw_selfrep,
            seed=args.seed,
            samples_path=args.samples,
            overwrite=args.overwrite,
        )

    if args.sync_siblings:
        did_action = True
        out["sync_siblings"] = sync_steering_pack_to_siblings(
            model_dir, overwrite=args.overwrite
        )

    if args.status or not did_action:
        out["status"] = inspect_egv_status(model_dir)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
