#!/usr/bin/env python3
"""Inspect and build post-prefix multi-axis activation steering packs for MLX language models:
  1. `--status`: inspect `engine.steering` metadata, sidecar/sibling discovery, axes,
     and safetensors byte footprint offline (zero MLX imports).
  2. `--build`: extract topic-deconfounded mid-layer (`50%..85%` depth) contrastive
     directions and per-stream median L2 norms on Apple Silicon Metal, writing
     `<model_dir>/steering_axes/{model.safetensors,config.json}` (`heylook_steering_axes_v1`).
  3. `--sync-siblings`: mirror `<model_dir>/steering_axes/` into architecture- and
     dimension-matched sibling MLX checkpoints in the same parent directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from heylook_llm.providers.common.steering_axes import (  # noqa: E402
    DEFAULT_MAX_TOTAL_REL_NORM,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_MIN_WEIGHT,
    DEFAULT_SINGLE_AXIS_REL_NORM,
    STEERING_AXES_FORMAT,
    _extract_model_arch_facts,
    _is_non_generation_mlx_config,
    public_steering_contract,
    resolve_mlx_steering_axes_source,
)

DEFAULT_AXES_CONTRASTS: dict[str, tuple[str, str]] = {
    "warm": (
        "Respond with genuine warmth, empathy, encouragement, and a welcoming human tone.",
        "Respond in a cold, detached, strictly impersonal, emotionless clinical tone.",
    ),
    "concise": (
        "Respond with extreme brevity and precision. State only the essential answer with zero filler.",
        "Respond with expansive, unhurried detail, elaborating on context, background, and nuances.",
    ),
    "direct": (
        "Be blunt, decisive, and direct. Lead immediately with your conclusion without hedging or qualifiers.",
        "Be cautious, diplomatic, and heavily hedged, emphasizing caveats and tentative possibilities.",
    ),
    "socratic": (
        "Guide the user with insightful probing questions and first-principles framing rather than handing over a flat answer.",
        "Give a straight declarative answer immediately without asking the user any questions.",
    ),
    "skeptical": (
        "Adopt a rigorous, adversarial red-team mindset: question assumptions, surface failure modes, and demand evidence.",
        "Adopt an optimistic, agreeable, charitable mindset that takes premises at face value.",
    ),
    "playful": (
        "Write with lively wit, vivid metaphors, and a light, playful spark while staying accurate.",
        "Write in a dry, solemn, strictly formal textbook register with zero humor or figuration.",
    ),
}

DEFAULT_TOPIC_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "How should I structure a retry loop for flaky HTTP requests in a background worker?",
        "To structure a reliable retry loop,",
    ),
    (
        "We are debating whether to split our monolith into three services before launch. Thoughts?",
        "Looking at the tradeoffs before launch,",
    ),
    (
        "Explain why dark roast coffee tastes less acidic than light roast.",
        "The difference in perceived acidity comes down to",
    ),
    (
        "My weekend project keeps growing in scope and I haven't shipped anything in a month.",
        "When a project keeps expanding like that,",
    ),
    (
        "What actually happens inside a SQLite WAL checkpoint?",
        "During a WAL checkpoint,",
    ),
    (
        "Give me feedback on pitching a risky research idea to a skeptical engineering lead.",
        "When you bring a risky idea to an engineering lead,",
    ),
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
    cfg_name = "heylook.toml"
    cfg_file = repo_root / cfg_name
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
        f"Could not resolve MLX model directory {model_or_path!r} on disk or in {cfg_name}"
    )


def select_default_steer_layers(
    num_layers: int,
    *,
    band: tuple[float, float] = (0.50, 0.85),
    max_layers: int = 16,
) -> list[int]:
    """Pick evenly spaced mid-to-upper decoder layers inside `[lo_frac, hi_frac]`."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    lo_f, hi_f = band
    lo = max(0, min(num_layers - 1, int(math.floor(num_layers * lo_f))))
    hi = max(lo, min(num_layers - 1, int(math.ceil(num_layers * hi_f)) - 1))
    candidates = list(range(lo, hi + 1))
    if not candidates:
        candidates = [max(0, num_layers // 2)]
    if max_layers > 0 and len(candidates) > max_layers:
        step = (len(candidates) - 1) / float(max_layers - 1)
        picked = sorted({candidates[int(round(i * step))] for i in range(max_layers)})
        return picked
    return candidates


def inspect_llm_steering_status(model_dir: Path) -> dict[str, Any]:
    """Return offline steering pack status for an MLX language model checkpoint (zero MLX)."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"{model_dir.name!r} has no config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if _is_non_generation_mlx_config(cfg, model_dir):
        raise ValueError(f"{model_dir.name!r} is not a text/VLM generation MLX checkpoint")
    model_type, hidden_size, num_layers = _extract_model_arch_facts(cfg)
    resolved = resolve_mlx_steering_axes_source(model_dir, cfg)
    public = public_steering_contract(resolved)
    sidecar = model_dir / "steering_axes" / "model.safetensors"
    return {
        "model_name": model_dir.name,
        "base_model_type": model_type,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "supports_steering": public is not None,
        "steering_source": resolved.get("source") if resolved else None,
        "engine_steering": public,
        "sidecar_bytes": sidecar.stat().st_size if sidecar.is_file() else 0,
    }


def _render_contrast_prompt(
    tokenizer: Any,
    system_text: str,
    user_text: str,
    assistant_prefix: str,
) -> tuple[list[int], int]:
    """Render `(system, user, partial assistant)` and return `(token_ids, assistant_onset_idx)`."""
    messages_base = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    rendered_head = None
    for kwargs in (
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
        {"tokenize": False, "add_generation_prompt": True},
    ):
        try:
            rendered_head = tokenizer.apply_chat_template(messages_base, **kwargs)
            break
        except Exception:  # noqa: BLE001
            continue
    if not isinstance(rendered_head, str):
        rendered_head = f"System: {system_text}\nUser: {user_text}\nAssistant: "

    head_ids = tokenizer.encode(rendered_head, add_special_tokens=False)
    full_ids = tokenizer.encode(rendered_head + assistant_prefix, add_special_tokens=False)
    onset = max(1, min(len(head_ids), len(full_ids) - 1))
    return list(full_ids), onset


def _project_out_subspace(vec: Any, basis: Any, mx_mod: Any) -> Any:
    """Remove components of 1-D `vec` (`[D]`) along orthonormal rows of `basis` (`[R, D]`)."""
    if basis is None or int(basis.shape[0]) == 0:
        return vec
    proj = mx_mod.matmul(basis, vec[:, None])  # [R, 1]
    return vec - mx_mod.sum(basis * proj, axis=0)


def build_llm_steering_pack(
    model_dir: Path,
    *,
    axes_contrasts: Optional[dict[str, tuple[str, str]]] = None,
    layer_band: tuple[float, float] = (0.50, 0.85),
    max_steered_layers: int = 16,
    single_axis_rel_norm: float = DEFAULT_SINGLE_AXIS_REL_NORM,
    max_total_rel_norm: float = DEFAULT_MAX_TOTAL_REL_NORM,
    apply_in_thinking: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and write `<model_dir>/steering_axes/{model.safetensors,config.json}` on Metal."""
    out_dir = model_dir / "steering_axes"
    weights_out = out_dir / "model.safetensors"
    cfg_out = out_dir / "config.json"
    if weights_out.is_file() and not overwrite:
        return {
            "status": "already_present",
            "model_name": model_dir.name,
            "bytes": weights_out.stat().st_size,
        }

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if _is_non_generation_mlx_config(cfg, model_dir):
        raise ValueError(f"{model_dir.name!r} is not a text/VLM generation MLX checkpoint")
    model_type, cfg_hidden_size, cfg_num_layers = _extract_model_arch_facts(cfg)

    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)

    import mlx.core as mx
    from mlx_vlm.utils import load as vlm_load

    from heylook_llm.providers.common.cot_thermostat import _resolve_text_model_and_hidden_size
    from heylook_llm.providers.common.steering_axes import install_qwen4_steering_hook

    model, processor = vlm_load(str(model_dir), lazy=False)
    tokenizer = getattr(processor, "tokenizer", processor)
    lm, text_model, layers, hidden_size = _resolve_text_model_and_hidden_size(model)
    num_layers = len(layers)
    dim = int(hidden_size or cfg_hidden_size)
    if dim <= 0 or num_layers <= 0:
        raise ValueError(f"Could not resolve decoder layers/hidden_size for {model_dir.name!r}")

    hc_count = int(getattr(getattr(text_model, "args", None), "hc_count", 1) or 1)
    if getattr(text_model, "hyper_connection_mixer", None) is None:
        hc_count = 1

    steer_layers = select_default_steer_layers(
        num_layers, band=layer_band, max_layers=max_steered_layers
    )
    n_steered = len(steer_layers)
    contrasts = dict(axes_contrasts or DEFAULT_AXES_CONTRASTS)
    axis_names = list(contrasts.keys())
    k_axes = len(axis_names)

    # Capture per-layer hidden states via lightweight temporary layer wrappers
    # (plus Qwen4ExpBatchInvariantForward._layer if present).
    captured: dict[int, Any] = {}
    orig_classes: list[tuple[Any, type]] = []

    class _CaptureHandle:
        def should_apply(self) -> bool:
            return True

        def apply_layer(self, _tm: Any, hidden_out: Any, layer_idx: int, input_ids: Any = None) -> Any:
            arr = hidden_out[0] if isinstance(hidden_out, tuple) else hidden_out
            captured[layer_idx] = arr
            return hidden_out

    cap_handle = _CaptureHandle()
    install_qwen4_steering_hook()
    from heylook_llm.providers.common.steering_axes import _STEERING_ATTR, _wrapped_steering_layer_class

    for idx in steer_layers:
        layer_obj = layers[idx]
        orig_cls = type(layer_obj)
        layer_obj.__class__ = _wrapped_steering_layer_class(orig_cls)
        setattr(layer_obj, _STEERING_ATTR, (cap_handle, idx, text_model))
        orig_classes.append((layer_obj, orig_cls))

    try:
        def _forward_assistant_mean(sys_prompt: str, user_prompt: str, asst_prefix: str) -> tuple[dict[int, Any], dict[int, float]]:
            captured.clear()
            ids, onset = _render_contrast_prompt(tokenizer, sys_prompt, user_prompt, asst_prefix)
            inp = mx.array([ids], dtype=mx.int32)
            make_cache = getattr(lm, "make_cache", None)
            cache = list(make_cache()) if callable(make_cache) else None
            if hasattr(lm, "_rope_deltas"):
                lm._rope_deltas = None
            out = lm(inp, cache=cache)
            logits = getattr(out, "logits", out)
            mx.eval(logits, *captured.values())
            means: dict[int, Any] = {}
            norms: dict[int, float] = {}
            for li in steer_layers:
                h = captured[li].astype(mx.float32)  # [1, T, D_full]
                span = h[0, onset:, :]  # [T_asst, D_full]
                if hc_count > 1 and int(span.shape[-1]) == hc_count * dim:
                    streams = span.reshape(int(span.shape[0]), hc_count, dim)  # [T_asst, C, D]
                    stream_norms = mx.sqrt(mx.sum(streams * streams, axis=-1))  # [T_asst, C]
                    norms[li] = float(mx.mean(stream_norms).item())
                    vec = mx.mean(streams, axis=(0, 1))  # [D]
                else:
                    tok_norms = mx.sqrt(mx.sum(span * span, axis=-1))
                    norms[li] = float(mx.mean(tok_norms).item())
                    vec = mx.mean(span, axis=0)  # [D]
                mx.eval(vec)
                means[li] = vec
            return means, norms

        # 1. Measure neutral baseline across topics for per-stream norm calibration
        #    and topic nuisance subspace estimation.
        neutral_sys = "You are a helpful, accurate assistant."
        topic_vecs: dict[int, list[Any]] = {li: [] for li in steer_layers}
        norm_samples: dict[int, list[float]] = {li: [] for li in steer_layers}
        for user_p, asst_p in DEFAULT_TOPIC_PROMPTS:
            m_map, n_map = _forward_assistant_mean(neutral_sys, user_p, asst_p)
            for li in steer_layers:
                topic_vecs[li].append(m_map[li])
                norm_samples[li].append(n_map[li])

        # Orthonormalize centered topic directions via Gram-Schmidt so contrastive
        # axes do not absorb prompt-topic variance.
        topic_basis: dict[int, Any] = {}
        for li in steer_layers:
            stacked = mx.stack(topic_vecs[li], axis=0)  # [N_topics, D]
            centered = stacked - mx.mean(stacked, axis=0, keepdims=True)
            mx.eval(centered)
            ortho_rows: list[Any] = []
            for row_idx in range(min(3, int(centered.shape[0]) - 1)):
                cand = centered[row_idx]
                for prev in ortho_rows:
                    cand = cand - mx.sum(cand * prev) * prev
                nrm = float(mx.sqrt(mx.sum(cand * cand)).item())
                if nrm > 1e-5:
                    ortho_rows.append(cand / nrm)
            topic_basis[li] = mx.stack(ortho_rows, axis=0) if ortho_rows else mx.zeros((0, dim), dtype=mx.float32)

        layer_median_norms: list[float] = []
        for li in steer_layers:
            vals = sorted(norm_samples[li])
            mid = len(vals) // 2
            med = vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
            layer_median_norms.append(max(1e-4, float(med)))

        # 2. Extract contrastive direction per axis across topics.
        unit_rows: list[Any] = []
        scale_rows: list[list[float]] = []

        # Smooth raised-cosine envelope across the steered layer band.
        band_weights: list[float] = []
        for pos in range(n_steered):
            if n_steered == 1:
                band_weights.append(1.0)
            else:
                phase = math.pi * (pos / float(n_steered - 1))
                band_weights.append(0.65 + 0.35 * math.sin(phase))

        for axis_name in axis_names:
            pos_sys, neg_sys = contrasts[axis_name]
            per_layer_diffs: dict[int, list[Any]] = {li: [] for li in steer_layers}
            for user_p, asst_p in DEFAULT_TOPIC_PROMPTS:
                pos_m, _ = _forward_assistant_mean(pos_sys, user_p, asst_p)
                neg_m, _ = _forward_assistant_mean(neg_sys, user_p, asst_p)
                for li in steer_layers:
                    per_layer_diffs[li].append(pos_m[li] - neg_m[li])

            axis_layer_units: list[Any] = []
            raw_snrs: list[float] = []
            for j, li in enumerate(steer_layers):
                diffs = mx.stack(per_layer_diffs[li], axis=0)  # [N_topics, D]
                mean_diff = mx.mean(diffs, axis=0)
                clean_diff = _project_out_subspace(mean_diff, topic_basis[li], mx)
                mx.eval(clean_diff, diffs)
                nrm = float(mx.sqrt(mx.sum(clean_diff * clean_diff)).item())
                unit = clean_diff / max(nrm, 1e-8)
                # Consistency across topics (mean cosine alignment with unit)
                dots = mx.matmul(diffs, unit[:, None]).squeeze(-1)
                diff_norms = mx.maximum(mx.sqrt(mx.sum(diffs * diffs, axis=-1)), 1e-8)
                consistency = max(0.15, float(mx.mean(dots / diff_norms).item()))
                raw_snrs.append(band_weights[j] * consistency)
                axis_layer_units.append(unit)

            mean_snr = sum(raw_snrs) / max(1, len(raw_snrs))
            norm_scales = [round(s / max(mean_snr, 1e-6), 6) for s in raw_snrs]
            scale_rows.append(norm_scales)
            unit_rows.append(mx.stack(axis_layer_units, axis=0))  # [L_steer, D]

        unit_vectors = mx.stack(unit_rows, axis=0).astype(mx.float32)  # [K, L_steer, D]
        layer_scales = mx.array(scale_rows, dtype=mx.float32)  # [K, L_steer]
        mn_arr = mx.array(layer_median_norms, dtype=mx.float32)  # [L_steer]
        li_arr = mx.array(steer_layers, dtype=mx.int32)  # [L_steer]
        mx.eval(unit_vectors, layer_scales, mn_arr, li_arr)

    finally:
        for layer_obj, orig_cls in orig_classes:
            if hasattr(layer_obj, _STEERING_ATTR):
                try:
                    delattr(layer_obj, _STEERING_ATTR)
                except Exception:  # noqa: BLE001
                    pass
            layer_obj.__class__ = orig_cls

    out_dir.mkdir(parents=True, exist_ok=True)
    # mx.save_safetensors appends ".safetensors" unless the path already ends with it.
    tmp_st = out_dir / f".model.tmp.{os.getpid()}.safetensors"
    metadata = {
        "format": STEERING_AXES_FORMAT,
        "base_model_type": model_type,
        "axes": ",".join(axis_names),
        "steer_layers": ",".join(str(i) for i in steer_layers),
    }
    try:
        mx.save_safetensors(
            str(tmp_st),
            {
                "unit_vectors": unit_vectors,
                "layer_scales": layer_scales,
                "layer_median_norms": mn_arr,
                "layer_indices": li_arr,
            },
            metadata=metadata,
        )
        os.replace(tmp_st, weights_out)
    finally:
        if tmp_st.exists():
            try:
                tmp_st.unlink()
            except OSError:
                pass

    cfg_payload = {
        "format": STEERING_AXES_FORMAT,
        "base_model_type": model_type,
        "hidden_size": dim,
        "num_hidden_layers": cfg_num_layers or num_layers,
        "hc_count": hc_count,
        "axes": axis_names,
        "steer_layers": steer_layers,
        "single_axis_rel_norm": float(single_axis_rel_norm),
        "max_total_rel_norm": float(max_total_rel_norm),
        "min_weight": DEFAULT_MIN_WEIGHT,
        "max_weight": DEFAULT_MAX_WEIGHT,
        "apply_in_thinking": bool(apply_in_thinking),
    }
    _atomic_write_bytes(cfg_out, (json.dumps(cfg_payload, indent=2) + "\n").encode("utf-8"))

    return {
        "status": "built",
        "model_name": model_dir.name,
        "base_model_type": model_type,
        "hidden_size": dim,
        "hc_count": hc_count,
        "axes": axis_names,
        "steer_layers": steer_layers,
        "bytes": weights_out.stat().st_size,
    }


def sync_steering_pack_to_siblings(
    model_dir: Path,
    *,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Copy `<model_dir>/steering_axes/` to architecture- and dimension-matched sibling dirs."""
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
        for fname in ("model.safetensors", "config.json"):
            sfile = src_pack / fname
            if sfile.is_file():
                _atomic_write_bytes(dest_pack / fname, sfile.read_bytes())
        results.append({"sibling": sib.name, "status": "synced"})
    return results


def _load_axes_json(path: Path) -> dict[str, tuple[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("--axes-json must contain a non-empty JSON object")
    out: dict[str, tuple[str, str]] = {}
    for k, pair in raw.items():
        if isinstance(pair, dict):
            pos, neg = pair.get("positive"), pair.get("negative")
        elif isinstance(pair, list) and len(pair) == 2:
            pos, neg = pair[0], pair[1]
        else:
            raise ValueError(f"Axis {k!r} must map to [positive, negative] or {{positive, negative}}")
        if not isinstance(pos, str) or not pos.strip() or not isinstance(neg, str) or not neg.strip():
            raise ValueError(f"Axis {k!r} requires non-empty positive and negative prompts")
        out[str(k).strip()] = (pos.strip(), neg.strip())
    return out


def _parse_band(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--layer-band expects 'lo,hi' floats (e.g. 0.50,0.85)")
    lo, hi = float(parts[0]), float(parts[1])
    if not (0.0 <= lo < hi <= 1.0):
        raise argparse.ArgumentTypeError("--layer-band requires 0.0 <= lo < hi <= 1.0")
    return lo, hi


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Served MLX model ID or checkpoint directory")
    parser.add_argument("--status", action="store_true", help="Inspect offline steering pack status (zero MLX)")
    parser.add_argument("--build", action="store_true", help="Extract steering_axes/ pack on Metal")
    parser.add_argument("--sync-siblings", action="store_true", help="Copy steering_axes/ to matching sibling dirs")
    parser.add_argument("--axes-json", type=Path, help="Optional JSON file mapping axis -> [positive, negative]")
    parser.add_argument("--layer-band", type=_parse_band, default=(0.50, 0.85), help="Fractional layer band (default: 0.50,0.85)")
    parser.add_argument("--max-steered-layers", type=int, default=16, help="Maximum steered layers inside band (default: 16)")
    parser.add_argument("--single-axis-rel-norm", type=float, default=DEFAULT_SINGLE_AXIS_REL_NORM)
    parser.add_argument("--max-total-rel-norm", type=float, default=DEFAULT_MAX_TOTAL_REL_NORM)
    parser.add_argument("--apply-in-thinking", action="store_true", help="Also steer inside <think>...</think> spans")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing steering_axes/ pack")
    args = parser.parse_args(argv)

    if not (args.status or args.build or args.sync_siblings):
        args.status = True

    model_dir = resolve_mlx_model_dir(args.model)
    report: dict[str, Any] = {}
    if args.build:
        contrasts = _load_axes_json(args.axes_json) if args.axes_json else None
        report["build"] = build_llm_steering_pack(
            model_dir,
            axes_contrasts=contrasts,
            layer_band=args.layer_band,
            max_steered_layers=args.max_steered_layers,
            single_axis_rel_norm=args.single_axis_rel_norm,
            max_total_rel_norm=args.max_total_rel_norm,
            apply_in_thinking=args.apply_in_thinking,
            overwrite=args.overwrite,
        )
    if args.sync_siblings:
        report["sync_siblings"] = sync_steering_pack_to_siblings(model_dir, overwrite=args.overwrite)
    if args.status or args.build:
        report["status"] = inspect_llm_steering_status(model_dir)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
