"""Shared by the in-process instruments (perf_ab, chain_probe,
vlm_parity_probe): resolve a served model's config the way the router does,
and run MLX work where the server runs it.

One copy on purpose: three scripts each carried their own resolver, and a
resolver that skips validation routes a vision model to text (validation is
what derives `modalities`).
"""
from __future__ import annotations

import json
import os
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PERF_DIR = REPO / "internal" / "claude" / "perf"
LIVE_STATUS_FILENAME = ".live_status.json"

# One bf16 quantum at the logit magnitudes these models produce: the
# smallest nonzero top-1/top-2 gap the dtype can express. A divergence at a
# gap this small is a tie broken by float rounding (a different prefill
# chunking, a restored cache), not a preference. Measured on the 27B and the
# PE model against the pre-v2.0.54 vision path, whose every divergence sat at
# exactly this value.
NEAR_TIE_MARGIN = 0.125


def resolve_config(model_id: str, overrides: dict | None = None) -> tuple[str, dict]:
    """(provider, config) for a served model: heylook.toml merged with
    discovery and VALIDATED through ModelConfig, as the router builds it."""
    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)

    from heylook_llm.config import ModelConfig
    from heylook_llm.model_registry import discover, merge_discovered

    from heylook_llm.router import CONFIG_FILENAME

    data = tomllib.loads((REPO / CONFIG_FILENAME).read_text())
    for m in merge_discovered(data, discover(data))["models"]:
        if m["id"] == model_id:
            mc = ModelConfig.model_validate(m)
            cfg = mc.config.model_dump()
            cfg.update(overrides or {})
            return mc.provider, cfg
    sys.exit(f"{model_id}: not served (checked heylook.toml + discovery)")


def load_provider(model_id: str, overrides: dict | None = None):
    """(provider, provider_name, on_worker). ``on_worker(fn)`` runs ``fn``
    where the server would: MLX on one pinned thread inside mlx-vlm's
    generation stream (streams are thread-local); gguf inline."""
    provider_name, cfg = resolve_config(model_id, overrides)
    if provider_name == "mlx":
        import mlx.core as mx
        from mlx_vlm.generate.common import generation_stream

        from heylook_llm.providers.mlx_provider import MLXProvider as Provider
        pool = ThreadPoolExecutor(1)

        def on_worker(fn):
            def run():
                with mx.stream(generation_stream):
                    return fn()
            return pool.submit(run).result()
    else:
        from heylook_llm.providers.llama_server_provider import LlamaServerProvider as Provider

        def on_worker(fn):
            return fn()

    provider = Provider(model_id, cfg, False)
    return provider, provider_name, on_worker


def near_tie_verdict(provider, on_worker, request, fresh_tokens: list, restored_tokens: list) -> dict:
    """Judge a greedy divergence between two runs of ``request`` on an MLX
    provider, the way vLLM's model tests do: at the FIRST differing token,
    one fresh forward over the rendered prompt plus the shared reply prefix
    gives the top two log-probs there. NEAR-TIE only if the two picked
    tokens ARE those two and their gap is at most NEAR_TIE_MARGIN; the runs
    are not compared past it. Anything else, a failed forward included, is a
    MISMATCH."""
    import mlx.core as mx

    from heylook_llm.providers import mlx_provider as mp

    k = next((i for i in range(min(len(fresh_tokens), len(restored_tokens)))
              if fresh_tokens[i] != restored_tokens[i]), None)
    if k is None:
        return {"verdict": "MISMATCH", "why": "same tokens, different text (detokenizer)"}

    def forward():
        eff = provider._apply_model_defaults(request)
        prompt = provider._strategies["text"].build_prompt(
            request, eff, provider.model, provider.processor)
        ids = (mp.vlm_prepare_inputs(provider.processor, prompts=prompt)["input_ids"]
               if isinstance(prompt, str) else mx.array([list(prompt)]))
        if ids.ndim == 1:
            ids = ids[None, :]
        if k:
            ids = mx.concatenate([ids, mx.array([fresh_tokens[:k]], dtype=ids.dtype)], axis=1)
        out = provider.model.language_model(ids)
        logits = (out.logits if hasattr(out, "logits") else out)[0, -1].astype(mx.float32)
        lps = logits - mx.logsumexp(logits)
        top = mx.argsort(lps)[-2:].tolist()
        return top, float((lps[top[1]] - lps[top[0]]).item())

    try:
        top, margin = on_worker(forward)
    except Exception as e:  # noqa: BLE001
        return {"verdict": "MISMATCH", "first_divergence": k,
                "why": f"fresh forward failed, cannot judge: {e}"}
    picked = {fresh_tokens[k], restored_tokens[k]}
    tie = picked == set(top) and margin <= NEAR_TIE_MARGIN
    return {"verdict": "NEAR-TIE" if tie else "MISMATCH", "first_divergence": k,
            "top2": top, "picked": sorted(picked), "margin": round(margin, 4)}


_SCRATCH_STAMP_ATTRS = frozenset({
    "_heylook_pending_draft",
    "_heylook_captured_q",
    "_heylook_seed_q",
    "_heylook_ple_consts",
    "_heylook_scaled_norm_weight",
    "_heylook_scale_id",
    "_heylook_lp_id",
    "_heylook_mtp_penalties",
    "_heylook_spec_probs",
    "_heylook_greedy",
    "_heylook_b1_cache",
    "_heylook_patch",
    "_heylook_upstream",
})


def _stamp_scalar(val) -> tuple[bool, object]:
    """Return ``(ok, json_value)`` for scalar ``_heylook_*`` metadata stamps.

    Never compares ``val`` with ``==`` against ``None`` because ``mlx.core.Dtype``
    raises ``TypeError`` on equality with non-Dtype objects.
    """
    if val is None or isinstance(val, (bool, int, float, str)):
        return True, val
    if callable(val):
        return False, None
    tname = type(val).__name__
    tmod = type(val).__module__
    if tname == "Dtype" or (tmod.startswith("mlx") and tname.endswith("Dtype")):
        return True, str(val)
    return False, None


def _iter_cache_objects(cache_seq) -> list:
    out = []
    if not isinstance(cache_seq, (list, tuple)):
        return out
    for item in cache_seq:
        if item is None:
            continue
        out.append(item)
        nested = getattr(item, "caches", None)
        if isinstance(nested, (list, tuple)):
            out.extend(_iter_cache_objects(nested))
    return out


def _collect_patch_tags(obj, visited_classes: set[type], visited_modules: set[str], patches: set[str]) -> None:
    if obj is None:
        return
    try:
        inst_vars = vars(obj)
    except TypeError:
        inst_vars = {}
    owner_name = type(obj).__name__
    for name, val in list(inst_vars.items()):
        tag = getattr(val, "_heylook_patch", None)
        if isinstance(tag, str) and tag:
            patches.add(f"{owner_name}.{name}={tag}")
        else:
            func = getattr(val, "__func__", None)
            tag = getattr(func, "_heylook_patch", None) if func is not None else None
            if isinstance(tag, str) and tag:
                patches.add(f"{owner_name}.{name}={tag}")

    for cls in type(obj).__mro__:
        if cls is object or cls in visited_classes:
            continue
        visited_classes.add(cls)
        mod_name = getattr(cls, "__module__", None)
        if isinstance(mod_name, str) and mod_name:
            visited_modules.add(mod_name)
        for name, val in list(cls.__dict__.items()):
            target = val.__func__ if isinstance(val, (staticmethod, classmethod)) else val
            tag = getattr(target, "_heylook_patch", None)
            if isinstance(tag, str) and tag:
                patches.add(f"{cls.__name__}.{name}={tag}")


def collect_runtime_bindings(provider) -> dict:
    """Inspect active Heylook runtime bindings, stamps, and patches on ``provider``.

    Purely passive metadata inspection: never runs GPU kernels or raises on
    fakes/minimal providers. Works generically across MLX model families.
    """
    model = getattr(provider, "model", None)
    lm = getattr(model, "language_model", None) if model is not None else None
    draft_entry = getattr(provider, "_draft", None)
    if isinstance(draft_entry, tuple) and len(draft_entry) >= 2:
        draft_model, draft_kind = draft_entry[0], draft_entry[1]
    else:
        draft_model = getattr(provider, "draft_model", None)
        draft_kind = None

    cfg = getattr(provider, "config", None)
    cfg = cfg if isinstance(cfg, dict) else {}

    draft_block_size = None
    b1_blocker = None
    try:
        from heylook_llm.providers.common import b1_runner

        if draft_model is not None:
            draft_block_size = b1_runner._resolve_draft_block_size(
                draft_model, cfg.get("draft_block_size"), default=5
            )
        if model is not None:
            b1_blocker = b1_runner.b1_runner_blocker(
                model=model,
                apc_manager=getattr(provider, "_apc", None),
                draft=draft_entry,
                kv_bits=cfg.get("kv_bits"),
            )
    except Exception:  # noqa: BLE001 - safe on minimal/fake environments
        pass

    root_stamps: dict[str, object] = {}
    for prefix, root in (("model", model), ("lm", lm), ("draft", draft_model)):
        if root is None:
            continue
        try:
            items = list(vars(root).items())
        except TypeError:
            items = []
        for attr, val in items:
            if not attr.startswith("_heylook_") or attr in _SCRATCH_STAMP_ATTRS:
                continue
            ok, scalar = _stamp_scalar(val)
            if ok:
                root_stamps[f"{prefix}.{attr}"] = scalar

    module_stamps: dict[str, dict[str, int]] = {}
    patches: set[str] = set()
    visited_classes: set[type] = set()
    visited_modules: set[str] = set()
    seen_ids: set[int] = set()

    for root in (model, lm, draft_model):
        _collect_patch_tags(root, visited_classes, visited_modules, patches)

    for root in (model, draft_model):
        if root is None:
            continue
        named = getattr(root, "named_modules", None)
        if not callable(named):
            continue
        try:
            mods = list(named())
        except Exception:  # noqa: BLE001
            mods = []
        for _path, mod in mods:
            if mod is None:
                continue
            mid = id(mod)
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            _collect_patch_tags(mod, visited_classes, visited_modules, patches)
            if mod in (model, lm, draft_model):
                continue
            try:
                m_items = list(vars(mod).items())
            except TypeError:
                m_items = []
            for attr, val in m_items:
                if not attr.startswith("_heylook_") or attr in _SCRATCH_STAMP_ATTRS:
                    continue
                ok, scalar = _stamp_scalar(val)
                if not ok:
                    continue
                bucket = module_stamps.setdefault(attr, {})
                key = str(scalar)
                bucket[key] = bucket.get(key, 0) + 1

    # Inspect cache classes returned by lm.make_cache() (e.g. QSAKVCache.trim).
    make_cache = getattr(lm, "make_cache", None) if lm is not None else None
    if callable(make_cache):
        try:
            for c in _iter_cache_objects(make_cache()):
                _collect_patch_tags(c, visited_classes, visited_modules, patches)
        except Exception:  # noqa: BLE001
            pass

    # Inspect top-level callables in visited model/cache modules + mlx_vlm MTP/GDN modules.
    module_names = set(visited_modules)
    if "mlx_vlm.speculative.mtp" in sys.modules:
        module_names.add("mlx_vlm.speculative.mtp")
    gdn_modules = ("mlx_vlm.models.qwen3_5.gated_delta", "mlx_vlm.models.gated_delta")
    if model is not None:
        for gdn_mod in gdn_modules:
            if gdn_mod in sys.modules:
                module_names.add(gdn_mod)
    for mod_name in sorted(module_names):
        mod_obj = sys.modules.get(mod_name)
        if mod_obj is None:
            continue
        if mod_name == "mlx_vlm.models.qwen3_5.gated_delta":
            short_mod = "qwen3_5.gated_delta"
        else:
            short_mod = mod_name.rsplit(".", 1)[-1]
        for attr, val in list(vars(mod_obj).items()):
            tag = getattr(val, "_heylook_patch", None)
            if isinstance(tag, str) and tag:
                patches.add(f"{short_mod}.{attr}={tag}")

    if model is not None and (
        any("heylook#native-gated-delta" in p for p in patches)
        or any(gdn_mod in sys.modules for gdn_mod in gdn_modules)
    ):
        try:
            from heylook_llm.providers.common import qwen3_5_runtime

            root_stamps["runtime.native_gdn_enabled"] = bool(
                qwen3_5_runtime.native_gdn_enabled()
            )
        except Exception:  # noqa: BLE001 - safe on minimal/fake environments
            pass

    return {
        "model_class": type(model).__name__ if model is not None else None,
        "lm_class": type(lm).__name__ if lm is not None else None,
        "draft_class": type(draft_model).__name__ if draft_model is not None else None,
        "draft_kind": draft_kind,
        "draft_block_size": draft_block_size,
        "b1_runner_blocker": b1_blocker,
        "root_stamps": dict(sorted(root_stamps.items())),
        "module_stamps": {
            k: dict(sorted(v.items())) for k, v in sorted(module_stamps.items())
        },
        "patches": sorted(patches),
    }


def format_runtime_bindings(bindings: dict) -> list[str]:
    """Format ``collect_runtime_bindings`` output as compact human-readable lines."""
    lines = []
    head = [f"model={bindings.get('model_class') or '-'}"]
    if bindings.get("lm_class"):
        head.append(f"lm={bindings['lm_class']}")
    if bindings.get("draft_class"):
        dk = bindings.get("draft_kind") or "?"
        bs = bindings.get("draft_block_size")
        head.append(f"draft={bindings['draft_class']}({dk}, block_size={bs})")
    else:
        head.append("draft=none")
    blocker = bindings.get("b1_runner_blocker")
    head.append(f"b1_runner={'yes' if blocker is None else f'no ({blocker})'}")
    lines.append("  " + "  ".join(head))
    if bindings.get("root_stamps"):
        stamps = ", ".join(f"{k}={v}" for k, v in bindings["root_stamps"].items())
        lines.append(f"  root_stamps: {stamps}")
    if bindings.get("module_stamps"):
        parts = []
        for attr, dist in bindings["module_stamps"].items():
            summary = ", ".join(f"{val}x{cnt}" for val, cnt in dist.items())
            parts.append(f"{attr}={{{summary}}}")
        lines.append("  module_stamps: " + "  ".join(parts))
    if bindings.get("patches"):
        lines.append("  patches: " + ", ".join(bindings["patches"]))
    return lines


def write_live_status(payload: dict, perf_dir: Path | None = None) -> None:
    """Atomically write live benchmark/profile status for ``perf_dashboard.py``.

    Swallows I/O and serialization errors so live UI heartbeats can never
    disrupt an active benchmark or profiler run.
    """
    try:
        root = Path(perf_dir) if perf_dir is not None else DEFAULT_PERF_DIR
        root.mkdir(parents=True, exist_ok=True)
        body = dict(payload)
        body.setdefault("pid", os.getpid())
        body["updated_at"] = round(time.time(), 3)
        tmp = root / f"{LIVE_STATUS_FILENAME}.{os.getpid()}.tmp"
        dst = root / LIVE_STATUS_FILENAME
        tmp.write_text(json.dumps(body, indent=1))
        os.replace(tmp, dst)
    except Exception:  # noqa: BLE001 - telemetry must never break a run
        pass


def _pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def read_live_status(perf_dir: Path | None = None) -> dict | None:
    """Read ``.live_status.json`` and annotate whether its ``pid`` is alive."""
    try:
        root = Path(perf_dir) if perf_dir is not None else DEFAULT_PERF_DIR
        src = root / LIVE_STATUS_FILENAME
        if not src.is_file():
            return None
        data = json.loads(src.read_text())
        if not isinstance(data, dict):
            return None
        data["alive"] = _pid_alive(data.get("pid"))
        return data
    except Exception:  # noqa: BLE001
        return None
