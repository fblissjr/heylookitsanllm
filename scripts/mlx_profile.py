"""Reusable in-process profiler for any MLX model served by heylook.

Runs three clean passes in a single model load so synchronized GPU timing
barriers never distort unperturbed wall-clock throughput:

  Pass 0 -- Binding audit: inspects active `_heylook_*` stamps, `_heylook_patch`
            wrappers, resolved draft block_size, and B=1 runner eligibility.
  Pass 1 -- Unperturbed generation: runs realistic sampler/thinking settings
            (defaulting to the model's own cascade defaults) with zero sync
            hooks, reporting TTFT, decode tok/s, drafted/accepted counts,
            tokens/round, and the exact accept-length histogram.
  Pass 2 -- Synchronized breakdown (short `--profile-steps` pass): times
            speculative phases (`draft_block`, `verify_target`, `walk_sample`,
            `draft_accept`, `verify_commit`) and optional `--trace-modules`
            submodules split by prefill vs decode with `mx.eval()` barriers.

Examples:
    uv run python scripts/mlx_profile.py --model Qwen4-35B-A3B-MLX-8bit \\
        --both-thinking --trace-modules hyper_conn,router,indexer,ngram
    uv run python scripts/mlx_profile.py --model <id> --list-modules
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

REPO = Path(__file__).resolve().parents[1]
_INPROC_MOD = None

DEFAULT_PROMPT = (
    "Explain why speculative decoding acceptance rates differ between "
    "deterministic code generation and open-ended prose, and list three "
    "concrete signals you would inspect in a trace to diagnose a low "
    "multi-step acceptance rate."
)


def _load_inproc():
    """Load sibling ``scripts/_inproc.py`` without requiring ``scripts/`` on ``sys.path``."""
    global _INPROC_MOD
    if _INPROC_MOD is None:
        path = Path(__file__).resolve().parent / "_inproc.py"
        spec = importlib.util.spec_from_file_location("_heylook_scripts_inproc", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _INPROC_MOD = mod
    return _INPROC_MOD


def collect_mx_arrays(obj: Any) -> list[Any]:
    """Recursively collect ``mlx.core.array`` leaves from nested containers/outputs.

    Skips ``mlx.nn.Module`` instances (which subclass ``dict``) and guards
    against cyclic containers so syncing function arguments never recurses
    into model weight trees.
    """
    try:
        import mlx.core as mx

        arr_type = mx.array
    except ImportError:
        return []
    try:
        import mlx.nn as nn

        module_type = nn.Module
    except ImportError:
        module_type = ()

    found: list[Any] = []
    seen_arrays: set[int] = set()
    seen_containers: set[int] = set()

    def _walk(item: Any, depth: int = 0) -> None:
        if item is None or depth > 6:
            return
        if isinstance(item, arr_type):
            oid = id(item)
            if oid not in seen_arrays:
                seen_arrays.add(oid)
                found.append(item)
            return
        if module_type and isinstance(item, module_type):
            return
        if isinstance(item, (tuple, list)):
            cid = id(item)
            if cid in seen_containers:
                return
            seen_containers.add(cid)
            for sub in item:
                _walk(sub, depth + 1)
            return
        if isinstance(item, dict):
            cid = id(item)
            if cid in seen_containers:
                return
            seen_containers.add(cid)
            for sub in item.values():
                _walk(sub, depth + 1)
            return
        for attr in ("logits", "hidden_states", "target_tokens", "hidden"):
            val = getattr(item, attr, None)
            if val is not None:
                _walk(val, depth + 1)

    _walk(obj)
    return found


def _default_sync(obj: Any) -> None:
    arrs = collect_mx_arrays(obj)
    if arrs:
        import mlx.core as mx

        mx.eval(*arrs)


def list_module_classes(model: Any) -> list[tuple[str, int, str]]:
    """Return ``[(class_name, count, example_path), ...]`` for all submodules."""
    counts: dict[str, int] = {}
    example: dict[str, str] = {}
    seen: set[int] = set()
    named = getattr(model, "named_modules", None)
    if not callable(named):
        return []
    for path, mod in named():
        if mod is None:
            continue
        mid = id(mod)
        if mid in seen:
            continue
        seen.add(mid)
        cname = type(mod).__name__
        counts[cname] = counts.get(cname, 0) + 1
        if cname not in example:
            example[cname] = path or "<root>"
    return sorted(
        [(cname, cnt, example[cname]) for cname, cnt in counts.items()],
        key=lambda row: (-row[1], row[0]),
    )


class ModuleTracer:
    """Synchronized submodule profiler wrapping ``cls.__call__`` by matched class.

    Tracks both inclusive and self time via an explicit call stack so nested
    matched modules never double-count self time. Restores every patched class
    on ``__exit__``.
    """

    def __init__(
        self,
        root_modules: Iterable[Any],
        patterns: list[str],
        *,
        phase_fn: Callable[[], str] = lambda: "decode",
        sync_fn: Optional[Callable[[Any], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.root_modules = [m for m in root_modules if m is not None]
        self.patterns = [p.strip().lower() for p in patterns if p and p.strip()]
        self.phase_fn = phase_fn
        self.sync_fn = _default_sync if sync_fn is None else sync_fn
        self.clock = clock

        self._tracked: dict[int, tuple[str, str]] = {}  # id(mod) -> (class_name, matched_pattern)
        self._orig_calls: dict[type, Any] = {}
        self._stack: list[list[float]] = []  # each frame holds [child_elapsed_s]
        self._stats: dict[tuple[str, str, str], dict[str, float]] = {}

    def _match_pattern(self, path: str, class_name: str) -> Optional[str]:
        low_path = path.lower()
        low_cls = class_name.lower()
        for pat in self.patterns:
            if pat in low_path or pat in low_cls:
                return pat
        return None

    def __enter__(self) -> "ModuleTracer":
        if not self.patterns:
            return self
        matched_classes: set[type] = set()
        for root in self.root_modules:
            named = getattr(root, "named_modules", None)
            if not callable(named):
                continue
            for path, mod in named():
                if mod is None:
                    continue
                cname = type(mod).__name__
                pat = self._match_pattern(path, cname)
                if pat is None:
                    continue
                mid = id(mod)
                if mid not in self._tracked:
                    self._tracked[mid] = (cname, pat)
                    matched_classes.add(type(mod))

        tracer = self
        for cls in matched_classes:
            orig_call = cls.__call__
            self._orig_calls[cls] = orig_call

            @functools.wraps(orig_call)
            def _wrapped_call(self_mod, *args, _orig=orig_call, **kwargs):
                meta = tracer._tracked.get(id(self_mod))
                if meta is None:
                    return _orig(self_mod, *args, **kwargs)
                cname, pat = meta
                phase = tracer.phase_fn()
                tracer.sync_fn((args, kwargs))
                frame = [0.0]
                tracer._stack.append(frame)
                t0 = tracer.clock()
                try:
                    out = _orig(self_mod, *args, **kwargs)
                    tracer.sync_fn(out)
                finally:
                    t1 = tracer.clock()
                    tracer._stack.pop()
                    elapsed = max(0.0, t1 - t0)
                    self_s = max(0.0, elapsed - frame[0])
                    if tracer._stack:
                        tracer._stack[-1][0] += elapsed
                    key = (phase, cname, pat)
                    rec = tracer._stats.get(key)
                    if rec is None:
                        rec = {"calls": 0.0, "inclusive_s": 0.0, "self_s": 0.0}
                        tracer._stats[key] = rec
                    rec["calls"] += 1.0
                    rec["inclusive_s"] += elapsed
                    rec["self_s"] += self_s
                return out

            cls.__call__ = _wrapped_call
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for cls, orig_call in self._orig_calls.items():
            cls.__call__ = orig_call
        self._orig_calls.clear()
        self._stack.clear()

    def summary(self) -> list[dict[str, Any]]:
        rows = []
        for (phase, cname, pat), rec in self._stats.items():
            calls = int(rec["calls"])
            inc_ms = rec["inclusive_s"] * 1000.0
            self_ms = rec["self_s"] * 1000.0
            rows.append({
                "phase": phase,
                "class_name": cname,
                "pattern": pat,
                "calls": calls,
                "inclusive_ms": round(inc_ms, 3),
                "self_ms": round(self_ms, 3),
                "self_ms_per_call": round(self_ms / calls, 4) if calls else 0.0,
            })
        rows.sort(key=lambda r: (r["phase"], -r["self_ms"], r["class_name"]))
        return rows


class SpecPhaseTracer:
    """Synchronized phase timer for ``SpeculativeSession.step`` on any MTP model.

    Times ``draft_block``, ``verify_target``, ``walk_sample``, ``draft_accept``,
    and ``verify_commit`` without modifying upstream ``mlx_vlm`` files, and
    restores every patched symbol on ``__exit__``.
    """

    def __init__(
        self,
        draft_model: Any,
        *,
        sync_fn: Optional[Callable[[Any], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
        session_cls: Any = None,
        mtp_module: Any = None,
    ) -> None:
        self.draft_model = draft_model
        self.sync_fn = _default_sync if sync_fn is None else sync_fn
        self.clock = clock
        self._session_cls = session_cls
        self._mtp_module = mtp_module
        self._restores: list[tuple[Any, str, Any]] = []

        self.rounds = 0
        self.drafted_total = 0
        self.accepted_total = 0
        self.accept_hist: dict[int, int] = {}
        self.totals_s: dict[str, float] = {
            "round": 0.0,
            "draft_block": 0.0,
            "verify_target": 0.0,
            "walk_sample": 0.0,
            "draft_accept": 0.0,
            "verify_commit": 0.0,
        }

    def _patch(self, target: Any, attr: str, replacement: Any) -> None:
        orig = getattr(target, attr)
        self._restores.append((target, attr, orig))
        setattr(target, attr, replacement)

    def __enter__(self) -> "SpecPhaseTracer":
        if self.draft_model is None:
            return self
        session_cls = self._session_cls
        if session_cls is None:
            from heylook_llm.providers.common.speculative_session import SpeculativeSession

            session_cls = SpeculativeSession
        mtp_mod = self._mtp_module
        if mtp_mod is None:
            try:
                from mlx_vlm.speculative import mtp as mtp_mod
            except ImportError:
                mtp_mod = None

        tracer = self
        draft_cls = type(self.draft_model)

        orig_step = session_cls.step

        @functools.wraps(orig_step)
        def _timed_step(self_sess, *args, **kwargs):
            t0 = tracer.clock()
            res = orig_step(self_sess, *args, **kwargs)
            tracer.sync_fn(getattr(self_sess, "hidden", None))
            t1 = tracer.clock()
            tracer.totals_s["round"] += max(0.0, t1 - t0)
            tracer.rounds += 1
            acc = int(getattr(res, "accepted_count", 0) or 0)
            drf = int(getattr(res, "drafted_count", 0) or 0)
            tracer.accepted_total += acc
            tracer.drafted_total += drf
            tracer.accept_hist[acc] = tracer.accept_hist.get(acc, 0) + 1
            return res

        self._patch(session_cls, "step", _timed_step)

        if callable(getattr(session_cls, "_walk", None)):
            orig_walk = session_cls._walk

            @functools.wraps(orig_walk)
            def _timed_walk(self_sess, *args, **kwargs):
                t0 = tracer.clock()
                out = orig_walk(self_sess, *args, **kwargs)
                t1 = tracer.clock()
                tracer.totals_s["walk_sample"] += max(0.0, t1 - t0)
                return out

            self._patch(session_cls, "_walk", _timed_walk)

        if callable(getattr(draft_cls, "draft_block", None)):
            orig_draft = draft_cls.draft_block

            @functools.wraps(orig_draft)
            def _timed_draft(self_draft, *args, **kwargs):
                tracer.sync_fn((args, kwargs))
                t0 = tracer.clock()
                out = orig_draft(self_draft, *args, **kwargs)
                tracer.sync_fn(out)
                t1 = tracer.clock()
                tracer.totals_s["draft_block"] += max(0.0, t1 - t0)
                return out

            self._patch(draft_cls, "draft_block", _timed_draft)

        if callable(getattr(draft_cls, "accept_verified_tokens", None)):
            orig_accept = draft_cls.accept_verified_tokens

            @functools.wraps(orig_accept)
            def _timed_accept(self_draft, *args, **kwargs):
                t0 = tracer.clock()
                out = orig_accept(self_draft, *args, **kwargs)
                tracer.sync_fn(out)
                t1 = tracer.clock()
                tracer.totals_s["draft_accept"] += max(0.0, t1 - t0)
                return out

            self._patch(draft_cls, "accept_verified_tokens", _timed_accept)

        if mtp_mod is not None and callable(getattr(mtp_mod, "_mtp_verify_target", None)):
            orig_verify = mtp_mod._mtp_verify_target

            @functools.wraps(orig_verify)
            def _timed_verify(*args, **kwargs):
                tracer.sync_fn((args, kwargs))
                t0 = tracer.clock()
                verify = orig_verify(*args, **kwargs)
                tracer.sync_fn(verify)
                t1 = tracer.clock()
                tracer.totals_s["verify_target"] += max(0.0, t1 - t0)
                orig_commit = getattr(verify, "commit", None)
                if callable(orig_commit):
                    def _timed_commit(*c_args, **c_kwargs):
                        ct0 = tracer.clock()
                        c_out = orig_commit(*c_args, **c_kwargs)
                        tracer.sync_fn(c_out)
                        ct1 = tracer.clock()
                        tracer.totals_s["verify_commit"] += max(0.0, ct1 - ct0)
                        return c_out

                    verify.commit = _timed_commit
                return verify

            self._patch(mtp_mod, "_mtp_verify_target", _timed_verify)

        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for target, attr, orig in reversed(self._restores):
            setattr(target, attr, orig)
        self._restores.clear()

    def summary(self) -> dict[str, Any]:
        round_ms = self.totals_s["round"] * 1000.0
        sub_keys = ("draft_block", "verify_target", "walk_sample", "draft_accept", "verify_commit")
        sub_ms = {k: self.totals_s[k] * 1000.0 for k in sub_keys}
        other_ms = max(0.0, round_ms - sum(sub_ms.values()))
        denom = max(self.rounds, 1)
        phases = {}
        for k, val_ms in [*sub_ms.items(), ("other", other_ms)]:
            phases[k] = {
                "total_ms": round(val_ms, 3),
                "ms_per_round": round(val_ms / denom, 3),
                "pct": round(100.0 * val_ms / round_ms, 1) if round_ms > 0 else 0.0,
            }
        return {
            "rounds": self.rounds,
            "drafted_total": self.drafted_total,
            "accepted_total": self.accepted_total,
            "draft_accept_rate": (
                round(self.accepted_total / self.drafted_total, 4)
                if self.drafted_total
                else None
            ),
            "accept_hist": {str(k): v for k, v in sorted(self.accept_hist.items())},
            "round_ms_total": round(round_ms, 3),
            "ms_per_round": round(round_ms / denom, 3) if self.rounds else 0.0,
            "phases": phases,
        }


def _build_request(
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    seed: int,
    *,
    enable_thinking: Optional[bool],
    sampling_overrides: dict[str, Any],
):
    from heylook_llm.config import ChatRequest

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    for k, v in sampling_overrides.items():
        if v is not None:
            payload[k] = v
    return ChatRequest.model_validate(payload)


def _run_timed_request(provider, request, *, on_first_token: Optional[Callable[[], None]] = None) -> dict[str, Any]:
    effective_sampling = None
    apply_defaults = getattr(provider, "_apply_model_defaults", None)
    if callable(apply_defaults):
        try:
            merged = apply_defaults(request)
            effective_sampling = {
                k: merged.get(k)
                for k in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "presence_penalty",
                    "repetition_penalty",
                    "enable_thinking",
                )
                if k in merged
            }
        except Exception:  # noqa: BLE001
            effective_sampling = None

    t0 = time.perf_counter()
    first = last = None
    n, prompt_tokens, cached = 0, None, None
    spec_accepted = spec_drafted = spec_emitted = spec_rounds = None
    spec_accept_hist = None
    for chunk in provider.create_chat_completion(request):
        now = time.perf_counter()
        if chunk.text or getattr(chunk, "thinking", None):
            if first is None:
                first = now
                if on_first_token is not None:
                    on_first_token()
            last = now
        if chunk.generation_tokens:
            n = chunk.generation_tokens
        prompt_tokens = chunk.prompt_tokens or prompt_tokens
        if getattr(chunk, "cache", None) is not None:
            cached = chunk.cache.cached_tokens
        spec = getattr(chunk, "spec", None)
        if spec is not None:
            spec_accepted = getattr(spec, "accepted", None)
            spec_drafted = getattr(spec, "drafted", None)
            spec_emitted = getattr(spec, "emitted", None)
            spec_rounds = getattr(spec, "rounds", None)
            raw_hist = getattr(spec, "accept_hist", None)
            if raw_hist:
                pairs = raw_hist.items() if isinstance(raw_hist, dict) else raw_hist
                spec_accept_hist = {str(k): int(v) for k, v in pairs}

    wall_s = time.perf_counter() - t0
    return {
        "effective_sampling": effective_sampling,
        "ttft_s": round(first - t0, 4) if first else None,
        "decode_tps": round((n - 1) / (last - first), 2) if n > 1 and last > first else None,
        "gen_tokens": n,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "wall_s": round(wall_s, 4),
        "spec_accepted": spec_accepted,
        "spec_drafted": spec_drafted,
        "spec_emitted": spec_emitted,
        "spec_rounds": spec_rounds,
        "spec_draft_accept_rate": (
            round(spec_accepted / spec_drafted, 4)
            if spec_drafted and spec_accepted is not None
            else None
        ),
        "spec_draft_share": (
            round(spec_accepted / spec_emitted, 4)
            if spec_emitted and spec_accepted is not None
            else None
        ),
        "spec_tokens_per_round": (
            round(spec_emitted / spec_rounds, 3)
            if spec_rounds and spec_emitted is not None
            else None
        ),
        "spec_accept_hist": spec_accept_hist,
    }


def _print_pass1(label: str, row: dict[str, Any]) -> None:
    print(f"\n[Pass 1: {label}]")
    if row.get("effective_sampling"):
        s = ", ".join(f"{k}={v}" for k, v in row["effective_sampling"].items())
        print(f"  sampling: {s}")
    print(
        f"  prompt={row['prompt_tokens']} (cached={row['cached_tokens']})  "
        f"gen={row['gen_tokens']}  ttft={row['ttft_s']}s  decode={row['decode_tps']} tok/s"
    )
    if row.get("spec_emitted") is not None:
        print(
            f"  spec: accepted={row['spec_accepted']}  drafted={row['spec_drafted']}  "
            f"emitted={row['spec_emitted']}  rounds={row['spec_rounds']}  "
            f"accept/draft={row['spec_draft_accept_rate']}  "
            f"accept/emit={row['spec_draft_share']}  "
            f"tok/round={row['spec_tokens_per_round']}"
        )
        if row.get("spec_accept_hist"):
            hist = " ".join(f"{k}:{v}" for k, v in row["spec_accept_hist"].items())
            print(f"  accept_hist: {hist}")


def _print_pass2(spec_summary: Optional[dict], mod_rows: list[dict[str, Any]]) -> None:
    print("\n[Pass 2: Synchronized Breakdown]")
    if spec_summary and spec_summary.get("rounds"):
        print(
            f"  spec rounds={spec_summary['rounds']}  "
            f"ms/round={spec_summary['ms_per_round']:.2f}  "
            f"accept/draft={spec_summary['draft_accept_rate']}"
        )
        for name, info in spec_summary["phases"].items():
            print(
                f"    {name:16s} {info['ms_per_round']:8.3f} ms/round  "
                f"({info['pct']:5.1f}%)  total={info['total_ms']:.2f} ms"
            )
    if mod_rows:
        print("  traced modules:")
        for r in mod_rows:
            print(
                f"    {r['phase']:8s} {r['class_name']:32s} calls={r['calls']:5d}  "
                f"self={r['self_ms']:8.2f} ms ({r['self_ms_per_call']:.4f}/call)  "
                f"incl={r['inclusive_ms']:8.2f} ms  [{r['pattern']}]"
            )


def _prompt_text(prompt: Optional[str], words: Optional[int]) -> str:
    if prompt:
        return prompt
    if words and words > 0:
        filler = (
            "The archive held letters from a lighthouse keeper who wrote every "
            "evening about the weather, the ships, the gulls and the long dark. "
        )
        body = (filler * (words // len(filler.split()) + 1)).split()[:words]
        return "Read this carefully and summarize the key motifs.\n\n" + " ".join(body)
    return DEFAULT_PROMPT


def main() -> None:
    ap = argparse.ArgumentParser(description="Reusable in-process MLX binding & phase profiler")
    ap.add_argument("--model", required=True, help="Served model ID from heylook.toml / discovery")
    ap.add_argument("--overrides", default="{}", help="JSON config overrides merged into model config")
    ap.add_argument("--prompt", default=None, help="Prompt text (default: built-in technical prompt)")
    ap.add_argument("--prompt-words", type=int, default=None, help="Synthetic prompt length in words")
    ap.add_argument("--max-tokens", type=int, default=256, help="Pass 1 generation cap (default: 256)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--thinking", action="store_true", help="Force enable_thinking=True")
    think.add_argument("--no-thinking", action="store_true", help="Force enable_thinking=False")
    think.add_argument(
        "--both-thinking",
        action="store_true",
        help="Run Pass 1 twice in one load: thinking OFF then thinking ON",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--list-modules", action="store_true", help="Print submodule classes/counts and exit")
    ap.add_argument(
        "--trace-modules",
        default="",
        help="Comma-separated path/class substrings to time in Pass 2 (e.g. hyper_conn,router,indexer,ngram)",
    )
    ap.add_argument("--profile-steps", type=int, default=32, help="Pass 2 token cap (default: 32)")
    ap.add_argument("--skip-trace", action="store_true", help="Skip Pass 2 synchronized breakdown")
    ap.add_argument("--out", default=None, help="Write JSON output to this path")
    ap.add_argument("--no-save", action="store_true", help="Do not write a JSON file")
    args = ap.parse_args()

    inproc = _load_inproc()
    overrides = json.loads(args.overrides or "{}")
    provider, provider_name, on_worker = inproc.load_provider(args.model, overrides)
    if provider_name != "mlx":
        sys.exit(f"{args.model}: provider is {provider_name!r}; mlx_profile.py is for MLX models")

    started_at = round(time.time(), 3)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = (
        None
        if args.no_save
        else Path(
            args.out
            or REPO / "internal" / "claude" / "perf" / f"profile_{args.model}_{stamp}.json"
        )
    )
    live_dir = out_path.parent if out_path is not None else inproc.DEFAULT_PERF_DIR

    def _emit_live(phase: str, status: str = "running", **extra) -> None:
        inproc.write_live_status(
            {
                "job": "mlx_profile",
                "status": status,
                "model": args.model,
                "record_file": out_path.name if out_path is not None else None,
                "started_at": started_at,
                "phase": phase,
                **extra,
            },
            perf_dir=live_dir,
        )

    _emit_live("loading")
    t_load = time.perf_counter()
    on_worker(provider.load_model)
    load_s = round(time.perf_counter() - t_load, 3)

    try:
        bindings = inproc.collect_runtime_bindings(provider)
        _emit_live("pass0_bindings", load_s=load_s)
        print(f"[Pass 0: Runtime Bindings]  model={args.model}  load={load_s}s")
        for line in inproc.format_runtime_bindings(bindings):
            print(line)

        if args.list_modules:
            print("\n[Submodule Classes]")
            for cname, cnt, ex in list_module_classes(provider.model):
                print(f"  {cnt:4d}x  {cname:36s}  e.g. {ex}")
            return

        prompt_text = _prompt_text(args.prompt, args.prompt_words)
        sampling_overrides = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
        }

        if args.both_thinking:
            think_modes: list[tuple[str, Optional[bool]]] = [
                ("thinking_off", False),
                ("thinking_on", True),
            ]
        elif args.thinking:
            think_modes = [("thinking_on", True)]
        elif args.no_thinking:
            think_modes = [("thinking_off", False)]
        else:
            think_modes = [("model_default", None)]

        pass1_results: dict[str, dict[str, Any]] = {}
        for idx, (label, think_flag) in enumerate(think_modes):
            _emit_live(f"pass1:{label}", completed_steps=idx, total_steps=len(think_modes) + (0 if args.skip_trace else 1))
            # Unique nonce per pass avoids prefix-cache crosstalk between modes.
            req_prompt = f"[profile:{args.seed}:{idx}] {prompt_text}"
            req = _build_request(
                args.model,
                req_prompt,
                args.max_tokens,
                args.seed + idx,
                enable_thinking=think_flag,
                sampling_overrides=sampling_overrides,
            )
            res = on_worker(lambda r=req: _run_timed_request(provider, r))
            pass1_results[label] = res
            _print_pass1(label, res)
            _emit_live(
                f"pass1:{label}:done",
                completed_steps=idx + 1,
                total_steps=len(think_modes) + (0 if args.skip_trace else 1),
                last_metrics={
                    "ttft_s": res["ttft_s"],
                    "decode_tps": res["decode_tps"],
                    "spec_draft_accept_rate": res["spec_draft_accept_rate"],
                    "spec_tokens_per_round": res["spec_tokens_per_round"],
                },
            )

        pass2_result: Optional[dict[str, Any]] = None
        if not args.skip_trace:
            patterns = [p.strip() for p in args.trace_modules.split(",") if p.strip()]
            draft_entry = getattr(provider, "_draft", None)
            draft_model = (
                draft_entry[0]
                if isinstance(draft_entry, tuple) and len(draft_entry) >= 1
                else None
            )
            if draft_model is not None or patterns:
                _emit_live(
                    "pass2_trace",
                    completed_steps=len(think_modes),
                    total_steps=len(think_modes) + 1,
                )
                state = {"phase": "prefill"}
                req = _build_request(
                    args.model,
                    f"[profile:{args.seed}:trace] {prompt_text}",
                    args.profile_steps,
                    args.seed + 99,
                    enable_thinking=think_modes[-1][1],
                    sampling_overrides=sampling_overrides,
                )

                def _run_pass2():
                    spec_tracer = SpecPhaseTracer(draft_model)
                    mod_tracer = ModuleTracer(
                        [provider.model, draft_model],
                        patterns,
                        phase_fn=lambda: state["phase"],
                    )
                    with spec_tracer, mod_tracer:
                        run_row = _run_timed_request(
                            provider,
                            req,
                            on_first_token=lambda: state.__setitem__("phase", "decode"),
                        )
                    return run_row, spec_tracer.summary(), mod_tracer.summary()

                run_row, spec_sum, mod_rows = on_worker(_run_pass2)
                pass2_result = {
                    "profile_steps": args.profile_steps,
                    "trace_modules": patterns,
                    "run": run_row,
                    "spec_phases": spec_sum if draft_model is not None else None,
                    "modules": mod_rows,
                }
                _print_pass2(pass2_result["spec_phases"], mod_rows)

        record = {
            "model": args.model,
            "overrides": overrides,
            "load_s": load_s,
            "bindings": bindings,
            "pass1": pass1_results,
            "pass2": pass2_result,
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(record, indent=1))
            print(f"\nwrote {out_path}")
        _emit_live(
            "done",
            status="done",
            completed_steps=len(think_modes) + (0 if args.skip_trace else 1),
            total_steps=len(think_modes) + (0 if args.skip_trace else 1),
        )
    finally:
        try:
            on_worker(provider.unload)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
