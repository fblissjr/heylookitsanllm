"""Live Benchmark & Profile Dashboard for ``scripts/perf_ab.py`` and ``scripts/mlx_profile.py``.

Zero external dependencies: pure Python stdlib ``ThreadingHTTPServer`` serving a
self-contained HTML/CSS/SVG/JS observatory over ``internal/claude/perf/``.
Derives all A/B verdicts, contamination checks, and aggregations directly from
``scripts/perf_ab.py`` (never duplicated in JS).

Usage:
    uv run python scripts/perf_dashboard.py [--host 127.0.0.1] [--port 8787] [--open]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
_CACHE: dict[str, Any] = {}


def _load_sibling(name: str):
    mod = _CACHE.get(name)
    if mod is None:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_heylook_dash_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE[name] = mod
    return mod


def resolve_run_path(perf_dir: Path, filename: str) -> Path | None:
    """Safely resolve a single JSON basename inside ``perf_dir`` (no traversal/escapes)."""
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename.startswith(".")
        or not filename.endswith(".json")
        or Path(filename).name != filename
    ):
        return None
    root = perf_dir.resolve()
    candidate = root / filename
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_file():
        return None
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def host_snapshot() -> dict[str, Any]:
    """Lightweight current host GPU & RAM snapshot (never raises)."""
    out: dict[str, Any] = {"ts": round(time.time(), 2)}
    try:
        perf_ab = _load_sibling("perf_ab")
        out.update(perf_ab.gpu_counters())
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        out["ram_avail_gb"] = round(vm.available / 1e9, 2)
        out["ram_total_gb"] = round(vm.total / 1e9, 2)
        out["swap_gb"] = round(sw.used / 1e9, 2)
    except Exception:  # noqa: BLE001
        pass
    return out


def _summarize_values(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    return {
        "median": round(float(statistics.median(vals)), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
        "n": len(vals),
    }


def enrich_ab_record(record: dict[str, Any]) -> dict[str, Any]:
    """Compute verdicts, contamination, spec summaries, and bindings via ``perf_ab``."""
    perf_ab = _load_sibling("perf_ab")
    arms = record.get("arms") or {}
    names = list(arms)
    if not names:
        return {
            "arms": [],
            "metrics": [],
            "spec_metrics": [],
            "spec_hists": [],
            "arm_bindings": {},
            "contamination": [],
            "overall": "no runs",
            "non_default_sampling": {},
        }

    values = {n: perf_ab.arm_values(arms[n]) for n in names}
    spec_values = {n: perf_ab.arm_spec_values(arms[n]) for n in names}
    spec_hists = {n: perf_ab.arm_spec_hists(arms[n]) for n in names}
    base = names[0]

    metric_rows = []
    verdicts_list: list[str] = []
    for wl, metric in sorted({k for v in values.values() for k in v}):
        higher = perf_ab.METRICS.get(metric, False)
        per_arm = {n: _summarize_values(values[n].get((wl, metric), [])) for n in names}
        vs_base: dict[str, str] = {}
        delta_pct: dict[str, float | None] = {}
        base_med = per_arm[base]["median"] if per_arm.get(base) else None
        for n in names[1:]:
            v = perf_ab.verdict(values[base].get((wl, metric), []), values[n].get((wl, metric), []), higher)
            vs_base[n] = v
            verdicts_list.append(v)
            n_med = per_arm[n]["median"] if per_arm.get(n) else None
            if base_med and n_med is not None:
                delta_pct[n] = round(100.0 * (n_med - base_med) / base_med, 2)
            else:
                delta_pct[n] = None
        metric_rows.append({
            "workload": wl,
            "metric": metric,
            "higher_is_better": higher,
            "arms": per_arm,
            "verdicts": vs_base,
            "delta_pct": delta_pct,
        })

    spec_rows = []
    for wl, metric in sorted({k for v in spec_values.values() for k in v}):
        spec_rows.append({
            "workload": wl,
            "metric": metric,
            "arms": {n: _summarize_values(spec_values[n].get((wl, metric), [])) for n in names},
        })

    hist_rows = []
    for wl, field in sorted({k for v in spec_hists.values() for k in v}):
        hist_rows.append({
            "workload": wl,
            "field": field,
            "arms": {n: spec_hists[n].get((wl, field), {}) for n in names},
        })

    arm_bindings: dict[str, Any] = {}
    for n in names:
        runs = arms[n].get("runs") or []
        b = next((r.get("bindings") for r in runs if isinstance(r.get("bindings"), dict)), None)
        arm_bindings[n] = b

    contam = perf_ab.contamination(record)
    sampling = record.get("sampling") if isinstance(record.get("sampling"), dict) else {}
    non_default = {
        k: v for k, v in sampling.items()
        if k in perf_ab.DEFAULT_SAMPLING and perf_ab.DEFAULT_SAMPLING[k] != v
    }
    return {
        "arms": names,
        "metrics": metric_rows,
        "spec_metrics": spec_rows,
        "spec_hists": hist_rows,
        "arm_bindings": arm_bindings,
        "contamination": contam,
        "overall": "contaminated" if contam else perf_ab.overall(verdicts_list),
        "non_default_sampling": non_default,
    }


def list_runs(perf_dir: Path) -> list[dict[str, Any]]:
    """List ``ab_*.json`` and ``profile_*.json`` files newest-first with compact summaries."""
    if not perf_dir.is_dir():
        return []
    entries = []
    for p in perf_dir.iterdir():
        if not p.is_file() or p.suffix != ".json" or p.name.startswith("."):
            continue
        if p.name.startswith("ab_"):
            kind = "ab"
        elif p.name.startswith("profile_"):
            kind = "profile"
        else:
            continue
        try:
            st = p.stat()
            data = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        item: dict[str, Any] = {
            "filename": p.name,
            "kind": kind,
            "model": data.get("model") or p.stem,
            "mtime": round(st.st_mtime, 2),
            "size_bytes": st.st_size,
            "status": data.get("status", "done"),
        }
        if kind == "ab":
            arms = data.get("arms") or {}
            names = list(arms)
            done_runs = sum(len(arms[n].get("runs") or []) for n in names)
            expected = int(data.get("rounds") or 0) * len(names)
            enriched = enrich_ab_record(data)
            item["summary"] = {
                "arms": names,
                "completed_runs": done_runs,
                "expected_runs": expected,
                "overall": enriched["overall"],
                "contaminated": bool(enriched["contamination"]),
            }
        else:
            p1 = data.get("pass1") or {}
            first_key = next(iter(p1), None)
            first_row = p1.get(first_key) if first_key else {}
            item["summary"] = {
                "modes": list(p1),
                "decode_tps": first_row.get("decode_tps") if isinstance(first_row, dict) else None,
                "has_pass2": bool(data.get("pass2")),
            }
        entries.append(item)
    entries.sort(key=lambda e: e["mtime"], reverse=True)
    return entries


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Heylook Perf &amp; Profile Observatory</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg-light: #f6f7f9;
      --bg-dark: #0e1116;
      --surface-light: #ffffff;
      --surface-dark: #161b22;
      --surface2-light: #eef1f5;
      --surface2-dark: #1f2630;
      --border-light: #d7dde6;
      --border-dark: #2c3542;
      --text-light: #141923;
      --text-dark: #e6edf3;
      --muted-light: #576375;
      --muted-dark: #8b949e;
      --accent-light: #2563eb;
      --accent-dark: #60a5fa;
      --good-light: #15803d;
      --good-dark: #4ade80;
      --bad-light: #b91c1c;
      --bad-dark: #f87171;
      --warn-light: #b45309;
      --warn-dark: #fbbf24;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface2: var(--surface2-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --accent: var(--accent-light);
      --good: var(--good-light);
      --bad: var(--bad-light);
      --warn: var(--warn-light);
      --arm-0: #64748b;
      --arm-1: #2563eb;
      --arm-2: #10b981;
      --arm-3: #f59e0b;
      --arm-4: #a855f7;
      --arm-5: #ec4899;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;
      --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface2: var(--surface2-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --accent: var(--accent-dark);
        --good: var(--good-dark);
        --bad: var(--bad-dark);
        --warn: var(--warn-dark);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface2: light-dark(var(--surface2-light), var(--surface2-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --good: light-dark(var(--good-light), var(--good-dark));
        --bad: light-dark(var(--bad-light), var(--bad-dark));
        --warn: light-dark(var(--warn-light), var(--warn-dark));
      }
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      font-size: 14px;
    }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 18px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 12.5px; }
    .controls label { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); cursor: pointer; }
    .btn {
      font: inherit;
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface2);
      color: var(--text);
      cursor: pointer;
    }
    .btn:hover { border-color: var(--accent); }
    .btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
      font-family: var(--font-mono);
      border: 1px solid var(--border);
      background: var(--surface2);
    }
    .pill.good { color: var(--good); border-color: color-mix(in srgb, var(--good) 45%, var(--border)); }
    .pill.bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 45%, var(--border)); }
    .pill.warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, var(--border)); }
    .pill.live { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 55%, var(--border)); }
    .dot {
      width: 8px; height: 8px; border-radius: 50%; background: var(--muted);
    }
    .pill.live .dot { background: var(--accent); animation: pulse 1.3s ease-in-out infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.25; } }
    @media (prefers-reduced-motion: reduce) { .pill.live .dot { animation: none; } }

    .layout {
      display: grid;
      grid-template-columns: 290px minmax(0, 1fr);
      min-height: calc(100vh - 50px);
    }
    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
      .sidebar { max-height: 260px; border-right: none; border-bottom: 1px solid var(--border); }
    }

    .sidebar {
      background: var(--surface);
      border-right: 1px solid var(--border);
      overflow-y: auto;
      padding: 12px;
    }
    .sidebar h2 {
      margin: 0 0 8px;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }
    .run-item {
      display: block;
      width: 100%;
      text-align: left;
      padding: 9px 10px;
      margin-bottom: 6px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      cursor: pointer;
    }
    .run-item:hover { border-color: var(--accent); }
    .run-item.selected {
      border-color: var(--accent);
      background: color-mix(in srgb, var(--accent) 12%, var(--surface));
    }
    .run-item-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .run-model { font-weight: 600; font-size: 12.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .run-meta { font-size: 11px; color: var(--muted); font-family: var(--font-mono); margin-top: 3px; }

    .main { padding: 16px 20px 36px; display: flex; flex-direction: column; gap: 16px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .card h3 {
      margin: 0 0 10px;
      font-size: 13.5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }
    .kpi-row { display: flex; flex-wrap: wrap; gap: 10px; }
    .kpi {
      flex: 1 1 130px;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 11px;
    }
    .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 17px; font-weight: 700; font-family: var(--font-mono); font-variant-numeric: tabular-nums; margin-top: 2px; }
    .kpi-sub { font-size: 11px; color: var(--muted); font-family: var(--font-mono); }

    .progress-track {
      height: 8px;
      border-radius: 999px;
      background: var(--surface2);
      overflow: hidden;
      margin: 8px 0;
    }
    .progress-fill { height: 100%; background: var(--accent); transition: width 0.3s ease; }

    .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-bottom: 8px; }
    .legend-item { display: inline-flex; align-items: center; gap: 6px; font-family: var(--font-mono); }
    .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

    svg.chart { width: 100%; height: auto; display: block; font-family: var(--font-mono); }
    .alert {
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid var(--bad);
      background: color-mix(in srgb, var(--bad) 10%, var(--surface));
      color: var(--bad);
      font-size: 12.5px;
    }
    .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
    .muted { color: var(--muted); }

    /* Responsive + Sortable Tables (Modern Web Guidance) */
    .table-wrapper {
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(480px, 70vh);
      container-type: inline-size;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .table-wrapper:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    table {
      width: 100%;
      min-inline-size: 560px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 12.5px;
    }
    caption {
      text-align: left;
      font-weight: 600;
      padding: 8px 10px;
      color: var(--muted);
      font-size: 12px;
      background: var(--surface2);
      border-bottom: 1px solid var(--border);
    }
    thead {
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: var(--surface2);
    }
    th, td {
      padding: 7px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    td.num, th.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
    th:has(> button) { padding: 0; }
    th > button {
      width: 100%;
      min-height: 30px;
      padding: 7px 10px;
      border: none;
      background: transparent;
      color: inherit;
      font: inherit;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      cursor: pointer;
    }
    th.num > button { justify-content: flex-end; }
    th > button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
    .sort-icon { opacity: 0.35; font-size: 10px; }
    th[aria-sort="ascending"] .sort-icon::after { content: "▲"; }
    th[aria-sort="descending"] .sort-icon::after { content: "▼"; }
    th:not([aria-sort]) .sort-icon::after { content: "⇅"; }
    th[aria-sort] .sort-icon { opacity: 1; color: var(--accent); }

    .sr-only {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip-path: inset(50%);
      white-space: nowrap;
    }
    .tab-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .empty { color: var(--muted); padding: 28px; text-align: center; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span>Heylook Perf &amp; Profile Observatory</span>
      <span id="live-pill" class="pill"><span class="dot"></span><span id="live-pill-text">IDLE</span></span>
    </div>
    <div class="controls">
      <span id="host-badge" class="pill mono">GPU - · RAM -</span>
      <label><input type="checkbox" id="chk-auto" checked> Auto-refresh</label>
      <label><input type="checkbox" id="chk-follow" checked> Follow live</label>
      <button type="button" class="btn" id="btn-refresh">Refresh</button>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar">
      <h2>Runs in internal/claude/perf</h2>
      <div id="run-list"><div class="empty">Loading…</div></div>
    </aside>
    <main class="main">
      <section id="live-panel" class="card" hidden></section>
      <div id="detail-root"><div class="card empty">Select a run on the left or start <code>perf_ab.py</code> / <code>mlx_profile.py</code>.</div></div>
    </main>
  </div>

  <script>
    const ARM_COLORS = ["#64748b", "#2563eb", "#10b981", "#f59e0b", "#a855f7", "#ec4899"];
    const PHASE_COLORS = {
      draft_block: "#3b82f6",
      verify_target: "#ef4444",
      walk_sample: "#f59e0b",
      draft_accept: "#10b981",
      verify_commit: "#8b5cf6",
      other: "#64748b",
    };

    const state = {
      runs: [],
      selected: null,
      live: null,
      host: null,
      timelineArm: null,
      modulePhaseFilter: "all",
      pollTimer: null,
    };

    function esc(v) {
      return String(v ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }

    function fmtNum(v, digits = 2) {
      if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
      return Number(v).toFixed(digits);
    }

    function fmtTime(ts) {
      if (!ts) return "";
      const d = new Date(ts * 1000);
      return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    }

    function verdictClass(v) {
      if (v === "better" || v === "free lunch") return "good";
      if (v === "worse" || v === "regression" || v === "contaminated") return "bad";
      if (v === "tradeoff" || v === "running") return "warn";
      return "";
    }

    function renderHostAndLive() {
      const h = state.host || {};
      const gpu = h.gpu_util !== undefined && h.gpu_util !== null ? `${h.gpu_util}%` : "-";
      const ram = h.ram_avail_gb !== undefined ? `${h.ram_avail_gb}/${h.ram_total_gb} GB avail` : "-";
      document.getElementById("host-badge").textContent = `GPU ${gpu} · RAM ${ram}`;

      const live = state.live;
      const isRunning = Boolean(live && live.status === "running" && live.alive);
      const pill = document.getElementById("live-pill");
      const pillText = document.getElementById("live-pill-text");
      const panel = document.getElementById("live-panel");

      if (isRunning) {
        pill.className = "pill live";
        pillText.textContent = `LIVE · ${live.job || "job"} · ${live.phase || "running"}`;
        const total = Math.max(1, Number(live.total_steps || 1));
        const done = Number(live.completed_steps || 0);
        const pct = Math.min(100, Math.round((100 * done) / total));
        const elapsed = live.started_at ? Math.max(0, Math.round(Date.now() / 1000 - live.started_at)) : 0;
        const mins = Math.floor(elapsed / 60);
        const secs = elapsed % 60;
        const sample = live.live_sample || {};
        const lm = live.last_metrics || {};
        panel.hidden = false;
        panel.innerHTML = `
          <h3>
            <span>Active Run: <span class="mono">${esc(live.model)}</span></span>
            <span class="pill live"><span class="dot"></span>${esc(live.phase || "running")} · ${mins}m ${secs}s</span>
          </h3>
          <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
          <div class="kpi-row">
            <div class="kpi"><div class="kpi-label">Progress</div><div class="kpi-val">${done} / ${total}</div><div class="kpi-sub">${live.arm ? `arm=${esc(live.arm)} r${live.round ?? 0}` : esc(live.job)}</div></div>
            <div class="kpi"><div class="kpi-label">Last Decode</div><div class="kpi-val">${lm.decode_tps ? fmtNum(lm.decode_tps, 1) + " t/s" : "-"}</div><div class="kpi-sub">TTFT ${lm.ttft_s ? fmtNum(lm.ttft_s, 2) + "s" : "-"}</div></div>
            <div class="kpi"><div class="kpi-label">Last Spec</div><div class="kpi-val">${lm.spec_draft_accept_rate != null ? fmtNum(lm.spec_draft_accept_rate * 100, 1) + "%" : "-"}</div><div class="kpi-sub">${lm.spec_tokens_per_round != null ? fmtNum(lm.spec_tokens_per_round, 2) + " tok/rnd" : ""}</div></div>
            <div class="kpi"><div class="kpi-label">Live GPU / MLX</div><div class="kpi-val">${sample.gpu_util != null ? sample.gpu_util + "%" : gpu}</div><div class="kpi-sub">${sample.mlx_active_gb != null ? `MLX ${sample.mlx_active_gb} / ${sample.mlx_peak_gb} GB` : ""}</div></div>
          </div>
        `;
      } else {
        pill.className = "pill";
        pillText.textContent = "IDLE";
        panel.hidden = true;
      }
    }

    function renderRunList() {
      const root = document.getElementById("run-list");
      if (!state.runs.length) {
        root.innerHTML = '<div class="empty">No <code>ab_*.json</code> or <code>profile_*.json</code> files yet.</div>';
        return;
      }
      root.innerHTML = state.runs.map((r) => {
        const sel = r.filename === state.selected ? " selected" : "";
        const badgeText = r.status === "running"
          ? "running"
          : (r.kind === "ab" ? (r.summary?.overall || "ab") : "profile");
        const badgeCls = verdictClass(badgeText);
        const sub = r.kind === "ab"
          ? `${(r.summary?.arms || []).join(" vs ")} · ${r.summary?.completed_runs ?? 0}/${r.summary?.expected_runs ?? 0}`
          : `${(r.summary?.modes || []).join(", ")}${r.summary?.decode_tps ? ` · ${fmtNum(r.summary.decode_tps, 1)} t/s` : ""}`;
        return `
          <button type="button" class="run-item${sel}" data-file="${esc(r.filename)}">
            <div class="run-item-top">
              <span class="run-model" title="${esc(r.model)}">${esc(r.model)}</span>
              <span class="pill ${badgeCls}">${esc(badgeText)}</span>
            </div>
            <div class="run-meta">${esc(r.kind.toUpperCase())} · ${esc(fmtTime(r.mtime))}</div>
            <div class="run-meta">${esc(sub)}</div>
          </button>
        `;
      }).join("");

      for (const btn of root.querySelectorAll(".run-item")) {
        btn.addEventListener("click", () => {
          state.selected = btn.dataset.file;
          state.timelineArm = null;
          renderRunList();
          loadSelectedRun();
        });
      }
    }

    function renderGroupedBarSvg(rows, armNames, unit, higherIsBetter) {
      if (!rows.length) return '<div class="empty">No measurements yet.</div>';
      const maxVal = Math.max(1e-6, ...rows.flatMap((r) => armNames.map((n) => (r.arms[n]?.max ?? r.arms[n]?.median ?? 0))));
      const W = 560;
      const padL = 112, padR = 136, padT = 10, barH = 16, gapBar = 4, gapGroup = 14;
      const groupH = armNames.length * (barH + gapBar) + gapGroup;
      const H = padT + rows.length * groupH + 8;
      const plotW = W - padL - padR;

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Grouped comparison chart">`;
      rows.forEach((row, gi) => {
        const gy = padT + gi * groupH;
        const label = row.metric.startsWith("followup_") ? `${row.workload} (t2)` : row.workload;
        svg += `<text x="${padL - 8}" y="${gy + (armNames.length * (barH + gapBar)) / 2 + 3}" text-anchor="end" font-size="11" fill="currentColor">${esc(label)}</text>`;
        armNames.forEach((name, ai) => {
          const stat = row.arms[name];
          const y = gy + ai * (barH + gapBar);
          const color = ARM_COLORS[ai % ARM_COLORS.length];
          if (!stat) {
            svg += `<text x="${padL + 4}" y="${y + 12}" font-size="10" fill="currentColor" opacity="0.5">-</text>`;
            return;
          }
          const w = Math.max(2, (stat.median / maxVal) * plotW);
          const xMin = padL + (stat.min / maxVal) * plotW;
          const xMax = padL + (stat.max / maxVal) * plotW;
          svg += `<rect x="${padL}" y="${y}" width="${w.toFixed(1)}" height="${barH}" rx="3" fill="${color}" opacity="0.86"></rect>`;
          svg += `<line x1="${xMin.toFixed(1)}" y1="${y + barH / 2}" x2="${xMax.toFixed(1)}" y2="${y + barH / 2}" stroke="currentColor" stroke-width="1.5" opacity="0.7"></line>`;
          svg += `<line x1="${xMin.toFixed(1)}" y1="${y + 3}" x2="${xMin.toFixed(1)}" y2="${y + barH - 3}" stroke="currentColor" stroke-width="1.5" opacity="0.7"></line>`;
          svg += `<line x1="${xMax.toFixed(1)}" y1="${y + 3}" x2="${xMax.toFixed(1)}" y2="${y + barH - 3}" stroke="currentColor" stroke-width="1.5" opacity="0.7"></line>`;
          const delta = ai > 0 && row.delta_pct[name] != null ? ` (${row.delta_pct[name] >= 0 ? "+" : ""}${row.delta_pct[name]}%)` : "";
          const txt = `${fmtNum(stat.median, unit === "s" ? 2 : 1)}${unit}${delta}`;
          svg += `<text x="${Math.min(W - 4, padL + Math.max(w, xMax - padL) + 6).toFixed(1)}" y="${y + 12}" font-size="10.5" fill="currentColor">${esc(txt)}</text>`;
        });
      });
      svg += "</svg>";
      return svg;
    }

    function renderHistSvg(histMap, title) {
      const entries = Object.entries(histMap || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
      const total = entries.reduce((s, [, v]) => s + Number(v), 0);
      if (!total) return '<div class="muted mono" style="font-size:11.5px">no histogram</div>';
      const W = 280, H = 92, padL = 24, padB = 20, padT = 16;
      const plotW = W - padL - 10, plotH = H - padT - padB;
      const bw = Math.min(36, plotW / Math.max(entries.length, 1) - 8);
      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">`;
      entries.forEach(([k, v], i) => {
        const pct = (100 * Number(v)) / total;
        const h = (pct / 100) * plotH;
        const x = padL + i * (plotW / entries.length) + 4;
        const y = padT + (plotH - h);
        svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" rx="3" fill="var(--accent)" opacity="0.85"></rect>`;
        svg += `<text x="${(x + bw / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="currentColor">${pct.toFixed(0)}%</text>`;
        svg += `<text x="${(x + bw / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" font-size="10" fill="currentColor">${esc(k)}</text>`;
      });
      svg += "</svg>";
      return svg;
    }

    function renderTimelineSvg(samples) {
      if (!samples || !samples.length) return '<div class="empty">No samples recorded.</div>';
      const W = 720, H = 175, padL = 44, padR = 44, padT = 14, padB = 24;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const maxT = Math.max(1, ...samples.map((s) => Number(s.t || 0)));
      const maxMem = Math.max(1, ...samples.map((s) => Math.max(Number(s.footprint_gb || 0), Number(s.mlx_peak_gb || 0), Number(s.mlx_active_gb || 0))));

      function poly(getter, maxY, color, dash = "") {
        const pts = samples
          .map((s) => {
            const v = getter(s);
            if (v === null || v === undefined) return null;
            const x = padL + (Number(s.t || 0) / maxT) * plotW;
            const y = padT + plotH - (Number(v) / maxY) * plotH;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .filter(Boolean);
        if (!pts.length) return "";
        return `<polyline fill="none" stroke="${color}" stroke-width="1.8" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts.join(" ")}"></polyline>`;
      }

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Memory and GPU timeline">`;
      svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--border)"></line>`;
      svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--border)"></line>`;
      svg += `<text x="${padL - 6}" y="${padT + 9}" text-anchor="end" font-size="10" fill="currentColor">${maxMem.toFixed(0)}GB</text>`;
      svg += `<text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" font-size="10" fill="currentColor">0</text>`;
      svg += `<text x="${W - padR + 6}" y="${padT + 9}" font-size="10" fill="#f59e0b">100%</text>`;
      svg += `<text x="${padL + plotW}" y="${H - 5}" text-anchor="end" font-size="10" fill="currentColor">${maxT.toFixed(0)}s</text>`;
      svg += poly((s) => s.footprint_gb, maxMem, "#2563eb");
      svg += poly((s) => s.mlx_active_gb, maxMem, "#10b981");
      svg += poly((s) => s.mlx_peak_gb, maxMem, "#a855f7", "4,3");
      svg += poly((s) => s.gpu_util, 100, "#f59e0b", "2,2");
      svg += "</svg>";
      return svg;
    }

    function renderABView(data) {
      const root = document.getElementById("detail-root");
      const comp = data.computed || {};
      const armNames = comp.arms || Object.keys(data.arms || {});
      const legendHtml = `<div class="legend">${armNames.map((n, i) =>
        `<span class="legend-item"><span class="swatch" style="background:${ARM_COLORS[i % ARM_COLORS.length]}"></span>${esc(n)}</span>`
      ).join("")}</div>`;

      const decodeRows = (comp.metrics || []).filter((r) => r.metric === "decode_tps" || r.metric === "followup_decode_tps");
      const ttftRows = (comp.metrics || []).filter((r) => r.metric === "ttft_s" || r.metric === "followup_ttft_s");
      const contam = comp.contamination || [];
      const nonDef = comp.non_default_sampling || {};
      const cond = data.conditions || {};
      const vers = cond.versions || {};

      let html = `
        <section class="card">
          <h3>
            <span>${esc(data.model)} <span class="muted mono" style="font-size:12px">(${data.rounds}r × ${data.reps} reps)</span></span>
            <span class="pill ${verdictClass(comp.overall)}">${esc(comp.overall || data.status || "ab")}</span>
          </h3>
          <div class="mono muted" style="font-size:12px">
            ${esc(cond.machine || "-")} · macOS ${esc(cond.macos || "-")} · mlx ${esc(vers.mlx || "-")} · mlx-vlm ${esc(vers["mlx-vlm"] || "-")} · gpu_max=${esc(data.gpu_max ?? 5)}%
            ${Object.keys(nonDef).length ? ` · sampling: ${esc(Object.entries(nonDef).map(([k, v]) => `${k}=${v}`).join(", "))}` : ""}
            ${data.max_tokens ? ` · max_tokens=${esc(data.max_tokens)}` : ""}
          </div>
          ${contam.length ? `<div class="alert" style="margin-top:10px"><strong>Contaminated run (no verdict):</strong><br>${contam.map(esc).join("<br>")}</div>` : ""}
        </section>

        <div class="grid-2">
          <section class="card">
            <h3>Decode Throughput (tok/s · median with min..max)</h3>
            ${legendHtml}
            ${renderGroupedBarSvg(decodeRows, armNames, " t/s", true)}
          </section>
          <section class="card">
            <h3>TTFT (seconds · lower is better)</h3>
            ${legendHtml}
            ${renderGroupedBarSvg(ttftRows, armNames, "s", false)}
          </section>
        </div>
      `;

      if ((comp.spec_metrics || []).length || (comp.spec_hists || []).length) {
        const histCards = (comp.spec_hists || []).map((row) => `
          <div style="margin-bottom:12px">
            <div class="mono muted" style="font-size:12px;margin-bottom:6px">${esc(row.workload)} · ${esc(row.field)}</div>
            <div class="kpi-row">
              ${armNames.map((n) => `
                <div class="kpi">
                  <div class="kpi-label">${esc(n)}</div>
                  ${renderHistSvg(row.arms[n], `${row.workload} ${n}`)}
                </div>
              `).join("")}
            </div>
          </div>
        `).join("");

        const specTableRows = (comp.spec_metrics || []).map((r) => `
          <tr>
            <td>${esc(r.workload)}</td>
            <td class="mono">${esc(r.metric)}</td>
            ${armNames.map((n) => `<td class="num">${r.arms[n] ? `${fmtNum(r.arms[n].median, 3)} <span class="muted">[${fmtNum(r.arms[n].min, 3)}..${fmtNum(r.arms[n].max, 3)}]</span>` : "-"}</td>`).join("")}
          </tr>
        `).join("");

        html += `
          <section class="card">
            <h3>Speculative Telemetry &amp; Accept-Length Distribution (informational)</h3>
            ${histCards}
            ${specTableRows ? `
              <div tabindex="0" role="region" aria-labelledby="ab-spec-cap" class="table-wrapper">
                <table>
                  <caption id="ab-spec-cap">Informational speculative decoding ratios</caption>
                  <thead><tr><th scope="col">Workload</th><th scope="col">Metric</th>${armNames.map((n) => `<th scope="col" class="num">${esc(n)}</th>`).join("")}</tr></thead>
                  <tbody>${specTableRows}</tbody>
                </table>
              </div>
            ` : ""}
          </section>
        `;
      }

      // System & Memory Timeline
      const chosenArm = state.timelineArm && data.arms?.[state.timelineArm] ? state.timelineArm : armNames[0];
      const latestRun = (data.arms?.[chosenArm]?.runs || []).slice(-1)[0];
      html += `
        <section class="card">
          <h3>System &amp; Memory Timeline</h3>
          <div class="tab-row">
            ${armNames.map((n) => `<button type="button" class="btn timeline-tab${n === chosenArm ? " active" : ""}" data-arm="${esc(n)}">${esc(n)}</button>`).join("")}
          </div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:#2563eb"></span>footprint GB</span>
            <span class="legend-item"><span class="swatch" style="background:#10b981"></span>MLX active GB</span>
            <span class="legend-item"><span class="swatch" style="background:#a855f7"></span>MLX peak GB</span>
            <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>GPU util %</span>
          </div>
          ${renderTimelineSvg(latestRun?.samples || [])}
        </section>
      `;

      // Bindings comparison
      const hasBindings = Object.values(comp.arm_bindings || {}).some(Boolean);
      if (hasBindings) {
        html += `
          <section class="card">
            <h3>Runtime Bindings by Arm</h3>
            <div class="kpi-row">
              ${armNames.map((n) => {
                const b = comp.arm_bindings[n];
                if (!b) return `<div class="kpi"><div class="kpi-label">${esc(n)}</div><div class="kpi-sub">not recorded</div></div>`;
                const stamps = Object.entries(b.module_stamps || {}).map(([k, d]) =>
                  `${k}={${Object.entries(d).map(([vk, vc]) => `${vk}×${vc}`).join(",")}}`
                ).join(" · ");
                return `
                  <div class="kpi">
                    <div class="kpi-label">${esc(n)}</div>
                    <div class="kpi-val" style="font-size:13.5px">block_size=${esc(b.draft_block_size ?? "-")} · ${(b.patches || []).length} patches</div>
                    <div class="kpi-sub">${esc(stamps || "no module stamps")}</div>
                    <div class="kpi-sub" style="margin-top:4px">${esc((b.patches || []).join(", "))}</div>
                  </div>
                `;
              }).join("")}
            </div>
          </section>
        `;
      }

      // Full Metrics Table
      const allRows = (comp.metrics || []).map((r) => `
        <tr>
          <td>${esc(r.workload)}</td>
          <td class="mono">${esc(r.metric)}</td>
          ${armNames.map((n) => `<td class="num">${r.arms[n] ? `${fmtNum(r.arms[n].median, 3)} <span class="muted">[${fmtNum(r.arms[n].min, 3)}..${fmtNum(r.arms[n].max, 3)}]</span>` : "-"}</td>`).join("")}
          <td>${armNames.slice(1).map((n) => `<span class="pill ${verdictClass(r.verdicts[n])}">${esc(n)}: ${esc(r.verdicts[n])}</span>`).join(" ")}</td>
        </tr>
      `).join("");

      html += `
        <section class="card">
          <h3>All Metrics &amp; Verdicts</h3>
          <div tabindex="0" role="region" aria-labelledby="ab-all-cap" class="table-wrapper">
            <table>
              <caption id="ab-all-cap">Complete A/B metric breakdown (verdicts computed by perf_ab.py)</caption>
              <thead><tr><th scope="col">Workload</th><th scope="col">Metric</th>${armNames.map((n) => `<th scope="col" class="num">${esc(n)}</th>`).join("")}<th scope="col">Verdict vs ${esc(armNames[0] || "base")}</th></tr></thead>
              <tbody>${allRows}</tbody>
            </table>
          </div>
        </section>
      `;

      root.innerHTML = html;
      for (const btn of root.querySelectorAll(".timeline-tab")) {
        btn.addEventListener("click", () => {
          state.timelineArm = btn.dataset.arm;
          renderABView(data);
        });
      }
    }

    function renderPhaseStackedBarSvg(phases) {
      const entries = Object.entries(phases || {});
      const total = entries.reduce((s, [, info]) => s + Number(info.ms_per_round || 0), 0);
      if (!total) return "";
      const W = 720, H = 40;
      let x = 0;
      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Speculative round phase breakdown">`;
      entries.forEach(([name, info]) => {
        const w = (Number(info.ms_per_round || 0) / total) * W;
        const color = PHASE_COLORS[name] || "#64748b";
        if (w > 0.5) {
          svg += `<rect x="${x.toFixed(1)}" y="6" width="${w.toFixed(1)}" height="28" fill="${color}"><title>${esc(name)}: ${fmtNum(info.ms_per_round, 2)} ms/round (${info.pct}%)</title></rect>`;
          if (w > 54) {
            svg += `<text x="${(x + w / 2).toFixed(1)}" y="24" text-anchor="middle" font-size="10.5" fill="#fff">${esc(name)} ${info.pct}%</text>`;
          }
        }
        x += w;
      });
      svg += "</svg>";
      return svg;
    }

    function wireSortableTable(table) {
      const tbody = table.tBodies[0];
      const status = document.getElementById("mod-sort-status");
      const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

      function sortBy(button) {
        const th = button.closest("th");
        const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
        th.setAttribute("aria-sort", direction);
        const factor = direction === "ascending" ? 1 : -1;
        const idx = th.cellIndex;
        const type = th.dataset.type || "text";
        const rows = [...tbody.rows];
        const val = (row) => row.cells[idx].dataset.value ?? row.cells[idx].textContent.trim();
        rows.sort((a, b) => factor * (type === "number" ? Number(val(a)) - Number(val(b)) : collator.compare(val(a), val(b))));
        const canMove = "moveBefore" in Element.prototype;
        for (const row of rows) {
          if (canMove) tbody.moveBefore(row, null);
          else tbody.appendChild(row);
        }
        if (status) {
          status.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${rows.length} rows`;
        }
      }

      table.addEventListener("command", (ev) => {
        if (ev.command === "--sort" && ev.source) sortBy(ev.source);
      });
      if (!("commandForElement" in HTMLButtonElement.prototype)) {
        for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
          btn.addEventListener("click", () => sortBy(btn));
        }
      }
    }

    function renderProfileView(data) {
      const root = document.getElementById("detail-root");
      const b = data.bindings || {};
      const stamps = Object.entries(b.module_stamps || {}).map(([k, d]) =>
        `${k}={${Object.entries(d).map(([vk, vc]) => `${vk}×${vc}`).join(", ")}}`
      ).join(" · ");

      const p1Cards = Object.entries(data.pass1 || {}).map(([label, r]) => `
        <div class="card">
          <h3><span>Pass 1 · ${esc(label)}</span><span class="pill">${fmtNum(r.decode_tps, 1)} tok/s</span></h3>
          <div class="mono muted" style="font-size:11.5px;margin-bottom:8px">
            ${esc(Object.entries(r.effective_sampling || {}).map(([k, v]) => `${k}=${v}`).join(", "))}
          </div>
          <div class="kpi-row">
            <div class="kpi"><div class="kpi-label">TTFT</div><div class="kpi-val">${fmtNum(r.ttft_s, 3)}s</div><div class="kpi-sub">prompt ${r.prompt_tokens ?? "-"}</div></div>
            <div class="kpi"><div class="kpi-label">Decode</div><div class="kpi-val">${fmtNum(r.decode_tps, 1)}</div><div class="kpi-sub">${r.gen_tokens ?? "-"} tokens</div></div>
            <div class="kpi"><div class="kpi-label">Accept / Draft</div><div class="kpi-val">${r.spec_draft_accept_rate != null ? fmtNum(r.spec_draft_accept_rate * 100, 1) + "%" : "-"}</div><div class="kpi-sub">${r.spec_accepted ?? "-"}/${r.spec_drafted ?? "-"}</div></div>
            <div class="kpi"><div class="kpi-label">Tok / Round</div><div class="kpi-val">${r.spec_tokens_per_round != null ? fmtNum(r.spec_tokens_per_round, 2) : "-"}</div><div class="kpi-sub">${r.spec_rounds ?? "-"} rounds</div></div>
          </div>
          ${r.spec_accept_hist ? `<div style="margin-top:10px">${renderHistSvg(r.spec_accept_hist, `${label} accept hist`)}</div>` : ""}
        </div>
      `).join("");

      const p2 = data.pass2;
      let p2Html = "";
      if (p2) {
        const sp = p2.spec_phases;
        const spHtml = sp && sp.rounds ? `
          <div style="margin-bottom:14px">
            <div class="mono muted" style="font-size:12px;margin-bottom:6px">
              Speculative Phases · ${sp.rounds} rounds · ${fmtNum(sp.ms_per_round, 2)} ms/round · accept/draft=${sp.draft_accept_rate != null ? fmtNum(sp.draft_accept_rate * 100, 1) + "%" : "-"}
            </div>
            ${renderPhaseStackedBarSvg(sp.phases)}
            <div class="legend" style="margin-top:8px">
              ${Object.entries(sp.phases || {}).map(([k, info]) =>
                `<span class="legend-item"><span class="swatch" style="background:${PHASE_COLORS[k] || "#64748b"}"></span>${esc(k)}: ${fmtNum(info.ms_per_round, 2)}ms (${info.pct}%)</span>`
              ).join("")}
            </div>
          </div>
        ` : "";

        const mods = (p2.modules || []).filter((m) => state.modulePhaseFilter === "all" || m.phase === state.modulePhaseFilter);
        const modRowsHtml = mods.map((m) => `
          <tr>
            <td class="mono">${esc(m.phase)}</td>
            <td class="mono">${esc(m.class_name)}</td>
            <td class="mono muted">${esc(m.pattern)}</td>
            <td class="num" data-value="${m.calls}">${m.calls}</td>
            <td class="num" data-value="${m.self_ms}">${fmtNum(m.self_ms, 2)}</td>
            <td class="num" data-value="${m.self_ms_per_call}">${fmtNum(m.self_ms_per_call, 4)}</td>
            <td class="num" data-value="${m.inclusive_ms}">${fmtNum(m.inclusive_ms, 2)}</td>
          </tr>
        `).join("");

        p2Html = `
          <section class="card">
            <h3>Pass 2 · Synchronized Breakdown (${esc(p2.profile_steps)} steps)</h3>
            ${spHtml}
            ${(p2.modules || []).length ? `
              <div class="tab-row">
                ${["all", "prefill", "decode"].map((ph) =>
                  `<button type="button" class="btn mod-phase-btn${state.modulePhaseFilter === ph ? " active" : ""}" data-phase="${ph}">${ph}</button>`
                ).join("")}
              </div>
              <div id="mod-sort-status" role="status" class="sr-only"></div>
              <div tabindex="0" role="region" aria-labelledby="profile-mod-cap" class="table-wrapper">
                <table id="profile-mod-table">
                  <caption id="profile-mod-cap">Traced submodules (click any column header to sort)</caption>
                  <thead>
                    <tr>
                      <th scope="col" data-type="text"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Phase</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" data-type="text"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Class</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" data-type="text"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Pattern</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" class="num" data-type="number"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Calls</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" class="num" data-type="number" aria-sort="descending"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Self ms</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" class="num" data-type="number"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>ms/call</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                      <th scope="col" class="num" data-type="number"><button type="button" commandfor="profile-mod-table" command="--sort" aria-description="Sortable"><span>Incl ms</span><span class="sort-icon" aria-hidden="true"></span></button></th>
                    </tr>
                  </thead>
                  <tbody>${modRowsHtml}</tbody>
                </table>
              </div>
            ` : '<div class="muted">No submodules traced (pass <code>--trace-modules</code> to mlx_profile.py).</div>'}
          </section>
        `;
      }

      root.innerHTML = `
        <section class="card">
          <h3><span>Pass 0 · Runtime Bindings · ${esc(data.model)}</span><span class="pill">load ${fmtNum(data.load_s, 2)}s</span></h3>
          <div class="kpi-row">
            <div class="kpi"><div class="kpi-label">Model / LM</div><div class="kpi-val" style="font-size:13.5px">${esc(b.model_class || "-")}</div><div class="kpi-sub">${esc(b.lm_class || "-")}</div></div>
            <div class="kpi"><div class="kpi-label">Drafter</div><div class="kpi-val" style="font-size:13.5px">${esc(b.draft_class || "none")}</div><div class="kpi-sub">block_size=${esc(b.draft_block_size ?? "-")} · b1=${b.b1_runner_blocker ? "no" : "yes"}</div></div>
            <div class="kpi"><div class="kpi-label">Patches</div><div class="kpi-val">${(b.patches || []).length}</div><div class="kpi-sub">${esc(stamps || "no module stamps")}</div></div>
          </div>
          ${(b.patches || []).length ? `<div class="mono muted" style="font-size:11.5px;margin-top:8px">${esc(b.patches.join(" · "))}</div>` : ""}
        </section>
        <div class="grid-2">${p1Cards}</div>
        ${p2Html}
      `;

      const tbl = document.getElementById("profile-mod-table");
      if (tbl) wireSortableTable(tbl);
      for (const btn of root.querySelectorAll(".mod-phase-btn")) {
        btn.addEventListener("click", () => {
          state.modulePhaseFilter = btn.dataset.phase;
          renderProfileView(data);
        });
      }
    }

    async function loadSelectedRun() {
      if (!state.selected) return;
      try {
        const resp = await fetch(`/api/run/${encodeURIComponent(state.selected)}`, { cache: "no-store" });
        if (!resp.ok) return;
        const data = await resp.json();
        if (state.selected.startsWith("ab_")) renderABView(data);
        else renderProfileView(data);
      } catch (e) {
        console.error(e);
      }
    }

    async function refreshAll() {
      try {
        const resp = await fetch("/api/runs", { cache: "no-store" });
        if (!resp.ok) return;
        const payload = await resp.json();
        state.runs = payload.runs || [];
        state.live = payload.live || null;
        state.host = payload.host || null;
        renderHostAndLive();

        const follow = document.getElementById("chk-follow").checked;
        if (follow && state.live && state.live.status === "running" && state.live.alive && state.live.record_file) {
          if (state.runs.some((r) => r.filename === state.live.record_file)) {
            state.selected = state.live.record_file;
          }
        } else if (!state.selected && state.runs.length) {
          state.selected = state.runs[0].filename;
        }
        renderRunList();
        await loadSelectedRun();
      } catch (e) {
        console.error(e);
      } finally {
        schedulePoll();
      }
    }

    function schedulePoll() {
      clearTimeout(state.pollTimer);
      if (!document.getElementById("chk-auto").checked) return;
      const isLive = Boolean(state.live && state.live.status === "running" && state.live.alive);
      state.pollTimer = setTimeout(refreshAll, isLive ? 2000 : 5000);
    }

    document.getElementById("btn-refresh").addEventListener("click", refreshAll);
    document.getElementById("chk-auto").addEventListener("change", schedulePoll);
    refreshAll();
  </script>
</body>
</html>
"""


def make_server(
    perf_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    """Create a read-only ``ThreadingHTTPServer`` serving the dashboard over ``perf_dir``."""
    perf_root = Path(perf_dir)
    inproc = _load_sibling("_inproc")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            if verbose:
                super().log_message(fmt, *args)

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            self._send_bytes(
                json.dumps(obj).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
            )

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(
                    DASHBOARD_HTML.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return

            if path == "/api/live":
                self._send_json({
                    "live": inproc.read_live_status(perf_root),
                    "host": host_snapshot(),
                })
                return

            if path == "/api/runs":
                self._send_json({
                    "live": inproc.read_live_status(perf_root),
                    "host": host_snapshot(),
                    "runs": list_runs(perf_root),
                })
                return

            if path.startswith("/api/run/"):
                raw_name = urllib.parse.unquote(path[len("/api/run/"):])
                if (
                    not raw_name
                    or "/" in raw_name
                    or "\\" in raw_name
                    or ".." in raw_name
                    or raw_name.startswith(".")
                    or not raw_name.endswith(".json")
                ):
                    self._send_json({"error": "invalid filename"}, status=HTTPStatus.BAD_REQUEST)
                    return
                resolved = resolve_run_path(perf_root, raw_name)
                if resolved is None:
                    self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                try:
                    data = json.loads(resolved.read_text())
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                if raw_name.startswith("ab_") and isinstance(data, dict):
                    data = {**data, "computed": enrich_ab_record(data)}
                self._send_json(data)
                return

            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Benchmark & Profile Dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--dir", default=str(REPO / "internal" / "claude" / "perf"))
    ap.add_argument("--open", action="store_true", help="Open dashboard URL in the default browser")
    ap.add_argument("--verbose", action="store_true", help="Log HTTP requests")
    args = ap.parse_args()

    perf_dir = Path(args.dir)
    perf_dir.mkdir(parents=True, exist_ok=True)
    server = make_server(perf_dir, host=args.host, port=args.port, verbose=args.verbose)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Perf dashboard listening on {url}  (dir={perf_dir})", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
