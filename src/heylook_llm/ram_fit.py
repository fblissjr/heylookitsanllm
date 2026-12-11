# src/heylook_llm/ram_fit.py
"""Memory ceilings + model sizing + the fit verdict, as a library.

Extracted from ``scripts/ram_report.py`` (which now renders this module's
structured output for the CLI) so the admin fit endpoint and the script can
never disagree -- the design doc's rule is that fit is computed in exactly
one place, server-side, and the UI is a thin renderer.

The engine asymmetry this module exists to report correctly:

- **MLX** treats the Metal ``max_recommended_working_set_size`` as HARD:
  server.py sets ``mx.set_wired_limit`` to exactly the recommendation and
  MLX refuses any larger value outright -> over the line is FAIL.
- **llama.cpp** wires through the same ``MTLResidencySet`` but checks the
  recommendation only as a debug-build warning: past the line the model
  still loads, Metal just stops guaranteeing residency and you degrade
  into paging -> over the line is WARN, and calling it FAIL would be wrong.

``hard_working_set`` carries that distinction; the server derives it from
the entry's provider, the CLI from the config's layout (``is_mlx_config``).

Sizing counts the WHOLE llama.cpp shard set behind a ``model_path`` (the
named shard of ``...-00001-of-00005.gguf`` can be a 5 MB index; the set
behind it ~127 GiB) plus the mmproj/drafter sidecars that load into the
same process. The RAM gate is ``usable_gb()`` -- reclaimable (total minus
anonymous minus wired), NOT free+inactive, because both engines mmap their
weights and macOS will evict any clean file page on demand; the
conservative figure refuses loads that then run with zero swap traffic.
"""

from __future__ import annotations

import glob as _glob
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

GB = 1024 ** 3

# llama.cpp shard naming: `<prefix>-00001-of-00005.gguf`. Mirrors
# model_importer._SHARD_RE (string-level duplicate kept tiny on purpose --
# importing model_importer here would drag its scan machinery into every
# fit call).
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Ceilings
# ---------------------------------------------------------------------------

def available_gb() -> float:
    """RAM the OS can hand out WITHOUT reclaiming anything: free + inactive.

    The conservative figure. Reported for context, but the wrong number to
    gate a model load on -- see :func:`reclaimable_gb`.
    """
    import psutil

    return psutil.virtual_memory().available / GB


def _vm_stat_pages() -> dict[str, int]:
    """`vm_stat` counters in BYTES. Empty dict off macOS or if unreadable."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return {}
    if out.returncode != 0:
        return {}
    page = 4096
    m = re.search(r"page size of (\d+) bytes", out.stdout)
    if m:
        page = int(m.group(1))
    stats: dict[str, int] = {}
    for line in out.stdout.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        digits = value.strip().rstrip(".").replace(",", "")
        if digits.isdigit():
            stats[key.strip().lower()] = int(digits) * page
    return stats


def reclaimable_gb() -> Optional[float]:
    """RAM a model load can actually reach: total - anonymous - wired.

    Anonymous pages are the genuinely unavailable ones (no backing file --
    only compressible or swappable, never droppable); wired cannot even be
    that. Everything else is negotiable: mmap-backed weights are clean
    file pages and macOS evicts other clean file pages on demand, including
    the recently-touched ones parked in the ACTIVE queue where
    ``free + inactive`` cannot see them. Returns None off macOS.
    """
    stats = _vm_stat_pages()
    anonymous = stats.get("anonymous pages")
    wired = stats.get("pages wired down")
    if anonymous is None or wired is None:
        return None
    import psutil

    return (psutil.virtual_memory().total - anonymous - wired) / GB


# Working-set headroom (Metal working set minus sized weights + sidecars)
# below which a gguf spawn is "at the ceiling". Calibrated on DeepSeek V4
# Flash at its 1M-token slot, 2026-09-07: the f16 MLA KV took ~7 GiB, the
# compute buffer at n_ubatch 2048 ~9.5 GiB, llama's --fit margin 1-2 GiB.
# The 0731 text model (23.5 GiB headroom) ran at 2048 with ~5 GiB to spare;
# the Vision Q4 (16.0 GiB) loaded, then died in the first decode with a Metal
# kIOGPUCommandBufferCallbackErrorOutOfMemory -- llama's own pre-flight had
# passed it. So 24: above it the larger micro-batch is safe on the biggest
# thing served here; below it heylook inherits llama-server's 512 and the
# fit panel suggests the sysctl that would lift the ceiling.
THIN_HEADROOM_GB = 24.0

# What a suggested wired limit must leave for the OS and everything that is
# not the model. Total RAM minus this is the most the suggestion will ask for.
OS_RESERVE_GB = 12.0


def total_ram_gb() -> Optional[float]:
    """`hw.memsize`, or None if unreadable."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                             capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) / GB if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def suggest_wired_limit_mb(size_gb: float, need_gb: float) -> int:
    """The `iogpu.wired_limit_mb` value that would give this model a
    comfortable working set: enough for weights + THIN_HEADROOM_GB (KV,
    compute buffer, fit margin) plus 8 GiB, never closer than OS_RESERVE_GB
    to total RAM. Only ever suggested while the sysctl is at its OS default."""
    target = max(need_gb, size_gb + THIN_HEADROOM_GB) + 8.0
    total = total_ram_gb()
    if total:
        target = min(target, total - OS_RESERVE_GB)
    return int(target * 1024)


def usable_gb() -> float:
    """The figure to gate on: reclaimable where measurable, else conservative."""
    reclaimable = reclaimable_gb()
    return reclaimable if reclaimable is not None else available_gb()


def sysctl_wired_limit_mb() -> Optional[int]:
    """`iogpu.wired_limit_mb`, the SYSTEM-wide GPU wired ceiling.

    0 means "OS default" (~84% of total on a 192 GiB machine). The only
    lever that RAISES the Metal working set; heylook's own
    ``mx.set_wired_limit`` consumes that budget, it does not enlarge it,
    and it has no effect on a llama-server subprocess. None if unreadable.
    """
    try:
        out = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return int(out.stdout.strip())
    except ValueError:
        return None


# The device's working-set/buffer caps are static per boot; the sysctl is
# not (a `sudo sysctl` changes it live), so only the mx.device_info() half
# is cached. The cache also keeps repeated fit calls (the UI debounces one
# per field edit) from re-entering MLX at all.
_device_info_cache: Optional[dict] = None


def metal_ceilings() -> Optional[dict]:
    """GPU working-set limits in GiB, or None off Metal / without MLX."""
    global _device_info_cache
    if _device_info_cache is None:
        try:
            import mlx.core as mx

            info = mx.device_info()
        except Exception:
            return None
        working_set = info.get("max_recommended_working_set_size")
        # The isinstance guard doubles as mock-safety: under a mocked MLX
        # (contract tests) device_info() yields MagicMocks, which are truthy
        # -- caching one would poison every later fit call in the process.
        if not isinstance(working_set, (int, float)) or not working_set:
            return None
        _device_info_cache = {
            "device": info.get("device_name", "?"),
            "working_set_gb": working_set / GB,
            "max_buffer_gb": (info.get("max_buffer_length") or 0) / GB,
        }
    return {**_device_info_cache, "sysctl_wired_mb": sysctl_wired_limit_mb()}


# ---------------------------------------------------------------------------
# Model sizing
# ---------------------------------------------------------------------------

def _shard_set_members(f: Path) -> list[Path]:
    """Every file in the split set ``f`` belongs to, else ``f`` alone."""
    m = _SHARD_RE.search(f.name)
    if m is None:
        return [f]
    prefix = f.name[: m.start()]
    return sorted(f.parent.glob(f"{_glob.escape(prefix)}-*-of-*.gguf"))


def _shard_set_bytes(f: Path) -> int:
    """Bytes of the whole split set ``f`` belongs to, else ``f``'s own size."""
    return sum(s.stat().st_size for s in _shard_set_members(f))


def is_mlx_config(config: dict) -> bool:
    """True when this entry loads in-process through MLX.

    Layout-based on purpose (a `.gguf` model_path means a llama-server
    subprocess, anything else means MLX) so the CLI's ``--path`` works on
    un-imported directories. The server derives the flag from the entry's
    ``provider`` instead and passes it explicitly.
    """
    return not str(config.get("model_path") or "").lower().endswith(".gguf")


def _coreml_weight_files(root: Path) -> list[Path]:
    """Weight files inside standalone CoreML / CoreAI bundles (no safetensors/gguf).

    Walks with ``followlinks=True`` (cycle-guarded by device/inode) so
    zero-duplication symlinked ANE bundles size truthfully.
    """
    files: list[Path] = []
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        try:
            st = cur.stat()
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)
        except OSError:
            dirnames[:] = []
            continue
        in_compiled = any(
            part.endswith((".mlmodelc", ".aimodel")) for part in cur.parts
        )
        for fname in filenames:
            if in_compiled or fname == "embed_tokens_fp16.bin":
                files.append(cur / fname)
        # Skip raw .mlpackage duplicates when sizing compiled ANE bundles.
        dirnames[:] = [d for d in dirnames if not d.endswith(".mlpackage")]
    return files


def largest_alloc_gb(config: dict) -> float:
    """Upper bound on the LARGEST SINGLE allocation this model needs, in GiB.

    The Metal per-allocation cap is a limit on ONE buffer, so the summed weight
    of a model is the wrong thing to compare against it: a sharded set never
    becomes one allocation, which is why the old comparison warned that a model
    "needs a sharded/split layout" while reading a model that already had one.

    The largest single FILE is the honest upper bound. llama.cpp maps roughly a
    buffer per shard, so for gguf this is close to exact; MLX allocates
    per-tensor, well below its file, so for MLX it is conservative -- it can
    still warn early, never late. 0.0 when nothing is readable, which callers
    treat as "cannot answer" rather than as "fits".
    """
    biggest = 0
    seen: set[Path] = set()
    primary = Path(config.get("model_path") or "")
    candidates: list[Path] = []
    if primary.is_dir():
        candidates += [f for pattern in ("*.safetensors", "*.gguf")
                       for f in primary.rglob(pattern)]
        if not candidates:
            candidates += _coreml_weight_files(primary)
    elif primary.is_file():
        candidates += _shard_set_members(primary)
    for key in ("mmproj_path", "draft_model_path"):
        sidecar = Path(config.get(key) or "")
        if sidecar.is_file():
            candidates += _shard_set_members(sidecar)
        elif config.get(key) and sidecar.is_dir():  # an MLX drafter folder
            candidates += list(sidecar.rglob("*.safetensors"))
    for f in candidates:
        if f in seen:
            continue
        seen.add(f)
        try:
            biggest = max(biggest, f.stat().st_size)
        except OSError:
            continue
    return biggest / GB


def local_weight_fraction(config: dict) -> tuple[float, Optional[str]]:
    """Return ``(fraction, note)`` of primary weights resident on the local
    Metal device when distributed offload is configured.

    - GGUF (``rpc`` + ``tensor_split``): in llama.cpp (``src/llama.cpp``),
      ``rpc_servers`` are inserted at the front of ``model->devices`` (indices
      ``0 .. R-1``) and the local Metal GPU is appended last (index ``R``).
      So with ``R`` RPC endpoints and ``R + 1`` comma-separated ``tensor_split``
      weights, the local Metal device holds ``weights[-1] / sum(weights)``.
    - MLX (``pipeline_ratios``): Rank 0 (the HTTP server) holds
      ``ratios[0] / sum(ratios)`` of the decoder layers via selective
      safetensors loading (``mlx_pipeline.selective_pipeline_load``).
    """
    if is_mlx_config(config):
        ratios = config.get("pipeline_ratios")
        if isinstance(ratios, (list, tuple)) and len(ratios) >= 2:
            try:
                vals = [float(r) for r in ratios]
            except (TypeError, ValueError):
                return 1.0, None
            total_r = sum(vals)
            if total_r > 0 and all(v > 0 for v in vals):
                frac = vals[0] / total_r
                return frac, f"pipeline_ratios={list(vals)} -> {frac * 100:.0f}% rank-0 local"
        return 1.0, None
    raw_rpc = config.get("rpc")
    raw_split = config.get("tensor_split")
    if not raw_rpc or not raw_split:
        return 1.0, None
    endpoints = [ep.strip() for ep in str(raw_rpc).split(",") if ep.strip()]
    if not endpoints:
        return 1.0, None
    try:
        weights = [float(x.strip()) for x in str(raw_split).split(",") if x.strip()]
    except ValueError:
        return 1.0, None
    if len(weights) != len(endpoints) + 1 or any(w < 0 for w in weights):
        return 1.0, None
    total_w = sum(weights)
    if total_w <= 0:
        return 1.0, None
    frac = weights[-1] / total_w
    return frac, f"rpc tensor_split={raw_split} -> {frac * 100:.0f}% local"


def size_config_gb(config: dict) -> tuple[float, list[str]]:
    """Resident weight GiB for a heylook.toml ``config`` block, plus notes.

    Counts the primary (whole shard set, not the named shard, scaled by
    ``local_weight_fraction`` when ``rpc`` + ``tensor_split`` offload part of
    the target model to a remote ``rpc-server``) and every sidecar that loads
    into the same process.
    """
    notes: list[str] = []
    total = 0
    primary = Path(config.get("model_path") or "")
    if primary.is_dir():
        primary_bytes = sum(
            f.stat().st_size
            for pattern in ("*.safetensors", "*.gguf")
            for f in primary.rglob(pattern)
        )
        if primary_bytes == 0:
            for f in _coreml_weight_files(primary):
                try:
                    primary_bytes += f.stat().st_size
                except OSError:
                    continue
    elif primary.is_file():
        primary_bytes = _shard_set_bytes(primary)
        if _SHARD_RE.search(primary.name):
            n = len(list(primary.parent.glob("*-of-*.gguf")))
            notes.append(
                f"primary is a {n}-shard set ({primary_bytes / GB:.1f} GiB), not the named shard"
            )
    else:
        return 0.0, ["model_path does not exist"]

    frac, rpc_note = local_weight_fraction(config)
    if rpc_note is not None:
        local_primary = int(primary_bytes * frac)
        worker_primary = max(0, primary_bytes - local_primary)
        notes.append(
            f"{rpc_note} ({local_primary / GB:.1f} GiB local, "
            f"{worker_primary / GB:.1f} GiB worker of {primary_bytes / GB:.1f} GiB)"
        )
        total += local_primary
    else:
        total += primary_bytes

    for key, label in (("mmproj_path", "mmproj"), ("draft_model_path", "drafter")):
        sidecar = Path(config.get(key) or "")
        if sidecar.is_file():
            size = _shard_set_bytes(sidecar)
        elif config.get(key) and sidecar.is_dir():  # an MLX drafter folder; Path("") is "."
            size = sum(f.stat().st_size for f in sidecar.rglob("*.safetensors"))
        else:
            continue
        total += size
        notes.append(f"+{label} {sidecar.name} ({size / GB:.1f} GiB)")
    return total / GB, notes


def worker_weight_gb(config: dict) -> float:
    """Return the worker Mac's resident weight GiB when distributed offload is active, else 0.0."""
    frac, note = local_weight_fraction(config)
    if note is None or frac >= 1.0:
        return 0.0
    primary = Path(config.get("model_path") or "")
    if primary.is_dir():
        primary_bytes = sum(
            f.stat().st_size
            for pattern in ("*.safetensors", "*.gguf")
            for f in primary.rglob(pattern)
        )
        if primary_bytes == 0:
            for f in _coreml_weight_files(primary):
                try:
                    primary_bytes += f.stat().st_size
                except OSError:
                    continue
    elif primary.is_file():
        primary_bytes = _shard_set_bytes(primary)
    else:
        return 0.0
    local_primary = int(primary_bytes * frac)
    return max(0, primary_bytes - local_primary) / GB



# ---------------------------------------------------------------------------
# The fit verdict, structured
# ---------------------------------------------------------------------------

@dataclass
class FitLine:
    """One ceiling's row of the fit table."""
    ceiling: str          # "reclaimable_ram" | "metal_working_set" | "metal_max_buffer"
    verdict: str          # "pass" | "warn" | "fail"
    need_gb: float
    have_gb: float
    note: str = ""


@dataclass
class FitReport:
    weights_gb: float
    headroom_gb: float
    reclaimable_gb: float
    working_set_gb: Optional[float]      # None off Metal
    max_buffer_gb: Optional[float]
    sysctl_wired_mb: Optional[int]
    # The sysctl line worth suggesting, or None. Set ONLY while the sysctl is
    # at its OS default (0): once someone has raised it, the ceiling is a
    # deliberate choice and the hint would be noise (ram_report's rule).
    sysctl_suggest_mb: Optional[int]
    kv_headroom_gb: Optional[float]      # working set minus weights (the §5 readout line)
    hard_working_set: bool
    verdict: str                         # worst of lines: "pass" | "warn" | "fail"
    lines: list[FitLine] = field(default_factory=list)
    sizing_notes: list[str] = field(default_factory=list)
    # kv_headroom_gb < THIN_HEADROOM_GB: the gguf provider will inherit
    # llama-server's micro-batch instead of the larger auto default, and a
    # decode-time Metal OOM is a real possibility at full context.
    headroom_thin: bool = False

    @property
    def fits(self) -> bool:
        return self.verdict != "fail"


def unsizeable_reason(report: FitReport) -> Optional[str]:
    """Why this report is a non-answer rather than a verdict, or None.

    A model that sizes to zero was not measured -- a dead path, an unmounted
    volume, a shard set that no longer reads, a directory holding no weight
    files at all. Zero GiB clears every ceiling, so without this check the
    gate that exists to refuse a load waves the unreadable case through as OK
    (verified: a `[[models]]` entry pointing at a nonexistent .gguf printed
    "RAM pre-flight OK ~0 GiB" and exited 0).
    Fail closed: unsizeable is a bad model, never a pass.

    LIVES HERE, NOT AT A CALLER (v1.79.56). It was defined in
    ``scripts/ram_report.py``, so the CLI asked the general question --
    "did this size to zero, whatever the notes say" -- while
    ``/v1/admin/{id}/fit`` hand-wrote a narrower one: ``weights_gb == 0.0``
    AND the exact string ``"model_path does not exist"`` in the notes.
    ``size_config_gb`` only emits that note when the path is missing
    ENTIRELY, so a directory that exists and holds no ``*.safetensors`` /
    ``*.gguf`` -- an interrupted download, a path one level too high, a
    checkpoint in another format -- returned ``(0.0, [])``, the route's guard
    did not fire, and the endpoint answered ``verdict: "pass"`` for a model it
    could not size. Measured against a temp dir containing only config.json.

    The narrower copy was also coupled to WORDING in another module: rewording
    that note would have silently disarmed the route, with nothing going red.
    Both callers ask this now, so there is one answer to "is this a verdict".
    """
    if report.weights_gb > 0:
        return None
    return "; ".join(report.sizing_notes) or "no weight files found"


def evaluate_fit(size_gb: float, headroom_gb: float, hard_working_set: bool,
                 sizing_notes: Optional[list[str]] = None,
                 largest_alloc_gb: Optional[float] = None) -> FitReport:
    """Check ``size_gb`` + ``headroom_gb`` against every ceiling that can
    refuse (or degrade) a load. Pure of I/O except the ceiling reads."""
    need = size_gb + headroom_gb
    avail = usable_gb()
    lines: list[FitLine] = []

    lines.append(FitLine(
        ceiling="reclaimable_ram",
        verdict="pass" if need <= avail else "fail",
        need_gb=need, have_gb=avail,
        note="total - anonymous - wired; what an mmap-backed load can reach",
    ))

    metal = metal_ceilings()
    working_set_gb = max_buffer_gb = None
    sysctl_wired_mb = sysctl_suggest_mb = None
    kv_headroom_gb = None
    headroom_thin = False
    if metal:
        working_set_gb = metal["working_set_gb"]
        max_buffer_gb = metal["max_buffer_gb"]
        sysctl_wired_mb = metal["sysctl_wired_mb"]
        kv_headroom_gb = working_set_gb - size_gb
        ws_ok = need <= working_set_gb
        lines.append(FitLine(
            ceiling="metal_working_set",
            verdict="pass" if ws_ok else ("fail" if hard_working_set else "warn"),
            need_gb=need, have_gb=working_set_gb,
            note="hard limit, MLX refuses above it" if hard_working_set
            else "advisory for llama.cpp -- it loads past it and degrades into paging",
        ))
        headroom_thin = kv_headroom_gb < THIN_HEADROOM_GB
        # Thin headroom is a reason to suggest the sysctl too, not just an
        # outright overflow: a model can pass this table and still OOM in
        # its first decode (DeepSeek V4 Flash Vision, 2026-09-07).
        if sysctl_wired_mb == 0 and (not ws_ok or headroom_thin):
            sysctl_suggest_mb = suggest_wired_limit_mb(size_gb, need)
        # ONE allocation against a ONE-allocation cap. Comparing the summed
        # weight here warned that a sharded model "needs a sharded layout" --
        # advice it had already taken. None = the caller could not size a
        # single file, and no verdict is better than a wrong one.
        if largest_alloc_gb is not None and largest_alloc_gb > max_buffer_gb:
            lines.append(FitLine(
                ceiling="metal_max_buffer",
                verdict="warn",
                need_gb=largest_alloc_gb, have_gb=max_buffer_gb,
                note="per-allocation cap -- the largest single file exceeds it; "
                     "needs a more finely split layout, not more RAM",
            ))

    verdict = "pass"
    if any(l.verdict == "warn" for l in lines):
        verdict = "warn"
    if any(l.verdict == "fail" for l in lines):
        verdict = "fail"

    return FitReport(
        weights_gb=size_gb,
        headroom_gb=headroom_gb,
        reclaimable_gb=avail,
        working_set_gb=working_set_gb,
        max_buffer_gb=max_buffer_gb,
        sysctl_wired_mb=sysctl_wired_mb,
        sysctl_suggest_mb=sysctl_suggest_mb,
        kv_headroom_gb=kv_headroom_gb,
        hard_working_set=hard_working_set,
        verdict=verdict,
        lines=lines,
        sizing_notes=list(sizing_notes or []),
        headroom_thin=headroom_thin,
    )


def fit_for_config(config: dict, headroom_gb: float = 8.0,
                   hard_working_set: Optional[bool] = None) -> FitReport:
    """Size a heylook.toml ``config`` block and evaluate it.

    ``hard_working_set``: pass the provider-derived truth when you have it
    (the server does); None falls back to the layout heuristic for the
    CLI's un-imported ``--path`` case.
    """
    if hard_working_set is None:
        hard_working_set = is_mlx_config(config)
    size_gb, notes = size_config_gb(config)
    largest = largest_alloc_gb(config) or None
    report = evaluate_fit(size_gb, headroom_gb, hard_working_set, sizing_notes=notes,
                          largest_alloc_gb=largest)
    if config.get("pipeline_ratios") and config.get("pipeline_peers"):
        w_gb = worker_weight_gb(config)
        if w_gb > 0:
            try:
                from heylook_llm.providers.common.mlx_pipeline import probe_worker_ceilings

                worker_ceilings = probe_worker_ceilings(config["pipeline_peers"])
            except Exception:
                worker_ceilings = None
            worker_ws = (
                float(worker_ceilings["working_set_gb"])
                if isinstance(worker_ceilings, dict)
                and isinstance(worker_ceilings.get("working_set_gb"), (int, float))
                and float(worker_ceilings["working_set_gb"]) > 0
                else None
            )
            if worker_ws is not None:
                worker_dev = (
                    str(worker_ceilings.get("device") or "worker")
                    if isinstance(worker_ceilings, dict)
                    else "worker"
                )
                worker_reclaim = (
                    float(worker_ceilings["reclaimable_gb"])
                    if isinstance(worker_ceilings, dict)
                    and isinstance(worker_ceilings.get("reclaimable_gb"), (int, float))
                    else None
                )
                worker_need = w_gb + headroom_gb * 0.5
                worker_ok = worker_need <= worker_ws
                report.lines.append(
                    FitLine(
                        ceiling="worker_metal_working_set",
                        verdict="pass" if worker_ok else "fail",
                        need_gb=worker_need,
                        have_gb=worker_ws,
                        note=f"worker ({worker_dev}) Metal working set",
                    )
                )
                reclaim_str = (
                    f", {worker_reclaim:.1f} GiB reclaimable"
                    if worker_reclaim is not None
                    else ""
                )
                report.sizing_notes.append(
                    f"worker {worker_dev}: {worker_ws:.1f} GiB working set{reclaim_str}"
                )
                if any(l.verdict == "fail" for l in report.lines):
                    report.verdict = "fail"
                elif any(l.verdict == "warn" for l in report.lines):
                    report.verdict = "warn"
    return report


_DISTRIBUTED_CONFIG_KEYS = frozenset({
    "pipeline_ratios",
    "pipeline_peers",
    "rpc",
    "tensor_split",
})


def can_fallback_to_single_node(
    config: dict,
    *,
    headroom_gb: float = 8.0,
    hard_working_set: Optional[bool] = None,
) -> tuple[bool, FitReport]:
    """Return ``(fits_solo, solo_report)`` for ``config`` on the current host
    with all distributed offload keys stripped.

    Evaluates against the running process's own Metal working set and
    reclaimable RAM ("whatever process starts the server is the default host"),
    so a model that fits solo on the current host can fall back to single-node
    when its peer Mac is unplugged, whereas a model that exceeds the current
    host's solo budget fails fast with a clear diagnostic.
    """
    solo_cfg = {
        k: v for k, v in config.items() if k not in _DISTRIBUTED_CONFIG_KEYS
    }
    report = fit_for_config(
        solo_cfg, headroom_gb=headroom_gb, hard_working_set=hard_working_set
    )
    if unsizeable_reason(report) is not None:
        return False, report
    if hard_working_set is False and report.working_set_gb is not None:
        # For GGUF, evaluate_fit marks metal_working_set as "warn" rather than
        # "fail", but falling back solo when solo weights + headroom exceed the
        # Metal working set would page heavily; require clearing working_set_gb.
        need = report.weights_gb + report.headroom_gb
        if need > report.working_set_gb:
            return False, report
    return report.fits, report


def recommend_split_ratios(
    total_weight_gb: float,
    local_working_set_gb: float,
    worker_working_set_gb: float,
    headroom_gb: float = 8.0,
) -> tuple[float, float]:
    """Recommend ``(local_ratio, worker_ratio)`` proportional to each node's
    usable Metal budget after headroom."""
    local_usable = max(1.0, float(local_working_set_gb) - float(headroom_gb))
    worker_usable = max(1.0, float(worker_working_set_gb) - float(headroom_gb) * 0.5)
    total_usable = local_usable + worker_usable
    # Keep as much weight on the primary host as its usable ceiling allows
    # when total_weight_gb > 0, else split proportional to usable capacity.
    if total_weight_gb > 0 and total_weight_gb <= total_usable:
        local_target = min(local_usable, max(total_weight_gb - worker_usable, total_weight_gb * (local_usable / total_usable)))
        local_r = round(min(0.95, max(0.05, local_target / total_weight_gb)), 2)
    else:
        local_r = round(min(0.95, max(0.05, local_usable / total_usable)), 2)
    worker_r = round(1.0 - local_r, 2)
    return local_r, worker_r

