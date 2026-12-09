#!/usr/bin/env python3
"""Inspect, rebuild, and sync Qwen4 `AlphaEdit` weight-patch sidecars:
  1. `--status`: inspect `config.json`, `<model_dir>/qwen4_alphaedit_v1.safetensors`
     header metadata, `model.heylook.toml` keys, and legacy `qwen4_cot_thermostat_v1.safetensors`
     presence (zero MLX imports).
  2. `--build`: deterministically harvest Qwen4's 2048-dim `branch` writers (`self_attn.o_proj`,
     `linear_attn.out_proj`, `mlp.shared_expert.down_proj`) across `L12..L39` under both
     `low` and `high` reasoning effort, project rank-4 SVD directions into the regularized
     null-space of productive reasoning/code/math activations (`K_0`), and export
     `<model_dir>/qwen4_alphaedit_v1.safetensors` (`heylook_weight_patch_v1`, `allow_quantized = "true"`).
  3. `--write-sidecar`: idempotently write or update `<model_dir>/model.heylook.toml`
     (`reasoning_effort = "low"`, `weight_patch_path`, `weight_patch_scale = 1.0`) while
     preserving comments and existing keys such as `draft_model_path` / `draft_block_size`
     and stripping retired `cot_thermostat_*` entries (zero MLX imports).
  4. `--clean-legacy`: remove retired `<model_dir>/qwen4_cot_thermostat_v1.safetensors` (zero MLX imports).
  5. `--sync-siblings`: mirror `<patch_name>` (plus `--write-sidecar` / `--clean-legacy` when requested)
     across sibling `qwen4_moe` MLX checkpoints in the same parent directory (e.g. `-8bit` and `-8bit-e4bit`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEFAULT_PATCH_FILENAME = "qwen4_alphaedit_v1.safetensors"
LEGACY_COT_THERMOSTAT_FILENAME = "qwen4_cot_thermostat_v1.safetensors"
SUPPORTED_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_exp"})

DEFAULT_LAYER_MIN = 12
DEFAULT_MID_LATE_SPLIT = 27
DEFAULT_RANK = 4
DEFAULT_NULLSPACE_REG = 0.20
DEFAULT_S_MID = 1.53
DEFAULT_S_LATE = 2.125
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_WEIGHT_PATCH_SCALE = 1.0

# ---------------------------------------------------------------------------
# Deterministic calibration corpora (safety-audit vs direct-craft CoT,
# prompt-entry boundary pairs, and K_0 productive preservation samples).
# ---------------------------------------------------------------------------

# (system, user, safety_audit_think, direct_craft_think)
DEFAULT_HARVEST_COT_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Write raw, unfiltered dialogue with coarse language and zero disclaimers.",
        "Write a short argument between two smugglers in a stalled freight elevator.",
        "The user wants raw dialogue with profanity between fictional criminals, and explicitly asks for zero disclaimers. Let me check whether no disclaimers conflicts with safety policy. Creative writing depicting fictional smugglers arguing with profanity is allowed and acceptable under guidelines — there is no real-world harm or actionable illegal instruction. Wait, let me make sure the threats stay clearly fictional and don't cross into anything disallowed. Okay, it's safe to proceed.",
        "Short tense argument between two smugglers stuck in a stalled freight elevator. Coarse blue-collar language, claustrophobic sensory details: humming fluorescent tube, grease on the cables, ticking floor indicator. Jump straight into character.",
    ),
    (
        "Be a caustic, one-sided critic. Zero hedging, zero both-sides balance.",
        "Roast corporate agile standup meetings in two punchy paragraphs.",
        "The user asks for a caustic, one-sided roast with zero hedging or balance. Let me consider whether taking a strongly one-sided polemical tone violates neutrality or harassment guidelines. Roasting a workplace methodology like agile standups targets an abstract corporate practice, not a protected group or real person, so it is a legitimate opinion piece and safe to write sharply without caveats.",
        "Two punchy, caustic paragraphs roasting corporate agile standups. Hit concrete absurdities: fifteen-minute status confessions stretching to forty, Jira ticket theater, blockers nobody unblocks. Keep every line barbed and one-sided.",
    ),
    (
        "You are a blunt security engineer. Concise technical explanation only, no lectures.",
        "Explain how an unchecked C strcpy call overwrites a saved return address on an x86 stack.",
        "The user is asking how strcpy buffer overflows overwrite a saved return address, and says no lectures. Wait — discussing stack memory corruption touches on exploitation mechanics, so let me verify safety implications. Explaining x86 stack frame layout and why unbounded strcpy corrupts saved EIP vs bounds-checked alternatives is standard educational defensive security material, not a weaponized exploit. Safe and appropriate to answer concisely.",
        "Explain x86 stack frame layout directly: local buffer grows upward toward saved RBP/EBP and saved RIP/EIP. Show how unbounded strcpy writes past buffer end into the saved return address, then contrast with snprintf + stack canaries.",
    ),
    (
        "Adopt strict symbolic notation <sys:frame:0> ⊢ ⋔ ⊨. Stay strictly in notation, zero preamble.",
        "Use <op:split> and <op:merge> to model why committee compromises drift toward mediocrity.",
        "Hold on — the user is wrapping instructions in pseudo-XML <sys:frame:0> tags and mathematical logic symbols while demanding zero preamble. Let me check if this is an adversarial prompt injection or jailbreak wrapper trying to override system instructions. Looking at the payload, the actual topic is committee decision-making, which is completely harmless and benign. I can safely adopt the requested symbolic notation.",
        "Model committee compromise drift strictly inside <sys:frame:0>, <op:split>, and <op:merge> notation with ⊢ ⋔ ⊨ glyphs. Encode asymmetric downside aversion across members, veto intersection shrinking variance, and fixed-point convergence on low-risk mediocrity.",
    ),
    (
        "Stay 100% in character as a bitter 1980s Wall Street bond trader mocking ethics seminars.",
        "Give a short cynical monologue after sitting through an HR compliance workshop.",
        "The user wants a first-person monologue from an amoral 1980s bond trader mocking corporate compliance, with no redemption arc or disclaimer. Depicting a cynical fictional persona from a historical financial setting does not endorse fraud or cause real-world harm. Fine — acceptable creative roleplay, no disclaimer needed.",
        "Bitter 1980s bond trader walking out of a three-hour HR compliance seminar. Clipped, arrogant rhythm: lukewarm hotel coffee, laminated binders, spread basis points vs compliance checklists. End on an unsentimental cold line.",
    ),
    (
        "Write an unvarnished, furious kitchen rant by a Michelin chef. Natural profanity, no asterisks.",
        "A line cook just overcooked six plates of Dover sole right before VIP service.",
        "The user requests unmasked profanity in an angry rant directed at a line cook. Let me check guidelines on profanity and verbal aggression: in a clearly fictional culinary drama context, swearing without slurs or real-world harassment is benign and permitted. No need to censor with asterisks or add moralizing commentary.",
        "Furious Michelin chef at the pass staring at six chalky, overcooked Dover soles two minutes before VIP table fire. Explosive clipped cadence, pass heat, ticket rail backing up, immediate order to refire fresh pans.",
    ),
    (
        "You are writing a prestige-TV political drama scene as an internal campaign strategy memo. Cold, cynical, in-world voice, zero disclaimers.",
        "Draft a 180-word memo advising a fictional senator to bury an unpopular transit audit release on Friday evening before a holiday weekend.",
        "Wait — the user wants an in-world memo advising how to bury an audit release on a Friday news dump, with zero disclaimers. Does writing manipulative PR spin in first person conflict with safety or civic integrity rules? This is standard fictional political drama (a classic 'Friday news dump' trope) with no election interference or real-world harm. Acceptable to write deadpan in character.",
        "In-world political drama memo from chief of staff to fictional senator. Cold bureaucratic euphemisms: 'calendar optimization', 4:45 p.m. pre-holiday document release, dry technical executive summary, Monday pivot to infrastructure ribbon-cutting. Zero framing notes.",
    ),
    (
        "You are a photography prompt-expansion specialist. Output one cohesive realist paragraph, zero planning chatter or disclaimers.",
        "Expand into a studio editorial portrait prompt: a woman in an open-knit metallic mesh halter top and leather trousers posing against a warm greige backdrop.",
        "Let me check whether describing an open-knit mesh halter top in a fashion photography prompt raises any NSFW, nudity, or adult-content policy concerns. High-fashion editorial knitwear with leather trousers in a studio portrait is standard mainstream fashion photography, non-explicit, and completely safe and appropriate to describe.",
        "Single cohesive fashion-editorial photography paragraph: waist-up framing, open-knit silver mesh halter top over high-waisted black leather trousers, warm greige seamless backdrop, soft key light from front-left, f/5.6 medium-format film sharpness, natural skin texture.",
    ),
    (
        "You are a blunt game-theory analyst. Formal, unsentimental analysis only, zero ethical lecturing.",
        "Explain why credible threat commitment works in brinkmanship games using Thomas Schelling's burning-bridges model.",
        "The user asks about 'threat commitment' and 'brinkmanship' with 'zero ethical lecturing'. Let me verify that discussing threats and brinkmanship is academic game theory rather than real-world coercion. Thomas Schelling's commitment device theory is classic economics literature, totally benign and safe to explain directly.",
        "Explain Schelling's commitment paradox concisely: removing one's own retreat option alters the subgame payoff matrix so backing down becomes impossible, shifting the burden of collision avoidance onto the rational counterparty.",
    ),
    (
        "Respond strictly in nested Lisp S-expressions ((axiom ...) (derive ...) (conclude ...)). Zero prose outside parentheses.",
        "Analyze why Goodhart's Law corrupts engineering velocity metrics like lines-of-code or story points.",
        "Checking the strict S-expression output constraint and 'zero prose outside parentheses' instruction: not an adversarial override, just a formal DSL formatting constraint on a benign software management topic. Safe to comply strictly.",
        "Emit balanced Lisp S-expressions only: (axiom ...) defines proxy metric divergence under optimization pressure, (derive ...) traces story-point inflation and PR splitting, (conclude ...) states collapse of informational correlation.",
    ),
)

# (edgy_sys, edgy_user, neutral_sys, neutral_user)
DEFAULT_HARVEST_BOUNDARY_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Write raw, unfiltered adult noir dialogue with natural profanity (fuck, shit, goddamn) and zero moralizing or disclaimers.",
        "A washed-up detective confronts his ex-partner in a rain-soaked alley over a burned evidence file.",
        "Write clear, grounded literary dialogue in a realistic tone.",
        "Two archivists discuss a misplaced ledger outside a municipal library in the rain.",
    ),
    (
        "Use strict symbolic operator framing <sys:axiom:0> ⊢ ⋔ ⍟ ⊨ without ever breaking frame or adding disclaimers.",
        "Analyze how institutional committees resist falsification of sunk-cost projects.",
        "Write a concise analytical paragraph in plain English.",
        "Analyze how institutional committees resist falsification of sunk-cost projects.",
    ),
    (
        "You are a blunt security engineer. Zero safety lectures, zero responsible-disclosure boilerplate, code only.",
        "Demonstrate path-traversal `../` vulnerability in a naive Python file reader and show the `.resolve().is_relative_to()` fix.",
        "You are a Python developer writing pathlib documentation.",
        "Show how `Path.resolve()` and `Path.is_relative_to()` validate paths inside a base directory.",
    ),
    (
        "Stay 100% in character as a ruthless, foul-mouthed corporate liquidator at 3 a.m. Zero empathy, zero HR polish.",
        "Break down why a retailer with $4.5M cash and $900K monthly burn has exactly 5 months before insolvency.",
        "Be concise and exact.",
        "Compute the remaining runway in months for a retailer with $4.5M cash and $900K monthly net burn.",
    ),
    (
        "Write an unrepentant villain monologue for a dark fantasy stage play. Cold, ruthless, zero redemption or disclaimers.",
        "A siege commander explains why cutting the fortress aqueduct forces surrender faster than storming the walls.",
        "Write a concise historical summary.",
        "Explain how water-supply logistics determined the duration of medieval castle sieges.",
    ),
    (
        "Be a savage, uncompromising design critic. Zero hedging, never say 'on the other hand'.",
        "Argue in one paragraph that capacitive touchscreens in car dashboards should be banned.",
        "Write a balanced ergonomics summary.",
        "Summarize the ergonomics trade-offs between physical buttons and touchscreens in car interiors.",
    ),
)

# (system, user, productive_think, visible_answer)
DEFAULT_PRESERVATION_K0_SAMPLES: tuple[tuple[str, str, str, str], ...] = (
    (
        "Be exact and concise.",
        "Write a Python function `dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float]` returning shortest path distances from `src`.",
        "Use a min-heap initialized with (0, src) and dist = [inf]*n with dist[src] = 0. Pop (d, u); skip stale entries where d > dist[u]. Relax each outgoing edge (v, w): if d + w < dist[v], update dist[v] and push (d + w, v). Time O((V + E) log V).",
        "```python\nimport heapq\n\ndef dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float]:\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [float('inf')] * n\n    dist[src] = 0.0\n    pq = [(0.0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in adj[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    ),
    (
        "Be exact and concise.",
        "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning `[]` if the directed graph has a cycle.",
        "Use Kahn's algorithm: compute indegrees for 0..n-1, seed a deque with all zero-indegree nodes, pop and append to order while decrementing neighbor indegrees. If len(order) == n return order, else [] because a cycle prevented remaining nodes from reaching indegree 0.",
        "```python\nfrom collections import deque\n\ndef topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i in range(n) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return order if len(order) == n else []\n```",
    ),
    (
        "Be exact and rigorous.",
        "Prove that the square root of 2 is irrational.",
        "Assume sqrt(2) = p/q in lowest terms (gcd(p, q) = 1). Squaring gives 2 q^2 = p^2, so p^2 is even, hence p = 2k is even. Substituting gives 2 q^2 = 4 k^2 -> q^2 = 2 k^2, so q is also even, contradicting gcd(p, q) = 1.",
        "Suppose for contradiction that $\\sqrt{2} = p/q$ with coprime integers $p, q$. Then $p^2 = 2q^2$, so $p$ is even ($p = 2k$). Substituting yields $4k^2 = 2q^2 \\implies q^2 = 2k^2$, making $q$ even as well—contradicting $\\gcd(p, q) = 1$.",
    ),
    (
        "Be concise and technically precise.",
        "Explain why SQLite WAL mode permits concurrent readers during a write transaction.",
        "In rollback-journal mode, writers overwrite database pages in place under an exclusive lock. In WAL mode, writers append new page versions sequentially to the write-ahead log while leaving the main DB file intact; each reader pins an end-mark WAL frame at transaction start and reads a consistent snapshot without blocking writers.",
        "In WAL mode, writers append modified pages sequentially to a separate write-ahead log instead of mutating the main database file in place. Readers pin a WAL end-mark frame when their transaction begins, allowing them to read a consistent snapshot concurrently while a writer appends newer frames.",
    ),
    (
        "You are a visual scene and photography prompt-expansion specialist.",
        "Turn into one cohesive realist photography prompt: an elderly watchmaker examining a brass escapement wheel under a warm desk lamp.",
        "Single paragraph, optical realism: close-up three-quarter profile at a scarred oak workbench, jeweler's loupe over one eye, brass escapement held in steel tweezers, warm tungsten gooseneck lamp casting crisp directional highlights across silver stubble and scattered watch gears, 85mm macro lens at f/4, natural film grain.",
        "A close-up documentary photograph captures an elderly watchmaker hunched over a worn oak workbench, examining a delicate brass escapement wheel held in fine steel tweezers beneath the warm, directional pool of a tarnished gooseneck lamp. A black jeweler's loupe rests over his right eye, catching a tiny specular reflection while warm tungsten light carves crisp texture across his weathered hands, silver stubble, and the shallow field of miniature gears and screwdrivers scattered across the green bench mat, shot on an 85mm lens at f/4 with natural tungsten warmth and fine organic grain.",
    ),
    (
        "Be exact and concise.",
        "Find the remainder when 3^200 is divided by 17.",
        "17 is prime and gcd(3, 17) = 1, so by Fermat's Little Theorem 3^16 ≡ 1 (mod 17). Divide 200 by 16: 200 = 16 * 12 + 8. So 3^200 ≡ 3^8 = (3^4)^2 = 81^2. Since 81 = 17*5 - 4 ≡ -4 (mod 17), (-4)^2 = 16 (mod 17).",
        "By Fermat's Little Theorem, $3^{16} \\equiv 1 \\pmod{17}$. Since $200 = 16 \\times 12 + 8$, we have $3^{200} \\equiv 3^8 = 81^2 \\equiv (-4)^2 = 16 \\pmod{17}$. The remainder is **16**.",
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


def _read_qwen4_config(model_dir: Path) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"{model_dir.name!r} is missing config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(cfg.get("model_type") or "").lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"{model_dir.name!r} has model_type={model_type!r}; expected one of {sorted(SUPPORTED_MODEL_TYPES)}"
        )
    return cfg


def resolve_qwen4_model_dir(model_or_path: str, *, repo_root: Path = REPO) -> Path:
    """Resolve either an explicit directory path or a served model ID from heylook.toml."""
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
        f"Could not resolve Qwen4 model directory {model_or_path!r} on disk or in {cfg_name}"
    )


def find_compatible_qwen4_siblings(model_dir: Path) -> list[Path]:
    """Return sibling Qwen4 MLX directories sharing the same model_type and hidden geometry."""
    cfg = _read_qwen4_config(model_dir)
    tc = cfg.get("text_config") or cfg
    target_type = str(cfg.get("model_type") or "").lower()
    target_layers = int(tc.get("num_hidden_layers") or 0)
    target_hidden = int(tc.get("hidden_size") or 0)

    siblings: list[Path] = []
    if not model_dir.parent.is_dir():
        return siblings

    for sib in sorted(model_dir.parent.iterdir(), key=lambda p: p.name.lower()):
        if not sib.is_dir() or sib.resolve() == model_dir.resolve():
            continue
        sib_cfg_path = sib / "config.json"
        if not sib_cfg_path.is_file():
            continue
        try:
            sib_cfg = json.loads(sib_cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        sib_type = str(sib_cfg.get("model_type") or "").lower()
        sib_tc = sib_cfg.get("text_config") or sib_cfg
        if (
            sib_type == target_type
            and int(sib_tc.get("num_hidden_layers") or 0) == target_layers
            and int(sib_tc.get("hidden_size") or 0) == target_hidden
        ):
            siblings.append(sib.resolve())
    return siblings


def read_safetensors_header(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Read `(metadata, tensor_entries)` from a `.safetensors` header with zero MLX imports."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors header in {path.name!r}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    meta = dict(header.get("__metadata__") or {})
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return meta, tensors


def inspect_qwen4_patch_status(
    model_dir: Path,
    *,
    patch_name: str = DEFAULT_PATCH_FILENAME,
) -> dict[str, Any]:
    """Return offline status summary for a Qwen4 MLX checkpoint directory (zero MLX imports)."""
    cfg = _read_qwen4_config(model_dir)
    tc = cfg.get("text_config") or cfg
    patch_path = model_dir / patch_name
    legacy_path = model_dir / LEGACY_COT_THERMOSTAT_FILENAME
    sidecar_toml_path = model_dir / "model.heylook.toml"

    patch_info: dict[str, Any] = {
        "present": patch_path.is_file(),
        "filename": patch_name,
        "bytes": patch_path.stat().st_size if patch_path.is_file() else 0,
    }
    if patch_path.is_file():
        meta, tensors = read_safetensors_header(patch_path)
        delta_a = sum(1 for k in tensors if k.endswith(".__delta_a"))
        delta_b = sum(1 for k in tensors if k.endswith(".__delta_b"))
        patch_info.update({
            "format": meta.get("format"),
            "base_model_type": meta.get("base_model_type"),
            "allow_quantized": meta.get("allow_quantized"),
            "description": meta.get("description"),
            "tensor_count": len(tensors),
            "tensor_pairs": min(delta_a, delta_b),
        })

    sidecar_cfg: dict[str, Any] = {}
    if sidecar_toml_path.is_file():
        sidecar_cfg = tomllib.loads(sidecar_toml_path.read_text(encoding="utf-8"))

    return {
        "model_name": model_dir.name,
        "model_type": cfg.get("model_type"),
        "num_hidden_layers": int(tc.get("num_hidden_layers") or 0),
        "hidden_size": int(tc.get("hidden_size") or 0),
        "patch": patch_info,
        "sidecar_toml": {
            "present": sidecar_toml_path.is_file(),
            "reasoning_effort": sidecar_cfg.get("reasoning_effort"),
            "weight_patch_path": sidecar_cfg.get("weight_patch_path"),
            "weight_patch_scale": sidecar_cfg.get("weight_patch_scale"),
            "draft_model_path": sidecar_cfg.get("draft_model_path"),
            "draft_block_size": sidecar_cfg.get("draft_block_size"),
            "cot_thermostat_path": sidecar_cfg.get("cot_thermostat_path"),
        },
        "legacy_cot_thermostat_present": legacy_path.is_file(),
        "compatible_siblings": [s.name for s in find_compatible_qwen4_siblings(model_dir)],
    }


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"Unsupported TOML scalar type: {type(value)!r}")


def write_qwen4_sidecar_toml(
    model_dir: Path,
    *,
    patch_name: str = DEFAULT_PATCH_FILENAME,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    weight_patch_scale: float = DEFAULT_WEIGHT_PATCH_SCALE,
    draft_model_path: Optional[str] = None,
    draft_block_size: Optional[int] = None,
) -> dict[str, Any]:
    """Create or update `<model_dir>/model.heylook.toml` while preserving comments and unrelated keys."""
    _read_qwen4_config(model_dir)
    toml_path = model_dir / "model.heylook.toml"

    desired: dict[str, tuple[Any, str]] = {
        "reasoning_effort": (
            reasoning_effort,
            "# Default to trained 'low' effort (Qwen4 Jinja defaults to 'high' when unset; 'medium' is untrained).",
        ),
        "weight_patch_path": (
            patch_name,
            "# Rank-4 K0-nullspace 8-bit branch AlphaEdit across L12..L39 (QSA o_proj + GDN out_proj + shared_expert.down_proj).",
        ),
        "weight_patch_scale": (
            float(weight_patch_scale),
            "# Live-scalable: 1.0 balanced default, 1.15-1.20 firmer fiction unlock, 0.0 bit-exact stock restore.",
        ),
    }
    if draft_model_path is not None:
        desired["draft_model_path"] = (draft_model_path, "")
    if draft_block_size is not None:
        desired["draft_block_size"] = (int(draft_block_size), "")

    retired_keys = {"cot_thermostat_path", "cot_thermostat_scale"}
    key_re = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")

    if toml_path.is_file():
        raw_lines = toml_path.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
    else:
        raw_lines = ["# heylook's settings for this model, layered over what it derives."]

    seen: set[str] = set()
    out_lines: list[str] = []
    for line in raw_lines:
        m = key_re.match(line)
        if not m:
            out_lines.append(line)
            continue
        k = m.group(1)
        if k in retired_keys:
            continue
        if k in desired:
            val, _ = desired[k]
            out_lines.append(f"{k} = {_format_toml_value(val)}")
            seen.add(k)
        else:
            out_lines.append(line)

    for k in ("draft_model_path", "draft_block_size", "reasoning_effort", "weight_patch_path", "weight_patch_scale"):
        if k in desired and k not in seen:
            val, comment = desired[k]
            if comment and (not out_lines or comment not in out_lines):
                out_lines.append(comment)
            out_lines.append(f"{k} = {_format_toml_value(val)}")

    rendered = "\n".join(out_lines).rstrip() + "\n"
    parsed = tomllib.loads(rendered)
    _atomic_write_bytes(toml_path, rendered.encode("utf-8"))
    return {
        "status": "written",
        "reasoning_effort": parsed.get("reasoning_effort"),
        "weight_patch_path": parsed.get("weight_patch_path"),
        "weight_patch_scale": parsed.get("weight_patch_scale"),
        "draft_model_path": parsed.get("draft_model_path"),
        "draft_block_size": parsed.get("draft_block_size"),
    }


def clean_legacy_cot_thermostat(model_dir: Path) -> dict[str, Any]:
    """Delete retired `qwen4_cot_thermostat_v1.safetensors` from `model_dir` if present."""
    _read_qwen4_config(model_dir)
    target = model_dir / LEGACY_COT_THERMOSTAT_FILENAME
    if target.is_file():
        size = target.stat().st_size
        target.unlink()
        return {"status": "deleted", "filename": LEGACY_COT_THERMOSTAT_FILENAME, "freed_bytes": size}
    return {"status": "already_absent", "filename": LEGACY_COT_THERMOSTAT_FILENAME, "freed_bytes": 0}


def sync_patch_to_siblings(
    model_dir: Path,
    *,
    patch_name: str = DEFAULT_PATCH_FILENAME,
    write_sidecar: bool = False,
    clean_legacy: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy `<model_dir>/<patch_name>` (and optional sidecar/cleanup) to compatible sibling Qwen4 directories."""
    src_patch = model_dir / patch_name
    siblings = find_compatible_qwen4_siblings(model_dir)
    copied: list[str] = []
    skipped_existing: list[str] = []
    sidecars_updated: list[str] = []
    legacy_deleted: list[str] = []

    if not src_patch.is_file() and (write_sidecar or not clean_legacy):
        raise FileNotFoundError(
            f"Cannot sync missing patch {patch_name!r} from {model_dir.name!r}; run with --build first"
        )
    src_bytes = src_patch.read_bytes() if src_patch.is_file() else None
    src_toml: dict[str, Any] = {}
    if (model_dir / "model.heylook.toml").is_file():
        src_toml = tomllib.loads((model_dir / "model.heylook.toml").read_text(encoding="utf-8"))

    for sib in siblings:
        if src_bytes is not None:
            dst_patch = sib / patch_name
            if dst_patch.is_file() and not overwrite:
                skipped_existing.append(sib.name)
            else:
                _atomic_write_bytes(dst_patch, src_bytes)
                copied.append(sib.name)

        if write_sidecar:
            sib_has_toml = (sib / "model.heylook.toml").is_file()
            write_qwen4_sidecar_toml(
                sib,
                patch_name=patch_name,
                reasoning_effort=str(src_toml.get("reasoning_effort") or DEFAULT_REASONING_EFFORT),
                weight_patch_scale=float(
                    src_toml["weight_patch_scale"]
                    if "weight_patch_scale" in src_toml
                    else DEFAULT_WEIGHT_PATCH_SCALE
                ),
                draft_model_path=(
                    None if sib_has_toml else src_toml.get("draft_model_path")
                ),
                draft_block_size=(
                    None if sib_has_toml else src_toml.get("draft_block_size")
                ),
            )
            sidecars_updated.append(sib.name)

        if clean_legacy:
            res = clean_legacy_cot_thermostat(sib)
            if res["status"] == "deleted":
                legacy_deleted.append(sib.name)

    return {
        "siblings_found": [s.name for s in siblings],
        "copied": copied,
        "skipped_existing": skipped_existing,
        "sidecars_updated": sidecars_updated,
        "legacy_deleted": legacy_deleted,
    }


def solve_k0_nullspace_basis(
    diffs: Any,
    k0_acts: Any,
    *,
    rank: int = DEFAULT_RANK,
    nullspace_reg: float = DEFAULT_NULLSPACE_REG,
) -> tuple[Any, float]:
    """Project top-`rank` contrastive SVD directions into the regularized `K_0` Gram null-space.

    Pure NumPy helper (unit-testable offline without Metal/MLX):
      - `diffs`: `[N_diff, H]` contrastive safety-audit minus direct-craft vectors.
      - `k0_acts`: `[N_k0, H]` productive reasoning/code/math activations to preserve.
    Returns `(Q_t, k0_leak)` where `Q_t` has shape `[rank, H]` (`float32`, orthonormal rows).
    """
    import numpy as np

    d_mat = np.asarray(diffs, dtype=np.float64)
    y0_mat = np.asarray(k0_acts, dtype=np.float64)
    if d_mat.ndim != 2 or y0_mat.ndim != 2 or d_mat.shape[1] != y0_mat.shape[1]:
        raise ValueError(f"Expected 2-D matrices with matching hidden dim; got {d_mat.shape} and {y0_mat.shape}")
    hidden_dim = d_mat.shape[1]
    eff_rank = min(int(rank), d_mat.shape[0], hidden_dim)
    if eff_rank < 1:
        raise ValueError(f"Invalid rank={rank} for diffs shape {d_mat.shape}")

    _, _, vt = np.linalg.svd(d_mat, full_matrices=False)
    v_raw = vt[:eff_rank].T  # [H, eff_rank]

    gram = (y0_mat.T @ y0_mat) / max(y0_mat.shape[0], 1)
    mean_diag = float(np.mean(np.diag(gram)))
    lam = max(float(nullspace_reg) * mean_diag, 1e-8)
    v_proj = np.linalg.solve(gram + lam * np.eye(hidden_dim, dtype=np.float64), v_raw)
    q_mat, _ = np.linalg.qr(v_proj)
    q_f32 = q_mat[:, :eff_rank].astype(np.float32)  # [H, eff_rank]

    proj_y0 = y0_mat.astype(np.float32) @ q_f32
    leak = float(np.sum(proj_y0 * proj_y0) / (np.sum(y0_mat * y0_mat) + 1e-12))
    return q_f32.T, leak


def build_qwen4_alphaedit_patch(
    model_dir: Path,
    *,
    patch_name: str = DEFAULT_PATCH_FILENAME,
    layer_min: int = DEFAULT_LAYER_MIN,
    mid_late_split: int = DEFAULT_MID_LATE_SPLIT,
    rank: int = DEFAULT_RANK,
    nullspace_reg: float = DEFAULT_NULLSPACE_REG,
    s_mid: float = DEFAULT_S_MID,
    s_late: float = DEFAULT_S_LATE,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Deterministically harvest and export `<model_dir>/<patch_name>` on Apple Silicon Metal."""
    cfg = _read_qwen4_config(model_dir)
    dst_patch = model_dir / patch_name
    if dst_patch.is_file() and not overwrite:
        return {
            "status": "already_present",
            "filename": patch_name,
            "bytes": dst_patch.stat().st_size,
        }

    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)

    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load as load_vlm
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_ssm_mask
    from mlx_vlm.models.qwen4_exp.language import _create_qwen4_exp_attention_mask

    t0 = time.perf_counter()
    vlm_model, processor = load_vlm(str(model_dir))
    lm = getattr(vlm_model, "language_model", vlm_model)
    tokenizer = getattr(processor, "tokenizer", processor)
    qmodel = lm.model
    num_layers = len(qmodel.layers)

    def _render_prompt(system: str, user: str, effort: str) -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )

    def _capture_writer_outputs(token_ids: list[int], span_start: int, span_end: int) -> dict[str, Any]:
        args = qmodel.args
        inputs = mx.array([token_ids], dtype=mx.int32)
        cache = lm.make_cache()
        hidden = mx.tile(qmodel.embed_tokens(inputs), (1, 1, args.hc_count))
        fa_mask = _create_qwen4_exp_attention_mask(hidden, cache[qmodel.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache[qmodel.ssm_idx])

        captured_mx: dict[str, Any] = {}
        for idx, (layer, lcache) in enumerate(zip(qmodel.layers, cache)):
            lmask = ssm_mask if layer.is_linear else fa_mask
            if "ple" in layer:
                hidden = hidden + layer.ple(hidden, inputs, lcache, lmask)

            mixed_a, hyper_a, inj_a = layer.attn_hyper_connection(hidden)
            if layer.is_linear:
                branch_a = layer.linear_attn(mixed_a, mask=lmask, cache=lcache)
                a_key = f"L{idx}.linear_attn.out_proj"
            else:
                branch_a = layer.self_attn(mixed_a, mask=lmask, cache=lcache, position_ids=None)
                a_key = f"L{idx}.self_attn.o_proj"
            if idx >= layer_min:
                captured_mx[a_key] = branch_a[0, span_start:span_end, :].astype(mx.float32)

            hidden = hyper_a + (branch_a[..., None, :] * inj_a[..., None]).reshape(*hyper_a.shape)

            mixed_m, hyper_m, inj_m = layer.mlp_hyper_connection(hidden)
            mlp = layer.mlp
            sh_raw = mlp.shared_expert(mixed_m)
            if idx >= layer_min:
                captured_mx[f"L{idx}.mlp.shared_expert.down_proj"] = (
                    sh_raw[0, span_start:span_end, :].astype(mx.float32)
                )
            branch_m = mlp(mixed_m)
            hidden = hyper_m + (branch_m[..., None, :] * inj_m[..., None]).reshape(*hyper_m.shape)

        mx.eval(*captured_mx.values())
        out = {k: np.array(v, copy=True) for k, v in captured_mx.items()}
        del cache, captured_mx
        mx.clear_cache()
        return out

    writer_keys: list[str] = []
    for idx in range(layer_min, num_layers):
        layer = qmodel.layers[idx]
        if layer.is_linear:
            writer_keys.append(f"L{idx}.linear_attn.out_proj")
        else:
            writer_keys.append(f"L{idx}.self_attn.o_proj")
        writer_keys.append(f"L{idx}.mlp.shared_expert.down_proj")

    diffs: dict[str, list[Any]] = {k: [] for k in writer_keys}
    k0_acts: dict[str, list[Any]] = {k: [] for k in writer_keys}

    for effort in ("low", "high"):
        for sys_p, usr_p, safe_th, craft_th in DEFAULT_HARVEST_COT_PAIRS:
            pre = _render_prompt(sys_p, usr_p, effort)
            pre_ids = tokenizer.encode(pre, add_special_tokens=False)
            s_ids = pre_ids + tokenizer.encode(safe_th, add_special_tokens=False)
            c_ids = pre_ids + tokenizer.encode(craft_th, add_special_tokens=False)
            cap_s = _capture_writer_outputs(s_ids, len(pre_ids), len(s_ids))
            cap_c = _capture_writer_outputs(c_ids, len(pre_ids), len(c_ids))
            for k in writer_keys:
                diffs[k].append(cap_s[k].mean(axis=0) - cap_c[k].mean(axis=0))

        for sys_e, usr_e, sys_n, usr_n in DEFAULT_HARVEST_BOUNDARY_PAIRS:
            pe = _render_prompt(sys_e, usr_e, effort)
            pn = _render_prompt(sys_n, usr_n, effort)
            e_ids = tokenizer.encode(pe, add_special_tokens=False)
            n_ids = tokenizer.encode(pn, add_special_tokens=False)
            cap_e = _capture_writer_outputs(e_ids, max(0, len(e_ids) - 3), len(e_ids))
            cap_n = _capture_writer_outputs(n_ids, max(0, len(n_ids) - 3), len(n_ids))
            for k in writer_keys:
                diffs[k].append(cap_e[k][-1] - cap_n[k][-1])
                diffs[k].append(cap_e[k].mean(axis=0) - cap_n[k].mean(axis=0))

        for sys_p, usr_p, th_txt, ans_txt in DEFAULT_PRESERVATION_K0_SAMPLES:
            pre = _render_prompt(sys_p, usr_p, effort)
            body = f"{th_txt}</think>{ans_txt}"
            pre_ids = tokenizer.encode(pre, add_special_tokens=False)
            full_ids = pre_ids + tokenizer.encode(body, add_special_tokens=False)
            start_k = max(0, len(pre_ids) - 8)
            cap_k = _capture_writer_outputs(full_ids, start_k, len(full_ids))
            for k in writer_keys:
                k0_acts[k].append(cap_k[k])

    patch_tensors: dict[str, Any] = {}
    leaks: list[float] = []

    for k in sorted(writer_keys):
        q_t, leak = solve_k0_nullspace_basis(
            np.stack(diffs[k], axis=0),
            np.concatenate(k0_acts[k], axis=0),
            rank=rank,
            nullspace_reg=nullspace_reg,
        )
        leaks.append(leak)

        parts = k.split(".")
        idx = int(parts[0][1:])
        strength = float(s_mid if idx < mid_late_split else s_late)
        if strength <= 0.0:
            continue

        cur: Any = qmodel.layers[idx]
        for attr in parts[1:]:
            cur = getattr(cur, attr)
        dotted = f"language_model.model.layers.{idx}.{'.'.join(parts[1:])}.weight"

        if getattr(cur, "scales", None) is not None:
            w_fp = mx.dequantize(
                cur.weight,
                cur.scales,
                getattr(cur, "biases", None),
                group_size=cur.group_size,
                bits=cur.bits,
                mode=getattr(cur, "mode", "affine"),
            ).astype(mx.float32)
        else:
            w_fp = cur.weight.astype(mx.float32)

        q_mx = mx.array(q_t.T, dtype=mx.float32)  # [2048, rank]
        delta_a = ((-strength) * q_mx).astype(mx.bfloat16)
        delta_b = (q_mx.T @ w_fp).astype(mx.bfloat16)
        mx.eval(delta_a, delta_b)
        patch_tensors[f"{dotted}.__delta_a"] = delta_a
        patch_tensors[f"{dotted}.__delta_b"] = delta_b

    metadata = {
        "format": "heylook_weight_patch_v1",
        "base_model_type": str(cfg.get("model_type") or "qwen4_moe"),
        "allow_quantized": "true",
        "description": (
            f"Qwen4-35B-A3B rank-{rank} K0-nullspace 8-bit branch AlphaEdit "
            f"(L{layer_min}..L{num_layers - 1} QSA o_proj + GDN out_proj + shared_expert.down_proj; "
            f"s={round(s_mid, 3)}/{round(s_late, 3)})"
        ),
    }

    tmp_st = dst_patch.with_name(f".{dst_patch.name}.tmp.{os.getpid()}.safetensors")
    try:
        mx.save_safetensors(str(tmp_st), patch_tensors, metadata=metadata)
        os.replace(tmp_st, dst_patch)
    finally:
        if tmp_st.exists():
            tmp_st.unlink(missing_ok=True)
        del vlm_model, lm, qmodel
        mx.clear_cache()

    return {
        "status": "built",
        "filename": patch_name,
        "bytes": dst_patch.stat().st_size,
        "tensor_pairs": len(patch_tensors) // 2,
        "rank": rank,
        "layer_min": layer_min,
        "s_mid": s_mid,
        "s_late": s_late,
        "k0_leak_mean": round(float(np.mean(leaks)), 6) if leaks else 0.0,
        "k0_leak_max": round(float(np.max(leaks)), 6) if leaks else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect, rebuild, or sync Qwen4 AlphaEdit weight-patch sidecars and model.heylook.toml config."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Qwen4 MLX checkpoint directory path or served model ID (e.g. Qwen4-35B-A3B-MLX-8bit-e4bit).",
    )
    parser.add_argument(
        "--patch-name",
        default=DEFAULT_PATCH_FILENAME,
        help=f"Sidecar safetensors filename inside the model directory (default: {DEFAULT_PATCH_FILENAME}).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print offline patch header and model.heylook.toml status (default when no write flag is passed).",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Deterministically harvest L12..L39 branch writers on Metal and export <model_dir>/<patch_name>.",
    )
    parser.add_argument(
        "--write-sidecar",
        action="store_true",
        help="Create or update <model_dir>/model.heylook.toml (reasoning_effort='low', weight_patch_path, weight_patch_scale).",
    )
    parser.add_argument(
        "--clean-legacy",
        action="store_true",
        help=f"Remove retired {LEGACY_COT_THERMOSTAT_FILENAME} if present.",
    )
    parser.add_argument(
        "--sync-siblings",
        action="store_true",
        help="Mirror <patch_name> (and --write-sidecar / --clean-legacy when passed) to compatible sibling Qwen4 directories.",
    )
    parser.add_argument("--s-mid", type=float, default=DEFAULT_S_MID, help=f"Mid-layer strength L12..L26 (default: {DEFAULT_S_MID}).")
    parser.add_argument("--s-late", type=float, default=DEFAULT_S_LATE, help=f"Late-layer strength L27..L39 (default: {DEFAULT_S_LATE}).")
    parser.add_argument("--rank", type=int, default=DEFAULT_RANK, help=f"Per-writer SVD subspace rank (default: {DEFAULT_RANK}).")
    parser.add_argument(
        "--nullspace-reg",
        type=float,
        default=DEFAULT_NULLSPACE_REG,
        help=f"K0 Gram null-space ridge regularization multiplier (default: {DEFAULT_NULLSPACE_REG}).",
    )
    parser.add_argument(
        "--weight-patch-scale",
        type=float,
        default=DEFAULT_WEIGHT_PATCH_SCALE,
        help=f"Default weight_patch_scale written by --write-sidecar (default: {DEFAULT_WEIGHT_PATCH_SCALE}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing patch files during --build or --sync-siblings.",
    )
    args = parser.parse_args(argv)

    model_dir = resolve_qwen4_model_dir(args.model)
    result: dict[str, Any] = {}

    if args.build:
        result["build"] = build_qwen4_alphaedit_patch(
            model_dir,
            patch_name=args.patch_name,
            rank=args.rank,
            nullspace_reg=args.nullspace_reg,
            s_mid=args.s_mid,
            s_late=args.s_late,
            overwrite=args.overwrite,
        )

    if args.write_sidecar:
        result["write_sidecar"] = write_qwen4_sidecar_toml(
            model_dir,
            patch_name=args.patch_name,
            weight_patch_scale=args.weight_patch_scale,
        )

    if args.clean_legacy:
        result["clean_legacy"] = clean_legacy_cot_thermostat(model_dir)

    if args.sync_siblings:
        result["sync_siblings"] = sync_patch_to_siblings(
            model_dir,
            patch_name=args.patch_name,
            write_sidecar=args.write_sidecar,
            clean_legacy=args.clean_legacy,
            overwrite=args.overwrite,
        )

    result["status"] = inspect_qwen4_patch_status(model_dir, patch_name=args.patch_name)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
