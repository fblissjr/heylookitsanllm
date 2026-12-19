"""Model-agnostic MLX Self-Study KV Cartridge compiler (`heylook_prefix_snapshot_v1`).

Compresses a large text/markdown corpus (10K-100K+ tokens) into a compact,
fixed-length prefix cache snapshot (~128-512 virtual tokens) for a specific
local MLX model using three stages:

  1. Self-Study Dataset (`generate_self_study_examples` + `build_section_recall_examples`):
     Generates diverse Q&A pairs across the corpus plus deterministic section
     recall pairs so every fact is reinforced from multiple phrasings.
  2. Teacher Top-K Logprobs (`extract_teacher_logprobs`):
     Prefills the full corpus once into `PrefixCacheStore` and records sparse
     top-K (default K=20) teacher log-probabilities on assistant answer tokens.
  3. Differentiable Virtual Prefix Distillation (`distill_cartridge`):
     Initializes a compact prefix cache from a trigger `system_prompt`, freezes
     slot 0 (attention sink), parameterizes every trainable KV and recurrent
     tensor in RMS-normalized residual space (`x = x0 + delta_u * rms(x0)`),
     and minimizes sparse forward KL divergence with AdamW (weight decay
     anchoring `delta_u` toward the native `x0` manifold).

The resulting `.safetensors` uses the exact `heylook_prefix_snapshot_v1` format
consumed by `PrefixCacheStore.import_snapshot` and `preset_snapshots`, so
applying a preset whose `system_prompt` matches the trigger prompt restores the
distilled Cartridge with zero runtime code changes and full MTP compatibility.

Keep MLX imports lazy inside functions so Metal-free callers (CLI `--help`,
header inspection, pure-Python tests) can import helpers without touching GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence


DEFAULT_TRIGGER_PROMPT_TEMPLATE = (
    "You are an expert technical reference assistant for the following knowledge "
    "base: {corpus_label}.\n\n"
    "Topics covered:\n"
    "{topic_outline}\n\n"
    "Response Instructions:\n"
    "- Answer every question directly, concisely, and accurately.\n"
    "- Cite exact identifiers, filenames, routes, ports, configuration keys, "
    "environment variables, flags, and invariants whenever relevant.\n"
    "- When contrasting two modes, engines, or components, explicitly compare both.\n"
    "- If a requested detail is genuinely unknown, state that plainly rather than "
    "fabricating specifics."
)


@dataclass(frozen=True)
class CartridgeBuildConfig:
    """Hyperparameters for Stage 2 + Stage 3 Cartridge distillation."""

    epochs: int = 5
    lr: float = 0.02
    recurrent_lr_scale: float = 0.35
    weight_decay: float = 0.05
    grad_accum: int = 4
    k_freeze: int = 1
    top_k: int = 20
    max_suffix_len: int = 512
    val_frac: float = 0.08
    max_val_examples: int = 24
    seed: int = 42
    freeze_recurrent: bool = False
    enable_thinking: bool = False
    prefill_step_size: int = 1024


# ---------------------------------------------------------------------------
# Pure-Python corpus loading, chunking & JSON Q&A parsing (Metal-free)
# ---------------------------------------------------------------------------


_TEXT_EXTENSIONS = frozenset(
    {
        ".md",
        ".markdown",
        ".txt",
        ".rst",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".sh",
        ".sql",
        ".swift",
        ".go",
        ".rs",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
    }
)


def collect_corpus_files(paths: Sequence[str | Path]) -> list[Path]:
    """Expand file/directory inputs into a sorted deduplicated list of readable files."""
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            if p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix.lower() in _TEXT_EXTENSIONS
                    and not any(part.startswith(".") for part in child.relative_to(p).parts)
                ):
                    rc = child.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        files.append(rc)
        else:
            raise FileNotFoundError(f"Corpus path not found: {raw}")
    if not files:
        raise ValueError("No readable text/markdown files found in corpus paths")
    return files


def load_corpus_documents(paths: Sequence[str | Path]) -> list[dict[str, str]]:
    """Read corpus files into `[{'path': display_name, 'text': content}, ...]`."""
    files = collect_corpus_files(paths)
    common_root: Path | None = None
    if len(files) > 1:
        try:
            common_root = Path(*Path(files[0]).parts)
            for f in files[1:]:
                while common_root != common_root.parent and common_root not in f.parents:
                    common_root = common_root.parent
        except Exception:
            common_root = None
    docs: list[dict[str, str]] = []
    for f in files:
        label = str(f.relative_to(common_root)) if common_root and common_root in f.parents else f.name
        docs.append({"path": label, "text": f.read_text(encoding="utf-8", errors="replace")})
    return docs


def format_full_corpus(docs: Sequence[dict[str, str]]) -> str:
    """Concatenate corpus documents with explicit document boundaries."""
    return "\n\n".join(
        f"=== DOCUMENT: {d['path']} ===\n\n{d['text'].strip()}" for d in docs
    )


def build_default_trigger_prompt(docs: Sequence[dict[str, str]]) -> str:
    """Synthesize a neutral high-level trigger prompt (~250-400 tokens) from headings."""
    doc_names = ", ".join(d["path"] for d in docs[:8])
    if len(docs) > 8:
        doc_names += f", and {len(docs) - 8} more documents"
    outline_lines: list[str] = []
    for d in docs:
        headings = re.findall(r"(?m)^#{1,2}\s+(.+)$", d["text"])
        clean_heads = [h.strip() for h in headings[:6] if h.strip()]
        if clean_heads:
            outline_lines.append(f"- {d['path']}: " + "; ".join(clean_heads))
        else:
            outline_lines.append(f"- {d['path']}")
    return DEFAULT_TRIGGER_PROMPT_TEMPLATE.format(
        corpus_label=doc_names,
        topic_outline="\n".join(outline_lines[:24]),
    )


def build_corpus_chunks(
    docs: Sequence[dict[str, str]],
    *,
    max_chars: int = 4200,
    min_chars: int = 900,
) -> list[dict[str, str]]:
    """Split documents along markdown heading boundaries into balanced chunks."""
    chunks: list[dict[str, str]] = []
    for doc in docs:
        path = doc["path"]
        sections = re.split(r"(?m)(?=^#{2,3}\s+)", doc["text"].strip())
        sections = [s.strip() for s in sections if s.strip()]
        doc_chunks: list[dict[str, str]] = []
        buf = ""
        idx = 0
        for sec in sections:
            if buf and len(buf) + len(sec) + 2 > max_chars:
                doc_chunks.append({"doc": path, "chunk_id": f"{path}#c{idx}", "text": buf})
                idx += 1
                buf = sec
            else:
                buf = f"{buf}\n\n{sec}".strip() if buf else sec
        if buf:
            if (
                doc_chunks
                and len(buf) < min_chars
                and len(doc_chunks[-1]["text"]) + len(buf) < max_chars + 1200
            ):
                doc_chunks[-1]["text"] = doc_chunks[-1]["text"] + "\n\n" + buf
            else:
                doc_chunks.append({"doc": path, "chunk_id": f"{path}#c{idx}", "text": buf})
        chunks.extend(doc_chunks)
    return chunks


def build_section_recall_examples(
    docs: Sequence[dict[str, str]], *, max_words: int = 240
) -> list[dict[str, Any]]:
    """Deterministically build section-recall training pairs covering 100% of docs."""
    rows: list[dict[str, Any]] = []
    idx = 0
    for doc in docs:
        path = doc["path"]
        parts = re.split(r"(?m)(?=^#{1,3}\s+)", doc["text"].strip())
        for part in parts:
            part = part.strip()
            if not part or len(part) < 100:
                continue
            lines = part.splitlines()
            heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else path
            body = "\n".join(lines[1:]).strip() if lines[0].startswith("#") else part
            body = re.sub(r"```mermaid.*?```", "", body, flags=re.S).strip()
            if len(body) < 80:
                continue
            words = body.split()
            if len(words) <= max_words:
                sub_chunks = [body]
            else:
                paras = [p.strip() for p in body.split("\n\n") if p.strip()]
                sub_chunks = []
                buf = ""
                for p in paras:
                    if buf and len((buf + " " + p).split()) > max_words:
                        sub_chunks.append(buf)
                        buf = p
                    else:
                        buf = f"{buf}\n\n{p}".strip() if buf else p
                if buf:
                    sub_chunks.append(buf)
            for si, sub in enumerate(sub_chunks):
                part_tag = f" (part {si + 1}/{len(sub_chunks)})" if len(sub_chunks) > 1 else ""
                rows.append(
                    {
                        "id": f"sec_{idx:03d}",
                        "chunk_id": f"{path}#{heading}",
                        "doc": path,
                        "archetype": "section_recall",
                        "question": (
                            f"Summarize all exact technical details, identifiers, "
                            f"configuration keys, and invariants documented in "
                            f"{path} under '{heading}'{part_tag}."
                        ),
                        "answer": sub,
                    }
                )
                idx += 1
    return rows


def parse_qa_json(raw: str) -> list[dict[str, str]]:
    """Extract a validated list of `{archetype, question, answer}` dicts from model text."""
    text = re.sub(r"<\|thought\|>.*?<\|thought\|>", "", raw or "", flags=re.S)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    candidate = text[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
    if not isinstance(data, list):
        return []
    valid: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        arch = str(item.get("archetype", "exact_fact")).strip()
        if len(q) >= 15 and len(a) >= 15:
            valid.append({"archetype": arch, "question": q, "answer": a})
    return valid


# ---------------------------------------------------------------------------
# Stage 1: Self-Study Q&A synthesis (uses loaded mlx-vlm model)
# ---------------------------------------------------------------------------


_STAGE1_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "pass1",
        (
            "You generate rigorous self-study Q&A training pairs from technical "
            "documentation. Output ONLY a valid JSON array of objects, with no "
            "markdown fences or commentary outside the JSON. Each object must have "
            "exact keys: \"archetype\" (one of: exact_fact, invariant_why, "
            "comparison, procedural, negative_edge), \"question\" (self-contained "
            "technical question naming the relevant module/system), and \"answer\" "
            "(concise 1-4 sentence factual answer preserving exact symbol names, "
            "paths, routes, ports, env vars, flags, and constraints verbatim)."
        ),
    ),
    (
        "pass2",
        (
            "You write challenging technical Q&A drills grounded strictly in a "
            "documentation excerpt. Output ONLY a valid JSON array of objects "
            "(no markdown fences). Each object has exact keys: \"archetype\" "
            "(compound_drill, exact_symbol, failure_mode, config_rule, or contrast), "
            "\"question\" (a self-contained multi-part or pinpoint technical "
            "question), and \"answer\" (a compact 2-5 sentence answer quoting every "
            "relevant port number, env var, route, CLI flag, class/function name, "
            "and invariant verbatim from the excerpt)."
        ),
    ),
)


def generate_self_study_examples(
    model: Any,
    processor: Any,
    docs: Sequence[dict[str, str]],
    *,
    pairs_per_chunk: int = 6,
    passes: int = 2,
    max_tokens: int = 1600,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run multi-pass self-study Q&A generation plus deterministic section recall."""
    import mlx.core as mx
    from . import samplers as _samplers
    from . import vlm_engine as _vlm_engine

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    eos_ids: set[int] = set()
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))

    def _run_text(prompt_str: str, *, temperature: float) -> str:
        ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        input_ids = mx.array([ids], dtype=mx.int32)
        sampler, procs = _samplers.build({"temperature": temperature, "top_p": 0.95})
        parts = [
            chunk.text
            for chunk in _vlm_engine.generate(
                model=model,
                processor=processor,
                apc_manager=None,
                input_ids=input_ids,
                raw_inputs={"input_ids": input_ids},
                sampler=sampler,
                processors=procs,
                stop_tokens=eos_ids,
                max_tokens=max_tokens,
                greedy=(temperature <= 0.0),
            )
            if chunk.text
        ]
        return "".join(parts)

    chunks = build_corpus_chunks(docs)
    rows: list[dict[str, Any]] = []
    active_passes = _STAGE1_PROMPTS[: max(1, min(passes, len(_STAGE1_PROMPTS)))]

    for pass_name, sys_prompt in active_passes:
        for ci, ch in enumerate(chunks):
            user_prompt = (
                f"Source document: {ch['doc']}\n\n"
                f"Excerpt:\n{ch['text']}\n\n"
                f"Generate exactly {pairs_per_chunk} diverse, self-contained technical "
                f"Q&A pairs grounded 100% in this excerpt. Keep exact names, paths, "
                f"numbers, ports, env vars, and flags verbatim. Return ONLY a JSON array."
            )
            prompt = _render_chat(
                tokenizer,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            text = _run_text(prompt, temperature=0.4)
            parsed = parse_qa_json(text)
            if not parsed:
                text2 = _run_text(prompt, temperature=0.15)
                parsed = parse_qa_json(text2)
            for pi, item in enumerate(parsed):
                rows.append(
                    {
                        "id": f"{pass_name}_{ci:02d}_{pi:02d}",
                        "chunk_id": ch["chunk_id"],
                        "doc": ch["doc"],
                        "archetype": item["archetype"],
                        "question": item["question"],
                        "answer": item["answer"],
                    }
                )
            log(
                f"[cartridge:stage1] {pass_name} chunk {ci + 1:02d}/{len(chunks)} "
                f"({ch['chunk_id']}): +{len(parsed)} pairs (total={len(rows)})"
            )
            mx.clear_cache()

    sec_rows = build_section_recall_examples(docs)
    rows.extend(sec_rows)
    log(f"[cartridge:stage1] Added {len(sec_rows)} deterministic section_recall pairs (total={len(rows)})")
    return rows


# ---------------------------------------------------------------------------
# Differentiable MLX cache adapters & RMS-normalized residual parameterization
# ---------------------------------------------------------------------------


class _TrainableKVCache:
    """Pure-functional KVCache / RotatingKVCache adapter safe under mx.value_and_grad."""

    def __init__(
        self,
        prefix_k: Any,
        prefix_v: Any,
        *,
        max_size: int | None = None,
        keep: int = 0,
    ) -> None:
        self._pk = prefix_k
        self._pv = prefix_v
        self.offset = int(prefix_k.shape[2])
        self.max_size = max_size
        self.keep = int(keep)
        self.left_padding = None
        self.keys = prefix_k
        self.values = prefix_v

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        import mlx.core as mx

        k_full = mx.concatenate([self._pk, keys], axis=2)
        v_full = mx.concatenate([self._pv, values], axis=2)
        self.offset += int(keys.shape[2])
        if self.max_size is not None and k_full.shape[2] > self.max_size:
            if self.keep > 0:
                tail_len = self.max_size - self.keep
                k_full = mx.concatenate(
                    [k_full[..., : self.keep, :], k_full[..., -tail_len:, :]], axis=2
                )
                v_full = mx.concatenate(
                    [v_full[..., : self.keep, :], v_full[..., -tail_len:, :]], axis=2
                )
            else:
                k_full = k_full[..., -self.max_size :, :]
                v_full = v_full[..., -self.max_size :, :]
        self.keys = k_full
        self.values = v_full
        return k_full, v_full

    def make_mask(self, N: int, return_array: bool = False, window_size: int | None = None):
        from heylook_llm.models._primitives.caches import create_attention_mask

        return create_attention_mask(
            N,
            cache=self.offset,
            return_array=return_array,
            window_size=window_size,
        )

    def is_trimmable(self) -> bool:
        return True

    @property
    def state(self):
        return self.keys, self.values


class _TrainableArraysCache:
    """Pure-functional ArraysCache adapter (Gated DeltaNet / recurrent layers)."""

    def __init__(self, conv_state: Any, ssm_state: Any) -> None:
        self._conv = conv_state
        self._ssm = ssm_state
        self.lengths = None
        self.left_padding = None
        self.offset = 0
        self.metadata_revision = 0

    def __getitem__(self, idx: int):
        if idx == 0:
            return self._conv
        if idx == 1:
            return self._ssm
        raise IndexError(idx)

    def update_window(self, idx: int, data: Any, window_size: int, lengths=None):
        del idx, data, window_size, lengths

    def advance(self, steps: int) -> None:
        self.offset += int(steps)


def _render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _encode(tokenizer: Any, text: str) -> list[int]:
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _render_and_encode(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> list[int]:
    from .vlm_inputs import protect_messages_special_tokens, tokenize_protected_prompt

    safe_msgs, spans = protect_messages_special_tokens(messages, tokenizer)
    rendered = _render_chat(
        tokenizer,
        safe_msgs,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    return tokenize_protected_prompt(rendered, spans, tokenizer)


def compute_system_prefix_ids(
    tokenizer: Any,
    system_prompt: str,
    *,
    enable_thinking: bool = False,
) -> list[int]:
    """LCP probe matching `MLXProvider.warm_and_export_prefix_snapshot`."""
    p_a = _render_and_encode(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Alpha probe question one."},
        ],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    p_b = _render_and_encode(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Zebra probe question two."},
        ],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    lcp = 0
    for a, b in zip(p_a, p_b):
        if a != b:
            break
        lcp += 1
    if lcp < 4:
        raise RuntimeError(f"System prefix LCP unexpectedly short ({lcp} tokens)")
    return p_a[:lcp]


def _build_qa_suffix_tokens(
    tokenizer: Any,
    system_prompt: str,
    prefix_ids: list[int],
    question: str,
    answer: str,
    *,
    enable_thinking: bool = False,
) -> tuple[list[int], int]:
    q_prompt_ids = _render_and_encode(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    full_ids = _render_and_encode(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    k = len(prefix_ids)
    if q_prompt_ids[:k] != prefix_ids or full_ids[:k] != prefix_ids:
        raise ValueError("Prefix token mismatch at system boundary")
    q_suffix = q_prompt_ids[k:]
    full_suffix = full_ids[k:]
    if full_suffix[: len(q_suffix)] == q_suffix:
        return full_suffix, len(q_suffix)

    ans_ids = _encode(tokenizer, answer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    tail = list(ans_ids) + ([int(eos_id)] if eos_id is not None else [])
    return q_suffix + tail, len(q_suffix)


def _prefill_chunked(lm: Any, token_ids: list[int], cache: list[Any], step_size: int = 1024):
    import mlx.core as mx

    ids = mx.array([token_ids], dtype=mx.int32)
    pos = 0
    out = None
    while pos < len(token_ids):
        end = min(pos + step_size, len(token_ids))
        out = lm(ids[:, pos:end], cache=cache)
        mx.eval([c.state for c in cache if hasattr(c, "state")])
        pos = end
    return out.logits


def _inspect_cache_structure(
    init_cache: list[Any], k_freeze: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build RMS-normalized residual params `x = x0 + delta_u * rms(x0)`."""
    import mlx.core as mx
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        BufferedRotatingKVCache,
        KVCache,
        RotatingKVCache,
    )

    params: dict[str, Any] = {}
    layer_specs: list[dict[str, Any]] = []

    def _rms(arr: Any) -> float:
        a = arr.astype(mx.float32)
        return max(float(mx.sqrt(mx.mean(a * a)).item()), 1e-2)

    for i, c in enumerate(init_cache):
        t = type(c)
        if t in (KVCache, RotatingKVCache, BufferedRotatingKVCache):
            if t in (RotatingKVCache, BufferedRotatingKVCache):
                k_raw = c._temporal_order(c.keys)
                v_raw = c._temporal_order(c.values)
                kind = "rotating"
                max_size = int(c.max_size)
                keep = int(getattr(c, "keep", 0) or 0)
            else:
                k_raw = c.keys[..., : int(c.offset), :]
                v_raw = c.values[..., : int(c.offset), :]
                kind = "kv"
                max_size = None
                keep = 0
            orig_dtype = k_raw.dtype
            kf = min(k_freeze, max(0, int(k_raw.shape[2]) - 1))
            frozen_k = k_raw[..., :kf, :] if kf > 0 else None
            frozen_v = v_raw[..., :kf, :] if kf > 0 else None
            base_k = k_raw[..., kf:, :].astype(mx.float32)
            base_v = v_raw[..., kf:, :].astype(mx.float32)
            params[f"l{i}_k"] = mx.zeros_like(base_k)
            params[f"l{i}_v"] = mx.zeros_like(base_v)
            layer_specs.append(
                {
                    "layer_idx": i,
                    "kind": kind,
                    "dtype": orig_dtype,
                    "k_freeze": kf,
                    "frozen_k": frozen_k,
                    "frozen_v": frozen_v,
                    "base_k": base_k,
                    "base_v": base_v,
                    "scale_k": _rms(base_k),
                    "scale_v": _rms(base_v),
                    "max_size": max_size,
                    "keep": keep,
                }
            )
        elif t is ArraysCache:
            if len(c.cache) != 2 or c.cache[0] is None or c.cache[1] is None:
                raise TypeError(
                    f"Unsupported ArraysCache at layer {i}: expected 2 populated "
                    f"conv/ssm slots, got {len(c.cache)} slots"
                )
            conv = c.cache[0]
            ssm = c.cache[1]
            base_conv = conv.astype(mx.float32)
            base_ssm = ssm.astype(mx.float32)
            params[f"l{i}_conv"] = mx.zeros_like(base_conv)
            params[f"l{i}_ssm"] = mx.zeros_like(base_ssm)
            layer_specs.append(
                {
                    "layer_idx": i,
                    "kind": "arrays",
                    "conv_dtype": conv.dtype,
                    "ssm_dtype": ssm.dtype,
                    "base_conv": base_conv,
                    "base_ssm": base_ssm,
                    "scale_conv": _rms(base_conv),
                    "scale_ssm": _rms(base_ssm),
                    "n_slots": len(c.cache),
                }
            )
        else:
            raise TypeError(f"Unsupported cache class at layer {i}: {type(c).__name__}")

    mx.eval(list(params.values()))
    return params, layer_specs


def _reconstruct_kv(params: dict[str, Any], spec: dict[str, Any]) -> tuple[Any, Any]:
    import mlx.core as mx

    i = spec["layer_idx"]
    dtype = spec["dtype"]
    tk = (spec["base_k"] + params[f"l{i}_k"] * spec["scale_k"]).astype(dtype)
    tv = (spec["base_v"] + params[f"l{i}_v"] * spec["scale_v"]).astype(dtype)
    if spec["frozen_k"] is not None:
        return (
            mx.concatenate([spec["frozen_k"], tk], axis=2),
            mx.concatenate([spec["frozen_v"], tv], axis=2),
        )
    return tk, tv


def _reconstruct_arrays(
    params: dict[str, Any], spec: dict[str, Any], *, freeze_recurrent: bool = False
) -> tuple[Any, Any]:
    i = spec["layer_idx"]
    if freeze_recurrent:
        return (
            spec["base_conv"].astype(spec["conv_dtype"]),
            spec["base_ssm"].astype(spec["ssm_dtype"]),
        )
    conv = (spec["base_conv"] + params[f"l{i}_conv"] * spec["scale_conv"]).astype(
        spec["conv_dtype"]
    )
    ssm = (spec["base_ssm"] + params[f"l{i}_ssm"] * spec["scale_ssm"]).astype(
        spec["ssm_dtype"]
    )
    return conv, ssm


def _build_trainable_caches(
    params: dict[str, Any],
    layer_specs: list[dict[str, Any]],
    *,
    freeze_recurrent: bool = False,
) -> list[Any]:
    caches: list[Any] = []
    for spec in layer_specs:
        kind = spec["kind"]
        if kind in ("kv", "rotating"):
            pk, pv = _reconstruct_kv(params, spec)
            caches.append(
                _TrainableKVCache(pk, pv, max_size=spec["max_size"], keep=spec["keep"])
            )
        elif kind == "arrays":
            conv, ssm = _reconstruct_arrays(
                params, spec, freeze_recurrent=freeze_recurrent
            )
            caches.append(_TrainableArraysCache(conv, ssm))
    return caches


def _materialize_real_caches(
    params: dict[str, Any],
    layer_specs: list[dict[str, Any]],
    prefix_len: int,
    *,
    freeze_recurrent: bool = False,
) -> list[Any]:
    import mlx.core as mx
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        KVCache,
        RotatingKVCache,
    )

    real_caches: list[Any] = []
    for spec in layer_specs:
        kind = spec["kind"]
        if kind == "kv":
            pk, pv = _reconstruct_kv(params, spec)
            c = KVCache()
            c.keys = mx.contiguous(pk)
            c.values = mx.contiguous(pv)
            c.offset = int(prefix_len)
            real_caches.append(c)
        elif kind == "rotating":
            pk, pv = _reconstruct_kv(params, spec)
            c = RotatingKVCache(max_size=spec["max_size"], keep=spec["keep"])
            c.keys = mx.contiguous(pk)
            c.values = mx.contiguous(pv)
            c.offset = int(prefix_len)
            c._idx = int(pk.shape[2])
            real_caches.append(c)
        elif kind == "arrays":
            conv, ssm = _reconstruct_arrays(
                params, spec, freeze_recurrent=freeze_recurrent
            )
            c = ArraysCache(spec["n_slots"])
            c.cache = [mx.contiguous(conv), mx.contiguous(ssm)]
            real_caches.append(c)
    mx.eval([c.state for c in real_caches])
    return real_caches


def _sparse_kl_loss(
    student_logits_ans: Any,
    teacher_tk_ids: Any,
    teacher_tk_lps: Any,
    teacher_rem_lp: Any,
) -> Any:
    import mlx.core as mx

    logits_f32 = student_logits_ans.astype(mx.float32)
    lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    s_tk_lps = mx.take_along_axis(logits_f32, teacher_tk_ids, axis=-1) - lse
    t_tk_p = mx.exp(teacher_tk_lps)
    kl_top = mx.sum(t_tk_p * (teacher_tk_lps - s_tk_lps), axis=-1)
    s_top_p = mx.sum(mx.exp(s_tk_lps), axis=-1)
    s_rem_lp = mx.log(mx.clip(1.0 - s_top_p, 1e-7, 1.0))
    kl_rem = mx.exp(teacher_rem_lp) * (teacher_rem_lp - s_rem_lp)
    return mx.mean(kl_top + kl_rem)


def _clip_grad_norm(grads: dict[str, Any], max_norm: float) -> tuple[dict[str, Any], Any]:
    import mlx.core as mx

    sq_sum = mx.array(0.0, dtype=mx.float32)
    for g in grads.values():
        sq_sum = sq_sum + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm = mx.sqrt(sq_sum + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (norm + 1e-6))
    return {k: g * scale for k, g in grads.items()}, norm


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3 public entry points
# ---------------------------------------------------------------------------


def extract_teacher_logprobs(
    model: Any,
    tokenizer: Any,
    *,
    trigger_prompt: str,
    full_corpus_text: str,
    qa_rows: Sequence[dict[str, Any]],
    cfg: CartridgeBuildConfig,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Prefill full corpus once and record sparse top-K teacher logprobs."""
    import mlx.core as mx
    import numpy as np
    from .prefix_cache import PrefixCacheStore

    lm = model.language_model
    lm.eval()

    teacher_system = (
        trigger_prompt
        + "\n\nReference Documentation (authoritative source of truth):\n\n"
        + full_corpus_text
    )
    student_prefix_ids = compute_system_prefix_ids(
        tokenizer, trigger_prompt, enable_thinking=cfg.enable_thinking
    )
    teacher_prefix_ids = compute_system_prefix_ids(
        tokenizer, teacher_system, enable_thinking=cfg.enable_thinking
    )
    log(
        f"[cartridge:stage2] trigger={len(student_prefix_ids)} tok, "
        f"corpus={len(teacher_prefix_ids)} tok "
        f"({len(teacher_prefix_ids) / len(student_prefix_ids):.1f}x compression)"
    )

    t0 = time.perf_counter()
    teacher_cache = lm.make_cache()
    _prefill_chunked(lm, teacher_prefix_ids, teacher_cache, step_size=cfg.prefill_step_size)
    mx.eval([c.state for c in teacher_cache])
    prefill_s = time.perf_counter() - t0
    log(
        f"[cartridge:stage2] Prefilled {len(teacher_prefix_ids)} tokens in {prefill_s:.1f}s "
        f"({len(teacher_prefix_ids) / max(prefill_s, 1e-6):.0f} tok/s)"
    )

    store = PrefixCacheStore(max_entries=2, memory_max_bytes=0)
    if not store.store(teacher_prefix_ids, teacher_cache, allow_kv_compact=False):
        raise RuntimeError("Failed to snapshot teacher prefix cache")
    del teacher_cache
    mx.clear_cache()

    examples: list[dict[str, Any]] = []
    t_ext = time.perf_counter()
    for idx, row in enumerate(qa_rows):
        try:
            suf, ans_start = _build_qa_suffix_tokens(
                tokenizer,
                trigger_prompt,
                student_prefix_ids,
                row["question"],
                row["answer"],
                enable_thinking=cfg.enable_thinking,
            )
        except Exception:
            continue
        if len(suf) > cfg.max_suffix_len:
            suf = suf[: cfg.max_suffix_len]
        if ans_start >= len(suf) - 2:
            continue

        restored, matched, _ = store.lookup(
            teacher_prefix_ids + suf, use_buffered_rotating=False
        )
        if restored is None or matched != len(teacher_prefix_ids):
            raise RuntimeError(
                f"Teacher cache restore mismatch ({matched} != {len(teacher_prefix_ids)})"
            )
        inp = mx.array([suf[:-1]], dtype=mx.int32)
        logits = lm(inp, cache=restored).logits[0]
        pred_start = max(0, ans_start - 1)
        ans_logits = logits[pred_start:].astype(mx.float32)
        log_probs = ans_logits - mx.logsumexp(ans_logits, axis=-1, keepdims=True)

        k_eff = min(cfg.top_k, log_probs.shape[-1])
        part_idx = mx.argpartition(-log_probs, kth=k_eff - 1, axis=-1)[:, :k_eff]
        part_vals = mx.take_along_axis(log_probs, part_idx, axis=-1)
        order = mx.argsort(-part_vals, axis=-1)
        tk_ids = mx.take_along_axis(part_idx, order, axis=-1)
        tk_lps = mx.take_along_axis(part_vals, order, axis=-1)
        rem_lp = mx.log(mx.clip(1.0 - mx.sum(mx.exp(tk_lps), axis=-1), 1e-7, 1.0))
        mx.eval(tk_ids, tk_lps, rem_lp)

        examples.append(
            {
                "id": str(row.get("id", idx)),
                "suffix": np.asarray(suf, dtype=np.int32),
                "ans_start": int(ans_start),
                "tk_ids": np.asarray(tk_ids, dtype=np.int32),
                "tk_lps": np.asarray(tk_lps, dtype=np.float16),
                "rem_lp": np.asarray(rem_lp, dtype=np.float16),
            }
        )
        del restored, logits, ans_logits, log_probs
        if (idx + 1) % 50 == 0 or (idx + 1) == len(qa_rows):
            mx.clear_cache()
            log(
                f"[cartridge:stage2] Teacher logprobs {idx + 1:03d}/{len(qa_rows)} "
                f"({time.perf_counter() - t_ext:.1f}s)"
            )

    return {
        "student_prefix_ids": student_prefix_ids,
        "teacher_prefix_len": len(teacher_prefix_ids),
        "examples": examples,
        "teacher_prefill_s": round(prefill_s, 2),
        "extract_s": round(time.perf_counter() - t_ext, 2),
    }


def distill_cartridge(
    model: Any,
    tokenizer: Any,
    *,
    model_path: str | Path,
    model_id: str,
    trigger_prompt: str,
    teacher_data: dict[str, Any],
    out_path: Path,
    cfg: CartridgeBuildConfig,
    preset_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Distill virtual KV + recurrent Cartridge states and export `heylook_prefix_snapshot_v1`."""
    import mlx.core as mx
    import mlx.optimizers as optim
    from .loader_routing import read_model_type
    from .prefix_cache import PrefixCacheStore
    from .template_info import AUTO, read_template_info
    from ...preset_snapshots import prompt_sha256

    lm = model.language_model
    prefix_ids: list[int] = [int(t) for t in teacher_data["student_prefix_ids"]]
    teacher_len = int(teacher_data["teacher_prefix_len"])

    examples: list[dict[str, Any]] = []
    for ex in teacher_data["examples"]:
        suf = ex["suffix"]
        examples.append(
            {
                "id": ex["id"],
                "inp": mx.array(suf[:-1][None, :], dtype=mx.int32),
                "pred_start": max(0, int(ex["ans_start"]) - 1),
                "tk_ids": mx.array(ex["tk_ids"], dtype=mx.int32),
                "tk_lps": mx.array(ex["tk_lps"], dtype=mx.float32),
                "rem_lp": mx.array(ex["rem_lp"], dtype=mx.float32),
            }
        )
    if len(examples) < 4:
        raise ValueError(f"Too few distillation examples ({len(examples)}); need at least 4")

    rng = random.Random(cfg.seed)
    qa_indices = [i for i, ex in enumerate(examples) if not ex["id"].startswith("sec_")]
    sec_indices = [i for i, ex in enumerate(examples) if ex["id"].startswith("sec_")]
    if len(qa_indices) >= 6:
        rng.shuffle(qa_indices)
        n_val = min(cfg.max_val_examples, max(4, int(round(len(qa_indices) * cfg.val_frac))))
        val_idx = qa_indices[:n_val]
        train_idx = qa_indices[n_val:] + sec_indices
    else:
        all_idx = list(range(len(examples)))
        rng.shuffle(all_idx)
        n_val = max(1, min(cfg.max_val_examples, len(all_idx) // 5))
        val_idx = all_idx[:n_val]
        train_idx = all_idx[n_val:]

    lm.eval()
    init_cache = lm.make_cache()
    _prefill_chunked(lm, prefix_ids, init_cache, step_size=min(512, cfg.prefill_step_size))
    mx.eval([c.state for c in init_cache])

    all_params, layer_specs = _inspect_cache_structure(init_cache, k_freeze=cfg.k_freeze)
    del init_cache
    mx.clear_cache()

    if cfg.freeze_recurrent:
        params = {
            k: v for k, v in all_params.items() if not (k.endswith("_conv") or k.endswith("_ssm"))
        }
    else:
        params = all_params

    def loss_fn(p: dict[str, Any], ex: dict[str, Any]):
        caches = _build_trainable_caches(p, layer_specs, freeze_recurrent=cfg.freeze_recurrent)
        logits = lm(ex["inp"], cache=caches).logits[0]
        return _sparse_kl_loss(logits[ex["pred_start"] :], ex["tk_ids"], ex["tk_lps"], ex["rem_lp"])

    val_and_grad = mx.value_and_grad(loss_fn, argnums=0)

    def eval_split(indices: Sequence[int]) -> float:
        vals = []
        for idx in indices:
            lv = loss_fn(params, examples[idx])
            mx.eval(lv)
            vals.append(float(lv.item()))
        return float(sum(vals) / max(len(vals), 1))

    init_val_kl = eval_split(val_idx)
    log(
        f"[cartridge:stage3] {model_id}: k={len(prefix_ids)}, layers={len(layer_specs)}, "
        f"train={len(train_idx)}, val={len(val_idx)}, init_val_kl={init_val_kl:.4f}"
    )

    steps_per_epoch = math.ceil(len(train_idx) / cfg.grad_accum)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(2, int(0.1 * total_steps))

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return cfg.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    optimizer = optim.AdamW(learning_rate=lr_for_step(0), weight_decay=cfg.weight_decay)

    def apply_step(avg_grads: dict[str, Any], cur: dict[str, Any], cur_lr: float) -> dict[str, Any]:
        optimizer.learning_rate = cur_lr
        updated = optimizer.apply_gradients(avg_grads, cur)
        if cfg.recurrent_lr_scale == 1.0 or cfg.freeze_recurrent:
            return updated
        return {
            k: (
                cur[k] + cfg.recurrent_lr_scale * (v - cur[k])
                if (k.endswith("_conv") or k.endswith("_ssm"))
                else v
            )
            for k, v in updated.items()
        }

    best_val_kl = init_val_kl
    best_params = {k: mx.array(v) for k, v in params.items()}
    mx.eval(list(best_params.values()))
    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    opt_step = 0

    lm.train()
    try:
        for epoch in range(1, cfg.epochs + 1):
            rng.shuffle(train_idx)
            ep_losses: list[float] = []
            accum_grads: dict[str, Any] | None = None
            accum_count = 0
            t_ep = time.perf_counter()

            for bi, ex_idx in enumerate(train_idx):
                l_val, grads = val_and_grad(params, examples[ex_idx])
                accum_grads = grads if accum_grads is None else {k: accum_grads[k] + grads[k] for k in grads}
                accum_count += 1
                mx.eval(l_val, accum_grads)
                ep_losses.append(float(l_val.item()))

                if accum_count == cfg.grad_accum or bi == len(train_idx) - 1:
                    avg_grads = {k: g / float(accum_count) for k, g in accum_grads.items()}
                    avg_grads, gnorm = _clip_grad_norm(avg_grads, max_norm=1.0)
                    params = apply_step(avg_grads, params, lr_for_step(opt_step))
                    mx.eval(params, optimizer.state, gnorm)
                    accum_grads = None
                    accum_count = 0
                    opt_step += 1

            mx.clear_cache()
            train_kl = float(sum(ep_losses) / max(len(ep_losses), 1))
            val_kl = eval_split(val_idx)
            d_rms = math.sqrt(
                sum(float(mx.mean(v * v).item()) for v in params.values()) / max(len(params), 1)
            )
            improved = val_kl < best_val_kl
            if improved:
                best_val_kl = val_kl
                best_params = {k: mx.array(v) for k, v in params.items()}
                mx.eval(list(best_params.values()))
            history.append(
                {
                    "epoch": epoch,
                    "train_kl": round(train_kl, 4),
                    "val_kl": round(val_kl, 4),
                    "delta_rms": round(d_rms, 4),
                    "epoch_s": round(time.perf_counter() - t_ep, 1),
                }
            )
            log(
                f"[cartridge:stage3] Epoch {epoch:02d}/{cfg.epochs}: train_kl={train_kl:.4f}, "
                f"val_kl={val_kl:.4f} {'*' if improved else ' '} delta_rms={d_rms:.3f} "
                f"({history[-1]['epoch_s']:.1f}s)"
            )
    finally:
        lm.eval()
    export_params = best_params if best_val_kl < init_val_kl else params
    final_caches = _materialize_real_caches(
        export_params, layer_specs, len(prefix_ids), freeze_recurrent=cfg.freeze_recurrent
    )

    from ...preset_snapshots import compute_checkpoint_identity

    model_type = read_model_type(str(model_path)) or "unknown"
    tpl_body: str | None = None
    try:
        tinfo = read_template_info(str(model_path), AUTO)
        if tinfo and tinfo.chat_template:
            tpl_body = tinfo.chat_template
    except Exception:
        pass
    identity = compute_checkpoint_identity(model_path, template_body=tpl_body)

    extra_manifest: dict[str, Any] = {
        "snapshot_backend": "cow_prefix",
        "cartridge": True,
        "source_tokens": teacher_len,
        "cartridge_tokens": len(prefix_ids),
        "compression_ratio": round(teacher_len / max(len(prefix_ids), 1), 2),
        "init_val_kl": round(init_val_kl, 4),
        "best_val_kl": round(best_val_kl, 4),
        "prompt_sha256": prompt_sha256(trigger_prompt),
        "enable_thinking": bool(cfg.enable_thinking),
    }
    if preset_id is not None:
        extra_manifest["preset_id"] = preset_id

    store = PrefixCacheStore(max_entries=2, memory_max_bytes=0)
    if not store.store(prefix_ids, final_caches, allow_kv_compact=False):
        raise RuntimeError("Failed to store distilled cartridge into PrefixCacheStore")
    snap_info = store.export_snapshot(
        out_path,
        token_ids=prefix_ids,
        extra_hash=0,
        model_id=model_id,
        model_type=model_type,
        template_sha256=identity["template_sha256"],
        config_sha256=identity["config_sha256"],
        tokenizer_sha256=identity["tokenizer_sha256"],
        extra_manifest=extra_manifest,
    )
    snap_info.update(
        {
            "cartridge": True,
            "source_tokens": teacher_len,
            "compression_ratio": extra_manifest["compression_ratio"],
            "init_val_kl": round(init_val_kl, 4),
            "best_val_kl": round(best_val_kl, 4),
            "train_seconds": round(time.perf_counter() - t_train0, 1),
            "history": history,
        }
    )
    return snap_info


def build_cartridge(
    *,
    model_path: str | Path,
    corpus_paths: Sequence[str | Path],
    out_path: str | Path,
    model_id: str | None = None,
    trigger_prompt: str | None = None,
    qa_jsonl_path: str | Path | None = None,
    save_qa_path: str | Path | None = None,
    preset_id: str | None = None,
    self_study_pairs_per_chunk: int = 6,
    self_study_passes: int = 2,
    cfg: CartridgeBuildConfig | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """End-to-end Cartridge build (Stage 1 -> Stage 2 -> Stage 3 -> safetensors)."""
    from heylook_llm.models.registry import load_model_and_processor as vlm_load

    build_cfg = cfg or CartridgeBuildConfig()
    resolved_model = Path(model_path).expanduser().resolve()
    resolved_id = model_id or resolved_model.name
    docs = load_corpus_documents(corpus_paths)
    full_corpus = format_full_corpus(docs)
    effective_trigger = (trigger_prompt or "").strip() or build_default_trigger_prompt(docs)

    log(f"[cartridge] Loading {resolved_id} from {resolved_model}...")
    t0 = time.perf_counter()
    model, processor = vlm_load(str(resolved_model), lazy=False)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    # Match MLXProvider's chat template ladder (`chat_template.heylook.jinja` first).
    try:
        from .template_info import (
            AUTO,
            install_chat_template,
            read_template_info,
            should_force_install,
        )

        tinfo = read_template_info(str(resolved_model), AUTO)
        install_chat_template(
            tokenizer,
            tinfo,
            force=should_force_install(tinfo, AUTO),
            processor=processor,
        )
    except Exception as exc:
        log(f"[cartridge] warning: chat template install skipped: {exc}")
    log(f"[cartridge] Loaded in {time.perf_counter() - t0:.1f}s")

    if qa_jsonl_path is not None:
        qa_rows = [
            json.loads(line)
            for line in Path(qa_jsonl_path).expanduser().read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        log(f"[cartridge] Loaded {len(qa_rows)} existing self-study examples from {qa_jsonl_path}")
    else:
        qa_rows = generate_self_study_examples(
            model,
            processor,
            docs,
            pairs_per_chunk=self_study_pairs_per_chunk,
            passes=self_study_passes,
            log=log,
        )
        if save_qa_path is not None:
            sp = Path(save_qa_path).expanduser()
            sp.parent.mkdir(parents=True, exist_ok=True)
            with sp.open("w", encoding="utf-8") as f:
                for row in qa_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log(f"[cartridge] Saved self-study Q&A dataset to {sp}")

    teacher_data = extract_teacher_logprobs(
        model,
        tokenizer,
        trigger_prompt=effective_trigger,
        full_corpus_text=full_corpus,
        qa_rows=qa_rows,
        cfg=build_cfg,
        log=log,
    )
    result = distill_cartridge(
        model,
        tokenizer,
        model_path=resolved_model,
        model_id=resolved_id,
        trigger_prompt=effective_trigger,
        teacher_data=teacher_data,
        out_path=Path(out_path).expanduser(),
        cfg=build_cfg,
        preset_id=preset_id,
        log=log,
    )
    result["trigger_prompt"] = effective_trigger
    result["output_path"] = str(Path(out_path).expanduser())
    return result
