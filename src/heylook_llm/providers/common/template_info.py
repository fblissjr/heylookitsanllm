"""Template + special-token info read from the model folder (C4.5).

Single source of truth for output-parsing decisions. Reads:

- ``chat_template.jinja`` (newer HF convention) OR the ``chat_template``
  field embedded in ``tokenizer_config.json`` OR ``chat_template.json``
  (processor-side convention). Policy controlled by
  ``MLXModelConfig.chat_template_source``.
- ``added_tokens_decoder`` from ``tokenizer_config.json`` -- every entry
  marked ``"special": true`` becomes part of the special-tokens set.

Downstream consumers (reasoning parser factory, harmony parser's strip
set, observability) read a single ``ModelTemplateInfo`` object instead
of querying the tokenizer / poking at HF internals. This keeps literal
strings like ``"<|channel|>"`` OUT of the detection code -- we learn the
set of special tokens from the model folder, and we detect format by
scanning the template source for structure signals (``<|channel|>``
with channel names == harmony; ``<think>`` == qwen3 thinking). Those
strings appear in our detection code only because they're the literal
tokens in the model's OWN template file, not because we invented them.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


AUTO = "auto"
JINJA = "jinja"
TOKENIZER_CONFIG = "tokenizer_config"
CHAT_TEMPLATE_JSON = "chat_template_json"

# The operator's own template, written by the admin route. A DISTINCT filename
# from the vendor's `chat_template.jinja`, and that is the whole point: on MLX
# the vendor file is usually the ONLY copy of the template (measured 2026-09-08:
# of 17 model dirs here, 17 had no embedded tokenizer_config template and 16 had
# chat_template.jinja as the sole source), so editing it in place destroys the
# original with nothing to revert to. A separate name makes the override purely
# additive: the vendor file stays untouched, and revert is deleting one file.
#
# It also survives a re-download. `huggingface_hub`'s snapshot_download prunes
# nothing (verified 1.30.0), so a file that is not in the repo manifest is left
# alone -- while `chat_template.jinja`, which IS in the manifest, gets refreshed.
HEYLOOK_TEMPLATE_FILENAME = "chat_template.heylook.jinja"
HEYLOOK_OVERRIDE = "heylook_override"

# The AUTO ladder in preference order. One list, read by the auto resolution
# below AND by the stop-less fallback, so adding a rung updates both at once --
# the fallback carried a hand-written subset of this and went stale the moment
# a rung was inserted above the one it omitted.
_AUTO_LADDER = (HEYLOOK_OVERRIDE, JINJA, TOKENIZER_CONFIG, CHAT_TEMPLATE_JSON)

# The file each named source reads, in the model's own directory. The resolver
# below and the engine contract (providers/mlx_describe.py) both read this, so
# "which file is in force" has one answer.
SOURCE_FILES = {
    HEYLOOK_OVERRIDE: HEYLOOK_TEMPLATE_FILENAME,
    JINJA: "chat_template.jinja",
    TOKENIZER_CONFIG: "tokenizer_config.json",
    CHAT_TEMPLATE_JSON: "chat_template.json",
    "mistral5_tekken": "tekken.json",
}

# EVERY file `read_template_info()` opens. Exported because `capabilities.py`
# stamps these to key its cached template probes, and the hand-written subset it
# carried had already drifted: it listed the four TEMPLATE sources and omitted
# `tokenizer.json` and `generation_config.json`, which the stop-token check
# reads -- and a template rendering none of the model's stop tokens is REFUSED,
# sending the resolver down the rest of the ladder to a different template with
# possibly different capabilities. So replacing tokenizer.json (a re-download,
# an added terminator like gemma-4's `<turn|>` that lives only there) left the
# stamp identical and `/v1/models` publishing a stale answer until restart --
# the same bug the stamp was introduced to fix, one file over.
#
# This is docs/rules/engine-contract.md's named defect ("adding a rung to a ladder invalidates every
# hand-written subset of it") in its other form: a subset of what a function
# READS rather than of an ordered list. Adding a read above means adding it
# HERE, and consumers derive.
TEMPLATE_INPUT_FILES = (
    HEYLOOK_TEMPLATE_FILENAME,
    "chat_template.jinja",
    "tokenizer_config.json",
    "chat_template.json",
    "tokenizer.json",
    "tekken.json",
    "generation_config.json",
    "config.json",
    "params.json",
)

def _template_can_stop(body: str, eos_tokens: "frozenset[str]") -> bool:
    """True unless we're CONFIDENT the template can't signal the model to stop.

    A chat template that never renders one of the model's stop tokens can't tell
    the model to stop -> runaway generation (found in the wild: a corrupted gemma
    jinja emitting ``<|turn>model`` with no ``<end_of_turn>`` -- coherent answer,
    then generated to the max_tokens cap). Rather than hardcode a marker list
    (fragile: misses new families, false-rejects exotic ones), we ask the MODEL
    what stops it (``_read_eos_tokens``) and check the template renders at least
    one. Conservative: an empty template, or a model whose stop tokens we can't
    determine, is NOT rejected (never break on uncertainty).
    """
    if not body or not eos_tokens:
        return True
    if any(tok and tok in body for tok in eos_tokens):
        return True
    return bool(re.search(r"\{\{[-+]?\s*eos_token\b", body))


@dataclass(frozen=True)
class ModelTemplateInfo:
    """Parsed output of the chat_template + tokenizer_config pair.

    All fields are read-only after construction. Derived flags
    (``has_harmony_structure``, ``has_thinking_markers``) are computed
    once so factory code doesn't re-scan the template.
    """
    chat_template: str = ""
    special_tokens: frozenset[str] = frozenset()
    # EVERY added token, special or not (`<think>` is an added token with
    # special: false on Qwen): the markers a prompt preview highlights.
    added_tokens: frozenset[str] = frozenset()
    template_source: str = AUTO
    has_harmony_structure: bool = False
    has_thinking_markers: bool = False
    thinking_open_tag: str = "<think>"
    thinking_close_tag: str = "</think>"
    has_gemma_channel_structure: bool = False
    # Recipient channels (Muse): every assistant message is addressed,
    # ``to=self`` for reasoning and ``to=user`` for the reply.
    has_recipient_channel_structure: bool = False
    # Message frames (Inkling 2): every output segment is a message,
    # ``<|message_model|><|content_thinking|>...<|end_message|>`` for
    # reasoning and ``<|content_text|>`` for the reply.
    has_message_frame_structure: bool = False
    supports_enable_thinking: bool = False
    # Template PRE-FILLS an unclosed <think> into the generation prompt when
    # thinking is enabled (Qwen3.5 style) -- the model output then starts
    # inside the block, so the parser must start in thinking state.
    prefills_thinking: bool = False
    # Template reads ``reasoning_content`` off a message (Qwen3+, gemma-4):
    # the model's OWN way to replay prior reasoning. When set, a history
    # message's thinking is handed to the template under that key and the
    # template decides how (and whether) to render it -- Qwen3.8 keeps every
    # turn's, gemma-4 only tool-call turns' and STRIPS channel markers from
    # content. When unset, a ``<think>``-marker family gets the tags
    # reconstructed into content instead; any other family gets nothing,
    # because tags it never emits are noise (v1.79.63).
    reads_reasoning_content: bool = False
    # Runtime-probed from the active template (chat_template_files.template_supports_system_media):
    # True only when the template natively emits its own image marker inside a
    # system message. Gated at /v1/models and MLXProvider's non-user media guard.
    supports_system_media: bool = False


# Signal patterns learned from real model templates (not hardcoded
# semantics -- these are the literal strings the templates USE).
_HARMONY_CHANNEL_PATTERN = re.compile(r"<\|channel\|>")
_HARMONY_MESSAGE_PATTERN = re.compile(r"<\|message\|>")
_THINK_OPEN_PATTERN = re.compile(r"<think>")
_THINK_CLOSE_PATTERN = re.compile(r"</think>")
_BRACKET_THINK_OPEN_PATTERN = re.compile(r"\[THINK\]")
_BRACKET_THINK_CLOSE_PATTERN = re.compile(r"\[/THINK\]")
# Gemma-4 canonical channel format: single-token delimiters, no <|message|>.
# `<\|channel>` requires a literal `>` after "channel", so harmony's
# `<|channel|>` does NOT match it.
_GEMMA_CHANNEL_OPEN_PATTERN = re.compile(r"<\|channel>")
_GEMMA_CHANNEL_CLOSE_PATTERN = re.compile(r"<channel\|>")
# Recipient channels (Muse): the reasoning message's header. mlx-vlm declares
# the same string as this model's thinking_start_token.
_RECIPIENT_SELF_PATTERN = re.compile(r"to=self<\|message\|>")
# Message frames (Inkling 2): the thinking body kind and the frame's end.
_FRAME_THINKING_PATTERN = re.compile(r"<\|content_thinking\|>")
_FRAME_END_PATTERN = re.compile(r"<\|end_message\|>")
# Cross-model thinking toggle: transformers passes extra apply_chat_template
# kwargs through as template variables, so a template that references
# `enable_thinking` (Qwen3 renders <think> blocks, Gemma-4 renders thought
# channels) supports the toggle; models without it ignore the kwarg.
_ENABLE_THINKING_PATTERN = re.compile(r"\benable_thinking\b")
_REASONING_CONTENT_PATTERN = re.compile(r"\breasoning_content\b")
# An UNCLOSED <think> emission (no </think> within the same short literal):
# templates that pre-fill the open tag into the generation prompt. The
# thinking-DISABLED empty block ('<think>\n\n</think>') closes within a few
# chars and is excluded by the lookahead window.
_PREFILL_THINK_PATTERN = re.compile(r"<think>(?![\s\S]{0,24}</think>)")
# Strip Jinja comments before scanning template structure/controls so prose in
# `{# ... #}` notes never triggers phantom capabilities or prefill detection.
_JINJA_COMMENT_RE = re.compile(r"\{#[\s\S]*?#\}")


def strip_jinja_comments(text: str) -> str:
    """Remove Jinja ``{# ... #}`` comments before structural regex scans."""
    return _JINJA_COMMENT_RE.sub("", text or "")


def _input_stamp(model_dir: Path, source: Optional[str]) -> tuple:
    """File identity for every input read_template_info can open. A missing
    file counts, so writing or deleting the operator override is a change."""
    paths = [model_dir / name for name in TEMPLATE_INPUT_FILES]
    if source and (source.startswith("/") or source.startswith("~")):
        paths.append(Path(source).expanduser())
    stamp = []
    for p in paths:
        try:
            st = p.stat()
            stamp.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            stamp.append((str(p), None, None))
    return tuple(stamp)


@functools.lru_cache(maxsize=256)
def _cached_template_info(model_dir: str, source: Optional[str],
                          _stamp: tuple) -> "ModelTemplateInfo":
    return read_template_info(Path(model_dir), source)


def reply_follows_channel_hop(info) -> bool:
    """Whether the reply starts after a multi-token hop out of the reasoning
    channel: harmony's ``<|end|><|start|>assistant<|channel|>final<|message|>``
    the recipient family's ``<|eom|><|start|>assistant to=user<|message|>``,
    and Inkling's message frames ``<|end_message|><|message_model|><|content_text|>``.
    The engine cannot force that hop shut (no thinking budget), and such a
    stream never starts inside a prefilled block."""
    return bool(getattr(info, "has_harmony_structure", False)
                or getattr(info, "has_recipient_channel_structure", False)
                or getattr(info, "has_message_frame_structure", False))


def thinking_budget_markers(info: Optional["ModelTemplateInfo"]) -> Optional[tuple[str, str]]:
    """(open, close) for a thinking format an engine can force shut with ONE
    token, or None.

    The MLX thinking budget (mlx-vlm's ``ThinkingBudgetCriteria``) closes an
    over-budget block by forcing a newline and the close token. That works
    for ``<think>``/``</think>`` and gemma-4's ``<|channel>``/``<channel|>``.
    Harmony (gpt-oss) and the recipient family (Muse) leave their reasoning
    channel with a multi-token sequence into the reply
    (``reply_follows_channel_hop``), which the criteria cannot force, so they
    get no budget. The capability report and the provider both read this,
    so the control is offered exactly where it is enforced.
    """
    if info is None or reply_follows_channel_hop(info):
        return None
    if info.has_gemma_channel_structure:
        return ("<|channel>", "<channel|>")
    if getattr(info, "has_thinking_markers", False):
        return (
            getattr(info, "thinking_open_tag", None) or "<think>",
            getattr(info, "thinking_close_tag", None) or "</think>",
        )
    return None


def thinking_budget_close_sequence(info: Optional["ModelTemplateInfo"]) -> Optional[str]:
    """Multi-token channel-hop close sequence enforceable by MLX, or None.

    Muse recipient-channel templates (``to=self<|message|>``) leave reasoning
    via ``<|eom|><|start|>assistant to=user<|message|>``. MLX's
    ``GracefulThinkingBudgetCriteria`` can force that exact multi-token hop;
    GGUF (``llama-server``) cannot, so GGUF continues to refuse it.
    """
    if info is None:
        return None
    if getattr(info, "has_recipient_channel_structure", False):
        return "<|eom|><|start|>assistant to=user<|message|>"
    return None


def mlx_supports_thinking_budget(info: Optional["ModelTemplateInfo"]) -> bool:
    """Whether the MLX engine can enforce a thinking budget / loop guard."""
    return (
        thinking_budget_markers(info) is not None
        or thinking_budget_close_sequence(info) is not None
    )


def thinking_resume_opener(info: Optional["ModelTemplateInfo"]) -> Optional[str]:
    """The marker a mid-thought resume must re-open, by template family, or
    None when the family has no resumable block.

    Single owner alongside ``thinking_budget_markers`` and
    ``reply_follows_channel_hop`` so providers never hand-copy marker tables.
    """
    if info is None:
        return None
    if getattr(info, "has_harmony_structure", False):
        return "<|channel|>analysis<|message|>"
    if getattr(info, "has_gemma_channel_structure", False):
        return "<|channel>thought\n"
    if getattr(info, "has_recipient_channel_structure", False):
        return " to=self<|message|>"
    if getattr(info, "has_message_frame_structure", False):
        return "<|message_model|><|content_thinking|>"
    if getattr(info, "has_thinking_markers", False):
        open_tag = getattr(info, "thinking_open_tag", "<think>") or "<think>"
        return open_tag if open_tag == "[THINK]" else f"{open_tag}\n"
    return None


def validate_thinking_budget_support(
    info: Optional["ModelTemplateInfo"],
    *,
    budget: Any = None,
    loop_guard: Any = None,
    allow_channel_hop: bool = False,
) -> Optional[tuple[str, str]]:
    """Shared MLX/GGUF thinking-budget refusal gate for channel-hop formats.

    Returns ``thinking_budget_markers(info)`` when a budget or loop guard is
    requested and supported via a single-token closer. When
    ``allow_channel_hop=True`` (MLX) and ``thinking_budget_close_sequence(info)``
    is defined (Muse recipient channels), returns ``None`` without raising so
    the caller can wire the multi-token channel-hop criteria. Raises
    ``InvalidGenerationRequest`` (400) for unsupported channel-hop formats
    (harmony, message frames, and recipient channels on GGUF).
    """
    from heylook_llm.providers.base import InvalidGenerationRequest

    active_guard = loop_guard if loop_guard in ("standard", "strict") else None
    if not budget and active_guard is None:
        return None
    markers = thinking_budget_markers(info)
    if markers is None and reply_follows_channel_hop(info):
        if allow_channel_hop and thinking_budget_close_sequence(info) is not None:
            return None
        which = "thinking budget_tokens" if budget else "thinking_loop_guard"
        raise InvalidGenerationRequest(
            f"{which} is not supported for this model: its thinking "
            "format cannot be closed by the engine (it leaves the reasoning "
            "channel with a multi-token sequence)"
        )
    return markers


@functools.lru_cache(maxsize=256)
def _cached_thinking_controls_for_body(template_body: str) -> Optional[dict]:
    from heylook_llm.thinking_controls import detect

    return detect(template_body)


def template_thinking_controls(info_or_body: Any) -> Optional[dict]:
    """Cached ``thinking_controls.detect`` over a template body or ``ModelTemplateInfo``.

    Avoids re-parsing and re-rendering the Jinja AST per request.
    """
    body = (
        info_or_body
        if isinstance(info_or_body, str)
        else getattr(info_or_body, "chat_template", None)
    )
    if not isinstance(body, str) or not body:
        return None
    return _cached_thinking_controls_for_body(body)


def template_info_from_body(
    template: str,
    *,
    template_source: str = "loaded",
    special_tokens: frozenset[str] = frozenset(),
    added_tokens: frozenset[str] = frozenset(),
    log_owner: Optional[str] = None,
) -> ModelTemplateInfo:
    """Build a ``ModelTemplateInfo`` purely from a template string (no disk I/O)."""
    template = template or ""
    code = strip_jinja_comments(template)
    has_harmony = bool(
        _HARMONY_CHANNEL_PATTERN.search(code)
        and _HARMONY_MESSAGE_PATTERN.search(code)
    )
    has_angle_thinking = bool(
        _THINK_OPEN_PATTERN.search(code)
        and _THINK_CLOSE_PATTERN.search(code)
    )
    has_bracket_thinking = bool(
        _BRACKET_THINK_OPEN_PATTERN.search(code)
        and _BRACKET_THINK_CLOSE_PATTERN.search(code)
    )
    has_thinking = has_angle_thinking or has_bracket_thinking
    thinking_open_tag = "[THINK]" if (has_bracket_thinking and not has_angle_thinking) else "<think>"
    thinking_close_tag = "[/THINK]" if (has_bracket_thinking and not has_angle_thinking) else "</think>"
    has_gemma_channel = bool(
        _GEMMA_CHANNEL_OPEN_PATTERN.search(code)
        and _GEMMA_CHANNEL_CLOSE_PATTERN.search(code)
    )
    has_recipient_channel = bool(_RECIPIENT_SELF_PATTERN.search(code))
    has_message_frame = bool(
        _FRAME_THINKING_PATTERN.search(code)
        and _FRAME_END_PATTERN.search(code)
    )
    supports_enable_thinking = bool(_ENABLE_THINKING_PATTERN.search(code))
    prefills_thinking = bool(
        has_angle_thinking and _PREFILL_THINK_PATTERN.search(code)
    )
    reads_reasoning_content = bool(_REASONING_CONTENT_PATTERN.search(code))

    supports_system_media = False
    if template:
        from heylook_llm.chat_template_files import (
            block_system_content_warning,
            template_supports_system_media,
        )
        supports_system_media = template_supports_system_media(template)
        if log_owner is not None:
            block_warn = block_system_content_warning(template)
            if block_warn:
                logging.warning(
                    "chat template for %s (source=%s): %s",
                    log_owner, template_source, block_warn,
                )

    return ModelTemplateInfo(
        chat_template=template,
        special_tokens=special_tokens,
        added_tokens=added_tokens,
        template_source=template_source,
        has_harmony_structure=has_harmony,
        has_thinking_markers=has_thinking,
        thinking_open_tag=thinking_open_tag,
        thinking_close_tag=thinking_close_tag,
        has_gemma_channel_structure=has_gemma_channel,
        has_recipient_channel_structure=has_recipient_channel,
        has_message_frame_structure=has_message_frame,
        supports_enable_thinking=supports_enable_thinking,
        prefills_thinking=prefills_thinking,
        reads_reasoning_content=reads_reasoning_content,
        supports_system_media=supports_system_media,
    )


def sync_template_info_body(
    info: ModelTemplateInfo, loaded_body: Optional[str]
) -> ModelTemplateInfo:
    """Re-derive body-dependent flags when the live holder carries a different body."""
    if not loaded_body or loaded_body == info.chat_template:
        return info
    return template_info_from_body(
        loaded_body,
        template_source=info.template_source,
        special_tokens=info.special_tokens,
        added_tokens=info.added_tokens,
    )


def cached_template_info(model_dir: Path, source: Optional[str] = None) -> "ModelTemplateInfo":
    """read_template_info, parsed once per state of its input files.

    For READ-ONLY reporters (the capability probes, the template view the
    engine contract reads), which otherwise parsed the same template several
    times per model on every cold listing. ModelTemplateInfo is frozen, so
    sharing it is safe. Model load keeps calling read_template_info directly.
    """
    model_dir = Path(model_dir)
    return _cached_template_info(str(model_dir), source, _input_stamp(model_dir, source))


def read_template_info(
    model_dir: Path, source: Optional[str]
) -> ModelTemplateInfo:
    """Read ``chat_template`` + ``added_tokens_decoder`` from the model dir.

    ``source`` values (from ``MLXModelConfig.chat_template_source``):
      - ``None`` / ``"auto"``: prefer ``chat_template.jinja`` if present,
        fall back to the embedded template, then to ``chat_template.json``
        (the processor-side convention some VLM conversions use).
      - ``"jinja"``: force-load ``chat_template.jinja``.
      - ``"tokenizer_config"``: force the embedded template.
      - absolute path to a ``.jinja`` file: load that file.

    Never raises -- malformed configs log warnings and fall back to empty
    strings, so model load survives a broken config file.
    """
    model_dir = Path(model_dir)
    # Parse each tokenizer file ONCE; both readers below consume the parsed
    # dicts (tokenizer.json can be multi-MB -- don't read it twice).
    tokenizer_json = _read_json(model_dir / "tokenizer.json")
    tokenizer_config = _read_json(model_dir / "tokenizer_config.json")
    special_tokens = _read_special_tokens(model_dir, tokenizer_json, tokenizer_config)
    added_tokens = _read_special_tokens(model_dir, tokenizer_json, tokenizer_config,
                                        special_only=False)
    eos_tokens = _read_eos_tokens(model_dir, tokenizer_json, tokenizer_config)
    template, template_source = _read_template(model_dir, source)

    from heylook_llm.embedding_models import EMBEDDING_GEMMA2

    cfg_json = _read_json(model_dir / "config.json")
    is_embedding = isinstance(cfg_json, dict) and cfg_json.get("model_type") == EMBEDDING_GEMMA2["mlx"]

    # Robustness: reject a template that renders none of the model's OWN stop
    # tokens (it would run away). Walk the remaining file sources for a valid one;
    # if none, install NOTHING (empty template -> install_chat_template no-ops ->
    # the loader's built-in template stands) rather than force-install a broken file.
    # Embedding checkpoints format inputs via chat_template and never generate
    # autoregressive stop tokens, so skip this check for them.
    if template and not is_embedding and not _template_can_stop(template, eos_tokens):
        logging.warning(
            "chat template for %s (source=%s) renders none of the model's stop "
            "tokens %s -- it would generate until the max_tokens cap. Trying other sources.",
            model_dir.name, template_source, sorted(eos_tokens),
        )
        rejected = template_source
        template, template_source = "", "none(stopless)"
        # DERIVED from the ladder, never a hand-written subset. This list used
        # to be (TOKENIZER_CONFIG, CHAT_TEMPLATE_JSON), which was correct only
        # while JINJA was the TOP auto rung -- omitting the winner was the
        # point. v2.0.22 put HEYLOOK_OVERRIDE above it and thereby made the
        # omission a bug: a stop-less override sent the model past the
        # perfectly good vendor jinja sitting in the same directory and
        # installed NOTHING. Skipping the source that just failed, rather than
        # naming the survivors, cannot rot the same way when a rung is added.
        for alt in _AUTO_LADDER:
            if alt == rejected:
                continue
            alt_body, alt_source = _read_template(model_dir, alt)
            if alt_body and _template_can_stop(alt_body, eos_tokens):
                template, template_source = alt_body, alt_source
                break
        if not template:
            logging.warning(
                "No file chat template with a stop token for %s -- installing none; "
                "the loader's built-in template will be used. Fix chat_template.jinja "
                "or set chat_template_source in heylook.toml.", model_dir.name,
            )

    return template_info_from_body(
        template,
        template_source=template_source,
        special_tokens=special_tokens,
        added_tokens=added_tokens,
        log_owner=model_dir.name,
    )


def _read_template(model_dir: Path, source: Optional[str]) -> tuple[str, str]:
    """Return ``(template_body, source_label)``."""
    normalized = (source or "").strip().lower() or AUTO

    jinja_path = model_dir / SOURCE_FILES[JINJA]
    config_path = model_dir / SOURCE_FILES[TOKENIZER_CONFIG]

    # Readable by NAME as well as by winning the auto ladder, so the stop-less
    # fallback can try it like any other rung. Not reachable from heylook.toml:
    # `is_explicit_source` treats any non-auto string as explicit, but the
    # config field is documented as auto/jinja/tokenizer_config/
    # chat_template_json/path -- this spelling exists for the fallback loop.
    if normalized == HEYLOOK_OVERRIDE:
        body = _read_file(model_dir / SOURCE_FILES[HEYLOOK_OVERRIDE])
        return (body, HEYLOOK_OVERRIDE) if body is not None else ("", HEYLOOK_OVERRIDE)

    if normalized == JINJA:
        body = _read_file(jinja_path)
        if body is not None:
            return body, JINJA
        logging.warning(
            "chat_template_source='jinja' requested but %s missing; "
            "falling back to auto", jinja_path,
        )
        normalized = AUTO

    if normalized == TOKENIZER_CONFIG:
        body = _read_embedded_template(config_path)
        if body is not None:
            return body, TOKENIZER_CONFIG
        logging.warning(
            "chat_template_source='tokenizer_config' but %s lacks a "
            "chat_template field; falling back to auto", config_path,
        )
        normalized = AUTO

    if normalized == CHAT_TEMPLATE_JSON:
        body = _read_embedded_template(model_dir / SOURCE_FILES[CHAT_TEMPLATE_JSON])
        if body is not None:
            return body, CHAT_TEMPLATE_JSON
        logging.warning(
            "chat_template_source='chat_template_json' but %s has no usable "
            "chat_template.json; falling back to auto", model_dir,
        )
        normalized = AUTO

    # Absolute path override.
    if source and normalized not in (AUTO, JINJA, TOKENIZER_CONFIG):
        candidate = Path(source)
        if candidate.is_absolute() and candidate.is_file():
            body = _read_file(candidate)
            if body is not None:
                return body, str(candidate)
        logging.warning(
            "chat_template_source=%r not recognized; falling back to auto",
            source,
        )

    # Auto: the operator's own override wins over everything the vendor
    # shipped. Deliberately only on the AUTO path -- an explicit `jinja` /
    # `tokenizer_config` / absolute-path source is someone naming a specific
    # file, and silently serving a different one would be the exact failure
    # this ladder exists to prevent.
    body = _read_file(model_dir / HEYLOOK_TEMPLATE_FILENAME)
    if body is not None:
        return body, HEYLOOK_OVERRIDE

    # Then jinja wins over the embedded template when both are present.
    body = _read_file(jinja_path)
    if body is not None:
        return body, JINJA
    body = _read_embedded_template(config_path)
    if body is not None:
        return body, TOKENIZER_CONFIG
    # Last resort: processor-side chat_template.json. The tokenizer never
    # loads this file, so a model shipping ONLY it would otherwise render
    # template-less at the tokenizer level.
    body = _read_embedded_template(model_dir / "chat_template.json")
    if body is not None:
        return body, CHAT_TEMPLATE_JSON

    # Native Mistral 5 (Tekken v15) snapshots ship params.json + tekken.json
    # without a separate chat_template.jinja.
    if (model_dir / "tekken.json").is_file() and (model_dir / "params.json").is_file():
        from heylook_llm.modality_detect import is_mistral5_params

        params_data = _read_json(model_dir / "params.json")
        if is_mistral5_params(params_data):
            from heylook_llm.models.mistral5.template import MISTRAL5_CHAT_TEMPLATE

            return MISTRAL5_CHAT_TEMPLATE, "mistral5_tekken"
    return "", AUTO


def is_explicit_source(source: Optional[str]) -> bool:
    """True when ``chat_template_source`` names an explicit template choice.

    ``None``/empty/``"auto"`` are NOT explicit: auto means fill-only-when-
    missing, never force-install (a force with auto's resolution could clobber
    a natively-loaded dict of named templates).
    """
    if not source:
        return False
    return source.strip().lower() not in ("", AUTO)


def missing_template_error(tokenizer, model_id: Optional[str] = None) -> Optional[ValueError]:
    """Return an actionable error if the tokenizer truly has no chat template,
    else None.

    Call from an ``except ValueError`` around ``apply_chat_template`` --
    transformers raises a raw ValueError there whose message would otherwise
    surface verbatim as the HTTP error detail. The decision is made from
    tokenizer STATE, not by matching upstream error prose (version-fragile).
    """
    if getattr(tokenizer, "chat_template", None):
        return None
    who = f"Model '{model_id}'" if model_id else "This model"
    return ValueError(
        f"{who} has no chat template: none of chat_template.jinja, a "
        f"tokenizer_config.json 'chat_template' field, or chat_template.json "
        f"loaded from the model folder. Add one of those files or set "
        f"chat_template_source in heylook.toml."
    )


def should_force_install(info: ModelTemplateInfo, source: Optional[str]) -> bool:
    """Whether the resolved template must OVERWRITE what the loader installed.

    Two cases, one rule: an explicit ``chat_template_source`` (the registry
    entry is authoritative) and the operator's own override file (the whole
    point of writing it). Kept here rather than at the call site so the
    provider cannot drift from the ladder that produced ``info``.
    """
    return is_explicit_source(source) or info.template_source == HEYLOOK_OVERRIDE


def install_chat_template(tokenizer, info: ModelTemplateInfo, *, force: bool,
                          processor=None) -> bool:
    """Attach the resolved template to a live tokenizer, plus the PROCESSOR.

    ``force=True`` (explicit ``chat_template_source``, or our own override
    file): always overwrite -- the registry entry is authoritative.
    ``force=False`` (auto): only fill in a MISSING tokenizer template.
    Covers models whose template lives somewhere AutoTokenizer doesn't look
    (e.g. only ``chat_template.json``) without stomping on what transformers
    loaded natively.

    THE PROCESSOR IS A TARGET BECAUSE THE VISION PATH READS IT FIRST.
    mlx-vlm's ``get_chat_template`` picks its template holder in order --
    ``processor`` when ``processor.chat_template`` is set, only then
    ``processor.tokenizer`` -- and transformers populates
    ``processor.chat_template`` from a ``chat_template.json`` in the model dir
    ("a legacy file used by the processor class", processing_utils). Two of
    the VL dirs here ship one. Installing on the tokenizer alone therefore
    lands on the object the VISION render does not consult: the override is
    read, installed, reported successful, and silently not used -- and every
    text-model check still passes. Targeting both is what makes one mechanism
    cover both MLX paths instead of needing a second one.

    Under auto, the tokenizer only gets a MISSING template ("never stomp what
    the loader chose"), and the processor is left alone -- a VLM whose
    processor holds the vendor template while its tokenizer holds none is the
    shape auto must not rewrite -- with ONE exception: a ``chat_template.jinja``
    winner goes onto a processor holding a different body, because that body
    is the lower-ranked legacy ``chat_template.json`` (owner rule: the jinja
    first). See ``_jinja_outranks_processor`` for the media guard.

    Returns True if a template was installed. Never raises.
    """
    if tokenizer is None or not info.chat_template:
        return False
    candidates = []
    if force or not getattr(tokenizer, "chat_template", None):
        candidates.append(tokenizer)
    if force or _jinja_outranks_processor(info, processor):
        candidates.append(processor)
    if not candidates:
        return False
    targets: list = []
    for candidate in candidates:
        if candidate is None:
            continue
        # identity, not equality: tokenizers define __eq__ in surprising ways
        if any(candidate is seen for seen in targets):
            continue
        targets.append(candidate)
    installed = False
    for target in targets:
        try:
            target.chat_template = info.chat_template
            installed = True
        except (AttributeError, TypeError) as exc:
            logging.debug("could not install chat_template on %r: %s", type(target), exc)
    return installed


def _jinja_outranks_processor(info: ModelTemplateInfo, processor) -> bool:
    """Whether auto must put the ladder's winner on the PROCESSOR too.

    transformers fills ``processor.chat_template`` from a legacy
    ``chat_template.json``, while the ladder (owner rule: the jinja file
    first) ranks ``chat_template.jinja`` above it. Left alone, a vision folder
    whose two copies differ renders its images with the .json body while
    thinking controls, the preview and ``stale`` all read the jinja -- and a
    reload can never clear that ``stale`` (TODO, v2.0.139 review).

    Only for a JINJA winner: a tokenizer_config.json template is often the
    text-only one beside a processor template that handles images, and
    installing it would cost the model its images. Refused the same way when
    the jinja itself has no media handling and the processor's copy does --
    the gguf ladder's guard (LlamaServerProvider._template_handles_media).
    """
    held = getattr(processor, "chat_template", None) if processor is not None else None
    if not held or info.template_source != JINJA or held == info.chat_template:
        return False
    from ...chat_template_files import template_handles_media
    if (template_handles_media(held)
            and not template_handles_media(info.chat_template)):
        logging.warning(
            "template: chat_template.jinja has no media handling and the "
            "processor's chat_template.json does; keeping the processor's for "
            "the vision path")
        return False
    return True


def _read_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    try:
        return path.read_text()
    except OSError as exc:
        logging.warning("template_info: cannot read %s: %s", path, exc)
        return None


def _read_embedded_template(config_path: Path) -> Optional[str]:
    data = _read_json(config_path)
    if not isinstance(data, dict):
        return None
    template = data.get("chat_template")
    if isinstance(template, str) and template:
        return template
    return None


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("template_info: cannot parse %s: %s", path, exc)
        return None


def _read_eos_tokens(model_dir: Path, tokenizer_json=None, tokenizer_config=None) -> frozenset[str]:
    """The model's OWN declared stop tokens as strings -- NOT hardcoded.

    Unions ``eos_token`` (string) and every id in ``eos_token_id`` (from
    ``tokenizer_config.json`` and ``generation_config.json``, either of which may
    be a scalar or a list), resolving ids to strings via ``added_tokens_decoder``.
    This is what generation actually stops on, straight from the model's files, so
    a template is validated against the model's real stop set rather than a guess.
    Empty when we can't determine them (callers then don't reject -- see
    ``_template_can_stop``).
    """
    tcfg = tokenizer_config if tokenizer_config is not None else _read_json(model_dir / "tokenizer_config.json")
    gcfg = _read_json(model_dir / "generation_config.json")
    tcfg = tcfg if isinstance(tcfg, dict) else {}
    gcfg = gcfg if isinstance(gcfg, dict) else {}

    out: set[str] = set()

    def _tok_str(v) -> Optional[str]:
        if isinstance(v, str):
            return v
        if isinstance(v, dict) and isinstance(v.get("content"), str):
            return v["content"]
        return None

    eos_str = _tok_str(tcfg.get("eos_token"))
    if eos_str:
        out.add(eos_str)

    # id -> string map from BOTH tokenizer files (same dual-source rule as
    # _read_special_tokens: gemma-4-style fast tokenizers have no
    # added_tokens_decoder in tokenizer_config.json at all -- their eos ids,
    # incl. the <turn|> turn terminator, resolve only via tokenizer.json).
    id_to_str: dict[str, str] = {}
    decoder = tcfg.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        for tid, spec in decoder.items():
            s = _tok_str(spec)
            if s:
                id_to_str[str(tid)] = s
    if tokenizer_json is None:
        tokenizer_json = _read_json(model_dir / "tokenizer.json")
    if isinstance(tokenizer_json, dict):
        for spec in tokenizer_json.get("added_tokens") or []:
            if isinstance(spec, dict) and isinstance(spec.get("content"), str) and "id" in spec:
                id_to_str.setdefault(str(spec["id"]), spec["content"])

    for src in (tcfg.get("eos_token_id"), gcfg.get("eos_token_id")):
        ids = src if isinstance(src, list) else ([src] if src is not None else [])
        for i in ids:
            s = id_to_str.get(str(i))
            if s:
                out.add(s)

    if not out and (model_dir / "tekken.json").is_file():
        tekken = _read_json(model_dir / "tekken.json")
        if isinstance(tekken, dict):
            for entry in tekken.get("special_tokens") or ():
                if isinstance(entry, dict) and entry.get("token_str") == "</s>":
                    out.add("</s>")
                    break

    return frozenset(out)


def _read_special_tokens(model_dir: Path, tokenizer_json=None, tokenizer_config=None,
                         *, special_only: bool = True) -> frozenset[str]:
    """Union the special-token sets from both tokenizer files.

    - ``tokenizer.json`` (the fast-tokenizer's own state) has an
      ``added_tokens`` array -- authoritative for fast tokenizers.
    - ``tokenizer_config.json`` has ``added_tokens_decoder`` -- some
      models list specials only here, some list them in both.

    Only tokens with ``"special": true`` count, unless ``special_only`` is
    False (every added token: the markers a preview highlights). We never
    hardcode which tokens the model considers special -- the files are the
    source of truth.
    """
    specials: set[str] = set()

    # tokenizer.json's added_tokens array
    tok_json = tokenizer_json if tokenizer_json is not None else _read_json(model_dir / "tokenizer.json")
    if isinstance(tok_json, dict):
        added = tok_json.get("added_tokens")
        if isinstance(added, list):
            for entry in added:
                if not isinstance(entry, dict):
                    continue
                if special_only and not entry.get("special", False):
                    continue
                content = entry.get("content")
                if isinstance(content, str) and content:
                    specials.add(content)

    # tokenizer_config.json's added_tokens_decoder (id-keyed dict)
    config = tokenizer_config if tokenizer_config is not None else _read_json(model_dir / "tokenizer_config.json")
    if isinstance(config, dict):
        decoder = config.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for entry in decoder.values():
                if not isinstance(entry, dict):
                    continue
                if special_only and not entry.get("special", False):
                    continue
                content = entry.get("content")
                if isinstance(content, str) and content:
                    specials.add(content)

    # tekken.json (native Mistral Tekken v11/v15 special tokens)
    if not specials and (model_dir / "tekken.json").is_file():
        tekken = _read_json(model_dir / "tekken.json")
        if isinstance(tekken, dict):
            for entry in tekken.get("special_tokens") or ():
                if not isinstance(entry, dict):
                    continue
                token_str = entry.get("token_str")
                if isinstance(token_str, str) and token_str:
                    specials.add(token_str)

    return frozenset(specials)
