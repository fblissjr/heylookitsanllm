"""Reading and writing the operator's chat-template override.

The override is ONE file, ``chat_template.heylook.jinja``, sitting in the
model's own folder, discovered at load by the same ladders that already find a
publisher's sidecar. Deliberately NOT a heylook.toml value: nothing here writes
config, so there is no path to materialize a discovered entry, nothing can
drift between a stored path and a file, and revert is deleting one file.

WHY A DISTINCT FILENAME, not the vendor's ``chat_template.jinja``: on MLX that
file is usually the ONLY copy of the model's template (measured 2026-09-08
across the model dirs here: none carried an embedded ``tokenizer_config``
template, and all but one had ``chat_template.jinja`` as the sole source), so
editing it in place destroys the original with nothing to fall back to. On
gguf the embedded header template is an immutable original, so a sidecar there
is additive -- but one filename for both engines beats a rule that changes
meaning per engine. It also survives a re-download: huggingface_hub prunes
nothing, so a file outside the repo manifest is left alone while
``chat_template.jinja`` is refreshed.

WHAT THIS MODULE DOES NOT DO: resolve the ladder itself. Both engines already
have one, and each is called here rather than re-implemented -- a preview that
walks its own ladder agrees on the day it is written and silently diverges
after, which is the failure this repo keeps naming.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .providers.common.template_info import (
    HEYLOOK_TEMPLATE_FILENAME,
    HEYLOOK_OVERRIDE,
    is_explicit_source,
    cached_template_info,
)

logger = logging.getLogger(__name__)

class TemplateWriteRefused(ValueError):
    """A template was rejected before anything touched disk."""


@dataclass(frozen=True)
class TemplateView:
    """What is in force for one model, and whether an edit would reach it."""

    model_id: str
    provider: str
    template: Optional[str] = None
    origin: str = "unknown"
    override_present: bool = False
    override_path: Optional[str] = None
    writable: bool = False
    # Set when the override exists (or would be written) but the resolved
    # template did NOT come from it. An editor whose writes go nowhere is
    # worse than no editor, so this is a first-class field rather than a note.
    inert_reason: Optional[str] = None
    # The override file's OWN body, independent of whether it won. `template`
    # is what the model will RENDER with; this is what the editor must show,
    # and they differ exactly when an override exists but lost the ladder.
    # Painting the winner's body into the editor made the operator's own file
    # unreadable from the surface that wrote it -- a rejected template showed
    # as an empty box with Save disabled and no way to repair it.
    override_template: Optional[str] = None
    # True when the model is RESIDENT and rendering with something other than
    # what is on disk now -- i.e. someone edited the template since it loaded.
    # None when the model is not loaded, which is not the same as False and
    # must not be rendered as "up to date".
    stale: Optional[bool] = None
    notes: list[str] = field(default_factory=list)


def model_directory(model_path: str) -> Optional[Path]:
    """The folder a model's template files live in, or None.

    Derived from what is ON DISK rather than from the provider name, because
    the engines differ in what ``model_path`` MEANS -- gguf names a FILE (the
    .gguf, whose shards all live in one directory), MLX names a DIRECTORY (the
    HF snapshot) -- while wanting the identical thing done. A path that
    resolves to neither is a broken entry on either engine, and None says so
    once instead of twice.
    """
    if not model_path:
        return None
    try:
        p = Path(model_path).expanduser()
        if p.is_dir():
            return p
        if p.is_file():
            return p.parent
    except (OSError, ValueError):
        return None
    return None


def override_path(model_path: str) -> Optional[Path]:
    """Where this model's override lives, whether or not it exists yet."""
    directory = model_directory(model_path)
    return None if directory is None else directory / HEYLOOK_TEMPLATE_FILENAME


def view(model_id: str, provider: str, config: dict,
         loaded_template: Optional[str] = None) -> TemplateView:
    """Resolve what this model's template is and where it came from.

    Reads files only -- never loads a model and never talks to a running one,
    so it answers for models that are not resident. That is the point: the
    thing you most want to see before loading a model is the prompt format it
    will load with.
    """
    model_path = str(config.get("model_path") or "")
    path = override_path(model_path)
    present = bool(path and path.is_file())
    directory = model_directory(model_path)
    writable = _is_writable(directory)

    if provider == "gguf":
        template, origin, inert = _gguf_view(model_id, config, present)
    else:
        template, origin, inert = _mlx_view(config, present)

    # Read straight off disk rather than from the ladder: the ladder answers
    # "what wins", and when the override lost, its body is precisely what the
    # ladder did not return.
    override_body = _read(path) if (path and present) else None

    notes: list[str] = []
    if directory is None:
        notes.append(
            "model_path does not resolve to a file or directory, so there is "
            "nowhere to write an override."
        )
    elif not writable:
        notes.append(f"{directory} is not writable, so an override cannot be saved.")
    block_warn = block_system_content_warning(template)
    if block_warn:
        notes.append(block_warn)

    return TemplateView(
        model_id=model_id, provider=provider,
        template=template, origin=origin,
        override_present=present,
        override_path=str(path) if path else None,
        writable=writable,
        inert_reason=inert,
        override_template=override_body,
        stale=None if loaded_template is None else loaded_template != template,
        notes=notes,
    )


def _gguf_view(model_id: str, config: dict,
               present: bool) -> tuple[Optional[str], str, Optional[str]]:
    """Resolve through the gguf provider's OWN ladder, then read the winner."""
    from .providers.llama_server_provider import LlamaServerProvider

    resolved, origin = LlamaServerProvider.resolve_chat_template(
        config, model_id, log=False)
    if resolved:
        body = _read(Path(resolved))
    else:
        # No file won, so the template is the one baked into the GGUF header.
        from . import gguf_metadata
        body = gguf_metadata.chat_template(Path(str(config.get("model_path") or "")))

    inert = None
    if present and origin != HEYLOOK_OVERRIDE:
        if config.get("chat_template_path"):
            # VERIFIED cause: the field is right there in the config.
            inert = (
                "chat_template_path names an explicit file, which outranks the "
                "override. Clear that field for edits here to take effect."
            )
        else:
            # NOT verified, so NOT asserted. The earlier version named the
            # media guard here by elimination and was confidently wrong
            # whenever an override lost for any third reason -- a model_path
            # naming a directory, for instance, makes the sidecar probe return
            # None with the media guard never having run. State what is known
            # (it lost, and to what) and point at the log for why.
            inert = (
                f"The override is on disk but not in force -- the model "
                f"resolves to its {origin} template instead. The load log "
                f"names the reason; a template with no media markers is "
                f"refused on a model served with a projector."
            )
    return body, origin, inert


def _mlx_view(config: dict, present: bool) -> tuple[Optional[str], str, Optional[str]]:
    """Resolve through template_info's ladder -- the one load() walks."""
    directory = model_directory(str(config.get("model_path") or ""))
    if directory is None:
        return None, "unresolvable model_path", None

    source = config.get("chat_template_source")
    info = cached_template_info(directory, source)
    origin = info.template_source or "unknown"

    inert = None
    if present and origin != HEYLOOK_OVERRIDE:
        if is_explicit_source(source):
            inert = (
                f"chat_template_source is set to {source!r}, which outranks the "
                "override. Clear it for edits here to take effect."
            )
        else:
            # Same rule as gguf: report what is KNOWN, name the likely cause
            # without asserting it. `none(stopless)` is the one origin that
            # does state its own cause, so it gets the specific message.
            if origin.startswith("none("):
                inert = (
                    "The override renders none of the model's stop tokens, so "
                    "it was refused -- it would generate to the token cap. No "
                    "file template was usable; the loader's built-in one stands."
                )
            else:
                inert = (
                    f"The override is on disk but not in force -- the model "
                    f"resolves to its {origin} template instead. The load log "
                    f"names the reason."
                )
    return (info.chat_template or None), origin, inert


def _download_record(path: Path) -> Optional[tuple[str, str]]:
    """(commit, etag) from huggingface_hub's per-file download record
    (``<dir>/.cache/huggingface/download/<name>.metadata``: commit, etag,
    timestamp, one per line), or None when the file has no record."""
    meta = path.parent / ".cache" / "huggingface" / "download" / f"{path.name}.metadata"
    try:
        lines = meta.read_text().splitlines()
    except OSError:
        return None
    return (lines[0].strip(), lines[1].strip()) if len(lines) >= 2 else None


def _file_provenance(path: Path) -> tuple[str, Optional[str]]:
    """Where a template file came from: ("downloaded", commit) when its bytes
    still hash to the download record's etag (a small file's etag is its git
    blob SHA-1), ("modified since download", commit) when they do not, and
    ("no download record", None) otherwise -- which is what a hand-placed
    file looks like, but also a model fetched some other way."""
    import hashlib

    record = _download_record(path)
    if record is None:
        return "no download record", None
    commit, etag = record
    try:
        data = path.read_bytes()
    except OSError:
        return "no download record", None
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return ("downloaded" if blob == etag.strip('"') else "modified since download"), commit


_LEADING_COMMENT_RE = re.compile(r"^\s*\{#[-+]?(.*?)[-+]?#\}", re.S)
_VARIANT_HEADER_PREFIX_RE = re.compile(r"^(?:Template:\s*|[^:\n]{2,48}--\s*\d+:\s*)")


def template_summary(body: Optional[str]) -> Optional[str]:
    """Extract a concise one-line summary from a leading Jinja comment, if present."""
    if not body:
        return None
    m = _LEADING_COMMENT_RE.match(body)
    if not m:
        return None
    for raw_line in m.group(1).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _VARIANT_HEADER_PREFIX_RE.sub("", line).strip()
        if not line:
            continue
        return line if len(line) <= 160 else (line[:157].rstrip() + "...")
    return None


def template_sources(model_id: str, provider: str, config: dict,
                     in_force: Optional[str]) -> list[dict]:
    """EVERY copy of the chat template present for a model (plan W3), in
    ladder order, each with where it came from, a hash, whether it is the one
    in force, and the prefix-stability lint. The body rides along so an
    editor can start an override from any of them.

    Only copies that exist are listed. `in_force` marks the first copy whose
    body equals what the ladder resolved, which is the one a load uses."""
    import hashlib

    directory = model_directory(str(config.get("model_path") or ""))
    entries: list[tuple[str, Optional[Path], Optional[str], Optional[str]]] = []

    def file_entry(label: str, path: Optional[Path], body: Optional[str] = None):
        if path is not None and path.is_file():
            entries.append((label, path, body if body is not None else _read(path), None))

    if provider == "gguf":
        explicit = config.get("chat_template_path")
        file_entry("explicit path", Path(explicit).expanduser() if explicit else None)
        if directory is not None:
            file_entry("heylook override", directory / HEYLOOK_TEMPLATE_FILENAME)
            file_entry("chat_template.jinja beside the .gguf", directory / "chat_template.jinja")
        from . import gguf_metadata
        embedded = gguf_metadata.chat_template(Path(str(config.get("model_path") or "")))
        if embedded:
            entries.append(("embedded in the GGUF", None, embedded, "embedded"))
    else:
        from .providers.common.template_info import SOURCE_FILES, _read_embedded_template
        source = config.get("chat_template_source")
        if is_explicit_source(source) and ("/" in str(source) or str(source).startswith("~")):
            file_entry("explicit path", Path(str(source)).expanduser())
        if directory is not None:
            for label, name in SOURCE_FILES.items():
                path = directory / name
                if name.endswith(".json"):
                    body = _read_embedded_template(path) if path.is_file() else None
                    if body:
                        entries.append((f"{name} (its chat_template)", path, body, None))
                else:
                    file_entry("heylook override" if label == HEYLOOK_OVERRIDE else name, path)

    # Named variants do not participate in the load ladder; append them after
    # ladder entries so `in_force` is always claimed by the real winning rung.
    from .data.chat_templates import (
        family_for_model,
        list_bundled_variants,
        local_variant_paths,
    )

    for name, path in local_variant_paths(directory):
        entries.append((f"variant: {name}", path, _read(path), "heylook variant"))

    family_hint = in_force or (entries[0][2] if entries else None)
    family = family_for_model(
        directory,
        provider=provider,
        template_body=family_hint,
        model_path=str(config.get("model_path") or ""),
    )
    if family:
        for name, path in list_bundled_variants(family):
            entries.append((f"library: {family}/{name}", path, _read(path), "bundled variant"))

    out, claimed = [], False
    for label, path, body, fixed in entries:
        if not body:
            continue
        if fixed:
            provenance, commit = fixed, None
        elif label == "heylook override":
            provenance, commit = "heylook override", None
        elif label == "explicit path":
            provenance, commit = "explicit path", None
        else:
            provenance, commit = _file_provenance(path)
        is_in_force = not claimed and in_force is not None and body == in_force
        claimed = claimed or is_in_force
        stable, note = prefix_stability(body)
        replay, replay_note = thinking_replay_stability(body)
        from .thinking_controls import detect
        out.append({
            "source": label, "file": path.name if path else None,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "in_force": is_in_force, "provenance": provenance, "download_commit": commit,
            "prefix_stable": stable, "prefix_note": note,
            "replay_stable": replay, "replay_note": replay_note,
            # What this copy would offer if it were the one in force, so a
            # jinja that wins and an embedded template that loses can be
            # compared level for level.
            "thinking": detect(body), "summary": template_summary(body), "template": body,
        })
    return out


def write_override(model_path: str, body: str, *, provider: str,
                   config: dict) -> "tuple[Path, list[str]]":
    """Validate ``body``, then write it as this model's override.

    Returns the path written and the conversation shapes the template REFUSES,
    for the caller to disclose. A refused shape is not an error -- see
    ``validate`` -- but it is what the operator needs to know before the
    model's next load.

    Validation happens BEFORE anything touches disk. This is the one place a
    bad write bricks a model: llama-server turns a raised jinja exception into
    a 500, so an unparseable template makes every request to that model fail
    with nothing naming the cause.
    """
    path = override_path(model_path)
    if path is None:
        raise TemplateWriteRefused(
            f"model_path {model_path!r} does not resolve to a file or "
            "directory, so there is nowhere to write an override."
        )
    if not body or not body.strip():
        raise TemplateWriteRefused(
            "Refusing to write an empty template. To go back to the model's "
            "own template, delete the override instead."
        )
    # The shapes this template refuses. NOT grounds to refuse the write --
    # a template legitimately declining a shape is normal -- but the caller
    # must be able to say so, or the operator learns about it from a 500.
    refused_shapes = validate(body, provider=provider, config=config)
    from heylook_llm.model_registry import refuse_if_readonly

    refuse_if_readonly(path.name)
    # ATOMIC: write a temp file beside it, then rename. A plain write_text
    # truncates and then fills, so a load racing the write can read a
    # zero-length or half-written template -- on gguf that is a jinja parse
    # error inside llama-server, i.e. a 500 on every request with nothing
    # naming the cause. That is the exact bricking validate() exists to
    # prevent, and doing the write non-atomically would reintroduce it below
    # the guard. os.replace is atomic within a filesystem, which a sibling
    # temp file guarantees.
    tmp_path: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise TemplateWriteRefused(f"could not write {path}: {exc}") from exc
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    logger.info("[template] wrote chat template override %s", path)
    if refused_shapes:
        logger.warning(
            "[template] the override written to %s refuses these conversation "
            "shapes: %s. That is legal, but a shape the server actually sends "
            "will fail at generation rather than here.", path,
            "; ".join(refused_shapes))
    return path, refused_shapes


def remove_override(model_path: str) -> bool:
    """Delete the override. True if one was there.

    Revert is deleting our own file, never restoring a backup -- which is only
    safe because the vendor's template was never touched. See the module
    docstring for why the filenames differ.
    """
    path = override_path(model_path)
    if path is None or not path.is_file():
        return False
    from heylook_llm.model_registry import refuse_if_readonly

    refuse_if_readonly(path.name)
    try:
        path.unlink()
    except OSError as exc:
        raise TemplateWriteRefused(f"could not remove {path}: {exc}") from exc
    logger.info("[template] removed chat template override %s", path)
    return True


# Templates legitimately refuse a shape -- Qwen's official template raises on
# two leading system messages, several refuse a trailing assistant turn -- so a
# raise on ONE shape cannot mean the template is broken. But a template that
# raises on EVERY shape is broken, and passing it would brick the model at its
# next load, which is the outcome this function exists to prevent. So: refuse
# only when nothing renders.
#
# EVERY SHAPE IS TRIED, and that is the fix rather than the design. The loop
# used to stop at the first shape that rendered, which made every shape after
# the first a FALLBACK rather than a check -- and the plain user/assistant/user
# exchange is first. So a template that renders that and raises on any system
# message saved with a clean 200 and then failed at generation, since
# llama-server turns a raised jinja exception into a 500. That is not an exotic
# shape: `conversation_generate_api` prepends a system message whenever the
# document has a system prompt, which is the default in v3. The shapes below
# cover a system message, a trailing assistant turn (the continuation path) and
# two leading system messages (the case the publishers actually differ on).
_PROBE_SHAPES = (
    (
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "pong"},
        {"role": "user", "content": "ping"},
    ),
    (
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "ping"},
    ),
    (
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "pong"},
    ),
    (
        {"role": "system", "content": "be brief"},
        {"role": "system", "content": "and kind"},
        {"role": "user", "content": "ping"},
    ),
)


def _engine_environment():
    """A jinja2 environment that MIRRORS what the engines provide: chat
    templates routinely call ``raise_exception``, ``strftime_now`` and
    ``tojson``, which transformers and llama.cpp inject. A bare environment
    would reject most real templates as broken. None when jinja2 is missing."""
    try:
        import jinja2
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:  # pragma: no cover -- jinja2 ships with transformers
        return None

    def _raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    class _GenerationTag(jinja2.ext.Extension):
        """``{% generation %}...{% endgeneration %}`` renders its body.
        transformers registers the tag (its AssistantTracker marks the
        assistant span for training masks); templates that mark assistant
        turns with it (Inkling 2) do not compile without it."""
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _GenerationTag],
    )
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: ""
    env.filters["tojson"] = lambda value, **kw: "{}"
    return env


# One turn, then that turn answered and a new user turn. With a system
# message first (the default in chat) and, for a template that refuses one,
# without.
_STABILITY_OPENINGS = (
    ({"role": "system", "content": "be brief"}, {"role": "user", "content": "ping"}),
    ({"role": "user", "content": "ping"},),
)
_STABILITY_NEXT = ({"role": "assistant", "content": "pong"}, {"role": "user", "content": "again"})


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


@lru_cache(maxsize=64)
def block_system_content_warning(body: Optional[str]) -> Optional[str]:
    """Return a warning if rendering a block-form system message (`[{"type": "text", ...}]`)
    emits a Python dict repr (`{'type':`) into the prompt, else None.

    mlx-vlm wraps system prompts in block list form for VLM families (`LIST_WITH_*`);
    a template whose system branch expects a plain string (`{{ messages[0]['content'] | trim }}`)
    silently renders `[{'type': 'text', 'text': '...'}]` into the model's context.
    """
    env = _engine_environment()
    if env is None or not body:
        return None
    try:
        template = env.from_string(body)
        rendered = template.render(
            messages=[
                {"role": "system", "content": [{"type": "text", "text": "probe_sys_text"}]},
                {"role": "user", "content": [{"type": "text", "text": "ping"}]},
            ],
            add_generation_prompt=True,
            bos_token="",
            eos_token="",
            enable_thinking=False,
        )
    except Exception:
        return None
    if "{'type':" in rendered or '{"type":' in rendered:
        return (
            "Template renders block-form system content as a raw Python dict "
            "({'type': 'text', ...}) instead of extracting item['text']; on MLX "
            "vision models, system prompts will be fed to the model as dict literals."
        )
    return None


def _slice_between(rendered: str, start_marker: str, end_marker: str) -> Optional[str]:
    a = rendered.find(start_marker)
    if a < 0:
        return None
    b = rendered.find(end_marker, a + len(start_marker))
    if b < 0:
        return None
    return rendered[a + len(start_marker):b]


@lru_cache(maxsize=64)
def template_supports_system_media(body: Optional[str]) -> bool:
    """Whether ``body`` natively renders ``{"type": "image"}`` blocks inside a
    ``system`` message using the same media marker it emits for a ``user`` turn.

    Probed at runtime against the model's own Jinja rather than hardcoded by
    family. Comparing against the template's own user-turn image marker guards
    against false positives like templates that emit an extra separator space
    for unknown block types in ``system`` (e.g. Gemma 4) or raise on system
    images (e.g. Qwen3.5).
    """
    env = _engine_environment()
    if env is None or not body:
        return False
    try:
        template = env.from_string(body)
        render_kw = dict(
            add_generation_prompt=True,
            bos_token="",
            eos_token="",
            enable_thinking=False,
        )
        # Step 1: learn the template's own user-turn image placeholder.
        u_img = template.render(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "USR_A"},
                    {"type": "image"},
                    {"type": "text", "text": "USR_B"},
                ],
            }],
            **render_kw,
        )
        u_txt = template.render(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "USR_A"},
                    {"type": "text", "text": "USR_B"},
                ],
            }],
            **render_kw,
        )
        if "{'type':" in u_img or '{"type":' in u_img:
            return False
        u_img_mid = _slice_between(u_img, "USR_A", "USR_B")
        u_txt_mid = _slice_between(u_txt, "USR_A", "USR_B")
        if u_img_mid is None or u_txt_mid is None:
            return False
        user_marker = u_img_mid.strip()
        if not user_marker or user_marker == u_txt_mid.strip():
            return False

        # Step 2: verify the system turn emits that same marker in place
        # strictly before the user turn, with no raw dict repr leakage.
        s_img = template.render(
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "SYS_A"},
                        {"type": "image"},
                        {"type": "text", "text": "SYS_B"},
                    ],
                },
                {"role": "user", "content": "USR_M"},
            ],
            **render_kw,
        )
        s_txt = template.render(
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "SYS_A"},
                        {"type": "text", "text": "SYS_B"},
                    ],
                },
                {"role": "user", "content": "USR_M"},
            ],
            **render_kw,
        )
    except Exception:
        return False

    if "{'type':" in s_img or '{"type":' in s_img:
        return False
    a = s_img.find("SYS_A")
    b = s_img.find("SYS_B", a + 5) if a >= 0 else -1
    u = s_img.find("USR_M", b + 5) if b >= 0 else -1
    if a < 0 or b < 0 or u < 0:
        return False
    s_img_mid = s_img[a + 5:b]
    s_txt_mid = _slice_between(s_txt, "SYS_A", "SYS_B")
    if s_txt_mid is None:
        return False
    if not s_img_mid.strip() or s_img_mid.strip() == s_txt_mid.strip():
        return False
    return user_marker in s_img_mid



@lru_cache(maxsize=64)
def prefix_stability(body: Optional[str]) -> tuple[Optional[bool], str]:
    """Does the next turn's prompt extend this turn's, the way a prompt cache
    needs it to? (plan W3's prefix-stability lint.) ``(None, why)`` when it
    cannot be told.

    Renders turn 1 without and with the generation prompt, then turn 1
    answered plus a new user turn, with thinking off and on. Two things must
    hold, and the audit's defect broke both (a hand-placed Qwen3.8 template
    whose `{# #}` comments leaked newlines; every turn re-processed the
    previous reply and re-encoded its image):
    - the conversation BEFORE the generation prompt renders identically in
      the next turn (history is not rewritten);
    - the generation prompt shares its start -- at least the role header --
      with how the next turn renders the reply. A template that pre-fills an
      empty thought block (Qwen3.5, gemma-4 thinking off) keeps the header
      and drops the block; that is by design and the caches' checkpoints
      absorb it, so it passes.
    Rendered in the engine-mirroring environment, not by an engine itself.
    """
    env = _engine_environment()
    if env is None or not body:
        return None, "no template body to check"
    try:
        template = env.from_string(body)
    except Exception:
        return None, "the template does not compile"
    checked = False
    for opening in _STABILITY_OPENINGS:
        for thinking in (False, True):
            def render(messages, gen):
                return template.render(messages=[dict(m) for m in messages],
                                       add_generation_prompt=gen, bos_token="",
                                       eos_token="", enable_thinking=thinking)
            try:
                history = render(opening, False)
                turn = render(opening, True)
                following = render(opening + _STABILITY_NEXT, True)
            except Exception:
                continue
            checked = True
            state = "on" if thinking else "off"
            if not (turn.startswith(history) and following.startswith(history)):
                at = _common_prefix(turn, following)
                return False, (
                    f"with thinking {state}, the next turn renders the conversation "
                    f"before the reply differently ({turn[at:at + 24]!r} becomes "
                    f"{following[at:at + 24]!r}), so every turn re-processes it")
            generation = turn[len(history):]
            if generation and _common_prefix(generation, following[len(history):]) == 0:
                return False, (
                    f"with thinking {state}, the generation prompt "
                    f"({generation[:24]!r}) shares nothing with how the next turn "
                    f"renders the reply ({following[len(history):len(history) + 24]!r}), "
                    "so every turn re-processes the previous reply")
        if checked:
            break
    if not checked:
        return None, "the template raised on every conversation tried"
    return True, "each turn's prompt extends the previous one's"


# Thinking with and without a trailing newline: a template that adds or drops
# whitespace around replayed thinking breaks on one of the two.
_REPLAY_THOUGHTS = ("Plan: answer briefly.\nCheck the tone.",
                    "Plan: answer briefly.\nCheck the tone.\n")
_REPLAY_REPLY = "REPLY-TEXT"


@lru_cache(maxsize=64)
def thinking_replay_stability(body: Optional[str]) -> tuple[Optional[bool], str]:
    """With ``preserve_thinking`` on ("Prior turns' thinking: Include"), does
    earlier thinking come back byte for byte, so the next turn can reuse the
    cache? ``(None, why)`` when it cannot be told or the template never
    replays thinking.

    Renders a turn's generation prompt, then that turn answered with thinking
    and a reply. The part after the generation prompt stands in for what the
    model wrote; the server's own parser for this template splits the thinking
    back out, as it does before storing a reply, and the conversation is
    rendered again from that. Both renders must be identical. The Gemma 4
    defect this catches (v2.0.570): the template replayed thinking with an
    added newline before ``<channel|>`` that the parser keeps, so every
    Include turn re-read the previous turn's thinking. Separate from
    ``prefix_stability`` because it costs only Include turns, and a stock
    template that fails it is fine under its default.
    """
    from .providers.common.template_info import template_info_from_body
    from .reasoning_parser import parse_reasoning, select_reasoning_parser
    from .thinking_controls import detect

    env = _engine_environment()
    if env is None or not body:
        return None, "no template body to check"
    controls = detect(body)
    preserve = (controls or {}).get("preserve_thinking")
    if not preserve:
        return None, "the template never replays earlier thinking"
    if preserve.get("scope") != "all":
        # Stock Gemma 4: thinking comes back only on turns that called a tool,
        # whose round trip also runs the tool-call parser; not simulated here.
        return None, ("the template replays earlier thinking only on tool-call "
                      "turns, which this check does not simulate")
    try:
        template = env.from_string(body)
    except Exception:
        return None, "the template does not compile"
    info = template_info_from_body(body)

    def render(messages, gen):
        return template.render(messages=[dict(m) for m in messages],
                               add_generation_prompt=gen, bos_token="", eos_token="",
                               enable_thinking=True, preserve_thinking=True)

    def answered(opening, thought):
        return opening + ({"role": "assistant", "reasoning_content": thought,
                           "content": _REPLAY_REPLY}, {"role": "user", "content": "again"})

    checked = False
    for opening in _STABILITY_OPENINGS:
        for thought in _REPLAY_THOUGHTS:
            try:
                turn = render(opening, True)
                first = render(answered(opening, thought), True)
            except Exception:
                continue
            checked = True
            if not first.startswith(turn):
                at = _common_prefix(turn, first)
                return False, (
                    "with earlier thinking kept, the next turn renders the start of "
                    f"the reply ({first[at:at + 24]!r}) differently from the "
                    f"generation prompt ({turn[at:at + 24]!r}), so every turn "
                    "re-processes the previous reply")
            end = first.find(_REPLAY_REPLY, len(turn))
            if end < 0:
                return None, "the replayed reply is missing from the next turn"
            written = first[len(turn):end + len(_REPLAY_REPLY)]
            _content, parsed = parse_reasoning(
                written, select_reasoning_parser(info, thinking_enabled=True))
            if parsed is None:
                return False, (
                    "with earlier thinking kept, the server's parser finds no "
                    f"thinking in the replayed turn ({written[:40]!r})")
            try:
                second = render(answered(opening, parsed), True)
            except Exception:
                continue
            if second != first:
                at = _common_prefix(first, second)
                return False, (
                    f"replayed thinking does not survive a round trip: the parser "
                    f"keeps {parsed[-12:]!r} and the next turn renders "
                    f"{second[at:at + 24]!r} where the model wrote "
                    f"{first[at:at + 24]!r}, so with earlier thinking kept every "
                    "turn re-reads the previous turn's thinking")
        if checked:
            break
    if not checked:
        return None, "the template raised on every conversation tried"
    return True, "earlier thinking replays exactly as the model wrote it"


# Every method llama.cpp's own template engine (common/jinja) implements on any
# value type: the union of the per-type get_builtins() maps in
# common/jinja/value.cpp. llama-server renders with that engine, not jinja2, and
# `obj.name` resolves to a built-in of obj's type, so a template calling a
# Python method outside this set fails as a 500 -- and only on the input that
# reaches the call (an owner template's `.isalpha()`, 2026-11-19; sharp_edges
# "gguf chat template ladder"). Hand-copied from the build, table plus test, as
# the other build tables are: test_jinja_method_table_matches_the_build pins it.
LLAMA_JINJA_METHODS = frozenset({
    "abs", "append", "capitalize", "default", "dictsort", "endswith", "first",
    "float", "format", "get", "indent", "int", "isalnum", "items", "join", "keys",
    "last", "length", "list", "lower", "lstrip", "map", "max", "min", "pop",
    "reject", "rejectattr", "replace", "reverse", "rsplit", "rstrip", "safe",
    "select", "selectattr", "slice", "sort", "split", "startswith", "string",
    "strip", "sum", "title", "tojson", "truncate", "unique", "upper", "values",
    "wordcount",
})


@lru_cache(maxsize=64)
def llama_engine_gaps(body: Optional[str]) -> Optional[tuple[str, ...]]:
    """The method calls in ``body`` that llama-server's template engine cannot
    run, one entry per method (``.isalpha() at line 92``). Empty when there are
    none; None when the body does not parse here, so nothing can be said.

    Static on purpose: rendering only reaches the branches its inputs reach,
    which is how this class of bug hid -- the call sat inside a branch only a
    `/word` in the last user message enters. The union over value types is
    loose by design: a name the engine has on SOME type passes wherever it is
    called, so empty means "no call to a method the engine lacks outright",
    not "llama-server renders this". Filters and tests are not checked.
    """
    if not body:
        return ()
    env = _engine_environment()
    if env is None:
        return None
    from jinja2 import nodes
    try:
        tree = env.parse(body)
    except Exception:
        return None
    lines: dict[str, set[int]] = {}
    for call in tree.find_all(nodes.Call):
        if isinstance(call.node, nodes.Getattr) and call.node.attr not in LLAMA_JINJA_METHODS:
            lines.setdefault(call.node.attr, set()).add(call.lineno)
    return tuple(
        f".{name}() at line{'s' if len(at) > 1 else ''} {', '.join(map(str, sorted(at)))}"
        for name, at in sorted(lines.items()))


def validate(body: str, *, provider: str, config: dict) -> list[str]:
    """Raise TemplateWriteRefused unless ``body`` compiles AND renders.

    Returns the shapes this template REFUSES, as human-readable strings, for
    a caller to disclose. An empty list means it rendered every shape.

    Refusing some shapes is legal and not grounds to reject the write, but it
    is the single most useful thing to tell the operator: a template that
    raises on a system message saves cleanly and then makes every request from
    a document with a system prompt fail, since llama-server turns a raised
    jinja exception into a 500. Silence about that is what made the earlier
    version of this function feel safe while it was not.

    Compiling alone is not enough -- the errors that matter (an undefined
    variable, a bad filter, a call into something that is not there) only
    surface when the template is actually run over messages.

    The environment MIRRORS what the engines provide rather than being a bare
    jinja2 one: chat templates routinely call ``raise_exception``,
    ``strftime_now`` and ``tojson``, which transformers and llama.cpp inject.
    A bare environment would reject most real templates as broken, which is
    worse than no validation -- it would refuse valid work.
    """
    env = _engine_environment()
    if env is None:
        logger.warning("[template] jinja2 unavailable; skipping validation")
        # `[]`, not a bare return: this is annotated `-> list[str]` and the
        # value reaches `PUT .../chat-template`'s `refused_shapes: List[str]`.
        # Pydantic does not validate on assignment, so None stuck and FastAPI
        # raised at RESPONSE SERIALIZATION -- turning a write that SUCCEEDED
        # into a 500, on the one path where validation was already skipped.
        return []
    import jinja2

    try:
        template = env.from_string(body)
    except Exception as exc:
        raise TemplateWriteRefused(
            f"template does not parse as jinja: {type(exc).__name__}: {exc}"
        ) from exc

    rendered = ""
    refusals: list[str] = []
    for shape in _PROBE_SHAPES:
        label = "+".join(m["role"] for m in shape)
        try:
            out = template.render(
                messages=[dict(m) for m in shape],
                add_generation_prompt=True,
                bos_token="", eos_token="",
                enable_thinking=False,
            )
        except jinja2.exceptions.TemplateError as exc:
            # This shape is refused. That may well be correct -- record it and
            # try the next one; only a template that refuses EVERY shape is
            # broken.
            refusals.append(f"{label}: {type(exc).__name__}: {exc}")
            continue
        except Exception as exc:
            # ALSO a refusal, not an immediate hard failure -- and that changed
            # when the `break` below went away. While the loop stopped at the
            # first shape that rendered, only the plainest shape could reach
            # here, so "broken on any shape" was a safe reading. Now every shape
            # is tried, and the added ones are exactly the ones publishers
            # differ on: a template that renders user/assistant/user perfectly
            # can hit a TypeError only on two leading system messages (indexing
            # content as a list, say). Hard-refusing there would reject a
            # template that works for every request the operator actually makes.
            # A template broken on EVERY shape still fails, via `if not
            # rendered` below, with these strings as the detail. Labelled so a
            # bug in our own probe shapes is still distinguishable from a
            # template-authored raise.
            refusals.append(f"{label}: {type(exc).__name__}: {exc} (not a jinja raise)")
            continue
        if out.strip() and not rendered:
            # No `break`. Stopping here made every later shape a FALLBACK
            # rather than a check, and the plainest shape is first -- so the
            # shapes that actually differ between publishers were never
            # reached for any template that rendered the plain one.
            rendered = out

    if not rendered:
        detail = (f" It raised on every shape tried: {'; '.join(refusals)}."
                  if refusals else "")
        raise TemplateWriteRefused(
            "template produced no prompt for any ordinary conversation -- the "
            "model would receive an empty prompt or fail at its next load."
            + detail
        )

    # The MLX half of the same promise. `read_template_info` REFUSES a
    # template that renders none of the model's stop tokens (it would generate
    # to the cap) and walks on to another source -- so without this check the
    # editor accepts, with a 200, a template the next load will throw away.
    # The gguf media guard below was enforced here from the start; this one
    # was implemented right next door and never called.
    if provider == "mlx":
        directory = model_directory(str(config.get("model_path") or ""))
        if directory is not None:
            from .providers.common.template_info import (
                _read_eos_tokens, _read_json, _template_can_stop)
            eos = _read_eos_tokens(directory, _read_json(directory / "tokenizer.json"),
                                   _read_json(directory / "tokenizer_config.json"))
            if not _template_can_stop(body, eos):
                raise TemplateWriteRefused(
                    "this template renders none of the model's stop tokens "
                    f"({', '.join(sorted(eos))}), so the model would generate "
                    "until the max_tokens cap. The loader refuses such a "
                    "template at load and falls back, so saving it would cost "
                    "the model its working template."
                )

    if provider == "gguf":
        from .providers.llama_server_provider import LlamaServerProvider
        if LlamaServerProvider._is_media_served(config) \
                and not template_handles_media(body):
            raise TemplateWriteRefused(
                "this model is served with a projector (mmproj/vision) but the "
                "template has no media markers, so saving it would load the "
                "vision tower and then render prompts that can never reference "
                "an image. The spawn-time guard would refuse it too."
            )

    return refusals


# A template that handles media has to BRANCH on a content part's type,
# and that structure is the same across families even though the tokens
# emitted are not. This is the primary test precisely because a token list
# is vocabulary-bound and this is not: measured 2026-08-30 across the three
# sidecars served here, Qwen3.8 emits `<|vision_start|><|image_pad|>` and
# Muse-Glimmer emits `<|patch|>`, sharing NO tokens -- while both spell the
# branch `part['type'] == 'image'`. A token allowlist scores the second one
# as media-blind, which is the exact false refusal this shape avoids.
_MEDIA_BRANCH = re.compile(
    r"""(?:==\s*|\bin\s*[\[\(][^\]\)]*?)['"](?:image|image_url|video|audio|input_audio)['"]""",
    re.I,
)

# Secondary: templates that emit a media token unconditionally rather than
# behind a type test (gemma's `<start_of_image>` sits inline). Kept as an
# OR so a family using neither spelling is the only miss.
_MEDIA_MARKERS = (
    "vision_start", "image_pad", "video_pad", "audio_pad", "__media__",
    "start_of_image", "start_of_audio", "image_soft_token",
    "<image>", "<img", "<audio>", "<|image", "<|audio", "<|video",
    "<|patch",
)


def template_handles_media(text: str) -> bool:
    """Whether a jinja template does anything with non-text content parts.

    Failure direction is deliberate and asymmetric: an unrecognised
    template reads as media-blind, which costs the sidecar its promotion
    and leaves the pre-1.79.43 behaviour (the embedded template) in force.
    A false refusal is a cosmetic loss; a false acceptance loads a vision
    tower and then renders prompts that can never reference an image,
    which nothing downstream flags and which surfaces only as a model
    confidently answering about a picture it never received.
    """
    from .providers.common.template_info import strip_jinja_comments

    code = strip_jinja_comments(text)
    return bool(_MEDIA_BRANCH.search(code)) or any(
        marker in code.lower() for marker in _MEDIA_MARKERS
    )


_PREVIEW_THOUGHT = "Anchor on sound and light before introducing a character."
_PREVIEW_SAMPLE = (
    {"role": "system", "content": "You write sharp, vivid scenes."},
    {"role": "user", "content": "Give me a two-line opening in a rain-soaked train station."},
    {
        "role": "assistant",
        "reasoning_content": _PREVIEW_THOUGHT,
        "content": "Sodium lamps bled across the wet slate while the midnight express exhaled steam.",
    },
    {"role": "user", "content": "Now introduce the stationmaster."},
)
_PREVIEW_NO_SYSTEM_SAMPLE = ({"role": "user", "content": "HELLO-SENTINEL"},)
_PREVIEW_DIFF_MAX_LINES = 120


@lru_cache(maxsize=8)
def _load_fast_tokenizer(tokenizer_json_path: str, mtime_ns: int):
    del mtime_ns  # cache-busting key only
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(tokenizer_json_path)
    except Exception:
        return None


def _count_tokens(model_path: str, text: Optional[str]) -> Optional[int]:
    if not model_path or text is None:
        return None
    directory = model_directory(model_path)
    if directory is None:
        return None
    tok_path = directory / "tokenizer.json"
    if not tok_path.is_file():
        return None
    try:
        mtime_ns = tok_path.stat().st_mtime_ns
    except OSError:
        return None
    tok = _load_fast_tokenizer(str(tok_path), mtime_ns)
    if tok is None:
        return None
    try:
        return len(tok.encode(text, add_special_tokens=False).ids)
    except Exception:
        return None


def _render_preview_variant(
    template,
    messages,
    *,
    enable_thinking: bool,
    preserve_thinking: Optional[bool],
    depth_kwargs: Optional[dict[str, str]] = None,
):
    kw = {
        "messages": [dict(m) for m in messages],
        "add_generation_prompt": True,
        "bos_token": "",
        "eos_token": "",
        "enable_thinking": enable_thinking,
    }
    if preserve_thinking is not None:
        kw["preserve_thinking"] = bool(preserve_thinking)
    if enable_thinking and depth_kwargs:
        kw.update(depth_kwargs)
    return template.render(**kw)


def _preview_diff(base_text: Optional[str], cand_text: Optional[str], *, label: str) -> Optional[str]:
    if base_text is None or cand_text is None:
        return None
    if base_text == cand_text:
        return ""
    import difflib

    lines = list(difflib.unified_diff(
        base_text.splitlines(),
        cand_text.splitlines(),
        fromfile=f"vendor ({label})",
        tofile=f"draft ({label})",
        lineterm="",
    ))
    if len(lines) > _PREVIEW_DIFF_MAX_LINES:
        omitted = len(lines) - _PREVIEW_DIFF_MAX_LINES
        lines = [*lines[:_PREVIEW_DIFF_MAX_LINES], f"... ({omitted} more diff lines truncated)"]
    return "\n".join(lines)


def _preview_badges(
    body: str,
    *,
    provider: str,
    controls: Optional[dict],
    off_text: Optional[str],
    on_text: Optional[str],
    bare_on_text: Optional[str],
    preserve_thinking: Optional[bool] = None,
) -> list[str]:
    badges: list[str] = []
    if controls:
        if controls.get("switch"):
            badges.append("supports Off")
        else:
            badges.append("no Off toggle")
        depth = controls.get("depth")
        if depth:
            var = depth["variable"]
            if depth.get("unknown") == "verbatim":
                badges.append(f"verbatim {var}")
            else:
                vals = depth.get("values") or []
                if vals:
                    shown = ", ".join(vals) if len(vals) <= 6 else f"{', '.join(vals[:5])}, ..."
                    suffix = f" ({shown})"
                else:
                    suffix = ""
                badges.append(f"depth: {var}{suffix}")
        pt = controls.get("preserve_thinking")
        if pt:
            d = pt.get("default")
            d_label = "on" if d is True else ("off" if d is False else "auto")
            scope = " (tool turns)" if pt.get("scope") == "tool_calls" else ""
            badges.append(f"keep-thinking default: {d_label}{scope}")
    sample_text = on_text if on_text is not None else off_text
    if sample_text is not None:
        pt = (controls or {}).get("preserve_thinking")
        if _PREVIEW_THOUGHT in sample_text:
            badges.append("keeps old thinking")
        elif pt and pt.get("scope") == "tool_calls":
            eff_keep = pt.get("default") if preserve_thinking is None else bool(preserve_thinking)
            badges.append(
                "drops old thinking (plain chat; tool turns only)"
                if eff_keep
                else "drops old thinking"
            )
        else:
            badges.append("drops old thinking")
    if off_text is not None:
        tail = off_text.rstrip()
        if (
            tail.endswith("to=user<|message|>")
            or tail.endswith("<think>\n\n</think>")
            or tail.endswith("<think></think>")
            or tail.endswith("<|channel>thought\n<channel|>")
        ):
            badges.append("prefills reply opener")
    if bare_on_text is not None:
        # Compare length beyond the user sentinel + typical role markers to catch default personas.
        lower = bare_on_text.lower()
        if "you are " in lower or "trained by " in lower or "helpful assistant" in lower:
            badges.append("injects default persona")
        elif (
            "reasoning strength:" in lower
            or "reasoning effort:" in lower
            or "reasoning effort is set to " in lower
        ):
            badges.append("no persona (adds strength)")
        else:
            badges.append("no default persona")
    if template_supports_system_media(body):
        badges.append("system media")
    stable, _why = prefix_stability(body)
    if stable is False:
        badges.append("breaks prefix cache")
    if provider == "gguf":
        gaps = llama_engine_gaps(body)
        if gaps:
            badges.append(f"{len(gaps)} llama.cpp gap{'s' if len(gaps) != 1 else ''}")
    return badges


def preview_template(
    body: Optional[str],
    *,
    baseline: Optional[str] = None,
    baseline_source: Optional[str] = None,
    model_path: str = "",
    provider: str = "mlx",
    preserve_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
) -> dict:
    """CPU-render a sample conversation in the engine-mirroring Jinja environment.

    Never raises on invalid templates: returns ``error`` / ``off_error`` / ``on_error``
    so the UI can preview broken drafts cleanly while keeping Save disabled or warning.
    """
    if not body:
        return {
            "error": "No template body to preview.",
            "badges": [],
            "reasoning_effort_supported": False,
            "reasoning_effort_values": [],
        }
    env = _engine_environment()
    if env is None:
        return {
            "error": "jinja2 is unavailable; cannot render preview.",
            "badges": [],
            "reasoning_effort_supported": False,
            "reasoning_effort_values": [],
        }
    try:
        template = env.from_string(body)
    except Exception as exc:
        return {
            "error": f"Template does not parse as jinja: {type(exc).__name__}: {exc}",
            "badges": [],
            "reasoning_effort_supported": False,
            "reasoning_effort_values": [],
        }

    from .thinking_controls import detect

    controls = detect(body)
    pt_info = controls.get("preserve_thinking") if controls else None
    depth_info = controls.get("depth") if controls else None
    off_vals = set((depth_info or {}).get("off") or ())
    re_values = [
        str(v)
        for v in ((depth_info or {}).get("values") or ())
        if v not in off_vals
    ]
    re_supported = bool(
        depth_info and (re_values or depth_info.get("unknown") == "verbatim")
    )
    req_effort = (reasoning_effort or "").strip() or None
    cand_depth_kw = (
        {depth_info["variable"]: req_effort}
        if req_effort and depth_info and depth_info.get("variable")
        else None
    )

    off_text = on_text = bare_on_text = None
    off_err = on_err = None
    try:
        off_text = _render_preview_variant(
            template, _PREVIEW_SAMPLE, enable_thinking=False, preserve_thinking=preserve_thinking
        )
    except Exception as exc:
        off_err = f"{type(exc).__name__}: {exc}"
    try:
        on_text = _render_preview_variant(
            template,
            _PREVIEW_SAMPLE,
            enable_thinking=True,
            preserve_thinking=preserve_thinking,
            depth_kwargs=cand_depth_kw,
        )
    except Exception as exc:
        on_err = f"{type(exc).__name__}: {exc}"
    try:
        bare_on_text = _render_preview_variant(
            template,
            _PREVIEW_NO_SYSTEM_SAMPLE,
            enable_thinking=True,
            preserve_thinking=preserve_thinking,
            depth_kwargs=cand_depth_kw,
        )
    except Exception:
        bare_on_text = None

    off_chars = len(off_text) if off_text is not None else None
    on_chars = len(on_text) if on_text is not None else None
    off_tokens = _count_tokens(model_path, off_text)
    on_tokens = _count_tokens(model_path, on_text)

    base_off = base_on = None
    diff_off = diff_on = None
    delta_off_chars = delta_on_chars = None
    delta_off_tokens = delta_on_tokens = None
    if baseline:
        try:
            base_tpl = env.from_string(baseline)
            base_controls = detect(baseline)
            base_depth = (base_controls or {}).get("depth")
            base_depth_kw = None
            if req_effort and base_depth and base_depth.get("variable"):
                if (
                    base_depth.get("unknown") == "verbatim"
                    or req_effort in (base_depth.get("values") or ())
                    or req_effort in (base_depth.get("aliases") or {})
                ):
                    base_depth_kw = {base_depth["variable"]: req_effort}
            try:
                base_off = _render_preview_variant(
                    base_tpl, _PREVIEW_SAMPLE, enable_thinking=False, preserve_thinking=preserve_thinking
                )
            except Exception:
                base_off = None
            try:
                base_on = _render_preview_variant(
                    base_tpl,
                    _PREVIEW_SAMPLE,
                    enable_thinking=True,
                    preserve_thinking=preserve_thinking,
                    depth_kwargs=base_depth_kw,
                )
            except Exception:
                base_on = None
        except Exception:
            base_off = base_on = None
        if base_off is not None and off_text is not None:
            delta_off_chars = off_chars - len(base_off)
            base_off_tok = _count_tokens(model_path, base_off)
            if off_tokens is not None and base_off_tok is not None:
                delta_off_tokens = off_tokens - base_off_tok
            diff_off = _preview_diff(base_off, off_text, label="thinking off")
        if base_on is not None and on_text is not None:
            delta_on_chars = on_chars - len(base_on)
            base_on_tok = _count_tokens(model_path, base_on)
            if on_tokens is not None and base_on_tok is not None:
                delta_on_tokens = on_tokens - base_on_tok
            diff_on = _preview_diff(base_on, on_text, label="thinking on")

    return {
        "off": off_text,
        "on": on_text,
        "off_chars": off_chars,
        "on_chars": on_chars,
        "off_tokens": off_tokens,
        "on_tokens": on_tokens,
        "baseline_source": baseline_source if baseline else None,
        "delta_off_chars": delta_off_chars,
        "delta_on_chars": delta_on_chars,
        "delta_off_tokens": delta_off_tokens,
        "delta_on_tokens": delta_on_tokens,
        "diff_off": diff_off,
        "diff_on": diff_on,
        "badges": _preview_badges(
            body,
            provider=provider,
            controls=controls,
            off_text=off_text,
            on_text=on_text,
            bare_on_text=bare_on_text,
            preserve_thinking=preserve_thinking,
        ),
        "preserve_thinking_supported": bool(pt_info),
        "preserve_thinking_default": pt_info.get("default") if pt_info else None,
        "reasoning_effort_supported": re_supported,
        "reasoning_effort_values": re_values,
        "off_error": off_err,
        "on_error": on_err,
        "error": None,
    }


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _is_writable(directory: Optional[Path]) -> bool:
    if directory is None:
        return False
    import os
    return os.access(directory, os.W_OK)
