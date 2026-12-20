# src/heylook_llm/providers/gguf_describe.py
"""gguf's static half of the engine contract (providers/contract.py).

Plain functions over the config and the model's files; never spawns or talks
to llama-server. Every decision it reports is made by the SAME class-level
helper the spawn uses (resolve_chat_template, binary_report,
image_token_cap_decision, keep_alive_choice), so the unloaded answer and the
spawned one cannot drift. What only a spawn decides (the auto micro-batch
from live headroom, /props) is LlamaServerProvider.describe_observed().
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from heylook_llm.providers.contract import (
    ContextFacts,
    EngineDescription,
    Fact,
    build_vision_contract,
    prefix_stable_fact,
    Setting,
    StaticInputs,
    TemplateFacts,
    config_digest,
    config_settings,
    public_value,
    sha256_text,
    store_name,
)


def _provider():
    # Pure stdlib module (no MLX), imported lazily to keep this module cheap.
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider
    return LlamaServerProvider


def vendor_sampling(model_path: Path) -> dict:
    """The model's own recommended decode settings: gguf keeps them in the
    header's general.sampling.* (written from the same generation_config)."""
    from heylook_llm import gguf_metadata
    return gguf_metadata.vendor_sampling(model_path)


def file_context_length(model_path: Path):
    """The training context in the GGUF header (<arch>.context_length), the
    number llama-server sizes from when ctx_size is unset; None if absent."""
    from heylook_llm import gguf_metadata
    return gguf_metadata.context_length(model_path)


def static_inputs(model_id: str, cfg: dict, written: bool,
                  derived: dict) -> StaticInputs:
    from heylook_llm.providers.common.template_info import HEYLOOK_TEMPLATE_FILENAME

    P = _provider()
    weights = Path(str(cfg.get("model_path") or "")).expanduser()
    files = [str(weights),
             str(weights.parent / "chat_template.jinja"),
             str(weights.parent / HEYLOOK_TEMPLATE_FILENAME),
             str(P.DEFAULT_BUILD.parents[1] / "heylook-build.json")]
    for key in ("chat_template_path", "mmproj_path", "draft_model_path", "server_binary"):
        if cfg.get(key):
            files.append(str(Path(str(cfg[key])).expanduser()))
    # Environment that changes an answer here: the binary override and an
    # inherited keep-alive.
    from heylook_llm.providers.llama_server_provider import METAL_KEEP_ALIVE_ENV
    env = f"{os.environ.get('HEYLOOK_LLAMA_SERVER', '')}|{os.environ.get(METAL_KEEP_ALIVE_ENV, '')}"
    return StaticInputs(files=tuple(files), engine_build=env,
                        config_digest=config_digest(cfg, written, derived))


def _template(model_id: str, cfg: dict) -> TemplateFacts:
    from heylook_llm import chat_template_files

    path, origin = _provider().resolve_chat_template(cfg, model_id, log=False)
    view = chat_template_files.view(model_id, "gguf", cfg)
    ladder = ("the gguf template ladder (chat_template_path > override > "
              "chat_template.jinja beside the .gguf > embedded)")
    return TemplateFacts(
        origin=Fact(value=public_value(origin), provenance="derived", source=ladder),
        path=Fact(value=public_value(path) if path else None,
                  provenance="derived",
                  source=ladder if path else "embedded in the GGUF: no file"),
        sha256=Fact(value=sha256_text(view.template),
                    provenance="derived" if view.template else "unknown",
                    source=(public_value(path) if path else "the GGUF header")
                    if view.template else "no template body resolved"),
        running_sha256=Fact(provenance="unknown", source="not loaded"),
        prefix_stable=prefix_stable_fact(view.template),
    )


def flash_attn_setting(cfg: dict, resolved, *, loaded: bool) -> Setting:
    """flash_attn's Setting (plan W1), from the same decision the spawn
    makes (``effective_flash_attn``): on unless configured. Only an explicit
    ``auto`` is llama-server's to resolve; once loaded, ``resolved`` is what
    its log said (``SpawnLog``), or None when the log never said."""
    from heylook_llm.config import GGUFModelConfig, field_effect

    effect = field_effect(GGUFModelConfig.model_fields["flash_attn"])
    from heylook_llm.providers.llama_server_provider import effective_flash_attn
    value, reason = effective_flash_attn(cfg)
    default_val, _ = effective_flash_attn({k: v for k, v in cfg.items() if k != "flash_attn"})
    configured = cfg.get("flash_attn")
    if value != "auto":
        return Setting(value=value, configured=configured, auto=default_val,
                       reason=reason, provenance="configured" if configured else "derived",
                       effect=effect)
    if not loaded:
        return Setting(value="auto", configured="auto", auto=default_val, provenance="configured", effect=effect,
                       reason="auto: llama-server turns it on at load where the device supports it")
    if resolved is None:
        return Setting(value="auto", configured="auto", auto=default_val, provenance="unknown", effect=effect,
                       reason="auto; llama-server's log did not say what it resolved to")
    return Setting(value=resolved, configured="auto", auto=default_val, provenance="observed", effect=effect,
                   reason=f"auto: llama-server's device probe turned it {resolved} (its log)")


def describe_static(model_id: str, cfg: dict, config_obj: Any, *,
                    written: bool, derived: dict) -> EngineDescription:
    from heylook_llm.capabilities import model_context_length
    from heylook_llm.config import GGUFModelConfig

    P = _provider()
    length = model_context_length("gguf", cfg.get("model_path"))
    settings = config_settings(GGUFModelConfig, config_obj, written=written,
                               derived=derived, engine_default="llama-server")

    # The micro-batch, when not stored, is decided at spawn from live
    # working-set headroom: unknown until then.
    if settings["n_ubatch"].provenance == "configured":
        effective, clamp = P.effective_ubatch(cfg, None)
        if clamp:
            settings["n_ubatch"] = settings["n_ubatch"].model_copy(update={
                "value": effective,
                "reason": f"set in this model's {store_name(written)}; in force: {clamp}"})
    else:
        settings["n_ubatch"] = settings["n_ubatch"].model_copy(update={
            "value": None, "auto": None, "provenance": "unknown",
            "reason": (f"decided at load: {P.AUTO_UBATCH} when working-set "
                       f"headroom clears the thin threshold, else llama-server's "
                       f"{P.LLAMA_DEFAULT_N_UBATCH}")})

    # Host-RAM prompt cache budget: when not stored, auto-sized at spawn from
    # live working-set headroom up to AUTO_MAX_CACHE_RAM_MIB.
    if settings["cache_ram_mb"].provenance != "configured":
        cram_extra = P._parse_extra_int(P.extra_arg_value(cfg.get("extra_args"), {"-cram", "--cache-ram"}))
        if cram_extra is not None:
            settings["cache_ram_mb"] = settings["cache_ram_mb"].model_copy(update={
                "value": cram_extra, "configured": cram_extra,
                "auto": None, "provenance": "configured",
                "reason": "-cram in extra_args (-1 unlimited, 0 off)"})
        else:
            settings["cache_ram_mb"] = settings["cache_ram_mb"].model_copy(update={
                "value": None, "auto": None, "provenance": "unknown",
                "reason": (f"decided at load: up to {P.AUTO_MAX_CACHE_RAM_MIB} MiB when "
                           f"working-set headroom clears the thin threshold, else llama-server's "
                           f"{P.LLAMA_DEFAULT_CACHE_RAM_MIB} MiB")})

    # Checkpoint count, checkpoint spacing, and KV cache reuse: derived from
    # the GGUF header's memory class when unset, with extra_args honored.
    cp_val, cp_reason, _ = P.ctx_checkpoints_decision(cfg)
    cp_auto = P.LLAMA_DEFAULT_CTX_CHECKPOINTS
    if settings["ctx_checkpoints"].provenance == "configured":
        settings["ctx_checkpoints"] = settings["ctx_checkpoints"].model_copy(
            update={"auto": cp_auto})
    elif P._parse_extra_int(P.extra_arg_value(cfg.get("extra_args"), {"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"})) is not None:
        settings["ctx_checkpoints"] = settings["ctx_checkpoints"].model_copy(
            update={"value": cp_val, "configured": cp_val, "auto": cp_auto,
                    "provenance": "configured", "reason": cp_reason})
    else:
        settings["ctx_checkpoints"] = settings["ctx_checkpoints"].model_copy(
            update={"value": cp_val, "auto": cp_auto, "reason": cp_reason})

    cms_val, cms_reason, _ = P.checkpoint_min_step_decision(cfg)
    cms_auto, _, _ = P.checkpoint_min_step_decision(
        {k: v for k, v in cfg.items() if k not in ("checkpoint_min_step", "extra_args")})
    if settings["checkpoint_min_step"].provenance == "configured":
        settings["checkpoint_min_step"] = settings["checkpoint_min_step"].model_copy(
            update={"auto": cms_auto})
    elif P._parse_extra_int(P.extra_arg_value(cfg.get("extra_args"), {"-cms", "--checkpoint-min-step"})) is not None:
        settings["checkpoint_min_step"] = settings["checkpoint_min_step"].model_copy(
            update={"value": cms_val, "configured": cms_val, "auto": cms_auto,
                    "provenance": "configured", "reason": cms_reason})
    else:
        settings["checkpoint_min_step"] = settings["checkpoint_min_step"].model_copy(
            update={"value": cms_val, "auto": cms_auto, "reason": cms_reason})

    from heylook_llm import gguf_metadata
    mem_kind = gguf_metadata.memory_kind(Path(str(cfg.get("model_path") or "")).expanduser())
    reuse_val, reuse_reason, _ = P.cache_reuse_decision(cfg)
    reuse_auto, _, _ = P.cache_reuse_decision(
        {k: v for k, v in cfg.items() if k not in ("cache_reuse", "extra_args")})
    if settings["cache_reuse"].provenance == "configured":
        settings["cache_reuse"] = settings["cache_reuse"].model_copy(
            update={"auto": reuse_auto})
    elif P._parse_extra_int(P.extra_arg_value(cfg.get("extra_args"), {"--cache-reuse"})) is not None:
        settings["cache_reuse"] = settings["cache_reuse"].model_copy(
            update={"value": reuse_val, "configured": reuse_val, "auto": reuse_auto,
                    "provenance": "configured", "reason": reuse_reason})
    elif cfg.get("mmproj_path") or mem_kind in ("hybrid_recurrent", "sliding_window"):
        settings["cache_reuse"] = settings["cache_reuse"].model_copy(
            update={"value": 0, "auto": 0, "provenance": "not_applicable",
                    "reason": reuse_reason})
    else:
        settings["cache_reuse"] = settings["cache_reuse"].model_copy(
            update={"value": reuse_val, "auto": reuse_auto, "reason": reuse_reason})

    if not cfg.get("mmproj_path"):
        image_cap = Setting(provenance="not_applicable",
                            reason="no projector: the model takes no images")
    else:
        cap, reason, level = P.image_token_cap_decision(cfg, None)
        if level is None or cfg.get("n_ubatch") is not None:
            # Causal projector, or the micro-batch is stored: the decision
            # the spawn will make is fully known now.
            image_cap = Setting(value=cap, auto=cap, provenance="derived",
                                reason=reason or "no projector type in the mmproj header")
        else:
            image_cap = Setting(provenance="unknown", reason=(
                "decided at load: depends on the micro-batch the spawn picks"))

    binary, binary_reason = P.binary_report(cfg)
    keep_alive, keep_alive_reason, _ = P.keep_alive_choice(os.environ)
    settings.update({
        "flash_attn": flash_attn_setting(cfg, None, loaded=False),
        "image_max_tokens": image_cap,
        "metal_keep_alive": Setting(value=keep_alive,
                                    auto=str(P.METAL_RESIDENCY_KEEP_ALIVE_S),
                                    reason=keep_alive_reason, provenance="derived"),
        "binary": Setting(value=binary, auto=binary, reason=binary_reason,
                          provenance="derived"),
    })

    return EngineDescription(
        cache=_cache_profile(cfg, settings),
        runtime=Fact(value="llama.cpp", provenance="derived",
                     source="provider gguf runs one llama-server per model"),
        context=ContextFacts(
            length=Fact(value=length, provenance="derived" if length else "unknown",
                        source="the GGUF header" if length
                        else "the GGUF header declares no context length"),
            running=Fact(provenance="unknown", source="not loaded"),
        ),
        template=_template(model_id, cfg),
        settings=settings,
        thinking=_thinking(model_id, cfg),
        vision=_vision(model_id, cfg),
        speculative=_speculative(cfg, derived, written),
        decoding={
            "mode": Fact(value="autoregressive", provenance="derived",
                         source="llama.cpp decodes token by token"),
            "request_fields": Fact(provenance="derived",
                                   source="every sampler field reaches llama-server"),
            "continue_final_message": Fact(
                value="trailing_assistant_only",
                provenance="derived",
                source="llama-server continues only a trailing assistant turn (non-assistant continuations and continue_final_message=false on trailing assistant return 400)",
            ),
            "min_branch_batch_size": Fact(
                value=None,
                provenance="not_applicable",
                source="shared-prefix branch batching is MLX-only",
            ),
        },
    )


def _vision(model_id: str, cfg: dict):
    """Derived vision geometry and system-media capability for GGUF models with mmproj."""
    mmproj = cfg.get("mmproj_path")
    if not mmproj:
        return None
    from heylook_llm import chat_template_files, gguf_metadata

    geom = gguf_metadata.vision_geometry(Path(str(mmproj)).expanduser())
    view = chat_template_files.view(model_id, "gguf", cfg)
    supports_sys_media = chat_template_files.template_supports_system_media(view.template)
    return build_vision_contract(
        supports_system_media=supports_sys_media,
        supports_video=False,
        patch_align_px=geom["patch_align_px"],
        min_pixels=geom["min_pixels"],
        max_pixels=geom["max_pixels"],
        native_grid_px=geom["native_grid_px"],
    )


def _thinking(model_id: str, cfg: dict):
    """The in-force template's thinking controls (plan W2): rendered from
    the template, never listed. Null when there is no template to judge.
    ``template`` names the copy they were read from, so a jinja beside the
    weights and the GGUF's embedded one can be told apart: the ladder that
    picks the spawn's template picks the controls too."""
    from heylook_llm import chat_template_files
    from heylook_llm.providers.common.template_info import (
        reply_follows_channel_hop,
        template_info_from_body,
        template_thinking_controls,
    )
    from heylook_llm.providers.contract import public_value

    view = chat_template_files.view(model_id, "gguf", cfg)
    controls = template_thinking_controls(view.template)
    if controls is None:
        return None
    path, _ = _provider().resolve_chat_template(cfg, model_id, log=False)
    budget = None
    if view.template and reply_follows_channel_hop(template_info_from_body(view.template)):
        budget = {
            "enforced": False,
            "reason": (
                "this model leaves its reasoning channel with a multi-token sequence, "
                "so thinking_budget_tokens cannot be forced"
            ),
        }
    elif controls.get("switch"):
        # llama-server finds the thinking end tags per request with its own
        # chat parser and applies the budget only where it does; it exposes
        # no static answer (/props' template caps carry none), so this is
        # unknown rather than a guess at its parser.
        budget = {"enforced": None, "reason": (
            "llama-server enforces it only where its chat parser finds this "
            "template's thinking end tags, which it decides per request")}
    return {**controls, "template": public_value(path) if path else "embedded in the GGUF",
            "budget": budget}


_KIND_LABEL = {
    "hybrid_recurrent": ("checkpointed", "a recurrent state that cannot be truncated"),
    "sliding_window": ("checkpointed", "sliding-window attention"),
    "full_attention": ("truncates anywhere", "full attention"),
}


def _where(model_path: Path, drafter: Path) -> str:
    """Where a drafter sits relative to its model, in folder names only."""
    home = model_path if model_path.is_dir() else model_path.parent
    if drafter.parent == home:
        return "beside the weights"
    if drafter.parent.parent == home:
        return f"in subfolder {drafter.parent.name}/"
    if drafter.parent == home.parent:
        return "at the repo root, one folder up"
    if drafter.parent.parent == home.parent:
        return f"in the neighbouring folder {drafter.parent.name}/"
    return "at a path outside the model's folders"


def _speculative(cfg: dict, derived: dict, written) -> dict:
    """What spec decode this model is set up to run, before load (the
    running process's answer is describe_observed's ``in_force``). Read from
    the config the spawn uses, against what discovery derived, so a drafter
    the model's own file unset still shows as found."""
    from heylook_llm import gguf_metadata
    from heylook_llm.providers.contract import store_name

    drafter, spec = cfg.get("draft_model_path"), cfg.get("spec_type")
    found = derived.get("draft_model_path") or derived.get("spec_type")
    set_here = bool(written) and (drafter != derived.get("draft_model_path")
                                  or spec != derived.get("spec_type"))
    prov = "configured" if set_here else "derived"
    how = f"set in this model's {store_name(written)}" if set_here else "found by discovery"
    if drafter:
        path = Path(str(drafter)).expanduser()
        d = Fact(value=path.name, provenance=prov,
                 source=f"{how}, {_where(Path(str(cfg.get('model_path') or '')).expanduser(), path)}")
        inferred = gguf_metadata.spec_type_from_gguf(gguf_metadata.splits(path))
        t = Fact(value=spec or inferred, provenance=prov if spec else "derived",
                 source="pinned by spec_type" if spec else
                 "the drafter's own header, as llama.cpp infers it" if inferred
                 else "not inferable from the drafter's header")
    elif spec:
        d = Fact(value="built-in MTP head", provenance=prov,
                 source=f"{how}: the target's own weights carry the head")
        t = Fact(value=spec, provenance=prov, source="spec_type")
    else:
        d = Fact(value=None, provenance=prov, source=(
            f"turned off in this model's {store_name(written)}; discovery found one"
            if found and set_here else
            "none found beside the weights, in a subfolder, in the weights, or in a "
            "neighbouring folder whose header names this model"))
        t = Fact(value=None, provenance=prov, source="no drafter")
    return {"drafter": d, "type": t,
            "in_force": Fact(provenance="unknown", source="not loaded")}


def _cache_profile(cfg: dict, settings: dict) -> dict:
    """How llama-server reuses this model's prompt across requests (plan
    W5): the reuse class from the header, KV shift, the host-RAM prompt
    cache and the checkpoint settings, each as it will be spawned."""
    from heylook_llm import gguf_metadata

    P = _provider()
    out = {}
    kind = gguf_metadata.memory_kind(Path(str(cfg.get("model_path") or "")).expanduser())
    if kind:
        cls, why = _KIND_LABEL[kind]
        out["reuse_class"] = Fact(
            value=cls, provenance="derived",
            source=(f"the GGUF header says {why}: a new request reuses up to "
                    + ("the latest checkpoint at or before where it diverges"
                       if cls == "checkpointed" else "the point where it diverges")
                    + ". llama.cpp decides at load from the memory it builds, so "
                      "this is the header's answer"))
    else:
        out["reuse_class"] = Fact(provenance="unknown", source="the GGUF header is unreadable")

    reuse_val, reuse_reason, _ = P.cache_reuse_decision(cfg)
    out["kv_shift"] = Fact(
        value=bool(reuse_val and reuse_val > 0),
        provenance="configured" if settings["cache_reuse"].provenance == "configured" else "derived",
        source=reuse_reason,
    )

    # extra_args follows -cram in the argv, so it is what llama-server keeps.
    ram = cfg.get("cache_ram_mb")
    ram_extra = P._parse_extra_int(P.extra_arg_value(cfg.get("extra_args"), {"-cram", "--cache-ram"}))
    if ram_extra is not None:
        out["ram_budget_mib"] = Fact(value=ram_extra, provenance="configured",
                                     source="-cram in extra_args (-1 unlimited, 0 off)")
    elif ram is not None:
        out["ram_budget_mib"] = Fact(value=ram, provenance=settings["cache_ram_mb"].provenance,
                                     source="cache_ram_mb for this model (-1 unlimited, 0 off)")
    else:
        out["ram_budget_mib"] = Fact(
            value=None, provenance="unknown",
            source=(f"decided at load: up to {P.AUTO_MAX_CACHE_RAM_MIB} MiB when "
                    f"working-set headroom clears the thin threshold, else llama-server's "
                    f"{P.LLAMA_DEFAULT_CACHE_RAM_MIB} MiB; an entry larger than the budget is skipped"))

    cp_val, cp_reason, _ = P.ctx_checkpoints_decision(cfg)
    out["checkpoints"] = Fact(
        value=cp_val,
        provenance="configured" if settings["ctx_checkpoints"].provenance == "configured" else "derived",
        source=f"context checkpoints kept per slot ({cp_reason})")

    cms_val, cms_reason, _ = P.checkpoint_min_step_decision(cfg)
    out["checkpoint_min_spacing"] = Fact(
        value=cms_val,
        provenance="configured" if settings["checkpoint_min_step"].provenance == "configured" else "derived",
        source=f"minimum tokens between checkpoints ({cms_reason})")
    out["warm_open_user_turn"] = Fact(
        value=False,
        provenance="derived",
        source="llama-server requires a trailing user turn and closed prompt for /v1/cache/warm (open_final_user_turn=true is MLX-only)",
    )
    return out

