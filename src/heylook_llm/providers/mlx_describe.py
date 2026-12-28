# src/heylook_llm/providers/mlx_describe.py
"""MLX's static and observed halves of the engine contract (providers/contract.py).

Static functions (``static_inputs``, ``describe_static``, ``vendor_sampling``,
``file_context_length``) never import MLX and never require the model loaded.
``observe_mlx_provider`` inspects a loaded ``MLXProvider`` and returns the
observed half using the exact same ``decoding``, ``cache``, and ``speculative``
key sets as ``describe_static``.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from heylook_llm.providers.contract import (
    ContextFacts,
    EngineDescription,
    Fact,
    build_vision_contract,
    prefix_stable_fact,
    StaticInputs,
    TemplateFacts,
    config_digest,
    config_settings,
    public_value,
    sha256_text,
)


@lru_cache(maxsize=1)
def _engine_build() -> str:
    """The active ``mlx`` build (including canonical local overlays)."""
    from importlib import metadata
    from heylook_llm.mlx_overlay import (
        _installed_venv_version,
        active_overlay_decisions,
        read_overlay_version,
    )

    decisions = active_overlay_decisions()
    dec = decisions.get("mlx")
    if dec is not None and dec.action in ("canonical", "override", "pythonpath"):
        ov_ver = read_overlay_version(dec.path) if dec.path is not None else None
        tag = dec.label or ov_ver or dec.action
        if ov_ver and dec.label:
            sha_head = dec.label.split(" ", 1)[0]
            if sha_head and sha_head in ov_ver:
                rest = dec.label[len(sha_head):].strip()
                tag = f"{ov_ver} {rest}".strip()
            else:
                tag = f"{ov_ver}+{dec.label}"
        return f"mlx@{tag} ({dec.action})"
    venv_ver = _installed_venv_version("mlx")
    if venv_ver is not None:
        return f"mlx@{venv_ver}"
    try:
        d = metadata.distribution("mlx")
    except metadata.PackageNotFoundError:
        return "mlx@absent"
    label = d.version
    try:
        direct = json.loads(d.read_text("direct_url.json") or "{}")
        commit = (direct.get("vcs_info") or {}).get("commit_id")
        if commit:
            label = commit[:10]
    except (ValueError, TypeError):
        pass
    return f"mlx@{label}"


# Context-length keys in transformers' priority order: max_position_embeddings
# is the canonical decoder-only field; the rest are the spellings Llama /
# Mistral / Qwen forks and the GPT-2 lineage use.
_CONTEXT_LENGTH_KEYS = (
    "max_position_embeddings",
    "max_seq_len",
    "max_seq_length",
    "seq_length",
    "n_positions",
)


@lru_cache(maxsize=64)
def _config_json_context_length(model_path: str) -> int | None:
    """The context window an MLX checkpoint declares in its config.json or params.json:
    a top-level key first, then the nested ``text_config`` /
    ``language_config`` block VLM wrappers and Qwen-style MoE configs put
    the language head in. Cached per path: one file read per model per
    listing adds up, and checkpoints change only with a restart in practice."""
    from heylook_llm.modality_detect import read_model_config_json

    config = read_model_config_json(Path(model_path))
    if not isinstance(config, dict):
        return None
    blocks = [config] + [config.get(k) for k in ("text_config", "language_config")]
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for key in _CONTEXT_LENGTH_KEYS:
            value = block.get(key)
            if isinstance(value, int) and value > 0:
                return value
    return None


def vendor_sampling(model_path: Path) -> dict:
    """The model's own recommended decode settings: MLX keeps them in the
    model dir's generation_config.json. Called through the samplers MODULE
    (not a from-import) so a patch on the source reader reaches it."""
    from heylook_llm import samplers
    return samplers.load_vendor_sampling(str(model_path))


def file_context_length(model_path: Path) -> Optional[int]:
    """The context window the checkpoint's config.json declares, or None."""
    return _config_json_context_length(str(model_path))


def _model_dir(cfg: dict) -> Path:
    return Path(str(cfg.get("model_path") or "")).expanduser()


def static_inputs(model_id: str, cfg: dict, written: bool,
                  derived: dict) -> StaticInputs:
    from heylook_llm.providers.common.template_info import TEMPLATE_INPUT_FILES

    d = _model_dir(cfg)
    names = dict.fromkeys(
        TEMPLATE_INPUT_FILES
        + (
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        )
    )
    files: list[str] = [str(d / name) for name in names]
    source = cfg.get("chat_template_source")
    if isinstance(source, str) and ("/" in source or source.startswith("~")):
        files.append(str(Path(source).expanduser()))
    drafter = cfg.get("draft_model_path")
    if isinstance(drafter, str) and drafter:
        dp = Path(drafter).expanduser()
        files.append(str(dp / "config.json") if dp != d else str(d / "config.json"))
    adapter = cfg.get("adapter_path")
    if isinstance(adapter, str) and adapter:
        ap = Path(adapter).expanduser()
        files.append(str(ap / "adapter_config.json"))
    from heylook_llm.models.registry import native_models_enabled

    return StaticInputs(
        files=tuple(dict.fromkeys(files)),
        engine_build=f"{_engine_build()}+native={int(native_models_enabled())}",
        config_digest=config_digest(cfg, written, derived),
    )


def _template(model_id: str, cfg: dict, *, tpl_view: Any = None) -> TemplateFacts:
    from heylook_llm import chat_template_files
    from heylook_llm.providers.common.template_info import SOURCE_FILES

    view = tpl_view if tpl_view is not None else chat_template_files.view(model_id, "mlx", cfg)
    origin = view.origin
    path: Optional[str] = SOURCE_FILES.get(origin)
    if path is None and isinstance(origin, str) and ("/" in origin or origin.startswith("~")):
        path = public_value(origin)
    ladder = "the MLX template ladder (override > chat_template.jinja > tokenizer_config > chat_template.json)"
    return TemplateFacts(
        origin=Fact(value=public_value(origin), provenance="derived", source=ladder),
        path=Fact(value=path, provenance="derived" if path else "unknown",
                  source=ladder if path else "no template file resolved"),
        sha256=Fact(value=sha256_text(view.template),
                    provenance="derived" if view.template else "unknown",
                    source=path or "no template body resolved"),
        running_sha256=Fact(provenance="unknown", source="not loaded"),
        prefix_stable=prefix_stable_fact(view.template),
        caps=Fact(provenance="not_applicable",
                  source="MLX evaluates Jinja templates in Python; chat_template_caps is a llama-server /props report"),
    )


def describe_static(model_id: str, cfg: dict, config_obj: Any, *,
                    written: bool, derived: dict) -> EngineDescription:
    from heylook_llm.capabilities import model_context_length
    from heylook_llm.config import MLXModelConfig
    override = cfg.get("context_length")
    length = model_context_length("mlx", cfg.get("model_path"), override=override)
    if isinstance(override, int) and not isinstance(override, bool) and override > 0:
        length_fact = Fact(value=length, provenance="configured",
                           source="context_length set for this model")
    else:
        length_fact = Fact(value=length, provenance="derived" if length else "unknown",
                           source="the model's config.json" if length
                           else "config.json declares no context length")

    settings = config_settings(MLXModelConfig, config_obj, written=written,
                               derived=derived, engine_default="mlx")
    import os
    from heylook_llm.providers.common.metal_keep_alive import (
        DEFAULT_MLX_METAL_KEEP_ALIVE_S,
        MetalKeepAlive,
    )
    from heylook_llm.providers.contract import Setting

    ka_val, ka_reason, _ = MetalKeepAlive.choice(os.environ)
    settings["metal_keep_alive"] = Setting(
        value=ka_val,
        auto=str(DEFAULT_MLX_METAL_KEEP_ALIVE_S),
        reason=ka_reason,
        provenance="derived",
    )

    from heylook_llm import chat_template_files
    from heylook_llm.model_importer import checkpoint_health_warnings
    from heylook_llm.models.registry import resolve_loader_backend

    _backend, _canon_mt = resolve_loader_backend(cfg.get("model_path", "") or "")
    if _backend == "native":
        _runtime_source = f"heylook B=1 runner over heylook native model modules ({_canon_mt})"
    elif _backend == "mlx_lm":
        _runtime_source = "heylook B=1 runner over optional mlx-lm text loader"
    else:
        _runtime_source = f"unsupported MLX model_type ({_canon_mt or 'unknown'})"
    tpl_view = chat_template_files.view(model_id, "mlx", cfg)
    thinking = _thinking(model_id, cfg, tpl_view=tpl_view)
    vision = _vision(model_id, cfg, config_obj, tpl_view=tpl_view)
    spec = _speculative(cfg, derived, written)
    if (
        isinstance(thinking, dict)
        and isinstance(thinking.get("depth"), dict)
        and thinking["depth"].get("default") is not None
        and "reasoning_effort" in settings
        and settings["reasoning_effort"].auto is None
    ):
        settings["reasoning_effort"].auto = thinking["depth"]["default"]
    if (
        isinstance(spec.get("block_size"), Fact)
        and spec["block_size"].value is not None
        and "draft_block_size" in settings
        and settings["draft_block_size"].auto is None
    ):
        settings["draft_block_size"].auto = spec["block_size"].value

    health_warnings = checkpoint_health_warnings(
        _model_dir(cfg), chat_template=tpl_view.template
    ) or None

    pipeline_ratios = cfg.get("pipeline_ratios")
    if isinstance(pipeline_ratios, (list, tuple)) and len(pipeline_ratios) > 1:
        pipeline_fact = Fact(
            value="/".join(str(r) for r in pipeline_ratios),
            provenance="configured",
            source=f"pipeline_ratios={list(pipeline_ratios)} configured; rank assignment decided at load",
        )
    else:
        pipeline_fact = Fact(
            value=None,
            provenance="not_applicable",
            source="single-node load (no pipeline_ratios configured)",
        )
    snap_cfg = cfg.get("prefix_snapshot_path")
    if snap_cfg:
        prefix_snapshot_fact = Fact(
            value=public_value(snap_cfg),
            provenance="configured",
            source="prefix_snapshot_path configured; preloaded into CoW PrefixCacheStore at load",
        )
    else:
        prefix_snapshot_fact = Fact(
            value=None,
            provenance="not_applicable",
            source="no prefix_snapshot_path configured",
        )

    return EngineDescription(
        speculative=spec,
        cache=_cache_static(is_vision=(vision is not None)),
        runtime=Fact(value="mlx", provenance="derived", source=_runtime_source),
        context=ContextFacts(
            length=length_fact,
            running=Fact(provenance="not_applicable",
                         source="MLX has no fixed context allocation"),
        ),
        template=_template(model_id, cfg, tpl_view=tpl_view),
        settings=settings,
        thinking=thinking,
        vision=vision,
        health_warnings=health_warnings,
        decoding={
            "mode": Fact(
                value="autoregressive",
                provenance="derived",
                source="heylook B=1 autoregressive runner",
            ),
            "request_fields": Fact(
                value=None,
                provenance="derived",
                source="every sampler field reaches the sampler",
            ),
            "model_backend": Fact(
                value=_backend,
                provenance="derived",
                source=(
                    f"heylook native pure-MLX model family ({_canon_mt})"
                    if _backend == "native"
                    else (
                        "optional mlx-lm text-only loader"
                        if _backend == "mlx_lm"
                        else f"unsupported MLX model_type ({_canon_mt or 'unknown'})"
                    )
                ),
            ),
            "mlx_build": Fact(
                value=_engine_build(),
                provenance="derived",
                source="active mlx distribution (including canonical local overlays)",
            ),
            "sdpa_window_size": Fact(
                provenance="unknown",
                source="probed at load on the active MLX Metal SDPA implementation",
            ),
            "sdpa_d512": Fact(
                provenance="unknown",
                source="probed at load from active MLX head_dim=512 SDPA configuration",
            ),
            "kernels": Fact(
                provenance="unknown",
                source="resolved at load from active native fusion and Metal kernel bindings",
            ),
            "runner": Fact(
                value="b1_runner",
                provenance="derived",
                source="heylook thin B=1 autoregressive runner with zero-copy CoW prefix cache",
            ),
            "continue_final_message": Fact(
                value="any_turn",
                provenance="derived",
                source="MLX autoregressive templates can continue any trailing turn",
            ),
            "min_branch_batch_size": Fact(
                value=2,
                provenance="derived",
                source="shared-prefix branch decode beats sequential B=1 with MTP starting at B=2 on native MLX",
            ),
            "pipeline": pipeline_fact,
            "prefix_snapshot": prefix_snapshot_fact,
        },
    )


def _speculative(cfg: dict, derived: dict, written) -> dict:
    """What spec decode this model is set up to run, before load (the loaded
    model's answer is observe_mlx_provider's ``in_force``). The drafter's type
    is its config.json ``model_type``; the kind mlx-vlm runs it as is
    resolved at load."""
    from heylook_llm.modality_detect import read_model_config_json
    from heylook_llm.models.registry import (
        canonical_native_model_type,
        match_native_drafter_spec,
        native_models_enabled,
    )
    from heylook_llm.providers.contract import store_name

    drafter = cfg.get("draft_model_path")
    found = derived.get("draft_model_path")
    set_here = bool(written) and drafter != found
    prov = "configured" if set_here else "derived"
    how = f"set in this model's {store_name(written)}" if set_here else "found by discovery"
    if drafter:
        path = Path(str(drafter)).expanduser()
        home = Path(str(cfg.get("model_path") or "")).expanduser()
        if path == home:
            d = Fact(value="built-in MTP head", provenance=prov,
                     source=f"{how}: the target's own weights carry the head")
        else:
            where = (f"the neighbouring folder {path.name}/" if path.parent == home.parent
                     else "a folder outside the model's parent")
            d = Fact(value=path.name, provenance=prov, source=f"{how}, {where}")
        dcfg = read_model_config_json(path) or {}
        model_type = dcfg.get("model_type") if isinstance(dcfg, dict) else None
        t = Fact(value=model_type if isinstance(model_type, str) else None,
                 provenance="derived" if model_type else "unknown",
                 source="the drafter's config.json" if model_type
                 else "the drafter's config.json names no model_type")

        mt_low = model_type.lower() if isinstance(model_type, str) else ""
        drafter_spec = None
        is_native_drafter = False
        if native_models_enabled():
            if path == home:
                is_native_drafter = canonical_native_model_type(mt_low) is not None
            else:
                drafter_spec = match_native_drafter_spec(dcfg)
                is_native_drafter = drafter_spec is not None
        drafter_backend = Fact(
            value="native" if is_native_drafter else "unsupported",
            provenance="derived",
            source=(
                "heylook native pure-MLX drafter"
                if is_native_drafter
                else "no native MLX drafter loader matches this checkpoint"
            ),
        )

        cfg_bs = cfg.get("draft_block_size")
        if isinstance(cfg_bs, int) and not isinstance(cfg_bs, bool) and cfg_bs > 0:
            block_size = Fact(
                value=cfg_bs,
                provenance="configured",
                source=f"draft_block_size set in {store_name(written)}",
            )
        else:
            derived_bs: Optional[int] = None
            bs_source = "decided at load from the drafter config"
            if isinstance(dcfg, dict):
                df_meta = dcfg.get("dflash_config")
                df_dict = df_meta if isinstance(df_meta, dict) else {}
                rt_bs = _pos_int(dcfg.get("runtime_block_size")) or _pos_int(
                    df_dict.get("runtime_block_size")
                )
                raw_bs = _pos_int(dcfg.get("block_size")) or _pos_int(
                    df_dict.get("block_size")
                )
                if rt_bs is not None:
                    derived_bs = min(raw_bs, rt_bs) if raw_bs else rt_bs
                    bs_source = "drafter config runtime_block_size"
                elif (
                    drafter_spec is not None
                    and drafter_spec.block_total(dcfg) is not None
                ):
                    derived_bs = drafter_spec.block_total(dcfg)
                    bs_source = f"native {mt_low} default_runtime_block_size"
                elif raw_bs is not None and df_dict:
                    # Mirrors DFlash2Config.from_dict default runtime_block_size.
                    is_causal_df = bool(dcfg.get("is_causal") or df_dict.get("causal"))
                    cap = 4 if is_causal_df else 8
                    derived_bs = min(cap, max(2, raw_bs))
                    bs_source = "dflash_config default runtime_block_size"
                elif raw_bs is not None:
                    derived_bs = raw_bs
                    bs_source = "drafter config block_size"
                else:
                    mtp_meta = dcfg.get("mtp")
                    if not isinstance(mtp_meta, dict) and isinstance(dcfg.get("text_config"), dict):
                        mtp_meta = dcfg["text_config"].get("mtp")
                    mtp_depth = _pos_int(mtp_meta.get("depth")) if isinstance(mtp_meta, dict) else None
                    if mtp_depth is not None:
                        derived_bs = mtp_depth + 1
                        bs_source = "bundled mtp.depth + 1"
                    else:
                        gen_cfg = dcfg.get("generation_config")
                        nat_tok = _pos_int(gen_cfg.get("num_assistant_tokens")) if isinstance(gen_cfg, dict) else None
                        if nat_tok is not None:
                            derived_bs = nat_tok + 1
                            bs_source = "drafter generation_config.num_assistant_tokens + 1"
            block_size = Fact(
                value=derived_bs,
                provenance="derived" if derived_bs is not None else "unknown",
                source=bs_source,
            )
    else:
        d = Fact(value=None, provenance=prov, source=(
            f"turned off in this model's {store_name(written)}; discovery found one"
            if found and set_here else
            "no neighbouring drafter folder whose name, less its last -segment, "
            "begins this model's"))
        t = Fact(value=None, provenance=prov, source="no drafter")
        drafter_backend = Fact(value=None, provenance="not_applicable", source="no drafter")
        block_size = Fact(value=None, provenance="not_applicable", source="no drafter")
    return {
        "drafter": d,
        "type": t,
        "drafter_backend": drafter_backend,
        "block_size": block_size,
        "in_force": Fact(provenance="unknown", source="not loaded"),
    }


def _read_json_dict(path: Path) -> dict:
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _pos_int(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _vision(
    model_id: str, cfg: dict, config_obj: Any = None, *, tpl_view: Any = None
) -> Optional[dict]:
    """Derived vision geometry and multimodal capabilities for vision-served MLX models."""
    from heylook_llm import chat_template_files
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.providers.common.loader_routing import (
        serves_video_for_config,
        serves_vision_for_config,
    )

    resolved = config_obj.model_dump() if hasattr(config_obj, "model_dump") else dict(cfg)
    if resolved.get("modalities") is None and resolved.get("model_path"):
        try:
            resolved = MLXModelConfig(**resolved).model_dump()
        except Exception:
            return None
    if not serves_vision_for_config("mlx", resolved):
        return None

    from heylook_llm.modality_detect import read_model_config_json

    d = _model_dir(cfg)
    model_cfg = read_model_config_json(d) or {}
    vision_cfg = model_cfg.get("vision_config") if isinstance(model_cfg.get("vision_config"), dict) else {}
    preproc = _read_json_dict(d / "preprocessor_config.json")
    proc_cfg = _read_json_dict(d / "processor_config.json")
    img_proc = proc_cfg.get("image_processor") if isinstance(proc_cfg.get("image_processor"), dict) else {}
    vid_preproc = _read_json_dict(d / "video_preprocessor_config.json")
    vid_proc = proc_cfg.get("video_processor") if isinstance(proc_cfg.get("video_processor"), dict) else {}

    def _first_int(*sources_and_keys) -> Optional[int]:
        for src, key in sources_and_keys:
            val = _pos_int(src.get(key))
            if val is not None:
                return val
        return None

    patch_size = _first_int(
        (preproc, "patch_size"),
        (img_proc, "patch_size"),
        (vision_cfg, "patch_size"),
    )
    merge_factor = _first_int(
        (preproc, "merge_size"),
        (preproc, "spatial_merge_size"),
        (preproc, "pooling_kernel_size"),
        (img_proc, "merge_size"),
        (img_proc, "spatial_merge_size"),
        (img_proc, "pooling_kernel_size"),
        (vision_cfg, "spatial_merge_size"),
        (vision_cfg, "merge_size"),
        (vision_cfg, "pooling_kernel_size"),
        (model_cfg, "spatial_merge_size"),
    )
    patch_align_px = (patch_size * (merge_factor or 1)) if patch_size is not None else None

    min_pixels = _first_int((preproc, "min_pixels"), (img_proc, "min_pixels"))
    max_pixels = _first_int((preproc, "max_pixels"), (img_proc, "max_pixels"))
    size = preproc.get("size") if isinstance(preproc.get("size"), dict) else (
        img_proc.get("size") if isinstance(img_proc.get("size"), dict) else {}
    )
    # Qwen2VL/Qwen3VL/Qwen4 image processors store pixel-area bounds under
    # size.shortest_edge / size.longest_edge (>= 4096); shorter scalar edge
    # sizes (e.g. 224) are 1-D side lengths rather than pixel areas.
    if min_pixels is None:
        short_edge = _pos_int(size.get("shortest_edge"))
        if short_edge is not None and short_edge >= 4096:
            min_pixels = short_edge
    if max_pixels is None:
        long_edge = _pos_int(size.get("longest_edge"))
        if long_edge is not None and long_edge >= 4096:
            max_pixels = long_edge

    native_grid_px = None
    num_pos = _pos_int(vision_cfg.get("num_position_embeddings"))
    if num_pos is not None and patch_size is not None:
        side = math.isqrt(num_pos)
        if side * side == num_pos:
            native_grid_px = side * patch_size

    temporal_patch_size = _first_int(
        (vid_preproc, "temporal_patch_size"),
        (vid_proc, "temporal_patch_size"),
        (preproc, "temporal_patch_size"),
        (vision_cfg, "temporal_patch_size"),
    )
    max_soft_tokens = _first_int(
        (img_proc, "max_soft_tokens"),
        (preproc, "max_soft_tokens"),
        (img_proc, "max_image_tokens"),
        (preproc, "max_image_tokens"),
        (vision_cfg, "default_output_length"),
    )
    raw_mt = str(
        model_cfg.get("model_type")
        or (model_cfg.get("text_config") or {}).get("model_type")
        or ""
    ).lower()
    supported_soft_tokens: Optional[list[int]] = (
        [70, 140, 280, 560, 1120] if raw_mt.startswith("gemma4") else None
    )
    if max_soft_tokens is None and supported_soft_tokens:
        # Gemma4ImageProcessor defaults to 280 soft tokens when neither
        # processor_config.json nor vision_config.default_output_length sets it.
        max_soft_tokens = 280
    img_cap = _pos_int(cfg.get("image_max_tokens"))
    if img_cap is not None:
        if supported_soft_tokens:
            max_soft_tokens = max(
                (t for t in supported_soft_tokens if t <= img_cap),
                default=supported_soft_tokens[0],
            )
        else:
            if patch_align_px is not None:
                eff_max_px = img_cap * patch_align_px * patch_align_px
                if min_pixels is not None and eff_max_px < min_pixels:
                    eff_max_px = min_pixels
                max_pixels = min(max_pixels, eff_max_px) if max_pixels else eff_max_px
            if max_soft_tokens is not None:
                max_soft_tokens = min(max_soft_tokens, img_cap)

    view = tpl_view if tpl_view is not None else chat_template_files.view(model_id, "mlx", cfg)
    supports_sys_media = chat_template_files.template_supports_system_media(view.template)
    return build_vision_contract(
        supports_system_media=supports_sys_media,
        supports_video=serves_video_for_config("mlx", resolved),
        patch_align_px=patch_align_px,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        native_grid_px=native_grid_px,
        temporal_patch_size=temporal_patch_size,
        max_soft_tokens=max_soft_tokens,
        supported_soft_tokens=supported_soft_tokens,
    )


def _thinking(model_id: str, cfg: dict, *, tpl_view: Any = None):
    """The in-force template's thinking controls (plan W2): rendered from
    the template, never listed. Null when there is no template to judge.
    ``template`` names the file they were read from (the same ladder load()
    walks: override > chat_template.jinja > tokenizer_config > chat_template.json)."""
    from heylook_llm import chat_template_files
    from heylook_llm.capabilities import template_supports_thinking_budget
    from heylook_llm.providers.common.template_info import (
        SOURCE_FILES,
        reply_follows_channel_hop,
        template_info_from_body,
        template_thinking_controls,
        thinking_budget_close_sequence,
    )

    view = tpl_view if tpl_view is not None else chat_template_files.view(model_id, "mlx", cfg)
    controls = template_thinking_controls(view.template)
    if controls is None:
        return None
    budget = None
    tinfo = template_info_from_body(view.template)
    if thinking_budget_close_sequence(tinfo) is not None:
        budget = {
            "enforced": True,
            "reason": (
                "heylook's MLX engine closes the reasoning channel with a "
                "forced multi-token channel hop"
            ),
        }
    elif controls.get("switch"):
        # The same marker check the thinking_budget capability reads.
        enforced = template_supports_thinking_budget(
            str(cfg.get("model_path") or ""),
            source=cfg.get("chat_template_source"),
        )
        budget = {"enforced": enforced, "reason": (
            "heylook's MLX engine closes the thinking block with one forced token"
            if enforced else
            "the template's thinking markers were not found, so no cap can be forced")}
    elif reply_follows_channel_hop(tinfo):
        budget = {
            "enforced": False,
            "reason": (
                "this model leaves its reasoning channel with a multi-token sequence, "
                "so thinking_budget_tokens cannot be forced"
            ),
        }
    return {**controls, "template": SOURCE_FILES.get(view.origin) or public_value(view.origin),
            "budget": budget}


def _cache_static(*, is_vision: bool = True) -> dict:
    """Heylook's in-memory CoW prefix cache, as far as is knowable before load.
    Mode, image reuse and the byte budget depend on the loaded model and the
    machine; observe_mlx_provider fills them in."""
    from heylook_llm.providers.common import cache_policy

    if is_vision:
        vc_override = cache_policy.vision_cache_env_override_bytes()
        vision_cache_budget = (
            Fact(
                value=vc_override,
                provenance="derived",
                source=cache_policy.VISION_CACHE_BUDGET_SOURCE,
            )
            if vc_override is not None
            else Fact(
                provenance="unknown",
                source=cache_policy.VISION_CACHE_BUDGET_SOURCE + ", sized at load",
            )
        )
    else:
        vision_cache_budget = Fact(
            value=None,
            provenance="not_applicable",
            source="text-only model (no vision tower)",
        )

    return {
        "reuse": Fact(value="prefix cache across requests", provenance="derived",
                      source="heylook CoW prefix cache on B=1 runner, held in memory per loaded model"),
        "reuse_mode": Fact(provenance="unknown",
                           source="decided at load from the model's cache layers: cow_prefix, cow_prefix_recurrent, or uncached"),
        "image_reuse": (
            Fact(provenance="unknown", source="decided at load with the reuse mode")
            if is_vision
            else Fact(value=None, provenance="not_applicable", source="text-only model (no vision tower)")
        ),
        "checkpoint_interval": Fact(value=cache_policy.APC_CHECKPOINT_INTERVAL_TOKENS, provenance="derived",
                                    source="vlm_engine.APC_CHECKPOINT_INTERVAL_TOKENS"),
        "checkpoint_captures": Fact(value=cache_policy.APC_CHECKPOINT_CAPTURES, provenance="derived",
                                    source=("vlm_engine.APC_CHECKPOINT_CAPTURES: snapshots per request "
                                            "near the prompt end, plus coarse interior checkpoints "
                                            "(vlm_engine.APC_INTERIOR_STRIDE_TOKENS / APC_INTERIOR_MAX_CAPTURES) "
                                            "and one where a leading system prompt ends, found from the template in force")),
        "checkpoint_entries": Fact(value=cache_policy.APC_CHECKPOINT_ENTRIES, provenance="derived",
                                   source=("vlm_engine.APC_CHECKPOINT_ENTRIES: snapshots kept across "
                                           "requests; on long prompts the byte budget can evict "
                                           "before this count")),
        "memory_budget_bytes": Fact(provenance="unknown",
                                    source=cache_policy.APC_MEMORY_SOURCE + ", sized at load"),
        "vision_cache_budget_bytes": vision_cache_budget,
        "disk": Fact(value=False, provenance="derived",
                     source="the prefix cache's disk tier is off: it would write prompt-derived state to disk"),
        "warm_open_user_turn": Fact(
            value=True,
            provenance="derived",
            source="POST /v1/cache/warm supports open_final_user_turn on MLX autoregressive models",
        ),
    }


def _spec_in_force(provider: Any) -> Fact:
    """Whether this loaded MLX provider drafts, and why not."""
    if provider._draft is not None:
        _drafter, kind = provider._draft
        draft_path = Path(str(provider.config.get("draft_model_path"))).expanduser()
        model_path = Path(str(provider.config.get("model_path"))).expanduser()
        where = (
            f"built-in {kind} head"
            if draft_path == model_path
            else f"{kind} drafter {draft_path.name}"
        )
        if kind in ("mtp", "dflash"):
            skipped_note = (
                "structured output, logit bias, layer_contrast > 0 or prompts "
                "past draft_max_context run without it (penalties and thinking "
                "budgets draft)"
            )
        else:
            skipped_note = (
                "a request with a penalty, logit bias, structured output, "
                "layer_contrast > 0 or a prompt past draft_max_context runs "
                "without it"
            )
        return Fact(value=True, provenance="observed", source=f"{where} loaded; {skipped_note}")
    return Fact(
        value=False,
        provenance="observed",
        source=provider.drafter_skipped or "loaded without a drafter",
    )


def observe_mlx_provider(provider: Any):
    """Observed half of the MLX engine contract, co-located with ``describe_static``.

    Uses lazy imports for MLX/runtime probes so ``mlx_describe`` remains safe to
    import on pure-CPU hosts when only static contract functions are called.
    """
    from heylook_llm.config import MLXModelConfig, field_effect
    from heylook_llm.models._primitives.capabilities import (
        mlx_d512_sdpa_min_kl,
        mlx_has_native_gdn,
        mlx_sdpa_supports_window_size,
    )
    from heylook_llm.models._primitives.gated_delta import gdn_fused_conv_enabled
    from heylook_llm.models._primitives.gdp import (
        GatedDeltaProduct,
        gdp_inverse_kernel_enabled,
    )
    from heylook_llm.models._primitives.mxfp4 import (
        FP32OutputProjection,
        bf16_fp32_logits_kernel_enabled,
        expert_partition_reduce_kernel_enabled,
        mxfp4_sorted_kernel_enabled,
    )
    from heylook_llm.models._primitives.protocol import (
        is_native_drafter,
        is_native_model,
        model_runtime_capabilities,
        native_model_type,
    )
    from heylook_llm.providers.common import b1_runner, prompt_pass, vlm_engine
    from heylook_llm.providers.contract import Observed, Setting

    model = getattr(provider, "model", None)
    _is_native = is_native_model(model)
    _native_mt = native_model_type(model)
    _sdpa_win = bool(mlx_sdpa_supports_window_size())
    _d512_kl = mlx_d512_sdpa_min_kl()

    assignment = getattr(model, "_pipeline_assignment", None)
    if assignment is not None and getattr(assignment, "world_size", 1) > 1:
        pipeline_fact = Fact(
            value=(
                f"rank {assignment.rank}/{assignment.world_size} "
                f"(layers {assignment.start_layer}..{assignment.end_layer - 1} "
                f"of {assignment.total_layers})"
            ),
            provenance="observed",
            source="asymmetric MLX pipeline sharding across distributed ranks",
        )
    elif getattr(provider, "_pipeline_fallback_reason", None):
        pipeline_fact = Fact(
            value="single-node (fallback)",
            provenance="observed",
            source=provider._pipeline_fallback_reason,
        )
    else:
        pipeline_fact = Fact(
            value=None,
            provenance="not_applicable",
            source="single-node load",
        )

    ps = getattr(provider, "_prefix_snapshot_report", None)
    if ps is not None:
        prefix_snapshot_fact = Fact(
            value=f"{ps['filename']} ({ps['tokens']} tok)",
            provenance="observed",
            source=(
                f"preloaded {ps['tokens']}-token prefix snapshot into B=1 CoW PrefixCacheStore "
                f"({ps['layers']} layers, drafter={'yes' if ps.get('has_drafter') else 'no'})"
            ),
        )
    else:
        prefix_snapshot_fact = Fact(
            value=None,
            provenance="not_applicable",
            source="no prefix snapshot preloaded",
        )

    active_kernels: list[str] = []
    lm = getattr(model, "language_model", model)
    layers = getattr(getattr(lm, "model", lm), "layers", None) or ()
    if layers:
        if any(getattr(getattr(l, "experts", None), "_heylook_moe_fused_bound", False) for l in layers):
            active_kernels.append("gemma4_moe_fused")
        if any(getattr(getattr(l, "mlp", None), "_heylook_moe_fused_bound", False) for l in layers):
            active_kernels.append("qwen4_moe_fused")
        if any(getattr(getattr(l, "linear_attn", None), "_fused_in_proj_4", None) is not None for l in layers):
            active_kernels.append("fused_gdn_in_proj_4")
        elif any(getattr(getattr(l, "linear_attn", None), "_fused_qkv_z", None) is not None for l in layers):
            active_kernels.append("fused_gdn_in_proj_2x2")
        if any(getattr(getattr(l, "self_attn", None), "_fused_qkv", None) is not None for l in layers):
            active_kernels.append("fused_qkv")
        if any(getattr(getattr(l, "mlp", None), "_fused_gate_up", None) is not None for l in layers):
            active_kernels.append("fused_mlp")
        if any(getattr(l, "is_linear", False) and hasattr(l, "linear_attn") for l in layers):
            if gdn_fused_conv_enabled():
                active_kernels.append("gdn_fused_conv")
            if mlx_has_native_gdn():
                active_kernels.append("native_gdn")
        if gdp_inverse_kernel_enabled() and any(
            isinstance(getattr(l, "attention", None), GatedDeltaProduct) for l in layers
        ):
            active_kernels.append("gdp_inverse")
        if mxfp4_sorted_kernel_enabled() and any(
            hasattr(getattr(l, "ffn", None), "experts") for l in layers
        ):
            active_kernels.append("mxfp4_sorted")
        if expert_partition_reduce_kernel_enabled() and any(
            getattr(
                getattr(getattr(getattr(l, "ffn", None), "experts", None), "fc2", None),
                "parts",
                1,
            )
            > 1
            for l in layers
        ):
            active_kernels.append("expert_partition_reduce")
    if bf16_fp32_logits_kernel_enabled() and isinstance(
        getattr(lm, "lm_head", None), FP32OutputProjection
    ):
        active_kernels.append("bf16_fp32_logits")
    lm_caps = model_runtime_capabilities(lm) if lm is not None else None
    if _sdpa_win and (
        bool(getattr(lm_caps, "uses_sdpa_window_size", False))
        or any(
            int(getattr(getattr(l, "self_attn", None), "_heylook_sdpa_window_size", 0) or 0) > 0
            for l in layers
        )
    ):
        active_kernels.append("sdpa_window_size")
    extra_kernels_fn = getattr(lm, "observed_kernels", None)
    if callable(extra_kernels_fn):
        for tag in extra_kernels_fn() or ():
            if tag and tag not in active_kernels:
                active_kernels.append(str(tag))

    decoding: dict[str, Fact] = {
        "mode": Fact(
            value="autoregressive",
            provenance="observed",
            source="heylook B=1 autoregressive runner",
        ),
        "request_fields": Fact(
            value=None,
            provenance="observed",
            source="every sampler field reaches the sampler",
        ),
        "model_backend": Fact(
            value="native" if _is_native else "mlx_lm",
            provenance="observed",
            source=(
                f"heylook native pure-MLX model family ({_native_mt})"
                if _is_native and _native_mt
                else ("heylook native pure-MLX model family" if _is_native else "optional mlx-lm text loader")
            ),
        ),
        "mlx_build": Fact(
            value=_engine_build(),
            provenance="observed",
            source="active mlx distribution in this server process",
        ),
        "sdpa_window_size": Fact(
            value=_sdpa_win,
            provenance="observed",
            source="mx.fast.scaled_dot_product_attention native Metal window_size support",
        ),
        "sdpa_d512": Fact(
            value=(f"min_kl={_d512_kl}" if _d512_kl is not None else "default"),
            provenance="observed",
            source="MLX head_dim=512 SDPA kernel threshold (MLX_SDPA_D512_MIN_KL)",
        ),
        "kernels": Fact(
            value=active_kernels,
            provenance="observed",
            source="active load-time projection fusions and Metal fast paths on this loaded model",
        ),
        "runner": Fact(
            value="b1_runner",
            provenance="observed",
            source=(
                "heylook thin B=1 runner over heylook native model modules with zero-copy CoW prefix cache"
                if _is_native
                else "heylook thin B=1 runner with zero-copy CoW prefix cache"
            ),
        ),
        "continue_final_message": Fact(
            value="any_turn",
            provenance="observed",
            source="MLX autoregressive templates continue any trailing turn via continue_final_message",
        ),
        "min_branch_batch_size": Fact(
            value=2,
            provenance="observed",
            source="shared-prefix branch decode beats sequential B=1 with MTP starting at B=2 on native MLX",
        ),
        "pipeline": pipeline_fact,
        "prefix_snapshot": prefix_snapshot_fact,
    }

    cache: dict[str, Fact] = {}
    cache["warm_open_user_turn"] = Fact(
        value=True,
        provenance="observed",
        source="POST /v1/cache/warm supports open_final_user_turn on this autoregressive MLX model",
    )
    vision_strategy = provider._strategies.get("vision") if hasattr(provider, "_strategies") else None
    vc = getattr(vision_strategy, "_vision_cache", None)
    if provider._apc is not None:
        if prompt_pass.model_prefix_cache_supported(model):
            has_rec = prompt_pass.model_has_recurrent_cache(model)
            cache["reuse_mode"] = Fact(
                value="cow_prefix_recurrent" if has_rec else "cow_prefix",
                provenance="observed",
                source=(
                    "heylook CoW prefix cache with interval checkpoints for non-trimmable recurrent layers"
                    if has_rec
                    else "heylook zero-copy CoW prefix cache (deferred post-gen storage + lazy rotating fallback)"
                ),
            )
            cache["image_reuse"] = (
                Fact(
                    value=True,
                    provenance="observed",
                    source="heylook CoW prefix cache reuses image turns via semantic hash salt",
                )
                if provider.is_vlm
                else Fact(
                    value=None,
                    provenance="not_applicable",
                    source="text-only model (no vision tower)",
                )
            )
        else:
            cache["reuse_mode"] = Fact(
                value="uncached",
                provenance="observed",
                source="model cache layout is not snapshottable by CoW PrefixCacheStore",
            )
            cache["image_reuse"] = (
                Fact(
                    value=False,
                    provenance="observed",
                    source="prefix cache snapshots are inactive for this cache layout",
                )
                if provider.is_vlm
                else Fact(
                    value=None,
                    provenance="not_applicable",
                    source="text-only model (no vision tower)",
                )
            )
        cache["memory_budget_bytes"] = Fact(
            value=int(provider._apc.memory_max_bytes),
            provenance="observed",
            source=vlm_engine.APC_MEMORY_SOURCE,
        )
        if provider.is_vlm:
            from heylook_llm.providers.common.vision_feature_cache import (
                default_vision_cache_max_bytes,
            )

            vc_budget = int(vc._max_bytes) if vc is not None else int(default_vision_cache_max_bytes())
            cache["vision_cache_budget_bytes"] = Fact(
                value=vc_budget,
                provenance="observed",
                source="per-image VisionFeatureCache byte ceiling on this loaded VLM",
            )
        else:
            cache["vision_cache_budget_bytes"] = Fact(
                value=None,
                provenance="not_applicable",
                source="text-only model (no vision tower)",
            )

    settings_observed: dict[str, Setting] = {}
    spec_observed: dict[str, Fact] = {"in_force": _spec_in_force(provider)}
    if provider._draft is not None:
        drafter, _kind = provider._draft
        native_draft = is_native_drafter(drafter)
        spec_observed["drafter_backend"] = Fact(
            value="native" if native_draft else "unsupported",
            provenance="observed",
            source="heylook native pure-MLX drafter" if native_draft else "non-native drafter",
        )
        eff_bs = b1_runner._resolve_draft_block_size(
            drafter, provider.config.get("draft_block_size")
        )
        spec_observed["block_size"] = Fact(
            value=int(eff_bs),
            provenance="observed",
            source="resolved runtime draft block size (1 bonus + proposed draft tokens per round)",
        )
    else:
        spec_observed["drafter_backend"] = Fact(
            value=None, provenance="not_applicable", source="loaded without a drafter"
        )
        spec_observed["block_size"] = Fact(
            value=None, provenance="not_applicable", source="loaded without a drafter"
        )
        if getattr(provider, "drafter_skipped", None):
            spec_observed["drafter"] = Fact(
                value=None, provenance="observed", source=provider.drafter_skipped
            )
            spec_observed["type"] = Fact(
                value=None, provenance="observed", source=provider.drafter_skipped
            )
            settings_observed["draft_model_path"] = Setting(
                value=None,
                configured=None,
                auto=None,
                reason=provider.drafter_skipped,
                provenance="observed",
                effect=field_effect(MLXModelConfig.model_fields["draft_model_path"]),
            )
    if getattr(provider, "kv_bits_skipped", None):
        settings_observed["kv_bits"] = Setting(
            value=None,
            configured=provider.config.get("kv_bits"),
            auto=None,
            reason=provider.kv_bits_skipped,
            provenance="observed",
            effect=field_effect(MLXModelConfig.model_fields["kv_bits"]),
        )

    return Observed(
        loaded_template=provider.loaded_chat_template,
        settings=settings_observed,
        cache=cache,
        decoding=decoding,
        speculative=spec_observed,
    )
