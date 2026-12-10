# src/heylook_llm/providers/mlx_describe.py
"""MLX's static half of the engine contract (providers/contract.py).

Plain functions over the config and the model directory: never imports MLX,
never needs the model loaded. What only the loaded model can answer (the
prompt-cache verdict, the template body actually installed) is
MLXProvider.describe_observed().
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
    """The active ``mlx`` and ``mlx-vlm`` builds (including local overlays).

    Read from active overlay decisions and each distribution's own install
    record (direct_url.json / METADATA), never from uv.lock: the lock can say
    one thing while local overlays or the venv hold another. Constant for the
    life of the process, since the libraries are imported once.
    """
    from importlib import metadata
    from heylook_llm.mlx_overlay import (
        active_overlay_decisions,
        read_overlay_version,
        read_package_overlay_version,
    )

    decisions = active_overlay_decisions()
    parts = []
    for dist in ("mlx", "mlx-vlm"):
        dec = decisions.get(dist)
        if dec is not None and dec.action in ("canonical", "override", "pythonpath"):
            ov_ver = (
                read_overlay_version(dec.path)
                if dist == "mlx" and dec.path is not None
                else (
                    read_package_overlay_version(dec.path, dist)
                    if dec.path is not None
                    else None
                )
            )
            tag = dec.label or ov_ver or dec.action
            if ov_ver and dec.label:
                sha_head = dec.label.split(" ", 1)[0]
                if sha_head and sha_head in ov_ver:
                    rest = dec.label[len(sha_head):].strip()
                    tag = f"{ov_ver} {rest}".strip()
                else:
                    tag = f"{ov_ver}+{dec.label}"
            parts.append(f"{dist}@{tag} ({dec.action})")
            continue
        try:
            d = metadata.distribution(dist)
        except metadata.PackageNotFoundError:
            parts.append(f"{dist}@absent")
            continue
        label = d.version
        try:
            direct = json.loads(d.read_text("direct_url.json") or "{}")
            commit = (direct.get("vcs_info") or {}).get("commit_id")
            if commit:
                label = commit[:10]
        except (ValueError, TypeError):
            pass
        parts.append(f"{dist}@{label}")
    return " ".join(parts)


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
    """The context window an MLX checkpoint declares in its config.json:
    a top-level key first, then the nested ``text_config`` /
    ``language_config`` block VLM wrappers and Qwen-style MoE configs put
    the language head in. Cached per path: one file read per model per
    listing adds up, and checkpoints change only with a restart in practice."""
    import json
    try:
        with open(Path(model_path) / "config.json", encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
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
    files = [
        str(d / name)
        for name in TEMPLATE_INPUT_FILES + (
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "steering_axes/model.safetensors",
            "steering_axes/config.json",
        )
    ]
    source = cfg.get("chat_template_source")
    if isinstance(source, str) and ("/" in source or source.startswith("~")):
        files.append(str(Path(source).expanduser()))
    return StaticInputs(files=tuple(files), engine_build=_engine_build(),
                        config_digest=config_digest(cfg, written, derived))


def _template(model_id: str, cfg: dict) -> TemplateFacts:
    from heylook_llm import chat_template_files
    from heylook_llm.providers.common.template_info import SOURCE_FILES

    view = chat_template_files.view(model_id, "mlx", cfg)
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


def _steering(cfg: dict) -> Optional[dict]:
    from heylook_llm.providers.common.steering_axes import (
        public_steering_contract,
        resolve_mlx_steering_axes_source,
    )

    mp = cfg.get("model_path")
    if not mp:
        return None
    return public_steering_contract(resolve_mlx_steering_axes_source(mp))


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
                               derived=derived, engine_default="mlx-vlm")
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

    return EngineDescription(
        speculative=_speculative(cfg, derived, written),
        cache=_cache_static(),
        runtime=Fact(value="mlx-vlm", provenance="derived",
                     source="heylook thin B=1 runner over mlx-vlm models (BatchGenerator fallback for unsupported layouts/drafters/pipeline)"),
        context=ContextFacts(
            length=length_fact,
            running=Fact(provenance="not_applicable",
                         source="MLX has no fixed context allocation"),
        ),
        template=_template(model_id, cfg),
        settings=settings,
        thinking=_thinking(model_id, cfg),
        vision=_vision(model_id, cfg, config_obj),
        steering=_steering(cfg),
        decoding={
            "mode": Fact(provenance="unknown",
                         source="decided at load: mlx-vlm's own diffusion check on the loaded model"),
            "request_fields": Fact(provenance="unknown", source="decided at load, with the mode"),
            **(
                {
                    "pipeline": Fact(
                        value="/".join(str(r) for r in cfg["pipeline_ratios"]),
                        provenance="configured",
                        source=f"pipeline_ratios={list(cfg['pipeline_ratios'])} configured; rank assignment decided at load",
                    )
                }
                if isinstance(cfg.get("pipeline_ratios"), (list, tuple))
                and len(cfg["pipeline_ratios"]) > 1
                else {}
            ),
        },
    )


def _speculative(cfg: dict, derived: dict, written) -> dict:
    """What spec decode this model is set up to run, before load (the loaded
    model's answer is describe_observed's ``in_force``). The drafter's type
    is its config.json ``model_type``; the kind mlx-vlm runs it as is
    resolved at load."""
    from heylook_llm.modality_detect import read_model_config_json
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
        model_type = (read_model_config_json(path) or {}).get("model_type")
        t = Fact(value=model_type if isinstance(model_type, str) else None,
                 provenance="derived" if model_type else "unknown",
                 source="the drafter's config.json" if model_type
                 else "the drafter's config.json names no model_type")
    else:
        d = Fact(value=None, provenance=prov, source=(
            f"turned off in this model's {store_name(written)}; discovery found one"
            if found and set_here else
            "no neighbouring drafter folder whose name, less its last -segment, "
            "begins this model's"))
        t = Fact(value=None, provenance=prov, source="no drafter")
    return {"drafter": d, "type": t,
            "in_force": Fact(provenance="unknown", source="not loaded")}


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


def _vision(model_id: str, cfg: dict, config_obj: Any = None) -> Optional[dict]:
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

    d = _model_dir(cfg)
    model_cfg = _read_json_dict(d / "config.json")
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
        (vision_cfg, "default_output_length"),
    )

    view = chat_template_files.view(model_id, "mlx", cfg)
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
    )


def _thinking(model_id: str, cfg: dict):
    """The in-force template's thinking controls (plan W2): rendered from
    the template, never listed. Null when there is no template to judge.
    ``template`` names the file they were read from (the same ladder load()
    walks: override > chat_template.jinja > tokenizer_config > chat_template.json)."""
    from heylook_llm import chat_template_files
    from heylook_llm.providers.common.template_info import SOURCE_FILES
    from heylook_llm.thinking_controls import detect

    from heylook_llm.capabilities import template_supports_thinking_budget

    view = chat_template_files.view(model_id, "mlx", cfg)
    controls = detect(view.template)
    if controls is None:
        return None
    budget = None
    if controls.get("switch"):
        # The same marker check the thinking_budget capability reads.
        enforced = template_supports_thinking_budget(str(cfg.get("model_path") or ""))
        budget = {"enforced": enforced, "reason": (
            "heylook's MLX engine closes the thinking block with one forced token"
            if enforced else
            "the template's thinking markers were not found, so no cap can be forced")}
    return {**controls, "template": SOURCE_FILES.get(view.origin) or public_value(view.origin),
            "budget": budget}


def _cache_static() -> dict:
    """The prefix cache (vlm_engine: mlx-vlm's APC, in memory), as far as is
    knowable before load. Mode, image reuse and the byte budget depend on the
    loaded model and the machine; describe_observed fills them in."""
    from heylook_llm.providers.common import vlm_engine

    return {
        "reuse": Fact(value="prefix cache across requests", provenance="derived",
                      source="heylook CoW prefix cache on B=1 runner (mlx-vlm APC on BatchGenerator fallback), held in memory per loaded model"),
        "reuse_mode": Fact(provenance="unknown",
                           source=("decided at load from the runner and cache layers: "
                                   "cow_prefix / cow_prefix_recurrent on B=1 runner, or "
                                   "checkpoints / blocks on BatchGenerator fallback")),
        "image_reuse": Fact(provenance="unknown",
                            source="decided at load with the reuse mode"),
        "checkpoint_interval": Fact(value=vlm_engine.APC_CHECKPOINT_INTERVAL_TOKENS, provenance="derived",
                                    source="vlm_engine.APC_CHECKPOINT_INTERVAL_TOKENS"),
        "checkpoint_captures": Fact(value=vlm_engine.APC_CHECKPOINT_CAPTURES, provenance="derived",
                                    source=("vlm_engine.APC_CHECKPOINT_CAPTURES: snapshots per request "
                                            "near the prompt end, plus coarse interior checkpoints "
                                            "(vlm_engine.APC_INTERIOR_STRIDE_TOKENS / APC_INTERIOR_MAX_CAPTURES) "
                                            "and one where a leading system prompt ends, found from the template in force")),
        "checkpoint_entries": Fact(value=vlm_engine.APC_CHECKPOINT_ENTRIES, provenance="derived",
                                   source=("vlm_engine.APC_CHECKPOINT_ENTRIES: snapshots kept across "
                                           "requests; on long prompts the byte budget can evict "
                                           "before this count")),
        "memory_budget_bytes": Fact(provenance="unknown",
                                    source=vlm_engine.APC_MEMORY_SOURCE + ", sized at load"),
        "disk": Fact(value=False, provenance="derived",
                     source="the prefix cache's disk tier is off: it would write prompt-derived state to disk"),
    }
