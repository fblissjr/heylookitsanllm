"""Is an MLX model served with vision? One resolver, two readers.

Every MLX model loads with mlx-vlm (plan W10), so this no longer picks a
library. It decides whether a model is SERVED WITH VISION: the template path
it renders on (``MLXProvider.is_vlm``) and the ``vision`` capability
``/v1/models`` advertises, which the provider's image guard reads through the
same answer, so the two cannot disagree.

The rule is library-aware: a model is served with vision only if it declares
vision AND mlx-vlm actually registers its ``model_type``; otherwise it is
served as text. That degrades a vision model mlx-vlm can't run as a VLM to
text instead of crashing at load.

Description lives in the registry; this resolution is deliberately separate --
modality detection has no library dependency, this does.

Until v2.0.89 the answer was a string, ``"mlx-vlm"`` or ``"mlx-lm"``, from
when those were two libraries; the second spelling outlived the dependency.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional


_logged_degradations: set[str] = set()


@lru_cache(maxsize=None)
def mlx_vlm_supports(model_type: str) -> bool:
    """Whether mlx-vlm registers a dedicated model class for ``model_type`` (i.e.
    can load it as a real VLM): lower-case, apply MODEL_REMAPPING, then try to
    import the module. Any failure (mlx-vlm absent, unknown type) is a clean False.

    We intentionally do NOT call ``mlx_vlm.utils.get_model_and_args`` here: it
    falls back to a ``text_only`` module (and resolves speculator/dflash aliases)
    rather than raising, so "it resolved" does not mean "loadable as a VLM" -- the
    direct module-import probe is the honest gate signal this router needs.

    Cached: what mlx-vlm registers cannot change inside one process, and this is
    now called per ROW by ``GET /v1/admin/models`` (not just once per load), where
    an uncached miss re-pays a failed import -- a filesystem search -- on every
    request. A hit is already free via ``sys.modules``; the cache is for the
    misses.

    It assumes mlx-vlm's AVAILABILITY is fixed for the process, which is true in
    production and not in a test that mocks the mlx tree partway through: one
    early probe under a mock would pin ``False`` for the session. Related scar,
    same shape: mocking ``mlx_vlm.generate.diffusion`` made ``_detect_diffusion``'s
    absent-dependency branch untestable. Nothing hits it today -- on Apple
    hardware ``mlx_mocks`` skips the patch entirely -- but clear the cache rather
    than debug it cold."""
    if not model_type:
        return False
    try:
        from heylook_llm.models.registry import NATIVE_VLM_MODEL_TYPES

        if model_type.lower() in NATIVE_VLM_MODEL_TYPES:
            return True
    except Exception:
        pass
    try:
        from . import mlx_vlm_adapter

        mt = mlx_vlm_adapter.model_remapping().get(model_type.lower(), model_type.lower())
        mlx_vlm_adapter.import_model_module(mt)
        return True
    except Exception:
        return False


def mlx_drafter_kind(config_data: Optional[dict]) -> Optional[str]:
    """The speculative kind (``"mtp"``, ``"dflash"``, ...) mlx-vlm runs this
    checkpoint as, when it is a standalone drafter, else None.

    A drafter is a ``model_type`` mlx-vlm's own drafter map names that
    mlx-vlm does not also serve as a model: ``laguna`` is in the map (its
    dflash drafter) and is a real model too, so the map alone would hide
    every laguna model. This is the folder ``mlx_vlm.convert --mtp`` or
    ``mlx_vlm.split_mtp`` writes (``qwen3_5_mtp``, no ``architectures``).
    Any failure, a mocked mlx-vlm included, is None."""
    cfg = config_data or {}
    if isinstance(cfg.get("dflash_config"), dict):
        return "dflash"
    mt = cfg.get("model_type")
    if not isinstance(mt, str):
        return None
    try:
        from heylook_llm.models.registry import (
            NATIVE_DRAFTER_KIND_BY_MODEL_TYPE,
            NATIVE_MODEL_TYPES,
        )

        native_kind = NATIVE_DRAFTER_KIND_BY_MODEL_TYPE.get(mt)
        if native_kind is not None and mt not in NATIVE_MODEL_TYPES:
            return native_kind
    except Exception:
        pass
    try:
        from . import mlx_vlm_adapter

        drafter_map = mlx_vlm_adapter.drafter_kind_by_model_type()
    except Exception:
        return None
    if not isinstance(drafter_map, dict):
        return None
    kind = drafter_map.get(mt)
    if not isinstance(kind, str) or mlx_vlm_supports(mt):
        return None
    return kind


def hidden_size(config_data: Optional[dict]) -> Optional[int]:
    """A config's hidden size, under ``text_config`` where it nests (a VLM,
    an mlx-vlm drafter), else at the top. None when absent."""
    cfg = config_data or {}
    size = (cfg.get("text_config") or {}).get("hidden_size", cfg.get("hidden_size"))
    return size if isinstance(size, int) and not isinstance(size, bool) else None


def drafter_target_hidden_size(config_data: Optional[dict]) -> Optional[int]:
    """The target hidden size a standalone drafter checkpoint expects, matching
    ``mlx_vlm.speculative.drafters.validate_drafter_compatibility``:
    ``backbone_hidden_size`` (``gemma4_assistant``), then ``target_hidden_size``,
    else ``hidden_size(config_data)``."""
    cfg = config_data or {}
    for key in ("backbone_hidden_size", "target_hidden_size"):
        size = cfg.get(key)
        if isinstance(size, int) and not isinstance(size, bool):
            return size
    return hidden_size(cfg)


def has_bundled_mlx_mtp(path: Path, config_data: Optional[dict] = None) -> bool:
    """Whether an MLX checkpoint bundles native ``mtp.*`` tensors that
    ``mlx_vlm.speculative.drafters.load_drafter`` can split and load in memory
    (mlx-vlm#2457).

    Delegates to mlx-vlm's own ``get_mtp_splitter`` and ``iter_selected`` so
    the family table and tensor-key predicate stay single-sourced upstream.
    Any failure (mocked mlx-vlm, missing/unreadable shard headers) is False."""
    if config_data is None:
        from ...modality_detect import read_model_config_json
        config_data = read_model_config_json(path)
    if not isinstance(config_data, dict) or not config_data:
        return False
    try:
        from heylook_llm.models.registry import has_bundled_native_mtp

        if has_bundled_native_mtp(path, config_data):
            return True
    except Exception:
        pass
    try:
        from . import mlx_vlm_adapter

        splitter = mlx_vlm_adapter.get_mtp_splitter(source_config=config_data)
        if splitter is None:
            return False
        tc = splitter.read_text_config(config_data)
        for _ in splitter.iter_selected(path, tc):
            return True
    except Exception:
        return False
    return False


def read_model_type(model_path: str) -> Optional[str]:
    """The ``model_type`` from a model dir's config.json, or None. Defensive --
    a missing/odd config (draft/MTP heads, sparse checkpoints) yields None."""
    from ...modality_detect import read_model_config_json  # shared, mtime-cached
    mt = (read_model_config_json(Path(model_path)) or {}).get("model_type")
    return mt if isinstance(mt, str) else None


def _modalities_of(config: dict) -> list:
    """Modalities from a config dict. Normally present (validated `model_dump`),
    but the provider also accepts a raw dict (tests, back-compat callers), so
    fall back to deriving from the legacy `vision` bool -- the same rule as
    `MLXModelConfig._resolve_modalities`, kept in sync deliberately."""
    return config.get("modalities") or (["text", "vision"] if config.get("vision") else ["text"])


def resolve_serves_vision(
    config: dict,
    model_type_getter: Callable[[], Optional[str]],
    *,
    vlm_supports: Callable[[str], bool] = mlx_vlm_supports,
) -> bool:
    """Whether this MLX model is served with vision.

    ``config``: the model's config dict (``modalities``/``vision``).
    Usually a validated ``model_dump()``, but the provider accepts raw dicts too,
    so modalities are read via :func:`_modalities_of`.
    ``model_type_getter``: lazy -- called only when a vision model must probe
    the mlx-vlm registry.

    The ``loader`` field that could force an answer was retired in plan W10
    stage 3.
    """
    # non-vision -> served as text.
    if "vision" not in _modalities_of(config):
        return False
    # vision: keep the historical vision->mlx-vlm default UNLESS we can POSITIVELY
    # prove mlx-vlm lacks the model_type. Uncertainty (config.json unreadable ->
    # model_type None) trusts the vision declaration rather than silently
    # degrading a working VLM.
    model_type = model_type_getter()
    if model_type is None:
        return True
    if vlm_supports(model_type):
        return True
    # Once per model_type per process. This used to run only at LOAD; it now runs
    # per row of every `GET /v1/admin/models`, and an unconditional INFO there
    # would repeat the same sentence forever without ever saying anything new.
    if model_type not in _logged_degradations:
        _logged_degradations.add(model_type)
        logging.info(
            "model_type %r declares vision but mlx-vlm has no vision model for "
            "it; serving it as text", model_type)
    return False


def serves_vision_for_config(provider: str, config: dict) -> Optional[bool]:
    """Whether an MLX model WOULD be served with vision, resolved WITHOUT
    loading it.

    ``MLXProvider.is_vlm`` is the same answer read off a live provider, and
    exists only for a resident model. This is the unloaded-model form, for
    callers that have a config and no process: the capability report on
    ``/v1/models`` and the admin row, and through them the live harnesses,
    which split MLX into text and vision arms.

    ``None`` for anything but ``"mlx"``: a gguf model's vision is its
    projector, answered from its own config.

    Pure over the config plus one mtime-cached read of the model dir's
    ``config.json`` -- no import of the model, no MLX. It agrees with the loaded
    provider by CONSTRUCTION: both call :func:`resolve_serves_vision` with the
    same two inputs.

    THAT AGREEMENT HAS A PRECONDITION, and it used to go unsaid: the config must
    carry a capability declaration. Validation always supplies one, but
    ``merge_discovered`` returns raw dicts and derivation happens later, so a
    config taken straight from the merge declares nothing -- and the ``auto``
    rule reads the declaration. Answering from its absence reports every
    model as text-only, silently. That is now refused rather than answered;
    see the guard below.
    """
    if provider != "mlx":
        return None
    # REFUSE AN UNRESOLVED DESCRIPTION rather than answer from its absence.
    #
    # The rule reads `modalities`, and `MLXModelConfig._resolve_modalities`
    # always populates it -- so `None` here does not mean "text-only", it means
    # this config never went through validation. Answering anyway returns
    # False (text) for EVERY model including vision ones, with no exception and no
    # log line: a confident wrong answer indistinguishable from a real one.
    #
    # Two sessions hit exactly that on 2026-09-08 by passing `merge_discovered`
    # output straight in (it returns raw dicts; derivation happens at
    # validation). It matters beyond a bad count: anything comparing a served
    # set before and after an edit calls this per model, so an unvalidated
    # snapshot on either side reports engine changes that never happened.
    #
    # Raise rather than warn -- this runs per row of GET /v1/admin/models, where a warning
    # is either noise or filtered, and no legitimate caller reaches it (the
    # production caller passes a validated config, and every existing test
    # states `modalities` explicitly).
    # NOT `_modalities_of(config) is None` -- that helper never returns None, it
    # falls back to the legacy `vision` bool and yields ["text"]. Writing the
    # check that way would have made this guard dead code that reads as a
    # guard, which is the failure this whole change is about. The honest test
    # is that NEITHER declaration is present: no `modalities`, no `vision`.
    declared = config.get("modalities") is not None or "vision" in config
    if not declared:
        raise ValueError(
            "serves_vision_for_config was given a config whose `modalities` "
            "is unresolved, which happens when the config has not been through "
            "MLXModelConfig validation (merge_discovered returns raw dicts). "
            "Answering would report every model as text-only. Validate first -- "
            "AppConfig(**merged) -- and pass that config."
        )
    return resolve_serves_vision(
        config, lambda: read_model_type(config.get("model_path", "") or ""))


# MLX VLM families whose mlx-vlm models + processors support video inputs
# (`pixel_values_videos` / `video_grid_thw`) on POST /v1/messages.
MLX_VIDEO_CHAT_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen4",
    "qwen4_exp",
    "qwen4_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen2_5_vl",
    "qwen2_vl",
})


def serves_video_for_config(provider: str, config: dict) -> bool:
    """Whether a chat model serves native ``type: "video"`` blocks on ``/v1/messages``.

    Derived from the same vision resolver + checkpoint video processor config
    so ``/v1/models`` (`capabilities` + `engine.vision.supports_video`) and
    ``MLXProvider``'s runtime video guard always agree by construction.
    """
    if provider != "mlx":
        return False
    if not serves_vision_for_config(provider, config):
        return False
    model_path = config.get("model_path")
    if not model_path:
        return False
    mt = read_model_type(str(model_path))
    if not mt or mt.lower() not in MLX_VIDEO_CHAT_MODEL_TYPES:
        return False
    d = Path(str(model_path)).expanduser()
    if (d / "video_preprocessor_config.json").is_file():
        return True
    proc_path = d / "processor_config.json"
    if proc_path.is_file():
        try:
            import json
            raw = json.loads(proc_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("video_processor"), dict):
                return True
        except Exception:
            pass
    return False
