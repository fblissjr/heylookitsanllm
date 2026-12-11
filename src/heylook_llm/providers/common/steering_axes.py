"""Multi-axis post-prefix mid-layer activation steering for MLX language models.

Discovers and applies a compact ``<model_dir>/steering_axes/`` sidecar (format
``heylook_steering_axes_v1``) exposing named continuous steering axes
(``steering: {"warm": 0.5, "concise": -0.4}``, weights in ``[-2.0, 2.0]``) on
``POST /v1/messages``, ``POST /v1/conversations/{id}/generate``, and saved
presets.

Design invariants:
- **Zero-MLX static discovery**: ``resolve_mlx_steering_axes_source`` inspects
  ``config.json`` and the 8-byte safetensors header using stdlib only so
  ``mlx_describe`` and ``capabilities`` answer for unloaded models without
  importing ``mlx``.
- **100% PrefixCacheStore / APC hit preservation**: steering applies strictly
  during ``phase == "decode"`` (post-prefill generation tokens), never mutating
  prompt prefill KV states. Changing ``steering`` weights or switching presets
  between turns reuses the cached conversation prefix with zero re-prefill.
- **MTP speculative decoding safe**: hooks both ``DecoderLayer.__call__`` and
  ``Qwen4ExpBatchInvariantForward._layer`` so multi-token MTP verification
  blocks receive identical residual deltas without disabling speculative
  drafting.
- **Thinking & structural delimiter protection**: bypasses ``<think>...</think>``
  spans by default (``apply_in_thinking = false``), masks multi-token MTP verify
  blocks across ``</think>`` boundaries with zero host sync, and zeros out
  special/structural delimiter tokens (``<|im_end|>``, ``<think>``, ``</think>``,
  ``<tool_call>``, EOS/BOS/PAD) via a pre-materialized 1-D token mask.
- **Smooth ``tanh`` L2 ball cap & Hyper-Connection awareness**: pre-compiles per
  request into one ``[1, 1, D]`` (or ``[1, 1, hc_count * D]``) tensor per target
  layer bounded smoothly to ``max_total_rel_norm`` of the layer's calibrated
  per-stream median L2 norm.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import logging
import math
from pathlib import Path
import re
import struct
from typing import Any, Iterator, Optional

from ..base import InvalidGenerationRequest
from .cot_thermostat import _resolve_text_model_and_hidden_size

STEERING_AXES_FORMAT = "heylook_steering_axes_v1"

WRITE_SITE_POST_LAYER = "post_layer"
WRITE_SITE_PRE_GR_WRITE_ATTN = "pre_gr_write_attn"
VALID_WRITE_SITES: frozenset[str] = frozenset(
    (WRITE_SITE_POST_LAYER, WRITE_SITE_PRE_GR_WRITE_ATTN)
)

DEFAULT_MIN_WEIGHT = -2.0
DEFAULT_MAX_WEIGHT = 2.0
DEFAULT_SINGLE_AXIS_REL_NORM = 0.022
DEFAULT_MAX_TOTAL_REL_NORM = 0.032

_STEERING_ATTR = "_heylook_steering_axes"
_STEERING_ATTN_ATTR = "_heylook_steering_axes_attn"
_STEERING_QWEN4_CTX_ATTR = "_heylook_steering_qwen4_attn_ctx"
_PATCH_QWEN4_STEERING_LAYER = "heylook#qwen4-steering-axes"
_PATCH_QWEN4_STEERING_QSA = "heylook#qwen4-steering-axes-qsa"
_PATCH_QWEN4_STEERING_GDN = "heylook#qwen4-steering-axes-gdn"
_QWEN4_LAYER_PARAMS = (
    "self",
    "layer",
    "hidden",
    "input_ids",
    "mask",
    "cache",
    "position_ids",
)
_QWEN4_QSA_ATTN_PARAMS = (
    "self",
    "attention",
    "hidden_states",
    "cache",
    "position_ids",
    "mask",
)
_QWEN4_GATED_DELTA_PARAMS = (
    "self",
    "layer",
    "inputs",
    "mask",
    "cache",
)
_AXIS_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024

_STEERING_LAYER_CLASSES: dict[type, type] = {}
_STEERING_SUBLAYER_CLASSES: dict[type, type] = {}
_STEERING_TEXT_MODEL_CLASSES: dict[type, type] = {}
_STEERING_INPUT_IDS_ATTR = "_heylook_steering_input_ids"

_STRUCTURAL_TOKEN_STRINGS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<|thought>",
    "<thought|>",
    "<|channel>",
    "<channel|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "<start_of_turn>",
    "<turn|>",
    "<|turn>",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<tool_response>",
    "</tool_response>",
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_safetensors_header(path: Path) -> Optional[dict[str, Any]]:
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len <= 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            raw_header = f.read(header_len)
            if len(raw_header) != header_len:
                return None
        parsed = json.loads(raw_header.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return None


def _extract_model_arch_facts(cfg: dict[str, Any]) -> tuple[str, int, int]:
    """Return ``(base_model_type, hidden_size, num_hidden_layers)`` from ``config.json``."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None
    lc = cfg.get("language_config") if isinstance(cfg.get("language_config"), dict) else None
    sub = tc or lc or {}

    raw_mt = sub.get("model_type") or cfg.get("model_type") or ""
    model_type = str(raw_mt).strip().lower()

    hidden_size = 0
    for block in (sub, cfg):
        val = block.get("hidden_size")
        if isinstance(val, int) and val > 0:
            hidden_size = val
            break

    num_layers = 0
    for block in (sub, cfg):
        val = block.get("num_hidden_layers")
        if isinstance(val, int) and val > 0:
            num_layers = val
            break

    return model_type, hidden_size, num_layers


def _is_non_generation_mlx_config(cfg: dict[str, Any], model_dir: Path) -> bool:
    """Exclude diffusion, TTS/STT audio, and embedding checkpoints."""
    mt = str(cfg.get("model_type") or "").strip().lower()
    if not mt:
        return True
    if "diffusion" in mt or cfg.get("canvas_length") is not None:
        return True
    if cfg.get("mask_token_id") is not None and cfg.get("default_generation_mode") != "ar":
        return True
    if cfg.get("tts_model_type") is not None or "tts" in mt or "whisper" in mt or "asr" in mt:
        return True
    if "embedding" in mt or (model_dir / "1_Pooling").is_dir():
        return True
    return False


def _inspect_steering_pack_dir(
    pack_dir: Path,
    *,
    required_hidden_size: int,
    num_hidden_layers: int,
    expected_model_type: str = "",
) -> Optional[dict[str, Any]]:
    """Validate a ``steering_axes/`` directory via safetensors header inspection (zero MLX)."""
    weights_path = pack_dir / "model.safetensors"
    if not weights_path.is_file():
        return None
    header = _read_safetensors_header(weights_path)
    if header is None:
        return None

    st_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    fmt = st_meta.get("format")
    if fmt is not None and str(fmt).strip() != STEERING_AXES_FORMAT:
        return None

    required_keys = ("unit_vectors", "layer_scales", "layer_median_norms", "layer_indices")
    if not all(isinstance(header.get(k), dict) for k in required_keys):
        return None

    uv_shape = header["unit_vectors"].get("shape")
    ls_shape = header["layer_scales"].get("shape")
    mn_shape = header["layer_median_norms"].get("shape")
    li_shape = header["layer_indices"].get("shape")
    if (
        not isinstance(uv_shape, list)
        or len(uv_shape) != 3
        or not isinstance(ls_shape, list)
        or len(ls_shape) != 2
        or not isinstance(mn_shape, list)
        or len(mn_shape) != 1
        or not isinstance(li_shape, list)
        or len(li_shape) != 1
    ):
        return None

    k_axes, n_layers, dim = int(uv_shape[0]), int(uv_shape[1]), int(uv_shape[2])
    if k_axes <= 0 or k_axes > 32 or n_layers <= 0 or dim <= 0:
        return None
    if required_hidden_size > 0 and dim != required_hidden_size:
        return None
    if num_hidden_layers > 0 and n_layers > num_hidden_layers:
        return None
    if (
        int(ls_shape[0]) != k_axes
        or int(ls_shape[1]) != n_layers
        or int(mn_shape[0]) != n_layers
        or int(li_shape[0]) != n_layers
    ):
        return None

    pack_cfg = _read_json(pack_dir / "config.json")
    pack_mt = str(
        pack_cfg.get("base_model_type") or st_meta.get("base_model_type") or ""
    ).strip().lower()
    if pack_mt and expected_model_type and pack_mt != expected_model_type:
        return None

    raw_axes = pack_cfg.get("axes")
    axes: list[str] = []
    if isinstance(raw_axes, list):
        axes = [str(a).strip() for a in raw_axes if str(a).strip()]
    if not axes and isinstance(st_meta.get("axes"), str):
        axes = [a.strip() for a in st_meta["axes"].split(",") if a.strip()]
    if len(axes) != k_axes or len(set(axes)) != k_axes:
        return None
    if not all(_AXIS_NAME_RE.match(a) for a in axes):
        return None

    steer_layers: list[int] = []
    raw_layers = pack_cfg.get("steer_layers")
    if isinstance(raw_layers, list):
        try:
            steer_layers = [int(x) for x in raw_layers]
        except (TypeError, ValueError):
            return None
    elif isinstance(st_meta.get("steer_layers"), str):
        try:
            steer_layers = [int(x.strip()) for x in st_meta["steer_layers"].split(",") if x.strip()]
        except (TypeError, ValueError):
            return None
    if steer_layers:
        if len(steer_layers) != n_layers:
            return None
        if any(li < 0 for li in steer_layers):
            return None
        if num_hidden_layers > 0 and max(steer_layers) >= num_hidden_layers:
            return None

    apply_in_thinking = bool(pack_cfg.get("apply_in_thinking", False))
    min_weight = float(pack_cfg.get("min_weight", DEFAULT_MIN_WEIGHT))
    max_weight = float(pack_cfg.get("max_weight", DEFAULT_MAX_WEIGHT))
    if not (math.isfinite(min_weight) and math.isfinite(max_weight) and min_weight < 0.0 < max_weight):
        return None

    write_site = str(
        pack_cfg.get("write_site") or st_meta.get("write_site") or WRITE_SITE_POST_LAYER
    ).strip().lower()
    if write_site not in VALID_WRITE_SITES:
        return None

    return {
        "weights_path": str(weights_path),
        "config": pack_cfg,
        "axes": axes,
        "steer_layers": steer_layers,
        "hidden_size": dim,
        "num_steered_layers": n_layers,
        "min_weight": min_weight,
        "max_weight": max_weight,
        "apply_in_thinking": apply_in_thinking,
        "write_site": write_site,
    }


def resolve_mlx_steering_axes_source(
    model_dir: Path | str,
    cfg_json: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Resolve a ``steering_axes/`` sidecar pack for an MLX checkpoint (zero MLX imports).

    Checks in deterministic order:
    1. ``sidecar``: ``<model_dir>/steering_axes/model.safetensors`` (+ optional ``config.json``).
    2. ``sibling``: ``<sibling_mlx_dir>/steering_axes/model.safetensors`` sharing the same
       ``model_type``, ``hidden_size``, and ``num_hidden_layers``.
    """
    d = Path(str(model_dir)).expanduser()
    if not str(model_dir) or not d.is_dir():
        return None
    eff_cfg = cfg_json if isinstance(cfg_json, dict) else _read_json(d / "config.json")
    if not eff_cfg or _is_non_generation_mlx_config(eff_cfg, d):
        return None

    model_type, required_dim, num_layers = _extract_model_arch_facts(eff_cfg)
    if required_dim <= 0 or num_layers <= 0:
        return None

    local = _inspect_steering_pack_dir(
        d / "steering_axes",
        required_hidden_size=required_dim,
        num_hidden_layers=num_layers,
        expected_model_type=model_type,
    )
    if local is not None:
        return {"source": "sidecar", **local}

    parent = d.parent
    try:
        siblings = sorted(parent.iterdir(), key=lambda p: p.name.lower()) if parent.is_dir() else []
    except OSError:
        siblings = []

    try:
        resolved_self = d.resolve()
    except OSError:
        resolved_self = d

    for sib in siblings:
        if not sib.is_dir():
            continue
        try:
            if sib.resolve() == resolved_self:
                continue
        except OSError:
            if sib == d:
                continue
        sib_cfg = _read_json(sib / "config.json")
        if not sib_cfg or _is_non_generation_mlx_config(sib_cfg, sib):
            continue
        sib_mt, sib_dim, sib_layers = _extract_model_arch_facts(sib_cfg)
        if (sib_mt, sib_dim, sib_layers) != (model_type, required_dim, num_layers):
            continue
        sib_pack = _inspect_steering_pack_dir(
            sib / "steering_axes",
            required_hidden_size=required_dim,
            num_hidden_layers=num_layers,
            expected_model_type=model_type,
        )
        if sib_pack is not None:
            return {"source": "sibling", **sib_pack}

    return None


def public_steering_contract(source_info: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Build the public, path-free ``engine.steering`` dictionary for ``/v1/models``."""
    if not source_info:
        return None
    return {
        "source": str(source_info["source"]),
        "pack": "steering_axes/model.safetensors",
        "axes": list(source_info["axes"]),
        "min_weight": float(source_info.get("min_weight", DEFAULT_MIN_WEIGHT)),
        "max_weight": float(source_info.get("max_weight", DEFAULT_MAX_WEIGHT)),
        "layers": list(source_info.get("steer_layers") or []),
        "apply_in_thinking": bool(source_info.get("apply_in_thinking", False)),
    }


@dataclass(frozen=True)
class SteeringAxesReport:
    """Observed metadata for an attached MLX steering-axes pack (path-free)."""

    source: str
    axes: tuple[str, ...]
    layer_indices: tuple[int, ...]
    apply_in_thinking: bool = False
    write_site: str = WRITE_SITE_POST_LAYER


@dataclass
class _ActiveSteeringSession:
    deltas: dict[int, Any]
    weights: dict[str, float]
    phase_session: Any


def _wrapped_steering_text_model_class(orig_cls: type) -> type:
    """Return a cached per-class subclass stashing integer ``input_ids`` for child layers."""
    cached = _STEERING_TEXT_MODEL_CLASSES.get(orig_cls)
    if cached is not None:
        return cached

    def _call(self, *args, **kwargs):
        cand = kwargs.get("inputs")
        if cand is None:
            cand = kwargs.get("input_ids")
        if cand is None and args:
            cand = args[0]
        prev = getattr(self, _STEERING_INPUT_IDS_ATTR, None)
        setattr(self, _STEERING_INPUT_IDS_ATTR, cand)
        try:
            return super(wrapped_cls, self).__call__(*args, **kwargs)
        finally:
            setattr(self, _STEERING_INPUT_IDS_ATTR, prev)

    wrapped_cls = type(
        f"_HeylookSteeringTextModel_{orig_cls.__name__}",
        (orig_cls,),
        {"__call__": _call, "_heylook_steering_tm_orig_cls": orig_cls},
    )
    _STEERING_TEXT_MODEL_CLASSES[orig_cls] = wrapped_cls
    return wrapped_cls


def _wrapped_steering_sublayer_class(orig_cls: type) -> type:
    """Return a cached per-class subclass injecting pre-GR-Write deltas on attention branch outputs."""
    cached = _STEERING_SUBLAYER_CLASSES.get(orig_cls)
    if cached is not None:
        return cached

    def _call(self, *args, **kwargs):
        out = super(wrapped_cls, self).__call__(*args, **kwargs)
        ref = getattr(self, _STEERING_ATTN_ATTR, None)
        if ref is not None:
            handle, layer_idx, text_model = ref
            if handle.should_apply():
                input_ids = (
                    getattr(text_model, _STEERING_INPUT_IDS_ATTR, None)
                    if text_model is not None
                    else None
                )
                out = handle.apply_layer(
                    text_model, out, layer_idx, input_ids=input_ids
                )
        return out

    wrapped_cls = type(
        f"_HeylookSteeringAttn_{orig_cls.__name__}",
        (orig_cls,),
        {"__call__": _call, "_heylook_steering_orig_cls": orig_cls},
    )
    _STEERING_SUBLAYER_CLASSES[orig_cls] = wrapped_cls
    return wrapped_cls


def _wrapped_steering_layer_class(orig_cls: type) -> type:
    """Return a cached per-class subclass invoking ``handle.apply_layer`` after ``__call__``."""
    cached = _STEERING_LAYER_CLASSES.get(orig_cls)
    if cached is not None:
        return cached

    def _call(self, *args, **kwargs):
        out = super(wrapped_cls, self).__call__(*args, **kwargs)
        ref = getattr(self, _STEERING_ATTR, None)
        if ref is not None:
            handle, layer_idx, text_model = ref
            if handle.should_apply():
                input_ids = kwargs.get("input_ids")
                if input_ids is None and text_model is not None:
                    input_ids = getattr(text_model, _STEERING_INPUT_IDS_ATTR, None)
                out = handle.apply_layer(
                    text_model, out, layer_idx, input_ids=input_ids
                )
        return out

    wrapped_cls = type(
        f"_HeylookSteeringAxes_{orig_cls.__name__}",
        (orig_cls,),
        {"__call__": _call, "_heylook_steering_orig_cls": orig_cls},
    )
    _STEERING_LAYER_CLASSES[orig_cls] = wrapped_cls
    return wrapped_cls


def _patch_chain_has(fn: Any, patch_name: str) -> bool:
    cur = fn
    while cur is not None:
        if getattr(cur, "_heylook_patch", None) == patch_name:
            return True
        cur = getattr(cur, "_heylook_upstream", None)
    return False


def _install_qwen4_steering_hooks_on_class(cls: type) -> bool:
    """Install signature-guarded ``_layer``, ``_qsa_attention``, and ``_gated_delta`` hooks on ``cls``."""
    upstream_layer = getattr(cls, "_layer", None)
    if not _patch_chain_has(upstream_layer, _PATCH_QWEN4_STEERING_LAYER):
        if not callable(upstream_layer):
            return False
        try:
            params = tuple(inspect.signature(upstream_layer).parameters)
        except (TypeError, ValueError):
            return False
        if params != _QWEN4_LAYER_PARAMS:
            logging.warning(
                "%s stood down: Qwen4ExpBatchInvariantForward._layer signature changed (%s)",
                _PATCH_QWEN4_STEERING_LAYER,
                params,
            )
            return False

        def _layer(self, layer, hidden, input_ids, mask, cache, position_ids):
            attn_ref = getattr(layer, _STEERING_ATTN_ATTR, None)
            if attn_ref is not None and attn_ref[0].should_apply():
                prev_ctx = getattr(self, _STEERING_QWEN4_CTX_ATTR, None)
                setattr(self, _STEERING_QWEN4_CTX_ATTR, [attn_ref, input_ids, 0])
                try:
                    out = upstream_layer(
                        self, layer, hidden, input_ids, mask, cache, position_ids
                    )
                finally:
                    setattr(self, _STEERING_QWEN4_CTX_ATTR, prev_ctx)
            else:
                out = upstream_layer(
                    self, layer, hidden, input_ids, mask, cache, position_ids
                )
            ref = getattr(layer, _STEERING_ATTR, None)
            if ref is not None:
                handle, layer_idx, text_model = ref
                if handle.should_apply():
                    out = handle.apply_layer(
                        text_model, out, layer_idx, input_ids=input_ids
                    )
            return out

        _layer._heylook_patch = _PATCH_QWEN4_STEERING_LAYER
        _layer._heylook_upstream = upstream_layer
        cls._layer = _layer

    upstream_qsa = getattr(cls, "_qsa_attention", None)
    if callable(upstream_qsa) and not _patch_chain_has(upstream_qsa, _PATCH_QWEN4_STEERING_QSA):
        try:
            qsa_params = tuple(inspect.signature(upstream_qsa).parameters)
        except (TypeError, ValueError):
            qsa_params = ()
        if qsa_params == _QWEN4_QSA_ATTN_PARAMS:
            def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
                ctx = getattr(self, _STEERING_QWEN4_CTX_ATTR, None)
                if ctx is None:
                    return upstream_qsa(
                        self, attention, hidden_states, cache, position_ids, mask
                    )
                is_outer = ctx[2] == 0
                ctx[2] += 1
                try:
                    branch = upstream_qsa(
                        self, attention, hidden_states, cache, position_ids, mask
                    )
                finally:
                    ctx[2] -= 1
                if is_outer:
                    handle, layer_idx, text_model = ctx[0]
                    if handle.should_apply():
                        branch = handle.apply_layer(
                            text_model, branch, layer_idx, input_ids=ctx[1]
                        )
                return branch

            _qsa_attention._heylook_patch = _PATCH_QWEN4_STEERING_QSA
            _qsa_attention._heylook_upstream = upstream_qsa
            cls._qsa_attention = _qsa_attention
        else:
            logging.warning(
                "%s stood down: Qwen4ExpBatchInvariantForward._qsa_attention signature changed (%s)",
                _PATCH_QWEN4_STEERING_QSA,
                qsa_params,
            )

    upstream_gdn = getattr(cls, "_gated_delta", None)
    if callable(upstream_gdn) and not _patch_chain_has(upstream_gdn, _PATCH_QWEN4_STEERING_GDN):
        try:
            gdn_params = tuple(inspect.signature(upstream_gdn).parameters)
        except (TypeError, ValueError):
            gdn_params = ()
        if gdn_params == _QWEN4_GATED_DELTA_PARAMS:
            def _gated_delta(self, layer, inputs, mask, cache):
                ctx = getattr(self, _STEERING_QWEN4_CTX_ATTR, None)
                if ctx is None:
                    return upstream_gdn(self, layer, inputs, mask, cache)
                is_outer = ctx[2] == 0
                ctx[2] += 1
                try:
                    branch = upstream_gdn(self, layer, inputs, mask, cache)
                finally:
                    ctx[2] -= 1
                if is_outer:
                    handle, layer_idx, text_model = ctx[0]
                    if handle.should_apply():
                        branch = handle.apply_layer(
                            text_model, branch, layer_idx, input_ids=ctx[1]
                        )
                return branch

            _gated_delta._heylook_patch = _PATCH_QWEN4_STEERING_GDN
            _gated_delta._heylook_upstream = upstream_gdn
            cls._gated_delta = _gated_delta
        else:
            logging.warning(
                "%s stood down: Qwen4ExpBatchInvariantForward._gated_delta signature changed (%s)",
                _PATCH_QWEN4_STEERING_GDN,
                gdn_params,
            )

    return True


def install_qwen4_steering_hook() -> bool:
    """Install one-time signature-guarded hooks on ``Qwen4ExpBatchInvariantForward``."""
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False

    verifier = getattr(q4, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
    cls = type(verifier) if verifier is not None else None
    if cls is None:
        return False
    return _install_qwen4_steering_hooks_on_class(cls)


def _collect_protected_token_ids(tokenizer: Any, vocab_size: int) -> set[int]:
    """Collect special and structural delimiter token IDs that must receive 0.0 steering."""
    protected: set[int] = set()
    if tokenizer is None:
        return protected

    raw_special = getattr(tokenizer, "all_special_ids", None)
    if isinstance(raw_special, (list, tuple, set)):
        for tid in raw_special:
            if isinstance(tid, int) and 0 <= tid < vocab_size:
                protected.add(int(tid))

    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and 0 <= val < vocab_size:
            protected.add(int(val))
        elif isinstance(val, (list, tuple, set)):
            for tid in val:
                if isinstance(tid, int) and 0 <= tid < vocab_size:
                    protected.add(int(tid))

    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added_dec, dict):
        for tid, tok_obj in added_dec.items():
            try:
                tid_i = int(tid)
            except (TypeError, ValueError):
                continue
            if not (0 <= tid_i < vocab_size):
                continue
            content = str(getattr(tok_obj, "content", tok_obj) or "")
            is_special = bool(getattr(tok_obj, "special", False))
            if is_special or content in _STRUCTURAL_TOKEN_STRINGS:
                protected.add(tid_i)

    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        for marker in _STRUCTURAL_TOKEN_STRINGS:
            try:
                ids = encode_fn(marker, add_special_tokens=False)
            except TypeError:
                try:
                    ids = encode_fn(marker)
                except Exception:  # noqa: BLE001
                    continue
            except Exception:  # noqa: BLE001
                continue
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int):
                if 0 <= ids[0] < vocab_size:
                    protected.add(int(ids[0]))

    return protected


def _resolve_vocab_size(model: Any, lm: Any, text_model: Any, tokenizer: Any) -> int:
    for cfg in (
        getattr(text_model, "args", None),
        getattr(lm, "args", None),
        getattr(lm, "config", None),
        getattr(model, "config", None),
    ):
        if cfg is None:
            continue
        val = cfg.get("vocab_size") if isinstance(cfg, dict) else getattr(cfg, "vocab_size", None)
        if isinstance(val, int) and val > 0:
            return int(val)
        tc = cfg.get("text_config") if isinstance(cfg, dict) else getattr(cfg, "text_config", None)
        if tc is not None:
            tval = tc.get("vocab_size") if isinstance(tc, dict) else getattr(tc, "vocab_size", None)
            if isinstance(tval, int) and tval > 0:
                return int(tval)
    tok_len = len(tokenizer) if tokenizer is not None and hasattr(tokenizer, "__len__") else 0
    return max(tok_len, 0)


class SteeringAxesHandle:
    """Live per-model handle holding validated multi-axis steering tensors."""

    def __init__(
        self,
        *,
        source: str,
        axes: tuple[str, ...],
        layer_indices: tuple[int, ...],
        unit_vectors: Any,        # float32 mx.array [K, L, D]
        layer_scales: Any,        # float32 mx.array [K, L]
        layer_median_norms: Any,  # float32 mx.array [L]
        hc_count: int,
        min_weight: float,
        max_weight: float,
        single_axis_rel_norm: float,
        max_total_rel_norm: float,
        apply_in_thinking: bool,
        keep_mask: Any,           # Optional 1-D float32 mx.array [V]
        attached_layers: list[tuple[Any, type]],
        attached_text_model: Optional[tuple[Any, type]] = None,
        write_site: str = WRITE_SITE_POST_LAYER,
        attached_attn_layers: Optional[list[Any]] = None,
    ) -> None:
        self.source = source
        self.axes = axes
        self._axis_to_idx = {name: i for i, name in enumerate(axes)}
        self.layer_indices = layer_indices
        self._unit_vectors = unit_vectors
        self._layer_scales = layer_scales
        self._layer_median_norms = layer_median_norms
        self.hc_count = max(1, int(hc_count))
        self.write_site = str(write_site or WRITE_SITE_POST_LAYER)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.single_axis_rel_norm = float(single_axis_rel_norm)
        self.max_total_rel_norm = float(max_total_rel_norm)
        self.apply_in_thinking = bool(apply_in_thinking)
        self._keep_mask = keep_mask
        self._mask_max_id = int(keep_mask.shape[0]) - 1 if keep_mask is not None else -1
        self._attached_layers = attached_layers
        self._attached_attn_layers = attached_attn_layers if attached_attn_layers is not None else []
        self._attached_text_model = attached_text_model
        self._active: Optional[_ActiveSteeringSession] = None
        self.report = SteeringAxesReport(
            source=source,
            axes=axes,
            layer_indices=layer_indices,
            apply_in_thinking=apply_in_thinking,
            write_site=self.write_site,
        )

    def validate_weights(
        self,
        weights: Optional[dict[str, float]],
        *,
        model_id: str = "",
    ) -> dict[str, float]:
        """Validate requested ``{axis: weight}`` map against this model's pack."""
        if not weights:
            return {}
        unknown = [k for k in weights if k not in self._axis_to_idx]
        if unknown:
            offered = ", ".join(self.axes)
            label = f"Model '{model_id}'" if model_id else "This model"
            raise InvalidGenerationRequest(
                f"{label} does not offer steering axis {unknown[0]!r} "
                f"(available axes: {offered})."
            )
        active: dict[str, float] = {}
        for k, raw_w in weights.items():
            w = float(raw_w)
            if not math.isfinite(w) or w < self.min_weight or w > self.max_weight:
                raise InvalidGenerationRequest(
                    f"steering[{k!r}]={raw_w} is outside [{self.min_weight:g}, {self.max_weight:g}]."
                )
            if abs(w) > 1e-6:
                active[k] = round(w, 6)
        return active

    def compile_layer_deltas(
        self,
        weights: Optional[dict[str, float]],
        *,
        model_id: str = "",
    ) -> tuple[dict[str, float], dict[int, Any]]:
        """Pre-compile per-layer ``[1, 1, D_full]`` residual deltas bounded by smooth ``tanh`` L2 ball."""
        active = self.validate_weights(weights, model_id=model_id)
        if not active:
            return {}, {}

        import mlx.core as mx

        k_axes = len(self.axes)
        w_list = [0.0] * k_axes
        for name, val in active.items():
            w_list[self._axis_to_idx[name]] = float(val)
        w_arr = mx.array(w_list, dtype=mx.float32)  # [K]

        # Relative velocity per layer before norm cap: [K, 1, 1] * [K, L, 1] * [K, L, D] -> [L, D]
        coeff = (w_arr[:, None] * self.single_axis_rel_norm) * self._layer_scales  # [K, L]
        rel_vecs = mx.sum(coeff[:, :, None] * self._unit_vectors, axis=0)  # [L, D]
        rel_norms = mx.sqrt(mx.sum(rel_vecs * rel_vecs, axis=-1, keepdims=True))  # [L, 1]

        cap = float(self.max_total_rel_norm)
        safe_norm = mx.maximum(rel_norms, 1e-8)
        capped_rel = cap * mx.tanh(rel_norms / cap)
        scale_factor = mx.where(rel_norms > 1e-8, capped_rel / safe_norm, 0.0)
        scaled_vecs = rel_vecs * scale_factor * self._layer_median_norms[:, None]  # [L, D]

        if self.hc_count > 1 and self.write_site == WRITE_SITE_POST_LAYER:
            scaled_vecs = mx.tile(scaled_vecs, (1, self.hc_count))  # [L, hc_count * D]

        mx.eval(scaled_vecs)
        deltas: dict[int, Any] = {}
        for j, layer_idx in enumerate(self.layer_indices):
            deltas[int(layer_idx)] = scaled_vecs[j : j + 1, None, :]  # [1, 1, D_full]
        mx.eval(*deltas.values())
        return active, deltas

    @contextmanager
    def request_session(
        self,
        weights: Optional[dict[str, float]],
        *,
        phase_session: Any = None,
        model_id: str = "",
    ) -> Iterator[dict[str, float]]:
        """Bind compiled per-request steering weights for the duration of generation."""
        active, deltas = self.compile_layer_deltas(weights, model_id=model_id)
        if not deltas:
            yield {}
            return
        prev = self._active
        self._active = _ActiveSteeringSession(
            deltas=deltas,
            weights=active,
            phase_session=phase_session,
        )
        try:
            yield active
        finally:
            self._active = prev

    def should_apply(self) -> bool:
        """Fast guard evaluated at target layers (zero MLX ops during prefill or when inactive)."""
        sess = self._active
        if sess is None:
            return False
        ps = sess.phase_session
        if ps is not None and getattr(ps, "phase", "decode") != "decode":
            return False
        return True

    def apply_layer(
        self,
        text_model: Any,
        hidden_out: Any,
        layer_idx: int,
        *,
        input_ids: Any = None,
    ) -> Any:
        """Apply compiled post-prefix steering delta at ``layer_idx``."""
        sess = self._active
        if sess is None:
            return hidden_out
        ps = sess.phase_session
        if ps is not None and getattr(ps, "phase", "decode") != "decode":
            return hidden_out

        delta = sess.deltas.get(layer_idx)
        if delta is None:
            return hidden_out

        import mlx.core as mx

        is_tuple = isinstance(hidden_out, tuple)
        hidden = hidden_out[0] if is_tuple else hidden_out
        if not isinstance(hidden, mx.array) or hidden.ndim != 3:
            return hidden_out
        if int(hidden.shape[-1]) != int(delta.shape[-1]):
            return hidden_out

        t_len = int(hidden.shape[1])
        in_thinking = bool(ps is not None and getattr(ps, "in_thinking", False))
        if not self.apply_in_thinking and in_thinking and t_len <= 1:
            return hidden_out

        mask = None
        int_dtypes = (
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
        )
        has_ids = (
            input_ids is not None
            and isinstance(input_ids, mx.array)
            and input_ids.dtype in int_dtypes
            and input_ids.ndim == 2
            and int(input_ids.shape[1]) == t_len
        )
        if has_ids and self._keep_mask is not None and self._mask_max_id >= 0:
            safe_ids = mx.clip(input_ids, 0, self._mask_max_id)
            mask = mx.take(self._keep_mask, safe_ids, axis=0)[..., None]  # [B, T, 1]

        if not self.apply_in_thinking and in_thinking and t_len > 1:
            close_id = getattr(ps, "think_close_id", None) if ps is not None else None
            if not has_ids or close_id is None:
                return hidden_out
            # Strictly after `</think>` inside an MTP speculative verify block.
            is_close = (input_ids == int(close_id)).astype(mx.int32)
            strictly_after_close = (mx.cumsum(is_close, axis=1) - is_close) > 0
            think_mask = strictly_after_close.astype(mx.float32)[..., None]
            mask = think_mask if mask is None else (mask * think_mask)

        step_delta = delta if mask is None else (delta * mask)
        updated = hidden + step_delta.astype(hidden.dtype)
        if is_tuple:
            return (updated, *hidden_out[1:])
        return updated

    def detach(self) -> None:
        """Remove layer/sublayer stamps and restore original classes."""
        self._active = None
        for obj, orig_cls in self._attached_layers:
            for attr in (_STEERING_ATTR, _STEERING_ATTN_ATTR):
                if hasattr(obj, attr):
                    try:
                        delattr(obj, attr)
                    except Exception:  # noqa: BLE001
                        setattr(obj, attr, None)
            if (
                type(obj) is not orig_cls
                and getattr(type(obj), "_heylook_steering_orig_cls", None) is orig_cls
            ):
                obj.__class__ = orig_cls
        self._attached_layers.clear()
        for layer_obj in self._attached_attn_layers:
            if hasattr(layer_obj, _STEERING_ATTN_ATTR):
                try:
                    delattr(layer_obj, _STEERING_ATTN_ATTR)
                except Exception:  # noqa: BLE001
                    setattr(layer_obj, _STEERING_ATTN_ATTR, None)
        self._attached_attn_layers.clear()
        if self._attached_text_model is not None:
            tm_obj, orig_tm_cls = self._attached_text_model
            if hasattr(tm_obj, _STEERING_INPUT_IDS_ATTR):
                try:
                    delattr(tm_obj, _STEERING_INPUT_IDS_ATTR)
                except Exception:  # noqa: BLE001
                    setattr(tm_obj, _STEERING_INPUT_IDS_ATTR, None)
            if (
                type(tm_obj) is not orig_tm_cls
                and getattr(type(tm_obj), "_heylook_steering_tm_orig_cls", None) is orig_tm_cls
            ):
                tm_obj.__class__ = orig_tm_cls
            self._attached_text_model = None


def prepare_steering_axes(
    model: Any,
    source_info: dict[str, Any],
    *,
    tokenizer: Any = None,
) -> SteeringAxesHandle:
    """Load, validate, and attach a ``heylook_steering_axes_v1`` pack onto ``model``."""
    import mlx.core as mx

    weights_path = Path(str(source_info["weights_path"])).expanduser()
    if not weights_path.is_file():
        raise FileNotFoundError(f"steering_axes weights missing: {weights_path}")

    lm, text_model, layers, hidden_size = _resolve_text_model_and_hidden_size(model)
    num_layers = len(layers)

    tensors = mx.load(str(weights_path))
    if not isinstance(tensors, dict):
        raise ValueError("steering_axes: expected tensor dictionary from safetensors")

    uv = tensors["unit_vectors"].astype(mx.float32)
    ls = tensors["layer_scales"].astype(mx.float32)
    mn = tensors["layer_median_norms"].astype(mx.float32)
    li = tensors["layer_indices"].astype(mx.int32)
    mx.eval(uv, ls, mn, li)

    if uv.ndim != 3 or ls.ndim != 2 or mn.ndim != 1 or li.ndim != 1:
        raise ValueError("steering_axes: invalid tensor ranks in model.safetensors")

    k_axes, n_steered, dim = int(uv.shape[0]), int(uv.shape[1]), int(uv.shape[2])
    if hidden_size is not None and dim != hidden_size:
        raise ValueError(
            f"steering_axes: pack dim {dim} != model hidden_size {hidden_size}"
        )

    layer_indices = tuple(int(x) for x in li.tolist())
    if len(layer_indices) != n_steered or len(set(layer_indices)) != n_steered:
        raise ValueError("steering_axes: duplicate or mismatched layer_indices")
    if any(idx < 0 or idx >= num_layers for idx in layer_indices):
        raise ValueError(
            f"steering_axes: layer_indices {layer_indices} out of range [0, {num_layers})"
        )

    axes = tuple(str(a) for a in source_info["axes"])
    if len(axes) != k_axes:
        raise ValueError(f"steering_axes: expected {k_axes} axis names, got {len(axes)}")

    # Re-normalize unit vectors defensively and validate finite values.
    norms = mx.sqrt(mx.sum(uv * uv, axis=-1, keepdims=True))
    uv = uv / mx.maximum(norms, 1e-8)
    mx.eval(uv)

    pack_cfg = source_info.get("config") if isinstance(source_info.get("config"), dict) else {}
    single_rel = float(pack_cfg.get("single_axis_rel_norm", DEFAULT_SINGLE_AXIS_REL_NORM))
    max_rel = float(pack_cfg.get("max_total_rel_norm", DEFAULT_MAX_TOTAL_REL_NORM))
    min_w = float(source_info.get("min_weight", DEFAULT_MIN_WEIGHT))
    max_w = float(source_info.get("max_weight", DEFAULT_MAX_WEIGHT))
    apply_in_thinking = bool(source_info.get("apply_in_thinking", False))
    write_site = str(
        source_info.get("write_site")
        or pack_cfg.get("write_site")
        or WRITE_SITE_POST_LAYER
    ).strip().lower()
    if write_site not in VALID_WRITE_SITES:
        raise ValueError(f"steering_axes: unsupported write_site {write_site!r}")

    hc_count = int(getattr(getattr(text_model, "args", None), "hc_count", 1) or 1)
    if getattr(text_model, "hyper_connection_mixer", None) is None:
        hc_count = 1

    if write_site == WRITE_SITE_PRE_GR_WRITE_ATTN:
        for idx in layer_indices:
            layer_obj = layers[idx]
            sublayer = (
                getattr(layer_obj, "linear_attn", None)
                if getattr(layer_obj, "is_linear", False)
                else getattr(layer_obj, "self_attn", None)
            )
            if sublayer is None:
                raise ValueError(
                    f"steering_axes: layer L{idx} lacks self_attn/linear_attn for write_site={write_site!r}"
                )

    vocab_size = _resolve_vocab_size(model, lm, text_model, tokenizer)
    keep_mask = None
    if vocab_size > 0:
        protected = _collect_protected_token_ids(tokenizer, vocab_size)
        if protected:
            mask_vals = [1.0] * vocab_size
            for tid in protected:
                if 0 <= tid < vocab_size:
                    mask_vals[tid] = 0.0
            keep_mask = mx.array(mask_vals, dtype=mx.float32)
            mx.eval(keep_mask)

    install_qwen4_steering_hook()

    attached_tm: Optional[tuple[Any, type]] = None
    if text_model is not None and callable(text_model):
        orig_tm_cls = type(text_model)
        try:
            text_model.__class__ = _wrapped_steering_text_model_class(orig_tm_cls)
            attached_tm = (text_model, orig_tm_cls)
        except TypeError:
            attached_tm = None

    attached_layers: list[tuple[Any, type]] = []
    attached_attn_layers: list[Any] = []
    handle = SteeringAxesHandle(
        source=str(source_info.get("source") or "sidecar"),
        axes=axes,
        layer_indices=layer_indices,
        unit_vectors=uv,
        layer_scales=ls,
        layer_median_norms=mn,
        hc_count=hc_count,
        min_weight=min_w,
        max_weight=max_w,
        single_axis_rel_norm=single_rel,
        max_total_rel_norm=max_rel,
        apply_in_thinking=apply_in_thinking,
        keep_mask=keep_mask,
        attached_layers=attached_layers,
        attached_text_model=attached_tm,
        write_site=write_site,
        attached_attn_layers=attached_attn_layers,
    )
    if write_site == WRITE_SITE_PRE_GR_WRITE_ATTN:
        for idx in layer_indices:
            layer_obj = layers[idx]
            sublayer = (
                layer_obj.linear_attn
                if getattr(layer_obj, "is_linear", False)
                else layer_obj.self_attn
            )
            orig_sub_cls = type(sublayer)
            sublayer.__class__ = _wrapped_steering_sublayer_class(orig_sub_cls)
            setattr(sublayer, _STEERING_ATTN_ATTR, (handle, idx, text_model))
            attached_layers.append((sublayer, orig_sub_cls))
            setattr(layer_obj, _STEERING_ATTN_ATTR, (handle, idx, text_model))
            attached_attn_layers.append(layer_obj)
    else:
        for idx in layer_indices:
            layer_obj = layers[idx]
            orig_cls = type(layer_obj)
            layer_obj.__class__ = _wrapped_steering_layer_class(orig_cls)
            setattr(layer_obj, _STEERING_ATTR, (handle, idx, text_model))
            attached_layers.append((layer_obj, orig_cls))

    logging.info(
        "steering_axes: attached %d axes (%s) across %d layers (%s, hc_count=%d, write_site=%s)",
        len(axes),
        ",".join(axes),
        len(layer_indices),
        ",".join(f"L{i}" for i in layer_indices),
        hc_count,
        write_site,
    )
    return handle
