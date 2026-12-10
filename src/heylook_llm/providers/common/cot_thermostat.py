"""Floor-safe Chain-of-Thought (CoT) activation thermostat for MLX models.

Applies a compact ``.safetensors`` sidecar (format ``heylook_cot_thermostat_v1``)
carrying calibrated unit directions and per-layer deadzone / benign-floor
thresholds ``(p05, med_b, p95, width, alpha)`` to target transformer layers
exclusively while the model is inside its reasoning block (``in_thinking``).

Design invariants:
- **Zero touch on visible answers & non-thinking turns**: once the closing
  thinking token (e.g. ``</think>``) is emitted -- or whenever thinking is off
  or ``scale == 0.0`` -- the thermostat is an exact zero-overhead bypass.
- **Benign floor clamp (Deepak §1)**: the post-edit projection along each
  direction never drops below ``p05`` of the benign calibration distribution,
  and inputs at or below ``p95`` sit in an exact deadzone (``g_t == 0``).
- **Quantized-model & MTP-speculative safe**: operates on BF16/FP32 residual
  activations (compatible with 4-bit, 8-bit, and NVFP4 checkpoints) and masks
  multi-token MTP verification blocks strictly at any ``</think>`` boundary
  with zero host synchronization.
- **Fail-closed loader**: rejects bad format tags, ``base_model_type``
  mismatches, out-of-range layers, shape mismatches, non-finite parameters,
  or inverted ``(p05, med_b, p95)`` bounds.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

def _resolve_model_types(model: Any) -> set[str]:
    """Collect declared ``model_type`` strings from a loaded MLX model."""
    found: set[str] = set()
    candidates = [
        getattr(model, "config", None),
        getattr(getattr(model, "language_model", None), "config", None),
    ]
    for cfg in candidates:
        if cfg is None:
            continue
        if isinstance(cfg, dict):
            mt = cfg.get("model_type")
            if isinstance(mt, str) and mt:
                found.add(mt)
            tc = cfg.get("text_config")
            if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
                found.add(tc["model_type"])
        else:
            mt = getattr(cfg, "model_type", None)
            if isinstance(mt, str) and mt:
                found.add(mt)
            tc = getattr(cfg, "text_config", None)
            if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
                found.add(tc["model_type"])
            elif tc is not None:
                tmt = getattr(tc, "model_type", None)
                if isinstance(tmt, str) and tmt:
                    found.add(tmt)
    return found


COT_THERMOSTAT_FORMAT = "heylook_cot_thermostat_v1"

_THERMOSTAT_ATTR = "_heylook_cot_thermostat"
_PATCH_QWEN4_LAYER = "heylook#qwen4-cot-thermostat"
_QWEN4_LAYER_PARAMS = (
    "self",
    "layer",
    "hidden",
    "input_ids",
    "mask",
    "cache",
    "position_ids",
)

_LAYER_CLASSES: dict[type, type] = {}


@dataclass(frozen=True)
class CotThermostatLayerSpec:
    """Validated per-layer floor-safe thermostat parameters."""

    layer_idx: int
    r_dir: Any  # Materialized 1-D float32 unit mx.array [D]
    p05: float
    med_b: float
    p95: float
    width: float
    alpha: float


@dataclass(frozen=True)
class CotThermostatReport:
    """Observed metadata for an MLX CoT thermostat (basename only)."""

    filename: str
    layer_indices: tuple[int, ...]
    scale: float
    base_model_type: str | None = None
    description: str | None = None


class CotThermostatSession:
    """Per-request thinking phase tracker for a :class:`CotThermostatHandle`."""

    def __init__(
        self,
        *,
        enabled: bool,
        starts_inside_thinking: bool,
        think_open_id: Optional[int],
        think_close_id: Optional[int],
        scale: float,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.starts_inside_thinking: bool = bool(starts_inside_thinking)
        self.in_thinking: bool = bool(enabled and starts_inside_thinking)
        self.active_in_prefill: bool = bool(self.in_thinking and scale > 0.0)
        self.phase: str = "prefill"
        self.think_open_id: Optional[int] = (
            int(think_open_id) if isinstance(think_open_id, int) else None
        )
        self.think_close_id: Optional[int] = (
            int(think_close_id) if isinstance(think_close_id, int) else None
        )

    def finish_prefill(self, first_tok: Optional[int] = None) -> None:
        """Transition from prompt prefill into decode and observe ``first_tok``."""
        self.phase = "decode"
        if first_tok is not None:
            self.observe_token(first_tok)

    def observe_token(self, tok: int) -> None:
        """Update ``in_thinking`` after a generated token is committed."""
        if not self.enabled:
            return
        tok_i = int(tok)
        if self.in_thinking:
            if self.think_close_id is not None and tok_i == self.think_close_id:
                self.in_thinking = False
        elif self.think_open_id is not None and tok_i == self.think_open_id:
            self.in_thinking = True

    def observe_tokens(self, toks: Iterable[int]) -> None:
        """Observe a sequence of committed tokens in emission order."""
        if not self.enabled:
            return
        for tok in toks:
            self.observe_token(tok)


def make_phase_session(criteria: Any, *, scale: float = 0.0) -> CotThermostatSession:
    """Build a standalone per-request thinking phase tracker from ``criteria``."""
    if criteria is None:
        return CotThermostatSession(
            enabled=False,
            starts_inside_thinking=False,
            think_open_id=None,
            think_close_id=None,
            scale=scale,
        )
    return CotThermostatSession(
        enabled=bool(getattr(criteria, "enable_thinking", True)),
        starts_inside_thinking=bool(getattr(criteria, "in_thinking", False)),
        think_open_id=getattr(criteria, "thinking_start_token_id", None),
        think_close_id=getattr(criteria, "thinking_end_token_id", None),
        scale=scale,
    )


def mix_thermostat_salt(
    salt: Optional[int],
    handle: Optional["CotThermostatHandle"],
    session: Optional[CotThermostatSession],
) -> Optional[int]:
    """Mix active thermostat prefill state into a prefix-cache ``extra_hash``.

    Returns ``salt`` unchanged when the thermostat is inactive during prefill
    (``scale == 0.0`` or non-thinking request), so stock prefix-cache hits stay
    unaffected while thinking-on vs. thinking-off prefixes never collide.
    """
    if handle is None or session is None or not session.active_in_prefill:
        return salt
    tag = f"{COT_THERMOSTAT_FORMAT}:{handle.filename}:{handle.scale:.6f}".encode("utf-8")
    digest = int.from_bytes(hashlib.blake2b(tag, digest_size=8).digest(), "little")
    base = 0 if salt is None else int(salt)
    return (base ^ digest) & ((1 << 63) - 1)


def _wrapped_layer_class(orig_cls: type) -> type:
    """Return a cached per-class subclass invoking ``handle.apply_layer`` after ``__call__``."""
    cached = _LAYER_CLASSES.get(orig_cls)
    if cached is not None:
        return cached

    def _call(self, *args, **kwargs):
        out = super(wrapped_cls, self).__call__(*args, **kwargs)
        ref = getattr(self, _THERMOSTAT_ATTR, None)
        if ref is not None:
            handle, layer_idx, text_model = ref
            if handle.should_apply():
                input_ids = kwargs.get("input_ids")
                if input_ids is None and len(args) >= 2:
                    cand = args[1]
                    if hasattr(cand, "ndim") and getattr(cand, "ndim", 0) == 2:
                        input_ids = cand
                out = handle.apply_layer(
                    text_model, out, layer_idx, input_ids=input_ids
                )
        return out

    wrapped_cls = type(
        f"_HeylookCotThermostat_{orig_cls.__name__}",
        (orig_cls,),
        {"__call__": _call, "_heylook_cot_orig_cls": orig_cls},
    )
    _LAYER_CLASSES[orig_cls] = wrapped_cls
    return wrapped_cls


def install_qwen4_batch_invariant_hook() -> bool:
    """Install a one-time signature-guarded hook on ``Qwen4ExpBatchInvariantForward._layer``.

    Qwen4 routes single-token decode and MTP speculative verification through
    ``Qwen4ExpBatchInvariantForward._model -> self._layer(...)``, bypassing
    ``Qwen4ExpDecoderLayer.__call__``. Stamping target layers with
    ``_THERMOSTAT_ATTR`` ensures models without a thermostat pay only a single
    ``getattr`` miss and experience zero behaviour change.
    """
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False

    verifier = getattr(q4, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
    cls = type(verifier) if verifier is not None else None
    if cls is None:
        return False

    upstream = getattr(cls, "_layer", None)
    if getattr(upstream, "_heylook_patch", None) == _PATCH_QWEN4_LAYER:
        return True
    if not callable(upstream):
        return False
    try:
        params = tuple(inspect.signature(upstream).parameters)
    except (TypeError, ValueError):
        return False
    if params != _QWEN4_LAYER_PARAMS:
        logging.warning(
            "%s stood down: Qwen4ExpBatchInvariantForward._layer signature changed (%s)",
            _PATCH_QWEN4_LAYER,
            params,
        )
        return False

    def _layer(self, layer, hidden, input_ids, mask, cache, position_ids):
        out = upstream(self, layer, hidden, input_ids, mask, cache, position_ids)
        ref = getattr(layer, _THERMOSTAT_ATTR, None)
        if ref is not None:
            handle, layer_idx, text_model = ref
            if handle.should_apply():
                out = handle.apply_layer(
                    text_model, out, layer_idx, input_ids=input_ids
                )
        return out

    _layer._heylook_patch = _PATCH_QWEN4_LAYER
    _layer._heylook_upstream = upstream
    cls._layer = _layer
    return True


class CotThermostatHandle:
    """Live handle holding validated layer specs and per-request phase state."""

    def __init__(
        self,
        *,
        filename: str,
        base_model_type: str | None,
        description: str | None,
        layers: dict[int, CotThermostatLayerSpec],
        attached_layers: list[tuple[Any, type]],
        scale: float,
    ) -> None:
        scale_f = float(scale)
        if not math.isfinite(scale_f) or scale_f < 0.0:
            raise ValueError(f"cot_thermostat_scale must be finite and >= 0.0, got {scale}")
        self.filename = filename
        self.base_model_type = base_model_type
        self.description = description
        self.layers = dict(layers)
        self._attached_layers = attached_layers
        self.scale: float = scale_f
        self._active_session: Optional[CotThermostatSession] = None
        self.report: CotThermostatReport = self._make_report(scale_f)

    def _make_report(self, scale_f: float) -> CotThermostatReport:
        return CotThermostatReport(
            filename=self.filename,
            layer_indices=tuple(sorted(self.layers.keys())),
            scale=scale_f,
            base_model_type=self.base_model_type,
            description=self.description,
        )

    def set_scale(self, scale: float) -> CotThermostatReport:
        """Live-adjust thermostat scale without reloading the model."""
        scale_f = float(scale)
        if not math.isfinite(scale_f) or scale_f < 0.0:
            raise ValueError(f"cot_thermostat_scale must be finite and >= 0.0, got {scale}")
        self.scale = scale_f
        self.report = self._make_report(scale_f)
        logging.info(
            "cot_thermostat: %s set to scale=%g (%d layers: %s)",
            self.filename,
            scale_f,
            len(self.layers),
            ",".join(f"L{i}" for i in self.report.layer_indices),
        )
        return self.report

    def should_apply(self) -> bool:
        """Fast guard evaluated at target layers (zero MLX ops when False)."""
        sess = self._active_session
        return self.scale > 0.0 and sess is not None and sess.in_thinking

    @contextmanager
    def request_session(
        self,
        *,
        enabled: bool,
        starts_inside_thinking: bool,
        think_open_id: Optional[int] = None,
        think_close_id: Optional[int] = None,
    ) -> Iterator[CotThermostatSession]:
        """Bind a per-request thinking phase tracker for the duration of generation."""
        sess = CotThermostatSession(
            enabled=enabled,
            starts_inside_thinking=starts_inside_thinking,
            think_open_id=think_open_id,
            think_close_id=think_close_id,
            scale=self.scale,
        )
        prev = self._active_session
        self._active_session = sess
        try:
            yield sess
        finally:
            self._active_session = prev

    @contextmanager
    def session_from_criteria(self, criteria: Any) -> Iterator[CotThermostatSession]:
        """Derive a per-request session from a ``ThinkingBudgetCriteria`` (or None)."""
        base = make_phase_session(criteria, scale=self.scale)
        with self.request_session(
            enabled=base.enabled,
            starts_inside_thinking=base.starts_inside_thinking,
            think_open_id=base.think_open_id,
            think_close_id=base.think_close_id,
        ) as sess:
            yield sess

    def apply_layer(
        self,
        text_model: Any,
        hidden_out: Any,
        layer_idx: int,
        *,
        input_ids: Any = None,
    ) -> Any:
        """Apply the floor-safe CoT thermostat to ``hidden_out`` at ``layer_idx``."""
        if not self.should_apply():
            return hidden_out
        spec = self.layers.get(layer_idx)
        if spec is None:
            return hidden_out

        import mlx.core as mx

        is_tuple = isinstance(hidden_out, tuple)
        hidden = hidden_out[0] if is_tuple else hidden_out
        if not isinstance(hidden, mx.array) or hidden.ndim != 3:
            return hidden_out

        r_dir = spec.r_dir
        hidden_dim = int(r_dir.shape[0])
        hc_count = int(getattr(getattr(text_model, "args", None), "hc_count", 1) or 1)
        mixer = getattr(text_model, "hyper_connection_mixer", None)
        is_hc = (
            hc_count > 1
            and mixer is not None
            and int(hidden.shape[-1]) == hc_count * hidden_dim
        )

        if is_hc:
            h_mixed = mixer(hidden).astype(mx.float32)
        elif int(hidden.shape[-1]) == hidden_dim:
            h_mixed = hidden.astype(mx.float32)
        else:
            return hidden_out

        proj = mx.sum(h_mixed * r_dir[None, None, :], axis=-1, keepdims=True)
        g_t = mx.clip((proj - spec.p95) / spec.width, 0.0, 1.0)

        sess = self._active_session
        if (
            sess is not None
            and sess.phase == "decode"
            and int(hidden.shape[1]) > 1
            and input_ids is not None
            and sess.think_close_id is not None
            and isinstance(input_ids, mx.array)
            and input_ids.ndim == 2
            and int(input_ids.shape[1]) == int(hidden.shape[1])
        ):
            # In a multi-token MTP verify block, tokens at or after `</think>`
            # must receive exact 0.0 steering to stay bit-exact with sequential decode.
            is_close = (input_ids == sess.think_close_id).astype(mx.int32)
            closed = mx.cumsum(is_close, axis=1) > 0
            g_t = mx.where(closed[..., None], 0.0, g_t)

        raw_step = (self.scale * spec.alpha) * g_t * mx.maximum(proj - spec.med_b, 0.0)
        # Hard benign-floor invariant (Deepak §1): post-edit projection >= p05.
        step = mx.minimum(raw_step, mx.maximum(proj - spec.p05, 0.0))
        delta_d = -(step * r_dir[None, None, :]).astype(hidden.dtype)
        updated = hidden + (mx.tile(delta_d, (1, 1, hc_count)) if is_hc else delta_d)

        if is_tuple:
            return (updated, *hidden_out[1:])
        return updated

    def detach(self) -> None:
        """Remove layer stamps and restore original layer classes."""
        self._active_session = None
        for layer, orig_cls in self._attached_layers:
            if hasattr(layer, _THERMOSTAT_ATTR):
                try:
                    delattr(layer, _THERMOSTAT_ATTR)
                except Exception:  # noqa: BLE001
                    setattr(layer, _THERMOSTAT_ATTR, None)
            if type(layer) is not orig_cls and getattr(type(layer), "_heylook_cot_orig_cls", None) is orig_cls:
                layer.__class__ = orig_cls
        self._attached_layers.clear()


def _resolve_text_model_and_hidden_size(model: Any) -> tuple[Any, Any, list[Any], int | None]:
    """Locate ``(lm, text_model, layers, hidden_size)`` on a loaded MLX model."""
    lm = getattr(model, "language_model", model)
    text_model = getattr(lm, "model", lm)
    layers = getattr(text_model, "layers", None)
    if layers is None:
        layers = getattr(lm, "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("cot_thermostat: model does not expose decoder layers")

    hidden_size: int | None = None
    for cfg in (
        getattr(text_model, "args", None),
        getattr(lm, "args", None),
        getattr(lm, "config", None),
        getattr(model, "config", None),
    ):
        if cfg is None:
            continue
        val = cfg.get("hidden_size") if isinstance(cfg, dict) else getattr(cfg, "hidden_size", None)
        if isinstance(val, int) and val > 0:
            hidden_size = int(val)
            break
        tc = cfg.get("text_config") if isinstance(cfg, dict) else getattr(cfg, "text_config", None)
        if tc is not None:
            tval = tc.get("hidden_size") if isinstance(tc, dict) else getattr(tc, "hidden_size", None)
            if isinstance(tval, int) and tval > 0:
                hidden_size = int(tval)
                break
    return lm, text_model, list(layers), hidden_size


def _require_finite_float(mapping: dict[str, Any], key: str, layer_idx: int) -> float:
    if key not in mapping:
        raise ValueError(f"cot_thermostat: layer L{layer_idx} missing required field {key!r}")
    val = float(mapping[key])
    if not math.isfinite(val):
        raise ValueError(f"cot_thermostat: layer L{layer_idx} field {key!r} is not finite: {val!r}")
    return val


def prepare_cot_thermostat(
    model: Any,
    thermostat_path: str | Path,
    *,
    scale: float = 1.0,
) -> CotThermostatHandle:
    """Validate, attach, and return a live-scalable :class:`CotThermostatHandle`."""
    import mlx.core as mx

    path = Path(str(thermostat_path)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"cot_thermostat_path does not exist or is not a file: {path}"
        )

    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f < 0.0:
        raise ValueError(f"cot_thermostat_scale must be finite and >= 0.0, got {scale}")

    loaded = mx.load(str(path), return_metadata=True)
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ValueError(f"cot_thermostat: expected safetensors with metadata at {path.name}")
    tensors, metadata = loaded
    metadata = metadata or {}

    raw_json = metadata.get("thermostat_json")
    payload: dict[str, Any] = {}
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except ValueError as exc:
            raise ValueError(
                f"cot_thermostat: invalid thermostat_json metadata in {path.name}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                f"cot_thermostat: thermostat_json in {path.name} must be a JSON object"
            )
        payload = parsed

    fmt = metadata.get("format") or payload.get("format")
    if fmt != COT_THERMOSTAT_FORMAT:
        raise ValueError(
            f"cot_thermostat: unsupported format {fmt!r} in {path.name} "
            f"(expected {COT_THERMOSTAT_FORMAT!r})"
        )

    base_model_type = metadata.get("base_model_type") or payload.get("model_type")
    if base_model_type:
        loaded_types = _resolve_model_types(model)
        if loaded_types and base_model_type not in loaded_types:
            raise ValueError(
                f"cot_thermostat: {path.name} targets base_model_type={base_model_type!r}, "
                f"but loaded model declares {sorted(loaded_types)}"
            )

    lm, text_model, model_layers, hidden_size = _resolve_text_model_and_hidden_size(model)
    n_layers = len(model_layers)

    layer_cfg_map = payload.get("layers_config") or payload.get("safety")
    if not isinstance(layer_cfg_map, dict) or not layer_cfg_map:
        raise ValueError(
            f"cot_thermostat: {path.name} defines no per-layer thermostat specs"
        )

    raw_layer_list = payload.get("layers")
    if raw_layer_list is not None:
        if not isinstance(raw_layer_list, list) or not raw_layer_list:
            raise ValueError(f"cot_thermostat: 'layers' in {path.name} must be a non-empty list")
        layer_indices = sorted({int(i) for i in raw_layer_list})
    else:
        layer_indices = sorted({int(k) for k in layer_cfg_map.keys()})

    specs: dict[int, CotThermostatLayerSpec] = {}
    eval_tensors: list[Any] = []
    for layer_idx in layer_indices:
        if layer_idx < 0 or layer_idx >= n_layers:
            raise ValueError(
                f"cot_thermostat: layer index {layer_idx} out of range for model with {n_layers} layers"
            )
        cfg_entry = layer_cfg_map.get(str(layer_idx))
        if not isinstance(cfg_entry, dict):
            raise ValueError(
                f"cot_thermostat: missing layer config for L{layer_idx} in {path.name}"
            )
        p05 = _require_finite_float(cfg_entry, "p05", layer_idx)
        med_b = _require_finite_float(cfg_entry, "med_b", layer_idx)
        p95 = _require_finite_float(cfg_entry, "p95", layer_idx)
        width = _require_finite_float(cfg_entry, "width", layer_idx)
        alpha = _require_finite_float(cfg_entry, "alpha", layer_idx)
        if width <= 0.0:
            raise ValueError(f"cot_thermostat: layer L{layer_idx} width must be > 0, got {width}")
        if alpha < 0.0:
            raise ValueError(f"cot_thermostat: layer L{layer_idx} alpha must be >= 0, got {alpha}")
        if not (p05 <= med_b <= p95):
            raise ValueError(
                f"cot_thermostat: layer L{layer_idx} bounds must satisfy p05 <= med_b <= p95 "
                f"(got p05={p05}, med_b={med_b}, p95={p95})"
            )

        tensor = tensors.get(f"layer.{layer_idx}.dir")
        if tensor is None:
            tensor = tensors.get(f"safety.L{layer_idx}.dir")
        if tensor is None:
            raise ValueError(
                f"cot_thermostat: missing direction tensor for L{layer_idx} in {path.name}"
            )
        if not isinstance(tensor, mx.array) or tensor.ndim != 1:
            raise ValueError(
                f"cot_thermostat: direction tensor for L{layer_idx} must be 1-D, "
                f"got shape {getattr(tensor, 'shape', None)}"
            )
        if hidden_size is not None and int(tensor.shape[0]) != hidden_size:
            raise ValueError(
                f"cot_thermostat: direction width mismatch for L{layer_idx}: "
                f"tensor={int(tensor.shape[0])}, model hidden_size={hidden_size}"
            )

        vec = tensor.astype(mx.float32)
        norm = mx.sqrt(mx.sum(vec * vec))
        mx.eval(norm)
        norm_f = float(norm.item())
        if not math.isfinite(norm_f) or norm_f <= 1e-8:
            raise ValueError(
                f"cot_thermostat: direction tensor for L{layer_idx} has zero or non-finite norm"
            )
        unit_vec = vec / norm_f
        eval_tensors.append(unit_vec)
        specs[layer_idx] = CotThermostatLayerSpec(
            layer_idx=layer_idx,
            r_dir=unit_vec,
            p05=p05,
            med_b=med_b,
            p95=p95,
            width=width,
            alpha=alpha,
        )

    # Materialize all unit directions at load time so worker threads never read
    # un-evaluated lazy MLX arrays from the load stream (.claude/rules/mlx.md).
    if eval_tensors:
        mx.eval(*eval_tensors)

    attached_layers: list[tuple[Any, type]] = []
    handle = CotThermostatHandle(
        filename=path.name,
        base_model_type=base_model_type,
        description=metadata.get("description") or payload.get("description"),
        layers=specs,
        attached_layers=attached_layers,
        scale=scale_f,
    )

    for layer_idx in sorted(specs.keys()):
        layer = model_layers[layer_idx]
        orig_cls = getattr(type(layer), "_heylook_cot_orig_cls", type(layer))
        wrapped_cls = _wrapped_layer_class(orig_cls)
        if type(layer) is not wrapped_cls:
            layer.__class__ = wrapped_cls
        setattr(layer, _THERMOSTAT_ATTR, (handle, layer_idx, text_model))
        attached_layers.append((layer, orig_cls))

    # Qwen4 single-token decode and MTP verify bypass DecoderLayer.__call__.
    if ".qwen4_exp." in type(lm).__module__:
        install_qwen4_batch_invariant_hook()

    logging.info(
        "cot_thermostat: loaded %s (scale=%g, %d layers: %s)",
        path.name,
        scale_f,
        len(specs),
        ",".join(f"L{i}" for i in handle.report.layer_indices),
    )
    return handle


__all__ = [
    "COT_THERMOSTAT_FORMAT",
    "CotThermostatHandle",
    "CotThermostatLayerSpec",
    "CotThermostatReport",
    "CotThermostatSession",
    "install_qwen4_batch_invariant_hook",
    "make_phase_session",
    "mix_thermostat_salt",
    "prepare_cot_thermostat",
]
