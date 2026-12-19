"""Unit tests for self-contained `heylook_llm.models._primitives.lora`."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from helpers.metal import require_metal

REPO_ROOT = Path(__file__).resolve().parents[2]
LORA_PATH = REPO_ROOT / "src" / "heylook_llm" / "models" / "_primitives" / "lora.py"


def _make_toy_vlm(mx, nn, *, quantize: bool = False):
    class _Block(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=True)

        def __call__(self, x):
            return self.o_proj(self.q_proj(x))

    class _LM(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.embed_tokens = nn.Embedding(16, d)
            self.layers = [_Block(d), _Block(d)]
            self.lm_head = nn.Linear(d, 16, bias=False)

        def __call__(self, ids):
            h = self.embed_tokens(ids)
            for layer in self.layers:
                h = layer(h)
            return self.lm_head(h)

    class _ToyVLM(nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.config: dict = {}
            self.language_model = _LM(d)
            self.vision_tower = nn.Linear(d, d, bias=False)

        def __call__(self, ids):
            return self.language_model(ids)

    model = _ToyVLM(32)
    if quantize:
        nn.quantize(model.language_model, group_size=32, bits=4)
    mx.eval(model.parameters())
    return model


@pytest.mark.unit
def test_lora_module_obeys_models_decoupling_invariants():
    """AST guard (CPU-only): zero mlx_vlm/providers imports, reuses .moe SwitchLinear."""
    source = LORA_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(LORA_PATH))
    imported_from_moe: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mlx_vlm"), alias.name
                assert not alias.name.startswith("heylook_llm.providers"), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("mlx_vlm"), mod
            assert not mod.startswith("heylook_llm.providers"), mod
            if node.level == 1 and mod == "moe":
                imported_from_moe.update(a.name for a in node.names)
    assert {"SwitchLinear", "QuantizedSwitchLinear"} <= imported_from_moe


@pytest.mark.unit
def test_lora_linear_forward_and_fuse_float_and_quantized():
    mx = require_metal("LoRALinear requires MLX Metal")
    import mlx.nn as nn
    from heylook_llm.models._primitives.lora import LoRALinear

    mx.random.seed(0)
    x = mx.random.normal((2, 32))

    # Float Linear with bias
    base = nn.Linear(32, 32, bias=True)
    lora = LoRALinear.from_base(base, r=4, dropout=0.0, scale=2.0)
    lora.lora_a = mx.random.normal((32, 4)) * 0.1
    lora.lora_b = mx.random.normal((4, 32)) * 0.1
    y_lora = lora(x)
    y_fused = lora.fuse(dequantize=True)(x)
    mx.eval(y_lora, y_fused)
    assert mx.allclose(y_lora, y_fused, atol=1e-4).item()

    # QuantizedLinear
    qbase = nn.QuantizedLinear.from_linear(base, group_size=32, bits=4)
    qlora = LoRALinear.from_base(qbase, r=4, dropout=0.0, scale=2.0)
    qlora.lora_a = lora.lora_a
    qlora.lora_b = lora.lora_b
    qy_lora = qlora(x)
    qy_fused_fp = qlora.fuse(dequantize=True)(x)
    qfused_q = qlora.fuse(dequantize=False)
    mx.eval(qy_lora, qy_fused_fp, qfused_q.parameters())
    assert isinstance(qfused_q, nn.QuantizedLinear)
    assert mx.allclose(qy_lora, qy_fused_fp, atol=1e-4).item()


@pytest.mark.unit
def test_dora_linear_forward_and_fuse_float_and_quantized():
    mx = require_metal("DoRALinear requires MLX Metal")
    import mlx.nn as nn
    from heylook_llm.models._primitives.lora import DoRALinear

    mx.random.seed(1)
    x = mx.random.normal((2, 32))
    base = nn.Linear(32, 32, bias=True)
    dora = DoRALinear.from_base(base, r=4, dropout=0.0, scale=1.5)
    dora.lora_a = mx.random.normal((32, 4)) * 0.1
    dora.lora_b = mx.random.normal((4, 32)) * 0.1
    y_dora = dora(x)
    y_fused = dora.fuse(dequantize=True)(x)
    mx.eval(y_dora, y_fused)
    assert mx.allclose(y_dora, y_fused, atol=1e-4).item()

    qbase = nn.QuantizedLinear.from_linear(base, group_size=32, bits=4)
    qdora = DoRALinear.from_base(qbase, r=4, dropout=0.0, scale=1.5)
    qdora.lora_a = dora.lora_a
    qdora.lora_b = dora.lora_b
    qy = qdora(x)
    qy_fp = qdora.fuse(dequantize=True)(x)
    qf = qdora.fuse(dequantize=False)
    mx.eval(qy, qy_fp, qf.parameters())
    assert isinstance(qf, nn.QuantizedLinear)
    assert mx.allclose(qy, qy_fp, atol=1e-4).item()


@pytest.mark.unit
def test_lora_and_dora_embedding_forward_as_linear_and_fuse():
    mx = require_metal("LoRAEmbedding/DoRAEmbedding requires MLX Metal")
    import mlx.nn as nn
    from heylook_llm.models._primitives.lora import DoRAEmbedding, LoRAEmbedding

    mx.random.seed(2)
    ids = mx.array([0, 3, 7])
    h = mx.random.normal((2, 32))
    emb = nn.Embedding(16, 32)

    le = LoRAEmbedding.from_base(emb, r=4, dropout=0.0, scale=1.5)
    le.lora_a = mx.random.normal((16, 4)) * 0.1
    le.lora_b = mx.random.normal((4, 32)) * 0.1
    fused_le = le.fuse(dequantize=True)
    mx.eval(le(ids), fused_le(ids), le.as_linear(h), fused_le.as_linear(h))
    assert mx.allclose(le(ids), fused_le(ids), atol=1e-4).item()
    assert mx.allclose(le.as_linear(h), fused_le.as_linear(h), atol=1e-4).item()

    qemb = nn.QuantizedEmbedding.from_embedding(emb, group_size=32, bits=4)
    qle = LoRAEmbedding.from_base(qemb, r=4, dropout=0.0, scale=1.5)
    assert isinstance(qle.fuse(dequantize=False), nn.QuantizedEmbedding)

    de = DoRAEmbedding.from_base(emb, r=4, dropout=0.0, scale=1.5)
    de.lora_a = le.lora_a
    de.lora_b = le.lora_b
    fused_de = de.fuse()
    mx.eval(de(ids), fused_de(ids), de.as_linear(h), fused_de.as_linear(h))
    assert mx.allclose(de(ids), fused_de(ids), atol=1e-4).item()
    assert mx.allclose(de.as_linear(h), fused_de.as_linear(h), atol=1e-4).item()

    with pytest.raises(ValueError, match="quantization"):
        DoRAEmbedding.from_base(qemb, r=4)


@pytest.mark.unit
def test_lora_switch_linear_forward_and_fuse_float_and_quantized():
    mx = require_metal("LoRASwitchLinear requires MLX Metal")
    from heylook_llm.models._primitives.lora import LoRASwitchLinear
    from heylook_llm.models._primitives.moe import QuantizedSwitchLinear, SwitchLinear

    mx.random.seed(3)
    x = mx.random.normal((2, 1, 1, 32))
    indices = mx.array([[0, 2], [1, 3]], dtype=mx.uint32)

    sw = SwitchLinear(32, 32, num_experts=4, bias=True)
    lsw = LoRASwitchLinear.from_base(sw, r=4, dropout=0.0, scale=2.0)
    lsw.lora_a = mx.random.normal((4, 4, 32)) * 0.1
    lsw.lora_b = mx.random.normal((4, 32, 4)) * 0.1
    y_lsw = lsw(x, indices)
    y_fused = lsw.fuse(dequantize=True)(x, indices)
    mx.eval(y_lsw, y_fused)
    assert mx.allclose(y_lsw, y_fused, atol=1e-4).item()

    qsw = sw.to_quantized(group_size=32, bits=4, mode="affine")
    qlsw = LoRASwitchLinear.from_base(qsw, r=4, dropout=0.0, scale=2.0)
    qlsw.lora_a = lsw.lora_a
    qlsw.lora_b = lsw.lora_b
    qy_lsw = qlsw(x, indices)
    qy_fused = qlsw.fuse(dequantize=True)(x, indices)
    qf = qlsw.fuse(dequantize=False)
    mx.eval(qy_lsw, qy_fused, qf.parameters())
    assert isinstance(qf, QuantizedSwitchLinear)
    assert mx.allclose(qy_lsw, qy_fused, atol=1e-4).item()


@pytest.mark.unit
@pytest.mark.parametrize("fine_tune_type", ["lora", "dora"])
def test_apply_lora_layers_modern_keys_and_num_layers(tmp_path: Path, fine_tune_type: str):
    mx = require_metal("apply_lora_layers requires MLX Metal")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from heylook_llm.models._primitives.lora import (
        DoRALinear,
        LoRALinear,
        apply_lora_layers,
    )

    mx.random.seed(10)
    ids = mx.array([[1, 2, 3]])
    model = _make_toy_vlm(mx, nn)
    baseline = model(ids)
    mx.eval(baseline)

    # 1. Explicit keys path
    adapter_dir = tmp_path / f"{fine_tune_type}_keys"
    adapter_dir.mkdir()
    cfg = {
        "fine_tune_type": fine_tune_type,
        "lora_parameters": {
            "rank": 4,
            "scale": 2.0,
            "dropout": 0.0,
            "keys": ["language_model.layers.0.q_proj"],
        },
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    weights = {
        "language_model.layers.0.q_proj.lora_a": mx.ones((32, 4)) * 0.25,
        "language_model.layers.0.q_proj.lora_b": mx.ones((4, 32)) * 0.25,
    }
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), weights)

    apply_lora_layers(model, adapter_dir)
    expected_cls = DoRALinear if fine_tune_type == "dora" else LoRALinear
    assert isinstance(model.language_model.layers[0].q_proj, expected_cls)
    assert isinstance(model.language_model.layers[1].q_proj, nn.Linear)
    assert model.config["lora"] == cfg
    adapted = model(ids)
    mx.eval(adapted)
    assert not mx.allclose(baseline, adapted, atol=1e-4).item()

    # 2. num_layers auto-discovery path (last 1 layer only)
    model2 = _make_toy_vlm(mx, nn)
    auto_dir = tmp_path / f"{fine_tune_type}_auto"
    auto_dir.mkdir()
    cfg2 = {
        "fine_tune_type": fine_tune_type,
        "num_layers": 1,
        "lora_parameters": {"rank": 4, "scale": 1.0, "dropout": 0.0},
    }
    (auto_dir / "adapter_config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    mx.save_safetensors(
        str(auto_dir / "adapters.safetensors"),
        {"language_model.layers.1.q_proj.lora_b": mx.ones((4, 32)) * 0.1},
    )
    apply_lora_layers(model2, auto_dir)
    assert isinstance(model2.language_model.layers[0].q_proj, nn.Linear)
    assert isinstance(model2.language_model.layers[1].q_proj, expected_cls)
    assert dict(tree_flatten(model2.trainable_parameters()))


@pytest.mark.unit
def test_apply_lora_layers_legacy_rank_alpha_and_full_finetune(tmp_path: Path):
    mx = require_metal("apply_lora_layers requires MLX Metal")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from heylook_llm.models._primitives.lora import LoRaLayer, apply_lora_layers

    mx.random.seed(20)
    ids = mx.array([[0, 1]])

    # Legacy rank/alpha adapter
    model = _make_toy_vlm(mx, nn)
    baseline = model(ids)
    mx.eval(baseline)

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "adapter_config.json").write_text(
        json.dumps({"rank": 4, "alpha": 8.0, "dropout": 0.0}), encoding="utf-8"
    )
    mx.save_safetensors(
        str(legacy_dir / "weights.safetensors"),
        {
            "language_model.layers.0.q_proj.A": mx.ones((32, 4)) * 0.2,
            "language_model.layers.0.q_proj.B": mx.ones((4, 32)) * 0.2,
        },
    )
    apply_lora_layers(model, legacy_dir)
    assert isinstance(model.language_model.layers[0].q_proj, LoRaLayer)
    # lm_head and vision_tower stay untouched
    assert isinstance(model.language_model.lm_head, nn.Linear)
    assert isinstance(model.vision_tower, nn.Linear)
    adapted = model(ids)
    mx.eval(adapted)
    assert not mx.allclose(baseline, adapted, atol=1e-4).item()

    # fine_tune_type="full" onto a quantized base model
    qmodel = _make_toy_vlm(mx, nn, quantize=True)
    assert isinstance(qmodel.language_model.layers[0].q_proj, nn.QuantizedLinear)
    fp_ref = _make_toy_vlm(mx, nn, quantize=False)
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "full"}), encoding="utf-8"
    )
    mx.save_safetensors(
        str(full_dir / "weights.safetensors"),
        dict(tree_flatten(fp_ref.parameters())),
    )
    apply_lora_layers(qmodel, full_dir)
    assert isinstance(qmodel.language_model.layers[0].q_proj, nn.Linear)
    y_q = qmodel(ids)
    y_ref = fp_ref(ids)
    mx.eval(y_q, y_ref)
    assert mx.allclose(y_q, y_ref, atol=1e-5).item()


@pytest.mark.unit
def test_apply_lora_layers_error_paths(tmp_path: Path):
    mx = require_metal("apply_lora_layers error paths require MLX Metal")
    import mlx.nn as nn
    from heylook_llm.models._primitives.lora import apply_lora_layers

    model = _make_toy_vlm(mx, nn)
    with pytest.raises(FileNotFoundError):
        apply_lora_layers(model, tmp_path / "missing")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No checkpoint weights"):
        apply_lora_layers(model, empty_dir)

    no_cfg_dir = tmp_path / "no_cfg"
    no_cfg_dir.mkdir()
    mx.save_safetensors(str(no_cfg_dir / "adapters.safetensors"), {"x": mx.zeros((1,))})
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        apply_lora_layers(model, no_cfg_dir)

    bad_cfg_dir = tmp_path / "bad_cfg"
    bad_cfg_dir.mkdir()
    mx.save_safetensors(str(bad_cfg_dir / "adapters.safetensors"), {"x": mx.zeros((1,))})
    (bad_cfg_dir / "adapter_config.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not have lora params"):
        apply_lora_layers(model, bad_cfg_dir)
