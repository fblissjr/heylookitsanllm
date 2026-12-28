# tests/unit/test_gguf_import.py
"""GGUF model-import support (plan Phase 7e).

The scan previously only knew MLX/safetensors layouts. It must now:
- recognize a GGUF model directory (a primary <name>.gguf, optional mmproj/
  mtp sidecars, optional imatrix_*.gguf_file calibration data that must
  never be mistaken for a model or sidecar)
- recognize + SKIP an HF-format ASSISTANT/drafter source checkpoint
  (config.json "architectures" containing "...Assistant...") -- these are
  not servable models and previously would have been misdetected as MLX
  (config.json + model.safetensors is the same shape).
- keep reporting accurate directory sizes for GGUF dirs (previously 0 GB,
  since size was only ever summed over *.safetensors).
- keep the CLI TOML generator producing entries that validate through
  ModelConfig/AppConfig for the new provider.

All fixtures use tmp_path with tiny fake files -- never the real model
folders (their GGUF files are multi-GB).
"""
import json

import pytest

from heylook_llm.config import ModelConfig
from heylook_llm.model_importer import ModelImporter
from heylook_llm.model_service import ModelService


def _write_bytes(path, n: int):
    path.write_bytes(b"\x00" * n)


@pytest.fixture
def importer():
    return ModelImporter()


# ---------------------------------------------------------------------------
# Detection: GGUF directories
# ---------------------------------------------------------------------------


# Only a primary .gguf makes a dir an importable GGUF model.
# - primary_detected: if this regresses, a plain GGUF model dir (just the
#   primary file) stops being recognized as importable at all.
# - mmproj_only / mtp_only: a dir with ONLY a companion sidecar (projector or
#   drafter, no primary weight) is not a servable model.
# - imatrix_gguf_file: imatrix calibration data uses ".gguf_file", NOT
#   ".gguf" -- if this ever matched, calibration blobs would be models.
@pytest.mark.unit
@pytest.mark.parametrize("filename, expected", [
    ("model-a.gguf", True),
    ("mmproj-F16.gguf", False),
    ("mtp-model-a.gguf", False),
    ("imatrix_unsloth.gguf_file", False),
    ("readme.txt", False),
], ids=["primary_detected", "mmproj_only_not_primary", "mtp_only_not_primary",
        "imatrix_gguf_file_not_gguf", "non_gguf_dir"])
def test_is_gguf_model(importer, tmp_path, filename, expected):
    _write_bytes(tmp_path / filename, 1000)
    assert importer._is_gguf_model(tmp_path) is expected


# ---------------------------------------------------------------------------
# Detection: HF-format assistant/drafter checkpoints must be skipped
# ---------------------------------------------------------------------------


def _assistant_dir(tmp_path, architecture: str):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": [architecture], "model_type": "gemma4"})
    )
    _write_bytes(tmp_path / "model.safetensors", 1000)
    return tmp_path


@pytest.mark.unit
class TestAssistantCheckpointSkipped:
    @pytest.mark.parametrize(
        "architecture",
        ["Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM"],
    )
    def test_assistant_checkpoint_not_imported(self, importer, tmp_path, architecture):
        # If this regresses, drafter SOURCE checkpoints (config.json +
        # safetensors, same shape as a real MLX model) get imported as
        # bogus, un-servable "mlx" entries.
        d = _assistant_dir(tmp_path, architecture)
        found = importer.scan_directory(str(tmp_path.parent))
        ids = [m["id"] for m in found]
        assert d.name not in ids

    @pytest.mark.parametrize("config", [
        {"architectures": ["D1Model"], "model_type": "lfm2"},
        {"auto_map": {"AutoModel": "modeling_d1.D1Model"}, "model_type": "lfm2"},
    ], ids=["architectures_d1", "auto_map_d1"])
    def test_decision_checkpoint_not_imported(self, importer, tmp_path, config):
        # LiquidAI/d1 is a sequence-classification checkpoint on an lfm2
        # backbone (no causal LM head). mlx-vlm refuses it at load; scan must
        # not import it as a chat model.
        d = tmp_path / "LiquidAI_d1"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(config))
        _write_bytes(d / "model.safetensors", 1000)
        found = importer.scan_directory(str(tmp_path))
        assert [m["id"] for m in found] == []

    # Regression guard: the assistant-checkpoint refusal must not
    # collaterally swallow legitimate MLX checkpoints, with or without an
    # `architectures` list.
    @pytest.mark.parametrize("config", [
        {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4"},
        {"model_type": "gemma4"},
    ], ids=["with_architectures", "model_type_only"])
    def test_regular_mlx_dir_with_safetensors_still_detected(self, importer, tmp_path, config):
        d = tmp_path / "real-mlx-model"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(config))
        _write_bytes(d / "model.safetensors", 1000)
        found = importer.scan_directory(str(tmp_path))
        assert [(m["id"], m["provider"]) for m in found] == [("real-mlx-model", "mlx")]


@pytest.mark.unit
def test_an_mlx_drafter_folder_pairs_onto_its_models_and_is_not_one(importer, tmp_path):
    """The folder `mlx_vlm.convert --mtp` writes (`<model>-mtp`, a drafter
    model_type, no architectures) is not a model. It pairs onto every
    neighbour its name, less the last -segment, begins, when the hidden sizes
    match. `laguna` is in mlx-vlm's drafter map and a real model too."""
    def mlx_dir(name, model_type, hidden):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(
            {"model_type": model_type, "text_config": {"hidden_size": hidden}}))
        _write_bytes(d / "model.safetensors", 1000)
        return d

    mlx_dir("m", "qwen3_5", 64)
    mlx_dir("m-8bit", "qwen3_5", 64)
    mlx_dir("m-big", "qwen3_5", 128)
    mlx_dir("lag", "gemma4", 64)
    drafter = mlx_dir("m-mtp", "qwen3_5_mtp", 64)
    found = {e["id"]: e["config"].get("draft_model_path")
             for e in importer.scan_directory(str(tmp_path))}
    assert found == {"m": str(drafter), "m-8bit": str(drafter), "m-big": None, "lag": None}


@pytest.mark.unit
def test_mlx_nested_and_quantized_drafter_discovery(importer, tmp_path):
    """Nested drafters (`<model>/mtp/`) and quantized siblings (`*-MTP-mxfp4`) pair accurately."""
    def mlx_dir(parent, name, model_type, hidden):
        d = parent / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(
            {"model_type": model_type, "text_config": {"hidden_size": hidden}}))
        _write_bytes(d / "model.safetensors", 1000)
        return d

    # 1. Nested drafter inside model dir pairs onto the model and is not imported alone.
    nested_root = tmp_path / "nested-case"
    parent_model = mlx_dir(nested_root, "Qwen3.8-27B", "qwen3_5", 5120)
    nested_mtp = mlx_dir(parent_model, "mtp", "qwen3_5_mtp", 5120)

    # 2. Ambiguous multiple nested drafters inside one model dir pair neither.
    ambig_root = tmp_path / "ambig-nested"
    ambig_model = mlx_dir(ambig_root, "AmbModel", "qwen3_5", 5120)
    mlx_dir(ambig_model, "mtp-a", "qwen3_5_mtp", 5120)
    mlx_dir(ambig_model, "mtp-b", "qwen3_5_mtp", 5120)

    # 3. Quantized sibling drafter pairs onto differently quantized variants with matching width,
    #    never onto a different-width model or a numeric-prefix neighbor like qwen30-8bit.
    sib_root = tmp_path / "quantized-siblings"
    mlx_dir(sib_root, "mlx-community_Qwen3.8-27B-4bit", "qwen3_5", 5120)
    mlx_dir(sib_root, "mlx-community_Qwen3.8-27B-8bit", "qwen3_5", 5120)
    mlx_dir(sib_root, "mlx-community_Qwen3.8-27B-wide", "qwen3_5", 8192)
    quant_mtp = mlx_dir(sib_root, "mlx-community_Qwen3.8-27B-MTP-mxfp4", "qwen3_5_mtp", 5120)

    mlx_dir(sib_root, "qwen3-8bit", "qwen3_5", 2048)
    mlx_dir(sib_root, "qwen30-8bit", "qwen3_5", 2048)
    narrow_mtp = mlx_dir(sib_root, "qwen3-mtp-8bit", "qwen3_5_mtp", 2048)

    found = {e["id"]: e["config"].get("draft_model_path")
             for e in importer.scan_directory(str(tmp_path))}
    assert found == {
        "Qwen3.8-27B": str(nested_mtp),
        "AmbModel": None,
        "mlx-community_Qwen3.8-27B-4bit": str(quant_mtp),
        "mlx-community_Qwen3.8-27B-8bit": str(quant_mtp),
        "mlx-community_Qwen3.8-27B-wide": None,
        "qwen3-8bit": str(narrow_mtp),
        "qwen30-8bit": None,
    }


@pytest.mark.unit
def test_asymmetric_mlx_drafters_pair_by_backbone_or_target_hidden_size(importer, tmp_path):
    """Standalone drafters like ``gemma4_assistant`` (``backbone_hidden_size``)
    and asymmetric ``dflash``/``dspark`` checkpoints (``target_hidden_size``) carry
    their own narrower width under ``text_config.hidden_size``. Pairing reads
    their target hidden size rather than rejecting them or pairing them onto a
    sibling whose width matches the drafter's inner layers."""
    def write_dir(name, config):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(config))
        _write_bytes(d / "model.safetensors", 1000)
        return d

    write_dir("gemma-4-26B-A4B-it", {"model_type": "gemma4", "text_config": {"hidden_size": 2816}})
    write_dir("gemma-4-26B-A4B-it-8bit", {"model_type": "gemma4", "text_config": {"hidden_size": 2816}})
    write_dir("gemma-4-26B-A4B-it-small", {"model_type": "gemma4", "text_config": {"hidden_size": 1536}})
    write_dir("gemma-4-26B-A4B-it-big", {"model_type": "gemma4", "text_config": {"hidden_size": 5376}})
    assistant = write_dir(
        "gemma-4-26B-A4B-it-mtp",
        {
            "model_type": "gemma4_assistant",
            "backbone_hidden_size": 2816,
            "text_config": {"hidden_size": 1536},
        },
    )

    write_dir("t", {"model_type": "qwen3_5", "text_config": {"hidden_size": 4096}})
    write_dir("t-8bit", {"model_type": "qwen3_5", "text_config": {"hidden_size": 4096}})
    write_dir("t-narrow", {"model_type": "qwen3_5", "text_config": {"hidden_size": 1024}})
    dspark = write_dir(
        "t-dspark",
        {
            "model_type": "dspark",
            "target_hidden_size": 4096,
            "text_config": {"hidden_size": 1024},
        },
    )

    found = {e["id"]: e["config"].get("draft_model_path")
             for e in importer.scan_directory(str(tmp_path))}
    assert found == {
        "gemma-4-26B-A4B-it": str(assistant),
        "gemma-4-26B-A4B-it-8bit": str(assistant),
        "gemma-4-26B-A4B-it-small": None,
        "gemma-4-26B-A4B-it-big": None,
        "t": str(dspark),
        "t-8bit": str(dspark),
        "t-narrow": None,
    }


@pytest.mark.unit
def test_an_mlx_checkpoint_with_bundled_mtp_weights_pairs_itself_as_drafter(importer, tmp_path):
    """When an MLX checkpoint bundles mtp.* weights in its own shards
    (mlx-vlm#2457), discovery pairs the model directory itself as
    draft_model_path and mlx_describe reports 'built-in MTP head'."""
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.providers import mlx_describe

    bundled = tmp_path / "qwen35-bundled"
    bundled.mkdir()
    (bundled / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "text_config": {"hidden_size": 64}}))
    _write_bytes(bundled / "model-00001-of-00001.safetensors", 1000)
    (bundled / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {
            "language_model.model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
            "mtp.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
        }}))

    plain = tmp_path / "qwen35-plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "text_config": {"hidden_size": 64}}))
    _write_bytes(plain / "model-00001-of-00001.safetensors", 1000)
    (plain / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {
            "language_model.model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
        }}))

    found = {e["id"]: e["config"].get("draft_model_path")
             for e in importer.scan_directory(str(tmp_path))}
    assert found == {"qwen35-bundled": str(bundled), "qwen35-plain": None}

    cfg = {"model_path": str(bundled), "draft_model_path": str(bundled)}
    desc = mlx_describe.describe_static(
        "qwen35-bundled", cfg, MLXModelConfig(**cfg), written=False, derived=cfg)
    assert desc.speculative["drafter"].value == "built-in MTP head"
    assert "the target's own weights carry the head" in desc.speculative["drafter"].source


# ---------------------------------------------------------------------------
# Entry construction
# ---------------------------------------------------------------------------


def _make_gguf_dir(
    tmp_path, name="my-gguf-model", *, mmproj=None, mtp=None, mtp_subdir=None,
    imatrix=False, primary_size=10_000,
):
    d = tmp_path / name
    d.mkdir()
    _write_bytes(d / f"{name}.gguf", primary_size)  # primary -- largest file
    if mmproj:
        for fname in mmproj:
            _write_bytes(d / fname, 1_000)
    if mtp:
        _write_bytes(d / mtp, 2_000)
    if mtp_subdir:
        sub = d / "MTP"
        sub.mkdir()
        for fname in mtp_subdir:
            _write_bytes(sub / fname, 500)
    if imatrix:
        _write_bytes(d / "imatrix_unsloth.gguf_file", 3_000)
    return d


@pytest.mark.unit
class TestCreateGGUFEntry:
    def test_basic_entry_fields(self, importer, tmp_path):
        d = _make_gguf_dir(tmp_path)
        entry = importer._create_gguf_entry(d)
        assert entry is not None
        assert entry["id"] == "my-gguf-model"
        assert entry["provider"] == "gguf"
        assert entry["config"]["model_path"] == str(d / "my-gguf-model.gguf")
        # Derive-at-load (6a): no auto description/tags materialized.
        assert "tags" not in entry
        assert "description" not in entry

    def test_spec_type_is_not_pinned_where_llama_cpp_infers_it(self, importer, tmp_path):
        # The drafter PATH turns spec decode on; llama.cpp infers the type
        # from a single-file drafter's header, so pinning it would only add a
        # second copy of that answer.
        d = _make_gguf_dir(tmp_path, mtp="mtp-my-gguf-model.gguf")
        entry = importer._create_gguf_entry(d)
        assert "spec_type" not in entry["config"]

    def test_mtp_root_level_paired_as_draft(self, importer, tmp_path):
        d = _make_gguf_dir(
            tmp_path,
            mtp="mtp-my-gguf-model.gguf",
            mtp_subdir=["mtp-my-gguf-model-F16.gguf", "mtp-my-gguf-model-BF16.gguf"],
        )
        entry = importer._create_gguf_entry(d)
        # A drafter beside the weights outranks the MTP/ subfolder.
        assert entry["config"]["draft_model_path"] == str(d / "mtp-my-gguf-model.gguf")

    def test_no_draft_when_no_mtp_sidecar(self, importer, tmp_path):
        d = _make_gguf_dir(tmp_path)
        entry = importer._create_gguf_entry(d)
        assert "draft_model_path" not in entry["config"]

    @pytest.mark.parametrize("prefix", ["mtp-", "dspark-", "dflash-", "eagle3-"])
    def test_every_drafter_family_is_paired(self, importer, tmp_path, prefix):
        # llama.cpp resolves drafter siblings by one prefix per speculative
        # family (common/download.cpp). Knowing only "mtp-" left DeepSeek-V4's
        # `dspark-*.gguf` unpaired -- and, being neither mmproj nor mtp, it
        # also polluted the PRIMARY candidate set.
        d = _make_gguf_dir(tmp_path, name=f"m-{prefix.strip('-')}")
        drafter = d / f"{prefix}drafter.gguf"
        _write_bytes(drafter, 2_000)
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["draft_model_path"] == str(drafter)
        assert entry["config"]["model_path"] == str(d / f"{d.name}.gguf")

    def test_a_dflash_header_is_a_drafter_whatever_its_name(self, importer, tmp_path):
        # LiquidAI names its standalone DSpark drafter
        # `LFM2.5-VL-3B-DSpark-F16.gguf`: no family prefix. Alone in a folder
        # it must not import as a model (it cannot load without a target);
        # beside a target it pairs as that target's drafter.
        from helpers.gguf import STR, write_gguf
        alone = tmp_path / "LFM-DSpark-GGUF"
        alone.mkdir()
        write_gguf(alone / "LFM-DSpark-F16.gguf", [("general.architecture", STR, "dflash")])
        assert importer._is_gguf_model(alone) is False

        paired = tmp_path / "LFM-GGUF"
        paired.mkdir()
        write_gguf(paired / "LFM-Q8_0.gguf", [("general.architecture", STR, "lfm2")])
        write_gguf(paired / "LFM-DSpark-F16.gguf", [("general.architecture", STR, "dflash")])
        entry = importer._create_gguf_entry(paired)
        assert entry["config"]["model_path"] == str(paired / "LFM-Q8_0.gguf")
        assert entry["config"]["draft_model_path"] == str(paired / "LFM-DSpark-F16.gguf")

    def test_sharded_model_loads_at_first_shard(self, importer, tmp_path):
        # llama_model_loader hard-errors ("model must be loaded with the first
        # split") on any shard but 00001, because it derives its siblings from
        # the given file's own split index. Picking the LARGEST shard -- which
        # a plain size-max does, since shard 1 is a tiny index shard -- makes
        # every multi-shard GGUF unloadable.
        d = tmp_path / "sharded"
        d.mkdir()
        _write_bytes(d / "sharded-00001-of-00003.gguf", 100)
        _write_bytes(d / "sharded-00002-of-00003.gguf", 90_000)
        _write_bytes(d / "sharded-00003-of-00003.gguf", 80_000)
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["model_path"] == str(d / "sharded-00001-of-00003.gguf")

    def test_quant_variant_dir_is_named_by_its_weights_not_the_folder(self, importer, tmp_path):
        # HF repos with many quants of one big model ship each in its own
        # subdir, so a structure-preserving download nests the weights. Naming
        # the entry after the folder gives every such model the id "UD-IQ4_XS".
        repo = tmp_path / "unsloth_Some-Model-GGUF"
        variant = repo / "UD-IQ4_XS"
        variant.mkdir(parents=True)
        _write_bytes(variant / "Some-Model-UD-IQ4_XS-00001-of-00002.gguf", 100)
        _write_bytes(variant / "Some-Model-UD-IQ4_XS-00002-of-00002.gguf", 90_000)
        entry = importer._create_gguf_entry(variant)
        assert entry["id"] == "Some-Model-UD-IQ4_XS"

    def test_directory_named_repo_keeps_its_folder_id(self, importer, tmp_path):
        # The complement, and the reason the rule is safe to add: ids already
        # written into a models.toml must not move.
        d = _make_gguf_dir(tmp_path, name="unsloth_gemma-4-12B-it-qat-GGUF")
        assert importer._create_gguf_entry(d)["id"] == "unsloth_gemma-4-12B-it-qat-GGUF"

    def test_drafter_beside_the_variant_dir_is_still_paired(self, importer, tmp_path):
        # HF puts the drafter at the REPO root, next to the quant folders
        # rather than inside them -- DeepSeek-V4-Flash's dspark-*.gguf sits
        # beside UD-IQ4_XS/. Searching only the model's own directory drops it,
        # and a missing drafter is silent: you just never get spec decode.
        repo = tmp_path / "unsloth_Some-Model-GGUF"
        variant = repo / "UD-IQ4_XS"
        variant.mkdir(parents=True)
        _write_bytes(variant / "Some-Model-UD-IQ4_XS-00001-of-00001.gguf", 90_000)
        drafter = repo / "dspark-Some-Model-Q8_0.gguf"
        _write_bytes(drafter, 2_000)
        entry = importer._create_gguf_entry(variant)
        assert entry["config"]["draft_model_path"] == str(drafter)

    def test_projector_beside_the_variant_dir_is_still_paired(self, importer, tmp_path):
        # Same rule as the drafter, and the same silent failure if missed: a
        # dropped projector imports a multimodal model as text-only, so vision
        # just never works rather than failing loudly.
        repo = tmp_path / "unsloth_Some-VLM-GGUF"
        variant = repo / "UD-Q4_K_XL"
        variant.mkdir(parents=True)
        _write_bytes(variant / "Some-VLM-UD-Q4_K_XL-00001-of-00001.gguf", 90_000)
        mmproj = repo / "mmproj-F16.gguf"
        _write_bytes(mmproj, 1_000)
        entry = importer._create_gguf_entry(variant)
        assert entry["config"]["mmproj_path"] == str(mmproj)

    def test_parent_lookup_only_applies_to_variant_dirs(self, importer, tmp_path):
        # A drafter belonging to a DIFFERENT sibling model must not be hoovered
        # up: without the variant-dir gate, every model in a shared parent
        # directory would claim the first drafter it found upstairs.
        parent = tmp_path / "zoo"
        parent.mkdir()
        d = _make_gguf_dir(parent, name="unrelated-model")
        _write_bytes(parent / "dspark-someone-elses.gguf", 2_000)
        entry = importer._create_gguf_entry(d)
        assert "draft_model_path" not in entry["config"]

    @pytest.mark.parametrize("weights", [
        "self-named.gguf",                    # dir name == file stem
        "self-named-00001-of-00002.gguf",     # ... and again once sharded
    ])
    def test_self_named_dir_is_not_a_variant_dir(self, importer, tmp_path, weights):
        # `foo/foo.gguf` is an ordinary model directory. A naive "is the dir
        # name inside the file name" test calls it a quant-variant folder,
        # which then lets it adopt an unrelated sibling's drafter from the
        # parent -- the exact failure the gate above exists to prevent.
        parent = tmp_path / "zoo"
        d = parent / "self-named"
        d.mkdir(parents=True)
        _write_bytes(d / weights, 90_000)
        _write_bytes(parent / "dspark-someone-elses.gguf", 2_000)
        entry = importer._create_gguf_entry(d)
        assert entry["id"] == "self-named"
        assert "draft_model_path" not in entry["config"]

    def test_sharded_set_outweighs_a_standalone_sibling(self, importer, tmp_path):
        # The first shard is a few MB; the SET is the servable weight. Sizing
        # the candidate by its own bytes would hand the entry to any standalone
        # .gguf sitting beside a much larger sharded model.
        d = tmp_path / "mixed"
        d.mkdir()
        _write_bytes(d / "big-00001-of-00002.gguf", 100)
        _write_bytes(d / "big-00002-of-00002.gguf", 90_000)
        _write_bytes(d / "small-standalone.gguf", 50_000)
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["model_path"] == str(d / "big-00001-of-00002.gguf")

    # Projector choice: F16 > BF16 > F32 > any other mmproj name; a chosen
    # projector adds vision, none leaves the entry text-only.
    @pytest.mark.parametrize("mmproj, expected", [
        (["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"], "mmproj-F16.gguf"),
        (["mmproj-BF16.gguf", "mmproj-F32.gguf"], "mmproj-BF16.gguf"),
        (["mmproj-custom.gguf"], "mmproj-custom.gguf"),
        (None, None),
    ], ids=["f16_over_bf16_and_f32", "bf16_over_f32_without_f16", "arbitrary_name_when_no_known_precision",
            "no_mmproj_text_only"])
    def test_mmproj_choice(self, importer, tmp_path, mmproj, expected):
        d = _make_gguf_dir(tmp_path, mmproj=mmproj)
        config = importer._create_gguf_entry(d)["config"]
        if expected is None:
            assert "mmproj_path" not in config
            assert config["modalities"] == ["text"]
        else:
            assert config["mmproj_path"] == str(d / expected)
            assert "vision" in config["modalities"]

    def test_imatrix_file_never_treated_as_model_or_sidecar(self, importer, tmp_path):
        d = _make_gguf_dir(tmp_path, mmproj=["mmproj-F16.gguf"], imatrix=True)
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["model_path"] == str(d / "my-gguf-model.gguf")
        assert entry["config"]["mmproj_path"] == str(d / "mmproj-F16.gguf")

    def test_scan_directory_finds_gguf_dir(self, importer, tmp_path):
        _make_gguf_dir(tmp_path, mmproj=["mmproj-F16.gguf"])
        found = importer.scan_directory(str(tmp_path))
        gguf_entries = [m for m in found if m["provider"] == "gguf"]
        assert len(gguf_entries) == 1
        assert gguf_entries[0]["id"] == "my-gguf-model"


# ---------------------------------------------------------------------------
# TOML round-trip validity
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGGUFTomlRoundTrip:
    def test_generated_gguf_entry_validates_through_model_config(self, importer, tmp_path):
        d = _make_gguf_dir(tmp_path, mmproj=["mmproj-F16.gguf"], mtp="mtp-my-gguf-model.gguf")
        entry = importer._create_gguf_entry(d)
        # Round-trips through ModelConfig directly (no TOML dump needed to
        # catch a schema mismatch, e.g. an "extra field forbidden" error).
        validated = ModelConfig(**entry)
        assert validated.provider == "gguf"
        assert validated.config.mmproj_path == str(d / "mmproj-F16.gguf")

class TestModelServiceGGUFNoCrash:
    def _service(self, tmp_path):
        config_path = tmp_path / "models.toml"
        config_path.write_text('max_loaded_models = 1\n')
        return ModelService(str(config_path))

    def test_validate_config_accepts_gguf_provider(self, tmp_path):
        # If "gguf" regresses out of this allowlist, validate_config reports
        # every gguf entry as an "Unknown provider" error.
        service = self._service(tmp_path)
        gguf_file = tmp_path / "model.gguf"
        _write_bytes(gguf_file, 1000)
        result = service.validate_config(
            {
                "id": "gguf-model",
                "provider": "gguf",
                "config": {"model_path": str(gguf_file)},
            }
        )
        assert "Unknown provider: gguf" not in result.errors


def test_mmproj_suffix_naming_detected(tmp_path):
    # Deleting this re-breaks google-style projector names (<model>-mmproj.gguf,
    # suffix not prefix) -- the entry silently imports text-only and the real
    # google E4B model dir loses vision (caught by live scan 2026-07-26).
    d = tmp_path / "google_style"
    d.mkdir()
    (d / "gemma-x-q4_0.gguf").write_bytes(b"0" * 1000)
    (d / "gemma-x-it-mmproj.gguf").write_bytes(b"0" * 100)
    from heylook_llm.model_importer import ModelImporter

    imp = ModelImporter()
    entry = imp._create_gguf_entry(d)
    assert entry is not None
    assert entry["config"]["model_path"].endswith("gemma-x-q4_0.gguf")
    assert entry["config"]["mmproj_path"].endswith("gemma-x-it-mmproj.gguf")
    assert "vision" in entry["config"]["modalities"]


@pytest.mark.unit
class TestSpecDecodeFoundWhereverItShips:
    """Spec decode is on by default wherever a model ships a drafter (owner
    decision 2026-09-24): each rung of _pick_spec, once."""

    def test_a_lone_drafter_in_an_mtp_subfolder_is_paired(self, importer, tmp_path):
        d = _make_gguf_dir(tmp_path, mtp_subdir=["mtp-my-gguf-model-Q8_0.gguf"])
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["draft_model_path"] == str(d / "MTP" / "mtp-my-gguf-model-Q8_0.gguf")

    def test_a_built_in_head_pins_draft_mtp_and_pairs_no_file(self, importer, tmp_path):
        from helpers.gguf import STR, U32, write_gguf
        d = tmp_path / "headed"
        d.mkdir()
        write_gguf(d / "headed.gguf", [("general.architecture", STR, "qwen35"),
                                       ("qwen35.block_count", U32, 2)],
                   tensors=["blk.0.attn_q.weight", "blk.1.nextn.eh_proj.weight"])
        entry = importer._create_gguf_entry(d)
        assert entry["config"]["spec_type"] == "draft-mtp"
        assert "draft_model_path" not in entry["config"]

    def test_a_neighbouring_drafter_pairs_only_on_the_same_model_name(self, importer, tmp_path):
        """Two quantizers of one model ship as sibling folders, the drafter
        with only one. The name in both headers decides (case and
        separators differ between publishers); another model's drafter in a
        neighbouring folder is never taken."""
        from helpers.gguf import STR, write_gguf
        zoo = tmp_path / "zoo"
        target = zoo / "quantizer-a_Model-X"
        target.mkdir(parents=True)
        write_gguf(target / "Model-X-Q8.gguf", [("general.architecture", STR, "deepseek4"),
                                                ("general.name", STR, "Deepseek-V4-Model-X")])
        other = zoo / "quantizer-b_Model-X"
        other.mkdir()
        write_gguf(other / "dspark-Model-X.gguf", [("general.architecture", STR, "dflash"),
                                                  ("general.name", STR, "DeepSeek-V4-Model-X")])
        stranger = zoo / "quantizer-c_Model-Y"
        stranger.mkdir()
        write_gguf(stranger / "dspark-Model-Y.gguf", [("general.architecture", STR, "dflash"),
                                                     ("general.name", STR, "Model-Y")])
        entry = importer._create_gguf_entry(target)
        assert entry["config"]["draft_model_path"] == str(other / "dspark-Model-X.gguf")

        lonely = zoo / "quantizer-d_Model-Z"
        lonely.mkdir()
        write_gguf(lonely / "Model-Z.gguf", [("general.architecture", STR, "llama"),
                                             ("general.name", STR, "Model-Z")])
        assert "draft_model_path" not in importer._create_gguf_entry(lonely)["config"]
