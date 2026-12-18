# tests/contract/test_mlxvlm_surface.py
#
# Transcription of the 2026-07-06 library-drift audit (internal/log/log_2026-07-06.md,
# "cleanup: test suite + library-drift audit (v1.32.1)"; plan item:
# internal/backend/plan_2026-07.md Phase 1 #7) into executable tests.
#
# Purpose: pin the EXACT mlx-lm / mlx-vlm surface this server consumes -- private
# APIs, dataclass fields, and dynamically-set attribute conventions with no public
# contract -- so an aggressive `uv sync` upgrade of either library fails LOUDLY here
# instead of silently at runtime (wrong kwarg name swallowed by **kwargs, a renamed
# dataclass field defaulting via getattr(), etc.).
#
# Scope discipline (see .claude/rules/mlx.md + the plan's Direction
# section on mlx-vlm bus-factor risk): import/inspect-level only. No model
# downloads, no network, no Metal-requiring calls (no thread-local GPU streams, no
# real vision-tower forward passes). Plain mx.array construction from Python lists
# IS used elsewhere in this suite unguarded (test_samplers.py etc.) so it
# appears here too where it gives a stronger pin than source-text
# matching alone.
#
# Import discipline: this file imports the REAL mlx_lm / mlx_vlm / heylook_llm.*
# modules at module level (collection time), matching the precedent set by
# the other real-MLX tests. This must
# NEVER go through the mock_mlx / mlx_mocks fixtures -- those replace mlx_lm/mlx_vlm
# with MagicMocks, which would make every assertion here vacuously true. Because
# collection happens before any fixture body runs, importing at module level (not
# inside a test function) guarantees these bindings refer to the real libraries even
# if a later-collected contract test file's session-scoped mlx_mocks fixture patches
# sys.modules afterward.
#
# heylook_llm.providers.mlx_provider is not imported at module level here. The
# one test that renders through it imports heylook's provider modules FRESH
# inside a sys.modules patch, so they bind the real libraries rather than the
# session's MagicMock tree; one consumption site (the vision feature cache
# handover) is still pinned by a source-text read, because its system check
# needs a live model (scripts/vlm_parity_probe.py).

import inspect
import sys
from unittest.mock import patch

import pytest

# --- Real mlx_vlm surface -----------------------------------------------------
from mlx_vlm.utils import prepare_inputs
from mlx_vlm.prompt_utils import apply_chat_template, MODEL_CONFIG


# ---------------------------------------------------------------------------
# Anti-contamination guard
# ---------------------------------------------------------------------------
#
# tests/contract/conftest.py's session-scoped `mlx_mocks` fixture patches
# sys.modules['mlx_lm']/['mlx_vlm'] (and submodules) with MagicMocks the first
# time any OTHER contract test file requests the `app`/`client` fixture, and
# does not revert until the whole session ends. Once that happens, a LAZY
# runtime import inside a real library function -- e.g. mlx_lm.utils._get_classes
# doing `importlib.import_module(f"mlx_lm.models.{model_type}")` -- resolves
# against the contaminated sys.modules at CALL time, not against the real
# modules this file bound at collection time. Snapshot the real entries here
# (this runs during collection, before any fixture body has executed) and
# reinstate them for the duration of every test in this file.
_REAL_MLX_SYS_MODULES = {
    name: mod for name, mod in sys.modules.items()
    if name == "mlx" or name.startswith(("mlx.", "mlx_lm", "mlx_vlm"))
}


@pytest.fixture(autouse=True)
def _real_mlx_modules():
    def _is_mlx(name: str) -> bool:
        return name == "mlx" or name.startswith(("mlx.", "mlx_lm", "mlx_vlm"))

    saved = {name: mod for name, mod in sys.modules.items() if _is_mlx(name)}
    sys.modules.update(_REAL_MLX_SYS_MODULES)
    try:
        yield
    finally:
        for name in [n for n in sys.modules if _is_mlx(n)]:
            if name not in saved:
                sys.modules.pop(name, None)
        sys.modules.update(saved)


# ---------------------------------------------------------------------------
# mlx_vlm.utils.prepare_inputs
# ---------------------------------------------------------------------------

class TestPrepareInputs:
    """Consumed at src/heylook_llm/providers/mlx_provider.py:384-397
    (VLMVisionStrategy.generate): calls vlm_prepare_inputs(processor, images=...,
    prompts=..., image_token_index=...), then reads inputs["input_ids"],
    inputs.get("pixel_values"), inputs.get("attention_mask"), and inputs.items()
    for model-specific extras (e.g. image_grid_thw)."""

    def test_signature_accepts_our_kwargs(self):
        # mlx_provider.py:384-389 calls prepare_inputs with these exact kwarg
        # names. If mlx-vlm renames any of them, this fails at import/signature
        # level instead of a swallowed-by-**kwargs silent no-op at runtime.
        sig = inspect.signature(prepare_inputs)
        for name in ("processor", "images", "prompts", "image_token_index"):
            assert name in sig.parameters, (
                f"mlx_vlm.utils.prepare_inputs lost its '{name}' parameter"
            )
            # Must be usable as a keyword (not positional-only) -- our call site
            # passes all of these by keyword.
            assert sig.parameters[name].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )

    def test_returns_dict_with_input_ids_and_attention_mask(self):
        # Real (unmocked) call down the text-only branch (images=None) --
        # exactly what our vision strategy hits when a VLM request formats a
        # prompt with zero images resolved. No Metal: only mx.array(list) from
        # plain Python lists, the same pattern used unguarded elsewhere in this
        # suite (tests/unit/test_samplers.py).
        class _FakeTokenizerOutput:
            def __init__(self, input_ids, attention_mask):
                self.input_ids = input_ids
                self.attention_mask = attention_mask

        class _FakeTokenizer:
            pad_token = "<pad>"
            eos_token = "</s>"

            def __call__(self, prompts, **kwargs):
                return _FakeTokenizerOutput([[1, 2, 3]], [[1, 1, 1]])

        class _FakeProcessor:
            tokenizer = _FakeTokenizer()

        result = prepare_inputs(
            _FakeProcessor(), images=None, prompts="hello", image_token_index=None,
        )

        # This is exactly the dict-style access mlx_provider.py:391-397 relies on.
        assert "input_ids" in result
        assert "attention_mask" in result
        assert result.get("pixel_values") is None  # .get() must not KeyError
        extras = {
            k: v for k, v in result.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        assert extras == {}
        assert hasattr(result["input_ids"], "shape")

    def test_vision_branch_still_produces_pixel_values_key(self):
        # Static pin for the image branch (not executed -- would require a real
        # image processor). If mlx-vlm stops naming the returned key
        # "pixel_values" in either code path (BaseImageProcessor branch or the
        # generic images->pixel_values rename), our
        # `inputs.get("pixel_values")` silently returns None forever and vision
        # requests would prefill with an empty vlm_kwargs. Source-text pin, not
        # signature-level, since the shape only appears deep inside conditional
        # branches keyed on processor type.
        src = inspect.getsource(prepare_inputs)
        assert '"pixel_values"' in src


# ---------------------------------------------------------------------------
# mlx_vlm.prompt_utils.apply_chat_template
# ---------------------------------------------------------------------------

class TestApplyChatTemplate:
    """Consumed at src/heylook_llm/providers/mlx_provider.py:108-166
    (vlm_apply_chat_template): calls mlx_vlm_apply_chat_template(processor,
    config, messages, num_images=num_images, return_messages=True), then
    flattens list-typed content by inspecting each dict's 'type' key."""

    def test_signature_accepts_our_kwargs(self):
        sig = inspect.signature(apply_chat_template)
        for name in ("processor", "config", "prompt", "num_images", "return_messages"):
            assert name in sig.parameters, (
                f"mlx_vlm.prompt_utils.apply_chat_template lost '{name}'"
            )

    def test_return_messages_shape_matches_our_flattening_logic(self):
        # Real call with a production-relevant model_type (qwen3_vl is one of
        # this server's actual vision models -- see .claude/rules/mlx.md / log_2026-07-06.md).
        # No processor is touched on the return_messages=True path (verified via
        # source read below), so passing None for it is safe.
        assert "qwen3_vl" in MODEL_CONFIG, (
            "qwen3_vl dropped from mlx_vlm.prompt_utils.MODEL_CONFIG -- "
            "vlm_apply_chat_template's docstring assumptions need re-checking"
        )
        messages = apply_chat_template(
            processor=None,
            config={"model_type": "qwen3_vl"},
            prompt=[{"role": "user", "content": "describe this image"}],
            num_images=1,
            return_messages=True,
        )
        assert isinstance(messages, list)
        msg = messages[0]
        assert msg["role"] == "user"
        # mlx_provider.py's Step 2 flattening (lines ~139-154) inspects each
        # list item's dict for a 'type' key of 'text'/'input_text' or
        # 'image'/'image_url'/'input_image'. Assert that shape still holds.
        assert isinstance(msg["content"], list)
        item_types = {item.get("type") for item in msg["content"] if isinstance(item, dict)}
        assert "image" in item_types
        assert "text" in item_types

    def test_the_vision_path_renders_the_image_and_the_depth(self):
        """vlm_inputs.py -> heylook's vlm_apply_chat_template -> mlx-vlm's
        real message rebuild -> a template, with one image attached and a
        thinking depth chosen: the rendered prompt carries the image markup
        once and the depth's text. Replaces two source-text pins (the
        num_images and depth kwargs at the vlm_inputs.py call), and covers the
        case they left open: a depth that is passed but never reaches the
        template. The only stand-in is the image loader.

        heylook's MLX modules are imported FRESH inside a sys.modules patch,
        against the real mlx / mlx_vlm this file restores: other contract
        files import them under the session's MagicMock tree, and a module
        bound to that tree would render nothing real."""
        from PIL import Image

        from heylook_llm.chat_template_files import _engine_environment
        from heylook_llm.config import ChatMessage, ImageContentPart, ImageUrl, TextContentPart

        env = _engine_environment()
        body = ("{% for m in messages %}<{{ m['role'] }}>"
                "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
                "{% for c in m['content'] %}{% if c['type'] == 'image' %}<IMG>"
                "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}"
                "{% if add_generation_prompt %}"
                "<assistant effort={{ reasoning_strength | default('unset') }}>{% endif %}")

        class Tok:
            def apply_chat_template(self, messages, tokenize=False,
                                    add_generation_prompt=True, **kw):
                return env.from_string(body).render(
                    messages=messages, add_generation_prompt=add_generation_prompt, **kw)

        class Proc:
            image_token = "<IMG>"
            tokenizer = Tok()

        class Cfg(dict):
            def __init__(self):
                super().__init__(model_type="qwen3_5")
                self.model_type = "qwen3_5"

        class Loader:
            def load_images_parallel(self, urls):
                return [Image.new("RGB", (8, 8), "red") for _ in urls]

        messages = [ChatMessage(role="user", content=[
            ImageContentPart(type="image_url", image_url=ImageUrl(url="https://example.test/a.png")),
            TextContentPart(type="text", text="what is this?")])]

        import heylook_llm

        # Both restored on exit: the module table, and the package attribute
        # the fresh import rebinds (mock.patch resolves dotted targets through
        # it, so a later patch would otherwise land on the fresh copy).
        with patch.dict(sys.modules), patch.dict(heylook_llm.__dict__):
            for name in [n for n in sys.modules if n.startswith("heylook_llm.providers")]:
                del sys.modules[name]
            from heylook_llm.providers.common.vlm_inputs import prepare_vlm_inputs_parallel
            from heylook_llm.providers.mlx_provider import vlm_apply_chat_template

            images, prompt, has_images, _ = prepare_vlm_inputs_parallel(
                messages, Proc(), Cfg(), Loader(), vlm_apply_chat_template,
                enable_thinking=True, depth={"reasoning_strength": "low"})

        assert has_images and len(images) == 1
        assert prompt.count("<IMG>") == 1, prompt
        assert "what is this?" in prompt
        assert "effort=low" in prompt, prompt


# ---------------------------------------------------------------------------
# vision feature caching: encode_image() / cached_image_features, and the
# vision_cache / _image_key kwargs for a model without encode_image()
# ---------------------------------------------------------------------------

class TestVisionFeatureCachePatterns:
    """VLMVisionStrategy.generate hands every model heylook's cache as
    mlx-vlm's ``vision_cache``/``_image_key`` kwargs, the way mlx-vlm's server
    does, and the model looks up and stores its own tower output. Until
    2026-09-25 heylook ran ``encode_image`` itself where a model had one, with
    pixels alone; the census below is why that went: every model with
    ``encode_image`` that caches at all reads the kwargs itself, and the
    pixels-only call was wrong for deepseek_v4, gemma4_unified and
    minimax_m3_vl. Pinned on the served families (qwen3_5 has no
    encode_image; gemma4 has one and still reads the kwargs)."""

    def test_served_families_read_the_cache_kwargs(self):
        import importlib
        for mod in ("mlx_vlm.models.qwen3_5.qwen3_5", "mlx_vlm.models.gemma4.gemma4"):
            src = inspect.getsource(importlib.import_module(mod).Model.get_input_embeddings)
            assert '"vision_cache"' in src and '"_image_key"' in src, mod


class TestSpeculativeSurface:
    """What MLX speculative decoding consumes (vlm_engine, mlx_provider,
    loader_routing.mlx_drafter_kind)."""

    def test_the_drafter_surface_we_call(self):
        from mlx_vlm.speculative import drafters
        from mlx_vlm.speculative.drafters import mtp_split

        for name in ("load_drafter", "validate_drafter_compatibility"):
            assert callable(getattr(drafters, name)), name
        assert isinstance(drafters.DRAFTER_KIND_BY_MODEL_TYPE, dict)
        for name in ("get_mtp_splitter", "detect_mtp_splitter"):
            assert callable(getattr(mtp_split, name)), name
        assert isinstance(mtp_split.MTP_SPLITTERS, dict)

    def test_upstream_qwen4_moe_mtp_registered_and_accepted(self):
        """Upstream mlx-vlm >= 0.8.5 natively registers Qwen4-MoE MTP splitters
        and accepts Qwen4-MoE targets on Qwen4ExpMTPDraftModel (PATCH_QWEN4_MOE_MTP
        retired in v2.0.468)."""
        from types import SimpleNamespace

        from mlx_vlm.speculative.drafters import mtp_split
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
            Qwen4ExpMTPDraftModel)

        for model_type in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
            assert model_type in mtp_split.MTP_SPLITTERS, model_type

        def target(model_type, hc_count=4):
            return SimpleNamespace(language_model=SimpleNamespace(
                args=SimpleNamespace(model_type=model_type, hc_count=hc_count)))

        drafter = Qwen4ExpMTPDraftModel.__new__(Qwen4ExpMTPDraftModel)
        drafter.args = SimpleNamespace(hc_count=4)
        for accepted in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
            drafter.validate_target_compatibility(target(accepted))
        with pytest.raises(ValueError):
            drafter.validate_target_compatibility(target("qwen4_moe_text", hc_count=2))
        with pytest.raises(ValueError):
            drafter.validate_target_compatibility(target("qwen3_5_moe_text"))


class TestOwnedVisionPositionGather:
    """heylook binds its own row gather over Gemma 4's one-hot position lookup
    (providers/common/gemma4_vision.bind_position_gather, shared by
    mlx_provider and mlx_embeddings). It must equal the upstream method
    exactly on the CPU stream, and stand down silently on unrelated VLM
    architectures."""

    def test_gather_equals_upstream_one_hot_lookup(self):
        import mlx.core as mx
        from mlx_vlm.models.gemma4 import vision as gemma4_vision
        from mlx_vlm.models.gemma4.config import VisionConfig
        from heylook_llm.providers.common.gemma4_vision import bind_position_gather
        from heylook_llm.providers.mlx_embeddings import (
            bind_position_gather as embed_bind_position_gather,
        )
        assert embed_bind_position_gather is bind_position_gather
        params = list(inspect.signature(gemma4_vision.VisionPatchEmbedder._position_embeddings).parameters)
        assert params == ["self", "patch_positions", "padding_positions"]
        with mx.stream(mx.cpu):
            mx.random.seed(0)
            upstream = gemma4_vision.VisionPatchEmbedder(VisionConfig(hidden_size=8, position_embedding_size=16))
            upstream.position_embedding_table = mx.random.normal((2, 16, 8))
            positions = mx.random.randint(0, 16, (2, 6, 2))
            positions = mx.where(mx.arange(6)[None, :, None] >= mx.array([[[6]], [[4]]]), -1, positions)
            padding = mx.all(positions == -1, axis=-1)
            expected = upstream._position_embeddings(positions, padding)
            model = type("M", (), {})()
            model.vision_tower = type("V", (), {})()
            model.vision_tower.patch_embedder = upstream
            assert bind_position_gather(model)
            got = upstream._position_embeddings(positions, padding)
            assert mx.array_equal(expected, got).item()

    def test_bind_position_gather_ignores_non_gemma_patch_embedder(self, caplog):
        import logging
        import mlx.core as mx
        from mlx_vlm.models.muse_spark import vision as muse_vision
        from mlx_vlm.models.muse_spark.config import VisionConfig
        from heylook_llm.providers.common.gemma4_vision import bind_position_gather
        with mx.stream(mx.cpu), caplog.at_level(logging.WARNING):
            cfg = VisionConfig(
                hidden_size=16,
                num_attention_heads=4,
                intermediate_size=32,
                num_hidden_layers=1,
                pos_emb_height=4,
                pos_emb_width=4,
            )
            model = type("M", (), {})()
            model.config = type("C", (), {"model_type": "muse_spark"})()
            model.vision_tower = type("V", (), {})()
            model.vision_tower.patch_embedder = muse_vision.VisionPatchEmbedder(cfg)
            assert bind_position_gather(model) is False
            assert not caplog.records


class TestOwnedGemma4TextMasks:
    """heylook binds gemma4_make_masks onto loaded Gemma 4 text model instances
    to eliminate per-step GPU syncs and redundant 4D masks on unpadded single-row
    caches while keeping exact output equivalence with upstream _make_masks."""

    @staticmethod
    def _tiny_pair():
        import copy
        from mlx.utils import tree_flatten
        from mlx_vlm.models.gemma4.config import TextConfig
        from mlx_vlm.models.gemma4.language import LanguageModel
        from heylook_llm.providers.common.gemma4_vision import bind_text_masks

        cfg = TextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            vocab_size=32,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            use_bidirectional_attention="vision",
            exact_speculative_verify=True,
        )
        upstream = LanguageModel(cfg)
        bound = copy.deepcopy(upstream)
        bound.load_weights(tree_flatten(upstream.parameters()))
        wrapper = type("M", (), {"language_model": bound})()
        assert bind_text_masks(wrapper) is True
        return upstream, bound

    @staticmethod
    def _batch_cache(mx):
        from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache
        return [BatchRotatingKVCache(8, [0]), BatchKVCache([0])]

    def test_single_row_batch_cache_matches_upstream_across_window_and_verify(self):
        import mlx.core as mx
        from mlx_vlm.models.gemma4 import language as gemma4_lang

        params = list(inspect.signature(gemma4_lang.Gemma4TextModel._make_masks).parameters)
        assert params == ["self", "h", "cache", "mm_token_type_ids"]

        with mx.stream(mx.cpu):
            mx.random.seed(7)
            upstream, bound = self._tiny_pair()
            c_up = self._batch_cache(mx)
            c_bd = self._batch_cache(mx)

            # 1. Cold prefill (< sliding_window=8): single-row unpadded batch caches
            # get fast-path ("causal", "causal") instead of 4D boolean masks.
            p1 = mx.array([[1, 2, 3, 4, 5]])
            h1 = mx.random.normal((1, 5, 16))
            assert bound.model._make_masks(h1, c_bd, None) == ["causal", "causal"]
            out_up = upstream(p1, cache=c_up).logits
            out_bd = bound(p1, cache=c_bd).logits
            assert mx.allclose(out_up, out_bd, atol=1e-5).item()

            # 2. Suffix prefill crossing sliding_window=8 (total 10 > 8): sliding gets
            # 4D mask while full_attention stays on the causal fast path.
            p2 = mx.array([[6, 7, 8, 9, 10]])
            masks_suf = bound.model._make_masks(mx.random.normal((1, 5, 16)), c_bd, None)
            assert isinstance(masks_suf[0], mx.array) and masks_suf[0].ndim == 4
            assert masks_suf[1] == "causal"
            out_up = upstream(p2, cache=c_up).logits
            out_bd = bound(p2, cache=c_bd).logits
            assert mx.allclose(out_up, out_bd, atol=1e-5).item()

            # 3. Decode steps past rotation (BatchRotatingKVCache decrements left_padding):
            # both layers skip mask allocation completely (`None`).
            h_dec = mx.random.normal((1, 1, 16))
            for tok in (11, 12, 13):
                assert bound.model._make_masks(h_dec, c_bd, None) == [None, None]
                step = mx.array([[tok]])
                assert mx.allclose(
                    upstream(step, cache=c_up).logits,
                    bound(step, cache=c_bd).logits,
                    atol=1e-5,
                ).item()

            # 4. Exact 4-token speculative verification both inside and past window:
            # past window keeps the 4D sliding mask that _attention slices by ndim >= 4,
            # while full_attention uses causal -> mask=None per query.
            masks_ver = bound.model._make_masks(mx.random.normal((1, 4, 16)), c_bd, None)
            assert isinstance(masks_ver[0], mx.array) and masks_ver[0].ndim >= 4
            assert masks_ver[1] == "causal"
            v_toks = mx.array([[14, 15, 16, 17]])
            assert mx.allclose(
                upstream(v_toks, cache=c_up, speculative_verify=True).logits,
                bound(v_toks, cache=c_bd, speculative_verify=True).logits,
                atol=1e-5,
            ).item()

            # Fresh inside-window verify check (offset=3, 3+4=7 <= 8)
            c_up_short = self._batch_cache(mx)
            c_bd_short = self._batch_cache(mx)
            upstream(mx.array([[1, 2, 3]]), cache=c_up_short)
            bound(mx.array([[1, 2, 3]]), cache=c_bd_short)
            assert mx.allclose(
                upstream(v_toks, cache=c_up_short, speculative_verify=True).logits,
                bound(v_toks, cache=c_bd_short, speculative_verify=True).logits,
                atol=1e-5,
            ).item()

    def test_vision_bidirectional_and_padded_or_batched_caches_match_upstream(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache

        with mx.stream(mx.cpu):
            mx.random.seed(11)
            upstream, bound = self._tiny_pair()
            h_vis = mx.random.normal((1, 6, 16))
            mm_types = mx.array([[0, 1, 1, 1, 0, 0]])
            masks_up = upstream.model._make_masks(h_vis, self._batch_cache(mx), mm_types)
            masks_bd = bound.model._make_masks(h_vis, self._batch_cache(mx), mm_types)
            # Layer 0 (sliding_attention): bidirectional vision within sliding window
            # matches when span < window_size; Layer 1 (full_attention): strictly causal
            # per HF modeling_gemma4.py & llama.cpp gemma4.cpp (fixes upstream bug).
            assert mx.array_equal(masks_up[0], masks_bd[0]).item()
            assert masks_bd[1] == "causal"

            # Padded single row and B=2 fall back to exact upstream array masks.
            for pad in ([2], [0, 2]):
                b = len(pad)
                h = mx.random.normal((b, 4, 16))
                cu = [BatchRotatingKVCache(8, list(pad)), BatchKVCache(list(pad))]
                cb = [BatchRotatingKVCache(8, list(pad)), BatchKVCache(list(pad))]
                mu = upstream.model._make_masks(h, cu, None)
                mb = bound.model._make_masks(h, cb, None)
                for a, x in zip(mu, mb):
                    assert isinstance(x, mx.array)
                    assert mx.array_equal(a, x).item()

    def test_bind_text_masks_ignores_non_gemma4_vlm_models(self, caplog):
        import logging
        import mlx.core as mx
        from mlx_vlm.models.embedding_gemma2.config import TextConfig as EmbedTextConfig
        from mlx_vlm.models.embedding_gemma2.language import TextModel as EmbedTextModel
        from heylook_llm.providers.common.gemma4_vision import bind_text_masks

        with mx.stream(mx.cpu), caplog.at_level(logging.WARNING):
            inner = EmbedTextModel(
                EmbedTextConfig(
                    hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                    vocab_size=32, hidden_size_per_layer_input=0, embedding_dim=16,
                    layer_types=["full_attention"],
                )
            )
            model = type("M", (), {"language_model": type("L", (), {"model": inner})()})()
            assert bind_text_masks(model) is False
            assert not caplog.records


class TestVideoWindowHooks:
    """providers/video_windows.py calls two EmbeddingGemma 2 video processor internals:
    the decoder with a caller sampler, and the pre-decoded frames path."""

    def test_decoder_takes_a_sampler_and_preprocess_takes_decoded_frames(self):
        from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import EmbeddingGemma2VideoProcessor as P
        assert list(inspect.signature(P._decode_video).parameters)[-2:] == ["path", "sampler"]
        assert "video_metadata" in inspect.signature(P.preprocess).parameters
        source = inspect.getsource(P.preprocess)
        assert "do_sample_frames" in source and "Set `do_sample_frames=False`" in source


@pytest.mark.contract
class TestMlxVlmAdapterSurface:
    """Every lazy resolver in providers/common/mlx_vlm_adapter.py resolves against real mlx_vlm."""

    def test_adapter_resolvers_and_callables_resolve(self):
        from heylook_llm.providers.common import mlx_vlm_adapter

        kv, rot, brot, arr, clist = mlx_vlm_adapter.cache_classes()
        assert mlx_vlm_adapter.kv_cache_class() is kv
        assert all(isinstance(c, type) for c in (kv, rot, brot, arr, clist))
        assert mlx_vlm_adapter.attention_sink_kv_cache_class() is not None
        assert isinstance(mlx_vlm_adapter.model_remapping(), dict)
        assert isinstance(mlx_vlm_adapter.drafter_kind_by_model_type(), dict)
        assert isinstance(mlx_vlm_adapter.language_model_output_class(), type)
        assert isinstance(mlx_vlm_adapter.embedding_gemma2_processor_class(), type)
        assert hasattr(mlx_vlm_adapter.mtp_module(), "_mtp_next_block_size")
        assert mlx_vlm_adapter.diffusion_generation_stream() is not None
        assert callable(mlx_vlm_adapter.load_model_and_processor)
        assert callable(mlx_vlm_adapter.prepare_inputs)
        assert callable(mlx_vlm_adapter.apply_chat_template)
        assert callable(mlx_vlm_adapter.stream_diffusion_generate)
        assert callable(mlx_vlm_adapter.load_tool_module)
        assert callable(mlx_vlm_adapter.process_tool_calls)
        assert callable(mlx_vlm_adapter.start_speculative_cache)
        assert callable(mlx_vlm_adapter.verify_forward)


def _ast_collect_mlxvlm_imports(path):
    """Return ``(required, optional)`` lists of ``(module_name, symbol_name_or_None)`` via AST."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    required: list[tuple[str, str | None]] = []
    optional: list[tuple[str, str | None]] = []

    def _is_type_checking_if(node: ast.If) -> bool:
        t = node.test
        return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
            isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
        )

    def _visit(node: ast.AST, in_try: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking_if(node):
            return
        if isinstance(node, ast.Try):
            catches_import = any(
                h.type is None
                or (
                    isinstance(h.type, ast.Name)
                    and h.type.id in ("Exception", "ImportError", "ModuleNotFoundError", "AttributeError")
                )
                or (
                    isinstance(h.type, ast.Tuple)
                    and any(
                        isinstance(e, ast.Name)
                        and e.id in ("Exception", "ImportError", "ModuleNotFoundError", "AttributeError")
                        for e in h.type.elts
                    )
                )
                for h in node.handlers
            )
            for child in node.body:
                _visit(child, in_try or catches_import)
            for h in node.handlers:
                for child in h.body:
                    _visit(child, in_try)
            for child in node.orelse + node.finalbody:
                _visit(child, in_try)
            return
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "mlx_vlm" or mod.startswith("mlx_vlm."):
                target = optional if in_try else required
                for alias in node.names:
                    target.append((mod, alias.name))
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mlx_vlm" or alias.name.startswith("mlx_vlm."):
                    target = optional if in_try else required
                    target.append((alias.name, None))
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, in_try)

    _visit(tree, False)
    return required, optional


@pytest.mark.contract
class TestAstGeneratedMlxVlmSurfacePins:
    """AST-generated surface pins over mlx_vlm_adapter.py, allowlisted runtimes, and mtp helpers."""

    def test_every_mlx_vlm_adapter_import_resolves(self):
        import importlib
        from pathlib import Path

        adapter_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "heylook_llm"
            / "providers"
            / "common"
            / "mlx_vlm_adapter.py"
        )
        required, optional = _ast_collect_mlxvlm_imports(adapter_path)
        assert len(required) + len(optional) >= 25, (
            f"Expected >= 25 mlx_vlm import targets in mlx_vlm_adapter.py, got {len(required) + len(optional)}"
        )
        for mod_name, sym in required:
            mod = importlib.import_module(mod_name)
            if sym is not None:
                assert hasattr(mod, sym), f"mlx_vlm_adapter required symbol missing: {mod_name}.{sym}"

        # Optional probes (e.g. AttentionSinkKVCache, QSAKVCache) must not raise when called
        from heylook_llm.providers.common import mlx_vlm_adapter

        for probe_name in ("attention_sink_kv_cache_class", "qsa_kv_cache_class"):
            val = getattr(mlx_vlm_adapter, probe_name)()
            assert val is None or isinstance(val, type)

    def test_allowlisted_runtime_required_mlx_vlm_imports_resolve(self):
        import importlib
        from pathlib import Path

        common_dir = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "heylook_llm"
            / "providers"
            / "common"
        )
        runtime_files = (
            "gemma4_runtime.py",
            "gemma4_vision.py",
            "qwen3_5_runtime.py",
            "qwen4_moe_kernels.py",
            "dflash_runtime.py",
            "cartridge.py",
        )
        checked = 0
        for fname in runtime_files:
            required, _optional = _ast_collect_mlxvlm_imports(common_dir / fname)
            for mod_name, sym in required:
                mod = importlib.import_module(mod_name)
                if sym is not None:
                    assert hasattr(mod, sym), (
                        f"{fname} required mlx_vlm symbol missing: {mod_name}.{sym}"
                    )
                checked += 1
        assert checked >= 10

    def test_speculative_mtp_helpers_exist(self):
        import ast
        from pathlib import Path
        from heylook_llm.models._primitives import speculative_ops

        common_dir = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "heylook_llm"
            / "providers"
            / "common"
        )
        private_accesses: list[str] = []
        for fname in ("speculative_session.py", "dflash_runtime.py", "b1_runner.py"):
            tree = ast.parse((common_dir / fname).read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in ("_mtp", "mtp")
                    and node.attr.startswith("_mtp_")
                ):
                    private_accesses.append(f"{fname}:{node.lineno}:{node.value.id}.{node.attr}")
        assert not private_accesses, (
            "Hot-path speculative runners should use owned models._primitives.speculative_ops, "
            f"not private upstream _mtp._mtp_* helpers: {private_accesses}"
        )
        for name in (
            "MTPVerifyResult",
            "dflash_block_total",
            "dflash_verify",
            "mtp_cache_positions",
            "mtp_draft_hidden",
            "mtp_draft_kwargs",
            "mtp_draft_position",
            "mtp_logits_from_hidden",
            "mtp_next_block_size",
            "mtp_verify_target",
            "release_shared_kv",
            "slice_shared_kv_after_reject",
            "speculative_hidden_state",
            "speculative_prefill_kwargs",
        ):
            assert hasattr(speculative_ops, name), f"speculative_ops missing {name}"

    def test_dflash_drafter_class_contract(self):
        from types import SimpleNamespace
        from mlx_vlm.speculative.drafters import (
            DRAFTER_KIND_BY_MODEL_TYPE,
            DFlash2DraftModel,
            DFlashDraftModel,
            LagunaDFlashDraftModel,
            MuseGlimmerAssistantDraftModel,
        )
        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
        from mlx_vlm.speculative.drafters.laguna_dflash.config import (
            DFlashConfig as LagunaDFlashConfig,
        )
        from mlx_vlm.speculative.drafters.muse_glimmer_assistant.config import (
            MuseGlimmerAssistantConfig,
        )
        from mlx_vlm.speculative.drafters.qwen3_dflash.config import DFlashConfig
        from heylook_llm.providers.common.dflash_runtime import dflash_b1_supported

        assert DRAFTER_KIND_BY_MODEL_TYPE.get("muse_glimmer_assistant") == "dflash"
        assert DRAFTER_KIND_BY_MODEL_TYPE.get("laguna") == "dflash"

        dummy_target = SimpleNamespace(
            language_model=SimpleNamespace(rollback_speculative_cache=lambda *a, **k: None)
        )

        qwen_dflash = DFlashDraftModel(
            DFlashConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=64,
                max_position_embeddings=64,
                block_size=4,
                mask_token_id=1,
                target_layer_ids=[0, 1],
                num_target_layers=2,
            )
        )
        dflash2 = DFlash2DraftModel(
            DFlash2Config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=64,
                max_position_embeddings=64,
                block_size=4,
                mask_token_id=1,
                target_layer_ids=[0, 1],
                num_target_layers=2,
                conv_kernel_size=2,
                conv_group_size=16,
                selector_rank=8,
                selector_top_k=16,
            )
        )
        muse = MuseGlimmerAssistantDraftModel(
            MuseGlimmerAssistantConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=64,
                max_position_embeddings=64,
                sliding_window=16,
                block_size=4,
                mask_token_id=1,
                bos_token_id=2,
                eos_token_id=3,
                pad_token_id=4,
                target_layer_ids=[0],
                num_target_layers=2,
            )
        )
        laguna = LagunaDFlashDraftModel(
            LagunaDFlashConfig.from_dict(
                {
                    "model_type": "laguna",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 64,
                    "draft_vocab_size": 64,
                    "max_position_embeddings": 64,
                    "rope_theta": 10000.0,
                    "layer_types": ["sliding_attention"],
                    "sliding_window": 16,
                    "gating": "per-head",
                    "eagle_aux_hidden_state_layer_ids": [0],
                    "dflash_config": {
                        "block_size": 4,
                        "mask_token_id": 1,
                        "target_layer_ids": [0],
                        "num_target_layers": 2,
                        "causal": True,
                    },
                }
            )
        )

        assert dflash_b1_supported(dummy_target, qwen_dflash) is True
        assert dflash_b1_supported(dummy_target, dflash2) is True
        assert dflash_b1_supported(dummy_target, muse) is False
        assert dflash_b1_supported(dummy_target, laguna) is False
