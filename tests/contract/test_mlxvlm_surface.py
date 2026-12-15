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
import re
import sys
from unittest.mock import patch

import pytest

# --- Real mlx_vlm surface -----------------------------------------------------
from mlx_vlm.utils import prepare_inputs
from mlx_vlm.prompt_utils import apply_chat_template, MODEL_CONFIG
from mlx_vlm.models.gemma4 import gemma4 as _gemma4_module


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


class TestVlmEngineSurface:
    """`providers/common/vlm_engine.py` drives mlx-vlm's BatchGenerator and
    APC the way mlx-vlm's own server does, leaning on names that are private
    or keyword-only upstream, on a SHA pin that moves. A pin bump that breaks
    them fails HERE, by name. Whether the path then generates the right
    tokens is `scripts/chain_probe.py` and the W10 spike harness, live."""

    def test_the_generator_takes_the_keywords_we_pass(self):
        from mlx_vlm.generate.ar import BatchGenerator

        init = inspect.signature(BatchGenerator.__init__).parameters
        for name in ("sampler", "compute_logprobs", "apc_manager", "greedy_sampling",
                     "max_tokens", "prefill_step_size"):
            assert name in init, name
        insert = inspect.signature(BatchGenerator.insert).parameters
        for name in ("prompts", "max_tokens", "prompt_kwargs", "logits_processors"):
            assert name in insert, name
        for method in ("next", "remove", "close"):
            assert callable(getattr(BatchGenerator, method)), method

    def test_the_prefill_progress_fields_still_exist(self):
        import importlib

        # `import mlx_vlm.generate.ar as ar` resolves against the package's
        # re-exported `generate` function, not the submodule.
        src = inspect.getsource(importlib.import_module("mlx_vlm.generate.ar"))
        for field in ("self._prompt_batch", "_processed_prompt_columns", "_inputs_embeds",
                      "_cached_tokens_per_row", "def _release_apc_meta_blocks", "self._apc_meta"):
            assert field in src, field

    def test_the_end_thinking_fields_still_exist(self):
        """vlm_engine.generate arms a mid-stream end of thinking (the
        reasoning-end routes) through private fields, read with getattr
        defaults: a rename upstream makes it do nothing, silently, the way a
        moved restore site left the #2356 carry installed and idle. Pin each
        name, and the criteria behaviour the arming relies on: with the budget
        exceeded and the first forced token already injected, the next call
        returns the rest of the closing sequence."""
        import importlib
        from types import SimpleNamespace

        from mlx_vlm.utils import ThinkingBudgetCriteria

        src = inspect.getsource(importlib.import_module("mlx_vlm.generate.ar"))
        for field in ("self._generation_batch", "self._next_tokens",
                      "self.thinking_budget_criteria"):
            assert field in src, field

        ids = {"<think>": [7], "</think>": [8], "\n": [9]}
        tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: ids.get(s, [1]))
        crit = ThinkingBudgetCriteria(tok, 0, thinking_end_token="</think>",
                                      thinking_start_token="<think>", enable_thinking=True,
                                      prompt_preopens_thinking=True)
        for name in ("in_thinking", "budget_exceeded", "thinking_budget",
                     "thinking_start_token_id", "thinking_end_token_id"):
            assert hasattr(crit, name), name
        assert crit.in_thinking and crit._forced_sequence == [9, 8]
        crit.thinking_budget, crit.budget_exceeded = 0, True
        crit._forced_index = 1          # vlm_engine injected the newline itself
        assert crit(5) == 8, "the criteria no longer finishes a closing sequence it was armed into"

    def test_the_memory_pressure_signals_still_exist(self):
        """vlm_engine.apc_memory_pressure reads these to say a miss was APC
        holding back for memory rather than an ordinary miss."""
        from heylook_llm.providers.common.vlm_engine import make_apc_manager

        mgr = make_apc_manager()
        assert "memory_evictions" in mgr.stats_snapshot()
        assert isinstance(mgr._memory_headroom(), int)
        assert isinstance(mgr.memory_reserve_bytes, int)

    def test_apc_takes_our_overrides_and_no_disk(self, monkeypatch):
        from heylook_llm.providers.common.vlm_engine import (
            APC_CHECKPOINT_ENTRIES, APC_CHECKPOINT_INTERVAL_TOKENS, APC_MEMORY_ENV,
            APC_MEMORY_SHARE, make_apc_manager)

        # The byte budget is ours (a share of the working set), not mlx-vlm's
        # 8 GiB ceiling: an override key mlx-vlm stops reading would put every
        # model back on that ceiling with nothing failing. An operator's
        # APC_MEMORY_MAX_GB still wins.
        monkeypatch.delenv(APC_MEMORY_ENV, raising=False)
        mgr = make_apc_manager()
        assert mgr._working_set_bytes, "mlx-vlm no longer reads the working set it sizes from"
        assert mgr.memory_max_bytes == int(mgr._working_set_bytes * APC_MEMORY_SHARE)
        monkeypatch.setenv(APC_MEMORY_ENV, "3")
        assert make_apc_manager().memory_max_bytes == 3 * 2**30
        monkeypatch.delenv(APC_MEMORY_ENV)

        mgr = make_apc_manager()
        assert mgr.disk is None
        # vlm_engine's "was the cache empty" check reads these two stores
        assert isinstance(mgr._exact_cache, dict) and isinstance(mgr.hash_table, dict)
        # refresh_snapshots re-derives a snapshot's key the way the store does
        from collections import OrderedDict
        from mlx_vlm import apc as _apc
        assert isinstance(mgr._exact_cache, OrderedDict) and hasattr(mgr.lock, "acquire")
        assert "key = _sequence_hash(token_tuple, extra_hash, self.block_size)" in \
            inspect.getsource(_apc.APCManager.store_exact_cache)
        assert mgr.checkpoint_interval_tokens == APC_CHECKPOINT_INTERVAL_TOKENS
        assert mgr._exact_cache_max == APC_CHECKPOINT_ENTRIES

    def test_our_capture_rule_is_upstreams_with_its_own_count(self):
        # install_capture_policy replaces the coordinator's checkpoint_lengths
        # per generator. Without boundaries, and with the capture count set
        # to the store size, it must reproduce mlx-vlm's own rule exactly --
        # so an upstream change to that rule fails here instead of drifting.
        import importlib
        from types import SimpleNamespace

        from mlx_vlm.apc_coordinator import APCCoordinator
        from heylook_llm.providers.common.vlm_engine import (
            capture_lengths,
            install_capture_policy,
        )

        for final, entries, interval in [(1000, 3, 64), (130, 3, 64), (5000, 5, 100), (40, 3, 64)]:
            mgr = SimpleNamespace(checkpoint_interval_tokens=interval, _exact_cache_max=entries,
                                  disk=None, block_size=16, exact_cache_min_tokens=16,
                                  checkpoint_prefix_length=lambda *_a, **_kw: 0)
            stub = SimpleNamespace(manager=mgr, checkpoint_len=lambda ids, media, f=final: f)
            upstream = APCCoordinator.checkpoint_lengths(stub, list(range(final + 1)), set())
            ours = capture_lengths(final, interval=interval, block_size=16, captures=entries,
                                   min_tokens=16)
            assert ours == upstream, (final, entries, interval)

        # Verify install_capture_policy's replacement accepts every parameter
        # APCCoordinator.checkpoint_lengths takes (including extra_hash and
        # stable_prefix_len), retains real boundaries >= interval apart, skips
        # <64-token micro-deltas, and adds coarse interior checkpoints.
        stable_val = 220
        mgr = SimpleNamespace(checkpoint_interval_tokens=64, _exact_cache_max=32,
                              disk=None, block_size=16, exact_cache_min_tokens=16,
                              checkpoint_prefix_length=lambda *_a, **_kw: stable_val)
        coord = SimpleNamespace(enabled=True, is_checkpoint=True, manager=mgr,
                                checkpoint_len=lambda ids, media: 400)
        bg = SimpleNamespace(apc=coord)
        install_capture_policy(bg, [32])
        expected_params = [
            name for name in inspect.signature(APCCoordinator.checkpoint_lengths).parameters
            if name != "self"
        ]
        assert list(inspect.signature(coord.checkpoint_lengths).parameters) == expected_params
        got = coord.checkpoint_lengths(list(range(401)), set(), extra_hash=7, stable_prefix_len=128)
        assert 32 in got and 128 in got and 220 in got and 400 in got
        stable_val = 48  # 48 - 32 = 16 < 64: suppressed as micro-delta
        got_micro = coord.checkpoint_lengths(list(range(401)), set(), extra_hash=7)
        assert 32 in got_micro and 48 not in got_micro
        coord_long = SimpleNamespace(
            enabled=True,
            is_checkpoint=True,
            manager=SimpleNamespace(
                checkpoint_interval_tokens=64,
                _exact_cache_max=32,
                disk=None,
                block_size=16,
                exact_cache_min_tokens=16,
                checkpoint_prefix_length=lambda *_a, **_kw: 0,
            ),
            checkpoint_len=lambda ids, media: 2174,
        )
        bg_long = SimpleNamespace(apc=coord_long)
        install_capture_policy(bg_long, [])
        assert 1024 in coord_long.checkpoint_lengths(list(range(2175)), set())

        # ... and the generator builds its coordinator per instance and asks
        # it (not a module function) for the lengths, so the override binds.
        src = inspect.getsource(importlib.import_module("mlx_vlm.generate.ar"))
        assert "self.apc = (" in src and "APCCoordinator(apc_manager, model)" in src
        assert "coordinator.checkpoint_lengths(" in src
        for attr in ("enabled", "is_checkpoint", "checkpoint_len"):
            assert hasattr(APCCoordinator, attr), attr

    def test_install_media_token_ids_covers_nested_vlm_configs(self, caplog):
        import importlib
        import logging
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from mlx_vlm import apc as _apc
        from mlx_vlm.generate.ar import BatchGenerator
        from mlx_vlm.models.gemma4.config import ModelConfig as Gemma4ModelConfig, TextConfig as Gemma4TextConfig
        from heylook_llm.providers.common.vlm_engine import (
            install_media_token_ids,
            multimodal_token_ids,
        )

        # Upstream BatchGenerator._apc_media_token_ids takes only self and is called
        # by all four APC boundary/suffix checks.
        assert list(inspect.signature(BatchGenerator._apc_media_token_ids).parameters) == ["self"]
        ar_src = inspect.getsource(importlib.import_module("mlx_vlm.generate.ar"))
        for callsite in (
            "_apc_safe_prefix_lookup_min",
            "_apc_suffix_is_text_only",
            "_apc_exact_checkpoint_len",
            "_apc_exact_checkpoint_lengths",
        ):
            assert f"def {callsite}(" in ar_src
        assert ar_src.count("self._apc_media_token_ids()") >= 5

        cfg = Gemma4ModelConfig(
            text_config=Gemma4TextConfig(),
            image_token_id=258880,
            audio_token_id=258881,
        )
        assert _apc.multimodal_token_ids_from_config(cfg.text_config) == set()

        fake_vlm = SimpleNamespace(
            config=cfg,
            language_model=SimpleNamespace(config=cfg.text_config),
        )
        proc = SimpleNamespace(video_token_id=258884)
        assert multimodal_token_ids(fake_vlm, proc) == {258880, 258881, 258884}

        bg = SimpleNamespace(_apc_media_token_ids=lambda: {999})
        assert install_media_token_ids(bg, fake_vlm, proc) is True
        assert bg._apc_media_token_ids() == {999, 258880, 258881, 258884}

        # Verify APC checkpoint boundary advances past a 280-token image span instead
        # of splitting at token 256.
        toks = [1, 2, *([258880] * 280), 3, 4, 5]
        adjusted = _apc.adjust_prefix_to_text_suffix_boundary(
            toks,
            256,
            bg._apc_media_token_ids(),
            max_prefix_tokens=len(toks) - 1,
        )
        assert adjusted == 282

        # Mock / changed signature guards must stand down cleanly.
        assert install_media_token_ids(MagicMock(), fake_vlm, proc) is False
        assert multimodal_token_ids(MagicMock(), MagicMock()) == set()
        bad_bg = SimpleNamespace(_apc_media_token_ids=lambda extra: set())
        with caplog.at_level(logging.WARNING):
            assert install_media_token_ids(bad_bg, fake_vlm, proc) is False
        assert any("stood down" in r.message for r in caplog.records)

    def test_the_salt_helpers_take_what_we_pass(self):
        from mlx_vlm import apc as _apc
        from mlx_vlm.tokenizer_utils import make_streaming_detokenizer  # noqa: F401

        salt = inspect.signature(_apc.semantic_extra_hash).parameters
        for name in ("image_hash", "media", "model", "processor"):
            assert name in salt, name
        assert "pixel_values" in inspect.signature(_apc.hash_image_payload).parameters


class TestSpeculativeSurface:
    """What MLX speculative decoding consumes (vlm_engine, mlx_provider,
    loader_routing.mlx_drafter_kind)."""

    def test_the_drafter_surface_we_call(self):
        from mlx_vlm.generate.ar import BatchGenerator, SpeculativeGenerationBatch
        from mlx_vlm.speculative import drafters
        from mlx_vlm.speculative.drafters import mtp_split

        params = inspect.signature(BatchGenerator.__init__).parameters
        for name in ("draft_model", "draft_kind", "draft_block_size"):
            assert name in params, name
        for name in ("load_drafter", "validate_drafter_compatibility"):
            assert callable(getattr(drafters, name)), name
        assert isinstance(drafters.DRAFTER_KIND_BY_MODEL_TYPE, dict)
        for name in ("get_mtp_splitter", "detect_mtp_splitter"):
            assert callable(getattr(mtp_split, name)), name
        assert isinstance(mtp_split.MTP_SPLITTERS, dict)
        # SpeculativeGenerationBatch takes no logits_processors natively, so
        # vlm_engine.drafting_blocker keeps logits processors off the fallback
        # BatchGenerator drafter while b1_runner runs MTP-safe stateless
        # penalties inside speculative_verify.verify_speculative_round. A
        # thinking budget drafts because the batch takes
        # thinking_budget_criteria (mlx-vlm#2641).
        spec = inspect.signature(SpeculativeGenerationBatch.__init__).parameters
        assert "logits_processors" not in spec, (
            "mlx-vlm's speculative batch now takes logits_processors: drop "
            "that rule from vlm_engine.drafting_blocker")
        assert "thinking_budget_criteria" in spec, (
            "mlx-vlm's speculative batch no longer takes thinking_budget_criteria: "
            "restore the thinking-budget rule in vlm_engine.drafting_blocker")

class TestCarriedPatches:
    """providers/common/mlx_vlm_patches.py applies heylook-owned load-time
    drafter shims over mlx-vlm. Each contract test verifies safe binding,
    upstream call-site/signature compatibility, and clean stand-down rather
    than blocking package bumps for upstream PR retirement."""

    def test_qwen4_moe_mtp_carry_accepts_only_what_upstream_would(self, monkeypatch):
        """PATCH_QWEN4_MOE_MTP (mlx-vlm#2899/#2911), both halves, against the
        real upstream registry and the real upstream target check.

        The registry half only adds an entry upstream lacks. The target half
        retries a refusal for a Qwen4-MoE target and for nothing else, and
        every other condition upstream checks still decides."""
        import copy
        from types import SimpleNamespace

        from mlx_vlm.speculative.drafters import mtp_split
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
            Qwen4ExpMTPDraftModel)
        from heylook_llm.providers.common import mlx_vlm_patches as patches

        upstream = dict(mtp_split.MTP_SPLITTERS)
        for moe_type, exp_type in patches.QWEN4_MOE_MTP_ALIASES.items():
            assert exp_type in upstream, (
                f"mlx-vlm no longer registers {exp_type}: the carry has nothing to alias")
            upstream.pop(moe_type, None)
        registry = dict(upstream, qwen4_moe_text="upstream:Landed")
        monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", registry)
        assert patches.install_qwen4_moe_mtp_splitters() is True
        assert registry["qwen4_moe"] == upstream["qwen4_exp"]
        assert registry["qwen4_moe_text"] == "upstream:Landed"
        assert patches.install_qwen4_moe_mtp_splitters() is False
        assert {k: v for k, v in registry.items() if not k.startswith("qwen4_moe")} == upstream

        def target(model_type, hc_count=4):
            return SimpleNamespace(language_model=SimpleNamespace(
                args=SimpleNamespace(model_type=model_type, hc_count=hc_count)))

        def refused(drafter, tgt):
            try:
                drafter.validate_target_compatibility(tgt)
            except ValueError:
                return True
            return False

        # The check reads only ``self.args.hc_count``, so the head is not built.
        drafter = Qwen4ExpMTPDraftModel.__new__(Qwen4ExpMTPDraftModel)
        drafter.args = SimpleNamespace(hc_count=4)
        assert not refused(drafter, target("qwen4_exp_text"))
        needed = refused(drafter, target("qwen4_moe_text"))

        assert patches.bind_qwen4_moe_mtp_target(drafter) is True
        assert patches.bind_qwen4_moe_mtp_target(drafter) is True
        assert type(drafter).__module__ == Qwen4ExpMTPDraftModel.__module__
        assert isinstance(drafter, Qwen4ExpMTPDraftModel)
        for candidate in (drafter, copy.copy(drafter)):
            for accepted in ("qwen4_exp", "qwen4_exp_text", *patches.QWEN4_MOE_MTP_ALIASES):
                assert not refused(candidate, target(accepted)), accepted
            assert refused(candidate, target("qwen4_moe_text", hc_count=2))
            assert refused(candidate, target("qwen3_5_moe_text"))
        if not needed:
            pytest.skip("upstream accepts a Qwen4-MoE target unaided: retire "
                        "PATCH_QWEN4_MOE_MTP and this test")

        # Not a Qwen4 drafter: left alone.
        assert patches.bind_qwen4_moe_mtp_target(SimpleNamespace()) is False
        assert patches.bind_qwen4_moe_mtp_target(None) is False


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
            for a, b in zip(masks_up, masks_bd):
                assert mx.array_equal(a, b).item()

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
