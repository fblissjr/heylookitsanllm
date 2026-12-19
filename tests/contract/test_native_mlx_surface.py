"""Contract pins for Heylook's native pure-MLX runtime surface (zero ``mlx_vlm``).

Replaces the retired ``test_mlxvlm_surface.py`` after Wave B3B completed the
exit from ``mlx-vlm``. Pins exact signatures, return shapes, caching kwargs,
video-window processor hooks, speculative helper exports, and DFlash B=1
capability gating on our owned ``heylook_llm.models.*`` packages.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from heylook_llm.models._primitives import processor as native_processor
from heylook_llm.models._primitives import speculative_ops


class TestPrepareInputs:
    def test_signature_accepts_our_kwargs(self):
        sig = inspect.signature(native_processor.prepare_inputs)
        for name in ("processor", "images", "prompts", "image_token_index"):
            assert name in sig.parameters, (
                f"prepare_inputs lost its '{name}' parameter"
            )
            assert sig.parameters[name].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )

    def test_returns_dict_with_input_ids_and_attention_mask(self):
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

        result = native_processor.prepare_inputs(
            _FakeProcessor(),
            images=None,
            prompts="hello",
            image_token_index=None,
        )
        assert "input_ids" in result
        assert "attention_mask" in result
        assert result.get("pixel_values") is None
        assert hasattr(result["input_ids"], "shape")

    def test_vision_branch_produces_pixel_values_key(self):
        src = inspect.getsource(native_processor.prepare_inputs)
        assert '"pixel_values"' in src


class TestApplyChatTemplate:
    def test_signature_accepts_our_kwargs(self):
        sig = inspect.signature(native_processor.apply_chat_template)
        for name in ("processor", "config", "prompt", "num_images", "return_messages"):
            assert name in sig.parameters, f"apply_chat_template lost '{name}'"

    def test_return_messages_shape_and_vlm_rendering_with_depth(self):
        from PIL import Image

        from heylook_llm.chat_template_files import _engine_environment
        from heylook_llm.config import (
            ChatMessage,
            ImageContentPart,
            ImageUrl,
            TextContentPart,
        )
        from heylook_llm.providers.common.vlm_inputs import (
            prepare_vlm_inputs_parallel,
        )
        from heylook_llm.providers.mlx_provider import vlm_apply_chat_template

        msgs = native_processor.apply_chat_template(
            processor=None,
            config={"model_type": "qwen3_5"},
            prompt=[{"role": "user", "content": "describe this image"}],
            num_images=1,
            return_messages=True,
        )
        assert isinstance(msgs, list) and msgs[0]["role"] == "user"
        assert isinstance(msgs[0]["content"], list)
        item_types = {
            item.get("type") for item in msgs[0]["content"] if isinstance(item, dict)
        }
        assert {"image", "text"} <= item_types

        env = _engine_environment()
        body = (
            "{% for m in messages %}<{{ m['role'] }}>"
            "{% if m['content'] is string %}{{ m['content'] }}{% else %}"
            "{% for c in m['content'] %}{% if c['type'] == 'image' %}<IMG>"
            "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}"
            "<assistant effort={{ reasoning_strength | default('unset') }}>{% endif %}"
        )

        class _Tok:
            def apply_chat_template(
                self, messages, tokenize=False, add_generation_prompt=True, **kw
            ):
                return env.from_string(body).render(
                    messages=messages,
                    add_generation_prompt=add_generation_prompt,
                    **kw,
                )

        class _Proc:
            image_token = "<IMG>"
            tokenizer = _Tok()

        class _Cfg(dict):
            def __init__(self):
                super().__init__(model_type="qwen3_5")
                self.model_type = "qwen3_5"

        class _Loader:
            def load_images_parallel(self, urls):
                return [Image.new("RGB", (8, 8), "red") for _ in urls]

        chat = [
            ChatMessage(
                role="user",
                content=[
                    ImageContentPart(
                        type="image_url",
                        image_url=ImageUrl(url="https://example.test/a.png"),
                    ),
                    TextContentPart(type="text", text="what is this?"),
                ],
            )
        ]
        images, prompt, has_images, _ = prepare_vlm_inputs_parallel(
            chat,
            _Proc(),
            _Cfg(),
            _Loader(),
            vlm_apply_chat_template,
            enable_thinking=True,
            depth={"reasoning_strength": "low"},
        )
        assert has_images and len(images) == 1
        assert prompt.count("<IMG>") == 1, prompt
        assert "what is this?" in prompt
        assert "effort=low" in prompt, prompt


class TestVisionFeatureCachePatterns:
    def test_native_families_read_vision_cache_kwargs(self):
        from heylook_llm.models.gemma4.model import Gemma4ModelWrapper
        from heylook_llm.models.qwen3_5.model import Qwen3_5ModelWrapper

        for cls in (Gemma4ModelWrapper, Qwen3_5ModelWrapper):
            src = inspect.getsource(cls.get_input_embeddings)
            assert '"vision_cache"' in src and '"_image_key"' in src, cls.__name__


class TestNativeGemma4VisionAndMasks:
    def test_position_embeddings_direct_gather_and_masks(self):
        import mlx.core as mx

        from heylook_llm.models._primitives.caches import (
            KVCache,
            RotatingKVCache,
        )
        from heylook_llm.models.gemma4.config import (
            Gemma4TextConfig,
            Gemma4VisionConfig,
        )
        from heylook_llm.models.gemma4.language import Gemma4LanguageModel
        from heylook_llm.models.gemma4.vision import VisionPatchEmbedder

        with mx.stream(mx.cpu):
            mx.random.seed(7)
            vcfg = Gemma4VisionConfig(hidden_size=8, position_embedding_size=16)
            emb = VisionPatchEmbedder(vcfg)
            emb.position_embedding_table = mx.random.normal((2, 16, 8))
            positions = mx.random.randint(0, 16, (2, 6, 2))
            positions = mx.where(
                mx.arange(6)[None, :, None] >= mx.array([[[6]], [[4]]]),
                -1,
                positions,
            )
            padding = mx.all(positions == -1, axis=-1)
            out = emb._position_embeddings(positions, padding)
            mx.eval(out)
            assert tuple(out.shape) == (2, 6, 8)
            assert np.isfinite(np.asarray(out)).all()
            assert np.allclose(np.asarray(out)[1, 4:], 0.0)

            tcfg = Gemma4TextConfig(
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
            )
            lm = Gemma4LanguageModel(tcfg)
            c = [RotatingKVCache(8, keep=0), KVCache()]
            h_vis = mx.random.normal((1, 6, 16))
            mm = mx.array([[0, 1, 1, 1, 0, 0]], dtype=mx.int32)
            masks_vis = lm.model._make_masks(h_vis, c, mm)
            assert isinstance(masks_vis[0], mx.array) and masks_vis[0].ndim >= 2
            assert masks_vis[1] == "causal"

            # Unpadded single-row text cold prefill uses causal fast path
            assert lm.model._make_masks(
                mx.random.normal((1, 5, 16)), c, None
            ) == ["causal", "causal"]


class TestVideoWindowHooks:
    """providers/video_windows.py relies on EmbeddingGemma2VideoProcessor hooks."""

    def test_decoder_takes_sampler_and_preprocess_takes_decoded_frames(self):
        from heylook_llm.models.embedding_gemma2.video_processor import (
            EmbeddingGemma2VideoProcessor as P,
        )

        assert list(inspect.signature(P._decode_video).parameters)[-2:] == [
            "path",
            "sampler",
        ]
        assert "video_metadata" in inspect.signature(P.preprocess).parameters
        source = inspect.getsource(P.preprocess)
        assert "do_sample_frames" in source


class TestSpeculativeSurface:
    def test_speculative_ops_exports_and_no_private_mtp_calls(self):
        common_dir = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "heylook_llm"
            / "providers"
            / "common"
        )
        private_accesses: list[str] = []
        for fname in ("speculative_session.py", "dflash_runtime.py", "b1_runner.py"):
            tree = ast.parse(
                (common_dir / fname).read_text(encoding="utf-8"), filename=fname
            )
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in ("_mtp", "mtp")
                    and node.attr.startswith("_mtp_")
                ):
                    private_accesses.append(
                        f"{fname}:{node.lineno}:{node.value.id}.{node.attr}"
                    )
        assert not private_accesses, private_accesses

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

    def test_dflash_b1_supported_contract(self):
        from heylook_llm.models._primitives.dflash import (
            DFlash2Config,
            DFlash2DraftModel,
        )
        from heylook_llm.providers.common.dflash_runtime import dflash_b1_supported

        dummy_target = SimpleNamespace(
            language_model=SimpleNamespace(
                rollback_speculative_cache=lambda *a, **k: None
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
        unsupported = SimpleNamespace(
            config=SimpleNamespace(target_layer_ids=[0], mask_token_id=1),
            _embed_input_tokens=lambda x: x,
            _logits=lambda x: x,
            reset=lambda *a, **k: [],
            norm=lambda x: x,
            rope=lambda x, offset=0: x,
            fc=lambda x: x,
            hidden_norm=lambda x: x,
            layers=[
                SimpleNamespace(
                    input_layernorm=lambda x: x,
                    post_attention_layernorm=lambda x: x,
                    mlp=lambda x: x,
                    self_attn=SimpleNamespace(
                        q_proj=lambda x: x,
                        o_proj=lambda x: x,
                        q_norm=lambda x: x,
                        k_norm=lambda x: x,
                        is_sliding=False,
                        is_causal=False,
                        scale=0.125,
                        n_heads=2,
                        n_kv_heads=2,
                        head_dim=16,
                    ),
                )
            ],
        )
        assert dflash_b1_supported(dummy_target, dflash2) is True
        assert dflash_b1_supported(dummy_target, unsupported) is False
