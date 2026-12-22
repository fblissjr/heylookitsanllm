"""Stage 1 regression tests: image/prefix cache fixes, multimodal inputs, and SpecReport telemetry."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from heylook_llm.providers.base import SpecReport
from heylook_llm.providers.common import prompt_pass, vlm_engine
from heylook_llm.models._primitives.processor import trim_visual_padding
from heylook_llm.providers.common.prefix_cache import PrefixCacheStore
from heylook_llm.providers.common.turn_checkpoints import (
    next_turn_checkpoint_positions_from_suffix,
)
from heylook_llm.providers.common.vision_feature_cache import (
    VisionFeatureCache,
    module_compute_dtype,
    prepare_per_image_vision_features,
)
from heylook_llm.providers.common.vlm_inputs import (
    prepare_multimodal_inputs,
)


@pytest.mark.unit
def test_tensor_content_hash_and_gemma4_ragged_multi_image_salt_invariant():
    """Image 1's prefix salt must be identical whether sent alone (4D mx.array)
    or alongside a differently-sized Image 2 (ragged list[np.ndarray])."""
    img1_np = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8) / 255.0
    img2_np = np.arange(3 * 6 * 10, dtype=np.float32).reshape(3, 6, 10) / 255.0

    assert vlm_engine._tensor_content_hash(mx.array(img1_np)) == vlm_engine._tensor_content_hash(
        img1_np
    )

    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=99),
        language_model=SimpleNamespace(config=SimpleNamespace()),
    )
    # Turn 1: 1 image -> stacked 4D mx.array [1, 3, 8, 8]
    prompt1 = [2, 10, 11, 99, 99, 99, 12, 13]
    raw1 = {"pixel_values": mx.array(img1_np[None, ...])}
    salt1 = vlm_engine.build_prefix_media_salt(prompt1, raw1, model, None)

    # Turn 2: Image 1 + differently-sized Image 2 -> ragged list[np.ndarray]
    prompt2 = [*prompt1, 14, 15, 99, 99, 16]
    raw2 = {"pixel_values": [img1_np, img2_np]}
    salt2 = vlm_engine.build_prefix_media_salt(prompt2, raw2, model, None)

    assert salt1.allows_media_suffix and salt2.allows_media_suffix
    # Text prefix before Image 1 matches
    assert salt1.salt_for_len(3) == salt2.salt_for_len(3)
    # Prefix through Image 1 matches identically despite Image 2 forcing ragged list!
    assert salt1.salt_for_len(len(prompt1)) == salt2.salt_for_len(len(prompt1))
    # Prefix after Image 2 differs from Image 1 alone
    assert salt2.salt_for_len(len(prompt2)) != salt1.salt_for_len(len(prompt1))


@pytest.mark.unit
def test_prepare_multimodal_inputs_forwards_add_special_tokens_on_kwargs_processor():
    """**kwargs processors (Gemma4Processor, Muse, etc.) must receive add_special_tokens=False
    through mlx_vlm.utils.prepare_inputs so multimodal turns never emit double <bos>."""
    from heylook_llm.models._primitives.processor import prepare_inputs as upstream_prepare_inputs

    class _FakeTokenizer:
        bos_token = "<bos>"
        bos_token_id = 2
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, add_special_tokens=True, **kwargs):
            del kwargs
            s = text[0] if isinstance(text, list) else text
            toks = [2 if part == "<bos>" else (99 if part == "<|image|>" else 10 + i) for i, part in enumerate(s.split())]
            if add_special_tokens:
                toks = [2, *toks]
            return SimpleNamespace(
                input_ids=np.array([toks], dtype=np.int32),
                attention_mask=np.ones((1, len(toks)), dtype=np.int32),
            )

    class _KwargsVLMProcessor:
        def __init__(self):
            self.tokenizer = _FakeTokenizer()
            self.seen_add_special = None

        def __call__(self, images=None, text=None, **kwargs):
            self.seen_add_special = kwargs.get("add_special_tokens", "<omitted>")
            tok_out = self.tokenizer(text=text, **kwargs)
            ids = tok_out.input_ids
            return {
                "input_ids": mx.array(ids),
                "attention_mask": mx.array(tok_out.attention_mask),
                "mm_token_type_ids": mx.array((ids == 99).astype(np.int32)),
                "pixel_values": [np.zeros((3, 8, 8), dtype=np.float64)],
            }

    from PIL import Image

    proc = _KwargsVLMProcessor()
    prompt = "<bos> hello <|image|> world"
    text_only = prepare_multimodal_inputs(
        proc, prompts=prompt, prepare_fn=upstream_prepare_inputs
    )
    img = Image.new("RGB", (16, 16), (10, 20, 30))
    with_img = prepare_multimodal_inputs(
        proc, images=[img], prompts=prompt, prepare_fn=upstream_prepare_inputs
    )
    assert proc.seen_add_special is False
    assert text_only["input_ids"].tolist() == with_img["input_ids"].tolist()
    # Ragged list[np.float64] converted cleanly to list[mx.float32]
    assert isinstance(with_img["pixel_values"], list)
    assert isinstance(with_img["pixel_values"][0], mx.array)
    assert with_img["pixel_values"][0].dtype == mx.float32


@pytest.mark.unit
def test_prepare_multimodal_inputs_strips_duplicate_bos_fallback_and_trims_ragged_padding():
    """Even if a processor ignores add_special_tokens=False, duplicate leading BOS is
    stripped across input_ids, attention_mask, and mm_token_type_ids; ragged lists trim -1."""
    proc = SimpleNamespace(
        tokenizer=SimpleNamespace(bos_token="<bos>", bos_token_id=2)
    )

    def _stub_prepare(_proc, **_kw):
        return {
            "input_ids": mx.array([[2, 2, 10, 99, 11]], dtype=mx.int32),
            "attention_mask": mx.array([[1, 1, 1, 1, 1]], dtype=mx.int32),
            "mm_token_type_ids": mx.array([[0, 0, 0, 1, 0]], dtype=mx.int32),
            "pixel_values": [
                np.ones((4, 8), dtype=np.float32),
                np.ones((6, 8), dtype=np.float64),
            ],
            "image_position_ids": [
                np.array([[0, 0], [0, 1], [-1, -1], [-1, -1]], dtype=np.int32),
                np.array([[0, 0], [0, 1], [1, 0], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32),
            ],
        }

    out = trim_visual_padding(
        prepare_multimodal_inputs(
            proc,
            images=["img1", "img2"],
            prompts="<bos> hello",
            prepare_fn=_stub_prepare,
        )
    )
    assert out["input_ids"].tolist() == [[2, 10, 99, 11]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert out["mm_token_type_ids"].tolist() == [[0, 0, 1, 0]]
    assert [tuple(x.shape) for x in out["pixel_values"]] == [(2, 8), (3, 8)]
    assert [tuple(x.shape) for x in out["image_position_ids"]] == [(2, 2), (3, 2)]
    assert out["pixel_values"][1].dtype == mx.float32


@pytest.mark.unit
def test_next_turn_checkpoint_positions_from_suffix_handles_expanded_images():
    """Multimodal suffix checkpoint finder locates the exact token boundary after expanded
    image placeholders without re-running the image processor."""
    vocab = {
        "<bos>": 2,
        "<|turn>user": 3,
        "<|image|>": 99,
        "describe": 10,
        "this": 11,
        "<turn|>": 12,
        "<|turn>model": 13,
        "<|channel>thought": 14,
        "<channel|>": 15,
        ".": 16,
    }

    def _tok(text: str) -> list[int]:
        return [vocab[w] for w in text.split() if w in vocab]

    formatted = "<bos> <|turn>user <|image|> describe this <turn|> <|turn>model <|channel>thought <channel|>"
    # Simulate <|image|> expanding to 50 image tokens (indices 2..52)
    expanded_prompt = [2, 3, *([99] * 50), 10, 11, 12, 13, 14, 15]

    def _render_history(msgs):
        # Next turn replaces empty thought channel with assistant reply '.'
        assert len(msgs) == 3
        return "<bos> <|turn>user <|image|> describe this <turn|> <|turn>model . <turn|> <|turn>user ."

    pos = next_turn_checkpoint_positions_from_suffix(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "describe this"}]}],
        formatted,
        expanded_prompt,
        _render_history,
        _tok,
        min_pos=52,
    )
    # Tail drop is [<|channel>thought, <channel|>] (2 tokens); checkpoint = len - 2 - 1 = 55
    assert pos == [len(expanded_prompt) - 3]
    assert expanded_prompt[: pos[0]][-1] == 12  # prefix ends at <turn|>, before <|turn>model/<|channel>thought


@pytest.mark.unit
def test_gemma4_vision_feature_cache_uses_compute_dtype_for_quantized_embeddings():
    """Quantized Gemma 4 embed_tokens has uint32 weight and bfloat16 scales; skipped
    in-prefix image slots must allocate bfloat16 zeros, never uint32."""
    quant_embed = SimpleNamespace(
        weight=mx.zeros((16, 4), dtype=mx.uint32),
        scales=mx.ones((16, 1), dtype=mx.bfloat16),
    )
    assert module_compute_dtype(quant_embed) == mx.bfloat16

    encode_calls = []
    model = SimpleNamespace(
        _heylook_supports_cached_image_features=True,
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=16)),
        language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=quant_embed)),
        encode_image=lambda pv, pos=None: encode_calls.append(1) or mx.zeros((1, 4, 16), dtype=mx.bfloat16),
    )
    vcache = VisionFeatureCache(max_entries=8)
    breakdown: dict[str, int] = {}
    assembled, hits, total = prepare_per_image_vision_features(
        model,
        {"pixel_values": mx.zeros((1, 3, 8, 8), dtype=mx.float32)},
        vision_cache=vcache,
        per_image_keys=("img_a",),
        cached_prefix_len=12,
        image_spans=((2, 6),),
        breakdown=breakdown,
    )
    assert encode_calls == []
    assert assembled is not None
    assert assembled.dtype == mx.bfloat16
    assert tuple(assembled.shape) == (1, 4, 16)
    assert hits == 1 and total == 1
    assert breakdown == {"feature_hits": 0, "prefix_skipped": 1}


@pytest.mark.unit
def test_prefix_cache_store_granular_miss_reasons_and_cow_headroom():
    from heylook_llm.models._primitives.caches import ArraysCache, KVCache, RotatingKVCache

    def _kv(n: int) -> list[KVCache]:
        c = KVCache()
        x = mx.ones((1, 1, n, 4), dtype=mx.float32)
        c.update_and_fetch(x, x)
        mx.eval(c.keys, c.values)
        return [c]

    store = PrefixCacheStore(max_entries=2)
    assert store.lookup_full([1]).miss_reason == "prompt_too_short"
    assert store.lookup_full([1, 2, 3, 4]).miss_reason == "empty"

    assert store.store([2, 10, 11, 12, 13], _kv(5), extra_hash=100)
    # Wrong salt
    assert store.lookup_full([2, 10, 11, 12, 13, 14], extra_hash=999).miss_reason == "salt_mismatch"
    # BOS shifted (missing BOS at index 0, and double <bos> with min_prefix_tokens=1)
    assert store.lookup_full([10, 11, 12, 13, 14], extra_hash=100).miss_reason == "bos_mismatch"
    assert (
        store.lookup_full(
            [2, 2, 10, 11, 12, 13], extra_hash=100, min_prefix_tokens=1
        ).miss_reason
        == "bos_mismatch"
    )
    # Completely unrelated tokens
    assert store.lookup_full([7, 8, 9, 10, 11], extra_hash=100).miss_reason == "no_common_prefix"
    # Boundary rejected
    res_b = store.lookup_full(
        [2, 10, 11, 12, 13, 14],
        extra_hash=100,
        boundary_is_valid=lambda _m: False,
    )
    assert res_b.miss_reason == "boundary_rejected"
    assert res_b.best_rejected_len == 5

    # Rotating min_match_len rejection
    rot = RotatingKVCache(max_size=4, keep=0)
    x = mx.ones((1, 1, 24, 4), dtype=mx.float32)
    rot.update_and_fetch(x, x)
    mx.eval(rot.keys, rot.values)
    store_rot = PrefixCacheStore(max_entries=4)
    assert store_rot.store(list(range(100, 124)), [rot], extra_hash=1)
    res_rot = store_rot.lookup_full([100, 101, 102, 999, 998], extra_hash=1)
    assert res_rot.miss_reason == "rotating_min_match_len"
    assert res_rot.best_rejected_len == 3

    # Recurrent exact-match rejection
    arr = ArraysCache(size=1)
    arr[0] = mx.zeros((1, 4), dtype=mx.float32)
    mx.eval(arr[0])
    store_rec = PrefixCacheStore(max_entries=4)
    assert store_rec.store([1, 2, 3, 4, 5, 6], [arr], extra_hash=1)
    res_rec = store_rec.lookup_full([1, 2, 3, 4, 9, 9, 9], extra_hash=1)
    assert res_rec.miss_reason == "recurrent_no_exact_match"
    assert res_rec.best_rejected_len == 4

    # LRU eviction increments lru_evictions without double-evicting
    assert store.store([3, 20, 21, 22, 23], _kv(5), extra_hash=100)
    assert store.store([4, 30, 31, 32, 33], _kv(5), extra_hash=100)
    snap = store.stats_snapshot()
    assert snap["entries"] == 2
    assert snap["lru_evictions"] == 1

    # CoW headroom must NOT double-count live prompt_cache bytes when headroom >= reserve
    store_cow = PrefixCacheStore(
        memory_max_bytes=10 * 1024 * 1024,
        max_entries=8,
        memory_reserve_bytes=5_000,
        headroom_fn=lambda: 6_000,  # > reserve (5_000), < reserve + slab (13_192)
    )
    assert store_cow.store(list(range(1, 33)), _kv(32), extra_hash=1)
    assert store_cow.stats_snapshot()["memory_evictions"] == 0


@pytest.mark.unit
def test_cache_report_granular_causes_and_non_consuming_hit():
    stats = {"memory_evictions": 2}
    mgr = SimpleNamespace(
        stats_snapshot=lambda: dict(stats),
        memory_reserve_bytes=1 << 30,
        memory_headroom_bytes=lambda: 10 << 30,
    )
    # Non-consuming peek must leave evictions visible for the next miss
    assert "evicted 2 entries" in vlm_engine.apc_memory_pressure(mgr, consume=False)
    assert "evicted 2 entries" in vlm_engine.apc_memory_pressure(mgr, consume=True)
    assert vlm_engine.apc_memory_pressure(mgr, consume=True) is None

    # Granular causes beat blanket new_image_set on media misses
    rep_bos = vlm_engine.cache_report(
        100, 0, has_media=True, miss_reason="bos_mismatch"
    )
    assert rep_bos.cause == "bos_mismatch"

    rep_ncp = vlm_engine.cache_report(
        100, 0, has_media=True, miss_reason="no_common_prefix"
    )
    assert rep_ncp.cause == "no_common_prefix"

    # The window is blamed only when it cost a prefix worth reusing; any two
    # prompts share the template's opening tokens.
    for shared, cause in ((3, "no_common_prefix"), (2000, "rotating_min_match_len")):
        rep_rot = vlm_engine.cache_report(
            3000, 0, miss_reason="rotating_min_match_len", best_rejected_len=shared
        )
        assert rep_rot.cause == cause

    rep_salt = vlm_engine.cache_report(
        100, 0, has_media=True, miss_reason="salt_mismatch"
    )
    assert rep_salt.cause == "new_image_set"

    rep_rank = vlm_engine.cache_report(100, 0, miss_reason="rank_evicted")
    assert rep_rank.cause == "rank_evicted"


@pytest.mark.unit
def test_spec_report_tokens_per_round_excludes_prefill_bonus_and_tracks_hit_cap():
    rep = SpecReport(
        accepted=18,
        drafted=27,
        emitted=28,  # 1 prefill first_tok + 27 round tokens across 9 rounds
        rounds=9,
        block_size=4,
        round_emitted=27,
        full_rounds=9,
        hit_cap_rounds=6,
        rounds_per_second=25.0,
    )
    assert rep.tokens_per_round == pytest.approx(3.0)
    assert rep.hit_cap_rate == pytest.approx(6 / 9)
    # Stage 6 exposes the additive speculative counters on the wire.
    wire = rep.to_wire()
    assert set(wire) == {
        "drafted",
        "accepted",
        "emitted",
        "acceptance_rate",
        "draft_share",
        "rounds",
        "block_size",
        "tokens_per_round",
        "rounds_per_second",
        "hit_cap_rate",
    }
    assert wire["tokens_per_round"] == pytest.approx(3.0)
    assert wire["hit_cap_rate"] == pytest.approx(0.667, abs=1e-3)
    assert wire["rounds_per_second"] == pytest.approx(25.0)
    # Derive check: make_prefix_cache_store uses vlm_engine.APC_CHECKPOINT_ENTRIES (64)
    assert vlm_engine.APC_CHECKPOINT_ENTRIES == 64
    store = vlm_engine.make_prefix_cache_store()
    assert store is not None and store.max_entries == 64
    assert prompt_pass.get_or_create_b1_cache(store) is store
    assert prompt_pass.get_or_create_b1_cache(None) is None
