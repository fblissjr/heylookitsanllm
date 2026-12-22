"""Unit tests for Phase 1 prefix-scoped media APC, image-suffix restore,
per-image VisionFeatureCache, intermediate mRoPE deltas, and Gemma 4
offset-aware bidirectional vision masks."""

from types import SimpleNamespace
from typing import Optional
import mlx.core as mx
import pytest
from PIL import Image

from heylook_llm.providers.common import b1_runner, prompt_pass, vlm_engine
from heylook_llm.providers.common.prefix_cache import PrefixCacheStore
from heylook_llm.providers.common.vision_feature_cache import (
    VisionFeatureCache,
    image_content_key,
    per_image_content_keys,
    prepare_per_image_vision_features,
)


VISION_START = 900
IMG_PAD = 901
VISION_END = 902


class _DummyDetok:
    def __init__(self):
        self.last_segment = ""

    def add_token(self, tok: int):
        self.last_segment = f"<{tok}>"

    def finalize(self):
        self.last_segment = ""


def _make_fake_apc():
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    return PrefixCacheStore(
        memory_max_bytes=64 * 1024 * 1024,
        max_entries=32,
        memory_reserve_bytes=0,
    )


def _make_qwen_like_vlm(*, with_recurrent: bool, hidden_dim: int = 4, vocab_size: int = 64):
    """Toy Qwen4/Qwen3.5-like VLM tracking ViT calls and LM prefill lengths."""
    from heylook_llm.models._primitives.caches import ArraysCache, KVCache, RotatingKVCache

    lm_calls: list[dict] = []
    vit_calls: list[list[list[int]]] = []

    class _PatchProj:
        weight = mx.zeros((hidden_dim, 3), dtype=mx.float32)

    class _VisionTower:
        spatial_merge_size = 2
        patch_embed = SimpleNamespace(proj=_PatchProj())

        def __call__(self, pixel_values: mx.array, grid_thw: mx.array):
            grids = [[int(x) for x in r] for r in grid_thw.tolist()]
            vit_calls.append(grids)
            out_rows = []
            off = 0
            for t, h, w in grids:
                p = t * h * w
                toks = p // 4
                # Deterministic features derived from patch values so distinct images diverge.
                val = mx.mean(pixel_values[off : off + p]).reshape(1, 1)
                out_rows.append(mx.broadcast_to(val, (toks, hidden_dim)))
                off += p
            return mx.concatenate(out_rows, axis=0), []

    class _LM:
        def __init__(self):
            self._rope_deltas = None
            self.config = SimpleNamespace(model_type="qwen4_moe_text")

        def make_cache(self):
            layers = [KVCache(), RotatingKVCache(max_size=128, keep=0)]
            if with_recurrent:
                layers.append(ArraysCache(1))
            return layers

        def __call__(
            self,
            input_ids,
            cache=None,
            inputs_embeds=None,
            logits_to_keep=None,
            **kwargs,
        ):
            seq_len = int(
                inputs_embeds.shape[1]
                if inputs_embeds is not None
                else input_ids.shape[1]
            )
            lm_calls.append({"seq_len": seq_len, "offset_before": int(cache[0].offset), "kwargs": dict(kwargs)})
            # Key/value carry mean of inputs_embeds so differing images produce differing cache states.
            sig = (
                mx.mean(inputs_embeds, axis=-1, keepdims=True)
                if inputs_embeds is not None
                else input_ids.astype(mx.float32)[..., None] * 0.01
            )
            k = mx.broadcast_to(sig[:, None, :, :], (1, 1, seq_len, 2))
            v = k * 2.0
            for c in cache:
                if type(c) is ArraysCache:
                    prev = c.cache[0] if c.cache[0] is not None else mx.zeros((1, 2))
                    c.cache[0] = prev + mx.sum(k[:, 0, :, :], axis=1)
                else:
                    c.update_and_fetch(k, v)

            last_pos = int(cache[0].offset)
            # Depend on accumulated cache state so corrupted restores surface immediately.
            state_val = float(mx.sum(cache[0].keys[:, :, :last_pos, :]).item())
            target_tok = 4 + (abs(int(round(state_val * 10))) % (vocab_size - 8))
            one_hot = (mx.arange(vocab_size) == target_tok).astype(mx.float32) * 20.0
            return SimpleNamespace(logits=one_hot.reshape(1, 1, vocab_size))

    class _OuterModel:
        _heylook_supports_cached_image_features = True

        def __init__(self):
            self.config = SimpleNamespace(
                model_type="qwen4_moe",
                image_token_id=IMG_PAD,
                image_token_index=IMG_PAD,
                vision_start_token_id=VISION_START,
                vision_end_token_id=VISION_END,
                vision_config=SimpleNamespace(
                    spatial_merge_size=2,
                    out_hidden_size=hidden_dim,
                    deepstack_visual_indexes=[],
                ),
            )
            self.vision_tower = _VisionTower()
            self.language_model = _LM()

        def get_input_embeddings(self, input_ids, pixel_values=None, mask=None, **kw):
            ids_list = input_ids[0].tolist()
            n = len(ids_list)
            base = (input_ids.astype(mx.float32) * 0.01)[..., None]
            emb = mx.broadcast_to(base, (1, n, hidden_dim))
            if pixel_values is not None:
                cached_feats = kw.get("cached_image_features")
                if cached_feats is None:
                    cached_feats, _ = self.vision_tower(pixel_values, kw["image_grid_thw"])
                # Scatter image features into IMG_PAD positions.
                img_positions = [i for i, t in enumerate(ids_list) if t == IMG_PAD]
                assert len(img_positions) == int(cached_feats.shape[0])
                rows = [emb[0, i] for i in range(n)]
                for feat_idx, tok_pos in enumerate(img_positions):
                    rows[tok_pos] = cached_feats[feat_idx]
                emb = mx.stack(rows, axis=0)[None, :, :]
            # Build deterministic 3D mRoPE position_ids: text advances by 1,
            # each image span compresses spatially (4 tokens -> 2 max coords).
            pos = []
            cur = 0
            i = 0
            while i < n:
                if ids_list[i] == IMG_PAD:
                    j = i
                    while j < n and ids_list[j] == IMG_PAD:
                        j += 1
                    span = j - i
                    # Compress by half to simulate 2D grid coordinates.
                    for k in range(span):
                        pos.append([cur, cur + (k // 2), cur + (k % 2)])
                    cur += max(1, span // 2)
                    i = j
                else:
                    pos.append([cur, cur, cur])
                    cur += 1
                    i += 1
            pos_arr = mx.array(pos, dtype=mx.int32).T[:, None, :]  # (3, 1, n)
            rd = mx.array([[int(mx.max(pos_arr).item()) + 1 - n]], dtype=mx.int32)
            return SimpleNamespace(
                to_dict=lambda: {
                    "inputs_embeds": emb,
                    "position_ids": pos_arr,
                    "rope_deltas": rd,
                }
            )

    return _OuterModel(), lm_calls, vit_calls


def _img_patches(fill_value: float, h: int = 4, w: int = 4) -> tuple[mx.array, list[int]]:
    # 1 * h * w patches -> (h*w)//4 visual tokens (for 4x4 => 16 patches => 4 tokens).
    return mx.full((h * w, 3), fill_value, dtype=mx.float32), [1, h, w]


@pytest.mark.unit
@pytest.mark.parametrize("with_recurrent", [False, True])
def test_text_prefix_reused_when_webcam_image_arrives(with_recurrent):
    model, lm_calls, vit_calls = _make_qwen_like_vlm(with_recurrent=with_recurrent)
    apc = _make_fake_apc()
    vis_cache = VisionFeatureCache(max_entries=16)

    sys_toks = list(range(10, 26))
    t1_prompt = sys_toks + [30, 31, 32, 33]
    ids1 = mx.array([t1_prompt], dtype=mx.int32)
    chunks1 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids1,
            raw_inputs={"input_ids": ids1},
            sampler=None,
            embed_extras={},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=2,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    assert chunks1[0].cache.outcome == "miss"

    # Turn 2 keeps system + turn1 text and appends a webcam image + new user words.
    lm_calls.clear()
    pv, grid = _img_patches(0.25)
    t2_prompt = t1_prompt + [VISION_START, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, VISION_END, 40, 41]
    ids2 = mx.array([t2_prompt], dtype=mx.int32)
    chunks2 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids2,
            raw_inputs={
                "input_ids": ids2,
                "pixel_values": pv,
                "image_grid_thw": mx.array([grid], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("cam1",)},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=2,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    rep = chunks2[0].cache
    assert rep.outcome == "reused"
    assert rep.cached_tokens == len(t1_prompt)
    assert rep.cause is None
    assert rep.vision_cached_images == 0
    assert rep.vision_total_images == 1
    # Prefill only processed the new image + text suffix, not the cached text prefix.
    prefill_len = sum(c["seq_len"] for c in lm_calls if c["offset_before"] < len(t2_prompt))
    assert prefill_len == len(t2_prompt) - len(t1_prompt)
    assert len(vit_calls) == 1


@pytest.mark.unit
@pytest.mark.parametrize("with_recurrent", [False, True])
def test_pinned_avatar_turn0_reused_across_swapped_webcam_frames_and_skips_vit(with_recurrent):
    """Mirrors talking-head's _attach_image(): Turn 1 has [avatar, cam1];
    Turn 2 strips cam1 and appends cam2; Turn 3 clears VisionFeatureCache
    while keeping KV cache warm and appends cam3."""
    model, lm_calls, vit_calls = _make_qwen_like_vlm(with_recurrent=with_recurrent)
    apc = _make_fake_apc()
    vis_cache = VisionFeatureCache(max_entries=16)

    sys_toks = list(range(10, 22))
    avatar_block = [VISION_START, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, VISION_END]
    ack_toks = [25, 26, 27, 28, 29, 30]
    cam_block = [VISION_START, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, VISION_END]
    prefix_before_cam1 = sys_toks + avatar_block + ack_toks

    pv_avatar, g_avatar = _img_patches(0.11)
    pv_cam1, g_cam1 = _img_patches(0.44)
    pv_cam2, g_cam2 = _img_patches(0.77)
    pv_cam3, g_cam3 = _img_patches(0.99)

    # Turn 1: [sys][avatar][ack][cam1][u1]
    t1_prompt = prefix_before_cam1 + cam_block + [40, 41]
    ids1 = mx.array([t1_prompt], dtype=mx.int32)
    list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids1,
            raw_inputs={
                "input_ids": ids1,
                "pixel_values": mx.concatenate([pv_avatar, pv_cam1], axis=0),
                "image_grid_thw": mx.array([g_avatar, g_cam1], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("avatar", "cam1")},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=2,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    assert sum(len(c) for c in vit_calls) == 2  # both images encoded on cold turn 1 (1 per miss for batch invariance)

    # Turn 2: cam1 stripped, new text + cam2 appended.
    lm_calls.clear()
    vit_calls.clear()
    t2_prompt = prefix_before_cam1 + [40, 41, 42, 43] + cam_block + [50, 51]
    ids2 = mx.array([t2_prompt], dtype=mx.int32)
    chunks2 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids2,
            raw_inputs={
                "input_ids": ids2,
                "pixel_values": mx.concatenate([pv_avatar, pv_cam2], axis=0),
                "image_grid_thw": mx.array([g_avatar, g_cam2], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("avatar", "cam2")},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=2,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    rep2 = chunks2[0].cache
    assert rep2.outcome == "reused"
    # Pre-cam1 checkpoint sat right before <|vision_start|> of cam1, so the entire
    # [sys + avatar + ack] prefix matched without losing a single token!
    assert rep2.cached_tokens == len(prefix_before_cam1)
    assert rep2.vision_cached_images == 1
    assert rep2.vision_total_images == 2
    # Vision tower only encoded cam2 (1 image), NOT the cached avatar!
    assert len(vit_calls) == 1 and len(vit_calls[0]) == 1

    # Turn 3: clear VisionFeatureCache (keeping KV prefix cache warm) and send cam3.
    # Avatar is inside the restored KV prefix, so it STILL skips the vision tower!
    vis_cache.clear()
    vit_calls.clear()
    t3_prompt = prefix_before_cam1 + [40, 41, 42, 43] + [50, 51, 52] + cam_block + [55]
    ids3 = mx.array([t3_prompt], dtype=mx.int32)
    chunks3 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids3,
            raw_inputs={
                "input_ids": ids3,
                "pixel_values": mx.concatenate([pv_avatar, pv_cam3], axis=0),
                "image_grid_thw": mx.array([g_avatar, g_cam3], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("avatar", "cam3")},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=2,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    rep3 = chunks3[0].cache
    assert rep3.outcome == "reused"
    assert rep3.cached_tokens >= len(prefix_before_cam1)
    assert rep3.vision_cached_images == 1
    assert rep3.vision_total_images == 2
    assert len(vit_calls) == 1 and len(vit_calls[0]) == 1


@pytest.mark.unit
@pytest.mark.parametrize("with_recurrent", [False, True])
def test_different_image_same_token_count_never_collides_past_image_start(with_recurrent):
    """Two distinct images with identical placeholder token IDs must share ONLY
    the pre-image prefix, never restoring any state at or past the changed image."""
    model, _, _ = _make_qwen_like_vlm(with_recurrent=with_recurrent)
    apc = _make_fake_apc()
    vis_cache = VisionFeatureCache(max_entries=16)

    sys_toks = list(range(10, 26))
    prompt = sys_toks + [VISION_START, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, VISION_END, 40, 41, 42]
    ids = mx.array([prompt], dtype=mx.int32)

    pv_red, g_red = _img_patches(0.15)
    pv_blue, g_blue = _img_patches(0.85)

    # Cold blue baseline (fresh APC) to prove warm-after-red matches cold blue identically.
    cold_apc = _make_fake_apc()
    cold_blue = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=cold_apc,
            input_ids=ids,
            raw_inputs={
                "input_ids": ids,
                "pixel_values": pv_blue,
                "image_grid_thw": mx.array([g_blue], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": VisionFeatureCache(max_entries=8), "_per_image_keys": ("blue",)},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=3,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )

    # Warm APC with RED image, then run BLUE image with identical token_ids.
    list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids,
            raw_inputs={
                "input_ids": ids,
                "pixel_values": pv_red,
                "image_grid_thw": mx.array([g_red], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("red",)},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=3,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )
    warm_blue = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=ids,
            raw_inputs={
                "input_ids": ids,
                "pixel_values": pv_blue,
                "image_grid_thw": mx.array([g_blue], dtype=mx.int32),
            },
            sampler=None,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ("blue",)},
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=[63],
            max_tokens=3,
            greedy=True,
            shared_prefixes=[sys_toks],
        )
    )

    rep = warm_blue[0].cache
    assert rep.outcome == "reused"
    # Must restore ONLY the pre-image system prefix (never past image start!).
    assert rep.cached_tokens <= len(sys_toks) + 1
    assert [c.token for c in warm_blue] == [c.token for c in cold_blue]


@pytest.mark.unit
def test_rope_deltas_for_prefix_isolates_earlier_checkpoints_from_later_images():
    # Prompt: 4 text (0..3), 4 image_0 (4..7, compressed to coords 4..5), 4 text (8..11 -> coords 6..9),
    # 4 image_1 (12..15, compressed to coords 10..11), 2 text (16..17 -> coords 12..13).
    coords = [
        [0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3],
        [4, 4, 4], [4, 4, 5], [4, 5, 4], [4, 5, 5],
        [6, 6, 6], [7, 7, 7], [8, 8, 8], [9, 9, 9],
        [10, 10, 10], [10, 10, 11], [10, 11, 10], [10, 11, 11],
        [12, 12, 12], [13, 13, 13],
    ]
    pos_ids = mx.array(coords, dtype=mx.int32).T[:, None, :]  # (3, 1, 18)
    full_rd = mx.array([[13 + 1 - 18]], dtype=mx.int32)  # [[-4]]
    kw = {"position_ids": pos_ids, "rope_deltas": full_rd}

    rd_before_img0 = prompt_pass._rope_deltas_for_prefix(SimpleNamespace(), kw, 4, 18)
    rd_after_img0 = prompt_pass._rope_deltas_for_prefix(SimpleNamespace(), kw, 12, 18)
    rd_full = prompt_pass._rope_deltas_for_prefix(SimpleNamespace(), kw, 18, 18)

    assert int(rd_before_img0.item()) == 0
    assert int(rd_after_img0.item()) == -2
    assert int(rd_full.item()) == -4


@pytest.mark.unit
def test_chunk_stops_never_split_media_spans():
    # Image span sits at (6, 14) inside a 24-token prompt; step_size=8 would land on 8 (mid-span!).
    spans = ((6, 14),)
    adjust = lambda m: vlm_engine.adjust_prefix_outside_media_spans(m, spans, max_prefix_tokens=23)
    stops, _ = prompt_pass._plan_chunk_stops(
        cached=0,
        total_len=24,
        step_size=8,
        boundaries=[5],
        adjust_fn=adjust,
        has_recurrent=False,
    )
    assert all(not (6 < s < 14) for s in stops)
    assert 5 in stops


@pytest.mark.unit
def test_gemma4_padding_invariant_hash_per_image_cache_and_offset_bidirectional_overlay():
    # 1. Padding-invariant per-image hashing: image 0 with 4 valid patches must hash
    # identically when alone (1, 4, 3) vs padded alongside a larger image 1 (2, 8, 3).
    pv0 = mx.arange(12, dtype=mx.float32).reshape(1, 4, 3)
    pos0 = mx.array([[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=mx.int32)

    pv0_padded = mx.concatenate([pv0, mx.zeros((1, 4, 3), dtype=mx.float32)], axis=1)
    pos0_padded = mx.concatenate([pos0, mx.full((1, 4, 2), -1, dtype=mx.int32)], axis=1)
    pv1 = mx.full((1, 8, 3), 7.0, dtype=mx.float32)
    pos1 = mx.array([[[r, c] for r in range(2) for c in range(4)]], dtype=mx.int32)

    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=IMG_PAD),
        language_model=SimpleNamespace(config=SimpleNamespace(model_type="gemma4_text")),
    )
    prompt_single = [1, 2, IMG_PAD, IMG_PAD, 3, 4]
    prompt_pair = [1, 2, IMG_PAD, IMG_PAD, 3, 4, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, 5]

    salt_single = vlm_engine.build_prefix_media_salt(
        prompt_single,
        {"pixel_values": pv0, "image_position_ids": pos0},
        model,
        None,
    )
    salt_pair = vlm_engine.build_prefix_media_salt(
        prompt_pair,
        {
            "pixel_values": mx.concatenate([pv0_padded, pv1], axis=0),
            "image_position_ids": mx.concatenate([pos0_padded, pos1], axis=0),
        },
        model,
        None,
    )
    assert salt_single.allows_media_suffix and salt_pair.allows_media_suffix
    assert salt_single.per_image_hashes[0] == salt_pair.per_image_hashes[0]
    assert salt_single.salt_for_len(4) == salt_pair.salt_for_len(4)

    # 2. Per-image Gemma 4 VisionFeatureCache hits image 0 and only encodes image 1.
    encode_calls: list[tuple[int, int]] = []

    class _FakeGemma4:
        _heylook_supports_cached_image_features = True
        config = SimpleNamespace(image_token_id=IMG_PAD, text_config=SimpleNamespace(hidden_size=4))
        language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((16, 4)))))

        def encode_image(self, pv, pos=None):
            encode_calls.append((int(pv.shape[0]), int(pv.shape[1])))
            n_toks = int(pv.shape[1]) // 2
            val = mx.mean(pv).reshape(1, 1, 1)
            return mx.broadcast_to(val, (1, n_toks, 4))

    g4 = _FakeGemma4()
    vcache = VisionFeatureCache(max_entries=8)
    feat_single, hits1, tot1 = prepare_per_image_vision_features(
        g4,
        {"pixel_values": pv0, "image_position_ids": pos0},
        vision_cache=vcache,
        per_image_keys=("img0",),
        image_spans=((2, 4),),
    )
    assert feat_single is not None and feat_single.shape == (1, 2, 4)
    assert (hits1, tot1) == (0, 1)
    assert encode_calls == [(1, 4)]

    encode_calls.clear()
    feat_pair, hits2, tot2 = prepare_per_image_vision_features(
        g4,
        {
            "pixel_values": mx.concatenate([pv0_padded, pv1], axis=0),
            "image_position_ids": mx.concatenate([pos0_padded, pos1], axis=0),
        },
        vision_cache=vcache,
        per_image_keys=("img0", "img1"),
        image_spans=((2, 4), (6, 10)),
    )
    assert feat_pair is not None and feat_pair.shape == (1, 6, 4)
    assert (hits2, tot2) == (1, 2)
    assert encode_calls == [(1, 8)]

    # 3. Offset-aware bidirectional vision mask overlay when cache.offset > 0 (k_len > q_len).
    class _FakeTextModel:
        window_size = 0

        def _block_sequence_ids_for_mask(self, mm_ids):
            # Mark contiguous runs of == 1 with block id 0, text with -1.
            row = mm_ids[0].tolist()
            out = [0 if v == 1 else -1 for v in row]
            return mx.array([out], dtype=mx.int32)

    # Cached prefix of 3 text tokens + current chunk of 4 tokens: [text, img, img, text].
    # Base causal mask shape: (1, 1, q=4, k=7).
    base_rows = [
        [True, True, True, True, False, False, False],   # q=0 (text)
        [True, True, True, True, True, False, False],    # q=1 (img) -> must also see k=5 (q=2)
        [True, True, True, True, True, True, False],     # q=2 (img)
        [True, True, True, True, True, True, True],      # q=3 (text)
    ]
    base_mask = mx.array([[base_rows]], dtype=mx.bool_)
    mm_ids = mx.array([[0, 1, 1, 0]], dtype=mx.int32)
    from heylook_llm.models.gemma4.language import Gemma4TextModel

    overlaid = Gemma4TextModel._apply_bidirectional_vision_overlay(
        _FakeTextModel(), base_mask, mm_ids
    )
    mx.eval(overlaid)
    grid = overlaid[0, 0].tolist()
    # q=1 (first image token) can now attend forward to k=5 (second image token)!
    assert grid[1][5] is True
    # q=0 (text before image) remains strictly causal!
    assert grid[0][4] is False and grid[0][5] is False
    # q=1 cannot attend to q=3 (text after image)!
    assert grid[1][6] is False


@pytest.mark.unit
def test_per_image_content_keys_matches_image_content_key_and_video_fails_closed():
    im1 = Image.new("RGB", (8, 8), "red")
    im2 = Image.new("RGB", (8, 8), "blue")
    keys = per_image_content_keys([im1, im2])
    assert len(keys) == 2
    assert "|".join(keys) == image_content_key([im1, im2])

    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=IMG_PAD),
        language_model=SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe_text")),
    )
    plan = vlm_engine.build_prefix_media_salt(
        [1, 2, IMG_PAD, 3],
        {"pixel_values_videos": mx.zeros((1, 4, 3))},
        model,
        None,
    )
    assert plan.allows_media_suffix is False
    assert plan.fallback_salt is not None


@pytest.mark.unit
def test_prefix_cache_store_lookup_respects_extra_hash_fn_and_ranges():
    from heylook_llm.models._primitives.caches import KVCache

    store = PrefixCacheStore(memory_max_bytes=64 * 1024 * 1024, max_entries=16)
    kv = KVCache()
    k = mx.ones((1, 1, 8, 2), dtype=mx.float32)
    kv.update_and_fetch(k, k)
    mx.eval(kv.keys)

    # Store 8-token entry with salt=100 (representing 0 images).
    assert store.store(list(range(8)), [kv], extra_hash=100)

    salt_plan = vlm_engine.PrefixMediaSalt(
        base_salt=100,
        spans=((8, 12),),
        chain_hashes=(100, 200),
        per_image_hashes=(999,),
    )
    # Prompt extends tokens 0..7 with image span at 8..12 + trailing text 12..14.
    prompt = list(range(8)) + [IMG_PAD] * 4 + [50, 51]
    res = store.lookup_full(
        prompt,
        extra_hash=salt_plan.full_salt,
        extra_hash_fn=salt_plan,
        boundary_is_valid=salt_plan.is_valid_boundary,
    )
    assert res.matched_tokens == 8
    assert res.layers is not None


@pytest.mark.unit
def test_short_recurrent_suffix_skips_periodic_checkpoint_but_keeps_explicit_boundaries():
    # Turn 4 cues_only crossing 1280 with rem_len=35 <= 64 skips periodic snap at 1280.
    stops, snaps = prompt_pass._plan_chunk_stops(
        cached=1255,
        total_len=1290,
        step_size=1024,
        boundaries=(19, 165, 883, 991, 1217),
        adjust_fn=None,
        has_recurrent=True,
    )
    assert stops == []
    assert snaps == set()

    # An explicit boundary strictly inside (cached, total_len - 1) is still preserved.
    stops_b, snaps_b = prompt_pass._plan_chunk_stops(
        cached=1255,
        total_len=1290,
        step_size=1024,
        boundaries=(1217, 1270),
        adjust_fn=None,
        has_recurrent=True,
    )
    assert stops_b == [1270]
    assert snaps_b == {1270}

    # Longer suffixes (> interval=64) still take periodic checkpoints as before.
    stops_long, snaps_long = prompt_pass._plan_chunk_stops(
        cached=0,
        total_len=85,
        step_size=1024,
        boundaries=(),
        adjust_fn=None,
        has_recurrent=True,
    )
    assert stops_long == [64]
    assert snaps_long == {64}


@pytest.mark.unit
def test_qwen4_media_prefix_pure_text_suffix_skips_get_input_embeddings():
    """Restoring past all prefix media spans on Qwen4/Qwen3.5 uses suffix-only
    embed_tokens + restored rope_deltas and still reports v-hit X/X."""
    from heylook_llm.models._primitives.caches import KVCache

    get_emb_calls: list[int] = []
    lm_calls: list[tuple[int, Optional[int]]] = []

    class _Embed:
        weight = mx.zeros((64, 4), dtype=mx.float32)

        def __call__(self, ids):
            return mx.ones((ids.shape[0], ids.shape[1], 4), dtype=mx.float32) * 0.5

    class _FakeQwen4LM:
        _heylook_qwen4_suffix_embed = True

        def __init__(self):
            self.model = SimpleNamespace(embed_tokens=_Embed())
            self._rope_deltas = None
            self.config = SimpleNamespace(model_type="qwen4_moe_text")

        def make_cache(self):
            return [KVCache()]

        def get_rope_index(self, *args, **kwargs):
            raise AssertionError("get_rope_index should not be called on suffix fast path")

        def __call__(self, ids, cache=None, inputs_embeds=None, logits_to_keep=None, **kwargs):
            rd = kwargs.get("rope_deltas")
            lm_calls.append((int(ids.shape[1]), int(rd.item()) if rd is not None else None))
            seq = int(ids.shape[1])
            k = mx.ones((1, 1, seq, 4), dtype=mx.float32)
            cache[0].update_and_fetch(k, k)
            logits = mx.zeros((1, 1, 64), dtype=mx.float32)
            logits = logits.at[:, :, 5].add(10.0)
            return SimpleNamespace(logits=logits)

    class _FakeQwen4VLM:
        _heylook_supports_cached_image_features = True

        def __init__(self):
            self.language_model = _FakeQwen4LM()
            self.config = SimpleNamespace(
                image_token_index=IMG_PAD,
                video_token_index=61,
                vision_config=SimpleNamespace(spatial_merge_size=2, out_hidden_size=4),
            )

        def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
            get_emb_calls.append(int(input_ids.shape[1]))
            n = int(input_ids.shape[1])
            rd = mx.array([[-2]], dtype=mx.int32)
            return SimpleNamespace(
                to_dict=lambda: {
                    "inputs_embeds": mx.ones((1, n, 4), dtype=mx.float32) * 0.5,
                    "rope_deltas": rd,
                }
            )

    model = _FakeQwen4VLM()
    apc = _make_fake_apc()
    vis_cache = VisionFeatureCache(max_entries=8)

    # Turn 1 (cold): system image at [2..6] + text [6..10] -> calls get_input_embeddings once.
    t1_ids = mx.array([[1, 2, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, 10, 11, 12, 13]], dtype=mx.int32)
    pv = mx.ones((16, 3), dtype=mx.float32)
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    raw1 = {
        "input_ids": t1_ids,
        "pixel_values": pv,
        "image_grid_thw": grid,
        "mm_token_type_ids": mx.zeros_like(t1_ids),
    }
    chunks1 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=t1_ids,
            raw_inputs=raw1,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ["avatar_key"]},
            sampler=None,
            processors=[],
            stop_tokens=[99],
            max_tokens=1,
            greedy=True,
            detokenizer=_DummyDetok(),
        )
    )
    assert len(get_emb_calls) == 1
    assert chunks1[0].cache.outcome == "miss"

    # Turn 2 (warm): exact same prefix + 4 new pure-text tokens -> skips get_input_embeddings!
    t2_ids = mx.array(
        [[1, 2, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, 10, 11, 12, 13, 20, 21, 22, 23]],
        dtype=mx.int32,
    )
    raw2 = {
        "input_ids": t2_ids,
        "pixel_values": pv,
        "image_grid_thw": grid,
        "mm_token_type_ids": mx.zeros_like(t2_ids),
    }
    lm_calls.clear()
    chunks2 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=t2_ids,
            raw_inputs=raw2,
            embed_extras={"vision_cache": vis_cache, "_per_image_keys": ["avatar_key"]},
            sampler=None,
            processors=[],
            stop_tokens=[99],
            max_tokens=1,
            greedy=True,
            detokenizer=_DummyDetok(),
        )
    )
    assert len(get_emb_calls) == 1, "pure-text suffix past media must bypass get_input_embeddings"
    assert lm_calls == [(4, -2)]
    assert chunks2[0].cache.cached_tokens == 10
    assert chunks2[0].cache.vision_cached_images == 1
    assert chunks2[0].cache.vision_total_images == 1


@pytest.mark.unit
def test_media_salt_distinguishes_aspect_swapped_grids_and_trims_4d_padding():
    # Qwen Layout 1: identical flat patch tensor with swapped (H, W) grids must differ.
    pv_flat = mx.full((8, 3), 0.5, dtype=mx.float32)
    h_q_a = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_flat, "image_grid_thw": mx.array([[1, 2, 4]], dtype=mx.int32)},
        [(0, 4)],
    )
    h_q_b = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_flat, "image_grid_thw": mx.array([[1, 4, 2]], dtype=mx.int32)},
        [(0, 4)],
    )
    assert h_q_a != h_q_b

    # Gemma 4 Layout 3: identical flat patches with transposed position_ids must differ.
    pos_a = mx.array([[[0, 0], [1, 0], [2, 0], [3, 0]]], dtype=mx.int32)
    pos_b = mx.array([[[0, 0], [0, 1], [0, 2], [0, 3]]], dtype=mx.int32)
    pv_g = mx.full((1, 4, 3), 0.5, dtype=mx.float32)
    h_g_a = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_g, "image_position_ids": pos_a}, [(0, 4)]
    )
    h_g_b = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_g, "image_position_ids": pos_b}, [(0, 4)]
    )
    assert h_g_a != h_g_b

    # Mistral 5 Layout 3 (4D pixel_values + image_sizes): aspect-swapped solid-color
    # tensors must differ, and single-image vs padded multi-image image-0 must match!
    pv_4d_a = mx.full((1, 3, 2, 4), 0.5, dtype=mx.float32)
    pv_4d_b = mx.full((1, 3, 4, 2), 0.5, dtype=mx.float32)
    h_m_a = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_4d_a, "image_sizes": mx.array([[2, 4]], dtype=mx.int32)},
        [(0, 4)],
    )
    h_m_b = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_4d_b, "image_sizes": mx.array([[4, 2]], dtype=mx.int32)},
        [(0, 4)],
    )
    assert h_m_a != h_m_b

    pv_single = mx.full((1, 3, 2, 4), 0.25, dtype=mx.float32)
    pv_batched = mx.zeros((2, 3, 4, 4), dtype=mx.float32)
    pv_batched[0, :, :2, :4] = 0.25
    pv_batched[1] = 0.75
    h_single = vlm_engine._extract_per_image_hashes(
        {"pixel_values": pv_single, "image_sizes": mx.array([[2, 4]], dtype=mx.int32)},
        [(0, 4)],
    )
    h_batched = vlm_engine._extract_per_image_hashes(
        {
            "pixel_values": pv_batched,
            "image_sizes": mx.array([[2, 4], [4, 4]], dtype=mx.int32),
        },
        [(0, 4), (6, 10)],
    )
    assert h_single is not None and h_batched is not None
    assert h_single[0] == h_batched[0]



@pytest.mark.unit
@pytest.mark.parametrize("with_recurrent", [False, True])
def test_a_fork_leaves_what_chat_would_leave(with_recurrent):
    """Chat and forks share one prompt path, so swapping the picture reuses the
    same tokens whichever ran first, and a stopped prefill is kept by both."""
    from heylook_llm.providers.abort import AbortEvent
    from heylook_llm.providers.common.branch_runner import BranchArmConfig, generate_branches

    head = list(range(10, 58))
    cam = [VISION_START, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, VISION_END]

    def run(kind, model, apc, fill, key, *, abort=None, step=None):
        pv, grid = _img_patches(fill)
        ids = mx.array([head + cam + [40, 41, 42]], dtype=mx.int32)
        common = dict(
            model=model, processor=None, apc_manager=apc, input_ids=ids,
            raw_inputs={"input_ids": ids, "pixel_values": pv,
                        "image_grid_thw": mx.array([grid], dtype=mx.int32)},
            embed_extras={"_per_image_keys": (key,)}, stop_tokens=[63],
            abort_event=abort, prefill_step_size=step,
        )
        if kind == "fork":
            arms = [BranchArmConfig(branch_index=i, max_tokens=1, temperature=0.0) for i in range(2)]
            return list(generate_branches(arms=arms, detokenizer_factory=_DummyDetok, **common))
        return list(b1_runner.generate_b1(
            sampler=None, detokenizer=_DummyDetok(), processors=[], max_tokens=1, greedy=True, **common))

    class StopAfterOneChunk(AbortEvent):
        def set_prefill_progress(self, processed, total):
            assert 0 < processed < total
            self.set()

    reused = {}
    for kind in ("chat", "fork"):
        model, _, _ = _make_qwen_like_vlm(with_recurrent=with_recurrent)
        apc = _make_fake_apc()
        run(kind, model, apc, 0.2, "a")
        reused[kind] = run("chat", model, apc, 0.8, "b")[0].cache.cached_tokens
    assert reused["fork"] == reused["chat"] == len(head)

    kept = {}
    for kind in ("chat", "fork"):
        model, _, _ = _make_qwen_like_vlm(with_recurrent=with_recurrent)
        apc, stop = _make_fake_apc(), StopAfterOneChunk()
        assert run(kind, model, apc, 0.2, "a", abort=stop, step=16) == []
        assert stop.is_set()
        kept[kind] = run("chat", model, apc, 0.2, "a")[0].cache.cached_tokens
    assert kept["fork"] == kept["chat"] > 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "params,stop_at,force_at",
    [
        ({"temperature": 0.0}, None, None),
        ({"temperature": 9.0, "seed": 3}, None, None),
        ({"temperature": 9.0, "seed": 3, "repetition_penalty": 1.3, "presence_penalty": 0.8}, None, None),
        ({"temperature": 9.0, "seed": 3}, 5, None),
        ({"temperature": 9.0, "seed": 3}, None, 4),
    ],
    ids=["greedy", "seeded", "penalties", "stop token", "forced token"],
)
def test_look_ahead_decodes_the_same_tokens(params, stop_at, force_at, monkeypatch):
    """Launching a step before the last token is read changes no token, and the
    reply it stores is still reusable, stop token included."""
    from heylook_llm.providers.common.samplers import build as build_sampler

    prompt = list(range(10, 34))

    class ForceOnce:
        """Budget criteria that put one token in the reply's way."""

        def __init__(self):
            self.seen, self.forced = 0, None

        def __call__(self, _tok):
            self.seen += 1
            self.forced = 9 if self.seen == force_at else None

        def pop_forced_token_id(self):
            return self.forced

    def run(model, apc, ids, stops=(), max_tokens=12):
        sampler, processors = build_sampler(params)
        arr = mx.array([ids], dtype=mx.int32)
        chunks = list(b1_runner.generate_b1(
            model=model, processor=None, apc_manager=apc, input_ids=arr,
            raw_inputs={"input_ids": arr}, sampler=sampler, detokenizer=_DummyDetok(),
            processors=processors, stop_tokens=stops, max_tokens=max_tokens,
            greedy=params["temperature"] == 0.0,
            thinking_budget=ForceOnce() if force_at else None,
        ))
        return [c.token for c in chunks if c.token is not None], chunks[-1].finish_reason

    stops = ()
    if stop_at:
        monkeypatch.setenv("HEYLOOK_LOOKAHEAD", "0")
        free, _ = run(_make_qwen_like_vlm(with_recurrent=False)[0], _make_fake_apc(), prompt)
        stops = (free[stop_at],)
    results, launches = {}, {}
    for on in ("0", "1"):
        monkeypatch.setenv("HEYLOOK_LOOKAHEAD", on)
        model, calls, _ = _make_qwen_like_vlm(with_recurrent=False)
        apc = _make_fake_apc()
        results[on] = run(model, apc, prompt, stops)
        launches[on] = len(calls)
        if stop_at:
            assert results[on][1] == "stop"
            turn2 = prompt + results[on][0] + [stops[0], 40, 41]
            arr = mx.array([turn2], dtype=mx.int32)
            first = next(b1_runner.generate_b1(
                model=model, processor=None, apc_manager=apc, input_ids=arr,
                raw_inputs={"input_ids": arr}, sampler=None, detokenizer=_DummyDetok(),
                processors=[], stop_tokens=(), max_tokens=1, greedy=True,
            ))
            assert first.cache.cached_tokens == len(prompt) + len(results[on][0]) + int(on)
    assert results["1"] == results["0"]
    # A stop token is the only step look-ahead runs that the plain loop would not.
    assert launches["1"] - launches["0"] == (1 if stop_at else 0)
    if force_at:
        assert results["1"][0][force_at] == 9
    if params["temperature"]:
        assert len(set(results["1"][0])) > 3
