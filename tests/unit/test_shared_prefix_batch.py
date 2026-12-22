"""Unit tests for ``fork_cache`` and shared-prefix ``B > 1`` lockstep decode parity."""

from __future__ import annotations

import pytest

from helpers.metal import require_metal


@pytest.mark.unit
def test_fork_cache_all_native_cache_types_and_guards():
    mx = require_metal("Metal required")
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        BufferedRotatingKVCache,
        CacheList,
        KVCache,
        QSAKVCache,
        QuantizedKVCache,
        RotatingKVCache,
        fork_cache,
    )

    kv = KVCache()
    kv.update_and_fetch(
        mx.arange(12, dtype=mx.float32).reshape(1, 2, 3, 2),
        mx.arange(12, 24, dtype=mx.float32).reshape(1, 2, 3, 2),
    )

    rot = RotatingKVCache(max_size=8, keep=1)
    rot.update_and_fetch(
        mx.ones((1, 2, 4, 2), dtype=mx.float32),
        mx.full((1, 2, 4, 2), 2.0, dtype=mx.float32),
    )

    brot = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=4)
    brot.update_and_fetch(
        mx.full((1, 2, 3, 2), 3.0, dtype=mx.float32),
        mx.full((1, 2, 3, 2), 4.0, dtype=mx.float32),
    )

    qkv = QuantizedKVCache(group_size=32, bits=8)
    qkv.update_and_fetch(
        mx.random.normal((1, 1, 2, 32), dtype=mx.float32),
        mx.random.normal((1, 1, 2, 32), dtype=mx.float32),
    )

    qsa_3d = QSAKVCache()
    qsa_3d.update_and_fetch(
        mx.ones((1, 1, 3, 4), dtype=mx.float32),
        mx.full((1, 1, 3, 4), 2.0, dtype=mx.float32),
    )
    pos_3d = mx.broadcast_to(mx.arange(3, dtype=mx.int32).reshape(1, 1, 3), (3, 1, 3))
    qsa_3d.update_indexer(mx.ones((1, 3, 4), dtype=mx.float32), pos_3d)
    qsa_3d.index_block_keys = mx.full((1, 1, 4), 5.0, dtype=mx.float32)
    qsa_3d.index_block_ratio = 2

    qsa_2d = QSAKVCache()
    qsa_2d.update_indexer(
        mx.ones((1, 2, 4), dtype=mx.float32),
        mx.arange(2, dtype=mx.int32).reshape(1, 2),
    )

    arr = ArraysCache(2, left_padding=[1])
    arr[0] = mx.full((1, 2, 4), 7.0, dtype=mx.float32)
    arr[1] = mx.full((1, 3, 4), 9.0, dtype=mx.float32)

    clist = CacheList(KVCache(), ArraysCache(1))
    clist[0].update_and_fetch(
        mx.ones((1, 1, 2, 2), dtype=mx.float32),
        mx.ones((1, 1, 2, 2), dtype=mx.float32),
    )
    clist[1][0] = mx.ones((1, 2, 2), dtype=mx.float32)

    donor = [None, kv, rot, brot, qkv, qsa_3d, qsa_2d, arr, clist]
    forked = fork_cache(donor, 4, consume_donor=True)

    # Donor entries dropped immediately after per-layer materialization.
    assert all(entry is None for entry in donor)
    assert forked[0] is None
    assert tuple(forked[1].keys.shape[:1]) == (4,)
    assert tuple(forked[2].keys.shape[:1]) == (4,)
    assert tuple(forked[3].keys.shape[:1]) == (4,)
    assert tuple(forked[4].keys[0].shape[:1]) == (4,)
    # QSAKVCache keeps its step=256 allocation; state slices to offset=3.
    # 3D index_position_ids tiles on axis 1: (3, 1, 3) -> (3, 4, 3).
    assert forked[5].offset == 3
    assert tuple(forked[5].keys.shape[:2]) == (4, 1)
    assert tuple(forked[5].state[0].shape) == (4, 1, 3, 4)
    assert tuple(forked[5].index_keys.shape) == (4, 3, 4)
    assert tuple(forked[5].index_position_ids.shape) == (3, 4, 3)
    assert tuple(forked[5].index_block_keys.shape) == (4, 1, 4)
    assert forked[5].index_block_ratio == 2
    # QSAKVCache 2D index_position_ids tiles on axis 0: (1, 2) -> (4, 2).
    assert tuple(forked[6].index_position_ids.shape) == (4, 2)
    # ArraysCache state + left_padding tiled cleanly.
    assert tuple(forked[7][0].shape) == (4, 2, 4)
    assert tuple(forked[7].left_padding.shape) == (4,)
    # CacheList forked recursively.
    assert tuple(forked[8][0].keys.shape[:1]) == (4,)
    assert tuple(forked[8][1][0].shape) == (4, 2, 2)

    # Forked rows are independent contiguous copies.
    forked[1].keys[0, 0, 0, 0] = -99.0
    mx.eval(forked[1].keys)
    assert float(forked[1].keys[1, 0, 0, 0].item()) == 0.0

    # Fail-closed guards.
    with pytest.raises(ValueError, match="batch_size"):
        fork_cache([], 0)

    class _UnknownCache:
        pass

    with pytest.raises(TypeError, match="_UnknownCache"):
        fork_cache([_UnknownCache()], 2)

    spec_arr = ArraysCache(1)
    spec_arr.start_speculation(2)
    with pytest.raises(ValueError, match="speculative transaction"):
        fork_cache([spec_arr], 2)


def _assert_shared_prefix_parity(
    model,
    prefix,
    branch_steps,
    *,
    atol: float,
    make_cache_fn=None,
) -> None:
    import mlx.core as mx
    from heylook_llm.models._primitives.caches import fork_cache

    b = int(branch_steps.shape[0])
    n_steps = int(branch_steps.shape[1])

    def _new_cache():
        return make_cache_fn() if make_cache_fn is not None else model.make_cache()

    # Batched: prefill once at B=1, fork to B=4, decode N lockstep (B, 1) steps.
    c_prefill = _new_cache()
    _ = model(prefix, cache=c_prefill)
    c_batch = fork_cache(c_prefill, b, consume_donor=True)
    batch_logits = []
    for s in range(n_steps):
        out = model(branch_steps[:, s : s + 1], cache=c_batch)
        batch_logits.append(out.logits)
    mx.eval(*batch_logits)

    # Reference: 4 independent B=1 runs.
    for row in range(b):
        c_ref = _new_cache()
        _ = model(prefix, cache=c_ref)
        for s in range(n_steps):
            out_ref = model(branch_steps[row : row + 1, s : s + 1], cache=c_ref)
            got = batch_logits[s][row : row + 1]
            ref = out_ref.logits
            mx.eval(got, ref)
            diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert diff <= atol, f"row={row} step={s} max_abs={diff} > {atol}"
            assert mx.array_equal(
                mx.argmax(got, axis=-1), mx.argmax(ref, axis=-1)
            ).item(), f"row={row} step={s} greedy token mismatch"


@pytest.mark.unit
@pytest.mark.parametrize("family", ["gemma4", "qwen3_5", "qwen4", "mistral5", "muse_glimmer"])
def test_shared_prefix_b4_matches_b1_all_five_families(family: str):
    mx = require_metal("Metal required")
    mx.random.seed(123)
    prefix = mx.array([[1, 5, 9, 13, 17, 21]], dtype=mx.int32)
    branch_steps = mx.array(
        [
            [2, 6],
            [3, 7],
            [4, 8],
            [10, 14],
        ],
        dtype=mx.int32,
    )

    if family == "gemma4":
        from heylook_llm.models.gemma4 import Gemma4LanguageModel, Gemma4TextConfig

        cfg = Gemma4TextConfig.from_dict(
            {
                "model_type": "gemma4_text",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 32,
                "global_head_dim": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "vocab_size_per_layer_input": 0,
                "sliding_window": 16,
                "layer_types": ["sliding_attention", "full_attention"],
                "attention_k_eq_v": True,
                "tie_word_embeddings": True,
                "rms_norm_eps": 1e-6,
            }
        )
        model = Gemma4LanguageModel(cfg)
        atol = 1e-3
    elif family == "qwen3_5":
        from heylook_llm.models.qwen3_5 import Qwen3_5LanguageModel, Qwen3_5TextConfig

        cfg = Qwen3_5TextConfig.from_dict(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 2,
                "vocab_size": 128,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
                "rope_parameters": {
                    "type": "default",
                    "mrope_section": [2, 1, 1],
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                },
            }
        )
        model = Qwen3_5LanguageModel(cfg)
        atol = 1e-3
    elif family == "qwen4":
        from heylook_llm.models.qwen4 import Qwen4TextConfig, Qwen4TextLanguageModel

        cfg = Qwen4TextConfig.from_dict(
            {
                "model_type": "qwen4_moe_text",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": 128,
                "max_position_embeddings": 256,
                "hc_count": 4,
                "hc_lowrank": 32,
                "full_attention_interval": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 32,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "output_gate_type": "silu",
                "hidden_act": "silu",
                "eos_token_id": 0,
                "tie_word_embeddings": False,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "norm_topk_prob": True,
                "rope_parameters": {
                    "type": "default",
                    "mrope_section": [3, 3, 2],
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            }
        )
        model = Qwen4TextLanguageModel(cfg, cfg)
        atol = 2e-3
    elif family == "mistral5":
        from heylook_llm.models.mistral5 import Mistral5LanguageModel, Mistral5TextConfig

        cfg = Mistral5TextConfig.from_dict(
            {
                "dim": 128,
                "hidden_dim": 128,
                "n_layers": 6,
                "n_heads": 4,
                "n_kv_heads": 1,
                "head_dim": 32,
                "vocab_size": 128,
                "norm_eps": 1e-5,
                "max_position_embeddings": 1024,
                "squared_relu_tanh_clamp_scale": 16.0,
                "hybrid_layer_pattern": "M-ME*E",
                "gdp": {
                    "n_qk_heads": 2,
                    "n_v_heads": 2,
                    "qk_head_dim": 32,
                    "v_head_dim": 32,
                    "num_householder": 3,
                    "conv_kernel_size": 4,
                    "decay": {"lower_bound": -10.0},
                },
                "dsa": {
                    "topk": 6,
                    "n_heads": 2,
                    "head_dim": 32,
                    "norm_eps": 1e-6,
                    "fp8_indexer": False,
                    "fp8_kv_cache": False,
                },
                "moe": {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "expert_latent_dim": 64,
                    "expert_hidden_dim": 64,
                    "routed_scale": 1.0,
                    "router_bias_space": "score",
                },
                "residual": {
                    "wide_residual": {
                        "num_residuals": 3,
                        "retention": {"max_forget": 0.1},
                    }
                },
            }
        )
        model = Mistral5LanguageModel(cfg)
        atol = 2e-3
    else:
        from heylook_llm.models.muse_glimmer import (
            MuseGlimmerLanguageModel,
            MuseGlimmerTextConfig,
        )

        cfg = MuseGlimmerTextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=256,
            sliding_window=8,
            rms_norm_eps=1e-5,
            post_norm_eps=1e-8,
            qk_scale_factor=3.87,
            output_multiplier=0.2,
            final_logit_softcapping=20.0,
            tie_word_embeddings=False,
        )
        model = MuseGlimmerLanguageModel(cfg)
        atol = 1e-3

    mx.eval(model.parameters())
    model.eval()
    _assert_shared_prefix_parity(model, prefix, branch_steps, atol=atol)

    # Chunked prefill must place later chunks after the cache, whatever an earlier
    # request left on the model. Runners clear only ``_rope_deltas`` between them.
    long = mx.concatenate([prefix, branch_steps[:, 0][None]], axis=1)
    split = prefix.shape[1]
    tails = []
    for _ in range(3):
        if hasattr(model, "_rope_deltas"):
            model._rope_deltas = None
        cache = model.make_cache()
        model(long[:, :split], cache=cache)
        tails.append(model(long[:, split:], cache=cache).logits)
        mx.eval(tails)
    whole = model(long, cache=model.make_cache()).logits[:, split:]
    for tail in tails:
        assert mx.max(mx.abs(tail - whole)).item() <= atol


@pytest.mark.unit
def test_select_cache_rows_compacts_all_native_cache_types():
    mx = require_metal("Metal required")
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        BufferedRotatingKVCache,
        CacheList,
        KVCache,
        QSAKVCache,
        QuantizedKVCache,
        RotatingKVCache,
        fork_cache,
        select_cache_rows,
    )

    kv = KVCache()
    kv.update_and_fetch(
        mx.arange(16, dtype=mx.float32).reshape(1, 2, 4, 2),
        mx.arange(16, 32, dtype=mx.float32).reshape(1, 2, 4, 2),
    )
    rot = RotatingKVCache(max_size=8, keep=1)
    rot.update_and_fetch(mx.ones((1, 2, 4, 2)), mx.ones((1, 2, 4, 2)))
    brot = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=4)
    brot.update_and_fetch(mx.ones((1, 2, 3, 2)), mx.ones((1, 2, 3, 2)))
    qkv = QuantizedKVCache(group_size=32, bits=8)
    qkv.update_and_fetch(mx.random.normal((1, 1, 2, 32)), mx.random.normal((1, 1, 2, 32)))
    qsa = QSAKVCache()
    qsa.update_and_fetch(mx.ones((1, 1, 3, 4)), mx.ones((1, 1, 3, 4)))
    qsa.update_indexer(
        mx.ones((1, 3, 4)),
        mx.broadcast_to(mx.arange(3, dtype=mx.int32).reshape(1, 1, 3), (3, 1, 3)),
    )
    qsa.index_block_keys = mx.ones((1, 1, 4))
    arr = ArraysCache(1, left_padding=[0])
    arr.lengths = [3]
    arr[0] = mx.ones((1, 2, 4))
    clist = CacheList(KVCache(), ArraysCache(1))
    clist[0].update_and_fetch(mx.ones((1, 1, 2, 2)), mx.ones((1, 1, 2, 2)))
    clist[1][0] = mx.ones((1, 2, 2))

    forked = fork_cache([None, kv, rot, brot, qkv, qsa, arr, clist], 4)
    # Mutate row 2 so we verify exact row identity survives compaction.
    forked[1].keys[2, 0, 0, 0] = 777.0
    forked[6][0][2, 0, 0] = 555.0
    mx.eval(forked[1].keys, forked[6][0])

    compacted = select_cache_rows(forked, [0, 2])
    assert compacted[0] is None
    assert tuple(compacted[1].keys.shape[:1]) == (2,)
    assert float(compacted[1].keys[1, 0, 0, 0].item()) == 777.0
    assert tuple(compacted[2].keys.shape[:1]) == (2,)
    assert tuple(compacted[3].keys.shape[:1]) == (2,)
    assert tuple(compacted[4].keys[0].shape[:1]) == (2,)
    assert tuple(compacted[5].keys.shape[:1]) == (2,)
    assert tuple(compacted[5].index_position_ids.shape) == (3, 2, 3)
    assert tuple(compacted[5].index_block_keys.shape) == (2, 1, 4)
    assert tuple(compacted[6][0].shape[:1]) == (2,)
    assert float(compacted[6][0][1, 0, 0].item()) == 555.0
    assert len(compacted[6].left_padding) == 2
    assert len(compacted[6].lengths) == 2
    assert tuple(compacted[7][0].keys.shape[:1]) == (2,)
    assert tuple(compacted[7][1][0].shape[:1]) == (2,)

    with pytest.raises(ValueError, match="non-empty"):
        select_cache_rows(compacted, [])


@pytest.mark.unit
def test_branch_runner_seeded_parity_early_eos_compaction_and_warm_cache():
    mx = require_metal("Metal required")
    from types import SimpleNamespace
    from heylook_llm.models._primitives.caches import KVCache
    from heylook_llm.models._primitives.detokenizer import StreamingDetokenizer
    from heylook_llm.providers.common import branch_runner
    from heylook_llm.providers.common.branch_runner import BranchArmConfig, generate_branches
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    # The real base class: reading its ``last_segment`` consumes the text.
    class _TagDetok(StreamingDetokenizer):
        def __init__(self):
            self.reset()

        def reset(self):
            self.offset, self.text, self.tokens = 0, "", []

        def add_token(self, token):
            self.tokens.append(int(token))
            self.text += f"<{int(token)}>"

        def finalize(self):
            pass

    class _ToyLM:
        def __init__(self, vocab: int = 32):
            self.config = SimpleNamespace(vocab_size=vocab, eos_token_id=31)
            self.vocab = vocab
            self.seen_batches: list[int] = []

        def make_cache(self):
            return [KVCache()]

        def __call__(self, input_ids, cache=None, logits_to_keep=1, **kwargs):
            b, t = int(input_ids.shape[0]), int(input_ids.shape[1])
            if t == 1:
                self.seen_batches.append(b)
            # Update dummy cache so offset advances and select_cache_rows runs cleanly.
            if cache:
                c = cache[0]
                k = mx.zeros((b, 1, t, 4), dtype=mx.float32)
                c.update_and_fetch(k, k)
            # Deterministic logits biased by last token id so arms diverge naturally.
            base = mx.arange(self.vocab, dtype=mx.float32).reshape(1, 1, self.vocab)
            bias = (input_ids[:, -1:].astype(mx.float32) * 0.25).reshape(b, 1, 1)
            logits = mx.sin(base + bias) * 3.0
            return SimpleNamespace(logits=logits)

    model = SimpleNamespace(
        language_model=_ToyLM(32),
        config=SimpleNamespace(vocab_size=32, eos_token_id=31),
        get_input_embeddings=lambda ids, *_a, **_k: SimpleNamespace(
            to_dict=lambda: {"inputs_embeds": mx.zeros((*ids.shape, 4))}
        ),
    )
    processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=31))
    apc = PrefixCacheStore(memory_max_bytes=1 << 24, max_entries=8)
    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

    arms = [
        BranchArmConfig(branch_index=0, max_tokens=2, temperature=0.8, seed=11, top_p=1.0, top_k=0),
        BranchArmConfig(branch_index=1, max_tokens=5, temperature=1.1, seed=22, top_p=1.0, top_k=0, xtc_probability=0.5, xtc_threshold=0.1, top_n_sigma=2.0),
        BranchArmConfig(branch_index=2, max_tokens=4, temperature=0.0, presence_penalty=0.3),
    ]
    out1 = list(
        generate_branches(
            model=model,
            processor=processor,
            apc_manager=apc,
            input_ids=prompt,
            raw_inputs={"input_ids": prompt},
            arms=arms,
            detokenizer_factory=_TagDetok,
            stop_tokens=(31,),
        )
    )
    toks1 = {i: [] for i in range(3)}
    fins1 = {}
    for ch in out1:
        if ch.token is not None and ch.finish_reason != "stop":
            toks1[ch.branch_index].append(ch.token)
        if ch.finish_reason is not None:
            fins1[ch.branch_index] = ch.finish_reason
    # Arm 0 finishes at 2 -> batch shrinks from 3 to 2, arm 2 finishes at 4 -> shrinks to 1.
    assert 3 in model.language_model.seen_batches
    assert 2 in model.language_model.seen_batches
    assert 1 in model.language_model.seen_batches
    assert len(toks1[0]) == 2
    assert len(toks1[1]) == 5
    assert len(toks1[2]) == 4
    assert fins1 == {0: "length", 1: "length", 2: "length"}
    for i, toks in toks1.items():
        text = "".join(ch.text for ch in out1 if ch.branch_index == i)
        assert text == "".join(f"<{t}>" for t in toks)

    # Second run hits PrefixCacheStore AND reproduces exact seeded sequences.
    out2 = list(
        generate_branches(
            model=model,
            processor=processor,
            apc_manager=apc,
            input_ids=prompt,
            raw_inputs={"input_ids": prompt},
            arms=arms,
            detokenizer_factory=_TagDetok,
            stop_tokens=(31,),
        )
    )
    toks2 = {i: [] for i in range(3)}
    for ch in out2:
        if ch.token is not None and ch.finish_reason != "stop":
            toks2[ch.branch_index].append(ch.token)
    assert toks1 == toks2
    assert out2[0].cache is not None
    assert out2[0].cache.cached_tokens > 0

    with pytest.raises(Exception):
        list(
            generate_branches(
                model=model,
                processor=processor,
                apc_manager=None,
                input_ids=prompt,
                raw_inputs={"input_ids": prompt},
                arms=[BranchArmConfig(branch_index=0)],
                detokenizer_factory=_TagDetok,
            )
        )
    assert branch_runner.MAX_BRANCH_BATCH == 8


def _dense_ref_attention(q, k_pre, v_pre, k_suf, v_suf, scale, sinks=None):
    import mlx.core as mx

    b, hq, q_len, d = (int(x) for x in q.shape)
    hkv = int(k_pre.shape[1])
    gqa = hq // hkv
    k_all = mx.broadcast_to(k_pre, (b, hkv, int(k_pre.shape[2]), d))
    v_all = mx.broadcast_to(v_pre, (b, hkv, int(v_pre.shape[2]), d))
    if k_suf is not None and int(k_suf.shape[2]) > 0:
        k_all = mx.concatenate([k_all, k_suf], axis=2)
        v_all = mx.concatenate([v_all, v_suf], axis=2)
    q_f = q.astype(mx.float32).reshape(b, hkv, gqa, q_len, d) * float(scale)
    k_f = k_all.astype(mx.float32).reshape(b, hkv, 1, int(k_all.shape[2]), d)
    v_f = v_all.astype(mx.float32).reshape(b, hkv, 1, int(v_all.shape[2]), d)
    scores = mx.matmul(q_f, mx.swapaxes(k_f, -1, -2)).reshape(b, hq, q_len, int(k_all.shape[2]))
    if sinks is not None:
        s_col = mx.broadcast_to(sinks.astype(mx.float32)[None, :, None, None], (b, hq, q_len, 1))
        scores_ext = mx.concatenate([scores, s_col], axis=-1)
        lse = mx.logsumexp(scores_ext, axis=-1, keepdims=True)
    else:
        lse = mx.logsumexp(scores, axis=-1, keepdims=True)
    w = mx.exp(scores - lse).reshape(b, hkv, gqa, q_len, int(k_all.shape[2]))
    return mx.matmul(w, v_f).reshape(b, hq, q_len, d)


@pytest.mark.unit
@pytest.mark.parametrize(
    "d,b,hkv,gqa,l_pre,l_suf,use_sinks",
    [
        (64, 2, 2, 4, 97, 0, False),
        (128, 4, 2, 2, 130, 7, False),
        (256, 8, 4, 2, 200, 12, True),
        (512, 8, 2, 2, 160, 5, False),
        (128, 16, 1, 8, 65, 3, True),
        (64, 4, 2, 1, 1, 0, True),
    ],
)
def test_shared_prefix_sdpa_lse_metal_and_fallback_parity(
    d: int, b: int, hkv: int, gqa: int, l_pre: int, l_suf: int, use_sinks: bool, monkeypatch
):
    mx = require_metal("Metal required")
    from heylook_llm.models._primitives.kernels.prefix_sdpa import (
        SharedPrefixKV,
        merge_prefix_suffix_lse,
        shared_prefix_cascade_attention,
        shared_prefix_sdpa_lse,
        suffix_sdpa_lse,
    )

    mx.random.seed(123 + d + b)
    hq = hkv * gqa
    scale = d ** -0.5
    q = mx.random.normal((b, hq, 1, d)).astype(mx.float32)
    k_pre = mx.random.normal((1, hkv, l_pre, d)).astype(mx.float32)
    v_pre = mx.random.normal((1, hkv, l_pre, d)).astype(mx.float32)
    k_suf = mx.random.normal((b, hkv, l_suf, d)).astype(mx.float32) if l_suf > 0 else None
    v_suf = mx.random.normal((b, hkv, l_suf, d)).astype(mx.float32) if l_suf > 0 else None
    sinks = mx.random.normal((hq,)).astype(mx.float32) if use_sinks else None

    ref = _dense_ref_attention(q, k_pre, v_pre, k_suf, v_suf, scale, sinks=sinks)

    monkeypatch.setenv("HEYLOOK_SHARED_PREFIX_SDPA", "1")
    got_metal = shared_prefix_cascade_attention(
        q, SharedPrefixKV(k_pre, k_suf), SharedPrefixKV(v_pre, v_suf), scale=scale, sinks=sinks
    )
    assert float(mx.max(mx.abs(got_metal - ref)).item()) < 1e-4

    # Direct shared_prefix_sdpa_lse + suffix_sdpa_lse + merge_prefix_suffix_lse path.
    o_pre, lse_pre = shared_prefix_sdpa_lse(q, k_pre, v_pre, scale=scale)
    o_suf, lse_suf = suffix_sdpa_lse(q, k_suf, v_suf, scale=scale, sinks=sinks)
    got_split = merge_prefix_suffix_lse(o_pre, lse_pre, o_suf, lse_suf, out_dtype=mx.float32)
    assert float(mx.max(mx.abs(got_split - ref)).item()) < 1e-4

    # Zero-copy backing descriptor path with non-zero prefix_start and padded suffix_buf.
    pre_pad = 13
    kp_buf = mx.concatenate([mx.zeros((1, hkv, pre_pad, d)), k_pre], axis=2)
    vp_buf = mx.concatenate([mx.zeros((1, hkv, pre_pad, d)), v_pre], axis=2)
    if l_suf > 0 and k_suf is not None and v_suf is not None:
        ks_buf = mx.concatenate([k_suf, mx.zeros((b, hkv, 64, d))], axis=2)
        vs_buf = mx.concatenate([v_suf, mx.zeros((b, hkv, 64, d))], axis=2)
    else:
        ks_buf, vs_buf = None, None
    got_zc = shared_prefix_cascade_attention(
        q,
        SharedPrefixKV(k_pre, k_suf, prefix_buf=kp_buf, prefix_start=pre_pad, suffix_buf=ks_buf),
        SharedPrefixKV(v_pre, v_suf, prefix_buf=vp_buf, prefix_start=pre_pad, suffix_buf=vs_buf),
        scale=scale,
        sinks=sinks,
    )
    assert float(mx.max(mx.abs(got_zc - ref)).item()) < 1e-4

    monkeypatch.setenv("HEYLOOK_SHARED_PREFIX_SDPA", "0")
    got_fb = shared_prefix_cascade_attention(
        q, SharedPrefixKV(k_pre, k_suf), SharedPrefixKV(v_pre, v_suf), scale=scale, sinks=sinks
    )
    assert float(mx.max(mx.abs(got_fb - ref)).item()) < 1e-4

    # BF16 and FP16 parity checks on the 2-kernel Metal path.
    monkeypatch.setenv("HEYLOOK_SHARED_PREFIX_SDPA", "1")
    for dt, tol in ((mx.bfloat16, 2e-2), (mx.float16, 1e-2)):
        q_d = q.astype(dt)
        kp_d, vp_d = k_pre.astype(dt), v_pre.astype(dt)
        ks_d = k_suf.astype(dt) if k_suf is not None else None
        vs_d = v_suf.astype(dt) if v_suf is not None else None
        got_d = shared_prefix_cascade_attention(
            q_d, SharedPrefixKV(kp_d, ks_d), SharedPrefixKV(vp_d, vs_d), scale=scale, sinks=sinks
        )
        ref_d = _dense_ref_attention(q_d, kp_d, vp_d, ks_d, vs_d, scale, sinks=sinks).astype(dt)
        assert float(mx.max(mx.abs(got_d.astype(mx.float32) - ref_d.astype(mx.float32))).item()) < tol


@pytest.mark.unit
def test_forked_prefix_kv_cache_swa_rollover_compaction_and_gemma4_parity():
    mx = require_metal("Metal required")
    from heylook_llm.models._primitives.caches import (
        ForkedPrefixKVCache,
        KVCache,
        RotatingKVCache,
        fork_cache,
        select_cache_rows,
    )
    from heylook_llm.models._primitives.kernels.prefix_sdpa import SharedPrefixKV
    from heylook_llm.models.gemma4 import Gemma4LanguageModel, Gemma4TextConfig

    # SWA rollover: max_size=4, prefix=3 -> drops prefix cleanly once suffix_len reaches 4.
    rot = RotatingKVCache(max_size=4, keep=0)
    rot.update_and_fetch(mx.ones((1, 2, 3, 64)), mx.full((1, 2, 3, 64), 2.0))
    forked_rot = fork_cache([rot], 4, shared_prefix=True, min_saved_kv_tokens=1)
    assert isinstance(forked_rot[0], ForkedPrefixKVCache)
    for step in range(3):
        fk, _ = forked_rot[0].update_and_fetch(
            mx.full((4, 2, 1, 64), float(step + 3)), mx.zeros((4, 2, 1, 64))
        )
        assert isinstance(fk, SharedPrefixKV)
        assert int(fk.prefix.shape[2]) == 4 - (step + 1)
    forked_rot = select_cache_rows(forked_rot, [1, 3])
    assert forked_rot[0].batch_size == 2
    fk_drop, _ = forked_rot[0].update_and_fetch(mx.ones((2, 2, 1, 64)), mx.ones((2, 2, 1, 64)))
    assert isinstance(fk_drop, mx.array)
    assert forked_rot[0].prefix_keys is None
    assert int(fk_drop.shape[2]) == 4

    # Gemma 4 multi-layer shared_kv parity: ForkedPrefixKVCache vs tiled KVCache.
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=64,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        num_kv_shared_layers=2,
        max_position_embeddings=256,
    )
    model = Gemma4LanguageModel(cfg)
    mx.eval(model.parameters())
    model.eval()

    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)
    c_tiled = model.make_cache()
    model(prompt, cache=c_tiled, logits_to_keep=1)
    c_shared = model.make_cache()
    model(prompt, cache=c_shared, logits_to_keep=1)

    t_cache = fork_cache(c_tiled, 4, shared_prefix=False)
    s_cache = fork_cache(c_shared, 4, shared_prefix=True, min_saved_kv_tokens=1)
    assert any(isinstance(x, ForkedPrefixKVCache) for x in s_cache)

    step_toks = mx.array([[11], [12], [13], [14]], dtype=mx.int32)
    for _ in range(3):
        out_t = model(step_toks, cache=t_cache, logits_to_keep=1).logits
        out_s = model(step_toks, cache=s_cache, logits_to_keep=1).logits
        diff = float(mx.max(mx.abs(out_t.astype(mx.float32) - out_s.astype(mx.float32))).item())
        assert diff < 1e-2, f"Gemma 4 ForkedPrefixKVCache parity drift: {diff}"

    # Verify global KVCache respects min_saved_kv_tokens gating.
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 2, 4, 64)), mx.ones((1, 2, 4, 64)))
    assert isinstance(fork_cache([kv], 2, shared_prefix=True, min_saved_kv_tokens=100)[0], KVCache)
    assert isinstance(fork_cache([kv], 2, shared_prefix=True, min_saved_kv_tokens=4)[0], ForkedPrefixKVCache)


@pytest.mark.unit
def test_forked_prefix_swa_compacts_suffix_after_prefix_evicted():
    mx = require_metal("Metal required")
    from heylook_llm.models._primitives.caches import (
        BufferedRotatingKVCache,
        ForkedPrefixKVCache,
        fork_cache,
    )

    mx.random.seed(7)
    max_size = 16
    step = 32
    ref_rot = BufferedRotatingKVCache(max_size=max_size, keep=0, buffer_size=8)
    pk0 = mx.random.normal((1, 2, 12, 32)).astype(mx.float32)
    pv0 = mx.random.normal((1, 2, 12, 32)).astype(mx.float32)
    ref_rot.update_and_fetch(pk0, pv0)

    forked = fork_cache([ref_rot], 2, shared_prefix=True, min_saved_kv_tokens=1)[0]
    assert isinstance(forked, ForkedPrefixKVCache)
    forked.step = step

    ref_b = fork_cache([ref_rot], 2, shared_prefix=False)[0]
    assert isinstance(ref_b, BufferedRotatingKVCache)

    for i in range(max_size + step + 20):
        nk = mx.random.normal((2, 2, 1, 32)).astype(mx.float32)
        nv = mx.random.normal((2, 2, 1, 32)).astype(mx.float32)
        got_k, got_v = forked.update_and_fetch(nk, nv)
        ref_k, ref_v = ref_b.update_and_fetch(nk, nv)
        if forked.prefix_keys is None:
            got_tail_k = got_k[..., -max_size:, :]
            got_tail_v = got_v[..., -max_size:, :]
            ref_tail_k = ref_k[..., -max_size:, :]
            ref_tail_v = ref_v[..., -max_size:, :]
            assert mx.allclose(got_tail_k, ref_tail_k).item(), f"key mismatch at step {i}"
            assert mx.allclose(got_tail_v, ref_tail_v).item(), f"val mismatch at step {i}"
        else:
            # Before prefix eviction, verify combined trailing window matches ref_b.
            fk_cat = mx.concatenate([mx.broadcast_to(got_k.prefix, (2, *got_k.prefix.shape[1:])), got_k.suffix], axis=2)
            fv_cat = mx.concatenate([mx.broadcast_to(got_v.prefix, (2, *got_v.prefix.shape[1:])), got_v.suffix], axis=2)
            w = min(int(fk_cat.shape[2]), max_size)
            assert mx.allclose(fk_cat[..., -w:, :], ref_k[..., -w:, :]).item(), f"pre-evict key mismatch at step {i}"
            assert mx.allclose(fv_cat[..., -w:, :], ref_v[..., -w:, :]).item(), f"pre-evict val mismatch at step {i}"

    assert forked.prefix_keys is None
    assert forked.suffix_keys is not None
    assert int(forked.suffix_keys.shape[2]) <= 64
    assert forked.suffix_len <= max_size + step
