"""Unit tests for vlm_engine policy, prefix-cache reports, salt hashing, and drafting gates."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from heylook_llm.providers.common.vlm_engine import (
    adjust_prefix_to_text_suffix_boundary,
    apc_is_empty,
    apc_memory_pressure,
    cache_report,
    capture_lengths,
    drafting_blocker_info,
    hash_image_payload,
    multimodal_token_ids,
    multimodal_token_ids_from_config,
    refresh_snapshots,
    semantic_extra_hash,
)


@pytest.mark.unit
@pytest.mark.parametrize("cached,outcome,kept", [(None, None, None), (0, "miss", 0),
                                                  (30, "reused", 30), (500, "reused", 100)])
def test_cache_report_is_whole_prompt_normalized(cached, outcome, kept):
    rep = cache_report(100, cached)
    if outcome is None:
        assert rep is None
        return
    assert (rep.outcome, rep.prompt_tokens, rep.cached_tokens) == (outcome, 100, kept)
    assert rep.processed_tokens == 100 - kept


@pytest.mark.unit
def test_a_miss_says_why_when_the_engine_can_know():
    assert cache_report(100, 0, cold=True, has_media=True, memory="no room").cause == "memory"
    assert cache_report(100, 40, memory="no room").outcome == "reused"   # a hit is a hit
    assert cache_report(100, 0, cold=True, has_media=True).cause == "cold"
    assert cache_report(100, 0, has_media=True).cause == "new_image_set"
    plain = cache_report(100, 0)
    assert plain.cause is None and plain.reason
    assert cache_report(100, 40, cold=True, has_media=True).cause is None   # a hit is a hit


@pytest.mark.parametrize("prompt_len", [1, 3, 40])
def test_a_penalty_sees_the_reply_and_never_the_prompt(prompt_len):
    """The SAME reply must reach a processor the same way whatever the engine
    prefilled before the first call: an uncached suffix (a prefix-cache hit),
    the last chunk, or the whole prompt."""
    from heylook_llm.providers.common.generation_core import generated_only

    seen = []
    (scoped,) = generated_only([lambda tokens, logits: seen.append(tokens.tolist()) or logits])

    prompt, reply = list(range(100, 100 + prompt_len)), [7, 8, 9]
    for n in range(len(reply) + 1):          # call n samples reply token n
        scoped(mx.array(prompt + reply[:n]), mx.zeros((1, 16)))
    assert seen == [[], [7], [7, 8], [7, 8, 9]]
    assert generated_only([]) == [] and generated_only(None) is None


@pytest.mark.unit
def test_mtp_safe_penalties_gate_drafting_cleanly():
    """MTP-safe stateless penalties stay drafted on b1_runner for both mtp and
    dflash, while untagged processors (structured output, logit bias) disable drafting."""
    from heylook_llm.providers.common import samplers
    from heylook_llm.providers.common.generation_core import generated_only

    sampler, procs = samplers.build({
        "temperature": 0.0,
        "presence_penalty": 1.2,
        "repetition_penalty": 1.15,
    })
    assert sampler is not None
    scoped = generated_only(procs)
    assert drafting_blocker_info(scoped, draft_kind="mtp") is None
    assert drafting_blocker_info(scoped, draft_kind="dflash") is None
    assert drafting_blocker_info(scoped, draft_kind="mtp", b1_dflash_penalties=False) is not None
    assert drafting_blocker_info(scoped, draft_kind="dflash", b1_dflash_penalties=False) is not None
    assert drafting_blocker_info(scoped + [lambda tokens, logits: logits], draft_kind="mtp") is not None


@pytest.mark.unit
def test_draft_max_context_gates_speculative_per_request():
    assert drafting_blocker_info([], prompt_tokens=4096, draft_max_context=4096) is None
    info = drafting_blocker_info([], prompt_tokens=4097, draft_max_context=4096)
    assert info is not None and info[0] == "max_context" and "4097" in info[1] and "4096" in info[1]


@pytest.mark.unit
def test_memory_pressure_reads_evictions_since_last_request_and_low_headroom():
    stats = {"memory_evictions": 0}
    mgr = SimpleNamespace(
        stats_snapshot=lambda: dict(stats),
        memory_reserve_bytes=2 << 30,
        memory_headroom_bytes=lambda: 40 << 30,
    )
    assert apc_memory_pressure(mgr) is None                  # room, nothing evicted
    stats["memory_evictions"] = 3
    assert "evicted 3 entries" in apc_memory_pressure(mgr)
    assert apc_memory_pressure(mgr) is None                  # already accounted for
    mgr.memory_headroom_bytes = lambda: 1 << 30
    assert "stores nothing" in apc_memory_pressure(mgr)      # empty and no room: evicts nothing
    assert apc_memory_pressure(SimpleNamespace()) is None    # never raises


@pytest.mark.unit
def test_the_system_prefix_is_where_two_renders_part():
    from heylook_llm.providers.common.vlm_inputs import system_prefix_tokens

    def render(msgs):   # a template whose user header follows the system turn
        return f"<s>{msgs[0]['content']}</s><u>{msgs[1]['content']}</u><a>"
    got = system_prefix_tokens("be brief", render, list)
    assert "".join(got) == "<s>be brief</s><u>"
    assert system_prefix_tokens("x", lambda m: m[1]["content"], list) is None


@pytest.mark.unit
def test_cold_reads_prefix_cache_store_emptiness():
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    store = PrefixCacheStore(max_entries=4)
    assert apc_is_empty(store) is True
    assert apc_is_empty(SimpleNamespace(is_empty=lambda: False)) is False
    assert apc_is_empty(SimpleNamespace()) is False    # unknown stores never read as cold
    assert apc_is_empty(None) is False


@pytest.mark.unit
def test_refresh_snapshots_touches_prefix_cache_store():
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    touched: list[tuple[list[int], list[int], int]] = []
    store = PrefixCacheStore(max_entries=4)
    store.touch = lambda prompt, boundaries, *, extra_hash=0: touched.append(
        (list(prompt), list(boundaries), int(extra_hash))
    )
    refresh_snapshots(store, [1, 2, 3, 4], [2], 7)
    assert touched == [([1, 2, 3, 4], [2], 7)]


@pytest.mark.unit
def test_owned_salt_and_media_boundary_helpers():
    a = np.zeros((2, 3), dtype=np.float32)
    b = np.ones((2, 3), dtype=np.float32)
    assert hash_image_payload(pixel_values=a) == hash_image_payload(pixel_values=a.copy())
    assert hash_image_payload(pixel_values=a) != hash_image_payload(pixel_values=b)
    assert hash_image_payload(image_ref="img-1") != hash_image_payload(image_ref="img-2")

    s1 = semantic_extra_hash(image_hash=11, media={"video": a})
    s2 = semantic_extra_hash(image_hash=11, media={"video": b})
    assert s1 != s2
    assert semantic_extra_hash(image_hash=11, media={}) == 11

    cfg = SimpleNamespace(image_token_id=258880, video_token_id=258884)
    assert multimodal_token_ids_from_config(cfg) == {258880, 258884}
    fake_vlm = SimpleNamespace(config=cfg, language_model=SimpleNamespace(config=SimpleNamespace()))
    assert multimodal_token_ids(fake_vlm, SimpleNamespace(audio_token_id=258881)) == {
        258880, 258881, 258884,
    }

    toks = [1, 2, *([258880] * 280), 3, 4, 5]
    assert adjust_prefix_to_text_suffix_boundary(toks, 256, {258880}, max_prefix_tokens=len(toks) - 1) == 282
    assert adjust_prefix_to_text_suffix_boundary(toks, 256, {258880}, max_prefix_tokens=100) == 0


@pytest.mark.unit
def test_abort_event_end_reasoning_signals_and_pops():
    """AbortEvent.end_reasoning() triggers an attached callback or latches a
    one-shot flag consumed by pop_end_reasoning() for the MLX decode loop."""
    from heylook_llm.providers.abort import AbortEvent

    abort = AbortEvent()
    assert abort.pop_end_reasoning() is False
    assert abort.end_reasoning() is True
    assert abort.pop_end_reasoning() is True
    assert abort.pop_end_reasoning() is False

    called = []
    abort.set_end_reasoning_callback(lambda: (called.append(True), True)[1])
    assert abort.end_reasoning() is True
    assert called == [True]
    abort.clear()
    assert abort.pop_end_reasoning() is False


@pytest.mark.unit
def test_capture_lengths_coarse_interior_checkpoints():
    """Coarse interior checkpoints cover user_only prefixes on request 2 while
    doubling stride to cap snapshot count and skipping points near boundaries."""
    base = dict(interval=64, block_size=16, captures=3, min_tokens=16,
                interior_stride=1024, interior_max=4)

    assert capture_lengths(500, **base) == [384, 448, 500]
    assert capture_lengths(2174, **base) == [1024, 2048, 2112, 2174]
    assert capture_lengths(3500, **base) == [1024, 2048, 3072, 3392, 3456, 3500]
    assert capture_lengths(5492, **base) == [2048, 4096, 5376, 5440, 5492]
    assert capture_lengths(16000, **base) == [4096, 8192, 12288, 15872, 15936, 16000]
    got = capture_lengths(3500, boundaries=[1000], **base)
    assert 1000 in got and 1024 not in got and 2048 in got and 3072 in got


@pytest.mark.unit
def test_hash_image_payload_and_model_key_deps_fail_closed_without_zero_collision(caplog):
    from heylook_llm.providers.common.vlm_engine import model_key_dependencies

    class _BrokenTensor:
        def __array__(self, *_a, **_k):
            raise RuntimeError("simulated tensor conversion failure")

    with caplog.at_level("WARNING"):
        h1 = hash_image_payload(pixel_values=_BrokenTensor(), image_ref=None)
        h2 = hash_image_payload(pixel_values=_BrokenTensor(), image_ref=None)

    assert h1 != 0 and h2 != 0
    assert h1 != h2
    assert "hash_image_payload: failed to hash pixel_values" in caplog.text

    caplog.clear()

    class _BrokenModel:
        def apc_key_dependencies(self):
            raise RuntimeError("simulated dep hook failure")

    with caplog.at_level("WARNING"):
        d1 = model_key_dependencies(model=_BrokenModel())
        d2 = model_key_dependencies(model=_BrokenModel())

    assert len(d1) == 1 and len(d2) == 1
    assert d1[0] != 0 and d2[0] != 0
    assert d1 != d2
    assert "model_key_dependencies: apc_key_dependencies failed" in caplog.text
