"""Embedding semantics and lifecycle checks, without loading model weights."""
import base64
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from heylook_llm.embedding_models import embedding_info, gguf_embedding_profile
from heylook_llm.schema.embeddings import EmbeddingRequest
from heylook_llm.providers.base import BaseProvider, InvalidGenerationRequest
from heylook_llm.providers.common.embedding import finish, resolved_items
from heylook_llm.providers.common.generation_gate import GenerationGate, GenerationCancelled
from heylook_llm.providers.abort import AbortEvent


@pytest.fixture
def info(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "embedding_gemma2", "vision_config": {}, "audio_config": {},
    }))
    (tmp_path / "config_sentence_transformers.json").write_text(json.dumps({"prompts": {"query": "query: "}}))
    return embedding_info("mlx", {"model_path": str(tmp_path)})


def test_multimodal_item_boundaries_and_prompt_applied_once(info):
    body = EmbeddingRequest(model="embed", input=[{"prompt_name": "query", "content": [
        {"type": "text", "text": "water"},
        *[{"type": kind, "source": {"type": "base64", "media_type": mime,
                                     "data": base64.b64encode(kind.encode()).decode()}}
          for kind, mime in (("image", "image/png"), ("audio", "audio/wav"), ("video", "video/mp4"))],
    ]}, "second"])
    with resolved_items(body, info, None) as items:
        assert len(items) == 2
        assert items[0][0] == "query: "
        assert [p["type"] for p in items[0][1]] == ["text", "image", "audio", "video"]
        paths = [Path(p["path"]) for p in items[0][1][1:]]
        assert [p.read_bytes() for p in paths] == [b"image", b"audio", b"video"]
    assert all(not p.exists() for p in paths)


@pytest.mark.parametrize("value", [[], [{"content": []}], [{"content": [{"type": "bogus"}]}]])
def test_invalid_input_rejected(value):
    with pytest.raises(ValidationError):
        EmbeddingRequest(model="embed", input=value)


def test_truncation_renormalizes_and_preserves_order(info):
    body = EmbeddingRequest(model="embed", input=["a", "b"], dimensions=128)
    result = finish(body, info, [[1.0] * 768, [2.0, *([0.0] * 767)]], 5)
    assert [v.index for v in result.data] == [0, 1]
    assert len(result.data[0].embedding) == 128
    assert math.isclose(sum(v*v for v in result.data[0].embedding), 1.0)
    assert result.data[1].embedding == [1.0] + [0.0] * 127


@pytest.mark.parametrize("vector", [[0.0] * 768, [float("nan")] * 768, [1.0]])
def test_bad_vectors_never_escape(info, vector):
    with pytest.raises(RuntimeError):
        finish(EmbeddingRequest(model="embed", input="x"), info, [vector], None)


def test_profile_cannot_split_noncausal_input():
    assert gguf_embedding_profile({}) == {"ctx_size": 8192, "n_batch": 8192, "n_ubatch": 8192}
    with pytest.raises(ValueError, match="ctx_size"):
        gguf_embedding_profile({"ctx_size": 4096, "n_ubatch": 512})


class Provider(BaseProvider):
    provider_name = "gguf"

    def load_model(self):
        pass

    def create_chat_completion(self, request, abort_event=None):
        raise NotImplementedError


def test_failure_and_queued_cancel_release_activity_and_gate(info):
    provider = Provider("embed", {}, False)
    provider._embedding = info
    provider._gen_gate = GenerationGate()
    body = EmbeddingRequest(model="embed", input="x")
    with patch("heylook_llm.providers.gguf_embeddings.embed", side_effect=ValueError("failure")):
        with pytest.raises(ValueError, match="failure"):
            provider.embed(body)
    assert provider.active_generations == 0
    assert not provider._gen_gate.busy
    abort = AbortEvent()
    abort.set()
    with pytest.raises(GenerationCancelled):
        provider.embed(body, abort)
    assert provider.active_generations == 0
    assert not provider._gen_gate.busy


def test_gguf_wire_preserves_mixed_content_and_batch_indices(info):
    from heylook_llm.providers.gguf_embeddings import embed
    import io
    body = EmbeddingRequest(model="embed", input=[{"content": [
        {"type": "text", "text": "scene"},
        {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "eA=="}},
        {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "eQ=="}},
    ]}])
    provider = Provider("embed", {}, False)
    provider._base_url = "http://localhost:1234"
    response = {"data": [{"embedding": [1.0]*768}], "usage": {"prompt_tokens": 4}}
    with resolved_items(body, info, None) as items:
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as send:
            vectors, tokens = embed(provider, items, None)
    wire = json.loads(send.call_args.args[0].data)
    parts = wire["input"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "input_video", "input_audio"]
    assert parts[1]["input_video"]["data"] == "data:video/mp4;base64,eA=="
    assert tokens == 4 and len(vectors) == 1


def test_mlx_text_batches_keep_order_lengths_and_the_failing_index():
    # Fake processor/model: the "vector" of a row is its unpadded token sum, so a
    # padding leak, a row mix-up or a wrong chunk slice changes the value.
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace
    from heylook_llm.providers import mlx_embeddings
    forwards = []
    class Processor:
        tokenizer = SimpleNamespace(padding_side="right")
        def apply_chat_template(self, conversations, **kw):
            single = isinstance(conversations[0], dict)
            rows = [[len(m["content"][0]["text"]) for m in c if m["role"] == "user"] for c in
                    ([conversations] if single else conversations)]
            width = max(r[0] for r in rows)
            ids = [[1] * r[0] + [7] * (width - r[0]) for r in rows]       # pad id 7: a leak shows
            mask = [[1] * r[0] + [0] * (width - r[0]) for r in rows]
            return {"input_ids": mx.array(ids), "attention_mask": mx.array(mask)}
    class Model:
        def __call__(self, input_ids, attention_mask, **kw):
            forwards.append(tuple(input_ids.shape))
            return SimpleNamespace(text_embeds=mx.stack([mx.sum(input_ids * attention_mask, axis=-1)] * 2, axis=-1))
    provider = SimpleNamespace(processor=Processor(), model=Model(), context_length=12)
    text = lambda n: ("", [{"type": "text", "text": "x" * n}])
    media = ("", [{"type": "text", "text": "xx"}, {"type": "image", "path": "/f.png"}])
    vectors, tokens = mlx_embeddings.embed(provider, [text(5), media, text(3), text(6), text(2)], None)
    assert [v[0] for v in vectors] == [5, 2, 3, 6, 2] and tokens == 18
    assert forwards[:2] == [(2, 5), (2, 6)]   # budget 12: [5,3] then [6,2], each cut to its longest row
    with pytest.raises(mlx_embeddings.InvalidGenerationRequest, match=r"input\[1\]"):
        mlx_embeddings.embed(provider, [text(2), text(13)], None)


def test_visual_padding_trims_to_the_longest_row_and_leaves_full_grids():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.gemma4_vision import trim_visual_padding
    from heylook_llm.providers.mlx_embeddings import trim_visual_padding as embed_trim
    assert embed_trim is trim_visual_padding

    pos = mx.array([[[0, 0], [1, 0], [-1, -1], [-1, -1]], [[0, 0], [1, 0], [2, 0], [-1, -1]]])
    out = trim_visual_padding({"pixel_values": mx.arange(8).reshape(2, 4, 1), "image_position_ids": pos})
    assert out["pixel_values"].shape == (2, 3, 1) and out["image_position_ids"][0, 2].tolist() == [-1, -1]
    full = {"pixel_values_videos": mx.zeros((1, 2, 1)), "video_position_ids": mx.zeros((1, 2, 2), dtype=mx.int32)}
    assert trim_visual_padding(full)["pixel_values_videos"].shape == (1, 2, 1)

    # 4D video batch [N_videos, N_frames, max_patches, D] trims along patch axis -2
    vpos = mx.array([[
        [[0, 0], [1, 0], [-1, -1], [-1, -1], [-1, -1]],
        [[0, 0], [1, 0], [2, 0], [3, 0], [-1, -1]],
    ]])
    vpixels = mx.arange(1 * 2 * 5 * 3).reshape(1, 2, 5, 3)
    vout = trim_visual_padding({"pixel_values_videos": vpixels, "video_position_ids": vpos})
    assert vout["pixel_values_videos"].shape == (1, 2, 4, 3)
    assert vout["video_position_ids"].shape == (1, 2, 4, 2)
    assert trim_visual_padding({"input_ids": mx.array([[1, 2, 3]])})["input_ids"].shape == (1, 3)
    assert trim_visual_padding(None) is None


def test_bind_position_gather_stands_down_cleanly(caplog):
    import logging
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace
    from heylook_llm.providers.common.gemma4_vision import bind_position_gather

    with caplog.at_level(logging.WARNING):
        # Text-only / missing patch_embedder -> silent False
        assert bind_position_gather(SimpleNamespace()) is False
        # Non-Gemma embedder without _position_embeddings -> silent False
        assert bind_position_gather(SimpleNamespace(vision_tower=SimpleNamespace(
            patch_embedder=SimpleNamespace(position_embedding_table="other")))) is False
        assert not caplog.records

        # Gemma-shaped config/embedder with unexpected table -> warns and stands down
        def _position_embeddings(self, patch_positions, padding_positions):
            return patch_positions
        bad_embedder = SimpleNamespace(
            position_embedding_table=mx.zeros((4, 8)),
            _position_embeddings=_position_embeddings.__get__(SimpleNamespace()),
        )
        gemma_model = SimpleNamespace(
            config=SimpleNamespace(model_type="gemma4"),
            vision_tower=SimpleNamespace(patch_embedder=bad_embedder),
        )
        assert bind_position_gather(gemma_model) is False
        assert any("vision position gather stood down" in r.message for r in caplog.records)


def test_mlx_load_materializes_private_buffers_across_workers():
    mx = pytest.importorskip('mlx.core')
    if not mx.metal.is_available():
        pytest.skip('Metal unavailable')
    import mlx.nn as nn
    from heylook_llm.providers.mlx_embeddings import materialize_state
    from heylook_llm.streaming_utils import _executor_pool
    stream = mx.new_thread_local_stream(mx.default_device())
    first, second = _executor_pool.acquire(), _executor_pool.acquire()
    try:
        def build():
            with mx.stream(stream):
                model = nn.Module()
                model._private = mx.arange(4) + 1
                assert '_private' not in model.parameters()
                materialize_state(model)
                return model
        model = first.submit(build).result()
        def consume():
            with mx.stream(stream):
                return (model._private * 2).tolist()
        assert second.submit(consume).result() == [2,4,6,8]
    finally:
        _executor_pool.release(first)
        _executor_pool.release(second)


def test_window_vectors_are_truncated_and_normalized_like_item_vectors(info):
    request = EmbeddingRequest(model="embed", dimensions=128, input=["x"])
    out = finish(request, info, [{"embedding": [1.0] * 768, "windows": [
        {"start": 0.0, "end": 32.0, "frame_times": [0.0, 1.0], "embedding": [2.0, *([0.0] * 767)]}]}], 5)
    window = out.data[0].windows[0]
    assert len(window.embedding) == 128 and window.embedding[0] == 1.0 and window.frame_times == [0.0, 1.0]
    assert finish(request, info, [[1.0] * 768], 1).data[0].windows is None


def test_content_picker_keeps_anchors_and_finds_a_brief_event():
    import numpy as np
    from heylook_llm.providers.video_windows import pick_content, pick_fps, window_ranges
    from heylook_llm.schema.embeddings import VideoWindows

    def _plan(times, duration, seconds, sampling, fps, max_frames, frames=None, stride=None):
        out = []
        for lo, hi in window_ranges(float(duration), float(seconds), stride):
            sel = (
                pick_content(frames, times, lo, hi, max_frames, fps=fps)
                if sampling == "content"
                else pick_fps(times, lo, hi, fps, max_frames)
            )
            sel = [s for s in sel if lo <= times[s] < hi] or sel
            if sel:
                out.append((float(lo), float(hi), sel))
        return out

    assert VideoWindows().sampling == "fps"
    times = np.arange(0, 64, 0.25)                                  # 4 fps candidates over 64 s
    frames = np.zeros((len(times), 16, 16, 3), dtype=np.uint8)
    frames[(times >= 37.3) & (times < 37.8)] = 255                  # 0.5 s event between whole seconds
    windows = _plan(times, 64.0, 32.0, "content", 1.0, 32, frames)
    assert [(w[0], w[1]) for w in windows] == [(0.0, 32.0), (32.0, 64.0)]
    assert all(len(w[2]) <= 32 for w in windows)
    assert any(37.3 <= times[s] < 37.8 for s in windows[1][2])     # content sampling sees it
    fps = _plan(times, 64.0, 32.0, "fps", 1.0, 32)
    assert not any(37.3 <= times[s] < 37.8 for s in fps[1][2])      # a 1 fps grid steps over it

    # Short clips scale budget to window duration rather than returning all 4 fps candidates.
    short_times = np.arange(0, 3.0, 0.25)
    short_frames = np.zeros((len(short_times), 16, 16, 3), dtype=np.uint8)
    short_frames[(short_times >= 1.25) & (short_times < 1.75)] = 255
    short_win = _plan(short_times, 3.0, 32.0, "content", 1.0, 32, short_frames)
    assert len(short_win) == 1 and len(short_win[0][2]) == 3
    assert any(1.25 <= short_times[s] < 1.75 for s in short_win[0][2])

    # Overlapping stride (32s window, 16s stride over 64s -> 3 windows, zero redundant [48, 64) tail)
    # captures a boundary-straddling event at 31.8..32.3s inside the middle (16..48s) window.
    from heylook_llm.providers.video_windows import embed_windows, window_ranges
    from types import SimpleNamespace

    assert window_ranges(64.0, 32.0, 16.0) == [(0.0, 32.0), (16.0, 48.0), (32.0, 64.0)]
    assert window_ranges(50.0, 32.0, 16.0) == [(0.0, 32.0), (16.0, 48.0), (32.0, 50.0)]
    assert window_ranges(10.5, 32.0, 16.0) == [(0.0, 10.5)]

    b_frames = np.zeros((len(times), 16, 16, 3), dtype=np.uint8)
    b_frames[(times >= 31.75) & (times <= 32.25)] = 255
    overlap = _plan(times, 64.0, 32.0, "content", 1.0, 32, b_frames, stride=16.0)
    assert [(w[0], w[1]) for w in overlap] == [(0.0, 32.0), (16.0, 48.0), (32.0, 64.0)]
    mid_times = [times[s] for s in overlap[1][2]]
    assert any(31.75 <= t <= 32.25 for t in mid_times)

    # Strict VideoWindows validation rejects non-positive and boolean stride values.
    for bad in ({"stride": 0}, {"stride": -4.0}, {"stride": True}, {"seconds": True}):
        with pytest.raises(ValidationError):
            VideoWindows(**bad)

    # Runaway tiny stride (> MAX_VIDEO_WINDOWS) fails closed before running model forwards.
    fake_vp = SimpleNamespace(
        fps=1.0,
        max_frames=32,
        _decode_video=lambda path, sampler: (
            np.zeros((1, 8, 8, 3), dtype=np.uint8),
            SimpleNamespace(duration=600.0, fps=30.0, total_num_frames=18000),
        ),
    )
    fake_proc = SimpleNamespace(
        video_processor=fake_vp,
        apply_chat_template=lambda msgs, **kw: "<vid>",
    )
    fake_provider = SimpleNamespace(processor=fake_proc, context_length=8192)
    with pytest.raises(ValueError, match="max_windows"):
        embed_windows(
            fake_provider,
            "",
            {"path": "/tmp/v.mp4", "windows": {"seconds": 32.0, "stride": 1.0, "sampling": "fps"}},
            lambda: None,
            lambda n: RuntimeError(n),
            lambda inp: (_ for _ in ()).throw(AssertionError("forward must not run when max_windows exceeded")),
        )


def test_embedding_gemma2_tf5_processor_shim_builds_processor_without_global_mutation(tmp_path):
    pytest.importorskip("mlx_vlm")
    from types import SimpleNamespace
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    from heylook_llm.providers.mlx_embeddings import _load_embedding_gemma2_tf5
    from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
        EmbeddingGemma2ImageProcessor,
    )
    from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
        EmbeddingGemma2Processor,
    )
    from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import (
        EmbeddingGemma2VideoProcessor,
    )

    class _StubTok(PreTrainedTokenizerBase):
        image_token_id = 10
        boi_token = "<boi>"
        eoi_token = "<eoi>"
        image_token = "<img>"
        audio_token_id = 11
        audio_token = "<aud>"
        boa_token = "<boa>"
        eoa_token = "<eoa>"

        def __init__(self):
            self.chat_template = "{{ messages }}"

        def add_special_tokens(self, d, **kw):
            return 1

        def convert_tokens_to_ids(self, s):
            return 12

    attached = []
    fake_model = SimpleNamespace(attach_processor=lambda p: attached.append(p))
    before_dict_keys = set(EmbeddingGemma2Processor.__dict__.keys())

    with (
        patch("mlx_vlm.utils.get_model_path", return_value=tmp_path),
        patch("mlx_vlm.utils.load_model", return_value=fake_model),
        patch.object(
            EmbeddingGemma2Processor,
            "get_processor_dict",
            return_value=({"image_seq_length": 280, "audio_seq_length": 280, "audio_ms_per_token": 40}, {}),
        ),
        patch.object(
            EmbeddingGemma2Processor,
            "_get_arguments_from_pretrained",
            return_value=[
                Gemma4AudioFeatureExtractor(),
                EmbeddingGemma2ImageProcessor(),
                _StubTok(),
                EmbeddingGemma2VideoProcessor(),
            ],
        ),
    ):
        model, proc = _load_embedding_gemma2_tf5(str(tmp_path))

    assert model is fake_model
    assert isinstance(proc, EmbeddingGemma2Processor)
    assert proc.chat_template == "{{ messages }}"
    assert attached == [proc]
    assert set(EmbeddingGemma2Processor.__dict__.keys()) == before_dict_keys


def test_audio_windows_sliding_sscp_and_long_clip_mean_pooling():
    import numpy as np
    from types import SimpleNamespace
    from heylook_llm.providers.audio_windows import AUDIO_SSCP_STRIDE_SAMPLES, embed_audio_windows

    seen_clips: list[np.ndarray] = []

    class _FakeProc:
        feature_extractor = SimpleNamespace(sampling_rate=16_000)

        def apply_chat_template(self, messages, tokenize=False):
            return "<aud>"

        def __call__(self, text, audio, sampling_rate, return_tensors):
            seen_clips.append(audio[0])
            return {"input_ids": np.zeros((1, 8), dtype=np.int32), "clip_idx": len(seen_clips) - 1}

    provider = SimpleNamespace(processor=_FakeProc(), context_length=2048)

    # 35.999s clip (> 30s ceiling, non-multiple of 640) with 20s windows and 16s stride
    # -> 2 windows [0, 20] and [16, 35.999]; primary is L2-normalized mean of window embeddings.
    wav_36s = np.ones(36 * 16_000 - 13, dtype=np.float32) * 0.1
    vecs = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    with patch("heylook_llm.providers.audio_windows._load_audio", return_value=wav_36s):
        primary, windows, tokens = embed_audio_windows(
            provider, "", {"path": "/tmp/a.wav", "windows": {"seconds": 20.0, "stride": 16.0}},
            lambda: None, lambda n: RuntimeError(str(n)), lambda inp: vecs[inp["clip_idx"]],
        )
    assert len(windows) == 2
    assert [(w["start"], w["end"]) for w in windows] == [(0.0, 20.0), (16.0, 35.999)]
    assert all(w["frame_times"] == [] for w in windows)
    assert all(len(c) % AUDIO_SSCP_STRIDE_SAMPLES == 0 for c in seen_clips)
    assert tokens == 16
    assert math.isclose(primary[0], math.sqrt(0.5), rel_tol=1e-6)
    assert math.isclose(primary[1], math.sqrt(0.5), rel_tol=1e-6)

    # 10.0s clip covered by one 12s window -> reuses window 0 as primary with zero extra forward pass.
    seen_clips.clear()
    wav_10s = np.ones(10 * 16_000 + 7, dtype=np.float32) * 0.1
    with patch("heylook_llm.providers.audio_windows._load_audio", return_value=wav_10s):
        primary_s, windows_s, tokens_s = embed_audio_windows(
            provider, "", {"path": "/tmp/b.wav", "windows": {"seconds": 12.0}},
            lambda: None, lambda n: RuntimeError(str(n)), lambda inp: [0.6, 0.8, 0.0, 0.0],
        )
    assert len(seen_clips) == 1
    assert len(windows_s) == 1
    assert primary_s == [0.6, 0.8, 0.0, 0.0]
    assert tokens_s == 8


def test_vision_tokens_passed_to_mlx_render_and_gguf_rejects_audio_windows(info):
    from types import SimpleNamespace
    from heylook_llm.providers import mlx_embeddings
    from heylook_llm.providers.gguf_embeddings import embed as gguf_embed

    captured_kwargs: list[dict] = []

    class _Proc:
        def apply_chat_template(self, conversations, **kwargs):
            captured_kwargs.append(kwargs)
            return {"input_ids": SimpleNamespace(shape=(1, 4))}

    import numpy as np

    class _Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(text_embeds=np.ones((1, 768), dtype=np.float32))

    provider = SimpleNamespace(processor=_Proc(), model=_Model(), context_length=2048)
    vectors = [None, None]
    with patch("mlx.core.eval"):
        mlx_embeddings._embed_one(
            provider, 0, ("", [{"type": "image", "path": "/tmp/x.png"}]), vectors, vision_tokens=140
        )
        mlx_embeddings._embed_one(
            provider, 1, ("", [{"type": "audio", "path": "/tmp/x.wav"}]), vectors, vision_tokens=140
        )
    assert captured_kwargs[0].get("processor_kwargs") == {
        "padding": True,
        "truncation": False,
        "images_kwargs": {"max_soft_tokens": 140},
    }
    assert captured_kwargs[1].get("processor_kwargs") == {
        "padding": True,
        "truncation": False,
    }
    assert "padding" not in captured_kwargs[0]
    assert "truncation" not in captured_kwargs[0]

    # GGUF rejects audio windows cleanly.
    gguf_provider = Provider("embed", {}, False)
    with pytest.raises(InvalidGenerationRequest, match="audio windows"):
        gguf_embed(gguf_provider, [("", [{"type": "audio", "path": "/tmp/a.wav", "windows": {"seconds": 10.0}}])], None)


def test_video_windows_content_mode_skips_zero_decoded_frames():
    import numpy as np
    from types import SimpleNamespace
    from heylook_llm.providers.video_windows import embed_windows

    md = SimpleNamespace(duration=4.0, fps=2.0, total_num_frames=8, frames_indices=None)

    class _FakeVP:
        fps = 1.0
        max_frames = 32

        def _decode_video(self, path, selector):
            idx = selector(md)
            if len(idx) == 1 and idx[0] == 0:
                return np.zeros((1, 8, 8, 3), dtype=np.uint8), md
            return np.zeros((0, 8, 8, 3), dtype=np.uint8), md

    class _FakeProc:
        video_processor = _FakeVP()

        def apply_chat_template(self, messages, tokenize=False):
            return "<vid>"

        def __call__(self, **kwargs):
            raise AssertionError("proc() must not be called when 0 frames are decoded")

    provider = SimpleNamespace(processor=_FakeProc(), context_length=2048)
    windows, tokens = embed_windows(
        provider,
        "",
        {"path": "/tmp/empty.mp4", "windows": {"seconds": 4.0, "sampling": "content"}},
        lambda: None,
        lambda n: RuntimeError(str(n)),
        lambda inp: [1.0, 0.0],
    )
    assert windows == []
    assert tokens == 0


def test_audio_windows_load_audio_real_stereo_resampling_and_empty_error(tmp_path):
    """Real audio_windows._load_audio folds stereo to mono float32, resamples 48 kHz -> 16 kHz,
    and raises ValueError on empty audio."""
    import wave
    import numpy as np
    from heylook_llm.providers.audio_windows import _load_audio

    # 1. 2D stereo ndarray -> 1D float32 mono mean
    stereo = np.stack([np.full(160, 0.2, dtype=np.float32), np.full(160, 0.6, dtype=np.float32)], axis=1)
    mono = _load_audio(stereo, sr=16_000)
    assert mono.ndim == 1 and mono.dtype == np.float32 and len(mono) == 160
    assert np.allclose(mono, 0.4, atol=1e-5)

    # 2. Real 48 kHz stereo PCM16 WAV resampled to 16 kHz mono float32
    wav_48k = tmp_path / "tone_48k_stereo.wav"
    sr_in = 48_000
    n_frames = sr_in // 4  # 0.25s -> ~4000 samples at 16 kHz
    t = np.linspace(0.0, 0.25, n_frames, endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    pcm = np.stack([sig, sig], axis=1)
    with wave.open(str(wav_48k), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr_in)
        wf.writeframes(pcm.tobytes())

    loaded = _load_audio(str(wav_48k), sr=16_000)
    assert loaded.ndim == 1 and loaded.dtype == np.float32
    assert np.all(np.isfinite(loaded))
    assert abs(len(loaded) - 4_000) <= 32

    # 3. Empty 0-frame WAV raises ValueError
    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(b"")
    with pytest.raises(ValueError):
        _load_audio(str(empty_wav), sr=16_000)
