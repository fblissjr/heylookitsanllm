# tests/unit/test_perf_ab_verdict.py
"""scripts/perf_ab.py's verdict rules: what may be called a change.

The claim: overlap, too few values, or a negligible difference is never a
change, and direction follows the metric. An instrument that calls noise a
win is worse than none (seen while building it: one cold load read as a
load-time 'win', a 0.3% footprint difference as 'worse')."""
import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[2] / "scripts" / "perf_ab.py"
_spec = importlib.util.spec_from_file_location("perf_ab", _path)
perf_ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perf_ab)


@pytest.mark.unit
@pytest.mark.parametrize("a,b,higher,expected", [
    ([70, 72, 71], [78, 79, 78], True, "better"),       # decode rate up
    ([70, 72, 71], [78, 79, 78], False, "worse"),       # the same numbers as a latency
    ([70, 80, 75], [74, 79, 76], True, "noise"),        # ranges overlap
    ([29.70, 29.71, 29.70], [29.79, 29.80, 29.79], False, "noise"),  # separated, but 0.3%
    ([6.0, 3.5], [3.4, 3.5], False, "too few runs"),    # one value per round
    ([], [1, 2, 3], True, "n/a"),
])
def test_verdict(a, b, higher, expected):
    assert perf_ab.verdict(a, b, higher) == expected


@pytest.mark.unit
def test_overall():
    assert perf_ab.overall(["better", "noise"]) == "free lunch"
    assert perf_ab.overall(["better", "worse"]) == "tradeoff"
    assert perf_ab.overall(["worse", "noise"]) == "regression"
    assert perf_ab.overall(["noise", "too few runs"]) == "no change beyond noise"


@pytest.mark.unit
def test_timed_on_gguf_shaped_stream_keys_ttft_on_first_output_not_token_count(monkeypatch):
    """GGUF emits text/thinking deltas with generation_tokens=0 and reports
    generation_tokens only on the final usage chunk. Keying `first` on
    `generation_tokens` made TTFT equal total wall time and `decode_tps = None`."""
    from types import SimpleNamespace

    # Clock ticks: t0=10.0, chunk1(thinking, tokens=0) at 10.2,
    # chunk2(text, tokens=0) at 10.5, chunk3(text, tokens=0) at 11.2,
    # chunk4(empty usage chunk, tokens=5) at 11.2, final wall clock at 11.25.
    clock = iter([10.0, 10.2, 10.5, 11.2, 11.2, 11.25])
    monkeypatch.setattr(perf_ab.time, "perf_counter", lambda: next(clock))

    chunks = [
        SimpleNamespace(
            text="",
            thinking="let me think",
            generation_tokens=0,
            prompt_tokens=None,
            cache=SimpleNamespace(cached_tokens=16),
        ),
        SimpleNamespace(
            text="Hello ",
            thinking=None,
            generation_tokens=0,
            prompt_tokens=None,
            cache=None,
        ),
        SimpleNamespace(
            text="world!",
            thinking=None,
            generation_tokens=0,
            prompt_tokens=None,
            cache=None,
        ),
        SimpleNamespace(
            text="",
            thinking=None,
            generation_tokens=5,
            prompt_tokens=32,
            cache=None,
        ),
    ]

    class _FakeGGUFProvider:
        def create_chat_completion(self, _req):
            yield from chunks

    res = perf_ab._timed(_FakeGGUFProvider(), object())
    # First output arrived at 10.2 (0.2s after t0=10.0), NOT at 11.2 when generation_tokens=5 arrived!
    assert res["ttft_s"] == pytest.approx(0.2)
    # 5 tokens over (11.2 - 10.2) = 1.0s -> (5 - 1) / 1.0 = 4.0 tok/s
    assert res["decode_tps"] == pytest.approx(4.0)
    assert res["gen_tokens"] == 5
    assert res["prompt_tokens"] == 32
    assert res["cached_tokens"] == 16
    assert res["spec_accept_rate"] is None
    assert res["reply"] == "Hello world!"


@pytest.mark.unit
def test_timed_scrapes_spec_telemetry_and_report_keeps_it_informational(monkeypatch):
    """chunk.spec populates spec_accepted/spec_emitted/spec_accept_rate for MLX
    speculative runs, and report_text prints it without polluting speed/memory verdicts."""
    from types import SimpleNamespace

    clock = iter([20.0, 20.1, 20.2, 20.25])
    monkeypatch.setattr(perf_ab.time, "perf_counter", lambda: next(clock))

    chunks = [
        SimpleNamespace(text="hi ", thinking=None, generation_tokens=0, prompt_tokens=None, cache=None, spec=None),
        SimpleNamespace(text="there", thinking=None, generation_tokens=12, prompt_tokens=16,
                        cache=SimpleNamespace(cached_tokens=0), spec=SimpleNamespace(accepted=9, emitted=12)),
    ]

    class _FakeSpecProvider:
        def create_chat_completion(self, _req):
            yield from chunks

    res = perf_ab._timed(_FakeSpecProvider(), object())
    assert res["spec_accepted"] == 9
    assert res["spec_emitted"] == 12
    assert res["spec_accept_rate"] == pytest.approx(0.75)

    def _run_for(decode_values, rate_values):
        return {
            "round": 0, "load_s": 1.0, "foreign_start": [], "foreign_end": [],
            "idle_gpu_util": 0, "samples": [{"footprint_gb": 20.0, "mlx_peak_gb": 19.0}],
            "requests": [
                {"warmup": False, "workload": "short", "ttft_s": 0.1,
                 "decode_tps": d, "spec_accept_rate": r}
                for d, r in zip(decode_values, rate_values)
            ],
        }

    record = {
        "model": "test-model", "rounds": 3, "reps": 3,
        "arms": {
            "base": {"dirty": False, "runs": [_run_for([50, 51, 50], [0.80, 0.81, 0.82])]},
            "new": {"dirty": False, "runs": [_run_for([70, 71, 72], [0.60, 0.61, 0.62])]},
        },
    }
    text = perf_ab.report_text(record)
    assert "spec_accept_rate" in text
    assert "(info)" in text
    assert "overall: free lunch" in text


@pytest.mark.unit
def test_gpu_max_controls_contamination_and_is_reported():
    def _run(idle_gpu: int, foreign_start=None):
        return {
            "round": 0, "load_s": 1.0,
            "foreign_start": foreign_start or [], "foreign_end": [],
            "idle_gpu_util": idle_gpu,
            "samples": [{"footprint_gb": 20.0, "mlx_peak_gb": 19.0}],
            "requests": [
                {"warmup": False, "workload": "short", "ttft_s": 0.1, "decode_tps": 50.0},
                {"warmup": False, "workload": "short", "ttft_s": 0.1, "decode_tps": 51.0},
                {"warmup": False, "workload": "short", "ttft_s": 0.1, "decode_tps": 50.5},
            ],
        }

    # Legacy record without gpu_max defaults to DEFAULT_GPU_MAX (5)
    rec_default = {
        "model": "m", "rounds": 3, "reps": 2,
        "arms": {
            "a": {"dirty": False, "runs": [_run(11)]},
            "b": {"dirty": False, "runs": [_run(11)]},
        },
    }
    notes = perf_ab.contamination(rec_default)
    assert len(notes) == 2 and "GPU 11% busy before load" in notes[0]
    assert "CONTAMINATED" in perf_ab.report_text(rec_default)

    # Explicit --gpu-max 15 clears idle_gpu=11 and discloses the relaxation
    rec_relaxed = {**rec_default, "gpu_max": 15}
    assert perf_ab.contamination(rec_relaxed) == []
    text = perf_ab.report_text(rec_relaxed)
    assert "CONTAMINATED" not in text
    assert "--gpu-max 15%" in text
    assert "overall:" in text

    # Foreign inference still contaminates regardless of gpu_max
    rec_foreign = {
        "model": "m", "rounds": 3, "reps": 2, "gpu_max": 50,
        "arms": {
            "a": {"dirty": False, "runs": [_run(11, foreign_start=[{"pid": 123}])]},
            "b": {"dirty": False, "runs": [_run(11)]},
        },
    }
    f_notes = perf_ab.contamination(rec_foreign)
    assert len(f_notes) == 1 and "other inference processes ran" in f_notes[0]


@pytest.mark.unit
def test_vlm_parity_probe_margin_recorder_fires_and_aligns_to_emitted_tokens():
    from types import SimpleNamespace

    probe_path = Path(__file__).resolve().parents[2] / "scripts" / "vlm_parity_probe.py"
    probe_spec = importlib.util.spec_from_file_location("vlm_parity_probe", probe_path)
    probe_mod = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe_mod)

    class _FakeArray:
        def __init__(self, vals):
            self.vals = vals
            self.ndim = 3

    class _ToyLM:
        def __call__(self, x, **kw):
            return SimpleNamespace(logits=_FakeArray(x))

    def top1_and_margin(arr):
        ordered = sorted(arr.vals)
        return arr.vals.index(ordered[-1]), ordered[-1] - ordered[-2]

    lm = _ToyLM()
    calls: list[tuple[int, float]] = []
    active = [False]
    probe_mod.install_margin_recorder(lm, calls, active, record_fn=top1_and_margin)

    # Inactive (upstream's generate_step shares the same lm): records nothing.
    lm([1.0, 4.0, 2.0])
    assert calls == []

    # Active: recorded through Python's __call__ dispatch on type(lm); a
    # skip_logits call is not a decision and is left out.
    active[0] = True
    lm([1.0, 4.0, 2.5])
    lm([0.0, 2.0, 2.0], skip_logits=True)
    lm([3.0, 1.0, 2.75])
    active[0] = False
    lm([0.0, 9.0, 1.0])
    assert calls == [(1, pytest.approx(1.5)), (0, pytest.approx(0.25))]

    # Alignment, on the three call shapes a live run produces. Each recorded
    # call is (top-1 id, margin); the margin value encodes its own position so
    # a shifted answer cannot pass.
    align = probe_mod.align_margins
    toks = [7, 8, 9]
    gen = [(7, 0.7), (8, 0.8), (9, 0.9)]
    prefill = [(50, 5.0), (7, 5.5)]            # the second chunk happens to predict token 0
    # Reply ended by the token cap: the calls end with the reply.
    assert align(prefill[:1] + gen, toks) == [0.7, 0.8, 0.9]
    # Reply ended by a stop token: one more call than tokens. Counting back
    # from the end would return [0.8, 0.9, <the stop's margin>].
    assert align(prefill[:1] + gen + [(2, 0.2)], toks) == [0.7, 0.8, 0.9]
    # Decode bypassed lm.__call__: only prefill was recorded, and its last
    # call produced token 0. The rest is unknown, not guessed.
    assert align([(50, 5.0), (60, 6.0), (7, 0.7)], toks) == [0.7, None, None]
    # A prefill call that predicts token 0 by coincidence loses to the real run.
    assert align(prefill + gen, toks) == [0.7, 0.8, 0.9]
    assert align([], toks) == [None, None, None]


@pytest.mark.unit
def test_perf_ab_extended_spec_telemetry_and_sampling_overrides(monkeypatch):
    """_timed extracts drafted/rounds/accept_hist, report_text surfaces them as
    informational lines plus discloses non-default sampling without affecting
    verdicts, and _request honors sampling overrides while keeping defaults."""
    from types import SimpleNamespace

    clock = iter([30.0, 30.1, 30.2, 30.25])
    monkeypatch.setattr(perf_ab.time, "perf_counter", lambda: next(clock))

    chunks = [
        SimpleNamespace(text="a", thinking=None, generation_tokens=0, prompt_tokens=None, cache=None, spec=None),
        SimpleNamespace(
            text="b",
            thinking=None,
            generation_tokens=10,
            prompt_tokens=16,
            cache=SimpleNamespace(cached_tokens=0),
            spec=SimpleNamespace(
                accepted=6,
                drafted=12,
                emitted=10,
                rounds=4,
                accept_hist=((0, 1), (1, 1), (2, 1), (3, 1)),
            ),
        ),
    ]

    class _FakeProvider:
        def create_chat_completion(self, _req):
            yield from chunks

    res = perf_ab._timed(_FakeProvider(), object())
    assert res["spec_drafted"] == 12
    assert res["spec_rounds"] == 4
    assert res["spec_draft_accept_rate"] == pytest.approx(0.5)
    assert res["spec_tokens_per_round"] == pytest.approx(2.5)
    assert res["spec_accept_hist"] == {"0": 1, "1": 1, "2": 1, "3": 1}

    req_default = perf_ab._request("m", [{"role": "user", "content": "hi"}], 64, 1)
    assert req_default.top_k == 0
    assert req_default.enable_thinking is False
    req_custom = perf_ab._request(
        "m",
        [{"role": "user", "content": "hi"}],
        64,
        1,
        {"top_k": 20, "enable_thinking": True, "temperature": 0.7},
    )
    assert req_custom.top_k == 20
    assert req_custom.enable_thinking is True
    assert req_custom.temperature == pytest.approx(0.7)

    def _run(tps_vals, hist):
        return {
            "round": 0,
            "load_s": 1.0,
            "bindings": {
                "draft_block_size": 4,
                "module_stamps": {"_heylook_hc_verify_rows": {"4": 81}},
                "patches": ["QSAKVCache.trim=qwen4_qsa_trim_preserve_v1"],
            },
            "foreign_start": [],
            "foreign_end": [],
            "idle_gpu_util": 0,
            "samples": [{"footprint_gb": 20.0, "mlx_peak_gb": 19.0}],
            "requests": [
                {
                    "warmup": False,
                    "workload": "short",
                    "ttft_s": 0.1,
                    "decode_tps": d,
                    "spec_accept_rate": 0.6,
                    "spec_draft_accept_rate": 0.5,
                    "spec_tokens_per_round": 2.5,
                    "spec_accept_hist": hist,
                }
                for d in tps_vals
            ],
        }

    record = {
        "model": "qwen4",
        "rounds": 3,
        "reps": 3,
        "sampling": {**perf_ab.DEFAULT_SAMPLING, "top_k": 20, "enable_thinking": True},
        "max_tokens": 256,
        "arms": {
            "base": {"dirty": False, "runs": [_run([50, 51, 50], {"0": 2, "1": 3})]},
            "new": {"dirty": False, "runs": [_run([60, 61, 62], {"0": 1, "1": 2, "2": 2})]},
        },
    }
    text = perf_ab.report_text(record)
    assert "spec_draft_accept_rate" in text
    assert "spec_tokens_per_round" in text
    assert "spec_accept_hist" in text
    assert "0:3 1:6 2:6" in text
    assert "non-default sampling (enable_thinking=True, top_k=20)" in text
    assert "max_tokens overridden to 256" in text
    assert "bindings new:" in text
    assert "overall: free lunch" in text


@pytest.mark.unit
def test_apply_base_config_drops_unknown_newer_keys():
    provider, cfg = perf_ab._apply_base_config(
        "test-mlx",
        {
            "provider": "mlx",
            "config": {
                "model_path": "/tmp/fake-model",
                "temperature": 0.8,
                "future_unknown_flag_v999": True,
            },
        },
        {"top_k": 20, "another_unknown_override": 123},
    )
    assert provider == "mlx"
    assert cfg["model_path"] == "/tmp/fake-model"
    assert cfg["top_k"] == 20
    assert "future_unknown_flag_v999" not in cfg
    assert "another_unknown_override" not in cfg




@pytest.mark.unit
def test_mlx_build_is_checked_and_a_mid_run_rebuild_contaminates(tmp_path):
    """An arm that pins an MLX overlay must have imported that build, and an
    arm whose rounds saw two builds (the canonical overlay rebuilt under a
    long run) gets no verdict."""
    old, venv = tmp_path / "old", tmp_path / "venv"
    env = perf_ab.parse_arm_env([f"old:HEYLOOK_MLX_OVERLAY={old}"], ["old", "new"])
    assert env == {"old": {"HEYLOOK_MLX_OVERLAY": str(old)}, "new": {}}
    with pytest.raises(SystemExit):
        perf_ab.parse_arm_env(["typo:K=V"], ["old"])

    assert perf_ab.overlay_mismatch(env["old"], str(old / "mlx/core.so"), str(venv)) is None
    assert perf_ab.overlay_mismatch(env["old"], str(venv / "mlx/core.so"), str(venv))
    pypi = {"HEYLOOK_MLX_OVERLAY": "pypi"}
    assert perf_ab.overlay_mismatch(pypi, str(venv / "mlx/core.so"), str(venv)) is None
    assert perf_ab.overlay_mismatch(pypi, str(old / "mlx/core.so"), str(venv))
    assert perf_ab.overlay_mismatch({}, str(old / "mlx/core.so"), str(venv)) is None

    runs = [{"round": 0, "mlx_build": {"version": "0.33.0.dev1+a"}},
            {"round": 1, "mlx_build": {"version": "0.33.0.dev2+b"}}]
    record = {"arms": {"new": {"runs": runs}}}
    assert any("MLX build changed" in n for n in perf_ab.contamination(record))
    runs[1]["mlx_build"] = {"version": "0.33.0.dev1+a"}
    assert perf_ab.contamination(record) == []


@pytest.mark.unit
def test_request_and_timed_thinking_budget_and_completion_metadata(monkeypatch):
    from types import SimpleNamespace

    req_default = perf_ab._request("test-model", [{"role": "user", "content": "hi"}], 64, 1, {})
    assert req_default.thinking_budget_tokens is None
    assert req_default.reasoning_effort is None

    req_think = perf_ab._request(
        "test-model",
        [{"role": "user", "content": "hi"}],
        512,
        1,
        {"enable_thinking": True, "thinking_budget_tokens": 192, "reasoning_effort": "high"},
    )
    assert req_think.enable_thinking is True
    assert req_think.thinking_budget_tokens == 192
    assert req_think.reasoning_effort == "high"

    clock = iter([30.0, 30.1, 30.2, 30.25])
    monkeypatch.setattr(perf_ab.time, "perf_counter", lambda: next(clock))
    chunks = [
        SimpleNamespace(text="", thinking="step 1", generation_tokens=0, prompt_tokens=10, finish_reason=None),
        SimpleNamespace(text="Final answer.", thinking=None, generation_tokens=8, prompt_tokens=10, finish_reason="stop"),
    ]

    class _FakeProvider:
        def create_chat_completion(self, _req):
            yield from chunks

    res = perf_ab._timed(_FakeProvider(), req_think)
    assert res["thinking_chars"] == len("step 1")
    assert res["reply_chars"] == len("Final answer.")
    assert res["finish_reason"] == "stop"
    assert "thinking_chars" not in perf_ab.METRICS
    assert "reply_chars" not in perf_ab.METRICS


@pytest.mark.unit
def test_default_perf_dir_and_progress_line_format():
    inproc = perf_ab._load_inproc()
    assert inproc.DEFAULT_PERF_DIR == perf_ab.REPO / "data" / "perf"

    line = perf_ab._format_progress_line({
        "workload": "followup",
        "rep": 1,
        "warmup": False,
        "ttft_s": 1.25,
        "decode_tps": 84.3,
        "gen_tokens": 256,
        "finish_reason": "stop",
        "spec_tokens_per_round": 2.45,
        "followup_ttft_s": 0.42,
        "followup_decode_tps": 88.1,
    })
    assert "followup:1 " in line
    assert "ttft=1.25s" in line
    assert "decode=84.3tok/s" in line
    assert "finish=stop" in line
    assert "tpr=2.45" in line
    assert "fu=0.42s/88.1tok/s" in line

    warmup_line = perf_ab._format_progress_line({
        "workload": "short",
        "rep": 0,
        "warmup": True,
        "ttft_s": 0.2,
        "decode_tps": 90.0,
        "gen_tokens": 64,
    })
    assert "short:0(warmup)" in warmup_line
