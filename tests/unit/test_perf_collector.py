# tests/unit/test_perf_collector.py
"""Unit tests for PerfCollector aggregation logic."""

import time

import pytest

from heylook_llm.perf_collector import (
    PerfCollector,
    RequestEvent,
    ResourceSnapshot,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(
    timestamp: float | None = None,
    model: str = "test-model",
    success: bool = True,
    total_ms: float = 1000.0,
    model_load_ms: float = 0.0,
    token_generation_ms: float = 950.0,
    prompt_tokens: int = 20,
    completion_tokens: int = 100,
    tokens_per_second: float = 100.0,
    had_images: bool = False,
    was_streaming: bool = True,
) -> RequestEvent:
    return RequestEvent(
        timestamp=timestamp or time.time(),
        model=model,
        success=success,
        total_ms=total_ms,
        model_load_ms=model_load_ms,
        token_generation_ms=token_generation_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_per_second=tokens_per_second,
        had_images=had_images,
        was_streaming=was_streaming,
    )


def _make_snapshot(
    timestamp: float | None = None,
    memory_gb: float = 8.0,
    gpu_percent: float = 0.0,
    tokens_per_second: float = 50.0,
    requests: int = 5,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        timestamp=timestamp or time.time(),
        memory_gb=memory_gb,
        gpu_percent=gpu_percent,
        tokens_per_second=tokens_per_second,
        requests=requests,
    )


# ---------------------------------------------------------------------------
# Tests: PerfCollector recording
# ---------------------------------------------------------------------------

class TestRecording:
    # Recording lands in a bounded ring buffer: past the bound the profile
    # shows only the newest items. Read through build_profile, for request
    # events and resource snapshots alike. Each row: the collector bound, the
    # recorder, make(i), and the profile projection that names which items
    # survived (item i carries i).
    @pytest.mark.parametrize(
        "bounds, recorder, make, project",
        [
            ({"max_events": 3}, "record_request",
             lambda i: _make_event(model=f"m{i}"),
             lambda p: sorted(int(b["model"][1:]) for b in p["bottlenecks"])),
            ({"max_snapshots": 3}, "record_resource_snapshot",
             lambda i: _make_snapshot(requests=i),
             lambda p: [pt["requests"] for pt in p["resource_timeline"]]),
        ],
        ids=["events_keep_the_newest", "snapshots_keep_the_newest"],
    )
    def test_the_profile_shows_only_the_newest(self, bounds, recorder, make, project):
        c = PerfCollector(**bounds)
        for i in range(5):
            getattr(c, recorder)(make(i))
        assert project(c.build_profile("1h")) == [2, 3, 4]


# ---------------------------------------------------------------------------
# Tests: build_profile -- empty state
# ---------------------------------------------------------------------------

class TestBuildProfileEmpty:
    # An empty collector still returns a valid profile. Each row projects the
    # profile and names what the projection must equal.
    @pytest.mark.parametrize(
        "project, expected",
        [
            # every section present and empty; timing_breakdown keeps its 3 rows
            (lambda p: (p["time_range"], len(p["timing_breakdown"]),
                        p["resource_timeline"], p["bottlenecks"], p["trends"]),
             ("1h", 3, [], [], [])),
            # the 3 rows are exactly the three operations
            (lambda p: {item["operation"] for item in p["timing_breakdown"]},
             {"model_load", "token_generation", "other"}),
        ],
        ids=["empty_returns_valid_structure", "empty_timing_breakdown_has_all_operations"],
    )
    def test_empty_profile(self, project, expected):
        assert project(PerfCollector().build_profile("1h")) == expected


# ---------------------------------------------------------------------------
# Tests: build_profile -- timing_breakdown
# ---------------------------------------------------------------------------

class TestTimingBreakdown:
    def test_averages_across_events(self):
        c = PerfCollector()
        c.record_request(_make_event(model_load_ms=10, token_generation_ms=90, total_ms=100))
        c.record_request(_make_event(model_load_ms=20, token_generation_ms=80, total_ms=100))

        profile = c.build_profile("1h")
        breakdown = {item["operation"]: item for item in profile["timing_breakdown"]}

        assert breakdown["model_load"]["avg_time_ms"] == 15.0
        assert breakdown["token_generation"]["avg_time_ms"] == 85.0
        assert breakdown["model_load"]["count"] == 2

    def test_percentages_sum_to_approximately_one(self):
        c = PerfCollector()
        c.record_request(_make_event(model_load_ms=10, token_generation_ms=90, total_ms=100))

        profile = c.build_profile("1h")
        total_pct = sum(item["percentage"] for item in profile["timing_breakdown"])
        assert 0.99 <= total_pct <= 1.01


# ---------------------------------------------------------------------------
# Tests: build_profile -- bottlenecks
# ---------------------------------------------------------------------------

class TestBottlenecks:
    def test_per_model_breakdown(self):
        c = PerfCollector()
        c.record_request(_make_event(model="model-a", total_ms=200))
        c.record_request(_make_event(model="model-a", total_ms=300))
        c.record_request(_make_event(model="model-b", total_ms=100))

        profile = c.build_profile("1h")
        bottlenecks = profile["bottlenecks"]

        assert len(bottlenecks) == 2
        # Sorted by avg_total_ms descending
        assert bottlenecks[0]["model"] == "model-a"
        assert bottlenecks[0]["avg_total_ms"] == 250.0
        assert bottlenecks[0]["request_count"] == 2
        assert bottlenecks[1]["model"] == "model-b"
        assert bottlenecks[1]["request_count"] == 1

    def test_breakdown_fields_present(self):
        c = PerfCollector()
        c.record_request(_make_event(model="m"))

        profile = c.build_profile("1h")
        breakdown = profile["bottlenecks"][0]["breakdown"]
        # Exactly the measured rows: a key here is a promise something fills it.
        assert set(breakdown) == {"queue_wait", "model_load", "token_generation"}


# ---------------------------------------------------------------------------
# Tests: build_profile -- trends
# ---------------------------------------------------------------------------

class TestTrends:
    def test_single_hour_bucket(self):
        c = PerfCollector()
        # Anchor to the middle of the current hour: with live time.time() and
        # a +60s offset, the two events straddled an hour boundary whenever
        # the suite ran in the last minute of an hour -- a real observed
        # 1-in-60 flake (2026-07-06).
        now = (time.time() // 3600) * 3600 + 1800
        c.record_request(_make_event(timestamp=now, total_ms=500, tokens_per_second=80))
        c.record_request(_make_event(timestamp=now + 60, total_ms=600, tokens_per_second=120))

        profile = c.build_profile("1h")
        trends = profile["trends"]

        assert len(trends) == 1
        assert trends[0]["requests"] == 2
        assert trends[0]["response_time_ms"] == 550.0  # (500 + 600) / 2
        assert trends[0]["tokens_per_second"] == 100.0

    def test_error_counting(self):
        c = PerfCollector()
        now = time.time()
        c.record_request(_make_event(timestamp=now, success=True))
        c.record_request(_make_event(timestamp=now, success=False))
        c.record_request(_make_event(timestamp=now, success=False))

        profile = c.build_profile("1h")
        assert profile["trends"][0]["errors"] == 2

    def test_change_between_hours(self):
        c = PerfCollector()
        now = time.time()
        # Two distinct hours
        hour1 = now - 7200  # 2 hours ago
        hour2 = now - 3600  # 1 hour ago
        c.record_request(_make_event(timestamp=hour1, total_ms=100, tokens_per_second=50))
        c.record_request(_make_event(timestamp=hour2, total_ms=200, tokens_per_second=100))

        profile = c.build_profile("24h")
        trends = profile["trends"]

        # Unconditional: an `if len(trends) == 2` guard here let any other
        # bucketing pass having asserted nothing.
        assert len(trends) == 2, trends
        # Second hour should show change relative to first
        assert trends[1]["response_time_change"] == 1.0  # doubled
        assert trends[1]["tps_change"] == 1.0  # doubled


# ---------------------------------------------------------------------------
# Tests: build_profile -- time range filtering
# ---------------------------------------------------------------------------

class TestTimeRangeFiltering:
    # Items older than the window (2h old vs a 1h range) are excluded, for
    # request events and resource snapshots alike. Each row: the recorder,
    # make(timestamp, label), the profile projection, and what it must equal.
    @pytest.mark.parametrize(
        "recorder, make, project, expected",
        [
            ("record_request",
             lambda ts, label: _make_event(timestamp=ts, model=label),
             lambda p: [b["model"] for b in p["bottlenecks"]],
             ["recent"]),
            ("record_resource_snapshot",
             lambda ts, label: _make_snapshot(timestamp=ts),
             lambda p: len(p["resource_timeline"]),
             1),
        ],
        ids=["old_events_excluded", "snapshots_filtered_by_time_range"],
    )
    def test_window_excludes_old_items(self, recorder, make, project, expected):
        c = PerfCollector()
        old = time.time() - 7200  # 2 hours ago
        recent = time.time()
        getattr(c, recorder)(make(old, "old"))
        getattr(c, recorder)(make(recent, "recent"))

        assert project(c.build_profile("1h")) == expected


class TestSpeculativeAndVisionProfileAndObservability:
    def test_profile_aggregates_speculative_vision_cache_and_bottleneck_rates(self):
        from heylook_llm.perf_collector import ChunkTelemetry, message_stats
        from heylook_llm.providers.base import CacheReport, SpecReport

        t = ChunkTelemetry()
        t.prompt_tps = 240.0
        t.generation_tps = 45.0
        t.completion_tokens = 25
        t.cache = CacheReport(
            prompt_tokens=200,
            cached_tokens=150,
            outcome="reused",
            vision_cached_images=2,
            vision_total_images=2,
            vision_feature_hits=1,
            vision_prefix_skipped=1,
        )
        t.spec = SpecReport(
            accepted=12,
            drafted=15,
            emitted=18,
            rounds=5,
            block_size=4,
            round_emitted=17,
            full_rounds=4,
            hit_cap_rounds=3,
            rounds_per_second=12.4,
        )
        stats = message_stats(
            t,
            request_duration_ms=500,
            generation_duration_ms=420,
            thinking_duration_ms=100,
            content_duration_ms=300,
        )
        assert stats["request_duration_ms"] == 500
        assert stats["generation_duration_ms"] == 420
        assert stats["thinking_duration_ms"] == 100
        assert stats["content_duration_ms"] == 300
        assert stats["cache"]["vision_feature_hits"] == 1
        assert stats["cache"]["vision_prefix_skipped"] == 1
        assert stats["speculative"]["rounds"] == 5
        assert stats["speculative"]["block_size"] == 4
        assert stats["speculative"]["tokens_per_round"] == 3.4
        assert stats["speculative"]["rounds_per_second"] == 12.4
        assert stats["speculative"]["hit_cap_rate"] == 0.75

        c = PerfCollector()
        c.record_request(
            RequestEvent(
                timestamp=time.time(),
                model="qwen38",
                success=True,
                total_ms=500.0,
                model_load_ms=0.0,
                token_generation_ms=420.0,
                prompt_tokens=200,
                completion_tokens=25,
                tokens_per_second=45.0,
                had_images=True,
                was_streaming=True,
                prompt_tps=240.0,
                **RequestEvent.report_fields(t),
            )
        )
        profile = c.build_profile("1h")
        assert len(profile["speculative"]) == 1
        spec_row = profile["speculative"][0]
        assert spec_row["model"] == "qwen38"
        assert spec_row["rounds"] == 5
        assert spec_row["block_size"] == 4
        assert spec_row["tokens_per_round"] == 3.4
        assert spec_row["avg_rounds_per_second"] == 12.4
        assert spec_row["hit_cap_rate"] == 0.75

        cache_row = profile["cache"][0]
        assert cache_row["avg_prompt_tps"] == 240.0
        assert cache_row["vision_total_images"] == 2
        assert cache_row["vision_cached_images"] == 2
        assert cache_row["vision_feature_hits"] == 1
        assert cache_row["vision_prefix_skipped"] == 1
        assert cache_row["vision_hit_rate"] == 1.0

        bn_row = profile["bottlenecks"][0]
        assert bn_row["avg_prompt_tps"] == 240.0
        assert bn_row["avg_tokens_per_second"] == 45.0
        assert bn_row["image_requests"] == 1
        assert bn_row["errors"] == 0

    def test_record_request_emits_metrics_jsonl(self, tmp_path):
        import json
        from heylook_llm import observability

        prev_level = observability.current_level()
        prev_dir = observability._log_dir
        try:
            observability.configure("standard", tmp_path)
            c = PerfCollector()
            c.record_request(_make_event(model="m-obs", tokens_per_second=77.5))
            metrics_file = tmp_path / "metrics.jsonl"
            assert metrics_file.is_file()
            rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line]
            assert any(r["type"] == "request_complete" and r["model"] == "m-obs" for r in rows)
        finally:
            observability.configure(prev_level, prev_dir)

    def test_each_window_keeps_what_falls_inside_it(self):
        """What each range the perf page offers means, in hours: an event a
        minute inside the window is shown, one a minute outside is not."""
        hours = {"1h": 1, "6h": 6, "24h": 24, "7d": 7 * 24}
        for time_range, h in hours.items():
            c = PerfCollector()
            edge = time.time() - h * 3600
            c.record_request(_make_event(timestamp=edge + 60, model="inside"))
            c.record_request(_make_event(timestamp=edge - 60, model="outside"))
            models = [b["model"] for b in c.build_profile(time_range)["bottlenecks"]]
            assert models == ["inside"], time_range


# ---------------------------------------------------------------------------
# Tests: resource_timeline format
# ---------------------------------------------------------------------------

class TestResourceTimeline:
    def test_snapshot_format(self):
        c = PerfCollector()
        c.record_resource_snapshot(_make_snapshot(memory_gb=12.5, tokens_per_second=75.3, requests=10))

        profile = c.build_profile("1h")
        timeline = profile["resource_timeline"]
        assert len(timeline) == 1
        point = timeline[0]
        assert "timestamp" in point
        assert point["memory_gb"] == 12.5
        assert point["gpu_percent"] == 0.0
        assert point["tokens_per_second"] == 75.3
        assert point["requests"] == 10
