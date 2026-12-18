# src/heylook_llm/perf_collector.py
"""In-memory performance metrics collector.

Stores completed request events in a bounded ring buffer and serves
aggregated profiles to the frontend Performance applet via
GET /v1/performance/profile/{time_range}.
"""

import threading
import time
from collections import deque
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass(slots=True)
class RequestEvent:
    """One completed request's timing breakdown (~200 bytes)."""

    timestamp: float  # time.time() at completion
    model: str
    success: bool
    total_ms: float
    # get_provider() time when it loaded something (>= 100 ms), else 0.
    # This used to sit beside a `queue_ms` that was the SAME number unrounded,
    # an `image_processing_ms` every caller set to 0.0, and a `first_token_ms`
    # that non-streaming set to 0.0 -- three profile rows that could only
    # ever read as equal-to-model_load, zero, and a mean dragged to zero.
    # Deleted 2026-09-22 rather than backfilled: a row nothing measures is a
    # number that lies.
    model_load_ms: float
    token_generation_ms: float  # generation loop time
    prompt_tokens: int
    completion_tokens: int
    tokens_per_second: float
    had_images: bool
    was_streaming: bool
    # Time blocked in the FIFO generation queue waiting for an in-flight
    # generation to finish (distinct from model_load_ms, which is
    # get_provider time). Defaulted for back-compat with older event records.
    queue_wait_ms: float = 0.0
    # mlx-lm's own prefill rate, measured tightly around the prefill loop
    # (chunk.prompt_tps). Defaulted for back-compat with older event records.
    prompt_tps: float = 0.0
    # The request's cache and spec-decode reports (plan W5), flattened to
    # primitives (test_request_event_dataclass_has_only_primitive_fields);
    # empty/zero = not reported. Built by report_fields, never by hand. The
    # draft pair this replaced meant accepted/drafted on gguf and
    # accepted/emitted on MLX under one name; the three counts stay apart.
    cache_outcome: str = ""
    cache_cause: str = ""
    cache_prompt_tokens: int = 0
    cache_cached_tokens: int = 0
    vision_cached_images: int = 0
    vision_total_images: int = 0
    vision_feature_hits: int = 0
    vision_prefix_skipped: int = 0
    spec_accepted: int = 0
    spec_drafted: int = 0
    spec_emitted: int = 0
    spec_rounds: int = 0
    spec_block_size: int = 0
    spec_round_emitted: int = 0
    spec_full_rounds: int = 0
    spec_hit_cap_rounds: int = 0
    spec_rounds_per_second: float = 0.0

    @staticmethod
    def report_fields(telemetry: "ChunkTelemetry") -> dict:
        """The report fields above, from a request's telemetry."""
        out: dict = {}
        cache, spec = telemetry.cache, telemetry.spec
        if cache is not None:
            out.update(
                cache_outcome=cache.outcome,
                cache_cause=cache.cause or "",
                cache_prompt_tokens=cache.prompt_tokens,
                cache_cached_tokens=cache.cached_tokens,
                vision_cached_images=int(cache.vision_cached_images or 0),
                vision_total_images=int(cache.vision_total_images or 0),
                vision_feature_hits=int(cache.vision_feature_hits or 0),
                vision_prefix_skipped=int(cache.vision_prefix_skipped or 0),
            )
        if spec is not None:
            out.update(
                spec_accepted=spec.accepted,
                spec_drafted=spec.drafted or 0,
                spec_emitted=spec.emitted or 0,
                spec_rounds=int(spec.rounds or 0),
                spec_block_size=int(spec.block_size or 0),
                spec_round_emitted=int(spec.round_emitted or 0),
                spec_full_rounds=int(spec.full_rounds or 0),
                spec_hit_cap_rounds=int(spec.hit_cap_rounds or 0),
                spec_rounds_per_second=float(spec.rounds_per_second or 0.0),
            )
        return out


@dataclass(slots=True)
class ChunkTelemetry:
    """Accumulates mlx-lm per-chunk telemetry in one place.

    Chunks are non-slotted GenerationResponse attr-bags; every API consume
    loop (api.py / messages_api.py, streaming and non-streaming) needs the
    same scrape. One ``absorb(chunk)`` per chunk replaces four hand-copied
    getattr blocks -- a new telemetry field is added HERE once, not at four
    call sites that would otherwise drift apart.
    """

    prompt_tokens: int = 0  # the WHOLE prompt, on every engine
    completion_tokens: int = 0
    peak_memory_gb: float = 0.0  # monotonic max across chunks
    queue_wait_ms: float = 0.0  # FIFO generation-queue wait
    prompt_tps: float = 0.0  # mlx-lm's own prefill rate
    generation_tps: float = 0.0  # mlx-lm's own decode rate
    finish_reason: Optional[str] = None  # "stop" | "length" | None (mlx-lm's)
    cache: Any = None  # providers.base.CacheReport, latest not-None (plan W5)
    spec: Any = None  # providers.base.SpecReport, latest not-None (running totals)
    decoding: Any = None  # providers.base.DecodingReport, latest not-None
    sampling: Any = None  # providers.base.SamplingReport, latest not-None

    def absorb(self, chunk) -> None:
        # GenerationChunk carries EVERY field on EVERY chunk (slotted, with
        # zero defaults) -- the old "getattr keeps the last value when the
        # attr is absent" trick no longer protects first-chunk-only snapshots
        # (the cache report / queue_wait_ms) or rate fields a
        # sparse chunk (vision first token) legitimately lacks. So: latch on
        # truthy, never overwrite with a default. Counts are monotonic from
        # the engine, rates are per-chunk refinements -- truthy-latch matches
        # both.
        self.prompt_tokens = getattr(chunk, "prompt_tokens", 0) or self.prompt_tokens
        self.completion_tokens = getattr(chunk, "generation_tokens", 0) or self.completion_tokens
        self.peak_memory_gb = max(self.peak_memory_gb, getattr(chunk, "peak_memory", 0.0) or 0.0)
        self.queue_wait_ms = getattr(chunk, "queue_wait_ms", 0.0) or self.queue_wait_ms
        self.prompt_tps = getattr(chunk, "prompt_tps", 0.0) or self.prompt_tps
        self.generation_tps = getattr(chunk, "generation_tps", 0.0) or self.generation_tps
        cache = getattr(chunk, "cache", None)
        if cache is not None:
            self.cache = cache
        spec = getattr(chunk, "spec", None)
        if spec is not None:
            self.spec = spec
        decoding = getattr(chunk, "decoding", None)
        if decoding is not None:
            self.decoding = decoding
        sampling = getattr(chunk, "sampling", None)
        if sampling is not None:
            self.sampling = sampling
        # arrives on the FINAL chunk only -- a later chunk without one must
        # not erase it, so this latches rather than overwrites
        self.finish_reason = getattr(chunk, "finish_reason", None) or self.finish_reason


def _weighted(events, part, whole) -> Optional[float]:
    """sum(part) / sum(whole) over the events with a nonzero whole, or None
    when none has one (not reported is not zero)."""
    counted = [e for e in events if whole(e)]
    total = sum(whole(e) for e in counted)
    return round(sum(part(e) for e in counted) / total, 3) if total else None


def usage_counts(prompt_tokens: int, cache) -> tuple[int, Optional[int]]:
    """``(input_tokens, cache_read_input_tokens)`` in Anthropic's sense
    (plan W5, owner decision): input is what was PROCESSED, cache_read what
    was reused. ``cache`` is the request's CacheReport, or None when the
    engine reported none -- then input is the whole prompt and cache_read is
    null (unknown, never a claimed zero). The one place both wires, streaming
    and not, take these numbers from."""
    if cache is None:
        return prompt_tokens, None
    return cache.processed_tokens, cache.cached_tokens


def build_performance(
    telemetry: "ChunkTelemetry",
    *,
    request_duration_ms: Optional[int] = None,
    generation_duration_ms: Optional[int] = None,
    thinking_duration_ms: Optional[int] = None,
    content_duration_ms: Optional[int] = None,
) -> dict:
    """The Messages-wire ``performance`` object, built in ONE place.

    THE CONTRACT THIS ENFORCES, which is the whole point:

        Every field, when present, is a real measurement of exactly the thing
        its name says. Absent means this mode or engine could not measure it.

    Before v1.79.58 there were TWO builders -- the non-streaming dict in
    ``messages_api`` and ``message_stop_event``'s -- that had to agree by
    hand, and did not, in four separate ways that a schema cannot express:
    ``total_duration_ms`` timed from request arrival in one and from stream
    start in the other; ``generation_tps`` the engine's number in one and a
    wall-clock fallback in the other; ``prompt_tps`` null-coalesced in one and
    raw in the other; ``queue_wait_ms`` dropping a measured zero in both. Each
    was a field name that did not denote a single measurement, so a client
    holding a number could not tell which one it had.

    WHY THE ABSENT-VS-ZERO RULE IS PER FIELD RATHER THAN GLOBAL.
    ``ChunkTelemetry`` latches on truthy and cannot distinguish "the engine
    reported 0.0" from "the engine never reported" -- that is deliberate (it
    protects first-chunk-only snapshots and sparse vision chunks) and is not
    changed here. So the rule keys on whether a run can ever PRODUCE a
    genuine zero for the quantity:

    * durations: yes, a span can really be zero, and the caller passes an
      explicit ``int`` or ``None``, so absence is the caller's own statement
      that the span was not measurable.
    * everything read off ``telemetry`` -- both rates, ``peak_memory_gb``,
      and ``queue_wait_ms``: no. Zero there only ever
      means "never reported", so it is spelled as absence.

    ``queue_wait_ms`` IS IN THE SECOND GROUP, AND v1.79.58 BRIEFLY PUT IT IN
    THE FIRST ON A PREMISE THAT WAS FALSE (fixed v1.79.59). The reasoning was
    "a request that waited no time really did wait zero, so dropping the zero
    hides a measurement on an idle server". Measured, which is what settled
    it: ``mlx_provider`` computes the wait as an elapsed
    ``time.perf_counter()`` difference, so an IDLE gate yields a tiny NONZERO
    float -- live runs on an idle server reported 0.0044, 0.0037 and 0.0024 ms,
    never 0.0. The measurement that change claimed to rescue does not exist.
    What DOES emit exactly 0.0 is the unmeasured set, and only it: a run
    that yields no chunk loses the tag entirely because it rides the first
    one. (Until 2026-09-24 the gguf provider never assigned the field either,
    though it has taken this same gate since v1.79.60, so a gguf request that
    really waited seconds read 0.0 and its generation span kept the wait.) So
    the old spelling was correct: absent means unmeasured, and publishing the
    zero would publish a non-answer as an answer.
    It also kept the two wires agreeing: ``api.py`` gates the same quantity on
    ``> 0`` for the OpenAI wire and was never changed.

    NO SYNTHESIS. ``generation_tps`` carries the engine's own measurement or
    nothing at all; it does not fall back to ``headline_tps``. A derived
    stand-in and a measurement under one field name is the ambiguity this
    function exists to remove -- ``headline_tps`` stays for the internal perf
    records, where a best-effort number is the right answer and its provenance
    is not on a wire.

    Filtering to ``PerformanceInfo``'s declared fields (v1.79.55) lives here
    now, because this is the single emit site -- which is also what makes the
    OTHER direction checkable for the first time: a field declared and emitted
    by nothing was invisible while there were two builders, and that was the
    v1.79.50 and .54 bug.
    """
    from heylook_llm.schema.responses import PerformanceInfo

    perf: dict = {}
    # THE GENERATION SPAN IS NETTED OF QUEUE WAIT HERE, ONCE (v1.79.59).
    # Both callers time it from before the generator is first advanced, and
    # `MLXProvider.create_chat_completion` IS A GENERATOR FUNCTION -- calling it
    # runs no body, so `_gen_gate.acquire()` happens on that first `next()`,
    # inside the caller's consume loop. The raw span therefore CONTAINS the
    # FIFO wait, which is exactly what this field's description promises to
    # exclude: two concurrent non-streaming requests, the second waiting 30s
    # and generating for 5, reported 35000 as the throughput denominator and a
    # client dividing by it got a seventh of the true rate. That is the defect
    # v1.79.58 set out to remove, reproduced inside the field built to remove
    # it. Netted centrally rather than at each caller because a span whose
    # meaning depends on which call site produced it is the whole thing this
    # function exists to end. Clamped at 0.
    if generation_duration_ms is not None and telemetry.queue_wait_ms:
        generation_duration_ms = max(
            0, generation_duration_ms - int(telemetry.queue_wait_ms))

    # Zero is a real answer for these.
    for key, value in (
        ("request_duration_ms", request_duration_ms),
        ("generation_duration_ms", generation_duration_ms),
        ("thinking_duration_ms", thinking_duration_ms),
        ("content_duration_ms", content_duration_ms),
    ):
        if value is not None:
            perf[key] = value
    # Zero here only ever means "never reported" -- see the docstring.
    if telemetry.queue_wait_ms:
        perf["queue_wait_ms"] = telemetry.queue_wait_ms
    if telemetry.prompt_tps:
        perf["prompt_tps"] = telemetry.prompt_tps
    if telemetry.generation_tps:
        perf["generation_tps"] = telemetry.generation_tps
    if telemetry.peak_memory_gb:
        perf["peak_memory_gb"] = telemetry.peak_memory_gb
    if telemetry.cache is not None:
        perf["cache"] = telemetry.cache.to_wire()
    if telemetry.spec is not None:
        perf["speculative"] = telemetry.spec.to_wire()
    if telemetry.decoding is not None and telemetry.decoding.has_any:
        perf["decoding"] = telemetry.decoding.to_wire()
    if telemetry.sampling is not None:
        perf["sampling"] = telemetry.sampling.to_wire()

    declared = set(PerformanceInfo.model_fields)
    undeclared = set(perf) - declared
    if undeclared:
        # Degrade, never raise (owner call, v1.79.55): this runs at the end of
        # a possibly long, expensive generation, and killing the terminal
        # event would leave a client holding the whole answer and waiting for
        # a stream that never closes. Ordinary logging, which reaches the
        # console regardless of observability_level.
        logging.error(
            "[PERF] dropped undeclared performance field(s) %s -- add them to "
            "PerformanceInfo (schema/responses.py) or stop sending them; a "
            "client generated from /openapi.json has no field for them and "
            "would drop them silently",
            ", ".join(sorted(undeclared)),
        )
        perf = {k: v for k, v in perf.items() if k in declared}
    return perf


def message_stats(
    telemetry: "ChunkTelemetry",
    *,
    request_duration_ms: Optional[int] = None,
    generation_duration_ms: Optional[int] = None,
    thinking_duration_ms: Optional[int] = None,
    content_duration_ms: Optional[int] = None,
) -> dict:
    """What the store keeps per assistant message (plan W5, db.message_stats):
    heylook_saved.timing's own fields plus the output count, content-free --
    counts, rates and enum tokens. The cache report's ``reason`` sentence is
    the one prose field and is dropped; its ``cause`` token says the same."""
    stats = build_performance(
        telemetry,
        request_duration_ms=request_duration_ms,
        generation_duration_ms=generation_duration_ms,
        thinking_duration_ms=thinking_duration_ms,
        content_duration_ms=content_duration_ms,
    )
    if isinstance(stats.get("cache"), dict):
        stats["cache"] = {k: v for k, v in stats["cache"].items() if k != "reason"}
    if telemetry.completion_tokens:
        stats["output_tokens"] = telemetry.completion_tokens
    return stats


def headline_tps(
    native_tps: float,
    tokens: int,
    elapsed_s: float,
    queue_wait_ms: float = 0.0,
) -> float:
    """Headline generation tok/s: prefer the engine's own measurement.

    mlx-lm computes generation_tps tightly around the decode loop -- wall-clock
    division at the API layer bakes in prefill, FIFO queue wait, and SSE
    delivery overhead (the 2026-07-06 measurement audit). When no native
    number is available, the fallback at least excludes queue wait so
    admission pressure can't masquerade as model slowness.
    """
    if native_tps > 0:
        return native_tps
    gen_s = elapsed_s - queue_wait_ms / 1000.0
    return tokens / gen_s if gen_s > 0 and tokens > 0 else 0.0


@dataclass(slots=True)
class ResourceSnapshot:
    """Periodic system resource sample (~48 bytes)."""

    timestamp: float
    memory_gb: float
    gpu_percent: float  # 0.0 on Apple Silicon (no discrete GPU)
    tokens_per_second: float  # rolling avg from recent events
    requests: int  # requests in this interval


@dataclass(slots=True)
class AudioEvent:
    """One completed STT or TTS request's timing & memory breakdown.

    Stored in a dedicated ring buffer rather than ``RequestEvent`` so audio
    requests never drag LLM ``tokens_per_second`` trends toward zero.
    """

    timestamp: float
    kind: str  # "stt" | "tts"
    model: str
    success: bool
    latency_ms: float
    ttfa_ms: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float = 0.0
    memory_mb: float = 0.0
    was_streaming: bool = False


# ---------------------------------------------------------------------------
# Time-range helpers
# ---------------------------------------------------------------------------

_TIME_RANGE_SECONDS = {
    "1h": 3600,
    "6h": 6 * 3600,
    "24h": 24 * 3600,
    "7d": 7 * 24 * 3600,
}

VALID_TIME_RANGES = frozenset(_TIME_RANGE_SECONDS)


def _parse_time_range(time_range: str) -> int:
    """Return seconds for a time_range string, default 3600."""
    return _TIME_RANGE_SECONDS.get(time_range, 3600)


# ---------------------------------------------------------------------------
# PerfCollector
# ---------------------------------------------------------------------------

class PerfCollector:
    """Thread-safe ring-buffer collector with profile aggregation.

    Memory budget:
      - _events: 10 000 RequestEvent  ~2 MB
      - _resource_snapshots: 10 080 ResourceSnapshot  ~500 KB
    """

    def __init__(
        self,
        max_events: int = 10_000,
        max_snapshots: int = 10_080,
        max_audio_events: int = 10_000,
    ):
        self._events: deque[RequestEvent] = deque(maxlen=max_events)
        self._resource_snapshots: deque[ResourceSnapshot] = deque(maxlen=max_snapshots)
        self._audio_events: deque[AudioEvent] = deque(maxlen=max_audio_events)
        self._lock = threading.Lock()

    # -- Recording ----------------------------------------------------------

    def record_request(self, event: RequestEvent) -> None:
        """Append a completed-request event. O(1). Also emits metrics-tier JSONL when enabled."""
        with self._lock:
            self._events.append(event)
        try:
            from heylook_llm import observability

            fields: dict[str, Any] = {
                "model": event.model,
                "success": event.success,
                "total_ms": round(event.total_ms, 1),
                "model_load_ms": round(event.model_load_ms, 1),
                "token_generation_ms": round(event.token_generation_ms, 1),
                "queue_wait_ms": round(event.queue_wait_ms, 1),
                "prompt_tokens": event.prompt_tokens,
                "completion_tokens": event.completion_tokens,
                "prompt_tps": round(event.prompt_tps, 2),
                "tokens_per_second": round(event.tokens_per_second, 2),
                "had_images": event.had_images,
                "was_streaming": event.was_streaming,
            }
            if event.cache_outcome:
                fields["cache_outcome"] = event.cache_outcome
                if event.cache_cause:
                    fields["cache_cause"] = event.cache_cause
                fields["cache_prompt_tokens"] = event.cache_prompt_tokens
                fields["cache_cached_tokens"] = event.cache_cached_tokens
            if event.vision_total_images > 0:
                fields["vision_total_images"] = event.vision_total_images
                fields["vision_cached_images"] = event.vision_cached_images
                fields["vision_feature_hits"] = event.vision_feature_hits
                fields["vision_prefix_skipped"] = event.vision_prefix_skipped
            if event.spec_drafted > 0 or event.spec_rounds > 0:
                fields["spec_accepted"] = event.spec_accepted
                fields["spec_drafted"] = event.spec_drafted
                fields["spec_emitted"] = event.spec_emitted
                fields["spec_rounds"] = event.spec_rounds
                if event.spec_block_size:
                    fields["spec_block_size"] = event.spec_block_size
                if event.spec_rounds_per_second > 0:
                    fields["spec_rounds_per_second"] = round(event.spec_rounds_per_second, 2)
            observability.record_event(
                "request_complete",
                tier="metrics",
                min_level="standard",
                fields=fields,
            )
        except Exception:
            pass

    def record_audio_event(self, event: AudioEvent) -> None:
        """Append a completed STT/TTS request event. O(1)."""
        with self._lock:
            self._audio_events.append(event)

    def record_resource_snapshot(self, snapshot: ResourceSnapshot) -> None:
        """Append a periodic resource snapshot. O(1)."""
        with self._lock:
            self._resource_snapshots.append(snapshot)

    def recent_events(self, since_ts: float) -> list[RequestEvent]:
        """Thread-safe snapshot of request events at or after ``since_ts``."""
        with self._lock:
            return [e for e in self._events if e.timestamp >= since_ts]

    # -- Aggregation --------------------------------------------------------

    def build_profile(self, time_range: str) -> dict:
        """Build a frontend-compatible performance profile.

        Returns the PerformanceProfile dict shape consumed by the v3
        performance page (frontend/applets/perf/index.js).
        """
        window_seconds = _parse_time_range(time_range)
        cutoff = time.time() - window_seconds

        with self._lock:
            events = [e for e in self._events if e.timestamp >= cutoff]
            snapshots = [s for s in self._resource_snapshots if s.timestamp >= cutoff]
            audio_events = [e for e in self._audio_events if e.timestamp >= cutoff]

        return {
            "time_range": time_range,
            "timing_breakdown": self._timing_breakdown(events),
            "resource_timeline": self._resource_timeline(snapshots),
            "bottlenecks": self._bottlenecks(events),
            "trends": self._trends(events),
            "cache": self._cache_by_model(events),
            "speculative": self._speculative_by_model(events),
            "audio": self._audio_summary(audio_events),
        }

    # -- Private aggregation helpers ----------------------------------------

    @staticmethod
    def _timing_breakdown(events: list[RequestEvent]) -> list[dict]:
        """Per-operation average times + percentage of total."""
        if not events:
            ops = ["model_load", "token_generation", "other"]
            return [{"operation": op, "avg_time_ms": 0, "count": 0, "percentage": 0.0} for op in ops]

        n = len(events)
        sums = {
            "model_load": sum(e.model_load_ms for e in events),
            "token_generation": sum(e.token_generation_ms for e in events),
        }
        total_accounted = sum(sums.values())
        total_all = sum(e.total_ms for e in events)
        sums["other"] = max(0.0, total_all - total_accounted)

        grand_total = total_all if total_all > 0 else 1.0  # avoid division by zero
        return [
            {
                "operation": op,
                "avg_time_ms": round(ms / n, 1),
                "count": n,
                "percentage": round(ms / grand_total, 4),
            }
            for op, ms in sums.items()
        ]

    @staticmethod
    def _resource_timeline(snapshots: list[ResourceSnapshot]) -> list[dict]:
        """Convert snapshots to frontend ResourceTimepoint format."""
        return [
            {
                "timestamp": datetime.fromtimestamp(s.timestamp, tz=timezone.utc).isoformat(),
                "memory_gb": round(s.memory_gb, 2),
                "gpu_percent": round(s.gpu_percent, 1),
                "tokens_per_second": round(s.tokens_per_second, 1),
                "requests": s.requests,
            }
            for s in snapshots
        ]

    @staticmethod
    def _bottlenecks(events: list[RequestEvent]) -> list[dict]:
        """Per-model breakdown sorted by avg_total_ms descending."""
        if not events:
            return []

        by_model: dict[str, list[RequestEvent]] = {}
        for e in events:
            by_model.setdefault(e.model, []).append(e)

        result = []
        for model_id, model_events in by_model.items():
            n = len(model_events)
            ok = [e for e in model_events if e.success]
            ptps_vals = [e.prompt_tps for e in ok if e.prompt_tps > 0]
            gtps_vals = [e.tokens_per_second for e in ok if e.tokens_per_second > 0]
            result.append({
                "model": model_id,
                "avg_total_ms": round(sum(e.total_ms for e in model_events) / n, 1),
                "breakdown": {
                    "queue_wait": round(sum(e.queue_wait_ms for e in model_events) / n, 1),
                    "model_load": round(sum(e.model_load_ms for e in model_events) / n, 1),
                    "token_generation": round(sum(e.token_generation_ms for e in model_events) / n, 1),
                },
                "request_count": n,
                "errors": n - len(ok),
                "image_requests": sum(1 for e in model_events if e.had_images),
                "avg_prompt_tps": round(sum(ptps_vals) / len(ptps_vals), 1) if ptps_vals else None,
                "avg_tokens_per_second": round(sum(gtps_vals) / len(gtps_vals), 1) if gtps_vals else None,
            })

        result.sort(key=lambda b: b["avg_total_ms"], reverse=True)
        return result

    @staticmethod
    def _cache_by_model(events: list[RequestEvent]) -> list[dict]:
        """Per model, what its requests in the range reused (plan W5): the
        token-weighted share, vision reuse breakdown, prefill rate, and how
        many requests had each outcome and each cause."""
        by_model: dict[str, list[RequestEvent]] = {}
        for e in events:
            if e.success and e.cache_outcome:
                by_model.setdefault(e.model, []).append(e)
        result = []
        for model_id, reports in by_model.items():
            prompt = sum(r.cache_prompt_tokens for r in reports)
            cached = sum(r.cache_cached_tokens for r in reports)
            vis_total = sum(r.vision_total_images for r in reports)
            vis_cached = sum(r.vision_cached_images for r in reports)
            vis_feat = sum(r.vision_feature_hits for r in reports)
            vis_prefix = sum(r.vision_prefix_skipped for r in reports)
            ptps_vals = [r.prompt_tps for r in reports if r.prompt_tps > 0]
            outcomes: dict[str, int] = {}
            causes: dict[str, int] = {}
            for r in reports:
                outcomes[r.cache_outcome] = outcomes.get(r.cache_outcome, 0) + 1
                if r.cache_cause:
                    causes[r.cache_cause] = causes.get(r.cache_cause, 0) + 1
            result.append({
                "model": model_id,
                "requests": len(reports),
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "cache_share": round(cached / prompt, 3) if prompt else None,
                "avg_prompt_tps": round(sum(ptps_vals) / len(ptps_vals), 1) if ptps_vals else None,
                "vision_total_images": vis_total,
                "vision_cached_images": vis_cached,
                "vision_feature_hits": vis_feat,
                "vision_prefix_skipped": vis_prefix,
                "vision_hit_rate": round(vis_cached / vis_total, 3) if vis_total else None,
                "outcomes": outcomes,
                "causes": causes,
            })
        result.sort(key=lambda r: r["prompt_tokens"], reverse=True)
        return result

    @staticmethod
    def _speculative_by_model(events: list[RequestEvent]) -> list[dict]:
        """Per-model speculative decoding rollups over successful drafting requests."""
        by_model: dict[str, list[RequestEvent]] = {}
        for e in events:
            if e.success and (e.spec_drafted > 0 or e.spec_rounds > 0 or e.spec_emitted > 0):
                by_model.setdefault(e.model, []).append(e)
        result = []
        for model_id, reports in by_model.items():
            drafted = sum(r.spec_drafted for r in reports)
            accepted = sum(r.spec_accepted for r in reports)
            emitted = sum(r.spec_emitted for r in reports)
            rounds = sum(r.spec_rounds for r in reports)
            round_emitted = sum(r.spec_round_emitted for r in reports)
            full_rounds = sum(r.spec_full_rounds for r in reports)
            hit_cap_rounds = sum(r.spec_hit_cap_rounds for r in reports)
            rps_vals = [r.spec_rounds_per_second for r in reports if r.spec_rounds_per_second > 0]
            block_sizes = [r.spec_block_size for r in reports if r.spec_block_size > 0]
            tpr: Optional[float] = None
            if rounds > 0:
                tpr = round(
                    (round_emitted / rounds)
                    if round_emitted > 0
                    else ((accepted + rounds) / rounds),
                    3,
                )
            result.append({
                "model": model_id,
                "requests": len(reports),
                "rounds": rounds,
                "block_size": block_sizes[-1] if block_sizes else None,
                "drafted": drafted,
                "accepted": accepted,
                "emitted": emitted,
                "acceptance_rate": round(accepted / drafted, 3) if drafted else None,
                "draft_share": round(accepted / emitted, 3) if emitted else None,
                "tokens_per_round": tpr,
                "avg_rounds_per_second": round(sum(rps_vals) / len(rps_vals), 2) if rps_vals else None,
                "hit_cap_rate": round(hit_cap_rounds / full_rounds, 3) if full_rounds else None,
            })
        result.sort(key=lambda r: r["emitted"] or r["drafted"], reverse=True)
        return result

    @staticmethod
    def _trends(events: list[RequestEvent]) -> list[dict]:
        """Per-hour buckets with response time, TPS, request/error counts, and deltas.

        Averages are success-only: failed/503 events carry 0.0 tok/s and
        near-zero total_ms, so mixing them in silently drags the trend lines
        toward zero. They still count in requests/errors.
        """
        if not events:
            return []

        # Bucket by hour
        buckets: dict[str, list[RequestEvent]] = {}
        for e in events:
            hour_key = datetime.fromtimestamp(
                e.timestamp, tz=timezone.utc
            ).strftime("%Y-%m-%dT%H:00:00+00:00")
            buckets.setdefault(hour_key, []).append(e)

        sorted_hours = sorted(buckets.keys())
        result = []
        prev_rt: Optional[float] = None
        prev_tps: Optional[float] = None

        for hour in sorted_hours:
            hour_events = buckets[hour]
            n = len(hour_events)
            successes = [e for e in hour_events if e.success]
            n_ok = len(successes)
            avg_rt = sum(e.total_ms for e in successes) / n_ok if n_ok else 0.0
            avg_tps = sum(e.tokens_per_second for e in successes) / n_ok if n_ok else 0.0
            errors = n - n_ok

            rt_change = 0.0
            if prev_rt is not None and prev_rt > 0:
                rt_change = round((avg_rt - prev_rt) / prev_rt, 4)

            tps_change = 0.0
            if prev_tps is not None and prev_tps > 0:
                tps_change = round((avg_tps - prev_tps) / prev_tps, 4)

            # Token-weighted over the hour, and None (never 0) when no
            # request reported the quantity: "nothing drafted" and "nothing
            # reused" are not "everything rejected" / "nothing matched".
            cache_share = _weighted(successes, lambda e: e.cache_cached_tokens,
                                    lambda e: e.cache_prompt_tokens)
            draft_acceptance = _weighted(successes, lambda e: e.spec_accepted,
                                         lambda e: e.spec_drafted)
            draft_share = _weighted(successes, lambda e: e.spec_accepted,
                                    lambda e: e.spec_emitted)

            result.append({
                "hour": hour,
                "response_time_ms": round(avg_rt, 1),
                "tokens_per_second": round(avg_tps, 1),
                "requests": n,
                "errors": errors,
                "response_time_change": rt_change,
                "tps_change": tps_change,
                "cache_share": cache_share,
                "draft_acceptance": draft_acceptance,
                "draft_share": draft_share,
            })

            prev_rt = avg_rt
            prev_tps = avg_tps

        return result

    @staticmethod
    def _audio_summary(events: list[AudioEvent]) -> dict:
        """Aggregate STT and TTS timing, RTF, and worker memory."""
        stt_all = [e for e in events if e.kind == "stt"]
        tts_all = [e for e in events if e.kind == "tts"]

        def _agg_stt(items: list[AudioEvent]) -> dict:
            ok = [e for e in items if e.success]
            n_ok = len(ok)
            mems = [e.memory_mb for e in ok if e.memory_mb > 0]
            return {
                "requests": len(items),
                "errors": len(items) - n_ok,
                "avg_latency_ms": round(sum(e.latency_ms for e in ok) / n_ok, 1) if n_ok else None,
                "avg_rtf": round(sum(e.rtf for e in ok) / n_ok, 4) if n_ok else None,
                "peak_memory_mb": round(max(mems), 1) if mems else None,
            }

        def _agg_tts(items: list[AudioEvent]) -> dict:
            ok = [e for e in items if e.success]
            n_ok = len(ok)
            ttfas = [e.ttfa_ms for e in ok if e.ttfa_ms > 0]
            mems = [e.memory_mb for e in ok if e.memory_mb > 0]
            return {
                "requests": len(items),
                "errors": len(items) - n_ok,
                "avg_ttfa_ms": round(sum(ttfas) / len(ttfas), 1) if ttfas else None,
                "avg_latency_ms": round(sum(e.latency_ms for e in ok) / n_ok, 1) if n_ok else None,
                "avg_rtf": round(sum(e.rtf for e in ok) / n_ok, 4) if n_ok else None,
                "peak_memory_mb": round(max(mems), 1) if mems else None,
            }

        return {
            "stt": _agg_stt(stt_all),
            "tts": _agg_tts(tts_all),
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_collector: Optional[PerfCollector] = None
_collector_lock = threading.Lock()


def get_perf_collector() -> PerfCollector:
    """Get or create the module-level PerfCollector singleton."""
    global _collector
    if _collector is None:
        with _collector_lock:
            if _collector is None:
                _collector = PerfCollector()
    return _collector
