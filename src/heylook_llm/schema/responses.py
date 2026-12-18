# src/heylook_llm/schema/responses.py
#
# Response models for the new Messages API.
# The response uses typed content blocks instead of a flat choices array.

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from heylook_llm.schema.content_blocks import OutputContentBlock

# The Messages-wire stop vocabulary, defined ONCE: Anthropic's set minus the
# values heylook cannot produce (no tools, no server-side pause).
#
# `error` is deliberately NOT here. v1.79.39 added it on the stated grounds
# that "api.py sets it on the non-streaming failure path", which was not
# true and was repeated into three documents before anyone traced it:
# MessageResponse has exactly one construction site (converters.to_stop_reason
# feeds it) and that function cannot return "error"; the `stop_reason="error"`
# that was found was a JSONL telemetry field on the since-removed OpenAI
# route, not a response. A non-streaming failure RAISES HTTPException, so no
# MessageResponse is built at all. An unreachable enum member is worse than
# no member: an integrator writes and tests a branch the server cannot enter.
StopReason = Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]


class Usage(BaseModel):
    """Token usage statistics, in Anthropic's sense (plan W5).

    ``input_tokens`` is what this request PROCESSED; the part of the prompt
    reused from a previous request is ``cache_read_input_tokens``, so the
    whole prompt is their sum. Null cache_read means the engine reported
    nothing about reuse, never a claimed zero.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: Optional[int] = Field(
        default=None,
        description="Prompt tokens reused from a previous request (not in "
                    "input_tokens). Null when the engine reported no cache count.")
    thinking_tokens: Optional[int] = Field(
        default=None,
        description="Emitted thinking text segments, an approximate split of "
                    "output_tokens, not a token count: tokens that emit no text "
                    "(thinking markers, EOS) are in neither and one segment can "
                    "hold several tokens, so the two need not sum to "
                    "output_tokens. Null when the reply had no thinking.")
    content_tokens: Optional[int] = Field(
        default=None,
        description="Emitted reply text segments; see thinking_tokens.")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CacheInfo(BaseModel):
    """providers.base.CacheReport on the wire."""
    prompt_tokens: int = Field(description="The whole prompt")
    cached_tokens: int = Field(description="Reused from a previous request")
    processed_tokens: int = Field(description="prompt_tokens minus cached_tokens")
    outcome: Literal["reused", "miss", "ineligible"] = Field(
        description="reused: some of the prompt came from cache; miss: reuse "
                    "was possible but nothing matched; ineligible: this "
                    "request could not reuse (reason says why)")
    cause: Optional[str] = Field(
        default=None,
        description="Machine-readable why, when known: cold | new_image_set "
                    "(an MLX miss); cold | no_common_prefix | "
                    "probable_template_diverged | probable_budget_skipped | "
                    "probable_evicted (gguf). probable_* is inferred by heylook, "
                    "not reported by the engine")
    reason: Optional[str] = Field(default=None, description="Why, as a sentence, when known")
    vision_cached_images: Optional[int] = Field(
        default=None,
        description="Number of request images that skipped the vision tower via per-image feature cache or restored KV prefix",
    )
    vision_total_images: Optional[int] = Field(
        default=None,
        description="Total images in this request when per-image vision caching ran",
    )
    vision_feature_hits: Optional[int] = Field(
        default=None,
        description="Request images served from the in-memory per-image VisionFeatureCache",
    )
    vision_prefix_skipped: Optional[int] = Field(
        default=None,
        description="Request images skipped because a restored KV prefix already covered their positions",
    )


class SpeculativeInfo(BaseModel):
    """providers.base.SpecReport on the wire. The two rates are different
    quantities and are never merged."""
    drafted: Optional[int] = Field(default=None, description="Tokens the drafter proposed")
    accepted: int = Field(description="Drafted tokens accepted")
    emitted: Optional[int] = Field(default=None, description="Tokens produced while drafting")
    acceptance_rate: Optional[float] = Field(default=None, description="accepted / drafted")
    draft_share: Optional[float] = Field(default=None, description="accepted / emitted")
    rounds: Optional[int] = Field(default=None, description="Speculative verification rounds executed")
    block_size: Optional[int] = Field(default=None, description="Runtime draft block size (1 bonus + drafted tokens per round)")
    tokens_per_round: Optional[float] = Field(default=None, description="Average tokens committed per speculative round")
    rounds_per_second: Optional[float] = Field(default=None, description="Speculative verification rounds per second")
    hit_cap_rate: Optional[float] = Field(default=None, description="Fraction of full-width rounds that accepted every drafted token")


DraftBlockedReason = Literal[
    "layer_contrast",
    "loop_contrast",
    "logits_processor",
    "max_context",
    "pipeline_parallel",
]


class DecodingInfo(BaseModel):
    """providers.base.DecodingReport on the wire: active decoding modifiers
    and whether a loaded drafter was skipped for this request."""
    layer_contrast: Optional[float] = Field(
        default=None, description="Active DoLa layer-contrast strength for this request"
    )
    layer_contrast_ref_layer: Optional[int] = Field(
        default=None, description="0-based premature layer index contrasted by DoLa"
    )
    loop_contrast: Optional[float] = Field(
        default=None, description="Active LoopCD loop-contrast strength for this request"
    )
    draft_blocked: Optional[DraftBlockedReason] = Field(
        default=None,
        description="Why a loaded speculative drafter was skipped on this request",
    )
    thinking_loop_guard: Optional[str] = Field(
        default=None,
        description="Active online `<think>` loop-breaker mode (`standard` | `strict`) for this request",
    )
    thinking_loop_broken_at: Optional[int] = Field(
        default=None,
        description="1-based thinking token count where the loop-breaker forced the thinking block closed",
    )


class SamplingDropInfo(BaseModel):
    """One non-fatal cascade drop (a stored default skipped for this request)."""
    key: str = Field(description="Sampler field name that was not applied")
    source: str = Field(description="Cascade layer that supplied the dropped value")
    reason: str = Field(description="Why the stored value was skipped")


class SamplingInfo(BaseModel):
    """providers.base.SamplingReport on the wire: effective sampling receipt."""
    values: Dict[str, Any] = Field(description="Effective sampler values used for this request")
    sources: Dict[str, str] = Field(
        description="Winning cascade layer per key ('default' | 'vendor' | 'model' | 'request')"
    )
    dropped: Optional[List[SamplingDropInfo]] = Field(
        default=None,
        description="Non-fatal cascade drops (stored defaults skipped for this turn)",
    )


class PerformanceInfo(BaseModel):
    """Generation performance metrics.

    Returned UNCONDITIONALLY in both modes (no request flag gates it). The
    OpenAI chat route, removed in v1.79.66, had a different model gated on a
    flag, and an earlier version of this docstring described that one here --
    the mechanism-that-does-not-exist defect the schema-parity test was
    repaired for. Referenced only by MessageResponse, MessageStopEvent and
    converters.from_openai_response_dict.

    ONE CONTRACT, as of v1.79.58:

        Every field, when present, is a real measurement of exactly the thing
        its name says. Absent means this mode or engine could not measure it.

    That replaced a per-field asymmetry table, and the table is the thing worth
    remembering. Four field names here did not denote a single measurement --
    ``total_duration_ms`` had two origins, ``generation_tps`` was a real
    measurement in one mode and a wall-clock fallback in the other,
    ``prompt_tps`` shipped an unmeasured 0.0 as if measured, ``queue_wait_ms``
    hid a measured zero as absence. Every one was documented rather than
    fixed, and documentation cannot help a client holding a number it cannot
    identify. Renaming and filtering at the single builder removes the
    question instead of answering it.

    ``perf_collector.build_performance`` is the ONE place this is spelled, for
    both modes and both routes on the Messages grammar. Do not restate its
    per-field reasoning here: a second copy in a docstring is how the passage
    that stood here came to describe a contract two releases dead, twice over
    (once by going stale, once by a repair that replaced it with a flat claim
    of symmetry that was equally false).

    One structural fact that belongs with the type: a single emit site is what
    makes DECLARED-BUT-NEVER-EMITTED checkable. v1.79.55 filtered emitted down
    to declared and was blind to the reverse -- which is exactly what
    ``peak_memory_gb`` was until .50 and the two rates were until .54. With one
    builder the two sets can be compared in both directions, and
    ``tests/unit/test_message_stop_payload.py`` does.
    """
    # OPTIONAL, not required (v1.79.54). They were declared required while the
    # STREAMING payload never sent them, so a client generated from
    # /openapi.json got two required fields that mode could not satisfy. Both
    # paths emit them now, but a run that produced no tokens has no rate to
    # report, and a required field the server sometimes cannot fill is a lie
    # in the other direction.
    prompt_tps: Optional[float] = Field(default=None, description="Prompt processing tokens per second")
    generation_tps: Optional[float] = Field(default=None, description="Generation tokens per second")
    peak_memory_gb: Optional[float] = Field(default=None, description="Peak memory usage in GB")
    thinking_duration_ms: Optional[int] = Field(
        default=None, description="Time spent in thinking phase"
    )
    content_duration_ms: Optional[int] = Field(
        default=None, description="Time spent generating content"
    )
    # RETIRED total_duration_ms (v1.79.58). "Total" is an origin-relative
    # name and it had two origins: request arrival non-streaming, stream start
    # streaming -- so the same work reported tens of seconds in one mode and a
    # few in the other, and nothing on the wire said which you held. Replaced
    # by two names that each denote one span rather than aliased to one of
    # them: two spellings for one value is the defect class v1.79.48 cited
    # when it MOVED the load route instead of aliasing it.
    # (The removed OpenAI wire had its own timing model with a total_duration_ms;
    # nothing here aliases that either.)
    request_duration_ms: Optional[int] = Field(
        default=None,
        description=(
            "Wall time from request arrival to completion, INCLUDING FIFO "
            "queue wait and any model load. User-perceived latency."
        ),
    )
    generation_duration_ms: Optional[int] = Field(
        default=None,
        description=(
            "Wall time spent generating, EXCLUDING queue wait and model load. "
            "The denominator to use for throughput."
        ),
    )
    # DECLARED as of v1.79.54. The streaming payload has always merged these
    # in, and the model did not declare them -- so a client generated
    # from the schema had no field for them and dropped them off every
    # message_stop, silently. Declaring them is also what lets the
    # NON-streaming builder carry them, which closes the other half: they were
    # absent there by omission, not by design.
    queue_wait_ms: Optional[float] = Field(
        default=None, description="Time spent waiting in the FIFO generation queue"
    )
    cache: Optional[CacheInfo] = Field(
        default=None, description="What this request reused of its prompt (plan W5)")
    speculative: Optional[SpeculativeInfo] = Field(
        default=None, description="Speculative decoding for this request, when a drafter ran")
    decoding: Optional[DecodingInfo] = Field(
        default=None, description="Active decoding modifiers and draft-skip status for this request")
    sampling: Optional[SamplingInfo] = Field(
        default=None, description="Effective sampler values, cascade layer sources, and non-fatal drops")


class MessageResponse(BaseModel):
    """Response from POST /v1/messages (non-streaming).

    Content is a list of typed blocks. A simple text response is
    [TextBlock(text="...")]. A thinking model might return
    [ThinkingBlock(text="..."), TextBlock(text="...")].
    """
    id: str = Field(..., description="Unique message ID, prefixed 'msg_'")
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    model: str
    content: List[OutputContentBlock]
    # Anthropic's vocabulary, not OpenAI's. This read "stop"|"length"|"error"
    # until v1.79.39 -- the provider's OpenAI finish_reason passed through
    # unchanged onto an otherwise Anthropic-shaped response, so a client
    # written against the Messages API saw a value its spec does not define.
    # Map through STOP_REASON_FROM_FINISH_REASON (converters.py) rather than
    # assigning a provider value here.
    stop_reason: StopReason = "end_turn"
    stop_sequence: Optional[str] = Field(
        default=None,
        description="The request's stop sequence that ended the reply, when "
                    "stop_reason is stop_sequence; null otherwise.")
    usage: Usage
    performance: Optional[PerformanceInfo] = None
    metadata: Optional[Dict[str, str]] = Field(
        default=None, description="Echoed from request metadata"
    )
