# src/heylook_llm/schema/messages.py
#
# Message types and the core MessageCreateRequest model.
# Inspired by Anthropic Messages API with extensions for heylookitsanllm
# features (thinking).

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from heylook_llm.config import SEED_MAX, ThinkingDepth, ThinkingLoopGuard
from heylook_llm.stop_sequences import MAX_STOP_SEQUENCE_CHARS, MAX_STOP_SEQUENCES
from heylook_llm.schema.content_blocks import (
    InputContentBlock,
    SystemContentBlock,
    TextBlock,
)


class Message(BaseModel):
    """A single message in a conversation.

    Content can be a plain string (convenience) or a list of typed content
    blocks (for multimodal messages with images).
    """
    role: Literal["user", "assistant"]
    content: Union[str, List[InputContentBlock]]

    def text_content(self) -> str:
        """Extract plain text from content, regardless of format."""
        if isinstance(self.content, str):
            return self.content
        return " ".join(
            block.text for block in self.content
            if isinstance(block, TextBlock)
        )


class ThinkingConfig(BaseModel):
    """Anthropic's ``thinking`` object, with heylook extensions: all fields are
    optional. An absent ``type`` keeps the model's own thinking default (or
    implicitly enables thinking when ``prefix`` is provided); an absent
    ``budget_tokens`` inherits any model default (else uncapped), and
    ``budget_tokens: 0`` explicitly uncaps; ``prefix`` pre-injects text inside
    the opening thinking/thought block so generation begins mid-thought."""
    type: Optional[Literal["enabled", "disabled"]] = None
    budget_tokens: Optional[int] = Field(default=None, ge=0)
    prefix: Optional[str] = Field(
        default=None,
        max_length=4096,
        description=(
            "Optional text pre-injected inside the model's opening thinking/"
            "thought block so generation starts mid-thought (e.g. steering "
            "concise formatting or suppressing safety/meta preamble). "
            "Incompatible with `type='disabled'` or trailing assistant "
            "continuations."
        ),
    )

    @model_validator(mode="after")
    def _validate_prefix(self):
        if self.prefix is not None and not self.prefix.strip():
            self.prefix = None
        if self.prefix is not None and self.type == "disabled":
            raise ValueError("`thinking.prefix` cannot be combined with `thinking.type='disabled'`")
        return self


class ToolDefinition(BaseModel):
    """Anthropic-style function tool declaration."""
    name: str = Field(..., min_length=1, max_length=128)
    description: Optional[str] = Field(default=None)
    input_schema: Dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        description="JSON Schema describing the tool's input object.",
    )


class ToolChoice(BaseModel):
    """Anthropic-style tool_choice policy."""
    type: Literal["auto", "any", "none", "tool"]
    name: Optional[str] = Field(default=None, description="Tool name when type='tool'")
    disable_parallel_tool_use: Optional[bool] = Field(default=None)

    @model_validator(mode="after")
    def _require_name_for_tool(self):
        if self.type == "tool" and not self.name:
            raise ValueError('tool_choice type "tool" requires `name`')
        return self


class MessageCreateRequest(BaseModel):
    """Request body for POST /v1/messages.

    Differences from the current ChatRequest (OpenAI format):
    - system is a top-level parameter, not in the messages array
    - content uses typed blocks instead of OpenAI's content_parts
    - thinking may be a bool as well as Anthropic's object form
    - no batch-processing or image-resize params: Messages clients resize
      before sending (the server-side resize left with the OpenAI chat
      route in v1.79.66)
    """
    model: Optional[str] = Field(
        default=None,
        description="Model ID. Required in practice: a request naming no model is a 400 listing the ids.",
    )
    messages: List[Message]
    system: Optional[Union[str, List[SystemContentBlock]]] = Field(
        default=None,
        description=(
            "System prompt: plain string, or a list of text and image blocks "
            "(preserving block order). Image blocks require a model advertising "
            "`system_media` in `capabilities` / `engine.vision.supports_system_media`."
        ),
    )
    stop_sequences: Optional[List[Annotated[str, StringConstraints(
        min_length=1, max_length=MAX_STOP_SEQUENCE_CHARS)]]] = Field(
        default=None, max_length=MAX_STOP_SEQUENCES,
        description=(
            "Strings that end the reply when it produces one: the reply is cut "
            "before the match, stop_reason is stop_sequence and stop_sequence "
            "names it. Matched on the reply text only, never on thinking, and "
            "the same way on every engine (heylook_llm/stop_sequences.py)."))
    # Tri-state like every other knob (deliberately unlike Anthropic's
    # required max_tokens): absent = the server-side sampler cascade's
    # default. A hard 1024 default here overrode the cascade for every
    # client that simply omitted the field -- the exact knob-loss Phase 3b
    # migration guards against.
    max_tokens: Optional[int] = Field(default=None, gt=0)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_n_sigma: Optional[float] = Field(
        default=None, ge=-1.0, le=10.0,
        description="Logit-space outlier cutoff dropping finite logits below max - n * std (<= 0.0 = off).",
    )
    xtc_probability: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Exclude Top Choices anti-cliche strength (0.0 = off). Deterministic expectation-averaged SS_XTC on MLX (reply-only, lossless drafting); coin-flip XTC on GGUF.",
    )
    xtc_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Minimum probability required for tokens to qualify for XTC suppression (> 0.5 is a no-op; default 0.10).",
    )
    repetition_penalty: Optional[float] = Field(default=None, ge=0.1, le=2.0)
    repetition_context_size: Optional[int] = Field(default=None, ge=1)
    presence_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    layer_contrast: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Layer Contrastive Decoding (DoLa) strength (0 = off) for non-looped MLX "
                    "transformer models carrying the `layer_contrast` capability. Bypasses "
                    "`<think>...</think>` reasoning spans (`0.0` passthrough) when thinking is "
                    "enabled and contrasts the final layer against an upper-middle premature "
                    "layer on visible output tokens; disables speculative drafting while active. "
                    "A non-zero value on an unsupported model returns 400.",
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=SEED_MAX,
        description="Sampling seed, `0` to `4294967294`. The same value means the same thing on "
                    "MLX and gguf (llama-server reserves `4294967295` for a random seed).",
    )
    stream: bool = False
    # No stream_options (removed 2026-09-25): include_usage was copied onto
    # the provider request and read by nothing, and a stream always carries
    # usage in message_delta. A client that still sends it gets exactly
    # that, so it is ignored rather than refused.

    # Thinking: heylook's bool, or Anthropic's object form, which also carries
    # the hard budget (plan W7). Both mean the same switch; the converter
    # flattens them onto ChatRequest.enable_thinking / thinking_budget_tokens.
    thinking: Optional[Union[bool, ThinkingConfig]] = Field(
        default=None,
        description="Thinking on or off: a bool, or Anthropic's "
                    '{"type": "enabled"|"disabled", "budget_tokens": N}. '
                    "budget_tokens is an engine-enforced thinking cap on "
                    "models with the thinking_budget capability (on MLX, "
                    "budgets >= 32 close gracefully on a natural line break or "
                    "sentence boundary in the final 15% of the budget and fall "
                    "back to a hard close one token past the budget, as mlx-vlm "
                    "does); "
                    "a 400 on an MLX harmony model (gpt-oss), whose thinking "
                    "cannot be forced shut; elsewhere it caps nothing (no "
                    "thinking format, thinking off, or a gguf template "
                    "llama-server finds no end tag in). "
                    "Absent = the model's default.")
    # Same type as ChatRequest.reasoning_effort -- shared alias, so the two
    # schemas cannot drift into accepting different values.
    reasoning_effort: Optional[ThinkingDepth] = Field(
        default=None,
        description="Thinking depth, in the model's own template spelling: "
                    "one of `engine.thinking.depth.values` (or an alias) on "
                    "/v1/models. Sent as the template's own depth variable. "
                    "A value the model does not offer is a 400. Absent = the "
                    "template's own default.",
    )
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description="Whether multi-turn chat templates replay prior assistant "
                    "thinking/reasoning blocks. Absent = the model/template default.",
    )
    thinking_loop_guard: Optional[ThinkingLoopGuard] = Field(
        default=None,
        description="Online repeating-loop breaker inside `<think>` blocks "
                    "(`off` | `standard` | `strict`, MLX-only). Requires the "
                    "`thinking_loop_guard` capability; active values on gguf or "
                    "unsupported models return 400.",
    )

    # NO `include_performance` here, deliberately (removed v1.79.49). This wire
    # returns telemetry UNCONDITIONALLY in both modes -- streaming emits
    # `message_stop.performance`, non-streaming carries a `performance` object
    # -- so the flag controlled nothing on the surface that declared it. Gating
    # only the non-streaming half would have split the two modes against each
    # other, and gating both would break v3's status lines, which read
    # message_stop.performance on every generation. (The OpenAI chat route,
    # which honoured such a flag, was removed in v1.79.66.)

    # Tool calling (Anthropic Messages shape, engine-neutral across MLX + GGUF)
    tools: Optional[List[ToolDefinition]] = Field(
        default=None,
        description="Function tools the model may invoke. Requires a model with the `tools` capability.",
    )
    tool_choice: Optional[ToolChoice] = Field(
        default=None,
        description="How the model should choose among declared tools: auto, any, none, or a named tool.",
    )

    # Per-request prompt/prefix-cache toggle
    cache_prompt: Optional[bool] = Field(
        default=None,
        description=(
            "Per-request prompt/prefix-cache toggle. `false` forces a cold prefill: "
            "on MLX it skips `PrefixCacheStore` lookup/touch/store and `VisionFeatureCache` "
            "and leaves cached entries alone; on GGUF it forwards `cache_prompt: false` to "
            "`llama-server`, which still takes the single slot, replaces the live prompt, "
            "and can discard a saved one. `true` or omitted uses normal caching."
        ),
    )

    # Metadata passthrough
    metadata: Optional[Dict[str, str]] = Field(
        default=None, description="Arbitrary metadata passed through to the response"
    )

    @model_validator(mode="before")
    @classmethod
    def reject_retired_request_fields(cls, data):
        """Refuse fields that were REMOVED, rather than dropping them silently.

        This has to live HERE, on the wire model, not on the internal
        ChatRequest. `/v1/messages` is the only inference route left (the
        OpenAI-compatible one went in v1.79.66) and it binds this model;
        nothing binds ChatRequest as a request body any more, and converters
        build it from explicit kwargs. A guard over there cannot see a client.
        Pydantic's default `extra` policy is *ignore*, so without this a client
        asking for a removed feature gets a normal 200 and no hint -- exactly
        the "answered as though it had not asked" outcome the guard exists to
        prevent. Found by review 2026-09-06, after v1.79.74 put it on the
        wrong model and a test that built ChatRequest directly went green.
        """
        return _reject_retired_fields_payload(data)

    @field_validator("messages")
    @classmethod
    def validate_messages_not_empty(cls, v: List[Message]) -> List[Message]:
        if not v:
            raise ValueError("Messages list cannot be empty")
        return v


def _reject_retired_fields_payload(data: Any) -> Any:
    """Refuse removed or misspelled wire fields loudly (422) instead of letting
    pydantic's default extra='ignore' drop them silently."""
    if not isinstance(data, dict):
        return data
    gone = [k for k in ("logprobs", "top_logprobs") if k in data]
    if gone:
        raise ValueError(
            f"{', '.join(gone)} is no longer supported: logprobs were removed "
            "with the token explorer (the only surface that read them) and the "
            "heylook_logprobs SSE extension is gone with them"
        )
    if data.get("show_special_tokens"):
        raise ValueError(
            "show_special_tokens=true is no longer supported: it was a "
            "per-BROWSER display pref that decided what the conversation "
            "store PERSISTED, so the same conversation continued from two "
            "devices accumulated rows of two kinds with nothing recording "
            "which was which. Declared specials are now always stripped, so "
            "sending false (or omitting it) is what this server does. See "
            "docs/project/TODO.md for the design a correct version would take"
        )
    renamed = {
        "enable_thinking": "thinking",
        "max_new_tokens": "max_tokens",
        "system_prompt": "system",
    }
    misspelt = [(k, v) for k, v in renamed.items() if k in data]
    if misspelt:
        raise ValueError(
            "; ".join(
                f"`{k}` is not a field on this API -- send `{v}` instead "
                f"(`{k}` is the internal/config spelling, and pydantic would "
                f"otherwise DROP it silently and answer with the default)"
                for k, v in misspelt
            )
        )
    if "chat_template_kwargs" in data:
        raise ValueError(
            "`chat_template_kwargs` is not a field on this API -- send "
            "`thinking` (bool) and/or `reasoning_effort` as top-level fields "
            "instead (pydantic would otherwise DROP it silently and answer "
            "with the default)")
    if "preset" in data or "preset_id" in data or "sampler" in data:
        raise ValueError(
            "named sampler bundles were removed in v2.0.30 and /v1/messages "
            "is stateless -- send the sampler fields themselves (temperature, "
            "top_p, ...), or resolve stored /v1/presets via POST /v1/presets/resolve"
        )
    if "vision_tokens" in data:
        raise ValueError(
            "vision_tokens was removed in v2.0.64 (it was measured to do "
            "nothing on Qwen-family MLX models): cap image cost by the "
            "pixels you send, and ask POST /v1/models/{id}/image-plan what "
            "an image of a given size costs this model"
        )
    if "steering" in data:
        raise ValueError(
            "LLM activation `steering` was removed in v2.0.403: use samplers "
            "(temperature, min_p, presence_penalty), `layer_contrast`, or "
            "`thinking.budget_tokens` instead. TTS `prosody` steering on "
            "/v1/audio/speech is unaffected."
        )
    if "loop_contrast" in data:
        raise ValueError(
            "`loop_contrast` (LoopCD for looped transformers) was retired in "
            "v2.0.551 because no native MLX model family uses looped passes: "
            "use `layer_contrast` (DoLa) on supported MLX models instead."
        )
    if "response_format" in data:
        raise ValueError(
            "grammar-constrained `response_format` was removed from /v1/messages "
            "in v2.0.469: specify output structure in `system` (or a composable "
            "text `addon` preset) or use Anthropic `tools` instead. "
            "Audio encoding `response_format` on /v1/audio/speech is unaffected."
        )
    return data


class CacheWarmRequest(BaseModel):
    """Request body for POST /v1/cache/warm (prefill-only prefix cache warm)."""

    @model_validator(mode="before")
    @classmethod
    def _reject_retired_fields(cls, data: Any) -> Any:
        return _reject_retired_fields_payload(data)

    model: Optional[str] = Field(
        default=None,
        description="Model ID to warm. Required.",
    )
    messages: List[Message] = Field(
        default_factory=list,
        description=(
            "Conversation turns to warm. May be empty (`[]`) when `system` is "
            "provided to warm `[system + system_media]` once before turn 1."
        ),
    )
    system: Optional[Union[str, List[SystemContentBlock]]] = Field(
        default=None,
        description="System prompt (plain string or text/image content blocks).",
    )
    thinking: Optional[Union[bool, ThinkingConfig]] = Field(
        default=None,
        description=(
            "Thinking switch matching the subsequent `/v1/messages` request. "
            "`thinking.prefix` returns HTTP 400 with `open_final_user_turn=true` "
            "or unless `messages` ends with a `user` turn (so also for `messages: []`)."
        ),
    )
    reasoning_effort: Optional[ThinkingDepth] = Field(
        default=None,
        description="Thinking depth matching the subsequent `/v1/messages` request.",
    )
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description="Prior-thinking replay flag matching the subsequent `/v1/messages` request.",
    )
    tools: Optional[List[ToolDefinition]] = Field(
        default=None,
        description="Tool declarations matching the subsequent `/v1/messages` request.",
    )
    background: bool = Field(
        default=False,
        description=(
            "Run only when nothing else wants the model: never loads a model, never "
            "queues, and stops as soon as a real request (or a newer background warm) "
            "arrives, keeping what it finished. Answers `skipped` when it did not run."
        ),
    )
    tool_choice: Optional[ToolChoice] = Field(
        default=None,
        description="Tool choice policy matching the subsequent `/v1/messages` request.",
    )
    open_final_user_turn: bool = Field(
        default=False,
        description=(
            "Leave the trailing `user` message open (omitting its turn closer "
            "and generation prompt) so recurrent/DeltaNet caches checkpoint "
            "right after user media or prefix text."
        ),
    )


class CacheWarmResponse(BaseModel):
    """Response body for POST /v1/cache/warm."""

    status: Literal["warmed", "aborted", "skipped"] = Field(
        description="Whether prefill completed (`warmed`), was stopped partway (`aborted`, "
                    "keeping what it finished), or a background warm did not run (`skipped`)."
    )
    reason: Optional[Literal["not_loaded", "unsupported", "busy", "nothing_to_warm"]] = Field(
        default=None, description="Why a background warm was `skipped`."
    )
    model: str = Field(description="Model ID warmed.")
    request_id: str = Field(description="Tracked request ID (same as `X-Request-ID`).")
    prompt_tokens: int = Field(default=0, description="Total tokens in the warmed prefix.")
    cached_tokens: int = Field(default=0, description="Tokens already resident before this warm call.")
    processed_tokens: int = Field(default=0, description="New tokens prefilled by this call.")
    outcome: str = Field(default="cold", description="Cache outcome before this warm call (`reused`, `miss`, `cold`).")
    vision_cached_images: Optional[int] = Field(
        default=None, description="Images whose ViT features were reused or skipped."
    )
    vision_total_images: Optional[int] = Field(
        default=None, description="Total images in the warmed prompt."
    )
    elapsed_ms: float = Field(default=0.0, description="Wall-clock warm duration in milliseconds.")
    open_final_user_turn: bool = Field(
        default=False, description="Whether the final user turn was left open."
    )


class BranchArmParams(BaseModel):
    """Per-branch post-prefill sampler overrides for ``POST /v1/messages/branches``."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: Optional[int] = Field(default=None, gt=0)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_n_sigma: Optional[float] = Field(default=None, ge=-1.0, le=10.0)
    xtc_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    xtc_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=0.1, le=2.0)
    repetition_context_size: Optional[int] = Field(default=None, ge=1)
    presence_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    seed: Optional[int] = Field(default=None, ge=0, le=SEED_MAX)
    stop_sequences: Optional[
        List[Annotated[str, StringConstraints(min_length=1, max_length=MAX_STOP_SEQUENCE_CHARS)]]
    ] = Field(default=None, max_length=MAX_STOP_SEQUENCES)


class MessageBranchesCreateRequest(MessageCreateRequest):
    """Request body for ``POST /v1/messages/branches`` (2..8 shared-prefix arms)."""

    branches: List[BranchArmParams] = Field(
        ...,
        min_length=2,
        max_length=8,
        description="Per-arm post-prefill sampler overrides sharing one prefill.",
    )


class MessageBranchesResponse(BaseModel):
    """Non-streaming response body for ``POST /v1/messages/branches``."""

    id: str
    type: Literal["message_branches"] = "message_branches"
    model: str
    branches: List[Dict[str, Any]]
    usage: Dict[str, Any]
    performance: Dict[str, Any]
