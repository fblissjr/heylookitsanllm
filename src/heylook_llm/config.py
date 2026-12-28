# src/heylook_llm/config.py
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

# Default API port. 8000 is the OpenAI-compatible-server convention
# (uvicorn/FastAPI/vLLM), chosen for familiarity over uniqueness -- it CAN
# collide with other dev servers on the same box (`--port` is the escape).
# Still deliberately NOT 8080: that is llama-server's own default, and
# llama.cpp-ecosystem clients (including its web UI) probe localhost:8080
# with GET /props. One source of truth for server.py argparse,
# service_manager install defaults, and the OpenAPI servers entry.
DEFAULT_PORT = 8000
from typing import Annotated, Any, ClassVar, List, Literal, Optional, Union, Dict

class ImageUrl(BaseModel):
    url: str
    # This picture's own vision-token budget (ImageBlock.max_tokens).
    max_tokens: Optional[int] = Field(default=None, ge=16, le=16384)

class TextContentPart(BaseModel):
    type: Literal["text"]
    text: str

class ImageContentPart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrl

class InputAudio(BaseModel):
    """OpenAI-wire audio payload. ``data`` is RAW base64 (no data: URI --
    llama-server rejects data URIs for audio); ``url`` is the llama-server
    extension for remote audio; exactly one of the two is required.
    ``format`` is advisory only (codecs are sniffed: WAV/MP3/FLAC)."""
    data: Optional[str] = None
    url: Optional[str] = None
    format: Optional[str] = None  # "wav" | "mp3" | ...

    @model_validator(mode='after')
    def require_data_or_url(self):
        if bool(self.data) == bool(self.url):
            raise ValueError("input_audio requires exactly one of 'data' (raw base64) or 'url'")
        return self

class AudioContentPart(BaseModel):
    """Audio input block (plan Phase 7d). Served ONLY by provider="gguf"
    (llama-server); the MLX provider rejects audio with a 400 -- its audio
    towers are skipped at load."""
    type: Literal["input_audio"]
    input_audio: InputAudio

class InputVideo(BaseModel):
    """Internal video payload carrying either zero-MP4 frame data URIs,
    raw base64 video bytes, or a video URL/data URI, plus optional fps."""
    frames: Optional[List[str]] = Field(default=None)
    data: Optional[str] = Field(default=None)
    url: Optional[str] = Field(default=None)
    media_type: Optional[str] = Field(default=None)
    fps: Optional[float] = Field(default=None, gt=0.0, le=60.0)

    @model_validator(mode="after")
    def require_one_source(self):
        n = int(bool(self.frames)) + int(bool(self.data)) + int(bool(self.url))
        if n != 1:
            raise ValueError("input_video requires exactly one of 'frames', 'data', or 'url'")
        return self

class VideoContentPart(BaseModel):
    """Video input block (Phase 4). Served by video-capable MLX VLMs
    (capabilities includes 'video'); non-video MLX and GGUF models refuse with 400."""
    type: Literal["input_video"]
    input_video: InputVideo

ContentPart = Union[TextContentPart, ImageContentPart, AudioContentPart, VideoContentPart]

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Union[str, List[ContentPart]]
    thinking: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None

# One seed range for both engines. llama-server reads `seed` as uint32 and
# treats 0xFFFFFFFF (LLAMA_DEFAULT_SEED) as "pick a random seed"; MLX takes
# uint64. Below that sentinel a seed means the same thing on both.
SEED_MAX = 0xFFFFFFFE

# Thinking depth on the wire: a bounded word, not a list of levels (plan W2,
# owner rule: no hardcoded levels). What a model accepts is its template's
# own list (thinking_controls.detect), checked in the sampler cascade. The
# bound only keeps the value a word; declared ONCE so the request and the
# model-config schemas cannot drift apart.
ThinkingDepth = Annotated[str, StringConstraints(min_length=1, max_length=32,
                                                 pattern=r"^[A-Za-z0-9_-]+$")]
ThinkingLoopGuard = Literal["off", "standard", "strict"]


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Scales raw logits before truncation (0.0 = deterministic greedy).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "temperature", "depends_on": None,
            "help": {
                "summary": "Scales randomness before truncation (0 = deterministic greedy).",
                "when_to_use": "0-0.2 for OCR, JSON, and code; 1.0-1.35 for fiction paired with min_p.",
                "watch_out": "Raising past 1.1 without min_p or top_n_sigma causes tail gibberish.",
                "sweet_spot": {"code": "0.0-0.2", "general": "0.6-1.0", "creative": "1.0-1.35"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    top_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Nucleus sampling mass cutoff after temperature scaling (1.0 = off).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "top_p", "depends_on": None,
            "help": {
                "summary": "Keeps the top tokens summing to p probability mass.",
                "when_to_use": "0.90-0.95 for general or code; set to 1.0 when using min_p alone.",
                "watch_out": "Low top_p flattens creative tone even at high temperature.",
                "sweet_spot": {"code": "0.85-0.95", "general": "0.95", "creative": "0.98-1.0"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    top_k: Optional[int] = Field(
        default=None, ge=0,
        description="Hard rank cap on surviving candidate tokens (0 = off).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "top_k", "depends_on": None,
            "help": {
                "summary": "Hard cap on how many top candidate tokens can be sampled (0 = off).",
                "when_to_use": "20 for tight code/extraction; 0 to let min_p breathe on creative prose.",
                "watch_out": "Many vendor configs ship top_k: 20, which clips candidates before min_p can widen.",
                "sweet_spot": {"code": "20-40", "general": "0 or vendor", "creative": "0"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    min_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Adaptive cutoff relative to the top token's probability (0.0 = off).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "min_p", "depends_on": None,
            "help": {
                "summary": "Adaptive cutoff relative to the top token's confidence.",
                "when_to_use": "0.04-0.07 (with top_p: 1.0, top_k: 0) as the primary coherence guard at temp >= 1.0.",
                "watch_out": "A small top_k (like 20) clips candidates before min_p can widen.",
                "sweet_spot": {"code": "0.0", "general": "0.0-0.05", "creative": "0.04-0.08"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    top_n_sigma: Optional[float] = Field(
        default=None, ge=-1.0, le=10.0,
        description="Logit-space outlier cutoff dropping finite logits below max - n * std (<= 0.0 = off).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "top_n_sigma", "depends_on": None,
            "help": {
                "summary": "Drops outlier tail logits more than n standard deviations below the top logit.",
                "when_to_use": "1.8-2.2 to stabilize high temperature (1.15+) or 4-bit models without distorting confident picks.",
                "watch_out": "Values below 1.2 make prose overly safe; <= 0 disables it.",
                "sweet_spot": {"code": "0.0", "general": "2.0-2.5", "creative": "1.8-2.5"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    xtc_probability: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Exclude Top Choices anti-cliche strength (0.0 = off). Deterministic expectation-averaged SS_XTC on MLX (reply-only, lossless drafting); coin-flip XTC on GGUF.",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "xtc_probability", "depends_on": None,
            "help": {
                "summary": "Softly downweights the most predictable phrasing choices to cut AI cliches.",
                "when_to_use": "0.5-0.7 (threshold 0.10) for fresh creative voice at full speculative speed.",
                "watch_out": "Keep off (0.0) for code, math, OCR, and strict JSON.",
                "sweet_spot": {"code": "0.0", "general": "0.0", "creative": "0.5-0.7"},
                "badges": ["drafting_lossless", "cache_preserved", "reply_only", "mlx_det_gguf_coin"],
            },
        }},
    )
    xtc_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Minimum probability required for tokens to qualify for XTC suppression (> 0.5 is a no-op; default 0.10).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "xtc_threshold", "depends_on": {"xtc_probability": ">0"},
            "help": {
                "summary": "Probability threshold above which tokens compete as predictable XTC targets.",
                "when_to_use": "0.08-0.12 alongside xtc_probability 0.5-0.7.",
                "watch_out": "Values above 0.5 are a mathematical no-op because at most one token can exceed 0.5.",
                "sweet_spot": {"code": "0.10", "general": "0.10", "creative": "0.08-0.12"},
                "badges": ["drafting_lossless", "cache_preserved", "reply_only", "mlx_det_gguf_coin"],
            },
        }},
    )
    repetition_penalty: Optional[float] = Field(
        default=None, ge=0.1, le=2.0,
        description="Multiplicative penalty on recently seen tokens (1.0 = off).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "repetition_penalty", "depends_on": None,
            "help": {
                "summary": "Multiplicative penalty on recently repeated tokens (1.0 = off).",
                "when_to_use": "Leave at 1.0 for chat, code, and thinking; prefer presence_penalty or XTC instead.",
                "watch_out": "Values above 1.05 corrupt Markdown, JSON, and closing thinking tags. On GGUF, it scans the prompt tail too.",
                "sweet_spot": {"code": "1.0", "general": "1.0", "creative": "1.0"},
                "badges": ["drafting_verify_hook", "cache_preserved", "gguf_prompt_tail"],
            },
        }},
    )
    repetition_context_size: Optional[int] = Field(
        default=None, ge=1,
        description="Token lookback window for repetition and presence penalties.",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "repetition_context_size", "depends_on": None,
            "help": {
                "summary": "How many recent tokens the repetition and presence penalties inspect.",
                "when_to_use": "64-128 for normal prose; up to 256 for long-form anti-echo.",
                "watch_out": "Large windows penalize character names and recurring terminology. On GGUF, it scans the prompt tail too.",
                "sweet_spot": {"code": "64", "general": "64", "creative": "64-256"},
                "badges": ["drafting_verify_hook", "cache_preserved", "gguf_prompt_tail"],
            },
        }},
    )
    max_tokens: Optional[int] = Field(
        default=None, gt=0,
        description="Maximum generated tokens for the turn, including thinking tokens.",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "max_tokens", "depends_on": None,
            "help": {
                "summary": "Maximum tokens generated this turn, including thinking tokens.",
                "when_to_use": "Set well above thinking_budget_tokens so answers are not cut off mid-thought.",
                "watch_out": "Short caps truncate thinking turns before the visible reply begins.",
                "sweet_spot": {"code": "task-sized", "general": "16384", "creative": "2048-16384"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    stream: bool = False
    seed: Optional[int] = Field(
        default=None, ge=0, le=SEED_MAX,
        description="Fixed sampling seed (0 to 4294967294) for deterministic replay.",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "seed", "depends_on": None, "request_only": True,
            "help": {
                "summary": "Fixes the random seed for repeatable sampling and A/B comparisons.",
                "when_to_use": "Leave blank normally; set an integer when comparing prompt or preset tweaks.",
                "watch_out": "MoE tie-breaks can still shift slightly across changed prefill chunk sizes.",
                "sweet_spot": {"code": "unset", "general": "unset", "creative": "unset / A-B int"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    # The batch-processing knobs (processing_mode & co.) and the server-side
    # image-resize knobs (resize_max & co.) left with the OpenAI chat route
    # (v1.79.66): nothing that remains read them, and /v1/messages has no
    # resize by design -- clients downscale before sending.

    # Thinking mode control (Qwen3 models)
    enable_thinking: Optional[bool] = Field(
        default=None,
        description="Enable thinking mode for Qwen3 models",
        json_schema_extra={"sampler": {
            "capability": "thinking", "providers": None, "wire_target": "thinking.type", "depends_on": None,
            "help": {
                "summary": "Toggles internal reasoning blocks before the visible reply.",
                "when_to_use": "Off for fast prose, extraction, and strict JSON; on for multi-step reasoning or plotting.",
                "watch_out": "Active reasoning consumes max_tokens and adds latency before the first reply token.",
                "sweet_spot": {"code": "true / false (OCR)", "general": "model default", "creative": "false / capped"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    # Depth of thinking: a chat-template variable like enable_thinking, not a
    # sampler knob. The value is the model's own spelling
    # (thinking_controls.detect, plan W2) and is sent under the template's
    # own variable name; the cascade refuses one the model does not offer.
    reasoning_effort: Optional[ThinkingDepth] = Field(
        default=None,
        description="Thinking depth, in the model's own template spelling "
                    "(engine.thinking.depth.values). Absent = the template's "
                    "own default.",
        json_schema_extra={"sampler": {
            "capability": "reasoning_effort", "providers": None, "wire_target": "reasoning_effort", "depends_on": None,
            "help": {
                "summary": "Picks the model template's native reasoning depth level.",
                "when_to_use": "low for everyday planning; high/xhigh only for hard math or debugging.",
                "watch_out": "Switching depth mid-thread re-prefills the cache on templates that place depth in the system header.",
                "sweet_spot": {"code": "high", "general": "low / medium", "creative": "off / low"},
                "badges": ["drafting_lossless", "cache_changes_prefix"],
            },
        }},
    )
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description="Whether multi-turn chat templates replay prior assistant "
                    "thinking/reasoning blocks. Absent = the template's own default.",
        json_schema_extra={"sampler": {
            "capability": "preserve_thinking", "providers": None, "wire_target": "preserve_thinking", "depends_on": None,
            "help": {
                "summary": "Replays earlier turns' thinking blocks inside multi-turn prompts.",
                "when_to_use": "on for iterative proofs or debugging; off for long creative chats to save context and reduce drift.",
                "watch_out": "Changing it mid-thread re-renders prior assistant turns (system prefix stays cached).",
                "sweet_spot": {"code": "false / auto", "general": "false", "creative": "false"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )

    # A hard cap on thinking tokens (plan W7). Enforced by the ENGINE, not by
    # the template: llama-server's per-request `reasoning_budget_tokens`, and
    # on MLX GracefulThinkingBudgetCriteria, which forces the block closed
    # once the count is passed. Absent = no cap. Ignored when thinking is off.
    # Offered only where the engine can close the model's thinking format
    # (the `thinking_budget` capability).
    thinking_budget_tokens: Optional[int] = Field(
        default=None, ge=0,
        description="Hard cap on thinking tokens: past it the block is forced "
                    "closed and the reply continues. On MLX the token that "
                    "crosses the cap is still emitted (budgets >= 32 close "
                    "gracefully in the final 15%). A cap, not a quality-neutral "
                    "setting. Absent = model default (or no cap); 0 = explicit "
                    "uncap overriding any model-level default.",
        json_schema_extra={"sampler": {
            "capability": "thinking_budget", "providers": None, "wire_target": "thinking.budget_tokens", "depends_on": {"enable_thinking": True},
            "help": {
                "summary": "Caps internal thinking tokens and forces a clean close into the reply (0 = no cap).",
                "when_to_use": "256-512 for quick beat-planning without runaway scratchpads.",
                "watch_out": "On GGUF, Muse/Harmony channel-hop templates return 400.",
                "sweet_spot": {"code": "0 / 2048+", "general": "256-512", "creative": "256-384"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )
    thinking_loop_guard: Optional[ThinkingLoopGuard] = Field(
        default=None,
        description="Online repeating-loop breaker inside `<think>` blocks (MLX-only, "
                    "requires `thinking_loop_guard` capability). Trips when a span of thinking "
                    "repeats together with the text between its repeats, then forces the "
                    "thinking block closed cleanly so the reply continues; a header restated "
                    "over different content (code drafts of one signature) does not trip it. "
                    "`'strict'` trips earlier and on shorter repeats than `'standard'` "
                    "(`LOOP_GUARD_PROFILES` in thinking_budget.py). `'off'` explicitly "
                    "disables any model-level default.",
        json_schema_extra={"sampler": {
            "capability": "thinking_loop_guard", "providers": ["mlx"], "wire_target": "thinking_loop_guard", "depends_on": {"enable_thinking": True},
            "help": {
                "summary": "Detects repeating n-gram loops inside thinking and closes cleanly so the answer proceeds.",
                "when_to_use": "standard on any thinking-enabled run; strict for loop-prone models.",
                "watch_out": "MLX-only; strict may trim legitimate repetitive checklist thinking.",
                "sweet_spot": {"code": "standard", "general": "standard", "creative": "standard / strict"},
                "badges": ["drafting_lossless", "cache_preserved", "mlx_only"],
            },
        }},
    )

    # Additional sampler parameters
    presence_penalty: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Reduce repetition (0-2). Off unless a request or the model's own file sets it (the thinking overlay that applied 1.5 was removed in v2.0.32).",
        json_schema_extra={"sampler": {
            "capability": None, "providers": None, "wire_target": "presence_penalty", "depends_on": None,
            "help": {
                "summary": "Flat one-time penalty for any token already used in the lookback window.",
                "when_to_use": "0.3-0.5 for non-thinking prose; 0.0 for code, JSON, and thinking turns.",
                "watch_out": "Qwen cards split by mode: 3.8 and 4 want 0.0 with thinking on and 1.5 off; 3.5 wants 1.5 for general thinking. High values can cause language mixing. On GGUF, it scans the prompt tail too.",
                "sweet_spot": {"code": "0.0", "general": "0.0-0.2", "creative": "0.3-0.6"},
                "badges": ["drafting_verify_hook", "cache_preserved", "gguf_prompt_tail"],
            },
        }},
    )
    layer_contrast: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description="Layer Contrastive Decoding (DoLa) strength (0 = off) for non-looped MLX "
                    "transformer models (requires the `layer_contrast` capability). Bypasses "
                    "`<think>...</think>` reasoning spans (`0.0` passthrough) when thinking is "
                    "enabled and contrasts the final layer against an upper-middle premature "
                    "layer on visible output tokens using adaptive plausibility-floored "
                    "weighting; disables speculative drafting while active. Refused with 400 "
                    "on models that do not support it.",
        json_schema_extra={"sampler": {
            "capability": "layer_contrast", "providers": ["mlx"], "wire_target": "layer_contrast", "depends_on": None,
            "help": {
                "summary": "Contrasts final vs. middle transformer layers (DoLa) to sharpen voice and reduce cliches.",
                "when_to_use": "0.6-1.0 when you want strong voice and do not mind turning off drafting.",
                "watch_out": "MLX-only; disables speculative decoding. Keep temp <= 1.05 above 1.1.",
                "sweet_spot": {"code": "0.0", "general": "0.5-1.0", "creative": "0.85-1.2"},
                "badges": ["drafting_disables", "cache_preserved", "reply_only", "mlx_only"],
            },
        }},
    )

    # OpenAI-format function tools and tool_choice policy (converted from
    # Anthropic Messages `tools` / `tool_choice` in schema/converters.py).
    tools: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="OpenAI-format function tool definitions"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        default=None, description="OpenAI-format tool_choice policy"
    )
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

    # Streaming options (OpenAI-compatible)

    # Continuation ("prefill"): finish the FINAL message instead of opening a
    # new assistant turn. None = auto -- a trailing assistant message is
    # continued (the long-standing prefill convention, resolve_add_generation_
    # prompt). True = continue whatever the final message is, ANY role
    # (user-role continuation is MLX-only; llama-server prefills assistant
    # turns natively but has no user-turn spelling -- it 400s). False = never
    # continue (MLX renders the trailing turn closed and opens a fresh one;
    # gguf 400s on a trailing assistant, because llama-server ALWAYS continues
    # one and pretending otherwise would lie). The response carries ONLY the
    # continuation text, never an echo of the prefill, on every provider.
    continue_final_message: Optional[bool] = Field(
        default=None,
        description="Continue the final message (prefill) instead of opening a new "
                    "assistant turn. Default: auto (a trailing assistant message is "
                    "continued). true = continue any role's final message (user-role "
                    "is MLX-only); false = never continue."
    )
    warm_only: bool = Field(
        default=False,
        description="Internal flag set by POST /v1/cache/warm: run prefill and "
                    "populate prefix caches with zero generated tokens.",
    )
    background: bool = Field(
        default=False,
        description="Internal flag, warm_only requests only: run when nothing "
                    "else wants the model and stop as soon as something does.",
    )
    open_final_user_turn: bool = Field(
        default=False,
        description="When warm_only=True, omit the closing delimiter of the "
                    "trailing user turn so recurrent caches checkpoint right "
                    "after the user's media or prefix text.",
    )
    # A stored setting like `seed` (request_only: presets and documents carry
    # it, a model's config never does), but its value is prompt TEXT, not a
    # sampling number: `content` keeps it out of the effective-sampling
    # receipt, which is content-free by contract (SamplingReport).
    thinking_prefix: Optional[str] = Field(
        default=None,
        max_length=4096,
        description="Optional text pre-injected inside the model's opening "
                    "thinking/thought block so generation starts mid-thought "
                    "(sourced from `thinking.prefix` on /v1/messages and "
                    "/v1/cache/warm, and from a preset's or conversation's "
                    "stored params).",
        json_schema_extra={"sampler": {
            "capability": "thinking", "providers": None, "wire_target": "thinking.prefix",
            "depends_on": {"enable_thinking": True}, "request_only": True, "content": True,
            "help": {
                "summary": "Writes the first words of the model's thinking; it carries on from there.",
                "when_to_use": "To steer how the model plans, e.g. 'Skip the first obvious idea. Start from one odd physical detail:'.",
                "watch_out": "Needs thinking on; not sent on Continue. Say how to plan, not what to write; even then an opener can steer different runs to the same starting idea. Phrasing far from the model's own thinking style can derail it.",
                "sweet_spot": {"code": "unset, or a 1-line check", "general": "unset", "creative": "one short directive"},
                "badges": ["drafting_lossless", "cache_preserved"],
            },
        }},
    )

    @field_validator('messages', mode='before')
    @classmethod
    def validate_messages(cls, v):
        if not v:
            raise ValueError("Messages list cannot be empty")
        return v

    def is_continuation(self) -> bool:
        """Whether this request continues its final message (see
        ``continue_final_message``). The ONE resolution of flag-vs-convention;
        providers and the parser selection must all ask here, never re-derive."""
        if self.warm_only:
            return False
        if self.continue_final_message is not None:
            return self.continue_final_message
        return bool(self.messages) and self.messages[-1].role == 'assistant'

    def resumes_thinking(self) -> bool:
        """Whether this continuation resumes INSIDE the thinking block: the
        final message is an assistant turn carrying thinking and no content
        (whitespace-only counts as none; str or parts-list). The one shape
        both engines read the same way -- llama.cpp's reasoning_content-with-
        empty-content continuation, MLX's re-opened block -- so the provider,
        the parser selection and the prompt preview all ask HERE; three
        hand-copied spellings of this test drifted apart before it existed."""
        if not self.is_continuation() or not self.messages:
            return False
        last = self.messages[-1]
        if last.role != 'assistant' or not last.thinking:
            return False
        content = last.content
        if isinstance(content, list):
            content = "".join(getattr(p, "text", None) or "" for p in content)
        return not (content and content.strip())

    def starts_with_thinking_injection(self) -> bool:
        """True when the prompt ends inside an open thinking block via either
        an assistant thinking continuation (``resumes_thinking``) or a fresh
        ``thinking.prefix`` injection."""
        return self.resumes_thinking() or bool(self.thinking_prefix and self.thinking_prefix.strip())

# ChatRequest is the INTERNAL request every provider takes; the wire that
# produces it is /v1/messages (schema/converters.to_chat_request). The
# OpenAI-shaped response models that used to sit here (ChatCompletionResponse,
# PerformanceMetrics, the Batch* trio) left with that route in v1.79.66.

# ── Effect classification ───────────────────────────────────────────────────
# Every field on a provider config declares WHEN a change to it takes effect,
# as ``json_schema_extra={"effect": ...}``:
#
#   identity         Changes which model this entry IS. Not editable; that is
#                    a different entry.
#   requires_reload  Changes what the loaded process IS. Editable, but taking
#                    effect costs a teardown + respawn (gguf) or unload +
#                    reload (MLX) -- so the UI must confirm and name the cost.
#   load_time_only   Fixed for the life of the process and NOT recoverable by
#                    reloading this model (e.g. max_queue_depth is process-wide
#                    -- the first provider created wins). UI: disabled, with
#                    the reason. NB the bar is "a reload cannot fix it", NOT
#                    "it feels like plumbing": gguf's host/port/server_binary/
#                    startup_timeout_s were misfiled here on the second reading
#                    and are really requires_reload, because the router builds
#                    a NEW provider per load and they all go into the fresh
#                    spawn. The tell was that PATCHing server_binary reported
#                    "no reload required" while the subprocess kept running the
#                    old binary -- the exact regression this metadata exists to
#                    prevent.
#   applies_live     Re-read by the router while the model stays loaded; takes
#                    effect immediately, no reload, no ceremony. UI: freely
#                    editable. Deliberately distinct from load_time_only --
#                    "you cannot change this" and "change it, it just works"
#                    need opposite affordances, and one bucket cannot say both.
#   per_request      A model-level DEFAULT the loaded process can vary per
#                    request without changing what it is.
#   descriptive      Not a setting at all -- it describes the model (what we
#                    serve it as), and nothing about the PROCESS depends on it.
#                    NB "descriptive" is not "inert": `modalities` and
#                    `supports_thinking` feed capability inference, which gates
#                    v3's attach button and thinking toggle. Verified those are
#                    re-derived per read (effective_capabilities is called in
#                    the route handlers, not cached at load), so the change
#                    lands immediately and still needs no reload -- which is
#                    what keeps this class distinct from requires_reload.
#
# Field-local on purpose. Every drift this replaced (an MLX-shaped reload set
# that listed no gguf load-time field; an import allowlist that silently
# dropped five) existed because the fact lived somewhere other than the
# declaration it describes. ``tests/unit/test_config_effects.py`` fails if any
# field omits it, so a new field cannot be added without classifying it.
#
# ``arg`` alongside it is the llama-server spelling, for the gguf argv builder.
EFFECT_IDENTITY = "identity"
EFFECT_REQUIRES_RELOAD = "requires_reload"
EFFECT_LOAD_TIME_ONLY = "load_time_only"
EFFECT_APPLIES_LIVE = "applies_live"
EFFECT_PER_REQUEST = "per_request"
EFFECT_DESCRIPTIVE = "descriptive"

EFFECT_CLASSES: frozenset[str] = frozenset({
    EFFECT_IDENTITY, EFFECT_REQUIRES_RELOAD, EFFECT_LOAD_TIME_ONLY,
    EFFECT_APPLIES_LIVE, EFFECT_PER_REQUEST, EFFECT_DESCRIPTIVE,
})


def _extra(field) -> dict:
    """The json_schema_extra dict for a pydantic FieldInfo ({} when absent)."""
    extra = getattr(field, "json_schema_extra", None)
    return extra if isinstance(extra, dict) else {}


def field_effect(field) -> Optional[str]:
    """Declared effect class for one FieldInfo, or None if it declares none."""
    value = _extra(field).get("effect")
    return str(value) if value is not None else None


def fields_by_effect(cls: type) -> Dict[Optional[str], frozenset]:
    """{effect class -> field names} for a provider config class.

    A total partition of ``model_fields``. Fields with no effect -- or an
    effect that is not a KNOWN class -- land under ``None``.

    That second case is load-bearing. An earlier version bucketed by the raw
    string, so a one-character typo (``"requires-reload"`` with a hyphen) got
    its own bucket, left ``None`` empty, passed the completeness test, and
    dropped the field out of the reload set: exactly the silent "no reload
    required, keeps serving the old argv" bug this metadata replaced. An
    unrecognised effect is not a category, it is a mistake.
    """
    buckets: Dict[Optional[str], set] = {e: set() for e in EFFECT_CLASSES}
    buckets[None] = set()
    for name, field in cls.model_fields.items():
        effect = field_effect(field)
        buckets[effect if effect in EFFECT_CLASSES else None].add(name)
    return {k: frozenset(v) for k, v in buckets.items()}


def invalid_effects(cls: type) -> Dict[str, str]:
    """{field name -> the bogus effect string it declared}. Empty when clean."""
    return {
        name: str(field_effect(f))
        for name, f in cls.model_fields.items()
        if field_effect(f) is not None and field_effect(f) not in EFFECT_CLASSES
    }


def reload_required_fields(cls: type) -> frozenset:
    """Fields whose change needs a reload, DERIVED per provider config class.

    Replaces a single hand-written frozenset that was MLX-shaped and therefore
    wrong for gguf: changing ``ctx_size`` on a loaded gguf model reported "no
    reload required" and kept serving the old argv.

    Includes ``identity``: swapping the weights out from under a loaded model
    is the strongest form of "needs a reload", and the old hand-written set
    listed ``model_path`` for exactly that reason.
    """
    by = fields_by_effect(cls)
    return by.get(EFFECT_REQUIRES_RELOAD, frozenset()) | by.get(EFFECT_IDENTITY, frozenset())


def configurable_fields(cls: type) -> frozenset:
    """Everything an importer/editor may legitimately set: all but identity."""
    by = fields_by_effect(cls)
    return frozenset(
        name for effect, names in by.items()
        if effect != EFFECT_IDENTITY for name in names
    )


def load_setting_fields(cls: type) -> frozenset:
    """The fields a load panel offers (plan W1): tagged ``load_setting`` on
    the field, never listed. The reload route takes exactly these."""
    return frozenset(name for name, field in cls.model_fields.items()
                     if _extra(field).get("load_setting"))


CHAT_TEMPLATE_SOURCE_CHOICES: tuple[str, ...] = (
    "auto",
    "jinja",
    "tokenizer_config",
    "chat_template_json",
)
CHAT_TEMPLATE_SOURCE_KEYWORDS: frozenset[str] = frozenset(CHAT_TEMPLATE_SOURCE_CHOICES)


class MLXModelConfig(BaseModel):
    # Runtime-default fields (marked with ``is_runtime_default=True``) flow
    # from heylook.toml into each request's effective_request dict via
    # MLXProvider._apply_model_defaults. Adding a new one updates the
    # MLX_RUNTIME_DEFAULT_FIELDS set automatically -- no hardcoded list to
    # keep in sync.
    #
    # extra="forbid": a typo in heylook.toml (e.g. `temperatue`) must fail
    # loudly at load time, not silently revert to defaults.
    model_config = ConfigDict(extra="forbid")

    model_path: str = Field(
        description=(
            "Model directory (or HF repo id) holding the weights, config.json "
            "and tokenizer. Identity: changing it makes the entry a different "
            "model rather than the same one reconfigured, which is why it is "
            "not editable in place."),
        json_schema_extra={"effect": EFFECT_IDENTITY})
    # DESCRIPTION vs ROUTING split (Phase 6 refinement 2026-07-11). ``vision``
    # historically did both jobs; it is now a derived mirror of
    # ``"vision" in modalities`` (kept for back-compat with readers of
    # config["vision"]). ``modalities`` is the author-declared capability set.
    # (Every MLX model runs on mlx-vlm's engine since v2.0.86; the ``loader``
    # field that picked a library was retired in plan W10 stage 3.)
    # ui:"hidden": a derived mirror is a dead knob in an editor -- config
    # re-derives it whenever modalities is set or detectable, so an edit
    # silently reverts at the next load. Edit modalities instead.
    vision: bool = Field(
        default=False,
        description=(
            "DERIVED MIRROR of `\"vision\" in modalities`, kept for readers of "
            "config[\"vision\"]. Do not edit it: config re-derives it whenever "
            "modalities is set or detectable, so an edit silently reverts at "
            "the next load. Edit `modalities` instead."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden"})
    # None = "not provided" -> derived from ``vision`` in _resolve_modalities.
    # Detected at import from the config's own blocks (vision_config/audio_config
    # + *_token_id); see model_importer.detect_modalities.
    # requires_reload here, DESCRIPTIVE on the gguf config: for MLX this feeds
    # resolve_serves_vision, which is decided at load (is_vlm: the template path
    # and the served vision capability). Provider-aware classification is the
    # point.
    modalities: Optional[List[str]] = Field(
        default=None,
        description=(
            "Author-declared capability set (e.g. [\"text\", \"vision\"]). Unset "
            "= detected at load from the model dir's own config.json. On MLX "
            "this is not merely descriptive as it is on gguf: it decides, at "
            "load, the vision or text template path and whether the model is served with vision."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD})

    # The model's context window, when config.json does not tell the truth.
    # None = read the file (capabilities.model_context_length: top-level
    # max_position_embeddings, then the nested text block). A YaRN-scaled
    # checkpoint often ships the ORIGINAL value with the factor in
    # rope_scaling, and the file value alone makes vlm_engine refuse a
    # prompt the model takes; this is the per-model answer. requires_reload:
    # the provider reads it ONCE at load into MLXProvider.context_length, the
    # number the over-length guard and the admin row both report. MLX only --
    # gguf's context is what the process was SPAWNED with (`ctx_size`).
    context_length: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "The model's context window when config.json does not tell the "
            "truth -- a YaRN-scaled checkpoint often ships the ORIGINAL value "
            "with the factor in rope_scaling, and the file value alone makes "
            "generation refuse a prompt the model takes. Unset = read the "
            "file. IT ALLOCATES NOTHING: MLX has no fixed context allocation, "
            "the KV cache grows lazily in 256-token steps, so this cannot "
            "reduce load time, time-to-first-token or memory. Its only "
            "consumers are the over-length refusal and the admin row. The "
            "gguf counterpart, `ctx_size`, is genuinely an allocation."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD})

    # Sampler defaults: the loaded model serves any of these per request.
    # Each sits ABOVE the vendor layer (this model's own
    # generation_config.json) and BELOW a request field, so leaving one unset
    # is not "no opinion" -- it hands the question to the model's publisher,
    # which is normally the better answer. See samplers.sampler_defaults().
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description=(
            "Per-model default sampling temperature. Unset = the model's own "
            "generation_config.json value, else the global floor. A request "
            "field still wins over this."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description=(
            "Per-model default nucleus-sampling cutoff. Unset = the model's "
            "own generation_config.json value, else the global floor."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_k: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Per-model default top-k cutoff; 0 disables it. Unset = the "
            "model's own generation_config.json value. Worth setting only to "
            "overrule a publisher you disagree with -- gemma-4 asks for 64 "
            "and Qwen3.6 for 20, and those are the values that reach the "
            "sampler when this is unset."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    min_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description=(
            "Per-model default min-p cutoff. NOT part of the vendor layer -- "
            "generation_config.json has no such field -- so unset means the "
            "global floor, and a publisher's DOCUMENTED min_p reaches nothing "
            "automatically. Set it by hand if you want theirs."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    max_tokens: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "Per-model default cap on generated tokens. Unset = the global "
            "floor's stop. A request field still wins over this."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    repetition_penalty: Optional[float] = Field(
        default=None, ge=0.1, le=2.0,
        description=(
            "Per-model repetition penalty over the recent token window. Off "
            "by default; reach for it on a model that loops. Not a vendor-"
            "layer key, so unset means off rather than the publisher's value. "
            "Counts only tokens THIS reply has generated, never the prompt "
            "(v2.0.60) -- see presence_penalty."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    repetition_context_size: Optional[int] = Field(
        default=None, ge=1,
        description=(
            "Per-model default token lookback window for repetition_penalty. "
            "Unset = engine default. A request field still wins over this."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    presence_penalty: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description=(
            "Per-model presence penalty. Off by default since v2.0.32, when "
            "the automatic thinking overlay that applied 1.5 to every "
            "thinking model was removed -- this field is how you ask for that "
            "behaviour back on one model. Counts only tokens THIS reply has "
            "generated (v2.0.60). Before that it depended on the path: a text "
            "request penalised its whole prompt -- system prompt, earlier "
            "turns and their end-of-turn tokens -- a prompt-cache hit only the "
            "uncached suffix, an image request only the reply. gguf differs by "
            "engine design: llama.cpp also counts the tail of the prompt."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_n_sigma: Optional[float] = Field(
        default=None, ge=-1.0, le=10.0,
        description="Per-model default Top-NSigma logit cutoff (<= 0.0 or unset = off).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    xtc_probability: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Per-model default deterministic reply-only SS_XTC probability (0.0 or unset = off).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    xtc_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Per-model default SS_XTC probability threshold (default 0.10; > 0.5 is a no-op).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    layer_contrast: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description=(
            "Per-model default Layer Contrastive Decoding (DoLa) strength (0 or unset = off) "
            "for non-looped MLX transformer models (e.g. Qwen4, Gemma 4, Qwen3.5). Bypasses "
            "`<think>...</think>` reasoning spans (`0.0` passthrough) when thinking is active "
            "and contrasts the final layer against an upper-middle premature layer on visible "
            "prose to sharpen voice and factuality; disables speculative drafting while active. "
            "Ignored with a warning on unsupported models; a request field overrides this "
            "(send 0 to disable and keep speculative drafting active)."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    prefix_snapshot_path: Optional[str] = Field(
        default=None,
        description=(
            "Optional path to a `heylook_prefix_snapshot_v1` `.safetensors` KV/recurrent "
            "prefix snapshot preloaded into the B=1 CoW PrefixCacheStore at model load. "
            "Relative paths resolve under the managed `data/prefix_snapshots/models/<slug>/` "
            "directory first, then against the model folder; changing this requires reload."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "advanced"})
    # In-flight + queued requests admitted before 503 backpressure. Consumed
    # by the generation gate (process-wide; the first provider created wins).
    # Process-wide once the gate exists (first provider created wins), so it
    # is infrastructure rather than a per-model tuning control.
    max_queue_depth: int = Field(
        default=8, ge=1,
        description=(
            "In-flight plus queued generations admitted before the server "
            "answers 503. Raise it to absorb bursts, lower it to fail fast "
            "instead of queueing. SETTABLE ONLY ON AN MLX ENTRY BUT NOT MLX-"
            "ONLY IN EFFECT: the generation gate is a process-global "
            "singleton that EVERY provider queues in, gguf included, so this "
            "value governs the whole server. The gguf provider looks for the "
            "same key on its own config, where no such field exists, and so "
            "always contributes the default. First provider created wins, "
            "which is why no reload of this model can change it."),
        json_schema_extra={"effect": EFFECT_LOAD_TIME_ONLY,
                           "reason": "process-wide: the first provider created "
                                     "wins, so reloading this model cannot "
                                     "change it"})
    # Chunk size for prompt prefill. None lets b1_runner use its default
    # (prompt_pass._DEFAULT_PREFILL_STEP_SIZE).
    # Larger values reduce kernel-launch overhead on very long prompts at the
    # cost of higher peak memory during prefill.
    prefill_step_size: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "How many prompt tokens one prefill chunk processes. Unset = "
            "mlx-vlm's default (DEFAULT_PREFILL_STEP_SIZE). THE lever on a prefill-bound workload "
            "-- a long fixed system prompt with a short answer, a prompt "
            "encoder, a classifier -- where raising it cuts kernel-launch "
            "overhead at the cost of higher peak memory during prefill. "
            "Per-request, so it costs no reload to try. Lowering it is a "
            "memory-pressure lever, not a speed one. Applies to IMAGE requests "
            "too since v2.0.55 (the vision prefill was one un-chunked forward "
            "before, so this field did nothing there) -- except on a family "
            "whose own policy refuses to split a prompt carrying images "
            "(gemma-4: its vision blocks attend bidirectionally). gguf's nearest "
            "equivalents are `n_ubatch`/`n_batch`, which are spawn flags."),
        json_schema_extra={"is_runtime_default": True,
                           "effect": EFFECT_PER_REQUEST},
    )
    # Standalone mlx-vlm drafter (the folder `mlx_vlm.convert --mtp` or
    # `mlx_vlm.split_mtp` writes). Discovery pairs a neighbouring one
    # (model_importer._pick_mlx_drafter), as gguf pairs its drafter files.
    draft_model_path: Optional[str] = Field(
        default=None,
        description=(
            "Standalone mlx-vlm drafter folder (e.g. `<model>-mtp`, written by "
            "`mlx_vlm.convert --mtp` or `mlx_vlm.split_mtp`). Setting it turns "
            "speculative decoding on; a drafter that will not load or does not "
            "fit this model is skipped with a warning, and the model serves "
            "without it. Spec decode is on whenever a model has a drafter "
            "(owner decision 2026-09-24): discovery pairs a neighbouring drafter "
            "folder whose name, less its last `-segment`, begins this model's "
            "name. To keep it off, unset this field in the model's "
            "model.heylook.toml. On MTP and DFlash drafters, `presence_penalty`, "
            "`repetition_penalty` and a thinking budget draft, whereas "
            "structured output, logit bias, or prompts past `draft_max_context` "
            "run without drafting."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD},
    )
    draft_block_size: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "Tokens a drafter proposes per speculation round. Unset = the "
            "drafter's own `block_size` (its config.json). Inert without "
            "`draft_model_path`. Per-request, so it costs no reload to try; "
            "any speed claim for a value needs scripts/perf_ab.py."),
        json_schema_extra={"is_runtime_default": True,
                           "effect": EFFECT_PER_REQUEST},
    )
    draft_max_context: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "Maximum prompt token length at which speculative decoding runs. "
            "Prompts longer than this skip the drafter for that request without "
            "reloading, avoiding extra full-attention multi-token verification "
            "work on long contexts. Unset = draft at any context length. Inert "
            "without `draft_model_path`."),
        json_schema_extra={"is_runtime_default": True,
                           "effect": EFFECT_PER_REQUEST},
    )
    # Model-level thinking DEFAULT (Qwen3 <think> blocks, gemma-4 thought
    # channels). None = unset (v1.79.62): the cascade then falls back to the
    # model's thinking CAPABILITY (on for a model whose template reads
    # enable_thinking, off otherwise) -- see samplers.resolve_effective_sampling.
    # A bool here pins it either way; the gguf config carries the same field.
    enable_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Per-model thinking default. Unset = follow the model's thinking "
            "CAPABILITY (on where the chat template reads enable_thinking, "
            "off otherwise); a bool pins it either way. A request field still "
            "wins. Reaches the model as a chat-template variable, not a "
            "sampler setting."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    # Model-level default for the request field of the same name. Per-request
    # because it is a template variable resolved at prompt-build time.
    reasoning_effort: Optional[ThinkingDepth] = Field(
        default=None,
        description=(
            "Per-model thinking DEPTH default, in this model's own template "
            "spelling (engine.thinking.depth.values). A chat-template "
            "variable, not a sampler knob, sent under the template's own "
            "variable name whenever set -- gpt-oss/harmony reads depth with "
            "no enable_thinking at all. A value the template does not offer "
            "is not sent (logged). Unset = the template's own default."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Per-model default for whether multi-turn prompts replay prior "
            "assistant thinking/reasoning blocks. Sent as chat_template_kwargs "
            "preserve_thinking when supported by the in-force template. "
            "Unset = the template's own default."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    thinking_budget_tokens: Optional[int] = Field(
        default=None, ge=1,
        description=(
            "Per-model default hard cap on thinking tokens. Unset = uncapped. "
            "Silently ignored when thinking is off or when this model lacks "
            "the `thinking_budget` capability. A request field overrides this "
            "(send 0 to uncap explicitly)."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    thinking_loop_guard: Optional[ThinkingLoopGuard] = Field(
        default=None,
        description=(
            "Per-model default online `<think>` loop-breaker sensitivity "
            "(`off` | `standard` | `strict`, MLX-only). Unset = off. "
            "Silently ignored when thinking is off or when this model lacks "
            "the `thinking_loop_guard` capability. A request field overrides "
            "this (send `'off'` to disable)."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    # NOTE: no supports_thinking here (removed v1.46.0) -- MLX thinking
    # capability is DERIVED (template probe / enable_thinking / the explicit
    # ModelConfig.capabilities override). GGUFModelConfig keeps its flag:
    # the template lives inside GGUF metadata, nothing cheap to probe.
    # Idle-unload override (C2). ``None`` = use ``AppConfig.idle_unload_seconds``
    # global default. ``0`` = never idle-unload this model. Positive = per-model
    # threshold in seconds. A model that is generating is never idle-unloaded.
    # applies_live, NOT load_time_only: the router re-reads this on each idle
    # sweep, so a change takes effect on a loaded model with no reload. The UI
    # should let it be edited freely -- the opposite of max_queue_depth above,
    # which no reload of THIS model can change.
    unload_after_idle_seconds: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Seconds idle before this model is unloaded. Unset = the global "
            "`idle_unload_seconds`; 0 = never idle-unload this one. Pinned "
            "models are exempt regardless. applies_live, not load_time_only: "
            "the router re-reads it each idle sweep, so a change takes effect "
            "on an already-loaded model with no reload."),
        json_schema_extra={"effect": EFFECT_APPLIES_LIVE})
    # Chat-template source policy (C4.5):
    # - "auto": trust HF AutoTokenizer.from_pretrained (jinja wins if present);
    #   if the tokenizer ends up template-less, the provider installs whatever
    #   template_info resolved (jinja > tokenizer_config > chat_template.json)
    # - "jinja": force-load chat_template.jinja from the model dir
    # - "tokenizer_config": force the template embedded in tokenizer_config.json
    # - "chat_template_json": force the processor-side chat_template.json
    # - absolute path: load that specific .jinja file
    # Useful when a model ships a broken jinja but a working embedded template,
    # or when the user wants to test a custom template without re-exporting.
    # Force-installed on the tokenizer at LOAD, so a change needs a reload.
    chat_template_source: Optional[str] = Field(
        default=None,
        description=(
            "Which chat template to install: \"auto\" (trust the tokenizer, "
            "filling a missing one from chat_template.jinja > "
            "tokenizer_config.json > chat_template.json), \"jinja\", "
            "\"tokenizer_config\", or \"chat_template_json\". HTTP/UI and "
            "`model.heylook.toml` accept only these four keywords; an absolute "
            "path to a `.jinja` file may only be set in `heylook.toml`. "
            "Use it when a model ships a broken template but a working "
            "alternative, or to test one without re-exporting. "
            "MLX ONLY and deliberately NOT the same mechanism as gguf's "
            "`chat_template_path`/`use_sidecar_chat_template` -- different "
            "vocabulary, different resolution order, different name on "
            "purpose. For an operator-owned edit prefer the "
            "`/v1/admin/models/{id}/chat-template` route, which writes one "
            "file and no config at all."),
        json_schema_extra={
            "effect": EFFECT_REQUIRES_RELOAD,
            "enum": list(CHAT_TEMPLATE_SOURCE_CHOICES),
        })
    image_max_tokens: Optional[int] = Field(
        default=None,
        ge=16,
        le=16384,
        description=(
            "Per-model default vision token budget per image across native MLX "
            "VLMs. Gemma 4 snaps to the largest supported tier in "
            "`[70, 140, 280, 560, 1120]` at or below this value (unlocking "
            "`560` and `1120` above the checkpoint's default `280`); Qwen "
            "3.5/3.8/4 maps it to `max_pixels = max(min_pixels, image_max_tokens "
            "* patch_align_px^2)`; Muse-Glimmer sets `max_image_tokens`; "
            "Mistral 5 caps the patch-grid token area. Unset = checkpoint default."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "is_runtime_default": True})
    kv_bits: Optional[Literal[4, 8]] = Field(
        default=None,
        description=(
            "Optional affine KV cache quantization bit width (`4` or `8`, "
            "`group_size=64`) on native Qwen 4 models (`QSAQuantizedKVCache` "
            "keeping float sparse-indexer keys and using 1-pass "
            "`gather_dequant_affine_kv_rows`). Prefix cache entries are isolated "
            "by `(kv_bits, kv_group_size)`. On model families without quantized "
            "KV support, logs a warning at load and leaves KV unquantized. "
            "Unset = full-precision KV cache."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "advanced"})
    # Asymmetric distributed pipeline split ratios across MLX ranks (e.g.
    # [0.8, 0.2] for a larger primary and a smaller worker).
    pipeline_ratios: Optional[List[float]] = Field(
        default=None,
        description=(
            "Per-rank decoder layer split ratios for distributed MLX pipeline "
            "parallelism (e.g. `[0.8, 0.2]` across a larger primary and a smaller "
            "worker). Unset = single-node unless `mx.distributed.init().size() > 1`, "
            "in which case `[0.8, 0.2]` is used for a 2-rank group."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "advanced"})
    pipeline_peers: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of peer IP addresses (or `host:port` endpoints) in "
            "rank order for SSH-free multi-Mac MLX TCP ring pipeline execution "
            "(e.g. `[\"<primary-tb-ip>\", \"<worker-tb-ip>\"]`). When set alongside "
            "`pipeline_ratios`, Rank 0 (`heylookllm`) configures its ring "
            "hostfile automatically without `mlx.launch` and connects directly "
            "to `scripts/mlx_pipeline_worker.py --rank 1 --peers ...`."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden", "file_only": True})

    @field_validator("pipeline_ratios", mode="before")
    @classmethod
    def _validate_pipeline_ratios(cls, v):
        if v is None or v == "" or v == []:
            return None
        if isinstance(v, str):
            raw_items = [tok.strip() for tok in v.replace("\n", ",").split(",") if tok.strip()]
        elif isinstance(v, (list, tuple)):
            raw_items = []
            for item in v:
                if isinstance(item, str):
                    raw_items.extend(
                        tok.strip()
                        for tok in item.replace("\n", ",").split(",")
                        if tok.strip()
                    )
                else:
                    raw_items.append(item)
        else:
            raise ValueError("pipeline_ratios must be a list of positive numbers (e.g. [0.8, 0.2])")
        if not raw_items:
            return None
        if len(raw_items) < 2:
            raise ValueError("pipeline_ratios requires at least 2 rank weights (e.g. [0.8, 0.2])")
        out: list[float] = []
        for item in raw_items:
            try:
                val = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"pipeline_ratios entry {item!r} is not a number") from exc
            if val <= 0:
                raise ValueError("pipeline_ratios entries must be > 0")
            out.append(val)
        return out


    @model_validator(mode="after")
    def _resolve_modalities(self):
        """Reconcile ``modalities`` <-> ``vision`` (modalities is authoritative).

        - ``modalities`` unset: DERIVE AT LOAD (6a, 2026-07-28) from the model
          dir's own config.json via the shared detector -- thin entries never
          materialize what the dir already declares. Falls back to the legacy
          ``vision`` bool when there is no config.json to read (fake paths in
          tests, HF repo ids), so old toml entries keep working.
        - ``modalities`` set: an explicit OVERRIDE -- normalize (``text``
          always first, deduped, order preserved) and sync ``vision`` to
          ``"vision" in modalities`` so a contradiction (``vision = true`` but
          modalities lacks it) resolves in favor of the declared list.
        """
        # Assignments below add their names to __pydantic_fields_set__, which
        # would make DERIVED values report as explicitly stored -- the admin
        # API serializes config with exclude_unset precisely to distinguish
        # set from default, and this validator must not erase that line.
        provided = set(self.__pydantic_fields_set__)
        from pathlib import Path
        from .modality_detect import (
            detect_modalities,
            is_decision_checkpoint,
            read_model_config_json,
        )
        cfg_json = read_model_config_json(Path(self.model_path))
        if is_decision_checkpoint(cfg_json):
            raise ValueError(
                f"'{self.model_path}' is a calibrated-decision (D1Model) "
                "checkpoint, not a generative chat or embedding model."
            )
        if self.modalities is None:
            detected = None
            try:
                model_dir = Path(self.model_path)
                if cfg_json is not None:
                    detected = detect_modalities(model_dir, cfg_json)
            except Exception as exc:
                import logging
                logging.debug("MLX modality auto-detection skipped for %s: %s", self.model_path, exc)
                detected = None  # detection must never block config load
            if detected is not None:
                self.modalities = detected
                self.vision = "vision" in detected
            else:
                self.modalities = ["text", "vision"] if self.vision else ["text"]
        else:
            # Normalize: "text" always first, order-preserving dedup.
            self.modalities = list(dict.fromkeys(["text", *self.modalities]))
            self.vision = "vision" in self.modalities
        for name in ("modalities", "vision"):
            if name not in provided:
                self.__pydantic_fields_set__.discard(name)
        return self


# Derived at import time; callers of _apply_model_defaults read from this set
# rather than a hardcoded list. If you annotate a new field with
# is_runtime_default=True on MLXModelConfig above, it automatically flows into
# effective_request without touching mlx_provider.py.
# NB this OVERLAPS `effect` without contradicting it, and the two look like
# they should agree. They answer different questions:
#   is_runtime_default -> does this flow into effective_request per generation?
#   effect             -> when does CHANGING it in heylook.toml take effect?
MLX_RUNTIME_DEFAULT_FIELDS: frozenset[str] = frozenset(
    # via _extra(): pydantic allows json_schema_extra to be a CALLABLE, and
    # `.get` on one raises at runtime, not just under a type checker. One
    # accessor for both this and the `effect` metadata.
    name for name, field in MLXModelConfig.model_fields.items()
    if _extra(field).get("is_runtime_default")
)

class GGUFModelConfig(BaseModel):
    """A GGUF model served by a llama-server SUBPROCESS (plan Phase 7).

    One entry = one servable model; MTP/draft artifacts are FIELDS here,
    never their own entries (embedded MTP -> just ``spec_type``; a sidecar
    drafter -> ``draft_model_path``; MLX takes a drafter folder in its own
    ``draft_model_path``).
    llama-server owns tokenization, chat templating, and reasoning splitting
    -- the provider surfaces pre-split thinking via GenerationChunk.thinking
    and reports template_info() = None.

    Chat templating resolves as a THREE-WAY LADDER (v1.79.43):
    ``chat_template_path`` (an explicit file) beats a ``chat_template.jinja``
    discovered beside the .gguf, which beats the jinja EMBEDDED IN THE GGUF.
    The embedded one means whoever quantized the file chose the prompt format,
    and publishers ship materially different templates for the same weights --
    which is why a readable sidecar wins by default, and why
    ``use_sidecar_chat_template = false`` exists for the case where the
    embedded template is the one you want. NB picking a quant can still
    silently pick a format: now it is the quant's snapshot DIRECTORY that
    does it, if one ships a sidecar. Every spawn logs which rung won.

    Measured on Qwen3.8-27B (live, both templates, 2026-08-17): ggml-org
    embeds Qwen's official template byte-identically (8952 bytes); unsloth
    embeds a patched one (9993) adding a `developer` role and MERGING up to
    two leading system messages. The observable difference is narrow but real
    -- two leading system messages render under unsloth and are a 500 under
    official ("System message must be at the beginning"), because a raised
    jinja exception surfaces as a 500 from llama-server. Both templates still
    reject a system message that appears MID-conversation, so the permissive
    one is not permissive in general; do not assume a shape works without
    trying it.
    """
    model_config = ConfigDict(extra="forbid")

    # path to the .gguf file
    model_path: str = Field(
        description=(
            "Path to the .gguf weights file. Identity: changing it makes the "
            "entry a different model rather than the same one reconfigured."),
        json_schema_extra={"effect": EFFECT_IDENTITY})
    # multimodal projector sidecar
    mmproj_path: Optional[str] = Field(
        default=None,
        description=(
            "Path to the multimodal projector sidecar that gives this model "
            "image (and audio) input. Required for vision on gguf -- without "
            "it llama-server spawns with no --mmproj and the model is text-"
            "only however its weights are described. Discovery pairs one "
            "automatically; an explicit entry must carry it by hand, which is "
            "how a vision model has lost it before."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "--mmproj"},
    )
    # Override the GGUF-embedded chat template with a jinja file on disk.
    # requires_reload, not per_request: llama-server takes the template at
    # SPAWN (--chat-template-file), so there is no per-request or per-preset
    # form of this -- changing it costs a respawn, same as mmproj_path. The
    # per-request lever that DOES exist is chat_template_kwargs (the provider
    # already sends enable_thinking through it).
    #
    # `--chat-template-file`, never the `--chat-template` sibling: that one
    # takes template TEXT, and only "commonly used" builtin names unless
    # --jinja is set. A path keeps the template reviewable/diffable on disk
    # instead of inlined into heylook.toml.
    chat_template_path: Optional[str] = Field(
        default=None,
        description=(
            "An explicit jinja file to use instead of the template embedded "
            "in the GGUF. Top rung of the template ladder, beaten only by the "
            "operator override file. Reach for it when the publisher's "
            "embedded template is wrong for your use -- publishers ship "
            "materially different templates for identical weights, and which "
            "one you got came with the quant. llama-server takes the template "
            "at SPAWN, so there is no per-request form; the per-request lever "
            "is `chat_template_kwargs`. gguf only -- MLX's counterpart is "
            "`chat_template_source`, a different mechanism under a different "
            "name on purpose."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--chat-template-file",
                           "ui": "hidden", "file_only": True},
    )
    # Sidecar discovery (v1.79.43, owner ask). When `chat_template_path` is
    # unset and the model file's OWN directory contains `chat_template.jinja`,
    # that file is passed as --chat-template-file instead of falling through
    # to the template embedded in the GGUF.
    #
    # Why on by default: the embedded template is whatever the QUANTIZER baked
    # in, and this repo already documents publishers shipping materially
    # different templates for identical weights. A `chat_template.jinja` sitting
    # beside the weights is the publisher's (or the operator's) LATER, more
    # legible answer -- it is the file you can read, diff and edit, which the
    # embedded one is not.
    #
    # Why a field and not just "delete the file": a downloaded snapshot dir is
    # not somewhere to have to vandalize to get the documented default back,
    # and the embedded template is a legitimate choice -- see the class docstring
    # on the two Qwen3.8 publishers. Set this False to keep the embedded one
    # while leaving the sidecar on disk.
    #
    # Deliberately NOT named `chat_template_source`: that is the MLX-side field
    # with a different vocabulary and a different resolution order, and it does
    # not reach this provider. Two mechanisms, two names.
    use_sidecar_chat_template: bool = Field(
        default=True,
        description=(
            "When no `chat_template_path` is set and a `chat_template.jinja` "
            "sits beside the .gguf, use that file rather than the template "
            "embedded in the GGUF. On by default because the embedded one is "
            "whatever the quantizer baked in, while a sidecar is the file you "
            "can read, diff and edit. Set it False to keep the embedded "
            "template WITHOUT deleting a file out of a downloaded snapshot "
            "dir. It does not govern the operator override "
            "(chat_template.heylook.jinja), which is a separate file and a "
            "separate decision."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD})

    # sidecar drafter (e.g. gemma mtp-*.gguf). `-md`, not the `--model-draft`
    # alias: `arg` must be the spelling the provider ACTUALLY emits, so a UI or
    # a derived emitter reproduces the real command line rather than an
    # equivalent-but-different one.
    draft_model_path: Optional[str] = Field(
        default=None,
        description=(
            "Sidecar drafter (e.g. a gemma `mtp-*.gguf`). THIS FIELD IS WHAT "
            "TURNS SPECULATIVE DECODING ON, not `spec_type`: the provider "
            "emits -md on this field alone, and llama.cpp infers the draft "
            "type from the drafter's own header when --spec-type is absent. "
            "Spec decode is on whenever a model ships a drafter (owner "
            "decision 2026-09-24): discovery pairs one from beside the "
            "weights, an MTP/ subfolder, or a neighbouring folder whose header "
            "names the same model, so a model can run spec decode with no "
            "heylook.toml entry at all. To keep it OFF, store an entry without "
            "this field and without `spec_type`."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-md"},
    )
    # llama-server --spec-type (e.g. "draft-mtp"). NB coupled to LoRA: a loaded
    # adapter erases spec decode's win, because the draft context never
    # receives the adapter (see docs/rules/gguf.md). Leave it ON anyway.
    spec_type: Optional[str] = Field(
        default=None,
        description=(
            "The speculative draft type (e.g. \"draft-mtp\"). Two uses. With a "
            "drafter it only PINS the type, which is strictly required only "
            "for a SHARDED drafter (llama.cpp's header read sees the first "
            "split alone; sharding of the TARGET is irrelevant). With NO "
            "drafter, \"draft-mtp\" switches on an MTP head built into the "
            "model's own GGUF: llama.cpp loads it from the target. An unset "
            "spec_type does NOT mean spec decode is off: a paired drafter runs "
            "regardless. Coupled to LoRA: an adapter reaches the target "
            "context only, so the drafter proposes the base distribution."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--spec-type"},
    )
    spec_draft_n_max: Optional[int] = Field(
        default=None, ge=1, le=16,
        description=(
            "Ceiling on draft tokens per speculation round. Inert when spec "
            "decode is off. TUNE IT TOGETHER WITH `spec_draft_p_min` -- they "
            "interact and the interaction inverts, so a one-dimensional sweep "
            "finds a different and wrong optimum. Per-model: no defensible "
            "global value exists."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--spec-draft-n-max"},
    )
    ctx_size: Optional[int] = Field(
        default=None, ge=512,
        description=(
            "Context slot llama-server allocates at spawn. Unset = -c 0, i.e. "
            "the model's training context, with --fit shrinking unset args to "
            "device memory. UNLIKE MLX'S `context_length` THIS IS A REAL "
            "ALLOCATION: lowering it genuinely reclaims memory and can make a "
            "model load that otherwise would not, because llama-server sizes "
            "the KV slot up front. MLX has no equivalent -- its cache grows "
            "lazily, so there is nothing there to size. The engine contract "
            "reports `engine.context.length` (the GGUF header ceiling) beside "
            "`engine.context.running` (what the process actually got)."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "--ctx-size",
                           "load_setting": True},
    )
    # -fa. Unset = ON (owner, 2026-10-24: load and vision prefill measured
    # faster with flash attention on; providers.llama_server_provider.effective_flash_attn
    # is the one decision). A quantized V cache also requires it. "auto" is an
    # explicit value (llama-server's own device probe).
    flash_attn: Optional[Literal["on", "off", "auto"]] = Field(
        default=None,
        description=(
            "Flash attention. Unset = on (heylook's gguf default). `off` turns "
            "it off (refused by llama.cpp when `cache_type_v` is quantized). "
            "`auto` hands the choice to llama-server's device probe, which "
            "turns it on where supported; the admin row then shows what it "
            "resolved to, read from llama-server's own log."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-fa",
                           "load_setting": True},
    )
    # --spec-draft-p-min: minimum probability for a drafted token to be kept.
    # NOT a minor tuning knob -- it INTERACTS with spec_draft_n_max and the
    # interaction inverts, so a 1D n_max sweep finds a DIFFERENT and wrong
    # optimum. Tune the two together or not at all.
    #
    # HISTORY, not evidence. Both anomalies that suspended these were resolved
    # 2026-08-10 (the draft-memory warning is a harmless sizing pre-flight; the
    # 3.4x `--ctx` swing was a cold-vs-warm prompt-cache artifact), and the
    # clean re-run at VENDOR SAMPLING and a REALISTIC generation length found
    # spec on/off to be a WASH on this model (the apparent ~5% cost was
    # per-draft overhead amortised over a 48-token answer) -- so the table
    # below, which is all temp 0 and short, describes a regime nobody serves. The FIELD is still right to have (reachable, harmless, and the
    # only route to the short-prompt optimum); what it is worth is unknown.
    # EVERY NUMBER BELOW CARRIES ITS PROMPT LENGTH, because that turned out to
    # be the condition the whole result depends on -- and all of it is temp 0,
    # which is not a regime anyone serves. gemma-4 12B MTP:
    #
    #                             ~30-tok prompt   ~6k prompt
    #   spec off                  59.9             57.8
    #   shipped (n_max=3, p_min=0) 60.5  (+1.0%)   66.3  (+14.7%)
    #   n_max=2, p_min=0          63.9  (+6.7%)    63.2  (+9.3%)
    #   n_max=4, p_min=0.9        69.3  (+15.7%)   67.2  (+16.3%)
    #
    # Read it carefully. Repeated 4x per config at 6k: shipped mean 66.1,
    # tuned 66.3, overlapping ranges -- TUNING BUYS NOTHING MEASURABLE at
    # realistic context on this model. Not an unresolved measurement: the
    # configs are genuinely distinct (draft counts 32/51 vs 29/35), they just
    # arrive at the same speed. Tuning's +14.7-point edge is a SHORT-PROMPT
    # effect.
    # What moved is the SHIPPED config, not the tuned one -- the default is bad
    # on short prompts and fine on long ones. And the n_max-alone answer
    # INVERTS: n_max=2 is second-best short and the worst spec option at 6k,
    # below the default it was meant to improve on.
    # Draft volumes collapse with context (243/178/94 short vs 51/42/35 at 6k
    # for the same 200-token budget); the mechanism is not understood.
    #
    # So the FIELD is justified -- tuned wins or ties everywhere measured -- but
    # the size of the payoff was a property of a ~30-token prompt, not of the
    # model. Do not quote a single percentage without its context length.
    # No defensible global default either: p_min=0.9 helps both gemmas and is
    # -11% on Qwen3.6-27B at every value tested (5 samples). Per-model.
    spec_draft_p_min: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description=(
            "Minimum probability for a drafted token to be kept. Inert "
            "when spec decode is off. Not a minor knob: it INTERACTS with "
            "`spec_draft_n_max`, so tune the two together or not at all. "
            "Strictly per-model -- the same value that helps both gemmas "
            "costs Qwen3.6-27B at every setting tried."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--spec-draft-p-min"},
    )
    # Third member of the spec tuning family (--spec-draft-n-min): the floor
    # on how many draft tokens a speculation round keeps. Same caveat as its
    # siblings: the levers interact, tune together, per-model.
    spec_draft_n_min: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Floor on how many draft tokens a speculation round keeps. Inert "
            "when spec decode is off, and the same caveat as its two siblings: the "
            "levers interact, tune together, per-model."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--spec-draft-n-min"},
    )
    # Expert offload. On UNIFIED memory this does not shrink total RAM -- it
    # moves those bytes out of the Metal working set, and that math onto CPU
    # cores. The lever for a model that fits in RAM but crowds out the KV
    # cache. Consider -ctk/-ctv KV quantization first: for a headroom problem
    # it is usually the better trade and a smaller change.
    # NB `-ncmoe` past the model's layer count is a SILENT no-op, not an
    # error -- the block regexes simply never match.
    n_cpu_moe: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Move this many layers' expert tensors to the CPU. On UNIFIED "
            "memory it does not shrink total RAM -- it moves those bytes out "
            "of the Metal working set and that math onto CPU cores. For a "
            "model that fits in RAM but crowds out the KV cache. Try "
            "`cache_type_k`/`cache_type_v` first: for a headroom problem that "
            "is usually the better trade and a smaller change. A value past "
            "the model's layer count is a SILENT no-op. MoE models only."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ncmoe",
                           "ui": "advanced"},
    )
    # All expert tensors to CPU. Equivalent to n_cpu_moe >= n_layer, kept
    # separate because it needs no layer count to express. A BARE flag.
    cpu_moe: Optional[bool] = Field(
        default=None,
        description=(
            "Move ALL expert tensors to the CPU. Equivalent to `n_cpu_moe` at "
            "or above the layer count, kept separate because it needs no "
            "layer count to express. Same trade as `n_cpu_moe`. MoE only."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-cmoe",
                           "shape": "flag", "ui": "advanced"},
    )
    # Raw tensor-buffer overrides: the unrestricted form of the two above. A
    # pattern that matches nothing is a silent no-op, so prefer n_cpu_moe.
    override_tensor: Optional[str] = Field(
        default=None,
        description=(
            "Raw tensor-buffer override pattern: the unrestricted form of "
            "`n_cpu_moe`/`cpu_moe`. Prefer those -- a pattern matching nothing "
            "is a silent no-op, so a typo here costs you the placement you "
            "thought you had with no error anywhere."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ot",
                           "ui": "advanced"},
    )
    # Draft-side expert offload (-ncmoed/-cmoed): the drafter's half of the
    # residency budget. Exists for the target-offloaded + drafter-resident
    # split, where the pair exceeds the working set while either alone fits.
    n_cpu_moe_draft: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "`n_cpu_moe` for the DRAFTER. Its own knob because the pair can "
            "exceed the working set while either alone fits -- the "
            "target-offloaded, drafter-resident split. Inert without a "
            "drafter, and without an MoE drafter."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ncmoed",
                           "ui": "advanced"},
    )
    cpu_moe_draft: Optional[bool] = Field(
        default=None,
        description=(
            "`cpu_moe` for the DRAFTER: all of its expert tensors to the CPU. "
            "Inert without an MoE drafter."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-cmoed",
                           "shape": "flag", "ui": "advanced"},
    )
    # KV cache quantization (-ctk/-ctv). For a headroom problem this is
    # usually the better first lever than expert offload: it shrinks the KV
    # bytes themselves instead of moving weight math to CPU. Values are the
    # cache types the pinned llama-server build accepts; quantized V-cache
    # needs flash attention, whose default is auto in current builds.
    cache_type_k: Optional[Literal[
        "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"
    ]] = Field(
        default=None,
        description=(
            "Quantization type for the K half of the KV cache. Unset = f16, "
            "which is the default and stays so: these exist for headroom "
            "EMERGENCIES, not as a tuning default. For a headroom problem "
            "this is usually the better first lever than expert offload -- it "
            "shrinks the KV bytes themselves rather than moving weight math "
            "to the CPU. MLX has no counterpart (its KV fields were retired "
            "with the mlx-vlm engine)."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ctk",
                           "ui": "advanced"},
    )
    cache_type_v: Optional[Literal[
        "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"
    ]] = Field(
        default=None,
        description=(
            "Quantization type for the V half of the KV cache. Same posture "
            "as `cache_type_k` -- f16 by default and left there unless you "
            "have a headroom problem. A quantized V-cache needs flash "
            "attention, so a model with one gets it on unless flash_attn "
            "says otherwise."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ctv",
                           "ui": "advanced"},
    )
    # -ngl; 999 = everything on GPU
    n_gpu_layers: int = Field(
        default=999,
        description=(
            "How many layers to offload to the GPU; 999 means all of them, "
            "which is what you want on Apple Silicon. Lower it only to keep "
            "weight bytes out of the Metal working set deliberately."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ngl"},
    )
    # --rpc: comma-separated host:port list of ggml-rpc worker daemons
    # (scripts/rpc_worker.sh). File-only because it directs the subprocess to
    # connect out over TCP to a remote worker.
    rpc: Optional[str] = Field(
        default=None,
        description=(
            "Comma-separated `host:port` list of `ggml-rpc` worker servers "
            "(e.g. `\"worker.local:50052\"` over Thunderbolt Bridge, started "
            "with `scripts/rpc_worker.sh`). File-only (`heylook.toml` only; "
            "stripped from `model.heylook.toml` sidecars) because it directs "
            "`llama-server` to open outbound "
            "TCP connections. Note device order: `llama.cpp` registers RPC "
            "devices BEFORE the local Metal GPU (`src/llama.cpp`), so pair "
            "with `tensor_split = \"20,80\"` to put 20% on the RPC worker and "
            "80% on local Metal."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "--rpc",
                           "ui": "hidden", "file_only": True},
    )
    # --tensor-split: comma-separated device weight proportions (e.g. "20,80").
    tensor_split: Optional[str] = Field(
        default=None,
        description=(
            "Comma-separated layer-split proportions across devices (e.g. "
            "`\"20,80\"`). When `rpc` is set, `llama.cpp` orders RPC workers "
            "first and the local Metal GPU last (`src/llama.cpp`), so "
            "`\"20,80\"` assigns 20% of offloaded layers to the RPC peer and "
            "80% to the local Metal GPU. `ram_fit` scales local target weight "
            "sizing by the local Metal share so speculative drafters are not "
            "dropped when target layers are offloaded."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--tensor-split", "ui": "advanced"},
    )
    # -ub: the PHYSICAL prompt-processing batch -- how many prompt tokens one
    # Metal dispatch chews through. llama-server's own default is 512, sized
    # for machines where the compute buffer competes with the weights.
    # None = AUTO, resolved at spawn by the provider (`_auto_ubatch`): 2048
    # when the model's Metal working-set headroom (ram_fit, weights + sidecars
    # against the live ceiling) clears THIN_HEADROOM_GB, else llama-server's
    # own default. 2048 is a prefill-throughput win on every model measured
    # here (small on dense, large on MoE), generation speed unchanged, and the
    # price is a larger compute buffer -- ~7 GiB more on DeepSeek V4 Flash,
    # which is exactly what pushed its Vision variant into a decode-time
    # Metal OOM at the OS-default wired limit. llama's `--fit` cannot shrink
    # an explicit value and did not catch that case, so the guard is ours,
    # reads the same ceiling `--fit` does, and flips to 2048 by itself once
    # iogpu.wired_limit_mb is raised. A stored value always wins, both ways.
    # Numbers and conditions: internal/research (2026-09-07).
    n_ubatch: Optional[int] = Field(
        default=None, ge=32,
        description=(
            "PHYSICAL prompt-processing batch: how many prompt tokens one "
            "Metal dispatch chews through. The gguf lever on a prefill-bound "
            "workload, nearest in spirit to MLX's `prefill_step_size` -- but "
            "a SPAWN flag, so it costs a reload where the MLX one does not. "
            "Unset = AUTO: the provider spawns -ub 2048 when the model's "
            "working-set headroom clears the thin threshold, else inherits "
            "llama-server's 512, logging which. A stored value always wins, "
            "both ways. 2048 is a prefill win at no generation cost, and "
            "costs a larger compute buffer -- which is what pushed one vision "
            "model into a decode-time Metal OOM that llama's own pre-flight "
            "never saw."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ub",
                           "ui": "advanced"},
    )
    # -b: the LOGICAL batch, the most tokens one llama_decode call takes.
    # llama-server's default (2048) already equals the auto micro-batch and
    # a value above it buys nothing with -np 1, so None inherits it. It is a
    # field at all because llama.cpp silently CLAMPS n_ubatch to n_batch --
    # the validator below turns that clamp into a load-time refusal.
    n_batch: Optional[int] = Field(
        default=None, ge=32,
        description=(
            "LOGICAL batch: the most tokens one llama_decode call takes. "
            "Unset inherits llama-server's 2048, which already equals the "
            "auto micro-batch, and a higher value buys nothing at -np 1. It "
            "is a field at all because llama.cpp silently CLAMPS n_ubatch to "
            "it -- the validator turns that clamp into a load-time refusal "
            "instead of a setting that reads as applied and is not."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-b",
                           "ui": "advanced"},
    )
    # Draft-model GPU offload (-ngld). Its own knob because the pair can exceed
    # the GPU budget when the target alone does not: on a 192 GiB machine the
    # Metal residency recommendation is ~161 GiB, so a 144 GiB target plus a
    # 10 GiB drafter is over it while either alone is under. `0` keeps the
    # drafter off the GPU. None = inherit llama-server's own default.
    n_gpu_layers_draft: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "GPU layers for the DRAFTER. Its own knob because the pair can "
            "exceed the GPU budget when the target alone does not. 0 keeps "
            "the drafter off the GPU entirely; unset inherits llama-server's "
            "default. Inert without a drafter file (a built-in head runs with "
            "the target)."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-ngld"},
    )
    # llama-server's OWN idle sleep (--sleep-idle-seconds): frees the model and
    # KV cache but KEEPS THE PROCESS, and reloads on the next task. Strictly
    # cheaper than heylook's idle-unload, which SIGTERMs and respawns -- so set
    # this BELOW the effective idle_unload_seconds and you get the cheap
    # recovery first and the expensive one only for a genuinely cold model.
    # None = disabled (llama-server's default).
    sleep_idle_seconds: Optional[int] = Field(
        default=None, ge=1,
        description=(
            "llama-server's OWN idle sleep: frees the model and KV cache but "
            "KEEPS THE PROCESS, reloading on the next request. Strictly "
            "cheaper than heylook's idle-unload, which SIGTERMs and respawns "
            "-- so set this BELOW the effective `unload_after_idle_seconds` "
            "and you get the cheap recovery first and the expensive one only "
            "for a genuinely cold model. Unset = disabled. No MLX equivalent: "
            "there is no subprocess to keep."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--sleep-idle-seconds"},
    )
    unload_after_idle_seconds: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Seconds idle before this model is unloaded. Unset = the global "
            "`idle_unload_seconds`; 0 = never idle-unload this one. Pinned "
            "models are exempt regardless. applies_live, not load_time_only: "
            "the router re-reads it each idle sweep, so a change takes effect "
            "on an already-loaded model with no reload."),
        json_schema_extra={"effect": EFFECT_APPLIES_LIVE},
    )
    # -cram: prompt-cache budget in MiB. llama-server defaults to only 8192;
    # unset = AUTO at spawn (sized from working-set headroom up to 32768 MiB
    # when headroom clears THIN_HEADROOM_GB, else llama-server's 8192);
    # -1 = unlimited, 0 = disable the cache entirely.
    cache_ram_mb: Optional[int] = Field(
        default=None, ge=-1,
        description=(
            "llama-server's host-RAM prompt-cache budget in MiB. Unset = AUTO: "
            "at spawn the provider sizes this from working-set headroom (up to "
            "32768 MiB when headroom clears the thin threshold, else inherits "
            "llama-server's 8192 MiB) so long multi-turn states and recurrent "
            "checkpoints are not skipped for exceeding 8 GiB. -1 = unlimited, "
            "0 = disable the cache."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-cram"},
    )
    # --ctx-checkpoints (-ctxcp): max context checkpoints kept per slot for
    # hybrid/recurrent and sliding-window models.
    ctx_checkpoints: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Maximum context checkpoints llama-server keeps per slot for "
            "hybrid/recurrent and sliding-window models (whose state cannot be "
            "truncated arbitrarily). Unset inherits llama-server's 32; 0 "
            "disables checkpoints."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--ctx-checkpoints", "ui": "advanced"},
    )
    # --checkpoint-min-step (-cms): minimum token spacing between checkpoints.
    # llama-server defaults to 8192, which drops or skips checkpoints within
    # 8192 tokens of an earlier one; unset = AUTO (256 on hybrid/recurrent and
    # sliding-window models).
    checkpoint_min_step: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Minimum tokens between context checkpoints on hybrid/recurrent "
            "and sliding-window models. llama-server's own default is 8192, "
            "which skips or evicts turn checkpoints closer than 8192 tokens "
            "apart. Unset = AUTO (256 tokens on checkpointed models, so an "
            "edit or regenerate mid-conversation reuses from the turn boundary "
            "instead of re-prefilling up to 8192 tokens); 0 = no minimum."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--checkpoint-min-step", "ui": "advanced"},
    )
    # --cache-reuse: minimum token chunk to reuse via KV shifting on
    # full-attention text models.
    cache_reuse: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Minimum chunk size in tokens to reuse from the cached prompt via "
            "KV shifting when an earlier turn changes. Supported only on "
            "full-attention text models (llama-server forces it off when a "
            "projector loads, and hybrid/sliding-window memory cannot shift). "
            "Unset = AUTO (256 on full-attention text models, off otherwise); "
            "0 disables KV shifting."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD,
                           "arg": "--cache-reuse", "ui": "advanced"},
    )
    # -lm: how weights are brought in. `mlock` pins them against paging, which
    # is the lever for a model near the memory ceiling; llama.cpp's Metal
    # residency set is separate and already on by default.
    load_mode: Optional[Literal["none", "mmap", "mlock", "mmap+mlock", "dio"]] = Field(
        default=None,
        description=(
            "How weights are brought in. `mlock` pins them against paging, "
            "the lever for a model near the memory ceiling; llama.cpp's Metal "
            "residency set is separate and already on. Unset = llama-server's "
            "own default."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "arg": "-lm"},
    )
    # The four below are ui:"hidden": settable (requires_reload is their real
    # effect class -- a fresh spawn reads them), but no editor should offer
    # them. port 0 = pick-a-free-port is the correct behavior and nothing
    # good comes of a UI breaking it; a per-model path-to-an-executable
    # picker in a web form is a foot-cannon; host/startup_timeout_s are
    # plumbing. Declared HERE so every consumer (v3 editor, its E2E check,
    # any future UI) reads one source instead of each hand-copying the list.
    # else required via $HEYLOOK_LLAMA_SERVER
    server_binary: Optional[str] = Field(
        default=None,
        description=(
            "Override the canonical llama-server build for this model. An "
            "escape hatch for experiments, not a normal setting: it WARNS AT "
            "EVERY SPAWN naming the canonical build it shadows, because a "
            "stale binary quietly shadowing a fresh one is the failure this "
            "warning exists to prevent. Unset = the build written by "
            "scripts/build_llama.py, which is the one source."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden",
                           "file_only": True})
    host: str = Field(
        default="127.0.0.1",
        description=(
            "Interface the llama-server subprocess binds. Plumbing -- leave "
            "it on loopback; this subprocess is heylook's, not a service."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden",
                           "file_only": True})
    # 0 = pick a free port at load
    port: int = Field(
        default=0,
        description=(
            "Port for the llama-server subprocess. 0 means pick a free one, "
            "which is the correct behaviour -- pinning it only creates a "
            "collision you have to debug."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden",
                           "file_only": True})
    startup_timeout_s: float = Field(
        default=300.0,
        description=(
            "How long to wait for the subprocess to report ready before the "
            "load fails. Raise it for a very large model on cold storage."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden"})
    # Raw passthrough flags. requires_reload because they are spawn argv. It
    # is argv injection into a subprocess, so it is file_only (v2.0.123):
    # set in heylook.toml only, stripped from model.heylook.toml sidecars,
    # and refused over HTTP.
    extra_args: List[str] = Field(
        default_factory=list,
        description=(
            "Raw flags appended to the llama-server command line, for options "
            "heylook has no field for. Set it in `heylook.toml` only (stripped "
            "from `model.heylook.toml` sidecars and refused over HTTP), because "
            "raw argv into a subprocess is a way to run a command. The three llama.cpp flags that write to "
            "disk on their own are REFUSED here -- one of them writes PROMPT "
            "TEXT, at observability_level=off, with nothing announcing it."),
        json_schema_extra={"effect": EFFECT_REQUIRES_RELOAD, "ui": "hidden",
                           "file_only": True},
    )
    # Sampler defaults, the MLX config's counterparts (owner call
    # 2026-09-25: a gguf model's own file tunes sampling as an MLX model's
    # does). Each sits ABOVE the vendor layer (the GGUF header's
    # general.sampling.*) and BELOW a request field; the cascade reads them
    # by name (samplers.EFFECTIVE_SAMPLER_KEYS), so a field here is the
    # whole change.
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description=(
            "Per-model default sampling temperature. Unset = the GGUF "
            "header's general.sampling.temp, else the global floor. A request "
            "field (a preset, the chat panel) still wins over this."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description=(
            "Per-model default nucleus-sampling cutoff. Unset = the GGUF "
            "header's general.sampling.top_p, else the global floor."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_k: Optional[int] = Field(
        default=None, ge=0,
        description=(
            "Per-model default top-k cutoff; 0 disables it. Unset = the GGUF "
            "header's general.sampling.top_k, else off. Never llama.cpp's own "
            "40: heylook always sends the resolved value."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    min_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description=(
            "Per-model default min-p cutoff. Not part of the vendor layer "
            "(heylook reads only temperature, top_p and top_k from the "
            "header), so unset means the global floor's off."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    repetition_penalty: Optional[float] = Field(
        default=None, ge=0.1, le=2.0,
        description=(
            "Per-model repetition penalty, sent as llama-server's "
            "repeat_penalty. Off by default; reach for it on a model that "
            "loops. llama.cpp's window counts the prompt's tail too, unlike "
            "MLX's (see presence_penalty)."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    repetition_context_size: Optional[int] = Field(
        default=None, ge=1,
        description=(
            "Per-model default token lookback window for repetition_penalty, "
            "sent as llama-server's repeat_last_n. Unset = engine default. "
            "A request field still wins over this."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    # model-level default cap
    max_tokens: Optional[int] = Field(
        default=None, gt=0,
        description=(
            "Per-model default cap on generated tokens. Unset = the global "
            "floor's stop, which matters more here than on MLX: "
            "llama-server's own n_predict default is UNLIMITED, so something "
            "must always cap it."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    # Capability DESCRIPTION. Import fills this from the GGUF's own embedded
    # chat template (gguf_metadata.supports_thinking, same enable_thinking
    # rule the MLX path uses); it stays overridable by hand, and the explicit
    # ModelConfig.capabilities override short-circuits inference entirely.
    # None = no template to judge, e.g. an MTP/drafter head.
    supports_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Whether this model does thinking, used ONLY when no template can "
            "be read. Since v2.0.95 the thinking capability comes from the "
            "IN-FORCE template (engine.thinking.switch), which an override or "
            "a sidecar can change after discovery filled this from the "
            "embedded one. DESCRIPTIVE: it changes what is advertised, not "
            "what the process does."),
        json_schema_extra={"effect": EFFECT_DESCRIPTIVE})
    modalities: Optional[List[str]] = Field(
        default=None,
        description=(
            "Declared capability set (e.g. [\"text\", \"vision\"]). DESCRIPTIVE "
            "here, unlike its MLX namesake: gguf is one engine, so this "
            "changes what is advertised and routes nothing. What actually "
            "gives a gguf model vision is `mmproj_path`."),
        json_schema_extra={"effect": EFFECT_DESCRIPTIVE})
    # Model-level thinking DEFAULT (the MLX config's counterpart), distinct
    # from `supports_thinking` above, which only describes CAPABILITY.
    # Required since unset started meaning OFF everywhere (v1.50.0): before
    # that, a gguf model inherited its template's own default -- thinking-ON
    # for gemma-4/Qwen3.6/DeepSeek-V4 -- and with extra="forbid" and no field
    # here there was then NO way to ask for that back. The only remaining
    # route was a named sampler, which dragged a presence_penalty change in
    # with it -- and named samplers are gone (v2.0.30). None = unset = follow
    # the thinking capability (the cascade's last layer since v1.79.62).
    enable_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Per-model thinking default, the counterpart to "
            "`supports_thinking` above, which only describes CAPABILITY. "
            "Unset = follow the capability: a model whose template has a "
            "thinking switch thinks. Reaches llama-server as a "
            "chat_template_kwargs entry, always as an explicit bool."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    # Per-model repetition control, the MLX config's counterpart. Added in
    # v2.0.32 with the removal of the automatic thinking overlay: that overlay
    # applied presence_penalty 1.5 to every thinking model on both engines,
    # and MLX could already be tuned per model while gguf could not. Removing
    # a global default without leaving a per-model lever would have been a
    # capability loss rather than a simplification.
    presence_penalty: Optional[float] = Field(
        default=None, ge=0.0, le=2.0,
        description=(
            "Per-model presence penalty, the MLX config's counterpart. Added "
            "in v2.0.32 with the removal of the automatic thinking overlay "
            "that applied 1.5 to every thinking model on both engines: MLX "
            "could already be tuned per model, gguf could not, and removing "
            "the global without leaving this lever would have been a "
            "capability loss rather than a simplification. llama.cpp "
            "penalises over a recent-token window that INCLUDES the tail of "
            "the prompt (its server feeds prompt tokens to the sampler), so "
            "the same value is not equivalent to MLX, which counts only the "
            "reply."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    top_n_sigma: Optional[float] = Field(
        default=None, ge=-1.0, le=10.0,
        description="Per-model default Top-NSigma logit cutoff (<= 0.0 or unset = off).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    xtc_probability: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Per-model default XTC probability forwarded to llama-server (0.0 or unset = off).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    xtc_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Per-model default XTC threshold forwarded to llama-server (default 0.10; > 0.5 is a no-op).",
        json_schema_extra={"effect": EFFECT_PER_REQUEST, "ui": "advanced"})
    # Model-level default thinking DEPTH, mirroring the MLX config's field of
    # the same name.
    reasoning_effort: Optional[ThinkingDepth] = Field(
        default=None,
        description=(
            "Per-model thinking DEPTH default, mirroring the MLX field of the "
            "same name: this model's own template spelling "
            "(engine.thinking.depth.values), sent as a chat_template_kwargs "
            "entry under the template's own variable name. A value the "
            "template does not offer is not sent (logged), so it can never "
            "become llama-server's 500. Unset = the template's own default."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Per-model default for whether multi-turn prompts replay prior "
            "assistant thinking/reasoning blocks, mirroring the MLX field of "
            "the same name. Sent as chat_template_kwargs.preserve_thinking "
            "when supported by the in-force template. Unset = the template's "
            "own default."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})
    thinking_budget_tokens: Optional[int] = Field(
        default=None, ge=1,
        description=(
            "Per-model default hard cap on thinking tokens, sent as "
            "llama-server's reasoning_budget_tokens when thinking is active. "
            "Unset = uncapped. Silently ignored when thinking is off or when "
            "this model lacks the `thinking_budget` capability. A request "
            "field overrides this (send 0 to uncap explicitly)."),
        json_schema_extra={"effect": EFFECT_PER_REQUEST})

    # llama-server's default logical batch, the ceiling n_ubatch is clamped to
    # when n_batch is not set. Named so the validator's message can say it.
    LLAMA_DEFAULT_N_BATCH: ClassVar[int] = 2048

    # llama.cpp's three options that write to disk. heylook passes none of
    # them and strips the one that is env-reachable (LLAMA_ARG_LOG_FILE), so
    # `extra_args` is the last route by which a gguf model can put a file
    # somewhere heylook did not choose -- and for --log-prompts-dir that file
    # is PROMPT TEXT, at observability_level="off", with nothing announcing
    # it. Refuse them here rather than at spawn: this catches an import, an
    # admin PATCH and a hand-edited heylook.toml, and the author sees the
    # message where the value is.
    DISK_WRITING_FLAGS: ClassVar[tuple] = (
        "--log-file", "--log-prompts-dir", "--slot-save-path")

    @model_validator(mode="after")
    def _extra_args_writes_no_files(self):
        for token in self.extra_args:
            # `--log-file=X` and `--log-file X` are both accepted by llama.cpp,
            # so match the flag NAME, not the whole token.
            flag = token.split("=", 1)[0]
            if flag in self.DISK_WRITING_FLAGS:
                raise ValueError(
                    f"extra_args carries {flag}, which makes llama-server write "
                    f"to disk on its own. heylook owns this subprocess's output: "
                    f"it goes nowhere at observability_level='off' (the default) "
                    f"and to logs/llama_server_<id>.log above it. Raise "
                    f"observability_level instead of passing {flag}."
                )
        return self

    @model_validator(mode="after")
    def _ubatch_within_batch(self):
        # llama_context takes min(n_batch, n_ubatch) WITHOUT a word, so an
        # n_ubatch above the logical batch is a setting that reads as applied
        # and is not. Refuse it here, where the heylook.toml author sees it.
        ceiling = self.n_batch if self.n_batch is not None else self.LLAMA_DEFAULT_N_BATCH
        if self.n_ubatch is not None and self.n_ubatch > ceiling:
            raise ValueError(
                f"n_ubatch={self.n_ubatch} exceeds n_batch={ceiling}"
                f"{' (llama-server default)' if self.n_batch is None else ''}; "
                f"llama.cpp would silently clamp it. Raise n_batch or lower n_ubatch."
            )
        return self

    @model_validator(mode="after")
    def _resolve_modalities_and_thinking(self):
        """Derive modalities and supports_thinking from the GGUF header and sidecar
        when omitted, matching MLXModelConfig's derive-at-load contract while keeping
        __pydantic_fields_set__ limited to explicitly configured fields."""
        provided = set(self.__pydantic_fields_set__)
        try:
            from pathlib import Path

            from heylook_llm import gguf_metadata

            primary = Path(self.model_path).expanduser()
            mmproj = Path(self.mmproj_path).expanduser() if self.mmproj_path else None
            if self.modalities is None:
                if primary.is_file() or (mmproj is not None and mmproj.is_file()):
                    self.modalities = gguf_metadata.detect_modalities(primary, mmproj)
                else:
                    self.modalities = ["text", "vision"] if mmproj is not None else ["text"]
            if self.supports_thinking is None and primary.is_file():
                self.supports_thinking = gguf_metadata.supports_thinking(primary)
        except Exception as exc:
            import logging
            logging.debug("GGUF metadata auto-detection skipped for %s: %s", self.model_path, exc)
            if self.modalities is None:
                self.modalities = ["text", "vision"] if self.mmproj_path else ["text"]
        for derived in ("modalities", "supports_thinking"):
            if derived not in provided:
                self.__pydantic_fields_set__.discard(derived)
        return self


# Single source of truth for which providers exist and which config class
# validates each one's `config` block. Adding a provider = add an entry here
# + widen the Literal below + register the provider class in router.py's
# provider_map (which must stay in key-sync with this dict).
PROVIDER_CONFIG_CLASSES: Dict[str, type] = {
    "mlx": MLXModelConfig,
    "gguf": GGUFModelConfig,
}

# Fields settable only by editing the model's file, never over HTTP (v2.0.123):
# a program path, raw argv and a template path together let anything that can
# reach the admin API run a command or read a file. Derived from each field's
# `file_only` flag, so a new such field is refused without touching this line.
FILE_ONLY_FIELDS: frozenset[str] = frozenset(
    name
    for cls in PROVIDER_CONFIG_CLASSES.values()
    for name, f in cls.model_fields.items()
    if isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get("file_only")
)


def _validate_effect_declarations() -> None:
    """Fail at IMPORT if any provider-config field is unclassified or misspelt.

    A test would catch this too, but only when the suite runs. A misspelt
    effect is indistinguishable from a correct one at a glance and degrades
    silently in the safe-looking direction (the field simply stops being
    reload-required), so it has to be impossible to run the server with one.

    Why raising at import is proportionate here and would NOT be elsewhere:
    the input is developer-authored STATIC data. A bad classification is a code
    bug that surfaces on the first import -- in dev, in CI, on any startup
    while someone is working -- and can never be provoked by user data in
    production. Fail-fast on static developer data is cheap and correct. The
    same guard applied to runtime user input would be hostile, because then a
    bad input takes down a running server. Read the distinction before
    "fixing" this into a warning.
    """
    problems: List[str] = []
    for provider, cls in PROVIDER_CONFIG_CLASSES.items():
        for name, bad in invalid_effects(cls).items():
            problems.append(
                f"  {provider}.{name}: effect={bad!r} is not one of "
                f"{sorted(EFFECT_CLASSES)}"
            )
        missing = sorted(fields_by_effect(cls).get(None, frozenset())
                         - set(invalid_effects(cls)))
        for name in missing:
            problems.append(f"  {provider}.{name}: no `effect` declared")
    if problems:
        raise RuntimeError(
            "Provider config fields must declare when a change takes effect "
            'via json_schema_extra={"effect": ...}:\n' + "\n".join(problems)
        )


_validate_effect_declarations()


def _validate_documentation_declarations() -> None:
    """Fail at IMPORT if a provider-config field is undocumented.

    The same fail-fast argument as
    ``_validate_effect_declarations`` above: developer-authored static data,
    a bad value is a code bug that cannot be provoked by user input, and the
    degradation is silent in the safe-looking direction.

    ``description`` -- what the field does and why you would reach for it.
    It is not decoration: ``/v1/admin/model-options`` is the ONLY surface
    that publishes it, so a field without one is a knob nobody outside this
    file can use correctly. Sixty of them shipped that way, which is how a
    consumer came to recommend two cache knobs that are inert on the model
    they were recommended for. (NOT ``/openapi.json``: no route binds these
    classes as a typed body, so they never appear in the served spec --
    their ``model_json_schema()`` carries it, which is the trap, not
    the carrying path.)

    Declared AT the field and derived everywhere else. Writing it into a doc
    table instead is this repo's named defect class. (Which engine a field
    reaches is its config class: one engine per provider since plan W10.)
    """
    problems: List[str] = []
    for provider, cls in PROVIDER_CONFIG_CLASSES.items():
        for name, field in cls.model_fields.items():
            if not (field.description or "").strip():
                problems.append(
                    f"  {provider}.{name}: no `description` -- "
                    f"/v1/admin/model-options is the only surface that "
                    f"publishes it"
                )
    if problems:
        raise RuntimeError(
            "Provider config fields must document themselves at the "
            "declaration:\n" + "\n".join(sorted(problems))
        )


_validate_documentation_declarations()


class ModelConfig(BaseModel):
    id: str
    provider: Literal["mlx", "gguf"]
    config: Union[MLXModelConfig, GGUFModelConfig]
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    # Model capabilities for discovery (e.g., ["chat", "thinking", "vision"])
    capabilities: List[str] = Field(default_factory=list)
    # Explicit or derived model kind ("chat" | "embedding" | "stt" | "tts")
    kind: Optional[Literal["chat", "embedding", "stt", "tts"]] = Field(default=None)

    @model_validator(mode='before')
    @classmethod
    def validate_config_type(cls, data):
        if isinstance(data, dict):
            provider = data.get('provider')
            v = data.get('config')
            if isinstance(v, dict):
                config_cls = PROVIDER_CONFIG_CLASSES.get(provider) if provider else None
                if config_cls is None:
                    raise ValueError(f"Unknown provider '{provider}' for model config validation")
                data['config'] = config_cls(**v)
        return data

    @model_validator(mode="after")
    def _resolve_kind(self):
        provided = set(self.__pydantic_fields_set__)
        if self.kind is None:
            try:
                from heylook_llm.audio_models import audio_info
                from heylook_llm.embedding_models import embedding_info

                dumped = self.config.model_dump()
                audio = audio_info(self.provider, dumped)
                if audio is not None:
                    self.kind = audio["kind"]
                elif embedding_info(self.provider, dumped) is not None:
                    self.kind = "embedding"
                else:
                    self.kind = "chat"
            except Exception:
                self.kind = "chat"
        if "kind" not in provided:
            self.__pydantic_fields_set__.discard("kind")
        return self

class ScanConfig(BaseModel):
    """Watch-folder config: what the model store contributes to the registry.

    Since v1.69.0 these folders are the REGISTRY, not just a notification
    feed: ``model_registry`` folds everything found here into the served set
    at router load, so a model under a scan folder is servable with no
    heylook.toml entry. Nothing is written -- heylook.toml stays override-only,
    and an entry there always wins (see model_registry for the merge rule).

    ``scan_interval_seconds = 0`` switches discovery off: nothing under the
    folders is served. Any other value serves them; it no longer schedules a
    rescan (the periodic rescan, the discovered-models cache it fed, and the
    HF-cache watch all retired in v2.0.118). Discovery runs at load and reload.
    """
    folders: List[str] = Field(default_factory=list)
    scan_interval_seconds: int = Field(
        default=900, ge=0,
        description="0 switches discovery off (nothing under the folders is "
                    "served). Other values schedule nothing: discovery runs "
                    "at load and reload.",
    )


class AppConfig(BaseModel):
    # No default model (owner call 2026-09-25): every request names its
    # model, and a request that does not is a 400 listing the ids. A
    # `default_model` key left in heylook.toml is ignored.
    models: List[ModelConfig]
    scan: Optional[ScanConfig] = None
    # Default is 1 (single-model) -- Apple Silicon is memory-bandwidth-bound,
    # so a second loaded-but-idle model doesn't help throughput. Field stays
    # configurable for setups that truly need hot-swap without reload.
    max_loaded_models: int = Field(default=1, ge=1)

    # Idle unload (C2). Global default applied when a model has no per-model
    # ``unload_after_idle_seconds`` override. ``0`` disables idle unload
    # entirely (for models without their own override). A model that is
    # generating is never idle-unloaded.
    idle_unload_seconds: int = Field(
        default=1800, ge=0,
        description="Seconds of inactivity before a loaded model is unloaded. "
                    "0 disables idle unload globally.",
    )
    # The DNS-rebinding guard's extra names (host_check.py). Read from the
    # file only; no route writes it.
    allowed_hosts: List[str] = Field(
        default_factory=list,
        description="Host names this server answers to beyond IP addresses, "
                    "localhost and the machine's own names: a LAN DNS or VPN "
                    "name it is reached by. [\"*\"] turns the Host check off.",
    )
    trusted_proxies: List[str] = Field(
        default_factory=list,
        description=(
            "Optional list of reverse-proxy IP addresses or CIDR ranges whose "
            "X-Forwarded-* / Forwarded headers are trusted beyond loopback. "
            "When empty, X-Forwarded-Proto / X-Forwarded-Host trust loopback "
            "and private/LAN peers, while login throttling trusts loopback "
            "only unless listed here."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _refuse_api_key_in_toml(cls, data: Any) -> Any:
        if isinstance(data, dict):
            settings_tbl = data.get("settings")
            if "api_key" in data or (isinstance(settings_tbl, dict) and "api_key" in settings_tbl):
                raise ValueError(
                    "api_key must not be stored in heylook.toml (readable and writable via "
                    "/v1/admin/config). Set HEYLOOK_API_KEY or write a mode-600 ~/.heylook/api_key."
                )
        return data

    def get_model_config(self, model_id: str) -> Optional[ModelConfig]:
        return next((m for m in self.models if m.id == model_id), None)


# =============================================================================
# System Metrics Models
# =============================================================================

class SystemResourceMetrics(BaseModel):
    """System-wide resource metrics (RAM, CPU)."""
    ram_used_gb: float = Field(..., description="RAM currently used in GB")
    ram_available_gb: float = Field(..., description="RAM available in GB")
    ram_total_gb: float = Field(..., description="Total system RAM in GB")
    cpu_percent: float = Field(..., description="CPU usage percentage")


class ModelMetrics(BaseModel):
    """Per-model metrics (context usage, memory). Null means unknown, never
    zero: a model that has served no request has no context in use yet, and
    a memory reading that failed is not 0 MB."""
    context_used: Optional[int] = Field(
        default=None, description="Tokens in the last request's context (prompt plus reply); "
                                  "null until the model has served one")
    context_capacity: Optional[int] = Field(
        default=None, description="Context window: gguf, what the running llama-server was "
                                  "sized to; MLX, the model's own limit")
    context_percent: Optional[float] = Field(
        default=None, description="context_used / context_capacity, or null if either is unknown")
    memory_mb: Optional[float] = Field(
        default=None, description="Memory in MiB, as memory_source says; null when unreadable")
    memory_source: Optional[str] = Field(
        default=None, description="What memory_mb measures. The engines differ: gguf reads its "
                                  "own llama-server process's resident memory, MLX the whole server process's "
                                  "active Metal memory (every resident MLX model together)")
    requests_active: int = Field(default=0, description="Generations in flight on this model")
    requests_queued: int = Field(
        default=0, description="Requests waiting at the generation gate, which is process-wide: "
                               "they may be for another resident model")
    prefix_cache_mb: Optional[float] = Field(
        default=None, description="Resident CoW prefix cache memory in MiB (MLX only)")
    prefix_cache_entries: Optional[int] = Field(
        default=None, description="Number of cached prefix snapshots held for this model (MLX only)")
    vision_cache_mb: Optional[float] = Field(
        default=None, description="Resident per-image VisionFeatureCache memory in MiB (MLX vision models)")
    vision_cache_entries: Optional[int] = Field(
        default=None, description="Number of cached projected image feature entries (MLX vision models)")


class SystemMetricsResponse(BaseModel):
    """Response for GET /v1/system/metrics endpoint."""
    timestamp: str = Field(..., description="ISO timestamp of metrics collection")
    system: SystemResourceMetrics
    models: Dict[str, ModelMetrics] = Field(default_factory=dict, description="Metrics per loaded model")


# =============================================================================
# Cache Management Models
# =============================================================================

class CacheClearRequest(BaseModel):
    """Request to clear caches."""
    model: Optional[str] = Field(default=None, description="Model ID to clear caches for (all if omitted)")


class CacheClearResponse(BaseModel):
    """Response from cache clear operation."""
    deleted_count: int


# =============================================================================
# Admin API Models (Model Management)
# =============================================================================

class ScanConfigRequest(BaseModel):
    """PUT body for ``[scan]``. Every field optional -- absent = leave alone.

    Not a settings-table concern: these folders decide what the server
    SERVES (model_registry), so they live in heylook.toml beside the models,
    not in the operational [settings] table of the same file.
    """
    model_config = ConfigDict(extra="forbid")

    folders: Optional[List[str]] = Field(
        default=None,
        description="Directories to discover models from. Tilde paths are "
                    "expanded by the scanner. Order preserved, duplicates "
                    "dropped.",
    )
    scan_interval_seconds: Optional[int] = Field(
        default=None, ge=0,
        description="0 disables scanning entirely -- no periodic rescan AND "
                    "no load-time discovery.",
    )


class ScanConfigResponse(BaseModel):
    """``[scan]`` as saved, plus what it currently adds up to."""
    folders: List[str] = Field(default_factory=list)
    scan_interval_seconds: int = 900
    models_served: int = Field(
        default=0,
        description="Models the router serves after this change (heylook.toml "
                    "entries plus discovered) -- the observable consequence "
                    "of editing the folder list.",
    )
    warning: Optional[str] = Field(
        default=None, description="Saved, but the router reload failed.")


def _validate_http_chat_template_source(cfg: Optional[Dict]) -> None:
    """Enforce keyword-only values for ``chat_template_source`` over HTTP (OD-1)."""
    if not isinstance(cfg, dict) or "chat_template_source" not in cfg:
        return
    val = cfg["chat_template_source"]
    if val is None:
        return
    if not isinstance(val, str) or val.strip() not in CHAT_TEMPLATE_SOURCE_KEYWORDS:
        raise ValueError(
            "chat_template_source over HTTP accepts only 'auto', 'jinja', "
            "'tokenizer_config', or 'chat_template_json'; filesystem paths "
            "must be configured in heylook.toml"
        )


class ModelCreateRequest(BaseModel):
    """Create a new explicit model entry in heylook.toml over HTTP.

    Refuses ``FILE_ONLY_FIELDS`` with 422 just like ``ModelUpdateRequest``:
    subprocess paths, arbitrary argv, external template paths, and cluster
    peers are file-only and must never be writable over HTTP.
    """
    model_config = ConfigDict(extra="forbid")

    id: str
    provider: Literal["mlx", "gguf"]
    config: Dict
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    capabilities: Optional[List[str]] = None
    kind: Optional[Literal["chat", "embedding", "stt", "tts"]] = None

    @model_validator(mode="after")
    def _refuse_file_only_fields(self):
        refused = sorted(FILE_ONLY_FIELDS & set(self.config or {}))
        if refused:
            raise ValueError(
                f"{', '.join(refused)} cannot be set over HTTP. "
                "Configure them in heylook.toml instead.")
        _validate_http_chat_template_source(self.config)
        return self


class ModelUpdateRequest(BaseModel):
    """Partial update to model config.

    extra="forbid": a config key sent at the TOP level (`{"ctx_size": ...}`
    instead of `{"config": {"ctx_size": ...}}`) used to validate, get ignored
    by the fixed top-level key list, and return 200 with nothing changed --
    the silent-drop class this repo rejects elsewhere (the preset->sampler
    guard). Now it 422s naming the key.
    """
    model_config = ConfigDict(extra="forbid")

    description: Optional[str] = None
    tags: Optional[List[str]] = None
    capabilities: Optional[List[str]] = None
    config: Optional[Dict] = Field(default=None, description="Provider-specific config updates")

    @model_validator(mode="after")
    def _refuse_file_only_fields(self):
        refused = sorted(FILE_ONLY_FIELDS & set(self.config or {}))
        if refused:
            raise ValueError(
                f"{', '.join(refused)} cannot be set over HTTP. "
                "Configure them in heylook.toml instead.")
        _validate_http_chat_template_source(self.config)
        return self


class ModelValidateRequest(BaseModel):
    """Validate a model config without saving."""
    id: str
    provider: str
    config: Dict
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class AdminValidationResult(BaseModel):
    """Result of config validation."""
    valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class ModelStatusResponse(BaseModel):
    """Runtime status of a model."""
    loaded: bool = Field(..., description="Whether model is currently in LRU cache")
    memory_mb: Optional[float] = Field(default=None, description="Memory usage in MB (if loaded)")
    context_used: Optional[int] = Field(default=None, description="Tokens currently in context")
    context_capacity: Optional[int] = Field(default=None, description="Maximum context window")
    memory_source: Optional[str] = Field(
        default=None, description="What memory_mb measures (see ModelMetrics)")
    requests_active: Optional[int] = Field(
        default=None, description="Generations in flight on this model (null when not loaded)")
    requests_queued: Optional[int] = Field(
        default=None,
        description="Requests queued at the generation gate, which is process-wide: "
                    "they may be for another loaded model (null when not loaded)")


class AdminModelResponse(BaseModel):
    """Full model config for admin API responses."""
    id: str
    provider: str
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    config: Dict = Field(default_factory=dict)
    loaded: bool = False
    # requires_reload keys whose saved value differs from what the LOADED
    # process was built with (router.stale_reload_fields -- server-derived,
    # so a UI's "reload to apply" marker survives remounts and other tabs).
    # Always [] for unloaded models.
    source: Literal["config", "discovered"] = Field(
        default="config",
        description="Where this model comes from. 'config' = a heylook.toml "
                    "[[models]] entry. 'discovered' = found under "
                    "[scan].folders with no entry -- it is served all the "
                    "same, but it has no stored config, and the first edit "
                    "writes an entry for it.",
    )
    # Every sampler key's value for a request that says nothing, from the
    # cascade itself (samplers.sampler_defaults). ONE flat bag since v2.0.33 --
    # it was {"off":..., "on":...} while the anti-loop overlay moved a value
    # off the thinking switch. The settings panel labels blank fields with
    # these instead of the word "auto".
    sampler_defaults: Dict[str, Any] = Field(default_factory=dict)
    # Where each of those came from: "model" (this model's own settings),
    # "vendor" (generation_config.json / the GGUF header) or "default"
    # (heylook's floor). The panel says so beside the value.
    sampler_sources: Dict[str, str] = Field(default_factory=dict)
    stale_reload_fields: List[str] = Field(default_factory=list)
    # Not typed as EngineDescription here: config.py sits below the providers
    # package, and the route validates it on the way out (the engine block is
    # built by capabilities.derived_model_facts). Its schema is documented in
    # api_contract.md and providers/contract.py.
    engine: Dict[str, Any] = Field(
        default_factory=dict,
        description="The engine contract (providers/contract.py): runtime "
                    "(mlx-vlm|llama.cpp), context (length from the "
                    "files; running from the process), the template in force, "
                    "and every setting as {value, configured, auto, reason, "
                    "provenance, effect}. Every value carries its provenance. "
                    "The same object /v1/models carries. Replaces the "
                    "top-level effective_loader, context_length and "
                    "context_running (v2.0.73).",
    )
    thinking_default: bool = Field(
        default=False,
        description="What thinking resolves to for this model when a request "
                    "says nothing about it: the sampling cascade's own answer "
                    "for an empty request (`config.enable_thinking`, else "
                    "whether the model can think at all). DERIVED -- answered for unloaded "
                    "models -- and the value a UI's 'model default' choice "
                    "actually means. False for a model without the thinking "
                    "capability.",
    )
    warning: Optional[str] = Field(
        default=None,
        description="Non-fatal config reload warning returned on write routes when applicable.",
    )


class AdminModelListResponse(BaseModel):
    """Response for listing all model configs."""
    models: List[AdminModelResponse] = Field(default_factory=list)
    total: int = 0


class ChatTemplateResponse(BaseModel):
    """What chat template a model resolves to, and whether an edit reaches it.

    Answers for models that are NOT resident -- the prompt format a model will
    load with is exactly the thing worth seeing before loading it -- so every
    field here comes from files, never from a running process. The one
    exception is ``stale``, which needs a loaded model to mean anything and is
    ``null`` without one.
    """
    model_id: str
    provider: str
    template: Optional[str] = Field(
        default=None, description="The resolved template body, or null if the model has none.")
    origin: str = Field(
        description="Which rung of the ladder produced it -- the same phrase the load log uses.")
    override_present: bool = False
    override_path: Optional[str] = Field(
        default=None, description="Where the override lives, whether or not it exists yet.")
    writable: bool = Field(
        default=False, description="Whether the model folder accepts a write.")
    inert_reason: Optional[str] = Field(
        default=None,
        description=("Set when an override exists but something outranks it. An "
                     "editor whose writes go nowhere is worse than no editor, so "
                     "this is a field rather than a note."))
    override_template: Optional[str] = Field(
        default=None,
        description=("The override file's OWN body, whether or not it won. "
                     "`template` is what the model RENDERS with; these differ "
                     "exactly when an override exists but lost the ladder, and "
                     "an editor must show this one -- otherwise a rejected "
                     "template is unreadable from the surface that wrote it."))
    stale: Optional[bool] = Field(
        default=None,
        description=("True when the LOADED model renders with something other than "
                     "what is on disk now (edited since load -- reload to apply). "
                     "null when the model is not loaded, which is NOT the same as false."))
    refused_shapes: List[str] = Field(
        default_factory=list,
        description=("Conversation shapes the template just written REFUSES to render. "
                     "Empty on every read path -- only a write validates, and an empty "
                     "list there means it rendered them all. A refused shape is legal "
                     "and does not block the write, but it is the thing worth seeing: "
                     "a template that raises on a system message saves cleanly and then "
                     "fails at generation for every conversation that has a system "
                     "prompt, which is the default."))
    prefix_stable: Optional[bool] = Field(
        default=None,
        description=("Whether each turn's prompt extends the previous one's, as a "
                     "prompt cache needs (plan W3's lint). false = every turn "
                     "re-processes history, `prefix_note` says where; null = could "
                     "not be told. A warning, never a refusal."))
    prefix_note: Optional[str] = None
    replay_stable: Optional[bool] = Field(
        default=None,
        description=("With `preserve_thinking` on (\"Prior turns' thinking: Include\"), "
                     "whether earlier thinking replays byte for byte after the server "
                     "parses it out, so the next turn can reuse the cache "
                     "(chat_template_files.thinking_replay_stability). false = every "
                     "Include turn re-reads the previous turn's thinking, `replay_note` "
                     "says where; null = the template never replays thinking on plain "
                     "turns, or it could not be told. Costs only Include turns, so it "
                     "is reported apart from `prefix_stable`. A warning, never a refusal."))
    replay_note: Optional[str] = None
    engine_gaps: Optional[List[str]] = Field(
        default=None,
        description=("gguf only: method calls in `template` that llama-server's own "
                     "template engine does not implement (`.isalpha() at line 92`). "
                     "Each is a 500 on any request whose input reaches it, and only "
                     "then, so a template can look fine until one does. A static "
                     "scan, on every read. [] = none found; null = not a gguf model, "
                     "or the template does not parse. A warning, never a refusal."))
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=("Every copy of the template present for this model (plan W3), "
                     "in ladder order: {source, file, sha256, in_force, provenance "
                     "(downloaded | modified since download | no download record | "
                     "heylook override | explicit path | embedded), download_commit, "
                     "prefix_stable, prefix_note, replay_stable, replay_note, thinking, summary, "
                     "template}. `thinking` is "
                     "what that copy would offer in force (engine.thinking's shape); "
                     "`summary` is the concise one-line description from a leading Jinja comment. "
                     "An editor can start an override from any of them."))
    notes: List[str] = Field(default_factory=list)


class ChatTemplateUpdateRequest(BaseModel):
    """Write a model's chat-template override."""
    template: str = Field(
        description="The jinja body. Validated before anything touches disk.")


class ChatTemplatePreviewRequest(BaseModel):
    """CPU-render a sample conversation through a candidate or in-force template."""
    template: Optional[str] = Field(
        default=None,
        description="Candidate jinja body to preview. Omit to preview the in-force template.")
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description="Optional preserve_thinking override for the sample preview.")
    reasoning_effort: Optional[str] = Field(
        default=None,
        description="Optional thinking depth override for the sample preview (applied under the template's detected depth variable when thinking is on).")


class ChatTemplatePreviewResponse(BaseModel):
    """Rendered sample prompt (thinking off/on), token/char deltas, diff vs vendor, and badges."""
    off: Optional[str] = None
    on: Optional[str] = None
    off_chars: Optional[int] = None
    on_chars: Optional[int] = None
    off_tokens: Optional[int] = None
    on_tokens: Optional[int] = None
    baseline_source: Optional[str] = None
    delta_off_chars: Optional[int] = None
    delta_on_chars: Optional[int] = None
    delta_off_tokens: Optional[int] = None
    delta_on_tokens: Optional[int] = None
    diff_off: Optional[str] = None
    diff_on: Optional[str] = None
    badges: List[str] = Field(default_factory=list)
    preserve_thinking_supported: bool = False
    preserve_thinking_default: Optional[bool] = None
    reasoning_effort_supported: bool = False
    reasoning_effort_values: List[str] = Field(default_factory=list)
    off_error: Optional[str] = None
    on_error: Optional[str] = None
    error: Optional[str] = None


class PrefixSnapshotExportRequest(BaseModel):
    """Export the active cached prefix from a loaded MLX model to disk."""
    filename: str = Field(
        default="prefix_snapshot.safetensors",
        description="Basename for the exported `.safetensors` file written inside the model folder.",
    )
    pin: bool = Field(
        default=True,
        description="Also set `prefix_snapshot_path` in the model's `model.heylook.toml` so it preloads on next load.",
    )


class PrefixSnapshotExportResponse(BaseModel):
    """Result of exporting a live MLX prefix cache entry to a `.safetensors` file."""
    filename: str
    tokens: int
    layers: int
    has_drafter: bool = Field(default=False)
    file_bytes: int
    backend: str
    pinned: bool = Field(default=False)
    model: Optional[AdminModelResponse] = Field(default=None)
    warning: Optional[str] = Field(default=None)


class FitRequest(BaseModel):
    """Evaluate whether a model (with candidate config edits) fits memory.

    ``config_overrides`` are applied over the STORED config before sizing --
    the editor can ask about an unsaved candidate. ``null`` on a key means
    reset-to-default (drop the stored value), matching the PATCH contract.
    Keys that don't affect sizing are ignored, not rejected: this endpoint
    answers "does it fit", not "is it valid" (that's /validate).
    """
    config_overrides: Dict = Field(default_factory=dict)
    headroom_gb: float = Field(default=8.0, ge=0, le=256,
                               description="GiB to leave for KV cache + compute buffers")


class FitLineResponse(BaseModel):
    """One ceiling's row of the fit table."""
    ceiling: str   # reclaimable_ram | metal_working_set | metal_max_buffer
    verdict: str   # pass | warn | fail
    need_gb: float
    have_gb: float
    note: str = ""


class FitResponse(BaseModel):
    """Server-computed fit verdict (heylook_llm.ram_fit) -- the UI renders
    this and NEVER computes fit client-side. ``hard_working_set`` is the
    provider-derived engine asymmetry: over the Metal working set is FAIL
    for MLX (refuses above the recommendation) but WARN for gguf
    (llama.cpp loads past it and degrades into paging)."""
    weights_gb: float
    headroom_gb: float
    reclaimable_gb: float
    working_set_gb: Optional[float] = None   # None off Metal
    max_buffer_gb: Optional[float] = None
    sysctl_wired_mb: Optional[int] = None
    # Set ONLY while iogpu.wired_limit_mb is at its OS default (0) AND the
    # working set is exceeded; once raised, the ceiling is a deliberate
    # choice and the hint would be noise. The UI shows the sysctl line iff
    # this is non-null.
    sysctl_suggest_mb: Optional[int] = None
    kv_headroom_gb: Optional[float] = None   # working set minus weights
    # kv_headroom_gb under ram_fit.THIN_HEADROOM_GB: the gguf provider spawns
    # with llama-server's own micro-batch rather than the larger auto value,
    # and a decode-time Metal OOM at full context is a live possibility. The
    # UI says so; sysctl_suggest_mb carries the remedy while it applies.
    headroom_thin: bool = False
    hard_working_set: bool
    verdict: str                             # pass | warn | fail (worst line)
    lines: List[FitLineResponse] = Field(default_factory=list)
    sizing_notes: List[str] = Field(default_factory=list)
