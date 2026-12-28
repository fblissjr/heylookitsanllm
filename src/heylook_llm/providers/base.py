# src/heylook_llm/providers/base.py
import inspect
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Generator, Dict, Optional
from ..config import ChatRequest, ModelMetrics


@dataclass(slots=True, frozen=True)
class CacheReport:
    """What one request reused of its prompt (plan W5), on every engine.

    ``prompt_tokens`` is the WHOLE prompt and ``cached_tokens`` the part
    reused from a previous request; processed is the difference. Engines
    count differently at the source (mlx-lm is handed only the uncached tail;
    llama-server reports the whole prompt beside its cached count), so each
    provider normalizes into this shape at its boundary and nothing
    downstream re-derives it.

    ``outcome``: "reused" (some of the prompt came from cache), "miss" (the
    engine could reuse but nothing matched), "ineligible" (this request could
    not reuse at all; ``reason`` says why).

    ``cause`` is the machine-readable why, set when one is known: an MLX
    miss's (``memory``, ``cold``, ``new_image_set``; vlm_engine.cache_report), or on gguf
    ``cold`` / ``no_common_prefix`` / ``probable_*`` from the cache witness
    (llama_cache_witness.py). A ``probable_`` cause is inferred, not
    reported by the engine. ``reason`` is the same thing as a sentence.
    """

    prompt_tokens: int
    cached_tokens: int
    outcome: str
    reason: Optional[str] = None
    cause: Optional[str] = None
    vision_cached_images: Optional[int] = None
    vision_total_images: Optional[int] = None
    vision_feature_hits: Optional[int] = None
    vision_prefix_skipped: Optional[int] = None

    @property
    def processed_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    def to_wire(self) -> dict:
        out = {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "processed_tokens": self.processed_tokens,
            "outcome": self.outcome,
            "cause": self.cause,
            "reason": self.reason,
        }
        if self.vision_total_images is not None:
            out["vision_cached_images"] = self.vision_cached_images
            out["vision_total_images"] = self.vision_total_images
            if self.vision_feature_hits is not None:
                out["vision_feature_hits"] = self.vision_feature_hits
            if self.vision_prefix_skipped is not None:
                out["vision_prefix_skipped"] = self.vision_prefix_skipped
        return out


@dataclass(slots=True, frozen=True)
class SpecReport:
    """Speculative decoding for one request (plan W5), CUMULATIVE totals.

    ``drafted`` (tokens the drafter proposed) is populated on gguf and MLX
    B=1 MTP runs; ``emitted`` (tokens this request produced while drafting)
    on both. ``acceptance_rate`` = accepted / drafted and ``draft_share`` =
    accepted / emitted are therefore separate fields -- one
    ``draft_acceptance`` name used to carry either, depending on the engine.
    ``rounds``, ``accept_hist``, ``block_size``, ``round_emitted``,
    ``full_rounds``, ``hit_cap_rounds``, and ``rounds_per_second`` are
    in-process telemetry fields (wire exposure lands in Stage 6).
    """

    accepted: int
    drafted: Optional[int] = None
    emitted: Optional[int] = None
    rounds: Optional[int] = None
    accept_hist: Optional[tuple[tuple[int, int], ...]] = None
    block_size: Optional[int] = None
    round_emitted: Optional[int] = None
    full_rounds: Optional[int] = None
    hit_cap_rounds: Optional[int] = None
    rounds_per_second: Optional[float] = None

    @property
    def tokens_per_round(self) -> Optional[float]:
        """Average tokens emitted per speculative round (excludes prefill bonus token)."""
        if not self.rounds or self.rounds <= 0:
            return None
        if self.round_emitted is not None:
            return self.round_emitted / self.rounds
        return (self.accepted + self.rounds) / self.rounds

    @property
    def hit_cap_rate(self) -> Optional[float]:
        """Fraction of full-width speculative rounds that accepted every drafted token."""
        if (
            self.full_rounds
            and self.full_rounds > 0
            and self.hit_cap_rounds is not None
        ):
            return self.hit_cap_rounds / self.full_rounds
        return None

    def to_wire(self) -> dict:
        out: dict[str, Any] = {
            "drafted": self.drafted,
            "accepted": self.accepted,
            "emitted": self.emitted,
            "acceptance_rate": (self.accepted / self.drafted) if self.drafted else None,
            "draft_share": (self.accepted / self.emitted) if self.emitted else None,
        }
        if self.rounds is not None:
            out["rounds"] = self.rounds
        if self.block_size is not None:
            out["block_size"] = self.block_size
        tpr = self.tokens_per_round
        if tpr is not None:
            out["tokens_per_round"] = round(tpr, 3)
        if self.rounds_per_second is not None:
            out["rounds_per_second"] = round(self.rounds_per_second, 2)
        hcr = self.hit_cap_rate
        if hcr is not None:
            out["hit_cap_rate"] = round(hcr, 3)
        return out


@dataclass(slots=True, frozen=True)
class DecodingReport:
    """Active decoding modifiers and draft-skip status for one request.

    Content-free (numbers and enum tokens only) so it is safe to persist in
    ``db.message_stats`` alongside timing telemetry.
    """

    layer_contrast: Optional[float] = None
    layer_contrast_ref_layer: Optional[int] = None
    draft_blocked: Optional[str] = None
    thinking_loop_guard: Optional[str] = None
    thinking_loop_broken_at: Optional[int] = None

    @property
    def has_any(self) -> bool:
        return any(
            v is not None
            for v in (
                self.layer_contrast,
                self.draft_blocked,
                self.thinking_loop_guard,
                self.thinking_loop_broken_at,
            )
        )

    def to_wire(self) -> dict:
        out: dict[str, Any] = {}
        if self.layer_contrast is not None:
            out["layer_contrast"] = self.layer_contrast
        if self.layer_contrast_ref_layer is not None:
            out["layer_contrast_ref_layer"] = self.layer_contrast_ref_layer
        if self.draft_blocked is not None:
            out["draft_blocked"] = self.draft_blocked
        if self.thinking_loop_guard is not None:
            out["thinking_loop_guard"] = self.thinking_loop_guard
        if self.thinking_loop_broken_at is not None:
            out["thinking_loop_broken_at"] = self.thinking_loop_broken_at
        return out


@dataclass(slots=True, frozen=True)
class SamplingReport:
    """Effective sampler values, winning cascade layer per key, and non-fatal drops.

    Content-free (numbers, booleans, and short enum/layer strings) so it is safe
    to emit on ``performance.sampling`` and persist in ``db.message_stats``.
    """

    values: dict[str, Any]
    sources: dict[str, str]
    dropped: tuple[dict[str, str], ...] = ()

    def to_wire(self) -> dict:
        out: dict[str, Any] = {
            "values": dict(self.values),
            "sources": dict(self.sources),
        }
        if self.dropped:
            out["dropped"] = [dict(d) for d in self.dropped]
        return out


@dataclass(slots=True)
class GenerationChunk:
    """The one chunk type providers yield -- heylook-owned, engine-neutral.

    Replaces the de-facto contract of duck-typing mlx-lm's GenerationResponse
    (plus three runtime-patched attrs). slots=True is deliberate: attaching
    undeclared attributes was the old extension mechanism and must now fail
    loudly -- new telemetry gets a FIELD here, consumed in
    perf_collector.ChunkTelemetry.absorb(), not an attr-patch at a call site.

    ``thinking`` carries PRE-SPLIT reasoning from engines that separate it
    before it reaches us (llama-server's reasoning_content). Consumers route
    it straight to the thinking channel; the reasoning parsers only ever see
    ``text``. MLX providers never set it (their reasoning arrives inline in
    ``text`` and is split by the parser stack).

    Errors are NOT chunks -- providers raise GenerationFailed (see below),
    so there is no error flag.
    """

    text: str = ""
    token: Optional[int] = None
    thinking: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory: float = 0.0
    queue_wait_ms: float = 0.0
    # Per-request reports (plan W5). None = this chunk does not carry one;
    # ChunkTelemetry.absorb latches the latest not-None value. MLX stamps the
    # cache report on the first chunk (it has no speculative decoding since
    # plan W10); llama-server reports both on its final usage/timings frames.
    cache: Optional[CacheReport] = None
    spec: Optional[SpecReport] = None
    decoding: Optional[DecodingReport] = None
    sampling: Optional[SamplingReport] = None

    @classmethod
    def from_engine(cls, r: Any) -> "GenerationChunk":
        """Duck-convert an engine chunk -- absent attributes take defaults."""
        return cls(
            text=getattr(r, "text", "") or "",
            token=getattr(r, "token", None),
            finish_reason=getattr(r, "finish_reason", None),
            prompt_tokens=getattr(r, "prompt_tokens", 0) or 0,
            generation_tokens=getattr(r, "generation_tokens", 0) or 0,
            prompt_tps=getattr(r, "prompt_tps", 0.0) or 0.0,
            generation_tps=getattr(r, "generation_tps", 0.0) or 0.0,
            peak_memory=getattr(r, "peak_memory", 0.0) or 0.0,
        )


class GenerationFailed(RuntimeError):
    """Generation could not complete; the message is safe to show the client.

    RAISED by provider generators (mid-iteration) instead of yielding error
    text as chunks -- so every consumer, including ones written later, fails
    loudly by default rather than silently concatenating error text into
    results (the bug that had the since-removed RLM reasoning over "Error: MLX
    generation failed..." as if the model said it). API routes translate: HTTP 500
    (or 503 when ``is_oom=True``) non-streaming, an SSE error payload when
    headers are already out.
    """

    def __init__(self, message: str = "", *, is_oom: bool = False):
        super().__init__(message)
        self.is_oom = bool(is_oom)


class InvalidGenerationRequest(GenerationFailed):
    """The CLIENT's request can never succeed on this model (e.g. images sent
    to a text-only model). Routes translate to HTTP 400, not 500. Subclasses
    GenerationFailed so consumers may catch the base class alone."""


class BaseProvider(ABC):
    """Abstract base class for all model backends."""

    # Registry name of this backend ("mlx", "gguf", ...). A CLASS
    # attribute so neutral code (router teardown, telemetry's dim_model)
    # never has to sniff type names -- the pre-7a state was a `provider`
    # attr nobody set, which made the router's MLX cache-clear dead code.
    provider_name: str = ""

    # Neutral capability defaults. MLX overrides these per-instance after
    # load; other providers keep the defaults unless they have the concept.
    is_vlm: bool = False
    # The model's context window in tokens, from the ONE resolver the admin
    # row and /v1/models also read (capabilities.model_context_length), so
    # the number a client is shown is the number the provider enforces.
    # None = unknown (no guard). Set at load by providers that have one.
    context_length: Optional[int] = None

    # Does render_prompt() represent MEDIA in the string it returns? gguf
    # does (llama-server rewrites an image part into a positional media
    # marker, which is part of the render); the MLX text strategy strips
    # images entirely, so its preview is the text template alone. A caller
    # showing that string to a human has to SAY which it got -- a preview
    # that quietly omits the picture reads as "no image will be sent",
    # which is the opposite of the truth. Asked of the provider rather than
    # switched on a provider NAME in the route, so a new backend answers
    # for itself instead of defaulting into a wrong claim.
    render_prompt_represents_media: bool = False

    # The chat template body this provider actually LOADED WITH, set at load
    # and never after. Both engines bind the template at load (MLX installs it
    # on the tokenizer, gguf passes a file at spawn), so editing the file on
    # disk changes nothing until a reload, and no config field moves. The
    # router compares it with the file a respawn would use and reports
    # `chat_template` in `stale_reload_fields` (since 2026-09-25); the
    # template editor's "saved, reload to apply" reads the same comparison.
    # None means "not known", which is every unloaded model.
    loaded_chat_template: Optional[str] = None

    def __init_subclass__(cls, **kwargs):
        """Refuse, at class creation, an `unload` that cannot take `drain`.

        The contract below says an override MUST accept it. Prose did not
        hold: a subclass declaring plain `unload(self)` raises TypeError
        inside `__del__`, where Python SWALLOWS it, prints one "Exception
        ignored while calling deallocator" line and DOES NOT UNLOAD. Two test
        doubles sat in that state for a session with every suite green,
        because nothing anywhere could go red on it. This is the derive-
        rather-than-document rule the repo applies to its constant lists,
        pointed at a signature: the wrong thing now fails to import.

        ITS BOUNDARY: this is a check on the SIGNATURE, not the behaviour. A
        `**kwargs` override passes and may still swallow `drain` -- which is
        the accept-and-ignore shape `LlamaServerProvider` shipped for a
        release. No signature check can see that; only a caller can.
        """
        super().__init_subclass__(**kwargs)
        unload = cls.__dict__.get("unload")
        if unload is None:
            return  # inherits a conforming one
        params = inspect.signature(unload).parameters
        drain = params.get("drain")
        # BY KEYWORD, because that is how __del__ passes it. A positional-only
        # `unload(self, drain, /)` satisfies "drain in params" and still
        # raises the swallowed TypeError, so the membership test alone would
        # have signed off on the exact failure this exists to prevent.
        passable = {inspect.Parameter.KEYWORD_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD}
        if (drain is not None and drain.kind in passable) or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return
        raise TypeError(
            f"{cls.__module__}.{cls.__qualname__}.unload must accept `drain` "
            "(`def unload(self, *, drain: bool = True)`) -- BaseProvider.__del__ "
            "passes it, and a signature that cannot take it makes the destructor "
            "raise a TypeError Python swallows, silently never unloading."
        )

    def __init__(self, model_id: str, config: Dict, verbose: bool):
        self.model_id = model_id
        self.config = config
        self.verbose = verbose
        from heylook_llm.embedding_models import embedding_info
        self._embedding = embedding_info(self.provider_name, config)
        # How many generations are in flight on this provider RIGHT NOW.
        #
        # Lives here, not in a subclass, because the router needs one question
        # it can ask any provider before tearing a model down -- and tearing a
        # model down mid-generation is unsafe in a DIFFERENT way per backend:
        # MLX frees weights under a live Metal command buffer, llama-server
        # gets SIGTERMed out from under an open HTTP stream. The count used to
        # exist only on MLXProvider, so a guard built on it silently covered
        # half the app -- and the uncovered half (gguf) was the one with no
        # protection of its own.
        self._active_generations = 0
        self._active_lock = threading.Lock()
        self._lease_holders = 0
        self._lifecycle_state = "ready"  # "ready" -> "draining" -> "unloaded"
        self._lifecycle_cv = threading.Condition(self._active_lock)

    def _ensure_lifecycle(self) -> None:
        """Lazy init for test doubles constructed via ``__new__`` without ``__init__``."""
        if not hasattr(self, "_active_lock"):
            self._active_lock = threading.Lock()
        if not hasattr(self, "_active_generations"):
            self._active_generations = 0
        if not hasattr(self, "_lease_holders"):
            self._lease_holders = 0
        if not hasattr(self, "_lifecycle_state"):
            self._lifecycle_state = "ready"
        if not hasattr(self, "_lifecycle_cv") or getattr(self._lifecycle_cv, "_lock", None) is not self._active_lock:
            self._lifecycle_cv = threading.Condition(self._active_lock)

    @property
    def embedding(self):
        return getattr(self, "_embedding", None)

    @property
    def active_generations(self) -> int:
        self._ensure_lifecycle()
        with self._active_lock:
            return self._active_generations

    @property
    def lifecycle_state(self) -> str:
        self._ensure_lifecycle()
        with self._active_lock:
            return self._lifecycle_state

    def is_alive(self) -> bool:
        """True while this provider is ready to serve requests (overridden by subprocess backends)."""
        return self.lifecycle_state == "ready"

    @contextmanager
    def acquire_lease(self, *, op: str = "generation"):
        """Hold a refcounted provider lease; rejects entry once ``draining`` or ``unloaded``."""
        self._ensure_lifecycle()
        with self._active_lock:
            if self._lifecycle_state != "ready":
                raise GenerationFailed(
                    f"Model '{getattr(self, 'model_id', '?')}' is unloading ({op} rejected)"
                )
            self._lease_holders += 1
        try:
            yield
        finally:
            with self._active_lock:
                self._lease_holders = max(0, self._lease_holders - 1)
                if self._lease_holders == 0 and self._active_generations == 0:
                    self._lifecycle_cv.notify_all()

    def begin_drain(
        self,
        *,
        timeout: float = 30.0,
        extra_busy_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Transition ``ready -> draining`` and wait for leases + active ops to finish."""
        self._ensure_lifecycle()
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._active_lock:
            if self._lifecycle_state == "ready":
                self._lifecycle_state = "draining"
            while True:
                busy = self._lease_holders > 0 or self._active_generations > 0
                if not busy and extra_busy_check is not None:
                    busy = bool(extra_busy_check())
                if not busy:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                wait_for = min(remaining, 0.05) if extra_busy_check is not None else remaining
                self._lifecycle_cv.wait(timeout=wait_for)

    def mark_unloaded(self) -> None:
        """Mark provider ``unloaded`` after teardown and wake any lifecycle waiters."""
        self._ensure_lifecycle()
        with self._active_lock:
            self._lifecycle_state = "unloaded"
            self._lifecycle_cv.notify_all()

    @contextmanager
    def generation_active(self):
        """Count one in-flight generation for as long as the block runs.

        Wrap the GENERATOR BODY, not the call that returns it: providers hand
        back a generator, and what must be counted is the span during which it
        can still be pulled from. A generator's finally runs on exhaustion,
        on close(), and on an abort that closes it, so the count follows the
        real lifetime.
        """
        self._ensure_lifecycle()
        with self._active_lock:
            self._active_generations += 1
        try:
            yield
        finally:
            with self._active_lock:
                self._active_generations = max(0, self._active_generations - 1)
                if self._lease_holders == 0 and self._active_generations == 0:
                    self._lifecycle_cv.notify_all()

    def describe_observed(self):
        """The engine contract's observed half (providers/contract.py): what
        this loaded provider decided, read back from fields set at load. No
        call into the engine and no lock -- a model listing must never wait
        on a generation. The default reports only the template body; each
        engine adds what it records."""
        from .contract import Observed
        return Observed(loaded_template=self.loaded_chat_template)

    def template_info(self):
        """Chat-template metadata (ModelTemplateInfo) for reasoning-parser
        selection, or None when the provider owns templating/splitting
        itself -- None routes the parser stack to pass-through, which is
        exactly right for engines that pre-split reasoning (chunk.thinking).
        """
        return getattr(self, "_template_info", None)

    def added_tokens(self) -> frozenset:
        """Every token the model's tokenizer adds on top of its vocabulary,
        special or not (turn markers, `<think>`, tool tags): what a prompt
        preview highlights. From the tokenizer files the template info read;
        an engine with no template info answers from its own files."""
        return getattr(self.template_info(), "added_tokens", None) or frozenset()

    @property
    def thinking_capable(self) -> bool:
        """Whether this model can think at all -- the served ``thinking``
        capability, answered from what the provider holds. The cascade's
        last fallback for the thinking switch (v1.79.62), so every caller
        of ``resolve_effective_sampling`` on this provider must pass THIS,
        never re-derive it. gguf reads its config's ``supports_thinking``;
        MLX overrides with its template probe."""
        return bool(self.config.get("supports_thinking"))

    def render_prompt(self, request: ChatRequest) -> str:
        """The EXACT prompt string this provider would build for ``request``
        -- special tokens, role markers, thinking blocks and any open turn
        included -- without generating. What a "show me what the model sees"
        surface renders. Templating only: no forward pass, no gate. Raises
        ``GenerationFailed`` when the model is not loaded (templating needs
        the tokenizer or the live llama-server) and ``NotImplementedError``
        for a provider with no prompt (embeddings)."""
        raise NotImplementedError(f"{self.provider_name} has no chat prompt to render")

    def effective_thinking(self, request: ChatRequest) -> bool:
        """Whether THIS request's prompt is built with thinking on.

        The provider is the only thing that knows how it built the prompt, so
        it is the only honest answer to the question the reasoning parser has
        to ask before it can be armed. Callers must not re-derive it.

        This exists because they did. The parser used to resolve the flag
        itself from the RAW request while the prompt was templated from the
        CASCADE OUTPUT -- two readings of one decision, differing by the whole
        sampler layer. A model whose config turned thinking on therefore built
        a thinking prompt and armed a content-state parser, and on a
        ``prefills_thinking`` template
        (Qwen3.5 pre-fills an unclosed ``<think>``) the model's output starts
        inside the block -- the entire reasoning trace lands in content. Same
        failure as v1.34.64, reachable again through a different door.

        Deriving from the shared cascade means the answer cannot disagree with
        what the provider actually sent: gguf's payload builder and MLX's
        template application both read the same resolved value. The vendor
        layer can never contribute here (VENDOR_SAMPLING_KEYS is numeric-only),
        so the base implementation needs no per-provider override.
        """
        from ..samplers import resolve_effective_sampling

        return bool(resolve_effective_sampling(
            request, self.config, thinking_capable=self.thinking_capable,
        ).get("enable_thinking"))

    def tool_extractor(self, tools: Optional[list[dict]]):
        """Return a post-thinking ``ToolCallStreamFilter`` when the engine emits
        tool calls inline in text (MLX), or ``None`` when the engine parses them
        natively into ``GenerationChunk.tool_calls`` (GGUF/llama-server)."""
        return None

    @abstractmethod
    def load_model(self):
        raise NotImplementedError

    def embed(self, request, abort_event=None):
        """Execute one bounded embedding request under the existing GPU gate."""
        from .common.embedding import (
            check_cancel,
            clear_mlx_cache_best_effort,
            finish,
            is_oom_error,
            resolved_items,
        )
        if not self.embedding:
            raise InvalidGenerationRequest(f"{self.model_id} is not a supported embedding model")
        if request.dimensions is not None and request.dimensions not in self.embedding["dimensions"]:
            raise InvalidGenerationRequest(f"Unsupported dimensions: {request.dimensions}")
        vision_tokens = getattr(request, "vision_tokens", None)
        if vision_tokens is not None:
            allowed_vt = self.embedding.get("vision_tokens") or []
            if vision_tokens not in allowed_vt:
                raise InvalidGenerationRequest(
                    f"Unsupported vision_tokens: {vision_tokens}; choose {allowed_vt}"
                    if allowed_vt else f"{self.model_id} does not support vision_tokens"
                )
        self.check_capacity()
        check_cancel(abort_event)
        with resolved_items(request, self.embedding, abort_event) as items:
            with self.generation_active():
                self._gen_gate.acquire(cancel_check=abort_event.is_set if abort_event is not None else None)
                try:
                    check_cancel(abort_event)
                    if self.provider_name == "mlx":
                        from .mlx_embeddings import embed
                        if vision_tokens is not None:
                            vectors, tokens = embed(self, items, abort_event, vision_tokens=vision_tokens)
                        else:
                            vectors, tokens = embed(self, items, abort_event)
                    else:
                        from .gguf_embeddings import embed
                        vectors, tokens = embed(self, items, abort_event)
                    return finish(request, self.embedding, vectors, tokens)
                except Exception as exc:
                    # Sweep MLX's Metal allocator on the pinned worker thread BEFORE
                    # releasing _gen_gate so cleanup completes before the next waiter
                    # enters (matches mlx_provider.py's teardown invariant).
                    if self.provider_name == "mlx" and is_oom_error(exc):
                        clear_mlx_cache_best_effort()
                    raise
                finally:
                    self._gen_gate.release()

    @abstractmethod
    def create_chat_completion(self, request: ChatRequest, abort_event=None) -> Generator:
        """Generate a completion. ``abort_event`` is an optional per-request
        cooperative cancel signal (set by the streaming layer on disconnect);
        implementations that don't support cancellation may ignore it."""
        raise NotImplementedError

    # Whether a warm can run in the background here: stopping partway keeps
    # what it finished, and it gives the engine up within one prefill step.
    background_warm = False

    def yield_background(self) -> bool:
        """Ask a background warm running here to stop; True when one was."""
        gate = getattr(self, "_gen_gate", None)
        return gate is not None and gate.ask_to_yield()

    def check_capacity(self) -> None:
        """Raise if the provider is too busy to accept another request.

        Called by HTTP entry points *before* starting generation so an
        overloaded provider can reject early with backpressure (HTTP 503)
        instead of letting the queue grow without bound. Default is a no-op
        (no admission limit). Providers that serialize generation (e.g. MLX)
        override this to raise ``ModelBusyError`` when their queue is full.
        An internal caller that must not be refused can skip this and queue.
        """

    def generation_queue_stats(self) -> Optional[Dict]:
        """Return a snapshot of the generation queue, or None if not serialized.

        Providers that gate generation (e.g. MLX) return a dict with
        ``active`` / ``waiting`` / ``max_waiting`` / ``capacity``. Used for 503
        backpressure headers and observability. Default None (no queue).
        """
        return None

    def get_metrics(self) -> Optional[ModelMetrics]:
        """
        Get current metrics for this model (context usage, memory, etc.).

        Returns:
            ModelMetrics if available, None if not supported by this provider.
        """
        return None

    # True when this engine has no way to empty its caches short of ending the
    # model; POST /v1/cache/clear then unloads it instead of calling clear_cache.
    CACHE_CLEARED_BY_UNLOAD = False

    def clear_cache(self) -> bool:
        """
        Clear any prompt/KV cache for this model.

        This is called when the context should be fully invalidated
        (e.g., explicit user request, major prompt structure change).

        Returns:
            True if cache was cleared, False if not supported or no cache exists.
        """
        return False

    def get_tokenizer(self):
        """Return the HF tokenizer, or None if unavailable.

        A vision model's processor carries it as ``.tokenizer``; a text
        model's "processor" (mlx-vlm's load) IS the tokenizer. Never
        ``._tokenizer``: that was mlx-lm's wrapper holding the HF tokenizer,
        and on an HF fast tokenizer it is the Rust backend, which resolves no
        eos set -- text models generated with an empty stop set (Qwen3)
        from v2.0.86 until v2.0.88.
        """
        processor = getattr(self, 'processor', None)
        if processor is None:
            return None
        if hasattr(processor, 'tokenizer'):
            return processor.tokenizer
        return processor if hasattr(processor, 'decode') else None

    def unload(self, *, drain: bool = True):
        """Optional method to explicitly release resources.

        `drain` is the CALLER saying whether it can afford to wait for
        in-flight work. Every deliberate teardown can, and must: releasing
        weights mid-decode faults Metal. `__del__` cannot -- see below.
        Implementations with nothing to wait for accept the argument and
        ignore it.

        AN OVERRIDE MUST ACCEPT ``drain`` -- enforced by
        ``__init_subclass__``, not by this paragraph, because the failure it
        describes is invisible: a subclass declaring plain ``unload(self)``
        raises TypeError inside the destructor, where Python swallows it,
        prints one ``Exception ignored while calling deallocator`` line to
        stderr, and DOES NOT UNLOAD. Two test doubles sat in that state for a
        session with every suite green. It is now a class-creation error.
        """
        pass

    def warmup(self) -> None:
        """Prime JIT caches so the first real request is fast.

        Default is a no-op. Providers that benefit (e.g. MLX models that
        JIT-compile Metal shaders per shape bucket) should override.

        Contract: implementations MUST swallow exceptions and log rather
        than propagate. Warmup is an optimization, not a correctness
        requirement; a warmup hiccup must never prevent the router from
        returning a usable provider. Callers may rely on this and omit
        their own try/except wrapper.
        """

    def __del__(self):
        # A DESTRUCTOR MUST NOT WAIT. This ran the full teardown, drain loop
        # and all, and MLXProvider's loop polls for up to 30s -- so a provider
        # collected while its active counter was non-zero stalled whatever
        # thread the GC happened to fire on. It was measured doing exactly
        # that in the test suite (from a counter one test forgot to reset),
        # but the hazard is here, not there: in the server, GC fires on any
        # thread, including one delivering tokens.
        #
        # `drain=False` means ONLY "do not wait, and make no engine calls on
        # the way out" -- both halves enforced by the implementations, not by
        # this comment. It CANNOT mean "keep the model loaded":
        # RETURNING EARLY FROM A DESTRUCTOR RETAINS NOTHING. `__del__` runs
        # during deallocation, so the weights are released when it returns,
        # whatever it decided -- measured 2026-09-08, against the claim this
        # comment used to make. What skipping buys is narrower and real: no
        # 30s poll, and no engine teardown call (`gc.collect()` +
        # `mx.clear_cache()`) issued from a thread we did not choose while
        # another may be mid-decode.
        #
        # So a provider collected mid-generation is a bug the destructor
        # CANNOT make safe -- it can only decline to make it worse, and say
        # so. A running generation holds a reference to its provider, so
        # reaching that branch at all means one was dropped.
        self.unload(drain=False)


def describe_oom_headroom(
    model_id: str,
    config: dict,
    *,
    engine_label: str,
    raw_error: str = "",
    hard_working_set: bool = False,
) -> str:
    """Enrich a Metal / GPU OOM failure with live working-set headroom and sysctl guidance.

    Shared by MLXProvider and LlamaServerProvider so both engines surface the
    same actionable diagnostic when unified-memory working set is exhausted.
    """
    from .. import ram_fit

    text = (
        f"{engine_label} compute error for '{model_id}' -- on Metal "
        f"this is almost always the GPU working set running out "
        f"(Insufficient Memory) at decode time"
    )
    try:
        report = ram_fit.fit_for_config(dict(config), hard_working_set=hard_working_set)
    except Exception:  # noqa: BLE001
        report = None
    if report is not None and report.kv_headroom_gb is not None:
        text += (
            f"; this model has {report.kv_headroom_gb:.1f} GiB of "
            f"working-set headroom for KV + compute at "
            f"{report.working_set_gb:.0f} GiB"
        )
        if report.sysctl_suggest_mb:
            text += (
                f". Raise the ceiling: sudo sysctl "
                f"iogpu.wired_limit_mb={report.sysctl_suggest_mb} "
                f"(scripts/gpu_wired_limit.sh persists it)"
            )
        if hard_working_set:
            text += ", or lower context_length / unload idle caches on this model"
        else:
            text += ", or lower ctx_size / n_ubatch on this model"
    elif raw_error:
        text += f" ({raw_error})"
    return text + "."
