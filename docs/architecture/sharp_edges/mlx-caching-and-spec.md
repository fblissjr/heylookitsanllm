# Sharp edges: MLX caching and speculative decoding

Part of [sharp_edges/](./README.md). Rules: [mlx.md](../../rules/mlx.md). General MLX engine traps: [mlx.md](./mlx.md).

## Caching and speculative decoding

### Prompt cache

Never store or hand out live cache objects: MLX arrays are immutable, cache
objects are not, and a quarantined zombie generator keeps mutating its own
(live-verified process poisoning). Always materialize snapshot views with
`mx.eval` on the creating worker before storing across requests. See
[providers/contract_and_providers.md](../../wiki/providers/contract_and_providers.md)
and [postmortems](../postmortems/).

- **Verify rotating-cache metadata round-trips.** A cache class that stores its
  offset/write index outside `state` silently restores at offset 0 if only
  `state` is snapshotted. Certify every new cache class with
  `scripts/chain_probe.py`, not unit tests on a different class.
- **Vision feature cache keys are pixel digests, never URLs.** A web link keeps
  its URL when the file behind it changes, so URL keys serve stale features.
  Key on exact content hashes (`image_content_key` / `_tensor_content_hash`)
  and `mx.eval` tower outputs on the creating worker before caching.
- **B=1 runner, CoW slice isolation, and deferred post-gen storage (`b1_runner.py`, `prefix_cache.py`).**
  - MLX slice views (`a[...]`, `a[..., :k, :]`) allocate zero backing copies and
    CoW-isolate on future `__setitem__`; bare Python aliasing (`b = a`) mutates
    in place. Storing `KVCache` before generation bumps its refcount so decode
    step 1 CoW-duplicates the entire buffer across every layer. `b1_runner`
    therefore defers non-recurrent snapshots to `finally:` (`cache_trim_tail = cur_off - n`
    for `[prompt]` beside `trim_tail = 0` for `[prompt + gen]`), monitors
    rotating layers lazily via `capture_rotating_fallbacks_before_evict`, and
    compacts oversized standalone views on `_generation_stream()` via
    `compact_pending()` while leaving shared siblings zero-copy.
  - **MTP natural-EOS post-gen commit (`v2.0.261`):** record `stop_idx` inside
    the round so bonus-token EOS commits with `postgen_cache_trim_tail = 0` and
    mid-round draft EOS commits up to `stop_idx` without skipping `[prompt + gen]`.
  - **`PrefixCacheStore` headroom reserve:** `_make_room_locked` checks live
    Metal working-set headroom (`working_set - active_memory`) against
    `memory_reserve_bytes` and evicts oldest entries under pressure.
  - **Rolling-window rollback slack & recurrent checkpoints:** retain
    `_ROTATING_SLACK_TOKENS` pre-window tokens in rotating snapshots so
    open-turn suffix rewrites (e.g. Gemma 4 `<|thought>\n<thought|>`) restore
    past `sliding_window`. Hybrid `ArraysCache` layers cannot trim backward, so
    `_plan_chunk_stops` routes `has_recurrent` requests through
    `vlm_engine.capture_lengths` alongside splitting `N - 1` + `1`.
    The slack only covers a rewrite near the END of the stored turn. A
    template that replays past thinking differently from how it was generated
    (the pre-v2.0.570 Gemma 4 variant's `'\n<channel|>'`, copied from the stock
    template, added a newline the parser never saw) diverges before the reply,
    so with `preserve_thinking` a turn longer than `sliding_window` fails
    `rotating_min_match_len` and re-reads all its thinking. Stock Gemma 4 has the
    same line but replays thinking only on tool-call turns. Variants replay
    `thinking_text` verbatim (v2.0.570). `thinking_replay_stability`
    (`chat_template_files.py`, run by `scripts/chat_templates.py check` and the
    template editor, v2.0.573) catches this on plain turns from the template
    alone; tool-call turns still need `data/perf/preserve_cache_ab_20261221.py`.
  - **Media suffix skip & `MetalKeepAlive`:** warm prompts whose media spans
    end inside the restored prefix skip full-sequence `get_input_embeddings`
    and `get_rope_index`. Per-request `mx.clear_cache()` stays enabled;
    `providers/common/metal_keep_alive.py` (`HEYLOOK_MLX_METAL_KEEP_ALIVE_S`)
    prevents macOS idle Metal clock/residency drops between turns.
  - **Unknown cache classes** run uncached `B=1` gracefully with a truthful
    `CacheReport` (`decoding.runner = "b1_runner"`, `cache.reuse_mode` =
    `cow_prefix` / `cow_prefix_recurrent` / `uncached`).
- **Qwen4 is chunk-sensitive (`v2.0.300`).** Two prefill chunkings agree to
  rounding until a near-tied MoE router flips expert picks, diverging downstream
  even with no prefix cache involved. Certify Qwen4 restores with **chunking
  held fixed** (store live cache, restore, compare arrays and next-step logits
  against a cache that kept going).
- **Prefix-scoped media salting (`PrefixMediaSalt`).** Salt each prefix length
  by the media spans ending within that prefix so adding a new image reuses the
  shared prefix up to the new image while preventing cross-image collisions.

### MTP rejection sampling and rotating cache

Three non-obvious failure modes surfaced while profiling Gemma 4 MTP speculative
decoding across dense and MoE targets (`v2.0.249`, `gemma4_runtime.py`,
`samplers.py`, `speculative_verify.py`):

- **Batched `(N, V)` categorical sampling breaks per-token RNG and exact matching
  collapses non-greedy acceptance.** Passing 2D logprobs `(N, V)` to a single-row
  sampler evaluates `mx.random.categorical` once over row vectors instead
  of sequential draws, desyncing acceptance whenever `temperature > 0`; meanwhile
  exact `x_draft == x_target` rejection throws away valid high-probability drafts
  even when draft distribution `q` agrees closely with target distribution `p`.
  `samplers.build` exposes `_heylook_greedy` and `_heylook_spec_probs`, and
  `speculative_verify.py` (`verify_speculative_round`) runs fused Leviathan
  rejection sampling (`(u * q_sel) >= p_sel` with residual `max(p - q, 0)`),
  falling back to sequential per-position draws when `q_probs` are absent.
- **Rotating KV transaction deep-copies and commit kernels scale linearly past
  `sliding_window`.** Upstream `_RotatingCacheTransaction` copied full
  `BatchRotatingKVCache` key/value buffers before every verify pass and launched
  upstream's `commit_rotating_prefix` copy kernel on partial acceptance once
  `offset > max_size`. For single-row unpadded `B=1` verification with a single
  append step of length `length`, `_FastB1RotatingTransaction`
  (`_bind_speculative_verify_hidden` in `gemma4_runtime.py`) clones only
  non-KV scalar/padding attributes up front and commits `1 <= keep <= length` via
  O(1) tail slice (`cache.keys[..., :new_idx, :]` + index updates), aborting and
  replaying the saved prefix only on `keep == 0`, ragged batches, or multi-step
  updates.
- **Contiguous-output assumption when fusing QKV.** Splitting a concatenated QKV
  projection along trailing axis `-1` produces non-contiguous strided views that
  force implicit Metal copy kernels before `.reshape(B, T, H, D)`, adding overhead
  rather than saving memory traffic. Keep separate Q/K/V projections unless the
  kernel writes disjoint contiguous head slices directly.
- **MLX sampling applies temperature before `top_p` / `min_p` / `top_k` (`v2.0.287`).**
  Applying `apply_top_p` / `apply_min_p` at unscaled `T=1.0` before dividing by
  `temp` turns higher `temperature` into a no-op on peaked logits where the top
  token already holds `>= top_p` mass and risks float32 `exp()` overflow on raw
  logits. `providers/common/samplers.build` therefore runs `_scale_and_truncate`
  (`float32` scaling by `1 / temp`, `logsumexp` normalization, then `top_p`,
  `min_p`, `top_k`) for both `sampler` and `_heylook_spec_probs`.
- **Per-position stateless MTP penalties (`_heylook_mtp_safe`) vs. stateful
  blocking.** Forwarding `repetition_penalty` and `presence_penalty`
  (`_heylook_mtp_safe`, preserved through `generation_core.generated_only`)
  evaluates each penalty sequentially against `gen_history + draft_list[:pos]`
  at every verify and resampling position inside
  `speculative_verify.apply_mtp_penalties`. Stateful or structured processors
  remain gated off by `vlm_engine.drafting_blocker`.
- **Axis-2 slack buffering on `BatchRotatingKVCache` regresses SDPA and triggers
  CoW.** Extending `BatchRotatingKVCache` past `sliding_window` with an
  in-memory slack tail so `keys[..., win_start:_idx, :]` slices inside attention
  forces implicit contiguous copies in `mx.fast.scaled_dot_product_attention`
  across sliding and drafter layers and triggers MLX copy-on-write copies when
  `shared_kv_sink` views alias the buffer, losing to `_FastB1RotatingTransaction`'s
  O(1) tail-slice prefix commits (measurement in
  `internal/claude/perf/gemma4_mtp_v20250_2026-11-16.md`).
- **Default `draft_block_size = 4` stays optimal on MoE (`gemma-4-26B-A4B-it-8bit`).**
  Raising `block_size` into `5..7` crosses the 4-row `SwitchGLU` `gather_qmm`
  tiling boundary across MoE layers, slowing short and medium prompts without
  offsetting acceptance gains (sweep recorded locally in
  `internal/claude/perf/gemma4_mtp_v20250_2026-11-16.md`).

- **`BufferedRotatingKVCache` inherits from `RotatingKVCache` (`gemma4_runtime.py`, `gemma4_vision.py`, `v2.0.258`).**
  Upstream `BufferedRotatingKVCache` subclasses `RotatingKVCache`, so `isinstance(c, cs.RotatingKVCache)` in `_bind_speculative_verify_hidden` caught it and wrapped it in `_RotatingCacheTransaction`, whose `commit_rotating_prefix` returns `False` for subclasses and falls back to buffer copies/replay. Checking `not (isinstance(c, BufferedRotatingKVCache) and getattr(c, "keep", 0) == 0)` routes `BufferedRotatingKVCache` (`keep == 0`) to `SpeculativeCacheTransaction`'s O(1) `trim()` rollback while keeping plain `RotatingKVCache` on `_RotatingCacheTransaction`. In `gemma4_make_masks`, `use_bidirectional_attention` (`unpadded_b1`) must still gate `is_buf_rot and n == 1`, while keeping `not is_rotated` out of `native_window_bound` because both `RotatingKVCache._update_concat` and `BatchRotatingKVCache._update_concat` restore chronological order via `_temporal_order()` before SDPA runs on `N > 1` verification past `sliding_window`.

### Qwen4 hyper-connection verify

- **A two-position verify cost nearly two decode steps, and the MoE experts
  were not why (`qwen3_5_runtime.py`, `bind_qwen4_hc_verify`, v2.0.302).**
  Drafting on Qwen4 35B-A3B was slower than not drafting, and the first
  reading blamed fan-out across the experts. Timing one verify by component
  put nearly all of the jump from one position to two in the hyper-connection
  step, with almost nothing added from two positions to four: a fixed cost,
  not one that grows with tokens. Upstream's verifier sends every projection
  through exact-arithmetic kernels once there is more than one position, so
  that a verify reproduces sequential decode. The hyper-connection has three
  small projections; two of them fail the shape guard of upstream's fast
  kernel and take its singleton `gather_qmm` route, and the per-call overhead
  is paid on every hyper-connection of every layer.
- **MLX's own quantized matmul is already row-exact there, and upstream's
  dispatch was the one that drifted.** With the three projections left on the
  layer's own call, a verify matched sequential single-token decode bit for
  bit: hidden states, greedy tokens and the cache left behind, at every
  verify width, on short contexts and past the sparse-attention budget, and
  on every captured projection call. Upstream's dispatch did not always: on
  one reply it left hidden states off sequential decode at two positions
  (same greedy tokens there), and the drafted reply parted from the undrafted
  one later, as the chunking entry under Prompt cache says any rounding
  difference on this model can.
- **Why the guard is a measurement and not a rule about widths.** Which Metal
  kernel MLX picks for a quantized matmul depends on the row count, the
  layer's shape and bit width, and the GPU generation (`dispatch_qmm_t` in
  MLX's `backend/metal/quantized.cpp`); a per-row kernel is row-exact and the
  others are not. A parallel session's first guard was a fixed row limit read
  off the result; the source says the limit moves with the machine and the
  build. So `_qwen4_hc_exact_rows` checks every hyper-connection module of the
  loaded model, each row through upstream's single-token path against the
  rows together through the plain path, and stamps the widest width that
  passed. The wrapper takes the plain path only for a stamped module, one
  batch row, at a width within the stamp; anything else, an unquantized
  checkpoint included, stays on upstream's dispatch. Sending every projection
  of the forward through the plain path is faster still and is not exact from
  four positions up, which is why the binding stops at the hyper-connection.
- **Qwen4 MoE stacked-expert command-buffer flushes, QSA short-skip, and DFlash2 vs. fused-MoE MTP (`qwen4_moe_kernels.py`, `qwen3_5_runtime.py`, `dflash_runtime.py`, `speculative_session.py`).**
  - Passing full stacked `(E, ...)` expert tensors to custom Metal kernels crosses MLX's command-buffer byte threshold twice per MoE layer and triggers synchronous flushes mid-forward. Passing verified offset-0 single-expert views (`_verified_one_expert_view` in `gemma4_runtime.py`, verified for `buffer_offset == 0` / zero-copy aliasing before binding) lets `qwen4_moe_kernels.py` fuse routed + shared MoE decode and verify (`1..16` rows) into 2-3 row-exact launches without flushing; `MTPBlockSizer` (`HEYLOOK_MTP_ADAPTIVE_BLOCK`) was retired in Wave 0 after `perf_ab` showed fixed `bs=3` beat adaptive `bs=4` / `bs=1` probing on short Qwen4 MTP decode (`internal/claude/perf/qwen4_track2_ab_2026-12-12.json`).
  - On `Qwen4-35B-A3B` with causal sliding-window `DFlash2` (`dflash_runtime.py`), target captures must read the next layer's `attn_hyper_connection` mixed input after any optional PLE (`next_attn`, matching SGLang training) across multi-token prefill, 1-token prefill tails (temporarily bypassing `_batch_invariant_decode`), and `_heylook_verify_dflash`, while keeping `self.model._position_ids = None` cleared on every step and resetting `BufferedRotatingKVCache` state when a chunk exceeds the sliding window. In `perf_ab` (`internal/claude/perf/qwen4_dflash2_ab_2026-12-12.json`), 4-bit linear quantization (`HEYLOOK_DFLASH_QUANT=4`) and `_DFLASH2_CONV_KERNEL` both improved DFlash2 speed and memory, and `bs=4` avoided Qwen4's `T=5` dense verify SDPA fallback on long prompts (`_heylook_qsa_sdpa_rows` covers up to `T=4`), while fused-MoE MTP (`bs=3`) remained faster overall on open-ended stochastic prose because its per-round draft+verify cost is lower; DFlash2 stays supported on `b1_runner` as an opt-in drafter while MTP remains Qwen4's default.
- Records (local, unversioned): `internal/claude/qwen4/` `step_profile_q4.log`,
  `hc_linear_bench_q4.log`, `verify_variants_q4.log`, `hc_exactness_q4.log`,
  `drafted_divergence_q4.log`, `bound_q4.log`, plus
  `internal/claude/perf/qwen4_track2_ab_2026-12-12.json`,
  `internal/claude/perf/qwen4_dflash2_ab_2026-12-12.json`, and
  `internal/claude/perf/gemma4_experts_view_ab_2026-12-12.json`.

### CoW prefix slice views and AnyIO stream teardown across workers

Hit live on `gemma-4-26B-A4B-it-8bit` (`v2.0.266` -> fixed in `v2.0.267`) with
`RuntimeError: There is no Stream(gpu, 4) in current thread` at
`b1_runner.py:774` and `:1067` on every request following a client disconnect.
Two bugs compounded:

1. **False 1 ms worker quarantine under Starlette/AnyIO `CancelScope`**: when a
   streaming client disconnected mid-generation, AnyIO cancelled the response
   scope. In `streaming_utils.async_generator_with_abort`'s `finally:`, the
   unshielded `await asyncio.wait_for(close_future, timeout=30)` immediately
   raised `CancelledError` (`BaseException`, bypassing `except Exception:`) in
   1 ms, quarantining a healthy `mlx-stream` worker (`Stream(gpu, 4)`) while
   `sync_gen.close()` continued running `b1_runner`'s `finally:` on that still-alive
   thread. `_await_worker_shielded` now signals `abort_event`, shields
   `close_future` inside `anyio.CancelScope(shield=True)` (absorbing pending
   task cancellations and re-applying them on exit), and tracks OS-thread
   completion via `worker_idle` so only genuinely wedged workers are quarantined.
   Non-streaming `/v1/messages` also moved off `asyncio.to_thread` onto
   `run_on_pinned_worker`.
2. **Unevaluated `Slice` views in `PrefixCacheStore`**: even after `mx.eval` on
   `prompt_cache`, slicing `c.keys[..., :end, :]` or `rope_deltas[...]` inside
   `with mx.stream(generation_stream):` creates a lazy `Slice` primitive bound
   to that thread's `new_thread_local_stream` (`Stream(gpu, 4)`). Because the
   quarantined worker stayed alive, `Stream(gpu, 4)` stayed owned by that thread
   and poisoned the cached entry for every subsequent worker. Calling `mx.eval`
   on snapshot views before storing (`_materialize_snapshots` in
   `prefix_cache.py`, plus `VisionFeatureCache.put` and `_HeylookGemma4Router`)
   detaches the `Slice` op with zero extra GPU bytes so any worker thread can
   restore and extend the snapshot safely.

### Next-turn recurrent checkpoints vs redundant `N - 1` prefill splits (`v2.0.422`)

Adding a template-probed next-turn checkpoint (`turn_checkpoints.next_turn_checkpoint_positions`,
`common_prefix - 1`) on hybrid recurrent models (`Qwen3.5`, `Qwen4`) lands a few
tokens before `N` (right before `<|im_start|>assistant\n<think>\n`). Without a
near-end guard in `b1_runner.py`, prefill runs three forwards instead of two and
stores two recurrent snapshots (`turn_pos` and `N - 1`) for one turn, regressing
short-prompt TTFT and peak memory (`ab_Qwen3.5-0.8B-MLX-8bit_20261212-173728.json`).
Skipping the redundant `N - 1` snapshot whenever `pos in snapped_stops and tail_len <= 16 and pos >= 32`
keeps prefill at two forwards and one snapshot while preserving the exact
next-turn boundary (`ab_Qwen3.5-0.8B-MLX-8bit_20261212-173900.json`).

### One prompt path for chat and forks (v2.0.580)

- **Two copies drift.** `branch_runner` had its own lookup, embedding and
  prefill. It missed fixes made to chat's, and discarded the planned
  snapshots, so after a fork a swapped or removed picture re-ran the whole
  prompt. Both now use `PromptPass`; a fork differs only after the last
  prompt token.
- **Look-ahead feeds the stop token.** The step after a token launches before
  the token is known to be a stop, so the cache holds one more token than the
  reply. It is stored that way (the next turn's render closes the reply with
  the same token), except on recurrent caches, which cannot step back and keep
  the plain order.
- **A forced token replaces a draw already made.** Thinking budgets decide
  after a token is read, when the next one has been sampled. `RequestRNG.rewind`
  takes that draw back, or every later seeded token would shift.
- **Penalties look slow the first time.** Each new history length is a new
  Metal shape. Compare decode loops only after both have run once.

**A background warm meets the keep-alive pulse (v2.0.582).** The Metal
keep-alive takes the generation gate for a moment after every request. A warm
that gave up on any busy gate was skipped right after a reply, which is when it
is most useful. It waits out a short hold (`generation_gate.BACKGROUND_WAIT_S`)
and gives up only if the holder stays or a request queues. Teardown paths ask
`router._blocks_teardown`, which stops a warm; the idle unload asks
`_is_generating`, which does not.
