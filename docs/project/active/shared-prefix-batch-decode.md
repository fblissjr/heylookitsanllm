# Shared-Prefix Multi-Branch & Native MLX/Metal Batched Decode

- **Status:** Active (Design & Plan)
- **Started:** 2026-12-20
- **Baseline:** `v2.0.546` (`5866519f`), `main`, single-user Apple Silicon GPU gen 14 (`applegpu_g14d`, 192 GB unified RAM, non-NAX), MLX `0.34.0` overlay.

## Goal & Done Criteria

Unlock high-throughput single-user multi-branch decoding (`B = 2..8`, e.g., Loom sibling forks, `scripts/chat_templates.py probe`, multi-sample evals, and contrastive decoding) natively in pure MLX and Metal on 192 GB Apple Silicon **with zero latency or complexity regression on the `B=1` single-stream fast path**.

"Done" means:
- Wave 1 surgical `B > 1` fixes and pure-MLX `branch_runner.py` land with exact numerical parity against sequential `B=1` across dense, MoE, and hybrid GDN models, while `b1_runner.py` and `POST /v1/messages` stay untouched.
- `POST /v1/messages/branches` (with `shared_prefix_batch` capability advertised in `/v1/models`) serves multiplexed SSE and non-streaming bursts, wired into `scripts/chat_templates.py probe` and Loom's `canBatchArms` auto-router.
- Wave 2 custom Metal 2-pass FlashDecoding prefix attention (`shared_prefix_sdpa_lse` + Cascade LSE merge) passes unit parity (including attention sinks `s_aux`, empty suffixes, and `D=512`), has an env off-switch, and wins an uncontended `scripts/perf_ab.py` A/B on long shared prefixes (`P >= 4k`).

## Owned Scope & Coordination

- **Owned files (when implementing):**
  - `src/heylook_llm/providers/common/branch_runner.py` (new — isolated from `b1_runner.py`)
  - `src/heylook_llm/providers/common/fast_sampling.py` & `samplers.py` (per-row `inv_temp[row]`, batched PRNG keys, 2D `(B, V)` penalties)
  - `src/heylook_llm/models/_primitives/caches.py` (`fork_cache`, `ForkedPrefixKVCache` for Wave 2)
  - `src/heylook_llm/models/_primitives/rope.py` (`mx.contiguous(position_ids)` guard in `_run_mrope_kernel`)
  - `src/heylook_llm/models/_primitives/kernels/linear_kernels.py` (generalize `pad4` to `M = B * T in (2, 3)`)
  - `src/heylook_llm/models/_primitives/kernels/prefix_sdpa.py` (new in Wave 2 — `shared_prefix_sdpa_lse` Metal kernel)
  - `src/heylook_llm/models/_primitives/gated_delta.py` (optional Wave 2 `grid.y = batch` on `run_fused_gdn_conv1d_silu`)
  - `src/heylook_llm/models/qwen4/language.py` (`delta` tiling + relaxing `x.shape[0] == 1` on `Qwen4SparseMoeBlock.__call__`)
  - `src/heylook_llm/messages_api.py`, `src/heylook_llm/schema/messages.py`, `src/heylook_llm/providers/mlx_provider.py`, `src/heylook_llm/capabilities.py` (`POST /v1/messages/branches` + `shared_prefix_batch` capability)
  - `frontend/applets/loom/{runner,index}.js` (`canBatchArms` auto-routing with `runSequentialForks` fallback)
  - `scripts/chat_templates.py` (use `branch_runner` inside `probe` multi-sample creative sweeps)
  - `tests/unit/test_shared_prefix_batch.py`, `tests/contract/test_branch_routes.py`
- **Do not collide with:**
  - `b1_runner.py` hot loop (must remain strictly untouched for `B=1` latency).
  - `substrate-and-vision-hardening.md` (closed `v2.0.552`; landed `qmv_mma_min_rows(bits, mode)` + flattened `M = B * T` pad-to-MMA in `linear_kernels.py` / `verify_linear.py` once for both tracks).
  - Active [template-sampling-diversity.md](./template-sampling-diversity.md) track (writes `Top-NSigma`, `SS_XTC`, and `ThinkingPhaseSession` row-vectorized over `(B, V)` so Wave 1 `branch_runner.py` reuses them directly; coordinate on `samplers.py` / `scripts/chat_templates.py` before editing).

## Open Decisions

1. **API surface:** Dedicated `POST /v1/messages/branches` route (recommended: keeps Anthropic `/v1/messages` wire contract pure and avoids breaking `MessageResponse` schema checks) vs optional `n` / `branches` field on `/v1/messages`.
2. **MTP `B=1` vs undrafted `B > 1` crossover (`min_batch_size`):** On MTP-paired models, sequential `B=1` already amortizes weight reads across verify width (`block_size`), so un-drafted `B=2` (and possibly `B=3`, or sparse MoE routing to many distinct experts) can tie or lose to sequential MTP `B=1`. Gate Loom's `canBatchArms` on an empirically measured per-model/drafter `min_batch_size` (likely `B >= 3` or `B >= 4` when a drafter is paired, vs `B >= 2` undrafted).
3. **Branch completion policy (`B <= 8`):** Compact/drop finished rows via active-row compaction on early EOS so one long-tail branch never drags finished rows in lockstep (and evaluate handing a lone survivor back to `b1_runner` with MTP when large `max_tokens` remains), vs fixed masking when tails finish together.
4. **Wave 3 trigger threshold:** Empirically measure `(B - 1) * P` KV-bandwidth crossover where `shared_prefix_sdpa_lse` beats tiled `KVCache` on GPU gen 14 (`applegpu_g14d`) before fixing the auto-enable threshold.

## Hardware & Codebase Ground Truth (2026-12-20 Audit)

### 1. Apple MLX Metal Dispatch on GPU Gen 14 (`applegpu_g14d`, non-NAX)

Verified directly in `coderef/apple-mlx/mlx/mlx/backend/metal/` (`quantized.cpp`, `scaled_dot_product_attention.cpp`, `gated_delta_update.cpp`, `conv.cpp`):

- **Dense quantized projections (`affine`, `bits in {4, 5, 6, 8}`, `g in {32, 64}`):**
  - `B = 1`: `affine_qmv_fast` (optimal single-vector BW kernel; requires `K % 512 == 0` for 4/5-bit, `K % 256 == 0` for 6/8-bit).
  - **`B = 2, 3` (dead zone on gen 14):** `use_qmv_wide` is gated on `gen >= 15` (`quantized.cpp:546-548`), so `B = 2, 3` dispatches `affine_qmv_fast` across `grid.x = B` with zero register/MMA weight reuse. Padding `M = B * T in (2, 3)` to `4` escapes this dead zone into `affine_qmv_mma`.
  - **`B = 4..8` (primary sweet spot):** `affine_qmv_mma` (`wk=4, bn=32, tm=1`, `BaseMMAFrag<float, 8, 8>`). Explicit weight reuse across 8 rows; **`B = 8` fills 100% of the wide `BN=32` tile**.
  - **`B = 9..16`:** `affine_qmv_mma` (`wk=4, bn=16, tm=2`). Overrides `vector_limit = 12`, halves `BN` to `16`; full tile at **`B = 16`**.
- **MoE (`gather_qmm` vs Heylook fused MoE kernels):**
  - Stock MLX `gather_qmm_rhs` requires `M == 1 && B >= 16 && right_sorted && B / E >= 4` (`quantized.cpp:2754`), so on 128-expert MoE it never fires below `batch = 64` (falling back to per-slot `affine_gather_qmv_fast` with zero cross-token reuse).
  - Heylook's own `run_fused_gemma4_moe` (`B * T <= 8`) and `run_fused_qwen4_moe` (`B * T <= 16`) in `src/heylook_llm/models/_primitives/kernels/moe_kernels.py` already flatten `rows = B * T` and work at `B = 2..8`.
- **GDN & Depthwise Conv1d (`T = 1, B = 2..16`):**
  - `mx.fast.gated_delta_update` dispatches `seq_gated_delta` with `grid=(32, Dv, B * Hv)` (`gated_delta_update.cpp:255-256`) and `depthwise_conv_1d` dispatches `grid=(D, Tout, B)` (`conv.cpp:1559-1563`) — both parallelize cleanly across `B` with zero cross-batch contention.
- **Why MLX SDPA alone cannot do zero-copy Shared-Prefix Cascade Attention:**
  - `mlx/fast.cpp:777-785` enforces `k.shape(0) == q.shape(0)`, rejecting `Q: [B, Hq, 1, D]` over `K, V: [1, Hkv, L_pre, D]`.
  - `mx.broadcast_to` fails `kv_copy_unless` (`strides[0] == strides[1] * shape[1]`, `scaled_dot_product_attention.cpp:1985-1998`) in vector mode (`qL <= 8`), triggering a full `B×` `contiguous_copy_gpu`.
  - Reshaping `Q` to `[1, Hq, B, D]` hits `steel_attention_split` (`KV_smem` shared across all `B * gqa` rows) for `B = 2..8, D <= 256`, **but** MLX does not expose `output_logsumexp` from `sdpa_vector*` or `steel_attention_split`, loses split-K entirely for `B = 9..16` (grid `(1, Hq, 1)`), and excludes `D = 512` from `use_split` completely.

### 2. Heylook Native Stack `B > 1` Readiness & Landmines

All 5 native model forward passes (`gemma4`, `qwen3_5`, `qwen4`, `mistral5`, `muse_glimmer`) and all cache classes (`KVCache`, `RotatingKVCache`, `BufferedRotatingKVCache`, `ArraysCache`, `QuantizedKVCache`, `QSAKVCache`) are already `B`-generic for uniform-offset lockstep decode. Four exact landmines must be fixed before running `B > 1`:

1. **MRoPE contiguity (`src/heylook_llm/models/_primitives/rope.py:671-678`):** `_run_mrope_kernel` omits `mx.contiguous(position_ids)`, yet `qwen3_5` and `qwen4` pass `mx.broadcast_to(...)` views — risk of stride aliasing / OOB on `B > 1`.
2. **Qwen 4 `rope_deltas` & fused MoE guard (`src/heylook_llm/models/qwen4/language.py:718, 2060-2072`):** Tile `delta` to `(batch_size, 1)` when `delta.shape[0] < batch_size` (matching `qwen3_5/language.py:734-735`), and relax `x.shape[0] == 1` in `Qwen4SparseMoeBlock.__call__` so `B = 2..16, T = 1` uses `run_fused_qwen4_moe`.
3. **`QSAKVCache` 3D `index_position_ids` batch axis (`src/heylook_llm/models/_primitives/caches.py:1433-1462`):** Tile `keys`, `values`, `index_keys`, `index_block_keys` along axis `0`, and 3D `(3, B, S)` `index_position_ids` along **axis `1`**.
4. **`pad4` batch-axis blind spot (`src/heylook_llm/models/_primitives/kernels/linear_kernels.py:169, 211` and `verify_linear.py:362`):** Generalize `int(x.shape[0]) == 1 and int(x.shape[1]) in (2, 3)` to `M = B * T in (2, 3)` so `B = 2, 3` Loom forks escape `affine_qmv_fast` into `affine_qmv_mma`. Note `linear_kernels.py` wraps `head` and `FusedQuantizedLinears` only (standalone `o_proj` / `down_proj` stay on `qmv_fast` at `B = 2, 3` unless also wrapped — lower priority if MTP crossover gates batched dispatch to `B >= 4`).

### 3. Cache Fork Memory & Per-Step KV Bandwidth Budget (Analytical, `B = 8`, `P = 16,384`, `S = 512`, BF16 KV / FP32 GDN)

| Model | 8× Full Copy (Wave 1) | Shared Prefix + 8× (Suffix + Fixed/SWA) (Wave 3) | Notes |
| :--- | :--- | :--- | :--- |
| Gemma 4 31B (50 SWA + 10 global) | `16.25 GiB` | `7.77 GiB` (`~4.7 GiB` w/ shared SWA window) | Fits in 192 GB RAM, **but naive tiled KV reads `~17.4 GB/step`** (`10.7 GB` global + `6.7 GB` SWA) — KV bandwidth bites well before RAM (around `P >= 4k–8k`) |
| Gemma 4 26B-A4B (25 SWA + 5 global) | `4.06 GiB` | `1.94 GiB` | Watch MoE expert fan-out (`B=8` un-drafted routes to many distinct experts vs sequential MTP `B=1`) |
| Qwen 3.8 27B (48 GDN + 16 full) | `9.15 GiB` | `2.37 GiB` | GDN state (`146.8 MiB/branch`) always cloned on fork |
| Qwen 4 35B-A3B (30 GDN + 10 QSA) | `3.39 GiB` | `944.5 MiB` | GDN state (`61.4 MiB/branch`) cloned; QSA `index_*` tiled/shared |
| Mistral 5 Nano 95B-A7B (32 GDP + 8 DSA) | `1.46 GiB` | `411.8 MiB` | GDP state (`27.1 MiB/branch`) cloned |
| Muse-Glimmer 30B (39 SWA + 13 full) | `2.23 GiB` | `877.5 MiB` | Fits easily in Wave 1 |

### 4. Patterns Borrowed from `mlx-swift-lm`, `omlx`, and `vllm`

- **From `mlx-swift` / `mlx-swift-lm`:** Single pinned `generation_stream` (never per-branch streams, `ml-explore/mlx#2118`); typed `checkpointStrategy` leaf classification (tile KV vs deep-copy recurrent `ArraysCache`); preserve Python warm-cache M-RoPE vision continuation (native `qwen3_5` and `qwen4` already persist `rope_deltas` and media digests in `PrefixCacheStore`, so do NOT port Swift's fail-closed `ContinuationStateError`); `mediaSalt` equality guard before sharing prefixes; explicit per-branch `LogitProcessor.copy()`.
- **From `omlx`:** Keep `B = 1` strictly on unpadded singleton `KVCache` (never route `B = 1` through batch wrappers); materialize (`mx.eval`) per layer during cache fork/extend and drop donor refs immediately to avoid `3×` lazy-graph memory spikes; bind per-branch samplers/detokenizers to monotonic request IDs (never pool streaming detokenizers); clamp `RotatingKVCache.size()` to `keys.shape[2]`.
- **From `vllm` (`merge_attn_states.py`, arXiv:2501.01005 §2.2):** Exact FP32 Cascade LSE merge in natural-log base ($\ell = m + \log\sum e^{s_j - m}$, mapping empty `+inf -> -inf`, guarding `m == -inf -> 0`, computing normalized weights first via $\alpha = \sigma(\ell_{\text{suf}} - \ell_{\text{pre}})$, $O = O_{\text{pre}} + \alpha(O_{\text{suf}} - O_{\text{pre}})$); apply attention sinks `s_aux` in **only one partition** (suffix) to avoid double-counting.

## Waves

### Wave 0 — Surgical `B > 1` Fixes & Capabilities
- [x] Add `mx.contiguous(position_ids)` guard in `src/heylook_llm/models/_primitives/rope.py:_run_mrope_kernel`.
- [x] Fix `delta` tiling in `src/heylook_llm/models/qwen4/language.py:2060-2072` and relax `x.shape[0] == 1` in `Qwen4SparseMoeBlock.__call__` (`L718`).
- [x] Generalize `pad4` in `src/heylook_llm/models/_primitives/kernels/linear_kernels.py` and `verify_linear.py` via `qmv_mma_min_rows(bits, mode)` (`3 / 4 / 6`) over flattened `M = B * T` with `MIN_QMV_OUT_ROWS = 32768`.
- [x] Probe `mx.fast.gated_delta_update` with `B > 1, T = 1` in `src/heylook_llm/models/_primitives/capabilities.py`.
- [x] Add `fork_cache(prompt_cache, batch_size)` in `src/heylook_llm/models/_primitives/caches.py` (per-layer eval + drop donor refs, `QSAKVCache` axis-1 3D `index_position_ids`, deep-copy `ArraysCache`, fail-closed on unsupported cache layouts).
- **Gate:** Synthetic Metal unit tests across `gemma4`, `qwen3_5`, `qwen4`, `mistral5`, `muse_glimmer` verifying `B = 4` forked decode matches `B = 1` greedy logits (`max_abs` within BF16 ULP tolerance).

### Wave 1 — Pure-MLX `branch_runner.py` & Batched Sampling
- [ ] Extend `src/heylook_llm/providers/common/fast_sampling.py` Stage 1/2 Metal kernels to read per-row `inv_temp[row]` (zero regression on `B=1`), add batched `RequestRNG` (`mx.random.split`), and add per-branch 2D `(B, V)` repetition/presence penalty support in `samplers.py` + `LogitProcessor.copy()`.
- [ ] Build isolated `src/heylook_llm/providers/common/branch_runner.py` (prefill once at `B=1` via read-only `PrefixCacheStore` handoff -> `fork_cache` -> lockstep `(B, 1)` decode on pinned `generation_stream` with independent detokenizers, stop sequences, budgets, and **active-row compaction on early EOS** so finished branches don't drag survivors; evaluate lone-survivor handoff back to `b1_runner` with MTP). Keep `b1_runner.py` untouched.
- [ ] Wire `MLXProvider.create_branch_completion(...)` and plug `scripts/chat_templates.py probe` into it as the first real-model harness.
- **Gate:** `tests/unit/test_shared_prefix_batch.py`, zero diff vs sequential `B=1` on seeded multi-branch outputs, and real-checkpoint A/B **against sequential `B=1` with MTP enabled** (not undrafted `T=1`) on Gemma 4 31B QAT, Gemma 4 26B-A4B QAT, and Qwen 3.8 27B to establish the exact `min_batch_size` crossover.

### Wave 2 — HTTP/SSE Contract & Loom Auto-Routing
- [ ] Add `POST /v1/messages/branches` (non-streaming + multiplexed SSE with per-branch `StreamingEventTranslator`, single `_gen_gate` lease, cancel-all via `DELETE /v1/requests/{id}`) and advertise `shared_prefix_batch` (plus `min_batch_size` crossover hint) in `/v1/models` (`docs/api_contract.md` updated in same commit).
- [ ] Wire `frontend/applets/loom/{runner,index}.js` with `canBatchArms(arms)`: auto-route same-model / same-system / same-`layer_contrast` Fork bursts above the measured crossover to `POST /v1/messages/branches`, falling back cleanly to `runSequentialForks` for heterogeneous, DoLa, or below-crossover arms.
- **Gate:** `tests/contract/test_branch_routes.py`, `node --test tests/e2e/*.test.mjs`, and live Loom Fork ×4 check.

### Wave 3 — Custom Metal Shared-Prefix Split-K LSE Attention (Cascade Merge)
- [ ] Implement 2-pass FlashDecoding `shared_prefix_sdpa_lse` Metal kernel (`src/heylook_llm/models/_primitives/kernels/prefix_sdpa.py`, off-switch `HEYLOOK_SHARED_PREFIX_SDPA=0`) supporting `D in {64, 128, 256, 512}`, reading immutable `[1, Hkv, L_pre, D]` once across `B = 2..16` queries and emitting FP32 `(O_pre, lse_pre)` in natural-log base. **Plan dedicated `D=512` tiling** (high split-K `blocks=128/256` + small `B_tile` to avoid gen-14 register/occupancy cliffs observed in Wave 3 Gemma 4 `D=512` benchmarking) rather than one shared tile config across all head dims.
- [ ] Implement `ForkedPrefixKVCache` (immutable prefix `[1, Hkv, P, D]` + mutable suffix `[B, Hkv, S_cap, D]`, plus shared SWA prefix window `[1, Hkv, min(P, W), D]` so Gemma 4's 50 sliding layers also avoid `B×` per-step KV bandwidth) and exact Cascade LSE merge (sinks `s_aux` on suffix only, `+inf -> -inf` and `m == -inf -> 0` guards). Because `mx.fast.scaled_dot_product_attention` returns no `lse`, `(O_suf, lse_suf)` must come from a batched suffix LSE kernel pass or explicit FP32 attention + `mx.logsumexp` for short suffixes (`L_suf <= 512`), never stock fused SDPA.
- [ ] Optionally generalize `run_fused_gdn_conv1d_silu` (`gated_delta.py:488-543`) to `grid.y = batch`.
- **Gate:** Exact parity against dense `Q @ K.T` across `D={64,128,256,512}`, `B={2,4,8,16}`, empty suffix, and attention sinks; uncontended `scripts/perf_ab.py` confirming net win starting around `P >= 4k–8k` before enabling by default.

## Explicit Traps to Avoid

1. **Never wrap `B=1` through `BatchKVCache` or add a coalescing timer to `/v1/messages`:** Preserves zero-overhead single-stream interactive latency and `PrefixCacheStore` simplicity.
2. **Never use `mlx-lm`'s `BatchKVCache.merge()` for Loom forks:** Duplicates prefix `B×` and triggers expensive `dynamic_roll` copies.
3. **Never double-count attention sinks (`s_aux`) across split partitions:** Include sinks strictly on the suffix partition.
4. **Never mix `log2` and `ln` LSE bases or skip the `m == -inf` guard:** Convert any `log2` LSE via `* ln(2)`, map `+inf -> -inf`, and compute normalized weights (`p_scale`, `s_scale`) before multiplying `O`.
5. **Never pool streaming detokenizers or index branch state by position after compaction:** Bind samplers, penalties, and fresh detokenizers to monotonic branch IDs.

## Exit Rule

When Waves 0–3 complete (or Wave 3 is consciously deferred), move any parked items to [../BACKLOG.md](../BACKLOG.md), remove the row from [../CURRENT.md](../CURRENT.md), update `docs/wiki/performance/mlx_and_hardware.md` and `docs/api_contract.md`, and run `git rm docs/project/active/shared-prefix-batch-decode.md` in the closing commit.
