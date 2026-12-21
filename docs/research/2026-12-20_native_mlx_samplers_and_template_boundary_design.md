# Native MLX Anti-Slop Samplers, Existing Advanced-Control Audit, and Template Boundary Design

- **Date:** 2026-12-20
- **Baseline:** `v2.0.543`–`v2.0.545` (`heylookitsanllm` pure-MLX + `llama-server` `b13415+`)
- **Primary Target Workloads:**
  1. **Single-turn multimodal / instruction apps** (e.g., `h3 image studio` sending image(s) + strict instructions over `/v1/messages` with zero harness bloat, zero preamble, and zero over-reasoning spirals).
  2. **Multi-turn creative exploration** (Chat & Loom on **Gemma 4**, **Muse Glimmer 1.0/1.5**, and **Qwen 3.5/3.8/4**).
- **Corrected 2026-12-21:** a claim audit re-checked the external claims against the local engine checkouts, the Qwen 3.5 / 3.8 / 4 model cards and the cited papers. Fixed in place: the Qwen `presence_penalty` guidance (§1), the `mlx-lm` truncation-order wording and the Adaptive-P PR (§2), an unmeasured DRY timing, and the paper summaries in the Top 10 / Bottom 10 (*Thought Anchors*, *Verbalized Sampling*, *Steering Externalities*). The engine code facts held unchanged. The deleted plan (`template-sampling-diversity.md`, readable at `0b985c7e^`) also cited vLLM PR `#37112` (the thinking budget is `#20859`), `llama.cpp` PRs `#25961`, `#28356` and `#21551` (not in the local history), a `common/autoparser` path (the parser is `common/chat-auto-parser*.cpp`), and a stock Gemma 4 system-image "crash" (the stock template silently drops the image); those stay as history.
- **Verified Reference Codebases:** `src/heylook_llm/`, `~/.heylook/llama.cpp` (`18e1bd7e51`, Dec 2026), `coderef/exllamav3` (`4a6d9e2255`, Dec 2026), `coderef/mlx-lm` (`bd0c171d5`, Dec 2026), `coderef/vllm` (`82ff36623d`, Dec 2026).

---

## 1. Audit of Heylook's Existing "Advanced" Samplers & Decoding Controls

Line-by-line audit of every control under **Advanced** (`frontend/js/settings.js:40-52`) and the two advanced **Thinking** controls after `v2.0.527` removed `mlx-vlm` and `mlx-lm`:

| Control | Wiring Status | Implementation & Cost Assessment | Verdict |
| :--- | :--- | :--- | :--- |
| **`min_p`** | **Alive** (MLX + GGUF) | Zero-sort log-space (`fast_sampling.py:455-466`), temperature-first by design (`mlx-lm` and `llama.cpp`'s default chain both truncate before applying temperature), MTP/DFlash-safe. | **Keep & rely on.** |
| **`presence_penalty`** | **Alive** (MLX + GGUF) | Zero-sync GPU scatter-count (`providers/common/samplers.py:327-377`), generated-only, MTP-safe. Qwen model cards split by mode: Qwen 3.8 and Qwen 4 recommend `0.0` with thinking on and `1.5` with it off; Qwen 3.5 recommends `1.5` for general thinking and `0.0` for coding. The cards warn only that high values can cause language mixing. | **Keep & rely on.** |
| **`seed`** | **Alive** (MLX + GGUF) | Stateless `blake2b` `RequestRNG` (`fast_sampling.py:536-562`), threaded through AR and speculative draft/verify. | **Keep.** |
| **`repetition_penalty` + `repetition_context_size`** | **Alive** (MLX + GGUF) | Clean Keskar et al. implementation (generated-only on MLX; prompt+gen on GGUF; MTP-safe), but degrades math/code/JSON and induces `<think>` loops above `1.05`. | **Keep at default `1.0` (off)** for legacy compat. |
| **`thinking_budget_tokens`** | **Alive** (Gemma 4, Qwen 4/3.8, GGUF; 400-blocked on Muse) | `GracefulThinkingBudgetCriteria` (`thinking_budget.py:323-655`): 85% soft boundary close + `_forced_sequence` in AR and MTP/DFlash. | **Keep & unlock for Muse** via multi-token channel hop. |
| **`thinking_loop_guard`** | **Alive** (MLX Gemma 4, Qwen 4/3.8; blocked on Muse) | Rolling 12/16-gram loop detector inside `GracefulThinkingBudgetCriteria`. | **Keep & unlock for Muse.** |
| **`loop_contrast`** (`loop_cd.py`, 521 LOC) | **100% DEAD CODE** | `SUPPORTED_LOOP_MODEL_TYPES` only matches `inkling2_loop` / `inkling2_loop_text` (`loop_cd.py:29-32`). Zero native models in `models/registry.py` are looped, `mlx-vlm` is gone, and no local checkpoints carry `loop_config`. Capability can never activate. | **Delete** (plus dead `loop` Loom lens). |
| **`layer_contrast` / DoLa** (`layer_cd.py`, 689 LOC) | **Alive on 4/5 native families** (unsupported on Mistral 5; 25+ dead `mlx-vlm` types in allowlist) | **Has a real 5.1x Muse `output_multiplier` bug** and disables MTP/DFlash. | **Keep for API compat**: extract `ThinkingPhaseSession`, prune 25 dead `mlx-vlm` names, and replace `_project_captured_hidden` with `lm.speculative_logits_from_hidden(h_last)` (fixes Muse automatically under *Derive, Don't Copy*). |

### Specific Bugs & Salvage Findings in `layer_cd.py`
1. **Muse Glimmer 1.5 `output_multiplier` bug:** `models/muse_glimmer/language.py:456` computes `self.lm_head(hidden) * self.output_multiplier` (`0.196116` on Muse 1.5) *before* softcapping at `20.0`. `layer_cd.py:_project_captured_hidden()` (`L264-295`) applies `lm_head` and `softcap=20.0` **without `output_multiplier`**, making reference logits **5.1x hotter** and saturating `tanh` before contrasting against `z_final`.
2. **Speculative decode kill:** `layer_contrast > 0` disables MTP/DFlash drafting completely (`vlm_engine.py:1216-1220`) and disables `_supports_batch_invariant_decode` on every Qwen 4 reply token (`layer_cd.py:312`).
3. **25+ dead `mlx-vlm` entries:** `SUPPORTED_LAYER_CONTRAST_MODEL_TYPES` (`layer_cd.py:40-79`) still enumerates retired `mlx-vlm` families (`llama`, `deepseek_v4`, `glm_moe_dsa`, `lfm2`, `nemotron_h`, `kimi_k3`, `minimax_m3`, `laguna`, `ricursive`, `inkling2`, etc.) while missing `mistral5`.
4. **High-value salvage:** `ThinkingPhaseSession` + `make_phase_session_from_template()` (`layer_cd.py:537-689`) cleanly tracks `<think>` / `<|channel>thought` / `to=self` phases and is already hooked into `b1_runner.py` (`L1355`, `L1573`, `L1687`). Extracting it into `providers/common/thinking_phase.py` unlocks both **reply-only anti-slop samplers** and **Muse multi-token channel-hop thinking budgets**.

---

## 2. 2025–2026 Cross-Engine Sampler & Decoding Matrix

| Feature / Sampler | `heylook` MLX (`v2.0.545`) | `mlx-lm` (Dec 2026) | `llama.cpp` (`b13415+`) | `vLLM` (v1, Dec 2026) | `SGLang` (2026) | `ExLlamaV3` (Dec 2026) | `KoboldCPP` / `TabbyAPI` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Temp / Top-K / Top-P** | Native (temp-first + Metal top-k) | Native (truncates before temp, as `llama.cpp`'s default order does) | Native (CPU + GPU) | Native | Native | Native (`SS_Fused`) | Native |
| **Min-P** (`arXiv:2407.01082`) | Native (zero-sort log-space) | Native | Native (CPU + GPU) | Native | Native (FlashInfer) | Native (`SS_Fused`) | Native |
| **Rep / Pres / Freq Penalties** | Rep + Pres (gen-only, MTP-safe) | Rep + Pres + Freq | Native (CPU + GPU) | Native | Native | Native (w/ decay) | Native |
| **XTC** (Exclude Top Choices) | Not wired | Native (`apply_xtc`, coin-flip) | Native (coin-flip) | No (custom LP) | No (custom LP) | Native (`SS_XTC`, **expectation-averaged**) | Native |
| **DRY** (N-gram penalty) | Not wired | No | Native (O(N) Z-alg) | Example LP (`dry.py`) | No (custom LP) | Native (`SS_DRY`) | Native |
| **Top-$n\sigma$** (`arXiv:2411.07641`) | Not wired | No | Native (`#22645` opt) | No | No | No | Native (`llama.cpp`) |
| **Adaptive-P** (`#17927`) | Not wired | No | Native (`#17927`) | No | No | Native (`SS_AdaptiveP`) | Native (`llama.cpp`) |
| **Dynatemp / Typ-P / Mirostat** | Not wired | No | Native (`temp_ext` GPU) | No | No | No | Native |
| **DoLa / Contrastive** | `layer_contrast` (bypass `<think>`) | No | No | No | No | No | No |
| **Thinking Budget / Loop Guard** | `GracefulThinkingBudgetCriteria` | No | `--reasoning-budget` + message | `thinking_token_budget` + rep detect | `--enable-strict-thinking`, `thinking_budget` | `LoopDetector` | Helpers |
| **Text CFG / Negative Prompt** | No | No | Removed (TTS/diff only) | No | No | `# TODO` | Legacy V2 |

---

## 3. Native Pure-MLX + Metal Sampler Engineering Blueprint

### 3.1 Target Temp-First Pipeline Ordering
Heylook scales by temperature *before* support truncation (`providers/common/samplers.py:9-16`), so `min_p` and `top_p` see the tempered distribution; `mlx-lm` and `llama.cpp`'s default order truncate first. New controls slot in cleanly:

```text
raw logits z  (shape: [B, V])
  ├─ 1. Logit penalties (pre-temp, generated_only, reply-gated if enabled):
  │     repetition_penalty -> presence_penalty -> DRY  (additive -penalty)
  ├─ 2. Logit-space scale/shift-invariant filter (full finite vocab):
  │     Top-NSigma  (masks z_i < max - n * std to -inf)
  ├─ 3. Temperature scaling (temp > 0):
  │     z' = z * (1 / eff_temp)
  ├─ 4. Support truncation & normalization (fast_sampling.py):
  │     top_k (Metal fused_topk_logprobs) -> logsumexp (if top_p | xtc | adaptive_p)
  │     -> top_p -> min_p
  ├─ 5. Probability-space anti-slop (deterministic, zero-RNG, reply-gated):
  │     SS_XTC  (ExLlamaV3 expectation-averaged, division-free log-space)
  └─ 6. Terminal selector:
        Adaptive-P (stateful GPU-scalar EMA, reply-gated)  OR  categorical(logprobs)
```

> `b1_runner.py:268` shifts logits by `-logsumexp(z)` before invoking `sampler()`. Both `DRY` (additive) and `Top-NSigma` (shift- and scale-invariant) are invariant to constant shifts, **but** masking tail tokens to `-inf` *before* `logsumexp` changes `Z` for `top_p`, `SS_XTC`, and `Adaptive-P` (matching `llama.cpp`'s `common/common.h:276-281` ordering).

---

### 3.2 Deterministic Expectation-Averaged XTC (`SS_XTC`)

Comparing `llama.cpp` (`llama-sampler.cpp:2351`), `mlx-lm` (`sample_utils.py:233`), and `ExLlamaV3` (`custom.py:653-750`):
- Both `llama.cpp` and `mlx-lm` use a stochastic coin flip (consuming RNG per step, breaking MTP/DFlash verify alignment). `mlx-lm` also masks protected tokens *after* computing `min_above` (bug: if the least-likely qualifying token is protected, higher unprotected tokens still drop).
- `ExLlamaV3`'s `SS_XTC` computes the **exact expectation average** over both coin-flip outcomes with **zero RNG** and masks protected tokens *before* finding the least-likely qualifying token.

**Exact division-free log-space formula** (over descending normalized `probs` of top `k_xtc` tokens):
- No-op when `p <= 0.0` or `t > 0.5` (at most one token can have `prob > 0.5`).
- Exact top-K bound: `k_xtc = dim if t <= 0.0 else min(dim, int(1.0 / t) + 1)` (for default `t = 0.10`, `k_xtc <= 11`; for all `t >= 0.015625`, `k_xtc <= 64`, fitting directly inside existing Metal `fused_topk_logprobs`).
- Qualifying mask: `qualifies = (probs >= t) & ~protected_mask[top_idx]`.
- Keep least-likely qualifying token:
  ```python
  counts = mx.sum(qualifies, axis=-1, keepdims=True)
  excluded = qualifies & (mx.cumsum(qualifies.astype(mx.int32), axis=-1) < counts)
  m = mx.sum(mx.where(excluded, probs, 0.0), axis=-1, keepdims=True)
  ```
- Multiplying ExLlamaV3's `(1 - p) / (1 + p * m / (1 - m))` by `(1 - m)/(1 - m)` eliminates `0/0` NaN when `p == 1.0` and `m -> 1.0`:
  $$s = \frac{(1 - p)(1 - m)}{\max(1 - m(1 - p),\ 10^{-30})}$$
- Apply in log-space: `log_p = mx.where(excluded, log_p + mx.log(s), log_p)` (with `s = 0` -> `-mx.inf` cleanly hard-excluding when `p == 1.0`). When `counts <= 1`, `excluded` is all `False` -> exact no-op.
- **Post-truncation normalization & Leviathan verify requirement (critical catch):**
  1. Inside `_sparse_top_k`, `sorted_vals` after `top_p`/`min_p` only sums to the truncated nucleus mass (`< 1.0`), so `SS_XTC`'s `probs` and `m` **must** be computed from `mx.softmax(sorted_vals, axis=-1)` *after* `top_k`/`top_p`/`min_p`.
  2. Scaling only `excluded` tokens leaves total mass $Z_{\text{new}} = \frac{1 - m}{1 - m(1 - p)} < 1$. While `mx.random.categorical(log_p)` is shift-invariant, `SparseDraftProbs.probs` and `p_val` in `leviathan_verify_sparse` / `block_verify_sparse` (`providers/common/samplers.py`) require normalized probabilities summing to `1.0` -> always re-normalize via `mx.softmax(log_p, axis=-1)` afterward.
  3. **`top_k == 0` path:** Never truncate support to `k_xtc <= 64` when `top_k == 0, top_p = 0.95` — after `SS_XTC` attenuates the `probs >= t` head, sampling must still draw from the `probs < t` tail. Therefore `SS_XTC` must run in all three paths (`_sparse_top_k`, `nucleus_support` top-512 in `fast_sampling.py`, and dense `_scale_and_truncate`), and `_sparse_top_k` must pass `normalize=(use_top_p or use_xtc)` to `fused_topk_logprobs`.
- **Protected token mask:** Union of `collect_control_token_ids(processor, lm)` (`loop_cd.py:153-193`) and every token ID whose piece contains `"\n"` (`custom.py:653-661`), cached once per tokenizer as a 1-D `(V,)` `mx.bool_` array.

---

### 3.3 Logit-Space `Top-NSigma`

Matches `llama.cpp` (`llama-sampler.cpp:3210-3247`, disabled when `n <= 0.0`):
- Over finite logits $F = \{i : \text{isfinite}(z_i)\}$, $C = |F|$:
  $$m = \max_{i \in F} z_i, \qquad \tilde{z}_i = z_i - m$$
  $$\mu = \frac{1}{C} \sum_{i \in F} \tilde{z}_i, \qquad \sigma = \sqrt{\frac{1}{C} \sum_{i \in F} (\tilde{z}_i - \mu)^2}$$
  $$\text{cutoff} = m - n \cdot \sigma, \qquad z'_i = \text{where}(z_i \ge \text{cutoff},\ z_i,\ -\infty)$$
- Subtracting $m$ before squaring prevents catastrophic cancellation; guarding `C > 1` prevents `NaN` on fully-masked rows.
- Commutes cleanly with `min_p` (since $m$ is never removed). Pure `mx.*` shifted 2-pass is zero-sync; if profiling at `V=128k–262k` warrants it, `_TOPK_STAGE1_SOURCE` (`fast_sampling.py:39-84`) can emit `(bmax, blse, bsum, bsumsq, bcnt)` in one Metal pass.

---

### 3.4 DRY (Don't Repeat Yourself)

Matches `llama.cpp` (`llama-sampler.cpp:3290-3683`) & `ExLlamaV3` (`custom.py:878-1059`):
- Disabled when `dry_multiplier == 0.0`, `dry_base < 1.0`, or `dry_penalty_last_n == 0`.
- Float32 exponent clamp: `max_exponent = int(88.7228391f / logf(dry_base))` when `dry_base > 1.000001f`, else `0`.
- For each candidate next token $t$ extending a repeated suffix of length $L \ge \text{dry\_allowed\_length}$ (bounded by `rep_limit`, the distance to the nearest sequence breaker), and $t$ not a breaker/control token:
  $$z'_t = z_t - \text{dry\_multiplier} \cdot \text{dry\_base}^{\min(L - \text{dry\_allowed\_length},\ \text{max\_exponent})}$$
- **Zero-sync MLX design:**
  1. `b1_runner.py:257` currently converts CPU `context_tokens: list[int]` to `mx.array(context_tokens)` before calling processors. Add a `_heylook_takes_host_tokens = True` protocol flag so DRY receives the host `list[int]` directly (zero `.tolist()` GPU sync!).
  2. Run the O(W) reverse Z-algorithm (`llama-sampler.cpp:3466-3506`) on CPU (cost not yet timed).
  3. When no repeats match (most prose steps), return `logits` untouched with **zero GPU launches**.
  4. When $M > 0$ tokens match, scatter-subtract onto a 1-D `(V + 1,)` padded vector (redirecting out-of-range IDs to index `V`, honoring the 2026-09-04 Metal bounds-safety rule at `providers/common/samplers.py:336-346`) and compute `logits - delta[:-1]`.
- **Sequence breakers:** Default `["\n", ":", "\"", "*"]` (matching `llama.cpp` `common/common.h:271`), plus always exempt special/control tokens; cache single-token breaker ID sets per `(tokenizer, tuple(breakers))`. Scoped via `generated_only()` on MLX (same documented difference vs `llama-server`'s prompt-tail scan as `repetition_penalty`).

---

### 3.5 Adaptive-P (`llama.cpp` PR `#17927`)

Matches `llama.cpp` (`llama-sampler.cpp:3723-3875`):
- Disabled when `adaptive_target < 0.0` (match `llama.cpp`, **not** ExLlamaV3's `== 1.0`). `decay` clamped to `[0.0, 0.99]` (default `0.90`).
- Per-request GPU `mx.float32` scalars: `weighted_sum = target / (1 - decay)`, `total_weight = 1 / (1 - decay)`.
- Per step (over surviving post-truncation probabilities $p^{\text{orig}}$):
  $$\hat{\tau}_t = \text{clamp}(2\tau - \text{weighted\_sum}/\text{total\_weight},\ 0,\ 1)$$
  $$d_i = \left|\frac{p_i^{\text{orig}} - \hat{\tau}_t}{0.3}\right|, \qquad \ell_i = \text{where}(z_i > -\infty,\ 5.0 - 10.0 \cdot \frac{d_i^2}{1 + d_i},\ -\infty)$$
- Sample via `RequestRNG.next_key()`; update EMA on GPU with `mx.take_along_axis(p_orig, local_idx, axis=-1)` **only on committed reply tokens** (skip bypassed `<think>` spans and forced budget tokens).

---

### 3.6 Speculative Decoding Compatibility Matrix (`MTP` / `DFlash` / `DSpark`)

| Sampler | Lossless Leviathan / Block Verify? | `SparseDraftProbs`? | Wiring Strategy |
| :--- | :---: | :---: | :--- |
| **`Top-NSigma`** | **Yes (100% lossless)** | **Yes** | Stateless row-wise transform over `(n_draft+1, V)`. No drafting blocker. |
| **`SS_XTC`** (Expectation-Avg) | **Yes (100% lossless)** | **Yes** | Deterministic `f(logits_row) -> probs_row`, zero RNG. Runs inside `_sparse_top_k` & `nucleus_support` for all `t >= 0.002`. **Beats coin-flip XTC decisively.** |
| **`DRY`** | **Yes (with verify hook)** | **Yes** | Same CPU history hook as `apply_mtp_penalties` (`speculative_verify.py:181-197`, `gen_history + draft_list[:pos]`) with `_heylook_mtp_safe = True` + `_heylook_takes_host_tokens = True`. |
| **`Adaptive-P`** | **No** | **No** | Gate in `drafting_blocker_info(code="adaptive_p")` (`vlm_engine.py:1185-1236`): stateful EMA + nonlinear mode shift breaks parallel block verify. |
| **Reply-only gated `SS_XTC` / `DRY`** | **Yes (with `phase_session.clone()` + row mask)** | **Yes** | `verify_speculative_round` calls `sparse_checked(penalized)` once on the entire `(n_draft + 1, V)` matrix. Snapshot `ThinkingPhaseSession` before verify to build a `(rows, 1)` boolean mask `apply_xtc_rows` (e.g. `[False, True, True, True, True]` when a block crosses `</think>` / `to=user<|message|>` mid-round) and gate `excluded = excluded & apply_xtc_rows`, then commit `observe_tokens(round_tokens)`. Keeps boundary rounds batched, zero-sync, and 100% lossless. |

---

### 3.7 `ThinkingPhaseSession` Extraction & Muse Multi-Token Channel-Hop Budget

1. **Extract `providers/common/thinking_phase.py`** from `layer_cd.py:537-689` (add `clone()` for speculative verification; re-export in `layer_cd.py` if retained). Allocate `phase_session` in `b1_runner.py:684` whenever any phase-gated feature is active (already hooked at `L1355`, `L1573`, `L1687`).
2. **Unlock Muse `thinking.budget_tokens` & `thinking_loop_guard` on MLX:**
   - `GracefulThinkingBudgetCriteria._forced_sequence` (`thinking_budget.py:375, 404-408`) is **already an arbitrary-length `list[int]`** drained token-by-token in both `b1_runner.py:1544-1570` and `speculative_session.py:122-138`.
   - Delegate open/close tracking in `BEFORE_THINK`/`IN_THINK` to `ThinkingPhaseSession` (handles Muse `to=self` / `<|eom|>` / `to=user` via `RecipientChannelParser`).
   - Encode `close_sequence = "<|eom|><|start|>assistant to=user<|message|>"` via `tokenizer.encode(..., add_special_tokens=False)` into `_forced_sequence`, and in `ThinkingState.CLOSING` (`thinking_budget.py:635-646`) drain unconditionally whenever `0 < self._forced_index < len(self._forced_sequence)` — **critical catch:** token 0 of Muse's close sequence is `<|eom|>`, so checking `token_id == self.thinking_end_token_id` before finishing `_forced_sequence` would prematurely call `_enter_done()` after `<|eom|>` and drop `<|start|>assistant to=user<|message|>`.
   - Keep GGUF gated at `400` in `capabilities.py` / `validate_thinking_budget_support()` until `llama-server` supports multi-token channel hops.
3. **Wire & store contract rules when retiring `loop_contrast` / adding `ThinkingConfig.prefix`:**
   - **Retiring `loop_contrast`:** Add `"loop_contrast"` to `MessageCreateRequest._reject_retired_fields_payload` (`schema/messages.py`, `422` if sent — repo rule forbids silently ignoring retired fields) and scrub any stored presets/fixtures in `data/conversations.db` because `SamplerParams` uses `ConfigDict(extra="forbid")`.
   - **`ThinkingConfig.prefix` + `POST /v1/cache/warm`:** `CacheWarmRequest` reuses `ThinkingConfig`. When `thinking.prefix` is passed to `/v1/cache/warm`, warm the rendered generation prompt + open `thinking.prefix` when `open_final_user_turn=False`, and refuse (`400`) or ignore explicitly when `open_final_user_turn=True`.
   - **`cartridge.py` & `response_format`:** Keep `providers/common/cartridge.py` separate from dead-code cleanup (zero `mlx-vlm` deps, lazy MLX imports, builds `heylook_prefix_snapshot_v1` directly). Keep `response_format` grammar deps parked (removed in `v2.0.469`; blocks MTP/DFlash).
   - **Truthful `image_max_tokens`:** Gemma 4's `vision_feature_cache.py` already keys on `f"gemma4_img:{hash}:{expected_tokens}"`; if exposing `image_max_tokens` per request, enforce `max_pixels` downscaling on Qwen/Muse/Mistral alongside `max_soft_tokens` on Gemma 4 so it is never a silent no-op (honoring why `vision_tokens` was removed in `v2.0.64`).

---

### 3.8 GGUF `llama-server` Parity Map & Wire Gotchas

Source: `common/common.h:245-271`, `tools/server/server-schema.cpp:91-177, 473-482`, `common/sampling.cpp:352-415, 956-986`.

| Canonical Key (`ChatRequest`) | `llama-server` Key | Type | `KNOBS_OFF` Default | Bounds / Disable Condition | Parity Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `xtc_probability` | `xtc_probability` | `float` | `0.0` | `[0.0, 1.0]` (`0.0` = off) | MLX deterministic `SS_XTC`; GGUF coin-flip XTC |
| `xtc_threshold` | `xtc_threshold` | `float` | `0.10` | `[0.0, 1.0]` (`> 0.5` = off) | `depends_on: {"xtc_probability": ">0"}` |
| `top_n_sigma` | `top_n_sigma` | `float` | `-1.0` | `<= 0.0` = off | Identical logit-space cutoff |
| `dry_multiplier` | `dry_multiplier` | `float` | `0.0` | `ge=0.0` (`0.0` = off) | MLX gen-only; GGUF includes prompt tail |
| `dry_base` | `dry_base` | `float` | `1.75` | `ge=1.0` | `llama-server` resets `< 1.0` to `1.75` |
| `dry_allowed_length` | `dry_allowed_length` | `int` | `2` | `ge=0` | Exact match |
| `dry_penalty_last_n` | `dry_penalty_last_n` | `int` | `64` | `ge=0` (`0` = off) | Do **not** use ExLlamaV3 `0 = full context` |
| `dry_sequence_breakers` | `dry_sequence_breakers` | `list[str]` | `["\n", ":", "\"", "*"]` | 1..64 items, max 40 chars | MLX single-token substring + control exempt |
| `adaptive_target` | `adaptive_target` | `float` | `-1.0` | `<= 1.0` (`< 0.0` = off) | **Gotcha below!** |
| `adaptive_decay` | `adaptive_decay` | `float` | `0.90` | `[0.0, 0.99]` | `depends_on: {"adaptive_target": ">=0"}` |

> **Critical `llama-server` gotchas for `adaptive_p`:**
> 1. `common/sampling.cpp:395-408` **silently ignores `adaptive_target`** unless `"adaptive_p"` (canonical underscore; `common_sampler_types_from_names` also aliases kebab-case) is explicitly included in the request's `"samplers"` array:
>    `["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature", "adaptive_p"]`.
> 2. **Greedy trap (`sampling.cpp:406-415`):** Whenever `"adaptive_p"` is present in `"samplers"`, `use_adaptive_p` becomes `true` and skips the `else` branch that attaches `llama_sampler_init_greedy()` at `temp == 0.0`. Only emit the explicit `"samplers": [..., "adaptive_p"]` array when **`adaptive_target >= 0.0` AND `temperature > 0.0`**!

---

## 4. Prioritized Rankings: Top 3, Top 10, and Bottom 10

Re-ranked after auditing `loop_cd.py` / `layer_cd.py` and verifying `llama.cpp` / `ExLlamaV3` internals against your actual workflows (Gemma 4 + Muse 1.5 + Qwen 4 across `h3 image studio` and creative Chat/Loom):

### Still Your Top 3?
**Yes—with one small refinement:** #1 and #2 stay at the very top (now even stronger after confirming `SS_XTC` is 100% MTP-safe and `thinking_prefix` is already half-built), and #3 gets paired with the **dead-code cleanup (`loop_cd.py` deletion + `ThinkingPhaseSession` extraction)** because extracting `ThinkingPhaseSession` is the shared foundation for both Muse thinking budgets and reply-only `SS_XTC`.

### Top 10 (Highest Real Leverage -> Ordered)
1. **Extract `ThinkingPhaseSession` + delete dead `loop_cd.py` (`loop_contrast`)** — Removes 521 lines of dead `mlx-vlm` code and creates the clean phase-tracking primitive that unlocks #2, #3, and #4 safely on reasoning models.
2. **`thinking_prefix` (`ThinkingConfig.prefix` / thought-starter steering)** — ~30–50 LOC over existing `_append_thinking_resume()` / `thinking_resume_opener()` across all 5 families. Motivated by *Thinking Intervention* and *ThinkPilot* (text inserted into the reasoning trace steers it) and by *Thought Anchors* (planning and backtracking sentences carry outsized weight wherever they occur in the trace, not only at its start). Its effect on Gemma 4, Muse 1.5 and Qwen 4 has not been measured: the planned live A/B never ran.
3. **Reply-scoped Deterministic `SS_XTC` (`xtc_probability`, `xtc_threshold`) + GGUF parity** — Biggest real jump in creative anti-slop diversity, zero RNG, 100% lossless with MTP/DFlash speculative verify, automatically bypasses `<think>` / `to=self` via `ThinkingPhaseSession`, and wires into `llama-server` for free.
4. **Muse multi-token channel-hop `thinking.budget_tokens` + `thinking_loop_guard`** — ~50–80 LOC reusing `_forced_sequence` in `GracefulThinkingBudgetCriteria`. Directly fixes Muse 1.5's `xhigh` over-thinking spirals while keeping thinking on when you want a short sanity check.
5. **`scripts/chat_templates.py probe --vision` + live Gemma 4 / Muse 1.5 / Qwen 4 sweep** — Verifies `h3 image studio`-style `[image, strict instruction]` compliance, checks Gemma 4's `280` default against `560/1120` (the model card advises higher budgets for OCR and small text; no loss at `280` has been measured here), and turns gray-zone variants (`04-bare-direct`, `05-bare-minimal`, `04-no-effort-direct`) into hard data.
6. **Logit-space `Top-NSigma` (MLX + GGUF parity)** — Tiny (~20 LOC), zero-sync, 100% lossless with MTP/DFlash, temperature-invariant protection against tail gibberish at high `temp` or low-bit quants.
7. **Reply-scoped `DRY` (host-token Z-algorithm in MLX + GGUF parity)** — Best structural anti-repetition weapon for long-form multi-turn prose without `repetition_penalty`'s grammar/code breakage; zero GPU overhead when no repeats match.
8. **Verbalized Sampling (`p < 0.10` tail ideation) + `h3 image studio` Starter Presets + Loom `xtc` Fork Lens** — Zero-risk prompt/preset leverage (1.6–2.1x diversity per the ICML 2026 *Verbalized Sampling* abstract, plus clean single-turn VLM extraction presets).
9. **Prune the 5 redundant `preserve_thinking`-only `.jinja` variants + add depth selector to preview UI** — Simplifies `#/models` and lets you visually inspect `low`/`medium`/`xhigh` or Muse verbatim numbers in preview.
10. **Fix `layer_contrast` (`layer_cd.py`) cleanly via `lm.speculative_logits_from_hidden(h_last)`** — Prune the 25 dead `mlx-vlm` model types and replace `_project_captured_hidden`'s hand-copied norm/head/softcap block with `lm.speculative_logits_from_hidden(h_last)` (fixes Muse 1.5's 5.1x `output_multiplier` automatically under *Derive, Don't Copy* without breaking external callers).

### Bottom 10 (Lowest Value / Active Traps — Skip or Defer)
1. **GUI drag-and-drop Jinja template builder** — High UI bloat, duplicates runtime kwargs, encourages fragile static template forks.
2. **Classifier-Free Guidance (CFG / negative prompting) for text/VLMs** — 2x compute/KV cost, broken by prefix-leakage collapse on CoT and overguidance on VLMs; already dropped by `llama.cpp` and `ExLlamaV3`.
3. **Forced `"Wait"` budget-forcing extensions (`s1`-style)** — Dec 2026 re-evaluation (`arXiv:2612.02436`) showed `"Wait"` appends add run-to-run noise rather than accuracy beyond clean budget capping.
4. **Inventing synthetic XML tags or custom roles in Jinja** (`<style>`, `<director>`, `/slash` fake tools) — Fights post-training, breaks prefix caching, and breaks `llama.cpp`'s PEG autoparser.
5. **Unconstrained runtime activation steering inside `heylookllm` chat** — *Steering Externalities* (`arXiv:2602.04896`) showed compliance- and format-style steering vectors raise jailbreak success on 7B–8B instruct models (it does not measure reasoning); keep steering experiments inside `apps/steering-lab/`.
6. **Legacy samplers (`Mirostat v1/v2`, `TFS`, `Top-A`, `Typical-P`, `Smoothing/Quadratic`)** — Superseded by `min_p`, `Top-NSigma`, `SS_XTC`, and `DRY`; `TFS` was already removed upstream in `llama.cpp`.
7. **Stacking `repetition_penalty > 1.05` on top of `DRY`/`XTC`/`presence_penalty`** — Compounds distortions, wrecks Markdown/code/JSON, and loops `<think>` blocks.
8. **Ad-hoc `{` JSON assistant prefills on thinking-enabled requests** — Collides with `<think>`/`to=self` boundaries and constrained grammars (and deprecated by Anthropic on Claude 4.6).
9. **Fine-grained numeric Muse effort tuning (`4` vs `6` vs `12`) or invented effort adjectives** — Untrained noise compared to `thinking_prefix` + `thinking.budget_tokens`.
10. **Antislop dictionary backtracking inside streaming AR/speculative decode** — Great in offline `koboldcpp` non-thinking prose, but rollback/backtracking clashes with streaming SSE, KV prefix caching, and thinking blocks (use `SS_XTC` + `DRY` + Loom Fork xN instead).
