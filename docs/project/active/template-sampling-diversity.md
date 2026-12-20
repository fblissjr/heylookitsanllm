# Chat-Template, Boundary Control & Creative Diversity Research Plan

- **Status:** Active
- **Started:** 2026-12-20
- **Baseline:** `v2.0.543` (`cc3bc404`, rebased alongside `v2.0.544`)
- **Research Scope:** 2025–2026 inference-engine sampling (`mlx-lm`, `heylook` pure-MLX, `llama.cpp`, `vLLM v1`, `SGLang`, `ExLlamaV3`, `ExLlamaV2/TabbyAPI`, `KoboldCPP`), boundary/template steering literature, and Dec 2026 community findings for **Gemma 4**, **Muse Glimmer 1.0/1.5**, and **Qwen 3.5/3.8/4**.
- **Permanent Technical Blueprint:** [../../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) (exact MLX/Metal math, `llama.cpp` / `ExLlamaV3` code-level audit, speculative-decode compatibility matrix, `loop_cd`/`layer_cd` audit, and Top 10 / Bottom 10 rankings).

## Goal & Done Criteria

Turn chat-template hygiene, thinking-boundary steering, and creative output diversity into evidence-backed, low-maintenance runtime levers tailored to two core Heylook workflows:
1. **Single-turn multimodal / instruction apps** (e.g., `h3 image studio` passing images + strict instructions over `/v1/messages` with zero harness bloat, zero preamble, and zero over-reasoning spirals).
2. **Multi-turn creative exploration** (Chat & Loom with high lexical/opening diversity, strong voice, and minimal KV-cache churn).

**Done means:**
- Live `scripts/chat_templates.py probe` baselines (text + `--vision`) recorded for Gemma 4, Muse Glimmer 1.5, and Qwen 4.
- Approved waves below (`thinking_prefix`, Muse multi-token channel-hop thinking budget/loop guard, and reply-scoped anti-slop samplers) shipped with unit/contract coverage and verified live on Metal.
- Redundant static `.jinja` variants pruned where runtime kwargs supersede them, and deferred items parked in [../BACKLOG.md](../BACKLOG.md).

## Owned Scope & Coordination

- **Owned files:** `scripts/chat_templates.py`, `src/heylook_llm/data/chat_templates/`, `src/heylook_llm/data/presets/*.md`, `src/heylook_llm/chat_template_files.py`, `src/heylook_llm/thinking_controls.py`, `src/heylook_llm/providers/common/{samplers,fast_sampling,thinking_budget,template_info,vlm_inputs,layer_cd}.py`, `src/heylook_llm/providers/llama_server_provider.py`, `src/heylook_llm/{config,samplers,capabilities,db,preset_io,preset_api}.py`, `src/heylook_llm/schema/{messages,converters}.py`, `frontend/js/{settings,model-config,preset-io}.js` (minimal data-field syncs only), `frontend/applets/loom/substrates.js`, [../../sampling_and_steering_recipes.md](../../sampling_and_steering_recipes.md), and corresponding tests/docs.
- **Coordination:**
  - Leave parallel quantization work (`scripts/convert_mlx.py`, `scripts/_quant_ops.py`, `docs/mlx_conversion_guide.md`) and `substrate-and-vision-hardening.md` (closed `v2.0.552`) untouched.
  - Coordinate with [./shared-prefix-batch-decode.md](./shared-prefix-batch-decode.md): write `ThinkingPhaseSession` (`providers/common/thinking_phase.py` with `.clone()` row-masking), `Top-NSigma`, and division-free post-truncation-renormalized `SS_XTC` (across `_sparse_top_k`, `nucleus_support` top-512, and dense `_scale_and_truncate`) natively over 2D `(B, V)` rows so `b1_runner` (`B=1`), speculative verify (`n_draft+1`), and `branch_runner` (`B=2..8`) share one implementation.
  - Coordinate with [./frontend-unification.md](./frontend-unification.md): keep `main` frontend edits strictly limited to minimal data-parity entries in `frontend/js/settings.js` (`PARAM_META`, incl. `type: "string"` if `thinking_prefix` joins `REQUEST_SAMPLER_FIELDS`), `frontend/js/preset-io.js` (`description`), and `frontend/applets/loom/substrates.js` (`test_arch_invariants.py` + `test_request_schema_parity.py`). All DOM/popover/sheet UI work runs in the `frontend-unification` worktree (`internal/worktrees/fe-unification`).

---

## 1. 2025–2026 Engine Sampler & Decoding Matrix

Verified against local checkouts (`coderef/mlx-lm` Dec 16 2026, `~/.heylook/llama.cpp` Dec 20 2026, `coderef/exllamav3` Dec 20 2026, `coderef/vllm` Dec 20 2026) and 2025–2026 upstream docs.

> **Key Heylook architectural fact:** Heylook removed `mlx-lm` and `mlx-vlm` completely in `v2.0.527`. Sampling runs on Heylook's own pure-`mlx.core` + Metal implementation (`src/heylook_llm/providers/common/samplers.py` + `fast_sampling.py`), which already fixes upstream `mlx-lm`'s broken `T=1.0`-before-temperature truncation bug. Upstream `mlx-lm` does ship `apply_xtc`, whereas `llama-server` (`~/.heylook/llama.cpp`) ships XTC, DRY, Top-$n\sigma$, Adaptive-P, Dynatemp, Typical-P, and Mirostat natively in C++—they simply are not yet mapped in `LlamaServerProvider._PAYLOAD_KEY_MAP`.

| Feature / Sampler | `heylook` MLX (`v2.0.543`) | `mlx-lm` (Dec 2026) | `llama.cpp` (`b13415+`) | `vLLM` (v1, Dec 2026) | `SGLang` (2026) | `ExLlamaV3` (Dec 2026) | `KoboldCPP` / `TabbyAPI` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Temp / Top-K / Top-P** | Native (temp-first + Metal top-k) | Native (unscaled trunc bug) | Native (CPU + GPU) | Native | Native | Native (`SS_Fused`) | Native |
| **Min-P** (`arXiv:2407.01082`) | Native (zero-sort log-space) | Native | Native (CPU + GPU) | Native | Native (FlashInfer) | Native (`SS_Fused`) | Native |
| **Rep / Pres / Freq Penalties** | Rep + Pres (generated-only, MTP-safe) | Rep + Pres + Freq | Native (CPU + GPU) | Native | Native | Native (w/ decay range) | Native |
| **XTC** (Exclude Top Choices) | Not wired (dropped `2026-09-25`) | Native (`apply_xtc`, coin-flip) | Native (coin-flip) | No (forks / custom LP) | No (custom LP) | Native (`SS_XTC`, **exact expectation-averaged**) | Native |
| **DRY** (N-gram penalty) | Not wired | No | Native (O(N) Z-alg) | Example custom LP (`dry.py`) | No (custom LP) | Native (`SS_DRY`) | Native |
| **Top-$n\sigma$** (`arXiv:2411.07641`) | Not wired | No | Native (`#22645` opt) | No | No | No | Native (`llama.cpp`) |
| **Adaptive-P** (`llama.cpp#17927`) | Not wired | No | Native (`#25830`) | No | No | Native (`SS_AdaptiveP`) | Native (`llama.cpp`) |
| **Dynatemp / Typical-P / Mirostat** | Not wired | No | Native (`temp_ext`, `typ_p`, `mirostat`) | No | No | No | Native (`V2`/`llama.cpp`) |
| **DoLa / Contrastive** | Native (`layer_contrast` + `loop_contrast`, `<think>` bypass) | No | No | No | No | No | No |
| **Thinking Budget / Loop Guard** | Native (`GracefulThinkingBudgetCriteria`, single-token close; Muse blocked) | No | Native (`--reasoning-budget` + `--reasoning-budget-message`) | Native (`thinking_token_budget` + `repetition_detection`) | Native (`--enable-strict-thinking`, `thinking_budget`) | `LoopDetector` | Helpers |
| **Text CFG / Negative Prompt** | No | No | Removed (TTS/diffusion only) | No | No | `# TODO` | Legacy V2 / UI |

---

## 2. 2026 Model-Specific Findings (Your Top 3 Families)

### A. Gemma 4 (`26B-A4B` MoE & `31B` Dense — April 2026)
- **Template hygiene:** Stock Gemma 4 is already clean when `tools` is unset—no vendor persona, no dates, no harness prose (only `<|think|>\n` when thinking is on). The two real wins of `gemma4/01-clean-creative` are fixing stock's unguarded block-form system content crash and unlocking `preserve_thinking` on plain multi-turn chats (stock hard-gates `preserve_thinking` to tool-call turns only).
- **Empty-thought prefill (`<|channel>thought\n<channel|>` vs. bare `<|turn>model\n`):** Stock prefills an already-closed empty thought block when thinking is off to suppress ghost thoughts. Naive regex parsers break on this (`huggingface/transformers#46561`, `openvinotoolkit/model_server#4773`). `gemma4/04-bare-direct` (no empty thought prefill) must be empirically probed via `chat_templates.py probe` before trusting as a default—some checkpoints spontaneously emit raw `<|channel>thought` without it.
- **Creative vs. reasoning split:** Community consensus is **disable thinking** (`enable_thinking=false`) for fiction/RP; active `<|channel>thought` makes Gemma 4 prose dry and over-analyzed. `31B` Dense noticeably beats `26B-A4B` MoE on long-form coherence and subtext; `26B-A4B` shines for fast interactive and single-turn VLM workloads.
- **Multimodal vision gotcha (`h3 image studio`):** Gemma 4's variable aspect-ratio encoder supports soft-token budgets `{70, 140, 280, 560, 1120}`. Defaulting to `280` blurs dense text/OCR/UI layouts—bump to `560` or `1120` for detail-heavy vision instructions. Note also that Gemma 4 does not allow images inside `system`, so downstream apps should place shared reference images *first* in the `user` message to hit Heylook's `_leading_user_image_prefixes` cache (`mlx_strategies.py:665`).
- **Baseline sampling:** `temp=1.0`, `top_p=0.95`, `top_k=64`, `repetition_penalty=1.0` (drop `temp` to `0.4–0.7` for tight editorial/extraction, or `0.0` for strict OCR/JSON).

### B. Muse Glimmer (`1.0` Aug 2026 / `1.5` Dec 18 2026 — Meta Superintelligence Labs)
- **Template hygiene (biggest win of all 3 families):** Stock Muse 1.5 **sandwiches** your system prompt inside `<|start|>system<|message|>...<|eot|>`—prepending Meta identity + `Knowledge cutoff` + `Current date` (breaks cross-day KV caching), rewriting `"Reasoning effort"` inside your prompt to `"Reasoning strength"`, and appending `Reasoning strength: 512.` (`xhigh`!) + the full `self` / `commentary` / `user` recipient essay. `muse_glimmer_1_5/01-clean-toggle` removes all of this, lets your frontend/Preset own token 0, and prefills `to=user<|message|>` when thinking is off.
- **Over-thinking & mid-thought refusal loops:** Community reports confirm Muse 1.5 **"overthinks like crazy"** at default `xhigh`, spinning internal scratchpads on trivial requests. Uniquely, its refusal decisions run **inside `to=self`** (*"This is disallowed. Must refuse."*), meaning prompt-end interventions fail while **in-thought steering (`thinking_prefix`)** and **hard thinking budgets** directly address the failure mode.
- **Structured output clash:** In `vLLM`, combining JSON-schema grammars with `to=self` reasoning blocks either stalls opening `to=self` or bypasses the schema; for strict JSON from Muse, disable thinking (`to=user<|message|>` prefill).
- **System-image advantage:** Unlike Gemma 4, Muse 1.5 natively renders `<|patch|>` inside `system`, so style-reference images in Presets or `h3 image studio` cache cleanly via `_system_prefixes`.
- **Baseline sampling:** `temp=1.0`, `top_p=0.95`, `top_k=64` with `reasoning_effort=low|medium` (or `off` for direct prose/extraction).

### C. Qwen `3.5` / `3.8` / `4` (`Qwen4-35B-A3B` Dec 2026)
- **Template hygiene:** Stock Qwen 4 emits a **separate first system turn** (`Reasoning effort is set to high.`) before your system message. `qwen4/01-clean-creative` drops the default to `low`; `qwen4/04-no-effort-direct` omits that extra turn completely (probe before making default).
- **The `presence_penalty = 1.5` repetition trap:** Official Qwen guidance splits sharply by mode:
  - **Non-Thinking / Creative Prose (`enable_thinking=false`):** `temp=0.7–1.0`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`, `repetition_penalty=1.0`.
  - **Thinking Mode (General / Coding):** `temp=1.0` (general) or `0.6` (coding/JSON), `top_p=0.95`, `top_k=20`, **`presence_penalty=0.0`** (or `0.0–0.1`), `repetition_penalty=1.0`. Hardcoding `presence_penalty=1.5` globally while thinking is active triggers infinite oscillation loops (*"Hmm—actually—let me..."*)—especially on low-bit quants or quantized KV caches.
- **System-image support:** Qwen 4 natively supports `<|vision_start|><|image_pad|><|vision_end|>` in `system` messages (`supports_system_media=True`).

---

## 3. Research Synthesis: What Works vs. What Breaks (2025–2026)

### Reliably Works (High Confidence)
1. **Staticizing templates for KV prefix stability:** Stripping `strftime_now(...)`, unused dynamic tool blocks, and multi-pass lookahead mutations (`ns_scan`) preserves near-100% prefix cache reuse across turns and days.
2. **Engine-enforced thinking caps with graceful close phrases:** Deterministic token caps + soft boundary transitions outperform prompt-level "think briefly" instructions (`llama.cpp` PR `#25961` / `#28356`, `vLLM` PR `#37112`, `SGLang` `thinking_budget`). Dec 2026 re-evaluation (*When Budget Forcing Fails*, `arXiv:2612.02436`) confirmed that `s1`'s forced `"Wait"` extensions add mostly run-to-run noise; **clean capping + graceful close** carries almost all the value.
3. **Boundary thinking steering (`thinking_prefix`):** Backed by three 2025–2026 papers:
   - *Thinking Intervention* (Wu et al., Mar 2025, `arXiv:2503.24370`): inserting/revising tokens inside `<think>` beats input-only prompting for instruction hierarchy and adherence.
   - *ThinkPilot* (Oct 2025, `arXiv:2510.12063`): short **think-prefixes** seeded at token 0 inside `<think>` steer reasoning efficiency and alignment training-free.
   - *Thought Anchors* (Macar et al., Jun 2025, `arXiv:2506.19143`): causal resampling proves the first 1–2 planning sentences inside `<think>` disproportionately determine the entire downstream trajectory.
4. **Reply-only scoping of anti-slop samplers (`XTC`, `DRY`, `Adaptive-P`):** Both engine benchmarks and 2026 community reports agree that `XTC`, `DRY`, `repetition_penalty > 1.0`, and `Adaptive-P` **break `<think>` / `to=self` blocks** (loops, language mixing, broken syntax/math) because logical self-correction legitimately repeats tokens and relies on top-1 transitions. Scoping them strictly to **reply tokens after thinking closes** (reusing Heylook's existing `ThinkingPhaseSession` from `layer_cd.py:537-689`) eliminates the failure mode while preserving full creative benefit.
5. **Exact expectation-averaged XTC (`ExLlamaV3` `SS_XTC`):** Scaling qualifying tokens deterministically via `(1-p)/(1 + p*m/(1-m))` instead of a per-step coin flip yields the same expected anti-cliché shift while remaining **100% compatible with MTP / DFlash speculative verification** and deterministic `seed` replay.
6. **Top-$n\sigma$ (`arXiv:2411.07641`, ACL 2025) + `min_p`:** Logit-space `max(l) - n * std(l)` is temperature-invariant and preserves reasoning/coherence at elevated temperatures or lower-bit quantization.
7. **Verbalized Sampling (`arXiv:2510.01171`, Zhang et al., ICML 2026) + Loom Fork xN:** Asking a model to enumerate $k$ tail candidates (`p < 0.10`) yields 1.6–2.3x ideation diversity training-free; pairing it with Loom's Fork xN + Fork Lenses fixes macro mode collapse past ~1,800 tokens where system-prompt anti-slop rules fade due to attention dilution.
8. **Antislop Backtracking + FTPO (`arXiv:2510.15061`, Paech et al., ICLR 2026):** Works well on non-thinking creative prose (`koboldcpp`, `antislop-vllm`), though backtracking requires rollback support outside normal streaming and must be excluded from `<think>`.

### Confirmed Traps & Anti-Patterns (Avoid / Skip)
- **GUI Jinja builder / drag-and-drop template composer:** High UI maintenance, duplicates runtime kwargs, encourages fragile static `.jinja` forks. Keep `scripts/chat_templates.py` as the single generator.
- **Inventing synthetic XML tags / roles inside Jinja** (`<style>`, `<director>`, `/slash` fake tools): Fights post-training, breaks prefix caching, and desyncs `llama.cpp`'s differential PEG autoparser (`common/autoparser`, PRs `#18675`, `#21551`).
- **Untrained effort scalars/adjectives** (Muse `4` vs `6` vs `12`, invented `"turbo"`/`"minimal"`): Mostly noise compared to `thinking_prefix`, `thinking.budget_tokens`, and `min_p`/`xtc`.
- **Classifier-Free Guidance (CFG / negative prompting):** Effectively obsolete on 2026 reasoning & VLM stacks (`2x` forward/KV cost, prefix-leakage collapse on CoT, overguidance drift on VLMs).
- **DoLa (`layer_contrast`) inside `<think>` or strict JSON/OCR:** Suppresses lower-layer logical/syntactic transitions; Heylook's existing `<think>` bypass in `layer_cd.py` is mandatory, and it should stay off for structured/OCR calls.
- **Ad-hoc `{` JSON prefill on thinking models:** Collides with open `<think>`/`to=self` tags and constrained grammar masks (Anthropic also deprecated trailing assistant prefills on Claude 4.6 with HTTP 400). Use thinking-off direct prefill or native `response_format` instead.
- **`continue_final_message=True` whitespace drift:** `transformers` `rindex()` splicing breaks on trailing newlines/spaces (`transformers#35433`, `#40687`); always validate continuation round-trips (already checked in `scripts/chat_templates.py check`).
- **Blindly stacking `repetition_penalty > 1.05` with `DRY` + `XTC` + `Adaptive-P`:** Compounds distortions, breaks Markdown/code fences, and collapses vocabulary—always disable legacy `repetition_penalty` (`1.0`) when `DRY` is active.
- **Unconstrained runtime activation steering in production chat:** *Steering Externalities* (Xiong et al., Feb 2026, `arXiv:2602.04896`) showed even benign style/helpfulness vectors routinely erode safety boundaries and degrade reasoning under high alpha; keep white-box steering isolated in `apps/steering-lab/`.

---

## 4. Heylook Codebase Reuse & Readiness Audit

| Capability | Current Status in Heylook | Exact Reuse Anchor | Effort to Complete |
| :--- | :--- | :--- | :--- |
| **`thinking_prefix`** | **Half-built** (all 5 families already have opener helpers) | `_append_thinking_resume()` (`vlm_inputs.py:1036-1051`), `thinking_resume_opener()` (`template_info.py:253-273`), `starts_inside_thinking()` (`reasoning_parser.py:818`) | **Small** (~30–50 LOC across `messages.py`, `converters.py`, `vlm_inputs.py`, `mlx_strategies.py`, `llama_server_provider.py`) |
| **Muse multi-token channel-hop `thinking.budget_tokens` & `thinking_loop_guard`** | **Half-built** (`_forced_sequence` already drains multi-token lists in AR + MTP/DFlash!) | `GracefulThinkingBudgetCriteria` (`thinking_budget.py:323-655`), `b1_runner.py:1544-1571`, `speculative_session.py:122-138`, `layer_cd.make_phase_session_from_template()` (`layer_cd.py:642-689`) | **Moderate** (~50–80 LOC: encode multi-token `<\|eom\|><\|start\|>assistant to=user<\|message\|>`, drain full `_forced_sequence` in `CLOSING`, gate MLX-only in `capabilities.py`) |
| **Reply-scoped Deterministic XTC (`SS_XTC`)** | **Not wired** (GGUF `llama-server` already supports `xtc_*` in C++) | `providers/common/samplers.py:380-560`, `ThinkingPhaseSession` (`layer_cd.py:537-689`), `llama_server_provider.py:308-323`, Loom `FORK_LENSES` (`substrates.js:10-43`) | **Moderate** (~80–120 LOC; deterministic `SS_XTC` keeps MTP/DFlash speculative verify working!) |
| **Reply-scoped DRY / Top-$n\sigma$ / Adaptive-P** | **GGUF ready in C++; MLX not wired** | `providers/common/samplers.py` (needs `tokenizer` passed from `mlx_strategies.py:368, 521` for DRY breaker IDs), `llama_server_provider.py:308-323` | **Moderate** (`Top-NSigma` is ~20 LOC in `fast_sampling.py`; `DRY` / `Adaptive-P` ~80–120 LOC each) |
| **Vision probe (`probe --vision`)** | **Text-only `probe` shipped (`cc3bc404`)** | `_synthetic_image_url` (`scripts/chain_probe.py:172`), `scripts/chat_templates.py` `cmd_probe` | **Small** (~40 LOC) |

---

## Open Decisions

1. **Sampler scope priority:** Ship **reply-scoped deterministic `SS_XTC` + `Top-NSigma`** first (tiny, zero-sync, MTP-safe), or include **`DRY`** (requires passing `tokenizer` into `samplers.build()` and disabling drafting or updating `speculative_verify.py`) in the same wave?
2. **`thinking_prefix` wire shape:** Expose as `ThinkingConfig.prefix: Optional[str]` on `/v1/messages` (cleanest Anthropic-adjacent extension) plus a `thinking_prefix` Preset knob?
3. **Bundled variant pruning:** After live `probe` verifies `01-*` + runtime `preserve_thinking`, collapse the 5 duplicate `preserve_thinking`-only `.jinja` variants (`gemma4/02-preserve-thinking`, `muse_glimmer_1_5/04-pure-diegetic`, `muse_glimmer_1_0/02-pure-diegetic`, `qwen4/02-drop-old-thinking`, `qwen3_8/02-drop-old-thinking`)?
4. **Muse `to=commentary` experimental variant:** Worth adding as an opt-in creative "Director's Notes" variant after Wave 0 probes confirm clean baseline behavior?

---

## Waves

### Wave 0 — Baseline Live Probe, Vision Parity & Schema Parity Cleanup
- [x] Fix pre-existing `tests/unit/test_request_schema_parity.py` parity gap from `v2.0.541` (`preserve_thinking`) — landed in `fdbaadab` (`v2.0.547`).
- [x] Wire frontend handoff backend hooks (`sources[].summary`, preview `reasoning_effort` + `reasoning_effort_supported`/`reasoning_effort_values`) and prune the 5 redundant `preserve_thinking`-only bundled variants (`22 -> 17`) — `v2.0.548`.
- [x] Add `--vision` (and `--thinking-prefix`) mode to `scripts/chat_templates.py probe` (reusing synthetic image fixture pattern from `scripts/chain_probe.py`) to verify `h3 image studio`-style `[image, strict instruction]` compliance, marker placement, and `vision_feature_hits` — `v2.0.551`.
- [x] Run live `scripts/chat_templates.py probe` (text + `--vision`) on `gemma-4-26B-A4B-it-qat-4bit-g32`, `meta-models_Muse-Glimmer-1.5-30B-INT4-mlx`, and `Qwen4-35B-A3B-MLX-8bit`; recorded OOD verdicts (`04-bare-direct`, `05-bare-minimal`, `04-no-effort-direct` all clean with `Leaks=0` and `VisOK=yes`) and diversity baselines in `internal/log/log_2026-12-20.md`.
- [x] **Gate:** `pytest tests/unit/test_request_schema_parity.py tests/unit/test_chat_template_files.py` green + live probe JSONs saved under `data/probe_*_baseline_20261220.json`.

### Wave 1 — First-Class `thinking_prefix` (Thought-Starter Steering) & Foundation Cleanup
- [x] Extract `ThinkingPhaseSession` (+ `.clone()` and `reply_mask_for_draft()`) into `providers/common/thinking_phase.py`, fix `layer_cd.py` to prefer `lm.logits_from_hidden(normed_h)` (fixing Muse 1.5 `output_multiplier`) and prune 25+ dead `mlx-vlm` types, and retire `loop_contrast` (`loop_cd.py`) across backend, 10 cleared frontend/E2E files, and `MessageCreateRequest` (`422` retired-field guard) — `v2.0.551`.
- [x] Add `prefix: Optional[str]` on `ThinkingConfig` (`schema/messages.py`) / `thinking_prefix` on `ChatRequest` (`config.py`, `converters.py`, `samplers.py`, `messages_api.py` `/v1/cache/warm` handling) — `v2.0.551`.
- [x] Wire into MLX via existing `_append_thinking_resume()` + `thinking_resume_opener()` (`vlm_inputs.py`, `mlx_strategies.py`) and `starts_inside_thinking()` (`reasoning_parser.py`), keeping KV system-prefix cache keys untouched — `v2.0.551`.
- [x] Wire into GGUF (`llama_server_provider.py`) via assistant `reasoning_content` prefill (or 400 clearly if unsupported on a non-thinking model) — `v2.0.551`.
- [ ] Expose in Chat/Loom Preset & thinking settings (`frontend/js/settings.js`, `frontend/core/ui/settings-panel.js`, gated on `enable_thinking` active) — deferred until `frontend-unification.md` lands.
- [ ] **Gate:** Unit + contract tests on Gemma 4, Muse 1.5, Qwen 4 (`test_thinking_prefix.py` green), plus live A/B `probe --thinking-prefix` on Gemma 4 & Muse 1.5 once Metal GPU is clear.

### Wave 2 — Muse Multi-Token Channel-Hop `thinking.budget_tokens` & `thinking_loop_guard`
- [x] Extend `GracefulThinkingBudgetCriteria` (`thinking_budget.py`) to accept multi-token `close_sequence` (`tokenizer.encode("<|eom|><|start|>assistant to=user<|message|>", add_special_tokens=False)`) and drain the full `_forced_sequence` in `ThinkingState.CLOSING` without premature single-token exit — `v2.0.553`.
- [x] Reuse `thinking_phase.make_phase_session_from_template()` so `GracefulThinkingBudgetCriteria` accurately enters/exits `to=self<|message|>` on Muse 1.5/1.0 (`vlm_inputs.py`, `thinking_phase.py`, `mlx_strategies.py`, `mlx_describe.py`, `samplers.py`) — `v2.0.553`.
- [x] Unlock `thinking_budget` and `thinking_loop_guard` capabilities for MLX recipient-channel models in `capabilities.py` + `template_info.py` while keeping GGUF and Harmony gated (`400`) — `v2.0.553`.
- [x] **Gate:** Unit tests for multi-token forced hop + loop-guard breakout (`tests/unit/test_thinking_budget.py`) and live Metal test on `meta-models_Muse-Glimmer-1.5-30B-INT4-mlx` with `budget_tokens=48` + `thinking_prefix` — `v2.0.553`.

### Wave 3 — Reply-Scoped Anti-Slop Samplers (`SS_XTC`, `Top-NSigma`, optional `DRY` / `Adaptive-P`)
- [ ] Implement deterministic expectation-averaged `SS_XTC` (`xtc_probability`, `xtc_threshold`, protecting `\n` + EOS + structural tokens) and logit-space `top_n_sigma` in `providers/common/samplers.py` + `fast_sampling.py`.
- [ ] Scope XTC (and optional DRY / Adaptive-P) strictly to **reply tokens after thinking closes** by reusing `ThinkingPhaseSession` (`layer_cd.py:537-689`), preventing `<think>` / `to=self` corruption on reasoning models.
- [ ] Wire GGUF `_PAYLOAD_KEY_MAP` forwarding (`xtc_probability`, `xtc_threshold`, `top_n_sigma`, `dry_*`) in `llama_server_provider.py` for zero-cost GGUF parity.
- [ ] Add `xtc` / `anti-slop` Fork Lens in `frontend/applets/loom/substrates.js` and `PARAM_META` entries in `frontend/js/settings.js`.
- [ ] **Gate:** Unit tests verifying `<think>` bypass + MTP speculative verify parity + `scripts/chat_templates.py probe` before/after diversity delta (`unique_openings`, `distinct_2`, `distinct_3`, preamble rate).

### Wave 4 — Hygiene Cleanup & Creative Presets
- [x] Prune redundant `preserve_thinking`-only bundled variants (`22 -> 17`) and add `reasoning_effort` selector to `POST /v1/admin/models/{id}/chat-template/preview` — `v2.0.548`.
- [ ] Replace header-comment parser arming on direct variants with explicit metadata/non-comment structure where safe across MLX & GGUF.
- [x] Retire dead `loop_contrast` (`loop_cd.py`, adding `"loop_contrast"` to `_reject_retired_fields_payload` and checking stored presets) and fix `layer_cd.py` via `lm.logits_from_hidden(normed_h)` + pruning 25 dead `mlx-vlm` types — landed early in `v2.0.551` to unblock `frontend-unification.md`.
- [ ] **Self-documenting `presets.description` with safe `db.py` `v8 -> v9` recreate:** Add `description TEXT` (`Optional[str] = None`) across `src/heylook_llm/db.py` (`_PRESET_COLUMNS` + `_SCHEMA_SQL`), `PresetRecord` (`preset_io.py` + minimal `frontend/js/preset-io.js` YAML/JSON codec), and `PresetCreate`/`PresetUpdate`/`PresetResponse` (`preset_api.py`, allowing explicit `null` clear). **Data-safety trap & fix:** `ALTER TABLE` is AST-forbidden in `db.py` (`test_arch_invariants.py`), and `user_version != _SCHEMA_VERSION` normally drops `conversations`/`messages` and drops `presets` whenever `not _PRESET_COLUMNS.issubset(preset_cols)`. Before bumping `_SCHEMA_VERSION = 9`, back up `data/conversations.db` and preserve existing `presets` rows in Python inside `db.py`'s `user_version != _SCHEMA_VERSION` block (`SELECT` surviving columns -> `DROP TABLE presets` -> `_create_schema()` -> re-insert with `description = NULL`, preserving preset `system_media`).
- [ ] **Schema-driven `help` metadata (`Derive, Don't Copy`):** Add structured `help` (`summary`, `when_to_use`, `watch_out`, `sweet_spot: {code, general, creative}`, `badges`) to `ChatRequest` `json_schema_extra["sampler"]` -> `build_sampler_schema()` (`GET /v1/presets/schema`), and pin non-empty `help.summary` / `help.watch_out` + valid `help.badges` for every `REQUEST_SAMPLER_FIELDS` key in `tests/unit/test_request_schema_parity.py`.
- [ ] **Upgrade `src/heylook_llm/data/presets/*.md` to the sparse 12-preset `Knobs` catalog & refresh [../../sampling_and_steering_recipes.md](../../sampling_and_steering_recipes.md):** Ship `vendor-default` (sparse `{}` reset replacing `normal`), `precise-code-json`, `vision-extract-direct`, `fast-direct-chat`, `reasoned-concise`, `creative-polished-fast`, `creative-storyteller-capped`, `creative-anti-cliche-xtc`, `creative-dola-voice`, `ideation-brainstorm`, `loom-vivid-branch`, and `loom-wild-exploratory` — each carrying `external_key: bundled:<slug>`, `tags`, user-facing `description`, and live Wave 3 parameters (omitting untouched neutral padding like `repetition_penalty: 1.0` or `max_tokens: 16000` so the `Carried:` bar stays truthful), and promote the 6-stage pipeline, per-knob tradeoffs, and Gemma 4 / Muse 1.5 / Qwen 4 field guide into [../../sampling_and_steering_recipes.md](../../sampling_and_steering_recipes.md). Optionally prototype a Muse `to=commentary` director's-notes template variant.

---

## Exit Rule

When all accepted waves are merged and verified, `git rm docs/project/active/template-sampling-diversity.md`, remove its row from [../CURRENT.md](../CURRENT.md), and move any consciously deferred items (e.g., `DRY`, `Adaptive-P`, or Muse `to=commentary`) into [../BACKLOG.md](../BACKLOG.md).
