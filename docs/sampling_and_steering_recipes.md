# Sampling, Thinking & Steering Recipes

Last updated: 2026-12-10

Practical reference for choosing sampler settings, thinking controls, contrastive decoding knobs, and activation steering across scenarios and model families in `heylookitsanllm`.

- For how the Web UI manages conversations, drafts, and preset provenance, see [frontend_v3_user_guide.md](./frontend_v3_user_guide.md).
- For backend/frontend subsystem internals, see [wiki/providers_architecture.md](./wiki/providers_architecture.md) and [wiki/frontend_core.md](./wiki/frontend_core.md).

---

## 1. Scenario Recipes (Mapped to `--bundled` Presets)

All 13 settings-only starter presets live in [`src/heylook_llm/data/presets/`](../src/heylook_llm/data/presets) (carrying zero system prompts so they layer cleanly over any conversation or preset prompt). Restore or sync them into any fresh SQLite store or running server with:

```bash
uv run heylook presets sync --bundled --apply
```

| Scenario | Bundled Preset | Key Settings | Why This Combination Works |Speculative Drafting (MTP) |
| :--- | :--- | :--- | :--- | :--- |
| **Default / Vendor-Aligned Chat** | `normal` | `temp 1.0`, `top_p 0.95`, `max_tokens 16000` | Defers `top_k`, thinking, and effort to each model's own `generation_config.json` / `model.heylook.toml` defaults while guaranteeing an ample output ceiling. | Active |
| **Exact Code, SQL, Proofs, Schemas** | `precise-code` | `temp 0.2`, `top_p 0.9`, `top_k 20`, `presence 0.0`, `thinking on` | Tightens tail probability so syntax, types, and identifiers do not drift while preserving full chain-of-thought planning. `presence_penalty = 0.0` avoids penalizing repeated variable names and keywords. | Active |
| **Fast Direct Q&A / Low-Latency Chat** | `fast-direct` | `temp 0.7`, `top_p 0.8`, `top_k 20`, `presence 0.5`, `thinking off` | Skips `<think>` generation completely and uses `presence_penalty` to prevent conversational filler loops. | Active |
| **Plotted Fiction, Noir & Multi-Beat Roleplay** | `creative-plotted-noir` | `temp 1.0`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.35`, `thinking: low`, `layer_contrast 0.95` | `low` thinking plans scene beats concisely without over-analyzing; `layer_contrast` (DoLa) stays at `0.0` passthrough inside `<think>...</think>` and engages after `</think>` to strip stock RLHF phrasing from visible prose. | Disabled for turn (`DoLa`) |
| **Fast Storyteller (Keep Full MTP Speed)** | `creative-storyteller-fast` | `temp 1.15`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.55`, `thinking: low` | Leaves `layer_contrast` off so MTP speculative drafting stays engaged, relying on `temp 1.15` + `min_p 0.05` (`top_k 0`) + `presence 0.55` for expressive diction. | Active |
| **Capped-Scratchpad Creative Sketch** | `creative-sketch` | `temp 1.05`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.4`, `thinking on`, `thinking_budget_tokens 512` | Useful on thinking models that have an On/Off switch rather than trained effort tiers (such as Gemma 4): bounds `<think>` to a fixed token ceiling and forces transition to the visible answer. | Active |
| **Natural Polished Voice (Zero Thinking)** | `creative-polished` / `creative-dola` | `temp 1.0`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.4`, `thinking off` (`+ layer_contrast 0.75` on `creative-dola`) | Eliminates `<think>` wait time completely; `creative-dola` adds moderate premature-vs-final layer contrast for noticeably crisper phrasing without weirdness. | Active (`polished`) / Off (`dola`) |
| **Aggressive Anti-Cliché Voice (Zero Thinking)** | `creative-razor-voice` | `temp 1.0`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.4`, `thinking off`, `layer_contrast 1.35` | Strong DoLa contrast suppresses predictable high-prior transitions ("a testament to", "flickering neon"); keep `temperature <= 1.05` at this contrast level so low-probability tails stay grounded. | Disabled for turn (`DoLa`) |
| **Open-Ended Ideation & Brainstorming** | `creative-brainstorm` | `temp 1.1`, `top_p 0.95`, `min_p 0.05`, `top_k 0`, `presence 0.3`, `thinking on` | Combines full reasoning scratchpad exploration with mild temperature lift and `min_p` tail truncation for varied options. | Active |
| **High-Entropy Vivid / Wild Prose & Loom Weaving** | `creative-vivid` (`1.15`), `creative-wild` (`1.35`), `loom-multiverse-weird` (`1.15 + DoLa 0.8`) | `temp 1.15–1.35`, `top_p 0.98–1.0`, `min_p 0.04–0.08`, `top_k 0`, `presence 0.35–0.8`, `thinking off` | Designed for `/loom` branching continuations and lateral creative leaps: `top_p` opens wide while `min_p` scales dynamically with the top token's confidence (`top_k 0`) to cut incoherent noise on high-certainty syntax steps. | Active (`vivid`/`wild`) / Off (`loom-multiverse-weird`) |

---

## 2. How Blank Settings Resolve (The Cascade)

Leaving a field blank in the Settings Drawer or omitting it on `POST /v1/messages` never applies an arbitrary UI guess. [`samplers.py`](../src/heylook_llm/samplers.py) resolves every omitted key in one deterministic order (later layers win):

1. **Global floor (`GLOBAL_SAMPLER_FLOOR`)**: `temperature = 1.0`, `top_p = 0.95`, `max_tokens = 16384`, and explicit neutral off-switches (`top_k = 0`, `min_p = 0.0`, `repetition_penalty = 1.0`, `presence_penalty = 0.0` — sent explicitly so engine-internal defaults like `llama.cpp`'s `top_k = 40` never sneak in silently).
2. **Vendor metadata**: `<model_dir>/generation_config.json` on MLX (`temperature`, `top_p`, `top_k`) or `general.sampling.*` in the GGUF header.
3. **Per-model sidecar (`<model_dir>/model.heylook.toml` or `heylook.toml`)**: model-specific defaults such as `reasoning_effort = "low"` or `enable_thinking = false`.
4. **Explicit request / applied conversation params**: values set in the active conversation or `/v1/messages` body always win. Sending `top_k: 0` or `presence_penalty: 0` explicitly turns off a vendor or model-file default.

---

## 3. Core Samplers, Penalties & Reproducibility

### Core Distribution Shapers
*(Ranges below note the Settings Drawer widget bounds; direct `/v1/messages` API callers can pass any schema-valid integer `top_k >= 0`, `max_tokens > 0`, `repetition_context_size >= 1`, or `repetition_penalty` in `0.1–2.0`.)*
- **`temperature` (`0.0–2.0`)**: Divides logits before softmax (`0.0` = greedy argmax).
  - *Rule of thumb*: `0.0–0.3` for deterministic code/extraction; `0.7–1.0` for general chat and structured reasoning; `1.05–1.35` for creative writing **only when paired with `min_p >= 0.04`**.
- **`min_p` (`0.0–1.0`, `0.0` = off)**: Drops any candidate token whose probability is below `min_p * P(top_token)`.
  - *Why it matters*: Unlike `top_p`, `min_p` adapts to the model's certainty at every token. When the model is choosing an open adjective (`P(top) = 0.12`), `min_p = 0.05` keeps candidates down to `0.006` (rich variety); when closing a JSON quote or Python colon (`P(top) = 0.96`), it cuts everything below `0.048` (preventing high-temperature typos).
- **`top_p` (`0.0–1.0`, nucleus)**: Retains the smallest set of top tokens whose cumulative probability reaches `top_p`. Good broad guardrail (`0.90–0.98`), though static on flat distributions.
- **`top_k` (`0–500`, `0` = off)**: Hard ceiling on candidate count. Many vendor `generation_config.json` files ship `top_k = 20` for benchmark stability; set `top_k = 0` when using `min_p` so adaptive probability truncation handles both open-ended and high-certainty steps without a hard rank cliff.
- **`max_tokens` (`1–65536`)**: Total generated token limit for the turn, **including `<think>...</think>` tokens** when thinking is active. Always size `max_tokens` generously on thinking turns so long reasoning traces cannot truncate before `</think>`.

### Anti-Repetition Penalties & Engine Asymmetry
- **`presence_penalty` (`0.0–2.0`, `0.0` = off)**: Subtracts a flat additive constant from the logit of any token that has already appeared at least once in the penalty window (does not compound with frequency).
  - *Best default for prose*: `0.3–0.6` nudges the model away from echoing phrases without breaking grammar. Keep at `0.0` for code, math, and strict schemas where identifiers must repeat verbatim.
  - *Cross-engine note*: On **MLX**, penalties inspect **generated tokens only** (`generation_core.generated_only`), never penalizing words from your system or user prompt. On **GGUF (`llama-server`)**, penalties also look back into the prompt tail (`repeat_last_n`), so a strong `presence_penalty` on GGUF can discourage repeating terms from the user's question.
- **`repetition_penalty` (`0.5–2.0`, `1.0` = off)**: Multiplicatively divides positive logits (and multiplies negative logits) of recent tokens.
  - *Caution*: Because it scales logits multiplicatively, values above `1.05–1.08` penalize whitespace, newlines, Markdown backticks, JSON braces, and closing `</think>` tags, causing structural corruption. Keep at **`1.0`** for assistant chat, thinking turns, and code; reserve `1.05–1.10` for raw pretraining-style `/loom` text continuations.
- **`repetition_context_size` (`1–8192`)**: Lookback window (in tokens) for `repetition_penalty` and `presence_penalty`.
- **`seed`**: Fixes the pseudo-random number generator seed for reproducible sampling. (On sparse MoE models or across different prefill chunk boundaries, exact BF16 ties can still flip by one quantum.)

---

## 4. Thinking & Effort Controls

Heylook folds `enable_thinking` and `reasoning_effort` into one **Thinking** selector in the UI ([`settings.js`](../frontend/js/settings.js)), derived directly from the active model's Jinja chat template ([`thinking_controls.py`](../src/heylook_llm/thinking_controls.py)):

- **`enable_thinking` (`true` | `false` | omitted)**: Toggles reasoning blocks on models whose template exposes a boolean switch. When resolved to `false`, Heylook automatically strips any inherited `model.heylook.toml` `reasoning_effort` default so strict templates never receive conflicting flags.
- **`reasoning_effort` (template-specific levels, e.g. `low`, `high`)**: Selects trained reasoning depth via the template's native variable.
  - *Prefix-cache impact*: Templates that inject `reasoning_effort` into the system header (`changes_prefix: true`) invalidate the cached conversation prefix when you switch levels mid-thread; templates that place thinking markers only at the assistant generation prompt reuse the full prior history.
- **`thinking_budget_tokens` & mid-stream `End thinking`**: Engine-enforced cap on reasoning tokens (`GracefulThinkingBudgetCriteria` on MLX; `reasoning_budget_tokens` on GGUF). For budgets `>= 32` on MLX, once reasoning enters the final 15% of the cap, the engine closes cleanly on the next natural line break or sentence boundary (avoiding mid-word, decimal, or dotted-identifier cuts) and falls back to a hard close once the count passes the budget (as in mlx-vlm, the token that crosses it is still emitted, so the close comes one token over). When reached — or when you click **End thinking** live during a stream (`POST /v1/conversations/{id}/generate/reasoning-end`) — the engine forces the closing `</think>` marker and continues directly into the visible answer without aborting the turn or disabling MTP speculative drafting.

---

## 5. Advanced Contrastive Decoding & Live Model Steering

Heylook provides two complementary steering layers on MLX: **model-level weight/activation sidecars** (live-scalable across the loaded checkpoint) and **per-request contrastive decoding & activation steering** (saved per conversation or preset).

| Mechanism | Scope & Where Configured | Runtime Cost & MTP Drafting | Prefix Cache Impact | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| **`steering`** (`heylook_steering_axes_v1` / EGV) | Per-request / preset / conversation (`Advanced` drawer & API; MLX with `steering_axes/`) | Single-layer pre-`GR Write` decode addition; **MTP drafting stays 100% active** | **100% preserved** across weight changes (bypasses prefill & `<think>`) | Orthogonal functional control (`entropy`, `anti_loop`, `brevity` on Qwen4 via [`scripts/build_egv_steering_pack.py`](../scripts/build_egv_steering_pack.py)) without mutating weights or distorting grammar. |
| **`layer_contrast`** (DoLa, `0.0–2.0`) | Per-request / preset / conversation (`Advanced` drawer & `/loom` lens; non-looped MLX) | Single forward pass (zero extra layers), **disables MTP drafting** for that turn | **100% preserved** across toggles (non-mutating proxy) | Sharpening visible prose diction, reducing RLHF clichés, and grounding factual specificity. Automatically **bypasses `<think>...</think>` (`0.0` passthrough)** when thinking is enabled. |
| **`loop_contrast`** (LoopCD, `0.0–2.0`) | Per-request / preset / conversation (`Advanced` drawer & `/loom` lens; looped MLX only) | Runs 1 extra coda reference pass (`R - 1`), **disables drafting** for that turn | **100% preserved** via speculative cache rollback | Sharpening voice and multi-step reasoning on looped-transformer architectures (`loop_config.num_passes > 1`). |
| **`cot_thermostat_scale`** (`heylook_cot_thermostat_v1`) | Model-level (`model.heylook.toml` + live dial when configured) | Negligible per-layer vector projection inside `<think>`; **MTP stays active** | Salted during active thinking prefill; flushed on scale change | Floor-safe residual activation clamping inside `<think>` on single-stream residual models. |
| **`prefix_snapshot_path` / KV Cartridges** | Model-level pin or `#/presets` **Cache prefix** / `heylook cartridge build` | Eliminates cold prefill on matching system prompts / distilled corpora | Preloads directly into `PrefixCacheStore` / APC | Long recurring system prompts or large reference corpora distilled offline into compact virtual KV prefixes. |
| **TTS `instruct` + `prosody` / `prosody_end`** | Per-request on `POST /v1/audio/speech` (`#audio` & API; `Qwen3-TTS`) | Post-prefix residual addition; **zero extra forwards** | **`TalkerPrefixCache` stays hot** across `prosody` mood shifts | Continuous 8-axis emotional steering (`warm`, `whisper`, `energetic`, `urgent`, `amused`, `tender`, `sigh`, `stern`) and intra-clause `prosody -> prosody_end` trajectories on built-in or cloned voices. |

### Combining `steering` + `layer_contrast` + `temperature`
- When dialing `layer_contrast` above `1.1`, keep `temperature <= 1.05` and `min_p >= 0.05`: contrastive decoding already amplifies informative mid-rank tokens over generic high-prior filler, so stacking extreme temperature on top of high DoLa can push prose from vivid into eccentric.
- For everyday creative steering with full MTP speed, prefer `min_p = 0.05, top_k = 0` plus mild `presence_penalty` (`0.3–0.5`, keeping `repetition_penalty = 1.0`), adding `steering` only on models carrying a verified `steering_axes/` pack.

---

## 6. Known Per-Model Behavior & Gotchas

### `Qwen4-35B-A3B-MLX-8bit` & `Qwen4-35B-A3B-MLX-8bit-e4bit` (+ MTP Drafter)
- **Architecture & two checkpoints**: Hybrid `10 x (3 GDN + 1 QSA)` sparse MoE (`256` experts, `8` routed + `1` shared) with 4-stream Gated Residuals (`GR Read` / `GR Write`) and Layer-1 PLE n-gram Engrams. Both checkpoints keep attention, GDN, shared-expert, router, and MTP-aligned backbone writers in 8-bit (`group_size = 64`), differing only in routed MoE expert bit-width (`8-bit` vs `4-bit`). Use `-8bit-e4bit` for lower memory footprint and faster cold loads; use `-8bit` when maximum routed-expert nuance matters.
- **Trained effort tiers (`off`, `low`, `high`, `xhigh`) & graceful thinking caps**: Qwen4's Jinja template defaults to `high` when `reasoning_effort` is omitted, and **`medium` is not a trained Qwen4 effort keyword**:
  - Keep stock `enable_thinking = true` (`high`) for strong instruction obedience and complex reasoning.
  - Switch to **`low`** for shorter plans, or **`Off`** for immediate creative flow.
  - On open-ended single-turn creative, vision, or biography prompts where Qwen4 occasionally pre-drafts whole scenes inside `<think>`, pair concise thinking guidance with **`thinking_budget_tokens`** (e.g. `256–384`): MLX's `GracefulThinkingBudgetCriteria` closes cleanly at a sentence or paragraph boundary in the final 15% of the cap while keeping MTP drafting active.
- **Vendor `top_k = 20` ceiling vs pure `min_p`**: Qwen4's `generation_config.json` publishes `temperature = 1.0, top_p = 0.95, top_k = 20`. For expressive creative prose that still follows system/user instructions tightly, override `top_k = 0` with `min_p = 0.05` (`top_p = 1.0`) in `model.heylook.toml` rather than letting `top_k = 20` clip open-ended lexical choices, and use `presence_penalty` (`0.35–0.45`) when you want anti-repetition.
- **Experimental EGV `steering_axes/` builder**: [`scripts/build_egv_steering_pack.py`](../scripts/build_egv_steering_pack.py) can extract optional `pre_gr_write_attn` EGV packs (`entropy`, `anti_loop`, `brevity`) with content-only `selfrep`, next-QSA SKOP focus-key pullback, and per-axis KL calibration (`layer_scales`). On Qwen4's 4-stream GR + 256-expert MoE architecture, safe-KL single-layer `L27` vectors stay subtle next to plain `presence_penalty` / `temperature` at `temp = 1.0, min_p = 0.05`, so Qwen4 checkpoints do not ship an active `steering_axes/` sidecar by default.

### `Gemma 4` (`26B-A4B` MoE & `31B` Dense MLX + MTP Drafter)
- **Thinking control**: Uses Gemma's native `thought` / `content` channel delimiters (`GemmaChannelParser`) with a boolean **Thinking** On/Off switch rather than named `reasoning_effort` depth tiers. To bound reasoning length on creative or latency-sensitive turns without turning thinking off completely, use **Thinking token cap** (`thinking_budget_tokens`, e.g. `256–512` as in `creative-sketch`) or the live **End thinking** button — both keep MTP speculative drafting active.
- **Logit softcapping & DoLa**: Gemma 4 applies `final_logit_softcapping` at the LM head; `layer_cd.py` mirrors that exact softcap on the premature reference layer automatically, so `layer_contrast` (`0.6–1.1`) stays well-calibrated.
- **Penalty sensitivity**: Avoid `repetition_penalty > 1.05` on Gemma 4 (multiplicative scaling interacts poorly with softcapped logits on code and Markdown); use `presence_penalty` (`0.25–0.5`) instead.
- **Vision token cost**: Unlike Qwen VLMs (whose visual token count scales with image dimensions), Gemma 4 encodes images at a fixed token budget per image regardless of aspect/resolution.

### `Muse-Glimmer-30B` (`Muse-Glimmer-30B-gguf` on `llama-server` & `Muse-Glimmer-30B-8bit` on MLX)
- **Recipient channels & direct mode**: Uses `to=self` / `to=user` recipient headers (`RecipientChannelParser`). `Muse-Glimmer-30B-gguf` sets `enable_thinking = false` in its `model.heylook.toml`, while `Muse-Glimmer-30B-8bit` derives `enable_thinking: false` automatically from its template for immediate creative prose.
- **Engine scope**: On the GGUF checkpoint (`llama-server`), MLX-only hooks (`layer_contrast`, `loop_contrast`, `steering`) are not offered (`reconcileSettings` strips them automatically when switching from an MLX model); shape GGUF voice via `temperature` (`0.95–1.15`), `min_p` (`0.05–0.08`), and gentle `presence_penalty` (`0.2–0.4`, keeping in mind GGUF penalties also inspect the prompt tail). The MLX `-8bit` checkpoint supports `layer_contrast` (DoLa) directly.

### Looped Transformers (`loop_config.num_passes > 1`, MLX)
- **Depth-only thinking**: Looped checkpoints with message-frame reasoning (`MessageFrameParser`) expose `reasoning_effort` tiers (`none` through `xhigh`) with no separate boolean `enable_thinking` toggle (`none` folds into `Off` in the UI).
- **`loop_contrast` instead of `layer_contrast`**: Advertises `loop_contrast` (`0.6–1.2` contrasts final recurrent pass `R` against pass `R - 1` through the SparseMoE coda layers), mutually exclusive with `layer_contrast`.

### `Qwen3-TTS` (`CustomVoice` & `VoiceDesign` on `mlx-audio`)
- **Three orthogonal voice controls** (packaged via [`scripts/build_tts_prosody_pack.py`](../scripts/build_tts_prosody_pack.py)):
  1. **`voice`**: Any built-in speaker (`aiden`, `serena`, etc.) or registered `.wav` clone from `<model_dir>/voices/` (conditioned on the resident `CustomVoice` model via sidecar `speaker_encoder` grafting without reloading `Base`).
  2. **`instruct`**: Natural-language style direction embedded in the Talker prompt prefix (cached in `TalkerPrefixCache`).
  3. **`prosody` & `prosody_end` (`-2.0..2.0`)**: Post-prefix mid-layer residual steering across 8 orthogonalized axes (`warm`, `whisper`, `energetic`, `urgent`, `amused`, `tender`, `sigh`, `stern`), with optional intra-clause trajectory ramps (`prosody` at clause start -> `prosody_end` at clause tail).
- **Best latency practice**: When varying emotion clause-by-clause in live dialogue, drive mood changes with `prosody` / `prosody_end` while leaving `instruct` empty (or constant) — every mood switch then hits `TalkerPrefixCache` (`X-Audio-Voice-Cache: prefix_hit`) with zero prefix re-encoding. When `instruct` and `prosody` are stacked together, `audio_runtime.py` automatically damps the per-layer L2 norm cap so delivery stays natural without overdrive.
