# Sampling, Thinking & Steering Recipes

Last updated: 2026-12-20

Practical reference for choosing sampler settings, thinking controls, contrastive decoding knobs, and activation steering across scenarios and model families in `heylookitsanllm`.

- For how the Web UI manages conversations, drafts, and preset provenance, see [wiki/frontend/README.md](./wiki/frontend/README.md) and [../PRODUCT.md](../PRODUCT.md).
- For machine-readable field metadata, `sweet_spot` hints, and compatibility badges, inspect `GET /v1/presets/schema` (`sampler_fields.<key>.help`).
- For backend/frontend subsystem internals, see [wiki/providers/README.md](./wiki/providers/README.md) and [wiki/frontend_core.md](./wiki/frontend_core.md).

---

## 1. Scenario Recipes (Mapped to `--bundled` Presets)

All 12 settings-only starter presets live in [`src/heylook_llm/data/presets/`](../src/heylook_llm/data/presets) (carrying zero system prompts and a concise `description` so they layer cleanly over any conversation or preset prompt). Restore or sync them into any fresh SQLite store or running server with:

```bash
uv run heylook presets sync --bundled --apply
```

| Scenario | Bundled Preset | Key Settings | Why This Combination Works | Speculative Drafting (MTP) |
| :--- | :--- | :--- | :--- | :--- |
| **Reset / Vendor-Aligned Default** | `vendor-default` | `params: {}` (tag: `reset`) | Clears pinned overrides back to the active model's own `generation_config.json` / `model.heylook.toml` defaults (or the global floor `temp 1.0, top_p 0.95`). | Active |
| **Exact Code, SQL, Proofs, Schemas** | `precise-code-json` | `temp 0.2`, `top_p 0.9`, `top_k 20`, `presence 0.0`, `thinking on` | Tightens tail probability so syntax, types, and identifiers stay crisp while keeping thinking on. `presence_penalty = 0.0` avoids penalizing repeated keywords and identifiers. | Active |
| **Vision Extraction & OCR** | `vision-extract-direct` | `temp 0.2`, `top_p 0.9`, `top_k 20`, `presence 0.0`, `thinking off` | Skips thinking for direct labels, tables, and JSON extraction with zero preamble. Pair with higher `image_max_tokens` / soft-token budgets on dense text. | Active |
| **Fast Direct Q&A / Everyday Chat** | `fast-direct-chat` | `temp 0.75`, `top_p 1.0`, `min_p 0.05`, `top_k 0`, `presence 0.35`, `thinking off` | Skips thinking completely and uses adaptive `min_p` + mild `presence_penalty` to stay crisp without filler echoes. | Active |
| **Short, Guarded Reasoning** | `reasoned-concise` | `temp 0.8`, `presence 0.0`, `thinking: low`, `thinking_budget_tokens 384`, `thinking_loop_guard: standard` | Bounds thinking at `384` tokens with loop protection and keeps `presence_penalty = 0.0`, the thinking-mode value on the Qwen 3.8 and Qwen 4 model cards. | Active |
| **Natural Polished Voice (Zero Thinking)** | `creative-polished-fast` | `temp 1.0`, `top_p 1.0`, `min_p 0.05`, `top_k 0`, `presence 0.35`, `thinking off` | Clean prose with zero thinking wait; `top_p 1.0, top_k 0` hands tail truncation cleanly to adaptive `min_p 0.05`. | Active |
| **Capped Storyteller + Anti-Cliché** | `creative-storyteller-capped` | `temp 1.08`, `top_p 1.0`, `min_p 0.05`, `top_k 0`, `thinking: low`, `thinking_budget_tokens 384`, `thinking_loop_guard: standard`, `xtc_probability 0.5`, `xtc_threshold 0.1` | Plans scene beats briefly without draining prose warmth. Keeps `presence_penalty` unset and applies reply-only deterministic `SS_XTC` after thinking closes. | Active |
| **Everyday Anti-Cliché (`SS_XTC` + `Top-NSigma`)** | `creative-anti-cliche-xtc` | `temp 1.05`, `top_p 1.0`, `min_p 0.04`, `top_k 0`, `top_n_sigma 2.0`, `xtc_probability 0.65`, `xtc_threshold 0.1`, `thinking off` | Deterministic `SS_XTC` softly pushes past cliché #1 phrasing while `top_n_sigma 2.0` clips tail glitches with zero DoLa speed penalty. | Active (lossless) |
| **Literary Voice (`DoLa`)** | `creative-dola-voice` | `temp 1.0`, `top_p 1.0`, `min_p 0.05`, `top_k 0`, `presence 0.35`, `layer_contrast 0.85`, `thinking off` | Final-vs-middle layer contrast sharpens diction and cuts stock RLHF phrasing; keep `temperature <= 1.05`. | Disabled for turn (`DoLa`) |
| **Open-Ended Ideation & Brainstorming** | `ideation-brainstorm` | `temp 1.15`, `top_p 1.0`, `min_p 0.04`, `top_k 0`, `top_n_sigma 2.2`, `thinking on`, `thinking_budget_tokens 384` | Bounded scratchpad exploration paired with lifted temperature, `top_n_sigma 2.2`, and adaptive `min_p 0.04`. | Active |
| **Loom Vivid Branching** | `loom-vivid-branch` | `temp 1.2`, `top_p 1.0`, `min_p 0.05`, `top_k 0`, `presence 0.45`, `thinking off` | High-variety continuation profile tuned for `/loom` multi-branch forks at full speculative and batched speed. | Active |
| **Loom Wild Exploratory** | `loom-wild-exploratory` | `temp 1.35`, `top_p 1.0`, `min_p 0.07`, `top_k 0`, `presence 0.6`, `top_n_sigma 1.85`, `thinking off` | Maximum lateral leap for `/loom` multiverse forks; tighter `min_p 0.07` + `top_n_sigma 1.85` prevent word salad at `temp 1.35`. | Active |

---

## 2. How Blank Settings Resolve (The Cascade)

Leaving a field blank in the Settings Drawer or omitting it on `POST /v1/messages` never applies an arbitrary UI guess. [`samplers.py`](../src/heylook_llm/samplers.py) resolves every omitted key in one deterministic order (later layers win):

1. **Global floor (`GLOBAL_SAMPLER_FLOOR`)**: `temperature = 1.0`, `top_p = 0.95`, `max_tokens = 16384`, and explicit neutral off-switches (`top_k = 0`, `min_p = 0.0`, `top_n_sigma = 0.0`, `xtc_probability = 0.0`, `xtc_threshold = 0.10`, `repetition_penalty = 1.0`, `presence_penalty = 0.0` — sent explicitly so engine defaults like `llama.cpp`'s `top_k = 40` never sneak in silently).
2. **Vendor metadata**: `<model_dir>/generation_config.json` on MLX (`temperature`, `top_p`, `top_k`) or `general.sampling.*` in the GGUF header.
3. **Per-model sidecar (`<model_dir>/model.heylook.toml` or `heylook.toml`)**: model-specific defaults such as `reasoning_effort = "low"`, `enable_thinking = false`, `thinking_budget_tokens = 384`, or `repetition_context_size = 64` (supported on both MLX and GGUF; `seed` and `system_prompt` remain request/preset-scoped only).
4. **Explicit request / applied conversation params**: values set in the active conversation or `/v1/messages` body always win. Sending `top_k: 0`, `presence_penalty: 0`, or `thinking.budget_tokens: 0` explicitly turns off or uncaps a vendor or model-file default.

---

## 3. Core Samplers, Anti-Cliché Filters & Penalties

### Core Distribution Shapers
- **`temperature` (`0.0–2.0`)**: Scales raw logits before softmax (`0.0` = greedy argmax). Use `0.0–0.3` for exact code/OCR, `0.7–1.0` for general chat/reasoning, and `1.05–1.35` for creative writing paired with `min_p >= 0.04`.
- **`min_p` (`0.0–1.0`, `0.0` = off)**: Drops any candidate below `min_p * P(top_token)`. Adapts cleanly to model certainty on every step; pair with `top_p = 1.0, top_k = 0`.
- **`top_p` (`0.0–1.0`, nucleus)**: Retains the smallest top set whose cumulative probability reaches `top_p`. Good broad guardrail (`0.90–0.98`), though static on flat distributions.
- **`top_k` (`0–500`, `0` = off)**: Hard ceiling on candidate count. Set `top_k = 0` when using `min_p` or `SS_XTC` so hard rank cliffs do not dominate.
- **`top_n_sigma` (`0.0–10.0`, `0.0` = off)**: Shift- and scale-invariant logit-space tail filter (arXiv:2411.07641). Masks finite logits below `max(z) - n * std(z)` *before* temperature scaling, making it safe to raise `temperature` without letting incoherent tail tokens leak through. Lossless under speculative drafting.
- **`xtc_probability` (`0.0–1.0`, `0.0` = off) & `xtc_threshold` (`0.0–1.0`, default `0.10`)**: Exclude Top Choices anti-cliché filter.
  - On **MLX**, Heylook implements deterministic expectation-averaged **`SS_XTC`** (ExLlamaV3-style) in log-space, automatically **protecting newlines and control/EOS tokens**, **bypassing `<think>` / `to=self` blocks** (reply-only), and remaining **exact and lossless** for Leviathan/block speculative verification.
  - On **GGUF (`llama-server`)**, forwards standard coin-flip `xtc_probability` and `xtc_threshold`.
  - Setting `xtc_threshold > 0.5` disables exclusion (`use_xtc = False`). Keep `xtc_probability = 0.0` for code, math, OCR, and strict JSON.
- **`max_tokens` (`1–65536`)**: Total generated token limit for the turn, **including thinking tokens** when thinking is active.

### Anti-Repetition Penalties & Engine Asymmetry
- **`presence_penalty` (`0.0–2.0`, `0.0` = off)**: Flat additive penalty for tokens already seen inside the window. Keep `0.0` for code/math/schemas. Qwen model cards split by mode: Qwen 3.8 and Qwen 4 recommend `0.0` with thinking on and `1.5` with it off; Qwen 3.5 recommends `1.5` for general thinking and `0.0` for coding. The cards suggest raising it against endless repetition and warn that high values can cause language mixing.
  - **Engine note**: MLX inspects **generated reply tokens only**; GGUF (`llama-server`) also inspects the **prompt tail** (`repeat_last_n`).
- **`repetition_penalty` (`0.5–2.0`, `1.0` = off)**: Multiplicatively divides positive logits (and multiplies negative logits) of recent tokens. Keep at `1.0` for chat, thinking, and code (`> 1.05` degrades punctuation and closing tags).
- **`repetition_context_size` (`1–8192`)**: Lookback window in tokens for `repetition_penalty` and `presence_penalty`.
- **`seed`**: Stateless per-request blake2b PRNG seed (`0..4294967294`, matching `llama-server`). On sparse MoE models, exact BF16 ties can still shift across prefill chunk shapes.

---

## 4. Thinking, Prefix Pre-Injection & Loop Guard Controls

Heylook derives thinking controls straight from the active model's Jinja chat template ([`thinking_controls.py`](../src/heylook_llm/thinking_controls.py)):

- **`enable_thinking` (`true` | `false` | omitted)**: Toggles reasoning blocks (`thinking.type = "enabled" | "disabled"` on `/v1/messages`). When resolved to `false`, inherited `model.heylook.toml` `reasoning_effort` defaults are stripped automatically.
- **`reasoning_effort` (template-specific levels)**: Selects trained reasoning depth via the template's native variable. Check `changes_prefix` in `engine.thinking.depth` to know whether changing depth mid-thread invalidates prefix cache.
- **`thinking.prefix` (`/v1/messages` & `/v1/cache/warm`, up to 4096 chars)**: Pre-injects text inside the model's opening thought block (`<|channel>thought\n`, ` to=self<|message|>`, `<think>\n`) so generation begins mid-thought. Implicitly enables thinking when `type` is omitted; `422` with `type="disabled"`, `400` on non-thinking models or trailing assistant continuations. Also `400` with a `reasoning_effort` that turns thinking off (v2.0.565). Chat settings and presets store it as the Thinking opener (v2.0.564); Chat's saved thinking starts with it (v2.0.565). In the fixed-seed check on Gemma 4 and Qwen 4 (CHANGELOG 2.0.564) an opener changed how the thinking began, from a task checklist to the concrete detail it asked for, without a measurable change in reply variety. Keep openers about how to plan (what to skip, what to check) rather than what to write. Even a procedural opener can narrow where replies start: in that check, Gemma's replies to one prompt under two seeds both opened on the same image with the opener `Skip the first obvious idea. Start from one odd physical detail:` (`data/perf/prefix_ab_gemma4_26b_20261221.json`, local).
- **`thinking_budget_tokens` & mid-stream `End thinking`**: Engine-enforced cap on reasoning tokens (`GracefulThinkingBudgetCriteria` on MLX, closing on a natural break inside the final 15% of budgets `>= 32`, including Muse multi-token channel-hop closes). Uncap per request with `budget_tokens = 0`.
- **`thinking_loop_guard` (`"off" | "standard" | "strict"`, MLX-only)**: Zero-GPU-sync rolling token-ID repetition detector inside thinking blocks (incl. Muse multi-token channel-hop) that forces a clean transition into the reply and records `thinking_loop_broken_at` on `performance.decoding`.
- **`preserve_thinking`**: Controls whether prior assistant reasoning traces are re-rendered in multi-turn prompts on templates that support it.

---

## 5. Contrastive Decoding (`DoLa`), Prefix Snapshots & TTS Prosody

*(Note: `loop_contrast` / `loop_cd.py` was retired in `v2.0.551`; `/v1/messages` refuses the field with `422`, as it does every retired field.)*

| Mechanism | Scope | Runtime Cost & Drafting | Prefix Cache | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| **`layer_contrast`** (DoLa, `0.0–2.0`) | 4 native MLX families (`Qwen4`, `Qwen3.5/3.8`, `Gemma 4`, `Muse-Glimmer`) | Single forward pass, **disables speculative drafting** for that turn | **100% preserved** | Sharpening visible prose diction (`0.0` passthrough inside `<think>`/`to=self`). Keep `temperature <= 1.05`. |
| **`prefix_snapshot_path` / KV Cartridges** | Model pin or `#/presets` / `heylook cartridge build` | Eliminates cold prefill on recurring system prompts or distilled corpora | Loads directly into `PrefixCacheStore` / APC | Long recurring system prompts or static reference packs. |
| **TTS `instruct` + `prosody` / `prosody_end`** | `POST /v1/audio/speech` (`Qwen3-TTS`) | Post-prefix residual steering; zero extra forwards | `TalkerPrefixCache` stays hot | Continuous 8-axis emotional steering and clause trajectories. |

---

## 6. Known Per-Model Behavior

### `Qwen4-35B-A3B` (`MLX-8bit`, `MLX-8bit-e4bit`, + MTP)
- Trained effort tiers: `off`, `low`, `high`, `xhigh` (`medium` is not a Qwen4 keyword; default is `high`).
- Vendor `generation_config.json` sets `top_k = 20`; set `top_k = 0, top_p = 1.0, min_p = 0.05` (and optionally `SS_XTC`) for expressive prose. Keep `presence_penalty` unset/`0.0` during thinking turns and use `1.5` with thinking off, as the model card recommends; it warns that high values can cause language mixing.

### `Gemma 4` (`26B-A4B` QAT MoE & `31B` QAT Dense + nested `mtp/`)
- Boolean `enable_thinking` toggle (no named effort tiers). Bound scratchpads with `thinking_budget_tokens` (`256–512`) or `End thinking` while keeping MTP active.
- `layer_cd.py` mirrors `final_logit_softcapping` automatically. Avoid `repetition_penalty > 1.05`.
- Native vision supports configurable soft-token budgets (`70, 140, 280, 560, 1120`) exposed in `engine.vision.supported_soft_tokens` and `model.heylook.toml` `image_max_tokens`.

### `Muse-Glimmer-1.5-30B-INT4-mlx`
- Uses recipient headers (`to=self` / `to=user`). Multi-token channel-hop `thinking.budget_tokens` and `thinking_loop_guard` are supported natively on MLX (`v2.0.553`).
- `layer_cd.py` applies Muse's `output_multiplier` on the premature reference layer (`v2.0.551`).
- Vision uses zero-resample native sizing bounded by `image_max_tokens`.

### `Qwen3-TTS` (`CustomVoice` & `VoiceDesign`)
- Drive clause-by-clause emotional shifts via `prosody` / `prosody_end` (`-2.0..2.0`) while leaving `instruct` constant so `TalkerPrefixCache` stays hot (`X-Audio-Voice-Cache: prefix_hit`).
