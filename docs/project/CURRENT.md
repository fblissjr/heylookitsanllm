# Current Work

Last updated: 2026-12-19, v2.0.518, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

*(None active — Wave 3A (`3A-0` through `3A-3` + Mistral 5) completed & live Metal verified through `v2.0.512`. Wave 3B removing `mlx-vlm` stays parked in [BACKLOG.md](./BACKLOG.md) pending an explicit edit to `VISION.md` Principle 6.)*

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Native pure-MLX `B=1` models & drafters (`v2.0.499`–`v2.0.517`):** `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, and `muse_glimmer/` plus their drafters (`qwen4_exp_mtp`, `gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `mistral5_mtp`, `dflash2`) over self-contained `models/_primitives/` (zero `mlx_vlm` or `providers/` imports, AST-enforced), while `providers/common/mlx_vlm_adapter.py` remains the day-0 fallback zoo (`HEYLOOK_NATIVE_MODELS=0` A/B switch). All MLX AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell, telemetry & iOS 27.3 Safari hardening (`v2.0.406`–`v2.0.511`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` expose native backend facts, checkpoint `health_warnings`, vision feature/prefix cache splits, speculative efficiency, and resident cache occupancy.
- **Smoke & E2E baseline:** at `v2.0.518`, live Chrome CDP E2E passed **`53/53`** (`1` skipped, `0` page errors, `52s`), `node --test tests/e2e/*.test.mjs` passed **`82/82`**, full Metal `tests/unit/` + `tests/contract/` passed **`2,646/2,646`** (2 subtests), and real-browser `meta-models_Muse-Glimmer-1.5-30B-INT4-mlx` DOM verification passed with `0` errors. At `v2.0.517`, `muse_glimmer` passed live `vlm_parity_probe.py`, `chain_probe.py --vision` (8-bit and lossless `INT4-mlx`), and isolated HTTP/SSE smoke (`:8991`). At `v2.0.516`, isolated `gguf` smoke on `unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL` passed **`38/38`** (`1` skipped: audio N/A, all 3 vision checks green after fixing `chat_template_files._MEDIA_BRANCH` + `chat_template.heylook.jinja`). `contract` (`11/11`), `mlx-text` (`Inkling-2-Mini`, `23/23` incl. depth `xhigh`), and `mlx-vision` (`gemma-4-26B-A4B-it-qat-4bit-g32`, `30/30`) remain verified at `v2.0.512`; `NemoChonk-Nano-95B-A7B-Preview-MLX` passed full live Metal/MTP/vision/tool gate at `v2.0.515`; `audio` arm remains verified at `v2.0.492`.

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.518 Depth-only think chip (`isThinkingOff`/`activeDepthLevel`), `preset-bar.js` async close guard, `MuseGlimmer` wrapper forwarding & Anatomy parser phases (`CHANGELOG.md`) | Live Chrome CDP E2E **`53/53` passed** (`1` skipped, `0` page errors, `52s`); `node --test tests/e2e/*.test.mjs` **`82/82`**; full Metal `tests/unit/` + `tests/contract/` **`2,646/2,646` passed** (2 subtests); real-browser `meta-models_Muse-Glimmer-1.5-30B-INT4-mlx` DOM check passed (`Think: Xhigh`, drawer `Default (xhigh)`, chip cycle `Think: Low`, `mlx-vlm (native)`, `#/models` `2 notes`, `draft_block_size` `default 8`, `0` errors); `vendor_frontend.py --verify`, `syntax_check.py` (193/193), `guard_stable_channel.sh` clean (`internal/log/log_2026-12-19.md`). | v2.0.518 |
| v2.0.517 Native `muse_glimmer` (30B + bidirectional SWA DFlash-2), `pack_muse_glimmer_int4.py`, Stage 1 core fixes & MLX `0.33.0` native `qmm`/`argmax` (`CHANGELOG.md`) | Full Metal `tests/unit/` + `tests/contract/` **`2,644/2,644` passed** (2 subtests, incl. 11 `test_native_muse_glimmer.py` and 5 `test_pack_muse_glimmer_int4.py`); `syntax_check.py` (193/193), `check_version_sync.py`, `guard_stable_channel.sh` clean; live `vlm_parity_probe.py` (`8bit` `ok: true`, cached features exact), `chain_probe.py --vision` (`INT4-mlx` 5/5 exact, `8bit` 4/5 exact + 1 near-tie), and isolated `:8991` HTTP/SSE smoke (`block_size=8`, `kernels`, `spec_in_force`, low/high effort, schema-typed ATEM tool call, `vision_prefix_skipped=1`) passed (`internal/log/log_2026-12-19.md`). | v2.0.517 |
| v2.0.516 View-transition tap passthrough, editor focus & preset-stack races, DeepSeek GGUF vision marker + `_MEDIA_BRANCH` fix & `.claude/rules/mlx.md` sync (`CHANGELOG.md`) | Live Chrome CDP E2E **`53/53` passed** (`1` skipped, `0` page errors, `56s`); isolated `gguf` smoke (`unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL`, `:8992`) **`38/38` passed** (`1` skipped: audio N/A, incl. all 3 image/reuse checks); `test_llama_server_provider.py` **`120/120`**; `node --test tests/e2e/*.test.mjs` **`81/81`**; `test_chat_template_files.py`, docs/rules/mounts guards, `vendor_frontend.py --check`, `syntax_check.py` (188/188) clean. | v2.0.516 |
