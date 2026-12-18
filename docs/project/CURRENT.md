# Current Work

Last updated: 2026-12-18, v2.0.516, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

*(None active — Wave 3A (`3A-0` through `3A-3` + Mistral 5) completed & live Metal verified through `v2.0.512`. Wave 3B removing `mlx-vlm` stays parked in [BACKLOG.md](./BACKLOG.md) pending an explicit edit to `VISION.md` Principle 6.)*

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Native pure-MLX `B=1` models & drafters (`v2.0.499`–`v2.0.512`):** `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, and `mistral5/` plus their drafters (`qwen4_exp_mtp`, `gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `mistral5_mtp`, `dflash2`) over self-contained `models/_primitives/` (zero `mlx_vlm` or `providers/` imports, AST-enforced), while `providers/common/mlx_vlm_adapter.py` remains the day-0 fallback zoo (`HEYLOOK_NATIVE_MODELS=0` A/B switch). All MLX AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell, telemetry & iOS 27.3 Safari hardening (`v2.0.406`–`v2.0.511`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` expose native backend facts, checkpoint `health_warnings`, vision feature/prefix cache splits, speculative efficiency, and resident cache occupancy.
- **Smoke & E2E baseline:** at `v2.0.516`, live Chrome CDP E2E passed **`53/53`** (`1` skipped, `0` page errors), `node --test tests/e2e/*.test.mjs` passed **`81/81`**, and isolated `gguf` smoke on `unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL` passed **`38/38`** (`1` skipped: audio N/A, all 3 vision checks green after fixing `chat_template_files._MEDIA_BRANCH` + `chat_template.heylook.jinja`). `contract` (`11/11`), `mlx-text` (`Inkling-2-Mini`, `23/23` incl. depth `xhigh`), and `mlx-vision` (`gemma-4-26B-A4B-it-qat-4bit-g32`, `30/30`) remain verified at `v2.0.512`; `NemoChonk-Nano-95B-A7B-Preview-MLX` passed full live Metal/MTP/vision/tool gate at `v2.0.515`; `audio` arm remains verified at `v2.0.492`.

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.516 View-transition tap passthrough, editor focus & preset-stack races, DeepSeek GGUF vision marker + `_MEDIA_BRANCH` fix & `.claude/rules/mlx.md` sync (`CHANGELOG.md`) | Live Chrome CDP E2E **`53/53` passed** (`1` skipped, `0` page errors, `56s`); isolated `gguf` smoke (`unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL`, `:8992`) **`38/38` passed** (`1` skipped: audio N/A, incl. all 3 image/reuse checks); `test_llama_server_provider.py` **`120/120`**; `node --test tests/e2e/*.test.mjs` **`81/81`**; `test_chat_template_files.py`, docs/rules/mounts guards, `vendor_frontend.py --check`, `syntax_check.py` (188/188) clean. | v2.0.516 |
| v2.0.513–v2.0.515 Mistral 5 pre-packer, telemetry, Pixtral cross-thread RoPE, `VisionFeatureCache` & `ram_fit` bundled-drafter dedup (`CHANGELOG.md`) | Full Metal `tests/unit/` + `tests/contract/` **`2,627/2,627` passed**; live `NemoChonk-Nano-95B-A7B-Preview-MLX` NVMe cold load `7.99s` (down from `700.9s` SMB), bundled MTP parity (`35.2 -> 39.2–41.6 tok/s`), repeat-image `VisionFeatureCache` hit, and Anthropic `[ARGS]` `tool_use` verified on isolated `:8995`. | v2.0.515 |
| v2.0.512 Live Metal verification, regression fixes & Wave 3A closeout (`CHANGELOG.md`) | Full Metal `tests/unit/` + `tests/contract/` **2,623/2,623 passed** (2 subtests; incl. 2D padding mask, `FusedQuantizedLinears` QMV, trimmable boundary, lookup floor, docs hygiene, OpenAPI & AST boundary tests); `syntax_check.py` (188/188), `vendor_frontend.py --check`, `node --test tests/e2e/*.test.mjs` (81/81), `guard_stable_channel.sh` clean. Live Metal probes on `mlx 0.33.0.dev20261218`: `vlm_parity_probe.py` (`gemma-4-31B` 4/4 exact, `gemma-4-26B-A4B` `ok: true`, `Qwen4-35B` `ok: true`, `Swift-1.5-Qwen3.8-27B` verified), `chain_probe.py --vision` (5/5 exact on `gemma-4-31B` & `Swift-1.5-Qwen3.8-27B`, 5/5 reused on `gemma-4-26B-A4B`), `perf_ab.py` across Gemma 4 26B-A4B (8-bit & QAT 4-bit), Gemma 4 31B, Qwen 3.8 27B, and Qwen 4 35B (`internal/benchmarks/`, `internal/probes/`). Isolated 3-arm smoke `64/64` on contract + `mlx-text` + `mlx-vision`. | v2.0.512 |
