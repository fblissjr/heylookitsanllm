# Current Work

Last updated: 2026-12-17, v2.0.500, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

| Workstream | Plan Doc | Owned Scope | Status |
| :--- | :--- | :--- | :--- |
| Wave 3A: Native `B=1` MLX models & drafters | [wave-3a-native-models.md](./active/wave-3a-native-models.md) | `src/heylook_llm/models/**`, MLX loader/runtime/provenance wiring, `test_native_qwen4.py` | Active (`3A-0`/`3A-1` landed & live 35B Metal gate passed; `3A-2`/`3A-3` pending) |

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Single MLX AR engine (`v2.0.477`):** `BatchGenerator` and `APCManager` are retired; all MLX AR models run on `b1_runner` + `PrefixCacheStore`, with generic `mlx_vlm` calls isolated behind `providers/common/mlx_vlm_adapter.py` (AST-enforced across `src/heylook_llm/` and `apps/steering-lab/src/`).
- **v4 applet shell & composable presets (`v2.0.406`–`v2.0.480`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `docs/frontend_v3_user_guide.md` is retired in favor of `PRODUCT.md` + `docs/wiki/frontend/`.
- **Smoke coverage gap (`mlx-text` / `mlx-vision` thinking depth):** the three chat smoke arms (`mlx-text`, `mlx-vision`, `gguf`) passed at `v2.0.500` (`94/94` checks, `5` skipped; `audio` arm remains verified at `v2.0.492` alongside `108/108` 4-arm smoke, Chrome CDP E2E `53/53` with `0` page errors, and live eval `12/12` on `Qwen3.5-0.8B-MLX-8bit`). Still uncovered: thinking depth on `mlx-text`/`mlx-vision` (smallest models do not advertise `reasoning_effort`), vision rows on text-only `mlx-text`, and audio modality on `gguf`.

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.500 Wire `qwen4_moe_kernels` fused MoE & MTP HC `down+inject` onto native `Qwen4` + live 35B Metal gate (`CHANGELOG.md`) | Targeted Metal subset **44/44** (incl. 128-expert quantized fused-vs-unfused test); live 35B `Qwen4-35B-A3B-MLX-8bit-e4bit` + MTP `perf_ab.py` (`HEYLOOK_NATIVE_MODELS=0` vs `1`, uncontaminated `data/perf/ab_Qwen4-35B-A3B-MLX-8bit-e4bit_20261217-161704.json`) **`overall: free lunch`** (faster `long`/`followup` TTFT, decode & memory within noise, fused MoE on all 40 target + 1 MTP blocks, zero monkeypatches); `chain_probe.py` 4/5 verbatim vs 2/5 upstream; `vlm_parity_probe.py` matched upstream parity. Live `tests/smoke/run.py` 3-arm chat sweep **94/94 passed, 5 skipped** (`mlx-text` `Qwen3-0.6B-8bit-mlx`, `mlx-vision` `Qwen3.5-0.8B-MLX-8bit`, `gguf` `JonathanColetti_Qwen3.8-27B-Uncensored-GGUF`); live `meta-models_Muse-Glimmer-30B-8bit` check passed load+warm, text, vision, and unload with `meta-models_Muse-Glimmer-30B-assistant` skipped fail-closed by `dflash_b1_supported()` (zero tracebacks). `syntax_check.py`, `ruff` (`0`), `check_version_sync.py`, `guard_stable_channel.sh` clean. | v2.0.500 |
| v2.0.499 Wave `3A-0`/`3A-1`: two-tier native MLX loader seam, `B=1` primitives, native `Qwen4` + `qwen4_exp_mtp`/`dflash2` (`CHANGELOG.md`) | Default-overlay Metal pytest **2,557/2,557 passed, 0 skipped** (2 subtests); `HEYLOOK_OVERLAYS=0` native+surface+boundary subset **28/28**; JS E2E **71/71**; `syntax_check.py` (`156/156`), `ruff` (`0`), `vendor_frontend.py --check`, `check_version_sync.py`, `guard_stable_channel.sh` clean. | v2.0.499 |
| v2.0.498 Per-request `cache_prompt: false` cold-prefill bypass (MLX + GGUF) & chunked-prefill 2-rank loopback smoke (`CHANGELOG.md`) | Default-overlay Metal pytest **2,553/2,553 passed, 0 skipped** (2 subtests); live 2-rank `distributed_probe.py mlx-local` on `Qwen3.5-0.8B-MLX-8bit` (`0.8,0.2`) **PASS verbatim** on both short (14s) and >1,024-token 512-chunked prefill (15s); `syntax_check.py`, `ruff` (`0`), `check_version_sync.py`, `guard_stable_channel.sh` clean. | v2.0.498 |
| v2.0.497 Simplified `B=1` undrafted distributed MLX pipeline, chunked-prefill `Recv` anchoring, post-load unwind & bounded control timeouts (`CHANGELOG.md`) | Default-overlay Metal pytest **2,550/2,550 passed, 0 skipped** (2 subtests); `HEYLOOK_OVERLAYS=0` pipeline+surface subset **39/39**; `steering-lab` **31/31**; `batch-labeler` **67/67**; JS E2E **71/71**; `syntax_check.py`, `ruff` (`0`), `vendor_frontend.py --check`, `check_version_sync.py`, `guard_stable_channel.sh` clean. | v2.0.497 |
