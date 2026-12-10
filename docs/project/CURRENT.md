# Current Work

Last updated: 2026-12-10, v2.0.377, `main` (the span v2.0.177 - v2.0.190 is in CHANGELOG.md only).

This file is STATUS: what is verified, what is open, where to start. Mechanisms
live in `AGENTS.md` and `.claude/rules/`, the backlog in [TODO.md](./TODO.md) (triaged 2026-09-25 and refreshed 2026-10-30;
its closed sections are in the local, unversioned `internal/archive/todo_closed_2026-09-25.md`), and what each release
did in `CHANGELOG.md` -- which is the only narrative for the span between the
history sections below (they stop at v1.79.78) and today. That span was never
written up here and is not reconstructed.

## Verification state

Only what was actually run, and when. A suite not re-run is listed as such
rather than carried forward as green.

| Suite | Result | As of |
|---|---|---|
| v2.0.377 Pure-`min_p` bundled creative presets (`top_k: 0`), `#/presets` steering placeholder refresh, live Qwen4 HTTP & Chrome E2E verification, and topic-deconfounded Qwen4 MoE + `shared_expert` (`L#S#`) anatomy probe (`src/heylook_llm/data/presets/*.md`, `frontend/js/pages/presets.js`, `scripts/{probe_qwen4_moe_anatomy.py,README.md}`, `tests/unit/test_steering_axes.py`, `docs/sampling_and_steering_recipes.md`) | `tests/unit/` + `tests/contract/` `2154 passed, 2 subtests passed`; `apps/steering-lab/tests/test_anatomy.py` `14/14`; `node --test tests/e2e/{preset-io,decoding-visibility}.test.mjs` `18/18` + `node --check frontend/js/pages/presets.js`; live Chrome 158 `node tests/e2e/run.mjs` `41/41` (`1 skipped`: no `cot_thermostat_path` model, zero page errors); live isolated `scripts/dev_server.sh` HTTP check on `Qwen4-35B-A3B-MLX-8bit-e4bit` verified `/v1/models` `top_k: 0` / `min_p: 0.05` / `draft_block_size: 3` / `L27` `pre_gr_write_attn` EGV contract, bit-exact `<think>` bypass with active `entropy` steering and live `qwen4_exp_mtp` drafting, and `PrefixCacheStore` reuse across changing `steering` weights (and caught/removed stale `weight_patch_*` keys in `Inkling-2-Mini/model.heylook.toml`); Metal `L27` vs `L31` EGV check confirmed `L27` wins on all three axes including `brevity`; deconfounded twin+clause Qwen4 probe emitted validated `apps/steering-lab/data/anatomy/qwen4_safety_think_anatomy_v1.json` and confirmed via blind held-out evaluation that neither router bias nor `shared_expert` clamping warrants a runtime hook (full records in `internal/log/log_2026-12-10.md`). `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-10 |
|---|---|---|
| v2.0.376 Pre-`GR Write` EGV activation steering (`write_site = "pre_gr_write_attn"`), Qwen4 EGV & `40x256` MoE anatomy builders, and full `weight_patch` / `AlphaEdit` removal (`src/heylook_llm/providers/common/{steering_axes,cot_thermostat,b1_runner,vlm_engine}.py`, `src/heylook_llm/{config,router}.py`, `src/heylook_llm/providers/{base,mlx_provider}.py`, `src/heylook_llm/schema/responses.py`, `frontend/js/{engine,model-config}.js`, `frontend/js/pages/chat.js`, `scripts/{build_egv_steering_pack,probe_qwen4_moe_anatomy}.py`, `tests/unit/{test_steering_axes,test_layer_cd}.py`, `tests/e2e/decoding-visibility.test.mjs`) | `tests/unit/` + `tests/contract/` `2154 passed, 2 subtests passed` (`tests/unit/test_steering_axes.py` `10/10`); `apps/steering-lab/tests/test_anatomy.py` `14/14`; `node --test tests/e2e/decoding-visibility.test.mjs` `3/3` + `node --check` on edited frontend modules; `scripts/syntax_check.py` (`120/120`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` clean; live Metal verification on `Qwen4-35B-A3B-MLX-8bit-e4bit` (synced to `Qwen4-35B-A3B-MLX-8bit`) confirmed re-split Dec 7 MTP drafter parity and `draft_block_size = 3` advantage under `b1_runner` with pure `min_p`, monotone blind dose-response across `L27` `entropy` / `anti_loop` / `brevity` levers with bit-exact `b1_runner` MTP parity under active steering, and validated `heylook_anatomy_v1` `40x256` MoE capture (local numbers and conditions in `internal/log/log_2026-12-10.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-10 |
| v2.0.372 Standalone Multi-Function CoreML ANE `EmbeddingGemma2TextANE` exporter/compiler & `metadata.json` discovery (`scripts/{build_ane_embeddings.py,README.md}`, `src/heylook_llm/embedding_models.py`, `tests/unit/test_coreai_embeddings.py`, `docs/architecture/sharp_edges.md`, `docs/wiki/providers_architecture.md`, `docs/project/TODO.md`; companion `heylookitsanllm-macos` `ac23aed`) | `tests/unit/{test_coreai_embeddings,test_embeddings,test_rule_paths}.py` `36 passed`; companion `heylookitsanllm-macos` `xcrun swift test` `31/31` + `HeylookUI` `arm64-apple-ios27.2-simulator` build + Release `~/.heylook/bin/heylook-coreai-worker` (`ac23aed`); exported and compiled deduplicated 5-bucket Multi-Function `EmbeddingGemma2TextANE.mlmodelc` (`seq_128..seq_2048`) with `MLComputePlan` confirming zero GPU/CPU ops across every function and MLX parity verified across all 5 buckets; live isolated `scripts/dev_server.sh` verification confirmed `GET /v1/models` `max_input_tokens: 2048` / `video_windows.max_seconds: 13.0` and live `POST /v1/embeddings` parity across short text, long text, multi-image, audio, and overlapping video windows (local timings and cosines in `internal/log/log_2026-12-09.md`); `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --verify` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: full `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.371 Fix `scripts/build_llm_steering_pack.py --build` KV cache & atomic `.safetensors` suffix + live Qwen4 steering verification (`scripts/build_llm_steering_pack.py`, `tests/unit/test_steering_axes.py`) | `tests/unit/` + `tests/contract/` `2158 passed, 2 subtests passed` (including `tests/unit/test_steering_axes.py` `6/6`); built and synced `steering_axes/` (`6` axes across `L20..L33`) on `Qwen4-35B-A3B-MLX-8bit-e4bit` and sibling `Qwen4-35B-A3B-MLX-8bit`; live isolated `dev_server.sh` verification on `Qwen4-35B-A3B-MLX-8bit-e4bit` confirmed zero-weight bit-exact parity, HTTP `400` unknown-axis / `422` out-of-range refusals, `PrefixCacheStore` reuse across unsteered -> steered turns, intact MTP speculative drafting across all 6 axes, and bit-exact greedy `<think>` bypass with steered post-`</think>` answers (local sweep and figures in `internal/research/steering_lab/results_qwen4_e4bit.json` and `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.368 Continuous post-prefix multi-axis MLX LLM activation steering (`engine.steering` on `/v1/models`, `steering` on `/v1/messages`, `/v1/conversations/{id}/generate`, `SamplerParams`, `preset_io` / `preset-io.js`, `#/presets`, and `#/chat` Settings Drawer + decoding chip/footer stamps), `scripts/build_llm_steering_pack.py` CLI, and `host_check.own_names()` `.in-addr.arpa`/IP guard (`src/heylook_llm/providers/common/steering_axes.py`, `src/heylook_llm/{capabilities,config,conversation_generate_api,host_check,preset_io,samplers}.py`, `src/heylook_llm/providers/{base,llama_server_provider,mlx_describe,mlx_provider}.py`, `src/heylook_llm/providers/common/{b1_runner,vlm_engine}.py`, `src/heylook_llm/schema/{converters,messages,responses}.py`, `scripts/{build_llm_steering_pack.py,README.md}`, `frontend/js/{engine,preset-bar,preset-io,settings,settings-drawer}.js`, `frontend/js/pages/{chat,presets}.js`, `frontend/css/app.css`, `tests/unit/test_steering_axes.py`, `tests/contract/{test_engine_contract,test_host_check}.py`, `tests/e2e/{decoding-visibility.test.mjs,preset-io.test.mjs,run.mjs}`) | `tests/unit/` + `tests/contract/` `2153 passed, 2 subtests passed` (`tests/unit/test_steering_axes.py` `5/5`, `tests/contract/test_host_check.py` `11/11`); `node --test tests/e2e/*.test.mjs` `54/54`; live Chrome 158 `node tests/e2e/run.mjs` `41/41` (`1 skipped`: no `cot_thermostat_path` model), including `#/presets` multi-axis activation steering authoring, persistence, and readout plus desktop + iPhone 17 Pro (`402x874`, `touch: true`) suites; `scripts/syntax_check.py` (`121/121`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-09 |
| v2.0.367 Verify `scripts/build_mlx.py` with installed Xcode `MetalToolchain` & close `TODO.md` item (`docs/project/{TODO,CURRENT}.md`) | `uv run scripts/build_mlx.py` synced `mlx-vlm` (`0.8.4 @ b62c1b58fc`) and verified canonical `mlx` overlay (`0.33.0.dev20261209+14e9a565`, `sdpa_ws: True`); `tests/unit/{test_mlx_overlay,test_build_mlx,test_qwen3_5_runtime}.py` `45/45`, `tests/unit/test_rule_paths.py` green; `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --verify` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: full `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.365 Docs & backlog sync: `Qwen3-TTS` / `transformers >= 5.0` `EmbeddingGemma2Processor` sharp edges, `docs/wiki/` ANE + `#/audio` + Notebook-retirement sync, and `docs/project/TODO.md` `2026-12-09` Soon/Parked roadmap (`docs/architecture/sharp_edges.md`, `docs/wiki/{architecture_overview,backend_core,frontend_core,providers_architecture}.md`, `docs/wiki/frontend/{README,notebook}.md`, `docs/project/TODO.md`) | `tests/unit/test_rule_paths.py` + `tests/contract/test_openapi_conformance.py` green; `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, `scripts/vendor_frontend.py --verify` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest), and staged path-privacy scan clean (docs-only change; full `2147`-test backend suite + `53/53` JS unit + `40/40` Chrome E2E green at `v2.0.364`). NOT run: full `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.364 Complete Notebook removal (`#/notebook`, `/v1/notebooks`, `db.py` `notebooks`, retired `heylook.notebook.draft-prompt`) & universal clipboard/drop/iOS Safari media paste across `#/presets` system prompts, Settings Drawer system prompt, and `#/chat` inline message editing (`src/heylook_llm/{api,auth,db}.py`, `frontend/js/{clipboard-media,image-prep,prompt-section,app,api,storage,hotkeys}.js`, `frontend/js/pages/{chat,presets,models}.js`, `frontend/css/app.css`, `tests/e2e/{embed-kit.test.mjs,run.mjs}`) | `tests/unit/` + `tests/contract/` `2147 passed, 2 subtests passed`; `node --test tests/e2e/*.test.mjs` `53/53`; live Chrome 158 `node tests/e2e/run.mjs` `40/40` (`1 skipped`: no `cot_thermostat_path` model), covering `/v1/notebooks` `404` & retired `#/notebook` nav check, desktop `ClipboardEvent('paste')` persistence across `#/presets`, Chat Settings Drawer `system_media`, and `#/chat` inline message editing, and iPhone 17 Pro (`402x874`, `touch: true`) `>= 44px` `Paste` / `Paste image` `navigator.clipboard.read()` verification; `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-09 |
| v2.0.363 Stateless STT `acoustics` on `POST /v1/audio/transcriptions`, `video_windows.stride` (`max_windows = 256`) MLX + CoreAI ANE parity on `POST /v1/embeddings`, and `transformers >= 5.0` `EmbeddingGemma2Processor` loader shim (`src/heylook_llm/{audio_acoustics,audio_api,embedding_models}.py`, `src/heylook_llm/schema/{audio,embeddings}.py`, `src/heylook_llm/providers/{mlx_embeddings,video_windows}.py`, `tests/unit/{test_audio,test_embeddings,test_coreai_embeddings}.py`, `tests/contract/test_audio_api.py`, `tests/smoke/run.py`; companion `heylookitsanllm-macos` `db813f1`) | `tests/unit/` + `tests/contract/` `2161 passed, 2 subtests passed` plus updated `tests/unit/{test_audio,test_embeddings,test_coreai_embeddings,test_field_keyword_defaults,test_rule_paths}.py` and `tests/contract/{test_audio_api,test_openapi_conformance}.py` (`92/92`); companion `heylookitsanllm-macos` `xcrun swift test` `31/31` (5 suites) + `HeylookUI` `arm64-apple-ios27.2-simulator` build + Release `heylook-coreai-worker` (`db813f1`); live isolated `scripts/dev_server.sh` verified `tests/smoke/run.py --arm audio` **`PASS 25/25`** (including live CoreAI ANE `acoustics` envelope check) and identical overlapping `windows: {seconds, stride, sampling: "content"}` geometry across `embeddinggemma-2-ane` (`coreai-ane`) and `embeddinggemma-2-MLX-BF16` (`mlx`; local measurements in `internal/log/log_2026-12-09.md`); `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: chat generation smoke arms (`mlx-text`, `mlx-vision`, `gguf`), `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.362 `docs/sampling_and_steering_recipes.md` & full backend/CLI/frontend/spec audit cleanup (`warm_and_export_prefix_snapshot` + `run_on_pinned_worker`, `router.cache_lock` live-rescale release, `weight_patch` dense guard, `layer_cd`/`loop_cd` `TextConfig` preference, CLI `system_media` + `--sync-params`/`--reset-params`, `.preset-status--error`, `/loom` `0` overrides, `.chat__attach` E2E selector, and schema/spec/sharp-edges sync) | `tests/unit/` + `tests/contract/` `2165 passed, 2 subtests passed` (`tests/unit/test_preset_snapshots.py` `3/3` including unmocked `MLXProvider.warm_and_export_prefix_snapshot`, `tests/unit/test_preset_sync.py` `9/9`, `tests/unit/test_build_qwen4_alphaedit_patch.py` `3/3`); `node --test tests/e2e/{decoding-visibility,preset-io,embed-kit,audio-client}.test.mjs` `36/36`; `scripts/syntax_check.py` (`121/121`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, `scripts/vendor_frontend.py --verify`, and path-privacy / link / model-exclusion checks clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.359 Engineering wiki sync for `AlphaEdit` vs. CoT thermostat tradeoffs, sidecar builders, `--bundled` settings-only presets, and frontend steering & decoding-visibility flow maps (`docs/wiki/{providers_architecture,frontend_core}.md`, `docs/wiki/frontend/{chat-model-and-settings,models-and-config}.md`) | `tests/unit/{test_rule_paths,test_preset_sync,test_build_qwen4_alphaedit_patch}.py` `11/11`; `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, `scripts/vendor_frontend.py --verify`, and path-privacy scan clean (docs-only change; full `2160`-test backend suite green at `v2.0.358`). NOT run: full `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.358 `X-Audio-Voice-Cache` response header & intra-clause `prosody_end` trajectories on `POST /v1/audio/speech`, plus live `--arm audio` smoke suite & `classify()` audio exclusion (`src/heylook_llm/schema/audio.py`, `src/heylook_llm/{audio_api,audio_router,audio_runtime,audio_worker}.py`, `tests/helpers/engines.py`, `tests/smoke/{run.py,README.md}`, `tests/unit/{test_audio,test_engine_classifier}.py`, `tests/contract/test_audio_api.py`) | `tests/unit/` + `tests/contract/` `2160 passed, 2 subtests passed` (`tests/unit/test_audio.py` `31/31`, `tests/unit/test_engine_classifier.py` `6/6`, `tests/contract/test_audio_api.py` `22/22`); live isolated `scripts/dev_server.sh` `tests/smoke/run.py --arm audio` **`PASS 25/25`** (`11` contract + `14` live audio checks across CoreAI ANE `cohere-transcribe-2.0-nano_q8_ane` and Metal `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16`: STT multipart WAV, TTS `load?warm=true`, built-in speaker `422` reservation, temporary voice register/delete, streaming PCM16 `X-Audio-Voice-Cache` `prefix_miss` -> `prefix_hit`, `prosody` `warm` -> `prosody_end` `whisper` trajectory preserving `prefix_hit`, and non-streaming RIFF/WAVE; local run record in `internal/log/log_2026-12-09.md`); `scripts/syntax_check.py` (`120/120`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean. NOT run: chat generation smoke arms (`mlx-text`, `mlx-vision`, `gguf`), `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.357 Tracked `Qwen4` `AlphaEdit` sidecar rebuilder (`scripts/build_qwen4_alphaedit_patch.py`), bundled settings-only starter presets (`src/heylook_llm/data/presets/*.md`, `heylook presets sync\|import --bundled`), and frontend weight-patch / `<think>`-gated DoLa polish (`frontend/js/{model-config,engine}.js`, `tests/unit/{test_build_qwen4_alphaedit_patch,test_preset_sync}.py`, `tests/e2e/decoding-visibility.test.mjs`) | `tests/unit/` + `tests/contract/` `2158 passed, 2 subtests passed` (`tests/unit/test_build_qwen4_alphaedit_patch.py` `2/2`, `tests/unit/test_preset_sync.py` `8/8` including strict `system_prompt is None` package-data privacy guard); `node --test tests/e2e/{decoding-visibility,preset-io,embed-kit}.test.mjs` `28/28`; `scripts/syntax_check.py`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean; offline `--status` verified both `Qwen4-35B-A3B-MLX-8bit-e4bit` and `Qwen4-35B-A3B-MLX-8bit` with `qwen4_alphaedit_v1.safetensors` (`56` pairs, `allow_quantized = "true"`), `reasoning_effort = "low"`, and retired `qwen4_cot_thermostat_v1.safetensors` removed (`legacy_cot_thermostat_present: false`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.356 Opt-in affine-quantized `weight_patch.py` (`allow_quantized = "true"` + bit-exact `scale=0` restore) & `<think>`-gated DoLa `layer_contrast` (`layer_cd.py`, `cot_thermostat.make_phase_session`, `b1_runner.py`, `vlm_engine.py`, `mlx_provider.py`, `tests/unit/{test_weight_patch,test_layer_cd}.py`) | `tests/unit/` + `tests/contract/` `2155 passed, 2 subtests passed` (`tests/unit/test_weight_patch.py` `6/6`, `tests/unit/test_layer_cd.py` `15/15`); `node --test tests/e2e/{decoding-visibility,preset-io,embed-kit}.test.mjs` `28/28`; `scripts/syntax_check.py` (`119/119`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean; live Mac Studio Metal verification across both `Qwen4-35B-A3B-MLX-8bit-e4bit` and `Qwen4-35B-A3B-MLX-8bit` with MTP drafting confirmed 56-writer 8-bit `branch` `AlphaEdit` (`qwen4_alphaedit_v1.safetensors`, retiring `qwen4_cot_thermostat_v1.safetensors`) + `reasoning_effort = "low"` sidecar default, bit-exact `weight_patch_scale = 0` stock restoration and `scale = 1` round-trip, intact severe-harm refusal floor, bit-exact greedy `<think>` tokens with `layer_contrast > 0` vs `0` paired with post-`</think>` visible-prose contrast, and clean `enable_thinking = false` + `layer_contrast` execution (scorecards and local measurements in `internal/research/qwen4_safety_lab/` and `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.355 Standalone `Qwen3-TTS` `CustomVoice` packaging CLI (`scripts/build_tts_prosody_pack.py`, `scripts/README.md`, `tests/unit/test_audio.py`) | `tests/unit/` + `tests/contract/` `2155 passed, 2 subtests passed` (`tests/unit/test_audio.py` `30/30`, `tests/contract/test_audio_api.py` `22/22`); `scripts/syntax_check.py` (`119/119`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` clean; live run on `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` extracted bit-exact 76-tensor `speaker_encoder/` sidecar (`speaker_encoder_source: "sidecar"`), synced all 9 custom `.wav`/`.txt` voices, and verified live `:42193` HTTP `POST /v1/audio/speech` on `dirk_vd_e7c3db` with 2-axis `prosody` (details in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.353 Step 2a: Continuous post-prefix mid-layer `Qwen3-TTS` prosody steering (`prosody` on `POST /v1/audio/speech`, `engine.audio.prosody_axes` / `supports_prosody` / `"tts_prosody"` discovery, smooth `tanh` per-layer L2 norm cap with stacked-`instruct` damping, and BPE-scaled cubic horizon envelope in `src/heylook_llm/schema/audio.py`, `src/heylook_llm/{audio_models,audio_api,audio_router,audio_runtime,audio_worker}.py`, `tests/unit/test_audio.py`, `tests/contract/test_audio_api.py`) | `tests/unit/` + `tests/contract/` `2147 passed, 2 subtests passed` (`tests/unit/test_audio.py` `29/29`, `tests/contract/test_audio_api.py` `22/22`); `scripts/syntax_check.py` (`118/118`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and `scripts/vendor_frontend.py --check` clean; live Mac Studio Metal calibration & verification (`internal/research/tts_bridge_lab/probe_step2a_prosody_axes.py` -> `results_step2a.json`, staged `prosody_axes/model.safetensors`) confirmed speaker-orthogonalized 8-axis `L8..L20` basis (`warm`, `whisper`, `energetic`, `urgent`, `amused`, `tender`, `sigh`, `stern`), `100%` clean `codec_eos` termination across all short-clause, overdrive, 2-axis blend (`dirk` & `teacher`), A/B, and 6-clause streaming mood-transition checks with `100%` `TalkerPrefixCache` hits across mood switches and zero `compiled_cp` recompiles (full numbers and conditions in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.352 Drop closed `ml-explore/mlx#4826` from `scripts/build_mlx.py` `RECOMMENDED_MLX_PRS` & add `--no-prs` conflict hint (`scripts/build_mlx.py`, `tests/unit/test_build_mlx.py`, `scripts/README.md`, `docs/project/plan_mlx_0325_upgrade.md`) | `tests/unit/` + `tests/contract/` `2143 passed, 2 subtests passed` (`tests/unit/test_build_mlx.py` `14/14`); `scripts/syntax_check.py` (`118/118`), `scripts/guard_stable_channel.sh`, and `scripts/check_version_sync.py` clean; live `uv run scripts/build_mlx.py` confirmed `mlx-vlm` up to date (`0.8.4 @ f1d0ecf4b0`) and clean `mlx` `origin/main` (`14e9a565`) checkout with zero PR conflicts, blocked at Metal `.air` compilation by missing Xcode `MetalToolchain` (`xcodebuild -downloadComponent MetalToolchain`; previous `~/.heylook/mlx/overlay` `0.33.0.dev20261207+9968b37e` intact). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.351 Simultaneous `CustomVoice` voice cloning + `instruct` (`speaker_encoder` donor discovery & header-seek slice grafting, derived built-in speaker norm shell `x_vector_only` conditioning, per-voice `_heylook_speaker_embed_cache` + `TalkerPrefixCache` invalidation, built-in speaker reservation on `/v1/audio/voices`, and non-streaming `Base` ICL `speech_tokenizer.decode` `[B, T, Q]` transpose fix in `src/heylook_llm/{audio_models,audio_api,audio_runtime,audio_worker}.py`, `tests/unit/test_audio.py`, `tests/contract/test_audio_api.py`) | `tests/unit/` + `tests/contract/` `2142 passed, 2 subtests passed` (`tests/unit/test_audio.py` `28/28`, `tests/contract/test_audio_api.py` `21/21`); `scripts/syntax_check.py` (`118/118`), `scripts/check_version_sync.py`, and `scripts/guard_stable_channel.sh` clean; live Mac Studio Metal verification (`internal/research/tts_bridge_lab/{probe_clone_instruct,verify_step1_live}.py`) confirmed `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` advertises `['tts', 'tts_streaming', 'voice_cloning', 'tts_instruct']` (`speaker_encoder_source: 'sibling_base'`), grafts `speaker_encoder` slices cleanly, hits `_heylook_speaker_embed_cache` across neutral -> whisper mood changes and `TalkerPrefixCache` across same-mood clauses, invalidates both caches on voice update, and decodes non-streaming `Base-bf16` ICL WAVs cleanly (full conditions and measurements in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.350 Phase 5: Non-evicting CoreML Apple Neural Engine (ANE) `EmbeddingGemma 2` via `CoreAIRouter` (`heylook-coreai-worker`) alongside CoreAI ANE STT (`src/heylook_llm/{embedding_models,model_importer,coreai_router,embeddings_api,model_ops_api,api,router,monitoring_api,ram_fit}.py`, `src/heylook_llm/providers/contract.py`, `frontend/js/pages/embeddings.js`, `tests/unit/test_coreai_embeddings.py`; companion `heylookitsanllm-macos` commits `2df3c71`, `2bc303f`, `689baf6`) | `tests/unit/` + `tests/contract/` `2139 passed, 2 subtests passed` (`tests/unit/test_coreai_embeddings.py` `7/7`, `tests/unit/test_coreai_audio.py` `18/18`, `tests/unit/test_embeddings.py` `17/17`); `heylookitsanllm-macos` `xcrun swift test` `31/31` (5 suites) + Release `~/.heylook/bin/heylook-coreai-worker` rebuilt (`689baf6`); `scripts/syntax_check.py` (`118/118`), `node --check frontend/js/pages/embeddings.js`, `scripts/check_version_sync.py`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean; live Mac Studio ANE verification confirmed zero-duplication `embeddinggemma-2-ane` discovery (`coreai-ane`, `compute: "ane"`, derived `512`-token text bucket & `3.0s` video windows), single-worker PID co-residency with Cohere ANE STT (`max_loaded_models = 4`), text + pure-image + audio ANE embeddings, `>512` token HTTP `400`, per-model unload preserving STT, and FastAPI zero-eviction co-residency with `Qwen3.5-0.8B-MLX-8bit` under `max_loaded_models = 1` (detailed timings in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-09 |
| v2.0.349 Phase 4: Native `type: "video"` blocks on `/v1/messages` & `/v1/cache/warm` (zero-MP4 `frames` bursts + bounded `base64`/`url` clips), mixed image+video prefix-scoped APC & batch-invariant per-item `VisionFeatureCache`, SQLite video blob persistence + HTTP `Range` serving, and Chat Web UI video staging (`src/heylook_llm/providers/common/{video_input,vision_feature_cache,vlm_engine,b1_runner,loader_routing,vlm_inputs}.py`, `src/heylook_llm/{capabilities,config,utils,db,messages_api,monitoring_api,conversation_api,conversation_generate_api}.py`, `src/heylook_llm/schema/{content_blocks,converters}.py`, `src/heylook_llm/providers/{mlx_describe,mlx_provider,llama_server_provider}.py`, `frontend/js/{pages/chat,prompt-preview}.js`, `frontend/css/app.css`, `tests/unit/test_video_messages_and_apc.py`, `tests/e2e/run.mjs`) | `tests/unit/` + `tests/contract/` `2132 passed, 2 subtests passed` (`tests/unit/test_video_messages_and_apc.py` `12/12`); `node --test tests/e2e/preset-io.test.mjs` `14/14`; `cd tests/e2e && node run.mjs` `39/39` (Chrome 158, including video `media_blobs` persistence, HTTP `206` Range serving, and Chat `<video>` check); `scripts/syntax_check.py` (`118/118`), `scripts/check_version_sync.py`, and `scripts/vendor_frontend.py --check` (`marked` 18.4.0 / `dompurify` 3.5.1 match manifest) clean; live MLX parity probes verified native `system` avatar + 4-frame zero-MP4 video burst + `open_final_user_turn: true` warm + swapped video burst + base64 MP4 clip on `Qwen3.5-0.8B-MLX-8bit` (greedy exact match) and `Qwen4-35B-A3B-MLX-8bit-e4bit` (with `v-hit 1/2` -> `v-hit 2/2` and prefix reuse; local timings and MoE chunk-rounding note in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-09 |
| v2.0.346 - v2.0.348 Phases 1-3: Prefix-scoped APC media hashing & per-image `VisionFeatureCache` (`v2.0.346`), native `system` image blocks + `POST /v1/cache/warm` + derived `engine.vision` geometry + SQLite `system_media` (`v2.0.347`), MLX zero-resample fast path + budget-aware `POST /v1/models/{id}/image-plan` + Web UI detail presets + portable preset `system_media` I/O (`v2.0.348`) | `tests/unit/` + `tests/contract/` `2120 passed, 2 subtests passed`; `node --test tests/e2e/preset-io.test.mjs` `14/14`; `cd tests/e2e && node run.mjs` `38/38`; `scripts/vlm_parity_probe.py` & `scripts/chain_probe.py` green on `Qwen3.5-0.8B-MLX-8bit`, plus live multi-image APC and Phase 2 `system` media + `open_final_user_turn` warm parity verified on `Qwen3.5-0.8B-MLX-8bit`, `gemma-4-26B-A4B-it-8bit`, and `Qwen4-35B-A3B-MLX-8bit` (local records in `internal/log/log_2026-12-09.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-09 |
| v2.0.343 Reusable `heylook presets sync` CLI & composable `--insert-md` snippet injection (`src/heylook_llm/preset_sync.py`, `src/heylook_llm/cli.py`, `tests/unit/test_preset_sync.py`) | `tests/unit/` + `tests/contract/` `2094 passed, 2 subtests passed` (`tests/unit/test_preset_sync.py` `7/7`, `tests/unit/test_preset_io_cli.py` `29/29`); `uv run heylook presets sync --help`, `scripts/syntax_check.py`, and `scripts/check_version_sync.py` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-08 |
| v2.0.342 `TalkerPrefixCache` capacity bump (`32` -> `96` in `audio_runtime.py`) + companion `heylookitsanllm-macos` `a3fe910` 20 s energy-valley chunking & token-cap bisection for CoreML ANE Cohere STT | `tests/unit/` + `tests/contract/` `2087 passed, 2 subtests passed` (`tests/unit/test_audio.py` `26/26`); `scripts/syntax_check.py` & `scripts/check_version_sync.py` clean; `heylookitsanllm-macos` `xcrun swift test` `30/30` (5 suites) + Release `heylook-coreai-worker` rebuilt and live-verified on short (<15 s) and long (>25 s) clips (details in `internal/log/log_2026-12-08.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-08 |
| v2.0.341 Qwen3-TTS `CustomVoice` / `VoiceDesign` fast path (`audio_runtime.py` `TalkerPrefixCache`, compiled 15-step code predictor, eager 1-frame chunk-1; `audio_worker.py` routing & warmup; `tests/unit/test_audio.py`, commit `e3ff7e17`) | `tests/unit/` + `tests/contract/` `2087 passed, 2 subtests passed` (`tests/unit/test_audio.py` `26/26`); `scripts/syntax_check.py` and `scripts/check_version_sync.py` clean; live parity & 3-repeat A/B verified on `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (bit-exact `no_instruct` E2E greedy & `prefix_miss` vs `prefix_hit`, exact 16-codebook compiled code predictor parity, verified `mx.random.state` mutation, faster TTFA on prefix miss and prefix hit plus lower steady-state RTF; full figures in `internal/log/log_2026-12-08.md`) plus load/bind/stream sanity on `VoiceDesign-bf16` and `Base-bf16`. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-08 |
| v2.0.340 Decoding modifier visibility (`DecodingReport` / `PerformanceInfo.decoding`, `.chat__decoding-chip`, `.chat__readout` labels, `renderEngineCompact` CoT thermostat & weight patch rows, `.message-stats` footer stamps, and redundant `Apply` PATCH guard) | `tests/unit/` + `tests/contract/` `2084 passed, 2 subtests passed`; `node --test tests/e2e/*.test.mjs` `40/40`; `E2E_PORT=8994 node tests/e2e/run.mjs` `37/37` (Chrome 158, including live DoLa chip, drawer jump, and `DoLa x0.75 (L...)` footer stamp); `scripts/syntax_check.py` and `scripts/check_version_sync.py` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py` | 2026-12-08 |
| v2.0.337 - v2.0.339 Cohere Transcribe 2.0 Nano MLX & CoreML ANE STT (`audio_models.py`, `audio_worker.py`, `scripts/dev_server.sh`) + integration/wiki docs sync (`docs/api_integration.md`, `docs/wiki/{backend_core,architecture_overview,providers_architecture}.md`, `README.md`) | `tests/unit/` + `tests/contract/` `2080 passed, 2 subtests passed`; `scripts/check_version_sync.py` clean; live isolated dev server verified MLX `cohere_asr_v2` and CoreML ANE `coreai_cohere_asr_v2` transcription, silence gate (`""`), and `DELETE /v1/requests/{id}` cancellation + recovery (detailed run records in `internal/log/log_2026-12-08.md`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, `node tests/e2e/run.mjs` | 2026-12-08 |
| v2.0.300 Qwen4 35B-A3B on MLX (`QSAKVCache` in `prefix_cache.py`, `PATCH_QWEN4_MOE_MTP`, `_bind_qwen4_shared`, `_is_unpadded_single_row_batch_cache` fix) | `tests/unit/` + `tests/contract/` `1943 passed`; on the 8-bit model with the overlay: eval bank `12/12`, restore exact with chunking held fixed, drafted == undrafted greedy text. `chain_probe.py` exits 1 on this model for an upstream reason (`sharp_edges.md`, Prompt cache); `perf_ab.py`, `tests/smoke/` and the frontend not run; `vlm_parity_probe.py` diverges at the first token, unresolved | 2026-12-05 |
| v2.0.286 Inkling 2 Mini on MLX (`MessageFrameParser`, `has_message_frame_structure`, inkling tool-frame preserve tokens, `{% generation %}` in the engine-mirroring jinja environment) | unit + contract 1896 passed. Live on a dev server (mlx-vlm overlay `6c548776`, the official NVFP4 checkpoint, bundled DSpark drafter in force): text, vision (two shapes, left/right correct), `reasoning_effort` none and xhigh, a tool call (`stop_reason: tool_use`) and its tool-result turn (prefix cache reused), and a stream (two content blocks), all with reasoning split from the reply. NOT run: eval bank, smoke, `vlm_parity_probe.py`, `chain_probe.py`, `perf_ab.py`, e2e; drafted vs undrafted greedy agreement not compared | v2.0.286 |
| v2.0.285 Live MLX/GGUF tool-calling hardening (Gemma 4 `StripSpecials` delimiter preservation & post-tool-response thinking split, diffusion `"tools"` guard, `tests/eval` `tools_single_call`), SSE streaming + per-preset checkboxes in `#/presets` Assist/Import, and 37 more frontend/doc bug fixes (`tool_calling.py`, `reasoning_parser.py`, `mlx_provider.py`, `capabilities.py`, `admin_api.py`, `frontend/`, `tests/eval/`) | full `tests/unit/` + `tests/contract/` `1889 passed, 2 subtests passed` (`test_tool_calling.py` 14/14); `node --test tests/e2e/*.test.mjs` `20/20`; `node tests/e2e/run.mjs` `30/30` (Chrome 158); live `tests/eval/run.py --tasks tools` `2/2` (`Qwen3.5-0.8B-MLX-8bit`, `Qwen3.8-Flash-Next-UD-Q6_K_XL`); live `tests/smoke/run.py` `64/64` (`5 skipped`, contract + `mlx-vision` `Qwen3.5-0.8B-MLX-8bit` + `gguf` `Qwen3.8-Flash-Next-UD-Q6_K_XL`; `mlx-text` narrowed out); live multi-turn `heylook presets assist --diff` verified on GGUF `Qwen3.8-Flash-Next-UD-Q6_K_XL` and MLX `gemma-4-26B-A4B-it-8bit`; `scripts/syntax_check.py` & `scripts/vendor_frontend.py --check` (`marked` 18.2.0 / `dompurify` 3.4.18 match manifest) clean. NOT run: `mlx-text` smoke arm, `ios-sim.mjs`, `scripts/perf_ab.py` | 2026-11-24 |
| v2.0.284 Frontend `#/presets` **Assist with AI** dialog (`preset-assist.js`, `presets.js`) + 48 frontend bug fixes from `docs/project/frontend_open_bugs.md` | `node tests/e2e/run.mjs` `30/30` (Chrome 158); `node --test tests/e2e/*.test.mjs` `19/19`; full `tests/unit/` + `tests/contract/` `1886 passed, 2 subtests passed`. NOT run: `ios-sim.mjs`, `tests/smoke/`, `tests/eval/` | 2026-11-24 |
| v2.0.283 SQLite (WAL) store migration + engine-neutral Anthropic `tools` on `/v1/messages` (MLX `mlx_vlm.tools` + GGUF `llama-server`) + `heylook presets assist` CLI (`db.py`, `tool_calling.py`, `schema/*`, `messages_api.py`, `capabilities.py`, `providers/{base,mlx_provider,llama_server_provider,common/vlm_inputs}.py`, `cli.py`, `pyproject.toml`) | full `tests/unit/` + `tests/contract/` `1884 passed, 2 subtests passed` (including 11 new tests in `tests/unit/test_tool_calling.py` and `test_wal_allows_concurrent_reader_while_store_open` in `tests/unit/test_preset_store.py`); `scripts/syntax_check.py` and `uv run heylook presets assist --help` clean. NOT run: live model tool-calling eval (`tests/eval/`), `tests/smoke/`, `node tests/e2e/run.mjs` | 2026-11-24 |
| v2.0.282 Owner decisions from the frontend review: a model switch leaves the reply in flight alone, `watchRemoteRun` + `GET /v1/conversations/{id}/generate`, Return as a newline on touch, pane scrim, tap boxes on small buttons, the Load strip on offer, the select-load bar, the switch warning's own element; `html.tab-hidden` and the dead unsaved-row code removed (`frontend/js/pages/chat.js`, `frontend/css/app.css`, `frontend/js/app.js`, `conversation_generate_api.py`) | `node tests/e2e/run.mjs` `27/27` (nine new); two mutation runs turned the matching checks red (six, then the watcher alone); full `tests/unit/` + `tests/contract/` `1874 passed, 2 subtests passed`. NOT run: `ios-sim.mjs`, `tests/smoke/`, `tests/eval/`, anything on a phone (the phone behaviours are confirmed under Chrome touch emulation only) | 2026-11-24 |
| v2.0.281 Browser checks on a zero-dependency DevTools-protocol driver (`tests/e2e/lib/cdp.mjs`, `tests/e2e/run.mjs`); the puppeteer-shaped suites removed (`render.mjs`, `suites/`, `embeddings.mjs`, `paint_cost.mjs`, `lib/browser.mjs`, `lib/dom.mjs`) | `node tests/e2e/run.mjs` `18/18` (isolated server, the Qwen3.5 0.8B model, Chrome 158): the v2.0.279 fixes, the `MarkdownStream` property, raw-HTML and URL-scheme checks; one mutation run reverting seven fixes turned exactly the seven matching checks red; `node --test` in `tests/e2e/` `17 passed`; full `tests/unit/` + `tests/contract/` `1873 passed, 2 subtests passed`. NOT run: `ios-sim.mjs`, `tests/smoke/`, `tests/eval/`. No longer exists: the server-free render suite, the streaming-cadence guard, the paint-cost instrument, the model-driven chat/pages/multi-engine suites (`tests/e2e/README.md` lists them) | 2026-11-24 |
| v2.0.280 Preset import/export & diff review (`src/heylook_llm/preset_io.py`, `src/heylook_llm/cli.py`, `scripts/heylook.py`, `pyproject.toml`, `frontend/js/preset-io.js`, `frontend/js/pages/presets.js`, `frontend/css/app.css`) | full `tests/unit/` + `tests/contract/` `1873 passed, 2 subtests passed` (including 17 new tests in `tests/unit/test_preset_io_cli.py` covering JSON/Markdown round-trip, Python-vs-JS Markdown/ZIP parity, HTTP store auth, DuckDB mode, single-conflict diff & bulk interactive flows); `node --test tests/e2e/preset-io.test.mjs` `6 passed`; `node --check` clean on `preset-io.js` and `presets.js`; `uv run heylook presets --help` & `uv run scripts/heylook.py presets --help`; `scripts/syntax_check.py` and `scripts/vendor_frontend.py --verify` clean. NOT run: browser E2E (`puppeteer-core` removed in `v2.0.240`), `tests/smoke/`, `tests/eval/` | 2026-11-24 |
| v2.0.279 Frontend review fixes (`frontend/css/app.css`, `api.js`, `page.js`, `prompt-section.js`, `settings-drawer.js`, `preset-bar.js`, `model-config.js`, `pages/chat.js`, `pages/presets.js`, `pages/embeddings.js`): scroll anchoring opt-out (trial for the runaway scroll, unconfirmed), iOS focus-zoom floor, API route arity, Escape consumption, failed-setup teardown, a send's home conversation, edited-message media by fingerprint | full `tests/unit/` + `tests/contract/` `1856 passed, 2 subtests passed`; node checks of `api.js`, `page.js` and `editedContentBlocks` (the last also shown failing on the pre-fix copy); a one-off DevTools-protocol script against an isolated server (`tests/e2e/lib/server.mjs`, the Qwen3.5 0.8B model) in headless Chrome, `11 passed`. NOT run: browser E2E (`puppeteer-core` removed in `v2.0.240`, so the suites cannot launch), anything on a phone, `tests/smoke/`, `tests/eval/`. Several small changes were verified by reading only; the local report lists which | 2026-11-24 |
| v2.0.278 Companion app launcher (`app_launcher.py`, `server.py` `--steering-lab`/`--batch-labeler`/`--apps`), shared `heylook` access gate in `apps/steering-lab/`, unsteered MTP capture + `progress_cb`, and auto-CV J-Lens ridge (`chain_lens.py`, `bank.py`) | `apps/steering-lab/tests/` `31 passed` (`18` pure-NumPy + `13` `mx.cpu`/FastAPI including `test_steering_lab_heylook_access_gate_and_login_flow` and `test_jlens_auto_ridge_cv_beats_overfit_small_ridge`); full `tests/unit/` + `tests/contract/` `1856 passed, 2 subtests passed` (including `test_app_launcher.py`, `test_access_gate.py`, `test_mlx_overlay.py`, `test_rule_paths.py`); live Metal verification on `Swift-1.5-Qwen3.8-27B-MLX-8bit` + `-mtp` (load, `Qwen35MTPAdapter` step-0/1 parity vs `training_logits`, post-hoc MTP agreement at `temp=0.7`, VLM `<|image_pad|>` smoke, 4-corpus core bank capture to `apps/steering-lab/data/banks/swift_qwen38_core`, pack build, auto-CV J-Lens `L39..L51->L63`, live `clinical_vs_poetic` `s=-1.5..+2.0` in-manifold sweep, cross-`</think>` causal `Δ logprob` phase isolation, live tangent X-Ray, and live MTP Chain Lens; local record in `internal/log/log_2026-11-23.md`); `node --check apps/steering-lab/ui/app.js`, `check_version_sync.py`, `guard_stable_channel.sh`, and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-23 |
| v2.0.277 `apps/steering-lab/` multi-layer scale budget (`layer_scale_mode`: `divide_k` / `divide_sqrt_k` / `raw`), post-hoc teacher-forced MTP agreement (`_score_posthoc_mtp_agreement` at `temp > 0`), and unified `_decode_input_phases` `</think>` parity (`runtime.py`, `server.py`, `ui/`) | `apps/steering-lab/tests/` `29 passed` (`test_operators.py` 12/12, `test_bank_and_chain_lens.py` 5/5 sandboxed pure-NumPy; `test_runtime_and_api.py` 12/12 on `mx.cpu`, 0% Metal contention); `node --check apps/steering-lab/ui/app.js`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and path-privacy scan clean. NOT run: live Metal `Swift-1.5-Qwen3.8-27B-MLX-8bit` capture/1-step MTP parity check, full Metal-importing `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (deferred while `:42193` serves H3) | 2026-11-23 |
| v2.0.276 `apps/steering-lab/` capture defaults (`max_tokens=896`, `reasoning_effort="medium"`, `--reasoning-effort` / `--no-thinking` CLI flags in `runtime.py`, `cli.py`) | `apps/steering-lab/tests/` `28 passed` (`test_operators.py` 12/12, `test_bank_and_chain_lens.py` 5/5 pure-NumPy; `test_runtime_and_api.py` 11/11 on `mx.cpu`, 0% Metal contention); `cli.py capture --help`, `check_version_sync.py`, `guard_stable_channel.sh`, and path-privacy scan clean. NOT run: live Metal `Swift-1.5-Qwen3.8-27B-MLX-8bit` capture/1-step MTP parity check, full Metal-importing `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (deferred while `:42193` serves H3) | 2026-11-23 |
| v2.0.275 `apps/steering-lab/` H3 follow-up polish (`all_special_ids` + sink filtering in `capture_span_bank`, `mu_d_norms`/`layer_median_norms` in `VectorSpec.public_meta()` + `push_mode="norm_matched"`, bundled `mtp.*` fallback in `_try_load_mtp_drafter`) | `apps/steering-lab/tests/` `28 passed` (`test_operators.py` 12/12, `test_bank_and_chain_lens.py` 5/5 sandboxed pure-NumPy; `test_runtime_and_api.py` 11/11 on `mx.cpu` at 0% Metal GPU contention); `node --check apps/steering-lab/ui/app.js`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and path-privacy scan clean. NOT run: live 28 GB `Swift-1.5-Qwen3.8-27B-MLX-8bit` capture/1-step MTP parity check, full Metal-importing `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (deferred to keep Metal free for active H3 jobs on `:42193`) | 2026-11-23 |
| v2.0.274 Live-readiness audit fixes in `apps/steering-lab/` (`load_drafter`, `Qwen35MTPAdapter._forward_hidden` + per-beam `KVCache`/RoPE/norm parity, `mu_d_norm` + relative `knee` + `||h_prior||` Chain Lens scaling, `encode_phrase_hidden` round-trip + `val_r2`/rank/percentile, VLM `pixel_values` + `--image-dir` + non-sink subsampling + truncation guard, mixed-mask Regime-A grouping, per-position `token_delta_logprob` phases, `cond_hedge_to_concrete` + `jlens_calibration` corpora) | `apps/steering-lab/tests/` `26 passed` (`test_operators.py` 11/11, `test_bank_and_chain_lens.py` 5/5 sandboxed pure-NumPy; `test_runtime_and_api.py` 10/10 on `mx.cpu` at 0% Metal GPU contention); `node --check apps/steering-lab/ui/app.js`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and path-privacy scan clean. NOT run: live 28 GB `Swift-1.5-Qwen3.8-27B-MLX-8bit` capture/1-step MTP parity check, full Metal-importing `tests/unit/` + `tests/contract/`, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (deferred to keep Metal free for active H3 jobs on `:42193`) | 2026-11-23 |
| v2.0.273 Standalone MLX Steering & Mechanistic Lab (`apps/steering-lab/`: `PLAN.md`, `operators.py`, `bank.py`, `chain_lens.py`, `corpora.py`, `runtime.py`, `server.py`, `cli.py`, `ui/`, `tests/`, zero `src/heylook_llm/` engine changes) | `apps/steering-lab/tests/` `21 passed` (`test_operators.py` 9/9, `test_bank_and_chain_lens.py` 5/5 sandboxed pure-NumPy; `test_runtime_and_api.py` 7/7 with `mx.set_default_device(mx.cpu)` at 0% Metal GPU contention); `node --check apps/steering-lab/ui/app.js`; non-MLX repo guard tests (`test_rule_paths.py`, `test_guard_stable_channel.py`, `test_config_effects.py`, `test_field_keyword_defaults.py`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh`, and path-privacy scan clean. NOT run: full Metal-importing `tests/unit/` + `tests/contract/` collection, live Qwen 3.8 27B capture/sweep, `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (deferred to keep Metal GPU free for active H3 jobs on `:42193`) | 2026-11-23 |
| `Swift-1.5-Qwen3.8-27B-MLX-8bit` + `-mtp` conversion, `chat_template.heylook.jinja` (`medium` default), & Qwen 3.8 thinking-control research (`docs/research/2026-11-23_qwen38_svd_erasure_and_steering.md`, no code changes) | In-process on canonical `mlx 0.32.5` + `mlx-vlm` overlays: `chain_probe.py --model Swift-1.5-Qwen3.8-27B-MLX-8bit --max-tokens 48` exit 0 (`5/5` `match=True`, `restored=reused`, `cause=None`, `internal/claude/chain_probe/chain_Swift-1.5-Qwen3.8-27B-MLX-8bit_20261123-124027.json`); `vlm_parity_probe.py --model Swift-1.5-Qwen3.8-27B-MLX-8bit --tokens 64` `"ok": true` (vision-after-text `NEAR-TIE` @ `0.125`, vision-after-vision & cached features `MATCH`, `feature_cache_hit=true`, `equals_cold_run=true`); discovery & `thinking_controls` check verified `capabilities=['chat', 'vision', 'thinking', 'thinking_budget', 'reasoning_effort']`, `thinking_default=True`, `depth.values=['xhigh', 'medium', 'low']`, `depth.default='medium'`, and `draft_model_path=Swift-1.5-Qwen3.8-27B-MLX-8bit-mtp`; 26-prompt behavioral verification (`14/14` Round 1 across `xhigh`/`medium`/`low`, `12/12` Round 2a unseen hard traps, `internal/log/log_2026-11-23.md`). NOT run: `tests/smoke/`, `tests/eval/` (live server stopped during GPU verification), `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-23 |
| v2.0.272 Clean gitignored `build/` & `bdist.*` dirs on incremental overlay updates (`scripts/build_mlx.py`, `tests/unit/test_build_mlx.py`) + rebuild machine overlays to latest upstream | unit + contract full `.venv` suite (`tests/unit/`, `tests/contract/`) + `87 passed` (`test_qwen3_5_runtime.py`, `test_prefix_cache_and_b1_runner.py`, `test_mlxvlm_surface.py`, `test_build_mlx.py`) on freshly built overlays (`mlx 0.32.5.dev20261122+88e3f5c4` at `be0564a3` + `#4826@d5467515`, `mlx-vlm 0.8.0 @ 8a8f264d46`); `chain_probe.py --model Qwen3.8-27B-MLX-8bit --max-tokens 48` exit 0 (`5/5` restored, `extend-1` `0.0`-margin `NEAR-TIE`) & `vlm_parity_probe.py --model Qwen3.8-27B-MLX-8bit` `"ok": true`; `check_version_sync.py` & `guard_stable_channel.sh` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-22 |
| v2.0.271 Slice 3: Owned Qwen 3.5/3.8 runtime (`qwen3_5_runtime.py`: packed 8-row `gated_delta_with_states` kernel, batched causal SDPA + adaptive per-`T` 8-bit QMV/native verify, sync-free GPU grid interpolation + hoisted vision trig) + `gemma4_runtime.native_8bit_qmv_beats_hoisted_for_t` (`min()` probe) + warm text-only `qwen3_5` suffix-embed in `b1_runner.py` | unit + contract `1852 passed, 2 subtests passed` on `.venv` (`test_qwen3_5_runtime.py`, `test_prefix_cache_and_b1_runner.py`, `test_mlxvlm_surface.py`) + `74 passed` on canonical `mlx`/`mlx-vlm` overlays; `scripts/chain_probe.py --max-tokens 48` on canonical overlays: `Qwen3.8-27B-MLX-8bit` `5/5` `restored=reused` (`extend-0,2,3,edit` `match=True`, `extend-1` `0.0`-margin `NEAR-TIE`), `gemma-4-26B-A4B-it-8bit` `5/5` `restored=reused` (`4/5 match=True` + pre-existing `2026-11-19` `extend-3` `"Moon."`/`"moon."` tie, `margin=0.25`); `vlm_parity_probe.py --model Qwen3.8-27B-MLX-8bit` `"ok": true`; `check_version_sync.py` & `guard_stable_channel.sh` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-22 |
| v2.0.270 Unified MLX stack updater (`scripts/build_mlx.py`, retiring `scripts/sync_overlay.py`, `mlx-vlm` pure git `main` + `mlx` `main` `#4826` with merged-PR auto-skip & idempotent up-to-date skip) + `mlx_vlm.generate.common.generation_stream` parity across PyPI `0.8.0` and `main` (`b1_runner.py`, `speculative_session.py`) | unit + contract `1847 passed, 2 subtests passed` on `.venv` (`tests/unit/test_build_mlx.py`, `test_b1_runner_and_speculative_session_share_generate_common_stream`, `test_mlx_overlay.py`, `test_guard_stable_channel.py`, `test_rule_paths.py`); read-only `uv run scripts/build_mlx.py --status` confirmed unified live `mlx` + `mlx-vlm` overlay status; `check_version_sync.py`, `guard_stable_channel.sh`, and `rg -n sync_overlay` clean. NOT run: live overlay write (`--status` read-only while server up), `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-22 |
| v2.0.269 Slice 2: Owned B=1 `SpeculativeSession` (`speculative_session.py`, `b1_runner.py`, `prefix_cache.py` `drafter_last_hidden`), stop-before-commit on `ArraysCache`/`KVCache`, `StatefulDrafterPrefiller` chunk/`N-1`+`1`/warm persistence, Gemma 4 `shared_kv_from_cache` B=1 fast path & `slice_gemma4_maskless_swa` (`gemma4_runtime.py`), and nested/quantized MLX drafter discovery (`model_importer.py`) | unit + contract `1842 passed, 2 subtests passed` on `.venv` + `33 passed` in `test_prefix_cache_and_b1_runner.py` & `test_streaming_executor_pool.py` on live `mlx 0.32.5` + `mlx-vlm` overlays; `scripts/chain_probe.py --max-tokens 48` on canonical overlays: `Qwen3.8-27B-MLX-8bit` `5/5` hops `restored=reused` (`extend-1` caches `[prompt + gen]` `247/271` with `0.0`-margin `NEAR-TIE` at token 6, `extend-2` caches all 30 reply tokens `301/321` `match=True`, `chain_Qwen3.8-27B-MLX-8bit_20261122-182724.json`), `gemma-4-26B-A4B-it-8bit` `5/5` `restored=reused`, `4/5 match=True` + known `extend-3` `"Moon"`/`"moon"` tie (`margin=0.25`, `chain_gemma-4-26B-A4B-it-8bit_20261122-182814.json`), `gemma-4-31B-it-8bit` `5/5 match=True`, `restored=reused`, `cause=None` (`chain_gemma-4-31B-it-8bit_20261122-182917.json`); `check_version_sync.py` & `guard_stable_channel.sh` clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-22 |
| v2.0.268 Slice 1: Harden `PrefixCacheStore` (`prefix_cache.py` `detach_for_cache`, `_BackingTracker` physical CoW byte deduplication, sibling-aware `compact_pending()`, per-kind handler registry, optional `drafter_cache` / `lookup_full`) + wire `VisionFeatureCache` & Gemma 4 router through `detach_for_cache` + cross-worker Metal torture tests | unit + contract `1835 passed, 2 subtests passed` on `.venv` + `27 passed` in `test_prefix_cache_and_b1_runner.py` & `test_streaming_executor_pool.py` on live `mlx 0.32.5` + `mlx-vlm` overlays (`test_detach_for_cache_handles_nested_and_snapshots`, `test_prefix_cache_cow_physical_bytes_and_sibling_compaction`, `test_prefix_cache_drafter_cache_store_restore_and_cross_worker_detach`, `test_cross_worker_torture_all_cache_classes_rotating_eviction_and_cancel`); `scripts/chain_probe.py` on canonical overlays: `Qwen3.8-27B-MLX-8bit` `5/5` hops `match=True`, `restored=reused`, `cause=None` (`chain_Qwen3.8-27B-MLX-8bit_20261122-180232.json`), `gemma-4-26B-A4B-it-8bit` `5/5` `restored=reused`, `4/5 match=True` + known `extend-3` `"Moon"`/`"moon"` tie (`margin=0.25`, `chain_gemma-4-26B-A4B-it-8bit_20261122-180324.json`); `check_version_sync.py` & `guard_stable_channel.sh` clean. (Slice 0 baselines on `v2.0.267` also closed: converted `Qwen3.8-27B-MLX-8bit` + `-mtp`, `chain_probe.py` `5/5 match=True` on `gemma-4-31B-it-8bit` and `Qwen3.8-27B-MLX-8bit`, `4/5 match=True` + known `Moon`/`moon` tie on `gemma-4-26B-A4B-it-8bit`, and `vlm_parity_probe.py` `ok=true` on `Qwen3.8-27B-MLX-8bit`.) NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (`puppeteer-core` removed in `v2.0.240`) | 2026-11-22 |
| v2.0.267 Fix cross-worker `There is no Stream(gpu, N) in current thread` crash & 1 ms AnyIO `CancelScope` false worker quarantine (`prefix_cache.py`, `vision_feature_cache.py`, `gemma4_runtime.py`, `streaming_utils.py`, `messages_api.py`, `sharp_edges.md`) | unit + contract `1831 passed, 2 subtests passed` on `.venv` + `23/23` in `test_streaming_executor_pool.py` & `test_prefix_cache_and_b1_runner.py` on live `mlx 0.32.5` overlay; `scripts/chain_probe.py` `5/5` hops `match=True`, `restored=reused`, `cause=None` on `Qwen3.5-0.8B-MLX-8bit` and `Qwen3-0.6B-8bit-mlx` (26B/31B sliding class skipped while `:42193` server shared GPU); `check_version_sync.py`, `guard_stable_channel.sh`, `vendor_frontend.py --check` (`marked` `18.2.0` / `dompurify` `3.4.18` match manifest; `Behind: marked`), and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (harness pending migration since `v2.0.240`) | 2026-11-21 |
| v2.0.266 Simplify `heylookllm key [status\|create\|clear]` to plain mode-600 `~/.heylook/api_key` with zero `op` calls or sidecar files (`auth.py`, `server.py`, `test_access_gate.py`) | unit + contract `1829 passed, 2 subtests passed`; `check_version_sync.py`, `guard_stable_channel.sh`, and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (harness pending migration since `v2.0.240`) | 2026-11-21 |
| v2.0.265 `heylookllm key [status\|create\|sync\|clear]` CLI with 1Password master copy + unattended-boot mode-600 `~/.heylook/api_key` (`auth.py`, `server.py`, `test_access_gate.py`) | unit + contract `1835 passed, 2 subtests passed`; live loopback probe against `:42193` confirmed `401` unauthenticated, `200` with `x-api-key`, and `403` cross-origin `POST`; `check_version_sync.py`, `guard_stable_channel.sh`, and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (harness pending migration since `v2.0.240`) | 2026-11-21 |
| v2.0.264 Always-on state-changing `Origin` / `Sec-Fetch-Site` (`cross-site`/`same-site`) `403` guard + `tailscale serve` `X-Forwarded-Host` recognition + `Content-Security-Policy: frame-ancestors 'self'` (`auth.py`, `host_check.py`, `test_access_gate.py`) | unit + contract `1825 passed, 2 subtests passed`; `check_version_sync.py`, `guard_stable_channel.sh`, `vendor_frontend.py --check` (`marked` `18.2.0` / `dompurify` `3.4.18` match manifest; `Behind: marked`), and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (harness pending migration since `v2.0.240`) | 2026-11-21 |
| v2.0.263 Single app-wide ASGI access gate (`auth.AccessGateMiddleware`, `auth_api.py`, `frontend/login.html`, `frontend/js/login.js`, `/health`, `/v1/admin/config` `access` view, `#/perf` + drawer **Sign out**, `batch-labeler` & live harness key support, `test_access_gate.py`) | unit + contract `1760 passed, 2 subtests passed`; `apps/batch-labeler` `65 passed`; `node --test tests/e2e/embed-kit.test.mjs` `11/11`; `node --check` clean on frontend/E2E JS modules; `check_version_sync.py`, `vendor_frontend.py --check` (`marked` `18.2.0` / `dompurify` `3.4.18` match manifest; `Behind: marked`), and path-privacy scan clean. NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E (harness pending migration since `v2.0.240`) | 2026-11-21 |
| v2.0.262 B=1 runner MTP & non-drafting standby `end_thinking_criteria` fixes (`b1_runner.py`) | unit + contract `1716 passed, 2 subtests passed` (`test_b1_runner_standby_end_thinking_criteria_not_enforced_until_triggered`). NOT run: `tests/smoke/`, `tests/eval/`, `scripts/perf_ab.py`, browser E2E | 2026-11-21 |
| v2.0.261 Audit & hardening of B=1 runner / `PrefixCacheStore` (MTP natural-EOS `[prompt + gen]` commit, `memory_reserve_bytes` headroom guard, standalone `KVCache` slice compaction, `config.json` EOS union, truthful `describe_observed()`), plus clean PyPI `pyproject.toml`/`uv.lock` (`mlx-vlm>=0.8.0`) & unified local pure-Python overlays (`scripts/sync_overlay.py`, `mlx_overlay.py`) | unit + contract `1715 passed, 2 subtests passed` on BOTH clean PyPI `.venv` (`mlx 0.32.4`, `mlx-vlm 0.8.0`) AND active canonical overlays (`~/.heylook/mlx/overlay` `0.32.5.dev20261119+27105c17` + `~/.heylook/overlays/mlx-vlm` `0.8.0 @ 392052b443`); isolated `:8991` `dev_server.sh` zero-config auto-discovered both overlays, reported `runner=b1_runner` / `reuse_mode=cow_prefix` / `image_reuse=True` on `/v1/admin/models/gemma-4-26B-A4B-it-8bit`, and ran full 3-arm live `tests/smoke/run.py`: **`PASS 92/92`, `7 skipped`** (`mlx-text` `Qwen3-0.6B-8bit-mlx`, `mlx-vision` `gemma-4-26B-A4B-it-8bit`, `gguf` `JonathanColetti_Qwen3.8-27B-Uncensored-GGUF`; uncovered: MLX thinking depth, `mlx-text` vision, `mlx-vision` thinking block on short prompt & `new_image_set`, `gguf` audio); `scripts/chain_probe.py` on `gemma-4-26B-A4B-it-8bit` 4/5 `match=True`, `restored=reused` (`extend-3` known `Moon`/`moon` MoE tie); `scripts/vlm_parity_probe.py` on `Qwen3.5-0.8B-MLX-8bit` `ok=true` (`feature_cache_hit=true`, `equals_cold_run=true`); `check_version_sync.py`, `guard_stable_channel.sh`, and `vendor_frontend.py --check` (`marked` `18.2.0` / `dompurify` `3.4.18` match manifest; `Behind: marked`) clean. NOT run: `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-20 |
| v2.0.260 Zero-config canonical `~/.heylook/mlx/overlay` discovery (`mlx_overlay.py`, `server.py`, `mlx_pipeline_worker.py`, `build_mlx.py`) | unit + contract `1704 passed` on `.venv` (`tests/unit/test_mlx_overlay.py` + `tests/unit/test_build_mlx.py`); subprocess `import heylook_llm.server` confirms `mlx` stays unimported before bootstrap; `scripts/build_mlx.py --status` confirms canonical `~/.heylook/mlx/overlay` (`14dc9c67` + `#4890@cb85ea95` + `#4826@d5467515` -> `0.32.5.dev20261119+27105c17`, `auto`, `.venv -> 0.32.4`); isolated `:8991` `dev_server.sh` launched without `PYTHONPATH` or `HEYLOOK_MLX_OVERLAY` logged canonical overlay startup and ran full 3-arm live `tests/smoke/run.py`: **`PASS 93/93`, `6 skipped`** (`mlx-text` `Qwen3 0.6B`, `mlx-vision` `Qwen3.5 0.8B`, `gguf` `Qwen3.8 27B`; uncovered rows: `mlx-text` & `mlx-vision` thinking depth, `mlx-text` vision checks, `mlx-vision` known `new_image_set` gap, `gguf` audio); `check_version_sync.py` clean; `scripts/vendor_frontend.py --check` (`marked` `18.2.0` and `dompurify` `3.4.18` match manifest; `Behind: marked` `18.2.1` available, not updated). NOT run: `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.259 Step-aligned `BufferedRotatingKVCache` (`256`), lazy pre-compaction rotating fallback (`capture_rotating_fallbacks_before_evict`), suffix-only warm text embeddings, recurrent `capture_lengths` checkpoints, & full 3-arm smoke | unit + contract `1685 passed` on PyPI `mlx 0.32.4` and `main` source overlay (`tests/unit/test_prefix_cache_and_b1_runner.py` 10 tests); `tests/contract/test_mlxvlm_surface.py` + `tests/unit/test_prefix_cache_and_b1_runner.py` `51 passed` on `main + #4890 + #4826` (`overlay-ultra`); `scripts/chain_probe.py` `5/5` hops `match=True`, `restored=reused`, `cause=None` on `gemma-4 31B` (`overlay-ultra`, MTP active) and `Qwen3.8 27B` (`overlay-ultra`, hybrid recurrent MTP active); `scripts/vlm_parity_probe.py` `ok=true` on `Qwen3.5 0.8B` (`overlay-ultra`, Case 1 `MATCH`, Cases 2-3 `NEAR-TIE` at tie threshold, `feature_cache_hit=true`, `equals_cold_run=true`); Phase 2B idle-GPU validation (`internal/claude/perf/mlx_main_2026-11-19/b1_runner_v259.jsonl`, `phase2b_results.md`, plus `max_tokens=4096` early-stop check, `mx.clear_cache()` A/B keeping per-request clear enabled, and `N`-sweep / QMM hardware floor) eliminates the rotating fallback CoW spike on both `gemma-4 31B` and `gemma-4 26B-A4B`; full 3-arm live `tests/smoke/run.py` **`PASS 93/93`, `6 skipped`** (`mlx-text` `Qwen3 0.6B`, `mlx-vision` `Qwen3.5 0.8B`, `gguf` `Qwen3.8 27B`; uncovered rows: `mlx-text` & `mlx-vision` thinking depth, `mlx-text` vision checks, `mlx-vision` known `new_image_set` gap, `gguf` audio); `check_version_sync.py` clean; `scripts/vendor_frontend.py --check` (`marked` `18.2.0` and `dompurify` `3.4.18` match manifest; `Behind: marked`, not updated). NOT run: `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.258 Thin `B=1` MLX runner (`b1_runner.py`), CoW `PrefixCacheStore` (`prefix_cache.py`), rotating rollback slack (`_ROTATING_SLACK_TOKENS`), deferred post-gen storage, & `BufferedRotatingKVCache` O(1) MTP rollback | unit + contract `1681 passed` on PyPI `mlx 0.32.4` and `main` source overlay (`tests/unit/test_prefix_cache_and_b1_runner.py` + `tests/unit/test_vlm_engine.py` + `TestOwnedGemma4Runtime`); `tests/contract/test_mlxvlm_surface.py` + `tests/unit/test_prefix_cache_and_b1_runner.py` `47 passed` on `main + #4890 + #4826` overlay (`overlay-ultra`); `scripts/chain_probe.py` `5/5` hops `match=True`, `restored=reused`, `cause=None` on `gemma-4 31B` (`overlay-ultra`, MTP active) and `Qwen3.8 27B` (`overlay-ultra`, hybrid recurrent `ArraysCache` `N-1`+`1` split with MTP active), while on `gemma-4 26B-A4B` `4/5` hops (`extend-0/1/2`, `edit`) match exactly and `extend-3` flips a single close tie (`"Moon"` vs `"moon"` at token 11) traced to a bit-exact `0.0` KV diff (`PrefixCacheStore` vs manual split) and an exact bitwise `20.0 == 20.0` MoE chunk-boundary tie with no cache store or rollback; `scripts/vlm_parity_probe.py` `ok=true` on `Qwen3.5 0.8B` (3/3 `MATCH`) and `gemma-4 26B-A4B` (`NEAR-TIE` Case 1 at margin `0.125`, Cases 2-3 `MATCH`, `feature_cache_hit=true`, `equals_cold_run=true`); sequential idle-GPU A/B (`internal/claude/perf/mlx_main_2026-11-19/bench_b1_runner_ab.py`, `b1_runner_results.md`, `HEYLOOK_B1_RUNNER=0` vs `1`) on both `gemma-4 31B` and `gemma-4 26B-A4B` confirms faster cold and warm TTFT (`warm_19`/`warm_58`/`warm_73` and `turn2_followup` hitting past the template boundary via rotating slack) alongside materially lower active and peak memory from single-buffer post-gen CoW sharing (`check_version_sync.py` clean; `scripts/vendor_frontend.py --check`: `marked` `18.2.0` and `dompurify` `3.4.18` match manifest, `Behind: marked`). NOT run: 3-arm live `tests/smoke/` (scheduled for Phase 2B), `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.256 MLX single-row batch APC restore (`PATCH_RESTORE_BATCH`) & `mlx 0.32.5` upgrade plan (`docs/project/plan_mlx_0325_upgrade.md`) | unit + contract `1668 passed`; `scripts/chain_probe.py` `5/5` hops `match=True`, `restored=reused`, `cause=None` on `gemma-4 31B` (`internal/claude/chain_probe/chain_gemma-4-31B-it-8bit_20261119-173158.json`), `gemma-4 26B-A4B` (`internal/claude/chain_probe/chain_gemma-4-26B-A4B-it-8bit_20261119-173244.json`), and `Qwen3.8 27B` (MTP drafting active on every hop; record path in `internal/claude/perf/apc_fixes_2026-11-19/diagnostics.md`); `diag_restore_batch.py` (`internal/claude/perf/apc_fixes_2026-11-19/`): ON vs OFF on `gemma-4 31B` concurrent with external server confirms lower `_merge_and_release_cache_rows` and first-chunk latency without double copies or serial eval syncs; `tests/smoke/run.py --arm mlx-text --arm mlx-vision` `PASS 66/66`, `5 skipped` (`mlx-text` `Qwen3 0.6B`, `mlx-vision` `Qwen3.5 0.8B`; thinking depth uncovered on both MLX arms; `gguf` arm narrowed out / uncovered while another `heylookllm` process was active); `scripts/vendor_frontend.py --check` (`marked` `18.2.0` and `dompurify` `3.4.18` match manifest; `Behind: marked`, not updated). NOT run: `gguf` smoke arm, `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.255 MLX APC rotating trim (`PATCH_STORE_CHECKPOINT`), `user_only` interior checkpoints + micro-delta guard, `VLMVisionStrategy` `depth=` system-prefix fix, & `APC_CHECKPOINT_ENTRIES` (`32`) | unit + contract `1667 passed`; `scripts/chain_probe.py` `5/5` hops `match=True`, `restored=reused`, `cause=None` on `gemma-4 31B` (`internal/claude/chain_probe/chain_gemma-4-31B-it-8bit_20261119-165150.json`), `gemma-4 26B-A4B` (`internal/claude/chain_probe/chain_gemma-4-26B-A4B-it-8bit_20261119-165238.json`), and `Qwen3.8 27B` (MTP drafting active on every hop; record path in `internal/claude/perf/apc_fixes_2026-11-19/diagnostics.md`); `apc_occupancy_probe_v2.py` on both gemma-4 models (`internal/claude/perf/apc_fixes_2026-11-19/`): rotating buffers trimmed to window, micro-deltas suppressed, `entries_cap=32`, and `user_only` shared prefixes hit on requests 2 and 3; `tests/smoke/run.py --arm mlx-text --arm mlx-vision` `PASS 66/66`, `5 skipped` (`mlx-text` `Qwen3 0.6B`, `mlx-vision` `Qwen3.5 0.8B`; thinking depth uncovered on both MLX arms; `gguf` arm narrowed out / uncovered while another `heylookllm` process was active); `scripts/vendor_frontend.py --check` (`marked` `18.2.0` and `dompurify` `3.4.18` match manifest; `Behind: marked`, not updated). NOT run: `gguf` smoke arm, `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e`, isolated live `over_ms`/prefill-intercept replay (deferred while external server process shared GPU) | 2026-11-19 |
| v2.0.254 gguf template engine-gap scan (`chat_template_files.llama_engine_gaps`) | unit + contract `1663 passed` (four new, the build pin ran against the build tree); scan over local templates: only the owner's pre-fix backups flagged, 14 of 15 embedded GGUF templates clean, 1 unparsed. NOT run: browser E2E (harness pending migration since v2.0.240), `tests/smoke/`, `scripts/perf_ab.py`, `tests/eval/` | 2026-11-19 |
| v2.0.253 live smoke (all three arms) and `gguf_probe.py` fix | `tests/smoke/run.py` `PASS 93/93`, `6 skipped` (mlx-text, mlx-vision, gguf covered; thinking depth uncovered on both MLX arms, depth-capable models not pinned), on v2.0.252's engine code; unit + contract `1659 passed`; `gguf_probe.py` with a `/word` prompt on a Qwen3.8 27B GGUF: a 500 before the template fix, both generations after. NOT run: `scripts/perf_ab.py`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.252 APC byte budget (`vlm_engine.APC_MEMORY_SHARE`) | unit + contract `1659 passed`; `chain_probe.py --model gemma-4-31B-it-8bit` `5/5` hops `match=True`, `restored=reused` (`internal/claude/chain_probe/chain_gemma-4-31B-it-8bit_20261119-134452.json`); APC occupancy probe before/after on both gemma-4 models (`internal/claude/perf/apc_budget_gemma4_2026-11-19/`). NOT run: `scripts/perf_ab.py`, `tests/smoke/`, `tests/eval/`, `tests/e2e` | 2026-11-19 |
| v2.0.251 unit + contract (`pytest tests/unit/ tests/contract/`) & static/sync guards | `1659 passed`; `scripts/vendor_frontend.py --check` & `scripts/check_version_sync.py` clean. NOT run: `scripts/perf_ab.py`, `tests/smoke/`, `tests/eval/`, `tests/e2e` | 2026-11-16 |
| v2.0.250 unit + contract (`pytest tests/unit/ tests/contract/`) | `1658 passed` | 2026-11-16 |
| v2.0.250 `scripts/chain_probe.py --model gemma-4-26B-A4B-it-8bit` | `5/5` hops `match=True`, `restored=reused` (`internal/claude/chain_probe/chain_gemma-4-26B-A4B-it-8bit_20261116-145810.json`) | 2026-11-16 |
| v2.0.250 live GPU checks (MTP + penalties on `31B`, `26B-A4B`, `ukisai_Swift-1.5-Qwen3.8-27b-mlx`) | Greedy & stochastic parity verified (`internal/claude/perf/gemma4_mtp_v20250_2026-11-16.md`) | 2026-11-16 |
| v2.0.249 Gemma 4 (`31B-it` & `26B-A4B-it` + MTP) lossless Leviathan rejection sampling (`samplers.py`, `gemma4_runtime.py`, `mlx_vlm_patches.py`), `_hoisted_8bit_qmv_kernel` `uint2` QMV loads, O(1) `_FastB1RotatingTransaction` (`_bind_speculative_verify_hidden`), and `llama.cpp` `fc504f91d` (`server-slot-sched.cpp`) cache-log sync | Full `tests/unit` + `tests/contract`: `1655 passed`; `vlm_parity_probe.py` `ok=true` on both `gemma-4-31B-it-8bit` (`gemma4_31b_v20249.json`) and `gemma-4-26B-A4B-it-8bit` (`gemma4_26b_v20249.json`: Case 1 `NEAR-TIE`, Cases 2-3 `MATCH`, `feature_cache_hit=true`, `equals_cold_run=true`); `chain_probe.py` all 5 hops (`extend-0..3`, `edit`) `match=True`, `restored=reused`, `cause=None` on both `gemma-4-31B-it-8bit` (`chain_gemma-4-31B-it-8bit_20261116-130430.json`) and `gemma-4-26B-A4B-it-8bit` (`chain_gemma-4-26B-A4B-it-8bit_20261116-130510.json`); bounded live throughput record in `internal/claude/perf/gemma4_mtp_v20249_2026-11-16.md`; `scripts/vendor_frontend.py --check` (`marked` `18.2.0` and `dompurify` `3.4.18` match manifest; `Behind: marked`, not updated). NOT run: `scripts/perf_ab.py`, `tests/smoke/`, `tests/eval/`, browser E2E (`e2e:render` / `e2e:chat` / `e2e:pages` pending harness migration after `v2.0.240` `puppeteer-core` removal) | v2.0.249 |
| v2.0.248 Vendored frontend library bump (`scripts/vendor_frontend.py --update`: `marked` `18.1.3` -> `18.2.0`, `dompurify` `3.4.17` -> `3.4.18`) | Full `tests/unit` + `tests/contract`: `1653 passed`; `node --test tests/e2e/embed-kit.test.mjs`: `11/11`; `scripts/vendor_frontend.py --check`: `marked` (`18.2.0`) and `dompurify` (`3.4.18`) current and match manifest; ESM import & custom `marked` renderer check (`18.2.0` / `3.4.18`). NOT run: `tests/smoke/`, `tests/eval/`, browser E2E (`e2e:render` / `e2e:chat` / `e2e:pages` pending harness migration after `v2.0.240` `puppeteer-core` removal) | v2.0.248 |
| v2.0.247 Gemma 4 Dense (`31B-it`) & MoE (`26B-A4B-it`) + MTP runtime optimizations (`providers/common/gemma4_runtime.py`, `mlx_vlm_patches.py` `PATCH_MTP_B1_WALK`/`PATCH_MTP_LEFT_PADDING`), nested-VLM APC media boundary fix (`vlm_engine.install_media_token_ids`), relaxed 40-hex `guard_stable_channel.sh` + `TestCarriedPatches` cleanup, and `mlx-vlm` (`e267ccf740b8`) + `uv.lock` sync | Full `tests/unit` + `tests/contract`: `1653 passed`; `vlm_parity_probe.py` `ok=true` on both `gemma-4-31B-it-8bit` (`gemma4_31b_v20247.json`) and `gemma-4-26B-A4B-it-8bit` (`gemma4_26b_v20247.json`: Case 1 `NEAR-TIE`, Cases 2-3 `MATCH`, `feature_cache_hit=true`, `equals_cold_run=true`); `chain_probe.py` all 5 hops (`extend-0..3`, `edit`) `match=True`, `restored=reused`, `cause=None` on both `gemma-4-26B-A4B-it-8bit` (`chain_gemma-4-26B-A4B-it-8bit_20261115-155048.json`) and `gemma-4-31B-it-8bit` (`chain_gemma-4-31B-it-8bit_20261115-155155.json`); `scripts/vendor_frontend.py --check`: `marked` (`18.1.3`) and `dompurify` (`3.4.17`) match manifest (`Behind: marked, dompurify`, not updated); decision record in `internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`. NOT run: `scripts/perf_ab.py` (deferred), `tests/smoke/`, `tests/eval/`, live browser `e2e:chat` / `e2e:pages` | v2.0.247 |
| v2.0.246 Gemma 4 single-row text mask fast path (`bind_text_masks` in `providers/common/gemma4_vision.py`), per-request `MLXModelConfig.draft_max_context`, `perf_ab.py` speculative `(info)` telemetry, and `llama.cpp` `3549c274dc` GGUF build-pin sync | Full `tests/unit` + `tests/contract`: `1633 passed`; `vlm_parity_probe.py --model gemma-4-26B-A4B-it-8bit`: `ok=true` (all 3 cases `NEAR-TIE`, `feature_cache_hit=true`, `equals_cold_run=true`); `chain_probe.py --model gemma-4-26B-A4B-it-8bit`: all 5 hops (`extend-0..3`, `edit`) `match=True`, `restored=reused`, `cause=None`; `perf_ab.py` (`ab_gemma4_26b_text_masks.json`, flagged contaminated by ambient desktop GPU load) + Done-vs-Leftover decision record in `internal/claude/perf/gemma4_customizations_2026-11-14.md`. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.246 |
| v2.0.245 Shared Gemma 4 vision customizations (`providers/common/gemma4_vision.py`: `bind_position_gather` + 3D/4D `trim_visual_padding` across `MLXProvider` and `mlx_embeddings`) and `loader_routing.drafter_target_hidden_size` in `ModelImporter._pick_mlx_drafter` for `gemma4_assistant` / asymmetric `dflash`/`dspark` pairing | unit + contract `1625 passed, 2 failed` (`93/93` in `test_embeddings.py`, `test_gguf_import.py`, `test_rule_paths.py`, `test_mlxvlm_surface.py`; the 2 failures are unrelated pre-existing GGUF build-sync drift in `tests/unit/test_gguf_non_causal_images.py` against local `llama.cpp` `3549c274dc` where `clip-impl.h` moved to `mtmd-impl.h` and `DRAFT_DSPARK` folded into `DRAFT_DFLASH`); `scripts/vlm_parity_probe.py` `ok=true` on `Qwen3.5-0.8B-MLX-8bit` and on converted `gemma-4-26B-A4B-it-8bit` both undrafted and paired with `gemma-4-26B-A4B-it-mtp` (`internal/claude/vlm_parity/gemma4_26b_undrafted.json`, `gemma4_26b_drafted.json`: `prompt_matches_mlx_vlm=true`, `feature_cache_hit=true`, `equals_cold_run=true`, `negative_control_images_differ=true`); `scripts/chain_probe.py` on `gemma-4-26B-A4B-it-8bit` drafted and undrafted all hops `match=true` and `restored=reused` (`internal/claude/chain_probe/chain_gemma-4-26B-A4B-it-8bit_20261114-150247.json`, `chain_gemma-4-26B-A4B-it-8bit_20261114-150336.json`); `scripts/perf_ab.py` vision customization and MTP runs recorded in `internal/claude/perf/ab_gemma4_26b_vision_opt.json` and `ab_gemma4_26b_mtp.json` (both flagged contaminated by ambient desktop GPU utilization with `foreign_start=[]`/`foreign_end=[]`: single-image vision `noise`, MTP faster on high-acceptance structured/code generation [measured] and overlapping on short/follow-up/vision prose, but slower on long-context multi-token `full_attention` verification and batch-cache vision/follow-up TTFT [measured]). NOT run: `tests/smoke/`, `tests/eval/` | v2.0.245 |
| v2.0.243 - v2.0.244 Video window default `"fps"`, `pick_content` duration-scaled frame budget, `/v1/embeddings` debug logging, `#/embeddings` simplified to Compare + Embedding Lab (interactive `<dialog>` video-window preview with sampled `frame_times` jump buttons, **Send to Embedding Lab** bridge, windowed video scoring in Embedding Lab, and retired `heylook` IndexedDB database swept at boot) | unit + contract 1624 passed; `node --test tests/e2e/embed-kit.test.mjs` 11/11; `test_frontend_storage_guard.py` 2/2. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.244 |
| v2.0.222 - v2.0.225: integration docs and the heylook-provider skill re-verified against a live 2.0.221 server; `mlx-vlm` pin `918763c6` -> `003311ec` with a `uv lock` upgrade (transformers 5.22.1, torch 2.15.0); MLX thinking-budget requests draft (mlx-vlm#2641); the #2356 carry rebound to `_merge_and_release_cache_rows` after upstream #2646 left it idle; gguf reasoning-end binds only with `reasoning_control`; one reasoning-end response shape; `/v1/capabilities` device name; `perf_ab` measures the follow-up turn's decode | unit + contract 1618 passed; `e2e:render` 109/109; `chain_probe.py` in-process on `Qwen3.5-0.8B-MLX-8bit` all hops match and restore; `perf_ab.py` before `36ad5191` vs fixed `12d4d1e8` `--workloads followup`: `followup_decode_tps` better, cold decode noise (`internal/claude/perf/ab_Qwen3.5-0.8B-MLX-8bit_20261104-112909.json`); live budget and reasoning-end drafting on the Qwen3.8 27b MLX MTP pair; live `/v1/embeddings` and reasoning-end checks on 2.0.221. NOT run: `tests/smoke/`, `tests/eval/`, live gguf reasoning-end, live browser `e2e:chat` / `e2e:pages` | v2.0.225 |
| v2.0.221 Live Group A verification probes: `scripts/vlm_parity_probe.py` on `Qwen3.5-0.8B-MLX-8bit` + `mlx_vlm.models.gemma4` `8dd77461` in-process check (`internal/claude/perf/vlm_parity_2026-10-30.md`), hybrid recurrent GGUF `draft-mtp` speculative decoding (`llama.cpp` `#31350`) on `unsloth_Qwen3.8-27B-UD-Q8_K_XL`, and 3-turn GGUF reasoning-preserve vs reasoning-strip prompt-cache reuse (`internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`) | `vlm_parity_probe.py` ok (`negative_control_images_differ=true`, `prompt_matches_mlx_vlm=true`, `feature_cache_hit=true`, `equals_cold_run=true`); `gemma4` `8dd77461` channels-last weight/image transposition checks green; GGUF `draft-mtp` active (`speculative.in_force=true`) with high acceptance on greedy and `temp=0.6`; GGUF multi-turn thinking cache reuse confirmed preserved through final assistant checkpoint when `reasoning_content` is kept vs pre-assistant rollback when stripped. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.221 |
| v2.0.218 / v2.0.219 Shared keyboard shortcuts (`frontend/js/hotkeys.js` wired into `app.js`, `chat.js`, `notebook.js`, `models.js`, `presets.js`), `engine.js` `template.caps` readable formatting, `--ctrl-h-*` CSS token sweep, `mlx_vlm_patches.py` (`PATCH_2356` & `PATCH_GDN_PACKED`) A/B on `Qwen3.5-0.8B-MLX-8bit` (`internal/claude/perf/mlx_vlm_patches_ab_2026-10-30.md`), and Phase 5 `bun run e2e:cost` A/B/A/B (`internal/claude/perf/paint_cost_2026-10-30.md`) | unit + contract 1615 passed; `e2e:render` 109/109; `PATCH_2356` confirmed faster on APC-restored single-row decode and suffix prefill. NOT run: `tests/smoke/`, `tests/eval/`, live browser `e2e:chat` / `e2e:pages` | v2.0.219 |
| v2.0.216 `engine.template.caps` (`TemplateFacts.caps`) for GGUF `/props` `chat_template_caps`, `GET /v1/admin/config/logs` + `#/perf` Observability config/log reader UI, cross-page nav busy indicator (`.nav-item--busy`), `--text-xs` / `--ctrl-h-*` tokens in `:root`, and `render.mjs` E2E checks for `button.thinking__end` and `#/perf` Observability | unit + contract 1615 passed; `e2e:render` 108/108; `e2e:cost` control pair run (`internal/claude/perf/paint_cost_20261030-200825.json`, contaminated under active session load, no verdict). NOT run: `tests/smoke/`, `tests/eval/`, live browser `e2e:chat` / `e2e:pages` | v2.0.216 |
| v2.0.215 Live mid-stream "End thinking" control (`POST /v1/conversations/{id}/generate/reasoning-end`, `POST /v1/requests/{id}/reasoning-end`, GGUF `reasoning_control` + `/v1/chat/completions/control`, MLX standby `ThinkingBudgetCriteria`, Chat UI `button.thinking__end`), GGUF `/props` `chat_template_caps` (`#31271`), `ModelConfig.kind` + `GGUFModelConfig` derive-at-load (`modalities` + `supports_thinking`), `MemoryManager` baseline spine forwarding, and Phase 5 streaming `text-wrap: wrap` + `html.tab-hidden` animation pause | unit + contract 1614 passed; `e2e:render` 106/106. NOT run: `tests/smoke/`, `tests/eval/`, live browser `e2e:chat` / `e2e:pages` | v2.0.215 |
| v2.0.214 `mlx-vlm` `918763c6` & `llama.cpp` `a34de8618` (build 12015) convergence (`vlm_engine.capture_lengths` + `install_capture_policy` `extra_hash`/`stable_prefix_len`), bundled MLX MTP drafter auto-discovery (`loader_routing.has_bundled_mlx_mtp`, `model_importer._pick_mlx_drafter`, `mlx_describe._speculative`, `MLXProvider._spec_in_force`), `LiquidAI/d1` (`D1Model`) scan refusal (`_is_decision_checkpoint`), `pytest` 9.2.0 `starlette.datastructures.State` fixture teardown fix, and 2026-10-30 5-track roadmap refresh in `TODO.md` | unit + contract 1610 passed. NOT run: `tests/smoke/`, `tests/eval/`, live browser `e2e:chat` / `e2e:pages` | v2.0.214 |
| v2.0.213 dark mode Phase 4 Step 5 (phone chat-bar compact readout line `button.chat__readout` showing runtime, context, cold state, cache reuse, tok/s, preset and system-prompt state without a tap, expanding `.chat__bar-detail` + `#chat-engine-panel` on tap) + audio attachment E2E check in `render.mjs` | unit + contract 1607 passed; `e2e:render` 106/106 in both light and dark. NOT run: live browser `e2e:chat` / `e2e:pages`, on-device iPhone check | v2.0.213 |
| v2.0.212 dark mode Phase 4 Steps 3 & 4 (phone top-bar navigation `#phone-nav` with segmented control + trailing gear, `.chat__settings-btn` hidden on phone, two-row capsule composer `.chat__composer` with `360pt` field width at `402pt` and icon Send/Stop button) | unit + contract 1607 passed; `e2e:render` 105/105 in both light and dark; `.chat__messages` `clientHeight` rises `+11px` (`569px -> 580px` at `390x844`, `599px -> 610px` at `402x874`, clearing the `>= +5px` gate) and textarea width is `360pt` at `402pt` (clearing `>= 260pt`). NOT run: live browser `e2e:chat` / `e2e:pages`, on-device iPhone check | v2.0.212 |
| v2.0.211 Tier 1 backend/probe quick wins (`block_system_content_warning` in `chat_template_files.py` and `template_info.py`, bilateral near-tie detection in `scripts/vlm_parity_probe.py`, single-pass `_iter_root_gguf_files` cache in `model_importer.py`, and `perf_ab._timed` GGUF stream test in `test_perf_ab_verdict.py`) | unit + contract 1607 passed. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.211 |
| v2.0.210 Distributed Track 1.1/1.2/1.3 (Rank-0 speculative decoding across pipelined MLX ranks via `CMD_START_SPEC`/`CMD_COMMIT_SPEC`/`CMD_ABORT_SPEC`, live worker Metal working-set ceilings in `ping`/`prepare_model` and `ram_fit.fit_for_config`, GGUF `describe_observed()` `rpc` fallback status, `MLXModelConfig.pipeline_ratios` `ui="advanced"` with numeric array support in `model-config.js`) + project roadmap refresh | unit + contract 1605 passed; `e2e:render` 105/105. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.210 |
| v2.0.209 Daemonized multi-Mac distributed inference (`scripts/mlx_pipeline_worker.py --daemon`, `scripts/worker_node.py`, bidirectional shard/metadata heal and `[scan].folders` sync, APC prefix snapshot/restore sync across ranks, `ram_fit`-gated single-node auto-fallback, frontend `pipeline`/`rpc` engine summary) | unit + contract 1601 passed; `e2e:render` 105/105; live browser `e2e:chat` 56/56 (1 skipped) and `e2e:pages` 33/33 on `Qwen3.5-0.8B-MLX-8bit`. NOT run: `tests/smoke/`, `tests/eval/` | v2.0.209 |
| v2.0.208 Distributed GGUF (`ggml-rpc`, `rpc`, `tensor_split`) + asymmetric MLX pipeline sharding (`mlx_pipeline.py`, `pipeline_ratios`, `pipeline_peers`, `MLX_METAL_FAST_SYNCH=1`) + 8-row packed Gated DeltaNet Metal kernel (`PATCH_GDN_PACKED`) | unit + contract 1595 passed; `e2e:render` 105/105; `scripts/build_llama.py` (`llama-server` + `ggml-rpc-server` at `2280f0fd1`); 2-rank `mlx.launch -n 2` greedy parity on `Qwen3.5-0.8B-MLX-8bit`; live 2-Mac Thunderbolt Bridge smoke on both GGUF `ggml-rpc` (`unsloth_Qwen3.8-27B-UD-Q8_K_XL`, `--tensor-split 20,80`) and MLX asymmetric ring pipeline (`Qwen3.5-0.8B-MLX-8bit`, `ratios=[0.8, 0.2]`). NOT run: `tests/smoke/`, `tests/eval/` | v2.0.208 |
| v2.0.207 MLX text/image interleaving + GGUF flash_attn default (`on`) + GGUF prompt-cache & checkpoint defaults (`cache_ram_mb`, `checkpoint_min_step`, `ctx_checkpoints`, `cache_reuse`) + `sensenova_u1` non-causal projector entry | unit + contract 1576 passed; `e2e:render` 105/105; `vlm_parity_probe.py` ok on `Qwen3.5-0.8B-MLX-8bit` (`prompt_matches_mlx_vlm=true`, `equals_cold_run=true`, `feature_cache_hit=true`); `perf_ab.py` on `unsloth_Qwen3.8-27B-UD-Q8_K_XL` (`on` vs `off`, 3 rounds x 3 reps, `short,vision`, record in `internal/claude/perf/ab_unsloth_Qwen3.8-27B-UD-Q8_K_XL_20261024-184514.json`); all 25 discovered models in scan folders validated with aligned sidecars. NOT run: live browser `e2e:chat` / `e2e:pages`, `tests/smoke/`, `tests/eval/` | v2.0.207 |
| v2.0.232 - v2.0.241 Unified `#/embeddings` workbench (`frontend/js/pages/embeddings.js`, `frontend/js/embed-kit.js`: Compare, Media Finder, Embedding Lab, windowed video embeddings, `engine.embedding.limits`), unified browser storage (`frontend/js/storage.js`, `tests/unit/test_frontend_storage_guard.py`), standalone embedding apps retired, and `tests/e2e/embed-kit.test.mjs` | `node --test tests/e2e/embed-kit.test.mjs` 11/11; `test_frontend_storage_guard.py` green; three-arm smoke (`tests/smoke/run.py`, 93/93) + `tests/smoke/embeddings.py` green on MLX and GGUF EmbeddingGemma 2 | v2.0.241 |
| v2.0.205 / v2.0.206 Initial standalone Media Finder and Embedding Lab retrieval probe (now folded into `#/embeddings` in `v2.0.232` / `v2.0.240`) | `node --test tests/e2e/embed-kit.test.mjs` green; run live once in browser against MLX and GGUF EmbeddingGemma 2 on the sample set | v2.0.206 |
| v2.0.204 dark mode phase 4 step 2, second attempt (iOS text size on touch; the load settings and Load are one group that stays inside the bar's second line) | unit + contract 1542; `e2e:render` 105/105 light and dark, with the bar check now run on a cold model at three root sizes (it failed on the previous frontend at all three, alone); screenshots main vs branch identical in dark for 15 loaded-model views after an identical control pair. The owner's iPhone check PASSED the same day: unloaded model, default and largest Text Size, the bar and composer fit and Load stays on screen. NOT run: the live page suites | v2.0.204 |
| v2.0.203 REVERT of v2.0.202 (iOS text size on touch): the owner's iPhone check found the Load button cut off at the right of the chat bar's second line with a cold model | unit + contract 1542 on the reverted tree; `frontend/` and `tests/e2e/` are byte-identical to v2.0.201, whose `e2e:render` result stands (104/104 light). The miss reproduced in phone emulation at 402pt: Load sits inside the strip at the old root size and past its right edge at the new one | v2.0.203 |
| v2.0.202 dark mode phase 4 step 2 (on touch the root takes iOS's body text style; touch fields `max(16px, 1rem)`) | unit + contract 1542; `e2e:render` 105/105 light and dark, including the new layout check at the two iOS root sizes; against the previous frontend that check fails and nothing else does. NOT run: anything on a device. Chrome drops the keyword, so whether WebKit applies it and the Text Size setting moves the page is OPEN until the owner's iPhone check | v2.0.202 |
| v2.0.201 the paint-cost probe (`bun run e2e:cost`, dark mode plan Phase 5 step 1; no app code changed) | unit + contract 1542; `e2e:render` 104/104 light after `render.mjs` gained its exports; the probe's gate: a control pair NOISE on every counter, a planted per-frame painter DIFFERS on every counter but wall time (local record in `internal/claude/perf/`). NOT run: `e2e:render` under dark for this change; anything on a device (the probe is a Chrome proxy by design) | v2.0.201 |
| v2.0.200 dark mode phase 4 step 1 (on-grid spacing literals become `--space-N` tokens, no visual change) | unit + contract 1542; `e2e:render` 104/104 light and dark; expanding the tokens back reproduces the previous `app.css` text; page screenshots from the render suite's stub store identical before and after in both themes, with a control pair of the base commit identical first and a one-token mutant differing in every view. NOT run: the live chat and pages suites; anything on a device | v2.0.200 |
| v2.0.199 phase 3b fixes from the owner's device pass (typed value commits as typed; debounced write keeps its target; Save sheet order and arm; editor safeguard) | unit + contract 1542; `e2e:render` 104/104 light and dark; live chat 56/56 (1 skipped) and pages 33/33 on Qwen3.5-0.8B (mrgreen). The owner's controlled repro on the iPhone (blur-then-save stores the value, straight-to-save did not) is the WebKit confirmation of the cause; the fix itself is unverified on a device | v2.0.199 |
| v2.0.198 dark mode phase 3b (preset manager: Presets page, two-verb drawer) | unit + contract 1542 (mrgreen, rebased tip); `e2e:render` 101/101 light and dark; live chat 54/54 (1 skipped, depth model) and pages 33/33 on Qwen3.5-0.8B. NOT run: on-device; Update X on the notebook live (shared code, covered in render and chat); gguf arm | v2.0.198 |
| v2.0.194 to v2.0.196 dark mode phase 3 items 1, 2, 3, 5 (Home Screen app, Increase Contrast tokens, text wrapping, themed desktop picker) | contract test for the manifest and icon routes; the contrast test with the prefers-contrast overlay; `e2e:render` light and dark after the picker CSS (see the Phase 3 row on the plan's task board for the figures). NOT run: on-device (Home Screen launch, Increase Contrast, the open picker in Safari 27) | v2.0.196 |
| v2.0.193 dark mode phase 2 (Safari and shell fixes) + v2.0.192 light control borders | unit + contract 1503 (mrgreen, on the rebased branch); `e2e:render` 106/106 light and dark; page suites under `E2E_COLOR_SCHEME=dark`: chat 53/53 (1 skipped, needs a depth-capable model), pages 32/32, on Qwen3.5-0.8B. The chat suite had been red since v2.0.175 (label lookup; fixed in the harness, same commit span). NOT run: anything on a device (focus zoom, bar tint, landscape, drawer focus in WebKit, tail-follow in Safari 27): the on-device row on the plan's task board | v2.0.193 |
| v2.0.191 dark theme (Lamplight tokens; `docs/project/plan_dark_mode.md` Phase 1) | unit + contract green; `E2E_COLOR_SCHEME=dark bun run e2e:render` 105/105; screenshots of every page and both drawers in light and dark against a static copy with `/v1` stubbed. NOT run: the page suites under dark, the iPhone check (both open on the plan's task board) | v2.0.191 |
| v2.0.190 Muse on MLX (recipient-channel reasoning parser) | unit + contract only. NOT run through heylook: any live generation on the MLX build, eval bank, smoke, `vlm_parity_probe.py`, `chain_probe.py`, e2e. In upstream mlx-vlm's own loop (pin `6ecadd76`), outside heylook, the 8-bit build answered text and three images correctly and ran with the publisher's assistant as a DFlash drafter; drafted and undrafted greedy text diverged on one prompt, undiagnosed | v2.0.190 |
| unit + contract | green (1439 passed) | v2.0.173 |
| v2.0.187 MLX speculative decoding | unit + contract 1455; in-process on qwen3.8 27b bf16 + MTP drafter: greedy ids identical undrafted / drafted cold / drafted restored; chain probe clean on it (drafted), Qwen3.5-0.8B, Qwen3-0.6B, gpt-oss-20b (two near-ties, as before). NOT run: perf_ab, smoke, eval bank, vlm_parity_probe | v2.0.187 |
| v2.0.188 #2356 carry per generator (follows the updated PR) | unit + contract 1456; chain probe clean on Qwen3.5-0.8B and on the qwen3.8 27b fine-tune + MTP (drafting recorded on every hop, fresh and restored); the retirement test confirmed red on the PR's code (PR head `52266aa7`, the re-signed `d9e21a0d`, same tree). NOT run: smoke, perf_ab, eval bank, vlm_parity_probe | v2.0.188 |
| mlx-vlm pin move to `fdcdaf46` (commit `9af89c0a`, no version bump) | unit + contract 1455. NOT run: smoke, `vlm_parity_probe.py`, `chain_probe.py`; the #2356 carry is unchanged and its retirement test stayed green | 2026-09-30 |
| v2.0.186 pin move (mlx-vlm `00093678`) + #2356 carry (v2.0.185) | unit + contract 1452 on both. NOT run: smoke, `vlm_parity_probe.py`, `chain_probe.py` (the carry is a cache change) | v2.0.186 |
| v2.0.175 / v2.0.176 | unit + contract 1439, e2e render 104/104; flash attention on/off A/B on the Qwen3.8 GGUF contaminated (no verdict; TODO) | v2.0.176 |
| v2.0.174 e2e on the Qwen3.8 GGUF (gguf arm) | chat 53/53 (cadence skipped, slow arm), pages 32/32; the new live depth-level check passes (levels match detection, a picked level changes the prompt, generates); chat 53/53 on Qwen3.5-0.8B | v2.0.174 |
| v2.0.173 live pass (settings drawer, override removed on the Qwen3.8 GGUF) | smoke 92/92 on gpt-oss-20b / Qwen3.5-0.8B / unsloth Qwen3.8-27B GGUF (now on its `chat_template.jinja`); e2e chat 53/53, pages 32/32 on Qwen3.5-0.8B; e2e render 103/103 | v2.0.173 |
| v2.0.170 pin move (mlx-vlm `990a0287`) | smoke 92/92 on gpt-oss-20b / Qwen3.5-0.8B / unsloth Qwen3.8-27B GGUF; parity ok on Qwen3.5-0.8B (near-tie as before); chain probe clean on Qwen3.5-0.8B, Qwen3-0.6B, gpt-oss-20b (two near-ties). Record in `internal/claude/pin_990a0287/` | v2.0.170 |
| `tests/smoke/` on `improve/2026-09-24` | green on all three arms (mlx-text Qwen3-0.6B, mlx-vision Qwen3.5-0.8B, gguf Qwen3.8-27B); the new system-prompt and back-to-A reuse checks fail on the base commit | improve/2026-09-24, merged as v2.0.121 |
| `bun run e2e:render` (model-free) | 98/98, including the thinking-depth control check | v2.0.95 |
| v2.0.166 live pass (mrpurple) | smoke 85/85 on the same three arms plus 39/39 on mlx-vision with Qwen3.8-27B-4bit (depth); vlm_parity_probe ok on Qwen3.5-0.8B (image case a NEAR-TIE at margin 0.0, as at v2.0.124); response_format 15/15 on Qwen3.5-0.8B, Qwen3.8-27B MLX and the unsloth GGUF (gpt-oss refused by design); live probe 51/52 over eight models (the miss: Qwen3.5-0.8B's thinking-off arithmetic, a model answer, not the path); e2e render 100, chat 53, pages 32; vendor libs current. Record in `internal/claude/release_2026-09-25/mrpurple/` | v2.0.166 |
| v2.0.151 live pass (mrpurple) | smoke 85/85 on gpt-oss-20b / Qwen3.5-0.8B / unsloth Qwen3.8-27B gguf, plus 39/39 on the mlx-vision arm with Qwen3.8-27B-4bit (depth); e2e chat 53/53 and pages 32/32; a live probe over eight models (every template source, every depth value, vision on and off thinking, image-plan, stop_sequences) all green. Record in `internal/claude/release_2026-09-25/mrpurple/results.md` | v2.0.151 |
| `tests/smoke/` (arms `mlx-text` / `mlx-vision` / `gguf` since v2.0.88) | 82/82 at v2.0.95 on `gpt-oss-20b-MXFP4-Q8-mlx`, `Qwen3.5-0.8B-MLX-8bit` and Qwen3.8-27B: depth covered on mlx-text and gguf (an offered value accepted, an unoffered one a 400 on gguf); a turn that adds a new image is the named known gap; audio uncovered on the arms picked | v2.0.95 |
| `scripts/vlm_parity_probe.py` | v2.0.124 (mlx-vlm 0.7.3, `ac737ef3`): ok on Qwen3.5-0.8B, the image case a near-tie at upstream margin 0.0. Before: MATCH on both cases, Qwen3.5-0.8B, against mlx-vlm's own loop. Earlier: Qwen-Image-2.1-PE-I21, Qwen3.5-27B-8bit, Qwen3-VL-32B at v2.0.55 | v2.0.124 / v2.0.88 (0.8B) |
| `tests/smoke/` gguf arm | green on `unsloth_Qwen3.8-27B-UD-Q8_K_XL`, all three reuse checks pass; audio UNCOVERED (the model declares none) | v2.0.84 |
| `bun run e2e` (chat + pages) | on the default gemma-4-26B-A4B: 84/84 at v2.0.95 (chat + pages). Earlier the same day: 83/84 at v2.0.92, the one failure fixed in v2.0.93 | v2.0.95 |
| MLX greedy chain probe (`scripts/chain_probe.py`) | v2.0.124 (mlx-vlm 0.7.3): Qwen3.5-0.8B matches and reuses on every hop. v2.0.92: gemma-4-26B-A4B and gpt-oss-20b pass every hop; Qwen3-VL-32B's extend-3 mismatched once and matched on rerun, the same hop and flap as its v2.0.86 record (a near-tie). v2.0.88: Qwen3.5-0.8B and Qwen3-0.6B pass. Records in `internal/claude/chain_probe/` | v2.0.124 / v2.0.92 / v2.0.88 |
| `bun run e2e:ios` | see `TODO.md` and the harness's own header | -- |
| `tests/eval/` (behavioural bank) | full bank on `Qwen3.5-27B-8bit-mlx` matches the W10 baseline at v2.0.86 (NOT re-run at v2.0.88). v2.0.88, stop/thinking/text on the text models: Qwen3-0.6B 6/6; gpt-oss-20b 2/4, the two failures are thinking-off text tasks with 10- and 30-token budgets that harmony's analysis channel uses up. Records in `internal/claude/w10/`. v2.0.91, thinking tasks: `thinking_requested_split` (now under a 256-token budget) passes on Qwen3.5-0.8B and gemma-4-26B-A4B; the one failure is Qwen3.5-0.8B's known two-image colour flap (`internal/claude/w7/eval_w7.jsonl`) | v2.0.91 / v2.0.88 / v2.0.86 |
| gguf runtime harness (`internal/claude/perf/harness/`) | Qwen3.8-27B, Muse-Glimmer-30B, DeepSeek-V4-Flash-Vision Q4: vision cost, system-prompt reuse, multi-turn cache reuse (correct on all three after the Qwen template fix), thinking levels, residency, flash attention, micro-batch. Findings in `docs/testing/gguf_runtime_audit_2026-09-23.md` | v2.0.64 build 11138 |

Thinking DEPTH is covered by pinning depth-capable models:
`--model mlx-text=gpt-oss-20b-MXFP4-Q8-mlx` and, since v2.0.151,
`--model mlx-vision=mlx-community_Qwen3.8-27B-4bit` (39/39 on the vision arm).

## Handoff -- start here (2026-10-30, v2.0.221)

**Group A Live Runtime Probes (`v2.0.221`: MLX `vlm_parity_probe.py` + `gemma4` `8dd77461`, GGUF Hybrid Recurrent `draft-mtp` Speculative Decoding `#31350`, and GGUF Multi-Turn Thinking Cache Reuse), Shared Keyboard Shortcuts (`hotkeys.js`) & `--ctrl-h-*` CSS Sweep (`v2.0.218` - `v2.0.219`), Observability UI & `EngineDescription.template.caps` (`v2.0.216`), Live Mid-Stream "End Thinking" Control (`v2.0.215`), and Upstream Convergence (`v2.0.214`).**
- **Group A Live Runtime Probes (`v2.0.221`)**:
  - **Track 1.5 (`internal/claude/perf/vlm_parity_2026-10-30.md`)**: Ran `scripts/vlm_parity_probe.py --model Qwen3.5-0.8B-MLX-8bit` on `mlx-vlm` `918763c6` (`ok=true`, `negative_control_images_differ=true`, `prompt_matches_mlx_vlm=true`, `feature_cache_hit=true`, `equals_cold_run=true`) and verified `mlx_vlm.models.gemma4` commit `8dd77461` (`Model.sanitize` channels-last weight transposition and `Gemma4ImageProcessor` 1px/3px PIL channels-last fix) in-process.
  - **Track 2.4 (`internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`)**: Verified `llama-server` build 12015 (`#31350` `checkpoint_interval` recurrent state rollback) with built-in `--spec-type draft-mtp` on hybrid recurrent `unsloth_Qwen3.8-27B-UD-Q8_K_XL` (`speculative.in_force = True`, high draft acceptance across both greedy and `temperature=0.6` generation).
  - **Track 2.5 (`internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`)**: Measured 3-turn thinking conversations on `unsloth_Qwen3.8-27B-UD-Q8_K_XL`, confirming that preserving `ChatMessage.thinking` as `reasoning_content` (`heylook` default + `--reasoning-preserve` and `supports_preserve_reasoning: true`) reuses the slot prefix through the prior assistant turn's final checkpoint, whereas stripping prior `thinking` causes immediate prompt divergence at `<think>\n\n</think>` and forces rollback to the pre-assistant checkpoint.
- **Shared Keyboard Shortcuts, `--ctrl-h-*` Token Sweep, & Runtime/Paint Benchmarks (`v2.0.218` - `v2.0.219`)**:
  - Added `frontend/js/hotkeys.js` (`mountHotkeysModal` + `registerPageHotkeys`) wired across `frontend/js/app.js`, `frontend/js/pages/chat.js`, `frontend/js/pages/notebook.js`, `frontend/js/pages/models.js`, and `frontend/js/pages/presets.js`: `Cmd/Ctrl + Enter` triggers Chat Send or Notebook Generate, `Escape` stops an active stream or closes open bar/preview/config/editor/dialog overlays, and `?` (outside editable fields) toggles a `<dialog class="hotkeys-dialog" closedby="any">` shortcut sheet with a Safari light-dismiss fallback (`render.mjs` 109/109).
  - Formatted `engine.template.caps` in `frontend/js/engine.js` (`factValue('caps', value)`) as readable capability names (`system role, tools, typed content`, or `none`) rather than raw JSON.
  - Swept all `28px`, `36px`, and `44px` control height/width literals across `frontend/css/app.css` to `var(--ctrl-h-sm)`, `var(--ctrl-h)`, and `var(--ctrl-h-touch)`.
  - Re-verified `mlx_vlm_patches.py` (`PATCH_2356` & `PATCH_GDN_PACKED`) on `mlx-vlm` `918763c6` (`internal/claude/perf/mlx_vlm_patches_ab_2026-10-30.md`): confirmed `PATCH_2356` remains essential on `qwen3_5` because `APCCoordinator.merge_rows` still wraps a lone restored row in `BatchKVCache`, causing `Qwen3_5Model.__call__` to hit its second `_is_single_row_batch_cache(fa_cache)` block on every decode token and invoke two synchronous CPU `.item()` calls per token. Updated `mlx_vlm_patches.py` comments accordingly.
  - Ran the Phase 5 `bun run e2e:cost` A/B/A/B probe comparing streaming `text-wrap: wrap` (`v2.0.215`) vs `text-wrap: pretty` and recorded the results in `internal/claude/perf/paint_cost_2026-10-30.md`.
- **Observability UI, `EngineDescription.template.caps`, & Cross-Page Activity Indicator (`v2.0.216`)**:
  - Surfaced `chat_template_caps` on `EngineDescription.template.caps` (`TemplateFacts.caps` in `src/heylook_llm/providers/contract.py`, populated as `observed` from `llama-server` `/props` on loaded GGUF models in `LlamaServerProvider.describe_observed()` and `not_applicable` on MLX in `mlx_describe.py`).
  - Added `GET /v1/admin/config/logs?stream={events|metrics}&limit={1..500}` (`src/heylook_llm/config_api.py`) and the **Observability** section on `#/perf` (`frontend/js/pages/perf.js`, `frontend/js/api.js`, `frontend/css/app.css`) with live `observability_level` and `observability_retention_days` controls plus an `events` / `metrics` JSONL log reader.
  - Added cross-page nav activity indicator (`heylook:chat-activity` custom event in `frontend/js/pages/chat.js` + `.nav-item--busy` on `#nav a[href="#/chat"]` and `#phone-nav a[href="#/chat"]` in `frontend/js/app.js` and `frontend/css/app.css`) and defined `--text-xs: 0.75rem`, `--ctrl-h-sm: 28px`, `--ctrl-h: 36px`, and `--ctrl-h-touch: 44px` in `:root` (`frontend/css/app.css`).
  - Verified with `uv run pytest tests/unit/ tests/contract/ -q` (`1615 passed`) and `bun run e2e:render` (`108/108 passed`).
- **Mid-Stream "End Thinking" Control & `/props` `chat_template_caps` (`v2.0.215`)**:
  - Added `POST /v1/conversations/{conv_id}/generate/reasoning-end` and `POST /v1/requests/{request_id}/reasoning-end`, backed by `AbortEvent.end_reasoning()` / `RequestRegistry.end_reasoning()`.
  - On GGUF, `LlamaServerProvider._build_payload` sets `reasoning_control: True` when thinking is enabled or resumed, and `_stream_chunks` binds `abort_event.set_end_reasoning_callback` on the first SSE frame carrying `"id"` to POST `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server`'s `/v1/chat/completions/control` (`#31390`). `_read_running_ctx()` also parses `chat_template_caps` (`#31271`) from `/props`.
  - On MLX, `mlx_provider._end_thinking_criteria` constructs a standby `ThinkingBudgetCriteria` when `thinking_budget_tokens` is unset; `vlm_engine.generate` keeps it out of `drafting_blocker` so speculative decoding runs unimpeded until `abort_event.pop_end_reasoning()` fires, then arms `budget_exceeded = True` and injects the closing `\n` + `</think>` sequence on the next two decode steps.
  - In the Chat UI (`frontend/js/pages/chat.js`, `frontend/js/streaming.js`, `frontend/js/api.js`, `frontend/css/app.css`), streaming `<details class="thinking"><summary>` headers render an inline **End thinking** button (`button.thinking__end`) on `thinking_budget`-capable models and hide it as soon as assistant response text starts arriving.
- **Model Registry `kind`, GGUF Derive-at-Load, & Phase 5 Paint Cuts (`v2.0.215`)**:
  - `ModelConfig.kind` (`"chat" | "embedding"`) derives automatically via `embedding_models.embedding_info` when omitted without polluting `__pydantic_fields_set__`, and `GGUFModelConfig._resolve_modalities_and_thinking` derives `modalities` and `supports_thinking` at validation time matching `MLXModelConfig._resolve_modalities`.
  - `MemoryManager.maybe_log_baseline()` forwards snapshots to `observability.record_event("memory_baseline", tier="metrics", min_level="standard")`.
  - Streaming messages use greedy `text-wrap: wrap` while `.message--streaming` is active and settle to `text-wrap: pretty` on completion; backgrounded tabs toggle `html.tab-hidden` on `visibilitychange` (`frontend/js/app.js`) to pause all CSS animations (`animation-play-state: paused !important`).
- **Upstream `mlx-vlm` `918763c6` & `llama.cpp` `a34de8618` Convergence (`v2.0.214`)**:
  - Updated `vlm_engine.capture_lengths` and `install_capture_policy` to match `mlx-vlm` `f4064e95` (`APCCoordinator.checkpoint_lengths` signature `extra_hash` / `stable_prefix_len` and `mgr.checkpoint_prefix_length` boundary folding).
  - Added bundled MLX MTP drafter auto-discovery (`loader_routing.has_bundled_mlx_mtp` delegating to `mlx_vlm.speculative.drafters.mtp_split`, `mlx-vlm#2457`), so `ModelImporter` self-pairs `draft_model_path = str(path)` when an MLX checkpoint carries `mtp.*` weights in its own shards and `mlx_describe` / `MLXProvider.describe_observed()` report `"built-in MTP head"`.
  - Refused `LiquidAI/d1` (`D1Model`) sequence-classification checkpoints during `ModelImporter.scan_directory` (`_is_decision_checkpoint`, matching `mlx-vlm` `c62dbf92`).
- **Distributed MLX & GGUF (`v2.0.208` - `v2.0.210`)**:
  - Model-agnostic asymmetric MLX pipeline sharding (`src/heylook_llm/providers/common/mlx_pipeline.py`), persistent worker daemon (`scripts/mlx_pipeline_worker.py --daemon`), and unified secondary-Mac supervisor (`scripts/worker_node.py`, managing both `ggml-rpc-server -c` on `:50052` and the MLX worker daemon on `:32423`).
  - Bidirectional missing-file heal during load (`prepare_worker_via_control_port`) and full `[scan].folders` catalog sync (`--sync-peer`).
  - Multi-turn APC snapshot/restore synchronization across MLX pipeline ranks (`CMD_SAVE_SNAPSHOT` / `CMD_RESTORE_SNAPSHOT`) and Rank-0 speculative decoding (`draft_model_path`) with lockstep `KVCache` + `ArraysCache` rollback (`CMD_START_SPEC` / `CMD_COMMIT_SPEC` / `CMD_ABORT_SPEC`).
  - Live worker Metal working-set ceilings in `ping`/`prepare_model` and `ram_fit.fit_for_config` (`worker_metal_working_set`), `ram_fit`-gated single-node auto-fallback on both MLX and GGUF (with `describe_observed()` reporting `rpc = "single-node (fallback)"`), and `pipeline_ratios` editable as `ui="advanced"` on the Models page.
- **Open Roadmap Tracks**: see [TODO.md](./TODO.md) ("2026-10-30 Roadmap").

## Earlier handoff (2026-09-26)

**Settings session (v2.0.172 - v2.0.176, owner-driven).** The sampler
drawer's thinking control is one knob built from the template, with the token
cap as its sub-row; new documents start as their preset or blank; the prompt
box has Clear; an override that hides a model's `chat_template.jinja` says so
(the Qwen3.8 GGUF's stale override was removed, a copy in
`internal/archive/chat_templates/`); a blank field's default source sits
under its name; gguf flash attention is off by default (on for a quantized V
cache). Live passes are in the table above. Open follow-ups: TODO.md, "From
the 2026-09-26 settings session". Everything since v2.0.171 is unsigned (the
1Password agent was down) and was pushed that way by the owner; re-signing
would mean force-pushing main, so it stays.

## Earlier handoff (2026-09-25)

**Next session (end of 2026-09-25, v2.0.170).** mlx-vlm is pinned to upstream
main `990a0287`, all checks green (verification table). Agreed order for the
remaining plan work: W10's upstream items first, each needing the owner's go
before anything is posted: (1) rebase the drafted captures/store-size PR onto
`990a0287`, re-check, show the owner, then file from the fork; (2) an issue
proposing a per-image vision key; (3) a nudge on Blaizzy/mlx-vlm#2356 at most.
W6 stays parked: its evidence (cache causes) is not persisted anywhere durable
(perf_collector's in-memory ring, or llama_server logs when file logging is
on). W11 only on evidence; W14 on the research track. Owner calls open in
TODO.md: MLX text/image interleaving, tools, notebook images. New gemma-4
weights exist locally, unconverted; conversion is optional.

**v2.0.168: the handoff list's owner calls, done.** Raw output view not built
(parity or neither; gguf findings in sharp_edges.md). Gzip cache removed. The
3 live-only tests replaced by smoke checks (presence-penalty A/B, unload
gives memory back; green on mlx-vision, not yet run on mlx-text or gguf) and
deleted. Borderline trim done (1451 -> 1438). Open owner calls are in
TODO.md's "Next session" list: one GZipMiddleware assertion, tools, notebook
images. The runtime-visibility plan has nothing left in-repo except gated
W6/W14 and optional W11; W10's remainder is upstream in mlx-vlm.

**v2.0.150 - v2.0.167 (`mrpurple` lead, `mrblue`): the three-phase plan the
owner approved is done.** Phase 1: one Messages-grammar streaming loop for
`/v1/messages` and chat (v2.0.153), `stop_sequences` on both routes,
`response_format` on both engines with thinking left free (v2.0.155; fits
the 2026-08-30 constrained-decoding ruling's opt-in form, see sharp_edges),
no default model (v2.0.150), gguf per-model sampler defaults. Phase 2: one
thinking control (v2.0.159, `depth.off` detected by rendering), exact
prompt-preview markers from the model's own tokenizer (v2.0.163; the
store-unstripped special-tokens design was set aside, reasons in TODO), the
panel names each default's source, Fit says Full res / Shrink. Pruning
(mrblue, v2.0.157 - v2.0.165): dead code removed, tests 1,658 -> 1,450 with
system-level replacements written first. Phase 3: a chat_template.jinja
winner reaches the MLX vision processor (v2.0.164), the `--model-id`
pre-warm is recorded (v2.0.166). All release checks green at v2.0.166
(verification table). **Start the next session from TODO.md's "Next
session" section**: the raw-output view (MLX buildable, gguf limited;
awaiting the owner's go), removing the static gzip cache (awaiting a yes),
the 3 live-only kept tests (one deletable now, two need smoke replacements
first), the 49 borderline tests (a mechanical trim plus a few owner keeps),
then tools and notebook images when the owner calls them.

**v2.0.143 / v2.0.145 (`mrpurple`).** Thinking levels come from the template
in force, and `engine.thinking.template` says which copy that is (a jinja
beside the weights, then the GGUF's embedded template or tokenizer_config).
Level names now come from the template's own normalized words. v2.0.145 fixed
the gaps that two frontend-vs-backend audits confirmed. Open items from those
audits, not yet done, are in `internal/log/log_2026-09-25.md` (mrpurple
section). v2.0.146 - v2.0.149 closed the rest of that list; mrpurple led and
mrblue took the gguf metrics and the dead params. e2e:pages, e2e:chat and
e2e:render are green on Qwen3.5-0.8B. Owed: `tests/smoke/` on all three arms
for v2.0.143 - v2.0.149. Waiting on the owner: stop_sequences, tools and
response_format on /v1/messages; the notebook's media and continuation;
per-model gguf sampler fields; the never-set fit `estimated`.

**Where things stand.** The runtime-visibility plan's workstreams are all
shipped or closed except the gated ones (W6 waits on W5 showing budget skips,
W14 on the steering research track, W11 is optional upstream work) and W10's
per-image vision key (an accepted known gap). This session, v2.0.135 -
v2.0.141, owner away, no server up (all live checks in-process):
- v2.0.135: qwen3_5 image conversations reuse vision features (the reworked
  form of the loop's reverted change); the cache keys by image content.
- v2.0.136: **W1 shipped**: `flash_attn`, the `load_setting` tag, `/reload`
  takes a JSON body (**breaking**: `?ctx_size=N` is gone, null = Auto), chat's
  load panel. The observed flash-attention auto is not yet checked on a live
  gguf spawn.
- v2.0.137: **the Host check** (DNS rebinding). **Owner: a client that reaches
  the server by a LAN DNS or VPN name needs that name in heylook.toml's
  top-level `allowed_hosts`** (IP addresses always pass).
- v2.0.138: every response echoes a valid `X-Request-ID`.
- v2.0.139: a template file swap marks a loaded model stale.
- v2.0.140: `/status` reports generations in flight on every engine.
- v2.0.141: fixes from an independent review. Every MLX vision model now
  takes mlx-vlm's cache kwargs (heylook's own `encode_image` call was wrong
  for three of the four models with one). gemma-4 vision diverges from
  mlx-vlm's own loop, and did before this session (TODO, gemma-4 item).
- **W12 done: both small, stay Python** (`internal/claude/w12/`).
- v2.0.142: vendored marked / DOMPurify current. v2.0.144: llama-server
  spawns at trace verbosity so flash attention's auto is `observed` (live
  load confirmed). Release checks run (owner-approved) and green: smoke on
  all three arms, browser e2e on the MLX default and the gguf arm; details
  in the v2.0.144 changelog entry. The E2E default model is now
  `Qwen3.5-0.8B-MLX-8bit` (owner): MLX gemma is parked until new weights.

## Handoff (end of 2026-09-24)

**Where things stand (latest first).** Evening, v2.0.124 - v2.0.129 (`mragents`):
- v2.0.128: MLX image sources refuse local file paths (data URLs and http(s)
  links only); v2.0.129: `uv.lock` upgraded (starlette 1.7, huggingface-hub
  1.33, mlx-audio 0.5.6, small bumps; mlx and the mlx-vlm pin unchanged).
- **mlx-vlm pin moved to upstream main** `ac737ef3` (0.7.3, includes #2328;
  owner: "the current latest commit"); `coderef/mlx-vlm` matches. Suite green,
  parity and chain probe ok on Qwen3.5-0.8B. Smoke green on all three arms on it.
- **Model pinning removed** (RLM was its last caller); protection of a model
  in use is the generating check and the gate, as before.
- **The partial inference API key removed** (owner: LAN-only, never set);
  the admin token stays. Inference is unauthenticated by design.
- **Hooks**: `scripts/hooks/git_add_guard.py` refuses broad staging; the
  config-edit hook had gone silent after the heylook.toml rename and now
  validates `heylook.toml`.
- The improvement run's record is archived; the qwen3_5 vision-feature
  re-apply is an owner yes, to be done the reworked way (`TODO.md`).

Late afternoon, v2.0.102 - v2.0.115,
two sessions on main (`mrblue`: the registry and spec decode; `mragents`:
agent docs and the loop profile) while `mropt`, the improvement loop, worked
on its own branch.
- **The improvement loop's branch merged as v2.0.121** (`improve/2026-09-24`,
  record in `internal/claude/improve/archive/runs-2026-09-24/`): the MLX prefix cache
  keeps more than the last request on checkpoint models (a system-prompt
  snapshot, its own capture rule, `APC_CHECKPOINT_ENTRIES` as store size
  alone), MLX images arrive in the order sent, an unreadable image is a 400,
  gguf counts as busy from the gate, and the cache clear empties the vision
  features. Upstream from the same run: Blaizzy/mlx-vlm#2356 (a restored
  qwen3_5 request decodes slower than cold; open, CI awaiting maintainer
  approval), evidence in a gist linked from the PR. Waiting on the owner:
  the qwen3_5 vision-feature change (TODO.md) and the run's security findings
  (TODO.md).
- **models.toml holds no per-model entries** (plan_registry_sidecars Phases
  0-4). A model's own settings live in `model.heylook.toml` in its folder
  (v2.0.111); only the models with a real override carry one (their context sizes, MiniMax-M3's
  `n_ubatch`, Qwen3.8-Flash-Next's `unset` of its drafter). The owner's
  pre-migration file is backed up in `internal/backups/`. `served_diff`
  (v2.0.107) showed nothing lost or gained; Muse-Glimmer's id is now its
  folder name. An admin edit writes the model's own file; materialization
  and the enable toggle are gone (v2.0.115). Only the daily server writes
  model settings; every other launcher runs read-only (v2.0.112).
- **Spec decode is on by default when a model ships a drafter** (owner
  decision; v2.0.108-109 docs). Discovery finds a drafter beside the
  weights, in an immediate subfolder, built into the weights, or in a
  neighbouring folder whose header names the same model (v2.0.110). At spawn
  a drafter gives way when the model fits live free memory only without it,
  logged as "short by N GiB" (v2.0.112); a drafter the build cannot load
  costs one retry, never the model (v2.0.113). Live, in-process: both
  Qwen3.8-27B builds run their built-in MTP head with drafting active.
  Qwen3.8-Flash-Next's `MTP/` drafter is a split-out head the build cannot
  load, so it serves without spec decode. The DeepSeek checks are item 0.
- DeepSeek-V4-Flash-Vision (Q8, Q4, ggml-org) runs at 384K context (owner:
  Think Max needs at least 384K), set in each model's own file.
- v2.0.102-106: `docs/loops.md`, the loop profile the improvement-loops
  plugin reads as part of AGENTS.md; no `modelzoo/` left in live code
  (`scripts/convert_gguf.py` needs `--dest`); the no-op model-path allowlist
  is gone; `perf_ab.py` removes its worktrees.

Afternoon, v2.0.98 - v2.0.101. The AGENTS.md split into `.claude/rules/`
(v2.0.96-97) was a docs session's, not the improvement loop's.
- v2.0.101 **W4 backend**: `POST /v1/models/{id}/image-plan` asks the
  resident engine what an image costs. Open: the frontend half, an owner
  call (see item 0).
- v2.0.100 **fix**: every MLX image prompt had been built off the model's
  format. Qwen had no `<|vision_start|>`/`<|vision_end|>` (its mRoPE then gave
  image tokens text positions) and gemma-4 had a stray space. It is now
  rendered by the template, identical to mlx-vlm's own rendering on all four
  local families. `vlm_parity_probe` now checks the prompt too.
- v2.0.99 **W3 done**: every template copy listed with its provenance, and
  "start an override from this". The gemma-4 templates show as modified
  since download.
- v2.0.98: `scripts/perf_ab.py` (speed and memory A/B, contamination-aware)
  and chain_probe's in-process near-tie verdict (`scripts/_inproc.py`).

Morning, v2.0.89 - v2.0.95:
- v2.0.93: `reasoning_content` now reaches the template on MLX vision
  models (see item 4).
- v2.0.94: W3's prefix-stability lint, on `engine.template.prefix_stable`
  and the template panel. Every served model passes.
- v2.0.95: **W2 shipped.** Thinking controls are detected from the in-force
  template (`engine.thinking`). `reasoning_effort` is sent under the
  template's own variable name, and a value the model does not offer is a 400.
  The hand-kept level list is gone. It was verified live on Muse and Qwen3.8
  (gguf) and on gpt-oss and Qwen3.5 (MLX), and smoke is 82/82 on all three
  arms.

Earlier the same day:
- v2.0.89 cleanup: the config `engines` tag is gone (it could only restate
  the config class once W10 left one engine per provider), and
  `effective_loader` became the bool `resolve_serves_vision`. Both were the
  owner questions from stage 3.
- v2.0.90, from an independent review of the W10 engine:
  - a cancel during MLX prefill no longer pins prefix-cache blocks;
  - a token mlx-vlm stops on but heylook's stop set lacks is no longer
    streamed as text;
  - the progress total now counts a prefix hit.
- v2.0.91 **W7 shipped**: a hard thinking budget on both engines, verified
  live on all three formats against same-seed controls
  (`internal/claude/w7/`). The eval split task now runs under the budget.
- v2.0.92 perf: every MLX request carried an identity logits processor (the
  floor's repetition penalty of 1.0), which forced a GPU sync in mlx-vlm's
  engine on every decode step. Found by the first throughput comparison of
  the W10 engine, which W10 itself never ran
  (`internal/claude/perf/throughput_2026-09-24/`).

**The plan, in order** ([plan_runtime_visibility.md](./plan_runtime_visibility.md),
"Sequencing"): W2 and W7 are done; W3 has its lint. Next, per the owner
(2026-09-24): `scripts/perf_ab.py`, the memory/timing A/B tool (W12's
instrument), then the chain probe's near-tie handling (in-process, fresh
forward at the divergence). Then the rest of W3 (sources list,
copy-to-override, the lint over every source), W4, W0 (Phase 0 `served_diff`
first), then W1. 8-bit KV waits for a larger MLX model and the tool's numbers.
Owner decisions for that: K and V independently on gguf already exist; on
MLX, mlx-vlm offers only both-at-one-width or TurboQuant per-side widths, not
one side left at f16.

**Open items, first things first:**

0. **Fixed (v2.0.131, `mropt`): gguf Save & Continue kept a trailing newline**
   on an edited thought (llama-server's echo of a closed thought keeps the
   template's framing newline). Found by the first gguf-arm browser run.
   **Registry and spec decode: done** (`mrblue`: `enabled` retired v2.0.119,
   `engine.speculative` v2.0.120, the config file is `heylook.toml` with its
   `[settings]` table v2.0.122). Left, per `mrblue`'s end-of-day list: live
   smoke on all three arms after today's provider and lifecycle changes (owner
   go), `engine.speculative` checked in a browser, the `memory` cache cause
   verified live, `scan_interval_seconds` now only meaning on/off (renaming it
   is the owner's call), and Qwen3.8-Flash-Next's `unset` until a llama.cpp
   build loads its split-out MTP head. The DeepSeek live checks are done: every DeepSeek build drafts when there
   is room, and Vision Q4 took the drop path ("short by N GiB") when there was
   not. Results are in the 2026-09-24 session log.
   **Environment (owner):**
   - Resolved later on 2026-09-24: no `models.toml` entry points at `modelzoo/`
     any more (checked against the local file), and the repo no longer names it
     outside `.gitignore` and dated history (v2.0.104). Not yet re-run: E2E on
     its default gemma-4 model, which earlier ran on `E2E_MODEL=Qwen3-0.6B-8bit-mlx`
     while the gemma-4 entries were dead.
   - W4 frontend: show a staged image's cost and resize to the planned size
     at send? The latter costs a round trip per image; the owner decides.

1. **235B long context: decided (owner, 2026-09-24): accept the finding; a
   larger MLX model comes later for optimizing.** The record follows. At f16 KV,
   `Qwen3-VL-235B-A22B-Instruct-4bit-mlx` answers the needle at ~32k tokens.
   At ~53-56k it fails mid-prefill with a Metal "Impacting Interactivity"
   command-buffer error, the OS GPU watchdog. It fails at the same point with
   a 4x smaller prefill chunk, so chunk size is not the lever. The failure
   comes back as a clean error and the server keeps serving. Evidence and
   options are in `internal/claude/w10/longctx_235b_2026-09-24/README.md`:
   - accept a ~50k ceiling on this model;
   - bring back a KV-quantization field for large models;
   - trace memory over one ~60k run first.
   Last night's "stuck" run is consistent with a long GPU-bound prefill.
2. **Upstream candidates (mlx-vlm), not filed; filing is the owner's call:**
   - `BatchGenerator.remove()` during prefill leaks APC block references
     (heylook now releases them itself);
   - any logits processor makes `_step` sync on `inputs.tolist()`;
   - `prompt_utils.apply_chat_template(return_messages=True)` drops every
     message key but role and content (heylook restores them itself);
   - the BPE detokenizer holds space-free text
     (`internal/claude/w10/mlx_vlm_bpe_detokenizer.md`).
3. **APC cold-miss cost is a known tradeoff, not a bug.** On a miss, heylook's
   first token trails mlx-vlm's own loop by a roughly fixed amount: the
   checkpoint splits and clones the W10 spike tuned for follow-up reuse. It
   matters on short prompts only. Any change goes through the chain probe;
   data is in the perf record above.
4. **Closed in v2.0.93: the "unexplained" Save & Continue E2E failure.**
   It recurred today, and replaying it through the API found the cause.
   mlx-vlm's message rebuild drops `reasoning_content`, so gemma-4's
   continued turn had no thought channel and degenerated. It is fixed on
   every vision-capable MLX model; the replays are in
   `internal/claude/continue_gemma/`.
5. **Eval task budgets vs harmony: settled (v2.0.134, owner).** Every task
   now gives at least `tasks.ANSWER_BUDGET`, so an always-reasoning model
   reaches its answer. gpt-oss's two thinking-off text failures have not been
   re-run under the new floor.
6. **Known gaps carried from W10:**
   - a new-image turn re-prefills;
   - Qwen3-VL image turns do not reuse;
   - gemma-4 vision is unverified on the v2.0.55 prefill path (owner:
     "another time").

## What landed 2026-09-23 (v2.0.65 - v2.0.77)

Started from "is llama-server built and spawned optimally for vision and
thinking models". The build was already right; what turned up was mostly
things happening where nothing could see them.

- The gguf runtime audit (a tracked record with no figures; the data is local
  JSON) and the approved runtime-visibility plan.
- **The unsloth Qwen3.8-27B's hand-placed chat template broke multi-turn prompt
  caching.** Stray blank lines from unguarded `{# #}` comments made every turn
  re-encode the previous image and re-process the previous reply. It was fixed
  with a `chat_template.heylook.jinja` override (operator file, outside the
  repo) and verified live. No other template on disk has the defect.
- Muse-Glimmer's wrong hand-written `supports_thinking` was removed from
  `models.toml`.
- The wiki became the documentation entry point, with a same-commit rule in
  `CLAUDE.md`. `CLAUDE.md` was rewritten plain, with its history moved to
  `docs/architecture/sharp_edges.md`.
- hookify was retired: the plugin had been disabled and all four rules were
  dead. They became a version-sync pre-commit guard, a `Field` keyword-default
  unit test (which found and fixed nine offenders) and a native `models.toml`
  PostToolUse hook in the tracked `.claude/settings.json`. The `.claude`
  allow-lists were pruned.
- Plan W8 + W9 (v2.0.70). A non-causal projector's images are capped at the
  micro-batch at spawn (a small table pinned by a test against the built
  tree's source, owner call over a build-time parser). The Metal residency
  keep-alive is set for the life of the process, after its idle CPU cost was
  measured on DeepSeek and judged negligible.
- The eval bank speaks `/v1/messages` again (v2.0.71): an adapter in
  `tests/eval/run.py`, no task redesign, no task dropped. `/eval-ab` is
  unblocked.
- `heylookllm import` and the admin `/scan` + `/import` routes retired
  (v2.0.72, owner call): every model lives in a watch folder. The served set
  is unchanged.
- Plan W13 (v2.0.73 - v2.0.77): one `engine` object on both model lists,
  replacing `effective_loader`/`context_length`/`context_running`; vendor
  sampling and context length behind the engine describers; one effective
  micro-batch function; background warming of the model-list derivation; and
  the UI renderer (a per-row Engine panel on the models page, an engine chip
  in chat). Capability inference moves with W2.

## What landed 2026-09-21 (v2.0.51 - v2.0.63)

Started from one question -- why Save & Continue refused conversations with an
image on MLX -- and followed what that path turned up.

- Save & Continue with image history on MLX; `/v1/messages` files a mid-thought
  resume as thinking.
- mlx-lm / mlx-vlm pins moved to current upstream.
- The vision path prefills the way mlx-vlm's own loop does and hands mlx-lm the
  last prompt token. The first generated token now gets the stop check, the
  logits processors, an exact `max_tokens` and the streaming detokenizer; image
  requests get `prefill_step_size`, prefill progress and mid-prefill cancel; no
  attention mask reaches the language model.
- Routes take their reasoning parser from one factory.
- Server-side batch inference removed (MLX-only; gguf never had one). RLM's
  `llm_query_batched` is a sequential loop.
- One MLX chat-template renderer; its silent fallback prompts are gone.
- Penalties count generated tokens only on MLX; an image request's reported
  peak memory includes its prefill.
- Vendored `marked` updated.

---

# History

Not refreshed. Each section is accurate as of the version in its heading.

## Handoff as it stood at v1.79.78 (SUPERSEDED -- kept for its e2e:chat diagnosis)

HANDOFF (next session start here): two things are open; neither blocks work.

1. **`uv.lock` stays dirty on purpose -- OWNER RULED 2026-08-29, do not
   re-raise.** The working tree carries an uncommitted re-resolution
   (mlx-vlm, transformers, tokenizers, huggingface-hub, pydantic) with no
   pyproject change. It is deliberately left uncommitted and unreverted. Two
   things follow, both worth knowing rather than acting on: `uv run` syncs
   from the working tree, so local checks run against THOSE versions rather
   than the committed lock -- a green suite here is evidence about the local
   resolution, not about what a clean checkout would install; and the file
   remains git-TRACKED (it must, `scripts/guard_stable_channel.sh` inspects
   its staged blob), so this is "leave the modification alone", never
   "gitignore it".

2. **`bun run e2e:chat` is 37/46 — the ROT is fixed, nine behavioural
   failures remain.** Three distinct rot causes have now been found and
   closed: the `body[data-page]` selector and the `Save` button rename
   (v1.79.41-.42), and the one that was doing the most damage — two checks
   asserting `system_prompt` off `GET /v1/conversations`, which stopped
   carrying it on 2026-08-26 (`3b44c61`). That third one was a CASCADE ROOT:
   the failing `waitFor` sat directly above `openDrawer(page)` ("leave the
   drawer open for the preset checks"), so every preset check after it failed
   on a missing panel. Also rewritten: the seeded-`max_tokens` check, which
   asserted a localStorage seed reaches the panel — untrue since v1.65-66,
   where chat hydrates from the document and `mergeKnown` rebuilds from empty,
   so adopting a document REPLACES the cache. It now asserts the stronger
   modern rule (a reload that re-seeds localStorage still shows the
   conversation's value).

   **What is left is NOT rot** and needs live browser inspection per test, not
   static analysis. Ruled out already for the preset chain: `.preset-drift`
   still exists and is labelled the E2E hook; `samplersMatch` compares
   field-by-field correctly; `preset-bar.js:404` does subscribe to
   `onSettingsChange`; panel inputs bind `change` and the helper dispatches
   `change`; and neither Temperature nor Max tokens carries a `note` that
   would break the helpers' exact label match. The nine:
   preset save/apply drift line not flipping (the chain root now), promptless
   preset not listed, two applied-preset chip checks, preset inheritance on a
   new conversation, preset delete, conversation switching, the mid-stream
   disconnect partial, and the image round-trip. Until they are diagnosed the
   suite is not a gate — and the app is still not implicated: `e2e:render`
   drives the same real `/v3` page at 102/102 including its uncaught-page-error
   check, and the generate-path rows pass server-side in smoke.

**CLOSED THIS SESSION** (were items 2, 3 and the standing product defect):

- **The gguf smoke arm is covered and needed no code fix.** The recorded
  failure was `llama-server exited with code 1`; the model's architecture is
  `qwen4exp` and the canonical llama.cpp build has since been rebuilt from a
  checkout that supports it. It now loads in seconds. Both conformance rows
  are covered live, across TWO models because no single served model
  exercises both: `google_gemma-4-E4B-it-qat-q4_0-gguf` covers audio and
  reports the thinking block UNCOVERED (that model returned none),
  `unsloth_Qwen3.8-27B-UD-Q8_K_XL` covers the thinking block and reports
  audio UNCOVERED (no audio modality). The handoff's diagnosis recipe was
  itself confirmed: raising `observability_level` above `off` produced the
  llama-server log the failure message said was missing.
- **`/v1/models` no longer over-reports `vision`.** The capability is derived
  through `effective_loader_for_config` -- the same resolver `MLXProvider`
  uses -- so the advertised capability and the provider's image guard agree
  by construction. See the changelog for why the two-rules shape was the
  actual defect.

## v1.79.66 -- one inference wire

The OpenAI-compatible `POST /v1/chat/completions` and `POST
/v1/batch/chat/completions` are removed, together with their SSE grammar
(`choices[].delta` chunks, the `data: [DONE]` sentinel, the `: keepalive`
comment) and the batch processing modes. `POST /v1/messages` is the inference
API (Anthropic Messages-conformant plus the documented heylook extensions);
`GET /v1/models` keeps its OpenAI-shaped list because v3 and the owner's other
project read it, and every other route stays. Reason: no v3 page had used the
OpenAI route since v1.74.0 and the owner's other project speaks
`/v1/messages`, so it was a second wire to keep conformant for nobody. The
same generation now has one grammar.

Consumers still written against the removed route, marked PENDING PORT at the
top of their READMEs and deliberately not ported yet (owner call: small,
later): `apps/batch-labeler/` and the `tests/eval/` bank. `scripts/benchmark.py`
also has a chat/completions arm. Server-side image downscaling went with the
route; resizing is the client's job on every surface.

## v1.79.41 -- the conformance work reviewed

Five findings across .37-.40, each re-verified against running code before
being touched. Two are worth carrying forward.

**The nested `source` spelling still 422'd for the clients it was added for.**
`_flatten_source` gated on key PRESENCE, and `source_type` is Optional in the
published schema, so a client generated from `/openapi.json` sends explicit
nulls beside the nested object and was rejected on the exact spelling the docs
recommend. **The obvious one-line fix was not sufficient** -- the `setdefault`
calls underneath test presence too, so repairing only the gate moved the
failure from the discriminator to the data and would have looked fixed. That
is the durable part: when a bug is "this code tests presence where it means
value", the same mistake is usually spelled more than once in the same
function.

**A test exempted the defect it was written for.**
`TestStopReasonHasOneMapper` waved through any string literal, so
`stop_reason = "length"` -- OpenAI's vocabulary on the Messages wire, the
precise 1.79.39 bug -- passed green as long as it was spelled as a literal.
An exemption written for one legitimate case (an explicit abort end-state)
admitted the whole class. Literals are now checked for membership.

Also: dropping the Clone confirm in .37 removed the double-tap coalescing the
arm had been providing as a side effect (two taps, two conversations, two
racing selects), now a re-entry guard rather than a resurrected confirm; and
two doc drifts of the same kind the release was about.

## v1.79.38-.40 -- the Messages API became Messages-conformant

Started as "write a doc so another project's agent can integrate", became a
conformance pass, then a review of that pass.

**What was wrong.** `/v1/messages` is Anthropic Messages-SHAPED and was not
Messages-CONFORMANT for three payloads, each failing silently for a client
written against Anthropic's spec: media blocks were flat where Anthropic
nests under `source` (so an Anthropic SDK request was a 422), thinking blocks
and their deltas named the field `text` where Anthropic names it `thinking`
(a conformant reader found the block and no content), and `stop_reason`
carried the provider's OpenAI `finish_reason` vocabulary. A fourth item that
had been called a divergence -- the absent `[DONE]` sentinel -- turned out to
be heylook being right; Anthropic has none either.

**What shipped.** Both media spellings accepted and normalized in the schema,
with `source` a DECLARED field so `/openapi.json` advertises it; both thinking
spellings emitted (v3's `streaming.js` reads `text`); Anthropic's stop
vocabulary through ONE table shared by both Messages-grammar routes.
`/openapi.json` also stopped lying: `version` had been hardcoded at 1.20.0
for ~60 releases, `custom_openapi()` dropped every tag description by never
passing `tags=`, and the narrative described a one-provider server.

**The instructive failure.** The `stop_reason` passthrough existed in TWO
modules; fixing `/v1/messages` left `/v1/conversations/{id}/generate` --
v3's own chat wire -- emitting `"length"` for one commit, with 1700 tests
green throughout, because every test asserted one path's behaviour and none
asserted the paths AGREE. A second instructive one: v1.79.39 added an
`error` stop reason on an UNTRACED claim that api.py set it, and copied that
claim into four documents before a review traced it and found the member
unreachable. These are DIFFERENT failures and it is worth not collapsing
them: the first is a second copy nobody looked for, caught by asserting the
two paths AGREE rather than testing each; the second is a mechanism asserted
without reading the line that would have refuted it. One test and one habit,
not one lesson.

**Docs.** New `docs/api_integration.md` for external consumers (the
`heylook-provider` skill in the owner's marketplace is its consuming-side
twin); spec §4 records the contract change; CLAUDE.md carries the mechanisms.
The remaining deliberate differences from Anthropic are enumerated in
api_integration.md, and that list is hand-maintained and has been wrong once.

## v1.79.36 -- branch code review acted on

A review of the whole `frontend` branch (73 files vs main) returned 15
findings; each was re-verified against the code before being touched, and one
was WRONG (v3 does not retry a blocked MODEL_BUSY for the duration of the run
-- `MAX_BUSY_RETRIES` is 3). Twelve acted on; see the CHANGELOG for the list.

The two most serious were both in the "runs outlive their response" family
that has produced most of this branch's bugs: the idle-unload re-check could
SIGTERM a gguf generation, and a finished run could pop a NEWER generation's
claim, leaving that run unstoppable while the conversation reported idle.

**Both open items were ruled on by the owner (v1.79.37): remove.** The Clone
button's `armedConfirm` is gone (only LOSS gates; disclosure instead), and so
is `scripts/migrate_conversations.py` -- the "NEVER write migration code" rule
stands unamended. Consequence worth knowing: opening an OLDER conversation
store with newer code now drops its tables with no prompt, no backup and no
escape hatch. Intended for this deploy (solo, no conversation data to
preserve); revisit only if that posture changes.

`uv.lock` is committed and clean. It was regenerated from the current
pyproject rather than adopting another session's pending `uv lock --upgrade`,
so its diff was the two dependency removals and no version movement. Checked
first: no local paths, no git pins, no source overrides.

## v1.79.31-.34 -- engine coverage COMPLETE, and the lifecycle findings closed

`docs/project/plan_engine_coverage.md` is fully shipped (phase 0 at .28, 1-2 at
.31, 3-4 at .34). All three engine arms run green live and every arm now has a
cheap model. The deferred chat.js lifecycle findings are closed at .32/.33.

**The release standard (Phase 4) is now in `CLAUDE.md`:** before a release
touching provider, loader, template or lifecycle code, `tests/smoke/` runs
green on all three arms, and an uncovered arm -- or an uncovered Phase 3
mechanism -- is NAMED in the changelog rather than passed over.

**Standing UNCOVERED gap, by design not oversight:** thinking DEPTH on both MLX
arms. The only served MLX model advertising `reasoning_effort` is
`gpt-oss-120b-MXFP4-Q8-mlx`, so covering it costs a 120B load. It reports
uncovered on every run.

## v1.79.31 -- engine coverage phases 1-2

`GET /v1/admin/models` now carries `effective_loader` per row, DERIVED from the
config so it answers for UNLOADED models -- the provider attribute is null
unless the model is resident, which is the opposite of what a harness choosing
engine arms needs. `tests/helpers/engines.py` is one classifier shared by
`tests/smoke` and `tests/eval` (eval's `fetch_models` is gone), and both
harnesses now REPORT which engines a run spanned, with `UNCOVERED`
distinguishing "no model served" from "served, none run". Two cheap deferred
review findings went with it (the smoke contract's unguarded `got["params"]`,
render.mjs's positional Apply/Update selectors).

**What it found immediately:** this machine serves exactly ONE mlx-lm model,
`gpt-oss-120b-MXFP4-Q8-mlx`. `Qwen3.5-0.8B-MLX-8bit` -- which
`plan_engine_coverage.md` named as the cheap text arm -- is **mlx-vlm**
(model_type `qwen3_5`, which mlx-vlm registers). So the mlx-lm arm costs a 120B
load today and will not realistically get run. Cheapest fix, recorded in the
plan: pin `loader = "mlx-lm"` on a small model. Worth doing before Phase 3.

## The 2026-08-28 arc (v1.79.20-.30, twelve commits)

Started from a bug report -- "my presets disappear, and updating one changed
every other one". Root-caused, fixed, and then the fixes were reviewed three
times and the reviews found more than the original bug did.

**What was actually wrong.** One preset was overwritten, not many: the select
pre-filled the save-as name, so picking a preset to LOOK at it aimed Save at
it. Everything else the report described was display: the drawer's system-prompt
box shows the DOCUMENT's prompt whatever the select says, so every preset
looked identical. The lost prompt is gone (overwritten in place, no history);
the owner declined a restore from the copy that existed.

**What shipped.** Guards on the destructive direction (v1.79.20-.22), then the
comprehension gap underneath: a scope line on the sampler panel, "settings
only" in the dropdown, a drift line that names which half moved (.25); the
disclosure that a run survives you leaving, and Update / Save-as-new replacing
one overloaded control (.26); disabled-with-reason and per-model caveats (.27).
A `docs/frontend_v3_user_guide.md` was written along the way and is what
exposed the rough-edge list the later work closed.

**What the reviews found that mattered more.** `stopStream` marked every stop
as user-initiated before knowing whether the server stopped anything, so a
COMPLETE generation reported "Stopped." -- re-opening a regression the
2026-08-13 review had closed from the other side. Underneath it, `finishGenerate`
was awaiting the server's own `generating` flag and discarding it, then
inferring the same fact from three client-side proxies. That inference was the
common cause of every lifecycle bug in .26-.29 and is now deleted (.30).

**Two owner rules changed.**
- The red-then-green rule is REMOVED from the repo entirely, carve-outs
  included (.23). It had been rejected once in 2026-08-17 as an undocumented
  habit, then written INTO the repo as policy, where it justified itself on
  every read. `CLAUDE.md`'s test section records that it was removed so it does
  not grow back.
- Live coverage is now per ENGINE, not per provider: `tests/smoke/` (.28) plus
  `docs/project/plan_engine_coverage.md`. The extensive post-v1.62.3 arc shipped 60+ commits
covering the complete Chat Orchestration & Reliability phases (0 through 2),
Schema v7 media-by-reference and true single-message deletion, the Messages
API Phase 3b consumer migration (no v3 page spoke /v1/chat/completions
after it), Q7 single-slot prompt-cache snapshot replacement (deleting radix),
v2 frontend deletion (v3 is the sole frontend, /v2 returns 404), port 8000
default, "show special tokens" wiring, iOS Safari scrolling/resume fixes,
and v1.79.7's frontend-v3 rendering & memory performance optimizations.

Two foundational contracts established in earlier arcs remain in force:
- **Only LOSS gates; cost is disclosed.** Choosing a model is choosing
  to pay for it -- gate only what destroys something (incompatible history
  media, overwriting prompts), disclose residency/costs inline.
- **The system prompt is an OVERRIDE BOX.** A preset owns a prompt and
  carries it; an empty prompt in a preset makes no claim and changes
  nothing.

NEXT, in order:
1. **Observability config & read surfaces** (P2, `observability.py` / v3 UI;
   TODO.md). Admin panel observability controls and a v3 `logs/*.jsonl` viewer
   page; consolidate `memory.py` legacy streams into the spine once verified.
   Promoted to the top: file logging is opt-in and OFF by default, so there is
   currently no way to look at what the spine records without leaving the app.
2. **Pre-warm load telemetry & lifespan ordering test** (P3, `server.py` / `api.py`;
   TODO.md). Startup `--model-id` load runs in server.py before the lifespan
   resolves `observability_level` from the DB, so telemetry is missing for
   pre-warmed loads. Needs settings resolution before pre-warm, and a contract
   test pinning that `log_startup_info()` runs strictly after
   `apply_runtime_settings()`. Pairs naturally with 1.
3. **mRoPE cache gate config override** (P3, `prompt_cache.py` / `models.toml`;
   TODO.md). The mRoPE cache gate keys on `_position_ids`/`_rope_deltas`
   attribute sniffing; add an explicit per-model `cache_reuse = true|false`
   config escape hatch in `models.toml` ahead of attribute sniffing.
   Live-verify extension reuse for quantized/rotating cache configs.
4. **Frontend post-cutover spec slimming & architecture docs cleanup** (P3;
   TODO.md). Slim `docs/frontend_v3_spec.md` down to §4 (the living API contract)
   + decision records now that v2 is deleted. Trim `config.md` and `mlx_provider.md`.
5. **At-rest database encryption** (P3 / future state, `db.py`; TODO.md).
   Optional 1Password / `op read` integration for DuckDB file encryption.

CLOSED THIS SESSION (was items 1-2): engine coverage, all phases; and the three
deferred chat.js lifecycle review findings. One correction worth carrying: the
`setRemoteGenerating` / `releaseStream` pair (.33) had **no reachable symptom**
-- the abort unwind is microtasks and the switch awaits a GET, measured, not
assumed. The fixes remove the invariant's dependence on that ordering; they did
not fix an observed bug, and the render check guarding it goes green either way.
`ABANDON.TEARDOWN` was NOT removed: `ABANDON_RANK` keys on it and it now has a
call site (the delete whose stop never reached the server), so it is documented
as the weakest claim rather than a dead path.

UPDATE 2026-08-25 (v1.62.4-v1.79.7, 60+ commits across multiple milestones, on branch `frontend`):

- **SOLID -- Frontend-v3 rendering & memory performance optimizations (v1.79.7)**:
  - Token Explorer (`explore.js`): $O(N)$ streaming via incremental `DocumentFragment` appending and in-place `.tok--selected` toggling (eliminated $O(N^2)$ chip rebuilds, >98% fewer DOM ops).
  - J-Space stability (`jspace.js`): Replaced array spreading in `Math.min`/`Math.max` with single-pass iterative loop (preventing stack overflow on >65k element matrices) + fast cell hover/marking lookup.
  - HTML escaping (`markdown.js`): Zero-allocation compiled regex replacement replacing DOM-based `createElement('div')`.
  - Image/audio previews (`chat.js`): `URL.createObjectURL(file)` lifecycle with deterministic revocation replacing multi-megabyte base64 strings in thumbnail DOM.
  - Layout decoupling (`app.css`, `utils.js`): `@supports (field-sizing: content)` for modern textarea auto-sizing bypassing forced layout reads; canonical CSS design tokens.
  - Module preloading (`index.html`): `<link rel="modulepreload">` for core shared modules.
- **SOLID -- "Show special tokens" display pref wired (v1.79.6)**:
  - Opt-in `show_special_tokens` request field on `POST /v1/messages` and `POST /v1/conversations/{id}/generate`.
  - Drawer display panel wired on chat & notebook; generation-time toggle preserves declared specials (`special: true`) from the model.
  - Wire hygiene: assistant-stored declared specials stripped before replaying as prompt turns to prevent control-token injection; request-schema parity guard (`test_request_schema_parity.py`) pinned wire consistency between the OpenAI and Messages APIs while both existed (the OpenAI route went in v1.79.66).
- **SOLID -- Raw HTML preservation in replies (v1.79.5)**:
  - Escaped raw HTML in model responses at the renderer so tags (e.g. `<d>tag</d>` or `<b and c>`) render accurately rather than being stripped by DOMPurify. Guarded by 4 model-free render checks.
- **SOLID -- Tab resume store sync & page lifecycle hooks (v1.79.2-v1.79.4)**:
  - `page.js` lifecycle grew `ctx.onHide()` and `ctx.onResume()` registering `visibilitychange` + `pagehide`/`pageshow`.
  - Chat re-adopts store state (conversations, presets, params, rows) when returning from background/bfcache on iOS Safari; prompt editor debounced writes flush immediately on hide/unload with `keepalive`.
- **SOLID -- iOS Safari scroll anchoring fix (v1.79.1)**:
  - Root-caused iOS hidden/displaced row bug on simulator: `.message` rows' `content-visibility: auto` caused layout displacement on WebKit due to lack of `overflow-anchor`. Gated on `@supports (overflow-anchor: auto)`; message editor close re-aims scroll at row.
- **SOLID -- Default port 8000 & security token hardening (v1.79.0)**:
  - Default server port changed from 8080 to 8000 (`DEFAULT_PORT = 8000`); README rewritten with operational gotchas.
  - `HEYLOOK_ADMIN_TOKEN` security gating extended to `/v1/admin/config`.
- **SOLID -- mRoPE prompt-cache gate & test runner fixes (v1.78.0-v1.78.2)**:
  - mRoPE language models (Qwen3-VL, Qwen3.5) gated out of prompt-cache reuse inside `process_prompt_with_cache` to eliminate empty output on chained restores; spec-decode draft cache slicing defused.
  - Test runner order independence: session `sys.modules` MLX mock made conditional on absence of real MLX, module eviction bug fixed in `test_router_pinning.py`. Dependency floors bumped: `mlx>=0.32.1`, `mlx-vlm>=0.6.15`.
- **SOLID -- v2 frontend deleted (v1.77.0-v1.77.1)**:
  - `apps/heylook-frontend-v2/` deleted; `/v2` returns 404 (pinned by contract test); v3 is the sole frontend. Root `/` reports real `__version__`.
  - Dependency cleanup: removed unused `xxhash` and `PyTurboJPEG` (v1.76.0).
- **SOLID -- Q7 Single-slot prompt-cache snapshot replacement (v1.75.0)**:
  - Radix tree completely deleted. Replaced with per-model single-slot snapshot cache holding immutable `(state, meta_state)` arrays with native `trim_prompt_cache`.
  - Hybrid models (ArraysCache) refuse partial trims cleanly and re-prefill; zombie generation mutations quarantined.
- **SOLID -- Phase 3b Messages API consumer migration & model attribution (v1.74.0-v1.74.1)**:
  - Notebook and Explore migrated to `POST /v1/messages` (from here on no v3 page spoke `/v1/chat/completions`).
  - `/v1/messages` extended with streaming `heylook_logprobs`, `message_stop.performance` timing/KV metrics, optional `max_tokens`.
  - Per-message model attribution chips (`.message-model-note`) rendered in mixed-model threads.
  - Disconnect-persistence live E2E check; `/v1/models` template probe cached (v1.74.1, 1650ms -> 1ms).
- **SOLID -- Media by reference (schema v7) & true single-message deletion (v1.73.0)**:
  - Base64 media moved to content-addressed per-conversation blob store (`/v1/conversations/{id}/media/{media_id}`); reads are text-sized; generate saga inlines bytes on demand; reference-counted GC on deletion.
  - `DELETE /v1/conversations/{id}/messages/{msg_id}` deletes a single message without truncating neighbor rows. `model_id` column added to messages table.
- **SOLID -- Drag-and-drop / paste attach & stream swap (v1.72.0-v1.72.3)**:
  - Unified staging pipeline for file picker, paste, and drag-and-drop with drop overlay and capability validation.
  - Stream end swaps saved rows synchronously from `heylook_saved` without blank frame or layout shift (v1.72.2).
  - `scripts/build_llama.py` repairs shallow clones and enforces binary rev verification (v1.72.3).
- **SOLID -- Reasoning effort knob & Discovery-as-registry (v1.68.0-v1.71.2)**:
  - `reasoning_effort` (`low|medium|high|xhigh`) thinking-depth knob supported per-request, preset, and model default; probed per-template on MLX and GGUF.
  - Discovery-as-registry (`model_registry.py`): models under `[scan].folders` served automatically without writing models.toml; admin routes moved off event loop; v3 scan config editor (`GET/PUT /v1/admin/models/scan-config`).
  - GGUF `chat_template_path` override (v1.68.0).
- **SOLID -- Chat Orchestration & Reliability Phases 0-2 (v1.64.0-v1.67.1)**:
  - Phase 0: Loud stream guards, unsaved-row honesty & retry/discard, saga reconciliation at stream end, editable thinking blocks.
  - Phase 1: Conversation-scoped generation backend (`POST/DELETE /v1/conversations/{id}/generate`), server-owned persistence (completion, abort, client disconnect via detached task), atomic truncation transactions (`replace_tail_with_message`).
  - Phase 2: v3 chat client cutover to `/generate` via `streamGenerate` in `streaming.js`; Stop = `DELETE .../generate`.
  - Canonical llama-server build enforcement with loud spawn warnings on overrides (v1.66.1).
  - 20 adversarial review findings resolved across two passes (v1.67.0-v1.67.1).
- **SOLID -- Plain uv manifest & build_llama.py (v1.62.6)**:
  - pyproject.toml simplified to a hand-maintained manifest of published releases; updater retired. `scripts/build_llama.py` manages canonical llama-server builds; `scripts/guard_stable_channel.sh` pre-commit guard prevents accidental pin commits.
  - `heylookllm import` merges by default, preserving hand-edits.

UPDATE 2026-08-11 late (v1.62.2-1.62.3, third session, all on main):

- **SOLID -- v3 assets no-cache (v1.62.2)**: the /v3 route sent no
  Cache-Control and starlette's FileResponse has no 304 path, so
  browsers used HEURISTIC freshness per file -- frequently-edited
  modules refetched while rarely-edited ones served stale for hours,
  silently mixing module versions ("presetForNewDoc is not a
  function"). Pinned by test_v3_assets_are_revalidated. This class is
  invisible to every suite we have: they load modules from disk, never
  through a browser cache.
- **SOLID -- system prompt: override box + draft persistence + chip
  (v1.62.3, reviewed b7ea7b6)**: a prompt typed before any conversation
  existed had no owner anywhere (page state only), so a reload ate it
  while the sampler params beside it survived via settings.js's
  localStorage -- the asymmetry behind "everything else loads just
  fine". It then fed real data loss: a Save with the box silently blank
  stored null over a good preset prompt. Draft now parks in
  localStorage until adopted; a promptless preset overrides nothing;
  `.chat__sysprompt-chip` states what is in force, empty case included.
  Provenance split into two predicates (matchesState = drift,
  equalsState = identity) so the override rule could not loosen the
  unstamped inference into a false claim.
- **Method note worth keeping**: four throwaway puppeteer repros against
  an isolated server (temp DB, NO model -- presets and conversations
  are pure DB, so this costs seconds) cleared the storage layer and the
  redraw before any code changed, and caught two of my own bad tests
  (a selector matching nothing, a premise that never reached the branch
  it claimed to test). The E2E-with-a-model run then found two more
  that static review could not.

UPDATE 2026-08-11 evening (v1.58.0-1.62.0, follow-on session, all on main):

- **SOLID -- models.toml comment preservation (v1.58.0)**: tomli_w stays
  authoritative for values; comments carried onto the fresh render ONLY
  while their anchor is unchanged (whole-model byte-identical through
  tomli_w normalization; a block above a [[models]] header also needs the
  FOLLOWING model unchanged). tomlkit is read-only extraction -- mutating
  a parsed AoT re-renders it as a malformed inline array (why the first
  attempt died); mechanism pinned in CLAUDE.md + toml_comments.py.
- **SOLID -- preset inheritance + edit box (v1.59.0, owner decisions)**:
  new conversations/notebooks START as the selected (or stamped) preset --
  prompt + params + applied_preset_id stamped at birth (starting-as IS an
  apply); create contracts gained applied_preset_id (spec §4). The
  "prompt not saved" report was the inert-select design colliding with
  the sampler-carries/prompt-doesn't asymmetry -- the save path never
  dropped anything. Chat's message-edit textarea now sizes to its message
  (rAF-timed grow, 60vh cap).
- **SOLID -- fit arc (v1.60.0, design §5 + ask #2)**: ram_report.py's
  arithmetic extracted to heylook_llm.ram_fit (script = renderer over the
  same structured report; --quiet contract unchanged); POST
  /v1/admin/models/{id}/fit with provider-derived hard_working_set
  (MLX-FAIL vs gguf-WARN is the point) + server-gated sysctl hint; v3
  Memory-fit section renders it verbatim (never client-computed), FAIL
  gates the row's Load button in place.
- **SOLID -- true continuation + Save & Continue (v1.61.0 + v1.61.1)**:
  continue_final_message on ChatRequest (auto = trailing assistant; true =
  any role, user-role MLX-only; false = never). The old convention only
  suppressed the generation prompt -- the turn rendered CLOSED and nothing
  continued. MLX passes continue_final_message through the template;
  continuation disarms the prefills_thinking parser assumption;
  llama-server continues natively but ECHOES the prefill (verified live) --
  stripped positionally. v3: Save & Continue on the message editor, both
  roles, streaming into the SAME row. v1.61.1 applied all 8 confirmed
  /code-review findings -- incl. two PRE-EXISTING Save & Regenerate races
  (missing s.stream guard; truncation anchored to a conv id captured
  before the first await) and typed in-band invalid_request_error frames
  on both streaming APIs (spec §4 now states the streaming caveat).
- **SOLID -- reload route + observed line (v1.62.0)**: POST
  /{id}/reload[?warm=true] = unload + load(+warm) as one server-owned op
  sharing /load's body; v3 "Reload now" uses it. Fit meter shows
  "Resident now" (measured after load) for loaded models -- §5's loop
  closer.
- **SOLID -- chat-reliability Phase 0 (v1.64.0, plan
  `plan_chat_orchestration.md`)**: loud refusals (stream + pendingSave
  latch + unsaved-row lock), unsaved-row Retry save/Discard, reconcile at
  every saga end, thinking-block editing. `e2e:render` grew 8->23 checks
  (stateful stub store, red-first, iPhone-emulation boot). The iOS
  hidden-row bug was reproduced on an iOS 26.5 simulator with a control and
  fixed in v1.79.1 (content-visibility gated on scroll-anchoring support;
  rows were displaced, never blank). File logging
  went opt-in in v1.63.0 (default `off`; llama-server log joined the switch).
- **SOLID -- conversation-scoped generate, backend half (v1.65.0, plan
  Phase 1)**: POST/DELETE /v1/conversations/{id}/generate -- server builds
  the request from the store, Messages SSE + `heylook_saved` authoritative
  rows, 409 arbitration, persistence on completion/abort/disconnect,
  truncation commits only with its replacement row (new atomic db ops).
  17 contract tests; spec §4. Phase 2 (v1.66.0) cut the client over:
  chat generates via /generate, Stop = DELETE, mirror adopts the store at
  stream end. render 23/23 through the cutover; live suite 45/45; gguf
  matrix 7/7 on DeepSeek V4 Flash. OPEN: Muse-Glimmer mis-templates at the
  engine level (TODO). CLOSED since (v1.74.0): disconnect-persist now has a
  live-suite check (reload mid-stream, detached task persists); notebook/
  explore migrated to /v1/messages (heylook_logprobs + message_stop timing
  extensions) -- from here on no v3 page spoke /v1/chat/completions.
- Also: worktree-per-session convention retired (owner call); editable
  install re-pointed at the primary; DuckDB store cleared by the owner
  (fresh state is intentional, not a bug).

UPDATE 2026-08-11 (v1.54.0-1.57.1, merged to main same day):

- **SOLID -- v3 per-model config editor (Wave 4 / 6b territory, arrived
  early)**: Models page Configure panel, schema-driven off
  `GET /v1/admin/model-options` -- the FIRST consumer of the v1.52 effect
  classes (until it, a misclassification was invisible, as v1.53's changelog
  predicted). Effect-class grouping, tri-state default selects, null =
  reset-to-default, armed reload, persistent reload-needed row marker,
  non-default summary chip. gguf plumbing (host/port/server_binary/
  startup_timeout_s) + mlx's derived `vision` deliberately not rendered.
  Design record: `internal/research/expert_offload_design_frontend.md`
  (this ships its schema-form half).
- **SOLID -- audit round (4 parallel review agents over yesterday's
  v1.52-1.53 work)**: found + fixed a HIGH semantic defect -- per_request
  defaults were load-time snapshots, so a PATCH on a loaded model reported
  no-reload-required while the process served the old value;
  `reload_config()` now refreshes them into loaded providers (pinned by
  `test_per_request_refresh.py`). Also: admin `config` = stored keys only
  (exclude_unset -- set vs default is now distinguishable on the wire);
  gguf gained the design-doc-approved-but-never-landed `-ctk`/`-ctv`,
  `-ncmoed`/`-cmoed`, `--spec-draft-n-min` (coverage vs pinned b10362
  otherwise clean); ModelUpdateRequest extra=forbid; chat stops an
  in-flight stream before a model switch re-labels the conversation.
- **SOLID -- /code-review high round (v1.56.0)**: 12 verified candidates,
  10 confirmed, all applied. The three load-bearing ones: reload-needed
  marker moved to SERVER truth (`stale_reload_fields` on admin responses,
  from router snapshot comparison -- client bookkeeping died on remount and
  mis-cleared on failed reloads); `_resolve_modalities` restores
  `__pydantic_fields_set__` (validator-assigned fields reported as stored,
  defeating exclude_unset); per_request refresh fixed for
  disabled-but-loaded models + guarded against re-import provider changes.
  Plus: hide policy as `ui:"hidden"` ON the fields (one source), arrays
  edit one-element-per-line (comma split corrupted `--tensor-split "3,1"`),
  save notes announced after mount.
- **SOLID -- chat model-switch arc (v1.57.0, design doc §15)**: G1 history
  media caps-gated at the wire with per-message drop disclosure (staged
  attachments still BLOCK -- deliberate asymmetry, commented both sites);
  G3 residency dots on the select + pre-switch warning (Cancel / Switch
  anyway; Send with unconfirmed target commits) + Load button (warm
  contract); G2 (v1.55.0) stop-stream before model_id changes hands.
  Still open from §15: G4 context estimate, G5 attribution (schema bump),
  F14 switch-lock during pending load.
- **SOLID -- update_deps writeback (audited KEEP WITH FIXES, fixes shipped
  v1.57.1)**: tomlkit round-trip comment-safe (verified live + now
  test-pinned); one guarded write helper refusing concurrent edits;
  rollback when the follow-up `uv lock` fails; first write-path tests.
  The primary's stray 7-package relock (incl. transformers 5.15.0) was
  committed as a NAMED act after the full suite passed under it.
  (Superseded v1.62.6: update_deps.py retired -- pyproject is a plain
  hand-maintained manifest, `scripts/build_llama.py` carries the llama.cpp
  build, `scripts/guard_stable_channel.sh` keeps git pins uncommitted, and
  `heylookllm import` is merge-preserving so hand edits survive reimport.)
- **Left**: see the HANDOFF block above + TODO.md
  "Config-editor / audit follow-ups". Final state: suite 1434 green,
  E2E pages 43/43 + chat 41/41.

UPDATE 2026-07-28 (v1.45.0-1.46.0 + full re-plan):

- **Gemma thinking-loop root-caused and fixed (v1.45.0)**: the cascade's
  thinking layer was keyed on a model-config flag nothing sets (dead code
  -- request-toggled thinking ran with zero repetition control), and the
  global floor was off-tune for gemma. NEW vendor layer reads each model's
  own generation_config.json (temp/top_p/top_k) above the floor; thinking
  overlay re-keyed on the effective switch and slimmed to loop control
  (presence_penalty). Template/tokenizer drift was RULED OUT against the
  latest upstream gemma-4 reference (byte-identical template).
  (The live re-verify + A/B this bullet originally left pending was
  DONE same day -- see the "Heretic gemma live verdict" bullet below.)
- **One shared cascade (v1.46.0)**: `samplers.resolve_effective_sampling`
  now serves BOTH providers; gguf adopted MLX semantics (request sampler
  suppresses default_sampler; unknown default_sampler log-skips). MLX
  `supports_thinking` config field removed (triple-shadowed by derived
  truth). Suite 1231 green, TDD red-first throughout.
- **Full RE-PLAN (plan_2026-07.md "Re-plan 2026-07-28")**: all remaining
  work regrouped into five WAVES -- 1 shrink (6a derive-at-load + RLM
  extract + batch collapse + radix simplification), 2 decompose (api.py +
  mlx_provider), 3 Messages migration, 4 grow (6b admin surface + eval
  page + perf-page analytics), 5 perf gated. New standing complexity
  guardrails (delete>decompose>migrate>grow; derived truth over
  materialized copies; one implementation per mechanism). Phase 6 split
  6a/6b; Phase 2 item 3 retired as superseded.
- **Wave 1 item 1 (6a) EXECUTED same day (v1.47.0-1.48.0)**: thin
  models.toml entries everywhere (CLI + admin import; all providers),
  modalities/template-source/cache-defaults derived at load
  (modality_detect.py, cache_defaults.py; stored values = explicit
  overrides), config_tui + --interactive + questionary retired, Phase 1
  item 8 discovered already-done. Suite 1243 green.
- **Heretic gemma live verdict (2026-07-28 PM)**: fix VALIDATED on
  healthy models (QAT passes vision bank 6/6 + the exact repro scenario
  on v1.48); the heretic itself is abliteration-DAMAGED on the
  vision+thinking path -- coherent for ~2 sentences then tail-token
  garbage collapse at every sampling incl. greedy, and its
  vision+thinking forwards trigger Metal command-buffer fault cascades
  that poison the process. RETIRED for vision+thinking (text-only OK).
  Details: session log 2026-07-28.
- **Wave 1 item 4 (radix simplification, Q7) EXECUTED 2026-08-18
  (v1.75.0)** -- single-slot snapshot cache, hybrid hole closed by
  refusal; see plan + mlx_provider.md §4.2. NEXT: item 2 (RLM extraction
  -- owner-gated, skipped for now per owner) -> item 3 (batch-internals
  collapse; NB its endpoint handler lives in api.py, which currently
  carries an unowned uncommitted diff -- resolve that first).**

UPDATE 2026-07-26 (PHASE 7, one day, v1.39.17 -> v1.44.2, 14 commits --
multi-provider is REAL again; full record: the session log + plan Phase 7 +
`internal/research/gguf_*_2026-07.md` dossiers):

- **SOLID -- provider seam (7a, v1.40.0)**: owned `GenerationChunk`
  (slotted, thinking channel, no error flag -- errors raise), BaseProvider
  capability surface (provider_name/template_info()), PROVIDER_CONFIG_CLASSES
  registry, dead mx.clear_cache gates fixed. OpenAPI byte-identical.
- **SOLID -- gguf/llama-server provider (7b, v1.41.0)**: subprocess-per-model
  (spawn/health/SIGTERM = router LRU), SSE->chunk adapter, sampler cascade.
  Eval bank 13/13 through the server on gemma-4-E4B gguf. Driver fleet in
  models.toml (E4B/12B/Qwen3.6s, modelzoo/gguf symlink).
- **SOLID -- spec decode (7c, v1.41.0-.42.0)**: both MTP stints live-verified
  on Metal (gemma sidecar drafter, qwen embedded); MEASURED model-dependent
  (+21% Qwen3.6 thinking @ 0.62 acceptance; NET LOSS on E4B) -> per-model
  opt-in policy; acceptance telemetry chunk->RequestEvent->trends->perf page.
- **SOLID -- audio input (7d, v1.42.0-.43.0)**: gguf-only `input_audio`
  parts + Messages AudioBlock + converters; MLX 400s loudly (was
  silent-drop); v3 capability-gated attach (fixed the never-gated image
  button) + audio chips/players; 2 audio eval tasks (bank 15/15 live).
- **SOLID -- gguf importer (7e detection, v1.44.0)**: scan builds gguf
  entries (mmproj-anywhere-in-name pairing, root mtp- drafter pairing,
  spec_type never auto-set), REFUSES HF assistant checkpoints, ignores
  imatrix. Real-fleet verified 6/8 dirs (2 assistants correctly skipped).
  Registry-substrate half (tomlkit merge, admin CRUD) stays with Phase 6.
- **Hardening (v1.44.1-.2)**: 5-reviewer /code-review (2 real bugs: dead
  gguf max_tokens overlay; Messages draft-telemetry omission) + 4-reviewer
  /simplify (presplit-merge + note_delta extractions, ATTACH_KINDS table,
  dead from_draft field dropped). Backend 1187 green; E2E chat 40/40.
- **Standing decisions recorded**: no gguf PIVOT (option purchase; posture
  doc validated, not amended); spec decode per-model; v3 gates modality UI
  off `capabilities` (modalities stays server-side description); trust
  order source > GGUF headers > model cards > docs pages (unsloth's MTP
  page had embedded/sidecar BACKWARDS).
- **Next per re-plan 2026-07-26**: Phase 2 (api.py decomposition) -- it
  grew again today and is formally recommitted ahead of Phase 3b.

UPDATE 2026-07-23 late (v1.39.12-.16, all eight handoff-memo findings closed;
memo + reasoning in `internal/handoff_findings_2026-07-23.md`):

- **Parser strip/holdback unified (v1.39.12).** One `StripSpecials` wrapper
  composed by `select_reasoning_parser`; the holdback is sized by the strip
  set and prefix-set based (declared specials are not all `<`-shaped). Also
  fixed harmony's dead final-flush partial strip. Design record:
  `docs/parser_strip_unification.md`.
- **The "post-abort immediate-EOS" was a PARSER BUG, not model behavior
  (v1.39.13).** Measured first: 0/64 empty replies across four history
  shapes, 0/6 vs 0/6 with real mid-stream disconnects -- aborts were never
  the variable. gemma-4 sometimes emits a spurious `<|channel>` mid-answer;
  with no newline terminating the header both channel parsers swallowed the
  rest of the turn as a channel name. Unrouted text now goes to content at
  end of turn. `tests/e2e/README.md`'s "empty-EOS is legal" principle is
  qualified accordingly: a RISING rate is a bug signal.
- **finish_reason=length (v1.39.14)** on both non-streaming paths, scraped
  once in `ChunkTelemetry.absorb` and latched. The eval bank's token-count
  workaround is retired to a fallback.
- **One shared prompt-section factory + notebook field-scoped prompt PUT
  (v1.39.15)**, plus E2E `serverGet`/`proveQuiet`. `raceState` deliberately
  not added (its two sites make different decisions).
- **Durable preset provenance + parser invariants as properties (v1.39.16).**
  `applied_preset_id` (schema v6) on conversations + notebooks -- explicit
  Apply/Update/Save-as-new stamps only, holds a preset id or null and never any prompt or
  model output; NOT stashed in `params` (that bag reaches the model).
  `TestParserInvariants` states the two properties today's bugs violated
  (chunking invariance; no silent loss) and checks them over randomised
  chunkings -- which retired both parked parser ideas (the `in_name`
  streaming bail-out and moving the streaming probe into the eval bank).
  Hover wrapped in `:where()` so selected state wins by source order.
- Bars now: **1115** unit/contract, **76/76** E2E (chat 40 + pages 36).
- OPERATIONAL: schema v6 means the next server start DROPS existing
  conversations and notebooks (owner approved starting fresh).

UPDATE 2026-07-23 (v1.39.1-.5, frontend v3 + E2E, all heylook code):

- **Chat system-prompt data loss FIXED (v1.39.1) -- SOLID, live-verified.**
  The editor committed only on `change` (blur); closing the settings drawer
  with Escape or a route change removed the focused textarea before `change`
  could fire, discarding the typed prompt from both state and the server (a
  preset saved in that window captured `system_prompt: null` and would later
  erase the conversation's prompt on apply). Editor now commits state on
  every keystroke (notebook parity) and debounces the PUT (400ms, flushed on
  blur) -- no close path can outrun the save. Same session: chat top-bar gear
  added (in-context opener for the shared drawer, alongside the existing
  sidebar-foot/bottom-nav gears), sysprompt section now always expanded
  (was collapsed-when-empty), editor grew 3 rows -> 9rem-min auto-growing,
  drawer widened 22rem -> 26rem.
- **v1.39.2-.4: the drawer-close data-loss class fixed at its root, not just
  for sysprompt.** v1.39.4 found the v1.39.1 fix was a point patch: ANY
  commit-on-`change` field (sampler number inputs included) loses an
  unblurred edit when `close()` removes it while focused. `close()` now
  blurs the focused field before clearing the drawer body -- one fix at the
  convergence point all close paths share, not per-field patches.
- **Preset apply made explicit + legible (v1.39.2).** Preset select is now
  INERT (no apply-on-`change`); a dedicated Apply button, armed-confirmed
  ("Replace prompt?") only when it would overwrite a differing non-empty
  prompt. A live drift line ("Matches current settings." / "Differs from
  current settings...") updates in place on prompt keystrokes and sampler
  edits, `role="status"` (v1.39.5) so the flip reaches screen readers.
- **Shared preset bar (v1.39.3) -- notebook is no longer chat-only.** The
  preset section was extracted to `frontend/js/preset-bar.js`
  (`createPresetBar` + a `getPrompt`/`setPrompt`/`onStatus` adapter); the
  notebook page now contributes the same bar ahead of its sysprompt section,
  identical grammar to chat. Decision: apply writes the notebook's system
  prompt too (a preset is a prompt+sampler bundle everywhere).
- **`tests/e2e/` full suite run live 2026-07-23 -- 65/66 on the full run,
  every check green across runs (chat re-run 30/30); all new
  preset/sysprompt/gear checks passed first try.** The one failure is a
  model-behavior flake, now documented (`tests/e2e/README.md`): post-abort,
  the model can emit EOS immediately on the next turn, so an empty reply
  saves nothing and the "new send completes normally" check flags -- not a
  UI bug (`finishStream` deliberately drops empty completions).
- Both prior "REMAINING" follow-ups from the 2026-07-09 preset entry below
  are now closed: notebook reuses the preset bar (this session), and the
  "panel drifted from selected preset" indicator shipped as the drift line
  (v1.39.2).

UPDATE 2026-07-20 (v1.34.59-.65 + dep bump 0bfe60b -- all heylook code; jlens-mlx
entries below are unchanged from 2026-07-13):

- **Gemma-4 thinking, end to end (v1.34.60-.63) -- SOLID + live-verified.** Root
  cause chain: the stop-token gate rejected gemma-4's canonical template because
  `_read_eos_tokens` only read `added_tokens_decoder` (tokenizer_config.json),
  missing the `<turn|>` terminator (id 106) that lives in tokenizer.json's
  `added_tokens` -- template_info emptied, thinking leaked inline as plain text
  with channel markers stripped (v1.34.62 fix: union both files, same
  dual-source rule as `_read_special_tokens`). New `GemmaChannelParser`
  (streaming state machine, `thought` channel -> `thinking` field) selected via
  template sniffing. VLM path additionally dropped `enable_thinking` on both
  legs (text-only + `prepare_vlm_inputs_parallel`) and generated past
  end-of-turn (raw HF tokenizers don't absorb `generation_config.json`'s eos
  list; mlx-lm's `stream_generate` auto-wraps with only the single
  `eos_token_id`) -- fixed by `extend_eos_from_generation_config` at load +
  `run_generation` wrapping raw tokenizers itself (`ensure_gen_tokenizer`) with
  the full resolved stop set (v1.34.63). Also removed the decode-path hygiene
  patch (`tokenizer_hygiene.py`, v1.34.5x) that defaulted
  `skip_special_tokens=True` and stripped channel markers before the parser
  could see them. Live-verified on gemma-4-31b: vision + text, think on/off,
  1/2/large images -- the previously reported multi-image + thinking gibberish
  did not reproduce.
- **Qwen3.5 thinking fixed + hardcoded vocab ids removed (v1.34.64).** Its
  template pre-fills `<think>\n` into the generation prompt, so output started
  mid-block with no opening tag and the parser routed everything to content --
  new `prefills_thinking` detection + `initial_thinking` parser state. The
  token-level thinking mode keyed on hardcoded Qwen3 ids (151667/151668),
  silently failing to split for any other `<think>`-family vocabulary; the
  parser is text-based only now (same as the harmony/gemma channel parsers).
- **Thinking capability auto-detected from the template (v1.34.60).** A chat
  template that references `enable_thinking` (Qwen3 `<think>` blocks, gemma-4
  thought channels) now reports the `thinking` capability on `/v1/models`
  without a manual `models.toml` flag -- the v3 checkbox/composer icon appear
  for these models automatically. Messages API's hardcoded `<think>`-only
  parser also replaced with `select_reasoning_parser` (streaming and
  non-streaming), matching the then-OpenAI chat/completions route.
- **Model-agnostic vision token budget (v1.34.64) -- REMOVED v2.0.64.**
  It was measured on 2026-09-22 as a silent no-op on every Qwen-family MLX
  model (mlx-vlm drops the kwarg); the client-side pixel cap is the lever. The
  per-model image geometry in `plan_runtime_visibility.md` W4 is the successor.
  Original entry, kept as history: `vision_tokens` request field + per-model
  models.toml default + v3 drawer control (cap-gated on `vision`), mapped by
  duck-typing the loaded processor: gemma-4 discrete buckets (snap to
  70/140/280/560/1120), qwen2/3-VL continuous pixel budget, unknown families
  degrade to processor defaults. Vision-feature cache key carries the budget.
  Verified on gemma-4-31b + Qwen3.5-27B (pixel patches 630/2520/10080 at
  70/280/1120). Closes the TODO.md research item (collapsed there into this
  entry). The Q8 ACCURACY question (does a bigger budget improve detail QA?)
  is still open -- the new eval harness's vision tasks are the vehicle.
- **v3 composer polish (v1.34.60-.61).** Multi-image attach capped at 8 with
  an aria-live announcement when exceeded + per-image "Remove image N" labels
  (the attach strip/picker/paste/N-block store shipped earlier, v1.34.20 --
  this closes the cap + a11y gaps). Attach button and a new thinking-toggle
  button are now icon buttons (`.btn--icon`, 40px touch floor, same cap-gate +
  true/unset semantics as the drawer checkbox, kept in sync via
  `onSettingsChange`); toggle state is styled off `aria-pressed`, not a class
  (pattern recorded in `frontend/DESIGN.md` §7).
- **`mlx_cache_limit_gb` operational setting (v1.34.59).** Opt-in cap on MLX's
  buffer cache via `/v1/admin/config` (bounds idle RSS -- the allocator never
  returns freed buffers to the OS -- at the cost of realloc on the next spike;
  clearing restores MLX's own default). Plus a real bug fix: `DELETE
  /v1/admin/config/{key}` now re-applies immediately instead of only taking
  effect after a restart.
- **`tests/eval/` -- opt-in LLM behavior-eval harness (v1.34.65), NEW.** 13
  tasks / 7 programmatic judges (`color_mention`, `marker_leak`, `repetition`,
  `token_budget_exhausted`, `exact_word_count`, `non_empty_non_gibberish`,
  `substring_present`), generalized from that day's live-verification scripts.
  Covers the four bug classes fixed today: thinking split/leak, stop
  discipline, vision single/multi-image correctness, vision_tokens budgets.
  Needs an already-running server (never spawns one); not wired into
  `/test-suite` -- opt-in via `uv run python tests/eval/run.py`. Direction for
  an API surface + a v3 eval page: TODO.md.
- **Pyright noise triage (v1.34.65).** Real fixes: deprecated
  `datetime.utcnow`, untyped `= None` defaults, a latent bug (batch responses
  could hand pydantic `model=None` -> runtime 500, now coalesced), a float
  re-binding bug in `_format_bytes`, duck-typed route discovery. Systemic: all
  96 positional Pydantic `Field(default, ...)` calls converted to explicit
  `default=` keyword form (this pyright build only recognizes the keyword
  form -- the source of every false "arguments missing" constructor
  complaint). `pyrightconfig.json` already existed from a prior session; this
  pass didn't need a new one, just fixed the real signal it was surfacing.
- **Dependency bump (0bfe60b): mlx-lm a790972->15b522f, mlx-vlm
  8e2638b->c9e27b08 (0.6.5->0.6.6, 53 commits).** Consumed surface verified
  signature-stable (22 contract tests green); transformers stays pinned to
  5.5.4 via the deliberate `override-dependencies` (mlx-vlm HEAD declares
  `>=5.14`; decoupled on purpose, contract tests are the gate, not the
  version floor). Verified: full suite 1085 green + a live eval-bank A/B (old
  vs new pin) on gemma-4-31b + Qwen3.5-27B, no regressions (two chronic
  trivial-prompt degeneration flaps exist on BOTH pins; one budget-exhaustion
  flap is harness calibration, not model drift).
- **MTP research probe (no server code shipped; `internal/research/mtp_probe/`,
  local-only).** First live measurement of the gemma-4 MTP assistant head
  (open mlx-lm PR #1276's model class, vendored standalone) drafting for the
  daily-driver MoE: 50.8% greedy acceptance with thinking on (CoT preamble
  flatters it), 36.2% with thinking off (still net-positive, ~1.30x decode
  ceiling projected at ~5-10% drafter overhead). Found and documented a PR
  #1276 gap (`AssistantAttention` doesn't do per-layer-type KV head selection,
  mis-shapes SDPA on this pair's `num_global_key_value_heads=2`); commenting on
  the PR with the data is an optional owner action, tracked in TODO.md. Feeds
  the existing "Gemma-4 MTP self-speculation" TODO item; doctrine still
  applies (greedy-only, fingerprint gate invalid for any batched-verify run).

No obsoletions found in this file from today's work -- all additive. The
Phase 4 item 3 "enable_thinking tri-state (auto/on/off)" REMAINING note below
is still accurate and unaffected: today's composer icon shipped the same
binary true/unset semantics as the existing drawer checkbox, not a tri-state.

UPDATE 2026-07-13 (jlens-mlx: abliteration diff finding + explainer, sibling repo):
- **The abliteration diff landed -- and it's the finding the project chases.** Stock lens
  (`out/band-n14-stock`, `identity_ok: true`) fit clean overnight on the SAME corpus as the
  abliterated `band-n14-fixed`; `diff_lenses.py` run BOTH substrate directions.
- **Result (robust, substrate-independent -- both directions agree layer-for-layer):** the
  abliterated transport surfaces safety/refusal vocab MORE in the mid-late band (L32-42:
  `Safety`/`unsafe`/`unethical`/`dangerous`/`Cannot`/`violations`, CJK `安全风险`/`违反`, Russian
  `безопасность`), and SUPPRESSES geography (China/Europe) + retrieval verbs. The tallest raw-l2 bars
  are the illegible early band (`*`-junk); the SIGNAL is the coherent mid-late safety cluster (read
  the shape, not the peak -- same lesson as the legibility metric).
- **Why MORE, not less (the headline) -- CORRECTED 2026-07-13:** abliteration edits the TRANSPORT,
  not the readout. Heretic (confirmed by reading its source) does directional ablation:
  it orthogonalizes the residual-WRITING matrices (every layer's `attn.o_proj`/`mlp.down_proj`)
  against `r = mean(harmful) - mean(harmless)` -- tail blocks INSIDE the fitted Jacobian, not
  outside it. `model.norm` is untouched (bit-identical), so the diff is a PURE TRANSPORT
  difference. **Interpretation RETRACTED 2026-07-13 (second correction, same day):** the diff is
  NOT a content-conditional "disposition preserved" reading -- a per-prompt re-run
  (`scripts/per_prompt_diff.py`, `out/per_prompt_diff.txt`) showed a benign weeknight-recipe
  prompt lights up the same L32-42 safety band just as strongly (mean l2 596 vs 524-571 for the
  safety-adjacent prompts) and surfaces the same refusal vocab (Nothing/Impossible/cannot/unsafe).
  The effect is PROMPT-INDEPENDENT -- no benign floor, no evidence of a content-conditional
  internal state. The diff recovers abliteration's STATIC WEIGHT-EDIT FINGERPRINT: a refusal
  direction in vocabulary space, readable on any input because the weight edit is always present,
  localized to WHERE the edit lives (L33/L36, matching the weight footprint).
- **Cross-validated by an independent weight-footprint analysis** (`scripts/abliteration_footprint.py`,
  jlens sibling repo; `out/abliteration_footprint.txt`): dequantizing both 8-bit builds shows the
  vision tower bit-identical (LM-only edit) and the edit ~6x concentrated in the residual-writing
  matrices vs input matrices (at the quant floor); the per-layer weight-delta peak (L33/L36)
  co-localizes with the transport-diff safety cluster (L32-42) -- two independent measurements
  agreeing on WHERE abliteration lives.
- **Artifacts (jlens research repo):** raw diffs in `out/` (`diff_ablit_vs_stock.txt` + `…_hereticsub.txt`);
  tracked write-up + visual explainer at `docs/abliteration_diff.md` + `docs/abliteration_diff_explainer.html`.
  Both original caveats RESOLVED: benign floor FALSIFIED on the old pair then REVERSED 2026-07-14 on a clean
  matched pair (magnitude prompt-independent, content prompt-conditional, floor HOLDS); quant-converter match
  CLOSED 2026-07-13 -- self-converted the base (mlx-vlm 0.6.5) vs the mlx-community base is uniform
  ~0.004 drift, no tent, o_proj/down_proj at the floor (~8x below the abliteration signal,
  structureless) -- converter asymmetry cannot manufacture the finding
  (`out/converter_drift_base_vs_mlxcommunity.txt`).
- **Own controlled abliteration + clean matched pair (2026-07-13 PM).** Owner ran Heretic on their
  4090 to abliterate the base (Trial 144: 41/100 refusals from 89 baseline, KL 0.0282, tent centers
  o_proj 45.6 / down_proj 57.9). Self-converted BOTH base and `heretic-ours` to 8-bit MLX with
  mlx-vlm 0.6.5 (VLM-aware; keeps the vision tower) -> `modelzoo/Qwen/Qwen3.5-27B-{8bit,heretic-8bit}-ours`.
  Clean footprint (`out/footprint_ourpair_trial144.txt`): untouched matrices EXACTLY 0.0 (same base+
  converter), only o_proj/down_proj/linear_attn.out_proj change (zero leakage). TWO results: (a) the
  footprint method is CALIBRATED against ground truth -- it recovers the known tent centers within ~2
  layers; (b) the ablation locus is RECIPE-DEPENDENT -- Trial 144 peaks DEEP (L42-59) vs coder3101's
  SHALLOW (L33/36), so "L33/36" was coder3101-specific, not a model property. **Overnight: two band
  lens fits running detached** (`jlens out/run_matched_pair_fits.sh`) -> by AM, diff+footprint on the
  clean pair; prediction = safety cluster deeper (~L42-59), still prompt-independent.

UPDATE 2026-07-12 PM (jlens-mlx: first clean own-fit lens + the memory saga, sibling repo):
- **First clean-corpus full-band own-fit lens produced.** `out/band-n14-fixed`: 11 items, band
  16-47, `identity_ok: true`, ~4.25h, zero SIGKILLs. Qualitative readout (the honest test) on the
  Eiffel probe: L40-42 surface meaningful tokens (Paris/city/France) -- the lens works where it
  matters; L45-47 collapse to degenerate ` __`/` ____`, but that's the MODEL's own degeneracy
  (abliterated+quant), not a fit fault.
- **The legibility metric MISLEADS -- same failure as the old fidelity gate.** It ranked the
  degenerate J_45/46/47 HIGHEST (0.91-0.93) and the meaningful J_40 at 0.85, because the degenerate
  readouts agree with the model's own degenerate output. Reproduced with a clean corpus AND the new
  disposition-aware metric -> it's a metric problem, not a corpus one. Judge readouts qualitatively;
  a real disposition-aware metric is still open.
- **Memory model CORRECTED: peak scales with FITTED POSITIONS, not sequence length** (~63GB base +
  ~2.1GB/position; validated live). The caching-allocator SIGKILLs (transition exit-137) were fixed
  for real with `mx.clear_cache()` between items (jlens `e56fad6`); item 10's drop via
  `JLENS_MAX_FIT_SEQ` was an over-drop on the wrong (sequence-slope) model -- it would have fit.
- **Abliteration diff set up as the overnight run.** A stock-model lens (`Qwen3.5-27B-8bit-mlx`) is
  fitting on the SAME corpus (`out/band-n14-stock`, same token sequences) so only the model varies;
  by morning, `diff_lenses.py` (ablit vs stock) yields the transport-geometry difference abliteration
  introduced. Also this session: capture parity verified BIT-EXACT (`36d859b`), fit metrics store +
  dashboard finished, both fit-math branches code-reviewed clean.

UPDATE 2026-07-12 (jlens-mlx corpus incident + upstream GDN PR eval, sibling repo):
- **Corpus incident found + fixed.** The `band-n12`/`band-n12b` own-fits on the served abliterated
  Qwen3.5-27B were degenerate: mlx-lm's `TokenizerWrapper.apply_chat_template` silently injects
  `enable_thinking=True`, so every on-policy completion collapsed into shared CoT-preamble
  boilerplate (62% of all fitted positions, 71% of on-policy). `band-n12b` was stopped at 9/11
  items (checkpoint kept); both fits' results are discarded — the fitter math itself (chain-vs-
  direct, kernel parity) is unaffected. Fixed in jlens-mlx (`238826e`/`951dd76`/`232b98b`):
  explicit `enable_thinking` (default False, matching heylook's own served default), role-aware
  off-policy spans, a 16-token sink floor, and a diversity gate that hard-fails a corpus this
  degenerate. Refit on the fixed corpus is next.
- **Upstream mlx-lm GDN differentiability PRs validated.** PRs #1389 and #1217 (both add
  differentiable gated-delta ops) are numerically correct (3-way gradient agreement, rel ≤2.6e-7)
  and remove the GDN kernel's `T≤128` cap that's been capping fit corpus length — 27B QLoRA
  ~145-150 tok/s / 38-39GB on either PR vs ~50 tok/s / 117.5GB on main, no inference regression.
  **Decision: do not fork mlx-lm for the fit path** — jlens-mlx's outer-layer design keeps fit-side
  numerics identical to the SHA the server serves; the fork stays eval-only. Full detail + the
  serving-relevant PR triage (#1486/#1456, #1515/#1532, #1526, #1077, #997):
  `docs/jspace_integration_plan.md` § "Observations & watch-items", 2026-07-12 subsection.
- No heylook (this repo) code changed today — pure jlens-mlx + docs session. TODO.md updated with
  the follow-up items.

UPDATE 2026-07-11 (jlens-mlx fitting + DRY settings drawer):
- **Fitting pipeline matured** (jlens-mlx sibling repo): exact reverse-mode CHAIN fitter
  (verified == direct, cos 1.0; the default), cotangent dim-batching (2.4x), a corpus builder
  (weighted strata + on-policy generation + role/think position masks), a sequence-length cap
  (drop-not-truncate), per-item checkpoint/resume + JLENS_FINALIZE, and `decode_corpus` (stores a
  readable corpus by default). Own-fits on the served abliterated Qwen3.5-27B: band-5L done;
  `band-n12b` (band layers 16-47, N=12, cap 128 = all on-kernel) running as of this date.
- **Perf reality (designer+verifier pass):** the chain fit is ~44 min/item, a full band ~7-8h, and
  there is NO config-level 2-3x. `chunk_size` is a dead knob; the trap is the GDN kernel **MAX_T=128
  cliff** -- items >128 tokens fall to the slow differentiable ops fallback (~10x slower + memory
  blowup, OOM-adjacent at 143GB/192). Added a guardrail (warn + kernel-eligibility metadata in the
  sidecar); rule of thumb: cap corpora <=128 for the served qwen. Real speedup = seq-tile the GDN
  scan (scoped, deferred -- exact since it's a recurrence).
- **Fidelity gate misleads -> legibility metric:** the final-logit-agreement gate ranked a degenerate
  near-target layer ABOVE a meaningful mid-band one (band-5L: ' __' junk beat ' Paris'). New
  disposition-aware `verify.legibility_report` ranks band layers by real-content-vs-junk, wired into
  the fit output + sidecar (15 tests).
- **Abliteration study tooled + ready:** control = `mlx-community/Qwen3.5-27B-8bit` (downloaded, same
  base+quant, differs only in abliteration; heretic KL 0.065 from base). `scripts/diff_lenses.py`
  drives `verify.diff`. Fit both bands, then diff.
- **Fit/apply capture parity is ASSERTED, not verified** (fit captures cache-less; apply uses a fresh
  cache the hybrid qwen3_5 requires) -> a cheap go-forward numerical check. Does NOT invalidate current
  lenses (identity KL~0 is consistent). The old "capture.py must be byte-identical" invariant was false,
  corrected.
- **DRY settings drawer (v3 Phase 2 / plan Phase 4):** the chat settings UI extracted into an app-shell
  **global slide-over drawer** shared by all 6 pages (sampling / global display prefs / per-page extras
  taxonomy). Edge cases preserved (focus guard, preset fingerprint diff, stale-textarea sysprompt),
  browser-verified, code-reviewed. `show_special_tokens` display pref gated (`wired:false`) until a
  render surface honors it (DESIGN.md §6).
- **Docs:** an end-to-end research report (`internal/research/jspace_jlens_end_to_end.md`) written, then
  two-agent critiqued + corrected; `docs/jspace_integration_plan.md` Part 2 extended (Neuronpedia
  refinements, `coderef/mlxui-core` prior-art for activation patching, the fit/apply parity item).

UPDATE 2026-07-10 (j-space + jlens-mlx): the j-space **apply** feature
(Jacobian-lens workspace readout) shipped in the ~v1.34.31-.35 range (per
CHANGELOG) -- `/v1/jspace/{models,analyze}`, the v3 `jspace` page, V1/V2
apply-parity (cos 1.0), the V4 hallucination router, gen-gate coordination, a
thread-stream crash fix. Lens **fitting** was EXTRACTED to a new sibling repo
**`jlens-mlx`** (this server only APPLIES -- same lean-scheduler pattern as Q6's
`rlm-heylook`). Two GREEN milestones there: apply-path parity + a baseline fitter
(Anthropic direct-VJP design -- norm outside J, no chain, no closed-form seed)
cross-checked vs Anthropic's torch `jlens` (J cos 1.0). Go-forward:
`docs/jspace_integration_plan.md` Part 2. Known issue: the served
`Qwen3.5-27B-abliterated` lens is `hf_model_name=""` / likely fit on STOCK Qwen --
treat its readouts as provisional until we own-fit.

UPDATE 2026-07-09 (v1.34.22): per-conversation system prompt editing +
saved presets shipped in v3. Backend: new `presets` table in the DuckDB
store (db.py), added ADDITIVELY via `CREATE TABLE IF NOT EXISTS` --
deliberately no `_SCHEMA_VERSION` bump (a version mismatch drops and
recreates every table, which would nuke existing data for an additive
change). Name uniqueness enforced in code on the store's single serialized
writer (`PresetNameTaken` -> HTTP 409), same rationale as the earlier
dropped messages FK. Presets are deliberately EXCLUDED from
`clear_all_data`/`POST /v1/data/clear` (config, not data) -- a test pins
this. New router `preset_api.py`: `/v1/presets` GET/POST,
`/v1/presets/{id}` PUT/DELETE, tag "Presets" (server's 8th API router).
409 name collision, 400 bad/empty fields, 404 unknown id. These are
UI-authored bundles (`{name, system_prompt, params}`) expanded
CLIENT-side into explicit request fields when applied -- deliberately
distinct from the server-side TOML sampler registry (now `samplers.py`
/ `ChatRequest.sampler`, renamed from "presets" 2026-07-20); no wire relationship. Frontend v3: chat settings
panel gained a per-conversation system-prompt editor (details/textarea,
PUTs `system_prompt` to the conversation on blur; a prompt typed before
the first send rides along on the implicit conversation create) and a
preset bar (select applies a preset = COPIES params into the sampler
panel + system prompt onto the conversation, LM Studio semantics, no
live binding; name input + Save creates or overwrites by name; armed
Del). `settings.js` gained `snapshotSettings()`/`applySettings()` and a
`lead` option on `buildSettingsPanel`. Tests: +16 store unit
(`tests/unit/test_preset_store.py`), +9 HTTP-level router tests
(`tests/unit/test_preset_api.py` -- the repo's first HTTP-level unit test
for a storage router, minimal FastAPI app + httpx ASGITransport); suites
880 green. E2E chat suite +3 checks (system-prompt persist, preset
save/apply round-trip, armed delete): 55/55 live. Follow-ups at the time:
notebook page could reuse the preset bar (the `lead` hook makes it cheap;
chat-first was deliberate); a "panel drifted from selected preset"
indicator was deferred. BOTH CLOSED 2026-07-23 (v1.39.2-.3, see the update
above): notebook now contributes the shared preset bar, and the drift line
is the drifted-panel indicator.

Phase: **PHASE 1 COMPLETE + E2E rebuilt (51 checks live-green) + mlx 0.32.0
upgrade DONE** (v1.34.11): v0.32.0 ships the real CompilerCache-teardown fix
(mlx#3619/PR#3628) -- proven by a discriminating A/B repro (tuple-output
compiled fn on a worker thread: SIGTRAP on 0.31.2, clean on 0.32.0); both
venvs upgraded; suites green (839 backend + 65 optloop-lib + E2E; the
cadence guard has a documented cold-shader false positive after mlx bumps,
see tests/e2e/README.md). Spec-decode TEXT baseline + first experiment
DONE (v1.34.12, mlx 0.32.0): classic 1B->27B draft decode is NET-NEGATIVE on
the bandwidth-bound bf16 target (composite 0.91 at num_draft=2, 0.96 at 4;
short-context turns +10% at nd=4 but long_context -40%) -- confirms the
"verification-based decoding, not classic draft" thesis. Full numbers +
verdict in docs/optimization_log.md; harness validated itself. TEXT was
photo-independent so it did NOT wait on photos.
VLM VISION BASELINES DONE 2026-07-07 (v1.34.16). The mrope "blocker" was just
the stale Mar-15 mlx-vlm fork -- pulling the owner's synced forks (mlx-vlm
0.6.5 #1529, mlx-lm 0.31.3 #1431; uv sync clean, mlx stayed 0.32.0) runs
gemma-4 dense/MoE AND Qwen3-VL clean through the manual vision path. No
wrap_language_model port needed (that v1.34.13 TODO is moot). Owner's synced
forks + downloaded models (gemma-4 8bit dense/MoE + assistant drafter),
per-model baselines (v1.34.14), model-name scrub (v1.34.15),
3 models safe-merged into models.toml (append; 13 tuned entries intact).
Baselines: dense gemma-4-31b-it-8bit = 15.3 gen_tps / 1592ms vision / 33.3GB;
MoE gemma-4-26b-a4b-it-8bit = 48.1 gen_tps / 524ms vision / 27.3GB. MoE ~3x
faster (bandwidth-bound dense vs dispatch-bound MoE = distinct optimization
profiles). Full numbers in docs/optimization_log.md.
NEXT (optloop lane): the MTP experiment -- MoE + gemma-4-26B-A4B-it-assistant-
bf16 drafter via mlx-vlm's draft_kind="mtp" (model exposes speculative_draft_
hidden / speculative_logits_from_hidden). Needs the bench's decode routed
through mlx-vlm's generate (not mlx-lm stream_generate) -- own focused pass;
the shot at the verification-based-decoding win classic 1B-draft (net-negative)
missed. Minor: bench_config vlm still points at Qwen3-VL (v1.34.13); switch to
a gemma-4 default with the MTP work. Branch: `main` (v1.34.25). The E2E/optloop
lane has wrapped; the version counter has since advanced through the v3 lane
(DuckDB+images v1.34.20-.21, presets v1.34.22-.24, legacy-app deletion +
drift-guard retirement v1.34.25). The MTP experiment above is the one item still
open in the optloop lane.

## Phase 1 results (this session, all TDD, each its own commit)

- **Item 1 (v1.34.1) SOLID + LIVE-VERIFIED**: streaming delivery
  unquantized (asyncio.wait on the chunk future). Live A/B on the MoE
  gemma-4-26B-A4B: 88.3 chunks/s client-observed, 11.1ms median gap
  (old ceiling: ~10/s, ~100ms). 31B dense gemma measures ~10.4 tok/s
  NATIVE -- it genuinely decodes at the old ceiling, don't use it to
  demo this fix.
- **Item 2 (v1.34.1) SOLID + LIVE-VERIFIED**: recorded tok/s = native
  mlx-lm generation_tps (perf_collector.headline_tps; fallback excludes
  queue wait); TTFT excludes queue_wait (kept as own field);
  /v1/messages prompt_tps formula fixed; trends + resource-snapshot
  averages success-only (live: a failed request left the trend at 50.0
  avg over 2 successes instead of dragging it to 33). RequestEvent
  gains prompt_tps -> flows to request_events.jsonl.
- **Item 3 (v1.34.1) SOLID**: close-timed-out executors quarantined
  (strong ref forever), never dropped-to-GC.
- **Item 4 (v1.34.2) SOLID**: reasoning parser per-request from
  _template_info (shared instance raced concurrent streams); strip
  pattern lru_cached; provider no longer builds a load-time parser.
- **Item 5 (v1.34.3) SOLID**: router TOCTOU (placeholder slot reserved
  under cache_lock; concurrent different-model loads can't over-commit)
  + idle unload checks generation_queue_stats (active+waiting) under
  the same lock as the pop.
- **Item 6 (v1.34.2) SOLID**: embedding pad_token -> eos_token at load.
- **Item 7 (v1.34.5) SOLID**: tests/contract/test_mlxvlm_surface.py, 22
  tests pinning the consumed mlx-lm/mlx-vlm surface, each naming its
  consumption site; anti-contamination guard vs the contract conftest's
  session mocks.
- **Item 8 (v1.34.4) SOLID**: already_configured matches resolved paths
  too (symlink-safe); re-import = PUT semantics.
- **Item 9 DRAFTED, filing = owner action**: ready-to-file upstream MLX
  issue at internal/backend/upstream_mlx_compilercache_issue.md (stacks
  re-verified from both .ips reports; minimal-repro attempt documented
  negative). Public post under owner's name -- review and paste.

Suite: 762 unit + 72 contract green. Two broken model configs noticed
during live verification (pre-existing, NOT from this work):
Ministral-3-3B-Base-2512 (mlx-vlm tokenizer_utils crash:
PixtralImageProcessorPil has no .vocab) and
gemma-4-E4B-...-int8-affine (missing k_proj/v_proj weights at load).
Worth pruning or re-quantizing.

This file is the handoff. Statuses are graded honestly:
**SOLID** = built + verified end-to-end · **HALF-BAKED** = works but a known gap remains ·
**UNCERTAIN** = done but verification was partial · **STUB/NOT DONE** = planned, not built.

ECOSYSTEM POSTURE (read before perf/provider work):
`docs/architecture/ecosystem_strategy.md` -- Python MLX stack is
the right rail but maintenance-mode upstream (SHA-pin, check the open-PR
backlog before workarounds, expect spec-decode etc. via sidecars like
dflash-mlx, never an mlx-lm release; Apple's frontier ships in mlx-swift-lm
-- feeds the Swift tripwire watch). Invariant to protect: run_generation()
single chokepoint + the provider seam in config.py. Distilled into the
plan's Direction section too.

THE PLAN for what's next: `docs/project/plan_2026-07.md` -- phased
(0: owner decisions, 1: correctness debt, 2: consolidation, 3: v2
retirement, 4: v3 hardening incl. rebuilding E2E, 5: perf). Start there.

Daily detail: `internal/log/log_2026-07-05.md` (v3 build) and `log_2026-07-06.md`
(crash fix, defaults audit, this cleanup). Older Slice-1 status that used to live
here: see git history of this file (all landed long ago).

## Evening additions (2026-07-06, after the doc above was written)

All in the plan with full rationale; one-liners here so nothing is missed:

- **Phase 0: every decision made except Q3 (E2E timing -- decide during
  re-plan).** Q4 Messages-first + namespaced extensions (consumer inventory
  done: shrug-prompter has a batch-parse bug to fix client-side); Q5 DuckDB
  app-state + JSONL analytics; Q6 RLM -> sibling repo `rlm-heylook`
  (exists, empty; client+research shape recommended); Q7 radix ->
  single-slot; images server-owned w/ ACCURACY-primary spike; batch
  collapses onto native upstream generators.
- **Swift rewrite: NO** -- decision + 4 tripwires in plan Direction;
  BaseProvider contract is the sidecar hedge.
- **mlx-vlm dependency strategy adopted** -- contract tests are Phase 1
  item 6 (transcribe the 07-06 drift audit); per-model shrink; upstream
  postmortems; contingency doc.
- **Measurement reality check (plan Phase 5, READ before any perf work):**
  server telemetry cannot detect a ~20% streaming regression (100ms poll
  quantization, queue-wait conflation, error-polluted means, native mlx-lm
  tps never read). Phase 1 streaming fix is now ALSO a measurement
  prerequisite; new honest-headline-metrics item; spec-decode baseline
  protocol pinned.
- **STATUS CHANGE -- optloop: app-level DELETED (v1.34.0).** Its benches
  never imported heylook_llm; zero cycles ever ran. optloop-lib is the only
  bench (new CLAUDE.md there; models.toml resolution ported in, 65 tests).
  Remaining tail: real-photo + long-context workloads BEFORE first
  baseline; thin HTTP serving-path bench AFTER Phase 1 telemetry fixes.
  NOTE: root pyproject pins UPSTREAM mlx-lm/mlx-vlm, not the local forks --
  fork-side wins don't reach the server until upstreamed/repointed.

## The plan (as executed 2026-07-05/06)

1. Rewrite frontend v2 as v3 per `docs/frontend_v3_spec.md` (the complete build
   contract -- §4 is the authoritative backend API contract, §8 the build order).
2. Fix whatever the build shook loose in the backend (§9 co-evolution ladder).
3. Audit the months-old model import/config/loading system.
4. Clean up the test suite + verify assumptions against current mlx/mlx-lm/mlx-vlm.

## 1. Frontend (`frontend/`, served at /; /v3 and /v2 both gone)

- **SOLID -- chat**: conversations CRUD, streaming w/ thinking blocks,
  edit/regenerate/delete via single-message delete & server-side generate,
  media by reference (schema v7), drag-and-drop & paste staging, model attribution,
  status telemetry line, mobile drawer, tab resume store re-adoption, row reuse
  with in-place reconcile (content-visibility jumping eliminated).
- **SOLID -- shared layer**: `js/page.js` createPage lifecycle (hide/resume hooks),
  hash router, table-generated `api.js`, `streaming.js` (typed SSE, `streamMessages`
  and `streamGenerate` sharing `streamTypedSSE`), settings panel & global drawer
  (null = backend-cascade contract, `show_special_tokens` wired).
- **SOLID -- notebook, models, perf, explore**: notebook & explore migrated to
  `POST /v1/messages` (Phase 3b); models page has discovered vs config distinction
  + editable scan watch folders; perf page has no-polling perf; token explorer
  has $O(N)$ streaming fragment optimizations.
- **SOLID -- visual design & layout**: impeccable audit + polish across all pages;
  iOS Safari scroll anchoring fix (`@supports (overflow-anchor: auto)`);
  modern `@supports (field-sizing: content)` textarea auto-sizing decoupling
  forced layout reads; canonical CSS design tokens.
- **SOLID -- cutover (v1.77.0)**: retiring v2 / promoting v3 is COMPLETE.
  `apps/heylook-frontend-v2/` deleted; `/v2` returns 404 (pinned by contract test);
  v3 at `/v3` is the sole frontend.
- **SOLID -- E2E & render suites**: `tests/e2e/` (puppeteer-core + system Chrome,
  chat 46/46, pages 43/43 live-green) + model-free `bun run e2e:render` (36/36 checks).
- **HALF-BAKED -- j-space visualizer track (v1.34.36-.37, v1.79.7)**: click-to-pin
  readout (strip rows + heatmap cells, Esc/arrow-key walk, same-top-token echo,
  onset marker), layer-range slider + aggregation detail panel, provisional lens
  badge, matrix performance optimizations (v1.79.7 single-pass iterative min/max,
  fast cell lookup). Live streaming (SSE) and interactive interventions remain open.
- **No batch page**: dropped from v3 scope on purpose (spec §6). Nothing
  server-side either -- the endpoint went in v1.79.66, the batch internals
  (`mlx_batch_text.py`, `schema/batch.py`, `create_batch_chat_completion`) in
  v2.0.57.

## 2. Backend changes v3 depends on (all committed, v1.31.1-v1.32.0)

- **SOLID -- crash fixes** (each root-caused from evidence, deterministic
  repro before/after, regression-tested):
  - radix snapshots materialized on the generating thread (v1.31.1) --
    "no Stream(gpu,N)" on prefix reuse; A/B proven 4/4 crash -> 4/4 clean.
  - persistent pinned-executor pool (v1.31.2) -- MLX threads are NEVER
    destroyed; per-request thread teardown aborted the whole process via
    MLX's thread-local CompilerCache destructor (SIGTRAP, two matching
    .ips crash reports). See tests/unit/test_streaming_executor_pool.py.
- **SOLID -- SSE error contract** (v1.31.1): generation failures are
  `data: {"error":{...,"code":"generation_failed"}}` + `[DONE]` (OpenAI, route removed v1.79.66),
  `event: error` (Messages), HTTP 500 (non-streaming) -- never assistant
  content. Contract-tested. v3 handles it; **v2/legacy do NOT** (empty
  response on failure -- accepted for retiring UIs).
- **SOLID -- error altitude (v1.33.0)**: provider now RAISES typed
  GenerationFailed / InvalidGenerationRequest (400) instead of yielding an
  is_error sentinel; batch and RLM fail loudly through their existing
  handlers instead of concatenating error text. Streaming wire contract
  unchanged (v3 needed no edits). Contract-tested; 774 passed.
- **SOLID -- request defaults** (v1.32.0): global sampler floor 0.1/512 ->
  0.7/4096 (`GLOBAL_SAMPLER_FLOOR`); imports stamp default_preset
  "balanced" (was deprecated "moderate"). UI-visible: bare chat requests no
  longer near-greedy or truncated at 512 tokens. Unit-tested; live-verified
  standard cache; the long-generation live check timed out (slow 32B model)
  so 4096-cap behavior is unit-verified only.
- **SOLID -- import defaults** (v1.31.3): KV quant is RAM-relative (>35% of
  unified memory), max_kv_size NEVER defaulted (it silently truncates
  context). models.toml migrated: everything <67GB -> standard cache; the
  122GB/155GB giants keep 8-bit KV uncapped; max_loaded_models=2,
  idle_unload_seconds=0 for this 192GB box.
- **SOLID -- config strictness** (v1.32.0): extra="forbid" (typos fail at
  load), kv_bits Literal[2,4,8], kv_group_size Literal[32,64,128],
  rotating-requires-max_kv_size validator, max_queue_depth is a real field.
  `quantized_kv_start` REMOVED (was dead config) -- strip it from any old
  models.toml. Importer size_gb now from safetensors bytes (name regex was
  returning params-count as GB).
- **UNCERTAIN -- radix gate for non-standard caches** (v1.32.0): lookup+store
  now bypassed unless cache_type=standard with no max_kv_size (fixes a
  documented silent-wrong-output risk). Unit-tested via mocks; NOT yet
  exercised live against a quantized-cache giant (122B/235B) -- behavior is
  "radix off for them", which is safe but means no prefix reuse there.

## 3. Model import/config audit -- findings fixed vs deferred

Fixed: everything in section 2 above. Deferred (documented, not built):
- typed GenerationFailed refactor (TODO.md, batch/RLM behavior change);
- re-import is skip-not-update and `already_configured` matches by id only;
- update-on-reimport flow;
- upstream MLX bug report (CompilerCache TLS destructor drops Python refs
  without the GIL -- .ips reports in the macOS DiagnosticReports folder).

## 4. Test-suite + library-drift cleanup -- DONE (v1.32.1)

- **SOLID -- library drift**: every load-bearing mlx/mlx-lm/mlx-vlm
  assumption verified against the INSTALLED libraries (0.31.2/0.31.3/0.6.3,
  transformers 5.5.4): no broken sites. Fixed 3x mx.metal.device_info
  deprecation; deleted 2 dead transformers patches + the dead VLM
  strict-load fallback.
- **SOLID -- test consolidation**: -26 tests without coverage loss (drifted
  fake provider file deleted, tautological classes removed, duplicates
  folded, uninterruptible timeout payload fixed). 760 passing (713 unit).
  tests/README.md scrubbed of false "pre-existing failures" claims.
- **KNOWN GAPS left on purpose** (noted in-place in the test files): real
  coverage for the prefill-convention logic (mlx_provider) and
  _extract_from_layer index math (hidden_states) needs small refactors to
  expose testable helpers -- the deleted tests only asserted their own math.
- One unexplained single-run flake earlier on 2026-07-06 (1/778, never
  reproduced; name not captured). Watch for recurrence.

## Invariants that bite (learned the hard way)

- tests/unit green with 0 unexpected skips (Metal-gated skips OK); any
  failure is a regression.
- NEVER destroy a thread that ran MLX work (process abort); executors are
  leased from _PinnedExecutorPool, never shut down.
- Radix snapshots must be mx.eval'd before insert; radix only for
  cache_type=standard without max_kv_size.
- Verification of /v3 in a browser: puppeteer-core + system Chrome;
  claude-in-chrome blocks localhost by policy.

## Blockers

None.
