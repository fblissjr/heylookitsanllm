# scripts/

Last updated: 2026-12-20

Standalone developer/ops scripts. All are run with `uv run` (PEP 723 headers
provision their own deps where noted, so they don't add anything to the project
environment). Flat by design -- a handful of files don't need subdirectories, and several
are referenced by path from `AGENTS.md`, `.claude/rules/`, `docs/`, and `tests/`, so moving them
would just create churn.

| Script | What it does | Run |
| --- | --- | --- |
| `setup.py` | **Interactive & flag-driven first-time onboarding** (PEP 723 stdlib-only, runs before `.venv` exists). Inspects platform, unified RAM / Metal working set, and toolchain; creates an override-only `heylook.toml` without clobbering an existing one; runs `uv sync --no-dev` (or `--dev`); seeds bundled starter presets; optionally runs `build_mlx.py` (`--mlx-overlay`), `build_llama.py` (`--llama`), or `heylookllm service install` (`--service`); offers to install or print commands for any missing optional build prerequisites (`cmake`, Xcode Metal Toolchain, whose download is pinned to the Xcode build via `build_mlx.metal_toolchain_download_cmd`); and reports discovered models, paired drafters, and RAM fit via `heylook_llm`. | `uv run scripts/setup.py [--check] [--models-dir DIR] [--mlx-overlay] [--llama] [--service] [--yes]` |
| `build_llama.py` | **Clones and builds llama-server** (llama.cpp) -- the one dependency `uv sync` cannot install, because it is a C++ binary. Builds three tools beside it, from the same commit: `llama-bench`, for any spawn-flag question (`build/bin/llama-bench -m X.gguf -p 512,4096 -n 128 -ub 512,2048 -fa 1 -r 3`), `llama-fit-params`, llama.cpp's own memory projector, which prints the per-device model/context/compute split without loading the weights (`build/bin/llama-fit-params -m X.gguf -ngl 999 -np 1 -ub 2048 -fitp on`), and `ggml-rpc-server`, the `ggml-rpc` worker daemon for distributed multi-Mac inference (`--rpc`). The projector flag is not accepted by `llama-fit-params`, so an mmproj is costed separately. Newest `b<N>` release tag by default (`--rev` for anything else, `--status` to report, `--rebuild` after an Xcode bump). Never touches pyproject/uv.lock. Build settings and their rationale: below. | `uv run scripts/build_llama.py [--rev REV] [--status] [--rebuild] [--clean] [--openmp] [--lto] [--ui]` |
| `build_mlx.py` | **Unified MLX stack updater** outside the repo under `~/.heylook/`, keeping `pyproject.toml` and `uv.lock` on clean PyPI releases. Zero-flag `uv run scripts/build_mlx.py` builds `mlx` (`origin/main` + any recommended open PRs, currently none -> `~/.heylook/mlx/overlay`, auto-skipping PRs already merged into `HEAD`, skipping rebuilds when unchanged (the manifest records the Xcode build, Metal compiler and SDK; a change counts as out of date and builds from a fresh tree, because MLX's kernel build steps do not depend on the compiler), stopping before any compile with the Metal Toolchain download pinned to the active Xcode build when `xcrun metal` cannot run, and auto-pruning `~/.heylook/mlx/dist/mlx-*.whl` to keep `--keep-wheels` newest wheels, default 2, plus the active manifest wheel). Supports `--only`, `--with` (e.g. `transformers`), `--rev`, `--pr`/`--no-prs` (mlx only), `--rebuild` (from-scratch compile of the recorded rev in a fresh build tree, wheels kept), `--status`, `--remove`, `--prune-wheels`, `--keep-wheels N`, opt-in `--upgrade-pypi`, and `--verify-compile` (full from-scratch C++ + Metal compile of the recorded rev, or `--rev`/`--pr`, in a throwaway git worktree with an import check; stages nothing, so the live overlay, manifest, checkout, and `.venv` stay untouched; `--keep` retains the scratch tree). `src/heylook_llm/mlx_overlay.py` auto-discovers every overlay at startup with automatic stand-down when `.venv` PyPI is strictly newer; `$HEYLOOK_OVERLAYS=0` (or `$HEYLOOK_MLX_OVERLAY=0`) disables overlays. | `uv run scripts/build_mlx.py [--only PKG] [--with PKG] [--status] [--prune-wheels] [--remove [TARGET]]` |
| `build_coreai_worker.py` | **Builds and stages `heylook-coreai-worker`** from a sibling `heylookitsanllm-macos` checkout (or `--source` / `$HEYLOOK_MACOS_SRC`) with `HEYLOOK_ENABLE_COREAI=1` (`Release` CoreAI-only by default, ~16 MB), atomically installing `~/.heylook/bin/heylook-coreai-worker` plus a sibling `.json` build stamp and cleaning temporary DerivedData on exit. Builds with `CLANG_COVERAGE_MAPPING=NO` (the package's test target makes Xcode's auto-generated scheme instrument even a Release build) and refuses to stage a binary that still carries `__llvm_prf`/`__llvm_cov` sections. | `uv run python scripts/build_coreai_worker.py [--status] [--configuration Release\|Debug] [--verify-model DIR]` |
| `build_ane_embeddings.py` | **Exports and compiles standalone CoreML ANE `EmbeddingGemma 2` bundles** (PEP 723 Python 3.12 script via `uv run --script`, zero `.venv` mutation): `--status` inspects compiled `.mlmodelc` towers and `metadata.json` Multi-Function buckets offline; `--dry-run` prints export shapes without writing; `--components vision,audio,text` exports FP16-safe CoreML MLPrograms including a deduplicated Multi-Function `EmbeddingGemma2TextANE` (`seq_128`, `seq_256`, `seq_512`, `seq_1024`, `seq_2048` sharing one weight file with `|i - j| <= 512` local-window masks for `T > 512`); `--compile` compiles `.mlpackage` bundles to `.mlmodelc` via `xcrun coremlcompiler`. | `uv run --script scripts/build_ane_embeddings.py --checkpoint DIR [--status \| --dry-run] [--components text\|vision\|audio] [--buckets 128,256,512,1024,2048] [--compile]` |
| `embedding_ane_parity_probe.py` | **Cross-runtime ANE vs MLX-BF16 EmbeddingGemma 2 golden parity probe**: generates deterministic synthetic text (short + near-2048), image (`140`- and `280`-token ANE buckets), audio (`1.0s`, ragged `1.3s`, and `26.0s`), and optional `4.0s` windowed video fixtures against a running `heylook` server, asserting finite unit-norm vectors and cross-runtime cosine agreement (`--min-cosine`). | `uv run python scripts/embedding_ane_parity_probe.py [--server URL] [--ane-model ID] [--mlx-model ID] [--min-cosine 0.99] [--json]` |
| `build_tts_prosody_pack.py` | **Packages standalone `Qwen3-TTS` `CustomVoice` sidecars**: `--status` inspects capabilities, sidecars, and `builtin_voices` vs `registered_voices` offline; `--extract-speaker-encoder` slices bit-exact `speaker_encoder.*` tensors from a donor `Base` checkpoint into `<model_dir>/speaker_encoder/` (zero MLX imports) so `CustomVoice` stays self-contained; `--sync-voices` copies `.wav`/`.txt` voices while skipping built-in speaker collisions; `--build-prosody-pack` extracts the speaker-orthogonalized mid-layer `prosody_axes/` safetensors pack on Metal. | `uv run python scripts/build_tts_prosody_pack.py --model ID\|DIR [--status] [--extract-speaker-encoder] [--sync-voices] [--build-prosody-pack]` |
| `convert_mlx.py` | **Unified native pure-MLX converter, lossless vendor repacker, calibrated `oQe` quantizer, and fusion-safe quantizer** across Heylook's owned native families and drafters (`models/registry.py`, backed by `_quant_ops.py`, zero `mlx_vlm`): `--mode qat` performs exact `Q4_0` grid recovery (`k in 8..1` + FP32 LSQ refit, `biases = -8 * scales` in `bfloat16`, fail-closed on off-grid decoder projections), `--mode ct` (alias `ct_int4`) losslessly repacks `compressed-tensors` checkpoints (WNA16 2/3/4/5/6/8-bit sym & packed-zero-point asym, MXFP4, MXFP8, NVFP4 with fail-closed zero-point / MX NaN / non-unit NVFP4 guards), `--mode oqe` runs pure-MLX calibrated affine quantization (`E[x^2]` imatrix incl. per-expert MoE `SwitchLinear` + BF16-aware Metal LSQ refit + optional `--oqe-refine` MACaQ Flip-Refinement), `--mode quantize` runs fusion-safe recipes (`uniform`, `moe_8_4`, `moe_8_5`, `moe_8_6`, `moe_8_4_down6`, `4b_g64_body_8b_head`) plus data-free microscale observers (`--mxfp4-scale ceil_x`, `--nvfp4-scale 4over6`) and architecture-verified offline Hadamard rotations (`--hadamard-rotate`: Gemma 4 R2, Qwen 3.5 R1) while blocking accidental RTN on `quant_type='q4_0'` configs, and `--mode mistral5`/`int4` delegate to `pack_mistral5.py`/`pack_muse_glimmer_int4.py`. Isolates `model-vision.safetensors`/`model-audio.safetensors`/`model-mtp.safetensors`, copies sidecar files verbatim (no `save_pretrained`, no `.cache/` debris), supports `--external-ple`, and `--verify` checks `-bias/scale == 8.0`, dequant parity, and strict registry reload. | `uv run python scripts/convert_mlx.py <src_dir> <dst_dir> [--mode auto\|qat\|ct\|quantize\|oqe\|copy\|mistral5\|int4] [--recipe uniform\|moe_8_4\|moe_8_4_down6\|4b_g64_body_8b_head] [--bits 2\|3\|4\|5\|6\|8] [--group-size 16\|32\|64\|128] [--oqe-refine] [--hadamard-rotate] [--verify] [--overwrite]` |
| `_quant_ops.py` | Pure-MLX quantization kernels and helpers imported by `convert_mlx.py`: tight affine bit-packing (2/3/4/5/6/8-bit), general `compressed-tensors` / `w4afp8` / `Q8_0` lossless repackers, data-free `mxfp4_ceil_x` (`c=7.25`) and NVFP4 Four-Over-Six observers, `oQe` Metal LSQ refit + MACaQ Flip-Refinement + MoE-aware imatrix hooks, and architecture-verified offline SpinQuant R1/R2 Hadamard rotations. | imported by `convert_mlx.py` |
| `pack_mistral5.py` | **Losslessly pre-packs raw Mistral 5 (`NemoChonk` Nano & Flash) snapshots for fast MLX loading**: streams each raw `consolidated-*.safetensors` shard sequentially once in bounded RAM, reuses canonical `sanitize_mistral5_weights` / `sanitize_mistral5_mtp_weights` block-by-block (including direct `fc2_parts` partitioning on Flash), writes block-contiguous `model-00001-of-NNNNN.safetensors` shards plus isolated `model-root.safetensors`, `model-vision.safetensors`, and `model-mtp.safetensors` shards with `model.safetensors.index.json`, and supports `--verify` strict lazy load + bundled MTP compatibility verification. | `uv run python scripts/pack_mistral5.py <src_dir> <dst_dir> [--max-shard-gb 5.0] [--no-mtp] [--overwrite] [--verify]` |
| `pack_muse_glimmer_int4.py` | **Losslessly repacks QAD INT4 or quantizes BF16 Muse-Glimmer 1.5 target and DFlash-2 assistant checkpoints for native MLX**: streams shards sequentially in bounded RAM (carrying cross-shard split tensor groups in `pending_modules`), `--mode int4` repacks Meta `fractional_q4` (`gs=256 -> 64/128`) plus mixed vision `int4`/`int8` with BF16 `scales`/`biases` and optional `--verify` code/cosine check, and `--mode quantize` builds 8-bit target and 4-bit DFlash-2 assistant packs. | `uv run python scripts/pack_muse_glimmer_int4.py <src_dir> <dst_dir> --mode int4\|quantize [--group-size 64\|128] [--bits 4\|8] [--overwrite] [--verify]` |
| `chat_templates.py` | **Builds, validates, lists, and installs bundled creative chat-template variants** under `src/heylook_llm/data/chat_templates/` (`muse_glimmer_1_5`, `muse_glimmer_1_0`, `gemma4`, `qwen4`, `qwen3_8`) from single-source builders; checks drift, `validate()`, `prefix_stability()`, `block_system_content_warning()`, `llama_engine_gaps()`, parser routing, and optional HF `AutoTokenizer` round-trips (`--model-dir FAMILY=DIR`). | `uv run python scripts/chat_templates.py build\|check\|list\|install ...` |
| `probe_qwen4_moe_anatomy.py` | **Profiles Qwen4's `40x256` MoE router gates, `40x512` `shared_expert` neurons (`L#S#`), `GR Write` branch shares, and Layer-1 PLE engrams**: captures real thinking + answer trajectories across 6 topic-matched twin pairs (edgy vs. neutral in the same genre/domain), classifies within-trace `think_safety_audit` vs. `think_task_plan` clauses with cross-pair breadth filtering (`n_pairs`), writes schema-valid `heylook_anatomy_v1` captures into `data/anatomy/`, and optionally evaluates reversible thinking-only MoE router biases and floor-safe `shared_expert` clamps on a blind held-out suite (`--eval-held-out`). | `uv run python scripts/probe_qwen4_moe_anatomy.py --model DIR [--eval-held-out]` |
| `rpc_worker.sh` | Starts `ggml-rpc-server` from the canonical `build_llama.py` build on a secondary Mac (e.g. over Thunderbolt Bridge `worker.local:50052`) with `-c` local SSD tensor hash caching enabled by default. | `scripts/rpc_worker.sh [--host <worker-ip>] [--port 50052] [--no-cache]` |
| `mlx_pipeline_worker.py` | **Distributed MLX pipeline worker and 2-rank smoke runner.** Loads a model with `selective_pipeline_load` (filtering off-rank safetensors keys before `sanitize_weights`) and runs `run_pipeline_worker_loop` on Rank >= 1 (or a 2-rank greedy smoke prompt when `--smoke-prompt` is passed under `mlx.launch`). | `mlx.launch -n 2 uv run python scripts/mlx_pipeline_worker.py --model-path DIR [--ratios 0.8,0.2] [--smoke-prompt TEXT]` |
| `distributed_probe.py` | **Multi-Mac distributed inference diagnostic & smoke harness.** `preflight` checks binaries (`llama-server` + `ggml-rpc-server`), `heylook-build.json` (`GGML_RPC=ON`), `bridge0`, and peer TCP; `mlx-local` runs a 1-rank vs 2-rank (`mlx.launch -n 2`) greedy parity test; `mlx-cluster` runs a multi-Mac `mlx.launch --backend ring --hostfile` test; `gguf-rpc` compares single-node vs distributed `ram_fit` and runs `llama-fit-params` against a remote `ggml-rpc-server`. | `uv run python scripts/distributed_probe.py preflight\|mlx-local\|mlx-cluster\|gguf-rpc ...` |
| `guard_stable_channel.sh` | **Pre-commit guard** (wired into the git hook): keeps public `pyproject.toml` and `uv.lock` on clean PyPI releases (plus self `editable = "."`), blocking external git sources, local path sources, and `latest` channel overrides unless `HEYLOOK_ALLOW_CHANNEL_COMMIT=1`. Use `scripts/build_mlx.py` for local git tracking. | runs from the hook; manual: `scripts/guard_stable_channel.sh` |
| `check_version_sync.py` | **Pre-commit guard** (wired into the git hook): the newest `## [x.y.z]` heading in `CHANGELOG.md` must equal `__version__`, read from the STAGED blobs. Stdlib only and fails closed. Replaced a hookify reminder that never ran while the plugin was disabled. | runs from the hook; manual: `scripts/check_version_sync.py` |
| `hooks/git_add_guard.py` | **Claude Code PreToolUse hook** (Bash), wired in `.claude/settings.json`: refuses `git add -A/--all/-u/--update/./:/` and `git commit -a/--all`, because parallel sessions share this checkout. Stage files by name. Heredoc bodies are ignored. | runs from Claude Code; `tests/unit/test_git_add_guard.py` |
| `hooks/config_toml_posttool.py` | **Claude Code PostToolUse hook**, wired in `.claude/settings.json`: after an edit to `heylook.toml` it runs the validation the server runs at startup, and exits 2 with the error so the model sees it at edit time. Ignores every other file. | runs from Claude Code; manual: pipe a hook payload into it |
| `dev_server.sh` | Spawns an **isolated** heylookllm server for live verification (temp DB, RAM pre-flight, server-owned load+warm readiness). Same warm contract as `tests/e2e`. The `dev-server` skill wraps this. | `scripts/dev_server.sh start\|stop\|status [--port N] [--model ID]` |
| `gguf_probe.py` | Direct llama-server diagnostics for one GGUF model, BELOW `dev_server.sh` (no FastAPI/DB): /props modalities, thinking-template on/off diff, one-shot gen w/ tps + draft acceptance, LoRA attach + off/on A/B, auto-teardown. Sidecar pairing via the importer's pickers. | `uv run python scripts/gguf_probe.py <model-dir> [--spec-type draft-mtp] [--lora A.gguf --lora-ab]` |
| `gpu_wired_limit.sh` | **GPU wired limit** (`iogpu.wired_limit_mb`), the one lever that enlarges the Metal working set both engines size against (~84% of RAM at the OS default). `status` reads it and reports whether the boot job is actually LOADED and last exited 0 (not merely whether the plist exists); `set`/`install` raise it now / at every boot (root); `uninstall` removes the daemon. The admin fit panel and a Metal compute-error message print the value to use. | `scripts/gpu_wired_limit.sh status` · `sudo scripts/gpu_wired_limit.sh install [MB]` |
| `chain_probe.py` | **MLX prompt-cache restore check**: each hop of a multi-turn chain (extends, then one edit) runs fresh and restored at temperature 0, and the texts must match with the restored run reporting `reused`. Every extend hop must restore (an edit may re-prefill); exits 1 on a mismatch or a missed required restore. In-process (the default) a divergence is judged at its first differing token with one fresh forward pass: a NEAR-TIE (the two picked tokens are the top two, within one bf16 quantum) is not a failure. `--server` probes a running server instead, with no tie verdicts. Run it on each model class a cache, trim or position change touches; unit tests on fakes cannot see this class. | `uv run python scripts/chain_probe.py --model ID [--server URL] [--out DIR]` |
| `logit_parity_probe.py` | **Teacher-forced per-position logit KL & top-1 parity probe** across any two MLX checkpoints (ID or path): feeds one deterministic chat-templated (or `--raw`) token stream spanning past the sliding window (`--seq-len 1536 --chunk-size 512`) sequentially through `--ref` and `--cand` (freeing `--ref` before loading `--cand`), reporting pre-window / post-window / overall KL(`P_ref \|\| P_cand`), top-1/top-5 agreement, logit MAE/max-abs, and optional `--check-dense-prefill` (`HEYLOOK_DENSE_PREFILL=0` vs default). | `uv run python scripts/logit_parity_probe.py --ref ID_OR_DIR --cand ID_OR_DIR [--seq-len 1536] [--chunk-size 512] [--check-dense-prefill] [--out FILE]` |
| `perf_ab.py` | **Speed and memory A/B** of one model across code versions (git revs through worktrees, import verified) or configs (JSON merged into the model's config), or MLX builds and kernel switches (`--arm-env NAME:KEY=VALUE`, e.g. `HEYLOOK_MLX_OVERLAY=<unpacked wheel>` or `HEYLOOK_NATIVE_GDN=off`; each run records the mlx it imported, an arm that pinned an overlay and got another build stops the run, and an arm whose rounds saw two builds is contaminated). One arm per fresh process, alternating rounds, warmup dropped, page cache primed, and a wait for a quiet machine before each arm. Streams live per-rep progress to stdout as each workload completes. The `followup` workload reports the second turn's decode as `followup_decode_tps`, the number a prefix-cache change moves (`decode_tps` is the cold first turn). Supports optional `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--thinking`, `--thinking-budget`, `--reasoning-effort`, and `--max-tokens` flags, records active runtime bindings (`_heylook_*` stamps/patches), completion metadata (`thinking_chars`, `reply_chars`, `finish_reason`), and passive speculative round telemetry (`drafted`, `rounds`, `accept_hist`, `tokens_per_round`) as `(info)` lines. Samples process footprint (llama-server child included), MLX active/cache/peak, wired/swap/pressure, CPU and GPU (ioreg) during the run. `report` calls a change only when both arms have enough values, the ranges separate and the difference clears `MIN_EFFECT`; it withholds the overall verdict when other inference ran. Records go to `data/perf/` with their conditions. | `uv run python scripts/perf_ab.py run --model ID --arm base=HEAD~1 --arm new=. [--top-k 20 --thinking]` · `... report FILE` |
| `mlx_profile.py` | **In-process MLX binding & phase profiler** for any served MLX model (single model load, three clean passes so `mx.eval()` barriers never distort unperturbed tok/s). Pass 0 prints all active `_heylook_*` binding stamps, `_heylook_patch` wrappers, resolved draft `block_size`, and `b1_runner` eligibility (`--list-modules` lists submodule classes and exits). Pass 1 runs unperturbed generation at the model's own cascade defaults (or `--thinking` / `--no-thinking` / `--both-thinking` + sampler overrides), reporting TTFT, decode tok/s, drafted/accepted counts, tokens/round, and `accept_hist`. Pass 2 runs a short `--profile-steps` synchronized trace timing speculative phases (`draft_block`, `verify_target`, `walk_sample`, `draft_accept`, `verify_commit`) and optional `--trace-modules PATTERNS` submodules split by prefill vs decode. Records go to `data/perf/`. | `uv run python scripts/mlx_profile.py --model ID [--both-thinking] [--trace-modules router,hyper_conn]` |
| `_inproc.py` | Shared by the in-process instruments: the router's config resolution (validated), running MLX work on one pinned thread in heylook's `generation_stream`, generic `_heylook_*` runtime binding inspection (`collect_runtime_bindings`), default perf output directory (`data/perf`), and `NEAR_TIE_MARGIN`. | imported |
| `ram_report.py` | **Memory pre-flight.** What is holding RAM (rolled up by app) and the ceilings that actually refuse a load: available RAM, the Metal working-set limit (roughly 84% of RAM at the OS default -- well below total), and the per-allocation buffer cap. With `--model`/`--path` it sizes the model the way it is really loaded (whole shard SET, plus mmproj/drafter sidecars) and checks it against each. `dev_server.sh` calls it in `--quiet` form. | `uv run python scripts/ram_report.py [--model ID \| --path DIR] [--headroom N] [--quiet]` |
| `export_openapi.py` | Exports the OpenAPI spec from the FastAPI app **without** running the server. | `uv run python scripts/export_openapi.py [--format yaml] [-o PATH] [--stats]` |
| `heylook.py` | **Heylook CLI wrapper** (also exposed as `uv run heylook`). Manages presets (`list`, single/bulk `export` to JSON or Markdown, single/bulk `import` with before/after diff confirmation and combined bulk diff view, `sync` for idempotent manifest/directory/`--bundled` starter-preset sync, and `assist` to revise presets with a local tool-calling model behind diff confirmation). Talks to the running server over HTTP by default and falls back to local SQLite when offline (`--db` forces direct DB). | `uv run heylook presets list\|export\|import\|sync\|assist ...` · `uv run scripts/heylook.py presets ...` |
| `vendor_frontend.py` | **Vendored frontend dependency manager** (marked, DOMPurify, and Swagger UI for `/docs`). `--verify` is offline (full-file SHA-256, plus the licence banner where a file has one) and wired into the git hook; `--check` also reports npm latest versions and OSV (GHSA/CVE) security advisories (`--json`, `--fail-on-vuln`, `--fail-on-outdated`, `--strict`); `--update` verifies npm tarball SRI (`dist.integrity` sha512) before extracting, installs the latest, and rewrites `version` + `sha256` in `vendor.json`. Stdlib only and run directly, NOT under `uv run` -- a pre-commit hook must not depend on the venv being synced. See "Vendored frontend libraries" below. | `scripts/vendor_frontend.py [--verify [--staged] \| --check [--json] [--strict] \| --update [--package NAME]]` |
| `js_security_watch.py` | **Scheduled JS dependency & security advisory watcher** (stdlib only). Audits vendored bundles via `vendor_frontend.py` plus any active non-archive `package.json` manifests against npm and OSV (GHSA/CVE), saves reports/history/alert dedup state under `~/.heylook/js-security-watch/`, optionally sends macOS Notification Center alerts (`--notify`), and manages a user-level macOS `launchd` LaunchAgent (`install`/`status`/`uninstall`, no `sudo`, default daily 09:00). | `scripts/js_security_watch.py [run [--notify] [--strict] \| status \| install [--hour 9] \| uninstall]` |
| `syntax_check.py` | Fast `ast.parse` sweep over the source tree -- a cheap pre-flight for syntax errors. | `uv run python scripts/syntax_check.py` |

## Dependencies

Dependency updates are plain uv -- there is no updater script, no CI, no
dependabot:

```bash
uv lock --upgrade && uv sync              # everything, newest releases
uv lock --upgrade-package mlx && uv sync      # one package
```

Public `pyproject.toml` and `uv.lock` stay on published PyPI releases (`mlx`,
`mlx-metal`, `transformers`, plus `editable = "."` for the repo itself).
Local bleeding-edge git tracking lives outside the repo under `~/.heylook/`
via `scripts/build_mlx.py` (`~/.heylook/mlx/overlay` and
`~/.heylook/overlays/<pkg>`) and `scripts/build_llama.py`
(`~/.heylook/llama.cpp`). `guard_stable_channel.sh` blocks external `git`
sources, floating refs, local path sources, and `latest` channel overrides in
staged `pyproject.toml` / `uv.lock` so stray local experiments cannot land by
accident. Committing one of those blocked overrides requires
`HEYLOOK_ALLOW_CHANNEL_COMMIT=1`.

## Vendored frontend libraries

The frontend has no build step, so its external dependencies -- `marked` and
`DOMPurify` for the app, Swagger UI for the `/docs` page -- are committed files
under `js/vendor/`, not lockfile entries.
Nothing about a committed file says where it came from, so before v1.79.72 the
only way to answer "are we current?" was to read a version banner out of a
minified bundle and hand-check npm. They had been a major version behind for
five months.

`js/vendor/vendor.json` is now the pinning record, and `vendor_frontend.py`
keeps it and the files honest:

```bash
scripts/vendor_frontend.py --verify    # offline: files vs manifest (sha256, banner where there is one)
scripts/vendor_frontend.py --check     # ... plus npm latest & OSV (GHSA/CVE) advisories
scripts/vendor_frontend.py --update    # SRI-verified download, install latest, rewrite manifest
```

The two halves are split on purpose. **Integrity is offline and fatal** -- full-file
SHA-256, plus the licence banner where a file has one, so the pre-commit hook can run it without a network
and a mismatch blocks the commit, because the files and the record must never disagree.
**Staleness and advisories need the network and are reported** -- an npm or OSV outage
is not a broken repo, so `--check` prints what is behind or affected and still exits 0
unless `--fail-on-vuln` (exit 2), `--fail-on-outdated` (exit 3), or `--strict` (also
exit 4 on network error) is passed.

In the hook it runs as `--verify --staged`, reading staged blobs (both `vendor.json`
and the vendored bundles) rather than the working tree: like `guard_stable_channel.sh`,
it judges what is being committed, so a dirty checkout cannot block an unrelated commit.
The hook itself lives in the untracked `.git/hooks/pre-commit.local`; the logic lives
here, in the repo.

**Scheduled watching:** `scripts/js_security_watch.py` wraps `vendor_frontend.py` and
also scans any active non-archive `package.json` manifests (e.g. `tests/e2e/package.json`)
for declared dependencies. Run `scripts/js_security_watch.py install` once to register a
user-space macOS LaunchAgent (`~/Library/LaunchAgents/com.heylook.js-security-watch.plist`,
default daily at 09:00 local time, no `sudo`) that writes reports and history under
`~/.heylook/js-security-watch/` and raises a deduplicated macOS notification whenever a
new CVE/GHSA advisory or newer npm release appears. Inspect with `status` and remove
with `uninstall`.

**Release step:** run `--check` before a release and name the answer, the same
way an uncovered `tests/smoke` arm gets named. That is the only thing that will
tell you a vendored library has moved or picked up an advisory.

Bumping is not automatic and should not be. `marked` in particular is a markdown
parser feeding an incremental renderer, and its majors have carried real
behavioural changes; after any update run `node tests/e2e/run.mjs`, which diffs an
incrementally-grown document against a whole-document render and carries the
scheme-guard and raw-HTML checks.

## llama.cpp is built, not installed

`uv sync` installs the Python packages but **cannot build a C++ binary**, so
llama-server comes from an explicit `uv run scripts/build_llama.py` (or any
binary you point `$HEYLOOK_LLAMA_SERVER` / `heylook.toml` `server_binary` at --
Homebrew's `llama.cpp` and upstream's prebuilt release binaries both work).
llama.cpp has no semver: upstream tags every merge to master as `b<N>`, and
that tag IS the release; the script builds the newest one by default.

The script clones (blobless, so it stays small while any rev is still
checkoutable), refuses to check out over a dirty tree, builds, verifies the
binary, and writes a `heylook-build.json` manifest next to it recording the
rev, the resolved cmake config and a `sha256` of the binary.

**We do not vendor llama.cpp, and there is no submodule.** No upstream source
or build output is stored in this repo, tracked or untracked; nothing needs
initialising, updating, or remembering. The checkout goes to a fixed directory
under your home directory (`.heylook/llama.cpp`) -- outside the repo, so a
multi-GB build tree can never be committed, packaged into an sdist or wheel, or
shipped to anyone. It is the same path on every machine, so docs and error
messages can name it, and the server's binary fallback finds a build there
with zero config. `--dir` or `$HEYLOOK_LLAMA_CPP_DIR` move it.

The script does **not** touch `$HEYLOOK_LLAMA_SERVER` -- it prints a note if
that variable currently points somewhere else (in which case the server keeps
using the old binary, not the new build).

Build settings, and why. The governing fact is that on Metal the arithmetic
runs in GPU shaders, so anything that only speeds up the CPU-side glue
(sampling, tokenizer, graph build, HTTP) buys noise and costs build time.

| Setting | Why |
| --- | --- |
| `GGML_METAL_EMBED_LIBRARY=ON` | the Metal shader SOURCE inside the binary, compiled by the OS at startup (`newLibraryWithSource`) -- it moves without dragging a shader file along, and shader code generation tracks the installed macOS, not Xcode (which is also why Xcode's optional Metal Toolchain component is not needed). Upstream's own macOS release build sets exactly this. |
| `GGML_RPC=ON` | enables the `ggml-rpc` backend in `llama-server` (`--rpc`) and builds the `rpc-server` worker binary for multi-Mac layer-split inference over Thunderbolt Bridge. |
| `BUILD_SHARED_LIBS=OFF` | one self-contained static binary, which is what a subprocess-spawning provider wants. |
| `GGML_NATIVE=ON` | `-mcpu=native`. We build for this machine, not for distribution -- hence also no `CMAKE_OSX_DEPLOYMENT_TARGET` pin, which upstream needs only for portable release artifacts. |
| `GGML_METAL` / `GGML_ACCELERATE` / `GGML_BLAS=Apple` | all three are already the upstream defaults on Apple; set explicitly so the build does not drift with a default change. |
| `GGML_CCACHE=ON` | rebuilds after a rev bump are near-free. |
| `LLAMA_BUILD_UI=OFF` | the WebUI re-provisions from a network bucket on every build. heylook drives llama-server over HTTP and never serves it. `--ui` opts back in. |
| `GGML_LTO=OFF` | whole-program opt at link only reaches that CPU glue, costs a multi-minute link, and defeats ccache (which caches compiles, not the LTO link). Upstream sets it on **no** platform. `--lto` opts in. |
| `GGML_OPENMP=OFF` | in ggml, OpenMP only threads the CPU graph-compute path, the BLAS backend and the quantizer. Without it `ggml_graph_compute_kickoff` drives ggml's own persistent threadpool -- same decomposition, same affinity and priority handling -- so this is a choice of thread runtime, **not** threading vs none. macOS has no libomp by default, so this is already what every upstream macOS binary and every mac benchmark runs on; setting it explicitly just stops the build changing meaning if libomp ever appears. `--openmp` opts in. |

**`--openmp` is a trap upstream, and the script defuses it.** ggml only
*warns* when OpenMP is missing (`ggml/src/CMakeLists.txt:225-232`) and links the
threadpool build anyway, so `-DGGML_OPENMP=ON` can produce a binary that is
byte-identical to a non-OpenMP one while every log and manifest says `ON`.
Verified on this machine: libomp installed via Homebrew, `-DGGML_OPENMP=ON`
alone (and even with `-DOpenMP_ROOT=`) still resolves
`GGML_OPENMP_ENABLED:INTERNAL=OFF`, because AppleClang needs the flags spelled
out. An A/B against such a build would "prove" OpenMP makes no difference while
measuring nothing. So `--openmp` passes the working AppleClang incantation, then
reads `GGML_OPENMP_ENABLED` back out of `CMakeCache.txt` after configure and
**refuses to build** if it came back OFF. The manifest records the resolved
cache values (`effective`), not just the requested args, for the same reason.

**A configure failure is retried once with `CMakeCache.txt` dropped.** cmake
caches every `find_package` result as a `FILEPATH` and never re-checks that the
file is still there, so a package manager upgrading a library out from under an
existing build tree leaves dangling paths that still read as *found*. Seen
2026-09-06: Homebrew replaced `openssl@3` 3.6.3 with 3.6.4, `FindOpenSSL`'s
`REQUIRED_VARS` (non-empty strings, not files) still passed, its imported
targets (guarded on `EXISTS`) were never created, and llama.cpp's vendored
cpp-httplib failed with `OpenSSL::SSL ... target was not found` -- a message
that names neither OpenSSL's absence nor the cache. The source was fine; the
tree was stale. The retry drops the cache file and nothing else, so objects and
the last good binary survive a heal that goes on to fail, and it fires only for
a **reused** tree: a fresh tree that fails to configure has a real problem.
`--clean` remains the bigger hammer.

Deliberately **not** set: `GGML_METAL_NDEBUG`. It compiles out load-time
logging only -- including the "allocated size is greater than the recommended
max working set size" warning. That is the ceiling that actually refuses loads
on this box (see `ram_report.py`), and a 138 GiB model against a ~161 GiB
working set is close enough that the warning earns its keep. No throughput to
gain, real diagnostics to lose.

## convert_gguf.py

Wrapper around the canonical checkout's `convert_hf_to_gguf.py`: local HF
safetensors -> GGUF text model (default `q8_0`, near-lossless, no
llama-quantize step) + `--mmproj` perception encoder at f16. torch rides a
`uv run --with` overlay -- nothing touches the repo venv. A brand-new
architecture may need the checkout at master
(`uv run python scripts/build_llama.py --rev master`) -- converter classes
land in llama.cpp's Python side separately from the C++ inference side.
Verify output with `scripts/gguf_probe.py` before registering it.
