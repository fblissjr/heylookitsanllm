# Sharp edges: repo conventions, dependencies, and tests

Part of [sharp_edges/](./README.md). Rules: [dependencies.md](../../rules/dependencies.md) · [tests.md](../../rules/tests.md).

## Repo conventions

### Hand-copied constant lists

A hand-copied constant list is a defect with a delay, not a style issue. This
repo already derives rather than copies: the reload set, the import allowlist
and `/v1/admin/model-options` all come off `effect` metadata precisely because
a hand-written second copy drifted. Three more copies drifted in one session
(2026-08-17): `conversation_generate_api._SAMPLER_KEYS` was a copy of
`samplers.REQUEST_SAMPLER_FIELDS` and silently dropped `reasoning_effort` on
the only surface that generates server-side; the resolved-path identity rule
existed in three places; and the reasoning-effort `Literal` union in three
more. The failure is silent in every case.

### Docs layout

AGENTS.md carries mechanisms; status lines there rot into being actively
wrong. The perf-distrust note did exactly that within a day. The release
bookkeeping rule (bump `__version__` with the CHANGELOG entry) exists because
the version was hardcoded-stale for weeks before 2026-07-20.

### Engine pins and dependencies

Root venv: plain `uv sync` (`uvloop` and `cachetools` are core deps). Public
`pyproject.toml` and `uv.lock` stay on clean PyPI releases (zero external git
SHAs; neither `mlx-vlm` nor `mlx-lm` is a dependency; `protobuf` is absent —
every MLX model ships `tokenizer.json`). `scripts/guard_stable_channel.sh`
blocks external git/local-path sources in staged `pyproject.toml`/`uv.lock`
unless `HEYLOOK_ALLOW_CHANNEL_COMMIT=1` is set
(`tests/unit/test_guard_stable_channel.py`).

Local bleeding-edge upstream builds live outside the repo under `~/.heylook/`
(`build_llama.py` -> `~/.heylook/llama.cpp`, `build_mlx.py` ->
`~/.heylook/mlx/overlay` and `~/.heylook/overlays/<pkg>`), auto-discovered by
`mlx_overlay.activate_all_overlays()` with automatic stand-down on ABI mismatch
or whenever `.venv` PyPI is strictly newer.

"Up to date" is not "it compiles" (2026-12-09, v2.0.369). v2.0.367 marked the
`MetalToolchain` item done after `build_mlx.py` ran, but the recorded mlx
revision had not moved, so `mlx_is_up_to_date` skipped the C++ build and no
Metal kernel was compiled; only `xcrun metal -v` had run. `--rebuild` would
not have settled it either: it reused the incremental CMake tree (unchanged
objects and `mlx.metallib` were not rebuilt; v2.0.441 changed that, below) and it
re-stages over the overlay a running server has loaded. `--clean` forces a full
compile but also re-stages.
`--verify-compile` builds the recorded rev (or `--rev`/`--pr`) in a throwaway
`git worktree` with an empty build tree, imports the wheel from a temp dir, and
deletes it, so a toolchain claim rests on a real compile and the live overlay,
manifest, checkout and `.venv` are left as they were.

A toolchain update never reaches the kernels in an existing build tree
(2026-12-14, v2.0.441). After the macOS and Xcode 27.3 update, a bare
`xcodebuild -downloadComponent metaltoolchain` installed the toolchain for the
previous Xcode build; the active Xcode reported its own as uninstalled and
`xcrun metal` refused to run. The download pinned with `-buildVersion <Xcode
build>` fixed it. The owner's next `build_mlx.py --rebuild` recompiled the C++
but kept every `.air` and `mlx.metallib` from an older Metal compiler: MLX's
kernel build steps depend on their `.metal` sources and headers only
(`mlx/backend/metal/kernels/CMakeLists.txt`), so neither a new compiler nor a
new SDK reruns them. The kernels still matched the CPU on the GPU, so this was
a provenance gap, not a wrong result. `build_mlx.py` now records the Xcode
build, Metal compiler version and SDK in the manifest and treats a change as
out of date, building from a fresh tree; `--rebuild` always builds from a fresh
tree (wheels kept); and `metal_toolchain()` stops before any compile with the
pinned download command when `xcrun metal` cannot run. `scripts/setup.py`
offered (and could auto-run) the same bare download; since v2.0.442 it imports
`build_mlx.metal_toolchain_download_cmd` and pins it to the build of the Xcode
its fix makes active, or asks for a rerun when that build cannot be read yet.

The CoreAI worker shipped with code-coverage instrumentation (2026-12-14,
v2.0.443). Checking the post-27.3 rebuild of `heylook-coreai-worker` found
`__llvm_prf_*` and `__llvm_cov*` sections: every target, dependencies
included, compiled with `-fprofile-instr-generate -fcoverage-mapping`, and the
worker wrote `default.profraw` into its cwd on exit (the server runs it in a
temp work dir it removes, so nothing piled up). No scheme or manifest asked for
it: `heylookitsanllm-macos` has a test target, and Xcode's auto-generated
package scheme then builds a plain Release `xcodebuild build` with coverage. A
one-file package reproduces it with a test target and not without.
`-enableCodeCoverage NO` is refused outside `test` and
`CLANG_ENABLE_CODE_COVERAGE=NO` changes nothing; `CLANG_COVERAGE_MAPPING=NO`
removes it, and `build_coreai_worker.py` now passes it and refuses to stage a
binary that still has those sections. The same check found the worker's
LC_BUILD_VERSION reading `sdk 27.2` under Xcode 27.3: the Swift driver's link
step calls clang without `SDKROOT`, so clang records the deployment target as
the SDK version. The compile and link used the 27.3 SDK; only the label is
wrong, and it is not ours to fix.

MLX speculative decoding (v2.0.187+): `b1_runner` supports native MTP and DFlash drafters (`MLXProvider._load_drafter()` fails closed on unsupported drafter types before quantization or target binding, `v2.0.496`). A round delivers several tokens per step, so stop-token checks must inspect every token in the round rather than only the last token.

Distributed MLX pipeline `B=1` undrafted contract & chunked-prefill `Recv` anchor (v2.0.497): `mlx_pipeline.py` runs strictly `B=1` and undrafted when `world_size > 1` (`MLXProvider._load_drafter()` sets `drafter_skipped`, and `vlm_engine.drafting_blocker_info` returns `"pipeline_parallel"`). During `b1_runner` chunked prefill, `logits` is discarded and only `[c.state for c in prompt_cache]` is evaluated; because Rank 0's final layer slot holds a zero-byte `_OffsetStubCache` (`state == []`), `_FinalStageRecvWrapper` must anchor `Recv(h)` onto Rank 0's last owned layer cache (`caches[end_layer - 1]`) via `weakref` (and `_coordinated_call` must re-anchor `_pending_recv` after `PrefixCacheStore.lookup_full()` restores a fresh stub) or MLX dead-code-eliminates `Recv(h)` and deadlocks the ring. Post-init `load_model()` failures send `CMD_UNLOAD_MODEL` so Rank 1 unwinds cleanly, and control-port transfers use bounded timeouts (`CONTROL_STREAM_TIMEOUT_S`).

Nested VLM configs and media boundaries (v2.0.247): on nested VLM checkpoints such as Gemma 4, `image_token_id` and `audio_token_id` live on outer `model.config` and `processor`, not on `language_model.config` (`TextConfig`), so media-token discovery must inspect all three to avoid splitting a contiguous bidirectional image span across a prefix-cache boundary.

Out-of-repo MLX source builds (2026-11-19, updated v2.0.260). `pyproject.toml` and `uv.lock` keep
PyPI `mlx` and `mlx-metal` pins intact, while `scripts/build_mlx.py` (mirroring
`scripts/build_llama.py`) clones `ml-explore/mlx` to `~/.heylook/mlx`, checks out
a pinned rev plus optional `--pr` merges, builds a self-contained wheel containing
`mlx.metallib` / `libmlx.dylib`, and verifies `mlx.__version__` and Metal load
inside the canonical unpacked overlay at `~/.heylook/mlx/overlay`. Starting in
v2.0.260, `src/heylook_llm/mlx_overlay.py` runs in `server.py` and
`scripts/mlx_pipeline_worker.py` BEFORE first `import mlx` (so `server.py`
keeps `ModelRouter` lazy inside `main()`), picks up `~/.heylook/mlx/overlay`
(`$HEYLOOK_MLX_DIR/overlay`) automatically with zero config, honors
`$HEYLOOK_MLX_OVERLAY` overrides or `0`/`off`/`pypi` disable values, respects an
explicit `$PYTHONPATH` containing `mlx`, and automatically stands down to `.venv`
PyPI `mlx` on Python ABI mismatch or whenever `.venv` carries a strictly newer
PyPI release. Prefer `--overlay` when another `heylookllm` process or `pytest`
uses `.venv`; when `--install` is used intentionally, plain `uv run` auto-syncs
`.venv` back to `uv.lock` unless `--no-sync` or `.venv/bin/python` is used.

## Tests

### Live smoke and the RAM pre-flight

The browser suite drives the real frontend against a stubbed `/v1`, which
left the store's own rules and the generation lifecycle unverified; live
smoke talks to a real server and no stub at all. "Served but not run"
prints differently from "no model of this engine exists", because the first
is the quiet one. The arms are `mlx-text` / `mlx-vision` / `gguf` (plus `audio`);
the MLX split is the served `vision` capability.

`scripts/dev_server.sh`'s RAM pre-flight sizes through `scripts/ram_report.py`,
which resolves a model through the same `discover()` / `merge_discovered()` the
router uses, so a discovered model sizes like an explicit one. It did not
until v1.79.44: it read `heylook.toml` alone (formerly `models.toml`), which is
override-only, so `--model <discovered-id>` refused to start on a model the
server serves. The related trap is worth more than the fix:
`ram_fit` returns 0.0 GiB for a path it cannot read, and 0 GiB clears every
ceiling, so a broken `model_path` printed `RAM pre-flight OK: ~0 GiB` and
exited 0, the gate waving through the exact case it exists to refuse. An
unsizeable model is now exit 2 with a reason, distinct from a memory refusal.
The same hole in the `/v1/admin/{id}/fit` route was closed in v1.79.56 (it now
422s through the shared `unsizeable_reason` predicate).

The release coverage standard is a Phase 4 standard, not a CI gate: there is
no CI here, and a gate nobody can run is worse than a rule somebody follows.
The standing Phase 3 gap, thinking depth on both MLX arms, exists because (as
of this writing) the only served MLX model advertising `reasoning_effort` is
gpt-oss-120b.

eval reports how many tasks ran on no model because its
`required_capabilities <= model_caps` filter is how a text-only `--models`
list ran zero vision tasks under a full green. `tests/helpers/engines.py`
replaced eval's own `fetch_models`.

### Browser E2E

The harness has no dependencies since v2.0.281. `tests/e2e/lib/cdp.mjs` starts
system Chrome and speaks the DevTools protocol with node's own `fetch` and
`WebSocket`, and a check is written against two primitives: run this function
in the page, and send this protocol call. The reason is an outage, not taste.
The suites were written against puppeteer's page object; v2.0.240 removed
`puppeteer-core` from `tests/e2e/` and left `launchBrowser()` throwing, and for
three weeks no browser check could start while `AGENTS.md`, the rules file and
two READMEs still named those suites as the frontend's checks. Two vendored
`marked`/DOMPurify updates landed in that window without the property check
that exists for them, and a frontend review (2026-11-24) found bugs the suites
could not have been run against. Keeping the suites would have meant a
puppeteer-shaped shim over the protocol (about thirty methods, request
interception, element handles), which is the same dependency rebuilt by hand,
so the owner chose to remove them and write checks natively. What was ported
and what was not is in `tests/e2e/README.md`; the paragraphs below this one
describe the removed suites and are kept as the record of why their checks
existed.

The E2E harness refuses to start when anything already listens on `E2E_PORT`
(v2.0.2), and that guard is load-bearing rather than tidy. The spawned child
loses the bind and exits, but that takes seconds, while readiness polls
`/v1/models` immediately: a stranger on the port answers, lists the model, and
every suite runs against it. Teardown then makes it self-perpetuating
(`stop()` returns early because our own child really did exit), so the
squatter captures the next run too. An orphan four releases stale was found
holding that port on 2026-09-06, and nothing in the output said so. A bind
test races the child for the port, which is why the probe connects.

The legacy `puppeteer-core` suites were retired in `v2.0.281` in favor of `tests/e2e/run.mjs` (dependency-free `node` + CDP) and `tests/e2e/ios-sim.mjs` (Mobile Safari via `safaridriver`, because Chrome emulation cannot reproduce iOS visual-viewport keyboard resizing). Keyed chat message-list reconciliation (ensuring open inline editors and drafts survive re-renders) was restored into `tests/e2e/run.mjs` in `v2.0.480`.

### Assertions aimed at strings the code never emits

An assertion aimed at a string the code never emits is indistinguishable from
a fixed bug, and it is the most-repeated own-goal in this repo. v1.79.79's URL
check matched `javascript:` against rendered HTML that says
`javascript&colon;`; v2.0.5's superseded-stream check matched the completion
line when the recovery line is what lands; v2.0.6 found the same check still
missing `MODEL_SWITCH_PREFIX` entirely and matching `still generating`
lowercase against a capital-S constant. The author of the code is the
worst-placed person to spot this in their own check, which is the argument
for an independent review pass rather than more self-checking.

### A tolerance sized to the signal, a case that reaches the branch (v2.0.391)

The Gemma 4 fused Experts check compared against upstream with an absolute
`5e-3` on outputs whose own magnitude was about twice that; a kernel that
dropped a routed expert moved the output by less than the tolerance and
passed. It now bounds the error in bf16 ulps of the output's magnitude and
counts fused-kernel launches, so a guard change that silently falls back to
upstream also fails. The sparse Leviathan check used one position where draft
and target agreed (no residual) and one where their supports were disjoint
(residual equals the target), so subtracting nothing from the residual passed
both. A case with overlapping supports now fixes the only valid bonus token.
Both were confirmed red under the matching mutation.

### MLX mocks and teardown crashes

A module-level `.start()` of an MLX `sys.modules` mock leaks mocks across the
whole session and fakes about 50 "Metal context" failures; that bug produced
the old pre-existing-failure allowlist.

The `gilstate_tss_set` interpreter-teardown crash needs the MagicMock MLX
tree, and reproduces model-free and pytest-free in a bare interpreter:
`import heylook_llm.api` under `patch.dict(sys.modules,
create_mlx_module_mocks())` aborts at finalization, while the same import with
real MLX exits 0, and the mock tree without that import exits 0. No stray
Python thread survives the import, so the foreign thread doing it was not
identified (timeboxed). Contract runs on Apple hardware no longer hit it at
all since `mlx_mocks` stopped patching there (v1.77.1); it remains a residual
on the mocked path.

Real-MLX failure poisoning: one `RuntimeError: [read] Unable to read from
file` inside the (since-deleted) embedding-provider test also took down an
unrelated test in another file, which passed the moment the first was fixed.
Its cause is worth knowing generally: `mx.load` is lazy/mmap-backed, so
`mx.save_safetensors` back over the same path without `mx.eval`-ing the loaded
arrays first corrupts them. It was latent in that test until mlx 0.32.1
surfaced it.

Invocation order used to be load-bearing (fixed v1.77.1, verified on Apple
hardware in both directions and each directory alone):
`tests/contract/conftest.py`'s session-scoped `sys.modules` MLX mock tore down
only at the end of the whole run, so contract-first left every later unit test
looking at MagicMock arrays (about 57 failures + 8 collection errors that all
passed in isolation). The fix is that `mlx_mocks` skips the patch when real
MLX imports (`helpers.mlx_mock.real_mlx_available`), because contract tests
drive FakeProvider and only ever needed the mock so imports would succeed
where MLX is absent. Narrowing the fixture's scope would not have sufficed: a
heylook module first-imported under the patch binds MagicMocks into its own
namespace permanently, since the module object outlives the patch. Where MLX
is genuinely absent, the session mock still applies and that residual
order-sensitivity stands, untestable from here.

Mocking optional probe paths breaks absent-dependency tests (e.g. a
returns-False-when-unavailable check flips green -> red when the module is
patched unconditionally).

### git archive is not isolation

The package is installed editable (`__editable__.*.pth` in site-packages), so
`import heylook_llm` resolves to this repo's own `src/` from any cwd.
Exporting a commit to a temp dir and running pytest there with the repo venv
therefore gives you that commit's tests against the working tree's source:
neither commit nor tree, and worse than either because it looks like the
strictest option available. It produced a confident "HEAD is green" and a
confident "HEAD is broken" ten minutes apart on an unchanged HEAD
(2026-09-08), where the failures actually belonged to a third session's
uncommitted work, and nearly stopped a push over a break that did not exist.
It is a live hazard here because parallel sessions are normal and someone
else's half-finished work is what gets imported.

The print of `heylook_llm.__file__` is not optional, and the second-order
failure is why: the setup step can fail silently. A sandboxed `mktemp -d` is
blocked, the `tar`/`cp` after it fails, and the probe still prints a confident
answer about the wrong tree. Verified in both directions.
