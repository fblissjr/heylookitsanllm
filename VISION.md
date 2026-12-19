# Vision

heylook is a personal inference server for one person's Mac. It runs the
models the owner wants to use, the day they come out, and makes them easy to
reach from a phone, a browser and the owner's other apps. It is a daily
driver and a workbench at the same time.

## What it is for

- Running current open models locally on Apple Silicon, with vision and
  thinking as the normal case, not the special one.
- Being the one place the owner's own tools call for inference, through one
  well-defined API.
- Trying things: a new model, a new quant, a new engine build, a new idea,
  with a short path from download to answer to measurement.

## What it is not

- A multi-user or hosted service.
- A model zoo. heylook does not re-implement architectures for coverage.
  Model code it owns is code it chose to specialize and tune.
- A compatibility layer for every client protocol. One wire, done well.
- A place to preserve old behaviour or old data for its own sake.

## Principles

1. **Nothing happens where it cannot be seen.** Every setting in force can be
   explained: its value, where it came from, and what it would be if left
   alone. Every request can say what it cost and what it reused. A silent
   fallback is a bug even when the answer looks right.
2. **Derive, don't copy.** Facts come from where they live: the model's own
   files, its template, the engine's own report. A hand-kept list of anything
   derivable will drift.
3. **Evidence over belief.** Claims about speed, quality or behaviour are
   measured through the real path, with their conditions written down. A
   measurement without its conditions is an anecdote.
4. **Enforce, don't remind.** A rule that matters is a check that runs.
   Anything else is a hope.
5. **Both engines are first class.** heylook supports MLX and llama.cpp, and
   each does something the other does not. The user sees one server, one API
   and one report, whichever engine is behind a model. First class does not
   mean lowest common denominator: a control one engine cannot honor is
   refused on that engine, and the report says so.
6. **Build on upstream; own what you specialize.** heylook separates
   *adopted* models from *owned* models with a hard process or dependency wall.
   - **Adopted (day-0 / long-tail):** `llama.cpp` (`llama-server`) is the
     default home for adopting new text, vision, and embedding models on day 0
     without writing or patching model code. When an unoptimized MLX model is
     adopted directly, it runs through Apple's `ml-explore/mlx-lm` or an
     isolated out-of-process sidecar — never as an in-process monkey-patched
     zoo inside the core server. Zero carried patches live on adopted engines.
   - **Owned (daily-driver MLX):** heylook builds directly on Apple's `mlx`
     and `mlx-metal` (not `mlx-vlm`) for the pieces it chooses to specialize
     and tune on this machine: the `B=1` runtime (scheduling, cache policy,
     sampling and drafting policy), shared primitives and Metal kernels
     (`src/heylook_llm/models/_primitives/`), and the owned model families
     (`qwen4`, `gemma4`, `qwen3_5`, `mistral5`, `muse_glimmer`, plus their
     drafters). A family enters `models/` only when it earns daily-driver
     specialization and is deleted cleanly when it stops earning its place.
   Owned code and custom kernels are measured against upstream (`mlx`
   primitives, `mlx-lm`, or `llama.cpp`) before replacing them, and kept only
   while they earn their place. The trusted places to look first, and to port
   from, are Apple's own repos in the `ml-explore` organization (`mlx`,
   `mlx-lm`, and sibling repos). It does not optimize for users it does not
   have.
7. **Simple where it can be, with judgment.** Remove what is dead or
   duplicated. Keep what earns its place, even when removing it would be
   tidier.
8. **The interface tells the truth.** It discloses cost rather than asking
   for confirmation, and interrupts only before something would be lost. What
   works on the desktop works on the phone.
9. **Private by default.** Conversations live on this machine. Nothing is
   logged or sent anywhere unless the owner turns it on.

## Where it is going

Toward one engine-neutral server: the same contract, cache behaviour and
reporting whether a model runs on MLX or llama.cpp, with less code on each
side of that line, not more. Toward models that are fast in real use, which
means reusing what was already computed (multi-turn context, long system
prompts, images) rather than chasing raw throughput. On MLX that means a thin
`B=1` runtime and owned native implementations for the daily-driver families
(`qwen4`, `gemma4`, `qwen3_5`, `mistral5`, `muse_glimmer`) over shared primitives, with
`llama.cpp` (and optional `mlx-lm` / out-of-process sidecars) serving
day-0 adoption cleanly outside the core MLX runtime. And toward a codebase small
and legible enough that one person, helped by agents, can keep it honest.

## Changing this document

It follows the owner's use as that use evolves. When a change would conflict
with something written here, raise the conflict with the owner before
building it, name the principle it collides with, and let the owner decide:
change the work, or change this document. The vision moves by an explicit
edit, never by drift.
