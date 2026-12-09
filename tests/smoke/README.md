# Live smoke test

last updated: 2026-09-25

The half of the v3 story the browser suite cannot see.

A browser check proves the client behaves; it says little about whether the
server does, and the server-free render suite that once made this split sharp
(`tests/e2e/render.mjs`, against a **stubbed** `/v1`) was removed in v2.0.281.
Everything the client's preset and lifecycle work rests on — a preset store
that refuses a duplicate name, params that round-trip onto a conversation, a
run that detaches and finishes after the reader walks away — is invisible to
it. This is the other half.

Opt-in, like `tests/eval/`. **Never spawns a server.**

```bash
# contract only -- no model loads, seconds
uv run python tests/smoke/run.py --server http://127.0.0.1:8991 --contract-only

# every engine that has a model served
uv run python tests/smoke/run.py --server http://127.0.0.1:8991

# one engine, with the model pinned
uv run python tests/smoke/run.py --server http://127.0.0.1:8991 \
    --arm gguf --model gguf=google_gemma-4-E4B-it-qat-q4_0-gguf
```

Run it against an **isolated** server (`scripts/dev_server.sh start …` gives
you one with its own `HEYLOOK_DB_PATH`). It creates and deletes presets and
conversations; it cleans up in a `finally`, but a crash mid-run would leave
`smoke-<timestamp>` rows in whatever store it was pointed at.

## Why arms are not providers

```
provider "mlx"   ──┬──▶ mlx-vlm, text-only model   (mlx-text)
                   └──▶ mlx-vlm, vision model      (mlx-vision)
provider "gguf"  ─────▶ llama-server subprocess    (gguf)
```

Every MLX model runs on mlx-vlm's engine (plan W10; mlx-lm is gone), but a
text model and a vision model still take different paths through heylook: the
template path, media handling, the vision prefill. So "we covered mlx" is a
claim about a config value, not about code, and this harness treats text and
vision as separate arms and reports a missing arm as **uncovered**, never as
green.

The classification itself is `tests/helpers/engines.py`, shared with
`tests/eval/run.py` and the e2e harness (two copies of a taxonomy is one
drifting copy). It reads `engine.runtime` off `GET /v1/admin/models` and the
`vision` capability off `/v1/models`, both answered for UNLOADED models too.
The capability derives from the same resolver as the provider's `is_vlm`, so
the split is exact. A model whose admin row carries no runtime is reported as
unclassified, never guessed into an arm.

## What each arm checks

Per engine: load + warm, a generation that streams and persists, **a run that
survives the reader disconnecting**, and a stop that leaves the conversation
idle. The vision arm sends an image.

Plus the **same-feature-two-mechanisms** rows (plan Phase 3) — one feature with
two implementations split by engine, which is where reasoning from the provider
Literal hides the second one:

| feature | mlx-text / mlx-vision | gguf |
|---|---|---|
| audio input | tower stripped at load — must fail **loudly** with a 400 | supported |
| thinking capability | probes the template FILE | rides `supports_thinking` from GGUF metadata |
| thinking depth | `apply_chat_template` kwargs | `chat_template_kwargs` |
| chat-template source | `chat_template_source` | `chat_template_path`, taken at SPAWN |

The audio row goes to `POST /v1/messages` **non-streaming**, and both halves of
that matter. The conversation generate endpoint drops media the current model
cannot take at the wire (the mid-conversation model-switch rule), so the
provider guard is unreachable there BY DESIGN — a check aimed at it would pass
without ever running it. And a provider's request guards fire at the first
`next()`, which on the streaming path is after the headers flush, so the
refusal arrives as a 200 carrying an in-band error event; only the
non-streaming form is a status code.

The chat-template row is model-free and runs in the contract half: the settable
field set is derived from the provider config classes, so
`/v1/admin/model-options` is where a mechanism leaking to the wrong provider
would show. Its failure mode is silence — setting the wrong key does nothing,
and the publisher's embedded template goes on picking your prompt format.

Where a row's precondition is unmet it reports **uncovered**, never green.
Thinking depth needs a model whose template offers one: on mlx-text pin
`gpt-oss-20b-MXFP4-Q8-mlx`, on mlx-vision `mlx-community_Qwen3.8-27B-4bit`
(both covered at v2.0.151).

The gguf audio row's precondition is the `audio` capability, which is DERIVED
from the entry's `modalities` -- not read out of the GGUF. So an entry that
lost `"audio"` from its modalities would turn the supported half into a silent
skip rather than a failure. That is the correct behaviour (an unmet
precondition is uncovered, not red), but it means the difference between
"uncovered because no audio model is served" and "uncovered because someone
edited an entry" is invisible from the output. The gemma-4 gguf entries are the
ones that carry it; if that row starts reporting uncovered, check `modalities`
before concluding anything about the engine.

## Which model each arm runs

Resident first, otherwise the SMALLEST by measured weight size
(`POST /v1/admin/models/{id}/fit` sizes from file stats -- no load; ~1s for a
30-model registry). Selection used to sort by `len(id)`, which is not a cost
signal: an unnarrowed run on this machine picked a 120B and two 27Bs, which
made the release standard something nobody would run. `--model ARM=ID` is
still the way to be sure, and a model whose size cannot be determined sorts
LAST -- an unknown size must not win a contest about smallness.

The walk-away check is the reason this file exists. A generation outlives the
response that started it: dropping the connection ends the *subscription*
while the run detaches, finishes, and commits the whole answer. The client
discloses that as of v1.79.26 — and no stubbed suite can tell whether the
claim is true.

## Sampler and teardown checks

Two checks replaced unit tests that could only see a fake (v2.0.168):

- **presence_penalty changes the reply** (every arm): greedy, one seed, a
  prose prompt. The two requests without the penalty must match, or the row
  is uncovered; the one with the maximum penalty must differ. A counting
  prompt was too confident for the penalty to move any token.
- **an unload gives the memory back** (MLX arms, last in the arm since it
  unloads the model): the server's physical footprint must fall by at least
  half the weights after `POST /v1/admin/models/{id}/unload`. Freed MLX
  arrays stay in MLX's buffer cache unless something sweeps it. The server's
  pid comes from `lsof` on its port, so a server on another machine reports
  the row as uncovered.

## Prompt reuse

Each arm also checks prompt reuse across requests (plan W5, and W10's
acceptance test): a repeated system prompt, a text follow-up, a text follow-up
in an image conversation, and a turn that adds a new image. On MLX the last
is a named known gap (the prefix cache keys a request's images as one hash;
owner decision 2026-09-23), reported as skipped rather than passed. One relation everywhere, never a count:
the follow-up reuses at least half of what the request before it sent. A fresh
cache per request reuses nothing, and a template that re-renders a finished
turn differently sends a checkpointed model back before the history; both fail
it. A request the engine reports as `ineligible` is reported as a known gap, not
as a pass or a failure; the MLX engine (v2.0.86+) never reports one. The
new-image turn's known gap keys on the engine's own cause, `new_image_set`.

## Fixtures

The vision arm sends a generated 64×64 PNG built with stdlib `zlib`/`struct`.

It used to be a 1×1 PNG, and the arm failed on its first ever run: gemma's
aspect-ratio-preserving resize hands PIL a degenerate `(1,1,1)` array and PIL
refuses it, so the request died in the image processor before the model saw
anything. A smoke test should go red when the **engine** is broken, not when
a fixture is degenerate. If you shrink this fixture, that is what you are
trading away.

## What it is not

Not a behavior eval. It asserts that each engine *runs and persists*, never
that an answer is good — vision correctness, thinking splits and stop
discipline belong to `tests/eval/`. Not part of `/test-suite` either: it needs
a running server, real weights and Metal.

## Embedding operation

Generation arm selection excludes `engine.embedding` models. Run the separate
embedding probe against each engine's checkpoint on an isolated server:

```bash
uv run python tests/smoke/embeddings.py --server http://127.0.0.1:8991 --model <id>
```

It checks text ranking, image/audio/video/joint-input sensitivity, batch versus
singleton, dimensions and normalized finite output using synthetic media and
ffmpeg. This is transport and encoder coverage; it is not a retrieval-quality
benchmark or publisher-reference certification. `--output` saves the full result
locally for comparison; keep those outputs in `internal/`.

## Native audio operation

Chat generation arm selection also excludes `engine.audio` (`mlx-audio` and
`coreai-ane` STT/TTS) models so they never appear as unclassified chat holes.
Exercise the isolated audio worker and CoreAI ANE speech paths explicitly with
`--arm audio`:

```bash
uv run python tests/smoke/run.py --server http://127.0.0.1:8991 --arm audio
uv run python tests/smoke/run.py --server http://127.0.0.1:8991 \
    --arm audio --model audio=<tts_or_stt_id>
```

It checks `/v1/capabilities` audio discovery, multipart WAV transcription on
`POST /v1/audio/transcriptions`, `POST /v1/models/{id}/load?warm=true`,
built-in speaker reservation (`422`) and temporary named voice lifecycle on
`POST`/`DELETE /v1/audio/voices`, streaming headerless PCM16 and non-streaming
RIFF/WAVE synthesis on `POST /v1/audio/speech`, cold-to-warm
`X-Audio-Voice-Cache` transitions, and intra-clause `prosody` -> `prosody_end`
trajectories preserving `prefix_hit` when a prosody pack is present.
