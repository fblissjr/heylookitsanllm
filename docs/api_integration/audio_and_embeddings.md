# API Integration: Embeddings & Audio

Part of [docs/api_integration.md](../api_integration.md). Authoritative contract: [docs/api_contract.md](../api_contract.md).

## 10. Embeddings

`POST /v1/embeddings` is the separate, non-streaming embedding operation.
Discover models with `engine.embedding` in `GET /v1/models` (§1); do not offer
those models in a chat selector, which filters on the `chat` capability. All
three runtimes (`mlx`, `llama.cpp`, and non-evicting `coreai-ane`) use the
same request schema.

- **Non-evicting Apple Neural Engine embeddings (`engine.runtime.value == "coreai-ane"`,
  `engine.embedding.compute == "ane"`):** Standalone CoreML ANE `EmbeddingGemma 2`
  bundles (compiled `.mlmodelc` towers + `embed_tokens_fp16.bin`, with no root
  `*.safetensors`) run inside the isolated `CoreAIRouter` (`heylook-coreai-worker`)
  alongside CoreAI ANE STT — completely outside `ModelRouter`'s LRU cache and
  `GenerationGate`. Clients that want background multimodal embeddings concurrent
  with GPU LLM streaming should filter `GET /v1/models` on
  `engine.runtime.value == "coreai-ane"` and `engine.embedding.compute == "ane"`.
  Preload and warm the ANE towers without evicting the active LLM via
  `POST /v1/models/{id}/load?warm=true`; cancel an in-flight call immediately via
  `DELETE /v1/requests/{id}` (HTTP `409`). Check `engine.embedding.max_input_tokens`
  (derived from the compiled text tower's `metadata.json` — multi-function
  `seq_128..seq_2048` CoreML bundles since v2.0.372 advertise `2048` tokens and
  `video_windows.max_seconds: 13.0`) and
  `engine.embedding.modalities` (derived from the compiled `.mlmodelc` towers on disk).

```json
{
  "model": "<discovered embedding model id>",
  "dimensions": 256,
  "input": [
    {"prompt_name": "SearchQuery", "content": [{"type": "text", "text": "a dog on a beach"}]},
    {"content": [{"type": "image", "source": {"type": "url", "media_type": "image/jpeg", "url": "https://example.org/dog.jpg"}}]}
  ]
}
```

Choose prompt names, widths, and optional `vision_tokens` budgets from
`engine.embedding`, not this example. The body is strict where `/v1/messages` is
lenient: any field beyond `model`, `input`, `dimensions` and `vision_tokens` is
a 422 (a sampler knob included), and an unknown model is a **404**, not the 400
the generation route answers.
Pass `vision_tokens` (e.g. `140` or `280` on `coreai-ane`, or `[70, 140, 280, 560, 1120]`
on MLX `EmbeddingGemma 2`; check `engine.embedding.vision_tokens`) to pin the
per-image soft-token budget across runtimes or resolutions; unsupported values
return `400`. Note that `coreai-ane` compiles 10 static Vision aspect buckets
(`384x720`, `480x672`, `528x528`, `672x480`, `720x384` for `140`; `576x1056`,
`672x960`, `768x768`, `960x672`, `1056x576` for `280` — covering 16:9 widescreen,
4:3/3:2, 1:1, 3:4/2:3, and 9:16 portrait), whereas MLX resizes to arbitrary
48 px-aligned aspect ratios: extreme non-bucket ratios (such as ultrawide `21:9`
or tall `9:19.5` phone screenshots) stretch to the nearest ANE bucket, so key
heterogeneous indices by runtime or normalize extreme aspect ratios when
cross-runtime failover matters.
Omit `prompt_name` for no prefix. On `EmbeddingGemma 2`, `task:` prompt names
(`SearchQuery`, `Document`, `Classification`, `Clustering`, `SentenceSimilarity`,
etc.) belong on **text-only** items; omit `prompt_name` on single-media items and
interleaved multimodal items (e.g. `[image, audio]`, `[image, text]`, `[audio, text]`,
`[image, audio, text]`, or `[video, text]`) so the model sees raw multimodal layout
without a text-only task prefix. When `prompt_name` is supplied on an interleaved
item, both MLX and `coreai-ane` prepend the resolved task prefix before the leading
user block (matching `chat_template.jinja`) so order-sensitive multimodal embeddings
stay aligned across runtimes.
`input` also accepts a string or list of strings.
Each item produces one vector, including when it combines multiple ordered text,
image, audio and video blocks (verified across MLX and `coreai-ane` via
`scripts/embedding_ane_parity_probe.py`). Text blocks sharing an item with media must not
contain literal media placeholder tokens (`<|image|>`, `<|video|>`, `<|audio|>`;
rejected with `400` on both MLX and `coreai-ane`). A list of items is a batch of independent vectors.
Media sources are HTTP(S) URLs or base64 (`data` instead of `url`). Video embeds
visual frames; include a separate audio block for its soundtrack.

To search inside a long video, add `"windows": {}` (or e.g.
`"windows": {"seconds": 32, "stride": 16, "sampling": "content"}` for overlapping
sliding windows) to its block (MLX and CoreAI ANE models; check
`engine.embedding.video_windows` for `max_seconds`, `supports_stride`, and `max_windows`).
The row keeps its whole-video `embedding` and adds
`windows: [{start, end, frame_times, embedding}]`, one vector per window of at most
`max_seconds` (32 s on MLX EmbeddingGemma 2; clamped to the compiled text bucket on
CoreAI ANE) advancing by `stride` seconds (`stride` defaults to `seconds` and stops once a
window reaches the clip end without a redundant truncated tail; exceeding `max_windows`
answers `400`). Rank windows against a query to find the moment, and seek to its `start`.
Frames inside a window are chosen at the model's fixed rate (`"fps"`) by default; pass
`"sampling": "content"` to keep evenly spaced anchors plus the frames that differ most
from them within the window's frame budget, which catches brief moments a fixed 1 fps grid
steps over.
A windowed item holds only that media block (video or audio). Long audio clips
(including clips exceeding the `30.0 s` single-window audio cap) support
symmetric `"windows": {"seconds": 30, "stride": 15}` on audio blocks (MLX and
CoreAI ANE; check `engine.embedding.audio_windows`; `sampling` is video-only and
rejected with `422` on audio). Audio windows return `frame_times: []`; clips
longer than `30.0 s` return the L2-normalized mean of their window vectors as
the item's primary `embedding`. On MLX, `audio.windows` tail-pads slices to
640-sample (`40 ms`) SSCP stride multiples (matching `coreai-ane`), whereas
non-windowed MLX audio runs upstream unpadded — avoid mixing windowed and
non-windowed MLX vectors for short ragged (`< 30 s`, non-40 ms) clips in one
index. A video block is capped at 256 MiB (image
and audio blocks at 32 MiB; 256 MiB of media per request), so a very long or
high-bitrate video may need re-encoding before upload.

Transient Metal or ANE out-of-memory errors return a retryable HTTP `503` with
`Retry-After` (MLX clears its cache on the worker; `coreai-ane` returns `503`
without touching the MLX allocator).

Read `data[].embedding` in `index` order. Vectors are L2-normalized after optional
supported dimension truncation. Scores from their dot product are cosine
similarities, not probabilities. Store the model identity, engine, prompt choice
and dimensions with an index; matching widths do not imply different checkpoints
or engines are interchangeable. The API stores neither media nor vectors.

Use `X-Request-ID` and `DELETE /v1/requests/{id}` for cooperative cancellation.
A running forward can finish before cancellation takes effect. The detailed
limits, response and error contract are in [api_contract.md](../api_contract.md).

## 11. Audio (STT, Streaming TTS, and Named Voices)

Native speech-to-text and streaming text-to-speech run in isolated,
non-evicting child workers so audio overlaps cleanly with `/v1/messages`
without entering the LLM LRU cache or the process-wide LLM generation gate:

- **MLX audio worker (`AudioRouter`, `engine.runtime.value == "mlx-audio"`)**:
  runs `mlx-audio` (a direct macOS dependency since v2.0.336) for STT
  (`parakeet`, `nemotron_asr`, `cohere_asr` / `cohere_asr_v2`) and streaming
  TTS (`qwen3_tts`).
- **CoreAI / CoreML ANE worker (`CoreAIRouter`, `engine.runtime.value == "coreai-ane"`,
  `engine.audio.compute == "ane"` or `engine.embedding.compute == "ane"`):** runs
  compiled Apple Neural Engine `speech_recognizer` `.aimodel`/`.mlmodelc` bundles
  (`coreai_parakeet`, `coreai_whisper`, `coreai_cohere_asr_v2`) and standalone
  CoreML ANE `EmbeddingGemma 2` bundles co-resident in `heylook-coreai-worker`,
  keeping both STT and multimodal embeddings completely off the Metal GPU while an
  LLM is streaming.

Check `GET /v1/capabilities` for `endpoints.audio_transcriptions` and
`endpoints.audio_speech`, and discover models on `GET /v1/models` by
`engine.audio` and `capabilities` (`stt`, or `tts` plus `tts_streaming`,
`voice_cloning`, `tts_instruct`, `tts_prosody` — never `chat`). Preload and warm any audio
model without evicting the active LLM via `POST /v1/models/{id}/load?warm=true`.

### Speech-to-text: `POST /v1/audio/transcriptions`

Multipart form upload (`file` RIFF/WAVE up to 32 MiB, `model`, optional
`language`). Returns `200 OK`:

```json
{
  "text": "...",
  "language": "en",
  "duration_s": 2.14,
  "performance": { "latency_ms": 180.0, "rtf": 0.084, "model": "<id>" },
  "acoustics": {
    "rms_db": -22.4,
    "peak_db": -4.1,
    "voiced_s": 1.62,
    "voiced_ratio": 0.76,
    "pause_ratio": 0.24,
    "f0_median_hz": 178.5,
    "f0_iqr_st": 3.2,
    "hf_lf_db": -9.8,
    "words_per_sec": 3.09
  }
}
```

`acoustics` reports stateless physical measurements extracted directly from the
uploaded WAV in parallel across both MLX and CoreAI ANE STT (with zero session
or speaker state; callers compare against their own rolling per-caller baseline
if desired). On silent or unvoiced speech (such as pure whispers),
`f0_median_hz` and `f0_iqr_st` are `null`.

Echoes `X-Request-ID`; `DELETE /v1/requests/{id}` cancels in-flight MLX and
CoreAI ANE transcriptions (`409`/`499`). Unknown model is `404`; non-STT model
is `400`; empty/oversized/non-WAV upload is `422`.

### Streaming text-to-speech: `POST /v1/audio/speech`

Strict JSON body (`extra="forbid"`, any unknown field is `422`):

```json
{
  "model": "<discovered tts model id>",
  "input": "Text to speak.",
  "voice": "default",
  "response_format": "pcm",
  "stream": true
}
```

- `stream: true` (default) requires `response_format: "pcm"` and returns raw
  containerless signed 16-bit little-endian mono PCM (`Content-Type: audio/pcm`,
  headers `X-Audio-Sample-Rate`, `X-Audio-Channels`, `X-Audio-Voice-Cache`
  (`"prefix_hit" | "prefix_miss" | "hit" | "miss" | "na"`), `X-Request-ID`,
  `Cache-Control: no-store`, `X-Accel-Buffering: no`). Set `stream: false` for
  `response_format: "wav"` (`audio/wav`, carrying the same `X-Audio-*` and
  `X-Request-ID` headers).
- **Voices & cloning**: pass a built-in speaker or registered server voice in
  `voice` (read `engine.audio.voices`), or pass inline `ref_audio`
  (`{"type": "base64", "media_type": "audio/wav", "data": "..."}` or
  `{"type": "url", "url": "https://..."}`, up to 16 MiB — raw local server
  paths are never accepted and return `422`) with optional `ref_text` on
  `voice_cloning` models. Do not combine an explicit non-default `voice` with
  `ref_audio` (`422`). `Qwen3-TTS` `CustomVoice` (`>=1.7B`) checkpoints paired
  with a `speaker_encoder` donor (`bundled`, `<model_dir>/speaker_encoder/model.safetensors`,
  or a dimension-matched sibling `Base` checkpoint; reported in
  `engine.audio.speaker_encoder_source`) advertise both `voice_cloning` and
  `tts_instruct`, merge registered `<model_dir>/voices/` after built-in
  speakers in `engine.audio.voices` (with separate `builtin_voices` and
  `registered_voices` lists), and run cloned voices consistently through
  shell-normalized `x_vector_only` speaker embeddings cached per voice across
  clauses and `instruct` mood changes (so one resident `CustomVoice` model
  serves both built-in and emotionally steered cloned voices without `Base`
  model swaps or neutral/emotional ICL cadence jumps).
- **Style, continuous prosody, intra-clause trajectories & sampling knobs**:
  `instruct` (up to 512 chars) is gated on `tts_instruct` (`422` if unsupported;
  required on `voice_design` models). `prosody` (`{"warm": 0.7, "whisper": 0.9}`,
  weights in `-2.0..2.0` for axes listed in `engine.audio.prosody_axes`) and
  optional `prosody_end` (`{"whisper": 1.0}`, or `{}` to decay back to neutral
  across the clause; omitting `prosody` while setting `prosody_end` ramps from
  neutral into `prosody_end`) are gated on `tts_prosody`
  (`engine.audio.supports_prosody`, resolved from `<model_dir>/prosody_axes/model.safetensors`
  or a dimension-matched sibling checkpoint; `422` on unknown axes or
  unsupported models) and steer mid-layer Talker residuals post-prefix so
  per-clause mood transitions, multi-axis blends, and intra-clause arcs keep
  `TalkerPrefixCache` warm (`X-Audio-Voice-Cache: prefix_hit`) without
  `instruct` prefix misses (auto-damping when stacked with non-empty `instruct`).
  Optional bounded `language`, `temperature` (`0.05..2.0`), `top_k` (strict int
  `0..2048`, `0` disables), `top_p` (`0.05..1.0`), `subtalker_temperature`
  (`0.0..2.0`, `0.0` = greedy Code Predictor for tighter turn-to-turn vocal
  timbre consistency while keeping Talker prosody expressive),
  `subtalker_top_k` (strict int `0..2048`), `subtalker_top_p` (`0.05..1.0`),
  `repetition_penalty` (`1.0..3.0`), `streaming_interval` (`0.08..2.0` s), and
  `seed` (strict integer `0..4294967294`; omit for a fresh random draw on each
  request, or set an integer for reproducible synthesis using stateless
  per-request RNG keys without mutating global RNG state or invalidating
  voice/prefix caches). Both prosody-steered and unsteered `CustomVoice` /
  `VoiceDesign` runs enforce a text-scaled `max_tokens` EOS guardrail (v2.0.373
  / v2.0.375) so short clauses do not hang or stretch past speech end.
- **Barge-in cancellation**: closing the stream or calling
  `DELETE /v1/requests/{id}` stops synthesis between codec frames.

### Named voice registry: `/v1/audio/voices`

Upload a reusable reference WAV once into `data/voices/` (content-addressed,
indexed in SQLite `voices` with `COLLATE NOCASE`, preserved across
`POST /v1/data/clear`) so per-clause `/v1/audio/speech` calls on any
cloning-capable TTS model (`CustomVoice` or `Base`) never re-send base64 audio
and model weight directories stay read-only:

- `GET /v1/audio/voices` (optional `?owner_app=` filter) returns `{voices, total}`
  with `name`, `bytes`, `duration_s`, `sample_rate`, `has_ref_text`, `sha256`,
  `owner_app`, `acoustics`, `created_at`, `updated_at`, and `last_used_at` (zero
  absolute paths).
- `POST /v1/audio/voices` (`multipart/form-data`: `name` matching
  `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`, `file` RIFF/WAVE up to 16 MiB, optional
  `model`, optional `ref_text`, `overwrite` default `true`, optional
  `owner_app` default `"user"`). Rejects names colliding case-insensitively with
  built-in speakers across all discovered TTS models (`422`), enforces total
  store quotas (`HEYLOOK_MAX_VOICES` default `256`, `HEYLOOK_MAX_VOICES_BYTES`
  default `512 MiB`, returning `413`), logs a `WARNING` if `overwrite=true`
  changes `owner_app`, computes stateless WAV `acoustics`, invalidates cached
  voice tensors across all loaded TTS models, and returns `201` (new) or `200`
  (overwritten), `409` if `overwrite=false` and the voice exists. Note:
  `/v1/audio/voices` shares the inference API-key trust boundary across clients
  (whereas `/v1/admin/storage{/prune}` requires `HEYLOOK_ADMIN_TOKEN` when set,
  and `POST /v1/admin/storage/prune` defaults to `dry_run: true` and
  `orphan_min_age_seconds: 60` so active uploads are never raced).
- `DELETE /v1/audio/voices/{name}` (and backward-compatible
  `DELETE /v1/audio/voices/{model}/{name}`) rejects built-in speaker names
  (`422`), deletes the voice globally, unlinks the WAV only when its `sha256`
  refcount hits `0`, and immediately invalidates cached ICL, speaker-embedding,
  and Talker prefix tensors across all loaded TTS models.
