# Sharp edges: audio, TTS, embeddings, and CoreML ANE

Part of [sharp_edges/](./README.md). Rules: [engine-contract.md](../../rules/engine-contract.md).

## Embeddings and CoreML ANE

### Embedding load: private MLX buffers cross threads too

The first live EmbeddingGemma 2 text request failed with “There is no Stream(gpu,
1) in current thread” even though load evaluated `model.parameters()`. Upstream's
rotary frequencies are private module state and are excluded from `parameters()`.
Loading and inference leased different persistent workers, exposing the remaining
lazy graph. The embedding loader now materializes all arrays in `model.state` on
the loading worker. This is an ownership boundary, not a replacement architecture
or an upstream model patch. A real-Metal cross-worker check uses a private lazy
buffer so a parameters-only implementation fails.

### Windowed video embeddings: short-clip frame budgets at 4 fps

`providers/video_windows.py` decodes a video once at `4 * fps` (`4 fps` for
EmbeddingGemma 2, whose `video_processor` specifies `fps = 1` and
`max_frames = 32`) when `sampling="content"` is requested, so outlier selection
has sub-second candidates between 1 fps anchors. Before `v2.0.243`,
`pick_content` began with `if len(idx) <= max_frames: return idx` using the full
`32`-frame ceiling regardless of window duration. Any clip or trailing window up
to `8` seconds (`<= 32` decoded frames at `4 fps`) bypassed content selection
entirely and fed all `4 fps` frames into a processor calibrated for `1 fps`
(`4x` temporal density, `4x` vision soft tokens, and shifted window vectors vs.
whole-video embeddings). `pick_content` now scales the per-window budget to the
window's duration (`min(max_frames, max(2, ceil((hi - lo) * fps)))`), falls back
to all candidate frames in the window when a short window has `< 3` anchors, and
`VideoWindows.sampling` defaults to `"fps"` so window vectors match the model's
training frame rate unless `"content"` outlier selection is explicitly chosen.

### CoreML ANE multi-bucket text transformers: Multi-Function MLProgram vs `EnumeratedShapes`

Exporting `EmbeddingGemma2TextANE` with CoreML `ct.EnumeratedShapes` over the
sequence dimension (`[1, T, 513]`) causes Apple's Neural Engine compiler
(`ANEC`) to reject the entire transformer graph to CPU (`MLComputePlan` reports
zero ANE ops) and triggers FP16 instability on CPU fallback, even when RoPE
slicing and sliding masks are stripped out of the traced graph (`v2.0.372`).
Merging separate static-shape per-bucket functions (`seq_128`, `seq_256`,
`seq_512`, `seq_1024`, `seq_2048`) into a single deduplicated CoreML
Multi-Function MLProgram (`ct.utils.MultiFunctionDescriptor` +
`ct.utils.save_multifunction`, built by `scripts/build_ane_embeddings.py`;
Apple's coreai-models EmbeddingGemma 2 export already did the same with static
`len{L}_b{B}` functions in `b3376e2`, 2026-11-04, before `v2.0.372`)
shares one FP16 weight blob on disk, keeps every function on the ANE with zero
GPU or CPU fallback, omits the sliding-window band mask whenever `T <= 512`,
and applies the exact inclusive `|i - j| <= 512` local-window mask on
`sliding_attention` layers for `T > 512`. Both
`embedding_models._ane_text_max_tokens` and `heylookitsanllm-macos`'s
`ANETowerInspector` / `ANECoreMLRuntime` read Multi-Function `metadata.json`
(`functions: [{name, inputSchema}]`) and route each request via
`MLModelConfiguration.functionName` (falling back to legacy `enumeratedShapes`
or single fixed `shape` bundles). Run `scripts/build_ane_embeddings.py` with
`uv run --script` (never `uv run --python 3.12` inside the project) so its
PEP 723 Python 3.12 environment never touches the repo's `.venv`.

## Audio and TTS

### Qwen3-TTS CustomVoice cloning and post-prefix prosody traps

- **1-DoF radial shell rescale (`A1a`), never 9-speaker Procrustes (`v2.0.351`)**:
  `Base.speaker_encoder` and `CustomVoice.codec_embedding` speaker rows already
  share the same coordinate basis and differ only in radial L2 norm
  (`_derive_target_speaker_norm` in `src/heylook_llm/audio_runtime.py`). Fitting
  a full-rank rotation matrix on the handful of built-in speakers leaves almost
  the entire embedding space unconstrained, scrambling unseen cloned voices in
  the nullspace.
- **Consistent `x_vector_only` across neutral and emotional clauses (`v2.0.351`)**:
  registered cloned voices often carry `.txt` `ref_text`, and neutral
  conversational turns send empty `instruct`. Flipping `CustomVoice` between ICL
  (`ref_codes`) when `instruct` is empty and `x_vector_only` when `instruct` is
  non-empty causes an audible room-tone/cadence jump between turns and
  invalidates `TalkerPrefixCache`. `audio_worker.py` therefore routes cloned
  voices on `CustomVoice` consistently through shell-rescaled `x_vector_only`
  (`_heylook_speaker_embed_cache`), leaving `Base` as the pure ICL checkpoint.
- **Why 1-token pooled `instruct_embed` fails and why `instruct` is omitted when
  opposing `prosody` steers (`v2.0.353`, `v2.0.358`)**: `CustomVoice` consumes
  `instruct` as a multi-token causal sequence; mean-pooling it into a single
  vector collapses delivery back to neutral and still busts `TalkerPrefixCache`
  on every mood change. Post-prefix mid-layer residual steering (`prosody` and
  intra-clause `prosody_end` trajectories in `audio_runtime.py`) leaves the
  prompt prefix untouched so mood transitions stay `TalkerPrefixCache` hits
  (`X-Audio-Voice-Cache: prefix_hit`). However, a cached cheerful text
  `instruct` prefix still pulls against an opposing post-prefix axis (such as
  `whisper` or `stern`), so clients (`frontend/js/audio-client.js`,
  `talking-head`) omit `instruct` (or encode baseline persona warmth inside
  `prosody`) whenever `prosody` or `prosody_end` is active on non-VoiceDesign
  models.
- **Non-streaming `Base` ICL `speech_tokenizer.decode` transpose (`v2.0.351`)**:
  heylook's own copy of the ICL loop (`_generate_icl_cached` in
  `audio_runtime.py`) concatenated the `[B, Q, T]` reference codes onto the
  generated codes without transposing them, while `speech_tokenizer.decode`
  expects `[B, T, Q]` (unlike streaming `decode_streaming`), corrupting
  `stream=False` ICL WAV synthesis until v2.0.351 transposed them. Upstream
  mlx-audio's `generate_icl` transposes first, at the version heylook copied
  (0.6.10): the bug was in the copy. When a copied upstream loop misbehaves,
  diff it against upstream before blaming upstream.
- **Keep `tts_eos` unsteered and cap decode horizon when `prosody` is active (`v2.0.373`)**:
  steering `tts_eos` (`out[:, -2:-1, :]`) during suffix prefill, keeping a long
  cubic decay horizon (`frames_per_text_token`), and leaving `max_tokens` at
  upstream's unconstrained default allow stochastic sampling on sensitive
  speakers (such as `ryan`) to miss `codec_eos` and loop into trailing
  chuckle/breath frames when correlated slow axes (e.g. `amused` + `warm` or
  `amused` + `energetic`) stack. `_ProsodySteeredLayer` now leaves `tts_eos`
  untouched (`0.0` delta), `_load_safetensors_prosody_pack` clamps
  `frames_per_text_token` to `DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN` (`2.2`,
  even for older sidecars written with `3.2`), and `_prosody_safe_max_tokens`
  applies a generous text-scaled frame ceiling whenever `prosody` is active.
- **Runtime capability truthfulness on unbound overlay / failed graft / missing prosody pack (`v2.0.411`)**:
  static sidecar discovery in `audio_models.audio_info` runs before a TTS model loads. If
  `bind_qwen3_tts_runtime` fails to bind, `speaker_encoder` fails to graft, or the prosody
  pack fails to load, falling through to stock `model.generate(**gen_kwargs)` used to
  silently drop `prosody` with HTTP 200 or return a misleading client `422` on `ref_audio`.
  `audio_worker.py` now derives `runtime_caps` from the live loaded model, refuses unbound
  `CustomVoice`/`VoiceDesign` cloning or `prosody` requests with `AudioCapabilityUnavailableError`
  (HTTP `503`), and propagates `runtime_caps` through `AudioRouter.get_observed_audio_caps`
  into `audio_models.effective_audio_info` so `/v1/models` drops capabilities that did not
  actually bind once loaded.

### Audio worker: a reader that stopped reading held every audio request (v2.0.391)

The worker sends streamed PCM while holding `_infer_lock`, which every STT and
TTS request takes. `sendall` on a socket whose reader stopped blocks forever,
and a cancel only set a flag the loop read between chunks. One stalled speech
client therefore stalled all audio. `send_frame_cancellable` sends in polled
slices, gives up on the cancel flag, and drops a reader that accepts nothing
for `TTS_CLIENT_STALL_TIMEOUT_S`. The other half: a stream that ended without
a DONE frame (worker death, a dropped reader) returned normally from the
router and a worker error was logged and swallowed by the route, so the HTTP
body ended with a clean terminating chunk and the client kept truncated audio
as if it were whole. Both now raise, which aborts the chunked body.
