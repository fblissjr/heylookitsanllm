// Pure-JS unit tests for frontend/js/audio-client.js (run via `node --test tests/e2e/audio-client.test.mjs`).

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  isSttModel,
  isTtsModel,
  isAneAudio,
  pickBestSttModel,
  pickBestTtsModel,
  listTtsVoices,
  buildSpeechPayload,
  stripMarkdownForSpeech,
  encodeMonoWav,
  decodePcm16Chunk,
  createPcmStreamPlayer,
} from '../../frontend/js/audio-client.js';

const ANE_COHERE_STT = {
  id: 'cohere-transcribe-2.0-nano_q8_ane',
  provider: 'mlx',
  capabilities: ['stt'],
  engine: {
    runtime: { value: 'coreai-ane' },
    audio: { kind: 'stt', architecture: 'coreai_cohere_asr_v2', compute: 'ane', sample_rate: 16000 },
  },
};

const ANE_PARAKEET_STT = {
  id: 'parakeet-tdt-ane',
  provider: 'mlx',
  capabilities: ['stt'],
  engine: {
    runtime: { value: 'coreai-ane' },
    audio: { kind: 'stt', architecture: 'coreai_parakeet', compute: 'ane', sample_rate: 16000 },
  },
};

const MLX_PARAKEET_STT = {
  id: 'parakeet-tdt-mlx',
  provider: 'mlx',
  capabilities: ['stt'],
  engine: {
    runtime: { value: 'mlx-audio' },
    audio: { kind: 'stt', architecture: 'parakeet', sample_rate: 16000 },
  },
};

const BASE_TTS = {
  id: 'Qwen3-TTS-12Hz-1.7B-Base-bf16',
  provider: 'mlx',
  capabilities: ['tts', 'tts_streaming', 'voice_cloning'],
  engine: {
    runtime: { value: 'mlx-audio' },
    audio: {
      kind: 'tts',
      tts_model_type: 'base',
      supports_streaming_pcm: true,
      supports_ref_audio: true,
      supports_instruct: false,
      supports_prosody: false,
      builtin_voices: [],
      registered_voices: ['narrator'],
      voices: ['narrator'],
    },
  },
};

const CUSTOM_06B_TTS = {
  id: 'Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16',
  provider: 'mlx',
  capabilities: ['tts', 'tts_streaming'],
  engine: {
    runtime: { value: 'mlx-audio' },
    audio: {
      kind: 'tts',
      tts_model_type: 'custom_voice',
      supports_streaming_pcm: true,
      supports_ref_audio: false,
      supports_instruct: false,
      supports_prosody: false,
      builtin_voices: ['aiden', 'serena'],
      registered_voices: [],
      voices: ['aiden', 'serena'],
    },
  },
};

const CUSTOM_17B_TTS = {
  id: 'Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16',
  provider: 'mlx',
  capabilities: ['tts', 'tts_streaming', 'voice_cloning', 'tts_instruct', 'tts_prosody'],
  engine: {
    runtime: { value: 'mlx-audio' },
    audio: {
      kind: 'tts',
      tts_model_type: 'custom_voice',
      speaker_encoder_source: 'sidecar',
      supports_streaming_pcm: true,
      supports_ref_audio: true,
      supports_instruct: true,
      supports_prosody: true,
      prosody_source: 'sidecar',
      prosody_axes: ['warm', 'whisper', 'energetic', 'urgent', 'amused', 'tender', 'sigh', 'stern'],
      builtin_voices: ['aiden', 'serena'],
      registered_voices: ['clone-1'],
      voices: ['aiden', 'serena', 'clone-1'],
    },
  },
};

const VOICE_DESIGN_TTS = {
  id: 'Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16',
  provider: 'mlx',
  capabilities: ['tts', 'tts_streaming', 'tts_instruct', 'tts_prosody'],
  engine: {
    runtime: { value: 'mlx-audio' },
    audio: {
      kind: 'tts',
      tts_model_type: 'voice_design',
      supports_streaming_pcm: true,
      supports_instruct: true,
      supports_prosody: true,
      prosody_axes: ['warm', 'whisper'],
      builtin_voices: [],
      registered_voices: [],
      voices: [],
    },
  },
};

test('STT and TTS capability classification and ANE ranking', () => {
  const chatRow = { id: 'qwen4', capabilities: ['chat', 'vision'], engine: {} };
  assert.equal(isSttModel(chatRow), false);
  assert.equal(isTtsModel(chatRow), false);
  assert.equal(isSttModel(ANE_COHERE_STT), true);
  assert.equal(isAneAudio(ANE_COHERE_STT), true);
  assert.equal(isAneAudio(MLX_PARAKEET_STT), false);
  assert.equal(isTtsModel(CUSTOM_17B_TTS), true);

  assert.equal(pickBestSttModel([chatRow, MLX_PARAKEET_STT, ANE_PARAKEET_STT, ANE_COHERE_STT]).id, ANE_COHERE_STT.id);
  assert.equal(pickBestSttModel([MLX_PARAKEET_STT, ANE_PARAKEET_STT]).id, ANE_PARAKEET_STT.id);
  assert.equal(pickBestSttModel([MLX_PARAKEET_STT]).id, MLX_PARAKEET_STT.id);
  assert.equal(pickBestSttModel([chatRow]), null);
});

test('TTS model selector prefers dual-capable CustomVoice + prosody without letting 0.6B outrank Base for cloning', () => {
  assert.equal(
    pickBestTtsModel([BASE_TTS, CUSTOM_06B_TTS, CUSTOM_17B_TTS], { preferVoiceCloning: true }).id,
    CUSTOM_17B_TTS.id,
  );
  assert.equal(
    pickBestTtsModel([CUSTOM_06B_TTS, BASE_TTS], { preferVoiceCloning: true }).id,
    BASE_TTS.id,
  );
  assert.equal(pickBestTtsModel([BASE_TTS, CUSTOM_17B_TTS]).id, CUSTOM_17B_TTS.id);
});

test('listTtsVoices separates builtin_voices from registered_voices cleanly', () => {
  assert.deepEqual(listTtsVoices(CUSTOM_17B_TTS), {
    builtin: ['aiden', 'serena'],
    registered: ['clone-1'],
  });
  assert.deepEqual(listTtsVoices(BASE_TTS), {
    builtin: [],
    registered: ['narrator'],
  });
});

test('buildSpeechPayload enforces strict schema, prosody_end trajectory, and instruct omission rule', () => {
  // Zero prosody keeps instruct and omits prosody
  const neutral = buildSpeechPayload({
    model: CUSTOM_17B_TTS.id,
    modelRow: CUSTOM_17B_TTS,
    input: '  Hello world  ',
    voice: 'serena',
    instruct: 'Cheerful delivery',
    prosody: { warm: 0, whisper: 0 },
  });
  assert.deepEqual(neutral, {
    model: CUSTOM_17B_TTS.id,
    input: 'Hello world',
    voice: 'serena',
    response_format: 'pcm',
    stream: true,
    instruct: 'Cheerful delivery',
  });

  // Active prosody omits instruct on CustomVoice so text instruct does not fight opposing mood
  const steered = buildSpeechPayload({
    model: CUSTOM_17B_TTS.id,
    modelRow: CUSTOM_17B_TTS,
    input: 'Keep quiet',
    voice: 'clone-1',
    instruct: 'Cheerful delivery',
    prosody: { whisper: 1.15, warm: 0 },
  });
  assert.equal('instruct' in steered, false);
  assert.deepEqual(steered.prosody, { whisper: 1.15 });
  assert.equal('prosody_end' in steered, false);

  // Trajectory ramping from neutral -> urgent omits prosody, sets prosody_end, and omits instruct
  const rampFromNeutral = buildSpeechPayload({
    model: CUSTOM_17B_TTS.id,
    modelRow: CUSTOM_17B_TTS,
    input: 'Listen closely',
    voice: 'serena',
    instruct: 'Calm voice',
    prosody: { urgent: 0 },
    prosodyEnd: { urgent: 0.9 },
  });
  assert.equal('prosody' in rampFromNeutral, false);
  assert.deepEqual(rampFromNeutral.prosody_end, { urgent: 0.9 });
  assert.equal('instruct' in rampFromNeutral, false);

  // Trajectory decaying from warm -> neutral emits explicit empty prosody_end: {}
  const decayToNeutral = buildSpeechPayload({
    model: CUSTOM_17B_TTS.id,
    modelRow: CUSTOM_17B_TTS,
    input: 'Settling down',
    voice: 'serena',
    prosody: { warm: 0.8 },
    prosodyEnd: { warm: 0 },
  });
  assert.deepEqual(decayToNeutral.prosody, { warm: 0.8 });
  assert.deepEqual(decayToNeutral.prosody_end, {});

  // VoiceDesign requires instruct even when prosody is set
  const vd = buildSpeechPayload({
    model: VOICE_DESIGN_TTS.id,
    modelRow: VOICE_DESIGN_TTS,
    input: 'Designed voice',
    instruct: 'Low gravelly narrator',
    prosody: { warm: 0.6 },
  });
  assert.equal(vd.instruct, 'Low gravelly narrator');
  assert.deepEqual(vd.prosody, { warm: 0.6 });
});

test('encodeMonoWav writes valid 16 kHz RIFF/WAVE PCM16LE and resamples cleanly', () => {
  // 0.1 s sine at 48 kHz -> 1600 samples at 16 kHz
  const inRate = 48000;
  const inSamples = new Float32Array(inRate / 10);
  for (let i = 0; i < inSamples.length; i += 1) {
    inSamples[i] = Math.sin((2 * Math.PI * 440 * i) / inRate) * 1.2; // intentional overshoot to verify clamping
  }
  const wav = encodeMonoWav(inSamples, inRate, 16000);
  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  const ascii = (o, n) => String.fromCharCode(...wav.slice(o, o + n));

  assert.equal(ascii(0, 4), 'RIFF');
  assert.equal(ascii(8, 4), 'WAVE');
  assert.equal(ascii(12, 4), 'fmt ');
  assert.equal(ascii(36, 4), 'data');
  assert.equal(view.getUint16(20, true), 1);     // PCM
  assert.equal(view.getUint16(22, true), 1);     // mono
  assert.equal(view.getUint32(24, true), 16000); // sample rate
  assert.equal(view.getUint16(34, true), 16);    // bits per sample
  assert.equal(view.getUint32(40, true), 1600 * 2);
  assert.equal(wav.byteLength, 44 + 1600 * 2);
});

test('decodePcm16Chunk preserves sample alignment across odd-byte network chunk splits', () => {
  // Encode 3 known int16le values: [0, 16384 (~+0.5), -32768 (-1.0)]
  const raw = new Uint8Array(6);
  const view = new DataView(raw.buffer);
  view.setInt16(0, 0, true);
  view.setInt16(2, 16384, true);
  view.setInt16(4, -32768, true);

  // Split at odd boundaries: [3 bytes], [1 byte], [2 bytes]
  const c1 = decodePcm16Chunk(raw.slice(0, 3), null);
  assert.equal(c1.samples.length, 1);
  assert.equal(c1.samples[0], 0);
  assert.equal(c1.leftover, raw[2]);

  const c2 = decodePcm16Chunk(raw.slice(3, 4), c1.leftover);
  assert.equal(c2.samples.length, 1);
  assert.ok(Math.abs(c2.samples[0] - 0.5) < 1e-4);
  assert.equal(c2.leftover, null);

  const c3 = decodePcm16Chunk(raw.slice(4, 6), c2.leftover);
  assert.equal(c3.samples.length, 1);
  assert.equal(c3.samples[0], -1.0);
  assert.equal(c3.leftover, null);
});

test('stripMarkdownForSpeech cleans formatting and code blocks for natural read-aloud', () => {
  const md = '# Heading\n\nHere is **bold** and a [link](https://example.com) with `code`:\n```py\nprint(1)\n```\n- item one';
  const out = stripMarkdownForSpeech(md);
  assert.equal(out.includes('```'), false);
  assert.equal(out.includes('https://example.com'), false);
  assert.ok(out.includes('Heading'));
  assert.ok(out.includes('bold'));
  assert.ok(out.includes('link'));
  assert.ok(out.includes('code snippet omitted'));
  assert.ok(out.includes('item one'));
});

test('createPcmStreamPlayer reuses a single unlocked AudioContext across stop/speak until dispose', async () => {
  let created = 0;
  let resumed = 0;
  let suspended = 0;
  let closed = 0;
  let silentStarts = 0;
  const mockCtx = {
    state: 'suspended',
    currentTime: 0,
    destination: {},
    async resume() { resumed += 1; this.state = 'running'; },
    async suspend() { suspended += 1; this.state = 'suspended'; },
    close() { closed += 1; this.state = 'closed'; },
    createBuffer(ch, len, sr) {
      return {
        duration: len / sr,
        copyToChannel() {},
      };
    },
    createBufferSource() {
      return {
        buffer: null,
        onended: null,
        connect() {},
        start() {
          if (this.buffer?.duration && this.buffer.duration < 0.001) silentStarts += 1;
          queueMicrotask(() => this.onended?.());
        },
        stop() {},
      };
    },
  };

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    if (String(url).startsWith('/v1/requests/')) return new Response(null, { status: 200 });
    assert.equal(init.method, 'POST');
    const pcm = new Uint8Array(48); // 24 samples = 1 ms
    return new Response(pcm, {
      status: 200,
      headers: {
        'Content-Type': 'audio/pcm',
        'X-Audio-Sample-Rate': '24000',
        'X-Audio-Channels': '1',
        'X-Audio-Voice-Cache': 'prefix_hit',
      },
    });
  };

  try {
    const player = createPcmStreamPlayer({
      audioContextFactory: () => { created += 1; return mockCtx; },
      idleSuspendMs: 10,
    });
    assert.equal(player.unlock(), true);
    assert.equal(created, 1);
    assert.equal(resumed, 1);
    assert.equal(silentStarts, 1);

    const r1 = await player.speak({ payload: { model: 'tts', input: 'one' } });
    assert.equal(r1.voiceCache, 'prefix_hit');
    assert.equal(created, 1);
    assert.equal(closed, 0, 'normal finish must keep unlocked AudioContext alive for iOS Auto-speak');

    // Idle suspend releases CoreAudio hardware without closing the unlocked context
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(suspended, 1);
    assert.equal(mockCtx.state, 'suspended');

    player.stop();
    const r2 = await player.speak({ payload: { model: 'tts', input: 'two' } });
    assert.equal(r2.voiceCache, 'prefix_hit');
    assert.equal(created, 1);
    assert.equal(resumed, 2, 'subsequent speak must resume the suspended AudioContext');
    assert.equal(closed, 0);

    player.dispose();
    assert.equal(closed, 1);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('createPcmStreamPlayer handles iOS interrupted state, coalesces PCM chunks, disconnects sources, and suspends after idle unlock', async () => {
  let resumed = 0;
  let suspended = 0;
  let disconnected = 0;
  let createdBuffers = 0;
  const listeners = new Map();
  const mockCtx = {
    state: 'interrupted',
    currentTime: 0,
    destination: {},
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    async resume() { resumed += 1; this.state = 'running'; },
    async suspend() { suspended += 1; this.state = 'suspended'; },
    close() { this.state = 'closed'; },
    createBuffer(ch, len, sr) {
      createdBuffers += 1;
      return {
        duration: len / sr,
        copyToChannel() {},
      };
    },
    createBufferSource() {
      return {
        buffer: null,
        onended: null,
        connect() {},
        disconnect() { disconnected += 1; },
        start() {
          queueMicrotask(() => this.onended?.());
        },
        stop() {},
      };
    },
  };

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (String(url).startsWith('/v1/requests/')) return new Response(null, { status: 200 });
    // Emit 10 tiny 200-sample (400-byte) chunks: 1st flushes immediately for TTFA,
    // remaining 9 (1800 samples < 4096) batch into 1 trailing buffer instead of 9.
    const stream = new ReadableStream({
      start(controller) {
        for (let i = 0; i < 10; i++) controller.enqueue(new Uint8Array(400));
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'audio/pcm',
        'X-Audio-Sample-Rate': '24000',
        'X-Audio-Voice-Cache': 'miss',
      },
    });
  };

  try {
    const player = createPcmStreamPlayer({
      audioContextFactory: () => mockCtx,
      idleSuspendMs: 10,
    });
    // unlock() must resume from iOS WebKit's 'interrupted' state
    assert.equal(player.unlock(), true);
    assert.equal(resumed, 1);
    assert.equal(mockCtx.state, 'running');

    // Simulate iOS interruption right before speak()
    mockCtx.state = 'interrupted';
    createdBuffers = 0;
    disconnected = 0;
    await player.speak({ payload: { model: 'tts', input: 'hello' } });
    assert.equal(resumed, 2, 'speak() must resume from iOS interrupted state');
    assert.equal(createdBuffers, 2, '10 tiny chunks should coalesce into first-chunk + 1 batched buffer');
    await new Promise((r) => setTimeout(r, 25));
    assert.ok(disconnected >= 2, 'ended AudioBufferSourceNodes must disconnect');
    assert.equal(suspended, 1, 'idleSuspendMs must suspend context after speak finishes');

    player.dispose();
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('createPcmStreamPlayer caps lookahead AudioBuffers and drains remaining chunks as sources end', async () => {
  let activeSources = 0;
  let peakSources = 0;
  let totalScheduled = 0;
  const scheduled = [];
  const mockCtx = {
    state: 'running',
    currentTime: 0,
    destination: {},
    async resume() { this.state = 'running'; },
    async suspend() { this.state = 'suspended'; },
    close() { this.state = 'closed'; },
    createBuffer(ch, len, sr) {
      return {
        duration: len / sr,
        copyToChannel() {},
      };
    },
    createBufferSource() {
      const src = {
        buffer: null,
        onended: null,
        connect() {},
        disconnect() {},
        start(when) {
          activeSources += 1;
          totalScheduled += 1;
          if (activeSources > peakSources) peakSources = activeSources;
          scheduled.push({ src, endAt: when + (this.buffer?.duration ?? 0) });
        },
        stop() {},
      };
      return src;
    },
  };

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (String(url).startsWith('/v1/requests/')) return new Response(null, { status: 200 });
    // Emit 12 chunks of 12,000 samples (0.5 s each at 24 kHz = 6.0 s total) immediately.
    const stream = new ReadableStream({
      start(controller) {
        for (let i = 0; i < 12; i++) controller.enqueue(new Uint8Array(12000 * 2));
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'audio/pcm',
        'X-Audio-Sample-Rate': '24000',
      },
    });
  };

  try {
    const player = createPcmStreamPlayer({
      audioContextFactory: () => mockCtx,
      idleSuspendMs: 1000,
      lookaheadSeconds: 1.0,
    });
    const speakPromise = player.speak({ payload: { model: 'tts', input: 'long reply' } });

    // Let the entire HTTP stream finish reading into the player's JS queue.
    await new Promise((r) => setTimeout(r, 15));
    assert.ok(totalScheduled <= 3, `expected <=3 sources scheduled ahead for 1.0s lookahead, got ${totalScheduled}`);
    assert.ok(peakSources <= 3, `expected peak active sources <=3, got ${peakSources}`);

    // Drain each scheduled source sequentially as playback time advances.
    let safety = 0;
    while (scheduled.length > 0 && safety < 50) {
      safety += 1;
      const next = scheduled.shift();
      mockCtx.currentTime = next.endAt;
      activeSources -= 1;
      next.src.onended?.();
      await Promise.resolve();
    }

    const res = await speakPromise;
    assert.equal(totalScheduled, 12, 'all 12 chunks must eventually be scheduled and played');
    assert.ok(peakSources <= 3, `peak simultaneous AudioBufferSourceNodes must stay bounded (${peakSources})`);
    assert.equal(res.aborted, false);
    assert.ok(Math.abs(res.durationS - 6.0) < 0.01);
    player.dispose();
  } finally {
    globalThis.fetch = origFetch;
  }
});
