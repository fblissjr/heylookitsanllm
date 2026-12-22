// Shared native audio client helpers for Audio Playground (#/audio) and Chat Voice Mode.
// Pure-JS WAV encoding, PCM16LE chunk decoding, capability-based model selection,
// strict /v1/audio/* wire helpers, and Web Audio mic capture / streaming PCM playback.

import { requestId, httpError } from './api.js';

// ---------------------------------------------------------------------------
// Capability & model selection helpers (pure, unit-tested)
// ---------------------------------------------------------------------------

export function isSttModel(row) {
  return Boolean(
    row?.engine?.audio?.kind === 'stt'
    || (row?.capabilities ?? []).includes('stt'),
  );
}

export function isTtsModel(row) {
  return Boolean(
    row?.engine?.audio?.kind === 'tts'
    || (row?.capabilities ?? []).includes('tts'),
  );
}

export function isAneAudio(row) {
  return row?.engine?.audio?.compute === 'ane'
    || row?.engine?.runtime?.value === 'coreai-ane';
}

export function pickBestSttModel(models) {
  const stt = (models ?? []).filter(isSttModel);
  if (!stt.length) return null;
  const rank = (row) => {
    const ane = isAneAudio(row) ? 0 : 1;
    const arch = String(row?.engine?.audio?.architecture ?? '').toLowerCase();
    const cohere = arch.includes('cohere') ? 0 : 1;
    return [ane, cohere, String(row.id ?? '')];
  };
  return [...stt].sort((a, b) => {
    const ra = rank(a);
    const rb = rank(b);
    for (let i = 0; i < ra.length; i += 1) {
      if (ra[i] < rb[i]) return -1;
      if (ra[i] > rb[i]) return 1;
    }
    return 0;
  })[0];
}

export function pickBestTtsModel(models, { preferVoiceCloning = false } = {}) {
  const tts = (models ?? []).filter(isTtsModel);
  if (!tts.length) return null;
  const rank = (row) => {
    const caps = new Set(row?.capabilities ?? []);
    const hasClone = caps.has('voice_cloning') || Boolean(row?.engine?.audio?.supports_ref_audio);
    const hasInstruct = caps.has('tts_instruct') || Boolean(row?.engine?.audio?.supports_instruct);
    const hasProsody = caps.has('tts_prosody') || Boolean(row?.engine?.audio?.supports_prosody);
    const hasStream = caps.has('tts_streaming') || Boolean(row?.engine?.audio?.supports_streaming_pcm);
    if (preferVoiceCloning) {
      return [
        hasClone ? 0 : 1,
        (hasClone && hasInstruct && hasProsody) ? 0 : 1,
        (hasClone && hasInstruct) ? 0 : 1,
        hasStream ? 0 : 1,
        String(row.id ?? ''),
      ];
    }
    return [
      hasProsody ? 0 : 1,
      hasInstruct ? 0 : 1,
      hasClone ? 0 : 1,
      hasStream ? 0 : 1,
      String(row.id ?? ''),
    ];
  };
  return [...tts].sort((a, b) => {
    const ra = rank(a);
    const rb = rank(b);
    for (let i = 0; i < ra.length; i += 1) {
      if (ra[i] < rb[i]) return -1;
      if (ra[i] > rb[i]) return 1;
    }
    return 0;
  })[0];
}

export function listTtsVoices(row) {
  const audio = row?.engine?.audio ?? {};
  const hasSplit = Array.isArray(audio.builtin_voices) || Array.isArray(audio.registered_voices);
  if (hasSplit) {
    return {
      builtin: [...(audio.builtin_voices ?? [])],
      registered: [...(audio.registered_voices ?? [])],
    };
  }
  const all = [...(audio.voices ?? [])];
  if (audio.tts_model_type === 'base') {
    return { builtin: [], registered: all };
  }
  return { builtin: all, registered: [] };
}

function cleanProsodyMap(map) {
  if (!map || typeof map !== 'object') return null;
  const out = {};
  for (const [axis, val] of Object.entries(map)) {
    const n = Number(val);
    if (Number.isFinite(n) && Math.abs(n) > 1e-6) {
      out[axis] = Math.round(n * 1000) / 1000;
    }
  }
  return out;
}

/**
 * Build a strict (`extra="forbid"`) POST /v1/audio/speech payload.
 *
 * When any prosody axis (or prosody_end trajectory) is active on a non-VoiceDesign
 * model, `instruct` is intentionally omitted so cached text instruct does not
 * fight opposing continuous prosody moods (e.g. whisper / stern / sigh).
 */
export function buildSpeechPayload({
  model,
  modelRow = null,
  input,
  voice = 'default',
  instruct = null,
  prosody = null,
  prosodyEnd = undefined,
  responseFormat = 'pcm',
  stream = true,
  language = null,
  streamingInterval = null,
}) {
  const audio = modelRow?.engine?.audio ?? {};
  const isVoiceDesign = audio.tts_model_type === 'voice_design';
  const body = {
    model,
    input: String(input ?? '').trim(),
    response_format: responseFormat,
    stream: Boolean(stream),
  };
  if (voice && voice !== 'default') {
    body.voice = voice;
  } else {
    body.voice = 'default';
  }

  const startMap = cleanProsodyMap(prosody);
  const hasStart = Boolean(startMap && Object.keys(startMap).length > 0);
  const endProvided = prosodyEnd !== undefined && prosodyEnd !== null;
  const endMap = endProvided ? cleanProsodyMap(prosodyEnd) : null;
  const hasEnd = Boolean(endMap && Object.keys(endMap).length > 0);
  const hasTrajectory = endProvided && (hasStart || hasEnd);
  const prosodyActive = hasStart || hasEnd;

  if (hasStart) body.prosody = startMap;
  if (hasTrajectory) body.prosody_end = endMap;

  const trimmedInstruct = typeof instruct === 'string' ? instruct.trim() : '';
  if (trimmedInstruct && (!prosodyActive || isVoiceDesign)) {
    body.instruct = trimmedInstruct;
  }

  const trimmedLang = typeof language === 'string' ? language.trim() : '';
  if (trimmedLang) body.language = trimmedLang;

  if (streamingInterval != null && Number.isFinite(Number(streamingInterval))) {
    body.streaming_interval = Number(streamingInterval);
  }
  return body;
}

/**
 * Turn an assistant markdown reply into clean spoken prose for Chat Voice Mode.
 */
export function stripMarkdownForSpeech(markdown, maxChars = 4096) {
  let text = String(markdown ?? '');
  // Drop fenced code blocks rather than reading syntax punctuation aloud.
  text = text.replace(/```[\s\S]*?```/g, ' (code snippet omitted) ');
  // Inline code: keep the identifier, drop backticks.
  text = text.replace(/`([^`]+)`/g, '$1');
  // Images -> alt text or drop; links -> label text.
  text = text.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
  text = text.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1');
  // Headings, blockquotes, horizontal rules, list markers.
  text = text.replace(/^\s{0,3}#{1,6}\s+/gm, '');
  text = text.replace(/^\s{0,3}>\s?/gm, '');
  text = text.replace(/^\s{0,3}(?:[-*_]\s*){3,}$/gm, '');
  text = text.replace(/^\s*[-*+]\s+/gm, '');
  // Bold / italic / strikethrough markers.
  text = text.replace(/(\*\*|__|\*|_|~~)(.*?)\1/g, '$2');
  // Collapse whitespace.
  text = text.replace(/\n{2,}/g, '\n').replace(/[ \t]+/g, ' ').trim();
  if (maxChars > 0 && text.length > maxChars) {
    text = `${text.slice(0, maxChars - 1).trimEnd()}…`;
  }
  return text;
}

// ---------------------------------------------------------------------------
// Pure-JS WAV encoder (16 kHz mono PCM16LE) & streaming PCM16LE decoder
// ---------------------------------------------------------------------------

function resampleMonoLinear(samples, fromRate, toRate) {
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (fromRate === toRate || !fromRate || !toRate) return Float32Array.from(samples);
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = samples[Math.min(idx, last)];
    const b = samples[Math.min(idx + 1, last)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function encodeMonoWav(float32Samples, inputSampleRate, targetSampleRate = 16000) {
  const rate = targetSampleRate || inputSampleRate || 16000;
  const pcmFloat = resampleMonoLinear(float32Samples, inputSampleRate || rate, rate);
  const numSamples = pcmFloat.length;
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);       // PCM fmt chunk size
  view.setUint16(20, 1, true);        // PCM linear format
  view.setUint16(22, 1, true);        // mono
  view.setUint32(24, rate, true);     // sample rate
  view.setUint32(28, rate * 2, true); // byte rate
  view.setUint16(32, 2, true);        // block align (1 ch * 2 bytes)
  view.setUint16(34, 16, true);       // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, pcmFloat[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(offset, int16, true);
    offset += 2;
  }
  return new Uint8Array(buf);
}

/**
 * Decode an arbitrary-boundary chunk of signed 16-bit little-endian mono PCM
 * into normalized Float32 samples in [-1, 1], carrying over a single trailing
 * odd byte to the next chunk so multi-chunk streams never lose alignment.
 */
export function decodePcm16Chunk(chunk, leftoverByte = null) {
  const src = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
  const hasCarry = leftoverByte !== null && leftoverByte !== undefined;
  const totalBytes = src.length + (hasCarry ? 1 : 0);
  const usableBytes = totalBytes - (totalBytes % 2);
  const numSamples = usableBytes / 2;
  const samples = new Float32Array(numSamples);

  if (usableBytes > 0) {
    let readIdx = 0;
    let outIdx = 0;
    if (hasCarry) {
      const lo = leftoverByte & 0xff;
      const hi = src[0] & 0xff;
      let val = (hi << 8) | lo;
      if (val >= 0x8000) val -= 0x10000;
      samples[outIdx++] = val / 32768;
      readIdx = 1;
    }
    const end = src.length - ((totalBytes % 2) ? 1 : 0);
    for (; readIdx + 1 < end; readIdx += 2) {
      const lo = src[readIdx];
      const hi = src[readIdx + 1];
      let val = (hi << 8) | lo;
      if (val >= 0x8000) val -= 0x10000;
      samples[outIdx++] = val / 32768;
    }
  }
  const nextLeftover = (totalBytes % 2) === 1
    ? (src.length > 0 ? src[src.length - 1] : leftoverByte)
    : null;
  return { samples, leftover: nextLeftover };
}

// ---------------------------------------------------------------------------
// HTTP helpers for /v1/audio/*
// ---------------------------------------------------------------------------

export async function cancelAudioRequest(reqId) {
  if (!reqId) return;
  try {
    await fetch(`/v1/requests/${encodeURIComponent(reqId)}`, { method: 'DELETE' });
  } catch { /* best-effort cooperative cancel */ }
}

export async function transcribeWav({
  model,
  wavBlob,
  filename = 'recording.wav',
  language = '',
  signal,
  reqId = requestId(),
}) {
  const form = new FormData();
  form.append('file', wavBlob, filename);
  form.append('model', model);
  if (language && language.trim()) form.append('language', language.trim());
  const res = await fetch('/v1/audio/transcriptions', {
    method: 'POST',
    headers: { 'X-Request-ID': reqId },
    body: form,
    signal,
  });
  if (!res.ok) throw await httpError(res);
  const data = await res.json();
  return { ...data, requestId: reqId };
}

export async function listNamedVoices({ ownerApp = null, signal } = {}) {
  const qs = ownerApp ? `?owner_app=${encodeURIComponent(ownerApp)}` : '';
  const res = await fetch(`/v1/audio/voices${qs}`, {
    method: 'GET',
    headers: { 'X-Request-ID': requestId() },
    signal,
  });
  if (!res.ok) throw await httpError(res);
  return res.json();
}

export async function registerNamedVoice({
  model = null,
  name,
  file,
  refText = '',
  overwrite = true,
  ownerApp = 'audio-playground',
  signal,
}) {
  const form = new FormData();
  if (model) form.append('model', model);
  form.append('name', name);
  form.append('file', file, file.name || `${name}.wav`);
  if (refText && refText.trim()) form.append('ref_text', refText.trim());
  form.append('overwrite', overwrite ? 'true' : 'false');
  if (ownerApp && ownerApp.trim()) form.append('owner_app', ownerApp.trim());
  const res = await fetch('/v1/audio/voices', {
    method: 'POST',
    headers: { 'X-Request-ID': requestId() },
    body: form,
    signal,
  });
  if (!res.ok) throw await httpError(res);
  return res.json();
}

export async function deleteNamedVoice({ name, signal }) {
  const res = await fetch(`/v1/audio/voices/${encodeURIComponent(name)}`, {
    method: 'DELETE',
    headers: { 'X-Request-ID': requestId() },
    signal,
  });
  if (!res.ok) throw await httpError(res);
  return res.json();
}

export async function synthesizeWav({ payload, signal, reqId = requestId() }) {
  const started = performance.now();
  const res = await fetch('/v1/audio/speech', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Request-ID': reqId,
    },
    body: JSON.stringify({ ...payload, response_format: 'wav', stream: false }),
    signal,
  });
  if (!res.ok) throw await httpError(res);
  const blob = await res.blob();
  return {
    blob,
    sampleRate: Number(res.headers.get('X-Audio-Sample-Rate')) || 24000,
    voiceCache: res.headers.get('X-Audio-Voice-Cache') || null,
    requestId: res.headers.get('X-Request-ID') || reqId,
    elapsedMs: performance.now() - started,
  };
}

// ---------------------------------------------------------------------------
// Browser microphone capture (16 kHz mono WAV, zero MediaRecorder codec issues)
// ---------------------------------------------------------------------------

const MAX_MIC_RECORDING_SECONDS = 180;
const PCM_BATCH_MIN_SAMPLES = 4096; // ~170 ms at 24 kHz after first chunk
const PCM_DEFAULT_LOOKAHEAD_S = 3.0; // bound simultaneous WebKit AudioBuffer graph memory

function needsAudioResume(ctx) {
  // iOS Safari transitions AudioContext to 'interrupted' (not 'suspended') on
  // phone calls, Siri, alarms, screen lock, or audio route changes.
  return Boolean(ctx && (ctx.state === 'suspended' || ctx.state === 'interrupted'));
}

async function ensureAudioRunning(ctx) {
  if (!needsAudioResume(ctx)) return;
  try { await ctx.resume?.(); } catch { /* ignore */ }
}

export function micSupported() {
  return Boolean(
    typeof navigator !== 'undefined'
    && navigator.mediaDevices?.getUserMedia
    && (typeof AudioContext !== 'undefined' || typeof webkitAudioContext !== 'undefined'),
  );
}

export async function startMicRecorder({
  targetSampleRate = 16000,
  maxDurationS = MAX_MIC_RECORDING_SECONDS,
  onMaxDuration = null,
} = {}) {
  if (!micSupported()) {
    throw new Error('Microphone capture requires a secure context (HTTPS or localhost) and browser Web Audio support.');
  }
  // Instantiate and resume AudioContext synchronously inside the user gesture
  // BEFORE awaiting getUserMedia(), so first-time iOS Safari permission prompts
  // do not expire transient user activation and leave AudioContext suspended.
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  let audioCtx = new AudioCtx();
  ensureAudioRunning(audioCtx);

  let stream = null;
  let source = null;
  let silentGain = null;
  let processor = null;
  const chunks = [];
  let totalSamples = 0;
  let maxSamples = Infinity;
  let rate = 48000; // kept here: teardown at the length cap drops audioCtx before stop() runs
  let closed = false;
  let hitMax = false;
  let flushResolve = null;

  const teardown = async () => {
    if (closed) return;
    closed = true;
    try {
      if (processor?.port) processor.port.onmessage = null;
      if (processor && 'onaudioprocess' in processor) processor.onaudioprocess = null;
      processor?.disconnect();
    } catch { /* ignore */ }
    try { source?.disconnect(); } catch { /* ignore */ }
    try { silentGain?.disconnect(); } catch { /* ignore */ }
    for (const track of stream?.getTracks?.() ?? []) {
      try { track.stop(); } catch { /* ignore */ }
    }
    if (audioCtx) {
      const ctxToClose = audioCtx;
      audioCtx = null;
      try { await ctxToClose.close(); } catch { /* ignore */ }
    }
  };

  const pushChunk = (samples) => {
    if (closed || !samples?.length || totalSamples >= maxSamples) return;
    const room = maxSamples - totalSamples;
    const slice = samples.length > room ? samples.subarray(0, room) : samples;
    chunks.push(slice);
    totalSamples += slice.length;
    if (totalSamples >= maxSamples && !hitMax) {
      hitMax = true;
      // Stop mic hardware + 48 kHz AudioContext immediately at the cap instead
      // of silently dropping samples while burning battery indefinitely.
      teardown().catch(() => {});
      try { onMaxDuration?.(); } catch { /* isolate */ }
    }
  };

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    await ensureAudioRunning(audioCtx);
    rate = audioCtx.sampleRate || 48000;
    if (Number.isFinite(maxDurationS) && maxDurationS > 0) {
      maxSamples = Math.round(rate * maxDurationS);
    }
    source = audioCtx.createMediaStreamSource(stream);
    // Zero-gain sink keeps WebKit's audio graph pulling without audible feedback.
    silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    let usedWorklet = false;
    if (audioCtx.audioWorklet && typeof AudioWorkletNode === 'function') {
      try {
        await audioCtx.audioWorklet.addModule('/js/mic-worklet.js');
        if (closed) return null;
        const worklet = new AudioWorkletNode(audioCtx, 'heylook-mic-capture', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        worklet.port.onmessage = (ev) => {
          const data = ev.data;
          if (data instanceof Float32Array) {
            pushChunk(data);
          } else if (data && data.flushed && flushResolve) {
            const done = flushResolve;
            flushResolve = null;
            done();
          }
        };
        processor = worklet;
        usedWorklet = true;
      } catch {
        // Fallback to ScriptProcessorNode below if AudioWorklet cannot load.
      }
    }

    if (!usedWorklet) {
      processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (ev) => {
        if (closed || totalSamples >= maxSamples) return;
        const ch = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch.length);
        copy.set(ch);
        pushChunk(copy);
      };
    }

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioCtx.destination);
  } catch (err) {
    await teardown();
    throw err;
  }

  const startedAt = performance.now();

  return {
    elapsedSeconds() {
      return (performance.now() - startedAt) / 1000;
    },
    async cancel() {
      chunks.length = 0;
      totalSamples = 0;
      await teardown();
    },
    async stop() {
      // Flush any trailing <4096-sample partial buffer from the AudioWorklet
      // before closing the AudioContext so the last ~85 ms is never clipped.
      if (!closed && processor?.port) {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            if (flushResolve === done) flushResolve = null;
            resolve();
          }, 150);
          const done = () => {
            clearTimeout(timer);
            resolve();
          };
          flushResolve = done;
          try {
            processor.port.postMessage('flush');
          } catch {
            flushResolve = null;
            done();
          }
        });
      }
      await teardown();
      const merged = new Float32Array(totalSamples);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.length;
      }
      // Drop raw chunk references immediately before resampling/WAV allocation
      // to cut peak Jetsam memory on iOS Safari.
      chunks.length = 0;
      totalSamples = 0;
      const wavBytes = encodeMonoWav(merged, rate, targetSampleRate);
      const blob = new Blob([wavBytes], { type: 'audio/wav' });
      return {
        wavBytes,
        blob,
        durationS: merged.length / rate,
      };
    },
  };
}

// ---------------------------------------------------------------------------
// Streaming 24 kHz PCM16LE player with instant cooperative barge-in stop
// ---------------------------------------------------------------------------

export function createPcmStreamPlayer({
  audioContextFactory,
  idleSuspendMs = 1500,
  lookaheadSeconds = PCM_DEFAULT_LOOKAHEAD_S,
} = {}) {
  let active = null; // { reqId, abort, sources, queued, stopped }
  let sharedCtx = null;
  let idleTimer = null;

  function cancelIdleSuspend() {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  }

  function suspend() {
    cancelIdleSuspend();
    if (active || !sharedCtx || sharedCtx.state !== 'running') return;
    try { sharedCtx.suspend?.().catch?.(() => {}); } catch { /* ignore */ }
  }

  function scheduleIdleSuspend(delayOverrideMs = null) {
    cancelIdleSuspend();
    if (active || !sharedCtx || sharedCtx.state !== 'running') return;
    const delay = delayOverrideMs ?? idleSuspendMs;
    if (!(delay > 0)) {
      suspend();
      return;
    }
    idleTimer = setTimeout(() => {
      idleTimer = null;
      suspend();
    }, delay);
  }

  function ensureAudioContext() {
    if (sharedCtx && sharedCtx.state !== 'closed') return sharedCtx;
    const make = audioContextFactory ?? (() => {
      const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
      return AudioCtx ? new AudioCtx() : null;
    });
    sharedCtx = make();
    if (sharedCtx && typeof sharedCtx.addEventListener === 'function') {
      sharedCtx.addEventListener('statechange', () => {
        if (!sharedCtx || sharedCtx.state === 'closed') return;
        // If iOS interrupts or unexpectedly suspends mid-playback (phone call,
        // Siri, route change, autoplay gate), cancel cleanly instead of hanging
        // forever on frozen currentTime / un-fired source.onended.
        if ((sharedCtx.state === 'interrupted' || sharedCtx.state === 'suspended') && active) {
          stop({ sendCancel: true });
        }
      });
    }
    return sharedCtx;
  }

  /**
   * Call synchronously inside a user gesture (Send, Mic, Auto-speak toggle,
   * Speak button) so iOS Safari unlocks Web Audio playback for replies that
   * finish streaming asynchronously seconds later.
   */
  function unlock() {
    try {
      cancelIdleSuspend();
      const ctx = ensureAudioContext();
      if (!ctx) return false;
      if (needsAudioResume(ctx)) {
        ctx.resume?.().catch?.(() => {});
      }
      if (typeof ctx.createBuffer === 'function' && typeof ctx.createBufferSource === 'function') {
        const silent = ctx.createBuffer(1, 1, 24000);
        const src = ctx.createBufferSource();
        src.buffer = silent;
        src.connect(ctx.destination);
        src.onended = () => { try { src.disconnect?.(); } catch { /* ignore */ } };
        src.start(0);
      }
      // Schedule an idle suspend so an unlock that is not followed by speak()
      // (e.g. toggling Auto-speak or an aborted generation) releases CoreAudio
      // hardware instead of leaving AURemoteIO hot indefinitely.
      if (!active && idleSuspendMs > 0) {
        scheduleIdleSuspend(Math.max(idleSuspendMs, 4000));
      }
      return true;
    } catch {
      return false;
    }
  }

  function stop({ sendCancel = true } = {}) {
    if (!active) return;
    const cur = active;
    active = null;
    cur.stopped = true;
    try { cur.abort.abort(); } catch { /* ignore */ }
    for (const src of cur.sources) {
      try { src.stop(); } catch { /* ignore */ }
      try { src.disconnect?.(); } catch { /* ignore */ }
    }
    cur.sources.clear();
    if (cur.queued) cur.queued.length = 0;
    if (sendCancel && cur.reqId) {
      cancelAudioRequest(cur.reqId);
    }
    scheduleIdleSuspend();
  }

  function dispose() {
    cancelIdleSuspend();
    stop({ sendCancel: true });
    cancelIdleSuspend();
    if (sharedCtx) {
      const ctx = sharedCtx;
      sharedCtx = null;
      try { ctx.close?.(); } catch { /* ignore */ }
    }
  }

  async function speak({
    payload,
    signal,
    onHeaders,
    onFirstChunk,
    onProgress,
  }) {
    stop({ sendCancel: true });
    cancelIdleSuspend();

    const reqId = requestId();
    const abort = new AbortController();
    const onOuterAbort = () => stop({ sendCancel: true });
    if (signal) {
      if (signal.aborted) {
        const e = new Error('Aborted');
        e.name = 'AbortError';
        throw e;
      }
      signal.addEventListener('abort', onOuterAbort, { once: true });
    }

    const run = { reqId, abort, sources: new Set(), queued: [], stopped: false };
    active = run;

    const startedAt = performance.now();
    let sampleRate = 24000;
    let voiceCache = null;
    let firstChunkMs = null;
    let totalSamples = 0;
    let nextPlayTime = 0;
    let leftover = null;

    try {
      const audioCtx = ensureAudioContext();
      await ensureAudioRunning(audioCtx);
      if (run.stopped || active !== run || abort.signal.aborted) {
        return {
          aborted: true,
          sampleRate,
          voiceCache,
          firstChunkMs,
          durationS: 0,
          elapsedMs: performance.now() - startedAt,
          requestId: reqId,
        };
      }
      const res = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Request-ID': reqId,
        },
        body: JSON.stringify({ ...payload, response_format: 'pcm', stream: true }),
        signal: abort.signal,
      });
      if (!res.ok) throw await httpError(res);

      sampleRate = Number(res.headers.get('X-Audio-Sample-Rate')) || 24000;
      voiceCache = res.headers.get('X-Audio-Voice-Cache') || null;
      onHeaders?.({ sampleRate, voiceCache, requestId: reqId });

      const reader = res.body?.getReader?.();
      if (!reader) {
        const raw = new Uint8Array(await res.arrayBuffer());
        const decoded = decodePcm16Chunk(raw);
        if (decoded.samples.length && audioCtx && !run.stopped) {
          firstChunkMs = performance.now() - startedAt;
          onFirstChunk?.({ firstChunkMs, sampleRate, voiceCache });
          totalSamples = decoded.samples.length;
          const buf = audioCtx.createBuffer(1, decoded.samples.length, sampleRate);
          buf.copyToChannel(decoded.samples, 0);
          const src = audioCtx.createBufferSource();
          src.buffer = buf;
          src.connect(audioCtx.destination);
          run.sources.add(src);
          await new Promise((resolve) => {
            const done = () => {
              run.sources.delete(src);
              try { src.disconnect?.(); } catch { /* ignore */ }
              resolve();
            };
            src.onended = done;
            abort.signal.addEventListener('abort', done, { once: true });
            src.start();
          });
        }
      } else {
        const pendingChunks = [];
        let pendingSamples = 0;
        let streamDone = false;
        let drainResolve = null;
        const maxLookahead = Number.isFinite(lookaheadSeconds) && lookaheadSeconds > 0
          ? lookaheadSeconds
          : PCM_DEFAULT_LOOKAHEAD_S;

        const maybeResolveDrain = () => {
          if (!drainResolve) return;
          if (run.stopped || (streamDone && run.queued.length === 0 && run.sources.size === 0)) {
            const done = drainResolve;
            drainResolve = null;
            done();
          }
        };

        const pumpQueue = () => {
          if (!audioCtx || run.stopped) {
            run.queued.length = 0;
            maybeResolveDrain();
            return;
          }
          while (run.queued.length > 0) {
            const now = audioCtx.currentTime;
            const bufferedAhead = nextPlayTime - now;
            // Always schedule at least one active source; cap lookahead so fast
            // local TTS does not flood WebKit's audio graph with dozens of
            // simultaneous Float32 AudioBuffers.
            if (run.sources.size > 0 && bufferedAhead >= maxLookahead) break;
            const merged = run.queued.shift();
            const buf = audioCtx.createBuffer(1, merged.length, sampleRate);
            buf.copyToChannel(merged, 0);
            const src = audioCtx.createBufferSource();
            src.buffer = buf;
            src.connect(audioCtx.destination);
            if (nextPlayTime < now + 0.015) nextPlayTime = now + 0.02;
            const startAt = nextPlayTime;
            nextPlayTime += buf.duration;
            run.sources.add(src);
            src.onended = () => {
              run.sources.delete(src);
              try { src.disconnect?.(); } catch { /* ignore */ }
              pumpQueue();
              maybeResolveDrain();
            };
            src.start(startAt);
          }
        };

        const flushPending = () => {
          if (!pendingSamples || !audioCtx || run.stopped) {
            pendingChunks.length = 0;
            pendingSamples = 0;
            return;
          }
          let merged;
          if (pendingChunks.length === 1) {
            merged = pendingChunks[0];
          } else {
            merged = new Float32Array(pendingSamples);
            let off = 0;
            for (const c of pendingChunks) {
              merged.set(c, off);
              off += c.length;
            }
          }
          pendingChunks.length = 0;
          pendingSamples = 0;
          run.queued.push(merged);
          pumpQueue();
        };

        try {
          for (;;) {
            const { done, value } = await reader.read();
            if (done || run.stopped) break;
            if (!value || !value.length) continue;

            const decoded = decodePcm16Chunk(value, leftover);
            leftover = decoded.leftover;
            if (!decoded.samples.length) continue;

            const isFirst = firstChunkMs === null;
            if (isFirst) {
              firstChunkMs = performance.now() - startedAt;
              onFirstChunk?.({ firstChunkMs, sampleRate, voiceCache });
            }
            totalSamples += decoded.samples.length;

            if (audioCtx && !run.stopped) {
              pendingChunks.push(decoded.samples);
              pendingSamples += decoded.samples.length;
              // Flush the first chunk immediately for lowest TTFA, then batch
              // subsequent chunks to ~170 ms so fast local TTS doesn't create
              // hundreds of tiny AudioBufferSourceNodes in WebKit's audio graph.
              if (isFirst || pendingSamples >= PCM_BATCH_MIN_SAMPLES) {
                flushPending();
              }
            }
            onProgress?.({
              firstChunkMs,
              durationS: totalSamples / sampleRate,
              sampleRate,
              voiceCache,
            });
          }
          flushPending();
          streamDone = true;
          pumpQueue();
        } finally {
          pendingChunks.length = 0;
          pendingSamples = 0;
          reader.cancel().catch(() => {});
        }

        // Wait cleanly for queued + scheduled tail buffers to finish playing unless stopped.
        if (audioCtx && !run.stopped && audioCtx.state === 'running' && (run.queued.length > 0 || run.sources.size > 0)) {
          await new Promise((resolve) => {
            drainResolve = resolve;
            const onAbort = () => {
              if (drainResolve === resolve) drainResolve = null;
              resolve();
            };
            abort.signal.addEventListener('abort', onAbort, { once: true });
            maybeResolveDrain();
          });
        } else if (audioCtx && !run.stopped && audioCtx.state === 'running' && nextPlayTime > audioCtx.currentTime) {
          const remainMs = Math.max(0, (nextPlayTime - audioCtx.currentTime) * 1000);
          await new Promise((resolve) => {
            const timer = setTimeout(resolve, remainMs + 40);
            abort.signal.addEventListener('abort', () => {
              clearTimeout(timer);
              resolve();
            }, { once: true });
          });
        }
      }

      return {
        aborted: run.stopped,
        sampleRate,
        voiceCache,
        firstChunkMs,
        durationS: totalSamples / sampleRate,
        elapsedMs: performance.now() - startedAt,
        requestId: reqId,
      };
    } finally {
      if (signal) signal.removeEventListener('abort', onOuterAbort);
      if (active === run) {
        active = null;
        for (const src of run.sources) {
          try { src.stop(); } catch { /* ignore */ }
        }
        run.sources.clear();
        scheduleIdleSuspend();
      }
    }
  }

  return {
    unlock,
    speak,
    stop,
    suspend,
    dispose,
    isPlaying() { return active !== null; },
  };
}
