// Text-to-Speech pane inside the Audio Playground (#/audio): model picker,
// instruct & continuous prosody/trajectory steering, streaming PCM16 playback,
// and WAV rendering/download.

import { createModelPicker } from '../../core/ui/model-picker.js';
import { createEl as el, setStatus } from '../../js/utils.js';
import { api, requestId } from '../../js/api.js';
import {
  isTtsModel,
  pickBestTtsModel,
  listTtsVoices,
  buildSpeechPayload,
  cancelAudioRequest,
  synthesizeWav,
  createPcmStreamPlayer,
} from '../../js/audio-client.js';

const DEFAULT_SAMPLE_TEXT = 'Hello from heylook. The morning light is calm and clear across the studio.';

export function fmtWeight(v) {
  const n = Number(v) || 0;
  if (Math.abs(n) < 1e-6) return '0.00';
  return `${n > 0 ? '+' : '−'}${Math.abs(n).toFixed(2)}`;
}

export function syncSliderVars(input, readout) {
  input.style.setProperty('--attr-min', input.min || '-2');
  input.style.setProperty('--attr-max', input.max || '2');
  input.style.setProperty('--control-value', input.value);
  const formatted = fmtWeight(input.value);
  input.setAttribute('aria-valuetext', formatted);
  if (readout) readout.textContent = formatted;
}

export function createTtsPane(ctx, voicesSection) {
  const s = ctx.state;
  const { buildLabeledField, buildBadge } = ctx.audio;

  s.player = createPcmStreamPlayer();
  s.wavAbort = null;
  s.wavReqId = null;
  s.wavUrl = null;
  s.prosodyValues = {};
  s.prosodyEndValues = {};
  s.prosodySliders = new Map();
  s.prosodyEndSliders = new Map();

  const revokeWavUrl = () => {
    if (s.wavUrl) {
      URL.revokeObjectURL(s.wavUrl);
      s.wavUrl = null;
    }
  };

  const ttsPane = el('section', { class: 'audio__pane', hidden: true, 'aria-label': 'Text-to-Speech' });

  const ttsPicker = createModelPicker({
    attrs: { class: 'input' },
    filter: isTtsModel,
    pickInitial: (rows) => pickBestTtsModel(rows, { preferVoiceCloning: true }),
    signal: ctx.signal,
    autoSubscribe: false,
  });
  const ttsModelSelect = ttsPicker.el;
  const ttsBadges = el('div', { class: 'audio__badges' });
  const ttsWarmBtn = el('button', { type: 'button', class: 'btn btn--sm' }, ['Warm']);
  const ttsVoiceSelect = el('select', { class: 'input' });
  const ttsLangInput = el('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Auto (e.g. English)',
    autocorrect: 'off',
    spellcheck: false,
  });
  const ttsText = el('textarea', {
    class: 'input audio__textarea',
    rows: 4,
    value: DEFAULT_SAMPLE_TEXT,
  });
  const ttsInstructInput = el('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Warm, calm conversational delivery.',
  });
  const ttsInstructWrap = buildLabeledField('audio-tts-instruct', 'Speaking style (instruct)', ttsInstructInput);
  const ttsInstructNote = el('p', { class: 'muted small audio__note', hidden: true });

  const prosodyGrid = el('div', { class: 'audio__sliders' });
  const prosodyResetBtn = el('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Reset prosody']);
  const prosodyEndToggle = el('input', { type: 'checkbox', id: 'audio-prosody-end-toggle' });
  const prosodyEndGrid = el('div', { class: 'audio__sliders', hidden: true });
  const prosodyEndDetails = el('details', { class: 'audio__subdetails' }, [
    el('summary', {}, ['End-of-utterance trajectory (prosody_end)']),
    el('div', { class: 'audio__check-row' }, [
      prosodyEndToggle,
      el('label', { for: 'audio-prosody-end-toggle' }, ['Interpolate from start prosody to ending prosody']),
    ]),
    el('p', { class: 'muted small' }, ['Smoothly shifts vocal delivery across the utterance without breaking TalkerPrefixCache.']),
    prosodyEndGrid,
  ]);
  const prosodyFieldset = el('fieldset', { class: 'audio__fieldset', hidden: true }, [
    el('legend', {}, ['Continuous prosody steering']),
    el('div', { class: 'audio__fieldset-head' }, [
      el('span', { class: 'muted small' }, ['Post-prefix mid-layer steering (hits TalkerPrefixCache across moods).']),
      prosodyResetBtn,
    ]),
    prosodyGrid,
    prosodyEndDetails,
  ]);

  const ttsSpeakBtn = el('button', { type: 'button', class: 'btn btn--primary' }, ['Speak (stream PCM)']);
  const ttsStopBtn = el('button', { type: 'button', class: 'btn', hidden: true }, ['Stop']);
  const ttsWavBtn = el('button', { type: 'button', class: 'btn' }, ['Render WAV']);
  const ttsTelemetry = el('p', { class: 'audio__telemetry mono small', role: 'status', 'aria-live': 'polite' });
  const ttsAudioPlayer = el('audio', { controls: true, class: 'audio__player', hidden: true });
  const ttsDownloadLink = el('a', { class: 'btn btn--sm', hidden: true, download: 'heylook-speech.wav' }, ['Download WAV']);
  const ttsPlaybackRow = el('div', { class: 'audio__playback', hidden: true }, [ttsAudioPlayer, ttsDownloadLink]);

  ttsPane.append(
    el('div', { class: 'audio__row audio__row--align-end' }, [
      buildLabeledField('audio-tts-model', 'TTS model', ttsModelSelect),
      el('div', { class: 'audio__model-meta' }, [ttsBadges, ttsWarmBtn]),
    ]),
    el('div', { class: 'audio__row' }, [
      buildLabeledField('audio-tts-voice', 'Voice', ttsVoiceSelect),
      buildLabeledField('audio-tts-lang', 'Language (optional)', ttsLangInput),
    ]),
    buildLabeledField('audio-tts-text', 'Text to speak', ttsText),
    ttsInstructWrap,
    ttsInstructNote,
    prosodyFieldset,
    el('div', { class: 'audio__actions' }, [ttsSpeakBtn, ttsStopBtn, ttsWavBtn]),
    ttsTelemetry,
    ttsPlaybackRow,
    voicesSection.element,
  );

  const currentTtsRow = () => s.ttsModels.find((m) => m.id === ttsModelSelect.value) || null;

  function hasActiveProsody() {
    const anyStart = Object.values(s.prosodyValues).some((v) => Math.abs(Number(v)) > 1e-6);
    const anyEnd = prosodyEndToggle.checked
      && Object.values(s.prosodyEndValues).some((v) => Math.abs(Number(v)) > 1e-6);
    return anyStart || anyEnd;
  }

  function updateInstructNote() {
    const row = currentTtsRow();
    const audio = row?.engine?.audio ?? {};
    const isVD = audio.tts_model_type === 'voice_design';
    const showNote = Boolean(
      audio.supports_instruct
      && !isVD
      && ttsInstructInput.value.trim()
      && hasActiveProsody(),
    );
    ttsInstructNote.hidden = !showNote;
    if (showNote) {
      ttsInstructNote.textContent = 'Prosody steering is active — text instruct will be omitted on the wire so axes steer cleanly.';
    }
  }

  function buildProsodySliders(container, store, sliderMap, axes, minVal, maxVal, prefix) {
    container.replaceChildren();
    sliderMap.clear();
    for (const axis of axes) {
      if (!(axis in store)) store[axis] = 0;
      const id = `${prefix}-${axis}`;
      const readout = el('span', { class: 'mono small audio__slider-val' }, [fmtWeight(store[axis])]);
      const input = el('input', {
        type: 'range',
        class: 'audio-slider',
        id,
        min: String(minVal),
        max: String(maxVal),
        step: '0.05',
        value: String(store[axis]),
      });
      syncSliderVars(input, readout);
      input.addEventListener('input', () => {
        store[axis] = Number(input.value);
        syncSliderVars(input, readout);
        updateInstructNote();
      });
      sliderMap.set(axis, { input, readout });
      container.append(el('div', { class: 'audio__slider-row' }, [
        el('div', { class: 'audio__slider-head' }, [
          el('label', { for: id, class: 'audio__slider-name' }, [axis]),
          readout,
        ]),
        input,
      ]));
    }
  }

  function syncTtsUi() {
    const row = currentTtsRow();
    if (!row) return;
    const caps = new Set(row.capabilities ?? []);
    const audio = row.engine?.audio ?? {};
    const limits = audio.limits ?? {};

    // Badges
    ttsBadges.replaceChildren();
    if (audio.tts_model_type) ttsBadges.append(buildBadge(audio.tts_model_type));
    if (caps.has('tts_streaming') || audio.supports_streaming_pcm) ttsBadges.append(buildBadge('stream'));
    if (caps.has('voice_cloning') || audio.supports_ref_audio) ttsBadges.append(buildBadge('clone'));
    if (caps.has('tts_instruct') || audio.supports_instruct) ttsBadges.append(buildBadge('instruct'));
    if (caps.has('tts_prosody') || audio.supports_prosody) ttsBadges.append(buildBadge('prosody', true));

    // Voices dropdown with separate Built-in vs Registered optgroups
    const prevVoice = ttsVoiceSelect.value;
    ttsVoiceSelect.replaceChildren();
    const { builtin, registered } = listTtsVoices(row);
    if (builtin.length) {
      const grp = el('optgroup', { label: 'Built-in speakers' },
        builtin.map((v) => el('option', { value: v }, [v])));
      ttsVoiceSelect.append(grp);
    }
    if (registered.length) {
      const grp = el('optgroup', { label: 'Registered voices' },
        registered.map((v) => el('option', { value: v }, [v])));
      ttsVoiceSelect.append(grp);
    }
    if (!builtin.length && !registered.length) {
      ttsVoiceSelect.append(el('option', { value: 'default' }, ['default']));
    }
    if ([...ttsVoiceSelect.options].some((o) => o.value === prevVoice)) {
      ttsVoiceSelect.value = prevVoice;
    }

    // Limits
    if (limits.max_input_chars) ttsText.maxLength = Number(limits.max_input_chars);
    else ttsText.removeAttribute('maxlength');
    if (limits.max_instruct_chars) ttsInstructInput.maxLength = Number(limits.max_instruct_chars);
    else ttsInstructInput.removeAttribute('maxlength');

    // Instruct gate
    const hasInstruct = caps.has('tts_instruct') || Boolean(audio.supports_instruct);
    const isVD = audio.tts_model_type === 'voice_design';
    ttsInstructWrap.hidden = !hasInstruct;
    ttsInstructInput.required = isVD;
    const instructLabel = ttsInstructWrap.querySelector('label');
    if (instructLabel) {
      instructLabel.textContent = isVD ? 'Voice design instruct (required)' : 'Speaking style (instruct)';
    }

    // Prosody sliders gate (preserve user slider state across keepAlive / voice CRUD when axes unchanged)
    const axes = Array.isArray(audio.prosody_axes) ? audio.prosody_axes : [];
    const hasProsody = (caps.has('tts_prosody') || Boolean(audio.supports_prosody)) && axes.length > 0;
    prosodyFieldset.hidden = !hasProsody;
    if (hasProsody) {
      const minW = limits.prosody_weight_min ?? -2.0;
      const maxW = limits.prosody_weight_max ?? 2.0;
      const sig = JSON.stringify([row.id, axes, minW, maxW]);
      if (s.prosodySig !== sig) {
        s.prosodySig = sig;
        s.prosodyValues = {};
        s.prosodyEndValues = {};
        prosodyEndToggle.checked = false;
        prosodyEndGrid.hidden = true;
        buildProsodySliders(prosodyGrid, s.prosodyValues, s.prosodySliders, axes, minW, maxW, 'audio-prosody');
        buildProsodySliders(prosodyEndGrid, s.prosodyEndValues, s.prosodyEndSliders, axes, minW, maxW, 'audio-prosody-end');
      }
    } else {
      s.prosodySig = '';
    }

    // Streaming button gate
    const canStream = caps.has('tts_streaming') || Boolean(audio.supports_streaming_pcm);
    ttsSpeakBtn.hidden = !canStream;

    // Named voices manager gate
    voicesSection.syncVisibility(row);

    updateInstructNote();
  }

  ttsModelSelect.addEventListener('change', () => syncTtsUi());
  ttsInstructInput.addEventListener('input', () => updateInstructNote());
  prosodyEndToggle.addEventListener('change', () => {
    prosodyEndGrid.hidden = !prosodyEndToggle.checked;
    updateInstructNote();
  });
  prosodyResetBtn.addEventListener('click', () => {
    for (const [axis, pair] of s.prosodySliders) {
      s.prosodyValues[axis] = 0;
      pair.input.value = '0';
      syncSliderVars(pair.input, pair.readout);
    }
    for (const [axis, pair] of s.prosodyEndSliders) {
      s.prosodyEndValues[axis] = 0;
      pair.input.value = '0';
      syncSliderVars(pair.input, pair.readout);
    }
    prosodyEndToggle.checked = false;
    prosodyEndGrid.hidden = true;
    updateInstructNote();
  });

  ttsWarmBtn.addEventListener('click', async () => {
    const row = currentTtsRow();
    if (!row) return;
    ttsWarmBtn.disabled = true;
    setStatus(ttsTelemetry, `Warming ${row.id} on isolated worker…`);
    try {
      const started = performance.now();
      await api.adminLoadModel(row.id, true, { signal: ctx.signal });
      if (!ctx.alive) return;
      setStatus(ttsTelemetry, `Warmed ${row.id} in ${Math.round(performance.now() - started)} ms (LLM untouched).`);
    } catch (err) {
      if (ctx.alive) setStatus(ttsTelemetry, `Warm failed: ${err.message}`, true);
    } finally {
      if (ctx.alive) ttsWarmBtn.disabled = false;
    }
  });

  function buildCurrentSpeechPayload({ stream, responseFormat }) {
    const row = currentTtsRow();
    if (!row) throw new Error('No TTS model selected.');
    const text = ttsText.value.trim();
    if (!text) throw new Error('Enter text to speak.');
    const audio = row.engine?.audio ?? {};
    if (audio.tts_model_type === 'voice_design' && !ttsInstructInput.value.trim()) {
      ttsInstructInput.focus();
      throw new Error('VoiceDesign models require a speaking style (instruct).');
    }
    return buildSpeechPayload({
      model: row.id,
      modelRow: row,
      input: text,
      voice: ttsVoiceSelect.value || 'default',
      instruct: !ttsInstructWrap.hidden ? ttsInstructInput.value : null,
      prosody: !prosodyFieldset.hidden ? s.prosodyValues : null,
      prosodyEnd: (!prosodyFieldset.hidden && prosodyEndToggle.checked) ? s.prosodyEndValues : undefined,
      responseFormat,
      stream,
      language: ttsLangInput.value,
    });
  }

  function fmtTtsMeta({ firstChunkMs, elapsedMs, durationS, sampleRate, voiceCache }) {
    const parts = [];
    if (firstChunkMs != null) parts.push(`TTFA ${Math.round(firstChunkMs)} ms`);
    else if (elapsedMs != null) parts.push(`${Math.round(elapsedMs)} ms`);
    if (durationS != null && durationS > 0) parts.push(`${durationS.toFixed(2)}s audio`);
    if (sampleRate) parts.push(`${Math.round(sampleRate / 1000)} kHz`);
    if (voiceCache) parts.push(`cache: ${voiceCache}`);
    return parts.join(' · ');
  }

  const paintTtsProgress = ctx.throttleTime((info) => {
    if (ctx.alive) setStatus(ttsTelemetry, `Playing · ${fmtTtsMeta(info)}`);
  }, 250);

  ttsSpeakBtn.addEventListener('click', async () => {
    s.player.unlock();
    let payload;
    try {
      payload = buildCurrentSpeechPayload({ stream: true, responseFormat: 'pcm' });
    } catch (err) {
      setStatus(ttsTelemetry, err.message, true);
      return;
    }
    ttsSpeakBtn.disabled = true;
    ttsWavBtn.disabled = true;
    ttsStopBtn.hidden = false;
    s.busyCount = Math.max(0, (s.busyCount ?? 0) + 1);
    ctx.shell.setBusy(s.busyCount > 0, 'audio');
    setStatus(ttsTelemetry, 'Streaming speech…');
    try {
      const res = await s.player.speak({
        payload,
        signal: ctx.signal,
        onFirstChunk: (info) => {
          if (ctx.alive) setStatus(ttsTelemetry, `Playing · ${fmtTtsMeta(info)}`);
        },
        onProgress: (info) => {
          if (ctx.alive) paintTtsProgress(info);
        },
      });
      paintTtsProgress.cancel();
      if (!ctx.alive) return;
      setStatus(ttsTelemetry, res.aborted ? 'Stopped.' : `Done · ${fmtTtsMeta(res)}`);
    } catch (err) {
      paintTtsProgress.cancel();
      if (ctx.alive && err.name !== 'AbortError') {
        setStatus(ttsTelemetry, `Speech failed: ${err.message}`, true);
      }
    } finally {
      paintTtsProgress.cancel();
      s.busyCount = Math.max(0, (s.busyCount ?? 0) - 1);
      ctx.shell.setBusy(s.busyCount > 0, 'audio');
      if (ctx.alive) {
        ttsSpeakBtn.disabled = false;
        ttsWavBtn.disabled = false;
        ttsStopBtn.hidden = true;
      }
    }
  });

  function stopPlayback() {
    s.player.stop({ sendCancel: true });
    s.wavAbort?.abort();
    if (s.wavReqId) cancelAudioRequest(s.wavReqId);
    setStatus(ttsTelemetry, 'Stopped.');
  }

  ttsStopBtn.addEventListener('click', stopPlayback);

  ttsWavBtn.addEventListener('click', async () => {
    let payload;
    try {
      payload = buildCurrentSpeechPayload({ stream: false, responseFormat: 'wav' });
    } catch (err) {
      setStatus(ttsTelemetry, err.message, true);
      return;
    }
    s.player.stop({ sendCancel: true });
    ttsSpeakBtn.disabled = true;
    ttsWavBtn.disabled = true;
    ttsStopBtn.hidden = false;
    const ac = ctx.linkedController();
    const reqId = requestId();
    s.wavAbort = ac;
    s.wavReqId = reqId;
    s.busyCount = Math.max(0, (s.busyCount ?? 0) + 1);
    ctx.shell.setBusy(s.busyCount > 0, 'audio');
    setStatus(ttsTelemetry, 'Rendering WAV…');
    try {
      const res = await synthesizeWav({ payload, signal: ac.signal, reqId });
      if (!ctx.alive) return;
      revokeWavUrl();
      s.wavUrl = URL.createObjectURL(res.blob);
      ttsAudioPlayer.src = s.wavUrl;
      ttsAudioPlayer.hidden = false;
      ttsDownloadLink.href = s.wavUrl;
      ttsDownloadLink.download = `${payload.voice || 'speech'}.wav`;
      ttsDownloadLink.hidden = false;
      ttsPlaybackRow.hidden = false;
      setStatus(ttsTelemetry, `WAV ready · ${fmtTtsMeta(res)}`);
    } catch (err) {
      if (ctx.alive && err.name !== 'AbortError') {
        setStatus(ttsTelemetry, `WAV failed: ${err.message}`, true);
      }
    } finally {
      s.busyCount = Math.max(0, (s.busyCount ?? 0) - 1);
      ctx.shell.setBusy(s.busyCount > 0, 'audio');
      ac.abort();
      if (s.wavAbort === ac) { s.wavAbort = null; s.wavReqId = null; }
      if (ctx.alive) {
        ttsSpeakBtn.disabled = false;
        ttsWavBtn.disabled = false;
        ttsStopBtn.hidden = true;
      }
    }
  });

  function applyModels(allModels, { preserveSelection = false } = {}) {
    const prev = ttsModelSelect.value;
    ttsPicker.setModels(allModels, { preferValue: preserveSelection ? prev : '', allowPickInitial: true });
    if (s.ttsModels.length) syncTtsUi();
    return prev;
  }

  function selectVoiceIfPresent(name) {
    if ([...ttsVoiceSelect.options].some((o) => o.value === name)) {
      ttsVoiceSelect.value = name;
    }
  }

  function pauseAndSuspend() {
    try { ttsAudioPlayer.pause(); } catch { /* ignore */ }
    if (!s.player.isPlaying()) s.player.suspend();
  }

  function suspendIfIdle() {
    if (!s.player.isPlaying()) s.player.suspend();
  }

  function dispose() {
    s.player?.dispose?.();
    s.wavAbort?.abort();
    if (s.wavReqId) cancelAudioRequest(s.wavReqId);
    revokeWavUrl();
  }

  return {
    element: ttsPane,
    getSelectedId: () => ttsModelSelect.value,
    getCurrentRow: currentTtsRow,
    selectVoiceIfPresent,
    applyModels,
    stopPlayback,
    revokeWavUrl,
    pauseAndSuspend,
    suspendIfIdle,
    dispose,
  };
}
