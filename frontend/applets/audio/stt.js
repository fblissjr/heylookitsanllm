// Speech-to-Text pane inside the Audio Playground (#/audio): ANE-preferring
// model picker, mic recorder, WAV upload, cancellation, and copyable transcript.

import { createModelPicker } from '../../core/ui/model-picker.js';
import { createEl as el, setStatus } from '../../js/utils.js';
import { api, requestId } from '../../js/api.js';
import {
  isSttModel,
  isAneAudio,
  pickBestSttModel,
  cancelAudioRequest,
  transcribeWav,
  micSupported,
  startMicRecorder,
} from '../../js/audio-client.js';

export function createSttPane(ctx) {
  const s = ctx.state;
  const { buildLabeledField, buildBadge } = ctx.audio;

  s.recorder = null;
  s.recTimer = null;
  s.sttReqId = null;
  s.sttAbort = null;

  const sttPane = el('section', { class: 'audio__pane', hidden: true, 'aria-label': 'Speech-to-Text' });

  const sttPicker = createModelPicker({
    attrs: { class: 'input' },
    filter: isSttModel,
    formatOption: (m) => (isAneAudio(m) ? `${m.id} (ANE)` : m.id),
    pickInitial: (rows) => pickBestSttModel(rows),
    signal: ctx.signal,
    autoSubscribe: false,
  });
  const sttModelSelect = sttPicker.el;
  const sttBadges = el('div', { class: 'audio__badges' });
  const sttWarmBtn = el('button', { type: 'button', class: 'btn btn--sm' }, ['Warm']);
  const sttLangInput = el('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Auto (e.g. en)',
    autocorrect: 'off',
    autocapitalize: 'none',
    spellcheck: false,
  });
  const sttRecBtn = el('button', {
    type: 'button',
    class: 'btn btn--primary',
    'aria-pressed': 'false',
  }, ['Record mic']);
  const sttFileInput = el('input', {
    type: 'file',
    accept: '.wav,audio/wav',
    hidden: true,
    id: 'audio-stt-file',
  });
  const sttUploadBtn = el('button', { type: 'button', class: 'btn' }, ['Upload WAV…']);
  const sttCancelBtn = el('button', { type: 'button', class: 'btn', hidden: true }, ['Cancel']);
  const sttTranscript = el('textarea', {
    class: 'input audio__textarea',
    rows: 5,
    readOnly: true,
    placeholder: 'Transcribed text will appear here.',
  });
  const sttCopyBtn = el('button', { type: 'button', class: 'btn btn--sm', disabled: true }, ['Copy transcript']);
  const sttTelemetry = el('p', { class: 'audio__telemetry mono small', role: 'status', 'aria-live': 'polite' });

  sttPane.append(
    el('div', { class: 'audio__row audio__row--align-end' }, [
      buildLabeledField('audio-stt-model', 'STT model', sttModelSelect),
      el('div', { class: 'audio__model-meta' }, [sttBadges, sttWarmBtn]),
    ]),
    el('div', { class: 'audio__row audio__row--align-end' }, [
      buildLabeledField('audio-stt-lang', 'Language hint (optional)', sttLangInput),
      el('div', { class: 'audio__actions' }, [sttRecBtn, sttUploadBtn, sttFileInput, sttCancelBtn]),
    ]),
    buildLabeledField('audio-stt-output', 'Transcript', sttTranscript),
    el('div', { class: 'audio__actions' }, [sttCopyBtn, sttTelemetry]),
  );

  const currentSttRow = () => s.sttModels.find((m) => m.id === sttModelSelect.value) || null;

  function syncSttUi() {
    const row = currentSttRow();
    if (!row) return;
    const audio = row.engine?.audio ?? {};
    sttBadges.replaceChildren();
    if (isAneAudio(row)) sttBadges.append(buildBadge('ANE', true));
    else sttBadges.append(buildBadge('MLX'));
    if (audio.architecture) sttBadges.append(buildBadge(audio.architecture));
    if (audio.sample_rate) sttBadges.append(buildBadge(`${Math.round(audio.sample_rate / 1000)} kHz`));
  }

  sttModelSelect.addEventListener('change', () => syncSttUi());

  sttWarmBtn.addEventListener('click', async () => {
    const row = currentSttRow();
    if (!row) return;
    sttWarmBtn.disabled = true;
    setStatus(sttTelemetry, `Warming ${row.id}…`);
    try {
      const started = performance.now();
      await api.adminLoadModel(row.id, true, { signal: ctx.signal });
      if (!ctx.alive) return;
      setStatus(sttTelemetry, `Warmed ${row.id} in ${Math.round(performance.now() - started)} ms.`);
    } catch (err) {
      if (ctx.alive) setStatus(sttTelemetry, `Warm failed: ${err.message}`, true);
    } finally {
      if (ctx.alive) sttWarmBtn.disabled = false;
    }
  });

  async function runTranscription(blob, filename = 'recording.wav') {
    const row = currentSttRow();
    if (!row) return;
    const ac = ctx.linkedController();
    const reqId = requestId();
    s.sttAbort = ac;
    s.sttReqId = reqId;
    sttRecBtn.disabled = true;
    sttUploadBtn.disabled = true;
    sttCancelBtn.hidden = false;
    s.busyCount = Math.max(0, (s.busyCount ?? 0) + 1);
    ctx.shell.setBusy(s.busyCount > 0, 'audio');
    setStatus(sttTelemetry, `Transcribing with ${row.id}…`);
    try {
      const res = await transcribeWav({
        model: row.id,
        wavBlob: blob,
        filename,
        language: sttLangInput.value,
        signal: ac.signal,
        reqId,
      });
      if (!ctx.alive) return;
      sttTranscript.value = res.text || '';
      sttCopyBtn.disabled = !sttTranscript.value;
      const parts = [];
      if (res.duration_s != null) parts.push(`${Number(res.duration_s).toFixed(2)}s audio`);
      if (res.performance?.latency_ms != null) parts.push(`${Math.round(res.performance.latency_ms)} ms`);
      if (res.performance?.rtf != null) parts.push(`RTF ${Number(res.performance.rtf).toFixed(3)}`);
      if (res.language) parts.push(`lang: ${res.language}`);
      setStatus(sttTelemetry, parts.join(' · ') || 'Done.');
    } catch (err) {
      if (ctx.alive && err.name !== 'AbortError') {
        setStatus(sttTelemetry, `Transcription failed: ${err.message}`, true);
      }
    } finally {
      s.busyCount = Math.max(0, (s.busyCount ?? 0) - 1);
      ctx.shell.setBusy(s.busyCount > 0, 'audio');
      ac.abort();
      if (s.sttAbort === ac) { s.sttAbort = null; s.sttReqId = null; }
      if (ctx.alive) {
        sttRecBtn.disabled = !micSupported();
        sttUploadBtn.disabled = false;
        sttCancelBtn.hidden = true;
      }
    }
  }

  const stopSttRec = async (capped = false) => {
    if (!s.recorder || s.sttRecStopping) return;
    s.sttRecStopping = true;
    sttRecBtn.disabled = true;
    clearInterval(s.recTimer);
    s.recTimer = null;
    const rec = s.recorder;
    s.recorder = null;
    sttRecBtn.setAttribute('aria-pressed', 'false');
    sttRecBtn.classList.remove('btn--recording');
    sttRecBtn.textContent = 'Record mic';
    let out;
    try {
      out = await rec.stop();
    } catch (err) {
      if (ctx.alive) setStatus(sttTelemetry, `Recording failed: ${err.message}`, true);
      return;
    } finally {
      s.sttRecStopping = false;
      if (ctx.alive) sttRecBtn.disabled = !micSupported();
    }
    if (!ctx.alive || ctx.active === false) return;
    if (capped) setStatus(sttTelemetry, 'Max recording length reached — transcribing…');
    await runTranscription(out.blob, 'mic-recording.wav');
  };

  sttRecBtn.addEventListener('click', async () => {
    if (s.sttRecStarting || s.sttRecStopping) return;
    if (s.recorder) {
      await stopSttRec(false);
      return;
    }
    s.sttRecStarting = true;
    sttRecBtn.disabled = true;
    try {
      const rec = await startMicRecorder({
        targetSampleRate: 16000,
        onMaxDuration: () => { stopSttRec(true); },
      });
      // Suspended (keepAlive) or tab hidden while the permission prompt was up.
      if (!rec || !ctx.alive || !ctx.active || document.visibilityState === 'hidden') {
        await rec?.cancel?.();
        return;
      }
      s.recorder = rec;
      sttRecBtn.setAttribute('aria-pressed', 'true');
      sttRecBtn.classList.add('btn--recording');
      sttRecBtn.textContent = 'Stop & transcribe';
      setStatus(sttTelemetry, 'Recording 0.0s…');
      s.recTimer = setInterval(() => {
        if (ctx.alive && ctx.active && s.recorder) {
          sttRecBtn.textContent = `Stop (${s.recorder.elapsedSeconds().toFixed(0)}s)`;
        }
      }, 500);
    } catch (err) {
      if (ctx.alive) setStatus(sttTelemetry, err.message, true);
    } finally {
      s.sttRecStarting = false;
      if (ctx.alive) sttRecBtn.disabled = !micSupported();
    }
  });

  sttUploadBtn.addEventListener('click', () => sttFileInput.click());
  sttFileInput.addEventListener('change', async () => {
    const file = sttFileInput.files?.[0];
    sttFileInput.value = '';
    if (!file) return;
    await runTranscription(file, file.name);
  });

  sttCancelBtn.addEventListener('click', () => {
    s.sttAbort?.abort();
    if (s.sttReqId) cancelAudioRequest(s.sttReqId);
    setStatus(sttTelemetry, 'Cancelled.');
  });

  let sttCopyTimer = null;
  ctx.onTeardown(() => {
    clearTimeout(sttCopyTimer);
    sttCopyTimer = null;
  });
  sttCopyBtn.addEventListener('click', async () => {
    if (!sttTranscript.value) return;
    try {
      await navigator.clipboard.writeText(sttTranscript.value);
      if (!ctx.alive) return;
      sttCopyBtn.textContent = 'Copied';
      clearTimeout(sttCopyTimer);
      sttCopyTimer = setTimeout(() => {
        sttCopyTimer = null;
        if (ctx.alive) sttCopyBtn.textContent = 'Copy transcript';
      }, 1500);
    } catch (err) {
      if (ctx.alive) setStatus(sttTelemetry, `Copy failed: ${err.message}`, true);
    }
  });

  function applyModels(allModels, { preserveSelection = false } = {}) {
    const prev = sttModelSelect.value;
    sttPicker.setModels(allModels, { preferValue: preserveSelection ? prev : '', allowPickInitial: true });
    if (s.sttModels.length) syncSttUi();
    return prev;
  }

  function cancelRecorder() {
    if (s.recTimer) {
      clearInterval(s.recTimer);
      s.recTimer = null;
    }
    if (s.recorder) {
      const rec = s.recorder;
      s.recorder = null;
      rec.cancel?.();
      sttRecBtn.setAttribute('aria-pressed', 'false');
      sttRecBtn.classList.remove('btn--recording');
      sttRecBtn.textContent = 'Record mic';
    }
  }

  function abortTranscription() {
    s.sttAbort?.abort();
    if (s.sttReqId) cancelAudioRequest(s.sttReqId);
  }

  function disableMicIfUnsupported() {
    if (!micSupported()) {
      sttRecBtn.disabled = true;
      sttRecBtn.title = 'Microphone requires HTTPS or localhost';
    }
  }

  return {
    element: sttPane,
    getSelectedId: () => sttModelSelect.value,
    applyModels,
    cancelRecorder,
    abortTranscription,
    disableMicIfUnsupported,
  };
}
