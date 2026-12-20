// Named voices manager (<details>) inside the Audio Playground TTS pane.

import { createEl as el, armedConfirm, setStatus, formatBytes } from '../../js/utils.js';
import {
  listTtsVoices,
  registerNamedVoice,
  deleteNamedVoice,
  micSupported,
  startMicRecorder,
} from '../../js/audio-client.js';

export const VOICE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;

export function fmtRelativeTime(iso) {
  if (!iso) return 'never used';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return 'used';
  const diffS = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffS < 60) return 'used just now';
  if (diffS < 3600) return `used ${Math.floor(diffS / 60)}m ago`;
  if (diffS < 86400) return `used ${Math.floor(diffS / 3600)}h ago`;
  return `used ${Math.floor(diffS / 86400)}d ago`;
}

export function createVoicesSection(ctx) {
  const s = ctx.state;
  const { buildLabeledField, buildBadge } = ctx.audio;

  const voicesList = el('ul', { class: 'audio__voice-list' });
  const voiceNameInput = el('input', {
    type: 'text',
    class: 'input',
    placeholder: 'narrator-warm',
    autocorrect: 'off',
    autocapitalize: 'none',
    spellcheck: false,
    maxlength: 64,
  });
  const voiceRefTextInput = el('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Optional transcript of the reference clip',
  });
  const voiceFileInput = el('input', {
    type: 'file',
    accept: '.wav,audio/wav',
    class: 'input',
  });
  const voiceRecBtn = el('button', {
    type: 'button',
    class: 'btn btn--sm',
    'aria-pressed': 'false',
  }, ['Record 5–10s sample']);
  const voiceRecInfo = el('span', { class: 'muted small' });
  const voiceRegisterBtn = el('button', { type: 'submit', class: 'btn btn--sm btn--primary' }, ['Register voice']);
  const voiceFormStatus = el('p', { class: 'muted small', role: 'status', 'aria-live': 'polite' });
  const voiceForm = el('form', { class: 'audio__voice-form' }, [
    el('div', { class: 'audio__row' }, [
      buildLabeledField('audio-voice-name', 'Voice name', voiceNameInput, {
        hint: 'Letters, numbers, ., _, - (must not match a built-in speaker).',
      }),
      buildLabeledField('audio-voice-ref-text', 'Reference text (optional)', voiceRefTextInput),
    ]),
    el('div', { class: 'audio__row audio__row--align-end' }, [
      buildLabeledField('audio-voice-file', 'Reference WAV file', voiceFileInput),
      el('div', { class: 'audio__actions' }, [voiceRecBtn, voiceRecInfo, voiceRegisterBtn]),
    ]),
    voiceFormStatus,
  ]);
  const voicesDetails = el('details', { class: 'audio__voices', hidden: true }, [
    el('summary', {}, ['Named voices (voice cloning)']),
    voicesList,
    voiceForm,
  ]);

  function renderVoicesList(row) {
    voicesList.replaceChildren();
    const { registered } = listTtsVoices(row);
    const managedByLower = new Map(
      (s.managedVoices ?? []).map((v) => [String(v.name || '').toLowerCase(), v]),
    );
    const names = registered.length
      ? registered
      : (s.managedVoices ?? []).map((v) => v.name);
    if (!names.length) {
      voicesList.append(el('li', { class: 'muted small' }, ['No registered voices yet.']));
      return;
    }
    for (const name of names) {
      const meta = managedByLower.get(name.toLowerCase()) || null;
      const delBtn = armedConfirm(
        el('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Delete']),
        async () => {
          try {
            setStatus(voiceFormStatus, `Deleting voice "${name}"…`);
            await deleteNamedVoice({ name, signal: ctx.signal });
            if (!ctx.alive) return;
            ctx.audio.markVoicesStale();
            await ctx.audio.refreshModels({ preserveSelection: true, force: true });
            if (ctx.alive) setStatus(voiceFormStatus, `Deleted voice "${name}".`);
          } catch (err) {
            if (ctx.alive) setStatus(voiceFormStatus, err.message, true);
          }
        },
      );
      const infoKids = [el('span', { class: 'mono' }, [name])];
      if (meta) {
        if (meta.owner_app) infoKids.push(buildBadge(meta.owner_app));
        const details = [];
        if (meta.duration_s != null) details.push(`${Number(meta.duration_s).toFixed(1)}s`);
        if (meta.bytes != null) details.push(formatBytes(meta.bytes));
        details.push(fmtRelativeTime(meta.last_used_at));
        infoKids.push(el('span', { class: 'muted small audio__voice-meta' }, [details.join(' · ')]));
      }
      voicesList.append(el('li', { class: 'audio__voice-item' }, [
        el('div', { class: 'audio__voice-info' }, infoKids),
        delBtn,
      ]));
    }
  }

  const stopVoiceRec = async (capped = false) => {
    if (!s.voiceRecorder || s.voiceRecStopping) return;
    s.voiceRecStopping = true;
    voiceRecBtn.disabled = true;
    clearInterval(s.voiceRecTimer);
    s.voiceRecTimer = null;
    const rec = s.voiceRecorder;
    s.voiceRecorder = null;
    voiceRecBtn.setAttribute('aria-pressed', 'false');
    voiceRecBtn.classList.remove('btn--recording');
    voiceRecBtn.textContent = 'Record 5–10s sample';
    try {
      const out = await rec.stop();
      if (!ctx.alive || !ctx.active) return;
      s.recordedVoiceBlob = new File([out.blob], 'mic-sample.wav', { type: 'audio/wav' });
      if (voiceFileInput) voiceFileInput.value = '';
      voiceRecInfo.textContent = capped
        ? `Max length reached — recorded ${out.durationS.toFixed(1)}s WAV`
        : `Recorded ${out.durationS.toFixed(1)}s WAV`;
    } catch (err) {
      if (ctx.alive) setStatus(voiceFormStatus, `Recording failed: ${err.message}`, true);
    } finally {
      s.voiceRecStopping = false;
      if (ctx.alive) voiceRecBtn.disabled = !micSupported();
    }
  };

  voiceRecBtn.addEventListener('click', async () => {
    if (s.voiceRecStarting || s.voiceRecStopping) return;
    if (s.voiceRecorder) {
      await stopVoiceRec(false);
      return;
    }
    s.voiceRecStarting = true;
    voiceRecBtn.disabled = true;
    try {
      s.recordedVoiceBlob = null;
      const rec = await startMicRecorder({
        targetSampleRate: 16000,
        onMaxDuration: () => { stopVoiceRec(true); },
      });
      // Suspended (keepAlive) or tab hidden while the permission prompt was up.
      if (!rec || !ctx.alive || !ctx.active || document.visibilityState === 'hidden') {
        await rec?.cancel?.();
        return;
      }
      s.voiceRecorder = rec;
      voiceRecBtn.setAttribute('aria-pressed', 'true');
      voiceRecBtn.classList.add('btn--recording');
      voiceRecBtn.textContent = 'Stop recording';
      voiceRecInfo.textContent = '0.0s…';
      s.voiceRecTimer = setInterval(() => {
        if (ctx.alive && ctx.active && s.voiceRecorder) {
          voiceRecInfo.textContent = `${s.voiceRecorder.elapsedSeconds().toFixed(1)}s…`;
        }
      }, 500);
    } catch (err) {
      if (ctx.alive) setStatus(voiceFormStatus, err.message, true);
    } finally {
      s.voiceRecStarting = false;
      if (ctx.alive) voiceRecBtn.disabled = !micSupported();
    }
  });

  voiceForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const row = ctx.audio.currentTtsRow();
    if (!row) return;
    const name = voiceNameInput.value.trim();
    if (!VOICE_NAME_RE.test(name) || name.includes('..')) {
      voiceNameInput.setAttribute('aria-invalid', 'true');
      voiceNameInput.focus();
      setStatus(voiceFormStatus, 'Voice name must start with a letter/digit and use only A-Z, 0-9, ., _, -.', true);
      return;
    }
    const { builtin } = listTtsVoices(row);
    if (builtin.some((b) => b.toLowerCase() === name.toLowerCase())) {
      voiceNameInput.setAttribute('aria-invalid', 'true');
      voiceNameInput.focus();
      setStatus(voiceFormStatus, `"${name}" is a built-in speaker name; choose a distinct name.`, true);
      return;
    }
    voiceNameInput.removeAttribute('aria-invalid');
    const file = voiceFileInput.files?.[0] || s.recordedVoiceBlob;
    if (!file) {
      setStatus(voiceFormStatus, 'Choose a .wav file or record a mic sample first.', true);
      return;
    }
    voiceRegisterBtn.disabled = true;
    setStatus(voiceFormStatus, `Registering voice "${name}"…`);
    try {
      const res = await registerNamedVoice({
        model: row.id,
        name,
        file,
        refText: voiceRefTextInput.value,
        overwrite: true,
        ownerApp: 'audio-playground',
        signal: ctx.signal,
      });
      if (!ctx.alive) return;
      voiceNameInput.value = '';
      voiceRefTextInput.value = '';
      voiceFileInput.value = '';
      s.recordedVoiceBlob = null;
      voiceRecInfo.textContent = '';
      ctx.audio.markVoicesStale();
      await ctx.audio.refreshModels({ preserveSelection: true, force: true });
      if (!ctx.alive) return;
      ctx.audio.selectTtsVoice(name);
      const rmsPart = res.acoustics?.rms_db != null
        ? `, RMS ${Number(res.acoustics.rms_db).toFixed(1)} dB`
        : '';
      setStatus(
        voiceFormStatus,
        `Registered "${res.name}" (${Number(res.duration_s || 0).toFixed(1)}s, ${Math.round((res.sample_rate || 24000) / 1000)} kHz${rmsPart}).`,
      );
    } catch (err) {
      if (ctx.alive) setStatus(voiceFormStatus, `Register failed: ${err.message}`, true);
    } finally {
      if (ctx.alive) voiceRegisterBtn.disabled = false;
    }
  });
  voiceNameInput.addEventListener('input', () => voiceNameInput.removeAttribute('aria-invalid'));

  function syncVisibility(ttsModelRow) {
    const caps = new Set(ttsModelRow?.capabilities ?? []);
    const audio = ttsModelRow?.engine?.audio ?? {};
    const canClone = caps.has('voice_cloning') || Boolean(audio.supports_ref_audio);
    voicesDetails.hidden = !canClone;
    if (canClone && ttsModelRow) renderVoicesList(ttsModelRow);
  }

  function cancelRecorder() {
    if (s.voiceRecTimer) {
      clearInterval(s.voiceRecTimer);
      s.voiceRecTimer = null;
    }
    if (s.voiceRecorder) {
      const rec = s.voiceRecorder;
      s.voiceRecorder = null;
      rec.cancel?.();
      voiceRecBtn.setAttribute('aria-pressed', 'false');
      voiceRecBtn.classList.remove('btn--recording');
      voiceRecBtn.textContent = 'Record 5–10s sample';
    }
  }

  function disableMicIfUnsupported() {
    if (!micSupported()) {
      voiceRecBtn.disabled = true;
      voiceRecBtn.title = 'Microphone requires HTTPS or localhost';
    }
  }

  function markStale() {
    ctx.audio.markVoicesStale();
  }

  async function loadIfOpen() {
    if (!voicesDetails.open) return;
    await ctx.audio.refreshModels({ preserveSelection: true, force: false });
  }

  return {
    element: voicesDetails,
    syncVisibility,
    cancelRecorder,
    disableMicIfUnsupported,
    markStale,
    loadIfOpen,
  };
}
