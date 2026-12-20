// Audio Playground (#/audio): isolated non-evicting STT (MLX + CoreAI ANE),
// streaming PCM16 / WAV TTS with continuous prosody & trajectory steering, and
// server-side named voice management.

import { createApplet } from '../../core/applet.js';
import { createModelPicker } from '../../core/ui/model-picker.js';
import { createEl as el, armedConfirm, setStatus, formatBytes } from '../../js/utils.js';
import { api, requestId } from '../../js/api.js';
import {
  isSttModel,
  isTtsModel,
  isAneAudio,
  pickBestSttModel,
  pickBestTtsModel,
  listTtsVoices,
  buildSpeechPayload,
  cancelAudioRequest,
  transcribeWav,
  listNamedVoices,
  registerNamedVoice,
  deleteNamedVoice,
  synthesizeWav,
  micSupported,
  startMicRecorder,
  createPcmStreamPlayer,
} from '../../js/audio-client.js';

const DEFAULT_SAMPLE_TEXT = 'Hello from heylook. The morning light is calm and clear across the studio.';
const VOICE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;

function fmtWeight(v) {
  const n = Number(v) || 0;
  if (Math.abs(n) < 1e-6) return '0.00';
  return `${n > 0 ? '+' : '−'}${Math.abs(n).toFixed(2)}`;
}

function syncSliderVars(input, readout) {
  input.style.setProperty('--attr-min', input.min || '-2');
  input.style.setProperty('--attr-max', input.max || '2');
  input.style.setProperty('--control-value', input.value);
  const formatted = fmtWeight(input.value);
  input.setAttribute('aria-valuetext', formatted);
  if (readout) readout.textContent = formatted;
}

function buildLabeledField(id, labelText, control, { hint = null, cls = 'audio__field' } = {}) {
  control.id = id;
  const kids = [el('label', { for: id, class: 'audio__label' }, [labelText])];
  if (hint) {
    const hintId = `${id}-hint`;
    control.setAttribute('aria-describedby', hintId);
    kids.push(el('span', { id: hintId, class: 'muted small' }, [hint]));
  }
  kids.push(control);
  return el('div', { class: cls }, kids);
}

function buildBadge(text, accent = false) {
  return el('span', { class: `audio__badge${accent ? ' audio__badge--accent' : ''}` }, [text]);
}

function fmtRelativeTime(iso) {
  if (!iso) return 'never used';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return 'used';
  const diffS = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffS < 60) return 'used just now';
  if (diffS < 3600) return `used ${Math.floor(diffS / 60)}m ago`;
  if (diffS < 86400) return `used ${Math.floor(diffS / 3600)}h ago`;
  return `used ${Math.floor(diffS / 86400)}d ago`;
}

export default createApplet({
  async setup(ctx) {
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));

    const s = ctx.state;
    s.sttModels = [];
    s.ttsModels = [];
    s.managedVoices = null;
    s.mode = 'tts';
    s.player = createPcmStreamPlayer();
    s.recorder = null;
    s.recTimer = null;
    s.voiceRecorder = null;
    s.voiceRecTimer = null;
    s.recordedVoiceBlob = null;
    s.sttReqId = null;
    s.sttAbort = null;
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

    ctx.onTeardown(() => {
      ctx.shell.setBusy(false);
      s.player?.dispose?.();
      cancelActiveRecorders();
      s.sttAbort?.abort();
      if (s.sttReqId) cancelAudioRequest(s.sttReqId);
      s.wavAbort?.abort();
      if (s.wavReqId) cancelAudioRequest(s.wavReqId);
      revokeWavUrl();
    });

    // ---- Top shell & mode switcher -----------------------------------------

    const pageStatus = el('p', { class: 'audio__status', role: 'status', 'aria-live': 'polite' }, ['Loading audio models…']);
    const tabTts = el('button', { type: 'button', class: 'btn btn--sm audio__tab', 'aria-pressed': 'true' }, ['Text-to-Speech']);
    const tabStt = el('button', { type: 'button', class: 'btn btn--sm audio__tab', 'aria-pressed': 'false' }, ['Speech-to-Text']);
    const modeBar = el('div', { class: 'audio__modes', role: 'group', 'aria-label': 'Audio tools' }, [tabTts, tabStt]);
    const emptyBox = el('div', { class: 'audio__empty', hidden: true });

    const ttsPane = el('section', { class: 'audio__pane', hidden: true, 'aria-label': 'Text-to-Speech' });
    const sttPane = el('section', { class: 'audio__pane', hidden: true, 'aria-label': 'Speech-to-Text' });

    function setMode(mode) {
      s.mode = mode;
      tabTts.setAttribute('aria-pressed', String(mode === 'tts'));
      tabStt.setAttribute('aria-pressed', String(mode === 'stt'));
      ttsPane.hidden = mode !== 'tts' || !s.ttsModels.length;
      sttPane.hidden = mode !== 'stt' || !s.sttModels.length;
    }
    tabTts.addEventListener('click', () => setMode('tts'));
    tabStt.addEventListener('click', () => setMode('stt'));

    // ---- TTS Pane ----------------------------------------------------------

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

    // Named voices drawer (<details>) inside TTS pane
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
      voicesDetails,
    );

    // ---- STT Pane ----------------------------------------------------------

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

    ctx.el.append(el('div', { class: 'audio-page' }, [
      el('h1', {}, ['Audio']),
      el('p', { class: 'muted' }, [
        'Speech-to-text, streaming text-to-speech, prosody steering, and named voices on isolated non-evicting audio workers.',
      ]),
      modeBar,
      pageStatus,
      emptyBox,
      ttsPane,
      sttPane,
    ]));

    // ---- Helpers for current selections & capability sync ------------------

    const currentTtsRow = () => s.ttsModels.find((m) => m.id === ttsModelSelect.value) || null;
    const currentSttRow = () => s.sttModels.find((m) => m.id === sttModelSelect.value) || null;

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
              voicesLoadedAt = 0;
              await refreshModels({ preserveSelection: true, force: true });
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
      const canClone = caps.has('voice_cloning') || Boolean(audio.supports_ref_audio);
      voicesDetails.hidden = !canClone;
      if (canClone) renderVoicesList(row);

      updateInstructNote();
    }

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

    // ---- Event handlers: TTS -----------------------------------------------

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

    ttsStopBtn.addEventListener('click', () => {
      s.player.stop({ sendCancel: true });
      s.wavAbort?.abort();
      if (s.wavReqId) cancelAudioRequest(s.wavReqId);
      setStatus(ttsTelemetry, 'Stopped.');
    });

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

    // Named voices mic recorder + form submit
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
      const row = currentTtsRow();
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
        voicesLoadedAt = 0;
        await refreshModels({ preserveSelection: true, force: true });
        if (!ctx.alive) return;
        if ([...ttsVoiceSelect.options].some((o) => o.value === name)) {
          ttsVoiceSelect.value = name;
        }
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

    // ---- Event handlers: STT -----------------------------------------------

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

    // ---- Model discovery ---------------------------------------------------

    let voicesLoadedAt = 0;
    let lastModelsSig = '';
    async function refreshModels({ preserveSelection = false, force = preserveSelection } = {}) {
      const prevTts = ttsModelSelect.value;
      const prevStt = sttModelSelect.value;
      const voicesFresh = !force && voicesLoadedAt > 0 && (Date.now() - voicesLoadedAt) < 5000;
      const [all, voicesPayload] = await Promise.all([
        ctx.server.getModels({ force, signal: ctx.signal }),
        voicesFresh
          ? Promise.resolve({ voices: s.managedVoices })
          : listNamedVoices({ signal: ctx.signal }).catch(() => null),
      ]);
      if (!ctx.alive) return;
      if (!voicesFresh && Array.isArray(voicesPayload?.voices)) {
        voicesLoadedAt = Date.now();
      }
      s.managedVoices = Array.isArray(voicesPayload?.voices) ? voicesPayload.voices : null;
      const nextTts = all.filter(isTtsModel);
      const nextStt = all.filter(isSttModel);
      const nextSig = JSON.stringify([
        nextTts.map((m) => [m.id, m.engine?.audio?.registered_voices ?? null]),
        nextStt.map((m) => m.id),
        (s.managedVoices ?? []).map((v) => (
          typeof v === 'string'
            ? v
            : [v?.name ?? '', v?.bytes ?? null, v?.duration_s ?? null, v?.last_used_at ?? null]
        )),
      ]);
      if (preserveSelection && nextSig === lastModelsSig) return;
      lastModelsSig = nextSig;
      s.ttsModels = nextTts;
      s.sttModels = nextStt;

      ttsPicker.setModels(all, { preferValue: preserveSelection ? prevTts : '', allowPickInitial: true });
      sttPicker.setModels(all, { preferValue: preserveSelection ? prevStt : '', allowPickInitial: true });

      if (s.ttsModels.length) syncTtsUi();
      if (s.sttModels.length) syncSttUi();

      tabTts.disabled = !s.ttsModels.length;
      tabStt.disabled = !s.sttModels.length;
      if (!micSupported()) {
        sttRecBtn.disabled = true;
        sttRecBtn.title = 'Microphone requires HTTPS or localhost';
        voiceRecBtn.disabled = true;
        voiceRecBtn.title = 'Microphone requires HTTPS or localhost';
      }

      if (!s.ttsModels.length && !s.sttModels.length) {
        setStatus(pageStatus, '');
        emptyBox.hidden = false;
        emptyBox.replaceChildren(
          el('p', {}, ['No STT or TTS audio models are currently served.']),
          el('p', { class: 'muted small' }, [
            'Place Qwen3-TTS, Parakeet, Cohere Transcribe, or CoreML ANE speech bundles under a configured scan folder in heylook.toml (see Models → Scan folders) and reload.',
          ]),
        );
        ttsPane.hidden = true;
        sttPane.hidden = true;
        return;
      }

      emptyBox.hidden = true;
      const summary = [];
      if (s.ttsModels.length) summary.push(`${s.ttsModels.length} TTS`);
      if (s.sttModels.length) summary.push(`${s.sttModels.length} STT`);
      setStatus(pageStatus, `${summary.join(' · ')} model${(s.ttsModels.length + s.sttModels.length) === 1 ? '' : 's'} available.`);

      const initialMode = (preserveSelection && ((s.mode === 'tts' && s.ttsModels.length) || (s.mode === 'stt' && s.sttModels.length)))
        ? s.mode
        : (s.ttsModels.length ? 'tts' : 'stt');
      setMode(initialMode);
    }

    function cancelActiveRecorders() {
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

    ctx.onSuspend(() => {
      cancelActiveRecorders();
      try { ttsAudioPlayer.pause(); } catch { /* ignore */ }
      if (!s.player.isPlaying()) s.player.suspend();
    });
    ctx.onHide(() => {
      cancelActiveRecorders();
      if (!s.player.isPlaying()) s.player.suspend();
    });
    ctx.onActivate((_ctx, _intent, { wasActive = false } = {}) => {
      if (!wasActive) refreshModels({ preserveSelection: true, force: false }).catch(() => {});
    });

    try {
      await refreshModels();
    } catch (err) {
      if (ctx.alive) setStatus(pageStatus, `Could not load audio models: ${err.message}`, true);
    }
  },
});
