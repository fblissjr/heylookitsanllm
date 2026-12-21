// Audio Playground (#/audio): thin tab shell coordinating isolated non-evicting
// STT (stt.js), streaming PCM16 / WAV TTS (tts.js), and named voices (voices.js).

import { createApplet } from '../../core/applet.js';
import { createEl as el, setStatus } from '../../js/utils.js';
import { isSttModel, isTtsModel, listNamedVoices } from '../../js/audio-client.js';
import { createVoicesSection } from './voices.js';
import { createTtsPane } from './tts.js';
import { createSttPane } from './stt.js';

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

export default createApplet({
  async setup(ctx) {
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));

    const s = ctx.state;
    s.sttModels = [];
    s.ttsModels = [];
    s.managedVoices = null;
    s.mode = 'tts';

    let voicesLoadedAt = 0;
    let lastModelsSig = '';
    let ttsPane = null;
    let sttPane = null;
    let voicesSection = null;

    // Shared internal facade so voices.js, tts.js, and stt.js stay decoupled.
    ctx.audio = {
      buildLabeledField,
      buildBadge,
      currentTtsRow: () => ttsPane?.getCurrentRow() ?? null,
      selectTtsVoice: (name) => ttsPane?.selectVoiceIfPresent(name),
      markVoicesStale: () => { voicesLoadedAt = 0; },
      refreshModels: (opts) => refreshModels(opts),
    };

    voicesSection = createVoicesSection(ctx);
    ttsPane = createTtsPane(ctx, voicesSection);
    sttPane = createSttPane(ctx);

    function cancelActiveRecorders() {
      sttPane.cancelRecorder();
      voicesSection.cancelRecorder();
    }

    ctx.onTeardown(() => {
      ctx.shell.setBusy(false);
      cancelActiveRecorders();
      sttPane.abortTranscription();
      ttsPane.dispose();
    });

    // ---- Top shell & mode switcher -----------------------------------------

    const pageStatus = el('p', { class: 'audio__status', role: 'status', 'aria-live': 'polite' }, ['Loading audio models…']);
    const tabTts = el('button', { type: 'button', class: 'btn btn--sm audio__tab', 'aria-pressed': 'true' }, ['Text-to-Speech']);
    const tabStt = el('button', { type: 'button', class: 'btn btn--sm audio__tab', 'aria-pressed': 'false' }, ['Speech-to-Text']);
    const modeBar = el('div', { class: 'audio__modes', role: 'group', 'aria-label': 'Audio tools' }, [tabTts, tabStt]);
    const emptyBox = el('div', { class: 'audio__empty', hidden: true });

    function setMode(mode) {
      s.mode = mode;
      tabTts.setAttribute('aria-pressed', String(mode === 'tts'));
      tabStt.setAttribute('aria-pressed', String(mode === 'stt'));
      ttsPane.element.hidden = mode !== 'tts' || !s.ttsModels.length;
      sttPane.element.hidden = mode !== 'stt' || !s.sttModels.length;
    }
    tabTts.addEventListener('click', () => setMode('tts'));
    tabStt.addEventListener('click', () => setMode('stt'));

    ctx.el.append(el('div', { class: 'audio-page page-scroll' }, [
      el('h1', {}, ['Audio']),
      el('p', { class: 'muted' }, [
        'Speech-to-text, streaming text-to-speech, prosody steering, and named voices on isolated non-evicting audio workers.',
      ]),
      modeBar,
      pageStatus,
      emptyBox,
      ttsPane.element,
      sttPane.element,
    ]));

    async function refreshModels({ preserveSelection = false, force = preserveSelection } = {}) {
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

      ttsPane.applyModels(all, { preserveSelection });
      sttPane.applyModels(all, { preserveSelection });

      tabTts.disabled = !s.ttsModels.length;
      tabStt.disabled = !s.sttModels.length;
      sttPane.disableMicIfUnsupported();
      voicesSection.disableMicIfUnsupported();

      if (!s.ttsModels.length && !s.sttModels.length) {
        setStatus(pageStatus, '');
        emptyBox.hidden = false;
        emptyBox.replaceChildren(
          el('p', {}, ['No STT or TTS audio models are currently served.']),
          el('p', { class: 'muted small' }, [
            'Place Qwen3-TTS, Parakeet, Cohere Transcribe, or CoreML ANE speech bundles under a configured scan folder in heylook.toml (see Models → Scan folders) and reload.',
          ]),
        );
        ttsPane.element.hidden = true;
        sttPane.element.hidden = true;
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

    ctx.onSuspend(() => {
      cancelActiveRecorders();
      ttsPane.pauseAndSuspend();
    });
    ctx.onHide(() => {
      cancelActiveRecorders();
      ttsPane.suspendIfIdle();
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
