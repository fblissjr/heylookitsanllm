// Chat Voice Mode (capability-gated STT dictation + TTS read-aloud / barge-in).

import { createEl, autoGrow } from '../../js/utils.js';
import { requestId } from '../../js/api.js';
import {
  isAneAudio,
  pickBestSttModel,
  pickBestTtsModel,
  listTtsVoices,
  buildSpeechPayload,
  stripMarkdownForSpeech,
  cancelAudioRequest,
  transcribeWav,
  micSupported,
  startMicRecorder,
} from '../../js/audio-client.js';

export function initChatVoiceModels(ctx) {
  const s = ctx.state;
  const keepStt = s.voice.sttModelId && s.sttModels.some((m) => m.id === s.voice.sttModelId);
  const bestStt = keepStt ? s.sttModels.find((m) => m.id === s.voice.sttModelId) : pickBestSttModel(s.sttModels);
  s.voice.sttModelId = bestStt?.id ?? null;

  const keepTts = s.voice.ttsModelId && s.ttsModels.some((m) => m.id === s.voice.ttsModelId);
  const bestTts = keepTts
    ? s.ttsModels.find((m) => m.id === s.voice.ttsModelId)
    : pickBestTtsModel(s.ttsModels, { preferVoiceCloning: true });
  s.voice.ttsModelId = bestTts?.id ?? null;

  if (bestTts) {
    const { builtin, registered } = listTtsVoices(bestTts);
    const allVoices = [...builtin, ...registered];
    if (!s.voice.ttsVoice || !allVoices.includes(s.voice.ttsVoice)) {
      s.voice.ttsVoice = allVoices[0] ?? 'default';
    }
  }
}

export function refreshMicBtn(ctx) {
  const s = ctx.state;
  if (!s.micBtn) return;
  const hasStt = Boolean(s.sttModels?.length);
  s.micBtn.hidden = !hasStt;
  if (hasStt && !micSupported()) {
    s.micBtn.disabled = true;
    s.micBtn.title = 'Dictation requires HTTPS or localhost';
  } else {
    s.micBtn.disabled = false;
    s.micBtn.title = s.micRecorder
      ? 'Stop recording and transcribe'
      : `Dictate message (${s.voice.sttModelId || 'STT'})`;
  }
}

function syncSpeakButtons(ctx) {
  const s = ctx.state;
  const activeKey = s.voice?.speakingMsgId ?? null;
  for (const btn of s.messagesInner?.querySelectorAll?.('.message__speak-btn') ?? []) {
    const speaking = activeKey !== null && btn.dataset.msgKey === activeKey;
    btn.textContent = speaking ? 'Stop' : 'Speak';
    btn.setAttribute('aria-pressed', String(speaking));
  }
}

export function stopChatSpeech(ctx) {
  const s = ctx.state;
  s.ttsPlayer?.stop({ sendCancel: true });
  if (s.voice) s.voice.speakingMsgId = null;
  syncSpeakButtons(ctx);
}

export function cancelChatRecording(ctx) {
  const s = ctx.state;
  if (s.micTimer) {
    clearInterval(s.micTimer);
    s.micTimer = null;
  }
  const rec = s.micRecorder;
  s.micRecorder = null;
  rec?.cancel?.();
  if (s.micBtn) {
    s.micBtn.setAttribute('aria-pressed', 'false');
    s.micBtn.classList.remove('btn--recording');
    refreshMicBtn(ctx);
  }
  ctx.chat.showStatus('Recording cancelled.');
}

export function cleanupChatAudio(ctx) {
  const s = ctx.state;
  s.ttsPlayer?.dispose?.();
  if (s.micTimer) {
    clearInterval(s.micTimer);
    s.micTimer = null;
  }
  s.micRecorder?.cancel?.();
  s.micRecorder = null;
  s.sttAbort?.abort();
  if (s.sttReqId) cancelAudioRequest(s.sttReqId);
  s.sttAbort = null;
  s.sttReqId = null;
}

export async function toggleChatMic(ctx) {
  const s = ctx.state;
  if (!s.voice.sttModelId) return;
  // Barge-in: starting dictation stops active TTS, and unlocks Web Audio on
  // iOS Safari while inside the tap gesture if auto-speak is enabled.
  stopChatSpeech(ctx);
  if (s.voice.autoSpeak && s.ttsModels?.length) s.ttsPlayer?.unlock?.();

  if (s.micRecorder) {
    if (s.micTimer) {
      clearInterval(s.micTimer);
      s.micTimer = null;
    }
    const rec = s.micRecorder;
    const spokenIn = s.activeId;
    s.micRecorder = null;
    s.micBtn.setAttribute('aria-pressed', 'false');
    s.micBtn.classList.remove('btn--recording');
    s.micBtn.disabled = true;
    ctx.chat.showStatus('Transcribing…');
    try {
      const out = await rec.stop();
      if (!ctx.alive) return;
      const ac = ctx.linkedController();
      const reqId = requestId();
      s.sttAbort = ac;
      s.sttReqId = reqId;
      try {
        const res = await transcribeWav({
          model: s.voice.sttModelId,
          wavBlob: out.blob,
          filename: 'chat-dictation.wav',
          signal: ac.signal,
          reqId,
        });
        if (!ctx.alive) return;
        const transcript = (res.text || '').trim();
        if (transcript && s.activeId !== spokenIn) {
          const key = spokenIn ?? ctx.chat.NO_DOC;
          const held = s.composerDrafts.get(key);
          s.composerDrafts.set(key, held ? `${held} ${transcript}` : transcript);
          ctx.chat.saveComposerDrafts();
          ctx.chat.showStatus('Transcribed into the draft of the conversation you left.');
        } else if (transcript) {
          const existing = s.textarea.value;
          s.textarea.value = existing
            ? `${existing}${/\s$/.test(existing) ? '' : ' '}${transcript}`
            : transcript;
          autoGrow(s.textarea);
          ctx.chat.saveComposerDrafts();
          s.textarea.focus();
          const ms = res.performance?.latency_ms != null ? ` (${Math.round(res.performance.latency_ms)} ms)` : '';
          ctx.chat.showStatus(`Transcribed${ms}.`);
        } else {
          ctx.chat.showStatus('No speech detected.');
        }
      } finally {
        ac.abort();
        if (s.sttAbort === ac) { s.sttAbort = null; s.sttReqId = null; }
      }
    } catch (err) {
      if (ctx.alive && err.name !== 'AbortError') {
        ctx.chat.showStatus(`Transcription failed: ${err.message}`, true);
      }
    } finally {
      if (ctx.alive) refreshMicBtn(ctx);
    }
    return;
  }

  if (s.micStarting) return;
  s.micStarting = true;
  if (s.micBtn) s.micBtn.disabled = true;
  try {
    const rec = await startMicRecorder({
      targetSampleRate: 16000,
      onMaxDuration: () => {
        if (ctx.alive && s.micRecorder === rec) toggleChatMic(ctx);
      },
    });
    // The permission prompt can outlast the pane or the tab: a suspended
    // keepAlive pane is still alive, and backgrounding Safari leaves ctx.active
    // true, so guard all three before keeping mic hardware running.
    if (!rec || !ctx.alive || !ctx.active || document.visibilityState === 'hidden') {
      await rec?.cancel?.();
      return;
    }
    s.micRecorder = rec;
    s.micBtn.setAttribute('aria-pressed', 'true');
    s.micBtn.classList.add('btn--recording');
    refreshMicBtn(ctx);
    // Announce milestone once (never spam aria-live every 500ms into VoiceOver/mic).
    ctx.chat.showStatus('Recording… (tap Mic to transcribe)');
    s.micTimer = setInterval(() => {
      if (ctx.alive && ctx.active && s.micRecorder) {
        const secs = s.micRecorder.elapsedSeconds().toFixed(0);
        s.micBtn.title = `Stop recording (${secs}s) and transcribe`;
      }
    }, 500);
  } catch (err) {
    if (ctx.alive) ctx.chat.showStatus(`Microphone error: ${err.message}`, true);
  } finally {
    s.micStarting = false;
    if (ctx.alive) refreshMicBtn(ctx);
  }
}

export async function speakChatMessage(ctx, msg) {
  const s = ctx.state;
  const key = String(msg.id);
  if (s.voice.speakingMsgId === key && s.ttsPlayer.isPlaying()) {
    stopChatSpeech(ctx);
    return;
  }
  const row = s.ttsModels.find((m) => m.id === s.voice.ttsModelId) || pickBestTtsModel(s.ttsModels);
  if (!row) return;
  s.ttsPlayer?.unlock?.();
  const maxChars = row.engine?.audio?.limits?.max_input_chars || 4096;
  const spoken = stripMarkdownForSpeech(msg.content, Math.min(maxChars, 4096));
  if (!spoken) return;

  stopChatSpeech(ctx);
  s.voice.speakingMsgId = key;
  syncSpeakButtons(ctx);
  const payload = buildSpeechPayload({
    model: row.id,
    modelRow: row,
    input: spoken,
    voice: s.voice.ttsVoice || 'default',
    instruct: row.engine?.audio?.tts_model_type === 'voice_design'
      ? 'Clear, natural conversational voice.'
      : null,
    responseFormat: 'pcm',
    stream: true,
  });
  try {
    await s.ttsPlayer.speak({
      payload,
      signal: ctx.signal,
      onFirstChunk: ({ firstChunkMs, voiceCache }) => {
        if (!ctx.alive || s.voice.speakingMsgId !== key) return;
        const cacheNote = voiceCache && voiceCache !== 'na' ? ` · ${voiceCache}` : '';
        ctx.chat.showStatus(`Speaking (${Math.round(firstChunkMs)} ms TTFA${cacheNote})…`);
      },
    });
    if (ctx.alive && s.voice.speakingMsgId === key) {
      s.voice.speakingMsgId = null;
      syncSpeakButtons(ctx);
      if (s.statusEl?.textContent?.startsWith('Speaking')) ctx.chat.showStatus('');
    }
  } catch (err) {
    if (ctx.alive && s.voice.speakingMsgId === key) {
      s.voice.speakingMsgId = null;
      syncSpeakButtons(ctx);
      if (err.name !== 'AbortError') {
        ctx.chat.showStatus(`Speech failed: ${err.message}`, true);
      }
    }
  }
}

export function buildChatVoicePanel(ctx, { inline = false } = {}) {
  const s = ctx.state;
  const hasStt = Boolean(s.sttModels?.length);
  const hasTts = Boolean(s.ttsModels?.length);
  if (!hasStt && !hasTts) return null;

  const kids = [
    createEl('p', { class: 'muted small chat-voice-panel__ephemeral' }, [
      'Dictation and read-aloud in Chat are ephemeral: microphone audio and TTS playback are never saved to disk or conversation history.',
    ]),
  ];
  if (hasStt) {
    const sttSel = createEl('select', { class: 'input', id: 'chat-voice-stt' },
      s.sttModels.map((m) => createEl('option', { value: m.id }, [
        isAneAudio(m) ? `${m.id} (ANE)` : m.id,
      ])));
    sttSel.value = s.voice.sttModelId || s.sttModels[0].id;
    sttSel.addEventListener('change', () => {
      s.voice.sttModelId = sttSel.value;
      refreshMicBtn(ctx);
    });
    kids.push(createEl('div', { class: 'audio__field' }, [
      createEl('label', { for: 'chat-voice-stt', class: 'audio__label' }, ['Dictation model (STT)']),
      sttSel,
    ]));
  }
  if (hasTts) {
    const voiceSel = createEl('select', { class: 'input', id: 'chat-voice-speaker' });
    const populateVoices = (modelId) => {
      const row = s.ttsModels.find((m) => m.id === modelId);
      const { builtin, registered } = listTtsVoices(row);
      voiceSel.replaceChildren();
      if (builtin.length) {
        voiceSel.append(createEl('optgroup', { label: 'Built-in speakers' },
          builtin.map((v) => createEl('option', { value: v }, [v]))));
      }
      if (registered.length) {
        voiceSel.append(createEl('optgroup', { label: 'Registered voices' },
          registered.map((v) => createEl('option', { value: v }, [v]))));
      }
      if (!builtin.length && !registered.length) {
        voiceSel.append(createEl('option', { value: 'default' }, ['default']));
      }
      if ([...voiceSel.options].some((o) => o.value === s.voice.ttsVoice)) {
        voiceSel.value = s.voice.ttsVoice;
      } else {
        s.voice.ttsVoice = voiceSel.options[0]?.value || 'default';
        voiceSel.value = s.voice.ttsVoice;
      }
    };
    const ttsSel = createEl('select', { class: 'input', id: 'chat-voice-tts' },
      s.ttsModels.map((m) => createEl('option', { value: m.id }, [m.id])));
    ttsSel.value = s.voice.ttsModelId || s.ttsModels[0].id;
    populateVoices(ttsSel.value);
    ttsSel.addEventListener('change', () => {
      s.voice.ttsModelId = ttsSel.value;
      populateVoices(ttsSel.value);
    });
    voiceSel.addEventListener('change', () => { s.voice.ttsVoice = voiceSel.value; });

    const autoCheck = createEl('input', {
      type: 'checkbox',
      id: 'chat-voice-autospeak',
      checked: s.voice.autoSpeak,
    });
    autoCheck.addEventListener('change', () => {
      s.voice.autoSpeak = autoCheck.checked;
      if (autoCheck.checked) s.ttsPlayer?.unlock?.();
    });

    kids.push(
      createEl('div', { class: 'audio__field' }, [
        createEl('label', { for: 'chat-voice-tts', class: 'audio__label' }, ['Read-aloud model (TTS)']),
        ttsSel,
      ]),
      createEl('div', { class: 'audio__field' }, [
        createEl('label', { for: 'chat-voice-speaker', class: 'audio__label' }, ['Voice']),
        voiceSel,
      ]),
      createEl('div', { class: 'audio__check-row' }, [
        autoCheck,
        createEl('label', { for: 'chat-voice-autospeak' }, ['Auto-speak completed replies']),
      ]),
    );
  }
  kids.push(createEl('a', { href: '#/audio', class: 'btn btn--sm' }, ['Open Audio playground']));
  if (inline) {
    return createEl('section', { class: 'cfg-section chat-voice-panel' }, [
      createEl('h3', { class: 'cfg-section__title' }, ['Voice (STT / TTS)']),
      createEl('div', { class: 'chat-voice-panel__body' }, kids),
    ]);
  }
  return createEl('details', { class: 'cfg-section chat-voice-panel' }, [
    createEl('summary', { class: 'cfg-section__title' }, ['Voice (STT / TTS)']),
    createEl('div', { class: 'chat-voice-panel__body' }, kids),
  ]);
}
