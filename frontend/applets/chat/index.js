// Chat applet: conversations sidebar, streaming thread, voice mode, isolated
// SettingsBag, reactive server residency, keepAlive suspend/activate, and
// cross-applet handoffs (Chat -> Loom, Chat -> Anatomy, Embeddings/Anatomy -> Chat).

import { createApplet } from '../../core/applet.js';
import { COMPACT_LAYOUT_QUERY } from '../../core/shell.js';
import * as drawer from '../../core/drawer.js';
import { createEl, autoGrow, armedConfirm, createUnloadGuard, debounce, formatTokens, setStatus, dismissPaneOnOutsideClick } from '../../js/utils.js';
import { STORAGE_KEYS, lsRead, lsWrite } from '../../js/storage.js';
import { api } from '../../js/api.js';
import { isSttModel, isTtsModel, createPcmStreamPlayer } from '../../js/audio-client.js';
import { stopGenerate } from '../../js/streaming.js';
import {
  createSettingsBag, rowThinking, rowModel, unrepresentableNote,
  droppedNote, defaultDepthIsOff, defaultOnDepthLevel, isOffDepth,
  isThinkingOff, activeDepthLevel, documentScopeNote, PARAM_META,
  carrySamplerParamsForNewDoc, createCarriedBar,
} from '../../js/settings.js';
import { buildPrefixSnapshotPanel } from '../../js/model-config.js';
import { createPresetBar, paintPresetChip } from '../../js/preset-bar.js';
import { createPromptSection } from '../../js/prompt-section.js';
import { createDocumentWriter } from '../../js/document-writer.js';
import { createLoadPanel } from '../../js/load-panel.js';
import { activeDecodingSummary, contextCeiling, contextRunning, readFact, renderEngineCompact } from '../../js/engine.js';
import { paintPromptPreview, paintPromptPreviewError } from '../../js/prompt-preview.js';
import { registerPageHotkeys } from '../../js/hotkeys.js';

import {
  initChatVoiceModels, refreshMicBtn, stopChatSpeech, cancelChatRecording,
  cleanupChatAudio, toggleChatMic, buildChatVoicePanel,
} from './voice.js';
import {
  wirePasteAttach, wireDropAttach, addFiles, priceStagedImages,
  clearPendingAttachments, currentVisionGeometry, currentBudgetTokens,
} from './attachments.js';
import { renderMessages, scrollMessages, cleanupActiveEditor, bindScrollIntent, bindCodeBlockCopy } from './thread.js';
import {
  ABANDON, GENERATING_PREFIX, isGeneratingNote, isCold, abortStream,
  send, startStream, paintStream, stopStream,
} from './stream.js';

const DRAFT_PROMPT_KEY = STORAGE_KEYS.CHAT_DRAFT_PROMPT;
const LAST_CONV_KEY = STORAGE_KEYS.CHAT_LAST_CONVERSATION;
const PAINT_INTERVAL_MS = 66;
const REMOTE_WATCH_MIN_MS = 1500;
const REMOTE_WATCH_MAX_MS = 25000;
const NO_DOC = Symbol('composer draft with no conversation yet');
const MAX_COMPOSER_DRAFTS = 32;

function stashComposerDraft(ctx) {
  const s = ctx.state;
  if (!s.textarea) return;
  const key = s.activeId ?? NO_DOC;
  const text = s.textarea.value;
  s.composerDrafts.delete(key);
  if (text) {
    s.composerDrafts.set(key, text);
    while (s.composerDrafts.size > MAX_COMPOSER_DRAFTS) {
      const oldest = s.composerDrafts.keys().next().value;
      if (oldest === undefined) break;
      s.composerDrafts.delete(oldest);
    }
  }
}

function restoreComposerDraft(ctx) {
  const s = ctx.state;
  if (!s.textarea) return;
  const own = s.activeId ? s.composerDrafts.get(s.activeId) : undefined;
  const orphan = own === undefined ? s.composerDrafts.get(NO_DOC) : undefined;
  if (orphan !== undefined) s.composerDrafts.delete(NO_DOC);
  s.textarea.value = own ?? orphan ?? '';
  autoGrow(s.textarea);
}

function readDraftPrompt() { return lsRead(DRAFT_PROMPT_KEY); }
function writeDraftPrompt(value) { lsWrite(DRAFT_PROMPT_KEY, value); }
const scheduleDraftPromptWrite = debounce((value) => writeDraftPrompt(value), 250);

function notifyChatActivity(ctx) {
  const s = ctx.state;
  const busy = Boolean(
    s.stream || s.remoteGenerating
    || s.conversations?.some((c) => c.generating && c.id !== s.activeId),
  );
  ctx.shell.setBusy(busy, 'streaming');
}

function noteRunState(ctx, convId, generating) {
  const row = ctx.state.conversations?.find((c) => c.id === convId);
  if (row) row.generating = generating;
}

export default createApplet({
  async setup(ctx) {
    const s = ctx.state;
    s.conversations = [];
    s.models = [];
    s.sttModels = [];
    s.ttsModels = [];
    s.voice = {
      sttModelId: null,
      ttsModelId: null,
      ttsVoice: 'default',
      autoSpeak: false,
      speakingMsgId: null,
    };
    s.ttsPlayer = createPcmStreamPlayer();
    s.micRecorder = null;
    s.micTimer = null;
    s.sttAbort = null;
    s.sttReqId = null;
    s.activeId = null;
    s.messages = [];
    s.systemPrompt = null;
    s.systemMedia = [];
    s.imageBudget = 'auto';
    s.appliedPresetIds = [];
    s.stream = null;
    s.editingId = null;
    s.msgNodes = new Map();
    s.composerDrafts = new Map();
    s.settingsBag = createSettingsBag();

    // Shared internal facade passed via ctx.chat so submodules (voice,
    // attachments, thread, stream) stay decoupled and circular-import-free.
    ctx.chat = {
      NO_DOC,
      showStatus: (text, isError = false) => showStatus(ctx, text, isError),
      currentCaps: () => currentCaps(ctx),
      currentProvider: () => currentProvider(ctx),
      currentModel: () => currentModel(ctx),
      formatList,
      paintReadout: () => paintReadout(ctx),
      refuseWhileStreaming: () => refuseWhileStreaming(ctx),
      startStream: (opts) => startStream(ctx, opts),
      resyncMessages: (convId) => resyncMessages(ctx, convId),
      regenerate: (msg) => regenerate(ctx, msg),
      deleteMessage: (msg) => deleteMessage(ctx, msg),
      branchInLoom: (msg) => branchInLoom(ctx, msg),
      commitModelSwitch: (to) => commitModelSwitch(ctx, to),
      closePromptPreview: () => closePromptPreview(ctx),
      writeDraftPrompt,
      putSystemPrompt: (docId, value, opts) => putSystemPrompt(ctx, docId, value, opts),
      renderConvList: () => renderConvList(ctx),
      noteRunState: (convId, gen) => noteRunState(ctx, convId, gen),
      notifyChatActivity: () => notifyChatActivity(ctx),
      paintSendBtn,
      setSendButton: (remoteGenerating) => setSendButton(s, remoteGenerating),
      refreshLoadedIds: (opts) => refreshLoadedIds(ctx, opts),
      adoptSavedRows: (rows) => adoptSavedRows(ctx, rows),
      adoptPresetIds: (conv) => setLocalPresetStack(ctx, extractPresetIds(conv)),
    };

    buildSkeleton(ctx);

    s.presetBar = createPresetBar(ctx, {
      noun: 'conversation',
      bag: s.settingsBag,
      getPrompt: () => s.systemPrompt,
      setPrompt: (v) => setSystemPrompt(ctx, v),
      getMedia: () => s.systemMedia,
      setMedia: (blocks) => setSystemMedia(ctx, blocks),
      onStatus: (text, isError) => showStatus(ctx, text, isError),
      docId: () => s.activeId,
      onIndicator: (info) => { paintPresetChip(s.presetChip, info); paintSysPromptChip(ctx); },
      getStack: () => s.appliedPresetIds,
      setStack: (ids) => setAppliedPresetStack(ctx, ids),
      model: () => currentModel(ctx),
    });
    s.presetBar.refresh().then(() => { if (ctx.alive) s.presetBar.syncIndicator(); });

    s.docWriter = createDocumentWriter({
      update: api.updateConversation,
      onError: (msg) => showStatus(ctx, msg, true),
    });
    s.paint = ctx.throttleTime(() => paintStream(ctx), PAINT_INTERVAL_MS);
    s.setUnloadGuard = createUnloadGuard(ctx);

    const unregisterSettings = ctx.shell.registerDrawer({
      bag: s.settingsBag,
      caps: () => currentCaps(ctx),
      samplers: 'enabled',
      scope: () => documentScopeNote('conversation', Boolean(s.activeId)),
      onOpen: s.presetBar.onDrawerOpen,
      onClose: () => {
        s.promptSection?.release?.();
        s.promptSection = null;
      },
      modelDefaults: () => ({ enable_thinking: currentThinkingDefault(ctx) }),
      samplerDefaults: () => currentModelRow(ctx)?.sampler_defaults ?? null,
      samplerSources: () => currentModelRow(ctx)?.sampler_sources ?? null,
      thinking: () => currentThinking(ctx),
      requestFields: () => readFact(
        (s.adminRows.get(s.modelSelect.value) ?? currentModelRow(ctx))?.engine?.decoding?.request_fields),
      tabs: (samplersPanel) => {
        const samplerNodes = [samplersPanel];
        const adminRow = s.adminRows.get(s.modelSelect.value);
        if (adminRow && adminRow.provider === 'mlx') {
          const onSaved = (updated, note) => {
            if (updated?.id) {
              s.adminRows.set(updated.id, updated);
              ctx.server.updateAdminRow(updated);
            }
            showStatus(ctx, note);
            paintEngineChip(ctx);
            drawer.requestRebuild({ force: true });
          };
          const onError = (msg) => showStatus(ctx, msg, true);
          samplerNodes.push(
            buildPrefixSnapshotPanel({ model: adminRow, onSaved, onError }),
          );
        }
        const voicePanel = buildChatVoicePanel(ctx, { inline: true });
        return [
          {
            id: 'prompt',
            label: 'Prompt',
            nodes: [s.presetBar.buildSection(), buildPromptSection(ctx).element],
          },
          {
            id: 'samplers',
            label: 'Samplers',
            nodes: samplerNodes.filter(Boolean),
          },
          ...(voicePanel ? [{ id: 'voice', label: 'Voice', nodes: [voicePanel] }] : []),
        ];
      },
    });
    ctx.onTeardown(unregisterSettings);

    s.paramsBinder = s.settingsBag.bindDocument({
      activeId: () => ctx.state.activeId,
      updateDoc: (id, body, opts) => api.updateConversation(id, body, opts),
      onError: (err) => showStatus(ctx, `Settings save failed: ${err.message}`, true),
      onHide: ctx.onHide,
    });
    ctx.onTeardown(s.paramsBinder);
    ctx.onTeardown(() => {
      scheduleDraftPromptWrite.flush();
      clearTimeout(s.recoveryTimer);
      clearTimeout(s.resyncTimer);
      clearTimeout(s.thinkEchoTimer);
      s.thinkEchoTimer = null;
      cleanupActiveEditor(ctx);
      clearPendingAttachments(ctx);
      cleanupChatAudio(ctx);
    });

    registerPageHotkeys(ctx, {
      onSubmit: () => {
        const at = document.activeElement;
        if (at && at !== s.textarea && at.matches?.('input, textarea, select, [contenteditable]')) return;
        if (!s.stream && !s.remoteGenerating) send(ctx);
      },
      onEscape: () => {
        if (s.micRecorder) { cancelChatRecording(ctx); return true; }
        if (s.ttsPlayer?.isPlaying?.()) { stopChatSpeech(ctx); return true; }
        if (s.stream) { stopStream(ctx); return true; }
        if (s.remoteGenerating) { stopRemote(ctx); return true; }
        if (s.enginePanelEl && !s.enginePanelEl.hidden) { setBarPanelOpen(ctx, false); return true; }
        if (s.promptPreviewEl && !s.promptPreviewEl.hidden) { s.promptPreviewEl.hidden = true; return true; }
        return false;
      },
    });

    ctx.onHide(() => {
      scheduleDraftPromptWrite.flush();
      stopRemoteWatch(ctx);
      clearTimeout(s.recoveryTimer);
      s.recoveryTimer = null;
      clearTimeout(s.resyncTimer);
      s.resyncTimer = null;
      clearTimeout(s.thinkEchoTimer);
      s.thinkEchoTimer = null;
      if (ctx.state.micRecorder) cancelChatRecording(ctx);
      if (ctx.state.ttsPlayer && !ctx.state.ttsPlayer.isPlaying()) {
        ctx.state.ttsPlayer.suspend();
      }
    });
    ctx.onResume(ctx.guard(() => refreshAfterResume(ctx)));
    ctx.onTeardown(() => {
      stopRemoteWatch(ctx);
      clearTimeout(s.recoveryTimer);
      clearTimeout(s.resyncTimer);
    });
    const offAdmin = ctx.server.on('admin', ({ adminModels }) => {
      if (!ctx.alive) return;
      s.loadedIds = new Set((adminModels ?? []).filter((m) => m.loaded).map((m) => m.id));
      s.adminRows = new Map((adminModels ?? []).map((m) => [m.id, m]));
      s.loadedKnown = true;
      if (ctx.active && s.models.length) {
        fillModelSelect(ctx);
        refreshLoadBtn(ctx);
        refreshThinkBtn(ctx);
      }
    });
    ctx.onTeardown(offAdmin);

    const [modelsList, convList] = await Promise.all([
      ctx.server.getModels({ signal: ctx.signal }).catch((err) => {
        if (ctx.alive) showStatus(ctx, `Could not load models: ${err.message}`, true);
        return [];
      }),
      api.listConversations({ signal: ctx.signal }).catch((err) => {
        if (ctx.alive) showStatus(ctx, `Could not load conversations: ${err.message}`, true);
        return { conversations: [], failed: true };
      }),
    ]);
    if (!ctx.alive) return;

    applyServedModels(ctx, modelsList ?? []);
    s.conversations = convList.conversations ?? [];
    fillModelSelect(ctx);
    s.committedModelId = s.modelSelect.value || null;
    refreshThinkBtn(ctx);
    refreshAttachBtn(ctx);
    refreshMicBtn(ctx);
    renderConvList(ctx);
    notifyChatActivity(ctx);

    refreshLoadedIds(ctx);
    refreshLoadFields(ctx);

    if (s.conversations.length) {
      const remembered = lsRead(LAST_CONV_KEY);
      const target = s.conversations.some((c) => c.id === remembered)
        ? remembered : s.conversations[0].id;
      await selectConversation(ctx, target);
    } else if (!convList.failed) {
      s.systemPrompt = readDraftPrompt();
      s.settingsBag.hydrate(null);
      refreshThinkBtn(ctx);
      renderMessages(ctx);
    } else {
      s.settingsBag.hydrate(null);
      refreshThinkBtn(ctx);
    }
    paintSysPromptChip(ctx);
    if (ctx.intent?.draftText || ctx.intent?.draftFiles?.length) {
      applyChatHandoff(ctx, ctx.intent);
    }
  },

  suspend(ctx) {
    const s = ctx.state;
    scheduleDraftPromptWrite.flush();
    stopRemoteWatch(ctx);
    s.paint?.cancel?.();
    if (s.micRecorder) cancelChatRecording(ctx);
    if (s.ttsPlayer && !s.ttsPlayer.isPlaying()) s.ttsPlayer.suspend();
    closePromptPreview(ctx);
  },

  async activate(ctx, intent, { wasActive = false } = {}) {
    if (!wasActive) {
      await Promise.all([
        refreshAfterResume(ctx),
        refreshServedModels(ctx),
        refreshLoadedIds(ctx, { force: false }),
      ]);
      if (!ctx.alive) return;
      if (ctx.state.stream && ctx.state.activeId === ctx.state.stream.targetConvId) {
        ctx.state.paint?.();
      }
    }
    if (intent?.draftText || intent?.draftFiles?.length) {
      applyChatHandoff(ctx, intent);
    }
  },
});

function applyServedModels(ctx, modelsList) {
  const s = ctx.state;
  const allModels = Array.isArray(modelsList) ? modelsList : [];
  s.models = allModels.filter((m) => !m.engine?.embedding && !m.engine?.audio);
  s.sttModels = allModels.filter(isSttModel);
  s.ttsModels = allModels.filter(isTtsModel);
  initChatVoiceModels(ctx);
}

async function refreshServedModels(ctx) {
  const s = ctx.state;
  let modelsList;
  try {
    modelsList = await ctx.server.getModels({ signal: ctx.signal });
  } catch {
    return;
  }
  if (!ctx.alive) return;
  applyServedModels(ctx, modelsList);
  fillModelSelect(ctx);
  if (s.modelSelect.value) s.committedModelId = s.modelSelect.value;
  refreshThinkBtn(ctx);
  refreshAttachBtn(ctx);
  refreshMicBtn(ctx);
  ctx.shell.requestDrawerRebuild();
}

function applyChatHandoff(ctx, intent) {
  const s = ctx.state;
  const draftText = String(intent?.draftText ?? '').trim();
  const draftFiles = Array.isArray(intent?.draftFiles) ? intent.draftFiles.filter(Boolean) : [];
  if (!draftText && !draftFiles.length) return;
  if (draftText && s.textarea) {
    const existing = s.textarea.value.trim();
    s.textarea.value = existing ? `${existing}\n\n${draftText}` : draftText;
    autoGrow(s.textarea);
    s.textarea.focus();
  }
  if (draftFiles.length) {
    addFiles(ctx, draftFiles);
  }
  showStatus(ctx, `Staged from ${intent.source || 'another applet'}.`);
}

function branchInLoom(ctx, msg) {
  const s = ctx.state;
  const text = String(msg?.content ?? '').trim();
  if (!text) return;
  const conv = s.conversations.find((c) => c.id === s.activeId);
  ctx.bus.open('loom', {
    seedText: text,
    modelId: s.modelSelect?.value || '',
    systemPrompt: s.systemPrompt || '',
    title: conv?.title || 'Chat branch',
    source: 'Chat',
  });
}

// ---------------------------------------------------------------------------
// skeleton & model bar
// ---------------------------------------------------------------------------

function buildSkeleton(ctx) {
  const s = ctx.state;

  s.convListEl = createEl('div', { class: 'chat__convs-list' });
  const newBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['New']);
  newBtn.addEventListener('click', () => newConversation(ctx));

  const convPane = createEl('aside', { class: 'chat__convs' }, [
    createEl('div', { class: 'chat__convs-head' }, [
      createEl('h2', {}, ['Conversations']),
      newBtn,
    ]),
    s.convListEl,
  ]);

  s.modelSelect = createEl('select', { title: 'Model' });
  s.loadedIds = new Set();
  s.adminRows = new Map();
  s.loadedKnown = false;
  s.committedModelId = null;
  s.modelSelect.addEventListener('change', () => {
    const from = s.committedModelId;
    const to = s.modelSelect.value;
    if (to === from) clearSwitchWarning(ctx);
    if (!to || to === from) return;
    const warnings = switchWarnings(ctx, to);
    if (!warnings.length) {
      commitModelSwitch(ctx, to);
      return;
    }
    showSwitchWarning(ctx, to, warnings,
      () => commitModelSwitch(ctx, to),
      () => { s.modelSelect.value = from; clearSwitchWarning(ctx); });
  });

  s.loadNowBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm chat__load-btn', hidden: true,
    title: 'Load this model now so the first message does not pay for it',
  }, ['Load']);
  s.loadNowBtn.addEventListener('click', () => loadModelNow(ctx));

  s.loadFields = {};
  s.loadPanel = createLoadPanel({
    currentModelId: () => s.modelSelect.value,
    adminRow: (id) => s.adminRows.get(id),
    loadFields: (provider) => s.loadFields[provider] ?? [],
    onChange: () => refreshLoadBtn(ctx),
  });

  const convsToggle = createEl('button', { type: 'button', class: 'btn btn--sm chat__convs-toggle' }, ['Chats']);
  convsToggle.addEventListener('click', () => s.rootEl.classList.toggle('chat--convs-open'));
  s.convsToggleBtn = convsToggle;

  const newChatBarBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon chat__new-btn',
    title: 'New conversation',
    'aria-label': 'New conversation',
  });
  newChatBarBtn.innerHTML = ICON_NEW_CHAT;
  newChatBarBtn.addEventListener('click', () => newConversation(ctx));
  s.newChatBarBtn = newChatBarBtn;

  s.messagesInner = createEl('div', { class: 'chat__messages-inner' });
  s.messagesEl = createEl('div', { class: 'chat__messages' }, [s.messagesInner]);
  ctx.onTeardown(bindScrollIntent(ctx));
  ctx.onTeardown(bindCodeBlockCopy(ctx));

  s.jumpBottomBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm chat__jump-btn',
    hidden: true,
    'aria-label': 'Jump to latest message',
  }, ['↓ Latest']);
  s.jumpBottomBtn.addEventListener('click', () => scrollMessages(ctx, true));

  s.carriedBar = createCarriedBar();
  s.statusEl = createEl('div', { class: 'chat__status', role: 'status' });
  s.switchWarnEl = createEl('div', { class: 'chat__status chat__switch-host', role: 'status', hidden: true });

  const isTouch = matchMedia('(hover: none)').matches;
  s.textarea = createEl('textarea', {
    rows: 1,
    enterkeyhint: isTouch ? 'enter' : 'send',
    placeholder: isTouch ? 'Message…' : 'Message… (Enter to send)',
  });
  s.textarea.addEventListener('input', () => autoGrow(s.textarea));
  s.textarea.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
    if (matchMedia('(hover: none)').matches) return;
    e.preventDefault();
    send(ctx);
  });

  s.pendingImages = [];
  s.pendingAudio = [];
  s.pendingVideo = [];
  s.fileInput = createEl('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true });
  s.fileInput.addEventListener('change', () => {
    addFiles(ctx, s.fileInput.files);
    s.fileInput.value = '';
  });
  s.attachBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon', title: 'Attach images', 'aria-label': 'Attach images',
    hidden: true,
  });
  s.attachBtn.innerHTML = ICON_IMAGE;
  s.attachBtn.addEventListener('click', () => s.fileInput.click());

  s.thinkBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon chat__think-btn', title: 'Thinking', 'aria-label': 'Toggle thinking',
    'aria-pressed': 'false', hidden: true,
  });
  s.thinkBtn.innerHTML = ICON_THINK;
  s.thinkBtn.addEventListener('click', () => {
    const thinking = currentThinking(ctx);
    const caps = currentCaps(ctx);
    const rowDefaults = currentModelRow(ctx)?.sampler_defaults;
    const depths = thinking?.depth?.values ?? [];
    const onDepths = depths.filter((d) => !isOffDepth(thinking, d));
    const canDisable = caps.includes(PARAM_META.enable_thinking.requiresCap)
      || depths.some((d) => isOffDepth(thinking, d));

    const flash = () => {
      if (!s.stream && !s.remoteGenerating) {
        const label = thinkingLabelText(ctx);
        clearTimeout(s.thinkEchoTimer);
        s.thinkEchoText = label;
        showStatus(ctx, label);
        s.thinkEchoTimer = setTimeout(() => {
          s.thinkEchoTimer = null;
          if (ctx.alive && s.statusEl?.textContent === label) showStatus(ctx, '');
        }, 1800);
      }
    };

    if (onDepths.length > 1 && caps.includes('reasoning_effort')) {
      const isOn = effectiveThinking(ctx);
      if (!isOn) {
        s.settingsBag.setMany({
          ...(caps.includes('thinking') ? { enable_thinking: true } : {}),
          reasoning_effort: onDepths[0],
        });
        flash();
        return;
      }
      const rawCur = s.settingsBag.get('reasoning_effort') ?? rowDefaults?.reasoning_effort ?? defaultOnDepthLevel(thinking);
      const curDepth = rawCur != null ? (thinking?.depth?.aliases?.[rawCur] ?? rawCur) : rawCur;
      const curIdx = onDepths.indexOf(curDepth);
      const nextIdx = curIdx >= 0 ? curIdx + 1 : 1;
      if (nextIdx < onDepths.length) {
        s.settingsBag.setMany({
          ...(caps.includes('thinking') ? { enable_thinking: true } : {}),
          reasoning_effort: onDepths[nextIdx],
        });
        flash();
        return;
      }
      if (canDisable) {
        const offDepth = depths.find((d) => isOffDepth(thinking, d));
        if (caps.includes('thinking')) {
          s.settingsBag.setMany({ enable_thinking: false, reasoning_effort: null });
        } else if (offDepth) {
          s.settingsBag.set('reasoning_effort', offDepth);
        }
        flash();
        return;
      }
      s.settingsBag.set('reasoning_effort', onDepths[0]);
      flash();
      return;
    }

    if (effectiveThinking(ctx)) {
      s.settingsBag.set('enable_thinking', false);
    } else if (defaultDepthIsOff(thinking, rowDefaults)) {
      s.settingsBag.setMany({ enable_thinking: true, reasoning_effort: defaultOnDepthLevel(thinking) });
    } else if (isOffDepth(thinking, s.settingsBag.get('reasoning_effort'))) {
      s.settingsBag.setMany({ enable_thinking: true, reasoning_effort: null });
    } else {
      s.settingsBag.set('enable_thinking', true);
    }
    flash();
  });
  ctx.onTeardown(s.settingsBag.onChange(ctx.guard(() => {
    s.carriedBar?.clear?.();
    refreshThinkBtn(ctx);
  })));

  s.promptBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon', title: 'Preview prompt — the exact text the model will be sent',
    'aria-label': 'Preview prompt',
  });
  s.promptBtn.innerHTML = ICON_PROMPT;
  s.promptBtn.addEventListener('click', () => previewNextPrompt(ctx));

  s.micBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon',
    title: 'Dictate message (speech-to-text)',
    'aria-label': 'Dictate message',
    'aria-pressed': 'false',
    hidden: true,
  });
  s.micBtn.innerHTML = ICON_MIC;
  s.micBtn.addEventListener('click', () => toggleChatMic(ctx));

  s.promptPreviewEl = createEl('div', { class: 'prompt-preview chat__prompt-preview', hidden: true });
  s.attachStrip = createEl('div', { class: 'chat__attach', hidden: true });
  s.sendBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon btn--primary',
    'aria-label': 'Send',
  });
  setSendButton(s, false);
  s.sendBtn.addEventListener('click', () => {
    if (s.stream) return stopStream(ctx);
    if (s.remoteGenerating) return stopRemote(ctx);
    return send(ctx);
  });

  s.enginePanelEl = createEl('div', {
    class: 'chat__engine-panel', id: 'chat-engine-panel', hidden: true,
  });
  s.engineChip = createEl('button', {
    type: 'button',
    class: 'btn preset-chip chat__engine-chip', hidden: true,
    'aria-expanded': 'false', 'aria-controls': 'chat-engine-panel',
    title: 'What runs this model, and with what',
  });
  s.engineChip.addEventListener('click', () => {
    setBarPanelOpen(ctx, s.enginePanelEl.hidden);
  });

  s.readoutBtn = createEl('button', {
    class: 'chat__readout', type: 'button',
    'aria-expanded': 'false', 'aria-controls': 'chat-engine-panel',
    title: 'Show load controls and engine details',
  });
  s.readoutBtn.addEventListener('click', () => {
    const open = !s.barEl?.classList.contains('chat__bar--panel-open');
    setBarPanelOpen(ctx, open);
  });

  s.presetChip = createEl('button', {
    type: 'button',
    class: 'btn preset-chip chat__preset-chip', hidden: true,
    title: 'Preset applied to this conversation -- open settings',
  });
  s.presetChip.addEventListener('click', () => ctx.shell.openDrawer(s.presetChip, { tab: 'prompt' }));

  s.sysPromptChip = createEl('button', {
    type: 'button',
    class: 'btn preset-chip chat__sysprompt-chip',
  });
  s.sysPromptChip.addEventListener('click', () => {
    ctx.shell.openDrawer(s.sysPromptChip, { tab: 'prompt' });
    queueMicrotask(() => {
      const target = document.querySelector('.sysprompt-card__preview') || document.querySelector('.sysprompt-input');
      target?.focus();
      target?.scrollIntoView({ block: 'nearest' });
    });
  });

  s.decodingChip = createEl('button', {
    class: 'btn preset-chip chat__decoding-chip',
    type: 'button',
    hidden: true,
    title: 'Active decoding modifiers — click to inspect or change',
  });
  s.decodingChip.addEventListener('click', () => {
    const { focusSelector } = currentDecodingSummary(ctx);
    ctx.shell.openDrawer(s.decodingChip, { tab: 'samplers' });
    if (focusSelector) {
      queueMicrotask(() => {
        const target = document.querySelector(focusSelector);
        if (!target) return;
        let det = target.closest('details');
        while (det) {
          det.open = true;
          det = det.parentElement?.closest('details');
        }
        target.focus();
        target.scrollIntoView({ block: 'nearest' });
      });
    }
  });

  s.barEl = createEl('header', { class: 'chat__bar' }, [
    convsToggle,
    s.modelSelect,
    newChatBarBtn,
    s.readoutBtn,
    createEl('div', { class: 'chat__bar-detail' }, [
      createEl('div', { class: 'chat__bar-load' }, [s.loadPanel.element, s.loadNowBtn]),
      s.presetChip,
      s.sysPromptChip,
      s.decodingChip,
      s.engineChip,
    ]),
    createEl('div', { class: 'chat__bar-spacer' }),
  ]);

  const composerActions = createEl('div', { class: 'chat__composer-actions' }, [
    s.attachBtn, s.thinkBtn, s.promptBtn, s.micBtn, s.sendBtn,
  ]);
  const thread = createEl('section', { class: 'chat__thread' }, [
    s.barEl,
    s.enginePanelEl,
    s.messagesEl,
    createEl('div', { class: 'chat__jump-wrap' }, [s.jumpBottomBtn]),
    s.carriedBar.element,
    s.statusEl,
    s.switchWarnEl,
    s.attachStrip,
    s.promptPreviewEl,
    createEl('div', { class: 'chat__composer' }, [s.textarea, composerActions, s.fileInput]),
  ]);

  s.threadEl = thread;
  s.rootEl = createEl('div', { class: 'chat' }, [convPane, thread]);
  dismissPaneOnOutsideClick(s.rootEl, 'chat--convs-open', '.chat__convs', '.chat__convs-toggle');
  wirePasteAttach(ctx);
  wireDropAttach(ctx, thread);
  ctx.el.append(s.rootEl);

  // Move Chats + Model + New into the 48px #shell-bar header slot on narrow /
  // coarse-landscape screens so mobile Chat collapses from 3 stacked bars to 2
  // (~50px reclaimed), while desktop keeps #shell-quick-nav and full .chat__bar.
  const compactBarQuery = typeof matchMedia === 'function'
    ? matchMedia(COMPACT_LAYOUT_QUERY)
    : { matches: false, addEventListener() {}, removeEventListener() {} };
  s.compactBarQuery = compactBarQuery;
  const syncHeaderPlacement = () => {
    if (!ctx.alive) return;
    if (compactBarQuery.matches) {
      ctx.shell.setHeader([s.convsToggleBtn, s.modelSelect, s.newChatBarBtn]);
    } else {
      ctx.shell.setHeader([]);
      if (s.barEl && s.modelSelect.parentNode !== s.barEl) {
        s.barEl.insertBefore(s.convsToggleBtn, s.readoutBtn);
        s.barEl.insertBefore(s.modelSelect, s.readoutBtn);
        s.barEl.insertBefore(s.newChatBarBtn, s.readoutBtn);
      }
    }
  };
  syncHeaderPlacement();
  compactBarQuery.addEventListener('change', syncHeaderPlacement);
  ctx.onActivate(syncHeaderPlacement);
  ctx.onTeardown(() => {
    compactBarQuery.removeEventListener('change', syncHeaderPlacement);
    ctx.shell.setHeader([]);
  });
}

const ICON_NEW_CHAT =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>'
  + '<path d="M18.375 2.625a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4Z"/></svg>';
const ICON_IMAGE =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>'
  + '<path d="m21 15-5-5L5 21"/></svg>';
const ICON_RENAME =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
const ICON_COPY =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="9" y="9" width="13" height="13" rx="2"/>'
  + '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
const ICON_TRASH =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/>'
  + '<path d="M10 11v6"/><path d="M14 11v6"/></svg>';
const ICON_PROMPT =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const ICON_THINK =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M9 18h6"/><path d="M10 22h4"/>'
  + '<path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.4 1 2.3h6c0-.9.4-1.8 1-2.3A7 7 0 0 0 12 2z"/></svg>';
const ICON_SEND =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
const ICON_STOP =
  '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">'
  + '<rect x="5" y="5" width="14" height="14" rx="2"/></svg>';
const ICON_MIC =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="9" y="2" width="6" height="12" rx="3"/>'
  + '<path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 19v3"/><path d="M8 22h8"/></svg>';

function fillModelSelect(ctx) {
  const s = ctx.state;
  const prev = s.modelSelect.value;
  s.modelSelect.replaceChildren(...s.models.map((m) => {
    const label = s.loadedKnown
      ? `${s.loadedIds.has(m.id) ? '●' : '○'} ${m.id}`
      : m.id;
    return createEl('option', {
      value: m.id,
      title: s.loadedKnown ? (s.loadedIds.has(m.id) ? `${m.id} — loaded` : `${m.id} — not loaded`) : m.id,
    }, [label]);
  }));
  if (prev && s.models.some((m) => m.id === prev)) s.modelSelect.value = prev;
}

async function refreshLoadFields(ctx) {
  const s = ctx.state;
  try {
    const data = await api.adminModelOptions({ signal: ctx.signal });
    if (!ctx.alive) return;
    s.loadFields = Object.fromEntries(Object.entries(data.providers ?? {}).map(
      ([provider, p]) => [provider, (p.fields ?? []).filter((f) => f.load_setting)]));
  } catch {
    return;
  }
  refreshLoadBtn(ctx);
}

async function refreshLoadedIds(ctx, { force = false } = {}) {
  const s = ctx.state;
  try {
    const rows = await ctx.server.getAdminModels({ force, signal: ctx.signal });
    if (!ctx.alive) return;
    s.loadedIds = new Set((rows ?? []).filter((m) => m.loaded).map((m) => m.id));
    s.adminRows = new Map((rows ?? []).map((m) => [m.id, m]));
    s.loadedKnown = true;
  } catch {
    return;
  }
  fillModelSelect(ctx);
  refreshLoadBtn(ctx);
  refreshThinkBtn(ctx);
  priceStagedImages(ctx);
  if (s.activeId) renderMessages(ctx);
}

function refreshLoadBtn(ctx) {
  const s = ctx.state;
  const id = s.modelSelect.value;
  s.loadPanel.refresh();
  const cold = isCold(ctx, id);
  const changed = s.loadPanel.changed();
  const stale = cold ? [] : (s.adminRows.get(id)?.stale_reload_fields ?? []);
  s.loadNowBtn.textContent = cold ? 'Load' : 'Reload';
  s.loadNowBtn.title = cold
    ? 'Load this model now so the first message does not pay for it'
    : changed ? 'Restart this model with the chosen load settings'
      : `Restart this model to apply saved changes (${stale.join(', ')})`;
  s.loadNowBtn.hidden = !((cold || changed || stale.length) && !s.loadNowBtn.dataset.busy);
  s.barEl?.classList.toggle('chat__bar--load-offered', !s.loadNowBtn.hidden);
  paintEngineChip(ctx);
}

function setBarPanelOpen(ctx, open) {
  const s = ctx.state;
  const next = Boolean(open);
  s.barEl?.classList.toggle('chat__bar--panel-open', next);
  s.enginePanelEl.hidden = !next;
  s.engineChip?.setAttribute('aria-expanded', next ? 'true' : 'false');
  s.readoutBtn?.setAttribute('aria-expanded', next ? 'true' : 'false');
  if (next) paintEnginePanel(ctx);
}

function paintEngineChip(ctx) {
  const s = ctx.state;
  const engine = s.adminRows.get(s.modelSelect.value)?.engine;
  const runtime = readFact(engine?.runtime);
  s.engineChip.hidden = !runtime;
  if (runtime) {
    s.engineChip.textContent = runtime;
  } else if (!s.compactBarQuery?.matches) {
    setBarPanelOpen(ctx, false);
  }
  if (!s.enginePanelEl.hidden) paintEnginePanel(ctx);
  paintDecodingChip(ctx);
  paintReadout(ctx);
}

function currentDecodingSummary(ctx) {
  const s = ctx.state;
  const id = s.modelSelect?.value;
  return activeDecodingSummary({
    caps: currentCaps(ctx),
    params: {
      layer_contrast: s.settingsBag.get('layer_contrast'),
      loop_contrast: s.settingsBag.get('loop_contrast'),
    },
    adminRow: id ? s.adminRows?.get(id) ?? null : null,
    thinkingActive: effectiveThinking(ctx),
  });
}

function paintDecodingChip(ctx) {
  const s = ctx.state;
  if (!s.decodingChip) return;
  const { labels, details } = currentDecodingSummary(ctx);
  s.decodingChip.hidden = labels.length === 0;
  if (labels.length > 0) {
    s.decodingChip.textContent = labels.join(' · ');
    s.decodingChip.title = details.join('\n');
  }
}

function paintEnginePanel(ctx) {
  const s = ctx.state;
  const row = s.adminRows.get(s.modelSelect.value);
  const children = [renderEngineCompact(row?.engine)];
  if (row?.provider === 'mlx') {
    const anatomyBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost chat__engine-anatomy-btn',
    }, ['Open Anatomy Explorer']);
    anatomyBtn.addEventListener('click', () => {
      setBarPanelOpen(ctx, false);
      ctx.bus.open('anatomy');
    });
    children.push(createEl('div', { class: 'chat__engine-panel-foot' }, [anatomyBtn]));
  }
  s.enginePanelEl.replaceChildren(...children);
}

function paintReadout(ctx) {
  const s = ctx.state;
  if (!s.readoutBtn || s.readoutQueued) return;
  s.readoutQueued = true;
  queueMicrotask(() => {
    s.readoutQueued = false;
    if (!ctx.alive) return;
    paintReadoutNow(ctx);
  });
}

function paintReadoutNow(ctx) {
  const s = ctx.state;
  if (!s.readoutBtn) return;
  const id = s.modelSelect?.value;
  const row = id ? s.adminRows?.get(id) : null;
  const engine = row?.engine;
  const parts = [];

  const runtime = readFact(engine?.runtime);
  const ctxSelectEl = s.ctxSelectEl && s.ctxSelectEl.isConnected
    ? s.ctxSelectEl
    : (s.ctxSelectEl = s.barEl?.querySelector('.chat__ctx-select') ?? null);
  const chosenCtx = ctxSelectEl && !ctxSelectEl.closest('[hidden]') && ctxSelectEl.value
    ? Number(ctxSelectEl.value) : null;
  const runningCtx = row?.loaded ? contextRunning(row) : null;
  const storedCtx = row?.config?.ctx_size;
  const ceilingCtx = contextCeiling(row);
  const ctxVal = (Number.isFinite(chosenCtx) && chosenCtx > 0 ? chosenCtx : null)
    ?? runningCtx ?? storedCtx ?? ceilingCtx;

  let lastAssistant = null;
  for (let i = (s.messages?.length ?? 0) - 1; i >= 0; i--) {
    const m = s.messages[i];
    if (m.role === 'assistant' && m.stats) { lastAssistant = m; break; }
  }
  const cache = lastAssistant?.stats?.cache;
  const isColdModel = Boolean(id && isCold(ctx, id));
  if (isColdModel) {
    parts.push('cold');
    if (ctxVal) parts.push(`ctx ${formatTokens(ctxVal)}`);
  } else if (lastAssistant?.stats) {
    if (lastAssistant.stats.generation_tps != null) {
      parts.push(`${lastAssistant.stats.generation_tps.toFixed(1)} tok/s`);
    }
    if (cache?.outcome === 'reused' && cache.prompt_tokens > 0) {
      parts.push(`cache ${Math.round((cache.cached_tokens / cache.prompt_tokens) * 100)}%`);
    } else if (cache?.outcome === 'miss') {
      parts.push('cache miss');
    }
    const spec = lastAssistant.stats.speculative;
    if (spec?.acceptance_rate != null) {
      parts.push(`draft ${(spec.acceptance_rate * 100).toFixed(0)}%`);
    } else if (spec?.draft_share != null) {
      parts.push(`draft ${(spec.draft_share * 100).toFixed(0)}%`);
    }
  } else if (ctxVal) {
    parts.push(`ctx ${formatTokens(ctxVal)}`);
  } else if (runtime) {
    parts.push(runtime);
  }

  if (s.presetChip && !s.presetChip.hidden && s.presetChip.textContent) {
    parts.push(`preset: ${s.presetChip.textContent}`);
  }

  const decoding = currentDecodingSummary(ctx);
  if (decoding.labels.length > 0) parts.push(...decoding.labels);

  if (s.systemPrompt || s.systemMedia?.length) {
    parts.push('System prompt');
  }

  const text = parts.join(' · ');
  s.readoutBtn.textContent = text;
  s.readoutBtn.setAttribute('aria-label', `${text}. Tap to toggle load controls and engine details.`);
  syncSettingsBadge(ctx);
}

function syncSettingsBadge(ctx) {
  const s = ctx.state;
  const activeParts = [];
  if (s.appliedPresetIds?.length) activeParts.push(`${s.appliedPresetIds.length} preset${s.appliedPresetIds.length === 1 ? '' : 's'}`);
  if (s.systemPrompt) activeParts.push('system prompt');
  if (s.systemMedia?.length) activeParts.push(`${s.systemMedia.length} system image${s.systemMedia.length === 1 ? '' : 's'}`);
  const paramCount = Object.keys(s.settingsBag?.snapshot?.() ?? {}).length;
  if (paramCount) activeParts.push(`${paramCount} sampler override${paramCount === 1 ? '' : 's'}`);
  const active = activeParts.length > 0;
  ctx.shell.setSettingsBadge(active, active ? `Settings — active: ${activeParts.join(', ')}` : 'Settings');
}

async function loadModelNow(ctx) {
  const s = ctx.state;
  const id = s.modelSelect.value;
  if (!id || s.loadNowBtn.dataset.busy) return;
  if (s.stream || s.remoteGenerating) {
    showStatus(ctx, 'A reply is still being generated — load after it finishes.');
    return;
  }
  s.loadNowBtn.dataset.busy = '1';
  s.loadNowBtn.disabled = true;
  s.modelSelect.disabled = true;
  s.loadPanel.setEnabled(false);
  const choices = s.loadPanel.choicesToSend();
  const stale = !isCold(ctx, id) && (s.adminRows.get(id)?.stale_reload_fields ?? []).length > 0;
  const restarting = !isCold(ctx, id) && (choices != null || stale);
  const chosen = s.loadPanel.describe(choices);
  showStatus(ctx, !restarting ? `Loading ${id}…`
    : choices != null ? `Restarting ${id} with ${chosen || 'auto settings'}…`
      : `Restarting ${id} to apply saved changes…`);
  let summary = null;
  try {
    const result = choices != null
      ? await api.adminReloadModel(id, true, choices)
      : stale ? await api.adminReloadModel(id, true)
        : await api.adminLoadModel(id, true);
    if (!ctx.alive) return;
    if (result?.warm_error) {
      showStatus(ctx, `Loaded, but the warm-up generation failed: ${result.warm_error}`, true);
    } else {
      summary = result?.warm_ms != null
        ? `${id} loaded and warmed in ${(result.warm_ms / 1000).toFixed(1)}s.`
        : `${id} loaded.`;
      showStatus(ctx, summary);
    }
  } catch (err) {
    if (!ctx.alive) return;
    showStatus(ctx, `Load failed: ${err.message}`, true);
  } finally {
    delete s.loadNowBtn.dataset.busy;
    s.loadNowBtn.disabled = false;
    s.modelSelect.disabled = false;
    s.loadPanel.setEnabled(true);
  }
  if (!ctx.alive) return;
  await refreshLoadedIds(ctx, { force: true });
  const running = contextRunning(s.adminRows.get(id));
  if (summary && running && ctx.alive) showStatus(ctx, `${summary} Context ${formatTokens(running)}.`);
}

function switchWarnings(ctx, to) {
  const s = ctx.state;
  const target = s.models.find((m) => m.id === to);
  const caps = target?.capabilities ?? [];
  const lines = [];

  const count = (type) => s.messages.reduce(
    (n, m) => n + (m.content_blocks?.filter((b) => b.type === type).length ?? 0), 0);
  const images = count('image');
  const audio = count('audio');
  const video = count('video');
  const sysImages = s.systemMedia?.length ?? 0;
  if (sysImages && !caps.includes('system_media') && !caps.includes('vision')) {
    lines.push(`This conversation has ${sysImages} system prompt image${sysImages === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot read images.');
  }
  if (images && !caps.includes('vision')) {
    lines.push(`This conversation has ${images} image${images === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot read them.');
  }
  if (audio && !caps.includes('audio')) {
    lines.push(`This conversation has ${audio} audio clip${audio === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot hear them.');
  }
  if (video && !caps.includes('video')) {
    lines.push(`This conversation has ${video} video clip${video === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot watch them.');
  }
  return lines;
}

function showSwitchWarning(ctx, to, lines, onConfirm, onCancel) {
  const s = ctx.state;
  const confirmBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Switch anyway']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Cancel']);
  confirmBtn.addEventListener('click', onConfirm);
  cancelBtn.addEventListener('click', onCancel);
  s.switchWarnEl.replaceChildren(createEl('div', { class: 'chat__switch-warning' }, [
    createEl('div', {}, [`Switching to ${to}:`]),
    ...lines.map((l) => createEl('div', { class: 'chat__switch-line' }, [l])),
    createEl('div', { class: 'chat__switch-actions' }, [cancelBtn, confirmBtn]),
  ]));
  s.switchWarnEl.hidden = false;
}

function clearSwitchWarning(ctx) {
  const el = ctx.state.switchWarnEl;
  if (!el || el.hidden) return;
  el.hidden = true;
  el.replaceChildren();
}

function commitModelSwitch(ctx, to) {
  const s = ctx.state;
  clearSwitchWarning(ctx);
  const removed = droppedNote(s.settingsBag.reconcile(currentModel(ctx)));

  const midReply = Boolean(s.stream) && s.stream.targetConvId === s.activeId;
  s.committedModelId = to;
  closePromptPreview(ctx);
  const cold = isCold(ctx, to);
  const notes = [];
  if (midReply) {
    notes.push(`The reply in progress finishes on the previous model. Your next message ${cold ? 'loads' : 'uses'} ${to}.`);
  } else if (cold) {
    notes.push(`${to} is not loaded — your first message loads it, or press Load to do it now.`);
  }
  if (removed) notes.push(removed);
  if (notes.length || !isGeneratingNote(s.statusEl.textContent)) showStatus(ctx, notes.join(' '));
  if (s.activeId) {
    const convId = s.activeId;
    api.updateConversation(convId, { model_id: to })
      .catch((err) => {
        console.warn('model_id save failed', err);
        if (ctx.alive && s.activeId === convId) {
          showStatus(ctx, `The model choice was not saved (${err.message}). `
            + 'This conversation may reopen on its previous model.', true);
        }
      });
    const conv = s.conversations.find((c) => c.id === s.activeId);
    if (conv) conv.model_id = to;
  }
  drawer.requestRebuild({ force: true });
  refreshThinkBtn(ctx);
  refreshAttachBtn(ctx);
  refreshLoadBtn(ctx);
  priceStagedImages(ctx);
  renderMessages(ctx);
}

function thinkingLabelText(ctx) {
  const s = ctx.state;
  const caps = currentCaps(ctx);
  const thinking = currentThinking(ctx);
  const hasDepth = caps.includes('reasoning_effort') && (thinking?.depth?.values?.length ?? 0) > 0;
  const on = effectiveThinking(ctx);
  const rowDefaults = currentModelRow(ctx)?.sampler_defaults;
  const activeDepth = activeDepthLevel(currentModel(ctx), s.settingsBag.raw(), {
    modelDefaults: { enable_thinking: currentThinkingDefault(ctx) },
    samplerDefaults: rowDefaults ?? null,
  });
  const fmtDepth = (d) => (d ? `${d[0].toUpperCase()}${d.slice(1)}` : '');
  if (!on) return 'Thinking: Off';
  if (hasDepth && activeDepth && !isOffDepth(thinking, activeDepth)) {
    return `Thinking: ${fmtDepth(activeDepth)}`;
  }
  return 'Thinking: On';
}

function refreshThinkBtn(ctx) {
  const s = ctx.state;
  const caps = currentCaps(ctx);
  const thinking = currentThinking(ctx);
  const hasSwitch = caps.includes(PARAM_META.enable_thinking.requiresCap);
  const hasDepth = caps.includes('reasoning_effort') && (thinking?.depth?.values?.length ?? 0) > 0;
  s.thinkBtn.hidden = !(hasSwitch || hasDepth);
  const explicit = s.settingsBag.get('enable_thinking');
  const on = effectiveThinking(ctx);
  const label = thinkingLabelText(ctx);
  s.thinkBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
  s.thinkBtn.setAttribute('aria-label', label);
  s.thinkBtn.title = explicit == null && !s.settingsBag.get('reasoning_effort')
    ? `${label} (model default) — click to change`
    : `${label} — click to change`;
  paintDecodingChip(ctx);
  paintReadout(ctx);
}

function currentModelRow(ctx) {
  const s = ctx.state;
  return s.models.find((m) => m.id === s.modelSelect.value) ?? null;
}

function currentThinking(ctx) { return rowThinking(currentModelRow(ctx)); }
function currentModel(ctx) { return rowModel(currentModelRow(ctx)); }
function currentThinkingDefault(ctx) { return currentModelRow(ctx)?.thinking_default ?? null; }

function currentProvider(ctx) {
  const s = ctx.state;
  return s.adminRows?.get(s.modelSelect.value)?.provider
    ?? currentModelRow(ctx)?.provider
    ?? null;
}

function effectiveThinking(ctx) {
  return !isThinkingOff(currentModel(ctx), ctx.state.settingsBag.raw(), {
    modelDefaults: { enable_thinking: currentThinkingDefault(ctx) },
    samplerDefaults: currentModelRow(ctx)?.sampler_defaults ?? null,
  });
}

// ---------------------------------------------------------------------------
// prompt preview & attach chrome
// ---------------------------------------------------------------------------

async function previewNextPrompt(ctx) {
  const s = ctx.state;
  if (!s.activeId) { showStatus(ctx, 'Start a conversation to preview its prompt.', true); return; }
  const host = s.promptPreviewEl;
  const close = () => closePromptPreview(ctx);
  const draft = s.textarea.value.trim();
  const convId = s.activeId;
  const model = s.modelSelect.value;
  const current = () => ctx.alive && s.activeId === convId && s.modelSelect.value === model;
  const stagedMedia = {
    images: s.pendingImages.length,
    audio: s.pendingAudio.length,
    video: (s.pendingVideo ?? []).length,
  };
  try {
    await Promise.all([
      s.promptSection?.flush?.(),
      s.paramsBinder?.flush?.(),
    ]);
    if (!current()) return;
    const body = await api.previewPrompt(convId, {
      mode: 'append',
      user_content: draft || undefined,
      overrides: { model, ...s.settingsBag.samplerParams(currentModel(ctx)) },
    });
    if (!current()) return;
    paintPromptPreview(host, body, close, { stagedMedia });
  } catch (err) {
    if (current()) paintPromptPreviewError(host, err.message, close);
  }
}

function closePromptPreview(ctx) {
  const host = ctx.state.promptPreviewEl;
  if (!host || host.hidden) return;
  host.hidden = true;
  host.replaceChildren();
}

function formatList(items) {
  if (items.length <= 1) return items[0] ?? '';
  if (items.length === 2) return `${items[0]} or ${items[1]}`;
  return `${items.slice(0, -1).join(', ')} or ${items[items.length - 1]}`;
}

function refreshAttachBtn(ctx) {
  const s = ctx.state;
  const caps = currentCaps(ctx);
  const vision = caps.includes('vision');
  const audio = caps.includes('audio');
  const video = caps.includes('video');
  s.attachBtn.hidden = !(vision || audio || video);
  s.fileInput.accept = [vision && 'image/*', audio && 'audio/*', video && 'video/*']
    .filter(Boolean).join(',');
  const names = [vision && 'images', audio && 'audio', video && 'video'].filter(Boolean);
  const label = names.length ? `Attach ${formatList(names)}` : 'Attach media';
  s.attachBtn.title = label;
  s.attachBtn.setAttribute('aria-label', label);
  if (s.threadEl) {
    s.threadEl.dataset.dropLabel = names.length
      ? `Drop ${formatList(names)} to attach`
      : 'This model takes text only';
  }
}

function currentCaps(ctx) {
  const model = ctx.state.models.find((m) => m.id === ctx.state.modelSelect.value);
  return model?.capabilities ?? [];
}

// ---------------------------------------------------------------------------
// system prompt & presets
// ---------------------------------------------------------------------------

function putSystemPrompt(ctx, docId, value, opts) {
  return ctx.state.docWriter.putSystemPrompt(docId, value, opts);
}

function putSystemMedia(ctx, docId, blocks) {
  const s = ctx.state;
  return s.docWriter.putSystemMedia(docId, blocks).then((saved) => {
    if (ctx.alive && saved && s.activeId === docId) {
      s.systemMedia = saved.system_media ?? [];
      s.promptSection?.refreshMedia?.();
      paintSysPromptChip(ctx);
      s.presetBar.updateProvenance();
    }
    return saved;
  });
}

function setSystemMedia(ctx, blocks, ownerId = ctx.state.activeId) {
  const s = ctx.state;
  const next = Array.isArray(blocks) ? blocks : [];
  if (ownerId === s.activeId) {
    s.systemMedia = next;
    s.promptSection?.refreshMedia?.();
    paintSysPromptChip(ctx);
  }
  if (!ownerId) return;
  putSystemMedia(ctx, ownerId, next);
}

function extractPresetIds(conv) {
  if (Array.isArray(conv?.applied_preset_ids) && conv.applied_preset_ids.length) {
    return conv.applied_preset_ids.filter(Boolean);
  }
  return conv?.applied_preset_id ? [conv.applied_preset_id] : [];
}

function setLocalPresetStack(ctx, ids) {
  const s = ctx.state;
  s.appliedPresetIds = Array.isArray(ids) ? ids.filter(Boolean) : [];
}

function setAppliedPresetStack(ctx, ids) {
  const s = ctx.state;
  s.presetStackVersion = (s.presetStackVersion || 0) + 1;
  setLocalPresetStack(ctx, ids);
  if (!s.activeId) return;
  s.docWriter.setAppliedPreset(s.activeId, s.appliedPresetIds);
}

function setSystemPrompt(ctx, value) {
  const s = ctx.state;
  s.promptSection?.cancel?.();
  const changed = value !== s.systemPrompt;
  s.systemPrompt = value;
  if (!s.activeId) {
    writeDraftPrompt(value);
    return;
  }
  if (!changed) return;
  putSystemPrompt(ctx, s.activeId, value);
}

function buildPromptSection(ctx) {
  const s = ctx.state;
  s.promptSection?.release();
  s.promptSection = createPromptSection(ctx, {
    owner: () => s.activeId,
    get: () => s.systemPrompt,
    set: (v) => {
      s.systemPrompt = v;
      if (!s.activeId) scheduleDraftPromptWrite(v);
    },
    persist: (v, id, opts) => putSystemPrompt(ctx, id, v, opts),
    getMedia: () => s.systemMedia,
    setMedia: (blocks, id) => setSystemMedia(ctx, blocks, id),
    canAttachMedia: () => {
      const caps = currentCaps(ctx);
      return caps.includes('system_media') || caps.includes('vision');
    },
    mediaPlacement: () => {
      const caps = currentCaps(ctx);
      if (caps.includes('system_media')) return 'native';
      if (caps.includes('vision')) return 'first_user';
      return 'none';
    },
    getVision: () => currentVisionGeometry(ctx),
    getImageBudget: () => currentBudgetTokens(ctx),
    onStatus: (text, isError) => showStatus(ctx, text, isError),
    onEdit: () => s.presetBar.updateProvenance(),
    label: 'System prompt for this conversation',
  });
  return s.promptSection;
}

function showStatus(ctx, text, isError = false) {
  const s = ctx.state;
  if (text !== s.thinkEchoText) {
    clearTimeout(s.thinkEchoTimer);
    s.thinkEchoTimer = null;
    s.thinkEchoText = null;
  }
  setStatus(s.statusEl, text, isError);
}

function refuseWhileStreaming(ctx) {
  if (ctx.state.loadingId) {
    showStatus(ctx, 'This conversation is still loading — try again in a moment.');
    return true;
  }
  if (!ctx.state.stream && ctx.state.remoteGenerating) {
    showStatus(ctx, 'This conversation is still generating on the server — press Stop, or wait for it to finish.');
    return true;
  }
  if (!ctx.state.stream) return false;
  showStatus(ctx, 'A response is still streaming — wait for it to finish, or press Stop.');
  return true;
}

function paintSysPromptChip(ctx) {
  const s = ctx.state;
  const chip = s.sysPromptChip;
  if (!chip) return;
  const { prompt, presetName, modified } = s.presetBar.promptState();
  const mediaCount = s.systemMedia?.length ?? 0;

  let label;
  if (!prompt && !mediaCount) label = 'No system prompt';
  else if (!prompt) label = `System media: ${mediaCount} ${mediaCount === 1 ? 'image' : 'images'}`;
  else if (!presetName) label = 'System prompt: custom';
  else label = `System prompt: ${presetName}${modified ? ' (modified)' : ''}`;
  if (prompt && mediaCount) label += ` (+${mediaCount} img)`;

  chip.textContent = label;
  chip.classList.toggle('chat__sysprompt-chip--empty', !prompt && !mediaCount);
  chip.classList.toggle('chat__sysprompt-chip--modified', Boolean(modified));
  const preview = prompt && prompt.length > 300 ? `${prompt.slice(0, 300)}…` : prompt;
  chip.title = prompt
    ? `${label} — click to edit\n\n${preview}`
    : 'No system prompt is in force — click to write one';
  chip.setAttribute('aria-label', prompt
    ? `${label}. Click to edit the system prompt.`
    : 'No system prompt. Click to write one.');
  paintReadout(ctx);
}

// ---------------------------------------------------------------------------
// conversations sidebar
// ---------------------------------------------------------------------------

function renderConvList(ctx) {
  const s = ctx.state;
  if (!s.conversations.length) {
    s.convListEl.replaceChildren(
      createEl('div', { class: 'empty-state' }, ['No conversations yet.']),
    );
    return;
  }
  s.convListEl.replaceChildren(...s.conversations.map((conv) => {
    const isActive = conv.id === s.activeId;
    const title = createEl('button', {
      type: 'button',
      class: 'conv-item__title',
      title: conv.title,
      ...(isActive ? { 'aria-current': 'true' } : {}),
    }, [conv.title]);
    title.addEventListener('dblclick', (e) => {
      e.stopPropagation();
      startRename(ctx, conv, title);
    });
    const ren = createEl('button', {
      type: 'button',
      class: 'btn btn--icon btn--ghost conv-item__edit',
      title: 'Rename', 'aria-label': 'Rename conversation',
    });
    ren.innerHTML = ICON_RENAME;
    ren.addEventListener('click', (e) => {
      e.stopPropagation();
      startRename(ctx, conv, title);
    });
    const copy = createEl('button', {
      type: 'button',
      class: 'btn btn--icon btn--ghost conv-item__clone',
      title: 'Clone conversation', 'aria-label': 'Clone conversation',
    });
    copy.innerHTML = ICON_COPY;
    copy.addEventListener('click', (e) => {
      e.stopPropagation();
      cloneConversation(ctx, conv.id);
    });
    const delBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--icon btn--ghost conv-item__delete',
      title: 'Delete conversation', 'aria-label': 'Delete conversation',
    });
    delBtn.innerHTML = ICON_TRASH;
    const del = armedConfirm(delBtn, () => deleteConversation(ctx, conv.id));
    const item = createEl('div', {
      class: `conv-item${conv.id === s.activeId ? ' conv-item--active' : ''}`,
      dataset: { id: conv.id },
    }, [title, ren, copy, del]);
    item.addEventListener('click', () => {
      selectConversation(ctx, conv.id);
      s.rootEl.classList.remove('chat--convs-open');
    });
    return item;
  }));
}

function startRename(ctx, conv, titleEl) {
  const input = createEl('input', { class: 'input conv-item__rename', value: conv.title });
  const commit = ctx.guard(async () => {
    const next = input.value.trim();
    input.replaceWith(titleEl);
    if (!next || next === conv.title) return;
    try {
      await api.updateConversation(conv.id, { title: next });
      if (!ctx.alive) return;
      conv.title = next;
      renderConvList(ctx);
    } catch (err) {
      showStatus(ctx, `Rename failed: ${err.message}`, true);
    }
  });
  input.addEventListener('blur', commit);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') input.blur();
    if (e.key === 'Escape') { e.preventDefault(); input.value = conv.title; input.blur(); }
  });
  input.addEventListener('click', (e) => e.stopPropagation());
  titleEl.replaceWith(input);
  input.focus();
  input.select();
}

async function newConversation(ctx) {
  const s = ctx.state;
  if (s.newInFlight) return;
  s.newInFlight = true;
  const draft = !s.activeId;
  if (!draft) clearPendingAttachments(ctx);
  try {
    const preset = s.presetBar.presetForNewDoc();
    const carryComposed = !draft && (s.appliedPresetIds.length > 1 || preset?.kind === 'recipe');
    const carryPromptMedia = draft || carryComposed;
    const basePresetParams = preset?.params ? { ...preset.params } : {};
    const carried = carrySamplerParamsForNewDoc(s.settingsBag, currentModel(ctx), basePresetParams);
    const nextIds = carryPromptMedia
      ? [...s.appliedPresetIds]
      : (preset?.id ? [preset.id] : []);
    const conv = await api.createConversation({
      title: 'New conversation',
      model_id: s.modelSelect.value || undefined,
      system_prompt: (carryPromptMedia ? s.systemPrompt : preset?.system_prompt) || undefined,
      system_media: (carryPromptMedia ? s.systemMedia : preset?.system_media)?.length
        ? (carryPromptMedia ? s.systemMedia : preset.system_media)
        : undefined,
      params: carried.params,
      applied_preset_ids: nextIds.length ? nextIds : undefined,
    });
    if (!ctx.alive) return;
    writeDraftPrompt(null);
    s.conversations.unshift(conv);
    await selectConversation(ctx, conv.id, { preserveAttachments: draft });
    if (!draft && !carryComposed && carried.carriedKeys.length > 0 && s.activeId === conv.id) {
      s.carriedBar?.show(`Carried: ${carried.summary}`, () => {
        s.settingsBag.apply(basePresetParams);
        s.paramsBinder?.flush?.();
        drawer.requestRebuild({ force: true });
      });
    }
    s.rootEl.classList.remove('chat--convs-open');
    s.textarea.focus();
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Create failed: ${err.message}`, true);
  } finally {
    s.newInFlight = false;
  }
}

async function deleteConversation(ctx, convId) {
  const s = ctx.state;
  if (s.stream?.targetConvId === convId) {
    const status = await stopGenerate(convId);
    abortStream(ctx, status === null ? ABANDON.TEARDOWN : ABANDON.DELETE);
  }
  try {
    await api.deleteConversation(convId);
  } catch (err) {
    if (err.status === 409) {
      await new Promise((r) => setTimeout(r, 600));
      try {
        await api.deleteConversation(convId);
      } catch (err2) {
        if (ctx.alive) showStatus(ctx, `Delete failed: ${err2.message}`, true);
        return;
      }
    } else {
      if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
      return;
    }
  }
  if (!ctx.alive) return;
  s.conversations = s.conversations.filter((c) => c.id !== convId);
  s.composerDrafts.delete(convId);
  if (s.activeId === convId) {
    abortStream(ctx, ABANDON.DELETE);
    s.textarea.value = '';
    autoGrow(s.textarea);
    s.composerDrafts.delete(NO_DOC);
    clearPendingAttachments(ctx);
    cleanupActiveEditor(ctx);
    s.activeId = null;
    s.messages = [];
    s.systemPrompt = null;
    s.systemMedia = [];
    if (s.conversations.length) await selectConversation(ctx, s.conversations[0].id);
    else {
      setLocalPresetStack(ctx, []);
      s.settingsBag.hydrate(null);
      s.carriedBar?.clear?.();
      refreshThinkBtn(ctx);
      drawer.requestRebuild({ force: true });
      s.presetBar.syncIndicator();
      renderMessages(ctx);
    }
  }
  if (ctx.alive) renderConvList(ctx);
}

async function cloneConversation(ctx, convId) {
  const s = ctx.state;
  if (s.stream?.targetConvId === convId) {
    showStatus(ctx, 'Cannot clone while generation is in progress', true);
    return;
  }
  if (s.cloneInFlight) return;
  s.cloneInFlight = true;
  try {
    showStatus(ctx, 'Cloning conversation…');
    const cloned = await api.cloneConversation(convId);
    if (!ctx.alive) return;
    const listed = await api.listConversations({ signal: ctx.signal }).catch(() => null);
    if (!ctx.alive) return;
    if (listed?.conversations) s.conversations = listed.conversations;
    else s.conversations.unshift(cloned);
    renderConvList(ctx);
    const leaving = Boolean(s.stream?.launched);
    await selectConversation(ctx, cloned.id);
    s.rootEl.classList.remove('chat--convs-open');
    const prevNote = leaving ? s.statusEl.textContent : '';
    showStatus(ctx, prevNote ? `Conversation cloned. ${prevNote}` : 'Conversation cloned.');
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Clone failed: ${err.message}`, true);
  } finally {
    s.cloneInFlight = false;
  }
}

async function selectConversation(ctx, convId, { preserveAttachments = false } = {}) {
  const s = ctx.state;
  if (s.activeId === convId && s.messages.length) return;
  const leaving = s.stream?.launched
    ? (s.conversations.find((c) => c.id === s.stream.targetConvId)?.title || 'That conversation')
    : null;
  if (s.stream) abortStream(ctx, ABANDON.CONVERSATION);
  stopChatSpeech(ctx);
  if (s.micRecorder) cancelChatRecording(ctx);
  stashComposerDraft(ctx);
  s.activeId = convId;
  s.loadingId = convId;
  lsWrite(LAST_CONV_KEY, convId);
  restoreComposerDraft(ctx);
  stopRemoteWatch(ctx);
  if (s.remoteGenerating) {
    s.remoteGenerating = false;
    setSendButton(s, false);
    notifyChatActivity(ctx);
  }
  cleanupActiveEditor(ctx);
  s.msgNodes = new Map();
  if (!preserveAttachments) clearPendingAttachments(ctx);
  closePromptPreview(ctx);
  clearSwitchWarning(ctx);
  s.carriedBar?.clear?.();
  showStatus(ctx, '');
  clearTimeout(s.recoveryTimer);
  clearTimeout(s.resyncTimer);
  s.recoveryTimer = null;
  s.resyncTimer = null;
  // Move active highlight in place when the conversation list is already rendered,
  // avoiding full sidebar teardown + SVG re-parsing on every switch.
  const existingActive = s.convListEl?.querySelector('.conv-item--active');
  const nextRow = s.convListEl?.querySelector(`.conv-item[data-id="${CSS.escape(convId)}"]`);
  if (nextRow) {
    if (existingActive && existingActive !== nextRow) {
      existingActive.classList.remove('conv-item--active');
      existingActive.querySelector('.conv-item__title')?.removeAttribute('aria-current');
    }
    nextRow.classList.add('conv-item--active');
    nextRow.querySelector('.conv-item__title')?.setAttribute('aria-current', 'true');
  } else {
    renderConvList(ctx);
  }
  try {
    const conv = await api.getConversation(convId, { signal: ctx.signal });
    if (!ctx.alive || s.activeId !== convId) return;
    scheduleDraftPromptWrite.cancel();
    writeDraftPrompt(null);
    s.messages = conv.messages ?? [];
    adoptConversationMeta(ctx, conv);
    if (conv.model_id && s.models.some((m) => m.id === conv.model_id)) {
      s.modelSelect.value = conv.model_id;
    }
    refreshThinkBtn(ctx);
    refreshAttachBtn(ctx);
    s.committedModelId = s.modelSelect.value || null;
    const removed = droppedNote(s.settingsBag.reconcile(currentModel(ctx)));
    refreshLoadBtn(ctx);
    drawer.requestRebuild({ force: true });
    s.presetBar.syncIndicator();
    renderMessages(ctx);
    scrollMessages(ctx, true);
    const notes = [removed, leaving && `"${leaving}" keeps generating — it will finish on the server `
      + 'and be there when you come back.'].filter(Boolean);
    if (notes.length) showStatus(ctx, notes.join(' '));
  } catch (err) {
    if (ctx.alive && s.activeId === convId) {
      showStatus(ctx, `Could not load conversation: ${err.message}`, true);
      s.messages = [];
      adoptConversationMeta(ctx, {});
      refreshThinkBtn(ctx);
      renderMessages(ctx);
      drawer.requestRebuild({ force: true });
      s.presetBar.syncIndicator();
    }
  } finally {
    if (s.loadingId === convId) s.loadingId = null;
  }
}

// ---------------------------------------------------------------------------
// store sync + remote-generation lifecycle
// ---------------------------------------------------------------------------

async function resyncMessages(ctx, convId) {
  const s = ctx.state;
  let conv;
  try {
    conv = await api.getConversation(convId, { signal: ctx.signal });
  } catch {
    return 'unknown';
  }
  if (!ctx.alive || s.activeId !== convId || s.stream) return 'unknown';
  mergeServerRows(ctx, conv.messages ?? []);
  setRemoteGenerating(ctx, Boolean(conv.generating));
  return conv.generating ? 'generating' : 'idle';
}

function mergeServerRows(ctx, serverRows) {
  const s = ctx.state;
  const orphanEditor = s.editingId != null && !serverRows.some((r) => r.id === s.editingId)
    ? s.messages.find((m) => m.id === s.editingId) ?? null
    : null;
  s.orphanEditorId = orphanEditor ? orphanEditor.id : null;
  if (orphanEditor) {
    showStatus(ctx, 'The message you are editing was deleted elsewhere — your draft is kept until you cancel or save.', true);
  }
  s.messages = orphanEditor
    ? [...serverRows, orphanEditor].sort((a, b) => a.position - b.position)
    : [...serverRows];
  renderMessages(ctx);
}

function adoptConversationMeta(ctx, conv, { keepPrompt = false, keepPresetStack = false } = {}) {
  const s = ctx.state;
  if (!keepPrompt) {
    s.systemPrompt = conv.system_prompt ?? null;
    s.systemMedia = conv.system_media ?? [];
  }
  if (!keepPresetStack) {
    setLocalPresetStack(ctx, extractPresetIds(conv));
  }
  const lostParams = unrepresentableNote(s.settingsBag.hydrate(conv), 'conversation');
  if (lostParams) showStatus(ctx, lostParams, true);
  setRemoteGenerating(ctx, Boolean(conv.generating));
}

function paintSendBtn(btn, stopping, title) {
  const label = stopping ? 'Stop' : 'Send';
  btn.setAttribute('aria-label', label);
  btn.innerHTML = `${stopping ? ICON_STOP : ICON_SEND}<span class="sr-only">${label}</span>`;
  btn.title = title;
}

function setSendButton(s, remoteGenerating) {
  paintSendBtn(s.sendBtn, remoteGenerating, remoteGenerating
    ? 'Stop the run finishing on the server for this conversation'
    : '');
}

function watchRemoteRun(ctx) {
  const s = ctx.state;
  const convId = s.activeId;
  if (!convId || s.remoteWatch?.convId === convId) return;
  stopRemoteWatch(ctx);
  const watch = { convId, timer: null, delay: REMOTE_WATCH_MIN_MS };
  s.remoteWatch = watch;
  const mine = () => ctx.alive && s.remoteWatch === watch;
  const stillTheQuestion = () => ctx.active && s.activeId === convId && s.remoteGenerating && !s.stream;
  const wait = () => {
    watch.timer = setTimeout(tick, watch.delay);
    watch.delay = Math.min(watch.delay * 2, REMOTE_WATCH_MAX_MS);
  };
  const tick = async () => {
    watch.timer = null;
    if (!mine()) return;
    if (!stillTheQuestion() || document.visibilityState === 'hidden') { s.remoteWatch = null; return; }
    let generating = null;
    try {
      generating = (await api.generationStatus(convId, { signal: ctx.signal })).generating;
    } catch { /* retry */ }
    if (!mine()) return;
    if (!stillTheQuestion()) { s.remoteWatch = null; return; }
    if (generating !== false) { wait(); return; }
    s.remoteWatch = null;
    const state = await resyncMessages(ctx, convId);
    if (state !== 'idle' && ctx.alive && stillTheQuestion()) watchRemoteRun(ctx);
  };
  wait();
}

function stopRemoteWatch(ctx) {
  const watch = ctx.state.remoteWatch;
  if (!watch) return;
  clearTimeout(watch.timer);
  ctx.state.remoteWatch = null;
}

function setRemoteGenerating(ctx, on) {
  const s = ctx.state;
  if (s.activeId) noteRunState(ctx, s.activeId, on);
  if (s.stream && s.stream.targetConvId === s.activeId) return;
  if (s.remoteGenerating !== on) {
    s.remoteGenerating = on;
    notifyChatActivity(ctx);
    setSendButton(s, on);
    if (on) {
      showStatus(ctx, `${GENERATING_PREFIX}…`);
    } else if (isGeneratingNote(s.statusEl.textContent)) {
      showStatus(ctx, '');
    }
  }
  if (on) watchRemoteRun(ctx); else stopRemoteWatch(ctx);
}

function resyncUntilSettled(ctx, convId, delay = 250, attemptsLeft = 4) {
  clearTimeout(ctx.state.resyncTimer);
  ctx.state.resyncTimer = setTimeout(async () => {
    ctx.state.resyncTimer = null;
    if (!ctx.alive || ctx.state.activeId !== convId || ctx.state.stream) return;
    const state = await resyncMessages(ctx, convId);
    if (!ctx.alive || ctx.state.activeId !== convId) return;
    if (state === 'idle') {
      if (ctx.state.statusEl.textContent === 'Stopping…') showStatus(ctx, 'Stopped.');
      return;
    }
    if (attemptsLeft > 0) resyncUntilSettled(ctx, convId, delay * 2, attemptsLeft - 1);
  }, delay);
}

function stopRemote(ctx) {
  const s = ctx.state;
  const convId = s.activeId;
  if (!convId || s.stopRemoteInFlight) return;
  s.stopRemoteInFlight = true;
  showStatus(ctx, 'Stopping…');
  stopGenerate(convId).then((status) => {
    s.stopRemoteInFlight = false;
    if (!ctx.alive || s.activeId !== convId) return;
    if (status === null) {
      showStatus(ctx, 'Could not reach the server to stop it — still generating.', true);
      return;
    }
    setRemoteGenerating(ctx, false);
    if (status === 404) {
      showStatus(ctx, '');
      resyncMessages(ctx, convId);
      return;
    }
    resyncUntilSettled(ctx, convId);
  });
}

const convListFingerprint = (convs) => JSON.stringify(convs.map((c) => [c.id, c.title]));

async function refreshAfterResume(ctx) {
  const s = ctx.state;
  if (s.resumeSync) return;
  s.resumeSync = true;
  try {
    const convId = s.activeId;
    const [presetsChanged, list] = await Promise.all([
      s.presetBar.refresh(),
      api.listConversations({ signal: ctx.signal }).catch(() => null),
    ]);
    if (!ctx.alive) return;
    let docChanged = false;
    if (list?.conversations) {
      const activeRow = list.conversations.find((c) => c.id === convId);
      if (convId && !activeRow && s.activeId === convId && !s.stream) {
        cleanupActiveEditor(ctx);
        s.activeId = null;
        s.messages = [];
        s.systemPrompt = null;
        s.systemMedia = [];
        setLocalPresetStack(ctx, []);
        setRemoteGenerating(ctx, false);
        s.settingsBag.hydrate(null);
        refreshThinkBtn(ctx);
        renderMessages(ctx);
        docChanged = true;
        showStatus(ctx, 'This conversation was deleted elsewhere.');
      }
      const held = s.conversations.find((c) => c.id === convId)?.updated_at;
      const fresh = activeRow?.updated_at;
      const unchanged = Boolean(held && fresh && held === fresh);
      let adopted = unchanged;
      if (convId && activeRow && !unchanged) {
        const stackVerBefore = s.presetStackVersion || 0;
        const conv = await api.getConversation(convId, { signal: ctx.signal }).catch(() => null);
        if (!ctx.alive) return;
        if (conv && s.activeId === convId) {
          docChanged = true;
          const typingPrompt = document.activeElement?.classList.contains('sysprompt-input') ?? false;
          const stackEditedInFlight = (s.presetStackVersion || 0) !== stackVerBefore;
          adoptConversationMeta(ctx, conv, { keepPrompt: typingPrompt, keepPresetStack: stackEditedInFlight });
          const removed = droppedNote(s.settingsBag.reconcile(currentModel(ctx)));
          if (removed) showStatus(ctx, removed);
          refreshThinkBtn(ctx);
          const rowsMerged = !s.stream;
          if (rowsMerged) mergeServerRows(ctx, conv.messages ?? []);
          adopted = !typingPrompt && !stackEditedInFlight && rowsMerged;
        }
      }
      if (activeRow && 'generating' in activeRow && s.activeId === convId) {
        setRemoteGenerating(ctx, Boolean(activeRow.generating));
      }
      const renaming = Boolean(s.convListEl.querySelector('.conv-item__rename'));
      if (!renaming) {
        const before = convListFingerprint(s.conversations);
        s.conversations = list.conversations.map((c) =>
          (c.id === convId && !adopted && held) ? { ...c, updated_at: held } : c);
        if (convListFingerprint(s.conversations) !== before) renderConvList(ctx);
      }
      notifyChatActivity(ctx);
    }
    if (presetsChanged || docChanged) {
      s.presetBar.syncIndicator();
      drawer.requestRebuild();
    }
  } finally {
    s.resumeSync = false;
  }
}

function adoptSavedRows(ctx, rows) {
  const s = ctx.state;
  const savedIds = new Set(rows.map((r) => r.id));
  const minPos = Math.min(...rows.map((r) => r.position));
  s.messages = [
    ...s.messages.filter((m) => m.position < minPos && !savedIds.has(m.id)),
    ...rows,
  ];
}

function regenerate(ctx, msg) {
  const s = ctx.state;
  if (refuseWhileStreaming(ctx)) return;
  s.messages = s.messages.filter((m) => m.position < msg.position);
  renderMessages(ctx);
  scrollMessages(ctx, true);
  startStream(ctx, { mode: 'regenerate', messageId: msg.id });
}

async function deleteMessage(ctx, msg) {
  const s = ctx.state;
  if (refuseWhileStreaming(ctx)) return;
  const convId = s.activeId;
  try {
    await api.deleteMessage(convId, msg.id);
    if (!ctx.alive || s.activeId !== convId) return;
    if (s.statusEl.textContent.startsWith('Delete failed:')) showStatus(ctx, '');
    s.messages = s.messages.filter((m) => m.id !== msg.id);
    renderMessages(ctx);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
    if (ctx.alive) resyncMessages(ctx, convId);
  }
}
