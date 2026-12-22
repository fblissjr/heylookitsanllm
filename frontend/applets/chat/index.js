// Chat applet: conversations sidebar, streaming thread, voice mode, isolated
// SettingsBag, reactive server residency, keepAlive suspend/activate, and
// cross-applet handoffs (Chat -> Loom, Chat -> Anatomy, Embeddings/Anatomy -> Chat).

import { createApplet } from '../../core/applet.js';
import { createDocumentSettings } from '../../core/ui/document-settings.js';
import { createModelPicker } from '../../core/ui/model-picker.js';
import * as drawer from '../../core/drawer.js';
import { createEl, autoGrow, createUnloadGuard, debounce, setStatus, dismissPaneOnOutsideClick } from '../../js/utils.js';
import { STORAGE_KEYS, lsRead, lsWrite } from '../../js/storage.js';
import { api } from '../../js/api.js';
import { isSttModel, isTtsModel, createPcmStreamPlayer } from '../../js/audio-client.js';
import {
  PARAM_META,
  defaultDepthIsOff, defaultOnDepthLevel, isOffDepth,
  isThinkingOff, documentScopeNote,
} from '../../js/settings.js';
import { buildPrefixSnapshotPanel } from '../../js/model-config.js';
import { paintPresetChip } from '../../js/preset-bar.js';
import { readVisionGeometry } from '../../js/image-prep.js';
import { createPromptSection } from '../../js/prompt-section.js';
import { createDocumentWriter } from '../../js/document-writer.js';
import { createLoadPanel } from '../../js/load-panel.js';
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
  ABANDON, isCold, abortStream,
  send, startStream, paintStream, stopStream,
} from './stream.js';
import {
  fillModelSelect, refreshLoadFields, refreshLoadedIds, refreshLoadBtn,
  setBarPanelOpen, paintEngineChip, paintEnginePanel,
  paintReadout, loadModelNow, switchWarnings, showSwitchWarning,
  clearSwitchWarning, commitModelSwitch, refreshThinkBtn,
  currentModelRow, currentThinking, currentModel,
  currentProvider, effectiveThinking, thinkingLabelText, currentDecodingSummary,
} from './model-bar.js';
import {
  LAST_CONV_KEY, renderConvList, newConversation, selectConversation,
  resyncMessages, stopRemoteWatch, stopRemote, refreshAfterResume,
} from './sidebar.js';
import { cancelWarm, touchesPrompt, warmSoon } from './warm.js';

const DRAFT_PROMPT_KEY = STORAGE_KEYS.CHAT_DRAFT_PROMPT;
const PAINT_INTERVAL_MS = 66;
const DRAFTS_KEY = STORAGE_KEYS.CHAT_COMPOSER_DRAFTS;
const NO_DOC = ''; // composer draft with no conversation yet; a string, so the map stores as JSON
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

// iOS discards a background tab without warning, so unsent text is mirrored to
// browser storage as it is typed and on hide.
function saveComposerDrafts(ctx) {
  const s = ctx.state;
  stashComposerDraft(ctx);
  lsWrite(DRAFTS_KEY, s.composerDrafts.size ? JSON.stringify([...s.composerDrafts]) : null);
}

function readComposerDrafts() {
  try {
    const rows = JSON.parse(lsRead(DRAFTS_KEY) ?? '[]');
    return new Map(rows.filter((r) => typeof r?.[0] === 'string' && typeof r?.[1] === 'string'));
  } catch {
    return new Map();
  }
}

// The open document's id for a WRITE: none while its load has failed, since
// what the page shows is then a blank and not the document.
function savableId(ctx) {
  const s = ctx.state;
  return s.loadFailedId && s.loadFailedId === s.activeId ? null : s.activeId;
}

function refuseUnloaded(ctx, docId) {
  if (!docId || ctx.state.loadFailedId !== docId) return false;
  showStatus(ctx, 'This conversation did not load, so nothing was saved to it. Press Retry first.', true);
  return true;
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
    s.imageBudget = null; // tokens per attached picture; null = the model's own size
    s.appliedPresetIds = [];
    s.stream = null;
    s.editingId = null;
    s.msgNodes = new Map();
    s.composerDrafts = readComposerDrafts();
    s.loadFailedId = null;
    s.docSettings = createDocumentSettings(ctx, {
      noun: 'conversation',
      docId: () => s.activeId,
      getModelRow: () => currentModelRow(ctx),
      getAdminRow: () => s.adminRows.get(s.modelSelect.value) ?? null,
      getPrompt: () => s.systemPrompt,
      setPrompt: (v) => setSystemPrompt(ctx, v),
      getMedia: () => s.systemMedia,
      setMedia: (blocks) => setSystemMedia(ctx, blocks),
      getStack: () => s.appliedPresetIds,
      setStack: (ids) => setAppliedPresetStack(ctx, ids),
      onStatus: (text, isError) => showStatus(ctx, text, isError),
      onIndicator: (info) => { paintPresetChip(s.presetChip, info); paintSysPromptChip(ctx); },
      onBagChange: ctx.guard(() => refreshThinkBtn(ctx)),
    });
    s.settingsBag = s.docSettings.bag;
    s.presetBar = s.docSettings.presetBar;
    s.carriedBar = s.docSettings.carriedBar;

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
      refreshAttachBtn: () => refreshAttachBtn(ctx),
      writeDraftPrompt,
      cancelDraftPromptWrite: () => scheduleDraftPromptWrite.cancel(),
      stashComposerDraft: () => stashComposerDraft(ctx),
      restoreComposerDraft: () => restoreComposerDraft(ctx),
      saveComposerDrafts: () => saveComposerDrafts(ctx),
      retryLoad: () => selectConversation(ctx, s.activeId, { preserveAttachments: true }),
      setLocalPresetStack: (ids) => setLocalPresetStack(ctx, ids),
      extractPresetIds,
      putSystemPrompt: (docId, value, opts) => putSystemPrompt(ctx, docId, value, opts),
      renderConvList: () => renderConvList(ctx),
      noteRunState: (convId, gen) => noteRunState(ctx, convId, gen),
      notifyChatActivity: () => notifyChatActivity(ctx),
      paintSendBtn,
      setSendButton: (remoteGenerating) => setSendButton(s, remoteGenerating),
      refreshLoadedIds: (opts) => refreshLoadedIds(ctx, opts),
      warmSoon: () => warmSoon(ctx),
      adoptSavedRows: (rows) => adoptSavedRows(ctx, rows),
      adoptPresetIds: (conv) => setLocalPresetStack(ctx, extractPresetIds(conv)),
    };

    buildSkeleton(ctx);

    s.presetBar.refresh().then(() => { if (ctx.alive) s.presetBar.syncIndicator(); });

    const saveConversation = async (id, body, opts) => {
      const saved = await api.updateConversation(id, body, opts);
      if (ctx.alive && s.activeId === id && touchesPrompt(body)) warmSoon(ctx);
      return saved;
    };
    s.docWriter = createDocumentWriter({
      update: saveConversation,
      onError: (msg) => showStatus(ctx, msg, true),
    });
    s.paint = ctx.throttleTime(() => paintStream(ctx), PAINT_INTERVAL_MS);
    s.scheduleDraftSave = debounce(() => saveComposerDrafts(ctx), 400);
    s.setUnloadGuard = createUnloadGuard(ctx);

    const unregisterSettings = ctx.shell.registerDrawer({
      bag: s.settingsBag,
      ...s.docSettings.drawerProps(),
      samplers: 'enabled',
      scope: () => documentScopeNote('conversation', Boolean(s.activeId)),
      onOpen: s.presetBar.onDrawerOpen,
      onClose: () => {
        s.promptSection?.release?.();
        s.promptSection = null;
      },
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
      activeId: () => savableId(ctx),
      updateDoc: saveConversation,
      onError: (err) => showStatus(ctx, `Settings save failed: ${err.message}`, true),
      onHide: ctx.onHide,
    });
    ctx.onTeardown(s.paramsBinder);
    ctx.onTeardown(() => {
      scheduleDraftPromptWrite.flush();
      s.scheduleDraftSave.cancel();
      saveComposerDrafts(ctx);
      cancelWarm(ctx);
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
      s.scheduleDraftSave.cancel();
      saveComposerDrafts(ctx);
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
      s.modelPicker?.setLoadedState(s.loadedIds, true);
      if (ctx.active && s.models.length) {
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
      // Before the picker fills: with no conversation it starts on the loaded model.
      ctx.server.getAdminModels({ signal: ctx.signal }).catch(() => []),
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
      // Text typed before any conversation existed: put it back first, so the
      // select below carries it along instead of clearing it.
      restoreComposerDraft(ctx);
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
    if (!s.activeId) restoreComposerDraft(ctx);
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

  s.modelPicker = createModelPicker({
    server: ctx.server,
    attrs: { title: 'Model' },
    filter: (m) => !m.engine?.embedding && !m.engine?.audio,
    showLoadedDot: true,
    signal: ctx.signal,
    autoSubscribe: false,
  });
  s.modelSelect = s.modelPicker.el;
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

  s.statusEl = createEl('div', { class: 'chat__status', role: 'status' });
  s.switchWarnEl = createEl('div', { class: 'chat__status chat__switch-host', role: 'status', hidden: true });

  const isTouch = ctx.shell.isTouch();
  s.textarea = createEl('textarea', {
    rows: 1,
    enterkeyhint: isTouch ? 'enter' : 'send',
    placeholder: isTouch ? 'Message…' : 'Message… (Enter to send)',
  });
  s.textarea.addEventListener('input', () => { autoGrow(s.textarea); s.scheduleDraftSave?.(); });
  s.textarea.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
    if (ctx.shell.isTouch()) return;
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
      const target = document.querySelector('.drawer .sysprompt-card__preview') || document.querySelector('.drawer .sysprompt-input');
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
  const syncHeaderPlacement = () => {
    if (!ctx.alive) return;
    if (ctx.shell.isCompact()) {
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
  ctx.shell.onLayoutChange(syncHeaderPlacement, { signal: ctx.signal });
  ctx.onActivate(syncHeaderPlacement);
  ctx.onTeardown(() => {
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
  if (refuseUnloaded(ctx, docId)) return Promise.resolve();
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
  if (!ownerId || refuseUnloaded(ctx, ownerId)) return;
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
  if (!s.activeId || refuseUnloaded(ctx, s.activeId)) return;
  s.docWriter.setAppliedPreset(s.activeId, s.appliedPresetIds);
}

function setSystemPrompt(ctx, value) {
  const s = ctx.state;
  s.promptSection?.cancel?.();
  const changed = value !== s.systemPrompt;
  s.systemPrompt = value;
  if (!s.activeId) {
    writeDraftPrompt(value);
    if (changed) warmSoon(ctx);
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
      if (s.activeId) return;
      scheduleDraftPromptWrite(v);
      warmSoon(ctx);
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
    // Prompt pictures store no budget of their own, so only a model that sizes by
    // pixels can honour one.
    getImageBudget: () => (readVisionGeometry(currentVisionGeometry(ctx)).supportedSoftTokens
      ? null : currentBudgetTokens(ctx)),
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
  // Compact layout keeps status to one line; an error keeps all of its text.
  s.statusEl.classList.toggle('chat__status--error', Boolean(isError && text));
}

function refuseWhileStreaming(ctx) {
  if (ctx.state.activeId && ctx.state.loadFailedId === ctx.state.activeId) {
    showStatus(ctx, 'This conversation did not load. Press Retry before sending.', true);
    return true;
  }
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
    warmSoon(ctx);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
    if (ctx.alive) resyncMessages(ctx, convId);
  }
}
