// Chat conversations sidebar, CRUD, store resync, and remote-generation
// watch lifecycle extracted from applets/chat/index.js.

import * as drawer from '../../core/drawer.js';
import { createEl, autoGrow, armedConfirm } from '../../js/utils.js';
import { STORAGE_KEYS, lsWrite } from '../../js/storage.js';
import { api } from '../../js/api.js';
import { stopGenerate } from '../../js/streaming.js';
import { unrepresentableNote } from '../../js/settings.js';
import { stopChatSpeech, cancelChatRecording } from './voice.js';
import { clearPendingAttachments } from './attachments.js';
import { renderMessages, scrollMessages, cleanupActiveEditor } from './thread.js';
import { ABANDON, GENERATING_PREFIX, isGeneratingNote, abortStream, dropIfSilent } from './stream.js';
import { refreshLoadBtn, clearSwitchWarning, refreshThinkBtn, currentModel } from './model-bar.js';

export const LAST_CONV_KEY = STORAGE_KEYS.CHAT_LAST_CONVERSATION;
const REMOTE_WATCH_MIN_MS = 1500;
const REMOTE_WATCH_MAX_MS = 25000;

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

const convListFingerprint = (convs) => JSON.stringify(convs.map((c) => [c.id, c.title]));

export function renderConvList(ctx) {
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

export function startRename(ctx, conv, titleEl) {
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
      ctx.chat.showStatus(`Rename failed: ${err.message}`, true);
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

export async function newConversation(ctx) {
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
    const carried = s.docSettings.carryForNewDoc({ basePresetParams, apply: false, showBar: false });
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
    ctx.chat.writeDraftPrompt(null);
    s.conversations.unshift(conv);
    await selectConversation(ctx, conv.id, { preserveAttachments: draft });
    if (!draft && !carryComposed && carried.carriedKeys.length > 0 && s.activeId === conv.id) {
      s.docSettings.showCarriedBar(carried, basePresetParams, {
        onAfterReset: () => s.paramsBinder?.flush?.(),
      });
    }
    s.rootEl.classList.remove('chat--convs-open');
    s.textarea.focus();
  } catch (err) {
    if (ctx.alive) ctx.chat.showStatus(`Create failed: ${err.message}`, true);
  } finally {
    s.newInFlight = false;
  }
}

export async function deleteConversation(ctx, convId) {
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
        if (ctx.alive) ctx.chat.showStatus(`Delete failed: ${err2.message}`, true);
        return;
      }
    } else {
      if (ctx.alive) ctx.chat.showStatus(`Delete failed: ${err.message}`, true);
      return;
    }
  }
  if (!ctx.alive) return;
  s.conversations = s.conversations.filter((c) => c.id !== convId);
  s.composerDrafts.delete(convId);
  s.scheduleDraftSave?.();
  if (s.activeId === convId) {
    abortStream(ctx, ABANDON.DELETE);
    s.textarea.value = '';
    autoGrow(s.textarea);
    s.composerDrafts.delete(ctx.chat.NO_DOC);
    clearPendingAttachments(ctx);
    cleanupActiveEditor(ctx);
    s.activeId = null;
    s.messages = [];
    s.systemPrompt = null;
    s.systemMedia = [];
    if (s.conversations.length) await selectConversation(ctx, s.conversations[0].id);
    else {
      setRemoteGenerating(ctx, false);
      ctx.chat.setLocalPresetStack([]);
      s.docSettings.clearNoDocument();
      refreshThinkBtn(ctx);
      drawer.requestRebuild({ force: true });
      renderMessages(ctx);
    }
  }
  if (ctx.alive) renderConvList(ctx);
}

export async function cloneConversation(ctx, convId) {
  const s = ctx.state;
  if (s.stream?.targetConvId === convId) {
    ctx.chat.showStatus('Cannot clone while generation is in progress', true);
    return;
  }
  if (s.cloneInFlight) return;
  s.cloneInFlight = true;
  try {
    ctx.chat.showStatus('Cloning conversation…');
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
    ctx.chat.showStatus(prevNote ? `Conversation cloned. ${prevNote}` : 'Conversation cloned.');
  } catch (err) {
    if (ctx.alive) ctx.chat.showStatus(`Clone failed: ${err.message}`, true);
  } finally {
    s.cloneInFlight = false;
  }
}

export async function selectConversation(ctx, convId, { preserveAttachments = false } = {}) {
  const s = ctx.state;
  if (s.activeId === convId && s.messages.length) return;
  const leaving = s.stream?.launched
    ? (s.conversations.find((c) => c.id === s.stream.targetConvId)?.title || 'That conversation')
    : null;
  if (s.stream) abortStream(ctx, ABANDON.CONVERSATION);
  stopChatSpeech(ctx);
  if (s.micRecorder) cancelChatRecording(ctx);
  ctx.chat.stashComposerDraft();
  s.activeId = convId;
  s.loadingId = convId;
  s.loadFailedId = null;
  lsWrite(LAST_CONV_KEY, convId);
  ctx.chat.restoreComposerDraft();
  stopRemoteWatch(ctx);
  if (s.remoteGenerating) {
    s.remoteGenerating = false;
    ctx.chat.setSendButton(false);
    ctx.chat.notifyChatActivity();
  }
  cleanupActiveEditor(ctx);
  s.msgNodes = new Map();
  if (!preserveAttachments) clearPendingAttachments(ctx);
  ctx.chat.closePromptPreview();
  clearSwitchWarning(ctx);
  s.carriedBar?.clear?.();
  ctx.chat.showStatus('');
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
    ctx.chat.cancelDraftPromptWrite();
    ctx.chat.writeDraftPrompt(null);
    s.messages = conv.messages ?? [];
    adoptConversationMeta(ctx, conv);
    if (conv.model_id && s.models.some((m) => m.id === conv.model_id)) {
      s.modelSelect.value = conv.model_id;
    }
    refreshThinkBtn(ctx);
    ctx.chat.refreshAttachBtn();
    s.committedModelId = s.modelSelect.value || null;
    const { note: removed } = s.docSettings.reconcile(currentModel(ctx), { silent: true });
    refreshLoadBtn(ctx);
    drawer.requestRebuild({ force: true });
    s.presetBar.syncIndicator();
    renderMessages(ctx);
    scrollMessages(ctx, true);
    const notes = [removed, leaving && `"${leaving}" keeps generating — it will finish on the server `
      + 'and be there when you come back.'].filter(Boolean);
    if (notes.length) ctx.chat.showStatus(notes.join(' '));
    ctx.chat.warmSoon();
  } catch (err) {
    if (ctx.alive && s.activeId === convId) {
      s.loadFailedId = convId;
      ctx.chat.showStatus(`Could not load conversation: ${err.message}`, true);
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

export async function resyncMessages(ctx, convId) {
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

export function mergeServerRows(ctx, serverRows) {
  const s = ctx.state;
  const orphanEditor = s.editingId != null && !serverRows.some((r) => r.id === s.editingId)
    ? s.messages.find((m) => m.id === s.editingId) ?? null
    : null;
  s.orphanEditorId = orphanEditor ? orphanEditor.id : null;
  if (orphanEditor) {
    ctx.chat.showStatus('The message you are editing was deleted elsewhere — your draft is kept until you cancel or save.', true);
  }
  s.messages = orphanEditor
    ? [...serverRows, orphanEditor].sort((a, b) => a.position - b.position)
    : [...serverRows];
  renderMessages(ctx);
}

export function adoptConversationMeta(ctx, conv, { keepPrompt = false, keepPresetStack = false } = {}) {
  const s = ctx.state;
  if (!keepPrompt) {
    s.systemPrompt = conv.system_prompt ?? null;
    s.systemMedia = conv.system_media ?? [];
  }
  if (!keepPresetStack) {
    ctx.chat.setLocalPresetStack(ctx.chat.extractPresetIds(conv));
  }
  const lostParams = unrepresentableNote(s.settingsBag.hydrate(conv), 'conversation');
  if (lostParams) ctx.chat.showStatus(lostParams, true);
  setRemoteGenerating(ctx, Boolean(conv.generating));
}

export function watchRemoteRun(ctx) {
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

export function stopRemoteWatch(ctx) {
  const watch = ctx.state.remoteWatch;
  if (!watch) return;
  clearTimeout(watch.timer);
  ctx.state.remoteWatch = null;
}

export function setRemoteGenerating(ctx, on) {
  const s = ctx.state;
  if (s.activeId) ctx.chat.noteRunState(s.activeId, on);
  if (s.stream && s.stream.targetConvId === s.activeId) {
    // The server says this run is over while a stream is still held: either
    // the last bytes are in flight, or iOS froze the connection and they never
    // arrive. dropIfSilent tells the two apart.
    if (!on) dropIfSilent(ctx, s.stream);
    return;
  }
  if (s.remoteGenerating !== on) {
    s.remoteGenerating = on;
    ctx.chat.notifyChatActivity();
    ctx.chat.setSendButton(on);
    if (on) {
      ctx.chat.showStatus(`${GENERATING_PREFIX}…`);
    } else if (isGeneratingNote(s.statusEl.textContent)) {
      ctx.chat.showStatus('');
    }
  }
  if (on) watchRemoteRun(ctx); else stopRemoteWatch(ctx);
}

export function resyncUntilSettled(ctx, convId, delay = 250, attemptsLeft = 4) {
  clearTimeout(ctx.state.resyncTimer);
  ctx.state.resyncTimer = setTimeout(async () => {
    ctx.state.resyncTimer = null;
    if (!ctx.alive || ctx.state.activeId !== convId || ctx.state.stream) return;
    const state = await resyncMessages(ctx, convId);
    if (!ctx.alive || ctx.state.activeId !== convId) return;
    if (state === 'idle') {
      if (ctx.state.statusEl.textContent === 'Stopping…') ctx.chat.showStatus('Stopped.');
      return;
    }
    if (attemptsLeft > 0) resyncUntilSettled(ctx, convId, delay * 2, attemptsLeft - 1);
  }, delay);
}

export function stopRemote(ctx) {
  const s = ctx.state;
  const convId = s.activeId;
  if (!convId || s.stopRemoteInFlight) return;
  s.stopRemoteInFlight = true;
  ctx.chat.showStatus('Stopping…');
  stopGenerate(convId).then((status) => {
    s.stopRemoteInFlight = false;
    if (!ctx.alive || s.activeId !== convId) return;
    if (status === null) {
      ctx.chat.showStatus('Could not reach the server to stop it — still generating.', true);
      return;
    }
    setRemoteGenerating(ctx, false);
    if (status === 404) {
      ctx.chat.showStatus('');
      resyncMessages(ctx, convId);
      return;
    }
    resyncUntilSettled(ctx, convId);
  });
}

export async function refreshAfterResume(ctx) {
  const s = ctx.state;
  if (s.resumeSync) return;
  s.resumeSync = true;
  try {
    const convId = s.activeId;
    if (convId && s.loadFailedId === convId) {
      await selectConversation(ctx, convId, { preserveAttachments: true });
      if (!ctx.alive) return;
    }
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
        ctx.chat.setLocalPresetStack([]);
        setRemoteGenerating(ctx, false);
        s.settingsBag.hydrate(null);
        refreshThinkBtn(ctx);
        renderMessages(ctx);
        docChanged = true;
        ctx.chat.showStatus('This conversation was deleted elsewhere.');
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
          s.loadFailedId = null;
          const typingPrompt = document.activeElement?.classList.contains('sysprompt-input') ?? false;
          const stackEditedInFlight = (s.presetStackVersion || 0) !== stackVerBefore;
          adoptConversationMeta(ctx, conv, { keepPrompt: typingPrompt, keepPresetStack: stackEditedInFlight });
          s.docSettings.reconcile(currentModel(ctx));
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
      ctx.chat.notifyChatActivity();
    }
    if (presetsChanged || docChanged) {
      s.presetBar.syncIndicator();
      drawer.requestRebuild();
    }
  } finally {
    s.resumeSync = false;
  }
}
