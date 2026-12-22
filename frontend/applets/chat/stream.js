// Chat send + server-side streaming lifecycle (POST /v1/conversations/{id}/generate).

import { createEl, autoGrow } from '../../js/utils.js';
import { STORAGE_KEYS, lsWrite } from '../../js/storage.js';
import { api } from '../../js/api.js';
import { streamGenerate, stopGenerate, endReasoningGenerate } from '../../js/streaming.js';
import { MarkdownStream, appendPlainText } from '../../js/markdown-stream.js';
import * as drawer from '../../core/drawer.js';
import { stopChatSpeech, cancelChatRecording, speakChatMessage } from './voice.js';
import { ATTACH_KINDS, buildContentBlocks, renderAttachStrip } from './attachments.js';
import {
  buildThinkingEl, formatThinkingSummary, renderMessages, scrollMessages, followingTail, pinToTail, syncJumpBottomBtn,
} from './thread.js';

const LAST_CONV_KEY = STORAGE_KEYS.CHAT_LAST_CONVERSATION;
export const GENERATING_PREFIX = 'Still generating on the server';
const INTERRUPTED = 'Connection interrupted';
export const isGeneratingNote = (text) => text.startsWith(GENERATING_PREFIX);

export const ABANDON = Object.freeze({
  TEARDOWN: 'teardown',
  CONVERSATION: 'switch-conversation',
  DELETE: 'delete',
});

const ABANDON_RANK = Object.freeze({
  [ABANDON.TEARDOWN]: 0,
  [ABANDON.CONVERSATION]: 1,
  [ABANDON.DELETE]: 2,
});

export function isCold(ctx, id) {
  const s = ctx.state;
  return Boolean(s.loadedKnown && id && !s.loadedIds.has(id));
}

// A held stream with no bytes for this long is a dead connection: the server
// pings every few seconds from the response headers on (KEEPALIVE_INTERVAL_S).
const SILENT_STREAM_MS = 30000;
const PING_GRACE_MS = 7000; // longer than one ping interval, so a live stream always answers
const LAST_BYTES_MS = 1500; // the run is known to be over: only bytes in flight are left

// Give up on the CONNECTION, never on the run: finishGenerate then asks the
// server, which has the reply or is still writing it.
function dropConnection(ctx, stream) {
  if (ctx.state.stream !== stream || !stream.launched) return;
  stream.controller.abort();
}

// Drop `stream` unless something arrives on it within the grace.
export function dropIfSilent(ctx, stream, graceMs = PING_GRACE_MS) {
  if (!stream.activity || stream.graceTimer) return;
  const seen = stream.activity;
  stream.graceTimer = setTimeout(() => {
    stream.graceTimer = null;
    if (stream.activity === seen) dropConnection(ctx, stream);
  }, graceMs);
}

function watchSilence(ctx, stream) {
  let seen = -1;
  let since = 0;
  stream.silenceTimer = setInterval(() => {
    // Nothing before the headers (a cold model load) and nothing while hidden:
    // a background tab is allowed to be paused.
    if (!stream.activity || document.visibilityState === 'hidden' || stream.activity !== seen) {
      seen = stream.activity;
      since = performance.now();
      return;
    }
    if (performance.now() - since >= SILENT_STREAM_MS) dropConnection(ctx, stream);
  }, 5000);
}

function abandonNote() {
  return `${GENERATING_PREFIX} — reply will appear when done.`;
}

export function abortStream(ctx, reason = ABANDON.TEARDOWN) {
  const stream = ctx.state.stream;
  if (!stream) return;
  const held = ABANDON_RANK[stream.abandonReason] ?? -1;
  if ((ABANDON_RANK[reason] ?? 0) >= held) stream.abandonReason = reason;
  stream.controller.abort();
}

/** What the first send creates the conversation from (a warm prefills the same). */
export function draftConversation(ctx) {
  const s = ctx.state;
  return {
    model_id: s.modelSelect.value || undefined,
    system_prompt: s.systemPrompt,
    system_media: s.systemMedia?.length ? [...s.systemMedia] : undefined,
    params: s.settingsBag.snapshot(),
    applied_preset_ids: s.appliedPresetIds?.length ? [...s.appliedPresetIds] : undefined,
  };
}

export async function send(ctx) {
  const s = ctx.state;
  const text = s.textarea.value.trim();
  const images = s.pendingImages;
  const audio = s.pendingAudio;
  const video = s.pendingVideo ?? [];
  if (!text && !images.length && !audio.length && !video.length) return;
  stopChatSpeech(ctx);
  if (s.voice?.autoSpeak && s.ttsModels?.length) s.ttsPlayer?.unlock?.();
  if (s.micRecorder) cancelChatRecording(ctx);
  if (ctx.chat.refuseWhileStreaming()) return;
  if (!s.modelSelect.value) {
    ctx.chat.showStatus('No models available.', true);
    return;
  }
  if (s.committedModelId && s.modelSelect.value !== s.committedModelId) {
    ctx.chat.commitModelSwitch(s.modelSelect.value);
  }
  const caps = ctx.chat.currentCaps();
  if (images.length && !caps.includes('vision')) {
    ctx.chat.showStatus('This model does not take images -- remove them or switch models.', true);
    return;
  }
  if (audio.length && !caps.includes('audio')) {
    ctx.chat.showStatus('This model does not take audio -- remove it or switch models.', true);
    return;
  }
  if (video.length && !caps.includes('video')) {
    ctx.chat.showStatus('This model does not take video -- remove it or switch models.', true);
    return;
  }

  const title = (text || (video.length ? 'Video message' : audio.length ? 'Audio message' : 'Image message')).slice(0, 50);
  s.textarea.value = '';
  s.composerDrafts.delete(s.activeId ?? ctx.chat.NO_DOC);
  ctx.chat.saveComposerDrafts();
  autoGrow(s.textarea);
  s.pendingImages = [];
  s.pendingAudio = [];
  s.pendingVideo = [];
  renderAttachStrip(ctx);
  ctx.chat.showStatus('');
  ctx.chat.closePromptPreview();
  ctx.state.carriedBar?.clear?.();
  let home = s.activeId ?? null;
  const draftCreate = home ? null : draftConversation(ctx);
  const revokeAll = () => {
    for (const img of images) { if (img.previewUrl) URL.revokeObjectURL(img.previewUrl); }
    for (const clip of audio) { if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl); }
    for (const clip of video) { if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl); }
  };

  try {
    const content = (images.length || audio.length || video.length)
      ? await buildContentBlocks(text, images, audio, video) : text;
    if (!ctx.alive) {
      revokeAll();
      return;
    }
    if (!home) {
      const promptBeforeCreate = draftCreate.system_prompt;
      const conv = await api.createConversation({
        title,
        model_id: draftCreate.model_id,
        system_prompt: promptBeforeCreate || undefined,
        system_media: draftCreate.system_media,
        params: draftCreate.params,
        applied_preset_ids: draftCreate.applied_preset_ids,
      });
      if (!ctx.alive) {
        revokeAll();
        return;
      }
      home = conv.id;
      ctx.chat.writeDraftPrompt(null);
      s.conversations.unshift(conv);
      ctx.chat.renderConvList();
      if (s.activeId) {
        // User opened another conversation while attachments encoded or
        // createConversation was in flight; do not overwrite it or write its
        // prompt onto the new one.
        await api.addMessage(conv.id, { role: 'user', content });
        revokeAll();
        if (ctx.alive) {
          ctx.chat.showStatus('Your message was saved to the new conversation you left, '
            + 'but no reply was started — switch back and regenerate if you still want one.');
        }
        return;
      }
      ctx.chat.adoptPresetIds(conv);
      s.systemMedia = conv.system_media ?? [];
      s.activeId = conv.id;
      s.settingsBag.markStored(draftCreate.params);
      lsWrite(LAST_CONV_KEY, conv.id);
      s.messages = [];
      if (s.systemPrompt !== promptBeforeCreate) {
        ctx.chat.putSystemPrompt(conv.id, s.systemPrompt);
      } else {
        s.systemPrompt = conv.system_prompt ?? null;
      }
      drawer.requestRebuild({ force: true });
      s.presetBar.syncIndicator();
      ctx.chat.renderConvList();
    } else {
      const conv = s.conversations.find((c) => c.id === home);
      if (s.activeId === home && conv && conv.title === 'New conversation' && !s.messages.length) {
        const prevTitle = conv.title;
        conv.title = title;
        api.updateConversation(home, { title: conv.title }).catch((err) => {
          conv.title = prevTitle;
          if (ctx.alive) {
            ctx.chat.renderConvList();
            ctx.chat.showStatus(`Could not save title: ${err.message}`, true);
          }
        });
        ctx.chat.renderConvList();
      }
    }

    const convId = home;
    const msg = await api.addMessage(convId, { role: 'user', content });
    revokeAll();
    if (!ctx.alive) return;
    if (s.activeId !== convId) {
      ctx.chat.showStatus('Your message was saved to the conversation you left, but no reply was '
        + 'requested there. Open it, edit that message and use Save & Regenerate.', true);
      return;
    }
    if (!s.messages.some((m) => m.id === msg.id)) s.messages.push(msg);
    renderMessages(ctx);
    scrollMessages(ctx, true);
    startStream(ctx, { mode: 'append' });
  } catch (err) {
    if (!ctx.alive) {
      revokeAll();
      return;
    }
    if ((s.activeId ?? null) !== home) {
      if (text) s.composerDrafts.set(home ?? ctx.chat.NO_DOC, text);
      ctx.chat.saveComposerDrafts();
      revokeAll();
      const kept = text ? ' Its text is back in that conversation\'s draft.' : '';
      const lost = (images.length || audio.length || video.length) ? ' Its attachments were not kept.' : '';
      ctx.chat.showStatus(`Send failed in the conversation you left: ${err.message}.${kept}${lost}`, true);
      return;
    }
    if (text) {
      s.textarea.value = s.textarea.value ? `${text}\n${s.textarea.value}` : text;
      autoGrow(s.textarea);
      ctx.chat.saveComposerDrafts();
    }
    const mergeMedia = (failed, current, max) => {
      const combined = [...failed, ...current];
      for (const extra of combined.slice(max)) {
        if (extra?.previewUrl) URL.revokeObjectURL(extra.previewUrl);
      }
      return combined.slice(0, max);
    };
    s.pendingImages = mergeMedia(images, s.pendingImages, ATTACH_KINDS.image.max);
    s.pendingAudio = mergeMedia(audio, s.pendingAudio, ATTACH_KINDS.audio.max);
    s.pendingVideo = mergeMedia(video, s.pendingVideo ?? [], ATTACH_KINDS.video.max);
    renderAttachStrip(ctx);
    ctx.chat.showStatus(`Send failed: ${err.message}`, true);
  }
}

export function startStream(ctx, opts = {}) {
  const s = ctx.state;
  if (s.stream || !s.activeId) return;
  const { mode = 'append', messageId = null, continueMsg = null } = opts;

  const controller = ctx.linkedController();
  const baseContent = continueMsg?.content ?? '';
  const role = continueMsg?.role ?? 'assistant';
  const contentEl = createEl('div', { class: 'message-content' });
  const md = new MarkdownStream(contentEl);
  if (baseContent) md.render(baseContent);
  const targetConvId = s.activeId;
  const canEndThinking = ctx.chat.currentCaps().includes('thinking_budget');
  const thinkingEl = buildThinkingEl(
    continueMsg?.thinking ?? '',
    false,
    canEndThinking ? async (endBtn) => {
      if (endBtn.disabled) return;
      endBtn.disabled = true;
      endBtn.textContent = 'Ending…';
      const status = await endReasoningGenerate(targetConvId);
      if (!ctx.alive) return;
      if (!status || status >= 400) {
        endBtn.disabled = false;
        endBtn.textContent = 'End thinking';
        if (s.activeId === targetConvId) {
          ctx.chat.showStatus(status
            ? `Could not end thinking (HTTP ${status}).`
            : 'Could not end thinking: request failed.', true);
        }
      }
    } : null,
    { streaming: true },
  );
  thinkingEl.hidden = !continueMsg?.thinking;
  const endThinkingBtn = thinkingEl.querySelector('.thinking__end');
  const thinkingLabel = thinkingEl.querySelector('.thinking__label');
  const msgEl = createEl('div', { class: `message message--${role} message--streaming` }, [
    thinkingEl,
    createEl('div', { class: 'message-bubble' }, [contentEl]),
  ]);

  const stream = {
    controller,
    targetConvId,
    launched: false,
    activity: 0,
    continueMsg,
    baseContent,
    baseThinking: continueMsg?.thinking ?? '',
    content: '',
    thinking: '',
    md,
    thinkingWritten: (continueMsg?.thinking ?? '').length,
    contentDirty: false,
    thinkingDirty: false,
    waiting: true,
    els: { msgEl, contentEl, thinkingBody: thinkingEl.querySelector('.thinking__body'), thinkingEl, thinkingLabel, endThinkingBtn },
  };
  s.stream = stream;
  renderMessages(ctx);
  scrollMessages(ctx, true);
  s.remoteGenerating = false;
  ctx.chat.noteRunState(targetConvId, true);
  ctx.chat.notifyChatActivity();
  ctx.chat.paintSendBtn(s.sendBtn, true, 'Stop this run and keep what has been generated so far');
  s.setUnloadGuard(true);

  const modelId = s.modelSelect.value;
  const cold = isCold(ctx, modelId);
  let coldRefreshed = false;
  stream.waitStatus = cold ? 'Loading model…' : 'Waiting…';
  ctx.chat.showStatus(stream.waitStatus);

  const isCurrent = () => s.stream === stream && s.activeId === stream.targetConvId;
  const firstDelta = () => {
    if (!stream.waiting) return;
    stream.waiting = false;
    if (ctx.alive && isCurrent()) ctx.chat.showStatus('');
    if (cold && !coldRefreshed && ctx.alive) {
      coldRefreshed = true;
      ctx.chat.refreshLoadedIds({ force: true });
    }
  };

  const overrides = { model: s.modelSelect.value, ...s.settingsBag.samplerParams(ctx.chat.currentModel()) };
  const launch = () => streamGenerate(stream.targetConvId,
    { mode, message_id: messageId, overrides }, {
    signal: controller.signal,
    onActivity: () => { stream.activity += 1; },
    onToken: (_, full) => { firstDelta(); stream.sawEvent = true; stream.content = full; stream.contentDirty = true; if (ctx.alive) s.paint(); },
    onThinking: (_, full) => { firstDelta(); stream.sawEvent = true; stream.thinking = full; stream.thinkingDirty = true; if (ctx.alive) s.paint(); },
    onSaved: () => { stream.sawEvent = true; },
    onProgress: ({ processed, total }) => {
      if (!stream.waiting || !ctx.alive || !isCurrent()) return;
      stream.waitStatus = `Prefill ${processed.toLocaleString()} / ${total.toLocaleString()} tok`;
      ctx.chat.showStatus(stream.waitStatus);
    },
    onRetryWait: (wait) => {
      if (ctx.alive && isCurrent()) ctx.chat.showStatus(`Server busy -- retrying in ${wait}s…`);
    },
    onComplete: (result) => {
      finishGenerate(ctx, stream, result);
      // Battery cut: warm turns already know the resident model; only refetch
      // /v1/admin/models when this reply loaded a cold model (and firstDelta
      // didn't already refresh it) or residency was unknown.
      if (ctx.alive && ((cold && !coldRefreshed) || !s.loadedKnown)) {
        ctx.chat.refreshLoadedIds({ force: true });
      }
    },
    onError: (err) => {
      if (err.inBand) {
        stream.inBandError = err;
        if (ctx.alive && isCurrent()) ctx.chat.showStatus(`Generation failed: ${err.message}`, true);
        return;
      }
      handleStreamError(ctx, stream, err);
    },
  });

  Promise.allSettled([
    Promise.resolve(s.paramsBinder?.flush?.()),
    Promise.resolve(s.promptSection?.flush?.()),
  ]).then(() => {
    if (ctx.alive && s.stream === stream) {
      stream.launched = true;
      watchSilence(ctx, stream);
      launch();
    }
  });
}

export function paintStream(ctx) {
  const s = ctx.state;
  const stream = s.stream;
  if (!stream || s.activeId !== stream.targetConvId || !ctx.active) return;
  const following = followingTail(ctx);
  if (stream.contentDirty) {
    stream.contentDirty = false;
    if (stream.content && stream.els.endThinkingBtn && !stream.els.endThinkingBtn.hidden) {
      stream.els.endThinkingBtn.hidden = true;
    }
    if (stream.content && stream.els.thinkingLabel && !stream.thinkingSummarySet) {
      // Thinking is immutable once visible answer tokens start; compute its
      // word count once instead of splitting the entire CoT 15x/sec.
      stream.thinkingSummarySet = true;
      stream.els.thinkingLabel.textContent = formatThinkingSummary(stream.baseThinking + stream.thinking);
    }
    stream.md.render(stream.baseContent + stream.content);
  }
  if (stream.thinkingDirty) {
    stream.thinkingDirty = false;
    stream.els.thinkingEl.hidden = false;
    const fullThinking = stream.baseThinking + stream.thinking;
    stream.thinkingWritten = appendPlainText(stream.els.thinkingBody, fullThinking, stream.thinkingWritten);
    if (stream.els.thinkingLabel && !stream.content) {
      const len = fullThinking.length;
      const count = len >= 1000 ? `${(len / 1000).toFixed(1)}k` : String(len);
      stream.els.thinkingLabel.textContent = `Thinking… (${count} chars)`;
    }
  }
  if (following) pinToTail(ctx);
  else syncJumpBottomBtn(ctx); // the reply grows without a scroll event
}

export async function stopStream(ctx) {
  const stream = ctx.state.stream;
  if (!stream || stream.stopInFlight) return;
  stream.stopInFlight = true;
  try {
    let status = await stopGenerate(stream.targetConvId);
    if (status === 404 && stream.launched && ctx.state.stream === stream && !stream.sawEvent) {
      for (const delayMs of [100, 200, 400]) {
        await new Promise((r) => setTimeout(r, delayMs));
        // Only a released stream ends the retry. An event that arrived during
        // the wait means the route has claimed the run, so the next DELETE
        // reaches it; returning on it dropped the Stop and let the run go on.
        if (ctx.state.stream !== stream) return;
        status = await stopGenerate(stream.targetConvId);
        // A 404 after an event: the run ended before the DELETE got there.
        if (status !== 404 || stream.sawEvent) break;
      }
    }
    if (status === 404 && ctx.state.stream === stream && !stream.sawEvent) {
      stream.userStopped = true;
      stream.stoppedOn404 = true;
      stream.controller.abort();
      return;
    }
    // The server has no run for this conversation but the stream is still
    // held: take the last bytes if they come, otherwise let the page go.
    if (status === 404 && ctx.state.stream === stream) dropIfSilent(ctx, stream, LAST_BYTES_MS);
    if (status === null && ctx.state.stream === stream) {
      ctx.chat.showStatus('Could not reach the server to stop it — still generating.', true);
    }
  } finally {
    stream.stopInFlight = false;
  }
}

function releaseStream(ctx, stream) {
  const s = ctx.state;
  stream.controller.abort();
  clearInterval(stream.silenceTimer);
  clearTimeout(stream.graceTimer);
  if (s.stream !== stream) return;
  s.stream = null;
  if (!stream.launched) ctx.chat.noteRunState(stream.targetConvId, false);
  s.setUnloadGuard(false);
  stream.els?.msgEl?.classList.remove('message--streaming');
  if (!ctx.alive) {
    ctx.shell.setBusy(false);
    return;
  }
  ctx.chat.notifyChatActivity();
  ctx.chat.setSendButton(s.remoteGenerating);
  if (stream.waiting && s.activeId === stream.targetConvId
      && s.statusEl.textContent === stream.waitStatus) {
    ctx.chat.showStatus('');
  }
}

async function finishGenerate(ctx, stream, { content, thinking, usage, aborted, saved }) {
  const s = ctx.state;
  releaseStream(ctx, stream);

  if (!ctx.alive || s.activeId !== stream.targetConvId) {
    if (stream.userStopped && stream.stoppedOn404 && !saved) {
      stopGenerate(stream.targetConvId).catch(() => {});
    }
    return;
  }

  const wasFollowing = followingTail(ctx);
  const keepThinkingOpen = Boolean(stream.els?.thinkingEl?.open);
  const beforeAnchorTop = stream.els?.msgEl?.querySelector('.message-content')?.getBoundingClientRect().top
    ?? stream.els?.msgEl?.querySelector('.message-bubble')?.getBoundingClientRect().top
    ?? null;

  let serverState = null;
  if (saved?.messages?.length) {
    ctx.chat.noteRunState(stream.targetConvId, false);
    ctx.chat.adoptSavedRows(saved.messages);
    renderMessages(ctx);
  } else {
    serverState = await ctx.chat.resyncMessages(stream.targetConvId);
    if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
    if (serverState === 'generating' && stream.userStopped) {
      await stopGenerate(stream.targetConvId).catch(() => null);
      if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
      serverState = await ctx.chat.resyncMessages(stream.targetConvId);
      if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
    }
  }

  // The next turn may not reuse all of this one: a template that drops earlier
  // thinking makes the server re-read the reply that followed it.
  ctx.chat.warmSoon();

  // Zero-jump handoff from streaming DOM -> settled DOM: preserve a manually
  // opened thinking block, keep tail-followers pinned cleanly, and compensate
  // scrollTop pixel-for-pixel when the user scrolled up to read mid-reply.
  const settledRole = stream.continueMsg?.role ?? 'assistant';
  const settledPool = saved?.messages?.length ? saved.messages : s.messages;
  const settledMsg = [...settledPool].reverse().find((m) => m.role === settledRole);
  const settledNode = settledMsg ? s.msgNodes?.get(settledMsg.id)?.node : null;
  if (keepThinkingOpen) {
    const settledThinking = settledNode?.querySelector('details.thinking');
    if (settledThinking) settledThinking.open = true;
  }
  if (wasFollowing) {
    pinToTail(ctx);
  } else if (beforeAnchorTop != null && settledNode) {
    const afterAnchorTop = settledNode.querySelector('.message-content')?.getBoundingClientRect().top
      ?? settledNode.querySelector('.message-bubble')?.getBoundingClientRect().top
      ?? null;
    if (afterAnchorTop != null) {
      const delta = afterAnchorTop - beforeAnchorTop;
      if (Math.abs(delta) >= 0.5) {
        s.messagesEl.scrollTop += delta;
        s.tailFollower?.clearPin();
      }
    }
  }

  const endReason = saved?.end_reason;
  const ended = Boolean(saved) || serverState === 'idle';
  if (endReason === 'error' || stream.inBandError) {
    // in-band error stands
  } else if (endReason === 'aborted' || (ended && stream.userStopped)) {
    ctx.chat.showStatus(content ? 'Stopped -- partial response saved.' : 'Stopped.');
  } else if (serverState === 'generating') {
    ctx.chat.showStatus(abandonNote());
  } else if (aborted && !saved && serverState !== 'idle') {
    ctx.chat.showStatus(abandonNote());
  } else if (aborted && !saved) {
    ctx.chat.showStatus(''); // the connection was dropped; the rows above are the server's
  } else if (!content && thinking && !stream.baseContent) {
    ctx.chat.showStatus(`Reasoning used the whole ${usage?.output_tokens ?? ''} token `
      + `budget, so there is no answer text. Raise Max tokens and send again.`, true);
  } else if (usage || saved) {
    ctx.chat.showStatus('');
    if (s.voice?.autoSpeak && s.ttsModels?.length) {
      const lastAssistant = [...s.messages].reverse().find((m) => m.role === 'assistant' && m.content);
      if (lastAssistant) speakChatMessage(ctx, lastAssistant);
    }
  }

  if (!saved && !aborted && serverState !== 'generating' && (content || thinking) && !stream.inBandError) {
    ctx.chat.showStatus('The stream ended without a save confirmation — recovering…', true);
    clearTimeout(s.recoveryTimer);
    const retry = (delay, attemptsLeft) => {
      s.recoveryTimer = setTimeout(async () => {
        s.recoveryTimer = null;
        if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
        const state = await ctx.chat.resyncMessages(stream.targetConvId);
        if (!ctx.alive || s.activeId !== stream.targetConvId) return;
        if (state === 'generating') return;
        if (state === 'unknown') {
          if (attemptsLeft > 0) retry(delay * 2.5, attemptsLeft - 1);
          return;
        }
        if (attemptsLeft > 0) {
          retry(delay * 2.5, attemptsLeft - 1);
        } else if (s.statusEl.textContent.includes('recovering')) {
          ctx.chat.showStatus('Recovered what the server saved.');
        }
      }, delay);
    };
    retry(1000, 2);
  }
}

function handleStreamError(ctx, stream, err) {
  const s = ctx.state;
  releaseStream(ctx, stream);
  if (!ctx.alive || s.activeId !== stream.targetConvId) return;
  renderMessages(ctx);
  const transportDrop = !err?.status && !err?.inBand;
  ctx.chat.showStatus(
    transportDrop
      ? `${INTERRUPTED} (${err.message}) — checking server…`
      : `Generation failed: ${err.message}`,
    true,
  );
  const runCheck = async (delay, attemptsLeft) => {
    const state = await ctx.chat.resyncMessages(stream.targetConvId);
    if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
    if (state === 'generating' || state === 'idle') {
      // The rows on screen are now the server's own, so the note is answered.
      // setRemoteGenerating wrote the "still generating" one itself.
      if (state === 'idle' && s.statusEl.textContent.startsWith(INTERRUPTED)) {
        const replied = s.messages.at(-1)?.role === 'assistant';
        ctx.chat.showStatus(replied ? '' : 'The connection dropped and no reply was saved.', !replied);
      }
      return;
    }
    if (transportDrop && state === 'unknown' && attemptsLeft > 0) {
      clearTimeout(s.recoveryTimer);
      s.recoveryTimer = setTimeout(() => {
        s.recoveryTimer = null;
        if (ctx.alive && s.activeId === stream.targetConvId && !s.stream) {
          runCheck(delay * 2, attemptsLeft - 1);
        }
      }, delay);
    }
  };
  runCheck(1500, 3);
}
