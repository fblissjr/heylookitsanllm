// Chat thread rendering: keyed reconciliation, markdown bubbles, thinking
// disclosure, inline message editor, scroll-follow, and Branch-in-Loom action.

import { createEl, autoGrow, armedConfirm, causeWords, formatTokens } from '../../js/utils.js';
import { api } from '../../js/api.js';
import { renderMarkdown } from '../../js/markdown.js';
import {
  canReadClipboardMedia,
  readClipboardMediaFiles,
  wireElementDropFiles,
} from '../../js/clipboard-media.js';
import { formatDecodingStats } from '../../js/engine.js';
import { PARAM_META } from '../../js/settings.js';
import { paintPromptPreview, paintPromptPreviewError } from '../../js/prompt-preview.js';
import { speakChatMessage } from './voice.js';
import {
  blockFingerprint,
  attachableFiles,
  clipboardFiles,
  willStageAny,
  addFiles,
  renderMediaStrip,
  hasBlocks,
  hasMediaBlocks,
  blockSourceUrl,
  editedContentBlocks,
} from './attachments.js';

const STICK_SLACK_PX = 36;
const REENGAGE_SLACK_PX = 24;
const TOUCH_DETACH_PX = 8;
const SCROLL_UP_DETACH_PX = 8;

const STATS_SIG_CACHE = new WeakMap();

function statsSignature(stats) {
  if (!stats || typeof stats !== 'object') return '';
  let sig = STATS_SIG_CACHE.get(stats);
  if (sig === undefined) {
    sig = JSON.stringify(stats);
    STATS_SIG_CACHE.set(stats, sig);
  }
  return sig;
}

export function msgKey(msg) {
  return msg.id;
}

function msgSignature(msg, { editing, capsKey, provider, modelNote, ttsAvail = false }) {
  return [
    msg.role,
    msg.position,
    editing ? `edit:${provider}` : 'view',
    hasMediaBlocks(msg) ? capsKey : '',
    msg.role === 'assistant' && ttsAvail ? 'tts' : '',
    modelNote,
    msg.thinking ?? '',
    msg.content ?? '',
    statsSignature(msg.stats),
    (msg.content_blocks ?? []).map(blockFingerprint).join(','),
  ].join('\u0000');
}

function carryEditorDraft(fromEl, toEl) {
  const from = [...(fromEl?.querySelectorAll?.('textarea') ?? [])];
  const to = [...(toEl?.querySelectorAll?.('textarea') ?? [])];
  if (!from.length || from.length !== to.length) return;
  from.forEach((f, i) => {
    to[i].value = f.value;
    to[i].selectionStart = f.selectionStart;
    to[i].selectionEnd = f.selectionEnd;
  });
  if (fromEl?.__editMedia && toEl?.__adoptMedia) {
    toEl.__adoptMedia(fromEl.__editMedia);
    fromEl.__editMedia = null;
  }
}

function reconcileChildren(parent, nodes) {
  const wanted = new Set(nodes);
  for (const child of [...parent.childNodes]) {
    if (!wanted.has(child)) child.remove();
  }
  nodes.forEach((node, i) => {
    const cur = parent.childNodes[i];
    if (cur !== node) parent.insertBefore(node, cur ?? null);
  });
}

export function cleanupActiveEditor(ctx) {
  const s = ctx.state;
  if (s.editingId == null) return;
  const prevNode = s.msgNodes?.get(s.editingId)?.node;
  prevNode?.__revokeStaged?.();
  prevNode?.__cleanupEdit?.();
  s.editingId = null;
  s.orphanEditorId = null;
}

export function renderMessages(ctx) {
  const s = ctx.state;
  if (!s.activeId) {
    cleanupActiveEditor(ctx);
    s.msgNodes = new Map();
    s.messagesInner.replaceChildren(
      createEl('div', { class: 'empty-state' },
        ['Send a message below to start a new conversation.']),
    );
    ctx.chat.paintReadout();
    return;
  }
  const prev = s.msgNodes ?? new Map();
  const next = new Map();
  const capsKey = ctx.chat.currentCaps().join('|');
  const activeModelId = s.modelSelect?.value ?? '';
  const provider = s.adminRows.get(activeModelId)?.provider ?? '?';
  const stream = s.stream?.targetConvId === s.activeId ? s.stream : null;
  const continued = stream?.continueMsg?.id ?? null;
  const visibleMsgs = s.messages.filter((msg) => continued == null || msg.id !== continued);
  const fullActionsFrom = Math.max(0, visibleMsgs.length - 2);
  const nodes = visibleMsgs.map((msg, idx) => {
    const key = msgKey(msg);
    const editing = s.editingId != null && msg.id === s.editingId;
    const compactActions = idx < fullActionsFrom;
    // Per-row provenance against the active model: stable across new replies
    // from the same model (avoids flipping every older row's signature).
    const modelNote = (msg.role === 'assistant' && msg.model_id && activeModelId && msg.model_id !== activeModelId)
      ? msg.model_id
      : '';
    const ttsAvail = Boolean(s.ttsModels?.length);
    const sig = msgSignature(msg, { editing, capsKey, provider, modelNote, ttsAvail });
    const cached = prev.get(key);
    let node = cached?.sig === sig ? cached.node : null;
    if (node && !editing && cached.compactActions !== compactActions) {
      // Update only the action bar when a message ages past the tail window,
      // avoiding full markdown re-parse + DOMPurify + <img> recreation.
      const actionsEl = node.querySelector(':scope > .message__actions');
      if (actionsEl) actionsEl.replaceWith(buildActions(ctx, msg, { compact: compactActions }));
    }
    if (!node) {
      node = editing
        ? buildEditEl(ctx, msg)
        : buildMessageEl(ctx, msg, modelNote, { compactActions });
      if (cached?.node) {
        if (editing) {
          const changedElsewhere = cached.savedContent !== undefined && cached.savedContent !== msg.content;
          carryEditorDraft(cached.node, node);
          if (changedElsewhere) {
            ctx.chat.showStatus('This message changed elsewhere — your local draft was kept.');
          }
        } else {
          if (cached.node.querySelector('details.thinking')?.open) {
            const nextThinking = node.querySelector('details.thinking');
            if (nextThinking) nextThinking.open = true;
          }
          if (cached.node.querySelector('details.message-stats-details')?.open) {
            const nextStats = node.querySelector('details.message-stats-details');
            if (nextStats) nextStats.open = true;
          }
        }
        cached.node.__cleanupEdit?.();
        if (!editing) cached.node.__revokeStaged?.();
      }
    }
    next.set(key, { node, sig, compactActions, savedContent: msg.content });
    return node;
  });
  for (const [key, entry] of prev) {
    if (!next.has(key)) {
      entry.node?.__cleanupEdit?.();
      entry.node?.__revokeStaged?.();
    }
  }
  if (stream?.els?.msgEl) nodes.push(stream.els.msgEl);
  s.msgNodes = next;
  reconcileChildren(s.messagesInner, nodes);
  ctx.chat.paintReadout();
  syncJumpBottomBtn(ctx);
}

export function formatThinkingSummary(thinking) {
  const trimmed = String(thinking ?? '').trim();
  if (!trimmed) return 'Thought';
  const words = trimmed.split(/\s+/).length;
  return `Thought · ${words.toLocaleString()} ${words === 1 ? 'word' : 'words'}`;
}

export function buildThinkingEl(thinking, open = false, onEndThinking = null, { streaming = false } = {}) {
  const label = streaming ? 'Thinking…' : formatThinkingSummary(thinking);
  const summaryChildren = [createEl('span', { class: 'thinking__label' }, [label])];
  if (onEndThinking) {
    const endBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost thinking__end',
      title: 'Close the thinking block and start the final response',
    }, ['End thinking']);
    endBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      onEndThinking(endBtn);
    });
    summaryChildren.push(endBtn);
  }
  return createEl('details', { class: 'thinking', open }, [
    createEl('summary', {}, summaryChildren),
    createEl('div', { class: 'thinking__body' }, [thinking ?? '']),
  ]);
}

function fmtDuration(ms) {
  if (ms == null || !Number.isFinite(ms)) return null;
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${Math.round(ms)} ms`;
}

function formatVisionSplit(cache) {
  const split = [];
  if (cache?.vision_feature_hits) split.push(`feat ${cache.vision_feature_hits}`);
  if (cache?.vision_prefix_skipped) split.push(`prefix ${cache.vision_prefix_skipped}`);
  return split.length ? ` (${split.join(', ')})` : '';
}

export function formatStats(stats) {
  const parts = [];
  if (stats.output_tokens != null) parts.push(`${stats.output_tokens} tokens`);
  if (stats.generation_tps != null) parts.push(`${stats.generation_tps.toFixed(1)} tok/s`);
  if (stats.prompt_tps != null && stats.prompt_tps > 0) {
    parts.push(`prefill ${Math.round(stats.prompt_tps)} t/s`);
  }
  const cache = stats.cache;
  if (cache) {
    const why = cache.cause ? causeWords(cache.cause) : '';
    if (cache.outcome === 'reused') {
      const pct = cache.prompt_tokens > 0
        ? `${Math.round((cache.cached_tokens / cache.prompt_tokens) * 100)}%`
        : null;
      const meta = [pct, why || null].filter(Boolean).join(', ');
      parts.push(`cache ${formatTokens(cache.cached_tokens)}/${formatTokens(cache.prompt_tokens)}${meta ? ` (${meta})` : ''}`);
    } else {
      const label = cache.outcome === 'miss' ? 'cache miss' : 'cache not used';
      parts.push(`${label}${why ? `: ${why}` : ''}`);
    }
    if (cache.vision_total_images != null && cache.vision_total_images > 0) {
      parts.push(`v-hit ${cache.vision_cached_images ?? 0}/${cache.vision_total_images}${formatVisionSplit(cache)}`);
    }
  }
  const spec = stats.speculative;
  if (spec?.acceptance_rate != null) {
    const detail = [`${spec.accepted}/${spec.drafted}`];
    if (spec.tokens_per_round != null) detail.push(`${spec.tokens_per_round.toFixed(2)} t/r`);
    parts.push(`draft ${(spec.acceptance_rate * 100).toFixed(0)}% (${detail.join(', ')})`);
  } else if (spec?.draft_share != null) {
    parts.push(`${(spec.draft_share * 100).toFixed(0)}% from draft (${spec.accepted}/${spec.emitted})`);
  }
  parts.push(...formatDecodingStats(stats.decoding));
  if (stats.peak_memory_gb != null) parts.push(`${stats.peak_memory_gb.toFixed(1)} GB peak`);
  return parts.join(' · ');
}

export function buildTelemetryDetailsEl(stats) {
  if (!stats || typeof stats !== 'object') return null;
  const rows = [];

  const telemetryItems = [];
  if (stats.ttft_ms != null) telemetryItems.push(`TTFT ${fmtDuration(stats.ttft_ms)}`);
  if (stats.request_duration_ms != null) telemetryItems.push(`total ${fmtDuration(stats.request_duration_ms)}`);
  if (stats.generation_duration_ms != null) telemetryItems.push(`gen ${fmtDuration(stats.generation_duration_ms)}`);
  if (stats.thinking_duration_ms != null) telemetryItems.push(`think ${fmtDuration(stats.thinking_duration_ms)}`);
  if (stats.content_duration_ms != null) telemetryItems.push(`content ${fmtDuration(stats.content_duration_ms)}`);
  if (stats.prompt_tps != null && stats.prompt_tps > 0) {
    telemetryItems.push(`prefill ${stats.prompt_tps.toFixed(1)} tok/s`);
  }
  const cache = stats.cache;
  if (cache) {
    if (cache.prompt_tokens != null) {
      telemetryItems.push(
        `cache ${cache.outcome}: ${cache.cached_tokens ?? 0}/${cache.prompt_tokens} tok`
        + (cache.cause ? ` (${causeWords(cache.cause)})` : ''),
      );
    }
    if (cache.vision_total_images != null && cache.vision_total_images > 0) {
      telemetryItems.push(
        `vision ${cache.vision_cached_images ?? 0}/${cache.vision_total_images}${formatVisionSplit(cache)}`,
      );
    }
  }
  const spec = stats.speculative;
  if (spec) {
    if (spec.block_size != null) telemetryItems.push(`draft block ${spec.block_size}`);
    if (spec.rounds != null) telemetryItems.push(`${spec.rounds} rounds`);
    if (spec.tokens_per_round != null) telemetryItems.push(`${spec.tokens_per_round.toFixed(2)} tok/round`);
    if (spec.rounds_per_second != null) telemetryItems.push(`${spec.rounds_per_second.toFixed(1)} rounds/s`);
    if (spec.hit_cap_rate != null) telemetryItems.push(`hit cap ${(spec.hit_cap_rate * 100).toFixed(0)}%`);
  }
  if (telemetryItems.length) {
    rows.push(createEl('div', { class: 'message-sampling-list' },
      telemetryItems.map((item) => createEl('span', { class: 'message-sampling-item' }, [item]))));
  }

  const sampling = stats.sampling;
  if (sampling?.values && Object.keys(sampling.values).length > 0) {
    rows.push(...buildSamplingReceiptChildren(sampling));
  }

  if (!rows.length) return null;
  return createEl('div', { class: 'message-sampling-receipt muted small' }, rows);
}

function buildSamplingReceiptChildren(sampling) {
  const values = sampling?.values;
  const sources = sampling?.sources ?? {};
  const dropped = Array.isArray(sampling?.dropped) ? sampling.dropped : [];
  const preferredOrder = Object.keys(PARAM_META);
  const keys = Object.keys(values ?? {});
  const ordered = [
    ...preferredOrder.filter((k) => keys.includes(k)),
    ...keys.filter((k) => !preferredOrder.includes(k)).sort(),
  ];
  const pills = ordered.map((k) => {
    const raw = values[k];
    const valStr = typeof raw === 'boolean' ? (raw ? 'on' : 'off') : String(raw);
    const src = sources[k];
    const label = src ? `${k}=${valStr} (${src})` : `${k}=${valStr}`;
    return createEl('span', { class: 'message-sampling-item' }, [label]);
  });
  const body = [createEl('div', { class: 'message-sampling-list' }, pills)];
  if (dropped.length) {
    const dropText = dropped
      .map((d) => `${d.key}${d.source ? ` (${d.source})` : ''}: ${d.reason}`)
      .join(' · ');
    body.push(createEl('div', { class: 'message-sampling-dropped muted small' }, [
      `Skipped: ${dropText}`,
    ]));
  }
  return body;
}

function buildMessageEl(ctx, msg, modelNote = '', { compactActions = false } = {}) {
  const content = createEl('div', { class: 'message-content' });
  if (msg.role === 'assistant') content.innerHTML = renderMarkdown(msg.content);
  else content.textContent = msg.content;

  const bubbleChildren = [];
  if (hasBlocks(msg, 'image')) {
    bubbleChildren.push(createEl('div', { class: 'message-images' },
      msg.content_blocks
        .filter((b) => b.type === 'image')
        .map((b) => createEl('img', {
          class: 'message-image',
          src: blockSourceUrl(b),
          alt: 'attached image',
          decoding: 'async',
          loading: 'lazy',
        }))));
  }
  if (hasBlocks(msg, 'audio')) {
    bubbleChildren.push(createEl('div', { class: 'message-audio-list' },
      msg.content_blocks
        .filter((b) => b.type === 'audio')
        .map((b) => createEl('audio', {
          class: 'message-audio',
          controls: true,
          preload: 'metadata',
          src: blockSourceUrl(b),
          'aria-label': 'attached audio',
        }))));
  }
  if (hasBlocks(msg, 'video')) {
    bubbleChildren.push(createEl('div', { class: 'message-video-list' },
      msg.content_blocks
        .filter((b) => b.type === 'video')
        .map((b) => {
          if (b.source?.type === 'frames') {
            const count = b.source.frames?.length ?? 0;
            const fps = b.source.fps ? ` @ ${b.source.fps} fps` : '';
            return createEl('div', { class: 'message-video-frames muted small' }, [
              `Video burst (${count} frame${count === 1 ? '' : 's'}${fps})`,
            ]);
          }
          return createEl('video', {
            class: 'message-video',
            controls: true,
            playsInline: true,
            preload: 'metadata',
            src: blockSourceUrl(b),
            'aria-label': 'attached video',
          });
        })));
  }
  bubbleChildren.push(content);
  const bubble = createEl('div', { class: 'message-bubble' }, bubbleChildren);
  const children = [];
  if (msg.role === 'assistant' && msg.thinking) {
    children.push(buildThinkingEl(msg.thinking, !msg.content));
  }
  children.push(bubble);

  const caps = ctx.chat.currentCaps();
  const dropped = [];
  const imgCount = msg.content_blocks?.filter((b) => b.type === 'image').length ?? 0;
  const audCount = msg.content_blocks?.filter((b) => b.type === 'audio').length ?? 0;
  const vidCount = msg.content_blocks?.filter((b) => b.type === 'video').length ?? 0;
  if (imgCount && !caps.includes('vision')) dropped.push(`${imgCount} image${imgCount === 1 ? '' : 's'}`);
  if (audCount && !caps.includes('audio')) dropped.push(`${audCount} audio clip${audCount === 1 ? '' : 's'}`);
  if (vidCount && !caps.includes('video')) dropped.push(`${vidCount} video clip${vidCount === 1 ? '' : 's'}`);
  if (dropped.length) {
    children.push(createEl('div', { class: 'message-drop-note muted small' },
      [`${dropped.join(' and ')} not sent to this model`]));
  }
  if (modelNote) {
    children.push(createEl('div', { class: 'message-model-note muted small' }, [modelNote]));
  }
  const statsLine = msg.role === 'assistant' && msg.stats ? formatStats(msg.stats) : '';
  if (statsLine) {
    const detailsEl = buildTelemetryDetailsEl(msg.stats);
    if (detailsEl) {
      children.push(createEl('details', { class: 'message-stats-details' }, [
        createEl('summary', { class: 'message-stats muted small' }, [statsLine]),
        detailsEl,
      ]));
    } else {
      children.push(createEl('div', { class: 'message-stats muted small' }, [statsLine]));
    }
  }
  children.push(buildActions(ctx, msg, { compact: compactActions }));

  return createEl('div', { class: `message message--${msg.role}` }, children);
}

function buildActions(ctx, msg, { compact = false } = {}) {
  const btn = (label, fn) => {
    const b = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, [label]);
    b.addEventListener('click', fn);
    return b;
  };
  let copyBtn = null;
  if (msg.content) {
    copyBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Copy']);
    let copyTimer = null;
    copyBtn.addEventListener('click', async () => {
      if (!navigator.clipboard?.writeText) {
        ctx.chat.showStatus('Clipboard is unavailable on this page (requires HTTPS or localhost).', true);
        return;
      }
      try {
        await navigator.clipboard.writeText(msg.content);
        if (!ctx.alive) return;
        copyBtn.textContent = 'Copied';
        clearTimeout(copyTimer);
        copyTimer = setTimeout(() => { if (ctx.alive) copyBtn.textContent = 'Copy'; }, 1500);
      } catch (err) {
        if (ctx.alive) ctx.chat.showStatus(`Copy failed: ${err.message}`, true);
      }
    });
  }

  const secondary = [];
  secondary.push(btn('Edit', () => {
    if (ctx.chat.refuseWhileStreaming()) return;
    if (ctx.state.editingId != null && ctx.state.editingId !== msg.id) {
      const prevNode = ctx.state.msgNodes?.get(ctx.state.editingId)?.node;
      prevNode?.__revokeStaged?.();
      prevNode?.__cleanupEdit?.();
    }
    ctx.state.editingId = msg.id;
    renderMessages(ctx);
    // Focus synchronously inside the tap gesture so iOS Safari preserves
    // transient user activation and raises the software keyboard.
    ctx.state.msgNodes?.get(msgKey(msg))?.node?.querySelector('textarea:not(.message-edit__thinking)')?.focus?.();
  }));
  if (msg.role === 'assistant') {
    if (msg.content && ctx.state.ttsModels?.length) {
      const key = String(msgKey(msg));
      const speaking = ctx.state.voice?.speakingMsgId === key && ctx.state.ttsPlayer?.isPlaying?.();
      const speakBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost message__speak-btn',
        'aria-pressed': String(Boolean(speaking)),
        dataset: { msgKey: key },
      }, [speaking ? 'Stop' : 'Speak']);
      speakBtn.addEventListener('click', () => speakChatMessage(ctx, msg));
      secondary.push(speakBtn);
    }
    if (msg.content) {
      const branchBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost message__branch-loom-btn',
        'aria-label': 'Branch in Loom',
        title: 'Open this turn in Loom to branch and compare continuations',
      }, [
        createEl('span', { class: 'message__branch-loom-prefix' }, ['Branch in ']),
        'Loom',
      ]);
      branchBtn.addEventListener('click', () => ctx.chat.branchInLoom(msg));
      secondary.push(branchBtn);
    }
    secondary.push(btn('Regenerate', () => ctx.chat.regenerate(msg)));
  }
  secondary.push(armedConfirm(
    createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Delete']),
    () => ctx.chat.deleteMessage(msg),
  ));

  if (compact && secondary.length) {
    const extraWrap = createEl('span', { class: 'message__actions-extra', hidden: true }, secondary);
    const moreBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost message__more-btn',
      'aria-expanded': 'false',
      'aria-label': 'More message actions',
      title: 'More actions',
    }, ['⋯']);
    moreBtn.addEventListener('click', () => {
      const expanded = !extraWrap.hidden;
      extraWrap.hidden = expanded;
      moreBtn.setAttribute('aria-expanded', expanded ? 'false' : 'true');
      moreBtn.textContent = expanded ? '⋯' : '×';
    });
    const row = [copyBtn, moreBtn, extraWrap].filter(Boolean);
    return createEl('div', { class: 'message__actions message__actions--compact' }, row);
  }

  return createEl('div', { class: 'message__actions' }, [copyBtn, ...secondary].filter(Boolean));
}

function buildEditEl(ctx, msg) {
  const s = ctx.state;
  const textarea = createEl('textarea', { value: msg.content, 'aria-label': 'Edit message' });
  // FB-04: cap editor height from visualViewport (which shrinks when the iOS
  // software keyboard rises) and sync CSS custom properties so field-sizing:
  // content and JS autoGrow stay in lockstep, keeping Save & Cancel above the
  // keyboard.
  const viewportHeight = () => Math.round(window.visualViewport?.height || window.innerHeight || 640);
  const growCap = () => Math.max(120, Math.min(480, Math.floor(viewportHeight() * 0.38)));
  const thinkCap = () => Math.max(96, Math.min(220, Math.floor(viewportHeight() * 0.22)));
  let thinkArea = null;
  const syncEditCaps = () => {
    const cap = growCap();
    textarea.style.setProperty('--edit-max-h', `${cap}px`);
    autoGrow(textarea, cap);
    if (thinkArea) {
      const tCap = thinkCap();
      thinkArea.style.setProperty('--edit-think-max-h', `${tCap}px`);
      autoGrow(thinkArea, tCap);
    }
  };
  textarea.addEventListener('input', () => autoGrow(textarea, growCap()));
  if (msg.role === 'assistant' && msg.thinking) {
    thinkArea = createEl('textarea', {
      class: 'message-edit__thinking', value: msg.thinking,
      'aria-label': 'Edit thinking',
    });
    thinkArea.addEventListener('input', () => autoGrow(thinkArea, thinkCap()));
  }
  const vv = window.visualViewport;
  let editCapsRaf = null;
  const scheduleEditCaps = () => {
    if (editCapsRaf !== null) return;
    editCapsRaf = requestAnimationFrame(() => {
      editCapsRaf = null;
      syncEditCaps();
    });
  };
  vv?.addEventListener('resize', scheduleEditCaps);
  window.addEventListener('resize', scheduleEditCaps);
  let offTeardown = () => {};
  const cleanupEdit = () => {
    if (editCapsRaf !== null) { cancelAnimationFrame(editCapsRaf); editCapsRaf = null; }
    vv?.removeEventListener('resize', scheduleEditCaps);
    window.removeEventListener('resize', scheduleEditCaps);
    offTeardown();
  };
  offTeardown = ctx.onTeardown(() => {
    cleanupEdit();
    revokeStagedMedia();
  });
  const keptOf = (type) => (msg.content_blocks ?? [])
    .filter((b) => b.type === type).map((b) => ({ kept: b }));
  const editMedia = { image: keptOf('image'), audio: keptOf('audio'), video: keptOf('video') };
  const editStrip = createEl('div', { class: 'chat__attach message-edit__attach', hidden: true });
  let mediaDirty = false;
  const repaintEditStrip = () => renderMediaStrip(editStrip, editMedia,
    () => { mediaDirty = true; repaintEditStrip(); });
  const editTarget = {
    role: msg.role,
    list: (kind) => editMedia[kind.key],
    render: () => { mediaDirty = true; repaintEditStrip(); },
  };
  repaintEditStrip();
  const hasEditMedia = () => Boolean(
    editMedia.image.length || editMedia.audio.length || editMedia.video.length);
  const editCaps = ctx.chat.currentCaps();
  const mediaRoleOk = msg.role === 'user' || ctx.chat.currentProvider() !== 'mlx';
  const editVision = editCaps.includes('vision') && mediaRoleOk;
  const editAudio = editCaps.includes('audio') && mediaRoleOk;
  const editVideo = editCaps.includes('video') && msg.role === 'user';
  let editFileInput = null;
  let editAttachBtn = null;
  let editPasteBtn = null;
  const editAcceptMimes = [editVision && 'image/', editAudio && 'audio/', editVideo && 'video/']
    .filter(Boolean);
  if (editAcceptMimes.length) {
    editFileInput = createEl('input', {
      type: 'file', multiple: true, hidden: true,
      accept: [editVision && 'image/*', editAudio && 'audio/*', editVideo && 'video/*']
        .filter(Boolean).join(','),
    });
    editFileInput.addEventListener('change', () => {
      addFiles(ctx, editFileInput.files, editTarget);
      editFileInput.value = '';
    });
    const editNames = [editVision && 'images', editAudio && 'audio', editVideo && 'video']
      .filter(Boolean);
    const attachLabel = `Attach ${ctx.chat.formatList(editNames)}`;
    editAttachBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost', title: attachLabel, 'aria-label': attachLabel,
    }, ['Attach']);
    editAttachBtn.addEventListener('click', () => editFileInput.click());
    if (canReadClipboardMedia()) {
      const pasteLabel = `Paste ${ctx.chat.formatList(editNames)} from clipboard`;
      editPasteBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost message-edit__paste',
        title: pasteLabel,
        'aria-label': pasteLabel,
      }, ['Paste']);
      editPasteBtn.addEventListener('click', async () => {
        const { files, empty, error } = await readClipboardMediaFiles({
          acceptMimes: editAcceptMimes,
        });
        if (!ctx.alive) return;
        if (error) { ctx.chat.showStatus(error, true); return; }
        if (empty) {
          ctx.chat.showStatus(`No ${ctx.chat.formatList(editNames)} found on the clipboard.`, true);
          return;
        }
        addFiles(ctx, files, editTarget);
      });
    }
  }

  const revokeStagedMedia = () => {
    for (const list of [editMedia.image, editMedia.audio, editMedia.video]) {
      for (const e of list) {
        if (e.previewUrl) { URL.revokeObjectURL(e.previewUrl); e.previewUrl = null; }
      }
    }
  };

  let saving = false;

  const cancel = () => {
    if (saving) return;
    cleanupEdit();
    revokeStagedMedia();
    if (s.orphanEditorId === msg.id) {
      s.messages = s.messages.filter((m) => m.id !== msg.id);
      s.orphanEditorId = null;
    }
    s.editingId = null; renderMessages(ctx); keepRowInView(ctx, msg);
  };

  const save = async (regenerateAfter, continueAfter = false) => {
    if (saving) return;
    if ((regenerateAfter || continueAfter) && ctx.chat.refuseWhileStreaming()) return;
    saving = true;
    const prevDisabled = buttons.map((b) => b.disabled);
    for (const b of buttons) b.disabled = true;
    const convId = s.activeId;
    const next = textarea.value;
    const changes = {};
    try {
      if (next !== msg.content || mediaDirty) {
        changes.content = hasEditMedia()
          ? await editedContentBlocks(
            msg.content_blocks, next, editMedia.image, editMedia.audio, editMedia.video)
          : next;
      }
      if (thinkArea && thinkArea.value !== msg.thinking) changes.thinking = thinkArea.value || null;
      if (Object.keys(changes).length) {
        const updated = await api.updateMessage(convId, msg.id, changes);
        if (!ctx.alive) {
          cleanupEdit();
          revokeStagedMedia();
          return;
        }
        const live = s.messages.find((m) => m.id === msg.id);
        for (const target of live && live !== msg ? [msg, live] : [msg]) {
          target.content = updated.content;
          target.content_blocks = updated.content_blocks;
          target.thinking = updated.thinking;
        }
      }
      cleanupEdit();
      revokeStagedMedia();
      if (s.activeId !== convId) return;
      if (s.statusEl.textContent.startsWith('Save failed:')) ctx.chat.showStatus('');
      s.editingId = null;
      s.orphanEditorId = null;
      if ((regenerateAfter || continueAfter) && (s.stream || s.remoteGenerating)) {
        renderMessages(ctx);
        ctx.chat.showStatus('Saved — a response is already streaming, so regeneration was not started.');
      } else if (regenerateAfter) {
        const nextMsg = s.messages.find((m) => m.position > msg.position);
        s.messages = s.messages.filter((m) => m.position <= msg.position);
        renderMessages(ctx);
        ctx.chat.startStream(nextMsg
          ? { mode: 'regenerate', messageId: nextMsg.id }
          : { mode: 'append' });
      } else if (continueAfter) {
        s.messages = s.messages.filter((m) => m.position <= msg.position);
        renderMessages(ctx);
        ctx.chat.startStream({ mode: 'continue', messageId: msg.id, continueMsg: msg });
      } else {
        renderMessages(ctx);
        keepRowInView(ctx, msg);
      }
    } catch (err) {
      if (ctx.alive) ctx.chat.showStatus(`Save failed: ${err.message}`, true);
      if (ctx.alive) ctx.chat.resyncMessages(convId);
    } finally {
      saving = false;
      buttons.forEach((b, i) => { b.disabled = prevDisabled[i]; });
    }
  };

  const buttons = [
    createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Cancel']),
    createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Save']),
  ];
  if (editAttachBtn) buttons.push(editAttachBtn);
  if (editPasteBtn) buttons.push(editPasteBtn);
  buttons[0].addEventListener('click', cancel);
  buttons[1].addEventListener('click', () => save(false));
  let previewHost = null;
  if (msg.id) {
    previewHost = createEl('div', { class: 'prompt-preview message-edit__preview', hidden: true });
    const previewBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      title: msg.role === 'assistant'
        ? 'Show the exact text the model would be sent by Save & Continue, from these boxes as they are now'
        : 'Show the exact text the model would be sent by Save & Regenerate, with this box as it is now',
    }, ['Preview prompt']);
    previewBtn.addEventListener('click', async () => {
      const close = () => { previewHost.hidden = true; previewHost.replaceChildren(); };
      try {
        const edits = {
          message_id: msg.id,
          content: hasEditMedia()
            ? await editedContentBlocks(msg.content_blocks, textarea.value,
              editMedia.image, editMedia.audio, editMedia.video)
            : textarea.value,
        };
        if (thinkArea) edits.thinking = thinkArea.value || null;
        const nextMsg = s.messages.find((m) => m.position > msg.position);
        const shape = msg.role === 'assistant'
          ? { mode: 'continue', message_id: msg.id }
          : nextMsg ? { mode: 'regenerate', message_id: nextMsg.id } : { mode: 'append' };
        const body = await api.previewPrompt(s.activeId, {
          ...shape, edits,
          overrides: { model: s.modelSelect.value, ...s.settingsBag.samplerParams(ctx.chat.currentModel()) },
        });
        if (!ctx.alive) return;
        paintPromptPreview(previewHost, body, close);
      } catch (err) {
        if (ctx.alive) paintPromptPreviewError(previewHost, err.message, close);
      }
    });
    buttons.unshift(previewBtn);
  }
  if (msg.role === 'user') {
    const saveRegen = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Save & Regenerate']);
    saveRegen.addEventListener('click', () => save(true));
    buttons.push(saveRegen);
  }
  let blockedNote = null;
  if (msg.id) {
    const provider = s.adminRows.get(s.modelSelect.value)?.provider;
    const blocked = msg.role === 'user'
      ? (provider == null
          ? 'Checking what this model supports…'
          : provider === 'gguf'
            ? `Continuing your own message is not supported on ${s.modelSelect.value} — that needs an MLX model.`
            : null)
      : null;
    const saveContinue = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--primary',
      disabled: Boolean(blocked),
      title: blocked ?? 'Save, drop everything after, and let the model finish this message',
    }, ['Save & Continue']);
    if (!blocked) saveContinue.addEventListener('click', () => save(false, true));
    buttons.push(saveContinue);
    if (blocked) blockedNote = createEl('div', { class: 'muted small' }, [blocked]);
  }

  const editChildren = [];
  if (thinkArea) {
    editChildren.push(createEl('div', { class: 'message-edit__label muted small' }, ['Thinking']));
    editChildren.push(thinkArea);
    editChildren.push(createEl('div', { class: 'message-edit__label muted small' }, ['Response']));
  }
  editChildren.push(textarea);
  editChildren.push(editStrip);
  if (editFileInput) editChildren.push(editFileInput);
  editChildren.push(createEl('div', { class: 'message-edit__buttons' }, buttons));
  if (blockedNote) editChildren.push(blockedNote);
  if (previewHost) editChildren.push(previewHost);
  const editBox = createEl('div', { class: 'message-edit' }, editChildren);
  editBox.addEventListener('paste', (e) => {
    const files = attachableFiles(clipboardFiles(e));
    if (!files.length) return;
    e.stopPropagation();
    if (willStageAny(ctx, files, msg.role)) e.preventDefault();
    addFiles(ctx, files, editTarget);
  });
  wireElementDropFiles(editBox, {
    dragOverClass: 'message-edit--dragover',
    onFiles: (files) => addFiles(ctx, files, editTarget),
  });
  const el = createEl('div', { class: `message message--${msg.role}` }, [editBox]);
  el.__editMedia = editMedia;
  el.__revokeStaged = revokeStagedMedia;
  el.__cleanupEdit = cleanupEdit;
  el.__adoptMedia = (prev) => {
    if (!prev) return;
    editMedia.image = prev.image;
    editMedia.audio = prev.audio;
    editMedia.video = prev.video ?? [];
    prev.image = [];
    prev.audio = [];
    prev.video = [];
    mediaDirty = true;
    repaintEditStrip();
  };
  const opener = document.activeElement;
  requestAnimationFrame(() => {
    syncEditCaps();
    if (!textarea.isConnected) return;
    // Never steal focus if the user already moved into another control (e.g. sidebar rename).
    if (document.activeElement === opener || document.activeElement === document.body) {
      textarea.focus();
    }
  });
  return el;
}

const JUMP_BTN_THRESHOLD_PX = 180;
const _codeCopyTimers = new WeakMap();

export function syncJumpBottomBtn(ctx, knownDistance = null) {
  const s = ctx.state;
  const btn = s.jumpBottomBtn;
  const el = s.messagesEl;
  if (!btn || !el) return;
  const distanceFromBottom = knownDistance !== null
    ? knownDistance
    : (el.scrollHeight - el.scrollTop - el.clientHeight);
  const nextHidden = !(distanceFromBottom > JUMP_BTN_THRESHOLD_PX);
  if (btn.hidden !== nextHidden) btn.hidden = nextHidden;
}

export function bindCodeBlockCopy(ctx) {
  const el = ctx.state.messagesEl;
  if (!el) return () => {};
  const onClick = async (e) => {
    const btn = e.target?.closest?.('.code-block__copy');
    if (!btn || !el.contains(btn)) return;
    const codeEl = btn.closest('.code-block')?.querySelector('pre > code');
    const text = codeEl?.textContent ?? '';
    if (!navigator.clipboard?.writeText) {
      ctx.chat.showStatus('Clipboard is unavailable on this page (requires HTTPS or localhost).', true);
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      if (!ctx.alive || !btn.isConnected) return;
      btn.textContent = 'Copied';
      clearTimeout(_codeCopyTimers.get(btn));
      _codeCopyTimers.set(btn, setTimeout(() => {
        if (ctx.alive && btn.isConnected) btn.textContent = 'Copy';
      }, 1500));
    } catch (err) {
      if (ctx.alive) ctx.chat.showStatus(`Copy failed: ${err.message}`, true);
    }
  };
  el.addEventListener('click', onClick);
  return () => el.removeEventListener('click', onClick);
}

export function bindScrollIntent(ctx) {
  const s = ctx.state;
  const el = s.messagesEl;
  if (!el) return () => {};

  const onTouchStart = (e) => {
    s.scrollTouchActive = true;
    s.scrollTouchStartY = e.touches?.[0]?.clientY ?? null;
  };
  const onTouchMove = (e) => {
    if (s.scrollTouchStartY != null && e.touches?.[0]) {
      const dy = e.touches[0].clientY - s.scrollTouchStartY;
      // Finger pulling down scrolls content up toward earlier messages.
      if (dy > TOUCH_DETACH_PX) {
        s.scrollUserDetached = true;
        s.pinnedTop = null;
      }
    }
  };
  const onTouchEnd = (e) => {
    if (e.touches && e.touches.length > 0) return;
    s.scrollTouchActive = false;
    s.scrollTouchStartY = null;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (s.scrollUserDetached && dist <= REENGAGE_SLACK_PX) {
      s.scrollUserDetached = false;
      s.pinnedTop = el.scrollTop;
    }
    syncJumpBottomBtn(ctx, dist);
  };
  const onWheel = (e) => {
    if (e.deltaY < 0) {
      s.scrollUserDetached = true;
      s.pinnedTop = null;
    }
  };
  // Modern WebKit/Chrome already vsync-coalesce scroll events to one per frame;
  // running directly (rather than deferring another frame via rAF) ensures
  // scrollUserDetached and the jump-to-bottom button react before the next
  // streaming pinToTail() tick can fight a user's upward scroll.
  const onScroll = () => {
    const top = el.scrollTop;
    const dist = el.scrollHeight - top - el.clientHeight;
    if (!s.scrollUserDetached && s.pinnedTop != null && top < s.pinnedTop - SCROLL_UP_DETACH_PX) {
      s.scrollUserDetached = true;
      s.pinnedTop = null;
    } else if (s.scrollUserDetached && !s.scrollTouchActive && dist <= REENGAGE_SLACK_PX) {
      s.scrollUserDetached = false;
      s.pinnedTop = top;
    }
    syncJumpBottomBtn(ctx, dist);
  };

  const passive = { passive: true };
  el.addEventListener('touchstart', onTouchStart, passive);
  el.addEventListener('touchmove', onTouchMove, passive);
  el.addEventListener('touchend', onTouchEnd, passive);
  el.addEventListener('touchcancel', onTouchEnd, passive);
  el.addEventListener('wheel', onWheel, passive);
  el.addEventListener('scroll', onScroll, passive);

  if (ctx.onSuspend) {
    ctx.onSuspend(() => {
      s.scrollTouchActive = false;
      s.scrollTouchStartY = null;
    });
  }

  return () => {
    el.removeEventListener('touchstart', onTouchStart);
    el.removeEventListener('touchmove', onTouchMove);
    el.removeEventListener('touchend', onTouchEnd);
    el.removeEventListener('touchcancel', onTouchEnd);
    el.removeEventListener('wheel', onWheel);
    el.removeEventListener('scroll', onScroll);
  };
}

export function scrollMessages(ctx, force = false) {
  const s = ctx.state;
  const el = s.messagesEl;
  if (force) {
    s.scrollUserDetached = false;
    s.scrollTouchActive = false;
    s.scrollTouchStartY = null;
  } else if (!followingTail(ctx)) return;
  el.scrollTop = el.scrollHeight;
  s.pinnedTop = el.scrollTop;
  syncJumpBottomBtn(ctx, 0);
}

export function followingTail(ctx) {
  const s = ctx.state;
  const el = s.messagesEl;
  if (s.scrollTouchActive || s.scrollUserDetached) return false;
  if (s.pinnedTop != null && Math.abs(el.scrollTop - s.pinnedTop) < 2) return true;
  return el.scrollHeight - el.scrollTop - el.clientHeight < STICK_SLACK_PX;
}

export function pinToTail(ctx) {
  const s = ctx.state;
  if (s.scrollTouchActive || s.scrollUserDetached) {
    syncJumpBottomBtn(ctx);
    return;
  }
  const el = s.messagesEl;
  el.scrollTop = el.scrollHeight;
  s.pinnedTop = el.scrollTop;
  syncJumpBottomBtn(ctx, 0);
}

function keepRowInView(ctx, msg) {
  const aim = () => {
    if (!ctx.alive) return;
    ctx.state.msgNodes?.get(msgKey(msg))?.node?.scrollIntoView({ block: 'nearest' });
  };
  requestAnimationFrame(aim);
  setTimeout(aim, 250);
}
