// Chat model bar, residency sync, load/reload controls, readout chips, and
// thinking button helpers extracted from applets/chat/index.js.

import * as drawer from '../../core/drawer.js';
import { createEl, formatTokens } from '../../js/utils.js';
import { api } from '../../js/api.js';
import {
  rowThinking, rowModel, unrepresentableNote,
  isOffDepth, isThinkingOff, activeDepthLevel, PARAM_META,
} from '../../js/settings.js';
import { activeDecodingSummary, contextCeiling, contextRunning, readFact, renderEngineCompact } from '../../js/engine.js';
import { isGeneratingNote, isCold } from './stream.js';
import { renderMessages } from './thread.js';
import { priceStagedImages } from './attachments.js';

export function fillModelSelect(ctx) {
  const s = ctx.state;
  const prev = s.modelSelect.value;
  s.modelPicker.setLoadedState(s.loadedIds, s.loadedKnown);
  s.modelPicker.setModels(s.models, { preferValue: prev });
}

export async function refreshLoadFields(ctx) {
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

export async function refreshLoadedIds(ctx, { force = false } = {}) {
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

export function refreshLoadBtn(ctx) {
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

export function setBarPanelOpen(ctx, open) {
  const s = ctx.state;
  const next = Boolean(open);
  s.barEl?.classList.toggle('chat__bar--panel-open', next);
  s.enginePanelEl.hidden = !next;
  s.engineChip?.setAttribute('aria-expanded', next ? 'true' : 'false');
  s.readoutBtn?.setAttribute('aria-expanded', next ? 'true' : 'false');
  if (next) paintEnginePanel(ctx);
}

export function paintEngineChip(ctx) {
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

export function currentDecodingSummary(ctx) {
  const s = ctx.state;
  const id = s.modelSelect?.value;
  return activeDecodingSummary({
    caps: ctx.chat.currentCaps(),
    params: {
      layer_contrast: s.settingsBag.get('layer_contrast'),
    },
    adminRow: id ? s.adminRows?.get(id) ?? null : null,
    thinkingActive: effectiveThinking(ctx),
  });
}

export function paintDecodingChip(ctx) {
  const s = ctx.state;
  if (!s.decodingChip) return;
  const { labels, details } = currentDecodingSummary(ctx);
  s.decodingChip.hidden = labels.length === 0;
  if (labels.length > 0) {
    s.decodingChip.textContent = labels.join(' · ');
    s.decodingChip.title = details.join('\n');
  }
}

export function paintEnginePanel(ctx) {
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

export function paintReadout(ctx) {
  const s = ctx.state;
  if (!s.readoutBtn || s.readoutQueued) return;
  s.readoutQueued = true;
  queueMicrotask(() => {
    s.readoutQueued = false;
    if (!ctx.alive) return;
    paintReadoutNow(ctx);
  });
}

export function paintReadoutNow(ctx) {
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

export function syncSettingsBadge(ctx) {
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

export async function loadModelNow(ctx) {
  const s = ctx.state;
  const id = s.modelSelect.value;
  if (!id || s.loadNowBtn.dataset.busy) return;
  if (s.stream || s.remoteGenerating) {
    ctx.chat.showStatus('A reply is still being generated — load after it finishes.');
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
  ctx.chat.showStatus(!restarting ? `Loading ${id}…`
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
      ctx.chat.showStatus(`Loaded, but the warm-up generation failed: ${result.warm_error}`, true);
    } else {
      summary = result?.warm_ms != null
        ? `${id} loaded and warmed in ${(result.warm_ms / 1000).toFixed(1)}s.`
        : `${id} loaded.`;
      ctx.chat.showStatus(summary);
    }
  } catch (err) {
    if (!ctx.alive) return;
    ctx.chat.showStatus(`Load failed: ${err.message}`, true);
  } finally {
    delete s.loadNowBtn.dataset.busy;
    s.loadNowBtn.disabled = false;
    s.modelSelect.disabled = false;
    s.loadPanel.setEnabled(true);
  }
  if (!ctx.alive) return;
  await refreshLoadedIds(ctx, { force: true });
  if (ctx.alive) ctx.chat.warmSoon();
  const running = contextRunning(s.adminRows.get(id));
  if (summary && running && ctx.alive) ctx.chat.showStatus(`${summary} Context ${formatTokens(running)}.`);
}

export function switchWarnings(ctx, to) {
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

export function showSwitchWarning(ctx, to, lines, onConfirm, onCancel) {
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

export function clearSwitchWarning(ctx) {
  const el = ctx.state.switchWarnEl;
  if (!el || el.hidden) return;
  el.hidden = true;
  el.replaceChildren();
}

export function commitModelSwitch(ctx, to) {
  const s = ctx.state;
  clearSwitchWarning(ctx);
  const { note: removed } = s.docSettings.reconcile(currentModel(ctx), { silent: true });

  const midReply = Boolean(s.stream) && s.stream.targetConvId === s.activeId;
  s.committedModelId = to;
  ctx.chat.closePromptPreview();
  const cold = isCold(ctx, to);
  const notes = [];
  if (midReply) {
    notes.push(`The reply in progress finishes on the previous model. Your next message ${cold ? 'loads' : 'uses'} ${to}.`);
  } else if (cold) {
    notes.push(`${to} is not loaded — your first message loads it, or press Load to do it now.`);
  }
  if (removed) notes.push(removed);
  if (notes.length || !isGeneratingNote(s.statusEl.textContent)) ctx.chat.showStatus(notes.join(' '));
  if (s.activeId) {
    const convId = s.activeId;
    api.updateConversation(convId, { model_id: to })
      .then(() => { if (ctx.alive && s.activeId === convId) ctx.chat.warmSoon(); })
      .catch((err) => {
        console.warn('model_id save failed', err);
        if (ctx.alive && s.activeId === convId) {
          ctx.chat.showStatus(`The model choice was not saved (${err.message}). `
            + 'This conversation may reopen on its previous model.', true);
        }
      });
    const conv = s.conversations.find((c) => c.id === s.activeId);
    if (conv) conv.model_id = to;
  }
  drawer.requestRebuild({ force: true });
  refreshThinkBtn(ctx);
  ctx.chat.refreshAttachBtn();
  refreshLoadBtn(ctx);
  priceStagedImages(ctx);
  renderMessages(ctx);
}

export function thinkingLabelText(ctx) {
  const s = ctx.state;
  const caps = ctx.chat.currentCaps();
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

export function refreshThinkBtn(ctx) {
  const s = ctx.state;
  const caps = ctx.chat.currentCaps();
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

export function currentModelRow(ctx) {
  const s = ctx.state;
  return s.models.find((m) => m.id === s.modelSelect.value) ?? null;
}

export function currentThinking(ctx) { return rowThinking(currentModelRow(ctx)); }
export function currentModel(ctx) { return rowModel(currentModelRow(ctx)); }
export function currentThinkingDefault(ctx) { return currentModelRow(ctx)?.thinking_default ?? null; }

export function currentProvider(ctx) {
  const s = ctx.state;
  return s.adminRows?.get(s.modelSelect.value)?.provider
    ?? currentModelRow(ctx)?.provider
    ?? null;
}

export function effectiveThinking(ctx) {
  return !isThinkingOff(currentModel(ctx), ctx.state.settingsBag.raw(), {
    modelDefaults: { enable_thinking: currentThinkingDefault(ctx) },
    samplerDefaults: currentModelRow(ctx)?.sampler_defaults ?? null,
  });
}

// ---------------------------------------------------------------------------
// prompt preview & attach chrome
// ---------------------------------------------------------------------------

