// Loom SQLite saved weaves & .loom.json export helpers extracted from
// applets/loom/index.js.

import { armedConfirm, createEl, downloadBlob } from '../../js/utils.js';
import { api } from '../../js/api.js';
import { nodeText, serializeWeave, deserializeWeave } from './weave.js';

export function hasWeaveContent(weave) {
  if (!weave?.nodes) return false;
  if (Object.keys(weave.nodes).length > 1) return true;
  const root = weave.nodes[weave.rootId];
  if (!root) return false;
  if (nodeText(root).trim().length > 0) return true;
  return (root.blocks || []).some((b) => b.type === 'image');
}

export function hasUnsavedWeaveChanges(s) {
  return hasWeaveContent(s.weave) && (s.savedWeaveId !== s.weave.id || s.weaveDirty);
}

export function markWeaveDirty(ctx) {
  ctx.state.weaveDirty = true;
  ctx.state.weaveRev = (ctx.state.weaveRev ?? 0) + 1;
  renderSaveState(ctx);
}

export function renderSaveState(ctx) {
  const s = ctx.state;
  const isSaved = s.savedWeaveId === s.weave.id;
  const state = !isSaved ? 'scratchpad' : (s.weaveDirty ? 'dirty' : 'saved');
  const label = !isSaved ? 'Scratchpad' : (s.weaveDirty ? 'Saved · edited' : 'Saved');
  if (s.saveBadgeEl) {
    s.saveBadgeEl.textContent = label;
    s.saveBadgeEl.dataset.state = state;
  }
  if (s.weavesTriggerEl) {
    s.weavesTriggerEl.dataset.saveState = state;
    s.weavesTriggerEl.title = `Weave actions (${label})`;
  }
}


// Every way of putting another weave on screen (New, Open, Import) goes through
// here, so none of them can leave the last weave's prompt or selection behind.
export function replaceWeave(ctx, weave, { savedId = null, settings = weave.settings } = {}) {
  const s = ctx.state;
  if (s.running) ctx.loomApi.stopRun();
  s.weave = weave;
  s.carriedBar?.clear?.();
  s.savedWeaveId = savedId;
  s.weaveDirty = false;
  s.weaveRev = (s.weaveRev ?? 0) + 1;
  s.splitTarget = null;
  s.editingAncId = null;
  s.hoverSiblingId = null;
  s.collapsedIds.clear();
  s.activeImageKey = null;
  s.canvasCtrl?.resetFit();
  ctx.loomApi.adoptSettings(settings);
  ctx.loomApi.renderAll();
}

function captureSettings(s) {
  s.weave.settings = {
    systemPrompt: s.systemPrompt || '',
    presetIds: [...s.appliedPresetIds],
    params: s.settingsBag.snapshot(),
  };
}

export function exportWeaveJson(ctx) {
  const s = ctx.state;
  captureSettings(s);
  const payload = JSON.stringify(serializeWeave(s.weave, { includeMedia: true }), null, 2);
  const blob = new Blob([payload], { type: 'application/json' });
  const filename = `${(s.weave.title || 'weave').replace(/[^a-z0-9_-]+/gi, '_')}.loom.json`;
  downloadBlob(blob, filename);
}

export async function refreshSavedWeaves(ctx) {
  const s = ctx.state;
  try {
    const res = await api.listLoomWeaves({ signal: ctx.signal });
    if (!ctx.alive) return;
    s.savedWeaves = Array.isArray(res?.weaves) ? res.weaves : [];
    renderSavedWeavesList(ctx);
  } catch (err) {
    if (!ctx.alive) return;
    s.savedWeavesListEl?.replaceChildren(
      createEl('div', { class: 'loom-saved-empty' }, [`Could not load saved weaves: ${err.message}`]),
    );
  }
}

export function renderSavedWeavesList(ctx) {
  const s = ctx.state;
  if (!s.savedWeavesListEl) return;
  const items = s.savedWeaves || [];
  if (s.savedWeavesCountEl) {
    s.savedWeavesCountEl.textContent = String(items.length);
  }
  if (!items.length) {
    s.savedWeavesListEl.replaceChildren(
      createEl('div', { class: 'loom-saved-empty' }, ['No saved weaves yet.']),
    );
    return;
  }

  const rows = items.map((item) => {
    const isCurrent = item.id === s.savedWeaveId;
    const metaParts = [`${item.node_count}n`];
    if (item.media_count) metaParts.push(`${item.media_count} img`);

    const openBtn = createEl('button', {
      type: 'button',
      class: 'loom-saved-row__open',
      title: `Open "${item.title}"`,
    }, [
      createEl('span', { class: 'loom-saved-row__title' }, [item.title || 'Untitled weave']),
      createEl('span', { class: 'loom-saved-row__meta' }, [metaParts.join(' · ')]),
    ]);

    armedConfirm(
      openBtn,
      () => openSavedWeave(ctx, item.id),
      'Replace?',
      () => hasUnsavedWeaveChanges(s),
      () => `${item.id}:${s.weave.id}`,
    );

    const delBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost loom-saved-row__del',
      title: `Delete "${item.title}"`,
      'aria-label': `Delete ${item.title || 'saved weave'}`,
    }, ['×']);
    delBtn.addEventListener('click', (e) => e.stopPropagation());
    armedConfirm(
      delBtn,
      () => deleteSavedWeave(ctx, item.id),
      'Del?',
      null,
      () => item.id,
    );

    return createEl('div', {
      class: `loom-saved-row${isCurrent ? ' loom-saved-row--current' : ''}`,
      dataset: { weaveId: item.id },
    }, [openBtn, delBtn]);
  });

  s.savedWeavesListEl.replaceChildren(...rows);
}

export async function saveCurrentWeave(ctx) {
  const s = ctx.state;
  if (s.saveWeaveBtn) s.saveWeaveBtn.disabled = true;
  const startId = s.weave.id;
  const startRev = s.weaveRev ?? 0;
  try {
    captureSettings(s);
    const payload = serializeWeave(s.weave, { includeMedia: true });
    await api.saveLoomWeave(
      startId,
      { title: s.weave.title, weave: payload },
      { signal: ctx.signal },
    );
    if (!ctx.alive) return;
    if (s.weave.id === startId) {
      s.savedWeaveId = startId;
      if ((s.weaveRev ?? 0) === startRev) s.weaveDirty = false;
      renderSaveState(ctx);
    }
    await refreshSavedWeaves(ctx);
    ctx.loomApi.showStatus(`Saved "${s.weave.title}" to data/loom.db.`);
  } catch (err) {
    if (ctx.alive) ctx.loomApi.showStatus(`Save failed: ${err.message}`, true);
  } finally {
    if (ctx.alive && s.saveWeaveBtn) s.saveWeaveBtn.disabled = false;
  }
}

export async function openSavedWeave(ctx, id) {
  const s = ctx.state;
  const seq = (s.openWeaveSeq = (s.openWeaveSeq ?? 0) + 1);
  try {
    const res = await api.getLoomWeave(id, { signal: ctx.signal });
    if (!ctx.alive || s.openWeaveSeq !== seq) return;
    const weave = deserializeWeave(res.weave);
    replaceWeave(ctx, weave, { savedId: res.id || weave.id });
    s.weavesPopover.hidePopover?.();
    ctx.loomApi.showStatus(`Opened "${s.weave.title}".`);
  } catch (err) {
    if (ctx.alive) ctx.loomApi.showStatus(`Open failed: ${err.message}`, true);
  }
}

export async function deleteSavedWeave(ctx, id) {
  const s = ctx.state;
  try {
    await api.deleteLoomWeave(id, { signal: ctx.signal });
    if (!ctx.alive) return;
    if (s.savedWeaveId === id) {
      s.savedWeaveId = null;
      s.weaveDirty = hasWeaveContent(s.weave);
      renderSaveState(ctx);
    }
    await refreshSavedWeaves(ctx);
    ctx.loomApi.showStatus('Deleted saved weave.');
  } catch (err) {
    if (ctx.alive) ctx.loomApi.showStatus(`Delete failed: ${err.message}`, true);
  }
}

