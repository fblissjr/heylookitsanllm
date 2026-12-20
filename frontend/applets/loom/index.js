// /loom spatial multimodal workbench UI controller.
// Reuses /js/api.js, /js/streaming.js, /js/image-prep.js, /js/settings.js,
// /core/drawer.js, /js/preset-bar.js, /js/prompt-section.js, and /js/storage.js.

import { createApplet } from '../../core/applet.js';
import { armedConfirm, createEl, downloadBlob, fillOptions, setStatus } from '../../js/utils.js';
import { appendPlainText } from '../../js/markdown-stream.js';
import { createTailFollower } from '../../js/tail-follow.js';
import { api } from '../../js/api.js';
import {
  createSettingsBag, rowModel, rowThinking, droppedNote,
  carrySamplerParamsForNewDoc, createCarriedBar,
} from '../../js/settings.js';
import * as drawer from '../../core/drawer.js';
import { createPresetBar } from '../../js/preset-bar.js';
import { createPromptSection } from '../../js/prompt-section.js';
import { mountHotkeysModal } from '../../js/hotkeys.js';

import {
  createWeave, nodeText, setNodeText, nodeImages, getPath, getChildren, getSiblings,
  buildChildrenMap, addImageBlock, removeImageBlock, setImageRole, addReticle, removeReticle,
  appendNode, splitNodeAt, toggleStar, getWeaveStats, deleteSubtree,
  serializeWeave, deserializeWeave,
} from './weave.js';
import {
  SUBSTRATES, availableForkLenses, resolveArmOverride,
  compileMessagesRequest, parseTupleRoll, extractSpeakers,
} from './substrates.js';
import {
  prepareMediaFile, buildReticleCrop, runSequentialForks,
} from './runner.js';
import { createCanvasController } from './canvas.js';
import { collectPathImages, renderVisualStage } from './stage.js';

const PAINT_INTERVAL_MS = 66;
const SUPPORTS_ANCHOR_POS = typeof CSS !== 'undefined' && CSS.supports?.('position-area: block-end');

const SUBSTRATE_LABELS = Object.freeze({
  raw: 'Weave',
  voices: 'Voices',
  tuple: 'Slot',
});

export default createApplet({
  async setup(ctx) {
    const s = ctx.state;
    s.models = [];
    s.presets = [];
    s.modelId = '';
    s.substrate = 'raw';
    s.systemPrompt = '';
    s.appliedPresetIds = [];
    s.forkCount = 2;
    s.armOverrides = [
      { lensId: 'wild' },
      { lensId: 'dola' },
    ];
    s.tupleLocks = { form: '', era: '', tone: '' };
    s.tupleLocked = { form: false, era: false, tone: false };
    s.nextSpeaker = '';
    s.attachReticleCrops = true;
    s.stageMode = 'split'; // 'split' | 'strip' | 'full'
    s.activeImageKey = null;
    s.leftTab = 'tree'; // 'tree' | 'canvas' | 'compare'
    s.phonePane = 'write'; // 'write' | 'explore'
    s.monoMode = false;
    s.starredOnly = false;
    s.collapsedIds = new Set();
    s.splitTarget = null; // { nodeId, offset }
    s.editingAncId = null;
    s.hoverSiblingId = null;
    s.streamingNodeIds = new Set();
    s.running = null; // { controller }
    s.weave = createWeave();
    s.savedWeaveId = null;
    s.weaveDirty = false;
    s.savedWeaves = [];
    s.settingsBag = createSettingsBag();

    buildShell(ctx);

    s.presetBar = createPresetBar(ctx, {
      noun: 'weave',
      bag: s.settingsBag,
      getPrompt: () => s.systemPrompt || null,
      setPrompt: (v) => {
        s.systemPrompt = v ?? '';
        s.promptSection.setValue(s.systemPrompt);
      },
      onStatus: (text, isError) => showStatus(ctx, text, isError),
      docId: () => s.weave.id,
      onIndicator: (info) => {
        const hasOverrides = Boolean(
          info || s.appliedPresetIds?.length || s.systemPrompt || Object.keys(s.settingsBag.snapshot()).length,
        );
        ctx.shell.setSettingsBadge(
          hasOverrides,
          info ? `Settings — active preset: ${info.name}` : 'Settings — active weave overrides',
        );
      },
      getStack: () => s.appliedPresetIds,
      setStack: (ids) => { s.appliedPresetIds = Array.isArray(ids) ? ids.filter(Boolean) : []; },
      model: () => selectedRowModel(ctx),
    });

    s.promptSection = createPromptSection(ctx, {
      owner: () => s.weave.id,
      get: () => s.systemPrompt,
      set: (v) => { s.systemPrompt = v ?? ''; },
      persist: () => {},
      onEdit: () => s.presetBar.updateProvenance(),
      label: 'System prompt override for /loom',
    });

    s.hotkeysDialog = mountHotkeysModal();

    const unregister = ctx.shell.registerDrawer({
      bag: s.settingsBag,
      caps: () => selectedModelRow(ctx)?.capabilities ?? [],
      thinking: () => rowThinking(selectedModelRow(ctx)),
      requestFields: () => selectedModelRow(ctx)?.engine?.decoding?.request_fields?.value ?? null,
      modelDefaults: () => ({ enable_thinking: selectedModelRow(ctx)?.thinking_default ?? null }),
      samplerDefaults: () => selectedModelRow(ctx)?.sampler_defaults ?? null,
      samplerSources: () => selectedModelRow(ctx)?.sampler_sources ?? null,
      samplers: 'enabled',
      scope: () => 'Applies to Fork 1 and any Arm without an override.',
      sections: () => [s.presetBar.buildSection(), s.promptSection.element],
      onOpen: s.presetBar.onDrawerOpen,
    });
    ctx.onTeardown(unregister);

    s.paint = ctx.throttleTime(() => {
      if (!ctx.active) return;
      syncStreamingTail(ctx);
      if (!patchLeftPaneNodesInPlace(ctx, s.streamingNodeIds)) {
        renderLeftPane(ctx);
      }
      renderFooter(ctx);
    }, PAINT_INTERVAL_MS);

    s.syncEditMirrors = ctx.throttleTime(() => {
      if (!ctx.active) return;
      // On narrow iPhone screens in Write mode, the Explore pane is hidden:
      // skip rebuilding the entire Tree/Canvas on every keystroke burst.
      if (!(isPhoneViewport(ctx) && s.phonePane === 'write')) {
        if (!patchLeftPaneNodesInPlace(ctx, [s.weave.activeId])) {
          renderLeftPane(ctx);
        }
      }
      renderFooter(ctx);
      renderPhoneSwitch(ctx);
    }, 120);

    ctx.onHide(() => {
      s.paint?.cancel?.();
      s.syncEditMirrors?.cancel?.();
    });

    const onKeyDown = (e) => { if (ctx.alive && ctx.active) handleGlobalKey(ctx, e); };
    document.addEventListener('keydown', onKeyDown);
    ctx.onTeardown(() => document.removeEventListener('keydown', onKeyDown));

    const onPaste = (e) => { if (ctx.alive && ctx.active) handleDocumentPaste(ctx, e); };
    document.addEventListener('paste', onPaste);
    ctx.onTeardown(() => document.removeEventListener('paste', onPaste));

    const [modelsList, presetsList] = await Promise.all([
      ctx.server.getModels({ signal: ctx.signal }).catch((err) => {
        if (ctx.alive) showStatus(ctx, `Could not load models: ${err.message}`, true);
        return [];
      }),
      ctx.server.getPresets({ signal: ctx.signal }).catch(() => []),
    ]);
    if (!ctx.alive) return;

    s.models = (modelsList ?? []).filter((m) => !m.engine?.embedding && !m.engine?.audio);
    s.presets = [...(presetsList ?? [])];
    s.presetBar.refresh({ force: false }).catch(() => {});
    fillOptions(s.modelSelect, s.models.map((m) => m.id));
    s.modelId = s.modelSelect.value || '';
    reconcileArmLensesForModel(ctx);
    reconcileForModel(ctx);
    if (ctx.intent?.seedText) {
      applyHandoffIntent(ctx, ctx.intent);
    }
    renderAll(ctx);
    s.mainEl.dataset.mounted = 'loom';
  },
  suspend(ctx) {
    const s = ctx.state;
    s.paint?.cancel?.();
    s.syncEditMirrors?.cancel?.();
  },
  async activate(ctx, intent, { wasActive = false } = {}) {
    if (!wasActive) {
      try {
        const modelsList = await ctx.server.getModels({ signal: ctx.signal });
        if (!ctx.alive) return;
        const s = ctx.state;
        const prev = s.modelId;
        s.models = (modelsList ?? []).filter((m) => !m.engine?.embedding && !m.engine?.audio);
        fillOptions(s.modelSelect, s.models.map((m) => m.id));
        if (prev && s.models.some((m) => m.id === prev)) {
          s.modelSelect.value = prev;
        }
        s.modelId = s.modelSelect.value || '';
        reconcileArmLensesForModel(ctx);
        reconcileForModel(ctx);
        renderAll(ctx);
      } catch {
        // Keep the existing model list if the refresh fails transiently.
      }
    }
    if (intent?.seedText) {
      applyHandoffIntent(ctx, intent);
    }
  },
});

function selectedModelRow(ctx) {
  return ctx.state.models.find((m) => m.id === ctx.state.modelId) || null;
}

function selectedRowModel(ctx) {
  return rowModel(selectedModelRow(ctx));
}

function reconcileArmLensesForModel(ctx) {
  const s = ctx.state;
  const row = selectedModelRow(ctx);
  if (!row) return;
  const caps = new Set(row.capabilities || []);
  // Default Fork 3 lens falls back to Sharp if the active model does not advertise DoLa.
  const ov3 = s.armOverrides[1];
  if (ov3 && !ov3.model && ov3.lensId === 'dola' && !caps.has('layer_contrast')) {
    ov3.lensId = 'sharp';
  }
}

function reconcileForModel(ctx) {
  const removed = droppedNote(ctx.state.settingsBag.reconcile(selectedRowModel(ctx)));
  if (removed) showStatus(ctx, removed);
  drawer.requestRebuild({ force: true });
}

function applyHandoffIntent(ctx, intent) {
  const s = ctx.state;
  const seedText = String(intent?.seedText ?? '').trim();
  if (!seedText) return;
  if (s.running) stopRun(ctx);

  if (intent.modelId && s.models.some((m) => m.id === intent.modelId)) {
    s.modelId = intent.modelId;
    if (s.modelSelect) s.modelSelect.value = intent.modelId;
    reconcileArmLensesForModel(ctx);
    reconcileForModel(ctx);
  }
  if (typeof intent.systemPrompt === 'string' && intent.systemPrompt.trim()) {
    s.systemPrompt = intent.systemPrompt;
    s.promptSection?.setValue(s.systemPrompt);
  }

  // Non-destructive handoff: if the current weave is empty, seed its root;
  // otherwise branch cleanly off the root so prior work is preserved.
  const title = intent.title ? String(intent.title).slice(0, 64) : '';
  if (!hasWeaveContent(s.weave)) {
    if (title) s.weave.title = title;
    setNodeText(s.weave, s.weave.rootId, seedText);
    s.weave.activeId = s.weave.rootId;
  } else {
    const child = appendNode(s.weave, s.weave.rootId, {
      kind: 'edit',
      text: seedText,
      select: true,
    });
    s.weave.activeId = child.id;
  }
  s.splitTarget = null;
  s.editingAncId = null;
  s.hoverSiblingId = null;
  if (isPhoneViewport(ctx)) {
    s.phonePane = 'write';
    if (s.splitEl) s.splitEl.dataset.phonePane = 'write';
  }
  s.weaveDirty = true;
  renderAll(ctx);
  showStatus(ctx, `Branched from ${intent.source || 'another applet'} — ready to fork.`);
}

function hasWeaveContent(weave) {
  if (!weave?.nodes) return false;
  if (Object.keys(weave.nodes).length > 1) return true;
  const root = weave.nodes[weave.rootId];
  if (!root) return false;
  if (nodeText(root).trim().length > 0) return true;
  return (root.blocks || []).some((b) => b.type === 'image');
}

function hasUnsavedWeaveChanges(s) {
  return hasWeaveContent(s.weave) && (s.savedWeaveId !== s.weave.id || s.weaveDirty);
}

function markWeaveDirty(ctx) {
  ctx.state.weaveDirty = true;
  ctx.state.weaveRev = (ctx.state.weaveRev ?? 0) + 1;
  renderSaveState(ctx);
}

function renderSaveState(ctx) {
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

function isPhoneViewport(ctx = null) {
  const w = ctx?.el?.clientWidth ?? 0;
  if (w > 0) return w <= 768;
  return typeof window !== 'undefined' && window.matchMedia?.('(max-width: 768px)').matches;
}

function showStatus(ctx, text, isError = false) {
  if (!ctx.state.statusEl) return;
  setStatus(ctx.state.statusEl, text, isError);
  ctx.state.statusEl.classList.toggle('loom-status--error', Boolean(isError && text));
}

function shortModelName(modelId) {
  if (!modelId) return '';
  return String(modelId).split('/').pop();
}

function attachPopoverPositioner(popoverEl, triggerEl, placement = 'below') {
  const anchorName = `--${popoverEl.id}`;
  if (SUPPORTS_ANCHOR_POS) {
    triggerEl.style.anchorName = anchorName;
    popoverEl.style.positionAnchor = anchorName;
    return;
  }
  popoverEl._posTrigger = triggerEl;
  popoverEl._posPlacement = placement;
  if (popoverEl._posBound) return;
  popoverEl._posBound = true;
  popoverEl.addEventListener('beforetoggle', (e) => {
    if (e.newState !== 'open') return;
    requestAnimationFrame(() => {
      const trig = popoverEl._posTrigger;
      if (!trig || !trig.isConnected) return;
      const tr = trig.getBoundingClientRect();
      const pr = popoverEl.getBoundingClientRect();
      const pad = 8;
      let left = tr.left;
      if (left + pr.width > window.innerWidth - pad) {
        left = Math.max(pad, window.innerWidth - pr.width - pad);
      }
      const pl = popoverEl._posPlacement || 'below';
      let top = pl === 'above' ? tr.top - pr.height - 6 : tr.bottom + 4;
      if (top < pad) top = tr.bottom + 4;
      if (top + pr.height > window.innerHeight - pad) {
        top = Math.max(pad, tr.top - pr.height - 6);
      }
      popoverEl.style.position = 'fixed';
      popoverEl.style.margin = '0';
      popoverEl.style.inset = 'auto';
      popoverEl.style.left = `${Math.round(left)}px`;
      popoverEl.style.top = `${Math.round(top)}px`;
    });
  });
}

function makePlainEditable(el) {
  el.setAttribute('contenteditable', 'plaintext-only');
  if (el.contentEditable !== 'plaintext-only') {
    el.setAttribute('contenteditable', 'true');
  }
}

function readEditableText(el) {
  if (!el) return '';
  const text = el.textContent ?? '';
  return text === '\n' && el.children.length === 1 && el.firstElementChild?.tagName === 'BR'
    ? ''
    : text;
}

function caretOffsetInNode(rootEl) {
  const sel = window.getSelection?.();
  if (!sel || sel.rangeCount === 0) return null;
  const range = sel.getRangeAt(0);
  if (!rootEl.contains(range.startContainer)) return null;
  const pre = document.createRange();
  pre.selectNodeContents(rootEl);
  pre.setEnd(range.startContainer, range.startOffset);
  return pre.toString().length;
}

function focusEndOfEditable(el) {
  if (!el) return;
  el.focus();
  const sel = window.getSelection?.();
  if (!sel) return;
  const range = document.createRange();
  range.selectNodeContents(el);
  range.collapse(false);
  sel.removeAllRanges();
  sel.addRange(range);
}

// ---------------------------------------------------------------------------
// DOM shell (50/50 resizable spatial split + native popovers + Tapestry footer)
// ---------------------------------------------------------------------------

function buildShell(ctx) {
  const s = ctx.state;
  const weaveSlot = createEl('div', { id: 'loom-weave-slot', class: 'loom-weave-slot' });
  const headerCenter = createEl('div', { id: 'loom-header-center', class: 'loom-header__center' });
  const headerActions = createEl('div', { id: 'loom-header-actions', class: 'loom-header__actions' });
  const headerEl = createEl('div', { class: 'loom-header' }, [
    createEl('div', { class: 'loom-header__left' }, [weaveSlot]),
    headerCenter,
    headerActions,
  ]);
  const phoneSwitch = createEl('nav', { id: 'loom-phone-switch', class: 'loom-phone-switch', 'aria-label': 'Workspace view' });
  s.mainEl = createEl('div', { id: 'loom-main', class: 'loom-main' });
  const footerEl = createEl('footer', { id: 'loom-footer', class: 'loom-footer' });
  s.rootEl = createEl('div', { class: 'loom-app' }, [headerEl, phoneSwitch, s.mainEl, footerEl]);

  // Hidden file inputs reused across triggers
  s.importInput = createEl('input', { type: 'file', accept: 'application/json,.json', hidden: true });
  s.importInput.addEventListener('change', async () => {
    const file = s.importInput.files?.[0];
    s.importInput.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      if (s.running) stopRun(ctx);
      s.weave = deserializeWeave(text);
      s.carriedBar?.clear?.();
      s.savedWeaveId = null;
      s.weaveDirty = false;
      s.splitTarget = null;
      s.editingAncId = null;
      s.hoverSiblingId = null;
      s.collapsedIds.clear();
      s.canvasCtrl?.resetFit();
      renderAll(ctx);
      showStatus(ctx, `Imported "${s.weave.title}".`);
    } catch (err) {
      showStatus(ctx, `Import failed: ${err.message}`, true);
    }
  });

  s.imageInput = createEl('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true });
  s.imageInput.addEventListener('change', () => {
    const files = [...(s.imageInput.files || [])];
    s.imageInput.value = '';
    if (files.length) attachImageFiles(ctx, files, 'scene');
  });

  // Top bar left: Weaves popover slot + inline title
  const weavesPopoverId = 'loom-weaves-popover';
  const weavesTrigger = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost loom-weave-trigger',
    popovertarget: weavesPopoverId,
    dataset: { saveState: 'scratchpad' },
    title: 'Weave actions (Scratchpad)',
  }, ['Weaves ▾']);
  s.weavesTriggerEl = weavesTrigger;

  const saveWeaveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Save weave']);
  const newWeaveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['New weave']);
  const importWeaveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Import .loom.json…']);
  const exportWeaveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Export .loom.json']);
  s.saveWeaveBtn = saveWeaveBtn;
  s.saveBadgeEl = createEl('span', {
    class: 'loom-pill loom-save-badge',
    dataset: { state: 'scratchpad' },
  }, ['Scratchpad']);
  s.weavesStatsEl = createEl('span', { class: 'loom-pill' }, ['1 node']);
  s.savedWeavesCountEl = createEl('span', { class: 'loom-pill' }, ['0']);
  s.savedWeavesListEl = createEl('div', { class: 'loom-saved-list' });

  s.weavesPopover = createEl('div', {
    id: weavesPopoverId,
    popover: 'auto',
    class: 'loom-popover loom-popover--below',
  }, [
    createEl('div', { class: 'loom-popover__head' }, [
      createEl('span', {}, ['Current weave']),
      createEl('span', { class: 'loom-popover__head-pills' }, [
        s.saveBadgeEl,
        s.weavesStatsEl,
      ]),
    ]),
    createEl('div', { class: 'loom-popover__actions' }, [
      saveWeaveBtn,
      newWeaveBtn,
      importWeaveBtn,
      exportWeaveBtn,
    ]),
    createEl('div', { class: 'loom-saved-section' }, [
      createEl('div', { class: 'loom-popover__head' }, [
        createEl('span', {}, ['Saved weaves']),
        s.savedWeavesCountEl,
      ]),
      s.savedWeavesListEl,
    ]),
    createEl('p', { class: 'loom-popover__note' }, [
      'Weaves start as an in-memory scratchpad. Click "Save weave" to persist to data/loom.db, or export .loom.json anytime.',
    ]),
  ]);

  attachPopoverPositioner(s.weavesPopover, weavesTrigger, 'below');

  const onNewWeave = () => {
    if (s.running) stopRun(ctx);
    const preset = s.presetBar.presetForNewDoc();
    const basePresetParams = preset?.params ? { ...preset.params } : {};
    const carried = carrySamplerParamsForNewDoc(s.settingsBag, selectedRowModel(ctx), basePresetParams);
    s.settingsBag.apply(carried.params, { silent: true });
    s.weave = createWeave();
    s.savedWeaveId = null;
    s.weaveDirty = false;
    s.splitTarget = null;
    s.editingAncId = null;
    s.hoverSiblingId = null;
    s.collapsedIds.clear();
    s.activeImageKey = null;
    s.canvasCtrl?.resetFit();
    s.weavesPopover.hidePopover?.();
    renderAll(ctx);
    if (carried.carriedKeys.length > 0) {
      s.carriedBar?.show(`Carried: ${carried.summary}`, () => {
        s.settingsBag.apply(basePresetParams);
        drawer.requestRebuild({ force: true });
      });
    } else {
      s.carriedBar?.clear?.();
    }
    showStatus(ctx, 'Started new weave.');
  };

  saveWeaveBtn.addEventListener('click', () => saveCurrentWeave(ctx));
  armedConfirm(
    newWeaveBtn,
    onNewWeave,
    'New weave?',
    () => hasWeaveContent(s.weave),
    () => s.weave.id,
  );
  s.weavesPopover.addEventListener('toggle', (e) => {
    if (e.newState === 'open') {
      refreshSavedWeaves(ctx);
    } else {
      newWeaveBtn.disarm?.();
      for (const btn of s.savedWeavesListEl.querySelectorAll('button')) {
        btn.disarm?.();
      }
    }
  });
  importWeaveBtn.addEventListener('click', () => {
    s.weavesPopover.hidePopover?.();
    s.importInput.click();
  });
  exportWeaveBtn.addEventListener('click', () => {
    s.weavesPopover.hidePopover?.();
    exportWeaveJson(ctx);
  });

  s.titleInput = createEl('input', {
    class: 'loom-title-input',
    type: 'text',
    'aria-label': 'Weave title',
    placeholder: 'Untitled weave',
    value: s.weave.title || '',
  });
  s.titleInput.addEventListener('input', () => {
    s.weave.title = s.titleInput.value.trim() || 'Untitled weave';
    markWeaveDirty(ctx);
  });

  weaveSlot?.replaceChildren(weavesTrigger, s.weavesPopover, s.titleInput);

  // Top bar center: model selector + streamlined mode switcher (Weave | Voices | Slot)
  s.modelSelect = createEl('select', { class: 'input loom-model-select', 'aria-label': 'Model' });
  s.modelSelect.addEventListener('change', () => {
    s.modelId = s.modelSelect.value;
    reconcileArmLensesForModel(ctx);
    reconcileForModel(ctx);
    renderActionBar(ctx);
    renderArmPopovers(ctx);
  });

  s.substrateBtns = {};
  const modeSeg = createEl(
    'div',
    { class: 'loom-seg', role: 'tablist', 'aria-label': 'Weave mode' },
    SUBSTRATES.map((sub) => {
      const btn = createEl('button', {
        type: 'button',
        class: `loom-seg__btn${s.substrate === sub ? ' loom-seg__btn--active' : ''}`,
        role: 'tab',
        'aria-selected': String(s.substrate === sub),
        dataset: { substrate: sub },
      }, [SUBSTRATE_LABELS[sub]]);
      btn.addEventListener('click', () => {
        setSubstrate(ctx, sub);
      });
      s.substrateBtns[sub] = btn;
      return btn;
    }),
  );
  headerCenter?.replaceChildren(s.modelSelect, modeSeg);

  // Top bar right: Aa/Mono toggle + settings drawer button (mounted right after buildShell)
  s.monoBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost loom-mono-toggle',
    'aria-pressed': 'false',
    title: 'Toggle prose / monospace font (m)',
  }, ['Aa']);
  s.monoBtn.addEventListener('click', () => toggleMono(ctx));
  headerActions?.replaceChildren(s.monoBtn, s.importInput, s.imageInput);

  // Phone companion switcher (<= 768px)
  s.phoneWriteBtn = createEl('button', {
    type: 'button',
    class: 'loom-seg__btn loom-seg__btn--active',
    'aria-pressed': 'true',
    dataset: { phonePane: 'write' },
  }, ['Write']);
  s.phoneExploreBtn = createEl('button', {
    type: 'button',
    class: 'loom-seg__btn',
    'aria-pressed': 'false',
    dataset: { phonePane: 'explore' },
  }, ['Explore (1)']);
  s.phoneWriteBtn.addEventListener('click', () => setPhonePane(ctx, 'write'));
  s.phoneExploreBtn.addEventListener('click', () => setPhonePane(ctx, 'explore'));
  phoneSwitch?.replaceChildren(
    createEl('div', { class: 'loom-seg' }, [s.phoneWriteBtn, s.phoneExploreBtn]),
  );

  // Left Pane: Visual Stage Dock + Stage Splitter + Explorer Tab Bar + Views
  s.stageDockEl = createEl('div', { class: 'loom-stage-dock', hidden: true });
  s.stageSplitterEl = createEl('div', {
    class: 'loom-stage-splitter',
    role: 'separator',
    'aria-orientation': 'horizontal',
    'aria-label': 'Resize visual stage',
    hidden: true,
  });

  s.leftTabBtns = {};
  const leftTabs = [
    { id: 'tree', label: 'Tree' },
    { id: 'canvas', label: 'Canvas' },
    { id: 'compare', label: 'Compare' },
  ];
  const paneTabList = createEl(
    'div',
    { class: 'loom-pane-tabs', role: 'tablist', 'aria-label': 'Branch view' },
    leftTabs.map((t) => {
      const btn = createEl('button', {
        type: 'button',
        class: `loom-pane-tab${s.leftTab === t.id ? ' loom-pane-tab--active' : ''}`,
        role: 'tab',
        'aria-selected': String(s.leftTab === t.id),
        dataset: { leftTab: t.id },
      }, [t.label]);
      btn.addEventListener('click', () => setLeftTab(ctx, t.id));
      s.leftTabBtns[t.id] = btn;
      return btn;
    }),
  );

  s.starFilterBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost loom-star-filter',
    'aria-pressed': 'false',
    title: 'Filter to starred branches',
    hidden: true,
  }, ['★ 0']);
  s.starFilterBtn.addEventListener('click', () => {
    s.starredOnly = !s.starredOnly;
    renderLeftPane(ctx);
  });

  const paneBar = createEl('div', { class: 'loom-pane-bar' }, [
    paneTabList,
    createEl('div', { class: 'loom-pane-bar__right' }, [s.starFilterBtn]),
  ]);

  s.treeViewEl = createEl('div', { class: 'loom-tree-view' });
  s.compareViewEl = createEl('div', { class: 'loom-compare-view', hidden: true });
  s.canvasCtrl = createCanvasController({
    onSelect: (id) => selectNode(ctx, id, { switchToWriteOnPhone: true }),
    onHover: (id) => setHoverSibling(ctx, id),
    onToggleStar: (id) => {
      toggleStar(s.weave, id);
      markWeaveDirty(ctx);
      renderAll(ctx);
    },
    isStreaming: (id) => s.streamingNodeIds.has(id),
  });
  s.canvasCtrl.element.hidden = true;
  ctx.onTeardown(() => s.canvasCtrl?.dispose?.());

  s.leftBodyEl = createEl('div', { class: 'loom-left-body' }, [
    s.treeViewEl,
    s.canvasCtrl.element,
    s.compareViewEl,
  ]);

  s.leftEl = createEl('section', { class: 'loom-left', 'aria-label': 'Visual stage and branch explorer' }, [
    s.stageDockEl,
    s.stageSplitterEl,
    paneBar,
    s.leftBodyEl,
  ]);

  // Vertical resizable splitter between Left and Right panes
  s.splitterEl = createEl('div', {
    class: 'loom-splitter',
    role: 'separator',
    tabindex: '0',
    'aria-orientation': 'vertical',
    'aria-label': 'Resize explorer and document panes',
    'aria-valuemin': '25',
    'aria-valuemax': '75',
    'aria-valuenow': '50',
  });

  // Right Pane: Mode Strip + Editorial Document + Slim Action Strip
  s.modeStripEl = createEl('div', { class: 'loom-mode-strip', hidden: true });
  s.thinkSlotEl = createEl('div');
  s.splitBarSlotEl = createEl('div');
  s.ancEditorSlotEl = createEl('div');
  s.proseEl = createEl('div', { class: 'loom-prose' });
  s.startersEl = createEl('div', { class: 'loom-starters' });

  const docInner = createEl('div', { class: 'loom-doc__inner' }, [
    s.thinkSlotEl,
    s.splitBarSlotEl,
    s.ancEditorSlotEl,
    s.proseEl,
    s.startersEl,
  ]);
  s.docScrollEl = createEl('div', { class: 'loom-doc' }, [docInner]);
  s.tailFollower = createTailFollower(s.docScrollEl, { stickSlackPx: 120, onSuspend: ctx.onSuspend });
  ctx.onTeardown(() => {
    s.tailFollower?.dispose();
    s.tailFollower = null;
  });

  // Clicking empty paper anywhere in the Right Pane focuses the live editable tail.
  s.docScrollEl.addEventListener('click', (e) => {
    if ((e.target === s.docScrollEl || e.target === docInner || e.target === s.proseEl) && s.tailEl && !s.running) {
      focusEndOfEditable(s.tailEl);
    }
  });

  // Persistent Arm Lens Popovers (kept mounted so typing/selecting never tears them down)
  s.armPopovers = [2, 3].map((armNum) => createEl('div', {
    id: `loom-arm-popover-${armNum}`,
    popover: 'auto',
    class: 'loom-popover loom-popover--above',
    dataset: { armNum: String(armNum) },
  }));

  s.carriedBar = createCarriedBar();
  ctx.onTeardown(s.settingsBag.onChange(ctx.guard(() => s.carriedBar?.clear?.())));
  s.actionBarEl = createEl('div', { class: 'loom-actionbar' });
  s.rightEl = createEl('section', { class: 'loom-right', 'aria-label': 'Active weave document' }, [
    s.modeStripEl,
    s.docScrollEl,
    s.carriedBar.element,
    s.actionBarEl,
    ...s.armPopovers,
  ]);

  s.splitEl = createEl('div', { class: 'loom-split', dataset: { phonePane: s.phonePane } }, [
    s.leftEl,
    s.splitterEl,
    s.rightEl,
  ]);

  // Wire desktop resizers
  wireVerticalSplitter(ctx);
  wireStageSplitter(ctx);

  // Drag & drop image attach anywhere in workspace. Always preventDefault on
  // file drops so dropping a non-image (e.g. PDF or .loom.json) never navigates
  // the tab away and wipes an unsaved in-memory weave.
  s.splitEl.addEventListener('dragover', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) e.preventDefault();
  });
  s.splitEl.addEventListener('drop', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) e.preventDefault();
    const dropped = [...(e.dataTransfer?.files || [])];
    const files = dropped.filter((f) => (
      f.type.startsWith('image/')
      || (!f.type && /\.(png|jpe?g|webp|gif|heic|heif|avif|bmp)$/i.test(f.name || ''))
    ));
    if (!files.length) {
      if (dropped.length) setLoomStatus(ctx, 'Drop an image file to attach it to the active node.');
      return;
    }
    attachImageFiles(ctx, files, 'scene');
  });

  s.mainEl.replaceChildren(s.splitEl);
  ctx.el.replaceChildren(s.rootEl);

  // Tapestry-style thin bottom status footer
  s.statusEl = createEl('span', { class: 'loom-status', role: 'status', 'aria-live': 'polite' });
  s.footerTelemetryEl = createEl('span', { class: 'loom-footer__telemetry' });
  s.footerStatsEl = createEl('span', { class: 'loom-footer__stats' });
  const helpBtn = createEl('button', {
    type: 'button',
    class: 'loom-footer__help',
    title: 'Keyboard shortcuts (?)',
    'aria-label': 'Keyboard shortcuts',
  }, ['?']);
  helpBtn.addEventListener('click', () => {
    if (s.hotkeysDialog?.open) s.hotkeysDialog.close();
    else s.hotkeysDialog?.showModal?.();
  });

  footerEl?.replaceChildren(
    createEl('div', { class: 'loom-footer__left' }, [s.statusEl, s.footerTelemetryEl]),
    createEl('div', { class: 'loom-footer__right' }, [s.footerStatsEl, helpBtn]),
  );
}

function wireVerticalSplitter(ctx) {
  const s = ctx.state;
  let splitPct = 50;
  let dragging = null;

  const apply = (pct) => {
    splitPct = Math.max(25, Math.min(75, Math.round(pct * 10) / 10));
    s.splitEl.style.setProperty('--loom-split', `${splitPct}%`);
    s.splitterEl.setAttribute('aria-valuenow', String(Math.round(splitPct)));
  };

  s.splitterEl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const rect = s.splitEl.getBoundingClientRect();
    if (!rect.width) return;
    dragging = { pointerId: e.pointerId, left: rect.left, width: rect.width };
    s.splitEl.classList.add('loom-split--dragging');
    s.splitterEl.setPointerCapture?.(e.pointerId);
  });

  s.splitterEl.addEventListener('pointermove', (e) => {
    if (!dragging || e.pointerId !== dragging.pointerId) return;
    apply(((e.clientX - dragging.left) / dragging.width) * 100);
  });

  const end = (e) => {
    if (!dragging || e.pointerId !== dragging.pointerId) return;
    s.splitEl.classList.remove('loom-split--dragging');
    try { s.splitterEl.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ }
    dragging = null;
  };
  s.splitterEl.addEventListener('pointerup', end);
  s.splitterEl.addEventListener('pointercancel', end);
  s.splitterEl.addEventListener('dblclick', () => apply(50));
  s.splitterEl.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); apply(splitPct - 3); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); apply(splitPct + 3); }
  });
}

function wireStageSplitter(ctx) {
  const s = ctx.state;
  let dragging = null;

  const apply = (pct) => {
    const clamped = Math.max(18, Math.min(72, Math.round(pct * 10) / 10));
    s.leftEl.style.setProperty('--loom-stage-h', `${clamped}%`);
  };

  s.stageSplitterEl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const rect = s.leftEl.getBoundingClientRect();
    if (!rect.height) return;
    dragging = { pointerId: e.pointerId, top: rect.top, height: rect.height };
    s.stageSplitterEl.setPointerCapture?.(e.pointerId);
  });
  s.stageSplitterEl.addEventListener('pointermove', (e) => {
    if (!dragging || e.pointerId !== dragging.pointerId) return;
    apply(((e.clientY - dragging.top) / dragging.height) * 100);
  });
  const end = (e) => {
    if (!dragging || e.pointerId !== dragging.pointerId) return;
    try { s.stageSplitterEl.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ }
    dragging = null;
  };
  s.stageSplitterEl.addEventListener('pointerup', end);
  s.stageSplitterEl.addEventListener('pointercancel', end);
  s.stageSplitterEl.addEventListener('dblclick', () => apply(42));
}

function setSubstrate(ctx, sub) {
  const s = ctx.state;
  s.substrate = sub;
  for (const [k, b] of Object.entries(s.substrateBtns)) {
    b.classList.toggle('loom-seg__btn--active', k === sub);
    b.setAttribute('aria-selected', String(k === sub));
  }
  renderModeStrip(ctx);
}

function setLeftTab(ctx, tab) {
  const s = ctx.state;
  s.leftTab = tab;
  for (const [k, btn] of Object.entries(s.leftTabBtns)) {
    btn.classList.toggle('loom-pane-tab--active', k === tab);
    btn.setAttribute('aria-selected', String(k === tab));
  }
  renderLeftPane(ctx);
}

function setPhonePane(ctx, pane) {
  const s = ctx.state;
  s.phonePane = pane;
  s.splitEl.dataset.phonePane = pane;
  renderPhoneSwitch(ctx);
  if (pane === 'explore' && s.leftTab === 'canvas') {
    requestAnimationFrame(() => s.canvasCtrl?.fit());
  }
}

function toggleMono(ctx) {
  const s = ctx.state;
  s.monoMode = !s.monoMode;
  s.rightEl.classList.toggle('loom-right--mono', s.monoMode);
  s.monoBtn.textContent = s.monoMode ? 'Mono' : 'Aa';
  s.monoBtn.setAttribute('aria-pressed', String(s.monoMode));
}

function selectNode(ctx, nodeId, { switchToWriteOnPhone = false } = {}) {
  const s = ctx.state;
  if (!s.weave.nodes[nodeId]) return;
  s.weave.activeId = nodeId;
  s.hoverSiblingId = null;
  s.splitTarget = null;
  s.editingAncId = null;
  if (switchToWriteOnPhone && isPhoneViewport(ctx)) {
    s.phonePane = 'write';
    s.splitEl.dataset.phonePane = 'write';
  }
  renderAll(ctx);
}

function setHoverSibling(ctx, nodeId) {
  const s = ctx.state;
  if (s.running) return;
  const active = s.weave.nodes[s.weave.activeId];
  const next = nodeId && nodeId !== s.weave.activeId && s.weave.nodes[nodeId]?.parentId === active?.parentId
    ? nodeId
    : null;
  if (next === s.hoverSiblingId) return;
  s.hoverSiblingId = next;
  renderDocument(ctx);
}

// ---------------------------------------------------------------------------
// Renderers
// ---------------------------------------------------------------------------

function renderAll(ctx) {
  const s = ctx.state;
  if (s.titleInput && document.activeElement !== s.titleInput) {
    s.titleInput.value = s.weave.title || '';
  }
  renderSaveState(ctx);
  renderStage(ctx);
  renderLeftPane(ctx);
  renderModeStrip(ctx);
  renderDocument(ctx);
  renderActionBar(ctx);
  renderArmPopovers(ctx);
  renderPhoneSwitch(ctx);
  renderFooter(ctx);
}

function renderStage(ctx) {
  const s = ctx.state;
  const res = renderVisualStage(s.stageDockEl, s.stageSplitterEl, {
    weave: s.weave,
    activeImageKey: s.activeImageKey,
    stageMode: s.stageMode,
    attachReticleCrops: s.attachReticleCrops,
    running: Boolean(s.running),
    onSelectImage: (key) => {
      s.activeImageKey = key;
      renderStage(ctx);
    },
    onSetStageMode: (mode) => {
      s.stageMode = mode;
      renderStage(ctx);
    },
    onToggleCrops: (checked) => {
      s.attachReticleCrops = checked;
    },
    onAddImageClick: () => s.imageInput.click(),
    onAddReticle: (nodeId, blobRef, coords) => {
      addReticle(s.weave, nodeId, blobRef, coords);
      markWeaveDirty(ctx);
      renderStage(ctx);
    },
    onRemoveReticle: (nodeId, blobRef, pinNum) => {
      removeReticle(s.weave, nodeId, blobRef, pinNum);
      markWeaveDirty(ctx);
      renderStage(ctx);
    },
    onToggleRole: (nodeId, blockIdx, nextRole) => {
      setImageRole(s.weave, nodeId, blockIdx, nextRole);
      markWeaveDirty(ctx);
      renderStage(ctx);
    },
    onRemoveImage: (nodeId, blockIdx) => {
      removeImageBlock(s.weave, nodeId, blockIdx);
      markWeaveDirty(ctx);
      renderAll(ctx);
    },
    onRiffOnPin: (pinNum) => {
      startFork(ctx, { isSeedRoll: false, reticleFocus: pinNum });
    },
    onClearMissing: () => {
      for (const node of getPath(s.weave, s.weave.activeId)) {
        node.blocks = (node.blocks || []).filter(
          (b) => b.type !== 'image' || Boolean(s.weave.media[b.blobRef]),
        );
      }
      markWeaveDirty(ctx);
      renderStage(ctx);
    },
  });
  s.activeImageKey = res.selectedKey;
}

function renderLeftPane(ctx) {
  const s = ctx.state;
  const siblings = getSiblings(s.weave, s.weave.activeId);
  const stats = getWeaveStats(s.weave);

  if (s.leftTabBtns.compare) {
    s.leftTabBtns.compare.textContent = siblings.length > 1
      ? `Compare (${siblings.length})`
      : 'Compare';
  }
  for (const [k, btn] of Object.entries(s.leftTabBtns)) {
    btn.classList.toggle('loom-pane-tab--active', k === s.leftTab);
    btn.setAttribute('aria-selected', String(k === s.leftTab));
  }

  s.starFilterBtn.hidden = stats.starredCount === 0 && !s.starredOnly;
  s.starFilterBtn.textContent = `★ ${stats.starredCount}`;
  s.starFilterBtn.setAttribute('aria-pressed', String(s.starredOnly));

  s.treeViewEl.hidden = s.leftTab !== 'tree';
  s.canvasCtrl.element.hidden = s.leftTab !== 'canvas';
  s.compareViewEl.hidden = s.leftTab !== 'compare';

  if (s.leftTab === 'tree') {
    renderTreeView(ctx);
  } else if (s.leftTab === 'canvas') {
    s.canvasCtrl.render(s.weave, { starredOnly: s.starredOnly });
  } else {
    renderCompareView(ctx, siblings);
  }
}

function patchLeftPaneNodesInPlace(ctx, nodeIds) {
  const s = ctx.state;
  if (isPhoneViewport(ctx) && s.phonePane === 'write') return true;
  let count = 0;
  for (const id of nodeIds) {
    count += 1;
    const node = s.weave.nodes[id];
    if (!node) return false;
    const text = nodeText(node).trim();
    const isRoot = node.kind === 'root';
    if (s.leftTab === 'tree') {
      const el = s.treeTextEls?.get(id);
      if (!el || !el.isConnected) return false;
      el.classList.toggle('loom-trow__text--empty', !text);
      el.textContent = text
        || (isRoot ? 'Empty root — start writing in the editor, roll a seed, or drop an image…' : '(streaming…)');
    } else if (s.leftTab === 'canvas') {
      if (!s.canvasCtrl.updateNodeText(id, text, isRoot)) return false;
    } else {
      const el = s.compareBodyEls?.get(id);
      if (!el || !el.isConnected) return false;
      el.textContent = text || (s.streamingNodeIds.has(id) ? '(streaming…)' : '(empty)');
    }
  }
  return count > 0;
}

function renderTreeView(ctx) {
  const s = ctx.state;
  if (!s.treeTextEls) s.treeTextEls = new Map();
  s.treeTextEls.clear();
  const activePathIds = new Set(getPath(s.weave, s.weave.activeId).map((n) => n.id));
  const activeNode = s.weave.nodes[s.weave.activeId];

  // If starred-only filter is active, keep starred nodes and their ancestor chain so context stays readable.
  let keepIds = null;
  if (s.starredOnly) {
    keepIds = new Set();
    for (const n of Object.values(s.weave.nodes)) {
      if (n.meta?.starred) {
        for (const anc of getPath(s.weave, n.id)) keepIds.add(anc.id);
      }
    }
  }

  const childrenMap = buildChildrenMap(s.weave);
  const rows = [];
  const walk = (id, depth) => {
    const node = s.weave.nodes[id];
    if (!node) return;
    if (keepIds && !keepIds.has(id)) return;

    const rawKids = childrenMap.get(id) ?? [];
    const children = keepIds ? rawKids.filter((c) => keepIds.has(c.id)) : rawKids;
    const hasKids = children.length > 0;
    const isCollapsed = hasKids && s.collapsedIds.has(id);
    const isActive = id === s.weave.activeId;
    const onPath = activePathIds.has(id);
    const starred = Boolean(node.meta?.starred);
    const streaming = s.streamingNodeIds.has(id);
    const text = nodeText(node).trim();
    const imgs = nodeImages(node);
    const visualDepth = Math.min(depth, 8);

    const foldBtn = createEl('button', {
      type: 'button',
      class: 'loom-trow__fold',
      'aria-label': hasKids ? (isCollapsed ? 'Expand branch' : 'Collapse branch') : '',
      disabled: !hasKids,
    }, [hasKids ? (isCollapsed ? '▸' : '▾') : '']);
    if (hasKids) {
      foldBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (s.collapsedIds.has(id)) s.collapsedIds.delete(id);
        else s.collapsedIds.add(id);
        renderTreeView(ctx);
      });
    }

    const metaPills = [];
    if (streaming) {
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--streaming' }, ['live']));
    }
    if (node.arm?.recipe && node.arm.recipe !== 'Base') {
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [node.arm.recipe]));
    } else if (node.arm?.model && node.kind === 'gen') {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [shortModelName(node.arm.model)]));
    }
    if (node.meta?.tuple?.form) {
      const t = [node.meta.tuple.form, node.meta.tuple.era].filter(Boolean).join(' · ');
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [t]));
    }
    if (imgs.length) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`img ×${imgs.length}`]));
    }
    if (isCollapsed) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`+${children.length} hidden`]));
    } else if (children.length > 1) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`⑂${children.length}`]));
    }
    const u = node.meta?.usage;
    if (u?.tps) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`${u.tps} tok/s`]));
    }

    const starBtn = createEl('button', {
      type: 'button',
      class: `loom-icon-btn${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-label': starred ? 'Unstar branch' : 'Star branch',
      title: starred ? 'Unstar (s)' : 'Star (s)',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleStar(s.weave, id);
      markWeaveDirty(ctx);
      renderAll(ctx);
    });

    const rowActions = [starBtn];
    if (!s.running) {
      const forkHereBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Fork from this node',
      }, ['Fork']);
      forkHereBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        s.weave.activeId = id;
        startFork(ctx, { isSeedRoll: false });
      });
      rowActions.push(forkHereBtn);

      if (id !== s.weave.rootId) {
        const delBtn = createEl('button', {
          type: 'button',
          class: 'btn btn--sm btn--ghost',
          title: 'Delete this branch',
        }, ['×']);
        delBtn.addEventListener('click', (e) => e.stopPropagation());
        armedConfirm(
          delBtn,
          () => {
            deleteSubtree(s.weave, id);
            markWeaveDirty(ctx);
            renderAll(ctx);
          },
          'Del?',
          null,
          () => id,
        );
        rowActions.push(delBtn);
      }
    }

    const textEl = createEl('div', { class: `loom-trow__text${text ? '' : ' loom-trow__text--empty'}` }, [
      text || (node.kind === 'root' ? 'Empty root — start writing in the editor, roll a seed, or drop an image…' : '(streaming…)'),
    ]);
    s.treeTextEls.set(id, textEl);
    const mainCol = createEl('div', { class: 'loom-trow__main' }, [
      textEl,
      ...(metaPills.length ? [createEl('div', { class: 'loom-trow__meta' }, metaPills)] : []),
    ]);

    const rowEl = createEl('div', {
      role: 'button',
      tabindex: '0',
      class: `loom-trow${onPath ? ' loom-trow--path' : ''}${isActive ? ' loom-trow--active' : ''}${starred ? ' loom-trow--starred' : ''}`,
      style: `--depth: ${visualDepth}; padding-inline-start: ${12 + visualDepth * 18}px;`,
      dataset: { nodeId: id, depth: String(visualDepth) },
    }, [
      foldBtn,
      mainCol,
      createEl('div', { class: 'loom-trow__actions' }, rowActions),
    ]);

    rowEl.addEventListener('click', () => selectNode(ctx, id, { switchToWriteOnPhone: true }));
    rowEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectNode(ctx, id, { switchToWriteOnPhone: true });
      }
    });
    if (activeNode && node.parentId === activeNode.parentId && id !== activeNode.id) {
      rowEl.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse') return;
        setHoverSibling(ctx, id);
      });
      rowEl.addEventListener('pointerleave', (e) => {
        if (e.pointerType !== 'mouse') return;
        if (s.hoverSiblingId === id) setHoverSibling(ctx, null);
      });
    }

    rows.push(rowEl);
    if (!isCollapsed) {
      for (const child of children) {
        walk(child.id, depth + 1);
      }
    }
  };

  walk(s.weave.rootId, 0);

  if (!rows.length) {
    s.treeViewEl.replaceChildren(
      createEl('div', { class: 'loom-empty-pane' }, ['No starred branches yet. Click ☆ on any branch to bookmark it.']),
    );
    return;
  }
  s.treeViewEl.replaceChildren(...rows);
}

function renderCompareView(ctx, siblings) {
  const s = ctx.state;
  if (!s.compareBodyEls) s.compareBodyEls = new Map();
  s.compareBodyEls.clear();
  const visible = s.starredOnly ? siblings.filter((n) => n.meta?.starred) : siblings;
  if (!visible.length) {
    s.compareViewEl.replaceChildren(
      createEl('div', { class: 'loom-empty-pane' }, ['No starred siblings at this branch point.']),
    );
    return;
  }

  const gridClass = `loom-compare-grid${visible.length >= 2 ? ' loom-compare-grid--multi' : ''}${visible.length >= 3 ? ' loom-compare-grid--three' : ''}`;
  const cards = visible.map((sib, idx) => {
    const isActive = sib.id === s.weave.activeId;
    const starred = Boolean(sib.meta?.starred);
    const streaming = s.streamingNodeIds.has(sib.id);
    const text = nodeText(sib);

    const headPills = [createEl('span', { class: 'loom-keycap' }, [String(idx + 1)])];
    if (sib.arm?.recipe) {
      headPills.push(createEl('span', {
        class: `loom-pill${sib.arm.recipe !== 'Base' ? ' loom-pill--accent' : ''}`,
      }, [sib.arm.recipe]));
    } else if (sib.arm?.model) {
      headPills.push(createEl('span', { class: 'loom-pill' }, [shortModelName(sib.arm.model)]));
    }
    if (streaming) {
      headPills.push(createEl('span', { class: 'loom-pill loom-pill--streaming' }, ['live']));
    }

    const starBtn = createEl('button', {
      type: 'button',
      class: `loom-icon-btn${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-label': starred ? 'Unstar branch' : 'Star branch',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', () => {
      toggleStar(s.weave, sib.id);
      markWeaveDirty(ctx);
      renderAll(ctx);
    });

    const metrics = [];
    const u = sib.meta?.usage;
    if (u?.cached_tokens) {
      metrics.push(createEl('span', { class: 'loom-pill' }, [
        u.prompt_tokens ? `${u.cached_tokens}/${u.prompt_tokens} cached` : `${u.cached_tokens} cached`,
      ]));
    }
    if (u?.tps) {
      metrics.push(createEl('span', { class: 'loom-pill' }, [`${u.tps} tok/s`]));
    }

    const footActions = [];
    if (isActive) {
      footActions.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, ['Active']));
    } else {
      const adoptBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--primary',
      }, ['Adopt']);
      adoptBtn.addEventListener('click', () => selectNode(ctx, sib.id, { switchToWriteOnPhone: true }));
      footActions.push(adoptBtn);
    }

    if (!s.running && sib.parentId) {
      const rerollBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Generate another sibling from the same parent',
      }, ['Reroll']);
      rerollBtn.addEventListener('click', () => {
        s.weave.activeId = sib.parentId;
        startFork(ctx, { isSeedRoll: false, countOverride: 1 });
      });
      footActions.push(rerollBtn);
    }

    if (!s.running && sib.id !== s.weave.rootId) {
      const delBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
      }, ['Delete']);
      armedConfirm(
        delBtn,
        () => {
          deleteSubtree(s.weave, sib.id);
          markWeaveDirty(ctx);
          renderAll(ctx);
        },
        'Delete?',
        null,
        () => sib.id,
      );
      footActions.push(delBtn);
    }

    if (!s.compareBodyEls) s.compareBodyEls = new Map();
    const bodyEl = createEl('div', { class: 'loom-compare-card__body' }, [
      text || (streaming ? '(streaming…)' : '(empty)'),
    ]);
    s.compareBodyEls.set(sib.id, bodyEl);
    const card = createEl('article', {
      class: `loom-compare-card${isActive ? ' loom-compare-card--active' : ''}`,
      dataset: { nodeId: sib.id },
    }, [
      createEl('div', { class: 'loom-compare-card__head' }, [
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap;' }, headPills),
        starBtn,
      ]),
      bodyEl,
      createEl('div', { class: 'loom-compare-card__foot' }, [
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap;' }, metrics),
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 4px;' }, footActions),
      ]),
    ]);

    if (!isActive) {
      card.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse') return;
        setHoverSibling(ctx, sib.id);
      });
      card.addEventListener('pointerleave', (e) => {
        if (e.pointerType !== 'mouse') return;
        if (s.hoverSiblingId === sib.id) setHoverSibling(ctx, null);
      });
    }

    return card;
  });

  const children = [createEl('div', { class: gridClass }, cards)];
  if (visible.length === 1 && !s.running) {
    children.push(
      createEl('div', { class: 'loom-empty-pane', style: 'padding-block: var(--space-3);' }, [
        'Run Fork ×2 or ×3 to stream contrasting branches side-by-side here, then press 1 / 2 / 3 to adopt.',
      ]),
    );
  }
  s.compareViewEl.replaceChildren(...children);
}

function renderModeStrip(ctx) {
  const s = ctx.state;
  if (s.substrate === 'raw') {
    s.modeStripEl.hidden = true;
    s.modeStripEl.replaceChildren();
    return;
  }
  s.modeStripEl.hidden = false;

  if (s.substrate === 'voices') {
    const input = createEl('input', {
      class: 'input loom-voice-input',
      type: 'text',
      placeholder: '@speaker (optional)',
      'aria-label': 'Next speaker handle',
      value: s.nextSpeaker,
    });
    input.addEventListener('input', () => { s.nextSpeaker = input.value; });

    const path = getPath(s.weave, s.weave.activeId);
    const speakers = extractSpeakers(path.map(nodeText).join(''));
    const chips = speakers.map((sp) => {
      const btn = createEl('button', { type: 'button', class: 'loom-voice-chip' }, [`@${sp}`]);
      btn.addEventListener('click', () => {
        s.nextSpeaker = sp;
        input.value = sp;
      });
      return btn;
    });

    const items = [
      createEl('span', { class: 'muted' }, ['Next voice:']),
      input,
      ...chips,
    ];

    const { items: pathImages } = collectPathImages(s.weave);
    if (pathImages.length > 0) {
      const castBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        disabled: Boolean(s.running),
        title: 'Generate 3 fresh @handles reacting directly to the attached image',
      }, ['Cast from image']);
      castBtn.addEventListener('click', () => startFork(ctx, { voiceCastFromImage: true }));
      items.push(castBtn);
    }

    s.modeStripEl.replaceChildren(...items);
    return;
  }

  // Slot machine ('tuple')
  const slots = ['form', 'era', 'tone'].map((key) => {
    const locked = Boolean(s.tupleLocked[key]);
    const inp = createEl('input', {
      class: 'loom-slot__input',
      type: 'text',
      placeholder: `any ${key}`,
      'aria-label': `Tuple ${key}`,
      value: s.tupleLocks[key] || '',
    });
    const lockBtn = createEl('button', {
      type: 'button',
      class: 'loom-slot__lock',
      title: locked ? `Unlock ${key}` : `Lock ${key}`,
      'aria-label': locked ? `Unlock ${key}` : `Lock ${key}`,
    }, [locked ? '🔒' : '🎲']);
    const slotEl = createEl('span', { class: `loom-slot${locked ? ' loom-slot--locked' : ''}` }, [
      createEl('span', { class: 'loom-slot__label' }, [key]),
      inp,
      lockBtn,
    ]);
    const syncLockUI = () => {
      const isLocked = Boolean(s.tupleLocked[key]);
      slotEl.classList.toggle('loom-slot--locked', isLocked);
      lockBtn.textContent = isLocked ? '🔒' : '🎲';
      lockBtn.title = isLocked ? `Unlock ${key}` : `Lock ${key}`;
      lockBtn.setAttribute('aria-label', isLocked ? `Unlock ${key}` : `Lock ${key}`);
    };
    inp.addEventListener('input', () => {
      s.tupleLocks[key] = inp.value;
      if (inp.value.trim() && !s.tupleLocked[key]) {
        s.tupleLocked[key] = true;
        syncLockUI();
      }
    });
    lockBtn.addEventListener('click', () => {
      s.tupleLocked[key] = !s.tupleLocked[key];
      syncLockUI();
    });
    return slotEl;
  });

  const spinBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--primary',
    disabled: Boolean(s.running),
  }, ['Spin 🎲']);
  spinBtn.addEventListener('click', () => startFork(ctx, { isSeedRoll: true }));
  s.modeStripEl.replaceChildren(...slots, spinBtn);
}

function renderDocument(ctx) {
  const s = ctx.state;
  const path = getPath(s.weave, s.weave.activeId);
  const ancestors = path.slice(0, -1);
  const activeNode = path[path.length - 1];
  if (!activeNode) return;

  // Collapsible thinking disclosure (outside prose flow)
  if (activeNode.meta?.thinking) {
    s.thinkSlotEl.replaceChildren(
      createEl('details', { class: 'loom-think' }, [
        createEl('summary', {}, ['Model reasoning']),
        createEl('pre', {}, [activeNode.meta.thinking]),
      ]),
    );
  } else {
    s.thinkSlotEl.replaceChildren();
  }

  // Contextual Split Bar when an ancestor segment was clicked
  if (s.splitTarget && s.weave.nodes[s.splitTarget.nodeId] && !s.running) {
    const targetNode = s.weave.nodes[s.splitTarget.nodeId];
    const full = nodeText(targetNode);
    const offset = Math.max(0, Math.min(full.length, s.splitTarget.offset));
    const canSplit = offset > 0 && offset < full.length;
    const before = full.slice(Math.max(0, offset - 20), offset).replace(/\s+/g, ' ');
    const after = full.slice(offset, offset + 20).replace(/\s+/g, ' ');

    const splitForkBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--primary',
      disabled: !canSplit,
    }, ['Split & Fork here']);
    splitForkBtn.addEventListener('click', () => {
      const res = splitNodeAt(s.weave, targetNode.id, offset);
      if (!res) return;
      s.splitTarget = null;
      markWeaveDirty(ctx);
      renderAll(ctx);
      startFork(ctx, { isSeedRoll: false });
    });

    const splitOnlyBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      disabled: !canSplit,
    }, ['Split only']);
    splitOnlyBtn.addEventListener('click', () => {
      const res = splitNodeAt(s.weave, targetNode.id, offset);
      if (!res) return;
      s.splitTarget = null;
      markWeaveDirty(ctx);
      renderAll(ctx);
      focusEndOfEditable(s.tailEl);
      showStatus(ctx, 'Split ancestor — ready to fork from here.');
    });

    const editSegBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
    }, ['Edit segment']);
    editSegBtn.addEventListener('click', () => {
      s.editingAncId = targetNode.id;
      s.splitTarget = null;
      renderDocument(ctx);
    });

    const jumpBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
    }, ['Jump here']);
    jumpBtn.addEventListener('click', () => selectNode(ctx, targetNode.id));

    const closeBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      'aria-label': 'Dismiss split bar',
    }, ['×']);
    closeBtn.addEventListener('click', () => {
      s.splitTarget = null;
      renderDocument(ctx);
    });

    s.splitBarSlotEl.replaceChildren(
      createEl('div', { class: 'loom-split-bar' }, [
        createEl('span', { class: 'loom-split-bar__preview' }, [
          canSplit ? `…${before} | ${after}…` : 'Ancestor segment selected',
        ]),
        createEl('div', { class: 'loom-split-bar__actions' }, [
          splitForkBtn,
          splitOnlyBtn,
          editSegBtn,
          jumpBtn,
          closeBtn,
        ]),
      ]),
    );
  } else {
    s.splitBarSlotEl.replaceChildren();
  }

  // Inline ancestor editor (only when user explicitly clicks Edit segment)
  if (s.editingAncId && s.weave.nodes[s.editingAncId] && !s.running) {
    const ancNode = s.weave.nodes[s.editingAncId];
    const ta = createEl('textarea', {
      class: 'input',
      'aria-label': 'Edit ancestor segment',
      value: nodeText(ancNode),
    });
    const saveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Done']);
    saveBtn.addEventListener('click', () => {
      setNodeText(s.weave, ancNode.id, ta.value);
      s.editingAncId = null;
      markWeaveDirty(ctx);
      renderAll(ctx);
    });
    const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
    cancelBtn.addEventListener('click', () => {
      s.editingAncId = null;
      renderDocument(ctx);
    });
    s.ancEditorSlotEl.replaceChildren(
      createEl('div', { class: 'loom-anc-editor' }, [
        ta,
        createEl('div', { style: 'display: flex; justify-content: flex-end; gap: var(--space-2);' }, [
          cancelBtn,
          saveBtn,
        ]),
      ]),
    );
    requestAnimationFrame(() => ta.focus());
  } else {
    s.ancEditorSlotEl.replaceChildren();
  }

  // Continuous inline-flow prose: ancestor spans + inline fork markers + live editable tail
  const proseChildren = [];
  ancestors.forEach((anc, idx) => {
    const text = nodeText(anc);
    const isSelectedSplit = s.splitTarget?.nodeId === anc.id;
    const span = createEl('span', {
      class: `loom-seg-anc${isSelectedSplit ? ' loom-seg-anc--selected' : ''}`,
      dataset: { nodeId: anc.id },
      title: 'Click to split, branch, or jump to this segment',
    }, [text]);

    span.addEventListener('click', () => {
      if (s.running) return;
      const offset = caretOffsetInNode(span) ?? Math.floor(text.length / 2);
      s.splitTarget = { nodeId: anc.id, offset };
      s.editingAncId = null;
      renderDocument(ctx);
    });
    proseChildren.push(span);

    const kids = getChildren(s.weave, anc.id);
    if (kids.length > 1) {
      const nextOnPath = path[idx + 1];
      const forkPill = createEl('button', {
        type: 'button',
        class: 'loom-inline-fork',
        title: `${kids.length} branches from here — click to compare`,
      }, [`⑂${kids.length}`]);
      forkPill.addEventListener('click', (e) => {
        e.stopPropagation();
        if (nextOnPath) {
          s.weave.activeId = nextOnPath.id;
          s.splitTarget = null;
          s.leftTab = 'compare';
          if (isPhoneViewport(ctx)) {
            s.phonePane = 'explore';
            s.splitEl.dataset.phonePane = 'explore';
          }
          renderAll(ctx);
        }
      });
      proseChildren.push(forkPill);
    }
  });

  // Inline Ghost Preview replaces active tail in place during mouse hover over a sibling
  const ghostNode = s.hoverSiblingId && s.hoverSiblingId !== activeNode.id
    ? s.weave.nodes[s.hoverSiblingId]
    : null;
  if (ghostNode && ghostNode.parentId === activeNode.parentId) {
    s.tailEl = null;
    s.tailWrittenLen = 0;
    s.tailWrittenNodeId = null;
    proseChildren.push(
      createEl('span', { class: 'loom-ghost' }, [nodeText(ghostNode) || '(empty branch)']),
    );
  } else {
    const activeText = nodeText(activeNode);
    const isStreamingActive = s.streamingNodeIds.has(activeNode.id);
    const isEmptyRoot = ancestors.length === 0 && activeText.length === 0;
    const tailEl = createEl('span', {
      class: `loom-tail${isEmptyRoot ? ' loom-tail--empty' : ''}${isStreamingActive ? ' loom-tail--streaming' : ''}`,
      role: 'textbox',
      'aria-multiline': 'true',
      'aria-label': 'Active weave prose',
      spellcheck: 'true',
      dataset: {
        nodeId: activeNode.id,
        placeholder: 'Start writing anywhere, drop or paste an image, or roll a seed below…',
      },
    });
    if (activeText) tailEl.textContent = activeText;
    if (!s.running) {
      makePlainEditable(tailEl);
    } else {
      tailEl.setAttribute('contenteditable', 'false');
    }

    tailEl.addEventListener('input', () => {
      if (s.running) return;
      const next = readEditableText(tailEl);
      if (!next && tailEl.childNodes.length) tailEl.replaceChildren();
      setNodeText(s.weave, activeNode.id, next);
      s.tailWrittenLen = next.length;
      s.tailWrittenNodeId = activeNode.id;
      markWeaveDirty(ctx);
      tailEl.classList.toggle('loom-tail--empty', ancestors.length === 0 && next.length === 0);
      s.startersEl.hidden = hasWeaveContent(s.weave) || Boolean(s.running);
      s.syncEditMirrors();
    });

    tailEl.addEventListener('paste', (e) => {
      const hasImage = [...(e.clipboardData?.items || [])].some(
        (it) => it.kind === 'file' && it.type.startsWith('image/'),
      );
      if (hasImage) return; // handled by document paste listener
      if (tailEl.contentEditable === 'true') {
        e.preventDefault();
        const plain = e.clipboardData?.getData('text/plain') ?? '';
        document.execCommand?.('insertText', false, plain);
      }
    });

    s.tailEl = tailEl;
    s.tailWrittenLen = activeText.length;
    s.tailWrittenNodeId = activeNode.id;
    proseChildren.push(tailEl);
  }

  s.proseEl.replaceChildren(...proseChildren);

  // Playful empty-state starters (only when weave has zero text & zero images)
  const showStarters = !hasWeaveContent(s.weave) && !s.running;
  s.startersEl.hidden = !showStarters;
  if (showStarters) {
    const seedStarter = createEl('button', { type: 'button', class: 'loom-starter-btn' }, ['🎲 Roll a Seed']);
    seedStarter.addEventListener('click', () => startFork(ctx, { isSeedRoll: true }));

    const slotStarter = createEl('button', { type: 'button', class: 'loom-starter-btn' }, ['🎰 Spin a Slot']);
    slotStarter.addEventListener('click', () => {
      setSubstrate(ctx, 'tuple');
      startFork(ctx, { isSeedRoll: true });
    });

    const imgStarter = createEl('button', { type: 'button', class: 'loom-starter-btn' }, ['🖼 Drop or Attach Image']);
    imgStarter.addEventListener('click', () => s.imageInput.click());

    s.startersEl.replaceChildren(seedStarter, slotStarter, imgStarter);
  } else {
    s.startersEl.replaceChildren();
  }
}

function syncStreamingTail(ctx) {
  const s = ctx.state;
  const activeNode = s.weave.nodes[s.weave.activeId];
  if (!activeNode) return;
  if (s.tailEl && s.tailEl.dataset.nodeId === activeNode.id) {
    // Measure follow-tail BEFORE writing DOM so >120px paint jumps never strand
    // scroll-follow and we avoid a forced post-write synchronous layout.
    const shouldFollow = s.tailFollower ? s.tailFollower.following() : false;
    const text = nodeText(activeNode);
    const prevLen = s.tailWrittenNodeId === activeNode.id ? (s.tailWrittenLen ?? 0) : (s.tailEl.textContent?.length ?? 0);
    s.tailWrittenLen = appendPlainText(s.tailEl, text, prevLen);
    s.tailWrittenNodeId = activeNode.id;
    s.tailEl.classList.toggle('loom-tail--empty', false);
    s.tailEl.classList.toggle('loom-tail--streaming', s.streamingNodeIds.has(activeNode.id));
    if (shouldFollow) s.tailFollower?.pin();
  } else {
    renderDocument(ctx);
  }
}

function renderActionBar(ctx) {
  const s = ctx.state;
  const activeNode = s.weave.nodes[s.weave.activeId];
  const starred = Boolean(activeNode?.meta?.starred);
  const running = Boolean(s.running);

  // Left group: + Image, Seed, Fork count pill (×1 ×2 ×3), clickable Arm recipe pills
  const addImgBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    disabled: running,
    title: 'Attach an image to the active node',
  }, ['+ Image']);
  addImgBtn.addEventListener('click', () => s.imageInput.click());

  const seedBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    disabled: running,
    title: 'Roll a fresh non-assistant seed entry',
  }, ['🎲 Seed']);
  seedBtn.addEventListener('click', () => startFork(ctx, { isSeedRoll: true }));

  const forkSeg = createEl(
    'div',
    { class: 'loom-seg', role: 'group', 'aria-label': 'Fork count' },
    [1, 2, 3].map((n) => {
      const btn = createEl('button', {
        type: 'button',
        class: `loom-seg__btn${s.forkCount === n ? ' loom-seg__btn--active' : ''}`,
        'aria-pressed': String(s.forkCount === n),
        disabled: running,
        dataset: { forkCount: String(n) },
      }, [`×${n}`]);
      btn.addEventListener('click', () => {
        s.forkCount = n;
        renderActionBar(ctx);
        renderArmPopovers(ctx);
      });
      return btn;
    }),
  );

  const armPills = [];
  for (let idx = 1; idx < s.forkCount; idx += 1) {
    const armNum = idx + 1;
    const ov = s.armOverrides[idx - 1] || (s.armOverrides[idx - 1] = { lensId: 'same' });
    const resolved = resolveArmOverride(ov, {
      defaultModelId: s.modelId,
      models: s.models,
      presets: s.presets,
    });
    const isCustom = resolved.recipe !== 'Base';
    const popEl = s.armPopovers[idx - 1];
    const pillBtn = createEl('button', {
      type: 'button',
      class: `loom-arm-pill${isCustom ? ' loom-arm-pill--custom' : ''}`,
      popovertarget: popEl.id,
      disabled: running,
      dataset: { armPill: String(armNum) },
      title: `Configure Arm ${armNum} profile, model, preset, or sampler overrides`,
    }, [`Arm ${armNum}: ${resolved.recipe} ▾`]);
    attachPopoverPositioner(popEl, pillBtn, 'above');
    armPills.push(pillBtn);
  }

  const leftItems = [addImgBtn, seedBtn, forkSeg];
  if (armPills.length) {
    leftItems.push(createEl('div', { class: 'loom-arm-pills' }, armPills));
  }

  // Right group: Star, Split (mid-tail), Reroll, Delete (armedConfirm), primary Fork/Stop
  const rightItems = [];
  if (activeNode) {
    const starBtn = createEl('button', {
      type: 'button',
      class: `btn btn--sm btn--ghost${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-pressed': String(starred),
      title: starred ? 'Unstar active node (s)' : 'Star active node (s)',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', () => {
      toggleStar(s.weave, activeNode.id);
      markWeaveDirty(ctx);
      renderAll(ctx);
    });
    rightItems.push(starBtn);

    if (!running && nodeText(activeNode).length > 1) {
      const splitTailBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Place caret inside the active prose and click to split mid-sentence',
      }, ['Split']);
      // Prevent blur so selection inside s.tailEl stays readable on click.
      splitTailBtn.addEventListener('mousedown', (e) => e.preventDefault());
      splitTailBtn.addEventListener('click', () => {
        const offset = s.tailEl ? caretOffsetInNode(s.tailEl) : null;
        if (offset === null) {
          showStatus(ctx, 'Place your cursor inside the active prose to split mid-sentence.');
          return;
        }
        const res = splitNodeAt(s.weave, activeNode.id, offset);
        if (!res) {
          showStatus(ctx, 'Move the cursor away from the very start or end to split.');
          return;
        }
        markWeaveDirty(ctx);
        renderAll(ctx);
        showStatus(ctx, 'Split at cursor — press Fork to branch from here.');
      });
      rightItems.push(splitTailBtn);
    }

    if (!running && activeNode.kind === 'gen' && activeNode.parentId) {
      const rerollBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Generate a fresh sibling from the same parent (reuses prefix cache)',
      }, ['↻ Reroll']);
      rerollBtn.addEventListener('click', () => {
        s.weave.activeId = activeNode.parentId;
        startFork(ctx, { isSeedRoll: false, countOverride: 1 });
      });
      rightItems.push(rerollBtn);
    }

    if (!running && activeNode.id !== s.weave.rootId) {
      const delBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        dataset: { action: 'delete-active' },
      }, ['Delete']);
      armedConfirm(
        delBtn,
        () => {
          deleteSubtree(s.weave, activeNode.id);
          markWeaveDirty(ctx);
          renderAll(ctx);
        },
        'Delete?',
        null,
        () => activeNode.id,
      );
      rightItems.push(delBtn);
    }
  }

  s.forkBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--primary loom-fork-btn',
    title: running ? 'Stop active generation (Esc)' : 'Fork continuation (⌘/Ctrl+Enter)',
  }, [running ? 'Stop' : (s.forkCount > 1 ? `Fork ×${s.forkCount}` : 'Fork')]);
  s.forkBtn.addEventListener('click', () => (s.running ? stopRun(ctx) : startFork(ctx, { isSeedRoll: false })));
  rightItems.push(s.forkBtn);

  s.actionBarEl.replaceChildren(
    createEl('div', { class: 'loom-actionbar__left' }, leftItems),
    createEl('div', { class: 'loom-actionbar__right' }, rightItems),
  );
}

function renderArmPopovers(ctx) {
  const s = ctx.state;
  for (let idx = 0; idx < s.armPopovers.length; idx += 1) {
    const popEl = s.armPopovers[idx];
    const armNum = idx + 2;
    const ov = s.armOverrides[idx] || (s.armOverrides[idx] = { lensId: 'same' });
    const targetRow = s.models.find((m) => m.id === (ov.model || s.modelId)) || selectedModelRow(ctx);
    const caps = new Set(targetRow?.capabilities || []);
    const lenses = availableForkLenses(targetRow);

    const syncPillLabel = () => {
      const resolved = resolveArmOverride(ov, {
        defaultModelId: s.modelId,
        models: s.models,
        presets: s.presets,
      });
      const pill = s.actionBarEl?.querySelector(`[data-arm-pill="${armNum}"]`);
      if (pill) {
        pill.textContent = `Arm ${armNum}: ${resolved.recipe} ▾`;
        pill.classList.toggle('loom-arm-pill--custom', resolved.recipe !== 'Base');
      }
    };

    const resetBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
    }, ['Reset']);
    resetBtn.addEventListener('click', () => {
      s.armOverrides[idx] = { lensId: 'same' };
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const lensChips = lenses.map((lens) => {
      const active = (ov.lensId || 'same') === lens.id && !ov.presetId;
      const chip = createEl('button', {
        type: 'button',
        class: `loom-lens-chip${active ? ' loom-lens-chip--active' : ''}`,
        title: lens.description,
      }, [lens.label]);
      chip.addEventListener('click', () => {
        ov.lensId = lens.id;
        ov.presetId = '';
        delete ov.temperature;
        delete ov.layer_contrast;
        delete ov.loop_contrast;
        renderArmPopovers(ctx);
        syncPillLabel();
      });
      return chip;
    });

    const modelSel = createEl('select', { class: 'input', 'aria-label': `Arm ${armNum} model` }, [
      createEl('option', { value: '' }, ['Same as Fork 1']),
      ...s.models.map((m) => createEl('option', { value: m.id, selected: ov.model === m.id }, [m.id])),
    ]);
    modelSel.addEventListener('change', () => {
      ov.model = modelSel.value || '';
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const presetSel = createEl('select', { class: 'input', 'aria-label': `Arm ${armNum} preset` }, [
      createEl('option', { value: '' }, ['None']),
      ...s.presets.map((p) => createEl('option', { value: p.id, selected: ov.presetId === p.id }, [p.name])),
    ]);
    presetSel.addEventListener('change', () => {
      ov.presetId = presetSel.value || '';
      if (ov.presetId) ov.lensId = 'same';
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const tempInput = createEl('input', {
      class: 'input',
      type: 'number',
      step: '0.05',
      min: '0',
      max: '2',
      placeholder: 'inherit',
      value: ov.temperature ?? '',
    });
    tempInput.addEventListener('input', () => {
      ov.temperature = tempInput.value;
      syncPillLabel();
    });

    const fieldRows = [
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Model']),
        modelSel,
      ]),
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Preset']),
        presetSel,
      ]),
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Temperature']),
        tempInput,
      ]),
    ];

    if (caps.has('layer_contrast')) {
      const dolaInput = createEl('input', {
        class: 'input',
        type: 'number',
        step: '0.1',
        min: '0',
        max: '2',
        placeholder: '0.0 – 2.0',
        value: ov.layer_contrast ?? '',
      });
      dolaInput.addEventListener('input', () => {
        ov.layer_contrast = dolaInput.value;
        syncPillLabel();
      });
      fieldRows.push(createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['DoLa contrast']),
        dolaInput,
      ]));
    }

    if (caps.has('loop_contrast')) {
      const loopInput = createEl('input', {
        class: 'input',
        type: 'number',
        step: '0.1',
        min: '0',
        max: '2',
        placeholder: '0.0 – 2.0',
        value: ov.loop_contrast ?? '',
      });
      loopInput.addEventListener('input', () => {
        ov.loop_contrast = loopInput.value;
        syncPillLabel();
      });
      fieldRows.push(createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Loop contrast']),
        loopInput,
      ]));
    }

    popEl.replaceChildren(
      createEl('div', { class: 'loom-popover__head' }, [
        createEl('span', {}, [`Arm ${armNum} recipe`]),
        resetBtn,
      ]),
      createEl('div', { class: 'loom-lens-grid' }, lensChips),
      createEl('div', { class: 'loom-lens-fields' }, fieldRows),
    );
  }
}

function renderPhoneSwitch(ctx) {
  const s = ctx.state;
  const stats = getWeaveStats(s.weave);
  s.phoneWriteBtn.classList.toggle('loom-seg__btn--active', s.phonePane === 'write');
  s.phoneWriteBtn.setAttribute('aria-pressed', String(s.phonePane === 'write'));
  s.phoneExploreBtn.classList.toggle('loom-seg__btn--active', s.phonePane === 'explore');
  s.phoneExploreBtn.setAttribute('aria-pressed', String(s.phonePane === 'explore'));
  s.phoneExploreBtn.textContent = `Explore (${stats.nodeCount})`;
}

function renderFooter(ctx) {
  const s = ctx.state;
  const stats = getWeaveStats(s.weave);
  const activeNode = s.weave.nodes[s.weave.activeId];

  const statsParts = [
    `${stats.nodeCount} node${stats.nodeCount === 1 ? '' : 's'}`,
    `${stats.branchPoints} fork${stats.branchPoints === 1 ? '' : 's'}`,
  ];
  if (stats.starredCount) statsParts.push(`${stats.starredCount} ★`);
  if (stats.imageCount) statsParts.push(`${stats.imageCount} img`);
  s.footerStatsEl.textContent = statsParts.join(' · ');

  if (s.weavesStatsEl) {
    s.weavesStatsEl.textContent = `${stats.nodeCount} node${stats.nodeCount === 1 ? '' : 's'}`;
  }

  const tel = [];
  if (activeNode?.arm?.model) tel.push(shortModelName(activeNode.arm.model));
  const u = activeNode?.meta?.usage;
  if (u?.cached_tokens) {
    tel.push(u.prompt_tokens ? `${u.cached_tokens}/${u.prompt_tokens} cached` : `${u.cached_tokens} cached`);
  }
  if (u?.tps) tel.push(`${u.tps} tok/s`);
  s.footerTelemetryEl.textContent = tel.length ? `· ${tel.join(' · ')}` : '';
}

// ---------------------------------------------------------------------------
// Actions: attach images, Fork xN, Stop, Export, Hotkeys
// ---------------------------------------------------------------------------

async function attachImageFiles(ctx, files, role = 'scene') {
  const s = ctx.state;
  let added = 0;
  let lastKey = null;
  for (const file of files) {
    try {
      const mediaRecord = await prepareMediaFile(file);
      const activeId = s.weave.activeId;
      addImageBlock(s.weave, activeId, mediaRecord, role);
      const node = s.weave.nodes[activeId];
      lastKey = `${activeId}:${(node?.blocks?.length || 1) - 1}`;
      added += 1;
    } catch (err) {
      showStatus(ctx, `Image attach failed: ${err.message}`, true);
    }
  }
  if (added) {
    if (lastKey) s.activeImageKey = lastKey;
    if (s.stageMode === 'strip') s.stageMode = 'split';
    markWeaveDirty(ctx);
    renderAll(ctx);
    showStatus(ctx, `Attached ${added} image${added > 1 ? 's' : ''} — click image to pin ① reticles.`);
  }
}

async function startFork(ctx, {
  isSeedRoll = false,
  countOverride = null,
  reticleFocus = null,
  voiceCastFromImage = false,
} = {}) {
  const s = ctx.state;
  if (s.running || s.startingFork) return;
  if (!s.modelId) {
    showStatus(ctx, 'No chat/vision models available.', true);
    return;
  }
  s.startingFork = true;

  let parentId;
  let effectiveSeedRoll;
  let seedIntoEmptyRoot;
  let baseParams;
  let extraImages;
  let count;
  let usedSpeaker;
  let activeLocks;
  let controller;
  try {
    // Commit any open ancestor editor before forking so edits are never lost.
    if (s.editingAncId) {
      const ta = s.ancEditorSlotEl?.querySelector('textarea');
      if (ta) setNodeText(s.weave, s.editingAncId, ta.value);
      s.editingAncId = null;
    }
    s.splitTarget = null;
    s.hoverSiblingId = null;

    // Flush current inline editable tail text into the active node.
    if (s.tailEl && s.tailEl.dataset.nodeId === s.weave.activeId) {
      setNodeText(s.weave, s.weave.activeId, readEditableText(s.tailEl));
    }

    parentId = s.weave.activeId;
    const activeNode = s.weave.nodes[parentId];
    const path = getPath(s.weave, parentId);
    const pathHasImages = path.some((n) => (n.blocks || []).some((b) => b.type === 'image'));
    const pathHasText = Boolean(path.map(nodeText).join('').trim());
    effectiveSeedRoll = isSeedRoll || (s.substrate === 'raw' && !pathHasText && !pathHasImages);
    seedIntoEmptyRoot =
      effectiveSeedRoll &&
      activeNode &&
      activeNode.id === s.weave.rootId &&
      !nodeText(activeNode).trim() &&
      getChildren(s.weave, activeNode.id).length === 0;
    s.carriedBar?.clear?.();
    baseParams = s.settingsBag.messagesParams(selectedRowModel(ctx));

    // Build reticle crops once per fork burst so every sibling shares identical image bytes.
    extraImages = [];
    if (s.attachReticleCrops && !effectiveSeedRoll) {
      for (const node of path) {
        for (const block of node.blocks || []) {
          if (block.type !== 'image' || !block.reticles?.length) continue;
          const entry = s.weave.media[block.blobRef];
          if (!entry) continue;
          for (const pin of block.reticles) {
            try {
              extraImages.push(await buildReticleCrop(entry, pin));
            } catch { /* ignore crop failure */ }
            if (!ctx.alive) return;
          }
        }
      }
    }

    count = effectiveSeedRoll ? 1 : (countOverride ?? s.forkCount);
    usedSpeaker = s.substrate === 'voices' && !effectiveSeedRoll && !voiceCastFromImage
      ? s.nextSpeaker.replace(/^@+/, '').trim()
      : '';
    activeLocks = {
      form: s.tupleLocked.form ? s.tupleLocks.form : '',
      era: s.tupleLocked.era ? s.tupleLocks.era : '',
      tone: s.tupleLocked.tone ? s.tupleLocks.tone : '',
    };

    controller = ctx.linkedController();
    s.running = { controller };
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Could not prepare fork: ${err.message}`, true);
    return;
  } finally {
    s.startingFork = false;
  }

  ctx.shell.setBusy(true, 'forking');
  s.streamingNodeIds.clear();

  // Auto-switch Left Pane to live Compare when streaming multiple forks side-by-side on desktop.
  if (count > 1 && !isPhoneViewport(ctx)) {
    s.leftTab = 'compare';
  }

  renderActionBar(ctx);
  renderModeStrip(ctx);
  renderStage(ctx);
  showStatus(ctx, `Streaming ${count} fork${count > 1 ? 's' : ''}…`);

  // Compile each arm lazily right before it streams so only one arm's base64
  // multimodal request body sits in JS heap at a time on mobile WebKit.
  const buildArmSpec = async (i) => {
    let resolvedArm;
    const armWarnings = [];
    if (i === 0) {
      resolvedArm = {
        model: s.modelId,
        modelRow: selectedModelRow(ctx),
        params: {},
        systemPrompt: '',
        recipe: 'Base',
      };
    } else {
      const ov = s.armOverrides[i - 1] || {};
      const targetModelId = ov.model || s.modelId;
      let resolvedPreset = null;
      if (ov.presetId && targetModelId) {
        try {
          resolvedPreset = await api.resolvePresets({
            presets: [ov.presetId],
            model: targetModelId,
            ...(s.systemPrompt ? { system: s.systemPrompt } : {}),
            inline_media: false,
          }, { signal: controller.signal });
          if (!ctx.alive || controller.signal.aborted) return null;
        } catch (err) {
          armWarnings.push(`Arm ${i + 1} preset resolve failed (${err.message}); using raw preset fields.`);
        }
      }
      resolvedArm = resolveArmOverride(ov, {
        defaultModelId: s.modelId,
        models: s.models,
        presets: s.presets,
        resolvedPreset,
      });
    }

    const compiled = compileMessagesRequest(s.weave, parentId, {
      substrate: s.substrate,
      modelRow: resolvedArm.modelRow,
      modelId: resolvedArm.model,
      baseParams,
      armOverride: {
        model: resolvedArm.model,
        params: resolvedArm.params,
        systemPrompt: resolvedArm.systemPrompt,
      },
      systemPrompt: s.systemPrompt,
      nextSpeaker: usedSpeaker,
      isSeedRoll: effectiveSeedRoll,
      tupleLocks: activeLocks,
      extraImages,
      reticleFocus,
      voiceCastFromImage,
    });
    const warnings = [...armWarnings, ...compiled.warnings];
    if (warnings.length) showStatus(ctx, warnings[0]);
    return {
      ...compiled,
      armModelId: resolvedArm.model,
      armParams: resolvedArm.params,
      armRecipe: resolvedArm.recipe,
    };
  };

  const createdIds = [];
  let wasAborted = false;
  let okCount = 0;
  let errCount = 0;
  try {
    await runSequentialForks({
      count,
      buildSpec: buildArmSpec,
      signal: controller.signal,
      stopOnError: !(count > 1),
      onStartArm: (i, spec) => {
        if (seedIntoEmptyRoot && i === 0) {
          s.weave.nodes[parentId].arm = {
            model: spec.armModelId,
            substrate: s.substrate,
            params: spec.armParams,
            recipe: spec.armRecipe,
          };
          createdIds[i] = parentId;
          s.streamingNodeIds.add(parentId);
          markWeaveDirty(ctx);
          renderDocument(ctx);
          renderLeftPane(ctx);
          renderFooter(ctx);
          return;
        }
        const prefix = usedSpeaker ? `\n@${usedSpeaker}: ` : '';
        const child = appendNode(s.weave, parentId, {
          kind: 'gen',
          text: prefix,
          arm: {
            model: spec.armModelId,
            substrate: s.substrate,
            params: spec.armParams,
            recipe: spec.armRecipe,
          },
          meta: {
            speaker: usedSpeaker || undefined,
          },
          select: i === 0,
        });
        createdIds[i] = child.id;
        s.streamingNodeIds.add(child.id);
        markWeaveDirty(ctx);
        if (i === 0) renderDocument(ctx);
        renderLeftPane(ctx);
        renderFooter(ctx);
      },
      onProgress: (i, prefill) => {
        showStatus(ctx, `Fork ${i + 1}/${count} · prefill ${prefill.processed}/${prefill.total}…`);
      },
      onThinking: (i) => {
        showStatus(ctx, `Fork ${i + 1}/${count} · thinking…`);
      },
      onRetryWait: (i, wait) => {
        showStatus(ctx, `Fork ${i + 1}/${count} · server busy, retrying in ${wait}s…`);
      },
      onToken: (i, _delta, full, spec) => {
        const id = createdIds[i];
        if (!id || !s.weave.nodes[id]) return;
        if (spec.isSeedRoll) {
          const parsed = parseTupleRoll(full, spec.opener, { streaming: true });
          if (parsed.ready) setNodeText(s.weave, id, parsed.text);
        } else {
          const prefix = usedSpeaker ? `\n@${usedSpeaker}: ` : '';
          setNodeText(s.weave, id, `${prefix}${full}`);
        }
        s.paint();
      },
      onCompleteArm: (i, { content, thinking, usage, aborted }, spec) => {
        const id = createdIds[i];
        if (id) s.streamingNodeIds.delete(id);
        if (aborted) wasAborted = true;
        else okCount += 1;
        if (id && s.weave.nodes[id]) {
          if (spec.isSeedRoll) {
            const parsed = parseTupleRoll(content, spec.opener, { streaming: false });
            setNodeText(s.weave, id, parsed.text);
            s.weave.nodes[id].meta.tuple = {
              form: parsed.form || activeLocks.form,
              era: parsed.era || activeLocks.era,
              tone: parsed.tone || activeLocks.tone,
            };
            if (!s.tupleLocked.form) s.tupleLocks.form = s.weave.nodes[id].meta.tuple.form;
            if (!s.tupleLocked.era) s.tupleLocks.era = s.weave.nodes[id].meta.tuple.era;
            if (!s.tupleLocked.tone) s.tupleLocks.tone = s.weave.nodes[id].meta.tuple.tone;
          } else if (content) {
            const prefix = usedSpeaker ? `\n@${usedSpeaker}: ` : '';
            setNodeText(s.weave, id, `${prefix}${content}`);
          }
          if (thinking) s.weave.nodes[id].meta.thinking = thinking;
          s.weave.nodes[id].meta.usage = usage;
        }
        renderLeftPane(ctx);
      },
      onErrorArm: (i, err) => {
        const id = createdIds[i];
        if (id) s.streamingNodeIds.delete(id);
        errCount += 1;
        showStatus(ctx, `Fork ${i + 1} failed: ${err.message}`, true);
      },
    });
  } finally {
    extraImages.length = 0;
    s.running = null;
    ctx.shell.setBusy(false);
    s.streamingNodeIds.clear();
    if (usedSpeaker) s.nextSpeaker = '';
    if (ctx.alive) {
      renderAll(ctx);
      if (wasAborted) {
        showStatus(ctx, 'Stopped — partial text kept.');
      } else if (errCount > 0 && okCount > 0) {
        showStatus(ctx, `Done (${okCount} ok, ${errCount} failed).`, true);
      } else if (errCount === 0) {
        const hint = okCount > 1 ? ` — press 1–${okCount} to adopt` : '';
        showStatus(ctx, `Done (${okCount} branch${okCount === 1 ? '' : 'es'}${hint}).`);
      }
    }
  }
}

function handleDocumentPaste(ctx, e) {
  if (e.target instanceof Element && e.target.closest('.drawer')) return;
  const items = [...(e.clipboardData?.items || [])];
  const files = items
    .filter((it) => it.kind === 'file' && it.type.startsWith('image/'))
    .map((it) => it.getAsFile())
    .filter(Boolean);
  if (!files.length) return;
  e.preventDefault();
  attachImageFiles(ctx, files, 'scene');
}

function stopRun(ctx) {
  ctx.state.running?.controller.abort();
}

function exportWeaveJson(ctx) {
  const s = ctx.state;
  const payload = JSON.stringify(serializeWeave(s.weave, { includeMedia: true }), null, 2);
  const blob = new Blob([payload], { type: 'application/json' });
  const filename = `${(s.weave.title || 'weave').replace(/[^a-z0-9_-]+/gi, '_')}.loom.json`;
  downloadBlob(blob, filename);
}

async function refreshSavedWeaves(ctx) {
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

function renderSavedWeavesList(ctx) {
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

async function saveCurrentWeave(ctx) {
  const s = ctx.state;
  if (s.saveWeaveBtn) s.saveWeaveBtn.disabled = true;
  const startId = s.weave.id;
  const startRev = s.weaveRev ?? 0;
  try {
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
    showStatus(ctx, `Saved "${s.weave.title}" to data/loom.db.`);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Save failed: ${err.message}`, true);
  } finally {
    if (ctx.alive && s.saveWeaveBtn) s.saveWeaveBtn.disabled = false;
  }
}

async function openSavedWeave(ctx, id) {
  const s = ctx.state;
  const seq = (s.openWeaveSeq = (s.openWeaveSeq ?? 0) + 1);
  try {
    const res = await api.getLoomWeave(id, { signal: ctx.signal });
    if (!ctx.alive || s.openWeaveSeq !== seq) return;
    if (s.running) stopRun(ctx);
    s.weave = deserializeWeave(res.weave);
    s.carriedBar?.clear?.();
    s.savedWeaveId = res.id || s.weave.id;
    s.weaveDirty = false;
    s.weaveRev = (s.weaveRev ?? 0) + 1;
    s.splitTarget = null;
    s.editingAncId = null;
    s.hoverSiblingId = null;
    s.collapsedIds.clear();
    s.activeImageKey = null;
    s.canvasCtrl?.resetFit();
    s.weavesPopover.hidePopover?.();
    renderAll(ctx);
    showStatus(ctx, `Opened "${s.weave.title}".`);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Open failed: ${err.message}`, true);
  }
}

async function deleteSavedWeave(ctx, id) {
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
    showStatus(ctx, 'Deleted saved weave.');
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
  }
}

function isEditableEl(el) {
  if (!el || !(el instanceof HTMLElement)) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

function handleGlobalKey(ctx, e) {
  const s = ctx.state;
  if (document.querySelector('dialog[open]') || document.querySelector('.drawer--open')) return;

  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    if (!s.running) startFork(ctx, { isSeedRoll: false });
    return;
  }

  if (e.key === 'Escape' && !e.defaultPrevented) {
    if (s.running) {
      e.preventDefault();
      stopRun(ctx);
      return;
    }
    if (s.splitTarget) {
      e.preventDefault();
      s.splitTarget = null;
      renderDocument(ctx);
      return;
    }
    if (s.editingAncId) {
      e.preventDefault();
      s.editingAncId = null;
      renderDocument(ctx);
      return;
    }
    if (document.activeElement === s.tailEl) {
      s.tailEl?.blur();
      return;
    }
  }

  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (isEditableEl(document.activeElement)) return;

  if (e.key === '[' || e.key === ']') {
    const siblings = getSiblings(s.weave, s.weave.activeId);
    if (siblings.length <= 1) return;
    e.preventDefault();
    const idx = siblings.findIndex((n) => n.id === s.weave.activeId);
    const nextIdx = e.key === '['
      ? (idx - 1 + siblings.length) % siblings.length
      : (idx + 1) % siblings.length;
    selectNode(ctx, siblings[nextIdx].id);
    return;
  }

  if (e.key >= '1' && e.key <= '9') {
    const siblings = getSiblings(s.weave, s.weave.activeId);
    const idx = Number(e.key) - 1;
    if (idx < siblings.length && siblings.length > 1) {
      e.preventDefault();
      selectNode(ctx, siblings[idx].id);
    }
    return;
  }

  if (e.key === 's') {
    e.preventDefault();
    toggleStar(s.weave, s.weave.activeId);
    markWeaveDirty(ctx);
    renderAll(ctx);
  } else if (e.key === 't') {
    e.preventDefault();
    setLeftTab(ctx, 'tree');
  } else if (e.key === 'c') {
    e.preventDefault();
    setLeftTab(ctx, 'canvas');
  } else if (e.key === 'v') {
    e.preventDefault();
    setLeftTab(ctx, 'compare');
  } else if (e.key === 'm') {
    e.preventDefault();
    toggleMono(ctx);
  }
}

