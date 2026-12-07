// /loom sibling-shell UI controller.
// Reuses /js/api.js, /js/streaming.js, /js/image-prep.js, /js/settings.js,
// /js/settings-drawer.js, /js/preset-bar.js, /js/prompt-section.js, and /js/storage.js.

import { createPage } from '../page.js';
import { armedConfirm, createEl, debounce, dismissPaneOnOutsideClick, fillOptions, setStatus } from '../utils.js';
import { api } from '../api.js';
import {
  rowModel, rowThinking, messagesParams, reconcileSettings, droppedNote,
} from '../settings.js';
import * as drawer from '../settings-drawer.js';
import { createPresetBar } from '../preset-bar.js';
import { createPromptSection } from '../prompt-section.js';
import { mountHotkeysModal } from '../hotkeys.js';
import { lsRead, lsWrite, STORAGE_KEYS, sweepRetiredStorage } from '../storage.js';

import {
  createWeave, nodeText, setNodeText, getPath, getChildren, getSiblings,
  addImageBlock, removeImageBlock, setImageRole, addReticle, removeReticle,
  appendNode, splitNodeAt, deleteSubtree, serializeWeave, deserializeWeave,
} from './weave.js';
import {
  SUBSTRATES, compileMessagesRequest, parseTupleRoll, extractSpeakers,
} from './substrates.js';
import {
  prepareMediaFile, buildReticleCrop, runSequentialForks,
} from './runner.js';

const PAINT_INTERVAL_MS = 66;

const loomPage = createPage({
  async setup(ctx) {
    sweepRetiredStorage();
    const s = ctx.state;
    s.models = [];
    s.modelId = '';
    s.substrate = 'raw';
    s.systemPrompt = '';
    s.appliedPresetId = null;
    s.forkCount = 2;
    s.armCompareOpen = false;
    s.armOverrides = [{}, {}]; // overrides for Fork #2 and Fork #3
    s.tupleLocks = { form: '', era: '', tone: '' };
    s.tupleLocked = { form: false, era: false, tone: false };
    s.nextSpeaker = '';
    s.attachReticleCrops = true;
    s.editingNodeId = null;
    s.hoverSiblingId = null;
    s.running = null; // { controller }
    s.weave = loadDraftWeave();

    buildShell(ctx);

    s.scheduleSave = debounce(() => saveDraftWeave(ctx), 400);
    ctx.onTeardown(() => s.scheduleSave.flush());
    ctx.onHide(() => s.scheduleSave.flush());

    s.presetBar = createPresetBar(ctx, {
      noun: 'weave',
      getPrompt: () => s.systemPrompt || null,
      setPrompt: (v) => {
        s.systemPrompt = v ?? '';
        s.promptSection.setValue(s.systemPrompt);
      },
      onStatus: (text, isError) => showStatus(ctx, text, isError),
      docId: () => s.weave.id,
      onIndicator: () => {},
      getStamp: () => s.appliedPresetId,
      setStamp: (id) => { s.appliedPresetId = id; },
      model: () => selectedRowModel(ctx),
    });
    s.presetBar.refresh().catch(() => {});

    s.promptSection = createPromptSection(ctx, {
      owner: () => s.weave.id,
      get: () => s.systemPrompt,
      set: (v) => { s.systemPrompt = v ?? ''; },
      persist: () => {},
      onEdit: () => s.presetBar.updateProvenance(),
      label: 'System prompt override for /loom',
    });

    const headerActions = document.getElementById('loom-header-actions');
    drawer.mountSettingsDrawer(headerActions, headerActions);
    mountHotkeysModal();

    const unregister = drawer.registerSettings({
      caps: () => selectedModelRow(ctx)?.capabilities ?? [],
      thinking: () => rowThinking(selectedModelRow(ctx)),
      requestFields: () => selectedModelRow(ctx)?.engine?.decoding?.request_fields?.value ?? null,
      modelDefaults: () => ({ enable_thinking: selectedModelRow(ctx)?.thinking_default ?? null }),
      samplerDefaults: () => selectedModelRow(ctx)?.sampler_defaults ?? null,
      samplerSources: () => selectedModelRow(ctx)?.sampler_sources ?? null,
      samplers: 'enabled',
      scope: () => 'Applies to /loom generations (Arm Compare overrides individual forks).',
      sections: () => [s.presetBar.buildSection(), s.promptSection.element],
      onOpen: s.presetBar.onDrawerOpen,
    });
    ctx.onTeardown(unregister);

    s.paint = ctx.throttleTime(() => {
      renderPath(ctx);
      renderRail(ctx);
    }, PAINT_INTERVAL_MS);

    const onKeyDown = (e) => handleGlobalKey(ctx, e);
    document.addEventListener('keydown', onKeyDown);
    ctx.onTeardown(() => document.removeEventListener('keydown', onKeyDown));

    const onPaste = (e) => handleDocumentPaste(ctx, e);
    document.addEventListener('paste', onPaste);
    ctx.onTeardown(() => document.removeEventListener('paste', onPaste));

    const res = await api.listModels({ signal: ctx.signal }).catch((err) => {
      if (ctx.alive) showStatus(ctx, `Could not load models: ${err.message}`, true);
      return { data: [] };
    });
    if (!ctx.alive) return;

    s.models = (res.data ?? []).filter((m) => !m.engine?.embedding && !m.engine?.audio);
    fillOptions(s.modelSelect, s.models.map((m) => m.id));
    s.modelId = s.modelSelect.value || '';
    reconcileForModel(ctx);
    renderAll(ctx);
    document.getElementById('loom-main').dataset.mounted = 'loom';
  },
});

function loadDraftWeave() {
  const raw = lsRead(STORAGE_KEYS.LOOM_DRAFT);
  if (raw) {
    try {
      return deserializeWeave(raw);
    } catch {
      // Corrupt draft falls back to a fresh weave.
    }
  }
  return createWeave();
}

function saveDraftWeave(ctx) {
  const s = ctx.state;
  const fullJson = JSON.stringify(serializeWeave(s.weave, { includeMedia: true }));
  if (lsWrite(STORAGE_KEYS.LOOM_DRAFT, fullJson)) return;
  const textOnlyJson = JSON.stringify(serializeWeave(s.weave, { includeMedia: false }));
  if (lsWrite(STORAGE_KEYS.LOOM_DRAFT, textOnlyJson)) {
    showStatus(ctx, 'Draft saved (text only — export JSON to keep attached images).');
  }
}

function selectedModelRow(ctx) {
  return ctx.state.models.find((m) => m.id === ctx.state.modelId) || null;
}

function selectedRowModel(ctx) {
  return rowModel(selectedModelRow(ctx));
}

function reconcileForModel(ctx) {
  const removed = droppedNote(reconcileSettings(selectedRowModel(ctx)));
  if (removed) showStatus(ctx, removed);
  drawer.requestRebuild({ force: true });
}

function hasWeaveContent(weave) {
  if (!weave?.nodes) return false;
  if (Object.keys(weave.nodes).length > 1) return true;
  const root = weave.nodes[weave.rootId];
  if (!root) return false;
  if (nodeText(root).trim().length > 0) return true;
  return (root.blocks || []).some((b) => b.type === 'image');
}

function showStatus(ctx, text, isError = false) {
  if (!ctx.state.statusEl) return;
  setStatus(ctx.state.statusEl, text, isError);
  ctx.state.statusEl.classList.toggle('loom-status--error', Boolean(isError && text));
}

// ---------------------------------------------------------------------------
// DOM shell
// ---------------------------------------------------------------------------

function buildShell(ctx) {
  const s = ctx.state;
  const headerLeft = document.querySelector('.loom-header__left');
  const headerCenter = document.getElementById('loom-header-center');
  const headerActions = document.getElementById('loom-header-actions');

  s.titleInput = createEl('input', {
    class: 'loom-title-input',
    type: 'text',
    'aria-label': 'Weave title',
    placeholder: 'Untitled weave',
    value: s.weave.title || '',
  });
  s.titleInput.addEventListener('input', () => {
    s.weave.title = s.titleInput.value.trim() || 'Untitled weave';
    s.scheduleSave();
  });
  headerLeft?.append(s.titleInput);

  s.modelSelect = createEl('select', { class: 'input loom-model-select', 'aria-label': 'Model' });
  s.modelSelect.addEventListener('change', () => {
    s.modelId = s.modelSelect.value;
    reconcileForModel(ctx);
    renderArms(ctx);
  });

  s.substrateBtns = {};
  const seg = createEl('div', { class: 'loom-seg', role: 'tablist', 'aria-label': 'Substrate' }, SUBSTRATES.map((sub) => {
    const label = sub === 'raw' ? 'Raw' : sub === 'voices' ? 'Voices' : 'Tuple';
    const btn = createEl('button', {
      type: 'button',
      class: `loom-seg__btn${s.substrate === sub ? ' loom-seg__btn--active' : ''}`,
      role: 'tab',
      'aria-selected': String(s.substrate === sub),
      dataset: { substrate: sub },
    }, [label]);
    btn.addEventListener('click', () => {
      s.substrate = sub;
      for (const [k, b] of Object.entries(s.substrateBtns)) {
        b.classList.toggle('loom-seg__btn--active', k === sub);
        b.setAttribute('aria-selected', String(k === sub));
      }
      renderSubbar(ctx);
    });
    s.substrateBtns[sub] = btn;
    return btn;
  }));

  headerCenter.replaceChildren(s.modelSelect, seg);

  const onNewWeave = () => {
    if (s.running) stopRun(ctx);
    s.weave = createWeave();
    s.editingNodeId = null;
    s.hoverSiblingId = null;
    s.scheduleSave();
    renderAll(ctx);
    showStatus(ctx, 'Started new weave.');
  };
  const onExportWeave = () => exportWeaveJson(ctx);
  const onImportWeave = () => importInput.click();

  const newBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost loom-action-desktop' }, ['New']);
  armedConfirm(newBtn, onNewWeave, 'New?', () => hasWeaveContent(s.weave), () => s.weave.id);

  const exportBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost loom-action-desktop' }, ['Export']);
  exportBtn.addEventListener('click', onExportWeave);

  const importInput = createEl('input', { type: 'file', accept: 'application/json,.json', hidden: true });
  importInput.addEventListener('change', async () => {
    const file = importInput.files?.[0];
    importInput.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      s.weave = deserializeWeave(text);
      s.editingNodeId = null;
      s.hoverSiblingId = null;
      s.scheduleSave();
      renderAll(ctx);
      showStatus(ctx, `Imported "${s.weave.title}".`);
    } catch (err) {
      showStatus(ctx, `Import failed: ${err.message}`, true);
    }
  });
  const importBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost loom-action-desktop' }, ['Import']);
  importBtn.addEventListener('click', onImportWeave);

  const moreNewBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['New weave']);
  const moreImportBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Import JSON…']);
  const moreExportBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Export JSON']);
  const moreMenu = createEl('details', { class: 'loom-more' }, [
    createEl('summary', {
      class: 'btn btn--sm btn--ghost loom-more__btn',
      'aria-label': 'Weave actions',
      title: 'Weave actions',
    }, ['⋯']),
    createEl('div', { class: 'loom-more__menu' }, [moreNewBtn, moreImportBtn, moreExportBtn]),
  ]);
  armedConfirm(
    moreNewBtn,
    () => { moreMenu.open = false; onNewWeave(); },
    'New weave?',
    () => hasWeaveContent(s.weave),
    () => s.weave.id,
  );
  moreMenu.addEventListener('toggle', () => {
    if (!moreMenu.open) moreNewBtn.disarm?.();
  });
  moreImportBtn.addEventListener('click', () => { moreMenu.open = false; onImportWeave(); });
  moreExportBtn.addEventListener('click', () => { moreMenu.open = false; onExportWeave(); });

  const onDocClickCloseMore = (e) => {
    if (moreMenu.open && e.target instanceof Element && !moreMenu.contains(e.target)) {
      moreMenu.open = false;
    }
  };
  document.addEventListener('click', onDocClickCloseMore);
  ctx.onTeardown(() => document.removeEventListener('click', onDocClickCloseMore));

  headerActions.replaceChildren(newBtn, importBtn, exportBtn, moreMenu, importInput);

  // Stage (left)
  s.subbarEl = createEl('div', { class: 'loom-subbar' });
  s.mediaEl = createEl('div', { class: 'loom-media' });
  s.pathEl = createEl('div', { class: 'loom-path' });
  const readerEl = createEl('div', { class: 'loom-reader' }, [s.pathEl]);

  // Composer
  s.composerInput = createEl('textarea', {
    class: 'loom-composer__input',
    rows: 2,
    placeholder: 'Optional text to append before forking (or leave blank to continue directly from cursor)…',
  });

  s.forkCountSelect = createEl('select', { class: 'input loom-fork-select', 'aria-label': 'Fork count' }, [
    createEl('option', { value: '1' }, ['Fork ×1']),
    createEl('option', { value: '2', selected: true }, ['Fork ×2']),
    createEl('option', { value: '3' }, ['Fork ×3']),
  ]);
  s.forkCountSelect.addEventListener('change', () => {
    s.forkCount = Number(s.forkCountSelect.value) || 1;
    renderArms(ctx);
  });

  s.armToggleBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Arm Compare']);
  s.armToggleBtn.addEventListener('click', () => {
    s.armCompareOpen = !s.armCompareOpen;
    renderArms(ctx);
  });

  s.railToggleBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost loom-rail-toggle',
    'aria-expanded': 'false',
  }, ['Branches (1/1)']);
  s.railToggleBtn.addEventListener('click', () => {
    const open = s.layoutEl.classList.toggle('loom-layout--rail-open');
    s.railToggleBtn.setAttribute('aria-expanded', String(open));
  });

  s.forkBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Fork']);
  s.forkBtn.addEventListener('click', () => (s.running ? stopRun(ctx) : startFork(ctx, { isSeedRoll: false })));

  s.armsEl = createEl('div', { class: 'loom-arms', hidden: true });
  s.statusEl = createEl('div', { class: 'loom-status', role: 'status', 'aria-live': 'polite' });

  const composerEl = createEl('div', { class: 'loom-composer' }, [
    createEl('div', { class: 'loom-composer__row' }, [s.composerInput]),
    s.armsEl,
    createEl('div', { class: 'loom-composer__controls' }, [
      createEl('div', { class: 'loom-composer__left' }, [s.forkCountSelect, s.armToggleBtn, s.railToggleBtn]),
      createEl('div', { class: 'loom-composer__right' }, [s.forkBtn]),
    ]),
    s.statusEl,
  ]);

  const toolsEl = createEl('div', { class: 'loom-tools' }, [s.subbarEl, s.mediaEl]);
  const stageEl = createEl('section', { class: 'loom-stage' }, [
    toolsEl,
    readerEl,
    composerEl,
  ]);

  // Drag & drop image attach on stage
  stageEl.addEventListener('dragover', (e) => {
    if (e.dataTransfer?.types?.includes('Files')) e.preventDefault();
  });
  stageEl.addEventListener('drop', (e) => {
    const files = [...(e.dataTransfer?.files || [])].filter((f) => f.type.startsWith('image/'));
    if (!files.length) return;
    e.preventDefault();
    attachImageFiles(ctx, files, 'scene');
  });

  // Right rail
  s.siblingsEl = createEl('div', { class: 'loom-rail__section' });
  s.treeEl = createEl('div', { class: 'loom-rail__section' });
  const railEl = createEl('aside', { class: 'loom-rail', 'aria-label': 'Branches and weave tree' }, [
    s.siblingsEl,
    s.treeEl,
  ]);

  const layout = createEl('div', { class: 'loom-layout' }, [stageEl, railEl]);
  s.layoutEl = layout;
  dismissPaneOnOutsideClick(layout, 'loom-layout--rail-open', '.loom-rail', '.loom-rail-toggle');
  layout.addEventListener('click', () => {
    s.railToggleBtn?.setAttribute('aria-expanded', String(layout.classList.contains('loom-layout--rail-open')));
  });
  ctx.el.replaceChildren(layout);
}

// ---------------------------------------------------------------------------
// Renderers
// ---------------------------------------------------------------------------

function renderAll(ctx) {
  if (ctx.state.titleInput && document.activeElement !== ctx.state.titleInput) {
    ctx.state.titleInput.value = ctx.state.weave.title || '';
  }
  renderSubbar(ctx);
  renderMedia(ctx);
  renderPath(ctx);
  renderArms(ctx);
  renderRail(ctx);
}

function renderSubbar(ctx) {
  const s = ctx.state;
  const sub = s.substrate;

  if (sub === 'raw') {
    const seedBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Roll Seed']);
    seedBtn.disabled = Boolean(s.running);
    seedBtn.addEventListener('click', () => startFork(ctx, { isSeedRoll: true }));
    const note = createEl('span', { class: 'loom-subbar__note' }, [
      'Trailing-assistant prefill · zero assistant voice · frozen-prefix seed rolls.',
    ]);
    s.subbarEl.replaceChildren(seedBtn, note);
    return;
  }

  if (sub === 'voices') {
    const input = createEl('input', {
      class: 'input loom-voice-input',
      type: 'text',
      placeholder: '@speaker (optional)',
      value: s.nextSpeaker,
    });
    input.addEventListener('input', () => { s.nextSpeaker = input.value; });

    const pathText = getPath(s.weave, s.weave.activeId).map(nodeText).join('');
    const speakers = extractSpeakers(pathText);
    const chips = speakers.map((sp) => {
      const btn = createEl('button', { type: 'button', class: 'loom-voice-chip' }, [`@${sp}`]);
      btn.addEventListener('click', () => {
        s.nextSpeaker = sp;
        input.value = sp;
      });
      return btn;
    });
    s.subbarEl.replaceChildren(
      createEl('span', { style: 'color: var(--ink-muted); font-size: var(--text-xs);' }, ['Next voice:']),
      input,
      ...chips,
    );
    return;
  }

  // Tuple slot machine
  const slots = ['form', 'era', 'tone'].map((key) => {
    const locked = Boolean(s.tupleLocked[key]);
    const inp = createEl('input', {
      class: 'loom-slot__input',
      type: 'text',
      placeholder: `any ${key}`,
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

  const rollBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Roll Tuple Seed']);
  rollBtn.disabled = Boolean(s.running);
  rollBtn.addEventListener('click', () => startFork(ctx, { isSeedRoll: true }));
  s.subbarEl.replaceChildren(...slots, rollBtn);
}

function renderMedia(ctx) {
  const s = ctx.state;
  const activeNode = s.weave.nodes[s.weave.activeId];
  const path = getPath(s.weave, s.weave.activeId);

  const fileInput = createEl('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true });
  fileInput.addEventListener('change', () => {
    const files = [...(fileInput.files || [])];
    fileInput.value = '';
    if (files.length) attachImageFiles(ctx, files, 'scene');
  });

  const addSceneBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['+ Image']);
  addSceneBtn.addEventListener('click', () => fileInput.click());

  const cropCheck = createEl('input', { type: 'checkbox', checked: s.attachReticleCrops });
  cropCheck.addEventListener('change', () => { s.attachReticleCrops = cropCheck.checked; });
  const cropLabel = createEl('label', { style: 'display: inline-flex; align-items: center; gap: 4px; cursor: pointer;' }, [
    cropCheck,
    'Send reticle crops',
  ]);

  const cards = [];
  const missingBlocks = [];
  for (const node of path) {
    (node.blocks || []).forEach((block, blockIdx) => {
      if (block.type !== 'image') return;
      const entry = s.weave.media[block.blobRef];
      if (!entry) {
        missingBlocks.push({ nodeId: node.id, blobRef: block.blobRef });
        return;
      }

      const imgEl = createEl('img', { src: entry.dataUrl, alt: entry.name || 'Attached image' });
      const wrap = createEl('div', {
        class: 'loom-img-wrap',
        title: 'Click image to drop a numbered reticle pin',
      }, [imgEl]);

      wrap.addEventListener('click', (e) => {
        if (e.target.closest('.loom-reticle')) return;
        const rect = imgEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const x = (e.clientX - rect.left) / rect.width;
        const y = (e.clientY - rect.top) / rect.height;
        addReticle(s.weave, node.id, block.blobRef, { x, y });
        s.scheduleSave();
        renderMedia(ctx);
      });

      for (const pin of block.reticles || []) {
        const pinBtn = createEl('button', {
          type: 'button',
          class: 'loom-reticle',
          style: `left: ${pin.x * 100}%; top: ${pin.y * 100}%;`,
          title: `Pin #${pin.n} (${Math.round(pin.x * 100)}%, ${Math.round(pin.y * 100)}%) — click to remove`,
        }, [String(pin.n)]);
        pinBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          removeReticle(s.weave, node.id, block.blobRef, pin.n);
          s.scheduleSave();
          renderMedia(ctx);
        });
        wrap.append(pinBtn);
      }

      const roleBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Toggle Scene vs Prior role',
      }, [block.role === 'prior' ? 'Prior' : 'Scene']);
      roleBtn.addEventListener('click', () => {
        setImageRole(s.weave, node.id, blockIdx, block.role === 'prior' ? 'scene' : 'prior');
        s.scheduleSave();
        renderMedia(ctx);
      });

      const rmBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['×']);
      rmBtn.addEventListener('click', () => {
        removeImageBlock(s.weave, node.id, blockIdx);
        s.scheduleSave();
        renderMedia(ctx);
      });

      const metaRow = createEl('div', { class: 'loom-img-card__meta' }, [
        createEl('span', {}, [`${entry.w || '?'}×${entry.h || '?'}${node.id === activeNode?.id ? '' : ' (anc)'}`]),
        createEl('span', { style: 'display: inline-flex; gap: 2px;' }, [roleBtn, rmBtn]),
      ]);

      cards.push(createEl('div', { class: 'loom-img-card' }, [wrap, metaRow]));
    });
  }

  const barItems = [
    addSceneBtn,
    fileInput,
    cards.length ? cropLabel : createEl('span', { class: 'loom-media__hint' }, ['Drop or attach an image (click image to pin ①/② reticles).']),
  ];
  if (missingBlocks.length) {
    const clearMissingBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear']);
    clearMissingBtn.addEventListener('click', () => {
      for (const node of path) {
        node.blocks = (node.blocks || []).filter(
          (b) => b.type !== 'image' || Boolean(s.weave.media[b.blobRef]),
        );
      }
      s.scheduleSave();
      renderMedia(ctx);
    });
    barItems.push(
      createEl('span', { class: 'loom-pill' }, [
        `${missingBlocks.length} image${missingBlocks.length > 1 ? 's' : ''} not saved in draft`,
      ]),
      clearMissingBtn,
    );
  }
  const bar = createEl('div', { class: 'loom-media__bar' }, barItems);
  const cardsWrap = createEl('div', { class: 'loom-media__cards' }, cards);
  s.mediaEl.classList.toggle('loom-media--has-cards', cards.length > 0);
  s.mediaEl.replaceChildren(bar, cardsWrap);
}

function renderPath(ctx) {
  const s = ctx.state;
  const path = getPath(s.weave, s.weave.activeId);
  const els = [];

  for (const node of path) {
    const isActive = node.id === s.weave.activeId;
    const isEditing = s.editingNodeId === node.id;
    const text = nodeText(node);

    const card = createEl('article', {
      class: `loom-node${isActive ? ' loom-node--active' : ''}${node.kind === 'gen' ? ' loom-node--gen' : ''}`,
      dataset: { nodeId: node.id },
    });

    if (isEditing) {
      const ta = createEl('textarea', { class: 'loom-node__editor', value: text });
      const saveBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Done']);
      saveBtn.addEventListener('click', () => {
        setNodeText(s.weave, node.id, ta.value);
        s.editingNodeId = null;
        s.scheduleSave();
        renderAll(ctx);
      });

      const splitBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm',
        title: 'Split this node at the current cursor position so you can fork mid-sentence',
      }, ['Split at cursor']);
      splitBtn.addEventListener('click', () => {
        setNodeText(s.weave, node.id, ta.value);
        const pos = ta.selectionStart ?? 0;
        const res = splitNodeAt(s.weave, node.id, pos);
        if (!res) {
          showStatus(ctx, 'Place cursor inside the text (not at start or end) to split.', true);
          return;
        }
        s.editingNodeId = null;
        s.scheduleSave();
        renderAll(ctx);
        showStatus(ctx, 'Split node at cursor — click Fork to branch from here.');
      });

      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', () => {
        s.editingNodeId = null;
        renderPath(ctx);
      });

      const actions = createEl('div', { class: 'loom-node__bar' }, [
        createEl('span', {}, ['Place cursor inside text to split and branch mid-sentence.']),
        createEl('div', { class: 'loom-node__actions' }, [cancelBtn, splitBtn, saveBtn]),
      ]);
      card.append(ta, actions);
    } else {
      if (node.meta?.thinking) {
        const thinkDetails = createEl('details', { class: 'loom-think' }, [
          createEl('summary', {}, ['Thinking']),
          createEl('pre', {}, [node.meta.thinking]),
        ]);
        card.append(thinkDetails);
      }
      const body = createEl('div', {
        class: `loom-node__body${text ? '' : ' loom-node__body--empty'}`,
      }, [text || (node.kind === 'root' ? 'Empty root — drop/paste an image, roll a seed, or type below to begin…' : '(rolling…)')]);
      body.addEventListener('click', () => {
        if (s.weave.activeId !== node.id) {
          s.weave.activeId = node.id;
          s.hoverSiblingId = null;
          renderAll(ctx);
        }
      });
      card.append(body);

      const badges = buildNodeBadges(node);
      const actions = [];
      if (isActive && !s.running) {
        if (node.kind === 'gen' && node.parentId) {
          const rerollBtn = createEl('button', {
            type: 'button',
            class: 'btn btn--sm btn--ghost',
            title: 'Generate a fresh sibling branch from the same parent (reuses prefix cache)',
          }, ['Reroll']);
          rerollBtn.addEventListener('click', () => {
            s.weave.activeId = node.parentId;
            startFork(ctx, { isSeedRoll: false, countOverride: 1 });
          });
          actions.push(rerollBtn);
        }

        const editBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Edit / Split']);
        editBtn.addEventListener('click', () => {
          s.editingNodeId = node.id;
          renderPath(ctx);
        });
        actions.push(editBtn);

        if (node.id !== s.weave.rootId) {
          const delBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Delete']);
          armedConfirm(
            delBtn,
            () => {
              deleteSubtree(s.weave, node.id);
              s.scheduleSave();
              renderAll(ctx);
            },
            'Delete?',
            null,
            () => node.id,
          );
          actions.push(delBtn);
        }
      }
      if (badges.length || actions.length) {
        card.append(createEl('div', { class: 'loom-node__bar' }, [
          createEl('div', { class: 'loom-node__badges' }, badges),
          createEl('div', { class: 'loom-node__actions' }, actions),
        ]));
      }
    }

    // Inline ghost preview replaces the active sibling in place while hovered in the rail.
    if (isActive && s.hoverSiblingId && s.hoverSiblingId !== s.weave.activeId) {
      const ghost = s.weave.nodes[s.hoverSiblingId];
      if (ghost && ghost.parentId === node.parentId) {
        const ghostCard = createEl('article', { class: 'loom-node loom-node--ghost' }, [
          createEl('div', { class: 'loom-node__badges', style: 'margin-bottom: 4px;' }, [
            createEl('span', { class: 'loom-pill loom-pill--accent' }, ['Ghost preview']),
            ...buildNodeBadges(ghost),
          ]),
          createEl('div', { class: 'loom-node__body' }, [nodeText(ghost) || '(empty)']),
        ]);
        els.push(ghostCard);
        continue;
      }
    }

    els.push(card);
  }

  s.pathEl.replaceChildren(...els);
}

function buildNodeBadges(node) {
  const pills = [];
  if (node.arm?.model) {
    pills.push(createEl('span', { class: 'loom-pill' }, [node.arm.model]));
  }
  if (node.meta?.tuple) {
    const t = [node.meta.tuple.form, node.meta.tuple.era, node.meta.tuple.tone].filter(Boolean).join(' · ');
    if (t) pills.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [t]));
  }
  if (node.arm?.params?.layer_contrast) {
    pills.push(createEl('span', { class: 'loom-pill' }, [`DoLa ${node.arm.params.layer_contrast}`]));
  }
  if (node.arm?.params?.loop_contrast) {
    pills.push(createEl('span', { class: 'loom-pill' }, [`loop ${node.arm.params.loop_contrast}`]));
  }
  const u = node.meta?.usage;
  if (u && (u.cached_tokens || u.tps)) {
    const parts = [];
    if (u.cached_tokens) {
      parts.push(u.prompt_tokens ? `${u.cached_tokens}/${u.prompt_tokens} cached` : `${u.cached_tokens} cached`);
    }
    if (u.tps) parts.push(`${u.tps} tok/s`);
    pills.push(createEl('span', { class: 'loom-pill' }, [parts.join(' · ')]));
  }
  return pills;
}

function renderArms(ctx) {
  const s = ctx.state;
  const show = s.armCompareOpen && s.forkCount > 1;
  s.armsEl.hidden = !show;
  if (!show) return;

  const rows = [];
  for (let idx = 1; idx < s.forkCount; idx += 1) {
    const ov = s.armOverrides[idx - 1] || (s.armOverrides[idx - 1] = {});
    const targetRow = s.models.find((m) => m.id === (ov.model || s.modelId)) || selectedModelRow(ctx);
    const caps = new Set(targetRow?.capabilities || []);

    const modelSel = createEl('select', { 'aria-label': `Arm ${idx + 1} model` }, [
      createEl('option', { value: '' }, ['Same model']),
      ...s.models.map((m) => createEl('option', { value: m.id, selected: ov.model === m.id }, [m.id])),
    ]);
    modelSel.addEventListener('change', () => {
      ov.model = modelSel.value || '';
      renderArms(ctx);
    });

    const tempInput = createEl('input', {
      class: 'loom-arm-num',
      type: 'number', step: '0.05', min: '0', max: '2', placeholder: 'temp',
      value: ov.temperature ?? '',
    });
    tempInput.addEventListener('input', () => { ov.temperature = tempInput.value; });

    const controls = [
      createEl('strong', {}, [`Arm ${idx + 1}:`]),
      modelSel,
      tempInput,
    ];

    if (caps.has('layer_contrast')) {
      const dola = createEl('input', {
        class: 'loom-arm-num--wide',
        type: 'number', step: '0.1', min: '0', max: '2', placeholder: 'layer_contrast',
        value: ov.layer_contrast ?? '',
      });
      dola.addEventListener('input', () => { ov.layer_contrast = dola.value; });
      controls.push(dola);
    }
    if (caps.has('loop_contrast')) {
      const lc = createEl('input', {
        class: 'loom-arm-num--wide',
        type: 'number', step: '0.1', min: '0', max: '2', placeholder: 'loop_contrast',
        value: ov.loop_contrast ?? '',
      });
      lc.addEventListener('input', () => { ov.loop_contrast = lc.value; });
      controls.push(lc);
    }

    rows.push(createEl('div', { class: 'loom-arm-row' }, controls));
  }
  s.armsEl.replaceChildren(...rows);
}

function renderRail(ctx) {
  const s = ctx.state;
  const siblings = getSiblings(s.weave, s.weave.activeId);
  const activeIdx = siblings.findIndex((n) => n.id === s.weave.activeId);

  if (s.railToggleBtn) {
    s.railToggleBtn.textContent = `Branches (${activeIdx + 1}/${siblings.length})`;
  }

  const closeRail = () => {
    s.layoutEl?.classList.remove('loom-layout--rail-open');
    s.railToggleBtn?.setAttribute('aria-expanded', 'false');
  };

  const closeRailBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost loom-rail__close',
    'aria-label': 'Close branches',
  }, ['Close']);
  closeRailBtn.addEventListener('click', closeRail);

  const sibHead = createEl('div', { class: 'loom-rail__head' }, [
    createEl('span', {}, [`Siblings (${activeIdx + 1}/${siblings.length})`]),
    createEl('span', { style: 'display: inline-flex; align-items: center; gap: var(--space-2);' }, [
      createEl('span', {}, ['[ / ]']),
      closeRailBtn,
    ]),
  ]);

  const sibCards = siblings.map((sib, i) => {
    const active = sib.id === s.weave.activeId;
    const btn = createEl('button', {
      type: 'button',
      class: `loom-sibling${active ? ' loom-sibling--active' : ''}`,
    }, [
      createEl('div', { class: 'loom-sibling__snippet' }, [nodeText(sib) || '(empty)']),
      createEl('div', { class: 'loom-sibling__meta' }, [
        createEl('span', { class: 'loom-pill' }, [`#${i + 1}`]),
        ...buildNodeBadges(sib),
      ]),
    ]);
    // Mouse-only ghost preview: on iOS Safari WebKit, mutating DOM on touch
    // mouseenter swallows the first tap and forces a double-tap.
    btn.addEventListener('pointerenter', (e) => {
      if (e.pointerType !== 'mouse') return;
      if (sib.id !== s.weave.activeId) {
        s.hoverSiblingId = sib.id;
        renderPath(ctx);
      }
    });
    btn.addEventListener('pointerleave', (e) => {
      if (e.pointerType !== 'mouse') return;
      if (s.hoverSiblingId === sib.id) {
        s.hoverSiblingId = null;
        renderPath(ctx);
      }
    });
    btn.addEventListener('click', () => {
      s.weave.activeId = sib.id;
      s.hoverSiblingId = null;
      s.editingNodeId = null;
      closeRail();
      s.scheduleSave();
      renderAll(ctx);
    });
    return btn;
  });

  s.siblingsEl.replaceChildren(sibHead, ...sibCards);

  // Compact tree minimap
  const treeRows = [];
  const walk = (id, depth) => {
    const n = s.weave.nodes[id];
    if (!n) return;
    const preview = (nodeText(n).replace(/\s+/g, ' ').trim() || '(root)').slice(0, 48);
    const btn = createEl('button', {
      type: 'button',
      class: `loom-tree__row${id === s.weave.activeId ? ' loom-tree__row--active' : ''}`,
      style: `padding-left: ${8 + depth * 12}px;`,
    }, [`${n.kind === 'gen' ? '◆' : '○'} ${preview}`]);
    btn.addEventListener('click', () => {
      s.weave.activeId = id;
      s.hoverSiblingId = null;
      s.editingNodeId = null;
      closeRail();
      s.scheduleSave();
      renderAll(ctx);
    });
    treeRows.push(btn);
    for (const child of getChildren(s.weave, id)) {
      walk(child.id, depth + 1);
    }
  };
  walk(s.weave.rootId, 0);

  s.treeEl.replaceChildren(
    createEl('div', { class: 'loom-rail__head' }, [
      createEl('span', {}, [`Weave Tree (${Object.keys(s.weave.nodes).length})`]),
    ]),
    createEl('div', { class: 'loom-tree' }, treeRows),
  );
}

// ---------------------------------------------------------------------------
// Actions: attach images, Fork xN, Stop, Export, Hotkeys
// ---------------------------------------------------------------------------

async function attachImageFiles(ctx, files, role = 'scene') {
  const s = ctx.state;
  let added = 0;
  for (const file of files) {
    try {
      const mediaRecord = await prepareMediaFile(file);
      addImageBlock(s.weave, s.weave.activeId, mediaRecord, role);
      added += 1;
    } catch (err) {
      showStatus(ctx, `Image attach failed: ${err.message}`, true);
    }
  }
  if (added) {
    s.scheduleSave();
    renderMedia(ctx);
    showStatus(ctx, `Attached ${added} image${added > 1 ? 's' : ''} to active node.`);
  }
}

async function startFork(ctx, { isSeedRoll = false, countOverride = null } = {}) {
  const s = ctx.state;
  if (s.running) return;
  if (!s.modelId) {
    showStatus(ctx, 'No chat/vision models available.', true);
    return;
  }

  // Commit any open inline Edit / Split editor before forking so edits are never lost.
  if (s.editingNodeId) {
    const openEditor = s.pathEl?.querySelector(
      `article[data-node-id="${CSS.escape(s.editingNodeId)}"] .loom-node__editor`,
    );
    if (openEditor) {
      setNodeText(s.weave, s.editingNodeId, openEditor.value);
    }
    s.editingNodeId = null;
  }

  // If composer has text, append it as a human node first (or set root text if empty).
  const typed = s.composerInput.value;
  if (typed && !isSeedRoll) {
    const active = s.weave.nodes[s.weave.activeId];
    if (active && active.kind === 'root' && !nodeText(active).trim()) {
      setNodeText(s.weave, active.id, typed);
    } else {
      appendNode(s.weave, s.weave.activeId, { kind: 'human', text: typed });
    }
    s.composerInput.value = '';
  }

  const parentId = s.weave.activeId;
  const activeNode = s.weave.nodes[parentId];
  const pathHasImages = getPath(s.weave, parentId).some((n) => (n.blocks || []).some((b) => b.type === 'image'));
  const pathHasText = Boolean(getPath(s.weave, parentId).map(nodeText).join('').trim());
  const effectiveSeedRoll = isSeedRoll || (s.substrate === 'raw' && !pathHasText && !pathHasImages);
  const seedIntoEmptyRoot =
    effectiveSeedRoll &&
    activeNode &&
    activeNode.id === s.weave.rootId &&
    !nodeText(activeNode).trim() &&
    getChildren(s.weave, activeNode.id).length === 0;
  const baseParams = messagesParams(selectedRowModel(ctx));

  // Build reticle crops once per fork burst so every sibling shares identical image bytes.
  const extraImages = [];
  if (s.attachReticleCrops && !effectiveSeedRoll) {
    const path = getPath(s.weave, parentId);
    for (const node of path) {
      for (const block of node.blocks || []) {
        if (block.type !== 'image' || !block.reticles?.length) continue;
        const entry = s.weave.media[block.blobRef];
        if (!entry) continue;
        for (const pin of block.reticles) {
          try {
            extraImages.push(await buildReticleCrop(entry, pin));
          } catch { /* ignore crop failure */ }
        }
      }
    }
  }

  const count = effectiveSeedRoll ? 1 : (countOverride ?? s.forkCount);
  const usedSpeaker = s.substrate === 'voices' && !effectiveSeedRoll
    ? s.nextSpeaker.replace(/^@+/, '').trim()
    : '';
  const activeLocks = {
    form: s.tupleLocked.form ? s.tupleLocks.form : '',
    era: s.tupleLocked.era ? s.tupleLocks.era : '',
    tone: s.tupleLocked.tone ? s.tupleLocks.tone : '',
  };

  const specs = [];
  const allWarnings = [];
  for (let i = 0; i < count; i += 1) {
    const ov = i === 0 || !s.armCompareOpen ? {} : (s.armOverrides[i - 1] || {});
    const armModelId = ov.model || s.modelId;
    const armModelRow = s.models.find((m) => m.id === armModelId) || selectedModelRow(ctx);
    const armParams = {};
    if (ov.temperature !== undefined && ov.temperature !== '') armParams.temperature = Number(ov.temperature);
    if (ov.layer_contrast !== undefined && ov.layer_contrast !== '') armParams.layer_contrast = Number(ov.layer_contrast);
    if (ov.loop_contrast !== undefined && ov.loop_contrast !== '') armParams.loop_contrast = Number(ov.loop_contrast);

    const compiled = compileMessagesRequest(s.weave, parentId, {
      substrate: s.substrate,
      modelRow: armModelRow,
      modelId: armModelId,
      baseParams,
      armOverride: { model: armModelId, params: armParams },
      systemPrompt: s.systemPrompt,
      nextSpeaker: usedSpeaker,
      isSeedRoll: effectiveSeedRoll,
      tupleLocks: activeLocks,
      extraImages,
    });
    allWarnings.push(...compiled.warnings);
    specs.push({
      ...compiled,
      armModelId,
      armParams,
    });
  }

  const controller = ctx.linkedController();
  s.running = { controller };
  s.forkBtn.textContent = 'Stop';
  renderSubbar(ctx);
  showStatus(ctx, allWarnings.length ? allWarnings[0] : `Running ${specs.length} fork${specs.length > 1 ? 's' : ''}…`);

  const createdIds = [];
  let wasAborted = false;
  let okCount = 0;
  let errCount = 0;
  try {
    await runSequentialForks({
      specs,
      signal: controller.signal,
      stopOnError: !(s.armCompareOpen && specs.length > 1),
      onStartArm: (i, spec) => {
        if (seedIntoEmptyRoot && i === 0) {
          s.weave.nodes[parentId].arm = {
            model: spec.armModelId,
            substrate: s.substrate,
            params: spec.armParams,
            recipe: null,
          };
          createdIds[i] = parentId;
          s.paint();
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
            recipe: null,
          },
          meta: {
            speaker: usedSpeaker || undefined,
          },
          select: i === 0,
        });
        createdIds[i] = child.id;
        s.paint();
      },
      onProgress: (i, prefill) => {
        showStatus(ctx, `Fork ${i + 1}/${specs.length} · prefill ${prefill.processed}/${prefill.total}…`);
      },
      onThinking: (i) => {
        showStatus(ctx, `Fork ${i + 1}/${specs.length} · thinking…`);
      },
      onRetryWait: (i, wait) => {
        showStatus(ctx, `Fork ${i + 1}/${specs.length} · server busy, retrying in ${wait}s…`);
      },
      onToken: (i, _delta, full) => {
        const id = createdIds[i];
        if (!id || !s.weave.nodes[id]) return;
        const spec = specs[i];
        if (spec.isSeedRoll) {
          const parsed = parseTupleRoll(full, spec.opener, { streaming: true });
          if (parsed.ready) setNodeText(s.weave, id, parsed.text);
        } else {
          const prefix = usedSpeaker ? `\n@${usedSpeaker}: ` : '';
          setNodeText(s.weave, id, `${prefix}${full}`);
        }
        s.paint();
      },
      onCompleteArm: (i, { content, thinking, usage, aborted }) => {
        const id = createdIds[i];
        const spec = specs[i];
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
      },
      onErrorArm: (i, err) => {
        errCount += 1;
        showStatus(ctx, `Fork ${i + 1} failed: ${err.message}`, true);
      },
    });
  } finally {
    s.running = null;
    if (usedSpeaker) s.nextSpeaker = '';
    if (ctx.alive) {
      s.forkBtn.textContent = 'Fork';
      s.scheduleSave();
      renderAll(ctx);
      if (wasAborted) {
        showStatus(ctx, 'Stopped — partial text kept.');
      } else if (errCount > 0 && okCount > 0) {
        showStatus(ctx, `Done (${okCount} ok, ${errCount} failed).`, true);
      } else if (errCount === 0) {
        showStatus(ctx, `Done (${okCount} branch${okCount === 1 ? '' : 'es'}).`);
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
  const url = URL.createObjectURL(blob);
  const a = createEl('a', { href: url, download: `${(s.weave.title || 'weave').replace(/[^a-z0-9_-]+/gi, '_')}.loom.json` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function handleGlobalKey(ctx, e) {
  const s = ctx.state;
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    if (!s.running) startFork(ctx, { isSeedRoll: false });
    return;
  }
  if (e.key === 'Escape' && !e.defaultPrevented) {
    if (s.layoutEl?.classList.contains('loom-layout--rail-open')) {
      e.preventDefault();
      s.layoutEl.classList.remove('loom-layout--rail-open');
      s.railToggleBtn?.setAttribute('aria-expanded', 'false');
      return;
    }
    if (s.running) {
      e.preventDefault();
      stopRun(ctx);
      return;
    }
  }
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  if (e.key === '[' || e.key === ']') {
    const siblings = getSiblings(s.weave, s.weave.activeId);
    if (siblings.length <= 1) return;
    const idx = siblings.findIndex((n) => n.id === s.weave.activeId);
    const nextIdx = e.key === '['
      ? (idx - 1 + siblings.length) % siblings.length
      : (idx + 1) % siblings.length;
    s.weave.activeId = siblings[nextIdx].id;
    s.hoverSiblingId = null;
    s.scheduleSave();
    renderAll(ctx);
  }
}

loomPage.mount(document.getElementById('loom-main'));
