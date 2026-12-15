// Presets page -- where a stored preset is edited, renamed, duplicated or
// deleted (plan_dark_mode.md Phase 3b, owner 2026-10-05).
//
// The settings drawer used to do all of this beside the conversation's own
// prompt and samplers, and that mix is what cost a 35k-character prompt on
// 2026-08-28: a write aimed at a preset nobody was looking at. Here the thing
// you edit IS the thing on screen -- the editor opens on the preset's own
// stored text and knobs, and Save writes exactly that card back. The drawer
// keeps Apply (preset -> document), Save as new (document -> a NEW preset)
// and one overwrite it cannot aim: the Save sheet's "Overwrite X", the document
// written back to the preset it is stamped with (preset-bar.js).
//
// Three rules this page keeps (sharp_edges.md "Presets and the system
// prompt"):
//   - a preset is a COPY, never a link: nothing here touches a conversation,
//     and none of them is read. A document started from a preset keeps what it
//     was given
//   - an empty preset prompt makes no claim: such a preset is "settings
//     only", and blanking a stored prompt arms, because the preset stays in
//     the list but stops carrying anything ("my preset disappeared")
//   - a write never lands on a row that moved: Save re-reads the store first
//     and refuses when `updated_at` is not the one the editor opened on
//
// The knob editor is built from PARAM_META and bound to the preset's own
// bag. It deliberately does NOT reuse settings.js's panel: that panel is a
// view of the module-level sampler cache chat uses, so editing
// a preset through it would leak the preset's values into the next document.
// A preset is model-agnostic, so every knob is offered and nothing is judged
// against a model here -- Apply removes what the target model cannot use and
// names it.

import { createApplet } from '../../core/applet.js';
import { api } from '../../js/api.js';
import { createEl, setStatus, armedConfirm, autoGrow, createUnloadGuard, formatBytes, wireDialogLightDismiss } from '../../js/utils.js';
import { PARAM_META } from '../../js/settings.js';
import { registerPageHotkeys } from '../../js/hotkeys.js';
import { filesToSystemMediaBlocks, systemMediaPreviewSrc, MAX_SYSTEM_IMAGES } from '../../js/prompt-section.js';
import { blobToBase64 } from '../../js/image-prep.js';
import {
  extractDataTransferMediaFiles,
  canReadClipboardMedia,
  readClipboardMediaFiles,
  wireElementDropFiles,
} from '../../js/clipboard-media.js';
import {
  PRESET_KIND_LABELS,
  derivePresetKind,
  buildPresetsZip,
  parsePresetInputs,
  planImport,
  serializePresetJson,
  serializePresetMarkdown,
  slugifyPresetName,
} from '../../js/preset-io.js';
import { runPresetAssist, streamAnthropicMessage, toolCapableModels } from '../../js/preset-assist.js';

const KIND_LABELS = PRESET_KIND_LABELS;
const presetKind = derivePresetKind;

const KIND_FILTERS = Object.freeze([
  ['all', 'All'],
  ['base', 'Bases'],
  ['addon', 'Add-ons'],
  ['media', 'Media'],
  ['sampler', 'Knobs'],
  ['recipe', 'Recipes'],
  ['bundle', 'Bundles'],
]);

function parseTagsInput(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? '').split(',')) {
    const t = part.trim().toLowerCase();
    if (!t || seen.has(t)) continue;
    seen.add(t);
    out.push(t);
  }
  return out;
}

function resolveRefLabel(presets, ref) {
  const match = presets.find((p) => p.id === ref)
    ?? presets.find((p) => p.external_key === ref)
    ?? presets.find((p) => p.name === ref);
  return match ? { label: match.name, kind: presetKind(match), missing: false } : { label: ref, kind: null, missing: true };
}

export default createApplet({
  async setup(ctx) {
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));
    const s = ctx.state;
    s.presets = [];
    s.chatModelId = null;
    s.snapshotsByPreset = new Map(); // preset id -> PresetSnapshotInfo[]
    s.loadedMlxModels = [];          // loaded MLX AdminModelResponse rows
    s.cards = new Map();      // preset id -> its card element
    s.openEditors = new Set(); // ids with an editor or rename box open
    s.dirtyEditors = new Map(); // preset id -> () => boolean
    s.filter = { query: '', kind: 'all', namespace: '__all__' };
    s.assistAbort = null;
    s.setUnloadGuard = createUnloadGuard(ctx);

    s.importInput = createEl('input', {
      type: 'file',
      multiple: true,
      accept: '.json,.md,.markdown,.zip,application/json,text/markdown,text/plain,application/zip,application/x-zip-compressed',
      hidden: true,
      'aria-label': 'Import preset files or ZIP archives',
    });
    s.importInput.addEventListener('change', () => {
      const files = [...(s.importInput.files ?? [])];
      s.importInput.value = '';
      if (files.length) handleImportFiles(ctx, files);
    });

    s.assistBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--primary',
      title: 'Use a tool-capable model to draft edits across one or more presets and review diffs before applying',
    }, ['Assist with AI']);
    s.assistBtn.addEventListener('click', () => openAssistDialog(ctx));

    s.newPresetBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      title: 'Create a new base prompt, composable add-on, media pack, or sampler knob profile',
    }, ['New preset']);
    s.newPresetBtn.addEventListener('click', () => toggleNewPresetForm(ctx));

    s.newRecipeBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      title: 'Create a reference-based recipe combining bases, add-ons, media, and sampler knobs',
    }, ['New recipe']);
    s.newRecipeBtn.addEventListener('click', () => toggleNewRecipeForm(ctx));

    s.importBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      title: 'Import one or more presets from JSON, Markdown, or ZIP file(s)',
    }, ['Import']);
    s.importBtn.addEventListener('click', () => s.importInput.click());

    s.exportAllJsonBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      title: 'Export all presets as individual JSON files (ZIP archive when exporting multiple)',
      disabled: true,
    }, ['Export all JSON']);
    s.exportAllJsonBtn.addEventListener('click', () => exportAllJson(ctx));

    s.exportAllMdBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      title: 'Export all presets as individual Markdown files (ZIP archive when exporting multiple)',
      disabled: true,
    }, ['Export all Markdown']);
    s.exportAllMdBtn.addEventListener('click', () => exportAllMarkdown(ctx));

    s.toolbarEl = createEl('div', { class: 'presets__toolbar' }, [
      s.assistBtn,
      s.newPresetBtn,
      s.newRecipeBtn,
      s.importBtn,
      s.exportAllJsonBtn,
      s.exportAllMdBtn,
      s.importInput,
    ]);

    s.newPresetHost = createEl('div', { class: 'presets__new-preset', hidden: true });
    s.newRecipeHost = createEl('div', { class: 'presets__new-recipe', hidden: true });
    s.filterEl = createEl('div', { class: 'presets__filters', hidden: true });
    s.emptyFilterEl = createEl('div', { class: 'empty-state presets__empty-filter', hidden: true }, [
      'No presets match the current filter.',
    ]);

    s.importDialog = buildModalDialog('preset-import-dialog', 'preset-import-title');
    s.assistDialog = buildModalDialog('preset-assist-dialog', 'preset-assist-title');
    s.assistDialog.addEventListener('close', () => {
      s.assistAbort?.abort();
      s.assistAbort = null;
    });
    s.statusEl = createEl('div', { class: 'presets__status', role: 'status' });
    s.listEl = createEl('div', { class: 'presets__list' }, [
      createEl('div', { class: 'empty-state' }, ['Loading presets…']),
    ]);
    ctx.el.append(createEl('div', { class: 'presets' }, [
      createEl('h1', {}, ['Presets']),
      createEl('p', { class: 'presets__lede muted' }, [
        'Manage bases, composable add-ons, media packs, sampler profiles, and recipes here. A conversation '
        + 'keeps a copy on apply, while recipes reference their constituent presets live via /v1/presets/resolve.',
      ]),
      s.toolbarEl,
      s.newPresetHost,
      s.newRecipeHost,
      s.filterEl,
      s.statusEl,
      s.emptyFilterEl,
      s.listEl,
      s.importDialog,
      s.assistDialog,
    ]));

    // Close any open per-card Export menu when clicking elsewhere on the page.
    const closeExportMenus = (event) => {
      for (const menu of ctx.el.querySelectorAll('.preset-export[open]')) {
        if (!menu.contains(event.target)) menu.open = false;
      }
    };
    document.addEventListener('click', closeExportMenus);
    ctx.onTeardown(() => document.removeEventListener('click', closeExportMenus));

    const closeDialogsOnHash = () => {
      if (s.importDialog?.open) s.importDialog.close();
      if (s.assistDialog?.open) s.assistDialog.close();
    };
    window.addEventListener('hashchange', closeDialogsOnHash);
    ctx.onTeardown(() => {
      s.assistAbort?.abort();
      s.assistAbort = null;
      window.removeEventListener('hashchange', closeDialogsOnHash);
    });

    // Another tab or device may have written while this one was away. Cards
    // with an open editor are left alone: their typed text is the user's, and
    // Save's own re-read is what protects the store from it.
    ctx.onResume(() => { if (!s.openEditors.size) load(ctx); });
    registerPageHotkeys(ctx, {
      onEscape: () => {
        const openMenu = ctx.el.querySelector('.preset-export[open]');
        if (openMenu) {
          openMenu.open = false;
          return true;
        }
        if (!s.openEditors.size) return false;
        // Never discard an editor with unsaved changes on bare Escape (FB-34).
        let blockedDirty = false;
        for (const id of s.openEditors) {
          if (s.dirtyEditors.get(id)?.()) {
            blockedDirty = true;
            continue;
          }
          const card = s.cards.get(id);
          const cancelBtn = [...(card?.querySelectorAll('.preset-edit__buttons .btn, .preset-card__rename-row .btn') ?? [])]
            .find((b) => b.textContent === 'Cancel');
          if (cancelBtn) {
            cancelBtn.click();
            return true;
          }
        }
        if (blockedDirty) {
          status(ctx, 'Unsaved edits — click Cancel to discard or Save to keep them.');
          return true;
        }
        return false;
      },
    });
    await load(ctx);
    if (ctx.alive) applyIntent(ctx, ctx.intent);
  },

  activate(ctx, intent) {
    applyIntent(ctx, intent);
  },
});

function applyIntent(ctx, intent) {
  const kind = intent?.createKind;
  if (!kind) return;
  if (kind === 'base' || kind === 'addon' || kind === 'media' || kind === 'sampler') {
    toggleNewPresetForm(ctx, kind, { forceOpen: true });
  } else if (kind === 'recipe') {
    if (ctx.state.newRecipeHost.hidden) toggleNewRecipeForm(ctx);
  }
}

const status = (ctx, text, isError = false) => setStatus(ctx.state.statusEl, text, isError);

function updateToolbar(ctx) {
  const s = ctx.state;
  const empty = !s.presets.length;
  s.exportAllJsonBtn.disabled = empty;
  s.exportAllMdBtn.disabled = empty;
}

async function fetchPresets(ctx) {
  const res = await api.listPresets({ signal: ctx.signal });
  return res.presets ?? [];
}

async function load(ctx) {
  const s = ctx.state;
  try {
    const [presets, snapRes, adminRows, modelRows] = await Promise.all([
      fetchPresets(ctx),
      api.listPresetSnapshots({ signal: ctx.signal }).catch(() => ({ snapshots: [] })),
      ctx.server.getAdminModels({ force: true, signal: ctx.signal }).catch(() => []),
      ctx.server.getModels({ signal: ctx.signal }).catch(() => []),
    ]);
    s.presets = presets;
    s.snapshotsByPreset = new Map();
    for (const snap of (snapRes?.snapshots ?? [])) {
      const list = s.snapshotsByPreset.get(snap.preset_id) ?? [];
      list.push(snap);
      s.snapshotsByPreset.set(snap.preset_id, list);
    }
    s.loadedMlxModels = adminRows.filter((m) => m.loaded && m.provider === 'mlx');
    const chatModels = (modelRows ?? []).filter((m) => !m.engine?.embedding && !m.engine?.audio);
    s.chatModelId = s.loadedMlxModels[0]?.id ?? chatModels[0]?.id ?? null;
  } catch (err) {
    if (ctx.alive) status(ctx, `Could not load presets: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;
  s.cards.clear();
  s.openEditors.clear();
  s.dirtyEditors.clear();
  s.setUnloadGuard(false);
  updateToolbar(ctx);
  renderFilterBar(ctx);
  if (!s.presets.length) {
    s.emptyFilterEl.hidden = true;
    s.listEl.replaceChildren(createEl('div', { class: 'empty-state' }, [
      'No presets yet. Open the settings drawer on a chat and use Save, '
      + 'or use Import above to load JSON, Markdown, or ZIP preset files.',
    ]));
    return;
  }
  s.listEl.replaceChildren(...s.presets.map((p) => buildCard(ctx, p)));
  applyFilter(ctx);
}

function renderFilterBar(ctx) {
  const s = ctx.state;
  if (!s.presets.length) {
    s.filterEl.hidden = true;
    s.filterEl.replaceChildren();
    return;
  }
  s.filterEl.hidden = false;

  const searchInput = createEl('input', {
    type: 'search',
    class: 'input presets__search',
    placeholder: 'Filter by name, key, tag, or prompt…',
    'aria-label': 'Filter presets',
    value: s.filter.query,
  });
  searchInput.addEventListener('input', () => {
    s.filter.query = searchInput.value;
    applyFilter(ctx);
  });

  const namespaces = [...new Set(s.presets.map((p) => p.namespace).filter(Boolean))].sort();
  if (s.filter.namespace !== '__all__' && s.filter.namespace !== '__personal__'
      && !namespaces.includes(s.filter.namespace)) {
    s.filter.namespace = '__all__';
  }
  const nsSelect = createEl('select', {
    class: 'input presets__ns',
    'aria-label': 'Filter by namespace',
  }, [
    createEl('option', { value: '__all__' }, ['All sources']),
    createEl('option', { value: '__personal__' }, ['Personal']),
    ...namespaces.map((ns) => createEl('option', { value: ns }, [ns])),
  ]);
  nsSelect.value = s.filter.namespace;
  nsSelect.addEventListener('change', () => {
    s.filter.namespace = nsSelect.value;
    applyFilter(ctx);
  });

  const kindCounts = new Map();
  for (const p of s.presets) {
    const k = presetKind(p);
    kindCounts.set(k, (kindCounts.get(k) ?? 0) + 1);
  }
  if (s.filter.kind !== 'all' && !(kindCounts.get(s.filter.kind) > 0)) {
    s.filter.kind = 'all';
  }
  const kindRow = createEl('div', {
    class: 'presets__kinds',
    role: 'group',
    'aria-label': 'Filter presets by role',
  });
  const kindBtns = [];
  for (const [k, label] of KIND_FILTERS) {
    if (k !== 'all' && !(kindCounts.get(k) > 0)) continue;
    const btn = createEl('button', {
      type: 'button',
      class: 'preset-kind-pill',
      dataset: { kind: k },
      'aria-pressed': s.filter.kind === k ? 'true' : 'false',
    }, [k === 'all' ? `${label} (${s.presets.length})` : `${label} (${kindCounts.get(k)})`]);
    btn.addEventListener('click', () => {
      s.filter.kind = k;
      for (const [otherK, otherBtn] of kindBtns) {
        otherBtn.setAttribute('aria-pressed', otherK === k ? 'true' : 'false');
      }
      applyFilter(ctx);
    });
    kindBtns.push([k, btn]);
    kindRow.append(btn);
  }

  s.filterEl.replaceChildren(
    createEl('div', { class: 'presets__filter-controls' }, [searchInput, nsSelect]),
    kindRow,
  );
}

function matchesFilter(preset, filter) {
  if (filter.kind !== 'all' && presetKind(preset) !== filter.kind) return false;
  if (filter.namespace === '__personal__' && preset.namespace != null) return false;
  if (filter.namespace !== '__all__' && filter.namespace !== '__personal__'
      && preset.namespace !== filter.namespace) return false;
  const q = filter.query.trim().toLowerCase();
  if (q) {
    const hay = `${preset.name} ${preset.external_key ?? ''} ${(preset.tags ?? []).join(' ')} ${preset.system_prompt ?? ''} ${(preset.composition ?? []).join(' ')}`.toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function applyFilter(ctx) {
  const s = ctx.state;
  let visible = 0;
  for (const p of s.presets) {
    const card = s.cards.get(p.id);
    if (!card) continue;
    const show = matchesFilter(p, s.filter);
    card.hidden = !show;
    if (show) visible += 1;
  }
  s.emptyFilterEl.hidden = !s.presets.length || visible > 0;
}

function buildCompositionEditor(presets, initialRefs, { excludeId = null, onChange = null } = {}) {
  let refs = [...(initialRefs ?? [])];
  const listEl = createEl('div', { class: 'preset-comp__steps' });
  const eligible = presets.filter((p) => p.id !== excludeId);
  const addSelect = createEl('select', {
    class: 'input preset-comp__select',
    'aria-label': 'Choose preset to add to composition',
  }, [
    createEl('option', { value: '' }, ['Choose a base, add-on, media, or knob preset…']),
    ...eligible.map((p) => {
      const refVal = p.external_key || p.id;
      const kind = KIND_LABELS[presetKind(p)] ?? presetKind(p);
      return createEl('option', { value: refVal }, [`[${kind}] ${p.name}`]);
    }),
  ]);
  const addBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['+ Add step']);

  const notify = () => {
    renderSteps();
    onChange?.(refs);
  };

  const renderSteps = () => {
    if (!refs.length) {
      listEl.replaceChildren(createEl('div', { class: 'muted small' }, [
        'No composition steps. Add presets in left-to-right resolution order (e.g. Base → Add-on → Media → Knobs).',
      ]));
      return;
    }
    listEl.replaceChildren(...refs.map((ref, idx) => {
      const info = resolveRefLabel(presets, ref);
      const upBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost', disabled: idx === 0,
        'aria-label': `Move ${info.label} up`, title: 'Move earlier',
      }, ['↑']);
      const downBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost', disabled: idx === refs.length - 1,
        'aria-label': `Move ${info.label} down`, title: 'Move later',
      }, ['↓']);
      const rmBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost',
        'aria-label': `Remove ${info.label}`, title: 'Remove step',
      }, ['×']);
      upBtn.addEventListener('click', () => {
        if (idx === 0) return;
        [refs[idx - 1], refs[idx]] = [refs[idx], refs[idx - 1]];
        notify();
      });
      downBtn.addEventListener('click', () => {
        if (idx >= refs.length - 1) return;
        [refs[idx + 1], refs[idx]] = [refs[idx], refs[idx + 1]];
        notify();
      });
      rmBtn.addEventListener('click', () => {
        refs = refs.filter((_, i) => i !== idx);
        notify();
      });
      return createEl('div', { class: `preset-comp__step${info.missing ? ' preset-comp__step--missing' : ''}` }, [
        createEl('span', { class: 'preset-comp__index muted small' }, [`${idx + 1}.`]),
        info.kind
          ? createEl('span', { class: `preset-card__tag preset-kind--${info.kind}` }, [KIND_LABELS[info.kind] ?? info.kind])
          : createEl('span', { class: 'preset-card__tag preset-comp__missing-tag' }, ['missing']),
        createEl('span', { class: 'preset-comp__label' }, [info.label]),
        createEl('code', { class: 'preset-comp__ref muted small' }, [ref]),
        createEl('div', { class: 'preset-comp__step-btns' }, [upBtn, downBtn, rmBtn]),
      ]);
    }));
  };

  addBtn.addEventListener('click', () => {
    const val = addSelect.value;
    if (!val) return;
    refs = [...refs, val];
    addSelect.value = '';
    notify();
  });

  renderSteps();
  const el = createEl('div', { class: 'preset-comp' }, [
    listEl,
    createEl('div', { class: 'preset-comp__add' }, [addSelect, addBtn]),
  ]);
  return { el, getRefs: () => [...refs] };
}

const NEW_PRESET_ROLES = Object.freeze([
  ['base', 'Base', 'System prompt only (replaces the document prompt)'],
  ['addon', 'Add-on', 'Composable prompt layer (appends or prepends)'],
  ['media', 'Media', 'Reference image(s) only (attaches without replacing the prompt)'],
  ['sampler', 'Knobs', 'Sampler settings only (leaves prompt unchanged)'],
]);

function toggleNewPresetForm(ctx, initialRole = 'addon', { forceOpen = false } = {}) {
  const s = ctx.state;
  if (!s.newPresetHost.hidden && !forceOpen) {
    s.newPresetHost.hidden = true;
    s.newPresetHost.replaceChildren();
    return;
  }
  s.newRecipeHost.hidden = true;
  s.newRecipeHost.replaceChildren();

  let role = NEW_PRESET_ROLES.some(([k]) => k === initialRole) ? initialRole : 'addon';
  let draftMedia = [];

  const previewTag = createEl('span', { class: 'preset-card__tag presets__new-preset-preview' });
  const roleBtns = [];
  const roleGroup = createEl('div', {
    class: 'presets__new-preset-roles',
    role: 'group',
    'aria-label': 'Preset role',
  });

  const nameId = 'new-preset-name';
  const nameInput = createEl('input', {
    id: nameId,
    type: 'text',
    class: 'input',
    placeholder: 'Preset name (required)',
    'aria-label': 'New preset name',
  });
  const extKeyId = 'new-preset-external-key';
  const externalKeyInput = createEl('input', {
    id: extKeyId,
    type: 'text',
    class: 'input',
    placeholder: 'Optional key/namespace, e.g. myns:concise-addon',
    'aria-label': 'Optional external key or namespace',
  });
  const tagsId = 'new-preset-tags';
  const tagsInput = createEl('input', {
    id: tagsId,
    type: 'text',
    class: 'input',
    placeholder: 'Optional tags (comma-separated), e.g. json, contract',
    'aria-label': 'Optional comma-separated tags',
  });

  const promptId = 'new-preset-prompt';
  const promptEl = createEl('textarea', {
    id: promptId,
    class: 'input preset-edit__prompt',
    rows: 5,
    placeholder: 'System prompt text…',
  });
  promptEl.addEventListener('input', () => autoGrow(promptEl, 480));

  const lensModeId = 'new-preset-lens-mode';
  const lensModeSelect = createEl('select', {
    id: lensModeId,
    class: 'input preset-edit__mode-select',
    'aria-label': 'Add-on prompt composition mode',
  }, [
    createEl('option', { value: 'append' }, ['Append']),
    createEl('option', { value: 'prepend' }, ['Prepend']),
  ]);
  lensModeSelect.value = 'append';
  const lensModeRow = createEl('div', { class: 'preset-edit__mode-row' }, [
    createEl('label', { for: lensModeId }, ['Composition mode']),
    lensModeSelect,
    createEl('span', { class: 'muted small' }, ['Where this add-on attaches relative to the base prompt.']),
  ]);

  const mediaInput = createEl('input', {
    type: 'file',
    accept: 'image/*',
    multiple: true,
    hidden: true,
    'aria-label': 'Attach system image to new preset',
  });
  const mediaThumbs = createEl('div', { class: 'sysprompt__thumbs', hidden: true });
  const addMediaBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost sysprompt__add-media',
    title: 'Attach reference image(s) to this preset',
  }, ['+ System image']);
  let pasteMediaBtn = null;

  const paintMedia = () => {
    const atCap = draftMedia.length >= MAX_SYSTEM_IMAGES;
    addMediaBtn.disabled = atCap;
    if (pasteMediaBtn) pasteMediaBtn.disabled = atCap;
    mediaThumbs.hidden = draftMedia.length === 0;
    mediaThumbs.replaceChildren(...draftMedia.map((block, idx) => {
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'sysprompt__thumb-rm',
        'aria-label': `Remove system image ${idx + 1}`,
        title: 'Remove image',
      }, ['×']);
      rmBtn.addEventListener('click', () => {
        draftMedia = draftMedia.filter((_, i) => i !== idx);
        paintMedia();
      });
      return createEl('div', { class: 'sysprompt__thumb' }, [
        createEl('img', { src: systemMediaPreviewSrc(block), alt: `System image ${idx + 1}`, decoding: 'async' }),
        rmBtn,
      ]);
    }));
  };

  const addImageFiles = async (files) => {
    if (!files?.length) return;
    const added = await filesToSystemMediaBlocks(files, {
      existingCount: draftMedia.length,
      onStatus: (text, isError) => status(ctx, text, isError),
    });
    if (!ctx.alive || !added.length) return;
    draftMedia = [...draftMedia, ...added];
    paintMedia();
  };

  if (canReadClipboardMedia()) {
    pasteMediaBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost sysprompt__paste-media',
      title: 'Paste copied image from clipboard into this preset',
    }, ['Paste image']);
    pasteMediaBtn.addEventListener('click', async () => {
      const { files, empty, error } = await readClipboardMediaFiles({ acceptMimes: ['image/'] });
      if (!ctx.alive) return;
      if (error) { status(ctx, error, true); return; }
      if (empty) { status(ctx, 'No image found on the clipboard.', true); return; }
      await addImageFiles(files);
    });
  }
  mediaInput.addEventListener('change', async () => {
    const files = [...(mediaInput.files ?? [])];
    mediaInput.value = '';
    await addImageFiles(files);
  });
  addMediaBtn.addEventListener('click', () => mediaInput.click());

  const promptTextWrap = createEl('div', { class: 'presets__new-preset-section' }, [
    createEl('label', { for: promptId }, ['System prompt']),
    promptEl,
    lensModeRow,
  ]);
  const mediaWrap = createEl('div', { class: 'presets__new-preset-section' }, [
    createEl('div', { class: 'sysprompt__media' }, [
      mediaThumbs,
      createEl('div', { class: 'sysprompt__actions' }, [addMediaBtn, pasteMediaBtn].filter(Boolean)),
      mediaInput,
    ]),
  ]);

  const readers = {};
  const knobRows = Object.entries(PARAM_META).map(([key, meta]) => {
    const id = `new-preset-knob-${key}`;
    const control = knobControl(key, meta, null, id);
    readers[key] = control.read;
    return createEl('div', { class: 'preset-edit__row' }, [
      createEl('label', { for: id }, [meta.label]),
      control.el,
    ]);
  });
  const readParams = () => {
    const out = {};
    for (const [k, read] of Object.entries(readers)) {
      const v = read();
      if (v != null && !(typeof v === 'number' && Number.isNaN(v))) out[k] = v;
    }
    return out;
  };
  const knobsBlock = createEl('div', { class: 'presets__new-preset-section' }, [
    createEl('div', { class: 'preset-edit__knobs' }, knobRows),
  ]);

  const syncRoleView = () => {
    for (const [k, btn] of roleBtns) {
      btn.setAttribute('aria-pressed', k === role ? 'true' : 'false');
    }
    promptTextWrap.hidden = role === 'sampler' || role === 'media';
    lensModeRow.hidden = role !== 'addon';
    mediaWrap.hidden = role === 'sampler';
    knobsBlock.hidden = role !== 'sampler';
    const label = role === 'addon'
      ? `Add-on (${lensModeSelect.value || 'append'})`
      : (KIND_LABELS[role] ?? role);
    previewTag.textContent = `Will save as: ${label}`;
    previewTag.className = `preset-card__tag presets__new-preset-preview preset-kind--${role}`;
  };

  for (const [k, label, title] of NEW_PRESET_ROLES) {
    const btn = createEl('button', {
      type: 'button',
      class: 'preset-kind-pill presets__new-preset-role',
      dataset: { role: k },
      title,
      'aria-pressed': k === role ? 'true' : 'false',
    }, [label]);
    btn.addEventListener('click', () => {
      role = k;
      syncRoleView();
    });
    roleBtns.push([k, btn]);
    roleGroup.append(btn);
  }
  lensModeSelect.addEventListener('change', syncRoleView);

  const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Create preset']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  cancelBtn.addEventListener('click', () => {
    s.newPresetHost.hidden = true;
    s.newPresetHost.replaceChildren();
  });

  createBtn.addEventListener('click', async () => {
    const name = nameInput.value.trim();
    if (!name) {
      status(ctx, 'Give the new preset a name.', true);
      nameInput.focus();
      return;
    }
    const promptText = promptEl.value.trim() || null;
    const params = readParams();
    const hasParams = Object.keys(params).length > 0;
    const externalKey = externalKeyInput.value.trim();
    const tags = parseTagsInput(tagsInput.value);

    if ((role === 'base' || role === 'addon') && !promptText) {
      status(
        ctx,
        draftMedia.length
          ? 'Add a system prompt (or switch role to Media for reference images only).'
          : 'Add a system prompt.',
        true,
      );
      promptEl.focus();
      return;
    }
    if (role === 'media' && !draftMedia.length) {
      status(ctx, 'Attach at least one reference image.', true);
      return;
    }
    if (role === 'sampler' && !hasParams) {
      status(ctx, 'Set at least one sampler knob.', true);
      return;
    }

    const payload = {
      name,
      prompt_mode: role === 'addon' ? (lensModeSelect.value || 'append') : 'replace',
      system_prompt: (role === 'sampler' || role === 'media') ? null : promptText,
      params: role === 'sampler' ? params : {},
    };
    if (role !== 'sampler' && draftMedia.length) {
      payload.system_media = draftMedia;
    }
    if (externalKey) {
      payload.external_key = externalKey;
    }
    if (tags.length) {
      payload.tags = tags;
    }

    createBtn.disabled = true;
    try {
      const created = await api.createPreset(payload);
      if (!ctx.alive) return;
      s.newPresetHost.hidden = true;
      s.newPresetHost.replaceChildren();
      await load(ctx);
      if (!ctx.alive) return;
      status(ctx, `Preset "${created.name}" created.`);
    } catch (err) {
      if (ctx.alive) {
        status(ctx, err.status === 409
          ? `A preset named "${name}" already exists.`
          : `Could not create preset: ${err.message}`, true);
        createBtn.disabled = false;
      }
    }
  });

  const formEl = createEl('div', { class: 'presets__new-preset-form' }, [
    createEl('div', { class: 'presets__new-preset-head' }, [
      createEl('h2', { class: 'presets__new-preset-title' }, ['New preset']),
      previewTag,
    ]),
    roleGroup,
    createEl('div', { class: 'presets__new-preset-fields' }, [nameInput, externalKeyInput, tagsInput]),
    promptTextWrap,
    mediaWrap,
    knobsBlock,
    createEl('div', { class: 'preset-edit__buttons' }, [createBtn, cancelBtn]),
  ]);
  formEl.addEventListener('paste', (e) => {
    if (role === 'sampler') return;
    const files = extractDataTransferMediaFiles(e.clipboardData, { acceptMimes: ['image/'] });
    if (!files.length) return;
    e.preventDefault();
    e.stopPropagation();
    addImageFiles(files);
  });
  wireElementDropFiles(formEl, {
    dragOverClass: 'preset-edit--dragover',
    onFiles: (files) => { if (role !== 'sampler') addImageFiles(files); },
  });

  syncRoleView();
  paintMedia();
  s.newPresetHost.replaceChildren(formEl);
  s.newPresetHost.hidden = false;
  nameInput.focus();
}

function toggleNewRecipeForm(ctx) {
  const s = ctx.state;
  if (!s.newRecipeHost.hidden) {
    s.newRecipeHost.hidden = true;
    s.newRecipeHost.replaceChildren();
    return;
  }
  s.newPresetHost.hidden = true;
  s.newPresetHost.replaceChildren();
  const nameInput = createEl('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Recipe name (e.g. Ideogram Cinema)',
    'aria-label': 'New recipe name',
  });
  const compEditor = buildCompositionEditor(s.presets, []);
  const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Create recipe']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);

  cancelBtn.addEventListener('click', () => {
    s.newRecipeHost.hidden = true;
    s.newRecipeHost.replaceChildren();
  });

  createBtn.addEventListener('click', async () => {
    const name = nameInput.value.trim();
    const refs = compEditor.getRefs();
    if (!name) { status(ctx, 'Give the new recipe a name.', true); nameInput.focus(); return; }
    if (!refs.length) { status(ctx, 'Add at least one preset to the recipe composition.', true); return; }
    createBtn.disabled = true;
    try {
      const created = await api.createPreset({
        name,
        system_prompt: null,
        params: {},
        composition: refs,
      });
      if (!ctx.alive) return;
      s.newRecipeHost.hidden = true;
      s.newRecipeHost.replaceChildren();
      status(ctx, `Recipe "${created.name}" created (${refs.length} step${refs.length === 1 ? '' : 's'}).`);
      await load(ctx);
    } catch (err) {
      if (ctx.alive) {
        status(ctx, `Could not create recipe: ${err.message}`, true);
        createBtn.disabled = false;
      }
    }
  });

  s.newRecipeHost.replaceChildren(
    createEl('h2', { class: 'presets__new-recipe-title' }, ['New composition recipe']),
    nameInput,
    compEditor.el,
    createEl('div', { class: 'preset-edit__buttons' }, [createBtn, cancelBtn]),
  );
  s.newRecipeHost.hidden = false;
  nameInput.focus();
}

// ---------------------------------------------------------------------------
// what a preset holds, in words
// ---------------------------------------------------------------------------

const carriesPrompt = (p) => Boolean(p.system_prompt || p.system_media?.length);

function knobText(key, value) {
  const meta = PARAM_META[key];
  const label = (meta?.label ?? key).toLowerCase();
  if (meta?.type === 'thinking') return `${label} ${value ? 'on' : 'off'}`;
  return `${label} ${value}`;
}

function knobSummary(params) {
  const known = Object.keys(PARAM_META).filter((k) => params?.[k] != null);
  const other = Object.keys(params ?? {}).filter((k) => !(k in PARAM_META) && params[k] != null);
  const parts = [...known, ...other].map((k) => knobText(k, params[k]));
  return parts.length ? parts.join(' · ') : 'No settings pinned: the model\'s own defaults apply.';
}

// ---------------------------------------------------------------------------
// cards
// ---------------------------------------------------------------------------

function replaceCard(ctx, preset) {
  const s = ctx.state;
  const idx = s.presets.findIndex((p) => p.id === preset.id);
  if (idx >= 0) s.presets[idx] = preset;
  // Read the old card BEFORE building: buildCard registers the new one under
  // the same id.
  const old = s.cards.get(preset.id);
  const next = buildCard(ctx, preset);
  old?.replaceWith(next);
  renderFilterBar(ctx);
  applyFilter(ctx);
  return next;
}

function setEditing(ctx, id, on, isDirty = null) {
  const s = ctx.state;
  if (on) {
    s.openEditors.add(id);
    if (isDirty) s.dirtyEditors.set(id, isDirty);
    else s.dirtyEditors.delete(id);
  } else {
    s.openEditors.delete(id);
    s.dirtyEditors.delete(id);
  }
  // Typed edits here have no home until Save, so a reload would lose them.
  s.setUnloadGuard(s.openEditors.size > 0);
}

function buildCard(ctx, preset) {
  const s = ctx.state;
  setEditing(ctx, preset.id, false);

  const kind = presetKind(preset);
  const nameEl = createEl('h2', { class: 'preset-card__name' }, [preset.name]);
  const kindTag = createEl('span', {
    class: `preset-card__tag preset-card__tag--kind preset-kind--${kind}`,
    title: `Server-derived preset role: ${kind}`,
  }, [KIND_LABELS[kind] ?? kind]);
  const tag = (carriesPrompt(preset) || preset.composition?.length) ? null
    : createEl('span', { class: 'preset-card__tag' }, ['settings only']);
  const modeTag = (preset.prompt_mode && preset.prompt_mode !== 'replace')
    ? createEl('span', {
      class: 'preset-card__tag preset-card__tag--mode',
      title: `Prompt composition mode when chained: ${preset.prompt_mode}`,
    }, [preset.prompt_mode])
    : null;
  const keyTag = preset.external_key
    ? createEl('span', {
      class: 'preset-card__tag preset-card__tag--key',
      title: `External sync key: ${preset.external_key}`,
    }, [preset.external_key])
    : null;
  const userTags = (preset.tags ?? []).map((t) => createEl('span', {
    class: 'preset-card__tag preset-card__tag--user',
    title: `Tag: ${t}`,
  }, [`#${t}`]));

  const editBtn = createEl('button', {
    type: 'button', class: 'btn btn--sm', title: 'Edit this preset\'s prompt and settings',
  }, ['Edit']);
  const renameBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Rename']);
  const dupBtn = createEl('button', {
    type: 'button', class: 'btn btn--sm', title: 'Make a copy under a new name',
  }, ['Duplicate']);

  const exportJsonItem = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['JSON (.json)']);
  const exportMdItem = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Markdown (.md)']);
  const exportMenu = createEl('details', { class: 'preset-export' }, [
    createEl('summary', { class: 'btn btn--sm', title: 'Export this preset to JSON or Markdown' }, ['Export']),
    createEl('div', { class: 'preset-export__menu' }, [exportJsonItem, exportMdItem]),
  ]);
  exportJsonItem.addEventListener('click', () => {
    exportMenu.open = false;
    exportSingle(ctx, preset, 'json');
  });
  exportMdItem.addEventListener('click', () => {
    exportMenu.open = false;
    exportSingle(ctx, preset, 'md');
  });

  const delBtn = armedConfirm(
    createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Delete']),
    () => remove(ctx, preset),
    'Delete?',
    null,
    () => preset.id,
  );
  const actions = createEl('div', { class: 'preset-card__actions' }, [
    editBtn, renameBtn, dupBtn, exportMenu, delBtn,
  ]);

  const head = createEl('header', { class: 'preset-card__head' }, [
    createEl('div', { class: 'preset-card__title' }, [nameEl, kindTag, tag, modeTag, keyTag, ...userTags].filter(Boolean)),
    actions,
  ]);
  const body = createEl('div', { class: 'preset-card__body' }, buildReadout(ctx, preset));

  const card = createEl('article', {
    class: 'preset-card', dataset: { id: preset.id, name: preset.name, kind },
    'aria-label': `Preset ${preset.name}`,
  }, [head, body]);
  s.cards.set(preset.id, card);

  editBtn.addEventListener('click', () => {
    delBtn.disarm();
    setEditing(ctx, preset.id, true);
    actions.hidden = true;
    body.replaceChildren(buildEditor(ctx, preset));
  });
  renameBtn.addEventListener('click', () => {
    delBtn.disarm();
    setEditing(ctx, preset.id, true);
    actions.hidden = true;
    head.querySelector('.preset-card__title').replaceChildren(buildRename(ctx, preset));
  });
  dupBtn.addEventListener('click', () => duplicate(ctx, preset));
  return card;
}

function buildReadout(ctx, preset) {
  const s = ctx.state;
  const media = preset.system_media ?? [];
  const comp = preset.composition ?? [];
  const nodes = [];

  if (comp.length) {
    const chips = [];
    comp.forEach((ref, i) => {
      if (i > 0) chips.push(createEl('span', { class: 'preset-card__comp-arrow muted', 'aria-hidden': 'true' }, ['→']));
      const info = resolveRefLabel(s.presets, ref);
      chips.push(createEl('span', {
        class: `preset-card__comp-chip${info.missing ? ' preset-card__comp-chip--missing' : ''}`,
        title: info.missing ? `Missing preset reference: ${ref}` : ref,
      }, [info.missing ? `missing: ${ref}` : info.label]));
    });
    const previewHost = createEl('div', { class: 'preset-resolve-preview', hidden: true });
    const resolveBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      title: s.chatModelId
        ? `Resolve this recipe via /v1/presets/resolve against ${s.chatModelId}`
        : 'Resolve this recipe via /v1/presets/resolve (model-agnostic)',
    }, ['Test resolve']);
    resolveBtn.addEventListener('click', async () => {
      if (!previewHost.hidden) {
        previewHost.hidden = true;
        previewHost.replaceChildren();
        resolveBtn.textContent = 'Test resolve';
        return;
      }
      resolveBtn.disabled = true;
      resolveBtn.textContent = 'Resolving…';
      try {
        const res = await api.resolvePresets({
          presets: [preset.id],
          ...(s.chatModelId ? { model: s.chatModelId } : {}),
          inline_media: false,
        }, { signal: ctx.signal });
        if (!ctx.alive) return;
        const idToName = new Map((res.resolved_presets ?? []).map((rp) => [rp.id, rp.name]));
        const nameOf = (id) => (id === 'caller' ? 'caller' : (idToName.get(id) ?? id));
        const dropped = (res.dropped ?? []).map((d) => `${d.key} (${d.reason})`);
        const shadowed = (res.shadowed ?? []).map((sh) => {
          const winner = sh.by_preset_name ?? nameOf(sh.by_preset_id);
          return sh.channel === 'params' && sh.key
            ? `${sh.key} (${nameOf(sh.preset_id)} → ${winner})`
            : `${nameOf(sh.preset_id)} replaced by ${winner}`;
        });
        const paramSources = Object.entries(res.param_sources ?? {}).map(([k, srcId]) => `${k}←${nameOf(srcId)}`);
        const resolvedTags = res.resolved_tags ?? [];
        const srcCount = (res.resolved_presets ?? []).length;
        const mediaCount = (res.resolved_system_media ?? []).length;
        const placementNote = res.system_media_placement === 'first_user' ? ' (first user turn)' : '';
        const mediaPart = mediaCount
          ? ` · ${mediaCount} system image${mediaCount === 1 ? '' : 's'}${placementNote}`
          : '';
        const targetLabel = res.model ? `Resolved against ${res.model}` : 'Resolved (model-agnostic)';
        const lines = [
          createEl('div', { class: 'muted small' }, [
            `${targetLabel} (${srcCount} source${srcCount === 1 ? '' : 's'}${mediaPart}) · ${knobSummary(res.resolved_params)}`,
          ]),
          resolvedTags.length
            ? createEl('div', { class: 'muted small' }, [`Tags: ${resolvedTags.map((t) => `#${t}`).join(' ')}`])
            : null,
          paramSources.length
            ? createEl('div', { class: 'muted small' }, [`Param sources: ${paramSources.join(', ')}`])
            : null,
          shadowed.length
            ? createEl('div', { class: 'preset-resolve-preview__warn small' }, [`Overrides: ${shadowed.join('; ')}`])
            : null,
          dropped.length
            ? createEl('div', { class: 'preset-resolve-preview__warn small' }, [`Dropped: ${dropped.join(', ')}`])
            : null,
          res.resolved_system_prompt
            ? createEl('div', { class: 'preset-card__prompt' }, [res.resolved_system_prompt])
            : createEl('div', { class: 'preset-card__prompt preset-card__prompt--none' }, ['Resolved system prompt is empty.']),
        ].filter(Boolean);
        previewHost.replaceChildren(...lines);
        previewHost.hidden = false;
        resolveBtn.textContent = 'Hide resolved';
      } catch (err) {
        if (!ctx.alive) return;
        previewHost.replaceChildren(
          createEl('div', { class: 'preset-resolve-preview__error small' }, [`Resolve failed: ${err.message}`]),
        );
        previewHost.hidden = false;
        resolveBtn.textContent = 'Hide resolved';
      } finally {
        if (ctx.alive) resolveBtn.disabled = false;
      }
    });

    nodes.push(createEl('div', { class: 'preset-card__composition' }, [
      createEl('div', { class: 'preset-card__comp-row' }, [
        createEl('span', { class: 'muted small' }, ['Composes:']),
        ...chips,
        resolveBtn,
      ]),
      previewHost,
    ]));
  }

  nodes.push(
    ...[
      (!comp.length || Object.keys(preset.params ?? {}).length > 0)
        ? createEl('div', { class: 'preset-card__knobs muted small' }, [knobSummary(preset.params)])
        : null,
      preset.system_prompt
        ? createEl('div', { class: 'preset-card__prompt' }, [preset.system_prompt])
        : (!media.length && !comp.length
          ? createEl('div', { class: 'preset-card__prompt preset-card__prompt--none' }, [
            'Carries no system prompt. Applying it changes the settings and leaves the prompt as it is.',
          ])
          : null),
      media.length
        ? createEl('div', { class: 'sysprompt__thumbs preset-card__media' }, media.map((b, i) => (
          createEl('div', { class: 'sysprompt__thumb' }, [
            createEl('img', { src: systemMediaPreviewSrc(b), alt: `Preset system image ${i + 1}`, decoding: 'async' }),
          ])
        )))
        : null,
    ].filter(Boolean),
  );
  if (Boolean(preset.system_prompt?.trim())) {
    const s = ctx.state;
    const snaps = s.snapshotsByPreset?.get(preset.id) ?? [];
    const targetModel = s.loadedMlxModels?.[0] ?? null;
    const formatSnap = (sn) => {
      const size = formatBytes(sn.file_bytes);
      if (sn.cartridge) {
        const ratio = Number.isFinite(sn.compression_ratio) ? `${sn.compression_ratio}x, ` : '';
        return `Cartridge · ${sn.model_id}: ${sn.tokens} tok (${ratio}${size})`;
      }
      return `${sn.model_id}: ${sn.tokens} tok (${size})`;
    };
    const summaryText = snaps.length
      ? snaps.map(formatSnap).join(' · ')
      : 'Prefix cache: off';

    const cacheBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm',
      disabled: !targetModel,
    }, [targetModel ? `Cache prefix (${targetModel.id})` : 'Cache prefix (load an MLX model)']);

    const clearBtn = snaps.length
      ? createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear cache'])
      : null;

    cacheBtn.addEventListener('click', async () => {
      if (!targetModel) return;
      cacheBtn.disabled = true;
      if (clearBtn) clearBtn.disabled = true;
      status(ctx, `Caching prefix for "${preset.name}" on ${targetModel.id}…`);
      try {
        const res = await api.savePresetSnapshot(preset.id, { model_id: targetModel.id });
        if (!ctx.alive) return;
        status(ctx, `Cached "${preset.name}" (${res.tokens} tok, ${formatBytes(res.file_bytes)}) for ${res.model_id}.`);
        await load(ctx);
      } catch (err) {
        if (ctx.alive) {
          status(ctx, `Prefix cache failed: ${err.message}`, true);
          cacheBtn.disabled = false;
          if (clearBtn) clearBtn.disabled = false;
        }
      }
    });

    if (clearBtn) {
      clearBtn.addEventListener('click', async () => {
        clearBtn.disabled = true;
        cacheBtn.disabled = true;
        try {
          await api.deletePresetSnapshot(preset.id);
          if (!ctx.alive) return;
          status(ctx, `Cleared cached prefix for "${preset.name}".`);
          await load(ctx);
        } catch (err) {
          if (ctx.alive) {
            status(ctx, `Could not clear prefix cache: ${err.message}`, true);
            clearBtn.disabled = false;
            cacheBtn.disabled = !targetModel;
          }
        }
      });
    }

    nodes.push(createEl('div', { class: 'cfg-actions' }, [
      createEl('span', { class: 'muted small' }, [summaryText]),
      cacheBtn,
      clearBtn,
    ]));
  }
  return nodes;
}

// ---------------------------------------------------------------------------
// edit (prompt + knobs), the one overwrite
// ---------------------------------------------------------------------------

function knobControl(key, meta, value, id) {
  if (meta.type === 'thinking' || meta.type === 'checkbox') {
    const sel = createEl('select', { id, class: 'input' }, [
      createEl('option', { value: '' }, ['not set']),
      createEl('option', { value: 'true' }, ['on']),
      createEl('option', { value: 'false' }, ['off']),
    ]);
    sel.value = value === true ? 'true' : value === false ? 'false' : '';
    return { el: sel, read: () => (sel.value === '' ? null : sel.value === 'true') };
  }
  if (meta.type === 'select') {
    const sel = createEl('select', { id, class: 'input' }, [
      createEl('option', { value: '' }, ['not set']),
      ...meta.options.map((o) => createEl('option', { value: o }, [o])),
    ]);
    sel.value = value ?? '';
    return { el: sel, read: () => sel.value || null };
  }
  if (meta.type === 'number') {
    const input = createEl('input', {
      id, class: 'input', type: 'number', min: meta.min, max: meta.max, step: meta.step,
      placeholder: 'not set', value: value ?? '',
    });
    return { el: input, read: () => (input.value.trim() === '' ? null : Number(input.value)) };
  }
  // depth: the level is a word from one model's own template, so there is no
  // list to offer here. A level the target model lacks is removed on Apply.
  const input = createEl('input', {
    id, class: 'input', type: 'text', placeholder: 'not set', value: value ?? '', maxLength: 32,
  });
  return { el: input, read: () => input.value.trim() || null };
}

function buildEditor(ctx, preset) {
  const openedAt = preset.updated_at;
  const stored = preset.system_prompt || null;
  const storedMode = preset.prompt_mode || 'replace';
  const storedMedia = [...(preset.system_media ?? [])];
  const storedComp = [...(preset.composition ?? [])];
  const storedTags = [...(preset.tags ?? [])];
  let draftMedia = [...storedMedia];
  let mediaDirty = false;
  let compDirty = false;
  const compEditor = buildCompositionEditor(ctx.state.presets, storedComp, {
    excludeId: preset.id,
    onChange: (nextRefs) => {
      compDirty = JSON.stringify(nextRefs) !== JSON.stringify(storedComp);
    },
  });

  const promptId = `preset-prompt-${preset.id}`;
  const prompt = createEl('textarea', {
    id: promptId, class: 'input preset-edit__prompt', rows: 6, value: preset.system_prompt ?? '',
    placeholder: 'No system prompt: this preset would carry settings only.',
  });
  prompt.addEventListener('input', () => autoGrow(prompt, 480));
  queueMicrotask(() => autoGrow(prompt, 480));
  const promptValue = () => prompt.value.trim() || null;

  const modeId = `preset-mode-${preset.id}`;
  const modeHelpId = `preset-mode-help-${preset.id}`;
  const modeSelect = createEl('select', {
    id: modeId,
    name: 'prompt_mode',
    class: 'input preset-edit__mode-select',
    'aria-describedby': modeHelpId,
  }, [
    createEl('option', { value: 'replace' }, ['Replace']),
    createEl('option', { value: 'prepend' }, ['Prepend']),
    createEl('option', { value: 'append' }, ['Append']),
  ]);
  modeSelect.value = storedMode;
  const tagsId = `preset-tags-${preset.id}`;
  const tagsInput = createEl('input', {
    id: tagsId,
    type: 'text',
    class: 'input',
    value: storedTags.join(', '),
    placeholder: 'Optional tags (comma-separated), e.g. json, contract',
    'aria-label': 'Preset tags',
  });
  const tagsValue = () => parseTagsInput(tagsInput.value);

  const modeRow = createEl('div', { class: 'preset-edit__meta' }, [
    createEl('div', { class: 'preset-edit__mode-row' }, [
      createEl('label', { for: modeId }, ['Prompt mode']),
      modeSelect,
      createEl('span', { id: modeHelpId, class: 'muted small' }, [
        'How this prompt combines when chained via /v1/presets/resolve.',
      ]),
    ]),
    createEl('div', { class: 'preset-edit__mode-row' }, [
      createEl('label', { for: tagsId }, ['Tags']),
      tagsInput,
    ]),
    preset.external_key
      ? createEl('div', { class: 'preset-edit__key-row muted small' }, [
        'External key: ',
        createEl('code', { class: 'preset-edit__key' }, [preset.external_key]),
      ])
      : null,
  ].filter(Boolean));

  const mediaInput = createEl('input', {
    type: 'file', accept: 'image/*', multiple: true, hidden: true,
    'aria-label': `Attach system image to ${preset.name}`,
  });
  const mediaThumbs = createEl('div', { class: 'sysprompt__thumbs', hidden: true });
  const addMediaBtn = createEl('button', {
    type: 'button', class: 'btn btn--sm btn--ghost sysprompt__add-media',
    title: 'Attach reference image(s) to this preset',
  }, ['+ System image']);
  let pasteMediaBtn = null;

  const addPresetImageFiles = async (files) => {
    if (!files?.length) return;
    const added = await filesToSystemMediaBlocks(files, {
      existingCount: draftMedia.length,
      onStatus: (text, isError) => status(ctx, text, isError),
    });
    if (!ctx.alive || !added.length) return;
    draftMedia = [...draftMedia, ...added];
    mediaDirty = true;
    paintEditorMedia();
  };

  if (canReadClipboardMedia()) {
    pasteMediaBtn = createEl('button', {
      type: 'button', class: 'btn btn--sm btn--ghost sysprompt__paste-media',
      title: 'Paste copied image from clipboard into this preset',
    }, ['Paste image']);
    pasteMediaBtn.addEventListener('click', async () => {
      const { files, empty, error } = await readClipboardMediaFiles({ acceptMimes: ['image/'] });
      if (!ctx.alive) return;
      if (error) {
        status(ctx, error, true);
        return;
      }
      if (empty) {
        status(ctx, 'No image found on the clipboard.', true);
        return;
      }
      await addPresetImageFiles(files);
    });
  }

  const paintEditorMedia = () => {
    const atCap = draftMedia.length >= MAX_SYSTEM_IMAGES;
    addMediaBtn.disabled = atCap;
    if (pasteMediaBtn) pasteMediaBtn.disabled = atCap;
    mediaThumbs.hidden = draftMedia.length === 0;
    mediaThumbs.replaceChildren(...draftMedia.map((block, idx) => {
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'sysprompt__thumb-rm',
        'aria-label': `Remove system image ${idx + 1}`,
        title: 'Remove image',
      }, ['×']);
      rmBtn.addEventListener('click', () => {
        draftMedia = draftMedia.filter((_, i) => i !== idx);
        mediaDirty = true;
        paintEditorMedia();
      });
      return createEl('div', { class: 'sysprompt__thumb' }, [
        createEl('img', { src: systemMediaPreviewSrc(block), alt: `System image ${idx + 1}`, decoding: 'async' }),
        rmBtn,
      ]);
    }));
  };
  paintEditorMedia();
  mediaInput.addEventListener('change', async () => {
    const files = [...(mediaInput.files ?? [])];
    mediaInput.value = '';
    await addPresetImageFiles(files);
  });
  addMediaBtn.addEventListener('click', () => mediaInput.click());

  const readers = {};
  const touched = new Set();
  const rows = Object.entries(PARAM_META).map(([key, meta]) => {
    const id = `preset-${preset.id}-${key}`;
    const control = knobControl(key, meta, preset.params?.[key] ?? null, id);
    readers[key] = control.read;
    for (const ev of ['input', 'change']) control.el.addEventListener(ev, () => touched.add(key));
    return createEl('div', { class: 'preset-edit__row' }, [
      createEl('label', { for: id }, [meta.label]),
      control.el,
    ]);
  });
  // The bag the editor would store. It STARTS as what the preset stores and
  // changes only for a control the user actually touched, so an editor opened
  // and saved untouched writes the stored bag back by construction: nothing a
  // browser fills in, defaults or restores into a field can pin a setting
  // nobody chose. A PUT replaces `params` whole, so every stored key rides
  // along, including one this page has no control for.
  const paramsValue = () => {
    const out = {};
    for (const [k, v] of Object.entries(preset.params ?? {})) {
      if (v != null) out[k] = v;
    }
    for (const key of touched) {
      const v = readers[key]();
      if (v != null) out[key] = v; else delete out[key];
    }
    return out;
  };

  const saveBtn = armedConfirm(
    createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Save']),
    async () => {
      if (saveBtn.disabled) return;
      saveBtn.disabled = true;
      try {
        await save(ctx, preset, {
          openedAt,
          system_prompt: promptValue(),
          prompt_mode: modeSelect.value || 'replace',
          tags: tagsValue(),
          ...(mediaDirty ? { system_media: draftMedia } : {}),
          ...(compDirty ? { composition: compEditor.getRefs() } : {}),
          params: paramsValue(),
        });
      } finally {
        if (ctx.alive && saveBtn.isConnected) saveBtn.disabled = false;
      }
    },
    'Remove prompt?',
    // The one write here that can cost typed work with nothing on screen to
    // show for it: emptying a prompt the preset stores.
    () => Boolean(stored && !promptValue()),
    () => JSON.stringify([preset.id, promptValue()]),
  );
  prompt.addEventListener('input', () => saveBtn.disarm());
  const isDirty = () => (
    promptValue() !== stored
    || (modeSelect.value || 'replace') !== storedMode
    || JSON.stringify(tagsValue()) !== JSON.stringify(storedTags)
    || mediaDirty
    || compDirty
    || touched.size > 0
  );
  setEditing(ctx, preset.id, true, isDirty);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  // Read the latest preset row from state so a "changed elsewhere" refusal
  // followed by Cancel + Edit again opens on the refreshed row (FB-84).
  cancelBtn.addEventListener('click', () => {
    const latest = ctx.state.presets.find((p) => p.id === preset.id) ?? preset;
    replaceCard(ctx, latest);
  });

  const editorEl = createEl('div', { class: 'preset-edit' }, [
    createEl('label', { for: promptId }, ['System prompt']),
    prompt,
    modeRow,
    createEl('div', { class: 'sysprompt__media' }, [
      mediaThumbs,
      createEl('div', { class: 'sysprompt__actions' }, [addMediaBtn, pasteMediaBtn].filter(Boolean)),
      mediaInput,
    ]),
    createEl('div', { class: 'muted small' }, [
      'Empty means this preset carries no prompt: applying it leaves a prompt as it is.',
    ]),
    createEl('details', { class: 'preset-edit__comp-details', open: storedComp.length > 0 }, [
      createEl('summary', { class: 'preset-edit__comp-summary' }, [
        storedComp.length
          ? `Composition recipe (${storedComp.length} linked preset${storedComp.length === 1 ? '' : 's'})`
          : 'Composition recipe (optional — chain other presets live)',
      ]),
      compEditor.el,
    ]),
    createEl('div', { class: 'preset-edit__knobs' }, rows),
    createEl('div', { class: 'muted small' }, [
      'Every setting is offered here. One a model cannot use is removed when the preset is '
      + 'applied to it, and named.',
    ]),
    createEl('div', { class: 'preset-edit__buttons' }, [saveBtn, cancelBtn]),
  ]);
  editorEl.addEventListener('paste', (e) => {
    const files = extractDataTransferMediaFiles(e.clipboardData, { acceptMimes: ['image/'] });
    if (!files.length) return;
    e.preventDefault();
    e.stopPropagation();
    addPresetImageFiles(files);
  });
  wireElementDropFiles(editorEl, {
    dragOverClass: 'preset-edit--dragover',
    onFiles: (files) => addPresetImageFiles(files),
  });
  return editorEl;
}

async function save(ctx, preset, { openedAt, system_prompt, prompt_mode, tags, system_media, composition, params }) {
  try {
    // Re-read FIRST: the write keeps no history, so it must not land on a row
    // that changed after this editor opened on it.
    const fresh = (await fetchPresets(ctx)).find((p) => p.id === preset.id);
    if (!ctx.alive) return;
    if (!fresh) {
      status(ctx, `"${preset.name}" no longer exists: it was deleted elsewhere. `
        + 'Copy anything you need out of the editor, then Cancel.', true);
      return;
    }
    if (fresh.updated_at !== openedAt) {
      // Refresh our cached row so "Cancel and Edit again" opens on the new
      // updated_at instead of failing with the stale timestamp forever (FB-84).
      const idx = ctx.state.presets.findIndex((p) => p.id === preset.id);
      if (idx >= 0) ctx.state.presets[idx] = fresh;
      status(ctx, `"${preset.name}" changed elsewhere since you opened it. Nothing was saved: `
        + 'copy anything you need out of the editor, then Cancel and Edit again.', true);
      return;
    }
    // No `name`: PUT patches only the fields it is given, and re-sending a
    // cached name would revert a rename made on another device.
    const body = { system_prompt, params, prompt_mode };
    if (tags !== undefined) body.tags = tags;
    if (system_media !== undefined) body.system_media = system_media;
    if (composition !== undefined) body.composition = composition.length ? composition : null;
    const saved = await api.updatePreset(preset.id, body);
    if (!ctx.alive) return;
    replaceCard(ctx, saved);
    status(ctx, `Preset "${saved.name}" saved.`);
  } catch (err) {
    if (ctx.alive) status(ctx, `Preset save failed: ${err.message}`, true);
  }
}

// ---------------------------------------------------------------------------
// rename, duplicate, delete
// ---------------------------------------------------------------------------

function buildRename(ctx, preset) {
  const input = createEl('input', {
    class: 'input preset-card__rename', type: 'text', value: preset.name,
    'aria-label': `New name for ${preset.name}`,
  });
  let saving = false;
  const saveBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Save name']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  const commit = async () => {
    if (saving) return;
    const name = input.value.trim();
    if (!name || name === preset.name) { replaceCard(ctx, preset); return; }
    saving = true;
    saveBtn.disabled = true;
    try {
      const saved = await api.updatePreset(preset.id, { name });
      if (!ctx.alive) return;
      replaceCard(ctx, saved);
      status(ctx, `Renamed to "${saved.name}".`);
    } catch (err) {
      if (!ctx.alive) return;
      // The box stays, with what was typed: a refusal is not a reason to
      // retype the name.
      status(ctx, err.status === 409
        ? `A preset named "${name}" already exists. Pick another name.`
        : `Rename failed: ${err.message}`, true);
    } finally {
      saving = false;
      if (ctx.alive && saveBtn.isConnected) saveBtn.disabled = false;
    }
  };
  saveBtn.addEventListener('click', commit);
  cancelBtn.addEventListener('click', () => replaceCard(ctx, preset));
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') commit();
    // Consumed: the page hotkey would otherwise click the first Cancel on the
    // page, which can be a different card's open editor.
    else if (e.key === 'Escape') { e.preventDefault(); replaceCard(ctx, preset); }
  });
  queueMicrotask(() => { input.focus(); input.select(); });
  return createEl('div', { class: 'preset-card__rename-row' }, [input, saveBtn, cancelBtn]);
}

// "<name> copy", then "<name> copy 2", ... -- the first one not in use.
function copyName(name, taken) {
  const base = `${name} copy`;
  if (!taken.has(base)) return base;
  for (let n = 2; ; n += 1) {
    if (!taken.has(`${base} ${n}`)) return `${base} ${n}`;
  }
}

async function duplicate(ctx, preset) {
  const s = ctx.state;
  try {
    // Named against a fresh list; the server's 409 is the backstop.
    const fresh = await fetchPresets(ctx);
    if (!ctx.alive) return;
    const source = fresh.find((p) => p.id === preset.id) ?? preset;
    const created = await api.createPreset({
      name: copyName(source.name, new Set(fresh.map((p) => p.name))),
      system_prompt: source.system_prompt ?? null,
      prompt_mode: source.prompt_mode ?? 'replace',
      ...(source.system_media?.length ? { system_media: source.system_media } : {}),
      ...(source.composition?.length ? { composition: [...source.composition] } : {}),
      ...(source.tags?.length ? { tags: [...source.tags] } : {}),
      params: { ...(source.params ?? {}) },
    });
    if (!ctx.alive) return;
    s.presets.push(created);
    updateToolbar(ctx);
    const card = buildCard(ctx, created);
    (s.cards.get(preset.id) ?? s.listEl.lastElementChild).after(card);
    renderFilterBar(ctx);
    applyFilter(ctx);
    status(ctx, `Duplicated "${source.name}" as "${created.name}".`);
  } catch (err) {
    if (ctx.alive) status(ctx, `Duplicate failed: ${err.message}`, true);
  }
}

async function remove(ctx, preset) {
  const s = ctx.state;
  try {
    await api.deletePreset(preset.id);
  } catch (err) {
    if (ctx.alive) status(ctx, `Delete failed: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;
  setEditing(ctx, preset.id, false);
  s.presets = s.presets.filter((p) => p.id !== preset.id);
  updateToolbar(ctx);
  s.cards.get(preset.id)?.remove();
  s.cards.delete(preset.id);
  renderFilterBar(ctx);
  applyFilter(ctx);
  // A document stamped with this preset keeps its own prompt and settings and
  // simply reads "No preset" from now on: its stamp resolves to nothing.
  status(ctx, `Deleted "${preset.name}". Anything started from it keeps its own copy.`);
  if (!s.presets.length) load(ctx);
}

// ---------------------------------------------------------------------------
// export (single & bulk, JSON & Markdown)
// ---------------------------------------------------------------------------

function triggerDownload(filename, content, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = createEl('a', { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function hasUnresolvedSystemMedia(preset) {
  return (preset.system_media ?? []).some((b) => b?.source?.type === 'url' && b.source.url);
}

async function resolvePresetForJsonExport(preset) {
  const media = preset.system_media ?? [];
  if (!media.length) return preset;
  const resolved = [];
  for (const block of media) {
    const src = block?.source;
    if (src?.type === 'base64' && src.data) {
      resolved.push(block);
    } else if (src?.type === 'url' && src.url) {
      const resp = await fetch(src.url);
      if (!resp.ok) throw new Error(`could not fetch system image (${resp.status})`);
      const blob = await resp.blob();
      const data = await blobToBase64(blob);
      resolved.push({
        type: 'image',
        source: {
          type: 'base64',
          media_type: src.media_type || blob.type || 'image/jpeg',
          data,
        },
      });
    }
  }
  return { ...preset, system_media: resolved };
}

function exportSingle(ctx, preset, format) {
  const slug = slugifyPresetName(preset.name);
  if (format === 'md') {
    const note = preset.system_media?.length
      ? ' (system images require JSON export).'
      : '.';
    triggerDownload(`${slug}.md`, serializePresetMarkdown(preset), 'text/markdown;charset=utf-8');
    status(ctx, `Exported "${preset.name}" as ${slug}.md${note}`);
    return;
  }
  const emit = (portable) => {
    triggerDownload(`${slug}.json`, serializePresetJson(portable), 'application/json;charset=utf-8');
    status(ctx, `Exported "${preset.name}" as ${slug}.json.`);
  };
  if (!hasUnresolvedSystemMedia(preset)) {
    try { emit(preset); } catch (err) { status(ctx, `Export failed: ${err.message}`, true); }
    return;
  }
  resolvePresetForJsonExport(preset)
    .then(emit)
    .catch((err) => status(ctx, `Export failed: ${err.message}`, true));
}

function exportAllJson(ctx) {
  const presets = ctx.state.presets;
  if (!presets.length) return;
  if (presets.length === 1) {
    exportSingle(ctx, presets[0], 'json');
    return;
  }
  const emit = (portable) => {
    const zipBytes = buildPresetsZip(portable, 'json');
    triggerDownload('heylook-presets-json.zip', new Blob([zipBytes], { type: 'application/zip' }), 'application/zip');
    status(ctx, `Exported ${presets.length} JSON files in heylook-presets-json.zip.`);
  };
  if (!presets.some(hasUnresolvedSystemMedia)) {
    try { emit(presets); } catch (err) { status(ctx, `Export failed: ${err.message}`, true); }
    return;
  }
  Promise.all(presets.map(resolvePresetForJsonExport))
    .then(emit)
    .catch((err) => status(ctx, `Export failed: ${err.message}`, true));
}

function exportAllMarkdown(ctx) {
  const presets = ctx.state.presets;
  if (!presets.length) return;
  if (presets.length === 1) {
    exportSingle(ctx, presets[0], 'md');
    return;
  }
  try {
    const zipBytes = buildPresetsZip(presets, 'md');
    triggerDownload('heylook-presets-markdown.zip', new Blob([zipBytes], { type: 'application/zip' }), 'application/zip');
    status(ctx, `Exported ${presets.length} Markdown files in heylook-presets-markdown.zip.`);
  } catch (err) {
    status(ctx, `Export failed: ${err.message}`, true);
  }
}

// ---------------------------------------------------------------------------
// shared modal dialog + AI preset assistant + import review modal
// ---------------------------------------------------------------------------

function buildModalDialog(className, labelledBy) {
  const dialog = createEl('dialog', {
    class: className,
    closedby: 'any',
    'aria-labelledby': labelledBy,
  });
  wireDialogLightDismiss(dialog);
  return dialog;
}

async function openAssistDialog(ctx) {
  const s = ctx.state;
  const dialog = s.assistDialog;
  const close = () => {
    s.assistAbort?.abort();
    s.assistAbort = null;
    if (dialog.open) dialog.close();
  };

  let models = [];
  let freshPresets = s.presets;
  try {
    const [modelRows, pRes] = await Promise.all([
      ctx.server.getModels({ signal: ctx.signal }),
      fetchPresets(ctx),
    ]);
    if (!ctx.alive) return;
    models = toolCapableModels(modelRows);
    freshPresets = pRes;
  } catch (err) {
    if (ctx.alive) status(ctx, `Could not open preset assistant: ${err.message}`, true);
    return;
  }

  const closeBtn = createEl('button', {
    type: 'button', class: 'btn btn--ghost btn--sm', 'aria-label': 'Close preset assistant',
  }, ['Close']);
  closeBtn.addEventListener('click', close);

  const head = createEl('header', { class: 'preset-import__head' }, [
    createEl('h2', { id: 'preset-assist-title' }, ['Assist with AI']),
    closeBtn,
  ]);

  const modelSelectId = 'preset-assist-model';
  const modelSelect = createEl('select', { id: modelSelectId, class: 'input' },
    models.length
      ? models.map((m) => createEl('option', { value: m.id }, [
        m.supportsTools ? m.id : `${m.id} (no tool support detected)`,
      ]))
      : [createEl('option', { value: '' }, ['No generative models available'])],
  );
  const modelHint = createEl('div', { class: 'muted small' });
  const syncModelHint = () => {
    const chosen = models.find((m) => m.id === modelSelect.value);
    if (!chosen) {
      modelHint.textContent = 'Load or configure a tool-capable model first.';
    } else if (!chosen.supportsTools) {
      modelHint.textContent = 'This model\'s chat template did not advertise tool calling; /v1/messages may refuse it.';
    } else {
      modelHint.textContent = 'Uses /v1/messages tool calling. Nothing is saved until you review and confirm the diff.';
    }
  };
  modelSelect.addEventListener('change', syncModelHint);
  syncModelHint();

  const selectedNames = new Set();
  const checkboxes = freshPresets.map((p) => {
    const cb = createEl('input', { type: 'checkbox', value: p.name });
    cb.addEventListener('change', () => {
      if (cb.checked) selectedNames.add(p.name);
      else selectedNames.delete(p.name);
      syncTargetCount();
    });
    return { cb, label: createEl('label', { class: 'preset-assist__target' }, [cb, createEl('span', {}, [p.name])]) };
  });

  const targetCountEl = createEl('span', { class: 'muted small' });
  const syncTargetCount = () => {
    if (!freshPresets.length) {
      targetCountEl.textContent = 'No saved presets yet (the assistant can still propose new ones).';
    } else if (!selectedNames.size) {
      targetCountEl.textContent = `All ${freshPresets.length} presets visible to the model (check specific ones to narrow scope).`;
    } else {
      targetCountEl.textContent = `${selectedNames.size} of ${freshPresets.length} selected.`;
    }
  };
  syncTargetCount();

  const selectAllBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Select all']);
  selectAllBtn.addEventListener('click', () => {
    for (const { cb } of checkboxes) { cb.checked = true; selectedNames.add(cb.value); }
    syncTargetCount();
  });
  const clearSelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear']);
  clearSelBtn.addEventListener('click', () => {
    for (const { cb } of checkboxes) cb.checked = false;
    selectedNames.clear();
    syncTargetCount();
  });

  const instructionId = 'preset-assist-instruction';
  const instructionEl = createEl('textarea', {
    id: instructionId,
    class: 'input preset-assist__instruction',
    rows: 5,
    placeholder: 'Describe the wording or settings change — e.g. "Weave this paragraph into each selected preset\'s system prompt naturally, matching its formatting and casing:\n\n..."',
  });
  instructionEl.addEventListener('input', () => autoGrow(instructionEl, 320));

  const progressEl = createEl('div', { class: 'preset-assist__progress small muted', role: 'status', 'aria-live': 'polite' });

  const runBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--primary',
    disabled: !models.length,
  }, ['Draft edits']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  cancelBtn.addEventListener('click', close);

  runBtn.addEventListener('click', async () => {
    const instruction = instructionEl.value.trim();
    if (!instruction) {
      progressEl.textContent = 'Enter an instruction first.';
      instructionEl.focus();
      return;
    }
    const model = modelSelect.value;
    if (!model) {
      progressEl.textContent = 'Choose a model first.';
      return;
    }

    s.assistAbort?.abort();
    const ac = ctx.linkedController();
    s.assistAbort = ac;
    runBtn.disabled = true;
    modelSelect.disabled = true;
    instructionEl.disabled = true;
    runBtn.textContent = 'Working…';
    progressEl.textContent = 'Contacting model…';

    try {
      const result = await runPresetAssist({
        streamMessage: (body, opts) => streamAnthropicMessage(body, opts),
        model,
        instruction,
        presets: freshPresets,
        targetNames: [...selectedNames],
        signal: ac.signal,
        onProgress: (ev) => {
          if (!ctx.alive) return;
          const stagedNote = ev.stagedCount ? ` (${ev.stagedCount} staged)` : '';
          if (ev.phase === 'thinking') {
            progressEl.textContent = `Turn ${ev.turn}: waiting for model${stagedNote}…`;
          } else if (ev.phase === 'stream') {
            if (ev.deltaKind === 'thinking') {
              progressEl.textContent = `Turn ${ev.turn}: thinking (${ev.chars} chars)${stagedNote}…`;
            } else if (ev.deltaKind === 'tool_start' || ev.deltaKind === 'tool_json') {
              progressEl.textContent = `Turn ${ev.turn}: drafting ${ev.toolName || 'tool'}${ev.chars ? ` (${ev.chars} chars)` : ''}${stagedNote}…`;
            } else if (ev.deltaKind === 'text') {
              progressEl.textContent = `Turn ${ev.turn}: writing summary (${ev.chars} chars)${stagedNote}…`;
            }
          } else if (ev.phase === 'tool') {
            progressEl.textContent = `Turn ${ev.turn}: ${ev.summary} (${ev.stagedCount} staged)…`;
          }
        },
      });
      if (!ctx.alive) return;
      s.assistAbort = null;
      if (!result.proposals.length) {
        progressEl.textContent = result.assistantText
          ? `Model made no preset edits: ${result.assistantText}`
          : 'Model finished without proposing any preset changes.';
        runBtn.disabled = false;
        modelSelect.disabled = false;
        instructionEl.disabled = false;
        runBtn.textContent = 'Draft edits';
        return;
      }
      if (dialog.open) dialog.close();
      const latestPresets = await fetchPresets(ctx).catch(() => freshPresets);
      if (!ctx.alive) return;
      const plan = planImport(result.proposals, latestPresets);
      openImportDialog(ctx, plan, { source: 'assist', assistantText: result.assistantText });
    } catch (err) {
      if (!ctx.alive) return;
      s.assistAbort = null;
      progressEl.textContent = err?.name === 'AbortError'
        ? 'Cancelled.'
        : `Assistant failed: ${err.message}`;
      runBtn.disabled = false;
      modelSelect.disabled = false;
      instructionEl.disabled = false;
      runBtn.textContent = 'Draft edits';
    }
  });

  const bodyChildren = [
    createEl('div', { class: 'preset-assist__field' }, [
      createEl('label', { for: modelSelectId }, ['Model']),
      modelSelect,
      modelHint,
    ]),
  ];
  if (checkboxes.length) {
    bodyChildren.push(createEl('div', { class: 'preset-assist__field' }, [
      createEl('div', { class: 'preset-assist__target-head' }, [
        createEl('span', { class: 'preset-diff__label small' }, ['Target presets (optional)']),
        createEl('div', { class: 'preset-assist__target-btns' }, [selectAllBtn, clearSelBtn]),
      ]),
      createEl('div', { class: 'preset-assist__targets' }, checkboxes.map((c) => c.label)),
      targetCountEl,
    ]));
  }
  bodyChildren.push(
    createEl('div', { class: 'preset-assist__field' }, [
      createEl('label', { for: instructionId }, ['Instruction']),
      instructionEl,
    ]),
    progressEl,
  );

  const box = createEl('div', { class: 'preset-import__box' }, [
    head,
    createEl('div', { class: 'preset-import__body' }, bodyChildren),
    createEl('footer', { class: 'preset-import__foot' }, [runBtn, cancelBtn]),
  ]);
  dialog.replaceChildren(box);
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', '');
  queueMicrotask(() => instructionEl.focus());
}

function formatParamVal(val) {
  return typeof val === 'string' ? val : JSON.stringify(val);
}

function buildDiffBlock(item) {
  const children = [
    createEl('div', { class: 'preset-diff__head' }, [
      createEl('strong', {}, [item.incoming.name]),
      createEl('span', { class: 'preset-card__tag' }, [item.changed ? 'changed' : 'unchanged']),
    ]),
  ];

  if (!item.changed) {
    children.push(createEl('div', { class: 'muted small' }, ['No differences from the stored preset.']));
    return createEl('section', { class: 'preset-diff' }, children);
  }

  if (item.promptModeChanged) {
    const oldMode = item.existing?.prompt_mode || 'replace';
    const newMode = item.incoming.prompt_mode || 'replace';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Prompt mode']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldMode}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newMode}`]),
      ]),
    );
  }

  if (item.paramDiffs.length) {
    const rows = item.paramDiffs.map((d) => {
      if (d.kind === 'added') {
        return createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${d.key}: ${formatParamVal(d.after)}`,
        ]);
      }
      if (d.kind === 'removed') {
        return createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${d.key}: ${formatParamVal(d.before)}`,
        ]);
      }
      return createEl('div', { class: 'preset-diff__pair' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${d.key}: ${formatParamVal(d.before)}`,
        ]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${d.key}: ${formatParamVal(d.after)}`,
        ]),
      ]);
    });
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Settings']),
      createEl('div', { class: 'preset-diff__code' }, rows),
    );
  }

  if (item.promptChanged) {
    const label = !item.existing.system_prompt
      ? 'System prompt (added)'
      : !item.incoming.system_prompt
        ? 'System prompt (removed — becomes settings only)'
        : 'System prompt';
    const lines = item.promptDiff.map((line) => {
      const prefix = line.type === 'add' ? '+ ' : line.type === 'del' ? '- ' : line.type === 'hunk' ? '' : '  ';
      const cls = line.type === 'add'
        ? 'preset-diff__line preset-diff__line--add'
        : line.type === 'del'
          ? 'preset-diff__line preset-diff__line--del'
          : line.type === 'hunk'
            ? 'preset-diff__line preset-diff__line--hunk'
            : 'preset-diff__line';
      return createEl('div', { class: cls }, [`${prefix}${line.text}`]);
    });
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, [label]),
      createEl('div', { class: 'preset-diff__code' }, lines),
    );
  }

  if (item.mediaChanged) {
    const oldN = item.existing?.system_media?.length ?? 0;
    const newN = item.incoming.system_media?.length ?? 0;
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['System media']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${oldN} image${oldN === 1 ? '' : 's'}`,
        ]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${newN} image${newN === 1 ? '' : 's'}`,
        ]),
      ]),
    );
  }

  if (item.compositionChanged) {
    const oldComp = (item.existing?.composition ?? []).join(' → ') || '(none)';
    const newComp = (item.incoming.composition ?? []).join(' → ') || '(none)';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Composition']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldComp}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newComp}`]),
      ]),
    );
  }

  if (item.tagsChanged) {
    const oldTags = (item.existing?.tags ?? []).map((t) => `#${t}`).join(' ') || '(none)';
    const newTags = (item.incoming.tags ?? []).map((t) => `#${t}`).join(' ') || '(none)';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Tags']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldTags}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newTags}`]),
      ]),
    );
  }

  return createEl('section', { class: 'preset-diff' }, children);
}

async function handleImportFiles(ctx, files) {
  let incoming;
  try {
    incoming = await parsePresetInputs(files);
  } catch (err) {
    if (ctx.alive) status(ctx, `Import failed: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;

  let fresh;
  try {
    fresh = await fetchPresets(ctx);
  } catch (err) {
    if (ctx.alive) status(ctx, `Could not check existing presets: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;

  const plan = planImport(incoming, fresh);
  openImportDialog(ctx, plan);
}

function openImportDialog(ctx, plan, { source = 'import', assistantText = '' } = {}) {
  const dialog = ctx.state.importDialog;
  const close = () => { if (dialog.open) dialog.close(); };
  const isAssist = source === 'assist';

  const single = plan.items.length === 1;
  const titleText = isAssist
    ? (single ? 'Review proposed preset edit' : `Review ${plan.items.length} proposed preset edits`)
    : (single
      ? (plan.items[0].existing ? 'Preset already exists' : 'Import preset')
      : `Import ${plan.items.length} presets`);

  const closeBtn = createEl('button', {
    type: 'button', class: 'btn btn--ghost btn--sm', 'aria-label': 'Close import dialog',
  }, ['Close']);
  closeBtn.addEventListener('click', close);

  const head = createEl('header', { class: 'preset-import__head' }, [
    createEl('h2', { id: 'preset-import-title' }, [titleText]),
    closeBtn,
  ]);

  const bodyChildren = [];
  if (isAssist && assistantText) {
    bodyChildren.push(createEl('p', { class: 'preset-import__note muted small' }, [assistantText]));
  }
  const footerBtns = [];
  let diffsWrap = null;

  const removesAnyPrompt = plan.existingItems.some(
    (it) => it.changed && Boolean(it.existing?.system_prompt) && !it.incoming.system_prompt,
  );

  const runApply = async (includeExisting, triggerBtn) => {
    for (const b of footerBtns) b.disabled = true;
    const prevLabel = triggerBtn.textContent;
    triggerBtn.textContent = isAssist ? 'Applying…' : 'Importing…';
    const result = await applyImportPlan(ctx, plan, { includeExisting, label: isAssist ? 'Apply' : 'Import' });
    if (!ctx.alive) return;
    close();
    reconcileAppliedPresets(ctx, result.createdPresets, result.updatedPresets);
    if (result.errors.length) {
      status(ctx, `${result.summary} Failed: ${result.errors.join('; ')}`, true);
    } else {
      status(ctx, result.summary);
    }
    triggerBtn.textContent = prevLabel;
  };

  if (single) {
    const item = plan.items[0];
    if (!item.existing) {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note' }, [
          `New preset "${item.incoming.name}".`,
        ]),
        createEl('div', { class: 'preset-card__knobs muted small' }, [knobSummary(item.incoming.params)]),
        item.incoming.system_prompt
          ? createEl('div', { class: 'preset-card__prompt' }, [item.incoming.system_prompt])
          : createEl('div', { class: 'preset-card__prompt preset-card__prompt--none' }, [
            'Carries no system prompt (settings only).',
          ]),
      );
      const importBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
        isAssist ? 'Create preset' : 'Import preset',
      ]);
      importBtn.addEventListener('click', () => runApply(true, importBtn));
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(importBtn, cancelBtn);
    } else {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note' }, [
          item.changed
            ? `"${item.incoming.name}" already exists. Review the before/after diff below before overwriting.`
            : `"${item.incoming.name}" already exists and has no differences.`,
        ]),
        buildDiffBlock(item),
      );
      if (item.changed) {
        const overwriteBtn = armedConfirm(
          createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
            isAssist ? 'Apply change' : 'Overwrite preset',
          ]),
          () => runApply(true, overwriteBtn),
          'Remove prompt?',
          // Arm before overwriting a stored prompt with null (FB-86).
          () => removesAnyPrompt,
          () => item.existing.id,
        );
        const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
        cancelBtn.addEventListener('click', close);
        footerBtns.push(overwriteBtn, cancelBtn);
      } else {
        const okBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Close']);
        okBtn.addEventListener('click', close);
        footerBtns.push(okBtn);
      }
    }
  } else {
    // Bulk import / assist: list New vs Already exist with per-preset selection
    // checkboxes so individual proposals can be kept or skipped before applying.
    const checkedNames = new Set(
      plan.items
        .filter((it) => !it.existing || it.changed)
        .map((it) => it.incoming.name),
    );
    const makeSelectableItem = (it, badgeEl) => {
      const actionable = !it.existing || it.changed;
      const cb = createEl('input', {
        type: 'checkbox',
        checked: actionable,
        disabled: !actionable,
        'aria-label': `Include ${it.incoming.name}`,
      });
      cb.addEventListener('change', () => {
        if (cb.checked) checkedNames.add(it.incoming.name);
        else checkedNames.delete(it.incoming.name);
        syncBulkButtons();
      });
      const left = createEl('label', { class: 'preset-import__check' }, [
        cb,
        createEl('span', {}, [it.incoming.name]),
      ]);
      return createEl('li', {}, [left, badgeEl]);
    };

    const selectedPlan = () => {
      const items = plan.items.filter((it) => checkedNames.has(it.incoming.name));
      return {
        items,
        newItems: items.filter((i) => !i.existing),
        existingItems: items.filter((i) => i.existing),
        changedExistingItems: items.filter((i) => i.existing && i.changed),
        unchangedExistingItems: items.filter((i) => i.existing && !i.changed),
      };
    };

    const runSelectedApply = async (includeExisting, triggerBtn) => {
      const subPlan = selectedPlan();
      for (const b of footerBtns) b.disabled = true;
      const prevLabel = triggerBtn.textContent;
      triggerBtn.textContent = isAssist ? 'Applying…' : 'Importing…';
      const result = await applyImportPlan(ctx, subPlan, { includeExisting, label: isAssist ? 'Apply' : 'Import' });
      if (!ctx.alive) return;
      close();
      reconcileAppliedPresets(ctx, result.createdPresets, result.updatedPresets);
      if (result.errors.length) {
        status(ctx, `${result.summary} Failed: ${result.errors.join('; ')}`, true);
      } else {
        status(ctx, result.summary);
      }
      triggerBtn.textContent = prevLabel;
    };

    if (plan.newItems.length) {
      bodyChildren.push(
        createEl('div', { class: 'preset-import__group' }, [
          createEl('div', { class: 'preset-import__group-title' }, [`New (${plan.newItems.length})`]),
          createEl('ul', { class: 'preset-import__list' }, plan.newItems.map((it) =>
            makeSelectableItem(it, createEl('span', { class: 'preset-card__tag preset-import__badge--new' }, ['new'])))),
        ]),
      );
    }
    if (plan.existingItems.length) {
      bodyChildren.push(
        createEl('div', { class: 'preset-import__group' }, [
          createEl('div', { class: 'preset-import__group-title' }, [`Already exist (${plan.existingItems.length})`]),
          createEl('ul', { class: 'preset-import__list' }, plan.existingItems.map((it) =>
            makeSelectableItem(it, createEl('span', { class: 'preset-card__tag' }, [it.changed ? 'exists · changed' : 'exists · unchanged'])))),
        ]),
      );
    }

    let applyPrimaryBtn = null;
    let newOnlyBtn = null;
    const syncBulkButtons = () => {
      const sub = selectedPlan();
      const nAll = sub.items.length;
      if (applyPrimaryBtn) {
        applyPrimaryBtn.disabled = nAll === 0;
        applyPrimaryBtn.disarm?.();
        if (plan.existingItems.length) {
          applyPrimaryBtn.textContent = isAssist
            ? `Apply selected (${nAll})`
            : (nAll === plan.items.length ? 'Import and apply' : `Import selected (${nAll})`);
        } else {
          applyPrimaryBtn.textContent = `${isAssist ? 'Create' : 'Import'} ${nAll} preset${nAll === 1 ? '' : 's'}`;
        }
      }
      if (newOnlyBtn) {
        newOnlyBtn.disabled = sub.newItems.length === 0;
      }
    };

    if (plan.existingItems.length) {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note muted small' }, [
          'Uncheck any preset you want to skip, inspect all diffs below, or apply now.',
        ]),
      );
      diffsWrap = createEl('div', { class: 'preset-import__diffs', hidden: !isAssist },
        plan.existingItems.map((it) => buildDiffBlock(it)));
      bodyChildren.push(diffsWrap);

      const toggleDiffsBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm', 'aria-expanded': String(isAssist),
      }, [isAssist ? 'Hide combined diffs' : 'View combined diffs']);
      toggleDiffsBtn.addEventListener('click', () => {
        const show = diffsWrap.hidden;
        diffsWrap.hidden = !show;
        toggleDiffsBtn.setAttribute('aria-expanded', String(show));
        toggleDiffsBtn.textContent = show ? 'Hide combined diffs' : 'View combined diffs';
      });

      applyPrimaryBtn = armedConfirm(
        createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
          isAssist ? `Apply selected (${checkedNames.size})` : 'Import and apply',
        ]),
        () => runSelectedApply(true, applyPrimaryBtn),
        'Remove stored prompt(s)?',
        () => selectedPlan().changedExistingItems.some(
          (it) => Boolean(it.existing?.system_prompt) && !it.incoming.system_prompt,
        ),
        () => [...checkedNames].sort().join(','),
      );

      footerBtns.push(toggleDiffsBtn, applyPrimaryBtn);
      if (plan.newItems.length) {
        newOnlyBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Import new only']);
        newOnlyBtn.addEventListener('click', () => runSelectedApply(false, newOnlyBtn));
        footerBtns.push(newOnlyBtn);
      }
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(cancelBtn);
    } else {
      applyPrimaryBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
        `${isAssist ? 'Create' : 'Import'} ${plan.newItems.length} presets`,
      ]);
      applyPrimaryBtn.addEventListener('click', () => runSelectedApply(true, applyPrimaryBtn));
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(applyPrimaryBtn, cancelBtn);
    }
    syncBulkButtons();
  }

  const box = createEl('div', { class: 'preset-import__box' }, [
    head,
    createEl('div', { class: 'preset-import__body' }, bodyChildren),
    createEl('footer', { class: 'preset-import__foot' }, footerBtns),
  ]);
  dialog.replaceChildren(box);
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', '');
}

// Update only the cards affected by an import/assist so open editors on
// unrelated cards keep their typed drafts (FB-85).
function reconcileAppliedPresets(ctx, createdPresets, updatedPresets) {
  const s = ctx.state;
  if (!createdPresets.length && !updatedPresets.length) return;
  if (s.listEl.querySelector('.empty-state')) s.listEl.replaceChildren();
  for (const saved of updatedPresets) {
    if (s.cards.has(saved.id)) replaceCard(ctx, saved);
    else {
      s.presets.push(saved);
      s.listEl.append(buildCard(ctx, saved));
    }
  }
  for (const created of createdPresets) {
    s.presets.push(created);
    s.listEl.append(buildCard(ctx, created));
  }
  updateToolbar(ctx);
  renderFilterBar(ctx);
  applyFilter(ctx);
}

async function applyImportPlan(ctx, plan, { includeExisting, label = 'Import' }) {
  let created = 0;
  let updated = 0;
  let unchanged = 0;
  let skipped = 0;
  const errors = [];
  const createdPresets = [];
  const updatedPresets = [];

  // Re-read before overwriting existing rows so a preset edited elsewhere
  // while the dialog was open is never clobbered silently (FB-86).
  let freshById = null;
  if (includeExisting && plan.changedExistingItems.length) {
    try {
      const fresh = await fetchPresets(ctx);
      freshById = new Map(fresh.map((p) => [p.id, p]));
    } catch {
      freshById = null;
    }
  }

  for (const item of plan.items) {
    if (!ctx.alive) break;
    try {
      if (!item.existing) {
        const createdRow = await api.createPreset({
          name: item.incoming.name,
          system_prompt: item.incoming.system_prompt,
          params: item.incoming.params,
          ...(item.incoming.prompt_mode
            ? { prompt_mode: item.incoming.prompt_mode }
            : {}),
          ...(item.incoming.external_key
            ? { external_key: item.incoming.external_key }
            : {}),
          ...(item.incoming.system_media !== undefined
            ? { system_media: item.incoming.system_media }
            : {}),
          ...(item.incoming.composition !== undefined
            ? { composition: item.incoming.composition }
            : {}),
          ...(item.incoming.tags?.length
            ? { tags: item.incoming.tags }
            : {}),
        });
        createdPresets.push(createdRow);
        created += 1;
      } else if (!includeExisting) {
        skipped += 1;
      } else if (!item.changed) {
        unchanged += 1;
      } else {
        if (freshById) {
          const current = freshById.get(item.existing.id);
          if (!current) {
            errors.push(`${item.incoming.name}: deleted elsewhere while reviewing`);
            continue;
          }
          if (current.updated_at !== item.existing.updated_at) {
            errors.push(`${item.incoming.name}: changed elsewhere while reviewing`);
            continue;
          }
        }
        const savedRow = await api.updatePreset(item.existing.id, {
          system_prompt: item.incoming.system_prompt,
          params: item.incoming.params,
          ...(item.incoming.prompt_mode !== undefined
            ? { prompt_mode: item.incoming.prompt_mode }
            : {}),
          ...(item.incoming.system_media !== undefined
            ? { system_media: item.incoming.system_media }
            : {}),
          ...(item.incoming.composition !== undefined
            ? { composition: item.incoming.composition?.length ? item.incoming.composition : null }
            : {}),
          ...(item.incoming.tags !== undefined
            ? { tags: item.incoming.tags }
            : {}),
        });
        updatedPresets.push(savedRow);
        updated += 1;
      }
    } catch (err) {
      errors.push(`${item.incoming.name}: ${err.message}`);
    }
  }

  const parts = [];
  if (created) parts.push(`${created} created`);
  if (updated) parts.push(`${updated} updated`);
  if (unchanged) parts.push(`${unchanged} unchanged`);
  if (skipped) parts.push(`${skipped} skipped`);
  const summary = parts.length ? `${label} complete: ${parts.join(', ')}.` : 'Nothing changed.';
  return { summary, errors, createdPresets, updatedPresets };
}
