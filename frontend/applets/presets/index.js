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
// Three rules this page keeps (docs/architecture/sharp_edges/frontend.md "Presets and the system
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
import { openModalDialog } from '../../core/ui/dialog.js';
import { api } from '../../js/api.js';
import { createEl, debounce, setStatus, armedConfirm, createUnloadGuard, formatBytes } from '../../js/utils.js';
import { readFact } from '../../js/engine.js';
import { PARAM_META, derivePresetDraftingPill, shortText } from '../../js/settings.js';
import { registerPageHotkeys } from '../../js/hotkeys.js';
import { systemMediaPreviewSrc } from '../../js/prompt-section.js';
import { wireElementDropFiles } from '../../js/clipboard-media.js';
import { PRESET_KIND_LABELS, derivePresetKind } from '../../js/preset-io.js';
import { knobControl, resolveRefLabel, toggleNewPresetForm, toggleNewRecipeForm, buildEditor } from './editor.js';
import { exportSingle, exportAllJson, exportAllMarkdown, handleImportFiles, openImportDialog } from './io-dialogs.js';
import { openAssistDialog } from './assist-dialog.js';

export { knobControl, parseTagsInput, matchesFilter, copyName };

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

export default createApplet({
  async setup(ctx) {
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));
    const s = ctx.state;
    ctx.presetsApi = {
      status: (text, isError = false) => status(ctx, text, isError),
      fetchPresets: (opts) => fetchPresets(ctx, opts),
      load: () => load(ctx),
      replaceCard: (preset) => replaceCard(ctx, preset),
      setEditing: (id, on, isDirty) => setEditing(ctx, id, on, isDirty),
      buildCard: (preset) => buildCard(ctx, preset),
      renderFilterBar: () => renderFilterBar(ctx),
      applyFilter: () => applyFilter(ctx),
      updateToolbar: () => updateToolbar(ctx),
      openImportDialog: (plan, opts) => openImportDialog(ctx, plan, opts),
      parseTagsInput,
      resolveRefLabel,
      knobSummary,
    };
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

    s.importDialogHandle = buildModalDialog(ctx, 'preset-import-dialog', 'preset-import-title');
    s.importDialog = s.importDialogHandle.element;
    s.assistDialogHandle = buildModalDialog(ctx, 'preset-assist-dialog', 'preset-assist-title', {
      onClose: () => {
        s.assistAbort?.abort();
        s.assistAbort = null;
      },
    });
    s.assistDialog = s.assistDialogHandle.element;
    s.statusEl = createEl('div', { class: 'presets__status', role: 'status' });
    s.listEl = createEl('div', { class: 'presets__list' }, [
      createEl('div', { class: 'empty-state' }, ['Loading presets…']),
    ]);
    ctx.el.append(createEl('div', { class: 'presets page-scroll' }, [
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
    ctx.listen(document, 'click', closeExportMenus);

    const closeDialogsOnHash = () => {
      if (s.importDialog?.open) s.importDialog.close();
      if (s.assistDialog?.open) s.assistDialog.close();
    };
    ctx.listen(window, 'hashchange', closeDialogsOnHash);
    ctx.onTeardown(() => {
      s.assistAbort?.abort();
      s.assistAbort = null;
    });

    // Another tab or device may have written while this one was away. load()
    // leaves a card with an open editor alone.
    ctx.onResume(() => load(ctx));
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

  // keepAlive, so an edit survives a visit to another applet. Coming back
  // refreshes everything that is not being edited.
  async activate(ctx, intent, { wasActive = false } = {}) {
    if (!wasActive) await load(ctx);
    if (ctx.alive) applyIntent(ctx, intent);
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

async function fetchPresets(ctx, { force = true } = {}) {
  if (ctx.server?.getPresets) {
    const rows = await ctx.server.getPresets({ force, signal: ctx.signal });
    return [...(rows ?? [])];
  }
  const res = await api.listPresets({ signal: ctx.signal });
  return res.presets ?? [];
}

async function load(ctx) {
  const s = ctx.state;
  try {
    const [presets, snapRes, adminRows, modelRows] = await Promise.all([
      fetchPresets(ctx, { force: true }),
      api.listPresetSnapshots({ signal: ctx.signal }).catch(() => ({ snapshots: [] })),
      ctx.server.getAdminModels({ force: false, signal: ctx.signal }).catch(() => []),
      ctx.server.getModels({ signal: ctx.signal }).catch(() => []),
    ]);
    s.presets = presets;
    s.snapshotsByPreset = new Map();
    for (const snap of (snapRes?.snapshots ?? [])) {
      const list = s.snapshotsByPreset.get(snap.preset_id) ?? [];
      list.push(snap);
      s.snapshotsByPreset.set(snap.preset_id, list);
    }
    s.loadedMlxModels = adminRows.filter((m) => (
      m.loaded
      && m.provider === 'mlx'
      && !m.engine?.embedding
      && !m.engine?.audio
    ));
    const chatModels = (modelRows ?? []).filter((m) => !m.engine?.embedding && !m.engine?.audio);
    s.chatModelId = s.loadedMlxModels[0]?.id ?? chatModels[0]?.id ?? null;
  } catch (err) {
    if (ctx.alive) status(ctx, `Could not load presets: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;
  // A card being edited keeps its element, and so its typed text: only Save or
  // Cancel ends an edit. Save re-reads the row, so a stale base is refused.
  const editing = new Map(s.presets.filter((p) => s.openEditors.has(p.id) && s.cards.has(p.id))
    .map((p) => [p.id, s.cards.get(p.id)]));
  s.cards = new Map(editing);
  for (const id of [...s.openEditors]) if (!editing.has(id)) setEditing(ctx, id, false);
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
  s.listEl.replaceChildren(...s.presets.map((p) => editing.get(p.id) ?? buildCard(ctx, p)));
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

  if (!s.filterSearchEl) {
    const scheduleFilter = debounce(() => applyFilter(ctx), 150);
    ctx.onTeardown(() => scheduleFilter.cancel());
    s.filterSearchEl = createEl('input', {
      type: 'search',
      class: 'input presets__search',
      placeholder: 'Filter by name, key, tag, or prompt…',
      'aria-label': 'Filter presets',
      value: s.filter.query,
    });
    s.filterSearchEl.addEventListener('input', () => {
      s.filter.query = s.filterSearchEl.value;
      scheduleFilter();
    });
  } else if (s.filterSearchEl.value !== s.filter.query) {
    s.filterSearchEl.value = s.filter.query;
  }
  const searchInput = s.filterSearchEl;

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

// ---------------------------------------------------------------------------
// what a preset holds, in words
// ---------------------------------------------------------------------------

const carriesPrompt = (p) => Boolean(p.system_prompt || p.system_media?.length);

function knobText(key, value) {
  const meta = PARAM_META[key];
  const label = (meta?.label ?? key).toLowerCase();
  if (meta?.type === 'thinking') return `${label} ${value ? 'on' : 'off'}`;
  if (meta?.type === 'text') return `${label} "${shortText(value)}"`;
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
  ctx.server?.applyPresets?.(s.presets);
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
  const draftPill = derivePresetDraftingPill({ ...preset, kind });
  const draftTag = draftPill
    ? createEl('span', {
      class: `preset-card__tag preset-draft-pill preset-draft-pill--${draftPill.kind}`,
      title: draftPill.kind === 'off' ? 'This preset disables speculative drafting while active' : 'Compatible with fast speculative drafting',
    }, [draftPill.label])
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
    createEl('div', { class: 'preset-card__title' }, [nameEl, kindTag, draftTag, tag, modeTag, keyTag, ...userTags].filter(Boolean)),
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
  if (typeof preset.description === 'string' && preset.description.trim()) {
    nodes.push(createEl('p', { class: 'preset-card__desc muted small' }, [preset.description.trim()]));
  }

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
            createEl('img', { src: systemMediaPreviewSrc(b), alt: `Preset system image ${i + 1}`, decoding: 'async', loading: 'lazy' }),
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
      ...(source.description ? { description: source.description } : {}),
      system_prompt: source.system_prompt ?? null,
      prompt_mode: source.prompt_mode ?? 'replace',
      ...(source.system_media?.length ? { system_media: source.system_media } : {}),
      ...(source.composition?.length ? { composition: [...source.composition] } : {}),
      ...(source.tags?.length ? { tags: [...source.tags] } : {}),
      params: { ...(source.params ?? {}) },
    });
    if (!ctx.alive) return;
    s.presets.push(created);
    ctx.server?.applyPresets?.(s.presets);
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
  ctx.server?.applyPresets?.(s.presets);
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
// shared modal dialog + AI preset assistant + import review modal
// ---------------------------------------------------------------------------

function buildModalDialog(ctx, className, labelledBy, { onClose = null } = {}) {
  return openModalDialog({
    className,
    closedby: 'any',
    ariaLabelledBy: labelledBy,
    mount: null,
    signal: ctx.signal,
    onClose,
  });
}

