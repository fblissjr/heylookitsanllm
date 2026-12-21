// Chat template editor, variant picker, live preview + diff renderer, and
// body-mounted raw Jinja sheet extracted from js/model-config.js.

import { createEl, armedConfirm } from './utils.js';
import { api } from './api.js';
import { prefersReducedMotion } from '../core/shell.js';
import { createSheetDialog } from '../core/ui/dialog.js';

// The chat template in force, and an editor for overriding it.
//
// NOT a schema-driven field: this is a FILE BODY, not a config value, so
// it sits beside the fit meter rather than in the generated form. Saving
// writes one file next to the weights and touches no config at all.
//
// Lazy: the body is fetched when the section is first opened, never on the
// models list paint. A template is kilobytes and there is one per model, so
// eager loading would fetch the lot to show a collapsed heading.
//
// The server is the authority on all of it -- which rung won, whether an edit
// would be inert, whether a reload is owed. This panel renders those answers
// and re-derives none of them; the ladder lives in two providers and a
// client-side second opinion would disagree with them the first time either
// one changed.
// `draft` is the caller's per-model scratch object, the same one the schema
// fields use. Reserved keys (not schema field names, so save()'s dirtyFields
// never sees them) carry the panel's unsaved state across a models-list
// rebuild -- this file's own header states that is what `draft` is for, and
// keeping the textarea in closure state meant clicking Load after typing a
// 300-line template silently discarded it and re-collapsed the section.
//
// It is deliberately PAGE-SCOPED, and the scope is wider than a reload:
// `s.configDrafts` is built fresh on every mount, so an in-app hash
// navigation discards an unsaved body exactly as a reload does. Only the
// RELOAD half is warned (v2.0.35 arms the unload guard while a draft holds
// text); `beforeunload` cannot see a hashchange at all, so the nav half is
// still silent -- as is iOS Safari in EVERY case, which does not fire
// `beforeunload` reliably. That asymmetry is the reason to read this before
// "improving" either half.
// The tempting precedent is chat.js parking its system prompt in
// browser storage, and it does NOT transfer. That draft is typed before a
// conversation exists, so the parking is a bridge to adoption, not a
// durability feature; a template body has a home from the first keystroke,
// one enabled button away. Storing it would also go STALE: `load()` refetches
// on every new panel, and `draft[TMPL_DRAFT] ?? serverText` lets a stored body
// win over whatever came back -- the override's own text where one exists, the
// model's otherwise -- including a template another session wrote. An in-memory draft can only ever be as old as
// the page, which is the property you want here.
const TMPL_DRAFT = '__chat_template_body';
const TMPL_OPEN = '__chat_template_open';

// "Does this draft hold unsaved template text", for a page that owns the
// draft but not the panel. Presence is the whole test because syncDirty
// DELETES the key the moment the body matches the server's -- but a blank
// body is not pending work: Save refuses it, so a warning about losing it
// would fire where no button could have saved anything -- the same CONTENT
// test Save's enabled state makes. It is deliberately asked of drafts whose
// panel is CLOSED or rebuilt, where there is no Save button on screen at all,
// and it ignores `busy`, so an in-flight save stays armed until it lands.
export const hasUnsavedTemplate = (draft) =>
  Boolean(draft && String(draft[TMPL_DRAFT] ?? '').trim());

// A textarea's value getter normalizes CRLF to LF, so comparing it against a
// raw server string makes a Windows-authored template read as edited the
// instant it is painted -- Save enabled, nothing typed, and a PUT that
// differs from disk only in line endings.
const eol = (t) => String(t ?? '').replace(/\r\n?/g, '\n');

// Message shapes this template REFUSES, as the server measured them at write
// time. Refusing some shapes is legal -- publishers differ on, say, two leading
// system messages -- so it is a disclosure, not an error: the point is that the
// operator learns it now rather than from a 500 on their next real request.
export function refusalNote(view) {
  const shapes = view?.refused_shapes ?? [];
  if (!shapes.length) return '';
  return ` This template refuses ${shapes.length === 1 ? 'a message shape' : 'some message shapes'}`
    + ` — requests of that shape will fail: ${shapes.join('; ')}`;
}

// The server's prefix-stability lint (plan W3): a template whose next turn
// does not extend this turn's prompt costs every turn its prompt cache.
// A warning, never a block: the template still works, just slowly.
export function engineGapNote(view) {
  // gguf only: method calls llama-server's own template engine lacks. Each is
  // a 500 only on the request whose input reaches it, so the template looks
  // fine until then -- which is why the server reports it on every read.
  const gaps = view?.engine_gaps ?? [];
  if (!gaps.length) return '';
  return ` llama-server cannot run part of this template, and a request that reaches it fails: ${gaps.join('; ')}.`;
}

export function stabilityNote(view) {
  const notes = [];
  if (view?.prefix_stable === false) notes.push(` This template breaks multi-turn prompt caching: ${view.prefix_note}.`);
  if (view?.replay_stable === false) notes.push(` With Prior turns' thinking set to Include, it re-reads earlier thinking every turn: ${view.replay_note}.`);
  return notes.join('');
}

// The in-force template's thinking controls (plan W2), in one line.
function thinkingParts(thinking) {
  const parts = [thinking.switch ? `switch ${thinking.switch}` : 'no thinking switch'];
  const d = thinking.depth;
  if (d) {
    const values = d.unknown === 'verbatim' ? `any word${d.values.length ? ` (names ${d.values.join(', ')})` : ''}`
      : d.values.join(', ');
    parts.push(`depth ${d.variable}: ${values}${d.default ? `, default ${d.default}` : ''}`);
  } else {
    parts.push('no depth control');
  }
  const pt = thinking.preserve_thinking;
  if (pt) {
    const dLabel = pt.default === true ? 'on' : (pt.default === false ? 'off' : 'auto');
    const scope = pt.scope === 'tool_calls' ? ', tool turns only' : '';
    parts.push(`prior turns' thinking (default ${dLabel}${scope})`);
  }
  return parts;
}

// `thinking.template` names the copy the controls were read from: the load's
// own ladder picks it, so a jinja beside the weights outranks a GGUF's
// embedded template here exactly as it does at spawn.
export function thinkingSummary(thinking) {
  if (!thinking) return 'Thinking controls: unknown (no template to judge).';
  const from = thinking.template ? ` (from ${thinking.template})` : '';
  return `Thinking controls${from}: ${thinkingParts(thinking).join('; ')}.`;
}

export function fmtDelta(n, unit) {
  if (n == null) return null;
  if (n === 0) return `±0 ${unit}`;
  return `${n > 0 ? '+' : ''}${n} ${unit}`;
}

export function isTemplateVariant(src) {
  return src?.provenance === 'heylook variant' || src?.provenance === 'bundled variant';
}

// The variant the override in force IS, byte for byte, or null. Apply writes
// a variant's text unchanged, and so does `scripts/chat_templates.py install`,
// so an equal hash names what was applied; an override edited since matches
// none and stays plain "heylook override".
export function appliedVariant(sources) {
  const inForce = (sources ?? []).find((s) => s.in_force);
  if (inForce?.source !== 'heylook override' || !inForce.sha256) return null;
  return sources.find((s) => isTemplateVariant(s) && s.sha256 === inForce.sha256) ?? null;
}

export function sourceLabel(src, applied) {
  if (src.in_force) return `${src.source} (in force)`;
  return src === applied ? `${src.source} (applied)` : src.source;
}

function paintDiffLines(preEl, diffText) {
  const nodes = [];
  const lines = String(diffText ?? '').split('\n');
  lines.forEach((line, idx) => {
    if (idx > 0) nodes.push(document.createTextNode('\n'));
    if (line.startsWith('@@') || line.startsWith('---') || line.startsWith('+++')) {
      nodes.push(createEl('span', { class: 'cfg-tmpl__diff-hunk' }, [line]));
    } else if (line.startsWith('+')) {
      nodes.push(createEl('span', { class: 'cfg-tmpl__diff-add' }, [line]));
    } else if (line.startsWith('-')) {
      nodes.push(createEl('span', { class: 'cfg-tmpl__diff-del' }, [line]));
    } else {
      nodes.push(document.createTextNode(line));
    }
  });
  preEl.replaceChildren(...nodes);
}

export function buildChatTemplatePanel({ model, draft, onDraftChange, onChanged, onReload }) {
  const statusEl = createEl('div', { class: 'cfg-tmpl__status', role: 'status' });
  const originEl = createEl('div', { class: 'cfg-tmpl__origin muted small' });
  const areaId = `cfg-tmpl-${model.id}`.replace(/[^a-zA-Z0-9_-]/g, '-');
  const titleId = `${areaId}-sheet-title`;
  // Disabled until the FIRST SUCCESSFUL render, which is the only thing that
  // knows whether this model's template is writable -- or what it currently
  // says.
  const area = createEl('textarea', {
    class: 'cfg-tmpl-sheet__input', id: areaId, spellcheck: 'false',
    disabled: true, 'aria-label': 'Chat template Jinja body',
  });
  const saveBtn = createEl('button', { class: 'btn btn--sm btn--primary', type: 'button', disabled: true }, ['Save template']);
  const tmplReloadBtn = createEl('button', { class: 'btn btn--sm', type: 'button', hidden: true }, ['Reload now']);
  const revertBtn = createEl('button', { class: 'btn btn--sm', type: 'button', hidden: true }, ['Revert to model default']);
  const topBar = createEl('div', { class: 'cfg-tmpl__top' }, [
    originEl,
    createEl('div', { class: 'cfg-tmpl__top-actions' }, [tmplReloadBtn, revertBtn]),
  ]);

  // Compact variant picker (mobile-first: pick -> preview -> Apply -> Reload).
  const pickerSel = createEl('select', {
    class: 'input cfg-tmpl__picker',
    'aria-label': 'Select chat template variant',
    disabled: true,
  });
  const pickerApplyBtn = createEl('button', {
    class: 'btn btn--sm btn--primary cfg-tmpl__picker-apply',
    type: 'button',
    hidden: true,
  }, ['Apply']);
  const editRawBtn = createEl('button', {
    class: 'btn btn--sm btn--ghost cfg-tmpl__edit-raw',
    type: 'button',
  }, ['Edit raw Jinja…']);
  const pickerRow = createEl('div', { class: 'cfg-tmpl__picker-row' }, [
    pickerSel, pickerApplyBtn, editRawBtn,
  ]);
  const pickerSummaryEl = createEl('div', { class: 'cfg-tmpl__picker-summary muted small' });

  // Rendered sample preview (CPU-rendered server-side in the engine-mirroring
  // Jinja env so the browser never reimplements Jinja).
  const previewTitleEl = createEl('span', { class: 'cfg-tmpl__preview-title muted small' },
    ['Sample preview']);
  const previewDeltaPill = createEl('span', { class: 'cfg-tmpl__delta-pill', hidden: true });
  const previewBackBtn = createEl('button', {
    class: 'btn btn--sm btn--ghost', type: 'button', hidden: true,
  }, ['Back to editor']);
  const previewOffBtn = createEl('button', {
    class: 'btn btn--sm btn--ghost', type: 'button', 'aria-pressed': 'true',
  }, ['Off']);
  const previewOnBtn = createEl('button', {
    class: 'btn btn--sm btn--ghost', type: 'button', 'aria-pressed': 'false',
  }, ['On']);
  const previewDiffBtn = createEl('button', {
    class: 'btn btn--sm btn--ghost', type: 'button', 'aria-pressed': 'false',
  }, ['Diff vs vendor']);
  const previewPreserveSel = createEl('select', {
    class: 'input cfg-tmpl__preview-preserve',
    'aria-label': 'Preview preserve_thinking setting',
    hidden: true,
  }, [
    createEl('option', { value: '' }, ['Prior thinking: Default']),
    createEl('option', { value: 'true' }, ['Prior thinking: Include']),
    createEl('option', { value: 'false' }, ['Prior thinking: Drop']),
  ]);
  const previewDepthSel = createEl('select', {
    class: 'input cfg-tmpl__preview-depth',
    'aria-label': 'Preview reasoning effort',
    hidden: true,
  }, [createEl('option', { value: '' }, ['Depth: auto'])]);
  const previewMetaEl = createEl('div', { class: 'cfg-tmpl__preview-meta muted small' });
  const previewBadgesEl = createEl('div', { class: 'cfg-tmpl__badges' });
  const previewPreEl = createEl('pre', { class: 'cfg-tmpl__preview-pre' });
  const previewBox = createEl('div', { class: 'cfg-tmpl__preview' }, [
    createEl('div', { class: 'cfg-tmpl__preview-head' }, [
      previewTitleEl,
      previewDeltaPill,
      previewBackBtn,
      createEl('div', { class: 'cfg-tmpl__preview-tabs' }, [previewOffBtn, previewOnBtn, previewDiffBtn]),
      previewDepthSel,
      previewPreserveSel,
    ]),
    previewBadgesEl,
    previewMetaEl,
    previewPreEl,
  ]);

  // Quiet collapsed ladder audit disclosure (hashes, provenance, Edit copy).
  const thinkingEl = createEl('div', { class: 'cfg-tmpl__thinking muted small' });
  const sourcesEl = createEl('ul', { class: 'cfg-tmpl__sources' });
  const ladderSummaryEl = createEl('summary', { class: 'cfg-tmpl__ladder-summary muted small' },
    ['Sources & ladder']);
  const ladderEl = createEl('details', { class: 'cfg-tmpl__ladder' }, [
    ladderSummaryEl,
    thinkingEl,
    sourcesEl,
  ]);

  const body = createEl('div', { class: 'cfg-tmpl__inner' },
    [topBar, pickerRow, pickerSummaryEl, statusEl, previewBox, ladderEl]);

  const el = createEl('details', { class: 'cfg-section cfg-tmpl' }, [
    createEl('summary', { class: 'cfg-section__title' }, ['Chat template']),
    body,
  ]);

  let loaded = false;
  let serverText = '';
  let busy = false;
  let currentSources = [];
  let selectedSource = null;
  let previewMode = 'off';
  let previewData = null;
  let previewTarget = null; // null = editor draft; else { label, template }
  let previewTimer = null;
  let previewCtl = null;
  let previewSeq = 0;
  const previewButtons = new Map();
  let editorDialog = null;
  let sheetStatusEl = null;


  const syncEditRawLabel = () => {
    const dirty = eol(area.value) !== eol(serverText) && Boolean(draft[TMPL_DRAFT]);
    editRawBtn.textContent = dirty ? 'Edit raw Jinja (Unsaved)…' : 'Edit raw Jinja…';
    editRawBtn.classList.toggle('cfg-tmpl__edit-raw--dirty', dirty);
  };

  const syncPickerUi = () => {
    const src = selectedSource;
    pickerSummaryEl.textContent = src?.summary || '';
    pickerSummaryEl.hidden = !src?.summary;
    const applied = appliedVariant(currentSources);
    const canApply = isTemplateVariant(src) && !src.in_force && src !== applied && !area.disabled;
    pickerApplyBtn.hidden = !canApply;
    pickerApplyBtn.disabled = busy || !canApply;
    if (pickerApplyBtn.dataset.armedKey && pickerApplyBtn.dataset.armedKey !== src?.source) {
      pickerApplyBtn.disarm?.();
    }
    pickerApplyBtn.dataset.armedKey = src?.source ?? '';
  };

  const ensureEditorDialog = () => {
    if (editorDialog) return editorDialog;
    sheetStatusEl = createEl('div', { class: 'cfg-tmpl__status cfg-tmpl-sheet__status', role: 'status' });
    const closeBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
    }, ['Close']);
    closeBtn.addEventListener('click', () => {
      editorDialog?.close('close');
    });
    editorDialog = createSheetDialog({
      className: 'cfg-tmpl-sheet',
      closedby: 'closerequest',
      ariaLabelledBy: titleId,
      children: [
        createEl('header', { class: 'cfg-tmpl-sheet__head' }, [
          closeBtn,
          createEl('h2', { id: titleId, class: 'cfg-tmpl-sheet__title' }, ['Edit raw Jinja']),
          saveBtn,
        ]),
        sheetStatusEl,
        area,
      ],
      onCancel: () => {
        // Allow Escape inside the dialog to close the sheet without discarding the draft.
      },
      focusTarget: area,
    });
    return editorDialog;
  };

  const openEditorSheet = () => {
    const dlg = ensureEditorDialog();
    syncDirty();
    dlg.show();
    area.focus();
  };

  const syncDepthSelect = (data) => {
    const values = Array.isArray(data?.reasoning_effort_values) ? data.reasoning_effort_values : [];
    const show = Boolean(data?.reasoning_effort_supported || values.length > 0);
    previewDepthSel.hidden = !show;
    if (!show) return;
    const prev = previewDepthSel.value;
    previewDepthSel.replaceChildren(
      createEl('option', { value: '' }, ['Depth: auto']),
      ...values.map((v) => createEl('option', { value: String(v) }, [String(v)])),
    );
    previewDepthSel.value = values.some((v) => String(v) === prev) ? prev : '';
  };

  const paintPreview = () => {
    previewOffBtn.setAttribute('aria-pressed', previewMode === 'off' ? 'true' : 'false');
    previewOnBtn.setAttribute('aria-pressed', previewMode === 'on' ? 'true' : 'false');
    previewDiffBtn.setAttribute('aria-pressed', previewMode === 'diff' ? 'true' : 'false');
    for (const [srcName, btn] of previewButtons) {
      btn.setAttribute('aria-pressed', previewTarget?.label === srcName ? 'true' : 'false');
    }
    previewBackBtn.hidden = !previewTarget;
    previewTitleEl.textContent = previewTarget
      ? `Preview: ${previewTarget.label}`
      : 'Sample preview (editor)';
    if (!previewData) {
      previewDeltaPill.hidden = true;
      previewBadgesEl.replaceChildren();
      previewMetaEl.textContent = 'Preview not loaded yet.';
      previewPreEl.replaceChildren();
      previewPreserveSel.hidden = true;
      previewDepthSel.hidden = true;
      return;
    }
    if (previewData.error) {
      previewDeltaPill.hidden = true;
      previewBadgesEl.replaceChildren();
      previewMetaEl.textContent = previewData.error;
      previewPreEl.replaceChildren();
      previewPreserveSel.hidden = true;
      previewDepthSel.hidden = true;
      return;
    }
    previewPreserveSel.hidden = !previewData.preserve_thinking_supported;
    const autoOpt = previewPreserveSel.querySelector('option[value=""]');
    if (autoOpt) {
      const def = previewData.preserve_thinking_default;
      autoOpt.textContent = def === true
        ? 'Prior thinking: Default (included)'
        : (def === false ? 'Prior thinking: Default (dropped)' : 'Prior thinking: Default');
    }
    syncDepthSelect(previewData);
    previewBadgesEl.replaceChildren(...(previewData.badges ?? []).map((b) =>
      createEl('span', { class: 'cfg-tmpl__badge' }, [b])));

    // Token delta pill with char fallback for GGUF folders lacking tokenizer.json.
    const pillDelta = previewMode === 'on'
      ? (fmtDelta(previewData.delta_on_tokens, 'tok vs vendor') ?? fmtDelta(previewData.delta_on_chars, 'ch vs vendor'))
      : (fmtDelta(previewData.delta_off_tokens, 'tok vs vendor') ?? fmtDelta(previewData.delta_off_chars, 'ch vs vendor'));
    previewDeltaPill.textContent = pillDelta || '';
    previewDeltaPill.hidden = !pillDelta;

    if (previewMode === 'diff') {
      const parts = [];
      if (previewData.baseline_source) parts.push(`vs ${previewData.baseline_source}`);
      const dOffTok = fmtDelta(previewData.delta_off_tokens, 'tok off');
      const dOnTok = fmtDelta(previewData.delta_on_tokens, 'tok on');
      if (dOffTok) parts.push(dOffTok);
      if (dOnTok) parts.push(dOnTok);
      if (!dOffTok && !dOnTok) {
        const dOffCh = fmtDelta(previewData.delta_off_chars, 'ch off');
        const dOnCh = fmtDelta(previewData.delta_on_chars, 'ch on');
        if (dOffCh) parts.push(dOffCh);
        if (dOnCh) parts.push(dOnCh);
      }
      previewMetaEl.textContent = parts.join(' · ') || 'No vendor baseline to diff against.';
      if (!previewData.baseline_source) {
        previewPreEl.textContent = 'No shipped vendor/embedded template found for diff.';
      } else {
        const chunks = [];
        if (previewData.diff_off) chunks.push(previewData.diff_off);
        if (previewData.diff_on) chunks.push(previewData.diff_on);
        if (chunks.length) paintDiffLines(previewPreEl, chunks.join('\n\n'));
        else previewPreEl.textContent = 'Identical to vendor template on this sample.';
      }
      return;
    }
    const isOn = previewMode === 'on';
    const text = isOn ? previewData.on : previewData.off;
    const err = isOn ? previewData.on_error : previewData.off_error;
    const chars = isOn ? previewData.on_chars : previewData.off_chars;
    const toks = isOn ? previewData.on_tokens : previewData.off_tokens;
    const stats = [];
    if (toks != null) stats.push(`${toks} tok`);
    if (chars != null) stats.push(`${chars} chars`);
    previewMetaEl.textContent = err ? `Render error: ${err}` : stats.join(' · ');
    previewPreEl.textContent = err ? '' : (text ?? '');
  };

  async function refreshPreview() {
    clearTimeout(previewTimer);
    previewTimer = null;
    if (previewCtl) {
      previewCtl.abort();
      previewCtl = null;
    }
    const candidate = previewTarget ? previewTarget.template : area.value;
    if (!candidate || !candidate.trim()) {
      previewData = null;
      paintPreview();
      return;
    }
    const mySeq = ++previewSeq;
    const ctl = new AbortController();
    previewCtl = ctl;
    const pv = previewPreserveSel.value;
    const payload = { template: candidate };
    if (pv === 'true') payload.preserve_thinking = true;
    else if (pv === 'false') payload.preserve_thinking = false;
    if (!previewDepthSel.hidden && previewDepthSel.value) {
      payload.reasoning_effort = previewDepthSel.value;
    }
    previewMetaEl.textContent = 'Rendering sample…';
    try {
      const data = await api.adminPreviewChatTemplate(model.id, payload, { signal: ctl.signal });
      if (mySeq !== previewSeq) return;
      previewData = data;
      paintPreview();
    } catch (e) {
      if (e?.name === 'AbortError' || mySeq !== previewSeq) return;
      previewData = { error: `Could not render preview: ${e.message}`, badges: [] };
      paintPreview();
    } finally {
      if (previewCtl === ctl) previewCtl = null;
    }
  }

  const schedulePreview = () => {
    previewTarget = null;
    clearTimeout(previewTimer);
    previewTimer = setTimeout(refreshPreview, 350);
  };

  const say = (text, kind = '') => {
    statusEl.textContent = text || '';
    statusEl.className = `cfg-tmpl__status${kind ? ` cfg-tmpl__status--${kind}` : ''}`;
    if (sheetStatusEl) {
      sheetStatusEl.textContent = text || '';
      sheetStatusEl.className = `cfg-tmpl__status cfg-tmpl-sheet__status${kind ? ` cfg-tmpl__status--${kind}` : ''}`;
    }
  };

  const syncDirty = () => {
    const body = eol(area.value);
    saveBtn.disabled = busy || !loaded || body === eol(serverText) || !body.trim();
    if (body === eol(serverText)) delete draft[TMPL_DRAFT];
    else draft[TMPL_DRAFT] = area.value;
    syncEditRawLabel();
    onDraftChange?.();
  };

  function render(view) {
    serverText = (view.override_present ? view.override_template : view.template) || '';
    area.value = draft[TMPL_DRAFT] ?? serverText;
    area.disabled = !view.writable;
    tmplReloadBtn.hidden = !(view.stale && model.loaded && onReload);
    revertBtn.hidden = !view.override_present;

    const bits = [`In force: ${view.origin}`];
    const sources = view.sources ?? [];
    currentSources = sources;
    const applied = appliedVariant(sources);
    if (applied) bits.push(`= ${applied.source}`);
    else if (view.override_present) bits.push('override on disk');
    const inForce = sources.find((src) => src.in_force);
    const below = sources.slice(sources.indexOf(inForce) + 1);
    const hidden = inForce?.source === 'heylook override'
      ? below.filter((src) => src.file && !isTemplateVariant(src)).map((src) => src.file)
      : [];
    if (hidden.length) {
      bits.push(`hides ${hidden.join(', ')}`);
    }
    originEl.textContent = bits.join(' · ');
    originEl.classList.toggle('cfg-tmpl__origin--warn', hidden.length > 0);
    thinkingEl.textContent = thinkingSummary(inForce?.thinking
      ? { ...inForce.thinking, template: inForce.file ?? inForce.source }
      : model.engine?.thinking);
    ladderSummaryEl.textContent = `Sources & ladder (${sources.length})`;

    pickerSel.disabled = !sources.length;
    pickerSel.replaceChildren(...sources.map((src) =>
      createEl('option', { value: src.source }, [sourceLabel(src, applied)])));
    // The applied variant names what is in force better than "heylook
    // override" does, so the picker opens on it.
    const preferred = applied ?? sources.find((s) => s.in_force) ?? sources[0] ?? null;
    selectedSource = preferred;
    if (preferred) pickerSel.value = preferred.source;
    syncPickerUi();

    renderSources(sources, view.override_present);

    if (view.inert_reason) {
      say(view.inert_reason, 'warn');
    } else if (!view.writable) {
      say(view.notes[0] || 'This model folder is not writable.', 'warn');
    } else if (view.stale) {
      say(`Edited since this model loaded. Reload to apply.${refusalNote(view)}${engineGapNote(view)}${stabilityNote(view)}`, 'warn');
    } else if (refusalNote(view) || engineGapNote(view) || stabilityNote(view)) {
      say(`${refusalNote(view) ? 'Saved.' : ''}${refusalNote(view)}${engineGapNote(view)}${stabilityNote(view)}`.trim(), 'warn');
    } else {
      say('');
    }
    syncDirty();
    previewTarget = null;
    refreshPreview();
  }

  function renderSources(sources, overridePresent) {
    previewButtons.clear();
    const applied = appliedVariant(sources);
    sourcesEl.replaceChildren(...sources.map((src) => {
      const facts = [src.provenance + (src.download_commit ? ` @${src.download_commit.slice(0, 8)}` : ''),
        src.sha256.slice(0, 12)];
      if (src.prefix_stable === false) facts.push(`breaks prompt caching: ${src.prefix_note}`);
      if (src.replay_stable === false) facts.push(`re-reads earlier thinking on Include turns: ${src.replay_note}`);
      if (src.thinking) facts.push(`thinking: ${thinkingParts(src.thinking).join('; ')}`);
      const inEditor = src.in_force && !overridePresent;
      const previewBtn = !inEditor
        ? createEl('button', {
          class: 'btn btn--sm btn--ghost',
          type: 'button',
          'aria-pressed': previewTarget?.label === src.source ? 'true' : 'false',
        }, ['Preview'])
        : null;
      if (previewBtn) {
        previewButtons.set(src.source, previewBtn);
        previewBtn.addEventListener('click', () => {
          selectedSource = src;
          pickerSel.value = src.source;
          syncPickerUi();
          previewTarget = { label: src.source, template: src.template };
          for (const [srcName, btn] of previewButtons) {
            btn.setAttribute('aria-pressed', srcName === src.source ? 'true' : 'false');
          }
          refreshPreview();
          const reduced = prefersReducedMotion();
          previewBox.scrollIntoView?.({ behavior: reduced ? 'auto' : 'smooth', block: 'nearest' });
        });
      }
      const copy = inEditor
        ? createEl('span', { class: 'muted small' }, ['in editor'])
        : createEl('button', { class: 'btn btn--sm btn--ghost', type: 'button',
          disabled: area.disabled }, ['Edit copy']);
      if (!inEditor) copy.addEventListener('click', () => {
        area.value = src.template;
        previewTarget = null;
        syncDirty();
        refreshPreview();
        say(eol(src.template) === eol(serverText)
          ? `${src.source} matches the current body; change it to save an override.`
          : `Editing a copy of ${src.source}. Save to write override.`);
        openEditorSheet();
      });
      const summaryLine = src.summary
        ? createEl('div', { class: 'cfg-tmpl__source-summary muted small' }, [src.summary])
        : null;
      return createEl('li', { class: `cfg-tmpl__source${src.in_force ? ' cfg-tmpl__source--in-force' : ''}` }, [
        createEl('span', { class: 'cfg-tmpl__source-name' }, [sourceLabel(src, applied)]),
        createEl('span', { class: 'muted small' }, [` ${facts.join(' · ')} `]),
        summaryLine,
        previewBtn,
        src.source === 'heylook override' ? null : copy,
      ]);
    }));
  }

  const tmplCtl = new AbortController();
  async function load() {
    if (loaded) return;
    loaded = true;
    say('Loading…');
    try {
      render(await api.adminChatTemplate(model.id, { signal: tmplCtl.signal }));
    } catch (e) {
      if (e?.name === 'AbortError') return;
      loaded = false;
      say(`Could not read the template: ${e.message}`, 'error');
      area.value = draft[TMPL_DRAFT] ?? '';
      area.disabled = false;
      syncDirty();
    }
  }

  async function commit(fn, working, { closeSheet = false } = {}) {
    if (busy) return;
    busy = true;
    syncDirty();
    syncPickerUi();
    say(working);
    try {
      delete draft[TMPL_DRAFT];
      const view = await fn();
      render(view);
      onChanged?.(view);
      if (closeSheet && editorDialog?.open) editorDialog.close('saved');
    } catch (e) {
      say(e.message, 'error');
    } finally {
      busy = false;
      syncDirty();
      syncPickerUi();
    }
  }

  pickerSel.addEventListener('change', () => {
    const src = currentSources.find((s) => s.source === pickerSel.value) ?? null;
    selectedSource = src;
    syncPickerUi();
    if (!src) return;
    previewTarget = src.in_force ? null : { label: src.source, template: src.template };
    refreshPreview();
  });

  armedConfirm(
    pickerApplyBtn,
    () => {
      const src = selectedSource;
      if (!src || !isTemplateVariant(src) || src.in_force || src === appliedVariant(currentSources)
        || area.disabled) return;
      commit(() => api.adminSetChatTemplate(model.id, { template: src.template }),
        `Applying ${src.source}…`);
    },
    'Confirm apply?',
    null,
    () => selectedSource?.source ?? '',
  );

  editRawBtn.addEventListener('click', openEditorSheet);

  el.addEventListener('toggle', () => {
    draft[TMPL_OPEN] = el.open;
    if (el.open) load();
  });
  if (draft[TMPL_OPEN]) { el.open = true; load(); }
  area.addEventListener('input', () => {
    syncDirty();
    schedulePreview();
  });
  previewOffBtn.addEventListener('click', () => { previewMode = 'off'; paintPreview(); });
  previewOnBtn.addEventListener('click', () => { previewMode = 'on'; paintPreview(); });
  previewDiffBtn.addEventListener('click', () => { previewMode = 'diff'; paintPreview(); });
  previewPreserveSel.addEventListener('change', () => { refreshPreview(); });
  previewDepthSel.addEventListener('change', () => { refreshPreview(); });
  previewBackBtn.addEventListener('click', () => {
    previewTarget = null;
    const inForce = appliedVariant(currentSources) ?? currentSources.find((s) => s.in_force);
    if (inForce) { selectedSource = inForce; pickerSel.value = inForce.source; syncPickerUi(); }
    refreshPreview();
  });
  saveBtn.addEventListener('click', () =>
    commit(() => api.adminSetChatTemplate(model.id, { template: area.value }),
      'Saving…', { closeSheet: true }));
  if (onReload) {
    armedConfirm(tmplReloadBtn, () => { tmplReloadBtn.hidden = true; onReload(); }, 'Confirm reload?');
  }
  armedConfirm(revertBtn,
    () => commit(() => api.adminDelChatTemplate(model.id), 'Reverting…'),
    'Discard your override?');

  return {
    el,
    dispose: () => {
      clearTimeout(previewTimer);
      previewCtl?.abort();
      tmplCtl.abort();
      editorDialog?.dispose?.();
      editorDialog = null;
    },
  };
}
