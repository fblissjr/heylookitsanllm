// Per-model config editor -- schema-driven from GET /v1/admin/model-options.
//
// Every control is generated from the option schema (type, bounds, enum,
// default, effect class, arg spelling), so a new backend config field appears
// here without a frontend change. The effect classes drive the layout -- they
// exist so a UI can say WHEN a change lands, and this panel is the first
// consumer that distinguishes all of them:
//
//   per_request / applies_live / descriptive -> "Applies immediately"
//   requires_reload                          -> "Requires reload" (the panel
//                                               offers Reload now on a loaded
//                                               model after such a save)
//   load_time_only                           -> disabled, with the reason
//   identity                                 -> never sent by the endpoint
//
// Value contract: an ABSENT key in model.heylook.toml means "inherit the default", so
// every control has an explicit unset state (empty input / "default" option)
// and clearing one PATCHes null, which removes the key server-side. The saved
// state lives in model.config; unsaved edits live in the caller's `draft`
// object so the panel survives the models page's list re-renders.

import { createEl, armedConfirm, debounce, formatBytes } from './utils.js';
import { api } from './api.js';
import { readFact } from './engine.js';

const LIVE_EFFECTS = new Set(['per_request', 'applies_live', 'descriptive']);

// Which fields never render is declared ON the field (`ui: "hidden"` in the
// backend schema -- gguf's host/port/server_binary/startup_timeout_s, mlx's
// derived `vision` mirror), not in a frontend name-list: one source, read by
// this editor, the summary chip, and the E2E check alike.
const isHidden = (f) => f.ui === 'hidden';

// The collapsed-row summary chip: which of this entry's stored keys are worth
// announcing on the list ("why is this one configured differently"). Only
// process-shaping scalars -- descriptive fields are written by every import
// (modalities, supports_thinking) and would put a chip on every row, and
// paths/arrays are too long to be a chip.
export function configSummary(config, fields) {
  if (!config || !fields?.length) return null;
  const parts = [];
  for (const f of fields) {
    if (f.effect === 'descriptive' || isHidden(f)) continue;
    const v = config[f.name];
    if (v == null || Array.isArray(v) || typeof v === 'object') continue;
    if (typeof v === 'string' && v.length > 16) continue;
    parts.push(typeof v === 'boolean' ? `${f.name} ${v ? 'on' : 'off'}` : `${f.name} ${v}`);
  }
  if (!parts.length) return null;
  const shown = parts.slice(0, 4);
  if (parts.length > 4) shown.push(`+${parts.length - 4} more`);
  return shown.join(' · ');
}

// model.heylook.toml stores toml values; the wire carries JSON. Both are typed, so
// the only stringly parsing here is what the <input> element forces on us.
function parseControlValue(field, raw) {
  if (raw === '' || raw == null) return { value: null };
  switch (field.type) {
    case 'integer': {
      const n = Number(raw);
      if (!Number.isInteger(n)) return { error: `${field.name}: not a whole number` };
      return { value: n };
    }
    case 'number': {
      const n = Number(raw);
      if (!Number.isFinite(n)) return { error: `${field.name}: not a number` };
      return { value: n };
    }
    case 'boolean':
      return { value: raw === 'true' };
    case 'array': {
      // For numeric arrays (e.g. pipeline_ratios), split on newlines or commas
      // and coerce each entry to a finite number.
      const itemType = field.items?.type;
      if (itemType === 'number' || itemType === 'integer') {
        const tokens = raw.split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
        const nums = [];
        for (const tok of tokens) {
          const n = Number(tok);
          if (!Number.isFinite(n) || (itemType === 'integer' && !Number.isInteger(n))) {
            return { error: `${field.name}: "${tok}" is not a valid ${itemType}` };
          }
          nums.push(n);
        }
        return { value: nums };
      }
      // One element per LINE, not comma-separated: string array elements can
      // legitimately contain commas (extra_args: --tensor-split "3,1",
      // -ot "a=CPU,b=GPU"), and a comma split silently rewrites them into a
      // different argv that only fails at the next spawn.
      return { value: raw.split('\n').map((s) => s.trim()).filter(Boolean) };
    }
    default:
      return { value: raw };
  }
}

// The control's string form of a stored value (inverse of parseControlValue).
function toControlValue(field, value) {
  if (value == null) return '';
  if (field.type === 'array') return Array.isArray(value) ? value.join('\n') : String(value);
  return String(value);
}

// What an unset field resolves to. The model's engine.settings[name].auto is
// the server's own answer for THIS model (a value discovery derived, one
// decided at spawn, the vendor sampling layer); the schema default is the
// fallback for a field the engine report does not carry.
function defaultLabel(field, setting = null) {
  const value = setting?.auto ?? field.default;
  if (value == null) return null;
  if (field.type === 'boolean' || typeof value === 'boolean') return value ? 'on' : 'off';
  if (Array.isArray(value)) return value.join(', ');
  return String(value);
}

function boundsLabel(field) {
  const parts = [];
  if (field.minimum != null) parts.push(`min ${field.minimum}`);
  if (field.exclusiveMinimum != null) parts.push(`> ${field.exclusiveMinimum}`);
  if (field.maximum != null) parts.push(`max ${field.maximum}`);
  if (field.exclusiveMaximum != null) parts.push(`< ${field.exclusiveMaximum}`);
  return parts.join(', ');
}

function buildHint(field, setting) {
  const bits = [];
  if (field.arg) bits.push(createEl('span', { class: 'cfg-field__arg' }, [field.arg]));
  const def = defaultLabel(field, setting);
  if (def != null) bits.push(`default ${def}`);
  const bounds = boundsLabel(field);
  if (bounds) bits.push(bounds);
  if (field.type === 'array') bits.push('one per line');
  if (field.reason) bits.push(field.reason);
  if (!bits.length) return null;
  const el = createEl('div', { class: 'cfg-field__hint muted small' });
  bits.forEach((b, i) => {
    if (i > 0) el.append(' · ');
    el.append(b);
  });
  return el;
}

// One control. Selects get an explicit "default" option; free inputs use
// empty-means-default with the default as placeholder. Everything reports
// edits into `onEdit(name, rawValue)` immediately -- Save decides what to send.
function buildControl(field, rawValue, inputId, onEdit, setting) {
  const disabled = field.effect === 'load_time_only';

  if (field.type === 'boolean' || field.enum) {
    // Tri-state (default / choices) needs a select; a checkbox cannot say
    // "unset". Boolean choices render as on/off.
    const choices = field.type === 'boolean'
      ? [['true', 'on'], ['false', 'off']]
      : field.enum.map((v) => [String(v), String(v)]);
    const def = defaultLabel(field, setting);
    const select = createEl('select', { id: inputId, disabled }, [
      createEl('option', { value: '' }, [def != null ? `default (${def})` : 'default']),
      ...choices.map(([v, label]) => createEl('option', { value: v }, [label])),
    ]);
    select.value = rawValue;
    select.addEventListener('change', () => onEdit(field.name, select.value));
    return select;
  }

  if (field.type === 'array') {
    const area = createEl('textarea', {
      id: inputId,
      class: 'input cfg-field__lines',
      rows: 3,
      value: rawValue,
      placeholder: defaultLabel(field, setting) ?? 'default',
      disabled,
    });
    area.addEventListener('input', () => onEdit(field.name, area.value));
    return area;
  }

  const isNumeric = field.type === 'integer' || field.type === 'number';
  const input = createEl('input', {
    id: inputId,
    class: 'input',
    type: isNumeric ? 'number' : 'text',
    value: rawValue,
    placeholder: defaultLabel(field, setting) ?? 'default',
    disabled,
  });
  if (isNumeric) {
    input.step = field.type === 'integer' ? '1' : 'any';
    if (field.minimum != null) input.min = field.minimum;
    if (field.maximum != null) input.max = field.maximum;
  }
  input.addEventListener('input', () => onEdit(field.name, input.value));
  return input;
}

function fieldRow(field, rawValue, idPrefix, onEdit, setting = null) {
  const inputId = `${idPrefix}-${field.name}`;
  const row = createEl('div', {
    class: `cfg-field${field.effect === 'load_time_only' ? ' cfg-field--fixed' : ''}`,
  }, [
    createEl('label', { class: 'cfg-field__label', for: inputId }, [field.name]),
    buildControl(field, rawValue, inputId, onEdit, setting),
  ]);
  const hint = buildHint(field, setting);
  if (hint) row.append(hint);
  return row;
}

function sectionEl(title, note, rows) {
  return createEl('section', { class: 'cfg-section' }, [
    createEl('h3', { class: 'cfg-section__title' }, [title]),
    note ? createEl('div', { class: 'muted small' }, [note]) : null,
    ...rows,
  ]);
}

// ---------------------------------------------------------------------------
// Memory fit meter (design doc §5 -- "the heart of it"). Every number is the
// SERVER's (POST /{id}/fit wraps heylook_llm.ram_fit); this renderer never
// derives fit client-side -- a reimplementation would drift from ram_fit
// immediately, and on any failure it says "fit unavailable" rather than
// guessing. hard_working_set carries the engine asymmetry: over the Metal
// working set is FAIL for MLX (refuses above it) but WARN for gguf
// (llama.cpp loads past it and degrades into paging).

const gib = (v) => `${v.toFixed(1)} GiB`;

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
function refusalNote(view) {
  const shapes = view?.refused_shapes ?? [];
  if (!shapes.length) return '';
  return ` This template refuses ${shapes.length === 1 ? 'a message shape' : 'some message shapes'}`
    + ` — requests of that shape will fail: ${shapes.join('; ')}`;
}

// The server's prefix-stability lint (plan W3): a template whose next turn
// does not extend this turn's prompt costs every turn its prompt cache.
// A warning, never a block: the template still works, just slowly.
function engineGapNote(view) {
  // gguf only: method calls llama-server's own template engine lacks. Each is
  // a 500 only on the request whose input reaches it, so the template looks
  // fine until then -- which is why the server reports it on every read.
  const gaps = view?.engine_gaps ?? [];
  if (!gaps.length) return '';
  return ` llama-server cannot run part of this template, and a request that reaches it fails: ${gaps.join('; ')}.`;
}

function stabilityNote(view) {
  if (view?.prefix_stable !== false) return '';
  return ` This template breaks multi-turn prompt caching: ${view.prefix_note}.`;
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
    parts.push(`keep prior thinking (default ${dLabel}${scope})`);
  }
  return parts;
}

// `thinking.template` names the copy the controls were read from: the load's
// own ladder picks it, so a jinja beside the weights outranks a GGUF's
// embedded template here exactly as it does at spawn.
function thinkingSummary(thinking) {
  if (!thinking) return 'Thinking controls: unknown (no template to judge).';
  const from = thinking.template ? ` (from ${thinking.template})` : '';
  return `Thinking controls${from}: ${thinkingParts(thinking).join('; ')}.`;
}

function isTemplateVariant(src) {
  return src?.provenance === 'heylook variant' || src?.provenance === 'bundled variant';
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

function buildChatTemplatePanel({ model, draft, onDraftChange, onChanged, onReload }) {
  const statusEl = createEl('div', { class: 'cfg-tmpl__status', role: 'status' });
  const originEl = createEl('div', { class: 'cfg-tmpl__origin muted small' });
  const areaId = `cfg-tmpl-${model.id}`.replace(/[^a-zA-Z0-9_-]/g, '-');
  const titleId = `${areaId}-sheet-title`;
  // Disabled until the FIRST SUCCESSFUL render, which is the only thing that
  // knows whether this model's template is writable -- or what it currently
  // says.
  const area = createEl('textarea', {
    class: 'cfg-tmpl__body cfg-tmpl-sheet__input', id: areaId, spellcheck: 'false',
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
    createEl('option', { value: '' }, ['Keep thinking: auto']),
    createEl('option', { value: 'true' }, ['Keep thinking: on']),
    createEl('option', { value: 'false' }, ['Keep thinking: off']),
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

  const fmtDelta = (n, unit) => {
    if (n == null) return null;
    if (n === 0) return `±0 ${unit}`;
    return `${n > 0 ? '+' : ''}${n} ${unit}`;
  };

  const syncEditRawLabel = () => {
    const dirty = eol(area.value) !== eol(serverText) && Boolean(draft[TMPL_DRAFT]);
    editRawBtn.textContent = dirty ? 'Edit raw Jinja (Unsaved)…' : 'Edit raw Jinja…';
    editRawBtn.classList.toggle('cfg-tmpl__edit-raw--dirty', dirty);
  };

  const syncPickerUi = () => {
    const src = selectedSource;
    pickerSummaryEl.textContent = src?.summary || '';
    pickerSummaryEl.hidden = !src?.summary;
    const canApply = isTemplateVariant(src) && !src.in_force && !area.disabled;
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
      if (editorDialog?.open) editorDialog.close('close');
    });
    editorDialog = createEl('dialog', {
      class: 'cfg-tmpl-sheet',
      closedby: 'closerequest',
      'aria-labelledby': titleId,
    }, [
      createEl('header', { class: 'cfg-tmpl-sheet__head' }, [
        closeBtn,
        createEl('h2', { id: titleId, class: 'cfg-tmpl-sheet__title' }, ['Edit raw Jinja']),
        saveBtn,
      ]),
      sheetStatusEl,
      area,
    ]);
    editorDialog.addEventListener('cancel', () => {
      // Allow Escape inside the dialog to close the sheet without discarding the draft.
    });
    document.body.append(editorDialog);
    return editorDialog;
  };

  const openEditorSheet = () => {
    const dlg = ensureEditorDialog();
    syncDirty();
    if (!dlg.open && typeof dlg.showModal === 'function') dlg.showModal();
    else dlg.setAttribute('open', '');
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
        ? 'Keep thinking: auto (on)'
        : (def === false ? 'Keep thinking: auto (off)' : 'Keep thinking: auto');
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
    if (view.override_present) bits.push('override on disk');
    const sources = view.sources ?? [];
    currentSources = sources;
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
      createEl('option', { value: src.source }, [`${src.source}${src.in_force ? ' (in force)' : ''}`])));
    const preferred = sources.find((s) => s.in_force) ?? sources[0] ?? null;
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
    sourcesEl.replaceChildren(...sources.map((src) => {
      const facts = [src.provenance + (src.download_commit ? ` @${src.download_commit.slice(0, 8)}` : ''),
        src.sha256.slice(0, 12)];
      if (src.prefix_stable === false) facts.push(`breaks prompt caching: ${src.prefix_note}`);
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
          const reduced = typeof window !== 'undefined'
            && window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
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
        createEl('span', { class: 'cfg-tmpl__source-name' },
          [src.source + (src.in_force ? ' (in force)' : '')]),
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
      if (!src || !isTemplateVariant(src) || src.in_force || area.disabled) return;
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
    const inForce = currentSources.find((s) => s.in_force);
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
      if (editorDialog?.open) editorDialog.close('close');
      editorDialog?.remove();
      editorDialog = null;
    },
  };
}

function buildFitMeter({ model, overrides, onGate }) {
  const rowsEl = createEl('div', { class: 'cfg-fit__rows' });
  // The observed line (design §5's closing loop): once the model is LOADED,
  // show what it actually holds resident -- the user sees how good the
  // sizing above was and learns whether to trust it. Distinctly labelled
  // measured-after-load; best-effort (the fit rows stand alone without it).
  const observedEl = createEl('div', { class: 'cfg-fit__row cfg-fit__observed', hidden: true });
  // role=status: the verdict flips live as fields are edited -- announced,
  // not just shown (DESIGN.md §7).
  const verdictEl = createEl('div', { class: 'cfg-fit__verdict', role: 'status' });
  const el = createEl('section', { class: 'cfg-section cfg-fit' }, [
    createEl('h3', { class: 'cfg-section__title' }, ['Memory fit']),
    rowsEl, observedEl, verdictEl,
  ]);

  let observedCtl = null;
  async function refreshObserved() {
    if (!model.loaded) return;
    observedCtl?.abort();
    observedCtl = new AbortController();
    try {
      // force_refresh: the metrics snapshot is 30s-cached, and right after a
      // (re)load the cached entry predates it -- the one moment this line
      // exists for is exactly when the cache is wrong.
      const metrics = await api.systemMetrics(true, { signal: observedCtl.signal });
      const reading = metrics?.models?.[model.id];
      const mb = reading?.memory_mb;
      // Null is unknown (gguf: the process footprint was unreadable); an
      // older server sent 0.0 for a failed measurement. Neither is a reading.
      if (!mb) return;
      // Built by the same row() helper as the estimate rows above, so a
      // restyle can't silently fork this line's markup. memory_source says
      // what was measured: gguf's own llama-server process, or on MLX the
      // whole server's Metal memory, which is not this model's alone.
      observedEl.replaceChildren(
        ...row('Resident now', gib(mb / 1024), reading.memory_source ?? 'measured after load').children);
      observedEl.hidden = false;
    } catch { /* stays hidden */ }
  }

  const row = (label, value, note) => createEl('div', { class: 'cfg-fit__row' }, [
    createEl('span', { class: 'cfg-fit__label' }, [label]),
    createEl('span', { class: 'cfg-fit__value' }, [value]),
    note ? createEl('span', { class: 'muted small' }, [note]) : null,
  ]);

  function render(r) {
    const rows = [row('Weights', gib(r.weights_gb))];
    for (const note of r.sizing_notes) {
      rows.push(createEl('div', { class: 'cfg-fit__note muted small' }, [note]));
    }
    if (r.working_set_gb != null) {
      rows.push(row('Metal working set', gib(r.working_set_gb),
        r.hard_working_set ? 'hard limit — MLX refuses above it'
          : 'advisory — llama.cpp pages past it'));
    }
    if (r.kv_headroom_gb != null) {
      const kv = row('Headroom for KV', gib(r.kv_headroom_gb));
      if (r.kv_headroom_gb < 0) kv.classList.add('cfg-fit__row--danger');
      rows.push(kv);
    }
    rows.push(row('Reclaimable RAM', gib(r.reclaimable_gb),
      'total − anonymous − wired'));
    const workerWs = r.lines.find((l) => l.ceiling === 'worker_metal_working_set');
    if (workerWs) {
      const wRow = row(
        'Worker Metal working set',
        `${gib(workerWs.need_gb)} / ${gib(workerWs.have_gb)}`,
        workerWs.note || 'remote rank 1 Metal working set'
      );
      if (workerWs.verdict === 'fail') wRow.classList.add('cfg-fit__row--danger');
      rows.push(wRow);
    }
    rowsEl.replaceChildren(...rows);

    const pieces = [];
    const ws = r.lines.find((l) => l.ceiling === 'metal_working_set');
    const ram = r.lines.find((l) => l.ceiling === 'reclaimable_ram');
    const buf = r.lines.find((l) => l.ceiling === 'metal_max_buffer');
    if (workerWs && workerWs.verdict === 'fail') {
      const over = gib(workerWs.need_gb - workerWs.have_gb);
      pieces.push(
        `Worker slice exceeds ${workerWs.note || 'worker Metal working set'} by ${over} `
        + `(needs ${gib(workerWs.need_gb)}, has ${gib(workerWs.have_gb)}).`
      );
    }
    if (ram?.verdict === 'fail') {
      // A LOADED model is itself holding the memory this line measures
      // against, so the counterfactual "could this be loaded" is depressed by
      // exactly the model asking the question -- and the panel said "Won't
      // fit" about a model that was running at the time. Reclaimable is
      // total minus anonymous minus wired, and Metal wires a resident model's
      // working set, so its own bytes are subtracted from the figure. Say
      // what is true instead; the other ceilings are unaffected and still
      // render. (The Load gate below already ignores the verdict when loaded,
      // so nothing downstream changes.)
      pieces.push(model.loaded
        ? `Loaded now, so this model's own memory is excluded from the `
          + `~${gib(ram.have_gb)} reclaimable figure — unload it to see what a `
          + `fresh load would find.`
        : `Won't fit: needs ${gib(ram.need_gb)} (weights + headroom), `
          + `~${gib(ram.have_gb)} reclaimable.`);
    }
    if (ws && ws.verdict !== 'pass') {
      const over = gib(ws.need_gb - ws.have_gb);
      pieces.push(ws.verdict === 'fail'
        ? `Over the Metal working set by ${over} — MLX refuses above it.`
        : `Over the Metal working set by ${over} — llama.cpp will still load `
          + `this; Metal stops guaranteeing residency and you degrade into paging.`);
    }
    if (buf) pieces.push(`Weights exceed the ${gib(buf.have_gb)} per-allocation cap — ${buf.note}.`);
    // Server-derived (ram_fit.THIN_HEADROOM_GB): the model fits, but KV +
    // compute at full context have little room. Two consequences the reader
    // should hear before Load: heylook spawns with llama-server's own
    // micro-batch (slower prefill), and a decode-time Metal OOM is possible.
    // The micro-batch clause is gguf's alone (GGUFModelConfig.n_ubatch's
    // auto); ram_fit reports thin headroom for MLX too.
    if (r.headroom_thin && r.kv_headroom_gb != null) {
      pieces.push(`Thin headroom: ${gib(r.kv_headroom_gb)} left for KV + compute. `
        + (model.provider === 'gguf'
          ? `Spawns with llama-server's own micro-batch instead of heylook's larger auto one (slower prefill); `
          : '')
        + `a Metal out-of-memory at full context is possible.`);
    }

    verdictEl.className = `cfg-fit__verdict cfg-fit__verdict--${r.verdict}`;
    verdictEl.replaceChildren(
      pieces.length ? pieces.join(' ') : 'Fits.',
      // Server-gated actionability: non-null ONLY while iogpu.wired_limit_mb
      // is at its OS default AND either the working set is exceeded or the
      // headroom is thin. Present -> show verbatim.
      ...(r.sysctl_suggest_mb != null ? [createEl('div', { class: 'cfg-fit__sysctl' }, [
        'Raise the GPU wired limit: ',
        createEl('code', {}, [`sudo sysctl iogpu.wired_limit_mb=${r.sysctl_suggest_mb}`]),
        ' (resets at reboot; ',
        createEl('code', {}, ['scripts/gpu_wired_limit.sh install']),
        ' persists it). Restart the server afterwards so it sizes against the new ceiling.',
      ])] : []),
    );
    // Only a FAIL gates Load (gguf's over-WS is a warn by design), and a
    // loaded model is already past loading -- nothing to gate.
    onGate?.(r.verdict === 'fail' && !model.loaded
      ? 'Does not fit memory (see the Configure panel)' : null);
  }

  let ctl = null;
  async function refresh() {
    ctl?.abort();
    ctl = new AbortController();
    try {
      const report = await api.adminModelFit(
        model.id, { config_overrides: overrides() }, { signal: ctl.signal });
      render(report);
    } catch (err) {
      if (err.name === 'AbortError') return;
      // 422 = the server could not SIZE this model, and it says why. The
      // reason was hardcoded to "model_path does not exist" here, which was
      // the only 422 the route produced until v1.79.56 widened it to every
      // unsizeable report -- so an interrupted download that leaves a
      // config.json and no weights was told its path did not exist, when it
      // does. Render the server's reason; NEVER fall back to a client-side
      // guess about which one it was.
      verdictEl.className = 'cfg-fit__verdict';
      const why = err.detail?.error;
      verdictEl.textContent = (err.status === 422 && why)
        ? `fit unavailable — ${why}`
        : 'fit unavailable';
      rowsEl.replaceChildren();
      onGate?.(null);
    }
  }

  const scheduleRefresh = debounce(refresh, 300);
  const dispose = () => {
    scheduleRefresh.cancel();
    ctl?.abort();
    ctl = null;
    observedCtl?.abort();
    observedCtl = null;
  };
  return { el, refresh, refreshObserved, scheduleRefresh, dispose };
}

// Persistent MLX prefix snapshot control (heylook_prefix_snapshot_v1).
// Off (unset): prefix cache starts empty on load. On (prefix_snapshot_path set):
// preloads the saved KV/recurrent state into the prefix cache on load so the
// first turn matching that prefix skips prefill.
export function buildPrefixSnapshotPanel({ model, onSaved, onError }) {
  if (model.provider !== 'mlx') return null;
  if (model.engine?.embedding || model.engine?.audio) return null;
  if (readFact(model.engine?.cache?.reuse_mode) === 'uncached') return null;
  const observedSnap = readFact(model.engine?.decoding?.prefix_snapshot);
  const pinnedRaw = model.config?.prefix_snapshot_path
    || (typeof observedSnap === 'string' ? observedSnap : observedSnap?.filename)
    || null;
  const pinnedName = pinnedRaw ? String(pinnedRaw).split(/[\\/]/).pop() : null;
  let busy = false;

  const statusEl = createEl('div', { class: 'muted small' }, [
    pinnedName
      ? `On (${pinnedName}) — preloads this cached prefix when the model loads.`
      : 'Off — prefix cache starts empty on load. Run a prompt, then save it here to preload across restarts.',
  ]);
  const saveSnapBtn = createEl('button', {
    class: 'btn btn--sm',
    type: 'button',
    disabled: !model.loaded,
  }, [pinnedName ? 'Update snapshot from cache' : 'Save current prefix']);
  const offBtn = pinnedName
    ? createEl('button', { class: 'btn btn--sm', type: 'button' }, ['Turn off'])
    : null;
  const hintEl = !model.loaded
    ? createEl('span', { class: 'muted small' }, ['Load this model and run a prompt first.'])
    : null;

  const setBusy = (next) => {
    busy = next;
    saveSnapBtn.disabled = next || !model.loaded;
    if (offBtn) offBtn.disabled = next;
  };

  let panelEl = null;

  saveSnapBtn.addEventListener('click', async () => {
    if (busy || !model.loaded) return;
    setBusy(true);
    try {
      const res = await api.adminSavePrefixSnapshot(model.id, {
        filename: pinnedName || 'prefix_snapshot.safetensors',
        pin: true,
      });
      if (panelEl && !panelEl.isConnected) return;
      const note = `Saved ${res.filename} (${res.tokens} tok, ${formatBytes(res.file_bytes)})`
        + (res.pinned ? ' — will preload on next load.' : '.');
      if (res.model) onSaved(res.model, note);
      else statusEl.textContent = note;
    } catch (err) {
      if (panelEl && !panelEl.isConnected) return;
      onError(`Prefix snapshot failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  });

  if (offBtn) {
    offBtn.addEventListener('click', async () => {
      if (busy) return;
      setBusy(true);
      try {
        const res = await api.adminUpdateModel(model.id, {
          config: { prefix_snapshot_path: null },
        });
        if (panelEl && !panelEl.isConnected) return;
        onSaved(res.model, 'Prefix snapshot turned off — cache will start empty on next load.');
      } catch (err) {
        if (panelEl && !panelEl.isConnected) return;
        onError(`Could not turn off prefix snapshot: ${err.message}`);
      } finally {
        setBusy(false);
      }
    });
  }

  panelEl = createEl('details', { class: 'cfg-section', open: Boolean(pinnedName) }, [
    createEl('summary', { class: 'cfg-section__title' }, [
      pinnedName ? `Prefix snapshot · on (${pinnedName})` : 'Prefix snapshot · off',
    ]),
    statusEl,
    createEl('div', { class: 'cfg-actions' }, [saveSnapBtn, offBtn, hintEl]),
  ]);
  return panelEl;
}

// createModelConfigEditor({ model, fields, draft, initialNote, onError,
//                            onSaved, onReload, onReset, onFitGate, onDraftChange })
//
// - model:  the AdminModelResponse row (id, provider, loaded, config,
//           stale_reload_fields, ...). stale_reload_fields is SERVER truth
//           ("saved but the loaded process still runs the old value") and is
//           what re-arms the Reload offer on every rebuild -- panel-local
//           state cannot survive a remount, and a client-side copy of this
//           fact drifts (it did).
// - onDraftChange: fires whenever the template panel writes or clears its
//           reserved draft key -- from render() and commit() as well as from
//           typing, so it CAN fire after the caller's page is torn down (an
//           unaborted GET landing late, a PUT that rejects). A consumer that
//           acts on process-global state must tolerate that; createUnloadGuard
//           does it for you.
// - fields: the option schema's field list for model.provider (ui:"hidden"
//           fields are filtered here, so callers pass the schema verbatim)
// - draft:  caller-owned {fieldName: rawControlValue} of unsaved edits; the
//           editor mutates it so a page re-render can rebuild without loss
// - initialNote: one-shot status text to show (and announce) after mounting
//           -- the save outcome survives the post-save rebuild through it
// - onError(msg): route a failure to the page's status area (page invariant:
//           errors have ONE home)
// - onSaved(updatedModel, noteText): the PATCH landed; caller swaps its row
//           model, re-renders (this editor is REBUILT -- do nothing after),
//           and hands noteText to the rebuilt panel as initialNote
// - onReload(): caller runs its unload + warm-load cycle (armed-confirmed)
// - onReset(): drafts were dropped; caller rebuilds the panel from saved state
//
// The returned { el, announce } contract: caller invokes announce() AFTER
// appending el to the document -- a live region only announces text written
// into an already-mounted node, so baking the note into the initial DOM
// would render it silent to assistive tech.
// - onFitGate(reason|null): optional -- the fit meter's Load gate. A non-null
//           reason means the model FAILS fit (MLX over the working set, or
//           reclaimable RAM on either provider) and the page should disable
//           its Load affordance with that reason; null lifts the gate
//           (including on fit-unavailable -- never block on missing info).
export function createModelConfigEditor({ model, fields: allFields, draft, initialNote, onError, onSaved, onReload, onReset, onFitGate, onDraftChange, onTemplateChanged }) {
  const fields = allFields.filter((f) => !isHidden(f));
  const idPrefix = `mcfg-${model.id.replace(/[^a-zA-Z0-9_-]/g, '-')}`;
  // Editor-local baseline (what dirty is measured against). A copy of the
  // model's saved config at build time (models.js rebuilds the panel on save
  // with the fresh config from the PATCH response).
  const saved = { ...(model.config || {}) };
  let busy = false;

  const savedRaw = (field) => toControlValue(field, saved[field.name]);
  const currentRaw = (field) =>
    Object.hasOwn(draft, field.name) ? draft[field.name] : savedRaw(field);

  // Server-derived: which saved requires_reload values the loaded process
  // has not picked up yet. Drives the Reload offer across rebuilds/remounts.
  const staleFields = model.loaded ? (model.stale_reload_fields || []) : [];

  const noteEl = createEl('div', { class: 'cfg-note muted small', role: 'status' });
  const saveBtn = createEl('button', { class: 'btn btn--sm' }, ['Save']);
  const resetBtn = createEl('button', { class: 'btn btn--sm' }, ['Reset']);
  const reloadBtn = createEl('button', { class: 'btn btn--sm', hidden: !staleFields.length }, ['Reload now']);

  const dirtyFields = () =>
    fields.filter((f) => Object.hasOwn(draft, f.name) && draft[f.name] !== savedRaw(f));

  // `pending` marks the "Changed: ..." line, so reverting every edit can clear
  // that line and only that line: any other note written here resets the mark.
  let notePending = false;
  const setNote = (text, pending = false) => { noteEl.textContent = text; notePending = pending; };

  // The pre-save note names what a save will DO, per effect class -- never a
  // reload cost for a live field (that lie trains the user to pay reloads for
  // changes already in effect), never silence about a field that needs one.
  const pendingNote = (dirty) => {
    const reload = dirty.filter((f) => f.effect === 'requires_reload').map((f) => f.name);
    const live = dirty.filter((f) => f.effect !== 'requires_reload').map((f) => f.name);
    const parts = [];
    if (reload.length) {
      parts.push(`${reload.join(', ')} — ${model.loaded
        ? 'needs a reload after save (the loaded model keeps running as-is)'
        : 'applies on next load'}`);
    }
    if (live.length) parts.push(`${live.join(', ')} — applies on save`);
    return `Changed: ${parts.join('; ')}.`;
  };

  const syncSaveState = () => {
    const dirty = dirtyFields();
    saveBtn.disabled = busy || dirty.length === 0;
    resetBtn.disabled = busy || dirty.length === 0;
    if (dirty.length) setNote(pendingNote(dirty), true);
    else if (notePending) setNote('');
  };

  // Candidate config for the fit meter: the dirty fields' PARSED values over
  // the stored config (null = reset, the PATCH spelling). Unparseable drafts
  // are skipped -- the meter answers for the closest well-formed candidate
  // rather than going blank on every half-typed number.
  const fitOverrides = () => {
    const overrides = {};
    for (const field of dirtyFields()) {
      const { value, error } = parseControlValue(field, draft[field.name]);
      if (!error) overrides[field.name] = value;
    }
    return overrides;
  };
  const fitMeter = buildFitMeter({ model, overrides: fitOverrides, onGate: onFitGate });
  const chatTemplate = buildChatTemplatePanel({ model, draft, onDraftChange, onChanged: onTemplateChanged, onReload });

  const onEdit = (name, rawValue) => {
    draft[name] = rawValue;
    syncSaveState();
    fitMeter.scheduleRefresh();
  };

  async function save() {
    const dirty = dirtyFields();
    if (busy || !dirty.length) return;

    const config = {};
    const sentRaw = new Map();
    for (const field of dirty) {
      sentRaw.set(field.name, draft[field.name]);
      const { value, error } = parseControlValue(field, draft[field.name]);
      if (error) { onError(`Not saved -- ${error}`); return; }
      // null both clears a set key and is skipped for a never-set one; the
      // backend treats null as "remove the key", so sending it is harmless
      // either way and simpler than distinguishing.
      config[field.name] = value;
    }

    busy = true;
    saveBtn.textContent = 'Saving…';
    syncSaveState();
    try {
      const result = await api.adminUpdateModel(model.id, { config });
      const reloadNeeded = result.reload_required_fields || [];
      // Only drop draft keys that were not edited again while the save was in flight (FB-82).
      for (const field of dirty) {
        if (draft[field.name] === sentRaw.get(field.name)) delete draft[field.name];
      }
      const parts = ['Saved.'];
      if (reloadNeeded.length) {
        parts.push(model.loaded
          ? `Takes effect on reload: ${reloadNeeded.join(', ')}.`
          : `Applies on next load: ${reloadNeeded.join(', ')}.`);
      }
      if (result.warning) parts.push(result.warning);
      // The page swaps the row model and REBUILDS this panel (so the row's
      // reload marker and chip actually repaint); the rebuilt panel restores
      // the outcome via initialNote and the response's stale_reload_fields.
      onSaved(result.model, parts.join(' '));
      return;
    } catch (err) {
      onError(`Save failed: ${err.message}`);
    }
    busy = false;
    saveBtn.textContent = 'Save';
    syncSaveState();
  }

  saveBtn.addEventListener('click', save);
  resetBtn.addEventListener('click', () => {
    // Revert the form to persisted values: drop the drafts and let the page
    // rebuild the panel from the saved config.
    for (const f of fields) delete draft[f.name];
    onReset();
  });
  // Armed confirm (the danger-zone grammar): a reload on a big model is
  // minutes of disk I/O, so the first click arms rather than fires.
  armedConfirm(reloadBtn, () => { reloadBtn.hidden = true; onReload(); }, 'Confirm reload?');

  // --- layout: a strict PARTITION of the field set. `fixed` wins over
  // `advanced` (a load_time_only field must render disabled-with-reason
  // exactly once, never twice with a duplicate id), and the Advanced title
  // only claims a reload when every field in it actually requires one --
  // stamping "(requires reload)" over a live field would be the exact lie
  // pendingNote exists to avoid.
  const fixed = fields.filter((f) => f.effect === 'load_time_only');
  const advanced = fields.filter((f) => f.ui === 'advanced' && f.effect !== 'load_time_only');
  const live = fields.filter((f) => LIVE_EFFECTS.has(f.effect) && f.ui !== 'advanced');
  const reload = fields.filter((f) => f.effect === 'requires_reload' && f.ui !== 'advanced');
  const categorized = new Set([...fixed, ...advanced, ...live, ...reload]);
  const other = fields.filter((f) => !categorized.has(f));

  const rows = (list) => list.map((f) => fieldRow(f, currentRaw(f), idPrefix, onEdit,
    model.engine?.settings?.[f.name] ?? null));

  const children = [fitMeter.el];
  if (live.length) {
    children.push(sectionEl('Applies immediately', null, rows(live)));
  }
  if (reload.length) {
    children.push(sectionEl(
      'Requires reload',
      model.loaded
        ? "Saved to the model's model.heylook.toml now; the loaded model keeps running as-is until reloaded."
        : "Saved to the model's model.heylook.toml; applies when the model loads.",
      rows(reload),
    ));
  }
  if (advanced.length) {
    const allReload = advanced.every((f) => f.effect === 'requires_reload');
    children.push(createEl('details', { class: 'cfg-section' }, [
      createEl('summary', { class: 'cfg-section__title' },
        [allReload ? 'Advanced (requires reload)' : 'Advanced']),
      ...rows(advanced),
    ]));
  }
  if (fixed.length) {
    children.push(sectionEl('Fixed for this process', null, rows(fixed)));
  }
  if (other.length) {
    children.push(sectionEl('Other', null, rows(other)));
  }
  if (children.length === 1) { // only the fit meter -- no editable sections
    children.push(createEl('div', { class: 'muted small' },
      [`No editable options for provider "${model.provider}".`]));
  }
  const prefixSnapEl = buildPrefixSnapshotPanel({ model, onSaved, onError });
  // Appended after the emptiness check on purpose: this is not an "editable
  // option" in the schema sense, and counting it would suppress the
  // no-options message for every provider that has none.
  if (prefixSnapEl) children.push(prefixSnapEl);
  children.push(chatTemplate.el);

  children.push(createEl('div', { class: 'cfg-actions' }, [saveBtn, resetBtn, reloadBtn, noteEl]));

  syncSaveState();
  fitMeter.refresh(); // first paint; needs no DOM, lands whenever it lands
  fitMeter.refreshObserved(); // loaded models also show the measured resident line
  // The mount note: the save outcome carried across the rebuild, or the
  // standing server-derived reload reminder. Written by announce() AFTER the
  // caller mounts the element, so the live region actually announces it.
  const mountNote = initialNote
    || (staleFields.length ? `Saved changes pending reload: ${staleFields.join(', ')}.` : '');
  return {
    el: createEl('div', { class: 'model-config' }, children),
    announce: () => { if (mountNote && !noteEl.textContent) setNote(mountNote); },
    dispose: () => {
      fitMeter.dispose();
      chatTemplate.dispose();
    },
  };
}
