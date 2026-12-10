// Pure controlled, bag-bound Generation / Sampler settings panel.
//
// Takes an explicit SettingsBag (createSettingsBag() from js/settings.js) so
// Chat, Loom, and any future workbench share one UI implementation with zero
// module-global state crosstalk.

import { createEl } from '../../js/utils.js';
import {
  PARAM_META,
  defaultSettingsBag,
  keyOffered,
  defaultText,
  thinkingChoice,
  defaultOnDepthLevel,
  formatSteeringSummary,
} from '../../js/settings.js';

const STEERING_ZERO_EPS = 1e-6;
const SMALL_THINKING_CAP = 64;
const SOURCE_LABEL = {
  model: 'model file default',
  vendor: 'vendor default',
  default: 'heylook default',
};

// Track Advanced <details> open state per bag so each applet remembers its
// own disclosure state across drawer repaints without leaking across applets.
const advancedOpenByBag = new WeakMap();

function fmtSteeringNum(n) {
  const rounded = Number(Number(n).toFixed(3));
  return `${rounded >= 0 ? '+' : ''}${rounded}`;
}

function depthNote(thinking) {
  const notes = [];
  if (thinking?.template) {
    notes.push(thinking.origin === 'heylook_override'
      ? `Levels from ${thinking.template}, your override (Models page).`
      : `Levels from ${thinking.template}.`);
  }
  if (thinking?.depth?.changes_prefix) {
    notes.push('A change re-processes the whole conversation.');
  }
  return notes.join(' ') || null;
}

function budgetNote(thinking, value) {
  const notes = [];
  if (typeof value === 'number' && value < SMALL_THINKING_CAP) {
    notes.push(`Thinking stops after ${value} token${value === 1 ? '' : 's'}.`);
  }
  const budget = thinking?.budget;
  if (budget && budget.enforced !== true) notes.push('May not be enforced on this engine.');
  return notes.join(' ') || null;
}

function budgetReason(thinking) {
  const budget = thinking?.budget;
  return budget && budget.enforced !== true ? budget.reason ?? null : null;
}

function thinkingNote(thinking) {
  if (!thinking) return null;
  if (thinking.switch && !thinking.depth) {
    return `On/off only: ${thinking.template ?? 'the template'} defines no thinking depth.`;
  }
  return depthNote(thinking);
}

// Commit a typed field on EVERY `input` event (not only `change`): WebKit does
// not blur a field when a button is tapped, so values typed right before Save
// or Apply must already live in the bag.
function commitAsTyped(bag, input, key, parse) {
  const commit = () => {
    const v = input.value.trim();
    if (v === '' && input.validity?.badInput) return;
    const next = v === '' ? null : parse(v);
    if (next !== bag.get(key)) bag.set(key, next);
  };
  input.addEventListener('input', commit);
  input.addEventListener('change', commit);
}

function bindDepthControl(bag, key, lookup, thinking, idPrefix) {
  const depth = thinking?.depth ?? null;
  const values = depth?.values ?? [];
  const fallback = lookup(key) ?? depth?.default ?? null;
  const autoLabel = fallback ? `auto (${fallback})` : 'auto (template default)';
  const stored = bag.get(key) ?? null;
  if (depth?.unknown === 'verbatim') {
    const listId = `${idPrefix}-${key}-values`;
    const input = createEl('input', {
      id: `${idPrefix}-${key}`, class: 'input', type: 'text',
      placeholder: autoLabel, value: stored ?? '', maxLength: 32,
    });
    input.setAttribute('list', listId);
    input.suggestions = createEl('datalist', { id: listId },
      values.map((v) => createEl('option', { value: v })));
    commitAsTyped(bag, input, key, (v) => v);
    return input;
  }
  const canonical = stored === null ? '' : (depth?.aliases?.[stored] ?? stored);
  const sel = createEl('select', { id: `${idPrefix}-${key}`, class: 'input' }, [
    createEl('option', { value: '' }, [autoLabel]),
    ...values.map((v) => createEl('option', { value: v }, [v])),
  ]);
  sel.value = canonical;
  sel.addEventListener('change', () => bag.set(key, sel.value || null));
  return sel;
}

function bindThinkingControl(bag, lookup, thinking, caps, idPrefix) {
  const sw = caps.includes('thinking');
  const depth = caps.includes('reasoning_effort') ? (thinking?.depth ?? null) : null;
  if (!sw && depth?.unknown === 'verbatim') {
    return bindDepthControl(bag, 'reasoning_effort', lookup, thinking, idPrefix);
  }
  const off = new Set(depth?.off ?? []);
  const levels = (depth?.values ?? []).filter((v) => !off.has(v));
  const rawDefault = lookup('reasoning_effort') ?? depth?.default ?? null;
  const canonDefault = rawDefault === null ? null : (depth?.aliases?.[rawDefault] ?? rawDefault);
  const defaultIsOff = canonDefault !== null && off.has(canonDefault);
  const defaultLevel = canonDefault && levels.includes(canonDefault) ? canonDefault : null;
  const fallbackOnLevel = defaultOnDepthLevel(depth ? thinking : null);
  const known = lookup('enable_thinking');
  const described = (known === false || defaultIsOff)
    ? 'off'
    : (defaultLevel ?? (known === true ? 'on' : null));
  const option = (value, label) => createEl('option', { value }, [label]);
  const sel = createEl('select', { id: `${idPrefix}-enable_thinking`, class: 'input' }, [
    option('', `Default${described ? ` (${described})` : ''}`),
    sw ? option('off', 'Off') : null,
    sw && !defaultLevel ? option('on', 'On') : null,
    ...levels.map((v) => option(`level:${v}`, v === defaultLevel && known !== false ? `${v} (default)` : v)),
  ]);
  const choice = thinkingChoice(depth ? thinking : null, bag.raw());
  sel.value = choice === 'on' && defaultLevel ? `level:${defaultLevel}` : choice;
  sel.addEventListener('change', () => {
    const v = sel.value;
    if (v === '') bag.setMany({ enable_thinking: null, reasoning_effort: null });
    else if (v === 'off') bag.setMany({ enable_thinking: false });
    else if (v === 'on') bag.setMany({ enable_thinking: true, reasoning_effort: defaultIsOff ? fallbackOnLevel : null });
    else bag.setMany({ ...(sw ? { enable_thinking: true } : {}), reasoning_effort: v.slice('level:'.length) });
  });
  return sel;
}

function bindSteeringControl(bag, key, meta, steering, idPrefix) {
  const currentVal = bag.get(key);
  const axes = [...new Set([
    ...(Array.isArray(steering?.axes) ? steering.axes : []),
    ...Object.keys(currentVal ?? {}),
  ])];
  if (!axes.length) {
    const empty = createEl('div', { id: `${idPrefix}-${key}`, class: 'steering-control muted small' }, [
      'No steering axes configured.',
    ]);
    empty.resetControl = () => {};
    return empty;
  }
  const sliders = new Map();
  const readCurrent = () => {
    const next = {};
    for (const [ax, { slider }] of sliders.entries()) {
      const num = Number(slider.value);
      if (Number.isFinite(num) && Math.abs(num) >= STEERING_ZERO_EPS) {
        next[ax] = Number(num.toFixed(4));
      }
    }
    return Object.keys(next).length ? next : null;
  };
  const rows = axes.map((ax, idx) => {
    const initVal = Number(currentVal?.[ax] ?? 0);
    const sliderId = idx === 0 ? `${idPrefix}-${key}` : `${idPrefix}-${key}-${ax}`;
    const slider = createEl('input', {
      id: sliderId,
      class: 'steering-axis__slider',
      type: 'range',
      min: meta.min ?? -2,
      max: meta.max ?? 2,
      step: meta.step ?? 0.05,
      value: Number.isFinite(initVal) ? initVal : 0,
      'aria-label': `Steering ${ax}`,
    });
    const outEl = createEl('output', {
      class: 'steering-axis__val mono small',
      for: sliderId,
    }, [Math.abs(initVal) >= STEERING_ZERO_EPS ? fmtSteeringNum(initVal) : '0']);
    const onMove = () => {
      const n = Number(slider.value);
      outEl.textContent = Number.isFinite(n) && Math.abs(n) >= STEERING_ZERO_EPS ? fmtSteeringNum(n) : '0';
      bag.set(key, readCurrent());
    };
    slider.addEventListener('input', onMove);
    slider.addEventListener('change', onMove);
    sliders.set(ax, { slider, outEl });
    return createEl('div', { class: 'steering-axis-row' }, [
      createEl('span', { class: 'steering-axis__name small' }, [ax]),
      slider,
      outEl,
    ]);
  });
  const wrap = createEl('div', { class: 'steering-control', dataset: { key } }, rows);
  wrap.id = '';
  wrap.resetControl = () => {
    for (const { slider, outEl } of sliders.values()) {
      slider.value = '0';
      outEl.textContent = '0';
    }
  };
  return wrap;
}

function bindControl(bag, key, meta, lookup, thinking, caps, describe, steering, idPrefix) {
  if (meta.type === 'thinking') return bindThinkingControl(bag, lookup, thinking, caps, idPrefix);
  if (meta.type === 'depth') return bindDepthControl(bag, key, lookup, thinking, idPrefix);
  if (meta.type === 'steering') return bindSteeringControl(bag, key, meta, steering, idPrefix);
  if (meta.type === 'select') {
    const shown = describe(key);
    const sel = createEl('select', { id: `${idPrefix}-${key}`, class: 'input' }, [
      createEl('option', { value: '' }, [shown ? `auto (${shown})` : 'auto']),
      ...meta.options.map((o) => createEl('option', { value: o }, [o])),
    ]);
    sel.value = bag.get(key) ?? '';
    sel.addEventListener('change', () => bag.set(key, sel.value || null));
    return sel;
  }
  if (meta.type === 'checkbox') {
    const box = createEl('input', {
      id: `${idPrefix}-${key}`, type: 'checkbox', checked: bag.get(key) === true,
    });
    box.addEventListener('change', () => bag.set(key, box.checked ? true : null));
    return box;
  }
  const input = createEl('input', {
    id: `${idPrefix}-${key}`,
    class: 'input',
    type: 'number',
    min: meta.min,
    max: meta.max,
    step: meta.step,
    placeholder: describe(key) ?? meta.blank ?? 'auto',
    value: bag.get(key) ?? '',
  });
  commitAsTyped(bag, input, key, (v) => Number(v));
  return input;
}

export function createSettingsPanel({
  bag = defaultSettingsBag,
  caps = [],
  scope = null,
  modelDefaults = {},
  samplerDefaults = null,
  samplerSources = null,
  thinking = null,
  steering = null,
  requestFields = null,
  disabled = false,
  idPrefix = 'set',
} = {}) {
  const rows = { thinking: [], core: [], advanced: [] };
  const controls = [];
  const model = { caps, thinking, steering };

  const lookup = (key) => {
    if (key === 'enable_thinking') return caps.includes('thinking') ? (modelDefaults[key] ?? null) : null;
    if (!samplerDefaults) return modelDefaults[key] ?? null;
    return samplerDefaults[key] ?? null;
  };
  const describe = (key) => defaultText(lookup(key));
  const sourceOf = (key) => (describe(key) !== null ? SOURCE_LABEL[samplerSources?.[key]] ?? null : null);

  for (const [key, meta] of Object.entries(PARAM_META)) {
    if (meta.foldedInto) continue;
    const keys = [key, ...Object.entries(PARAM_META)
      .filter(([, m]) => m.foldedInto === key).map(([k]) => k)];
    if (!keys.some((k) => keyOffered(k, model))) continue;
    if (Array.isArray(requestFields) && !keys.some((k) => requestFields.includes(k))) continue;
    const control = bindControl(bag, key, meta, lookup, thinking, caps, describe, steering, idPrefix);
    const noteText = meta.type === 'thinking' ? () => thinkingNote(thinking)
      : key === 'thinking_budget_tokens' ? () => budgetNote(thinking, bag.get(key)) : () => meta.note ?? null;
    const noteEl = createEl('span', { class: 'settings-row__note muted small' });
    const sourceEl = createEl('span', { class: 'settings-row__note muted small' });
    const reset = createEl('button', {
      class: 'settings-row__reset',
      type: 'button',
      title: 'Back to the model default',
      'aria-label': `Reset ${meta.label} to the model default`,
    }, ['\u21ba']);
    const row = createEl('div', { class: `settings-row${meta.sub ? ' settings-row--sub' : ''}` }, [
      createEl('label', { for: control.id || `${idPrefix}-${key}` }, [meta.label, sourceEl, noteEl]),
      createEl('div', { class: 'settings-row__control' }, [control, control.suggestions ?? null, reset]),
    ]);
    const sync = () => {
      const sent = bag.samplerParams(model);
      const overridden = keys.some((k) => k in sent);
      row.classList.toggle('settings-row--overridden', overridden);
      reset.classList.toggle('settings-row__reset--on', overridden);
      const source = overridden ? null : (keys.map(sourceOf).find(Boolean) ?? null);
      sourceEl.hidden = !source;
      if (sourceEl.textContent !== (source ?? '')) sourceEl.textContent = source ?? '';
      const text = noteText();
      noteEl.hidden = !text;
      if (noteEl.textContent !== (text ?? '')) noteEl.textContent = text ?? '';
      if (key === 'thinking_budget_tokens') noteEl.title = budgetReason(thinking) ?? '';
      if (meta.sub) row.hidden = thinkingOff();
      return overridden;
    };
    control.addEventListener('change', () => { syncAll(); if (key === 'enable_thinking') syncDefaults(); });
    if ((control.tagName === 'INPUT' && control.type !== 'checkbox') || meta.type === 'steering') {
      control.addEventListener('input', syncAll);
    }
    reset.addEventListener('click', () => {
      bag.setMany(Object.fromEntries(keys.map((k) => [k, null])));
      if (typeof control.resetControl === 'function') control.resetControl();
      else if (meta.type === 'checkbox') control.checked = false;
      else control.value = '';
      syncAll();
      if (key === 'enable_thinking') syncDefaults();
    });
    controls.push({ key, meta, control, sync });
    rows[meta.section].push(row);
  }

  function thinkingOff() {
    const choice = thinkingChoice(thinking, bag.raw());
    if (choice === 'off') return true;
    if (choice !== '') return false;
    if (lookup('enable_thinking') === false) return true;
    const raw = lookup('reasoning_effort') ?? thinking?.depth?.default ?? null;
    const canon = raw === null ? null : (thinking?.depth?.aliases?.[raw] ?? raw);
    return canon !== null && (thinking?.depth?.off ?? []).includes(canon);
  }

  const advancedSummary = createEl('summary', {}, ['Advanced']);
  const advanced = rows.advanced.length
    ? createEl('details', { open: Boolean(advancedOpenByBag.get(bag)) }, [
      advancedSummary,
      createEl('div', {}, rows.advanced),
    ])
    : null;
  advanced?.addEventListener('toggle', () => { advancedOpenByBag.set(bag, advanced.open); });

  function syncAll() {
    let changedInAdvanced = 0;
    for (const { meta, sync } of controls) {
      if (sync() && meta.section === 'advanced') changedInAdvanced += 1;
    }
    advancedSummary.textContent = changedInAdvanced ? `Advanced · ${changedInAdvanced} changed` : 'Advanced';
  }
  syncAll();

  function syncDefaults() {
    for (const { key, meta, control } of controls) {
      if (meta.type === 'number') control.placeholder = describe(key) ?? meta.blank ?? 'auto';
      else if (meta.type === 'select') {
        const shown = describe(key);
        const blank = control.querySelector('option[value=""]');
        if (blank) blank.textContent = shown ? `auto (${shown})` : 'auto';
      }
    }
  }

  const resetBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear all overrides']);
  resetBtn.addEventListener('click', () => {
    bag.reset();
    for (const { meta, control } of controls) {
      if (typeof control.resetControl === 'function') control.resetControl();
      else if (meta.type === 'checkbox') control.checked = false;
      else control.value = '';
    }
    syncAll();
    syncDefaults();
  });

  const panel = createEl('div', { class: 'settings-panel' }, [
    createEl('h3', {}, ['Generation']),
    scope ? createEl('div', { class: 'settings-note muted small' }, [scope]) : null,
    ...rows.thinking,
    ...rows.core,
    advanced,
    resetBtn,
  ]);

  if (disabled) {
    for (const el of panel.querySelectorAll('input, select, button')) el.disabled = true;
    panel.append(createEl('div', { class: 'settings-note muted small' }, [
      'Sampling is fixed (greedy) here.',
    ]));
  }
  return panel;
}

export { createSettingsPanel as buildSettingsPanel, formatSteeringSummary };
