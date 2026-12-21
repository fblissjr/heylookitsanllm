// Pure controlled, bag-bound Generation / Sampler settings panel.
//
// Takes an explicit SettingsBag (createSettingsBag() from js/settings.js) so
// Chat, Loom, and any future workbench share one UI implementation with zero
// module-global state crosstalk.

import { createEl } from '../../js/utils.js';
import { createKnobHelpTrigger } from './knob-help.js';
import {
  PARAM_META,
  createSettingsBag,
  keyOffered,
  defaultText,
  thinkingChoice,
  defaultOnDepthLevel,
  isThinkingOff,
} from '../../js/settings.js';

const STARTER_PRESET_SLUGS = [
  'vendor-default',
  'vision-extract-direct',
  'precise-code-json',
  'creative-polished-fast',
  'creative-anti-cliche-xtc',
  'creative-storyteller-capped',
];

const SMALL_THINKING_CAP = 64;
const SOURCE_LABEL = {
  model: 'model file default',
  vendor: 'vendor default',
  default: 'heylook default',
};

// Track Advanced <details> open state per bag so each applet remembers its
// own disclosure state across drawer repaints without leaking across applets.
const advancedOpenByBag = new WeakMap();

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

function budgetNote(thinking, value, defaultVal) {
  const notes = [];
  if (value === 0) {
    notes.push('Uncapped (overrides any model default).');
  } else if (typeof value === 'number' && value > 0 && value < SMALL_THINKING_CAP) {
    notes.push(`Thinking stops after ${value} token${value === 1 ? '' : 's'}.`);
  } else if (value == null && defaultVal != null) {
    notes.push('Enter 0 to uncap.');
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

function formatUnsetLabel(shown) {
  return shown ? `Default (${shown})` : 'Default';
}

function tristateDefaultText(rawFallback, meta) {
  if (rawFallback === true) return meta?.defaultTrueLabel ?? defaultText(true);
  if (rawFallback === false) return meta?.defaultFalseLabel ?? defaultText(false);
  return defaultText(rawFallback);
}

function bindDepthControl(bag, key, lookup, thinking, idPrefix) {
  const depth = thinking?.depth ?? null;
  const values = depth?.values ?? [];
  const fallback = lookup(key) ?? depth?.default ?? null;
  const autoLabel = formatUnsetLabel(fallback);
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
    else if (v === 'off') bag.setMany({ enable_thinking: false, reasoning_effort: null });
    else if (v === 'on') bag.setMany({ enable_thinking: true, reasoning_effort: defaultIsOff ? fallbackOnLevel : null });
    else bag.setMany({ ...(sw ? { enable_thinking: true } : {}), reasoning_effort: v.slice('level:'.length) });
  });
  return sel;
}

function bindControl(bag, key, meta, lookup, thinking, caps, describe, idPrefix) {
  if (meta.type === 'thinking') return bindThinkingControl(bag, lookup, thinking, caps, idPrefix);
  if (meta.type === 'depth') return bindDepthControl(bag, key, lookup, thinking, idPrefix);
  if (meta.type === 'tristate') {
    const rawFallback = lookup(key) ?? (key === 'preserve_thinking' ? thinking?.preserve_thinking?.default ?? null : null);
    const shown = tristateDefaultText(rawFallback, meta);
    const sel = createEl('select', { id: `${idPrefix}-${key}`, class: 'input' }, [
      createEl('option', { value: '' }, [formatUnsetLabel(shown)]),
      createEl('option', { value: 'true' }, [meta.trueLabel ?? 'On']),
      createEl('option', { value: 'false' }, [meta.falseLabel ?? 'Off']),
    ]);
    const stored = bag.get(key);
    sel.value = stored === true ? 'true' : (stored === false ? 'false' : '');
    sel.addEventListener('change', () => {
      bag.set(key, sel.value === 'true' ? true : (sel.value === 'false' ? false : null));
    });
    return sel;
  }
  if (meta.type === 'select') {
    const shown = describe(key) ?? (key === 'thinking_loop_guard' ? 'off' : null);
    const sel = createEl('select', { id: `${idPrefix}-${key}`, class: 'input' }, [
      createEl('option', { value: '' }, [formatUnsetLabel(shown)]),
      ...meta.options.map((o) => createEl('option', { value: o }, [o])),
    ]);
    sel.value = bag.get(key) ?? '';
    sel.addEventListener('change', () => bag.set(key, sel.value || null));
    return sel;
  }
  if (meta.type === 'text') {
    // Stored as typed (a trailing newline can matter to the model); blank = unset.
    const area = createEl('textarea', {
      id: `${idPrefix}-${key}`, class: 'input settings-row__text', rows: 2,
      maxLength: meta.maxLength, placeholder: meta.placeholder, value: bag.get(key) ?? '',
    });
    const commit = () => {
      const next = area.value.trim() ? area.value : null;
      if (next !== bag.get(key)) bag.set(key, next);
    };
    area.addEventListener('input', commit);
    area.addEventListener('change', commit);
    return area;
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
  bag = createSettingsBag(),
  caps = [],
  scope = null,
  modelDefaults = {},
  samplerDefaults = null,
  samplerSources = null,
  thinking = null,
  requestFields = null,
  presets = null,
  onApplyPreset = null,
  disabled = false,
  idPrefix = 'set',
  provider = null,
  hasDrafter = false,
  // Keys this surface does not send (Loom has no thinking-opener wiring).
  omit = null,
} = {}) {
  const rows = { thinking: [], core: [], advanced: [] };
  const controls = [];
  const model = { caps, thinking };

  const lookup = (key) => {
    if (key === 'enable_thinking') return caps.includes('thinking') ? (modelDefaults[key] ?? null) : null;
    if (!samplerDefaults) return modelDefaults[key] ?? null;
    return samplerDefaults[key] ?? null;
  };
  const describe = (key) => defaultText(lookup(key));
  const sourceOf = (key) => (describe(key) !== null ? SOURCE_LABEL[samplerSources?.[key]] ?? null : null);
  const effective = (key) => {
    const raw = bag.get(key);
    return raw !== null && raw !== undefined ? raw : lookup(key);
  };
  const warnText = (key) => {
    if (key === 'min_p' || key === 'top_n_sigma') {
      const val = effective(key);
      const userTopK = bag.get('top_k');
      const userTopP = bag.get('top_p');
      if (val != null && Number(val) > 0 && (
        (userTopK != null && Number(userTopK) > 0)
        || (userTopP != null && Number(userTopP) < 1)
      )) {
        return 'Also clipped by your Top-p / Top-k overrides; reset them or set Top-p 1 and Top-k 0 to use this alone.';
      }
      return null;
    }
    if (key === 'layer_contrast') {
      const val = effective('layer_contrast');
      if (hasDrafter && val != null && Number(val) > 0) {
        return 'Disables speculative drafting on this model (slower decode).';
      }
      return null;
    }
    if (key === 'max_tokens') {
      const maxTok = effective('max_tokens');
      const budget = effective('thinking_budget_tokens');
      if (!thinkingOff() && maxTok != null && Number(maxTok) <= 2048 && !(budget != null && Number(budget) > 0)) {
        const canCapBudget = caps.includes('thinking_budget') && thinking?.budget?.enforced !== false;
        return canCapBudget
          ? 'Thinking shares Max tokens — set a Thinking token cap so thinking cannot use the whole reply.'
          : 'Thinking shares Max tokens — raise Max tokens or lower thinking depth so thinking cannot use the whole reply.';
      }
      return null;
    }
    return null;
  };

  for (const [key, meta] of Object.entries(PARAM_META)) {
    if (meta.foldedInto) continue;
    if (Array.isArray(omit) && omit.includes(key)) continue;
    const keys = [key, ...Object.entries(PARAM_META)
      .filter(([, m]) => m.foldedInto === key).map(([k]) => k)];
    if (!keys.some((k) => keyOffered(k, model))) continue;
    if (Array.isArray(requestFields) && !keys.some((k) => requestFields.includes(k))) continue;
    const control = bindControl(bag, key, meta, lookup, thinking, caps, describe, idPrefix);
    const noteText = meta.type === 'thinking' ? () => thinkingNote(thinking)
      : key === 'thinking_budget_tokens' ? () => budgetNote(thinking, bag.get(key), lookup(key))
      : key === 'xtc_probability' && provider === 'gguf'
        ? () => 'GGUF uses coin-flip XTC and applies it inside thinking too (unlike MLX).'
      : key === 'preserve_thinking' && thinking?.preserve_thinking?.scope === 'tool_calls'
        ? () => `${meta.note} This template only toggles replay on tool-call turns.`
      : () => meta.note ?? null;
    const noteEl = createEl('span', { class: 'settings-row__note muted small' });
    const warnEl = createEl('span', { class: 'settings-row__warn small', hidden: true });
    const sourceEl = createEl('span', { class: 'settings-row__note muted small' });
    const reset = createEl('button', {
      class: 'settings-row__reset',
      type: 'button',
      title: 'Back to the model default',
      'aria-label': `Reset ${meta.label} to the model default`,
    }, ['\u21ba']);
    const helpBtn = createKnobHelpTrigger(meta, { key });
    const labelContent = helpBtn
      ? createEl('span', { class: 'settings-row__label-line' }, [meta.label, helpBtn])
      : meta.label;
    const rowClass = `settings-row${meta.sub ? ' settings-row--sub' : ''}${meta.type === 'text' ? ' settings-row--text' : ''}`;
    const row = createEl('div', { class: rowClass }, [
      createEl('label', { for: control.id || `${idPrefix}-${key}` }, [labelContent, sourceEl, noteEl, warnEl]),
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
      const warn = warnText(key);
      warnEl.hidden = !warn;
      if (warnEl.textContent !== (warn ?? '')) warnEl.textContent = warn ?? '';
      if (key === 'thinking_budget_tokens') noteEl.title = budgetReason(thinking) ?? '';
      row.hidden = dependencyHidden(meta);
      return overridden;
    };
    control.addEventListener('change', () => { syncAll(); if (key === 'enable_thinking') syncDefaults(); });
    if ((control.tagName === 'INPUT' && control.type !== 'checkbox') || control.tagName === 'TEXTAREA') {
      control.addEventListener('input', syncAll);
    }
    reset.addEventListener('click', () => {
      bag.setMany(Object.fromEntries(keys.map((k) => [k, null])));
      if (meta.type === 'checkbox') control.checked = false;
      else control.value = '';
      syncAll();
      if (key === 'enable_thinking') syncDefaults();
    });
    controls.push({ key, meta, control, sync });
    rows[meta.section].push(row);
  }

  function thinkingOff() {
    return isThinkingOff(model, bag.raw(), { modelDefaults, samplerDefaults });
  }

  function dependencyHidden(meta) {
    if (meta.dependsOn && typeof meta.dependsOn === 'object') {
      for (const [depKey, cond] of Object.entries(meta.dependsOn)) {
        if (depKey === 'enable_thinking' && cond === true) {
          if (thinkingOff()) return true;
          continue;
        }
        const raw = bag.get(depKey);
        const eff = raw !== null && raw !== undefined ? raw : lookup(depKey);
        if (cond === '>0') {
          if (!(typeof eff === 'number' && Number.isFinite(eff) && eff > 0)) return true;
        } else if (typeof cond === 'boolean') {
          if (Boolean(eff) !== cond) return true;
        }
      }
      return false;
    }
    if (meta.sub && meta.section === 'thinking') return thinkingOff();
    return false;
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
      else if (meta.type === 'select' || meta.type === 'tristate') {
        const rawFallback = lookup(key) ?? (key === 'preserve_thinking' ? thinking?.preserve_thinking?.default ?? null : null);
        const shown = meta.type === 'tristate'
          ? tristateDefaultText(rawFallback, meta)
          : (defaultText(rawFallback) ?? (key === 'thinking_loop_guard' ? 'off' : null));
        const blank = control.querySelector('option[value=""]');
        if (blank) blank.textContent = formatUnsetLabel(shown);
      }
    }
  }

  const resetBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear all overrides']);
  resetBtn.addEventListener('click', () => {
    bag.reset();
    for (const { meta, control } of controls) {
      if (meta.type === 'checkbox') control.checked = false;
      else control.value = '';
    }
    syncAll();
    syncDefaults();
  });

  let quickGuide = null;
  if (Array.isArray(presets) && presets.length && typeof onApplyPreset === 'function') {
    const starterMatches = STARTER_PRESET_SLUGS
      .map((slug) => presets.find((p) => p?.external_key === `bundled:${slug}` || p?.name === slug))
      .filter(Boolean)
      .slice(0, 6);
    if (starterMatches.length) {
      quickGuide = createEl('details', { class: 'settings-quick-guide' }, [
        createEl('summary', {}, ['Quick Guide · Starter presets']),
        createEl('div', { class: 'settings-quick-guide__grid' },
          starterMatches.map((preset) => {
            const btn = createEl('button', {
              type: 'button',
              class: 'btn btn--sm btn--ghost settings-quick-guide__btn',
              title: preset.description || `Apply ${preset.name}`,
            }, [preset.name]);
            btn.addEventListener('click', () => onApplyPreset(preset));
            return btn;
          })),
      ]);
    }
  }

  const panel = createEl('div', { class: 'settings-panel' }, [
    createEl('h3', {}, ['Generation']),
    scope ? createEl('div', { class: 'settings-note muted small' }, [scope]) : null,
    quickGuide,
    ...rows.thinking,
    ...rows.core,
    advanced,
    resetBtn,
  ]);

  if (disabled) {
    for (const el of panel.querySelectorAll('input, select, textarea, button')) el.disabled = true;
    panel.append(createEl('div', { class: 'settings-note muted small' }, [
      'Sampling is fixed (greedy) here.',
    ]));
  }
  return panel;
}
