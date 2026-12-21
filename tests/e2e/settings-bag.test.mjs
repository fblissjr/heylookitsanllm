// Unit tests for isolated SettingsBag + createSettingsPanel (zero crosstalk
// across applets) and core/server.js reactive store deduplication/residency.

import assert from 'node:assert/strict';
import test from 'node:test';

class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = new Map();
    this.listeners = new Map();
    this.dataset = {};
    this.style = {};
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.id = '';
    this.type = '';
    this.value = '';
    this.placeholder = '';
    this.textContent = '';
    this.classList = {
      _set: new Set(),
      toggle(name, force) {
        const on = force === undefined ? !this._set.has(name) : Boolean(force);
        if (on) this._set.add(name); else this._set.delete(name);
      },
      contains(name) { return this._set.has(name); },
    };
  }
  set className(v) { this.classList._set = new Set(String(v).split(/\s+/).filter(Boolean)); }
  get className() { return [...this.classList._set].join(' '); }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.get(k); }
  append(...kids) {
    for (const k of kids) {
      if (typeof k === 'string') this.textContent += k;
      else if (k) this.children.push(k);
    }
  }
  addEventListener(type, fn) {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  dispatch(type) {
    for (const fn of this.listeners.get(type) ?? []) fn({ target: this });
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  querySelectorAll(sel) {
    const out = [];
    const match = (el) => {
      if (sel.startsWith('#')) return el.id === sel.slice(1);
      if (sel.startsWith('.')) return el.classList.contains(sel.slice(1));
      if (sel === 'option[value=""]') return el.tagName === 'OPTION' && el.value === '';
      if (sel.includes(',')) return sel.split(',').some((s) => el.tagName === s.trim().toUpperCase());
      return el.tagName === sel.toUpperCase();
    };
    const walk = (node) => {
      for (const c of node.children) {
        if (match(c)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
}

globalThis.Node = FakeElement;
globalThis.document = {
  createElement: (tag) => new FakeElement(tag),
  createTextNode: (t) => String(t),
};

const {
  createSettingsBag, hydratePresetSchema, keyOffered, rowModel, PARAM_META,
  carrySamplerParamsForNewDoc, createCarriedBar,
  HELP_BADGE_LABELS, formatHelpBadges, derivePresetDraftingPill, droppedNote,
} = await import('../../frontend/js/settings.js');
const { createSettingsPanel } = await import('../../frontend/core/ui/settings-panel.js');
const { createServerStore } = await import('../../frontend/core/server.js');

test('isolated SettingsBags do not leak across concurrent panels (Chat vs Loom)', () => {
  const chatBag = createSettingsBag();
  const loomBag = createSettingsBag();
  let chatEvents = 0;
  let loomEvents = 0;
  chatBag.onChange(() => { chatEvents += 1; });
  loomBag.onChange(() => { loomEvents += 1; });

  const chatPanel = createSettingsPanel({
    bag: chatBag,
    idPrefix: 'chat-set',
    caps: ['thinking', 'layer_contrast'],
  });
  const loomPanel = createSettingsPanel({
    bag: loomBag,
    idPrefix: 'loom-set',
    caps: ['thinking', 'layer_contrast'],
  });

  const chatTemp = chatPanel.querySelector('#chat-set-temperature');
  const loomTemp = loomPanel.querySelector('#loom-set-temperature');
  assert.ok(chatTemp && loomTemp);

  chatTemp.value = '0.6';
  chatTemp.dispatch('input');
  assert.equal(chatBag.get('temperature'), 0.6);
  assert.equal(loomBag.get('temperature'), null);
  assert.equal(chatEvents, 1);
  assert.equal(loomEvents, 0);

  loomTemp.value = '1.25';
  loomTemp.dispatch('input');
  assert.equal(loomBag.get('temperature'), 1.25);
  assert.equal(chatBag.get('temperature'), 0.6);
  assert.equal(loomEvents, 1);

  const loomDola = loomPanel.querySelector('#loom-set-layer_contrast');
  loomDola.value = '0.8';
  loomDola.dispatch('input');
  assert.equal(loomBag.get('layer_contrast'), 0.8);
  assert.equal(chatBag.get('layer_contrast'), null);

  loomBag.reset();
  assert.deepEqual(loomBag.snapshot(), {});
  assert.equal(chatBag.get('temperature'), 0.6);
});

test('createSettingsPanel disabled mode locks inputs and notes greedy sampling', () => {
  const bag = createSettingsBag({ temperature: 0.7, thinking_prefix: 'Plan:' });
  const panel = createSettingsPanel({ bag, disabled: true, caps: ['thinking'] });
  const tempInput = panel.querySelector('#set-temperature');
  assert.equal(tempInput.disabled, true);
  assert.equal(panel.querySelector('#set-thinking_prefix').disabled, true, 'text boxes lock too');
  assert.match(JSON.stringify(panel.children), /greedy/i);
});

test('createServerStore deduplicates in-flight fetches, tracks residency and capabilities', async () => {
  let modelCalls = 0;
  let adminCalls = 0;
  const fakeClient = {
    async listModels() {
      modelCalls += 1;
      return {
        data: [
          { id: 'qwen4', capabilities: ['chat', 'vision'], engine: {} },
          { id: 'embed-gemma', capabilities: ['embedding'], engine: { embedding: { dimensions: [768] } } },
        ],
      };
    },
    async adminListModels() {
      adminCalls += 1;
      return {
        models: [
          { id: 'qwen4', provider: 'mlx', loaded: true },
          { id: 'embed-gemma', provider: 'mlx', loaded: false },
        ],
      };
    },
  };

  const store = createServerStore(fakeClient);
  const events = [];
  store.onChange((detail) => events.push(detail.type));

  const [m1, m2] = await Promise.all([store.getModels(), store.getModels()]);
  assert.equal(modelCalls, 1);
  assert.equal(m1.length, 2);
  assert.equal(m2.length, 2);

  await Promise.all([store.getAdminModels(), store.getAdminModels()]);
  assert.equal(adminCalls, 1);
  assert.equal(store.loadedIds.has('qwen4'), true);
  assert.equal(store.loadedMlxModels().length, 1);

  assert.equal(store.supportsApplet({ requiresCapabilities: ['chat'] }), true);
  assert.equal(store.supportsApplet({ requiresCapabilities: ['embedding'] }), true);
  assert.equal(store.supportsApplet({ requiresCapabilities: ['tts', 'stt'] }), false);

  store.updateAdminRow({ id: 'qwen4', provider: 'mlx', loaded: false });
  assert.equal(store.loadedIds.has('qwen4'), false);
  assert.equal(store.loadedMlxModels().length, 0);

  store.setAppletBusy('loom', true, 'forking');
  assert.equal(store.hasAnyBusy('chat'), true);
  assert.equal(store.hasAnyBusy('loom'), false);
  store.setAppletBusy('loom', false);
  assert.equal(store.hasAnyBusy(), false);
  assert.ok(events.includes('models') && events.includes('admin') && events.includes('busy'));
});

test('hydratePresetSchema hydrates capability and dependsOn without dead writes', () => {
  const prevContrast = { ...PARAM_META.layer_contrast };
  const prevBudget = { ...PARAM_META.thinking_budget_tokens };
  try {
    const ok = hydratePresetSchema({
      sampler_fields: {
        layer_contrast: {
          capability: 'layer_contrast',
          providers: ['mlx'],
          depends_on: null,
          min: 0,
          max: 2,
        },
        thinking_budget_tokens: {
          capability: 'thinking_budget',
          providers: null,
          depends_on: { enable_thinking: true },
          min: 0,
        },
      },
    });
    assert.equal(ok, true);
    assert.equal(PARAM_META.layer_contrast.requiresCap, 'layer_contrast');
    assert.deepEqual(PARAM_META.thinking_budget_tokens.dependsOn, { enable_thinking: true });
    assert.equal('hardMin' in PARAM_META.layer_contrast, false);
    assert.equal('hardMax' in PARAM_META.layer_contrast, false);
    assert.equal('providers' in PARAM_META.layer_contrast, false);

    const noCapModel = rowModel({ id: 'm-gguf', capabilities: [] });
    const capModel = rowModel({ id: 'm-mlx', capabilities: ['layer_contrast'] });
    assert.equal(keyOffered('layer_contrast', noCapModel), false);
    assert.equal(keyOffered('layer_contrast', capModel), true);

    const bag = createSettingsBag({ enable_thinking: false });
    const panel = createSettingsPanel({
      bag,
      idPrefix: 'dep-test',
      caps: ['thinking', 'thinking_budget'],
    });
    const budgetInput = panel.querySelector('#dep-test-thinking_budget_tokens');
    assert.ok(budgetInput);
    const budgetRow = panel.querySelectorAll('.settings-row').find((r) => r.querySelector('#dep-test-thinking_budget_tokens'));
    assert.ok(budgetRow, 'expected .settings-row wrapping thinking_budget_tokens');
    assert.equal(budgetRow.hidden, true, 'budget row must hide when enable_thinking is false');

    bag.set('enable_thinking', true);
    const panelOn = createSettingsPanel({
      bag,
      idPrefix: 'dep-test',
      caps: ['thinking', 'thinking_budget'],
    });
    const budgetRowOn = panelOn.querySelectorAll('.settings-row').find((r) => r.querySelector('#dep-test-thinking_budget_tokens'));
    assert.equal(budgetRowOn.hidden, false, 'budget row must show when enable_thinking is true');
  } finally {
    Object.keys(PARAM_META.layer_contrast).forEach((k) => delete PARAM_META.layer_contrast[k]);
    Object.assign(PARAM_META.layer_contrast, prevContrast);
    Object.keys(PARAM_META.thinking_budget_tokens).forEach((k) => delete PARAM_META.thinking_budget_tokens[k]);
    Object.assign(PARAM_META.thinking_budget_tokens, prevBudget);
  }
});

test('Wave B4: hydratePresetSchema hydrates numeric min/max and integer exclusive_min without clobbering UI hints', () => {
  const prevTemp = { ...PARAM_META.temperature };
  const prevMax = { ...PARAM_META.max_tokens };
  try {
    const ok = hydratePresetSchema({
      sampler_fields: {
        temperature: { type: 'number', min: 0.0, max: 3.0, capability: null, depends_on: null },
        max_tokens: { type: 'integer', exclusive_min: 0, max: 131072, capability: null, depends_on: null },
      },
    });
    assert.equal(ok, true);
    assert.equal(PARAM_META.temperature.min, 0.0);
    assert.equal(PARAM_META.temperature.max, 3.0);
    assert.equal(PARAM_META.temperature.step, prevTemp.step);
    assert.equal(PARAM_META.temperature.label, prevTemp.label);
    assert.equal(PARAM_META.max_tokens.min, 1);
    assert.equal(PARAM_META.max_tokens.max, 131072);
    assert.equal(PARAM_META.max_tokens.section, prevMax.section);
  } finally {
    Object.assign(PARAM_META.temperature, prevTemp);
    Object.assign(PARAM_META.max_tokens, prevMax);
  }
});

test('createServerStore tracks and emits boot warnings for #/perf visibility', () => {
  const store = createServerStore({});
  const seen = [];
  store.on('warnings', (d) => seen.push(d.warnings.map((w) => w.id)));
  assert.deepEqual(store.warnings, []);
  store.setWarning('preset-schema', 'Preset schema unavailable');
  assert.equal(store.warnings.length, 1);
  assert.equal(store.warnings[0].id, 'preset-schema');
  assert.equal(store.warnings[0].message, 'Preset schema unavailable');
  store.clearWarning('preset-schema');
  assert.deepEqual(store.warnings, []);
  assert.deepEqual(seen, [['preset-schema'], []]);
});

test('toMessagesParams export and Loom sanitizeParamsForModel honor depthOffered and budget.enforced', async () => {
  const { toMessagesParams } = await import('../../frontend/js/settings.js');
  const { sanitizeParamsForModel } = await import('../../frontend/applets/loom/substrates.js');

  assert.deepEqual(toMessagesParams({ temperature: 0.7, enable_thinking: true, thinking_budget_tokens: 256 }), {
    temperature: 0.7,
    thinking: { budget_tokens: 256, type: 'enabled' },
  });
  // The opener is dropped, never nested: Loom (the one caller) passes a
  // `thinking` object through whole, and its forks would then 400.
  assert.deepEqual(toMessagesParams({ enable_thinking: true, thinking_prefix: 'Plan:' }), { thinking: true });

  const modelRow = {
    id: 'm1',
    capabilities: ['chat', 'thinking', 'reasoning_effort', 'thinking_budget'],
    engine: {
      thinking: {
        depth: { values: ['low', 'high'], off: [], aliases: {}, unknown: 'reject' },
        budget: { enforced: false },
      },
    },
  };
  const { params } = sanitizeParamsForModel(
    { temperature: 9.9, reasoning_effort: 'bogus', thinking_budget_tokens: 512 },
    modelRow,
  );
  assert.equal(params.temperature, 2.0);
  assert.equal(params.reasoning_effort, undefined);
  assert.equal(params.thinking, undefined);
});

test('createServerStore skips re-emitting models/admin when forced refreshes return unchanged payloads', async () => {
  let modelsPayload = [{ id: 'm1', capabilities: ['chat'], engine: {} }];
  let adminPayload = [{ id: 'm1', provider: 'mlx', loaded: false }];
  const store = createServerStore({
    async listModels() { return { data: modelsPayload }; },
    async adminListModels() { return { models: adminPayload }; },
  });
  let modelEvents = 0;
  let adminEvents = 0;
  store.on('models', () => { modelEvents += 1; });
  store.on('admin', () => { adminEvents += 1; });

  await store.refresh({ force: true });
  assert.equal(modelEvents, 1);
  assert.equal(adminEvents, 1);

  await store.refresh({ force: true });
  assert.equal(modelEvents, 1);
  assert.equal(adminEvents, 1);

  adminPayload = [{ id: 'm1', provider: 'mlx', loaded: true }];
  await store.refresh({ force: true });
  assert.equal(modelEvents, 1);
  assert.equal(adminEvents, 2);

  modelsPayload = [
    { id: 'm1', capabilities: ['chat'], engine: {} },
    { id: 'm2', capabilities: ['chat'], engine: {} },
  ];
  await store.refresh({ force: true });
  assert.equal(modelEvents, 2);
  assert.equal(adminEvents, 2);
});

test('PARAM_META contract: Settings panel, Presets knobControl, and Loom sanitizeParamsForModel stay in sync', async () => {
  const { knobControl } = await import('../../frontend/applets/presets/index.js');
  const { sanitizeParamsForModel } = await import('../../frontend/applets/loom/substrates.js');
  const allowedTypes = new Set(['number', 'thinking', 'depth', 'tristate', 'select', 'checkbox', 'text']);
  // Keys Loom deliberately never sends, each with why: a new entry needs a reason.
  const LOOM_UNSENT = {
    thinking_prefix: 'forks continue partial replies, which a thinking opener cannot join (server 400)',
  };
  const allCaps = ['chat', ...new Set(Object.values(PARAM_META).map((m) => m.requiresCap).filter(Boolean))];
  const fullModel = {
    id: 'full-model',
    capabilities: allCaps,
    engine: {
      thinking: {
        depth: { values: ['low', 'high'], off: [], aliases: {}, unknown: 'reject' },
        budget: { enforced: true },
        preserve_thinking: { variable: 'preserve_thinking', default: true },
      },
    },
  };

  const panel = createSettingsPanel({
    bag: createSettingsBag(),
    idPrefix: 'contract',
    caps: allCaps,
    thinking: fullModel.engine.thinking,
  });

  for (const [key, meta] of Object.entries(PARAM_META)) {
    assert.ok(allowedTypes.has(meta.type), `PARAM_META.${key} has unknown type "${meta.type}"`);
    if (!meta.foldedInto) {
      assert.ok(panel.querySelector(`#contract-${key}`), `createSettingsPanel missing control for ${key}`);
    }
    const initial = (meta.type === 'thinking' || meta.type === 'checkbox' || meta.type === 'tristate')
      ? true
      : meta.type === 'select'
        ? meta.options[0]
        : meta.type === 'depth'
          ? 'high'
          : meta.type === 'text'
            ? 'Plan:\n'
            : String(meta.min ?? 1);
    const ctrl = knobControl(key, meta, initial, `preset-${key}`);
    if (meta.type === 'thinking' || meta.type === 'checkbox' || meta.type === 'tristate') {
      assert.equal(ctrl.el.tagName, 'SELECT', `Presets knobControl must render <select> for ${key} (${meta.type})`);
      assert.equal(ctrl.read(), true, `Presets knobControl must read boolean true for ${key}`);
      ctrl.el.value = 'false';
      assert.equal(ctrl.read(), false);
      ctrl.el.value = '';
      assert.equal(ctrl.read(), null);
    } else if (meta.type === 'select') {
      assert.equal(ctrl.el.tagName, 'SELECT', `Presets knobControl must render <select> for ${key}`);
      assert.equal(ctrl.read(), meta.options[0]);
    } else if (meta.type === 'text') {
      assert.equal(ctrl.el.tagName, 'TEXTAREA', `Presets knobControl must render <textarea> for ${key}`);
      assert.equal(ctrl.read(), 'Plan:\n', 'a text setting is stored as typed');
      ctrl.el.value = '  \n ';
      assert.equal(ctrl.read(), null, 'whitespace-only text is unset');
      assert.equal(key in createSettingsBag({ [key]: '  ' }).snapshot(), false, 'the bag refuses blank text');
      const note = droppedNote([{ key, value: 'word '.repeat(40), why: 'needs thinking' }]);
      assert.ok(note.includes('\u2026') && note.length < 140, `a dropped ${key} is quoted short: ${note}`);
    } else if (meta.type === 'number') {
      assert.equal(ctrl.el.type, 'number', `Presets knobControl must render number input for ${key}`);
      assert.equal(ctrl.read(), meta.min ?? 1);
    } else {
      assert.equal(ctrl.el.type, 'text', `Presets knobControl must render text input for ${key}`);
      assert.equal(ctrl.read(), 'high');
    }
  }

  // Loom must forward every PARAM_META key when supported (enable_thinking/budget fold into wire `thinking`).
  const sample = {
    enable_thinking: true,
    reasoning_effort: 'high',
    preserve_thinking: false,
    thinking_budget_tokens: 256,
    thinking_loop_guard: 'standard',
    temperature: 0.7,
    max_tokens: 512,
    top_p: 0.9,
    top_k: 40,
    min_p: 0.05,
    top_n_sigma: 2.0,
    xtc_probability: 0.5,
    xtc_threshold: 0.1,
    repetition_penalty: 1.1,
    repetition_context_size: 64,
    presence_penalty: 0.2,
    layer_contrast: 0.6,
    seed: 42,
    thinking_prefix: 'Plan:',
  };
  for (const key of Object.keys(PARAM_META)) {
    assert.ok(key in sample, `contract sample missing PARAM_META key "${key}"`);
  }
  const { params, warnings } = sanitizeParamsForModel(sample, fullModel);
  assert.deepEqual(warnings, []);
  for (const key of Object.keys(PARAM_META)) {
    if (key === 'enable_thinking' || key === 'thinking_budget_tokens') {
      assert.deepEqual(params.thinking, { type: 'enabled', budget_tokens: 256 });
    } else if (key in LOOM_UNSENT) {
      assert.equal(key in params, false, `Loom must not send ${key}: ${LOOM_UNSENT[key]}`);
    } else {
      assert.equal(params[key], sample[key], `Loom sanitizeParamsForModel dropped ${key}`);
    }
  }
  const dropped = sanitizeParamsForModel(
    { preserve_thinking: true },
    { id: 'plain', capabilities: ['chat'], engine: {} },
  );
  assert.equal('preserve_thinking' in dropped.params, false);
  assert.ok(dropped.warnings.some((w) => w.includes('preserve_thinking')));
});

test('carrySamplerParamsForNewDoc reconciles, diffs against preset base, and createCarriedBar resets/dismisses', () => {
  const bag = createSettingsBag({
    temperature: 0.7,
    enable_thinking: false,
    layer_contrast: 0.8,
  });
  // Model without layer_contrast: must reconcile it out before computing carriedKeys.
  const modelNoDola = { caps: ['chat', 'thinking'], thinking: { switch: 'enable_thinking' } };
  const carried = carrySamplerParamsForNewDoc(bag, modelNoDola, { temperature: 0.7 });
  assert.deepEqual(carried.params, { temperature: 0.7, enable_thinking: false });
  assert.deepEqual(carried.carriedKeys, ['enable_thinking']);
  assert.equal(carried.summary, 'Thinking off');

  // Matching preset base yields empty carriedKeys and empty summary.
  const none = carrySamplerParamsForNewDoc(bag, modelNoDola, { temperature: 0.7, enable_thinking: false });
  assert.deepEqual(none.carriedKeys, []);
  assert.equal(none.summary, '');

  // createCarriedBar shows summary, calls onReset + hides on Reset, and hides on Dismiss.
  const bar = createCarriedBar();
  assert.equal(bar.element.hidden, true);
  let resets = 0;
  bar.show(`Carried: ${carried.summary}`, () => { resets += 1; });
  assert.equal(bar.element.hidden, false);
  assert.equal(bar.element.children[0].textContent, 'Carried: Thinking off');
  bar.element.children[1].dispatch('click'); // Reset
  assert.equal(resets, 1);
  assert.equal(bar.element.hidden, true);

  bar.show('Carried: Temperature 1.2', () => { resets += 1; });
  assert.equal(bar.element.hidden, false);
  bar.element.children[2].dispatch('click'); // Dismiss
  assert.equal(resets, 1);
  assert.equal(bar.element.hidden, true);
});

test('Wave 2B: hydratePresetSchema preserves help/description, formatHelpBadges maps enum, and derivePresetDraftingPill classifies presets', () => {
  const prevTemp = { ...PARAM_META.temperature };
  const prevTopP = { ...PARAM_META.top_p };
  try {
    const sampleHelp = {
      summary: 'Controls sampling randomness.',
      when_to_use: 'Drop for code, raise for brainstorming.',
      watch_out: 'Very high values cause drift.',
      sweet_spot: { code: '0.0–0.2', general: '0.7', creative: '1.0–1.3' },
      badges: ['drafting_lossless', 'cache_preserved'],
    };
    hydratePresetSchema({
      sampler_fields: {
        temperature: { type: 'number', min: 0, max: 2, description: 'Sampling temperature', help: sampleHelp },
        top_p: { type: 'number', min: 0, max: 1 },
        unknown_future_knob: { type: 'number', help: { summary: 'ignored' } },
      },
    });
    assert.equal(PARAM_META.temperature.description, 'Sampling temperature');
    assert.deepEqual(PARAM_META.temperature.help, sampleHelp);
    assert.equal('help' in PARAM_META.top_p, false);
    assert.equal('unknown_future_knob' in PARAM_META, false);

    // Panel renders `?` trigger with aria-expanded for knobs carrying help/description,
    // and omits it for knobs with neither.
    const panel = createSettingsPanel({
      bag: createSettingsBag(),
      idPrefix: 'help-test',
      caps: [],
    });
    const helpBtns = panel.querySelectorAll('.knob-help-btn');
    const tempBtn = helpBtns.find((b) => b.getAttribute('aria-label') === 'Help for Temperature');
    const topPBtn = helpBtns.find((b) => b.getAttribute('aria-label') === 'Help for Top-p');
    assert.ok(tempBtn, 'expected `?` trigger for Temperature');
    assert.equal(tempBtn.getAttribute('aria-expanded'), 'false');
    assert.equal(topPBtn, undefined, 'expected no `?` trigger when help and description are absent');

    // Badge mapper covers all 9 canonical enum keys + unknown fallback.
    const allKeys = Object.keys(HELP_BADGE_LABELS);
    assert.equal(allKeys.length, 9);
    const mapped = formatHelpBadges([...allKeys, 'custom_flag']);
    assert.equal(mapped.length, 10);
    assert.equal(mapped[0].label, 'Drafting: Lossless');
    assert.equal(mapped[9].label, 'custom flag');

    // Drafting pill derivation.
    assert.deepEqual(derivePresetDraftingPill({ params: { temperature: 0.7 } }), { kind: 'fast', label: 'Fast draft' });
    assert.deepEqual(derivePresetDraftingPill({ params: { layer_contrast: 0.8 } }), { kind: 'off', label: 'Drafting off' });
    assert.deepEqual(derivePresetDraftingPill({ params: { adaptive_target: 0.5 } }), { kind: 'off', label: 'Drafting off' });
    assert.deepEqual(derivePresetDraftingPill({ params: { layer_contrast: 0 } }), { kind: 'fast', label: 'Fast draft' });
    assert.equal(derivePresetDraftingPill({ kind: 'base', params: {} }), null);
  } finally {
    Object.keys(PARAM_META.temperature).forEach((k) => delete PARAM_META.temperature[k]);
    Object.assign(PARAM_META.temperature, prevTemp);
    Object.keys(PARAM_META.top_p).forEach((k) => delete PARAM_META.top_p[k]);
    Object.assign(PARAM_META.top_p, prevTopP);
  }
});

test('createSettingsPanel evaluates dependsOn conditions for xtc_threshold and thinking_budget_tokens', () => {
  const bag = createSettingsBag();
  bag.setMany({ enable_thinking: false, xtc_probability: 0 });
  const findRow = (panel, id) => {
    const queue = [panel];
    while (queue.length) {
      const node = queue.shift();
      if (!node || typeof node !== 'object') continue;
      if (node.className?.includes('settings-row') && !node.className.includes('settings-row__')) {
        const match = node.querySelectorAll('input, select').find((el) => el.id === id);
        if (match) return node;
      }
      if (Array.isArray(node.children)) queue.push(...node.children);
    }
    return null;
  };
  const caps = ['thinking', 'thinking_budget'];
  const panelOff = createSettingsPanel({ bag, caps, idPrefix: 'dep-off' });
  const xtcRowOff = findRow(panelOff, 'dep-off-xtc_threshold');
  const budgetRowOff = findRow(panelOff, 'dep-off-thinking_budget_tokens');
  assert.ok(xtcRowOff && budgetRowOff);
  assert.equal(xtcRowOff.hidden, true, 'xtc_threshold should hide when xtc_probability is 0');
  assert.equal(budgetRowOff.hidden, true, 'thinking_budget_tokens should hide when thinking is off');

  // Revealing xtc_probability > 0 shows xtc_threshold even while enable_thinking is false.
  const xtcProbInput = panelOff.querySelectorAll('input').find((el) => el.id === 'dep-off-xtc_probability');
  assert.ok(xtcProbInput);
  xtcProbInput.value = '0.6';
  xtcProbInput.dispatch('input');
  assert.equal(xtcRowOff.hidden, false, 'xtc_threshold should reveal when xtc_probability > 0');
  assert.equal(budgetRowOff.hidden, true, 'thinking_budget_tokens stays hidden when thinking is off');
});
