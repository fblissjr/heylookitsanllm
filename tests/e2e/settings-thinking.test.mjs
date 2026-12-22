// Unit tests for frontend/js/settings.js thinking control labeling (especially
// depth-only models without an `enable_thinking` switch, like Inkling 2 Mini).
// Run with:
//   node --test tests/e2e/settings-thinking.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

class FakeNode {
  constructor(tag = '#text', text = '') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.listeners = {};
    this._classes = new Set();
    this.classList = {
      toggle: (cls, force) => {
        if (force === undefined) {
          if (this._classes.has(cls)) this._classes.delete(cls);
          else this._classes.add(cls);
        } else if (force) this._classes.add(cls);
        else this._classes.delete(cls);
      },
      contains: (cls) => this._classes.has(cls),
    };
    this.id = '';
    this.value = '';
    this.hidden = false;
    this.title = '';
    this.textContent = text;
    this.placeholder = '';
    this.className = '';
    this.type = '';
    this.open = false;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  append(...nodes) { this.children.push(...nodes); }
  find(pred) {
    if (pred(this)) return this;
    for (const child of this.children) {
      const hit = child.find?.(pred);
      if (hit) return hit;
    }
    return null;
  }
  findAll(pred, out = []) {
    if (pred(this)) out.push(this);
    for (const child of this.children) child.findAll?.(pred, out);
    return out;
  }
}

globalThis.Node = FakeNode;
globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => new FakeNode('#text', String(text)),
};

const {
  createSettingsBag,
  defaultDepthIsOff,
  defaultOnDepthLevel,
  isThinkingOff,
  activeDepthLevel,
  toMessagesParams,
} = await import('../../frontend/js/settings.js');
const { createSettingsPanel } = await import('../../frontend/core/ui/settings-panel.js');

function optionPairs(panel) {
  const sel = panel.find((n) => n.id === 'set-enable_thinking');
  assert.ok(sel, 'expected #set-enable_thinking select');
  return sel.findAll((n) => n.tagName === 'OPTION').map((o) => [
    o.value,
    o.children.map((c) => c.textContent).join(''),
  ]);
}

test('depth-only closed-enum model (Inkling 2 Mini) labels template default, not off', () => {
  const bag = createSettingsBag();
  const panel = createSettingsPanel({
    bag,
    caps: ['chat', 'vision', 'reasoning_effort', 'tools', 'thinking_budget'],
    // Server always sends thinking_default=false when `thinking` cap is absent.
    modelDefaults: { enable_thinking: false },
    samplerDefaults: { temperature: 1.0, top_p: 1.0, enable_thinking: false },
    samplerSources: { temperature: 'model', top_p: 'model' },
    thinking: {
      origin: 'chat_template.jinja',
      depth: {
        variable: 'reasoning_effort',
        values: ['none', 'minimal', 'low', 'medium', 'high', 'xhigh'],
        default: 'high',
        unknown: 'raises',
        off: [],
        changes_prefix: true,
      },
    },
  });

  assert.deepEqual(optionPairs(panel), [
    ['', 'Default (high)'],
    ['level:none', 'none'],
    ['level:minimal', 'minimal'],
    ['level:low', 'low'],
    ['level:medium', 'medium'],
    ['level:high', 'high (default)'],
    ['level:xhigh', 'xhigh'],
  ]);

  const budgetInput = panel.find((n) => n.id === 'set-thinking_budget_tokens');
  assert.ok(budgetInput, 'expected thinking budget sub-row');
  const budgetRow = panel.find((n) => n.className.includes('settings-row--sub'));
  assert.equal(budgetRow.hidden, false, 'sub-row must stay visible when model defaults to high');
});

test('switch + depth model still respects enable_thinking default false and true', () => {
  const depth = {
    variable: 'reasoning_effort',
    values: ['low', 'medium', 'high'],
    default: 'medium',
    unknown: 'raises',
    off: [],
  };

  const offPanel = createSettingsPanel({
    bag: createSettingsBag(),
    caps: ['chat', 'thinking', 'reasoning_effort', 'thinking_budget'],
    modelDefaults: { enable_thinking: false },
    thinking: { origin: 'chat_template.jinja', depth },
  });
  assert.deepEqual(optionPairs(offPanel), [
    ['', 'Default (off)'],
    ['off', 'Off'],
    ['level:low', 'low'],
    ['level:medium', 'medium'],
    ['level:high', 'high'],
  ]);
  const offSub = offPanel.find((n) => n.className.includes('settings-row--sub'));
  assert.equal(offSub.hidden, true);

  const onPanel = createSettingsPanel({
    bag: createSettingsBag(),
    caps: ['chat', 'thinking', 'reasoning_effort', 'thinking_budget'],
    modelDefaults: { enable_thinking: true },
    thinking: { origin: 'chat_template.jinja', depth },
  });
  assert.deepEqual(optionPairs(onPanel), [
    ['', 'Default (medium)'],
    ['off', 'Off'],
    ['level:low', 'low'],
    ['level:medium', 'medium (default)'],
    ['level:high', 'high'],
  ]);
  const onSub = onPanel.find((n) => n.className.includes('settings-row--sub'));
  assert.equal(onSub.hidden, false);
});

test('layer_contrast is capability-gated, flows onto /v1/messages, and reconciles off unsupported models', () => {
  const bag = createSettingsBag();
  const plainPanel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking'],
    modelDefaults: {},
  });
  assert.equal(plainPanel.find((n) => n.id === 'set-layer_contrast'), null);

  const dolaPanel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'layer_contrast'],
    modelDefaults: {},
  });
  const input = dolaPanel.find((n) => n.id === 'set-layer_contrast');
  assert.ok(input, 'expected #set-layer_contrast on layer_contrast-capable model');
  assert.equal(input.placeholder, 'off');

  bag.set('layer_contrast', 0.75);
  const dolaModel = { caps: ['chat', 'layer_contrast'], thinking: null };
  const plainModel = { caps: ['chat'], thinking: null };
  assert.equal(bag.samplerParams(dolaModel).layer_contrast, 0.75);
  assert.equal(bag.messagesParams(dolaModel).layer_contrast, 0.75);
  assert.equal(bag.samplerParams(plainModel).layer_contrast, undefined);

  const dropped = bag.reconcile(plainModel);
  assert.equal(dropped.length, 1);
  assert.equal(dropped[0].key, 'layer_contrast');
  assert.equal(bag.samplerParams(dolaModel).layer_contrast, undefined);
});

test('model.heylook.toml reasoning_effort overrides template default in Thinking dropdown and source badge', () => {
  const panel = createSettingsPanel({
    bag: createSettingsBag(),
    caps: ['chat', 'vision', 'reasoning_effort', 'tools', 'layer_contrast'],
    modelDefaults: { enable_thinking: false },
    samplerDefaults: { temperature: 1.0, reasoning_effort: 'low', layer_contrast: 1.0, enable_thinking: false },
    samplerSources: { temperature: 'model', reasoning_effort: 'model', layer_contrast: 'model' },
    thinking: {
      origin: 'chat_template.jinja',
      depth: {
        variable: 'reasoning_effort',
        values: ['none', 'minimal', 'low', 'medium', 'high', 'xhigh'],
        default: 'high',
        unknown: 'raises',
        off: [],
        changes_prefix: true,
      },
    },
  });

  assert.deepEqual(optionPairs(panel), [
    ['', 'Default (low)'],
    ['level:none', 'none'],
    ['level:minimal', 'minimal'],
    ['level:low', 'low (default)'],
    ['level:medium', 'medium'],
    ['level:high', 'high'],
    ['level:xhigh', 'xhigh'],
  ]);

  const thinkingRow = panel.find((n) => n.find?.((c) => c.id === 'set-enable_thinking'));
  const notes = thinkingRow.findAll((n) => n.className.includes('settings-row__note') && !n.hidden);
  assert.ok(notes.some((n) => n.textContent === 'model file default'),
    `expected "model file default" source badge, got ${JSON.stringify(notes.map((n) => n.textContent))}`);

  // Also verify a model-config reasoning_effort matching depth.off labels Default (off) and hides budget sub-row.
  const offBag = createSettingsBag();
  const offDepthPanel = createSettingsPanel({
    bag: offBag,
    caps: ['chat', 'thinking', 'reasoning_effort', 'thinking_budget'],
    modelDefaults: { enable_thinking: true },
    samplerDefaults: { reasoning_effort: 'none', enable_thinking: true },
    samplerSources: { reasoning_effort: 'model' },
    thinking: {
      origin: 'chat_template.jinja',
      depth: {
        variable: 'reasoning_effort',
        values: ['none', 'low', 'high'],
        default: 'high',
        unknown: 'raises',
        off: ['none'],
      },
    },
  });
  assert.deepEqual(optionPairs(offDepthPanel), [
    ['', 'Default (off)'],
    ['off', 'Off'],
    ['on', 'On'],
    ['level:low', 'low'],
    ['level:high', 'high'],
  ]);
  const offSub = offDepthPanel.find((n) => n.className.includes('settings-row--sub'));
  assert.equal(offSub.hidden, true);

  // Picking "On" when model.heylook.toml sets reasoning_effort to a depth.off value
  // must send an explicit non-off level so the server does not fall back to "none".
  const offThinking = {
    origin: 'chat_template.jinja',
    depth: {
      variable: 'reasoning_effort',
      values: ['none', 'low', 'high'],
      default: 'high',
      unknown: 'raises',
      off: ['none'],
    },
  };
  assert.equal(defaultDepthIsOff(offThinking, { reasoning_effort: 'none' }), true);
  assert.equal(defaultDepthIsOff(offThinking, { reasoning_effort: 'low' }), false);
  assert.equal(defaultOnDepthLevel(offThinking), 'high');

  const offSel = offDepthPanel.find((n) => n.find?.((c) => c.id === 'set-enable_thinking'))
    .find((c) => c.id === 'set-enable_thinking');
  offSel.value = 'on';
  for (const fn of offSel.listeners.change || []) fn();
  assert.deepEqual(offBag.snapshot(), { enable_thinking: true, reasoning_effort: 'high' });
});

test('model.heylook.toml thinking_budget_tokens and repetition_context_size surface as defaults and 0 uncaps cleanly', () => {
  const bag = createSettingsBag();
  const panel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'thinking_budget'],
    modelDefaults: { enable_thinking: true },
    samplerDefaults: {
      enable_thinking: true,
      thinking_budget_tokens: 384,
      repetition_context_size: 64,
    },
    samplerSources: {
      thinking_budget_tokens: 'model',
      repetition_context_size: 'model',
    },
    thinking: {
      origin: 'chat_template.jinja',
      switch: 'enable_thinking',
      budget: { enforced: true },
    },
  });

  const budgetInput = panel.find((n) => n.id === 'set-thinking_budget_tokens');
  assert.ok(budgetInput, 'expected #set-thinking_budget_tokens');
  assert.equal(budgetInput.placeholder, '384');
  assert.equal(budgetInput.attrs.min, '0');

  const budgetRow = panel.find((n) => n.className.includes('settings-row--sub'));
  const budgetNotes = () => budgetRow.findAll((n) => n.className.includes('settings-row__note') && !n.hidden)
    .map((n) => n.textContent);
  assert.ok(budgetNotes().includes('model file default'), `expected model file default, got ${JSON.stringify(budgetNotes())}`);
  assert.ok(budgetNotes().includes('Enter 0 to uncap.'), `expected uncap hint, got ${JSON.stringify(budgetNotes())}`);

  // Entering 0 sets uncap sentinel and displays uncapped note (not "stops after 0 tokens").
  budgetInput.value = '0';
  for (const fn of budgetInput.listeners.input || []) fn();
  assert.equal(bag.get('thinking_budget_tokens'), 0);
  assert.deepEqual(
    bag.messagesParams({ caps: ['chat', 'thinking', 'thinking_budget'], thinking: null }),
    { thinking: { budget_tokens: 0 } },
  );
  const zeroNotes = budgetNotes();
  assert.ok(zeroNotes.some((t) => t.includes('Uncapped')), `expected Uncapped note, got ${JSON.stringify(zeroNotes)}`);
  assert.ok(!zeroNotes.some((t) => t.includes('0 token')), `must not say 0 tokens, got ${JSON.stringify(zeroNotes)}`);

  // repetition_context_size model default surfaces cleanly too.
  const repCtxInput = panel.find((n) => n.id === 'set-repetition_context_size');
  assert.ok(repCtxInput, 'expected #set-repetition_context_size');
  assert.equal(repCtxInput.placeholder, '64');
  const repRow = panel.find((n) => n.find?.((c) => c.id === 'set-repetition_context_size') && n.className.includes('settings-row'));
  const repNotes = repRow.findAll((n) => n.className.includes('settings-row__note') && !n.hidden).map((n) => n.textContent);
  assert.ok(repNotes.includes('model file default'), `expected model file default on repetition_context_size, got ${JSON.stringify(repNotes)}`);
});

test('thinking_loop_guard is capability-gated, hides when thinking off, and flows onto /v1/messages', () => {
  const bag = createSettingsBag();
  const ggufPanel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'thinking_budget'],
    modelDefaults: {},
  });
  assert.equal(ggufPanel.find((n) => n.id === 'set-thinking_loop_guard'), null);

  const mlxPanel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'thinking_budget', 'thinking_loop_guard'],
    modelDefaults: { enable_thinking: true },
  });
  const sel = mlxPanel.find((n) => n.id === 'set-thinking_loop_guard');
  assert.ok(sel, 'expected #set-thinking_loop_guard on MLX thinking_loop_guard-capable model');
  const guardRow = mlxPanel.find(
    (n) => n.className.includes('settings-row') && n.find?.((c) => c.id === 'set-thinking_loop_guard'),
  );
  assert.ok(guardRow, 'expected .settings-row wrapping #set-thinking_loop_guard');
  assert.equal(guardRow.hidden, false, 'guard row should be visible while thinking is enabled');
  assert.equal(sel.children[0].children[0].textContent, 'Default (off)');

  // Turning thinking off must hide the thinking_loop_guard sub-row.
  bag.set('enable_thinking', false);
  const mlxPanelOff = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'thinking_budget', 'thinking_loop_guard'],
    modelDefaults: { enable_thinking: true },
  });
  const guardRowOff = mlxPanelOff.find(
    (n) => n.className.includes('settings-row') && n.find?.((c) => c.id === 'set-thinking_loop_guard'),
  );
  assert.ok(guardRowOff, 'expected guard row node to exist in DOM');
  assert.equal(guardRowOff.hidden, true, 'guard row must hide when enable_thinking is false');

  bag.set('enable_thinking', true);
  bag.set('thinking_loop_guard', 'strict');
  const mlxModel = { caps: ['chat', 'thinking', 'thinking_budget', 'thinking_loop_guard'], thinking: null };
  const ggufModel = { caps: ['chat', 'thinking', 'thinking_budget'], thinking: null };
  assert.equal(bag.samplerParams(mlxModel).thinking_loop_guard, 'strict');
  assert.equal(bag.messagesParams(mlxModel).thinking_loop_guard, 'strict');
  assert.equal(bag.samplerParams(ggufModel).thinking_loop_guard, undefined);

  const dropped = bag.reconcile(ggufModel);
  assert.equal(dropped.length, 1);
  assert.equal(dropped[0].key, 'thinking_loop_guard');
});

test('isThinkingOff and activeDepthLevel match depth-only (Muse-Glimmer 1.5), switch+depth, switch-only, and non-thinking models', () => {
  // 1. Muse-Glimmer 1.5 depth-only shape (no `thinking` cap; server sends thinking_default=false)
  const museModel = {
    caps: ['chat', 'vision', 'system_media', 'reasoning_effort', 'tools', 'layer_contrast'],
    thinking: {
      origin: 'chat_template.jinja',
      depth: {
        variable: 'reasoning_effort',
        values: ['xhigh', 'low', 'medium', 'high'],
        aliases: {},
        default: 'xhigh',
        unknown: 'raises',
        off: [],
        changes_prefix: true,
      },
    },
  };
  const museOpts = {
    modelDefaults: { enable_thinking: false },
    samplerDefaults: { enable_thinking: false },
  };
  assert.equal(isThinkingOff(museModel, {}, museOpts), false);
  assert.equal(activeDepthLevel(museModel, {}, museOpts), 'xhigh');
  assert.equal(activeDepthLevel(museModel, { reasoning_effort: 'low' }, museOpts), 'low');

  const musePanel = createSettingsPanel({
    bag: createSettingsBag(),
    caps: museModel.caps,
    thinking: museModel.thinking,
    ...museOpts,
  });
  assert.deepEqual(optionPairs(musePanel)[0], ['', 'Default (xhigh)']);

  // 2. Switch + depth with enable_thinking=false
  const sdModel = {
    caps: ['chat', 'thinking', 'reasoning_effort'],
    thinking: {
      depth: {
        variable: 'reasoning_effort',
        values: ['none', 'low', 'medium', 'high'],
        aliases: {},
        default: 'medium',
        off: ['none'],
      },
    },
  };
  assert.equal(isThinkingOff(sdModel, {}, { modelDefaults: { enable_thinking: false } }), true);
  assert.equal(activeDepthLevel(sdModel, {}, { modelDefaults: { enable_thinking: false } }), null);

  // 3. Switch + depth with enable_thinking=true and off-depth default
  const sdOffDefault = {
    caps: ['chat', 'thinking', 'reasoning_effort'],
    thinking: {
      depth: {
        variable: 'reasoning_effort',
        values: ['none', 'low', 'high'],
        aliases: {},
        default: 'none',
        off: ['none'],
      },
    },
  };
  assert.equal(isThinkingOff(sdOffDefault, {}, { modelDefaults: { enable_thinking: true } }), true);
  assert.equal(activeDepthLevel(sdOffDefault, {}, { modelDefaults: { enable_thinking: true } }), null);

  // 4. Switch-only with enable_thinking=true
  const switchOnly = { caps: ['chat', 'thinking'], thinking: null };
  assert.equal(isThinkingOff(switchOnly, {}, { modelDefaults: { enable_thinking: true } }), false);
  assert.equal(activeDepthLevel(switchOnly, {}, { modelDefaults: { enable_thinking: true } }), null);

  // 5. Non-thinking model
  const plain = { caps: ['chat', 'vision'], thinking: null };
  assert.equal(isThinkingOff(plain, {}, { modelDefaults: { enable_thinking: false } }), true);
  assert.equal(activeDepthLevel(plain, {}, { modelDefaults: { enable_thinking: false } }), null);
});

test('Wave F2: switching thinking dropdown to Off clears stale reasoning_effort and toMessagesParams strips it', () => {
  const bag = createSettingsBag();
  const thinking = {
    switch: true,
    depth: {
      variable: 'reasoning_effort',
      values: ['low', 'medium', 'high'],
      aliases: {},
      default: 'medium',
      off: [],
    },
  };
  const caps = ['chat', 'thinking', 'reasoning_effort'];
  const panel = createSettingsPanel({
    bag,
    caps,
    thinking,
    idPrefix: 'off-clear',
  });
  const sel = panel.find((n) => n.id === 'off-clear-enable_thinking');
  assert.ok(sel);

  // Pick a depth first, then switch to Off -> reasoning_effort must be cleared.
  sel.value = 'level:high';
  for (const fn of sel.listeners.change || []) fn({ target: sel });
  assert.deepEqual(bag.snapshot(), { enable_thinking: true, reasoning_effort: 'high' });

  sel.value = 'off';
  for (const fn of sel.listeners.change || []) fn({ target: sel });
  assert.deepEqual(bag.snapshot(), { enable_thinking: false });

  // Defensive wire guard: even a stale stored pair strips reasoning_effort when enable_thinking is false.
  assert.deepEqual(
    toMessagesParams({ enable_thinking: false, reasoning_effort: 'high', temperature: 0.7 }),
    { temperature: 0.7, thinking: false },
  );
});

test('SettingsBag.bindDocument sends only what changed, and an aborted PUT rides with the hide flush', async () => {
  const bag = createSettingsBag();
  bag.hydrate({ params: { top_k: 40, min_p: 0.05 } });
  const calls = [];
  const errors = [];
  let onHideCb = null;

  const teardown = bag.bindDocument({
    activeId: () => 'doc-1',
    delay: 1,
    onHide: (cb) => { onHideCb = cb; return () => { onHideCb = null; }; },
    onError: (err) => errors.push(err),
    updateDoc: (id, body, opts) => {
      calls.push({ id, body, keepalive: Boolean(opts?.keepalive), signal: opts?.signal });
      if (!opts?.keepalive) {
        return new Promise((_res, rej) => {
          opts?.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            rej(err);
          });
        });
      }
      return Promise.resolve({ ok: true });
    },
  });

  try {
    bag.set('temperature', 0.5);
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(calls.length, 1);
    assert.equal(calls[0].keepalive, false);
    assert.equal(calls[0].signal.aborted, false);

    assert.deepEqual(calls[0].body, { params_patch: { temperature: 0.5 } });

    bag.set('min_p', null);
    await onHideCb();
    assert.equal(calls[0].signal.aborted, true, 'in-flight non-keepalive PUT must be aborted on keepalive flush');
    assert.equal(calls.length, 2);
    assert.equal(calls[1].keepalive, true);
    assert.deepEqual(calls[1].body, { params_patch: { temperature: 0.5, min_p: null } });

    bag.set('temperature', 0.9);
    await onHideCb();
    assert.deepEqual(calls[2].body, { params_patch: { temperature: 0.9 } }, 'an answered change is not resent');
    assert.deepEqual(errors, []);
  } finally {
    teardown();
  }
});

test('preserve_thinking is capability-gated, stays visible when thinking is off, and sends tri-state booleans', () => {
  const bag = createSettingsBag();
  const plainPanel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking'],
    modelDefaults: { enable_thinking: true },
  });
  assert.equal(plainPanel.find((n) => n.id === 'set-preserve_thinking'), null);

  const thinking = {
    switch: 'enable_thinking',
    depth: null,
    preserve_thinking: { variable: 'preserve_thinking', default: false, scope: 'tool_calls' },
  };
  bag.set('enable_thinking', false);
  const panel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'preserve_thinking'],
    thinking,
    modelDefaults: { enable_thinking: true },
  });
  const sel = panel.find((n) => n.id === 'set-preserve_thinking');
  assert.ok(sel, 'expected #set-preserve_thinking select');
  const row = panel.find(
    (n) => n.className.includes('settings-row') && n.find?.((c) => c.id === 'set-preserve_thinking'),
  );
  assert.equal(row.hidden, false, 'preserve_thinking stays visible even when thinking is off');
  assert.equal(sel.children[0].children[0].textContent, 'Default (dropped)');
  assert.equal(sel.children[1].children[0].textContent, 'Include');
  assert.equal(sel.children[2].children[0].textContent, 'Drop');
  const rowText = JSON.stringify(row);
  assert.ok(rowText.includes('tool-call turns'), 'expected tool-call scope note');

  // Auto omits preserve_thinking; on/off send booleans directly
  const model = { caps: ['chat', 'thinking', 'preserve_thinking'], thinking };
  assert.equal(bag.messagesParams(model).preserve_thinking, undefined);
  sel.value = 'true';
  for (const fn of sel.listeners.change || []) fn({ target: sel });
  assert.equal(bag.snapshot().preserve_thinking, true);
  assert.equal(bag.messagesParams(model).preserve_thinking, true);
  sel.value = 'false';
  for (const fn of sel.listeners.change || []) fn({ target: sel });
  assert.equal(bag.messagesParams(model).preserve_thinking, false);

  const dropped = bag.reconcile({ caps: ['chat', 'thinking'], thinking: null });
  assert.equal(dropped.length, 1);
  assert.equal(dropped[0].key, 'preserve_thinking');
});

test('createSettingsPanel shows live contextual warnings and provider-aware XTC note', () => {
  const rowOf = (panel, id) => panel.find(
    (n) => n.className.includes('settings-row') && !n.className.includes('settings-row__')
      && n.find?.((c) => c.id === id),
  );
  const warnOf = (panel, id) => rowOf(panel, id)?.find?.((n) => n.className.includes('settings-row__warn'));
  const noteOf = (panel, id) => rowOf(panel, id)?.findAll?.((n) => n.className.includes('settings-row__note'))?.at(-1);

  const bag = createSettingsBag();
  bag.setMany({ min_p: 0.05, layer_contrast: 0.7, max_tokens: 1024 });
  const panel = createSettingsPanel({
    bag,
    caps: ['chat', 'thinking', 'thinking_budget', 'layer_contrast'],
    modelDefaults: { enable_thinking: true },
    samplerDefaults: { top_p: 0.95, top_k: 64 },
    provider: 'gguf',
    hasDrafter: true,
  });

  // 1. Stacked truncation warning stays quiet on vendor defaults alone.
  const minPWarn = warnOf(panel, 'set-min_p');
  assert.equal(minPWarn.hidden, true);

  // Explicit user Top-p override triggers the warning.
  bag.set('top_p', 0.9);
  const minPInput = panel.find((n) => n.id === 'set-min_p');
  minPInput.value = '0.05';
  for (const fn of minPInput.listeners.input || []) fn({ target: minPInput });
  assert.equal(minPWarn.hidden, false);
  assert.match(minPWarn.textContent, /your Top-p \/ Top-k overrides/);

  // Setting Top-p = 1 and Top-k = 0 clears the warning
  bag.setMany({ top_p: 1, top_k: 0 });
  for (const fn of minPInput.listeners.input || []) fn({ target: minPInput });
  assert.equal(minPWarn.hidden, true);

  // 2. Layer contrast drafting warning when model has drafter
  const lcWarn = warnOf(panel, 'set-layer_contrast');
  assert.equal(lcWarn.hidden, false);
  assert.match(lcWarn.textContent, /Disables speculative drafting/);

  // 3. Low max_tokens + uncapped thinking warning (with thinking_budget capability)
  const maxWarn = warnOf(panel, 'set-max_tokens');
  assert.equal(maxWarn.hidden, false);
  assert.match(maxWarn.textContent, /Thinking token cap/);

  // Setting a thinking cap clears the warning
  bag.set('thinking_budget_tokens', 256);
  const maxInput = panel.find((n) => n.id === 'set-max_tokens');
  maxInput.value = '1024';
  for (const fn of maxInput.listeners.input || []) fn({ target: maxInput });
  assert.equal(maxWarn.hidden, true);

  // Without thinking_budget capability, warning does not suggest Thinking token cap.
  const noCapBag = createSettingsBag();
  noCapBag.set('max_tokens', 1024);
  const noCapPanel = createSettingsPanel({
    bag: noCapBag,
    caps: ['chat', 'thinking'],
    modelDefaults: { enable_thinking: true },
  });
  const noCapWarn = warnOf(noCapPanel, 'set-max_tokens');
  assert.equal(noCapWarn.hidden, false);
  assert.doesNotMatch(noCapWarn.textContent, /Thinking token cap/);
  assert.match(noCapWarn.textContent, /raise Max tokens or lower thinking depth/);

  // 4. Provider-aware XTC note on GGUF vs MLX
  const xtcNoteGguf = noteOf(panel, 'set-xtc_probability');
  assert.match(xtcNoteGguf.textContent, /GGUF uses coin-flip XTC/);
  const mlxPanel = createSettingsPanel({
    bag: createSettingsBag(),
    caps: ['chat'],
    provider: 'mlx',
  });
  const xtcNoteMlx = noteOf(mlxPanel, 'set-xtc_probability');
  assert.match(xtcNoteMlx.textContent, /SS_XTC on MLX/);
});
