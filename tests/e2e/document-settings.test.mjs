import assert from 'node:assert/strict';
import test from 'node:test';

class FakeNode {}
class FakeEl extends FakeNode {
  constructor(tag, attrs = {}) {
    super();
    this.tagName = String(tag).toUpperCase();
    this.attrs = { ...attrs };
    this.className = attrs.class || '';
    this.dataset = { ...(attrs.dataset || {}) };
    this.children = [];
    this.listeners = new Map();
    this.textContent = '';
    this.hidden = Boolean(attrs.hidden);
    this.disabled = false;
    this.value = '';
    this.open = false;
    this.style = {};
    this.classList = {
      set: new Set(this.className.split(/\s+/).filter(Boolean)),
      add: (...cls) => cls.forEach((c) => this.classList.set.add(c)),
      remove: (...cls) => cls.forEach((c) => this.classList.set.delete(c)),
      toggle: (c, force) => {
        const on = force === undefined ? !this.classList.set.has(c) : Boolean(force);
        if (on) this.classList.set.add(c); else this.classList.set.delete(c);
        return on;
      },
      contains: (c) => this.classList.set.has(c),
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  append(...nodes) { this.children.push(...nodes.filter((n) => n != null)); }
  replaceChildren(...nodes) { this.children = nodes.filter((n) => n != null); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) list.splice(idx, 1);
  }
  dispatch(type, evt = {}) {
    for (const fn of [...(this.listeners.get(type) || [])]) fn(evt);
  }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  remove() {}
  focus() {}
}

globalThis.Node = FakeNode;
globalThis.document = {
  createElement: (tag) => new FakeEl(tag),
  createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
  body: new FakeEl('body'),
  activeElement: null,
  querySelector: () => null,
  querySelectorAll: () => [],
};
globalThis.window = {
  addEventListener() {},
  removeEventListener() {},
};

const { createDocumentSettings } = await import('../../frontend/core/ui/document-settings.js');
const { drawerModelProps } = await import('../../frontend/core/ui/model-picker.js');

function makeCtx() {
  const badges = [];
  const teardowns = [];
  const drawerRegs = [];
  let rebuilds = 0;
  return {
    alive: true,
    active: true,
    signal: new AbortController().signal,
    badges,
    drawerRegs,
    get rebuilds() { return rebuilds; },
    guard: (fn) => (...args) => fn(...args),
    onTeardown(fn) { teardowns.push(fn); return () => {}; },
    onSuspend() { return () => {}; },
    onActivate() { return () => {}; },
    onHide() { return () => {}; },
    onResume() { return () => {}; },
    shell: {
      setSettingsBadge(active, title) { badges.push({ active, title }); },
      registerDrawer(contrib) { drawerRegs.push(contrib); return () => {}; },
      requestDrawerRebuild() { rebuilds += 1; },
    },
    server: {
      getPresets: async () => [],
      on: () => () => {},
    },
  };
}

test('createDocumentSettings carries sampler overrides only, resets non-silently, and clears on edit/send/no-doc', () => {
  const ctx = makeCtx();
  let prompt = 'unsaved prompt';
  let stack = ['preset-a'];
  let media = [{ type: 'image' }];
  let modelRow = {
    id: 'm1',
    capabilities: ['thinking'],
    engine: { thinking: { switch: { variable: 'enable_thinking', default: false } } },
  };
  let bagChanges = 0;
  let afterResetCalls = 0;
  const statuses = [];

  const ds = createDocumentSettings(ctx, {
    noun: 'conversation',
    docId: () => 'c1',
    getModelRow: () => modelRow,
    getPrompt: () => prompt,
    setPrompt: (v) => { prompt = v; },
    getStack: () => stack,
    setStack: (ids) => { stack = ids; },
    getMedia: () => media,
    setMedia: (b) => { media = b; },
    onStatus: (msg) => statuses.push(msg),
    onBagChange: () => { bagChanges += 1; },
  });

  ds.bag.setMany({ temperature: 1.25, top_p: 0.9, layer_contrast: 0.7 });
  const basePresetParams = { temperature: 0.7 };
  const carried = ds.carryForNewDoc({
    basePresetParams,
    onAfterReset: () => { afterResetCalls += 1; },
  });

  // layer_contrast dropped because m1 lacks layer_contrast cap; temperature & top_p carried.
  assert.deepEqual(carried.params, { temperature: 1.25, top_p: 0.9 });
  assert.equal(ds.carriedBar.element.hidden, false);
  assert.ok(carried.carriedKeys.includes('temperature'));

  // Clicking Reset performs a non-silent apply(basePresetParams) and triggers onAfterReset + rebuild.
  const beforeResetChanges = bagChanges;
  const findBtn = (node, label) => {
    if (!node || typeof node !== 'object') return null;
    if (node.tagName === 'BUTTON' && node.children?.some((n) => (n?.textContent ?? n) === label)) return node;
    for (const c of node.children || []) {
      const hit = findBtn(c, label);
      if (hit) return hit;
    }
    return null;
  };
  const resetBtn = findBtn(ds.carriedBar.element, 'Reset');
  assert.ok(resetBtn, 'expected Reset button on carried bar');
  resetBtn.dispatch('click');
  assert.deepEqual(ds.bag.snapshot(), { temperature: 0.7 });
  assert.equal(afterResetCalls, 1);
  assert.ok(bagChanges > beforeResetChanges, 'Reset must fire non-silent bag.onChange');
  assert.equal(ctx.rebuilds, 1);
  assert.equal(ds.carriedBar.element.hidden, true);

  // Auto-clear on manual edit.
  ds.showCarriedBar({ carriedKeys: ['temperature'], summary: 'temp 1.2' }, { temperature: 0.7 });
  assert.equal(ds.carriedBar.element.hidden, false);
  ds.bag.set('temperature', 0.8);
  assert.equal(ds.carriedBar.element.hidden, true);

  // Reconcile drops unsupported keys and emits droppedNote.
  ds.bag.set('layer_contrast', 0.5);
  const rec = ds.reconcile();
  assert.equal(rec.dropped.length, 1);
  assert.equal(rec.dropped[0].key, 'layer_contrast');
  assert.ok(statuses.length >= 1 && statuses.at(-1).includes('Layer contrast'));

  // No-document clear resets bag, carried bar, and badge.
  ds.showCarriedBar({ carriedKeys: ['temperature'], summary: 'temp 0.8' }, {});
  prompt = '';
  stack = [];
  media = [];
  ds.clearNoDocument();
  assert.deepEqual(ds.bag.snapshot(), {});
  assert.equal(ds.carriedBar.element.hidden, true);
  assert.equal(ctx.badges.at(-1).active, false);
});

test('drawerModelProps derives drawer getters from one model row with admin overlay', () => {
  const row = {
    id: 'gemma4',
    provider: 'mlx',
    capabilities: ['thinking', 'vision'],
    thinking_default: true,
    sampler_defaults: { temperature: 1.0 },
    sampler_sources: { temperature: 'vendor' },
    engine: {
      thinking: { switch: { variable: 'enable_thinking', default: true } },
      decoding: { request_fields: { value: ['temperature', 'enable_thinking'] } },
      speculative: { drafter: { value: 'gemma4-mtp' }, in_force: { value: true } },
    },
  };
  const adminRow = {
    id: 'gemma4',
    engine: {
      decoding: { request_fields: { value: ['temperature', 'enable_thinking', 'layer_contrast'] } },
    },
  };
  const props = drawerModelProps(() => row, { getAdminRow: () => adminRow });
  assert.deepEqual(props.caps(), ['thinking', 'vision']);
  assert.deepEqual(props.modelDefaults(), { enable_thinking: true });
  assert.deepEqual(props.samplerDefaults(), { temperature: 1.0 });
  assert.deepEqual(props.samplerSources(), { temperature: 'vendor' });
  assert.deepEqual(props.requestFields(), ['temperature', 'enable_thinking', 'layer_contrast']);
  assert.equal(props.provider(), 'mlx');
  assert.equal(props.hasDrafter(), true);
  assert.ok(props.thinking()?.switch);
});

test('createDocumentSettings wires Quick Guide presets and onApplyPreset into registerDrawer', async () => {
  const ctx = makeCtx();
  const samplePresets = [
    { id: 'p-reset', name: 'vendor-default', tags: ['default', 'reset'], params: {} },
    { id: 'p-xtc', name: 'creative-anti-cliche-xtc', tags: ['creative'], params: { temperature: 1.05, xtc_probability: 0.65 } },
  ];
  ctx.server.getPresets = async () => samplePresets;
  let stack = ['p-xtc'];
  const ds = createDocumentSettings(ctx, {
    noun: 'conversation',
    docId: () => 'c1',
    getModelRow: () => ({ id: 'm1', capabilities: ['chat'] }),
    getPrompt: () => 'keep me',
    setPrompt: () => { throw new Error('reset preset must not touch prompt'); },
    getStack: () => stack,
    setStack: (ids) => { stack = ids; },
    drawerConfig: {},
  });
  assert.equal(ctx.drawerRegs.length, 1);
  const reg = ctx.drawerRegs[0];
  assert.equal(typeof reg.presets, 'function');
  assert.equal(typeof reg.onApplyPreset, 'function');

  await ds.presetBar.refresh({ force: true });
  assert.deepEqual(reg.presets().map((p) => p.name), ['vendor-default', 'creative-anti-cliche-xtc']);

  ds.bag.set('temperature', 1.2);
  reg.onApplyPreset(samplePresets[0]);
  assert.deepEqual(ds.bag.snapshot(), {});
  assert.deepEqual(stack, ['p-reset']);
});
