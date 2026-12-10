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

const { createSettingsBag, defaultSettingsBag } = await import('../../frontend/js/settings.js');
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
    caps: ['thinking', 'steering'],
    steering: { axes: ['warm', 'concise'] },
  });
  const loomPanel = createSettingsPanel({
    bag: loomBag,
    idPrefix: 'loom-set',
    caps: ['thinking', 'steering'],
    steering: { axes: ['warm', 'concise'] },
  });

  const chatTemp = chatPanel.querySelector('#chat-set-temperature');
  const loomTemp = loomPanel.querySelector('#loom-set-temperature');
  assert.ok(chatTemp && loomTemp);

  chatTemp.value = '0.6';
  chatTemp.dispatch('input');
  assert.equal(chatBag.get('temperature'), 0.6);
  assert.equal(loomBag.get('temperature'), null);
  assert.equal(defaultSettingsBag.get('temperature'), null);
  assert.equal(chatEvents, 1);
  assert.equal(loomEvents, 0);

  loomTemp.value = '1.25';
  loomTemp.dispatch('input');
  assert.equal(loomBag.get('temperature'), 1.25);
  assert.equal(chatBag.get('temperature'), 0.6);
  assert.equal(loomEvents, 1);

  const loomWarm = loomPanel.querySelector('#loom-set-steering');
  loomWarm.value = '0.8';
  loomWarm.dispatch('input');
  assert.deepEqual(loomBag.get('steering'), { warm: 0.8 });
  assert.equal(chatBag.get('steering'), null);

  loomBag.reset();
  assert.deepEqual(loomBag.snapshot(), {});
  assert.equal(chatBag.get('temperature'), 0.6);
});

test('createSettingsPanel disabled mode locks inputs and notes greedy sampling', () => {
  const bag = createSettingsBag({ temperature: 0.7 });
  const panel = createSettingsPanel({ bag, disabled: true });
  const tempInput = panel.querySelector('#set-temperature');
  assert.equal(tempInput.disabled, true);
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
