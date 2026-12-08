// Unit tests for frontend/js/model-config.js buildCotThermostatPanel.
// Run with:
//   node --test tests/e2e/cot-thermostat-panel.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

class FakeNode {
  constructor(tag = '#text', text = '') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.listeners = {};
    this.disabled = false;
    this.value = '';
    this.hidden = false;
    this.textContent = text;
    this.className = '';
    this.type = '';
    this.open = false;
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === 'class') this.className = String(v);
    else if (k === 'value') this.value = String(v);
    else if (k === 'type') this.type = String(v);
    else if (k === 'open') this.open = Boolean(v);
  }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  async click() {
    for (const fn of this.listeners.click || []) await fn({ target: this });
  }
  append(...nodes) { this.children.push(...nodes); }
  text() {
    if (this.tagName === '#TEXT') return this.textContent;
    return this.children.map((c) => (c.text ? c.text() : String(c))).join('');
  }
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
globalThis.window = { location: { origin: 'http://127.0.0.1:8000' } };

let lastFetch = null;
let fetchResponse = null;
globalThis.fetch = async (url, opts) => {
  lastFetch = { url, method: opts?.method, body: opts?.body ? JSON.parse(opts.body) : null };
  return {
    ok: true,
    status: 200,
    headers: { get: () => 'application/json' },
    json: async () => fetchResponse,
    text: async () => JSON.stringify(fetchResponse),
  };
};

const { buildCotThermostatPanel } = await import('../../frontend/js/model-config.js');

test('buildCotThermostatPanel returns null for non-MLX or unconfigured models', () => {
  assert.equal(
    buildCotThermostatPanel({
      model: { id: 'g', provider: 'gguf', config: { cot_thermostat_path: 'x.safetensors' } },
      onSaved: () => {},
      onError: () => {},
    }),
    null,
  );
  assert.equal(
    buildCotThermostatPanel({
      model: { id: 'm', provider: 'mlx', config: {} },
      onSaved: () => {},
      onError: () => {},
    }),
    null,
  );
});

test('buildCotThermostatPanel renders scale, sends live PATCH, and validates range', async () => {
  const saved = [];
  const errors = [];
  const model = {
    id: 'Qwen4-35B-A3B-MLX-8bit',
    provider: 'mlx',
    config: {
      cot_thermostat_path: '/models/Qwen4/qwen4_cot_thermostat_v1.safetensors',
      cot_thermostat_scale: 1.0,
    },
  };

  const panel = buildCotThermostatPanel({
    model,
    onSaved: (m, note) => saved.push({ m, note }),
    onError: (msg) => errors.push(msg),
  });
  assert.ok(panel, 'expected panel element');

  const summary = panel.find((n) => n.tagName === 'SUMMARY');
  assert.equal(summary.text(), 'CoT thermostat · x1 (qwen4_cot_thermostat_v1.safetensors)');

  const offBtn = panel.find((n) => n.tagName === 'BUTTON' && n.text() === 'Off (0)');
  const halfBtn = panel.find((n) => n.tagName === 'BUTTON' && n.text() === '0.5');
  const applyBtn = panel.find((n) => n.tagName === 'BUTTON' && n.text() === 'Apply');
  const input = panel.find((n) => n.tagName === 'INPUT');
  assert.ok(offBtn && halfBtn && applyBtn && input);

  // Clicking Off (0) sends PATCH with cot_thermostat_scale: 0
  fetchResponse = { model: { ...model, config: { ...model.config, cot_thermostat_scale: 0 } } };
  await offBtn.click();
  assert.equal(lastFetch.method, 'PATCH');
  assert.equal(lastFetch.url, '/v1/admin/models/Qwen4-35B-A3B-MLX-8bit');
  assert.deepEqual(lastFetch.body, { config: { cot_thermostat_scale: 0 } });
  assert.equal(saved.length, 1);
  assert.match(saved[0].note, /off \(stock forward pass\)/);

  // Clicking 0.5 sends PATCH with cot_thermostat_scale: 0.5
  fetchResponse = { model: { ...model, config: { ...model.config, cot_thermostat_scale: 0.5 } } };
  await halfBtn.click();
  assert.deepEqual(lastFetch.body, { config: { cot_thermostat_scale: 0.5 } });
  assert.match(saved[1].note, /x0\.5/);

  // Out-of-range numeric input (> 2) rejects client-side without calling fetch
  lastFetch = null;
  input.value = '3.5';
  await applyBtn.click();
  assert.equal(lastFetch, null);
  assert.equal(errors.length, 1);
  assert.match(errors[0], /between 0 and 2/);

  // Clicking Apply with the already-saved scale skips a redundant PATCH
  lastFetch = null;
  input.value = '1';
  await applyBtn.click();
  assert.equal(lastFetch, null);
  assert.equal(saved.length, 3);
  assert.match(saved[2].note, /already at x1/);
});
