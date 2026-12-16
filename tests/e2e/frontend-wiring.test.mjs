// Unit tests for frontend wiring fixes and load/config/engine/attachment helpers:
// - context-select.js & load-panel.js
// - model-config.js (buildPrefixSnapshotPanel gating & observed fallback)
// - engine.js (renderEngine, renderEngineCompact, thinking.budget)
// - core/server.js (modelHasCapability audio.kind fallback)
// - applets/chat/attachments.js (audio buildContentBlocks / editedContentBlocks / cap)
//
// Run with:
//   node --test tests/e2e/frontend-wiring.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

class FakeNode {
  constructor(tag = '#text', text = '') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.listeners = {};
    this.id = '';
    this.value = '';
    this.hidden = false;
    this.disabled = false;
    this.title = '';
    this.textContent = text;
    this.className = '';
    this.type = '';
    this.open = false;
    this.parentNode = null;
  }
  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === 'class') this.className = String(v);
    if (k === 'id') this.id = String(v);
  }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, extra = {}) {
    const event = { target: this, preventDefault() {}, stopPropagation() {}, ...extra };
    for (const fn of this.listeners[ev] || []) fn(event);
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n && typeof n === 'object') n.parentNode = this;
      this.children.push(n);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  insertBefore(node, ref) {
    const idx = ref ? this.children.indexOf(ref) : -1;
    node.parentNode = this;
    if (idx === -1) this.children.push(node);
    else this.children.splice(idx, 0, node);
  }
  focus() {}
  select() {}
  querySelector(sel) {
    const m = sel.match(/^option\[value="([^"]*)"\]$/);
    if (m) return this.find((n) => n.tagName === 'OPTION' && n.value === m[1]);
    return null;
  }
  find(pred) {
    if (pred(this)) return this;
    for (const c of this.children) {
      const hit = c?.find?.(pred);
      if (hit) return hit;
    }
    return null;
  }
  text() {
    if (this.tagName === '#TEXT') return this.textContent;
    return this.children.map((c) => (c?.text ? c.text() : String(c ?? ''))).join(' ');
  }
}

globalThis.Node = FakeNode;
globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => new FakeNode('#text', String(text)),
};
globalThis.FileReader = class FakeFileReader {
  readAsDataURL(blob) {
    blob.arrayBuffer().then((buf) => {
      this.result = `data:${blob.type || 'application/octet-stream'};base64,${Buffer.from(buf).toString('base64')}`;
      this.onload?.();
    }).catch((err) => this.onerror?.(err));
  }
};

const { ctxStepsFor } = await import('../../frontend/js/context-select.js');
const { createLoadPanel } = await import('../../frontend/js/load-panel.js');
const { buildPrefixSnapshotPanel } = await import('../../frontend/js/model-config.js');
const { renderEngine, renderEngineCompact } = await import('../../frontend/js/engine.js');
const { createServerStore } = await import('../../frontend/core/server.js');
const { ATTACH_KINDS, buildContentBlocks, editedContentBlocks } = await import('../../frontend/applets/chat/attachments.js');

test('ctxStepsFor includes power-of-two steps, non-pow2 ceiling, and off-grid stored ctx_size', () => {
  const row = {
    provider: 'gguf',
    config: { ctx_size: 12288 },
    engine: { context: { length: { value: 40960 } } },
  };
  assert.deepEqual(ctxStepsFor(row), [4096, 8192, 12288, 16384, 32768, 40960]);
});

test('createContextSelect & createLoadPanel handle Custom clamp/Escape, changed(), choicesToSend(), and describe()', () => {
  const ggufRow = {
    id: 'g1',
    provider: 'gguf',
    config: { ctx_size: null, flash_attn: null },
    engine: {
      context: { length: { value: 32768 }, running: { value: 16384 } },
      settings: { flash_attn: { value: 'on', auto: 'on', reason: 'default' } },
    },
  };
  const loadFields = (prov) => (prov === 'gguf'
    ? [
      { name: 'ctx_size', load_setting: true },
      { name: 'flash_attn', load_setting: true, enum: ['on', 'off', 'auto'], description: 'Flash attention' },
    ]
    : []);

  let changes = 0;
  const panel = createLoadPanel({
    currentModelId: () => 'g1',
    adminRow: () => ggufRow,
    loadFields,
    onChange: () => { changes++; },
  });
  panel.refresh();
  assert.equal(panel.changed(), false);
  assert.deepEqual(panel.choicesToSend(), { ctx_size: null, flash_attn: null });

  const ctxSelect = panel.element.find((n) => n.className === 'chat__ctx-select');
  const ctxCustom = panel.element.find((n) => n.className === 'chat__ctx-custom');
  const faSelect = panel.element.find((n) => n.className === 'chat__load-select');
  assert.ok(ctxSelect && ctxCustom && faSelect);

  // Pick Custom..., type a value below 512 -> clamps to 512 on Enter
  ctxSelect.value = 'custom';
  ctxSelect.dispatch('change');
  assert.equal(ctxCustom.hidden, false);
  ctxCustom.value = '100';
  ctxCustom.dispatch('keydown', { key: 'Enter' });
  assert.equal(ctxCustom.hidden, true);
  assert.equal(ctxSelect.value, '512');
  assert.equal(panel.changed(), true);

  // Pick Custom... again then Escape -> reverts to previous committed value ('512')
  ctxSelect.dispatch('focus');
  ctxSelect.value = 'custom';
  ctxSelect.dispatch('change');
  assert.equal(ctxCustom.hidden, false);
  ctxCustom.dispatch('keydown', { key: 'Escape' });
  assert.equal(ctxCustom.hidden, true);
  assert.equal(ctxSelect.value, '512');

  // Toggle flash_attn and check choicesToSend + describe
  faSelect.value = 'off';
  faSelect.dispatch('change');
  assert.deepEqual(panel.choicesToSend(), { ctx_size: 512, flash_attn: 'off' });
  assert.equal(panel.describe(panel.choicesToSend()), '512 context, flash attn off');
  assert.ok(changes >= 2);
});

test('buildPrefixSnapshotPanel hides on non-chat/diffusion/uncached MLX and falls back to observed prefix_snapshot', () => {
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'g', provider: 'gguf', engine: {} }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'e', provider: 'mlx', engine: { embedding: { dimensions: [768] } } }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'a', provider: 'mlx', engine: { audio: { kind: 'tts' } } }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'd', provider: 'mlx', engine: { decoding: { mode: { value: 'diffusion' } } } }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'u', provider: 'mlx', engine: { cache: { reuse_mode: { value: 'uncached' } } } }, onSaved() {}, onError() {} }), null);

  // Cached b1_runner MLX model with observed prefix_snapshot filename fallback
  const panel = buildPrefixSnapshotPanel({
    model: {
      id: 'qwen4',
      provider: 'mlx',
      loaded: true,
      config: {},
      engine: {
        cache: { reuse_mode: { value: 'cow_prefix_recurrent' } },
        decoding: { mode: { value: 'autoregressive' }, prefix_snapshot: { value: { filename: 'warm_sys.safetensors' } } },
      },
    },
    onSaved() {},
    onError() {},
  });
  assert.ok(panel, 'expected prefix snapshot panel for cached MLX model');
  assert.equal(panel.open, true);
  assert.ok(panel.text().includes('warm_sys.safetensors'), `expected filename in panel text: ${panel.text()}`);
});

test('renderEngine & renderEngineCompact surface thinking.budget and reuse_mode facts', () => {
  const engine = {
    runtime: { value: 'mlx-vlm', provenance: 'runtime' },
    context: { length: { value: 131072, provenance: 'model_files' } },
    cache: { reuse_mode: { value: 'cow_prefix', provenance: 'runtime' } },
    thinking: {
      switch: { variable: 'enable_thinking', default: true },
      budget: { enforced: true, mechanism: 'logit_processor' },
      depth: null,
    },
  };
  const full = renderEngine(engine);
  assert.ok(full.text().includes('budget'), `expected thinking budget row in renderEngine: ${full.text()}`);
  const compact = renderEngineCompact(engine);
  assert.ok(compact, 'expected compact engine readout');
  assert.ok(compact.text().includes('131072'), `expected context length in compact readout: ${compact.text()}`);
  assert.ok(compact.text().includes('cow_prefix'), `expected reuse_mode in compact readout: ${compact.text()}`);
});

test('server store supportsApplet falls back to engine.audio.kind when capabilities array is empty', async () => {
  const storeTts = createServerStore({
    async listModels() {
      return { data: [{ id: 'tts1', capabilities: [], engine: { audio: { kind: 'tts' } } }] };
    },
  });
  await storeTts.getModels();
  assert.equal(storeTts.supportsApplet({ requiresCapabilities: ['tts'] }), true);
  assert.equal(storeTts.supportsApplet({ requiresCapabilities: ['stt'] }), false);
  assert.equal(storeTts.supportsApplet({ requiresCapabilities: ['chat'] }), false);

  const storeStt = createServerStore({
    async listModels() {
      return { data: [{ id: 'stt1', capabilities: [], engine: { audio: { kind: 'stt' } } }] };
    },
  });
  await storeStt.getModels();
  assert.equal(storeStt.supportsApplet({ requiresCapabilities: ['stt'] }), true);
  assert.equal(storeStt.supportsApplet({ requiresCapabilities: ['tts'] }), false);
});

test('attachments audio funnel encodes base64 blocks, preserves kept audio on edit, and enforces MAX_ATTACH_AUDIO', async () => {
  assert.equal(ATTACH_KINDS.audio.max, 2);
  assert.equal(ATTACH_KINDS.audio.cap, 'audio');

  const keptAudio = { type: 'audio', source: { type: 'url', url: '/v1/conversations/c1/media/a1', media_type: 'audio/wav' } };
  const freshBlob = new Blob([new Uint8Array([82, 73, 70, 70])], { type: 'audio/wav' });

  const built = await buildContentBlocks('hello', [], [{ kept: keptAudio }, { blob: freshBlob, mediaType: 'audio/wav' }]);
  assert.equal(built.length, 3);
  assert.deepEqual(built[0], keptAudio);
  assert.equal(built[1].type, 'audio');
  assert.equal(built[1].source.type, 'base64');
  assert.equal(built[1].source.media_type, 'audio/wav');
  assert.equal(built[1].source.data, Buffer.from('RIFF').toString('base64'));
  assert.deepEqual(built[2], { type: 'text', text: 'hello' });

  const edited = await editedContentBlocks(
    [keptAudio, { type: 'text', text: 'old' }],
    'new',
    [],
    [{ kept: keptAudio }],
  );
  assert.deepEqual(edited, [keptAudio, { type: 'text', text: 'new' }]);
});
