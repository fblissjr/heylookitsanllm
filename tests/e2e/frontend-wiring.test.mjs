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
    this.returnValue = '';
    this.parentNode = null;
    this._classes = new Set();
    this.classList = {
      add: (...cls) => cls.forEach((c) => this._classes.add(c)),
      remove: (...cls) => cls.forEach((c) => this._classes.delete(c)),
      toggle: (cls, force) => {
        if (force === undefined) {
          if (this._classes.has(cls)) this._classes.delete(cls);
          else this._classes.add(cls);
        } else if (force) this._classes.add(cls);
        else this._classes.delete(cls);
      },
      contains: (cls) => this._classes.has(cls),
    };
    this.style = { setProperty() {} };
  }
  showModal() { this.open = true; }
  close(val = '') { this.returnValue = val; this.open = false; this.dispatch('close'); }
  remove() {}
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
  body: new FakeNode('body'),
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
const { createEl, armedConfirm } = await import('../../frontend/js/utils.js');
const { createPromptSection } = await import('../../frontend/js/prompt-section.js');
const { attachableFiles } = await import('../../frontend/applets/chat/attachments.js');
const { createLoadPanel } = await import('../../frontend/js/load-panel.js');
const { buildPrefixSnapshotPanel } = await import('../../frontend/js/model-config.js');
const { isTemplateVariant, appliedVariant, sourceLabel, fmtDelta, thinkingSummary, stabilityNote } = await import('../../frontend/js/model-template-editor.js');
const { renderEngine, renderEngineCompact } = await import('../../frontend/js/engine.js');
const { createServerStore } = await import('../../frontend/core/server.js');
const { createApplet } = await import('../../frontend/core/applet.js');
const { ATTACH_KINDS, buildContentBlocks, editedContentBlocks } = await import('../../frontend/applets/chat/attachments.js');
const { formatStats, formatStatsCompact, buildTelemetryDetailsEl } = await import('../../frontend/applets/chat/thread.js');
const { formatModelCacheOccupancy, formatCacheVision, summarizeRecord } = await import('../../frontend/applets/perf/index.js');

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

test('buildPrefixSnapshotPanel hides on non-chat/uncached MLX and falls back to observed prefix_snapshot', () => {
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'g', provider: 'gguf', engine: {} }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'e', provider: 'mlx', engine: { embedding: { dimensions: [768] } } }, onSaved() {}, onError() {} }), null);
  assert.equal(buildPrefixSnapshotPanel({ model: { id: 'a', provider: 'mlx', engine: { audio: { kind: 'tts' } } }, onSaved() {}, onError() {} }), null);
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
    runtime: { value: 'mlx', provenance: 'runtime' },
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

test('chat formatStats & buildTelemetryDetailsEl surface prefill, vision split, speculative efficiency, and durations', () => {
  const stats = {
    output_tokens: 120,
    generation_tps: 48.5,
    prompt_tps: 960.4,
    ttft_ms: 145,
    request_duration_ms: 2640,
    generation_duration_ms: 2495,
    thinking_duration_ms: 1100,
    content_duration_ms: 1395,
    peak_memory_gb: 24.3,
    cache: {
      outcome: 'reused',
      cached_tokens: 2048,
      prompt_tokens: 3072,
      vision_total_images: 2,
      vision_cached_images: 2,
      vision_feature_hits: 1,
      vision_prefix_skipped: 1,
    },
    speculative: {
      accepted: 72,
      drafted: 100,
      emitted: 120,
      acceptance_rate: 0.72,
      draft_share: 0.6,
      rounds: 30,
      block_size: 4,
      tokens_per_round: 3.4,
      rounds_per_second: 14.2,
      hit_cap_rate: 0.5,
    },
    decoding: {
      draft_blocked: 'pipeline_parallel',
    },
  };

  const summary = formatStats(stats);
  assert.match(summary, /120 tokens/);
  assert.match(summary, /48\.5 tok\/s/);
  assert.match(summary, /prefill 960 t\/s/);
  assert.match(summary, /cache 2k\/3k \(67%\)/);
  assert.match(summary, /v-hit 2\/2 \(feat 1, prefix 1\)/);
  assert.match(summary, /draft 72% \(72\/100, 3\.40 t\/r\)/);
  assert.match(summary, /draft off \(pipeline\)/);
  assert.match(summary, /24\.3 GB peak/);

  const details = buildTelemetryDetailsEl(stats);
  assert.ok(details, 'expected telemetry details receipt even without sampling values');
  const text = details.text();
  assert.match(text, /TTFT 145 ms/);
  assert.match(text, /total 2\.64s/);
  assert.match(text, /think 1\.10s/);
  assert.match(text, /content 1\.40s/);
  assert.match(text, /draft block 4/);
  assert.match(text, /30 rounds/);
  assert.match(text, /3\.40 tok\/round/);
  assert.match(text, /14\.2 rounds\/s/);
  assert.match(text, /hit cap 50%/);
});

test('perf helpers format cache occupancy, vision split, and metrics JSONL records', () => {
  assert.equal(formatModelCacheOccupancy({}), '');
  const occ = formatModelCacheOccupancy({
    prefix_cache_mb: 512,
    prefix_cache_entries: 3,
    vision_cache_mb: 128,
    vision_cache_entries: 4,
  });
  assert.match(occ, /prefix 512 MB \(3\)/);
  assert.match(occ, /vision 128 MB \(4\)/);

  assert.equal(formatCacheVision({ vision_total_images: 0 }), '--');
  assert.equal(
    formatCacheVision({
      vision_total_images: 3,
      vision_cached_images: 2,
      vision_feature_hits: 1,
      vision_prefix_skipped: 1,
    }),
    '2/3 (feat 1, prefix 1)',
  );

  const line = summarizeRecord({
    model: 'gemma-4-31B-it-8bit',
    tokens_per_second: 32.5,
    prompt_tps: 840.2,
    total_ms: 1500,
    cache_outcome: 'reused',
    cache_cached_tokens: 1024,
    cache_prompt_tokens: 2048,
    vision_total_images: 2,
    vision_cached_images: 2,
    spec_accepted: 40,
    spec_drafted: 60,
    spec_rounds: 15,
  });
  assert.match(line, /gemma-4-31B-it-8bit/);
  assert.match(line, /32\.5 tok\/s/);
  assert.match(line, /prefill 840 t\/s/);
  assert.match(line, /cache reused 1k\/2k/);
  assert.match(line, /v-hit 2\/2/);
  assert.match(line, /draft 40\/60 \(15r\)/);
});

test('Wave F1/F2: createEl skips undefined/null props; context-select commits on input without blur and keeps beforeCustom', () => {
  const btn = createEl('button', { type: 'button', 'aria-pressed': undefined, role: null, title: 'ok' }, ['Go']);
  assert.equal('aria-pressed' in btn.attrs, false);
  assert.equal('role' in btn.attrs, false);
  assert.equal(btn.title, 'ok');

  const ggufRow = {
    id: 'g2',
    provider: 'gguf',
    config: { ctx_size: 4096 },
    engine: { context: { length: { value: 32768 }, running: { value: 4096 } } },
  };
  let changes = 0;
  const panel = createLoadPanel({
    currentModelId: () => 'g2',
    adminRow: () => ggufRow,
    loadFields: () => [{ name: 'ctx_size', load_setting: true }],
    onChange: () => { changes++; },
  });
  panel.refresh();
  const ctxSelect = panel.element.find((n) => n.className === 'chat__ctx-select');
  const ctxCustom = panel.element.find((n) => n.className === 'chat__ctx-custom');

  // Open Custom..., then re-focus select while Custom is active: Escape must restore '4096', not 'custom'.
  ctxSelect.dispatch('focus');
  ctxSelect.value = 'custom';
  ctxSelect.dispatch('change');
  ctxSelect.dispatch('focus');
  ctxCustom.dispatch('keydown', { key: 'Escape' });
  assert.equal(ctxSelect.value, '4096');

  // WebKit blur-on-tap: typing into Custom fires input -> changed() true & choiceToSend() uses live value without blur.
  ctxSelect.dispatch('focus');
  ctxSelect.value = 'custom';
  ctxSelect.dispatch('change');
  const beforeChanges = changes;
  ctxCustom.value = '12288';
  ctxCustom.dispatch('input');
  assert.ok(changes > beforeChanges, 'typing in custom context input must notify onChange');
  assert.equal(panel.changed(), true);
  assert.deepEqual(panel.choicesToSend(), { ctx_size: 12288 });
  assert.equal(ctxCustom.hidden, true);
  assert.equal(ctxSelect.value, '12288');
});

test('Wave F1: prompt-section Clear and post-debounce Cancel persist immediately to server', async () => {
  const prevWin = globalThis.window;
  globalThis.window = { innerHeight: 800 };
  try {
    let stored = 'Original prompt';
    const persisted = [];
    const ctx = {
      alive: true,
      onTeardown: () => () => {},
      onHide: () => () => {},
    };
    const section = createPromptSection(ctx, {
      owner: () => 'conv-1',
      get: () => stored,
      set: (v) => { stored = v ?? ''; },
      persist: (v, docId) => { persisted.push({ docId, value: v }); },
    });

    // Open full-screen sheet via Edit button
    const editBtn = section.element.find((n) => n.className.includes('sysprompt-card__edit'));
    editBtn.dispatch('click');
    const sheet = document.body.children.find((n) => n.className === 'sysprompt-sheet');
    assert.ok(sheet?.open);

    // 1. Untouched Cancel skips redundant PUT
    const cancelBtn = sheet.find((n) => n.className.includes('sysprompt-sheet__cancel'));
    cancelBtn.dispatch('click');
    assert.equal(persisted.length, 0);

    // 2. Clear with zero prior keystrokes (debounce timer === null) must persist null
    editBtn.dispatch('click');
    const clearBtn = sheet.find((n) => n.className.includes('sysprompt-clear'));
    clearBtn.dispatch('click'); // arm
    clearBtn.dispatch('click'); // confirm
    assert.deepEqual(persisted, [{ docId: 'conv-1', value: null }]);

    // 3. Cancel after Clear (when openSnapshot was 'Original prompt') must persist original back
    cancelBtn.dispatch('click');
    assert.deepEqual(persisted, [
      { docId: 'conv-1', value: null },
      { docId: 'conv-1', value: 'Original prompt' },
    ]);
    section.release();
  } finally {
    if (prevWin === undefined) delete globalThis.window;
    else globalThis.window = prevWin;
  }
});

test('Wave F2: createServerStore.updateAdminRow on unloaded cache does not suppress full admin fetch', async () => {
  let adminFetches = 0;
  const store = createServerStore({
    listModels: async () => ({ data: [] }),
    adminListModels: async () => {
      adminFetches++;
      return {
        models: [
          { id: 'm1', loaded: true },
          { id: 'm2', loaded: false },
        ],
      };
    },
    presetSchema: async () => ({ fields: [] }),
  });

  // Patching one row before initial adminListModels must not mark the cache fresh.
  store.updateAdminRow({ id: 'm1', loaded: true });
  const rows = await store.getAdminModels();
  assert.equal(adminFetches, 1);
  assert.equal(rows.length, 2);
});

test('Wave F3/F4: attachableFiles accepts empty-MIME HEIC/HEIF photos and armedConfirm updates/restores aria-label', () => {
  const heic = { name: 'IMG_0042.HEIC', type: '' };
  const svg = { name: 'icon.svg', type: 'image/svg+xml' };
  const pdf = { name: 'doc.pdf', type: '' };
  const matched = attachableFiles([heic, svg, pdf]);
  assert.deepEqual(matched.map((f) => f.name), ['IMG_0042.HEIC']);

  const btn = createEl('button', { type: 'button', 'aria-label': 'Delete conversation' }, ['Delete']);
  btn.getAttribute = (k) => btn.attrs[k] ?? null;
  let fired = 0;
  armedConfirm(btn, () => { fired += 1; }, 'Confirm?');
  btn.dispatch('click');
  assert.equal(fired, 0);
  assert.equal(btn.attrs['aria-label'], 'Confirm? — Delete conversation');
  btn.disarm();
  assert.equal(btn.attrs['aria-label'], 'Delete conversation');
});

test('audio and video attachment prepare() do not allocate unused previewUrl Blob URLs', async () => {
  const audioFile = { name: 'clip.wav', type: 'audio/wav', size: 128 };
  const videoFile = { name: 'clip.mp4', type: 'video/mp4', size: 1024 };
  const origCreate = URL.createObjectURL;
  let createCalls = 0;
  URL.createObjectURL = () => {
    createCalls += 1;
    return 'blob:unexpected';
  };
  try {
    const audioEntry = await ATTACH_KINDS.audio.prepare(audioFile);
    const videoEntry = await ATTACH_KINDS.video.prepare(videoFile);
    assert.equal(createCalls, 0);
    assert.equal('previewUrl' in audioEntry, false);
    assert.equal('previewUrl' in videoEntry, false);
    assert.equal(audioEntry.name, 'clip.wav');
    assert.equal(videoEntry.sizeBytes, 1024);
  } finally {
    URL.createObjectURL = origCreate;
  }
});

test('formatStatsCompact keeps mobile summary 1-line while preserving backend anomaly tags', () => {
  const normal = formatStatsCompact({
    output_tokens: 120,
    generation_tps: 48.5,
    cache: { outcome: 'reused', cached_tokens: 2048, prompt_tokens: 3072 },
    decoding: { dola_alpha: 0.75, dola_layer: 18 },
  }, { isFollowUp: true });
  assert.equal(normal, '120 tok · 48.5 tok/s · 67% cache');

  const firstTurnMiss = formatStatsCompact({
    output_tokens: 80,
    generation_tps: 30.0,
    cache: { outcome: 'miss', cached_tokens: 0, prompt_tokens: 100 },
  }, { isFollowUp: false });
  assert.equal(firstTurnMiss, '80 tok · 30.0 tok/s');

  const anomalies = formatStatsCompact({
    output_tokens: 90,
    generation_tps: 25.0,
    cache: { outcome: 'miss', cached_tokens: 0, prompt_tokens: 500 },
    decoding: { thinking_loop_broken_at: 412, draft_blocked: 'dola' },
  }, { isFollowUp: true });
  assert.match(anomalies, /loop cut/);
  assert.match(anomalies, /cache miss/);
  assert.match(anomalies, /no draft/);
});

test('Wave 1: createApplet provides NOOP_SHELL viewport oracle and auto-cleaned ctx.listen / ctx.onKey', async () => {
  const target = new EventTarget();
  const seen = [];
  let shellOracleOk = false;
  let unsub = null;

  const applet = createApplet({
    setup(ctx) {
      shellOracleOk = (
        ctx.shell.isCompact() === false
        && ctx.shell.isPhoneLandscape() === false
        && ctx.shell.isTouch() === false
        && ctx.shell.isFinePointer() === false
        && ctx.shell.prefersReducedMotion() === false
        && typeof ctx.shell.onLayoutChange(() => {}) === 'function'
      );
      unsub = ctx.listen(target, 'ping', () => seen.push('ping'));
      ctx.onKey((e) => seen.push(`key:${e.key}`), { target });
      ctx.onKey((e) => seen.push(`input:${e.key}`), { target, allowInInputs: true });
      ctx.onKey((e) => seen.push(`susp:${e.key}`), { target, whenSuspended: true });
    },
  });

  await applet.mount({});
  assert.equal(shellOracleOk, true);

  const keyEvt = (key, tagName) => {
    const ev = new Event('keydown');
    Object.defineProperty(ev, 'key', { value: key });
    Object.defineProperty(ev, 'target', { value: { tagName } });
    return ev;
  };
  target.dispatchEvent(new Event('ping'));
  target.dispatchEvent(keyEvt('x', 'DIV'));
  target.dispatchEvent(keyEvt('y', 'INPUT'));
  assert.deepEqual(seen, ['ping', 'key:x', 'input:x', 'susp:x', 'input:y']);

  seen.length = 0;
  applet.suspend();
  target.dispatchEvent(keyEvt('z', 'DIV'));
  assert.deepEqual(seen, ['susp:z']);

  unsub();
  target.dispatchEvent(new Event('ping'));
  assert.deepEqual(seen, ['susp:z']);

  await applet.activate();
  await applet.unmount();
  seen.length = 0;
  target.dispatchEvent(keyEvt('w', 'DIV'));
  assert.deepEqual(seen, []);
});

test('Wave 3.1: model-template-editor pure helpers classify variants, format deltas, and summarize thinking', () => {
  assert.equal(isTemplateVariant({ provenance: 'heylook variant' }), true);
  assert.equal(isTemplateVariant({ provenance: 'bundled variant' }), true);
  assert.equal(isTemplateVariant({ provenance: 'model file' }), false);
  // The override names the variant it is a byte-for-byte copy of; an edited one names none.
  const lib = { source: 'library: gemma4/01-clean-creative', provenance: 'bundled variant', sha256: 'aa' };
  const other = { source: 'library: gemma4/04-bare-direct', provenance: 'bundled variant', sha256: 'bb' };
  const vendorFile = { source: 'chat_template.jinja', provenance: 'model file', sha256: 'aa' };
  const override = (sha256) => ({ source: 'heylook override', provenance: 'heylook override', sha256, in_force: true });
  assert.equal(appliedVariant([override('aa'), vendorFile, lib, other]), lib);
  assert.equal(appliedVariant([override('cc'), lib, other]), null);
  assert.equal(appliedVariant([{ ...vendorFile, in_force: true }, lib]), null);
  assert.equal(sourceLabel(lib, lib), 'library: gemma4/01-clean-creative (applied)');
  assert.equal(sourceLabel(override('aa'), lib), 'heylook override (in force)');
  assert.equal(sourceLabel(other, lib), 'library: gemma4/04-bare-direct');
  assert.equal(fmtDelta(null, 'tok vs vendor'), null);
  assert.equal(fmtDelta(0, 'tok vs vendor'), '±0 tok vs vendor');
  assert.equal(fmtDelta(12, 'tok vs vendor'), '+12 tok vs vendor');
  assert.equal(fmtDelta(-5, 'ch vs vendor'), '-5 ch vs vendor');
  assert.equal(thinkingSummary(null), 'Thinking controls: unknown (no template to judge).');
  assert.match(thinkingSummary({
    template: 'clean.jinja',
    switch: 'enable_thinking',
    depth: { variable: 'reasoning_effort', values: ['low', 'high'], default: 'low', unknown: 'error' },
  }), /clean\.jinja.*enable_thinking.*low, high/);
  // Include-only replay cost is its own sentence, and null (not replayed) says nothing.
  assert.equal(stabilityNote({ prefix_stable: true, replay_stable: null }), '');
  assert.match(stabilityNote({ prefix_stable: true, replay_stable: false, replay_note: 'x' }), /Include, it re-reads earlier thinking every turn: x\./);
});
