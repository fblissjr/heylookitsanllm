// Unit tests for decoding visibility helpers in frontend/js/engine.js.
// Run with:
//   node --test tests/e2e/decoding-visibility.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

class FakeNode {
  constructor(tag = '#text', text = '') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.textContent = text;
    this.className = '';
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === 'class') this.className = String(v);
  }
  append(...nodes) { this.children.push(...nodes); }
  text() {
    if (this.tagName === '#TEXT') return this.textContent;
    return this.children.map((c) => (c.text ? c.text() : String(c))).join(' ');
  }
}

globalThis.Node = FakeNode;
globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => new FakeNode('#text', String(text)),
};

const {
  formatDecodingStats,
  activeDecodingSummary,
  renderEngineCompact,
} = await import('../../frontend/js/engine.js');

test('formatDecodingStats renders DoLa, CoT thermostat, weight patch, and draft-blocked stamps', () => {
  assert.deepEqual(formatDecodingStats(null), []);
  assert.deepEqual(formatDecodingStats({}), []);

  assert.deepEqual(
    formatDecodingStats({
      layer_contrast: 1.0,
      layer_contrast_ref_layer: 27,
      cot_thermostat_scale: 1.0,
      weight_patch_scale: 0.5,
      draft_blocked: 'layer_contrast',
    }),
    ['DoLa x1 (L27, draft off)', 'CoT thermo x1', 'weight patch x0.5'],
  );

  assert.deepEqual(
    formatDecodingStats({
      loop_contrast: 0.75,
      draft_blocked: 'loop_contrast',
    }),
    ['LoopCD x0.75 (draft off)'],
  );

  assert.deepEqual(
    formatDecodingStats({ draft_blocked: 'max_context' }),
    ['draft off (context cap)'],
  );

  assert.deepEqual(
    formatDecodingStats({ draft_blocked: 'logits_processor' }),
    ['draft off (processor)'],
  );

  assert.deepEqual(
    formatDecodingStats({ steering: { warm: 0.5, concise: -0.25, idle: 0 } }),
    ['steer warm +0.5, concise -0.25'],
  );
});

test('activeDecodingSummary gates modifiers on capabilities, scale, and thinkingActive', () => {
  const mlxRow = {
    provider: 'mlx',
    config: {
      cot_thermostat_path: '/models/qwen4_cot_thermostat_v1.safetensors',
      cot_thermostat_scale: 1.0,
      weight_patch_path: '/models/qwen4_patch.safetensors',
      weight_patch_scale: 0.5,
    },
  };

  // All armed when thinking is active
  const all = activeDecodingSummary({
    caps: ['layer_contrast', 'thinking'],
    params: { layer_contrast: 1.0 },
    adminRow: mlxRow,
    thinkingActive: true,
  });
  assert.deepEqual(all.labels, ['DoLa x1', 'CoT thermo x1', 'weight patch x0.5']);
  assert.equal(all.focusSelector, '#set-layer_contrast');
  assert.match(all.details[0], /bypasses thinking/);

  // CoT thermostat hidden when thinking is off
  const noThink = activeDecodingSummary({
    caps: ['thinking'],
    params: {},
    adminRow: mlxRow,
    thinkingActive: false,
  });
  assert.deepEqual(noThink.labels, ['weight patch x0.5']);
  assert.equal(noThink.focusSelector, 'input[aria-label="Weight patch scale"]');

  // Capability gate drops layer_contrast if model lacks capability
  const noCap = activeDecodingSummary({
    caps: [],
    params: { layer_contrast: 1.0, steering: { warm: 0.5 } },
    adminRow: null,
    thinkingActive: false,
  });
  assert.deepEqual(noCap.labels, []);
  assert.equal(noCap.focusSelector, null);

  // Multi-axis steering chip & focus target when model offers 'steering'
  const steered = activeDecodingSummary({
    caps: ['steering', 'thinking'],
    params: { steering: { warm: 0.6, direct: -0.4 } },
    adminRow: null,
    thinkingActive: true,
  });
  assert.deepEqual(steered.labels, ['steer warm +0.6, direct -0.4']);
  assert.equal(steered.focusSelector, '#set-steering');
  assert.match(steered.details[0], /preserves prefix cache and speculative drafting/);
});

test('renderEngineCompact shows cot thermostat and weight patch rows when present', () => {
  const el = renderEngineCompact({
    runtime: { value: 'mlx-vlm', provenance: 'observed', source: 'mlx' },
    context: {},
    template: { origin: { value: 'jinja', provenance: 'observed', source: 'template' } },
    decoding: {
      cot_thermostat: {
        value: 'qwen4_cot_thermostat_v1.safetensors (x1)',
        provenance: 'observed',
        source: 'floor-safe CoT thermostat active inside thinking',
      },
      weight_patch: {
        value: 'patch.safetensors (x0.5)',
        provenance: 'observed',
        source: 'applied 4 floating-point weight deltas',
      },
    },
  });
  const text = el.text();
  assert.match(text, /cot thermostat/);
  assert.match(text, /qwen4_cot_thermostat_v1\.safetensors \(x1\)/);
  assert.match(text, /weight patch/);
  assert.match(text, /patch\.safetensors \(x0\.5\)/);
});
