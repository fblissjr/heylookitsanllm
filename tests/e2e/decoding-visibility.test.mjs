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

test('formatDecodingStats renders DoLa, LoopCD, and draft-blocked stamps', () => {
  assert.deepEqual(formatDecodingStats(null), []);
  assert.deepEqual(formatDecodingStats({}), []);

  assert.deepEqual(
    formatDecodingStats({
      layer_contrast: 1.0,
      layer_contrast_ref_layer: 27,
      draft_blocked: 'layer_contrast',
    }),
    ['DoLa x1 (L27, draft off)'],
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
    formatDecodingStats({
      thinking_loop_guard: 'strict',
      thinking_loop_broken_at: 412,
    }),
    ['loop broken @ 412t'],
  );

  assert.deepEqual(
    formatDecodingStats({ thinking_loop_guard: 'standard' }),
    [],
  );
});

test('activeDecodingSummary gates modifiers on capabilities and thinkingActive', () => {
  const all = activeDecodingSummary({
    caps: ['layer_contrast', 'thinking'],
    params: { layer_contrast: 1.0 },
    adminRow: null,
    thinkingActive: true,
  });
  assert.deepEqual(all.labels, ['DoLa x1']);
  assert.equal(all.focusSelector, '#set-layer_contrast');
  assert.match(all.details[0], /bypasses thinking/);

  // Capability gate drops layer_contrast if model lacks capability
  const noCap = activeDecodingSummary({
    caps: [],
    params: { layer_contrast: 1.0 },
    adminRow: null,
    thinkingActive: false,
  });
  assert.deepEqual(noCap.labels, []);
  assert.equal(noCap.focusSelector, null);
});
