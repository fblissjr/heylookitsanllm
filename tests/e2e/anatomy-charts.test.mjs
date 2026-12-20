import assert from 'node:assert/strict';
import test from 'node:test';

const {
  computeMetricRange,
  heatVars,
  recipeTagForRow,
  normalizeCircuitRow,
  buildLineChartSvg,
} = await import('../../frontend/applets/anatomy/charts.js');

test('anatomy charts: computeMetricRange and heatVars handle safety projection and generic metrics', () => {
  const tokens = [
    { metrics: { entropy: 0.2, safety_proj: 0.1 } },
    { metrics: { entropy: 1.8, safety_proj: 0.9 } },
  ];
  const entRange = computeMetricRange(tokens, 'entropy', null);
  assert.equal(entRange.min, 0);
  assert.equal(entRange.max, 1.8);
  const entHeat = heatVars('entropy', 1.8, null, entRange);
  assert.equal(entHeat.tone, 'entropy');
  assert.ok(entHeat.t > 0.5);

  const floor = { min_benign: 0.5, median_benign: 0.3, median_edgy: 0.85 };
  const safeRange = computeMetricRange(tokens, 'safety_proj', floor);
  assert.ok(safeRange.max >= 1.0);
  const safeAbove = heatVars('safety_proj', 0.9, floor, safeRange);
  assert.equal(safeAbove.tone, 'safety-hi');
  const safeBelow = heatVars('safety_proj', 0.1, floor, safeRange);
  assert.equal(safeBelow.tone, 'safety-lo');
});

test('anatomy charts: recipeTagForRow and normalizeCircuitRow emit canonical labels and deltas', () => {
  assert.equal(recipeTagForRow('shared_neurons', { layer: 12, neuron: 4 }), 'L12S4-0.5');
  assert.equal(recipeTagForRow('routed_experts', { layer: 5, expert: 7 }), 'L5E7-0.5');
  assert.equal(recipeTagForRow('ple_engrams', { layer: 1, dominant_stream: 2 }), 'L1P2-0.5');

  const norm = normalizeCircuitRow('shared_neurons', {
    layer: 12,
    neuron: 4,
    edgy_mean: 1.5,
    neutral_mean: 0.5,
    lift: 3.0,
  }, 0);
  assert.equal(norm.delta, 1.0);
  assert.equal(norm.ratio, 3.0);

  const ple = normalizeCircuitRow('ple_engrams', {
    stream_gates: [0.1, 0.9, 0.2, 0.1],
    max_gate: 0.9,
    gate_neutral: 0.3,
  }, 2);
  assert.equal(ple.id, 'PLE1_3');
  assert.equal(ple.dominant_stream, 1);
  assert.ok(Math.abs(ple.delta - 0.6) < 1e-9);
});

test('anatomy charts: buildLineChartSvg renders accessible SVG polyline and floor marker', () => {
  const profile = [
    { layer: 0, safety_proj: 0.1 },
    { layer: 1, safety_proj: 0.4 },
    { layer: 2, safety_proj: 0.8 },
  ];
  const out = buildLineChartSvg(profile, {
    series: [{ keys: ['safety_proj'], label: 'Safety', color: 'var(--viz-1)' }],
    floorLine: { value: 0.5, label: '0.50' },
    pleLayers: [1],
  });
  assert.match(out.svg.trim(), /^<svg\b/);
  assert.match(out.svg, /<polyline\b/);
  assert.match(out.svg, /L1 PLE/);
});
