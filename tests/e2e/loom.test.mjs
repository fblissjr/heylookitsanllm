// Pure-JS unit tests for /loom headless core (weave.js + substrates.js).
// Run via: node --test tests/e2e/loom.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createWeave,
  nodeText,
  setNodeText,
  getPath,
  getChildren,
  getSiblings,
  ensureMedia,
  addImageBlock,
  addReticle,
  removeReticle,
  appendNode,
  splitNodeAt,
  toggleStar,
  getStarredNodes,
  getWeaveStats,
  computeCanvasLayout,
  deleteSubtree,
  serializeWeave,
  deserializeWeave,
  isSafeImageDataUrl,
} from '../../frontend/applets/loom/weave.js';

import {
  FORK_LENSES,
  availableForkLenses,
  resolveArmOverride,
  FROZEN_TUPLE_PREFIX,
  SEED_STOP_TOKENS,
  buildSeedPrompt,
  parseTupleRoll,
  extractSpeakers,
  sanitizeParamsForModel,
  compileMessagesRequest,
} from '../../frontend/applets/loom/substrates.js';
import { normalizeUsage } from '../../frontend/applets/loom/runner.js';

const SAMPLE_IMG = {
  dataUrl: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
  mediaType: 'image/png',
  w: 64,
  h: 64,
  name: 'scene.png',
};

test('weave: tree CRUD, splitNodeAt reparenting, and deleteSubtree', () => {
  const w = createWeave({ title: 'Test', text: 'Alpha beta gamma.' });
  const c1 = appendNode(w, w.rootId, { kind: 'gen', text: ' Child 1.' });
  const gc1 = appendNode(w, c1.id, { kind: 'gen', text: ' Grandchild 1.' });

  assert.equal(getPath(w, gc1.id).length, 3);
  assert.equal(getPath(w, gc1.id).map(nodeText).join(''), 'Alpha beta gamma. Child 1. Grandchild 1.');

  // Split c1 mid-text: gc1 must reparent under the tail half!
  const split = splitNodeAt(w, c1.id, 6);
  assert.ok(split);
  assert.equal(nodeText(w.nodes[split.headId]), ' Child');
  assert.equal(nodeText(w.nodes[split.tailId]), ' 1.');
  assert.equal(w.nodes[gc1.id].parentId, split.tailId);
  assert.equal(w.activeId, split.headId);

  // Fork a new sibling off the split head
  const alt = appendNode(w, split.headId, { kind: 'gen', text: ' 2.' });
  assert.equal(getSiblings(w, alt.id).length, 2);

  // Delete subtree cleans up tail + grandchild
  assert.equal(deleteSubtree(w, split.tailId), true);
  assert.equal(w.nodes[split.tailId], undefined);
  assert.equal(w.nodes[gc1.id], undefined);
  assert.equal(getChildren(w, split.headId).length, 1);

  // Root cannot be deleted
  assert.equal(deleteSubtree(w, w.rootId), false);
});

test('weave: its prompt, presets and samplers are saved with it, and an older file has none', () => {
  const w = createWeave({ text: 'Scene' });
  assert.equal(deserializeWeave(serializeWeave(w)).settings, null);
  w.settings = { systemPrompt: 'Write clipped noir.', presetIds: ['p1'], params: { min_p: 0.07 } };
  assert.deepEqual(deserializeWeave(JSON.stringify(serializeWeave(w))).settings, w.settings);
});

test('weave: media deduplication, reticles, and text-only fallback serialization', () => {
  const w = createWeave({ text: 'Scene' });
  const ref1 = ensureMedia(w, SAMPLE_IMG);
  const ref2 = ensureMedia(w, { ...SAMPLE_IMG });
  assert.equal(ref1, ref2);
  assert.equal(Object.keys(w.media).length, 1);

  addImageBlock(w, w.rootId, SAMPLE_IMG, 'scene');
  const p1 = addReticle(w, w.rootId, ref1, { x: 0.25, y: 0.75 });
  const p2 = addReticle(w, w.rootId, ref1, { x: 0.8, y: 0.2 });
  assert.equal(p1.n, 1);
  assert.equal(p2.n, 2);
  assert.equal(removeReticle(w, w.rootId, ref1, 1), true);
  // Remaining pin renumbers cleanly to #1
  assert.equal(w.nodes[w.rootId].blocks.find((b) => b.type === 'image').reticles[0].n, 1);

  const textOnly = serializeWeave(w, { includeMedia: false });
  assert.deepEqual(textOnly.media, {});
  const roundTripped = deserializeWeave(JSON.stringify(textOnly));
  assert.equal(nodeText(roundTripped.nodes[roundTripped.rootId]), 'Scene');
  assert.deepEqual(roundTripped.media, {});
});

test('substrates: v2.0.316 guard strips reasoning_effort/thinking_budget when thinking is forced off', () => {
  const qwen4 = {
    id: 'Qwen4-35B-A3B-MLX-8bit',
    provider: 'mlx',
    capabilities: ['chat', 'vision', 'thinking', 'reasoning_effort', 'thinking_budget', 'layer_contrast'],
  };
  const { params, warnings } = sanitizeParamsForModel(
    {
      temperature: 3.5, // clamped to 2.0
      reasoning_effort: 'high',
      thinking_budget_tokens: 1024,
      layer_contrast: 0.6,
    },
    qwen4,
    { forceNoThinking: true },
  );

  assert.equal(params.temperature, 2.0);
  assert.equal(params.thinking, false);
  assert.equal('reasoning_effort' in params, false);
  assert.equal('thinking_budget_tokens' in params, false);
  assert.equal(params.layer_contrast, 0.6);
  assert.equal(warnings.length, 0);

  // Model without 'layer_contrast' capability drops layer_contrast with warning
  const plain = { id: 'Plain-Model', provider: 'mlx', capabilities: ['chat'] };
  const res2 = sanitizeParamsForModel({ reasoning_effort: 'high', layer_contrast: 0.5 }, plain, { forceNoThinking: true });
  assert.equal('thinking' in res2.params, false);
  assert.equal('layer_contrast' in res2.params, false);
  assert.equal(res2.warnings.length, 1);
  assert.match(res2.warnings[0], /layer_contrast/);
  assert.equal('reasoning_effort' in res2.params, false);
});

test('substrates: frozen prefix stays byte-identical across seed rolls, honors locks, preserves [brackets]', () => {
  assert.equal(SEED_STOP_TOKENS.includes(']'), false);

  let tick = 0.1;
  const rng1 = () => { tick = (tick + 0.27) % 1; return tick; };
  const rng2 = () => { tick = (tick + 0.61) % 1; return tick; };

  const s1 = buildSeedPrompt({ locks: {}, rng: rng1 });
  const s2 = buildSeedPrompt({ locks: { form: 'shipwright ledger', era: '1714' }, rng: rng2 });

  const frozenPrefix = `${FROZEN_TUPLE_PREFIX.join('\n')}\n`;
  assert.equal(s1.prompt.startsWith(frozenPrefix), true);
  assert.equal(s2.prompt.startsWith(frozenPrefix), true);
  assert.equal(s2.opener, "{'form': 'shipwright ledger', 'era': '1714', 'tone': '");

  const parsed = parseTupleRoll(
    "matter-of-fact', 'seed': '[03:14 UTC] Logged two crates on deck before the'}",
    s2.opener,
  );
  assert.equal(parsed.form, 'shipwright ledger');
  assert.equal(parsed.era, '1714');
  assert.equal(parsed.tone, 'matter-of-fact');
  assert.equal(parsed.text, '[03:14 UTC] Logged two crates on deck before the');
  assert.equal(parsed.ready, true);

  // Streaming mode suppresses raw dict syntax before "'seed': '" arrives
  const partial = parseTupleRoll("matter-of-fact', 'se", s2.opener, { streaming: true });
  assert.equal(partial.ready, false);
  assert.equal(partial.text, '');
});

test('substrates: compileMessagesRequest builds deterministic multimodal prefill and voices turn', () => {
  const w = createWeave({ text: 'The harbor fog lifted.' });
  const ref = ensureMedia(w, SAMPLE_IMG);
  addImageBlock(w, w.rootId, SAMPLE_IMG, 'scene');
  addReticle(w, w.rootId, ref, { x: 0.5, y: 0.4 });
  const child = appendNode(w, w.rootId, { kind: 'human', text: '\n@archivist: Check the manifest.' });

  const vlmRow = {
    id: 'Qwen4-35B-A3B-MLX-8bit',
    provider: 'mlx',
    capabilities: ['chat', 'vision', 'thinking', 'reasoning_effort'],
  };

  // Raw prefill with default/unset thinking forces thinking=false
  const rawReq = compileMessagesRequest(w, child.id, {
    substrate: 'raw',
    modelRow: vlmRow,
    baseParams: { temperature: 0.9 },
  });
  assert.equal(rawReq.body.messages.length, 2);
  assert.equal(rawReq.body.messages[0].role, 'user');
  assert.equal(rawReq.body.messages[1].role, 'assistant');
  assert.equal(rawReq.body.messages[1].content, 'The harbor fog lifted.\n@archivist: Check the manifest.');
  assert.equal(Array.isArray(rawReq.body.messages[0].content), true);
  assert.equal(rawReq.body.messages[0].content[0].type, 'image');
  assert.match(rawReq.body.messages[0].content[1].text, /Pinned regions on Image 1: ① \(50%, 40%\)/);
  assert.equal(rawReq.body.thinking, false);
  assert.equal('reasoning_effort' in rawReq.body, false);

  // Explicit drawer reasoning_effort / thinking=true is honored on non-seed continuation
  const thinkReq = compileMessagesRequest(w, child.id, {
    substrate: 'raw',
    modelRow: vlmRow,
    baseParams: { thinking: true, reasoning_effort: 'medium' },
  });
  assert.equal(thinkReq.body.thinking, true);
  assert.equal(thinkReq.body.reasoning_effort, 'medium');

  // Explicit thinking_budget_tokens alone (without thinking: true) still emits { type: 'enabled', budget_tokens }
  const budgetRow = { ...vlmRow, capabilities: [...vlmRow.capabilities, 'thinking_budget'] };
  const budgetReq = compileMessagesRequest(w, child.id, {
    substrate: 'raw',
    modelRow: budgetRow,
    baseParams: { thinking_budget_tokens: 512 },
  });
  assert.deepEqual(budgetReq.body.thinking, { type: 'enabled', budget_tokens: 512 });

  // Empty-prefill with attached image uses multimodal visual cue (no <cmd>cat untitled.txt</cmd>)
  const imgOnlyWeave = createWeave({ text: '' });
  addImageBlock(imgOnlyWeave, imgOnlyWeave.rootId, SAMPLE_IMG, 'scene');
  const imgReq = compileMessagesRequest(imgOnlyWeave, imgOnlyWeave.rootId, {
    substrate: 'raw',
    modelRow: vlmRow,
  });
  assert.equal(imgReq.body.messages.length, 1);
  assert.doesNotMatch(imgReq.body.messages[0].content[1].text, /cat untitled\.txt/);
  assert.match(imgReq.body.messages[0].content[1].text, /attached image/);

  // Seed rolls ALWAYS force thinking=false and strip reasoning_effort (v2.0.316)
  const seedReq = compileMessagesRequest(w, child.id, {
    substrate: 'tuple',
    modelRow: vlmRow,
    baseParams: { thinking: true, reasoning_effort: 'high' },
    isSeedRoll: true,
  });
  assert.equal(seedReq.body.thinking, false);
  assert.equal('reasoning_effort' in seedReq.body, false);

  // Society of Voices
  assert.deepEqual(extractSpeakers(rawReq.body.messages[1].content), ['archivist']);
  const voiceReq = compileMessagesRequest(w, child.id, {
    substrate: 'voices',
    modelRow: vlmRow,
    nextSpeaker: '@skeptic',
  });
  assert.equal(voiceReq.body.messages[1].content.endsWith('\n@skeptic: '), true);
});

test('substrates: sanitizeParamsForModel preserves thinking_loop_guard, zero contrast override, and floors ints', () => {
  const mlxRow = {
    id: 'Qwen4-35B-A3B-MLX-8bit',
    provider: 'mlx',
    capabilities: ['chat', 'thinking', 'thinking_budget', 'thinking_loop_guard', 'layer_contrast'],
  };
  const { params, warnings } = sanitizeParamsForModel(
    {
      max_tokens: 128.9,
      top_k: 40.7,
      seed: 42.3,
      layer_contrast: 0,
      thinking: true,
      thinking_loop_guard: 'standard',
    },
    mlxRow,
  );
  assert.equal(warnings.length, 0);
  assert.equal(params.max_tokens, 128);
  assert.equal(params.top_k, 40);
  assert.equal(params.seed, 42);
  assert.equal(params.layer_contrast, 0);
  assert.equal(params.thinking_loop_guard, 'standard');

  // Unsupported model drops thinking_loop_guard with warning
  const ggufRow = { id: 'gguf-m', provider: 'gguf', capabilities: ['chat', 'thinking'] };
  const dropped = sanitizeParamsForModel({ thinking: true, thinking_loop_guard: 'strict' }, ggufRow);
  assert.equal('thinking_loop_guard' in dropped.params, false);
  assert.equal(dropped.warnings.length, 1);

  // Off-depth reasoning_effort keeps thinking disabled in compileMessagesRequest
  const qwenRow = {
    id: 'Qwen4-35B-A3B-MLX-8bit',
    provider: 'mlx',
    capabilities: ['chat', 'thinking', 'reasoning_effort'],
    engine: { thinking: { switch: { variable: 'enable_thinking' }, depth: { values: ['off', 'low', 'high'], off: ['off'], default: 'high' } } },
  };
  const wOff = createWeave({ text: 'Hello' });
  const offReq = compileMessagesRequest(wOff, wOff.rootId, {
    substrate: 'raw',
    modelRow: qwenRow,
    baseParams: { reasoning_effort: 'off' },
  });
  assert.equal(offReq.body.reasoning_effort, 'off');
  assert.equal(offReq.body.thinking, undefined);
});

test('runner: normalizeUsage reads nested build_performance cache contract', () => {
  const norm = normalizeUsage(
    { input_tokens: 200, output_tokens: 48 },
    {
      generation_tps: 42.34,
      prompt_tps: 310.7,
      generation_duration_ms: 1134,
      cache: { cached_tokens: 180, prompt_tokens: 200, outcome: 'reused' },
      decoding: { thinking_loop_guard: 'standard', thinking_loop_broken_at: 412 },
      speculative: { drafted: 20, accepted: 14, acceptance_rate: 0.7 },
      sampling: { values: { temperature: 1.0 }, sources: { temperature: 'vendor' } },
    },
  );
  assert.equal(norm.prompt_tokens, 200);
  assert.equal(norm.cached_tokens, 180);
  assert.equal(norm.cache_outcome, 'reused');
  assert.equal(norm.completion_tokens, 48);
  assert.equal(norm.tps, 42.3);
  assert.equal(norm.prompt_tps, 310.7);
  assert.equal(norm.duration_ms, 1134);
  assert.deepEqual(norm.decoding, { thinking_loop_guard: 'standard', thinking_loop_broken_at: 412 });
  assert.deepEqual(norm.speculative, { drafted: 20, accepted: 14, acceptance_rate: 0.7 });
  assert.deepEqual(norm.sampling, { values: { temperature: 1.0 }, sources: { temperature: 'vendor' } });
});

test('weave: dataUrl allowlist and prototype-key sanitization on import', () => {
  assert.equal(isSafeImageDataUrl('data:image/png;base64,iVBORw0KGgo='), true);
  assert.equal(isSafeImageDataUrl('data:image/jpeg;base64,/9j/4AAQ='), true);
  assert.equal(isSafeImageDataUrl('data:image/webp;base64,UklGRg=='), true);
  assert.equal(isSafeImageDataUrl('data:image/svg+xml;base64,PHN2Zz48L3N2Zz4='), false);
  assert.equal(isSafeImageDataUrl('https://tracker.evil/pixel.png'), false);
  assert.equal(isSafeImageDataUrl('javascript:alert(1)'), false);

  const w = createWeave({ text: 'ok' });
  assert.throws(() => ensureMedia(w, { dataUrl: 'https://evil.example/a.png' }), /unsafe image data URL/i);
  assert.throws(() => ensureMedia(w, { dataUrl: 'data:image/svg+xml;base64,PHN2Zz4=' }), /unsafe image data URL/i);

  const untrustedJson = JSON.stringify({
    version: 1,
    rootId: 'r1',
    activeId: 'constructor',
    nodes: {
      r1: {
        id: 'r1',
        parentId: null,
        kind: 'root',
        blocks: [{ type: 'text', text: 'safe root' }],
        arm: { params: JSON.parse('{"temperature": 0.7, "__proto__": {"polluted": true}}') },
        meta: JSON.parse('{"note": "ok", "constructor": "bad"}'),
      },
      __proto__: { id: '__proto__', parentId: null, kind: 'human', blocks: [] },
      constructor: { id: 'constructor', parentId: 'r1', kind: 'human', blocks: [] },
    },
    media: {
      m_ok: { dataUrl: 'data:image/png;base64,iVBORw0KGgo=', mediaType: 'image/png', w: 1, h: 1 },
      m_svg: { dataUrl: 'data:image/svg+xml;base64,PHN2Zz4=', mediaType: 'image/svg+xml', w: 1, h: 1 },
      m_http: { dataUrl: 'https://tracker.evil/pixel.png', mediaType: 'image/png', w: 1, h: 1 },
      __proto__: { dataUrl: 'data:image/png;base64,iVBORw0KGgo=', mediaType: 'image/png', w: 1, h: 1 },
    },
  });

  const parsed = deserializeWeave(untrustedJson);
  assert.equal(parsed.rootId, 'r1');
  assert.equal(parsed.activeId, 'r1');
  assert.deepEqual(Object.keys(parsed.nodes), ['r1']);
  assert.deepEqual(Object.keys(parsed.media), ['m_ok']);
  assert.equal(({}).polluted, undefined);
  assert.equal(Object.prototype.hasOwnProperty.call(parsed.nodes.r1.arm.params, '__proto__'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(parsed.nodes.r1.meta, 'constructor'), false);
});

test('weave: starring, stats, and computeCanvasLayout tidy 2D geometry', () => {
  const w = createWeave({ title: 'Spatial', text: 'Root scene.' });
  addImageBlock(w, w.rootId, SAMPLE_IMG, 'scene');
  const b1 = appendNode(w, w.rootId, { kind: 'gen', text: ' Branch A.' });
  const b2 = appendNode(w, w.rootId, { kind: 'gen', text: ' Branch B.' });
  const c1 = appendNode(w, b1.id, { kind: 'gen', text: ' Leaf A1.' });

  assert.equal(toggleStar(w, b2.id), true);
  assert.equal(toggleStar(w, c1.id), true);
  assert.equal(getStarredNodes(w).length, 2);
  assert.equal(toggleStar(w, b2.id), false);
  assert.equal(getStarredNodes(w).map((n) => n.id).join(','), c1.id);

  const stats = getWeaveStats(w);
  assert.equal(stats.nodeCount, 4);
  assert.equal(stats.branchPoints, 1);
  assert.equal(stats.starredCount, 1);
  assert.equal(stats.activeDepth, 3);
  assert.equal(stats.imageCount, 1);

  const layout = computeCanvasLayout(w);
  assert.equal(layout.nodes.length, 4);
  assert.equal(layout.edges.length, 3);
  const pRoot = layout.positions.get(w.rootId);
  const pB1 = layout.positions.get(b1.id);
  const pB2 = layout.positions.get(b2.id);
  const pC1 = layout.positions.get(c1.id);
  assert.ok(pRoot && pB1 && pB2 && pC1);
  assert.ok(pB1.x > pRoot.x && pC1.x > pB1.x);
  assert.notEqual(pB1.y, pB2.y);
  assert.equal(pRoot.y, (pB1.y + pB2.y) / 2);

  const activeEdges = layout.edges.filter((e) => e.onActivePath);
  assert.equal(activeEdges.length, 2);
});

test('substrates: Fork lenses, resolveArmOverride, reticleFocus, and voiceCastFromImage', () => {
  const fullModel = {
    id: 'org/Qwen4-35B-MLX',
    provider: 'mlx',
    capabilities: ['chat', 'vision', 'layer_contrast'],
  };
  const basicModel = {
    id: 'org/Plain-8B',
    provider: 'mlx',
    capabilities: ['chat', 'vision'],
  };

  assert.equal(availableForkLenses(fullModel).length, FORK_LENSES.length);
  const basicIds = availableForkLenses(basicModel).map((l) => l.id);
  assert.equal(basicIds.includes('dola'), false);
  assert.equal(basicIds.includes('wild'), true);

  const wildRes = resolveArmOverride(
    { lensId: 'wild' },
    { defaultModelId: fullModel.id, models: [fullModel, basicModel] },
  );
  assert.equal(wildRes.recipe, 'Wild');
  assert.equal(wildRes.params.temperature, 1.35);
  assert.equal(wildRes.params.min_p, 0.08);

  // DoLa lens on a model lacking layer_contrast must not emit layer_contrast or claim "DoLa"
  const unsupportedDola = resolveArmOverride(
    { lensId: 'dola' },
    { defaultModelId: basicModel.id, models: [basicModel] },
  );
  assert.equal('layer_contrast' in unsupportedDola.params, false);
  assert.equal(unsupportedDola.recipe, 'Base');

  // Preset override carries params + system_prompt + recipe name
  const presetRes = resolveArmOverride(
    { model: basicModel.id, presetId: 'p1', temperature: '1.1' },
    {
      defaultModelId: fullModel.id,
      models: [fullModel, basicModel],
      presets: [{ id: 'p1', name: 'Noir', system_prompt: 'Write clipped noir.', params: { min_p: 0.07 } }],
    },
  );
  assert.equal(presetRes.model, basicModel.id);
  assert.equal(presetRes.params.min_p, 0.07);
  assert.equal(presetRes.params.temperature, 1.1);
  assert.equal(presetRes.systemPrompt, 'Write clipped noir.');
  assert.match(presetRes.recipe, /Plain-8B · Noir · t=1\.1/);

  // Server-resolved Recipe/Lens via POST /v1/presets/resolve overrides empty raw recipe fields
  const recipeRes = resolveArmOverride(
    { presetId: 'r1' },
    {
      defaultModelId: fullModel.id,
      models: [fullModel],
      presets: [{ id: 'r1', name: 'Noir Recipe', system_prompt: null, params: {}, composition: ['base/1', 'lens/2'] }],
      resolvedPreset: {
        resolved_system_prompt: 'Base text.\n\nNoir lighting lens.',
        resolved_params: { temperature: 0.85, top_k: 0 },
      },
    },
  );
  assert.equal(recipeRes.systemPrompt, 'Base text.\n\nNoir lighting lens.');
  assert.equal(recipeRes.params.temperature, 0.85);
  assert.equal(recipeRes.params.top_k, 0);
  assert.equal(recipeRes.recipe, 'Noir Recipe');

  // reticleFocus + voiceCastFromImage prompt cues
  const w = createWeave({ text: '' });
  const ref = ensureMedia(w, SAMPLE_IMG);
  addImageBlock(w, w.rootId, SAMPLE_IMG, 'scene');
  addReticle(w, w.rootId, ref, { x: 0.2, y: 0.3 });
  addReticle(w, w.rootId, ref, { x: 0.7, y: 0.8 });

  const riffReq = compileMessagesRequest(w, w.rootId, {
    substrate: 'raw',
    modelRow: fullModel,
    reticleFocus: 2,
  });
  assert.match(riffReq.body.messages[0].content[1].text, /Focus closely on pinned region ②/);

  const castReq = compileMessagesRequest(w, w.rootId, {
    substrate: 'voices',
    modelRow: fullModel,
    voiceCastFromImage: true,
  });
  assert.match(castReq.body.messages[0].content[1].text, /3 distinct @handles reacting directly/);
});

test('Wave F3: ensureMedia keeps thumbDataUrl in memory while serializeWeave omits it', () => {
  const w = createWeave({ text: 'scene' });
  const thumb = 'data:image/jpeg;base64,/9j/2wBDAAEBAQEBAQ==';
  const ref = ensureMedia(w, { ...SAMPLE_IMG, thumbDataUrl: thumb });
  assert.equal(w.media[ref].thumbDataUrl, thumb);
  const serialized = serializeWeave(w, { includeMedia: true });
  assert.equal('thumbDataUrl' in serialized.media[ref], false);
  assert.equal(serialized.media[ref].dataUrl, SAMPLE_IMG.dataUrl);
});

test('canBatchArms gates on shared_prefix_batch, min_branch_batch_size, identical prefix, and layer_contrast', async () => {
  const { canBatchArms } = await import('../../frontend/applets/loom/runner.js');
  const mlxRow = {
    id: 'm1',
    capabilities: ['chat', 'shared_prefix_batch'],
    engine: { decoding: { min_branch_batch_size: { value: 2 } } },
  };
  const armA = { body: { model: 'm1', system: 's', messages: [{ role: 'user', content: 'hi' }], temperature: 0.9, seed: 1 } };
  const armB = { body: { model: 'm1', system: 's', messages: [{ role: 'user', content: 'hi' }], temperature: 1.2, seed: 2 } };
  assert.equal(canBatchArms([armA, armB], mlxRow), true);
  assert.equal(canBatchArms([armA], mlxRow), false);
  assert.equal(canBatchArms([armA, armB], { id: 'g', capabilities: ['chat'] }), false);
  assert.equal(
    canBatchArms([armA, armB], { ...mlxRow, engine: { decoding: { min_branch_batch_size: { value: 3 } } } }),
    false,
  );
  assert.equal(
    canBatchArms([armA, { body: { ...armB.body, system: 'different' } }], mlxRow),
    false,
  );
  assert.equal(
    canBatchArms([armA, { body: { ...armB.body, layer_contrast: 0.8 } }], mlxRow),
    false,
  );
  // Every non-arm key (including tools, thinking_loop_guard, layer_contrast, or future fields) must match.
  assert.equal(
    canBatchArms([armA, { body: { ...armB.body, tools: [{ name: 't' }] } }], mlxRow),
    false,
  );
  assert.equal(
    canBatchArms([armA, { body: { ...armB.body, thinking_loop_guard: 'strict' } }], mlxRow),
    false,
  );
  assert.equal(
    canBatchArms([
      { body: { ...armA.body, layer_contrast: 0 } },
      { body: { ...armB.body, layer_contrast: null } },
    ], mlxRow),
    false,
  );
  assert.equal(
    canBatchArms([armA, { body: { ...armB.body, custom_prefix_flag: true } }], mlxRow),
    false,
  );
});

test('Wave 3.4: weaves-io pure helpers detect weave content and unsaved state', async () => {
  const { hasWeaveContent, hasUnsavedWeaveChanges } = await import('../../frontend/applets/loom/weaves-io.js');
  const empty = createWeave();
  assert.equal(hasWeaveContent(empty), false);
  assert.equal(hasUnsavedWeaveChanges({ weave: empty, savedWeaveId: null, weaveDirty: true }), false);

  const filled = createWeave({ text: 'opening line' });
  assert.equal(hasWeaveContent(filled), true);
  assert.equal(hasUnsavedWeaveChanges({ weave: filled, savedWeaveId: null, weaveDirty: false }), true);
  assert.equal(hasUnsavedWeaveChanges({ weave: filled, savedWeaveId: filled.id, weaveDirty: false }), false);
  assert.equal(hasUnsavedWeaveChanges({ weave: filled, savedWeaveId: filled.id, weaveDirty: true }), true);
});
