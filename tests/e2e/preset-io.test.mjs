// Unit tests for frontend/js/preset-io.js (diffing, import planning, kind
// derivation), preset-assist.js, and image-prep.js. File/ZIP/YAML/Markdown
// codec tests live on the Python canonical implementation in
// tests/unit/test_preset_io_cli.py and tests/unit/test_preset_api.py.
// Run with:
//   node --test tests/e2e/preset-io.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  derivePresetKind,
  diffPreset,
  paramValuesEqual,
  planImport,
} from '../../frontend/js/preset-io.js';
import {
  createSseMessageAssembler,
  runPresetAssist,
  toolCapableModels,
} from '../../frontend/js/preset-assist.js';
import {
  readVisionGeometry,
  solveAlignedSizeForBudget,
  fillStepSize,
  imageBudgetOptions,
  nearestImageBudget,
} from '../../frontend/js/image-prep.js';

test('diffPreset and planImport classify new, changed, and unchanged presets', () => {
  const existing = [
    { id: '1', name: 'Pirate', system_prompt: 'Old line\nSame line', params: { temperature: 0.7, top_k: 40 } },
    { id: '2', name: 'Exact', system_prompt: 'Keep', params: { temperature: 0.5 } },
  ];
  const incoming = [
    { name: 'Pirate', system_prompt: 'New line\nSame line', params: { temperature: 1.2, enable_thinking: true } },
    { name: 'Exact', system_prompt: 'Keep', params: { temperature: 0.5 } },
    { name: 'Fresh', system_prompt: 'Hi', params: {} },
  ];

  const plan = planImport(incoming, existing);
  assert.deepEqual(plan.newItems.map((i) => i.incoming.name), ['Fresh']);
  assert.deepEqual(plan.changedExistingItems.map((i) => i.incoming.name), ['Pirate']);
  assert.deepEqual(plan.unchangedExistingItems.map((i) => i.incoming.name), ['Exact']);

  const pirateDiff = diffPreset(existing[0], incoming[0]);
  assert.equal(pirateDiff.changed, true);
  assert.equal(pirateDiff.promptChanged, true);
  assert.deepEqual(
    pirateDiff.paramDiffs.map((d) => [d.key, d.kind]),
    [['enable_thinking', 'added'], ['temperature', 'changed'], ['top_k', 'removed']],
  );
  assert.ok(pirateDiff.promptDiff.some((l) => l.type === 'del' && l.text === 'Old line'));
  assert.ok(pirateDiff.promptDiff.some((l) => l.type === 'add' && l.text === 'New line'));
});

test('derivePresetKind and paramValuesEqual handle all preset kinds and numeric equality', () => {
  assert.equal(derivePresetKind({ composition: ['a'] }), 'recipe');
  assert.equal(derivePresetKind({ system_prompt: 'Hi', prompt_mode: 'append' }), 'addon');
  assert.equal(derivePresetKind({ system_prompt: 'Hi', prompt_mode: 'replace' }), 'base');
  assert.equal(derivePresetKind({ system_media: [{ type: 'image' }] }), 'media');
  assert.equal(derivePresetKind({ params: { temperature: 0.5 } }), 'sampler');
  assert.equal(derivePresetKind({}), 'base');

  assert.equal(paramValuesEqual(1, 1.0), true);
  assert.equal(paramValuesEqual(true, 1), false);
  assert.equal(paramValuesEqual('a', 'b'), false);
});

test('diffPreset tracks system_media, prompt_mode, composition, and tags changes', () => {
  const b64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=';
  const base = {
    name: 'Visual Persona',
    system_prompt: 'You have an avatar.',
    params: { temperature: 0.7 },
    system_media: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: b64 } }],
    prompt_mode: 'prepend',
    composition: ['a', 'b'],
    tags: ['video-contract', 'aspect-ratio'],
  };

  // Omitted system_media (e.g. markdown import) preserves existing media.
  const mdIncoming = {
    name: 'Visual Persona',
    system_prompt: 'You have an avatar.',
    params: { temperature: 0.7 },
    prompt_mode: 'prepend',
    composition: ['a', 'b'],
    tags: ['video-contract', 'aspect-ratio'],
  };
  const diffMd = diffPreset(base, mdIncoming);
  assert.equal(diffMd.changed, false);
  assert.equal(diffMd.mediaChanged, false);

  const diffClearedMedia = diffPreset(base, { ...base, system_media: [] });
  assert.equal(diffClearedMedia.changed, true);
  assert.equal(diffClearedMedia.mediaChanged, true);

  const diffMode = diffPreset(base, { ...base, prompt_mode: 'append' });
  assert.equal(diffMode.changed, true);
  assert.equal(diffMode.promptModeChanged, true);

  const diffComp = diffPreset(base, { ...base, composition: ['a'] });
  assert.equal(diffComp.changed, true);
  assert.equal(diffComp.compositionChanged, true);

  // Explicit empty tags: [] triggers tagsChanged; omitted tags does not.
  assert.equal(diffPreset(base, { ...base, tags: [] }).tagsChanged, true);
  const withoutTags = { ...base };
  delete withoutTags.tags;
  assert.equal(diffPreset(base, withoutTags).tagsChanged, false);
});

test('toolCapableModels filters embeddings and audio models and puts tool-capable models first', () => {
  const models = toolCapableModels([
    { id: 'embed-1', engine: { embedding: { dimensions: [768] } }, capabilities: ['embeddings'] },
    { id: 'stt-1', engine: { audio: { kind: 'stt' } }, capabilities: ['stt'] },
    { id: 'tts-1', engine: { audio: { kind: 'tts' } }, capabilities: ['tts', 'tts_streaming'] },
    { id: 'plain-llm', capabilities: ['chat'] },
    { id: 'tool-llm', capabilities: ['chat', 'tools'] },
  ]);
  assert.deepEqual(models.map((m) => [m.id, m.supportsTools]), [
    ['tool-llm', true],
    ['plain-llm', false],
  ]);
});

test('runPresetAssist runs tool loop, preserves existing params, and stages diffs', async () => {
  const presets = [
    { id: '1', name: 'Alpha', system_prompt: 'Be concise.', params: { temperature: 0.3, top_k: 20 } },
    { id: '2', name: 'Beta', system_prompt: 'BE BOLD.', params: { temperature: 0.9 } },
  ];
  const calls = [];
  const replies = [
    {
      content: [
        { type: 'tool_use', id: 'tu_1', name: 'get_preset', input: { name: 'Alpha' } },
      ],
    },
    {
      content: [
        {
          type: 'tool_use',
          id: 'tu_2',
          name: 'propose_preset_update',
          input: { name: 'Alpha', system_prompt: 'Be concise. Always verify sources.' },
        },
      ],
    },
    {
      content: [
        { type: 'text', text: 'Updated Alpha naturally.' },
      ],
    },
  ];
  const progress = [];
  const res = await runPresetAssist({
    createMessage: async (body) => {
      calls.push(structuredClone(body));
      return replies.shift();
    },
    model: 'tool-llm',
    instruction: 'Add source verification.',
    presets,
    targetNames: ['Alpha'],
    onProgress: (p) => progress.push(p),
  });

  assert.equal(calls.length, 3);
  assert.equal(calls[0].tools.length, 3);
  assert.match(calls[0].messages[0].content, /Target presets \(only modify these\): Alpha/);
  assert.equal(res.assistantText, 'Updated Alpha naturally.');
  assert.deepEqual(res.proposals, [
    {
      name: 'Alpha',
      system_prompt: 'Be concise. Always verify sources.',
      params: { temperature: 0.3, top_k: 20 },
    },
  ]);
  assert.ok(progress.some((p) => p.phase === 'tool' && p.toolName === 'propose_preset_update'));
});

test('createSseMessageAssembler reconstructs thinking, text, and tool_use blocks from deltas', () => {
  const seen = [];
  const asm = createSseMessageAssembler((d) => seen.push(d.kind));
  asm.feed('content_block_start', { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '' } });
  asm.feed('content_block_delta', { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'planning' } });
  asm.feed('content_block_start', { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'tu_9', name: 'get_preset', input: {} } });
  asm.feed('content_block_delta', { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"name":' } });
  asm.feed('content_block_delta', { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '"Alpha"}' } });
  asm.feed('message_delta', { type: 'message_delta', delta: { stop_reason: 'tool_use' } });

  const out = asm.finish();
  assert.equal(out.stop_reason, 'tool_use');
  assert.deepEqual(out.content, [
    { type: 'thinking', thinking: 'planning' },
    { type: 'tool_use', id: 'tu_9', name: 'get_preset', input: { name: 'Alpha' } },
  ]);
  assert.deepEqual(seen, ['thinking', 'tool_start', 'tool_json', 'tool_json']);
});

test('solveAlignedSizeForBudget matches Python patch-grid solver', () => {
  const qwen4 = readVisionGeometry({
    patch_align_px: { value: 32, provenance: 'derived' },
    min_pixels: { value: 65536, provenance: 'derived' },
    max_pixels: { value: 16777216, provenance: 'derived' },
    max_soft_tokens: { value: null, provenance: 'not_applicable' },
  });
  assert.deepEqual(solveAlignedSizeForBudget(1280, 960, { maxTokens: 256, ...qwen4 }), [576, 448]);
  assert.deepEqual(solveAlignedSizeForBudget(1920, 1080, { maxTokens: 256, ...qwen4 }), [672, 384]);
  assert.deepEqual(solveAlignedSizeForBudget(384, 288, { maxTokens: 512, ...qwen4 }), [384, 288]);
  const floor = solveAlignedSizeForBudget(1280, 960, { maxTokens: 32, ...qwen4 });
  assert.ok(floor[0] * floor[1] >= 65536 && floor[0] % 32 === 0 && floor[1] % 32 === 0);

  const gemma4 = readVisionGeometry({ patch_align_px: 48, max_soft_tokens: 280 });
  const g = solveAlignedSizeForBudget(1024, 1024, { maxTokens: 512, ...gemma4 });
  assert.ok(g[0] % 48 === 0 && g[1] % 48 === 0 && (g[0] / 48) * (g[1] / 48) <= 280);
});

test('the picture sizes offered are the ones that change something on the model', () => {
  const gemma = { patch_align_px: 48, max_soft_tokens: { value: 280 }, supported_soft_tokens: { value: [70, 140, 280, 560, 1120] } };
  const qwen = { patch_align_px: 32, max_pixels: 16777216 };
  assert.deepEqual(imageBudgetOptions(gemma), [140, 560, 1120]);
  assert.deepEqual(imageBudgetOptions(qwen), [256, 512, 1024]);
  // A choice carries to the nearest size on another model; Gemma's default is Auto.
  assert.deepEqual([null, 256, 512, 1024].map((b) => nearestImageBudget(b, gemma)), [null, null, 560, 1120]);
  assert.deepEqual([140, 560, 1120].map((b) => nearestImageBudget(b, qwen)), [256, 512, 1024]);

  // On the grid and over half the step, which the engine leaves as it is (fills_step).
  for (const [w, h] of [[4032, 3024], [1206, 2622], [1920, 1080], [1024, 1024], [3000, 700], [2048, 1365]]) {
    for (const step of [140, 280, 560, 1120]) {
      const size = fillStepSize(w, h, step, 48);
      const tokens = (size[0] * size[1]) / (48 * 48);
      assert.ok(Number.isInteger(tokens) && tokens <= step && tokens > step / 2, `${w}x${h} at ${step}`);
    }
  }
});

test('runPresetAssist preserves prompt_mode, composition, tags, system_media, and external_key', async () => {
  const existing = {
    id: '1',
    name: 'Lens',
    system_prompt: 'Be terse.',
    params: { temperature: 0.4 },
    prompt_mode: 'append',
    composition: ['base-1'],
    tags: ['concise'],
    system_media: [{ type: 'image', media_id: 'm1' }],
    external_key: 'app:lens',
  };
  const replies = [
    {
      content: [
        {
          type: 'tool_use',
          id: 'tu_1',
          name: 'propose_preset_update',
          input: { name: 'Lens', system_prompt: 'Be even terser.' },
        },
      ],
    },
    { content: [{ type: 'text', text: 'Done.' }] },
  ];
  const res = await runPresetAssist({
    createMessage: async () => replies.shift(),
    model: 'tool-llm',
    instruction: 'Tighten.',
    presets: [existing],
    targetNames: ['Lens'],
  });
  assert.equal(res.proposals.length, 1);
  assert.equal(res.proposals[0].prompt_mode, 'append');
  assert.deepEqual(res.proposals[0].composition, ['base-1']);
  assert.deepEqual(res.proposals[0].tags, ['concise']);
  assert.deepEqual(res.proposals[0].system_media, [{ type: 'image', media_id: 'm1' }]);
  assert.equal(res.proposals[0].external_key, 'app:lens');
});

test('Wave F2: planImport matches locally renamed presets by external_key before falling back to name', () => {
  const existing = [
    { id: 'p1', name: 'My Renamed Lens', external_key: 'app:lens', system_prompt: 'Old', params: {} },
  ];
  const incoming = [
    { name: 'Original Lens Name', external_key: 'app:lens', system_prompt: 'Updated', params: {} },
  ];
  const plan = planImport(incoming, existing);
  assert.equal(plan.newItems.length, 0);
  assert.equal(plan.changedExistingItems.length, 1);
  assert.equal(plan.changedExistingItems[0].existing.id, 'p1');
});

test('Wave 3.2: presets applet pure helpers parse tags, filter cards, and format param values', async () => {
  const { parseTagsInput, matchesFilter, copyName } = await import('../../frontend/applets/presets/index.js');
  const { formatParamVal } = await import('../../frontend/applets/presets/io-dialogs.js');
  assert.deepEqual(parseTagsInput('JSON, concise, json,  , Contract '), ['json', 'concise', 'contract']);
  assert.equal(formatParamVal('low'), 'low');
  assert.equal(formatParamVal(0.75), '0.75');
  assert.equal(formatParamVal(false), 'false');
  assert.equal(copyName('Alpha', new Set(['Alpha'])), 'Alpha copy');
  assert.equal(copyName('Alpha', new Set(['Alpha', 'Alpha copy'])), 'Alpha copy 2');
  const p = { id: '1', name: 'Creative Fast', description: 'Crisp prose', kind: 'sampler', namespace: 'bundled', tags: ['prose'], params: { temperature: 0.9 } };
  assert.equal(matchesFilter(p, { query: 'creative', kind: 'all', namespace: '__all__' }), true);
  assert.equal(matchesFilter(p, { query: '', kind: 'base', namespace: '__all__' }), false);
  assert.equal(matchesFilter(p, { query: '', kind: 'sampler', namespace: 'bundled' }), true);
});

test('runPresetAssist preserves existing description when omitted and stages updates when provided', async () => {
  const existing = {
    id: '1',
    name: 'Lens',
    description: 'Original summary',
    system_prompt: 'Be terse.',
    params: { temperature: 0.4 },
  };
  const repliesKeep = [
    {
      content: [{
        type: 'tool_use',
        id: 'tu_keep',
        name: 'propose_preset_update',
        input: { name: 'Lens', system_prompt: 'Be briefer.' },
      }],
    },
    { content: [{ type: 'text', text: 'Done.' }] },
  ];
  const keepRes = await runPresetAssist({
    createMessage: async () => repliesKeep.shift(),
    model: 'tool-llm',
    instruction: 'Shorten.',
    presets: [existing],
    targetNames: ['Lens'],
  });
  assert.equal(keepRes.proposals[0].description, 'Original summary');

  const repliesUpdate = [
    {
      content: [{
        type: 'tool_use',
        id: 'tu_upd',
        name: 'propose_preset_update',
        input: { name: 'Lens', description: 'Crisp rewrite' },
      }],
    },
    { content: [{ type: 'text', text: 'Done.' }] },
  ];
  const updRes = await runPresetAssist({
    createMessage: async () => repliesUpdate.shift(),
    model: 'tool-llm',
    instruction: 'Update description.',
    presets: [existing],
    targetNames: ['Lens'],
  });
  assert.equal(updRes.proposals[0].description, 'Crisp rewrite');
});

test('preset-bar-logic: computeProvenance covers empty, single clean/drifted, recipe, and composed stacks', async () => {
  const {
    computeProvenance,
    computePromptState,
  } = await import('../../frontend/js/preset-bar-logic.js');

  assert.equal(computeProvenance({ stackList: [] }), null);

  const base = {
    id: 'p-base',
    name: 'Analyst',
    system_prompt: 'Be rigorous.',
    system_media: [{ source: { media_id: 'm1' } }],
    params: { temperature: 0.4 },
  };
  const clean = computeProvenance({
    stackList: [base],
    curPrompt: 'Be rigorous.',
    curMedia: [{ source: { media_id: 'm1' } }],
    bagSnap: { temperature: 0.4 },
  });
  assert.equal(clean.composed, false);
  assert.equal(clean.modified, false);
  assert.deepEqual(clean.fields, []);

  const drifted = computeProvenance({
    stackList: [base],
    curPrompt: 'Be brief.',
    curMedia: [],
    bagSnap: { temperature: 0.9 },
  });
  assert.equal(drifted.modified, true);
  assert.equal(drifted.prompt, true);
  assert.equal(drifted.media, true);
  assert.deepEqual(drifted.fields, ['temperature']);

  // Single recipe reports composed=true and never offers single-preset overwrite drift.
  const recipe = { id: 'r1', name: 'Full Stack', composition: ['a', 'b'], params: {} };
  const recProv = computeProvenance({ stackList: [recipe], curPrompt: 'custom', bagSnap: { temperature: 1.2 } });
  assert.equal(recProv.composed, true);
  assert.equal(recProv.modified, false);

  // Multi-preset composed stack summarizes base + add-ons.
  const addon = { id: 'a1', name: 'JSON', system_prompt: 'Return JSON.', prompt_mode: 'append', params: {} };
  const composed = computeProvenance({ stackList: [base, addon], curPrompt: 'Be rigorous.\n\nReturn JSON.' });
  assert.equal(composed.composed, true);
  assert.equal(composed.modified, false);
  assert.equal(composed.name, 'Analyst + 1 add-on');

  const ps = computePromptState({ curPrompt: 'Be rigorous.\n\nReturn JSON.', prov: composed });
  assert.equal(ps.presetName, 'Analyst + JSON');
  assert.equal(ps.modified, false);

  const psSingle = computePromptState({ curPrompt: 'Changed', prov: drifted });
  assert.equal(psSingle.presetName, 'Analyst');
  assert.equal(psSingle.modified, true);
});

test('preset-bar-logic: mergePreservingCustomMedia, wouldReplacePromptForPreset, isResetPreset, and filterPresetsForRole', async () => {
  const {
    mergePreservingCustomMedia,
    wouldReplacePromptForPreset,
    isResetPreset,
    filterPresetsForRole,
  } = await import('../../frontend/js/preset-bar-logic.js');

  const custom = { source: { media_id: 'custom-1' } };
  const oldPresetImg = { source: { media_id: 'preset-old' } };
  const nextPresetImg = { source: { media_id: 'preset-new' } };
  const merged = mergePreservingCustomMedia(
    [nextPresetImg, custom],
    [custom, oldPresetImg],
    new Set(['preset-old']),
  );
  assert.deepEqual(merged.map((b) => b.source.media_id), ['custom-1', 'preset-new']);

  const basePreset = { id: 'b1', name: 'Base', system_prompt: 'New prompt', prompt_mode: 'replace', params: {} };
  const addonPreset = { id: 'a1', name: 'Addon', system_prompt: 'Extra', prompt_mode: 'append', params: {} };
  const mediaPreset = { id: 'm1', name: 'Img', system_media: [custom], params: {} };
  const samplerPreset = { id: 's1', name: 'Hot', params: { temperature: 1.3 } };
  const resetPreset = { id: 's0', name: 'Reset', tags: ['reset'], params: {} };
  const recipePreset = { id: 'r1', name: 'Recipe', composition: ['b1', 'a1'], params: {} };

  assert.equal(wouldReplacePromptForPreset({ preset: addonPreset, curPrompt: 'Mine' }), false);
  assert.equal(wouldReplacePromptForPreset({ preset: mediaPreset, curPrompt: 'Mine' }), false);
  assert.equal(wouldReplacePromptForPreset({ preset: samplerPreset, curPrompt: 'Mine' }), false);
  assert.equal(wouldReplacePromptForPreset({ preset: basePreset, curPrompt: '' }), false);
  assert.equal(wouldReplacePromptForPreset({ preset: basePreset, curPrompt: 'New prompt' }), false);
  assert.equal(wouldReplacePromptForPreset({ preset: basePreset, curPrompt: 'Mine' }), true);
  assert.equal(wouldReplacePromptForPreset({ preset: recipePreset, curPrompt: 'Mine' }), true);

  assert.equal(isResetPreset(resetPreset), true);
  assert.equal(isResetPreset(samplerPreset), false);

  const catalog = [
    { ...basePreset, namespace: null, description: 'General assistant', tags: ['core'] },
    { ...addonPreset, namespace: 'team', external_key: 'team:json', description: 'Output JSON', tags: ['schema'] },
    { ...samplerPreset, namespace: 'bundled', description: 'High temp prose', tags: ['creative'] },
    { ...resetPreset, namespace: 'bundled', description: 'Restore defaults' },
    { ...recipePreset, namespace: 'team', description: 'Combined' },
  ];
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'base' }).map((p) => p.id), ['b1', 'r1']);
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'base', namespace: '__personal__' }).map((p) => p.id), ['b1']);
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'base', namespace: 'team' }).map((p) => p.id), ['r1']);
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'addon', query: 'schema' }).map((p) => p.id), ['a1']);
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'addon', query: 'team:json' }).map((p) => p.id), ['a1']);
  assert.deepEqual(filterPresetsForRole(catalog, { role: 'sampler', query: 'prose' }).map((p) => p.id), ['s1']);
});
