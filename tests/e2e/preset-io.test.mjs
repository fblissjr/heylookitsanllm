// Unit tests for frontend/js/preset-io.js (single-preset JSON, Markdown,
// diffing, bulk import planning, and safe ZIP build/extract). Run with:
//   node --test tests/e2e/preset-io.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';

import {
  buildPresetsZip,
  buildZip,
  diffPreset,
  extractZipPresetFiles,
  parsePresetFiles,
  parsePresetInputs,
  parsePresetJson,
  parsePresetMarkdown,
  planImport,
  serializePresetJson,
  serializePresetMarkdown,
  slugifyPresetName,
  uniqueMarkdownFilenames,
  uniquePresetFilenames,
} from '../../frontend/js/preset-io.js';
import {
  createSseMessageAssembler,
  runPresetAssist,
  toolCapableModels,
} from '../../frontend/js/preset-assist.js';
import {
  readVisionGeometry,
  solveAlignedSizeForBudget,
} from '../../frontend/js/image-prep.js';

// Helper to craft arbitrary (including adversarial) ZIP archives in tests.
function makeRawZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const e of entries) {
    const nameBytes = encoder.encode(e.name);
    const plainBytes = typeof e.text === 'string' ? encoder.encode(e.text) : (e.bytes ?? new Uint8Array());
    const method = e.method ?? 0;
    const payload = e.rawCompressed
      ? e.rawCompressed
      : (method === 8 ? new Uint8Array(zlib.deflateRawSync(plainBytes)) : plainBytes);
    const crc = e.crc ?? (zlib.crc32 ? zlib.crc32(plainBytes) >>> 0 : 0);
    const flags = e.flags ?? 0x0800;
    const compSize = e.compressedSize ?? payload.length;
    const uncompSize = e.uncompressedSize ?? plainBytes.length;
    const extAttr = e.externalAttr ?? ((0o100644 << 16) >>> 0);

    const localNameBytes = encoder.encode(e.localName ?? e.name);
    const localFlags = e.localFlags ?? flags;
    const localCrc = e.dataDescriptor ? 0 : crc;
    const localCompSize = e.dataDescriptor ? 0 : compSize;
    const localUncompSize = e.dataDescriptor ? 0 : uncompSize;
    const dd = e.dataDescriptor ? new Uint8Array(16) : new Uint8Array(0);
    if (e.dataDescriptor) {
      const dv = new DataView(dd.buffer);
      dv.setUint32(0, 0x08074b50, true);
      dv.setUint32(4, crc >>> 0, true);
      dv.setUint32(8, compSize >>> 0, true);
      dv.setUint32(12, uncompSize >>> 0, true);
    }

    const local = new Uint8Array(30 + localNameBytes.length + payload.length + dd.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, localFlags, true);
    lv.setUint16(8, method, true);
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0x0021, true);
    lv.setUint32(14, localCrc >>> 0, true);
    lv.setUint32(18, localCompSize >>> 0, true);
    lv.setUint32(22, localUncompSize >>> 0, true);
    lv.setUint16(26, localNameBytes.length, true);
    lv.setUint16(28, 0, true);
    local.set(localNameBytes, 30);
    local.set(payload, 30 + localNameBytes.length);
    if (dd.length) local.set(dd, 30 + localNameBytes.length + payload.length);
    if (!e.omitLocal) localParts.push(local);

    const entryOffset = e.localHeaderOffset ?? offset;
    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, (3 << 8) | 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, flags, true);
    cv.setUint16(10, method, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x0021, true);
    cv.setUint32(16, crc >>> 0, true);
    cv.setUint32(20, compSize >>> 0, true);
    cv.setUint32(24, uncompSize >>> 0, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, extAttr >>> 0, true);
    cv.setUint32(42, entryOffset >>> 0, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    if (!e.omitLocal) offset += local.length;
  }

  const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const out = new Uint8Array(offset + centralSize + 22);
  let cursor = 0;
  for (const part of [...localParts, ...centralParts, eocd]) {
    out.set(part, cursor);
    cursor += part.length;
  }
  return out;
}

test('single JSON round-trip, UTF-8 BOM, prototype guard, and rejection of multi-preset JSON bundles', () => {
  const pirate = {
    name: 'Pirate',
    system_prompt: 'Talk like a pirate.\nAhoy!',
    params: { temperature: 1.2, top_k: 40, enable_thinking: true },
  };
  const serialized = serializePresetJson(pirate);
  assert.deepEqual(parsePresetJson(serialized), pirate);
  assert.deepEqual(parsePresetJson(`\uFEFF${serialized}`), pirate);

  const bare = { name: 'Deterministic', system_prompt: null, params: { temperature: 0, seed: 7 } };
  assert.throws(
    () => parsePresetJson(JSON.stringify({ presets: [pirate, bare] })),
    /single preset object/,
  );
  assert.throws(
    () => parsePresetJson(JSON.stringify([pirate, bare])),
    /single preset object/,
  );

  // Reject prototype pollution keys in JSON and Markdown frontmatter
  assert.throws(
    () => parsePresetJson('{"name":"Bad","params":{"__proto__":{"polluted":true}}}'),
    /Forbidden param key/,
  );
  assert.throws(
    () => parsePresetMarkdown('---\nname: Bad\nparams:\n  constructor: 1\n---\n'),
    /Forbidden param key/,
  );
  assert.throws(
    () => parsePresetMarkdown('---\nname: Bad\nparams: {"prototype": 1}\n---\n'),
    /Forbidden param key/,
  );
  assert.equal(({}).polluted, undefined);
});

test('markdown frontmatter round-trip including horizontal rules and special names', () => {
  const cases = [
    {
      name: 'Code Reviewer: Strict #1',
      system_prompt: 'Intro line\n\n---\n\nAfter horizontal rule.',
      params: { temperature: 0.3, top_k: 20, enable_thinking: true, reasoning_effort: 'medium' },
    },
    {
      name: 'Settings Only',
      system_prompt: null,
      params: { temperature: 0, seed: 42 },
    },
    {
      name: 'Prompt Only',
      system_prompt: 'Answer in haiku.',
      params: {},
    },
  ];
  for (const preset of cases) {
    const md = serializePresetMarkdown(preset);
    assert.deepEqual(parsePresetMarkdown(md), preset);
  }
});

test('parsePresetFiles supports multiple markdown files and rejects duplicate names', () => {
  const files = [
    { name: 'a.md', text: '---\nname: Alpha\nparams:\n  temperature: 0.4\n---\n\nHello A\n' },
    { name: 'b.md', text: 'Plain body without frontmatter.\n' },
  ];
  const parsed = parsePresetFiles(files);
  assert.deepEqual(parsed, [
    { name: 'Alpha', system_prompt: 'Hello A', params: { temperature: 0.4 } },
    { name: 'b', system_prompt: 'Plain body without frontmatter.', params: {} },
  ]);

  assert.throws(
    () => parsePresetFiles([
      { name: 'one.md', text: '---\nname: Dup\n---\n\nOne\n' },
      { name: 'two.md', text: '---\nname: Dup\n---\n\nTwo\n' },
    ]),
    /Duplicate preset name/,
  );
});

test('uniquePresetFilenames and slugifyPresetName handle collisions and reserved names', () => {
  const out = uniqueMarkdownFilenames([
    { name: 'Foo/Bar' },
    { name: 'Foo:Bar' },
    { name: 'Foo Bar' },
  ]);
  assert.deepEqual(out, ['Foo-Bar.md', 'Foo-Bar-2.md', 'Foo-Bar-3.md']);

  assert.deepEqual(
    uniquePresetFilenames([{ name: 'Alpha' }, { name: 'alpha' }], 'json'),
    ['Alpha.json', 'alpha-2.json'],
  );
  assert.equal(slugifyPresetName('CON'), 'CON-preset');
  assert.equal(slugifyPresetName('nul.txt'), 'nul.txt-preset');
  assert.ok(!slugifyPresetName('a..b/.../c').includes('..'));
  assert.ok(slugifyPresetName('x'.repeat(250)).length <= 100);
});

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

test('buildPresetsZip and parsePresetInputs round-trip JSON and Markdown ZIPs safely', async () => {
  const presets = [
    { name: 'Alpha', system_prompt: 'Hi A', params: { temperature: 0.4 } },
    { name: 'Beta', system_prompt: null, params: { seed: 7 } },
  ];

  const jsonZip = buildPresetsZip(presets, 'json');
  const view = new DataView(jsonZip.buffer, jsonZip.byteOffset, jsonZip.byteLength);
  assert.equal(view.getUint32(0, true), 0x04034b50);
  assert.equal(view.getUint32(jsonZip.length - 22, true), 0x06054b50);
  assert.equal(view.getUint16(jsonZip.length - 12, true), 2);
  // Central dir Unix external attr marks regular file 0100644 (rw-r--r--)
  const cdOffset = view.getUint32(jsonZip.length - 6, true);
  assert.equal((view.getUint32(cdOffset + 38, true) >>> 16), 0o100644);

  assert.deepEqual(
    await parsePresetInputs([{ name: 'heylook-presets-json.zip', bytes: jsonZip }]),
    presets,
  );
  // Real Web File object (whose prototype defines Blob.prototype.bytes() method)
  if (typeof File === 'function') {
    const zipFile = new File([jsonZip], 'heylook-presets-json.zip', { type: 'application/zip' });
    assert.deepEqual(await parsePresetInputs([zipFile]), presets);
  }

  const mdZip = buildPresetsZip(presets, 'md');
  assert.deepEqual(
    await parsePresetInputs([{ name: 'heylook-presets-markdown.zip', bytes: mdZip }]),
    presets,
  );

  // buildZip rejects unsafe export filenames and case-insensitive duplicates
  for (const badName of ['../evil.json', 'sub/a.json', 'sub\\a.json', '.hidden.json', 'a..b.json', 'bad\x00.json']) {
    assert.throws(() => buildZip([{ name: badName, text: '{}' }]));
  }
  assert.throws(
    () => buildZip([{ name: 'Alpha.json', text: '{}' }, { name: 'alpha.json', text: '{}' }]),
    /Duplicate filename/,
  );
});

test('extractZipPresetFiles supports DEFLATE, nested folders, and skips macOS junk', async () => {
  const alpha = { name: 'Alpha', system_prompt: 'Hello A', params: { temperature: 0.3 } };
  const beta = { name: 'Beta', system_prompt: 'Hello B', params: {} };
  const zip = makeRawZip([
    { name: 'my-presets/', text: '', method: 0, externalAttr: (0o040755 << 16) >>> 0 },
    { name: '__MACOSX/my-presets/._Alpha.json', bytes: new Uint8Array([0, 5, 22, 7]), method: 0 },
    { name: 'my-presets/.DS_Store', bytes: new Uint8Array([0, 0, 0, 1]), method: 0 },
    { name: 'my-presets/README.txt', text: 'skip me', method: 8 },
    { name: 'my-presets/Alpha.json', text: serializePresetJson(alpha), method: 8 },
    { name: 'my-presets/Beta.md', text: serializePresetMarkdown(beta), method: 8 },
  ]);
  const parsed = await parsePresetInputs([{ name: 'finder.zip', bytes: zip }]);
  assert.deepEqual(parsed, [alpha, beta]);
});

test('extractZipPresetFiles blocks traversal, symlinks, encryption, bombs, and CRC tampering', async () => {
  const sample = serializePresetJson({ name: 'Evil', system_prompt: 'x', params: {} });

  // Path traversal and absolute paths
  for (const badPath of ['../evil.json', 'a/../../evil.json', '/etc/passwd.json', 'C:/evil.json', 'a\x00.json']) {
    const zip = makeRawZip([{ name: badPath, text: sample, method: 0 }]);
    await assert.rejects(
      () => extractZipPresetFiles(zip, { archiveName: 'bad.zip' }),
      /unsafe|Unsafe/,
    );
  }

  // Symlink entry
  const symZip = makeRawZip([
    { name: 'link.json', text: '/etc/passwd', method: 0, externalAttr: (0o120777 << 16) >>> 0 },
  ]);
  await assert.rejects(() => extractZipPresetFiles(symZip), /symlink/);

  // Encrypted entry
  const encZip = makeRawZip([{ name: 'secret.json', text: sample, method: 0, flags: 0x0801 }]);
  await assert.rejects(() => extractZipPresetFiles(encZip), /Encrypted/);

  // Unsupported compression method (BZIP2 = 12)
  const bzipZip = makeRawZip([{ name: 'a.json', text: sample, method: 12 }]);
  await assert.rejects(() => extractZipPresetFiles(bzipZip), /Unsupported ZIP compression method/);

  // CRC-32 tampering
  const badCrcZip = makeRawZip([{ name: 'a.json', text: sample, method: 8, crc: 0x12345678 }]);
  await assert.rejects(() => extractZipPresetFiles(badCrcZip), /CRC-32 checksum mismatch/);

  // Decompression bomb (including forged header uncompressedSize)
  const bigJson = serializePresetJson({ name: 'Big', system_prompt: 'A'.repeat(200_000), params: {} });
  const bombZip = makeRawZip([{ name: 'big.json', text: bigJson, method: 8 }]);
  assert.ok(bombZip.length < 5_000);
  await assert.rejects(
    () => extractZipPresetFiles(bombZip, { limits: { maxEntryBytes: 4096 } }),
    /maximum allowed/,
  );

  const forgedBombZip = makeRawZip([
    { name: 'big.json', text: bigJson, method: 8, uncompressedSize: 100 },
  ]);
  await assert.rejects(
    () => extractZipPresetFiles(forgedBombZip, { limits: { maxEntryBytes: 4096 } }),
    /maximum allowed/,
  );

  // Too many entries
  const manyZip = makeRawZip([
    { name: 'a.json', text: serializePresetJson({ name: 'A', system_prompt: null, params: {} }) },
    { name: 'b.json', text: serializePresetJson({ name: 'B', system_prompt: null, params: {} }) },
    { name: 'c.json', text: serializePresetJson({ name: 'C', system_prompt: null, params: {} }) },
  ]);
  await assert.rejects(
    () => extractZipPresetFiles(manyZip, { limits: { maxEntries: 2 } }),
    /too many entries/,
  );

  // Duplicate preset name across ZIP + loose file
  const zipOne = buildPresetsZip([{ name: 'Dup', system_prompt: 'From zip', params: {} }], 'json');
  await assert.rejects(
    () => parsePresetInputs([
      { name: 'pack.zip', bytes: zipOne },
      { name: 'dup.json', text: serializePresetJson({ name: 'Dup', system_prompt: 'Loose', params: {} }) },
    ]),
    /Duplicate preset name/,
  );

  // Polyglot prefix before ZIP magic
  const polyglot = new Uint8Array(6 + zipOne.length);
  polyglot.set(new TextEncoder().encode('GIF89a'), 0);
  polyglot.set(zipOne, 6);
  await assert.rejects(() => extractZipPresetFiles(polyglot), /missing ZIP header at start/);

  // Local-vs-central filename mismatch (Trojan ZIP)
  const mismatchZip = makeRawZip([
    { name: 'safe.json', localName: 'evil.json', text: sample, method: 0 },
  ]);
  await assert.rejects(() => extractZipPresetFiles(mismatchZip), /Local\/central filename mismatch/);

  // Overlapping local entry ranges (non-recursive overlapping ZIP bomb)
  const overlapZip = makeRawZip([
    { name: 'a.json', text: sample, method: 0 },
    { name: 'a.json', text: sample, method: 0, omitLocal: true, localHeaderOffset: 0 },
  ]);
  await assert.rejects(() => extractZipPresetFiles(overlapZip), /overlapping entries/);

  // Duplicate normalized entry paths inside one ZIP
  const dupPathZip = makeRawZip([
    { name: 'Alpha.json', text: serializePresetJson({ name: 'Alpha', system_prompt: null, params: {} }) },
    { name: 'alpha.json', text: serializePresetJson({ name: 'AlphaTwo', system_prompt: null, params: {} }) },
  ]);
  await assert.rejects(() => extractZipPresetFiles(dupPathZip), /Duplicate entry path/);

  // Batch-level caps across multiple ZIPs
  const zA = buildPresetsZip([{ name: 'A', system_prompt: 'x'.repeat(200), params: {} }], 'json');
  const zB = buildPresetsZip([{ name: 'B', system_prompt: 'y'.repeat(200), params: {} }], 'json');
  await assert.rejects(
    () => parsePresetInputs(
      [{ name: 'a.zip', bytes: zA }, { name: 'b.zip', bytes: zB }],
      { limits: { maxTotalBytes: 350 } },
    ),
    /maximum total/,
  );
  await assert.rejects(
    () => parsePresetInputs(
      [{ name: 'a.zip', bytes: zA }, { name: 'b.zip', bytes: zB }],
      { limits: { maxPresets: 1 } },
    ),
    /maximum preset count/,
  );
});

test('extractZipPresetFiles supports streamed data-descriptor ZIPs (flag 0x0008)', async () => {
  const rec = { name: 'Streamed', system_prompt: 'Data descriptor body', params: { temperature: 0.4 } };
  const ddZip = makeRawZip([
    {
      name: 'Streamed.json',
      text: serializePresetJson(rec),
      method: 8,
      flags: 0x0808,
      dataDescriptor: true,
    },
  ]);
  const parsed = await parsePresetInputs([{ name: 'streamed.zip', bytes: ddZip }]);
  assert.deepEqual(parsed, [rec]);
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

test('preset JSON round-trips system_media and markdown import preserves existing media', () => {
  const b64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=';
  const preset = {
    name: 'Visual Persona',
    system_prompt: 'You have an avatar.',
    params: { temperature: 0.7 },
    system_media: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: b64 } }],
  };
  const jsonText = serializePresetJson(preset);
  const parsed = parsePresetJson(jsonText);
  assert.deepEqual(parsed.system_media, preset.system_media);

  assert.equal(serializePresetJson({ name: 'Plain', system_prompt: 'Hi', params: {} }).includes('system_media'), false);

  const md = parsePresetMarkdown('---\nname: Visual Persona\nparams:\n  temperature: 0.7\n---\n\nYou have an avatar.\n');
  const diffMd = diffPreset(preset, md);
  assert.equal(diffMd.changed, false);
  assert.equal(diffMd.mediaChanged, false);

  const diffChanged = diffPreset(preset, { ...preset, system_media: [] });
  assert.equal(diffChanged.changed, true);
  assert.equal(diffChanged.mediaChanged, true);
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

test('parsePresetMarkdown rejects prototype-pollution keys inside nested JSON params', () => {
  assert.throws(
    () => parsePresetMarkdown('---\nname: Bad\nparams:\n  extra: {"__proto__":1}\n---\n'),
    /Forbidden param key/,
  );
});

test('preset JSON, Markdown, and diff preserve external_key and prompt_mode', () => {
  const rec = {
    name: 'Prepender',
    system_prompt: 'Always start strong.',
    params: { temperature: 0.7 },
    external_key: 'writing/prepender',
    prompt_mode: 'prepend',
  };
  const jsonText = serializePresetJson(rec);
  assert.deepEqual(parsePresetJson(jsonText), rec);

  const mdText = serializePresetMarkdown(rec);
  assert.ok(mdText.includes('external_key: writing/prepender'));
  assert.ok(mdText.includes('prompt_mode: prepend'));
  assert.deepEqual(parsePresetMarkdown(mdText), rec);

  // Default prompt_mode ("replace") and absent external_key are omitted from exports.
  const plainJson = serializePresetJson({ name: 'Plain', system_prompt: 'Hi', params: {}, prompt_mode: 'replace' });
  assert.equal(plainJson.includes('prompt_mode'), false);
  assert.equal(plainJson.includes('external_key'), false);

  const diffSame = diffPreset(rec, rec);
  assert.equal(diffSame.changed, false);
  assert.equal(diffSame.promptModeChanged, false);

  const diffMode = diffPreset(rec, { ...rec, prompt_mode: 'append' });
  assert.equal(diffMode.changed, true);
  assert.equal(diffMode.promptModeChanged, true);
});

test('preset JSON, Markdown, and diff preserve composition stacks', () => {
  const rec = {
    name: 'Ideogram Warm',
    system_prompt: null,
    params: { temperature: 1.0 },
    external_key: 'shrugtools:ideogram-warm',
    composition: ['shrugtools:ideogram46-t2i-neutral', 'h3:lens-lighting'],
  };
  assert.deepEqual(parsePresetJson(serializePresetJson(rec)), rec);

  const mdText = serializePresetMarkdown(rec);
  assert.ok(mdText.includes('composition:'));
  assert.deepEqual(parsePresetMarkdown(mdText), rec);

  const inlineMd = '---\nname: Inline\ncomposition: ["a", "b"]\n---\n';
  assert.deepEqual(parsePresetMarkdown(inlineMd).composition, ['a', 'b']);

  const diffSame = diffPreset(rec, rec);
  assert.equal(diffSame.changed, false);
  assert.equal(diffSame.compositionChanged, false);

  const diffComp = diffPreset(rec, { ...rec, composition: ['shrugtools:ideogram46-t2i-neutral'] });
  assert.equal(diffComp.changed, true);
  assert.equal(diffComp.compositionChanged, true);
});

test('preset JSON, Markdown, and diff preserve normalized tags', () => {
  const rec = {
    name: 'Tagged Base',
    system_prompt: 'Hello.',
    params: {},
    tags: ['video-contract', 'aspect-ratio'],
  };
  assert.deepEqual(parsePresetJson(serializePresetJson(rec)), rec);

  const mdText = serializePresetMarkdown(rec);
  assert.ok(mdText.includes('tags:'));
  assert.deepEqual(parsePresetMarkdown(mdText), rec);

  const inlineMd = '---\nname: Inline Tags\ntags: ["JSON", "json", "Format"]\n---\nBody.\n';
  assert.deepEqual(parsePresetMarkdown(inlineMd).tags, ['json', 'format']);

  const diffSame = diffPreset(rec, rec);
  assert.equal(diffSame.changed, false);
  assert.equal(diffSame.tagsChanged, false);

  const diffTags = diffPreset(rec, { ...rec, tags: ['video-contract'] });
  assert.equal(diffTags.changed, true);
  assert.equal(diffTags.tagsChanged, true);

  // Explicit empty tags: [] is preserved and triggers tagsChanged; omitted tags does not.
  const cleared = parsePresetJson(JSON.stringify({ name: 'Tagged Base', system_prompt: 'Hello.', params: {}, tags: [] }));
  assert.deepEqual(cleared.tags, []);
  assert.equal(diffPreset(rec, cleared).tagsChanged, true);
  assert.equal(diffPreset(rec, { name: 'Tagged Base', system_prompt: 'Hello.', params: {} }).tagsChanged, false);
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
