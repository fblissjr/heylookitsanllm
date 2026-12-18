// Run: node --test tests/e2e/embed-kit.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildPlan, cosine, evaluateCase, maxBytesFor, maxTextCharsFor, planBatches, scoreItem, summarize,
} from '../../frontend/js/embed-kit.js';
import {
  RETIRED_DATABASES, STORAGE_KEYS, STORAGE_REGISTRY,
  lsRead, lsWrite, sweepRetiredStorage,
} from '../../frontend/js/storage.js';

test('cosine of parallel, orthogonal and zero vectors', () => {
  assert.equal(cosine([1, 0], [2, 0]), 1);
  assert.equal(cosine([1, 0], [0, 1]), 0);
  assert.equal(cosine([0, 0], [1, 0]), 0);
});

test('rank counts only wrong documents above the best right one', () => {
  const pool = [[0, 1], [1, 0], [0.9, 0.1], [0.6, 0.8]];
  // query points along x: pool[1] is best, pool[2] next, pool[3] then pool[0].
  const right = evaluateCase([1, 0], pool, new Set([1]));
  assert.equal(right.rank, 1);
  assert.ok(right.margin > 0);
  const wrong = evaluateCase([1, 0], pool, new Set([3]));
  assert.equal(wrong.rank, 3); // pool[1] and pool[2] both outscore pool[3]
  assert.ok(wrong.margin < 0);
  const second = evaluateCase([1, 0], pool, new Set([1, 2]));
  assert.equal(second.rank, 1); // two positives: the best of them leads
});

test('a case with no positive is an error, and no negatives gives a null margin', () => {
  assert.throws(() => evaluateCase([1, 0], [[1, 0]], new Set()), /positive/);
  assert.equal(evaluateCase([1, 0], [[1, 0]], new Set([0])).margin, null);
});

test('summarize', () => {
  const s = summarize([{ rank: 1, margin: 0.2 }, { rank: 2, margin: -0.1 }, { rank: 5, margin: -0.3 }, { rank: 1, margin: null }]);
  assert.equal(s.r1, 0.5);
  assert.equal(s.r3, 0.75);
  assert.ok(Math.abs(s.mrr - (1 + 0.5 + 0.2 + 1) / 4) < 1e-12);
  assert.ok(Math.abs(s.meanMargin - (-0.2 / 3)) < 1e-12);
  assert.equal(s.minMargin, -0.3);
});

const has = () => true;

test('buildPlan dedupes the pool across cases and tracks indexes', () => {
  const plan = buildPlan({ cases: [
    { id: 'a', query: 'q1', positives: ['doc one'], negatives: ['shared'] },
    { id: 'b', query: 'q2', positives: ['shared'], negatives: [{ text: 'doc one' }] },
  ] }, has);
  assert.equal(plan.pool.length, 2);
  assert.deepEqual(plan.cases[0].positives, [0]);
  assert.deepEqual(plan.cases[0].negatives, [1]);
  assert.deepEqual(plan.cases[1].positives, [1]);
  assert.deepEqual(plan.cases[1].negatives, [0]);
});

test('a pool item identical to the query is excluded from that case only', () => {
  const plan = buildPlan({ cases: [
    { id: 'a', query: 'red circle', positives: ['pic'], negatives: ['other'] },
    { id: 'b', query: 'unrelated', positives: ['x'], negatives: ['red circle'] },
  ] }, has);
  const redCircle = plan.pool.findIndex((p) => p.text === 'red circle');
  assert.deepEqual(plan.cases[0].excluded, [redCircle]);
  assert.deepEqual(plan.cases[1].excluded, []);
  // Without the exclusion the identical copy (cosine 1) would outrank the positive.
  const pool = plan.pool.map((p) => (p.text === 'red circle' ? [1, 0] : p.text === 'pic' ? [0.8, 0.6] : [0, 1]));
  const q = [1, 0];
  assert.equal(evaluateCase(q, pool, new Set(plan.cases[0].positives)).rank, 2);
  const fixed = evaluateCase(q, pool, new Set(plan.cases[0].positives), new Set(plan.cases[0].excluded));
  assert.equal(fixed.rank, 1);
  assert.ok(fixed.margin > 0);
});

test('a query identical to its own positive is rejected', () => {
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: 'same', positives: ['same'] }] }, has), /identical to one of its own positives/);
});

test('buildPlan rejects malformed sets with a message naming the place', () => {
  assert.throws(() => buildPlan({ cases: [] }, has), /cases/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: 'q', positives: [] }] }, has), /x: needs at least one positive/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: 'q', positives: ['p', 'p'], negatives: ['p'] }] }, has), /both a positive and a negative/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: { image: 'a' }, positives: ['p'] }] }, has), /unknown field "image"/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: { file: 'a.png' }, positives: ['p'] }] }, () => false), /not in the chosen folder/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: '  ', positives: ['p'] }] }, has), /needs text or a file/);
  assert.throws(() => buildPlan({ cases: [{ id: 'x', query: 'q', positives: ['p'] }, { id: 'x', query: 'q', positives: ['p'] }] }, has), /Duplicate case id/);
});

test('buildPlan accepts video windows ("fps" or "content") and scoreItem scores best window', () => {
  const plan = buildPlan({ cases: [
    { id: 'vid', query: 'person walking', positives: [{ file: 'clip.mp4', windows: 'fps' }], negatives: ['other'] },
  ] }, has);
  assert.equal(plan.pool[0].windows, 'fps');
  assert.throws(() => buildPlan({ cases: [{ id: 'bad', query: 'q', positives: [{ file: 'clip.mp4', windows: 'invalid' }] }] }, has), /windows must be "fps" or "content"/);
  assert.throws(() => buildPlan({ cases: [{ id: 'bad2', query: 'q', positives: [{ text: 'hi', file: 'clip.mp4', windows: 'fps' }] }] }, has), /windows requires a single video file without text/);

  const windowedEntry = {
    embedding: [0, 1],
    windows: [{ start: 0, end: 32, embedding: [0, 1] }, { start: 32, end: 64, embedding: [1, 0] }],
  };
  assert.equal(scoreItem([1, 0], windowedEntry), 1);
  const res = evaluateCase([1, 0], [windowedEntry, [0.6, 0.8]], new Set([0]));
  assert.equal(res.rank, 1);
  assert.ok(Math.abs(res.margin - 0.4) < 1e-12);
});

test('maxBytesFor and planBatches fail closed when limits are missing', () => {
  assert.throws(() => maxBytesFor({}, 'image'), /Missing media_bytes limit/);
  assert.throws(() => maxTextCharsFor({}), /Missing text_chars limit/);
  assert.throws(() => planBatches([{ bytes: 10 }], {}), /Missing embedding request limits/);
  assert.equal(maxBytesFor({ limits: { media_bytes: { image: 1024 } } }, 'image'), 1024);
  assert.equal(maxTextCharsFor({ limits: { text_chars: 131072 } }), 131072);
});

test('FB-95: planBatches rejects entries exceeding text_chars limit', () => {
  const limits = { items: 4, request_media_bytes: 1024 * 1024, text_chars: 100 };
  assert.equal(planBatches([{ bytes: 1, textChars: 100 }], limits).length, 1);
  assert.throws(
    () => planBatches([{ bytes: 1, textChars: 101 }], limits),
    /100-character limit/,
  );
});

test('storage registry enforces registered keys and sweeps retired databases', async () => {
  assert.ok(RETIRED_DATABASES.includes('embed-kit:media-finder'));
  assert.ok(RETIRED_DATABASES.includes('heylook'));
  assert.equal(STORAGE_REGISTRY.length, Object.keys(STORAGE_KEYS).length);
  assert.throws(() => lsRead('unregistered.key'), /Unregistered browser storage key/);
  assert.throws(() => lsWrite('unregistered.key', 'v'), /Unregistered browser storage key/);

  const deletedDbs = [];
  const bag = new Map([
    ['heylook.v3.chat.draft-prompt', 'migrated draft'],
    ['heylook-v3-settings', 'stale'],
    ['heylook.loom.draft', '{"version":1}'],
    ['heylook.notebook.draft-prompt', 'retired nb draft'],
  ]);
  globalThis.localStorage = {
    getItem: (k) => (bag.has(k) ? bag.get(k) : null),
    setItem: (k, v) => bag.set(k, String(v)),
    removeItem: (k) => bag.delete(k),
  };
  globalThis.indexedDB = {
    deleteDatabase: (name) => { deletedDbs.push(name); },
  };
  try {
    sweepRetiredStorage();
    assert.equal(lsRead(STORAGE_KEYS.CHAT_DRAFT_PROMPT), 'migrated draft');
    assert.equal(bag.has('heylook-v3-settings'), false);
    assert.equal(bag.has('heylook.loom.draft'), false);
    assert.equal(bag.has('heylook.notebook.draft-prompt'), false);
    assert.equal('NOTEBOOK_DRAFT_PROMPT' in STORAGE_KEYS, false);
    assert.deepEqual(deletedDbs, ['embed-kit:media-finder', 'heylook']);
    // Repeat cold load on the same origin must skip waking IndexedDB IPC again.
    deletedDbs.length = 0;
    sweepRetiredStorage();
    assert.deepEqual(deletedDbs, [], 'repeat sweepRetiredStorage must not re-wake indexedDB');
    lsWrite(STORAGE_KEYS.CHAT_LAST_CONVERSATION, 'conv-1');
    assert.equal(lsRead(STORAGE_KEYS.CHAT_LAST_CONVERSATION), 'conv-1');
    lsWrite(STORAGE_KEYS.CHAT_LAST_CONVERSATION, '');
    assert.equal(lsRead(STORAGE_KEYS.CHAT_LAST_CONVERSATION), null);
  } finally {
    delete globalThis.localStorage;
    delete globalThis.indexedDB;
  }
});

test('clipboard-media: extracts Safari item-only clipboard files and deduplicates ClipboardItem representations', async () => {
  const {
    extractDataTransferMediaFiles,
    readClipboardMediaFiles,
    pickPreferredClipboardType,
  } = await import('../../frontend/js/clipboard-media.js');

  // 1. Safari pasteboard shape: files=[] while items holds DataTransferItem(kind='file')
  const rawBlob = new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' });
  const safariDt = {
    files: [],
    items: [
      { kind: 'string', type: 'text/html', getAsFile: () => null },
      { kind: 'file', type: 'image/png', getAsFile: () => rawBlob },
    ],
  };
  const pasted = extractDataTransferMediaFiles(safariDt, { acceptMimes: ['image/'] });
  assert.equal(pasted.length, 1);
  assert.equal(pasted[0].type, 'image/png');
  assert.match(pasted[0].name, /^pasted-image-1\.png$/);

  // 2. SVG representations are skipped in favour of raster PNG/JPEG
  assert.equal(
    pickPreferredClipboardType(['image/svg+xml', 'image/jpeg', 'image/png'], ['image/']),
    'image/png',
  );
  assert.equal(pickPreferredClipboardType(['image/svg+xml'], ['image/']), null);

  // 3. navigator.clipboard.read() reads one preferred blob per ClipboardItem
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const pngBytes = new Blob([new Uint8Array([1, 2, 3])], { type: 'image/png' });
  const heicBytes = new Blob([new Uint8Array([4, 5, 6])], { type: 'image/heic' });
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      clipboard: {
        read: async () => [
          {
            types: ['text/plain', 'image/jpeg', 'image/png'],
            getType: async (t) => {
              assert.equal(t, 'image/png');
              return pngBytes;
            },
          },
          {
            types: ['image/heic'],
            getType: async (t) => {
              assert.equal(t, 'image/heic');
              return heicBytes;
            },
          },
        ],
      },
    },
  });
  try {
    const res = await readClipboardMediaFiles({ acceptMimes: ['image/'] });
    assert.equal(res.error, null);
    assert.equal(res.empty, false);
    assert.equal(res.files.length, 2);
    assert.equal(res.files[0].type, 'image/png');
    assert.equal(res.files[1].type, 'image/heic');
    assert.equal(res.files[1].name, 'pasted-image-2.heic');
  } finally {
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    else delete globalThis.navigator;
  }
});
