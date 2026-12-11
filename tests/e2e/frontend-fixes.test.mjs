import test from 'node:test';
import assert from 'node:assert/strict';

import { createDocumentWriter } from '../../frontend/js/document-writer.js';
import { isOffDepth, createSettingsBag } from '../../frontend/js/settings.js';
import { onBeforeLogout, logoutSession } from '../../frontend/js/api.js';
import { diagnoseLoadError } from '../../frontend/core/shell.js';
import { paintPromptPreview } from '../../frontend/js/prompt-preview.js';

test('FB-35: keepalive putSystemPrompt aborts an in-flight non-keepalive PUT without firing onError', async () => {
  const calls = [];
  const errors = [];
  let resolveSlow;
  let rejectSlow;

  const writer = createDocumentWriter({
    update: (docId, body, opts) => {
      calls.push({ docId, body, opts });
      if (!opts.keepalive) {
        return new Promise((res, rej) => {
          resolveSlow = res;
          rejectSlow = rej;
          opts.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            rej(err);
          });
        });
      }
      return Promise.resolve({ ok: true });
    },
    onError: (msg) => errors.push(msg),
  });

  const p1 = writer.putSystemPrompt('conv-1', 'old prompt');
  await Promise.resolve();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].opts.keepalive, false);
  assert.equal(calls[0].opts.signal.aborted, false);

  const p2 = writer.putSystemPrompt('conv-1', 'newest prompt', { keepalive: true });
  assert.equal(calls[0].opts.signal.aborted, true, 'older in-flight PUT should be aborted');
  assert.equal(calls.length, 2);
  assert.equal(calls[1].opts.keepalive, true);
  assert.equal(calls[1].body.system_prompt, 'newest prompt');

  await Promise.all([p1, p2]);
  assert.deepEqual(errors, [], 'AbortError from cancelled older PUT must not surface to onError');
  void resolveSlow;
  void rejectSlow;
});

test('FB-35: keepalive skips queued older writes for same doc and never aborts a different doc', async () => {
  const sent = [];
  const errors = [];
  let releaseDocA;
  const writer = createDocumentWriter({
    update: (docId, body, opts) => {
      sent.push({ docId, prompt: body.system_prompt, keepalive: opts.keepalive, signal: opts.signal });
      if (!opts.keepalive && docId === 'doc-a' && body.system_prompt === 'a1') {
        return new Promise((res, rej) => {
          releaseDocA = res;
          opts.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            rej(err);
          });
        });
      }
      return Promise.resolve({ ok: true });
    },
    onError: (msg) => errors.push(msg),
  });

  // 1. Start a1 (in-flight), queue a2 behind it, then fire keepalive a3.
  const p1 = writer.putSystemPrompt('doc-a', 'a1');
  const p2 = writer.putSystemPrompt('doc-a', 'a2');
  await Promise.resolve();
  const p3 = writer.putSystemPrompt('doc-a', 'a3', { keepalive: true });
  await Promise.all([p1, p2, p3]);
  assert.deepEqual(
    sent.map((c) => `${c.docId}:${c.prompt}:${c.keepalive}`),
    ['doc-a:a1:false', 'doc-a:a3:true'],
    'queued older write a2 must be skipped once keepalive a3 fired',
  );
  assert.equal(sent[0].signal.aborted, true);

  // 2. Start a1 on doc-a, then fire keepalive on doc-b: doc-a must NOT be aborted.
  sent.length = 0;
  const pa = writer.putSystemPrompt('doc-a', 'a1');
  await Promise.resolve();
  const pb = writer.putSystemPrompt('doc-b', 'b-hide', { keepalive: true });
  assert.equal(sent[0].signal.aborted, false, 'keepalive on doc-b must not abort doc-a');
  releaseDocA({ ok: true });
  await Promise.all([pa, pb]);
  assert.deepEqual(errors, []);
});

test('FB-59: isOffDepth catches off-depth values even when enable_thinking is already false', () => {
  const thinking = {
    switch: true,
    depth: {
      values: ['none', 'low', 'medium', 'high'],
      default: 'medium',
      off: ['none'],
      aliases: { off: 'none' },
    },
  };
  assert.equal(isOffDepth(thinking, 'none'), true);
  assert.equal(isOffDepth(thinking, 'off'), true);
  assert.equal(isOffDepth(thinking, 'high'), false);
  assert.equal(isOffDepth(thinking, null), false);

  const bag = createSettingsBag();
  bag.setMany({ enable_thinking: false, reasoning_effort: 'none' });
  assert.equal(bag.thinkingChoice(thinking), 'off');
  // Simulating the fixed thinkBtn toggle branch:
  assert.equal(isOffDepth(thinking, bag.get('reasoning_effort')), true);
  bag.setMany({ enable_thinking: true, reasoning_effort: null });
  assert.equal(bag.thinkingChoice(thinking), 'on');
});

test('FB-67: logoutSession awaits onBeforeLogout flushes before POST /logout', async () => {
  const order = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    order.push(`fetch:${init?.method}:${url}`);
    return { ok: true, status: 200 };
  };
  const off = onBeforeLogout(async () => {
    order.push('flush:start');
    await new Promise((r) => setTimeout(r, 15));
    order.push('flush:done');
  });
  try {
    await logoutSession();
  } finally {
    off();
    globalThis.fetch = origFetch;
  }
  assert.deepEqual(order, ['flush:start', 'flush:done', 'fetch:POST:/logout']);
});

test('FB-68: diagnoseLoadError distinguishes offline, server-down, 401, and stale-module errors', async () => {
  const fetchErr = new TypeError('Failed to fetch dynamically imported module: /applets/chat/index.js');

  const offlineHint = await diagnoseLoadError(fetchErr, '/applets/chat/index.js', { online: false });
  assert.match(offlineHint, /offline/i);

  const downHint = await diagnoseLoadError(fetchErr, '/applets/chat/index.js', {
    online: true,
    fetchImpl: async () => { throw new TypeError('Failed to fetch'); },
  });
  assert.match(downHint, /server is not responding/i);

  const authHint = await diagnoseLoadError(fetchErr, '/applets/chat/index.js', {
    online: true,
    fetchImpl: async (url) => (url === '/health' ? { ok: true, status: 200 } : { ok: false, status: 401 }),
  });
  assert.match(authHint, /session has expired/i);

  const staleHint = await diagnoseLoadError(fetchErr, '/applets/chat/index.js', {
    online: true,
    fetchImpl: async () => ({ ok: true, status: 200 }),
  });
  assert.match(staleHint, /stale cached copy/i);

  const mixedHint = await diagnoseLoadError(new TypeError('foo is not a function'), '/applets/chat/index.js', {
    online: true,
  });
  assert.match(mixedHint, /stale cached copy/i);

  const otherHint = await diagnoseLoadError(new Error('unexpected JSON'), '/applets/chat/index.js', {
    online: true,
  });
  assert.equal(otherHint, null);
});

test('FB-57: paintPromptPreview discloses staged composer attachments', () => {
  class MockNode {
    constructor(tag) {
      this.tag = tag;
      this.attrs = {};
      this.children = [];
      this.hidden = false;
    }
    setAttribute(k, v) { this.attrs[k] = v; }
    addEventListener() {}
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = [...nodes]; }
  }
  const origDoc = globalThis.document;
  const origNode = globalThis.Node;
  globalThis.Node = MockNode;
  globalThis.document = {
    createElement: (tag) => new MockNode(tag),
    createTextNode: (t) => String(t),
    createDocumentFragment: () => new MockNode('#frag'),
  };
  try {
    const host = new MockNode('div');
    paintPromptPreview(
      host,
      { model_id: 'm1', provider: 'mlx', char_count: 10, prompt: 'hello', markers: [] },
      () => {},
      { stagedMedia: { images: 2, audio: 1, video: 0 } },
    );
    const notes = host.children.filter((c) => c.attrs?.role === 'note');
    assert.equal(notes.length, 1);
    assert.match(notes[0].children.join(''), /2 images and 1 audio clip staged in the composer are not included/i);
  } finally {
    globalThis.document = origDoc;
    globalThis.Node = origNode;
  }
});
