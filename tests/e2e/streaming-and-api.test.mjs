// Unit tests for frontend/js/streaming.js and frontend/js/api.js (httpError).
// Run with:
//   node --test tests/e2e/streaming-and-api.test.mjs

import test from 'node:test';
import assert from 'node:assert/strict';

import { streamTypedSSE, streamMessages, streamGenerate } from '../../frontend/js/streaming.js';
import { httpError } from '../../frontend/js/api.js';

function makeStreamResponse(chunks, { status = 200, headers = {} } = {}) {
  const enc = new TextEncoder();
  let idx = 0;
  let cancelled = false;
  const stream = new ReadableStream({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(enc.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
    cancel() {
      cancelled = true;
    },
  });
  const hdrs = new Headers(headers);
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    headers: hdrs,
    body: stream,
    wasCancelled: () => cancelled,
  };
}

function makeJsonResponse(body, { status = 400, statusText = 'Bad Request', headers = {} } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    headers: new Headers(headers),
    json: async () => body,
  };
}

test('streamTypedSSE parses chunk-split CRLF/LF SSE frames and ignores keepalive comments', async () => {
  const origFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => makeStreamResponse([
      ': keepalive\r\n\r\n',
      'event: content_block_de',
      'lta\r\ndata: {"delta":{"type":"text_delta","text":"Hel',
      'lo"}}\r\n\r\n',
      'event: message_stop\ndata: {"performance":{"generation_tps":55.2}}\n\n',
    ]);

    const seen = [];
    const { aborted } = await streamTypedSSE('/v1/messages', { model: 'm' }, {
      onEvent: (type, data) => seen.push([type, data]),
    });
    assert.equal(aborted, false);
    assert.equal(seen.length, 2);
    assert.equal(seen[0][0], 'content_block_delta');
    assert.equal(seen[0][1].delta.text, 'Hello');
    assert.equal(seen[1][0], 'message_stop');
    assert.equal(seen[1][1].performance.generation_tps, 55.2);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamTypedSSE retries on 503 model_overloaded and aborts cleanly during retry sleep', async () => {
  const origFetch = globalThis.fetch;
  try {
    let calls = 0;
    globalThis.fetch = async () => {
      calls++;
      if (calls === 1) {
        return makeJsonResponse(
          { error: { code: 'model_overloaded', message: 'Busy' } },
          { status: 503, statusText: 'Service Unavailable', headers: { 'Retry-After': '0.01' } },
        );
      }
      return makeStreamResponse(['event: message_stop\ndata: {"performance":{}}\n\n']);
    };

    const waits = [];
    const res = await streamTypedSSE('/v1/messages', {}, {
      onRetryWait: (sec, attempt) => waits.push([sec, attempt]),
      onEvent: () => {},
    });
    assert.equal(res.aborted, false);
    assert.equal(calls, 2);
    assert.deepEqual(waits, [[0.01, 1]]);

    // Abort during retry sleep returns { aborted: true } without throwing
    const ac = new AbortController();
    globalThis.fetch = async () => makeJsonResponse(
      { error: { code: 'model_overloaded', message: 'Busy' } },
      { status: 503, headers: { 'Retry-After': '10' } },
    );
    const p = streamTypedSSE('/v1/messages', {}, {
      signal: ac.signal,
      onRetryWait: () => queueMicrotask(() => ac.abort()),
      onEvent: () => {},
    });
    const abortedRes = await p;
    assert.equal(abortedRes.aborted, true);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamMessages throws on in-band error while streamGenerate tags err.inBand and delivers heylook_saved', async () => {
  const origFetch = globalThis.fetch;
  try {
    // streamMessages: in-band error ends generation and routes to onError, not onComplete
    globalThis.fetch = async () => makeStreamResponse([
      'event: content_block_delta\ndata: {"delta":{"type":"text_delta","text":"Hi"}}\n\n',
      'event: error\ndata: {"error":{"type":"invalid_request_error","message":"bad image"}}\n\n',
      'event: message_stop\ndata: {"performance":{}}\n\n',
    ]);
    let msgCompleted = false;
    let msgErr = null;
    await streamMessages({ model: 'm' }, {
      onComplete: () => { msgCompleted = true; },
      onError: (e) => { msgErr = e; },
    });
    assert.equal(msgCompleted, false);
    assert.ok(msgErr);
    assert.equal(msgErr.message, 'bad image');
    assert.equal(msgErr.code, 'invalid_request_error');

    // streamGenerate: in-band error sets err.inBand = true AND still delivers message_stop.performance + heylook_saved + onComplete
    globalThis.fetch = async () => makeStreamResponse([
      'event: content_block_delta\ndata: {"delta":{"type":"text_delta","text":"Partial"}}\n\n',
      'event: error\ndata: {"error":{"type":"api_error","message":"decode fail"}}\n\n',
      'event: message_stop\ndata: {"performance":{"prompt_tps":912.4,"generation_tps":44.1}}\n\n',
      'event: heylook_saved\ndata: {"end_reason":"error","messages":[{"id":"m1","content":"Partial"}]}\n\n',
    ]);
    let genErr = null;
    let genSaved = null;
    let genDone = null;
    await streamGenerate('conv-1', { mode: 'append' }, {
      onError: (e) => { genErr = e; },
      onSaved: (s) => { genSaved = s; },
      onComplete: (c) => { genDone = c; },
    });
    assert.ok(genErr);
    assert.equal(genErr.inBand, true);
    assert.equal(genErr.message, 'decode fail');
    assert.equal(genSaved?.end_reason, 'error');
    assert.equal(genDone?.content, 'Partial');
    assert.equal(genDone?.performance?.prompt_tps, 912.4);
    assert.equal(genDone?.saved?.end_reason, 'error');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamTypedSSE cancels reader on AbortError during read', async () => {
  const origFetch = globalThis.fetch;
  try {
    let cancelled = false;
    const abortErr = new DOMException('Aborted', 'AbortError');
    const body = {
      getReader() {
        return {
          read: async () => { throw abortErr; },
          cancel: async () => { cancelled = true; },
        };
      },
    };
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers(),
      body,
    });
    const res = await streamTypedSSE('/v1/messages', {}, { onEvent: () => {} });
    assert.equal(res.aborted, true);
    assert.equal(cancelled, true);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('httpError formats FastAPI 422 arrays, preserves structured detail, parses Retry-After, and redirects on 401 auth_required', async () => {
  const err422 = await httpError(makeJsonResponse({
    detail: [
      { loc: ['body', 'temperature'], msg: 'less than or equal to 2.0' },
      { loc: ['body', 'seed'], msg: 'greater than or equal to 0' },
    ],
  }, { status: 422, statusText: 'Unprocessable Entity' }));
  assert.equal(err422.status, 422);
  assert.equal(err422.message, 'temperature: less than or equal to 2.0; seed: greater than or equal to 0');
  assert.equal(err422.detail, null);

  const errObj = await httpError(makeJsonResponse({
    detail: { field: 'ctx_size', error: 'exceeds memory' },
  }, { status: 400 }));
  assert.equal(errObj.message, 'exceeds memory');
  assert.deepEqual(errObj.detail, { field: 'ctx_size', error: 'exceeds memory' });

  const err503 = await httpError(makeJsonResponse(
    { error: { code: 'model_overloaded', message: 'Busy' } },
    { status: 503, headers: { 'Retry-After': '4' } },
  ));
  assert.equal(err503.code, 'model_overloaded');
  assert.equal(err503.retryAfter, 4);

  const prevWindow = globalThis.window;
  let redirectedTo = null;
  try {
    globalThis.window = {
      location: {
        pathname: '/',
        hash: '#/chat',
        assign: (url) => { redirectedTo = url; },
      },
    };
    const err401 = await httpError(makeJsonResponse(
      { error: { code: 'auth_required', message: 'Sign in' } },
      { status: 401 },
    ));
    assert.equal(err401.status, 401);
    assert.equal(redirectedTo, '/login#/chat');
  } finally {
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
  }
});

test('Wave F2: streamTypedSSE joins multi-line data, flushes trailing EOF frame, and exits immediately on pre-aborted retry', async () => {
  const origFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => makeStreamResponse([
      'event: content_block_delta\ndata: {"delta":\ndata: {"type":"text_delta","text":"Split"}}\n\n',
      'event: message_stop\ndata: {"performance":{"generation_tps":77}}',
    ]);
    const seen = [];
    const { aborted } = await streamTypedSSE('/v1/messages', {}, {
      onEvent: (type, data) => seen.push([type, data]),
    });
    assert.equal(aborted, false);
    assert.equal(seen.length, 2);
    assert.equal(seen[0][1].delta.text, 'Split');
    assert.equal(seen[1][0], 'message_stop');
    assert.equal(seen[1][1].performance.generation_tps, 77);

    // Pre-aborted signal during 503 httpError resolves immediately without sleeping 10s
    const ac = new AbortController();
    globalThis.fetch = async () => ({
      ok: false,
      status: 503,
      statusText: 'Service Unavailable',
      headers: new Headers({ 'Retry-After': '10' }),
      json: async () => {
        ac.abort();
        return { error: { code: 'model_overloaded', message: 'Busy' } };
      },
    });
    const t0 = Date.now();
    const res = await streamTypedSSE('/v1/messages', {}, { signal: ac.signal, onEvent: () => {} });
    assert.equal(res.aborted, true);
    assert.ok(Date.now() - t0 < 500, 'pre-aborted signal must not wait Retry-After');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamTypedSSE cursor scanner parses mixed CRLF/LF multi-frame chunk and split tail in order', async () => {
  const origFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => makeStreamResponse([
      'event: content_block_delta\r\ndata: {"i":1}\r\n\r\nevent: content_block_delta\ndata: {"i":2}\n\nevent: content_block_delta\r\ndata: {"i":',
      '3}\r\n\r\nevent: message_stop\ndata: {"done":true}\n\n',
    ]);
    const seen = [];
    const { aborted } = await streamTypedSSE('/v1/messages', {}, {
      onEvent: (type, data) => seen.push([type, data]),
    });
    assert.equal(aborted, false);
    assert.deepEqual(seen, [
      ['content_block_delta', { i: 1 }],
      ['content_block_delta', { i: 2 }],
      ['content_block_delta', { i: 3 }],
      ['message_stop', { done: true }],
    ]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamMessageBranches routes multiplexed branch_index events and branches_stop', async () => {
  const { streamMessageBranches } = await import('../../frontend/js/streaming.js');
  const origFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url, init) => {
      assert.equal(url, '/v1/messages/branches');
      const sent = JSON.parse(init.body);
      assert.equal(sent.stream, true);
      assert.equal(sent.branches.length, 2);
      return makeStreamResponse([
        'event: content_block_delta\ndata: {"branch_index":0,"delta":{"type":"text_delta","text":"A1"}}\n\n',
        'event: content_block_delta\ndata: {"branch_index":1,"delta":{"type":"text_delta","text":"B1"}}\n\n',
        'event: message_delta\ndata: {"branch_index":0,"usage":{"output_tokens":2}}\n\n',
        'event: message_stop\ndata: {"branch_index":0,"performance":{"generation_tps":50}}\n\n',
        'event: message_delta\ndata: {"branch_index":1,"usage":{"output_tokens":3}}\n\n',
        'event: message_stop\ndata: {"branch_index":1,"performance":{"generation_tps":55}}\n\n',
        'event: branches_stop\ndata: {"type":"branches_stop","branch_count":2,"usage":{"output_tokens":5}}\n\n',
      ]);
    };
    const tokens = [];
    const doneArms = [];
    let agg = null;
    await streamMessageBranches(
      { model: 'm', messages: [{ role: 'user', content: 'hi' }], branches: [{}, {}] },
      {
        onBranchToken: (bi, delta) => tokens.push([bi, delta]),
        onBranchComplete: (bi, res) => doneArms.push([bi, res.content, res.usage.output_tokens]),
        onComplete: ({ aggregate }) => { agg = aggregate; },
      },
    );
    assert.deepEqual(tokens, [[0, 'A1'], [1, 'B1']]);
    assert.deepEqual(doneArms, [[0, 'A1', 2], [1, 'B1', 3]]);
    assert.equal(agg.branch_count, 2);
    assert.equal(agg.usage.output_tokens, 5);
  } finally {
    globalThis.fetch = origFetch;
  }
});
