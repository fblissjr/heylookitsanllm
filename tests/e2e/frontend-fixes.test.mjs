import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { createDocumentWriter } from '../../frontend/js/document-writer.js';
import { isOffDepth, createSettingsBag } from '../../frontend/js/settings.js';
import { onBeforeLogout, logoutSession } from '../../frontend/js/api.js';
import { diagnoseLoadError } from '../../frontend/core/shell.js';
import { createServerStore } from '../../frontend/core/server.js';
import { createApplet } from '../../frontend/core/applet.js';
import { releaseCanvas } from '../../frontend/js/utils.js';
import { paintPromptPreview } from '../../frontend/js/prompt-preview.js';
import { createTailFollower } from '../../frontend/js/tail-follow.js';
import { throttleToInterval } from '../../frontend/js/utils.js';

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

test('iOS opt: createServerStore.getPresets deduplicates concurrent calls, caches within TTL, and invalidates cleanly', async () => {
  let fetches = 0;
  const store = createServerStore({
    async listPresets() {
      fetches += 1;
      await new Promise((r) => setTimeout(r, 5));
      return { presets: [{ id: `p${fetches}`, name: `Preset ${fetches}` }] };
    },
  });

  const [a, b] = await Promise.all([store.getPresets(), store.getPresets()]);
  assert.equal(fetches, 1, 'concurrent getPresets must share one in-flight request');
  assert.equal(a[0].id, 'p1');
  assert.equal(b[0].id, 'p1');

  const cached = await store.getPresets();
  assert.equal(fetches, 1, 'warm getPresets must hit cache within FRESH_MS');
  assert.equal(cached[0].id, 'p1');

  store.invalidatePresets();
  const refreshed = await store.getPresets();
  assert.equal(fetches, 2, 'invalidatePresets must force next read to refetch');
  assert.equal(refreshed[0].id, 'p2');
});

test('iOS opt: createApplet coalesces duplicate hide/resume edges and gates suspended keepAlive panes', async () => {
  const docTarget = new EventTarget();
  const winTarget = new EventTarget();
  const origDoc = globalThis.document;
  const origWin = globalThis.window;
  let visState = 'visible';
  Object.defineProperty(docTarget, 'visibilityState', { get: () => visState });
  globalThis.document = docTarget;
  globalThis.window = winTarget;

  try {
    let hides = 0;
    let resumes = 0;
    const applet = createApplet({
      setup(ctx) {
        ctx.onHide(() => { hides += 1; });
        ctx.onResume(() => { resumes += 1; });
      },
    });
    const dispose = await applet.mount({});

    // Back-to-back visibilitychange(hidden) + pagehide must coalesce to 1 hide.
    visState = 'hidden';
    docTarget.dispatchEvent(new Event('visibilitychange'));
    winTarget.dispatchEvent(new Event('pagehide'));
    assert.equal(hides, 1);

    // Back-to-back visibilitychange(visible) + pageshow(persisted) must coalesce to 1 resume.
    visState = 'visible';
    docTarget.dispatchEvent(new Event('visibilitychange'));
    const ps = new Event('pageshow');
    ps.persisted = true;
    winTarget.dispatchEvent(ps);
    assert.equal(resumes, 1);

    // Suspended keepAlive pane must ignore onResume while hidden behind another applet.
    applet.suspend();
    await new Promise((r) => setTimeout(r, 260));
    docTarget.dispatchEvent(new Event('visibilitychange'));
    assert.equal(resumes, 1, 'suspended keepAlive pane must not fire onResume');

    await dispose();
  } finally {
    globalThis.document = origDoc;
    globalThis.window = origWin;
  }
});

test('iOS opt: releaseCanvas zeroes canvas dimensions safely to release WebKit IOSurfaces', () => {
  const c = { width: 2048, height: 1536 };
  releaseCanvas(c);
  assert.equal(c.width, 0);
  assert.equal(c.height, 0);
  releaseCanvas(null);
});

test('iOS opt: mic-worklet flushes trailing <4096-sample buffer on flush command', async () => {
  const fs = await import('node:fs/promises');
  const vm = await import('node:vm');
  const src = await fs.readFile(new URL('../../frontend/js/mic-worklet.js', import.meta.url), 'utf8');
  let RegisteredCtor = null;
  const posted = [];
  class FakeAudioWorkletProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage(msg) { posted.push(msg); },
      };
    }
  }
  vm.runInNewContext(src, {
    AudioWorkletProcessor: FakeAudioWorkletProcessor,
    registerProcessor: (_name, Ctor) => { RegisteredCtor = Ctor; },
    Float32Array,
  });
  assert.ok(RegisteredCtor, 'mic-worklet must register HeylookMicCaptureProcessor');
  const proc = new RegisteredCtor();
  // Feed 500 samples (< 4096 batch threshold), then send 'flush'.
  const tail = new Float32Array(500).fill(0.25);
  proc.process([[tail]]);
  assert.equal(posted.length, 0, 'partial batch must wait before flush');
  proc.port.onmessage({ data: 'flush' });
  assert.equal(posted.length, 2, 'flush must emit trailing Float32Array and { flushed: true }');
  assert.ok(posted[0] instanceof Float32Array);
  assert.equal(posted[0].length, 500);
  assert.equal(posted[0][0], 0.25);
  assert.equal(posted[1]?.flushed, true);
});

test('iOS opt: runSequentialForks compiles each arm lazily via buildSpec instead of upfront', async () => {
  const { runSequentialForks } = await import('../../frontend/applets/loom/runner.js');
  const events = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    const sse = [
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n',
      'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ].join('');
    return new Response(sse, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
  };
  try {
    await runSequentialForks({
      count: 2,
      buildSpec: async (i) => {
        events.push(`build:${i}`);
        return { body: { model: 'm', messages: [{ role: 'user', content: `arm ${i}` }], stream: true } };
      },
      onStartArm: (i) => events.push(`start:${i}`),
      onCompleteArm: (i) => events.push(`done:${i}`),
    });
    assert.deepEqual(events, ['build:0', 'start:0', 'done:0', 'build:1', 'start:1', 'done:1']);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Wave F3: runSequentialForks stops multi-fork loop on transport drop even when stopOnError is false', async () => {
  const { runSequentialForks } = await import('../../frontend/applets/loom/runner.js');
  const origFetch = globalThis.fetch;
  let fetchCount = 0;
  globalThis.fetch = async () => {
    fetchCount += 1;
    throw new TypeError('Load failed');
  };
  const errors = [];
  try {
    await runSequentialForks({
      count: 3,
      stopOnError: false,
      buildSpec: async (i) => ({ body: { model: 'm', messages: [{ role: 'user', content: `arm ${i}` }], stream: true } }),
      onErrorArm: (i, err) => errors.push([i, err.message]),
    });
    assert.equal(fetchCount, 1, 'remaining arms must not launch after a network/transport drop');
    assert.deepEqual(errors, [[0, 'Load failed']]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('iOS chat: .thinking__body does not create a nested vertical scroll container', () => {
  const css = readFileSync(new URL('../../frontend/applets/chat/chat.css', import.meta.url), 'utf8');
  const blocks = [...css.matchAll(/\.thinking__body\s*\{([^}]*)\}/g)].map((m) => m[1]);
  assert.ok(blocks.length >= 1, 'expected .thinking__body rule in chat.css');
  for (const body of blocks) {
    assert.doesNotMatch(body, /\boverflow-y\s*:\s*(auto|scroll)\b/, '.thinking__body must flow in .chat__messages instead of nesting a vertical scroller');
    assert.doesNotMatch(body, /\bmax-height\s*:/, '.thinking__body must not cap height and clip streaming thinking on iOS');
  }
});

test('createTailFollower ignores horizontal drags, detaches on vertical swipe, and honors upward flick momentum', () => {
  const listeners = new Map();
  const el = {
    scrollHeight: 1000,
    clientHeight: 400,
    scrollTop: 600,
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
  };
  const emit = (type, evt = {}) => listeners.get(type)?.(evt);
  const follower = createTailFollower(el, { momentumGraceMs: 180 });
  follower.forceToBottom();
  assert.equal(follower.following(), true);

  // Horizontal swipe with slight vertical drift must NOT detach.
  emit('touchstart', { touches: [{ clientX: 100, clientY: 200 }] });
  emit('touchmove', { touches: [{ clientX: 160, clientY: 212 }] });
  emit('touchend', { touches: [] });
  assert.equal(follower.following(), true, 'horizontal swipe inside code/table must keep tail-follow active');

  // Predominantly vertical pull-down swipe MUST detach and stay detached after liftoff.
  emit('touchstart', { touches: [{ clientX: 100, clientY: 200 }] });
  emit('touchmove', { touches: [{ clientX: 104, clientY: 220 }] });
  el.scrollTop = 550;
  assert.equal(follower.following(), false);
  emit('touchend', { touches: [] });
  assert.equal(follower.following(), false);

  // Scrolling back to bottom re-engages tail-follow on liftoff.
  emit('touchstart', { touches: [{ clientX: 100, clientY: 200 }] });
  el.scrollTop = 600;
  emit('touchend', { touches: [] });
  assert.equal(follower.following(), true);

  // Re-pin, then simulate short (<8px) upward flick followed by momentum scroll.
  follower.forceToBottom();
  assert.equal(follower.following(), true);
  emit('touchstart', { touches: [{ clientX: 100, clientY: 200 }] });
  emit('touchmove', { touches: [{ clientX: 100, clientY: 204 }] });
  emit('touchend', { touches: [] });
  el.scrollHeight = 1050;
  el.scrollTop = 594; // 6px upward during momentum grace (< default 8px threshold)
  emit('scroll');
  assert.equal(follower.following(), false, 'upward momentum scroll must detach tail-follow');
  follower.pin();
  assert.equal(el.scrollTop, 594, 'pin() must not snap back a user who flicked upward');
  follower.dispose();
  assert.equal(listeners.size, 0);
});

test('throttleToInterval schedules leading-edge paint directly on rAF without setTimeout', () => {
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;
  const origRaf = globalThis.requestAnimationFrame;
  const origCancelRaf = globalThis.cancelAnimationFrame;
  let timeoutCalls = 0;
  let rafCalls = 0;
  const rafQueue = [];
  let painted = 0;
  globalThis.setTimeout = (...args) => { timeoutCalls += 1; return origSetTimeout(...args); };
  globalThis.clearTimeout = (id) => origClearTimeout(id);
  globalThis.requestAnimationFrame = (fn) => { rafCalls += 1; rafQueue.push(fn); return rafQueue.length; };
  globalThis.cancelAnimationFrame = () => {};
  try {
    const paint = throttleToInterval(() => { painted += 1; }, 66);
    paint();
    assert.equal(timeoutCalls, 0, 'leading-edge call must not wait on setTimeout(0)');
    assert.equal(rafCalls, 1, 'leading-edge call must queue requestAnimationFrame directly');
    rafQueue.shift()();
    assert.equal(painted, 1);
    paint.cancel();
  } finally {
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
    globalThis.requestAnimationFrame = origRaf;
    globalThis.cancelAnimationFrame = origCancelRaf;
  }
});

test('v2.0.535: orphan cursor, static Loom streaming edge, and --vvh full-height dialogs', () => {
  const chatCss = readFileSync(new URL('../../frontend/applets/chat/chat.css', import.meta.url), 'utf8');
  assert.match(chatCss, /\.message--streaming\s+\.message-content:not\(:empty\)::after/);
  assert.doesNotMatch(chatCss, /\.message--streaming\s+\.message-content::after/);

  const loomCss = readFileSync(new URL('../../frontend/applets/loom/loom.css', import.meta.url), 'utf8');
  assert.doesNotMatch(loomCss, /loom-edge-pulse/);

  const shellCss = readFileSync(new URL('../../frontend/css/shell.css', import.meta.url), 'utf8');
  const switcherBlock = shellCss.match(/\.switcher-sheet\s*\{[^}]*\}/);
  const drawerBlock = shellCss.match(/dialog\.drawer\s*\{[^}]*\}/);
  assert.ok(switcherBlock && /height:\s*var\(--vvh,\s*100dvh\)/.test(switcherBlock[0]), '.switcher-sheet must use var(--vvh, 100dvh)');
  assert.ok(drawerBlock && /height:\s*var\(--vvh,\s*100dvh\)/.test(drawerBlock[0]), 'dialog.drawer must use var(--vvh, 100dvh)');
  assert.ok(drawerBlock && /max-height:\s*var\(--vvh,\s*100dvh\)/.test(drawerBlock[0]), 'dialog.drawer max-height must use var(--vvh, 100dvh)');

  const appCss = readFileSync(new URL('../../frontend/css/app.css', import.meta.url), 'utf8');
  const pickerBlock = appCss.match(/\.preset-picker-dialog\s*\{[^}]*\}/);
  const sheetBlock = appCss.match(/\.sysprompt-sheet\s*\{[^}]*\}/);
  assert.ok(pickerBlock && /height:\s*var\(--vvh,\s*100dvh\)/.test(pickerBlock[0]), '.preset-picker-dialog must use var(--vvh, 100dvh)');
  assert.ok(pickerBlock && /max-height:\s*var\(--vvh,\s*100dvh\)/.test(pickerBlock[0]), '.preset-picker-dialog max-height must use var(--vvh, 100dvh)');
  assert.ok(sheetBlock && /height:\s*var\(--vvh,\s*100dvh\)/.test(sheetBlock[0]), '.sysprompt-sheet must use var(--vvh, 100dvh)');
  assert.ok(sheetBlock && !/--sheet-vh/.test(sheetBlock[0]), '.sysprompt-sheet must not depend on --sheet-vh');
});

test('v2.0.540: tail-follower pin ignores post-mutation drift and compact .btn--sm beats touch floor', () => {
  const listeners = new Map();
  const el = {
    scrollHeight: 1000,
    clientHeight: 400,
    scrollTop: 600,
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
  };
  const emit = (type, evt = {}) => listeners.get(type)?.(evt);
  const follower = createTailFollower(el);
  follower.pin();
  // Simulate DOM replacement growing scrollHeight > stickSlackPx and clamping scrollTop down.
  el.scrollHeight = 1400;
  el.scrollTop = 520;
  follower.pin();
  assert.equal(el.scrollTop, 1400, 'pin() must still scroll to bottom after post-mutation growth/clamp when not detached');

  // Once user detaches via upward wheel, pin() must refuse to yank scrollTop.
  el.scrollTop = 1000;
  emit('wheel', { deltaY: -120 });
  el.scrollHeight = 1600;
  follower.pin();
  assert.equal(el.scrollTop, 1000, 'pin() must never yank scrollTop while userDetached');
  follower.dispose();

  const primitivesCss = readFileSync(new URL('../../frontend/css/primitives.css', import.meta.url), 'utf8');
  assert.match(primitivesCss, /:is\(\.message__actions[\s\S]*?\.code-block__head\)\s+\.btn--sm\s*\{[^}]*min-height:\s*26px;/);
  assert.doesNotMatch(primitivesCss, /:where\(\.message__actions[\s\S]*?:where\(\.btn--sm\)/);
});

test('form overflow safety, active template preview contrast, and safe variant-only Apply', () => {
  const primitivesCss = readFileSync(new URL('../../frontend/css/primitives.css', import.meta.url), 'utf8');
  const controlBlock = primitivesCss.match(/\.input,\s*select,\s*textarea\s*\{[^}]*\}/);
  assert.ok(controlBlock && /max-width:\s*100%/.test(controlBlock[0]), 'form controls must cap max-width: 100%');
  assert.ok(controlBlock && /min-width:\s*0/.test(controlBlock[0]), 'form controls must set min-width: 0');

  const modelsCss = readFileSync(new URL('../../frontend/applets/models/models.css', import.meta.url), 'utf8');
  assert.match(modelsCss, /\.cfg-tmpl__preview-tabs\s+\.btn\[aria-pressed="true"\],\s*\.cfg-tmpl__source\s+\.btn\[aria-pressed="true"\]\s*\{[^}]*background:\s*var\(--brand-tint\);/);

  const modelConfigJs = readFileSync(new URL('../../frontend/js/model-template-editor.js', import.meta.url), 'utf8');
  assert.match(modelConfigJs, /\[topBar,\s*pickerRow,\s*pickerSummaryEl,\s*statusEl,\s*previewBox,\s*ladderEl\]/);
  assert.match(modelConfigJs, /class:\s*'input cfg-tmpl__picker'/);
  assert.match(modelConfigJs, /className:\s*'cfg-tmpl-sheet'/);
  assert.match(modelConfigJs, /function isTemplateVariant\(src\)[\s\S]*?'heylook variant'[\s\S]*?'bundled variant'/);
  assert.match(modelConfigJs, /const canApply = isTemplateVariant\(src\) && !src\.in_force && src !== applied && !area\.disabled;/);
  assert.match(modelConfigJs, /armedConfirm\(\s*pickerApplyBtn,/);
  assert.match(modelConfigJs, /function paintDiffLines\(/);
  assert.match(modelConfigJs, /fmtDelta\(previewData\.delta_off_tokens,\s*'tok vs vendor'\)\s*\?\?\s*fmtDelta\(previewData\.delta_off_chars,\s*'ch vs vendor'\)/);
  assert.match(modelConfigJs, /payload\.reasoning_effort = previewDepthSel\.value/);

  const chatCss = readFileSync(new URL('../../frontend/applets/chat/chat.css', import.meta.url), 'utf8');
  assert.match(chatCss, /\.chat__status:empty\s*\{\s*display:\s*none;\s*\}/);
  assert.match(chatCss, /\.message-stats__compact\s*\{\s*display:\s*none;\s*\}/);
});

test('body-mounted cfg-tmpl-sheet lives in app.css and Chat/Loom clear carriedBar on replace/no-doc', () => {
  const modelsCss = readFileSync(new URL('../../frontend/applets/models/models.css', import.meta.url), 'utf8');
  const appCss = readFileSync(new URL('../../frontend/css/app.css', import.meta.url), 'utf8');
  const modelConfigJs = readFileSync(new URL('../../frontend/js/model-template-editor.js', import.meta.url), 'utf8');
  const chatJs = readFileSync(new URL('../../frontend/applets/chat/sidebar.js', import.meta.url), 'utf8');
  const loomJs = readFileSync(new URL('../../frontend/applets/loom/index.js', import.meta.url), 'utf8');

  assert.doesNotMatch(modelsCss, /\.cfg-tmpl-sheet\b/);
  assert.match(appCss, /\.cfg-tmpl-sheet\s*\{[\s\S]*?height:\s*var\(--vvh,\s*100dvh\);/);
  assert.match(appCss, /\.cfg-tmpl-sheet__status\s*\{/);
  assert.match(appCss, /\.cfg-tmpl-sheet__input\s*\{[\s\S]*?overflow-anchor:\s*none;/);
  assert.match(modelConfigJs, /className:\s*'cfg-tmpl-sheet',\s*closedby:\s*'closerequest'/);

  const docSettingsJs = readFileSync(new URL('../../frontend/core/ui/document-settings.js', import.meta.url), 'utf8');
  assert.match(docSettingsJs, /bag\.hydrate\(null\);\s*clearCarried\(\);/);
  // Chat delete-last-conversation (no-document state) clears carriedBar via docSettings.
  assert.match(chatJs, /s\.docSettings\.clearNoDocument\(\);/);
  const loomWeavesJs = readFileSync(new URL('../../frontend/applets/loom/weaves-io.js', import.meta.url), 'utf8');
  // New, Open and Import replace the weave through one reset, which clears carriedBar.
  assert.match(loomWeavesJs, /s\.weave = weave;\s*s\.carriedBar\?\.clear\?\.\(\);/);
  assert.equal((loomJs.match(/\bs\.weave = /g) ?? []).length, 1, 'index.js assigns s.weave once, at setup');
  assert.equal((loomWeavesJs.match(/\bs\.weave = /g) ?? []).length, 1);
});
