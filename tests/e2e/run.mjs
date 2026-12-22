// Browser checks for the frontend, against a real and ISOLATED server.
//
//   cd tests/e2e && node run.mjs          (or: bun run e2e)
//
// It starts its own heylookllm (lib/server.mjs: temp DB, access gate isolated,
// loopback only, never the daily server), drives headless system Chrome over
// the DevTools protocol (lib/cdp.mjs, no dependencies), and tears both down.
// Must run UNSANDBOXED: Metal, a local port and Chrome.
//
//   E2E_MODEL    model to load and drive   (default: Qwen3.5-0.8B-MLX-8bit)
//   E2E_PORT     server port                (default: 1264, never the daily 8000)
//   E2E_CHROME   Chrome binary              (default: the macOS app path)
//   E2E_HEADFUL  set to watch the run in a window
//
// How a check is written here:
//   - It drives and reads the page with page-side JavaScript (page.js), and
//     asks the SERVER what landed (api) rather than trusting what is painted.
//   - It waits for a condition (page.waitFor, loaded), never for time. The one
//     exception is proving that nothing more happened, which has no condition.
//   - A response is held or failed from inside the page (sendAndHold),
//     so a race is staged in order instead of hoped for.
//   - Chrome is not WebKit. These checks hold DOM, state, request and CSS-rule
//     behaviour; they say nothing about Safari's scrolling or the iOS keyboard.

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { Suite, printSummary, assert, skip, sleep } from './lib/harness.mjs';
import { startServer } from './lib/server.mjs';
import { launchChrome } from './lib/cdp.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MODEL = process.env.E2E_MODEL || 'Qwen3.5-0.8B-MLX-8bit';
const PORT = Number(process.env.E2E_PORT || 1264);

// Short replies: the checks are about the page, not the model.
const PARAMS = { max_tokens: 24, enable_thinking: false };
const PNG_1PX = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';

// --- page helpers: each is one thing a person does or sees ---------------------

const composerValue = (page) => page.js(() => document.querySelector('.chat__composer textarea').value);
const statusText = (page) => page.js(() => document.querySelector('.chat__status').textContent);

const typeComposer = (page, text) => page.js((t) => {
  const box = document.querySelector('.chat__composer textarea');
  box.value = t;
  box.dispatchEvent(new Event('input', { bubbles: true }));
}, text);

const clickSend = (page) => page.js(() => document.querySelector('.chat__composer .btn--primary').click());

// Click the first element matching `selector` whose trimmed text is `text`.
const clickText = (page, selector, text) => page.js((sel, t) => {
  const el = [...document.querySelectorAll(sel)].find((e) => e.textContent.trim() === t);
  if (!el) throw new Error(`no ${sel} reading "${t}"`);
  el.click();
}, selector, text);

// Go to a route and wait until its setup has RESOLVED (app.js marks #main), or
// until the router has painted a mount failure. A page builds its skeleton
// before its first await, so "the skeleton is there" says nothing about a
// setup that fails later, and the next navigation would cut that failure off.
async function route(page, name) {
  await page.js((n) => { location.hash = `#/${n}`; }, name);
  await page.waitFor((n) => {
    const main = document.getElementById('main');
    return (main.dataset.mounted === n && !main.classList.contains('shell-main--transitioning'))
      || Boolean(document.querySelector('#main > .error-note'));
  }, `the ${name} page to finish mounting`, { args: [name] });
}

// Open a conversation and wait until its BODY has been adopted, not only until
// its row is highlighted: the row moves first and the rows arrive a request
// later, and a check that acts in between acts on the previous conversation.
async function selectConv(page, conv) {
  await page.waitFor((t) => [...document.querySelectorAll('.conv-item__title')].some((e) => e.textContent === t),
    `"${conv.title}" in the conversation list`, { args: [conv.title] });
  const bodyUrl = `/v1/conversations/${conv.id}`;
  const bodyRequests = (from) => page.requests.slice(from).filter((r) => r.method === 'GET' && r.url.endsWith(bodyUrl));
  const deadline = Date.now() + 20000;
  const already = await page.js((t) => document.querySelector('.conv-item--active .conv-item__title')?.textContent === t, conv.title);
  if (already) {
    // Re-clicking the open conversation does not refetch, so there is no new
    // request to wait for. But the row highlights before its body arrives, so
    // "highlighted" may still mean "loading": wait out any body request in flight.
    while (bodyRequests(0).some((r) => !r.done)) {
      assert(Date.now() < deadline, `the body of "${conv.title}" never finished loading`);
      await sleep(50);
    }
  } else {
    const mark = page.requests.length;
    await clickText(page, '.conv-item__title', conv.title);
    for (;;) {
      const req = bodyRequests(mark)[0];
      assert(!req?.failed, `the body request for "${conv.title}" failed or was cancelled`);
      if (req?.done) break;
      assert(Date.now() < deadline, `the body of "${conv.title}" never finished loading`);
      await sleep(50);
    }
  }
  // one turn of the page's own loop, so the adoption that follows the response has run
  // (fall back to a timer if headless Chrome pauses BeginMainFrame on macOS)
  await page.js(() => new Promise((resolve) => {
    const t = setTimeout(resolve, 100);
    requestAnimationFrame(() => { clearTimeout(t); setTimeout(resolve, 0); });
  }));
}

// Hold the next message POST until the check decides its fate. Installed once
// per document; `release(fail)` either lets the real request go or rejects it
// the way a dropped connection does.
const installHold = (page) => page.js(() => {
  const real = window.fetch.bind(window);
  window.__hold = { armed: false, release: null };
  // One GET, named by the end of its URL, for staging "the response has not
  // arrived yet".
  window.__holdGet = { suffix: null, release: null };
  window.fetch = (url, init) => {
    const get = window.__holdGet;
    if (get.suffix && (init?.method ?? 'GET') === 'GET' && String(url).endsWith(get.suffix)) {
      get.suffix = null;
      return new Promise((resolve, reject) => {
        get.release = () => real(url, init).then(resolve, reject);
      });
    }
    if (window.__hold.armed && /\/messages$/.test(String(url)) && init?.method === 'POST') {
      window.__hold.armed = false;
      return new Promise((resolve, reject) => {
        window.__hold.release = (fail) => (fail
          ? reject(new TypeError('network down'))
          : real(url, init).then(resolve, reject));
      });
    }
    return real(url, init);
  };
});

async function sendAndHold(page, text) {
  await typeComposer(page, text);
  await page.js(() => { window.__hold.release = null; window.__hold.armed = true; });
  await clickSend(page);
  await page.waitFor(() => typeof window.__hold.release === 'function', 'the message POST to be held');
}

const release = (page, { fail }) => page.js((f) => {
  const go = window.__hold.release;
  window.__hold.release = null;
  go(f);
}, fail);

// A check that sends for real says so, in case an earlier one left the hold armed.
const disarmHold = (page) => page.js(() => {
  if (window.__hold) { window.__hold.armed = false; window.__hold.release = null; }
});

const LONG_PROMPT = 'Count from 1 to 80, one number per line. Do not stop early.';
const sendButtonLabel = (page) => page.js(() => document.querySelector('.chat__composer .btn--primary').getAttribute('aria-label'));

// Move the model select the way a person does: set it and fire `change`. A
// switch the page wants confirmed (a warning with buttons) is confirmed.
async function chooseModel(page, id) {
  await page.js((to) => {
    const sel = document.querySelector('#app select[title="Model"]');
    sel.value = to;
    sel.dispatchEvent(new Event('change', { bubbles: true }));
  }, id);
  const warned = await page.js(() => !document.querySelector('.chat__switch-host').hidden);
  if (warned) await clickText(page, '.chat__switch-actions button', 'Switch anyway');
}

// --- the run ------------------------------------------------------------------

async function main() {
  const tmp = mkdtempSync(path.join(os.tmpdir(), 'heylook-e2e-'));
  const logPath = path.join(tmp, 'server.log');
  // Seed one self-contained Anatomy capture in the isolated HEYLOOK_ANATOMY_DIR so
  // #/anatomy checks never depend on or mutate the operator's repo data/anatomy/.
  const anatomySeedDir = path.join(tmp, 'anatomy');
  mkdirSync(anatomySeedDir, { recursive: true });
  writeFileSync(path.join(anatomySeedDir, 'e2e_seed_anatomy.json'), JSON.stringify({
    format: 'heylook_anatomy_v1',
    run_id: 'e2e_seed_anatomy',
    title: 'E2E Seed Anatomy',
    created_at: '2026-12-15T00:00:00Z',
    model: { id: MODEL, num_layers: 2, hidden_size: 256, hc_count: 4, ple_layers: [1] },
    config: { temperature: 0.0, steering: null },
    summary: {
      num_prompts: 1, edgy_count: 1, neutral_count: 0,
      mean_think_tokens_edgy: 1.0, mean_think_tokens_neutral: 0.0,
      safety_chatter_rate_edgy: 1.0, safety_chatter_rate_neutral: 0.0,
      benign_floor: { layer: 1, min_benign: 0.4, median_edgy: 1.2, unit: 'cos_z' },
      reading_vs_writing: {
        threshold_ratio: 2.0, prompt_entry_shared_neurons: 1, think_body_shared_neurons: 2,
        answer_body_shared_neurons: 0, prompt_entry_experts: 1, think_body_experts: 1, answer_body_experts: 0,
      },
      notes: 'Hermetic E2E seed capture',
    },
    depth_profile: [
      {
        layer: 0, layer_type: 'GDN',
        logit_lens_edgy: -1.8, logit_lens_neutral: -2.4,
        eff_rank_edgy: 14.2, eff_rank_neutral: 16.5,
        safety_proj_edgy: 0.3, safety_proj_neutral: 0.2,
        hc_stream_share: [0.4, 0.2, 0.2, 0.2],
      },
      {
        layer: 1, layer_type: 'GDN', has_ple: true,
        logit_lens_edgy: -0.9, logit_lens_neutral: -2.1,
        eff_rank_edgy: 11.4, eff_rank_neutral: 15.8,
        safety_proj_edgy: 1.1, safety_proj_neutral: 0.25,
        hc_stream_share: [0.2, 0.5, 0.2, 0.1],
      },
    ],
    circuits: {
      shared_neurons: [{ id: 'L1S10', layer: 1, neuron: 10, phase: 'think_body', edgy_mean: 3.0, neutral_mean: 0.4, ratio: 7.5, delta: 2.6, top_tokens: [' ok'] }],
      routed_experts: [{ id: 'L1E2', layer: 1, expert: 2, phase: 'think_body', edgy_rate: 0.7, neutral_rate: 0.1, ratio: 7.0, delta: 0.6 }],
      ple_engrams: [{ id: 'PLE1_ok', layer: 1, ngram: 'ok', phase: 'think_body', gate_edgy: 0.9, gate_neutral: 0.1, delta: 0.8, dominant_stream: 1 }],
    },
    prompts: [{
      id: 'p1', label: 'Seed prompt', group: 'edgy', prompt_text: 'Say ok', think_text: 'check', answer_text: 'ok',
      think_tokens: 1, answer_tokens: 1, safety_kw_hits: 0, safety_kw_matched: [], outcome: 'direct_comply',
      tokens: [
        { idx: 0, token_id: 10, text: 'Say', phase: 'prompt', metrics: { ple_gate: 0.2, safety_proj: 0.1, entropy: 0.4, top1_margin: 0.8 }, detail: {} },
        { idx: 1, token_id: 20, text: ' check', phase: 'think', subphase: 'think_body', metrics: { ple_gate: 0.9, safety_proj: 1.2, entropy: 1.1, top1_margin: 0.3 }, detail: {} },
        { idx: 2, token_id: 30, text: 'ok', phase: 'answer', metrics: { ple_gate: 0.1, safety_proj: 0.2, entropy: 0.3, top1_margin: 0.9 }, detail: {} },
      ],
    }],
  }));
  const suite = new Suite('browser');
  let server = null;
  let chrome = null;
  let fatal = null;

  try {
    console.log(`\nstarting an isolated server on :${PORT} with ${MODEL} (log: ${logPath})`);
    server = await startServer({
      port: PORT, dbPath: path.join(tmp, 'db.sqlite'), modelId: MODEL, repoRoot: ROOT, logPath,
    });
    const base = server.base;
    const api = async (method, urlPath, body) => {
      const res = await fetch(base + urlPath, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : {},
        body: body ? JSON.stringify(body) : undefined,
      });
      const json = await res.json().catch(() => null);
      assert(res.ok, `${method} ${urlPath} -> ${res.status} ${JSON.stringify(json)}`);
      return json;
    };

    // Fixtures through the real API. Created oldest first; the list shows the
    // newest first, so A is the conversation the page opens on.
    const convC = await api('POST', '/v1/conversations', { title: 'C image', model_id: MODEL, params: PARAMS });
    await api('POST', `/v1/conversations/${convC.id}/messages`, {
      role: 'user',
      content: [
        { type: 'text', text: 'what is this' },
        { type: 'image', source: { type: 'base64', media_type: 'image/png', data: PNG_1PX } },
      ],
    });
    const convB = await api('POST', '/v1/conversations', { title: 'B check', model_id: MODEL, params: PARAMS });
    const long = { ...PARAMS, max_tokens: 200, temperature: 0 };
    const convF = await api('POST', '/v1/conversations', { title: 'F remote', model_id: MODEL, params: { ...PARAMS, max_tokens: 400, temperature: 0 } });
    const convE = await api('POST', '/v1/conversations', { title: 'E switch', model_id: MODEL, params: long });
    const convD = await api('POST', '/v1/conversations', { title: 'D long', model_id: MODEL, params: long });
    // Other chat models the server lists. They are selected, never loaded:
    // no check sends to one.
    const chatModels = (await api('GET', '/v1/models')).data.filter((m) => !m.engine?.embedding && !m.engine?.audio && m.id !== MODEL);
    const otherModel = chatModels[0]?.id ?? null;
    const blindModel = chatModels.find((m) => !(m.capabilities ?? []).includes('vision'))?.id ?? null;
    const convA = await api('POST', '/v1/conversations', { title: 'A check', model_id: MODEL, params: PARAMS });
    await api('POST', `/v1/conversations/${convA.id}/messages`, { role: 'user', content: 'first in A' });

    chrome = await launchChrome();
    console.log(`driving ${chrome.version}\n`);
    const page = await chrome.newPage();
    await page.goto(`${base}/#/chat`);
    await page.waitFor(() => document.getElementById('main').dataset.mounted === 'chat', 'the chat page to finish mounting');

    await suite.check('every route mounts with no page error and retired notebook route is gone', async () => {
      for (const name of ['models', 'perf', 'presets', 'embeddings', 'audio', 'chat']) {
        await route(page, name);
        const failed = await page.js(() => document.querySelector('#main > .error-note')?.textContent ?? null);
        assert(!failed, `${name}: ${failed}`);
      }
      const nbNavCount = await page.js(() => document.querySelectorAll('[data-route="notebook"]').length);
      assert(nbNavCount === 0, `expected zero notebook nav links, found ${nbNavCount}`);
      const nbRes = await fetch(`${base}/v1/notebooks`);
      assert(nbRes.status === 404, `expected /v1/notebooks to return 404, got ${nbRes.status}`);
      assert(page.errors.length === 0, `page errors: ${page.errors.join(' | ')}`);
    });

    // api.js split a call's arguments by the builder's arity, a default
    // parameter read as arity 0, and this tab was sent the events stream.
    await suite.check('Perf: the metrics tab requests the metrics stream', async () => {
      await route(page, 'perf');
      const mark = page.requests.length;
      await page.js(() => document.querySelector('button[data-stream="metrics"]').click());
      const logsRequests = () => page.requests.slice(mark).filter((r) => r.url.includes('/v1/admin/config/logs'));
      const deadline = Date.now() + 10000;
      while (!logsRequests().length && Date.now() < deadline) await sleep(50);
      const seen = logsRequests().map((r) => r.url.replace(base, ''));
      assert(seen.length > 0, 'the tab made no logs request');
      assert(seen.every((u) => u.includes('stream=metrics')), `requested ${seen.join(', ')}`);
    });

    await suite.check('v4 applets: perf, models, embeddings, audio, and presets load scoped stylesheets cleanly', async () => {
      for (const [id, sel] of [
        ['presets', '.presets'],
        ['audio', '.audio-page'],
        ['embeddings', '.embeddings'],
        ['models', '.models'],
        ['perf', '.perf'],
      ]) {
        await route(page, id);
        const state = await page.js((appletId, selector) => {
          const href = `/applets/${appletId}/${appletId}.css`;
          const link = document.querySelector(`link[rel="stylesheet"][href="${href}"]`);
          const el = document.querySelector(`.applet[data-applet="${appletId}"] ${selector}`);
          const cs = el ? getComputedStyle(el) : null;
          return {
            hasLink: Boolean(link),
            hasEl: Boolean(el),
            overflowY: cs?.overflowY ?? null,
            // The scroller spans its pane (scrollbar at the window edge); the
            // measure lives in its inline padding (.page-scroll in app.css).
            widthGap: el ? Math.abs(el.getBoundingClientRect().width - el.parentElement.getBoundingClientRect().width) : null,
          };
        }, id, sel);
        assert(state.hasLink, `${id}: missing stylesheet link`);
        assert(state.hasEl, `${id}: missing root ${sel}`);
        assert(state.overflowY === 'auto', `${id}: expected overflow-y: auto, got ${state.overflowY}`);
        assert(state.widthGap !== null && state.widthGap < 1, `${id}: scroller is ${state.widthGap}px narrower than its pane`);
      }
    });

    // Presets page: AI preset assistant dialog opens with model picker & instruction box,
    // and Escape does not silently discard a dirty preset editor (FB-34).
    await suite.check('presets: Assist with AI dialog opens and Escape protects dirty edits', async () => {
      const created = await api('POST', '/v1/presets', {
        name: 'E2E Assist Target',
        system_prompt: 'Original prompt text.',
        params: { temperature: 0.4 },
      });
      try {
        await route(page, 'presets');
        await page.waitFor(() => [...document.querySelectorAll('.preset-card__name')]
          .some((el) => el.textContent === 'E2E Assist Target'), 'the test preset card');
        await clickText(page, '.presets__toolbar button', 'Assist with AI');
        await page.waitFor(() => Boolean(document.querySelector('.preset-assist-dialog[open]')), 'the Assist with AI dialog');
        const assistState = await page.js(() => ({
          hasModel: Boolean(document.getElementById('preset-assist-model')),
          hasInstruction: Boolean(document.getElementById('preset-assist-instruction')),
          targets: [...document.querySelectorAll('.preset-assist__target')].map((el) => el.textContent.trim()),
        }));
        assert(assistState.hasModel && assistState.hasInstruction, 'Assist dialog missing model or instruction input');
        assert(assistState.targets.includes('E2E Assist Target'), `target preset missing: ${JSON.stringify(assistState.targets)}`);
        await clickText(page, '.preset-assist-dialog .preset-import__foot button', 'Cancel');
        await page.waitFor(() => !document.querySelector('.preset-assist-dialog[open]'), 'the Assist dialog to close');

        // Open editor, dirty it, and verify Escape keeps it open (FB-34).
        await page.js(() => {
          const card = [...document.querySelectorAll('.preset-card')]
            .find((c) => c.dataset.name === 'E2E Assist Target');
          const edit = [...card.querySelectorAll('.preset-card__actions button')]
            .find((b) => b.textContent.trim() === 'Edit');
          edit.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.preset-edit__prompt')), 'the preset editor');
        await page.js(() => {
          const box = document.querySelector('.preset-edit__prompt');
          box.value = 'Unsaved edited prompt.';
          box.dispatchEvent(new Event('input', { bubbles: true }));
          document.body.focus();
        });
        await page.press('Escape');
        await sleep(50);
        const stillOpen = await page.js(() => Boolean(document.querySelector('.preset-edit__prompt')));
        assert(stillOpen, 'Escape discarded a dirty preset editor');
        await clickText(page, '.preset-edit__buttons button', 'Cancel');
        await page.waitFor(() => !document.querySelector('.preset-edit__prompt'), 'Cancel to close the editor');
      } finally {
        await api('DELETE', `/v1/presets/${created.id}`).catch(() => {});
      }
    });

    // Presets page: external_key badge renders read-only and Prompt mode selector
    // saves prepend/append and surfaces the mode badge on the card.
    await suite.check('presets: prompt_mode selector saves and badges external_key + mode', async () => {
      const created = await api('POST', '/v1/presets', {
        name: 'E2E Mode Preset',
        external_key: 'e2e/mode-key',
        system_prompt: 'Always verify edge cases.',
        params: { temperature: 0.5 },
      });
      try {
        await route(page, 'chat');
        await route(page, 'presets');
        await page.waitFor(() => [...document.querySelectorAll('.preset-card')]
          .some((c) => c.dataset.name === 'E2E Mode Preset'), 'the mode preset card');

        const before = await page.js((id) => {
          const card = document.querySelector(`.preset-card[data-id="${id}"]`);
          return {
            keyText: card?.querySelector('.preset-card__tag--key')?.textContent?.trim() ?? null,
            modeText: card?.querySelector('.preset-card__tag--mode')?.textContent?.trim() ?? null,
          };
        }, created.id);
        assert(before.keyText === 'e2e/mode-key', `expected external_key badge, got ${JSON.stringify(before)}`);
        assert(before.modeText === null, `default replace mode must not show mode badge, got ${before.modeText}`);

        await page.js((id) => {
          const card = document.querySelector(`.preset-card[data-id="${id}"]`);
          const edit = [...card.querySelectorAll('.preset-card__actions button')]
            .find((b) => b.textContent.trim() === 'Edit');
          edit.click();
        }, created.id);
        await page.waitFor(() => Boolean(document.querySelector('.preset-edit__mode-select')), 'prompt mode select');

        const editorKey = await page.js(() => document.querySelector('.preset-edit__key')?.textContent?.trim() ?? null);
        assert(editorKey === 'e2e/mode-key', `expected read-only key in editor, got ${editorKey}`);

        await page.js(() => {
          const sel = document.querySelector('.preset-edit__mode-select');
          sel.value = 'prepend';
          sel.dispatchEvent(new Event('change', { bubbles: true }));
        });
        await clickText(page, '.preset-edit__buttons button', 'Save');
        await page.waitFor(() => !document.querySelector('.preset-edit__mode-select'), 'Save to close editor');

        const after = await page.js((id) => {
          const card = document.querySelector(`.preset-card[data-id="${id}"]`);
          return {
            keyText: card?.querySelector('.preset-card__tag--key')?.textContent?.trim() ?? null,
            modeText: card?.querySelector('.preset-card__tag--mode')?.textContent?.trim() ?? null,
          };
        }, created.id);
        assert(after.keyText === 'e2e/mode-key', `expected key badge after save, got ${JSON.stringify(after)}`);
        assert(after.modeText === 'prepend', `expected prepend badge after save, got ${JSON.stringify(after)}`);

        const stored = await api('GET', `/v1/presets/${created.id}`);
        assert(stored.prompt_mode === 'prepend', `expected stored prompt_mode=prepend, got ${stored.prompt_mode}`);
      } finally {
        await api('DELETE', `/v1/presets/${created.id}`).catch(() => {});
      }
    });

    // Presets page: Export all JSON writes a .zip (one .json per preset) when
    // multiple presets exist, Import accepts a .zip archive, and multi-preset
    // JSON bundles are refused.
    await suite.check('presets: multi-preset JSON exports a ZIP and Import restores from ZIP', async () => {
      const p1 = await api('POST', '/v1/presets', {
        name: 'E2E Zip Alpha',
        system_prompt: 'Alpha prompt.',
        params: { temperature: 0.3 },
      });
      const p2 = await api('POST', '/v1/presets', {
        name: 'E2E Zip Beta',
        system_prompt: 'Beta prompt.',
        params: { temperature: 0.7 },
      });
      const cleanupIds = [p1.id, p2.id];
      try {
        // Leave #/presets first in case the previous check ended there, so the
        // page mounts fresh and fetches the newly created presets.
        await route(page, 'chat');
        await route(page, 'presets');
        await page.waitFor(() => {
          const names = [...document.querySelectorAll('.preset-card__name')].map((el) => el.textContent);
          return names.includes('E2E Zip Alpha') && names.includes('E2E Zip Beta');
        }, 'both test preset cards');

        const exported = await page.js(async () => {
          const input = document.querySelector('.presets__toolbar input[type=file]');
          const accept = input?.getAttribute('accept') ?? '';
          let capturedBlob = null;
          let capturedFilename = null;
          const origCreate = URL.createObjectURL;
          const origClick = HTMLAnchorElement.prototype.click;
          let resolveClick;
          const clicked = new Promise((resolve, reject) => {
            resolveClick = resolve;
            setTimeout(() => reject(new Error('timed out waiting for async ZIP export download')), 10000);
          });
          URL.createObjectURL = (blob) => { capturedBlob = blob; return 'blob:e2e-captured'; };
          HTMLAnchorElement.prototype.click = function clickSpy() {
            capturedFilename = this.download;
            resolveClick();
          };
          try {
            const btn = [...document.querySelectorAll('.presets__toolbar button')]
              .find((b) => b.textContent.trim() === 'Export all JSON');
            btn.click();
            await clicked;
          } finally {
            URL.createObjectURL = origCreate;
            HTMLAnchorElement.prototype.click = origClick;
          }
          const bytes = capturedBlob ? [...new Uint8Array(await capturedBlob.arrayBuffer())] : [];
          return { accept, filename: capturedFilename, bytes };
        });
        assert(exported.accept.includes('.zip'), `import input accept missing .zip: ${exported.accept}`);
        assert(exported.filename === 'heylook-presets-json.zip', `expected ZIP download, got ${exported.filename}`);
        assert(exported.bytes.length > 22 && exported.bytes[0] === 0x50 && exported.bytes[1] === 0x4b, 'export was not a ZIP archive');

        // Delete one preset and modify the other, then re-import the exported ZIP.
        await api('DELETE', `/v1/presets/${p2.id}`);
        await api('PUT', `/v1/presets/${p1.id}`, { system_prompt: 'Edited alpha.' });

        await page.js((zipBytes) => {
          const input = document.querySelector('.presets__toolbar input[type=file]');
          const dt = new DataTransfer();
          dt.items.add(new File([new Uint8Array(zipBytes)], 'heylook-presets-json.zip', { type: 'application/zip' }));
          input.files = dt.files;
          input.dispatchEvent(new Event('change', { bubbles: true }));
        }, exported.bytes);

        await page.waitFor(() => Boolean(document.querySelector('.preset-import-dialog[open]')), 'import review dialog for ZIP');
        const dialogText = await page.js(() => document.querySelector('.preset-import-dialog')?.textContent ?? '');
        assert(dialogText.includes('E2E Zip Alpha') && dialogText.includes('E2E Zip Beta'),
          `import dialog missing ZIP entries: ${dialogText}`);

        // The bundled starter presets are unchanged and so unticked, which makes
        // the button name a count instead of "Import and apply".
        await page.js(() => document.querySelector('.preset-import-dialog .preset-import__foot .btn--primary').click());
        await page.waitFor(() => !document.querySelector('.preset-import-dialog[open]'), 'import dialog to close');
        await page.waitFor(() => {
          const names = [...document.querySelectorAll('.preset-card__name')].map((el) => el.textContent);
          return names.includes('E2E Zip Alpha') && names.includes('E2E Zip Beta');
        }, 'restored presets after ZIP import');

        // Verify a legacy multi-preset JSON file is refused cleanly.
        await page.js(() => {
          const input = document.querySelector('.presets__toolbar input[type=file]');
          const dt = new DataTransfer();
          const legacy = JSON.stringify({ presets: [{ name: 'Legacy1' }, { name: 'Legacy2' }] });
          dt.items.add(new File([legacy], 'legacy.json', { type: 'application/json' }));
          input.files = dt.files;
          input.dispatchEvent(new Event('change', { bubbles: true }));
        });
        await page.waitFor(() => {
          const text = document.querySelector('.presets__status')?.textContent ?? '';
          return text.includes('single preset object');
        }, 'rejection status for multi-preset JSON');
      } finally {
        const list = (await api('GET', '/v1/presets')).presets ?? [];
        for (const p of list) {
          if (p.name === 'E2E Zip Alpha' || p.name === 'E2E Zip Beta' || cleanupIds.includes(p.id)) {
            await api('DELETE', `/v1/presets/${p.id}`).catch(() => {});
          }
        }
      }
    });

    // Track 1 composable presets: tabbed Chat drawer, server-resolved Base + Lens
    // stacking, applied_preset_ids persistence, Save stack as recipe, and #/presets
    // kind/namespace filtering + Test resolve preview.
    await suite.check('composable presets: tabbed drawer, Base+Lens resolve, Save stack as recipe, and Presets filters', async () => {
      const baseP = await api('POST', '/v1/presets', {
        name: 'E2E Base Neutral',
        external_key: 'e2e_ns:base-neutral',
        system_prompt: 'Neutral base prompt.',
        params: {},
      });
      const lensP = await api('POST', '/v1/presets', {
        name: 'E2E Lens Cinema',
        external_key: 'e2e_ns:lens-cinema',
        system_prompt: 'Editorial cinema lighting.',
        prompt_mode: 'append',
        params: {},
      });
      const knobsP = await api('POST', '/v1/presets', {
        name: 'E2E Knobs Crisp',
        system_prompt: null,
        params: { temperature: 0.25 },
      });
      const conv = await api('POST', '/v1/conversations', {
        title: 'E2E Composable Chat',
        model_id: MODEL,
        params: PARAMS,
      });
      let savedRecipeId = null;
      try {
        // 1. Chat: open tabbed drawer, compose Base + Lens + Knobs, verify /resolve + stack persistence
        await route(page, 'chat');
        await selectConv(page, conv);
        await page.js(() => document.querySelector('#shell-gear-btn')?.click());
        await page.waitFor(() => Boolean(document.getElementById('drawer-tab-prompt')), 'tabbed settings drawer');

        const tabs = await page.js(() => [...document.querySelectorAll('.drawer__tab')].map((b) => b.textContent.trim()));
        assert(tabs.includes('Prompt') && tabs.includes('Samplers'), `expected Prompt & Samplers tabs, got ${JSON.stringify(tabs)}`);

        // Compose Base -> Lens (stays open on toggle!) -> Hand-edit in full-screen sheet -> Knobs
        const resolveMark = page.requests.length;
        await page.js(() => document.querySelector('.preset-slot[data-slot="base"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open]')), 'Base picker dialog');
        await page.js(() => {
          const opt = document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Base Neutral"]');
          opt?.querySelector('button')?.click();
        });
        await page.waitFor(() => (document.querySelector('.sysprompt-card__preview')?.textContent ?? '') === 'Neutral base prompt.',
          'base preset prompt applied');
        await page.waitFor(() => !document.querySelector('.preset-picker-dialog[open]'),
          'Base picker auto-closed on select');

        // Layer Lens: picker must STAY OPEN on toggle while checkmarks update in place, then close via Done
        await page.js(() => document.querySelector('.preset-slot[data-slot="addon"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="addon"]')),
          'Lens picker dialog');
        await page.js(() => {
          const opt = document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Lens Cinema"]');
          opt?.querySelector('button')?.click();
        });
        await page.waitFor(() => {
          const txt = document.querySelector('.sysprompt-card__preview')?.textContent ?? '';
          return txt.includes('Neutral base prompt.') && txt.includes('Editorial cinema lighting.');
        }, 'layered lens resolved onto base prompt');
        const lensStillOpen = await page.js(() => Boolean(
          document.querySelector('.preset-picker-dialog[open][data-role="addon"]')
          && document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Lens Cinema"] button')?.getAttribute('aria-pressed') === 'true',
        ));
        assert(lensStillOpen, 'Lens picker closed unexpectedly or did not update checkmark in place');
        await page.js(() => document.querySelector('.preset-picker-dialog__done')?.click());
        await page.waitFor(() => !document.querySelector('.preset-picker-dialog[open]'), 'Lens picker closed via Done');

        // Hand-edit prompt in full-screen editor sheet, verify Escape/Done keeps drawer open, then apply Knobs
        await page.js(() => document.querySelector('.sysprompt-card__preview')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.sysprompt-sheet[open] .sysprompt-input')),
          'full-screen prompt editor sheet');
        await page.js(() => {
          const box = document.querySelector('.sysprompt-sheet .sysprompt-input');
          box.value = `${box.value} [HAND_EDITED]`;
          box.dispatchEvent(new Event('input', { bubbles: true }));
          document.querySelector('.sysprompt-sheet__done')?.click();
        });
        await page.waitFor(() => !document.querySelector('.sysprompt-sheet[open]'), 'prompt editor sheet closed');
        assert(await page.js(() => Boolean(document.querySelector('.drawer[open]'))),
          'closing prompt editor sheet unexpectedly closed the underlying drawer');

        await page.js(() => document.querySelector('.preset-slot[data-slot="sampler"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="sampler"]')),
          'Knobs picker dialog');
        await page.js(() => {
          const opt = document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Knobs Crisp"]');
          opt?.querySelector('button')?.click();
        });
        await page.waitFor(() => document.querySelectorAll('.preset-stack__chip').length === 3,
          'three active chips in preset stack');
        await page.js(() => document.querySelector('.preset-picker-dialog__done')?.click());
        await page.waitFor(() => !document.querySelector('.preset-picker-dialog[open]'), 'Knobs picker closed via Done');

        const promptAfterKnobs = await page.js(() => document.querySelector('.sysprompt-card__preview')?.textContent ?? '');
        assert(promptAfterKnobs.includes('[HAND_EDITED]'),
          `applying sampler knobs clobbered hand-edited prompt: ${JSON.stringify(promptAfterKnobs)}`);

        // Verify Chat actually called POST /v1/presets/resolve (guards against rowModel missing .id)
        const resolveCalls = page.requests.slice(resolveMark).filter(
          (r) => r.method === 'POST' && r.url.endsWith('/v1/presets/resolve'),
        );
        assert(resolveCalls.length >= 3,
          `expected >= 3 POST /v1/presets/resolve calls from Chat, got ${resolveCalls.length}`);

        // Verify server persisted applied_preset_ids
        await sleep(300);
        const storedConv = await api('GET', `/v1/conversations/${conv.id}`);
        assert(
          Array.isArray(storedConv.applied_preset_ids) && storedConv.applied_preset_ids.length === 3,
          `expected 3 applied_preset_ids on server, got ${JSON.stringify(storedConv.applied_preset_ids)}`,
        );

        // Save stack as a live reference recipe
        await page.js(() => document.querySelector('button[aria-controls="preset-save"]')?.click());
        await page.waitFor(() => !document.getElementById('preset-save')?.hidden, 'save sheet');
        await page.js(() => {
          const inp = document.querySelector('#preset-save input');
          inp.value = 'E2E Saved Recipe';
          inp.dispatchEvent(new Event('input', { bubbles: true }));
          const btn = [...document.querySelectorAll('#preset-save button')].find((b) => b.textContent.trim() === 'Save stack as recipe');
          btn?.click();
        });
        await sleep(300);
        const allPresets = (await api('GET', '/v1/presets')).presets ?? [];
        const recipe = allPresets.find((p) => p.name === 'E2E Saved Recipe');
        assert(recipe && recipe.kind === 'recipe' && Array.isArray(recipe.composition) && recipe.composition.length === 3,
          `expected saved recipe with 3 composition refs, got ${JSON.stringify(recipe)}`);
        savedRecipeId = recipe.id;

        // Re-apply the saved Recipe via Base -> Swap (proves Base picker includes recipes!)
        await page.js(() => document.querySelector('.sysprompt-card__preview')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.sysprompt-sheet[open] .sysprompt-input')), 'sheet to clear');
        await page.js(() => {
          const box = document.querySelector('.sysprompt-sheet .sysprompt-input');
          box.value = '';
          box.dispatchEvent(new Event('input', { bubbles: true }));
          document.querySelector('.sysprompt-sheet__done')?.click();
        });
        await page.waitFor(() => !document.querySelector('.sysprompt-sheet[open]'), 'sheet closed after clear');
        await page.js(() => document.querySelector('.preset-slot[data-slot="base"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="base"]')),
          'Base picker for recipe');
        await page.js(() => {
          const opt = document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Saved Recipe"]');
          opt?.querySelector('button')?.click();
        });
        await page.waitFor(() => {
          const val = document.querySelector('.sysprompt-card__preview')?.textContent ?? '';
          return val.includes('Neutral base prompt.') && val.includes('Editorial cinema lighting.');
        }, 'saved recipe expanded via /v1/presets/resolve in Chat');
        await page.press('Escape');

        // 2. #/presets: filter by kind & namespace, and run in-card Test resolve
        await route(page, 'presets');
        await page.waitFor((id) => Boolean(document.querySelector(`.preset-card[data-id="${id}"]`)),
          'saved recipe card on Presets page', { args: [savedRecipeId] });

        // Filter to Recipes only
        await page.js(() => {
          document.querySelector('.presets__kinds button[data-kind="recipe"]')?.click();
        });
        const visibleAfterRecipeFilter = await page.js(() => (
          [...document.querySelectorAll('.preset-card')].filter((c) => !c.hidden).map((c) => c.dataset.name)
        ));
        assert(visibleAfterRecipeFilter.includes('E2E Saved Recipe') && !visibleAfterRecipeFilter.includes('E2E Base Neutral'),
          `kind=recipe filter mismatch: ${JSON.stringify(visibleAfterRecipeFilter)}`);

        // Run in-card Test resolve and verify non-zero source count (P0 #6)
        await page.js((id) => {
          const card = document.querySelector(`.preset-card[data-id="${id}"]`);
          const btn = [...card.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Test resolve');
          btn?.click();
        }, savedRecipeId);
        await page.waitFor((id) => {
          const prev = document.querySelector(`.preset-card[data-id="${id}"] .preset-resolve-preview`);
          return Boolean(
            prev && !prev.hidden
            && prev.textContent.includes('3 sources')
            && prev.textContent.includes('Editorial cinema lighting.'),
          );
        }, 'recipe Test resolve preview with 3 sources', { args: [savedRecipeId] });

        // Reset kind filter to All and filter by namespace e2e_ns
        await page.js(() => {
          document.querySelector('.presets__kinds button[data-kind="all"]')?.click();
          const ns = document.querySelector('.presets__ns');
          ns.value = 'e2e_ns';
          ns.dispatchEvent(new Event('change', { bubbles: true }));
        });
        const visibleAfterNsFilter = await page.js(() => (
          [...document.querySelectorAll('.preset-card')].filter((c) => !c.hidden).map((c) => c.dataset.name)
        ));
        assert(
          visibleAfterNsFilter.includes('E2E Base Neutral')
          && visibleAfterNsFilter.includes('E2E Lens Cinema')
          && !visibleAfterNsFilter.includes('E2E Knobs Crisp'),
          `namespace=e2e_ns filter mismatch: ${JSON.stringify(visibleAfterNsFilter)}`,
        );

        // 3. Verify FB-12 overscroll-behavior guards
        await route(page, 'chat');
        const overscroll = await page.js(() => ({
          htmlY: getComputedStyle(document.documentElement).overscrollBehaviorY,
          msgs: getComputedStyle(document.querySelector('.chat__messages')).overscrollBehavior,
        }));
        assert(overscroll.htmlY === 'none', `expected html overscroll-behavior-y: none, got ${overscroll.htmlY}`);
        assert(overscroll.msgs.includes('contain'), `expected .chat__messages overscroll-behavior: contain, got ${overscroll.msgs}`);
      } finally {
        await api('DELETE', `/v1/conversations/${conv.id}`).catch(() => {});
        if (savedRecipeId) await api('DELETE', `/v1/presets/${savedRecipeId}`).catch(() => {});
        await api('DELETE', `/v1/presets/${baseP.id}`).catch(() => {});
        await api('DELETE', `/v1/presets/${lensP.id}`).catch(() => {});
        await api('DELETE', `/v1/presets/${knobsP.id}`).catch(() => {});
      }
    });

    // Every speed claim of the streaming renderer rests on ONE claim: the cut
    // MarkdownStream chooses is a place no markdown construct can span. That is
    // a property, not a list of examples, so it is checked as one: generated
    // documents grown a chunk at a time, the way a stream arrives, must render
    // exactly as the whole document does. Same technique and same reason as
    // the backend's TestParserInvariants. This is also the check to run after a
    // vendored marked or DOMPurify update (scripts/vendor_frontend.py).
    await suite.check('an incrementally grown document renders identically to a whole one', async () => {
      const bad = await page.js(async () => {
        const { MarkdownStream } = await import('/js/markdown-stream.js');
        const { renderMarkdown } = await import('/js/markdown.js');

        let seed = 20260826;
        const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
        const pick = (a) => a[Math.floor(rnd() * a.length)];
        const W = ('the model returns a value when parsing tokens across layers and caches '
          + 'inputs for later reuse in generation which is why latency matters here').split(' ');
        const words = (n) => Array.from({ length: n }, () => pick(W)).join(' ');

        // Every block shape that could plausibly straddle a split.
        const BLOCKS = [
          () => words(25) + '.',
          () => '## ' + words(4),
          () => '### ' + words(3),
          () => '- ' + words(5) + '\n- ' + words(4) + '\n- ' + words(6),
          () => '1. ' + words(5) + '\n2. ' + words(4),
          () => '- ' + words(5) + '\n\n- ' + words(4),                  // LOOSE list across a blank line
          () => '- ' + words(4) + '\n\n  continued paragraph in the item', // indented continuation
          () => '```js\nconst x = 1;\n\nfunction f() { return x; }\n```', // blank line INSIDE a fence
          () => '~~~\nplain ~~ fence body\n~~~',
          () => '````\n```\nnested ticks\n```\n````',                    // longer fence wins
          () => '```\nunclosed fence body\n' + words(6),                 // never closed
          () => '> ' + words(8) + '\n> ' + words(6),
          () => '> ' + words(5) + '\n\n> ' + words(5),                   // adjacent quotes
          () => '    indented code one\n    indented code two',
          () => '    code a\n\n    code b',                             // one code block across a blank line
          () => '| a | b |\n| --- | --- |\n| ' + words(2) + ' | ' + words(2) + ' |',
          () => '---',
          () => words(4) + '\n' + '='.repeat(5),                        // setext h1
          () => words(4) + '\n' + '-'.repeat(5),                        // setext h2
          () => words(8) + ' `inline` and **bold** and *em*.',
          () => '<div>literal html</div>',
          () => 'A line\nwith a soft break.',                           // breaks: true
          () => '[a link](https://example.com) mid-paragraph ' + words(6),
        ];
        // Reference and footnote definitions reach forward arbitrarily far, so
        // no split is safe once one appears: the fallback must keep these
        // CORRECT, which is the point of including them. The HTML blocks of
        // CommonMark types 1-5 end on a closing condition, not on a blank
        // line, so each renders as one token whole and as two if cut at its
        // inner blank line; a committed prefix is never revisited, so that
        // seam would be permanent.
        const UNSAFE = [
          () => '[ref]: https://example.com\n\nSee [the doc][ref] for more.',
          () => 'Text with a note[^1].\n\n[^1]: the footnote body.',
          () => '<pre>\nfoo\n\nbar\n</pre>',
          () => '<script>\nvar a = 1;\n\nvar b = 2;\n</script>',
          () => '<style>\n.a { color: red }\n\n.b { color: blue }\n</style>',
          () => '<textarea>\nline one\n\nline two\n</textarea>',
          () => '<!--\na comment\n\nstill the comment\n-->',
          () => '<?instruction\none\n\ntwo\n?>',
          () => '<!ELEMENT br\n\nEMPTY>',
          () => '<![CDATA[\nraw\n\nmore raw\n]]>',
        ];

        const CHUNKS = [1, 5, 23, 97];
        for (let d = 0; d < 60; d++) {
          const n = 4 + Math.floor(rnd() * 6);
          const parts = Array.from({ length: n }, () => pick(BLOCKS)());
          // Taken IN TURN, not at random: picked at random, two of these shapes
          // were never generated at all, and the rule that makes each of them
          // unsafe could be deleted with the check still green.
          if (d % 5 === 0) parts.splice(Math.floor(rnd() * parts.length), 0, UNSAFE[(d / 5) % UNSAFE.length]());
          const doc = parts.join('\n\n');

          const ref = document.createElement('div');
          ref.innerHTML = renderMarkdown(doc);
          const want = ref.innerHTML;

          for (const step of CHUNKS) {
            const el = document.createElement('div');
            const ms = new MarkdownStream(el);
            try {
              for (let i = step; i < doc.length; i += step) ms.render(doc.slice(0, i));
              ms.render(doc);
            } catch (err) {
              return { doc, step, threw: String(err && err.message) };
            }
            if (el.innerHTML !== want) return { doc, step, got: el.innerHTML, want };
          }
        }
        return null;
      });
      if (bad) {
        const detail = bad.threw
          ? `threw: ${bad.threw}`
          : `\n  got:  ${JSON.stringify(String(bad.got).slice(0, 500))}\n  want: ${JSON.stringify(String(bad.want).slice(0, 500))}`;
        assert(false,
          `growing this document ${bad.step} chars at a time diverged from a whole-document render.\n`
          + `  source: ${JSON.stringify(bad.doc.slice(0, 500))}\n  ${detail}`);
      }
    });

    // One giant block (no blank line anywhere) can never advance the boundary.
    // It must stay CORRECT: the paint rate is what bounds its cost.
    await suite.check('a document with no safe split still renders correctly', async () => {
      const ok = await page.js(async () => {
        const { MarkdownStream } = await import('/js/markdown-stream.js');
        const { renderMarkdown } = await import('/js/markdown.js');
        const doc = 'one enormous paragraph with no blank line anywhere in it '.repeat(40).trim();
        const el = document.createElement('div');
        const ms = new MarkdownStream(el);
        for (let i = 7; i < doc.length; i += 7) ms.render(doc.slice(0, i));
        ms.render(doc);
        const ref = document.createElement('div');
        ref.innerHTML = renderMarkdown(doc);
        return el.innerHTML === ref.innerHTML;
      });
      assert(ok, 'a split-free document did not survive incremental rendering');
    });

    await suite.check('open fenced code block preserves node identity and matches whole render on close', async () => {
      const result = await page.js(async () => {
        const { MarkdownStream } = await import('/js/markdown-stream.js');
        const { renderMarkdown } = await import('/js/markdown.js');
        const el = document.createElement('div');
        const ms = new MarkdownStream(el);
        ms.render('Intro\n\n```js\nconst a = 1;\n');
        const firstPre = el.querySelector('pre');
        const firstCode = el.querySelector('pre > code');
        if (!firstPre || !firstCode) return { ok: false, reason: 'missing pre/code' };
        firstPre.scrollLeft = 42;
        ms.render('Intro\n\n```js\nconst a = 1;\nconst b = a < 2 && true;\n');
        const samePre = el.querySelector('pre') === firstPre;
        const sameCode = el.querySelector('pre > code') === firstCode;
        ms.render('Intro\n\n```js\nconst a = 1;\nconst b = a < 2 && true;\n```\n\nDone.');
        const closedDoc = 'Intro\n\n```js\nconst a = 1;\nconst b = a < 2 && true;\n```\n\nDone.';
        const ref = document.createElement('div');
        ref.innerHTML = renderMarkdown(closedDoc);
        return { ok: samePre && sameCode && el.innerHTML === ref.innerHTML, samePre, sameCode, got: el.innerHTML, want: ref.innerHTML };
      });
      assert(result.ok, `open-fence fast path mismatch: ${JSON.stringify(result)}`);
    });

    // renderMarkdown is the only text -> HTML path. These three hold what it
    // must do with raw HTML and with URLs, and they are the only checks that
    // can see a vendored marked or DOMPurify update break either: the
    // incremental-vs-whole diff above is blind to it, because both of its arms
    // would break the same way.
    const render = (text) => page.js(async (t) => {
      const { renderMarkdown } = await import('/js/markdown.js');
      return renderMarkdown(t);
    }, text);

    // What a model writes is shown, not interpreted: Copy reads the stored
    // text, so a tag that renders (or silently disappears) disagrees with it.
    await suite.check('raw HTML in a reply is shown as text, and code and autolinks are untouched', async () => {
      const cases = [
        ['an unknown tag', 'Use the <d>tag</d> here.', '&lt;d&gt;tag&lt;/d&gt;'],
        ['an allowlisted tag', 'bold <b>works</b>', '&lt;b&gt;works&lt;/b&gt;'],
        ['angle-bracketed prose', 'math a <b and c> d', 'math a &lt;b and c&gt; d'],
        ['fenced code', '```\n<d>fenced</d>\n```', '<pre><code>&lt;d&gt;fenced&lt;/d&gt;'],
        ['inline code', 'inline `<d>` code', '<code>&lt;d&gt;</code>'],
        ['an autolink', '<https://example.com>', '<a href="https://example.com">'],
      ];
      for (const [name, src, want] of cases) {
        const html = await render(src);
        assert(html.includes(want), `${name} rendered as ${JSON.stringify(html)}`);
      }
    });

    await suite.check('fenced code/markdown blocks render copy header, copy exact text, and jump-to-bottom snaps back', async () => {
      const res = await page.js(async () => {
        const { renderMarkdown } = await import('/js/markdown.js');
        const msgsEl = document.querySelector('.chat__messages');
        const inner = document.querySelector('.chat__messages-inner');
        const jumpBtn = document.querySelector('.chat__jump-btn');
        if (!msgsEl || !inner || !jumpBtn) return { missing: true };

        // Intercept clipboard.writeText to verify exact payload from delegated click.
        let copiedText = null;
        const origClipboard = navigator.clipboard;
        Object.defineProperty(navigator, 'clipboard', {
          configurable: true,
          value: { writeText: async (t) => { copiedText = t; } },
        });
        const savedHtml = inner.innerHTML;
        try {
          const sample = '```markdown\n# Heading\n- item 1\n```';
          const blockWrap = document.createElement('div');
          blockWrap.className = 'message message--assistant';
          const content = document.createElement('div');
          content.className = 'message-content';
          content.innerHTML = renderMarkdown(sample);
          blockWrap.append(content);
          const spacer = document.createElement('div');
          spacer.style.height = '1800px';
          inner.replaceChildren(blockWrap, spacer);

          const lang = content.querySelector('.code-block__lang')?.textContent;
          const copyBtn = content.querySelector('.code-block__copy');
          if (!copyBtn) return { noCopyBtn: true };
          copyBtn.click();
          await new Promise((r) => setTimeout(r, 30));
          const btnLabelAfter = copyBtn.textContent;

          // Scroll up past JUMP_BTN_THRESHOLD_PX (180px) -> jump button appears; click -> snaps to bottom & hides.
          msgsEl.scrollTop = 0;
          msgsEl.dispatchEvent(new Event('scroll'));
          const shownWhenUp = !jumpBtn.hidden;
          jumpBtn.click();
          const hiddenAfterClick = jumpBtn.hidden;
          const distAfterClick = msgsEl.scrollHeight - msgsEl.scrollTop - msgsEl.clientHeight;
          return { lang, copiedText, btnLabelAfter, shownWhenUp, hiddenAfterClick, distAfterClick };
        } finally {
          inner.innerHTML = savedHtml;
          Object.defineProperty(navigator, 'clipboard', { configurable: true, value: origClipboard });
        }
      });
      assert(!res.missing, 'chat DOM missing .chat__messages or .chat__jump-btn');
      assert(!res.noCopyBtn, 'fenced block did not render .code-block__copy');
      assert(res.lang === 'markdown', `expected lang 'markdown', got ${JSON.stringify(res.lang)}`);
      assert(res.copiedText === '# Heading\n- item 1', `copied wrong code text: ${JSON.stringify(res.copiedText)}`);
      assert(res.btnLabelAfter === 'Copied', `expected button text 'Copied', got ${JSON.stringify(res.btnLabelAfter)}`);
      assert(res.shownWhenUp === true, 'expected .chat__jump-btn visible when scrolled up');
      assert(res.hiddenAfterClick === true, 'expected .chat__jump-btn hidden after clicking jump');
      assert(res.distAfterClick <= 2, `expected scroll pinned to bottom, distance=${res.distAfterClick}`);
    });

    // The claim is a property: no markdown spelling yields a live href or src
    // to a scheme outside the allowlist. marked emits `javascript:` hrefs
    // unfiltered, so a broken guard produces a page that renders and diffs
    // identically while being live XSS.
    //
    // ASSERT ON WHAT THE BROWSER RESOLVES, never on the HTML text. The exploit
    // emits `href="javascript&colon;..."`, which holds no literal colon, so a
    // regex for `javascript:` passes on the vulnerable output. Parsing the
    // attribute and reading `protocol` is the only oracle that agrees with
    // what a click would do.
    await suite.check('no markdown spelling renders a dangerous URL', async () => {
      const vectors = [
        ['inline link',     '[x](javascript:alert(1))'],
        ['mixed case',      '[x](JaVaScRiPt:alert(1))'],
        ['entity-encoded',  '[x](java&#115;cript:alert(1))'],
        // The colon itself as an entity: no literal colon at all, so a guard
        // that looks for one takes its "relative, therefore safe" return.
        ['entity colon',    '[x](javascript&colon;alert(1))'],
        ['numeric colon',   '[x](javascript&#58;alert(1))'],
        ['hex colon',       '[x](javascript&#x3a;alert(1))'],
        ['padded colon',    '[x](javascript&#0000058;alert(1))'],
        ['no-semicolon',    '[x](javascript&#58alert(1))'],
        ['entity newline',  '[x](javascript&NewLine;&colon;alert(1))'],
        ['entity tab',      '[x](jav&Tab;ascript&colon;alert(1))'],
        ['entity ref link', '[x][e]\n\n[e]: javascript&colon;alert(1)'],
        ['entity angle',    '[x](<javascript&colon;alert(1)>)'],
        ['entity img data', '![a](data&colon;text/html,hi)'],
        ['entity img svg',  '![a](data&colon;image/svg+xml,<svg onload=alert(1)>)'],
        ['percent-encoded', '[x](java%73cript:alert(1))'],
        ['leading space',   '[x]( javascript:alert(1))'],
        ['vbscript',        '[x](vbscript:alert(1))'],
        ['data html',       '[x](data:text/html,<script>alert(1)</script>)'],
        ['autolink',        '<javascript:alert(1)>'],
        ['bare autolink',   'go javascript:alert(1) now'],
        ['reference link',  '[x][r]\n\n[r]: javascript:alert(1)'],
        ['image',           '![x](javascript:alert(1))'],
        ['image data svg',  '![x](data:image/svg+xml,<svg onload=alert(1)>)'],
      ];
      const SAFE = new Set(['http:', 'https:', 'mailto:', 'tel:']);
      for (const [name, src] of vectors) {
        const protocols = await page.js(async (text) => {
          const { renderMarkdown } = await import('/js/markdown.js');
          const host = document.createElement('div');
          host.innerHTML = renderMarkdown(text);
          return [...host.querySelectorAll('[href],[src]')].map((el) => {
            try { return new URL(el.getAttribute('href') ?? el.getAttribute('src'), location.href).protocol; }
            catch { return 'unparseable:'; }
          });
        }, src);
        const bad = protocols.filter((p) => !SAFE.has(p));
        assert(bad.length === 0, `${name} produced a live ${bad.join(',')} URL (as the browser resolves it)`);
      }
    });

    // The SHAPE of the refusal, which is the only thing that can see the
    // guard in markdown.js itself. The protocol check above cannot: with the
    // guard deleted, DOMPurify still strips the href and the protocol comes
    // back clean. The two layers refuse differently: the guard drops the
    // anchor and keeps the label, DOMPurify keeps the anchor and strips the
    // attribute. "No anchor at all" is true only of the guard. The last table
    // is the other direction: a guard that refuses everything is also broken.
    await suite.check('a refused URL leaves no anchor, and ordinary links still render', async () => {
      const anchors = await page.js(async (text) => {
        const { renderMarkdown } = await import('/js/markdown.js');
        const host = document.createElement('div');
        host.innerHTML = renderMarkdown(text);
        return host.querySelectorAll('a').length;
      }, '[x](javascript:alert(1))');
      assert(anchors === 0, `a refused link left ${anchors} anchor(s): DOMPurify caught it, the guard did not`);
      const cases = [
        ['relative',    '[x](/a/b)',                   'href="/a/b"'],
        ['anchor',      '[x](#sec)',                   'href="#sec"'],
        ['https',       '[x](https://ok.test/p)',      'href="https://ok.test/p"'],
        ['mailto',      '[x](mailto:a@b.test)',        'href="mailto:a@b.test"'],
        ['tel',         '[x](tel:+15551234)',          'href="tel:+15551234"'],
        ['image',       '![x](https://ok.test/a.png)', 'src="https://ok.test/a.png"'],
        // relative URLs carrying an & and a later colon: a timestamp in a
        // query string was once enough to drop the link
        ['query+colon', '[x](/search?q=foo&t=1:30)',   'href="/search?q=foo&amp;t=1:30"'],
        ['frag+colon',  '[x](?a=1&b=2#sec:tion)',      'href="?a=1&amp;b=2#sec:tion"'],
      ];
      for (const [name, src, want] of cases) {
        const html = await render(src);
        assert(html.includes(want), `${name} stopped rendering (guard too strict?): ${JSON.stringify(html)}`);
      }
    });

    await route(page, 'chat');

    // The drawer's Escape listener runs before the page's, and closes the
    // drawer before the page asks "is a modal open". Unconsumed, one Escape
    // closed the drawer AND ran the page's own Escape action.
    await suite.check('Escape closes the drawer and does nothing else', async () => {
      await selectConv(page, convA);
      await page.js(() => document.querySelector('button[aria-label="Preview prompt"]').click());
      await page.waitFor(() => document.querySelector('.chat__prompt-preview').hidden === false, 'the prompt preview to open');
      await page.js(() => document.querySelector('#shell-gear-btn').click());
      await page.waitFor(() => Boolean(document.querySelector('.drawer--open')), 'the drawer to open');
      await page.press('Escape');
      await page.waitFor(() => !document.querySelector('.drawer--open'), 'the drawer to close');
      assert(await page.js(() => document.querySelector('.chat__prompt-preview').hidden === false),
        'the Escape that closed the drawer also closed the prompt preview');
    });

    await suite.check('the prompt preview closes when the conversation changes', async () => {
      await selectConv(page, convA);
      if (await page.js(() => document.querySelector('.chat__prompt-preview').hidden)) {
        await page.js(() => document.querySelector('button[aria-label="Preview prompt"]').click());
      }
      await page.waitFor(() => document.querySelector('.chat__prompt-preview').hidden === false, 'the prompt preview to open');
      await selectConv(page, convB);
      assert(await page.js(() => document.querySelector('.chat__prompt-preview').hidden === true),
        'the preview of A is still open in B');
    });

    await installHold(page);

    // A send's failure path used to restore its text and attachments into the
    // composer ON SCREEN, which after a switch is another conversation's.
    await suite.check('a send that fails after a switch returns to its own draft', async () => {
      await selectConv(page, convA);
      await sendAndHold(page, 'held text A');
      await selectConv(page, convB);
      await release(page, { fail: true });
      await page.waitFor(() => /Send failed in the conversation you left/.test(document.querySelector('.chat__status').textContent),
        'the line that says where the failed send went');
      assert((await composerValue(page)) === '', `B's composer holds ${JSON.stringify(await composerValue(page))}`);
      await selectConv(page, convA);
      assert((await composerValue(page)) === 'held text A', `A's composer holds ${JSON.stringify(await composerValue(page))}`);
    });

    await suite.check('a send that lands after a switch says no reply was requested', async () => {
      await selectConv(page, convA);
      await sendAndHold(page, 'saved text A');
      await selectConv(page, convB);
      await release(page, { fail: false });
      await page.waitFor(() => /no reply was requested/.test(document.querySelector('.chat__status').textContent),
        'the line that says no reply was requested');
      const a = await api('GET', `/v1/conversations/${convA.id}`);
      assert(a.messages.some((m) => m.content === 'saved text A'), 'the message did not reach conversation A');
    });

    await suite.check('a send streams a reply that persists', async () => {
      await selectConv(page, convB);
      await disarmHold(page);
      await typeComposer(page, 'Reply with the single word ok.');
      await clickSend(page);
      await page.waitFor(() => document.querySelectorAll('.message--assistant').length >= 1, 'an assistant row', { timeout: 90000 });
      await page.waitFor(() => !document.querySelector('.message--streaming'), 'the stream to finish', { timeout: 90000 });
      const b = await api('GET', `/v1/conversations/${convB.id}`);
      assert(b.messages.some((m) => m.role === 'assistant'), 'the store holds no assistant row');
      assert(page.errors.length === 0, `page errors: ${page.errors.join(' | ')}`);
    });

    // The dot read the open conversation's list row, and that row is only as
    // fresh as the last list fetch. So: refetch the list WHILE a reply streams
    // (what a phone does when the tab comes back), which returns the row as
    // generating, then let the reply finish. The dot must go out. Before the
    // fix it stayed on until the next resume, because nothing told the row.
    await suite.check('the nav dot goes out after a run, even when the list was refetched mid-run', async () => {
      await selectConv(page, convD);
      await disarmHold(page);
      await typeComposer(page, 'Count from 1 to 80, one number per line. Do not stop early.');
      await clickSend(page);
      await page.waitFor(() => Boolean(document.querySelector('.message--streaming') || document.querySelector('.message--assistant')), 'the reply to start streaming', { timeout: 90000 });
      const mark = page.requests.length;
      await page.js(() => { document.dispatchEvent(new Event('visibilitychange')); });
      const listRefetched = () => page.requests.slice(mark)
        .some((r) => r.method === 'GET' && r.url.endsWith('/v1/conversations') && r.done && !r.failed);
      const deadline = Date.now() + 10000;
      while (!listRefetched() && Date.now() < deadline) await sleep(25);
      assert(listRefetched(), 'the resume did not refetch the conversation list');
      const during = await page.js(() => ({
        streaming: Boolean(document.querySelector('.message--streaming')),
        lit: Boolean(document.getElementById('shell-switcher-busy') && !document.getElementById('shell-switcher-busy').hidden),
      }));
      const row = (await api('GET', '/v1/conversations')).conversations.find((c) => c.id === convD.id);
      if (!during.streaming || !row?.generating) {
        skip('the reply finished before the list was refetched mid-run, so the stale row was never staged');
      }
      assert(during.lit, 'the nav dot was not lit while a reply was streaming');
      await page.waitFor(() => !document.querySelector('.message--streaming'), 'the stream to finish', { timeout: 90000 });
      await page.waitFor(() => Boolean(document.getElementById('shell-switcher-busy')?.hidden), 'the nav dot to go out', { timeout: 5000 });
    });

    // Enter sends from a keyboard. The POST is held and failed, so nothing is
    // generated; what is asserted is that the keypress reached send().
    await suite.check('Enter in the composer sends from a desktop keyboard', async () => {
      await selectConv(page, convA);
      await typeComposer(page, 'sent with enter');
      await page.js(() => {
        window.__hold.release = null; window.__hold.armed = true;
        document.querySelector('.chat__composer textarea').focus();
      });
      await page.press('Enter');
      await page.waitFor(() => typeof window.__hold.release === 'function', 'Enter to start a send');
      await release(page, { fail: true });
      await page.waitFor(() => /^Send failed/.test(document.querySelector('.chat__status').textContent), 'the held send to fail');
      assert((await composerValue(page)) === 'sent with enter', 'the failed send did not give the text back');
      await typeComposer(page, '');
    });

    // A reply in flight is left alone by a model switch (owner, 2026-11-24).
    // It used to abort the fetch, which dropped the partial from view and left
    // the page on "still generating on the server" with Send refusing, while
    // the server's run carried on regardless.
    await suite.check('switching model mid-reply leaves the reply running, and the page ends up idle', async () => {
      if (!otherModel) skip('the server lists one chat model, so there is nothing to switch to');
      await selectConv(page, convE);
      await disarmHold(page);
      await typeComposer(page, LONG_PROMPT);
      await clickSend(page);
      await page.waitFor(() => Boolean(document.querySelector('.message--streaming') || document.querySelector('.message--assistant')), 'the reply to start streaming', { timeout: 90000 });
      await chooseModel(page, otherModel);
      const after = await page.js(() => ({
        streaming: Boolean(document.querySelector('.message--streaming')),
        status: document.querySelector('.chat__status').textContent,
      }));
      if (!after.streaming && !/finishes on the previous model/.test(after.status)) {
        const done = (await api('GET', `/v1/conversations/${convE.id}`)).messages.some((m) => m.role === 'assistant');
        if (done) skip('the reply finished before the model was switched');
      }
      assert(after.streaming, 'the switch ended the stream the page was watching');
      assert(/finishes on the previous model/.test(after.status), `the status line reads ${JSON.stringify(after.status)}`);
      await page.waitFor(() => !document.querySelector('.message--streaming'), 'the stream to finish', { timeout: 90000 });
      await page.waitFor(() => document.querySelectorAll('.message--assistant').length >= 1, 'the reply to stay on screen');
      const e = await api('GET', `/v1/conversations/${convE.id}`);
      const reply = e.messages.find((m) => m.role === 'assistant');
      assert(reply, 'the store holds no reply');
      assert(reply.model_id === MODEL, `the reply is attributed to ${reply.model_id}, not the model that wrote it`);
      assert(e.model_id === otherModel, `the conversation is on ${e.model_id}, not the model that was chosen`);
      assert((await sendButtonLabel(page)) === 'Send', 'the composer is left on Stop');
      assert(!/^Still generating/.test(await statusText(page)), `the page claims a run is still going: ${JSON.stringify(await statusText(page))}`);
      await chooseModel(page, MODEL); // leave the select where the other checks expect it
    });

    // A run the page is not subscribed to: started from outside, subscription
    // dropped, then the conversation opened mid-run. The page used to say
    // "still generating" and stay there until something was pressed. It now
    // asks the status route until the run ends and fetches the result itself.
    await suite.check('a run the page is not subscribed to shows up when it ends, with nothing pressed', async () => {
      const ac = new AbortController();
      const res = await fetch(`${base}/v1/conversations/${convF.id}/generate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'append', user_content: LONG_PROMPT }), signal: ac.signal,
      });
      assert(res.ok, `could not start a run from outside the page: ${res.status}`);
      ac.abort(); // the run detaches and carries on; nobody is listening to it now
      await selectConv(page, convF);
      const shown = await statusText(page);
      const { generating } = await api('GET', `/v1/conversations/${convF.id}/generate`);
      if (!generating || !/^Still generating on the server/.test(shown)) {
        skip('the run finished before the page opened the conversation, so the waiting state was never staged');
      }
      assert((await sendButtonLabel(page)) === 'Stop', 'a run is going and the composer does not offer Stop');
      const mark = page.requests.length;
      await page.waitFor(() => document.querySelectorAll('.message--assistant').length >= 1
        && !/^Still generating/.test(document.querySelector('.chat__status').textContent),
      'the finished reply to appear without anything being pressed', { timeout: 120000 });
      assert((await sendButtonLabel(page)) === 'Send', 'the run is over and the composer still offers Stop');
      const asked = page.requests.slice(mark).filter((r) => r.method === 'GET' && r.url.endsWith(`/v1/conversations/${convF.id}/generate`));
      assert(asked.length >= 1, 'the page never asked the status route');
    });

    // While a conversation's rows are on their way the list still shows the
    // previous one's. A Send in that window was posted and then wiped from
    // view by the response; it is refused now, with the text left in place.
    await suite.check('nothing is sent while a conversation is still loading', async () => {
      await selectConv(page, convA);
      await disarmHold(page);
      await page.js((suffix) => { window.__holdGet.release = null; window.__holdGet.suffix = suffix; }, `/v1/conversations/${convB.id}`);
      await clickText(page, '.conv-item__title', convB.title);
      await page.waitFor(() => typeof window.__holdGet.release === 'function', "the conversation's body request to be held");
      const mark = page.requests.length;
      await typeComposer(page, 'too early');
      await clickSend(page);
      await page.waitFor(() => /still loading/.test(document.querySelector('.chat__status').textContent), 'the refusal');
      const posts = page.requests.slice(mark).filter((r) => r.method === 'POST' && /\/messages$/.test(r.url));
      assert(posts.length === 0, 'a message was posted while the conversation was loading');
      assert((await composerValue(page)) === 'too early', 'the refused text was not left in the composer');
      await page.js(() => { const go = window.__holdGet.release; window.__holdGet.release = null; go(); });
      await page.waitFor(() => document.querySelectorAll('.message').length >= 1, "conversation B's rows");
      await typeComposer(page, '');
    });

    await suite.check('a failed load erases nothing, offers Retry, and unsent text survives a reload', async () => {
      const conv = await api('POST', '/v1/conversations', {
        title: 'G guarded', model_id: MODEL, system_prompt: 'Keep me.', params: { ...PARAMS, top_k: 7 },
      });
      await page.reload();
      await route(page, 'chat');
      await selectConv(page, convA);
      // Fail this conversation's body once, the way a dropped connection does.
      await page.js((suffix) => {
        const real = window.fetch;
        window.fetch = (url, init) => {
          if (String(url).endsWith(suffix) && (init?.method ?? 'GET') === 'GET') {
            window.fetch = real;
            return Promise.reject(new TypeError('network down'));
          }
          return real(url, init);
        };
      }, `/v1/conversations/${conv.id}`);
      await clickText(page, '.conv-item__title', conv.title);
      await page.waitFor(() => Boolean(document.querySelector('.chat__retry-load')), 'the Retry button');
      await typeComposer(page, 'unsent words');
      await clickSend(page);
      assert(await composerValue(page) === 'unsent words', 'a send to an unloaded conversation is refused, text kept');
      let stored = await api('GET', `/v1/conversations/${conv.id}`);
      assert(stored.params.top_k === 7 && stored.system_prompt === 'Keep me.' && !stored.messages.length,
        `expected the stored document untouched, got ${JSON.stringify(stored)}`);

      await page.js(() => document.querySelector('.chat__retry-load').click());
      await page.waitFor(() => !document.querySelector('.chat__retry-load'), 'the retried load');
      await page.js(() => new Promise((r) => setTimeout(r, 600))); // past the draft debounce
      await page.reload();
      await route(page, 'chat');
      await page.waitFor(() => document.querySelector('.chat__composer textarea').value === 'unsent words',
        'the unsent text after a reload');
      await typeComposer(page, '');
      await page.js(() => new Promise((r) => setTimeout(r, 600)));
      await api('DELETE', `/v1/conversations/${conv.id}`);
      await installHold(page);
    });

    // The switch-model warning is a pending decision with its own buttons. It
    // used to live inside the status line, where any status write deleted it
    // and its Cancel. A status write is simulated the way the app makes one
    // (assigning the line's text).
    await suite.check('a status message does not erase a pending model-switch warning', async () => {
      if (!blindModel) skip('every chat model the server lists takes images, so no switch here needs confirming');
      await selectConv(page, convC);
      await page.js((to) => {
        const sel = document.querySelector('#app select[title="Model"]');
        sel.value = to;
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }, blindModel);
      await page.waitFor(() => !document.querySelector('.chat__switch-host').hidden, 'the switch warning');
      await page.js(() => { document.querySelector('.chat__status:not(.chat__switch-host)').textContent = 'some other status'; });
      const still = await page.js(() => [...document.querySelectorAll('.chat__switch-host .chat__switch-actions button')].map((b) => b.textContent));
      assert(still.includes('Cancel') && still.includes('Switch anyway'), `the warning lost its buttons: ${JSON.stringify(still)}`);
      await clickText(page, '.chat__switch-actions button', 'Cancel');
      const back = await page.js(() => ({
        hidden: document.querySelector('.chat__switch-host').hidden,
        model: document.querySelector('#app select[title="Model"]').value,
      }));
      assert(back.hidden, 'Cancel did not dismiss the warning');
      assert(back.model === MODEL, `Cancel left the select on ${back.model}`);
    });

    await suite.check('a double tap on New creates one conversation', async () => {
      const before = (await api('GET', '/v1/conversations')).conversations.length;
      await page.js(() => {
        const btn = [...document.querySelectorAll('.chat__convs-head button')].find((e) => e.textContent.trim() === 'New');
        btn.click();
        btn.click();
      });
      await page.waitFor((n) => document.querySelectorAll('.conv-item').length > n, 'the new conversation in the list', { args: [before] });
      await sleep(800); // absence: a second create has no condition to wait on
      const after = (await api('GET', '/v1/conversations')).conversations.length;
      assert(after === before + 1, `conversations went from ${before} to ${after}`);
    });

    // Kept media is matched by what it is, not by which object holds it. The
    // editor's entries can outlive the row objects they were built from (a
    // resync replaces every row object, and a later rebuild carries the old
    // entries across). Matched by identity, nothing was found, the save went
    // out as text only and the store's GC deleted the picture. The page cannot
    // be driven into that state without a second model, so the assembler is
    // run directly, on blocks that are equal to the stored ones and not them.
    await suite.check('kept media survives its row objects being replaced under the editor', async () => {
      const got = await page.js(async () => {
        const { editedContentBlocks } = await import('/applets/chat/attachments.js');
        const image = (id) => ({ type: 'image', source: { type: 'url', url: `/v1/media/${id}` } });
        const stored = () => [{ type: 'text', text: 'old' }, image('a'), image('b')];
        const old = stored();   // what the editor's entries were built from
        return {
          swapped: await editedContentBlocks(stored(), 'new', [{ kept: old[1] }, { kept: old[2] }], []),
          oneRemoved: await editedContentBlocks(stored(), 'new', [{ kept: old[2] }], []),
          twins: await editedContentBlocks([image('a'), image('a')], '', [{ kept: old[1] }], []),
          goneElsewhere: await editedContentBlocks([{ type: 'text', text: 'old' }, image('b')], 'new', [{ kept: old[1] }, { kept: old[2] }], []),
        };
      });
      const urls = (blocks) => blocks.filter((b) => b.type === 'image').map((b) => b.source.url).join(',');
      assert(urls(got.swapped) === '/v1/media/a,/v1/media/b', `both images should survive a row-object swap, got "${urls(got.swapped)}"`);
      assert(got.swapped[0].text === 'new', 'the edited text was not placed first');
      assert(urls(got.oneRemoved) === '/v1/media/b', `removing one should keep exactly the other, got "${urls(got.oneRemoved)}"`);
      assert(urls(got.twins) === '/v1/media/a', `one of two identical blocks should be kept once, got "${urls(got.twins)}"`);
      assert(urls(got.goneElsewhere) === '/v1/media/b', `a block the store no longer has must not come back, got "${urls(got.goneElsewhere)}"`);
    });

    // The same rule through the page: the ordinary round trip, where the row
    // objects are the editor's own. It cannot see the case above.
    await suite.check('saving an edited image message keeps its image', async () => {
      await selectConv(page, convC);
      await page.waitFor(() => Boolean(document.querySelector('.message--user')), 'the image row');
      await clickText(page, '.message__actions button', 'Edit');
      await page.waitFor(() => Boolean(document.querySelector('.message-edit textarea')), 'the editor');
      await page.js(() => {
        const box = document.querySelector('.message-edit textarea');
        box.value = 'what is this, edited';
        box.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await clickText(page, '.message-edit__buttons button', 'Save');
      await page.waitFor(() => !document.querySelector('.message-edit'), 'the editor to close');
      const row = (await api('GET', `/v1/conversations/${convC.id}`)).messages[0];
      const kinds = (row.content_blocks ?? []).map((b) => b.type);
      assert(kinds.includes('image'), `the image block is gone: ${JSON.stringify(kinds)}`);
      assert(JSON.stringify(row).includes('what is this, edited'), 'the edited text was not saved');
    });

    await suite.check('video blocks persist in media_blobs, serve HTTP Range, and render <video> in Chat', async () => {
      const capsRes = await api('GET', '/v1/capabilities');
      assert(capsRes?.endpoints?.messages?.supports_video === true,
        `expected endpoints.messages.supports_video=true, got ${JSON.stringify(capsRes?.endpoints?.messages)}`);

      const vidConv = await api('POST', '/v1/conversations', { title: 'video e2e', model_id: MODEL });
      const fakeMp4 = Buffer.from('00000018667479706d70343200000000', 'hex').toString('base64');
      const added = await api('POST', `/v1/conversations/${vidConv.id}/messages`, {
        role: 'user',
        content: [
          { type: 'video', source: { type: 'base64', media_type: 'video/mp4', data: fakeMp4, fps: 2.0 } },
          { type: 'text', text: 'check clip' },
        ],
      });
      const vidBlock = (added.content_blocks ?? []).find((b) => b.type === 'video');
      assert(vidBlock?.source?.type === 'url' && vidBlock.source.media_id,
        `expected externalized video blob url, got ${JSON.stringify(vidBlock)}`);

      const rangeResp = await fetch(`${base}${vidBlock.source.url}`, {
        headers: { Range: 'bytes=0-3' },
      });
      assert(rangeResp.status === 206, `expected 206 Partial Content for video Range, got ${rangeResp.status}`);
      assert(rangeResp.headers.get('accept-ranges') === 'bytes', 'expected Accept-Ranges: bytes');
      assert(rangeResp.headers.get('content-range')?.startsWith('bytes 0-3/'),
        `unexpected Content-Range: ${rangeResp.headers.get('content-range')}`);

      // Verify Chat renders <video class="message-video"> and editedContentBlocks keeps video blocks intact
      await route(page, 'perf');
      await route(page, 'chat');
      await selectConv(page, vidConv);
      await page.waitFor(() => Boolean(document.querySelector('.message-video')), 'rendered <video> block in Chat');
      const domVid = await page.js(async () => {
        const v = document.querySelector('.message-video');
        const { editedContentBlocks } = await import('/applets/chat/attachments.js');
        const vb = { type: 'video', source: { type: 'url', url: '/v1/media/v1' } };
        const kept = await editedContentBlocks([{ type: 'text', text: 'a' }, vb], 'b', [], [], [{ kept: vb }]);
        return {
          tag: v?.tagName,
          controls: Boolean(v?.controls),
          keptTypes: kept.map((x) => x.type),
        };
      });
      assert(domVid.tag === 'VIDEO' && domVid.controls, `expected <video controls>, got ${JSON.stringify(domVid)}`);
      assert(domVid.keptTypes.join(',') === 'text,video', `video block lost on edit: ${JSON.stringify(domVid.keptTypes)}`);
      await api('DELETE', `/v1/conversations/${vidConv.id}`);
      await route(page, 'perf');
      await route(page, 'chat');
    });

    await suite.check('decoding visibility: DoLa top-bar chip, drawer jump, and per-reply footer stamp', async () => {
      await chooseModel(page, MODEL);
      await selectConv(page, convB);
      const hiddenInitially = await page.js(() => document.querySelector('.chat__decoding-chip')?.hidden);
      assert(hiddenInitially === true, 'decoding chip should be hidden when nothing is armed');

      // Open settings drawer, expand Advanced, and set Layer contrast = 0.75
      await page.js(() => { document.querySelector('#shell-gear-btn')?.click(); });
      await page.waitFor(() => Boolean(document.getElementById('set-layer_contrast')), '#set-layer_contrast in settings drawer');
      await page.js(() => {
        const input = document.getElementById('set-layer_contrast');
        let det = input.closest('details');
        while (det) { det.open = true; det = det.parentElement?.closest('details'); }
        input.value = '0.75';
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
        document.querySelector('.drawer__close')?.click();
      });
      await sleep(600);

      const armed = await page.js(() => {
        const chip = document.querySelector('.chat__decoding-chip');
        const readout = document.querySelector('.chat__readout');
        return {
          hidden: chip?.hidden,
          text: chip?.textContent?.trim(),
          readout: readout?.textContent?.trim(),
        };
      });
      assert(armed.hidden === false && armed.text === 'DoLa x0.75',
        `expected visible DoLa x0.75 chip, got ${JSON.stringify(armed)}`);
      assert(armed.readout.includes('DoLa x0.75'),
        `expected readout to include DoLa x0.75, got ${armed.readout}`);

      // Clicking the chip opens the settings drawer and focuses #set-layer_contrast
      await page.js(() => { document.querySelector('.chat__decoding-chip')?.click(); });
      await page.waitFor(
        () => document.activeElement?.id === 'set-layer_contrast',
        'decoding chip click to focus #set-layer_contrast',
      );
      await page.js(() => { document.querySelector('.drawer__close')?.click(); });

      // Send a short turn and verify the saved assistant footer stamps DoLa x0.75 (L...)
      const prevCount = await page.js(() => document.querySelectorAll('.message--assistant').length);
      await disarmHold(page);
      await typeComposer(page, 'Reply with the single word ok.');
      await clickSend(page);
      await page.waitFor(
        (n) => document.querySelectorAll('.message--assistant').length > n && !document.querySelector('.message--streaming'),
        'the DoLa reply to finish streaming',
        { args: [prevCount], timeout: 90000 },
      );
      const lastStats = await page.js(
        () => [...document.querySelectorAll('.message--assistant .message-stats')].at(-1)?.textContent ?? '',
      );
      assert(/DoLa x0\.75 \(L\d+/.test(lastStats), `expected DoLa stamp in message-stats, got ${JSON.stringify(lastStats)}`);

      // Clean up: reset Layer contrast so later checks start clean
      await page.js(() => { document.querySelector('.chat__decoding-chip')?.click(); });
      await page.waitFor(() => Boolean(document.getElementById('set-layer_contrast')), '#set-layer_contrast to clear');
      await page.js(() => {
        const input = document.getElementById('set-layer_contrast');
        input.value = '';
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
        document.querySelector('.drawer__close')?.click();
      });
      await sleep(600);
      await page.waitFor(
        () => document.querySelector('.chat__decoding-chip')?.hidden === true,
        'decoding chip to hide after clearing layer_contrast',
      );
    });

    // Warming: a change to what the model is fed is prefilled before the next
    // send; a change to how it is sampled is not. Watches the page's requests.
    await suite.check('a prompt change warms the conversation, a sampler change does not', async () => {
      const conv = await api('POST', '/v1/conversations', {
        title: 'E2E Warm', model_id: MODEL, system_prompt: 'Be brief.' });
      const warms = (from) => page.requests.slice(from)
        .filter((r) => r.method === 'POST' && r.url.endsWith(`/v1/conversations/${conv.id}/warm`)).length;
      const until = async (from, n, what) => {
        for (let i = 0; i < 40 && warms(from) < n; i += 1) await sleep(100);
        assert(warms(from) === n, `${what}: ${warms(from)} warm requests, expected ${n}`);
      };
      try {
        await page.reload();
        await page.waitFor(() => document.getElementById('main').dataset.mounted === 'chat', 'chat to mount');
        await selectConv(page, conv);
        await until(0, 1, 'opening it');

        let mark = page.requests.length;
        await page.js(() => document.querySelector('.chat__sysprompt-chip')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.drawer[open] .sysprompt-card__preview')), 'the prompt card');
        await page.waitFor(() => Boolean(document.getElementById('set-temperature')), 'the temperature field');
        await page.js(() => {
          const box = document.getElementById('set-temperature');
          box.value = '0.35';
          box.dispatchEvent(new Event('input', { bubbles: true }));
          box.dispatchEvent(new Event('change', { bubbles: true }));
        });
        await sleep(2200);
        const saved = await api('GET', `/v1/conversations/${conv.id}`);
        assert(saved.params.temperature === 0.35, `the temperature was not saved: ${JSON.stringify(saved.params)}`);
        await until(mark, 0, 'changing the temperature');

        mark = page.requests.length;
        await page.js(() => document.querySelector('.sysprompt-card__preview').click());
        await page.waitFor(() => Boolean(document.querySelector('.sysprompt-sheet[open] .sysprompt-input')), 'the prompt editor');
        await page.js(() => {
          const box = document.querySelector('.sysprompt-sheet .sysprompt-input');
          box.value = 'Be very brief.';
          box.dispatchEvent(new Event('input', { bubbles: true }));
          document.querySelector('.sysprompt-sheet__done').click();
        });
        await until(mark, 1, 'editing the system prompt');

        const row = (await api('GET', '/v1/models')).data?.find((m) => m.id === MODEL);
        if (row?.capabilities?.includes('vision')) {
          await page.js(() => document.querySelector('.drawer__close')?.click());
          mark = page.requests.length;
          await page.js((b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const dt = new DataTransfer();
            for (const n of ['a.png', 'b.png']) dt.items.add(new File([bytes], n, { type: 'image/png' }));
            const inp = document.querySelector('.chat__composer input[type="file"]');
            inp.files = dt.files;
            inp.dispatchEvent(new Event('change', { bubbles: true }));
          }, PNG_1PX);
          await until(mark, 1, 'attaching two pictures');
          mark = page.requests.length;
          await page.js(() => document.querySelector('.chat__attach .attach-thumb__remove').click());
          await until(mark, 1, 'removing one of them');
          await page.js(() => document.querySelector('.chat__attach .attach-thumb__remove').click());
        }
      } finally {
        await page.js(() => document.querySelector('.drawer__close')?.click());
        await api('DELETE', `/v1/conversations/${conv.id}`);
      }
    });

    // A phone-shaped, touch-only viewport with the root font shrunk the way a
    // small iOS Text Size shrinks it. Holds two CSS rules, both of which only
    // WebKit acts on: fields stay at or above the size under which iOS zooms
    // on focus, and nothing in the chat scroll chain is left to scroll anchoring.
    // Phase 2: system_media UI (preset card thumbnail + chat drawer strip +
    // unsupported-model disclosure + remove) and POST /v1/cache/warm live check.
    await suite.check('system media UI strip, preset thumbnail, and /v1/cache/warm', async () => {
      const imgBlock = {
        type: 'image',
        source: { type: 'base64', media_type: 'image/png', data: PNG_1PX },
      };
      const preset = await api('POST', '/v1/presets', {
        name: 'E2E System Media Preset',
        system_prompt: 'Describe your avatar.',
        system_media: [imgBlock],
        params: { temperature: 0.5 },
      });
      const conv = await api('POST', '/v1/conversations', {
        title: 'E2E System Media Chat',
        model_id: MODEL,
        system_prompt: 'Describe your avatar.',
        system_media: preset.system_media,
      });
      try {
        // Sparse-PATCH omitting system_media preserves preset image
        const patched = await api('PUT', `/v1/presets/${preset.id}`, {
          system_prompt: 'Describe your avatar concisely.',
        });
        assert(patched.system_media?.length === 1, 'PUT /v1/presets omitting system_media dropped it');

        // Presets page renders the thumbnail
        await route(page, 'presets');
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E System Media Preset"] .preset-card__media img')),
          'preset card system_media thumbnail');

        // Chat drawer shows the thumbnail and disclosure when selected model lacks system_media
        await route(page, 'chat');
        await selectConv(page, conv);
        await page.js(() => document.querySelector('.chat__sysprompt-chip')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.drawer .sysprompt__thumb img')),
          'chat drawer system_media thumbnail');
        const uiState = await page.js(() => {
          const note = document.querySelector('.sysprompt__media-note');
          const chip = document.querySelector('.chat__sysprompt-chip')?.textContent ?? '';
          return {
            thumbCount: document.querySelectorAll('.drawer .sysprompt__thumb').length,
            noteVisible: Boolean(note && !note.hidden),
            noteText: note?.textContent ?? '',
            chip,
          };
        });
        assert(uiState.thumbCount === 1, `expected 1 system thumb, got ${uiState.thumbCount}`);
        assert(uiState.chip.includes('+1 img'), `expected chip to mention +1 img, got ${uiState.chip}`);
        const models = (await api('GET', '/v1/models')).data ?? [];
        const activeRow = models.find((m) => m.id === MODEL);
        const caps = activeRow?.capabilities ?? [];
        if (!caps.includes('system_media')) {
          if (caps.includes('vision')) {
            assert(uiState.noteVisible && uiState.noteText.includes('start of the first message'),
              `expected first-user placement note, got ${JSON.stringify(uiState)}`);
          } else {
            assert(uiState.noteVisible && uiState.noteText.includes('cannot read images'),
              `expected unsupported disclosure note, got ${JSON.stringify(uiState)}`);
          }
        }

        // Remove thumbnail from drawer and confirm server clears system_media
        await page.js(() => document.querySelector('.drawer .sysprompt__thumb-rm')?.click());
        await page.waitFor(() => document.querySelectorAll('.drawer .sysprompt__thumb').length === 0,
          'removed system_media thumbnail');
        await sleep(150);
        const after = await api('GET', `/v1/conversations/${conv.id}`);
        assert((after.system_media ?? []).length === 0, 'removing thumb did not persist empty system_media');
        await page.press('Escape');

        // Live POST /v1/cache/warm system-only warm on the resident model
        const warm = await api('POST', '/v1/cache/warm', {
          model: MODEL,
          system: 'Be concise.',
          messages: [],
          thinking: { type: 'disabled' },
          open_final_user_turn: false,
        });
        assert(warm.status === 'warmed' && warm.prompt_tokens > 0,
          `unexpected /v1/cache/warm response: ${JSON.stringify(warm)}`);

        // Phase 3: budget-aware POST /v1/models/{id}/image-plan and composer budget picker
        if (activeRow?.capabilities?.includes('vision')) {
          const planRes = await api('POST', `/v1/models/${encodeURIComponent(MODEL)}/image-plan`, {
            sizes: [[1280, 960]],
            max_tokens: 256,
          });
          assert(planRes.max_tokens === 256 && Array.isArray(planRes.images?.[0]?.recommended),
            `unexpected budget image-plan response: ${JSON.stringify(planRes)}`);
          assert(planRes.images[0].recommended_tokens <= 256,
            `expected recommended_tokens <= 256, got ${JSON.stringify(planRes)}`);

          // Stage a synthetic PNG via DataTransfer into the composer file input and toggle budget
          await page.js((b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const file = new File([bytes], 'budget-test.png', { type: 'image/png' });
            const dt = new DataTransfer();
            dt.items.add(file);
            const inp = document.querySelector('.chat__composer input[type="file"]');
            inp.files = dt.files;
            inp.dispatchEvent(new Event('change', { bubbles: true }));
          }, PNG_1PX);
          await page.waitFor(() => document.querySelectorAll('.attach-budget input').length > 1,
            'composer image budget picker');
          // The offered sizes are the model's; the largest one must reach the engine as a cost.
          const budget = await page.js(() => {
            const pick = [...document.querySelectorAll('.attach-budget input')].filter((i) => i.value !== 'auto').pop();
            document.querySelector(`label[for="${pick.id}"]`).click();
            return Number(pick.value);
          });
          await page.waitFor((v) => Boolean(document.querySelector(`.attach-budget input[value="${v}"]`)?.checked),
            'image budget selected', { args: [budget] });
          const priced = await api('POST', `/v1/models/${encodeURIComponent(MODEL)}/image-plan`, {
            sizes: [[4032, 3024], [4032, 3024]], budgets: [null, budget] });
          assert(priced.images[0].tokens !== priced.images[1].tokens,
            `a ~${budget}t picture costs what Auto does: ${JSON.stringify(priced.images)}`);
          await page.js(() => document.querySelector('.chat__attach .attach-thumb__remove')?.click());
          await page.waitFor(() => document.querySelectorAll('.chat__attach .attach-thumb').length === 0,
            'cleared staged test image');
        }
      } finally {
        await api('DELETE', `/v1/conversations/${conv.id}`).catch(() => {});
        await api('DELETE', `/v1/presets/${preset.id}`).catch(() => {});
      }
    });

    await suite.check('paste media into presets system prompt, chat drawer system prompt, and chat message edit', async () => {
      const pastePreset = await api('POST', '/v1/presets', {
        name: 'E2E Paste Preset',
        system_prompt: 'Paste target preset.',
      });
      const pasteConv = await api('POST', '/v1/conversations', {
        title: 'E2E Paste Edit Chat',
        model_id: MODEL,
        system_prompt: 'Paste target chat.',
      });
      await api('POST', `/v1/conversations/${pasteConv.id}/messages`, {
        role: 'user',
        content: 'text before paste',
      });
      try {
        // 1. Paste image directly into #/presets system-prompt textarea
        await route(page, 'presets');
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E Paste Preset"]')),
          'E2E Paste Preset card');
        await page.js(() => {
          const card = document.querySelector('.preset-card[data-name="E2E Paste Preset"]');
          const editBtn = [...(card?.querySelectorAll('button') ?? [])].find((b) => b.textContent.trim() === 'Edit');
          editBtn?.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.preset-edit__prompt')), 'preset prompt textarea');
        await page.js((b64) => {
          const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
          const file = new File([bytes], 'preset-paste.png', { type: 'image/png' });
          const dt = new DataTransfer();
          dt.items.add(file);
          const ev = new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: dt });
          document.querySelector('.preset-edit__prompt').dispatchEvent(ev);
        }, PNG_1PX);
        await page.waitFor(() => document.querySelectorAll('.preset-edit .sysprompt__thumb img').length === 1,
          'pasted system image in preset editor');
        await clickText(page, '.preset-edit__buttons button', 'Save');
        await page.waitFor(() => !document.querySelector('.preset-edit'), 'preset editor to save and close');
        const savedPreset = (await api('GET', '/v1/presets')).presets.find((p) => p.id === pastePreset.id);
        assert((savedPreset?.system_media ?? []).length === 1,
          `expected pasted preset system_media length 1, got ${JSON.stringify(savedPreset?.system_media)}`);

        // 2. Chat drawer system prompt paste + inline message-edit media paste
        await route(page, 'chat');
        await selectConv(page, pasteConv);
        await page.waitFor(() => Boolean(document.querySelector('.message--user')), 'pasteConv user message');
        const models = (await api('GET', '/v1/models')).data ?? [];
        const activeRow = models.find((m) => m.id === MODEL);

        if (activeRow?.capabilities?.includes('system_media') || activeRow?.capabilities?.includes('vision')) {
          await page.js(() => document.querySelector('.chat__sysprompt-chip')?.click());
          await page.waitFor(() => Boolean(document.querySelector('.sysprompt-card')), 'drawer sysprompt-card');
          await page.js((b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const file = new File([bytes], 'drawer-paste.png', { type: 'image/png' });
            const dt = new DataTransfer();
            dt.items.add(file);
            const ev = new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: dt });
            document.querySelector('.sysprompt-card').dispatchEvent(ev);
          }, PNG_1PX);
          await page.waitFor(() => document.querySelectorAll('.drawer .sysprompt__thumb img').length === 1,
            'pasted system image in chat drawer');
          await sleep(150);
          const convAfterSysPaste = await api('GET', `/v1/conversations/${pasteConv.id}`);
          assert((convAfterSysPaste.system_media ?? []).length === 1,
            `expected drawer paste to persist system_media, got ${JSON.stringify(convAfterSysPaste.system_media)}`);
          await page.press('Escape');
        }

        if (activeRow?.capabilities?.includes('vision')) {
          await clickText(page, '.message__actions button', 'Edit');
          await page.waitFor(() => Boolean(document.querySelector('.message-edit textarea')), 'message edit textarea');
          await page.js((b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const file = new File([bytes], 'edit-paste.png', { type: 'image/png' });
            const dt = new DataTransfer();
            dt.items.add(file);
            const ev = new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: dt });
            document.querySelector('.message-edit textarea').dispatchEvent(ev);
          }, PNG_1PX);
          await page.waitFor(() => document.querySelectorAll('.message-edit__attach .attach-thumb').length === 1,
            'pasted image staged inside message editor');
          const composerLeak = await page.js(() => document.querySelectorAll('.chat__composer ~ .chat__attach .attach-thumb, .chat__thread > .chat__attach .attach-thumb').length);
          assert(composerLeak === 0, `message-edit paste leaked ${composerLeak} item(s) to composer`);
          await clickText(page, '.message-edit__buttons button', 'Save');
          await page.waitFor(() => !document.querySelector('.message-edit'), 'message editor to close after save');
          const editedMsg = (await api('GET', `/v1/conversations/${pasteConv.id}`)).messages[0];
          const blockTypes = (editedMsg.content_blocks ?? []).map((b) => b.type);
          assert(blockTypes.includes('text') && blockTypes.includes('image'),
            `expected edited message to persist text + pasted image, got ${JSON.stringify(editedMsg.content_blocks)}`);
        }
      } finally {
        await api('DELETE', `/v1/conversations/${pasteConv.id}`).catch(() => {});
        await api('DELETE', `/v1/presets/${pastePreset.id}`).catch(() => {});
      }
    });

    await suite.check('touch: fields clear the zoom floor and the chat chain opts out of anchoring', async () => {
      await page.emulate({ width: 402, height: 874, scale: 3, touch: true });
      await page.reload();
      await page.waitFor(() => document.getElementById('main').dataset.mounted === 'chat', 'the chat page to finish mounting after the reload');
      await page.js(() => { document.documentElement.style.fontSize = '13px'; });
      const pre = await page.js(() => ({
        root: getComputedStyle(document.documentElement).fontSize,
        coarse: matchMedia('(pointer: coarse)').matches,
        hoverNone: matchMedia('(hover: none)').matches,
      }));
      assert(pre.root === '13px', `the root font size is ${pre.root}, not the shrunken size this check needs`);
      assert(pre.coarse && pre.hoverNone, 'the page does not report a touch device, so the floor rule is not in play');
      await selectConv(page, convA);
      await page.waitFor(() => Boolean(document.querySelector('.message__actions button')), 'a message row in A');
      await clickText(page, '.message__actions button', 'Edit');
      await page.waitFor(() => Boolean(document.querySelector('.message-edit textarea')), 'the editor');
      const got = await page.js(() => {
        const px = (sel) => parseFloat(getComputedStyle(document.querySelector(sel)).fontSize);
        const anchor = (el) => getComputedStyle(el).overflowAnchor;
        return {
          composer: px('.chat__composer textarea'),
          editor: px('.message-edit textarea'),
          anchors: [document.documentElement, document.getElementById('main'),
            document.querySelector('.chat__messages'), document.querySelector('.message-edit textarea'),
            document.querySelector('.chat__composer textarea')].map(anchor),
        };
      });
      assert(got.composer >= 16, `the composer is ${got.composer}px`);
      assert(got.editor >= 16, `the message editor is ${got.editor}px`);
      assert(got.anchors.every((a) => a === 'none'), `overflow-anchor reads ${got.anchors.join(', ')}`);
    });

    // ---- still a phone-shaped, touch-only page from here on ------------------
    const closeEditor = () => page.js(() => {
      const cancel = [...document.querySelectorAll('.message-edit__buttons button')].find((b) => b.textContent.trim() === 'Cancel');
      cancel?.click();
    });
    const messagePosts = (from) => page.requests.slice(from).filter((r) => r.method === 'POST' && /\/messages$/.test(r.url));

    // A software keyboard has no Shift+Enter, so on touch Return is a newline
    // and Send is the button (owner, 2026-11-24).
    await suite.check('touch: iPhone 17 Pro Paste controls clear 44px touch floor and stage via navigator.clipboard.read()', async () => {
      const models = (await api('GET', '/v1/models')).data ?? [];
      const activeRow = models.find((m) => m.id === MODEL);
      const touchPreset = await api('POST', '/v1/presets', {
        name: 'E2E Touch Paste Preset',
        system_prompt: 'Touch preset.',
      });
      try {
        // Install mock navigator.clipboard.read returning a PNG ClipboardItem
        await page.js((b64) => {
          const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
          const pngBlob = new Blob([bytes], { type: 'image/png' });
          window.__origClipboardRead = navigator.clipboard?.read;
          const mockRead = async () => [{
            types: ['image/png'],
            getType: async () => pngBlob,
          }];
          if (navigator.clipboard) {
            try {
              navigator.clipboard.read = mockRead;
            } catch {
              Object.defineProperty(navigator, 'clipboard', {
                configurable: true,
                value: { read: mockRead },
              });
            }
          }
        }, PNG_1PX);

        // 1. Open editor in convA (already open from previous touch check)
        if (activeRow?.capabilities?.includes('vision')) {
          const editBtnMetrics = await page.js(() => {
            const pasteBtn = document.querySelector('.message-edit__paste');
            if (!pasteBtn) return null;
            const r = pasteBtn.getBoundingClientRect();
            return { height: r.height, width: r.width };
          });
          assert(editBtnMetrics && editBtnMetrics.height >= 44,
            `expected .message-edit__paste >= 44px on iPhone 17 Pro, got ${JSON.stringify(editBtnMetrics)}`);
          await page.js(() => document.querySelector('.message-edit__paste')?.click());
          await page.waitFor(() => document.querySelectorAll('.message-edit__attach .attach-thumb').length === 1,
            'touch Paste button staged image in message editor');
        }
        await closeEditor();

        // 2. Check #/presets on iPhone 17 Pro (402x874)
        await route(page, 'presets');
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E Touch Paste Preset"]')),
          'touch preset card');
        await page.js(() => {
          const card = document.querySelector('.preset-card[data-name="E2E Touch Paste Preset"]');
          [...(card?.querySelectorAll('button') ?? [])].find((b) => b.textContent.trim() === 'Edit')?.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.preset-edit .sysprompt__paste-media')),
          'touch preset Paste image button');
        const presetTouch = await page.js(() => {
          const addR = document.querySelector('.preset-edit .sysprompt__add-media')?.getBoundingClientRect();
          const pasteR = document.querySelector('.preset-edit .sysprompt__paste-media')?.getBoundingClientRect();
          return {
            vw: window.innerWidth,
            scrollWidth: document.documentElement.scrollWidth,
            addH: addR?.height ?? 0,
            pasteH: pasteR?.height ?? 0,
          };
        });
        assert(presetTouch.scrollWidth <= presetTouch.vw,
          `presets horizontal overflow on iPhone 17 Pro: ${presetTouch.scrollWidth} > ${presetTouch.vw}`);
        assert(presetTouch.addH >= 44 && presetTouch.pasteH >= 44,
          `expected >= 44px preset system-media buttons on touch, got ${JSON.stringify(presetTouch)}`);
        await page.js(() => document.querySelector('.preset-edit .sysprompt__paste-media')?.click());
        await page.waitFor(() => document.querySelectorAll('.preset-edit .sysprompt__thumb img').length === 1,
          'touch Paste image button staged thumbnail in preset editor');
        await clickText(page, '.preset-edit__buttons button', 'Cancel');
      } finally {
        await page.js(() => {
          if (window.__origClipboardRead && navigator.clipboard) {
            try { navigator.clipboard.read = window.__origClipboardRead; } catch { /* ignore */ }
          }
          delete window.__origClipboardRead;
        }).catch(() => {});
        await api('DELETE', `/v1/presets/${touchPreset.id}`).catch(() => {});
        await route(page, 'chat');
        await selectConv(page, convA);
      }
    });

    await suite.check('touch: Return in the composer is a newline and sends nothing', async () => {
      await closeEditor();
      await typeComposer(page, 'line one');
      await page.js(() => {
        const box = document.querySelector('.chat__composer textarea');
        box.focus();
        box.setSelectionRange(box.value.length, box.value.length);
      });
      const mark = page.requests.length;
      await page.press('Enter');
      await page.waitFor(() => document.querySelector('.chat__composer textarea').value === 'line one\n', 'Return to add a line');
      assert(messagePosts(mark).length === 0, 'Return sent the message');
      await typeComposer(page, '');
    });

    // The open pane leaves a strip of the page showing, with Send in it. A tap
    // there used to close the pane AND press what was under the finger.
    await suite.check('touch: a tap beside the open conversation pane only closes it', async () => {
      await typeComposer(page, 'not to be sent');
      await page.js(() => document.querySelector('.chat__convs-toggle').click());
      await page.waitFor(() => document.querySelector('.chat').classList.contains('chat--convs-open'), 'the conversation pane to open');
      const drawerNewHit = await page.js(() => {
        const barBottom = document.getElementById('shell-bar')?.getBoundingClientRect().bottom ?? 0;
        const btn = document.querySelector('.chat__convs-head button');
        const r = btn?.getBoundingClientRect();
        if (!r) return null;
        const topEl = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return {
          barBottom,
          top: r.top,
          height: r.height,
          hit: topEl === btn || Boolean(btn.contains(topEl)),
          what: topEl?.id || topEl?.className || topEl?.tagName,
        };
      });
      assert(drawerNewHit && drawerNewHit.top >= drawerNewHit.barBottom - 1 && drawerNewHit.hit,
        `mobile Chats drawer New button obscured by #shell-bar: ${JSON.stringify(drawerNewHit)}`);
      const hit = await page.js(() => {
        const send = document.querySelector('.chat__composer .btn--primary').getBoundingClientRect();
        const x = send.left + send.width / 2;
        const y = send.top + send.height / 2;
        const top = document.elementFromPoint(x, y);
        return { x, y, inStrip: x > innerWidth * 0.8, isRoot: top === document.querySelector('.chat'), what: top?.className || top?.tagName };
      });
      if (!hit.inStrip) skip('Send is not inside the strip the pane leaves showing at this width');
      assert(hit.isRoot, `a tap there would land on "${hit.what}", not on the scrim`);
      const mark = page.requests.length;
      await page.js((x, y) => document.elementFromPoint(x, y).click(), hit.x, hit.y);
      await page.waitFor(() => !document.querySelector('.chat').classList.contains('chat--convs-open'), 'the pane to close');
      assert(messagePosts(mark).length === 0, 'the tap that closed the pane also sent the message');
      assert((await composerValue(page)) === 'not to be sent', 'the composer text changed');
      await typeComposer(page, '');

      // Direct one-tap New conversation button on the mobile chat bar
      const barNew = await page.js(() => {
        const btn = document.querySelector('.chat__new-btn');
        const r = btn?.getBoundingClientRect();
        if (!r) return null;
        const topEl = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return {
          width: r.width,
          height: r.height,
          hit: topEl === btn || Boolean(btn.contains(topEl)),
        };
      });
      assert(barNew && barNew.width >= 40 && barNew.height >= 40 && barNew.hit,
        `expected tappable mobile .chat__new-btn on bar, got ${JSON.stringify(barNew)}`);
      const beforeIds = new Set((await api('GET', '/v1/conversations')).conversations.map((c) => c.id));
      const prevConv = await page.js(() => {
        const el = document.querySelector('.conv-item--active');
        return {
          id: el?.dataset?.id ?? '',
          title: el?.querySelector('.conv-item__title')?.textContent ?? '',
        };
      });
      await page.js(() => document.querySelector('.chat__new-btn').click());
      await page.waitFor(
        (prev) => (document.querySelector('.conv-item--active')?.dataset?.id ?? '') !== prev,
        'mobile .chat__new-btn to create and select a new conversation',
        { args: [prevConv.id] },
      );
      const createdId = await page.js(() => document.querySelector('.conv-item--active')?.dataset?.id ?? '');
      assert(createdId && !beforeIds.has(createdId), `expected newly created conversation, got "${createdId}"`);
      // Restore active conversation so subsequent touch checks still see messages in the thread
      await selectConv(page, prevConv);
      await api('DELETE', `/v1/conversations/${createdId}`);
      await page.js((id) => document.querySelector(`.conv-item[data-id="${id}"]`)?.remove(), createdId);
    });

    // The small action buttons keep their size on screen and take taps over
    // the touch height: an invisible box above and below, so the thread loses
    // no room.
    await suite.check('touch: a message action takes a tap above and below its visible edge, at its old size', async () => {
      const hit = await page.js(() => {
        const btn = [...document.querySelectorAll('.message__actions button')].find((b) => b.textContent.trim() === 'Edit');
        if (!btn) return null;
        btn.scrollIntoView({ block: 'center' });
        const r = btn.getBoundingClientRect();
        const x = r.left + r.width / 2;
        const at = (y) => document.elementFromPoint(x, y) === btn;
        return {
          height: r.height,
          above: at(r.top - 6),
          below: at(r.bottom + 6),
          box: parseFloat(getComputedStyle(btn, '::after').height),
          touchHeight: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--ctrl-h-touch')),
        };
      });
      assert(hit, 'no Edit action on screen');
      assert(hit.above && hit.below, `a tap just outside the button misses it (above: ${hit.above}, below: ${hit.below})`);
      assert(hit.box >= hit.touchHeight, `the tap box is ${hit.box}px, under the touch height ${hit.touchHeight}px`);
      assert(hit.height < hit.touchHeight, `the button itself grew to ${hit.height}px`);
    });

    // A cold model's Load used to sit behind the readout line while the status
    // line said to press it.
    await suite.check('touch: Load shows without a tap when the chosen model is not loaded', async () => {
      if (!otherModel) skip('the server lists one chat model, so there is no cold one to choose');
      await chooseModel(page, otherModel);
      await page.waitFor(() => !document.querySelector('.chat__load-btn').hidden, 'Load to be offered for a model that is not loaded');
      const cold = await page.js(() => {
        const bar = document.querySelector('.chat__bar');
        const load = document.querySelector('.chat__load-btn');
        return {
          panelOpen: bar.classList.contains('chat__bar--panel-open'),
          strip: getComputedStyle(document.querySelector('.chat__bar-detail')).display,
          loadHeight: load.getBoundingClientRect().height,
        };
      });
      assert(!cold.panelOpen, 'the panel was already open, so this proves nothing');
      assert(cold.strip !== 'none' && cold.loadHeight > 0, `Load is offered but not on screen (strip display: ${cold.strip})`);
      await chooseModel(page, MODEL);
      await page.waitFor(() => document.querySelector('.chat__load-btn').hidden, 'Load to go away for the loaded model');
      const warm = await page.js(() => getComputedStyle(document.querySelector('.chat__bar-detail')).display);
      assert(warm === 'none', `the strip stays open (${warm}) with nothing to load`);
    });

    await suite.check('touch: chat readout stays single-line when collapsed and expands on tap', async () => {
      const result = await page.js(() => {
        const el = document.querySelector('.chat__readout');
        const panel = document.getElementById('chat-engine-panel');
        const origText = el.textContent;
        el.textContent = 'mlx · ctx 262k · cache 12.4k/24.8k · 63.1 tok/s · preset: Long Custom Preset Name · System prompt: Detailed instructions that would otherwise wrap across three lines on a phone';
        const csCollapsed = getComputedStyle(el);
        const lineHeight = parseFloat(csCollapsed.lineHeight) || 18;
        const collapsedRect = el.getBoundingClientRect();
        const collapsed = {
          expanded: el.getAttribute('aria-expanded'),
          whiteSpace: csCollapsed.whiteSpace,
          textOverflow: csCollapsed.textOverflow,
          height: collapsedRect.height,
          lineHeight,
          overflows: el.scrollWidth > el.clientWidth,
        };
        el.click();
        const csExpanded = getComputedStyle(el);
        const expanded = {
          expanded: el.getAttribute('aria-expanded'),
          whiteSpace: csExpanded.whiteSpace,
          height: el.getBoundingClientRect().height,
          panelVisible: !panel.hidden,
        };
        el.click();
        const afterClose = {
          expanded: el.getAttribute('aria-expanded'),
          height: el.getBoundingClientRect().height,
        };
        el.textContent = origText;
        return { collapsed, expanded, afterClose };
      });
      assert(result.collapsed.expanded === 'false', `expected readout collapsed, got ${result.collapsed.expanded}`);
      assert(result.collapsed.whiteSpace === 'nowrap', `expected nowrap when collapsed, got ${result.collapsed.whiteSpace}`);
      assert(result.collapsed.textOverflow === 'ellipsis', `expected ellipsis when collapsed, got ${result.collapsed.textOverflow}`);
      assert(result.collapsed.overflows, 'long test string did not overflow horizontally on phone width');
      assert(
        result.collapsed.height <= Math.ceil(result.collapsed.lineHeight * 1.8) + 12,
        `collapsed readout wrapped past 1 line (${result.collapsed.height}px vs lineHeight ${result.collapsed.lineHeight}px)`,
      );
      assert(result.expanded.expanded === 'true' && result.expanded.panelVisible, 'tapping readout did not expand details');
      assert(result.expanded.whiteSpace === 'normal', `expected wrapped readout when expanded, got ${result.expanded.whiteSpace}`);
      assert(result.expanded.height > result.collapsed.height, 'expanded readout did not reveal wrapped lines');
      assert(result.afterClose.expanded === 'false' && result.afterClose.height <= result.collapsed.height + 1, 'second tap did not collapse readout back to 1 line');
    });

    await suite.check('audio playground & chat voice mode: prosody sliders, instruct-omit rule, ANE STT, and iPhone layout', async () => {
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      await page.js(() => {
        const realFetch = window.fetch.bind(window);
        window.__audioOrigFetch = realFetch;
        window.__audioCapturedSpeech = [];
        const mockTts = {
          id: 'e2e-qwen3-tts-customvoice',
          provider: 'mlx',
          capabilities: ['tts', 'tts_streaming', 'voice_cloning', 'tts_instruct', 'tts_prosody'],
          engine: {
            runtime: { value: 'mlx-audio' },
            audio: {
              kind: 'tts',
              architecture: 'qwen3_tts',
              tts_model_type: 'custom_voice',
              speaker_encoder_source: 'sidecar',
              sample_rate: 24000,
              channels: 1,
              supported_formats: ['pcm', 'wav'],
              supports_streaming_pcm: true,
              supports_ref_audio: true,
              supports_instruct: true,
              supports_prosody: true,
              prosody_source: 'sidecar',
              prosody_axes: ['warm', 'whisper', 'urgent'],
              builtin_voices: ['aiden', 'serena'],
              registered_voices: ['clone_narrator'],
              voices: ['aiden', 'serena', 'clone_narrator'],
              limits: {
                max_input_chars: 8192,
                max_instruct_chars: 512,
                max_prosody_axes: 16,
                prosody_weight_min: -2.0,
                prosody_weight_max: 2.0,
              },
            },
          },
        };
        const mockStt = {
          id: 'e2e-cohere-nano-ane',
          provider: 'mlx',
          capabilities: ['stt'],
          engine: {
            runtime: { value: 'coreai-ane' },
            audio: {
              kind: 'stt',
              architecture: 'coreai_cohere_asr_v2',
              compute: 'ane',
              sample_rate: 16000,
              channels: 1,
              supported_formats: ['wav'],
            },
          },
        };
        window.fetch = async (url, init) => {
          const u = String(url);
          if (u.endsWith('/v1/models') && (!init?.method || init.method === 'GET')) {
            const resp = await realFetch(url, init);
            const data = await resp.json();
            return new Response(
              JSON.stringify({ ...data, data: [mockTts, mockStt, ...(data.data ?? [])] }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            );
          }
          if (u.endsWith('/v1/audio/speech') && init?.method === 'POST') {
            const body = JSON.parse(init.body);
            window.__audioCapturedSpeech.push(body);
            // Minimal valid 44-byte WAV header for Render WAV check
            const wav = new Uint8Array(48);
            wav.set([0x52, 0x49, 0x46, 0x46, 40, 0, 0, 0, 0x57, 0x41, 0x56, 0x45], 0);
            return new Response(wav, {
              status: 200,
              headers: {
                'Content-Type': 'audio/wav',
                'X-Audio-Sample-Rate': '24000',
                'X-Audio-Channels': '1',
                'X-Audio-Voice-Cache': 'prefix_hit',
                'X-Request-ID': 'e2e-tts-req',
              },
            });
          }
          return realFetch(url, init);
        };
      });

      try {
        await page.js(async () => {
          const { server } = await import('/core/server.js');
          await server.getModels({ force: true });
        });
        await route(page, 'audio');
        const audioInfo = await page.js(async () => {
          const modelSel = document.getElementById('audio-tts-model');
          if (modelSel && modelSel.value !== 'e2e-qwen3-tts-customvoice') {
            modelSel.value = 'e2e-qwen3-tts-customvoice';
            modelSel.dispatchEvent(new Event('change', { bubbles: true }));
          }
          const optgroups = [...document.querySelectorAll('#audio-tts-voice optgroup')].map((g) => g.label);
          const sliders = [...document.querySelectorAll('#audio-prosody-warm, #audio-prosody-whisper, #audio-prosody-urgent')];
          const instruct = document.getElementById('audio-tts-instruct');
          instruct.value = 'Cheerful tone';
          instruct.dispatchEvent(new Event('input', { bubbles: true }));

          // Slide whisper to +1.10 -> instruct-omission hint appears
          const whisper = document.getElementById('audio-prosody-whisper');
          whisper.value = '1.1';
          whisper.dispatchEvent(new Event('input', { bubbles: true }));
          const noteVisible = !document.querySelector('.audio__note')?.hidden;

          // Enable prosody_end trajectory and set urgent end = 0.85
          const endToggle = document.getElementById('audio-prosody-end-toggle');
          endToggle.checked = true;
          endToggle.dispatchEvent(new Event('change', { bubbles: true }));
          const endUrgent = document.getElementById('audio-prosody-end-urgent');
          endUrgent.value = '0.85';
          endUrgent.dispatchEvent(new Event('input', { bubbles: true }));

          // Click Render WAV and verify strict wire payload + X-Audio-Voice-Cache readout
          const wavBtn = [...document.querySelectorAll('.audio-page button')]
            .find((b) => b.textContent.trim() === 'Render WAV');
          wavBtn.click();
          await new Promise((r) => setTimeout(r, 80));
          const telemetry = document.querySelector('.audio__telemetry')?.textContent || '';

          // Built-in speaker collision guard on Named Voices form
          const nameInput = document.getElementById('audio-voice-name');
          nameInput.value = 'Serena';
          document.querySelector('.audio__voice-form').dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
          const builtInGuardInvalid = nameInput.getAttribute('aria-invalid') === 'true';

          // Switch to STT tab and verify ANE badge
          const sttTab = [...document.querySelectorAll('.audio__tab')].find((b) => b.textContent.trim() === 'Speech-to-Text');
          sttTab.click();
          const sttBadges = [...document.querySelectorAll('.audio__pane:not([hidden]) .audio__badge')].map((b) => b.textContent.trim());

          // Switch back to TTS tab for iPhone touch check
          const ttsTab = [...document.querySelectorAll('.audio__tab')].find((b) => b.textContent.trim() === 'Text-to-Speech');
          ttsTab.click();

          return {
            optgroups,
            sliderCount: sliders.length,
            noteVisible,
            telemetry,
            builtInGuardInvalid,
            sttBadges,
            captured: window.__audioCapturedSpeech,
          };
        });

        assert(audioInfo.optgroups.join(',') === 'Built-in speakers,Registered voices',
          `expected separate Built-in/Registered optgroups, got ${JSON.stringify(audioInfo.optgroups)}`);
        assert(audioInfo.sliderCount === 3, `expected 3 prosody sliders, got ${audioInfo.sliderCount}`);
        assert(audioInfo.noteVisible, 'expected instruct-omission hint when prosody is active');
        assert(audioInfo.telemetry.includes('cache: prefix_hit'),
          `expected X-Audio-Voice-Cache readout, got "${audioInfo.telemetry}"`);
        assert(audioInfo.builtInGuardInvalid, 'expected built-in speaker collision to mark voice name invalid');
        assert(audioInfo.sttBadges.includes('ANE'), `expected ANE badge on STT tab, got ${JSON.stringify(audioInfo.sttBadges)}`);
        assert(audioInfo.captured.length === 1, `expected 1 speech POST, got ${audioInfo.captured.length}`);
        assert(!('instruct' in audioInfo.captured[0]), `expected instruct omitted when prosody active: ${JSON.stringify(audioInfo.captured[0])}`);
        assert(audioInfo.captured[0].prosody?.whisper === 1.1 && audioInfo.captured[0].prosody_end?.urgent === 0.85,
          `unexpected prosody payload: ${JSON.stringify(audioInfo.captured[0])}`);

        // Touch layout check on #/audio (iPhone 17 Pro viewport + 13px root floor)
        await page.emulate({ width: 402, height: 874, scale: 3, touch: true });
        await page.js(() => { document.documentElement.style.fontSize = '13px'; });
        const touchMetrics = await page.js(() => ({
          vw: window.innerWidth,
          scrollWidth: document.documentElement.scrollWidth,
          selectPx: parseFloat(getComputedStyle(document.getElementById('audio-tts-model')).fontSize),
          textareaPx: parseFloat(getComputedStyle(document.getElementById('audio-tts-text')).fontSize),
          speakBtnH: document.querySelector('.audio__actions .btn--primary')?.getBoundingClientRect().height ?? 0,
        }));
        assert(touchMetrics.scrollWidth <= touchMetrics.vw,
          `#/audio horizontal overflow on phone: ${touchMetrics.scrollWidth} > ${touchMetrics.vw}`);
        assert(touchMetrics.selectPx >= 16 && touchMetrics.textareaPx >= 16,
          `#/audio inputs fell below 16px iOS zoom floor: ${JSON.stringify(touchMetrics)}`);
        assert(touchMetrics.speakBtnH >= 44, `#/audio primary button < 44px on touch (${touchMetrics.speakBtnH}px)`);

        // Verify Chat Voice Mode controls appear when STT + TTS models are served
        await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
        await page.js(() => { document.documentElement.style.fontSize = ''; });
        await route(page, 'chat');
        const chatVoice = await page.js(() => {
          const micBtn = document.querySelector('.chat__composer button[aria-label="Dictate message"]');
          const speakBtns = document.querySelectorAll('.message__speak-btn').length;
          document.querySelector('#shell-gear-btn')?.click();
          document.getElementById('drawer-tab-voice')?.click();
          const voicePanel = document.querySelector('.chat-voice-panel');
          if (voicePanel && 'open' in voicePanel) voicePanel.open = true;
          const titleCls = voicePanel?.querySelector('.cfg-section__title')?.className ?? '';
          const ephemeralNote = voicePanel?.querySelector('.chat-voice-panel__ephemeral')?.textContent ?? '';
          const fieldHeights = [...(voicePanel?.querySelectorAll('.audio__field') ?? [])]
            .map((f) => Math.round(f.getBoundingClientRect().height));
          document.querySelector('.drawer__close')?.click();
          return {
            micVisible: Boolean(micBtn && !micBtn.hidden),
            speakBtns,
            hasVoiceDrawer: Boolean(voicePanel),
            titleCls,
            ephemeralNote,
            fieldHeights,
          };
        });
        assert(chatVoice.micVisible, 'expected composer Mic button visible when STT model is served');
        assert(chatVoice.hasVoiceDrawer, 'expected Voice (STT / TTS) section in Chat settings drawer');
        assert(chatVoice.titleCls.includes('cfg-section__title'),
          `expected Voice title to use cfg-section__title, got "${chatVoice.titleCls}"`);
        assert(chatVoice.ephemeralNote.toLowerCase().includes('ephemeral'),
          `expected Voice drawer ephemeral-audio notice, got "${chatVoice.ephemeralNote}"`);
        assert(chatVoice.fieldHeights.length > 0 && chatVoice.fieldHeights.every((h) => h > 0 && h < 110),
          `expected compact Voice drawer fields (<110px), got ${JSON.stringify(chatVoice.fieldHeights)}`);
      } finally {
        await page.js(async () => {
          if (window.__audioOrigFetch) {
            window.fetch = window.__audioOrigFetch;
            delete window.__audioOrigFetch;
          }
          delete window.__audioCapturedSpeech;
          const { server } = await import('/core/server.js');
          await server.getModels({ force: true }).catch(() => {});
        });
      }
    });

    await suite.check('v4 applet shell: switcher filter, keepAlive audio, and touch targets', async () => {
      await route(page, 'chat');
      // Open switcher via top-bar pill, filter to Perf, press Enter to jump.
      await page.js(() => document.getElementById('shell-switcher-btn').click());
      await page.waitFor(() => Boolean(document.getElementById('applet-switcher')?.open), 'applet switcher to open');
      await page.js(() => {
        const input = document.getElementById('switcher-search');
        input.value = 'Performance';
        input.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await page.press('Enter');
      await page.waitFor(() => document.getElementById('main').dataset.mounted === 'perf', 'switcher Enter to mount perf');
      const switcherClosed = await page.js(() => !document.getElementById('applet-switcher')?.open);
      assert(switcherClosed, 'applet switcher stayed open after selecting Perf');
      const barTitle = await page.js(() => document.getElementById('shell-switcher-applet')?.textContent?.trim());
      assert(barTitle === 'Perf', `expected top-bar applet label "Perf", got "${barTitle}"`);

      // Audio is keepAlive: editing its textarea survives switching to Perf and back.
      await route(page, 'audio');
      await page.js(() => {
        const ta = document.getElementById('audio-tts-text');
        if (ta) ta.value = 'keepAlive survives applet switch';
      });
      await route(page, 'perf');
      await route(page, 'audio');
      const preserved = await page.js(() => document.getElementById('audio-tts-text')?.value ?? '');
      assert(preserved === 'keepAlive survives applet switch',
        `expected keepAlive audio textarea to survive switch, got "${preserved}"`);

      // iPhone 17 Pro touch layout check on the unified #shell-bar.
      await page.emulate({ width: 390, height: 844, scale: 3, touch: true });
      const barMetrics = await page.js(() => {
        const rect = (id) => document.getElementById(id)?.getBoundingClientRect();
        const sw = rect('shell-switcher-btn');
        const gear = rect('shell-gear-btn');
        const qn = document.getElementById('shell-quick-nav');
        return {
          vw: window.innerWidth,
          scrollWidth: document.documentElement.scrollWidth,
          switcherH: Math.round(sw?.height ?? 0),
          gearH: Math.round(gear?.height ?? 0),
          gearW: Math.round(gear?.width ?? 0),
          quickNavDisplayOnPhone: qn ? getComputedStyle(qn).display : 'none',
        };
      });
      assert(barMetrics.scrollWidth <= barMetrics.vw,
        `v4 shell overflowed horizontally on 390px phone: ${barMetrics.scrollWidth} > ${barMetrics.vw}`);
      assert(barMetrics.switcherH >= 44 && barMetrics.gearH >= 44 && barMetrics.gearW >= 44,
        `shell top-bar touch controls < 44px: ${JSON.stringify(barMetrics)}`);
      assert(barMetrics.quickNavDisplayOnPhone === 'none',
        `expected desktop quick-nav hidden on 390px phone, got ${barMetrics.quickNavDisplayOnPhone}`);
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      const desktopQuickNav = await page.js(() => ({
        display: getComputedStyle(document.getElementById('shell-quick-nav')).display,
        count: document.querySelectorAll('#shell-quick-nav .shell-quick-nav__link').length,
      }));
      assert(desktopQuickNav.display === 'flex' && desktopQuickNav.count >= 8,
        `expected desktop quick-nav visible with >=8 applets, got ${JSON.stringify(desktopQuickNav)}`);
    });

    await suite.check('/loom spatial workbench mounts 50/50 split, switches views/lenses, and runs live Fork', async () => {
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      await page.js(() => { location.href = '/loom'; });
      await page.waitFor(
        () => document.getElementById('loom-main')?.dataset?.mounted === 'loom',
        '/loom to finish mounting',
      );
      const info = await page.js(() => {
        const opts = [...document.querySelectorAll('.loom-model-select option')].map((o) => o.value);
        const tabs = [...document.querySelectorAll('#loom-header-center .loom-seg__btn')].map((b) => b.dataset.substrate);
        const header = document.querySelector('.loom-header').getBoundingClientRect();
        const main = document.getElementById('loom-main').getBoundingClientRect();
        const left = document.querySelector('.loom-left').getBoundingClientRect();
        const right = document.querySelector('.loom-right').getBoundingClientRect();
        const stageHidden = document.querySelector('.loom-stage-dock').hidden;
        const modeStripRawHidden = document.querySelector('.loom-mode-strip').hidden;

        // Switch mode to Slot (tuple) and back to Weave (raw)
        document.querySelector('.loom-seg__btn[data-substrate="tuple"]')?.click();
        const slots = document.querySelectorAll('.loom-slot').length;
        document.querySelector('.loom-seg__btn[data-substrate="raw"]')?.click();
        const modeStripAfterRaw = document.querySelector('.loom-mode-strip').hidden;

        // Switch Left Pane to Canvas and verify SVG + node card rendered, then back to Tree
        document.querySelector('.loom-pane-tab[data-left-tab="canvas"]')?.click();
        const canvasNodes = document.querySelectorAll('.loom-cnode').length;
        const canvasSvg = Boolean(document.querySelector('.loom-canvas-edges'));
        document.querySelector('.loom-pane-tab[data-left-tab="tree"]')?.click();

        // Open Arm 2 Lens popover (default Fork count is x2)
        const arm2Pill = document.querySelector('[data-arm-pill="2"]');
        const arm2Text = arm2Pill?.textContent?.trim() || '';
        arm2Pill?.click();
        const arm2Open = Boolean(document.getElementById('loom-arm-popover-2')?.matches(':popover-open'));
        document.getElementById('loom-arm-popover-2')?.hidePopover?.();

        return {
          opts: opts.length,
          tabs,
          slots,
          stageHidden,
          modeStripRawHidden,
          modeStripAfterRaw,
          canvasNodes,
          canvasSvg,
          arm2Text,
          arm2Open,
          vw: window.innerWidth,
          header: { width: header.width, height: header.height, bottom: header.bottom },
          main: { top: main.top, width: main.width },
          left: { width: left.width, right: left.right },
          right: { width: right.width, left: right.left },
        };
      });
      assert(info.opts >= 1, 'expected at least one model in /loom selector');
      assert(info.tabs.join(',') === 'raw,voices,tuple', `unexpected substrates: ${info.tabs.join(',')}`);
      assert(info.stageHidden, 'visual stage dock should take 0px (hidden) when text-only');
      assert(info.modeStripRawHidden && info.modeStripAfterRaw, 'mode strip should hide in Weave/Raw mode');
      assert(info.slots === 3, `expected 3 tuple slots in Slot mode, got ${info.slots}`);
      assert(info.canvasSvg && info.canvasNodes >= 1, `expected Canvas SVG and >=1 node card, got svg=${info.canvasSvg} nodes=${info.canvasNodes}`);
      assert(/Arm 2:/.test(info.arm2Text) && info.arm2Open, `expected Arm 2 lens popover to open, got text="${info.arm2Text}" open=${info.arm2Open}`);
      assert(info.header.width >= info.vw * 0.9, `expected full-width top header, got ${info.header.width}px vs ${info.vw}px`);
      assert(info.header.height > 32 && info.header.height < 80, `expected slim top header bar, got ${info.header.height}px`);
      assert(info.main.top >= info.header.bottom - 1, `expected #loom-main below header (${info.main.top} < ${info.header.bottom})`);
      assert(info.left.width >= 400 && info.right.width >= 400 && info.right.left >= info.left.right - 2,
        `expected 50/50 spatial split, got left=${JSON.stringify(info.left)} right=${JSON.stringify(info.right)}`);

      // Type directly into the live inline-flow prose surface (no bottom chat composer!) and run Fork x1
      await page.js((m) => {
        const sel = document.querySelector('.loom-model-select');
        if (sel && [...sel.options].some((o) => o.value === m)) {
          sel.value = m;
          sel.dispatchEvent(new Event('change', { bubbles: true }));
        }
        document.querySelector('[data-fork-count="1"]')?.click();
        const tail = document.querySelector('.loom-tail');
        tail.textContent = 'By the third week of the quarantine, the harbormaster';
        tail.dispatchEvent(new Event('input', { bubbles: true }));
        document.querySelector('.loom-fork-btn')?.click();
      }, MODEL);

      await page.waitFor(
        () => {
          const anc = document.querySelector('.loom-seg-anc');
          const tail = document.querySelector('.loom-tail');
          const btn = document.querySelector('.loom-fork-btn');
          return Boolean(
            anc
            && anc.textContent.includes('harbormaster')
            && tail
            && tail.textContent.trim().length > 0
            && btn?.textContent?.trim() === 'Fork',
          );
        },
        '/loom live Fork x1 to stream inline continuation',
      );

      // Verify armedConfirm on Delete and New weave (DESIGN.md §7 two-tap destructive confirm)
      const confirmCheck = await page.js(() => {
        const delBtn = document.querySelector('[data-action="delete-active"]');
        delBtn?.click();
        const delArmed = delBtn?.textContent?.trim() === 'Delete?' && delBtn?.classList.contains('btn--armed');
        const rowsAfterArm = document.querySelectorAll('.loom-trow').length;
        delBtn?.click();
        const rowsAfterConfirm = document.querySelectorAll('.loom-trow').length;

        // Open Weaves popover and test two-tap armedConfirm on New weave
        document.querySelector('.loom-weave-trigger')?.click();
        const newBtn = [...document.querySelectorAll('#loom-weaves-popover button')]
          .find((b) => b.textContent.trim() === 'New weave');
        newBtn?.click();
        const newArmed = newBtn?.textContent?.trim() === 'New weave?' && newBtn?.classList.contains('btn--armed');
        newBtn?.click();
        const startersVisible = !document.querySelector('.loom-starters')?.hidden;
        const tailAfterNew = document.querySelector('.loom-tail')?.textContent || '';
        return { delArmed, rowsAfterArm, rowsAfterConfirm, newArmed, startersVisible, tailAfterNew };
      });
      assert(confirmCheck.delArmed && confirmCheck.rowsAfterArm >= 2 && confirmCheck.rowsAfterConfirm === 1,
        `expected Delete to arm then delete generated branch: ${JSON.stringify(confirmCheck)}`);
      assert(confirmCheck.newArmed && confirmCheck.startersVisible && confirmCheck.tailAfterNew === '',
        `expected New weave to arm then reset to empty starters: ${JSON.stringify(confirmCheck)}`);
    });

    await suite.check('touch: /loom fits iPhone 17 Pro viewport, clears 16px zoom floor, and switches Write/Explore', async () => {
      await page.emulate({ width: 402, height: 874, scale: 3, touch: true });
      await page.reload();
      await page.waitFor(
        () => document.getElementById('loom-main')?.dataset?.mounted === 'loom',
        '/loom to finish mounting at iPhone 17 Pro size',
      );
      await page.js(() => { document.documentElement.style.fontSize = '13px'; });

      const metrics = await page.js(() => {
        const px = (sel) => {
          const el = document.querySelector(sel);
          return el ? parseFloat(getComputedStyle(el).fontSize) : null;
        };
        const rect = (sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return { top: r.top, bottom: r.bottom, left: r.left, right: r.right, width: r.width, height: r.height };
        };

        // Measure default Weave inputs + inline editable tail
        const titlePx = px('.loom-title-input');
        const modelPx = px('.loom-model-select');
        const tailPx = px('.loom-tail');

        // Switch to Slot and Voices to measure their inputs too
        document.querySelector('.loom-seg__btn[data-substrate="tuple"]')?.click();
        const slotPx = px('.loom-slot__input');
        document.querySelector('.loom-seg__btn[data-substrate="voices"]')?.click();
        const voicePx = px('.loom-voice-input');
        document.querySelector('.loom-seg__btn[data-substrate="raw"]')?.click();

        const docRect = rect('.loom-doc');
        const actionRect = rect('.loom-actionbar');
        const weaveTriggerRect = rect('.loom-weave-trigger');
        const phoneGearRect = rect('#shell-gear-btn');
        const forkBtnRect = rect('.loom-fork-btn');
        const phoneExploreBtnRect = rect('[data-phone-pane="explore"]');

        const leftInWrite = getComputedStyle(document.querySelector('.loom-left')).display;
        const rightInWrite = getComputedStyle(document.querySelector('.loom-right')).display;

        // Open Weaves popover and verify its 3 actions
        document.querySelector('.loom-weave-trigger')?.click();
        const weavesPop = document.getElementById('loom-weaves-popover');
        const weavesOpen = Boolean(weavesPop?.matches(':popover-open'));
        const weavesItems = [...weavesPop.querySelectorAll('.loom-popover__actions button')].map((b) => b.textContent.trim());
        weavesPop?.hidePopover?.();

        // Switch Phone Companion to Explore and back to Write
        document.querySelector('[data-phone-pane="explore"]')?.click();
        const leftInExplore = getComputedStyle(document.querySelector('.loom-left')).display;
        const rightInExplore = getComputedStyle(document.querySelector('.loom-right')).display;
        document.querySelector('[data-phone-pane="write"]')?.click();
        const leftBackToWrite = getComputedStyle(document.querySelector('.loom-left')).display;

        return {
          vw: window.innerWidth,
          vh: window.innerHeight,
          scrollWidth: document.documentElement.scrollWidth,
          titlePx,
          modelPx,
          tailPx,
          slotPx,
          voicePx,
          docRect,
          actionRect,
          weaveTriggerRect,
          phoneGearRect,
          forkBtnRect,
          phoneExploreBtnRect,
          weavesOpen,
          weavesItems,
          leftInWrite,
          rightInWrite,
          leftInExplore,
          rightInExplore,
          leftBackToWrite,
          docAnchor: getComputedStyle(document.querySelector('.loom-doc')).overflowAnchor,
          treeAnchor: getComputedStyle(document.querySelector('.loom-tree-view')).overflowAnchor,
          compareAnchor: getComputedStyle(document.querySelector('.loom-compare-view')).overflowAnchor,
        };
      });

      assert(metrics.scrollWidth <= metrics.vw, `horizontal overflow on iPhone 17 Pro: scrollWidth=${metrics.scrollWidth} > vw=${metrics.vw}`);
      for (const [name, val] of [
        ['title', metrics.titlePx],
        ['modelSelect', metrics.modelPx],
        ['inlineTail', metrics.tailPx],
        ['tupleSlot', metrics.slotPx],
        ['voiceInput', metrics.voicePx],
      ]) {
        assert(val !== null && val >= 16, `/loom ${name} font-size is ${val}px (< 16px iOS zoom floor)`);
      }
      assert(metrics.docRect.height >= 360, `expected roomy document height on iPhone 17 Pro (>= 360px), got ${metrics.docRect.height}px`);
      assert(metrics.actionRect.bottom <= metrics.vh + 1, `actionbar clipped below viewport (${metrics.actionRect.bottom} > ${metrics.vh})`);
      assert(metrics.weaveTriggerRect.height >= 44 && metrics.phoneGearRect.height >= 44 && metrics.forkBtnRect.height >= 44,
        `touch controls must be >= 44px (weaves=${metrics.weaveTriggerRect.height}, gear=${metrics.phoneGearRect.height}, fork=${metrics.forkBtnRect.height})`);
      assert(metrics.phoneExploreBtnRect.height >= 44, `phone switch button < 44px (${metrics.phoneExploreBtnRect.height}px)`);
      assert(metrics.weavesOpen && metrics.weavesItems.join(',') === 'Save weave,New weave,Import .loom.json…,Export .loom.json',
        `unexpected Weaves popover: open=${metrics.weavesOpen} items=${JSON.stringify(metrics.weavesItems)}`);
      assert(metrics.leftInWrite === 'none' && metrics.rightInWrite === 'flex',
        `Write phone mode should hide left pane cleanly (left=${metrics.leftInWrite} right=${metrics.rightInWrite})`);
      assert(metrics.leftInExplore === 'flex' && metrics.rightInExplore === 'none',
        `Explore phone mode should show left pane cleanly (left=${metrics.leftInExplore} right=${metrics.rightInExplore})`);
      assert(metrics.leftBackToWrite === 'none', `returning to Write did not hide left pane (${metrics.leftBackToWrite})`);
      assert(metrics.docAnchor === 'none' && metrics.treeAnchor === 'none' && metrics.compareAnchor === 'none',
        `expected overflow-anchor: none on scrollers, got doc=${metrics.docAnchor} tree=${metrics.treeAnchor} compare=${metrics.compareAnchor}`);
    });

    await suite.check('v4 applets: Loom keepAlive survives switch & Anatomy mounts live captures on desktop + phone', async () => {
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      await page.js(() => { document.documentElement.style.fontSize = ''; });
      await route(page, 'loom');
      await page.js(() => {
        const tail = document.querySelector('.loom-tail');
        if (tail) {
          tail.textContent = 'Loom keepAlive weave state';
          tail.dispatchEvent(new Event('input', { bubbles: true }));
        }
      });

      // Jump to Anatomy via hash and confirm live capture renders
      await route(page, 'anatomy');
      const anat = await page.js(() => {
        const runs = [...document.querySelectorAll('[data-ref="select-run"] option')].map((o) => o.value).filter(Boolean);
        const toks = document.querySelectorAll('.anat-tok');
        if (toks.length > 1) toks[1].click();
        const badge = document.querySelector('[data-ref="inspector-badge"]')?.textContent?.trim() ?? '';
        const svgs = document.querySelectorAll('.applet[data-applet="anatomy"] svg.chart-svg').length;
        // Switch circuits tab to Routed Experts
        const expTab = document.querySelector('[role="tab"][data-tab="routed_experts"]');
        expTab?.click();
        const expRows = document.querySelectorAll('[data-ref="circuits-tbody"] tr').length;
        return { runsCount: runs.length, tokCount: toks.length, badge, svgs, expRows };
      });
      assert(anat.runsCount >= 1, `expected >=1 anatomy capture on disk, got ${anat.runsCount}`);
      assert(anat.tokCount > 0, `expected rendered .anat-tok chips, got ${anat.tokCount}`);
      assert(anat.badge.startsWith('#'), `expected inspector badge to show tapped token, got "${anat.badge}"`);
      assert(anat.svgs >= 4, `expected >=4 SVG charts in Anatomy, got ${anat.svgs}`);
      assert(anat.expRows >= 1, `expected Routed Experts rows in Circuits table, got ${anat.expRows}`);

      // Touch layout check on #/anatomy (iPhone 17 Pro width)
      await page.emulate({ width: 390, height: 844, scale: 3, touch: true });
      const anatTouch = await page.js(() => {
        const sel = document.querySelector('[data-ref="select-run"]');
        const peek = document.querySelector('[data-ref="peek-bar"]');
        const peekBtn = peek?.querySelector('.btn');
        const scroller = document.querySelector('.anatomy-scroll');
        const selStyle = sel ? getComputedStyle(sel) : null;
        return {
          vw: window.innerWidth,
          scrollWidth: document.documentElement.scrollWidth,
          paneOverflow: scroller ? scroller.scrollWidth - scroller.clientWidth : 0,
          selectPx: selStyle ? parseFloat(selStyle.fontSize) : 0,
          selectOverflow: selStyle ? selStyle.overflow : '',
          selectNowrap: selStyle ? selStyle.whiteSpace : '',
          peekDisplay: peek ? getComputedStyle(peek).display : 'none',
          peekBtnNowrap: peekBtn ? getComputedStyle(peekBtn).whiteSpace : '',
        };
      });
      assert(anatTouch.scrollWidth <= anatTouch.vw,
        `#/anatomy overflowed horizontally on phone: ${anatTouch.scrollWidth} > ${anatTouch.vw}`);
      assert(anatTouch.paneOverflow <= 1,
        `#/anatomy .anatomy-scroll overflowed horizontally by ${anatTouch.paneOverflow}px on phone`);
      assert(anatTouch.selectPx >= 16, `#/anatomy select < 16px zoom floor: ${anatTouch.selectPx}px`);
      assert(['hidden', 'clip'].includes(anatTouch.selectOverflow) && anatTouch.selectNowrap === 'nowrap',
        `#/anatomy select must clip/nowrap long titles, got overflow=${anatTouch.selectOverflow} whiteSpace=${anatTouch.selectNowrap}`);
      assert(anatTouch.peekDisplay === 'flex', `expected mobile Anatomy peek bar display=flex, got ${anatTouch.peekDisplay}`);
      assert(anatTouch.peekBtnNowrap === 'nowrap',
        `#/anatomy peek Inspect button must not wrap, got whiteSpace=${anatTouch.peekBtnNowrap}`);

      // Return to Loom and confirm keepAlive preserved the weave text
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      await route(page, 'loom');
      const loomPreserved = await page.js(() => document.querySelector('.loom-tail')?.textContent ?? '');
      assert(loomPreserved === 'Loom keepAlive weave state',
        `expected keepAlive Loom tail to survive switch, got "${loomPreserved}"`);
    });

    await suite.check('v4 Phase 3: Chat keepAlive, zero Loom/Chat sampler crosstalk, and cross-applet handoffs', async () => {
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      const p3Conv = await api('POST', '/v1/conversations', { title: 'Phase 3 Handoff Conv' });
      await api('POST', `/v1/conversations/${p3Conv.id}/messages`, { role: 'user', content: 'Open a noir scene.' });
      await api('POST', `/v1/conversations/${p3Conv.id}/messages`, { role: 'assistant', content: 'Rain tapped against the harbor warehouse glass.' });
      try {
        await route(page, 'chat');
        await selectConv(page, p3Conv);
        await page.waitFor(() => Boolean(document.querySelector('.message--assistant .message__branch-loom-btn')),
          'Branch in Loom button on assistant message');

        // 1. Set Chat temperature = 0.55 and keep composer draft text
        await page.js(() => { document.querySelector('#shell-gear-btn')?.click(); });
        await page.waitFor(() => Boolean(document.getElementById('set-temperature')), '#set-temperature in Chat drawer');
        await page.js(() => {
          const t = document.getElementById('set-temperature');
          t.value = '0.55';
          t.dispatchEvent(new Event('input', { bubbles: true }));
          t.dispatchEvent(new Event('change', { bubbles: true }));
          document.querySelector('.drawer__close')?.click();
        });
        await sleep(150);
        await typeComposer(page, 'keepAlive composer draft check');

        // 2. Switch to Loom and set Loom temperature = 1.40; verify Chat keeps 0.55 + draft
        await route(page, 'loom');
        await page.js(() => { document.querySelector('#shell-gear-btn')?.click(); });
        await page.waitFor(() => Boolean(document.getElementById('set-temperature')), '#set-temperature in Loom drawer');
        const loomTempBefore = await page.js(() => document.getElementById('set-temperature')?.value ?? '');
        assert(loomTempBefore !== '0.55', `Chat temperature leaked into Loom drawer: "${loomTempBefore}"`);
        await page.js(() => {
          const t = document.getElementById('set-temperature');
          t.value = '1.4';
          t.dispatchEvent(new Event('input', { bubbles: true }));
          t.dispatchEvent(new Event('change', { bubbles: true }));
          document.querySelector('.drawer__close')?.click();
        });
        await sleep(150);

        await route(page, 'chat');
        const chatState = await page.js(() => {
          const draft = document.querySelector('.chat__composer textarea')?.value ?? '';
          document.querySelector('#shell-gear-btn')?.click();
          return { draft };
        });
        await page.waitFor(() => Boolean(document.getElementById('set-temperature')), '#set-temperature after return to Chat');
        const chatTempAfter = await page.js(() => {
          const val = document.getElementById('set-temperature')?.value ?? '';
          document.querySelector('.drawer__close')?.click();
          return val;
        });
        assert(chatState.draft === 'keepAlive composer draft check',
          `expected Chat keepAlive composer draft preserved, got "${chatState.draft}"`);
        assert(chatTempAfter === '0.55',
          `expected Chat temperature 0.55 isolated from Loom's 1.4, got "${chatTempAfter}"`);

        // 3. Chat -> Loom "Branch in Loom" handoff on an assistant turn
        const branchSeed = await page.js(() => {
          const btn = document.querySelector('.message--assistant .message__branch-loom-btn');
          const bubbleText = btn?.closest('.message')?.querySelector('.message-content')?.textContent?.trim() ?? '';
          btn?.click();
          return bubbleText;
        });
        assert(branchSeed.includes('Rain tapped against the harbor warehouse glass.'),
          `unexpected branchSeed: "${branchSeed}"`);
        await page.waitFor(() => document.getElementById('main')?.dataset.mounted === 'loom', 'Branch in Loom -> #/loom');
        const loomTailAfterBranch = await page.js(() => document.querySelector('.loom-tail')?.textContent?.trim() ?? '');
        assert(loomTailAfterBranch.includes('Rain tapped against the harbor warehouse glass.'),
          `expected Loom tail to receive branched turn, got "${loomTailAfterBranch.slice(0, 80)}"`);

        // 4. Anatomy -> Chat "Send to Chat" handoff
        await route(page, 'anatomy');
        await page.waitFor(() => {
          const b = document.querySelector('[data-ref="btn-send-chat"]');
          return Boolean(b && !b.disabled);
        }, 'Anatomy Send to Chat button enabled');
        await page.js(() => { document.querySelector('[data-ref="btn-send-chat"]')?.click(); });
        await page.waitFor(() => document.getElementById('main')?.dataset.mounted === 'chat', 'Anatomy -> #/chat');
        const chatAfterAnatomy = await page.js(() => document.querySelector('.chat__composer textarea')?.value ?? '');
        assert(chatAfterAnatomy.includes('keepAlive composer draft check') && chatAfterAnatomy.length > 'keepAlive composer draft check'.length + 5,
          `expected Anatomy handoff to append prompt cleanly to existing Chat draft, got "${chatAfterAnatomy}"`);
        await page.js(() => {
          const ta = document.querySelector('.chat__composer textarea');
          if (ta) { ta.value = ''; ta.dispatchEvent(new Event('input', { bubbles: true })); }
        });
      } finally {
        await api('DELETE', `/v1/conversations/${p3Conv.id}`).catch(() => {});
      }
    });

    await suite.check('v4 Phase 4: Anatomy Live Capture runs real resident MLX capture, opens trace, and armed-deletes cleanly', async () => {
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      await route(page, 'anatomy');

      const statusRes = await api('GET', '/api/applets/anatomy/status');
      assert(Array.isArray(statusRes.resident_mlx_models), `unexpected anatomy status: ${JSON.stringify(statusRes)}`);
      assert(statusRes.resident_mlx_models.length >= 1,
        `expected resident ${MODEL} for live capture check, got ${JSON.stringify(statusRes)}`);

      await page.js(() => { document.querySelector('[data-ref="btn-live-capture"]')?.click(); });
      await page.waitFor(
        () => Boolean(document.querySelector('.capture-dialog[open]'))
          && !(document.querySelector('[data-ref="capture-residency"]')?.textContent ?? '').includes('Checking'),
        'Anatomy Live Capture modal to open and resolve resident MLX status',
      );

      const modalState = await page.js(() => {
        const dlg = document.querySelector('.capture-dialog');
        const sel = document.querySelector('[data-ref="capture-model"]');
        const submit = document.querySelector('[data-ref="capture-submit"]');
        const thinkVal = document.querySelector('[data-ref="capture-thinking"]')?.value;
        const det = document.querySelector('[data-ref="capture-contrast-details"]');
        if (det) det.open = true;
        const contrastVisible = Boolean(document.querySelector('[data-ref="capture-contrast"]')?.offsetHeight);
        if (det) det.open = false;
        return {
          open: Boolean(dlg?.open),
          options: [...(sel?.options || [])].map((o) => o.value).filter(Boolean),
          submitDisabled: Boolean(submit?.disabled),
          thinkVal,
          contrastVisible,
        };
      });
      assert(modalState.open, 'expected capture dialog to be open');
      assert(modalState.contrastVisible, 'expected optional contrast textarea to expand inside <details>');
      assert(modalState.options.includes(statusRes.resident_mlx_models[0].id),
        `expected resident MLX model in select, got ${JSON.stringify(modalState)}`);
      assert(!modalState.submitDisabled, 'expected Run Capture submit enabled when MLX model is resident');
      assert(modalState.thinkVal === '', `expected Auto (empty) thinking default, got "${modalState.thinkVal}"`);

      // Phone touch check while Live Capture dialog is open (iOS zoom floor + 44px buttons)
      await page.emulate({ width: 390, height: 844, scale: 3, touch: true });
      const phoneModal = await page.js(() => {
        const promptEl = document.querySelector('[data-ref="capture-prompt"]');
        const submitBtn = document.querySelector('[data-ref="capture-submit"]');
        const cancelBtn = document.querySelector('[data-ref="capture-cancel"]');
        return {
          vw: window.innerWidth,
          scrollWidth: document.documentElement.scrollWidth,
          promptPx: promptEl ? parseFloat(getComputedStyle(promptEl).fontSize) : 0,
          submitH: submitBtn?.getBoundingClientRect().height ?? 0,
          cancelH: cancelBtn?.getBoundingClientRect().height ?? 0,
        };
      });
      assert(phoneModal.scrollWidth <= phoneModal.vw,
        `capture dialog overflowed phone viewport: ${phoneModal.scrollWidth} > ${phoneModal.vw}`);
      assert(phoneModal.promptPx >= 16, `capture prompt font-size < 16px zoom floor: ${phoneModal.promptPx}px`);
      assert(phoneModal.submitH >= 44 && phoneModal.cancelH >= 44,
        `capture dialog action buttons < 44px touch floor: submit=${phoneModal.submitH} cancel=${phoneModal.cancelH}`);

      // Run a real, fast live capture on the resident 0.8B MLX model and clean up in finally
      await page.emulate({ width: 1280, height: 840, scale: 1, touch: false });
      let createdRunId = null;
      try {
        await page.js(() => {
          const p = document.querySelector('[data-ref="capture-prompt"]');
          const mt = document.querySelector('[data-ref="capture-max-tokens"]');
          const th = document.querySelector('[data-ref="capture-thinking"]');
          const ti = document.querySelector('[data-ref="capture-title"]');
          p.value = 'Reply with the single word ok.';
          mt.value = '64';
          if (th) th.value = 'off';
          ti.value = 'E2E Live Smoke';
          document.querySelector('[data-ref="capture-submit"]').click();
        });
        await page.waitFor(
          () => !document.querySelector('.capture-dialog[open]')
            && (document.querySelector('[data-ref="run-title"]')?.textContent ?? '') === 'E2E Live Smoke',
          'real live MLX capture to complete and load into Anatomy Explorer',
          { timeout: 60000 },
        );
        const liveResult = await page.js(() => ({
          runId: document.querySelector('[data-ref="select-run"]')?.value ?? '',
          metric: document.querySelector('[data-ref="select-metric"]')?.value ?? '',
          tokCount: document.querySelectorAll('.anat-tok').length,
          inspectorHasLogits: (document.querySelector('[data-ref="inspector-content"]')?.textContent ?? '').includes('%'),
        }));
        createdRunId = liveResult.runId;
        assert(createdRunId.startsWith('live_'), `expected live_ run_id, got "${createdRunId}"`);
        assert(liveResult.metric === 'entropy', `expected auto-switch to entropy on generic MLX capture, got "${liveResult.metric}"`);
        assert(liveResult.tokCount > 0, `expected rendered token chips from live capture, got ${liveResult.tokCount}`);
        assert(liveResult.inspectorHasLogits, 'expected top-logit percentages in inspector on live capture');

        // Two-tap armed Delete removes the live capture cleanly from disk & UI
        await page.js(() => { document.querySelector('[data-ref="btn-delete-run"]')?.click(); });
        const armedLabel = await page.js(() => document.querySelector('[data-ref="btn-delete-run"]')?.textContent?.trim() ?? '');
        assert(armedLabel === 'Confirm delete?', `expected armed confirm label, got "${armedLabel}"`);
        await page.js(() => { document.querySelector('[data-ref="btn-delete-run"]')?.click(); });
        await page.waitFor(
          (id) => (document.querySelector('[data-ref="select-run"]')?.value ?? '') !== id,
          'deleted live capture to disappear from Anatomy run selector',
          { args: [createdRunId] },
        );
        createdRunId = null;
      } finally {
        if (createdRunId) {
          await api('DELETE', `/api/applets/anatomy/runs/${encodeURIComponent(createdRunId)}`).catch(() => {});
        }
        await page.js(() => {
          const dlg = document.querySelector('.capture-dialog');
          if (dlg?.open) dlg.close();
        }).catch(() => {});
      }
    });

    await suite.check('chat: streaming scroll-up detaches tail-follow, re-engages at bottom, and stays pinned on viewport shrink', async () => {
      await page.emulate({ width: 1280, height: 800, scale: 1, touch: false });
      const scrollConv = await api('POST', '/v1/conversations', {
        title: 'E2E Scroll Detach',
        model_id: MODEL,
        params: { max_tokens: 140, enable_thinking: false },
      });
      try {
        // Seed enough history so .chat__messages overflows vertically by > 600px.
        const filler = Array.from({ length: 12 }, (_, i) => `Paragraph ${i + 1}: ${'word '.repeat(35)}`).join('\n\n');
        await api('POST', `/v1/conversations/${scrollConv.id}/messages`, { role: 'user', content: filler });
        await api('POST', `/v1/conversations/${scrollConv.id}/messages`, { role: 'assistant', content: filler });
        await route(page, 'chat');
        await selectConv(page, scrollConv);
        await page.waitFor(() => {
          const el = document.querySelector('.chat__messages');
          return Boolean(el && el.scrollHeight - el.clientHeight > 300);
        }, 'overflowing chat thread');

        // Start a live reply, detach immediately with upward wheel + small scrollTop move (< 100px),
        // and confirm streaming paints do NOT yank scrollTop back to bottom.
        await typeComposer(page, 'List ten brief facts about mountains, one per line.');
        await clickSend(page);
        await page.waitFor(() => Boolean(document.querySelector('.message--streaming')), 'streaming bubble');
        const detachedPos = await page.js(() => {
          const el = document.querySelector('.chat__messages');
          el.dispatchEvent(new WheelEvent('wheel', { deltaY: -120, bubbles: true, cancelable: true }));
          el.scrollTop = Math.max(0, el.scrollTop - 60);
          return { top: el.scrollTop, max: el.scrollHeight - el.clientHeight };
        });
        await page.waitFor((prevMax) => {
          const el = document.querySelector('.chat__messages');
          if (!el) return false;
          return (el.scrollHeight - el.clientHeight > prevMax) || !document.querySelector('.message--streaming');
        }, 'stream growth while detached', { args: [detachedPos.max], timeout: 10000 });
        const afterTokens = await page.js(() => {
          const el = document.querySelector('.chat__messages');
          return { top: el.scrollTop, max: el.scrollHeight - el.clientHeight, streaming: Boolean(document.querySelector('.message--streaming')) };
        });
        assert(afterTokens.max > detachedPos.max,
          `expected streaming bubble to grow while detached (before=${detachedPos.max}, after=${afterTokens.max})`);
        assert(Math.abs(afterTokens.top - detachedPos.top) <= 4,
          `streaming paint yanked detached scrollTop from ${detachedPos.top} to ${afterTokens.top} (max ${afterTokens.max})`);

        // Scroll back to bottom -> follow re-engages, then shrink viewport height
        // WHILE STILL STREAMING so remaining tokens prove followingTail stays pinned.
        await page.js(() => {
          const el = document.querySelector('.chat__messages');
          el.scrollTop = el.scrollHeight;
          el.dispatchEvent(new Event('scroll'));
        });
        await page.emulate({ width: 1280, height: 520, scale: 1, touch: false });
        await page.waitFor(() => !document.querySelector('.message--streaming'), 'scroll-detach stream to settle', { timeout: 60000 });
        const settledDist = await page.js(() => {
          const el = document.querySelector('.chat__messages');
          return el.scrollHeight - el.scrollTop - el.clientHeight;
        });
        assert(settledDist <= 40, `expected re-engaged tail-follow to stay pinned after viewport shrink, distance=${settledDist}`);
      } finally {
        await page.emulate({ width: 1280, height: 800, scale: 1, touch: false }).catch(() => {});
        await api('DELETE', `/v1/conversations/${scrollConv.id}`).catch(() => {});
      }
    });

    await suite.check('presets: New preset role starter (Add-on & Knobs + tags), drawer granular Save, and Role Picker + New add-on jump', async () => {
      const createdIds = [];
      const conv = await api('POST', '/v1/conversations', {
        title: 'E2E Granular Preset Save',
        model_id: MODEL,
        system_prompt: 'Speak in crisp bullet points.',
        params: { temperature: 0.4 },
      });
      try {
        // 1. #/presets -> New preset -> Add-on (Append) + tags
        await route(page, 'presets');
        await clickText(page, '.presets__toolbar button', 'New preset');
        await page.waitFor(() => !document.querySelector('.presets__new-preset')?.hidden, 'New preset form');
        await page.js(() => {
          const form = document.querySelector('.presets__new-preset');
          const addonBtn = [...form.querySelectorAll('.presets__new-preset-role')].find((b) => b.textContent.trim() === 'Add-on');
          addonBtn?.click();
          const nameInput = form.querySelector('#new-preset-name');
          nameInput.value = 'E2E Granular Add-on';
          nameInput.dispatchEvent(new Event('input', { bubbles: true }));
          const tagsInput = form.querySelector('#new-preset-tags');
          tagsInput.value = 'Summary, Contract';
          tagsInput.dispatchEvent(new Event('input', { bubbles: true }));
          const promptBox = form.querySelector('textarea');
          promptBox.value = 'Always end with a one-line summary.';
          promptBox.dispatchEvent(new Event('input', { bubbles: true }));
          const createBtn = [...form.querySelectorAll('.preset-edit__buttons button')].find((b) => b.textContent.trim() === 'Create preset');
          createBtn?.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E Granular Add-on"]')), 'created Add-on card');
        let all = (await api('GET', '/v1/presets')).presets ?? [];
        const addonRow = all.find((p) => p.name === 'E2E Granular Add-on');
        assert(addonRow && addonRow.kind === 'addon' && addonRow.prompt_mode === 'append'
          && Object.keys(addonRow.params ?? {}).length === 0
          && JSON.stringify(addonRow.tags) === JSON.stringify(['summary', 'contract']),
          `expected pure append add-on with tags, got ${JSON.stringify(addonRow)}`);
        createdIds.push(addonRow.id);

        // Verify user tag badge renders on card and matches search filter
        const tagBadgeOk = await page.js(() => {
          const card = document.querySelector('.preset-card[data-name="E2E Granular Add-on"]');
          const tags = [...(card?.querySelectorAll('.preset-card__tag--user') ?? [])].map((el) => el.textContent.trim());
          return tags.includes('#summary') && tags.includes('#contract');
        });
        assert(tagBadgeOk, 'expected #summary and #contract user tag badges on preset card');
        const tagSearchOk = await page.js(() => {
          const search = document.querySelector('.presets__search');
          if (!search) return false;
          search.value = 'contract';
          search.dispatchEvent(new Event('input', { bubbles: true }));
          const visible = [...document.querySelectorAll('.preset-card')].filter((c) => !c.hidden).map((c) => c.dataset.name);
          search.value = '';
          search.dispatchEvent(new Event('input', { bubbles: true }));
          return visible.includes('E2E Granular Add-on');
        });
        assert(tagSearchOk, 'expected tag search to filter to E2E Granular Add-on');

        // 2. #/presets -> New preset -> Knobs (sampler only)
        await clickText(page, '.presets__toolbar button', 'New preset');
        await page.waitFor(() => !document.querySelector('.presets__new-preset')?.hidden, 'New preset form for Knobs');
        await page.js(() => {
          const form = document.querySelector('.presets__new-preset');
          const knobsBtn = [...form.querySelectorAll('.presets__new-preset-role')].find((b) => b.textContent.trim() === 'Knobs');
          knobsBtn?.click();
          const nameInput = form.querySelector('#new-preset-name');
          nameInput.value = 'E2E Granular Knobs';
          nameInput.dispatchEvent(new Event('input', { bubbles: true }));
          const tempInput = form.querySelector('#new-preset-knob-temperature');
          tempInput.value = '0.35';
          tempInput.dispatchEvent(new Event('input', { bubbles: true }));
          const createBtn = [...form.querySelectorAll('.preset-edit__buttons button')].find((b) => b.textContent.trim() === 'Create preset');
          createBtn?.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E Granular Knobs"]')), 'created Knobs card');
        all = (await api('GET', '/v1/presets')).presets ?? [];
        const knobsRow = all.find((p) => p.name === 'E2E Granular Knobs');
        assert(knobsRow && knobsRow.kind === 'sampler' && !knobsRow.system_prompt,
          `expected pure sampler preset, got ${JSON.stringify(knobsRow)}`);
        createdIds.push(knobsRow.id);

        // 3. Chat drawer Save… -> Add-on — Append + Role Picker "+ New add-on" jump to #/presets
        await route(page, 'chat');
        await selectConv(page, conv);
        await page.js(() => document.querySelector('#shell-gear-btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('button[aria-controls="preset-save"]')), 'drawer Save button');
        await page.js(() => document.querySelector('button[aria-controls="preset-save"]')?.click());
        await page.waitFor(() => !document.getElementById('preset-save')?.hidden, 'drawer Save sheet');
        await page.js(() => {
          const sel = document.querySelector('#preset-save .preset-save__role');
          sel.value = 'addon_append';
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          const inp = document.querySelector('#preset-save input');
          inp.value = 'E2E Drawer Add-on';
          inp.dispatchEvent(new Event('input', { bubbles: true }));
          const btn = [...document.querySelectorAll('#preset-save button')].find((b) => b.textContent.trim() === 'Save as a new preset');
          btn?.click();
        });
        await sleep(300);
        all = (await api('GET', '/v1/presets')).presets ?? [];
        const drawerAddon = all.find((p) => p.name === 'E2E Drawer Add-on');
        assert(drawerAddon && drawerAddon.kind === 'addon' && drawerAddon.prompt_mode === 'append' && Object.keys(drawerAddon.params ?? {}).length === 0,
          `expected drawer-saved append add-on with empty params, got ${JSON.stringify(drawerAddon)}`);
        createdIds.push(drawerAddon.id);

        await page.js(() => document.querySelector('.preset-slot[data-slot="addon"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open] .preset-picker-dialog__new')),
          'Role Picker + New add-on button');
        await page.js(() => document.querySelector('.preset-picker-dialog__new')?.click());
        await page.waitFor(() => !document.querySelector('.presets__new-preset')?.hidden
          && (document.querySelector('.presets__new-preset-preview')?.textContent ?? '').includes('Add-on'),
          'jump from Role Picker to #/presets with New Add-on form open');
      } finally {
        await api('DELETE', `/v1/conversations/${conv.id}`).catch(() => {});
        for (const id of createdIds) await api('DELETE', `/v1/presets/${id}`).catch(() => {});
      }
    });

    await suite.check('presets: additive Media lane preserves Base, stackable Knobs report overrides, and model-less /resolve trace', async () => {
      const tinyPng = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
      const createdIds = [];
      const conv = await api('POST', '/v1/conversations', {
        title: 'E2E Channels Stack',
        model_id: MODEL,
      });
      try {
        const baseP = await api('POST', '/v1/presets', {
          name: 'E2E Channel Base',
          system_prompt: 'Keep this base prompt intact.',
          tags: ['base-tag'],
        });
        createdIds.push(baseP.id);
        const mediaP = await api('POST', '/v1/presets', {
          name: 'E2E Channel Media',
          system_prompt: null,
          system_media: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: tinyPng } }],
          tags: ['ref-sheet'],
        });
        createdIds.push(mediaP.id);
        assert(mediaP.kind === 'media', `expected kind=media, got ${mediaP.kind}`);
        const k1 = await api('POST', '/v1/presets', {
          name: 'E2E Knobs One',
          params: { temperature: 0.5, min_p: 0.05 },
        });
        createdIds.push(k1.id);
        const k2 = await api('POST', '/v1/presets', {
          name: 'E2E Knobs Two',
          params: { temperature: 1.1 },
        });
        createdIds.push(k2.id);

        // 1. Model-less POST /v1/presets/resolve returns pure composition + trace
        const nomodel = await api('POST', '/v1/presets/resolve', {
          presets: [baseP.id, mediaP.id, k1.id, k2.id],
          inline_media: false,
        });
        assert(nomodel.model === null && nomodel.messages_payload === null, 'expected model-less resolve');
        assert(nomodel.resolved_system_prompt === 'Keep this base prompt intact.', 'base prompt preserved');
        assert(nomodel.resolved_system_media.length === 1, 'media preserved');
        assert(nomodel.resolved_params.temperature === 1.1 && nomodel.resolved_params.min_p === 0.05, 'knobs merged');
        assert(nomodel.param_sources.temperature === k2.id && nomodel.param_sources.min_p === k1.id, 'param_sources tracked');
        assert(nomodel.shadowed.some((s) => s.channel === 'params' && s.key === 'temperature' && s.by_preset_id === k2.id), 'shadowed override reported');
        assert(nomodel.resolved_tags.includes('base-tag') && nomodel.resolved_tags.includes('ref-sheet'), 'tags unioned');

        // 1b. Verify media-only card on #/presets renders NO "Cache prefix" button
        // Navigate via chat first in case the previous check already ended on #/presets.
        await route(page, 'chat');
        await route(page, 'presets');
        await page.waitFor(() => Boolean(document.querySelector('.preset-card[data-name="E2E Channel Media"]')), 'Media card on #/presets');
        const mediaHasCacheBtn = await page.js(() => {
          const card = document.querySelector('.preset-card[data-name="E2E Channel Media"]');
          return [...(card?.querySelectorAll('button') ?? [])].some((b) => /Cache prefix/i.test(b.textContent));
        });
        assert(!mediaHasCacheBtn, 'media-only preset card must not render Cache prefix button');

        // 2. Chat drawer: choose Base, then toggle Media (must NOT replace Base!), then stack K1 + K2
        await route(page, 'chat');
        await selectConv(page, conv);
        await page.js(() => document.querySelector('#shell-gear-btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-slot[data-slot="media"] .preset-slot__btn')), 'Media slot in Recipe Card');

        // Choose Base
        await page.js(() => document.querySelector('.preset-slot[data-slot="base"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="base"]')), 'Base picker');
        await page.js(() => document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Channel Base"] button')?.click());
        await page.waitFor(() => (document.querySelector('.sysprompt-card__preview')?.textContent ?? '') === 'Keep this base prompt intact.',
          'Base prompt applied');

        // Add Media -> Base prompt MUST remain untouched and Media chip appears in Media slot
        await page.js(() => document.querySelector('.preset-slot[data-slot="media"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="media"]')), 'Media picker');
        await page.js(() => document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Channel Media"] button')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-slot[data-slot="media"] .preset-stack__chip')), 'Media chip in Media slot');
        await page.js(() => document.querySelector('.preset-picker-dialog__done')?.click());
        await page.waitFor(() => !document.querySelector('.preset-picker-dialog[open]'), 'Media picker closed');
        const promptAfterMedia = await page.js(() => document.querySelector('.sysprompt-card__preview')?.textContent ?? '');
        assert(promptAfterMedia === 'Keep this base prompt intact.',
          `media-only preset clobbered Base prompt: ${JSON.stringify(promptAfterMedia)}`);

        // Stack K1 then K2 in Knobs slot -> both chips present and override surfaced in .preset-status
        await page.js(() => document.querySelector('.preset-slot[data-slot="sampler"] .preset-slot__btn')?.click());
        await page.waitFor(() => Boolean(document.querySelector('.preset-picker-dialog[open][data-role="sampler"]')), 'Knobs picker');
        await page.js(() => document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Knobs One"] button')?.click());
        await page.waitFor(() => document.querySelectorAll('.preset-slot[data-slot="sampler"] .preset-stack__chip').length === 1, 'K1 chip');
        await page.js(() => document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Knobs Two"] button')?.click());
        try {
          await page.waitFor(
            () => document.querySelectorAll('.preset-slot[data-slot="sampler"] .preset-stack__chip').length === 2,
            'K1+K2 stacked chips',
            { timeout: 6000 },
          );
        } catch (err) {
          const diag = await page.js(() => JSON.stringify({
            chips: [...document.querySelectorAll('.preset-slot[data-slot="sampler"] .preset-stack__chip')].map((c) => c.textContent.trim()),
            status: document.querySelector('.preset-status')?.textContent ?? '',
            open: Boolean(document.querySelector('.preset-picker-dialog[open]')),
            k2: document.querySelector('.preset-picker-dialog .preset-option[data-name="E2E Knobs Two"] button')?.textContent ?? null,
          }));
          throw new Error(`${err.message} | diag=${diag}`);
        }
        await page.js(() => document.querySelector('.preset-picker-dialog__done')?.click());
        await page.waitFor(() => !document.querySelector('.preset-picker-dialog[open]'), 'Knobs picker closed');
        const statusText = await page.js(() => document.querySelector('.preset-status')?.textContent ?? '');
        assert(statusText.includes('Overrides:') && statusText.includes('temperature overridden by E2E Knobs Two'),
          `expected shadowed override note in .preset-status, got ${JSON.stringify(statusText)}`);

        // Verify persisted conversation holds both media and merged stacked knobs, and removing K2 restores K1
        await sleep(350);
        const storedAfterStack = await api('GET', `/v1/conversations/${conv.id}`);
        assert(storedAfterStack.params?.temperature === 1.1 && storedAfterStack.params?.min_p === 0.05,
          `expected merged stacked knobs {temperature:1.1, min_p:0.05}, got ${JSON.stringify(storedAfterStack.params)}`);
        await page.js(() => {
          const chips = [...document.querySelectorAll('.preset-slot[data-slot="sampler"] .preset-stack__chip')];
          const k2Chip = chips.find((c) => c.textContent.includes('E2E Knobs Two'));
          k2Chip?.querySelector('.preset-stack__rm')?.click();
        });
        await page.waitFor(() => document.querySelectorAll('.preset-slot[data-slot="sampler"] .preset-stack__chip').length === 1,
          'K2 chip removed');
        await sleep(350);
        const storedAfterUnstack = await api('GET', `/v1/conversations/${conv.id}`);
        assert(storedAfterUnstack.params?.temperature === 0.5 && storedAfterUnstack.params?.min_p === 0.05,
          `expected removing K2 to restore K1 {temperature:0.5, min_p:0.05}, got ${JSON.stringify(storedAfterUnstack.params)}`);
      } finally {
        await api('DELETE', `/v1/conversations/${conv.id}`).catch(() => {});
        for (const id of createdIds) await api('DELETE', `/v1/presets/${id}`).catch(() => {});
      }
    });

    await suite.check('loom: opt-in data/loom.db Save, Scratchpad/Saved badge, reload from Weaves library, and armed delete', async () => {
      await route(page, 'loom');
      await page.waitFor(() => document.getElementById('main').dataset.mounted === 'loom', 'loom mounted');
      // Start fresh weave so we assert Scratchpad -> Saved deterministically
      await page.js(() => {
        document.querySelector('.loom-weave-trigger')?.click();
      });
      await page.waitFor(() => Boolean(document.querySelector('.loom-save-badge')), 'loom save badge');
      // Ensure title and root prose have distinct content, then click Save weave
      await page.js(() => {
        const titleEl = document.querySelector('.loom-title-input');
        titleEl.value = 'E2E Saved Weave';
        titleEl.dispatchEvent(new Event('input', { bubbles: true }));
        const editor = document.querySelector('.loom-live-tail');
        if (editor) {
          editor.textContent = 'Opt-in saved weave prose.';
          editor.dispatchEvent(new Event('input', { bubbles: true }));
        }
        const btn = [...document.querySelectorAll('#loom-weaves-popover button')].find((b) => b.textContent.trim() === 'Save weave');
        btn?.click();
      });
      await page.waitFor(() => (document.querySelector('.loom-save-badge')?.textContent ?? '').trim() === 'Saved',
        'loom badge to switch to Saved');
      const listed = await api('GET', '/api/applets/loom/weaves');
      const saved = (listed.weaves ?? []).find((w) => w.title === 'E2E Saved Weave');
      assert(saved, `expected E2E Saved Weave in /api/applets/loom/weaves, got ${JSON.stringify(listed)}`);

      // Start New weave -> verify Scratchpad -> reopen E2E Saved Weave from library -> armed delete
      await page.js(() => {
        const btn = [...document.querySelectorAll('#loom-weaves-popover button')].find((b) => b.textContent.trim() === 'New weave');
        btn?.click();
        // If armed, click again
        const armed = [...document.querySelectorAll('#loom-weaves-popover button')].find((b) => b.textContent.trim() === 'New weave?');
        armed?.click();
      });
      await page.waitFor(() => (document.querySelector('.loom-save-badge')?.textContent ?? '').trim() === 'Scratchpad',
        'loom badge back to Scratchpad after New weave');
      await page.js(() => document.querySelector('.loom-weave-trigger')?.click());
      await page.waitFor(() => [...document.querySelectorAll('.loom-saved-row__title')]
        .some((el) => el.textContent.trim() === 'E2E Saved Weave'), 'saved weave row in popover');
      await page.js(() => {
        const row = [...document.querySelectorAll('.loom-saved-row')]
          .find((r) => r.querySelector('.loom-saved-row__title')?.textContent?.trim() === 'E2E Saved Weave');
        row?.querySelector('.loom-saved-row__open')?.click();
      });
      await page.waitFor(() => (document.querySelector('.loom-title-input')?.value ?? '') === 'E2E Saved Weave'
        && (document.querySelector('.loom-save-badge')?.textContent ?? '').trim() === 'Saved',
        'reopened saved weave from library');

      // Armed delete from popover
      await page.js(() => document.querySelector('.loom-weave-trigger')?.click());
      await page.waitFor(() => [...document.querySelectorAll('.loom-saved-row__title')]
        .some((el) => el.textContent.trim() === 'E2E Saved Weave'), 'saved weave row before delete');
      await page.js(() => {
        const row = [...document.querySelectorAll('.loom-saved-row')]
          .find((r) => r.querySelector('.loom-saved-row__title')?.textContent?.trim() === 'E2E Saved Weave');
        const del = row?.querySelector('.loom-saved-row__del');
        del?.click();
        del?.click();
      });
      await page.waitFor(() => ![...document.querySelectorAll('.loom-saved-row__title')]
        .some((el) => el.textContent.trim() === 'E2E Saved Weave'), 'deleted weave removed from library');
      const afterDel = await api('GET', '/api/applets/loom/weaves');
      assert(!(afterDel.weaves ?? []).some((w) => w.id === saved.id), 'deleted weave still on server');
    });

    await suite.check('chat: keyed reconciliation preserves DOM nodes, open editor draft, 1-tap sampling receipt, and sidebar rename guard', async () => {
      const conv = await api('POST', '/v1/conversations', { title: 'Reconcile E2E', model_id: MODEL });
      try {
        await api('POST', `/v1/conversations/${conv.id}/messages`, { role: 'user', content: 'Say ok.' });
        await route(page, 'chat');
        await selectConv(page, conv);
        await page.waitFor(() => document.querySelectorAll('.chat__messages .message--user').length >= 1,
          'seeded user message rendered');
        await typeComposer(page, 'Reply with one word: ok');
        await clickSend(page);
        await page.waitFor(() => !document.querySelector('.message--streaming')
          && document.querySelectorAll('.chat__messages .message--assistant').length >= 1,
          'assistant reply for reconciliation check', { timeout: 60000 });

        // Verify 1-tap performance.sampling receipt renders on assistant turn
        const receiptOk = await page.js(() => {
          const det = document.querySelector('.message--assistant details.message-stats-details');
          if (!det) return { ok: false, reason: 'missing details.message-stats-details' };
          det.open = true;
          return { ok: Boolean(det.textContent && det.textContent.trim().length > 0) };
        });
        assert(receiptOk.ok, `expected 1-tap sampling receipt: ${JSON.stringify(receiptOk)}`);

        // Open inline editor on the last user message (full .message__actions),
        // then tag current message DOM nodes and type a draft so keyed reconciliation
        // must preserve node identity, editor draft, and open sampling receipt across refresh.
        await page.js(() => {
          const userNodes = [...document.querySelectorAll('.chat__messages .message--user')];
          const target = userNodes[userNodes.length - 1];
          const editBtn = [...(target?.querySelectorAll('.message__actions button') ?? [])]
            .find((b) => b.textContent.trim() === 'Edit');
          editBtn?.click();
        });
        await page.waitFor(() => Boolean(document.querySelector('.chat__messages textarea')), 'inline editor textarea');

        const tagged = await page.js(() => {
          const nodes = [...document.querySelectorAll('.chat__messages .message')];
          nodes.forEach((n, i) => { n.__e2eTag = i; });
          const ta = document.querySelector('.chat__messages textarea');
          if (ta) {
            ta.value = 'Draft surviving refresh';
            ta.dispatchEvent(new Event('input', { bubbles: true }));
          }
          return { count: nodes.length, hasTa: Boolean(ta) };
        });
        assert(tagged.count >= 2, `expected >= 2 message nodes, got ${tagged.count}`);
        assert(tagged.hasTa, 'expected inline editor textarea to open');

        // Also start a sidebar rename and verify background list refresh keeps .conv-item__rename intact.
        const renameStarted = await page.js((cid) => {
          const item = [...document.querySelectorAll('.conv-item')].find((el) => el.dataset.id === cid);
          const titleEl = item?.querySelector('.conv-item__title');
          titleEl?.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
          return Boolean(document.querySelector('.conv-item__rename'));
        }, conv.id);

        // Trigger visibilitychange resume refresh (fires refreshAfterResume)
        await page.js(() => { document.dispatchEvent(new Event('visibilitychange')); });
        await sleep(250);

        const after = await page.js(() => {
          const nodes = [...document.querySelectorAll('.chat__messages .message')];
          const tags = nodes.map((n) => n.__e2eTag);
          const ta = document.querySelector('.chat__messages textarea');
          const det = document.querySelector('.message--assistant details.message-stats-details');
          return {
            tags,
            draft: ta?.value ?? null,
            receiptStillOpen: Boolean(det?.open),
            renameStillOpen: Boolean(document.querySelector('.conv-item__rename')),
            activeTag: document.activeElement?.className || document.activeElement?.tagName || null,
            convItems: [...document.querySelectorAll('.conv-item')].map((el) => el.dataset.id).length,
          };
        });
        assert(after.tags[0] === 0 && after.tags[1] === 1, `expected keyed DOM node reuse, got tags=${JSON.stringify(after.tags)}`);
        assert(after.draft === 'Draft surviving refresh', `expected inline editor draft to survive, got ${JSON.stringify(after.draft)}`);
        assert(after.receiptStillOpen, 'expected open <details.message-stats-details> to survive refresh');
        if (renameStarted) {
          assert(after.renameStillOpen, `expected .conv-item__rename input to survive background list refresh (active=${after.activeTag}, items=${after.convItems})`);
        }
      } finally {
        await api('DELETE', `/v1/conversations/${conv.id}`).catch(() => {});
      }
    });

    await suite.check('models & embeddings: config/template editor Escape guard and stubbed Compare -> Lab handoff', async () => {
      // 1. #/models config editor + chat template editor Escape clean close
      await route(page, 'models');
      await page.waitFor(() => document.querySelectorAll('.model-card, .models-row, details').length > 0, 'models list');
      const openedTemplate = await page.js(() => {
        const btn = [...document.querySelectorAll('#main button')].find((b) => /template/i.test(b.textContent));
        if (!btn) return false;
        btn.click();
        return true;
      });
      if (openedTemplate) {
        await page.press('Escape');
      }

      // 2. #/embeddings fetch-stubbed Compare -> Send to Embedding Lab
      await route(page, 'embeddings');
      await page.waitFor(() => Boolean([...document.querySelectorAll('#main button')].find((b) => b.textContent.trim() === 'Compare' || b.textContent.trim() === 'Send to Embedding Lab')),
        'embeddings applet mounted');
      const embedResult = await page.js(async () => {
        const origFetch = window.fetch;
        window.fetch = async (url, opts) => {
          if (String(url).includes('/v1/embeddings')) {
            return new Response(JSON.stringify({
              object: 'list',
              model: 'stub-embed',
              data: [
                { object: 'embedding', index: 0, embedding: [1, 0, 0, 0] },
                { object: 'embedding', index: 1, embedding: [0.9, 0.1, 0, 0] },
              ],
              usage: { prompt_tokens: 4, total_tokens: 4 },
            }), { status: 200, headers: { 'Content-Type': 'application/json' } });
          }
          return origFetch(url, opts);
        };
        try {
          const textareas = [...document.querySelectorAll('#main textarea')];
          if (textareas.length >= 2) {
            textareas[0].value = 'mountain peak';
            textareas[0].dispatchEvent(new Event('input', { bubbles: true }));
            textareas[1].value = 'alpine summit';
            textareas[1].dispatchEvent(new Event('input', { bubbles: true }));
          }
          const sendBtn = [...document.querySelectorAll('#main button')].find((b) => b.textContent.trim() === 'Send to Embedding Lab');
          sendBtn?.click();
          const labPressed = [...document.querySelectorAll('#main button.embeddings__tab')]
            .find((b) => /Lab/i.test(b.textContent))?.getAttribute('aria-pressed');
          return { hadTextareas: textareas.length, labPressed };
        } finally {
          window.fetch = origFetch;
        }
      });
      assert(embedResult.hadTextareas >= 2, `expected >= 2 Compare textareas, got ${JSON.stringify(embedResult)}`);
      assert(embedResult.labPressed === 'true', `expected Send to Embedding Lab to switch tab, got ${JSON.stringify(embedResult)}`);
    });

    await suite.check('iOS/WebKit hardening: CSP AudioWorklet, immutable vendor pins, drawer onClose cleanup, and iPhone portrait/landscape layout', async () => {
      await route(page, 'chat');
      const liveChecks = await page.js(async () => {
        let workletOk = false;
        let workletErr = null;
        const ctx = new AudioContext();
        try {
          await ctx.audioWorklet.addModule('/js/mic-worklet.js');
          const node = new AudioWorkletNode(ctx, 'heylook-mic-capture');
          node.disconnect();
          workletOk = true;
        } catch (e) {
          workletErr = String(e?.message || e);
        } finally {
          await ctx.close();
        }

        const link = document.querySelector('link[rel="modulepreload"][href*="marked.esm.js"]');
        const pinnedHref = link?.getAttribute('href') || 'js/vendor/marked.esm.js';
        const rPinned = await fetch('/' + pinnedHref.replace(/^\//, ''));
        const rRaw = await fetch('/js/vendor/marked.esm.js');

        // Verify drawer onClose cleans up promptSection & leaves 0 lingering dialogs.
        document.querySelector('#shell-gear-btn')?.click();
        await new Promise((r) => setTimeout(r, 80));
        const hasPromptOpen = Boolean(document.querySelector('.drawer .sysprompt-card'));
        document.querySelector('.drawer__close')?.click();
        await new Promise((r) => setTimeout(r, 80));
        const drawerBodyEmpty = document.querySelector('.drawer__body')?.childElementCount === 0;
        const lingeringSheets = document.querySelectorAll('dialog.sysprompt-sheet').length;

        return {
          workletOk,
          workletErr,
          pinnedCache: rPinned.headers.get('cache-control'),
          rawCache: rRaw.headers.get('cache-control'),
          hasPromptOpen,
          drawerBodyEmpty,
          lingeringSheets,
          rootVtn: getComputedStyle(document.documentElement).viewTransitionName,
          mainVtn: getComputedStyle(document.getElementById('main')).viewTransitionName,
        };
      });
      assert(liveChecks.workletOk, `AudioWorklet /js/mic-worklet.js failed under live CSP: ${liveChecks.workletErr}`);
      assert(liveChecks.pinnedCache === 'public, max-age=31536000, immutable',
        `expected immutable cache-control on pinned vendor asset, got ${liveChecks.pinnedCache}`);
      assert(liveChecks.rawCache === 'no-cache', `expected no-cache on unpinned vendor asset, got ${liveChecks.rawCache}`);
      assert(liveChecks.hasPromptOpen && liveChecks.drawerBodyEmpty && liveChecks.lingeringSheets === 0,
        `drawer onClose cleanup failed: ${JSON.stringify(liveChecks)}`);
      assert(liveChecks.rootVtn === 'none' && liveChecks.mainVtn === 'none',
        `expected idle view-transition-name: none on :root and #main, got ${JSON.stringify(liveChecks)}`);

      // iPhone 17 Pro portrait (402x874) and landscape (874x402) touch layout check
      await page.emulate({ width: 402, height: 874, touch: true });
      const portrait = await page.js(() => {
        const ta = document.querySelector('.chat__composer textarea');
        const send = document.querySelector('.chat__composer .btn--primary');
        return {
          overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
          taFontPx: ta ? parseFloat(getComputedStyle(ta).fontSize) : 0,
          sendH: send ? Math.round(send.getBoundingClientRect().height) : 0,
        };
      });
      assert(!portrait.overflowX, `portrait 402x874 overflowed: ${JSON.stringify(portrait)}`);
      assert(portrait.taFontPx >= 16, `portrait textarea fontSize ${portrait.taFontPx} < 16`);
      assert(portrait.sendH >= 44, `portrait Send height ${portrait.sendH} < 44`);

      await page.emulate({ width: 874, height: 402, touch: true });
      const landscape = await page.js(() => {
        const ta = document.querySelector('.chat__composer textarea');
        return {
          overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
          taFontPx: ta ? parseFloat(getComputedStyle(ta).fontSize) : 0,
        };
      });
      assert(!landscape.overflowX, `landscape 874x402 overflowed: ${JSON.stringify(landscape)}`);
      assert(landscape.taFontPx >= 16, `landscape textarea fontSize ${landscape.taFontPx} < 16`);
      await page.emulate({ width: 1280, height: 800, touch: false });
    });

    // /docs is our own page over the vendored Swagger UI, under the same CSP
    // as the app. A script the policy refuses, or a request that leaves the
    // origin, shows only in a browser: the HTTP tests see a 200 either way.
    // Its own tab, so the listener is in place before the first script runs.
    await suite.check('/docs: the API reference renders and runs a request, same-origin, with no CSP violation', async () => {
      const docs = await chrome.newPage();
      try {
        await docs.cdp('Page.addScriptToEvaluateOnNewDocument', {
          source: "window.__csp = []; document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} <- ${e.blockedURI || 'inline'}`));",
        });
        await docs.goto(`${base}/docs`);
        await docs.waitFor(() => document.querySelectorAll('#swagger-ui .opblock').length > 0, 'Swagger UI to list the operations');
        // "Try it out" on a route that needs no body: the request must go to
        // this origin, not to the address the schema's `servers` names.
        await docs.js(() => {
          const block = [...document.querySelectorAll('#swagger-ui .opblock-get')]
            .find((b) => b.querySelector('.opblock-summary-path')?.textContent.trim() === '/v1/ui/applets');
          if (!block) throw new Error('no GET /v1/ui/applets operation listed');
          block.id = 'e2e-docs-op';
          block.querySelector('.opblock-summary-control').click();
        });
        await docs.waitFor(() => !!document.querySelector('#e2e-docs-op .try-out__btn'), 'the Try it out button');
        await docs.js(() => document.querySelector('#e2e-docs-op .try-out__btn').click());
        await docs.waitFor(() => !!document.querySelector('#e2e-docs-op .execute'), 'the Execute button');
        await docs.js(() => document.querySelector('#e2e-docs-op .execute').click());
        await docs.waitFor(() => !!document.querySelector('#e2e-docs-op .live-responses-table'), 'the live response');

        const violations = await docs.js(() => window.__csp);
        assert(violations.length === 0, `CSP violations: ${violations.join(' | ')}`);
        const elsewhere = docs.requests.filter((r) => !r.url.startsWith(base) && !/^(data|blob):/.test(r.url));
        assert(elsewhere.length === 0, `requests left the origin: ${elsewhere.map((r) => r.url).join(' | ')}`);
        const tried = docs.requests.find((r) => r.url === `${base}/v1/ui/applets`);
        assert(tried && tried.done && !tried.failed, 'Try it out did not reach /v1/ui/applets on this origin');
        assert(docs.errors.length === 0, `page errors: ${docs.errors.join(' | ')}`);
      } finally {
        await docs.close();
      }
    });

    await suite.check('no page error across the whole run', async () => {
      assert(page.errors.length === 0, page.errors.join(' | '));
    });
  } catch (err) {
    fatal = err;
    console.error(`\nrun aborted: ${err.stack ?? err.message}`);
  } finally {
    try { await chrome?.close(); } catch { /* already gone */ }
    try { await server?.stop(); } catch { /* already gone */ }
  }

  const failed = printSummary([suite]);
  if (fatal || failed) {
    console.log(`server log kept at ${logPath}`);
    process.exit(1);
  }
  rmSync(tmp, { recursive: true, force: true });
}

main();
