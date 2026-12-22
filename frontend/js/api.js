// JSON API layer. Every wrapper is generated from ROUTES below; streaming
// chat lives in streaming.js, not here.

let activeSession = false;
const sessionListeners = new Set();
const beforeLogoutHooks = new Set();

function markSession(present) {
  const next = Boolean(present);
  if (next === activeSession) return;
  activeSession = next;
  for (const fn of sessionListeners) fn(activeSession);
}

export function hasActiveSession() {
  return activeSession;
}

export function onSessionChange(fn) {
  sessionListeners.add(fn);
  return () => sessionListeners.delete(fn);
}

export function onBeforeLogout(fn) {
  beforeLogoutHooks.add(fn);
  return () => beforeLogoutHooks.delete(fn);
}

export async function logoutSession() {
  // Flush pending hide-time saves while the session cookie is still valid,
  // before POST /logout revokes it on the server.
  if (beforeLogoutHooks.size) {
    const pending = [];
    for (const fn of [...beforeLogoutHooks]) {
      try {
        const res = fn();
        if (res && typeof res.then === 'function') pending.push(res);
      } catch { /* never block sign-out on a flusher error */ }
    }
    if (pending.length) {
      await Promise.race([
        Promise.allSettled(pending),
        new Promise((r) => setTimeout(r, 1500)),
      ]);
    }
  }
  try {
    await fetch('/logout', {
      method: 'POST',
      headers: {
        'Accept': 'application/json',
        'X-Request-ID': requestId(),
      },
    });
  } catch { /* navigate to /login either way */ }
  markSession(false);
  if (typeof window !== 'undefined' && window.location) {
    const p = window.location.pathname;
    const next = p && p !== '/' && p !== '/login'
      ? `?next=${encodeURIComponent(p + (window.location.search || ''))}`
      : '';
    window.location.assign(`/login${next}`);
  }
}

export function requestId() {
  try { return crypto.randomUUID(); }
  catch { return `req-${Math.random().toString(36).slice(2)}-${Date.now()}`; }
}

// Normalized HTTP error with .status/.code/.retryAfter -- the one contract
// that retry and error-surfacing logic keys on. Shared with streaming.js.
export async function httpError(res) {
  let detail = res.statusText;
  let code = null;
  let structured = null;
  try {
    const data = await res.json();
    // FastAPI's `detail` is not always a string. The fit route answers
    // {detail:{field, error}}, and stringifying that gives "[object Object]",
    // so the structured reason has to survive on the error rather than be
    // flattened into the message. Kept as `err.detail` for callers that can
    // render a field-scoped reason; `message` stays a string for the rest.
    // A validation refusal (422) carries a LIST: [{loc, msg, type}, ...]. It
    // is an object too, and read as the structured shape it has no `error`,
    // so the message fell back to the HTTP status text and no page could say
    // which field was refused.
    const invalid = Array.isArray(data.detail)
      ? data.detail.map((d) => {
        const where = (d?.loc ?? []).filter((p) => p !== 'body' && p !== 'query' && p !== 'path').join('.');
        return [where, d?.msg].filter(Boolean).join(': ');
      }).filter(Boolean).join('; ')
      : null;
    structured = (data.detail && typeof data.detail === 'object' && !Array.isArray(data.detail)) ? data.detail : null;
    const detailText = invalid || (structured ? (structured.error ?? null) : data.detail);
    detail = data.error?.message || detailText || data.error?.code || detail;
    code = data.error?.code ?? null;
  } catch { /* non-JSON error body */ }
  const err = new Error(detail);
  err.status = res.status;
  err.detail = structured;
  err.code = code;
  err.retryAfter = Number(res.headers.get('Retry-After')) || null;
  if (res.status === 401 && code === 'auth_required' && typeof window !== 'undefined' && window.location?.pathname !== '/login') {
    markSession(false);
    window.location.assign(`/login${window.location.hash || ''}`);
  }
  return err;
}

// `keepalive`: the request outlives the document -- for the last-moment
// flushes a page makes on hide/pagehide, where a plain fetch is cancelled by
// the unload. Bodies must stay under the browser's ~64KB keepalive cap.
export async function request(method, path, body, { signal, keepalive = false } = {}) {
  const headers = { 'X-Request-ID': requestId() };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const res = await fetch(path, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
    keepalive,
  });
  if (res.headers.get('X-Heylook-Session') === '1') markSession(true);
  if (!res.ok) throw await httpError(res);
  return res.status === 204 ? null : res.json();
}

// name: [method, buildPath, hasBody] -- when hasBody, the call's last
// argument (after buildPath's params) is the JSON body.
const ROUTES = {
  // models + system
  listModels:        ['GET', () => '/v1/models'],
  systemMetrics:     ['GET', (force) => `/v1/system/metrics${force ? '?force_refresh=true' : ''}`],
  perfProfile:       ['GET', (range) => `/v1/performance/profile/${range}`],
  clearAllData:      ['POST', () => '/v1/data/clear'],

  // conversations
  listConversations: ['GET', () => '/v1/conversations'],
  createConversation:['POST', () => '/v1/conversations', true],
  getConversation:   ['GET', (id) => `/v1/conversations/${id}`],
  cloneConversation: ['POST', (id) => `/v1/conversations/${id}/clone`, true],
  updateConversation:['PUT', (id) => `/v1/conversations/${id}`, true],
  deleteConversation:['DELETE', (id) => `/v1/conversations/${id}`],
  addMessage:        ['POST', (id) => `/v1/conversations/${id}/messages`, true],
  updateMessage:     ['PUT', (id, msgId) => `/v1/conversations/${id}/messages/${msgId}`, true],
  // What generate WOULD send, rendered by the model's own engine (v1.79.62).
  // Same mode/message_id/overrides vocabulary as generate; persists nothing;
  // 409 when the model is not resident (a preview never loads a model).
  previewPrompt:     ['POST', (id) => `/v1/conversations/${id}/prompt`, true],
  // Prefill what the next send would feed, in the background. Best effort:
  // answers `skipped` when the model is not loaded or busy.
  warmConversation:  ['POST', (id) => `/v1/conversations/${id}/warm`, true],
  // The same for a conversation the first send will create.
  warmDraft:         ['POST', () => '/v1/conversations/warm', true],
  // Is a run going for this conversation? One small answer, no store read.
  generationStatus:  ['GET', (id) => `/v1/conversations/${id}/generate`],
  deleteMessage:     ['DELETE', (id, msgId) => `/v1/conversations/${id}/messages/${msgId}`],

  // presets (saved system prompt + sampler bundles)
  presetSchema:      ['GET', () => '/v1/presets/schema'],
  listPresets:       ['GET', () => '/v1/presets'],
  createPreset:      ['POST', () => '/v1/presets', true],
  updatePreset:      ['PUT', (id) => `/v1/presets/${encodeURIComponent(id)}`, true],
  deletePreset:          ['DELETE', (id) => `/v1/presets/${encodeURIComponent(id)}`],
  resolvePresets:        ['POST', () => '/v1/presets/resolve', true],
  listPresetSnapshots:   ['GET', () => '/v1/presets/snapshots'],
  savePresetSnapshot:    ['POST', (id) => `/v1/presets/${encodeURIComponent(id)}/snapshot`, true],
  loadPresetSnapshot:    ['POST', (id) => `/v1/presets/${encodeURIComponent(id)}/snapshot/load`, true],
  deletePresetSnapshot:  ['DELETE', (id) => `/v1/presets/${encodeURIComponent(id)}/snapshot`],

  // admin models
  adminListModels:   ['GET', () => '/v1/admin/models'],
  // warm=true additionally runs a 1-token generation through the real
  // generation path -- the server-owned readiness call (v1.38.0), so the
  // first real message doesn't pay the Metal kernel JIT.
  // NOT an admin route since v1.79.48: loading is what a generate request
  // already does, so it is gated like inference. Name kept -- every caller
  // is the models/chat Load button, and renaming buys nothing.
  adminLoadModel:    ['POST', (id, warm) => `/v1/models/${encodeURIComponent(id)}/load${warm ? '?warm=true' : ''}`],
  adminUnloadModel:  ['POST', (id) => `/v1/admin/models/${encodeURIComponent(id)}/unload`],
  // ONE server-owned unload+load(+warm): a browser-driven pair could strand
  // the model unloaded if the tab died between the calls. Load's shape.
  // The optional body (plan W1) is the model's load settings to load with,
  // {field: value|null} over the provider's `load_setting` fields, persisted
  // by the server -- ONE writer, the same model.heylook.toml write the models
  // page's editor makes; null = Auto (unset). The server makes the
  // unchanged-and-resident case a plain load, so sending the same choices
  // again does not restart a warm process.
  adminReloadModel:  ['POST', (id, warm) =>
    `/v1/admin/models/${encodeURIComponent(id)}/reload${warm ? '?warm=true' : ''}`, true],
  // The [scan] watch folders -- what the server DISCOVERS models from. A model
  // under one of these is served with its settings derived at load, and this list is
  // the only way to add models (import was retired in v2.0.72). PUT reloads
  // the router and answers with models_served, the observable consequence of
  // the edit.
  adminScanConfig:   ['GET', () => '/v1/admin/models/scan-config'],
  adminSetScanConfig:['PUT', () => '/v1/admin/models/scan-config', true],
  // The per-provider option schema (field type/bounds/enum/default + the
  // `effect` class saying WHEN a change takes effect). NOT under
  // /v1/admin/models -- that router's {model_id:path} would eat the path.
  adminModelOptions: ['GET', () => '/v1/admin/model-options'],
  // PATCH body {config:{key:value|null}}; null means "unset -- back to the
  // default" (the key is removed from the model's model.heylook.toml). Response carries
  // reload_required_fields (+ warning when the post-save reload failed).
  adminUpdateModel:  ['PATCH', (id) => `/v1/admin/models/${encodeURIComponent(id)}`, true],
  // Server-computed memory fit for a model + candidate (unsaved) config
  // edits. Read-only; the meter renders the response verbatim and NEVER
  // computes fit client-side (design doc §5).
  adminModelFit:     ['POST', (id) => `/v1/admin/models/${encodeURIComponent(id)}/fit`, true],
  // The chat template in force + which rung of the ladder produced it. Reads
  // files server-side, so it answers for models that are NOT loaded -- the
  // prompt format a model will load with is exactly what you want to see
  // before loading it. PUT writes an override file beside the weights (no
  // config write at all); DELETE removes it and the model falls back to
  // its own template. Both bind at LOAD, so the response's `stale` is what
  // says a reload is owed.
  adminChatTemplate:        ['GET', (id) => `/v1/admin/models/${encodeURIComponent(id)}/chat-template`],
  adminPreviewChatTemplate: ['POST', (id) => `/v1/admin/models/${encodeURIComponent(id)}/chat-template/preview`, true],
  adminSetChatTemplate:     ['PUT', (id) => `/v1/admin/models/${encodeURIComponent(id)}/chat-template`, true],
  adminDelChatTemplate:     ['DELETE', (id) => `/v1/admin/models/${encodeURIComponent(id)}/chat-template`],
  // Export the active cached prefix from a loaded MLX model to a .safetensors
  // file beside the weights (and optionally pin prefix_snapshot_path in
  // model.heylook.toml so it preloads on next load).
  adminSavePrefixSnapshot: ['POST', (id) => `/v1/admin/models/${encodeURIComponent(id)}/prefix-snapshot`, true],
  // What an image of each size costs a RESIDENT model, and the size its
  // engine resizes it to where the engine says (plan W4). 409 when the model
  // is not loaded: planning never loads one.
  imagePlan: ['POST', (id) => `/v1/models/${encodeURIComponent(id)}/image-plan`, true],

  // operational settings + observability logs (/v1/admin/config)
  adminGetConfig:      ['GET', () => '/v1/admin/config'],
  adminSetConfig:      ['PUT', () => '/v1/admin/config', true],
  adminGetLogs:        ['GET', (stream, limit) =>
    `/v1/admin/config/logs?stream=${encodeURIComponent(stream)}&limit=${encodeURIComponent(limit)}`],

  // managed storage inventory & safe pruning (/v1/admin/storage)
  adminGetStorage:   ['GET', () => '/v1/admin/storage'],
  adminPruneStorage: ['POST', () => '/v1/admin/storage/prune', true],

  // loom opt-in weave persistence (/api/applets/loom/weaves)
  listLoomWeaves:    ['GET', () => '/api/applets/loom/weaves'],
  getLoomWeave:      ['GET', (id) => `/api/applets/loom/weaves/${encodeURIComponent(id)}`],
  saveLoomWeave:     ['PUT', (id) => `/api/applets/loom/weaves/${encodeURIComponent(id)}`, true],
  deleteLoomWeave:   ['DELETE', (id) => `/api/applets/loom/weaves/${encodeURIComponent(id)}`],
};

// A call's arguments are split by the builder's declared arity: path
// arguments, then the body, then options. `Function.length` stops counting at
// the first default parameter, so a builder written with defaults reads as
// arity 0: its arguments land in the body and options slots and every call is
// sent with the defaults. Refused here, at load, where it is loud.
function pathArity(name, buildPath) {
  if (String(buildPath).split('=>')[0].includes('=')) {
    throw new Error(`api route "${name}": a path builder cannot take default parameters`);
  }
  return buildPath.length;
}

function makeCall(name, method, buildPath, hasBody) {
  const arity = pathArity(name, buildPath);
  return (...args) => {
    const pathArgs = args.slice(0, arity);
    const body = hasBody ? args[arity] : undefined;
    const opts = args[arity + (hasBody ? 1 : 0)] || {};
    return request(method, buildPath(...pathArgs), body, opts);
  };
}

function parseContentDispositionFilename(header, fallback) {
  const m = /filename="?([^";\r\n]+)"?/i.exec(header || '');
  return m?.[1]?.trim() || fallback;
}

export const api = {
  ...Object.fromEntries(
    Object.entries(ROUTES).map(([name, [method, buildPath, hasBody]]) =>
      [name, makeCall(name, method, buildPath, hasBody)]),
  ),
  async exportPresets({ format = 'json', id = null } = {}, { signal } = {}) {
    const qs = new URLSearchParams({ format });
    if (id != null && id !== '') qs.set('id', String(id));
    const res = await fetch(`/v1/presets/export?${qs.toString()}`, {
      method: 'GET',
      headers: { 'X-Request-ID': requestId() },
      cache: 'no-store',
      signal,
    });
    if (res.headers.get('X-Heylook-Session') === '1') markSession(true);
    if (!res.ok) throw await httpError(res);
    const fallback = `heylook-presets-${format === 'md' ? 'markdown' : 'json'}.zip`;
    const filename = parseContentDispositionFilename(res.headers.get('content-disposition'), fallback);
    return { blob: await res.blob(), filename };
  },
  async importPresets(files, { dryRun = true, overwrite = false } = {}, { signal } = {}) {
    const fd = new FormData();
    for (const f of files ?? []) fd.append('files', f, f.name);
    const qs = new URLSearchParams({
      dry_run: dryRun ? 'true' : 'false',
      overwrite: overwrite ? 'true' : 'false',
    });
    const res = await fetch(`/v1/presets/import?${qs.toString()}`, {
      method: 'POST',
      headers: { 'X-Request-ID': requestId() },
      body: fd,
      signal,
    });
    if (res.headers.get('X-Heylook-Session') === '1') markSession(true);
    if (!res.ok) throw await httpError(res);
    return res.json();
  },
};
