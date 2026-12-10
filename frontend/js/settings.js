// Sampler settings and per-surface SettingsBag factory.
//
// Every key defaults to null = "use backend cascade" (global floor -> vendor
// -> the model's config -> request). samplerParams() copies ONLY non-null keys
// so omitted params respect the cascade -- this is a real integration contract,
// preserve it exactly.
//
// Each applet creates its own isolated bag via createSettingsBag() and passes
// it to createSettingsPanel() (core/ui/settings-panel.js) and createPresetBar()
// so Chat, Loom, and future workbenches never leak sampler state across each
// other. The module-level wrappers below delegate to defaultSettingsBag for
// backwards compatibility with existing unit tests and utilities.

import { createSettingsPanel } from '../core/ui/settings-panel.js';

export const PARAM_META = {
  // THREE states, not a checkbox (v1.79.62): null = the model's own default
  // (the server's cascade answer, labelled with its value when the page
  // knows it), true = on, false = off.
  // ONE control for the switch and the depth (owner, 2026-09-25): Model
  // default / Off / each of the template's own levels. It writes the
  // same two keys it always stored, so presets and documents are unchanged;
  // `reasoning_effort` has no row of its own (`foldedInto`).
  enable_thinking:         { label: 'Thinking', type: 'thinking', section: 'thinking', requiresCap: 'thinking' },
  // Thinking DEPTH (plan W2): no list of levels lives here. The options are
  // the CURRENT model's own values, detected from its chat template and read
  // off the model row (`engine.thinking.depth`), in the template's spelling.
  reasoning_effort:        { label: 'Thinking depth', type: 'depth', section: 'thinking', requiresCap: 'reasoning_effort',
                             foldedInto: 'enable_thinking' },
  // Hard cap on thinking tokens (plan W7), enforced by the engine.
  thinking_budget_tokens:  { label: 'Thinking token cap', type: 'number', min: 1, max: 65536, step: 1, section: 'thinking',
                             requiresCap: 'thinking_budget', sub: true, blank: 'no cap' },
  temperature:             { label: 'Temperature', type: 'number', min: 0, max: 2, step: 0.05, section: 'core' },
  max_tokens:              { label: 'Max tokens', type: 'number', min: 1, max: 65536, step: 1, section: 'core' },
  top_p:                   { label: 'Top-p', type: 'number', min: 0, max: 1, step: 0.01, section: 'core' },
  top_k:                   { label: 'Top-k', type: 'number', min: 0, max: 500, step: 1, section: 'core' },
  min_p:                   { label: 'Min-p', type: 'number', min: 0, max: 1, step: 0.01, section: 'advanced' },
  repetition_penalty:      { label: 'Repetition penalty', type: 'number', min: 0.5, max: 2, step: 0.01, section: 'advanced' },
  repetition_context_size: { label: 'Repetition context', type: 'number', min: 1, max: 8192, step: 1, section: 'advanced',
                             note: 'Tokens the penalties look back over (on gguf, the prompt\'s tail too).' },
  presence_penalty:        { label: 'Presence penalty', type: 'number', min: 0, max: 2, step: 0.01, section: 'advanced' },
  loop_contrast:           { label: 'Loop contrast', type: 'number', min: 0, max: 2, step: 0.05, section: 'advanced',
                             requiresCap: 'loop_contrast', blank: 'off',
                             note: 'Adaptive contrast between final and prior loop passes (try 0.75–1.5) to sharpen voice and reasoning; disables speculative drafting while active.' },
  layer_contrast:          { label: 'Layer contrast', type: 'number', min: 0, max: 2, step: 0.05, section: 'advanced',
                             requiresCap: 'layer_contrast', blank: 'off',
                             note: 'Adaptive DoLa contrast between final and upper-middle layers (try 0.5–1.2) to sharpen voice and factuality; bypasses thinking when enabled and disables speculative drafting while active.' },
  steering:                { label: 'Activation steering', type: 'steering', min: -2, max: 2, step: 0.05, section: 'advanced',
                             requiresCap: 'steering', blank: 'off',
                             note: 'Continuous post-prefix residual steering (-2 to +2 per axis); bypasses thinking and preserves prefix cache and speculative drafting.' },
  seed:                    { label: 'Seed', type: 'number', min: 0, max: Number.MAX_SAFE_INTEGER, step: 1, section: 'advanced' },
};

const STEERING_AXIS_RE = /^[A-Za-z0-9_-]{1,64}$/;
const STEERING_ZERO_EPS = 1e-6;

function fmtSteeringNum(n) {
  const rounded = Number(Number(n).toFixed(3));
  return `${rounded >= 0 ? '+' : ''}${rounded}`;
}

export function formatSteeringSummary(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return '';
  return Object.entries(value)
    .filter(([, v]) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) >= STEERING_ZERO_EPS)
    .map(([k, v]) => `${k} ${fmtSteeringNum(v)}`)
    .join(', ');
}

export function normalizeSteeringObject(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const out = {};
  for (const [k, raw] of Object.entries(value)) {
    if (!STEERING_AXIS_RE.test(k)) return null;
    if (typeof raw !== 'number' || !Number.isFinite(raw)) return null;
    if (Math.abs(raw) >= STEERING_ZERO_EPS) {
      out[k] = Number(raw.toFixed(4));
    }
  }
  const keys = Object.keys(out);
  if (!keys.length || keys.length > 32) return null;
  return out;
}

function emptySettings() {
  return Object.fromEntries(Object.keys(PARAM_META).map((k) => [k, null]));
}

// Is `v` a STRUCTURALLY usable value for `key`? Type and shape only.
// Deliberately does NOT range-check against PARAM_META's min/max widget hints.
function valid(key, v) {
  if (v === null || v === undefined) return false;
  const meta = PARAM_META[key];
  if (!meta) return false;
  if (meta.type === 'number') return typeof v === 'number' && Number.isFinite(v);
  if (meta.type === 'thinking') return v === true || v === false;
  if (meta.type === 'select') return meta.options.includes(v);
  if (meta.type === 'depth') return typeof v === 'string' && /^[A-Za-z0-9_-]{1,32}$/.test(v);
  if (meta.type === 'steering') {
    if (!v || typeof v !== 'object' || Array.isArray(v)) return false;
    const entries = Object.entries(v);
    if (!entries.length || entries.length > 32) return false;
    return entries.every(([ax, w]) => (
      STEERING_AXIS_RE.test(ax)
      && typeof w === 'number'
      && Number.isFinite(w)
      && w >= -2
      && w <= 2
    ));
  }
  if (meta.type === 'checkbox') return typeof v === 'boolean';
  return true;
}

function mergeKnown(src) {
  const out = emptySettings();
  const unusable = [];
  const unknown = [];
  for (const [k, v] of Object.entries(src ?? {})) {
    if (!(k in out)) { unknown.push(k); continue; }
    if (v === null || v === undefined) continue;
    if (valid(k, v)) {
      out[k] = PARAM_META[k].type === 'steering' ? normalizeSteeringObject(v) : v;
    } else unusable.push(k);
  }
  return { values: out, unusable, unknown };
}

export function unrepresentableNote(report, noun) {
  const lost = [...(report?.unusable ?? []), ...(report?.unknown ?? [])];
  if (!lost.length) return null;
  return `This ${noun} stores settings this panel cannot show (${lost.join(', ')}). `
    + 'Changing a setting here will drop them.';
}

export function defaultText(v) {
  if (v === null || v === undefined) return null;
  if (v === true) return 'on';
  if (v === false) return 'off';
  if (typeof v === 'object' && !Array.isArray(v)) return formatSteeringSummary(v) || 'off';
  return String(v);
}

export function rowSteering(row) {
  return row?.engine?.steering ?? null;
}

export function rowThinking(row) {
  const thinking = row?.engine?.thinking ?? null;
  return thinking ? { ...thinking, origin: row.engine.template?.origin?.value ?? null } : null;
}

export function rowModel(row) {
  return row
    ? { caps: row.capabilities ?? [], thinking: rowThinking(row), steering: rowSteering(row) }
    : null;
}

export function keyOffered(key, model) {
  const meta = PARAM_META[key];
  if (meta.requiresCap && !model.caps.includes(meta.requiresCap)) return false;
  if (key === 'thinking_budget_tokens' && model.thinking?.budget?.enforced === false) return false;
  return true;
}

export function depthOffered(value, thinking) {
  if (!thinking) return true;
  const depth = thinking.depth;
  if (!depth) return false;
  if (depth.unknown === 'verbatim') return true;
  return depth.values.includes(value) || Object.hasOwn(depth.aliases ?? {}, value);
}

export function inapplicable(values, model) {
  if (!model) return [];
  const out = [];
  for (const [key, value] of Object.entries(values ?? {})) {
    if (value === null || value === undefined || !(key in PARAM_META)) continue;
    if (!keyOffered(key, model)) {
      out.push({ key, value, why: key === 'thinking_budget_tokens' && model.caps.includes('thinking_budget')
        ? 'this engine cannot enforce a thinking cap'
        : `this model has no ${PARAM_META[key].label.toLowerCase()} control` });
    } else if (key === 'reasoning_effort' && !depthOffered(value, model.thinking)) {
      const offered = model.thinking?.depth?.values ?? [];
      out.push({ key, value, why: offered.length
        ? `this model's template offers ${offered.join(', ')}`
        : "this model's template has no thinking depth" });
    } else if (key === 'steering' && Array.isArray(model.steering?.axes)) {
      const offered = model.steering.axes;
      const missing = Object.keys(value ?? {}).filter((ax) => !offered.includes(ax));
      if (missing.length) {
        out.push({ key, value, why: offered.length
          ? `this model offers ${offered.join(', ')}`
          : 'this model offers no steering axes' });
      }
    }
  }
  return out;
}

export function withoutInapplicable(values, model) {
  const out = { ...(values ?? {}) };
  for (const { key } of inapplicable(out, model)) delete out[key];
  return out;
}

export function droppedNote(dropped) {
  if (!dropped?.length) return null;
  const items = dropped.map(({ key, value, why }) => `${PARAM_META[key].label} "${defaultText(value)}" (${why})`);
  return `Removed settings this model can't use: ${items.join('; ')}.`;
}

export function thinkingChoice(thinking, values = defaultSettingsBag.raw()) {
  const depth = thinking?.depth ?? null;
  const off = new Set(depth?.off ?? []);
  const stored = values.reasoning_effort ?? null;
  const canon = stored === null || !depth ? null : (depth.aliases?.[stored] ?? stored);
  if (values.enable_thinking === false || (canon !== null && off.has(canon))) return 'off';
  if (canon !== null) return `level:${depthOffered(stored, thinking) ? canon : stored}`;
  if (values.enable_thinking === true) return 'on';
  return '';
}

export function defaultDepthIsOff(thinking, samplerDefaults) {
  const depth = thinking?.depth ?? null;
  if (!depth) return false;
  const raw = samplerDefaults?.reasoning_effort ?? depth.default ?? null;
  if (raw === null) return false;
  const canon = depth.aliases?.[raw] ?? raw;
  return (depth.off ?? []).includes(canon);
}

export function defaultOnDepthLevel(thinking) {
  const depth = thinking?.depth ?? null;
  if (!depth) return null;
  const off = new Set(depth.off ?? []);
  const levels = (depth.values ?? []).filter((v) => !off.has(v));
  const raw = depth.default ?? null;
  const canon = raw === null ? null : (depth.aliases?.[raw] ?? raw);
  if (canon && levels.includes(canon)) return canon;
  return levels[0] ?? null;
}

export function documentScopeNote(noun, hasActive) {
  return hasActive
    ? `Applies to this ${noun} — changes save as you make them.`
    : `The next ${noun} you start is created with these. Not saved until then.`;
}

function toMessagesParams(bagParams) {
  const { enable_thinking, thinking_budget_tokens, ...out } = bagParams;
  if (thinking_budget_tokens !== undefined) {
    out.thinking = { budget_tokens: thinking_budget_tokens };
    if (enable_thinking !== undefined) out.thinking.type = enable_thinking ? 'enabled' : 'disabled';
  } else if (enable_thinking !== undefined) {
    out.thinking = enable_thinking;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Isolated per-applet / per-surface SettingsBag.
// ---------------------------------------------------------------------------

export function createSettingsBag(initial = null) {
  let cache = initial ? mergeKnown(initial).values : emptySettings();
  const listeners = new Set();

  function fire() {
    for (const cb of listeners) {
      try { cb(); } catch { /* isolate */ }
    }
  }

  function snapshot() {
    const out = {};
    for (const key of Object.keys(PARAM_META)) {
      const v = cache[key];
      if (v !== null && v !== undefined) out[key] = v;
    }
    return out;
  }

  function apply(params, { silent = false } = {}) {
    const { values, unusable, unknown } = mergeKnown(params);
    cache = values;
    if (!silent) fire();
    return { unusable, unknown };
  }

  function reconcile(model) {
    const dropped = inapplicable(cache, model);
    if (!dropped.length) return dropped;
    for (const { key } of dropped) cache[key] = null;
    fire();
    return dropped;
  }

  function bagSamplerParams(model = null) {
    return withoutInapplicable(snapshot(), model);
  }

  function onChange(cb) {
    listeners.add(cb);
    return () => listeners.delete(cb);
  }

  function bindDocument({ activeId, updateDoc, onError, onHide, delay = 400 }) {
    let timer = null;
    let pending = null;
    const flush = (opts = {}) => {
      clearTimeout(timer);
      timer = null;
      if (!pending) return Promise.resolve();
      const { id, params } = pending;
      pending = null;
      return Promise.resolve(updateDoc(id, { params }, opts))
        .catch(onError || (() => {}));
    };
    const unsub = onChange(() => {
      const id = activeId();
      if (!id) return;
      if (pending && pending.id !== id) flush();
      pending = { id, params: snapshot() };
      clearTimeout(timer);
      timer = setTimeout(flush, delay);
    });
    const offHide = onHide?.(() => flush({ keepalive: true }));
    const teardown = () => { offHide?.(); unsub(); flush(); };
    teardown.flush = flush;
    return teardown;
  }

  return {
    raw: () => cache,
    get: (key) => cache[key],
    set(key, value) {
      cache[key] = value;
      fire();
    },
    setMany(values) {
      Object.assign(cache, values);
      fire();
    },
    reset() {
      apply({});
    },
    snapshot,
    apply,
    hydrate: (doc) => apply(doc?.params ?? {}, { silent: true }),
    reconcile,
    samplerParams: bagSamplerParams,
    messagesParams: (model = null) => toMessagesParams(bagSamplerParams(model)),
    thinkingChoice: (thinking) => thinkingChoice(thinking, cache),
    onChange,
    bindDocument,
  };
}

// Legacy singleton bag delegated to by module-level wrappers & existing tests.
export const defaultSettingsBag = createSettingsBag();

export function getSetting(key) { return defaultSettingsBag.get(key); }
export function onSettingsChange(cb) { return defaultSettingsBag.onChange(cb); }
export function setSettings(values) { defaultSettingsBag.setMany(values); }
export function setSetting(key, value) { defaultSettingsBag.set(key, value); }
export function resetSettings() { defaultSettingsBag.reset(); }
export function snapshotSettings() { return defaultSettingsBag.snapshot(); }
export function applySettings(params, opts) { return defaultSettingsBag.apply(params, opts); }
export function reconcileSettings(model) { return defaultSettingsBag.reconcile(model); }
export function samplerParams(model = null) { return defaultSettingsBag.samplerParams(model); }
export function messagesParams(model = null) { return defaultSettingsBag.messagesParams(model); }
export function bindDocumentParams(opts) { return defaultSettingsBag.bindDocument(opts); }
export function hydrateDocParams(doc) { return defaultSettingsBag.hydrate(doc); }

export function buildSettingsPanel(opts = {}) {
  return createSettingsPanel({ bag: defaultSettingsBag, ...opts });
}
