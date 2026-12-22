import { createEl } from './utils.js';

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
// other.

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
  preserve_thinking:       { label: "Prior turns' thinking", type: 'tristate', section: 'thinking',
                             requiresCap: 'preserve_thinking',
                             trueLabel: 'Include', falseLabel: 'Drop',
                             defaultTrueLabel: 'included', defaultFalseLabel: 'dropped',
                             note: 'Whether Turn 2+ sees earlier thinking blocks, or only visible replies. History is always saved.' },
  // Hard cap on thinking tokens (plan W7), enforced by the engine (0 = uncap).
  thinking_budget_tokens:  { label: 'Thinking token cap', type: 'number', min: 0, max: 65536, step: 1, section: 'thinking',
                             requiresCap: 'thinking_budget', sub: true, blank: 'no cap' },
  thinking_loop_guard:     { label: 'Thinking loop guard', type: 'select', options: ['off', 'standard', 'strict'],
                             section: 'advanced', requiresCap: 'thinking_loop_guard',
                             dependsOn: { enable_thinking: true },
                             note: 'Detects repeating loops inside thinking and closes cleanly so the answer continues (MLX only).' },
  // Text the model's thinking starts with (`thinking.prefix` on the wire).
  // Stored like seed; the server leaves it off on Continue and whenever
  // thinking resolves off, the same cases that hide this row.
  thinking_prefix:         { label: 'Thinking opener', type: 'text', section: 'thinking', requiresCap: 'thinking',
                             sub: true, dependsOn: { enable_thinking: true }, maxLength: 4096,
                             placeholder: 'e.g. Skip the obvious first idea. Start from one odd detail:',
                             note: 'The model\'s thinking starts with these words. Not used on Continue.' },
  temperature:             { label: 'Temperature', type: 'number', min: 0, max: 2, step: 0.05, section: 'core' },
  max_tokens:              { label: 'Max tokens', type: 'number', min: 1, max: 65536, step: 1, section: 'core' },
  top_p:                   { label: 'Top-p', type: 'number', min: 0, max: 1, step: 0.01, section: 'advanced' },
  top_k:                   { label: 'Top-k', type: 'number', min: 0, max: 500, step: 1, section: 'advanced' },
  min_p:                   { label: 'Min-p', type: 'number', min: 0, max: 1, step: 0.01, section: 'advanced' },
  top_n_sigma:             { label: 'Top-n sigma', type: 'number', min: -1, max: 10, step: 0.1, section: 'advanced', blank: 'off',
                             note: 'Drops outlier tail logits more than n standard deviations below the top logit (<= 0 off).' },
  xtc_probability:         { label: 'XTC probability', type: 'number', min: 0, max: 1, step: 0.05, section: 'advanced', blank: 'off',
                             note: 'Softly suppresses predictable cliché tokens on visible replies (deterministic SS_XTC on MLX, lossless with drafting).' },
  xtc_threshold:           { label: 'XTC threshold', type: 'number', min: 0, max: 1, step: 0.01, section: 'advanced', sub: true,
                             dependsOn: { xtc_probability: '>0' },
                             note: 'Minimum probability for XTC targets (> 0.5 is a no-op; default 0.10).' },
  repetition_penalty:      { label: 'Repetition penalty', type: 'number', min: 0.1, max: 2, step: 0.01, section: 'advanced' },
  repetition_context_size: { label: 'Repetition context', type: 'number', min: 1, max: 8192, step: 1, section: 'advanced',
                             note: 'Tokens the penalties look back over (on gguf, the prompt\'s tail too).' },
  presence_penalty:        { label: 'Presence penalty', type: 'number', min: 0, max: 2, step: 0.01, section: 'advanced' },
  layer_contrast:          { label: 'Layer contrast', type: 'number', min: 0, max: 2, step: 0.05, section: 'advanced',
                             requiresCap: 'layer_contrast', blank: 'off',
                             note: 'Adaptive DoLa contrast between final and upper-middle layers (try 0.5–1.2) to sharpen voice and factuality; bypasses thinking when enabled and disables speculative drafting while active.' },
  // max is the server's config.SEED_MAX (llama-server reserves 0xFFFFFFFF for a random seed).
  seed:                    { label: 'Seed', type: 'number', min: 0, max: 4294967294, step: 1, section: 'advanced' },
};

export const HELP_BADGE_LABELS = Object.freeze({
  drafting_lossless: Object.freeze({ label: 'Drafting: Lossless', tone: 'good' }),
  drafting_verify_hook: Object.freeze({ label: 'Drafting: Active', tone: 'neutral' }),
  drafting_disables: Object.freeze({ label: 'Disables Drafting', tone: 'warn' }),
  cache_preserved: Object.freeze({ label: 'Cache: Preserved', tone: 'good' }),
  cache_changes_prefix: Object.freeze({ label: 'Re-prefills Cache', tone: 'warn' }),
  reply_only: Object.freeze({ label: 'Reply-only (skips thinking)', tone: 'neutral' }),
  mlx_only: Object.freeze({ label: 'MLX-only', tone: 'neutral' }),
  gguf_prompt_tail: Object.freeze({ label: 'GGUF: scans prompt tail', tone: 'neutral' }),
  mlx_det_gguf_coin: Object.freeze({ label: 'MLX deterministic · GGUF coin-flip', tone: 'neutral' }),
});

export function formatHelpBadges(badges) {
  if (!Array.isArray(badges)) return [];
  const out = [];
  const seen = new Set();
  for (const raw of badges) {
    if (typeof raw !== 'string') continue;
    const key = raw.trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    const known = HELP_BADGE_LABELS[key];
    out.push(known ? { key, label: known.label, tone: known.tone } : { key, label: key.replace(/_/g, ' '), tone: 'neutral' });
  }
  return out;
}

export function derivePresetDraftingPill(preset) {
  const params = preset?.params;
  const lc = params?.layer_contrast;
  if (lc !== null && lc !== undefined && lc !== '' && Number(lc) > 0) {
    return { kind: 'off', label: 'Drafting off' };
  }
  const at = params?.adaptive_target;
  if (at !== null && at !== undefined && at !== '' && Number.isFinite(Number(at)) && Number(at) >= 0) {
    return { kind: 'off', label: 'Drafting off' };
  }
  return null;
}

// Merge server-authoritative capability, dependency, numeric bound, description,
// and contextual help rules from GET /v1/presets/schema onto PARAM_META without
// clobbering local UI presentation hints (label, section, step, note, blank).
export function hydratePresetSchema(schema) {
  const fields = schema?.sampler_fields;
  if (!fields || typeof fields !== 'object') return false;
  let updated = false;
  for (const [key, spec] of Object.entries(fields)) {
    const meta = PARAM_META[key];
    if (!meta || !spec || typeof spec !== 'object') continue;
    if ('capability' in spec) {
      if (spec.capability) meta.requiresCap = spec.capability;
      else delete meta.requiresCap;
    }
    if ('depends_on' in spec) meta.dependsOn = spec.depends_on ? { ...spec.depends_on } : null;
    if ('description' in spec) {
      if (typeof spec.description === 'string' && spec.description.trim()) {
        meta.description = spec.description.trim();
      } else if (spec.description === null) {
        delete meta.description;
      }
    }
    if ('help' in spec) {
      if (spec.help && typeof spec.help === 'object' && !Array.isArray(spec.help)) {
        meta.help = { ...spec.help };
      } else if (spec.help === null) {
        delete meta.help;
      }
    }
    if (meta.type === 'text' && typeof spec.max_length === 'number' && Number.isFinite(spec.max_length)) {
      meta.maxLength = spec.max_length;
    }
    if (meta.type === 'number') {
      if (typeof spec.min === 'number' && Number.isFinite(spec.min)) {
        meta.min = spec.min;
      } else if (
        spec.type === 'integer'
        && typeof spec.exclusive_min === 'number'
        && Number.isFinite(spec.exclusive_min)
      ) {
        meta.min = spec.exclusive_min + 1;
      }
      if (typeof spec.max === 'number' && Number.isFinite(spec.max)) {
        meta.max = spec.max;
      }
    }
    updated = true;
  }
  return updated;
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
  if (meta.type === 'thinking' || meta.type === 'tristate') return v === true || v === false;
  if (meta.type === 'select') return meta.options.includes(v);
  if (meta.type === 'depth') return typeof v === 'string' && /^[A-Za-z0-9_-]{1,32}$/.test(v);
  if (meta.type === 'checkbox') return typeof v === 'boolean';
  if (meta.type === 'text') return typeof v === 'string' && v.trim() !== '' && v.length <= (meta.maxLength ?? Infinity);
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
      out[k] = v;
    } else unusable.push(k);
  }
  return { values: out, unusable, unknown };
}

export function unrepresentableNote(report, noun) {
  const lost = [...(report?.unusable ?? []), ...(report?.unknown ?? [])];
  if (!lost.length) return null;
  return `This ${noun} stores settings this panel cannot show (${lost.join(', ')}). `
    + 'They stay stored until you change them.';
}

export function defaultText(v) {
  if (v === null || v === undefined) return null;
  if (v === true) return 'on';
  if (v === false) return 'off';
  return String(v);
}

export function rowThinking(row) {
  const thinking = row?.engine?.thinking ?? null;
  return thinking ? { ...thinking, origin: row.engine.template?.origin?.value ?? null } : null;
}

export function rowModel(row) {
  return row
    ? {
      id: row.id ?? null,
      caps: row.capabilities ?? [],
      thinking: rowThinking(row),
    }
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
  const items = dropped.map(({ key, value, why }) => {
    const text = PARAM_META[key].type === 'text' ? shortText(value) : defaultText(value);
    return `${PARAM_META[key].label} "${text}" (${why})`;
  });
  return `Removed settings this model can't use: ${items.join('; ')}.`;
}

export function thinkingChoice(thinking, values = {}) {
  const depth = thinking?.depth ?? null;
  const off = new Set(depth?.off ?? []);
  const stored = values.reasoning_effort ?? null;
  const canon = stored === null || !depth ? null : (depth.aliases?.[stored] ?? stored);
  if (values.enable_thinking === false || (canon !== null && off.has(canon))) return 'off';
  if (canon !== null) return `level:${depthOffered(stored, thinking) ? canon : stored}`;
  if (values.enable_thinking === true) return 'on';
  return '';
}

export function isOffDepth(thinking, raw) {
  const depth = thinking?.depth ?? null;
  if (!depth || raw == null) return false;
  const canon = depth.aliases?.[raw] ?? raw;
  return (depth.off ?? []).includes(canon);
}

export function defaultDepthIsOff(thinking, samplerDefaults) {
  const depth = thinking?.depth ?? null;
  if (!depth) return false;
  const raw = samplerDefaults?.reasoning_effort ?? depth.default ?? null;
  return isOffDepth(thinking, raw);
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

export function isThinkingOff(model, values = {}, { modelDefaults = null, samplerDefaults = null } = {}) {
  const caps = model?.caps ?? [];
  const thinking = model?.thinking ?? null;
  const choice = thinkingChoice(thinking, values);
  if (choice === 'off') return true;
  if (choice !== '') return false;
  const hasSwitch = caps.includes('thinking');
  const hasDepth = caps.includes('reasoning_effort') && (thinking?.depth?.values?.length ?? 0) > 0;
  if (!hasSwitch && !hasDepth) return true;
  if (hasSwitch) {
    const defThink = modelDefaults?.enable_thinking ?? samplerDefaults?.enable_thinking ?? null;
    if (defThink === false) return true;
  }
  return defaultDepthIsOff(thinking, samplerDefaults);
}

export function activeDepthLevel(model, values = {}, { modelDefaults = null, samplerDefaults = null } = {}) {
  if (isThinkingOff(model, values, { modelDefaults, samplerDefaults })) return null;
  const caps = model?.caps ?? [];
  const thinking = model?.thinking ?? null;
  const depth = thinking?.depth ?? null;
  if (!caps.includes('reasoning_effort') || !(depth?.values?.length > 0)) return null;
  const raw = values?.reasoning_effort ?? samplerDefaults?.reasoning_effort ?? defaultOnDepthLevel(thinking) ?? null;
  if (raw == null || isOffDepth(thinking, raw)) return null;
  return depth.aliases?.[raw] ?? raw;
}

export function documentScopeNote(noun, hasActive) {
  return hasActive
    ? `Applies to this ${noun} — changes save as you make them.`
    : `The next ${noun} you start is created with these. Not saved until then.`;
}

// A text setting can run to thousands of characters: a summary quotes its start.
export function shortText(value, max = 32) {
  const flat = String(value ?? '').replace(/\s+/g, ' ').trim();
  return flat.length > max ? `${flat.slice(0, max - 1).trimEnd()}\u2026` : flat;
}

function formatCarriedItem(key, value) {
  if (key === 'enable_thinking') return value ? 'Thinking on' : 'Thinking off';
  if (key === 'reasoning_effort') return `Depth ${value}`;
  if (key === 'preserve_thinking') return value ? 'Prior thinking included' : 'Prior thinking dropped';
  if (PARAM_META[key]?.type === 'text') return `${PARAM_META[key].label} "${shortText(value)}"`;
  if (typeof value === 'boolean') return `${PARAM_META[key]?.label ?? key} ${value ? 'on' : 'off'}`;
  return `${PARAM_META[key]?.label ?? key} ${value}`;
}

export function formatCarriedSummary(params, keys) {
  const list = Array.isArray(keys) ? keys : Object.keys(params ?? {});
  if (!list.length) return '';
  const shown = list.slice(0, 3).map((k) => formatCarriedItem(k, params?.[k]));
  const extra = list.length - shown.length;
  return extra > 0 ? `${shown.join(', ')} +${extra} more` : shown.join(', ');
}

export function carrySamplerParamsForNewDoc(bag, model = null, baseParams = null) {
  const reconciled = bag ? bag.samplerParams(model) : {};
  const base = baseParams && typeof baseParams === 'object' ? baseParams : {};
  const carriedKeys = [];
  for (const key of Object.keys(reconciled)) {
    if (reconciled[key] !== base[key]) carriedKeys.push(key);
  }
  return {
    params: reconciled,
    carriedKeys,
    summary: formatCarriedSummary(reconciled, carriedKeys),
  };
}

export function createCarriedBar() {
  const textEl = createEl('span', { class: 'carried-bar__text' });
  const resetBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost carried-bar__reset',
  }, ['Reset']);
  const dismissBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost carried-bar__dismiss',
    'aria-label': 'Dismiss carried overrides notice',
  }, ['×']);
  const el = createEl('div', { class: 'carried-bar', role: 'status', hidden: true }, [
    textEl, resetBtn, dismissBtn,
  ]);
  let onResetFn = null;
  const clear = () => {
    onResetFn = null;
    textEl.textContent = '';
    el.hidden = true;
  };
  const show = (summary, onReset = null) => {
    if (!summary) { clear(); return; }
    onResetFn = typeof onReset === 'function' ? onReset : null;
    textEl.textContent = summary;
    resetBtn.hidden = !onResetFn;
    el.hidden = false;
  };
  resetBtn.addEventListener('click', () => {
    const fn = onResetFn;
    clear();
    fn?.();
  });
  dismissBtn.addEventListener('click', clear);
  return { element: el, show, clear };
}

export function toMessagesParams(bagParams) {
  // thinking_prefix is dropped, not nested under `thinking`: Loom is the one
  // caller, its forks continue partial replies (which the engines refuse with
  // an opener, 400), and loom/substrates.js passes a `thinking` object through
  // whole. Chat sends its opener through the conversation route instead.
  const { enable_thinking, thinking_budget_tokens, thinking_prefix, ...out } = bagParams;
  if (enable_thinking === false) {
    // Switching thinking off must never carry a stale reasoning_effort depth
    // that off_rejects_depth templates refuse with 400.
    delete out.reasoning_effort;
  }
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
  let stored = {}; // what the open document holds; see bindDocument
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

  // Saves send what CHANGED (`params_patch`), never the whole bag: a page whose
  // load failed holds an empty bag, and a whole-bag write from it erased every
  // stored setting. `stored` is what the document holds as far as this bag
  // knows; `unsaved` collects each document's changes until the server has
  // answered for them, so an aborted or failed PUT rides along with the next.
  function bindDocument({ activeId, updateDoc, onError, onHide, delay = 400 }) {
    let timer = null;
    let pendingId = null;
    let chain = null;
    let seq = 0;
    const unsaved = new Map(); // docId -> { key: value | null }
    const keepaliveSeqByDoc = new Map();
    let activePut = null;
    const settle = (id, patch) => {
      const held = unsaved.get(id);
      if (!held) return;
      for (const [k, v] of Object.entries(patch)) if (Object.is(held[k], v)) delete held[k];
      if (!Object.keys(held).length) unsaved.delete(id);
    };
    const dispatch = (id, { keepalive = false } = {}) => {
      const mySeq = ++seq;
      if (keepalive) {
        keepaliveSeqByDoc.set(id, mySeq);
        if (activePut && activePut.docId === id) {
          activePut.ctrl.abort();
          activePut = null;
        }
      }
      const put = () => {
        if (!keepalive && (keepaliveSeqByDoc.get(id) ?? 0) > mySeq) return Promise.resolve();
        const patch = { ...unsaved.get(id) };
        if (!Object.keys(patch).length) return Promise.resolve();
        const sent = (res) => { settle(id, patch); return res; };
        if (keepalive) {
          return Promise.resolve(updateDoc(id, { params_patch: patch }, { keepalive: true })).then(sent);
        }
        const ctrl = new AbortController();
        const entry = { docId: id, ctrl };
        activePut = entry;
        return Promise.resolve(
          updateDoc(id, { params_patch: patch }, { keepalive: false, signal: ctrl.signal }),
        ).then(sent).finally(() => {
          if (activePut === entry) activePut = null;
        });
      };
      const next = keepalive ? put() : (chain ?? Promise.resolve()).then(put);
      chain = next.catch((err) => {
        if (err?.name === 'AbortError') return;
        (onError || (() => {}))(err);
      });
      return chain;
    };
    const flush = (opts = {}) => {
      clearTimeout(timer);
      timer = null;
      if (!pendingId) return Promise.resolve();
      const id = pendingId;
      pendingId = null;
      return dispatch(id, opts);
    };
    const unsub = onChange(() => {
      const id = activeId();
      if (!id) return;
      const now = snapshot();
      const patch = {};
      for (const key of Object.keys(PARAM_META)) {
        if (!Object.is(now[key], stored[key])) patch[key] = now[key] ?? null;
      }
      stored = now;
      if (!Object.keys(patch).length) return;
      if (pendingId && pendingId !== id) flush();
      unsaved.set(id, { ...unsaved.get(id), ...patch });
      pendingId = id;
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
    hydrate(doc) {
      const report = apply(doc?.params ?? {}, { silent: true });
      stored = snapshot();
      return report;
    },
    // A document was just created holding `params`; the bag keeps its values.
    markStored(params) { stored = { ...params }; },
    reconcile,
    samplerParams: bagSamplerParams,
    messagesParams: (model = null) => toMessagesParams(bagSamplerParams(model)),
    thinkingChoice: (thinking) => thinkingChoice(thinking, cache),
    onChange,
    bindDocument,
  };
}
