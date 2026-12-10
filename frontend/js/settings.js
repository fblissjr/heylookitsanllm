// Sampler settings. Every key defaults to null = "use backend cascade"
// (global floor -> vendor -> the model's config -> request). samplerParams()
// copies ONLY non-null keys so omitted params respect the cascade -- this is a
// real integration contract, preserve it exactly.

import { createEl } from './utils.js';

export const PARAM_META = {
  // THREE states, not a checkbox (v1.79.62): null = the model's own default
  // (the server's cascade answer, labelled with its value when the page
  // knows it), true = on, false = off. The checkbox before it could only say
  // "on" or "unset", so an unset thinking model showed an unticked box while
  // the server had already decided -- and there was no way to ask for OFF.
  // ONE control for the switch and the depth (owner, 2026-09-25): Model
  // default / Off / each of the template's own levels. It writes the
  // same two keys it always stored, so presets and documents are unchanged;
  // `reasoning_effort` has no row of its own (`foldedInto`).
  // Section 'thinking' renders first, above the samplers (owner, 2026-09-26):
  // it is the control people open the drawer for, and it no longer has to
  // hold the Advanced group open.
  enable_thinking:         { label: 'Thinking', type: 'thinking', section: 'thinking', requiresCap: 'thinking' },
  // Thinking DEPTH (plan W2): no list of levels lives here. The options are
  // the CURRENT model's own values, detected from its chat template and read
  // off the model row (`engine.thinking.depth`), in the template's spelling.
  // 'auto' = send nothing, the template's own default.
  reasoning_effort:        { label: 'Thinking depth', type: 'depth', section: 'thinking', requiresCap: 'reasoning_effort',
                             foldedInto: 'enable_thinking' },
  // A hard cap on thinking tokens (plan W7), enforced by the engine: past it
  // the thinking block is forced shut and the reply continues. Offered only
  // where the engine can close the model's thinking format. Empty = no cap.
  // A sub-row of Thinking (`sub`): shown only while the model will think,
  // and not at all where the engine says it cannot enforce one.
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

// A thinking cap below this many tokens ends the thought almost as it starts;
// the row says so rather than refusing (the backend's range is what bounds it).
const SMALL_THINKING_CAP = 64;

function emptySettings() {
  return Object.fromEntries(Object.keys(PARAM_META).map((k) => [k, null]));
}

// Is `v` a STRUCTURALLY usable value for `key`? Type and shape only.
//
// It deliberately does NOT range-check against PARAM_META's min/max. Those are
// input-widget hints -- step, slider bounds, what a sane number looks like --
// and they are NOT the backend's validation range: `max_tokens` caps at 65536
// here while a gguf model can hold a context far past that, so a stored 100000
// is legal, useful, and something the panel has no business rejecting.
function valid(key, v) {
  if (v === null || v === undefined) return false;   // absent IS the cascade
  const meta = PARAM_META[key];
  if (!meta) return false;
  if (meta.type === 'number') return typeof v === 'number' && Number.isFinite(v);
  if (meta.type === 'thinking') return v === true || v === false;
  if (meta.type === 'select') return meta.options.includes(v);
  // Validity of a depth VALUE is per model: this checks the shape the server
  // stores, and reconcileSettings removes a word the model does not offer.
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

// THE STORE IS THE SOURCE OF TRUTH, so this function may not quietly disagree
// with it (owner rule). What it CAN do is fail to represent something, and the
// difference is the whole design here: anything it could not take is REPORTED,
// never swallowed.
//
// That matters because a value dropped here does not stay dropped -- it is
// destroyed. `snapshotSettings()` emits only the keys the panel holds, and
// `bindDocumentParams` PUTs that whole snapshot, so the next knob you touch
// writes a bag with the dropped key MISSING and the stored value is gone from
// DuckDB. A filter meant to keep a bad value off the wire silently deletes it
// from the record instead. Two ways that happens, and both are reported:
//
//   unusable -- a known key whose value this panel cannot represent at all
//               (a string where a number belongs, a NaN). Rare, and garbage
//               under any backend range.
//   unknown  -- a key the panel has no control for. NOT harmless: it is real
//               stored state that the next params PUT will erase, and the
//               silence is what makes that invisible.
//
// Callers surface these (hydrateDocParams -> the page's status line). Reporting
// rather than repairing is the point: the panel is a VIEW, and a view that
// edits the record to fit itself is the bug this comment exists to prevent.
function mergeKnown(src) {
  const out = emptySettings();
  const unusable = [];
  const unknown = [];
  for (const [k, v] of Object.entries(src ?? {})) {
    if (!(k in out)) { unknown.push(k); continue; }
    if (v === null || v === undefined) continue;      // absent = cascade
    if (valid(k, v)) {
      out[k] = PARAM_META[k].type === 'steering' ? normalizeSteeringObject(v) : v;
    } else unusable.push(k);
  }
  return { values: out, unusable, unknown };
}

// The one spelling of "the store holds sampler state this panel cannot show".
// It lives HERE, beside the function that decides what was lost, rather than in
// each page: it was briefly a copy in chat.js and notebook.js, which is the
// duplication this repo keeps paying for. Returns null when nothing was lost,
// so a caller is one `if` away from its own status line -- the pages disagree
// about how to SHOW a message, and only about that.
export function unrepresentableNote(report, noun) {
  const lost = [...(report?.unusable ?? []), ...(report?.unknown ?? [])];
  if (!lost.length) return null;
  return `This ${noun} stores settings this panel cannot show (${lost.join(', ')}). `
    + 'Changing a setting here will drop them.';
}

// NOT persisted, deliberately (v2.0.38). The panel is a VIEW of a document:
// `hydrateDocParams` overwrites it on every document select, so a stored copy
// was overwritten before anyone could read it in every case but one -- seeding
// the NEXT new document when none is open. Keeping that seed across a reload
// was the entire durable behaviour, and it was already lost the moment a reload
// with any conversation present hydrated conversations[0] over it. What the
// stored copy DID do was cross surfaces: chat and notebook share this module,
// so the last-hydrated document's params seeded the other page's next new
// document, per-browser and invisibly. In-memory keeps that within a session
// (documentScopeNote says so) instead of making it durable.
let cache = emptySettings();

export function getSetting(key) { return cache[key]; }

// Sampler-change listeners -- fired on any panel mutation so a surface can
// persist the panel elsewhere (chat binds this to PUT the active conversation's
// `params`). Return value is an unsubscribe fn (call it
// in the page's teardown so listeners don't outlive the mount).
const samplerListeners = new Set();
export function onSettingsChange(cb) {
  samplerListeners.add(cb);
  return () => samplerListeners.delete(cb);
}
function fireSettingsChange() {
  for (const cb of samplerListeners) { try { cb(); } catch { /* isolate */ } }
}

// Several keys, ONE change notification: the thinking control writes the
// switch and the depth together, and two notifications would be two PUTs.
export function setSettings(values) {
  Object.assign(cache, values);
  fireSettingsChange();
}

export function setSetting(key, value) {
  cache[key] = value;
  fireSettingsChange();
}

export function resetSettings() {
  applySettings({});
}

// Every non-null key the panel holds, raw (zeros included, as requests send
// them): the document's params PUT. A preset save goes through samplerParams
// instead, so it keeps only what the selected model can use.
export function snapshotSettings() {
  const out = {};
  for (const key of Object.keys(PARAM_META)) {
    const v = cache[key];
    if (v !== null && v !== undefined) out[key] = v;
  }
  return out;
}

// Preset apply: the preset's params become the whole panel state -- absent
// keys revert to null (backend cascade), matching "a preset IS the settings".
// `silent`: skip firing listeners -- used when HYDRATING the panel from a
// conversation's stored params, so loading a conversation doesn't immediately
// PUT its own params straight back.
export function applySettings(params, { silent = false } = {}) {
  const { values, unusable, unknown } = mergeKnown(params);
  cache = values;
  if (!silent) fireSettingsChange();
  return { unusable, unknown };
}

// ---------------------------------------------------------------------------
// What the selected model can use. ONE rule, read by every path that decides
// it: the panel's rows, the request, a preset save, and the reconcile that
// removes what the model cannot use from the document (owner, 2026-09-27).
//
// `model` is { caps, thinking }: the row's capabilities and its template's
// thinking controls (`rowModel`). null = the row is not known yet, and then
// nothing is judged -- removing a value on a guess would destroy it.
//
// Until v2.0.184 a value the model could not use was KEPT in the document and
// only left off the wire, so switching back restored it (plan W2). The cost
// was a stored value that silently did nothing: a conversation saying Off on
// a model running xhigh, and presets carrying settings no row showed. Now
// stored, shown and sent are the same bag, and every removal is named.
// ---------------------------------------------------------------------------

export function rowSteering(row) {
  return row?.engine?.steering ?? null;
}

// Build the rule's input from a /v1/models row.
export function rowModel(row) {
  return row
    ? { caps: row.capabilities ?? [], thinking: rowThinking(row), steering: rowSteering(row) }
    : null;
}

// Does the model have a control for `key` at all? The panel builds a row
// exactly where this is true.
function keyOffered(key, model) {
  const meta = PARAM_META[key];
  if (meta.requiresCap && !model.caps.includes(meta.requiresCap)) return false;
  // The engine says it cannot enforce a cap: a field that visibly does
  // nothing is worse than no field.
  if (key === 'thinking_budget_tokens' && model.thinking?.budget?.enforced === false) return false;
  return true;
}

// The keys in `values` this model cannot use, each with the reason in words.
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

// Remove from the panel -- and so from the open document, whose params PUT
// the change fires -- whatever the model cannot use. Returns what went, for
// the page to say (droppedNote). Call it wherever the model or the values
// can have changed under the panel: a document load, a model switch, a
// preset apply.
export function reconcileSettings(model) {
  const dropped = inapplicable(cache, model);
  if (!dropped.length) return dropped;
  for (const { key } of dropped) cache[key] = null;
  fireSettingsChange();
  return dropped;
}

// The one spelling of a removal, for the page's status line. null = nothing.
export function droppedNote(dropped) {
  if (!dropped?.length) return null;
  const items = dropped.map(({ key, value, why }) => `${PARAM_META[key].label} "${defaultText(value)}" (${why})`);
  return `Removed settings this model can't use: ${items.join('; ')}.`;
}

// Request-body params: the snapshot, zeros included -- a 0 is the backend's
// explicit OFF (samplers.KNOBS_OFF) and beats the model's own layers (a GGUF
// header's top_k of 20, a per-model presence penalty); dropping it handed
// the notebook's /v1/messages the model default while chat's stored params
// sent the 0. Less what the CURRENT model cannot use, by the same rule the
// reconcile applies -- normally a no-op, since the reconcile already removed
// it; it matters only before a row is known and for a key a model switch has
// not yet reconciled.
export function samplerParams(model = null) {
  return withoutInapplicable(snapshotSettings(), model);
}

// Whether `value` is a thinking depth the model offers, read off its
// `engine.thinking` (the server's thinking_controls.check_depth, mirrored).
// Unknown controls (no row yet, no template to judge) accept: refusing on a
// detection that never ran would drop a value the model may take.
export function depthOffered(value, thinking) {
  if (!thinking) return true;
  const depth = thinking.depth;
  if (!depth) return false;
  if (depth.unknown === 'verbatim') return true;
  return depth.values.includes(value) || Object.hasOwn(depth.aliases ?? {}, value);
}

// The same bag spelled for /v1/messages (Phase 3b): DERIVED from
// samplerParams, never a second hand-written copy -- the one wire difference
// is that Messages says `thinking` where the OpenAI wire said
// `enable_thinking` (same tri-state: absent = the model's own default).
export function messagesParams(model = null) {
  const { enable_thinking, thinking_budget_tokens, ...out } = samplerParams(model);
  if (thinking_budget_tokens !== undefined) {
    // The budget rides Anthropic's object form; an omitted `type` keeps the
    // model's own thinking default, as an absent bool would.
    out.thinking = { budget_tokens: thinking_budget_tokens };
    if (enable_thinking !== undefined) out.thinking.type = enable_thinking ? 'enabled' : 'disabled';
  } else if (enable_thinking !== undefined) {
    out.thinking = enable_thinking;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Per-DOCUMENT sampler settings. ONE mechanism shared by every page whose doc
// carries `params` (chat conversations, notebooks, ...) so sampler tuning lives
// with the document on the server, not as browser-global state -- and the pages
// don't branch into copies of the same wiring.
// ---------------------------------------------------------------------------

// Bind the sampler panel to a document's `params`: on any panel change,
// debounce-PUT the whole snapshot to the ACTIVE document. `activeId()` -> the
// current doc id (null = no doc yet; the panel rides along until create seeds
// it). `updateDoc(id, body)` = the page's update call. Returns an unsubscribe fn
// (register in the page's teardown). The debounce timer is per-binding (closure),
// and `id` is captured at schedule time so a doc switch mid-debounce still writes
// to the one the edit was for.
// `onHide` is the page's ctx.onHide: the binder registers its own
// last-moment flush there, exactly as it owns its teardown flush -- a
// consumer that had to remember either is how notebook shipped without
// one. `updateDoc(id, body, opts)` receives `{ keepalive }` on those flushes.
export function bindDocumentParams({ activeId, updateDoc, onError, onHide, delay = 400 }) {
  let timer = null;
  // The write that is owed: WHICH document and WHAT bag, both fixed at the
  // moment the change is made. Neither may be re-read at flush time. The
  // active document can move inside the debounce window (New, a conversation
  // switch), and the panel is then silently re-hydrated from the next one;
  // a flush that asked "which document is open, and what does the panel
  // hold" at that point sent the change to the document it was NOT made on,
  // and the one it was made on never got it. Seen as Apply followed at once
  // by New: the stamp and the prompt (written immediately) stayed on the old
  // conversation, its settings went to the new one.
  let pending = null;
  // Fire the debounced PUT NOW. Exposed as .flush on the returned teardown
  // so a generate can settle the store first: overrides carry SET panel
  // values past the debounce window, but a CLEARED value is expressed by
  // absence, which overrides cannot spell -- only the params PUT can
  // (review finding 2026-08-13: reset temperature + fast Send still
  // generated at the stored value).
  const flush = (opts = {}) => {
    clearTimeout(timer);
    timer = null;
    if (!pending) return Promise.resolve();
    const { id, params } = pending;
    pending = null;
    return Promise.resolve(updateDoc(id, { params }, opts))
      .catch(onError || (() => {}));
  };
  const unsub = onSettingsChange(() => {
    const id = activeId();
    if (!id) return;
    // A change on a different document than the one still owed its write:
    // that write goes now. It must not be replaced by this one.
    if (pending && pending.id !== id) flush();
    pending = { id, params: snapshotSettings() };
    clearTimeout(timer);
    timer = setTimeout(flush, delay);
  });
  const offHide = onHide?.(() => flush({ keepalive: true }));
  // Teardown FLUSHES (it used to cancel): leaving the page inside the
  // debounce window is the same typed-and-believed-saved shape as the
  // drawer closing under focus. The id and the bag were captured when the
  // edit was made, so the write stays correct after the mount is gone.
  const teardown = () => { offHide?.(); unsub(); flush(); };
  teardown.flush = flush;
  return teardown;
}

// Load a document's stored params into the panel WITHOUT firing listeners, so
// selecting/loading a doc doesn't immediately PUT its own params back.
// Returns what the panel could NOT take from the document, so the page can say
// so. An empty array from both is the normal case; a non-empty one is stored
// state the next params PUT will erase, which the user has a right to know
// BEFORE they touch a knob.
export function hydrateDocParams(doc) {
  return applySettings(doc?.params ?? {}, { silent: true });
}

// ---------------------------------------------------------------------------
// Data-driven panel. `caps` filters params gated on model capabilities
// (e.g. enable_thinking only shows for thinking-capable models).
// ---------------------------------------------------------------------------

// Tri-state <select> value spellings: '' = null (model default), 'on', 'off'.

// How a resolved model default reads in a placeholder. null/undefined means
// the page does not know (no model row yet, or a key the server does not
// report) -- callers fall back to the literal word "auto", which is the
// honest answer for "we cannot tell you".
function defaultText(v) {
  if (v === null || v === undefined) return null;
  if (v === true) return 'on';
  if (v === false) return 'off';
  if (typeof v === 'object' && !Array.isArray(v)) return formatSteeringSummary(v) || 'off';
  return String(v);
}

// `lookup(key)` rather than a snapshot object: the caller decides where a
// default comes from, and `enable_thinking` still answers from a different
// source than the rest. (It also used to depend on the live thinking switch,
// which is why the indirection exists at all -- see the lookup itself.)
function bindControl(key, meta, lookup = () => null, thinking = null, caps = [],
                     describe = (k) => defaultText(lookup(k)), steering = null) {
  if (meta.type === 'thinking') return bindThinkingControl(lookup, thinking, caps);
  if (meta.type === 'depth') return bindDepthControl(key, lookup, thinking);
  if (meta.type === 'steering') return bindSteeringControl(key, meta, steering);
  if (meta.type === 'select') {
    // '' is the empty option and means "don't send the key at all" -- for
    // reasoning_effort that leaves the model's chat template on its own
    // default, which is NOT the same as any of the listed values.
    const shown = describe(key);
    const sel = createEl('select', { id: `set-${key}`, class: 'input' },
      [createEl('option', { value: '' }, [shown ? `auto (${shown})` : 'auto']),
       ...meta.options.map((o) => createEl('option', { value: o }, [o]))]);
    sel.value = cache[key] ?? '';
    sel.addEventListener('change', () => setSetting(key, sel.value || null));
    return sel;
  }
  if (meta.type === 'checkbox') {
    const box = createEl('input', { id: `set-${key}`, type: 'checkbox', checked: cache[key] === true });
    // unchecking sets null (cascade), NOT false -- false would override the
    // backend's per-model thinking default.
    box.addEventListener('change', () => setSetting(key, box.checked ? true : null));
    return box;
  }
  const input = createEl('input', {
    id: `set-${key}`,
    class: 'input',
    type: 'number',
    min: meta.min, max: meta.max, step: meta.step,
    // The model's REAL resolved value, not the word "auto" -- a greyed
    // placeholder already reads as "this is what you get if you leave it
    // alone", and "auto" left the reader to generate something to find out.
    placeholder: describe(key) ?? meta.blank ?? 'auto',
    value: cache[key] ?? '',
  });
  commitAsTyped(input, key, (v) => Number(v));
  return input;
}

// Commit a typed field to the cache on EVERY `input` event, not only on
// `change`. `change` fires when the field blurs, and WebKit does not move
// focus to a button when it is tapped or clicked, so on an iPhone (and in
// desktop Safari) a value typed here and followed by a tap on anything that
// reads the panel -- Save, Update, a preset's Apply -- was never in the
// cache: the preset and the conversation were written without it (owner
// report 2026-10-05, a temperature typed before Save). The drawer's close
// path blurs the focused field for the same reason, but that only covers
// leaving the drawer. `change` stays as well, for a value set without typing.
//
// A field whose text is not a number YET ("1." on the way to "1.3", a lone
// "-") reports an empty value with `badInput`; that is not the user clearing
// the field, so nothing is committed until it parses.
function commitAsTyped(input, key, parse) {
  const commit = () => {
    const v = input.value.trim();
    if (v === '' && input.validity?.badInput) return;
    const next = v === '' ? null : parse(v);
    if (next !== cache[key]) setSetting(key, next);
  };
  input.addEventListener('input', commit);
  input.addEventListener('change', commit);
}

// The one thinking control: Model default / Off / On / each level the
// template offers, in its own words. Built from `engine.thinking` (the
// in-force template, rendered): a level that renders the same prompt as the
// switch set to false (`depth.off`, e.g. the unsloth Qwen3.8 override's
// `none`) IS Off and is not offered twice. A template that pastes any word in
// and has no switch (gpt-oss) keeps the free-text box.
//
// Off keeps the stored level, so turning thinking back on (here or with the
// composer button) returns to it.
export function thinkingChoice(thinking, values = cache) {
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

// The options, top to bottom: Default (what the model does untouched, named),
// Off, then the template's levels in its own order with its default marked.
// "On" is offered only when there is no default LEVEL to pick: where the
// template has one, "On", "Model default" and that level rendered the same
// prompt and read as three different choices (owner, 2026-09-26). A stored
// bare "on" then shows as the default level it renders as.
function bindThinkingControl(lookup, thinking, caps) {
  // The `thinking` capability IS a detected switch on both engines, and it
  // is what the server gates enable_thinking on; engine.thinking may be
  // absent (an older server, a template that could not be judged).
  const sw = caps.includes('thinking');
  const depth = caps.includes('reasoning_effort') ? (thinking?.depth ?? null) : null;
  if (!sw && depth?.unknown === 'verbatim') return bindDepthControl('reasoning_effort', lookup, thinking);
  const off = new Set(depth?.off ?? []);
  const levels = (depth?.values ?? []).filter((v) => !off.has(v));
  const rawDefault = lookup('reasoning_effort') ?? depth?.default ?? null;
  const canonDefault = rawDefault === null ? null : (depth?.aliases?.[rawDefault] ?? rawDefault);
  const defaultIsOff = canonDefault !== null && off.has(canonDefault);
  const defaultLevel = canonDefault && levels.includes(canonDefault) ? canonDefault : null;
  const fallbackOnLevel = defaultOnDepthLevel(depth ? thinking : null);
  const known = lookup('enable_thinking');
  const described = (known === false || defaultIsOff) ? 'off' : (defaultLevel ?? (known === true ? 'on' : null));
  const option = (value, label) => createEl('option', { value }, [label]);
  const sel = createEl('select', { id: 'set-enable_thinking', class: 'input' }, [
    option('', `Default${described ? ` (${described})` : ''}`),
    sw ? option('off', 'Off') : null,
    sw && !defaultLevel ? option('on', 'On') : null,
    ...levels.map((v) => option(`level:${v}`, v === defaultLevel && known !== false ? `${v} (default)` : v)),
  ]);
  const choice = thinkingChoice(depth ? thinking : null);
  sel.value = choice === 'on' && defaultLevel ? `level:${defaultLevel}` : choice;
  sel.addEventListener('change', () => {
    const v = sel.value;
    if (v === '') setSettings({ enable_thinking: null, reasoning_effort: null });
    else if (v === 'off') setSettings({ enable_thinking: false });
    else if (v === 'on') setSettings({ enable_thinking: true, reasoning_effort: defaultIsOff ? fallbackOnLevel : null });
    else setSettings({ ...(sw ? { enable_thinking: true } : {}), reasoning_effort: v.slice('level:'.length) });
  });
  return sel;
}

// The thinking-depth control, built from the model's own values. A template
// that pastes any word in (gpt-oss, Muse) gets a text box with its known
// values as suggestions; every other template a select. An alias selects the
// spelling it stands for; a value the model does not offer never reaches here
// (reconcileSettings removed it and said so).
function bindDepthControl(key, lookup, thinking) {
  const depth = thinking?.depth ?? null;
  const values = depth?.values ?? [];
  const fallback = lookup(key) ?? depth?.default ?? null;
  const autoLabel = fallback ? `auto (${fallback})` : 'auto (template default)';
  const stored = cache[key] ?? null;
  if (depth?.unknown === 'verbatim') {
    const listId = `set-${key}-values`;
    const input = createEl('input', {
      id: `set-${key}`, class: 'input', type: 'text',
      placeholder: autoLabel, value: stored ?? '', maxLength: 32,
    });
    // An attribute, not createEl's property path: HTMLInputElement.list is
    // read-only, so assigning it is silently ignored.
    input.setAttribute('list', listId);
    // The suggestions ride beside the input (buildSettingsPanel places it);
    // a <datalist> renders nothing itself.
    input.suggestions = createEl('datalist', { id: listId },
      values.map((v) => createEl('option', { value: v })));
    commitAsTyped(input, key, (v) => v);
    return input;
  }
  const canonical = stored === null ? '' : (depth?.aliases?.[stored] ?? stored);
  const sel = createEl('select', { id: `set-${key}`, class: 'input' }, [
    createEl('option', { value: '' }, [autoLabel]),
    ...values.map((v) => createEl('option', { value: v }, [v])),
  ]);
  sel.value = canonical;
  sel.addEventListener('change', () => setSetting(key, sel.value || null));
  return sel;
}

function bindSteeringControl(key, meta, steering) {
  const axes = [...new Set([
    ...(Array.isArray(steering?.axes) ? steering.axes : []),
    ...Object.keys(cache[key] ?? {}),
  ])];
  if (!axes.length) {
    const empty = createEl('div', { id: `set-${key}`, class: 'steering-control muted small' }, [
      'No steering axes configured.',
    ]);
    empty.resetControl = () => {};
    return empty;
  }
  const sliders = new Map();
  const readCurrent = () => {
    const next = {};
    for (const [ax, { slider }] of sliders.entries()) {
      const num = Number(slider.value);
      if (Number.isFinite(num) && Math.abs(num) >= STEERING_ZERO_EPS) {
        next[ax] = Number(num.toFixed(4));
      }
    }
    return Object.keys(next).length ? next : null;
  };
  const rows = axes.map((ax, idx) => {
    const initVal = Number(cache[key]?.[ax] ?? 0);
    const sliderId = idx === 0 ? `set-${key}` : `set-${key}-${ax}`;
    const slider = createEl('input', {
      id: sliderId,
      class: 'steering-axis__slider',
      type: 'range',
      min: meta.min ?? -2,
      max: meta.max ?? 2,
      step: meta.step ?? 0.05,
      value: Number.isFinite(initVal) ? initVal : 0,
      'aria-label': `Steering ${ax}`,
    });
    const outEl = createEl('output', {
      class: 'steering-axis__val mono small',
      for: sliderId,
    }, [Math.abs(initVal) >= STEERING_ZERO_EPS ? fmtSteeringNum(initVal) : '0']);
    const onMove = () => {
      const n = Number(slider.value);
      outEl.textContent = Number.isFinite(n) && Math.abs(n) >= STEERING_ZERO_EPS ? fmtSteeringNum(n) : '0';
      setSetting(key, readCurrent());
    };
    slider.addEventListener('input', onMove);
    slider.addEventListener('change', onMove);
    sliders.set(ax, { slider, outEl });
    return createEl('div', { class: 'steering-axis-row' }, [
      createEl('span', { class: 'steering-axis__name small' }, [ax]),
      slider,
      outEl,
    ]);
  });
  const wrap = createEl('div', { class: 'steering-control', dataset: { key } }, rows);
  wrap.id = ''; // first slider owns `set-${key}` so label[for] + decodingChip focus it
  wrap.resetControl = () => {
    for (const { slider, outEl } of sliders.values()) {
      slider.value = '0';
      outEl.textContent = '0';
    }
  };
  return wrap;
}

// A model row's thinking controls, with the ladder's answer for WHICH copy of
// the template they were read from (`engine.template.origin`). One reader for
// chat and notebook. The origin is what lets the row say the levels come from
// the operator's own override: that file beats a chat_template.jinja beside
// the weights, and a forgotten override is how the model's own levels went
// missing (owner, 2026-09-26).
export function rowThinking(row) {
  const thinking = row?.engine?.thinking ?? null;
  return thinking ? { ...thinking, origin: row.engine.template?.origin?.value ?? null } : null;
}

// A note for the depth row: where the depth enters the prompt decides what a
// mid-conversation change costs (disclosed, never confirmed).
function depthNote(thinking) {
  const notes = [];
  if (thinking?.template) {
    notes.push(thinking.origin === 'heylook_override'
      ? `Levels from ${thinking.template}, your override (Models page).`
      : `Levels from ${thinking.template}.`);
  }
  if (thinking?.depth?.changes_prefix) {
    notes.push('A change re-processes the whole conversation.');
  }
  return notes.join(' ') || null;
}

// The cap row's note: the server says whether this engine can enforce it
// (engine.thinking.budget). Unknown (gguf: llama-server decides per request)
// is said on the row, so a cap that may not bite is not presented as a hard
// one; false never reaches here (the row is not built). A value small enough
// to end the thought at once is said too -- it reads like a level number.
function budgetNote(thinking, value) {
  const notes = [];
  if (typeof value === 'number' && value < SMALL_THINKING_CAP) {
    notes.push(`Thinking stops after ${value} token${value === 1 ? '' : 's'}.`);
  }
  const budget = thinking?.budget;
  if (budget && budget.enforced !== true) notes.push('May not be enforced on this engine.');
  return notes.join(' ') || null;
}

// The engine's own reason the cap may not bite, for the note's tooltip: it is
// a sentence long, and on screen it made the cap the tallest row in the panel.
function budgetReason(thinking) {
  const budget = thinking?.budget;
  return budget && budget.enforced !== true ? budget.reason ?? null : null;
}

// The thinking row's note: which template file the choices come from, and
// what a mid-conversation change costs (disclosed, never confirmed).
function thinkingNote(thinking) {
  if (!thinking) return null;
  if (thinking.switch && !thinking.depth) {
    return `On/off only: ${thinking.template ?? 'the template'} defines no thinking depth.`;
  }
  return depthNote(thinking);
}

// The panel's scope line, composed in ONE place so chat and notebook cannot
// drift apart on the wording (they differ by a noun). `hasActive` is the
// difference that actually matters to the reader: with a document open these
// controls ARE that document's stored params and every edit writes to it;
// without one they are the draft the next document is created from, exactly
// as shown. The draft used to start from whatever was last open (chat and
// notebook share one in-memory cache), which the old line had to confess;
// since 2026-09-26 both pages clear it on entering the no-document state, and
// a new document made from an open one starts from its preset or blank.
export function documentScopeNote(noun, hasActive) {
  return hasActive
    ? `Applies to this ${noun} — changes save as you make them.`
    : `The next ${noun} you start is created with these. Not saved until then.`;
}

// `scope` is a resolved string (see documentScopeNote) or null for a surface
// with nothing useful to say. `modelDefaults` is what the current model
// resolves an UNSET key to, keyed like PARAM_META (today: enable_thinking
// from the admin row's thinking_default) -- read by the tri-state control.
// `requestFields` is engine.decoding.request_fields: when the model's engine
// path reads only some fields (a masked-diffusion model reads temperature,
// max_tokens and the thinking controls), the rest are not offered. Null = all.
// `samplerSources` (the row's `sampler_sources`) names the layer each default
// came from, shown under the field's name while the field is blank: "vendor
// default" is the model's own published value, "heylook default" the server's
// fallback, "model file default" this model's own settings. It sat in the
// placeholder beside the value ("16384 · heylook") until 2026-09-26, where a
// 7rem field cut off the half that said where it came from.
const SOURCE_LABEL = { model: 'model file default', vendor: 'vendor default', default: 'heylook default' };

// Whether the Advanced group is open, for the page session (not stored): the
// drawer rebuilds the panel on every open and every forced repaint.
let advancedOpen = false;

export function buildSettingsPanel({ caps = [], scope = null, modelDefaults = {},
                                    samplerDefaults = null, samplerSources = null,
                                    thinking = null, steering = null, requestFields = null } = {}) {
  const rows = { thinking: [], core: [], advanced: [] };
  const controls = [];
  const model = { caps, thinking, steering };

  // `samplerDefaults` is ONE bag since v2.0.33. It was `{off,on}` and this
  // read had a resolver to pick a half, because the anti-loop overlay moved
  // presence_penalty off the thinking switch and the panel's thinking control
  // could disagree with the number shown. That overlay is gone, the halves
  // became identical, and the resolver went with them.
  //
  // enable_thinking still answers from `modelDefaults` -- the tri-state labels
  // the MODEL's own default, which does not move when the user picks. A depth-
  // only model (no `thinking` switch capability, e.g. Inkling 2 Mini) always
  // reports `thinking_default: false`, so reading it there would mislabel the
  // select "Default (off)" and hide the template's real default level.
  const lookup = (key) => {
    if (key === 'enable_thinking') return caps.includes('thinking') ? (modelDefaults[key] ?? null) : null;
    if (!samplerDefaults) return modelDefaults[key] ?? null;
    return samplerDefaults[key] ?? null;
  };
  const describe = (key) => defaultText(lookup(key));
  const sourceOf = (key) => (describe(key) !== null ? SOURCE_LABEL[samplerSources?.[key]] ?? null : null);

  for (const [key, meta] of Object.entries(PARAM_META)) {
    if (meta.foldedInto) continue;  // rendered by the row it folds into
    // The thinking row stands for both of its keys: a switch-only model and
    // a depth-only one (MiniMax, gpt-oss) each get it.
    const keys = [key, ...Object.entries(PARAM_META)
      .filter(([, m]) => m.foldedInto === key).map(([k]) => k)];
    if (!keys.some((k) => keyOffered(k, model))) continue;
    if (Array.isArray(requestFields) && !keys.some((k) => requestFields.includes(k))) continue;
    const control = bindControl(key, meta, lookup, thinking, caps, describe, steering);
    // The cap's note moves with its value (a tiny cap is called out), so it
    // is recomputed on every sync; the rest are fixed at build.
    const noteText = meta.type === 'thinking' ? () => thinkingNote(thinking)
      : key === 'thinking_budget_tokens' ? () => budgetNote(thinking, cache[key]) : () => meta.note ?? null;
    const noteEl = createEl('span', { class: 'settings-row__note muted small' });
    const sourceEl = createEl('span', { class: 'settings-row__note muted small' });
    // Shown only while the key is overridden, so its presence IS the "you
    // changed this" signal and there is nothing extra on screen otherwise.
    // Not a hover reveal -- state, not pointer -- so DESIGN.md §7's
    // touch-fallback rule does not apply; the hit area is padded to a real
    // tap target under `hover:none` in app.css.
    // Hidden by VISIBILITY, not by the `hidden` attribute or `display`, and
    // the difference is layout: the button keeps its box either way, so a row
    // does not jog sideways the moment a key becomes overridden -- which it
    // would under `display:none`, by the button's whole width, and by more on
    // a phone where the tap target is larger. `visibility:hidden` also leaves
    // the a11y tree and the tab order, so an inert row exposes nothing.
    const reset = createEl('button', {
      class: 'settings-row__reset', type: 'button',
      title: 'Back to the model default',
      'aria-label': `Reset ${meta.label} to the model default`,
    }, ['\u21ba']);
    const row = createEl('div', { class: `settings-row${meta.sub ? ' settings-row--sub' : ''}` }, [
      createEl('label', { for: control.id || `set-${key}` }, [meta.label, sourceEl, noteEl]),
      // The control and its reset share ONE wrapper: .settings-row is a
      // two-child space-between flex row and a third child re-spaces it.
      createEl('div', { class: 'settings-row__control' }, [control, control.suggestions ?? null, reset]),
    ]);
    const sync = () => {
      // DERIVED from samplerParams, not from `cache[key] != null`. The two
      // disagree: samplerParams drops any capability-gated or inapplicable key
      // for the selected model, so checking the raw cache would light the row
      // accent and offer a reset for a value the server never sees. Marking is
      // a CLAIM about what the model is running, so it has to be read off the
      // thing that decides it.
      const sent = samplerParams(model);
      const overridden = keys.some((k) => k in sent);
      row.classList.toggle('settings-row--overridden', overridden);
      reset.classList.toggle('settings-row__reset--on', overridden);
      // Where the grey value comes from, only while it is the one in use.
      // Check every key folded into this row so a model-config `reasoning_effort`
      // surfaces "model file default" on the combined Thinking row.
      const source = overridden ? null : (keys.map(sourceOf).find(Boolean) ?? null);
      sourceEl.hidden = !source;
      if (sourceEl.textContent !== (source ?? '')) sourceEl.textContent = source ?? '';
      const text = noteText();
      noteEl.hidden = !text;
      if (noteEl.textContent !== (text ?? '')) noteEl.textContent = text ?? '';
      if (key === 'thinking_budget_tokens') noteEl.title = budgetReason(thinking) ?? '';
      // A sub-row stands for its parent's state: the cap means nothing while
      // the model will not think. Its value stays stored (like Off keeping
      // the level), so turning thinking back on brings it back.
      if (meta.sub) row.hidden = thinkingOff();
      return overridden;
    };
    // Registered AFTER bindControl's own handler, so the cache is already
    // updated by the time this reads it. Every row re-syncs, not just this
    // one: the thinking choice decides whether the cap row shows at all.
    control.addEventListener('change', () => { syncAll(); if (key === 'enable_thinking') syncDefaults(); });
    // A typed field or slider container commits per input event, so its row follows.
    if ((control.tagName === 'INPUT' && control.type !== 'checkbox') || meta.type === 'steering') {
      control.addEventListener('input', syncAll);
    }
    reset.addEventListener('click', () => {
      setSettings(Object.fromEntries(keys.map((k) => [k, null])));
      if (typeof control.resetControl === 'function') control.resetControl();
      else if (meta.type === 'checkbox') control.checked = false;
      else control.value = '';
      syncAll();
      if (key === 'enable_thinking') syncDefaults();
    });
    controls.push({ key, meta, control, sync });
    rows[meta.section].push(row);
  }

  // Whether the next reply will not think: an explicit Off (or a level that
  // renders as off), or no pick on a model whose own default is off (via
  // enable_thinking=false or a configured/template depth in depth.off).
  function thinkingOff() {
    const choice = thinkingChoice(thinking);
    if (choice === 'off') return true;
    if (choice !== '') return false;
    if (lookup('enable_thinking') === false) return true;
    const raw = lookup('reasoning_effort') ?? thinking?.depth?.default ?? null;
    const canon = raw === null ? null : (thinking?.depth?.aliases?.[raw] ?? raw);
    return canon !== null && (thinking?.depth?.off ?? []).includes(canon);
  }

  // Collapsed by default now that Thinking sits above it (the 2026-09-04
  // "open" ask was about finding Thinking in here). The summary counts what
  // is overridden inside, so a folded group never hides that it is in play;
  // the open state lasts for the session so a repaint does not re-fold it.
  const advancedSummary = createEl('summary', {}, ['Advanced']);
  const advanced = rows.advanced.length
    ? createEl('details', { open: advancedOpen }, [advancedSummary, createEl('div', {}, rows.advanced)])
    : null;
  advanced?.addEventListener('toggle', () => { advancedOpen = advanced.open; });

  function syncAll() {
    let changedInAdvanced = 0;
    for (const { meta, sync } of controls) {
      if (sync() && meta.section === 'advanced') changedInAdvanced += 1;
    }
    advancedSummary.textContent = changedInAdvanced ? `Advanced · ${changedInAdvanced} changed` : 'Advanced';
  }
  syncAll();

  // Repaint every placeholder against the current thinking state. Only the
  // keys the overlay moves actually change, but repainting all of them keeps
  // this from having to know WHICH keys those are -- that list lives in the
  // sampler TOML, and a second copy here is the drift this repo names as a
  // defect with a delay.
  function syncDefaults() {
    for (const { key, meta, control } of controls) {
      if (meta.type === 'number') control.placeholder = describe(key) ?? meta.blank ?? 'auto';
      else if (meta.type === 'select') {
        const shown = describe(key);
        const blank = control.querySelector('option[value=""]');
        if (blank) blank.textContent = shown ? `auto (${shown})` : 'auto';
      }
    }
  }

  // "Clear all overrides", not "Reset to defaults": this sets every value to
  // null, which hands each one back to the BACKEND cascade (global -> thinking
  // -> the model's config). The behaviour was always right; "defaults" just read as
  // something global while the button in fact rewrites the open document's
  // params. No confirm -- sampler values are trivially recoverable, and a
  // confirm here would train click-through past the ones that protect work.
  const resetBtn = createEl('button', { class: 'btn btn--sm btn--ghost' }, ['Clear all overrides']);
  resetBtn.addEventListener('click', () => {
    resetSettings();
    for (const { meta, control } of controls) {
      if (typeof control.resetControl === 'function') control.resetControl();
      else if (meta.type === 'checkbox') control.checked = false;
      else control.value = ''; // selects + tristates: '' is the unset option
    }
    syncAll();
    syncDefaults();
  });

  return createEl('div', { class: 'settings-panel' }, [
    createEl('h3', {}, ['Generation']),
    scope ? createEl('div', { class: 'settings-note muted small' }, [scope]) : null,
    ...rows.thinking,
    ...rows.core,
    advanced,
    resetBtn,
  ]);
}

