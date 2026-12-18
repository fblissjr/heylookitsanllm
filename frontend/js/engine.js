// The engine contract (plan W13; server side: src/heylook_llm/providers/contract.py).
// /v1/models and /v1/admin/models carry ONE `engine` object per model, the
// same shape whatever engine runs it. Every leaf is a Fact
// {value, provenance, source}; settings are {value, configured, auto,
// reason, provenance, effect}. Read values through readFact so no page
// grows its own notion of where a value lives, and render through
// renderEngine so a slot a later workstream fills (cache, thinking, image)
// appears with no page-specific code.

import { createEl, formatBytes, formatTokens } from './utils.js';

export function readFact(fact) {
  return fact?.value ?? null;
}

// The context ceiling the model's files declare (gguf header / MLX config.json).
export function contextCeiling(row) {
  return readFact(row?.engine?.context?.length);
}

// What the resident process was sized to (gguf /props at ready); null when
// unloaded, and not applicable on MLX.
export function contextRunning(row) {
  return readFact(row?.engine?.context?.running);
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

// Provenance -> one visual convention, used everywhere: derived plain,
// observed marked live, configured accented, unknown / not applicable muted
// with the reason spelled out. The words carry it too, never colour alone.
const PROVENANCE_LABEL = {
  derived: 'derived',
  configured: 'set',
  observed: 'live',
  observed_cached: 'cached',
  unknown: 'unknown',
  not_applicable: 'n/a',
  warn: 'warn',
  info: 'info',
};

// Group order for settings, by when a change takes effect
// (config.EFFECT_CLASSES); load decisions with no config field carry null.
const EFFECT_GROUPS = [
  [null, 'Load decisions'],
  ['requires_reload', 'Applies at the next load'],
  ['load_time_only', 'Fixed at load'],
  ['applies_live', 'Applies live'],
  ['per_request', 'Per-request defaults'],
  ['descriptive', 'Descriptive'],
];

// Slots with their own renderer; every other slot goes through slotRows.
const TOP_FACTS = new Set(['runtime', 'context', 'template', 'settings', 'thinking', 'health_warnings']);

function formatValue(value) {
  if (value === null || value === undefined) return '—';
  if (value === true) return 'on';
  if (value === false) return 'off';
  if (Array.isArray(value)) return value.length ? value.map(formatValue).join(', ') : '—';
  if (typeof value === 'object') return JSON.stringify(value);
  if (typeof value === 'string' && /^[0-9a-f]{64}$/.test(value)) return value.slice(0, 12);
  return String(value);
}

function provenanceTag(provenance) {
  return createEl('span', { class: `engine-prov engine-prov--${provenance || 'unknown'}` },
    [PROVENANCE_LABEL[provenance] ?? provenance ?? 'unknown']);
}

// One labelled value with its provenance, and its reason one tap away. A
// native <details> is the reveal: it works by touch and keyboard alike, which
// a title tooltip does not (DESIGN.md §7, no hover-only affordances).
function factRow(label, value, provenance, reason, extra = null) {
  const summary = createEl('summary', { class: 'engine-row__summary' }, [
    createEl('span', { class: 'engine-row__label' }, [label]),
    createEl('span', { class: 'engine-row__value' }, [formatValue(value)]),
    provenanceTag(provenance),
  ]);
  const body = [createEl('div', { class: 'engine-row__reason muted small' }, [reason || 'no reason given'])];
  if (extra) body.push(extra);
  return createEl('details', { class: `engine-row engine-row--${provenance || 'unknown'}` },
    [summary, ...body]);
}

function factSection(title, rows) {
  if (!rows.length) return null;
  return createEl('section', { class: 'engine-section' }, [
    createEl('h3', { class: 'engine-section__title small' }, [title]),
    ...rows,
  ]);
}

function isFact(node) {
  return node && typeof node === 'object' && 'provenance' in node && 'value' in node;
}

// A slot's facts, flattened one level: {length: Fact, running: Fact} ->
// "length", "running". Works for any later slot shaped the same way.
// A byte count reads as bytes, not as a twelve-digit integer; a capability
// flag map (template.caps) reads as words rather than raw JSON.
function factValue(key, value) {
  if (key === 'caps' && value && typeof value === 'object' && !Array.isArray(value)) {
    const on = Object.entries(value)
      .filter(([, v]) => v === true)
      .map(([k]) => k.replace(/^supports_/, '').replace(/_/g, ' '));
    return on.length ? on.join(', ') : 'none';
  }
  return key.endsWith('_bytes') && typeof value === 'number' ? formatBytes(value) : value;
}

function slotRows(slot) {
  const rows = [];
  for (const [key, node] of Object.entries(slot)) {
    if (isFact(node)) rows.push(factRow(key.replace(/_/g, ' '), factValue(key, node.value), node.provenance, node.source));
    else if (Array.isArray(node)) {
      rows.push(factRow(key.replace(/_/g, ' '), factValue(key, node), 'derived', null));
    } else if (node && typeof node === 'object') {
      let addedFact = false;
      for (const [sub, leaf] of Object.entries(node)) {
        if (isFact(leaf)) {
          rows.push(factRow(`${key} ${sub}`.replace(/_/g, ' '), leaf.value, leaf.provenance, leaf.source));
          addedFact = true;
        }
      }
      if (!addedFact) {
        for (const [sub, leaf] of Object.entries(node)) {
          if (leaf != null) {
            rows.push(factRow(`${key} ${sub}`.replace(/_/g, ' '), factValue(sub, leaf), 'derived', null));
          }
        }
      }
    } else if (node != null) {
      rows.push(factRow(key.replace(/_/g, ' '), factValue(key, node), 'derived', null));
    }
  }
  return rows;
}

// engine.thinking is not made of Facts (plan W2: {switch, depth, template}),
// so the generic slot walk would mark its words "live" and skip the depth.
// Every value is derived: rendered from the in-force template.
function thinkingRows(thinking) {
  if (!thinking) return [];
  const from = thinking.template ? `rendered from ${thinking.template}` : 'rendered from the in-force template';
  const rows = [factRow('switch', thinking.switch ?? 'none', 'derived',
    thinking.switch ? `${from}: the template reads ${thinking.switch}`
      : `${from}: the template reads no thinking switch`)];
  const d = thinking.depth;
  if (d) {
    const values = d.unknown === 'verbatim' ? `any word (names ${d.values.join(', ') || 'none'})` : d.values;
    const aliases = Object.entries(d.aliases ?? {}).map(([a, v]) => `${a} = ${v}`).join(', ');
    rows.push(factRow(`depth ${d.variable}`, values, 'derived',
      [`${from}.`, d.default ? `Default ${d.default}.` : 'No value is the default: unset sends nothing.',
        aliases ? `Also accepted: ${aliases}.` : null,
        `An unknown value ${d.unknown === 'raises' ? 'raises' : d.unknown === 'verbatim' ? 'is pasted in' : d.unknown === 'fallback' ? 'falls back' : 'is ignored'}.`,
        d.changes_prefix ? 'Changing it re-processes the whole conversation.' : null,
      ].filter(Boolean).join(' ')));
  } else {
    rows.push(factRow('depth', 'none', 'derived',
      `${from}: no depth levels${thinking.switch ? ', so thinking is on or off only' : ''}.`));
  }
  if (thinking.budget && typeof thinking.budget === 'object') {
    const enforced = thinking.budget.enforced;
    const val = enforced === true ? 'enforced' : enforced === false ? 'unsupported' : 'unknown';
    rows.push(factRow('budget', val, enforced == null ? 'unknown' : 'derived',
      thinking.budget.reason || (enforced === true ? 'thinking_budget_tokens is enforced by the engine' : '')));
  }
  return rows;
}

function healthWarningRows(warnings) {
  if (!Array.isArray(warnings) || !warnings.length) return [];
  return warnings.map((w) => {
    const severity = w?.severity === 'warn' ? 'warn' : 'info';
    const label = String(w?.code || 'warning').replace(/_/g, ' ');
    const reason = severity === 'warn'
      ? 'Checkpoint health warning detected while inspecting model files.'
      : 'Checkpoint diagnostic note.';
    return factRow(label, w?.message || '', severity, reason);
  });
}

// Speculative decoding in a word, or null when the model has no drafter (no
// noise on models that cannot draft). `in_force` is the running process's
// answer: true drafting, false found but not in use (the fit check dropped
// it, or the build could not load it), null not loaded yet.
function specState(engine) {
  const spec = engine?.speculative;
  const drafter = readFact(spec?.drafter);
  if (!drafter) return null;
  const inForce = readFact(spec?.in_force);
  const blockSize = readFact(spec?.block_size);
  const drafterBackend = readFact(spec?.drafter_backend);
  const base = inForce === true ? 'on' : inForce === false ? 'not in use' : 'ready';
  const tags = [];
  if (blockSize != null) tags.push(`b=${blockSize}`);
  if (drafterBackend === 'native') tags.push('native');
  const word = tags.length ? `${base} (${tags.join(', ')})` : base;
  const reason = [spec.drafter?.source ? `${drafter}: ${spec.drafter.source}` : drafter,
    readFact(spec.type) ? `type ${readFact(spec.type)}` : null,
    drafterBackend ? `backend ${drafterBackend}` : null,
    blockSize != null ? `block size ${blockSize}` : null,
    spec.in_force?.source].filter(Boolean).join('. ');
  return { word, provenance: spec.in_force?.provenance, reason };
}

function distributedState(engine) {
  const pipe = engine?.decoding?.pipeline;
  if (readFact(pipe)) {
    return { label: 'pipeline', word: readFact(pipe), provenance: pipe.provenance, reason: pipe.source };
  }
  const rpc = engine?.settings?.rpc;
  if (rpc?.value) {
    const valStr = String(rpc.value);
    const split = engine?.settings?.tensor_split?.value;
    return {
      label: 'rpc',
      word: valStr.includes('fallback') ? valStr : (split ? `split ${split}` : 'on'),
      provenance: rpc.provenance,
      reason: rpc.reason,
    };
  }
  return null;
}

// A one-line summary for a collapsed panel or a chip.
export function engineSummary(engine) {
  if (!engine) return '';
  const runtime = readFact(engine.runtime);
  const backend = readFact(engine.decoding?.model_backend);
  const parts = [runtime && backend === 'native' ? `${runtime} (native)` : runtime];
  const ceiling = readFact(engine.context?.length);
  const running = readFact(engine.context?.running);
  if (running) parts.push(`ctx ${formatTokens(running)} of ${ceiling ? formatTokens(ceiling) : '?'}`);
  else if (ceiling) parts.push(`ctx ${formatTokens(ceiling)}`);
  const origin = readFact(engine.template?.origin);
  if (origin) parts.push(`template ${origin}`);
  const spec = specState(engine);
  if (spec) parts.push(`spec decode ${spec.word}`);
  const dist = distributedState(engine);
  if (dist) parts.push(`${dist.label} ${dist.word}`);
  const warnings = Array.isArray(engine.health_warnings) ? engine.health_warnings : [];
  if (warnings.length) {
    const warnCount = warnings.filter((w) => w?.severity === 'warn').length;
    if (warnCount > 0) parts.push(`${warnCount} warning${warnCount === 1 ? '' : 's'}`);
    else parts.push(`${warnings.length} note${warnings.length === 1 ? '' : 's'}`);
  }
  return parts.filter(Boolean).join(' · ');
}

// The full panel: facts, every later slot that carries data, and every
// setting grouped by when a change takes effect.
//
// `fields` is the provider's /v1/admin/model-options field list, when known.
// A schema ui:"hidden" field means "no editor offers this", not "nobody sees
// it": it is omitted only when NOT configured, so a hand-set server_binary or
// port can never be invisible (owner decision, W13 remaining item 4).
export function renderEngine(engine, { fields = null } = {}) {
  if (!engine) {
    return createEl('div', { class: 'muted small' }, ['This server reports no engine description.']);
  }
  const hidden = new Set((fields || []).filter((f) => f.ui === 'hidden').map((f) => f.name));
  const sections = [];

  sections.push(factSection('Engine', [
    factRow('runtime', engine.runtime?.value, engine.runtime?.provenance, engine.runtime?.source),
    ...slotRows({ context: engine.context || {} }),
  ]));
  sections.push(factSection('Health warnings', healthWarningRows(engine.health_warnings)));
  const templateRows = slotRows(engine.template || {});
  // The file on disk against what the running process loaded: two hashes
  // side by side say nothing until someone compares them.
  const onDisk = readFact(engine.template?.sha256);
  const running = readFact(engine.template?.running_sha256);
  if (onDisk && running) {
    templateRows.push(factRow('running template', onDisk === running ? 'matches the file' : 'differs from the file',
      'observed', onDisk === running
        ? 'the template this process loaded is the one on disk'
        : 'the file changed after this model loaded; reload it to apply the file'));
  }
  sections.push(factSection('Chat template', templateRows));
  sections.push(factSection('Thinking', thinkingRows(engine.thinking)));

  // Later workstreams' slots (cache, thinking, image): shown as
  // soon as the server fills one, with no code here naming it.
  for (const [key, slot] of Object.entries(engine)) {
    if (TOP_FACTS.has(key) || slot == null || typeof slot !== 'object') continue;
    sections.push(factSection(key.replace(/_/g, ' '), slotRows(slot)));
  }

  const settings = engine.settings || {};
  const byEffect = new Map();
  for (const [name, s] of Object.entries(settings)) {
    if (hidden.has(name) && s.provenance !== 'configured') continue;
    const key = s.effect ?? null;
    if (!byEffect.has(key)) byEffect.set(key, []);
    byEffect.get(key).push([name, s]);
  }
  const known = new Set(EFFECT_GROUPS.map(([k]) => k));
  const groups = [...EFFECT_GROUPS, ...[...byEffect.keys()].filter((k) => !known.has(k)).map((k) => [k, k])];
  for (const [effect, title] of groups) {
    const entries = byEffect.get(effect);
    if (!entries?.length) continue;
    entries.sort(([a], [b]) => a.localeCompare(b));
    sections.push(factSection(title, entries.map(([name, s]) => {
      const auto = s.provenance === 'configured'
        ? createEl('div', { class: 'engine-row__auto muted small' }, [`auto would be ${formatValue(s.auto)}`])
        : null;
      return factRow(name, s.value, s.provenance, s.reason, auto);
    })));
  }

  return createEl('div', { class: 'engine-panel__body' }, sections.filter(Boolean));
}

// The chat bar's compact view: what runs this model, its context, and the
// template in force, with the full panel one link away. No settings: the
// chat sampler panel owns the per-request ones, and everything else lives on
// the models page. The cache line is the one reuse fact each engine leads
// with: gguf's reuse class, MLX's reuse mode (decided at load) or, unloaded,
// its reuse. The spec decode line appears only for a model with a drafter.
export function renderEngineCompact(engine) {
  if (!engine) {
    return createEl('div', { class: 'muted small' }, ['This server reports no engine description.']);
  }
  const reuse = engine.cache?.reuse_class
    ?? (readFact(engine.cache?.reuse_mode) != null ? engine.cache.reuse_mode : engine.cache?.reuse);
  const rows = [
    factRow('runtime', engine.runtime?.value, engine.runtime?.provenance, engine.runtime?.source),
    ...slotRows({ context: engine.context || {} }),
    factRow('template', engine.template?.origin?.value, engine.template?.origin?.provenance,
      engine.template?.origin?.source),
  ];
  const backendFact = engine.decoding?.model_backend;
  if (readFact(backendFact) != null) {
    rows.push(factRow('model backend', backendFact.value, backendFact.provenance, backendFact.source));
  }
  if (reuse) rows.push(factRow('cache reuse', reuse.value, reuse.provenance, reuse.source));
  const spec = specState(engine);
  if (spec) rows.push(factRow('spec decode', spec.word, spec.provenance, spec.reason));
  const dist = distributedState(engine);
  if (dist) rows.push(factRow(dist.label, dist.word, dist.provenance, dist.reason));
  const warnings = Array.isArray(engine.health_warnings) ? engine.health_warnings : [];
  if (warnings.length) {
    const warnCount = warnings.filter((w) => w?.severity === 'warn').length;
    const summaryLabel = warnCount > 0
      ? `${warnCount} warning${warnCount === 1 ? '' : 's'}`
      : `${warnings.length} note${warnings.length === 1 ? '' : 's'}`;
    rows.push(factRow(
      'health',
      summaryLabel,
      warnCount > 0 ? 'warn' : 'info',
      warnings.map((w) => w?.message).filter(Boolean).join(' '),
    ));
  }
  return createEl('div', { class: 'engine-panel__body engine-panel__body--compact' }, [
    ...rows,
    createEl('a', { href: '#/models', class: 'small' }, ['Every setting and why: Models page']),
  ]);
}

function fmtScale(n) {
  return Number.isInteger(n) ? String(n) : String(Number(n.toFixed(3)));
}

// Per-reply decoding stamps from `stats.decoding` (DecodingInfo).
// Returns an array of short human-readable labels for the assistant footer.
export function formatDecodingStats(decoding) {
  if (!decoding || typeof decoding !== 'object') return [];
  const parts = [];
  const lc = Number(decoding.layer_contrast);
  const lcActive = Number.isFinite(lc) && lc > 0;
  const loopC = Number(decoding.loop_contrast);
  const loopActive = Number.isFinite(loopC) && loopC > 0;

  if (lcActive) {
    const bits = [];
    if (decoding.layer_contrast_ref_layer != null) bits.push(`L${decoding.layer_contrast_ref_layer}`);
    if (decoding.draft_blocked === 'layer_contrast') bits.push('draft off');
    parts.push(`DoLa x${fmtScale(lc)}${bits.length ? ` (${bits.join(', ')})` : ''}`);
  }
  if (loopActive) {
    const bits = [];
    if (decoding.draft_blocked === 'loop_contrast') bits.push('draft off');
    parts.push(`LoopCD x${fmtScale(loopC)}${bits.length ? ` (${bits.join(', ')})` : ''}`);
  }
  if (decoding.draft_blocked) {
    if (decoding.draft_blocked === 'max_context') {
      parts.push('draft off (context cap)');
    } else if (decoding.draft_blocked === 'logits_processor') {
      parts.push('draft off (processor)');
    } else if (decoding.draft_blocked === 'pipeline_parallel') {
      parts.push('draft off (pipeline)');
    } else if (decoding.draft_blocked === 'layer_contrast' && !lcActive) {
      parts.push('draft off (DoLa)');
    } else if (decoding.draft_blocked === 'loop_contrast' && !loopActive) {
      parts.push('draft off (LoopCD)');
    }
  }
  if (decoding.thinking_loop_broken_at != null) {
    parts.push(`loop broken @ ${decoding.thinking_loop_broken_at}t`);
  }
  return parts;
}

// What decoding modifiers are currently ARMED for the next reply.
// Returns { labels: string[], details: string[], focusSelector: string | null }.
export function activeDecodingSummary({
  caps = [],
  params = {},
  thinkingActive = true,
} = {}) {
  const labels = [];
  const details = [];
  let focusSelector = null;

  const capSet = new Set(caps || []);
  const lc = Number(params?.layer_contrast);
  if (capSet.has('layer_contrast') && Number.isFinite(lc) && lc > 0) {
    labels.push(`DoLa x${fmtScale(lc)}`);
    details.push(
      thinkingActive
        ? `Layer contrast (DoLa) x${fmtScale(lc)} — bypasses thinking, contrasts final vs premature layer logits on visible text (disables speculative drafting).`
        : `Layer contrast (DoLa) x${fmtScale(lc)} — contrasts final vs premature layer logits (disables speculative drafting).`,
    );
    if (!focusSelector) focusSelector = '#set-layer_contrast';
  }
  const loopC = Number(params?.loop_contrast);
  if (capSet.has('loop_contrast') && Number.isFinite(loopC) && loopC > 0) {
    labels.push(`LoopCD x${fmtScale(loopC)}`);
    details.push(`Loop contrast (LoopCD) x${fmtScale(loopC)} — contrasts final vs early loop logits (disables speculative drafting).`);
    if (!focusSelector) focusSelector = '#set-loop_contrast';
  }

  return { labels, details, focusSelector };
}
