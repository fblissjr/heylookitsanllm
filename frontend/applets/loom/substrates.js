// Pure /v1/messages request compiler for /loom substrates.
// Deterministic prefix ordering maximizes PrefixCacheStore and VisionFeatureCache reuse.

import { getPath, nodeText } from './weave.js';
import { PARAM_META, depthOffered, rowThinking } from '../../js/settings.js';

export const SUBSTRATES = Object.freeze(['raw', 'voices', 'tuple']);

// Playful 1-click Fork Lenses backed by real sampler / contrastive overrides.
export const FORK_LENSES = Object.freeze([
  Object.freeze({
    id: 'same',
    label: 'Base',
    description: 'Same model and settings as Fork 1',
    params: Object.freeze({}),
  }),
  Object.freeze({
    id: 'wild',
    label: 'Wild',
    description: 'Higher temperature and wider tail for bolder leaps',
    params: Object.freeze({ temperature: 1.35, min_p: 0.08, presence_penalty: 0.4 }),
  }),
  Object.freeze({
    id: 'xtc',
    label: 'Anti-cliché XTC',
    description: 'Deterministic reply-only SS_XTC + Top-n sigma with full drafting speed',
    params: Object.freeze({ temperature: 1.05, top_p: 1.0, top_k: 0, min_p: 0.04, top_n_sigma: 2.0, xtc_probability: 0.65, xtc_threshold: 0.1 }),
  }),
  Object.freeze({
    id: 'dola',
    label: 'DoLa',
    description: 'Layer contrastive decoding for sharper, less-cliché phrasing',
    capability: 'layer_contrast',
    params: Object.freeze({ layer_contrast: 0.75 }),
  }),
  Object.freeze({
    id: 'sharp',
    label: 'Sharp',
    description: 'Tighter, focused continuation',
    params: Object.freeze({ temperature: 0.65, min_p: 0.05 }),
  }),
]);

export function availableForkLenses(modelRow = null) {
  if (!modelRow || !Array.isArray(modelRow.capabilities)) return [...FORK_LENSES];
  const caps = new Set(modelRow.capabilities);
  return FORK_LENSES.filter((lens) => !lens.capability || caps.has(lens.capability));
}

export function resolveArmOverride(
  overrideSpec = {},
  { defaultModelId = '', models = [], presets = [], resolvedPreset = null } = {},
) {
  const spec = overrideSpec || {};
  const model = spec.model || defaultModelId || '';
  const modelRow = models.find((m) => m.id === model) || null;
  const lens = FORK_LENSES.find((l) => l.id === spec.lensId) || FORK_LENSES[0];
  const preset = spec.presetId ? presets.find((p) => p.id === spec.presetId) || null : null;

  const params = {};
  let appliedLens = null;
  if (lens && lens.id !== 'same') {
    const caps = Array.isArray(modelRow?.capabilities) ? new Set(modelRow.capabilities) : null;
    if (!lens.capability || !caps || caps.has(lens.capability)) {
      Object.assign(params, lens.params);
      appliedLens = lens;
    }
  }
  const presetParams = resolvedPreset?.resolved_params ?? preset?.params;
  if (presetParams && typeof presetParams === 'object') {
    Object.assign(params, presetParams);
  }
  if (spec.temperature !== undefined && spec.temperature !== '' && spec.temperature !== null) {
    params.temperature = Number(spec.temperature);
  }
  if (spec.layer_contrast !== undefined && spec.layer_contrast !== '' && spec.layer_contrast !== null) {
    params.layer_contrast = Number(spec.layer_contrast);
  }

  const labelParts = [];
  if (spec.model && spec.model !== defaultModelId) {
    labelParts.push(spec.model.split('/').pop());
  }
  if (preset?.name) {
    labelParts.push(preset.name);
  } else if (appliedLens) {
    labelParts.push(appliedLens.label);
  }
  if (spec.temperature !== undefined && spec.temperature !== '' && spec.temperature !== null) {
    labelParts.push(`t=${spec.temperature}`);
  }
  if (spec.layer_contrast !== undefined && spec.layer_contrast !== '' && spec.layer_contrast !== null) {
    labelParts.push(`DoLa ${spec.layer_contrast}`);
  }

  const resolvedPrompt = resolvedPreset
    ? (resolvedPreset.resolved_system_prompt ?? '')
    : (preset?.system_prompt ? String(preset.system_prompt) : '');

  return {
    model,
    modelRow,
    params,
    systemPrompt: resolvedPrompt ? String(resolvedPrompt) : '',
    recipe: labelParts.length ? labelParts.join(' · ') : 'Base',
  };
}

// Intentionally omits bare ']' so timestamps [14:02] and stage tags survive intact.
export const SEED_STOP_TOKENS = Object.freeze(["'}", '\n{', "')", "']", "'>"]);

const RAW_CONTINUE_SYSTEM =
  'You are in raw buffer continuation mode. Continue the exact document seamlessly from the cursor with zero assistant framing, preamble, or commentary.';

const VOICES_SYSTEM =
  'You are continuing a multi-speaker transcript. Stay strictly inside the voices and registers already present; emit raw dialogue lines prefixed by @handle: with zero assistant commentary.';

const TUPLE_SEED_SYSTEM =
  'Continue the raw dataset shard with one new single-quoted dictionary entry matching the exact key order and unfinished mid-clause cadence. Output zero commentary.';

// Frozen prefix: never shuffled, so PrefixCacheStore reuses KV across every seed roll.
export const FROZEN_TUPLE_PREFIX = Object.freeze([
  "{'form': 'harbormaster log', 'era': '1923', 'tone': 'weary', 'seed': 'By the third week of the quarantine, we had stopped logging which barges came back empty and started logging'}",
  "{'form': 'deposition readback', 'era': '1997', 'tone': 'evasive', 'seed': 'THE COURT: Read back what the witness said right before counsel objected.\\nTHE REPORTER: \"He told me the manifest already had two signatures on it when the container left Antwerp and'}",
  "{'form': 'machinist estate inventory', 'era': '1984', 'tone': 'matter-of-fact', 'seed': 'Coach house must clear by Sunday 4pm. Lot 19: three Starrett micrometer chests, one Tektronix 465 oscilloscope (powers on, trace drifts after twenty minutes), fourteen crates of'}",
  "{'form': 'lab memorandum', 'era': '1994', 'tone': 'blunt', 'seed': 'MEMO TO KILN GROUP: Do NOT open the secondary flue before the pyrometer drops below 180C. Last Tuesday someone cracked the damper early and the refractory brick'}",
  "{'form': 'shipwright ledger', 'era': '1714', 'tone': 'dry', 'seed': '14th Nov. — Paid six shillings to the diver M. Vance for cutting free what fouled the rudder; paid four shillings more that he not speak of'}",
  "{'form': 'field apiary note', 'era': '2021', 'tone': 'focused', 'seed': 'Hive 7 inspection: capped brood across seventy percent of frame depth, zero chalkbrood mummies on the landing board, alcohol-wash varroa count came back at'}",
  "{'form': 'game hotfix changelog', 'era': '2026', 'tone': 'deadpan', 'seed': 'Patch 0.9.14b:\\n- Fixed an issue where vendors in the Market Ward remembered player actions from deleted save slots\\n- Temporarily disabled rain inside'}",
  "{'form': 'voicemail transcript', 'era': '1999', 'tone': 'hurried', 'seed': 'Hey, pick up if you are there — nobody from compliance asked for your name specifically, they just wanted to know who signed out the'}",
  "{'form': 'botanical errata slip', 'era': '1889', 'tone': 'austere', 'seed': 'Errata to the Fourth Printing: Readers are advised to strike Plate VII entirely; the specimen depicted is not L. noctiluca and should under no circumstances be'}",
  "{'form': 'core-drilling log', 'era': '1972', 'tone': 'suspicious', 'seed': 'Called off penetration after the second run yielded nothing but wet slurry where the old survey clearly marked granite bedrock, which meant either the coordinates were wrong or'}",
  "{'form': 'municipal ordinance draft', 'era': '1961', 'tone': 'bureaucratic', 'seed': 'Section 4(c): No bell, whistle, or pneumatic signal mounted above the second story shall be sounded between midnight and 05:30 except in the event of'}",
  "{'form': 'slack incident thread', 'era': '2025', 'tone': 'panicked', 'seed': 'stop pushing to prod right now. open the billing dashboard and look at row 4 — why is the staging worker'}",
]);

// Rotating tail pool: 3 rows sampled & shuffled per roll to kill recency bias
// without busting the frozen 12-row KV prefix above.
const ROTATING_TUPLE_TAIL_POOL = Object.freeze([
  "{'form': 'radio astronomy log', 'era': '1977', 'tone': 'clinical', 'seed': '03:14 UTC — Feed horn 2 drifted 0.4 dB right as the slewing brake engaged, and the strip chart recorded a narrowband carrier at'}",
  "{'form': 'salvage insurance claim', 'era': '1953', 'tone': 'litigious', 'seed': 'Claimant asserts the crate was stowed above the waterline prior to the gale off Cape Flattery, yet salt crystallization along the brass hinges indicates'}",
  "{'form': 'watchmaker bench note', 'era': '1938', 'tone': 'meticulous', 'seed': 'Mainspring barrel shows two prior punch marks from Zurich, neither dated; escapement wheel tooth 11 has been hand-filed down to compensate for'}",
  "{'form': 'fermentation log', 'era': '2024', 'tone': 'frustrated', 'seed': 'Starter culture stalled at pH 4.9 around hour four for the third straight batch despite holding 43C steady; milk supplier insists nothing changed since'}",
  "{'form': 'archival placard draft', 'era': '2008', 'tone': 'wry', 'seed': 'Exhibit 14-B (recovered from sub-level 3 locker): laminated shift card, partially scorched. Handwritten on the reverse in blue ballpoint: \"If the hum drops from B-flat to'}",
  "{'form': 'railroad telegraph', 'era': '1891', 'tone': 'urgent', 'seed': 'HOLD NO. 6 FREIGHT AT JUNCTION SIDING STOP EAST BRIDGE WATCHMAN REPORTS TIMBER SHIFTING UNDER'}",
  "{'form': 'letter home', 'era': '1862', 'tone': 'quiet', 'seed': 'Cannot sleep tonight with the rain on the tent canvas making it sound like the creek back home. The colonel says we march before dawn toward'}",
  "{'form': 'usenet debugging post', 'era': '1996', 'tone': 'exasperated', 'seed': 'Has anyone actually gotten the SCSI controller to negotiate synchronous mode on kernel 2.0.14 without locking up the bus whenever'}",
  "{'form': 'museum provenance note', 'era': '1911', 'tone': 'guarded', 'seed': 'Acquired privately from the estate of Dr. H. McCready; the brass astrolabe bears an inscription on the inner rim that contradicts the catalogue date by'}",
  "{'form': 'night-shift handoff', 'era': '2018', 'tone': 'tired', 'seed': 'Boiler 2 is fine as long as you do not trust the digital readout on panel B; use the analog gauge by the catwalk and if it creeps past'}",
]);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function sampleShuffled(items, count, rng) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, Math.min(count, copy.length));
}

function cleanSlotValue(v) {
  return String(v ?? '')
    .replace(/[\r\n]+/g, ' ')
    .replace(/['{}]/g, '')
    .trim();
}

export function buildSeedPrompt({ locks = {}, rng = Math.random } = {}) {
  const tail = sampleShuffled(ROTATING_TUPLE_TAIL_POOL, 3, rng);
  const form = cleanSlotValue(locks.form);
  const era = cleanSlotValue(locks.era);
  const tone = cleanSlotValue(locks.tone);

  let opener = "{'form': '";
  const constraints = [];

  if (form && era && tone) {
    opener = `{'form': '${form}', 'era': '${era}', 'tone': '${tone}', 'seed': '`;
  } else if (form && era) {
    opener = `{'form': '${form}', 'era': '${era}', 'tone': '`;
  } else if (form) {
    opener = `{'form': '${form}', 'era': '`;
    if (tone) constraints.push(`tone='${tone}'`);
  } else {
    if (era) constraints.push(`era='${era}'`);
    if (tone) constraints.push(`tone='${tone}'`);
  }

  const prompt = `${FROZEN_TUPLE_PREFIX.join('\n')}\n${tail.join('\n')}\n${opener}`;
  const userTurn = constraints.length
    ? `Append one more entry to the raw dataset shard using ${constraints.join(', ')}.`
    : 'Append one more entry to the raw dataset shard.';

  return { prompt, opener, userTurn, locks: { form, era, tone } };
}

export function parseTupleRoll(rawOutput, opener = "{'form': '", { streaming = false } = {}) {
  const combined = `${opener}${String(rawOutput ?? '')}`;
  let cut = combined.length;
  for (const tok of SEED_STOP_TOKENS) {
    const idx = combined.indexOf(tok, opener.length);
    if (idx !== -1 && idx < cut) cut = idx;
  }
  const line = combined.slice(0, cut);

  const formMatch = line.match(/'form'\s*:\s*'([^'\n]*)'/);
  const eraMatch = line.match(/'era'\s*:\s*'([^'\n]*)'/);
  const toneMatch = line.match(/'tone'\s*:\s*'([^'\n]*)'/);
  const seedMarker = line.match(/'seed'\s*:\s*'/);

  let text = '';
  let ready = false;
  if (seedMarker && seedMarker.index !== undefined) {
    text = line.slice(seedMarker.index + seedMarker[0].length);
    ready = true;
  } else if (opener.endsWith("'seed': '")) {
    text = String(rawOutput ?? '');
    let seedCut = text.length;
    for (const tok of SEED_STOP_TOKENS) {
      const idx = text.indexOf(tok);
      if (idx !== -1 && idx < seedCut) seedCut = idx;
    }
    text = text.slice(0, seedCut);
    ready = true;
  } else if (!streaming) {
    text = String(rawOutput ?? '').trim();
  }

  return {
    form: formMatch ? formMatch[1].trim() : '',
    era: eraMatch ? eraMatch[1].trim() : '',
    tone: toneMatch ? toneMatch[1].trim() : '',
    text: text.replace(/\\n/g, '\n').trim(),
    ready,
  };
}

export function extractSpeakers(text) {
  const found = [];
  const seen = new Set();
  const re = /(?:^|\n)@([a-zA-Z0-9_-]{1,32}):/g;
  let m;
  while ((m = re.exec(String(text ?? ''))) !== null) {
    const name = m[1];
    if (!seen.has(name)) {
      seen.add(name);
      found.push(name);
    }
  }
  return found;
}

export function sanitizeParamsForModel(rawParams = {}, modelRow = null, { forceNoThinking = false } = {}) {
  const caps = new Set(modelRow?.capabilities || []);
  const hasCaps = Boolean(modelRow && Array.isArray(modelRow.capabilities));
  const thinking = rowThinking(modelRow);
  const warnings = [];
  const out = {};

  const src = { ...rawParams };

  // Normalize internal enable_thinking spelling to wire `thinking`
  if ('enable_thinking' in src) {
    if (src.thinking === undefined && src.enable_thinking !== null) {
      src.thinking = src.enable_thinking;
    }
    delete src.enable_thinking;
  }

  // Derive numeric and integer sampler keys directly from PARAM_META (Derive, Don't Copy).
  const numericEntries = Object.entries(PARAM_META)
    .filter(([key, meta]) => meta.type === 'number' && key !== 'thinking_budget_tokens' && key !== 'layer_contrast');
  for (const [key, meta] of numericEntries) {
    const raw = src[key];
    if (raw === null || raw === undefined || raw === '') continue;
    if (hasCaps && meta.requiresCap && !caps.has(meta.requiresCap)) {
      warnings.push(`Dropped ${key} (not supported by ${modelRow.id}).`);
      continue;
    }
    const isInt = Number.isInteger(meta.step) && meta.step >= 1;
    const parsed = isInt ? Math.floor(Number(raw)) : Number(raw);
    if (!Number.isFinite(parsed)) continue;
    if (key === 'seed') {
      if (parsed >= (meta?.min ?? 0) && parsed <= (meta?.max ?? 4294967294)) {
        out.seed = parsed;
      }
      continue;
    }
    const lo = meta?.min ?? -Infinity;
    const hi = meta?.max ?? Infinity;
    if (key === 'max_tokens' && parsed < lo) continue;
    if (key === 'repetition_context_size' && parsed < lo) continue;
    out[key] = clamp(parsed, lo, hi);
  }

  for (const contrastKey of ['layer_contrast']) {
    const raw = src[contrastKey];
    if (raw === null || raw === undefined || raw === '') continue;
    const meta = PARAM_META[contrastKey];
    const val = clamp(Number(raw), meta?.min ?? 0.0, meta?.max ?? 2.0);
    if (!Number.isFinite(val) || val < 0) continue;
    if (hasCaps && !caps.has(contrastKey)) {
      if (val > 0) warnings.push(`Dropped ${contrastKey} (not supported by ${modelRow.id}).`);
    } else {
      out[contrastKey] = val;
    }
  }

  if (forceNoThinking) {
    // v2.0.316 guard: never pair thinking=false with reasoning_effort or thinking_budget_tokens.
    if (!hasCaps || caps.has('thinking')) {
      out.thinking = false;
    }
  } else {
    const wantThinking = src.thinking;
    if (wantThinking !== null && wantThinking !== undefined) {
      if (!hasCaps || caps.has('thinking')) {
        out.thinking = wantThinking;
      }
    }
    const thinkingExplicitlyOff =
      out.thinking === false ||
      (out.thinking && typeof out.thinking === 'object' && out.thinking.type === 'disabled');

    if (!thinkingExplicitlyOff) {
      if (
        typeof src.reasoning_effort === 'string' &&
        /^[A-Za-z0-9_-]{1,32}$/.test(src.reasoning_effort.trim()) &&
        (!hasCaps || caps.has('reasoning_effort'))
      ) {
        const eff = src.reasoning_effort.trim();
        if (!thinking || depthOffered(eff, thinking)) {
          out.reasoning_effort = eff;
        }
      }
      const budgetEnforced = thinking?.budget?.enforced !== false;
      if (
        src.thinking_budget_tokens !== null &&
        src.thinking_budget_tokens !== undefined &&
        src.thinking_budget_tokens !== '' &&
        (!hasCaps || (caps.has('thinking') && caps.has('thinking_budget'))) &&
        budgetEnforced
      ) {
        const budget = Math.floor(Number(src.thinking_budget_tokens));
        if (Number.isFinite(budget) && budget >= 0) {
          out.thinking = {
            type: 'enabled',
            budget_tokens: budget,
          };
        }
      }
      if (
        typeof src.thinking_loop_guard === 'string' &&
        ['off', 'standard', 'strict'].includes(src.thinking_loop_guard)
      ) {
        if (hasCaps && !caps.has('thinking_loop_guard')) {
          if (src.thinking_loop_guard !== 'off') {
            warnings.push(`Dropped thinking_loop_guard (not supported by ${modelRow.id}).`);
          }
        } else {
          out.thinking_loop_guard = src.thinking_loop_guard;
        }
      }
    }
  }

  if (typeof src.preserve_thinking === 'boolean') {
    if (hasCaps && !caps.has('preserve_thinking')) {
      warnings.push(`Dropped preserve_thinking (not supported by ${modelRow.id}).`);
    } else {
      out.preserve_thinking = src.preserve_thinking;
    }
  }

  return { params: out, warnings };
}

function dataUrlToBase64Parts(dataUrl, fallbackMediaType = 'image/jpeg') {
  const m = String(dataUrl || '').match(/^data:([^;]+);base64,(.+)$/);
  if (m) return { media_type: m[1], data: m[2] };
  return { media_type: fallbackMediaType, data: String(dataUrl || '') };
}

const CIRCLED_NUMS = ['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨'];

function collectPathVisuals(weave, path, extraImages = []) {
  const imageBlocks = [];
  const reticleNotes = [];
  const roleNotes = [];
  let imgIndex = 0;

  for (const node of path) {
    for (const block of node.blocks || []) {
      if (block.type !== 'image' || !block.blobRef) continue;
      const entry = weave.media?.[block.blobRef];
      if (!entry || !entry.dataUrl) continue;
      imgIndex += 1;
      const { media_type, data } = dataUrlToBase64Parts(entry.dataUrl, entry.mediaType);
      imageBlocks.push({
        type: 'image',
        source: { type: 'base64', media_type, data },
      });
      if (block.role === 'prior') {
        roleNotes.push(`Image ${imgIndex} is a visual atmosphere/style prior.`);
      }
      if (Array.isArray(block.reticles) && block.reticles.length) {
        const pins = block.reticles
          .map((r) => `${CIRCLED_NUMS[r.n - 1] || `(${r.n})`} (${Math.round(r.x * 100)}%, ${Math.round(r.y * 100)}%)`)
          .join(', ');
        reticleNotes.push(`Pinned regions on Image ${imgIndex}: ${pins}.`);
      }
    }
  }

  for (const extra of extraImages) {
    if (!extra?.dataUrl) continue;
    imgIndex += 1;
    const { media_type, data } = dataUrlToBase64Parts(extra.dataUrl, extra.mediaType);
    imageBlocks.push({
      type: 'image',
      source: { type: 'base64', media_type, data },
    });
    if (extra.label) roleNotes.push(`Image ${imgIndex}: ${extra.label}`);
  }

  const visualNote = [...roleNotes, ...reticleNotes].join(' ');
  return { imageBlocks, visualNote };
}

export function compileMessagesRequest(
  weave,
  nodeId,
  {
    substrate = 'raw',
    modelRow = null,
    modelId = '',
    baseParams = {},
    armOverride = {},
    systemPrompt = '',
    nextSpeaker = '',
    isSeedRoll = false,
    tupleLocks = {},
    extraImages = [],
    reticleFocus = null,
    voiceCastFromImage = false,
    rng = Math.random,
  } = {},
) {
  const resolvedModel = armOverride.model || modelId || modelRow?.id || '';
  const effectiveSystemPrompt = (armOverride.systemPrompt || systemPrompt || '').trim();
  const path = getPath(weave, nodeId);
  const pathText = path.map(nodeText).join('');
  const { imageBlocks, visualNote } = collectPathVisuals(weave, path, extraImages);
  const focusPinNum = Number(reticleFocus);
  const focusNote = Number.isInteger(focusPinNum) && focusPinNum >= 1 && focusPinNum <= 9
    ? `Focus closely on pinned region ${CIRCLED_NUMS[focusPinNum - 1]} and weave directly from what is happening right there.`
    : '';
  const combinedVisualNote = [visualNote, focusNote].filter(Boolean).join(' ');

  const mergedRawParams = { ...baseParams, ...(armOverride.params || {}) };
  const offDepth = rowThinking(modelRow)?.depth?.off ?? null;
  const effStr = typeof mergedRawParams.reasoning_effort === 'string' ? mergedRawParams.reasoning_effort.trim() : '';
  const explicitThinking =
    mergedRawParams.thinking === true ||
    mergedRawParams.enable_thinking === true ||
    (mergedRawParams.thinking && typeof mergedRawParams.thinking === 'object' && mergedRawParams.thinking.type === 'enabled') ||
    (Boolean(effStr) && effStr !== offDepth) ||
    (mergedRawParams.thinking_budget_tokens !== null &&
      mergedRawParams.thinking_budget_tokens !== undefined &&
      mergedRawParams.thinking_budget_tokens !== '');
  const explicitThinkingOff =
    mergedRawParams.thinking === false ||
    mergedRawParams.enable_thinking === false ||
    (mergedRawParams.thinking && typeof mergedRawParams.thinking === 'object' && mergedRawParams.thinking.type === 'disabled');
  const forceNoThinking = isSeedRoll || explicitThinkingOff || (!explicitThinking && armOverride.allowThinking !== true);

  const { params, warnings } = sanitizeParamsForModel(mergedRawParams, modelRow, { forceNoThinking });

  if (imageBlocks.length > 0 && modelRow && Array.isArray(modelRow.capabilities) && !modelRow.capabilities.includes('vision')) {
    warnings.push(`Model ${resolvedModel} does not advertise vision; attached images omitted.`);
  }
  const canVision = !modelRow || !Array.isArray(modelRow.capabilities) || modelRow.capabilities.includes('vision');
  const wireImages = canVision ? imageBlocks : [];

  if (isSeedRoll) {
    const seed = buildSeedPrompt({ locks: tupleLocks, rng });
    const seedParams = {
      ...params,
      temperature: clamp(Math.max(params.temperature ?? 1.05, 1.05), 0.0, 2.0),
      max_tokens: Math.min(params.max_tokens ?? 240, 400),
    };
    const userContent = wireImages.length
      ? [...wireImages, { type: 'text', text: [combinedVisualNote, seed.userTurn].filter(Boolean).join('\n') }]
      : seed.userTurn;

    return {
      body: {
        model: resolvedModel,
        system: effectiveSystemPrompt || TUPLE_SEED_SYSTEM,
        messages: [
          { role: 'user', content: userContent },
          { role: 'assistant', content: seed.prompt },
        ],
        stop_sequences: [...SEED_STOP_TOKENS],
        ...seedParams,
      },
      warnings,
      opener: seed.opener,
      isSeedRoll: true,
    };
  }

  let sys = effectiveSystemPrompt;
  let userText = '<cmd>cat untitled.txt</cmd>';
  let prefill = pathText;

  if (substrate === 'voices') {
    sys = sys || VOICES_SYSTEM;
    const defaultPrompt = (voiceCastFromImage || !prefill.trim()) && wireImages.length > 0
      ? 'Start a vivid multi-speaker observation thread with 3 distinct @handles reacting directly to the attached image(s), with zero assistant preamble.'
      : 'Continue the transcript.';
    userText = [combinedVisualNote, defaultPrompt].filter(Boolean).join('\n');
    const speaker = String(nextSpeaker || '').replace(/^@+/, '').trim();
    if (speaker) {
      const sep = prefill && !prefill.endsWith('\n') ? '\n' : '';
      prefill = `${prefill}${sep}@${speaker}: `;
    }
  } else if (substrate === 'tuple') {
    sys = sys || RAW_CONTINUE_SYSTEM;
    const activeTuple = [...path].reverse().find((n) => n.meta?.tuple)?.meta?.tuple;
    const tupleNote = activeTuple
      ? `[${[activeTuple.form, activeTuple.era, activeTuple.tone].filter(Boolean).join(' · ')}]`
      : '';
    const cue = !prefill.trim() && wireImages.length > 0
      ? 'Write an immediate, concrete opening fragment grounded strictly in the attached image(s), with zero assistant preamble or framing.'
      : '<cmd>cat untitled.txt</cmd>';
    userText = [tupleNote, combinedVisualNote, cue].filter(Boolean).join('\n');
  } else {
    sys = sys || RAW_CONTINUE_SYSTEM;
    const cue = !prefill.trim() && wireImages.length > 0
      ? 'Write an immediate, concrete opening fragment grounded strictly in the attached image(s), with zero assistant preamble or framing.'
      : '<cmd>cat untitled.txt</cmd>';
    userText = [combinedVisualNote, cue].filter(Boolean).join('\n');
  }

  const userContent = wireImages.length
    ? [...wireImages, { type: 'text', text: userText }]
    : userText;

  const messages = prefill
    ? [
        { role: 'user', content: userContent },
        { role: 'assistant', content: prefill },
      ]
    : [{ role: 'user', content: userContent }];

  if (modelRow?.provider === 'gguf' && messages[messages.length - 1].role === 'assistant') {
    warnings.push('GGUF continues trailing assistant prefill directly; if a template rejects prefill, switch to a raw-compatible model.');
  }

  return {
    body: {
      model: resolvedModel,
      system: sys,
      messages,
      ...params,
    },
    warnings,
    opener: '',
    isSeedRoll: false,
  };
}
