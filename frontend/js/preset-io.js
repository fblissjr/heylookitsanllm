// Preset kind derivation, parameter equality, and in-memory before/after
// diffing for the Presets review modal (shared by server-parsed file imports
// via POST /v1/presets/import and AI Preset Assist proposals).
//
// File serialization/parsing (JSON, Markdown frontmatter, safe ZIP) lives in
// one canonical home: src/heylook_llm/preset_io.py, served by
// GET /v1/presets/export and POST /v1/presets/import.
// Pure ESM with no DOM globals at import time so Node unit tests import it directly.

const FORBIDDEN_PARAM_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const VALID_PROMPT_MODES = new Set(['replace', 'prepend', 'append']);

export const PRESET_KIND_LABELS = Object.freeze({
  base: 'Base',
  addon: 'Add-on',
  media: 'Media',
  sampler: 'Knobs',
  recipe: 'Recipe',
  bundle: 'Bundle',
});

export function derivePresetKind(p) {
  if (p?.kind) return p.kind;
  if (p?.composition?.length) return 'recipe';
  const hasText = Boolean(p?.system_prompt);
  const hasMedia = Boolean(p?.system_media?.length);
  const hasParams = Object.keys(p?.params ?? {}).length > 0;
  const isReset = Array.isArray(p?.tags) && p.tags.includes('reset');
  if ((p?.prompt_mode === 'prepend' || p?.prompt_mode === 'append') && hasText) return 'addon';
  if (!hasText && hasMedia && !hasParams) return 'media';
  if (!hasText && !hasMedia && (hasParams || isReset)) return 'sampler';
  if ((hasText || hasMedia) && hasParams) return 'bundle';
  return 'base';
}

export function normalizePrompt(value) {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'string') {
    throw new Error("Preset 'system_prompt' must be a string or null");
  }
  const cleaned = value.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  return cleaned.trim() ? cleaned : null;
}

export function normalizePromptMode(value) {
  if (value === null || value === undefined || value === '') return 'replace';
  const mode = String(value).trim().toLowerCase();
  return VALID_PROMPT_MODES.has(mode) ? mode : 'replace';
}

export function normalizeParams(value) {
  if (value === null || value === undefined) return {};
  if (typeof value !== 'object' || Array.isArray(value)) {
    throw new Error("Preset 'params' must be an object");
  }
  const out = {};
  for (const [k, v] of Object.entries(value)) {
    if (FORBIDDEN_PARAM_KEYS.has(k)) {
      throw new Error(`Forbidden param key: ${k}`);
    }
    if (v !== null && v !== undefined) {
      let cleanVal = v;
      if (typeof v === 'object' && !Array.isArray(v)) {
        cleanVal = {};
        for (const [subK, subV] of Object.entries(v)) {
          if (FORBIDDEN_PARAM_KEYS.has(subK)) {
            throw new Error(`Forbidden param key: ${subK}`);
          }
          if (subV !== null && subV !== undefined) {
            Object.defineProperty(cleanVal, subK, {
              value: subV,
              enumerable: true,
              writable: true,
              configurable: true,
            });
          }
        }
      }
      Object.defineProperty(out, k, {
        value: cleanVal,
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
  }
  return out;
}

export function paramValuesEqual(a, b) {
  if (typeof a === 'boolean' || typeof b === 'boolean') return a === b;
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    const ka = Object.keys(a).sort();
    const kb = Object.keys(b).sort();
    if (ka.length !== kb.length) return false;
    for (let i = 0; i < ka.length; i += 1) {
      if (ka[i] !== kb[i] || a[ka[i]] !== b[kb[i]]) return false;
    }
    return true;
  }
  return a === b;
}

// Unified line diff with context lines. Uses exact LCS for normal prompts and
// falls back to a full replace block if the DP table would be huge.
export function unifiedLineDiff(oldText, newText, context = 3) {
  const a = oldText ? oldText.split('\n') : [];
  const b = newText ? newText.split('\n') : [];
  const m = a.length;
  const n = b.length;

  let ops;
  if (m === 0 && n === 0) return [];
  if (m === 0) {
    ops = b.map((line) => ({ type: 'add', text: line }));
  } else if (n === 0) {
    ops = a.map((line) => ({ type: 'del', text: line }));
  } else if (m * n > 400_000) {
    ops = [
      ...a.map((line) => ({ type: 'del', text: line })),
      ...b.map((line) => ({ type: 'add', text: line })),
    ];
  } else {
    const dp = Array.from({ length: m + 1 }, () => new Uint32Array(n + 1));
    for (let i = m - 1; i >= 0; i -= 1) {
      for (let j = n - 1; j >= 0; j -= 1) {
        dp[i][j] = a[i] === b[j]
          ? dp[i + 1][j + 1] + 1
          : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    ops = [];
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (a[i] === b[j]) {
        ops.push({ type: 'ctx', text: a[i], oldLine: i + 1, newLine: j + 1 });
        i += 1;
        j += 1;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ type: 'del', text: a[i], oldLine: i + 1 });
        i += 1;
      } else {
        ops.push({ type: 'add', text: b[j], newLine: j + 1 });
        j += 1;
      }
    }
    while (i < m) { ops.push({ type: 'del', text: a[i], oldLine: i + 1 }); i += 1; }
    while (j < n) { ops.push({ type: 'add', text: b[j], newLine: j + 1 }); j += 1; }
  }

  const keep = new Uint8Array(ops.length);
  for (let i = 0; i < ops.length; i += 1) {
    if (ops[i].type !== 'ctx') {
      const lo = Math.max(0, i - context);
      const hi = Math.min(ops.length - 1, i + context);
      for (let k = lo; k <= hi; k += 1) keep[k] = 1;
    }
  }

  const out = [];
  let inSkip = false;
  for (let i = 0; i < ops.length; i += 1) {
    if (keep[i]) {
      if (inSkip) {
        out.push({ type: 'hunk', text: '@@ ... @@' });
        inSkip = false;
      }
      out.push(ops[i]);
    } else if (out.length > 0) {
      inSkip = true;
    }
  }
  return out;
}

function mediaKey(blocks) {
  return (blocks ?? []).map((b) => {
    const src = b?.source ?? {};
    if (src.media_id) return `id:${src.media_id}`;
    if (src.type === 'base64' && src.data) return `b64:${src.media_type ?? ''}:${src.data.length}:${src.data.slice(0, 24)}:${src.data.slice(-24)}`;
    if (src.type === 'url' && src.url) return `url:${src.url}`;
    return '';
  }).join('|');
}

export function diffPreset(existing, incoming) {
  const oldParams = normalizeParams(existing.params ?? {});
  const newParams = normalizeParams(incoming.params ?? {});
  const keys = [...new Set([...Object.keys(oldParams), ...Object.keys(newParams)])].sort();

  const paramDiffs = [];
  for (const key of keys) {
    const hasOld = Object.prototype.hasOwnProperty.call(oldParams, key);
    const hasNew = Object.prototype.hasOwnProperty.call(newParams, key);
    if (!hasOld && hasNew) {
      paramDiffs.push({ key, kind: 'added', before: undefined, after: newParams[key] });
    } else if (hasOld && !hasNew) {
      paramDiffs.push({ key, kind: 'removed', before: oldParams[key], after: undefined });
    } else if (!paramValuesEqual(oldParams[key], newParams[key])) {
      paramDiffs.push({ key, kind: 'changed', before: oldParams[key], after: newParams[key] });
    }
  }

  const oldPrompt = normalizePrompt(existing.system_prompt ?? null);
  const newPrompt = normalizePrompt(incoming.system_prompt ?? null);
  const promptChanged = oldPrompt !== newPrompt;
  const promptDiff = promptChanged ? unifiedLineDiff(oldPrompt || '', newPrompt || '') : [];
  const mediaChanged = incoming.system_media !== undefined
    && mediaKey(existing.system_media) !== mediaKey(incoming.system_media);
  const oldMode = normalizePromptMode(existing.prompt_mode ?? 'replace');
  const newMode = normalizePromptMode(incoming.prompt_mode ?? 'replace');
  const promptModeChanged = oldMode !== newMode;
  const oldComp = JSON.stringify(existing.composition ?? []);
  const newComp = JSON.stringify(incoming.composition ?? []);
  const compositionChanged = oldComp !== newComp;
  const tagsChanged = incoming.tags !== undefined
    && JSON.stringify(existing.tags ?? []) !== JSON.stringify(incoming.tags ?? []);
  const normDesc = (v) => (typeof v === 'string' && v.trim() ? v.trim() : null);
  const descriptionChanged = incoming.description !== undefined
    && normDesc(existing.description) !== normDesc(incoming.description);

  return {
    changed: paramDiffs.length > 0 || promptChanged || mediaChanged || promptModeChanged || compositionChanged || tagsChanged || descriptionChanged,
    paramDiffs,
    promptChanged,
    promptDiff,
    mediaChanged,
    promptModeChanged,
    compositionChanged,
    tagsChanged,
    descriptionChanged,
  };
}

export function planImport(incomingList, existingPresets) {
  const byExternalKey = new Map(
    existingPresets.filter((p) => p.external_key).map((p) => [p.external_key, p]),
  );
  const byName = new Map(existingPresets.map((p) => [p.name, p]));
  const items = incomingList.map((incoming) => {
    const existing = (incoming.external_key && byExternalKey.get(incoming.external_key))
      || byName.get(incoming.name)
      || null;
    if (!existing) {
      return {
        incoming,
        existing: null,
        changed: true,
        paramDiffs: [],
        promptChanged: false,
        promptDiff: [],
        mediaChanged: false,
        promptModeChanged: false,
        compositionChanged: false,
        tagsChanged: false,
        descriptionChanged: false,
      };
    }
    const diff = diffPreset(existing, incoming);
    return { incoming, existing, ...diff };
  });
  return {
    items,
    newItems: items.filter((it) => !it.existing),
    existingItems: items.filter((it) => Boolean(it.existing)),
    changedExistingItems: items.filter((it) => it.existing && it.changed),
    unchangedExistingItems: items.filter((it) => it.existing && !it.changed),
  };
}
