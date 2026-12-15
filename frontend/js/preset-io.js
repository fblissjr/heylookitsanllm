// Portable preset import/export (JSON, Markdown, & safe ZIP), before/after
// diffing, and zero-dependency ZIP builder/reader for bulk preset export/import.
//
// Format parity: mirrors src/heylook_llm/preset_io.py so files exported from
// the UI and from `uv run heylook presets` interchange losslessly.
// Pure ESM with no DOM globals at import time so Node unit tests import it directly.

// Safe ZIP bounds (mirrored in src/heylook_llm/preset_io.py).
export const MAX_ZIP_ARCHIVE_BYTES = 20 * 1024 * 1024;
export const MAX_ZIP_ENTRIES = 500;
export const MAX_ZIP_ENTRY_BYTES = 2 * 1024 * 1024;
export const MAX_ZIP_TOTAL_BYTES = 20 * 1024 * 1024;
export const MAX_FILENAME_STEM_LEN = 100;

const WINDOWS_RESERVED_NAMES = new Set([
  'CON', 'PRN', 'AUX', 'NUL',
  'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
  'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9',
]);
const DRIVE_PREFIX_RE = /^[A-Za-z]:/;

const FORBIDDEN_PARAM_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const VALID_PROMPT_MODES = new Set(['replace', 'prepend', 'append']);
const YAML_SPECIAL_START = new Set([...'?:,-[]{}#&*!|>\'"%@`']);
const YAML_BOOL_OR_NULL = new Set(['true', 'false', 'null', 'yes', 'no', 'on', 'off', '~']);
const INT_RE = /^-?\d+$/;
const FLOAT_RE = /^-?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$/;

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
  if ((p?.prompt_mode === 'prepend' || p?.prompt_mode === 'append') && hasText) return 'addon';
  if (!hasText && hasMedia && !hasParams) return 'media';
  if (!hasText && !hasMedia && hasParams) return 'sampler';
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

export function normalizeSystemMedia(value) {
  if (value === null || value === undefined) return undefined;
  if (!Array.isArray(value)) {
    throw new Error("Preset 'system_media' must be an array of image blocks");
  }
  const out = [];
  for (const block of value) {
    if (!block || typeof block !== 'object' || block.type !== 'image') {
      throw new Error("Preset 'system_media' entries must be image blocks");
    }
    const src = block.source;
    if (!src || typeof src !== 'object') {
      throw new Error("Preset system_media image block requires a 'source' object");
    }
    if (src.type === 'base64') {
      if (typeof src.media_type !== 'string' || !src.media_type || typeof src.data !== 'string' || !src.data) {
        throw new Error("base64 system_media image requires 'media_type' and non-empty 'data'");
      }
      out.push({ type: 'image', source: { type: 'base64', media_type: src.media_type, data: src.data } });
    } else if (src.type === 'url') {
      if (typeof src.url !== 'string' || !src.url) {
        throw new Error("url system_media image requires a non-empty 'url'");
      }
      const cleanSrc = { type: 'url', url: src.url };
      if (typeof src.media_type === 'string' && src.media_type) cleanSrc.media_type = src.media_type;
      if (typeof src.media_id === 'string' && src.media_id) cleanSrc.media_id = src.media_id;
      out.push({ type: 'image', source: cleanSrc });
    } else {
      throw new Error("system_media image source 'type' must be 'base64' or 'url'");
    }
  }
  return out;
}

export function normalizeExternalKey(value) {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'string') {
    throw new Error("Preset 'external_key' must be a string or null");
  }
  const cleaned = value.trim();
  return cleaned || null;
}

export function normalizePromptMode(value) {
  if (value === null || value === undefined || value === '') return 'replace';
  if (typeof value !== 'string') {
    throw new Error("Preset 'prompt_mode' must be a string");
  }
  const cleaned = value.trim().toLowerCase();
  if (!VALID_PROMPT_MODES.has(cleaned)) {
    throw new Error(`Preset 'prompt_mode' must be one of append, prepend, replace (got ${JSON.stringify(value)})`);
  }
  return cleaned;
}

export function normalizeComposition(value) {
  if (value === null || value === undefined) return null;
  if (!Array.isArray(value)) {
    throw new Error("Preset 'composition' must be a list of preset references or null");
  }
  const out = [];
  for (const item of value) {
    if (typeof item !== 'string' || !item.trim()) {
      throw new Error("Each entry in preset 'composition' must be a non-empty string");
    }
    out.push(item.trim());
  }
  return out.length ? out : null;
}

export function normalizeTags(value) {
  if (value === null || value === undefined) return [];
  if (!Array.isArray(value)) {
    throw new Error("Preset 'tags' must be a list of strings or null");
  }
  const out = [];
  const seen = new Set();
  for (const item of value) {
    if (typeof item !== 'string') {
      throw new Error("Each entry in preset 'tags' must be a string");
    }
    const cleaned = item.trim().toLowerCase();
    if (!cleaned || seen.has(cleaned)) continue;
    seen.add(cleaned);
    out.push(cleaned);
  }
  return out;
}

export function normalizePreset(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Preset entry must be an object');
  }
  if (typeof raw.name !== 'string' || !raw.name.trim()) {
    throw new Error("Preset 'name' must be a non-empty string");
  }
  const out = {
    name: raw.name.trim(),
    system_prompt: normalizePrompt(raw.system_prompt ?? null),
    params: normalizeParams(raw.params ?? {}),
  };
  if (Object.prototype.hasOwnProperty.call(raw, 'system_media') && raw.system_media !== undefined) {
    const media = normalizeSystemMedia(raw.system_media);
    if (media !== undefined) out.system_media = media;
  }
  if (Object.prototype.hasOwnProperty.call(raw, 'external_key') && raw.external_key !== undefined && raw.external_key !== null) {
    const extKey = normalizeExternalKey(raw.external_key);
    if (extKey) out.external_key = extKey;
  }
  if (Object.prototype.hasOwnProperty.call(raw, 'prompt_mode') && raw.prompt_mode !== undefined && raw.prompt_mode !== null) {
    const mode = normalizePromptMode(raw.prompt_mode);
    if (mode !== 'replace') out.prompt_mode = mode;
  }
  if (Object.prototype.hasOwnProperty.call(raw, 'composition') && raw.composition !== undefined && raw.composition !== null) {
    const comp = normalizeComposition(raw.composition);
    if (comp) out.composition = comp;
  }
  if (Object.prototype.hasOwnProperty.call(raw, 'tags') && raw.tags !== undefined && raw.tags !== null) {
    const tags = normalizeTags(raw.tags);
    if (tags.length || Array.isArray(raw.tags)) out.tags = tags;
  }
  return out;
}

export function slugifyPresetName(name) {
  let slug = String(name ?? '')
    .trim()
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/-{2,}/g, '-')
    .replace(/\.{2,}/g, '.')
    .replace(/^[-.]+|[-.]+$/g, '');
  if (slug.length > MAX_FILENAME_STEM_LEN) {
    slug = slug.slice(0, MAX_FILENAME_STEM_LEN).replace(/[-.]+$/, '');
  }
  if (!slug) return 'preset';
  const head = slug.split('.', 1)[0].toUpperCase();
  if (WINDOWS_RESERVED_NAMES.has(head)) {
    slug = `${slug}-preset`;
  }
  return slug;
}

export function uniquePresetFilenames(presets, ext = 'json') {
  const cleanExt = String(ext ?? '').replace(/^\./, '').toLowerCase();
  if (cleanExt !== 'json' && cleanExt !== 'md') {
    throw new Error(`Unsupported preset export extension: ${ext}`);
  }
  const used = new Set();
  return presets.map((p) => {
    const base = slugifyPresetName(p.name);
    let candidate = `${base}.${cleanExt}`;
    let key = candidate.toLowerCase();
    if (used.has(key)) {
      let n = 2;
      while (used.has(`${base}-${n}.${cleanExt}`.toLowerCase())) n += 1;
      candidate = `${base}-${n}.${cleanExt}`;
      key = candidate.toLowerCase();
    }
    used.add(key);
    return candidate;
  });
}

export function uniqueMarkdownFilenames(presets) {
  return uniquePresetFilenames(presets, 'md');
}

// ---------------------------------------------------------------------------
// JSON serialization / parsing (one JSON object per preset)
// ---------------------------------------------------------------------------

export function serializePresetJson(preset) {
  const rec = normalizePreset(preset);
  if (!rec.system_media?.length) delete rec.system_media;
  return `${JSON.stringify(rec, null, 2)}\n`;
}

export function parsePresetJson(text) {
  const cleaned = String(text ?? '').replace(/^\uFEFF/, '');
  let data;
  try {
    data = JSON.parse(cleaned);
  } catch (err) {
    throw new Error(`Invalid JSON: ${err.message}`);
  }
  if (!data || typeof data !== 'object' || Array.isArray(data) || !('name' in data)) {
    throw new Error(
      "JSON file must contain a single preset object with 'name' "
      + '(use a .zip archive or multiple .json files for bulk import)',
    );
  }
  return normalizePreset(data);
}

// ---------------------------------------------------------------------------
// Markdown serialization / parsing (YAML-style frontmatter + prompt body)
// ---------------------------------------------------------------------------

function formatYamlScalar(value) {
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'number') return String(value);
  if (typeof value === 'object' && !Array.isArray(value)) {
    const sorted = {};
    for (const k of Object.keys(value).sort()) {
      if (!FORBIDDEN_PARAM_KEYS.has(k)) sorted[k] = value[k];
    }
    return JSON.stringify(sorted);
  }
  const text = String(value);
  const needsQuote = (
    !text
    || text !== text.trim()
    || YAML_SPECIAL_START.has(text[0])
    || text.includes(': ')
    || text.endsWith(':')
    || text.includes(' #')
    || /[\n\r\t"\\]/.test(text)
    || YAML_BOOL_OR_NULL.has(text.toLowerCase())
    || INT_RE.test(text)
    || FLOAT_RE.test(text)
  );
  return needsQuote ? JSON.stringify(text) : text;
}

function parseYamlScalar(raw, { asString = false } = {}) {
  const s = raw.trim();
  if (!s) return asString ? '' : null;
  if (s.startsWith('"')) {
    try {
      const val = JSON.parse(s);
      return asString ? String(val) : val;
    } catch (err) {
      throw new Error(`Invalid quoted string in frontmatter: ${s} (${err.message})`);
    }
  }
  if (s.length >= 2 && s.startsWith("'") && s.endsWith("'")) {
    return s.slice(1, -1).replace(/''/g, "'");
  }
  if (asString) return s;
  if (s.startsWith('{') && s.endsWith('}')) {
    let parsed;
    try {
      parsed = JSON.parse(s);
    } catch (err) {
      throw new Error(`Invalid inline object in frontmatter: ${s} (${err.message})`);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error(`Expected JSON object in frontmatter: ${s}`);
    }
    const clean = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (FORBIDDEN_PARAM_KEYS.has(k)) {
        throw new Error(`Forbidden param key: ${k}`);
      }
      clean[k] = v;
    }
    return clean;
  }
  const low = s.toLowerCase();
  if (low === 'true') return true;
  if (low === 'false') return false;
  if (low === 'null' || low === '~') return null;
  if (INT_RE.test(s)) return Number.parseInt(s, 10);
  if (FLOAT_RE.test(s)) return Number.parseFloat(s);
  return s;
}

export function serializePresetMarkdown(preset) {
  const rec = normalizePreset(preset);
  const lines = ['---', `name: ${formatYamlScalar(rec.name)}`];
  if (rec.external_key) {
    lines.push(`external_key: ${formatYamlScalar(rec.external_key)}`);
  }
  if (rec.prompt_mode && rec.prompt_mode !== 'replace') {
    lines.push(`prompt_mode: ${formatYamlScalar(rec.prompt_mode)}`);
  }
  if (rec.composition?.length) {
    lines.push('composition:');
    for (const ref of rec.composition) {
      lines.push(`  - ${formatYamlScalar(ref)}`);
    }
  }
  if (rec.tags?.length) {
    lines.push('tags:');
    for (const tag of rec.tags) {
      lines.push(`  - ${formatYamlScalar(tag)}`);
    }
  }
  const paramKeys = Object.keys(rec.params).sort();
  if (paramKeys.length) {
    lines.push('params:');
    for (const key of paramKeys) {
      const val = rec.params[key];
      if (val !== null && val !== undefined) {
        lines.push(`  ${key}: ${formatYamlScalar(val)}`);
      }
    }
  }
  lines.push('---');
  let out = `${lines.join('\n')}\n`;
  if (rec.system_prompt) {
    out += `\n${rec.system_prompt}`;
    if (!rec.system_prompt.endsWith('\n')) out += '\n';
  }
  return out;
}

export function parsePresetMarkdown(text, fallbackName = null) {
  const cleaned = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleaned.split('\n');

  let name = null;
  let externalKey = null;
  let promptMode = null;
  let composition = null;
  let tags = null;
  const params = Object.create(null);
  let bodyText = cleaned;

  if (lines.length && lines[0].trim() === '---') {
    let endIdx = -1;
    for (let i = 1; i < lines.length; i += 1) {
      if (lines[i].trim() === '---') {
        endIdx = i;
        break;
      }
    }
    if (endIdx < 0) {
      throw new Error("Unclosed frontmatter block (missing closing '---')");
    }

    let inParams = false;
    let inComposition = false;
    let inTags = false;
    for (let i = 1; i < endIdx; i += 1) {
      const line = lines[i];
      if (!line.trim() || line.trimStart().startsWith('#')) continue;
      const indent = line.length - line.replace(/^ +/, '').length;
      if (indent === 0) {
        inParams = false;
        inComposition = false;
        inTags = false;
        const colon = line.indexOf(':');
        if (colon < 0) throw new Error(`Malformed frontmatter line: ${line}`);
        const key = line.slice(0, colon).trim();
        const rest = line.slice(colon + 1).trim();
        if (key === 'name') {
          name = parseYamlScalar(rest, { asString: true });
        } else if (key === 'external_key') {
          externalKey = parseYamlScalar(rest, { asString: true }) || null;
        } else if (key === 'prompt_mode') {
          promptMode = parseYamlScalar(rest, { asString: true }) || null;
        } else if (key === 'composition') {
          if (!rest) {
            inComposition = true;
            composition = [];
          } else if (rest.startsWith('[')) {
            let parsedC;
            try { parsedC = JSON.parse(rest); }
            catch (err) { throw new Error(`Invalid inline composition JSON: ${err.message}`); }
            if (!Array.isArray(parsedC)) {
              throw new Error("Frontmatter 'composition' must be a list");
            }
            composition = parsedC;
          } else {
            throw new Error(`Unexpected value for 'composition': ${rest}`);
          }
        } else if (key === 'tags') {
          if (!rest) {
            inTags = true;
            tags = [];
          } else if (rest.startsWith('[')) {
            let parsedT;
            try { parsedT = JSON.parse(rest); }
            catch (err) { throw new Error(`Invalid inline tags JSON: ${err.message}`); }
            if (!Array.isArray(parsedT)) {
              throw new Error("Frontmatter 'tags' must be a list");
            }
            tags = parsedT;
          } else {
            throw new Error(`Unexpected value for 'tags': ${rest}`);
          }
        } else if (key === 'params') {
          if (!rest) {
            inParams = true;
          } else if (rest.startsWith('{')) {
            let parsed;
            try { parsed = JSON.parse(rest); }
            catch (err) { throw new Error(`Invalid inline params JSON: ${err.message}`); }
            if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
              throw new Error("Frontmatter 'params' must be an object");
            }
            for (const [k, v] of Object.entries(parsed)) {
              if (FORBIDDEN_PARAM_KEYS.has(k)) {
                throw new Error(`Forbidden param key: ${k}`);
              }
              params[k] = v;
            }
          } else {
            throw new Error(`Unexpected value for 'params': ${rest}`);
          }
        }
      } else if (inParams) {
        const colon = line.indexOf(':');
        if (colon < 0) throw new Error(`Malformed param line: ${line}`);
        const pKey = line.slice(0, colon).trim();
        if (FORBIDDEN_PARAM_KEYS.has(pKey)) {
          throw new Error(`Forbidden param key: ${pKey}`);
        }
        const pVal = parseYamlScalar(line.slice(colon + 1));
        if (pVal !== null && pVal !== undefined) params[pKey] = pVal;
      } else if (inComposition) {
        const stripped = line.trim();
        if (!stripped.startsWith('- ')) {
          throw new Error(`Malformed composition item: ${line}`);
        }
        if (!composition) composition = [];
        composition.push(parseYamlScalar(stripped.slice(2).trim(), { asString: true }));
      } else if (inTags) {
        const stripped = line.trim();
        if (!stripped.startsWith('- ')) {
          throw new Error(`Malformed tag item: ${line}`);
        }
        if (!tags) tags = [];
        tags.push(parseYamlScalar(stripped.slice(2).trim(), { asString: true }));
      } else {
        throw new Error(`Unexpected indented frontmatter line: ${line}`);
      }
    }

    const restLines = lines.slice(endIdx + 1);
    if (restLines.length && restLines[0] === '') restLines.shift();
    if (restLines.length && restLines[restLines.length - 1] === '') restLines.pop();
    bodyText = restLines.join('\n');
  } else {
    bodyText = cleaned.replace(/\n+$/, '');
  }

  const resolvedName = String(name || fallbackName || '').trim();
  if (!resolvedName) {
    throw new Error("Markdown preset is missing 'name' in frontmatter");
  }
  const raw = {
    name: resolvedName,
    system_prompt: bodyText || null,
    params,
  };
  if (externalKey !== null) raw.external_key = externalKey;
  if (promptMode !== null) raw.prompt_mode = promptMode;
  if (composition !== null) raw.composition = composition;
  if (tags !== null) raw.tags = tags;
  return normalizePreset(raw);
}

function fileStem(filename) {
  const base = String(filename ?? '').split(/[\\/]/).pop() || '';
  return base.replace(/\.[^.]+$/, '');
}

function parseSinglePresetText(text, filename) {
  const lower = String(filename ?? 'file').toLowerCase();
  if (lower.endsWith('.json')) {
    return parsePresetJson(text);
  }
  if (lower.endsWith('.md') || lower.endsWith('.markdown')) {
    return parsePresetMarkdown(text, fileStem(filename));
  }
  const trimmed = text.replace(/^\uFEFF/, '').trimStart();
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    return parsePresetJson(text);
  }
  return parsePresetMarkdown(text, fileStem(filename));
}

export function parsePresetFiles(fileEntries) {
  const records = [];
  const seen = new Map();
  for (const entry of fileEntries) {
    const filename = entry.name || 'file';
    const text = entry.text ?? '';
    let rec;
    try {
      rec = parseSinglePresetText(text, filename);
    } catch (err) {
      throw new Error(`${filename}: ${err.message}`);
    }
    if (seen.has(rec.name)) {
      throw new Error(
        `Duplicate preset name "${rec.name}" in selected files (${seen.get(rec.name)} and ${filename})`,
      );
    }
    seen.set(rec.name, filename);
    records.push(rec);
  }
  if (!records.length) {
    throw new Error('No presets found in selected file(s)');
  }
  return records;
}

// ---------------------------------------------------------------------------
// Diffing & import planning
// ---------------------------------------------------------------------------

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
  if (m === 0 && n === 0) {
    return [];
  }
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

  // Collapse unchanged context outside +/- `context` lines of a change.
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

  return {
    changed: paramDiffs.length > 0 || promptChanged || mediaChanged || promptModeChanged || compositionChanged || tagsChanged,
    paramDiffs,
    promptChanged,
    promptDiff,
    mediaChanged,
    promptModeChanged,
    compositionChanged,
    tagsChanged,
  };
}

export function planImport(incomingList, existingPresets) {
  const byName = new Map(existingPresets.map((p) => [p.name, p]));
  const items = incomingList.map((incoming) => {
    const existing = byName.get(incoming.name) ?? null;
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

// ---------------------------------------------------------------------------
// Safe zero-dependency ZIP builder (STORE) & hardened ZIP reader (STORE + DEFLATE)
// ---------------------------------------------------------------------------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function hasControlChars(text) {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 32 || code === 127) return true;
  }
  return false;
}

function validateExportZipFilename(name) {
  if (typeof name !== 'string' || !name) {
    throw new Error('ZIP entry filename must be a non-empty string');
  }
  if (hasControlChars(name)) {
    throw new Error(`Unsafe control character in ZIP entry filename: ${name}`);
  }
  if (name.includes('/') || name.includes('\\')) {
    throw new Error(`ZIP export entry must be a flat filename without path separators: ${name}`);
  }
  if (name.startsWith('.') || name.includes('..')) {
    throw new Error(`Unsafe ZIP export filename: ${name}`);
  }
  return name;
}

function toDosDateTime(date = new Date()) {
  const d = date instanceof Date && !Number.isNaN(date.getTime()) ? date : new Date();
  const year = Math.min(Math.max(d.getFullYear(), 1980), 2107);
  const dosTime = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const dosDate = ((year - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  return { dosTime: dosTime & 0xffff, dosDate: dosDate & 0xffff };
}

export function buildZip(files, { now } = {}) {
  if (files.length > MAX_ZIP_ENTRIES || files.length >= 0xffff) {
    throw new Error(`Too many files for ZIP archive (${files.length} > ${MAX_ZIP_ENTRIES})`);
  }
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  const seenLower = new Set();
  const { dosTime, dosDate } = toDosDateTime(now);
  const unixRegularFileAttr = (0o100644 << 16) >>> 0;
  let offset = 0;
  let totalUncompressed = 0;

  for (const file of files) {
    const safeName = validateExportZipFilename(file.name);
    const key = safeName.toLowerCase();
    if (seenLower.has(key)) {
      throw new Error(`Duplicate filename in ZIP archive: ${safeName}`);
    }
    seenLower.add(key);

    const nameBytes = encoder.encode(safeName);
    const dataBytes = typeof file.text === 'string'
      ? encoder.encode(file.text)
      : (file.bytes instanceof Uint8Array ? file.bytes : new Uint8Array(file.bytes));
    if (dataBytes.length > MAX_ZIP_ENTRY_BYTES) {
      throw new Error(`ZIP entry "${safeName}" exceeds maximum allowed size (${MAX_ZIP_ENTRY_BYTES} bytes)`);
    }
    totalUncompressed += dataBytes.length;
    if (totalUncompressed > MAX_ZIP_TOTAL_BYTES) {
      throw new Error(`ZIP archive exceeds maximum total uncompressed size (${MAX_ZIP_TOTAL_BYTES} bytes)`);
    }

    const crc = crc32(dataBytes);

    const local = new Uint8Array(30 + nameBytes.length + dataBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);  // local file header signature
    lv.setUint16(4, 20, true);          // version needed (2.0)
    lv.setUint16(6, 0x0800, true);      // UTF-8 filename flag
    lv.setUint16(8, 0, true);           // method: STORE
    lv.setUint16(10, dosTime, true);    // mod time
    lv.setUint16(12, dosDate, true);    // mod date
    lv.setUint32(14, crc, true);
    lv.setUint32(18, dataBytes.length, true);
    lv.setUint32(22, dataBytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    local.set(nameBytes, 30);
    local.set(dataBytes, 30 + nameBytes.length);
    localParts.push(local);

    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);  // central dir signature
    cv.setUint16(4, (3 << 8) | 20, true); // version made by: Unix + 2.0
    cv.setUint16(6, 20, true);          // version needed
    cv.setUint16(8, 0x0800, true);      // UTF-8 filename flag
    cv.setUint16(10, 0, true);          // method: STORE
    cv.setUint16(12, dosTime, true);
    cv.setUint16(14, dosDate, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, dataBytes.length, true);
    cv.setUint32(24, dataBytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, unixRegularFileAttr, true); // rw-r--r-- regular file
    cv.setUint32(42, offset, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    offset += local.length;
    if (offset >= 0xffffffff) {
      throw new Error('ZIP archive exceeds 32-bit ZIP offset limit');
    }
  }

  const centralSize = centralParts.reduce((sum, p) => sum + p.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, files.length, true);
  ev.setUint16(10, files.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const total = offset + centralSize + eocd.length;
  const out = new Uint8Array(total);
  let cursor = 0;
  for (const part of [...localParts, ...centralParts, eocd]) {
    out.set(part, cursor);
    cursor += part.length;
  }
  return out;
}

export function buildPresetsZip(presets, format = 'json', opts = {}) {
  const ext = (format === 'md' || format === 'markdown') ? 'md' : 'json';
  const filenames = uniquePresetFilenames(presets, ext);
  const serialize = ext === 'md' ? serializePresetMarkdown : serializePresetJson;
  const files = presets.map((p, i) => ({
    name: filenames[i],
    text: serialize(p),
  }));
  return buildZip(files, opts);
}

function isZipMagic(bytes) {
  if (!bytes || bytes.byteLength < 4) return false;
  if (bytes[0] !== 0x50 || bytes[1] !== 0x4b) return false;
  return (
    (bytes[2] === 0x03 && bytes[3] === 0x04)
    || (bytes[2] === 0x05 && bytes[3] === 0x06)
    || (bytes[2] === 0x07 && bytes[3] === 0x08)
  );
}

function validateImportZipEntryPath(rawName) {
  if (!rawName || hasControlChars(rawName)) {
    throw new Error(`Unsafe ZIP entry path: ${rawName}`);
  }
  if (rawName.startsWith('/') || rawName.startsWith('\\') || DRIVE_PREFIX_RE.test(rawName)) {
    throw new Error(`ZIP archive contains unsafe absolute path: ${rawName}`);
  }
  const norm = rawName.replace(/\\/g, '/');
  const segments = norm.split('/').filter(Boolean);
  if (segments.some((seg) => seg === '..')) {
    throw new Error(`ZIP archive contains unsafe path traversal entry: ${rawName}`);
  }
  return norm;
}

function isIgnoredZipMetadata(normPath) {
  const segments = normPath.split('/').filter(Boolean);
  if (!segments.length) return true;
  if (segments.some((seg) => seg === '__MACOSX')) return true;
  const base = segments[segments.length - 1];
  const lower = base.toLowerCase();
  return base.startsWith('._') || lower === '.ds_store' || lower === 'thumbs.db';
}

function isUnsafeZipUnixMode(externalAttr) {
  const mode = (externalAttr >>> 16) & 0o170000;
  return mode !== 0 && mode !== 0o100000 && mode !== 0o040000;
}

function findEocdOffset(bytes, view) {
  const minPos = Math.max(0, bytes.byteLength - 22 - 65535);
  for (let pos = bytes.byteLength - 22; pos >= minPos; pos -= 1) {
    if (view.getUint32(pos, true) === 0x06054b50) {
      const commentLen = view.getUint16(pos + 20, true);
      if (pos + 22 + commentLen === bytes.byteLength) {
        return pos;
      }
    }
  }
  return -1;
}

async function inflateRawBounded(compressedBytes, maxBytes, archiveName, entryPath) {
  if (typeof DecompressionStream !== 'function') {
    throw new Error(
      `${archiveName}: Browser does not support DEFLATE ZIP decompression (DecompressionStream)`,
    );
  }
  const ds = new DecompressionStream('deflate-raw');
  const writer = ds.writable.getWriter();
  const reader = ds.readable.getReader();

  let cancelled = false;
  const writeDone = (async () => {
    try {
      const CHUNK = 16 * 1024;
      for (let off = 0; off < compressedBytes.byteLength; off += CHUNK) {
        if (cancelled) break;
        await writer.write(compressedBytes.subarray(off, Math.min(off + CHUNK, compressedBytes.byteLength)));
      }
      if (!cancelled) await writer.close();
    } catch {
      // Errors or cancellation are reported by the reader side.
    }
  })();

  const chunks = [];
  let total = 0;
  let sizeExceeded = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        sizeExceeded = true;
        cancelled = true;
        await reader.cancel().catch(() => {});
        throw new Error(
          `${archiveName}: ZIP entry "${entryPath}" exceeds maximum allowed uncompressed size`,
        );
      }
      chunks.push(value);
    }
  } catch (err) {
    cancelled = true;
    await reader.cancel().catch(() => {});
    if (sizeExceeded) throw err;
    throw new Error(`${archiveName}: Corrupt DEFLATE data in ZIP entry "${entryPath}" (${err?.message || err})`);
  } finally {
    reader.releaseLock();
    await writeDone;
  }

  const out = new Uint8Array(total);
  let cursor = 0;
  for (const chunk of chunks) {
    out.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  return out;
}

export async function extractZipPresetFiles(zipInput, { archiveName = 'archive.zip', limits = {} } = {}) {
  const maxArchiveBytes = limits.maxArchiveBytes ?? MAX_ZIP_ARCHIVE_BYTES;
  const maxEntries = limits.maxEntries ?? MAX_ZIP_ENTRIES;
  const maxEntryBytes = limits.maxEntryBytes ?? MAX_ZIP_ENTRY_BYTES;
  const maxTotalBytes = limits.maxTotalBytes ?? MAX_ZIP_TOTAL_BYTES;

  const bytes = zipInput instanceof Uint8Array ? zipInput : new Uint8Array(zipInput);
  if (bytes.byteLength > maxArchiveBytes) {
    throw new Error(`${archiveName}: ZIP archive exceeds maximum allowed size (${maxArchiveBytes} bytes)`);
  }
  if (bytes.byteLength < 22) {
    throw new Error(`${archiveName}: Invalid ZIP archive (file too small)`);
  }
  if (!isZipMagic(bytes)) {
    throw new Error(`${archiveName}: Invalid ZIP archive (missing ZIP header at start of file)`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const eocdPos = findEocdOffset(bytes, view);
  if (eocdPos < 0) {
    throw new Error(`${archiveName}: Invalid ZIP archive (missing end-of-central-directory record)`);
  }

  const diskNumber = view.getUint16(eocdPos + 4, true);
  const cdStartDisk = view.getUint16(eocdPos + 6, true);
  const entriesOnDisk = view.getUint16(eocdPos + 8, true);
  const totalEntries = view.getUint16(eocdPos + 10, true);
  const cdSize = view.getUint32(eocdPos + 12, true);
  const cdOffset = view.getUint32(eocdPos + 16, true);

  if (diskNumber !== 0 || cdStartDisk !== 0 || entriesOnDisk !== totalEntries) {
    throw new Error(`${archiveName}: Multi-disk ZIP archives are not supported`);
  }
  if (totalEntries === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    throw new Error(`${archiveName}: ZIP64 archives are not supported`);
  }
  if (totalEntries > maxEntries) {
    throw new Error(`${archiveName}: ZIP archive has too many entries (${totalEntries} > ${maxEntries})`);
  }
  if (cdOffset + cdSize > eocdPos) {
    throw new Error(`${archiveName}: Invalid ZIP central directory bounds`);
  }

  const utf8Fatal = new TextDecoder('utf-8', { fatal: true });
  const latin1 = new TextDecoder('latin1');
  const cdEnd = cdOffset + cdSize;
  let cursor = cdOffset;
  const cdEntries = [];
  const localRanges = [];

  for (let i = 0; i < totalEntries; i += 1) {
    if (cursor + 46 > cdEnd) {
      throw new Error(`${archiveName}: Truncated ZIP central directory`);
    }
    if (view.getUint32(cursor, true) !== 0x02014b50) {
      throw new Error(`${archiveName}: Invalid ZIP central directory entry signature`);
    }

    const flags = view.getUint16(cursor + 8, true);
    const method = view.getUint16(cursor + 10, true);
    const expectedCrc = view.getUint32(cursor + 16, true);
    const compressedSize = view.getUint32(cursor + 20, true);
    const uncompressedSize = view.getUint32(cursor + 24, true);
    const nameLen = view.getUint16(cursor + 28, true);
    const extraLen = view.getUint16(cursor + 30, true);
    const commentLen = view.getUint16(cursor + 32, true);
    const externalAttr = view.getUint32(cursor + 38, true);
    const localHeaderOffset = view.getUint32(cursor + 42, true);

    const entryEnd = cursor + 46 + nameLen + extraLen + commentLen;
    if (entryEnd > cdEnd) {
      throw new Error(`${archiveName}: Truncated ZIP central directory entry`);
    }

    const nameSlice = bytes.subarray(cursor + 46, cursor + 46 + nameLen);
    let rawName;
    if (flags & 0x0800) {
      try {
        rawName = utf8Fatal.decode(nameSlice);
      } catch {
        throw new Error(`${archiveName}: ZIP entry filename is not valid UTF-8`);
      }
    } else {
      try {
        rawName = utf8Fatal.decode(nameSlice);
      } catch {
        rawName = latin1.decode(nameSlice);
      }
    }
    cursor = entryEnd;

    let normPath;
    try {
      normPath = validateImportZipEntryPath(rawName);
    } catch (err) {
      throw new Error(`${archiveName}: ${err.message}`);
    }

    if (isUnsafeZipUnixMode(externalAttr)) {
      throw new Error(`${archiveName}: ZIP archive contains unsupported symlink or special file: ${rawName}`);
    }
    if (compressedSize === 0xffffffff || uncompressedSize === 0xffffffff || localHeaderOffset === 0xffffffff) {
      throw new Error(`${archiveName}: ZIP64 entries are not supported (${normPath})`);
    }
    if (localHeaderOffset + 30 > cdOffset) {
      throw new Error(`${archiveName}: Invalid local file header offset for ${normPath}`);
    }
    if (view.getUint32(localHeaderOffset, true) !== 0x04034b50) {
      throw new Error(`${archiveName}: Invalid local file header signature for ${normPath}`);
    }
    const localNameLen = view.getUint16(localHeaderOffset + 26, true);
    const localExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + compressedSize;
    if (dataEnd > cdOffset) {
      throw new Error(`${archiveName}: ZIP entry data exceeds archive bounds for ${normPath}`);
    }
    if (localNameLen !== nameLen) {
      throw new Error(`${archiveName}: Local/central filename mismatch for ZIP entry "${normPath}"`);
    }
    for (let k = 0; k < nameLen; k += 1) {
      if (bytes[localHeaderOffset + 30 + k] !== nameSlice[k]) {
        throw new Error(`${archiveName}: Local/central filename mismatch for ZIP entry "${normPath}"`);
      }
    }

    localRanges.push({ start: localHeaderOffset, end: dataEnd, name: normPath });
    cdEntries.push({
      flags,
      method,
      expectedCrc,
      compressedSize,
      uncompressedSize,
      externalAttr,
      normPath,
      dataStart,
      dataEnd,
    });
  }

  localRanges.sort((a, b) => (a.start - b.start) || (a.end - b.end));
  for (let i = 1; i < localRanges.length; i += 1) {
    if (localRanges[i].start < localRanges[i - 1].end) {
      throw new Error(
        `${archiveName}: ZIP archive contains overlapping entries ("${localRanges[i - 1].name}" and "${localRanges[i].name}")`,
      );
    }
  }

  let totalUncompressed = 0;
  const seenPaths = new Set();
  const extracted = [];

  for (const entry of cdEntries) {
    const {
      flags,
      method,
      expectedCrc,
      compressedSize,
      uncompressedSize,
      externalAttr,
      normPath,
      dataStart,
      dataEnd,
    } = entry;

    const unixType = (externalAttr >>> 16) & 0o170000;
    if (normPath.endsWith('/') || unixType === 0o040000) continue;
    if (isIgnoredZipMetadata(normPath)) continue;

    const pathKey = normPath.toLowerCase();
    if (seenPaths.has(pathKey)) {
      throw new Error(`${archiveName}: Duplicate entry path in ZIP archive: "${normPath}"`);
    }
    seenPaths.add(pathKey);

    const lowerPath = normPath.toLowerCase();
    if (!lowerPath.endsWith('.json') && !lowerPath.endsWith('.md') && !lowerPath.endsWith('.markdown')) {
      continue;
    }

    if (flags & 0x0001) {
      throw new Error(`${archiveName}: Encrypted ZIP entries are not supported (${normPath})`);
    }
    if (method !== 0 && method !== 8) {
      throw new Error(`${archiveName}: Unsupported ZIP compression method (${method}) for ${normPath}`);
    }
    if (uncompressedSize > maxEntryBytes) {
      throw new Error(`${archiveName}: ZIP entry "${normPath}" exceeds maximum allowed size (${maxEntryBytes} bytes)`);
    }
    if (totalUncompressed + uncompressedSize > maxTotalBytes) {
      throw new Error(`${archiveName}: ZIP archive exceeds maximum total uncompressed size (${maxTotalBytes} bytes)`);
    }

    const compressedSlice = bytes.subarray(dataStart, dataEnd);
    let dataBytes;
    if (method === 0) {
      if (compressedSize !== uncompressedSize) {
        throw new Error(`${archiveName}: Corrupt STORE entry size mismatch for ${normPath}`);
      }
      dataBytes = compressedSlice;
    } else {
      const remaining = Math.min(maxEntryBytes, maxTotalBytes - totalUncompressed);
      dataBytes = await inflateRawBounded(compressedSlice, remaining, archiveName, normPath);
    }

    if (dataBytes.byteLength !== uncompressedSize) {
      throw new Error(`${archiveName}: Uncompressed size mismatch for ZIP entry "${normPath}"`);
    }
    if (crc32(dataBytes) !== expectedCrc) {
      throw new Error(`${archiveName}: CRC-32 checksum mismatch for ZIP entry "${normPath}"`);
    }

    totalUncompressed += dataBytes.byteLength;
    if (totalUncompressed > maxTotalBytes) {
      throw new Error(`${archiveName}: ZIP archive exceeds maximum total uncompressed size (${maxTotalBytes} bytes)`);
    }

    let text;
    try {
      text = utf8Fatal.decode(dataBytes);
    } catch {
      throw new Error(`${archiveName}: ZIP entry "${normPath}" is not valid UTF-8`);
    }
    extracted.push({ name: normPath, text });
  }

  if (!extracted.length) {
    throw new Error(`${archiveName}: No .json or .md preset files found in ZIP archive`);
  }
  return extracted;
}

export async function parsePresetInputs(inputs, { limits = {} } = {}) {
  const maxArchiveBytes = limits.maxArchiveBytes ?? MAX_ZIP_ARCHIVE_BYTES;
  const maxEntryBytes = limits.maxEntryBytes ?? MAX_ZIP_ENTRY_BYTES;
  const maxTotalBytes = limits.maxTotalBytes ?? MAX_ZIP_TOTAL_BYTES;
  const maxPresets = limits.maxPresets ?? limits.maxEntries ?? MAX_ZIP_ENTRIES;
  const utf8Fatal = new TextDecoder('utf-8', { fatal: true });
  const encoder = new TextEncoder();
  const records = [];
  const seen = new Map();
  let batchBytes = 0;

  for (const input of inputs) {
    const filename = input.name || 'file';
    const lower = filename.toLowerCase();
    let isZip = lower.endsWith('.zip');
    let bytes = null;
    let text = null;

    if (typeof input.text === 'string') {
      text = input.text;
    } else if (
      input.bytes instanceof Uint8Array
      || ArrayBuffer.isView(input.bytes)
      || input.bytes instanceof ArrayBuffer
    ) {
      bytes = input.bytes instanceof Uint8Array
        ? input.bytes
        : ArrayBuffer.isView(input.bytes)
          ? new Uint8Array(input.bytes.buffer, input.bytes.byteOffset, input.bytes.byteLength)
          : new Uint8Array(input.bytes);
      if (!isZip) isZip = isZipMagic(bytes);
    } else if (typeof input.arrayBuffer === 'function') {
      const fileSize = typeof input.size === 'number' ? input.size : null;
      if (!isZip && typeof input.slice === 'function') {
        const head = new Uint8Array(await input.slice(0, 4).arrayBuffer());
        isZip = isZipMagic(head);
      }
      const cap = isZip ? maxArchiveBytes : maxEntryBytes;
      if (fileSize !== null && fileSize > cap) {
        throw new Error(`${filename}: File exceeds maximum allowed size (${cap} bytes)`);
      }
      bytes = new Uint8Array(await input.arrayBuffer());
      if (!isZip) isZip = isZipMagic(bytes);
    } else {
      throw new Error(`${filename}: Unsupported import input`);
    }

    if (isZip) {
      if (!bytes) throw new Error(`${filename}: ZIP import requires binary data`);
      const remainingTotal = Math.max(0, maxTotalBytes - batchBytes);
      const entries = await extractZipPresetFiles(bytes, {
        archiveName: filename,
        limits: { ...limits, maxTotalBytes: remainingTotal },
      });
      for (const entry of entries) {
        batchBytes += encoder.encode(entry.text).byteLength;
        if (batchBytes > maxTotalBytes) {
          throw new Error(`Import batch exceeds maximum total size (${maxTotalBytes} bytes)`);
        }
        if (records.length + 1 > maxPresets) {
          throw new Error(`Import batch exceeds maximum preset count (${maxPresets})`);
        }
        const label = `${filename}:${entry.name}`;
        let rec;
        try {
          rec = parseSinglePresetText(entry.text, entry.name);
        } catch (err) {
          throw new Error(`${label}: ${err.message}`);
        }
        if (seen.has(rec.name)) {
          throw new Error(
            `Duplicate preset name "${rec.name}" in selected files (${seen.get(rec.name)} and ${label})`,
          );
        }
        seen.set(rec.name, label);
        records.push(rec);
      }
    } else {
      const byteLen = bytes ? bytes.byteLength : encoder.encode(text).byteLength;
      if (byteLen > maxEntryBytes) {
        throw new Error(`${filename}: File exceeds maximum allowed size (${maxEntryBytes} bytes)`);
      }
      batchBytes += byteLen;
      if (batchBytes > maxTotalBytes) {
        throw new Error(`Import batch exceeds maximum total size (${maxTotalBytes} bytes)`);
      }
      if (records.length + 1 > maxPresets) {
        throw new Error(`Import batch exceeds maximum preset count (${maxPresets})`);
      }
      if (text === null) {
        try {
          text = utf8Fatal.decode(bytes);
        } catch {
          throw new Error(`${filename}: File is not valid UTF-8`);
        }
      }
      let rec;
      try {
        rec = parseSinglePresetText(text, filename);
      } catch (err) {
        throw new Error(`${filename}: ${err.message}`);
      }
      if (seen.has(rec.name)) {
        throw new Error(
          `Duplicate preset name "${rec.name}" in selected files (${seen.get(rec.name)} and ${filename})`,
        );
      }
      seen.set(rec.name, filename);
      records.push(rec);
    }
  }

  if (!records.length) {
    throw new Error('No presets found in selected file(s)');
  }
  return records;
}
