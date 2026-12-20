// Pure DOM-free preset stack, provenance, drift, media-merge, and role-filter
// helpers extracted from frontend/js/preset-bar.js so they run cleanly in
// Node tests without a browser environment.

import { PARAM_META, withoutInapplicable } from './settings.js';
import { paramValuesEqual, derivePresetKind } from './preset-io.js';

export const ROLE_CONFIG = Object.freeze({
  base: Object.freeze({
    title: 'Choose Base',
    matches: (k) => k === 'base' || k === 'recipe' || k === 'bundle',
    autoClose: true,
    empty: 'No base, recipe, or bundle presets match this filter.',
  }),
  addon: Object.freeze({
    title: 'Add-ons',
    matches: (k) => k === 'addon',
    autoClose: false,
    empty: 'No add-on presets match this filter.',
  }),
  media: Object.freeze({
    title: 'Reference Media',
    matches: (k) => k === 'media',
    autoClose: false,
    empty: 'No media presets match this filter.',
  }),
  sampler: Object.freeze({
    title: 'Stack Knobs',
    matches: (k) => k === 'sampler',
    autoClose: false,
    empty: 'No knob presets match this filter.',
  }),
});

export const presetPrompt = (p) => p?.system_prompt || null;
export const presetMedia = (p) => (Array.isArray(p?.system_media) && p.system_media.length ? p.system_media : []);

export function mediaBlockKey(b) {
  return b?.source?.media_id
    || b?.source?.url
    || (b?.source?.data ? `b64:${b.source.data.slice(0, 32)}:${b.source.data.length}` : '');
}

export function mediaSig(blocks) {
  return JSON.stringify((blocks ?? []).map(mediaBlockKey));
}

export function mergePreservingCustomMedia(nextResolved, currentMedia = [], lastPresetMediaKeys = new Set()) {
  const knownKeys = lastPresetMediaKeys instanceof Set
    ? lastPresetMediaKeys
    : new Set(lastPresetMediaKeys ?? []);
  const customBlocks = (currentMedia ?? []).filter((b) => {
    const k = mediaBlockKey(b);
    return k && !knownKeys.has(k);
  });
  const seen = new Set();
  const merged = [];
  for (const b of [...customBlocks, ...(nextResolved ?? [])]) {
    const k = mediaBlockKey(b);
    if (k && seen.has(k)) continue;
    if (k) seen.add(k);
    merged.push(b);
  }
  return merged;
}

export function presetFingerprint(p) {
  return [p.id, p.name, p.description ?? null, p.updated_at, p.kind, p.namespace, p.composition, p.tags];
}

export function computeSamplerDrift(targetParams, bagSnap = {}, modelRow = null) {
  const now = bagSnap ?? {};
  const saved = modelRow ? withoutInapplicable(targetParams, modelRow) : (targetParams ?? {});
  return Object.keys(PARAM_META).filter((k) => !paramValuesEqual(now[k] ?? null, saved[k] ?? null));
}

export function computeDriftParts({
  checkPrompt = true,
  expectedPrompt = null,
  curPrompt = null,
  checkMedia = true,
  expectedMedia = [],
  curMedia = [],
  checkParams = true,
  expectedParams = {},
  bagSnap = {},
  modelRow = null,
}) {
  const fields = checkParams ? computeSamplerDrift(expectedParams, bagSnap, modelRow) : [];
  return {
    prompt: Boolean(checkPrompt && expectedPrompt && expectedPrompt !== (curPrompt ?? null)),
    media: Boolean(checkMedia && expectedMedia.length && mediaSig(expectedMedia) !== mediaSig(curMedia)),
    fields: fields.map((k) => PARAM_META[k].label.toLowerCase()),
  };
}

export function computeProvenance({
  stackList = [],
  curPrompt = null,
  curMedia = [],
  bagSnap = {},
  modelRow = null,
}) {
  const list = Array.isArray(stackList) ? stackList.filter(Boolean) : [];
  if (!list.length) return null;
  if (list.length === 1) {
    const preset = list[0];
    const kind = derivePresetKind(preset);
    if (kind === 'recipe') {
      return {
        id: preset.id,
        ids: [preset.id],
        name: preset.name,
        stack: list,
        carriesPrompt: true,
        prompt: false,
        media: false,
        fields: [],
        modified: false,
        composed: true,
      };
    }
    const { prompt, media, fields } = computeDriftParts({
      expectedPrompt: presetPrompt(preset),
      curPrompt,
      expectedMedia: presetMedia(preset),
      curMedia,
      expectedParams: preset.params,
      bagSnap,
      modelRow,
    });
    return {
      id: preset.id,
      ids: [preset.id],
      name: preset.name,
      stack: list,
      carriesPrompt: Boolean(presetPrompt(preset) || presetMedia(preset).length),
      prompt,
      media,
      fields,
      modified: prompt || media || fields.length > 0,
      composed: false,
    };
  }
  const primary = list.find((p) => {
    const k = derivePresetKind(p);
    return k !== 'sampler' && k !== 'media';
  }) ?? list[0];
  const addons = list.filter((p) => derivePresetKind(p) === 'addon');
  const summaryName = addons.length
    ? `${primary.name} + ${addons.length} ${addons.length === 1 ? 'add-on' : 'add-ons'}`
    : `${primary.name} + ${list.length - 1}`;
  return {
    id: primary.id,
    ids: list.map((p) => p.id),
    name: summaryName,
    stack: list,
    carriesPrompt: list.some((p) => Boolean(presetPrompt(p) || presetMedia(p).length || derivePresetKind(p) === 'recipe')),
    prompt: false,
    media: false,
    fields: [],
    modified: false,
    composed: true,
  };
}

export function wouldReplacePromptForPreset({ preset, curPrompt = null }) {
  const kind = derivePresetKind(preset);
  if (kind === 'addon' || kind === 'media' || kind === 'sampler') return false;
  const incoming = presetPrompt(preset);
  if (kind === 'recipe') return Boolean(curPrompt);
  return Boolean(incoming && curPrompt && incoming !== curPrompt);
}

export function computePromptState({ curPrompt = null, prov = null, stackList = null }) {
  const prompt = curPrompt ?? null;
  const list = Array.isArray(stackList) ? stackList : (Array.isArray(prov?.stack) ? prov.stack : []);
  if (list.length > 1) {
    const promptItems = list.filter((p) => derivePresetKind(p) !== 'sampler');
    return {
      prompt,
      presetName: promptItems.length ? promptItems.map((p) => p.name).join(' + ') : null,
      modified: false,
    };
  }
  const preset = list[0] ?? null;
  const source = presetPrompt(preset);
  return {
    prompt,
    presetName: (source || derivePresetKind(preset) === 'recipe') ? preset.name : null,
    modified: Boolean(source && prompt !== source),
  };
}

export function isResetPreset(preset) {
  return Boolean(
    Array.isArray(preset?.tags)
    && preset.tags.includes('reset')
    && Object.keys(preset?.params ?? {}).length === 0,
  );
}

export function filterPresetsForRole(presets, { role = 'base', namespace = '__all__', query = '' } = {}) {
  const cfg = ROLE_CONFIG[role] ?? ROLE_CONFIG.base;
  const q = String(query ?? '').trim().toLowerCase();
  return (presets ?? []).filter((p) => {
    if (!cfg.matches(derivePresetKind(p))) return false;
    if (namespace === '__personal__' && p.namespace != null) return false;
    if (namespace !== '__all__' && namespace !== '__personal__' && p.namespace !== namespace) return false;
    if (q) {
      const hay = `${p.name} ${p.description ?? ''} ${p.external_key ?? ''} ${(p.tags ?? []).join(' ')} ${p.system_prompt ?? ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}
