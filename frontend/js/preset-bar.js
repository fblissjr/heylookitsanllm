// Shared composable preset section -- the drawer section for any applet whose
// document carries a system prompt + sampler params (Chat, Loom).
//
// Inherits the backend /v1/presets contract directly (v2.0.433):
//   - Server-derived `kind` ('base' | 'addon' | 'media' | 'sampler' | 'bundle' | 'recipe')
//     and `namespace` (external_key prefix before ':', null = personal) drive
//     filtering and role actions without client-side name regexes.
//   - Composition runs through POST /v1/presets/resolve (inline_media: false)
//     so Chat, Loom, CLI, and external clients share one server compiler.
//   - A document's bag stays a copy (never a live link), stamped with its
//     ordered `applied_preset_ids` provenance stack.
//   - Decoupled edits: applying/toggling a prompt-only `base` or `addon` leaves
//     existing samplers alone; applying a `sampler` profile leaves the prompt
//     and active add-ons alone.
//   - Safe Save: "Save as a new preset" is always first; multi-preset stacks
//     offer "Save stack as recipe" (`composition`) and never ambiguous Overwrite;
//     single-preset modified docs offer armed "Overwrite X" below create.

import { createEl, armedConfirm, debounce } from './utils.js';
import { openModalDialog } from '../core/ui/dialog.js';
import { api } from './api.js';
import { readFact } from './engine.js';
import { createSettingsBag, withoutInapplicable, PARAM_META, derivePresetDraftingPill } from './settings.js';
import { paramValuesEqual, PRESET_KIND_LABELS, derivePresetKind } from './preset-io.js';
import * as drawer from '../core/drawer.js';
import { isFinePointer } from '../core/shell.js';

const KIND_LABELS = PRESET_KIND_LABELS;
const presetKind = derivePresetKind;
let pickerInstanceSeq = 0;

const ROLE_CONFIG = Object.freeze({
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

export function createPresetBar(ctx, {
  getPrompt, setPrompt, getMedia, setMedia, onStatus, docId, onIndicator,
  getStamp, setStamp, getStack, setStack,
  model = () => null, noun = 'document', bag = createSettingsBag(),
}) {
  const pickerTitleId = `preset-picker-title-${++pickerInstanceSeq}`;
  let presets = [];
  let modBadgeEl = null;
  let stackEl = null;
  let drawerStatusEl = null;
  let drawerStatus = { text: '', isError: false };
  let syncUpdate = null;
  let pickerState = { role: 'base', query: '', namespace: '__all__' };
  let pickerDialog = null;
  let pickerTitleEl = null;
  let pickerNewBtn = null;
  let pickerSearchEl = null;
  let pickerNsEl = null;
  let pickerListEl = null;
  let resolving = false;
  let savingNew = false;
  let lastResolvedDocId = null;
  let lastResolvedPrompt = null;
  let lastPresetMediaKeys = new Set();

  ctx.onSuspend?.(() => {
    if (pickerDialog?.open) pickerDialog.close();
  });
  ctx.onTeardown(() => {
    if (pickerDialog?.open) pickerDialog.close();
    pickerDialog?.remove();
    pickerDialog = null;
    pickerTitleEl = null;
    pickerNewBtn = null;
    pickerSearchEl = null;
    pickerNsEl = null;
    pickerListEl = null;
  });

  const readStackIds = () => {
    if (getStack) {
      const ids = getStack();
      return Array.isArray(ids) ? ids.filter(Boolean) : [];
    }
    const single = getStamp?.() ?? null;
    return single ? [single] : [];
  };

  const writeStackIds = (ids) => {
    const clean = Array.isArray(ids) ? ids.filter(Boolean) : [];
    if (setStack) {
      setStack(clean);
    } else {
      setStamp?.(clean[0] ?? null);
    }
  };

  function reportStatus(text, isError = false) {
    drawerStatus = { text: text || '', isError: Boolean(isError) };
    if (drawerStatusEl) {
      drawerStatusEl.textContent = drawerStatus.text;
      drawerStatusEl.classList.toggle('preset-status--error', drawerStatus.isError);
      drawerStatusEl.hidden = !drawerStatus.text;
    }
    onStatus(text, isError);
  }

  const fingerprint = () => JSON.stringify(presets.map((p) => [
    p.id, p.name, p.description ?? null, p.updated_at, p.kind, p.namespace, p.composition, p.tags,
  ]));

  const byId = () => new Map(presets.map((p) => [p.id, p]));
  const stampedStack = () => {
    const map = byId();
    return readStackIds().map((id) => map.get(id)).filter(Boolean);
  };
  const stamped = () => {
    const list = stampedStack();
    return list.length === 1 ? list[0] : null;
  };

  const presetPrompt = (p) => p?.system_prompt || null;
  const presetMedia = (p) => (Array.isArray(p?.system_media) && p.system_media.length ? p.system_media : []);
  const mediaBlockKey = (b) => (
    b?.source?.media_id || b?.source?.url || (b?.source?.data ? `b64:${b.source.data.slice(0, 32)}:${b.source.data.length}` : '')
  );
  const mediaSig = (blocks) => JSON.stringify((blocks ?? []).map(mediaBlockKey));
  const promptHasManualEdits = () => (
    lastResolvedDocId === (docId?.() ?? null)
    && lastResolvedPrompt !== null
    && (getPrompt() ?? null) !== lastResolvedPrompt
  );
  const mergePreservingCustomMedia = (resolvedBlocks) => {
    const curMedia = getMedia ? (getMedia() ?? []) : [];
    const customBlocks = curMedia.filter((b) => {
      const k = mediaBlockKey(b);
      return k && !lastPresetMediaKeys.has(k);
    });
    const seen = new Set();
    const merged = [];
    for (const b of [...customBlocks, ...(resolvedBlocks ?? [])]) {
      const k = mediaBlockKey(b);
      if (k && seen.has(k)) continue;
      if (k) seen.add(k);
      merged.push(b);
    }
    return merged;
  };

  const presetForNewDoc = () => (docId?.() ? (stamped() ?? null) : null);

  async function load({ force = false } = {}) {
    if (ctx.server?.getPresets) {
      const rows = await ctx.server.getPresets({ force, signal: ctx.signal });
      presets = [...(rows ?? [])];
      return;
    }
    const res = await api.listPresets({ signal: ctx.signal });
    presets = res.presets ?? [];
  }

  async function refresh({ force = false } = {}) {
    const before = fingerprint();
    try {
      await load({ force });
    } catch (err) {
      if (ctx.alive) reportStatus(`Could not load presets: ${err.message}`, true);
    }
    return fingerprint() !== before;
  }

  function onDrawerOpen() {
    // Explicit user open: force-refresh so presets created via CLI, API, or
    // another tab within the 5 s cache TTL appear immediately.
    refresh({ force: true }).then((changed) => {
      if (!ctx.alive || !changed) return;
      drawer.requestRebuild();
      updateProvenance();
      if (pickerDialog?.open) renderRolePickerList();
    });
  }

  function samplerDrift(preset) {
    const now = bag.snapshot();
    const saved = withoutInapplicable(preset.params, model());
    return Object.keys(PARAM_META).filter((k) => !paramValuesEqual(now[k] ?? null, saved[k] ?? null));
  }

  function driftParts(preset) {
    const incoming = presetPrompt(preset);
    const incomingMedia = presetMedia(preset);
    const curMedia = getMedia ? (getMedia() ?? []) : [];
    const fields = samplerDrift(preset);
    return {
      prompt: Boolean(incoming && incoming !== (getPrompt() ?? null)),
      media: Boolean(incomingMedia.length && mediaSig(incomingMedia) !== mediaSig(curMedia)),
      fields: fields.map((k) => PARAM_META[k].label.toLowerCase()),
    };
  }

  function provenance() {
    const list = stampedStack();
    if (!list.length) return null;
    if (list.length === 1) {
      const preset = list[0];
      const kind = presetKind(preset);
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
      const { prompt, media, fields } = driftParts(preset);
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
      const k = presetKind(p);
      return k !== 'sampler' && k !== 'media';
    }) ?? list[0];
    const addons = list.filter((p) => presetKind(p) === 'addon');
    const summaryName = addons.length
      ? `${primary.name} + ${addons.length} ${addons.length === 1 ? 'add-on' : 'add-ons'}`
      : `${primary.name} + ${list.length - 1}`;
    return {
      id: primary.id,
      ids: list.map((p) => p.id),
      name: summaryName,
      stack: list,
      carriesPrompt: list.some((p) => Boolean(presetPrompt(p) || presetMedia(p).length || presetKind(p) === 'recipe')),
      prompt: false,
      media: false,
      fields: [],
      modified: false,
      composed: true,
    };
  }

  function wouldReplacePrompt(preset) {
    const kind = presetKind(preset);
    if (kind === 'addon' || kind === 'media' || kind === 'sampler') return false;
    const incoming = presetPrompt(preset);
    const prompt = getPrompt();
    if (kind === 'recipe') return Boolean(prompt);
    return Boolean(incoming && prompt && incoming !== prompt);
  }

  function indicatorInfo() {
    if (!docId?.()) return null;
    const p = provenance();
    return p ? { name: p.name, edited: p.modified } : null;
  }

  function promptState() {
    const prompt = getPrompt() ?? null;
    const list = stampedStack();
    if (list.length > 1) {
      const promptItems = list.filter((p) => presetKind(p) !== 'sampler');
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
      presetName: (source || presetKind(preset) === 'recipe') ? preset.name : null,
      modified: Boolean(source && prompt !== source),
    };
  }

  function syncIndicator() {
    onIndicator?.(indicatorInfo());
  }

  function paintModifiedBadge(el) {
    if (!el) return;
    const p = provenance();
    const modified = Boolean(p && !p.composed && p.modified);
    el.hidden = !modified;
    el.textContent = modified ? 'modified' : '';
  }

  function updateProvenance() {
    syncIndicator();
    paintModifiedBadge(modBadgeEl);
    syncUpdate?.();
  }

  ctx.onTeardown(bag.onChange(ctx.guard(() => {
    if (modBadgeEl && !modBadgeEl.isConnected) { modBadgeEl = null; stackEl = null; syncUpdate = null; }
    updateProvenance();
  })));

  // Resolve and apply an ordered preset ID stack through POST /v1/presets/resolve
  // so prompt composition, media merging, override tracing, and capability
  // filtering share one server compiler (even when no model is selected yet).
  async function applyStack(nextIds, {
    baseSystem = null,
    applyPrompt = true,
    applyMedia = undefined,
    applyParams = true,
    forceApplyParams = false,
    replaceMedia = false,
    preserveCustomMedia = false,
    preserveManualPrompt = false,
    resolveIds = null,
    statusNote = '',
  } = {}) {
    if (resolving) return;
    const startDocId = docId?.() ?? null;
    const doApplyMedia = applyMedia ?? applyPrompt;
    const cleanIds = nextIds.filter(Boolean);
    const map = byId();
    const chosen = cleanIds.map((id) => map.get(id)).filter(Boolean);
    if (!chosen.length) {
      writeStackIds([]);
      if (applyParams && forceApplyParams) bag.apply({});
      if (doApplyMedia && replaceMedia && setMedia) {
        setMedia(preserveCustomMedia ? mergePreservingCustomMedia([]) : []);
        lastPresetMediaKeys = new Set();
      }
      lastResolvedDocId = startDocId;
      lastResolvedPrompt = null;
      reportStatus(statusNote || 'Preset stack cleared.');
      drawer.requestRebuild({ force: true });
      syncIndicator();
      if (pickerDialog?.open) renderRolePickerList();
      return;
    }

    const effectiveResolveIds = (resolveIds ?? cleanIds).filter(Boolean);
    const resolvePresets = effectiveResolveIds.map((id) => map.get(id)).filter(Boolean);
    const activeModel = model();
    const activeModelId = activeModel?.id ?? null;
    const anyCarriesParams = resolvePresets.some((p) => (
      presetKind(p) === 'sampler'
      || presetKind(p) === 'bundle'
      || presetKind(p) === 'recipe'
      || Object.keys(p.params ?? {}).length > 0
    ));
    const anyCarriesText = resolvePresets.some((p) => (
      Boolean(presetPrompt(p) || presetKind(p) === 'recipe')
    ));
    const anyCarriesMedia = resolvePresets.some((p) => (
      Boolean(presetMedia(p).length || presetKind(p) === 'recipe')
    ));

    resolving = true;
    let res;
    try {
      res = await api.resolvePresets({
        presets: effectiveResolveIds,
        ...(activeModelId ? { model: activeModelId } : {}),
        ...(baseSystem ? { system: baseSystem } : {}),
        inline_media: false,
      }, { signal: ctx.signal });
    } catch (err) {
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return;
      reportStatus(`Preset resolve failed: ${err.message}`, true);
      return;
    } finally {
      resolving = false;
    }
    try {
      if (!ctx.alive || (docId?.() ?? null) !== startDocId || (model()?.id ?? null) !== activeModelId) {
        return;
      }

      let keptManualNote = '';
      if (applyPrompt && anyCarriesText && res.resolved_system_prompt !== null && res.resolved_system_prompt !== undefined) {
        if (preserveManualPrompt && promptHasManualEdits()) {
          keptManualNote = ' System prompt has manual edits (kept).';
        } else {
          setPrompt(res.resolved_system_prompt);
          lastResolvedDocId = startDocId;
          lastResolvedPrompt = res.resolved_system_prompt;
        }
      }
      if (doApplyMedia && setMedia && Array.isArray(res.resolved_system_media)) {
        if (replaceMedia || (anyCarriesMedia && res.resolved_system_media.length)) {
          const nextMedia = preserveCustomMedia
            ? mergePreservingCustomMedia(res.resolved_system_media)
            : res.resolved_system_media;
          setMedia(nextMedia);
          lastPresetMediaKeys = new Set(res.resolved_system_media.map(mediaBlockKey).filter(Boolean));
        }
      }
      if (applyParams && (forceApplyParams || anyCarriesParams)) {
        bag.apply(res.resolved_params ?? {});
      }
      const leadingId = res.system_segments?.[0]?.preset_id ?? null;
      const fullRow = activeModelId ? (ctx?.server?.modelsById?.get(activeModelId) ?? null) : null;
      const isMlxModel = fullRow?.engine?.runtime?.value === 'mlx'
        || (fullRow?.provider ?? activeModel?.provider) === 'mlx';
      const reuseMode = readFact(fullRow?.engine?.cache?.reuse_mode)
        ?? readFact(activeModel?.engine?.cache?.reuse_mode);
      const canCache = reuseMode !== 'uncached';
      const trimmable = reuseMode !== 'cow_prefix_recurrent' && reuseMode !== 'uncached';
      const canPreload = isMlxModel && canCache && ((res.system_segments?.length ?? 0) <= 1 || trimmable);
      if (activeModelId && canPreload && applyPrompt && leadingId) {
        api.loadPresetSnapshot(leadingId, { model_id: activeModelId }).catch(() => {});
      }
      writeStackIds(cleanIds);

      const nameOf = (id) => (id === 'caller' ? 'caller' : (map.get(id)?.name ?? id));
      const dropped = (res.dropped ?? []).map((d) => `${d.key} (${d.reason})`);
      const dropMsg = dropped.length && activeModelId ? ` Dropped for ${activeModelId}: ${dropped.join(', ')}.` : '';
      const shadowItems = (res.shadowed ?? []).map((sh) => {
        const winner = sh.by_preset_name ?? nameOf(sh.by_preset_id);
        return sh.channel === 'params' && sh.key
          ? `${sh.key} overridden by ${winner}`
          : `${nameOf(sh.preset_id)} replaced by ${winner}`;
      });
      const shadowMsg = shadowItems.length ? ` Overrides: ${shadowItems.join('; ')}.` : '';
      const baseMsg = statusNote || (chosen.length === 1
        ? ((anyCarriesText || anyCarriesMedia)
          ? `Preset "${chosen[0].name}" applied.`
          : `Preset "${chosen[0].name}" applied. System prompt unchanged.`)
        : `Composed ${chosen.map((p) => `"${p.name}"`).join(' + ')}.`);
      reportStatus(`${baseMsg}${keptManualNote}${shadowMsg}${dropMsg}`);
      drawer.requestRebuild({ force: true });
      syncIndicator();
      if (pickerDialog?.open) renderRolePickerList();
    } catch (err) {
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return;
      reportStatus(`Preset resolve failed: ${err.message}`, true);
    }
  }

  const isResetPreset = (p) => (
    Array.isArray(p?.tags)
    && p.tags.includes('reset')
    && Object.keys(p?.params ?? {}).length === 0
  );

  function applyResetSampler(preset) {
    const map = byId();
    const nonSamplerIds = readStackIds().filter((id) => presetKind(map.get(id)) !== 'sampler');
    bag.apply({});
    writeStackIds([...nonSamplerIds, preset.id]);
    reportStatus(`Reset knobs via "${preset.name}" (prompt unchanged).`);
    drawer.requestRebuild({ force: true });
    syncIndicator();
    if (pickerDialog?.open) renderRolePickerList();
  }

  function applyQuickPreset(preset) {
    if (!preset) return;
    if (isResetPreset(preset)) {
      applyResetSampler(preset);
      return;
    }
    if (presetKind(preset) === 'sampler') {
      const map = byId();
      const nonSamplerIds = readStackIds().filter((id) => presetKind(map.get(id)) !== 'sampler');
      return applyStack([...nonSamplerIds, preset.id], {
        applyPrompt: false,
        applyMedia: false,
        applyParams: true,
        forceApplyParams: true,
        replaceMedia: false,
        statusNote: `Applied knobs "${preset.name}" (prompt unchanged).`,
      });
    }
    return activatePreset(preset);
  }

  // Channel-driven preset action based on server-derived `kind`.
  function activatePreset(preset) {
    const kind = presetKind(preset);
    const curIds = readStackIds();
    const map = byId();
    const curPresets = curIds.map((id) => map.get(id)).filter(Boolean);

    if (kind === 'addon') {
      if (curIds.includes(preset.id)) {
        const nextIds = curIds.filter((id) => id !== preset.id);
        return applyStack(nextIds, {
          applyPrompt: true,
          applyMedia: presetMedia(preset).length > 0,
          applyParams: Object.keys(preset.params ?? {}).length > 0,
          forceApplyParams: Object.keys(preset.params ?? {}).length > 0,
          replaceMedia: presetMedia(preset).length > 0,
          preserveCustomMedia: true,
          preserveManualPrompt: true,
          statusNote: `Removed add-on "${preset.name}".`,
        });
      }
      // If no replacing base/bundle/recipe is in the stack, resolve just this
      // add-on onto the existing custom prompt so earlier custom text is never lost,
      // while keeping active media/sampler chips in the resolve list if this add-on
      // touches params or media.
      const hasReplacingBase = curPresets.some((p) => (
        presetKind(p) === 'recipe'
        || (Boolean(presetPrompt(p)) && (p.prompt_mode || 'replace') === 'replace')
      ));
      const baseSystem = !hasReplacingBase ? (getPrompt() || null) : null;
      const nonTextIds = !hasReplacingBase
        ? curIds.filter((id) => {
          const k = presetKind(map.get(id));
          return k === 'media' || k === 'sampler';
        })
        : [];
      return applyStack([...curIds, preset.id], {
        baseSystem,
        resolveIds: !hasReplacingBase ? [...nonTextIds, preset.id] : null,
        applyPrompt: true,
        applyMedia: presetMedia(preset).length > 0,
        applyParams: Object.keys(preset.params ?? {}).length > 0,
        replaceMedia: false,
        preserveCustomMedia: true,
        statusNote: `Layered add-on "${preset.name}".`,
      });
    }

    if (kind === 'media') {
      if (curIds.includes(preset.id)) {
        const nextIds = curIds.filter((id) => id !== preset.id);
        return applyStack(nextIds, {
          applyPrompt: false,
          applyMedia: true,
          applyParams: false,
          replaceMedia: true,
          preserveCustomMedia: true,
          statusNote: `Removed media "${preset.name}".`,
        });
      }
      return applyStack([...curIds, preset.id], {
        applyPrompt: false,
        applyMedia: true,
        applyParams: false,
        replaceMedia: true,
        preserveCustomMedia: true,
        statusNote: `Added media "${preset.name}" (prompt unchanged).`,
      });
    }

    if (kind === 'sampler') {
      if (curIds.includes(preset.id)) {
        const nextIds = curIds.filter((id) => id !== preset.id);
        return applyStack(nextIds, {
          applyPrompt: false,
          applyMedia: false,
          applyParams: true,
          forceApplyParams: true,
          replaceMedia: false,
          statusNote: `Removed knobs "${preset.name}".`,
        });
      }
      if (isResetPreset(preset)) {
        applyResetSampler(preset);
        return;
      }
      return applyStack([...curIds, preset.id], {
        applyPrompt: false,
        applyMedia: false,
        applyParams: true,
        forceApplyParams: true,
        replaceMedia: false,
        statusNote: `Stacked knobs "${preset.name}" (prompt unchanged).`,
      });
    }

    if (kind === 'recipe') {
      return applyStack([preset.id], {
        applyPrompt: true,
        applyMedia: true,
        applyParams: true,
        forceApplyParams: true,
        replaceMedia: true,
        statusNote: `Applied recipe "${preset.name}".`,
      });
    }

    // `base` or `bundle`: replace existing base/bundle/recipe at the front while
    // preserving active `addon`, `media`, and (for `base`) `sampler` layers.
    const keptLayers = curIds.filter((id) => {
      const k = presetKind(map.get(id));
      return k === 'addon' || k === 'media' || (k === 'sampler' && kind === 'base');
    });
    const nextIds = [preset.id, ...keptLayers];
    const shouldApplyParams = kind === 'bundle' || keptLayers.some((id) => presetKind(map.get(id)) === 'sampler');
    return applyStack(nextIds, {
      applyPrompt: true,
      applyMedia: true,
      applyParams: shouldApplyParams,
      forceApplyParams: kind === 'bundle',
      replaceMedia: true,
      preserveCustomMedia: true,
    });
  }

  function removeFromStack(presetId) {
    const map = byId();
    const removed = map.get(presetId);
    const removedKind = presetKind(removed);
    const removedHadMedia = Boolean(presetMedia(removed).length || removedKind === 'media' || removedKind === 'recipe');
    const removedHadParams = removedKind === 'sampler' || removedKind === 'bundle' || removedKind === 'recipe'
      || Object.keys(removed?.params ?? {}).length > 0;
    const nextIds = readStackIds().filter((id) => id !== presetId);
    if (!nextIds.length) {
      writeStackIds([]);
      if (removedHadParams) bag.apply({});
      if (removedHadMedia && setMedia) {
        setMedia(mergePreservingCustomMedia([]));
        lastPresetMediaKeys = new Set();
      }
      reportStatus(removed ? `Removed "${removed.name}" from stack.` : 'Cleared preset stack.');
      drawer.requestRebuild({ force: true });
      syncIndicator();
      if (pickerDialog?.open) renderRolePickerList();
      return;
    }
    applyStack(nextIds, {
      applyPrompt: removedKind !== 'sampler' && removedKind !== 'media',
      applyMedia: removedHadMedia,
      applyParams: removedHadParams,
      forceApplyParams: removedHadParams,
      replaceMedia: removedHadMedia,
      preserveCustomMedia: true,
      preserveManualPrompt: true,
      statusNote: removed ? `Removed "${removed.name}" from stack.` : undefined,
    });
  }

  const nameTakenNote = (name) =>
    `A preset named "${name}" already exists. Pick another name, or edit that one on the Presets page.`;

  async function saveAsNew(name, { asRecipe = false, role = 'full' } = {}) {
    if (savingNew) return false;
    name = name.trim();
    if (!name) return false;
    const startDocId = docId?.() ?? null;
    savingNew = true;
    try {
      await refresh({ force: true });
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return false;
      if (presets.some((p) => p.name === name)) {
        reportStatus(nameTakenNote(name), true);
        return false;
      }
      let payload;
      if (asRecipe) {
        const list = stampedStack();
        const refs = list.map((p) => p.external_key || p.id);
        if (!refs.length) {
          reportStatus('Cannot save recipe: the stacked presets no longer exist.', true);
          return false;
        }
        payload = {
          name,
          system_prompt: null,
          params: {},
          composition: refs,
        };
      } else if (role === 'base' || role === 'addon_append' || role === 'addon_prepend') {
        const prompt = getPrompt();
        const media = getMedia ? (getMedia() ?? []) : [];
        if (!prompt) {
          reportStatus(
            media.length
              ? 'Add a system prompt first (or choose "Media only" to save reference images).'
              : (role === 'base'
                ? 'Cannot save base preset: add a system prompt first.'
                : 'Cannot save add-on preset: add a system prompt first.'),
            true,
          );
          return false;
        }
        payload = {
          name,
          prompt_mode: role === 'addon_prepend' ? 'prepend' : (role === 'addon_append' ? 'append' : 'replace'),
          system_prompt: prompt,
          system_media: media,
          params: {},
        };
      } else if (role === 'media') {
        const media = getMedia ? (getMedia() ?? []) : [];
        if (!media.length) {
          reportStatus('Cannot save media preset: attach at least one system image first.', true);
          return false;
        }
        payload = {
          name,
          prompt_mode: 'replace',
          system_prompt: null,
          system_media: media,
          params: {},
        };
      } else if (role === 'sampler') {
        const params = bag.samplerParams(model());
        if (!Object.keys(params).length) {
          reportStatus('Cannot save knobs preset: set at least one sampler override first.', true);
          return false;
        }
        payload = {
          name,
          prompt_mode: 'replace',
          system_prompt: null,
          system_media: [],
          params,
        };
      } else {
        payload = {
          name,
          system_prompt: getPrompt(),
          ...(getMedia ? { system_media: getMedia() ?? [] } : {}),
          params: bag.samplerParams(model()),
        };
      }
      const saved = await api.createPreset(payload);
      if (!ctx.alive) return false;
      presets.unshift(saved);
      ctx.server?.applyPresets?.(presets);
      if ((docId?.() ?? null) === startDocId) {
        // Only replace the document's active stack on full/recipe saves; partial-role
        // saves (Base/Add-on/Media/Knobs) leave the user's current stack intact.
        if (asRecipe || role === 'full') {
          writeStackIds([saved.id]);
        }
        reportStatus(asRecipe
          ? `Recipe "${saved.name}" saved (links ${saved.composition?.length ?? 0} presets).`
          : `Preset "${saved.name}" saved.`);
        drawer.requestRebuild({ force: true });
        syncIndicator();
      }
      return true;
    } catch (err) {
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return false;
      reportStatus(err.status === 409 ? nameTakenNote(name) : `Preset save failed: ${err.message}`, true);
      return false;
    } finally {
      savingNew = false;
    }
  }

  async function updateStamped(built) {
    const startDocId = docId?.() ?? null;
    const now = provenance();
    if (!now || now.composed || now.id !== built.id || !now.modified) return;
    try {
      await load({ force: true });
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return;
      const target = presets.find((p) => p.id === built.id);
      if (!target) {
        reportStatus(`Preset "${built.name}" no longer exists: it was deleted elsewhere.`, true);
        drawer.requestRebuild({ force: true });
        syncIndicator();
        return;
      }
      if (target.updated_at !== built.updated_at) {
        reportStatus(`"${target.name}" changed elsewhere since this drawer read it. Nothing was written: `
          + 'look at it under Apply preset, then save again if you still mean to.', true);
        drawer.requestRebuild({ force: true });
        syncIndicator();
        return;
      }
      const prompt = getPrompt() ?? null;
      const saved = await api.updatePreset(target.id, {
        system_prompt: prompt,
        ...(getMedia ? { system_media: getMedia() ?? [] } : {}),
        params: bag.samplerParams(model()),
      });
      if (!ctx.alive) return;
      presets[presets.indexOf(target)] = saved;
      ctx.server?.applyPresets?.(presets);
      if ((docId?.() ?? null) === startDocId) {
        reportStatus(prompt
          ? `Preset "${saved.name}" updated from this one.`
          : `Preset "${saved.name}" updated from this one. It now carries no system prompt (settings only).`);
        drawer.requestRebuild({ force: true });
        syncIndicator();
      }
    } catch (err) {
      if (!ctx.alive || (docId?.() ?? null) !== startDocId) return;
      reportStatus(`Preset update failed: ${err.message}`, true);
    }
  }

  function buildOption(preset, current, activeSet, roleCfg) {
    const kind = presetKind(preset);
    const carries = presetPrompt(preset);
    const carriesMedia = presetMedia(preset);
    const inStack = activeSet.has(preset.id);

    const isMultiToggle = kind === 'addon' || kind === 'media' || kind === 'sampler';
    const actionLabel = isMultiToggle
      ? (inStack ? '✓ Added' : '+ Add')
      : (inStack ? 'Active' : 'Choose');

    const runAction = async () => {
      await activatePreset(preset);
      if (roleCfg?.autoClose && pickerDialog?.open) {
        pickerDialog.close();
      } else if (pickerDialog?.open) {
        renderRolePickerList();
      }
    };

    const applyBtn = armedConfirm(
      createEl('button', {
        type: 'button',
        class: `btn btn--sm${inStack ? ' btn--ghost' : ''}`,
        'aria-pressed': isMultiToggle ? String(inStack) : undefined,
        title: kind === 'addon'
          ? (inStack ? 'Remove this add-on from the stack' : `Layer (${preset.prompt_mode}) onto the current prompt`)
          : kind === 'media'
            ? (inStack ? 'Remove this media pack from the stack' : 'Attach reference images without replacing your system prompt')
            : kind === 'sampler'
              ? (inStack ? 'Remove these knobs from the stack' : 'Stack sampler knobs without changing your system prompt')
              : 'Apply this preset to the document',
        'aria-label': `${actionLabel} ${preset.name}`,
      }, [actionLabel]),
      runAction,
      'Replace prompt?',
      () => wouldReplacePrompt(preset),
      () => JSON.stringify([preset.id, getPrompt() ?? null]),
    );

    const marks = [];
    // Only show the kind badge when it distinguishes sub-roles inside Choose Base
    // (Recipe / Bundle); the dialog title already names Base / Add-ons / Media / Knobs.
    if (kind === 'recipe' || kind === 'bundle') {
      marks.push(createEl('span', { class: `preset-option__mark preset-kind--${kind}` }, [KIND_LABELS[kind] ?? kind]));
    }
    if (preset.namespace) {
      marks.push(createEl('span', { class: 'preset-option__mark' }, [preset.namespace]));
    }
    if (carriesMedia.length) {
      marks.push(createEl('span', { class: 'preset-option__mark' }, [
        `${carriesMedia.length} ${carriesMedia.length === 1 ? 'image' : 'images'}`,
      ]));
    }
    if (inStack && !current?.composed && current?.modified) {
      marks.push(createEl('span', { class: 'preset-option__mark preset-option__mark--applied' }, ['modified']));
    }
    const draftPill = derivePresetDraftingPill({ ...preset, kind });
    if (draftPill) {
      marks.push(createEl('span', {
        class: `preset-option__mark preset-draft-pill preset-draft-pill--${draftPill.kind}`,
      }, [draftPill.label]));
    }
    const descText = typeof preset.description === 'string' ? preset.description.trim() : '';
    const descNode = descText
      ? createEl('div', { class: 'preset-option__desc muted small' }, [descText])
      : null;

    let previewNode;
    if (kind === 'recipe') {
      previewNode = createEl('div', { class: 'preset-option__prompt' }, [
        `Composes: ${(preset.composition ?? []).join(' → ')}`,
      ]);
    } else if (carries) {
      previewNode = createEl('div', { class: 'preset-option__prompt' }, [carries]);
    } else if (kind === 'media') {
      previewNode = createEl('div', { class: 'preset-option__prompt preset-option__prompt--none' }, [
        'Reference image(s) only — attaches without replacing the system prompt.',
      ]);
    } else {
      previewNode = createEl('div', { class: 'preset-option__prompt preset-option__prompt--none' }, [
        'Sampler settings only — leaves system prompt untouched.',
      ]);
    }

    return createEl('div', { class: 'preset-option', dataset: { name: preset.name, kind } }, [
      createEl('div', { class: 'preset-option__head' }, [
        createEl('span', { class: 'preset-option__name' }, [preset.name]),
        ...marks,
        applyBtn,
      ]),
      descNode,
      previewNode,
    ]);
  }

  function syncPickerNamespaces() {
    if (!pickerNsEl) return;
    const namespaces = [...new Set(presets.map((p) => p.namespace).filter(Boolean))].sort();
    pickerNsEl.replaceChildren(
      createEl('option', { value: '__all__' }, ['All sources']),
      createEl('option', { value: '__personal__' }, ['Personal']),
      ...namespaces.map((ns) => createEl('option', { value: ns }, [ns])),
    );
    pickerNsEl.value = (namespaces.includes(pickerState.namespace) || pickerState.namespace === '__personal__')
      ? pickerState.namespace
      : '__all__';
    pickerNsEl.hidden = namespaces.length === 0;
  }

  function renderRolePickerList() {
    if (!pickerListEl) return;
    const cfg = ROLE_CONFIG[pickerState.role] ?? ROLE_CONFIG.base;
    const current = provenance();
    const activeSet = new Set(readStackIds());
    const q = pickerState.query.trim().toLowerCase();
    const filtered = presets.filter((p) => {
      if (!cfg.matches(presetKind(p))) return false;
      if (pickerState.namespace === '__personal__' && p.namespace != null) return false;
      if (pickerState.namespace !== '__all__' && pickerState.namespace !== '__personal__'
          && p.namespace !== pickerState.namespace) return false;
      if (q) {
        const hay = `${p.name} ${p.description ?? ''} ${p.external_key ?? ''} ${(p.tags ?? []).join(' ')} ${p.system_prompt ?? ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    pickerListEl.replaceChildren(...(filtered.length
      ? filtered.map((p) => buildOption(p, current, activeSet, cfg))
      : [createEl('div', { class: 'settings-note muted small' }, [
        presets.length ? cfg.empty : 'No presets yet. Save makes one from what is shown here.',
      ])]));
  }

  function ensureRolePickerDialog() {
    if (pickerDialog) return pickerDialog;
    pickerTitleEl = createEl('h2', {
      id: pickerTitleId,
      class: 'preset-picker-dialog__title',
    }, ['Choose Base']);
    pickerNewBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost preset-picker-dialog__new',
    }, ['+ New base']);
    pickerNewBtn.addEventListener('click', () => {
      const targetRole = pickerState.role;
      pickerDialog?.close();
      drawer.closeSettings();
      ctx.bus.open('presets', { createKind: targetRole });
    });
    const doneBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--primary preset-picker-dialog__done',
    }, ['Done']);
    doneBtn.addEventListener('click', () => pickerDialog?.close());

    pickerSearchEl = createEl('input', {
      type: 'search',
      class: 'input preset-picker-dialog__search',
      placeholder: 'Search…',
      'aria-label': 'Search presets',
    });
    const debouncedPickerFilter = debounce(() => renderRolePickerList(), 120);
    pickerSearchEl.addEventListener('input', () => {
      pickerState.query = pickerSearchEl.value;
      debouncedPickerFilter();
    });

    pickerNsEl = createEl('select', {
      class: 'input preset-picker-dialog__ns',
      'aria-label': 'Filter by source',
    });
    pickerNsEl.addEventListener('change', () => {
      pickerState.namespace = pickerNsEl.value;
      renderRolePickerList();
    });

    pickerListEl = createEl('div', { class: 'preset-picker-dialog__list' });

    pickerDialog = openModalDialog({
      className: 'preset-picker-dialog',
      closedby: 'any',
      ariaLabelledBy: pickerTitleId,
      signal: ctx.signal,
      children: [
        createEl('header', { class: 'preset-picker-dialog__head' }, [
          createEl('div', { class: 'preset-picker-dialog__top' }, [
            pickerTitleEl,
            createEl('div', { class: 'preset-picker-dialog__actions' }, [pickerNewBtn, doneBtn]),
          ]),
          createEl('div', { class: 'preset-picker-dialog__filters' }, [pickerSearchEl, pickerNsEl]),
        ]),
        pickerListEl,
      ],
      onClose: () => {
        pickerListEl?.replaceChildren();
      },
      focusTarget: () => pickerSearchEl,
      focusOnFinePointerOnly: true,
    }).element;
    return pickerDialog;
  }

  function openRolePicker(role) {
    const dlg = ensureRolePickerDialog();
    const cfg = ROLE_CONFIG[role] ?? ROLE_CONFIG.base;
    pickerState.role = role;
    pickerState.query = '';
    dlg.dataset.role = role;
    pickerTitleEl.textContent = cfg.title;
    if (pickerNewBtn) {
      pickerNewBtn.textContent = role === 'addon'
        ? '+ New add-on'
        : role === 'media'
          ? '+ New media'
          : role === 'sampler'
            ? '+ New knobs'
            : '+ New base';
    }
    pickerSearchEl.value = '';
    syncPickerNamespaces();
    renderRolePickerList();
    if (!dlg.open && typeof dlg.showModal === 'function') {
      dlg.showModal();
    }
    if (isFinePointer()) {
      queueMicrotask(() => pickerSearchEl?.focus());
    }
    refresh({ force: false }).then((changed) => {
      if (ctx.alive && changed && dlg.open) {
        syncPickerNamespaces();
        renderRolePickerList();
      }
    });
  }

  function buildSection() {
    // 4-row Recipe Card (Base / Add-ons / Media / Knobs) — renders each active preset
    // as a removable .preset-stack__chip inside its role row and opens the
    // body-mounted top-layer Role Picker <dialog> for that role.
    const stackList = stampedStack();
    const makeStackChip = (p) => {
      const kind = presetKind(p);
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'preset-stack__rm',
        'aria-label': `Remove ${p.name} from stack`,
        title: `Remove ${p.name}`,
      }, ['×']);
      rmBtn.addEventListener('click', () => removeFromStack(p.id));
      const badge = (kind === 'recipe' || kind === 'bundle')
        ? createEl('span', { class: `preset-stack__badge preset-kind--${kind}` }, [KIND_LABELS[kind] ?? kind])
        : null;
      return createEl('span', { class: 'preset-stack__chip', role: 'listitem' }, [
        badge,
        createEl('span', { class: 'preset-stack__name' }, [p.name]),
        rmBtn,
      ].filter(Boolean));
    };

    const baseItems = stackList.filter((p) => {
      const k = presetKind(p);
      return k === 'base' || k === 'bundle' || k === 'recipe';
    });
    const addonItems = stackList.filter((p) => presetKind(p) === 'addon');
    const mediaItems = stackList.filter((p) => presetKind(p) === 'media');
    const knobItems = stackList.filter((p) => presetKind(p) === 'sampler');

    const makeSlotRow = (label, items, emptyText, actionText, targetRole) => {
      const pickSlotBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost preset-slot__btn',
        'aria-label': `${actionText} ${label}`,
      }, [actionText]);
      pickSlotBtn.addEventListener('click', () => openRolePicker(targetRole));
      const chipsWrap = createEl('div', {
        class: 'preset-slot__chips',
        role: items.length ? 'list' : undefined,
      }, items.length
        ? items.map(makeStackChip)
        : [createEl('span', { class: 'preset-slot__empty muted small' }, [emptyText])]);
      return createEl('div', { class: 'preset-slot', dataset: { slot: targetRole } }, [
        createEl('span', { class: 'preset-slot__label muted small' }, [label]),
        chipsWrap,
        pickSlotBtn,
      ]);
    };

    stackEl = createEl('div', {
      class: 'preset-slots',
      'aria-label': 'Active preset slots',
    }, [
      makeSlotRow('Base', baseItems, getPrompt() ? 'Custom prompt' : 'None', baseItems.length ? 'Swap' : 'Choose', 'base'),
      makeSlotRow('Add-ons', addonItems, 'None', '+ Add-on', 'addon'),
      makeSlotRow('Media', mediaItems, (getMedia?.() ?? []).length ? 'Custom media' : 'None', '+ Media', 'media'),
      makeSlotRow('Knobs', knobItems, Object.keys(bag.snapshot()).length ? 'Custom' : 'Model defaults', '+ Knobs', 'sampler'),
    ]);

    // ---- Save sheet -------------------------------------------------------
    const nameInput = createEl('input', {
      class: 'input', placeholder: 'Name for a new preset',
      'aria-label': 'Name for a new preset',
    });
    const roleSelect = createEl('select', {
      class: 'input preset-save__role',
      'aria-label': 'Save preset as',
    }, [
      createEl('option', { value: 'full' }, ['Prompt + knobs (default)']),
      createEl('option', { value: 'base' }, ['Base (prompt only)']),
      createEl('option', { value: 'addon_append' }, ['Add-on — Append']),
      createEl('option', { value: 'addon_prepend' }, ['Add-on — Prepend']),
      createEl('option', { value: 'media' }, ['Media only']),
      createEl('option', { value: 'sampler' }, ['Knobs only']),
    ]);
    const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Save as a new preset']);
    const runCreate = async () => {
      if (createBtn.disabled) return;
      createBtn.disabled = true;
      try {
        await saveAsNew(nameInput.value, { asRecipe: false, role: roleSelect.value });
      } finally {
        if (ctx.alive && createBtn.isConnected) createBtn.disabled = false;
      }
    };
    createBtn.addEventListener('click', runCreate);
    nameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') runCreate();
    });

    const saveRecipeBtn = stackList.length > 1
      ? createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Save this ordered stack as a live reference recipe (editing an add-on updates this recipe automatically)',
      }, ['Save stack as recipe'])
      : null;
    saveRecipeBtn?.addEventListener('click', async () => {
      if (saveRecipeBtn.disabled) return;
      saveRecipeBtn.disabled = true;
      try {
        await saveAsNew(nameInput.value, { asRecipe: true });
      } finally {
        if (ctx.alive && saveRecipeBtn.isConnected) saveRecipeBtn.disabled = false;
      }
    });

    // Single-preset Overwrite X only (never offered for multi-preset stacks)
    const built = stamped();
    const updateBtn = (built && presetKind(built) !== 'recipe') ? armedConfirm(
      createEl('button', {
        type: 'button', class: 'btn btn--sm preset-save__update', hidden: true,
        title: `Replaces what the stored preset "${built.name}" holds. Nothing of it is kept.`,
      }, [`Overwrite ${built.name} with this ${noun}'s prompt and settings`]),
      () => updateStamped(built),
      `Overwrite ${built.name}?`,
      null,
      () => JSON.stringify([readStackIds(), getPrompt() ?? null, mediaSig(getMedia?.() ?? []), bag.snapshot(),
        presets.find((p) => p.id === built.id)?.updated_at ?? null]),
    ) : null;
    syncUpdate = updateBtn ? () => {
      const now = provenance();
      const offer = Boolean(now && !now.composed && now.id === built.id && now.modified);
      if (!offer) updateBtn.disarm();
      if (updateBtn.hidden === offer) updateBtn.hidden = !offer;
    } : null;
    syncUpdate?.();

    const saveEl = createEl('div', {
      class: 'preset-sheet preset-save', id: 'preset-save', hidden: true,
      role: 'group', 'aria-label': 'Save this prompt and these settings',
    }, [
      createEl('div', { class: 'preset-row' }, [nameInput, roleSelect, createBtn, saveRecipeBtn].filter(Boolean)),
      updateBtn,
    ].filter(Boolean));

    modBadgeEl = createEl('span', { class: 'preset-modified-badge small', hidden: true });
    paintModifiedBadge(modBadgeEl);

    const saveBtn = createEl('button', {
      type: 'button', class: 'btn btn--sm', 'aria-expanded': 'false', 'aria-controls': 'preset-save',
      title: 'Store this prompt and these settings as a preset or recipe',
    }, ['Save…']);
    saveBtn.addEventListener('click', () => {
      const open = saveEl.hidden;
      saveEl.hidden = !open;
      saveBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });

    drawerStatusEl = createEl('div', {
      class: `preset-status small${drawerStatus.isError ? ' preset-status--error' : ''}`,
      role: 'status',
      hidden: !drawerStatus.text,
    }, [drawerStatus.text]);

    return createEl('div', { class: 'preset-section' }, [
      stackEl,
      createEl('div', { class: 'preset-row' }, [
        saveBtn,
        modBadgeEl,
        createEl('a', { class: 'preset-manage', href: '#/presets' }, ['Manage presets']),
      ]),
      drawerStatusEl,
      saveEl,
    ]);
  }

  return {
    buildSection,
    onDrawerOpen,
    updateProvenance,
    refresh,
    syncIndicator,
    presetForNewDoc,
    promptState,
    getPresets: () => presets,
    applyQuickPreset,
  };
}

export function paintPresetChip(chip, info) {
  chip.hidden = !info;
  chip.textContent = info ? (info.edited ? `${info.name} (modified)` : info.name) : '';
}
