// Shared composable preset section -- the drawer section for any applet whose
// document carries a system prompt + sampler params (Chat, Loom).
//
// Inherits the backend /v1/presets contract directly (v2.0.433):
//   - Server-derived `kind` ('base' | 'lens' | 'sampler' | 'bundle' | 'recipe')
//     and `namespace` (external_key prefix before ':', null = personal) drive
//     filtering and role actions without client-side name regexes.
//   - Composition runs through POST /v1/presets/resolve (inline_media: false)
//     so Chat, Loom, CLI, and external clients share one server compiler.
//   - A document's bag stays a copy (never a live link), stamped with its
//     ordered `applied_preset_ids` provenance stack.
//   - Decoupled edits: applying/toggling a prompt-only `base` or `lens` leaves
//     existing samplers alone; applying a `sampler` profile leaves the prompt
//     and active lenses alone.
//   - Safe Save: "Save as a new preset" is always first; multi-preset stacks
//     offer "Save stack as recipe" (`composition`) and never ambiguous Overwrite;
//     single-preset modified docs offer armed "Overwrite X" below create.

import { createEl, armedConfirm } from './utils.js';
import { api } from './api.js';
import { createSettingsBag, withoutInapplicable, droppedNote, PARAM_META } from './settings.js';
import { paramValuesEqual } from './preset-io.js';
import * as drawer from '../core/drawer.js';

const COUNT_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'eleven', 'twelve'];
const countWord = (n) => COUNT_WORDS[n] ?? String(n);

const KIND_LABELS = Object.freeze({
  base: 'Base',
  lens: 'Lens',
  sampler: 'Knobs',
  recipe: 'Recipe',
  bundle: 'Bundle',
});

const KIND_FILTERS = Object.freeze([
  ['all', 'All'],
  ['base', 'Bases'],
  ['lens', 'Lenses'],
  ['sampler', 'Knobs'],
  ['recipe', 'Recipes'],
  ['bundle', 'Bundles'],
]);

const presetKind = (p) => p?.kind || (p?.composition?.length
  ? 'recipe'
  : ((p?.prompt_mode === 'prepend' || p?.prompt_mode === 'append') && (p?.system_prompt || p?.system_media?.length))
    ? 'lens'
    : (!(p?.system_prompt || p?.system_media?.length) && Object.keys(p?.params ?? {}).length)
      ? 'sampler'
      : ((p?.system_prompt || p?.system_media?.length) && Object.keys(p?.params ?? {}).length)
        ? 'bundle'
        : 'base');

export function createPresetBar(ctx, {
  getPrompt, setPrompt, getMedia, setMedia, onStatus, docId, onIndicator,
  getStamp, setStamp, getStack, setStack,
  model = () => null, noun = 'document', bag = createSettingsBag(),
}) {
  let presets = [];
  let provEl = null;
  let stackEl = null;
  let drawerStatusEl = null;
  let drawerStatus = { text: '', isError: false };
  let syncUpdate = null;
  let pickerState = { query: '', kind: 'all', namespace: '__all__' };
  let resolving = false;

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
    p.id, p.name, p.updated_at, p.kind, p.namespace, p.composition,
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
  const mediaSig = (blocks) => JSON.stringify((blocks ?? []).map((b) => (
    b?.source?.media_id || b?.source?.url || (b?.source?.data ? `b64:${b.source.data.slice(0, 32)}:${b.source.data.length}` : '')
  )));

  const presetForNewDoc = () => (docId?.() ? (stamped() ?? null) : null);

  async function load() {
    const res = await api.listPresets({ signal: ctx.signal });
    presets = res.presets ?? [];
  }

  async function refresh() {
    const before = fingerprint();
    try {
      await load();
    } catch (err) {
      if (ctx.alive) reportStatus(`Could not load presets: ${err.message}`, true);
    }
    return fingerprint() !== before;
  }

  function onDrawerOpen() {
    refresh().then((changed) => {
      if (!ctx.alive || !changed) return;
      drawer.requestRebuild();
      updateProvenance();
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
    const primary = list.find((p) => presetKind(p) !== 'sampler') ?? list[0];
    const lenses = list.filter((p) => presetKind(p) === 'lens');
    const summaryName = lenses.length
      ? `${primary.name} + ${lenses.length} ${lenses.length === 1 ? 'lens' : 'lenses'}`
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

  function provenanceText() {
    const p = provenance();
    if (!p) return { lead: 'No preset', detail: '' };
    if (p.stack.length > 1) {
      return {
        lead: `Composed (${p.stack.length})`,
        detail: ': copy-on-apply; edits below stay in this ' + noun,
      };
    }
    if (!p.modified) {
      return {
        lead: `From preset ${p.name}`,
        detail: p.carriesPrompt ? '' : ' (settings only: the prompt is not the preset\'s)',
      };
    }
    const what = [];
    if (p.prompt) what.push('prompt');
    if (p.media) what.push('system images');
    if (p.fields.length) {
      what.push(`${countWord(p.fields.length)} ${p.fields.length === 1 ? 'knob' : 'knobs'} (${p.fields.join(', ')})`);
    }
    return { lead: `${p.name}, modified`, detail: `: ${what.join(' and ')}` };
  }

  function wouldReplacePrompt(preset) {
    const kind = presetKind(preset);
    if (kind === 'lens' || kind === 'sampler') return false;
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

  function paintProvenance(el) {
    const { lead, detail } = provenanceText();
    const [leadEl, detailEl] = el.children;
    if (leadEl.textContent !== lead) leadEl.textContent = lead;
    if (detailEl.textContent !== detail) detailEl.textContent = detail;
  }

  function updateProvenance() {
    syncIndicator();
    if (provEl) paintProvenance(provEl);
    syncUpdate?.();
  }

  ctx.onTeardown(bag.onChange(ctx.guard(() => {
    if (provEl && !provEl.isConnected) { provEl = null; stackEl = null; syncUpdate = null; }
    updateProvenance();
  })));

  // Resolve and apply an ordered preset ID stack through POST /v1/presets/resolve
  // so prompt composition, media merging, and capability filtering are 100%
  // backend-authoritative.
  async function applyStack(nextIds, {
    baseSystem = null,
    applyPrompt = true,
    applyParams = true,
    forceApplyParams = false,
    replaceMedia = false,
    resolveIds = null,
    statusNote = '',
  } = {}) {
    if (resolving) return;
    const startDocId = docId?.() ?? null;
    const cleanIds = nextIds.filter(Boolean);
    const map = byId();
    const chosen = cleanIds.map((id) => map.get(id)).filter(Boolean);
    if (!chosen.length) {
      writeStackIds([]);
      if (applyParams && forceApplyParams) bag.apply({});
      if (applyPrompt && replaceMedia && setMedia) setMedia([]);
      reportStatus(statusNote || 'Preset stack cleared.');
      drawer.requestRebuild({ force: true });
      syncIndicator();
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
    const anyCarriesPrompt = resolvePresets.some((p) => (
      Boolean(presetPrompt(p) || presetMedia(p).length || presetKind(p) === 'recipe')
    ));

    if (activeModelId) {
      resolving = true;
      try {
        const res = await api.resolvePresets({
          presets: effectiveResolveIds,
          model: activeModelId,
          ...(baseSystem ? { system: baseSystem } : {}),
          inline_media: false,
        }, { signal: ctx.signal });
        if (!ctx.alive || (docId?.() ?? null) !== startDocId || (model()?.id ?? null) !== activeModelId) {
          return;
        }

        if (applyPrompt && anyCarriesPrompt && res.resolved_system_prompt !== null && res.resolved_system_prompt !== undefined) {
          setPrompt(res.resolved_system_prompt);
        }
        if (applyPrompt && setMedia && Array.isArray(res.resolved_system_media)) {
          if (replaceMedia) {
            setMedia(res.resolved_system_media);
          } else if (anyCarriesPrompt && res.resolved_system_media.length) {
            setMedia(res.resolved_system_media);
          }
        }
        if (applyParams && (forceApplyParams || anyCarriesParams)) {
          bag.apply(res.resolved_params ?? {});
        }
        if (cleanIds.length === 1 && applyPrompt && res.resolved_system_prompt) {
          api.loadPresetSnapshot(cleanIds[0], { model_id: activeModelId }).catch(() => {});
        }
        writeStackIds(cleanIds);

        const dropped = (res.dropped ?? []).map((d) => `${d.key} (${d.reason})`);
        const dropMsg = dropped.length ? ` Dropped for ${activeModelId}: ${dropped.join(', ')}.` : '';
        const baseMsg = statusNote || (chosen.length === 1
          ? (anyCarriesPrompt
            ? `Preset "${chosen[0].name}" applied.`
            : `Preset "${chosen[0].name}" applied. System prompt unchanged.`)
          : `Composed ${chosen.map((p) => `"${p.name}"`).join(' + ')}.`);
        reportStatus(`${baseMsg}${dropMsg}`);
        drawer.requestRebuild({ force: true });
        syncIndicator();
      } catch (err) {
        if (!ctx.alive || (docId?.() ?? null) !== startDocId) return;
        reportStatus(`Preset resolve failed: ${err.message}`, true);
      } finally {
        resolving = false;
      }
      return;
    }

    // Fallback when no model is selected yet (cannot call model-scoped /resolve).
    const first = chosen[0];
    if (applyParams && (forceApplyParams || anyCarriesParams)) {
      const merged = {};
      for (const p of resolvePresets) Object.assign(merged, p.params ?? {});
      bag.apply(merged);
    }
    const removed = droppedNote(bag.reconcile(activeModel));
    if (applyPrompt && anyCarriesPrompt) {
      let acc = baseSystem || null;
      for (const p of resolvePresets) {
        const txt = presetPrompt(p);
        if (!txt) continue;
        const mode = p.prompt_mode || 'replace';
        if (mode === 'prepend') acc = acc ? `${txt}\n\n${acc}` : txt;
        else if (mode === 'append') acc = acc ? `${acc}\n\n${txt}` : txt;
        else acc = txt;
      }
      if (acc !== null) setPrompt(acc);
    }
    if (applyPrompt && setMedia) {
      const media = resolvePresets.flatMap((p) => presetMedia(p));
      if (replaceMedia || media.length) setMedia(media);
    }
    writeStackIds(cleanIds);
    reportStatus((statusNote || `Preset "${first.name}" applied.`) + (removed ? ` ${removed}` : ''));
    drawer.requestRebuild({ force: true });
    syncIndicator();
  }

  // Context-aware preset action based on server-derived `kind`.
  function activatePreset(preset) {
    const kind = presetKind(preset);
    const curIds = readStackIds();
    const map = byId();
    const curPresets = curIds.map((id) => map.get(id)).filter(Boolean);

    if (kind === 'lens') {
      if (curIds.includes(preset.id)) {
        const nextIds = curIds.filter((id) => id !== preset.id);
        return applyStack(nextIds, {
          applyPrompt: true,
          applyParams: Object.keys(preset.params ?? {}).length > 0,
          forceApplyParams: Object.keys(preset.params ?? {}).length > 0,
          replaceMedia: presetMedia(preset).length > 0,
          statusNote: `Removed lens "${preset.name}".`,
        });
      }
      // If no replacing base/bundle/recipe is in the stack, resolve just this
      // lens onto the existing custom prompt so earlier custom text is never lost.
      const hasReplacingBase = curPresets.some((p) => (
        presetKind(p) === 'recipe'
        || (Boolean(presetPrompt(p)) && (p.prompt_mode || 'replace') === 'replace')
      ));
      const baseSystem = !hasReplacingBase ? (getPrompt() || null) : null;
      return applyStack([...curIds, preset.id], {
        baseSystem,
        resolveIds: !hasReplacingBase ? [preset.id] : null,
        applyPrompt: true,
        applyParams: Object.keys(preset.params ?? {}).length > 0,
        replaceMedia: false,
        statusNote: `Layered lens "${preset.name}".`,
      });
    }

    if (kind === 'sampler') {
      const withoutSamplers = curIds.filter((id) => presetKind(map.get(id)) !== 'sampler');
      return applyStack([...withoutSamplers, preset.id], {
        applyPrompt: false,
        applyParams: true,
        forceApplyParams: true,
        replaceMedia: false,
        statusNote: `Applied sampler profile "${preset.name}" (prompt unchanged).`,
      });
    }

    if (kind === 'recipe') {
      return applyStack([preset.id], {
        applyPrompt: true,
        applyParams: true,
        forceApplyParams: true,
        replaceMedia: true,
        statusNote: `Applied recipe "${preset.name}".`,
      });
    }

    // `base` or `bundle`: replace existing base/bundle/recipe at the front while
    // preserving active `lens` and `sampler` layers.
    const keptLayers = curIds.filter((id) => {
      const k = presetKind(map.get(id));
      return k === 'lens' || (k === 'sampler' && kind === 'base');
    });
    const nextIds = [preset.id, ...keptLayers];
    const shouldApplyParams = kind === 'bundle' || keptLayers.some((id) => presetKind(map.get(id)) === 'sampler');
    return applyStack(nextIds, {
      applyPrompt: true,
      applyParams: shouldApplyParams,
      forceApplyParams: kind === 'bundle',
      replaceMedia: true,
    });
  }

  function removeFromStack(presetId) {
    const map = byId();
    const removed = map.get(presetId);
    const removedKind = presetKind(removed);
    const removedHadMedia = Boolean(presetMedia(removed).length || removedKind === 'recipe');
    const removedHadParams = removedKind === 'sampler' || removedKind === 'bundle' || removedKind === 'recipe'
      || Object.keys(removed?.params ?? {}).length > 0;
    const nextIds = readStackIds().filter((id) => id !== presetId);
    if (!nextIds.length) {
      writeStackIds([]);
      if (removedKind === 'sampler') bag.apply({});
      reportStatus(removed ? `Removed "${removed.name}" from stack.` : 'Cleared preset stack.');
      drawer.requestRebuild({ force: true });
      syncIndicator();
      return;
    }
    applyStack(nextIds, {
      applyPrompt: removedKind !== 'sampler',
      applyParams: removedHadParams,
      forceApplyParams: removedHadParams,
      replaceMedia: removedHadMedia,
      statusNote: removed ? `Removed "${removed.name}" from stack.` : undefined,
    });
  }

  const nameTakenNote = (name) =>
    `A preset named "${name}" already exists. Pick another name, or edit that one on the Presets page.`;

  async function saveAsNew(name, { asRecipe = false } = {}) {
    name = name.trim();
    if (!name) return false;
    const startDocId = docId?.() ?? null;
    try {
      await refresh();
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
      if ((docId?.() ?? null) === startDocId) {
        writeStackIds([saved.id]);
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
    }
  }

  async function updateStamped(built) {
    const startDocId = docId?.() ?? null;
    const now = provenance();
    if (!now || now.composed || now.id !== built.id || !now.modified) return;
    try {
      await load();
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

  function buildOption(preset, current, activeSet) {
    const kind = presetKind(preset);
    const carries = presetPrompt(preset);
    const carriesMedia = presetMedia(preset);
    const inStack = activeSet.has(preset.id);

    const actionLabel = kind === 'lens'
      ? (inStack ? 'Remove' : '+ Layer')
      : kind === 'sampler'
        ? (inStack ? 'Active' : 'Use knobs')
        : 'Apply';

    const applyBtn = armedConfirm(
      createEl('button', {
        type: 'button',
        class: `btn btn--sm${inStack ? ' btn--ghost' : ''}`,
        title: kind === 'lens'
          ? (inStack ? 'Remove this lens from the stack' : `Layer (${preset.prompt_mode}) onto the current prompt`)
          : kind === 'sampler'
            ? 'Apply sampler knobs without changing your system prompt'
            : (carries || carriesMedia.length || kind === 'recipe')
              ? 'Copy this preset here'
              : 'Copy this preset\'s settings here',
        'aria-label': `${actionLabel} ${preset.name}`,
      }, [actionLabel]),
      () => activatePreset(preset),
      'Replace prompt?',
      () => wouldReplacePrompt(preset),
      () => JSON.stringify([preset.id, getPrompt() ?? null]),
    );

    const marks = [
      createEl('span', { class: `preset-option__mark preset-kind--${kind}` }, [KIND_LABELS[kind] ?? kind]),
    ];
    if (preset.namespace) {
      marks.push(createEl('span', { class: 'preset-option__mark' }, [preset.namespace]));
    }
    if (carriesMedia.length) {
      marks.push(createEl('span', { class: 'preset-option__mark' }, [
        `${carriesMedia.length} ${carriesMedia.length === 1 ? 'image' : 'images'}`,
      ]));
    }
    if (inStack) {
      const label = (!current?.composed && current?.modified)
        ? 'applied here, modified since'
        : 'in stack';
      marks.push(createEl('span', { class: 'preset-option__mark preset-option__mark--applied' }, [label]));
    }

    let previewNode;
    if (kind === 'recipe') {
      previewNode = createEl('div', { class: 'preset-option__prompt' }, [
        `Composes: ${(preset.composition ?? []).join(' → ')}`,
      ]);
    } else if (carries) {
      previewNode = createEl('div', { class: 'preset-option__prompt' }, [carries]);
    } else {
      previewNode = createEl('div', { class: 'preset-option__prompt preset-option__prompt--none' }, [
        'Carries no system prompt: applies sampler settings and leaves the prompt untouched.',
      ]);
    }

    return createEl('div', { class: 'preset-option', dataset: { name: preset.name, kind } }, [
      createEl('div', { class: 'preset-option__head' }, [
        createEl('span', { class: 'preset-option__name' }, [preset.name]),
        ...marks,
        applyBtn,
      ]),
      previewNode,
    ]);
  }

  function buildSection() {
    provEl = createEl('div', {
      class: 'preset-provenance', role: 'status',
      title: 'A preset is copied on apply; server /v1/presets/resolve composes stacked bases, lenses, and knobs.',
    }, [
      createEl('strong', { class: 'preset-provenance__lead' }),
      createEl('span', { class: 'preset-provenance__detail muted' }),
    ]);
    paintProvenance(provEl);

    // Compact active recipe chip strip
    const stackList = stampedStack();
    stackEl = createEl('div', {
      class: 'preset-stack',
      hidden: !stackList.length,
      role: 'list',
      'aria-label': 'Active preset stack',
    }, stackList.map((p) => {
      const kind = presetKind(p);
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'preset-stack__rm',
        'aria-label': `Remove ${p.name} from stack`,
        title: `Remove ${p.name}`,
      }, ['×']);
      rmBtn.addEventListener('click', () => removeFromStack(p.id));
      return createEl('span', { class: 'preset-stack__chip', role: 'listitem' }, [
        createEl('span', { class: `preset-stack__badge preset-kind--${kind}` }, [KIND_LABELS[kind] ?? kind]),
        createEl('span', { class: 'preset-stack__name' }, [p.name]),
        rmBtn,
      ]);
    }));

    // ---- Picker sheet (search + server kind + namespace filters) ----------
    const pickerEl = createEl('div', {
      class: 'preset-sheet preset-picker', id: 'preset-picker', hidden: true,
      role: 'group', 'aria-label': 'Presets and lenses to apply',
    });
    const listWrap = createEl('div', { class: 'preset-picker__list' });

    const renderPickerList = () => {
      const current = provenance();
      const activeSet = new Set(readStackIds());
      const q = pickerState.query.trim().toLowerCase();
      const filtered = presets.filter((p) => {
        if (pickerState.kind !== 'all' && presetKind(p) !== pickerState.kind) return false;
        if (pickerState.namespace === '__personal__' && p.namespace != null) return false;
        if (pickerState.namespace !== '__all__' && pickerState.namespace !== '__personal__'
            && p.namespace !== pickerState.namespace) return false;
        if (q) {
          const hay = `${p.name} ${p.external_key ?? ''} ${p.system_prompt ?? ''}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      listWrap.replaceChildren(...(filtered.length
        ? filtered.map((p) => buildOption(p, current, activeSet))
        : [createEl('div', { class: 'settings-note muted small' }, [
          presets.length ? 'No presets match this filter.' : 'No presets yet. Save makes one from what is shown here.',
        ])]));
    };

    const fillPicker = () => {
      const searchInput = createEl('input', {
        type: 'search',
        class: 'input preset-picker__search',
        placeholder: 'Filter bases, lenses, knobs…',
        'aria-label': 'Filter presets',
        value: pickerState.query,
      });
      searchInput.addEventListener('input', () => {
        pickerState.query = searchInput.value;
        renderPickerList();
      });

      const namespaces = [...new Set(presets.map((p) => p.namespace).filter(Boolean))].sort();
      const nsSelect = createEl('select', {
        class: 'input preset-picker__ns',
        'aria-label': 'Filter by namespace',
      }, [
        createEl('option', { value: '__all__' }, ['All sources']),
        createEl('option', { value: '__personal__' }, ['Personal']),
        ...namespaces.map((ns) => createEl('option', { value: ns }, [ns])),
      ]);
      nsSelect.value = namespaces.includes(pickerState.namespace) || pickerState.namespace === '__personal__'
        ? pickerState.namespace
        : '__all__';
      nsSelect.addEventListener('change', () => {
        pickerState.namespace = nsSelect.value;
        renderPickerList();
      });

      const kindCounts = new Map();
      for (const p of presets) {
        const k = presetKind(p);
        kindCounts.set(k, (kindCounts.get(k) ?? 0) + 1);
      }
      const kindRow = createEl('div', { class: 'preset-picker__kinds', role: 'group', 'aria-label': 'Filter by role' });
      const kindBtns = [];
      for (const [k, label] of KIND_FILTERS) {
        if (k !== 'all' && !(kindCounts.get(k) > 0)) continue;
        const btn = createEl('button', {
          type: 'button',
          class: 'preset-kind-pill',
          'aria-pressed': pickerState.kind === k ? 'true' : 'false',
        }, [k === 'all' ? `${label} (${presets.length})` : `${label} (${kindCounts.get(k)})`]);
        btn.addEventListener('click', () => {
          pickerState.kind = k;
          for (const [otherK, otherBtn] of kindBtns) {
            otherBtn.setAttribute('aria-pressed', otherK === k ? 'true' : 'false');
          }
          renderPickerList();
        });
        kindBtns.push([k, btn]);
        kindRow.append(btn);
      }

      pickerEl.replaceChildren(
        createEl('div', { class: 'preset-picker__controls' }, [searchInput, nsSelect]),
        kindRow,
        listWrap,
      );
      renderPickerList();
    };

    // ---- Save sheet -------------------------------------------------------
    const nameInput = createEl('input', {
      class: 'input', placeholder: 'Name for a new preset',
      'aria-label': 'Name for a new preset',
    });
    const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Save as a new preset']);
    createBtn.addEventListener('click', () => saveAsNew(nameInput.value, { asRecipe: false }));
    nameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') saveAsNew(nameInput.value, { asRecipe: false });
    });

    const saveRecipeBtn = stackList.length > 1
      ? createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Save this ordered stack as a live reference recipe (editing a lens updates this recipe automatically)',
      }, ['Save stack as recipe'])
      : null;
    saveRecipeBtn?.addEventListener('click', () => saveAsNew(nameInput.value, { asRecipe: true }));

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
      createEl('div', { class: 'preset-row' }, [nameInput, createBtn, saveRecipeBtn].filter(Boolean)),
      updateBtn,
    ].filter(Boolean));

    // ---- Two verbs --------------------------------------------------------
    const pickBtn = createEl('button', {
      type: 'button', class: 'btn btn--sm', 'aria-expanded': 'false', 'aria-controls': 'preset-picker',
      title: 'Apply a base preset, layer lenses, or pick sampler knobs',
    }, [stackList.length ? 'Compose / Add lens…' : 'Apply preset…']);
    const saveBtn = createEl('button', {
      type: 'button', class: 'btn btn--sm', 'aria-expanded': 'false', 'aria-controls': 'preset-save',
      title: 'Store this prompt and these settings as a preset or recipe',
    }, ['Save…']);

    const show = (which) => {
      for (const [btn, sheet] of [[pickBtn, pickerEl], [saveBtn, saveEl]]) {
        const open = sheet === which;
        sheet.hidden = !open;
        btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      }
    };
    pickBtn.addEventListener('click', () => {
      if (!pickerEl.hidden) { show(null); return; }
      fillPicker();
      show(pickerEl);
      refresh().then((changed) => { if (ctx.alive && changed && !pickerEl.hidden) fillPicker(); });
    });
    saveBtn.addEventListener('click', () => {
      if (!saveEl.hidden) { show(null); return; }
      show(saveEl);
    });

    drawerStatusEl = createEl('div', {
      class: `preset-status small${drawerStatus.isError ? ' preset-status--error' : ''}`,
      role: 'status',
      hidden: !drawerStatus.text,
    }, [drawerStatus.text]);

    return createEl('div', { class: 'preset-section' }, [
      provEl,
      stackEl,
      createEl('div', { class: 'preset-row' }, [
        pickBtn, saveBtn,
        createEl('a', { class: 'preset-manage', href: '#/presets' }, ['Manage presets']),
      ]),
      drawerStatusEl,
      saveEl,
      pickerEl,
    ]);
  }

  return { buildSection, onDrawerOpen, updateProvenance, refresh, syncIndicator, presetForNewDoc, promptState };
}

export function paintPresetChip(chip, info) {
  chip.hidden = !info;
  chip.textContent = info ? (info.edited ? `${info.name} (modified)` : info.name) : '';
}
