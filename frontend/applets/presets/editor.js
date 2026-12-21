// Presets inline editor, New Preset/Recipe forms, composition builder, and
// PARAM_META knobControl() extracted from applets/presets/index.js.

import { api } from '../../js/api.js';
import { createEl, armedConfirm, autoGrow } from '../../js/utils.js';
import { PARAM_META } from '../../js/settings.js';
import { createSystemMediaStrip } from '../../js/prompt-section.js';
import { extractDataTransferMediaFiles, wireElementDropFiles } from '../../js/clipboard-media.js';
import { PRESET_KIND_LABELS, derivePresetKind } from '../../js/preset-io.js';
import { createKnobHelpTrigger } from '../../core/ui/knob-help.js';

const KIND_LABELS = PRESET_KIND_LABELS;
const presetKind = derivePresetKind;

export function resolveRefLabel(presets, ref) {
  const match = presets.find((p) => p.id === ref)
    ?? presets.find((p) => p.external_key === ref)
    ?? presets.find((p) => p.name === ref);
  return match ? { label: match.name, kind: presetKind(match), missing: false } : { label: ref, kind: null, missing: true };
}

export function buildCompositionEditor(presets, initialRefs, { excludeId = null, onChange = null } = {}) {
  let refs = [...(initialRefs ?? [])];
  const listEl = createEl('div', { class: 'preset-comp__steps' });
  const eligible = presets.filter((p) => p.id !== excludeId);
  const addSelect = createEl('select', {
    class: 'input preset-comp__select',
    'aria-label': 'Choose preset to add to composition',
  }, [
    createEl('option', { value: '' }, ['Choose a base, add-on, media, or knob preset…']),
    ...eligible.map((p) => {
      const refVal = p.external_key || p.id;
      const kind = KIND_LABELS[presetKind(p)] ?? presetKind(p);
      return createEl('option', { value: refVal }, [`[${kind}] ${p.name}`]);
    }),
  ]);
  const addBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['+ Add step']);

  const notify = () => {
    renderSteps();
    onChange?.(refs);
  };

  const renderSteps = () => {
    if (!refs.length) {
      listEl.replaceChildren(createEl('div', { class: 'muted small' }, [
        'No composition steps. Add presets in left-to-right resolution order (e.g. Base → Add-on → Media → Knobs).',
      ]));
      return;
    }
    listEl.replaceChildren(...refs.map((ref, idx) => {
      const info = resolveRefLabel(presets, ref);
      const upBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost', disabled: idx === 0,
        'aria-label': `Move ${info.label} up`, title: 'Move earlier',
      }, ['↑']);
      const downBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost', disabled: idx === refs.length - 1,
        'aria-label': `Move ${info.label} down`, title: 'Move later',
      }, ['↓']);
      const rmBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm btn--ghost',
        'aria-label': `Remove ${info.label}`, title: 'Remove step',
      }, ['×']);
      upBtn.addEventListener('click', () => {
        if (idx === 0) return;
        [refs[idx - 1], refs[idx]] = [refs[idx], refs[idx - 1]];
        notify();
      });
      downBtn.addEventListener('click', () => {
        if (idx >= refs.length - 1) return;
        [refs[idx + 1], refs[idx]] = [refs[idx], refs[idx + 1]];
        notify();
      });
      rmBtn.addEventListener('click', () => {
        refs = refs.filter((_, i) => i !== idx);
        notify();
      });
      return createEl('div', { class: `preset-comp__step${info.missing ? ' preset-comp__step--missing' : ''}` }, [
        createEl('span', { class: 'preset-comp__index muted small' }, [`${idx + 1}.`]),
        info.kind
          ? createEl('span', { class: `preset-card__tag preset-kind--${info.kind}` }, [KIND_LABELS[info.kind] ?? info.kind])
          : createEl('span', { class: 'preset-card__tag preset-comp__missing-tag' }, ['missing']),
        createEl('span', { class: 'preset-comp__label' }, [info.label]),
        createEl('code', { class: 'preset-comp__ref muted small' }, [ref]),
        createEl('div', { class: 'preset-comp__step-btns' }, [upBtn, downBtn, rmBtn]),
      ]);
    }));
  };

  addBtn.addEventListener('click', () => {
    const val = addSelect.value;
    if (!val) return;
    refs = [...refs, val];
    addSelect.value = '';
    notify();
  });

  renderSteps();
  const el = createEl('div', { class: 'preset-comp' }, [
    listEl,
    createEl('div', { class: 'preset-comp__add' }, [addSelect, addBtn]),
  ]);
  return { el, getRefs: () => [...refs] };
}

const NEW_PRESET_ROLES = Object.freeze([
  ['base', 'Base', 'System prompt only (replaces the document prompt)'],
  ['addon', 'Add-on', 'Composable prompt layer (appends or prepends)'],
  ['media', 'Media', 'Reference image(s) only (attaches without replacing the prompt)'],
  ['sampler', 'Knobs', 'Sampler settings only (leaves prompt unchanged)'],
]);

export function toggleNewPresetForm(ctx, initialRole = 'addon', { forceOpen = false } = {}) {
  const s = ctx.state;
  if (!s.newPresetHost.hidden && !forceOpen) {
    s.newPresetHost.hidden = true;
    s.newPresetHost.replaceChildren();
    return;
  }
  s.newRecipeHost.hidden = true;
  s.newRecipeHost.replaceChildren();

  let role = NEW_PRESET_ROLES.some(([k]) => k === initialRole) ? initialRole : 'addon';
  let draftMedia = [];

  const previewTag = createEl('span', { class: 'preset-card__tag presets__new-preset-preview' });
  const roleBtns = [];
  const roleGroup = createEl('div', {
    class: 'presets__new-preset-roles',
    role: 'group',
    'aria-label': 'Preset role',
  });

  const nameId = 'new-preset-name';
  const nameInput = createEl('input', {
    id: nameId,
    type: 'text',
    class: 'input',
    placeholder: 'Preset name (required)',
    'aria-label': 'New preset name',
  });
  const extKeyId = 'new-preset-external-key';
  const externalKeyInput = createEl('input', {
    id: extKeyId,
    type: 'text',
    class: 'input',
    placeholder: 'Optional key/namespace, e.g. myns:concise-addon',
    'aria-label': 'Optional external key or namespace',
  });
  const tagsId = 'new-preset-tags';
  const tagsInput = createEl('input', {
    id: tagsId,
    type: 'text',
    class: 'input',
    placeholder: 'Optional tags (comma-separated), e.g. json, contract',
    'aria-label': 'Optional comma-separated tags',
  });
  const descInput = createEl('input', {
    id: 'new-preset-description',
    type: 'text',
    class: 'input',
    placeholder: 'Optional short description shown in pickers',
    'aria-label': 'Optional preset description',
  });

  const promptId = 'new-preset-prompt';
  const promptEl = createEl('textarea', {
    id: promptId,
    class: 'input preset-edit__prompt',
    rows: 5,
    placeholder: 'System prompt text…',
  });
  promptEl.addEventListener('input', () => autoGrow(promptEl, 480));

  const lensModeId = 'new-preset-lens-mode';
  const lensModeSelect = createEl('select', {
    id: lensModeId,
    class: 'input preset-edit__mode-select',
    'aria-label': 'Add-on prompt composition mode',
  }, [
    createEl('option', { value: 'append' }, ['Append']),
    createEl('option', { value: 'prepend' }, ['Prepend']),
  ]);
  lensModeSelect.value = 'append';
  const lensModeRow = createEl('div', { class: 'preset-edit__mode-row' }, [
    createEl('label', { for: lensModeId }, ['Composition mode']),
    lensModeSelect,
    createEl('span', { class: 'muted small' }, ['Where this add-on attaches relative to the base prompt.']),
  ]);

  const mediaStrip = createSystemMediaStrip({
    getMedia: () => draftMedia,
    setMedia: (next) => { draftMedia = next; },
    onStatus: (text, isError) => ctx.presetsApi.status(text, isError),
    isAlive: () => ctx.alive,
    fileAriaLabel: 'Attach system image to new preset',
    addTitle: 'Attach reference image(s) to this preset',
    pasteTitle: 'Paste copied image from clipboard into this preset',
  });

  const promptTextWrap = createEl('div', { class: 'presets__new-preset-section' }, [
    createEl('label', { for: promptId }, ['System prompt']),
    promptEl,
    lensModeRow,
  ]);
  const mediaWrap = createEl('div', { class: 'presets__new-preset-section' }, [
    mediaStrip.el,
  ]);

  const readers = {};
  const newRowByKey = {};
  const newControlByKey = {};
  const knobRows = Object.entries(PARAM_META).map(([key, meta]) => {
    const id = `new-preset-knob-${key}`;
    const control = knobControl(key, meta, null, id);
    readers[key] = control.read;
    newControlByKey[key] = control;
    const helpBtn = createKnobHelpTrigger(meta, { key });
    const labelEl = helpBtn
      ? createEl('span', { class: 'settings-row__label-line' }, [createEl('label', { for: id }, [meta.label]), helpBtn])
      : createEl('label', { for: id }, [meta.label]);
    newRowByKey[key] = createEl('div', { class: knobRowClass(meta) }, [
      labelEl,
      control.el,
    ]);
    return newRowByKey[key];
  });
  gateOnThinking(newRowByKey, newControlByKey);
  const readParams = () => {
    const out = {};
    for (const [k, read] of Object.entries(readers)) {
      const v = read();
      if (v != null && !(typeof v === 'number' && Number.isNaN(v))) out[k] = v;
    }
    return out;
  };
  const knobsBlock = createEl('div', { class: 'presets__new-preset-section' }, [
    createEl('div', { class: 'preset-edit__knobs' }, knobRows),
  ]);

  const syncRoleView = () => {
    for (const [k, btn] of roleBtns) {
      btn.setAttribute('aria-pressed', k === role ? 'true' : 'false');
    }
    promptTextWrap.hidden = role === 'sampler' || role === 'media';
    lensModeRow.hidden = role !== 'addon';
    mediaWrap.hidden = role === 'sampler';
    knobsBlock.hidden = role !== 'sampler';
    const label = role === 'addon'
      ? `Add-on (${lensModeSelect.value || 'append'})`
      : (KIND_LABELS[role] ?? role);
    previewTag.textContent = `Will save as: ${label}`;
    previewTag.className = `preset-card__tag presets__new-preset-preview preset-kind--${role}`;
  };

  for (const [k, label, title] of NEW_PRESET_ROLES) {
    const btn = createEl('button', {
      type: 'button',
      class: 'preset-kind-pill presets__new-preset-role',
      dataset: { role: k },
      title,
      'aria-pressed': k === role ? 'true' : 'false',
    }, [label]);
    btn.addEventListener('click', () => {
      role = k;
      syncRoleView();
    });
    roleBtns.push([k, btn]);
    roleGroup.append(btn);
  }
  lensModeSelect.addEventListener('change', syncRoleView);

  const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Create preset']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  cancelBtn.addEventListener('click', () => {
    s.newPresetHost.hidden = true;
    s.newPresetHost.replaceChildren();
  });

  createBtn.addEventListener('click', async () => {
    const name = nameInput.value.trim();
    if (!name) {
      ctx.presetsApi.status('Give the new preset a name.', true);
      nameInput.focus();
      return;
    }
    const promptText = promptEl.value.trim() || null;
    const params = readParams();
    const hasParams = Object.keys(params).length > 0;
    const externalKey = externalKeyInput.value.trim();
    const tags = ctx.presetsApi.parseTagsInput(tagsInput.value);

    if ((role === 'base' || role === 'addon') && !promptText) {
      ctx.presetsApi.status(
        draftMedia.length
          ? 'Add a system prompt (or switch role to Media for reference images only).'
          : 'Add a system prompt.',
        true,
      );
      promptEl.focus();
      return;
    }
    if (role === 'media' && !draftMedia.length) {
      ctx.presetsApi.status('Attach at least one reference image.', true);
      return;
    }
    if (role === 'sampler' && !hasParams) {
      ctx.presetsApi.status('Set at least one sampler knob.', true);
      return;
    }

    const payload = {
      name,
      prompt_mode: role === 'addon' ? (lensModeSelect.value || 'append') : 'replace',
      system_prompt: (role === 'sampler' || role === 'media') ? null : promptText,
      params: role === 'sampler' ? params : {},
    };
    if (role !== 'sampler' && draftMedia.length) {
      payload.system_media = draftMedia;
    }
    if (externalKey) {
      payload.external_key = externalKey;
    }
    if (tags.length) {
      payload.tags = tags;
    }
    const desc = descInput.value.trim();
    if (desc) {
      payload.description = desc;
    }

    createBtn.disabled = true;
    try {
      const created = await api.createPreset(payload);
      if (!ctx.alive) return;
      s.newPresetHost.hidden = true;
      s.newPresetHost.replaceChildren();
      await ctx.presetsApi.load();
      if (!ctx.alive) return;
      ctx.presetsApi.status(`Preset "${created.name}" created.`);
    } catch (err) {
      if (ctx.alive) {
        ctx.presetsApi.status(err.status === 409
          ? `A preset named "${name}" already exists.`
          : `Could not create preset: ${err.message}`, true);
        createBtn.disabled = false;
      }
    }
  });

  const formEl = createEl('div', { class: 'presets__new-preset-form' }, [
    createEl('div', { class: 'presets__new-preset-head' }, [
      createEl('h2', { class: 'presets__new-preset-title' }, ['New preset']),
      previewTag,
    ]),
    roleGroup,
    createEl('div', { class: 'presets__new-preset-fields' }, [nameInput, descInput, externalKeyInput, tagsInput]),
    promptTextWrap,
    mediaWrap,
    knobsBlock,
    createEl('div', { class: 'preset-edit__buttons' }, [createBtn, cancelBtn]),
  ]);
  formEl.addEventListener('paste', (e) => {
    if (role === 'sampler') return;
    const files = extractDataTransferMediaFiles(e.clipboardData, { acceptMimes: ['image/'] });
    if (!files.length) return;
    e.preventDefault();
    e.stopPropagation();
    mediaStrip.addFiles(files);
  });
  wireElementDropFiles(formEl, {
    dragOverClass: 'preset-edit--dragover',
    onFiles: (files) => { if (role !== 'sampler') mediaStrip.addFiles(files); },
  });

  syncRoleView();
  s.newPresetHost.replaceChildren(formEl);
  s.newPresetHost.hidden = false;
  nameInput.focus();
}

export function toggleNewRecipeForm(ctx) {
  const s = ctx.state;
  if (!s.newRecipeHost.hidden) {
    s.newRecipeHost.hidden = true;
    s.newRecipeHost.replaceChildren();
    return;
  }
  s.newPresetHost.hidden = true;
  s.newPresetHost.replaceChildren();
  const nameInput = createEl('input', {
    type: 'text',
    class: 'input',
    placeholder: 'Recipe name (e.g. Ideogram Cinema)',
    'aria-label': 'New recipe name',
  });
  const compEditor = buildCompositionEditor(s.presets, []);
  const createBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Create recipe']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);

  cancelBtn.addEventListener('click', () => {
    s.newRecipeHost.hidden = true;
    s.newRecipeHost.replaceChildren();
  });

  createBtn.addEventListener('click', async () => {
    const name = nameInput.value.trim();
    const refs = compEditor.getRefs();
    if (!name) { ctx.presetsApi.status('Give the new recipe a name.', true); nameInput.focus(); return; }
    if (!refs.length) { ctx.presetsApi.status('Add at least one preset to the recipe composition.', true); return; }
    createBtn.disabled = true;
    try {
      const created = await api.createPreset({
        name,
        system_prompt: null,
        params: {},
        composition: refs,
      });
      if (!ctx.alive) return;
      s.newRecipeHost.hidden = true;
      s.newRecipeHost.replaceChildren();
      ctx.presetsApi.status(`Recipe "${created.name}" created (${refs.length} step${refs.length === 1 ? '' : 's'}).`);
      await ctx.presetsApi.load();
    } catch (err) {
      if (ctx.alive) {
        ctx.presetsApi.status(`Could not create recipe: ${err.message}`, true);
        createBtn.disabled = false;
      }
    }
  });

  s.newRecipeHost.replaceChildren(
    createEl('h2', { class: 'presets__new-recipe-title' }, ['New composition recipe']),
    nameInput,
    compEditor.el,
    createEl('div', { class: 'preset-edit__buttons' }, [createBtn, cancelBtn]),
  );
  s.newRecipeHost.hidden = false;
  nameInput.focus();
}


// ---------------------------------------------------------------------------
// edit (prompt + knobs), the one overwrite
// ---------------------------------------------------------------------------

const knobRowClass = (meta) => `preset-edit__row${meta.type === 'text' ? ' preset-edit__row--text' : ''}`;

// Settings that act only while thinking runs, hidden only while this preset
// turns thinking off (and holds no value, so nothing it stores is out of
// sight). "Not set" keeps them: a preset that sets only an opener is an
// add-on that leaves the switch to the model or another preset, and resolve
// drops the opener wherever thinking ends up off. Re-checked when Thinking
// changes, not on every keystroke, so clearing the text never pulls the
// field away mid-edit.
const THINKING_GATED_KEYS = ['thinking_prefix'];

function gateOnThinking(rowByKey, controlByKey) {
  const sw = controlByKey.enable_thinking;
  const keys = THINKING_GATED_KEYS.filter((k) => rowByKey[k] && controlByKey[k]);
  if (!sw || !keys.length) return;
  const sync = () => {
    for (const k of keys) {
      rowByKey[k].hidden = sw.el.value === 'false' && !controlByKey[k].el.value.trim();
    }
  };
  sw.el.addEventListener('change', sync);
  sync();
}

export function knobControl(key, meta, value, id) {
  if (meta.type === 'thinking' || meta.type === 'checkbox' || meta.type === 'tristate') {
    const sel = createEl('select', { id, class: 'input' }, [
      createEl('option', { value: '' }, ['not set']),
      createEl('option', { value: 'true' }, ['on']),
      createEl('option', { value: 'false' }, ['off']),
    ]);
    sel.value = value === true ? 'true' : value === false ? 'false' : '';
    return { el: sel, read: () => (sel.value === '' ? null : sel.value === 'true') };
  }
  if (meta.type === 'select') {
    const sel = createEl('select', { id, class: 'input' }, [
      createEl('option', { value: '' }, ['not set']),
      ...meta.options.map((o) => createEl('option', { value: o }, [o])),
    ]);
    sel.value = value ?? '';
    return { el: sel, read: () => sel.value || null };
  }
  if (meta.type === 'text') {
    const area = createEl('textarea', {
      id, class: 'input preset-edit__text', rows: 2, maxLength: meta.maxLength,
      placeholder: 'not set', value: value ?? '',
    });
    return { el: area, read: () => (area.value.trim() ? area.value : null) };
  }
  if (meta.type === 'number') {
    const input = createEl('input', {
      id, class: 'input', type: 'number', min: meta.min, max: meta.max, step: meta.step,
      placeholder: 'not set', value: value ?? '',
    });
    return { el: input, read: () => (input.value.trim() === '' ? null : Number(input.value)) };
  }
  // depth: the level is a word from one model's own template, so there is no
  // list to offer here. A level the target model lacks is removed on Apply.
  const input = createEl('input', {
    id, class: 'input', type: 'text', placeholder: 'not set', value: value ?? '', maxLength: 32,
  });
  return { el: input, read: () => input.value.trim() || null };
}

export function buildEditor(ctx, preset) {
  const openedAt = preset.updated_at;
  const stored = preset.system_prompt || null;
  const storedMode = preset.prompt_mode || 'replace';
  const storedMedia = [...(preset.system_media ?? [])];
  const storedComp = [...(preset.composition ?? [])];
  const storedTags = [...(preset.tags ?? [])];
  const hasDescField = Object.prototype.hasOwnProperty.call(preset, 'description');
  const storedDesc = typeof preset.description === 'string' && preset.description.trim() ? preset.description.trim() : null;
  let draftMedia = [...storedMedia];
  let mediaDirty = false;
  let compDirty = false;
  const compEditor = buildCompositionEditor(ctx.state.presets, storedComp, {
    excludeId: preset.id,
    onChange: (nextRefs) => {
      compDirty = JSON.stringify(nextRefs) !== JSON.stringify(storedComp);
    },
  });

  const promptId = `preset-prompt-${preset.id}`;
  const prompt = createEl('textarea', {
    id: promptId, class: 'input preset-edit__prompt', rows: 6, value: preset.system_prompt ?? '',
    placeholder: 'No system prompt: this preset would carry settings only.',
  });
  prompt.addEventListener('input', () => autoGrow(prompt, 480));
  queueMicrotask(() => autoGrow(prompt, 480));
  const promptValue = () => prompt.value.trim() || null;

  const modeId = `preset-mode-${preset.id}`;
  const modeHelpId = `preset-mode-help-${preset.id}`;
  const modeSelect = createEl('select', {
    id: modeId,
    name: 'prompt_mode',
    class: 'input preset-edit__mode-select',
    'aria-describedby': modeHelpId,
  }, [
    createEl('option', { value: 'replace' }, ['Replace']),
    createEl('option', { value: 'prepend' }, ['Prepend']),
    createEl('option', { value: 'append' }, ['Append']),
  ]);
  modeSelect.value = storedMode;
  const tagsId = `preset-tags-${preset.id}`;
  const tagsInput = createEl('input', {
    id: tagsId,
    type: 'text',
    class: 'input',
    value: storedTags.join(', '),
    placeholder: 'Optional tags (comma-separated), e.g. json, contract',
    'aria-label': 'Preset tags',
  });
  const tagsValue = () => ctx.presetsApi.parseTagsInput(tagsInput.value);

  const descId = `preset-desc-${preset.id}`;
  const descInput = createEl('input', {
    id: descId,
    type: 'text',
    class: 'input',
    value: preset.description ?? '',
    placeholder: 'Short note shown in preset pickers (optional)',
  });
  const descValue = () => descInput.value.trim() || null;

  const modeRow = createEl('div', { class: 'preset-edit__meta' }, [
    createEl('div', { class: 'preset-edit__mode-row' }, [
      createEl('label', { for: descId }, ['Description']),
      descInput,
    ]),
    createEl('div', { class: 'preset-edit__mode-row' }, [
      createEl('label', { for: modeId }, ['Prompt mode']),
      modeSelect,
      createEl('span', { id: modeHelpId, class: 'muted small' }, [
        'How this prompt combines when chained via /v1/presets/resolve.',
      ]),
    ]),
    createEl('div', { class: 'preset-edit__mode-row' }, [
      createEl('label', { for: tagsId }, ['Tags']),
      tagsInput,
    ]),
    preset.external_key
      ? createEl('div', { class: 'preset-edit__key-row muted small' }, [
        'External key: ',
        createEl('code', { class: 'preset-edit__key' }, [preset.external_key]),
      ])
      : null,
  ].filter(Boolean));

  const mediaStrip = createSystemMediaStrip({
    getMedia: () => draftMedia,
    setMedia: (next) => {
      draftMedia = next;
      mediaDirty = true;
    },
    onStatus: (text, isError) => ctx.presetsApi.status(text, isError),
    isAlive: () => ctx.alive,
    fileAriaLabel: `Attach system image to ${preset.name}`,
    addTitle: 'Attach reference image(s) to this preset',
    pasteTitle: 'Paste copied image from clipboard into this preset',
  });

  const readers = {};
  const touched = new Set();
  const rowByKey = {};
  const controlByKey = {};
  const rows = Object.entries(PARAM_META).map(([key, meta]) => {
    const id = `preset-${preset.id}-${key}`;
    const control = knobControl(key, meta, preset.params?.[key] ?? null, id);
    readers[key] = control.read;
    controlByKey[key] = control;
    for (const ev of ['input', 'change']) control.el.addEventListener(ev, () => touched.add(key));
    const helpBtn = createKnobHelpTrigger(meta, { key });
    const labelEl = helpBtn
      ? createEl('span', { class: 'settings-row__label-line' }, [createEl('label', { for: id }, [meta.label]), helpBtn])
      : createEl('label', { for: id }, [meta.label]);
    rowByKey[key] = createEl('div', { class: knobRowClass(meta) }, [
      labelEl,
      control.el,
    ]);
    return rowByKey[key];
  });
  gateOnThinking(rowByKey, controlByKey);
  // The bag the editor would store. It STARTS as what the preset stores and
  // changes only for a control the user actually touched, so an editor opened
  // and saved untouched writes the stored bag back by construction: nothing a
  // browser fills in, defaults or restores into a field can pin a setting
  // nobody chose. A PUT replaces `params` whole, so every stored key rides
  // along, including one this page has no control for.
  const paramsValue = () => {
    const out = {};
    for (const [k, v] of Object.entries(preset.params ?? {})) {
      if (v != null) out[k] = v;
    }
    for (const key of touched) {
      const v = readers[key]();
      if (v != null) out[key] = v; else delete out[key];
    }
    return out;
  };

  const saveBtn = armedConfirm(
    createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, ['Save']),
    async () => {
      if (saveBtn.disabled) return;
      saveBtn.disabled = true;
      try {
        await save(ctx, preset, {
          openedAt,
          system_prompt: promptValue(),
          prompt_mode: modeSelect.value || 'replace',
          tags: tagsValue(),
          ...((hasDescField || descValue() !== null) && descValue() !== storedDesc ? { description: descValue() } : {}),
          ...(mediaDirty ? { system_media: draftMedia } : {}),
          ...(compDirty ? { composition: compEditor.getRefs() } : {}),
          params: paramsValue(),
        });
      } finally {
        if (ctx.alive && saveBtn.isConnected) saveBtn.disabled = false;
      }
    },
    'Remove prompt?',
    // The one write here that can cost typed work with nothing on screen to
    // show for it: emptying a prompt the preset stores.
    () => Boolean(stored && !promptValue()),
    () => JSON.stringify([preset.id, promptValue()]),
  );
  prompt.addEventListener('input', () => saveBtn.disarm());
  const isDirty = () => (
    promptValue() !== stored
    || (modeSelect.value || 'replace') !== storedMode
    || JSON.stringify(tagsValue()) !== JSON.stringify(storedTags)
    || descValue() !== storedDesc
    || mediaDirty
    || compDirty
    || touched.size > 0
  );
  ctx.presetsApi.setEditing(preset.id, true, isDirty);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  // Read the latest preset row from state so a "changed elsewhere" refusal
  // followed by Cancel + Edit again opens on the refreshed row (FB-84).
  cancelBtn.addEventListener('click', () => {
    const latest = ctx.state.presets.find((p) => p.id === preset.id) ?? preset;
    ctx.presetsApi.replaceCard(latest);
  });

  const editorEl = createEl('div', { class: 'preset-edit' }, [
    createEl('label', { for: promptId }, ['System prompt']),
    prompt,
    modeRow,
    mediaStrip.el,
    createEl('div', { class: 'muted small' }, [
      'Empty means this preset carries no prompt: applying it leaves a prompt as it is.',
    ]),
    createEl('details', { class: 'preset-edit__comp-details', open: storedComp.length > 0 }, [
      createEl('summary', { class: 'preset-edit__comp-summary' }, [
        storedComp.length
          ? `Composition recipe (${storedComp.length} linked preset${storedComp.length === 1 ? '' : 's'})`
          : 'Composition recipe (optional — chain other presets live)',
      ]),
      compEditor.el,
    ]),
    createEl('div', { class: 'preset-edit__knobs' }, rows),
    createEl('div', { class: 'muted small' }, [
      'Every setting is offered here. One a model cannot use is removed when the preset is '
      + 'applied to it, and named.',
    ]),
    createEl('div', { class: 'preset-edit__buttons' }, [saveBtn, cancelBtn]),
  ]);
  editorEl.addEventListener('paste', (e) => {
    const files = extractDataTransferMediaFiles(e.clipboardData, { acceptMimes: ['image/'] });
    if (!files.length) return;
    e.preventDefault();
    e.stopPropagation();
    mediaStrip.addFiles(files);
  });
  wireElementDropFiles(editorEl, {
    dragOverClass: 'preset-edit--dragover',
    onFiles: (files) => mediaStrip.addFiles(files),
  });
  return editorEl;
}

async function save(ctx, preset, { openedAt, system_prompt, prompt_mode, tags, description, system_media, composition, params }) {
  try {
    // Re-read FIRST: the write keeps no history, so it must not land on a row
    // that changed after this editor opened on it.
    const fresh = (await ctx.presetsApi.fetchPresets()).find((p) => p.id === preset.id);
    if (!ctx.alive) return;
    if (!fresh) {
      ctx.presetsApi.status(`"${preset.name}" no longer exists: it was deleted elsewhere. `
        + 'Copy anything you need out of the editor, then Cancel.', true);
      return;
    }
    if (fresh.updated_at !== openedAt) {
      // Refresh our cached row so "Cancel and Edit again" opens on the new
      // updated_at instead of failing with the stale timestamp forever (FB-84).
      const idx = ctx.state.presets.findIndex((p) => p.id === preset.id);
      if (idx >= 0) ctx.state.presets[idx] = fresh;
      ctx.presetsApi.status(`"${preset.name}" changed elsewhere since you opened it. Nothing was saved: `
        + 'copy anything you need out of the editor, then Cancel and Edit again.', true);
      return;
    }
    // No `name`: PUT patches only the fields it is given, and re-sending a
    // cached name would revert a rename made on another device.
    const body = { system_prompt, params, prompt_mode };
    if (tags !== undefined) body.tags = tags;
    if (description !== undefined) body.description = description;
    if (system_media !== undefined) body.system_media = system_media;
    if (composition !== undefined) body.composition = composition.length ? composition : null;
    const saved = await api.updatePreset(preset.id, body);
    if (!ctx.alive) return;
    ctx.presetsApi.replaceCard(saved);
    ctx.presetsApi.status(`Preset "${saved.name}" saved.`);
  } catch (err) {
    if (ctx.alive) ctx.presetsApi.status(`Preset save failed: ${err.message}`, true);
  }
}

