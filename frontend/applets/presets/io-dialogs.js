// Presets export helpers and Import/Diff review dialog extracted from
// applets/presets/index.js.

import { api } from '../../js/api.js';
import { armedConfirm, createEl, downloadBlob } from '../../js/utils.js';
import { planImport } from '../../js/preset-io.js';

// ---------------------------------------------------------------------------
// export (single & bulk, JSON & Markdown)
// ---------------------------------------------------------------------------

function triggerDownload(filename, content, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  downloadBlob(blob, filename);
}

async function downloadPresetExport(ctx, { format, preset = null }) {
  try {
    const { blob, filename } = await api.exportPresets({
      format,
      id: preset?.id ?? null,
    }, { signal: ctx.signal });
    if (!ctx.alive) return;
    triggerDownload(filename, blob);
    if (preset) {
      const note = format === 'md' && preset.system_media?.length
        ? ' (system images require JSON export).'
        : '.';
      ctx.presetsApi.status(`Exported "${preset.name}" as ${filename}${note}`);
    } else {
      const count = ctx.state.presets.length;
      const fmtLabel = format === 'md' ? 'Markdown' : 'JSON';
      ctx.presetsApi.status(count === 1
        ? `Exported "${ctx.state.presets[0].name}" as ${filename}.`
        : `Exported ${count} ${fmtLabel} files in ${filename}.`);
    }
  } catch (err) {
    if (ctx.alive && err?.name !== 'AbortError') {
      ctx.presetsApi.status(`Export failed: ${err.message}`, true);
    }
  }
}

export function exportSingle(ctx, preset, format) {
  downloadPresetExport(ctx, { format, preset });
}

export function exportAllJson(ctx) {
  if (!ctx.state.presets.length) return;
  downloadPresetExport(ctx, { format: 'json' });
}

export function exportAllMarkdown(ctx) {
  if (!ctx.state.presets.length) return;
  downloadPresetExport(ctx, { format: 'md' });
}


export function formatParamVal(val) {
  return typeof val === 'string' ? val : JSON.stringify(val);
}

function buildDiffBlock(item) {
  const children = [
    createEl('div', { class: 'preset-diff__head' }, [
      createEl('strong', {}, [item.incoming.name]),
      createEl('span', { class: 'preset-card__tag' }, [item.changed ? 'changed' : 'unchanged']),
    ]),
  ];

  if (!item.changed) {
    children.push(createEl('div', { class: 'muted small' }, ['No differences from the stored preset.']));
    return createEl('section', { class: 'preset-diff' }, children);
  }

  if (item.promptModeChanged) {
    const oldMode = item.existing?.prompt_mode || 'replace';
    const newMode = item.incoming.prompt_mode || 'replace';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Prompt mode']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldMode}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newMode}`]),
      ]),
    );
  }

  if (item.paramDiffs.length) {
    const rows = item.paramDiffs.map((d) => {
      if (d.kind === 'added') {
        return createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${d.key}: ${formatParamVal(d.after)}`,
        ]);
      }
      if (d.kind === 'removed') {
        return createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${d.key}: ${formatParamVal(d.before)}`,
        ]);
      }
      return createEl('div', { class: 'preset-diff__pair' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${d.key}: ${formatParamVal(d.before)}`,
        ]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${d.key}: ${formatParamVal(d.after)}`,
        ]),
      ]);
    });
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Settings']),
      createEl('div', { class: 'preset-diff__code' }, rows),
    );
  }

  if (item.promptChanged) {
    const label = !item.existing.system_prompt
      ? 'System prompt (added)'
      : !item.incoming.system_prompt
        ? 'System prompt (removed — becomes settings only)'
        : 'System prompt';
    const lines = item.promptDiff.map((line) => {
      const prefix = line.type === 'add' ? '+ ' : line.type === 'del' ? '- ' : line.type === 'hunk' ? '' : '  ';
      const cls = line.type === 'add'
        ? 'preset-diff__line preset-diff__line--add'
        : line.type === 'del'
          ? 'preset-diff__line preset-diff__line--del'
          : line.type === 'hunk'
            ? 'preset-diff__line preset-diff__line--hunk'
            : 'preset-diff__line';
      return createEl('div', { class: cls }, [`${prefix}${line.text}`]);
    });
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, [label]),
      createEl('div', { class: 'preset-diff__code' }, lines),
    );
  }

  if (item.mediaChanged) {
    const oldN = item.existing?.system_media?.length ?? 0;
    const newN = item.incoming.system_media?.length ?? 0;
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['System media']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [
          `- ${oldN} image${oldN === 1 ? '' : 's'}`,
        ]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [
          `+ ${newN} image${newN === 1 ? '' : 's'}`,
        ]),
      ]),
    );
  }

  if (item.compositionChanged) {
    const oldComp = (item.existing?.composition ?? []).join(' → ') || '(none)';
    const newComp = (item.incoming.composition ?? []).join(' → ') || '(none)';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Composition']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldComp}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newComp}`]),
      ]),
    );
  }

  if (item.descriptionChanged) {
    const oldDesc = item.existing?.description || '(none)';
    const newDesc = item.incoming.description || '(none)';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Description']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldDesc}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newDesc}`]),
      ]),
    );
  }

  if (item.tagsChanged) {
    const oldTags = (item.existing?.tags ?? []).map((t) => `#${t}`).join(' ') || '(none)';
    const newTags = (item.incoming.tags ?? []).map((t) => `#${t}`).join(' ') || '(none)';
    children.push(
      createEl('div', { class: 'preset-diff__label small muted' }, ['Tags']),
      createEl('div', { class: 'preset-diff__code' }, [
        createEl('div', { class: 'preset-diff__line preset-diff__line--del' }, [`- ${oldTags}`]),
        createEl('div', { class: 'preset-diff__line preset-diff__line--add' }, [`+ ${newTags}`]),
      ]),
    );
  }

  return createEl('section', { class: 'preset-diff' }, children);
}

export async function handleImportFiles(ctx, files) {
  let parsed;
  try {
    parsed = await api.importPresets(files, { dryRun: true }, { signal: ctx.signal });
  } catch (err) {
    if (ctx.alive && err?.name !== 'AbortError') ctx.presetsApi.status(`Import failed: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;
  const incoming = parsed?.presets ?? [];

  let fresh;
  try {
    fresh = await ctx.presetsApi.fetchPresets();
  } catch (err) {
    if (ctx.alive) ctx.presetsApi.status(`Could not check existing presets: ${err.message}`, true);
    return;
  }
  if (!ctx.alive) return;

  const plan = planImport(incoming, fresh);
  openImportDialog(ctx, plan);
}

export function openImportDialog(ctx, plan, { source = 'import', assistantText = '' } = {}) {
  const dialog = ctx.state.importDialog;
  const close = () => { if (dialog.open) dialog.close(); };
  const isAssist = source === 'assist';

  const single = plan.items.length === 1;
  const titleText = isAssist
    ? (single ? 'Review proposed preset edit' : `Review ${plan.items.length} proposed preset edits`)
    : (single
      ? (plan.items[0].existing ? 'Preset already exists' : 'Import preset')
      : `Import ${plan.items.length} presets`);

  const closeBtn = createEl('button', {
    type: 'button', class: 'btn btn--ghost btn--sm', 'aria-label': 'Close import dialog',
  }, ['Close']);
  closeBtn.addEventListener('click', close);

  const head = createEl('header', { class: 'preset-import__head' }, [
    createEl('h2', { id: 'preset-import-title' }, [titleText]),
    closeBtn,
  ]);

  const bodyChildren = [];
  if (isAssist && assistantText) {
    bodyChildren.push(createEl('p', { class: 'preset-import__note muted small' }, [assistantText]));
  }
  const footerBtns = [];
  let diffsWrap = null;

  const removesAnyPrompt = plan.existingItems.some(
    (it) => it.changed && Boolean(it.existing?.system_prompt) && !it.incoming.system_prompt,
  );

  const runApply = async (includeExisting, triggerBtn) => {
    for (const b of footerBtns) b.disabled = true;
    const prevLabel = triggerBtn.textContent;
    triggerBtn.textContent = isAssist ? 'Applying…' : 'Importing…';
    const result = await applyImportPlan(ctx, plan, { includeExisting, label: isAssist ? 'Apply' : 'Import' });
    if (!ctx.alive) return;
    close();
    reconcileAppliedPresets(ctx, result.createdPresets, result.updatedPresets);
    if (result.errors.length) {
      ctx.presetsApi.status(`${result.summary} Failed: ${result.errors.join('; ')}`, true);
    } else {
      ctx.presetsApi.status(result.summary);
    }
    triggerBtn.textContent = prevLabel;
  };

  if (single) {
    const item = plan.items[0];
    if (!item.existing) {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note' }, [
          `New preset "${item.incoming.name}".`,
        ]),
        item.incoming.description
          ? createEl('p', { class: 'preset-card__desc muted small' }, [item.incoming.description])
          : null,
        createEl('div', { class: 'preset-card__knobs muted small' }, [ctx.presetsApi.knobSummary(item.incoming.params)]),
        item.incoming.system_prompt
          ? createEl('div', { class: 'preset-card__prompt' }, [item.incoming.system_prompt])
          : createEl('div', { class: 'preset-card__prompt preset-card__prompt--none' }, [
            'Carries no system prompt (settings only).',
          ]),
      );
      const importBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
        isAssist ? 'Create preset' : 'Import preset',
      ]);
      importBtn.addEventListener('click', () => runApply(true, importBtn));
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(importBtn, cancelBtn);
    } else {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note' }, [
          item.changed
            ? `"${item.incoming.name}" already exists. Review the before/after diff below before overwriting.`
            : `"${item.incoming.name}" already exists and has no differences.`,
        ]),
        buildDiffBlock(item),
      );
      if (item.changed) {
        const overwriteBtn = armedConfirm(
          createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
            isAssist ? 'Apply change' : 'Overwrite preset',
          ]),
          () => runApply(true, overwriteBtn),
          'Remove prompt?',
          // Arm before overwriting a stored prompt with null (FB-86).
          () => removesAnyPrompt,
          () => item.existing.id,
        );
        const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
        cancelBtn.addEventListener('click', close);
        footerBtns.push(overwriteBtn, cancelBtn);
      } else {
        const okBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Close']);
        okBtn.addEventListener('click', close);
        footerBtns.push(okBtn);
      }
    }
  } else {
    // Bulk import / assist: list New vs Already exist with per-preset selection
    // checkboxes so individual proposals can be kept or skipped before applying.
    const checkedNames = new Set(
      plan.items
        .filter((it) => !it.existing || it.changed)
        .map((it) => it.incoming.name),
    );
    const makeSelectableItem = (it, badgeEl) => {
      const actionable = !it.existing || it.changed;
      const cb = createEl('input', {
        type: 'checkbox',
        checked: actionable,
        disabled: !actionable,
        'aria-label': `Include ${it.incoming.name}`,
      });
      cb.addEventListener('change', () => {
        if (cb.checked) checkedNames.add(it.incoming.name);
        else checkedNames.delete(it.incoming.name);
        syncBulkButtons();
      });
      const left = createEl('label', { class: 'preset-import__check' }, [
        cb,
        createEl('span', {}, [it.incoming.name]),
      ]);
      return createEl('li', {}, [left, badgeEl]);
    };

    const selectedPlan = () => {
      const items = plan.items.filter((it) => checkedNames.has(it.incoming.name));
      return {
        items,
        newItems: items.filter((i) => !i.existing),
        existingItems: items.filter((i) => i.existing),
        changedExistingItems: items.filter((i) => i.existing && i.changed),
        unchangedExistingItems: items.filter((i) => i.existing && !i.changed),
      };
    };

    const runSelectedApply = async (includeExisting, triggerBtn) => {
      const subPlan = selectedPlan();
      for (const b of footerBtns) b.disabled = true;
      const prevLabel = triggerBtn.textContent;
      triggerBtn.textContent = isAssist ? 'Applying…' : 'Importing…';
      const result = await applyImportPlan(ctx, subPlan, { includeExisting, label: isAssist ? 'Apply' : 'Import' });
      if (!ctx.alive) return;
      close();
      reconcileAppliedPresets(ctx, result.createdPresets, result.updatedPresets);
      if (result.errors.length) {
        ctx.presetsApi.status(`${result.summary} Failed: ${result.errors.join('; ')}`, true);
      } else {
        ctx.presetsApi.status(result.summary);
      }
      triggerBtn.textContent = prevLabel;
    };

    if (plan.newItems.length) {
      bodyChildren.push(
        createEl('div', { class: 'preset-import__group' }, [
          createEl('div', { class: 'preset-import__group-title' }, [`New (${plan.newItems.length})`]),
          createEl('ul', { class: 'preset-import__list' }, plan.newItems.map((it) =>
            makeSelectableItem(it, createEl('span', { class: 'preset-card__tag preset-import__badge--new' }, ['new'])))),
        ]),
      );
    }
    if (plan.existingItems.length) {
      bodyChildren.push(
        createEl('div', { class: 'preset-import__group' }, [
          createEl('div', { class: 'preset-import__group-title' }, [`Already exist (${plan.existingItems.length})`]),
          createEl('ul', { class: 'preset-import__list' }, plan.existingItems.map((it) =>
            makeSelectableItem(it, createEl('span', { class: 'preset-card__tag' }, [it.changed ? 'exists · changed' : 'exists · unchanged'])))),
        ]),
      );
    }

    let applyPrimaryBtn = null;
    let newOnlyBtn = null;
    const syncBulkButtons = () => {
      const sub = selectedPlan();
      const nAll = sub.items.length;
      if (applyPrimaryBtn) {
        applyPrimaryBtn.disabled = nAll === 0;
        applyPrimaryBtn.disarm?.();
        if (plan.existingItems.length) {
          applyPrimaryBtn.textContent = isAssist
            ? `Apply selected (${nAll})`
            : (nAll === plan.items.length ? 'Import and apply' : `Import selected (${nAll})`);
        } else {
          applyPrimaryBtn.textContent = `${isAssist ? 'Create' : 'Import'} ${nAll} preset${nAll === 1 ? '' : 's'}`;
        }
      }
      if (newOnlyBtn) {
        newOnlyBtn.disabled = sub.newItems.length === 0;
      }
    };

    if (plan.existingItems.length) {
      bodyChildren.push(
        createEl('p', { class: 'preset-import__note muted small' }, [
          'Uncheck any preset you want to skip, inspect all diffs below, or apply now.',
        ]),
      );
      let diffsRendered = isAssist;
      diffsWrap = createEl('div', { class: 'preset-import__diffs', hidden: !isAssist },
        isAssist ? plan.existingItems.map((it) => buildDiffBlock(it)) : []);
      bodyChildren.push(diffsWrap);

      const toggleDiffsBtn = createEl('button', {
        type: 'button', class: 'btn btn--sm', 'aria-expanded': String(isAssist),
      }, [isAssist ? 'Hide combined diffs' : 'View combined diffs']);
      toggleDiffsBtn.addEventListener('click', () => {
        const show = diffsWrap.hidden;
        if (show && !diffsRendered) {
          diffsRendered = true;
          diffsWrap.replaceChildren(...plan.existingItems.map((it) => buildDiffBlock(it)));
        }
        diffsWrap.hidden = !show;
        toggleDiffsBtn.setAttribute('aria-expanded', String(show));
        toggleDiffsBtn.textContent = show ? 'Hide combined diffs' : 'View combined diffs';
      });

      applyPrimaryBtn = armedConfirm(
        createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
          isAssist ? `Apply selected (${checkedNames.size})` : 'Import and apply',
        ]),
        () => runSelectedApply(true, applyPrimaryBtn),
        'Remove stored prompt(s)?',
        () => selectedPlan().changedExistingItems.some(
          (it) => Boolean(it.existing?.system_prompt) && !it.incoming.system_prompt,
        ),
        () => [...checkedNames].sort().join(','),
      );

      footerBtns.push(toggleDiffsBtn, applyPrimaryBtn);
      if (plan.newItems.length) {
        newOnlyBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Import new only']);
        newOnlyBtn.addEventListener('click', () => runSelectedApply(false, newOnlyBtn));
        footerBtns.push(newOnlyBtn);
      }
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(cancelBtn);
    } else {
      applyPrimaryBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--primary' }, [
        `${isAssist ? 'Create' : 'Import'} ${plan.newItems.length} presets`,
      ]);
      applyPrimaryBtn.addEventListener('click', () => runSelectedApply(true, applyPrimaryBtn));
      const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
      cancelBtn.addEventListener('click', close);
      footerBtns.push(applyPrimaryBtn, cancelBtn);
    }
    syncBulkButtons();
  }

  const box = createEl('div', { class: 'preset-import__box' }, [
    head,
    createEl('div', { class: 'preset-import__body' }, bodyChildren),
    createEl('footer', { class: 'preset-import__foot' }, footerBtns),
  ]);
  dialog.replaceChildren(box);
  ctx.state.importDialogHandle.show();
}

// Update only the cards affected by an import/assist so open editors on
// unrelated cards keep their typed drafts (FB-85).
function reconcileAppliedPresets(ctx, createdPresets, updatedPresets) {
  const s = ctx.state;
  if (!createdPresets.length && !updatedPresets.length) return;
  if (s.listEl.querySelector('.empty-state')) s.listEl.replaceChildren();
  for (const saved of updatedPresets) {
    if (s.cards.has(saved.id)) ctx.presetsApi.replaceCard(saved);
    else {
      s.presets.push(saved);
      s.listEl.append(ctx.presetsApi.buildCard(saved));
    }
  }
  for (const created of createdPresets) {
    s.presets.push(created);
    s.listEl.append(ctx.presetsApi.buildCard(created));
  }
  ctx.presetsApi.updateToolbar();
  ctx.presetsApi.renderFilterBar();
  ctx.presetsApi.applyFilter();
}

async function applyImportPlan(ctx, plan, { includeExisting, label = 'Import' }) {
  let created = 0;
  let updated = 0;
  let unchanged = 0;
  let skipped = 0;
  const errors = [];
  const createdPresets = [];
  const updatedPresets = [];

  // Re-read before overwriting existing rows so a preset edited elsewhere
  // while the dialog was open is never clobbered silently (FB-86).
  let freshById = null;
  if (includeExisting && plan.changedExistingItems.length) {
    try {
      const fresh = await ctx.presetsApi.fetchPresets();
      freshById = new Map(fresh.map((p) => [p.id, p]));
    } catch {
      freshById = null;
    }
  }

  for (const item of plan.items) {
    if (!ctx.alive) break;
    try {
      if (!item.existing) {
        const createdRow = await api.createPreset({
          name: item.incoming.name,
          ...(item.incoming.description
            ? { description: item.incoming.description }
            : {}),
          system_prompt: item.incoming.system_prompt,
          params: item.incoming.params,
          ...(item.incoming.prompt_mode
            ? { prompt_mode: item.incoming.prompt_mode }
            : {}),
          ...(item.incoming.external_key
            ? { external_key: item.incoming.external_key }
            : {}),
          ...(item.incoming.system_media !== undefined
            ? { system_media: item.incoming.system_media }
            : {}),
          ...(item.incoming.composition !== undefined
            ? { composition: item.incoming.composition }
            : {}),
          ...(item.incoming.tags?.length
            ? { tags: item.incoming.tags }
            : {}),
        });
        createdPresets.push(createdRow);
        created += 1;
      } else if (!includeExisting) {
        skipped += 1;
      } else if (!item.changed) {
        unchanged += 1;
      } else {
        if (freshById) {
          const current = freshById.get(item.existing.id);
          if (!current) {
            errors.push(`${item.incoming.name}: deleted elsewhere while reviewing`);
            continue;
          }
          if (current.updated_at !== item.existing.updated_at) {
            errors.push(`${item.incoming.name}: changed elsewhere while reviewing`);
            continue;
          }
        }
        const savedRow = await api.updatePreset(item.existing.id, {
          ...(item.incoming.description !== undefined
            ? { description: item.incoming.description }
            : {}),
          system_prompt: item.incoming.system_prompt,
          params: item.incoming.params,
          ...(item.incoming.external_key && !item.existing.external_key
            ? { external_key: item.incoming.external_key }
            : {}),
          ...(item.incoming.prompt_mode !== undefined
            ? { prompt_mode: item.incoming.prompt_mode }
            : {}),
          ...(item.incoming.system_media !== undefined
            ? { system_media: item.incoming.system_media }
            : {}),
          ...(item.incoming.composition !== undefined
            ? { composition: item.incoming.composition?.length ? item.incoming.composition : null }
            : {}),
          ...(item.incoming.tags !== undefined
            ? { tags: item.incoming.tags }
            : {}),
        });
        updatedPresets.push(savedRow);
        updated += 1;
      }
    } catch (err) {
      errors.push(`${item.incoming.name}: ${err.message}`);
    }
  }

  if (created || updated) ctx.server?.invalidatePresets?.();
  const parts = [];
  if (created) parts.push(`${created} created`);
  if (updated) parts.push(`${updated} updated`);
  if (unchanged) parts.push(`${unchanged} unchanged`);
  if (skipped) parts.push(`${skipped} skipped`);
  const summary = parts.length ? `${label} complete: ${parts.join(', ')}.` : 'Nothing changed.';
  return { summary, errors, createdPresets, updatedPresets };
}
