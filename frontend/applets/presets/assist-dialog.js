// AI Preset Assist streaming dialog extracted from applets/presets/index.js.

import { createEl, autoGrow } from '../../js/utils.js';
import { createModelPicker } from '../../core/ui/model-picker.js';
import { planImport } from '../../js/preset-io.js';
import { runPresetAssist, streamAnthropicMessage, toolCapableModels } from '../../js/preset-assist.js';

export async function openAssistDialog(ctx) {
  const s = ctx.state;
  const dialog = s.assistDialog;
  const close = () => {
    s.assistAbort?.abort();
    s.assistAbort = null;
    if (dialog.open) dialog.close();
  };

  let models = [];
  let freshPresets = s.presets;
  try {
    const [modelRows, pRes] = await Promise.all([
      ctx.server.getModels({ signal: ctx.signal }),
      ctx.presetsApi.fetchPresets({ force: false }),
    ]);
    if (!ctx.alive) return;
    models = toolCapableModels(modelRows);
    freshPresets = pRes;
  } catch (err) {
    if (ctx.alive) ctx.presetsApi.status(`Could not open preset assistant: ${err.message}`, true);
    return;
  }

  const closeBtn = createEl('button', {
    type: 'button', class: 'btn btn--ghost btn--sm', 'aria-label': 'Close preset assistant',
  }, ['Close']);
  closeBtn.addEventListener('click', close);

  const head = createEl('header', { class: 'preset-import__head' }, [
    createEl('h2', { id: 'preset-assist-title' }, ['Assist with AI']),
    closeBtn,
  ]);

  const modelSelectId = 'preset-assist-model';
  const modelPicker = createModelPicker({
    attrs: { id: modelSelectId, class: 'input' },
    filter: (m) => !m?.engine?.embedding && !m?.engine?.audio,
    sort: (a, b) => Number(Boolean(b?.capabilities?.includes('tools'))) - Number(Boolean(a?.capabilities?.includes('tools'))),
    formatOption: (m) => (m?.capabilities?.includes('tools') ? m.id : `${m.id} (no tool support detected)`),
    emptyLabel: 'No generative models available',
    signal: ctx.signal,
    autoSubscribe: false,
  });
  const modelSelect = modelPicker.el;
  modelPicker.setModels(models);
  const modelHint = createEl('div', { class: 'muted small' });
  const syncModelHint = () => {
    const chosen = models.find((m) => m.id === modelSelect.value);
    if (!chosen) {
      modelHint.textContent = 'Load or configure a tool-capable model first.';
    } else if (!chosen.supportsTools) {
      modelHint.textContent = 'This model\'s chat template did not advertise tool calling; /v1/messages may refuse it.';
    } else {
      modelHint.textContent = 'Uses /v1/messages tool calling. Nothing is saved until you review and confirm the diff.';
    }
  };
  modelSelect.addEventListener('change', syncModelHint);
  syncModelHint();

  const selectedNames = new Set();
  const checkboxes = freshPresets.map((p) => {
    const cb = createEl('input', { type: 'checkbox', value: p.name });
    cb.addEventListener('change', () => {
      if (cb.checked) selectedNames.add(p.name);
      else selectedNames.delete(p.name);
      syncTargetCount();
    });
    return { cb, label: createEl('label', { class: 'preset-assist__target' }, [cb, createEl('span', {}, [p.name])]) };
  });

  const targetCountEl = createEl('span', { class: 'muted small' });
  const syncTargetCount = () => {
    if (!freshPresets.length) {
      targetCountEl.textContent = 'No saved presets yet (the assistant can still propose new ones).';
    } else if (!selectedNames.size) {
      targetCountEl.textContent = `All ${freshPresets.length} presets visible to the model (check specific ones to narrow scope).`;
    } else {
      targetCountEl.textContent = `${selectedNames.size} of ${freshPresets.length} selected.`;
    }
  };
  syncTargetCount();

  const selectAllBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Select all']);
  selectAllBtn.addEventListener('click', () => {
    for (const { cb } of checkboxes) { cb.checked = true; selectedNames.add(cb.value); }
    syncTargetCount();
  });
  const clearSelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear']);
  clearSelBtn.addEventListener('click', () => {
    for (const { cb } of checkboxes) cb.checked = false;
    selectedNames.clear();
    syncTargetCount();
  });

  const instructionId = 'preset-assist-instruction';
  const instructionEl = createEl('textarea', {
    id: instructionId,
    class: 'input preset-assist__instruction',
    rows: 5,
    placeholder: 'Describe the wording or settings change — e.g. "Weave this paragraph into each selected preset\'s system prompt naturally, matching its formatting and casing:\n\n..."',
  });
  instructionEl.addEventListener('input', () => autoGrow(instructionEl, 320));

  const progressEl = createEl('div', { class: 'preset-assist__progress small muted', role: 'status', 'aria-live': 'polite' });

  const runBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--primary',
    disabled: !models.length,
  }, ['Draft edits']);
  const cancelBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Cancel']);
  cancelBtn.addEventListener('click', close);

  runBtn.addEventListener('click', async () => {
    const instruction = instructionEl.value.trim();
    if (!instruction) {
      progressEl.textContent = 'Enter an instruction first.';
      instructionEl.focus();
      return;
    }
    const model = modelSelect.value;
    if (!model) {
      progressEl.textContent = 'Choose a model first.';
      return;
    }

    s.assistAbort?.abort();
    const ac = ctx.linkedController();
    s.assistAbort = ac;
    runBtn.disabled = true;
    modelSelect.disabled = true;
    instructionEl.disabled = true;
    runBtn.textContent = 'Working…';
    progressEl.textContent = 'Contacting model…';

    const paintAssistProgress = ctx.throttleTime((text) => {
      if (ctx.alive) progressEl.textContent = text;
    }, 250);

    try {
      const result = await runPresetAssist({
        streamMessage: (body, opts) => streamAnthropicMessage(body, opts),
        model,
        instruction,
        presets: freshPresets,
        targetNames: [...selectedNames],
        signal: ac.signal,
        onProgress: (ev) => {
          if (!ctx.alive) return;
          const stagedNote = ev.stagedCount ? ` (${ev.stagedCount} staged)` : '';
          if (ev.phase === 'thinking') {
            paintAssistProgress.cancel();
            progressEl.textContent = `Turn ${ev.turn}: waiting for model${stagedNote}…`;
          } else if (ev.phase === 'stream') {
            if (ev.deltaKind === 'thinking') {
              paintAssistProgress(`Turn ${ev.turn}: thinking (${ev.chars} chars)${stagedNote}…`);
            } else if (ev.deltaKind === 'tool_start' || ev.deltaKind === 'tool_json') {
              paintAssistProgress(`Turn ${ev.turn}: drafting ${ev.toolName || 'tool'}${ev.chars ? ` (${ev.chars} chars)` : ''}${stagedNote}…`);
            } else if (ev.deltaKind === 'text') {
              paintAssistProgress(`Turn ${ev.turn}: writing summary (${ev.chars} chars)${stagedNote}…`);
            }
          } else if (ev.phase === 'tool') {
            paintAssistProgress.cancel();
            progressEl.textContent = `Turn ${ev.turn}: ${ev.summary} (${ev.stagedCount} staged)…`;
          }
        },
      });
      paintAssistProgress.cancel();
      if (!ctx.alive) return;
      s.assistAbort = null;
      if (!result.proposals.length) {
        progressEl.textContent = result.assistantText
          ? `Model made no preset edits: ${result.assistantText}`
          : 'Model finished without proposing any preset changes.';
        runBtn.disabled = false;
        modelSelect.disabled = false;
        instructionEl.disabled = false;
        runBtn.textContent = 'Draft edits';
        return;
      }
      if (dialog.open) dialog.close();
      const latestPresets = await ctx.presetsApi.fetchPresets({ force: false }).catch(() => freshPresets);
      if (!ctx.alive) return;
      const plan = planImport(result.proposals, latestPresets);
      ctx.presetsApi.openImportDialog(plan, { source: 'assist', assistantText: result.assistantText });
    } catch (err) {
      if (!ctx.alive) return;
      s.assistAbort = null;
      progressEl.textContent = err?.name === 'AbortError'
        ? 'Cancelled.'
        : `Assistant failed: ${err.message}`;
      runBtn.disabled = false;
      modelSelect.disabled = false;
      instructionEl.disabled = false;
      runBtn.textContent = 'Draft edits';
    }
  });

  const bodyChildren = [
    createEl('div', { class: 'preset-assist__field' }, [
      createEl('label', { for: modelSelectId }, ['Model']),
      modelSelect,
      modelHint,
    ]),
  ];
  if (checkboxes.length) {
    bodyChildren.push(createEl('div', { class: 'preset-assist__field' }, [
      createEl('div', { class: 'preset-assist__target-head' }, [
        createEl('span', { class: 'preset-diff__label small' }, ['Target presets (optional)']),
        createEl('div', { class: 'preset-assist__target-btns' }, [selectAllBtn, clearSelBtn]),
      ]),
      createEl('div', { class: 'preset-assist__targets' }, checkboxes.map((c) => c.label)),
      targetCountEl,
    ]));
  }
  bodyChildren.push(
    createEl('div', { class: 'preset-assist__field' }, [
      createEl('label', { for: instructionId }, ['Instruction']),
      instructionEl,
    ]),
    progressEl,
  );

  const box = createEl('div', { class: 'preset-import__box' }, [
    head,
    createEl('div', { class: 'preset-import__body' }, bodyChildren),
    createEl('footer', { class: 'preset-import__foot' }, [runBtn, cancelBtn]),
  ]);
  dialog.replaceChildren(box);
  ctx.state.assistDialogHandle.show();
  if (ctx.shell.isFinePointer()) {
    queueMicrotask(() => instructionEl.focus());
  }
}

