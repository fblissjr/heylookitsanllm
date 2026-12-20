// Loom action bar, per-arm recipe popovers, phone switcher, and footer
// extracted from applets/loom/index.js.

import { armedConfirm, createEl } from '../../js/utils.js';
import { nodeText, splitNodeAt, toggleStar, deleteSubtree, getWeaveStats } from './weave.js';
import { availableForkLenses, resolveArmOverride } from './substrates.js';

const SUPPORTS_ANCHOR_POS = typeof CSS !== 'undefined' && CSS.supports?.('position-area: block-end');

export function attachPopoverPositioner(popoverEl, triggerEl, placement = 'below') {
  const anchorName = `--${popoverEl.id}`;
  if (SUPPORTS_ANCHOR_POS) {
    triggerEl.style.anchorName = anchorName;
    popoverEl.style.positionAnchor = anchorName;
    return;
  }
  popoverEl._posTrigger = triggerEl;
  popoverEl._posPlacement = placement;
  if (popoverEl._posBound) return;
  popoverEl._posBound = true;
  popoverEl.addEventListener('beforetoggle', (e) => {
    if (e.newState !== 'open') return;
    requestAnimationFrame(() => {
      const trig = popoverEl._posTrigger;
      if (!trig || !trig.isConnected) return;
      const tr = trig.getBoundingClientRect();
      const pr = popoverEl.getBoundingClientRect();
      const pad = 8;
      let left = tr.left;
      if (left + pr.width > window.innerWidth - pad) {
        left = Math.max(pad, window.innerWidth - pr.width - pad);
      }
      const pl = popoverEl._posPlacement || 'below';
      let top = pl === 'above' ? tr.top - pr.height - 6 : tr.bottom + 4;
      if (top < pad) top = tr.bottom + 4;
      if (top + pr.height > window.innerHeight - pad) {
        top = Math.max(pad, tr.top - pr.height - 6);
      }
      popoverEl.style.position = 'fixed';
      popoverEl.style.margin = '0';
      popoverEl.style.inset = 'auto';
      popoverEl.style.left = `${Math.round(left)}px`;
      popoverEl.style.top = `${Math.round(top)}px`;
    });
  });
}


export function renderActionBar(ctx) {
  const s = ctx.state;
  const activeNode = s.weave.nodes[s.weave.activeId];
  const starred = Boolean(activeNode?.meta?.starred);
  const running = Boolean(s.running);

  // Left group: + Image, Seed, Fork count pill (×1 ×2 ×3), clickable Arm recipe pills
  const addImgBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    disabled: running,
    title: 'Attach an image to the active node',
  }, ['+ Image']);
  addImgBtn.addEventListener('click', () => s.imageInput.click());

  const seedBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    disabled: running,
    title: 'Roll a fresh non-assistant seed entry',
  }, ['🎲 Seed']);
  seedBtn.addEventListener('click', () => ctx.loomApi.startFork({ isSeedRoll: true }));

  const forkSeg = createEl(
    'div',
    { class: 'loom-seg', role: 'group', 'aria-label': 'Fork count' },
    [1, 2, 3].map((n) => {
      const btn = createEl('button', {
        type: 'button',
        class: `loom-seg__btn${s.forkCount === n ? ' loom-seg__btn--active' : ''}`,
        'aria-pressed': String(s.forkCount === n),
        disabled: running,
        dataset: { forkCount: String(n) },
      }, [`×${n}`]);
      btn.addEventListener('click', () => {
        s.forkCount = n;
        renderActionBar(ctx);
        renderArmPopovers(ctx);
      });
      return btn;
    }),
  );

  const armPills = [];
  for (let idx = 1; idx < s.forkCount; idx += 1) {
    const armNum = idx + 1;
    const ov = s.armOverrides[idx - 1] || (s.armOverrides[idx - 1] = { lensId: 'same' });
    const resolved = resolveArmOverride(ov, {
      defaultModelId: s.modelId,
      models: s.models,
      presets: s.presets,
    });
    const isCustom = resolved.recipe !== 'Base';
    const popEl = s.armPopovers[idx - 1];
    const pillBtn = createEl('button', {
      type: 'button',
      class: `loom-arm-pill${isCustom ? ' loom-arm-pill--custom' : ''}`,
      popovertarget: popEl.id,
      disabled: running,
      dataset: { armPill: String(armNum) },
      title: `Configure Arm ${armNum} profile, model, preset, or sampler overrides`,
    }, [`Arm ${armNum}: ${resolved.recipe} ▾`]);
    attachPopoverPositioner(popEl, pillBtn, 'above');
    armPills.push(pillBtn);
  }

  const leftItems = [addImgBtn, seedBtn, forkSeg];
  if (armPills.length) {
    leftItems.push(createEl('div', { class: 'loom-arm-pills' }, armPills));
  }

  // Right group: Star, Split (mid-tail), Reroll, Delete (armedConfirm), primary Fork/Stop
  const rightItems = [];
  if (activeNode) {
    const starBtn = createEl('button', {
      type: 'button',
      class: `btn btn--sm btn--ghost${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-pressed': String(starred),
      title: starred ? 'Unstar active node (s)' : 'Star active node (s)',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', () => {
      toggleStar(s.weave, activeNode.id);
      ctx.loomApi.markWeaveDirty();
      ctx.loomApi.renderAll();
    });
    rightItems.push(starBtn);

    if (!running && nodeText(activeNode).length > 1) {
      const splitTailBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Place caret inside the active prose and click to split mid-sentence',
      }, ['Split']);
      // Prevent blur so selection inside s.tailEl stays readable on click.
      splitTailBtn.addEventListener('mousedown', (e) => e.preventDefault());
      splitTailBtn.addEventListener('click', () => {
        const offset = s.tailEl ? ctx.loomApi.caretOffsetInNode(s.tailEl) : null;
        if (offset === null) {
          ctx.loomApi.showStatus('Place your cursor inside the active prose to split mid-sentence.');
          return;
        }
        const res = splitNodeAt(s.weave, activeNode.id, offset);
        if (!res) {
          ctx.loomApi.showStatus('Move the cursor away from the very start or end to split.');
          return;
        }
        ctx.loomApi.markWeaveDirty();
        ctx.loomApi.renderAll();
        ctx.loomApi.showStatus('Split at cursor — press Fork to branch from here.');
      });
      rightItems.push(splitTailBtn);
    }

    if (!running && activeNode.kind === 'gen' && activeNode.parentId) {
      const rerollBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Generate a fresh sibling from the same parent (reuses prefix cache)',
      }, ['↻ Reroll']);
      rerollBtn.addEventListener('click', () => {
        s.weave.activeId = activeNode.parentId;
        ctx.loomApi.startFork({ isSeedRoll: false, countOverride: 1 });
      });
      rightItems.push(rerollBtn);
    }

    if (!running && activeNode.id !== s.weave.rootId) {
      const delBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        dataset: { action: 'delete-active' },
      }, ['Delete']);
      armedConfirm(
        delBtn,
        () => {
          deleteSubtree(s.weave, activeNode.id);
          ctx.loomApi.markWeaveDirty();
          ctx.loomApi.renderAll();
        },
        'Delete?',
        null,
        () => activeNode.id,
      );
      rightItems.push(delBtn);
    }
  }

  s.forkBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--primary loom-fork-btn',
    title: running ? 'Stop active generation (Esc)' : 'Fork continuation (⌘/Ctrl+Enter)',
  }, [running ? 'Stop' : (s.forkCount > 1 ? `Fork ×${s.forkCount}` : 'Fork')]);
  s.forkBtn.addEventListener('click', () => (s.running ? ctx.loomApi.stopRun() : ctx.loomApi.startFork({ isSeedRoll: false })));
  rightItems.push(s.forkBtn);

  s.actionBarEl.replaceChildren(
    createEl('div', { class: 'loom-actionbar__left' }, leftItems),
    createEl('div', { class: 'loom-actionbar__right' }, rightItems),
  );
}

export function renderArmPopovers(ctx) {
  const s = ctx.state;
  for (let idx = 0; idx < s.armPopovers.length; idx += 1) {
    const popEl = s.armPopovers[idx];
    const armNum = idx + 2;
    const ov = s.armOverrides[idx] || (s.armOverrides[idx] = { lensId: 'same' });
    const targetRow = s.models.find((m) => m.id === (ov.model || s.modelId)) || ctx.loomApi.selectedModelRow();
    const caps = new Set(targetRow?.capabilities || []);
    const lenses = availableForkLenses(targetRow);

    const syncPillLabel = () => {
      const resolved = resolveArmOverride(ov, {
        defaultModelId: s.modelId,
        models: s.models,
        presets: s.presets,
      });
      const pill = s.actionBarEl?.querySelector(`[data-arm-pill="${armNum}"]`);
      if (pill) {
        pill.textContent = `Arm ${armNum}: ${resolved.recipe} ▾`;
        pill.classList.toggle('loom-arm-pill--custom', resolved.recipe !== 'Base');
      }
    };

    const resetBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
    }, ['Reset']);
    resetBtn.addEventListener('click', () => {
      s.armOverrides[idx] = { lensId: 'same' };
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const lensChips = lenses.map((lens) => {
      const active = (ov.lensId || 'same') === lens.id && !ov.presetId;
      const chip = createEl('button', {
        type: 'button',
        class: `loom-lens-chip${active ? ' loom-lens-chip--active' : ''}`,
        title: lens.description,
      }, [lens.label]);
      chip.addEventListener('click', () => {
        ov.lensId = lens.id;
        ov.presetId = '';
        delete ov.temperature;
        delete ov.layer_contrast;
        renderArmPopovers(ctx);
        syncPillLabel();
      });
      return chip;
    });

    const modelSel = createEl('select', { class: 'input', 'aria-label': `Arm ${armNum} model` }, [
      createEl('option', { value: '' }, ['Same as Fork 1']),
      ...s.models.map((m) => createEl('option', { value: m.id, selected: ov.model === m.id }, [m.id])),
    ]);
    modelSel.addEventListener('change', () => {
      ov.model = modelSel.value || '';
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const presetSel = createEl('select', { class: 'input', 'aria-label': `Arm ${armNum} preset` }, [
      createEl('option', { value: '' }, ['None']),
      ...s.presets.map((p) => createEl('option', { value: p.id, selected: ov.presetId === p.id }, [p.name])),
    ]);
    presetSel.addEventListener('change', () => {
      ov.presetId = presetSel.value || '';
      if (ov.presetId) ov.lensId = 'same';
      renderArmPopovers(ctx);
      syncPillLabel();
    });

    const tempInput = createEl('input', {
      class: 'input',
      type: 'number',
      step: '0.05',
      min: '0',
      max: '2',
      placeholder: 'inherit',
      value: ov.temperature ?? '',
    });
    tempInput.addEventListener('input', () => {
      ov.temperature = tempInput.value;
      syncPillLabel();
    });

    const fieldRows = [
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Model']),
        modelSel,
      ]),
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Preset']),
        presetSel,
      ]),
      createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['Temperature']),
        tempInput,
      ]),
    ];

    if (caps.has('layer_contrast')) {
      const dolaInput = createEl('input', {
        class: 'input',
        type: 'number',
        step: '0.1',
        min: '0',
        max: '2',
        placeholder: '0.0 – 2.0',
        value: ov.layer_contrast ?? '',
      });
      dolaInput.addEventListener('input', () => {
        ov.layer_contrast = dolaInput.value;
        syncPillLabel();
      });
      fieldRows.push(createEl('div', { class: 'loom-lens-row' }, [
        createEl('label', {}, ['DoLa contrast']),
        dolaInput,
      ]));
    }

    popEl.replaceChildren(
      createEl('div', { class: 'loom-popover__head' }, [
        createEl('span', {}, [`Arm ${armNum} recipe`]),
        resetBtn,
      ]),
      createEl('div', { class: 'loom-lens-grid' }, lensChips),
      createEl('div', { class: 'loom-lens-fields' }, fieldRows),
    );
  }
}

export function renderPhoneSwitch(ctx) {
  const s = ctx.state;
  const stats = getWeaveStats(s.weave);
  s.phoneWriteBtn.classList.toggle('loom-seg__btn--active', s.phonePane === 'write');
  s.phoneWriteBtn.setAttribute('aria-pressed', String(s.phonePane === 'write'));
  s.phoneExploreBtn.classList.toggle('loom-seg__btn--active', s.phonePane === 'explore');
  s.phoneExploreBtn.setAttribute('aria-pressed', String(s.phonePane === 'explore'));
  s.phoneExploreBtn.textContent = `Explore (${stats.nodeCount})`;
}

export function renderFooter(ctx) {
  const s = ctx.state;
  const stats = getWeaveStats(s.weave);
  const activeNode = s.weave.nodes[s.weave.activeId];

  const statsParts = [
    `${stats.nodeCount} node${stats.nodeCount === 1 ? '' : 's'}`,
    `${stats.branchPoints} fork${stats.branchPoints === 1 ? '' : 's'}`,
  ];
  if (stats.starredCount) statsParts.push(`${stats.starredCount} ★`);
  if (stats.imageCount) statsParts.push(`${stats.imageCount} img`);
  s.footerStatsEl.textContent = statsParts.join(' · ');

  if (s.weavesStatsEl) {
    s.weavesStatsEl.textContent = `${stats.nodeCount} node${stats.nodeCount === 1 ? '' : 's'}`;
  }

  const tel = [];
  if (activeNode?.arm?.model) tel.push(ctx.loomApi.shortModelName(activeNode.arm.model));
  const u = activeNode?.meta?.usage;
  if (u?.cached_tokens) {
    tel.push(u.prompt_tokens ? `${u.cached_tokens}/${u.prompt_tokens} cached` : `${u.cached_tokens} cached`);
  }
  if (u?.tps) tel.push(`${u.tps} tok/s`);
  s.footerTelemetryEl.textContent = tel.length ? `· ${tel.join(' · ')}` : '';
}

