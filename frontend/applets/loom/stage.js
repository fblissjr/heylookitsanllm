// Collapsible Visual & Reticle Stage docked at the top of the /loom Left Pane.
// Takes 0px when no images are attached along the active path.

import { createEl } from '../../js/utils.js';
import { getPath } from './weave.js';

const CIRCLED_NUMS = ['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨'];

export function collectPathImages(weave) {
  const path = getPath(weave, weave.activeId);
  const items = [];
  const missing = [];
  for (const node of path) {
    (node.blocks || []).forEach((block, blockIdx) => {
      if (block.type !== 'image') return;
      const entry = weave.media?.[block.blobRef];
      if (!entry) {
        missing.push({ nodeId: node.id, blobRef: block.blobRef });
        return;
      }
      items.push({
        key: `${node.id}:${blockIdx}`,
        nodeId: node.id,
        blockIdx,
        block,
        entry,
        isAncestor: node.id !== weave.activeId,
      });
    });
  }
  return { items, missing };
}

export function renderVisualStage(containerEl, splitterEl, {
  weave,
  activeImageKey,
  stageMode = 'split', // 'split' | 'strip' | 'full'
  attachReticleCrops = true,
  running = false,
  onSelectImage,
  onSetStageMode,
  onToggleCrops,
  onAddImageClick,
  onAddReticle,
  onRemoveReticle,
  onToggleRole,
  onRemoveImage,
  onRiffOnPin,
  onClearMissing,
}) {
  const { items, missing } = collectPathImages(weave);
  const hasContent = items.length > 0 || missing.length > 0;
  containerEl.hidden = !hasContent;
  if (splitterEl) splitterEl.hidden = !hasContent || stageMode !== 'split';

  if (!hasContent) {
    containerEl.replaceChildren();
    return { selectedKey: null, count: 0 };
  }

  containerEl.classList.toggle('loom-stage-dock--strip', stageMode === 'strip');
  containerEl.classList.toggle('loom-stage-dock--full', stageMode === 'full');

  const selected = items.find((it) => it.key === activeImageKey) || items[items.length - 1] || null;
  const barLeft = [];
  const barRight = [];

  if (selected) {
    const roleBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      title: selected.block.role === 'prior'
        ? 'Vibe (visual atmosphere/style prior) — click to switch to Scene'
        : 'Scene (literal visual anchor) — click to switch to Vibe prior',
    }, [selected.block.role === 'prior' ? 'Vibe' : 'Scene']);
    roleBtn.addEventListener('click', () => {
      onToggleRole?.(selected.nodeId, selected.blockIdx, selected.block.role === 'prior' ? 'scene' : 'prior');
    });
    barLeft.push(roleBtn);

    const cropCheck = createEl('input', { type: 'checkbox', checked: attachReticleCrops });
    cropCheck.addEventListener('change', () => onToggleCrops?.(cropCheck.checked));
    barLeft.push(
      createEl('label', { style: 'display: inline-flex; align-items: center; gap: 4px; cursor: pointer; font-size: var(--text-xs);' }, [
        cropCheck,
        'Crops',
      ]),
    );

    const pins = selected.block.reticles || [];
    if (pins.length) {
      const latestPin = pins[pins.length - 1];
      const glyph = CIRCLED_NUMS[latestPin.n - 1] || `#${latestPin.n}`;
      const riffBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--primary',
        disabled: running,
        title: `Fork directly from pinned region ${glyph}`,
      }, [`Riff on ${glyph}`]);
      riffBtn.addEventListener('click', () => onRiffOnPin?.(latestPin.n));
      barLeft.push(riffBtn);
    } else if (stageMode !== 'strip') {
      barLeft.push(createEl('span', { class: 'muted', style: 'font-size: var(--text-xs);' }, [
        'Click image to pin ①',
      ]));
    }
  }

  if (missing.length) {
    const clearBtn = createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Clear']);
    clearBtn.addEventListener('click', () => onClearMissing?.());
    barLeft.push(
      createEl('span', { class: 'loom-pill' }, [
        `${missing.length} image${missing.length > 1 ? 's' : ''} missing media`,
      ]),
      clearBtn,
    );
  }

  const addBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: 'Attach another image',
  }, ['+ Image']);
  addBtn.addEventListener('click', () => onAddImageClick?.());

  const stripBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: stageMode === 'strip' ? 'Expand visual stage' : 'Collapse visual stage to strip',
  }, [stageMode === 'strip' ? 'Expand' : 'Strip']);
  stripBtn.addEventListener('click', () => {
    onSetStageMode?.(stageMode === 'strip' ? 'split' : 'strip');
  });

  const fullBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: stageMode === 'full' ? 'Return to split view' : 'Fill Left Pane with image stage',
  }, [stageMode === 'full' ? 'Split' : 'Full']);
  fullBtn.addEventListener('click', () => {
    onSetStageMode?.(stageMode === 'full' ? 'split' : 'full');
  });

  barRight.push(addBtn, stripBtn, fullBtn);

  if (selected) {
    const rmBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost',
      'aria-label': 'Remove image',
      title: 'Remove image',
    }, ['×']);
    rmBtn.addEventListener('click', () => onRemoveImage?.(selected.nodeId, selected.blockIdx));
    barRight.push(rmBtn);
  }

  const topBar = createEl('div', { class: 'loom-stage-bar' }, [
    createEl('div', { class: 'loom-stage-bar__group' }, barLeft),
    createEl('div', { class: 'loom-stage-bar__group' }, barRight),
  ]);

  const children = [topBar];

  // Keep live stage click/reticle callbacks in a container-scoped ref so
  // preserving the main <img> across reticle edits never holds stale closures.
  containerEl._stageRef = { selected, onAddReticle };

  if (selected && stageMode !== 'strip') {
    const existingBody = containerEl.querySelector(':scope > .loom-stage-body');
    const existingCanvas = existingBody?.querySelector(':scope > .loom-stage-canvas');
    const existingImg = existingCanvas?.querySelector(':scope > img');
    const canReuseBody = Boolean(
      existingBody
      && existingCanvas
      && existingImg
      && existingBody.dataset.stageKey === selected.key
      && existingImg.getAttribute('src') === selected.entry.dataUrl,
    );

    let bodyEl;
    let canvas;
    if (canReuseBody) {
      bodyEl = existingBody;
      canvas = existingCanvas;
      for (const oldPin of canvas.querySelectorAll(':scope > .loom-reticle')) {
        oldPin.remove();
      }
    } else {
      const imgEl = createEl('img', {
        src: selected.entry.dataUrl,
        alt: selected.entry.name || 'Attached visual anchor',
        decoding: 'async',
      });
      canvas = createEl('div', {
        class: 'loom-stage-canvas',
        title: 'Click image to pin a numbered reticle',
      }, [imgEl]);

      canvas.addEventListener('click', (e) => {
        if (e.target.closest('.loom-reticle')) return;
        const ref = containerEl._stageRef;
        if (!ref?.selected) return;
        const rect = imgEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const x = (e.clientX - rect.left) / rect.width;
        const y = (e.clientY - rect.top) / rect.height;
        ref.onAddReticle?.(ref.selected.nodeId, ref.selected.block.blobRef, { x, y });
      });

      bodyEl = createEl('div', {
        class: 'loom-stage-body',
        dataset: { stageKey: selected.key },
      }, [canvas]);
    }

    for (const pin of selected.block.reticles || []) {
      const pinBtn = createEl('button', {
        type: 'button',
        class: 'loom-reticle',
        style: `left: ${pin.x * 100}%; top: ${pin.y * 100}%;`,
        title: `Pin ${CIRCLED_NUMS[pin.n - 1] || `#${pin.n}`} (${Math.round(pin.x * 100)}%, ${Math.round(pin.y * 100)}%) — click to remove`,
      }, [String(pin.n)]);
      pinBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        onRemoveReticle?.(selected.nodeId, selected.block.blobRef, pin.n);
      });
      canvas.append(pinBtn);
    }

    children.push(bodyEl);
  }

  if (items.length > 1 || (items.length >= 1 && stageMode === 'strip')) {
    const thumbs = items.map((it) => {
      const btn = createEl('button', {
        type: 'button',
        class: `loom-stage-thumb${selected?.key === it.key ? ' loom-stage-thumb--active' : ''}`,
      }, [
        createEl('img', {
          src: it.entry.thumbDataUrl || it.entry.dataUrl,
          alt: it.entry.name || 'Image',
          decoding: 'async',
          loading: 'lazy',
        }),
        createEl('span', {}, [
          `${it.block.role === 'prior' ? 'Vibe' : 'Scene'}${it.block.reticles?.length ? ` · ${it.block.reticles.length} pin` : ''}`,
        ]),
      ]);
      btn.addEventListener('click', () => {
        onSelectImage?.(it.key);
        if (stageMode === 'strip') onSetStageMode?.('split');
      });
      return btn;
    });
    children.push(createEl('div', { class: 'loom-stage-thumbs' }, thumbs));
  }

  containerEl.replaceChildren(...children);
  return { selectedKey: selected?.key ?? null, count: items.length };
}
