// Interactive 2D pan/zoom spatial tree canvas for /loom.
// Pure DOM + SVG cubic bezier edges using only app.css design tokens.

import { createEl } from '../../js/utils.js';
import { computeCanvasLayout, nodeText, nodeImages } from './weave.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const MIN_SCALE = 0.35;
const MAX_SCALE = 1.85;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function makeSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

export function createCanvasController({
  signal = null,
  onSelect,
  onHover,
  onToggleStar,
  isStreaming = () => false,
}) {
  const wrap = createEl('div', {
    class: 'loom-canvas-wrap',
    role: 'region',
    'aria-label': 'Spatial weave canvas',
  });
  const world = createEl('div', { class: 'loom-canvas-world' });
  const svg = makeSvgEl('svg', { class: 'loom-canvas-edges' });
  const nodesLayer = createEl('div', { class: 'loom-canvas-nodes' });
  world.append(svg, nodesLayer);

  const zoomLabel = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: 'Reset zoom to 100%',
  }, ['100%']);
  const zoomOutBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    'aria-label': 'Zoom out',
    title: 'Zoom out',
  }, ['−']);
  const zoomInBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    'aria-label': 'Zoom in',
    title: 'Zoom in',
  }, ['+']);
  const fitBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: 'Fit whole weave in view',
  }, ['Fit']);
  const centerBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost',
    title: 'Center on active node',
  }, ['Active']);

  const hud = createEl('div', { class: 'loom-canvas-hud' }, [
    zoomOutBtn,
    zoomLabel,
    zoomInBtn,
    fitBtn,
    centerBtn,
  ]);

  wrap.append(world, hud);

  const view = {
    tx: 24,
    ty: 24,
    scale: 1,
    hasFitted: false,
    lastLayout: null,
    lastWeave: null,
    nodeTextEls: new Map(),
  };

  let lastZoomText = '';
  let transformRaf = null;

  function applyTransform() {
    world.style.transform = `translate3d(${view.tx}px, ${view.ty}px, 0) scale(${view.scale})`;
    const nextZoomText = `${Math.round(view.scale * 100)}%`;
    if (nextZoomText !== lastZoomText) {
      lastZoomText = nextZoomText;
      zoomLabel.textContent = nextZoomText;
    }
  }

  function scheduleTransform() {
    if (transformRaf !== null) return;
    transformRaf = requestAnimationFrame(() => {
      transformRaf = null;
      applyTransform();
    });
  }

  function zoomAround(nextScale, pivotX, pivotY) {
    const clamped = clamp(nextScale, MIN_SCALE, MAX_SCALE);
    const wx = (pivotX - view.tx) / view.scale;
    const wy = (pivotY - view.ty) / view.scale;
    view.scale = clamped;
    view.tx = pivotX - wx * clamped;
    view.ty = pivotY - wy * clamped;
    applyTransform();
  }

  function fit() {
    const layout = view.lastLayout;
    if (!layout) return;
    const rect = wrap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const sx = (rect.width - 32) / layout.width;
    const sy = (rect.height - 48) / layout.height;
    view.scale = clamp(Math.min(sx, sy, 1), MIN_SCALE, 1);
    view.tx = Math.max(16, (rect.width - layout.width * view.scale) / 2);
    view.ty = Math.max(16, (rect.height - layout.height * view.scale) / 2);
    view.hasFitted = true;
    applyTransform();
  }

  function centerOnActive() {
    const layout = view.lastLayout;
    const weave = view.lastWeave;
    if (!layout || !weave) return;
    const pos = layout.positions.get(weave.activeId);
    const rect = wrap.getBoundingClientRect();
    if (!pos || !rect.width || !rect.height) return;
    const cx = pos.x + layout.cardW / 2;
    const cy = pos.y + layout.cardH / 2;
    view.tx = rect.width / 2 - cx * view.scale;
    view.ty = rect.height / 2 - cy * view.scale;
    applyTransform();
  }

  zoomOutBtn.addEventListener('click', () => {
    const r = wrap.getBoundingClientRect();
    zoomAround(view.scale * 0.85, r.width / 2, r.height / 2);
  });
  zoomInBtn.addEventListener('click', () => {
    const r = wrap.getBoundingClientRect();
    zoomAround(view.scale * 1.18, r.width / 2, r.height / 2);
  });
  zoomLabel.addEventListener('click', () => {
    const r = wrap.getBoundingClientRect();
    zoomAround(1, r.width / 2, r.height / 2);
  });
  fitBtn.addEventListener('click', fit);
  centerBtn.addEventListener('click', centerOnActive);

  // 1-pointer drag-to-pan (including over cards past a 6px slop) + 2-pointer pinch-to-zoom & midpoint pan
  const activePointers = new Map();
  let windowEndListeners = false;
  let hoveredNodeId = null;
  let panState = null;
  let pinchState = null;
  let suppressNextClick = false;
  const PAN_SLOP_PX = 6;

  function beginPinch() {
    const pts = [...activePointers.values()];
    if (pts.length < 2) return;
    const [p1, p2] = pts;
    const rect = wrap.getBoundingClientRect();
    const startDist = Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y));
    const startMidX = (p1.x + p2.x) / 2 - rect.left;
    const startMidY = (p1.y + p2.y) / 2 - rect.top;
    pinchState = {
      rectLeft: rect.left,
      rectTop: rect.top,
      startDist,
      startScale: view.scale,
      worldX: (startMidX - view.tx) / view.scale,
      worldY: (startMidY - view.ty) / view.scale,
    };
    panState = null;
    suppressNextClick = true;
    wrap.classList.add('loom-canvas-wrap--panning');
  }

  wrap.addEventListener('click', (e) => {
    if (suppressNextClick) {
      suppressNextClick = false;
      e.preventDefault();
      e.stopPropagation();
    }
  }, true);

  let dragAc = null;

  function attachWindowEndListeners() {
    if (dragAc) return;
    dragAc = new AbortController();
    if (signal?.aborted) {
      dragAc.abort();
      dragAc = null;
      return;
    }
    signal?.addEventListener('abort', detachWindowEndListeners, { once: true, signal: dragAc.signal });
    window.addEventListener('pointerup', endPointer, { signal: dragAc.signal });
    window.addEventListener('pointercancel', endPointer, { signal: dragAc.signal });
    windowEndListeners = true;
  }

  function detachWindowEndListeners() {
    if (!dragAc) return;
    const ac = dragAc;
    dragAc = null;
    windowEndListeners = false;
    ac.abort();
  }

  wrap.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (e.target.closest('.loom-canvas-hud')) return;

    const startedOnNode = Boolean(e.target.closest('.loom-cnode'));
    activePointers.set(e.pointerId, {
      x: e.clientX,
      y: e.clientY,
      startedOnNode,
    });
    attachWindowEndListeners();

    if (activePointers.size === 1) {
      suppressNextClick = false;
      panState = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        origTx: view.tx,
        origTy: view.ty,
        startedOnNode,
        engaged: !startedOnNode,
      };
      if (!startedOnNode) {
        wrap.classList.add('loom-canvas-wrap--panning');
        try { wrap.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      }
    } else if (activePointers.size === 2) {
      for (const pid of activePointers.keys()) {
        try { wrap.setPointerCapture?.(pid); } catch { /* ignore */ }
      }
      beginPinch();
    }
  });

  wrap.addEventListener('pointermove', (e) => {
    const rec = activePointers.get(e.pointerId);
    if (!rec) return;
    rec.x = e.clientX;
    rec.y = e.clientY;

    if (activePointers.size >= 2 && pinchState) {
      const [p1, p2] = activePointers.values();
      const dist = Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y));
      const midX = (p1.x + p2.x) / 2 - pinchState.rectLeft;
      const midY = (p1.y + p2.y) / 2 - pinchState.rectTop;
      const nextScale = clamp(
        pinchState.startScale * (dist / pinchState.startDist),
        MIN_SCALE,
        MAX_SCALE,
      );
      view.scale = nextScale;
      view.tx = midX - pinchState.worldX * nextScale;
      view.ty = midY - pinchState.worldY * nextScale;
      scheduleTransform();
      return;
    }

    if (activePointers.size === 1 && panState && e.pointerId === panState.pointerId) {
      const dx = e.clientX - panState.startX;
      const dy = e.clientY - panState.startY;
      if (!panState.engaged) {
        if (Math.hypot(dx, dy) < PAN_SLOP_PX) return;
        panState.engaged = true;
        suppressNextClick = true;
        wrap.classList.add('loom-canvas-wrap--panning');
        try { wrap.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      }
      view.tx = panState.origTx + dx;
      view.ty = panState.origTy + dy;
      scheduleTransform();
    }
  });

  const endPointer = (e) => {
    if (!activePointers.has(e.pointerId)) return;
    activePointers.delete(e.pointerId);
    try { wrap.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ }

    if (activePointers.size >= 2) {
      beginPinch();
      return;
    }

    pinchState = null;
    if (activePointers.size === 1) {
      const [remId, rem] = activePointers.entries().next().value;
      panState = {
        pointerId: remId,
        startX: rem.x,
        startY: rem.y,
        origTx: view.tx,
        origTy: view.ty,
        startedOnNode: rem.startedOnNode,
        engaged: !rem.startedOnNode,
      };
      if (!rem.startedOnNode) wrap.classList.add('loom-canvas-wrap--panning');
      else wrap.classList.remove('loom-canvas-wrap--panning');
      return;
    }

    panState = null;
    wrap.classList.remove('loom-canvas-wrap--panning');
    if (activePointers.size === 0) detachWindowEndListeners();
  };
  wrap.addEventListener('pointerup', endPointer);
  wrap.addEventListener('pointercancel', endPointer);
  wrap.addEventListener('lostpointercapture', endPointer);

  nodesLayer.addEventListener('click', (e) => {
    const card = e.target.closest('.loom-cnode[data-node-id]');
    if (!card) return;
    if (e.target.closest('.loom-icon-btn')) {
      e.stopPropagation();
      onToggleStar?.(card.dataset.nodeId);
      return;
    }
    onSelect?.(card.dataset.nodeId);
  });
  nodesLayer.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    if (e.target.closest('button')) return;
    const card = e.target.closest('.loom-cnode[data-node-id]');
    if (!card) return;
    e.preventDefault();
    onSelect?.(card.dataset.nodeId);
  });
  nodesLayer.addEventListener('pointerover', (e) => {
    if (e.pointerType !== 'mouse') return;
    const nextId = e.target.closest('.loom-cnode[data-node-id]')?.dataset.nodeId ?? null;
    if (nextId !== hoveredNodeId) {
      hoveredNodeId = nextId;
      onHover?.(nextId);
    }
  });
  nodesLayer.addEventListener('pointerout', (e) => {
    if (e.pointerType !== 'mouse') return;
    const nextId = e.relatedTarget?.closest?.('.loom-cnode[data-node-id]')?.dataset.nodeId ?? null;
    if (nextId !== hoveredNodeId) {
      hoveredNodeId = nextId;
      onHover?.(nextId);
    }
  });

  wrap.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = wrap.getBoundingClientRect();
    const factor = e.deltaY < 0 ? 1.09 : 0.92;
    zoomAround(view.scale * factor, e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });

  wrap.addEventListener('dblclick', (e) => {
    if (e.target.closest('.loom-cnode, .loom-canvas-hud')) return;
    fit();
  });

  function render(weave, { starredOnly = false } = {}) {
    view.lastWeave = weave;
    const layout = computeCanvasLayout(weave);
    view.lastLayout = layout;

    world.style.width = `${layout.width}px`;
    world.style.height = `${layout.height}px`;
    svg.setAttribute('width', String(layout.width));
    svg.setAttribute('height', String(layout.height));
    svg.setAttribute('viewBox', `0 0 ${layout.width} ${layout.height}`);

    const edgeEls = [];
    for (const edge of layout.edges) {
      const from = layout.positions.get(edge.fromId);
      const to = layout.positions.get(edge.toId);
      if (!from || !to) continue;
      const x1 = from.x + layout.cardW;
      const y1 = from.y + layout.cardH / 2;
      const x2 = to.x;
      const y2 = to.y + layout.cardH / 2;
      const dx = Math.max(32, (x2 - x1) * 0.5);
      const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      const streaming = Boolean(isStreaming(edge.toId));
      const cls = `loom-edge${edge.onActivePath ? ' loom-edge--active' : ''}${streaming ? ' loom-edge--streaming' : ''}`;
      edgeEls.push(makeSvgEl('path', { d, class: cls }));
    }
    svg.replaceChildren(...edgeEls);

    const cardEls = [];
    view.nodeTextEls.clear();
    for (const item of layout.nodes) {
      const node = weave.nodes[item.id];
      if (!node) continue;
      const isActive = item.id === weave.activeId;
      const starred = Boolean(node.meta?.starred);
      const dimmed = starredOnly && !starred && !item.onActivePath;
      const streaming = Boolean(isStreaming(item.id));
      const text = nodeText(node).trim();
      const imgs = nodeImages(node);

      const starBtn = createEl('button', {
        type: 'button',
        class: `loom-icon-btn${starred ? ' loom-icon-btn--starred' : ''}`,
        'aria-label': starred ? 'Unstar branch' : 'Star branch',
        title: starred ? 'Unstar branch' : 'Star branch',
      }, [starred ? '★' : '☆']);

      const footLeft = [];
      if (streaming) {
        footLeft.push(createEl('span', { class: 'loom-pill loom-pill--streaming' }, ['live']));
      } else if (node.arm?.recipe && node.arm.recipe !== 'Base') {
        footLeft.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [node.arm.recipe]));
      } else if (node.meta?.tuple?.form) {
        footLeft.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [node.meta.tuple.form]));
      } else if (node.kind === 'root') {
        footLeft.push(createEl('span', { class: 'loom-pill' }, ['root']));
      }
      if (imgs.length) {
        footLeft.push(createEl('span', { class: 'loom-pill' }, [`img ×${imgs.length}`]));
      }

      const textEl = createEl('div', { class: 'loom-cnode__text' }, [
        text || (node.kind === 'root' ? '(empty root)' : '(rolling…)'),
      ]);
      view.nodeTextEls.set(item.id, textEl);
      const card = createEl('div', {
        role: 'button',
        tabindex: '0',
        class: `loom-cnode${item.onActivePath ? ' loom-cnode--path' : ''}${isActive ? ' loom-cnode--active' : ''}`,
        style: `left: ${item.x}px; top: ${item.y}px;${dimmed ? ' opacity: 0.38;' : ''}`,
        dataset: { nodeId: item.id },
      }, [
        textEl,
        createEl('div', { class: 'loom-cnode__foot' }, [
          createEl('span', { style: 'display: inline-flex; gap: 4px; overflow: hidden;' }, footLeft),
          starBtn,
        ]),
      ]);

      cardEls.push(card);
    }
    nodesLayer.replaceChildren(...cardEls);

    if (!view.hasFitted) {
      requestAnimationFrame(() => fit());
    } else {
      applyTransform();
    }
  }

  function updateNodeText(nodeId, text, isRoot = false) {
    const el = view.nodeTextEls.get(nodeId);
    if (!el || !el.isConnected) return false;
    el.textContent = text || (isRoot ? '(empty root)' : '(rolling…)');
    return true;
  }

  function dispose() {
    if (transformRaf !== null) {
      cancelAnimationFrame(transformRaf);
      transformRaf = null;
    }
    detachWindowEndListeners();
    hoveredNodeId = null;
    activePointers.clear();
    panState = null;
    pinchState = null;
    view.nodeTextEls.clear();
    view.lastLayout = null;
    view.lastWeave = null;
  }

  return {
    element: wrap,
    render,
    updateNodeText,
    fit,
    centerOnActive,
    resetFit() { view.hasFitted = false; },
    dispose,
  };
}
