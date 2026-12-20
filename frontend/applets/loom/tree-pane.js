// Loom left-pane explorer (Tree / Compare views + in-place streaming patch)
// extracted from applets/loom/index.js.

import { armedConfirm, createEl } from '../../js/utils.js';
import {
  nodeText, nodeImages, getPath, getSiblings, buildChildrenMap,
  toggleStar, deleteSubtree, getWeaveStats,
} from './weave.js';

export function renderLeftPane(ctx) {
  const s = ctx.state;
  const siblings = getSiblings(s.weave, s.weave.activeId);
  const stats = getWeaveStats(s.weave);

  if (s.leftTabBtns.compare) {
    s.leftTabBtns.compare.textContent = siblings.length > 1
      ? `Compare (${siblings.length})`
      : 'Compare';
  }
  for (const [k, btn] of Object.entries(s.leftTabBtns)) {
    btn.classList.toggle('loom-pane-tab--active', k === s.leftTab);
    btn.setAttribute('aria-selected', String(k === s.leftTab));
  }

  s.starFilterBtn.hidden = stats.starredCount === 0 && !s.starredOnly;
  s.starFilterBtn.textContent = `★ ${stats.starredCount}`;
  s.starFilterBtn.setAttribute('aria-pressed', String(s.starredOnly));

  s.treeViewEl.hidden = s.leftTab !== 'tree';
  s.canvasCtrl.element.hidden = s.leftTab !== 'canvas';
  s.compareViewEl.hidden = s.leftTab !== 'compare';

  if (s.leftTab === 'tree') {
    renderTreeView(ctx);
  } else if (s.leftTab === 'canvas') {
    s.canvasCtrl.render(s.weave, { starredOnly: s.starredOnly });
  } else {
    renderCompareView(ctx, siblings);
  }
}

export function patchLeftPaneNodesInPlace(ctx, nodeIds) {
  const s = ctx.state;
  if (ctx.loomApi.isPhoneViewport() && s.phonePane === 'write') return true;
  let count = 0;
  for (const id of nodeIds) {
    count += 1;
    const node = s.weave.nodes[id];
    if (!node) return false;
    const text = nodeText(node).trim();
    const isRoot = node.kind === 'root';
    if (s.leftTab === 'tree') {
      const el = s.treeTextEls?.get(id);
      if (!el || !el.isConnected) return false;
      el.classList.toggle('loom-trow__text--empty', !text);
      el.textContent = text
        || (isRoot ? 'Empty root — start writing in the editor, roll a seed, or drop an image…' : '(streaming…)');
    } else if (s.leftTab === 'canvas') {
      if (!s.canvasCtrl.updateNodeText(id, text, isRoot)) return false;
    } else {
      const el = s.compareBodyEls?.get(id);
      if (!el || !el.isConnected) return false;
      el.textContent = text || (s.streamingNodeIds.has(id) ? '(streaming…)' : '(empty)');
    }
  }
  return count > 0;
}

function renderTreeView(ctx) {
  const s = ctx.state;
  if (!s.treeTextEls) s.treeTextEls = new Map();
  s.treeTextEls.clear();
  const activePathIds = new Set(getPath(s.weave, s.weave.activeId).map((n) => n.id));
  const activeNode = s.weave.nodes[s.weave.activeId];

  // If starred-only filter is active, keep starred nodes and their ancestor chain so context stays readable.
  let keepIds = null;
  if (s.starredOnly) {
    keepIds = new Set();
    for (const n of Object.values(s.weave.nodes)) {
      if (n.meta?.starred) {
        for (const anc of getPath(s.weave, n.id)) keepIds.add(anc.id);
      }
    }
  }

  const childrenMap = buildChildrenMap(s.weave);
  const rows = [];
  const walk = (id, depth) => {
    const node = s.weave.nodes[id];
    if (!node) return;
    if (keepIds && !keepIds.has(id)) return;

    const rawKids = childrenMap.get(id) ?? [];
    const children = keepIds ? rawKids.filter((c) => keepIds.has(c.id)) : rawKids;
    const hasKids = children.length > 0;
    const isCollapsed = hasKids && s.collapsedIds.has(id);
    const isActive = id === s.weave.activeId;
    const onPath = activePathIds.has(id);
    const starred = Boolean(node.meta?.starred);
    const streaming = s.streamingNodeIds.has(id);
    const text = nodeText(node).trim();
    const imgs = nodeImages(node);
    const visualDepth = Math.min(depth, 8);

    const foldBtn = createEl('button', {
      type: 'button',
      class: 'loom-trow__fold',
      'aria-label': hasKids ? (isCollapsed ? 'Expand branch' : 'Collapse branch') : '',
      disabled: !hasKids,
    }, [hasKids ? (isCollapsed ? '▸' : '▾') : '']);
    if (hasKids) {
      foldBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (s.collapsedIds.has(id)) s.collapsedIds.delete(id);
        else s.collapsedIds.add(id);
        renderTreeView(ctx);
      });
    }

    const metaPills = [];
    if (streaming) {
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--streaming' }, ['live']));
    }
    if (node.arm?.recipe && node.arm.recipe !== 'Base') {
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [node.arm.recipe]));
    } else if (node.arm?.model && node.kind === 'gen') {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [ctx.loomApi.shortModelName(node.arm.model)]));
    }
    if (node.meta?.tuple?.form) {
      const t = [node.meta.tuple.form, node.meta.tuple.era].filter(Boolean).join(' · ');
      metaPills.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, [t]));
    }
    if (imgs.length) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`img ×${imgs.length}`]));
    }
    if (isCollapsed) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`+${children.length} hidden`]));
    } else if (children.length > 1) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`⑂${children.length}`]));
    }
    const u = node.meta?.usage;
    if (u?.tps) {
      metaPills.push(createEl('span', { class: 'loom-pill' }, [`${u.tps} tok/s`]));
    }

    const starBtn = createEl('button', {
      type: 'button',
      class: `loom-icon-btn${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-label': starred ? 'Unstar branch' : 'Star branch',
      title: starred ? 'Unstar (s)' : 'Star (s)',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleStar(s.weave, id);
      ctx.loomApi.markWeaveDirty();
      ctx.loomApi.renderAll();
    });

    const rowActions = [starBtn];
    if (!s.running) {
      const forkHereBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Fork from this node',
      }, ['Fork']);
      forkHereBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        s.weave.activeId = id;
        ctx.loomApi.startFork({ isSeedRoll: false });
      });
      rowActions.push(forkHereBtn);

      if (id !== s.weave.rootId) {
        const delBtn = createEl('button', {
          type: 'button',
          class: 'btn btn--sm btn--ghost',
          title: 'Delete this branch',
        }, ['×']);
        delBtn.addEventListener('click', (e) => e.stopPropagation());
        armedConfirm(
          delBtn,
          () => {
            deleteSubtree(s.weave, id);
            ctx.loomApi.markWeaveDirty();
            ctx.loomApi.renderAll();
          },
          'Del?',
          null,
          () => id,
        );
        rowActions.push(delBtn);
      }
    }

    const textEl = createEl('div', { class: `loom-trow__text${text ? '' : ' loom-trow__text--empty'}` }, [
      text || (node.kind === 'root' ? 'Empty root — start writing in the editor, roll a seed, or drop an image…' : '(streaming…)'),
    ]);
    s.treeTextEls.set(id, textEl);
    const mainCol = createEl('div', { class: 'loom-trow__main' }, [
      textEl,
      ...(metaPills.length ? [createEl('div', { class: 'loom-trow__meta' }, metaPills)] : []),
    ]);

    const rowEl = createEl('div', {
      role: 'button',
      tabindex: '0',
      class: `loom-trow${onPath ? ' loom-trow--path' : ''}${isActive ? ' loom-trow--active' : ''}${starred ? ' loom-trow--starred' : ''}`,
      style: `--depth: ${visualDepth}; padding-inline-start: ${12 + visualDepth * 18}px;`,
      dataset: { nodeId: id, depth: String(visualDepth) },
    }, [
      foldBtn,
      mainCol,
      createEl('div', { class: 'loom-trow__actions' }, rowActions),
    ]);

    rowEl.addEventListener('click', () => ctx.loomApi.selectNode(id, { switchToWriteOnPhone: true }));
    rowEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        ctx.loomApi.selectNode(id, { switchToWriteOnPhone: true });
      }
    });
    if (activeNode && node.parentId === activeNode.parentId && id !== activeNode.id) {
      rowEl.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse') return;
        ctx.loomApi.setHoverSibling(id);
      });
      rowEl.addEventListener('pointerleave', (e) => {
        if (e.pointerType !== 'mouse') return;
        if (s.hoverSiblingId === id) ctx.loomApi.setHoverSibling(null);
      });
    }

    rows.push(rowEl);
    if (!isCollapsed) {
      for (const child of children) {
        walk(child.id, depth + 1);
      }
    }
  };

  walk(s.weave.rootId, 0);

  if (!rows.length) {
    s.treeViewEl.replaceChildren(
      createEl('div', { class: 'loom-empty-pane' }, ['No starred branches yet. Click ☆ on any branch to bookmark it.']),
    );
    return;
  }
  s.treeViewEl.replaceChildren(...rows);
}

function renderCompareView(ctx, siblings) {
  const s = ctx.state;
  if (!s.compareBodyEls) s.compareBodyEls = new Map();
  s.compareBodyEls.clear();
  const visible = s.starredOnly ? siblings.filter((n) => n.meta?.starred) : siblings;
  if (!visible.length) {
    s.compareViewEl.replaceChildren(
      createEl('div', { class: 'loom-empty-pane' }, ['No starred siblings at this branch point.']),
    );
    return;
  }

  const gridClass = `loom-compare-grid${visible.length >= 2 ? ' loom-compare-grid--multi' : ''}${visible.length >= 3 ? ' loom-compare-grid--three' : ''}`;
  const cards = visible.map((sib, idx) => {
    const isActive = sib.id === s.weave.activeId;
    const starred = Boolean(sib.meta?.starred);
    const streaming = s.streamingNodeIds.has(sib.id);
    const text = nodeText(sib);

    const headPills = [createEl('span', { class: 'loom-keycap' }, [String(idx + 1)])];
    if (sib.arm?.recipe) {
      headPills.push(createEl('span', {
        class: `loom-pill${sib.arm.recipe !== 'Base' ? ' loom-pill--accent' : ''}`,
      }, [sib.arm.recipe]));
    } else if (sib.arm?.model) {
      headPills.push(createEl('span', { class: 'loom-pill' }, [ctx.loomApi.shortModelName(sib.arm.model)]));
    }
    if (streaming) {
      headPills.push(createEl('span', { class: 'loom-pill loom-pill--streaming' }, ['live']));
    }

    const starBtn = createEl('button', {
      type: 'button',
      class: `loom-icon-btn${starred ? ' loom-icon-btn--starred' : ''}`,
      'aria-label': starred ? 'Unstar branch' : 'Star branch',
    }, [starred ? '★' : '☆']);
    starBtn.addEventListener('click', () => {
      toggleStar(s.weave, sib.id);
      ctx.loomApi.markWeaveDirty();
      ctx.loomApi.renderAll();
    });

    const metrics = [];
    const u = sib.meta?.usage;
    if (u?.cached_tokens) {
      metrics.push(createEl('span', { class: 'loom-pill' }, [
        u.prompt_tokens ? `${u.cached_tokens}/${u.prompt_tokens} cached` : `${u.cached_tokens} cached`,
      ]));
    }
    if (u?.tps) {
      metrics.push(createEl('span', { class: 'loom-pill' }, [`${u.tps} tok/s`]));
    }

    const footActions = [];
    if (isActive) {
      footActions.push(createEl('span', { class: 'loom-pill loom-pill--accent' }, ['Active']));
    } else {
      const adoptBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--primary',
      }, ['Adopt']);
      adoptBtn.addEventListener('click', () => ctx.loomApi.selectNode(sib.id, { switchToWriteOnPhone: true }));
      footActions.push(adoptBtn);
    }

    if (!s.running && sib.parentId) {
      const rerollBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        title: 'Generate another sibling from the same parent',
      }, ['Reroll']);
      rerollBtn.addEventListener('click', () => {
        s.weave.activeId = sib.parentId;
        ctx.loomApi.startFork({ isSeedRoll: false, countOverride: 1 });
      });
      footActions.push(rerollBtn);
    }

    if (!s.running && sib.id !== s.weave.rootId) {
      const delBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
      }, ['Delete']);
      armedConfirm(
        delBtn,
        () => {
          deleteSubtree(s.weave, sib.id);
          ctx.loomApi.markWeaveDirty();
          ctx.loomApi.renderAll();
        },
        'Delete?',
        null,
        () => sib.id,
      );
      footActions.push(delBtn);
    }

    if (!s.compareBodyEls) s.compareBodyEls = new Map();
    const bodyEl = createEl('div', { class: 'loom-compare-card__body' }, [
      text || (streaming ? '(streaming…)' : '(empty)'),
    ]);
    s.compareBodyEls.set(sib.id, bodyEl);
    const card = createEl('article', {
      class: `loom-compare-card${isActive ? ' loom-compare-card--active' : ''}`,
      dataset: { nodeId: sib.id },
    }, [
      createEl('div', { class: 'loom-compare-card__head' }, [
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap;' }, headPills),
        starBtn,
      ]),
      bodyEl,
      createEl('div', { class: 'loom-compare-card__foot' }, [
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap;' }, metrics),
        createEl('span', { style: 'display: inline-flex; align-items: center; gap: 4px;' }, footActions),
      ]),
    ]);

    if (!isActive) {
      card.addEventListener('pointerenter', (e) => {
        if (e.pointerType !== 'mouse') return;
        ctx.loomApi.setHoverSibling(sib.id);
      });
      card.addEventListener('pointerleave', (e) => {
        if (e.pointerType !== 'mouse') return;
        if (s.hoverSiblingId === sib.id) ctx.loomApi.setHoverSibling(null);
      });
    }

    return card;
  });

  const children = [createEl('div', { class: gridClass }, cards)];
  if (visible.length === 1 && !s.running) {
    children.push(
      createEl('div', { class: 'loom-empty-pane', style: 'padding-block: var(--space-3);' }, [
        'Run Fork ×2 or ×3 to stream contrasting branches side-by-side here, then press 1 / 2 / 3 to adopt.',
      ]),
    );
  }
  s.compareViewEl.replaceChildren(...children);
}

