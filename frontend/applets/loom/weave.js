// Pure headless tree model for /loom multimodal weaves.
// Zero DOM and zero browser-storage dependencies so unit tests run directly in Node.

const WEAVE_VERSION = 1;
const MAX_RETICLES_PER_IMAGE = 9;

const SAFE_IMAGE_DATA_URL_RE =
  /^data:image\/(png|jpe?g|webp|gif|avif|heic|heif);base64,[A-Za-z0-9+/=\s]+$/i;
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export function isSafeImageDataUrl(value) {
  return typeof value === 'string' && SAFE_IMAGE_DATA_URL_RE.test(value);
}

function isSafeKey(key) {
  return typeof key === 'string' && key.length > 0 && !FORBIDDEN_KEYS.has(key);
}

function safeShallowObj(obj) {
  const out = {};
  if (!obj || typeof obj !== 'object') return out;
  for (const [k, v] of Object.entries(obj)) {
    if (isSafeKey(k)) out[k] = v;
  }
  return out;
}

let _idCounter = 0;

function makeId(prefix = 'n') {
  _idCounter += 1;
  const rand = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID().slice(0, 8)
    : Math.random().toString(36).slice(2, 10);
  return `${prefix}_${Date.now().toString(36)}_${_idCounter.toString(36)}_${rand}`;
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function makeMediaRef(mediaType, dataUrl) {
  const head = dataUrl.slice(0, 256);
  const midStart = Math.max(0, Math.floor(dataUrl.length / 2) - 128);
  const mid = dataUrl.slice(midStart, midStart + 256);
  const tail = dataUrl.slice(-256);
  return `m_${hashString(`${mediaType}|${dataUrl.length}|${head}|${mid}|${tail}`)}_${dataUrl.length.toString(36)}`;
}

function makeNode({
  id = makeId('n'),
  parentId = null,
  kind = 'human',
  blocks = null,
  text = '',
  arm = null,
  meta = null,
  createdAt = Date.now(),
} = {}) {
  const normalizedBlocks = Array.isArray(blocks) && blocks.length
    ? blocks.map((b) => cloneBlock(b))
    : [{ type: 'text', text: String(text ?? '') }];
  return {
    id,
    parentId,
    kind,
    blocks: normalizedBlocks,
    arm: {
      model: arm?.model ?? null,
      substrate: arm?.substrate ?? 'raw',
      params: safeShallowObj(arm?.params),
      recipe: arm?.recipe ?? null,
    },
    meta: safeShallowObj(meta),
    createdAt,
  };
}

function cloneBlock(block) {
  if (!block || typeof block !== 'object') return { type: 'text', text: '' };
  if (block.type === 'image') {
    return {
      type: 'image',
      blobRef: String(block.blobRef || ''),
      w: Number(block.w) || 0,
      h: Number(block.h) || 0,
      role: block.role === 'prior' || block.role === 'crop' ? block.role : 'scene',
      reticles: Array.isArray(block.reticles)
        ? block.reticles.map((r) => ({
            n: Number(r.n) || 1,
            x: clamp01(Number(r.x) || 0),
            y: clamp01(Number(r.y) || 0),
          }))
        : [],
    };
  }
  return { type: 'text', text: String(block.text ?? '') };
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

export function createWeave({ title = 'Untitled weave', text = '' } = {}) {
  const root = makeNode({ id: makeId('root'), parentId: null, kind: 'root', text });
  return {
    version: WEAVE_VERSION,
    id: makeId('w'),
    title,
    rootId: root.id,
    activeId: root.id,
    nodes: { [root.id]: root },
    media: {},
    settings: null,
    updatedAt: Date.now(),
  };
}

export function nodeText(node) {
  if (!node || !Array.isArray(node.blocks)) return '';
  return node.blocks
    .filter((b) => b.type === 'text')
    .map((b) => b.text)
    .join('');
}

export function setNodeText(weave, nodeId, text) {
  const node = weave.nodes[nodeId];
  if (!node) return null;
  const next = String(text ?? '');
  const idx = node.blocks.findIndex((b) => b.type === 'text');
  if (idx >= 0) {
    node.blocks[idx] = { type: 'text', text: next };
  } else {
    node.blocks.push({ type: 'text', text: next });
  }
  weave.updatedAt = Date.now();
  return node;
}

export function nodeImages(node) {
  if (!node || !Array.isArray(node.blocks)) return [];
  return node.blocks.filter((b) => b.type === 'image');
}

export function getPath(weave, nodeId = weave.activeId) {
  const path = [];
  const seen = new Set();
  let cur = weave.nodes[nodeId];
  while (cur && !seen.has(cur.id)) {
    seen.add(cur.id);
    path.push(cur);
    cur = cur.parentId ? weave.nodes[cur.parentId] : null;
  }
  path.reverse();
  return path;
}

export function getChildren(weave, parentId) {
  return Object.values(weave.nodes)
    .filter((n) => n.parentId === parentId)
    .sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id));
}

export function getSiblings(weave, nodeId = weave.activeId) {
  const node = weave.nodes[nodeId];
  if (!node) return [];
  if (!node.parentId) return [node];
  return getChildren(weave, node.parentId);
}

export function ensureMedia(weave, { dataUrl, thumbDataUrl = '', mediaType = 'image/jpeg', w = 0, h = 0, name = '' }) {
  if (!isSafeImageDataUrl(dataUrl)) {
    throw new Error('Unsupported or unsafe image data URL.');
  }
  const baseRef = makeMediaRef(mediaType, dataUrl);
  let ref = baseRef;
  let salt = 1;
  while (weave.media[ref] && weave.media[ref].dataUrl !== dataUrl) {
    ref = `${baseRef}_${salt}`;
    salt += 1;
  }
  if (!weave.media[ref]) {
    weave.media[ref] = {
      blobRef: ref,
      dataUrl,
      ...(thumbDataUrl && isSafeImageDataUrl(thumbDataUrl) ? { thumbDataUrl } : {}),
      mediaType,
      w: Number(w) || 0,
      h: Number(h) || 0,
      name: String(name || ''),
    };
  } else if (thumbDataUrl && !weave.media[ref].thumbDataUrl && isSafeImageDataUrl(thumbDataUrl)) {
    weave.media[ref].thumbDataUrl = thumbDataUrl;
  }
  return ref;
}

export function addImageBlock(weave, nodeId, mediaRecord, role = 'scene') {
  const node = weave.nodes[nodeId];
  if (!node) return null;
  const blobRef = ensureMedia(weave, mediaRecord);
  const entry = weave.media[blobRef];
  const block = {
    type: 'image',
    blobRef,
    w: entry.w,
    h: entry.h,
    role: role === 'prior' || role === 'crop' ? role : 'scene',
    reticles: [],
  };
  node.blocks.push(block);
  weave.updatedAt = Date.now();
  return block;
}

export function removeImageBlock(weave, nodeId, blockIndex) {
  const node = weave.nodes[nodeId];
  if (!node || blockIndex < 0 || blockIndex >= node.blocks.length) return false;
  if (node.blocks[blockIndex].type !== 'image') return false;
  node.blocks.splice(blockIndex, 1);
  pruneUnusedMedia(weave);
  weave.updatedAt = Date.now();
  return true;
}

export function setImageRole(weave, nodeId, blockIndex, role) {
  const node = weave.nodes[nodeId];
  const block = node?.blocks?.[blockIndex];
  if (!block || block.type !== 'image') return false;
  block.role = role === 'prior' || role === 'crop' ? role : 'scene';
  weave.updatedAt = Date.now();
  return true;
}

export function addReticle(weave, nodeId, blobRef, { x, y }) {
  const node = weave.nodes[nodeId];
  if (!node) return null;
  const block = node.blocks.find((b) => b.type === 'image' && b.blobRef === blobRef);
  if (!block) return null;
  if (!Array.isArray(block.reticles)) block.reticles = [];
  if (block.reticles.length >= MAX_RETICLES_PER_IMAGE) return null;
  const nextN = block.reticles.length + 1;
  const pin = { n: nextN, x: clamp01(x), y: clamp01(y) };
  block.reticles.push(pin);
  weave.updatedAt = Date.now();
  return pin;
}

export function removeReticle(weave, nodeId, blobRef, pinNumber) {
  const node = weave.nodes[nodeId];
  if (!node) return false;
  const block = node.blocks.find((b) => b.type === 'image' && b.blobRef === blobRef);
  if (!block || !Array.isArray(block.reticles)) return false;
  const before = block.reticles.length;
  block.reticles = block.reticles
    .filter((r) => r.n !== pinNumber)
    .map((r, i) => ({ ...r, n: i + 1 }));
  if (block.reticles.length === before) return false;
  weave.updatedAt = Date.now();
  return true;
}

export function appendNode(weave, parentId, spec = {}) {
  if (!weave.nodes[parentId]) {
    throw new Error(`Parent node "${parentId}" does not exist.`);
  }
  const child = makeNode({
    ...spec,
    parentId,
    createdAt: spec.createdAt ?? Date.now(),
  });
  weave.nodes[child.id] = child;
  if (spec.select !== false) weave.activeId = child.id;
  weave.updatedAt = Date.now();
  return child;
}

export function splitNodeAt(weave, nodeId, charOffset) {
  const node = weave.nodes[nodeId];
  if (!node) return null;
  const full = nodeText(node);
  const pos = Math.max(0, Math.min(full.length, Math.floor(charOffset)));
  if (pos === 0 || pos === full.length) return null;

  const head = full.slice(0, pos);
  const tail = full.slice(pos);
  const existingChildren = getChildren(weave, nodeId);

  setNodeText(weave, nodeId, head);
  const tailNode = makeNode({
    parentId: nodeId,
    kind: node.kind === 'root' ? 'human' : node.kind,
    text: tail,
    arm: node.arm,
    meta: { ...node.meta, splitFrom: nodeId },
    createdAt: Date.now(),
  });
  weave.nodes[tailNode.id] = tailNode;

  for (const child of existingChildren) {
    child.parentId = tailNode.id;
  }

  weave.activeId = nodeId;
  weave.updatedAt = Date.now();
  return { headId: nodeId, tailId: tailNode.id };
}

export function toggleStar(weave, nodeId = weave.activeId) {
  const node = weave.nodes[nodeId];
  if (!node) return false;
  if (!node.meta || typeof node.meta !== 'object') node.meta = {};
  node.meta.starred = !node.meta.starred;
  weave.updatedAt = Date.now();
  return Boolean(node.meta.starred);
}

export function getStarredNodes(weave) {
  return Object.values(weave.nodes || {})
    .filter((n) => Boolean(n?.meta?.starred))
    .sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
}

export function getWeaveStats(weave) {
  const all = Object.values(weave.nodes || {});
  const childCounts = new Map();
  let starredCount = 0;
  for (const n of all) {
    if (n?.meta?.starred) starredCount += 1;
    if (n?.parentId) {
      childCounts.set(n.parentId, (childCounts.get(n.parentId) || 0) + 1);
    }
  }
  let branchPoints = 0;
  for (const count of childCounts.values()) {
    if (count > 1) branchPoints += 1;
  }
  return {
    nodeCount: all.length,
    branchPoints,
    starredCount,
    activeDepth: getPath(weave, weave.activeId).length,
    imageCount: Object.keys(weave.media || {}).length,
  };
}

// Build an O(N) parentId -> sorted children[] index once per render/layout pass
// instead of scanning Object.values(weave.nodes) for every node (O(N^2)).
export function buildChildrenMap(weave) {
  const map = new Map();
  for (const n of Object.values(weave.nodes || {})) {
    if (!n || !n.parentId) continue;
    let list = map.get(n.parentId);
    if (!list) {
      list = [];
      map.set(n.parentId, list);
    }
    list.push(n);
  }
  for (const list of map.values()) {
    list.sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0) || a.id.localeCompare(b.id));
  }
  return map;
}

// Pure tidy left-to-right 2D tree layout for the interactive Canvas view.
export function computeCanvasLayout(
  weave,
  { colGap = 272, rowGap = 118, padX = 36, padY = 36, cardW = 224, cardH = 88 } = {},
) {
  const activeSet = new Set(getPath(weave, weave.activeId).map((n) => n.id));
  const childrenMap = buildChildrenMap(weave);
  const positions = new Map();
  const nodes = [];
  const edges = [];
  const visited = new Set();
  let nextLeafRow = 0;
  let maxDepth = 0;

  const place = (id, depth) => {
    const node = weave.nodes[id];
    if (!node || visited.has(id)) return null;
    visited.add(id);
    if (depth > maxDepth) maxDepth = depth;

    const children = childrenMap.get(id) ?? [];
    const childYs = [];
    for (const child of children) {
      const cy = place(child.id, depth + 1);
      if (cy !== null) {
        childYs.push(cy);
        edges.push({
          fromId: id,
          toId: child.id,
          onActivePath: activeSet.has(id) && activeSet.has(child.id),
        });
      }
    }

    const row = childYs.length
      ? (childYs[0] + childYs[childYs.length - 1]) / 2
      : (nextLeafRow += 1, nextLeafRow - 1);

    const x = padX + depth * colGap;
    const y = padY + row * rowGap;
    const entry = {
      id,
      x,
      y,
      depth,
      onActivePath: activeSet.has(id),
    };
    positions.set(id, entry);
    nodes.push(entry);
    return row;
  };

  if (weave.rootId && weave.nodes[weave.rootId]) {
    place(weave.rootId, 0);
  }

  const maxRow = Math.max(1, nextLeafRow);
  return {
    nodes,
    edges,
    positions,
    cardW,
    cardH,
    width: Math.max(480, padX * 2 + maxDepth * colGap + cardW),
    height: Math.max(320, padY * 2 + (maxRow - 1) * rowGap + cardH),
  };
}

export function deleteSubtree(weave, nodeId) {
  if (!nodeId || nodeId === weave.rootId) return false;
  const target = weave.nodes[nodeId];
  if (!target) return false;
  const parentId = target.parentId || weave.rootId;

  const toDelete = new Set();
  const stack = [nodeId];
  while (stack.length) {
    const id = stack.pop();
    if (toDelete.has(id)) continue;
    toDelete.add(id);
    for (const child of getChildren(weave, id)) {
      stack.push(child.id);
    }
  }
  for (const id of toDelete) {
    delete weave.nodes[id];
  }
  if (toDelete.has(weave.activeId)) {
    weave.activeId = parentId;
  }
  pruneUnusedMedia(weave);
  weave.updatedAt = Date.now();
  return true;
}

function pruneUnusedMedia(weave) {
  const referenced = new Set();
  for (const node of Object.values(weave.nodes)) {
    for (const block of node.blocks || []) {
      if (block.type === 'image' && block.blobRef) {
        referenced.add(block.blobRef);
      }
    }
  }
  for (const ref of Object.keys(weave.media)) {
    if (!referenced.has(ref)) delete weave.media[ref];
  }
}

export function serializeWeave(weave, { includeMedia = true } = {}) {
  const nodes = {};
  for (const [id, n] of Object.entries(weave.nodes)) {
    nodes[id] = {
      id: n.id,
      parentId: n.parentId,
      kind: n.kind,
      blocks: n.blocks.map(cloneBlock),
      arm: {
        model: n.arm?.model ?? null,
        substrate: n.arm?.substrate ?? 'raw',
        params: safeShallowObj(n.arm?.params),
        recipe: n.arm?.recipe ?? null,
      },
      meta: safeShallowObj(n.meta),
      createdAt: n.createdAt,
    };
  }
  const media = {};
  if (includeMedia) {
    for (const [ref, entry] of Object.entries(weave.media)) {
      // Omit transient thumbDataUrl from serialized exports/saves to stay well
      // under loom_api's 25 MiB payload cap (rebuilt lazily when needed).
      const { thumbDataUrl: _omitThumb, ...persisted } = entry;
      media[ref] = persisted;
    }
  }
  return {
    version: WEAVE_VERSION,
    id: weave.id,
    title: weave.title,
    rootId: weave.rootId,
    activeId: weave.activeId,
    nodes,
    media,
    ...(weave.settings ? { settings: weave.settings } : {}),
    updatedAt: weave.updatedAt,
  };
}

// The document settings a weave was written with: its system prompt, the
// presets applied to it and its sampler overrides. Null on a weave saved
// before they were stored, which is different from "none set".
function readWeaveSettings(raw) {
  if (!raw || typeof raw !== 'object') return null;
  return {
    systemPrompt: typeof raw.systemPrompt === 'string' ? raw.systemPrompt : '',
    presetIds: Array.isArray(raw.presetIds) ? raw.presetIds.filter((p) => typeof p === 'string' && p) : [],
    params: safeShallowObj(raw.params),
  };
}

export function deserializeWeave(raw) {
  const obj = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (!obj || typeof obj !== 'object' || !obj.nodes || typeof obj.nodes !== 'object') {
    throw new Error('Invalid weave format: missing nodes.');
  }
  const nodes = {};
  for (const [id, n] of Object.entries(obj.nodes)) {
    if (!isSafeKey(id) || !n || typeof n !== 'object') continue;
    const safeId = isSafeKey(n.id) ? n.id : id;
    nodes[safeId] = makeNode({
      id: safeId,
      parentId: isSafeKey(n.parentId) ? n.parentId : null,
      kind: n.kind || 'human',
      blocks: n.blocks,
      arm: n.arm,
      meta: n.meta,
      createdAt: Number(n.createdAt) || Date.now(),
    });
  }
  const hasNode = (k) => isSafeKey(k) && Object.prototype.hasOwnProperty.call(nodes, k);
  const rootId = hasNode(obj.rootId)
    ? obj.rootId
    : Object.values(nodes).find((n) => !n.parentId)?.id;
  if (!rootId) throw new Error('Invalid weave format: missing root node.');
  const activeId = hasNode(obj.activeId) ? obj.activeId : rootId;
  const media = {};
  if (obj.media && typeof obj.media === 'object') {
    for (const [ref, entry] of Object.entries(obj.media)) {
      if (isSafeKey(ref) && entry && isSafeImageDataUrl(entry.dataUrl)) {
        media[ref] = {
          blobRef: ref,
          dataUrl: entry.dataUrl,
          mediaType: entry.mediaType || 'image/jpeg',
          w: Number(entry.w) || 0,
          h: Number(entry.h) || 0,
          name: String(entry.name || ''),
        };
      }
    }
  }
  return {
    version: WEAVE_VERSION,
    id: obj.id || makeId('w'),
    title: String(obj.title || 'Untitled weave'),
    rootId,
    activeId,
    nodes,
    media,
    settings: readWeaveSettings(obj.settings),
    updatedAt: Number(obj.updatedAt) || Date.now(),
  };
}
