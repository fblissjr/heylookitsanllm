// Chat multimodal attachments: staging, pricing, image budgets, paste/drop,
// and Messages content-block assembly / edit round-tripping.

import { createEl } from '../../js/utils.js';
import { api } from '../../js/api.js';
import {
  prepareImage,
  resizeImageTo,
  createThumbnailBlob,
  blobToBase64,
  MAX_EDGE_PX,
  imageBudgetOptions,
  nearestImageBudget,
  readVisionGeometry,
} from '../../js/image-prep.js';
import { extractDataTransferMediaFiles } from '../../js/clipboard-media.js';

// Pinned by tests/contract/test_model_load.py (2 * MAX_ATTACH_IMAGES <= image_plan.MAX_SIZES).
const MAX_ATTACH_IMAGES = 8;
const MAX_ATTACH_AUDIO = 2;
const MAX_ATTACH_VIDEO = 2;
const MAX_ATTACH_VIDEO_BYTES = 32 * 1024 * 1024;

export const ATTACH_KINDS = {
  image: {
    key: 'image',
    mime: 'image/', cap: 'vision', stateKey: 'pendingImages', max: MAX_ATTACH_IMAGES,
    label: 'image',
    prepare: async (f, ctx) => {
      const budgetTokens = ctx ? currentBudgetTokens(ctx) : null;
      const vision = ctx ? currentVisionGeometry(ctx) : null;
      const { blob, mediaType, resized, width, height, sourceWidth, sourceHeight } = await prepareImage(
        f,
        { budgetTokens, vision },
      );
      const thumbBlob = await createThumbnailBlob(blob);
      return { blob, previewUrl: URL.createObjectURL(thumbBlob), mediaType, resized, sourceBytes: f.size,
               original: f, width, height, sourceWidth, sourceHeight,
               maxTokens: budgetTokens, sizedFor: sizingKey(budgetTokens, vision) };
    },
  },
  audio: {
    key: 'audio',
    mime: 'audio/', cap: 'audio', stateKey: 'pendingAudio', max: MAX_ATTACH_AUDIO,
    label: 'audio clip',
    prepare: async (f) => ({ blob: f, mediaType: f.type, name: f.name }),
  },
  video: {
    key: 'video',
    mime: 'video/', cap: 'video', stateKey: 'pendingVideo', max: MAX_ATTACH_VIDEO,
    maxBytes: MAX_ATTACH_VIDEO_BYTES,
    label: 'video clip',
    prepare: async (f) => ({
      blob: f,
      mediaType: f.type || 'video/mp4',
      name: f.name,
      sizeBytes: f.size,
    }),
  },
};

export function blockFingerprint(b) {
  const src = b.source;
  if (!src) return b.type;
  if (src.type === 'url') return `${b.type}:${src.url}`;
  if (src.type === 'frames') {
    return `${b.type}:frames:${src.frames?.length ?? 0}:${src.fps ?? ''}`;
  }
  return `${b.type}:${src.media_type}:${src.data?.length ?? 0}`;
}

const EXT_BY_KIND = {
  image: /\.(png|jpe?g|webp|gif|heic|heif|avif|bmp)$/i,
  audio: /\.(wav|mp3|m4a|aac|ogg|opus|flac|caf)$/i,
  video: /\.(mp4|mov|m4v|webm|mkv)$/i,
};

function matchesAttachKind(file, kind) {
  if (!file) return false;
  if (file.type) {
    if (file.type === 'image/svg+xml') return false;
    return file.type.startsWith(kind.mime);
  }
  return Boolean(EXT_BY_KIND[kind.key]?.test(file.name || ''));
}

export function attachableFiles(files) {
  const kinds = Object.values(ATTACH_KINDS);
  return [...files].filter((f) => kinds.some((k) => matchesAttachKind(f, k)));
}

export function clipboardFiles(e) {
  return extractDataTransferMediaFiles(e.clipboardData, {
    acceptMimes: Object.values(ATTACH_KINDS).map((k) => k.mime),
  });
}

export function willStageAny(ctx, files, role = 'user') {
  if (role !== 'user' && ctx.chat.currentProvider() === 'mlx') return false;
  const caps = ctx.chat.currentCaps();
  return Object.values(ATTACH_KINDS).some((k) => (k.key !== 'video' || role === 'user')
    && caps.includes(k.cap)
    && files.some((f) => matchesAttachKind(f, k)));
}

export function wirePasteAttach(ctx) {
  document.addEventListener('paste', (e) => {
    if (!ctx.active) return;
    const t = e.target;
    const editable = t?.isContentEditable
      || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t?.tagName ?? '');
    if (editable && t !== ctx.state.textarea) return;
    const files = attachableFiles(clipboardFiles(e));
    if (!files.length) return;
    if (willStageAny(ctx, files)) e.preventDefault();
    addFiles(ctx, files);
  }, { signal: ctx.signal });
}

export function wireDropAttach(ctx, el) {
  const isFileDrag = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
  const setOver = (on) => el.classList.toggle('chat__thread--dragover', on);
  let depth = 0;

  el.addEventListener('dragenter', (e) => {
    if (!ctx.active || !isFileDrag(e)) return;
    e.preventDefault();
    depth += 1;
    setOver(true);
  });
  el.addEventListener('dragover', (e) => {
    if (!ctx.active || !isFileDrag(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  });
  el.addEventListener('dragleave', (e) => {
    if (!isFileDrag(e)) return;
    depth = Math.max(depth - 1, 0);
    if (!depth) setOver(false);
  });
  el.addEventListener('drop', (e) => {
    if (!ctx.active || !isFileDrag(e)) return;
    e.preventDefault();
    depth = 0;
    setOver(false);
    addFiles(ctx, e.dataTransfer?.files ?? []);
  });

  const swallow = (e) => { if (ctx.active && isFileDrag(e)) e.preventDefault(); };
  window.addEventListener('dragover', swallow, { signal: ctx.signal });
  window.addEventListener('drop', swallow, { signal: ctx.signal });
}

function composerTarget(ctx) {
  return {
    role: 'user',
    list: (kind) => ctx.state[kind.stateKey],
    render: () => renderAttachStrip(ctx),
  };
}

export function addFiles(ctx, files, target = composerTarget(ctx)) {
  const all = [...files];
  if (all.length && !attachableFiles(all).length) {
    const caps = ctx.chat.currentCaps();
    const takes = Object.values(ATTACH_KINDS)
      .filter((k) => caps.includes(k.cap)).map((k) => `${k.label}s`);
    ctx.chat.showStatus(takes.length
      ? `Nothing attachable there -- ${takes.join(' or ')} only.`
      : 'This model takes text only.', true);
    return;
  }
  for (const kind of Object.values(ATTACH_KINDS)) {
    addPendingFiles(ctx, all.filter((f) => matchesAttachKind(f, kind)), kind, target);
  }
}

async function addPendingFiles(ctx, files, kind, target = composerTarget(ctx)) {
  if (!files.length) return;
  if (!ctx.chat.currentCaps().includes(kind.cap)) {
    ctx.chat.showStatus(`This model does not take ${kind.label}s -- pick a model that does.`, true);
    return;
  }
  if (target.role !== 'user' && ctx.chat.currentProvider() === 'mlx') {
    const article = /^[aeiou]/i.test(target.role) ? 'an' : 'a';
    ctx.chat.showStatus(`This model puts ${kind.label}s on user messages only -- `
      + `a gguf model can attach one to ${article} ${target.role} message.`, true);
    return;
  }
  let accepted = [...files];
  if (kind.maxBytes) {
    const oversized = accepted.filter((f) => f.size > kind.maxBytes);
    if (oversized.length) {
      const limitMb = Math.round(kind.maxBytes / (1024 * 1024));
      ctx.chat.showStatus(`${kind.label[0].toUpperCase()}${kind.label.slice(1)} exceeds ${limitMb} MB limit.`, true);
      accepted = accepted.filter((f) => f.size <= kind.maxBytes);
      if (!accepted.length) return;
    }
  }
  const pendingAtStart = target.list(kind);
  // Process files sequentially so staging multiple 12-48 MP iPhone camera photos
  // never decodes all full-resolution ImageBitmaps simultaneously against iOS Jetsam.
  const reads = [];
  for (const f of accepted) {
    if (!ctx.alive || target.list(kind) !== pendingAtStart) break;
    reads.push(await kind.prepare(f, ctx).catch(() => null));
  }
  if (!ctx.alive) {
    for (const r of reads) {
      if (r?.previewUrl) URL.revokeObjectURL(r.previewUrl);
    }
    return;
  }
  const pending = target.list(kind);
  if (pending !== pendingAtStart) {
    for (const r of reads) {
      if (r?.previewUrl) URL.revokeObjectURL(r.previewUrl);
    }
    ctx.chat.showStatus(`Attachment discarded -- the composer was cleared while it was still loading.`, true);
    return;
  }
  const usable = reads.filter(Boolean);
  if (!usable.length) return;
  const room = Math.max(kind.max - pending.length, 0);
  const excess = usable.slice(room);
  for (const ex of excess) {
    if (ex?.previewUrl) URL.revokeObjectURL(ex.previewUrl);
  }
  const staged = usable.slice(0, room);
  pending.push(...staged);
  target.render();
  if (kind.key === 'image' && pending === ctx.state.pendingImages) priceStagedImages(ctx);
  // `resized` is also true for a HEIC converted at its own size.
  const shrunk = staged.filter((e) => e.resized && Math.max(e.sourceWidth, e.sourceHeight) > MAX_EDGE_PX).length;
  if (shrunk) {
    ctx.chat.showStatus(`${shrunk === 1 ? 'Image' : `${shrunk} images`} scaled down to ${MAX_EDGE_PX}px for upload.`);
  }
  if (usable.length > room) {
    ctx.chat.showStatus(`${kind.max} ${kind.label} max -- ${usable.length - room} not attached.`);
  }
}

export async function priceStagedImages(ctx) {
  const s = ctx.state;
  const imgs = s.pendingImages;
  const id = s.modelSelect.value;
  if (!imgs?.length || !id) return;
  const key = sizingKey(currentBudgetTokens(ctx), currentVisionGeometry(ctx));
  if (imgs.some((i) => i.sizedFor !== key)) { // the model changed under them
    await resizeStagedImages(ctx);
    return;
  }
  const sized = imgs.filter((i) => i.width > 0 && i.height > 0 && i.sourceWidth > 0);
  for (const img of imgs) {
    if (!sized.includes(img)) img.plan = { note: 'size unknown' };
  }
  if (!sized.length) {
    paintStagedPlans(ctx);
    return;
  }
  if (!s.loadedIds.has(id)) {
    for (const img of sized) img.plan = { note: `load ${id} to see what this image costs` };
    paintStagedPlans(ctx);
    return;
  }
  let res;
  try {
    res = await api.imagePlan(id, {
      sizes: sized.flatMap((i) => [[i.width, i.height], [i.sourceWidth, i.sourceHeight]]),
      budgets: sized.flatMap((i) => [i.maxTokens, i.maxTokens]),
    }, { signal: ctx.signal });
  } catch (e) {
    if (!ctx.alive || s.pendingImages !== imgs || s.modelSelect.value !== id) return;
    for (const img of sized) img.plan = { note: `cost unavailable: ${e.message}` };
    paintStagedPlans(ctx);
    return;
  }
  if (!ctx.alive || s.pendingImages !== imgs || s.modelSelect.value !== id) return;
  sized.forEach((img, k) => {
    const staged = res.images[2 * k];
    const source = res.images[2 * k + 1];
    const t = source?.target;
    // Nothing to offer when the engine would spend the same tokens either way.
    const fits = !t || source.tokens === staged?.tokens || (t[0] === img.width && t[1] === img.height);
    img.plan = {
      model: id, tokens: staged?.tokens,
      fit: fits ? null : { w: t[0], h: t[1], tokens: source.tokens },
      fitUnknown: !t,
    };
  });
  paintStagedPlans(ctx);
}

async function fitStagedImage(ctx, img) {
  const fit = img.plan?.fit;
  if (!fit || !img.original) return;
  const out = await resizeImageTo(img.original, fit.w, fit.h);
  if (!ctx.alive || !ctx.state.pendingImages.includes(img)) return;
  if (!out) {
    ctx.chat.showStatus('Could not resize that image here -- it is still attached as it was.', true);
    return;
  }
  const thumbBlob = await createThumbnailBlob(out.blob);
  if (!ctx.alive || !ctx.state.pendingImages.includes(img)) return;
  if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
  Object.assign(img, { blob: out.blob, mediaType: out.mediaType, width: out.width,
                       height: out.height, previewUrl: URL.createObjectURL(thumbBlob), resized: true });
  ctx.chat.showStatus(`Image resized to ${fit.w}×${fit.h}, the size ${img.plan.model} uses.`);
  renderAttachStrip(ctx);
  await priceStagedImages(ctx);
}

export function clearPendingAttachments(ctx) {
  for (const img of ctx.state.pendingImages ?? []) {
    if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
  }
  for (const clip of ctx.state.pendingAudio ?? []) {
    if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl);
  }
  for (const clip of ctx.state.pendingVideo ?? []) {
    if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl);
  }
  ctx.state.pendingImages = [];
  ctx.state.pendingAudio = [];
  ctx.state.pendingVideo = [];
  renderAttachStrip(ctx);
}

function thumbCost(img) {
  const plan = img.plan;
  if (!plan) return null;
  if (plan.note) {
    return createEl('span', { class: 'attach-thumb__cost muted', title: plan.note }, ['?']);
  }
  const title = `Adds about ${plan.tokens} tokens to the prompt on ${plan.model}`
    + (plan.fitUnknown ? '. This engine does not report the size it resizes images to, so there is nothing to fit.' : '');
  return createEl('span', { class: 'attach-thumb__cost', title }, [`${plan.tokens}t`]);
}

function thumbFit(img, onFit) {
  const fit = img.plan?.fit;
  if (!fit || !onFit) return null;
  const up = fit.tokens > img.plan.tokens;
  const label = `${up ? 'Full resolution' : 'Shrink'} for ${img.plan.model}: resize to `
    + `${fit.w}×${fit.h}, about ${fit.tokens} tokens (now ${img.plan.tokens})`;
  const b = createEl('button', { class: 'attach-thumb__fit', type: 'button', title: label,
                                 'aria-label': label }, [up ? 'Full res' : 'Shrink']);
  b.addEventListener('click', () => onFit(img));
  return b;
}

function paintStagedPlans(ctx) {
  const s = ctx.state;
  const thumbs = [...s.attachStrip.querySelectorAll(
    ':scope > .attach-thumb:not(.attach-thumb--audio):not(.attach-thumb--video)')];
  if (thumbs.length !== s.pendingImages.length) {
    renderAttachStrip(ctx);
    return;
  }
  s.pendingImages.forEach((img, i) => {
    const el = thumbs[i];
    el.querySelectorAll('.attach-thumb__cost, .attach-thumb__fit').forEach((n) => n.remove());
    const parts = [thumbCost(img), thumbFit(img, (target) => fitStagedImage(ctx, target))].filter(Boolean);
    el.append(...parts);
  });
}

export function renderMediaStrip(host, media, onChange, onFit = null) {
  const src = (entry) => (entry.kept ? blockSourceUrl(entry.kept) : entry.previewUrl);
  const removeBtn = (label, fn) => {
    const b = createEl('button', { class: 'attach-thumb__remove', title: label, 'aria-label': label }, ['×']);
    b.addEventListener('click', fn);
    return b;
  };
  const drop = (list, i) => {
    const [removed] = list.splice(i, 1);
    if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
    onChange();
  };
  const videos = media.video ?? [];
  host.hidden = !media.image.length && !media.audio.length && !videos.length;
  const imageThumbs = media.image.map((img, i) => createEl('div', { class: 'attach-thumb' }, [
    createEl('img', { src: src(img), alt: '', decoding: 'async', loading: 'lazy' }),
    removeBtn(`Remove image ${i + 1}`, () => drop(media.image, i)),
    thumbCost(img),
    thumbFit(img, onFit),
  ]));
  const audioChips = media.audio.map((clip, i) => createEl('div', { class: 'attach-thumb attach-thumb--audio' }, [
    createEl('span', { class: 'attach-thumb__audio-name', title: clip.name || 'audio' },
      [clip.name || 'audio']),
    removeBtn(`Remove audio ${clip.name || i + 1}`, () => drop(media.audio, i)),
  ]));
  const videoChips = videos.map((clip, i) => {
    const sizeLabel = clip.sizeBytes ? ` (${(clip.sizeBytes / (1024 * 1024)).toFixed(1)} MB)` : '';
    const name = clip.name || (clip.kept?.source?.type === 'frames'
      ? `video (${clip.kept.source.frames?.length ?? 0} frames)` : 'video');
    return createEl('div', { class: 'attach-thumb attach-thumb--video' }, [
      createEl('span', { class: 'attach-thumb__video-name', title: `${name}${sizeLabel}` },
        [`${name}${sizeLabel}`]),
      removeBtn(`Remove video ${clip.name || i + 1}`, () => drop(videos, i)),
    ]);
  });
  host.replaceChildren(...imageThumbs, ...audioChips, ...videoChips);
}

export function currentVisionGeometry(ctx) {
  const s = ctx.state;
  const id = s.modelSelect?.value;
  if (!id) return null;
  return s.adminRows?.get(id)?.engine?.vision
    ?? s.models?.find((m) => m.id === id)?.engine?.vision
    ?? null;
}

// The budget in force: the choice, or its nearest equivalent on this model.
export function currentBudgetTokens(ctx) {
  return nearestImageBudget(ctx.state.imageBudget, currentVisionGeometry(ctx));
}

// What a staged picture was sized for. Auto sizes the same for every model.
function sizingKey(budget, vision) {
  if (!budget) return 'auto';
  const g = readVisionGeometry(vision);
  return [budget, g.patchAlignPx, Boolean(g.supportedSoftTokens)].join(':');
}

async function applyImageBudget(ctx, budget) {
  if (ctx.state.imageBudget === budget) return;
  ctx.state.imageBudget = budget;
  await resizeStagedImages(ctx);
}

async function resizeStagedImages(ctx) {
  const s = ctx.state;
  const seq = (s.imageBudgetSeq = (s.imageBudgetSeq ?? 0) + 1);
  const imgs = s.pendingImages ?? [];
  if (!imgs.length) return;
  const budgetTokens = currentBudgetTokens(ctx);
  const vision = currentVisionGeometry(ctx);
  const sizedFor = sizingKey(budgetTokens, vision);
  for (const img of imgs) {
    img.sizedFor = sizedFor;
    if (!img.original) continue;
    let out;
    let thumbBlob;
    try {
      out = await prepareImage(img.original, { budgetTokens, vision });
      thumbBlob = await createThumbnailBlob(out.blob);
    } catch {
      continue;
    }
    if (!ctx.alive || s.imageBudgetSeq !== seq || !s.pendingImages.includes(img)) return;
    if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
    Object.assign(img, {
      blob: out.blob,
      mediaType: out.mediaType,
      width: out.width,
      height: out.height,
      previewUrl: URL.createObjectURL(thumbBlob),
      resized: out.resized,
      maxTokens: budgetTokens,
    });
  }
  if (!ctx.alive || s.imageBudgetSeq !== seq) return;
  renderAttachStrip(ctx);
  await priceStagedImages(ctx);
}

function buildAttachBudgetPicker(ctx) {
  const active = currentBudgetTokens(ctx);
  const groupName = 'chat-image-budget';
  const items = [];
  for (const budget of [...imageBudgetOptions(currentVisionGeometry(ctx)), null]) {
    const inputId = `${groupName}-${budget ?? 'auto'}`;
    const radio = createEl('input', {
      type: 'radio',
      id: inputId,
      name: groupName,
      value: String(budget ?? 'auto'),
      class: 'sr-only attach-budget__input',
      checked: budget === active,
    });
    radio.addEventListener('change', () => {
      if (radio.checked) applyImageBudget(ctx, budget);
    });
    const label = createEl('label', {
      for: inputId,
      class: 'attach-budget__opt',
      title: budget ? `About ${budget} tokens per picture` : "The model's own size",
    }, [budget ? `~${budget}t` : 'Auto']);
    items.push(radio, label);
  }
  return createEl('fieldset', { class: 'attach-budget' }, [
    createEl('legend', { class: 'sr-only' }, ['Image detail budget']),
    ...items,
  ]);
}

export function renderAttachStrip(ctx) {
  const s = ctx.state;
  renderMediaStrip(
    s.attachStrip,
    { image: s.pendingImages, audio: s.pendingAudio, video: s.pendingVideo },
    () => renderAttachStrip(ctx),
    (img) => fitStagedImage(ctx, img),
  );
  if (s.pendingImages?.length) {
    s.attachStrip.append(buildAttachBudgetPicker(ctx));
  }
  s.stagedRev = (s.stagedRev ?? 0) + 1;
  // Every change to what is staged ends here: read it before the send.
  if (s.pendingImages?.length || s.pendingAudio?.length || s.pendingVideo?.length) ctx.chat.warmSoon();
}

export function hasBlocks(msg, type) {
  return Boolean(msg.content_blocks?.some((b) => b.type === type));
}

export function hasMediaBlocks(msg) {
  return hasBlocks(msg, 'image') || hasBlocks(msg, 'audio') || hasBlocks(msg, 'video');
}

export function blockSourceUrl(b) {
  return b.source.type === 'url'
    ? b.source.url
    : `data:${b.source.media_type};base64,${b.source.data}`;
}

const encodeMediaEntry = (entry, type) => (entry.kept
  ? Promise.resolve(entry.kept)
  : blobToBase64(entry.blob).then((data) => ({
    type, source: { type: 'base64', media_type: entry.mediaType, data },
    ...(entry.maxTokens ? { max_tokens: entry.maxTokens } : {}),
  })));

export async function buildContentBlocks(text, images, audio, video = []) {
  // Encode sequentially (one blob at a time) so sending multiple images or
  // multi-MB video clips never spikes simultaneous base64 copies in iOS WebKit.
  const blocks = [];
  for (const img of images) blocks.push(await encodeMediaEntry(img, 'image'));
  for (const clip of audio) blocks.push(await encodeMediaEntry(clip, 'audio'));
  for (const clip of video) blocks.push(await encodeMediaEntry(clip, 'video'));
  if (text) blocks.push({ type: 'text', text });
  return blocks;
}

export async function editedContentBlocks(original, text, images, audio, video = []) {
  const entries = [
    ...images.map((e) => [e, 'image']),
    ...audio.map((e) => [e, 'audio']),
    ...video.map((e) => [e, 'video']),
  ];
  const keptLeft = new Map();
  for (const [e] of entries) {
    if (!e.kept) continue;
    const key = blockFingerprint(e.kept);
    keptLeft.set(key, (keptLeft.get(key) ?? 0) + 1);
  }
  const fresh = entries.filter(([e]) => !e.kept);
  const blocks = [];
  let textPlaced = false;
  for (const b of original ?? []) {
    if (b.type === 'text') {
      if (!textPlaced && text) { blocks.push({ type: 'text', text }); }
      textPlaced = true;
      continue;
    }
    const key = blockFingerprint(b);
    const left = keptLeft.get(key) ?? 0;
    if (left > 0) {
      blocks.push(b);
      keptLeft.set(key, left - 1);
    }
  }
  for (const [e, type] of fresh) {
    blocks.push(await encodeMediaEntry(e, type));
  }
  if (!textPlaced && text) blocks.push({ type: 'text', text });
  return blocks;
}
