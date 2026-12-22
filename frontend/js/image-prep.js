// Staging-time image preparation: cap the resolution, and hold BYTES rather
// than base64 until the moment of send.
//
// WHY. Measured through the real staging path: eight 3MB photos from a camera
// roll became a single 32MB POST (base64 is 1.33x, exactly). Sustained radio
// transmit is one of the largest discrete power draws on a phone, and the page
// also held three simultaneous copies of that base64 -- the retained data URL,
// the slice taken to build the content block, and the JSON string of the whole
// body. Nothing anywhere downscaled: the file that left the camera roll was the
// file that went on the wire, to be painted in a 260px box.
//
// WHAT THIS DOES NOT DECIDE. How much resolution a vision model can actually
// use is a MODEL question, not a transport one, and the answer is not uniform:
// the Qwen-VL family in the local model folders declares dynamic resolution
// (preprocessor_config.json: `size.longest_edge` is a PIXEL BUDGET of 16777216,
// ~4096x4096), so it consumes what it is given and pays for it in vision tokens
// and prefill; a fixed-input tower discards the surplus instead. MAX_EDGE_PX
// below is therefore a deliberate default, not a derived one -- it is the knob
// to turn if image detail matters more to you than upload size and prefill.

import { releaseCanvas } from './utils.js';

// Longest edge, in pixels, that a staged image is reduced to in 'auto' mode.
export const MAX_EDGE_PX = 2048;
// Longest edge for composer/stage preview thumbnails so @3x mobile WebKit
// does not allocate full-resolution GPU textures for tiny 48-96 px tiles.
export const THUMB_MAX_EDGE_PX = 240;
// iOS Safari / WebKit hard canvas pixel ceiling (4096 x 4096 = 16,777,216 px).
const MAX_CANVAS_PIXELS = 16_777_216;

// Token budgets the composer offers for a picture, besides Auto (the model's own
// size). Only sizes that change something on the selected model: Gemma 4 resizes
// every picture to fill one of its steps, so it gets the steps other than its
// default; the others spend what the pixels cost.
const PIXEL_BUDGETS = Object.freeze([256, 512, 1024]);
const MIN_OFFERED_STEP = 100; // Gemma's smallest step loses the picture

export function imageBudgetOptions(vision) {
  const { supportedSoftTokens: steps, maxSoftTokens: auto } = readVisionGeometry(vision);
  if (steps) return steps.filter((t) => t >= MIN_OFFERED_STEP && t !== auto);
  return PIXEL_BUDGETS.filter((t) => !auto || t < auto);
}

/** The offered budget closest to one chosen on another model. */
export function nearestImageBudget(budget, vision) {
  if (!budget) return null;
  const { supportedSoftTokens: steps, maxSoftTokens: auto } = readVisionGeometry(vision);
  const off = (t) => Math.abs(Math.log(t / budget));
  const best = [...imageBudgetOptions(vision), ...(steps && auto ? [auto] : [])]
    .reduce((a, b) => (a === null || off(b) < off(a) ? b : a), null);
  return best === auto ? null : best;
}

function unwrapFactInt(entry) {
  const raw = (entry && typeof entry === 'object' && 'value' in entry) ? entry.value : entry;
  return Number.isInteger(raw) && raw > 0 ? raw : null;
}

export function readVisionGeometry(vision) {
  if (!vision || typeof vision !== 'object') {
    return { patchAlignPx: 32, minPixels: null, maxPixels: null, maxSoftTokens: null, supportedSoftTokens: null };
  }
  return {
    patchAlignPx: unwrapFactInt(vision.patch_align_px) ?? 32,
    minPixels: unwrapFactInt(vision.min_pixels),
    maxPixels: unwrapFactInt(vision.max_pixels),
    maxSoftTokens: unwrapFactInt(vision.max_soft_tokens),
    supportedSoftTokens: (() => {
      const raw = vision.supported_soft_tokens;
      const steps = Array.isArray(raw) ? raw : raw?.value;
      return Array.isArray(steps) && steps.length ? steps : null;
    })(),
  };
}

// The size a stepped processor (Gemma 4) resizes a picture to: the largest on
// the patch grid that fits the step. Staged at that size, the engine leaves it be.
export function fillStepSize(width, height, step, align) {
  const f = Math.sqrt((step * align * align) / (width * height));
  const snap = (v) => Math.max(1, Math.floor((f * v) / align)) * align;
  return [snap(width), snap(height)];
}

export function solveAlignedSizeForBudget(
  width,
  height,
  { maxTokens, patchAlignPx = 32, minPixels = null, maxPixels = null, maxSoftTokens = null } = {},
) {
  const align = Math.max(1, Math.trunc(patchAlignPx || 32));
  const w = Math.max(1, Math.trunc(width));
  const h = Math.max(1, Math.trunc(height));

  let effTokens = Math.max(1, Math.trunc(maxTokens));
  if (maxSoftTokens && maxSoftTokens > 0) {
    effTokens = Math.min(effTokens, Math.trunc(maxSoftTokens));
  }

  const tokenPx = align * align;
  let budgetPx = effTokens * tokenPx;
  if (maxPixels && maxPixels > 0) {
    budgetPx = Math.min(budgetPx, Math.trunc(maxPixels));
    effTokens = Math.max(1, Math.min(effTokens, Math.floor(budgetPx / tokenPx)));
  }

  let minPx = Math.max(tokenPx, Math.trunc(minPixels || 0));
  if (maxPixels && maxPixels > 0) minPx = Math.min(minPx, Math.trunc(maxPixels));
  if (budgetPx < minPx) {
    budgetPx = minPx;
    effTokens = Math.max(effTokens, Math.ceil(minPx / tokenPx));
  }

  const srcPx = w * h;
  let scale = 1.0;
  if (srcPx > budgetPx) scale = Math.sqrt(budgetPx / srcPx);
  else if (srcPx < minPx) scale = Math.sqrt(minPx / srcPx);

  let gw = Math.max(1, Math.round((w * scale) / align));
  let gh = Math.max(1, Math.round((h * scale) / align));
  const aspect = w / h;

  while (gw * gh > effTokens && (gw > 1 || gh > 1)) {
    if (gw === 1) {
      gh -= 1;
    } else if (gh === 1) {
      gw -= 1;
    } else {
      const errW = Math.abs(((gw - 1) / gh) - aspect);
      const errH = Math.abs((gw / (gh - 1)) - aspect);
      if (errW <= errH) gw -= 1;
      else gh -= 1;
    }
  }

  let hardMaxTokens = (maxPixels && maxPixels > 0)
    ? Math.max(effTokens, Math.floor(maxPixels / tokenPx))
    : Math.max(effTokens, Math.ceil(minPx / tokenPx) + gw + gh);
  if (maxSoftTokens && maxSoftTokens > 0) {
    hardMaxTokens = Math.min(hardMaxTokens, Math.trunc(maxSoftTokens));
  }

  while (gw * gh * tokenPx < minPx) {
    let candW = (gw + 1) * gh <= effTokens ? [gw + 1, gh] : null;
    let candH = gw * (gh + 1) <= effTokens ? [gw, gh + 1] : null;
    if (!candW && !candH) {
      candW = (gw + 1) * gh <= hardMaxTokens ? [gw + 1, gh] : null;
      candH = gw * (gh + 1) <= hardMaxTokens ? [gw, gh + 1] : null;
    }
    if (!candW && !candH) break;
    if (candW && candH) {
      const errW = Math.abs((candW[0] / candW[1]) - aspect);
      const errH = Math.abs((candH[0] / candH[1]) - aspect);
      [gw, gh] = errW <= errH ? candW : candH;
    } else {
      [gw, gh] = candW || candH;
    }
  }

  return [gw * align, gh * align];
}

// JPEG quality for re-encoded photos. 0.85 is the usual "no visible loss at
// normal viewing" point and roughly halves the bytes versus 0.95.
const JPEG_QUALITY = 0.85;

// PNG in, PNG out: a re-encoded screenshot with text in it shows JPEG ringing,
// and flat UI colours are exactly what PNG compresses well. Everything else
// (JPEG, HEIC/HEIF off an iPhone, WebP) becomes JPEG.
const keepsPng = (type) => type === 'image/png';
// HEIC/HEIF off iOS Photos/Clipboard must always transcode to JPEG even when
// already <= MAX_EDGE_PX: desktop Chrome/Firefox cannot render `image/heic`
// thumbnails, and stdlib/Pillow on the server does not decode raw HEIC bytes.
// Check both MIME type and filename extension (iOS Files/drag can leave type empty).
const requiresJpegTranscode = (type, name = '') => (
  /^image\/hei[cf]/i.test(String(type || ''))
  || /\.hei[cf]$/i.test(String(name || ''))
);

function releaseDecoded(bitmap) {
  if (!bitmap) return;
  if (typeof bitmap.close === 'function') {
    bitmap.close();
  } else if ('src' in bitmap) {
    try { bitmap.src = ''; } catch { /* ignore */ }
  }
}

// Decode a file to something drawable, honouring EXIF orientation.
//
// The orientation is load-bearing, not a nicety: phone cameras routinely store
// a landscape sensor read plus a rotation flag, and a canvas draw that ignores
// the flag silently rotates the user's photo. `createImageBitmap` takes an
// explicit option for it; the <img> fallback applies it by default.
async function decode(file) {
  if (typeof createImageBitmap === 'function') {
    try {
      return await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch { /* fall through -- e.g. a format this path cannot decode */ }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error('decode failed'));
      img.src = url;
    });
    // decode() resolves once the bitmap is actually ready to draw; without it
    // a draw can land on an undecoded image in some engines.
    if (img.decode) { try { await img.decode(); } catch { /* onload was enough */ } }
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

const bitmapWidth = (b) => b.width ?? b.naturalWidth;
const bitmapHeight = (b) => b.height ?? b.naturalHeight;

function toBlob(canvas, type, quality) {
  if (canvas.convertToBlob) return canvas.convertToBlob({ type, quality });
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('encode failed'))), type, quality);
  });
}

// Prepare one image file for staging.
//
// Returns { blob, mediaType, width, height, sourceWidth, sourceHeight,
// resized }: `width`/`height` are what is staged, `source*` the original's
// (for "fit to model", which resizes from the original). `blob` may BE the
// original file -- an image already within the cap is passed through untouched
// rather than re-encoded, because a lossy round-trip that saves nothing is
// strictly worse than doing nothing.
//
// Never throws: any failure to decode or encode returns the original file. A
// downscale bug must not be able to lose the user's picture, and an image this
// path cannot read may still be one the model can.
export async function prepareImage(file, { budgetTokens = null, vision = null } = {}) {
  let bitmap = null;
  let canvas = null;
  try {
    bitmap = await decode(file);
    const w = bitmapWidth(bitmap);
    const h = bitmapHeight(bitmap);
    if (!w || !h) return { blob: file, mediaType: file.type, width: 0, height: 0, sourceWidth: 0, sourceHeight: 0, resized: false };

    let outW = w;
    let outH = h;
    let explicitBudget = false;
    const forceTranscode = requiresJpegTranscode(file.type, file.name);
    if (Number.isInteger(budgetTokens) && budgetTokens > 0) {
      explicitBudget = true;
      const geom = readVisionGeometry(vision);
      if (geom.supportedSoftTokens) {
        const filled = fillStepSize(w, h, budgetTokens, geom.patchAlignPx);
        // The engine enlarges a smaller picture itself; do not upload the extra pixels.
        if (filled[0] * filled[1] < w * h) [outW, outH] = filled;
      } else {
        [outW, outH] = solveAlignedSizeForBudget(w, h, { maxTokens: budgetTokens, ...geom });
      }
      if (!forceTranscode && outW === w && outH === h) {
        return { blob: file, mediaType: file.type, width: w, height: h, sourceWidth: w, sourceHeight: h, resized: false };
      }
    } else {
      const longest = Math.max(w, h);
      if (!forceTranscode && longest <= MAX_EDGE_PX) {
        return { blob: file, mediaType: file.type, width: w, height: h, sourceWidth: w, sourceHeight: h, resized: false };
      }
      if (longest > MAX_EDGE_PX) {
        const scale = MAX_EDGE_PX / longest;
        outW = Math.max(1, Math.round(w * scale));
        outH = Math.max(1, Math.round(h * scale));
      }
    }

    canvas = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(outW, outH)
      : Object.assign(document.createElement('canvas'), { width: outW, height: outH });
    const cx = canvas.getContext('2d');
    if (!cx) return { blob: file, mediaType: file.type, width: w, height: h, sourceWidth: w, sourceHeight: h, resized: false };
    cx.imageSmoothingQuality = 'high';
    cx.drawImage(bitmap, 0, 0, outW, outH);
    const type = keepsPng(file.type) ? 'image/png' : 'image/jpeg';
    const blob = await toBlob(canvas, type, JPEG_QUALITY);
    // In auto mode, a "downscale" that produced MORE bytes than it started with
    // is a loss on both counts (unless we had to transcode HEIC/HEIF to JPEG).
    // Under an explicit token budget, keep the solved pixel dimensions so the
    // model's vision token count actually shrinks.
    if (!blob || (!forceTranscode && !explicitBudget && blob.size >= file.size)) {
      return { blob: file, mediaType: file.type, width: w, height: h, sourceWidth: w, sourceHeight: h, resized: false };
    }
    return { blob, mediaType: type, width: outW, height: outH, sourceWidth: w, sourceHeight: h, resized: outW !== w || outH !== h || forceTranscode };
  } catch {
    return { blob: file, mediaType: file.type, width: 0, height: 0, sourceWidth: 0, sourceHeight: 0, resized: false };
  } finally {
    releaseDecoded(bitmap);
    releaseCanvas(canvas);
  }
}

// Resize an ORIGINAL to exactly w x h in one resample: "fit to model"
// (plan W4), where w x h is the size the model's own processor would resize
// it to, so the engine then does no resampling of its own. Unlike
// prepareImage this may grow the image past MAX_EDGE_PX: it is an explicit
// choice of detail over cost, and the cost is shown beside it. Returns null
// when the image cannot be decoded or encoded here.
export async function resizeImageTo(file, w, h) {
  let bitmap = null;
  let canvas = null;
  try {
    let targetW = Math.max(1, Math.round(w));
    let targetH = Math.max(1, Math.round(h));
    if (targetW * targetH > MAX_CANVAS_PIXELS) {
      const s = Math.sqrt(MAX_CANVAS_PIXELS / (targetW * targetH));
      targetW = Math.max(1, Math.floor(targetW * s));
      targetH = Math.max(1, Math.floor(targetH * s));
    }
    bitmap = await decode(file);
    canvas = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(targetW, targetH)
      : Object.assign(document.createElement('canvas'), { width: targetW, height: targetH });
    const cx = canvas.getContext('2d');
    if (!cx) return null;
    cx.imageSmoothingQuality = 'high';
    cx.drawImage(bitmap, 0, 0, targetW, targetH);
    const type = keepsPng(file.type) ? 'image/png' : 'image/jpeg';
    const blob = await toBlob(canvas, type, JPEG_QUALITY);
    return blob ? { blob, mediaType: type, width: targetW, height: targetH } : null;
  } catch {
    return null;
  } finally {
    releaseDecoded(bitmap);
    releaseCanvas(canvas);
  }
}

// Create a lightweight downscaled preview thumbnail Blob (<= maxEdge px) so
// tiny attachment/stage tiles never force @3x WebKit to decode full 2048 px
// bitmaps (~16 MB GPU textures) just to paint a 48-96 px thumbnail.
// Falls back to the original blob if already small or if decoding fails.
export async function createThumbnailBlob(source, { maxEdge = THUMB_MAX_EDGE_PX, quality = 0.78 } = {}) {
  if (!source) return source;
  let bitmap = null;
  let canvas = null;
  try {
    bitmap = await decode(source);
    const w = bitmapWidth(bitmap);
    const h = bitmapHeight(bitmap);
    const longest = Math.max(w, h);
    if (!w || !h || longest <= maxEdge) return source;
    const scale = maxEdge / longest;
    const outW = Math.max(1, Math.round(w * scale));
    const outH = Math.max(1, Math.round(h * scale));
    canvas = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(outW, outH)
      : Object.assign(document.createElement('canvas'), { width: outW, height: outH });
    const cx = canvas.getContext('2d');
    if (!cx) return source;
    cx.imageSmoothingQuality = 'medium';
    cx.drawImage(bitmap, 0, 0, outW, outH);
    const blob = await toBlob(canvas, 'image/jpeg', quality);
    return blob || source;
  } catch {
    return source;
  } finally {
    releaseDecoded(bitmap);
    releaseCanvas(canvas);
  }
}

// Blob -> bare base64 (no `data:` prefix), for the JSON wire.
//
// Called at SEND, one attachment at a time, so the base64 exists for as long as
// the request body is being built rather than for the whole time something sits
// staged in the composer.
export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const url = String(reader.result);
      resolve(url.slice(url.indexOf(',') + 1));
    };
    reader.onerror = () => reject(reader.error ?? new Error('read failed'));
    reader.readAsDataURL(blob);
  });
}
