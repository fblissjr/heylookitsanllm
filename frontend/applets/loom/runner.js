// Sequential Fork xN runner and media helpers for /loom.
// Reuses /js/streaming.js, /js/api.js, and /js/image-prep.js directly.

import { request, requestId } from '../../js/api.js';
import { streamMessages } from '../../js/streaming.js';
import { prepareImage, createThumbnailBlob, blobToBase64 } from '../../js/image-prep.js';
import { releaseCanvas } from '../../js/utils.js';

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image'));
    img.src = src;
  });
}

export async function prepareMediaFile(file) {
  const { blob, mediaType, width, height } = await prepareImage(file);
  const b64 = await blobToBase64(blob);
  const dataUrl = `data:${mediaType};base64,${b64}`;
  let thumbDataUrl = dataUrl;
  try {
    const thumbBlob = await createThumbnailBlob(blob);
    if (thumbBlob && thumbBlob !== blob) {
      const thumbB64 = await blobToBase64(thumbBlob);
      thumbDataUrl = `data:${thumbBlob.type || 'image/jpeg'};base64,${thumbB64}`;
    }
  } catch {
    // Fall back to full dataUrl if thumbnail encoding fails.
  }
  let w = width || 0;
  let h = height || 0;
  if (!w || !h) {
    try {
      if (typeof createImageBitmap === 'function') {
        const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
        w = bmp.width;
        h = bmp.height;
        bmp.close?.();
      } else {
        const img = await loadImageElement(dataUrl);
        w = img.naturalWidth;
        h = img.naturalHeight;
      }
    } catch {
      // Dimensions stay 0 if bitmap inspection fails; dataUrl is still valid.
    }
  }
  return {
    dataUrl,
    thumbDataUrl,
    mediaType,
    w,
    h,
    name: file.name || 'image',
  };
}

export async function buildReticleCrop(mediaEntry, reticle) {
  const img = await loadImageElement(mediaEntry.dataUrl);
  const nw = img.naturalWidth || mediaEntry.w || 512;
  const nh = img.naturalHeight || mediaEntry.h || 512;
  const side = Math.min(nw, nh, Math.max(96, Math.round(Math.min(nw, nh) * 0.34)));
  const cx = Math.round(reticle.x * nw);
  const cy = Math.round(reticle.y * nh);
  const sx = Math.max(0, Math.min(nw - side, cx - Math.floor(side / 2)));
  const sy = Math.max(0, Math.min(nh - side, cy - Math.floor(side / 2)));
  const outSide = Math.min(512, side);

  const canvas = document.createElement('canvas');
  try {
    canvas.width = outSide;
    canvas.height = outSide;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, sx, sy, side, side, 0, 0, outSide, outSide);

    // Mark exact reticle point inside the crop so the VLM sees the anchor.
    const px = ((cx - sx) / side) * outSide;
    const py = ((cy - sy) / side) * outSide;
    const r = Math.max(10, Math.round(outSide * 0.032));
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(20, 18, 15, 0.78)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = `600 ${Math.round(r * 1.15)}px -apple-system, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(reticle.n), px, py + 0.5);

    const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
    return {
      dataUrl,
      mediaType: 'image/jpeg',
      w: outSide,
      h: outSide,
      name: `crop-${reticle.n}.jpg`,
      label: `Tight crop around pinned region #${reticle.n} (${Math.round(reticle.x * 100)}%, ${Math.round(reticle.y * 100)}%)`,
    };
  } finally {
    releaseCanvas(canvas);
    try { img.src = ''; } catch { /* ignore */ }
  }
}

function cancelServerRequest(reqId) {
  if (!reqId) return Promise.resolve();
  return request('DELETE', `/v1/requests/${encodeURIComponent(reqId)}`).catch(() => null);
}

export function normalizeUsage(usage, performance) {
  const perf = performance || {};
  const cache = perf.cache || {};
  const u = usage || {};
  const promptTokens = Number(cache.prompt_tokens ?? u.input_tokens ?? 0) || 0;
  const cachedTokens = Number(cache.cached_tokens ?? u.cache_read_input_tokens ?? 0) || 0;
  const completionTokens = Number(u.output_tokens ?? 0) || 0;
  const tps = Number(perf.generation_tps ?? 0) || 0;
  const promptTps = Number(perf.prompt_tps ?? 0) || 0;
  const durationMs = Number(perf.generation_duration_ms ?? perf.request_duration_ms ?? 0) || 0;
  const out = {
    prompt_tokens: promptTokens,
    cached_tokens: cachedTokens,
    cache_outcome: cache.outcome ?? null,
    completion_tokens: completionTokens,
    tps: tps ? Math.round(tps * 10) / 10 : 0,
    prompt_tps: promptTps ? Math.round(promptTps * 10) / 10 : 0,
    duration_ms: durationMs ? Math.round(durationMs) : 0,
  };
  if (perf.decoding) out.decoding = perf.decoding;
  if (perf.speculative) out.speculative = perf.speculative;
  if (perf.sampling) out.sampling = perf.sampling;
  return out;
}

// Runs Fork xN strictly sequentially so Fork #1 warms PrefixCacheStore + VisionFeatureCache
// for Forks #2..N and respects heylook's process-wide B=1 FIFO generation gate.
export async function runSequentialForks({
  specs = null,
  count = specs?.length ?? 0,
  buildSpec = null,
  signal,
  stopOnError = true,
  onStartArm,
  onToken,
  onThinking,
  onProgress,
  onRetryWait,
  onCompleteArm,
  onErrorArm,
}) {
  const total = specs ? specs.length : count;
  for (let i = 0; i < total; i += 1) {
    if (signal?.aborted) break;
    let spec;
    try {
      spec = buildSpec ? await buildSpec(i) : specs[i];
    } catch (err) {
      onErrorArm?.(i, err);
      if (stopOnError) break;
      continue;
    }
    if (!spec || signal?.aborted) break;
    const reqId = requestId();
    const onAbort = () => { cancelServerRequest(reqId); };
    signal?.addEventListener('abort', onAbort, { once: true });

    onStartArm?.(i, spec, reqId);

    let failed = false;
    let transportFailure = false;
    try {
      await new Promise((resolve) => {
        streamMessages(spec.body, {
          signal,
          requestId: reqId,
          onToken: (delta, full) => onToken?.(i, delta, full, spec),
          onThinking: (delta, full) => onThinking?.(i, delta, full, spec),
          onProgress: (prefill) => onProgress?.(i, prefill, spec),
          onRetryWait: (wait, attempt) => onRetryWait?.(i, wait, attempt, spec),
          onComplete: ({ content, thinking, usage, performance, aborted }) => {
            onCompleteArm?.(i, {
              content,
              thinking,
              usage: normalizeUsage(usage, performance),
              aborted,
            }, spec);
            resolve();
          },
          onError: (err) => {
            failed = true;
            // A network/transport drop (e.g. iOS Safari tearing down SSE on lock)
            // has no HTTP status and is not an in-band API error: halt remaining
            // forks instead of launching arm 2/3 into a dead connection on resume.
            transportFailure = !err?.status && !err?.inBand;
            onErrorArm?.(i, err, spec);
            resolve();
          },
        });
      });
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }

    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden';
    if ((failed && (stopOnError || transportFailure || hidden)) || signal?.aborted) break;
  }
}
