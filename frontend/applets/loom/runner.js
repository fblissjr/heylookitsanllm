// Sequential Fork xN runner and media helpers for /loom.
// Reuses /js/streaming.js, /js/api.js, and /js/image-prep.js directly.

import { request, requestId } from '../../js/api.js';
import { PARAM_META } from '../../js/settings.js';
import { streamMessageBranches, streamMessages } from '../../js/streaming.js';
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

const _BRANCH_ARM_KEYS = Object.freeze([
  ...Object.entries(PARAM_META)
    .filter(([k, m]) => m.section !== 'thinking' && k !== 'layer_contrast' && k !== 'thinking_loop_guard')
    .map(([k]) => k),
  'stop_sequences',
]);
const _BRANCH_ARM_KEY_SET = new Set(_BRANCH_ARM_KEYS);

function _stableJson(val) {
  return JSON.stringify(val ?? null);
}

export function canBatchArms(specs, modelRow) {
  if (!Array.isArray(specs) || specs.length < 2 || specs.length > 8) return false;
  if (!modelRow?.capabilities?.includes('shared_prefix_batch')) return false;
  const minBatch = Number(modelRow?.engine?.decoding?.min_branch_batch_size?.value ?? 2);
  if (specs.length < Math.max(2, minBatch)) return false;

  const baseBody = specs[0]?.body;
  if (!baseBody || typeof baseBody !== 'object') return false;
  if (Number(baseBody.layer_contrast || 0) > 0) return false;

  const sharedKeys = new Set();
  for (const spec of specs) {
    const body = spec?.body;
    if (!body || typeof body !== 'object') return false;
    if (Number(body.layer_contrast || 0) > 0) return false;
    for (const k of Object.keys(body)) {
      if (!_BRANCH_ARM_KEY_SET.has(k)) sharedKeys.add(k);
    }
  }

  for (const k of sharedKeys) {
    const ref = _stableJson(baseBody[k]);
    for (let i = 1; i < specs.length; i += 1) {
      if (_stableJson(specs[i].body[k]) !== ref) return false;
    }
  }
  return true;
}

export async function runBatchedForks({
  specs,
  signal,
  onStartArm,
  onToken,
  onThinking,
  onRetryWait,
  onCompleteArm,
  onErrorArm,
}) {
  const reqId = requestId();
  const onAbort = () => { cancelServerRequest(reqId); };
  signal?.addEventListener('abort', onAbort, { once: true });

  specs.forEach((spec, i) => onStartArm?.(i, spec, reqId));

  const base = { ...specs[0].body };
  const branches = specs.map((spec) => {
    const arm = {};
    for (const k of _BRANCH_ARM_KEYS) {
      if (spec.body[k] !== undefined && spec.body[k] !== null) arm[k] = spec.body[k];
    }
    return arm;
  });
  // Omit arm keys from base so arms without an explicit knob fall back to the model cascade.
  for (const k of _BRANCH_ARM_KEYS) delete base[k];

  const completed = new Set();
  try {
    await new Promise((resolve) => {
      streamMessageBranches({ ...base, branches }, {
        signal,
        requestId: reqId,
        onRetryWait: (wait, attempt) => onRetryWait?.(0, wait, attempt, specs[0]),
        onBranchToken: (i, delta, full) => onToken?.(i, delta, full, specs[i]),
        onBranchThinking: (i, delta, full) => onThinking?.(i, delta, full, specs[i]),
        onBranchComplete: (i, { content, thinking, usage, performance, aborted }) => {
          if (completed.has(i)) return;
          completed.add(i);
          onCompleteArm?.(i, {
            content,
            thinking,
            usage: normalizeUsage(usage, performance),
            aborted,
          }, specs[i]);
        },
        onComplete: () => resolve(),
        onError: (err) => {
          specs.forEach((spec, i) => {
            if (!completed.has(i)) onErrorArm?.(i, err, spec);
          });
          resolve();
        },
      });
    });
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
}

export async function runForks({
  modelRow = null,
  specs = null,
  count = specs?.length ?? 0,
  buildSpec = null,
  ...rest
}) {
  const total = specs ? specs.length : count;
  const mayBatch = (
    total >= 2
    && total <= 8
    && Boolean(modelRow?.capabilities?.includes('shared_prefix_batch'))
  );
  if (!mayBatch) {
    return runSequentialForks({ specs, count, buildSpec, ...rest });
  }
  let resolvedSpecs = specs;
  if (!resolvedSpecs && buildSpec) {
    resolvedSpecs = [];
    for (let i = 0; i < total; i += 1) {
      if (rest.signal?.aborted) break;
      try {
        const sp = await buildSpec(i);
        if (!sp) break;
        resolvedSpecs.push(sp);
      } catch (err) {
        rest.onErrorArm?.(i, err);
        if (rest.stopOnError ?? true) return;
        break;
      }
    }
  }
  if (resolvedSpecs && canBatchArms(resolvedSpecs, modelRow)) {
    return runBatchedForks({ specs: resolvedSpecs, ...rest });
  }
  return runSequentialForks({
    specs: resolvedSpecs,
    count: resolvedSpecs?.length ?? 0,
    buildSpec: null,
    ...rest,
  });
}
