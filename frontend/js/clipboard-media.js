// Shared clipboard + drag-and-drop media extraction for desktop and mobile
// (including iPhone / iOS Safari 27.x).
//
// Two browser realities make one shared module necessary:
// 1. On Safari/WebKit `paste` events, `clipboardData.files` is often empty for
//    copied screenshots and Photos while `clipboardData.items` holds the
//    `DataTransferItem` (`kind === 'file'`, `getAsFile()`).
// 2. On iOS Safari, when the system pasteboard holds ONLY an image (copied from
//    Photos or Screenshot preview, with no `text/plain` item), tapping inside a
//    `<textarea>` frequently omits the native "Paste" callout action. Invoking
//    `navigator.clipboard.read()` synchronously inside a button `click` handler
//    triggers iOS Safari's native single-tap system "Paste" pill and yields the
//    `ClipboardItem` blob directly.

const MIME_EXT = Object.freeze({
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/jpg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
  'image/heic': 'heic',
  'image/heif': 'heif',
  'image/avif': 'avif',
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/mpeg': 'mp3',
  'audio/mp4': 'm4a',
  'audio/aac': 'aac',
  'audio/ogg': 'ogg',
  'audio/webm': 'webm',
  'video/mp4': 'mp4',
  'video/quicktime': 'mov',
  'video/webm': 'webm',
});

const PREFERRED_CLIPBOARD_TYPES = Object.freeze([
  'image/png',
  'image/webp',
  'image/jpeg',
  'image/heic',
  'image/heif',
  'image/gif',
  'video/mp4',
  'video/quicktime',
  'video/webm',
  'audio/wav',
  'audio/mp4',
  'audio/mpeg',
  'audio/ogg',
  'audio/webm',
]);

export function cleanMimeType(raw) {
  return String(raw || '').split(';', 1)[0].trim().toLowerCase();
}

export function matchesAcceptMimes(mime, acceptMimes = ['image/']) {
  const lower = cleanMimeType(mime);
  if (!lower) return false;
  // Server-side system_media & vision decoders reject SVG/XML images; skip them
  // so multi-representation clipboards fall back to raster PNG/JPEG or text.
  if (lower.startsWith('image/') && (lower.includes('svg') || lower.includes('xml'))) {
    return false;
  }
  return acceptMimes.some((prefix) => lower.startsWith(String(prefix).toLowerCase()));
}

export function ensureNamedMediaFile(blobOrFile, fallbackMime = '', index = 1) {
  if (!blobOrFile) return null;
  const mime = cleanMimeType(blobOrFile.type) || cleanMimeType(fallbackMime);
  if (typeof File === 'function' && blobOrFile instanceof File && blobOrFile.name && blobOrFile.type) {
    return blobOrFile;
  }
  const kind = (mime.split('/')[0] || 'media').replace(/[^a-z0-9]/g, '') || 'media';
  const sub = mime.split('/')[1]?.replace(/[^a-z0-9]/g, '') || 'bin';
  const ext = MIME_EXT[mime] || sub;
  // Dash-separated names (no underscores) for cleaner screen-reader fallback.
  const name = (typeof blobOrFile.name === 'string' && blobOrFile.name.trim())
    ? blobOrFile.name.trim()
    : `pasted-${kind}-${index}.${ext}`;
  const effectiveType = mime || 'application/octet-stream';
  if (typeof File === 'function' && blobOrFile instanceof Blob) {
    return new File([blobOrFile], name, { type: effectiveType, lastModified: Date.now() });
  }
  return Object.assign(blobOrFile, { name, type: effectiveType });
}

export function extractDataTransferMediaFiles(dataTransfer, { acceptMimes = ['image/'] } = {}) {
  if (!dataTransfer) return [];

  const fromItems = [];
  if (dataTransfer.items?.length) {
    let idx = 0;
    for (const item of [...dataTransfer.items]) {
      if (!item || item.kind !== 'file') continue;
      const rawFile = typeof item.getAsFile === 'function' ? item.getAsFile() : null;
      if (!rawFile) continue;
      const mime = cleanMimeType(rawFile.type) || cleanMimeType(item.type);
      if (!matchesAcceptMimes(mime, acceptMimes)) continue;
      idx += 1;
      const named = ensureNamedMediaFile(rawFile, mime, idx);
      if (named) fromItems.push(named);
    }
  }

  const fromFiles = [];
  if (dataTransfer.files?.length) {
    let idx = 0;
    for (const rawFile of [...dataTransfer.files]) {
      if (!rawFile) continue;
      const mime = cleanMimeType(rawFile.type);
      if (!matchesAcceptMimes(mime, acceptMimes)) continue;
      idx += 1;
      const named = ensureNamedMediaFile(rawFile, mime, idx);
      if (named) fromFiles.push(named);
    }
  }

  return fromFiles.length > fromItems.length ? fromFiles : fromItems;
}

export function canReadClipboardMedia() {
  return typeof navigator !== 'undefined' && typeof navigator.clipboard?.read === 'function';
}

export function pickPreferredClipboardType(types, acceptMimes = ['image/']) {
  const candidates = [...(types ?? [])]
    .map((t) => ({ raw: t, clean: cleanMimeType(t) }))
    .filter(({ clean }) => matchesAcceptMimes(clean, acceptMimes));
  if (!candidates.length) return null;
  for (const pref of PREFERRED_CLIPBOARD_TYPES) {
    const hit = candidates.find((c) => c.clean === pref);
    if (hit) return hit.raw;
  }
  return candidates[0].raw;
}

export async function readClipboardMediaFiles({ acceptMimes = ['image/'] } = {}) {
  if (!canReadClipboardMedia()) {
    return {
      files: [],
      empty: false,
      error: 'Clipboard image paste is unavailable here (requires HTTPS or localhost).',
    };
  }
  try {
    // Must be called synchronously inside the click gesture before any unrelated
    // await so iOS Safari preserves transient user activation and shows its
    // native single-tap "Paste" confirmation callout.
    const items = await navigator.clipboard.read();
    const files = [];
    let idx = 0;
    for (const item of items ?? []) {
      const chosenType = pickPreferredClipboardType(item?.types, acceptMimes);
      if (!chosenType || typeof item.getType !== 'function') continue;
      const blob = await item.getType(chosenType);
      if (!blob) continue;
      idx += 1;
      const named = ensureNamedMediaFile(blob, chosenType, idx);
      if (named) files.push(named);
    }
    return { files, empty: files.length === 0, error: null };
  } catch (err) {
    if (err?.name === 'AbortError') {
      return { files: [], empty: false, cancelled: true, error: null };
    }
    if (err?.name === 'NotAllowedError') {
      return {
        files: [],
        empty: false,
        denied: true,
        error: 'Clipboard paste was not allowed — tap Paste in the browser prompt to attach.',
      };
    }
    return {
      files: [],
      empty: false,
      error: `Could not read clipboard: ${err?.message || 'unknown error'}`,
    };
  }
}

export function wireElementDropFiles(el, { dragOverClass = '', onFiles } = {}) {
  if (!el || typeof onFiles !== 'function') return;
  const isFileDrag = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
  const setOver = (on) => {
    if (dragOverClass) el.classList.toggle(dragOverClass, on);
  };
  let depth = 0;

  el.addEventListener('dragenter', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    e.stopPropagation();
    depth += 1;
    setOver(true);
  });
  el.addEventListener('dragover', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  });
  el.addEventListener('dragleave', (e) => {
    if (!isFileDrag(e)) return;
    e.stopPropagation();
    depth = Math.max(depth - 1, 0);
    if (!depth) setOver(false);
  });
  el.addEventListener('drop', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    e.stopPropagation();
    depth = 0;
    setOver(false);
    const files = [...(e.dataTransfer?.files ?? [])];
    if (files.length) onFiles(files);
  });
}
