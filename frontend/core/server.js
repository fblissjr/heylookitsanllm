// Reactive server state store for the v4 Applet Shell.
//
// Centralizes /v1/models, /v1/admin/models residency, active session state, and
// cross-applet GPU busy flags behind one EventTarget store so applets do not
// duplicate boot/resume fetches or maintain divergent residency maps.
//
// Invariants:
// - Never polls on a timer. Refreshes on demand or on visibilitychange/pageshow
//   resume (when startAutoSync() is wired by core/shell.js).
// - Deduplicates concurrent in-flight fetches (shared promise, per-caller abort
//   handling without cancelling other consumers).

import { api, hasActiveSession, onSessionChange } from '../js/api.js';

const FRESH_MS = 5000;
const RESUME_STALE_MS = 15000;

function raceAbort(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) {
    return Promise.reject(new DOMException('The operation was aborted.', 'AbortError'));
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(new DOMException('The operation was aborted.', 'AbortError'));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => { signal.removeEventListener('abort', onAbort); resolve(value); },
      (err) => { signal.removeEventListener('abort', onAbort); reject(err); },
    );
  });
}

function modelHasCapability(row, cap) {
  if (!row || !cap) return false;
  const caps = Array.isArray(row.capabilities) ? row.capabilities : [];
  if (caps.includes(cap)) return true;
  if (cap === 'chat') return !row.engine?.embedding && !row.engine?.audio;
  if (cap === 'embedding') return Boolean(row.engine?.embedding);
  if (cap === 'tts') return Boolean(row.engine?.tts || row.engine?.audio?.kind === 'tts' || row.engine?.audio?.tts);
  if (cap === 'stt') return Boolean(row.engine?.stt || row.engine?.audio?.kind === 'stt' || row.engine?.audio?.stt);
  return false;
}

export function createServerStore(client = api) {
  const target = new EventTarget();
  let models = [];
  let modelsById = new Map();
  let modelsLoadedAt = 0;
  let modelsInFlight = null;
  let lastModelsSig = null;

  let adminModels = [];
  let adminById = new Map();
  let loadedIds = new Set();
  let adminLoadedAt = 0;
  let adminInFlight = null;
  let lastAdminSig = null;

  let presets = [];
  let presetsLoadedAt = 0;
  let presetsInFlight = null;

  const busyApplets = new Map(); // appletId -> label
  const warnings = new Map(); // id -> { id, message, at }
  let session = hasActiveSession();
  let autoSyncWired = false;

  function emit(type, detail = {}) {
    target.dispatchEvent(new CustomEvent(type, { detail }));
    if (type !== 'change') {
      target.dispatchEvent(new CustomEvent('change', { detail: { type, ...detail } }));
    }
  }

  function applyModels(rows) {
    const next = Array.isArray(rows) ? rows : [];
    const sig = JSON.stringify(next);
    const changed = sig !== lastModelsSig;
    models = next;
    modelsById = new Map(models.map((m) => [m.id, m]));
    modelsLoadedAt = Date.now();
    lastModelsSig = sig;
    if (changed) emit('models', { models });
  }

  function applyAdminModels(rows) {
    const next = Array.isArray(rows) ? rows : [];
    const sig = JSON.stringify(next);
    const changed = sig !== lastAdminSig;
    adminModels = next;
    adminById = new Map(adminModels.map((m) => [m.id, m]));
    loadedIds = new Set(adminModels.filter((m) => m.loaded).map((m) => m.id));
    adminLoadedAt = Date.now();
    lastAdminSig = sig;
    if (changed) emit('admin', { adminModels, loadedIds });
  }

  async function getModels({ force = false, signal } = {}) {
    const fresh = modelsLoadedAt > 0 && (Date.now() - modelsLoadedAt) < FRESH_MS;
    if (!force && fresh) return models;
    if (!modelsInFlight) {
      modelsInFlight = Promise.resolve(client.listModels())
        .then((res) => {
          applyModels(res?.data ?? []);
          return models;
        })
        .finally(() => { modelsInFlight = null; });
    }
    return raceAbort(modelsInFlight, signal);
  }

  async function getAdminModels({ force = false, signal } = {}) {
    const fresh = adminLoadedAt > 0 && (Date.now() - adminLoadedAt) < FRESH_MS;
    if (!force && fresh) return adminModels;
    if (!adminInFlight) {
      adminInFlight = Promise.resolve(client.adminListModels())
        .then((res) => {
          applyAdminModels(res?.models ?? []);
          return adminModels;
        })
        .finally(() => { adminInFlight = null; });
    }
    return raceAbort(adminInFlight, signal);
  }

  function applyPresets(rows) {
    presets = Array.isArray(rows) ? rows : [];
    presetsLoadedAt = Date.now();
    emit('presets', { presets });
  }

  function invalidatePresets() {
    presetsLoadedAt = 0;
  }

  async function getPresets({ force = false, signal } = {}) {
    const fresh = presetsLoadedAt > 0 && (Date.now() - presetsLoadedAt) < FRESH_MS;
    if (!force && fresh) return presets;
    if (!presetsInFlight) {
      presetsInFlight = Promise.resolve(client.listPresets())
        .then((res) => {
          applyPresets(res?.presets ?? []);
          return presets;
        })
        .finally(() => { presetsInFlight = null; });
    }
    return raceAbort(presetsInFlight, signal);
  }

  async function refresh({ force = true, models: wantModels = true, admin: wantAdmin = true, signal } = {}) {
    const tasks = [];
    if (wantModels) tasks.push(getModels({ force, signal }).catch(() => models));
    if (wantAdmin) tasks.push(getAdminModels({ force, signal }).catch(() => adminModels));
    await Promise.all(tasks);
    return { models, adminModels };
  }

  function updateAdminRow(row) {
    if (!row?.id) return;
    adminById.set(row.id, row);
    const idx = adminModels.findIndex((m) => m.id === row.id);
    if (idx >= 0) adminModels[idx] = row;
    else adminModels.push(row);
    if (row.loaded) loadedIds.add(row.id);
    else loadedIds.delete(row.id);
    if (adminLoadedAt > 0) adminLoadedAt = Date.now();
    lastAdminSig = JSON.stringify(adminModels);
    emit('admin', { adminModels, loadedIds, updated: row });
  }

  function setAppletBusy(id, busy, label = 'busy') {
    if (!id) return;
    const prev = busyApplets.get(id) ?? null;
    const next = busy ? String(label || 'busy') : null;
    if (prev === next) return;
    if (next) busyApplets.set(id, next);
    else busyApplets.delete(id);
    emit('busy', { appletId: id, busy: Boolean(next), label: next });
  }

  function setWarning(id, message) {
    if (!id || !message) return;
    const text = String(message);
    const prev = warnings.get(id);
    if (prev && prev.message === text) return;
    warnings.set(id, { id, message: text, at: Date.now() });
    emit('warnings', { warnings: [...warnings.values()] });
  }

  function clearWarning(id) {
    if (!id || !warnings.has(id)) return;
    warnings.delete(id);
    emit('warnings', { warnings: [...warnings.values()] });
  }

  function hasCapability(cap) {
    if (modelsLoadedAt === 0) return true; // unknown until first list lands
    return models.some((row) => modelHasCapability(row, cap));
  }

  function supportsApplet(manifest) {
    const req = manifest?.requiresCapabilities;
    if (!Array.isArray(req) || req.length === 0) return true;
    if (modelsLoadedAt === 0) return true;
    return req.some((cap) => hasCapability(cap));
  }

  function startAutoSync() {
    if (autoSyncWired || typeof document === 'undefined') return;
    autoSyncWired = true;
    onSessionChange((active) => {
      session = Boolean(active);
      emit('session', { hasSession: session });
    });
    let lastResumeAt = 0;
    let hiddenAt = 0;
    const onResume = ({ persisted = false } = {}) => {
      const now = Date.now();
      if (now - lastResumeAt < 250) return;
      lastResumeAt = now;
      const awayMs = hiddenAt > 0 ? now - hiddenAt : Infinity;
      hiddenAt = 0;
      if (!persisted && awayMs < RESUME_STALE_MS && modelsLoadedAt > 0 && adminLoadedAt > 0) {
        return;
      }
      refresh({ force: true, models: true, admin: true }).catch(() => {});
    };
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') {
        hiddenAt = Date.now();
      } else if (document.visibilityState === 'visible') {
        onResume({ persisted: false });
      }
    });
    window.addEventListener('pageshow', (e) => {
      if (e.persisted) onResume({ persisted: true });
    });
  }

  return {
    get models() { return models; },
    get modelsById() { return modelsById; },
    get modelsLoadedAt() { return modelsLoadedAt; },
    get adminModels() { return adminModels; },
    get adminById() { return adminById; },
    get loadedIds() { return loadedIds; },
    get adminLoadedAt() { return adminLoadedAt; },
    get presets() { return presets; },
    get presetsLoadedAt() { return presetsLoadedAt; },
    get hasSession() { return session; },
    get busyApplets() { return busyApplets; },
    get warnings() { return [...warnings.values()]; },
    loadedModels() { return adminModels.filter((m) => m.loaded); },
    loadedMlxModels() { return adminModels.filter((m) => m.loaded && m.provider === 'mlx'); },
    hasAnyBusy(exceptId = null) {
      for (const id of busyApplets.keys()) {
        if (id !== exceptId) return true;
      }
      return false;
    },
    hasCapability,
    supportsApplet,
    getModels,
    getAdminModels,
    getPresets,
    applyPresets,
    invalidatePresets,
    refresh,
    updateAdminRow,
    setAppletBusy,
    setWarning,
    clearWarning,
    startAutoSync,
    on(type, fn, opts) {
      const handler = (e) => fn(e.detail, e);
      target.addEventListener(type, handler, opts);
      return () => target.removeEventListener(type, handler, opts);
    },
    onChange(fn, opts) {
      const handler = (e) => fn(e.detail, e);
      target.addEventListener('change', handler, opts);
      return () => target.removeEventListener('change', handler, opts);
    },
  };
}

export const server = createServerStore();
