// Unified v4 mobile-first Applet Shell.
//
// Discovers applets from GET /v1/ui/applets, mounts one minimal top bar shared
// across phone and desktop, handles keepAlive suspend/activate + lazy applet
// CSS + View Transitions, and bridges cross-applet intents and busy badges.

import { createEl } from '../js/utils.js';
import { api } from '../js/api.js';
import { hydratePresetSchema } from '../js/settings.js';
import { sweepRetiredStorage } from '../js/storage.js';
import { mountHotkeysModal } from '../js/hotkeys.js';
import * as drawer from './drawer.js';
import { createAppletSwitcher } from './switcher.js';
import { server } from './server.js';

export const COMPACT_LAYOUT_QUERY = '(max-width: 767px), ((max-height: 500px) and (pointer: coarse))';
export const PHONE_LANDSCAPE_QUERY = '(max-height: 500px) and (pointer: coarse)';
export const TOUCH_QUERY = '(hover: none)';
export const FINE_POINTER_QUERY = '(pointer: fine)';
export const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';

const NOOP_MQ = Object.freeze({
  matches: false,
  addEventListener() {},
  removeEventListener() {},
});

const mqCache = new Map();

function getMediaQuery(query) {
  if (typeof matchMedia !== 'function') return NOOP_MQ;
  let mq = mqCache.get(query);
  if (!mq) {
    mq = matchMedia(query);
    mqCache.set(query, mq);
  }
  return mq;
}

export function isCompact() {
  return Boolean(getMediaQuery(COMPACT_LAYOUT_QUERY).matches);
}

export function isPhoneLandscape() {
  return Boolean(getMediaQuery(PHONE_LANDSCAPE_QUERY).matches);
}

export function isTouch() {
  return Boolean(getMediaQuery(TOUCH_QUERY).matches);
}

export function isFinePointer() {
  return Boolean(getMediaQuery(FINE_POINTER_QUERY).matches);
}

export function prefersReducedMotion() {
  return Boolean(getMediaQuery(REDUCED_MOTION_QUERY).matches);
}

export function onLayoutChange(fn, { signal } = {}) {
  const compactMq = getMediaQuery(COMPACT_LAYOUT_QUERY);
  const landscapeMq = getMediaQuery(PHONE_LANDSCAPE_QUERY);
  const emit = () => fn({ compact: isCompact(), phoneLandscape: isPhoneLandscape() });
  const opts = signal ? { signal } : undefined;
  compactMq.addEventListener('change', emit, opts);
  landscapeMq.addEventListener('change', emit, opts);
  return () => {
    compactMq.removeEventListener('change', emit);
    landscapeMq.removeEventListener('change', emit);
  };
}

const loadedStyles = new Set();
const loadingStyles = new Map();

function ensureStyle(href) {
  if (!href || loadedStyles.has(href)) return Promise.resolve();
  if (loadingStyles.has(href)) return loadingStyles.get(href);
  if (document.querySelector(`link[rel="stylesheet"][href="${CSS.escape(href)}"]`)) {
    loadedStyles.add(href);
    return Promise.resolve();
  }
  const p = new Promise((resolve) => {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.addEventListener('load', () => {
      loadedStyles.add(href);
      loadingStyles.delete(href);
      resolve();
    }, { once: true });
    link.addEventListener('error', () => {
      loadingStyles.delete(href);
      resolve();
    }, { once: true });
    document.head.append(link);
  });
  loadingStyles.set(href, p);
  return p;
}

const STALE_MODULE_HINT = 'This usually means the browser is serving a stale cached copy of one of the '
  + 'frontend modules. A normal reload will not clear it -- hard-reload the page '
  + '(Cmd-Shift-R / Ctrl-Shift-R). If it survives that, it is a real bug.';

export function isMixedVersionError(err) {
  const msg = String(err?.message ?? '');
  return /is not a (function|constructor)|undefined is not an object/.test(msg);
}

export function isModuleFetchError(err) {
  const msg = String(err?.message ?? '');
  return /dynamically imported module|Importing a module script failed|Failed to load module/.test(msg);
}

export async function diagnoseLoadError(err, entryUrl = null, { fetchImpl = globalThis.fetch, online = globalThis.navigator?.onLine } = {}) {
  if (isMixedVersionError(err)) return STALE_MODULE_HINT;
  if (!isModuleFetchError(err)) return null;
  if (online === false) {
    return 'The browser appears to be offline. Reconnect and reload.';
  }
  if (typeof fetchImpl === 'function') {
    try {
      await fetchImpl('/health', { cache: 'no-store' });
    } catch {
      return 'The server is not responding. Check that heylook is running and reload.';
    }
    if (entryUrl) {
      try {
        const res = await fetchImpl(entryUrl, { method: 'HEAD', cache: 'no-store' });
        if (res.status === 401) {
          return 'Your session has expired. Sign in again to load this applet.';
        }
      } catch {
        return 'The server is not responding. Check that heylook is running and reload.';
      }
    }
  }
  return STALE_MODULE_HINT;
}

function parseHash(rawHash = location.hash) {
  const stripped = rawHash.replace(/^#\/?/, '');
  const qIdx = stripped.indexOf('?');
  const pathPart = qIdx === -1 ? stripped : stripped.slice(0, qIdx);
  const queryPart = qIdx === -1 ? '' : stripped.slice(qIdx + 1);
  const segments = pathPart.split('/').filter(Boolean);
  const id = segments[0] || 'chat';
  const subpath = segments.slice(1).join('/');
  const params = Object.fromEntries(new URLSearchParams(queryPart).entries());
  return { id, subpath, params };
}

function buildHash(appletId, params = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v != null && v !== '') qs.set(k, String(v));
  }
  const query = qs.toString();
  return query ? `#/${appletId}?${query}` : `#/${appletId}`;
}

async function runTransition(updateDom, { animate = true, stageEl = null } = {}) {
  const reduced = prefersReducedMotion();
  if (!animate || reduced || document.visibilityState !== 'visible' || typeof document.startViewTransition !== 'function') {
    updateDom();
    return;
  }
  stageEl?.classList.add('shell-main--transitioning');
  try {
    const vt = document.startViewTransition(updateDom);
    vt.ready?.catch(() => {});
    const done = vt.finished?.catch(() => {});
    done?.finally(() => stageEl?.classList.remove('shell-main--transitioning'));
    await vt.updateCallbackDone?.catch(() => {});
  } catch {
    stageEl?.classList.remove('shell-main--transitioning');
    updateDom();
  }
}

async function fetchApplets() {
  const res = await fetch('/v1/ui/applets', { credentials: 'same-origin', cache: 'no-cache' });
  if (res.status === 401) {
    location.assign(`/login${location.hash || ''}`);
    return [];
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.json();
  if (!Array.isArray(data?.applets) || data.applets.length === 0) {
    throw new Error('Server returned no applets');
  }
  return data.applets;
}

export async function mountShell() {
  sweepRetiredStorage();

  const appEl = document.getElementById('app');
  const main = document.getElementById('main');
  const switcherBtn = document.getElementById('shell-switcher-btn');
  const switcherLabel = document.getElementById('shell-switcher-applet');
  const switcherBusyDot = document.getElementById('shell-switcher-busy');
  const quickNav = document.getElementById('shell-quick-nav');
  const headerSlot = document.getElementById('shell-header-slot');
  const gearBtn = document.getElementById('shell-gear-btn');

  // Track visual viewport height once on :root so keyboard-aware caps share one
  // rAF-throttled listener instead of per-widget visualViewport listeners.
  let vvhRaf = null;
  const syncVvh = () => {
    const h = Math.round(window.visualViewport?.height || window.innerHeight || 640);
    document.documentElement.style.setProperty('--vvh', `${h}px`);
  };
  const scheduleVvh = () => {
    if (vvhRaf !== null) return;
    vvhRaf = requestAnimationFrame(() => {
      vvhRaf = null;
      syncVvh();
    });
  };
  syncVvh();
  window.visualViewport?.addEventListener('resize', scheduleVvh);
  window.addEventListener('resize', scheduleVvh);

  // Publish compact / phone-landscape layout truth on #app and every
  // .applet-pane so @scope applet stylesheets match via :scope[data-compact]
  // without duplicating media/container queries.
  const compactMq = getMediaQuery(COMPACT_LAYOUT_QUERY);
  const landscapeMq = getMediaQuery(PHONE_LANDSCAPE_QUERY);
  const applyLayoutFlags = (el) => {
    if (!el) return;
    if (compactMq.matches) el.dataset.compact = 'true';
    else delete el.dataset.compact;
    if (landscapeMq.matches) el.dataset.phoneLandscape = 'true';
    else delete el.dataset.phoneLandscape;
  };
  const syncLayoutFlags = () => {
    applyLayoutFlags(appEl);
    if (main) {
      for (const pane of main.querySelectorAll(':scope > .applet-pane')) applyLayoutFlags(pane);
    }
  };
  syncLayoutFlags();
  onLayoutChange(syncLayoutFlags);

  drawer.mountDrawer({ triggerBtn: gearBtn });
  const hotkeysDialog = mountHotkeysModal();
  server.startAutoSync();

  const busTarget = new EventTarget();
  const mountedEntries = new Map(); // keepAlive appletId -> entry
  const registry = new Map();       // appletId -> manifest
  const quickLinks = new Map();     // appletId -> <a> in desktop quick-nav
  let applets = [];
  let activeEntry = null;
  let pendingIntent = null;
  let navToken = 0;
  let hasMountedOnce = false;

  const switcher = createAppletSwitcher({
    triggerBtn: switcherBtn,
    server,
    isFinePointer,
    prefersReducedMotion,
    onSelect: (id) => {
      const nextHash = `#/${id}`;
      if (location.hash === nextHash) navigate();
      else location.hash = nextHash;
    },
    onOpenHotkeys: () => {
      if (hotkeysDialog && !hotkeysDialog.open && typeof hotkeysDialog.showModal === 'function') {
        hotkeysDialog.showModal();
      }
    },
  });

  function refreshBusyDot() {
    if (!switcherBusyDot) return;
    const activeId = activeEntry?.id ?? null;
    const anyBackground = switcher.hasAnyBusy(activeId);
    const anyBusy = switcher.hasAnyBusy(null);
    switcherBusyDot.hidden = !anyBusy;
    switcherBusyDot.title = anyBackground
      ? 'Background applet active on server'
      : anyBusy
        ? 'Activity running on server'
        : '';
  }

  function setAppletBusy(id, busy, label = 'streaming') {
    server.setAppletBusy(id, Boolean(busy), label);
    switcher.setBusy(id, busy, label);
    const link = quickLinks.get(id);
    if (link) link.classList.toggle('shell-quick-nav__link--busy', Boolean(busy));
    refreshBusyDot();
  }

  function renderQuickNav() {
    if (!quickNav) return;
    quickLinks.clear();
    const nodes = [];
    let lastGroup = null;
    for (const a of applets) {
      if (lastGroup !== null && a.group !== lastGroup) {
        nodes.push(createEl('span', { class: 'shell-quick-nav__sep', 'aria-hidden': 'true' }));
      }
      lastGroup = a.group;
      const link = createEl('a', {
        class: 'shell-quick-nav__link',
        href: `#/${a.id}`,
        dataset: { appletId: a.id },
      }, [a.short || a.title]);
      quickLinks.set(a.id, link);
      nodes.push(link);
    }
    quickNav.replaceChildren(...nodes);
  }

  function syncQuickNavActive(id) {
    for (const [aid, link] of quickLinks.entries()) {
      if (aid === id) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
  }

  const bus = {
    open(targetId, intent = {}) {
      pendingIntent = { targetId, intent };
      const targetHash = buildHash(targetId, intent.query);
      if (location.hash === targetHash) {
        navigate();
      } else {
        location.hash = targetHash;
      }
    },
    navigate(hash) {
      location.hash = hash;
    },
    on(type, fn, opts) {
      const handler = (e) => fn(e.detail, e);
      busTarget.addEventListener(type, handler, opts);
      return () => busTarget.removeEventListener(type, handler, opts);
    },
    emit(type, detail) {
      busTarget.dispatchEvent(new CustomEvent(type, { detail }));
    },
  };

  function renderHeaderSlot(nodes) {
    if (!headerSlot) return;
    if (!nodes || nodes.length === 0) headerSlot.replaceChildren();
    else headerSlot.replaceChildren(...nodes);
  }

  function renderSettingsBadge(badge) {
    if (!gearBtn) return;
    const active = Boolean(badge?.active);
    gearBtn.classList.toggle('shell-gear-btn--active', active);
    gearBtn.title = (active && badge?.title) ? badge.title : 'Settings';
  }

  function makeHost(entry, intent) {
    return {
      manifest: entry.manifest,
      intent,
      shell: {
        setHeader(nodes) {
          const list = Array.isArray(nodes) ? nodes.filter(Boolean) : (nodes ? [nodes] : []);
          entry.headerNodes = list;
          if (activeEntry === entry) renderHeaderSlot(list);
        },
        setBusy(busy, label = 'busy') {
          setAppletBusy(entry.id, Boolean(busy), label);
        },
        setSettingsBadge(active, title = '') {
          entry.settingsBadge = { active: Boolean(active), title: title || '' };
          if (activeEntry === entry) renderSettingsBadge(entry.settingsBadge);
        },
        registerDrawer(contrib) {
          return drawer.registerSettings(contrib, entry.id);
        },
        openDrawer(opener, opts) {
          drawer.openSettings(opener, opts);
        },
        requestDrawerRebuild() {
          drawer.requestRebuild();
        },
        isCompact,
        isPhoneLandscape,
        isTouch,
        isFinePointer,
        prefersReducedMotion,
        onLayoutChange,
      },
      bus,
      server,
      onMountHandle(dispose) {
        entry.dispose = dispose;
      },
    };
  }

  // End this entry's own mount, never whichever mount of the same applet is
  // current: the instance is a module singleton shared by every navigation.
  // An entry left before `mount` was called has nothing to end; calling the
  // singleton's `unmount` then would reach another entry's mount.
  function disposeEntry(entry) {
    if (entry.dispose) return entry.dispose();
    return entry.mountCalled ? entry.instance?.unmount?.() : undefined;
  }

  async function leaveEntry(entry) {
    if (!entry) return;
    if (entry.manifest.keepAlive && entry.mounted) {
      entry.instance.suspend?.();
      entry.pane.hidden = true;
      entry.pane.inert = true;
      return;
    }
    try {
      await disposeEntry(entry);
    } catch (err) {
      console.error(`applet "${entry.id}" failed to unmount`, err);
    }
    entry.pane?.remove();
    // A newer mount of the same keepAlive applet may have cached itself while
    // this one was tearing down; evict only this entry.
    if (mountedEntries.get(entry.id) === entry) mountedEntries.delete(entry.id);
  }

  async function navigate() {
    const parsed = parseHash(location.hash);
    const manifest = registry.get(parsed.id) ?? registry.get('chat') ?? applets[0];
    if (!manifest) return;

    const handoff = pendingIntent && pendingIntent.targetId === manifest.id ? pendingIntent.intent : null;
    pendingIntent = null;
    const intent = {
      ...parsed.params,
      ...(parsed.subpath ? { subpath: parsed.subpath } : {}),
      ...(handoff || {}),
    };

    const token = ++navToken;
    switcher.close({ instant: true });

    // Same applet with updated hash query/params: re-activate in place.
    if (activeEntry && activeEntry.id === manifest.id && activeEntry.mounted) {
      await activeEntry.instance.activate?.(intent);
      if (token === navToken) main.dataset.mounted = manifest.id;
      return;
    }

    const previous = activeEntry;
    activeEntry = null;
    renderHeaderSlot([]);
    renderSettingsBadge(null);

    if (previous) {
      await leaveEntry(previous);
      if (token !== navToken) return;
    }

    document.title = `${manifest.title} · heylook`;
    if (switcherLabel) switcherLabel.textContent = manifest.short || manifest.title;
    switcher.setActive(manifest.id);
    syncQuickNavActive(manifest.id);
    drawer.setActiveApplet(manifest.id);
    refreshBusyDot();

    // Reactivate suspended keepAlive applet cleanly.
    const cached = mountedEntries.get(manifest.id);
    if (cached && cached.mounted) {
      delete main.dataset.mounted;
      activeEntry = cached;
      await runTransition(() => {
        if (token !== navToken) return;
        cached.pane.hidden = false;
        cached.pane.inert = false;
        renderHeaderSlot(cached.headerNodes);
        renderSettingsBadge(cached.settingsBadge);
      }, { animate: hasMountedOnce, stageEl: main });
      if (token !== navToken) return;
      await cached.instance.activate?.(intent);
      if (token === navToken) {
        hasMountedOnce = true;
        main.dataset.mounted = manifest.id;
        refreshBusyDot();
      }
      return;
    }

    delete main.dataset.mounted;
    // Remove any previous error note while loading the target applet.
    for (const errEl of main.querySelectorAll(':scope > .error-note')) errEl.remove();

    try {
      if (Array.isArray(manifest.styles) && manifest.styles.length > 0) {
        await Promise.all(manifest.styles.map(ensureStyle));
        if (token !== navToken) return;
      }
      const mod = await import(manifest.entry);
      if (token !== navToken) return;
      const instance = mod.default;
      if (!instance || typeof instance.mount !== 'function') {
        throw new Error(`Applet "${manifest.id}" did not export a mountable default applet`);
      }

      const pane = createEl('div', {
        class: 'applet-pane applet',
        dataset: { applet: manifest.id, layout: manifest.layout || 'workspace' },
      });
      applyLayoutFlags(pane);
      const entry = {
        id: manifest.id,
        manifest,
        pane,
        instance,
        headerNodes: [],
        settingsBadge: null,
        mounted: false,
        mountCalled: false,
        dispose: null,
      };
      activeEntry = entry;

      // Cold mounts append an empty pane before instance.mount() populates it,
      // so skip View Transition here to avoid cross-fading into a blank stage.
      main.append(pane);
      if (token !== navToken) {
        pane.remove();
        return;
      }

      entry.mountCalled = true;
      await instance.mount(pane, makeHost(entry, intent));
      if (token !== navToken) {
        await disposeEntry(entry);
        pane.remove();
        return;
      }
      entry.mounted = true;
      if (manifest.keepAlive) mountedEntries.set(manifest.id, entry);
      hasMountedOnce = true;
      main.dataset.mounted = manifest.id;
      refreshBusyDot();
    } catch (err) {
      if (token !== navToken) return;
      console.error(`applet "${manifest.id}" failed to mount`, err);
      if (activeEntry?.pane) activeEntry.pane.remove();
      activeEntry = null;
      const hint = await diagnoseLoadError(err, manifest.entry);
      if (token !== navToken) return;
      main.append(createEl('div', { class: 'error-note', role: 'alert' }, [
        `This applet failed to load (${err.message}). `,
        hint ?? 'Navigation still works -- pick another applet or reload.',
      ]));
    }
  }

  window.addEventListener('hashchange', () => navigate());

  try {
    applets = await fetchApplets();
  } catch (err) {
    console.error('Failed to load applet catalog from /v1/ui/applets', err);
    const retryBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Reload']);
    retryBtn.addEventListener('click', () => location.reload());
    main.replaceChildren(createEl('div', { class: 'error-note', role: 'alert' }, [
      `Could not load applet catalog (${err.message}). `,
      retryBtn,
    ]));
    return;
  }
  if (applets.length === 0) return;
  for (const a of applets) registry.set(a.id, a);
  switcher.setApplets(applets);
  renderQuickNav();

  const presetSchemaReady = api.presetSchema()
    .then((schema) => {
      hydratePresetSchema(schema);
      server.clearWarning('preset-schema');
      drawer.requestRebuild();
    })
    .catch((err) => {
      const detail = err?.message ?? String(err);
      server.setWarning(
        'preset-schema',
        `Preset schema unavailable (/v1/presets/schema: ${detail}) — using bundled settings metadata.`,
      );
      console.warn('Could not load /v1/presets/schema:', detail);
    });

  await navigate();
  server.refresh({ force: false }).catch(() => {});
  void presetSchemaReady;
}
