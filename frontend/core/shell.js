// Unified v4 mobile-first Applet Shell.
//
// Discovers applets from GET /v1/ui/applets, mounts one minimal top bar shared
// across phone and desktop, handles keepAlive suspend/activate + lazy applet
// CSS + View Transitions, and bridges cross-applet intents and busy badges.

import { createEl } from '../js/utils.js';
import { sweepRetiredStorage } from '../js/storage.js';
import { mountHotkeysModal } from '../js/hotkeys.js';
import * as drawer from './drawer.js';
import { createAppletSwitcher } from './switcher.js';

const FALLBACK_APPLETS = [
  { id: 'chat', title: 'Chat', short: 'Chat', group: 'create', order: 10, entry: '/applets/chat/index.js', styles: [], layout: 'workspace', keepAlive: false, requiresCapabilities: ['chat'], description: 'Streaming chat & vision' },
  { id: 'audio', title: 'Audio', short: 'Audio', group: 'create', order: 30, entry: '/applets/audio/index.js', styles: [], layout: 'workspace', keepAlive: true, requiresCapabilities: ['tts', 'stt'], description: 'Speech synthesis & transcription' },
  { id: 'embeddings', title: 'Embeddings', short: 'Embed', group: 'inspect', order: 20, entry: '/applets/embeddings/index.js', styles: [], layout: 'workspace', keepAlive: false, requiresCapabilities: ['embedding'], description: 'Compare & retrieval lab' },
  { id: 'presets', title: 'Presets', short: 'Presets', group: 'system', order: 10, entry: '/applets/presets/index.js', styles: [], layout: 'workspace', keepAlive: false, requiresCapabilities: [], description: 'Prompt & sampler presets' },
  { id: 'models', title: 'Models', short: 'Models', group: 'system', order: 20, entry: '/applets/models/index.js', styles: [], layout: 'workspace', keepAlive: false, requiresCapabilities: [], description: 'Load, warm & configure models' },
  { id: 'perf', title: 'Performance', short: 'Perf', group: 'system', order: 30, entry: '/applets/perf/index.js', styles: [], layout: 'workspace', keepAlive: false, requiresCapabilities: [], description: 'Telemetry & observability' },
];

const loadedStyles = new Set();

function ensureStyle(href) {
  if (!href || loadedStyles.has(href)) return Promise.resolve();
  if (document.querySelector(`link[rel="stylesheet"][href="${CSS.escape(href)}"]`)) {
    loadedStyles.add(href);
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.addEventListener('load', () => { loadedStyles.add(href); resolve(); }, { once: true });
    link.addEventListener('error', () => resolve(), { once: true });
    document.head.append(link);
  });
}

function staleModuleHint(err) {
  const msg = String(err?.message ?? '');
  const mixedVersions = /is not a (function|constructor)|undefined is not an object/.test(msg);
  const moduleFetch = /dynamically imported module|Importing a module script failed|Failed to load module/.test(msg);
  if (!mixedVersions && !moduleFetch) return null;
  return 'This usually means the browser is serving a stale cached copy of one of the '
    + 'frontend modules. A normal reload will not clear it -- hard-reload the page '
    + '(Cmd-Shift-R / Ctrl-Shift-R). If it survives that, it is a real bug.';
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

async function runTransition(updateDom, { animate = true } = {}) {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!animate || reduced || document.visibilityState !== 'visible' || typeof document.startViewTransition !== 'function') {
    updateDom();
    return;
  }
  try {
    const vt = document.startViewTransition(updateDom);
    vt.ready?.catch(() => {});
    vt.finished?.catch(() => {});
    await vt.updateCallbackDone?.catch(() => {});
  } catch {
    updateDom();
  }
}

async function fetchApplets() {
  try {
    const res = await fetch('/v1/ui/applets', { credentials: 'same-origin', cache: 'no-cache' });
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data?.applets) && data.applets.length > 0) {
        return data.applets;
      }
    }
  } catch (err) {
    console.warn('Failed to fetch /v1/ui/applets, using fallback list', err);
  }
  return FALLBACK_APPLETS;
}

export async function mountShell() {
  sweepRetiredStorage();

  const main = document.getElementById('main');
  const switcherBtn = document.getElementById('shell-switcher-btn');
  const switcherLabel = document.getElementById('shell-switcher-applet');
  const switcherBusyDot = document.getElementById('shell-switcher-busy');
  const headerSlot = document.getElementById('shell-header-slot');
  const gearBtn = document.getElementById('shell-gear-btn');

  drawer.mountDrawer({ triggerBtn: gearBtn });
  const hotkeysDialog = mountHotkeysModal();

  const busTarget = new EventTarget();
  const mountedEntries = new Map(); // keepAlive appletId -> entry
  const registry = new Map();       // appletId -> manifest
  let applets = [];
  let activeEntry = null;
  let pendingIntent = null;
  let navToken = 0;
  let hasMountedOnce = false;

  const switcher = createAppletSwitcher({
    triggerBtn: switcherBtn,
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
    switcher.setBusy(id, busy, label);
    refreshBusyDot();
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
        registerDrawer(contrib) {
          return drawer.registerSettings(contrib, entry.id);
        },
        openDrawer(opener) {
          drawer.openSettings(opener);
        },
      },
      bus,
    };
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
      await entry.instance?.unmount?.();
    } catch (err) {
      console.error(`applet "${entry.id}" failed to unmount`, err);
    }
    entry.pane?.remove();
    mountedEntries.delete(entry.id);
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
      activeEntry.instance.activate?.(intent);
      main.dataset.mounted = manifest.id;
      return;
    }

    const previous = activeEntry;
    activeEntry = null;
    renderHeaderSlot([]);

    if (previous) {
      await leaveEntry(previous);
      if (token !== navToken) return;
    }

    document.title = `${manifest.title} · heylook`;
    if (switcherLabel) switcherLabel.textContent = manifest.short || manifest.title;
    switcher.setActive(manifest.id);
    drawer.setActiveApplet(manifest.id);
    refreshBusyDot();

    // Reactivate suspended keepAlive applet cleanly.
    const cached = mountedEntries.get(manifest.id);
    if (cached && cached.mounted) {
      activeEntry = cached;
      await runTransition(() => {
        cached.pane.hidden = false;
        cached.pane.inert = false;
        renderHeaderSlot(cached.headerNodes);
      }, { animate: hasMountedOnce });
      if (token !== navToken) return;
      cached.instance.activate?.(intent);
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
      const entry = {
        id: manifest.id,
        manifest,
        pane,
        instance,
        headerNodes: [],
        mounted: false,
      };
      activeEntry = entry;

      await runTransition(() => {
        main.append(pane);
      }, { animate: hasMountedOnce });
      if (token !== navToken) {
        pane.remove();
        return;
      }

      await instance.mount(pane, makeHost(entry, intent));
      if (token !== navToken) {
        await instance.unmount?.();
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
      main.append(createEl('div', { class: 'error-note', role: 'alert' }, [
        `This applet failed to load (${err.message}). `,
        staleModuleHint(err) ?? 'Navigation still works -- pick another applet or reload.',
      ]));
    }
  }

  window.addEventListener('hashchange', () => navigate());
  window.addEventListener('heylook:chat-activity', (e) => {
    setAppletBusy('chat', Boolean(e.detail?.busy), 'streaming');
  });

  applets = await fetchApplets();
  for (const a of applets) registry.set(a.id, a);
  switcher.setApplets(applets);

  await navigate();
}
