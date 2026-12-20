// createApplet: lifecycle contract for v4 applets.
//
// Fresh per-mount ctx, linked AbortSignals, guard/throttle/onHide/onResume,
// fail-safe teardown, shell integration (setHeader, setBusy, registerDrawer,
// openDrawer), cross-applet bus intents, and keepAlive suspend/activate hooks.

import { onBeforeLogout } from '../js/api.js';
import { throttleToFrame, throttleToInterval } from '../js/utils.js';
import { server as defaultServer } from './server.js';

const NOOP_SHELL = Object.freeze({
  setHeader() {},
  setBusy() {},
  setSettingsBadge() {},
  registerDrawer() { return () => {}; },
  openDrawer() {},
  requestDrawerRebuild() {},
  isCompact() { return false; },
  isPhoneLandscape() { return false; },
  isTouch() { return false; },
  isFinePointer() { return false; },
  prefersReducedMotion() { return false; },
  onLayoutChange() { return () => {}; },
});

function isEditableEventTarget(target) {
  const el = target ?? (typeof document !== 'undefined' ? document.activeElement : null);
  if (!el || typeof el !== 'object') return false;
  if (el.isContentEditable) return true;
  const tag = String(el.tagName || '').toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

const NOOP_BUS = Object.freeze({
  open(appletId) { location.hash = `#/${appletId}`; },
  navigate(hash) { location.hash = hash; },
  on() { return () => {}; },
  emit() {},
});

export function createApplet(spec) {
  let current = null;

  // Tear down ONE mount: its own controller, cleanups and spec.teardown.
  // Idempotent. It clears `current` only while this mount still is current,
  // so cleaning up a superseded mount (A -> B -> A while the first setup is
  // still pending) never reaches the newer mount of the same applet.
  async function dispose(m) {
    if (!m || m.disposed) return;
    m.disposed = true;
    if (current === m) current = null;
    const { ctx, controller, cleanups } = m;
    ctx.active = false;
    ctx.alive = false;
    controller.abort();
    for (const fn of cleanups.reverse()) {
      try { fn(); } catch (err) { console.error('teardown cleanup failed', err); }
    }
    try { await spec.teardown?.(ctx); } catch (err) { console.error('teardown failed', err); }
  }

  const applet = {
    async mount(el, host = {}) {
      const controller = new AbortController();
      const cleanups = [];
      const suspendHooks = [];
      const activateHooks = [];

      const ctx = {
        el,
        state: {},
        signal: controller.signal,
        alive: true,
        active: true,
        manifest: host.manifest ?? null,
        intent: host.intent ?? {},
        shell: host.shell ?? NOOP_SHELL,
        bus: host.bus ?? NOOP_BUS,
        server: host.server ?? defaultServer,
        onTeardown(fn) {
          cleanups.push(fn);
          return () => {
            const i = cleanups.indexOf(fn);
            if (i !== -1) cleanups.splice(i, 1);
          };
        },
        onSuspend(fn) {
          suspendHooks.push(fn);
          return () => {
            const i = suspendHooks.indexOf(fn);
            if (i !== -1) suspendHooks.splice(i, 1);
          };
        },
        onActivate(fn) {
          activateHooks.push(fn);
          return () => {
            const i = activateHooks.indexOf(fn);
            if (i !== -1) activateHooks.splice(i, 1);
          };
        },
        guard(fn) {
          return (...args) => (ctx.alive ? fn(...args) : undefined);
        },
        throttle(fn) {
          const throttled = throttleToFrame(fn);
          cleanups.push(() => throttled.cancel());
          return throttled;
        },
        throttleTime(fn, ms) {
          const throttled = throttleToInterval(fn, ms);
          cleanups.push(() => throttled.cancel());
          return throttled;
        },
        linkedController() {
          const ac = new AbortController();
          if (ctx.signal.aborted) {
            ac.abort();
            return ac;
          }
          ctx.signal.addEventListener('abort', () => ac.abort(),
            { once: true, signal: ac.signal });
          return ac;
        },
        listen(target, type, handler, opts) {
          if (!target || typeof target.addEventListener !== 'function') return () => {};
          const normalized = typeof opts === 'boolean'
            ? { capture: opts }
            : { ...(opts || {}) };
          if (!normalized.signal) normalized.signal = ctx.signal;
          target.addEventListener(type, handler, normalized);
          return () => target.removeEventListener?.(type, handler, normalized);
        },
        onKey(handler, { allowInInputs = false, whenSuspended = false, target = typeof document !== 'undefined' ? document : null, capture = false } = {}) {
          const wrapped = (e) => {
            if (!ctx.alive || (!whenSuspended && !ctx.active)) return;
            if (!allowInInputs && isEditableEventTarget(e?.target)) return;
            handler(e);
          };
          return ctx.listen(target, 'keydown', wrapped, { capture });
        },
        onHide(fn) {
          const ac = ctx.linkedController();
          const offLogout = onBeforeLogout(fn);
          ac.signal.addEventListener('abort', offLogout, { once: true });
          // iOS Safari can fire visibilitychange(hidden) and pagehide back-to-back
          // on the same navigation/background edge; coalesce within one edge window.
          let lastHideAt = 0;
          const fireHide = () => {
            const now = Date.now();
            if (now - lastHideAt < 250) return;
            lastHideAt = now;
            fn();
          };
          document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'hidden') fireHide();
          }, { signal: ac.signal });
          window.addEventListener('pagehide', fireHide, { signal: ac.signal });
          return () => {
            ac.abort();
            offLogout();
          };
        },
        onResume(fn, { whenSuspended = false } = {}) {
          const ac = ctx.linkedController();
          // iOS Safari bfcache restores can emit both pageshow(persisted) and
          // visibilitychange(visible). Coalesce back-to-back edges and skip
          // hidden keepAlive applets unless the caller explicitly opts in.
          let lastResumeAt = 0;
          const fireResume = () => {
            if (!ctx.alive || (!whenSuspended && !ctx.active)) return;
            const now = Date.now();
            if (now - lastResumeAt < 250) return;
            lastResumeAt = now;
            fn();
          };
          document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') fireResume();
          }, { signal: ac.signal });
          window.addEventListener('pageshow', (e) => { if (e.persisted) fireResume(); }, { signal: ac.signal });
          return () => ac.abort();
        },
      };

      const mine = { ctx, controller, cleanups, suspendHooks, activateHooks, disposed: false };
      current = mine;
      // The host gets this mount's own disposer before setup awaits anything,
      // so it can end exactly this mount even while setup is still pending.
      const disposeMine = () => dispose(mine);
      host.onMountHandle?.(disposeMine);
      try {
        await spec.setup(ctx);
      } catch (err) {
        await disposeMine();
        throw err;
      }
      return disposeMine;
    },

    suspend() {
      if (!current || !current.ctx.active) return;
      const { ctx, suspendHooks } = current;
      ctx.active = false;
      for (const fn of suspendHooks) {
        try { fn(ctx); } catch (err) { console.error('suspend hook failed', err); }
      }
      try { spec.suspend?.(ctx); } catch (err) { console.error('suspend failed', err); }
    },

    async activate(intent = {}) {
      if (!current) return;
      const { ctx, activateHooks } = current;
      ctx.intent = intent ?? {};
      const wasActive = ctx.active;
      ctx.active = true;
      for (const fn of activateHooks) {
        try { await fn(ctx, ctx.intent, { wasActive }); } catch (err) { console.error('activate hook failed', err); }
      }
      try { await spec.activate?.(ctx, ctx.intent, { wasActive }); } catch (err) { console.error('activate failed', err); }
    },

    async unmount() {
      await dispose(current);
    },
  };
  return applet;
}
