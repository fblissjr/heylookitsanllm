// createApplet: lifecycle contract for v4 applets.
//
// Extends createPage's invariants (fresh per-mount ctx, linked AbortSignals,
// guard/throttle/onHide/onResume, fail-safe teardown) with shell integration
// (setHeader, setBusy, registerDrawer, openDrawer), cross-applet bus intents,
// and keepAlive suspend/activate hooks.

import { throttleToFrame, throttleToInterval } from '../js/utils.js';
import { server as defaultServer } from './server.js';

const NOOP_SHELL = Object.freeze({
  setHeader() {},
  setBusy() {},
  registerDrawer() { return () => {}; },
  openDrawer() {},
  requestDrawerRebuild() {},
});

const NOOP_BUS = Object.freeze({
  open(appletId) { location.hash = `#/${appletId}`; },
  navigate(hash) { location.hash = hash; },
  on() { return () => {}; },
  emit() {},
});

export function createApplet(spec) {
  let current = null;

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
        onHide(fn) {
          const ac = ctx.linkedController();
          document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'hidden') fn();
          }, { signal: ac.signal });
          window.addEventListener('pagehide', () => fn(), { signal: ac.signal });
          return () => ac.abort();
        },
        onResume(fn) {
          const ac = ctx.linkedController();
          document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') fn();
          }, { signal: ac.signal });
          window.addEventListener('pageshow', (e) => { if (e.persisted) fn(); }, { signal: ac.signal });
          return () => ac.abort();
        },
      };

      const mine = { ctx, controller, cleanups, suspendHooks, activateHooks };
      current = mine;
      try {
        await spec.setup(ctx);
      } catch (err) {
        if (current === mine) await applet.unmount();
        throw err;
      }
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
      if (!current) return;
      const { ctx, controller, cleanups } = current;
      current = null;
      ctx.active = false;
      ctx.alive = false;
      controller.abort();
      for (const fn of cleanups.reverse()) {
        try { fn(); } catch (err) { console.error('teardown cleanup failed', err); }
      }
      try { await spec.teardown?.(ctx); } catch (err) { console.error('teardown failed', err); }
    },
  };
  return applet;
}

// Adapter for Phase 1 migration: lets existing createPage modules run inside
// an applet pane while still receiving ctx.shell / ctx.bus / ctx.server.
export function wrapLegacyPage(page) {
  return createApplet({
    async setup(ctx) {
      await page.mount(ctx.el, {
        manifest: ctx.manifest,
        intent: ctx.intent,
        shell: ctx.shell,
        bus: ctx.bus,
        server: ctx.server,
      });
    },
    activate(_ctx, intent) {
      page.activate?.(intent);
    },
    suspend() {
      page.suspend?.();
    },
    async teardown() {
      await page.unmount();
    },
  });
}
