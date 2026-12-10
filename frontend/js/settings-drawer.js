// Shared, global settings drawer -- an app-shell singleton, NOT a per-page
// panel. A persistent gear (in the desktop nav + a floating affordance on
// phone widths) opens a right slide-over; backdrop-click or Escape closes it.
//
// The router runs ONE page at a time, so a single "current contribution" is
// correct: each page registers what it wants in the drawer during setup() and
// unregisters on teardown. The drawer composes, top to bottom:
//
//   ...contribution.sections()   -- page-owned lead sections (chat and
//                                   notebook: the shared preset bar + their
//                                   system-prompt editor)
//   Generation panel             -- buildSettingsPanel({caps}); 'disabled' renders
//                                   it read-only + greedy note; 'hidden' omits it
//   ...contribution.extras()     -- page-owned trailing controls
//
// Focus guard (migrated from chat's old inline panel): a background/async
// repaint must never destroy uncommitted text in a field the user is editing.
// requestRebuild() honors it -- it skips while focus is inside the render
// target. Discrete, user-initiated actions that must repaint (the preset bar's
// Apply button, etc.) pass { force: true } -- the exact analog of
// the old rebuildSettingsPanel(), which was always unguarded.

import { createEl } from './utils.js';
import { buildSettingsPanel } from './settings.js';
import { hasActiveSession, logoutSession, onSessionChange } from './api.js';

let mounted = false;
let panelEl = null;   // the slide-over <aside>
let bodyEl = null;    // render target (the ONLY thing render() replaces)
let backdropEl = null;
let closeBtn = null;
let gearBtn = null;
let phoneGearBtn = null;    // phone-width opener: trailing item beside the segmented control in #phone-nav
let appEl = null;     // #app -- made inert while the modal drawer is open

let isOpen = false;
let lastOpener = null;
let current = null;   // the registered page contribution (or null)

// ---------------------------------------------------------------------------
// mount (once, by app.js)
// ---------------------------------------------------------------------------

export function mountSettingsDrawer(navDesktop, navPhone) {
  if (mounted) return;
  mounted = true;
  appEl = document.getElementById('app');

  if (navDesktop) {
    gearBtn = createEl('button', {
      type: 'button', class: 'nav-item drawer-gear',
      title: 'Settings', 'aria-label': 'Open settings',
    }, ['⚙ Settings']);
    gearBtn.addEventListener('click', () => open(gearBtn));
    navDesktop.append(gearBtn);
  }

  // Phone widths hide #sidebar (and with it the desktop gear) as well as
  // chat's own bar gear, so the drawer has one reachable affordance on the
  // phone: a trailing gear beside the segmented control in #phone-nav.
  // #phone-nav rides its own <=767px show/hide, and lives inside #app so
  // the inert focus-trap covers it for free. Same open() target.
  if (navPhone) {
    phoneGearBtn = createEl('button', {
      type: 'button', class: 'nav-item drawer-gear drawer-gear-phone',
      title: 'Settings', 'aria-label': 'Open settings',
    }, ['⚙']);
    phoneGearBtn.addEventListener('click', () => open(phoneGearBtn));
    navPhone.append(phoneGearBtn);
  }

  backdropEl = createEl('div', { class: 'drawer-backdrop' });
  backdropEl.addEventListener('click', () => close());

  bodyEl = createEl('div', { class: 'drawer__body' });
  closeBtn = createEl('button', {
    type: 'button', class: 'btn btn--ghost btn--sm drawer__close',
    'aria-label': 'Close settings',
  }, ['Close']);
  closeBtn.addEventListener('click', () => close());

  panelEl = createEl('aside', {
    class: 'drawer', role: 'dialog', 'aria-label': 'Settings', 'aria-modal': 'true',
  }, [
    createEl('header', { class: 'drawer__head' }, [
      createEl('h2', {}, ['Settings']),
      closeBtn,
    ]),
    bodyEl,
  ]);
  panelEl.inert = true; // not focusable/tabbable while closed

  document.body.append(backdropEl, panelEl);

  // Escape closes, and is consumed. The page hotkeys (hotkeys.js) listen on
  // document as well, registered after this one, and their "is a modal open"
  // test runs after close() has already dropped the open class. Without the
  // preventDefault, the Escape that closed the drawer also ran the page's
  // Escape action: in chat that stops a running generation.
  document.addEventListener('keydown', (e) => {
    if (isOpen && e.key === 'Escape') {
      e.preventDefault();
      close();
    }
  });

  // A route change (nav link, or browser back/forward -- a common way to dismiss
  // a modal) must not leave #app sealed under the newly-mounted page. Registered
  // before app.js's own hashchange->navigate listener, so inert is cleared before
  // the next page mounts.
  window.addEventListener('hashchange', () => { if (isOpen) close(); });
  onSessionChange(() => requestRebuild());
}

// ---------------------------------------------------------------------------
// registration (one current contribution -- the router runs one page at a time)
// ---------------------------------------------------------------------------

// contribution = {
//   caps?():    string[]                 -- model capabilities (gates enable_thinking)
//   samplers?:  'enabled'|'disabled'|'hidden'   (default 'hidden')
//   scope?():   string|null              -- what the sampler panel APPLIES TO,
//                                           shown under its heading. Compose a
//                                           document page's through
//                                           settings.documentScopeNote(); a
//                                           page that binds no document says
//                                           its own thing; null says nothing
//   sections?():Node[]                   -- lead sections (rendered first)
//   extras?():  Node[]                   -- trailing controls (rendered last)
//   modelDefaults?(): {key: value}       -- what the current model resolves
//                                           an UNSET sampler key to (today:
//                                           enable_thinking); labels the
//                                           thinking control's "Default"
//   thinking?(): engine.thinking | null   -- the model's own thinking controls
//                                           (plan W2): builds the depth control
//   requestFields?(): string[] | null    -- engine.decoding.request_fields:
//                                           the fields this model's engine path
//                                           reads (null = all); others hide
//   samplerSources?(): {temperature: 'model'|'vendor'|'default', ...}
//                                           -- where each default came from
//   samplerDefaults?(): {temperature,...}  -- the server's sampler_defaults for
//                                           the current model; labels every
//                                           blank field with its real value
//   onOpen?():  void                     -- fired each time the drawer opens
//                                           (e.g. lazily refresh presets)
// }
export function registerSettings(contribution) {
  current = contribution;
  if (isOpen) render();
  return () => {
    if (current === contribution) {
      current = null;
      if (isOpen) render(); // no page contribution -> an empty drawer, not a stale one
    }
  };
}

// Page-level entry points (e.g. chat's top-bar gear) open the same singleton
// drawer. Pass the triggering button so close() restores focus to it.
export { open as openSettings };

// Ask the drawer to re-render. No-op while closed (matches the old
// rebuildSettingsPanel, which no-op'd while hidden). Honors the focus guard
// unless force -- see the module header.
export function requestRebuild({ force = false } = {}) {
  if (!mounted || !isOpen) return;
  if (!force && isEditingInDrawer()) return;
  render();
}

// The focus guard's one predicate. bodyEl, not the whole panel: open() parks
// focus on the header's Close button precisely so that state does NOT count
// as editing.
function isEditingInDrawer() {
  return Boolean(bodyEl?.contains(document.activeElement));
}

// ---------------------------------------------------------------------------
// open / close
// ---------------------------------------------------------------------------

function open(opener) {
  if (!mounted || isOpen) return;
  isOpen = true;
  lastOpener = opener ?? gearBtn;
  render();
  panelEl.inert = false;
  // Modal: seal the rest of the page so Tab can't escape the dialog. The
  // drawer + backdrop are body children (siblings of #app), so they stay live;
  // the bottom-nav gear is inside #app, so it's sealed too (correct: it's the
  // opener, behind the backdrop).
  if (appEl) appEl.inert = true;
  panelEl.classList.add('drawer--open');
  backdropEl.classList.add('drawer-backdrop--open');
  // Focus the close button (in the header, OUTSIDE bodyEl) so the drawer is
  // keyboard-reachable without tripping the focus guard on an onOpen refresh.
  closeBtn.focus();
  current?.onOpen?.();
}

function close() {
  if (!isOpen) return;
  // Flush before teardown: a field that commits on `change` never fires it
  // once replaceChildren removes the element -- an Escape/hashchange close
  // would silently discard the typed value (the bug that ate chat's system
  // prompt). Blurring here fires it for EVERY such field, at the one place
  // all close paths converge. The sampler panel's typed fields no longer rely
  // on it (they commit per `input`, settings.js commitAsTyped); this stays as
  // the backstop for any field that still commits on `change`.
  if (isEditingInDrawer()) document.activeElement.blur();
  isOpen = false;
  panelEl.classList.remove('drawer--open');
  backdropEl.classList.remove('drawer-backdrop--open');
  panelEl.inert = true;
  // Un-seal the page BEFORE restoring focus -- the opener lives inside #app.
  if (appEl) appEl.inert = false;
  // Clear the body: open() always re-renders, so a closed drawer holds nothing.
  // Prevents a page's contributed nodes (fixed-id toggles, say) from
  // lingering in the hidden drawer after that page unmounts (stale retention +
  // a transient duplicate-id window on re-entry).
  bodyEl.replaceChildren();
  lastOpener?.focus?.();
}

// ---------------------------------------------------------------------------
// render (replaces ONLY bodyEl's children)
// ---------------------------------------------------------------------------

function render() {
  const children = [];

  if (current?.sections) children.push(...current.sections());

  const samplers = current?.samplers ?? 'hidden';
  if (samplers !== 'hidden') {
    const panel = buildSettingsPanel({
      caps: current?.caps?.() ?? [],
      scope: current?.scope?.() ?? null,
      modelDefaults: current?.modelDefaults?.() ?? {},
      samplerDefaults: current?.samplerDefaults?.() ?? null,
      samplerSources: current?.samplerSources?.() ?? null,
      thinking: current?.thinking?.() ?? null,
      steering: current?.steering?.() ?? null,
      requestFields: current?.requestFields?.() ?? null,
    });
    if (samplers === 'disabled') {
      for (const el of panel.querySelectorAll('input, button')) el.disabled = true;
      panel.append(createEl('div', { class: 'settings-note muted small' },
        ['Sampling is fixed (greedy) here.']));
    }
    children.push(panel);
  }

  if (current?.extras) children.push(...current.extras());

  children.push(createEl('div', { class: 'drawer__links' }, [
    createEl('a', { href: '#/embeddings', class: 'btn btn--sm' }, ['Embeddings workbench']),
    createEl('a', { href: '#/audio', class: 'btn btn--sm' }, ['Audio playground']),
  ]));
  if (hasActiveSession()) {
    const logoutBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm drawer__logout',
    }, ['Sign out']);
    logoutBtn.addEventListener('click', () => {
      logoutBtn.disabled = true;
      logoutSession();
    });
    children.push(logoutBtn);
  }

  bodyEl.replaceChildren(...children);
}
