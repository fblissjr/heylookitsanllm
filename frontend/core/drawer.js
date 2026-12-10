// Shared top-layer modal Settings Drawer (<dialog class="drawer">).
//
// One shell-level drawer serves every applet. Contributions are stored per
// appletId so keepAlive applets keep their drawer registration across switches.
// Native <dialog>.showModal() handles top-layer stacking and page inertness;
// closed dialogs stay display: none so iOS Safari never samples hidden fixed
// chrome for status-bar tinting.

import { createEl } from '../js/utils.js';
import { buildSettingsPanel } from '../js/settings.js';
import { hasActiveSession, logoutSession, onSessionChange } from '../js/api.js';

let mounted = false;
let dialogEl = null;
let bodyEl = null;
let closeBtn = null;
let defaultTrigger = null;

let isOpen = false;
let lastOpener = null;
let activeAppletId = null;
const contributions = new Map();

function activeKey() {
  return activeAppletId ?? '__default__';
}

function currentContribution() {
  return contributions.get(activeKey()) ?? contributions.get('__default__') ?? null;
}

export function mountDrawer({ triggerBtn = null } = {}) {
  if (triggerBtn && !defaultTrigger) {
    defaultTrigger = triggerBtn;
    triggerBtn.addEventListener('click', () => openSettings(triggerBtn));
  }
  if (mounted) return dialogEl;
  mounted = true;

  bodyEl = createEl('div', { class: 'drawer__body' });
  closeBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--ghost btn--sm drawer__close',
    'aria-label': 'Close settings',
  }, ['Close']);
  closeBtn.addEventListener('click', () => closeSettings());

  dialogEl = createEl('dialog', {
    class: 'drawer',
    closedby: 'any',
    'aria-labelledby': 'settings-drawer-title',
  }, [
    createEl('header', { class: 'drawer__head' }, [
      createEl('h2', { id: 'settings-drawer-title' }, ['Settings']),
      closeBtn,
    ]),
    bodyEl,
  ]);

  // Backdrop tap dismissal: reliable across both Chrome and iOS Safari WebKit.
  dialogEl.addEventListener('click', (event) => {
    if (event.target !== dialogEl) return;
    const rect = dialogEl.getBoundingClientRect();
    const inside = (
      rect.top <= event.clientY
      && event.clientY <= rect.top + rect.height
      && rect.left <= event.clientX
      && event.clientX <= rect.left + rect.width
    );
    if (!inside) closeSettings();
  });

  // Intercept native cancel so Escape runs the exact same blur-flush and
  // body-clear sequence as Close, and never leaks Escape to page hotkeys.
  dialogEl.addEventListener('cancel', (event) => {
    event.preventDefault();
    closeSettings();
  });

  // Native close event is queued asynchronously by the browser. Guard with
  // `!dialogEl.open` so a stale queued close from a prior Escape cannot wipe a
  // drawer that was immediately re-opened.
  dialogEl.addEventListener('close', () => {
    if (isOpen && !dialogEl.open) finishClose({ closeDialog: false });
  });

  document.body.append(dialogEl);

  // Registered before page hotkeys: Escape closes the drawer and consumes the
  // event so page-level Escape actions (like Chat stop-generation) do not run.
  document.addEventListener('keydown', (e) => {
    if (isOpen && e.key === 'Escape') {
      e.preventDefault();
      closeSettings();
    }
  });

  window.addEventListener('hashchange', () => {
    if (isOpen) closeSettings();
  });
  onSessionChange(() => requestRebuild());
  return dialogEl;
}

export function setActiveApplet(appletId) {
  activeAppletId = appletId || null;
  if (isOpen) render();
}

export function registerSettings(contribution, appletId = null) {
  const key = appletId ?? activeKey();
  contributions.set(key, contribution);
  if (isOpen && key === activeKey()) render();
  return () => {
    if (contributions.get(key) === contribution) {
      contributions.delete(key);
      if (isOpen && key === activeKey()) render();
    }
  };
}

export function requestRebuild({ force = false } = {}) {
  if (!mounted || !isOpen) return;
  if (!force && isEditingInDrawer()) return;
  render();
}

function isEditingInDrawer() {
  return Boolean(bodyEl?.contains(document.activeElement));
}

export function openSettings(opener) {
  if (!mounted || isOpen) return;
  isOpen = true;
  lastOpener = opener ?? defaultTrigger;
  render();
  dialogEl.classList.add('drawer--open');
  if (!dialogEl.open) dialogEl.showModal();
  // Focus header Close (outside bodyEl) so onOpen async refreshes do not trip
  // the editing focus guard.
  closeBtn.focus();
  currentContribution()?.onOpen?.();
}

function finishClose({ closeDialog = false } = {}) {
  if (!isOpen) return;
  if (isEditingInDrawer()) document.activeElement.blur();
  isOpen = false;
  dialogEl.classList.remove('drawer--open');
  bodyEl.replaceChildren();
  if (closeDialog && dialogEl.open) dialogEl.close();
  const target = lastOpener;
  lastOpener = null;
  target?.focus?.();
}

export function closeSettings() {
  finishClose({ closeDialog: true });
}

function render() {
  const current = currentContribution();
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

  if (children.length === 0) {
    children.push(createEl('p', { class: 'muted small' }, [
      'No applet settings here. Use the top-left switcher or press ⌘K to jump between applets.',
    ]));
  }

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
