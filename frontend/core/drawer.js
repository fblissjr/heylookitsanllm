// Shared top-layer modal Settings Drawer (<dialog class="drawer">).
//
// One shell-level drawer serves every applet. Contributions are stored per
// appletId so keepAlive applets keep their drawer registration across switches.
// Native <dialog>.showModal() handles top-layer stacking and page inertness;
// closed dialogs stay display: none so iOS Safari never samples hidden fixed
// chrome for status-bar tinting.

import { createEl } from '../js/utils.js';
import { createSettingsPanel } from './ui/settings-panel.js';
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
const activeTabs = new Map();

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

  // Backdrop tap dismissal: require both pointerdown and pointerup outside
  // the dialog box so drag-selecting text inside a field cannot dismiss it.
  let backdropDown = false;
  const isOutsideDrawer = (event) => {
    const rect = dialogEl.getBoundingClientRect();
    return !(
      rect.top <= event.clientY
      && event.clientY <= rect.top + rect.height
      && rect.left <= event.clientX
      && event.clientX <= rect.left + rect.width
    );
  };
  dialogEl.addEventListener('pointerdown', (event) => {
    backdropDown = event.target === dialogEl && isOutsideDrawer(event);
  });
  dialogEl.addEventListener('pointerup', (event) => {
    const shouldClose = backdropDown && event.target === dialogEl && isOutsideDrawer(event);
    backdropDown = false;
    if (shouldClose) closeSettings();
  });
  dialogEl.addEventListener('pointercancel', () => { backdropDown = false; });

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
      if (e.defaultPrevented || hasNestedOpenDialog()) return;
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

function hasNestedOpenDialog() {
  for (const dlg of document.querySelectorAll('dialog[open]')) {
    if (dlg !== dialogEl) return true;
  }
  if (document.querySelector('[popover]:popover-open, .knob-help-popover:not([hidden])')) {
    return true;
  }
  return false;
}

function isEditingInDrawer() {
  if (hasNestedOpenDialog()) return true;
  const el = document.activeElement;
  return Boolean(el && bodyEl?.contains(el) && el.matches?.('input, textarea, select, [contenteditable]'));
}

export function openSettings(opener, opts = null) {
  if (!mounted) return;
  if (opts?.tab) activeTabs.set(activeKey(), opts.tab);
  if (isOpen) {
    if (opts?.tab) render();
    return;
  }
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
  if (isEditingInDrawer()) document.activeElement?.blur?.();
  isOpen = false;
  dialogEl.classList.remove('drawer--open');
  try { currentContribution()?.onClose?.(); } catch { /* ignore */ }
  bodyEl.replaceChildren();
  if (closeDialog && dialogEl.open) dialogEl.close();
  const target = lastOpener;
  lastOpener = null;
  target?.focus?.();
}

export function closeSettings() {
  finishClose({ closeDialog: true });
}

function buildSamplersPanel(current) {
  const samplers = current?.samplers ?? 'hidden';
  if (samplers === 'hidden') return null;
  return createSettingsPanel({
    ...(current?.bag ? { bag: current.bag } : {}),
    caps: current?.caps?.() ?? [],
    scope: current?.scope?.() ?? null,
    modelDefaults: current?.modelDefaults?.() ?? {},
    samplerDefaults: current?.samplerDefaults?.() ?? null,
    samplerSources: current?.samplerSources?.() ?? null,
    provider: current?.provider?.() ?? null,
    hasDrafter: current?.hasDrafter?.() ?? false,
    thinking: current?.thinking?.() ?? null,
    requestFields: current?.requestFields?.() ?? null,
    omit: current?.omitKeys ?? null,
    presets: current?.presets?.() ?? null,
    onApplyPreset: current?.onApplyPreset ?? null,
    disabled: samplers === 'disabled',
  });
}

function render() {
  const current = currentContribution();
  const children = [];

  const rawTabs = typeof current?.tabs === 'function' ? current.tabs(buildSamplersPanel(current)) : current?.tabs;
  if (Array.isArray(rawTabs) && rawTabs.length) {
    const builtTabs = rawTabs
      .map((t) => {
        const nodes = (typeof t.render === 'function' ? t.render() : t.nodes) ?? [];
        const list = Array.isArray(nodes) ? nodes.filter(Boolean) : [nodes].filter(Boolean);
        return list.length ? { id: t.id, label: t.label, nodes: list } : null;
      })
      .filter(Boolean);

    if (builtTabs.length) {
      const key = activeKey();
      let selectedId = activeTabs.get(key);
      if (!builtTabs.some((t) => t.id === selectedId)) {
        selectedId = builtTabs[0].id;
        activeTabs.set(key, selectedId);
      }

      const tabButtons = new Map();
      const tabPanels = new Map();
      const selectTab = (id, { focus = false } = {}) => {
        activeTabs.set(key, id);
        for (const t of builtTabs) {
          const active = t.id === id;
          const btn = tabButtons.get(t.id);
          const panel = tabPanels.get(t.id);
          if (btn) {
            btn.setAttribute('aria-selected', active ? 'true' : 'false');
            btn.tabIndex = active ? 0 : -1;
          }
          if (panel) panel.hidden = !active;
        }
        if (focus) tabButtons.get(id)?.focus();
      };

      const tabList = createEl('div', {
        class: 'drawer__tabs',
        role: 'tablist',
        'aria-label': 'Settings sections',
      }, builtTabs.map((t, idx) => {
        const active = t.id === selectedId;
        const btn = createEl('button', {
          type: 'button',
          class: 'drawer__tab',
          role: 'tab',
          id: `drawer-tab-${t.id}`,
          tabIndex: active ? 0 : -1,
          'aria-controls': `drawer-panel-${t.id}`,
          'aria-selected': active ? 'true' : 'false',
        }, [t.label]);
        btn.addEventListener('click', () => selectTab(t.id));
        btn.addEventListener('keydown', (e) => {
          let nextIdx = null;
          if (e.key === 'ArrowRight') nextIdx = (idx + 1) % builtTabs.length;
          else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + builtTabs.length) % builtTabs.length;
          else if (e.key === 'Home') nextIdx = 0;
          else if (e.key === 'End') nextIdx = builtTabs.length - 1;
          if (nextIdx !== null) {
            e.preventDefault();
            selectTab(builtTabs[nextIdx].id, { focus: true });
          }
        });
        tabButtons.set(t.id, btn);
        return btn;
      }));

      children.push(tabList);
      for (const t of builtTabs) {
        const panel = createEl('div', {
          class: 'drawer__tabpanel',
          role: 'tabpanel',
          id: `drawer-panel-${t.id}`,
          'aria-labelledby': `drawer-tab-${t.id}`,
          dataset: { tabId: t.id },
          hidden: t.id !== selectedId,
        }, t.nodes);
        tabPanels.set(t.id, panel);
        children.push(panel);
      }
    }
  } else {
    if (current?.sections) children.push(...current.sections());
    const panel = buildSamplersPanel(current);
    if (panel) children.push(panel);
  }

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
