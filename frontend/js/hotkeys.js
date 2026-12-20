// Shared keyboard shortcuts across the workbench:
// - `?` (outside editable fields): toggles the keyboard shortcuts dialog
// - `Cmd/Ctrl + Enter`: triggers page-level submit (Chat Send)
// - `Escape`: dismisses page-level overlays or stops an active generation when
//   no modal dialog or settings drawer is open.

import { createEl } from './utils.js';
import { openModalDialog } from '../core/ui/dialog.js';

let dialogEl = null;

function isEditableTarget(el) {
  if (!el || !(el instanceof HTMLElement)) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

function isModalOpen() {
  if (document.querySelector('dialog[open]')) return true;
  if (document.querySelector('.drawer--open')) return true;
  return false;
}

const SHORTCUT_ROWS = [
  { keys: ['⌘ / Ctrl', 'K'], desc: 'Open Applet Switcher and jump between applets' },
  { keys: ['⌘ / Ctrl', 'Enter'], desc: 'Send message (Chat)' },
  { keys: ['Enter'], desc: 'Send message in Chat composer on a keyboard (Shift + Enter for newline; Return adds a newline on touch)' },
  { keys: ['Esc'], desc: 'Stop active generation or close open drawer / panel / dialog' },
  { keys: ['?'], desc: 'Toggle this keyboard shortcuts sheet' },
];

export function mountHotkeysModal() {
  if (dialogEl) return dialogEl;

  const list = createEl('dl', { class: 'hotkeys-dialog__list' },
    SHORTCUT_ROWS.flatMap((row) => [
      createEl('dt', { class: 'hotkeys-dialog__keys' },
        row.keys.map((k) => createEl('kbd', { class: 'hotkeys-dialog__kbd' }, [k]))),
      createEl('dd', { class: 'hotkeys-dialog__desc' }, [row.desc]),
    ]));

  const form = createEl('form', { method: 'dialog', class: 'hotkeys-dialog__box' }, [
    createEl('header', { class: 'hotkeys-dialog__head' }, [
      createEl('h2', { id: 'hotkeys-dialog-title' }, ['Keyboard shortcuts']),
      createEl('button', {
        type: 'submit',
        class: 'btn btn--ghost btn--sm hotkeys-dialog__close',
        'aria-label': 'Close keyboard shortcuts',
      }, ['Close']),
    ]),
    list,
  ]);

  const handle = openModalDialog({
    className: 'hotkeys-dialog',
    closedby: 'any',
    ariaLabelledBy: 'hotkeys-dialog-title',
    children: [form],
  });
  dialogEl = handle.element;

  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented) return;
    if (e.key === '?' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (isEditableTarget(document.activeElement)) return;
      if (!dialogEl.open && isModalOpen()) return;
      e.preventDefault();
      if (dialogEl.open) handle.close();
      else handle.show();
    }
  });

  return dialogEl;
}

export function registerPageHotkeys(ctx, { onSubmit, onEscape } = {}) {
  const onKeyDown = (e) => {
    if (!ctx.alive || ctx.active === false || e.defaultPrevented) return;
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && typeof onSubmit === 'function') {
      if (isModalOpen()) return;
      e.preventDefault();
      onSubmit(e);
      return;
    }
    if (e.key === 'Escape' && typeof onEscape === 'function') {
      if (isModalOpen()) return;
      if (onEscape(e) === true) {
        e.preventDefault();
      }
    }
  };
  if (typeof ctx.onKey === 'function') {
    ctx.onKey(onKeyDown, { allowInInputs: true });
    return;
  }
  if (typeof ctx.listen === 'function') {
    ctx.listen(document, 'keydown', onKeyDown);
    return;
  }
  document.addEventListener('keydown', onKeyDown, ctx.signal ? { signal: ctx.signal } : undefined);
  if (!ctx.signal) ctx.onTeardown?.(() => document.removeEventListener('keydown', onKeyDown));
}
