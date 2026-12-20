// Unified native <dialog> helpers for modal sheets and read-only/picker dialogs.
//
// Dismiss safety split:
//   - `createSheetDialog(...)`: defaults to `closedby="closerequest"` so
//     dirty/editor sheets (system prompt, raw Jinja, capture form) ignore
//     accidental iPhone edge taps on the backdrop while keeping Esc / Close.
//   - `openModalDialog(...)`: defaults to `closedby="any"` with Safari
//     `wireDialogLightDismiss` fallback for read-only/picker modals and the
//     compact `?` contextual help bottom-sheet.

import { createEl, wireDialogLightDismiss } from '../../js/utils.js';
import { isFinePointer } from '../shell.js';

function restoreFocus(el) {
  if (!el || typeof el.focus !== 'function') return;
  try {
    if (el.isConnected === false) return;
    el.focus();
  } catch { /* element detached or unfocusable */ }
}

function setupDialog({
  element = null,
  className = '',
  id = undefined,
  ariaLabel = undefined,
  ariaLabelledBy = undefined,
  closedby = 'any',
  mount = null,
  children = [],
  signal = null,
  closeOnHashChange = true,
  removeOnClose = false,
  onCancel = null,
  onClose = null,
  onBeforeOpen = null,
  focusTarget = null,
  focusOnFinePointerOnly = false,
} = {}) {
  const created = !element;
  const dialog = element ?? createEl('dialog', {
    ...(id ? { id } : {}),
    ...(className ? { class: className } : {}),
    closedby,
    ...(ariaLabel ? { 'aria-label': ariaLabel } : {}),
    ...(ariaLabelledBy ? { 'aria-labelledby': ariaLabelledBy } : {}),
  }, children);

  if (!created) {
    if (closedby) dialog.setAttribute?.('closedby', closedby);
    if (ariaLabel && !dialog.getAttribute?.('aria-label')) dialog.setAttribute?.('aria-label', ariaLabel);
    if (ariaLabelledBy && !dialog.getAttribute?.('aria-labelledby')) dialog.setAttribute?.('aria-labelledby', ariaLabelledBy);
  } else if (mount) {
    mount.append(dialog);
  }

  let openerEl = null;
  let tornDown = false;
  const ac = new AbortController();
  const linkAbort = () => dispose();
  if (signal) {
    if (signal.aborted) {
      tornDown = true;
    } else {
      signal.addEventListener('abort', linkAbort, { once: true, signal: ac.signal });
    }
  }

  if (closedby === 'any') {
    wireDialogLightDismiss(dialog);
  }

  dialog.addEventListener('cancel', (event) => {
    if (typeof onCancel === 'function') onCancel(event, dialog);
  }, { signal: ac.signal });

  dialog.addEventListener('close', () => {
    // Native close fires asynchronously; ignore stale events if immediately reopened.
    if (dialog.open) return;
    const returnValue = dialog.returnValue ?? '';
    dialog.returnValue = '';
    try {
      onClose?.(returnValue, dialog);
    } finally {
      if (removeOnClose && created) {
        dialog.remove?.();
      }
      const target = openerEl;
      openerEl = null;
      restoreFocus(target);
      if (removeOnClose) dispose();
    }
  }, { signal: ac.signal });

  if (closeOnHashChange && typeof window?.addEventListener === 'function') {
    window.addEventListener('hashchange', () => {
      if (dialog.open) dialog.close();
    }, { signal: ac.signal });
  }

  function show({ opener = null } = {}) {
    if (tornDown) return dialog;
    if (created && mount && dialog.isConnected === false) {
      mount.append(dialog);
    }
    openerEl = opener ?? (typeof document !== 'undefined' ? document.activeElement : null);
    onBeforeOpen?.(dialog);
    dialog.returnValue = '';
    if (!dialog.open) {
      if (typeof dialog.showModal === 'function') dialog.showModal();
      else dialog.setAttribute?.('open', '');
    }
    const target = typeof focusTarget === 'function' ? focusTarget(dialog) : focusTarget;
    if (target && (!focusOnFinePointerOnly || isFinePointer())) {
      queueMicrotask(() => {
        if (dialog.open) restoreFocus(target);
      });
    }
    return dialog;
  }

  function close(returnValue = '') {
    if (!dialog.open && !dialog.hasAttribute?.('open')) return;
    if (typeof dialog.close === 'function') {
      if (returnValue !== undefined && returnValue !== '') dialog.close(returnValue);
      else dialog.close();
    } else {
      dialog.removeAttribute?.('open');
      dialog.returnValue = '';
      onClose?.(returnValue ?? '', dialog);
      if (removeOnClose && created) dialog.remove?.();
      const target = openerEl;
      openerEl = null;
      restoreFocus(target);
    }
  }

  function dispose() {
    if (tornDown) return;
    tornDown = true;
    ac.abort();
    if (dialog.open && typeof dialog.close === 'function') {
      try { dialog.close(); } catch { /* ignore */ }
    }
    if (created) dialog.remove?.();
  }

  return {
    element: dialog,
    show,
    close,
    dispose,
    get open() { return Boolean(dialog.open); },
  };
}

// Dirty/editor sheet helper: defaults to `closedby="closerequest"` so stray
// backdrop taps never discard typed edits or abort active runs.
export function createSheetDialog(opts = {}) {
  return setupDialog({
    closedby: 'closerequest',
    mount: typeof document !== 'undefined' ? document.body : null,
    ...opts,
  });
}

// Read-only / picker modal helper: defaults to `closedby="any"` with Safari
// pointerdown+pointerup light-dismiss fallback.
export function openModalDialog(opts = {}) {
  const { openImmediately = false, opener = null, ...rest } = opts;
  const handle = setupDialog({
    closedby: 'any',
    mount: typeof document !== 'undefined' ? document.body : null,
    ...rest,
  });
  if (openImmediately) handle.show({ opener });
  return handle;
}
