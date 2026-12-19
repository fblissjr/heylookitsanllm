// Shared per-document system-prompt editor -- the drawer section for any
// page whose document carries a system prompt (chat conversations). Extracted
// from chat.js's original per-conversation prompt section, which fixed a real
// data-loss bug (see the commit-per-keystroke comment below); this factory is
// now the only place that logic lives, so a page can't drift from it by copy-paste.
//
// adapter = {
//   owner():                string|null  -- the document id this edit belongs to
//   get():                  string|null  -- the document's current prompt (may be '' or null)
//   set(value, ownerId):    void         -- commit to page state (per keystroke)
//   persist(value, ownerId, opts?): void -- write to the server (debounced);
//                                           opts is `{ keepalive: true }` on a
//                                           hide-time flush -- pass it to the
//                                           request so the write survives unload
//   onEdit?():              void         -- optional, fires after every keystroke
//                                           (the preset section's provenance line)
//   label?:                 string       -- the section summary. Names WHOSE
//                                           prompt this is; see the comment
//                                           at the <details> below for why
//                                           that is not cosmetic
// }
//
// Returns { element, setValue, flush, release }:
//   element   the <details> to mount as a drawer section
//   setValue  external sync (document switch, preset apply): repaints the
//             textarea AND re-anchors which document new edits target
//   flush     force any pending debounced persist to fire now -- call before
//             switching the active document out from under a long-lived
//             instance (see notebook.js's selectNotebook)
//   release   flush + drop the hide hook. A page that builds a NEW section
//             per drawer render (chat) releases the one it replaces; a page
//             that keeps one for the mount (notebook) never calls it

import { createEl, debounce, armedConfirm } from './utils.js';
import { prepareImage, blobToBase64 } from './image-prep.js';
import {
  extractDataTransferMediaFiles,
  canReadClipboardMedia,
  readClipboardMediaFiles,
  wireElementDropFiles,
} from './clipboard-media.js';

const normalize = (raw) => raw.trim() || null;
export const MAX_SYSTEM_IMAGES = 6;

export function systemMediaPreviewSrc(block) {
  const src = block?.source;
  if (!src) return '';
  if (src.type === 'url' && src.url) return src.url;
  if (src.type === 'base64' && src.data) {
    return `data:${src.media_type || 'image/jpeg'};base64,${src.data}`;
  }
  return '';
}

// Shared system-image strip (thumbnails + remove + file picker + clipboard
// paste button) reused by prompt-section.js and both preset editors so there
// is one canonical implementation of thumbnail/cap/paste behavior.
export function createSystemMediaStrip({
  getMedia,
  setMedia,
  onChange = null,
  onStatus = null,
  getVision = null,
  isAlive = () => true,
  fileAriaLabel = 'Attach system image',
  addTitle = 'Attach reference image(s)',
  pasteTitle = 'Paste copied image from clipboard',
  altPrefix = 'System image',
} = {}) {
  const fileInput = createEl('input', {
    type: 'file',
    accept: 'image/*',
    multiple: true,
    hidden: true,
    'aria-label': fileAriaLabel,
  });
  const thumbsEl = createEl('div', { class: 'sysprompt__thumbs', hidden: true });
  const addBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost sysprompt__add-media',
    title: addTitle,
  }, ['+ System image']);
  let pasteBtn = null;

  const render = () => {
    const blocks = getMedia() ?? [];
    const atCap = blocks.length >= MAX_SYSTEM_IMAGES;
    addBtn.disabled = atCap;
    if (pasteBtn) pasteBtn.disabled = atCap;
    thumbsEl.hidden = blocks.length === 0;
    thumbsEl.replaceChildren(...blocks.map((block, idx) => {
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'sysprompt__thumb-rm',
        'aria-label': `Remove system image ${idx + 1}`,
        title: 'Remove image',
      }, ['×']);
      rmBtn.addEventListener('click', () => {
        if (!isAlive()) return;
        const next = (getMedia() ?? []).filter((_, i) => i !== idx);
        setMedia(next);
        render();
        onChange?.(next);
      });
      return createEl('div', { class: 'sysprompt__thumb' }, [
        createEl('img', {
          src: systemMediaPreviewSrc(block),
          alt: `${altPrefix} ${idx + 1}`,
          decoding: 'async',
          loading: 'lazy',
        }),
        rmBtn,
      ]);
    }));
  };

  const addFiles = async (files) => {
    if (!files?.length) return;
    const existing = getMedia() ?? [];
    const added = await filesToSystemMediaBlocks(files, {
      existingCount: existing.length,
      onStatus,
      vision: getVision ? getVision() : null,
    });
    if (!isAlive() || !added.length) return;
    const next = [...existing, ...added];
    setMedia(next);
    render();
    onChange?.(next);
  };

  if (canReadClipboardMedia()) {
    pasteBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost sysprompt__paste-media',
      title: pasteTitle,
    }, ['Paste image']);
    pasteBtn.addEventListener('click', async () => {
      const { files, empty, error } = await readClipboardMediaFiles({ acceptMimes: ['image/'] });
      if (!isAlive()) return;
      if (error) { onStatus?.(error, true); return; }
      if (empty) { onStatus?.('No image found on the clipboard.', true); return; }
      await addFiles(files);
    });
  }

  fileInput.addEventListener('change', async () => {
    const files = [...(fileInput.files ?? [])];
    fileInput.value = '';
    await addFiles(files);
  });
  addBtn.addEventListener('click', () => fileInput.click());

  const el = createEl('div', { class: 'sysprompt__media' }, [
    thumbsEl,
    createEl('div', { class: 'sysprompt__actions' }, [addBtn, pasteBtn].filter(Boolean)),
    fileInput,
  ]);
  render();
  return { el, thumbsEl, addBtn, pasteBtn, fileInput, render, addFiles };
}

export async function filesToSystemMediaBlocks(
  files,
  { existingCount = 0, onStatus, budgetTokens = null, vision = null } = {},
) {
  const remaining = Math.max(0, MAX_SYSTEM_IMAGES - existingCount);
  if (remaining === 0) {
    onStatus?.(`System prompt can hold at most ${MAX_SYSTEM_IMAGES} images.`, true);
    return [];
  }
  const picked = [...files].filter((f) => f && (!f.type || f.type.startsWith('image/')));
  if (!picked.length) {
    onStatus?.('Only image files can be attached to the system prompt.', true);
    return [];
  }
  const limited = picked.slice(0, remaining);
  if (picked.length > remaining) {
    onStatus?.(`Attached ${remaining} of ${picked.length} images (max ${MAX_SYSTEM_IMAGES}).`);
  }
  const blocks = [];
  for (const file of limited) {
    const prepped = await prepareImage(file, { budgetTokens, vision });
    const data = await blobToBase64(prepped.blob);
    blocks.push({
      type: 'image',
      source: {
        type: 'base64',
        media_type: prepped.mediaType || file.type || 'image/jpeg',
        data,
      },
    });
  }
  return blocks;
}

function promptWordCountLabel(text) {
  const trimmed = (text ?? '').trim();
  if (!trimmed) return 'Empty';
  const words = trimmed.split(/\s+/).length;
  return `${words.toLocaleString()} ${words === 1 ? 'word' : 'words'}`;
}

export function createPromptSection(ctx, adapter) {
  const labelText = adapter.label ?? 'System prompt';
  let rawText = adapter.get() ?? '';

  // The document this widget is currently anchored to.
  let builtFor = adapter.owner();

  const schedulePersist = debounce((value, opts) => (
    builtFor != null ? adapter.persist(value, builtFor, opts) : undefined
  ), 400);

  const currentValue = () => normalize(rawText);

  let previewBodyEl = null;
  let previewTextEl = null;
  let previewMetaEl = null;
  let sheetDialog = null;
  let sheetArea = null;
  let sheetClearBtn = null;
  let detachSheetVv = null;
  let openSnapshot = null;

  function paintPreview() {
    if (previewMetaEl) previewMetaEl.textContent = promptWordCountLabel(rawText);
    if (previewBodyEl && previewTextEl) {
      const trimmed = rawText.trim();
      previewTextEl.textContent = trimmed || 'No system prompt — tap to write one…';
      previewBodyEl.classList.toggle('sysprompt-card__preview--empty', !trimmed);
    }
    if (sheetClearBtn) sheetClearBtn.disabled = !normalize(rawText);
  }

  const schedulePreviewAndEdit = debounce(() => {
    adapter.onEdit?.();
    paintPreview();
  }, 120);

  function commitRaw(nextRaw, { flushNow = false } = {}) {
    rawText = nextRaw ?? '';
    const value = currentValue();
    if (adapter.owner() === builtFor) adapter.set(value, builtFor);
    if (flushNow) {
      schedulePersist.cancel();
      if (builtFor != null) adapter.persist(value, builtFor);
      schedulePreviewAndEdit.cancel();
      adapter.onEdit?.();
      paintPreview();
    } else {
      schedulePersist(value);
      if (sheetClearBtn) sheetClearBtn.disabled = !value;
      schedulePreviewAndEdit();
    }
  }

  // ---- Optional system-prompt image strip ----
  const hasMediaAdapter = typeof adapter.getMedia === 'function' && typeof adapter.setMedia === 'function';
  let mediaEl = null;
  let thumbsEl = null;
  let mediaNoteEl = null;
  let addMediaBtn = null;
  let pasteMediaBtn = null;
  let mediaFileInput = null;

  async function addSystemImageFiles(files) {
    if (!hasMediaAdapter || !files?.length || adapter.owner() !== builtFor) return;
    const canAttach = adapter.canAttachMedia ? Boolean(adapter.canAttachMedia()) : true;
    if (!canAttach) {
      adapter.onStatus?.('Selected model cannot read images.', true);
      return;
    }
    const existing = adapter.getMedia() ?? [];
    const added = await filesToSystemMediaBlocks(files, {
      existingCount: existing.length,
      onStatus: adapter.onStatus,
      budgetTokens: adapter.getImageBudget ? adapter.getImageBudget() : null,
      vision: adapter.getVision ? adapter.getVision() : null,
    });
    if (!ctx.alive || adapter.owner() !== builtFor || !added.length) return;
    adapter.setMedia([...existing, ...added], builtFor);
    renderMedia();
    adapter.onEdit?.();
  }

  function renderMedia() {
    if (!hasMediaAdapter || !mediaEl) return;
    const blocks = adapter.getMedia() ?? [];
    const canAttach = adapter.canAttachMedia ? Boolean(adapter.canAttachMedia()) : true;
    const atCap = blocks.length >= MAX_SYSTEM_IMAGES;
    mediaEl.hidden = !canAttach && blocks.length === 0;
    addMediaBtn.hidden = !canAttach;
    addMediaBtn.disabled = atCap;
    if (pasteMediaBtn) {
      pasteMediaBtn.hidden = !canAttach;
      pasteMediaBtn.disabled = atCap;
    }

    thumbsEl.hidden = blocks.length === 0;
    thumbsEl.replaceChildren(...blocks.map((block, idx) => {
      const rmBtn = createEl('button', {
        type: 'button',
        class: 'sysprompt__thumb-rm',
        'aria-label': `Remove system image ${idx + 1}`,
        title: 'Remove image',
      }, ['×']);
      rmBtn.addEventListener('click', () => {
        if (adapter.owner() !== builtFor) return;
        const next = (adapter.getMedia() ?? []).filter((_, i) => i !== idx);
        adapter.setMedia(next, builtFor);
        renderMedia();
        adapter.onEdit?.();
      });
      return createEl('div', { class: 'sysprompt__thumb' }, [
        createEl('img', {
          src: systemMediaPreviewSrc(block),
          alt: `System prompt image ${idx + 1}`,
          decoding: 'async',
          loading: 'lazy',
        }),
        rmBtn,
      ]);
    }));

    const unsupported = blocks.length > 0 && !canAttach;
    const placement = adapter.mediaPlacement ? adapter.mediaPlacement() : 'native';
    const hoisted = blocks.length > 0 && canAttach && placement === 'first_user';
    mediaNoteEl.hidden = !unsupported && !hoisted;
    mediaNoteEl.textContent = unsupported
      ? 'Selected model cannot read images — these attachments will be omitted until you switch to a vision model.'
      : hoisted
        ? 'Sent at the start of the first message for this model.'
        : '';
  }

  if (hasMediaAdapter) {
    mediaFileInput = createEl('input', {
      type: 'file',
      accept: 'image/*',
      multiple: true,
      hidden: true,
      'aria-label': 'Attach image to system prompt',
    });
    mediaFileInput.addEventListener('change', async () => {
      const files = [...(mediaFileInput.files ?? [])];
      mediaFileInput.value = '';
      await addSystemImageFiles(files);
    });
    addMediaBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost sysprompt__add-media',
      title: 'Attach reference image(s) to the system prompt (sent with every turn and cached)',
    }, ['+ System image']);
    addMediaBtn.addEventListener('click', () => mediaFileInput.click());
    if (canReadClipboardMedia()) {
      pasteMediaBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost sysprompt__paste-media',
        title: 'Paste copied image from clipboard into the system prompt',
      }, ['Paste image']);
      pasteMediaBtn.addEventListener('click', async () => {
        const { files, empty, error } = await readClipboardMediaFiles({ acceptMimes: ['image/'] });
        if (!ctx.alive || adapter.owner() !== builtFor) return;
        if (error) {
          adapter.onStatus?.(error, true);
          return;
        }
        if (empty) {
          adapter.onStatus?.('No image found on the clipboard.', true);
          return;
        }
        await addSystemImageFiles(files);
      });
    }
    thumbsEl = createEl('div', { class: 'sysprompt__thumbs', hidden: true });
    mediaNoteEl = createEl('div', {
      class: 'sysprompt__media-note muted small',
      role: 'status',
      hidden: true,
    });
    mediaEl = createEl('div', { class: 'sysprompt__media', hidden: true }, [
      thumbsEl,
      mediaNoteEl,
      mediaFileInput,
    ]);
    renderMedia();
  }

  // Full-screen prompt editor (<dialog> mounted on document.body): eliminates
  // the iOS Safari nested-scroll trap of editing a textarea inside a scrolling
  // drawer. Cancel reverts; Done / Escape commits & flushes.
  const closeSheet = (reason = 'done') => {
    if (sheetDialog?.open) sheetDialog.close(reason);
  };

  const openFullScreenSheet = () => {
    openSnapshot = rawText;
    if (!sheetDialog) {
      const cancelBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost sysprompt-sheet__cancel',
      }, ['Cancel']);
      cancelBtn.addEventListener('click', () => closeSheet('cancel'));

      sheetClearBtn = armedConfirm(
        createEl('button', {
          type: 'button',
          class: 'btn btn--sm btn--ghost sysprompt-clear',
          title: 'Remove the system prompt',
          disabled: !normalize(rawText),
        }, ['Clear']),
        () => {
          if (sheetArea) sheetArea.value = '';
          commitRaw('', { flushNow: true });
        },
        'Clear prompt?',
        null,
        () => builtFor,
      );

      const doneBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--primary sysprompt-sheet__done',
      }, ['Done']);
      doneBtn.addEventListener('click', () => closeSheet('done'));

      sheetArea = createEl('textarea', {
        class: 'sysprompt-sheet__input sysprompt-input',
        'aria-label': labelText,
        placeholder: 'Write system prompt…',
        autofocus: true,
      });
      sheetArea.addEventListener('input', () => {
        commitRaw(sheetArea.value);
      });

      const titleId = `sysprompt-sheet-title-${Math.random().toString(36).slice(2, 8)}`;
      // closedby="closerequest": Esc / Cancel / Done close it, but accidental
      // edge taps on the backdrop never dismiss an edited prompt.
      sheetDialog = createEl('dialog', {
        class: 'sysprompt-sheet',
        closedby: 'closerequest',
        'aria-labelledby': titleId,
      }, [
        createEl('header', { class: 'sysprompt-sheet__head' }, [
          cancelBtn,
          createEl('h2', { id: titleId, class: 'sysprompt-sheet__title' }, ['System Prompt']),
          sheetClearBtn,
          doneBtn,
        ]),
        sheetArea,
      ]);

      // Always clean up visualViewport listener & reset returnValue on close
      // (covers Done, Cancel, and Escape equally).
      sheetDialog.addEventListener('close', () => {
        detachSheetVv?.();
        detachSheetVv = null;
        sheetClearBtn?.disarm();
        const reason = sheetDialog?.returnValue ?? '';
        if (sheetDialog) sheetDialog.returnValue = '';
        if (reason === 'cancel' && openSnapshot !== null) {
          if (openSnapshot !== rawText) {
            commitRaw(openSnapshot, { flushNow: true });
          } else {
            schedulePersist.cancel();
            schedulePreviewAndEdit.cancel();
          }
        } else {
          schedulePreviewAndEdit.flush();
          schedulePersist.flush(currentValue());
        }
        openSnapshot = null;
      });
      document.body.append(sheetDialog);
    }

    sheetArea.value = rawText;
    sheetClearBtn.disabled = !normalize(rawText);
    let vvRaf = null;
    const syncVv = () => {
      const h = Math.round(window.visualViewport?.height || window.innerHeight || 640);
      sheetDialog?.style.setProperty('--sheet-vh', `${h}px`);
    };
    const scheduleVv = () => {
      if (vvRaf !== null) return;
      vvRaf = requestAnimationFrame(() => {
        vvRaf = null;
        syncVv();
      });
    };
    syncVv();
    detachSheetVv?.();
    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', scheduleVv);
      detachSheetVv = () => {
        if (vvRaf !== null) { cancelAnimationFrame(vvRaf); vvRaf = null; }
        window.visualViewport?.removeEventListener('resize', scheduleVv);
      };
    }
    if (!sheetDialog.open && typeof sheetDialog.showModal === 'function') {
      sheetDialog.showModal();
    }
    sheetArea.focus();
  };

  previewMetaEl = createEl('span', { class: 'sysprompt-card__meta muted small' }, ['']);
  const editBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm btn--ghost sysprompt-card__edit',
    title: 'Edit system prompt in full-screen editor',
  }, ['Edit']);
  editBtn.addEventListener('click', openFullScreenSheet);

  previewTextEl = createEl('span', { class: 'sysprompt-card__preview-text' }, ['']);
  previewBodyEl = createEl('button', {
    type: 'button',
    class: 'sysprompt-card__preview',
    title: 'Tap to edit system prompt',
  }, [previewTextEl]);
  previewBodyEl.addEventListener('click', openFullScreenSheet);
  paintPreview();

  const mediaActions = [addMediaBtn, pasteMediaBtn].filter(Boolean);
  const element = createEl('section', { class: 'sysprompt-card', 'aria-label': labelText }, [
    createEl('div', { class: 'sysprompt-card__head' }, [
      createEl('span', { class: 'sysprompt-card__label' }, ['System prompt']),
      previewMetaEl,
      editBtn,
    ]),
    previewBodyEl,
    mediaEl,
    mediaActions.length ? createEl('div', { class: 'sysprompt__actions' }, mediaActions) : null,
  ].filter(Boolean));

  if (hasMediaAdapter) {
    element.addEventListener('paste', (e) => {
      const files = extractDataTransferMediaFiles(e.clipboardData, { acceptMimes: ['image/'] });
      if (!files.length) return;
      e.stopPropagation();
      const canAttach = adapter.canAttachMedia ? Boolean(adapter.canAttachMedia()) : true;
      if (canAttach) e.preventDefault();
      addSystemImageFiles(files);
    });
    wireElementDropFiles(element, {
      dragOverClass: 'sysprompt--dragover',
      onFiles: (files) => addSystemImageFiles(files),
    });
  }

  function setValue(value) {
    const nextOwner = adapter.owner();
    const ownerChanged = nextOwner !== builtFor;
    // Cancel any pending debounce and re-anchor before closing the dialog so
    // the close handler cannot flush the new value under the previous owner.
    schedulePersist.cancel();
    builtFor = nextOwner;
    rawText = value ?? '';
    openSnapshot = rawText;
    if (ownerChanged && sheetDialog?.open) sheetDialog.close('done');
    else if (sheetArea && sheetDialog?.open) sheetArea.value = rawText;
    sheetClearBtn?.disarm();
    paintPreview();
    renderMedia();
  }

  function refreshMedia() {
    renderMedia();
  }

  function cancel() {
    schedulePreviewAndEdit.cancel();
    schedulePersist.cancel();
  }

  function flush(opts) {
    schedulePreviewAndEdit.flush();
    return schedulePersist.flush(currentValue(), opts);
  }

  const cleanupSheet = () => {
    detachSheetVv?.();
    detachSheetVv = null;
    if (sheetDialog?.open) sheetDialog.close('done');
    sheetDialog?.remove();
    sheetDialog = null;
    sheetArea = null;
    sheetClearBtn = null;
  };

  const offSuspend = ctx.onSuspend?.(() => {
    if (sheetDialog?.open) sheetDialog.close('done');
  });
  const offTeardown = ctx.onTeardown(() => {
    cleanupSheet();
    flush();
  });
  const offHide = ctx.onHide(() => flush({ keepalive: true }));

  function release() {
    cleanupSheet();
    flush();
    offSuspend?.();
    offHide();
    offTeardown();
  }

  return { element, setValue, refreshMedia, openEditor: openFullScreenSheet, flush, cancel, release };
}
