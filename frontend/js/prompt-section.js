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

import { createEl, autoGrow, debounce, armedConfirm } from './utils.js';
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

export function createPromptSection(ctx, adapter) {
  const labelText = adapter.label ?? 'System prompt for this document';
  const input = createEl('textarea', {
    class: 'sysprompt-input', rows: 6,
    'aria-label': labelText,
    placeholder: 'Optional system prompt for this document…',
    value: adapter.get() ?? '',
  });

  // The document this widget is currently anchored to. A page that builds a
  // fresh instance per document (chat: one per drawer build) captures this
  // once and never calls setValue; a page that reuses one instance across
  // documents (notebook) calls setValue on every switch, which re-anchors
  // this to the live owner -- so the anchor tracks "live" there in effect.
  let builtFor = adapter.owner();

  // Commit state per keystroke, debounce only the persist. The old
  // save-on-blur commit lost the text whenever the field was removed under
  // focus (drawer close via Escape/hashchange): a removed textarea never
  // fires `change`, and a preset saved in that window captured
  // system_prompt=null, so applying it later erased the prompt outright.
  // RETURNS the persist's promise (adapter.persist returns one), so a flush
  // is awaitable all the way down -- see flush() below. A block body that
  // dropped it made the flush settle instantly and the await meaningless.
  const schedulePersist = debounce((value, opts) => (
    // null: a pre-create draft, or -- for a reused instance -- no document
    // loaded yet. State rides along until something gives it a home.
    builtFor != null ? adapter.persist(value, builtFor, opts) : undefined
  ), 400);

  const currentValue = () => normalize(input.value);

  // One path for every edit, typed or cleared.
  function edited() {
    autoGrow(input, 480);
    const value = currentValue();
    // A stale editor (document changed under an unrebuilt/unresynced widget)
    // must not write onto the NEW document -- the edit still belongs to the
    // one it was typed for.
    if (adapter.owner() === builtFor) adapter.set(value, builtFor);
    schedulePersist(value);
    adapter.onEdit?.();
    clearBtn.disabled = !value;
  }
  input.addEventListener('input', edited);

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

  // Clear, in one tap and one confirm (owner, 2026-09-26): select-all-delete
  // in a box that can hold tens of thousands of characters was the only way
  // to say "no system prompt". Armed, because the text is typed work. It
  // writes null, which the store takes as "no prompt" -- and with no
  // document open the page creates the next one with exactly this box's
  // content, so a cleared box stays cleared.
  const clearBtn = armedConfirm(
    createEl('button', {
      type: 'button', class: 'btn btn--sm btn--ghost sysprompt-clear',
      title: 'Remove the system prompt', disabled: !normalize(input.value),
    }, ['Clear']),
    () => {
      input.value = '';
      edited();
      schedulePersist.flush(null);
    },
    'Clear prompt?',
    null,
    () => builtFor,
  );
  // blur flushes immediately so a follow-up action (preset save/apply, a
  // document switch) can never race the debounce timer.
  input.addEventListener('change', () => schedulePersist.flush(currentValue()));

  // grow to fit existing content once the drawer has appended it
  queueMicrotask(() => autoGrow(input, 480));

  // Always expanded: a collapsed-when-empty details hid the field behind an
  // extra click and read as "my prompt disappeared".
  // The summary NAMES ITS OWNER: this is the DOCUMENT's prompt, the one the
  // model reads, whatever preset it came from. Labelled only "System prompt"
  // under the old preset select, it read as the selected preset's, so every
  // preset appeared to hold the same text and a Save "to keep what I'm
  // looking at" overwrote a preset with the document's prompt (2026-08-28).
  // A preset's own prompt is shown in the Apply picker and on the Presets
  // page; nothing in the drawer overwrites one any more.
  const actionChildren = [addMediaBtn, pasteMediaBtn, clearBtn].filter(Boolean);
  const element = createEl('details', { class: 'sysprompt', open: true }, [
    createEl('summary', {}, [adapter.label ?? 'System prompt for this document']),
    input,
    mediaEl,
    createEl('div', { class: 'sysprompt__actions' }, actionChildren),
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
    input.value = value ?? '';
    clearBtn.disarm();
    clearBtn.disabled = !normalize(input.value);
    autoGrow(input, 480);
    // this sync IS the document-switch point for a reused instance
    builtFor = adapter.owner();
    // an external sync must not be followed by a stale write racing behind it
    schedulePersist.cancel();
    renderMedia();
  }

  function refreshMedia() {
    renderMedia();
  }

  // Returns the pending persist's promise (undefined when nothing is
  // pending), so a caller that reads the document back from the server right
  // after -- chat's Send -- can wait for it.
  function cancel() {
    schedulePersist.cancel();
  }

  function flush(opts) {
    return schedulePersist.flush(currentValue(), opts);
  }

  // On teardown FLUSH, never cancel: navigating away within the debounce
  // window is the same data-loss shape as the drawer closing under focus --
  // the text is typed, the user believes it is saved, and no `change` fires
  // for a removed field. The write targets the captured document id, so it
  // stays correct after the mount is gone; flush() is a no-op when nothing
  // is pending.
  const offTeardown = ctx.onTeardown(() => flush());

  // The phone's version of the same window: backgrounding Safari (home,
  // app switch, lock) fires no teardown and no `change` -- the tab is frozen
  // with the debounce timer unfired, and a frozen tab may later be discarded
  // or resurrected with its old heap, either of which loses or re-plays the
  // edit. Flush at the last moment the page is known to be running, with
  // keepalive so the write survives an unload. The hook lives as long as the
  // section: a detached section is NOT a dead one (notebook keeps its single
  // section through every drawer close), so only an explicit release() --
  // chat, replacing a section -- drops it.
  const offHide = ctx.onHide(() => flush({ keepalive: true }));

  // Both hooks go, not only the hide one: the teardown hook closes over this
  // section's textarea, and chat builds a section per drawer render, so one
  // left behind per render pins a detached field for the life of the mount.
  function release() {
    flush();
    offHide();
    offTeardown();
  }

  return { element, setValue, refreshMedia, flush, cancel, release };
}
