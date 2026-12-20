// Swipe-native Applet Switcher (<dialog class="switcher-dialog">).
//
// One navigation surface for both iPhone Safari and desktop Chrome:
// - On touch: horizontal CSS scroll-snap + scroll-driven backdrop opacity so
//   swiping the sheet off to the left tracks the thumb at 120 Hz.
// - On desktop: Cmd/Ctrl-K opens with an auto-focused filter box and arrow/Enter
//   navigation across Create / Inspect / System groups.
// - Inline WebKit feature safety: IntersectionObserver settles swipe-to-close
//   without needing scrollsnapchange, and 2-rAF scroll positioning works
//   without scroll-initial-target.

import { createEl } from '../js/utils.js';
import { hasActiveSession, logoutSession, onSessionChange } from '../js/api.js';

const GROUP_LABELS = [
  ['create', 'Create'],
  ['inspect', 'Inspect'],
  ['system', 'System'],
];

export function createAppletSwitcher({
  triggerBtn,
  onSelect,
  onOpenHotkeys,
  server = null,
  isFinePointer = () => Boolean(typeof matchMedia === 'function' && matchMedia('(pointer: fine)').matches),
  prefersReducedMotion = () => Boolean(typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches),
}) {
  let applets = [];
  let activeId = null;
  const busyMap = new Map(); // appletId -> label string
  let visibleItems = [];
  let focusIndex = -1;
  let canSwipeClose = false;
  let closeTimer = null;
  let lastOpener = null;

  const closeBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--ghost btn--sm switcher__close',
    'aria-label': 'Close applet switcher',
  }, ['Close']);

  const searchInput = createEl('input', {
    id: 'switcher-search',
    class: 'input switcher__search',
    type: 'search',
    placeholder: 'Jump to applet...',
    autocomplete: 'off',
    autocorrect: 'off',
    autocapitalize: 'none',
    spellcheck: 'false',
  });

  const serverStatusEl = createEl('div', { class: 'switcher__server', role: 'status' });
  const groupsEl = createEl('div', { class: 'switcher__groups' });
  const footEl = createEl('footer', { class: 'switcher__foot' });

  const sheetEl = createEl('nav', {
    class: 'switcher-sheet',
    'aria-label': 'Applets',
  }, [
    createEl('header', { class: 'switcher__head' }, [
      createEl('div', { class: 'brand', id: 'switcher-title' }, [
        'hey',
        createEl('span', { class: 'brand__accent' }, ['look']),
      ]),
      closeBtn,
    ]),
    serverStatusEl,
    createEl('div', { class: 'switcher__search-wrap' }, [
      createEl('label', { class: 'sr-only', for: 'switcher-search' }, ['Jump to applet']),
      searchInput,
    ]),
    groupsEl,
    footEl,
  ]);

  const scrollerEl = createEl('div', { class: 'switcher-scroller' }, [sheetEl]);

  const dialogEl = createEl('dialog', {
    id: 'applet-switcher',
    class: 'switcher-dialog',
    'aria-labelledby': 'switcher-title',
  }, [scrollerEl]);

  document.body.append(dialogEl);

  const reducedMotion = () => Boolean(prefersReducedMotion());
  const finePointer = () => Boolean(isFinePointer());

  // Settle swipe-dismissal across both Chrome and iOS Safari WebKit.
  const io = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!dialogEl.open) continue;
      if (entry.intersectionRatio >= 0.5) {
        canSwipeClose = true;
      } else if (canSwipeClose && entry.intersectionRatio === 0) {
        finishClose();
      }
    }
  }, { root: scrollerEl, threshold: [0, 0.5] });
  io.observe(sheetEl);

  function finishClose() {
    clearTimeout(closeTimer);
    closeTimer = null;
    canSwipeClose = false;
    if (dialogEl.open) dialogEl.close();
    const target = lastOpener;
    lastOpener = null;
    target?.focus?.();
  }

  function close({ instant = false } = {}) {
    if (!dialogEl.open) return;
    if (instant || reducedMotion()) {
      finishClose();
      return;
    }
    canSwipeClose = true;
    scrollerEl.scrollTo({ left: scrollerEl.scrollWidth, behavior: 'smooth' });
    clearTimeout(closeTimer);
    closeTimer = setTimeout(finishClose, 260);
  }

  function renderServerStatus() {
    if (!server) {
      serverStatusEl.hidden = true;
      return;
    }
    const loaded = server.loadedModels();
    const busyCount = busyMap.size;
    if (!loaded.length && server.adminLoadedAt === 0) {
      serverStatusEl.hidden = true;
      return;
    }
    serverStatusEl.hidden = false;
    const dot = createEl('span', {
      class: `switcher__server-dot${busyCount ? ' switcher__server-dot--busy' : loaded.length ? ' switcher__server-dot--loaded' : ''}`,
      'aria-hidden': 'true',
    });
    let label = 'Idle · no model loaded';
    if (loaded.length === 1) {
      label = `Loaded · ${loaded[0].id}`;
    } else if (loaded.length > 1) {
      label = `${loaded.length} loaded · ${loaded[0].id}`;
    }
    serverStatusEl.replaceChildren(
      dot,
      createEl('span', { class: 'switcher__server-text' }, [label]),
    );
  }

  function open({ focusSearch = false, opener = null } = {}) {
    if (dialogEl.open) {
      if (focusSearch) {
        searchInput.focus();
        searchInput.select();
      }
      return;
    }
    lastOpener = opener ?? triggerBtn;
    searchInput.value = '';
    focusIndex = -1;
    renderServerStatus();
    renderList();
    renderFooter();
    canSwipeClose = false;
    dialogEl.showModal();

    if (reducedMotion()) {
      scrollerEl.style.scrollBehavior = 'auto';
      scrollerEl.scrollLeft = 0;
      scrollerEl.style.scrollBehavior = '';
      canSwipeClose = true;
    } else {
      scrollerEl.style.scrollBehavior = 'auto';
      scrollerEl.scrollLeft = scrollerEl.scrollWidth;
      requestAnimationFrame(() => {
        scrollerEl.style.scrollBehavior = '';
        scrollerEl.scrollTo({ left: 0, behavior: 'smooth' });
      });
    }

    // Never pop the iOS software keyboard on a simple touch tap; focus the
    // filter input automatically on Cmd-K or fine-pointer desktop clicks.
    if (focusSearch || finePointer()) {
      searchInput.focus({ preventScroll: true });
    } else {
      closeBtn.focus({ preventScroll: true });
    }
  }

  function selectApplet(id) {
    close({ instant: true });
    onSelect?.(id);
  }

  function setFocusedRow(index) {
    if (visibleItems.length === 0) {
      focusIndex = -1;
      return;
    }
    focusIndex = ((index % visibleItems.length) + visibleItems.length) % visibleItems.length;
    for (let i = 0; i < visibleItems.length; i++) {
      visibleItems[i].el.classList.toggle('switcher__item--focused', i === focusIndex);
    }
    visibleItems[focusIndex].el.scrollIntoView({ block: 'nearest' });
  }

  function renderList() {
    const q = searchInput.value.trim().toLowerCase();
    visibleItems = [];
    const sections = [];

    for (const [groupKey, groupTitle] of GROUP_LABELS) {
      const items = applets.filter((a) => {
        if (a.group !== groupKey) return false;
        if (!q) return true;
        const hay = `${a.title} ${a.short} ${a.id} ${a.group} ${a.description || ''}`.toLowerCase();
        return hay.includes(q);
      });
      if (items.length === 0) continue;

      const ul = createEl('ul', { class: 'switcher__list' });
      for (const a of items) {
        const isCurrent = a.id === activeId;
        const busyLabel = busyMap.get(a.id);
        const badges = [];
        if (busyLabel) {
          badges.push(createEl('span', { class: 'switcher__badge switcher__badge--live' }, [busyLabel]));
        } else if (server && !server.supportsApplet(a)) {
          badges.push(createEl('span', { class: 'switcher__badge switcher__badge--muted' }, ['no model']));
        } else if (a.keepAlive) {
          badges.push(createEl('span', { class: 'switcher__badge' }, ['live']));
        }

        const link = createEl('a', {
          class: 'switcher__item',
          href: `#/${a.id}`,
          dataset: { appletId: a.id },
          ...(isCurrent ? { 'aria-current': 'page' } : {}),
        }, [
          createEl('span', { class: 'switcher__item-main' }, [
            createEl('span', { class: 'switcher__item-title' }, [a.title]),
            ...(a.description
              ? [createEl('span', { class: 'switcher__item-desc' }, [a.description])]
              : []),
          ]),
          ...(badges.length ? [createEl('span', { class: 'switcher__item-badges' }, badges)] : []),
        ]);

        link.addEventListener('click', (e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
          e.preventDefault();
          selectApplet(a.id);
        });

        ul.append(createEl('li', {}, [link]));
        visibleItems.push({ applet: a, el: link });
      }

      sections.push(createEl('section', { class: 'switcher__group' }, [
        createEl('div', { class: 'switcher__group-title' }, [groupTitle]),
        ul,
      ]));
    }

    if (sections.length === 0) {
      sections.push(createEl('div', { class: 'empty-state' }, ['No matching applets.']));
    }
    groupsEl.replaceChildren(...sections);
    focusIndex = q && visibleItems.length > 0 ? 0 : -1;
    if (focusIndex === 0) setFocusedRow(0);
  }

  function renderFooter() {
    const kids = [];
    const shortcutsBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--ghost btn--sm',
    }, ['Shortcuts (?)']);
    shortcutsBtn.addEventListener('click', () => {
      close({ instant: true });
      onOpenHotkeys?.();
    });
    kids.push(shortcutsBtn);

    if (hasActiveSession()) {
      const logoutBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm',
      }, ['Sign out']);
      logoutBtn.addEventListener('click', () => {
        logoutBtn.disabled = true;
        logoutSession();
      });
      kids.push(logoutBtn);
    }
    footEl.replaceChildren(...kids);
  }

  closeBtn.addEventListener('click', () => close());
  scrollerEl.addEventListener('click', (e) => {
    if (!sheetEl.contains(e.target)) close();
  });

  dialogEl.addEventListener('cancel', (e) => {
    e.preventDefault();
    close({ instant: true });
  });

  searchInput.addEventListener('input', () => renderList());

  dialogEl.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close({ instant: true });
      return;
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setFocusedRow(focusIndex + 1);
      return;
    }
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      setFocusedRow(focusIndex <= 0 ? visibleItems.length - 1 : focusIndex - 1);
      return;
    }
    if (e.key === 'Enter' && visibleItems.length > 0) {
      const ae = document.activeElement;
      if (ae === closeBtn || (ae && (ae.tagName === 'BUTTON' || ae.tagName === 'A') && !ae.classList.contains('switcher__item'))) return;
      e.preventDefault();
      const focusedLink = ae?.classList?.contains('switcher__item')
        ? visibleItems.find((it) => it.el === ae)
        : null;
      const chosen = focusedLink || visibleItems[focusIndex >= 0 ? focusIndex : 0];
      if (chosen) selectApplet(chosen.applet.id);
    }
  });

  triggerBtn?.addEventListener('click', () => open({ focusSearch: false, opener: triggerBtn }));

  // Cmd-K / Ctrl-K global shortcut toggles the Applet Switcher.
  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented) return;
    if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'k') {
      if (dialogEl.open) {
        e.preventDefault();
        close({ instant: true });
        return;
      }
      if (document.querySelector('dialog[open]')) return;
      e.preventDefault();
      open({ focusSearch: true, opener: document.activeElement instanceof HTMLElement ? document.activeElement : triggerBtn });
    }
  });

  onSessionChange(() => {
    if (dialogEl.open) renderFooter();
  });

  server?.onChange(() => {
    if (dialogEl.open) {
      renderServerStatus();
      renderList();
    }
  });

  return {
    setApplets(list) {
      applets = Array.isArray(list) ? list : [];
      if (dialogEl.open) renderList();
    },
    setActive(id) {
      activeId = id;
      if (dialogEl.open) renderList();
    },
    setBusy(id, busy, label = 'busy') {
      if (busy) busyMap.set(id, label);
      else busyMap.delete(id);
      if (dialogEl.open) {
        renderServerStatus();
        renderList();
      }
    },
    hasAnyBusy(exceptId = null) {
      for (const id of busyMap.keys()) {
        if (id !== exceptId) return true;
      }
      return false;
    },
    open,
    close,
    element: dialogEl,
  };
}
