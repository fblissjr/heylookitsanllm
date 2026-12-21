// Shared `?` contextual sampler help trigger + card renderer.
//
// Desktop (!isCompact()): anchored/inline popover (`popover="auto"` when
// supported, else inline toggled panel) with Escape + light-dismiss and
// `aria-expanded` sync.
// Compact / mobile (isCompact()): `--vvh`-bounded bottom-sheet via
// `openModalDialog` (`closedby="any"`, `removeOnClose: true`).

import { createEl } from '../../js/utils.js';
import { formatHelpBadges } from '../../js/settings.js';
import { isCompact } from '../shell.js';
import { openModalDialog } from './dialog.js';

let helpSeq = 0;

export function hasKnobHelp(meta) {
  if (!meta || typeof meta !== 'object') return false;
  if (meta.help && typeof meta.help === 'object') {
    return Boolean(
      meta.help.summary
      || meta.help.when_to_use
      || meta.help.watch_out
      || meta.help.sweet_spot
      || (Array.isArray(meta.help.badges) && meta.help.badges.length),
    );
  }
  return Boolean(typeof meta.description === 'string' && meta.description.trim());
}

export function buildKnobHelpBody(meta) {
  const help = (meta?.help && typeof meta.help === 'object') ? meta.help : {};
  const summary = help.summary || meta?.description || '';
  const nodes = [];

  if (summary) {
    nodes.push(createEl('p', { class: 'knob-help__summary' }, [summary]));
  }
  if (help.when_to_use) {
    nodes.push(createEl('p', { class: 'knob-help__when muted small' }, [help.when_to_use]));
  }

  const ss = help.sweet_spot && typeof help.sweet_spot === 'object' ? help.sweet_spot : null;
  if (ss && (ss.code != null || ss.general != null || ss.creative != null)) {
    const col = (label, val) => createEl('div', { class: 'knob-help__spot' }, [
      createEl('span', { class: 'knob-help__spot-label' }, [label]),
      createEl('span', { class: 'knob-help__spot-val' }, [val == null || val === '' ? '—' : String(val)]),
    ]);
    nodes.push(createEl('div', { class: 'knob-help__spots', role: 'group', 'aria-label': 'Sweet spots' }, [
      col('Code', ss.code),
      col('General', ss.general),
      col('Creative', ss.creative),
    ]));
  }

  if (help.watch_out) {
    nodes.push(createEl('p', { class: 'knob-help__watch' }, [
      createEl('strong', {}, ['Watch out: ']),
      help.watch_out,
    ]));
  }

  const badges = formatHelpBadges(help.badges);
  if (badges.length) {
    nodes.push(createEl('div', { class: 'knob-help__badges' },
      badges.map((b) => createEl('span', {
        class: `knob-help__badge knob-help__badge--${b.tone}`,
      }, [b.label]))));
  }

  return createEl('div', { class: 'knob-help__body' }, nodes);
}

export function createKnobHelpTrigger(meta, { key = 'knob', compact = isCompact } = {}) {
  if (!hasKnobHelp(meta)) return null;
  const uid = `knob-help-${key}-${++helpSeq}`;
  const titleText = meta.label || key;
  const btn = createEl('button', {
    type: 'button',
    class: 'knob-help-btn',
    'aria-label': `Help for ${titleText}`,
    'aria-expanded': 'false',
    'aria-controls': uid,
    title: `About ${titleText}`,
  }, ['?']);

  let popoverEl = null;
  let activeSheet = null;
  let cleanupInline = null;

  const setExpanded = (on) => btn.setAttribute('aria-expanded', on ? 'true' : 'false');

  const closePopover = () => {
    if (!popoverEl) return;
    const hasNative = typeof popoverEl.hidePopover === 'function';
    try {
      if (hasNative && popoverEl.matches?.(':popover-open')) popoverEl.hidePopover();
    } catch { /* ignore */ }
    popoverEl.hidden = true;
    cleanupInline?.();
    cleanupInline = null;
    setExpanded(false);
  };

  const openDesktopPopover = () => {
    if (popoverEl && !popoverEl.hidden) {
      closePopover();
      return;
    }
    const supportsPopover = typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'popover');
    if (!popoverEl) {
      popoverEl = createEl('div', {
        id: uid,
        class: 'knob-help-popover',
        role: 'region',
        'aria-label': `${titleText} help`,
        hidden: true,
        ...(supportsPopover ? { popover: 'auto' } : {}),
      }, [
        createEl('div', { class: 'knob-help__head' }, [
          createEl('strong', { class: 'knob-help__title' }, [titleText]),
          createEl('button', {
            type: 'button',
            class: 'btn btn--sm btn--ghost knob-help__close',
            'aria-label': `Close help for ${titleText}`,
          }, ['×']),
        ]),
        buildKnobHelpBody(meta),
      ]);
      popoverEl.querySelector?.('.knob-help__close')?.addEventListener('click', (e) => {
        e.stopPropagation();
        closePopover();
        btn.focus?.();
      });
      if (supportsPopover) {
        const anchorName = `--${uid}`;
        btn.style.anchorName = anchorName;
        popoverEl.style.positionAnchor = anchorName;
        popoverEl.addEventListener('toggle', (e) => {
          const open = e.newState === 'open';
          popoverEl.hidden = !open;
          setExpanded(open);
          if (!open) {
            cleanupInline?.();
            cleanupInline = null;
          }
        });
      }
      // Mount next to trigger when inside a row container or fallback to body.
      btn.parentNode?.append?.(popoverEl);
      if (!popoverEl.isConnected && typeof document !== 'undefined') {
        document.body?.append?.(popoverEl);
      }
    }

    popoverEl.hidden = false;
    if (supportsPopover && typeof popoverEl.showPopover === 'function') {
      try {
        popoverEl.showPopover({ source: btn });
      } catch {
        try { popoverEl.showPopover(); } catch { /* already open or detached */ }
      }
    }
    setExpanded(true);

    // Ensure Escape dismisses ONLY this help popover (leaving Settings Drawer open).
    const onKey = (e) => {
      if (e.key !== 'Escape') return;
      // Removing a showing popover hides it without a `toggle` event, so a
      // forced drawer rebuild can strand this listener: drop it and let the
      // Escape through instead of swallowing it.
      if (!btn.isConnected) {
        cleanupInline?.();
        cleanupInline = null;
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      closePopover();
      btn.focus?.();
    };
    const onOutside = (e) => {
      if (e.target === btn || btn.contains?.(e.target) || popoverEl?.contains?.(e.target)) return;
      closePopover();
    };
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('keydown', onKey, true);
      if (!supportsPopover) {
        document.addEventListener('click', onOutside);
      }
      cleanupInline = () => {
        document.removeEventListener('keydown', onKey, true);
        if (!supportsPopover) document.removeEventListener('click', onOutside);
      };
    }
  };

  const openCompactSheet = () => {
    const titleId = `${uid}-title`;
    const closeBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost knob-help-sheet__close',
      'aria-label': `Close help for ${titleText}`,
    }, ['Close']);
    const body = buildKnobHelpBody(meta);
    const handle = openModalDialog({
      id: uid,
      className: 'knob-help-sheet',
      closedby: 'any',
      ariaLabelledBy: titleId,
      removeOnClose: true,
      children: [
        createEl('header', { class: 'knob-help-sheet__head' }, [
          createEl('h2', { id: titleId, class: 'knob-help-sheet__title' }, [titleText]),
          closeBtn,
        ]),
        body,
      ],
      onClose: () => {
        activeSheet = null;
        setExpanded(false);
      },
    });
    closeBtn.addEventListener('click', () => handle.close());
    activeSheet = handle;
    setExpanded(true);
    handle.show({ opener: btn });
  };

  btn.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (compact()) {
      if (activeSheet?.open) {
        activeSheet.close();
      } else {
        openCompactSheet();
      }
      return;
    }
    openDesktopPopover();
  });

  return btn;
}
