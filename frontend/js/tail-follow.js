// Shared input-intent scroll tail follower for streaming panes (Chat & Loom).
//
// Centralizes touch/wheel/momentum detachment so a user reading upward or
// swiping horizontally across wide code blocks/tables never fights a streaming
// pinToTail() tick.

const nowMs = () => (typeof performance !== 'undefined' && typeof performance.now === 'function'
  ? performance.now()
  : Date.now());

export function createTailFollower(el, {
  stickSlackPx = 36,
  reengageSlackPx = 24,
  touchDetachPx = 8,
  scrollUpDetachPx = 8,
  momentumGraceMs = 180,
  onDistanceChange = null,
  onSuspend = null,
} = {}) {
  let touchActive = false;
  let touchStartX = null;
  let touchStartY = null;
  let userDetached = false;
  let pinnedTop = null;
  let lastScrollTop = el?.scrollTop ?? 0;
  let lastTouchEndAt = 0;

  if (!el) {
    return {
      following: () => false,
      pin: () => {},
      forceToBottom: () => {},
      clearPin: () => {},
      dispose: () => {},
    };
  }

  const distFromBottom = () => el.scrollHeight - el.scrollTop - el.clientHeight;
  const inMomentum = () => lastTouchEndAt > 0 && (nowMs() - lastTouchEndAt) < momentumGraceMs;

  const onTouchStart = (e) => {
    touchActive = true;
    const t = e.touches?.[0];
    touchStartX = t?.clientX ?? null;
    touchStartY = t?.clientY ?? null;
    lastScrollTop = el.scrollTop;
  };

  const onTouchMove = (e) => {
    const t = e.touches?.[0];
    if (touchStartY == null || touchStartX == null || !t) return;
    const dx = Math.abs(t.clientX - touchStartX);
    const dy = t.clientY - touchStartY;
    // Finger pulling down scrolls content up toward earlier messages; ignore
    // predominantly horizontal swipes inside wide code blocks or tables.
    if (dy > touchDetachPx && Math.abs(dy) >= dx) {
      userDetached = true;
      pinnedTop = null;
    }
  };

  const onTouchEnd = (e) => {
    if (e.touches && e.touches.length > 0) return;
    touchActive = false;
    touchStartX = null;
    touchStartY = null;
    lastTouchEndAt = nowMs();
    const dist = distFromBottom();
    if (userDetached && dist <= reengageSlackPx) {
      userDetached = false;
      pinnedTop = el.scrollTop;
    }
    onDistanceChange?.(dist);
  };

  const onWheel = (e) => {
    if (e.deltaY < 0) {
      userDetached = true;
      pinnedTop = null;
    }
  };

  // Modern WebKit/Chrome already vsync-coalesce scroll events to one per frame;
  // running directly (rather than deferring another frame via rAF) ensures
  // detachment reacts before the next streaming pin() tick can fight upward scroll.
  const onScroll = () => {
    const top = el.scrollTop;
    const dist = el.scrollHeight - top - el.clientHeight;
    const momentum = inMomentum();
    if (!userDetached && (
      (pinnedTop != null && top < pinnedTop - scrollUpDetachPx)
      || (momentum && top < lastScrollTop - 1)
    )) {
      userDetached = true;
      pinnedTop = null;
    } else if (userDetached && !touchActive && !momentum && dist <= reengageSlackPx) {
      userDetached = false;
      pinnedTop = top;
    }
    lastScrollTop = top;
    onDistanceChange?.(dist);
  };

  const passive = { passive: true };
  el.addEventListener('touchstart', onTouchStart, passive);
  el.addEventListener('touchmove', onTouchMove, passive);
  el.addEventListener('touchend', onTouchEnd, passive);
  el.addEventListener('touchcancel', onTouchEnd, passive);
  el.addEventListener('wheel', onWheel, passive);
  el.addEventListener('scroll', onScroll, passive);

  let offSuspend = null;
  if (typeof onSuspend === 'function') {
    offSuspend = onSuspend(() => {
      touchActive = false;
      touchStartX = null;
      touchStartY = null;
      lastTouchEndAt = 0;
    });
  }

  const following = () => {
    if (touchActive || userDetached) return false;
    if (inMomentum() && pinnedTop != null && el.scrollTop < pinnedTop - 1) return false;
    if (pinnedTop != null && Math.abs(el.scrollTop - pinnedTop) < 2) return true;
    return distFromBottom() < stickSlackPx;
  };

  const pin = () => {
    if (touchActive || userDetached || (inMomentum() && pinnedTop != null && el.scrollTop < pinnedTop - 1)) {
      onDistanceChange?.(distFromBottom());
      return;
    }
    el.scrollTop = el.scrollHeight;
    pinnedTop = el.scrollTop;
    lastScrollTop = pinnedTop;
    onDistanceChange?.(0);
  };

  const forceToBottom = () => {
    userDetached = false;
    touchActive = false;
    touchStartX = null;
    touchStartY = null;
    lastTouchEndAt = 0;
    el.scrollTop = el.scrollHeight;
    pinnedTop = el.scrollTop;
    lastScrollTop = pinnedTop;
    onDistanceChange?.(0);
  };

  const clearPin = () => {
    pinnedTop = null;
  };

  const dispose = () => {
    el.removeEventListener('touchstart', onTouchStart);
    el.removeEventListener('touchmove', onTouchMove);
    el.removeEventListener('touchend', onTouchEnd);
    el.removeEventListener('touchcancel', onTouchEnd);
    el.removeEventListener('wheel', onWheel);
    el.removeEventListener('scroll', onScroll);
    if (typeof offSuspend === 'function') offSuspend();
  };

  return { following, pin, forceToBottom, clearPin, dispose };
}
