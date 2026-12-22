// Reactive model picker <select> backed by ctx.server, plus canonical
// drawerModelProps() derivation so registerDrawer reads engine/thinking/
// sampler facts from one model-row callback instead of six repeated closures.

import { createEl } from '../../js/utils.js';
import { readFact } from '../../js/engine.js';
import { rowThinking } from '../../js/settings.js';

export function drawerModelProps(getRow, { getAdminRow = null } = {}) {
  const row = () => (typeof getRow === 'function' ? (getRow() ?? null) : (getRow ?? null));
  const adminRow = () => (typeof getAdminRow === 'function' ? (getAdminRow() ?? null) : null);
  return {
    caps: () => row()?.capabilities ?? [],
    thinking: () => rowThinking(row()),
    requestFields: () => {
      const src = adminRow() ?? row();
      const raw = src?.engine?.decoding?.request_fields;
      const val = readFact(raw);
      return Array.isArray(val) ? val : null;
    },
    modelDefaults: () => ({ enable_thinking: row()?.thinking_default ?? null }),
    samplerDefaults: () => row()?.sampler_defaults ?? null,
    samplerSources: () => row()?.sampler_sources ?? null,
    provider: () => row()?.provider ?? null,
    hasDrafter: () => {
      const spec = adminRow()?.engine?.speculative ?? row()?.engine?.speculative;
      return Boolean(readFact(spec?.drafter)) && readFact(spec?.in_force) !== false;
    },
  };
}

export function createModelPicker({
  server = null,
  select = null,
  attrs = {},
  filter = null,
  sort = null,
  showLoadedDot = false,
  formatOption = null,
  formatTitle = null,
  emptyLabel = null,
  placeholderOption = null,
  pickInitial = null,
  onChange = null,
  signal = null,
  autoSubscribe = true,
} = {}) {
  const el = select ?? createEl('select', attrs);
  let allRows = [];
  let visibleRows = [];
  let loadedIds = new Set();
  let loadedKnown = false;
  let disposed = false;

  const ac = new AbortController();
  if (signal) {
    if (signal.aborted) {
      disposed = true;
    } else {
      signal.addEventListener('abort', () => dispose(), { once: true, signal: ac.signal });
    }
  }

  function computeRows(list) {
    const base = Array.isArray(list) ? list : [];
    const filtered = typeof filter === 'function' ? base.filter(filter) : [...base];
    if (typeof sort === 'function') filtered.sort(sort);
    return filtered;
  }

  function renderOptions({ preferValue = undefined, allowPickInitial = false } = {}) {
    const prev = preferValue !== undefined ? preferValue : el.value;
    const options = [];
    if (placeholderOption) {
      options.push(createEl('option', { value: placeholderOption.value ?? '' }, [placeholderOption.label ?? '']));
    }
    if (!visibleRows.length && emptyLabel) {
      options.push(createEl('option', { value: '' }, [emptyLabel]));
    } else {
      for (const row of visibleRows) {
        const isLoaded = loadedIds.has(row.id);
        const text = typeof formatOption === 'function'
          ? formatOption(row, { loaded: isLoaded, loadedKnown })
          : (showLoadedDot && loadedKnown ? `${isLoaded ? '●' : '○'} ${row.id}` : row.id);
        const title = typeof formatTitle === 'function'
          ? formatTitle(row, { loaded: isLoaded, loadedKnown })
          : (showLoadedDot && loadedKnown ? `${row.id} — ${isLoaded ? 'loaded' : 'not loaded'}` : undefined);
        options.push(createEl('option', {
          value: row.id,
          ...(title ? { title } : {}),
        }, [text]));
      }
    }
    el.replaceChildren(...options);

    const hasPrev = Boolean(prev) && visibleRows.some((m) => m.id === prev);
    if (hasPrev) {
      el.value = prev;
    } else if (allowPickInitial && typeof pickInitial === 'function' && visibleRows.length) {
      const chosen = pickInitial(visibleRows);
      if (chosen?.id && visibleRows.some((m) => m.id === chosen.id)) {
        el.value = chosen.id;
      } else {
        el.value = visibleRows[0].id;
      }
    } else if (placeholderOption && prev === (placeholderOption.value ?? '')) {
      el.value = placeholderOption.value ?? '';
    } else if (visibleRows.length) {
      // Nothing chosen yet: start on the model already in memory. The first
      // row in the list would swap it out on the first send.
      const resident = visibleRows.find((m) => loadedIds.has(m.id) || server?.loadedIds?.has(m.id));
      el.value = (resident ?? visibleRows[0]).id;
    } else {
      el.value = '';
    }
    return el.value;
  }

  function setModels(list, { preferValue = undefined, allowPickInitial = false } = {}) {
    allRows = Array.isArray(list) ? list : [];
    visibleRows = computeRows(allRows);
    renderOptions({ preferValue, allowPickInitial });
    return visibleRows;
  }

  function setLoadedState(ids, known = true) {
    loadedIds = ids instanceof Set ? new Set(ids) : new Set(ids ?? []);
    loadedKnown = Boolean(known);
    renderOptions();
  }

  function selectedRow() {
    const id = el.value;
    return visibleRows.find((m) => m.id === id) ?? null;
  }

  async function refresh({ force = false, preferValue = undefined, allowPickInitial = false } = {}) {
    if (!server || disposed) return visibleRows;
    const list = await server.getModels({ force, signal: ac.signal });
    if (disposed) return visibleRows;
    return setModels(list, { preferValue, allowPickInitial });
  }

  if (typeof onChange === 'function') {
    el.addEventListener('change', () => onChange(el.value, selectedRow()), { signal: ac.signal });
  }

  if (autoSubscribe && server && typeof server.on === 'function') {
    const offModels = server.on('models', (detail) => {
      if (disposed) return;
      const list = detail?.models ?? detail?.data ?? (typeof server.getCachedModels === 'function' ? server.getCachedModels() : null);
      if (Array.isArray(list)) setModels(list);
    });
    ac.signal.addEventListener('abort', () => offModels?.(), { once: true });
    if (showLoadedDot) {
      const offAdmin = server.on('admin', (detail) => {
        if (disposed) return;
        const rows = detail?.adminModels;
        if (Array.isArray(rows)) {
          setLoadedState(rows.filter((r) => r?.loaded).map((r) => r.id), true);
        }
      });
      ac.signal.addEventListener('abort', () => offAdmin?.(), { once: true });
    }
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    ac.abort();
  }

  return {
    el,
    setModels,
    setLoadedState,
    refresh,
    rerender: (opts) => renderOptions(opts),
    selectedRow,
    rows: () => visibleRows,
    allRows: () => allRows,
    get value() { return el.value; },
    set value(v) { el.value = v ?? ''; },
    dispose,
  };
}
