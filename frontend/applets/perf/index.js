// Perf applet (#/perf): read-only admin view onto /v1/system/metrics and
// /v1/performance/profile/<range>. Deliberately inert -- no polling, no
// websockets, no auto-refresh. Data only moves on mount or an explicit
// click (Refresh button, time-range button).
//
// Invariants:
// - System section containers are built once in setup(); refresh updates
//   text/bar values in place via element refs kept in ctx.state. Per-model
//   rows are diffed by model id (add/remove only when the loaded-model set
//   actually changes) rather than torn down wholesale.
// - The two profile tables (timing breakdown, trends) are the one place a
//   full replaceChildren() is expected -- row counts change with the range.

import { createApplet } from '../../core/applet.js';
import { armedConfirm, causeWords, createEl, debounce, formatBytes, formatTokens } from '../../js/utils.js';
import { api, hasActiveSession, logoutSession } from '../../js/api.js';

const RANGES = ['1h', '6h', '24h', '7d'];
const DEFAULT_RANGE = '1h';
const OBS_LEVELS = ['off', 'minimal', 'standard', 'debug'];
const OBS_STREAMS = ['events', 'metrics'];

export default createApplet({
  async setup(ctx) {
    const s = ctx.state;
    s.modelRows = new Map();
    s.activeRange = DEFAULT_RANGE;
    s.activeStream = 'events';

    buildSkeleton(ctx);
    renderWarnings(ctx);
    ctx.onTeardown(ctx.server.on('warnings', () => renderWarnings(ctx)));
    // No sampler/page settings here -- register so the drawer hides the sampler panel.
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));

    s.refreshBtn.addEventListener('click', async () => {
      if (s.refreshing) return;
      s.refreshing = true;
      s.refreshBtn.disabled = true;
      try {
        await Promise.all([
          loadMetrics(ctx, true),
          loadProfile(ctx, s.activeRange),
          loadStorage(ctx),
          loadObservability(ctx),
        ]);
      } finally {
        s.refreshing = false;
        if (ctx.alive) s.refreshBtn.disabled = false;
      }
    });
    for (const btn of s.rangeButtons) {
      btn.addEventListener('click', () => {
        if (btn.dataset.range === s.activeRange) return;
        loadProfile(ctx, btn.dataset.range);
      });
    }
    for (const btn of s.streamButtons) {
      btn.addEventListener('click', () => {
        if (btn.dataset.stream === s.activeStream) return;
        loadLogs(ctx, btn.dataset.stream);
      });
    }
    s.obsLevelSelect.addEventListener('change', () => updateObsSetting(ctx, {
      observability_level: s.obsLevelSelect.value,
    }));
    s.lastRetentionDays = null;
    s.obsSaveSeq = 0;
    const commitRetention = (raw, opts = {}) => {
      const days = Number.parseInt(raw, 10);
      if (Number.isNaN(days) || days < 0 || days === s.lastRetentionDays) return;
      updateObsSetting(ctx, { observability_retention_days: days }, opts);
    };
    const scheduleRetention = debounce((raw, opts) => commitRetention(raw, opts), 350);
    s.obsRetentionInput.addEventListener('input', () => {
      scheduleRetention(s.obsRetentionInput.value);
    });
    s.obsRetentionInput.addEventListener('change', () => {
      scheduleRetention.flush(s.obsRetentionInput.value);
    });
    ctx.onHide(() => scheduleRetention.flush(s.obsRetentionInput.value, { keepalive: true }));
    ctx.onTeardown(() => scheduleRetention.flush(s.obsRetentionInput.value, { keepalive: true }));

    await Promise.all([
      loadMetrics(ctx, false),
      loadProfile(ctx, DEFAULT_RANGE),
      loadStorage(ctx),
      loadObservability(ctx),
    ]);
  },
});

// ---------------------------------------------------------------------------
// skeleton
// ---------------------------------------------------------------------------

function buildSkeleton(ctx) {
  const s = ctx.state;

  s.errorEl = createEl('div', { class: 'error-note', role: 'alert', hidden: true });
  s.warningsEl = createEl('div', { class: 'perf__warnings', role: 'status', hidden: true });

  s.updatedEl = createEl('span', { class: 'perf__updated small muted' }, ['']);
  s.refreshBtn = createEl('button', { class: 'btn btn--sm' }, ['Refresh']);

  const header = createEl('header', { class: 'perf__header' }, [
    createEl('h1', {}, ['Performance']),
    createEl('div', { class: 'perf__header-actions' }, [s.updatedEl, s.refreshBtn]),
  ]);

  // system --------------------------------------------------------------
  s.ramUsedEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.ramAvailEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.ramTotalEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.cpuEl = createEl('span', { class: 'perf-row__value' }, ['--']);

  const sysRow = (label, valueEl) =>
    createEl('div', { class: 'perf-row' }, [createEl('span', { class: 'muted' }, [label]), valueEl]);

  s.modelsEl = createEl('div', { class: 'perf__models' });

  const systemSection = createEl('section', { class: 'perf__section' }, [
    createEl('h2', { class: 'perf__section-title' }, ['System']),
    createEl('div', { class: 'perf__rows' }, [
      sysRow('RAM used', s.ramUsedEl),
      sysRow('RAM available', s.ramAvailEl),
      sysRow('RAM total', s.ramTotalEl),
      sysRow('CPU', s.cpuEl),
    ]),
    s.modelsEl,
  ]);

  // profile ---------------------------------------------------------------
  s.rangeButtons = RANGES.map((range) => createEl('button', {
    class: `btn btn--sm perf__range-btn${range === DEFAULT_RANGE ? ' perf__range-btn--active' : ''}`,
    dataset: { range },
    'aria-pressed': range === DEFAULT_RANGE ? 'true' : 'false',
  }, [range]));

  s.profileBody = createEl('div', { class: 'perf__profile-body' });

  const profileSection = createEl('section', { class: 'perf__section' }, [
    createEl('div', { class: 'perf__section-head' }, [
      createEl('h2', { class: 'perf__section-title' }, ['Profile']),
      createEl('div', { class: 'perf__range-buttons' }, s.rangeButtons),
    ]),
    s.profileBody,
  ]);

  // observability ---------------------------------------------------------
  s.obsLevelSelect = createEl('select', {
    class: 'input perf__obs-select',
    'aria-label': 'Observability level',
  }, OBS_LEVELS.map((lvl) => createEl('option', { value: lvl }, [lvl])));

  s.obsRetentionInput = createEl('input', {
    class: 'input perf__obs-retention',
    type: 'number',
    min: '0',
    step: '1',
    value: '30',
    'aria-label': 'Observability retention days',
  });

  s.obsStatusEl = createEl('span', { class: 'small muted perf__obs-status', role: 'status' }, ['']);

  s.streamButtons = OBS_STREAMS.map((stream) => createEl('button', {
    class: `btn btn--sm perf__range-btn${stream === 'events' ? ' perf__range-btn--active' : ''}`,
    dataset: { stream },
    'aria-pressed': stream === 'events' ? 'true' : 'false',
  }, [stream]));

  s.obsLogsBody = createEl('div', { class: 'perf__obs-logs' });

  const obsSection = createEl('section', { class: 'perf__section perf__obs' }, [
    createEl('div', { class: 'perf__section-head' }, [
      createEl('h2', { class: 'perf__section-title' }, ['Observability']),
      createEl('div', { class: 'perf__range-buttons' }, s.streamButtons),
    ]),
    createEl('div', { class: 'perf__obs-controls' }, [
      createEl('label', { class: 'perf__obs-field' }, [
        createEl('span', { class: 'muted small' }, ['Level']),
        s.obsLevelSelect,
      ]),
      createEl('label', { class: 'perf__obs-field' }, [
        createEl('span', { class: 'muted small' }, ['Retention (days)']),
        s.obsRetentionInput,
      ]),
      s.obsStatusEl,
    ]),
    s.obsLogsBody,
  ]);

  // access gate -----------------------------------------------------------
  s.accessGateEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.accessSourceEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.accessAdminEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.accessErrorEl = createEl('div', { class: 'error-note', role: 'alert', hidden: true });
  s.logoutBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--sm',
    hidden: !hasActiveSession(),
  }, ['Sign out']);
  s.logoutBtn.addEventListener('click', () => {
    s.logoutBtn.disabled = true;
    logoutSession();
  });

  const accessSection = createEl('section', { class: 'perf__section perf__access' }, [
    createEl('div', { class: 'perf__section-head' }, [
      createEl('h2', { class: 'perf__section-title' }, ['Access gate']),
      s.logoutBtn,
    ]),
    s.accessErrorEl,
    createEl('div', { class: 'perf__rows' }, [
      sysRow('Gate', s.accessGateEl),
      sysRow('Key source', s.accessSourceEl),
      sysRow('Admin token', s.accessAdminEl),
    ]),
    createEl('div', { class: 'muted small perf__access-note' }, [
      'Read-only: the API key comes from HEYLOOK_API_KEY or a mode-600 ~/.heylook/api_key file and is never stored in heylook.toml or returned by the API.',
    ]),
  ]);

  // storage ---------------------------------------------------------------
  s.storageTotalEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageDbEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageVoicesEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageSnapshotsEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageLogsEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageResearchEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageResearchRow = sysRow('Research artifacts', s.storageResearchEl);
  s.storageResearchRow.hidden = true;
  s.storageLoomEl = createEl('span', { class: 'perf-row__value' }, ['--']);
  s.storageLoomRow = sysRow('Loom weaves', s.storageLoomEl);
  s.storageLoomRow.hidden = true;
  s.storageStatusEl = createEl('div', { class: 'small muted perf__storage-status', role: 'status' }, ['']);

  s.storageDryRunBtn = createEl('button', { type: 'button', class: 'btn btn--sm' }, ['Dry-run prune']);
  s.storageDryRunBtn.addEventListener('click', () => runStoragePrune(ctx, true));
  s.storagePruneBtn = armedConfirm(
    createEl('button', { type: 'button', class: 'btn btn--sm btn--ghost' }, ['Prune stale']),
    () => runStoragePrune(ctx, false),
  );

  const storageSection = createEl('section', { class: 'perf__section perf__storage' }, [
    createEl('div', { class: 'perf__section-head' }, [
      createEl('h2', { class: 'perf__section-title' }, ['Storage']),
      createEl('div', { class: 'perf__range-buttons' }, [s.storageDryRunBtn, s.storagePruneBtn]),
    ]),
    createEl('div', { class: 'perf__rows' }, [
      sysRow('Total managed', s.storageTotalEl),
      sysRow('Database', s.storageDbEl),
      sysRow('Voices', s.storageVoicesEl),
      sysRow('Prefix snapshots', s.storageSnapshotsEl),
      sysRow('Logs', s.storageLogsEl),
      s.storageLoomRow,
      s.storageResearchRow,
    ]),
    s.storageStatusEl,
  ]);

  ctx.el.append(createEl('div', { class: 'perf page-scroll' }, [
    s.errorEl,
    s.warningsEl,
    header,
    systemSection,
    profileSection,
    storageSection,
    accessSection,
    obsSection,
  ]));
}

function setError(ctx, text) {
  ctx.state.errorEl.textContent = text;
  ctx.state.errorEl.hidden = !text;
}

function renderWarnings(ctx) {
  const el = ctx.state.warningsEl;
  if (!el) return;
  const list = ctx.server.warnings;
  if (!list.length) {
    el.replaceChildren();
    el.hidden = true;
    return;
  }
  el.replaceChildren(...list.map((w) => createEl('div', { class: 'error-note' }, [w.message])));
  el.hidden = false;
}

// ---------------------------------------------------------------------------
// system metrics
// ---------------------------------------------------------------------------

async function loadMetrics(ctx, force) {
  try {
    const data = await api.systemMetrics(force, { signal: ctx.signal });
    if (!ctx.alive) return;
    setError(ctx, '');
    applyMetrics(ctx, data);
  } catch (err) {
    if (ctx.alive) setError(ctx, `Could not load metrics: ${err.message}`);
  }
}

function applyMetrics(ctx, data) {
  const s = ctx.state;
  const sys = data.system ?? {};
  s.ramUsedEl.textContent = fmtGb(sys.ram_used_gb);
  s.ramAvailEl.textContent = fmtGb(sys.ram_available_gb);
  s.ramTotalEl.textContent = fmtGb(sys.ram_total_gb);
  s.cpuEl.textContent = sys.cpu_percent != null ? `${sys.cpu_percent.toFixed(1)}%` : '--';
  s.updatedEl.textContent = data.timestamp ? `Updated ${formatClock(data.timestamp)}` : '';
  updateModels(ctx, data.models ?? {});
}

function updateModels(ctx, models) {
  const s = ctx.state;
  const ids = Object.keys(models);

  // drop rows for models that are no longer loaded
  for (const [id, row] of s.modelRows) {
    if (!(id in models)) {
      row.root.remove();
      s.modelRows.delete(id);
    }
  }

  if (!ids.length) {
    s.modelsEl.replaceChildren(createEl('div', { class: 'empty-state' }, ['No models loaded right now.']));
    return;
  }

  if (s.modelsEl.querySelector('.empty-state')) s.modelsEl.replaceChildren();

  for (const id of ids) {
    let row = s.modelRows.get(id);
    if (!row) {
      row = buildModelRow(id);
      s.modelRows.set(id, row);
      s.modelsEl.append(row.root);
    }
    applyModelData(row, models[id]);
  }
}

// Not applets/models/index.js's `buildModelRow`: that one builds a management
// row (load, config, residency) from a model object; this builds a metrics row
// from an id.
function buildModelRow(id) {
  const memEl = createEl('span', { class: 'perf-model__mem small muted' }, ['--']);
  const fillEl = createEl('div', { class: 'perf-bar__fill' });
  const ctxEl = createEl('span', {}, ['--']);
  const reqsEl = createEl('span', {}, ['--']);
  const cacheEl = createEl('span', { hidden: true }, ['']);

  const root = createEl('div', { class: 'perf-model' }, [
    createEl('div', { class: 'perf-model__head' }, [
      createEl('span', { class: 'perf-model__id' }, [id]),
      memEl,
    ]),
    createEl('div', { class: 'perf-model__bar-row' }, [
      createEl('div', { class: 'perf-bar' }, [fillEl]),
    ]),
    createEl('div', { class: 'perf-model__meta small muted' }, [ctxEl, reqsEl, cacheEl]),
  ]);

  return { root, memEl, fillEl, ctxEl, reqsEl, cacheEl };
}

export function formatModelCacheOccupancy(m) {
  const parts = [];
  if (m?.prefix_cache_mb != null) {
    const entries = m.prefix_cache_entries != null ? ` (${fmtInt(m.prefix_cache_entries)})` : '';
    parts.push(`prefix ${formatBytes(m.prefix_cache_mb * 1024 * 1024)}${entries}`);
  }
  if (m?.vision_cache_mb != null) {
    const entries = m.vision_cache_entries != null ? ` (${fmtInt(m.vision_cache_entries)})` : '';
    parts.push(`vision ${formatBytes(m.vision_cache_mb * 1024 * 1024)}${entries}`);
  }
  return parts.join(' · ');
}

// Null means unknown (the server says so rather than sending 0): memory it
// could not read, or a context no request has used yet. Shown as "--", never
// as a measured zero. memory_source differs by engine (gguf: its own
// llama-server process; MLX: the whole server's Metal memory), so it rides
// the title.
function applyModelData(row, m) {
  row.memEl.textContent = m.memory_mb != null ? formatBytes(m.memory_mb * 1024 * 1024) : 'memory --';
  row.memEl.title = m.memory_source ?? '';
  const pct = m.context_percent != null ? Math.max(0, Math.min(100, m.context_percent)) : null;
  row.fillEl.style.width = `${pct ?? 0}%`;
  row.ctxEl.textContent = `ctx ${fmtInt(m.context_used)} / ${fmtInt(m.context_capacity)}`
    + (pct != null ? ` (${pct.toFixed(1)}%)` : '');
  row.reqsEl.textContent = `${fmtInt(m.requests_active)} active · ${fmtInt(m.requests_queued)} queued`;
  const cacheText = formatModelCacheOccupancy(m);
  row.cacheEl.textContent = cacheText;
  row.cacheEl.hidden = !cacheText;
}

// ---------------------------------------------------------------------------
// profile
// ---------------------------------------------------------------------------

async function loadProfile(ctx, range) {
  const s = ctx.state;
  s.activeRange = range;
  for (const btn of s.rangeButtons) {
    const on = btn.dataset.range === range;
    btn.classList.toggle('perf__range-btn--active', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  s.profileBody.replaceChildren(createEl('div', { class: 'empty-state' }, ['Loading…']));

  try {
    const data = await api.perfProfile(range, { signal: ctx.signal });
    if (!ctx.alive || s.activeRange !== range) return;
    renderProfile(ctx, data);
  } catch (err) {
    if (!ctx.alive || s.activeRange !== range || err?.name === 'AbortError') return;
    s.profileBody.replaceChildren(createEl('div', { class: 'error-note', role: 'alert' }, [
      `Could not load profiling data: ${err?.message || 'Request failed'}`,
    ]));
  }
}

function renderProfile(ctx, data) {
  const breakdown = data?.timing_breakdown ?? [];
  const hasTiming = breakdown.some((r) => (r.count ?? 0) > 0);
  const bottlenecks = data?.bottlenecks ?? [];
  const trends = data?.trends ?? [];
  const cache = data?.cache ?? [];
  const speculative = data?.speculative ?? [];
  const audio = data?.audio ?? null;
  const hasAudio = Boolean((audio?.stt?.requests ?? 0) > 0 || (audio?.tts?.requests ?? 0) > 0);
  if (!hasTiming && !bottlenecks.length && !trends.length && !cache.length && !speculative.length && !hasAudio) {
    renderProfileEmpty(ctx);
    return;
  }

  const children = [];
  if (hasTiming) {
    children.push(createEl('h3', {}, ['Timing breakdown']));
    children.push(buildTimingTable(breakdown));
  }
  if (bottlenecks.length) {
    children.push(createEl('h3', {}, ['Per-model summary']));
    children.push(buildBottlenecksTable(bottlenecks));
  }
  if (cache.length) {
    children.push(createEl('h3', {}, ['Cache']));
    children.push(buildCacheTable(cache));
  }
  if (speculative.length) {
    children.push(createEl('h3', {}, ['Speculative decoding']));
    children.push(buildSpeculativeTable(speculative));
  }
  if (hasAudio) {
    children.push(createEl('h3', {}, ['Audio']));
    children.push(buildAudioTable(audio));
  }
  if (trends.length) {
    children.push(createEl('h3', {}, ['Recent trends']));
    children.push(buildTrendsTable(trends));
  }
  ctx.state.profileBody.replaceChildren(...children);
}

function renderProfileEmpty(ctx) {
  ctx.state.profileBody.replaceChildren(createEl('div', { class: 'empty-state' },
    ['No profiling data yet — it accumulates in memory while the server handles requests, and resets on restart.']));
}

function buildTimingTable(rows) {
  const body = rows.map((r) => createEl('tr', {}, [
    createEl('td', {}, [r.operation ?? '--']),
    createEl('td', { class: 'perf-table__num' }, [formatMs(r.avg_time_ms)]),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(r.count)]),
    createEl('td', {}, [buildPctCell(r.percentage)]),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Operation']),
        createEl('th', { scope: 'col' }, ['Avg ms']),
        createEl('th', { scope: 'col' }, ['Count']),
        createEl('th', { scope: 'col' }, ['%']),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

function buildPctCell(fraction) {
  const pct = Math.max(0, Math.min(100, (fraction ?? 0) * 100));
  const fill = createEl('div', { class: 'perf-bar__fill' });
  fill.style.width = `${pct}%`;
  return createEl('div', { class: 'perf-table__pct-cell' }, [
    createEl('div', { class: 'perf-bar perf-bar--sm' }, [fill]),
    createEl('span', { class: 'perf-table__pct-text small' }, [`${pct.toFixed(1)}%`]),
  ]);
}

export function formatCacheVision(r) {
  if (!r || !(r.vision_total_images > 0)) return '--';
  const split = [];
  if (r.vision_feature_hits) split.push(`feat ${r.vision_feature_hits}`);
  if (r.vision_prefix_skipped) split.push(`prefix ${r.vision_prefix_skipped}`);
  const suffix = split.length ? ` (${split.join(', ')})` : '';
  return `${r.vision_cached_images ?? 0}/${r.vision_total_images}${suffix}`;
}

function buildBottlenecksTable(rows) {
  const showImages = rows.some((r) => (r.image_requests ?? 0) > 0);
  const showErrors = rows.some((r) => (r.errors ?? 0) > 0);
  const body = rows.map((r) => createEl('tr', {}, [
    createEl('td', {}, [r.model ?? '--']),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(r.request_count)]),
    createEl('td', { class: 'perf-table__num' }, [formatMs(r.avg_total_ms)]),
    createEl('td', { class: 'perf-table__num' }, [r.avg_prompt_tps != null ? r.avg_prompt_tps.toFixed(1) : '--']),
    createEl('td', { class: 'perf-table__num' }, [r.avg_tokens_per_second != null ? r.avg_tokens_per_second.toFixed(1) : '--']),
    ...(showImages ? [createEl('td', { class: 'perf-table__num' }, [fmtInt(r.image_requests)])] : []),
    ...(showErrors ? [createEl('td', { class: 'perf-table__num' }, [fmtInt(r.errors)])] : []),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Model']),
        createEl('th', { scope: 'col' }, ['Reqs']),
        createEl('th', { scope: 'col' }, ['Avg ms']),
        createEl('th', { scope: 'col' }, ['Prefill t/s']),
        createEl('th', { scope: 'col' }, ['Gen t/s']),
        ...(showImages ? [createEl('th', { scope: 'col' }, ['Img reqs'])] : []),
        ...(showErrors ? [createEl('th', { scope: 'col' }, ['Errors'])] : []),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

// Per model over the range (plan W5): how much of its prompts was reused,
// token-weighted, and how many requests had each outcome and cause.
function buildCacheTable(rows) {
  const counts = (bag, label = (k) => k) => Object.entries(bag ?? {})
    .map(([k, n]) => `${label(k)} ${n}`).join(' · ') || '--';
  const showPrefill = rows.some((r) => r.avg_prompt_tps != null);
  const showVision = rows.some((r) => (r.vision_total_images ?? 0) > 0);
  const body = rows.map((r) => createEl('tr', {}, [
    createEl('td', {}, [r.model ?? '--']),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(r.requests)]),
    createEl('td', { class: 'perf-table__num' },
      [`${fmtPct(r.cache_share)} of ${formatTokens(r.prompt_tokens)}`]),
    ...(showPrefill ? [createEl('td', { class: 'perf-table__num' }, [r.avg_prompt_tps != null ? r.avg_prompt_tps.toFixed(1) : '--'])] : []),
    ...(showVision ? [createEl('td', { class: 'perf-table__mono' }, [formatCacheVision(r)])] : []),
    createEl('td', {}, [counts(r.outcomes)]),
    createEl('td', {}, [counts(r.causes, causeWords)]),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Model']),
        createEl('th', { scope: 'col' }, ['Requests']),
        createEl('th', { scope: 'col' }, ['Prompt reused']),
        ...(showPrefill ? [createEl('th', { scope: 'col' }, ['Prefill t/s'])] : []),
        ...(showVision ? [createEl('th', { scope: 'col' }, ['Vision'])] : []),
        createEl('th', { scope: 'col' }, ['Outcomes']),
        createEl('th', { scope: 'col' }, ['Why']),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

function buildSpeculativeTable(rows) {
  const body = rows.map((r) => createEl('tr', {}, [
    createEl('td', {}, [r.model ?? '--']),
    createEl('td', { class: 'perf-table__num' }, [r.block_size != null ? String(r.block_size) : '--']),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(r.rounds)]),
    createEl('td', { class: 'perf-table__num' }, [fmtPct(r.acceptance_rate)]),
    createEl('td', { class: 'perf-table__num' }, [fmtPct(r.draft_share)]),
    createEl('td', { class: 'perf-table__num' }, [r.tokens_per_round != null ? r.tokens_per_round.toFixed(2) : '--']),
    createEl('td', { class: 'perf-table__num' }, [r.avg_rounds_per_second != null ? r.avg_rounds_per_second.toFixed(1) : '--']),
    createEl('td', { class: 'perf-table__num' }, [fmtPct(r.hit_cap_rate)]),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Model']),
        createEl('th', { scope: 'col' }, ['Block']),
        createEl('th', { scope: 'col' }, ['Rounds']),
        createEl('th', { scope: 'col' }, ['Acc']),
        createEl('th', { scope: 'col' }, ['Draft %']),
        createEl('th', { scope: 'col' }, ['Tok/r']),
        createEl('th', { scope: 'col' }, ['R/s']),
        createEl('th', { scope: 'col' }, ['Hit cap']),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

function buildAudioTable(audio) {
  const entries = [
    ['STT', audio?.stt],
    ['TTS', audio?.tts],
  ].filter(([, info]) => (info?.requests ?? 0) > 0);
  const body = entries.map(([kind, info]) => createEl('tr', {}, [
    createEl('td', {}, [kind]),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(info.requests)]),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(info.errors)]),
    createEl('td', { class: 'perf-table__num' }, [formatMs(info.avg_latency_ms)]),
    createEl('td', { class: 'perf-table__num' }, [formatMs(info.avg_ttfa_ms)]),
    createEl('td', { class: 'perf-table__num' }, [info.avg_rtf != null ? info.avg_rtf.toFixed(3) : '--']),
    createEl('td', { class: 'perf-table__num' }, [info.peak_memory_mb != null ? formatBytes(info.peak_memory_mb * 1024 * 1024) : '--']),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Kind']),
        createEl('th', { scope: 'col' }, ['Reqs']),
        createEl('th', { scope: 'col' }, ['Errors']),
        createEl('th', { scope: 'col' }, ['Avg ms']),
        createEl('th', { scope: 'col' }, ['Avg TTFA ms']),
        createEl('th', { scope: 'col' }, ['Avg RTF']),
        createEl('th', { scope: 'col' }, ['Peak mem']),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

// Token-weighted ratios, each shown only when the range reported it: an
// all "--" column is noise. The two draft rates are different quantities
// (accepted out of drafted, GGUF and MLX b1_runner; out of emitted, both engines).
const TREND_RATIOS = [
  ['cache_share', 'Cache'],
  ['draft_acceptance', 'Draft acc'],
  ['draft_share', 'Draft share'],
];

function buildTrendsTable(rows) {
  const last = rows.slice(-8);
  const ratios = TREND_RATIOS.filter(([key]) => last.some((r) => r[key] != null));
  const body = last.map((r) => createEl('tr', {}, [
    createEl('td', { class: 'perf-table__mono' }, [formatHour(r.hour)]),
    createEl('td', { class: 'perf-table__num' }, [formatMs(r.response_time_ms)]),
    createEl('td', { class: 'perf-table__num' }, [r.tokens_per_second != null ? r.tokens_per_second.toFixed(1) : '--']),
    createEl('td', { class: 'perf-table__num' }, [fmtInt(r.requests)]),
    ...ratios.map(([key]) => createEl('td', { class: 'perf-table__num' }, [fmtPct(r[key])])),
  ]));
  return createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Hour']),
        createEl('th', { scope: 'col' }, ['Resp ms']),
        createEl('th', { scope: 'col' }, ['Tok/s']),
        createEl('th', { scope: 'col' }, ['Requests']),
        ...ratios.map(([, label]) => createEl('th', { scope: 'col' }, [label])),
      ])]),
      createEl('tbody', {}, body),
    ]),
  ]);
}

function fmtPct(v) {
  return v != null ? `${(v * 100).toFixed(0)}%` : '--';
}

// ---------------------------------------------------------------------------
// observability config + JSONL log viewer
// ---------------------------------------------------------------------------

async function loadObservability(ctx) {
  const s = ctx.state;
  const errors = [];
  const [cfg, logs] = await Promise.all([
    api.adminGetConfig({ signal: ctx.signal }).catch((err) => { errors.push(`config: ${err.message}`); return null; }),
    api.adminGetLogs(s.activeStream, 25, { signal: ctx.signal }).catch((err) => { errors.push(`logs: ${err.message}`); return null; }),
  ]);
  if (!ctx.alive) return;
  if (cfg?.effective) applyObsConfig(ctx, cfg);
  if (errors.length) {
    s.obsStatusEl.textContent = `Could not load observability (${errors.join('; ')})`;
  } else if (s.obsStatusEl.textContent.startsWith('Could not load observability')) {
    s.obsStatusEl.textContent = '';
  }
  renderObsLogs(ctx, logs);
}

function applyObsConfig(ctx, cfg) {
  const s = ctx.state;
  const eff = cfg.effective ?? {};
  if (eff.observability_level) s.obsLevelSelect.value = eff.observability_level;
  if (eff.observability_retention_days != null) {
    s.obsRetentionInput.value = String(eff.observability_retention_days);
    s.lastRetentionDays = Number.parseInt(eff.observability_retention_days, 10);
  }
  const acc = cfg.access;
  if (acc && typeof acc === 'object') {
    s.accessGateEl.textContent = acc.error
      ? 'Misconfigured (refusing requests)'
      : (acc.enabled ? 'On' : 'Off');
    if (acc.enabled) {
      s.accessSourceEl.textContent = acc.source === 'env'
        ? `env (${acc.source_detail})`
        : `${acc.source_detail} (mode 0600)`;
    } else {
      s.accessSourceEl.textContent = 'unset';
    }
    s.accessAdminEl.textContent = acc.admin_token_enabled
      ? 'Set (X-Heylook-Admin-Token required on admin routes)'
      : 'Unset';
    s.accessErrorEl.textContent = acc.error || '';
    s.accessErrorEl.hidden = !acc.error;
  }
  s.logoutBtn.hidden = !hasActiveSession();
}

async function updateObsSetting(ctx, patch, { keepalive = false } = {}) {
  const s = ctx.state;
  const seq = ++s.obsSaveSeq;
  s.obsStatusEl.textContent = 'Saving…';
  try {
    // Writes stay unaborted so navigating away mid-save does not cancel them (FB-28).
    const cfg = await api.adminSetConfig(patch, { keepalive });
    if (!ctx.alive || seq !== s.obsSaveSeq) return;
    applyObsConfig(ctx, cfg);
    s.obsStatusEl.textContent = 'Saved';
    loadLogs(ctx, s.activeStream);
  } catch (err) {
    if (ctx.alive && seq === s.obsSaveSeq) s.obsStatusEl.textContent = `Save failed: ${err.message}`;
  }
}

async function loadLogs(ctx, stream) {
  const s = ctx.state;
  s.activeStream = stream;
  for (const btn of s.streamButtons) {
    const on = btn.dataset.stream === stream;
    btn.classList.toggle('perf__range-btn--active', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  try {
    const data = await api.adminGetLogs(stream, 25, { signal: ctx.signal });
    if (!ctx.alive || s.activeStream !== stream) return;
    renderObsLogs(ctx, data);
  } catch (err) {
    if (!ctx.alive || s.activeStream !== stream || err?.name === 'AbortError') return;
    s.obsStatusEl.textContent = `Could not load ${stream} logs: ${err?.message || 'Request failed'}`;
    s.obsLogsBody.replaceChildren(createEl('div', { class: 'error-note', role: 'alert' }, [
      `Could not load ${stream} records: ${err?.message || 'Request failed'}`,
    ]));
  }
}

export function summarizeRecord(rec) {
  const parts = [];
  if (rec.model_id || rec.model) parts.push(rec.model_id ?? rec.model);
  if (rec.endpoint) parts.push(rec.endpoint);
  if (rec.status_code != null) parts.push(`HTTP ${rec.status_code}`);
  if (rec.tokens_per_second != null && Number(rec.tokens_per_second) > 0) {
    parts.push(`${Number(rec.tokens_per_second).toFixed(1)} tok/s`);
  }
  if (rec.prompt_tps != null && Number(rec.prompt_tps) > 0) {
    parts.push(`prefill ${Math.round(Number(rec.prompt_tps))} t/s`);
  }
  if (rec.total_ms != null) parts.push(`${Number(rec.total_ms).toFixed(0)} ms`);
  if (rec.cache_outcome) {
    const tokens = rec.cache_prompt_tokens > 0
      ? ` ${formatTokens(rec.cache_cached_tokens ?? 0)}/${formatTokens(rec.cache_prompt_tokens)}`
      : '';
    const why = rec.cache_cause ? ` (${causeWords(rec.cache_cause)})` : '';
    parts.push(`cache ${rec.cache_outcome}${tokens}${why}`);
  }
  if (rec.vision_total_images > 0) {
    parts.push(`v-hit ${rec.vision_cached_images ?? 0}/${rec.vision_total_images}`);
  }
  if (rec.spec_drafted > 0 || rec.spec_rounds > 0) {
    const r = rec.spec_rounds > 0 ? ` (${rec.spec_rounds}r)` : '';
    parts.push(`draft ${rec.spec_accepted ?? 0}/${rec.spec_drafted ?? 0}${r}`);
  }
  if (rec.system_ram_used_gb != null) parts.push(`RAM ${Number(rec.system_ram_used_gb).toFixed(1)} GB`);
  if (rec.error_type || rec.error) parts.push(rec.error_type ?? rec.error);
  return parts.join(' · ') || JSON.stringify(rec);
}

function renderObsLogs(ctx, data) {
  const s = ctx.state;
  const records = data?.records ?? [];
  const level = data?.level ?? s.obsLevelSelect.value ?? 'off';
  if (!records.length) {
    const note = level === 'off'
      ? 'Observability is off — choose minimal, standard, or debug above to record structured JSONL telemetry.'
      : `No ${s.activeStream} records written yet.`;
    s.obsLogsBody.replaceChildren(createEl('div', { class: 'empty-state' }, [note]));
    return;
  }
  const rows = records.slice(0, 25).map((r) => createEl('tr', {}, [
    createEl('td', { class: 'perf-table__mono' }, [formatClock(r.ts ?? r.timestamp)]),
    createEl('td', { class: 'perf-table__mono' }, [r.event_type ?? r.type ?? s.activeStream]),
    createEl('td', { class: 'perf-table__mono perf__obs-summary' }, [summarizeRecord(r)]),
  ]));
  s.obsLogsBody.replaceChildren(createEl('div', { class: 'perf-table-wrap' }, [
    createEl('table', { class: 'perf-table' }, [
      createEl('thead', {}, [createEl('tr', {}, [
        createEl('th', { scope: 'col' }, ['Time']),
        createEl('th', { scope: 'col' }, ['Event']),
        createEl('th', { scope: 'col' }, ['Details']),
      ])]),
      createEl('tbody', {}, rows),
    ]),
  ]));
}

// ---------------------------------------------------------------------------
// managed storage (/v1/admin/storage)
// ---------------------------------------------------------------------------

async function loadStorage(ctx) {
  const s = ctx.state;
  try {
    const data = await api.adminGetStorage({ signal: ctx.signal });
    if (!ctx.alive) return;
    if (s.storageStatusEl.textContent.startsWith('Could not load storage inventory:')) {
      s.storageStatusEl.textContent = '';
    }
    renderStorage(ctx, data);
  } catch (err) {
    if (ctx.alive && err.name !== 'AbortError') {
      s.storageStatusEl.textContent = `Could not load storage inventory: ${err.message}`;
    }
  }
}

function renderStorage(ctx, data) {
  const s = ctx.state;
  s.storageTotalEl.textContent = formatBytes(data.total_managed_bytes ?? 0);

  const db = data.database ?? {};
  const tables = db.tables ?? {};
  const walNote = db.wal_bytes ? ` (incl. ${formatBytes(db.wal_bytes)} WAL)` : '';
  s.storageDbEl.textContent = `${formatBytes(db.total_bytes ?? 0)}${walNote} (${tables.conversations ?? 0} convs, ${tables.presets ?? 0} presets, ${tables.voices ?? 0} voices)`;

  const v = data.voices ?? {};
  const owners = Object.entries(v.by_owner_app ?? {})
    .map(([app, info]) => `${app}: ${info.count}`)
    .join(', ');
  const ownerNote = owners ? ` · ${owners}` : '';
  const orphanNote = v.orphan_files ? ` · ${v.orphan_files} orphan` : '';
  s.storageVoicesEl.textContent = `${v.count ?? 0} registered (${formatBytes(v.disk_bytes ?? 0)})${ownerNote}${orphanNote}`;

  const snaps = data.prefix_snapshots ?? {};
  s.storageSnapshotsEl.textContent = `${snaps.fresh_count ?? 0} fresh, ${snaps.stale_count ?? 0} stale (${formatBytes(snaps.bytes ?? 0)})`;

  const logs = data.logs ?? {};
  s.storageLogsEl.textContent = `${logs.observability_level ?? 'off'} · ${logs.files ?? 0} files (${formatBytes(logs.bytes ?? 0)})`;

  const loom = data.loom_weaves ?? null;
  s.storageLoomRow.hidden = !loom;
  if (loom) {
    const count = loom.weave_count ?? 0;
    s.storageLoomEl.textContent = `${count} ${count === 1 ? 'weave' : 'weaves'} (${formatBytes(loom.bytes ?? 0)})`;
  }

  const res = data.research_artifacts ?? {};
  const evals = res.steering_evals ?? { files: 0, bytes: 0 };
  const anat = res.anatomy ?? { files: 0, bytes: 0 };
  const totalResFiles = (evals.files ?? 0) + (anat.files ?? 0);
  s.storageResearchRow.hidden = totalResFiles === 0;
  if (totalResFiles > 0) {
    s.storageResearchEl.textContent = `evals ${evals.files} (${formatBytes(evals.bytes)}), anatomy ${anat.files} (${formatBytes(anat.bytes)})`;
  }
}

async function runStoragePrune(ctx, dryRun) {
  const s = ctx.state;
  s.storageDryRunBtn.disabled = true;
  s.storagePruneBtn.disabled = true;
  s.storageStatusEl.textContent = dryRun ? 'Checking reclaimable files…' : 'Pruning stale caches…';
  try {
    const res = await api.adminPruneStorage({ dry_run: dryRun });
    if (!ctx.alive) return;
    if (dryRun) {
      const n = (res.candidates ?? []).length;
      const bytes = (res.candidates ?? []).reduce((sum, c) => sum + (c.bytes ?? 0), 0);
      s.storageStatusEl.textContent = n === 0
        ? 'Dry-run: nothing stale or orphaned to prune.'
        : `Dry-run: ${n} candidate${n === 1 ? '' : 's'} (${formatBytes(bytes)}) ready to prune.`;
    } else {
      const removed = (res.snapshots_pruned ?? 0) + (res.voice_files_pruned ?? 0);
      const freed = (res.snapshots_bytes ?? 0) + (res.voice_files_bytes ?? 0);
      const wal = res.wal_checkpoint ? ` · WAL checkpoint busy=${res.wal_checkpoint.busy}` : '';
      s.storageStatusEl.textContent = `Pruned ${removed} item${removed === 1 ? '' : 's'} (${formatBytes(freed)})${wal}.`;
      await loadStorage(ctx);
    }
  } catch (err) {
    if (ctx.alive) s.storageStatusEl.textContent = `Prune failed: ${err.message}`;
  } finally {
    if (ctx.alive) {
      s.storageDryRunBtn.disabled = false;
      s.storagePruneBtn.disabled = false;
    }
  }
}

// ---------------------------------------------------------------------------
// formatting
// ---------------------------------------------------------------------------

function fmtGb(v) {
  return v != null ? `${v.toFixed(1)} GB` : '--';
}

function fmtInt(v) {
  return v != null ? v.toLocaleString() : '--';
}

function formatMs(ms) {
  return ms != null ? ms.toFixed(1) : '--';
}

function formatClock(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '--:--:--';
  return d.toLocaleTimeString([], { hour12: false });
}

function formatHour(iso) {
  return typeof iso === 'string' ? iso.replace('T', ' ').slice(0, 16) : '--';
}
