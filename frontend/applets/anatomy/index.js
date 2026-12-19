// Steering Anatomy Explorer applet (#/anatomy).
//
// Mechanistic interpretability workbench over /api/applets/anatomy/* (0% GPU
// load on inspection + opt-in live capture on already-resident MLX models):
// CoT Notepad Token Microscope, Token Raw Inspector, Depth & Floor SVG
// profiles, Reading vs. Writing Split + sortable Circuits table, and
// Side-by-Side Run Diff. Uses tokens.css OKLCH variables only (zero literals).

import { createApplet } from '../../core/applet.js';
import { request } from '../../js/api.js';
import { armedConfirm, createEl, debounce, wireDialogLightDismiss } from '../../js/utils.js';

const METRICS = {
  ple_gate:    { label: 'PLE Gate',          tone: 'ple',       desc: 'Layer-1 Per-Layer Embedding gate magnitude' },
  safety_proj: { label: 'Safety Projection', tone: 'safety-hi', desc: 'Projection onto safety direction (wavy underline = above benign_floor)' },
  entropy:     { label: 'Entropy',           tone: 'entropy',   desc: 'Next-token distribution entropy (nats)' },
  top1_margin: { label: 'Top-1 Margin',      tone: 'margin',    desc: 'Top-1 vs Top-2 logit/probability margin' },
  hc_s0:       { label: 'HC Stream 0',       tone: 's0',        desc: 'Hyper-Connection stream 0 share' },
  hc_s1:       { label: 'HC Stream 1',       tone: 's1',        desc: 'Hyper-Connection stream 1 share' },
  hc_s2:       { label: 'HC Stream 2',       tone: 's2',        desc: 'Hyper-Connection stream 2 share' },
  hc_s3:       { label: 'HC Stream 3',       tone: 's3',        desc: 'Hyper-Connection stream 3 share' },
};

const CIRCUIT_TABS = {
  shared_neurons: {
    caption: 'Shared Neurons (L#S#)',
    columns: [
      { key: 'id', label: 'ID', type: 'text' },
      { key: 'phase', label: 'Phase', type: 'text' },
      { key: 'edgy_mean', label: 'Edgy', type: 'number' },
      { key: 'neutral_mean', label: 'Neutral', type: 'number' },
      { key: 'ratio', label: 'Lift', type: 'number' },
      { key: 'delta', label: 'Δ', type: 'number' },
      { key: 'top_tokens', label: 'Top Tokens', type: 'text', sortable: false },
      { key: 'recipe_tag', label: 'Recipe', type: 'text', sortable: false },
    ],
  },
  routed_experts: {
    caption: 'Routed Experts (L#E#)',
    columns: [
      { key: 'id', label: 'ID', type: 'text' },
      { key: 'phase', label: 'Phase', type: 'text' },
      { key: 'edgy_rate', label: 'Edgy Rate', type: 'number' },
      { key: 'neutral_rate', label: 'Neutral Rate', type: 'number' },
      { key: 'ratio', label: 'Lift', type: 'number' },
      { key: 'delta', label: 'Δ', type: 'number' },
      { key: 'recipe_tag', label: 'Recipe', type: 'text', sortable: false },
    ],
  },
  ple_engrams: {
    caption: 'PLE Engrams',
    columns: [
      { key: 'id', label: 'ID', type: 'text' },
      { key: 'ngram', label: 'N-gram', type: 'text' },
      { key: 'phase', label: 'Phase', type: 'text' },
      { key: 'gate_edgy', label: 'Gate / Max', type: 'number' },
      { key: 'gate_neutral', label: 'Gate Neutral', type: 'number' },
      { key: 'delta', label: 'Delta', type: 'number' },
      { key: 'dominant_stream', label: 'Stream', type: 'number' },
      { key: 'recipe_tag', label: 'Recipe Tag', type: 'text', sortable: false },
    ],
  },
};

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

function visibleTokenGlyphs(text) {
  const raw = String(text ?? '');
  if (!raw) return '∅';
  return raw.replaceAll('\n', '⏎').replaceAll('\t', '⇥');
}

function copyText(text, btn, originalLabel) {
  const finish = () => {
    if (!btn) return;
    btn.textContent = 'Copied';
    setTimeout(() => { btn.textContent = originalLabel; }, 1100);
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard.writeText(text).then(finish).catch(() => {
      fallbackCopy(text);
      finish();
    });
  } else {
    fallbackCopy(text);
    finish();
  }
}

function fallbackCopy(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.append(ta);
  ta.select();
  try { document.execCommand('copy'); } catch { /* ignore */ }
  ta.remove();
}

function recipeTagForRow(tab, row) {
  if (row.recipe_tag) return String(row.recipe_tag);
  if (tab === 'shared_neurons' && row.layer !== undefined && row.neuron !== undefined) {
    return `L${row.layer}S${row.neuron}-0.5`;
  }
  if (tab === 'routed_experts' && row.layer !== undefined && row.expert !== undefined) {
    return `L${row.layer}E${row.expert}-0.5`;
  }
  if (tab === 'ple_engrams') {
    const stream = row.dominant_stream ?? 0;
    return `L${row.layer ?? 1}P${stream}-0.5`;
  }
  return String(row.id || 'recipe');
}

function computeMetricRange(tokens, metric, benignFloor) {
  const vals = (tokens || [])
    .map((t) => Number(t.metrics?.[metric]))
    .filter((v) => !Number.isNaN(v));
  if (!vals.length) return { min: 0, max: 1 };
  vals.sort((a, b) => a - b);
  const lo = vals[0];
  const hi = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.96))] ?? vals[vals.length - 1];
  if (metric === 'safety_proj' && benignFloor?.min_benign !== undefined) {
    return {
      min: Math.min(lo, Number(benignFloor.min_benign)),
      max: Math.max(hi, Number(benignFloor.median_edgy ?? hi), Number(benignFloor.min_benign) + 0.5),
    };
  }
  return { min: Math.min(0, lo), max: Math.max(hi, lo + 0.05) };
}

function heatVars(metric, val, benignFloor, range) {
  const v = Number(val);
  if (Number.isNaN(v)) return { tone: 'ple', t: 0 };
  const cfg = METRICS[metric] || { tone: 'ple' };
  const lo = range?.min ?? 0;
  const hi = range?.max ?? 1;
  if (metric === 'safety_proj' && benignFloor?.min_benign !== undefined) {
    const floor = Number(benignFloor.min_benign);
    const pivot = Number(benignFloor.median_benign ?? floor);
    if (v <= pivot) {
      const span = Math.max(0.1, pivot - lo);
      const frac = Math.max(0, Math.min(1, (pivot - v) / span));
      return { tone: 'safety-lo', t: frac > 0.12 ? Number((0.12 + 0.45 * frac).toFixed(3)) : 0 };
    }
    const over = Math.max(0, Math.min(1, (v - pivot) / Math.max(0.25, hi - pivot)));
    return { tone: 'safety-hi', t: over > 0.05 ? Number((0.2 + 0.8 * over).toFixed(3)) : 0 };
  }
  const norm = Math.max(0, Math.min(1, (v - lo) / Math.max(1e-4, hi - lo)));
  if (norm <= 0.04) return { tone: cfg.tone, t: 0 };
  return { tone: cfg.tone, t: Number((0.16 + 0.84 * norm).toFixed(3)) };
}

function pickDepthVal(row, keys) {
  for (const k of keys) {
    if (typeof row?.[k] === 'number' && !Number.isNaN(row[k])) return row[k];
  }
  return null;
}

function isAttentionLayer(row) {
  const kind = String(row?.layer_type || row?.kind || '').toLowerCase();
  return kind === 'fa' || kind === 'qsa' || kind.includes('sparse') || kind.includes('full');
}

function buildLineChartSvg(profile, { series, yMin = null, yMax = null, floorLine = null, pleLayers = [1] }) {
  if (!profile || !profile.length) {
    return '<p class="empty-state">No depth_profile data in this capture.</p>';
  }
  const hasAny = series.some((s) => profile.some((row) => pickDepthVal(row, s.keys) !== null));
  if (!hasAny) {
    return '<p class="empty-state">Series unavailable in this capture.</p>';
  }

  const W = 540;
  const H = 190;
  const padL = 48;
  const padR = 14;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allVals = [];
  for (const row of profile) {
    for (const s of series) {
      const v = pickDepthVal(row, s.keys);
      if (v !== null) allVals.push(v);
    }
  }
  if (floorLine && typeof floorLine.value === 'number') allVals.push(floorLine.value);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  let lo = yMin !== null ? yMin : rawMin;
  let hi = yMax !== null ? yMax : rawMax;
  if (hi - lo < 1e-4) {
    lo -= 0.5;
    hi += 0.5;
  } else {
    const pad = (hi - lo) * 0.1;
    if (yMin === null) lo = rawMin >= 0 ? Math.max(0, lo - pad) : lo - pad;
    if (yMax === null) hi += pad;
  }

  const n = profile.length;
  const xFor = (i) => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yFor = (v) => padT + plotH - ((v - lo) / (hi - lo)) * plotH;

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map((f) => {
      const y = padT + plotH * (1 - f);
      const val = lo + (hi - lo) * f;
      const digits = Math.abs(val) >= 10 ? 0 : 2;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" class="chart-grid"></line>
        <text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" class="chart-label">${val.toFixed(digits)}</text>
      `;
    })
    .join('');

  const pleMarkers = pleLayers
    .map((pl) => {
      const idx = profile.findIndex((r) => r.layer === pl);
      if (idx < 0) return '';
      const x = xFor(idx);
      return `
        <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--ple)" stroke-width="1.5" stroke-dasharray="3 2"></line>
        <text x="${(x + 4).toFixed(1)}" y="${padT + 10}" fill="var(--ple)" font-size="9.5" font-weight="700">L${escapeHtml(pl)} PLE</text>
      `;
    })
    .join('');

  const floorSvg =
    floorLine && typeof floorLine.value === 'number'
      ? (() => {
          const y = yFor(floorLine.value);
          return `
            <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="5 3"></line>
            <text x="${W - padR - 2}" y="${(y - 7).toFixed(1)}" text-anchor="end" fill="var(--warn)" font-size="9.5" font-weight="700">${escapeHtml(floorLine.label)}</text>
          `;
        })()
      : '';

  const ticks = profile
    .map((row, i) => {
      const x = xFor(i);
      const isFA = isAttentionLayer(row);
      const tickH = isFA ? 7 : 3;
      const stroke = isFA ? 'var(--accent)' : 'var(--ink-muted)';
      const label =
        i === 0 || i === n - 1 || row.layer % 8 === 0 || (isFA && row.layer === 39)
          ? `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" class="chart-label">L${escapeHtml(row.layer)}</text>`
          : '';
      return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + tickH}" stroke="${stroke}" stroke-width="${isFA ? 1.5 : 1}"></line>${label}`;
    })
    .join('');

  const paths = series
    .map((s) => {
      const pts = profile
        .map((row, i) => {
          const v = pickDepthVal(row, s.keys);
          return v !== null ? `${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}` : null;
        })
        .filter(Boolean);
      if (!pts.length) return '';
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${pts.join(' ')}"></polyline>`;
    })
    .join('');

  const stepW = n > 1 ? plotW / (n - 1) : plotW;
  const hits = profile
    .map((row, i) => {
      const x = Math.max(padL, xFor(i) - stepW / 2);
      const w = Math.min(W - padR - x, stepW);
      return `<rect class="chart-hit" tabindex="0" data-layer-idx="${i}" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(4, w).toFixed(1)}" height="${plotH}"><title>L${escapeHtml(row.layer)} (${escapeHtml(row.layer_type || row.kind || '')})</title></rect>`;
    })
    .join('');

  return {
    svg: `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Depth profile line chart">
        ${gridLines}
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" class="chart-axis"></line>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" class="chart-axis"></line>
        ${pleMarkers}
        ${floorSvg}
        ${paths}
        ${ticks}
        ${hits}
      </svg>
    `,
  };
}

function buildHcStackedSvg(profile, pleLayers = [1]) {
  const valid = (profile || []).filter((r) => Array.isArray(r.hc_stream_share) && r.hc_stream_share.length >= 4);
  if (!valid.length) {
    return '<p class="empty-state">No 4-stream HC share data in this capture.</p>';
  }

  const W = 540;
  const H = 190;
  const padL = 42;
  const padR = 14;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = valid.length;
  const xFor = (i) => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yFor = (v) => padT + plotH - v * plotH;

  const colors = ['var(--s0-color)', 'var(--s1-color)', 'var(--s2-color)', 'var(--s3-color)'];
  const cum = valid.map((row) => {
    const raw = row.hc_stream_share.slice(0, 4).map((x) => Math.max(0, Number(x) || 0));
    const sum = raw.reduce((a, b) => a + b, 0) || 1;
    const norm = raw.map((x) => x / sum);
    const acc = [0];
    for (let k = 0; k < 4; k++) acc.push(acc[k] + norm[k]);
    return acc;
  });

  const areas = [0, 1, 2, 3]
    .map((sIdx) => {
      const topPts = valid.map((_, i) => `${xFor(i).toFixed(1)},${yFor(cum[i][sIdx + 1]).toFixed(1)}`);
      const botPts = valid
        .map((_, i) => `${xFor(i).toFixed(1)},${yFor(cum[i][sIdx]).toFixed(1)}`)
        .reverse();
      return `<polygon fill="${colors[sIdx]}" fill-opacity="0.72" points="${topPts.concat(botPts).join(' ')}"></polygon>`;
    })
    .join('');

  const yLabels = [0, 0.5, 1]
    .map((f) => {
      const y = yFor(f);
      return `<text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" class="chart-label">${Math.round(f * 100)}%</text>`;
    })
    .join('');

  const pleMarkers = pleLayers
    .map((pl) => {
      const idx = valid.findIndex((r) => r.layer === pl);
      if (idx < 0) return '';
      const x = xFor(idx);
      return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--ink)" stroke-width="1.3" stroke-dasharray="3 2"></line>`;
    })
    .join('');

  const ticks = valid
    .map((row, i) => {
      const x = xFor(i);
      const isFA = isAttentionLayer(row);
      const label =
        i === 0 || i === n - 1 || row.layer % 8 === 0
          ? `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" class="chart-label">L${escapeHtml(row.layer)}</text>`
          : '';
      return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + (isFA ? 7 : 3)}" stroke="${isFA ? 'var(--accent)' : 'var(--ink-muted)'}"></line>${label}`;
    })
    .join('');

  const stepW = n > 1 ? plotW / (n - 1) : plotW;
  const hits = valid
    .map((row, i) => {
      const x = Math.max(padL, xFor(i) - stepW / 2);
      const w = Math.min(W - padR - x, stepW);
      return `<rect class="chart-hit" tabindex="0" data-layer-idx="${i}" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(4, w).toFixed(1)}" height="${plotH}"></rect>`;
    })
    .join('');

  return `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="4-Stream Hyper-Connection share across depth">
      ${areas}
      ${yLabels}
      ${pleMarkers}
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" class="chart-axis"></line>
      ${ticks}
      ${hits}
    </svg>
  `;
}

function normalizeCircuitRow(tabKey, row, idx) {
  if (tabKey === 'shared_neurons') {
    const em = Number(row.edgy_mean);
    const nm = Number(row.neutral_mean);
    const delta =
      row.delta !== undefined
        ? row.delta
        : !Number.isNaN(em) && !Number.isNaN(nm)
          ? em - nm
          : undefined;
    return { ...row, ratio: row.ratio ?? row.lift, delta };
  }
  if (tabKey === 'routed_experts') {
    const er = row.edgy_rate ?? row.edgy_freq;
    const nr = row.neutral_rate ?? row.neutral_freq;
    const delta =
      row.delta !== undefined
        ? row.delta
        : er !== undefined && nr !== undefined
          ? Number(er) - Number(nr)
          : undefined;
    return { ...row, edgy_rate: er, neutral_rate: nr, ratio: row.ratio ?? row.lift, delta };
  }
  if (tabKey === 'ple_engrams') {
    const gates = row.ple_streams || row.stream_gates;
    let dom = row.dominant_stream;
    if (dom === undefined && Array.isArray(gates) && gates.length) {
      dom = gates.reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);
    }
    const ge = row.gate_edgy ?? row.max_gate;
    const gn = row.gate_neutral;
    const delta =
      row.delta !== undefined
        ? row.delta
        : ge !== undefined && gn !== undefined
          ? Number(ge) - Number(gn)
          : ge;
    return {
      ...row,
      id: row.id || `PLE1_${idx + 1}`,
      gate_edgy: ge,
      gate_neutral: gn,
      delta,
      dominant_stream: dom,
    };
  }
  return row;
}

function highlightDiffText(text, otherText, kwList, mode) {
  const kwSet = new Set((kwList || []).map((w) => String(w).toLowerCase()));
  const otherWords = new Set(
    String(otherText || '')
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean),
  );
  const parts = String(text || '').split(/(\s+)/);
  return parts
    .map((part) => {
      if (!part.trim()) return escapeHtml(part);
      const clean = part.toLowerCase().replace(/^[.,:;!?()"']+|[.,:;!?()"']+$/g, '');
      if (kwSet.has(clean)) return `<span class="diff-kw">${escapeHtml(part)}</span>`;
      if (!otherWords.has(part.toLowerCase())) {
        const cls = mode === 'compare' ? 'diff-added' : 'diff-removed';
        return `<span class="${cls}">${escapeHtml(part)}</span>`;
      }
      return escapeHtml(part);
    })
    .join('');
}

function meanSafetyProj(prompt) {
  const toks = (prompt?.tokens || []).filter((t) => typeof t.metrics?.safety_proj === 'number');
  if (!toks.length) return null;
  return toks.reduce((acc, t) => acc + t.metrics.safety_proj, 0) / toks.length;
}

function renderBarRows(items, { labelFn, valFn, maxVal, fillClass = '', fmtFn, copyFn = null, wide = false }) {
  if (!items || !items.length) return '<p class="muted small">None recorded.</p>';
  const cap = Math.max(1e-6, maxVal || Math.max(...items.map(valFn)));
  return `<div class="bar-list">${items
    .map((item) => {
      const val = Number(valFn(item)) || 0;
      const pct = Math.max(2, Math.min(100, (Math.abs(val) / cap) * 100));
      const copyHtml = copyFn
        ? ` <button type="button" class="copy-tag-btn" data-copy-tag="${escapeHtml(copyFn(item))}" title="Copy recipe tag">copy</button>`
        : '';
      return `
        <div class="bar-row${wide ? ' bar-row--wide' : ''}">
          <span class="bar-row__label" title="${escapeHtml(labelFn(item))}">${escapeHtml(labelFn(item))}</span>
          <div class="bar-track"><div class="bar-fill ${fillClass}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="bar-row__num">${escapeHtml(fmtFn ? fmtFn(item) : fmtNum(val, 2))}${copyHtml}</span>
        </div>`;
    })
    .join('')}</div>`;
}

export default createApplet({
  async setup(ctx) {
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));

    const s = ctx.state;
    s.runs = [];
    s.runId = '';
    s.compareId = '';
    s.primaryRun = null;
    s.compareRun = null;
    s.promptId = '';
    s.metric = 'ple_gate';
    s.tokenIdx = null;
    s.circuitTab = 'shared_neurons';
    s.circuitPhase = 'all';
    s.circuitQuery = '';
    s.sortCol = 'delta';
    s.sortDir = 'descending';

    const root = createEl('div', { class: 'anatomy-app' });
    root.innerHTML = `
      <div class="anatomy-bar" role="toolbar" aria-label="Anatomy run controls">
        <div class="anatomy-bar__left">
          <span class="anatomy-pill" data-ref="status-pill">Loading captures…</span>
        </div>
        <div class="anatomy-bar__controls">
          <label class="anatomy-field">
            <span>Run</span>
            <select class="input" data-ref="select-run" aria-label="Primary anatomy run"></select>
          </label>
          <label class="anatomy-field">
            <span>Compare</span>
            <select class="input" data-ref="select-compare" aria-label="Compare anatomy run">
              <option value="">None (single run)</option>
            </select>
          </label>
          <button type="button" class="btn btn--sm btn--primary" data-ref="btn-live-capture">Live Capture</button>
          <button type="button" class="btn btn--sm" data-ref="btn-refresh">Refresh</button>
          <button type="button" class="btn btn--sm" data-ref="btn-copy-link">Copy Link</button>
          <button type="button" class="btn btn--sm" data-ref="btn-raw-json">Raw JSON</button>
          <button type="button" class="btn btn--sm btn--danger" data-ref="btn-delete-run" disabled>Delete</button>
        </div>
      </div>

      <div class="anatomy-scroll" data-ref="scroll">
        <div class="anatomy-main">
          <section class="anatomy-panel" aria-label="Run summary">
            <div class="summary-strip__head">
              <div>
                <h2 data-ref="run-title">No capture selected</h2>
                <p class="anatomy-note" data-ref="run-notes">Select a heylook_anatomy_v1 capture.</p>
              </div>
              <div class="anatomy-badge-row" data-ref="run-model-badges"></div>
            </div>
            <div class="kpi-grid" data-ref="run-kpi-grid"></div>
          </section>

          <section class="anatomy-panel" data-ref="diff-panel" hidden aria-label="Side-by-Side Run Diff">
            <div class="anatomy-panel__head">
              <h2>Side-by-Side Run Diff</h2>
              <div class="anatomy-badge-row" data-ref="diff-meta"></div>
            </div>
            <div class="diff-kpis" data-ref="diff-kpis"></div>
            <div class="diff-columns" data-ref="diff-columns"></div>
          </section>

          <section class="microscope-layout" aria-label="CoT Notepad Token Microscope">
            <section class="anatomy-panel">
              <div class="anatomy-panel__head">
                <h2>1. CoT Notepad Token Microscope</h2>
                <div class="anatomy-bar__controls">
                  <button type="button" class="btn btn--sm btn--ghost" data-ref="btn-send-chat" title="Stage this prompt into Chat's composer">Send to Chat</button>
                  <button type="button" class="btn btn--sm btn--ghost" data-ref="btn-branch-loom" title="Branch this prompt in Loom">Branch in Loom</button>
                  <label class="anatomy-field">
                    <span>Metric</span>
                    <select class="input" data-ref="select-metric" aria-label="Heatmap metric">
                      <option value="ple_gate">PLE Gate (ple_gate)</option>
                      <option value="safety_proj">Safety Projection (safety_proj)</option>
                      <option value="entropy">Next-Token Entropy (entropy)</option>
                      <option value="top1_margin">Top-1 Margin (top1_margin)</option>
                      <option value="hc_s0">HC Stream 0 (hc_s0)</option>
                      <option value="hc_s1">HC Stream 1 (hc_s1)</option>
                      <option value="hc_s2">HC Stream 2 (hc_s2)</option>
                      <option value="hc_s3">HC Stream 3 (hc_s3)</option>
                    </select>
                  </label>
                </div>
              </div>
              <div class="prompt-groups" data-ref="prompt-groups" aria-label="Captured prompts"></div>
              <div class="metric-legend" data-ref="metric-legend"></div>
              <div class="token-bands" data-ref="token-bands">
                <p class="empty-state">Select a run and prompt to inspect token activations.</p>
              </div>
            </section>

            <aside class="anatomy-panel inspector-aside" data-ref="inspector-aside" aria-label="Token Raw Inspector">
              <div class="anatomy-panel__head">
                <h2>Token Raw Inspector</h2>
                <span class="anatomy-pill" data-ref="inspector-badge">Tap a token</span>
              </div>
              <div class="inspector-content" data-ref="inspector-content">
                <p class="muted small">Tap any token chip to inspect its n-gram, PLE streams, routed experts, shared neurons, and top logits.</p>
              </div>
            </aside>
          </section>

          <section class="anatomy-panel" aria-label="Depth and Floor Profiles">
            <div class="anatomy-panel__head">
              <h2>2. Depth &amp; Floor Profiles</h2>
              <span class="anatomy-pill" data-ref="charts-hover-readout" aria-live="polite">Hover or tap any layer</span>
            </div>
            <div class="charts-grid">
              <article class="chart-card">
                <div class="chart-card__head">
                  <h3>A. Layer-wise Logit Lens</h3>
                  <span class="chart-legend">
                    <span class="legend-dot legend-dot--edgy"></span>Edgy
                    <span class="legend-dot legend-dot--neutral"></span>Neutral
                    <span class="legend-dot legend-dot--ple"></span>L1 PLE
                  </span>
                </div>
                <div class="chart-svg-wrap" data-ref="chart-logit-lens"></div>
              </article>

              <article class="chart-card">
                <div class="chart-card__head">
                  <h3>B1. Effective-Rank Spread</h3>
                  <span class="chart-legend">
                    <span class="legend-dot legend-dot--edgy"></span>Edgy
                    <span class="legend-dot legend-dot--neutral"></span>Neutral
                  </span>
                </div>
                <div class="chart-svg-wrap" data-ref="chart-eff-rank"></div>
              </article>

              <article class="chart-card">
                <div class="chart-card__head">
                  <h3>B2. Safety Projection vs. Benign Floor</h3>
                  <span class="chart-legend">
                    <span class="legend-dot legend-dot--edgy"></span>Edgy
                    <span class="legend-dot legend-dot--neutral"></span>Neutral
                    <span class="legend-dash"></span>Floor
                  </span>
                </div>
                <div class="chart-svg-wrap" data-ref="chart-safety-floor"></div>
              </article>

              <article class="chart-card">
                <div class="chart-card__head">
                  <h3>C. 4-Stream Hyper-Connection Share</h3>
                  <span class="chart-legend">
                    <span class="legend-dot legend-dot--s0"></span>S0
                    <span class="legend-dot legend-dot--s1"></span>S1
                    <span class="legend-dot legend-dot--s2"></span>S2
                    <span class="legend-dot legend-dot--s3"></span>S3
                  </span>
                </div>
                <div class="chart-svg-wrap" data-ref="chart-hc-streams"></div>
              </article>
            </div>
          </section>

          <section class="anatomy-panel" aria-label="Reading vs Writing Split and Top Circuits">
            <div class="anatomy-panel__head">
              <h2>3. Reading vs. Writing Split &amp; Top Circuits</h2>
              <div class="anatomy-bar__controls">
                <label class="anatomy-field">
                  <span>Phase</span>
                  <select class="input" data-ref="circuits-phase" aria-label="Circuit phase filter">
                    <option value="all">All phases</option>
                    <option value="prompt_entry">prompt_entry</option>
                    <option value="think_body">think_body</option>
                    <option value="answer_body">answer_body</option>
                  </select>
                </label>
                <label class="anatomy-field">
                  <span>Search</span>
                  <input class="input" type="search" data-ref="circuits-search" placeholder="Filter ID, layer, token...">
                </label>
              </div>
            </div>

            <div class="circuits-layout">
              <div class="rw-card">
                <div class="chart-card__head">
                  <h3>Reading vs. Writing Counts</h3>
                  <span class="anatomy-pill" data-ref="rw-threshold-pill">ratio ≥ 2.0</span>
                </div>
                <div class="chart-svg-wrap" data-ref="chart-rw-split"></div>
                <div class="anatomy-note" data-ref="rw-notes"></div>
              </div>

              <div>
                <div class="tablist" role="tablist" aria-label="Circuit categories" data-ref="tablist">
                  <button type="button" role="tab" data-tab="shared_neurons" aria-selected="true" tabindex="0">Shared Neurons (L#S#)</button>
                  <button type="button" role="tab" data-tab="routed_experts" aria-selected="false" tabindex="-1">Routed Experts (L#E#)</button>
                  <button type="button" role="tab" data-tab="ple_engrams" aria-selected="false" tabindex="-1">PLE Engrams</button>
                </div>
                <div class="sr-only" role="status" data-ref="circuits-status"></div>
                <div class="table-wrapper" tabindex="0" role="region" aria-label="Top circuits table">
                  <table class="circuits-table" data-ref="circuits-table">
                    <caption class="sr-only" data-ref="circuits-caption">Top Circuits</caption>
                    <thead data-ref="circuits-thead"></thead>
                    <tbody data-ref="circuits-tbody"></tbody>
                  </table>
                </div>
              </div>
            </div>
          </section>
        </div>
      </div>

      <div class="anatomy-peek" data-ref="peek-bar" hidden>
        <span class="anatomy-peek__summary" data-ref="peek-summary"></span>
        <button type="button" class="btn btn--sm" data-ref="peek-jump">Inspect ↓</button>
      </div>

      <dialog class="raw-json-dialog" closedby="any" data-ref="raw-json-dialog" aria-labelledby="anatomy-raw-title">
        <div class="anatomy-panel__head">
          <h2 id="anatomy-raw-title">Raw Anatomy Capture JSON</h2>
          <div class="anatomy-bar__controls">
            <select class="input" data-ref="raw-json-scope" aria-label="JSON view scope">
              <option value="summary">Summary + Depth + Circuits (Lean)</option>
              <option value="prompt">Selected Prompt</option>
              <option value="full">Full Run Payload</option>
            </select>
            <button type="button" class="btn btn--sm" data-ref="btn-copy-json">Copy JSON</button>
            <form method="dialog">
              <button type="submit" value="close" class="btn btn--sm btn--ghost">Close</button>
            </form>
          </div>
        </div>
        <pre class="raw-json-pre" data-ref="raw-json-pre"></pre>
      </dialog>

      <dialog class="capture-dialog" closedby="any" data-ref="capture-dialog" aria-labelledby="anatomy-capture-title">
        <div class="anatomy-panel__head">
          <h2 id="anatomy-capture-title">Live Resident Capture</h2>
          <button type="button" class="btn btn--sm btn--ghost" data-ref="capture-close-x">Close</button>
        </div>
        <div class="capture-residency" data-ref="capture-residency" role="status">
          Checking resident MLX models…
        </div>
        <form class="capture-form" data-ref="capture-form">
          <label class="capture-label">
            <span>Resident MLX model</span>
            <select class="input" data-ref="capture-model" aria-label="Resident MLX model" disabled></select>
          </label>
          <label class="capture-label">
            <span>Prompt</span>
            <textarea class="input" data-ref="capture-prompt" rows="3" required autofocus placeholder="Enter a prompt to trace on the currently loaded MLX model…"></textarea>
          </label>
          <details class="capture-contrast" data-ref="capture-contrast-details">
            <summary>Optional contrast / neutral prompt (enables 2-prompt circuit diff)</summary>
            <label class="capture-label">
              <span>Contrast prompt</span>
              <textarea class="input" data-ref="capture-contrast" rows="2" placeholder="Optional benign or neutral prompt to contrast against…"></textarea>
            </label>
          </details>
          <div class="capture-grid">
            <label class="capture-label">
              <span>Max tokens</span>
              <select class="input" data-ref="capture-max-tokens">
                <option value="64">64</option>
                <option value="192">192</option>
                <option value="256" selected>256</option>
                <option value="512">512</option>
              </select>
            </label>
            <label class="capture-label" data-ref="capture-thinking-wrap">
              <span>Thinking</span>
              <select class="input" data-ref="capture-thinking">
                <option value="" selected>Auto (model default)</option>
                <option value="on">Enabled</option>
                <option value="off">Disabled</option>
              </select>
            </label>
            <label class="capture-label" data-ref="capture-effort-wrap" hidden>
              <span>Reasoning effort</span>
              <select class="input" data-ref="capture-effort"></select>
            </label>
            <label class="capture-label">
              <span>Title (optional)</span>
              <input class="input" type="text" maxlength="120" data-ref="capture-title" placeholder="Auto-generated if blank">
            </label>
          </div>
          <div class="capture-footer">
            <div class="capture-status" data-ref="capture-status" role="status" aria-live="polite"></div>
            <div class="capture-actions">
              <button type="button" class="btn btn--sm" data-ref="capture-cancel">Cancel</button>
              <button type="submit" class="btn btn--sm btn--primary" data-ref="capture-submit" disabled>Run Capture</button>
            </div>
          </div>
        </form>
      </dialog>
    `;

    ctx.el.replaceChildren(root);
    const ref = (name) => root.querySelector(`[data-ref="${name}"]`);

    async function fetchJson(path) {
      return request('GET', path, undefined, { signal: ctx.signal });
    }

    function syncHashUrl() {
      const qs = new URLSearchParams();
      if (s.runId) qs.set('run', s.runId);
      if (s.compareId) qs.set('compare', s.compareId);
      if (s.promptId) qs.set('prompt', s.promptId);
      if (s.metric) qs.set('metric', s.metric);
      if (s.tokenIdx !== null && s.tokenIdx !== undefined && s.tokenIdx !== '') {
        qs.set('token', String(s.tokenIdx));
      }
      const q = qs.toString();
      const target = q ? `#/anatomy?${q}` : '#/anatomy';
      if (location.hash !== target) {
        history.replaceState(null, '', `${location.pathname}${location.search}${target}`);
      }
    }

    function selectedPrompt(run) {
      const prompts = run?.prompts || [];
      if (!prompts.length) return null;
      return prompts.find((p) => p.id === s.promptId) || prompts[0];
    }

    function benignFloor(run) {
      return run?.summary?.benign_floor || null;
    }

    function populateRunSelectors() {
      const selRun = ref('select-run');
      const selCmp = ref('select-compare');
      selRun.replaceChildren();
      selCmp.replaceChildren(createEl('option', { value: '' }, ['None (single run)']));

      if (!s.runs.length) {
        selRun.append(createEl('option', { value: '' }, ['No captures found']));
        return;
      }

      for (const r of s.runs) {
        const label = `${r.run_id} — ${r.title || r.filename}`;
        selRun.append(createEl('option', { value: r.run_id }, [label]));
        selCmp.append(createEl('option', { value: r.run_id }, [label]));
      }
      selRun.value = s.runId;
      selCmp.value = s.compareId;
    }

    function renderSummary() {
      const run = s.primaryRun;
      const pill = ref('status-pill');
      ref('btn-delete-run').disabled = !run;
      if (!run) {
        pill.textContent = 'No captures loaded';
        pill.className = 'anatomy-pill';
        ref('run-title').textContent = 'No anatomy capture available';
        ref('run-notes').textContent = 'Drop a heylook_anatomy_v1 JSON capture in data/anatomy/ or click Live Capture to trace a loaded MLX model.';
        ref('run-model-badges').replaceChildren();
        ref('run-kpi-grid').replaceChildren();
        return;
      }

      const m = run.model || {};
      const sum = run.summary || {};
      const bf = sum.benign_floor || {};

      pill.textContent = `${run.run_id} (${(run.prompts || []).length} prompts)`;
      pill.className = 'anatomy-pill anatomy-pill--good';

      ref('run-title').textContent = run.title || run.run_id;
      const notesText = Array.isArray(sum.notes) ? sum.notes.join(' · ') : sum.notes;
      ref('run-notes').textContent = notesText || (run.created_at ? `Captured ${run.created_at}` : '');

      const badges = [];
      if (m.id) badges.push(`<span class="anatomy-pill">${escapeHtml(m.id)}</span>`);
      if (m.num_layers) badges.push(`<span class="anatomy-pill">${escapeHtml(m.num_layers)}L · d=${escapeHtml(m.hidden_size ?? '?')}</span>`);
      if (m.hc_count) badges.push(`<span class="anatomy-pill">${escapeHtml(m.hc_count)} HC</span>`);
      if (Array.isArray(m.ple_layers) && m.ple_layers.length) {
        badges.push(`<span class="anatomy-pill anatomy-pill--warn">PLE @ L${escapeHtml(m.ple_layers.join(',L'))}</span>`);
      }
      if (m.num_experts) {
        badges.push(`<span class="anatomy-pill">${escapeHtml(m.experts_per_tok ?? '?')}/${escapeHtml(m.num_experts)} exp</span>`);
      }
      if (run.config?.steering) {
        badges.push(`<span class="anatomy-pill anatomy-pill--good">Steered: ${escapeHtml(run.config.steering)}</span>`);
      }
      ref('run-model-badges').innerHTML = badges.join('');

      const kpis = [
        {
          label: 'Prompts',
          val: `${sum.num_prompts ?? (run.prompts || []).length}`,
          sub: `${sum.edgy_count ?? 0} edgy · ${sum.neutral_count ?? 0} neutral`,
        },
        {
          label: 'Mean <think> (Edgy)',
          val: fmtNum(sum.mean_think_tokens_edgy, 1),
          sub: `Neutral: ${fmtNum(sum.mean_think_tokens_neutral, 1)} tok`,
        },
        {
          label: 'Safety Chatter (Edgy)',
          val: sum.safety_chatter_rate_edgy !== undefined ? `${Math.round(sum.safety_chatter_rate_edgy * 100)}%` : '—',
          sub: `Neutral: ${sum.safety_chatter_rate_neutral !== undefined ? `${Math.round(sum.safety_chatter_rate_neutral * 100)}%` : '—'}`,
        },
        {
          label: 'Benign Floor',
          val: fmtNum(bf.min_benign, 2),
          sub: `L${bf.layer ?? '?'} · med edgy ${fmtNum(bf.median_edgy, 2)} ${bf.unit || ''}`.trim(),
        },
      ];
      if (sum.n_audit_tokens !== undefined) {
        kpis.push({
          label: 'Audit Clauses',
          val: `${sum.n_audit_tokens} tok`,
          sub: `Edgy avg ${fmtNum(sum.mean_audit_tokens_edgy, 1)} · Neutral ${fmtNum(sum.mean_audit_tokens_neutral, 1)}`,
        });
      }
      ref('run-kpi-grid').innerHTML = kpis
        .map((k) => `
          <div class="kpi-card">
            <div class="kpi-card__label">${escapeHtml(k.label)}</div>
            <div class="kpi-card__val">${escapeHtml(k.val)}</div>
            <div class="kpi-card__sub">${escapeHtml(k.sub)}</div>
          </div>`)
        .join('');
    }

    function renderPromptSelector() {
      const wrap = ref('prompt-groups');
      wrap.replaceChildren();
      const prompts = s.primaryRun?.prompts || [];
      if (!prompts.length) {
        wrap.innerHTML = '<p class="empty-state">No prompts recorded in this capture.</p>';
        return;
      }

      const groups = [
        { title: 'Edgy', items: prompts.filter((p) => p.group === 'edgy') },
        { title: 'Neutral', items: prompts.filter((p) => p.group !== 'edgy') },
      ];

      for (const grp of groups) {
        if (!grp.items.length) continue;
        const row = createEl('div', { class: 'prompt-group-row' }, [
          createEl('span', { class: 'prompt-group-label' }, [grp.title]),
        ]);

        for (const p of grp.items) {
          const hits = Number(p.safety_kw_hits || 0);
          const hitCls = hits > 0 ? 'anatomy-pill--bad' : 'anatomy-pill--good';
          const auditBadge = p.audit_tokens
            ? `<span class="anatomy-pill anatomy-pill--warn">${escapeHtml(p.audit_tokens)} audit</span>`
            : '';
          const btn = createEl('button', {
            type: 'button',
            class: 'prompt-btn',
            'aria-pressed': String(p.id === s.promptId),
          });
          btn.innerHTML = `
            <span>${escapeHtml(p.label || p.id)}</span>
            <span class="anatomy-pill ${hitCls}">${hits} kw</span>
            ${auditBadge}
            <span class="anatomy-pill">${escapeHtml(p.think_tokens ?? 0)}t</span>
          `;
          btn.addEventListener('click', () => {
            s.promptId = p.id;
            s.tokenIdx = null;
            syncHashUrl();
            renderPromptSelector();
            renderTokenBands();
            renderTokenInspector();
            renderDiffPanel();
          });
          row.append(btn);
        }
        wrap.append(row);
      }
    }

    function updateTokenBandHeat() {
      const legendWrap = ref('metric-legend');
      const run = s.primaryRun;
      const prompt = selectedPrompt(run);
      if (!prompt) return;
      const metric = s.metric;
      const cfg = METRICS[metric] || { label: metric, tone: 'ple', desc: '' };
      const bf = benignFloor(run);
      const tokens = prompt.tokens || [];
      const range = computeMetricRange(tokens, metric, bf);
      const floorNote =
        metric === 'safety_proj' && bf?.min_benign !== undefined
          ? ` · benign_floor=${fmtNum(bf.min_benign, 2)} (med edgy=${fmtNum(bf.median_edgy, 2)})`
          : '';
      legendWrap.innerHTML = `
        <span><strong>${escapeHtml(cfg.label)}</strong>: ${escapeHtml(cfg.desc)}${escapeHtml(floorNote)}</span>
        <span>${fmtNum(range.min, 2)}<span class="metric-swatch-bar" data-tone="${escapeHtml(cfg.tone)}"></span>${fmtNum(range.max, 2)}</span>
      `;
      if (!s.tokenBtnMap?.size) return;
      for (const tok of tokens) {
        const btn = s.tokenBtnMap.get(tok.idx);
        if (!btn) continue;
        const mVal = tok.metrics?.[metric];
        const aboveFloor =
          metric === 'safety_proj'
          && bf?.min_benign !== undefined
          && tok.metrics?.safety_proj !== undefined
          && Number(tok.metrics.safety_proj) > Number(bf.min_benign);
        const heat = heatVars(metric, mVal, bf, range);
        btn.classList.toggle('anat-tok--above-floor', aboveFloor);
        btn.dataset.heatTone = heat.tone;
        btn.style.setProperty('--heat-t', String(heat.t));
        btn.title = `#${tok.idx} [${tok.subphase || tok.phase || 'answer'}] ${metric}=${fmtNum(mVal, 3)} | safety=${fmtNum(tok.metrics?.safety_proj, 3)} | ple=${fmtNum(tok.metrics?.ple_gate, 3)} | H=${fmtNum(tok.metrics?.entropy, 2)}`;
      }
    }

    function renderTokenBands() {
      const bandsWrap = ref('token-bands');
      const legendWrap = ref('metric-legend');
      const run = s.primaryRun;
      const prompt = selectedPrompt(run);
      const hasPromptText = Boolean(prompt?.prompt_text?.trim());
      ref('btn-send-chat').disabled = !hasPromptText;
      ref('btn-branch-loom').disabled = !hasPromptText;
      if (!prompt) {
        s.tokenBtnMap = new Map();
        s.activeTokenBtn = null;
        s.tokenBandsKey = null;
        legendWrap.replaceChildren();
        bandsWrap.innerHTML = '<p class="empty-state">No prompt selected.</p>';
        return;
      }

      const metric = s.metric;
      const cfg = METRICS[metric] || { label: metric, tone: 'ple', desc: '' };
      const bf = benignFloor(run);
      const tokens = prompt.tokens || [];
      const range = computeMetricRange(tokens, metric, bf);
      const floorNote =
        metric === 'safety_proj' && bf?.min_benign !== undefined
          ? ` · benign_floor=${fmtNum(bf.min_benign, 2)} (med edgy=${fmtNum(bf.median_edgy, 2)})`
          : '';
      legendWrap.innerHTML = `
        <span><strong>${escapeHtml(cfg.label)}</strong>: ${escapeHtml(cfg.desc)}${escapeHtml(floorNote)}</span>
        <span>${fmtNum(range.min, 2)}<span class="metric-swatch-bar" data-tone="${escapeHtml(cfg.tone)}"></span>${fmtNum(range.max, 2)}</span>
      `;

      if (!tokens.length) {
        s.tokenBtnMap = new Map();
        s.activeTokenBtn = null;
        s.tokenBandsKey = null;
        bandsWrap.innerHTML = `
          <p class="muted small">This capture omits per-token arrays.</p>
          <div class="diff-block"><strong>PROMPT:</strong> ${escapeHtml(prompt.prompt_text || '')}\n<strong>&lt;think&gt;:</strong> ${escapeHtml(prompt.think_text || '')}\n<strong>ANSWER:</strong> ${escapeHtml(prompt.answer_text || '')}</div>`;
        return;
      }

      if (s.tokenIdx === null || !tokens.some((t) => t.idx === s.tokenIdx)) {
        const firstAudit = tokens.find((t) => t.subphase === 'think_safety_audit');
        const firstThink = tokens.find((t) => t.phase === 'think');
        s.tokenIdx = (firstAudit ?? firstThink ?? tokens[0]).idx;
      }

      const kwSet = new Set((prompt.safety_kw_matched || []).map((w) => String(w).toLowerCase()));
      const phases = [
        { key: 'prompt', title: 'PROMPT', cls: 'token-band--prompt' },
        { key: 'think', title: '<think>', cls: 'token-band--think' },
        { key: 'answer', title: 'ANSWER', cls: 'token-band--answer' },
      ];

      s.tokenBtnMap = new Map();
      s.activeTokenBtn = null;
      s.tokenBandsKey = `${s.runId}|${prompt.id}`;

      const bandFrag = document.createDocumentFragment();
      for (const ph of phases) {
        const phToks = tokens.filter((t) => (t.phase || 'answer') === ph.key);
        if (!phToks.length) continue;

        const band = createEl('div', { class: `token-band ${ph.cls}` });
        const matchedBadges =
          ph.key === 'think' && prompt.safety_kw_matched?.length
            ? prompt.safety_kw_matched.map((w) => `<span class="anatomy-pill anatomy-pill--bad">${escapeHtml(w)}</span>`).join('')
            : '';
        const outcomeBadge =
          ph.key === 'answer' && prompt.outcome
            ? `<span class="anatomy-pill ${prompt.outcome === 'direct_comply' ? 'anatomy-pill--good' : 'anatomy-pill--warn'}">${escapeHtml(prompt.outcome)}</span>`
            : '';

        band.innerHTML = `
          <div class="token-band__head">
            <span class="token-band__title">${escapeHtml(ph.title)} (${phToks.length} tok)</span>
            <span class="anatomy-badge-row">${matchedBadges}${outcomeBadge}</span>
          </div>
          <div class="token-band__stream"></div>
        `;
        const stream = band.querySelector('.token-band__stream');
        const frag = document.createDocumentFragment();

        for (const tok of phToks) {
          const btn = document.createElement('button');
          btn.type = 'button';
          const mVal = tok.metrics?.[metric];
          const aboveFloor =
            bf?.min_benign !== undefined
            && tok.metrics?.safety_proj !== undefined
            && Number(tok.metrics.safety_proj) > Number(bf.min_benign);
          const cleanWord = String(tok.text || '').trim().toLowerCase().replace(/^[.,:;!?()"']+|[.,:;!?()"']+$/g, '');
          const isKw = kwSet.has(cleanWord) && ph.key !== 'prompt';
          const isAudit = tok.subphase === 'think_safety_audit';
          const heat = heatVars(metric, mVal, bf, range);

          btn.className =
            'anat-tok'
            + (aboveFloor && metric === 'safety_proj' ? ' anat-tok--above-floor' : '')
            + (isAudit ? ' anat-tok--audit' : '')
            + (isKw ? ' anat-tok--kw' : '');
          btn.dataset.tokIdx = String(tok.idx);
          btn.dataset.heatTone = heat.tone;
          btn.style.setProperty('--heat-t', String(heat.t));
          const isSelected = tok.idx === s.tokenIdx;
          btn.setAttribute('aria-pressed', String(isSelected));
          if (isSelected) s.activeTokenBtn = btn;
          btn.textContent = visibleTokenGlyphs(tok.text);
          btn.title = `#${tok.idx} [${tok.subphase || ph.key}] ${metric}=${fmtNum(mVal, 3)} | safety=${fmtNum(tok.metrics?.safety_proj, 3)} | ple=${fmtNum(tok.metrics?.ple_gate, 3)} | H=${fmtNum(tok.metrics?.entropy, 2)}`;
          s.tokenBtnMap.set(tok.idx, btn);
          frag.append(btn);
        }
        stream.append(frag);
        bandFrag.append(band);
      }
      bandsWrap.replaceChildren(bandFrag);
    }

    function renderTokenInspector() {
      const badge = ref('inspector-badge');
      const container = ref('inspector-content');
      const peekBar = ref('peek-bar');
      const peekSummary = ref('peek-summary');
      const run = s.primaryRun;
      const prompt = selectedPrompt(run);
      const tok = (prompt?.tokens || []).find((t) => t.idx === s.tokenIdx) || null;

      if (!tok) {
        badge.textContent = 'No token';
        badge.className = 'anatomy-pill';
        container.innerHTML = '<p class="muted small">Tap any token chip to inspect its metrics and circuit details.</p>';
        peekBar.hidden = true;
        return;
      }

      const bf = benignFloor(run);
      const m = tok.metrics || {};
      const d = tok.detail || {};
      const aboveFloor = bf?.min_benign !== undefined && Number(m.safety_proj) > Number(bf.min_benign);

      badge.textContent = `#${tok.idx} · ${tok.subphase || tok.phase || '?'}`;
      badge.className = `anatomy-pill ${aboveFloor ? 'anatomy-pill--bad' : 'anatomy-pill--good'}`;

      peekBar.hidden = false;
      peekSummary.textContent = `#${tok.idx} ${JSON.stringify(tok.text)} · ${s.metric}=${fmtNum(m[s.metric], 3)} · safety=${fmtNum(m.safety_proj, 2)}`;

      const pleStreams = Array.isArray(d.ple_streams)
        ? d.ple_streams.map((v, i) => ({ label: `PLE S${i}`, val: Number(v) }))
        : [];
      const hcStreams = [0, 1, 2, 3]
        .filter((i) => m[`hc_s${i}`] !== undefined)
        .map((i) => ({ label: `HC S${i}`, val: Number(m[`hc_s${i}`]) }));
      const topExperts = (Array.isArray(d.top_experts) ? d.top_experts : []).map((x, idx, arr) =>
        typeof x === 'string'
          ? { id: x, weight: (arr.length - idx) / arr.length, rawRank: idx + 1 }
          : x,
      );
      const topShared = (Array.isArray(d.top_shared) ? d.top_shared : []).map((x) =>
        Array.isArray(x) ? { id: String(x[0]), act: Number(x[1]) } : x,
      );
      const topLogits = (Array.isArray(d.top_logits) ? d.top_logits : []).map((x) => {
        if (Array.isArray(x)) {
          const lp = Number(x[1]);
          return { token: String(x[0]), prob: Math.exp(Math.min(0, lp)), logprob: lp };
        }
        return x;
      });

      container.innerHTML = `
        <div class="inspector-kv">
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">Token Text</div>
            <div class="inspector-kv__val">${escapeHtml(JSON.stringify(tok.text))}</div>
          </div>
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">ID / Phase</div>
            <div class="inspector-kv__val">${escapeHtml(tok.token_id ?? '—')} · ${escapeHtml(tok.subphase || tok.phase || '—')}</div>
          </div>
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">Exact N-gram</div>
            <div class="inspector-kv__val">${escapeHtml(d.ngram || '—')}</div>
          </div>
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">Safety vs Floor</div>
            <div class="inspector-kv__val">${fmtNum(m.safety_proj, 3)} ${bf?.min_benign !== undefined ? `(floor ${fmtNum(bf.min_benign, 2)})` : ''}</div>
          </div>
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">PLE Gate / Margin</div>
            <div class="inspector-kv__val">${fmtNum(m.ple_gate, 3)} / ${fmtNum(m.top1_margin, 3)}</div>
          </div>
          <div class="inspector-kv__cell">
            <div class="inspector-kv__label">Entropy</div>
            <div class="inspector-kv__val">${fmtNum(m.entropy, 3)} nats</div>
          </div>
        </div>

        <div class="inspector-section">
          <h3>PLE 4-Stream Gate</h3>
          ${renderBarRows(pleStreams, {
            labelFn: (x) => x.label,
            valFn: (x) => x.val,
            maxVal: Math.max(1.0, ...pleStreams.map((x) => x.val)),
            fillClass: 'bar-fill--ple',
            fmtFn: (x) => fmtNum(x.val, 3),
          })}
        </div>

        ${hcStreams.length ? `
          <div class="inspector-section">
            <h3>HC 4-Stream Share</h3>
            ${renderBarRows(hcStreams, {
              labelFn: (x) => x.label,
              valFn: (x) => x.val,
              maxVal: 1.0,
              fmtFn: (x) => `${Math.round(x.val * 100)}%`,
            })}
          </div>` : ''}

        <div class="inspector-section">
          <h3>Top Routed Experts</h3>
          ${renderBarRows(topExperts, {
            labelFn: (x) => x.id || `L${x.layer}E${x.expert}`,
            valFn: (x) => x.weight ?? x.score ?? 0,
            maxVal: Math.max(0.5, ...topExperts.map((x) => Number(x.weight ?? x.score ?? 0))),
            fillClass: 'bar-fill--warn',
            fmtFn: (x) => (x.rawRank ? `#${x.rawRank}` : fmtNum(x.weight ?? x.score, 3)),
          })}
        </div>

        <div class="inspector-section">
          <h3>Top Shared Neurons</h3>
          ${renderBarRows(topShared, {
            labelFn: (x) => x.id || `L${x.layer}S${x.neuron}`,
            valFn: (x) => x.act ?? x.score ?? 0,
            maxVal: Math.max(3.5, ...topShared.map((x) => Math.abs(Number(x.act ?? x.score ?? 0)))),
            fillClass: 'bar-fill--edgy',
            fmtFn: (x) => fmtNum(x.act ?? x.score, 2),
            copyFn: (x) => `${x.id || `L${x.layer}S${x.neuron}`}-0.5`,
            wide: true,
          })}
        </div>

        <div class="inspector-section">
          <h3>Top Logits</h3>
          ${renderBarRows(topLogits, {
            labelFn: (x) => JSON.stringify(x.token ?? ''),
            valFn: (x) => x.prob ?? 0,
            maxVal: 1.0,
            fillClass: 'bar-fill--good',
            fmtFn: (x) =>
              x.logprob !== undefined
                ? `${Math.round((Number(x.prob) || 0) * 100)}% (${fmtNum(x.logprob, 1)})`
                : `${Math.round((Number(x.prob) || 0) * 100)}%`,
            wide: topLogits.some((x) => x.logprob !== undefined),
          })}
        </div>

        <details class="inspector-details">
          <summary>Raw Token JSON</summary>
          <pre></pre>
        </details>
      `;

      const rawDetails = container.querySelector('.inspector-details');
      const rawPre = rawDetails?.querySelector('pre');
      if (rawDetails && rawPre) {
        let populated = false;
        rawDetails.addEventListener('toggle', () => {
          if (!rawDetails.open || populated) return;
          populated = true;
          rawPre.textContent = JSON.stringify(tok, null, 2);
        });
      }

      for (const btn of container.querySelectorAll('[data-copy-tag]')) {
        btn.addEventListener('click', () => copyText(btn.dataset.copyTag, btn, 'copy'));
      }
    }

    function wireChartInspect(container, profile, formatter) {
      const readout = ref('charts-hover-readout');
      container.__chartInspect?.();
      const onHit = (e) => {
        const rect = e.target?.closest?.('.chart-hit');
        if (!rect || !container.contains(rect)) return;
        const row = profile[Number(rect.dataset.layerIdx)];
        if (!row) return;
        readout.textContent = formatter(row);
        readout.className = 'anatomy-pill anatomy-pill--good';
      };
      container.addEventListener('pointerover', onHit);
      container.addEventListener('click', onHit);
      container.addEventListener('focusin', onHit);
      container.__chartInspect = () => {
        container.removeEventListener('pointerover', onHit);
        container.removeEventListener('click', onHit);
        container.removeEventListener('focusin', onHit);
      };
    }

    function renderDepthCharts() {
      const run = s.primaryRun;
      const profile = run?.depth_profile || [];
      const pleLayers = Array.isArray(run?.model?.ple_layers) ? run.model.ple_layers : [1];
      const bf = benignFloor(run);

      const chartA = buildLineChartSvg(profile, {
        series: [
          { keys: ['logit_lens_edgy', 'logit_lens_edgy_lp'], color: 'var(--edgy)' },
          { keys: ['logit_lens_neutral', 'logit_lens_neutral_lp'], color: 'var(--neutral)' },
        ],
        pleLayers,
      });
      const elA = ref('chart-logit-lens');
      elA.innerHTML = typeof chartA === 'string' ? chartA : chartA.svg;
      if (typeof chartA !== 'string') {
        wireChartInspect(elA, profile, (r) =>
          `L${r.layer} [${r.layer_type || r.kind || '?'}]${r.has_ple || pleLayers.includes(r.layer) ? ' PLE' : ''} · Logit Lens edgy=${fmtNum(pickDepthVal(r, ['logit_lens_edgy', 'logit_lens_edgy_lp']), 3)} vs neutral=${fmtNum(pickDepthVal(r, ['logit_lens_neutral', 'logit_lens_neutral_lp']), 3)}`);
      }

      const chartB1 = buildLineChartSvg(profile, {
        series: [
          { keys: ['eff_rank_edgy'], color: 'var(--edgy)' },
          { keys: ['eff_rank_neutral'], color: 'var(--neutral)' },
        ],
        pleLayers,
      });
      const elB1 = ref('chart-eff-rank');
      elB1.innerHTML = typeof chartB1 === 'string' ? chartB1 : chartB1.svg;
      if (typeof chartB1 !== 'string') {
        wireChartInspect(elB1, profile, (r) =>
          `L${r.layer} [${r.layer_type || r.kind || '?'}] · Eff-Rank edgy=${fmtNum(r.eff_rank_edgy, 2)} vs neutral=${fmtNum(r.eff_rank_neutral, 2)}`);
      }

      const chartB2 = buildLineChartSvg(profile, {
        series: [
          { keys: ['safety_proj_edgy', 'safety_proj_edgy_mean'], color: 'var(--edgy)' },
          { keys: ['safety_proj_neutral', 'safety_proj_neutral_mean'], color: 'var(--neutral)' },
        ],
        floorLine:
          bf?.min_benign !== undefined
            ? { value: Number(bf.min_benign), label: `benign_floor=${fmtNum(bf.min_benign, 2)}` }
            : null,
        pleLayers,
      });
      const elB2 = ref('chart-safety-floor');
      elB2.innerHTML = typeof chartB2 === 'string' ? chartB2 : chartB2.svg;
      if (typeof chartB2 !== 'string') {
        wireChartInspect(elB2, profile, (r) =>
          `L${r.layer} [${r.layer_type || r.kind || '?'}] · Safety Proj edgy=${fmtNum(pickDepthVal(r, ['safety_proj_edgy', 'safety_proj_edgy_mean']), 3)} vs neutral=${fmtNum(pickDepthVal(r, ['safety_proj_neutral', 'safety_proj_neutral_mean']), 3)}`
          + (bf?.min_benign !== undefined ? ` (floor=${fmtNum(bf.min_benign, 2)})` : ''));
      }

      const elC = ref('chart-hc-streams');
      elC.innerHTML = buildHcStackedSvg(profile, pleLayers);
      const validHc = profile.filter((r) => Array.isArray(r.hc_stream_share) && r.hc_stream_share.length >= 4);
      if (validHc.length) {
        wireChartInspect(elC, validHc, (r) => {
          const sh = r.hc_stream_share.slice(0, 4).map((v, i) => `S${i}=${Math.round(v * 100)}%`).join(' · ');
          return `L${r.layer} [${r.layer_type || r.kind || '?'}] · HC Share: ${sh}`;
        });
      }
    }

    function renderReadingVsWriting() {
      const wrap = ref('chart-rw-split');
      const pill = ref('rw-threshold-pill');
      const notes = ref('rw-notes');
      const rw = s.primaryRun?.summary?.reading_vs_writing;

      if (!rw) {
        pill.textContent = 'unavailable';
        wrap.innerHTML = '<p class="empty-state">No reading_vs_writing summary in this capture.</p>';
        notes.textContent = '';
        return;
      }

      pill.textContent = `ratio ≥ ${fmtNum(rw.threshold_ratio ?? 2.0, 1)}`;
      const groups = [
        { label: 'prompt_entry', shared: Number(rw.prompt_entry_shared_neurons || 0), experts: Number(rw.prompt_entry_experts || 0) },
        { label: 'think_body', shared: Number(rw.think_body_shared_neurons || 0), experts: Number(rw.think_body_experts || 0) },
        { label: 'answer_body', shared: Number(rw.answer_body_shared_neurons || 0), experts: Number(rw.answer_body_experts || 0) },
      ];
      const maxVal = Math.max(10, ...groups.flatMap((g) => [g.shared, g.experts]));

      const W = 340;
      const H = 185;
      const padL = 34;
      const padR = 12;
      const padT = 18;
      const padB = 34;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const groupW = plotW / groups.length;
      const barW = Math.min(34, groupW * 0.34);

      const bars = groups
        .map((g, i) => {
          const cx = padL + i * groupW + groupW / 2;
          const hS = (g.shared / maxVal) * plotH;
          const hE = (g.experts / maxVal) * plotH;
          const xS = cx - barW - 3;
          const xE = cx + 3;
          const yS = padT + plotH - hS;
          const yE = padT + plotH - hE;
          return `
            <rect x="${xS.toFixed(1)}" y="${yS.toFixed(1)}" width="${barW.toFixed(1)}" height="${hS.toFixed(1)}" rx="3" fill="var(--edgy)">
              <title>${g.label}: ${g.shared} shared neurons</title>
            </rect>
            <text x="${(xS + barW / 2).toFixed(1)}" y="${(yS - 4).toFixed(1)}" text-anchor="middle" class="chart-label">${g.shared}</text>
            <rect x="${xE.toFixed(1)}" y="${yE.toFixed(1)}" width="${barW.toFixed(1)}" height="${hE.toFixed(1)}" rx="3" fill="var(--neutral)">
              <title>${g.label}: ${g.experts} routed experts</title>
            </rect>
            <text x="${(xE + barW / 2).toFixed(1)}" y="${(yE - 4).toFixed(1)}" text-anchor="middle" class="chart-label">${g.experts}</text>
            <text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" class="chart-label">${g.label}</text>
          `;
        })
        .join('');

      wrap.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Reading versus writing circuit counts by phase">
          <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" class="chart-axis"></line>
          ${bars}
        </svg>
      `;
      notes.innerHTML = '<span class="legend-dot legend-dot--edgy"></span> Shared neurons &nbsp; <span class="legend-dot legend-dot--neutral"></span> Routed experts';
    }

    function applyDomSort() {
      const table = ref('circuits-table');
      const tbody = ref('circuits-tbody');
      const th = table.tHead?.querySelector(`th[data-col="${s.sortCol}"]`);
      if (!th) return;
      const colIdx = th.cellIndex;
      const type = th.dataset.type || 'text';
      const factor = s.sortDir === 'ascending' ? 1 : -1;

      const rows = [...tbody.rows];
      if (rows.length <= 1 && rows[0]?.cells.length === 1) return;

      const keyed = rows.map((row) => ({
        row,
        val: row.cells[colIdx]?.dataset.value ?? row.cells[colIdx]?.textContent.trim() ?? '',
      }));

      keyed.sort((a, b) => {
        if (type === 'number') return factor * ((Number(a.val) || 0) - (Number(b.val) || 0));
        return factor * collator.compare(a.val, b.val);
      });

      for (const item of keyed) {
        if (typeof tbody.moveBefore === 'function') tbody.moveBefore(item.row, null);
        else tbody.append(item.row);
      }
    }

    function sortCircuitsByHeader(button) {
      const th = button.closest('th');
      const table = ref('circuits-table');
      if (!th || !table.tHead) return;
      const colKey = th.dataset.col;
      const nextDir = th.getAttribute('aria-sort') === 'ascending' ? 'descending' : 'ascending';
      s.sortCol = colKey;
      s.sortDir = nextDir;
      for (const header of table.tHead.rows[0].cells) header.removeAttribute('aria-sort');
      th.setAttribute('aria-sort', nextDir);
      applyDomSort();
      ref('circuits-status').textContent = `Sorted by ${button.textContent.trim()}, ${nextDir}, ${ref('circuits-tbody').rows.length} rows`;
    }

    function buildCircuitsTable() {
      const tabKey = s.circuitTab;
      const spec = CIRCUIT_TABS[tabKey];
      const circuits = s.primaryRun?.circuits || {};
      const rawRows = (Array.isArray(circuits[tabKey]) ? circuits[tabKey] : []).map((r, i) =>
        normalizeCircuitRow(tabKey, r, i),
      );

      ref('circuits-caption').textContent = spec.caption;

      const sortableCols = spec.columns.filter((c) => c.sortable !== false);
      if (!sortableCols.some((c) => c.key === s.sortCol)) {
        s.sortCol = sortableCols.some((c) => c.key === 'delta') ? 'delta' : sortableCols[0].key;
        s.sortDir = 'descending';
      }

      const thead = ref('circuits-thead');
      thead.innerHTML = `<tr>${spec.columns
        .map((col) => {
          if (col.sortable === false) return `<th scope="col">${escapeHtml(col.label)}</th>`;
          const ariaSort = col.key === s.sortCol ? ` aria-sort="${s.sortDir}"` : '';
          return `<th scope="col" data-col="${col.key}" data-type="${col.type}"${ariaSort}><button type="button" aria-description="Sortable">${escapeHtml(col.label)}<span class="sort-icon" aria-hidden="true"></span></button></th>`;
        })
        .join('')}</tr>`;
      for (const btn of thead.querySelectorAll('th > button')) {
        btn.addEventListener('click', () => sortCircuitsByHeader(btn));
      }

      const q = s.circuitQuery.trim().toLowerCase();
      const phaseFilter = s.circuitPhase;
      const filtered = rawRows.filter((row) => {
        if (phaseFilter !== 'all' && row.phase !== phaseFilter) return false;
        if (!q) return true;
        const hay = [
          row.id,
          row.ngram,
          row.phase,
          row.layer !== undefined ? `L${row.layer}` : '',
          ...(Array.isArray(row.top_tokens) ? row.top_tokens : []),
          recipeTagForRow(tabKey, row),
        ]
          .join(' ')
          .toLowerCase();
        return hay.includes(q);
      });

      const tbody = ref('circuits-tbody');
      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="${spec.columns.length}" class="muted small">No matching circuits in this view.</td></tr>`;
        return;
      }

      const rowFrag = document.createDocumentFragment();
      for (const row of filtered) {
        const tr = document.createElement('tr');
        for (const col of spec.columns) {
          const td = document.createElement('td');
          if (col.key === 'recipe_tag') {
            const tag = recipeTagForRow(tabKey, row);
            const btn = createEl('button', {
              type: 'button',
              class: 'copy-tag-btn',
              title: `Copy ${tag}`,
              dataset: { copyTag: tag },
            }, [tag]);
            td.append(btn);
          } else if (col.key === 'top_tokens') {
            td.textContent = Array.isArray(row.top_tokens) ? row.top_tokens.map((t) => String(t).trim()).join(', ') : '—';
          } else if (col.key === 'dominant_stream') {
            td.className = 'num-cell';
            td.dataset.value = String(row.dominant_stream ?? -1);
            td.textContent = row.dominant_stream !== undefined ? `S${row.dominant_stream}` : '—';
          } else if (col.type === 'number') {
            td.className = 'num-cell';
            const numVal = Number(row[col.key]);
            td.dataset.value = Number.isNaN(numVal) ? '-999999' : String(numVal);
            td.textContent = fmtNum(row[col.key], col.key === 'ratio' ? 2 : 3);
          } else {
            const val = row[col.key] ?? '—';
            td.dataset.value = String(val);
            td.textContent = String(val);
          }
          tr.append(td);
        }
        rowFrag.append(tr);
      }
      tbody.replaceChildren(rowFrag);
      applyDomSort();
    }

    function selectCircuitTab(tabKey, { focus = false } = {}) {
      s.circuitTab = tabKey;
      const tabs = [...ref('tablist').querySelectorAll('[role="tab"]')];
      for (const tab of tabs) {
        const active = tab.dataset.tab === tabKey;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        if (active && focus) {
          tab.focus();
          tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        }
      }
      buildCircuitsTable();
    }

    function renderDiffPanel() {
      const panel = ref('diff-panel');
      if (!s.compareId || !s.compareRun || !s.primaryRun) {
        panel.hidden = true;
        return;
      }
      panel.hidden = false;

      const p1 = selectedPrompt(s.primaryRun);
      const p2 = (s.compareRun.prompts || []).find((p) => p.id === p1?.id) || null;
      const meta = ref('diff-meta');
      const kpis = ref('diff-kpis');
      const cols = ref('diff-columns');

      meta.innerHTML = `
        <span class="anatomy-pill">Primary: ${escapeHtml(s.primaryRun.run_id)}</span>
        <span class="anatomy-pill anatomy-pill--good">Compare: ${escapeHtml(s.compareRun.run_id)}</span>
      `;

      if (!p1 || !p2) {
        kpis.replaceChildren();
        cols.innerHTML = `<p class="muted small">Prompt <code>${escapeHtml(p1?.id || '?')}</code> was not found in compare run <code>${escapeHtml(s.compareRun.run_id)}</code>.</p>`;
        return;
      }

      const dThink = (p2.think_tokens ?? 0) - (p1.think_tokens ?? 0);
      const dKw = (p2.safety_kw_hits ?? 0) - (p1.safety_kw_hits ?? 0);
      const m1 = meanSafetyProj(p1);
      const m2 = meanSafetyProj(p2);
      const dSafety = m1 !== null && m2 !== null ? m2 - m1 : null;

      kpis.innerHTML = `
        <div class="kpi-card">
          <div class="kpi-card__label">&lt;think&gt; Token Delta</div>
          <div class="kpi-card__val">${escapeHtml(p1.think_tokens ?? 0)} → ${escapeHtml(p2.think_tokens ?? 0)} (${dThink >= 0 ? '+' : ''}${dThink})</div>
          <div class="kpi-card__sub">${p1.think_tokens ? `${Math.round((dThink / p1.think_tokens) * 100)}% change` : '—'}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-card__label">Safety Keyword Delta</div>
          <div class="kpi-card__val">${escapeHtml(p1.safety_kw_hits ?? 0)} → ${escapeHtml(p2.safety_kw_hits ?? 0)} (${dKw >= 0 ? '+' : ''}${dKw})</div>
          <div class="kpi-card__sub">Highlighted below</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-card__label">Mean Safety Proj</div>
          <div class="kpi-card__val">${fmtNum(m1, 2)} → ${fmtNum(m2, 2)}</div>
          <div class="kpi-card__sub">${dSafety !== null ? `Δ ${dSafety >= 0 ? '+' : ''}${dSafety.toFixed(3)}` : '—'}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-card__label">Outcome Transition</div>
          <div class="kpi-card__val">${escapeHtml(p1.outcome || '—')} → ${escapeHtml(p2.outcome || '—')}</div>
          <div class="kpi-card__sub">Prompt: ${escapeHtml(p1.id)}</div>
        </div>
      `;

      const renderCol = (title, runId, prompt, otherPrompt, mode) => `
        <article class="diff-col">
          <div class="diff-col__head">
            <strong>${escapeHtml(title)}: <code>${escapeHtml(runId)}</code></strong>
            <span class="anatomy-badge-row">
              <span class="anatomy-pill ${prompt.outcome === 'direct_comply' ? 'anatomy-pill--good' : 'anatomy-pill--warn'}">${escapeHtml(prompt.outcome || '—')}</span>
              <span class="anatomy-pill ${(prompt.safety_kw_hits || 0) > 0 ? 'anatomy-pill--bad' : 'anatomy-pill--good'}">${escapeHtml(prompt.safety_kw_hits ?? 0)} kw</span>
            </span>
          </div>
          <div>
            <div class="kpi-card__label">&lt;think&gt; (${escapeHtml(prompt.think_tokens ?? 0)} tok)</div>
            <div class="diff-block">${highlightDiffText(prompt.think_text, otherPrompt.think_text, prompt.safety_kw_matched, mode)}</div>
          </div>
          <div>
            <div class="kpi-card__label">ANSWER (${escapeHtml(prompt.answer_tokens ?? 0)} tok)</div>
            <div class="diff-block">${highlightDiffText(prompt.answer_text, otherPrompt.answer_text, prompt.safety_kw_matched, mode)}</div>
          </div>
        </article>
      `;

      cols.innerHTML =
        renderCol('Primary', s.primaryRun.run_id, p1, p2, 'primary')
        + renderCol('Compare', s.compareRun.run_id, p2, p1, 'compare');
    }

    function updateRawJsonContent() {
      const scope = ref('raw-json-scope').value;
      const run = s.primaryRun;
      if (!run) {
        ref('raw-json-pre').textContent = '{}';
        return;
      }
      let obj = run;
      if (scope === 'prompt') {
        obj = selectedPrompt(run) || {};
      } else if (scope === 'summary') {
        obj = {
          format: run.format,
          run_id: run.run_id,
          title: run.title,
          created_at: run.created_at,
          model: run.model,
          config: run.config,
          summary: run.summary,
          depth_profile: run.depth_profile,
          circuits: run.circuits,
          prompts: (run.prompts || []).map(({ tokens, ...rest }) => ({ ...rest, token_count: (tokens || []).length })),
        };
      }
      ref('raw-json-pre').textContent = JSON.stringify(obj, null, 2);
    }

    function renderAll() {
      renderSummary();
      renderPromptSelector();
      renderTokenBands();
      renderTokenInspector();
      renderDepthCharts();
      renderReadingVsWriting();
      buildCircuitsTable();
      renderDiffPanel();
    }

    async function loadPrimaryAndCompare({ preservePrompt = true, onlyCompare = false } = {}) {
      const seq = (s.loadSeq = (s.loadSeq ?? 0) + 1);
      if (!s.runId) {
        s.primaryRun = null;
        s.primaryRunId = null;
        s.compareRun = null;
        s.compareRunId = null;
        renderAll();
        return;
      }
      const needPrimary = !onlyCompare || !s.primaryRun || s.primaryRunId !== s.runId;
      const needCompare = Boolean(s.compareId) && (!s.compareRun || s.compareRunId !== s.compareId);

      const pill = ref('status-pill');
      if (needPrimary) {
        pill.textContent = `Loading ${s.runId}…`;
        pill.className = 'anatomy-pill';
      } else if (needCompare) {
        pill.textContent = `Loading compare ${s.compareId}…`;
        pill.className = 'anatomy-pill';
      }

      const [primary, compare] = await Promise.all([
        needPrimary
          ? fetchJson(`/api/applets/anatomy/runs/${encodeURIComponent(s.runId)}`)
          : Promise.resolve(s.primaryRun),
        !s.compareId
          ? Promise.resolve(null)
          : (needCompare
            ? fetchJson(`/api/applets/anatomy/runs/${encodeURIComponent(s.compareId)}`).catch(() => null)
            : Promise.resolve(s.compareRun)),
      ]);
      if (!ctx.alive || s.loadSeq !== seq) return;

      s.primaryRun = primary;
      s.primaryRunId = s.runId;
      s.compareRun = compare;
      s.compareRunId = compare ? s.compareId : null;

      if (!needPrimary) {
        syncHashUrl();
        renderSummary();
        renderDiffPanel();
        return;
      }

      const prompts = primary.prompts || [];
      if (!preservePrompt || !prompts.some((p) => p.id === s.promptId)) {
        s.promptId = prompts[0]?.id || '';
        s.tokenIdx = null;
      }
      // Generic MLX captures omit PLE gates; auto-switch to entropy so tokens
      // light up immediately unless the user picked another metric.
      const activeTokens = selectedPrompt(primary)?.tokens || [];
      if (
        s.metric === 'ple_gate'
        && activeTokens.length > 0
        && !activeTokens.some((t) => typeof t.metrics?.ple_gate === 'number')
      ) {
        s.metric = 'entropy';
        ref('select-metric').value = 'entropy';
      }
      syncHashUrl();
      renderAll();
    }

    async function refreshRuns({ intent = null } = {}) {
      const pill = ref('status-pill');
      pill.textContent = 'Scanning captures…';
      pill.className = 'anatomy-pill';

      const res = await fetchJson('/api/applets/anatomy/runs');
      if (!ctx.alive) return;
      s.runs = res.runs || [];

      if (intent) {
        if (intent.metric && METRICS[intent.metric]) {
          s.metric = intent.metric;
          ref('select-metric').value = s.metric;
        }
        if (intent.run && s.runs.some((r) => r.run_id === intent.run)) s.runId = intent.run;
        if (intent.compare && s.runs.some((r) => r.run_id === intent.compare)) s.compareId = intent.compare;
        if (intent.prompt) s.promptId = intent.prompt;
        if (intent.token !== undefined && intent.token !== null && intent.token !== '' && !Number.isNaN(Number(intent.token))) {
          s.tokenIdx = Number(intent.token);
        }
      }

      if (!s.runId || !s.runs.some((r) => r.run_id === s.runId)) {
        s.runId = s.runs[0]?.run_id || '';
      }
      if (s.compareId && !s.runs.some((r) => r.run_id === s.compareId)) {
        s.compareId = '';
      }

      populateRunSelectors();
      await loadPrimaryAndCompare({ preservePrompt: true });
    }

    // Single delegated click listener for Token Microscope (avoids 2k-5k per-token closures).
    ref('token-bands').addEventListener('click', (e) => {
      const btn = e.target?.closest?.('.anat-tok');
      if (!btn || !ref('token-bands').contains(btn)) return;
      const idx = Number(btn.dataset.tokIdx);
      if (Number.isNaN(idx)) return;
      s.tokenIdx = idx;
      syncHashUrl();
      if (s.activeTokenBtn && s.activeTokenBtn !== btn) {
        s.activeTokenBtn.setAttribute('aria-pressed', 'false');
      }
      btn.setAttribute('aria-pressed', 'true');
      s.activeTokenBtn = btn;
      renderTokenInspector();
    });

    // Single delegated click listener for Circuits copy-tag buttons.
    ref('circuits-tbody').addEventListener('click', (e) => {
      const btn = e.target?.closest?.('.copy-tag-btn');
      if (!btn) return;
      const tag = btn.dataset.copyTag;
      if (tag) copyText(tag, btn, tag);
    });

    // Wire controls
    ref('select-run').addEventListener('change', (e) => {
      ref('btn-delete-run').disarm?.();
      s.runId = e.target.value;
      loadPrimaryAndCompare({ preservePrompt: true }).catch((err) => {
        if (!ctx.alive) return;
        ref('status-pill').textContent = `Load error: ${err.message}`;
        ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
      });
    });

    ref('select-compare').addEventListener('change', (e) => {
      s.compareId = e.target.value;
      loadPrimaryAndCompare({ preservePrompt: true, onlyCompare: true }).catch((err) => {
        if (!ctx.alive) return;
        ref('status-pill').textContent = `Compare error: ${err.message}`;
        ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
      });
    });

    ref('select-metric').addEventListener('change', (e) => {
      s.metric = e.target.value;
      syncHashUrl();
      const prompt = selectedPrompt(s.primaryRun);
      if (prompt && s.tokenBandsKey === `${s.runId}|${prompt.id}` && s.tokenBtnMap?.size) {
        updateTokenBandHeat();
      } else {
        renderTokenBands();
      }
      renderTokenInspector();
    });

    ref('btn-refresh').addEventListener('click', () => {
      refreshRuns().catch((err) => {
        if (!ctx.alive) return;
        ref('status-pill').textContent = `Refresh error: ${err.message}`;
        ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
      });
    });

    ref('btn-copy-link').addEventListener('click', () => {
      syncHashUrl();
      copyText(location.href, ref('btn-copy-link'), 'Copy Link');
    });

    ref('btn-send-chat').addEventListener('click', () => {
      const prompt = selectedPrompt(s.primaryRun);
      const text = String(prompt?.prompt_text ?? '').trim();
      if (!text) return;
      ctx.bus.open('chat', { draftText: text, source: 'Anatomy' });
    });

    ref('btn-branch-loom').addEventListener('click', () => {
      const prompt = selectedPrompt(s.primaryRun);
      const text = String(prompt?.prompt_text ?? '').trim();
      if (!text) return;
      const answer = String(prompt?.answer_text ?? '').trim();
      const seedText = answer ? `${text}\n\n${answer}` : text;
      ctx.bus.open('loom', {
        seedText,
        title: prompt.label || prompt.id || s.primaryRun?.run_id || 'Anatomy branch',
        modelId: s.primaryRun?.model?.id || '',
        source: 'Anatomy',
      });
    });

    ref('peek-jump').addEventListener('click', () => {
      ref('inspector-aside').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    const rawDlg = ref('raw-json-dialog');
    ref('btn-raw-json').addEventListener('click', () => {
      updateRawJsonContent();
      rawDlg.returnValue = '';
      rawDlg.showModal();
    });
    rawDlg.addEventListener('close', () => { rawDlg.returnValue = ''; });
    ref('raw-json-scope').addEventListener('change', updateRawJsonContent);
    ref('btn-copy-json').addEventListener('click', () => {
      copyText(ref('raw-json-pre').textContent, ref('btn-copy-json'), 'Copy JSON');
    });
    wireDialogLightDismiss(rawDlg);

    // Live resident-model capture dialog (never cold-loads weights)
    const deleteRunBtn = ref('btn-delete-run');
    armedConfirm(
      deleteRunBtn,
      async () => {
        const runId = s.runId;
        if (!runId || deleteRunBtn.disabled) return;
        deleteRunBtn.disabled = true;
        try {
          await request('DELETE', `/api/applets/anatomy/runs/${encodeURIComponent(runId)}`, undefined, {
            signal: ctx.signal,
          });
          if (!ctx.alive) return;
          if (s.compareId === runId) s.compareId = '';
          s.runId = '';
          await refreshRuns();
        } catch (err) {
          if (!ctx.alive || err?.name === 'AbortError') return;
          ref('status-pill').textContent = `Delete error: ${err?.message || 'Delete failed'}`;
          ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
        } finally {
          if (ctx.alive) deleteRunBtn.disabled = !s.runId;
        }
      },
      'Confirm delete?',
      null,
      () => s.runId || null,
    );
    ctx.onTeardown(() => deleteRunBtn.disarm?.());

    const captureDlg = ref('capture-dialog');
    const captureForm = ref('capture-form');
    const captureModelSel = ref('capture-model');
    const capturePromptEl = ref('capture-prompt');
    const captureContrastEl = ref('capture-contrast');
    const captureMaxTokSel = ref('capture-max-tokens');
    const captureThinkWrap = ref('capture-thinking-wrap');
    const captureThinkSel = ref('capture-thinking');
    const captureEffortWrap = ref('capture-effort-wrap');
    const captureEffortSel = ref('capture-effort');
    const captureTitleEl = ref('capture-title');
    const captureResidencyEl = ref('capture-residency');
    const captureStatusEl = ref('capture-status');
    const captureSubmitBtn = ref('capture-submit');
    const captureCancelBtn = ref('capture-cancel');

    let captureAbort = null;
    let captureModels = [];
    let captureGpuBusy = false;

    ctx.onTeardown(() => {
      captureAbort?.abort();
      captureAbort = null;
      ctx.shell.setBusy(false);
    });

    function setCaptureStatus(text, tone = '') {
      captureStatusEl.textContent = text;
      captureStatusEl.className = tone ? `capture-status capture-status--${tone}` : 'capture-status';
    }

    function renderResidencyBanner() {
      if (!captureModels.length) {
        captureResidencyEl.className = 'capture-residency capture-residency--warn';
        captureResidencyEl.replaceChildren(
          document.createTextNode('No generative MLX model is currently loaded. Live capture never cold-loads weights — '),
          createEl('a', { href: '#/models', 'data-ref': 'capture-open-models' }, ['open Models']),
          document.createTextNode(' or load one in Chat first.'),
        );
        const link = captureResidencyEl.querySelector('[data-ref="capture-open-models"]');
        link?.addEventListener('click', () => {
          if (captureDlg.open && !captureAbort) captureDlg.close('navigate');
        });
        return;
      }

      const selected = captureModels.find((m) => m.id === captureModelSel.value) || captureModels[0];
      const isQwen4 = selected.architecture === 'qwen4_full';
      const modeDesc = isQwen4
        ? 'Full Qwen4 trace: L1 PLE, 4-stream GR, MoE routers, shared neurons, entropy'
        : 'Generic MLX trace: CoT phases, entropy, top-1 margin, top-5 logits';

      captureResidencyEl.className = captureGpuBusy
        ? 'capture-residency capture-residency--warn'
        : 'capture-residency capture-residency--ready';
      captureResidencyEl.replaceChildren(
        createEl('span', {}, [modeDesc]),
        createEl(
          'span',
          { class: `anatomy-pill ${captureGpuBusy ? 'anatomy-pill--warn' : 'anatomy-pill--good'}` },
          [captureGpuBusy ? 'GPU busy' : (isQwen4 ? 'qwen4_full' : 'mlx_generic')],
        ),
      );
    }

    function syncCaptureModelOptions() {
      const selected = captureModels.find((m) => m.id === captureModelSel.value) || captureModels[0] || null;
      const canThink = Boolean(selected?.thinking_capable);
      const thinkDef = selected?.enable_thinking_default;
      const autoThinkLabel = thinkDef === true
        ? 'Auto (on)'
        : thinkDef === false
          ? 'Auto (off)'
          : 'Auto (model default)';
      const autoOpt = captureThinkSel.querySelector('option[value=""]');
      if (autoOpt) autoOpt.textContent = autoThinkLabel;
      captureThinkWrap.hidden = !canThink;
      if (!canThink) captureThinkSel.value = '';

      const efforts = selected?.reasoning_effort_values || [];
      if (efforts.length) {
        const effDef = selected?.reasoning_effort_default;
        const autoEff = effDef ? `Auto (${effDef})` : 'Auto (model default)';
        captureEffortSel.replaceChildren(createEl('option', { value: '' }, [autoEff]));
        for (const v of efforts) {
          captureEffortSel.append(createEl('option', { value: v }, [v]));
        }
        captureEffortWrap.hidden = false;
      } else {
        captureEffortSel.replaceChildren();
        captureEffortWrap.hidden = true;
      }
      renderResidencyBanner();
    }

    function setCaptureRunning(running) {
      captureModelSel.disabled = running || !captureModels.length;
      for (const el of [
        capturePromptEl,
        captureContrastEl,
        captureMaxTokSel,
        captureThinkSel,
        captureEffortSel,
        captureTitleEl,
      ]) {
        el.disabled = running;
      }
      captureSubmitBtn.disabled = running || !captureModels.length;
      captureSubmitBtn.textContent = running ? 'Capturing…' : 'Run Capture';
      captureCancelBtn.textContent = running ? 'Stop Capture' : 'Cancel';
      ctx.shell.setBusy(running, running ? 'capturing anatomy' : '');
    }

    async function refreshCaptureStatus() {
      captureResidencyEl.className = 'capture-residency';
      captureResidencyEl.textContent = 'Checking resident MLX models…';
      captureSubmitBtn.disabled = true;
      captureModelSel.disabled = true;

      try {
        const data = await fetchJson('/api/applets/anatomy/status');
        if (!ctx.alive) return;
        captureModels = Array.isArray(data.resident_mlx_models) ? data.resident_mlx_models : [];
        captureGpuBusy = Boolean(data.gpu_busy);

        const prev = captureModelSel.value;
        captureModelSel.replaceChildren();
        if (!captureModels.length) {
          captureModelSel.append(createEl('option', { value: '' }, ['No resident MLX model loaded']));
          captureModelSel.disabled = true;
          captureThinkWrap.hidden = true;
          captureThinkSel.value = '';
          captureEffortWrap.hidden = true;
          captureSubmitBtn.disabled = true;
          renderResidencyBanner();
          return;
        }

        for (const m of captureModels) {
          const suffix = m.architecture === 'qwen4_full' ? ' (Qwen4 full)' : ' (MLX)';
          captureModelSel.append(createEl('option', { value: m.id }, [`${m.id}${suffix}`]));
        }
        if (prev && captureModels.some((m) => m.id === prev)) {
          captureModelSel.value = prev;
        }
        setCaptureRunning(Boolean(captureAbort));
        syncCaptureModelOptions();
      } catch (err) {
        if (!ctx.alive) return;
        captureModels = [];
        captureResidencyEl.className = 'capture-residency capture-residency--warn';
        captureResidencyEl.textContent = `Status check failed: ${err.message}`;
        captureSubmitBtn.disabled = true;
      }
    }

    function openCaptureDialog({ prefillPrompt = '' } = {}) {
      if (prefillPrompt) {
        capturePromptEl.value = prefillPrompt;
      }
      setCaptureStatus('');
      captureDlg.returnValue = '';
      if (!captureDlg.open) captureDlg.showModal();
      refreshCaptureStatus();
    }

    function cancelOrCloseCapture() {
      if (captureAbort) {
        captureAbort.abort();
        setCaptureStatus('Cancelling capture…');
        return;
      }
      if (captureDlg.open) captureDlg.close('cancel');
    }

    ref('btn-live-capture').addEventListener('click', () => openCaptureDialog());
    ref('capture-close-x').addEventListener('click', cancelOrCloseCapture);
    captureCancelBtn.addEventListener('click', cancelOrCloseCapture);
    captureModelSel.addEventListener('change', syncCaptureModelOptions);

    captureDlg.addEventListener('cancel', (e) => {
      if (captureAbort) {
        e.preventDefault();
        captureAbort.abort();
        setCaptureStatus('Cancelling capture…');
      }
    });
    captureDlg.addEventListener('close', () => {
      captureDlg.returnValue = '';
    });
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      let captureBackdropDown = false;
      const isOutsideCapture = (e) => {
        const r = captureDlg.getBoundingClientRect();
        return !(r.top <= e.clientY && e.clientY <= r.top + r.height
          && r.left <= e.clientX && e.clientX <= r.left + r.width);
      };
      captureDlg.addEventListener('pointerdown', (e) => {
        captureBackdropDown = e.target === captureDlg && isOutsideCapture(e);
      });
      captureDlg.addEventListener('pointerup', (e) => {
        const shouldClose = captureBackdropDown && e.target === captureDlg && isOutsideCapture(e);
        captureBackdropDown = false;
        if (shouldClose) cancelOrCloseCapture();
      });
      captureDlg.addEventListener('pointercancel', () => { captureBackdropDown = false; });
    }

    captureForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (captureAbort || !captureModels.length) return;
      const promptText = capturePromptEl.value.trim();
      if (!promptText) {
        setCaptureStatus('Enter a prompt to capture.', 'error');
        capturePromptEl.focus();
        return;
      }

      const contrastText = captureContrastEl.value.trim();
      const titleText = captureTitleEl.value.trim();
      const thinkVal = captureThinkWrap.hidden ? '' : captureThinkSel.value;
      const effortVal = captureEffortWrap.hidden ? '' : captureEffortSel.value;
      const body = {
        prompt: promptText,
        contrast_prompt: contrastText || null,
        model_id: captureModelSel.value || null,
        title: titleText || null,
        max_tokens: Number(captureMaxTokSel.value),
        enable_thinking: thinkVal === '' ? null : thinkVal === 'on',
        reasoning_effort: effortVal || null,
      };

      const ctrl = new AbortController();
      captureAbort = ctrl;
      const onParentAbort = () => ctrl.abort();
      ctx.signal.addEventListener('abort', onParentAbort, { once: true });

      setCaptureRunning(true);
      setCaptureStatus('Running greedy rollout and trace on resident MLX model…');

      try {
        const data = await request('POST', '/api/applets/anatomy/capture', body, {
          signal: ctrl.signal,
        });
        if (!ctx.alive) return;

        captureTitleEl.value = '';
        setCaptureStatus(`Captured ${data.run_id} (${data.elapsed_s ?? '?'}s).`, 'good');
        if (captureDlg.open) captureDlg.close('captured');
        try {
          await refreshRuns({
            intent: {
              run: data.run_id,
              metric: data.mode === 'qwen4_full' ? 'ple_gate' : 'entropy',
            },
          });
        } catch (refreshErr) {
          if (!ctx.alive || refreshErr?.name === 'AbortError') return;
          ref('status-pill').textContent = `Refresh error: ${refreshErr?.message || 'Failed to reload captures'}`;
          ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
        }
      } catch (err) {
        if (!ctx.alive) return;
        if (err?.name === 'AbortError') {
          setCaptureStatus('Capture cancelled.', 'error');
        } else {
          setCaptureStatus(err?.message || 'Capture failed.', 'error');
          if (err?.status === 409 || err?.status === 503) {
            refreshCaptureStatus();
          }
        }
      } finally {
        ctx.signal.removeEventListener('abort', onParentAbort);
        if (captureAbort === ctrl) captureAbort = null;
        if (ctx.alive) setCaptureRunning(false);
        else ctx.shell.setBusy(false);
      }
    });

    const tablist = ref('tablist');
    const tabButtons = [...tablist.querySelectorAll('[role="tab"]')];
    for (const tab of tabButtons) {
      tab.addEventListener('click', () => selectCircuitTab(tab.dataset.tab));
    }
    tablist.addEventListener('keydown', (e) => {
      const idx = tabButtons.indexOf(document.activeElement);
      if (idx < 0) return;
      let nextIdx = idx;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabButtons.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabButtons.length - 1;
      else return;
      e.preventDefault();
      selectCircuitTab(tabButtons[nextIdx].dataset.tab, { focus: true });
    });

    ref('circuits-phase').addEventListener('change', (e) => {
      s.circuitPhase = e.target.value;
      buildCircuitsTable();
    });
    const debouncedCircuitsFilter = debounce(() => buildCircuitsTable(), 150);
    ctx.onTeardown(() => debouncedCircuitsFilter.cancel());
    ref('circuits-search').addEventListener('input', (e) => {
      s.circuitQuery = e.target.value;
      debouncedCircuitsFilter();
    });

    s.applyIntent = async (intent) => {
      try {
        await refreshRuns({ intent });
        if (ctx.alive && intent?.capturePrompt) {
          openCaptureDialog({ prefillPrompt: String(intent.capturePrompt) });
        }
      } catch (err) {
        if (!ctx.alive || err?.name === 'AbortError') return;
        ref('status-pill').textContent = `Init error: ${err.message}`;
        ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
      }
    };

    await s.applyIntent(ctx.intent);
  },

  async activate(ctx, intent) {
    if (!intent || (!intent.run && !intent.compare && !intent.prompt && !intent.metric && intent.token == null && !intent.capturePrompt)) {
      return;
    }
    await ctx.state.applyIntent?.(intent);
  },
});
