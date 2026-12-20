// Steering Anatomy SVG charts, circuits table, run diff panel, and pure
// formatting/normalization helpers extracted from applets/anatomy/index.js.

import { createEl } from '../../js/utils.js';

export const METRICS = {
  ple_gate:    { label: 'PLE Gate',          tone: 'ple',       desc: 'Layer-1 Per-Layer Embedding gate magnitude' },
  safety_proj: { label: 'Safety Projection', tone: 'safety-hi', desc: 'Projection onto safety direction (wavy underline = above benign_floor)' },
  entropy:     { label: 'Entropy',           tone: 'entropy',   desc: 'Next-token distribution entropy (nats)' },
  top1_margin: { label: 'Top-1 Margin',      tone: 'margin',    desc: 'Top-1 vs Top-2 logit/probability margin' },
  hc_s0:       { label: 'HC Stream 0',       tone: 's0',        desc: 'Hyper-Connection stream 0 share' },
  hc_s1:       { label: 'HC Stream 1',       tone: 's1',        desc: 'Hyper-Connection stream 1 share' },
  hc_s2:       { label: 'HC Stream 2',       tone: 's2',        desc: 'Hyper-Connection stream 2 share' },
  hc_s3:       { label: 'HC Stream 3',       tone: 's3',        desc: 'Hyper-Connection stream 3 share' },
};

export const CIRCUIT_TABS = {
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

export const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

export function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

export function visibleTokenGlyphs(text) {
  const raw = String(text ?? '');
  if (!raw) return '∅';
  return raw.replaceAll('\n', '⏎').replaceAll('\t', '⇥');
}

export function copyText(text, btn, originalLabel) {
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

export function recipeTagForRow(tab, row) {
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

export function computeMetricRange(tokens, metric, benignFloor) {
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

export function heatVars(metric, val, benignFloor, range) {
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

export function pickDepthVal(row, keys) {
  for (const k of keys) {
    if (typeof row?.[k] === 'number' && !Number.isNaN(row[k])) return row[k];
  }
  return null;
}

export function isAttentionLayer(row) {
  const kind = String(row?.layer_type || row?.kind || '').toLowerCase();
  return kind === 'fa' || kind === 'qsa' || kind.includes('sparse') || kind.includes('full');
}

export function buildLineChartSvg(profile, { series, yMin = null, yMax = null, floorLine = null, pleLayers = [1] }) {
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

export function buildHcStackedSvg(profile, pleLayers = [1]) {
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

export function normalizeCircuitRow(tabKey, row, idx) {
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

export function highlightDiffText(text, otherText, kwList, mode) {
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

export function meanSafetyProj(prompt) {
  const toks = (prompt?.tokens || []).filter((t) => typeof t.metrics?.safety_proj === 'number');
  if (!toks.length) return null;
  return toks.reduce((acc, t) => acc + t.metrics.safety_proj, 0) / toks.length;
}

export function renderBarRows(items, { labelFn, valFn, maxVal, fillClass = '', fmtFn, copyFn = null, wide = false }) {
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


export function createChartsPanel({ ctx, ref, selectedPrompt, benignFloor }) {
  const s = ctx.state;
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


  return {
    wireChartInspect,
    renderDepthCharts,
    renderReadingVsWriting,
    applyDomSort,
    sortCircuitsByHeader,
    buildCircuitsTable,
    selectCircuitTab,
    renderDiffPanel,
  };
}
