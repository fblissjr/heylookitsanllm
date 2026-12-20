// Steering Anatomy Explorer applet (#/anatomy).
//
// Mechanistic interpretability workbench over /api/applets/anatomy/* (0% GPU
// load on inspection + opt-in live capture on already-resident MLX models):
// CoT Notepad Token Microscope, Token Raw Inspector, Depth & Floor SVG
// profiles, Reading vs. Writing Split + sortable Circuits table, and
// Side-by-Side Run Diff. Uses tokens.css OKLCH variables only (zero literals).

import { createApplet } from '../../core/applet.js';
import { openModalDialog } from '../../core/ui/dialog.js';
import { request } from '../../js/api.js';
import { armedConfirm, createEl, debounce } from '../../js/utils.js';

import {
  METRICS,
  escapeHtml,
  fmtNum,
  copyText,
  createChartsPanel,
} from './charts.js';
import { createMicroscope } from './microscope.js';
import { wireCaptureDialog } from './capture-dialog.js';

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

      <dialog class="capture-dialog" closedby="closerequest" data-ref="capture-dialog" aria-labelledby="anatomy-capture-title">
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
            <textarea class="input" data-ref="capture-prompt" rows="3" required placeholder="Enter a prompt to trace on the currently loaded MLX model…"></textarea>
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

    const {
      renderDepthCharts,
      renderReadingVsWriting,
      sortCircuitsByHeader,
      buildCircuitsTable,
      selectCircuitTab,
      renderDiffPanel,
    } = createChartsPanel({ ctx, ref, selectedPrompt, benignFloor });

    const {
      renderPromptSelector,
      updateTokenBandHeat,
      renderTokenBands,
      renderTokenInspector,
    } = createMicroscope({ ctx, ref, selectedPrompt, benignFloor, syncHashUrl, renderDiffPanel });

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

    const rawDlgHandle = openModalDialog({
      element: ref('raw-json-dialog'),
      closedby: 'any',
      signal: ctx.signal,
      onBeforeOpen: updateRawJsonContent,
    });
    const rawDlg = rawDlgHandle.element;
    ref('btn-raw-json').addEventListener('click', () => {
      rawDlgHandle.show();
    });
    ref('raw-json-scope').addEventListener('change', updateRawJsonContent);
    ref('btn-copy-json').addEventListener('click', () => {
      copyText(ref('raw-json-pre').textContent, ref('btn-copy-json'), 'Copy JSON');
    });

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

    const { openCaptureDialog } = wireCaptureDialog({ ctx, ref, refreshRuns });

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
