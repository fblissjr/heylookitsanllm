// Steering Anatomy CoT Notepad Token Microscope & Token Raw Inspector
// extracted from applets/anatomy/index.js.

import { createEl } from '../../js/utils.js';
import {
  METRICS,
  escapeHtml,
  fmtNum,
  visibleTokenGlyphs,
  copyText,
  computeMetricRange,
  heatVars,
  renderBarRows,
} from './charts.js';

export function createMicroscope({ ctx, ref, selectedPrompt, benignFloor, syncHashUrl, renderDiffPanel }) {
  const s = ctx.state;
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


  return {
    renderPromptSelector,
    updateTokenBandHeat,
    renderTokenBands,
    renderTokenInspector,
  };
}
