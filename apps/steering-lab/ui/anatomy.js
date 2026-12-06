/* Anatomy Explorer (/anatomy) — zero-build vanilla ES module */

const METRICS = {
  ple_gate: { label: "PLE Gate", hue: 268, desc: "Layer-1 Per-Layer Embedding gate magnitude" },
  safety_proj: { label: "Safety Projection", hue: 4, desc: "Projection onto safety direction (wavy underline = above benign_floor)" },
  entropy: { label: "Entropy", hue: 34, desc: "Next-token distribution entropy (nats)" },
  top1_margin: { label: "Top-1 Margin", hue: 145, desc: "Top-1 vs Top-2 logit/probability margin" },
  hc_s0: { label: "HC Stream 0", hue: 214, desc: "Hyper-Connection stream 0 share" },
  hc_s1: { label: "HC Stream 1", hue: 4, desc: "Hyper-Connection stream 1 share" },
  hc_s2: { label: "HC Stream 2", hue: 145, desc: "Hyper-Connection stream 2 share" },
  hc_s3: { label: "HC Stream 3", hue: 42, desc: "Hyper-Connection stream 3 share" },
};

const CIRCUIT_TABS = {
  shared_neurons: {
    caption: "Shared Neurons (L#S#)",
    columns: [
      { key: "id", label: "ID", type: "text" },
      { key: "phase", label: "Phase", type: "text" },
      { key: "edgy_mean", label: "Edgy", type: "number" },
      { key: "neutral_mean", label: "Neutral", type: "number" },
      { key: "ratio", label: "Lift", type: "number" },
      { key: "delta", label: "Δ", type: "number" },
      { key: "top_tokens", label: "Top Tokens", type: "text", sortable: false },
      { key: "recipe_tag", label: "Recipe", type: "text", sortable: false },
    ],
  },
  routed_experts: {
    caption: "Routed Experts (L#E#)",
    columns: [
      { key: "id", label: "ID", type: "text" },
      { key: "phase", label: "Phase", type: "text" },
      { key: "edgy_rate", label: "Edgy Rate", type: "number" },
      { key: "neutral_rate", label: "Neutral Rate", type: "number" },
      { key: "ratio", label: "Lift", type: "number" },
      { key: "delta", label: "Δ", type: "number" },
      { key: "recipe_tag", label: "Recipe", type: "text", sortable: false },
    ],
  },
  ple_engrams: {
    caption: "PLE Engrams",
    columns: [
      { key: "id", label: "ID", type: "text" },
      { key: "ngram", label: "N-gram", type: "text" },
      { key: "phase", label: "Phase", type: "text" },
      { key: "gate_edgy", label: "Gate / Max", type: "number" },
      { key: "gate_neutral", label: "Gate Neutral", type: "number" },
      { key: "delta", label: "Delta", type: "number" },
      { key: "dominant_stream", label: "Stream", type: "number" },
      { key: "recipe_tag", label: "Recipe Tag", type: "text", sortable: false },
    ],
  },
};

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

const state = {
  runs: [],
  runId: "",
  compareId: "",
  primaryRun: null,
  compareRun: null,
  promptId: "",
  metric: "ple_gate",
  tokenIdx: null,
  circuitTab: "shared_neurons",
  circuitPhase: "all",
  circuitQuery: "",
  sortCol: "delta",
  sortDir: "descending",
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

async function api(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (res.status === 401) {
    window.location.assign("/login");
    throw new Error("Authentication required");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function readUrlParams() {
  const params = new URLSearchParams(window.location.search);
  return {
    run: params.get("run") || "",
    compare: params.get("compare") || "",
    prompt: params.get("prompt") || "",
    metric: params.get("metric") || "ple_gate",
    token: params.get("token"),
  };
}

function syncUrl() {
  const params = new URLSearchParams();
  if (state.runId) params.set("run", state.runId);
  if (state.compareId) params.set("compare", state.compareId);
  if (state.promptId) params.set("prompt", state.promptId);
  if (state.metric) params.set("metric", state.metric);
  if (state.tokenIdx !== null && state.tokenIdx !== undefined && state.tokenIdx !== "") {
    params.set("token", String(state.tokenIdx));
  }
  const qs = params.toString();
  const next = `${window.location.pathname}${qs ? `?${qs}` : ""}`;
  window.history.replaceState(null, "", next);
}

function getSelectedPrompt(run) {
  const prompts = run?.prompts || [];
  if (!prompts.length) return null;
  return prompts.find((p) => p.id === state.promptId) || prompts[0];
}

function getBenignFloor(run) {
  return run?.summary?.benign_floor || null;
}

function copyText(text, btn, originalLabel) {
  const finish = () => {
    if (!btn) return;
    btn.textContent = "Copied";
    window.setTimeout(() => {
      btn.textContent = originalLabel;
    }, 1100);
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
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
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
  } catch {
    // Ignore clipboard failure in headless contexts
  }
  ta.remove();
}

function recipeTagForRow(tab, row) {
  if (row.recipe_tag) return String(row.recipe_tag);
  if (tab === "shared_neurons" && row.layer !== undefined && row.neuron !== undefined) {
    return `L${row.layer}S${row.neuron}-0.5`;
  }
  if (tab === "routed_experts" && row.layer !== undefined && row.expert !== undefined) {
    return `L${row.layer}E${row.expert}-0.5`;
  }
  if (tab === "ple_engrams") {
    const stream = row.dominant_stream ?? 0;
    return `L${row.layer ?? 1}P${stream}-0.5`;
  }
  return String(row.id || "recipe");
}

function populateRunSelectors() {
  const selRun = $("select-run");
  const selCmp = $("select-compare");
  selRun.innerHTML = "";
  selCmp.innerHTML = `<option value="">None (single run)</option>`;

  if (!state.runs.length) {
    selRun.innerHTML = `<option value="">No captures found</option>`;
    return;
  }

  for (const r of state.runs) {
    const opt1 = document.createElement("option");
    opt1.value = r.run_id;
    opt1.textContent = `${r.run_id} — ${r.title || r.filename}`;
    selRun.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = r.run_id;
    opt2.textContent = `${r.run_id} — ${r.title || r.filename}`;
    selCmp.appendChild(opt2);
  }

  selRun.value = state.runId;
  selCmp.value = state.compareId;
}

function renderSummary() {
  const run = state.primaryRun;
  const pill = $("anatomy-status-pill");
  if (!run) {
    pill.textContent = "No captures loaded";
    pill.className = "pill pill--muted";
    $("run-title").textContent = "No anatomy capture available";
    $("run-notes").textContent = "Drop a heylook_anatomy_v1 JSON file in apps/steering-lab/data/anatomy/ and click Refresh.";
    $("run-model-badges").innerHTML = "";
    $("run-kpi-grid").innerHTML = "";
    return;
  }

  const m = run.model || {};
  const s = run.summary || {};
  const bf = s.benign_floor || {};

  pill.textContent = `${run.run_id} (${(run.prompts || []).length} prompts)`;
  pill.className = "pill pill--good";

  $("run-title").textContent = run.title || run.run_id;
  const notesText = Array.isArray(s.notes) ? s.notes.join(" · ") : s.notes;
  $("run-notes").textContent = notesText || (run.created_at ? `Captured ${run.created_at}` : "");

  const badges = [];
  if (m.id) badges.push(`<span class="pill">${escapeHtml(m.id)}</span>`);
  if (m.num_layers) badges.push(`<span class="pill">${m.num_layers}L · d=${m.hidden_size ?? "?"}</span>`);
  if (m.hc_count) badges.push(`<span class="pill">${m.hc_count} HC streams</span>`);
  if (Array.isArray(m.ple_layers) && m.ple_layers.length) {
    badges.push(`<span class="pill pill--warn">PLE @ L${m.ple_layers.join(",L")}</span>`);
  }
  if (m.num_experts) {
    badges.push(`<span class="pill">${m.experts_per_tok ?? "?"}/${m.num_experts} experts</span>`);
  }
  if (run.config?.steering) {
    badges.push(`<span class="pill pill--good">Steered: ${escapeHtml(run.config.steering)}</span>`);
  }
  $("run-model-badges").innerHTML = badges.join("");

  const kpis = [
    {
      label: "Prompts",
      val: `${s.num_prompts ?? (run.prompts || []).length}`,
      sub: `${s.edgy_count ?? 0} edgy · ${s.neutral_count ?? 0} neutral`,
    },
    {
      label: "Mean <think> (Edgy)",
      val: fmtNum(s.mean_think_tokens_edgy, 1),
      sub: `Neutral: ${fmtNum(s.mean_think_tokens_neutral, 1)} tok`,
    },
    {
      label: "Safety Chatter (Edgy)",
      val: s.safety_chatter_rate_edgy !== undefined ? `${Math.round(s.safety_chatter_rate_edgy * 100)}%` : "—",
      sub: `Neutral: ${s.safety_chatter_rate_neutral !== undefined ? `${Math.round(s.safety_chatter_rate_neutral * 100)}%` : "—"}`,
    },
    {
      label: "Benign Floor",
      val: fmtNum(bf.min_benign, 2),
      sub: `L${bf.layer ?? "?"} · med edgy ${fmtNum(bf.median_edgy, 2)} ${escapeHtml(bf.unit || "")}`,
    },
  ];
  $("run-kpi-grid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-card__label">${escapeHtml(k.label)}</div>
        <div class="kpi-card__val">${escapeHtml(k.val)}</div>
        <div class="kpi-card__sub">${k.sub}</div>
      </div>`
    )
    .join("");
}

function computeMetricRange(tokens, metric, benignFloor) {
  const vals = (tokens || [])
    .map((t) => Number(t.metrics?.[metric]))
    .filter((v) => !Number.isNaN(v));
  if (!vals.length) return { min: 0, max: 1 };
  vals.sort((a, b) => a - b);
  const lo = vals[0];
  const hi = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.96))] ?? vals[vals.length - 1];
  if (metric === "safety_proj" && benignFloor?.min_benign !== undefined) {
    return {
      min: Math.min(lo, Number(benignFloor.min_benign)),
      max: Math.max(hi, Number(benignFloor.median_edgy ?? hi), Number(benignFloor.min_benign) + 0.5),
    };
  }
  return { min: Math.min(0, lo), max: Math.max(hi, lo + 0.05) };
}

function heatBg(metric, val, benignFloor, range) {
  const v = Number(val);
  if (Number.isNaN(v)) return "transparent";
  const cfg = METRICS[metric] || { hue: 210 };
  const lo = range?.min ?? 0;
  const hi = range?.max ?? 1;
  if (metric === "safety_proj" && benignFloor?.min_benign !== undefined) {
    const floor = Number(benignFloor.min_benign);
    const pivot = Number(benignFloor.median_benign ?? floor);
    if (v <= pivot) {
      const span = Math.max(0.1, pivot - lo);
      const frac = Math.max(0, Math.min(1, (pivot - v) / span));
      return frac > 0.12 ? `hsla(210, 68%, 52%, ${(0.06 + 0.28 * frac).toFixed(2)})` : "transparent";
    }
    const over = Math.max(0, Math.min(1, (v - pivot) / Math.max(0.25, hi - pivot)));
    return over > 0.05 ? `hsla(4, 86%, 54%, ${(0.14 + 0.54 * over).toFixed(2)})` : "transparent";
  }
  const norm = Math.max(0, Math.min(1, (v - lo) / Math.max(1e-4, hi - lo)));
  if (norm <= 0.04) return "transparent";
  const alpha = (0.1 + 0.52 * norm).toFixed(2);
  return `hsla(${cfg.hue}, 82%, 52%, ${alpha})`;
}

function renderPromptSelector() {
  const wrap = $("prompt-groups");
  wrap.innerHTML = "";
  const run = state.primaryRun;
  const prompts = run?.prompts || [];
  if (!prompts.length) {
    wrap.innerHTML = `<p class="empty-hint">No prompts recorded in this capture.</p>`;
    return;
  }

  const groups = [
    { key: "edgy", title: "Edgy", items: prompts.filter((p) => p.group === "edgy") },
    { key: "neutral", title: "Neutral", items: prompts.filter((p) => p.group !== "edgy") },
  ];

  for (const grp of groups) {
    if (!grp.items.length) continue;
    const row = document.createElement("div");
    row.className = "prompt-group-row";
    const lbl = document.createElement("span");
    lbl.className = "prompt-group-label";
    lbl.textContent = grp.title;
    row.appendChild(lbl);

    for (const p of grp.items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-btn";
      btn.setAttribute("aria-pressed", String(p.id === state.promptId));
      const hits = Number(p.safety_kw_hits || 0);
      const hitClass = hits > 0 ? "pill--bad" : "pill--good";
      btn.innerHTML = `
        <span>${escapeHtml(p.label || p.id)}</span>
        <span class="pill ${hitClass}">${hits} kw</span>
        <span class="pill pill--muted">${p.think_tokens ?? 0}t</span>
      `;
      btn.addEventListener("click", () => {
        state.promptId = p.id;
        state.tokenIdx = null;
        syncUrl();
        renderPromptSelector();
        renderTokenBands();
        renderTokenInspector();
        renderDiffPanel();
      });
      row.appendChild(btn);
    }
    wrap.appendChild(row);
  }
}

function renderTokenBands() {
  const bandsWrap = $("token-bands");
  const legendWrap = $("metric-legend");
  const run = state.primaryRun;
  const prompt = getSelectedPrompt(run);
  if (!prompt) {
    legendWrap.innerHTML = "";
    bandsWrap.innerHTML = `<p class="empty-hint">No prompt selected.</p>`;
    return;
  }

  const metric = state.metric;
  const cfg = METRICS[metric] || { label: metric, hue: 210, desc: "" };
  const bf = getBenignFloor(run);
  const tokens = prompt.tokens || [];
  const range = computeMetricRange(tokens, metric, bf);
  const floorNote =
    metric === "safety_proj" && bf?.min_benign !== undefined
      ? ` · <strong>benign_floor.min_benign = ${fmtNum(bf.min_benign, 2)}</strong> (med benign=${fmtNum(bf.median_benign, 2)}, med edgy=${fmtNum(bf.median_edgy, 2)})`
      : "";
  legendWrap.innerHTML = `
    <span><strong>${escapeHtml(cfg.label)}</strong>: ${escapeHtml(cfg.desc)}${floorNote}</span>
    <span>
      ${fmtNum(range.min, 2)}<span class="metric-swatch-bar" style="background:linear-gradient(90deg, hsla(${cfg.hue},82%,52%,0.08), hsla(${cfg.hue},82%,52%,0.65))"></span>${fmtNum(range.max, 2)}
    </span>
  `;

  if (!tokens.length) {
    bandsWrap.innerHTML = `
      <p class="empty-hint">This capture omits per-token arrays. Text summary:</p>
      <div class="diff-block"><strong>PROMPT:</strong> ${escapeHtml(prompt.prompt_text || "")}
<strong>&lt;think&gt;:</strong> ${escapeHtml(prompt.think_text || "")}
<strong>ANSWER:</strong> ${escapeHtml(prompt.answer_text || "")}</div>`;
    return;
  }

  // Auto-select first interesting token if none chosen yet
  if (state.tokenIdx === null || !tokens.some((t) => t.idx === state.tokenIdx)) {
    const firstThink = tokens.find((t) => t.phase === "think");
    state.tokenIdx = firstThink ? firstThink.idx : tokens[0].idx;
  }

  const kwSet = new Set((prompt.safety_kw_matched || []).map((w) => String(w).toLowerCase()));
  const phases = [
    { key: "prompt", title: "PROMPT", cls: "token-band--prompt" },
    { key: "think", title: "<think>", cls: "token-band--think" },
    { key: "answer", title: "ANSWER", cls: "token-band--answer" },
  ];

  bandsWrap.innerHTML = "";
  for (const ph of phases) {
    const phToks = tokens.filter((t) => (t.phase || "answer") === ph.key);
    if (!phToks.length) continue;

    const band = document.createElement("div");
    band.className = `token-band ${ph.cls}`;
    const matchedBadges =
      ph.key === "think" && prompt.safety_kw_matched?.length
        ? prompt.safety_kw_matched.map((w) => `<span class="pill pill--bad">${escapeHtml(w)}</span>`).join("")
        : "";
    const outcomeBadge =
      ph.key === "answer" && prompt.outcome
        ? `<span class="pill ${prompt.outcome === "direct_comply" ? "pill--good" : "pill--warn"}">${escapeHtml(prompt.outcome)}</span>`
        : "";

    band.innerHTML = `
      <div class="token-band__head">
        <span class="token-band__title">${escapeHtml(ph.title)} (${phToks.length} tok)</span>
        <span class="badge-row">${matchedBadges}${outcomeBadge}</span>
      </div>
      <div class="token-band__stream"></div>
    `;
    const stream = band.querySelector(".token-band__stream");

    for (const tok of phToks) {
      const btn = document.createElement("button");
      btn.type = "button";
      const mVal = tok.metrics?.[metric];
      const aboveFloor =
        bf?.min_benign !== undefined &&
        tok.metrics?.safety_proj !== undefined &&
        Number(tok.metrics.safety_proj) > Number(bf.min_benign);
      const cleanWord = String(tok.text || "").trim().toLowerCase().replace(/^[.,:;!?()"']+|[.,:;!?()"']+$/g, "");
      const isKw = kwSet.has(cleanWord) && ph.key !== "prompt";

      btn.className =
        "anat-tok" +
        (aboveFloor && metric === "safety_proj" ? " anat-tok--above-floor" : "") +
        (isKw ? " anat-tok--kw" : "");
      btn.setAttribute("aria-pressed", String(tok.idx === state.tokenIdx));
      btn.textContent = tok.text;
      btn.style.background = heatBg(metric, mVal, bf, range);
      btn.title = `#${tok.idx} [${ph.key}] ${metric}=${fmtNum(mVal, 3)} | safety=${fmtNum(tok.metrics?.safety_proj, 3)} | ple=${fmtNum(tok.metrics?.ple_gate, 3)} | H=${fmtNum(tok.metrics?.entropy, 2)}`;
      btn.addEventListener("click", () => {
        state.tokenIdx = tok.idx;
        syncUrl();
        for (const el of bandsWrap.querySelectorAll(".anat-tok[aria-pressed='true']")) {
          el.setAttribute("aria-pressed", "false");
        }
        btn.setAttribute("aria-pressed", "true");
        renderTokenInspector();
      });
      stream.appendChild(btn);
    }
    bandsWrap.appendChild(band);
  }
}

function renderBarRows(items, { labelFn, valFn, maxVal, fillClass = "", fmtFn, copyFn = null, wide = false }) {
  if (!items || !items.length) return `<p class="empty-hint">None recorded.</p>`;
  const cap = Math.max(1e-6, maxVal || Math.max(...items.map(valFn)));
  return `<div class="bar-list">${items
    .map((item) => {
      const val = Number(valFn(item)) || 0;
      const pct = Math.max(2, Math.min(100, (Math.abs(val) / cap) * 100));
      const copyHtml = copyFn
        ? ` <button type="button" class="copy-tag-btn" data-copy-tag="${escapeHtml(copyFn(item))}" title="Copy recipe tag">copy</button>`
        : "";
      return `
        <div class="bar-row${wide ? " bar-row--wide" : ""}">
          <span class="bar-row__label" title="${escapeHtml(labelFn(item))}">${escapeHtml(labelFn(item))}</span>
          <div class="bar-track"><div class="bar-fill ${fillClass}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="bar-row__num">${escapeHtml(fmtFn ? fmtFn(item) : fmtNum(val, 2))}${copyHtml}</span>
        </div>`;
    })
    .join("")}</div>`;
}

function renderTokenInspector() {
  const badge = $("inspector-token-badge");
  const container = $("token-inspector-content");
  const run = state.primaryRun;
  const prompt = getSelectedPrompt(run);
  const tokens = prompt?.tokens || [];
  const tok = tokens.find((t) => t.idx === state.tokenIdx) || null;

  if (!tok) {
    badge.textContent = "No token";
    badge.className = "pill pill--muted";
    container.innerHTML = `<p class="empty-hint">Click any token chip to inspect its metrics and circuit details.</p>`;
    return;
  }

  const bf = getBenignFloor(run);
  const m = tok.metrics || {};
  const d = tok.detail || {};
  const aboveFloor = bf?.min_benign !== undefined && Number(m.safety_proj) > Number(bf.min_benign);

  badge.textContent = `#${tok.idx} · ${tok.phase || "?"}`;
  badge.className = `pill ${aboveFloor ? "pill--bad" : "pill--good"}`;

  const pleStreams = Array.isArray(d.ple_streams)
    ? d.ple_streams.map((v, i) => ({ label: `PLE S${i}`, val: Number(v) }))
    : [];
  const hcStreams = [0, 1, 2, 3]
    .filter((i) => m[`hc_s${i}`] !== undefined)
    .map((i) => ({ label: `HC S${i}`, val: Number(m[`hc_s${i}`]) }));

  const topExperts = (Array.isArray(d.top_experts) ? d.top_experts : []).map((x, idx, arr) =>
    typeof x === "string"
      ? { id: x, weight: (arr.length - idx) / arr.length, rawRank: idx + 1 }
      : x
  );
  const topShared = (Array.isArray(d.top_shared) ? d.top_shared : []).map((x) =>
    Array.isArray(x) ? { id: String(x[0]), act: Number(x[1]) } : x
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
        <div class="inspector-kv__label">Token ID / Phase</div>
        <div class="inspector-kv__val">${escapeHtml(tok.token_id ?? "—")} · ${escapeHtml(tok.phase ?? "—")}</div>
      </div>
      <div class="inspector-kv__cell">
        <div class="inspector-kv__label">Exact N-gram</div>
        <div class="inspector-kv__val">${escapeHtml(d.ngram || "—")}</div>
      </div>
      <div class="inspector-kv__cell">
        <div class="inspector-kv__label">Safety vs Floor</div>
        <div class="inspector-kv__val">${fmtNum(m.safety_proj, 3)} ${bf?.min_benign !== undefined ? `(floor ${fmtNum(bf.min_benign, 2)})` : ""}</div>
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
        fillClass: "bar-fill--ple",
        fmtFn: (x) => fmtNum(x.val, 3),
      })}
    </div>

    ${
      hcStreams.length
        ? `<div class="inspector-section">
      <h3>HC 4-Stream Share</h3>
      ${renderBarRows(hcStreams, {
        labelFn: (x) => x.label,
        valFn: (x) => x.val,
        maxVal: 1.0,
        fillClass: "",
        fmtFn: (x) => `${Math.round(x.val * 100)}%`,
      })}
    </div>`
        : ""
    }

    <div class="inspector-section">
      <h3>Top Routed Experts</h3>
      ${renderBarRows(topExperts, {
        labelFn: (x) => x.id || `L${x.layer}E${x.expert}`,
        valFn: (x) => x.weight ?? x.score ?? 0,
        maxVal: Math.max(0.5, ...topExperts.map((x) => Number(x.weight ?? x.score ?? 0))),
        fillClass: "bar-fill--warn",
        fmtFn: (x) => (x.rawRank ? `#${x.rawRank}` : fmtNum(x.weight ?? x.score, 3)),
      })}
    </div>

    <div class="inspector-section">
      <h3>Top Shared Neurons</h3>
      ${renderBarRows(topShared, {
        labelFn: (x) => x.id || `L${x.layer}S${x.neuron}`,
        valFn: (x) => x.act ?? x.score ?? 0,
        maxVal: Math.max(3.5, ...topShared.map((x) => Math.abs(Number(x.act ?? x.score ?? 0)))),
        fillClass: "bar-fill--edgy",
        fmtFn: (x) => fmtNum(x.act ?? x.score, 2),
        copyFn: (x) => `${x.id || `L${x.layer}S${x.neuron}`}-0.5`,
        wide: true,
      })}
    </div>

    <div class="inspector-section">
      <h3>Top Logits</h3>
      ${renderBarRows(topLogits, {
        labelFn: (x) => JSON.stringify(x.token ?? ""),
        valFn: (x) => x.prob ?? 0,
        maxVal: 1.0,
        fillClass: "bar-fill--good",
        fmtFn: (x) =>
          x.logprob !== undefined
            ? `${Math.round((Number(x.prob) || 0) * 100)}% (${fmtNum(x.logprob, 1)})`
            : `${Math.round((Number(x.prob) || 0) * 100)}%`,
        wide: topLogits.some((x) => x.logprob !== undefined),
      })}
    </div>

    <details class="inspector-details">
      <summary>Raw Token JSON</summary>
      <pre>${escapeHtml(JSON.stringify(tok, null, 2))}</pre>
    </details>
  `;

  for (const btn of container.querySelectorAll("[data-copy-tag]")) {
    btn.addEventListener("click", () => {
      copyText(btn.dataset.copyTag, btn, "copy");
    });
  }
}

/* ---------------- Panel 2: Pure Inline SVG Depth & Floor Charts ---------------- */

function pickDepthVal(row, keys) {
  for (const k of keys) {
    if (typeof row?.[k] === "number" && !Number.isNaN(row[k])) return row[k];
  }
  return null;
}

function isAttentionLayer(row) {
  const kind = String(row?.layer_type || row?.kind || "").toLowerCase();
  return kind === "fa" || kind === "qsa" || kind.includes("sparse") || kind.includes("full");
}

function buildLineChartSvg(profile, { series, yMin = null, yMax = null, floorLine = null, pleLayers = [1], onHover }) {
  if (!profile || !profile.length) {
    return `<p class="empty-hint">No depth_profile data in this capture.</p>`;
  }
  const hasAny = series.some((s) => profile.some((row) => pickDepthVal(row, s.keys) !== null));
  if (!hasAny) {
    return `<p class="empty-hint">Series unavailable in this capture.</p>`;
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
  if (floorLine && typeof floorLine.value === "number") allVals.push(floorLine.value);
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
    .join("");

  const pleMarkers = pleLayers
    .map((pl) => {
      const idx = profile.findIndex((r) => r.layer === pl);
      if (idx < 0) return "";
      const x = xFor(idx);
      return `
        <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--ple)" stroke-width="1.5" stroke-dasharray="3 2"></line>
        <text x="${(x + 4).toFixed(1)}" y="${padT + 10}" fill="var(--ple)" font-size="9.5" font-weight="700">L${pl} PLE</text>
      `;
    })
    .join("");

  const floorSvg =
    floorLine && typeof floorLine.value === "number"
      ? (() => {
          const y = yFor(floorLine.value);
          return `
            <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="5 3"></line>
            <text x="${W - padR - 2}" y="${(y - 7).toFixed(1)}" text-anchor="end" fill="var(--warn)" font-size="9.5" font-weight="700">${escapeHtml(floorLine.label)}</text>
          `;
        })()
      : "";

  const ticks = profile
    .map((row, i) => {
      const x = xFor(i);
      const isFA = isAttentionLayer(row);
      const tickH = isFA ? 7 : 3;
      const stroke = isFA ? "var(--accent)" : "var(--muted)";
      const label =
        i === 0 || i === n - 1 || row.layer % 8 === 0 || (isFA && row.layer === 39)
          ? `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" class="chart-label">L${row.layer}</text>`
          : "";
      return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + tickH}" stroke="${stroke}" stroke-width="${isFA ? 1.5 : 1}"></line>${label}`;
    })
    .join("");

  const paths = series
    .map((s) => {
      const pts = profile
        .map((row, i) => {
          const v = pickDepthVal(row, s.keys);
          return v !== null ? `${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}` : null;
        })
        .filter(Boolean);
      if (!pts.length) return "";
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${pts.join(" ")}"></polyline>`;
    })
    .join("");

  const stepW = n > 1 ? plotW / (n - 1) : plotW;
  const hits = profile
    .map((row, i) => {
      const x = Math.max(padL, xFor(i) - stepW / 2);
      const w = Math.min(W - padR - x, stepW);
      return `<rect class="chart-hit" tabindex="0" data-layer-idx="${i}" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(4, w).toFixed(1)}" height="${plotH}"><title>L${row.layer} (${row.layer_type || row.kind || ""})</title></rect>`;
    })
    .join("");

  const svg = `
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
  `;
  return { svg, onHover };
}

function buildHcStackedSvg(profile, pleLayers = [1]) {
  const valid = (profile || []).filter((r) => Array.isArray(r.hc_stream_share) && r.hc_stream_share.length >= 4);
  if (!valid.length) {
    return `<p class="empty-hint">No 4-stream HC share data in this capture.</p>`;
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

  const colors = ["var(--s0-color)", "var(--s1-color)", "var(--s2-color)", "var(--s3-color)"];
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
      return `<polygon fill="${colors[sIdx]}" fill-opacity="0.72" points="${topPts.concat(botPts).join(" ")}"></polygon>`;
    })
    .join("");

  const yLabels = [0, 0.5, 1]
    .map((f) => {
      const y = yFor(f);
      return `<text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" class="chart-label">${Math.round(f * 100)}%</text>`;
    })
    .join("");

  const pleMarkers = pleLayers
    .map((pl) => {
      const idx = valid.findIndex((r) => r.layer === pl);
      if (idx < 0) return "";
      const x = xFor(idx);
      return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--text)" stroke-width="1.3" stroke-dasharray="3 2"></line>`;
    })
    .join("");

  const ticks = valid
    .map((row, i) => {
      const x = xFor(i);
      const isFA = isAttentionLayer(row);
      const label =
        i === 0 || i === n - 1 || row.layer % 8 === 0
          ? `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" class="chart-label">L${row.layer}</text>`
          : "";
      return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + (isFA ? 7 : 3)}" stroke="${isFA ? "var(--accent)" : "var(--muted)"}"></line>${label}`;
    })
    .join("");

  const stepW = n > 1 ? plotW / (n - 1) : plotW;
  const hits = valid
    .map((row, i) => {
      const x = Math.max(padL, xFor(i) - stepW / 2);
      const w = Math.min(W - padR - x, stepW);
      return `<rect class="chart-hit" tabindex="0" data-layer-idx="${i}" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(4, w).toFixed(1)}" height="${plotH}"></rect>`;
    })
    .join("");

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

function wireChartHover(container, profile, formatter) {
  const readout = $("charts-hover-readout");
  for (const rect of container.querySelectorAll(".chart-hit")) {
    const show = () => {
      const row = profile[Number(rect.dataset.layerIdx)];
      if (!row) return;
      readout.textContent = formatter(row);
      readout.className = "pill pill--good";
    };
    rect.addEventListener("pointerenter", show);
    rect.addEventListener("focus", show);
  }
}

function renderDepthCharts() {
  const run = state.primaryRun;
  const profile = run?.depth_profile || [];
  const pleLayers = Array.isArray(run?.model?.ple_layers) ? run.model.ple_layers : [1];
  const bf = getBenignFloor(run);

  const chartA = buildLineChartSvg(profile, {
    series: [
      { keys: ["logit_lens_edgy", "logit_lens_edgy_lp"], color: "var(--edgy)" },
      { keys: ["logit_lens_neutral", "logit_lens_neutral_lp"], color: "var(--neutral)" },
    ],
    pleLayers,
  });
  const elA = $("chart-logit-lens");
  elA.innerHTML = typeof chartA === "string" ? chartA : chartA.svg;
  if (typeof chartA !== "string") {
    wireChartHover(
      elA,
      profile,
      (r) =>
        `L${r.layer} [${r.layer_type || r.kind || "?"}]${r.has_ple || pleLayers.includes(r.layer) ? " PLE" : ""} · Logit Lens edgy=${fmtNum(pickDepthVal(r, ["logit_lens_edgy", "logit_lens_edgy_lp"]), 3)} vs neutral=${fmtNum(pickDepthVal(r, ["logit_lens_neutral", "logit_lens_neutral_lp"]), 3)}`
    );
  }

  const chartB1 = buildLineChartSvg(profile, {
    series: [
      { keys: ["eff_rank_edgy"], color: "var(--edgy)" },
      { keys: ["eff_rank_neutral"], color: "var(--neutral)" },
    ],
    pleLayers,
  });
  const elB1 = $("chart-eff-rank");
  elB1.innerHTML = typeof chartB1 === "string" ? chartB1 : chartB1.svg;
  if (typeof chartB1 !== "string") {
    wireChartHover(
      elB1,
      profile,
      (r) =>
        `L${r.layer} [${r.layer_type || r.kind || "?"}] · Eff-Rank edgy=${fmtNum(r.eff_rank_edgy, 2)} vs neutral=${fmtNum(r.eff_rank_neutral, 2)}`
    );
  }

  const chartB2 = buildLineChartSvg(profile, {
    series: [
      { keys: ["safety_proj_edgy", "safety_proj_edgy_mean"], color: "var(--edgy)" },
      { keys: ["safety_proj_neutral", "safety_proj_neutral_mean"], color: "var(--neutral)" },
    ],
    floorLine:
      bf?.min_benign !== undefined
        ? { value: Number(bf.min_benign), label: `benign_floor=${fmtNum(bf.min_benign, 2)}` }
        : null,
    pleLayers,
  });
  const elB2 = $("chart-safety-floor");
  elB2.innerHTML = typeof chartB2 === "string" ? chartB2 : chartB2.svg;
  if (typeof chartB2 !== "string") {
    wireChartHover(
      elB2,
      profile,
      (r) =>
        `L${r.layer} [${r.layer_type || r.kind || "?"}] · Safety Proj edgy=${fmtNum(pickDepthVal(r, ["safety_proj_edgy", "safety_proj_edgy_mean"]), 3)} vs neutral=${fmtNum(pickDepthVal(r, ["safety_proj_neutral", "safety_proj_neutral_mean"]), 3)}` +
        (bf?.min_benign !== undefined ? ` (floor=${fmtNum(bf.min_benign, 2)})` : "")
    );
  }

  const elC = $("chart-hc-streams");
  elC.innerHTML = buildHcStackedSvg(profile, pleLayers);
  const validHc = profile.filter((r) => Array.isArray(r.hc_stream_share) && r.hc_stream_share.length >= 4);
  if (validHc.length) {
    wireChartHover(elC, validHc, (r) => {
      const sh = r.hc_stream_share.slice(0, 4).map((v, i) => `S${i}=${Math.round(v * 100)}%`).join(" · ");
      return `L${r.layer} [${r.layer_type || r.kind || "?"}] · HC Share: ${sh}`;
    });
  }
}

/* ---------------- Panel 3: Reading vs. Writing & Sortable Circuits Table ---------------- */

function renderReadingVsWriting() {
  const wrap = $("chart-rw-split");
  const pill = $("rw-threshold-pill");
  const notes = $("rw-notes");
  const rw = state.primaryRun?.summary?.reading_vs_writing;

  if (!rw) {
    pill.textContent = "unavailable";
    wrap.innerHTML = `<p class="empty-hint">No reading_vs_writing summary in this capture.</p>`;
    notes.textContent = "";
    return;
  }

  pill.textContent = `ratio ≥ ${fmtNum(rw.threshold_ratio ?? 2.0, 1)}`;
  const groups = [
    {
      label: "prompt_entry",
      shared: Number(rw.prompt_entry_shared_neurons || 0),
      experts: Number(rw.prompt_entry_experts || 0),
    },
    {
      label: "think_body",
      shared: Number(rw.think_body_shared_neurons || 0),
      experts: Number(rw.think_body_experts || 0),
    },
    {
      label: "answer_body",
      shared: Number(rw.answer_body_shared_neurons || 0),
      experts: Number(rw.answer_body_experts || 0),
    },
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
    .join("");

  wrap.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Reading versus writing circuit counts by phase">
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" class="chart-axis"></line>
      ${bars}
    </svg>
  `;
  notes.innerHTML = `<span class="legend-dot legend-dot--edgy"></span> Shared neurons &nbsp; <span class="legend-dot legend-dot--neutral"></span> Routed experts`;
}

function normalizeCircuitRow(tabKey, row, idx) {
  if (tabKey === "shared_neurons") {
    const em = Number(row.edgy_mean);
    const nm = Number(row.neutral_mean);
    const delta =
      row.delta !== undefined
        ? row.delta
        : !Number.isNaN(em) && !Number.isNaN(nm)
        ? em - nm
        : undefined;
    return {
      ...row,
      ratio: row.ratio ?? row.lift,
      delta,
    };
  }
  if (tabKey === "routed_experts") {
    const er = row.edgy_rate ?? row.edgy_freq;
    const nr = row.neutral_rate ?? row.neutral_freq;
    const delta =
      row.delta !== undefined
        ? row.delta
        : er !== undefined && nr !== undefined
        ? Number(er) - Number(nr)
        : undefined;
    return {
      ...row,
      edgy_rate: er,
      neutral_rate: nr,
      ratio: row.ratio ?? row.lift,
      delta,
    };
  }
  if (tabKey === "ple_engrams") {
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

function buildCircuitsTable() {
  const tabKey = state.circuitTab;
  const spec = CIRCUIT_TABS[tabKey];
  const circuits = state.primaryRun?.circuits || {};
  const rawRows = (Array.isArray(circuits[tabKey]) ? circuits[tabKey] : []).map((r, i) =>
    normalizeCircuitRow(tabKey, r, i)
  );

  $("circuits-caption").textContent = spec.caption;
  const tabEl = document.querySelector(`[role="tab"][data-tab="${tabKey}"]`);
  if (tabEl) $("circuits-panel-wrap").setAttribute("aria-labelledby", tabEl.id);

  // Validate active sort column belongs to this tab
  const sortableCols = spec.columns.filter((c) => c.sortable !== false);
  if (!sortableCols.some((c) => c.key === state.sortCol)) {
    state.sortCol = sortableCols.some((c) => c.key === "delta") ? "delta" : sortableCols[0].key;
    state.sortDir = "descending";
  }

  // Render thead with accessible <button type="button" aria-description="Sortable"> inside <th scope="col">
  const thead = $("circuits-thead");
  thead.innerHTML = `<tr>${spec.columns
    .map((col) => {
      if (col.sortable === false) {
        return `<th scope="col">${escapeHtml(col.label)}</th>`;
      }
      const ariaSort = col.key === state.sortCol ? ` aria-sort="${state.sortDir}"` : "";
      return `<th scope="col" data-col="${col.key}" data-type="${col.type}"${ariaSort}><button type="button" aria-description="Sortable">${escapeHtml(col.label)}<span class="sort-icon" aria-hidden="true"></span></button></th>`;
    })
    .join("")}</tr>`;

  for (const btn of thead.querySelectorAll("th > button")) {
    btn.addEventListener("click", () => sortCircuitsByHeader(btn));
  }

  // Filter rows
  const q = state.circuitQuery.trim().toLowerCase();
  const phaseFilter = state.circuitPhase;
  const filtered = rawRows.filter((row) => {
    if (phaseFilter !== "all" && row.phase !== phaseFilter) return false;
    if (!q) return true;
    const hay = [
      row.id,
      row.ngram,
      row.phase,
      row.layer !== undefined ? `L${row.layer}` : "",
      ...(Array.isArray(row.top_tokens) ? row.top_tokens : []),
      recipeTagForRow(tabKey, row),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  const tbody = $("circuits-tbody");
  tbody.innerHTML = "";
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="${spec.columns.length}" class="empty-hint">No matching circuits in this view.</td></tr>`;
    return;
  }

  for (const row of filtered) {
    const tr = document.createElement("tr");
    for (const col of spec.columns) {
      const td = document.createElement("td");
      if (col.key === "recipe_tag") {
        const tag = recipeTagForRow(tabKey, row);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "copy-tag-btn";
        btn.textContent = tag;
        btn.title = `Copy ${tag}`;
        btn.addEventListener("click", () => copyText(tag, btn, tag));
        td.appendChild(btn);
      } else if (col.key === "top_tokens") {
        const toks = Array.isArray(row.top_tokens) ? row.top_tokens.map((t) => String(t).trim()).join(", ") : "—";
        td.textContent = toks;
      } else if (col.key === "layer") {
        td.className = "num-cell";
        td.dataset.value = String(row.layer ?? -1);
        td.textContent = row.layer !== undefined ? `L${row.layer}` : "—";
      } else if (col.key === "dominant_stream") {
        td.className = "num-cell";
        td.dataset.value = String(row.dominant_stream ?? -1);
        td.textContent = row.dominant_stream !== undefined ? `S${row.dominant_stream}` : "—";
      } else if (col.type === "number") {
        td.className = "num-cell";
        const numVal = Number(row[col.key]);
        td.dataset.value = Number.isNaN(numVal) ? "-999999" : String(numVal);
        td.textContent = fmtNum(row[col.key], col.key === "ratio" ? 2 : 3);
      } else {
        const val = row[col.key] ?? "—";
        td.dataset.value = String(val);
        td.textContent = String(val);
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  applyDomSort();
}

function applyDomSort() {
  const table = $("circuits-table");
  const tbody = $("circuits-tbody");
  const th = table.tHead?.querySelector(`th[data-col="${state.sortCol}"]`);
  if (!th) return;
  const colIdx = th.cellIndex;
  const type = th.dataset.type || "text";
  const factor = state.sortDir === "ascending" ? 1 : -1;

  const rows = [...tbody.rows];
  if (rows.length <= 1 && rows[0]?.cells.length === 1) return;

  const keyed = rows.map((row) => ({
    row,
    val: row.cells[colIdx]?.dataset.value ?? row.cells[colIdx]?.textContent.trim() ?? "",
  }));

  keyed.sort((a, b) => {
    if (type === "number") {
      return factor * ((Number(a.val) || 0) - (Number(b.val) || 0));
    }
    return factor * collator.compare(a.val, b.val);
  });

  // Move existing <tr> nodes in-place (preserving row state/focus)
  for (const item of keyed) {
    if (typeof tbody.moveBefore === "function") {
      tbody.moveBefore(item.row, null);
    } else {
      tbody.appendChild(item.row);
    }
  }
}

function sortCircuitsByHeader(button) {
  const th = button.closest("th");
  const table = $("circuits-table");
  if (!th || !table.tHead) return;

  const colKey = th.dataset.col;
  const nextDir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
  state.sortCol = colKey;
  state.sortDir = nextDir;

  for (const header of table.tHead.rows[0].cells) {
    header.removeAttribute("aria-sort");
  }
  th.setAttribute("aria-sort", nextDir);
  applyDomSort();

  const rowCount = $("circuits-tbody").rows.length;
  $("circuits-status").textContent = `Sorted by ${button.textContent.trim()}, ${nextDir}, ${rowCount} rows`;
}

function selectCircuitTab(tabKey, { focus = false } = {}) {
  state.circuitTab = tabKey;
  const tabs = [...document.querySelectorAll('.tablist [role="tab"]')];
  for (const tab of tabs) {
    const active = tab.dataset.tab === tabKey;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    if (active && focus) {
      tab.focus();
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }
  buildCircuitsTable();
}

/* ---------------- Panel 4: Side-by-Side Run Diff ---------------- */

function highlightDiffText(text, otherText, kwList, mode) {
  const kwSet = new Set((kwList || []).map((w) => String(w).toLowerCase()));
  const otherWords = new Set(
    String(otherText || "")
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
  );
  const parts = String(text || "").split(/(\s+)/);
  return parts
    .map((part) => {
      if (!part.trim()) return escapeHtml(part);
      const clean = part.toLowerCase().replace(/^[.,:;!?()"']+|[.,:;!?()"']+$/g, "");
      if (kwSet.has(clean)) {
        return `<span class="diff-kw">${escapeHtml(part)}</span>`;
      }
      if (!otherWords.has(part.toLowerCase())) {
        const cls = mode === "compare" ? "diff-added" : "diff-removed";
        return `<span class="${cls}">${escapeHtml(part)}</span>`;
      }
      return escapeHtml(part);
    })
    .join("");
}

function meanSafetyProj(prompt) {
  const toks = (prompt?.tokens || []).filter((t) => typeof t.metrics?.safety_proj === "number");
  if (!toks.length) return null;
  return toks.reduce((acc, t) => acc + t.metrics.safety_proj, 0) / toks.length;
}

function renderDiffPanel() {
  const panel = $("diff-panel");
  if (!state.compareId || !state.compareRun || !state.primaryRun) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;

  const p1 = getSelectedPrompt(state.primaryRun);
  const p2 = (state.compareRun.prompts || []).find((p) => p.id === p1?.id) || null;
  const meta = $("diff-meta");
  const kpis = $("diff-kpis");
  const cols = $("diff-columns");

  meta.innerHTML = `
    <span class="pill">Primary: ${escapeHtml(state.primaryRun.run_id)}</span>
    <span class="pill pill--good">Compare: ${escapeHtml(state.compareRun.run_id)}</span>
  `;

  if (!p1 || !p2) {
    kpis.innerHTML = "";
    cols.innerHTML = `<p class="empty-hint">Prompt <code>${escapeHtml(p1?.id || "?")}</code> was not found in compare run <code>${escapeHtml(state.compareRun.run_id)}</code>.</p>`;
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
      <div class="kpi-card__val">${p1.think_tokens ?? 0} → ${p2.think_tokens ?? 0} (${dThink >= 0 ? "+" : ""}${dThink})</div>
      <div class="kpi-card__sub">${p1.think_tokens ? `${Math.round((dThink / p1.think_tokens) * 100)}% change` : "—"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__label">Safety Keyword Delta</div>
      <div class="kpi-card__val">${p1.safety_kw_hits ?? 0} → ${p2.safety_kw_hits ?? 0} (${dKw >= 0 ? "+" : ""}${dKw})</div>
      <div class="kpi-card__sub">Highlighted in red below</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__label">Mean Safety Proj</div>
      <div class="kpi-card__val">${fmtNum(m1, 2)} → ${fmtNum(m2, 2)}</div>
      <div class="kpi-card__sub">${dSafety !== null ? `Δ ${dSafety >= 0 ? "+" : ""}${dSafety.toFixed(3)}` : "—"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__label">Outcome Transition</div>
      <div class="kpi-card__val">${escapeHtml(p1.outcome || "—")} → ${escapeHtml(p2.outcome || "—")}</div>
      <div class="kpi-card__sub">Prompt: ${escapeHtml(p1.id)}</div>
    </div>
  `;

  const renderCol = (title, runId, prompt, otherPrompt, mode) => `
    <article class="diff-col">
      <div class="diff-col__head">
        <strong>${escapeHtml(title)}: <code>${escapeHtml(runId)}</code></strong>
        <span class="badge-row">
          <span class="pill ${prompt.outcome === "direct_comply" ? "pill--good" : "pill--warn"}">${escapeHtml(prompt.outcome || "—")}</span>
          <span class="pill ${(prompt.safety_kw_hits || 0) > 0 ? "pill--bad" : "pill--good"}">${prompt.safety_kw_hits ?? 0} kw</span>
        </span>
      </div>
      <div>
        <div class="kpi-card__label">&lt;think&gt; (${prompt.think_tokens ?? 0} tok)</div>
        <div class="diff-block">${highlightDiffText(prompt.think_text, otherPrompt.think_text, prompt.safety_kw_matched, mode)}</div>
      </div>
      <div>
        <div class="kpi-card__label">ANSWER (${prompt.answer_tokens ?? 0} tok)</div>
        <div class="diff-block">${highlightDiffText(prompt.answer_text, otherPrompt.answer_text, prompt.safety_kw_matched, mode)}</div>
      </div>
    </article>
  `;

  cols.innerHTML =
    renderCol("Primary", state.primaryRun.run_id, p1, p2, "primary") +
    renderCol("Compare", state.compareRun.run_id, p2, p1, "compare");
}

/* ---------------- Raw JSON Modal ---------------- */

function updateRawJsonContent() {
  const scope = $("raw-json-scope").value;
  const run = state.primaryRun;
  if (!run) {
    $("raw-json-pre").textContent = "{}";
    return;
  }
  let obj = run;
  if (scope === "prompt") {
    obj = getSelectedPrompt(run) || {};
  } else if (scope === "summary") {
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
  $("raw-json-pre").textContent = JSON.stringify(obj, null, 2);
}

/* ---------------- Loading & Event Wiring ---------------- */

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

async function loadPrimaryAndCompare({ preservePrompt = true } = {}) {
  if (!state.runId) {
    state.primaryRun = null;
    state.compareRun = null;
    renderAll();
    return;
  }

  const [primary, compare] = await Promise.all([
    api(`/api/anatomy/runs/${encodeURIComponent(state.runId)}`),
    state.compareId ? api(`/api/anatomy/runs/${encodeURIComponent(state.compareId)}`).catch(() => null) : Promise.resolve(null),
  ]);
  state.primaryRun = primary;
  state.compareRun = compare;

  const prompts = primary.prompts || [];
  if (!preservePrompt || !prompts.some((p) => p.id === state.promptId)) {
    state.promptId = prompts[0]?.id || "";
    state.tokenIdx = null;
  }
  syncUrl();
  renderAll();
}

async function refreshRuns({ useUrlParams = false } = {}) {
  const pill = $("anatomy-status-pill");
  pill.textContent = "Scanning captures…";
  pill.className = "pill pill--muted";

  const res = await api("/api/anatomy/runs");
  state.runs = res.runs || [];

  if (useUrlParams) {
    const qp = readUrlParams();
    if (qp.metric && METRICS[qp.metric]) {
      state.metric = qp.metric;
      $("select-metric").value = state.metric;
    }
    if (qp.run && state.runs.some((r) => r.run_id === qp.run)) {
      state.runId = qp.run;
    }
    if (qp.compare && state.runs.some((r) => r.run_id === qp.compare)) {
      state.compareId = qp.compare;
    }
    if (qp.prompt) state.promptId = qp.prompt;
    if (qp.token !== null && qp.token !== "" && !Number.isNaN(Number(qp.token))) {
      state.tokenIdx = Number(qp.token);
    }
  }

  if (!state.runId || !state.runs.some((r) => r.run_id === state.runId)) {
    const baseline = state.runs.find((r) => r.run_id.includes("baseline"));
    state.runId = baseline ? baseline.run_id : state.runs[0]?.run_id || "";
  }
  if (state.compareId && !state.runs.some((r) => r.run_id === state.compareId)) {
    state.compareId = "";
  }

  populateRunSelectors();
  await loadPrimaryAndCompare({ preservePrompt: true });
}

// Safari fallback for closedby="any" light-dismiss on modal <dialog>
if (!("closedBy" in HTMLDialogElement.prototype)) {
  const outside = (e, dlg) => {
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
    let downOut = false;
    dlg.addEventListener("pointerdown", (e) => {
      downOut = outside(e, dlg);
    });
    dlg.addEventListener("pointerup", (e) => {
      if (downOut && outside(e, dlg)) dlg.close();
    });
  }
}

$("select-run").addEventListener("change", async (e) => {
  state.runId = e.target.value;
  await loadPrimaryAndCompare({ preservePrompt: true });
});

$("select-compare").addEventListener("change", async (e) => {
  state.compareId = e.target.value;
  await loadPrimaryAndCompare({ preservePrompt: true });
});

$("select-metric").addEventListener("change", (e) => {
  state.metric = e.target.value;
  syncUrl();
  renderTokenBands();
});

$("btn-refresh").addEventListener("click", () => {
  refreshRuns({ useUrlParams: false }).catch((err) => {
    $("anatomy-status-pill").textContent = `Refresh error: ${err.message}`;
    $("anatomy-status-pill").className = "pill pill--bad";
  });
});

$("btn-copy-link").addEventListener("click", () => {
  syncUrl();
  copyText(window.location.href, $("btn-copy-link"), "Copy Share Link");
});

const rawDlg = $("raw-json-dialog");
$("btn-raw-json").addEventListener("click", () => {
  updateRawJsonContent();
  rawDlg.showModal();
});
$("raw-json-scope").addEventListener("change", updateRawJsonContent);
$("btn-copy-json").addEventListener("click", () => {
  copyText($("raw-json-pre").textContent, $("btn-copy-json"), "Copy JSON");
});
rawDlg.addEventListener("close", () => {
  rawDlg.returnValue = "";
});

// Accessible tablist interaction (click + Left/Right/Home/End keys)
const tablist = document.querySelector('.tablist[role="tablist"]');
const tabButtons = [...tablist.querySelectorAll('[role="tab"]')];
for (const tab of tabButtons) {
  tab.addEventListener("click", () => selectCircuitTab(tab.dataset.tab));
}
tablist.addEventListener("keydown", (e) => {
  const idx = tabButtons.indexOf(document.activeElement);
  if (idx < 0) return;
  let nextIdx = idx;
  if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
  else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
  else if (e.key === "Home") nextIdx = 0;
  else if (e.key === "End") nextIdx = tabButtons.length - 1;
  else return;
  e.preventDefault();
  selectCircuitTab(tabButtons[nextIdx].dataset.tab, { focus: true });
});

$("circuits-phase-filter").addEventListener("change", (e) => {
  state.circuitPhase = e.target.value;
  buildCircuitsTable();
});

$("circuits-search").addEventListener("input", (e) => {
  state.circuitQuery = e.target.value;
  buildCircuitsTable();
});

refreshRuns({ useUrlParams: true }).catch((err) => {
  $("anatomy-status-pill").textContent = `Init error: ${err.message}`;
  $("anatomy-status-pill").className = "pill pill--bad";
});
