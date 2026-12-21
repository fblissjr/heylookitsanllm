---
name: creative-storyteller-capped
external_key: bundled:creative-storyteller-capped
description: "Plots scene beats briefly (low effort, 384-token cap) without letting CoT drain prose warmth. Keeps presence_penalty unset (leaving Qwen's thinking-mode default intact) and applies deterministic, reply-only SS_XTC on MLX (coin-flip XTC on GGUF, which also applies inside thinking)."
tags:
  - creative
  - rp
  - plotted
params:
  enable_thinking: true
  min_p: 0.05
  reasoning_effort: low
  temperature: 1.08
  thinking_budget_tokens: 384
  thinking_loop_guard: standard
  top_k: 0
  top_p: 1.0
  xtc_probability: 0.5
  xtc_threshold: 0.1
---
