---
name: reasoned-concise
external_key: bundled:reasoned-concise
description: "Short, guarded reasoning for everyday analysis without runaway scratchpads. Caps thinking at 384 tokens (graceful sentence close) with loop guard on, and forces presence_penalty 0.0, the thinking-mode value on the Qwen 3.8 and Qwen 4 model cards."
tags:
  - reasoning
  - balanced
params:
  enable_thinking: true
  presence_penalty: 0.0
  reasoning_effort: low
  temperature: 0.8
  thinking_budget_tokens: 384
  thinking_loop_guard: standard
---
