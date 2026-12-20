---
name: vision-extract-direct
external_key: bundled:vision-extract-direct
description: "Single-turn multimodal extraction/OCR preset. Skips thinking for fast replies and zero preamble; top_k 20 and temp 0.2 keep labels, colors, and JSON keys exact. Pair with higher soft-token budgets on dense text."
tags:
  - vision
  - ocr
  - json
  - fast
params:
  enable_thinking: false
  presence_penalty: 0.0
  temperature: 0.2
  top_k: 20
  top_p: 0.9
---
