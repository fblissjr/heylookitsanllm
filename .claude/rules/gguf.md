---
paths:
  - "src/heylook_llm/providers/{llama_server_provider,gguf_describe,llama_cache_witness}.py"
  - "src/heylook_llm/{gguf_metadata,ram_fit}.py"
  - "scripts/{build_llama,gguf_probe,convert_gguf,ram_report}.py"
  - "scripts/gpu_wired_limit.sh"
  - "heylook.toml"
---

# gguf and llama-server

## Templates

- `llama-server` runs `--jinja` with reasoning pre-split (`template_info()` is `None`, routing heylook parsers to pass-through; never re-parse). Chat spawns pass `--no-chat-input-special` by default unless `extra_args` overrides it.
- Four-rung template ladder resolved and logged at spawn: explicit `chat_template_path` (`--chat-template-file`) > `chat_template.heylook.jinja` > `chat_template.jinja` sidecar > embedded GGUF template. `use_sidecar_chat_template = false` skips the sidecar (never the operator override). `chat_template_source` is MLX-only.
- All template settings are `requires_reload`. Per-request levers are `thinking` and `reasoning_effort` (sent as `chat_template_kwargs`; `/v1/messages` refuses `chat_template_kwargs` with 422).
- `llama-server` uses llama.cpp's `common/jinja`, not Python jinja2 (lacks some Python string methods; missing calls 500 only when reached). `chat_template_files.llama_engine_gaps` warns statically (`LLAMA_JINJA_METHODS` pinned by `test_jinja_method_table_matches_the_build`). Ask before overriding a `chat_template.jinja` sidecar with `chat_template.heylook.jinja`.

## Context, memory & errors

- `-fa` defaults ON (`effective_flash_attn` shared by spawn and report; `flash_attn_setting` always populates `auto = "on"`). `auto` is an explicit value (device probe).
- Prompt cache & checkpoints (shared by spawn and `gguf_describe`): unset `cache_ram_mb` auto-sizes `-cram` from headroom (`_auto_cache_ram_mb`); `checkpoint_min_step_decision` defaults to `256` on `hybrid_recurrent`/`sliding_window`; `cache_reuse_decision` defaults to `256` on text-only `full_attention` and `not_applicable` on multimodal or `hybrid_recurrent`/`sliding_window`.
- `ctx_size` absent -> `-c 0` (training context + `--fit`). `engine.context.length` is the GGUF header ceiling; `.running` is `/props` at ready. Always send `max_tokens` (llama-server default is unlimited); `-np 1` is our choice.
- Micro-batch (`n_ubatch` unset): spawns `-ub 2048` when headroom clears `ram_fit.THIN_HEADROOM_GB`, else inherits 512. KV cache stays `f16` by default. `scripts/gpu_wired_limit.sh` raises `iogpu.wired_limit_mb`.
- Non-causal image projectors (`NON_CAUSAL_IMAGE_PROJECTORS`, pinned by `test_non_causal_table_matches_the_build`): spawn passes `--image-max-tokens` = effective micro-batch when the projector's default exceeds it.
- Mid-stream `data: {"error":...}` raises; Metal `"Compute error."` messages include headroom and sysctl hint.
- Spawn sets `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` = `METAL_RESIDENCY_KEEP_ALIVE_S` (distinct from heylook's idle unload; never derive from idle threshold or overflow `atomic_int` 5ms tick range).
- `ram_fit` sizes GGUF by file bytes (owner call: not rewired to `llama-fit-params`; use explicit `n_ubatch` when host-side tables cause false warnings).

## Speculative decoding & build

- Spec decode is ON by default whenever discovery pairs a drafter (`ModelImporter._pick_spec`: sidecar drafter, `MTP/` subfolder, built-in `draft-mtp` via `gguf_metadata.spec_type_from_gguf` pinned by `test_spec_rule_matches_the_build`, or sibling folder). Off switch: `unset = ["draft_model_path", "spec_type"]` in `model.heylook.toml` (recommended when using LoRA).
- `draft_model_path` is the switch (`-md`); `spec_type` is pinned only when llama.cpp cannot infer it (built-in head, sharded drafter, eagle3).
- At spawn, `_drop_drafter_if_short` drops the drafter if target-only fits live reclaimable RAM while target+drafter does not. If llama-server exits during load with a drafter, `load_model` retries once without it and caches `(drafter, binary)` in `_UNLOADABLE_DRAFTERS`.
- Measuring spec decode: never at temp 0, match all prompt/cache/sampling controls, tune `spec_draft_n_max` + `spec_draft_p_min` together.
- `llama-server` is built only by `scripts/build_llama.py` (newest `b<N>` tag by default, never touches `pyproject.toml`/`uv.lock`). `server_binary`/`$HEYLOOK_LLAMA_SERVER` warn on every spawn. `llama-fit-params` refuses `--mmproj`.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "gguf and llama-server".
