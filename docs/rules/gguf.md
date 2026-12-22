# gguf and llama-server

## Templates

- `llama-server` runs `--jinja` with reasoning pre-split (`template_info()` is `None`; parsers pass through, never re-parse). Chat spawns pass `--no-chat-input-special` unless `extra_args` overrides it.
- 4-rung template ladder at spawn: explicit `chat_template_path` (`--chat-template-file`) > `chat_template.heylook.jinja` > `chat_template.jinja` sidecar > embedded GGUF template. `use_sidecar_chat_template = false` skips the sidecar only (not operator override). `chat_template_source` is MLX-only.
- Template settings are `requires_reload`. Per-request levers: `thinking`, `reasoning_effort` (sent as `chat_template_kwargs`; `/v1/messages` refuses `chat_template_kwargs` with 422).
- `llama-server` uses llama.cpp's `common/jinja`, not Python jinja2 (missing methods 500 only when reached). `chat_template_files.llama_engine_gaps` warns statically (`LLAMA_JINJA_METHODS` pinned to build). Ask before overriding a sidecar with `chat_template.heylook.jinja`.

## Context, memory & errors

- `-fa` defaults ON (`effective_flash_attn` shared by spawn and report; `auto` is an explicit device probe).
- Prompt cache & checkpoints (shared by spawn and `gguf_describe`): unset `cache_ram_mb` auto-sizes `-cram` (`_auto_cache_ram_mb`); `checkpoint_min_step_decision` defaults to `256` on `hybrid_recurrent`/`sliding_window`; `cache_reuse_decision` defaults to `256` on text-only `full_attention`, `not_applicable` on multimodal or `hybrid_recurrent`/`sliding_window`.
- `ctx_size` absent -> `-c 0` (training context + `--fit`). `engine.context.length` is GGUF header ceiling; `.running` is `/props` at ready. Always send `max_tokens` (server default is unlimited); `-np 1` is our choice.
- Micro-batch (`n_ubatch` unset): `-ub 2048` when headroom clears `ram_fit.THIN_HEADROOM_GB`, else inherits 512. KV cache stays `f16` by default. `scripts/gpu_wired_limit.sh` raises `iogpu.wired_limit_mb`.
- Non-causal image projectors (`NON_CAUSAL_IMAGE_PROJECTORS`): spawn passes `--image-max-tokens` = effective micro-batch when projector default exceeds it.
- `llama-server` cannot clear its prompt cache in place (slot erase needs `--slot-save-path`, and `-cram` would refill it): `CACHE_CLEARED_BY_UNLOAD`.
- A stream that ends without `finish_reason` or `[DONE]` raises unless the client stopped it. Mid-stream `data: {"error":...}` raises; Metal `"Compute error."` messages include headroom and sysctl hint.
- Spawn sets `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` = `METAL_RESIDENCY_KEEP_ALIVE_S` (distinct from idle unload; never derive from idle threshold or overflow `atomic_int` 5ms tick range).
- `ram_fit` sizes GGUF by file bytes (owner call; use explicit `n_ubatch` if host-side tables trigger false warnings).

## Speculative decoding & build

- Spec decode is ON when discovery pairs a drafter (`ModelImporter._pick_spec`: sidecar, `MTP/` subfolder, built-in `draft-mtp` via `spec_type_from_gguf`, or sibling folder). Disable via `unset = ["draft_model_path", "spec_type"]` in `model.heylook.toml` (recommended with LoRA).
- `draft_model_path` is the switch (`-md`); pin `spec_type` only when llama.cpp cannot infer it (built-in head, sharded drafter, eagle3).
- `_drop_drafter_if_short` drops the drafter if only target fits live RAM. On load exit with drafter, `load_model` retries once without it and caches `(drafter, binary)` in `_UNLOADABLE_DRAFTERS`.
- Measure spec decode away from temp 0 with matched prompt/cache/sampling; tune `spec_draft_n_max` + `spec_draft_p_min` together.
- Build `llama-server` only via `scripts/build_llama.py` (never touches `pyproject.toml`/`uv.lock`). `server_binary`/`$HEYLOOK_LLAMA_SERVER` warn per spawn. `llama-fit-params` refuses `--mmproj`.

Why and history: [sharp_edges/gguf.md](../architecture/sharp_edges/gguf.md).
