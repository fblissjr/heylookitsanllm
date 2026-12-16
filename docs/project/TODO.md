# Persistent TODOs

Small, actionable standalone items read at session start. Parked ideas and older items live in [BACKLOG.md](./BACKLOG.md); active multi-day workstreams live in [CURRENT.md](./CURRENT.md) (`docs/project/active/`).

## Active Items

- [ ] **Live 2-Mac speculative benchmark (`scripts/perf_ab.py`).** Run a clean `perf_ab.py` comparison on a 2-Mac pipelined model with and without its MTP/DFlash drafter and record in `data/perf/`.
- [ ] **Evaluate `vllm-metal #1476` JIT GDN decode / `Conv1d [linear_attn]` fusion on Qwen4.** Cleared the `scripts/mlx_profile.py` share gate on `Qwen4-35B-A3B-MLX-8bit` (`data/perf/profile_Qwen4-35B-A3B-MLX-8bit_20261216-134718.json`); benchmark against native `PATCH_NATIVE_GDN` via `scripts/perf_ab.py` before carrying any new kernel.
- [ ] **Optional QoL — Per-request prefix-cache bypass (`cache_prompt: false`, `omlx #6430`).** Wire a clean cold-prefill bypass through `ChatRequest` -> `vlm_engine` -> `b1_runner` without clearing `PrefixCacheStore`.
