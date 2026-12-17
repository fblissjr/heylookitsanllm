# Persistent TODOs

Small, actionable standalone items read at session start. Parked ideas and older items live in [BACKLOG.md](./BACKLOG.md); active multi-day workstreams live in [CURRENT.md](./CURRENT.md) (`docs/project/active/`).

## Active Items

- [ ] **Evaluate `vllm-metal #1476` JIT GDN decode / `Conv1d [linear_attn]` fusion on Qwen4.** Cleared the `scripts/mlx_profile.py` share gate on `Qwen4-35B-A3B-MLX-8bit` (`data/perf/profile_Qwen4-35B-A3B-MLX-8bit_20261216-134718.json`); benchmark against native `PATCH_NATIVE_GDN` via `scripts/perf_ab.py` before carrying any new kernel.
