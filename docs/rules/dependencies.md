# Dependencies

- `pyproject.toml` is hand-maintained. Root venv: plain `uv sync` (dev tooling is in the default `dev` group; `--no-dev` for runtime only). Updates: `uv lock --upgrade[-package X]` + `uv sync`.
- Public `pyproject.toml` and `uv.lock` stay on clean PyPI releases (`mlx >= 0.33.0`, `mlx-metal >= 0.33.0`, `opencv-python`, `jinja2`, `transformers`; zero external git SHAs; neither `mlx-vlm` nor `mlx-lm` is a dependency). Bleeding-edge upstream builds live outside the repo under `~/.heylook/`:
  - `llama.cpp`: `scripts/build_llama.py` -> `~/.heylook/llama.cpp/`
  - MLX stack: `scripts/build_mlx.py` -> `~/.heylook/mlx/overlay` and `~/.heylook/overlays/<pkg>` (relocatable via `$HEYLOOK_OVERLAYS_DIR`)
- `src/heylook_llm/mlx_overlay.py` (`activate_all_overlays()`, wired into `server.py`, `scripts/mlx_pipeline_worker.py`, `scripts/vlm_parity_probe.py`, `scripts/perf_ab.py`) auto-discovers overlays before imports, standing down on ABI mismatch or when `.venv` PyPI is strictly newer. `$HEYLOOK_OVERLAYS=0` disables all; `$HEYLOOK_MLX_OVERLAY` / `$HEYLOOK_<PKG>_OVERLAY` override one package.
- `scripts/guard_stable_channel.sh` blocks external `git` sources, local paths, and `latest` overrides in staged `pyproject.toml` / `uv.lock` unless `HEYLOOK_ALLOW_CHANNEL_COMMIT=1` is set.
- Check upstream `ml-explore` (`mlx`, `mlx-lm`) and `llama.cpp` before writing custom kernels or workarounds, verify breakage first, and pull + compile fresh local upstream builds (`uv run scripts/build_mlx.py`, `uv run scripts/build_llama.py`) as standard practice whenever landing upstream kernel or runtime work.

Why and history: [sharp_edges/repo-and-tests.md#engine-pins-and-dependencies](../architecture/sharp_edges/repo-and-tests.md#engine-pins-and-dependencies).
