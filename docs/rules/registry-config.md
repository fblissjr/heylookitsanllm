# Model registry and heylook.toml

- `heylook.toml` is override-only (`model_registry.py`): folders under `[scan].folders` are served with derived defaults merged at load (`ModelRouter._load_config`), never written back to `heylook.toml`. Explicit `[[models]]` entries always win; discovery only adds. Match models by resolved `model_path` (`.resolve()`), never by id.
- Per-model settings live in `model.heylook.toml` (`model_importer.SIDECAR_FILENAME`): provider-config fields by name, `unset = [...]` to drop derived fields, relative `*_path` resolved against the folder. `model_path` and `id` are not settable. Invalid sidecars reject only that model (`scan().failed`).
- **Read-only mode (`HEYLOOK_READONLY_MODEL_CONFIG`):** Only the daily server writes model settings. Every other launcher sets this env var; every writer (`_write_toml`, template override write/remove, future `model.heylook.toml` writers) calls `model_registry.refuse_if_readonly` -> 409. Model folders are shared across instances; worktree copies don't isolate them.
- Discovery is best-effort (failing scans log and drop; missing folder = failure). `AppConfig` is `model_registry.served` and nothing else.
- Admin edits (`update_config`) to discovered models write `model.heylook.toml` (validate full effective config first; `null` drops to derived; empty file deleted). Reads never write. Stop serving a discovered model by moving it out of the scan folder.
- **Explicit entry trap:** receives NONE of discovery's derived fields. Run `scripts/served_diff.py --against <candidate>` (or `--prune`) before adding a field to an explicit entry so you don't silently strip capabilities.
- Router keeps `max_loaded_models=1` by default (LRU evict, pin, `idle_unload_seconds` / `unload_after_idle_seconds`).
- Every provider-config field declares `json_schema_extra={"effect": ...}` (`config.EFFECT_CLASSES`); reload set and `/v1/admin/model-options` derive from it.
- Config invariants ([backend_core.md §4](../wiki/backend_core.md#4-configuration-engine--toml-comment-preservation)): `reload_config()` pushes `per_request` defaults into loaded providers; admin responses serialize with `exclude_unset` (validators assigning derived fields must restore `__pydantic_fields_set__`); `stale_reload_fields` is server-derived.
- `toml_comments.py`: comments survive only while their anchor is unchanged; comments on patched values drop deliberately. `tomli_w` is authoritative; `tomlkit` is read-only. Never graft comments into a tomlkit document.
- Pydantic `Field` defaults must use keyword form (`Field(default=None, ...)`, never `Field(None, ...)`).

Why and history: [sharp_edges/api-and-store.md#model-registry-and-config](../architecture/sharp_edges/api-and-store.md#model-registry-and-config).
