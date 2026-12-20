# Backend API Contract

Authoritative behavioral wire contract for `heylookitsanllm`, split by route group so agents only load the area they touch. Live JSON schemas are served at `/openapi.json`; for an external-client integration guide, see [api_integration.md](./api_integration.md).

| Sheet | Route Prefixes & Topics |
|---|---|
| [messages_and_inference.md](./api_contract/messages_and_inference.md) | Base guards (`AccessGateMiddleware`), continuation/error/default/thinking invariants, `POST /v1/messages`, `POST /v1/cache/warm`, `DELETE /v1/requests/{id}`, `reasoning_effort`, `POST /v1/models/{id}/image-plan` |
| [conversations_and_presets.md](./api_contract/conversations_and_presets.md) | `/v1/conversations/*` store & `POST /v1/conversations/{id}/generate`, `/v1/presets/*` CRUD, resolve, sync, import/export |
| [models_and_engine.md](./api_contract/models_and_engine.md) | `GET /v1/admin/models`, `sampler_defaults`, the `engine` contract (`EngineDescription`), `POST /v1/models/{id}/load` |
| [admin_config_templates_snapshots.md](./api_contract/admin_config_templates_snapshots.md) | Per-model config editing (`model.heylook.toml`, `422` `file_only`, `409` read-only), `/chat-template` override & preview, MLX `/prefix-snapshot` |
| [audio_embeddings_and_ops.md](./api_contract/audio_embeddings_and_ops.md) | `/v1/audio/*`, `/v1/embeddings`, `GET /v1/models`, `/v1/system/metrics`, `/v1/performance/profile/*`, `/v1/data/clear`, `/v1/admin/{reload,storage,config}`, applet APIs, `/v1/capabilities` |
