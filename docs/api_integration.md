# Integrating with heylook as an API provider

External-client integration guide for `heylookitsanllm`, split by topic so agents and integrators only load the section they need. Live JSON schemas are at `/openapi.json`; the authoritative wire contract is [api_contract.md](./api_contract.md).

| Sheet | Covers |
|---|---|
| [discovery_and_wire.md](./api_integration/discovery_and_wire.md) | §1 Discovery (three surfaces), §2 The wire |
| [messages_call.md](./api_integration/messages_call.md) | §3 Calling `/v1/messages` (blocks, images/video, cache warming, knobs, tools, stop sequences) |
| [streaming_errors_auth.md](./api_integration/streaming_errors_auth.md) | §4 Streaming SSE, §5 Errors, §6 Auth & request cancellation, §7 Coming from Gemini, §8 Before you ship |
| [audio_and_embeddings.md](./api_integration/audio_and_embeddings.md) | §10 Embeddings (`/v1/embeddings`), §11 Audio (STT, streaming TTS, Named Voices) |
| [routes_and_differences.md](./api_integration/routes_and_differences.md) | §9 Complete route catalog by audience, §12 Parallel residency pools, differences from Anthropic's Messages API, further reading |
