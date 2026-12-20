# scripts/ and apps/

- `rich` (batch-labeler): square brackets in dynamic text are markup and vanish silently. Wrap model output, filenames, paths, and prompts in `Text(...)` or `rich.markup.escape()`.
- `apps/batch-labeler` speaks `/v1/messages`; `tests/contract/test_batch_labeler_wire.py` pins its payload/parser against server schemas.
- Separate venvs (`cd` first): `batch-labeler` (`uv sync --dev`).
- `llama-server` build flags and rationale: `scripts/README.md`.
