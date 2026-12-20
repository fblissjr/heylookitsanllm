# Bundled Creative Chat Templates

Generated and validated by `scripts/chat_templates.py`. Do not hand-edit
individual `.jinja` files; edit the spec/builder in `scripts/chat_templates.py`
and run `uv run python scripts/chat_templates.py build`.

These variants appear automatically in **Models -> Configure -> Chat template**
for matching checkpoints, or install one directly:

```sh
uv run python scripts/chat_templates.py install <model-dir> <family>/<variant>
```

## `muse_glimmer_1_5` -- Muse Glimmer 1.5

| Variant | What it changes |
| :--- | :--- |
| `01-clean-toggle.jinja` | Clean baseline: no identity/dates/tools/commentary, real Off + to=user prefill, preserve_thinking=true. |
| `02-verbatim-strength.jinja` | Free-text strength box: accepts low/medium/high/xhigh or any raw number (0, 2, 12, 48, 512), preserve_thinking=true. |
| `03-simulator-frame.jinja` | Same as 01, with "You are a simulator." ahead of your system prompt. |
| `04-pure-diegetic.jinja` | Same as 01, defaulting preserve_thinking=false (prose-only history; cache miss after thinking). |
| `05-bare-minimal.jinja` | Zero default persona and zero recipient prose; system prompt owns 100% of slot (+ strength when on). |
| `06-direct-prefill.jinja` | Always-direct prose: no thinking controls, no reasoning history, always prefills to=user<|message|>. |
| `07-meta-lite.jinja` | A/B control: keeps Meta identity + recipient phrasing (no commentary/tools/dates), adds Off toggle. |

## `muse_glimmer_1_0` -- Muse Glimmer 1.0

| Variant | What it changes |
| :--- | :--- |
| `01-clean-toggle.jinja` | Clean baseline: no identity/dates/tools, Off toggle + verbatim reasoning_strength, preserve_thinking=true. |
| `02-pure-diegetic.jinja` | Same as 01, defaulting preserve_thinking=false (prose-only multi-turn history). |
| `03-direct-prefill.jinja` | Always-direct prose: no thinking controls, no reasoning history, always prefills to=user<|message|>. |

## `gemma4` -- Gemma 4 (26B-A4B MoE & 31B Dense)

| Variant | What it changes |
| :--- | :--- |
| `01-clean-creative.jinja` | De-tooled canonical Gemma 4: safe block system content, thinking toggle, empty thought prefill when off. |
| `02-preserve-thinking.jinja` | Same as 01, but replays prior turns' thought channels across user turns. |
| `03-direct-prefill.jinja` | Always-off direct prose (no thinking UI): keeps Gemma 4's empty thought-channel prefill. |
| `04-bare-direct.jinja` | Always-off bare <|turn>model\n (no empty thought prefill); A/B against 03 for voice/Loom. |

## `qwen4` -- Qwen 4 (35B-A3B MoE)

| Variant | What it changes |
| :--- | :--- |
| `01-clean-creative.jinja` | De-tooled Qwen 4: defaults to 'low' instead of 'high', keeps system_media + preserve_thinking=true. |
| `02-drop-old-thinking.jinja` | Same as 01, with preserve_thinking=false (drops prior turns' <think> traces). |
| `03-direct-only.jinja` | Always-off direct prose: emits effort='off' header, prefills <think></think>, drops prior thoughts. |
| `04-no-effort-direct.jinja` | Zero-header direct prose: omits the effort system turn completely; A/B against 03. |

## `qwen3_8` -- Qwen 3.8 (27B / Swift-1.5 / Coletti GGUF)

| Variant | What it changes |
| :--- | :--- |
| `01-clean-medium.jinja` | De-tooled Qwen 3.8 (no /slash auto-tools): defaults to silent 'medium', keeps preserve_thinking=true. |
| `02-drop-old-thinking.jinja` | Same as 01, with preserve_thinking=false (drops prior turns' <think> traces). |
| `03-medium-concise.jinja` | Same as 01, adding explicit concise prose guidance when reasoning_effort='medium'. |
| `04-direct-only.jinja` | Always-off direct prose: no thinking controls, no prior thoughts, prefills <think>\n\n</think>\n\n. |
