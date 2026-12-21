# Loom (`/loom`)

`/loom` is `heylookitsanllm`'s spatial multimodal continuation and branching workbench. Unlike chat, it operates as a **non-assistant loom**: you write or roll an opening fragment, attach optional images and spatial reticle pins, fork multiple contrasting continuations sequentially off the same prefix cache, inspect the tree in 2D or side-by-side, and split or branch mid-sentence without breaking prose flow.

Start the server (`heylookllm`) and open **`http://localhost:8000/loom`**.

---

## Workspace layout

### Desktop (`> 768px`)

A slim top bar, a **50/50 resizable split** (drag the center divider `25%`–`75%`, use Left/Right arrows when focused, or double-click to reset to `50%`), and a thin bottom telemetry/stats footer:

- **Top bar**:
  - `Weaves ▾` popover (`Save weave`, `New weave`, `Import .loom.json…`, `Export .loom.json`, `Scratchpad` / `Saved` / `Saved · edited` badge, node count, and saved weaves list) + inline editable weave title.
  - Model selector (automatically excludes embedding and audio-only models) + mode switcher (**Weave** · **Voices** · **Slot**).
  - `Aa / Mono` prose font toggle + shared **Settings** drawer (samplers, presets, system prompt override).
- **Left Pane — Visual Stage + Branch Explorer**:
  - **Visual & Reticle Stage** (docked at the top of the Left Pane): takes **`0px` (hidden)** when no images are attached on the active path. Expands automatically when an image is attached, with a horizontal drag handle and 1-click **Strip** / **Split** / **Full** toggles.
  - **Tree** (default): indented multi-line node tree with collapse/expand toggles (`▾`/`▸`), vertical branch guides, active-path highlight, `★` starring, inline `Fork` / `×` (two-tap `Del?`) actions, and mouse-hover ghost preview of sibling branches.
  - **Canvas**: 2D pan/zoom dot-grid node graph with SVG cubic Bezier edges, active-path highlight, animated dashed edges while streaming, HUD controls (`−`, `100%`, `+`, `Fit`, `Active`), scroll-wheel zoom around the pointer, two-finger pinch-to-zoom and midpoint pan on touchscreens, and double-click to fit.
  - **Compare**: side-by-side sibling cards with `1`/`2`/`3` keycaps, Arm recipe pills, full prose, cache/tok/s telemetry, `★`, **Adopt**, **Reroll**, and two-tap **Delete**. Automatically opens during desktop `Fork ×2`/`×3` runs so siblings stream live next to your document.
  - **`★ N` filter**: appears whenever at least one node is starred; filters Tree, Canvas, and Compare to bookmarked branches (keeping ancestor context readable).
- **Right Pane — Seamless Inline-Flow Document**:
  - Ancestor nodes render as one continuous stream of prose (subtle tone shift, zero forced line breaks on mid-sentence splits) with tiny inline **`⑂N`** fork badges only at branch points (click to jump straight to Compare for that fork).
  - The active node is a directly editable live tail (`contenteditable` plain text) — no separate bottom chat box. Click anywhere on the paper to place your cursor and type.
  - Clicking anywhere inside an **ancestor segment** opens a contextual **Split Bar** with **Split & Fork here**, **Split only**, **Edit segment**, and **Jump here**.
  - Clicking **Split** in the action bar splits the active tail at your current cursor position so you can branch mid-sentence immediately.
  - Hovering any sibling in the Left Pane with a mouse swaps an inline **Ghost Preview** into the prose without changing selection.
  - Empty weaves show three 1-click starters beneath the cursor: **Roll a Seed**, **Spin a Slot**, and **Drop or Attach Image**.
- **Bottom Footer**: live status + active node telemetry (model, prompt cache hit ratio, generation `tok/s`) on the left; `N nodes · M forks · K ★ · P img` and `?` hotkeys dialog on the right.

### Phone companion mode (`<= 768px`)

On narrow viewports, a full-width **`Write` | `Explore (N)`** segmented bar switches cleanly between the Right Pane document and the Left Pane explorer (`display: none` on the hidden pane), preserving `>= 44px` touch targets and the `>= 16px` iOS input anti-zoom floor.

---

## Modes (Substrates)

| Mode | Wire key | Mode strip | What it sends to `POST /v1/messages` |
|---|---|---|---|
| **Weave** | `raw` | Hidden (`0px`) | Trailing-assistant prefill of the active path (`<cmd>cat untitled.txt</cmd>` user framing, or a grounded visual cue when images are present with empty text). If the root is completely empty with no images, pressing Fork auto-runs a seed roll. |
| **Voices** | `voices` | `@speaker` input, detected `@handle` chips, and **Cast from image** (when images exist on path) | Continues multi-speaker `@handle:` dialogue in register. Picking a speaker pre-seeds `\n@handle: `; **Cast from image** prompts 3 fresh `@handles` reacting directly to the attached image(s). |
| **Slot** | `tuple` | 3 lockable `form` / `era` / `tone` slots (`🎲` unlocked / `🔒` locked) + **Spin 🎲** | Rolls a single-quoted dataset shard entry using a **frozen 12-row prefix** (kept byte-identical so `PrefixCacheStore` reuses KV across rolls) plus 3 randomly sampled rotating tail rows to avoid recency bias, then parses out the unfinished prose seed and fills unlocked slots. |

---

## Forking, Arm Recipes & Caching

- **`Fork ×1 / ×2 / ×3`**: when the model advertises `shared_prefix_batch` and the arms share everything but their sampler settings (same model and prompt, no `layer_contrast`), Loom sends one `POST /v1/messages/branches` request that prefills once and decodes the arms together (`canBatchArms` in `runner.js`). Otherwise forks run sequentially against `POST /v1/messages`, so Fork 1 warms `PrefixCacheStore` and `VisionFeatureCache` for Forks 2–3.
- **Arm Recipe pills (`Arm 2`, `Arm 3`)**: when Fork count is `×2` or `×3`, clickable recipe pills appear in the action strip and open native anchored popovers containing:
  - **1-click Arm profiles** (capability-gated to the arm's target model):
    - **Base**: inherits Fork 1's model and Settings drawer params.
    - **Wild**: `temperature: 1.35`, `min_p: 0.08`, `presence_penalty: 0.4` (default for Arm 2).
    - **DoLa**: `layer_contrast: 0.75` (default for Arm 3 when the model advertises `layer_contrast`; falls back to **Sharp** otherwise).
    - **Anti-cliché XTC**: `temperature: 1.05`, `top_p: 1.0`, `top_k: 0`, `min_p: 0.04`, `top_n_sigma: 2.0`, `xtc_probability: 0.65`, `xtc_threshold: 0.1` (shown on every model; speculative drafting stays on).
    - **Sharp**: `temperature: 0.65`, `min_p: 0.05`.
  - **Per-arm overrides**: **Model** (run a second model head-to-head), saved **Preset** (applies its samplers and `system_prompt`), **Temperature**, and **DoLa contrast** (when the model advertises `layer_contrast`).
- **Thinking & depth safety**: continuations default to `thinking: false` unless explicitly enabled in the Settings drawer (in which case model reasoning renders inside a collapsible **Model reasoning** `<details>` above the prose). Seed rolls always force `thinking: false` and strip `reasoning_effort` / `thinking_budget_tokens` to satisfy the `v2.0.316` conflict guard.

---

## Visual Stage & Reticle Pins

- **Attach images**: drag & drop onto the workspace, paste from clipboard (`⌘V` / `Ctrl+V`), or click **`+ Image`**. Images are deduplicated by content hash in `weave.media` and resized via `/js/image-prep.js`.
- **Scene vs Vibe**: click **Scene** / **Vibe** in the stage bar to toggle an image between a literal scene anchor (`scene`) and an atmosphere/style prior (`prior`).
- **Reticle pins (`①`–`⑨`)**: click anywhere on the staged image to drop a numbered pin (click a pin to remove and renumber).
  - With **Crops** checked (default), `/loom` generates tight, pin-marked square crops once per fork burst and appends them after the full frame so every sibling shares identical vision bytes.
  - Click **`Riff on ①`** (tracks the latest pin) to fork specifically from that pinned region.

---

## Persistence (`data/loom.db` & `.loom.json`)

Weaves start as an **in-memory scratchpad** — `/loom` writes nothing to `localStorage` or `IndexedDB`, never autosaves, and never creates `data/loom.db` on reads or startup.

Use **`Weaves ▾`** in the top bar (which shows a quiet `Scratchpad`, `Saved`, or `Saved · edited` status pill) to:
- **Save weave**: explicitly persists the active weave (nodes + deduplicated image blobs) to `data/loom.db` via `PUT /api/applets/loom/weaves/{id}` (creating the SQLite WAL file lazily on first save).
- **Saved weaves**: opens any previously saved weave from `data/loom.db` (guarded by two-tap `Replace?` when the current weave has unsaved edits) or deletes it with two-tap `Del?`.
- **Export `.loom.json`**: downloads the full weave tree and deduplicated image blobs.
- **Import `.loom.json…`**: restores a saved weave after allowlisting base64 raster data URLs (`png`, `jpeg`, `webp`, `gif`, `avif`, `heic`, `heif`; external URLs and SVG are dropped) and filtering prototype-pollution keys (`__proto__`, `constructor`, `prototype`).
- **New weave**: two-tap `armedConfirm` (`New weave?`) whenever the current weave has content.

When `data/loom.db` exists, `/v1/admin/storage` reports its filename, byte size, and weave count under `loom_weaves`.

---

## Keyboard Shortcuts

Press **`?`** (outside editable fields) or click `?` in the footer to open the shared shortcuts sheet.

| Shortcut | Scope | Action |
|---|---|---|
| `⌘/Ctrl + Enter` | Anywhere | Run Fork (works while typing in the live prose tail) |
| `Esc` | Anywhere | Stop active generation, dismiss Split Bar / ancestor editor, or blur the prose tail |
| `1` – `9` | Outside inputs | Adopt sibling branch `#1`–`#9` |
| `[` / `]` | Outside inputs | Cycle previous / next sibling branch |
| `s` | Outside inputs | Star / unstar the active node |
| `t` / `c` / `v` | Outside inputs | Switch Left Pane to **Tree** / **Canvas** / **Compare** |
| `m` | Outside inputs | Toggle prose / monospace typography |
| `?` | Outside inputs | Open keyboard shortcuts modal |

---

## Files & Tests

`Loom` (`#/loom`; `/loom` and `/loom.html` redirect `307` to `/#/loom`) is a zero-build vanilla ES module `keepAlive` canvas applet discovered via [frontend/applets/loom/manifest.json](../frontend/applets/loom/manifest.json) and served by [src/heylook_llm/frontend_static.py](../src/heylook_llm/frontend_static.py) (`/applets/loom/*`). It reuses the shared frontend shell (`core/{applet,drawer,shell}.js`), shared services (`/js/{api,streaming,image-prep,settings,preset-bar,prompt-section,hotkeys,storage}.js`), and `/css/tokens.css` OKLCH tokens:

| Path | Role |
|---|---|
| [frontend/applets/loom/manifest.json](../frontend/applets/loom/manifest.json) | Applet manifest (`group: "create"`, `order: 20`, `layout: "canvas"`, `keepAlive: true`) |
| [frontend/applets/loom/loom.css](../frontend/applets/loom/loom.css) | Scoped (`@layer applet` + `@scope`) spatial 50/50 split, visual stage, Tree/Canvas/Compare, inline prose, native anchored popovers, `@container applet` phone companion mode (100% `tokens.css` variables, zero hardcoded colors) |
| [frontend/applets/loom/weave.js](../frontend/applets/loom/weave.js) | Headless tree model: CRUD, `splitNodeAt`, `deleteSubtree`, media dedupe, reticles, starring, stats, tidy 2D `computeCanvasLayout`, sanitized `.loom.json` serialization |
| [frontend/applets/loom/substrates.js](../frontend/applets/loom/substrates.js) | Pure `/v1/messages` compiler: `Weave`/`Voices`/`Slot`, frozen-prefix tuple seed rolls, `FORK_LENSES`, `resolveArmOverride`, capability gating, `v2.0.316` thinking guard |
| [frontend/applets/loom/runner.js](../frontend/applets/loom/runner.js) | Sequential `Fork ×N` streaming runner, `DELETE /v1/requests/{id}` cancel, image prep, reticle crop generator, telemetry normalization |
| [frontend/applets/loom/canvas.js](../frontend/applets/loom/canvas.js) | 2D pan/zoom SVG Bezier tree canvas controller |
| [frontend/applets/loom/stage.js](../frontend/applets/loom/stage.js) | Collapsible Visual & Reticle Stage docked in the Left Pane |
| [frontend/applets/loom/index.js](../frontend/applets/loom/index.js) | `createApplet` controller wiring toolbar, inline-flow editor, Tree/Canvas/Compare, Arm popovers, resizers, hotkeys (active-guarded), shell busy state, and phone companion mode |
| [src/heylook_llm/applets/loom_api.py](../src/heylook_llm/applets/loom_api.py) | Opt-in SQLite WAL persistence API (`/api/applets/loom/weaves`) creating `data/loom.db` lazily only on explicit `PUT` |
| [tests/unit/test_loom_api.py](../tests/unit/test_loom_api.py) | Pytest unit tests for lazy DB creation, CRUD roundtrip, validation (`400`/`413`/`422`), and zero path leaks |
| [tests/e2e/loom.test.mjs](../tests/e2e/loom.test.mjs) | Pure Node unit tests (`node --test tests/e2e/loom.test.mjs`) |
| [tests/e2e/run.mjs](../tests/e2e/run.mjs) | Live Chrome E2E checks (desktop 50/50 split + live Fork + `armedConfirm`, iPhone 17 Pro companion mode, and `keepAlive` state retention across applet switches) |
