# Product

Last updated: 2026-12-14 (updated for v4 unified mobile-first applet platform, composable presets, and explicit persistence trust rules)

Design context for the `heylookitsanllm` frontend (v4 applet platform: [frontend/DESIGN.md](./frontend/DESIGN.md), API contract: [docs/frontend_v3_spec.md](./docs/frontend_v3_spec.md) §4).

## Register

product

## Users

One user: the server's owner, a technical practitioner running a personal Apple Silicon inference server (`MLX` and `llama.cpp`). Context of use is exploratory and unhurried — chatting with local multimodal/thinking models, branching prose in Loom, inspecting reasoning/MoE traces in Anatomy, testing speech/voices in Audio, comparing embeddings, and managing presets and loaded models. Sessions happen primarily on **iPhone 17 Pro (iOS Safari / WebKit 27.x, standalone PWA & browser)** away from the desk, and secondarily on **macOS 27.x Chrome** at a desk. There is no onboarding problem, no persuasion problem, and no second user to design for.

## Product Purpose

A personal, mobile-first applet workbench for a local inference server:
- **Create:** `Chat` (multimodal/thinking conversations), `Loom` (spatial branching & visual continuation), `Audio` (TTS synthesis, prosody, STT, voice clones).
- **Inspect:** `Anatomy` (CoT token microscope & MoE/depth traces), `Embeddings` (multimodal similarity & retrieval lab).
- **System:** `Presets` (composable Base / Add-on / Media / Knobs / Recipe / Bundle presets), `Models` (load, warm, scan, configure), `Perf` (throughput, memory, storage, observability).

Success is the owner reaching for it daily on their phone because it is faster, calmer, and more pleasant than any hosted alternative — and because the whole thing stays simple enough to hold in one head (vanilla JS, no framework, no build step).

## Brand Personality

**Warm minimal ("Lamplight").** Soft, unhurried, writing-focused: Chat and Loom are thinking spaces first, control panels second. Quiet confidence over density; the interface recedes while model output and the user's own words carry the page. Warm obsidian/charcoal grounds (`#110f0c`, `#191713`) with cream ink (`#ebe7df`) and restrained honey-gold accents (`#e1b761`) in dark mode; warm paper (`#ffffff`, `#f8f6f1`) with espresso ink (`#2e281e`) and deep bronze (`#795200`) in light mode.

## Anti-references

- **Desktop-only layouts:** Anything that assumes a wide viewport, hover, or a keyboard is a failure. Every applet is designed for one-handed iPhone 17 Pro use first, scaling naturally via `@container` queries to desktop.
- **Generic SaaS / AI-slop grammar:** Identical card grids, neon/purple gradients, glowing borders, floating bottom FABs, persistent bottom tab bars fighting the iOS keyboard, decorative avatars, hero metric banners, or icon-rail chrome.
- **Default ChatGPT-wrapper look:** Centered narrow bubbles with noisy toolbars. Prose should breathe with editorial typography and subtle structural hairlines.
- **Silent persistence:** Never quietly store scratchpad media, TTS audio playback, or Chat voice recordings.

## Design Principles

- **Thinking space first:** Chat and Loom are for reading and writing; chrome earns every pixel it takes from them.
- **One shell, every screen:** One 48px top bar + swipe-native Applet Switcher serves iPhone Safari and desktop Chrome. No separate desktop sidebar world.
- **Warmth through type and rhythm, not decoration:** Calm comes from typography, generous line height, spacing, and subtle hairlines — not cards, drop shadows, or ornament.
- **Composable, transparent controls:** Presets derive clear roles (`Base`, `Add-on`, `Media`, `Knobs`, `Recipe`, `Bundle`) from existing fields on the server (`GET /v1/presets`) and compose transparently into the document's live system prompt & knobs via `POST /v1/presets/resolve`. Nothing happens silently.
- **Ephemeral by default, explicit persistence:** External API calls are strictly stateless. Chat conversations and Presets persist as expected (`data/conversations.db`); Chat TTS playback and STT mic recordings are **never** persisted. Audio voices (`POST /v1/audio/voices`), Anatomy captures (`data/anatomy/`), and Loom weaves (`data/loom.db`, `/api/applets/loom/weaves/*`, shipped `v2.0.444`) persist only on explicit user action (Loom starts ephemeral in memory with zero autosave); Embeddings scratchpads stay purely in-memory.
- **Honest states:** Streaming, cold-model load cost, 503 backpressure, capability drops, empty, and error states are designed, not defaulted. Buttons never spin; destructive actions arm before firing.
- **Simplicity is the feature:** If a design choice needs framework-grade machinery to implement, it is the wrong choice for this codebase.

## Accessibility & Inclusion

Pragmatic floor for a single-user tool: body text at >=4.5:1 contrast in both light and dark themes (`prefers-contrast: more` honored), Dynamic Type (`-apple-system-body`) and `max(16px, 1rem)` anti-zoom floor on touch inputs, `>= 44px` coarse touch targets, `@media (hover: none)` parity for all hover actions, reduced-motion alternatives, and full keyboard navigation on desktop.
