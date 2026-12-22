// Prompt warming: when something changes what the next send feeds the model
// (system prompt, thinking, history, model, a finished reply, attached media),
// ask the server to prefill it now, so the wait is over before the user presses
// Send. A conversation the first send will create is warmed from its draft.
//
// The server owns the rules: a warm runs only on a loaded, idle model and any
// real request stops it (POST /v1/conversations/{id}/warm). It is never shown
// and never retried; at worst the next send takes as long as it always did.

import { api } from '../../js/api.js';
import { PARAM_META } from '../../js/settings.js';
import { buildContentBlocks } from './attachments.js';
import { draftConversation, isCold } from './stream.js';

// Long enough to join the saves one action makes (a preset writes the prompt,
// the params and the stack) and to sit out a pause in typing.
const SETTLE_MS = 1200;

const FIELDS = ['system_prompt', 'system_media', 'model_id'];

/** Does this conversation PUT change the prompt, or only how it is sampled? */
export function touchesPrompt(body) {
  return FIELDS.some((f) => f in body)
    || Object.keys(body.params_patch ?? {}).some((k) => PARAM_META[k]?.section === 'thinking');
}

export function warmSoon(ctx) {
  const s = ctx.state;
  clearTimeout(s.warmTimer);
  s.warmTimer = setTimeout(() => warmNow(ctx), SETTLE_MS);
}

export function cancelWarm(ctx) {
  clearTimeout(ctx.state.warmTimer);
}

function idle(ctx) {
  const s = ctx.state;
  const model = s.modelSelect.value;
  return Boolean(ctx.alive && ctx.active && model && !s.stream && !s.remoteGenerating
    && !s.loadingId && !isCold(ctx, model));
}

async function warmNow(ctx) {
  const s = ctx.state;
  if (!idle(ctx)) return;
  // Still typing in the prompt or a message editor: wait until they leave it.
  const at = document.activeElement;
  if (at !== s.textarea && at?.matches?.('textarea, input[type="text"], [contenteditable]')) {
    at.addEventListener('blur', () => { if (ctx.alive) warmSoon(ctx); }, { once: true });
    return;
  }
  const id = s.activeId;
  const model = s.modelSelect.value;
  const lists = [s.pendingImages, s.pendingAudio, s.pendingVideo ?? []];
  const before = lists.flat().map((e) => e.blob);
  if (!id && !before.length && !s.systemPrompt && !s.systemMedia?.length) return;
  try {
    const staged = await buildContentBlocks('', ...lists);
    // Sent, switched or restaged while encoding: whatever did that warms again.
    const now = [s.pendingImages, s.pendingAudio, s.pendingVideo ?? []].flat().map((e) => e.blob);
    if (!idle(ctx) || s.activeId !== id || s.modelSelect.value !== model
        || now.length !== before.length || now.some((b, i) => b !== before[i])) return;
    const body = { staged, overrides: { model, ...s.settingsBag.samplerParams(ctx.chat.currentModel()) } };
    await (id ? api.warmConversation(id, body) : api.warmDraft({ ...draftConversation(ctx), ...body }));
  } catch { /* the next send reads it instead */ }
}
