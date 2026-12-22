// Prompt warming: when something changes what the next send feeds the model
// (system prompt, thinking, history, model, a finished reply), ask the server
// to prefill it now, so the wait is over before the user presses Send.
//
// The server owns the rules: a warm runs only on a loaded, idle model and any
// real request stops it (POST /v1/conversations/{id}/warm). It is never shown
// and never retried; at worst the next send takes as long as it always did.

import { api } from '../../js/api.js';
import { PARAM_META } from '../../js/settings.js';
import { isCold } from './stream.js';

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

function warmNow(ctx) {
  const s = ctx.state;
  const model = s.modelSelect.value;
  if (!ctx.alive || !ctx.active || !s.activeId || !model) return;
  if (s.stream || s.remoteGenerating || s.loadingId || isCold(ctx, model)) return;
  // Still typing in the prompt or a message editor: wait until they leave it.
  const at = document.activeElement;
  if (at !== s.textarea && at?.matches?.('textarea, input[type="text"], [contenteditable]')) {
    at.addEventListener('blur', () => { if (ctx.alive) warmSoon(ctx); }, { once: true });
    return;
  }
  const overrides = { model, ...s.settingsBag.samplerParams(ctx.chat.currentModel()) };
  api.warmConversation(s.activeId, { overrides }).catch(() => {});
}
