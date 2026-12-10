// Chat: conversations sidebar + streaming thread. Markdown render path only
// (marked + DOMPurify via renderMarkdown -- no other text->HTML path).
//
// Invariants (Phase 2, plan_chat_orchestration.md -- the server-side saga):
// - GENERATION goes through POST /v1/conversations/{id}/generate: the server
//   builds the request from the store, anchors truncation by message id,
//   persists everything (completion, Stop, disconnect), and ends the stream
//   with the authoritative rows. The client's post-stream state is
//   ASSIGNMENT from heylook_saved's rows (adoptSavedRows -- synchronous, no
//   network), with resyncMessages (one GET) as the fallback for endings that
//   carry no rows; never position arithmetic.
// - Only renderMessages mutates the message LIST's DOM structure. The stream
//   painter writes text INSIDE the live node; startStream/finishGenerate/
//   handleStreamError never add or remove list nodes by hand -- a hand-removed
//   node is a frame with the response missing and a collapsed scrollHeight.
// - Regenerate / edit-regenerate / continue truncate NOTHING client-side:
//   the mirror drops the tail visually; the server commits its truncation
//   only together with the row it produced, so a failed or empty generation
//   gets the rows back at the end-of-stream reconcile.
// - Message delete is a SINGLE-row DELETE (v1.73.0): exactly the clicked
//   row goes; later rows keep their positions (gaps are fine by design).
// - Stop button = DELETE /{id}/generate (server aborts + persists partial;
//   the fetch stays open to receive the saved rows). Teardown/switch =
//   controller.abort() -- the server's disconnect path persists instead.

import { createPage } from '../page.js';
import { createEl, autoGrow, armedConfirm, causeWords, createUnloadGuard, formatTokens, setStatus, dismissPaneOnOutsideClick } from '../utils.js';
import { STORAGE_KEYS, lsRead, lsWrite } from '../storage.js';
import { api, requestId } from '../api.js';
import {
  isSttModel,
  isTtsModel,
  isAneAudio,
  pickBestSttModel,
  pickBestTtsModel,
  listTtsVoices,
  buildSpeechPayload,
  stripMarkdownForSpeech,
  cancelAudioRequest,
  transcribeWav,
  micSupported,
  startMicRecorder,
  createPcmStreamPlayer,
} from '../audio-client.js';
import { streamGenerate, stopGenerate, endReasoningGenerate } from '../streaming.js';
import { renderMarkdown } from '../markdown.js';
import { MarkdownStream, appendPlainText } from '../markdown-stream.js';
import { prepareImage, resizeImageTo, blobToBase64, MAX_EDGE_PX, IMAGE_BUDGET_PRESETS } from '../image-prep.js';
import {
  extractDataTransferMediaFiles,
  canReadClipboardMedia,
  readClipboardMediaFiles,
  wireElementDropFiles,
} from '../clipboard-media.js';
import { rowThinking, rowSteering, rowModel, samplerParams, snapshotSettings, unrepresentableNote, reconcileSettings, droppedNote, bindDocumentParams, hydrateDocParams, getSetting, setSetting, setSettings, thinkingChoice, defaultDepthIsOff, defaultOnDepthLevel, onSettingsChange, documentScopeNote, PARAM_META } from '../settings.js';
import { buildCotThermostatPanel, buildPrefixSnapshotPanel, buildWeightPatchPanel } from '../model-config.js';
import * as drawer from '../settings-drawer.js';
import { createPresetBar, paintPresetChip } from '../preset-bar.js';
import { createPromptSection } from '../prompt-section.js';
import { createDocumentWriter } from '../document-writer.js';
import { createLoadPanel } from '../load-panel.js';
import { activeDecodingSummary, contextCeiling, contextRunning, formatDecodingStats, readFact, renderEngineCompact } from '../engine.js';
import { paintPromptPreview, paintPromptPreviewError } from '../prompt-preview.js';
import { registerPageHotkeys } from '../hotkeys.js';

// A system prompt typed before any conversation exists has no owner: the
// server has nothing to attach it to, so it lived in page state alone and a
// reload -- or a trip to another page -- silently ate it. Park it in the
// browser until a conversation adopts it (both create paths clear it).
// It is the ONE thing here that survives a reload without a document, and
// deliberately so: it is authored text the user cannot get back. Sampler
// params in that same window do NOT survive any more (v2.0.38) -- they are
// re-typable numbers with a visible default, which is the whole difference. The follow-on this prevents is the worse half: with the
// box silently blank, a Save onto an existing preset name stored null over a
// good prompt.
const DRAFT_PROMPT_KEY = STORAGE_KEYS.CHAT_DRAFT_PROMPT;

// How often a streaming message repaints. One paint per animation frame is up
// to 120/s on a ProMotion phone; nobody reads at that rate, and every paint
// costs a markdown render plus a scroll write. ~15/s still reads as live text.
const PAINT_INTERVAL_MS = 66;
// How often the page asks whether a run it is not subscribed to has ended:
// the first value, doubling up to the second. Reasoned, not measured: short
// enough that a reply which ends just after a reconnect shows up promptly,
// long enough that a long run costs a handful of very small requests.
const REMOTE_WATCH_MIN_MS = 1500;
const REMOTE_WATCH_MAX_MS = 12000;

// How close to the tail still counts as "following along".
const STICK_SLACK_PX = 100;

// Composer draft swap. Keyed on the conversation, so an unsent message stays
// with the conversation it was meant for. `refreshAfterResume` must NOT touch
// these -- it is the same carve-out the system-prompt box already has (the page
// is a mirror of the store, and a mirror must not overwrite text the user is
// still typing). Nothing here reaches the server.
// Text typed with no conversation open has no owner yet, exactly like the
// system prompt beside it -- and it is keyed here rather than dropped, because
// the alternative is that clicking New eats what you just typed. That is what
// the first version did: stash returned early with no activeId, restore then
// blanked the box unconditionally, and the text was gone. Before any of this
// the textarea was simply never cleared, so it survived by accident.
const NO_DOC = Symbol('composer draft with no conversation yet');

function stashComposerDraft(ctx) {
  const s = ctx.state;
  if (!s.textarea) return;
  const key = s.activeId ?? NO_DOC;
  const text = s.textarea.value;
  if (text) s.composerDrafts.set(key, text);
  else s.composerDrafts.delete(key);
}

function restoreComposerDraft(ctx) {
  const s = ctx.state;
  if (!s.textarea) return;
  const own = s.activeId ? s.composerDrafts.get(s.activeId) : undefined;
  // The no-owner draft is ADOPTED by the first conversation that opens with
  // nothing of its own, then dropped -- one conversation gets it, not every
  // one you visit afterwards.
  const orphan = own === undefined ? s.composerDrafts.get(NO_DOC) : undefined;
  if (orphan !== undefined) s.composerDrafts.delete(NO_DOC);
  s.textarea.value = own ?? orphan ?? '';
  autoGrow(s.textarea);
}

function readDraftPrompt() { return lsRead(DRAFT_PROMPT_KEY); }
function writeDraftPrompt(value) { lsWrite(DRAFT_PROMPT_KEY, value); }

// WHICH conversation this browser is looking at. Genuinely per-browser state --
// two devices sitting on different conversations is correct, not drift -- and
// the one place in this app where ADDING a browser-local key is the right
// answer rather than the thing to remove. Everything about the conversation
// itself still lives on the server.
//
// A convenience, never a guarantee: it degrades to the newest conversation when
// the id is missing, unreadable, or names a conversation that is gone. iOS
// evicts script-writable storage for a site left alone long enough, so the
// degrade path is the COMMON one on a phone, not an edge case.
const LAST_CONV_KEY = STORAGE_KEYS.CHAT_LAST_CONVERSATION;

function notifyChatActivity(ctx) {
  const s = ctx.state;
  // The open conversation is answered by s.stream and s.remoteGenerating, which
  // the page keeps current. Its list row is only as fresh as the last list
  // fetch, so counting it left the dot on after a run the page watched finish.
  const busy = Boolean(
    s.stream || s.remoteGenerating
    || s.conversations?.some((c) => c.generating && c.id !== s.activeId),
  );
  window.dispatchEvent(new CustomEvent('heylook:chat-activity', { detail: { busy } }));
}

// What the page learns about a conversation's run goes onto its list row too.
// The row's flag otherwise moves only at a list fetch (boot, resume), and the
// nav dot reads it for every conversation that is not the open one: a stale
// `true` would light the dot the moment the user opened a different one.
function noteRunState(ctx, convId, generating) {
  const row = ctx.state.conversations?.find((c) => c.id === convId);
  if (row) row.generating = generating;
}

export default createPage({
  async setup(ctx) {
    const s = ctx.state;
    s.conversations = [];
    s.models = [];
    s.sttModels = [];
    s.ttsModels = [];
    s.voice = {
      sttModelId: null,
      ttsModelId: null,
      ttsVoice: 'default',
      autoSpeak: false,
      speakingMsgId: null,
    };
    s.ttsPlayer = createPcmStreamPlayer();
    s.micRecorder = null;
    s.micTimer = null;
    s.sttAbort = null;
    s.sttReqId = null;
    s.activeId = null;
    s.messages = [];
    s.systemPrompt = null;
    s.systemMedia = [];
    s.imageBudget = 'auto';  // in-memory token-budget preset ('compact'|'balanced'|'high'|'auto')
    s.appliedPresetId = null;  // which preset this conversation is running
    s.stream = null;      // { controller, targetConvId, content, thinking, els, retries }
    s.editingId = null;
    s.msgNodes = new Map(); // renderMessages: message key -> { node, sig }
    // Composer text, per conversation, for the life of the MOUNT. Not stored:
    // typed-but-unsent text is re-typable and short-lived, and parking it in
    // the browser would grow a key needing collection every time a conversation
    // is deleted. What this fixes is not lost text but a WRONG ACTION -- the
    // textarea was never cleared on a switch, so text typed in one conversation
    // followed you to another and Send put it there. Attachments were already
    // conversation-scoped (clearPendingAttachments), so the two halves of one
    // unsent message disagreed: the words followed, the pictures did not.
    s.composerDrafts = new Map();

    buildSkeleton(ctx);
    // Shared preset bar (preset-bar.js), adapted to the active conversation.
    // The indicator feed drives the chat-bar chip (built in buildSkeleton).
    s.presetBar = createPresetBar(ctx, {
      noun: 'conversation',
      getPrompt: () => s.systemPrompt,
      setPrompt: (v) => setSystemPrompt(ctx, v),
      getMedia: () => s.systemMedia,
      setMedia: (blocks) => setSystemMedia(ctx, blocks),
      onStatus: (text, isError) => showStatus(ctx, text, isError),
      docId: () => s.activeId,
      // One funnel for both chips: the bar calls this from syncIndicator
      // (document switch/create/delete) AND updateProvenance (every prompt
      // keystroke + every sampler change), so neither chip can go stale
      // without the other noticing.
      onIndicator: (info) => { paintPresetChip(s.presetChip, info); paintSysPromptChip(ctx); },
      getStamp: () => s.appliedPresetId,
      setStamp: (id) => setAppliedPreset(ctx, id),
      model: () => currentModel(ctx),
    });
    // The chip needs preset names before the drawer's first lazy fetch.
    s.presetBar.refresh().then(() => { if (ctx.alive) s.presetBar.syncIndicator(); });
    // One throttle for the whole mount (it reads s.stream), not one per
    // stream -- per-stream throttles would pin each stream's closure in the
    // page's cleanup list for the mount lifetime.
    s.docWriter = createDocumentWriter({
      update: api.updateConversation,
      onError: (msg) => showStatus(ctx, msg, true),
    });
    s.paint = ctx.throttleTime(() => paintStream(ctx), PAINT_INTERVAL_MS);
    // A run in flight is the same kind of at-risk work as an uncommitted
    // draft: leaving the page kills it. Shared with the models page; the
    // teardown disarm this used to do by hand is inside the guard now.
    s.setUnloadGuard = createUnloadGuard(ctx);

    // Chat's shared-drawer contribution: the preset bar + per-conversation
    // system-prompt editor lead the panel; full sampler controls; caps track
    // the selected model. onOpen lazily refreshes presets (fingerprint-diffed,
    // focus-guarded) so an open costs nothing until the list actually changed.
    const unregisterSettings = drawer.registerSettings({
      caps: () => currentCaps(ctx),
      samplers: 'enabled',
      // The panel IS this conversation's stored params once one is open, and
      // the seed for the next new one when none is -- say which.
      scope: () => documentScopeNote('conversation', Boolean(s.activeId)),
      sections: () => [s.presetBar.buildSection(), buildPromptSection(ctx).element],
      onOpen: s.presetBar.onDrawerOpen,
      // What the server resolves an UNSET thinking to for this model (the
      // admin row's thinking_default) -- labels the tri-state's "Model
      // default (on|off)". Null until the admin rows land.
      modelDefaults: () => ({ enable_thinking: currentThinkingDefault(ctx) }),
      samplerDefaults: () => currentModelRow(ctx)?.sampler_defaults ?? null,
      samplerSources: () => currentModelRow(ctx)?.sampler_sources ?? null,
      thinking: () => currentThinking(ctx),
      steering: () => rowSteering(currentModelRow(ctx)),
      // Observed at load (a diffusion model reads few fields), so the admin
      // row, which residency refreshes keep current, before the models list.
      requestFields: () => readFact(
        (s.adminRows.get(s.modelSelect.value) ?? currentModelRow(ctx))?.engine?.decoding?.request_fields),
      extras: () => {
        const items = [];
        const voicePanel = buildChatVoicePanel(ctx);
        if (voicePanel) items.push(voicePanel);
        const adminRow = s.adminRows.get(s.modelSelect.value);
        if (adminRow && adminRow.provider === 'mlx') {
          const onSaved = (updated, note) => {
            if (updated?.id) s.adminRows.set(updated.id, updated);
            showStatus(ctx, note);
            paintEngineChip(ctx);
            drawer.requestRebuild({ force: true });
          };
          const onError = (msg) => showStatus(ctx, msg, true);
          items.push(
            buildWeightPatchPanel({ model: adminRow, onSaved, onError }),
            buildCotThermostatPanel({ model: adminRow, onSaved, onError }),
            buildPrefixSnapshotPanel({ model: adminRow, onSaved, onError }),
          );
        }
        return items.filter(Boolean);
      },
    });
    ctx.onTeardown(unregisterSettings);

    // Sampler knobs are per-conversation (like the system prompt) via the shared
    // per-document binding: a panel change persists to the active conversation's
    // `params`; hydrate on select is silent so this only fires on real edits +
    // preset applies.
    s.paramsBinder = bindDocumentParams({
      activeId: () => ctx.state.activeId,
      updateDoc: (id, body, opts) => api.updateConversation(id, body, opts),
      onError: (err) => showStatus(ctx, `Settings save failed: ${err.message}`, true),
      onHide: ctx.onHide, // the binder owns its hide flush, like its teardown flush
    });
    ctx.onTeardown(s.paramsBinder);
    ctx.onTeardown(() => clearPendingAttachments(ctx));
    ctx.onTeardown(() => cleanupChatAudio(ctx));
    registerPageHotkeys(ctx, {
      onSubmit: () => {
        // From the composer, or from no field at all. With focus in another
        // field (an open message editor, the rename box) this chord is not
        // "send whatever the composer holds".
        const at = document.activeElement;
        if (at && at !== s.textarea && at.matches?.('input, textarea, select, [contenteditable]')) return;
        if (!s.stream && !s.remoteGenerating) send(ctx);
      },
      onEscape: () => {
        if (s.micRecorder) { cancelChatRecording(ctx); return true; }
        if (s.ttsPlayer?.isPlaying?.()) { stopChatSpeech(ctx); return true; }
        if (s.stream) { stopStream(ctx); return true; }
        if (s.remoteGenerating) { stopRemote(ctx); return true; }
        if (s.enginePanelEl && !s.enginePanelEl.hidden) { setBarPanelOpen(ctx, false); return true; }
        if (s.promptPreviewEl && !s.promptPreviewEl.hidden) { s.promptPreviewEl.hidden = true; return true; }
        return false;
      },
    });

    // The page is a mirror of the store: re-adopt it when the tab comes back
    // (why: refreshAfterResume). Each debounced writer owns its own hide
    // flush (prompt-section.js, bindDocumentParams).
    ctx.onResume(ctx.guard(() => refreshAfterResume(ctx)));
    ctx.onTeardown(() => stopRemoteWatch(ctx));

    const [models, convList] = await Promise.all([
      api.listModels({ signal: ctx.signal }).catch((err) => {
        if (ctx.alive) showStatus(ctx, `Could not load models: ${err.message}`, true);
        return { data: [] };
      }),
      api.listConversations({ signal: ctx.signal }).catch((err) => {
        if (ctx.alive) showStatus(ctx, `Could not load conversations: ${err.message}`, true);
        // `failed` distinguishes "no conversations" from "we don't know":
        // the draft-restore below must not fire on a transient network error,
        // which would drop a stale prompt on top of the error banner.
        return { conversations: [], failed: true };
      }),
    ]);
    if (!ctx.alive) return;

    const allModels = models.data ?? [];
    s.models = allModels.filter((m) => !m.engine?.embedding && !m.engine?.audio);
    s.sttModels = allModels.filter(isSttModel);
    s.ttsModels = allModels.filter(isTtsModel);
    initChatVoiceModels(ctx);
    s.conversations = convList.conversations ?? [];
    fillModelSelect(ctx);
    s.committedModelId = s.modelSelect.value || null;
    refreshThinkBtn(ctx);
    refreshAttachBtn(ctx);
    refreshMicBtn(ctx);
    renderConvList(ctx);
    notifyChatActivity(ctx);
    // Residency is a load-cost signal, not a gate -- fetched non-fatally and
    // AFTER first paint. Until it arrives the select shows plain ids and the
    // not-loaded warning stays silent (an honest "don't know", never a guess).
    refreshLoadedIds(ctx);
    refreshLoadFields(ctx);

    if (s.conversations.length) {
      const remembered = lsRead(LAST_CONV_KEY);
      const target = s.conversations.some((c) => c.id === remembered)
        ? remembered : s.conversations[0].id;
      await selectConversation(ctx, target);
    } else if (!convList.failed) {
      // Genuinely no conversation owns a prompt -- restore the parked draft
      // so it survives reloads and page trips (the drawer reads
      // s.systemPrompt when it first renders, so setting it here is enough).
      s.systemPrompt = readDraftPrompt();
      // The sampler cache is module state shared with notebook: without this
      // the draft started from whatever notebook last had open.
      hydrateDocParams(null);
      refreshThinkBtn(ctx); // ran above against the cache this just replaced
      renderMessages(ctx);
    } else {
      // Even when the list fetch failed, clear the shared sampler cache so
      // notebook params do not linger under chat (FB-40).
      hydrateDocParams(null);
      refreshThinkBtn(ctx);
    }
    // First paint of the sysprompt chip: the preset-fed funnel above only
    // runs once the preset list lands (or never, if that fetch fails), and
    // the chip must state the prompt either way.
    paintSysPromptChip(ctx);
  },
});

// ---------------------------------------------------------------------------
// skeleton, then the model bar
//
// TWO subjects, and the second is the bigger one. buildSkeleton + the icon
// constants are DOM construction; everything from fillModelSelect onward is
// the model/residency/capability subsystem (selection, load, switch warnings,
// thinking + attach gating). It is filed here because the bar it drives is
// built above, not because it is skeleton code.
// ---------------------------------------------------------------------------

function buildSkeleton(ctx) {
  const s = ctx.state;

  s.convListEl = createEl('div', { class: 'chat__convs-list' });
  const newBtn = createEl('button', { class: 'btn btn--sm' }, ['New']);
  newBtn.addEventListener('click', () => newConversation(ctx));

  const convPane = createEl('aside', { class: 'chat__convs' }, [
    createEl('div', { class: 'chat__convs-head' }, [
      createEl('h2', {}, ['Conversations']),
      newBtn,
    ]),
    s.convListEl,
  ]);

  s.modelSelect = createEl('select', { title: 'Model' });
  s.loadedIds = new Set();   // model ids with a resident process (admin list)
  s.adminRows = new Map();   // id -> /v1/admin/models row (provider, config, context_*)
  s.loadedKnown = false;     // false until the first successful residency fetch
  s.committedModelId = null; // last COMMITTED selection (the select may show an unconfirmed target)
  s.modelSelect.addEventListener('change', () => {
    const from = s.committedModelId;
    const to = s.modelSelect.value;
    // Back on the committed model: a warning still up was about some other
    // target, and its "Switch anyway" would commit a model the select no
    // longer shows.
    if (to === from) clearSwitchWarning(ctx);
    if (!to || to === from) return;
    // Pre-switch check, not post-switch discovery: cost and compatibility
    // are only actionable BEFORE the switch commits. A clean switch (target
    // resident, nothing in the conversation it can't take) commits silently.
    const warnings = switchWarnings(ctx, to);
    if (!warnings.length) {
      commitModelSwitch(ctx, to);
      return;
    }
    showSwitchWarning(ctx, to, warnings,
      () => commitModelSwitch(ctx, to),
      () => { s.modelSelect.value = from; clearSwitchWarning(ctx); });
  });

  // Pays the load deliberately, while reading, instead of discovering it
  // after hitting Send. Same server-owned load?warm=true the models page
  // uses; the status line speaks (buttons never spin).
  s.loadNowBtn = createEl('button', {
    class: 'btn btn--sm chat__load-btn', hidden: true,
    title: 'Load this model now so the first message does not pay for it',
  }, ['Load']);
  s.loadNowBtn.addEventListener('click', () => loadModelNow(ctx));

  // Load settings for the NEXT load (plan W1; load-panel.js owns the
  // controls, context-select.js the context ladder inside it); a pick
  // re-decides whether Load/Reload shows. The fields are the server's
  // `load_setting` ones, from the option schema fetched once below.
  s.loadFields = {};  // provider -> [model-options field with load_setting]
  s.loadPanel = createLoadPanel({
    currentModelId: () => s.modelSelect.value,
    adminRow: (id) => s.adminRows.get(id),
    loadFields: (provider) => s.loadFields[provider] ?? [],
    onChange: () => refreshLoadBtn(ctx),
  });

  const convsToggle = createEl('button', { class: 'btn btn--sm chat__convs-toggle' }, ['Chats']);
  convsToggle.addEventListener('click', () => s.rootEl.classList.toggle('chat--convs-open'));

  s.messagesInner = createEl('div', { class: 'chat__messages-inner' });
  s.messagesEl = createEl('div', { class: 'chat__messages' }, [s.messagesInner]);

  s.statusEl = createEl('div', { class: 'chat__status', role: 'status' });
  // The switch-model warning is a pending decision with buttons, and it used
  // to live inside the status line, where any ordinary status write deleted it
  // and its Cancel, leaving the select on an unconfirmed model. It has its own
  // element now; nothing but its own buttons, a commit or a conversation
  // change clears it.
  s.switchWarnEl = createEl('div', { class: 'chat__status chat__switch-host', role: 'status', hidden: true });

  // Touch devices send via the button and the long placeholder wraps + clips
  // in the single-row textarea at phone widths -- keep the Enter hint desktop-only.
  s.textarea = createEl('textarea', {
    rows: 1,
    placeholder: matchMedia('(hover: none)').matches ? 'Message…' : 'Message… (Enter to send)',
  });
  s.textarea.addEventListener('input', () => autoGrow(s.textarea));
  s.textarea.addEventListener('keydown', (e) => {
    // isComposing: the Enter that accepts an IME candidate is not a send.
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
    // On a touch device Return is a newline and Send is the button (owner,
    // 2026-11-24): a software keyboard has no Shift+Enter, so sending on
    // Return left no way to type a second line. Read per keypress, not once at
    // build: the answer changes when a keyboard or trackpad is attached.
    // Cmd/Ctrl+Enter still sends everywhere (the page hotkey).
    if (matchMedia('(hover: none)').matches) return;
    e.preventDefault();
    send(ctx);
  });
  // Attachments: images and (gguf models) audio, via picker, paste or drop.
  // The button is capability-gated like the thinking toggle -- hidden until
  // refreshAttachBtn sees a model with the vision and/or audio cap, and the
  // picker's accept list mirrors exactly what the model can take. All three
  // inputs funnel through addFiles -> addPendingFiles (one routine, so a cap
  // or limit fix lands once and can't be half-applied to one of them).
  s.pendingImages = [];
  s.pendingAudio = [];
  s.pendingVideo = [];
  s.fileInput = createEl('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true });
  s.fileInput.addEventListener('change', () => {
    addFiles(ctx, s.fileInput.files);
    s.fileInput.value = '';
  });
  s.attachBtn = createEl('button', {
    class: 'btn btn--icon', title: 'Attach images', 'aria-label': 'Attach images',
    hidden: true,
  });
  s.attachBtn.innerHTML = ICON_IMAGE;
  s.attachBtn.addEventListener('click', () => s.fileInput.click());

  // Composer thinking toggle: same cap gate + true/null semantics as the
  // drawer checkbox (unset follows the backend's per-model default). The
  // drawer is modal, so the two controls can't be edited concurrently --
  // onSettingsChange keeps this button honest after drawer edits.
  s.thinkBtn = createEl('button', {
    class: 'btn btn--icon', title: 'Thinking', 'aria-label': 'Toggle thinking',
    'aria-pressed': 'false', hidden: true,
  });
  s.thinkBtn.innerHTML = ICON_THINK;
  // Toggles the EFFECTIVE state (explicit value, else the model's default):
  // pressed means the next reply thinks. Writing an explicit true/false
  // rather than cycling through "unset" keeps one tap = one visible change;
  // the drawer's thinking control is where "back to the model default"
  // lives. Turning ON from a level that means off (`depth.off`) clears that
  // level, or the button would claim on while the template stays off; any
  // other stored level is kept, so on returns to it.
  s.thinkBtn.addEventListener('click', () => {
    const thinking = currentThinking(ctx);
    const rowDefaults = currentModelRow(ctx)?.sampler_defaults;
    if (effectiveThinking(ctx)) {
      setSetting('enable_thinking', false);
    } else if (defaultDepthIsOff(thinking, rowDefaults)) {
      setSettings({ enable_thinking: true, reasoning_effort: defaultOnDepthLevel(thinking) });
    } else if (thinkingChoice(thinking) === 'off' && getSetting('enable_thinking') !== false) {
      setSettings({ enable_thinking: true, reasoning_effort: null });
    } else {
      setSetting('enable_thinking', true);
    }
  });
  ctx.onTeardown(onSettingsChange(ctx.guard(() => refreshThinkBtn(ctx))));
  // "What will the model see?" -- the exact prompt the next Send would
  // build, rendered by the model's own engine (v1.79.62). The typed draft is
  // rendered as the next user turn without being sent or saved.
  s.promptBtn = createEl('button', {
    class: 'btn btn--icon', title: 'Preview prompt — the exact text the model will be sent',
    'aria-label': 'Preview prompt',
  });
  s.promptBtn.innerHTML = ICON_PROMPT;
  s.promptBtn.addEventListener('click', () => previewNextPrompt(ctx));
  s.micBtn = createEl('button', {
    type: 'button',
    class: 'btn btn--icon',
    title: 'Dictate message (speech-to-text)',
    'aria-label': 'Dictate message',
    'aria-pressed': 'false',
    hidden: true,
  });
  s.micBtn.innerHTML = ICON_MIC;
  s.micBtn.addEventListener('click', () => toggleChatMic(ctx));
  s.promptPreviewEl = createEl('div', { class: 'prompt-preview chat__prompt-preview', hidden: true });
  s.attachStrip = createEl('div', { class: 'chat__attach', hidden: true });
  s.sendBtn = createEl('button', {
    class: 'btn btn--icon btn--primary',
    'aria-label': 'Send',
  });
  setSendButton(s, false);
  // Three states, not two. A generation now OUTLIVES the response that
  // started it, so this conversation can be generating with no local stream
  // object -- you left mid-generation and came back, or another device
  // started it. Stop still has to reach it, or a runaway 27B has no off
  // switch from the surface that shows it running.
  s.sendBtn.addEventListener('click', () => {
    if (s.stream) return stopStream(ctx);
    if (s.remoteGenerating) return stopRemote(ctx);
    return send(ctx);
  });

  // In-context settings entry on desktop/tablet: the sidebar-foot gear is far
  // from the conversation, and the drawer holds chat's most-edited controls
  // (system prompt, presets). Hidden on phone widths, where #phone-nav's gear
  // sits right above the bar. Same singleton drawer; focus returns here.
  const settingsBtn = createEl('button', {
    class: 'btn btn--icon chat__settings-btn', title: 'Settings', 'aria-label': 'Open settings',
  });
  settingsBtn.innerHTML = ICON_GEAR;
  settingsBtn.addEventListener('click', () => drawer.openSettings(settingsBtn));

  // Applied-preset chip: which preset this conversation is running (with an
  // "(modified)" suffix once it drifts). Fed by the preset bar's onIndicator;
  // clicking it opens the drawer at the preset controls.
  // Engine chip: which library runs the selected model. Opens a compact
  // panel UNDER the bar (the detail strip scrolls horizontally on a phone,
  // so a popover inside it would be clipped). Painted by refreshLoadBtn,
  // which runs whenever the selected model or its row changes.
  s.enginePanelEl = createEl('div', {
    class: 'chat__engine-panel', id: 'chat-engine-panel', hidden: true,
  });
  s.engineChip = createEl('button', {
    class: 'btn preset-chip chat__engine-chip', hidden: true,
    'aria-expanded': 'false', 'aria-controls': 'chat-engine-panel',
    title: 'What runs this model, and with what',
  });
  s.engineChip.addEventListener('click', () => {
    setBarPanelOpen(ctx, s.enginePanelEl.hidden);
  });

  // Phone readout line (plan_dark_mode.md Phase 4 step 5): tier two of the
  // phone chat bar is one mono line naming every fact the chips and load
  // controls carry (runtime, context, cold state, cache reuse, tok/s, preset
  // and system-prompt state). Tapping it toggles the bar's panel, which holds
  // the load controls, chips and compact engine facts.
  s.readoutBtn = createEl('button', {
    class: 'chat__readout', type: 'button',
    'aria-expanded': 'false', 'aria-controls': 'chat-engine-panel',
    title: 'Show load controls and engine details',
  });
  s.readoutBtn.addEventListener('click', () => {
    const open = !s.barEl?.classList.contains('chat__bar--panel-open');
    setBarPanelOpen(ctx, open);
  });

  s.presetChip = createEl('button', {
    class: 'btn preset-chip chat__preset-chip', hidden: true,
    title: 'Preset applied to this conversation -- open settings',
  });
  s.presetChip.addEventListener('click', () => drawer.openSettings(s.presetChip));

  // System-prompt chip. NOT hidden when there is no prompt: "what am I
  // running?" has to be answerable at a glance, and an absent chip answers
  // nothing -- it reads the same whether there is no prompt or the UI simply
  // failed to show one (the exact ambiguity behind the disappearing-prompt
  // report). So the empty case says so out loud, and every state opens the
  // editor with the textarea focused.
  s.sysPromptChip = createEl('button', {
    class: 'btn preset-chip chat__sysprompt-chip',
  });
  s.sysPromptChip.addEventListener('click', () => {
    drawer.openSettings(s.sysPromptChip);
    // open() focuses the close button; move to the field the user asked for.
    // Scroll too -- the prompt section can sit below the fold on short panels.
    queueMicrotask(() => {
      const input = document.querySelector('.sysprompt-input');
      input?.focus();
      input?.scrollIntoView({ block: 'nearest' });
    });
  });

  s.decodingChip = createEl('button', {
    class: 'btn preset-chip chat__decoding-chip',
    type: 'button',
    hidden: true,
    title: 'Active decoding modifiers — click to inspect or change',
  });
  s.decodingChip.addEventListener('click', () => {
    const { focusSelector } = currentDecodingSummary(ctx);
    drawer.openSettings(s.decodingChip);
    if (focusSelector) {
      queueMicrotask(() => {
        const target = document.querySelector(focusSelector);
        if (!target) return;
        let det = target.closest('details');
        while (det) {
          det.open = true;
          det = det.parentElement?.closest('details');
        }
        target.focus();
        target.scrollIntoView({ block: 'nearest' });
      });
    }
  });

  s.barEl = createEl('header', { class: 'chat__bar' }, [
    convsToggle,
    s.modelSelect,
    s.readoutBtn,
    createEl('div', { class: 'chat__bar-detail' }, [
      // The load settings and Load are one group, so the phone layout can
      // keep them inside the strip's visible width together (app.css):
      // display:contents on desktop, like the wrapper around them.
      createEl('div', { class: 'chat__bar-load' }, [s.loadPanel.element, s.loadNowBtn]),
      s.presetChip,
      s.sysPromptChip,
      s.decodingChip,
      s.engineChip,
    ]),
    createEl('div', { class: 'chat__bar-spacer' }),
    settingsBtn,
  ]);

  const thread = createEl('section', { class: 'chat__thread' }, [
    // The bar's second tier (context size, Load, the two chips) is grouped so
    // the phone layout can put it on its own line: on desktop the wrapper is
    // display:contents and the bar is the flat row it always was. Without a
    // wrapper a wrapped flex row breaks wherever the widths happen to fall,
    // which at 402pt left the gear alone on a third row under the chips.
    s.barEl,
    s.enginePanelEl,
    s.messagesEl,
    s.statusEl,
    s.switchWarnEl,
    s.attachStrip,
    s.promptPreviewEl,
    createEl('div', { class: 'chat__composer' }, [s.attachBtn, s.thinkBtn, s.promptBtn, s.micBtn, s.fileInput, s.textarea, s.sendBtn]),
  ]);

  s.threadEl = thread;
  s.rootEl = createEl('div', { class: 'chat' }, [convPane, thread]);
  // Mobile: tapping the visible thread (outside the conversations pane + toggle)
  // dismisses the slide-in pane.
  dismissPaneOnOutsideClick(s.rootEl, 'chat--convs-open', '.chat__convs', '.chat__convs-toggle');
  wirePasteAttach(ctx);
  wireDropAttach(ctx, thread);
  ctx.el.append(s.rootEl);
}

// Static, trusted SVG markup (icons inherit currentColor from the button).
const ICON_IMAGE =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>'
  + '<path d="m21 15-5-5L5 21"/></svg>';
// Sidebar row actions (v1.79.64): pencil, two sheets, bin.
const ICON_RENAME =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
const ICON_COPY =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="9" y="9" width="13" height="13" rx="2"/>'
  + '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
const ICON_TRASH =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/>'
  + '<path d="M10 11v6"/><path d="M14 11v6"/></svg>';
// An eye: "show me what the model sees".
const ICON_PROMPT =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const ICON_GEAR =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<circle cx="12" cy="12" r="3"/>'
  + '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
  + 'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
  + 'a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
  + 'a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
  + 'a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
  + 'a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
  + 'a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
  + 'a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09'
  + 'a1.65 1.65 0 0 0-1.51 1z"/></svg>';
const ICON_THINK =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M9 18h6"/><path d="M10 22h4"/>'
  + '<path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.4 1 2.3h6c0-.9.4-1.8 1-2.3A7 7 0 0 0 12 2z"/></svg>';
const ICON_SEND =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
const ICON_STOP =
  '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">'
  + '<rect x="5" y="5" width="14" height="14" rx="2"/></svg>';
const ICON_MIC =
  '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
  + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<rect x="9" y="2" width="6" height="12" rx="3"/>'
  + '<path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 19v3"/><path d="M8 22h8"/></svg>';

// ---------------------------------------------------------------------------
// Chat Voice Mode (capability-gated STT dictation + TTS read-aloud / barge-in)
// ---------------------------------------------------------------------------

function initChatVoiceModels(ctx) {
  const s = ctx.state;
  const bestStt = pickBestSttModel(s.sttModels);
  s.voice.sttModelId = bestStt?.id ?? null;
  const bestTts = pickBestTtsModel(s.ttsModels, { preferVoiceCloning: true });
  s.voice.ttsModelId = bestTts?.id ?? null;
  if (bestTts) {
    const { builtin, registered } = listTtsVoices(bestTts);
    s.voice.ttsVoice = builtin[0] ?? registered[0] ?? 'default';
  }
}

function refreshMicBtn(ctx) {
  const s = ctx.state;
  if (!s.micBtn) return;
  const hasStt = Boolean(s.sttModels?.length);
  s.micBtn.hidden = !hasStt;
  if (hasStt && !micSupported()) {
    s.micBtn.disabled = true;
    s.micBtn.title = 'Dictation requires HTTPS or localhost';
  } else {
    s.micBtn.disabled = false;
    s.micBtn.title = s.micRecorder
      ? 'Stop recording and transcribe'
      : `Dictate message (${s.voice.sttModelId || 'STT'})`;
  }
}

function syncSpeakButtons(ctx) {
  const s = ctx.state;
  const activeKey = s.voice?.speakingMsgId ?? null;
  for (const btn of s.messagesInner?.querySelectorAll?.('.message__speak-btn') ?? []) {
    const speaking = activeKey !== null && btn.dataset.msgKey === activeKey;
    btn.textContent = speaking ? 'Stop' : 'Speak';
    btn.setAttribute('aria-pressed', String(speaking));
  }
}

function stopChatSpeech(ctx) {
  const s = ctx.state;
  s.ttsPlayer?.stop({ sendCancel: true });
  if (s.voice) s.voice.speakingMsgId = null;
  syncSpeakButtons(ctx);
}

function cancelChatRecording(ctx) {
  const s = ctx.state;
  if (s.micTimer) {
    clearInterval(s.micTimer);
    s.micTimer = null;
  }
  const rec = s.micRecorder;
  s.micRecorder = null;
  rec?.cancel?.();
  if (s.micBtn) {
    s.micBtn.setAttribute('aria-pressed', 'false');
    s.micBtn.classList.remove('btn--recording');
    refreshMicBtn(ctx);
  }
  showStatus(ctx, 'Recording cancelled.');
}

function cleanupChatAudio(ctx) {
  const s = ctx.state;
  s.ttsPlayer?.dispose?.();
  if (s.micTimer) {
    clearInterval(s.micTimer);
    s.micTimer = null;
  }
  s.micRecorder?.cancel?.();
  s.micRecorder = null;
  s.sttAbort?.abort();
  if (s.sttReqId) cancelAudioRequest(s.sttReqId);
  s.sttAbort = null;
  s.sttReqId = null;
}

async function toggleChatMic(ctx) {
  const s = ctx.state;
  if (!s.voice.sttModelId) return;
  // Barge-in: starting dictation stops active TTS, and unlocks Web Audio on
  // iOS Safari while inside the tap gesture if auto-speak is enabled.
  stopChatSpeech(ctx);
  if (s.voice.autoSpeak && s.ttsModels?.length) s.ttsPlayer?.unlock?.();

  if (s.micRecorder) {
    if (s.micTimer) {
      clearInterval(s.micTimer);
      s.micTimer = null;
    }
    const rec = s.micRecorder;
    s.micRecorder = null;
    s.micBtn.setAttribute('aria-pressed', 'false');
    s.micBtn.classList.remove('btn--recording');
    s.micBtn.disabled = true;
    showStatus(ctx, 'Transcribing…');
    try {
      const out = await rec.stop();
      if (!ctx.alive) return;
      const ac = ctx.linkedController();
      const reqId = requestId();
      s.sttAbort = ac;
      s.sttReqId = reqId;
      try {
        const res = await transcribeWav({
          model: s.voice.sttModelId,
          wavBlob: out.blob,
          filename: 'chat-dictation.wav',
          signal: ac.signal,
          reqId,
        });
        if (!ctx.alive) return;
        const transcript = (res.text || '').trim();
        if (transcript) {
          const existing = s.textarea.value;
          s.textarea.value = existing
            ? `${existing}${/\s$/.test(existing) ? '' : ' '}${transcript}`
            : transcript;
          autoGrow(s.textarea);
          s.textarea.focus();
          const ms = res.performance?.latency_ms != null ? ` (${Math.round(res.performance.latency_ms)} ms)` : '';
          showStatus(ctx, `Transcribed${ms}.`);
        } else {
          showStatus(ctx, 'No speech detected.');
        }
      } finally {
        ac.abort();
        if (s.sttAbort === ac) { s.sttAbort = null; s.sttReqId = null; }
      }
    } catch (err) {
      if (ctx.alive && err.name !== 'AbortError') {
        showStatus(ctx, `Transcription failed: ${err.message}`, true);
      }
    } finally {
      if (ctx.alive) refreshMicBtn(ctx);
    }
    return;
  }

  try {
    s.micRecorder = await startMicRecorder({ targetSampleRate: 16000 });
    if (!ctx.alive) { await s.micRecorder.cancel(); return; }
    s.micBtn.setAttribute('aria-pressed', 'true');
    s.micBtn.classList.add('btn--recording');
    refreshMicBtn(ctx);
    showStatus(ctx, 'Recording 0.0s… (press Mic again to transcribe, Esc to cancel)');
    s.micTimer = setInterval(() => {
      if (ctx.alive && s.micRecorder) {
        showStatus(ctx, `Recording ${s.micRecorder.elapsedSeconds().toFixed(1)}s… (press Mic to transcribe)`);
      }
    }, 150);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Microphone error: ${err.message}`, true);
  }
}

async function speakChatMessage(ctx, msg) {
  const s = ctx.state;
  const key = String(msgKey(msg));
  if (s.voice.speakingMsgId === key && s.ttsPlayer.isPlaying()) {
    stopChatSpeech(ctx);
    return;
  }
  const row = s.ttsModels.find((m) => m.id === s.voice.ttsModelId) || pickBestTtsModel(s.ttsModels);
  if (!row) return;
  s.ttsPlayer?.unlock?.();
  const maxChars = row.engine?.audio?.limits?.max_input_chars || 4096;
  const spoken = stripMarkdownForSpeech(msg.content, Math.min(maxChars, 4096));
  if (!spoken) return;

  stopChatSpeech(ctx);
  s.voice.speakingMsgId = key;
  syncSpeakButtons(ctx);
  const payload = buildSpeechPayload({
    model: row.id,
    modelRow: row,
    input: spoken,
    voice: s.voice.ttsVoice || 'default',
    instruct: row.engine?.audio?.tts_model_type === 'voice_design'
      ? 'Clear, natural conversational voice.'
      : null,
    responseFormat: 'pcm',
    stream: true,
  });
  try {
    await s.ttsPlayer.speak({
      payload,
      signal: ctx.signal,
      onFirstChunk: ({ firstChunkMs, voiceCache }) => {
        if (!ctx.alive || s.voice.speakingMsgId !== key) return;
        const cacheNote = voiceCache && voiceCache !== 'na' ? ` · ${voiceCache}` : '';
        showStatus(ctx, `Speaking (${Math.round(firstChunkMs)} ms TTFA${cacheNote})…`);
      },
    });
    if (ctx.alive && s.voice.speakingMsgId === key) {
      s.voice.speakingMsgId = null;
      syncSpeakButtons(ctx);
      if (s.statusEl?.textContent?.startsWith('Speaking')) showStatus(ctx, '');
    }
  } catch (err) {
    if (ctx.alive && s.voice.speakingMsgId === key) {
      s.voice.speakingMsgId = null;
      syncSpeakButtons(ctx);
      if (err.name !== 'AbortError') {
        showStatus(ctx, `Speech failed: ${err.message}`, true);
      }
    }
  }
}

function buildChatVoicePanel(ctx) {
  const s = ctx.state;
  const hasStt = Boolean(s.sttModels?.length);
  const hasTts = Boolean(s.ttsModels?.length);
  if (!hasStt && !hasTts) return null;

  const kids = [];
  if (hasStt) {
    const sttSel = createEl('select', { class: 'input', id: 'chat-voice-stt' },
      s.sttModels.map((m) => createEl('option', { value: m.id }, [
        isAneAudio(m) ? `${m.id} (ANE)` : m.id,
      ])));
    sttSel.value = s.voice.sttModelId || s.sttModels[0].id;
    sttSel.addEventListener('change', () => {
      s.voice.sttModelId = sttSel.value;
      refreshMicBtn(ctx);
    });
    kids.push(createEl('div', { class: 'audio__field' }, [
      createEl('label', { for: 'chat-voice-stt', class: 'audio__label' }, ['Dictation model (STT)']),
      sttSel,
    ]));
  }
  if (hasTts) {
    const voiceSel = createEl('select', { class: 'input', id: 'chat-voice-speaker' });
    const populateVoices = (modelId) => {
      const row = s.ttsModels.find((m) => m.id === modelId);
      const { builtin, registered } = listTtsVoices(row);
      voiceSel.replaceChildren();
      if (builtin.length) {
        voiceSel.append(createEl('optgroup', { label: 'Built-in speakers' },
          builtin.map((v) => createEl('option', { value: v }, [v]))));
      }
      if (registered.length) {
        voiceSel.append(createEl('optgroup', { label: 'Registered voices' },
          registered.map((v) => createEl('option', { value: v }, [v]))));
      }
      if (!builtin.length && !registered.length) {
        voiceSel.append(createEl('option', { value: 'default' }, ['default']));
      }
      if ([...voiceSel.options].some((o) => o.value === s.voice.ttsVoice)) {
        voiceSel.value = s.voice.ttsVoice;
      } else {
        s.voice.ttsVoice = voiceSel.options[0]?.value || 'default';
        voiceSel.value = s.voice.ttsVoice;
      }
    };
    const ttsSel = createEl('select', { class: 'input', id: 'chat-voice-tts' },
      s.ttsModels.map((m) => createEl('option', { value: m.id }, [m.id])));
    ttsSel.value = s.voice.ttsModelId || s.ttsModels[0].id;
    populateVoices(ttsSel.value);
    ttsSel.addEventListener('change', () => {
      s.voice.ttsModelId = ttsSel.value;
      populateVoices(ttsSel.value);
    });
    voiceSel.addEventListener('change', () => { s.voice.ttsVoice = voiceSel.value; });

    const autoCheck = createEl('input', {
      type: 'checkbox',
      id: 'chat-voice-autospeak',
      checked: s.voice.autoSpeak,
    });
    autoCheck.addEventListener('change', () => {
      s.voice.autoSpeak = autoCheck.checked;
      if (autoCheck.checked) s.ttsPlayer?.unlock?.();
    });

    kids.push(
      createEl('div', { class: 'audio__field' }, [
        createEl('label', { for: 'chat-voice-tts', class: 'audio__label' }, ['Read-aloud model (TTS)']),
        ttsSel,
      ]),
      createEl('div', { class: 'audio__field' }, [
        createEl('label', { for: 'chat-voice-speaker', class: 'audio__label' }, ['Voice']),
        voiceSel,
      ]),
      createEl('div', { class: 'audio__check-row' }, [
        autoCheck,
        createEl('label', { for: 'chat-voice-autospeak' }, ['Auto-speak completed replies']),
      ]),
    );
  }
  kids.push(createEl('a', { href: '#/audio', class: 'btn btn--sm' }, ['Open Audio playground']));
  return createEl('details', { class: 'drawer-section chat-voice-panel' }, [
    createEl('summary', {}, ['Voice (STT / TTS)']),
    createEl('div', { class: 'chat-voice-panel__body' }, kids),
  ]);
}

// Residency rides the option label (● resident / ○ idle) so the load cost is
// visible in the act of choosing -- the only moment it can influence the
// choice. Values stay bare ids; titles spell the state out for AT/hover.
// Until the first residency fetch lands, labels are plain ids (no dot is an
// honest "don't know", a hollow dot would be a claim).
//
// NOT the same function as notebook.js's `fillModelSelect` despite the shared
// name: this one renders residency (dots + titles), notebook's is a four-line
// wrapper over the shared `fillOptions`. Same name, different feature -- do
// not "deduplicate" them.
function fillModelSelect(ctx) {
  const s = ctx.state;
  const prev = s.modelSelect.value;
  s.modelSelect.replaceChildren(...s.models.map((m) => {
    const label = s.loadedKnown
      ? `${s.loadedIds.has(m.id) ? '●' : '○'} ${m.id}`
      : m.id;
    return createEl('option', {
      value: m.id,
      title: s.loadedKnown ? (s.loadedIds.has(m.id) ? `${m.id} — loaded` : `${m.id} — not loaded`) : m.id,
    }, [label]);
  }));
  if (prev && s.models.some((m) => m.id === prev)) s.modelSelect.value = prev;
}

// Non-fatal residency read (admin list). Refreshed at mount, after Load now,
// and after each completed generation -- a send can load the target AND evict
// the previous resident (max_loaded_models=1), so completion is exactly when
// the dots go stale. No polling: it fights the metrics cache and burns phone
// battery; these three moments are when the answer actually changes.
// The option schema's load-setting fields per provider, once per mount (the
// schema changes only with the server's code). Non-fatal: without it the
// panel still offers the context size, which is ctx_size's own control.
async function refreshLoadFields(ctx) {
  const s = ctx.state;
  try {
    const data = await api.adminModelOptions({ signal: ctx.signal });
    if (!ctx.alive) return;
    s.loadFields = Object.fromEntries(Object.entries(data.providers ?? {}).map(
      ([provider, p]) => [provider, (p.fields ?? []).filter((f) => f.load_setting)]));
  } catch {
    return;
  }
  refreshLoadBtn(ctx);
}

async function refreshLoadedIds(ctx) {
  const s = ctx.state;
  try {
    const data = await api.adminListModels({ signal: ctx.signal });
    if (!ctx.alive) return;
    s.loadedIds = new Set((data.models ?? []).filter((m) => m.loaded).map((m) => m.id));
    // The whole row, ONE map: provider (gates the context control and the
    // continuation asymmetry in the editor), config with the stored
    // ctx_size, and `engine` (the engine contract: the context ceiling and
    // what the resident process actually got, via js/engine.js).
    s.adminRows = new Map((data.models ?? []).map((m) => [m.id, m]));
    s.loadedKnown = true;
  } catch {
    return; // keep the last known state; the UI never guesses residency
  }
  fillModelSelect(ctx);
  refreshLoadBtn(ctx);
  refreshThinkBtn(ctx);
  // A load or an eviction changes whether staged images can be priced.
  priceStagedImages(ctx);
  // Provider just became known, and an editor opened before it landed is
  // missing its Save & Continue button. Re-render so the row catches up here
  // rather than at whatever unrelated render happens next. Only rows whose
  // signature moved rebuild -- for a residency fetch that is the open editor
  // and nothing else -- and the rebuild carries the typed text across, so the
  // catch-up cannot cost anyone a draft.
  if (s.activeId) renderMessages(ctx);
}

function refreshLoadBtn(ctx) {
  const s = ctx.state;
  const id = s.modelSelect.value;
  s.loadPanel.refresh();
  // Cold: Load pays the load now. Resident with a different load setting
  // chosen, or with saved changes that apply only at the next load (the
  // admin row's stale_reload_fields: a config save, a template file edit):
  // Reload restarts the process -- the cases a loaded model has a reason to
  // show the button at all.
  const cold = isCold(ctx, id);
  const changed = s.loadPanel.changed();
  const stale = cold ? [] : (s.adminRows.get(id)?.stale_reload_fields ?? []);
  s.loadNowBtn.textContent = cold ? 'Load' : 'Reload';
  s.loadNowBtn.title = cold
    ? 'Load this model now so the first message does not pay for it'
    : changed ? 'Restart this model with the chosen load settings'
      : `Restart this model to apply saved changes (${stale.join(', ')})`;
  s.loadNowBtn.hidden = !((cold || changed || stale.length) && !s.loadNowBtn.dataset.busy);
  // On a phone the load controls live in the strip under the readout line,
  // which used to open only when that line was tapped, while the status line
  // said "press Load". The strip now shows whenever a load is on offer.
  s.barEl?.classList.toggle('chat__bar--load-offered', !s.loadNowBtn.hidden);
  paintEngineChip(ctx);
}

function setBarPanelOpen(ctx, open) {
  const s = ctx.state;
  const next = Boolean(open);
  s.barEl?.classList.toggle('chat__bar--panel-open', next);
  s.enginePanelEl.hidden = !next;
  s.engineChip?.setAttribute('aria-expanded', next ? 'true' : 'false');
  s.readoutBtn?.setAttribute('aria-expanded', next ? 'true' : 'false');
  if (next) paintEnginePanel(ctx);
}

function paintEngineChip(ctx) {
  const s = ctx.state;
  const engine = s.adminRows.get(s.modelSelect.value)?.engine;
  const runtime = readFact(engine?.runtime);
  s.engineChip.hidden = !runtime;
  if (runtime) {
    s.engineChip.textContent = runtime;
  } else if (!matchMedia('(max-width: 767px)').matches) {
    // On desktop the engine chip is the only opener: if it vanishes, close its
    // panel so it does not sit open describing nothing. On phone the readout
    // line opens the panel for the load controls as well, which remain live
    // even when the model's row has no runtime fact.
    setBarPanelOpen(ctx, false);
  }
  if (!s.enginePanelEl.hidden) paintEnginePanel(ctx);
  paintDecodingChip(ctx);
  paintReadout(ctx);
}

function currentDecodingSummary(ctx) {
  const s = ctx.state;
  const id = s.modelSelect?.value;
  return activeDecodingSummary({
    caps: currentCaps(ctx),
    params: {
      layer_contrast: getSetting('layer_contrast'),
      loop_contrast: getSetting('loop_contrast'),
      steering: getSetting('steering'),
    },
    adminRow: id ? s.adminRows?.get(id) ?? null : null,
    thinkingActive: effectiveThinking(ctx),
  });
}

function paintDecodingChip(ctx) {
  const s = ctx.state;
  if (!s.decodingChip) return;
  const { labels, details } = currentDecodingSummary(ctx);
  s.decodingChip.hidden = labels.length === 0;
  if (labels.length > 0) {
    s.decodingChip.textContent = labels.join(' · ');
    s.decodingChip.title = details.join('\n');
  }
}

function paintEnginePanel(ctx) {
  const s = ctx.state;
  s.enginePanelEl.replaceChildren(
    renderEngineCompact(s.adminRows.get(s.modelSelect.value)?.engine));
}

function paintReadout(ctx) {
  const s = ctx.state;
  if (!s.readoutBtn) return;
  const id = s.modelSelect?.value;
  const row = id ? s.adminRows?.get(id) : null;
  const engine = row?.engine;
  const parts = [];

  const runtime = readFact(engine?.runtime);
  if (runtime) parts.push(runtime);

  const ctxSelectEl = s.barEl?.querySelector('.chat__ctx-select');
  const chosenCtx = ctxSelectEl && !ctxSelectEl.closest('[hidden]') && ctxSelectEl.value
    ? Number(ctxSelectEl.value) : null;
  const runningCtx = row?.loaded ? contextRunning(row) : null;
  const storedCtx = row?.config?.ctx_size;
  const ceilingCtx = contextCeiling(row);
  const ctxVal = (Number.isFinite(chosenCtx) && chosenCtx > 0 ? chosenCtx : null)
    ?? runningCtx ?? storedCtx ?? ceilingCtx;
  if (ctxVal) parts.push(`ctx ${formatTokens(ctxVal)}`);

  if (id && isCold(ctx, id)) parts.push('cold');

  const lastAssistant = [...(s.messages ?? [])].reverse()
    .find((m) => m.role === 'assistant' && m.stats);
  const cache = lastAssistant?.stats?.cache;
  if (cache) {
    if (cache.outcome === 'reused') {
      parts.push(`cache ${formatTokens(cache.cached_tokens)}/${formatTokens(cache.prompt_tokens)}`);
    } else {
      parts.push(cache.outcome === 'miss' ? 'cache miss' : 'cache not used');
    }
    if (cache.vision_total_images != null && cache.vision_total_images > 0) {
      parts.push(`v-hit ${cache.vision_cached_images ?? 0}/${cache.vision_total_images}`);
    }
  } else {
    const reuse = readFact(engine?.cache?.reuse_class)
      ?? readFact(engine?.cache?.reuse_mode)
      ?? readFact(engine?.cache?.reuse);
    if (reuse != null) parts.push(`cache ${reuse}`);
  }

  if (lastAssistant?.stats?.generation_tps != null) {
    parts.push(`${lastAssistant.stats.generation_tps.toFixed(1)} tok/s`);
  }

  if (s.presetChip && !s.presetChip.hidden && s.presetChip.textContent) {
    parts.push(`preset: ${s.presetChip.textContent}`);
  }

  const decoding = currentDecodingSummary(ctx);
  if (decoding.labels.length > 0) {
    parts.push(...decoding.labels);
  }

  const sysText = s.sysPromptChip?.textContent || 'No system prompt';
  parts.push(sysText);

  const text = parts.join(' · ');
  s.readoutBtn.textContent = text;
  s.readoutBtn.setAttribute('aria-label', `${text}. Tap to toggle load controls and engine details.`);
}

async function loadModelNow(ctx) {
  const s = ctx.state;
  const id = s.modelSelect.value;
  if (!id || s.loadNowBtn.dataset.busy) return;
  // Not while a reply is being generated: loading or restarting a model can
  // evict or kill the one that is generating. After it finishes, Load works.
  if (s.stream || s.remoteGenerating) {
    showStatus(ctx, 'A reply is still being generated — load after it finishes.');
    return;
  }
  s.loadNowBtn.dataset.busy = '1';
  s.loadNowBtn.disabled = true;
  s.modelSelect.disabled = true;
  s.loadPanel.setEnabled(false);
  // A model with load settings goes through the server-owned reload WITH
  // the choices (the server persists them and skips the restart when nothing
  // changed); a provider with none keeps the plain load.
  // A resident model with saved changes pending (stale_reload_fields) and no
  // load settings to send (MLX) restarts through the bare reload: a plain
  // load of a resident model is a no-op.
  const choices = s.loadPanel.choicesToSend();
  const stale = !isCold(ctx, id) && (s.adminRows.get(id)?.stale_reload_fields ?? []).length > 0;
  const restarting = !isCold(ctx, id) && (choices != null || stale);
  const chosen = s.loadPanel.describe(choices);
  showStatus(ctx, !restarting ? `Loading ${id}…`
    : choices != null ? `Restarting ${id} with ${chosen || 'auto settings'}…`
      : `Restarting ${id} to apply saved changes…`);
  let summary = null;
  try {
    const result = choices != null
      ? await api.adminReloadModel(id, true, choices)
      : stale ? await api.adminReloadModel(id, true)
        : await api.adminLoadModel(id, true);
    if (!ctx.alive) return;
    if (result?.warm_error) {
      showStatus(ctx, `Loaded, but the warm-up generation failed: ${result.warm_error}`, true);
    } else {
      summary = result?.warm_ms != null
        ? `${id} loaded and warmed in ${(result.warm_ms / 1000).toFixed(1)}s.`
        : `${id} loaded.`;
      showStatus(ctx, summary);
    }
  } catch (err) {
    if (!ctx.alive) return;
    showStatus(ctx, `Load failed: ${err.message}`, true);
  } finally {
    delete s.loadNowBtn.dataset.busy;
    s.loadNowBtn.disabled = false;
    s.modelSelect.disabled = false;
    s.loadPanel.setEnabled(true);
  }
  if (!ctx.alive) return;
  await refreshLoadedIds(ctx);
  // Say what the process actually got, once the row can tell us: for Auto
  // that is the only place the number exists.
  const running = contextRunning(s.adminRows.get(id));
  if (summary && running && ctx.alive) showStatus(ctx, `${summary} Context ${formatTokens(running)}.`);
}

// What committing this switch would actually do to THIS conversation.
// Returned lines gate the confirm flow: empty = clean switch, commit
// silently. The thinking note is informational and deliberately does NOT
// trigger the flow on its own -- the toggle disappearing is its own visible
// signal, and a confirm dialog for a reversible toggle hide trains
// click-through (it rides along only when a real warning is already showing).
//
// Only LOSS gates: content this model cannot read. A cold target is NOT a
// warning -- changing model means paying for that model, so there is no
// decision to put behind a button, and the confirm was pure friction on the
// commonest path (nothing resident yet, where it also claimed an eviction
// that could not happen). Load cost is DISCLOSED instead, in three
// non-blocking places: the ○ in the option label, the Load button, and --
// the one that was actually missing -- a live status while the send waits
// on the load (sendMessage). Owner call 2026-08-11: state what is
// happening, do not ask permission for the inevitable.
function switchWarnings(ctx, to) {
  const s = ctx.state;
  const target = s.models.find((m) => m.id === to);
  const caps = target?.capabilities ?? [];
  const lines = [];

  const count = (type) => s.messages.reduce(
    (n, m) => n + (m.content_blocks?.filter((b) => b.type === type).length ?? 0), 0);
  const images = count('image');
  const audio = count('audio');
  const video = count('video');
  const sysImages = s.systemMedia?.length ?? 0;
  if (sysImages && !caps.includes('system_media')) {
    lines.push(`This conversation has ${sysImages} system prompt image${sysImages === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — its template does not support system media.');
  }
  if (images && !caps.includes('vision')) {
    lines.push(`This conversation has ${images} image${images === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot read them.');
  }
  if (audio && !caps.includes('audio')) {
    lines.push(`This conversation has ${audio} audio clip${audio === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot hear them.');
  }
  if (video && !caps.includes('video')) {
    lines.push(`This conversation has ${video} video clip${video === 1 ? '' : 's'}. `
      + 'They will be dropped from every request to this model — it cannot watch them.');
  }
  // Settings the target cannot use are not a warning: they are removed on
  // commit and named then (commitModelSwitch), which destroys nothing the
  // user cannot pick again, so only-loss-gates says disclose, not interrupt.
  return lines;
}

// Inline in the chat status area, per the switching design -- NOT a modal (a
// modal would block reading the very conversation being decided about). The
// select keeps showing the unconfirmed target; Cancel reverts it.
function showSwitchWarning(ctx, to, lines, onConfirm, onCancel) {
  const s = ctx.state;
  const confirmBtn = createEl('button', { class: 'btn btn--sm' }, ['Switch anyway']);
  const cancelBtn = createEl('button', { class: 'btn btn--sm' }, ['Cancel']);
  confirmBtn.addEventListener('click', onConfirm);
  cancelBtn.addEventListener('click', onCancel);
  s.switchWarnEl.replaceChildren(createEl('div', { class: 'chat__switch-warning' }, [
    createEl('div', {}, [`Switching to ${to}:`]),
    ...lines.map((l) => createEl('div', { class: 'chat__switch-line' }, [l])),
    createEl('div', { class: 'chat__switch-actions' }, [cancelBtn, confirmBtn]),
  ]));
  s.switchWarnEl.hidden = false;
}

function clearSwitchWarning(ctx) {
  const el = ctx.state.switchWarnEl;
  if (!el || el.hidden) return;
  el.hidden = true;
  el.replaceChildren();
}

function commitModelSwitch(ctx, to) {
  const s = ctx.state;
  clearSwitchWarning(ctx); // committing answers it, whichever path got here
  // The select already shows `to`, so this judges the destination: what it
  // cannot use leaves the panel and the conversation's params (the PUT the
  // change fires is a metadata write, open while a run is held), named below.
  const removed = droppedNote(reconcileSettings(currentModel(ctx)));

  // A reply in flight is LEFT ALONE (owner, 2026-11-24). Its request named its
  // model when it launched, so it finishes on that model, on screen, and its
  // saved rows are adopted the ordinary way; the switch is about the NEXT
  // message. This used to abort the fetch "so the old model stops generating",
  // which it never did: an abort ends the subscription and the server's run
  // carries on (conversation_generate_api._Run). What the abort did do was
  // drop the partial from view and leave the page on "still generating on the
  // server", Send refusing, for a run it had been watching a moment earlier.
  const midReply = Boolean(s.stream) && s.stream.targetConvId === s.activeId;
  s.committedModelId = to;
  closePromptPreview(ctx); // it showed what the previous model would be sent
  // Say what this costs instead of asking whether to pay it. Silent about the
  // load when the target is resident or residency is still unknown: a guess
  // would be worse than nothing (same rule as the dots).
  const cold = isCold(ctx, to);
  const notes = [];
  if (midReply) {
    notes.push(`The reply in progress finishes on the previous model. Your next message ${cold ? 'loads' : 'uses'} ${to}.`);
  } else if (cold) {
    notes.push(`${to} is not loaded — your first message loads it, or press Load to do it now.`);
  }
  if (removed) notes.push(removed);
  // With nothing to say this clears a line left by an earlier switch. It must
  // not clear the line that says a run is still going on the server: that
  // line is the explanation for the Stop button beside it.
  if (notes.length || !isGeneratingNote(s.statusEl.textContent)) showStatus(ctx, notes.join(' '));
  if (s.activeId) {
    const convId = s.activeId;
    api.updateConversation(convId, { model_id: to })
      .catch((err) => {
        console.warn('model_id save failed', err);
        // The select and the list row already show `to`. Unsaid, the next
        // visit quietly reopens this conversation on its previous model.
        if (ctx.alive && s.activeId === convId) {
          showStatus(ctx, `The model choice was not saved (${err.message}). `
            + 'This conversation may reopen on its previous model.', true);
        }
      });
    const conv = s.conversations.find((c) => c.id === s.activeId);
    if (conv) conv.model_id = to;
  }
  // Capability-gated controls (enable_thinking) must track the model: force
  // an open drawer to rebuild here, not only on its next open.
  drawer.requestRebuild({ force: true });
  refreshThinkBtn(ctx);
  refreshAttachBtn(ctx);
  refreshLoadBtn(ctx);
  // What a staged image costs is a fact about THIS model.
  priceStagedImages(ctx);
  // Per-message drop disclosures depend on the current model's caps.
  renderMessages(ctx);
}

// Visible only for thinking-capable models (mirrors the drawer's requiresCap
// gate); pressed = explicit true. Re-run on model switch, conversation
// hydrate, and any settings change.
function refreshThinkBtn(ctx) {
  const s = ctx.state;
  // same gate as the drawer control -- read the cap from PARAM_META so
  // the two can never disagree on the capability name
  s.thinkBtn.hidden = !currentCaps(ctx).includes(PARAM_META.enable_thinking.requiresCap);
  const explicit = getSetting('enable_thinking');
  const on = effectiveThinking(ctx);
  s.thinkBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
  s.thinkBtn.title = explicit == null
    ? `Thinking: ${on ? 'on' : 'off'} (model default)`
    : `Thinking: ${on ? 'on' : 'off'}`;
  paintDecodingChip(ctx);
  paintReadout(ctx);
}

// The model's own thinking default, off the /v1/models row (it has carried
// thinking_default since v1.79.63, so it is known from the first paint; the
// admin row reports the same server-derived value and is not consulted --
// two sources for one fact only leaves room for them to disagree). Null
// until the models list lands. notebook.js reads the same row the same way.
function currentModelRow(ctx) {
  const s = ctx.state;
  return s.models.find((m) => m.id === s.modelSelect.value) ?? null;
}

// The selected model's own thinking controls (plan W2), off its row.
function currentThinking(ctx) {
  return rowThinking(currentModelRow(ctx));
}

// What the settings rule judges against (settings.rowModel); null until the
// models list lands, and then nothing is removed.
function currentModel(ctx) {
  return rowModel(currentModelRow(ctx));
}

function currentThinkingDefault(ctx) {
  return currentModelRow(ctx)?.thinking_default ?? null;
}

function currentProvider(ctx) {
  const s = ctx.state;
  return s.adminRows?.get(s.modelSelect.value)?.provider
    ?? currentModelRow(ctx)?.provider
    ?? null;
}

// Whether the next reply thinks: the panel's explicit value, else the
// model's default as the server reports it. The same resolution the server
// runs (request > the model's config > capability), read off its answer rather
// than re-derived.
function effectiveThinking(ctx) {
  // A stored level that renders as thinking-off (`depth.off`) is off, the
  // same answer the drawer's control shows.
  const thinking = currentThinking(ctx);
  const choice = thinkingChoice(thinking, {
    enable_thinking: getSetting('enable_thinking'),
    reasoning_effort: getSetting('reasoning_effort'),
  });
  if (choice === 'off') return false;
  if (choice !== '') return true;
  if (currentThinkingDefault(ctx) !== true) return false;
  return !defaultDepthIsOff(thinking, currentModelRow(ctx)?.sampler_defaults);
}

// ---------------------------------------------------------------------------
// prompt preview: the exact string the model will be fed (v1.79.62). The
// panel itself is prompt-preview.js; the two entries below (composer, and
// the editor's button in buildEditEl) decide WHICH prompt to ask for.
// ---------------------------------------------------------------------------

// Composer entry: the draft as the next user turn (append mode).
async function previewNextPrompt(ctx) {
  const s = ctx.state;
  if (!s.activeId) { showStatus(ctx, 'Start a conversation to preview its prompt.', true); return; }
  const host = s.promptPreviewEl;
  const close = () => closePromptPreview(ctx);
  const draft = s.textarea.value.trim();
  // Anchored to the conversation and model it was asked for: an answer that
  // lands after either moved describes something no longer on screen.
  const convId = s.activeId;
  const model = s.modelSelect.value;
  const current = () => ctx.alive && s.activeId === convId && s.modelSelect.value === model;
  try {
    const body = await api.previewPrompt(convId, {
      mode: 'append',
      user_content: draft || undefined,
      overrides: { model, ...samplerParams(currentModel(ctx)) },
    });
    if (!current()) return;
    paintPromptPreview(host, body, close);
  } catch (err) {
    if (current()) paintPromptPreviewError(host, err.message, close);
  }
}

// The composer's preview states what one conversation would send to one model
// from one draft. It is closed whenever any of the three moves (send, a
// conversation switch, a model switch); left open it describes the wrong
// prompt, and on a phone its only other exit is its own small Close.
function closePromptPreview(ctx) {
  const host = ctx.state.promptPreviewEl;
  if (!host || host.hidden) return;
  host.hidden = true;
  host.replaceChildren();
}

// Attach button follows the model's input modalities (capabilities, not the
// descriptive `modalities` field -- caps are what the server will actually
// serve). Hidden for text-only models; the picker accepts exactly what the
// model takes. Runs everywhere refreshThinkBtn runs.
function formatList(items) {
  if (items.length <= 1) return items[0] ?? '';
  if (items.length === 2) return `${items[0]} or ${items[1]}`;
  return `${items.slice(0, -1).join(', ')} or ${items[items.length - 1]}`;
}

function refreshAttachBtn(ctx) {
  const s = ctx.state;
  const caps = currentCaps(ctx);
  const vision = caps.includes('vision');
  const audio = caps.includes('audio');
  const video = caps.includes('video');
  s.attachBtn.hidden = !(vision || audio || video);
  s.fileInput.accept = [vision && 'image/*', audio && 'audio/*', video && 'video/*']
    .filter(Boolean).join(',');
  const names = [vision && 'images', audio && 'audio', video && 'video'].filter(Boolean);
  const label = names.length ? `Attach ${formatList(names)}` : 'Attach media';
  s.attachBtn.title = label;
  s.attachBtn.setAttribute('aria-label', label);
  // The drop overlay's text (CSS reads it via content: attr()). It names what
  // THIS model takes, including the text-only case -- an overlay that says
  // "drop images" over a model that can't read them would be a lie the user
  // only discovers after dropping.
  if (s.threadEl) {
    s.threadEl.dataset.dropLabel = names.length
      ? `Drop ${formatList(names)} to attach`
      : 'This model takes text only';
  }
}

function currentCaps(ctx) {
  const model = ctx.state.models.find((m) => m.id === ctx.state.modelSelect.value);
  return model?.capabilities ?? [];
}

// ---------------------------------------------------------------------------
// system prompt (per-conversation) + presets (saved prompt/sampler bundles)
// ---------------------------------------------------------------------------

// The preset-apply write path (the bar's setPrompt adapter): state now, PUT
// if a conversation exists (explicit null clears server-side). With no active
// conversation the value rides along until a create gives it a home. The
// textarea has its own path -- per-keystroke state + debounced PUT via the
// shared prompt-section factory (buildPromptSection below); both converge on
// putSystemPrompt.

// Thin delegates to the shared writer (document-writer.js). What stays here is
// only what is genuinely this page's: which api function to call, and the
// pre-create guard below.
function putSystemPrompt(ctx, docId, value, opts) {
  return ctx.state.docWriter.putSystemPrompt(docId, value, opts);
}

function putSystemMedia(ctx, docId, blocks) {
  const s = ctx.state;
  return s.docWriter.putSystemMedia(docId, blocks).then((saved) => {
    if (ctx.alive && saved && s.activeId === docId) {
      s.systemMedia = saved.system_media ?? [];
      s.promptSection?.refreshMedia?.();
      paintSysPromptChip(ctx);
      s.presetBar.updateProvenance();
    }
    return saved;
  });
}

function setSystemMedia(ctx, blocks, ownerId = ctx.state.activeId) {
  const s = ctx.state;
  const next = Array.isArray(blocks) ? blocks : [];
  if (ownerId === s.activeId) {
    s.systemMedia = next;
    s.promptSection?.refreshMedia?.();
    paintSysPromptChip(ctx);
  }
  if (!ownerId) return;
  putSystemMedia(ctx, ownerId, next);
}

// GENUINELY duplicated with notebook.js (both written in the same commit, not
// drifted). The WRITE is already shared -- document-writer.js owns
// setAppliedPreset(docId, presetId); what is copied here is the state adapter
// and the pre-create rule below. Change one, change the other.
function setAppliedPreset(ctx, presetId) {
  const s = ctx.state;
  s.appliedPresetId = presetId;
  if (!s.activeId) return; // pre-create draft: the stamp rides in state only
  s.docWriter.setAppliedPreset(s.activeId, presetId);
}

function setSystemPrompt(ctx, value) {
  const s = ctx.state;
  // Cancel any pending debounced keystroke write from the prompt box before
  // preset Apply writes and rebuilds the drawer (FB-58).
  s.promptSection?.cancel?.();
  const changed = value !== s.systemPrompt;
  s.systemPrompt = value;
  if (!s.activeId) {
    writeDraftPrompt(value); // no conversation owns it yet -- park it
    return;
  }
  if (!changed) return; // no-op PUTs skipped (preset re-apply)
  putSystemPrompt(ctx, s.activeId, value);
}

// All system-prompt PUTs serialize through one per-mount chain: the
// textarea's blur-flush and a preset-apply's write are separate fetches
// issued milliseconds apart, and without ordering the stale one could land
// last server-side (pre-existing class, /code-review 2026-07-23; localhost
// keep-alive makes it near-unobservable, but the chain closes it outright).

// Chat builds a NEW section per drawer build (the drawer forces a rebuild on
// every conversation switch), so the shared factory's construction-time
// owner capture already gives per-conversation isolation for free -- no
// setValue call needed here.
// Persist the applied-preset stamp onto the active conversation. Explicit
// stamps only (the preset bar calls this from apply/save/delete) -- see the
// provenance note in preset-bar.js.

function buildPromptSection(ctx) {
  const s = ctx.state;
  // One live section at a time: releasing the one this render replaces
  // flushes its pending write and drops its hide hook, so hooks don't pile
  // up across renders and two sections never both answer one hide.
  s.promptSection?.release();
  s.promptSection = createPromptSection(ctx, {
    owner: () => s.activeId,
    get: () => s.systemPrompt,
    set: (v) => {
      s.systemPrompt = v;
      // With no conversation the factory's persist is a deliberate no-op
      // (builtFor is null) -- park the draft here instead, per keystroke.
      if (!s.activeId) writeDraftPrompt(v);
    },
    persist: (v, id, opts) => putSystemPrompt(ctx, id, v, opts),
    getMedia: () => s.systemMedia,
    setMedia: (blocks, id) => setSystemMedia(ctx, blocks, id),
    canAttachMedia: () => currentCaps(ctx).includes('system_media'),
    getVision: () => currentVisionGeometry(ctx),
    getImageBudget: () => currentBudgetTokens(ctx),
    onStatus: (text, isError) => showStatus(ctx, text, isError),
    onEdit: () => s.presetBar.updateProvenance(), // prompt edits move the provenance line live
    label: 'System prompt for this conversation',
  });
  return s.promptSection;
}


function showStatus(ctx, text, isError = false) {
  setStatus(ctx.state.statusEl, text, isError);
}

// Phase 0 loud guards (plan_chat_orchestration.md). A user action refused
// because of a live stream must SAY so: the silent returns these replace were
// indistinguishable from a broken button, worst during the pre-first-token
// window of a cold load when nothing visibly streams. role="status" on the
// line makes this audible to AT as well as visible.
function refuseWhileStreaming(ctx) {
  // First: while a conversation's rows are on their way, what is on screen is
  // still the previous conversation (selectConversation).
  if (ctx.state.loadingId) {
    showStatus(ctx, 'This conversation is still loading — try again in a moment.');
    return true;
  }
  if (!ctx.state.stream && ctx.state.remoteGenerating) {
    showStatus(ctx, 'This conversation is still generating on the server — press Stop, or wait for it to finish.');
    return true;
  }
  if (!ctx.state.stream) return false;
  // (The v1.64 pendingSave latch is gone with Phase 2: the server persists
  // BEFORE its stream ends, so there is no client-save window to guard.)
  showStatus(ctx, 'A response is still streaming — wait for it to finish, or press Stop.');
  return true;
}


// The system-prompt chip: what prompt is in force, where it came from, and
// whether it still matches that source. Four states, each one a claim the
// user can check by clicking through to the text itself.
function paintSysPromptChip(ctx) {
  const s = ctx.state;
  const chip = s.sysPromptChip;
  if (!chip) return;
  const { prompt, presetName, modified } = s.presetBar.promptState();
  const mediaCount = s.systemMedia?.length ?? 0;

  let label;
  if (!prompt && !mediaCount) label = 'No system prompt';
  else if (!prompt) label = `System media: ${mediaCount} ${mediaCount === 1 ? 'image' : 'images'}`;
  else if (!presetName) label = 'System prompt: custom';
  else label = `System prompt: ${presetName}${modified ? ' (modified)' : ''}`;
  if (prompt && mediaCount) label += ` (+${mediaCount} img)`;

  chip.textContent = label;
  chip.classList.toggle('chat__sysprompt-chip--empty', !prompt && !mediaCount);
  chip.classList.toggle('chat__sysprompt-chip--modified', Boolean(modified));
  // The full text belongs in the tooltip/accessible name, not the bar -- but
  // an unbounded prompt would make an unreadable tooltip, so cap the preview
  // and say it is one.
  const preview = prompt && prompt.length > 300 ? `${prompt.slice(0, 300)}…` : prompt;
  chip.title = prompt
    ? `${label} — click to edit\n\n${preview}`
    : 'No system prompt is in force — click to write one';
  chip.setAttribute('aria-label', prompt
    ? `${label}. Click to edit the system prompt.`
    : 'No system prompt. Click to write one.');
  paintReadout(ctx);
}

// ---------------------------------------------------------------------------
// conversations sidebar
// ---------------------------------------------------------------------------

function renderConvList(ctx) {
  const s = ctx.state;
  if (!s.conversations.length) {
    s.convListEl.replaceChildren(
      createEl('div', { class: 'empty-state' }, ['No conversations yet.']),
    );
    return;
  }
  s.convListEl.replaceChildren(...s.conversations.map((conv) => {
    const title = createEl('span', { class: 'conv-item__title', title: conv.title }, [conv.title]);
    title.addEventListener('dblclick', (e) => {
      e.stopPropagation();
      startRename(ctx, conv, title);
    });
    // dblclick is desktop-only (double-tap zooms on iOS); a reveal-on-hover/touch
    // button gives touch a rename path. Same visibility grammar as Del.
    //
    // ICON buttons (v1.79.64), not "Ren"/"Copy"/"Del" text: three text
    // buttons took 128px of a 223px row and left the TITLE 67px -- the
    // selectable part of a conversation row was a third of it, and a click
    // at the row's centre landed on Rename (measured in Chrome; it is also
    // why two E2E checks that clicked a row by its centre entered rename
    // mode). They stay visibility-hidden until hover so the layout never
    // shifts; aria-label + title carry the name (DESIGN.md §7).
    const ren = createEl('button', {
      class: 'btn btn--icon btn--ghost conv-item__edit',
      title: 'Rename', 'aria-label': 'Rename conversation',
    });
    ren.innerHTML = ICON_RENAME;
    ren.addEventListener('click', (e) => {
      e.stopPropagation();
      startRename(ctx, conv, title);
    });
    // NOT an armed confirm (owner call, v1.79.37). Only LOSS gates: a clone
    // destroys nothing and one Del undoes it, so the second tap was buying
    // inconvenience, not safety -- and it sat immediately beside Del, whose arm
    // does guard a loss, teaching that these buttons ask twice as a matter of
    // course. The outcome is disclosed instead ("Conversation cloned.").
    const copy = createEl('button', {
      class: 'btn btn--icon btn--ghost conv-item__clone',
      title: 'Clone conversation', 'aria-label': 'Clone conversation',
    });
    copy.innerHTML = ICON_COPY;
    copy.addEventListener('click', (e) => {
      e.stopPropagation();   // armedConfirm used to do this; the row is clickable
      cloneConversation(ctx, conv.id);
    });
    const delBtn = createEl('button', {
      class: 'btn btn--icon btn--ghost conv-item__delete',
      title: 'Delete conversation', 'aria-label': 'Delete conversation',
    });
    delBtn.innerHTML = ICON_TRASH;
    // armedConfirm relabels to "Confirm?" while armed and restores the icon
    // markup on disarm (utils.js keeps innerHTML, not textContent).
    const del = armedConfirm(delBtn, () => deleteConversation(ctx, conv.id));
    const item = createEl('div', {
      class: `conv-item${conv.id === s.activeId ? ' conv-item--active' : ''}`,
      // The row names its record. Nothing in the app reads it -- the click
      // handler closes over `conv` -- but a row that says only "I am active"
      // forces anyone outside to identify it by POSITION, and position is not
      // identity here: the sidebar renders the client's locally-mutated array
      // (unshift on create, filter on delete) while the API orders by
      // updated_at, so the two diverge the moment a params PUT bumps a
      // conversation. The E2E harness mapped index onto the API list and read
      // the wrong conversation for it.
      dataset: { id: conv.id },
    }, [title, ren, copy, del]);
    item.addEventListener('click', () => {
      selectConversation(ctx, conv.id);
      s.rootEl.classList.remove('chat--convs-open');
    });
    return item;
  }));
}

function startRename(ctx, conv, titleEl) {
  const input = createEl('input', { class: 'input conv-item__rename', value: conv.title });
  const commit = ctx.guard(async () => {
    const next = input.value.trim();
    input.replaceWith(titleEl);
    if (!next || next === conv.title) return;
    try {
      await api.updateConversation(conv.id, { title: next });
      if (!ctx.alive) return;
      conv.title = next;
      renderConvList(ctx);
    } catch (err) {
      showStatus(ctx, `Rename failed: ${err.message}`, true);
    }
  });
  input.addEventListener('blur', commit);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') input.blur();
    // Consumed: the page hotkey would otherwise read this Escape as "stop the
    // running generation" (hotkeys.js skips an event already prevented).
    if (e.key === 'Escape') { e.preventDefault(); input.value = conv.title; input.blur(); }
  });
  input.addEventListener('click', (e) => e.stopPropagation());
  titleEl.replaceWith(input);
  input.focus();
  input.select();
}

async function newConversation(ctx) {
  const s = ctx.state;
  // One create at a time, as Clone has (cloneInFlight): a double tap on a
  // phone is the norm, and each tap here made its own conversation.
  if (s.newInFlight) return;
  s.newInFlight = true;
  clearPendingAttachments(ctx); // staged attachments belong to the conv they were picked in
  try {
    // From an open conversation, the selected (or stamped) preset is the
    // unit of continuity: a new conversation STARTS as it -- prompt + params
    // + stamp (starting-as is an apply, so stamping at create is explicit,
    // not inferred). Without one it starts blank: the open conversation's
    // prompt and sampler values do not leak into it.
    // With none open, the drawer IS the new conversation: created from
    // exactly what it shows, the draft's own stamp included.
    const draft = !s.activeId;
    const preset = s.presetBar.presetForNewDoc();
    const conv = await api.createConversation({
      title: 'New conversation',
      model_id: s.modelSelect.value || undefined,
      system_prompt: (draft ? s.systemPrompt : preset?.system_prompt) || undefined,
      system_media: (draft ? s.systemMedia : preset?.system_media)?.length
        ? (draft ? s.systemMedia : preset.system_media)
        : undefined,
      params: draft ? snapshotSettings() : { ...(preset?.params ?? {}) },
      applied_preset_id: (draft ? s.appliedPresetId : preset?.id) || undefined,
    });
    if (!ctx.alive) return;
    // The draft (if any) just became this conversation's prompt -- it has a
    // real owner now, so stop parking it.
    writeDraftPrompt(null);
    s.conversations.unshift(conv);
    await selectConversation(ctx, conv.id);
    s.rootEl.classList.remove('chat--convs-open');
    s.textarea.focus();
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Create failed: ${err.message}`, true);
  } finally {
    s.newInFlight = false;
  }
}

async function deleteConversation(ctx, convId) {
  const s = ctx.state;
  // Deleting the conversation that is actively STREAMING: the CRUD gate
  // 409s while the claim is held, so stop it first -- server-side abort
  // (persists the partial, releases the claim) plus local fetch abort --
  // and give the unwind a moment before retrying once.
  if (s.stream?.targetConvId === convId) {
    // AWAITED, and the reason follows the answer. `stopGenerate` resolves to
    // the STATUS: 200 = stopped, 404 = nothing was active because it already
    // finished -- both mean the run genuinely ended server-side, which is what
    // ABANDON.DELETE asserts and, since the strongest reason now wins, the
    // strongest thing this set can assert. `null` is the DELETE never
    // arriving: the run is still going as far as anyone here knows, so claim
    // nothing. `stopRemote` has modelled this for the same endpoint since
    // v1.79.29 and the two must not diverge.
    //
    // Awaiting also fixes the 409 retry it sits above: the conversation DELETE
    // used to race the stop it depends on, so the 600ms retry was covering for
    // an ordering this function could simply have had.
    const status = await stopGenerate(convId);
    abortStream(ctx, status === null ? ABANDON.TEARDOWN : ABANDON.DELETE);
  }
  try {
    await api.deleteConversation(convId);
  } catch (err) {
    if (err.status === 409) {
      await new Promise((r) => setTimeout(r, 600));
      try {
        await api.deleteConversation(convId);
      } catch (err2) {
        if (ctx.alive) showStatus(ctx, `Delete failed: ${err2.message}`, true);
        return;
      }
    } else {
      if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
      return;
    }
  }
  if (!ctx.alive) return;
  s.conversations = s.conversations.filter((c) => c.id !== convId);
  s.composerDrafts.delete(convId);  // its unsent text goes with it
  if (s.activeId === convId) {
    abortStream(ctx, ABANDON.DELETE);
    // Clear the composer BEFORE activeId goes. This function nulls activeId and
    // then selects another conversation, so a non-empty textarea would be
    // stashed under NO_DOC on the way through and ADOPTED by whichever
    // conversation opens next -- the deleted conversation's message reappearing
    // in someone else's composer, which is precisely the bug per-conversation
    // drafts exist to prevent, reintroduced by the orphan-adoption path added
    // to fix a different one. Its draft is already gone from the Map above.
    s.textarea.value = '';
    autoGrow(s.textarea);
    s.composerDrafts.delete(NO_DOC);
    clearPendingAttachments(ctx);
    s.activeId = null;
    s.messages = [];
    s.systemPrompt = null;
    s.systemMedia = [];
    if (s.conversations.length) await selectConversation(ctx, s.conversations[0].id);
    else {
      // The drawer is the next conversation now: nothing of the deleted one
      // carries, its stamp and sampler values included.
      s.appliedPresetId = null;
      hydrateDocParams(null);
      refreshThinkBtn(ctx); // a silent hydrate fires no settings listener
      drawer.requestRebuild({ force: true });
      s.presetBar.syncIndicator(); // no active doc -> chip clears
      renderMessages(ctx);
    }
  }
  if (ctx.alive) renderConvList(ctx);
}

async function cloneConversation(ctx, convId) {
  const s = ctx.state;
  if (s.stream?.targetConvId === convId) {
    showStatus(ctx, 'Cannot clone while generation is in progress', true);
    return;
  }
  // Re-entry guard, NOT a resurrected confirm. armedConfirm used to coalesce a
  // double-tap for free (the first tap only armed), so dropping it in v1.79.37
  // silently made two fast taps two clones -- plus two racing selectConversation
  // awaits whose interleaving decided which one ended up active. The button is
  // small and sits on a phone, where double-tap is the norm, not the accident.
  //
  // PAGE-LEVEL, not per-conversation id. A per-id Set closes the double-tap and
  // leaves the race its own comment names: Clone on row A then row B inside the
  // request window is still two clones and two racing selectConversation awaits
  // deciding the active document -- the identical symptom, one row over. Only
  // one clone may be in flight at a time, which is also what the user means by
  // the single "Cloning conversation…" status this shows.
  //
  // Guarding HERE rather than by disabling the button: the row is re-rendered by
  // the list refresh below, so a disabled flag set on the old node would be
  // dropped mid-flight, and any future caller gets the guard for free.
  if (s.cloneInFlight) return;
  s.cloneInFlight = true;
  try {
    showStatus(ctx, 'Cloning conversation…');
    const cloned = await api.cloneConversation(convId);
    if (!ctx.alive) return;
    // RE-LIST rather than unshift the response. `POST /clone` returns the FULL
    // conversation -- every message, and the content blocks with it -- while
    // `s.conversations` holds LIST-shaped rows: the server deliberately drops
    // system_prompt and params there and adds `generating`. Unshifting the
    // clone put one row of a different shape among the others -- it pinned the
    // whole cloned message list in memory for the session (the cost the list
    // trim exists to avoid), and it carried no `generating` key, so
    // `refreshAfterResume`'s `'generating' in activeRow` test answered
    // differently for it than for every other row.
    // Re-listing rather than hand-copying the list fields here: WHICH fields
    // are list-shaped is the server's decision (`_CONV_LIST_NAMES`, derived by
    // subtraction so a new column joins only deliberately), and a second copy
    // of that list in the client is the drift this repo keeps paying for.
    const listed = await api.listConversations({ signal: ctx.signal }).catch(() => null);
    if (!ctx.alive) return;
    if (listed?.conversations) s.conversations = listed.conversations;
    else s.conversations.unshift(cloned);  // list fetch failed: a stale shape beats no row
    renderConvList(ctx);
    const leaving = Boolean(s.stream?.launched);
    await selectConversation(ctx, cloned.id);
    s.rootEl.classList.remove('chat--convs-open');
    const prevNote = leaving ? s.statusEl.textContent : '';
    showStatus(ctx, prevNote ? `Conversation cloned. ${prevNote}` : 'Conversation cloned.');
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Clone failed: ${err.message}`, true);
  } finally {
    s.cloneInFlight = false;
  }
}

async function selectConversation(ctx, convId) {
  const s = ctx.state;
  if (s.activeId === convId && s.messages.length) return;
  // Named BEFORE the abort, and disclosed after the load below: finishGenerate
  // returns early once activeId has moved, so it is not going to say this for
  // us. The run itself is unharmed -- it detaches and commits the whole reply
  // into the conversation being left.
  // `|| 'That conversation'`, not `?? null`: an untitled conversation (empty
  // string, or one missing from the list) is falsy, and the disclosure the
  // user guide promises would silently not appear at all.
  const leaving = s.stream?.launched
    ? (s.conversations.find((c) => c.id === s.stream.targetConvId)?.title || 'That conversation')
    : null;
  if (s.stream) abortStream(ctx, ABANDON.CONVERSATION);
  stopChatSpeech(ctx);
  if (s.micRecorder) cancelChatRecording(ctx);
  // Park the outgoing conversation's composer text and adopt the incoming
  // one's, BEFORE activeId moves -- the draft belongs to the conversation it
  // was typed in, the same rule clearPendingAttachments enforces just below.
  stashComposerDraft(ctx);
  s.activeId = convId;
  // Until this conversation's rows arrive the list still shows the previous
  // one's, and they were tappable: an action went to the new id with the old
  // rows, and a Send landed and was then wiped from view by the response to
  // this request. refuseWhileStreaming reads this.
  s.loadingId = convId;
  lsWrite(LAST_CONV_KEY, convId);
  restoreComposerDraft(ctx);
  // Clear the previous conversation's remote-run state before the fetch so
  // Stop cannot target the incoming conversation while it loads (FB-42).
  stopRemoteWatch(ctx);
  if (s.remoteGenerating) {
    s.remoteGenerating = false;
    setSendButton(s, false);
    notifyChatActivity(ctx);
  }
  s.editingId = null;
  s.orphanEditorId = null;
  s.msgNodes = new Map(); // node reuse is per-document; never carry rows across
  clearPendingAttachments(ctx); // staged attachments belong to the conv they were picked in
  closePromptPreview(ctx);      // so does a preview of what the one being left would send
  clearSwitchWarning(ctx);      // and a model switch still waiting for an answer
  showStatus(ctx, '');
  renderConvList(ctx);
  try {
    const conv = await api.getConversation(convId, { signal: ctx.signal });
    if (!ctx.alive || s.activeId !== convId) return;
    // A conversation owns the prompt from here on, so the parked draft is
    // unreachable (newConversation with an active doc takes the preset, not
    // the draft). Drop it rather than let it outlive its moment: a forgotten
    // draft that survives until the last conversation is deleted would
    // silently become some future conversation's prompt.
    writeDraftPrompt(null);
    s.messages = conv.messages ?? [];
    adoptConversationMeta(ctx, conv);
    if (conv.model_id && s.models.some((m) => m.id === conv.model_id)) {
      s.modelSelect.value = conv.model_id;
    }
    // AFTER the select moves, never before: both read currentCaps(), which
    // reads modelSelect.value, so running them first describes the model we
    // just navigated AWAY from. That staleness was invisible while it only
    // mis-set a hidden attribute; the drop overlay makes it a visible promise
    // ("Drop images to attach" over a model that refuses the drop).
    refreshThinkBtn(ctx);    // silent hydrate skips onSettingsChange -- sync directly
    refreshAttachBtn(ctx);
    // Programmatic selection IS the committed model -- a restore never runs
    // the pre-switch warning flow (the conversation already lives there).
    s.committedModelId = s.modelSelect.value || null;
    // Against the model the select now shows (never before it moves): a
    // conversation started from a preset saved on another model, or one whose
    // model's template changed since, loses what this model cannot use, and
    // the status line says what.
    const removed = droppedNote(reconcileSettings(currentModel(ctx)));
    refreshLoadBtn(ctx);
    // an open drawer shows the previous conversation's system prompt otherwise
    drawer.requestRebuild({ force: true });
    s.presetBar.syncIndicator(); // rebuild no-ops while the drawer is closed
    renderMessages(ctx);
    scrollMessages(ctx, true);
    // Last, so the empty-status reset above cannot swallow them.
    const notes = [removed, leaving && `"${leaving}" keeps generating — it will finish on the server `
      + 'and be there when you come back.'].filter(Boolean);
    if (notes.length) showStatus(ctx, notes.join(' '));
  } catch (err) {
    if (ctx.alive && s.activeId === convId) {
      showStatus(ctx, `Could not load conversation: ${err.message}`, true);
      // The doc never loaded: clear the PREVIOUS conversation's leftovers so
      // (a) nothing renders/writes under the wrong id, and (b) re-clicking
      // this conversation retries -- the select guard's messages.length
      // condition would otherwise no-op on the stale array forever.
      s.messages = [];
      // Through the one adopter, with an empty row: the sampler panel must
      // not keep the PREVIOUS conversation's params under this id either --
      // the next knob edit would PUT them onto it.
      adoptConversationMeta(ctx, {});
      refreshThinkBtn(ctx); // a silent hydrate fires no settings listener
      renderMessages(ctx);
      drawer.requestRebuild({ force: true });
      // resync so the chip doesn't keep claiming the previous conversation's
      // preset for the one that failed to load
      s.presetBar.syncIndicator();
    }
  } finally {
    // Only this select's own mark: a newer select has already replaced it.
    if (s.loadingId === convId) s.loadingId = null;
  }
}

// ---------------------------------------------------------------------------
// message rendering
// ---------------------------------------------------------------------------

// Render key + signature. Reconcile, never rebuild. The original reason was
// `content-visibility: auto` -- an off-screen row knew only its 3rem estimate
// until laid out once, that measurement lived on the NODE, and rebuilding
// threw it away, collapsing scrollHeight mid-render. That mechanism went with
// the feature, but the rule stands on its own: a rebuild drops open editors
// and their unsaved drafts. Historically it also dumped a long
// conversation near the top on send/edit/delete. So nodes are REUSED unless
// their content actually changed, and the list is reconciled in place.
// Every row comes from the server and carries its id (the id-less "unsaved"
// row and its machinery were removed in v2.0.282: nothing had produced one
// since the server took over persistence).
function msgKey(msg) {
  return msg.id;
}

function blockFingerprint(b) {
  const src = b.source;
  if (!src) return b.type; // text block: no source to identify
  if (src.type === 'url') return `${b.type}:${src.url}`;
  if (src.type === 'frames') {
    return `${b.type}:frames:${src.frames?.length ?? 0}:${src.fps ?? ''}`;
  }
  return `${b.type}:${src.media_type}:${src.data?.length ?? 0}`;
}

// Model-dependent chrome is scoped to the rows that actually carry it: caps
// reach a row only if it HAS media (they decide the drop disclosure), provider
// only an open editor (Save & Continue is MLX-only). Putting either in every
// row's signature invalidates the whole list the moment residency lands or the
// model changes -- rebuilding every node, which is the full detach this design
// exists to avoid.
function msgSignature(msg, { editing, capsKey, provider, modelNote, ttsAvail = false }) {
  return [
    msg.role,
    msg.position,
    editing ? `edit:${provider}` : 'view',
    hasMediaBlocks(msg) ? capsKey : '',
    msg.role === 'assistant' && ttsAvail ? 'tts' : '',
    // Which model produced the row -- rendered only while the thread MIXES
    // models, so the note string (not the raw stamp) is what the signature
    // carries: rows rebuild exactly when the label appears/disappears.
    modelNote,
    msg.thinking ?? '',
    msg.content ?? '',
    msg.stats ? JSON.stringify(msg.stats) : '',
    // Media identity only: a text block carries no `source`, and its text is
    // already covered by msg.content. Fingerprint the source rather than
    // spelling it out -- a base64 image would put megabytes in this string.
    (msg.content_blocks ?? []).map(blockFingerprint).join(','),
    // NUL-joined, not space-joined: content and thinking both contain spaces,
    // so a space separator lets one field's tail read as the next field's head
    // -- two different messages, one signature, a stale row reused.
  ].join('\u0000');
}

// Move an in-progress edit from a row about to be discarded onto its
// replacement. Silent no-op when the old row was not an editor. Pairwise:
// an editor can hold two textareas now (thinking + response), and both are
// built from the same message, so the counts match by construction.
function carryEditorDraft(fromEl, toEl) {
  const from = [...(fromEl?.querySelectorAll?.('textarea') ?? [])];
  const to = [...(toEl?.querySelectorAll?.('textarea') ?? [])];
  if (!from.length || from.length !== to.length) return;
  from.forEach((f, i) => {
    to[i].value = f.value;
    to[i].selectionStart = f.selectionStart;
    to[i].selectionEnd = f.selectionEnd;
  });
  // Attachments staged into the old editor come across too. A rebuild here is
  // routine (switching model changes the row's signature), and a staged blob
  // that disappears without a word is the silent loss this file avoids
  // everywhere else. The new editor owns the object URLs afterwards, so the
  // old one must NOT revoke them -- hence the handover flag.
  if (fromEl?.__editMedia && toEl?.__adoptMedia) {
    toEl.__adoptMedia(fromEl.__editMedia);
    fromEl.__editMedia = null;
  }
}

// Place `nodes` as the parent's children, moving/keeping existing elements
// rather than replacing them (see msgSignature: a detach is what loses the
// laid-out height).
function reconcileChildren(parent, nodes) {
  // Drop departing children FIRST. Placing before removing walks a stale node
  // down the list, moving (= detaching) every node after it -- which loses the
  // very measurements this is here to keep: one edit-cancel re-laid-out the
  // whole tail and the list slammed to the bottom.
  const wanted = new Set(nodes);
  for (const child of [...parent.childNodes]) {
    if (!wanted.has(child)) child.remove();
  }
  nodes.forEach((node, i) => {
    const cur = parent.childNodes[i];
    if (cur !== node) parent.insertBefore(node, cur ?? null);
  });
}

function renderMessages(ctx) {
  const s = ctx.state;
  if (!s.activeId) {
    s.msgNodes = new Map();
    s.messagesInner.replaceChildren(
      createEl('div', { class: 'empty-state' },
        ['Send a message below to start a new conversation.']),
    );
    paintReadout(ctx);
    return;
  }
  const prev = s.msgNodes ?? new Map();
  const next = new Map();
  const capsKey = currentCaps(ctx).join('|');
  const provider = s.adminRows.get(s.modelSelect.value)?.provider ?? '?';
  // Per-message model attribution (schema v7 model_id), shown only when the
  // thread actually MIXES models -- a single-model thread labelling every
  // row would be noise stating the header's select.
  const mixedModels = new Set(s.messages.map((m) => m.model_id).filter(Boolean)).size > 1;
  // A live stream owns its own row (startStream appends the placeholder, and
  // for a continuation it removed the message's rendered row in favour of it).
  // Carry that node through the reconcile instead of dropping it: a render
  // mid-stream (model switch) used to detach the element the stream was still
  // painting into.
  const stream = s.stream?.targetConvId === s.activeId ? s.stream : null;
  const continued = stream?.continueMsg?.id ?? null;
  const nodes = s.messages
    .filter((msg) => continued == null || msg.id !== continued)
    .map((msg) => {
      const key = msgKey(msg);
      // editingId is null when no editor is open, and no row's id is.
      const editing = s.editingId != null && msg.id === s.editingId;
      const modelNote = mixedModels && msg.model_id ? msg.model_id : '';
      const ttsAvail = Boolean(s.ttsModels?.length);
      const sig = msgSignature(msg, { editing, capsKey, provider, modelNote, ttsAvail });
      const cached = prev.get(key);
      let node = cached?.sig === sig ? cached.node : null;
      if (!node) {
        node = editing ? buildEditEl(ctx, msg) : buildMessageEl(ctx, msg, modelNote);
        // Rebuilding an OPEN editor (its model chrome changed) must not eat
        // what is in the box -- buildEditEl seeds from msg.content, which is
        // the SAVED text. Carry the live value + caret over instead, and tell
        // the user if the saved text changed elsewhere (FB-09).
        if (editing && cached) {
          const changedElsewhere = cached.savedContent !== undefined && cached.savedContent !== msg.content;
          carryEditorDraft(cached.node, node);
          if (changedElsewhere) {
            showStatus(ctx, 'This message changed elsewhere — your local draft was kept.');
          }
        }
      }
      next.set(key, { node, sig, savedContent: msg.content });
      return node;
    });
  if (stream?.els?.msgEl) nodes.push(stream.els.msgEl);
  s.msgNodes = next;
  reconcileChildren(s.messagesInner, nodes);
  paintReadout(ctx);
}

function buildThinkingEl(thinking, open = false, onEndThinking = null) {
  const summaryChildren = ['Thinking'];
  if (onEndThinking) {
    const endBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost thinking__end',
      title: 'Close the thinking block and start the final response',
    }, ['End thinking']);
    endBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      onEndThinking(endBtn);
    });
    summaryChildren.push(endBtn);
  }
  const details = createEl('details', { class: 'thinking', open }, [
    createEl('summary', {}, summaryChildren),
    createEl('div', { class: 'thinking__body' }, [thinking ?? '']),
  ]);
  return details;
}

// One assistant message's stats line (plan W5), from the stored row's
// `stats` (db.message_stats: heylook_saved.timing's fields, content-free).
// A miss or a short reuse says why when the server knows.
function formatStats(stats) {
  const parts = [];
  if (stats.output_tokens != null) parts.push(`${stats.output_tokens} tokens`);
  if (stats.generation_tps != null) parts.push(`${stats.generation_tps.toFixed(1)} tok/s`);
  const cache = stats.cache;
  if (cache) {
    const why = cache.cause ? causeWords(cache.cause) : '';
    if (cache.outcome === 'reused') {
      parts.push(`cache ${formatTokens(cache.cached_tokens)}/${formatTokens(cache.prompt_tokens)}${why ? ` (${why})` : ''}`);
    } else {
      const label = cache.outcome === 'miss' ? 'cache miss' : 'cache not used';
      parts.push(`${label}${why ? `: ${why}` : ''}`);
    }
    if (cache.vision_total_images != null && cache.vision_total_images > 0) {
      parts.push(`v-hit ${cache.vision_cached_images ?? 0}/${cache.vision_total_images}`);
    }
  }
  // Two different rates (accepted out of drafted, out of emitted); the
  // counts beside them say which.
  const spec = stats.speculative;
  if (spec?.acceptance_rate != null) {
    parts.push(`draft ${(spec.acceptance_rate * 100).toFixed(0)}% (${spec.accepted}/${spec.drafted})`);
  } else if (spec?.draft_share != null) {
    parts.push(`${(spec.draft_share * 100).toFixed(0)}% from draft (${spec.accepted}/${spec.emitted})`);
  }
  parts.push(...formatDecodingStats(stats.decoding));
  if (stats.peak_memory_gb != null) parts.push(`${stats.peak_memory_gb.toFixed(1)} GB peak`);
  return parts.join(' · ');
}

function buildMessageEl(ctx, msg, modelNote = '') {
  const content = createEl('div', { class: 'message-content' });
  if (msg.role === 'assistant') content.innerHTML = renderMarkdown(msg.content);
  else content.textContent = msg.content;

  const bubbleChildren = [];
  if (hasBlocks(msg, 'image')) {
    bubbleChildren.push(createEl('div', { class: 'message-images' },
      msg.content_blocks
        .filter((b) => b.type === 'image')
        // decoding="async" keeps the decode off the main thread. NO
        // loading="lazy" here, deliberately: a lazily-loaded image has no
        // height until it arrives, and WebKit has no scroll anchoring to
        // absorb the shift -- the same reason `content-visibility` was
        // removed from `.message` altogether (css/app.css). A height that
        // arrives late is the whole bug class. Revisit only alongside stored
        // image dimensions, which would let the box be reserved up front.
        .map((b) => createEl('img', {
          class: 'message-image',
          src: blockSourceUrl(b),
          alt: 'attached image',
          decoding: 'async',
        }))));
  }
  if (hasBlocks(msg, 'audio')) {
    bubbleChildren.push(createEl('div', { class: 'message-audio-list' },
      msg.content_blocks
        .filter((b) => b.type === 'audio')
        .map((b) => createEl('audio', {
          class: 'message-audio',
          // `true`, not '': createEl assigns the PROPERTY when the element has
          // one, and '' is falsy there, so the clip drew with no controls.
          controls: true,
          src: blockSourceUrl(b),
          'aria-label': 'attached audio',
        }))));
  }
  if (hasBlocks(msg, 'video')) {
    bubbleChildren.push(createEl('div', { class: 'message-video-list' },
      msg.content_blocks
        .filter((b) => b.type === 'video')
        .map((b) => {
          if (b.source?.type === 'frames') {
            const count = b.source.frames?.length ?? 0;
            const fps = b.source.fps ? ` @ ${b.source.fps} fps` : '';
            return createEl('div', { class: 'message-video-frames muted small' }, [
              `Video burst (${count} frame${count === 1 ? '' : 's'}${fps})`,
            ]);
          }
          return createEl('video', {
            class: 'message-video',
            controls: true,
            playsInline: true,
            preload: 'metadata',
            src: blockSourceUrl(b),
            'aria-label': 'attached video',
          });
        })));
  }
  bubbleChildren.push(content);
  const bubble = createEl('div', { class: 'message-bubble' }, bubbleChildren);
  const children = [];
  // Open when there is nothing else to show. An ALWAYS-reasoning model can
  // spend its whole max_tokens budget in the reasoning channel and return no
  // content at all (measured on DeepSeek-V4-Flash-Vision-Exp: ~300 reasoning
  // tokens for "say hello", so any budget under that yields zero content
  // tokens). Collapsed, that row renders as an empty bubble -- and because the
  // LIVE stream box is open, the reader watches the thinking arrive and then
  // sees it vanish the moment the saved row replaces it. "Nothing generated"
  // is what that looks like from the outside; it is the whole reply, hidden.
  if (msg.role === 'assistant' && msg.thinking) {
    children.push(buildThinkingEl(msg.thinking, !msg.content));
  }
  children.push(bubble);
  // Drop disclosure: media still renders (it's in the store) but is not sent
  // to the CURRENT model (the server's _wire_content, conversation_generate_api.py,
  // drops what the caps exclude). The
  // marker is what keeps the drop honest -- without it the model answers as
  // if the image were invisible and the user has no idea why.
  const caps = currentCaps(ctx);
  const dropped = [];
  const imgCount = msg.content_blocks?.filter((b) => b.type === 'image').length ?? 0;
  const audCount = msg.content_blocks?.filter((b) => b.type === 'audio').length ?? 0;
  const vidCount = msg.content_blocks?.filter((b) => b.type === 'video').length ?? 0;
  if (imgCount && !caps.includes('vision')) {
    dropped.push(`${imgCount} image${imgCount === 1 ? '' : 's'}`);
  }
  if (audCount && !caps.includes('audio')) {
    dropped.push(`${audCount} audio clip${audCount === 1 ? '' : 's'}`);
  }
  if (vidCount && !caps.includes('video')) {
    dropped.push(`${vidCount} video clip${vidCount === 1 ? '' : 's'}`);
  }
  if (dropped.length) {
    children.push(createEl('div', { class: 'message-drop-note muted small' },
      [`${dropped.join(' and ')} not sent to this model`]));
  }
  // Attribution note (renderMessages passes it only while the thread mixes
  // models): which model produced this row.
  if (modelNote) {
    children.push(createEl('div', { class: 'message-model-note muted small' }, [modelNote]));
  }
  // What this generation measured, always visible (plan W5) and kept with
  // the row, so it survives a reload.
  const statsLine = msg.role === 'assistant' && msg.stats ? formatStats(msg.stats) : '';
  if (statsLine) {
    children.push(createEl('div', { class: 'message-stats muted small' }, [statsLine]));
  }
  children.push(buildActions(ctx, msg));

  return createEl('div', { class: `message message--${msg.role}` }, children);
}

function buildActions(ctx, msg) {
  const btn = (label, fn) => {
    const b = createEl('button', { class: 'btn btn--sm btn--ghost' }, [label]);
    b.addEventListener('click', fn);
    return b;
  };
  const actions = [];
  // Copy copies the flattened text; an image-only message has none to copy.
  if (msg.content) {
    const copyBtn = createEl('button', { class: 'btn btn--sm btn--ghost' }, ['Copy']);
    let copyTimer = null;
    copyBtn.addEventListener('click', async () => {
      if (!navigator.clipboard?.writeText) {
        showStatus(ctx, 'Clipboard is unavailable on this page (requires HTTPS or localhost).', true);
        return;
      }
      try {
        await navigator.clipboard.writeText(msg.content);
        if (!ctx.alive) return;
        copyBtn.textContent = 'Copied';
        clearTimeout(copyTimer);
        copyTimer = setTimeout(() => { if (ctx.alive) copyBtn.textContent = 'Copy'; }, 1500);
      } catch (err) {
        if (ctx.alive) showStatus(ctx, `Copy failed: ${err.message}`, true);
      }
    });
    actions.push(copyBtn);
  }
  // Editing carries the row's media now (v2.0.15). It was withheld here
  // while the editor sent content as a bare string, which would have
  // replaced the blocks with one text block -- and the store's media GC
  // would then have reclaimed the orphaned blob, so "edit a typo" cost the
  // picture. buildEditEl round-trips the stored blocks instead.
  actions.push(btn('Edit', () => {
    // loud, not silent: renderMessages would orphan the stream placeholder
    if (refuseWhileStreaming(ctx)) return;
    if (ctx.state.editingId != null && ctx.state.editingId !== msg.id) {
      ctx.state.msgNodes?.get(ctx.state.editingId)?.node?.__revokeStaged?.();
    }
    ctx.state.editingId = msg.id;
    renderMessages(ctx);
  }));
  if (msg.role === 'assistant') {
    if (msg.content && ctx.state.ttsModels?.length) {
      const key = String(msgKey(msg));
      const speaking = ctx.state.voice?.speakingMsgId === key && ctx.state.ttsPlayer?.isPlaying?.();
      const speakBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost message__speak-btn',
        'aria-pressed': String(Boolean(speaking)),
        dataset: { msgKey: key },
      }, [speaking ? 'Stop' : 'Speak']);
      speakBtn.addEventListener('click', () => speakChatMessage(ctx, msg));
      actions.push(speakBtn);
    }
    actions.push(btn('Regenerate', () => regenerate(ctx, msg)));
  }
  actions.push(armedConfirm(
    createEl('button', { class: 'btn btn--sm btn--ghost' }, ['Delete']),
    () => deleteMessage(ctx, msg),
  ));
  return createEl('div', { class: 'message__actions' }, actions);
}

function buildEditEl(ctx, msg) {
  const s = ctx.state;
  const textarea = createEl('textarea', { value: msg.content, 'aria-label': 'Edit message' });
  // Size to the message, not a fixed pixel cap: long messages were getting a
  // barely-readable slit. Cap at ~60% of the viewport so the buttons stay on
  // screen; past that the textarea scrolls internally.
  const growCap = () => Math.max(400, Math.round(window.innerHeight * 0.6));
  textarea.addEventListener('input', () => autoGrow(textarea, growCap()));
  // Thinking is editable alongside content (owner ask 2026-08-13; the
  // backend always accepted MessageUpdate.thinking -- only the editor was
  // missing). Offered only when the message HAS thinking; capped shorter
  // than content so the response stays reachable under a long trace.
  const thinkCap = () => Math.max(160, Math.round(window.innerHeight * 0.3));
  let thinkArea = null;
  if (msg.role === 'assistant' && msg.thinking) {
    thinkArea = createEl('textarea', {
      class: 'message-edit__thinking', value: msg.thinking,
      'aria-label': 'Edit thinking',
    });
    thinkArea.addEventListener('input', () => autoGrow(thinkArea, thinkCap()));
  }
  // --- media on the row -------------------------------------------------
  // Media the row ALREADY holds is kept as the STORED block, so a save round-
  // trips it verbatim. That is not tidiness. db.update_message re-runs
  // _externalize_media and then _gc_orphans, and a url source's media_id is
  // honoured only while some message still references that blob -- so a save
  // that rebuilt these blocks from anything other than the stored value would
  // drop the reference and the GC would, correctly, delete the bytes. Editing
  // the text must not cost the picture; that risk is why Edit used to be
  // withheld from any row carrying media at all.
  const keptOf = (type) => (msg.content_blocks ?? [])
    .filter((b) => b.type === type).map((b) => ({ kept: b }));
  const editMedia = { image: keptOf('image'), audio: keptOf('audio'), video: keptOf('video') };
  const editStrip = createEl('div', { class: 'chat__attach message-edit__attach', hidden: true });
  // Dirty is tracked rather than diffed: a removed-then-re-added attachment
  // and a re-ordered one both have to count, and comparing rebuilt blocks
  // against stored ones would call a no-op edit a change (and hand the GC a
  // reason to run).
  let mediaDirty = false;
  const repaintEditStrip = () => renderMediaStrip(editStrip, editMedia,
    () => { mediaDirty = true; repaintEditStrip(); });
  const editTarget = {
    role: msg.role,
    list: (kind) => editMedia[kind.key],
    render: () => { mediaDirty = true; repaintEditStrip(); },
  };
  repaintEditStrip();  // initial paint must NOT dirty the row
  // Read at call time, never captured: the strip is still mutable while the
  // editor is open, and Save and Preview must agree about what is on the row.
  const hasEditMedia = () => Boolean(
    editMedia.image.length || editMedia.audio.length || editMedia.video.length);
  // Media on a NON-USER turn renders only on gguf: mlx-vlm places markers on
  // user turns only and would silently move the image to the latest user
  // message. Withhold the control rather than refuse after the click (the
  // staging refusal in addPendingFiles is the backstop for paste and drop).
  const editCaps = currentCaps(ctx);
  const mediaRoleOk = msg.role === 'user' || currentProvider(ctx) !== 'mlx';
  const editVision = editCaps.includes('vision') && mediaRoleOk;
  const editAudio = editCaps.includes('audio') && mediaRoleOk;
  const editVideo = editCaps.includes('video') && msg.role === 'user';
  let editFileInput = null;
  let editAttachBtn = null;
  let editPasteBtn = null;
  const editAcceptMimes = [editVision && 'image/', editAudio && 'audio/', editVideo && 'video/']
    .filter(Boolean);
  if (editAcceptMimes.length) {
    editFileInput = createEl('input', {
      type: 'file', multiple: true, hidden: true,
      accept: [editVision && 'image/*', editAudio && 'audio/*', editVideo && 'video/*']
        .filter(Boolean).join(','),
    });
    editFileInput.addEventListener('change', () => {
      addFiles(ctx, editFileInput.files, editTarget);
      editFileInput.value = '';  // re-picking the same file must re-fire change
    });
    const editNames = [editVision && 'images', editAudio && 'audio', editVideo && 'video']
      .filter(Boolean);
    const attachLabel = `Attach ${formatList(editNames)}`;
    editAttachBtn = createEl('button', {
      type: 'button',
      class: 'btn btn--sm btn--ghost', title: attachLabel, 'aria-label': attachLabel,
    }, ['Attach']);
    editAttachBtn.addEventListener('click', () => editFileInput.click());
    if (canReadClipboardMedia()) {
      const pasteLabel = `Paste ${formatList(editNames)} from clipboard`;
      editPasteBtn = createEl('button', {
        type: 'button',
        class: 'btn btn--sm btn--ghost message-edit__paste',
        title: pasteLabel,
        'aria-label': pasteLabel,
      }, ['Paste']);
      editPasteBtn.addEventListener('click', async () => {
        const { files, empty, error } = await readClipboardMediaFiles({
          acceptMimes: editAcceptMimes,
        });
        if (!ctx.alive) return;
        if (error) {
          showStatus(ctx, error, true);
          return;
        }
        if (empty) {
          showStatus(ctx, `No ${formatList(editNames)} found on the clipboard.`, true);
          return;
        }
        addFiles(ctx, files, editTarget);
      });
    }
  }

  const revokeStagedMedia = () => {
    // Staged-but-unsaved blobs die with the editor; a kept entry owns no
    // object URL (it renders from the store's url source), so only the new
    // ones are revoked.
    for (const list of [editMedia.image, editMedia.audio, editMedia.video]) {
      for (const e of list) {
        if (e.previewUrl) {
          URL.revokeObjectURL(e.previewUrl);
          e.previewUrl = null;
        }
      }
    }
  };

  let saving = false;

  const cancel = () => {
    if (saving) return;
    revokeStagedMedia();
    if (s.orphanEditorId === msg.id) {
      s.messages = s.messages.filter((m) => m.id !== msg.id);
      s.orphanEditorId = null;
    }
    s.editingId = null; renderMessages(ctx); keepRowInView(ctx, msg);
  };

  const save = async (regenerateAfter, continueAfter = false) => {
    if (saving) return;
    // The truncate-then-stream branches are destructive; with a stream
    // already running they mangle the thread (the truncation commits, the
    // new stream silently no-ops, the old one paints into a detached node).
    // Same guards regenerate() and deleteMessage() carry -- loud, not silent.
    if ((regenerateAfter || continueAfter)
        && refuseWhileStreaming(ctx)) return;
    saving = true;
    const prevDisabled = buttons.map((b) => b.disabled);
    for (const b of buttons) b.disabled = true;
    // Everything below is anchored to the conversation the edit belongs to,
    // captured NOW: s.activeId read after an await can be a different
    // conversation (switch mid-PUT), and a position-anchored mutation
    // against it would irreversibly rewrite the wrong thread.
    const convId = s.activeId;
    const next = textarea.value;
    const changes = {};
    try {
      // Content travels as BLOCKS whenever the row holds media, so the kept
      // blocks go back verbatim; a text-only row keeps sending a plain string,
      // which is the shape the store, the wire and every existing test expect.
      // Removing the last attachment therefore sends a string on purpose: the
      // blob loses its last reference and the GC reclaims it, which IS what
      // "remove the image" means.
      if (next !== msg.content || mediaDirty) {
        changes.content = hasEditMedia()
          ? await editedContentBlocks(
            msg.content_blocks, next, editMedia.image, editMedia.audio, editMedia.video)
          : next;
      }
      // empty = clear: the PUT sends null so the row's thinking column clears
      // rather than storing an empty string that still renders a block
      if (thinkArea && thinkArea.value !== msg.thinking) changes.thinking = thinkArea.value || null;
      if (Object.keys(changes).length) {
        const updated = await api.updateMessage(convId, msg.id, changes);
        if (!ctx.alive) return;
        // Keep content, blocks AND thinking in sync with the server's view --
        // on the row the LIST currently holds, not just this closure's
        // capture: a resync between opening the editor and Save replaces
        // s.messages with fresh objects, and mutating only the stale capture
        // repainted the pre-edit text (the "my edit vanished" report). The
        // capture is still updated too -- the regenerate/continue branches
        // below read msg.position/content.
        const live = s.messages.find((m) => m.id === msg.id);
        for (const target of live && live !== msg ? [msg, live] : [msg]) {
          target.content = updated.content;
          target.content_blocks = updated.content_blocks;
          target.thinking = updated.thinking;
        }
      }
      revokeStagedMedia();
      if (s.activeId !== convId) return; // switched away mid-save: edit saved, nothing destructive
      if (s.statusEl.textContent.startsWith('Save failed:')) showStatus(ctx, '');
      s.editingId = null;
      s.orphanEditorId = null;
      if ((regenerateAfter || continueAfter) && (s.stream || s.remoteGenerating)) {
        renderMessages(ctx);
        showStatus(ctx, 'Saved — a response is already streaming, so regeneration was not started.');
      } else if (regenerateAfter) {
        // Everything after the edited message goes (visually -- the server
        // owns the real truncation). Anchor on the row after it when one
        // exists; with the edited row last, a plain append generates fresh.
        const nextMsg = s.messages.find((m) => m.position > msg.position);
        s.messages = s.messages.filter((m) => m.position <= msg.position);
        renderMessages(ctx);
        startStream(ctx, nextMsg
          ? { mode: 'regenerate', messageId: nextMsg.id }
          : { mode: 'append' });
      } else if (continueAfter) {
        // Continue FROM the edited text: prefill semantics on the server,
        // which merges the continuation back onto this very row.
        s.messages = s.messages.filter((m) => m.position <= msg.position);
        renderMessages(ctx);
        startStream(ctx, { mode: 'continue', messageId: msg.id, continueMsg: msg });
      } else {
        renderMessages(ctx);
        keepRowInView(ctx, msg);
      }
    } catch (err) {
      if (ctx.alive) showStatus(ctx, `Save failed: ${err.message}`, true);
      // the PUT/truncate saga may have half-applied -- adopt server truth
      if (ctx.alive) resyncMessages(ctx, convId);
    } finally {
      saving = false;
      buttons.forEach((b, i) => { b.disabled = prevDisabled[i]; });
    }
  };

  const buttons = [
    createEl('button', { class: 'btn btn--sm' }, ['Cancel']),
    createEl('button', { class: 'btn btn--sm btn--primary' }, ['Save']),
  ];
  if (editAttachBtn) buttons.push(editAttachBtn);
  if (editPasteBtn) buttons.push(editPasteBtn);
  buttons[0].addEventListener('click', cancel);
  buttons[1].addEventListener('click', () => save(false));
  // "Preview prompt": what the editor's primary action WOULD send, rendered
  // from the boxes as they are now (nothing saved). An assistant row
  // previews Save & Continue (continue mode from this row); a user row
  // previews Save & Regenerate (regenerate from the row after it, or a
  // plain append when it is last) with the edited text overlaid. The marker
  // question ("what wraps the thinking?") is answered by the render itself.
  let previewHost = null;
  if (msg.id) {
    previewHost = createEl('div', { class: 'prompt-preview message-edit__preview', hidden: true });
    const previewBtn = createEl('button', {
      class: 'btn btn--sm btn--ghost',
      title: msg.role === 'assistant'
        ? 'Show the exact text the model would be sent by Save & Continue, from these boxes as they are now'
        : 'Show the exact text the model would be sent by Save & Regenerate, with this box as it is now',
    }, ['Preview prompt']);
    previewBtn.addEventListener('click', async () => {
      const close = () => { previewHost.hidden = true; previewHost.replaceChildren(); };
      try {
        // Same content the primary action would send, media included -- a
        // preview built from the text alone would quietly show a prompt with
        // no image in it and read as if the model were being sent one.
        const edits = {
          message_id: msg.id,
          content: hasEditMedia()
            ? await editedContentBlocks(msg.content_blocks, textarea.value,
              editMedia.image, editMedia.audio, editMedia.video)
            : textarea.value,
        };
        if (thinkArea) edits.thinking = thinkArea.value || null;
        const nextMsg = s.messages.find((m) => m.position > msg.position);
        const shape = msg.role === 'assistant'
          ? { mode: 'continue', message_id: msg.id }
          : nextMsg ? { mode: 'regenerate', message_id: nextMsg.id } : { mode: 'append' };
        const body = await api.previewPrompt(s.activeId, {
          ...shape, edits,
          overrides: { model: s.modelSelect.value, ...samplerParams(currentModel(ctx)) },
        });
        if (!ctx.alive) return;
        paintPromptPreview(previewHost, body, close);
      } catch (err) {
        if (ctx.alive) paintPromptPreviewError(previewHost, err.message, close);
      }
    });
    buttons.unshift(previewBtn);
  }
  if (msg.role === 'user') {
    const saveRegen = createEl('button', { class: 'btn btn--sm btn--primary' }, ['Save & Regenerate']);
    saveRegen.addEventListener('click', () => save(true));
    buttons.push(saveRegen);
  }
  // Continuation works for BOTH roles (an assistant message is finished; a
  // user message is co-written) -- but user-role continuation is MLX-only:
  // llama-server prefills assistant turns and has no user-turn spelling. Still
  // FAIL CLOSED (never fire it on a guess -- the truncate is destructive and
  // lands before the 400), but DISABLED WITH A REASON rather than absent: a
  // button that silently comes and goes with the model reads as arbitrary, and
  // the reason is invisible at exactly the moment you look for it.
  let blockedNote = null;
  if (msg.id) {
    // Provider off the admin row, for the one continuation asymmetry:
    // user-role continuation is MLX-only (llama-server prefills assistant
    // turns only). Undefined until the residency fetch lands, which is the
    // "Checking" state below rather than a guess either way.
    const provider = s.adminRows.get(s.modelSelect.value)?.provider;
    const blocked = msg.role === 'user'
      ? (provider == null
          ? 'Checking what this model supports…'
          : provider === 'gguf'
            ? `Continuing your own message is not supported on ${s.modelSelect.value} — that needs an MLX model.`
            : null)
      : null;
    const saveContinue = createEl('button', {
      class: 'btn btn--sm btn--primary',
      disabled: Boolean(blocked),
      title: blocked ?? 'Save, drop everything after, and let the model finish this message',
    }, ['Save & Continue']);
    if (!blocked) saveContinue.addEventListener('click', () => save(false, true));
    buttons.push(saveContinue);
    if (blocked) blockedNote = createEl('div', { class: 'muted small' }, [blocked]);
  }

  const editChildren = [];
  if (thinkArea) {
    // visible captions, not placeholder text: with two boxes open the user
    // must be able to tell which is which at a glance
    editChildren.push(createEl('div', { class: 'message-edit__label muted small' }, ['Thinking']));
    editChildren.push(thinkArea);
    editChildren.push(createEl('div', { class: 'message-edit__label muted small' }, ['Response']));
  }
  editChildren.push(textarea);
  editChildren.push(editStrip);
  if (editFileInput) editChildren.push(editFileInput);
  editChildren.push(createEl('div', { class: 'message-edit__buttons' }, buttons));
  if (blockedNote) editChildren.push(blockedNote);
  if (previewHost) editChildren.push(previewHost);
  const editBox = createEl('div', { class: 'message-edit' }, editChildren);
  editBox.addEventListener('paste', (e) => {
    const files = attachableFiles(clipboardFiles(e));
    if (!files.length) return;
    e.stopPropagation();
    if (willStageAny(ctx, files, msg.role)) e.preventDefault();
    addFiles(ctx, files, editTarget);
  });
  wireElementDropFiles(editBox, {
    dragOverClass: 'message-edit--dragover',
    onFiles: (files) => addFiles(ctx, files, editTarget),
  });
  const el = createEl('div', { class: `message message--${msg.role}` }, [
    editBox,
  ]);
  // Handover points for carryEditorDraft when this editor is rebuilt.
  el.__editMedia = editMedia;
  el.__revokeStaged = revokeStagedMedia;
  el.__adoptMedia = (prev) => {
    if (!prev) return;
    editMedia.image = prev.image;
    editMedia.audio = prev.audio;
    editMedia.video = prev.video ?? [];
    // Ownership MOVES. The outgoing editor's `cancel` closure holds this very
    // object and would revoke the object URLs this editor is now rendering
    // from, so empty it rather than trusting a flag it never reads.
    prev.image = [];
    prev.audio = [];
    prev.video = [];
    mediaDirty = true;
    repaintEditStrip();
  };
  // rAF, not microtask: the initial grow needs layout to have happened, or
  // scrollHeight reads short and the editor opens as a slit.
  requestAnimationFrame(() => {
    if (thinkArea) autoGrow(thinkArea, thinkCap());
    autoGrow(textarea, growCap());
    textarea.focus();
  });
  return el;
}

// The STRUCTURAL scroll: a row was added, removed or rebuilt.
function scrollMessages(ctx, force = false) {
  const el = ctx.state.messagesEl;
  if (!force && !followingTail(ctx)) return;
  el.scrollTop = el.scrollHeight;
  ctx.state.pinnedTop = el.scrollTop;
  // One write, no re-aim. A row added this tick lays out at its REAL height
  // immediately, so scrollHeight is already right when we read it. A second
  // frame used to re-aim after the browser got round to laying the row out --
  // necessary only while `content-visibility: auto` let a fresh row report a
  // 3rem estimate. That is gone (css/app.css) and this went with it.
}

// Is the reader at the tail, i.e. should the view follow the generation?
//
// The streaming painter calls this BEFORE it mutates the message and pins
// AFTER, and that order is load-bearing twice over. It is CHEAP before the
// write, because layout is still clean from the previous paint, so the reads
// are cache hits rather than a forced re-layout -- and a forced layout walks
// every row in the conversation, since nothing skips off-screen rows any more
// (css/app.css). And it is only HONEST
// before the write: measured after, a single paint that appends more than the
// slack -- a code block, a table -- reads as "the reader has scrolled away"
// and would strand the view above the tail for the rest of the generation.
//
// A cached flag was tried instead and is wrong: nothing writes it reliably
// while a stream runs. Pinning writes `scrollTop`, but the resulting scroll
// events are coalesced to a handful across a whole generation (measured), so
// the flag goes stale exactly when the viewport changes underneath it -- which
// on a phone is every time the keyboard opens.
function followingTail(ctx) {
  const s = ctx.state;
  const el = s.messagesEl;
  // The gap alone cannot tell "the reader scrolled away" from "the gap opened
  // underneath them" -- and the second happens for two reasons here: one paint
  // appending more than the slack (a code block, a table), and a VIEWPORT
  // RESIZE shrinking clientHeight, which on a phone is every keyboard. Both
  // stranded the view mid-generation, measured.
  //
  // scrollTop is the honest discriminator, the same one scrollMessages uses
  // for a row growing past its intrinsic-size estimate: growth and resize move
  // scrollHeight and clientHeight, never scrollTop. So if scrollTop is still
  // where we last pinned it, the reader has not moved and we keep following,
  // whatever the gap says.
  // A VIEWPORT RESIZE is the case the gap gets wrong and this gets right: on
  // a phone the keyboard shrinks clientHeight by a few hundred px in one step,
  // opening a gap far past the slack while the reader has not moved at all.
  // Growth and resize move scrollHeight and clientHeight; only the reader
  // moves scrollTop. So if scrollTop is still where we last pinned it, keep
  // following whatever the gap says.
  //
  // Briefly removed along with content-visibility on an A/B that came back
  // clean -- against a reproducer whose stub truncated the thread and never
  // exercised a resize. At a realistic tail position it stranded 771px on
  // every run. Both changes were needed; only one of them was the root cause.
  if (ctx.state.pinnedTop != null
      && Math.abs(el.scrollTop - ctx.state.pinnedTop) < 2) return true;
  return el.scrollHeight - el.scrollTop - el.clientHeight < STICK_SLACK_PX;
}

// The STREAMING pin: one write. Rows lay out at their real height, so there is
// nothing to read back and nothing to re-aim at.
function pinToTail(ctx) {
  const el = ctx.state.messagesEl;
  el.scrollTop = el.scrollHeight;
  // Post-clamp: what the write actually landed on, which is what
  // followingTail compares a later read against.
  ctx.state.pinnedTop = el.scrollTop;
}

// After an editor closes (Save or Cancel) the row it stood in is rebuilt as a
// view row, and on a phone the keyboard that was open for the textarea goes
// away with it. WebKit restores the scroll offsets it moved for the keyboard
// asynchronously, and the restore lands the row partly under the composer
// (measured 174px low on an iOS 26.5 simulator with content-visibility off,
// which is now the only mode) -- so it reads as "my message vanished until I
// tapped around". Re-aim
// at the row with the least movement that brings it fully into view: once
// now, once after the viewport has had time to settle. `nearest` never moves
// a row that is already visible, so the desktop path is a no-op.
function keepRowInView(ctx, msg) {
  const aim = () => {
    if (!ctx.alive) return;
    ctx.state.msgNodes?.get(msgKey(msg))?.node?.scrollIntoView({ block: 'nearest' });
  };
  requestAnimationFrame(aim);
  setTimeout(aim, 250);
}

// ---------------------------------------------------------------------------
// store sync + remote-generation lifecycle (and, at the end, two message
// mutations)
//
// Named for what most of it does. resyncMessages/mergeServerRows/
// adoptConversationMeta/adoptSavedRows are the store mirror; setRemoteGenerating/
// resyncUntilSettled/stopRemote/refreshAfterResume are the half of the streaming
// story that lives outside `send + stream` below. Only regenerate and
// deleteMessage are truncating mutations.
// ---------------------------------------------------------------------------

// Phase 0 reconcile (plan_chat_orchestration.md): adopt the server's rows
// wholesale after a saga settles (stream persistence done, or a mutation
// failed part-way). The mirror has no other reconciliation point -- the
// select guard deliberately skips re-fetching the active conversation -- so
// without this, small divergences accumulate until a position-anchored op
// truncates the wrong tail. Unchanged rows keep their nodes (signature
// reuse), so a clean reconcile repaints nothing.
// Returns 'generating' | 'idle' | 'unknown' -- THREE answers, because falsy
// used to mean three different things and callers read all of them as "the
// server is done". A failed GET returned undefined; the stale-context guard
// returned false; only the third was an actual answer. The recovery loop then
// announced "Recovered what the server saved." having never reached the
// server. Anything that decides on this MUST distinguish 'unknown' -- it is
// the absence of an answer, not a negative one.
async function resyncMessages(ctx, convId) {
  const s = ctx.state;
  let conv;
  try {
    conv = await api.getConversation(convId, { signal: ctx.signal });
  } catch {
    return 'unknown'; // best-effort: the next saga end (or a reselect) retries
  }
  if (!ctx.alive || s.activeId !== convId || s.stream) return 'unknown';
  mergeServerRows(ctx, conv.messages ?? []);
  // Since v1.79.12 a run outlives the response that started it, so "our
  // stream ended" no longer implies "the server is done". Adopt what the
  // server says and hand it back, because the difference decides whether
  // there is anything to recover.
  setRemoteGenerating(ctx, Boolean(conv.generating));
  return conv.generating ? 'generating' : 'idle';
}

// The one way server rows replace the mirror outside a stream end: saved
// rows wholesale.
function mergeServerRows(ctx, serverRows) {
  const s = ctx.state;
  // An open editor on a row the server no longer has (deleted elsewhere):
  // keep the local row, and the draft in it, rather than vanish typed work
  // without a word. Save will 404 loudly and resync; Cancel drops it.
  const orphanEditor = s.editingId != null && !serverRows.some((r) => r.id === s.editingId)
    ? s.messages.find((m) => m.id === s.editingId) ?? null
    : null;
  s.orphanEditorId = orphanEditor ? orphanEditor.id : null;
  if (orphanEditor) {
    showStatus(ctx, 'The message you are editing was deleted elsewhere — your draft is kept until you cancel or save.', true);
  }
  s.messages = orphanEditor
    ? [...serverRows, orphanEditor].sort((a, b) => a.position - b.position)
    : [...serverRows];
  renderMessages(ctx);
}

// The per-conversation state a fetched row carries into the page, in ONE
// place for both adopters (select and resume) -- the next stored field is
// added here or it is silently missing on the path nobody retests. Rows,
// scroll and the model select stay with the caller: select moves the select
// to the conversation's model, resume deliberately does not (a model the
// user picked since is newer than the store's stamp).
// `keepPrompt`: leave s.systemPrompt alone (a resume while the prompt is being
// typed -- the box holds the only state newer than the store).
function adoptConversationMeta(ctx, conv, { keepPrompt = false } = {}) {
  const s = ctx.state;
  if (!keepPrompt) {
    s.systemPrompt = conv.system_prompt ?? null;
    s.systemMedia = conv.system_media ?? [];
  }
  s.appliedPresetId = conv.applied_preset_id ?? null;
  // sampler panel <- this conversation (silent, no re-PUT)
  const lostParams = unrepresentableNote(hydrateDocParams(conv), 'conversation');
  if (lostParams) showStatus(ctx, lostParams, true);
  setRemoteGenerating(ctx, Boolean(conv.generating));
}

// A run this page is not subscribed to. Server-owned generation means the
// answer keeps coming while you are elsewhere; this is the surface that says
// so and offers the way out. Cleared the moment a LOCAL stream takes over --
// the local one owns the button from then on.
// The line that claims a run is still going, and the predicate that
// recognises it, so the wording cannot come apart from its own eraser.
const GENERATING_PREFIX = 'Still generating on the server';
const isGeneratingNote = (text) => text.startsWith(GENERATING_PREFIX);

// The composer button has exactly two REST states and they are written from
// two places (a remote flag changing, and a local stream releasing). One
// speller, because a title that drifts from its text is how "Stop" came to
// mean two different things with nothing on screen distinguishing them.
// The LOCAL stream's Stop is deliberately not here: it says something else
// ("keep what has been generated so far") and is written where it is set.
function paintSendBtn(btn, stopping, title) {
  const label = stopping ? 'Stop' : 'Send';
  btn.setAttribute('aria-label', label);
  btn.innerHTML = `${stopping ? ICON_STOP : ICON_SEND}<span class="sr-only">${label}</span>`;
  btn.title = title;
}

function setSendButton(s, remoteGenerating) {
  // The button says the same word for two different situations. Only the
  // tooltip can separate "stop what you are watching" from "stop a run you
  // are not subscribed to" without a second control.
  paintSendBtn(s.sendBtn, remoteGenerating, remoteGenerating
    ? 'Stop the run finishing on the server for this conversation'
    : '');
}

// The one place this page waits on the server (owner, 2026-11-24). A run the
// page is not subscribed to (the phone locked and the fetch was dropped, or
// the conversation was opened mid-run) used to leave "still generating" on
// screen with Send refusing, and nothing would ever say the run had ended:
// the mirror has two invalidation points and neither is "the run finished".
// So while that state holds, and only then, the page asks the small status
// route with a growing delay, and fetches the conversation ONCE when the
// answer turns false. It stops when the tab is hidden (resume re-adopts the
// store and starts it again if the run is still going), when another
// conversation opens, when a local stream takes over, and on teardown.
function watchRemoteRun(ctx) {
  const s = ctx.state;
  const convId = s.activeId;
  if (!convId || s.remoteWatch?.convId === convId) return;
  stopRemoteWatch(ctx);
  const watch = { convId, timer: null, delay: REMOTE_WATCH_MIN_MS };
  s.remoteWatch = watch;
  const mine = () => ctx.alive && s.remoteWatch === watch;
  const stillTheQuestion = () => s.activeId === convId && s.remoteGenerating && !s.stream;
  const wait = () => {
    watch.timer = setTimeout(tick, watch.delay);
    watch.delay = Math.min(watch.delay * 2, REMOTE_WATCH_MAX_MS);
  };
  const tick = async () => {
    watch.timer = null;
    if (!mine()) return;
    if (!stillTheQuestion() || document.visibilityState === 'hidden') { s.remoteWatch = null; return; }
    let generating = null; // null: no answer, ask again
    try {
      generating = (await api.generationStatus(convId, { signal: ctx.signal })).generating;
    } catch { /* unreachable for a moment is not an answer */ }
    if (!mine()) return;
    if (!stillTheQuestion()) { s.remoteWatch = null; return; }
    if (generating !== false) { wait(); return; }
    // The run is over: adopt what it saved. resyncMessages clears the flag
    // (and with it the status line and the Stop button) when the fetch lands.
    s.remoteWatch = null;
    const state = await resyncMessages(ctx, convId);
    // A fetch that failed leaves the flag up; keep asking instead of leaving
    // the page on a claim it can no longer check.
    if (state !== 'idle' && ctx.alive && stillTheQuestion()) watchRemoteRun(ctx);
  };
  wait();
}

function stopRemoteWatch(ctx) {
  const watch = ctx.state.remoteWatch;
  if (!watch) return;
  clearTimeout(watch.timer);
  ctx.state.remoteWatch = null;
}

function setRemoteGenerating(ctx, on) {
  const s = ctx.state;
  // A LOCAL stream owns the button and the status line, so a remote flag is
  // not merely ignored here -- it must not be RECORDED either. The server
  // correctly reports our own in-flight run as generating, so a resume during
  // it used to latch this true beneath the stream; releaseStream resets the
  // button but not this flag, and afterwards Send silently performed a Stop
  // (and the `=== on` guard above made the latch self-perpetuating, swallowing
  // the later honest value as a no-op). The local stream's own end re-derives
  // this through resyncMessages.
  //
  // OWNERSHIP, not existence. A stream aimed at another conversation owns THAT
  // conversation's button, not this one's -- so a switch INTO a generating
  // conversation, made while the abandoned stream is still unwinding, must
  // still be allowed to say so. In practice the unwind wins that race (it is
  // microtasks; the switch awaits a GET), which is why no symptom was ever
  // seen -- but "no symptom" is a fact about scheduling, and the sentence
  // above is a claim about ownership. They should not have been the same line.
  //
  // The list row takes the answer first, ahead of both guards: it is what the
  // server just said about this conversation, whoever owns the button.
  if (s.activeId) noteRunState(ctx, s.activeId, on);
  if (s.stream && s.stream.targetConvId === s.activeId) return;
  if (s.remoteGenerating !== on) {
    s.remoteGenerating = on;
    notifyChatActivity(ctx);
    setSendButton(s, on);
    if (on) {
      showStatus(ctx, `${GENERATING_PREFIX} — the reply will appear here when it finishes. Stop ends it and keeps the partial.`);
    } else if (isGeneratingNote(s.statusEl.textContent)) {
      showStatus(ctx, '');
    }
  }
  // After the flag, and on every call rather than only on a change: a resume
  // re-states `true` for a run that is still going, and the watch that stopped
  // while the tab was hidden has to start again.
  if (on) watchRemoteRun(ctx); else stopRemoteWatch(ctx);
}

// Poll the store a few times with backoff until the run has actually
// finished. Not a general polling loop: it is bounded, it only runs after an
// explicit Stop, and it stops the moment the server says the run is done --
// the alternative is a partial that stays invisible until the user happens to
// reselect the conversation.
function resyncUntilSettled(ctx, convId, delay = 250, attemptsLeft = 4) {
  setTimeout(async () => {
    if (!ctx.alive || ctx.state.activeId !== convId || ctx.state.stream) return;
    const state = await resyncMessages(ctx, convId);
    if (!ctx.alive || ctx.state.activeId !== convId) return;
    // Only a real 'idle' ends the poll. 'unknown' means we never got an
    // answer, so keep trying rather than announcing a stop we cannot see.
    if (state === 'idle') {
      if (ctx.state.statusEl.textContent === 'Stopping…') showStatus(ctx, 'Stopped.');
      return;
    }
    if (attemptsLeft > 0) resyncUntilSettled(ctx, convId, delay * 2, attemptsLeft - 1);
  }, delay);
}

// Stop a run this page never subscribed to. The server aborts and commits the
// partial exactly as it does for the local Stop; the row lands on the next
// refresh rather than through a stream we are not reading.
function stopRemote(ctx) {
  const s = ctx.state;
  const convId = s.activeId;
  if (!convId) return;
  showStatus(ctx, 'Stopping…');
  // stopGenerate resolves to the STATUS (null on network failure, 404 when
  // the server has nothing active). Reporting "stopped" for all three told
  // the user a run had been stopped that was still going -- the one thing
  // this button exists to promise.
  stopGenerate(convId).then((status) => {
    if (!ctx.alive || s.activeId !== convId) return;
    if (status === null) {
      showStatus(ctx, 'Could not reach the server to stop it — still generating.', true);
      return;  // leave the flag ON: as far as we know it is still running
    }
    // 404 = the server has nothing active: it already finished. Not an error,
    // but not a stop either -- adopt the truth from the store without letting
    // resyncUntilSettled announce "Stopped." (FB-49).
    setRemoteGenerating(ctx, false);
    if (status === 404) {
      showStatus(ctx, '');
      resyncMessages(ctx, convId);
      return;
    }
    // The abort is asynchronous server-side: the provider has to observe the
    // flag, unwind, and win the DB writer queue. One immediate resync almost
    // always precedes the commit, so the partial would stay invisible until a
    // reselect. Re-check until the run actually clears.
    resyncUntilSettled(ctx, convId);
  });
}

// What the sidebar shows, in order (order already encodes recency); not
// updated_at itself, which every local write bumps without the page noticing.
const convListFingerprint = (convs) => JSON.stringify(convs.map((c) => [c.id, c.title]));

// Re-adopt the store after the tab comes back (ctx.onResume). The page is a
// mirror with no other invalidation: nothing polls, and the select guard
// deliberately skips re-fetching the active conversation. That is fine while
// the tab runs continuously; it is not fine on a phone, where Safari freezes
// a backgrounded tab and later resumes it with the heap it had -- hours old,
// and every whole-value write from it (prompt keystroke, sampler PUT, preset
// Save snapshot) would re-play that stale state over whatever happened since.
//
// Cost-shaped: the list and the presets are cheap; the conversation body is
// not (every row, base64 media inline), so it is fetched only when the
// list's `updated_at` for the active conversation differs from the one the
// page holds -- every message write touches it server-side, so an equal
// stamp means nothing to adopt. A local PUT bumps the server's stamp without
// updating the page's copy, which costs one extra fetch on the next resume
// and nothing else. Two things are never touched: a live stream's rows (the
// stream owns them; heylook_saved reconciles), and the prompt while it is
// being TYPED -- the box holds the one local state newer than the store, and
// its own debounce will write it. Every other drawer field commits on change
// and re-reads the panel, so the stamp and params adopt wherever focus is.
//
// The page commits the new `updated_at` only once everything it covers has
// been adopted. Committing it first would turn one failed body fetch (phone
// radio half up) or one deferred adoption into a permanent "unchanged": the
// select guard never refetches the active conversation, so nothing else
// would ever retry.
//
// THIS PROTOCOL IS SHARED WITH notebook.js's refreshAfterResume, deliberately
// and not by accident: re-entrancy latch, parallel presets+list fetch, the
// held-vs-fresh updated_at compare, the conditional body refetch behind two
// ctx.alive checks and an identity re-check, adoption guarded on what the user
// is typing in, and the commit-the-stamp-last rule above. Fix a bug in that
// skeleton in BOTH files.
//
// The two are NOT unified because everything around the skeleton is
// document-shaped, not stylistic: (1) chat generates SERVER-side, so a run
// outlives the tab and `generating` has to be re-adopted from the list row --
// a notebook generates on /v1/messages and dies with its client, so there is
// nothing to re-adopt and `generating` is a conversations-only field; (2) chat
// has inline sidebar rename to guard, notebook has no rename at all; (3) the
// typing guards protect different surfaces (message list here, title+content
// textarea there). A factory would need four injection points to share ~15
// lines of flow, and would move the stamp rule away from both call sites.
async function refreshAfterResume(ctx) {
  const s = ctx.state;
  if (s.resumeSync) return; // one in flight; a burst of events is one resume
  s.resumeSync = true;
  try {
    const convId = s.activeId;
    const [presetsChanged, list] = await Promise.all([
      s.presetBar.refresh(),
      api.listConversations({ signal: ctx.signal }).catch(() => null),
    ]);
    if (!ctx.alive) return;
    let docChanged = false;
    if (list?.conversations) {
      const activeRow = list.conversations.find((c) => c.id === convId);
      if (convId && !activeRow && s.activeId === convId && !s.stream) {
        // The open conversation was deleted on another device/tab (FB-46).
        s.activeId = null;
        s.messages = [];
        s.systemPrompt = null;
        s.appliedPresetId = null;
        s.editingId = null;
        s.orphanEditorId = null;
        setRemoteGenerating(ctx, false);
        hydrateDocParams(null);
        refreshThinkBtn(ctx);
        renderMessages(ctx);
        docChanged = true;
        showStatus(ctx, 'This conversation was deleted elsewhere.');
      }
      const held = s.conversations.find((c) => c.id === convId)?.updated_at;
      const fresh = activeRow?.updated_at;
      const unchanged = Boolean(held && fresh && held === fresh);
      let adopted = unchanged;
      if (convId && activeRow && !unchanged) {
        const conv = await api.getConversation(convId, { signal: ctx.signal }).catch(() => null);
        if (!ctx.alive) return;
        if (conv && s.activeId === convId) {
          docChanged = true;
          const typingPrompt = document.activeElement?.classList.contains('sysprompt-input') ?? false;
          adoptConversationMeta(ctx, conv, { keepPrompt: typingPrompt });
          // Another tab may have written params this page's model cannot use.
          const removed = droppedNote(reconcileSettings(currentModel(ctx)));
          if (removed) showStatus(ctx, removed);
          refreshThinkBtn(ctx);
          const rowsMerged = !s.stream;
          if (rowsMerged) mergeServerRows(ctx, conv.messages ?? []);
          adopted = !typingPrompt && rowsMerged;
        }
      }
      // A sidebar rename commits on blur against the conv object it was
      // started on; swapping the list under it orphans that commit, and
      // WebKit removes the input without a blur at all. Leave the list alone
      // until the rename settles -- the next resume catches up.
      // The list carries `generating` for every row; adopt the ACTIVE one
      // even when the body was not refetched, guarded on conversation identity
      // in case the user switched while the awaits ran (FB-41).
      if (activeRow && 'generating' in activeRow && s.activeId === convId) {
        setRemoteGenerating(ctx, Boolean(activeRow.generating));
      }
      const renaming = Boolean(s.convListEl.querySelector('.conv-item__rename'));
      if (!renaming) {
        const before = convListFingerprint(s.conversations);
        s.conversations = list.conversations.map((c) =>
          (c.id === convId && !adopted && held) ? { ...c, updated_at: held } : c);
        if (convListFingerprint(s.conversations) !== before) renderConvList(ctx);
      }
      notifyChatActivity(ctx);
    }
    if (presetsChanged || docChanged) {
      s.presetBar.syncIndicator(); // repaints both chips via onIndicator
      drawer.requestRebuild();     // focus-guarded: never under a field being edited
    }
  } finally {
    s.resumeSync = false;
  }
}

// Merge the heylook_saved rows into the mirror -- pure assignment, no
// network. What the mirror holds below the first saved position IS what the
// server kept (append: the prefix ending at the user turn; regenerate/
// continue: the tail the mirror hid is exactly what the commit deleted), so
// local rows at or past that position give way to the saved rows. A continue
// anchor comes back as its own updated row (same id, merged content).
function adoptSavedRows(ctx, rows) {
  const s = ctx.state;
  const savedIds = new Set(rows.map((r) => r.id));
  const minPos = Math.min(...rows.map((r) => r.position));
  s.messages = [
    ...s.messages.filter((m) => m.position < minPos && !savedIds.has(m.id)),
    ...rows,
  ];
}

function regenerate(ctx, msg) {
  const s = ctx.state;
  if (refuseWhileStreaming(ctx)) return;
  // No client-side truncation: the server anchors on the message ID and
  // commits its truncation only together with the replacement row. The
  // mirror drops the tail VISUALLY; if the generation fails or produces
  // nothing, the end-of-stream reconcile brings the rows back.
  s.messages = s.messages.filter((m) => m.position < msg.position);
  renderMessages(ctx);
  scrollMessages(ctx, true);
  startStream(ctx, { mode: 'regenerate', messageId: msg.id });
}

// Delete means delete: exactly the clicked row goes, the rest of the thread
// stays (v1.73.0 -- the old spelling was a ?after truncation that silently
// destroyed everything below, which no button saying "Delete" should do).
// Later rows keep their positions; gaps are fine, nothing assumes density.
async function deleteMessage(ctx, msg) {
  const s = ctx.state;
  if (refuseWhileStreaming(ctx)) return;
  const convId = s.activeId; // anchor before any await (switch mid-flight)
  try {
    await api.deleteMessage(convId, msg.id);
    if (!ctx.alive || s.activeId !== convId) return;
    if (s.statusEl.textContent.startsWith('Delete failed:')) showStatus(ctx, '');
    s.messages = s.messages.filter((m) => m.id !== msg.id);
    renderMessages(ctx);
  } catch (err) {
    if (ctx.alive) showStatus(ctx, `Delete failed: ${err.message}`, true);
    if (ctx.alive) resyncMessages(ctx, convId);
  }
}

// ---------------------------------------------------------------------------
// image attachments
// ---------------------------------------------------------------------------

const MAX_ATTACH_IMAGES = 8;
// A UI cap only: the server sets no audio count or length limit (llama.cpp's
// audio projector decides what a clip costs). Keeps the strip readable.
const MAX_ATTACH_AUDIO = 2;
const MAX_ATTACH_VIDEO = 2;
const MAX_ATTACH_VIDEO_BYTES = 32 * 1024 * 1024;


// Picker dispatch: the input's accept list is capability-driven, but a
// picker can't be trusted (drag/drop, "All files") -- split by MIME here.
// One staging routine parameterized per kind (the repo's shared-factory
// discipline: a cap/guard fix lands once, never in a per-kind twin).
// A staged entry holds a BLOB and an object URL for the thumbnail -- never
// base64. Base64 is 1.33x the bytes and it used to be produced at staging time
// and retained for as long as the attachment sat in the composer; it is now
// produced at send (buildContentBlocks) and lives only as long as the request
// body. `prepare` is per-kind because only images can be downscaled.
const ATTACH_KINDS = {
  image: {
    key: 'image',
    mime: 'image/', cap: 'vision', stateKey: 'pendingImages', max: MAX_ATTACH_IMAGES,
    label: 'image',
    // `original` is kept (a File or Blob reference, not a decoded copy) so
    // "fit to model" and token-budget presets resample once, from the source,
    // never from an already-capped copy (plan W4 / Phase 3).
    prepare: async (f, ctx) => {
      const budgetTokens = ctx ? currentBudgetTokens(ctx) : null;
      const vision = ctx ? currentVisionGeometry(ctx) : null;
      const { blob, mediaType, resized, width, height, sourceWidth, sourceHeight } = await prepareImage(
        f,
        { budgetTokens, vision },
      );
      return { blob, previewUrl: URL.createObjectURL(blob), mediaType, resized, sourceBytes: f.size,
               original: f, width, height, sourceWidth, sourceHeight };
    },
  },
  audio: {
    key: 'audio',
    mime: 'audio/', cap: 'audio', stateKey: 'pendingAudio', max: MAX_ATTACH_AUDIO,
    label: 'audio clip',
    // Audio is passed through: there is no cheap, lossless equivalent of a
    // resolution cap, and the 30s/clip server-side limit already bounds it.
    prepare: async (f) => ({ blob: f, previewUrl: URL.createObjectURL(f), mediaType: f.type, name: f.name }),
  },
  video: {
    key: 'video',
    mime: 'video/', cap: 'video', stateKey: 'pendingVideo', max: MAX_ATTACH_VIDEO,
    maxBytes: MAX_ATTACH_VIDEO_BYTES,
    label: 'video clip',
    prepare: async (f) => ({
      blob: f,
      previewUrl: URL.createObjectURL(f),
      mediaType: f.type || 'video/mp4',
      name: f.name,
      sizeBytes: f.size,
    }),
  },
};

// Anything file-shaped a paste or a drop could carry that we would stage.
function attachableFiles(files) {
  const kinds = Object.values(ATTACH_KINDS);
  return [...files].filter((f) => kinds.some((k) => f.type.startsWith(k.mime)));
}

// Safari has historically populated `items` but not `files` on a paste, so
// read both rather than picking one and being wrong on one browser.
function clipboardFiles(e) {
  return extractDataTransferMediaFiles(e.clipboardData, {
    acceptMimes: Object.values(ATTACH_KINDS).map((k) => k.mime),
  });
}

// Would any of these files actually be staged, or will every kind be refused
// for want of a capability (or role constraint)? Paste needs to know BEFORE
// cancelling the default.
function willStageAny(ctx, files, role = 'user') {
  if (role !== 'user' && currentProvider(ctx) === 'mlx') return false;
  const caps = currentCaps(ctx);
  return Object.values(ATTACH_KINDS).some((k) => (k.key !== 'video' || role === 'user')
    && caps.includes(k.cap)
    && files.some((f) => f.type.startsWith(k.mime)));
}

// Paste-to-attach, on DOCUMENT rather than the chat root. Clicking a message
// leaves focus on document.body -- verified, not assumed -- and body is an
// ANCESTOR of the chat root, so a paste targeted there never reaches a
// listener mounted on the page. A root-scoped listener therefore only worked
// when a form field or a selection inside the thread held focus, which is the
// case that already worked via the composer. Document scope is what makes
// "click in the thread, then paste" actually reach here.
//
// Two guards earn their place at that scope:
//  - a paste aimed at any OTHER editable is left alone (the conversation
//    rename input, and the drawer's system-prompt box, which is a body child
//    outside #app and would otherwise be intercepted).
//  - preventDefault only when something will really be staged. A clipboard
//    payload can carry text AND an image (Excel, Word, most web pages);
//    cancelling on a model that refuses the image would eat the text too and
//    leave the user an error and an empty composer.
function wirePasteAttach(ctx) {
  document.addEventListener('paste', (e) => {
    const t = e.target;
    const editable = t?.isContentEditable
      || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t?.tagName ?? '');
    if (editable && t !== ctx.state.textarea) return;
    const files = attachableFiles(clipboardFiles(e));
    if (!files.length) return;
    if (willStageAny(ctx, files)) e.preventDefault();
    addFiles(ctx, files);   // refuses loudly when it cannot stage
  }, { signal: ctx.signal });
}

// Drag-and-drop staging. Desktop-only by nature; the phone paths (attach
// button -> photo library, paste) are unaffected, so this adds an affordance
// without becoming a hover-only one. Three things break a naive version:
//   - dragenter AND dragover must preventDefault, or `drop` never fires and
//     the browser navigates away to the file, taking the page with it.
//   - dragleave fires when the pointer crosses into a CHILD element, so a
//     boolean "is dragging" flag makes the overlay flicker. Count depth.
//   - a drag of selected text within the page is not a file drag; without the
//     types check the overlay lights up on ordinary text selection drags.
function wireDropAttach(ctx, el) {
  const isFileDrag = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
  const setOver = (on) => el.classList.toggle('chat__thread--dragover', on);
  let depth = 0;

  el.addEventListener('dragenter', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    depth += 1;
    setOver(true);
  });
  el.addEventListener('dragover', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  });
  el.addEventListener('dragleave', (e) => {
    if (!isFileDrag(e)) return;
    depth = Math.max(depth - 1, 0);
    if (!depth) setOver(false);
  });
  el.addEventListener('drop', (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    depth = 0;
    setOver(false);
    addFiles(ctx, e.dataTransfer?.files ?? []);
  });

  // A file dropped just OUTSIDE the target still navigates the browser to it,
  // discarding an unsent message and every staged attachment. Swallow those at
  // the window. Registered with ctx.signal so they die with the page -- these
  // are the only listeners here that outlive the chat DOM.
  const swallow = (e) => { if (isFileDrag(e)) e.preventDefault(); };
  window.addEventListener('dragover', swallow, { signal: ctx.signal });
  window.addEventListener('drop', swallow, { signal: ctx.signal });
}

// `target` says WHERE what is staged lands and how that place repaints -- the
// composer by default, an open message editor when one is doing the staging.
// It is a parameter rather than a second routine because everything below
// (the no-kind-matched message, the capability refusal, the count cap, the
// mid-read orphan check, the resize disclosure and the aria-live lines) has to
// hold on every attach surface; paste spent a release being image-only for
// exactly as long as it had its own copy of this.
function addFiles(ctx, files, target = composerTarget(ctx)) {
  const all = [...files];
  // A drop of a PDF, a .txt or a folder (File.type is '') matches no kind and
  // would otherwise vanish -- indistinguishable from a broken drop target.
  // Same principle as the capability refusal below: silence is the worst
  // answer available.
  if (all.length && !attachableFiles(all).length) {
    const caps = currentCaps(ctx);
    const takes = Object.values(ATTACH_KINDS)
      .filter((k) => caps.includes(k.cap)).map((k) => `${k.label}s`);
    showStatus(ctx, takes.length
      ? `Nothing attachable there -- ${takes.join(' or ')} only.`
      : 'This model takes text only.', true);
    return;
  }
  for (const kind of Object.values(ATTACH_KINDS)) {
    addPendingFiles(ctx, all.filter((f) => f.type.startsWith(kind.mime)), kind, target);
  }
}

// The composer's bag: page state, repainted through the composer's own strip.
function composerTarget(ctx) {
  return {
    role: 'user',
    list: (kind) => ctx.state[kind.stateKey],
    render: () => renderAttachStrip(ctx),
  };
}

async function addPendingFiles(ctx, files, kind, target = composerTarget(ctx)) {
  if (!files.length) return;
  // Refuse at STAGING time. The send-side guard is for a DIFFERENT case --
  // media staged on a capable model, then a switch that loses the cap, where
  // "remove them or switch models" is the right words. Here nothing is staged
  // yet, so accepting a blob the user must then hunt down and clear is
  // strictly worse than saying no now. This is also the backstop for a picker
  // bypassed via "All files", and for paste/drop, which have no accept list
  // to bypass in the first place.
  if (!currentCaps(ctx).includes(kind.cap)) {
    showStatus(ctx, `This model does not take ${kind.label}s -- pick a model that does.`, true);
    return;
  }
  // MLX can only render a media marker on a USER turn: mlx-vlm gates it on
  // role in three separate places, so media on an assistant message is not
  // rejected there -- it is MOVED to the latest user turn and described to
  // the model as if it arrived in that message. The provider refuses such a
  // request outright; refusing at STAGING time is the same call the cap gate
  // makes just above, for the same reason (a blob accepted here and rejected
  // at send is a blob the user has to hunt down and clear).
  if (target.role !== 'user' && currentProvider(ctx) === 'mlx') {
    const article = /^[aeiou]/i.test(target.role) ? 'an' : 'a';
    showStatus(ctx, `This model puts ${kind.label}s on user messages only -- `
      + `a gguf model can attach one to ${article} ${target.role} message.`, true);
    return;
  }
  let accepted = [...files];
  if (kind.maxBytes) {
    const oversized = accepted.filter((f) => f.size > kind.maxBytes);
    if (oversized.length) {
      const limitMb = Math.round(kind.maxBytes / (1024 * 1024));
      showStatus(ctx, `${kind.label[0].toUpperCase()}${kind.label.slice(1)} exceeds ${limitMb} MB limit.`, true);
      accepted = accepted.filter((f) => f.size <= kind.maxBytes);
      if (!accepted.length) return;
    }
  }
  const pendingAtStart = target.list(kind);
  const reads = await Promise.all(accepted
    .map((f) => kind.prepare(f, ctx).catch(() => null)));  /* unreadable file -- skip */
  if (!ctx.alive) {
    for (const r of reads) {
      if (r?.previewUrl) URL.revokeObjectURL(r.previewUrl);
    }
    return;
  }
  // send() and clearPendingAttachments REPLACE these arrays rather than
  // emptying them, so a send (or a conversation switch) during the read leaves
  // us holding an orphan: pushing into it would render nothing and lose the
  // file without a word. Drag-and-drop makes multi-megabyte reads routine, so
  // this window is no longer theoretical.
  const pending = target.list(kind);
  if (pending !== pendingAtStart) {
    for (const r of reads) {
      if (r?.previewUrl) URL.revokeObjectURL(r.previewUrl);
    }
    showStatus(ctx, `Attachment discarded -- the composer was cleared while it was still loading.`, true);
    return;
  }
  const usable = reads.filter(Boolean);
  if (!usable.length) return;
  const room = Math.max(kind.max - pending.length, 0);
  const excess = usable.slice(room);
  for (const ex of excess) {
    if (ex?.previewUrl) URL.revokeObjectURL(ex.previewUrl);
  }
  const staged = usable.slice(0, room);
  pending.push(...staged);
  target.render();
  if (kind.key === 'image' && pending === ctx.state.pendingImages) priceStagedImages(ctx);
  // Disclosure, not a prompt: the resolution cap is a cost the user pays
  // silently otherwise, and a confirm on every photo would only train
  // click-through. Says it once per staging batch, and only when it happened.
  const shrunk = staged.filter((e) => e.resized).length;
  if (shrunk) {
    showStatus(ctx, `${shrunk === 1 ? 'Image' : `${shrunk} images`} scaled down to ${MAX_EDGE_PX}px for upload.`);
  }
  // aria-live: chat__status is role="status" -- this announces the cap to
  // screen readers, not just the sighted strip.
  if (usable.length > room) {
    showStatus(ctx, `${kind.max} ${kind.label} max -- ${usable.length - room} not attached.`);
  }
}

// What each staged image costs the selected model, and the size its engine
// would resize the ORIGINAL to (plan W4): one image-plan call over the staged
// sizes and the source sizes. Disclosure, never a gate. Resident models only
// (the server never loads a model to plan), so a cold model says so instead
// of guessing. A result that lands after the images, the model or the page
// moved on is dropped.
async function priceStagedImages(ctx) {
  const s = ctx.state;
  const imgs = s.pendingImages;
  const id = s.modelSelect.value;
  if (!imgs?.length || !id) return;
  const sized = imgs.filter((i) => i.width > 0 && i.height > 0 && i.sourceWidth > 0);
  for (const img of imgs) {
    if (!sized.includes(img)) img.plan = { note: 'size unknown' };
  }
  if (!s.loadedIds.has(id)) {
    for (const img of sized) img.plan = { note: `load ${id} to see what this image costs` };
    paintStagedPlans(ctx);
    return;
  }
  let res;
  try {
    res = await api.imagePlan(id, {
      sizes: sized.flatMap((i) => [[i.width, i.height], [i.sourceWidth, i.sourceHeight]]),
    }, { signal: ctx.signal });
  } catch (e) {
    if (!ctx.alive || s.pendingImages !== imgs || s.modelSelect.value !== id) return;
    for (const img of sized) img.plan = { note: `cost unavailable: ${e.message}` };
    paintStagedPlans(ctx);
    return;
  }
  if (!ctx.alive || s.pendingImages !== imgs || s.modelSelect.value !== id) return;
  sized.forEach((img, k) => {
    const staged = res.images[2 * k];
    const source = res.images[2 * k + 1];
    const t = source?.target;
    const fits = !t || (t[0] === img.width && t[1] === img.height);
    img.plan = {
      model: id, tokens: staged?.tokens,
      fit: fits ? null : { w: t[0], h: t[1], tokens: source.tokens },
      // llama.cpp does not report the size it resizes to (target null).
      fitUnknown: !t,
    };
  });
  paintStagedPlans(ctx);
}

// Resize one staged image, from its ORIGINAL, to exactly the size the
// model's processor would use, then re-price. An explicit choice of detail
// over cost: it may exceed the upload cap, and the badge shows the new cost.
async function fitStagedImage(ctx, img) {
  const fit = img.plan?.fit;
  if (!fit || !img.original) return;
  const out = await resizeImageTo(img.original, fit.w, fit.h);
  if (!ctx.alive || !ctx.state.pendingImages.includes(img)) return;
  if (!out) {
    showStatus(ctx, 'Could not resize that image here -- it is still attached as it was.', true);
    return;
  }
  if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
  Object.assign(img, { blob: out.blob, mediaType: out.mediaType, width: out.width,
                       height: out.height, previewUrl: URL.createObjectURL(out.blob), resized: true });
  showStatus(ctx, `Image resized to ${fit.w}×${fit.h}, the size ${img.plan.model} uses.`);
  renderAttachStrip(ctx);
  await priceStagedImages(ctx);
}

function clearPendingAttachments(ctx) {
  for (const img of ctx.state.pendingImages ?? []) {
    if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
  }
  for (const clip of ctx.state.pendingAudio ?? []) {
    if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl);
  }
  for (const clip of ctx.state.pendingVideo ?? []) {
    if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl);
  }
  ctx.state.pendingImages = [];
  ctx.state.pendingAudio = [];
  ctx.state.pendingVideo = [];
  renderAttachStrip(ctx);
}

// Thumbnail strip for a set of attachments. SHARED by the composer and by an
// open message editor: the remove control, its aria-label and the object-URL
// revoke live here once, so a fix to any of them cannot land on one surface
// and miss the other. `media` is {image: [], audio: []} whose entries are
// either FRESHLY STAGED (a blob plus an object URL) or KEPT -- a stored
// content block the editor is round-tripping verbatim.
// Cost badge and "Fit" (plan W4), on entries the composer priced. The badge
// is text, not a hover, so it reads the same on a phone.
function thumbCost(img) {
  const plan = img.plan;
  if (!plan) return null;
  if (plan.note) {
    return createEl('span', { class: 'attach-thumb__cost muted', title: plan.note }, ['?']);
  }
  const title = `Adds about ${plan.tokens} tokens to the prompt on ${plan.model}`
    + (plan.fitUnknown ? '. This engine does not report the size it resizes images to, so there is nothing to fit.' : '');
  return createEl('span', { class: 'attach-thumb__cost', title }, [`${plan.tokens}t`]);
}

function thumbFit(img, onFit) {
  const fit = img.plan?.fit;
  if (!fit || !onFit) return null;
  // Say which way it goes: on a dynamic-resolution model (Qwen on MLX) the
  // engine's own size for a phone photo is LARGER than the staged 2048px
  // copy, so "Fit" read as "shrink" while it tripled the cost.
  const up = fit.tokens > img.plan.tokens;
  const label = `${up ? 'Full resolution' : 'Shrink'} for ${img.plan.model}: resize to `
    + `${fit.w}×${fit.h}, about ${fit.tokens} tokens (now ${img.plan.tokens})`;
  const b = createEl('button', { class: 'attach-thumb__fit', type: 'button', title: label,
                                 'aria-label': label }, [up ? 'Full res' : 'Shrink']);
  b.addEventListener('click', () => onFit(img));
  return b;
}

// Repaint ONLY the badge and Fit on the composer's existing thumbs. Pricing
// lands asynchronously after staging, and rebuilding the strip then replaced
// a remove button under the user's finger (and dropped keyboard focus).
function paintStagedPlans(ctx) {
  const s = ctx.state;
  const thumbs = [...s.attachStrip.querySelectorAll(
    ':scope > .attach-thumb:not(.attach-thumb--audio):not(.attach-thumb--video)')];
  if (thumbs.length !== s.pendingImages.length) {
    renderAttachStrip(ctx);
    return;
  }
  s.pendingImages.forEach((img, i) => {
    const el = thumbs[i];
    el.querySelectorAll('.attach-thumb__cost, .attach-thumb__fit').forEach((n) => n.remove());
    const parts = [thumbCost(img), thumbFit(img, (target) => fitStagedImage(ctx, target))].filter(Boolean);
    el.append(...parts);
  });
}

function renderMediaStrip(host, media, onChange, onFit = null) {
  // A kept entry renders from the store's own url source; only a staged blob
  // has an object URL, which is also why only a staged one gets revoked.
  const src = (entry) => (entry.kept ? blockSourceUrl(entry.kept) : entry.previewUrl);
  // Real <button> + aria-label naming the target: keyboard-reachable and
  // announced correctly even though the strip has no per-thumb text.
  const removeBtn = (label, fn) => {
    const b = createEl('button', { class: 'attach-thumb__remove', title: label, 'aria-label': label }, ['×']);
    b.addEventListener('click', fn);
    return b;
  };
  const drop = (list, i) => {
    const [removed] = list.splice(i, 1);
    if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
    onChange();
  };
  const videos = media.video ?? [];
  host.hidden = !media.image.length && !media.audio.length && !videos.length;
  const imageThumbs = media.image.map((img, i) => createEl('div', { class: 'attach-thumb' }, [
    createEl('img', { src: src(img), alt: '', decoding: 'async' }),
    removeBtn(`Remove image ${i + 1}`, () => drop(media.image, i)),
    thumbCost(img),
    thumbFit(img, onFit),
  ]));
  const audioChips = media.audio.map((clip, i) => createEl('div', { class: 'attach-thumb attach-thumb--audio' }, [
    createEl('span', { class: 'attach-thumb__audio-name', title: clip.name || 'audio' },
      [clip.name || 'audio']),
    removeBtn(`Remove audio ${clip.name || i + 1}`, () => drop(media.audio, i)),
  ]));
  const videoChips = videos.map((clip, i) => {
    const sizeLabel = clip.sizeBytes ? ` (${(clip.sizeBytes / (1024 * 1024)).toFixed(1)} MB)` : '';
    const name = clip.name || (clip.kept?.source?.type === 'frames'
      ? `video (${clip.kept.source.frames?.length ?? 0} frames)` : 'video');
    return createEl('div', { class: 'attach-thumb attach-thumb--video' }, [
      createEl('span', { class: 'attach-thumb__video-name', title: `${name}${sizeLabel}` },
        [`${name}${sizeLabel}`]),
      removeBtn(`Remove video ${clip.name || i + 1}`, () => drop(videos, i)),
    ]);
  });
  host.replaceChildren(...imageThumbs, ...audioChips, ...videoChips);
}

function currentVisionGeometry(ctx) {
  const s = ctx.state;
  const id = s.modelSelect?.value;
  if (!id) return null;
  return s.adminRows?.get(id)?.engine?.vision
    ?? s.models?.find((m) => m.id === id)?.engine?.vision
    ?? null;
}

function currentBudgetTokens(ctx) {
  const id = ctx.state.imageBudget ?? 'auto';
  return IMAGE_BUDGET_PRESETS.find((p) => p.id === id)?.maxTokens ?? null;
}

async function applyImageBudget(ctx, budgetId) {
  const s = ctx.state;
  if (s.imageBudget === budgetId) return;
  s.imageBudget = budgetId;
  const imgs = s.pendingImages ?? [];
  if (!imgs.length) return;
  const budgetTokens = currentBudgetTokens(ctx);
  const vision = currentVisionGeometry(ctx);
  for (const img of imgs) {
    if (!img.original) continue;
    const out = await prepareImage(img.original, { budgetTokens, vision });
    if (!ctx.alive || !s.pendingImages.includes(img)) return;
    if (img.previewUrl) URL.revokeObjectURL(img.previewUrl);
    Object.assign(img, {
      blob: out.blob,
      mediaType: out.mediaType,
      width: out.width,
      height: out.height,
      previewUrl: URL.createObjectURL(out.blob),
      resized: out.resized,
    });
  }
  renderAttachStrip(ctx);
  await priceStagedImages(ctx);
}

function buildAttachBudgetPicker(ctx) {
  const activeId = ctx.state.imageBudget ?? 'auto';
  const groupName = 'chat-image-budget';
  const items = [];
  for (const preset of IMAGE_BUDGET_PRESETS) {
    const inputId = `${groupName}-${preset.id}`;
    const radio = createEl('input', {
      type: 'radio',
      id: inputId,
      name: groupName,
      value: preset.id,
      class: 'sr-only attach-budget__input',
      checked: preset.id === activeId,
    });
    radio.addEventListener('change', () => {
      if (radio.checked) applyImageBudget(ctx, preset.id);
    });
    const label = createEl('label', {
      for: inputId,
      class: 'attach-budget__opt',
      title: preset.title,
    }, [preset.shortLabel]);
    items.push(radio, label);
  }
  return createEl('fieldset', { class: 'attach-budget' }, [
    createEl('legend', { class: 'sr-only' }, ['Image detail budget']),
    ...items,
  ]);
}

function renderAttachStrip(ctx) {
  const s = ctx.state;
  renderMediaStrip(
    s.attachStrip,
    { image: s.pendingImages, audio: s.pendingAudio, video: s.pendingVideo },
    () => renderAttachStrip(ctx),
    (img) => fitStagedImage(ctx, img),
  );
  if (s.pendingImages?.length) {
    s.attachStrip.append(buildAttachBudgetPicker(ctx));
  }
}

// Stored shape is Messages-style content blocks (what the server persists);
// hasMediaBlocks feeds msgSignature: a row carrying media has to rebuild when
// the model's capabilities change, because what is sendable changes with them.
// It no longer gates Edit -- the editor round-trips media since v2.0.15.
function hasBlocks(msg, type) {
  return Boolean(msg.content_blocks?.some((b) => b.type === type));
}

function hasMediaBlocks(msg) {
  return hasBlocks(msg, 'image') || hasBlocks(msg, 'audio') || hasBlocks(msg, 'video');
}

// One place that knows how a media block becomes a renderable URL. RENDER
// only since Phase 2: the wire is built server-side (_wire_content in
// conversation_generate_api.py -- data URLs for images, RAW base64 for
// audio). Since schema v7 stored blocks usually carry url sources
// (/v1/conversations/{id}/media/{id}); the base64 branch survives for
// just-staged previews and any pre-v7-shaped payload.
function blockSourceUrl(b) {
  return b.source.type === 'url'
    ? b.source.url
    : `data:${b.source.media_type};base64,${b.source.data}`;
}

// Base64 is minted HERE and nowhere else. It used to exist three times over at
// send -- the data URL retained since staging, the slice taken to build these
// blocks, and the JSON string of the whole body -- for every attachment, at
// full camera-roll resolution. Now the staged bytes are already capped and the
// base64 lives only as long as the request.
// One staged attachment as a content block. A KEPT entry (the message editor
// round-tripping media the row already holds) is ALREADY a stored block and is
// passed through byte-for-byte: re-encoding would mint a new blob and strand
// the old one, which the store's media GC would then reclaim (see the media
// note in buildEditEl).
const encodeMediaEntry = (entry, type) => (entry.kept
  ? Promise.resolve(entry.kept)
  : blobToBase64(entry.blob).then((data) => ({
    type, source: { type: 'base64', media_type: entry.mediaType, data },
  })));

// A NEW message: media first, then the text. This is the composer's own
// convention and there is no prior order to respect.
async function buildContentBlocks(text, images, audio, video = []) {
  // In PARALLEL: eight staged photos read one after another put eight full
  // FileReader round trips in series at exactly the moment the user is waiting
  // on the send. Promise.all costs the slowest read instead of their sum;
  // block order within each kind is all that has to hold, and it does.
  const blocks = await Promise.all([
    ...images.map((img) => encodeMediaEntry(img, 'image')),
    ...audio.map((clip) => encodeMediaEntry(clip, 'audio')),
    ...video.map((clip) => encodeMediaEntry(clip, 'video')),
  ]);
  if (text) blocks.push({ type: 'text', text });
  return blocks;
}

// An EDIT of an existing row: preserve THAT ROW'S order, which the composer's
// convention would otherwise rewrite. This is a separate assembler on purpose
// -- the two answer different questions, and collapsing them would mean one of
// them is wrong. A row stored [text, image] came back [image, text] under the
// composer rule, and on gguf that is not cosmetic: llama-server rewrites an
// image part into a POSITIONAL media marker, so a text-only edit silently
// moved the picture relative to the caption in the rendered prompt. (On MLX it
// cannot matter -- mlx-vlm re-derives marker order per model -- which is
// exactly why this had to be reasoned about rather than observed.)
//
// The editor merges every text block into ONE box, so the edited text takes
// the position of the FIRST text block and any others are dropped. Kept media
// holds its stored position; newly attached media appends after it.
// EXPORTED so the browser check can run it on row objects that were replaced
// under an open editor, which is the case the fingerprint match exists for and
// one the page cannot be driven into without a second model.
export async function editedContentBlocks(original, text, images, audio, video = []) {
  const entries = [
    ...images.map((e) => [e, 'image']),
    ...audio.map((e) => [e, 'audio']),
    ...video.map((e) => [e, 'video']),
  ];
  // Kept media is matched by what it is, never by which object holds it. The
  // editor's entries can outlive the row objects they were built from: a
  // resync replaces every row object, and an editor rebuilt after that (a
  // model switch changes its signature) carries the old entries across. Matched
  // by identity, nothing was found, the save went out as text only, and the
  // store's GC deleted the picture. Counted, so two identical blocks on one
  // row are each kept once.
  const keptLeft = new Map();
  for (const [e] of entries) {
    if (!e.kept) continue;
    const key = blockFingerprint(e.kept);
    keptLeft.set(key, (keptLeft.get(key) ?? 0) + 1);
  }
  const fresh = entries.filter(([e]) => !e.kept);
  const blocks = [];
  let textPlaced = false;
  for (const b of original ?? []) {
    if (b.type === 'text') {
      if (!textPlaced && text) { blocks.push({ type: 'text', text }); }
      textPlaced = true;  // later text blocks were merged into the same box
      continue;
    }
    const key = blockFingerprint(b);
    const left = keptLeft.get(key) ?? 0;
    if (left > 0) {
      blocks.push(b);
      keptLeft.set(key, left - 1);
    }
  }
  blocks.push(...await Promise.all(fresh.map(([e, type]) => encodeMediaEntry(e, type))));
  if (!textPlaced && text) blocks.push({ type: 'text', text });
  return blocks;
}

// ---------------------------------------------------------------------------
// send + stream
// ---------------------------------------------------------------------------

async function send(ctx) {
  const s = ctx.state;
  const text = s.textarea.value.trim();
  const images = s.pendingImages;
  const audio = s.pendingAudio;
  const video = s.pendingVideo ?? [];
  if (!text && !images.length && !audio.length && !video.length) return;
  stopChatSpeech(ctx);
  if (s.voice?.autoSpeak && s.ttsModels?.length) s.ttsPlayer?.unlock?.();
  if (s.micRecorder) cancelChatRecording(ctx);
  // Loud, not silent: Enter during a stream (the button already reads Stop)
  // must say why nothing was sent.
  if (refuseWhileStreaming(ctx)) return;
  if (!s.modelSelect.value) {
    showStatus(ctx, 'No models available.', true);
    return;
  }
  // A pending switch warning leaves the select on an unconfirmed target;
  // sending WITH that target selected is the strongest confirmation there
  // is -- commit it (which also clears the warning) rather than sending to
  // a model the conversation isn't labelled with.
  if (s.committedModelId && s.modelSelect.value !== s.committedModelId) {
    commitModelSwitch(ctx, s.modelSelect.value);
  }
  // Attachments staged on a capable model must not ride to a model that
  // lost the cap on switch -- fail loudly, keep them staged for a re-pick.
  // DELIBERATE ASYMMETRY with history media (dropped server-side by the
  // generate endpoint, disclosed per-message by buildMessageEl): staged
  // media is something the user just chose and can trivially un-choose, so
  // BLOCK; history is work already done, and refusing to talk until it's
  // deleted punishes the wrong thing, so history DROPS with disclosure.
  // Do not "fix" one site to match the other.
  const caps = currentCaps(ctx);
  if (images.length && !caps.includes('vision')) {
    showStatus(ctx, 'This model does not take images -- remove them or switch models.', true);
    return;
  }
  if (audio.length && !caps.includes('audio')) {
    showStatus(ctx, 'This model does not take audio -- remove it or switch models.', true);
    return;
  }
  if (video.length && !caps.includes('video')) {
    showStatus(ctx, 'This model does not take video -- remove it or switch models.', true);
    return;
  }

  const title = (text || (video.length ? 'Video message' : audio.length ? 'Audio message' : 'Image message')).slice(0, 50);
  s.textarea.value = '';
  s.composerDrafts.delete(s.activeId);  // sent: no longer an unsent draft
  autoGrow(s.textarea);
  s.pendingImages = [];
  s.pendingAudio = [];
  s.pendingVideo = [];
  renderAttachStrip(ctx);
  showStatus(ctx, '');
  closePromptPreview(ctx); // it described the draft that is now being sent
  // The conversation this message belongs to, for the failure path below: null
  // until the first send creates one. s.activeId cannot stand in for it there,
  // because the user can open another conversation while the POST is in flight.
  let home = s.activeId ?? null;
  const revokeAll = () => {
    for (const img of images) { if (img.previewUrl) URL.revokeObjectURL(img.previewUrl); }
    for (const clip of audio) { if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl); }
    for (const clip of video) { if (clip.previewUrl) URL.revokeObjectURL(clip.previewUrl); }
  };

  try {
    // Inside the try: encoding is real work that can fail, and the restore
    // path below is exactly what a failure here needs.
    const content = (images.length || audio.length || video.length)
      ? await buildContentBlocks(text, images, audio, video) : text;
    if (!ctx.alive) {
      revokeAll();
      return;
    }
    if (!s.activeId) {
      // The first send creates the conversation from exactly what the drawer
      // shows: the prompt box, the panel, and the stamp of a preset applied
      // before it (see presetForNewDoc for why a merely selected one is not).
      const promptBeforeCreate = s.systemPrompt;
      const conv = await api.createConversation({
        title,
        model_id: s.modelSelect.value || undefined,
        system_prompt: s.systemPrompt || undefined,
        system_media: s.systemMedia?.length ? s.systemMedia : undefined,
        params: snapshotSettings(),
        applied_preset_id: s.appliedPresetId || undefined,
      });
      if (!ctx.alive) return;
      writeDraftPrompt(null); // adopted by the conversation this send created
      s.appliedPresetId = conv.applied_preset_id ?? null;
      s.systemMedia = conv.system_media ?? [];
      s.conversations.unshift(conv);
      s.activeId = conv.id;
      home = conv.id;
      // Every other activeId move goes through selectConversation, which is
      // where the remembered id is written. This branch does not, so without
      // this the conversation you START by typing and sending is the one case
      // the restore never learns about -- masked by the fallback landing on
      // conversations[0], which is the same row right up until it is not.
      lsWrite(LAST_CONV_KEY, conv.id);
      s.messages = [];
      if (s.systemPrompt !== promptBeforeCreate) {
        // prompt changed while the create was in flight -- it has a home now
        putSystemPrompt(ctx, conv.id, s.systemPrompt);
      } else {
        s.systemPrompt = conv.system_prompt ?? null;
      }
      // an open drawer's sysprompt textarea was built for activeId=null --
      // rebind it to the conversation that now owns the prompt
      drawer.requestRebuild({ force: true });
      s.presetBar.syncIndicator(); // the new conversation may match a preset
      renderConvList(ctx);
    } else {
      const conv = s.conversations.find((c) => c.id === s.activeId);
      if (conv && conv.title === 'New conversation' && !s.messages.length) {
        const prevTitle = conv.title;
        conv.title = title;
        api.updateConversation(s.activeId, { title: conv.title }).catch((err) => {
          conv.title = prevTitle;
          if (ctx.alive) {
            renderConvList(ctx);
            showStatus(ctx, `Could not save title: ${err.message}`, true);
          }
        });
        renderConvList(ctx);
      }
    }

    // The user turn posts as plain CRUD (immediate render, loud failure);
    // the generate call then builds its prompt from the store, which
    // includes this row. (The endpoint could persist it too -- deliberately
    // unused so the typed text is on screen and saved before any
    // generation concern can interfere.)
    const convId = s.activeId; // anchor: a switch mid-POST must not leak into another conv
    const msg = await api.addMessage(convId, { role: 'user', content });
    revokeAll();
    if (!ctx.alive) return;
    if (s.activeId !== convId) {
      // Saved to its own conversation, and a reselect fetches it. But no reply
      // was asked for: generation is started from the open conversation, and
      // that is a different one now. Say so, or the message sits there
      // unanswered with nothing to explain why.
      showStatus(ctx, 'Your message was saved to the conversation you left, but no reply was '
        + 'requested there. Open it, edit that message and use Save & Regenerate.', true);
      return;
    }
    // Idempotent by id: a resume merge that landed while the POST was in
    // flight may already hold this row (the server's list saw the bump).
    if (!s.messages.some((m) => m.id === msg.id)) s.messages.push(msg);
    renderMessages(ctx);
    scrollMessages(ctx, true);
    startStream(ctx, { mode: 'append' });
  } catch (err) {
    if (!ctx.alive) {
      revokeAll();
      return;
    }
    if ((s.activeId ?? null) !== home) {
      // The user opened another conversation while this send was in flight.
      // Putting the text and attachments back "as they were" would put them in
      // the composer of the conversation now on screen, and the next Send
      // would post them there. The text goes back to its own conversation's
      // draft instead; staged attachments belong to the conversation they were
      // picked in (clearPendingAttachments), so they are dropped, and said so.
      if (text) s.composerDrafts.set(home ?? NO_DOC, text);
      revokeAll();
      const kept = text ? ' Its text is back in that conversation\'s draft.' : '';
      const lost = (images.length || audio.length || video.length) ? ' Its attachments were not kept.' : '';
      showStatus(ctx, `Send failed in the conversation you left: ${err.message}.${kept}${lost}`, true);
      return;
    }
    // The message did NOT reach the store -- restore its text and attachments
    // without clobbering anything typed or staged while the failed send was
    // in flight, and revoke any overflow object URLs (FB-61).
    if (text) {
      s.textarea.value = s.textarea.value ? `${text}\n${s.textarea.value}` : text;
      autoGrow(s.textarea);
    }
    const mergeMedia = (failed, current, max) => {
      const combined = [...failed, ...current];
      for (const extra of combined.slice(max)) {
        if (extra?.previewUrl) URL.revokeObjectURL(extra.previewUrl);
      }
      return combined.slice(0, max);
    };
    s.pendingImages = mergeMedia(images, s.pendingImages, MAX_ATTACH_IMAGES);
    s.pendingAudio = mergeMedia(audio, s.pendingAudio, MAX_ATTACH_AUDIO);
    s.pendingVideo = mergeMedia(video, s.pendingVideo ?? [], MAX_ATTACH_VIDEO);
    renderAttachStrip(ctx);
    showStatus(ctx, `Send failed: ${err.message}`, true);
  }
}

// The request body no longer exists client-side (Phase 2): the server
// builds it from the store -- system prompt, sampler bag (cap-gated), rows
// with history media dropped-and-counted for the target model. The
// per-message drop DISCLOSURE stays client-rendered (buildMessageEl), off
// the same capabilities, so the transcript states what the server omits.

function startStream(ctx, opts = {}) {
  const s = ctx.state;
  if (s.stream || !s.activeId) return;
  const { mode = 'append', messageId = null, continueMsg = null } = opts;

  const controller = ctx.linkedController();

  // Streaming placeholder message. A CONTINUATION streams into the tail of
  // an EXISTING message (continueMsg, the anchor): the placeholder is
  // seeded with its content and replaces its rendered element; the SERVER
  // merges the combined text back onto that same row.
  const baseContent = continueMsg?.content ?? '';
  const role = continueMsg?.role ?? 'assistant';
  const contentEl = createEl('div', { class: 'message-content' });
  const md = new MarkdownStream(contentEl);
  // A continuation's prior text is seeded through the SAME renderer, so its
  // blocks are already classified and committed before the first delta -- the
  // anchor's content is never re-parsed again for the life of the stream.
  if (baseContent) md.render(baseContent);
  const targetConvId = s.activeId;
  const canEndThinking = currentCaps(ctx).includes('thinking_budget');
  const thinkingEl = buildThinkingEl(
    continueMsg?.thinking ?? '',
    true,
    canEndThinking ? async (endBtn) => {
      if (endBtn.disabled) return;
      endBtn.disabled = true;
      endBtn.textContent = 'Ending…';
      // Post to the stream's own conversation (FB-38) and restore the button
      // if the request is refused or fails (FB-03).
      const status = await endReasoningGenerate(targetConvId);
      if (!ctx.alive) return;
      if (!status || status >= 400) {
        endBtn.disabled = false;
        endBtn.textContent = 'End thinking';
        if (s.activeId === targetConvId) {
          showStatus(ctx, status
            ? `Could not end thinking (HTTP ${status}).`
            : 'Could not end thinking: request failed.', true);
        }
      }
    } : null,
  );
  thinkingEl.hidden = !continueMsg?.thinking;
  const endThinkingBtn = thinkingEl.querySelector('.thinking__end');
  const msgEl = createEl('div', { class: `message message--${role} message--streaming` }, [
    thinkingEl,
    createEl('div', { class: 'message-bubble' }, [contentEl]),
  ]);

  const stream = {
    controller,
    targetConvId,
    launched: false,
    continueMsg,
    baseContent,
    baseThinking: continueMsg?.thinking ?? '',
    content: '',
    thinking: '',
    md,
    // What the thinking box already holds, so a paint appends the delta
    // instead of rewriting the whole string (buildThinkingEl seeded it).
    thinkingWritten: (continueMsg?.thinking ?? '').length,
    contentDirty: false,
    thinkingDirty: false,
    waiting: true, // no delta yet -- the wait status below is still on screen
    els: { msgEl, contentEl, thinkingBody: thinkingEl.querySelector('.thinking__body'), thinkingEl, endThinkingBtn },
  };
  s.stream = stream;
  // List STRUCTURE goes through renderMessages only (it appends the stream
  // node and, for a continuation, excludes the anchor's own row). The painter
  // updates text INSIDE the node; nothing here touches the list by hand --
  // hand-placed nodes are what let stream end leave a frame with the
  // response missing.
  renderMessages(ctx);
  scrollMessages(ctx, true);
  s.remoteGenerating = false;  // the local stream owns the button now
  noteRunState(ctx, targetConvId, true);
  notifyChatActivity(ctx);
  paintSendBtn(s.sendBtn, true, 'Stop this run and keep what has been generated so far');
  s.setUnloadGuard(true);

  // The dead air before the first token is the one moment the user cannot
  // tell a slow model from a hung one -- and on a cold target it is a
  // multi-GB load, the single longest wait in the app, previously shown as
  // an empty bubble. Name it. Cleared by the first delta below (thinking
  // counts: a reasoning model emits thinking first, and leaving "Loading…"
  // up while thinking streams would be a lie).
  const modelId = s.modelSelect.value;
  const cold = isCold(ctx, modelId);
  // Remembered so teardown can clear THIS line and nothing else: an abort
  // resolves asynchronously, so a status written after the abort (e.g. the
  // model-switch disclosure, when the user switches away mid-wait) would
  // otherwise be wiped by the dying stream's cleanup.
  stream.waitStatus = cold
    ? `Loading ${modelId}… (the first token follows the load — this can take a while)`
    : 'Waiting for the first token…';
  showStatus(ctx, stream.waitStatus);

  const isCurrent = () => s.stream === stream && s.activeId === stream.targetConvId;
  // Idempotent: fires on every delta, does work on the first.
  const firstDelta = () => {
    if (!stream.waiting) return;
    stream.waiting = false;
    if (ctx.alive && isCurrent()) showStatus(ctx, '');
    // The load just landed, so the dots and the Load button are stale NOW,
    // not only at completion -- a long generation would otherwise show a
    // resident model as idle for its whole duration.
    if (cold && ctx.alive) refreshLoadedIds(ctx);
  };

  // The stored conversation is the request's BASE, but the panel is the
  // user's live intent and its writes to the store are asynchronous
  // (debounced params PUT, fire-and-forget model PUT) -- a Send inside
  // that window would generate with stale store values. Two halves close
  // the race: overrides carry the SET panel values + current model, and
  // the debounced params PUT is FLUSHED first, because a CLEARED value is
  // expressed by absence and only the PUT can spell that (overrides
  // cannot un-set a stored key).
  const overrides = { model: s.modelSelect.value, ...samplerParams(currentModel(ctx)) };
  const launch = () => streamGenerate(stream.targetConvId,
    { mode, message_id: messageId, overrides }, {
    signal: controller.signal,
    onToken: (_, full) => { firstDelta(); stream.sawEvent = true; stream.content = full; stream.contentDirty = true; if (ctx.alive) s.paint(); },
    onThinking: (_, full) => { firstDelta(); stream.sawEvent = true; stream.thinking = full; stream.thinkingDirty = true; if (ctx.alive) s.paint(); },
    onSaved: () => { stream.sawEvent = true; },
    // Prefill progress (heylook_progress; both engines), only ever before the
    // first delta. It REPLACES the wait line and becomes the line teardown
    // compares against, so a zero-token completion still clears it.
    onProgress: ({ processed, total }) => {
      if (!stream.waiting || !ctx.alive || !isCurrent()) return;
      stream.waitStatus = `Reading the prompt… ${processed.toLocaleString()} / ${total.toLocaleString()} tokens`;
      showStatus(ctx, stream.waitStatus);
    },
    onRetryWait: (wait) => {
      if (ctx.alive && isCurrent()) showStatus(ctx, `Server busy -- retrying in ${wait}s…`);
    },
    onComplete: (result) => {
      finishGenerate(ctx, stream, result);
      // A send can load the target AND evict the previous resident
      // (max_loaded_models=1) -- completion is when the residency dots and
      // the Load button go stale, so refresh them here rather than polling.
      if (ctx.alive) refreshLoadedIds(ctx);
    },
    onError: (err) => {
      // In-band typed error: the stream is still alive and heylook_saved
      // may still follow (a partial persists) -- surface it, let
      // onComplete do the cleanup. Transport/HTTP errors end the stream
      // with no onComplete, so they clean up here.
      if (err.inBand) {
        stream.inBandError = err;
        if (ctx.alive && isCurrent()) showStatus(ctx, `Generation failed: ${err.message}`, true);
        return;
      }
      handleStreamError(ctx, stream, err);
    },
  });
  // Flush the pending document PUTs, then launch (usually an instant resolve).
  // BOTH of them: this route builds the request FROM THE STORE, so anything
  // still sitting in a debounce window is a field the generation will not see.
  // The params half has been here since the 2026-08-13 review finding (reset
  // temperature + fast Send generated at the stored value); the system prompt
  // is the same shape and was missed -- edit the prompt, Send inside the 400ms
  // window, and the turn runs on the PREVIOUS prompt with nothing on screen
  // saying so. allSettled because a failed save must not swallow the send;
  // the writers report their own errors.
  // Guarded: a teardown/switch during the flush must not launch a stream
  // for a page state that no longer exists.
  Promise.allSettled([
    Promise.resolve(s.paramsBinder?.flush?.()),
    Promise.resolve(s.promptSection?.flush?.()),
  ]).then(() => {
    if (ctx.alive && s.stream === stream) {
      stream.launched = true;
      launch();
    }
  });
}

// Throttled painter (one per mount, created in setup): renders only the
// halves that changed since the last frame.
function paintStream(ctx) {
  const s = ctx.state;
  const stream = s.stream;
  if (!stream || s.activeId !== stream.targetConvId) return;
  // Measured before anything below mutates the DOM -- see followingTail.
  const following = followingTail(ctx);
  if (stream.contentDirty) {
    stream.contentDirty = false;
    if (stream.content && stream.els.endThinkingBtn) {
      stream.els.endThinkingBtn.hidden = true;
    }
    // Prefix + new text are still ONE markdown document -- constructs spanning
    // the seam were the reason the old painter re-rendered the whole thing
    // every frame. MarkdownStream keeps that guarantee by choosing a cut no
    // construct can span, instead of by never cutting.
    stream.md.render(stream.baseContent + stream.content);
  }
  if (stream.thinkingDirty) {
    stream.thinkingDirty = false;
    stream.els.thinkingEl.hidden = false;
    // Same seam rule as content: a continuation's seeded prior thinking must
    // survive the first new thinking delta, not vanish until finishStream.
    stream.thinkingWritten = appendPlainText(stream.els.thinkingBody,
      stream.baseThinking + stream.thinking, stream.thinkingWritten);
  }
  if (following) pinToTail(ctx);
}

// The Stop button: SERVER-side abort. The partial persists on the server
// and the open stream still delivers the saved rows, so the fetch is left
// alone -- aborting it would throw that final state away. EXCEPT when the
// server answers 404 (nothing active): the stream is in a client-side-only
// phase -- the 503-busy retry sleep, or the dispatch window before the
// claim -- and only a local abort actually stops it.
function stopStream(ctx) {
  const stream = ctx.state.stream;
  if (!stream) return;
  stopGenerate(stream.targetConvId).then((status) => {
    // 404 = nothing active server-side. Abort locally ONLY if this stream
    // has produced no events yet (the 503-retry sleep / dispatch window).
    // Once events flowed, a 404 means the server already FINISHED and
    // released its claim while the tail -- including heylook_saved -- is
    // still in flight to us; aborting then would report a completed
    // generation as "Stopped" and drop the saved rows (review 2026-08-13).
    if (status === 404 && ctx.state.stream === stream && !stream.sawEvent) {
      // ONLY here does userStopped belong. It marks a LOCAL abort that really
      // does mean the run is over, so the end may say "Stopped" -- and this is
      // the one outcome of the four where nothing else can say it (a 200 is
      // covered by end_reason 'aborted').
      //
      // It used to be set unconditionally at the top of this function, which
      // re-opened the exact regression the 2026-08-13 review fixed from the
      // other side: on a 404 WITH events the server had already finished, the
      // stream completes with the whole answer, and the flag made the UI
      // report "Stopped -- partial response saved." over a complete response.
      // A null status (the DELETE never reached the server) lied the same way
      // about a run that was still going.
      stream.userStopped = true;
      stream.controller.abort();
      return;
    }
    // The DELETE never arrived (offline, 5xx). The run is still going, the
    // stream keeps painting, and the button still reads Stop -- so saying
    // nothing invites a second press that does exactly as little. stopRemote
    // already models this; the two make the same promise about the same
    // endpoint and must not diverge.
    if (status === null && ctx.state.stream === stream) {
      showStatus(ctx, 'Could not reach the server to stop it — still generating.', true);
    }
  });
}

// Conversation switch, model switch, delete: kill the fetch. NOT teardown --
// page.js's unmount() aborts ctx.signal and linkedController chains the
// stream's controller off it, so leaving the page never comes through here.
// `teardown` is the WEAKEST claim rather than a dead one: it is the default
// that makes a reason-less call safe, and deleteConversation now passes it
// deliberately for the case where the stop never reached the server and there
// is nothing to assert. This ends our SUBSCRIPTION, not the run -- the server detaches the generation and it
// finishes and commits the WHOLE answer (conversation_generate_api._Run), so
// the next select of that conversation gets the complete reply, not a
// truncated one. Only an explicit Stop (DELETE .../generate -> abort_event)
// keeps just the partial. Do not re-describe this as "persists the partial";
// it did work that way once, and the stale comment made walking away look
// lossy in the user guide until the server was read.
// The reasons, as a frozen set rather than four bare literals across five
// call sites and two consumers -- a typo'd reason silently reads as "not that
// one" at every consumer, which is the quietest possible failure.
const ABANDON = Object.freeze({
  TEARDOWN: 'teardown',              // the weakest claim: 'we do not know' (see below)
  CONVERSATION: 'switch-conversation',
  DELETE: 'delete',                  // genuinely ended server-side
});

// How STRONG a claim each reason makes about the run's fate. Only DELETE says
// the run really ended server-side; the two switches say the opposite (it
// detaches and finishes); TEARDOWN says nothing, being the default nothing
// sets. Ranked because abortStream can be called twice for one stream and was
// last-writer-wins, so the second call SILENTLY WEAKENED the first: delete
// aborts the stream and then selects the next conversation, which aborts it
// again as `switch-conversation`. Nothing reads DELETE today, which is exactly
// why the downgrade was invisible -- a reason is a claim, and a claim that can
// be quietly overwritten by a later, weaker one is not one the next consumer
// can trust.
const ABANDON_RANK = Object.freeze({
  [ABANDON.TEARDOWN]: 0,
  [ABANDON.CONVERSATION]: 1,
  [ABANDON.DELETE]: 2,
});

// Is `id` a model the first message would have to load? Silent when residency
// is unknown -- a guess is worse than nothing (same rule as the dots). One
// derivation: it had grown copies in startStream, commitModelSwitch and
// abandonNote.
function isCold(ctx, id) {
  const s = ctx.state;
  return Boolean(s.loadedKnown && id && !s.loadedIds.has(id));
}

function abortStream(ctx, reason = ABANDON.TEARDOWN) {
  const stream = ctx.state.stream;
  if (!stream) return;
  // WHY we let go decides what the end is allowed to claim. "Stopped" is a
  // statement about the SERVER, and only two of these reasons make it true.
  // The STRONGEST reason wins, not the last one -- see ABANDON_RANK. Equal
  // ranks still take the later value: two switches are both "abandoned", and
  // the newer one describes where the user actually is.
  const held = ABANDON_RANK[stream.abandonReason] ?? -1;
  if ((ABANDON_RANK[reason] ?? 0) >= held) stream.abandonReason = reason;
  stream.controller.abort();
}

// What to say when we dropped the subscription and the run did NOT stop. This
// is the app's one disclosure of its best behaviour: the generation detaches,
// finishes, and commits the whole answer (conversation_generate_api._Run), so
// walking away costs nothing -- and nobody could discover that, because the
// only place it was ever mentioned was a status line you saw if you happened
// to come back mid-run.
function abandonNote() {
  return `${GENERATING_PREFIX} — the reply will be saved to this conversation and will appear here when it finishes.`;
}

function releaseStream(ctx, stream) {
  const s = ctx.state;
  // No-op after normal completion; drops the linkedController chain listener.
  stream.controller.abort();
  if (s.stream !== stream) return;
  s.stream = null;
  if (!stream.launched) noteRunState(ctx, stream.targetConvId, false);
  s.setUnloadGuard(false);
  // The row stops being a streaming row the moment its stream is over, on
  // every ending. The class drives the caret, and a row whose resync never
  // lands is never re-rendered, so the caret blinked on over a dead stream.
  stream.els?.msgEl?.classList.remove('message--streaming');
  if (!ctx.alive) {
    // Clear the nav dot on unmount so leaving Chat mid-reply cannot leave the
    // dot stuck on forever after the run finishes; Chat restates it on mount (FB-07).
    window.dispatchEvent(new CustomEvent('heylook:chat-activity', { detail: { busy: false } }));
    return;
  }
  notifyChatActivity(ctx);
  // Restore from the CONVERSATION's state, not from a literal. This stream is
  // over, but the document on screen may be one the server is still generating
  // for -- switch away from a live run into another live run and the abandoned
  // stream's unwind lands last, so a hardcoded 'Send' would erase the only
  // control for the run that is still going. It is the same fact
  // setRemoteGenerating already holds, so read it rather than re-derive it.
  setSendButton(s, s.remoteGenerating);
  // A wait line must not outlive its stream: a zero-token completion, or a
  // Stop pressed during the load, never reaches firstDelta and would strand
  // "Loading…" on screen for good. Clear it only while it is still the line
  // ON SCREEN -- anything written since (the model-switch disclosure, a retry
  // notice) belongs to whatever wrote it. Callers set their own message AFTER
  // this (handleStreamError, finishGenerate's status line), so this can't eat
  // an error either.
  if (stream.waiting && s.activeId === stream.targetConvId
      && s.statusEl.textContent === stream.waitStatus) {
    showStatus(ctx, '');
  }
}

// The server persisted everything before the stream ended (or its
// disconnect path is doing it) -- the client's job is display + adoption.
// No client persistence, no pendingSave window, no unsaved fallback row:
// the whole class of "the mirror wrote something the store didn't get"
// cannot occur on this path anymore.
//
// Adoption is ASSIGNMENT FROM THE SAVED EVENT (spec §4), synchronously: the
// streamed node is never removed by hand -- the same renderMessages pass
// that inserts the saved rows reconciles it away, so there is no frame with
// the response absent and no scrollHeight collapse (the old order removed
// the node, THEN awaited a wholesale GET: on an image conversation that
// round-trip re-downloaded every base64 block, and for its whole duration
// the response was gone and the viewport clamped upward). The GET survives
// only as the fallback for endings that carry no usable rows: transport
// death (no heylook_saved at all -- recovery loop below) and the
// failed/empty generation, where resync is what brings back the tail the
// regenerate/continue mirror hid.
//
// Shares only a NAME with notebook.js's `finishGenerate`. Chat's run is
// server-side (/v1/conversations/{id}/generate), so this one owns saved-row
// adoption, stop/abandon vocabulary and the recovery retry; notebook's run is
// client-side (/v1/messages) and its version is 24 lines with none of that.
async function finishGenerate(ctx, stream, { content, thinking, usage, aborted, saved }) {
  const s = ctx.state;
  releaseStream(ctx, stream);

  if (!ctx.alive || s.activeId !== stream.targetConvId) return;

  // `serverState` is the AUTHORITATIVE answer to "is the run still going",
  // and it is the whole reason the branch below needs no proxies. It was
  // already being fetched here and thrown away.
  let serverState = null;
  if (saved?.messages?.length) {
    // heylook_saved is the server saying the run is over and committed.
    noteRunState(ctx, stream.targetConvId, false);
    adoptSavedRows(ctx, saved.messages);
    renderMessages(ctx);
  } else {
    serverState = await resyncMessages(ctx, stream.targetConvId);
    // `s.stream` is the load-bearing third of this guard. releaseStream nulled
    // it BEFORE the await above, so for the whole of that GET the composer
    // reads "Send" and startStream's `if (s.stream)` bar is down -- a SECOND
    // run can be live by the time we resume.
    //
    // This branch is reached by ANY ending that leaves no usable saved rows,
    // and an abort is NOT required: a transport death that never delivered
    // heylook_saved lands here from an otherwise normal run, which is what the
    // e2e check drives. Conversation identity cannot close the window because
    // several of those endings leave activeId untouched -- a mid-stream model
    // switch does, and so does deleteConversation, which aborts BEFORE it
    // clears activeId.
    //
    // Everything below writes SHARED ui -- the status line, the scroll pin --
    // so a superseded run must stop here rather than paint its ending over a
    // live stream. Rows were never at risk: resyncMessages re-checks s.stream
    // after its own await. The status line was.
    if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
  }
  scrollMessages(ctx);

  const endReason = saved?.end_reason;
  // WHAT HAPPENED IS THE SERVER'S ANSWER, NOT OURS.
  //
  // `heylook_saved` is always the LAST event (spec §4), so `saved` present
  // means the run ENDED and `end_reason` says how -- whatever our fetch did.
  // `saved` absent means the transport died, and then `serverState` (the GET
  // above) is the only thing that knows whether a run is still going.
  //
  // This used to be a three-input boolean derived from client-side proxies
  // (`aborted`, `stream.userStopped`, `stream.abandonReason`), and every
  // lifecycle bug in v1.79.26-.29 was a symptom of that: each new abort path
  // had to be hand-classified, and the classification was silently wrong the
  // moment it drifted. Two independent reviews found bugs in it inside a
  // week. The proxies survive only where the server cannot answer.
  //
  // Order is failure-first: a run that failed and was then stopped is still a
  // failure, and "Stopped." used to paint over the red line in normal colour.
  const ended = Boolean(saved) || serverState === 'idle';
  if (endReason === 'error' || stream.inBandError) {
    // the in-band error status line stands; a partial (if any) is saved
  } else if (endReason === 'aborted' || (ended && stream.userStopped)) {
    // userStopped is only reachable via stopStream's 404-with-no-events
    // branch, where there is no server answer to have -- see stopStream.
    showStatus(ctx, content ? 'Stopped -- partial response saved.' : 'Stopped.');
  } else if (serverState === 'generating') {
    // The server says a run is still going and it is not ours any more.
    showStatus(ctx, abandonNote());
  } else if (aborted && !saved && serverState !== 'idle') {
    // No answer either way (`unknown`): we let go of a run whose end we never
    // saw. Say the reply may still be coming rather than claim it stopped --
    // the run detaches and commits, so the optimistic reading is the true one
    // far more often than not.
    showStatus(ctx, abandonNote());
  } else if (!content && thinking && !stream.baseContent) {
    // The run produced reasoning and no answer text. Say so, because the
    // bubble itself has nothing in it and the token count alone reads as a
    // successful reply that happens to be blank. An always-reasoning model
    // that runs out of budget mid-thought lands here, and the remedy is a
    // setting the reader can change, so name it. (Ordered AFTER every
    // abnormal-ending branch above: a stopped or failed run is not this.)
    //
    // `baseContent` is load-bearing: `content` is THIS run's delta, so a
    // continuation that added only reasoning to a message already full of
    // text would otherwise be told there is no answer text, about a message
    // that visibly has one.
    showStatus(ctx, `Reasoning used the whole ${usage?.output_tokens ?? ''} token `
      + `budget, so there is no answer text. Raise Max tokens and send again.`, true);
  } else if (usage || saved) {
    // A clean finish: the numbers are on the message's own stats line now
    // (plan W5), so the status line only clears what the run put there.
    showStatus(ctx, '');
    if (s.voice?.autoSpeak && s.ttsModels?.length) {
      const lastAssistant = [...s.messages].reverse().find((m) => m.role === 'assistant' && m.content);
      if (lastAssistant) speakChatMessage(ctx, lastAssistant);
    }
  }

  // A stream that ended WITHOUT its heylook_saved is not success (spec §4:
  // that event is always last) -- the transport died. Two different things
  // that used to look identical: the server FINISHED and its commit raced
  // our resync, or the server is STILL GENERATING, because a run now
  // outlives the response that started it. Only the first has anything to
  // recover; announcing "recovered" during the second states that a partial
  // answer is the whole one. resyncMessages reports which it is.
  // A new stream supersedes the remaining retries -- its own saga end
  // re-adopts everything anyway.
  if (!saved && !aborted && serverState !== 'generating' && (content || thinking) && !stream.inBandError) {
    showStatus(ctx, 'The stream ended without a save confirmation — recovering…', true);
    const retry = (delay, attemptsLeft) => setTimeout(async () => {
      if (!ctx.alive || s.activeId !== stream.targetConvId || s.stream) return;
      const state = await resyncMessages(ctx, stream.targetConvId);
      if (!ctx.alive || s.activeId !== stream.targetConvId) return;
      // Still working: nothing to recover, and no backoff could outlast it.
      // setRemoteGenerating has already put the honest line on screen and
      // turned the button into Stop.
      if (state === 'generating') return;
      // 'unknown' is NOT a recovery: the fetch never reached the server, so
      // keep retrying and never fall through to the success line below.
      if (state === 'unknown') {
        if (attemptsLeft > 0) retry(delay * 2.5, attemptsLeft - 1);
        return;
      }
      if (attemptsLeft > 0) {
        retry(delay * 2.5, attemptsLeft - 1);
      } else if (s.statusEl.textContent.includes('recovering')) {
        showStatus(ctx, 'Recovered what the server saved.');
      }
    }, delay);
    retry(1000, 2);
  }
}

// NOTE: this is safe from the superseded-stream problem finishGenerate guards
// against (see there) only because nothing here AWAITS between releaseStream
// and the writes below -- s.stream is still null, so no newer run can exist.
// Adding an await above the renderMessages/showStatus calls reintroduces it,
// and would need the same `|| s.stream` bail.
function handleStreamError(ctx, stream, err) {
  const s = ctx.state;
  releaseStream(ctx, stream);
  if (!ctx.alive || s.activeId !== stream.targetConvId) return;
  // s.stream is null now, so this reconcile drops the streaming node -- the
  // renderer owns list structure, the same rule as finishGenerate.
  renderMessages(ctx);
  showStatus(ctx, `Generation failed: ${err.message}`, true);
  // A transport death mid-generation: the server's disconnect path may
  // still have persisted a partial -- adopt whatever it saved (also
  // restores a tail hidden by a regenerate/continue mirror).
  resyncMessages(ctx, stream.targetConvId);
}
