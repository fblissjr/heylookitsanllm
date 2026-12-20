// Shared document + model settings orchestrator for Chat and Loom.
//
// Strict boundary (orchestration only):
//   Owns createSettingsBag, createCarriedBar + carrySamplerParamsForNewDoc,
//   reconcile(model) + droppedNote, createPresetBar wiring, drawer registration
//   via drawerModelProps(), and setSettingsBadge().
//   Persistence (Chat PUT /v1/conversations/{id} + keepalive hide flush vs
//   Loom opt-in SQLite weave save) and wire compilation (Chat /generate vs
//   Loom sanitizeParamsForModel) stay strictly inside each applet's adapter.

import {
  createSettingsBag,
  carrySamplerParamsForNewDoc,
  createCarriedBar,
  droppedNote,
  rowModel,
} from '../../js/settings.js';
import { createPresetBar } from '../../js/preset-bar.js';
import { drawerModelProps } from './model-picker.js';

export function createDocumentSettings(ctx, adapter = {}) {
  const {
    noun = 'document',
    docId = () => null,
    getModelRow = () => null,
    getAdminRow = () => null,
    getPrompt = () => '',
    setPrompt = () => {},
    getStack = null,
    setStack = null,
    getApplied = null,
    setApplied = null,
    getMedia = null,
    setMedia = null,
    onStatus = () => {},
    onIndicator = null,
    onDrawerRebuild = () => ctx.shell?.requestDrawerRebuild?.({ force: true }),
    onBagChange = null,
    drawerConfig = null,
    clearCarriedOnBagChange = true,
  } = adapter;

  const readStack = getStack ?? getApplied ?? (() => []);
  const writeStack = setStack ?? setApplied ?? (() => {});

  const bag = createSettingsBag();
  const carriedBar = createCarriedBar();
  let presetBar = null;

  const currentWireModel = () => {
    const row = getModelRow();
    return row ? rowModel(row) : null;
  };

  const countActiveSettings = () => (
    Object.keys(bag.snapshot()).length
    + (readStack() || []).length
    + (String(getPrompt() || '').trim() ? 1 : 0)
    + (getMedia ? (getMedia() || []).length : 0)
  );

  const syncBadge = ({ info = null, title = '' } = {}) => {
    const count = countActiveSettings();
    const active = Boolean(info || count > 0);
    const label = title
      || (info?.name ? `Settings — active preset: ${info.name}` : '')
      || (count > 0 ? `${count} active setting${count === 1 ? '' : 's'}` : '');
    ctx.shell?.setSettingsBadge?.(active, label);
    return active;
  };

  const clearCarried = () => carriedBar.clear();

  bag.onChange(() => {
    if (clearCarriedOnBagChange) clearCarried();
    onBagChange?.(bag);
  });

  presetBar = createPresetBar(ctx, {
    noun,
    bag,
    docId,
    model: currentWireModel,
    getPrompt,
    setPrompt,
    getStack: readStack,
    setStack: writeStack,
    ...(getMedia ? { getMedia } : {}),
    ...(setMedia ? { setMedia } : {}),
    onStatus,
    onIndicator: (info) => {
      syncBadge({ info });
      onIndicator?.(info);
    },
  });

  const reconcile = (modelOverride = undefined, { silent = false } = {}) => {
    const model = modelOverride !== undefined ? modelOverride : currentWireModel();
    const dropped = bag.reconcile(model);
    const note = droppedNote(dropped);
    if (note && !silent) onStatus(note);
    return { dropped, note };
  };

  // Non-silent bag.apply on Reset so debounced writers (e.g. Chat's paramsBinder)
  // observe the change and flush the reverted preset base.
  const showCarriedBar = (carried, basePresetParams = {}, { onAfterReset = null } = {}) => {
    if (carried?.carriedKeys?.length > 0) {
      carriedBar.show(`Carried: ${carried.summary}`, () => {
        bag.apply(basePresetParams);
        onAfterReset?.(basePresetParams);
        onDrawerRebuild?.();
      });
    } else {
      clearCarried();
    }
  };

  // Preserve the v2.0.546 carry contract: carry reconciled sampler overrides
  // only (never unsaved ad-hoc prompts or media), show the 1-tap Reset bar
  // whenever carried keys differ from the preset base, and clear on edit/send.
  const carryForNewDoc = ({
    basePresetParams = {},
    model = undefined,
    apply = true,
    showBar = true,
    onAfterReset = null,
  } = {}) => {
    const wireModel = model !== undefined ? model : currentWireModel();
    const carried = carrySamplerParamsForNewDoc(bag, wireModel, basePresetParams);
    if (apply) {
      bag.apply(carried.params, { silent: true });
    }
    if (showBar) {
      showCarriedBar(carried, basePresetParams, { onAfterReset });
    }
    return carried;
  };

  const clearNoDocument = () => {
    bag.hydrate(null);
    clearCarried();
    presetBar?.syncIndicator?.();
    syncBadge({ info: null });
  };

  let unregisterDrawer = null;
  if (drawerConfig && ctx.shell?.registerDrawer) {
    const props = drawerModelProps(getModelRow, { getAdminRow });
    const callerOnOpen = drawerConfig.onOpen;
    unregisterDrawer = ctx.shell.registerDrawer({
      bag,
      samplers: 'enabled',
      presets: () => presetBar.getPresets?.() ?? [],
      onApplyPreset: (p) => presetBar.applyQuickPreset?.(p),
      ...props,
      ...drawerConfig,
      onOpen: callerOnOpen
        ? () => { presetBar.onDrawerOpen?.(); callerOnOpen(); }
        : presetBar.onDrawerOpen,
    });
    ctx.onTeardown?.(() => unregisterDrawer?.());
  }

  return {
    bag,
    presetBar,
    carriedBar,
    reconcile,
    carryForNewDoc,
    showCarriedBar,
    clearCarried,
    clearNoDocument,
    syncBadge,
    drawerProps: () => drawerModelProps(getModelRow, { getAdminRow }),
  };
}
