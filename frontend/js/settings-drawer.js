// Compatibility facade over core/drawer.js so existing pages (and standalone
// /loom before Phase 2 folds it into applets/) keep their exact import contract.

import { createEl } from './utils.js';
import {
  mountDrawer,
  registerSettings,
  openSettings,
  closeSettings,
  requestRebuild,
  setActiveApplet,
} from '../core/drawer.js';

export function mountSettingsDrawer(navDesktop, navPhone) {
  let trigger = null;
  if (navDesktop) {
    const gearBtn = createEl('button', {
      type: 'button',
      class: 'nav-item drawer-gear',
      title: 'Settings',
      'aria-label': 'Open settings',
    }, ['⚙ Settings']);
    gearBtn.addEventListener('click', () => openSettings(gearBtn));
    navDesktop.append(gearBtn);
    trigger = gearBtn;
  }
  if (navPhone) {
    const phoneGearBtn = createEl('button', {
      type: 'button',
      class: 'nav-item drawer-gear drawer-gear-phone',
      title: 'Settings',
      'aria-label': 'Open settings',
    }, ['⚙']);
    phoneGearBtn.addEventListener('click', () => openSettings(phoneGearBtn));
    navPhone.append(phoneGearBtn);
    trigger = trigger ?? phoneGearBtn;
  }
  mountDrawer({ triggerBtn: trigger });
}

export {
  registerSettings,
  openSettings,
  closeSettings,
  requestRebuild,
  setActiveApplet,
};
