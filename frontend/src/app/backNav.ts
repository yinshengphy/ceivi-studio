/**
 * Back navigation policy (hardware back / browser back / Capacitor backButton):
 *   close the top sheet → exit the current tool → go home → let the platform exit.
 */

export type EditorTab = 'presets' | 'beauty' | 'adjust' | 'background';
export type BackgroundSubTab = 'bokeh' | 'erase' | 'replace';
export const DEFAULT_TAB: EditorTab = 'presets';

export type AppRoute = 'home' | 'project' | 'editor' | 'settings';

export type SheetId =
  | 'export'
  | 'pro'
  | 'photoActions'
  | 'createProject'
  | 'projectActions'
  | 'taskActions';

export interface BackState {
  route: AppRoute;
  /** Sheet stack, top is last. */
  sheets: SheetId[];
  activeTab: EditorTab;
}

export type BackAction = 'closeSheet' | 'exitTool' | 'goHome' | 'exit';

export function resolveBack(s: BackState): BackAction {
  if (s.sheets.length > 0) return 'closeSheet';
  if (s.route === 'editor') {
    return s.activeTab !== DEFAULT_TAB ? 'exitTool' : 'goHome';
  }
  if (s.route === 'project' || s.route === 'settings') {
    return 'goHome';
  }
  return 'exit';
}

/** True when a system back press should leave the app (nothing left to close). */
export function isAtRoot(s: BackState): boolean {
  return resolveBack(s) === 'exit';
}
