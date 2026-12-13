import { describe, expect, it } from 'vitest';
import { DEFAULT_TAB, isAtRoot, resolveBack, type BackState } from '../backNav';

describe('app/backNav — multi-step mobile back stack', () => {
  it('unwinds sheet → sub-tool → active tool → home → platform exit in strict order', () => {
    const states: Array<[BackState, ReturnType<typeof resolveBack>, boolean]> = [
      [{ route: 'editor', sheets: ['pro', 'export'], activeTab: 'adjust' }, 'closeSheet', false],
      [{ route: 'editor', sheets: ['pro'], activeTab: 'adjust' }, 'closeSheet', false],
      [{ route: 'editor', sheets: [], activeTab: 'tools', toolsSubTab: 'crop' }, 'exitSubTool', false],
      [{ route: 'editor', sheets: [], activeTab: 'tools', toolsSubTab: null }, 'exitTool', false],
      [{ route: 'editor', sheets: [], activeTab: 'adjust' }, 'exitTool', false],
      [{ route: 'editor', sheets: [], activeTab: DEFAULT_TAB }, 'goHome', false],
      [{ route: 'home', sheets: ['photoActions'], activeTab: DEFAULT_TAB }, 'closeSheet', false],
      [{ route: 'home', sheets: ['createProject'], activeTab: DEFAULT_TAB }, 'closeSheet', false],
      [{ route: 'project', sheets: ['taskActions'], activeTab: DEFAULT_TAB }, 'closeSheet', false],
      [{ route: 'project', sheets: [], activeTab: DEFAULT_TAB }, 'goHome', false],
      [{ route: 'settings', sheets: [], activeTab: DEFAULT_TAB }, 'goHome', false],
      [{ route: 'home', sheets: [], activeTab: DEFAULT_TAB }, 'exit', true],
    ];

    for (const [state, expectedAction, expectedRoot] of states) {
      expect(resolveBack(state)).toBe(expectedAction);
      expect(isAtRoot(state)).toBe(expectedRoot);
    }
  });
});
