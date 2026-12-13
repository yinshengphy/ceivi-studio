/**
 * @vitest-environment jsdom
 */
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createHistory } from '../../../store/history';
import { useEditorStore } from '../../../store/useEditorStore';
import { createDefaultRecipe } from '../../../types/recipe';
import { TabBar } from '../../../ui/TabBar';
import { ToolsTab } from '../ToolsTab';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

describe('Redesigned 4-tab layout & zero-nesting ToolsTab (裁剪 / 消除 / 背景)', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    useEditorStore.setState({
      route: 'editor',
      activeTab: 'tools',
      toolsSubTab: null,
      history: createHistory(createDefaultRecipe(), '原图'),
      aiTaskLoading: null,
      activePhoto: {
        id: 'photo_tools_test',
        name: 'test.jpg',
        width: 1200,
        height: 1600,
        proxyWidth: 1200,
        proxyHeight: 1600,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:proxy',
        thumbUrl: '',
        createdAt: 1000,
        updatedAt: 1000,
        stats: null,
        aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
        mattingStatus: 'idle',
      },
    });
  });

  afterEach(() => {
    act(() => {
      root.unmount();
    });
    container.remove();
  });

  it('renders exactly 4 bottom tabs (精修 / 美颜 / 调色 / 工具) with active dot support', () => {
    const onSelect = vi.fn();
    act(() => {
      root.render(
        React.createElement(TabBar, {
          activeTab: 'tools',
          onSelect,
          activeDots: { tools: true },
        })
      );
    });

    const tabs = Array.from(container.querySelectorAll('[role="tab"]'));
    expect(tabs.map((el) => el.textContent)).toEqual(['精修', '美颜', '调色', '工具']);
    expect(container.querySelector('[data-testid="tab-dot-tools"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tab-background"]')).toBeNull();
    expect(container.querySelector('[data-testid="tab-crop"]')).toBeNull();
    expect(container.querySelector('[data-testid="tab-erase"]')).toBeNull();
  });

  it('opens on zero-nesting 3-card launcher and enters 裁剪 / 消除 / 背景 strictly on demand', () => {
    const onInpaint = vi.fn().mockResolvedValue(undefined);
    act(() => {
      root.render(
        React.createElement(ToolsTab, {
          onTriggerInpaint: onInpaint,
          subDots: { background: false, crop: true, erase: true },
        })
      );
    });

    // Launcher mode: shows 3 cards with active dots, NO sub-tool mounted yet
    expect(container.querySelector('[data-testid="tools-launcher"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="background-tab"]')).toBeNull();
    expect(container.querySelector('[data-testid="crop-tab"]')).toBeNull();
    expect(container.querySelector('[data-testid="erase-tab"]')).toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-background"]')).toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-crop"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-erase"]')).not.toBeNull();

    // Tap 裁剪 -> mounts ONLY CropTab (launcher disappears, zero double-tab nesting)
    const cropBtn = container.querySelector('[data-testid="tools-sub-crop"]') as HTMLButtonElement;
    act(() => {
      cropBtn.click();
    });
    expect(useEditorStore.getState().toolsSubTab).toBe('crop');
    expect(container.querySelector('[data-testid="crop-tab"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tools-launcher"]')).toBeNull();

    // Return to launcher -> tap 消除
    act(() => {
      useEditorStore.getState().setToolsSubTab(null);
    });
    expect(container.querySelector('[data-testid="tools-launcher"]')).not.toBeNull();
    const eraseBtn = container.querySelector('[data-testid="tools-sub-erase"]') as HTMLButtonElement;
    act(() => {
      eraseBtn.click();
    });
    expect(useEditorStore.getState().toolsSubTab).toBe('erase');
    expect(container.querySelector('[data-testid="erase-tab"]')).not.toBeNull();
  });
});
