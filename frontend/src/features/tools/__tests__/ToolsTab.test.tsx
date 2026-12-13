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

describe('Unified 4-tab layout & ToolsTab (背景 / 裁剪 / 消除)', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    useEditorStore.setState({
      route: 'editor',
      activeTab: 'tools',
      toolsSubTab: 'background',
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
        mattingStatus: 'ready',
      },
    });
  });

  afterEach(() => {
    act(() => {
      root.unmount();
    });
    container.remove();
  });

  it('renders exactly 4 bottom tabs (预设 / 美颜 / 调整 / 工具) with active dot support', () => {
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
    expect(tabs.map((el) => el.textContent)).toEqual(['预设', '美颜', '调整', '工具']);
    expect(container.querySelector('[data-testid="tab-dot-tools"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tab-background"]')).toBeNull();
    expect(container.querySelector('[data-testid="tab-crop"]')).toBeNull();
    expect(container.querySelector('[data-testid="tab-erase"]')).toBeNull();
  });

  it('switches seamlessly between 背景, 裁剪, and 消除 inside ToolsTab and renders per-tool dots', () => {
    const onInpaint = vi.fn().mockResolvedValue(undefined);
    act(() => {
      root.render(
        React.createElement(ToolsTab, {
          onTriggerInpaint: onInpaint,
          subDots: { background: false, crop: true, erase: true },
        })
      );
    });

    expect(container.querySelector('[data-testid="background-tab"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-background"]')).toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-crop"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="tools-sub-dot-erase"]')).not.toBeNull();

    const cropBtn = container.querySelector('[data-testid="tools-sub-crop"]') as HTMLButtonElement;
    act(() => {
      cropBtn.click();
    });
    expect(useEditorStore.getState().toolsSubTab).toBe('crop');
    expect(container.querySelector('[data-testid="crop-tab"]')).not.toBeNull();

    const eraseBtn = container.querySelector('[data-testid="tools-sub-erase"]') as HTMLButtonElement;
    act(() => {
      eraseBtn.click();
    });
    expect(useEditorStore.getState().toolsSubTab).toBe('erase');
    expect(container.querySelector('[data-testid="erase-tab"]')).not.toBeNull();
  });
});
