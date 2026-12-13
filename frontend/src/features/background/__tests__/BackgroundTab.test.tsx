import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { aiClient } from '../../../api/aiClient';
import { createHistory } from '../../../store/history';
import { resetStoreInternals, useEditorStore } from '../../../store/useEditorStore';
import { createDefaultRecipe } from '../../../types/recipe';
import { TabBar } from '../../../ui/TabBar';
import { HistoryPanel } from '../../editor/HistoryPanel';
import { BackgroundTab } from '../BackgroundTab';

describe('4-tab TabBar, redesigned BackgroundTab (虚化/消除/换底) & HistoryPanel snapshots', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    resetStoreInternals();
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);

    useEditorStore.setState({
      route: 'editor',
      activeTab: 'background',
      backgroundSubTab: 'bokeh',
      historyPanelOpen: false,
      history: createHistory(createDefaultRecipe(), '原图'),
      activePhoto: {
        id: 'photo_bg_ui_test',
        name: 'portrait.jpg',
        width: 1000,
        height: 1500,
        proxyWidth: 1000,
        proxyHeight: 1500,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:proxy',
        thumbUrl: 'blob:thumb',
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
    vi.restoreAllMocks();
  });

  it('renders exactly 4 direct bottom tabs (精修 / 美颜 / 调色 / 背景) with zero 工具 or 裁剪', () => {
    const onSelect = vi.fn();
    act(() => {
      root.render(React.createElement(TabBar, { activeTab: 'presets', onSelect }));
    });
    const tabs = Array.from(container.querySelectorAll('[role="tab"]'));
    expect(tabs.map((t) => t.textContent?.trim())).toEqual(['精修', '美颜', '调色', '背景']);
    expect(container.querySelector('[data-testid="tab-tools"]')).toBeNull();
    expect(container.textContent).not.toContain('裁剪');
    expect(container.textContent).not.toContain('工具');
  });

  it('switches cleanly between 虚化 / 消除 / 换底, hides matting on 消除, and shows 边缘柔化 only when non-original backdrop is active', () => {
    const mattingSpy = vi.spyOn(aiClient, 'runMatting').mockResolvedValue({
      photoHash: 'h_bg',
      alphaMatteUrl: '/api/cache/h_bg/alpha.png',
      decontaminatedFgUrl: '/api/cache/h_bg/fg.jpg',
      timingMs: 12,
    });
    const onTriggerInpaint = vi.fn().mockResolvedValue(undefined);

    act(() => {
      root.render(React.createElement(BackgroundTab, { onTriggerInpaint }));
    });

    // Default sub-mode is 虚化, no matting triggered yet
    expect(container.querySelector('[data-testid="bg-panel-bokeh"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="bg-bokeh-slider"]')).not.toBeNull();
    expect(mattingSpy).not.toHaveBeenCalled();

    // Switch to 消除 -> renders EraseTab, never triggers matting
    act(() => {
      (container.querySelector('[data-testid="bg-sub-erase"]') as HTMLButtonElement).click();
    });
    expect(useEditorStore.getState().backgroundSubTab).toBe('erase');
    expect(container.querySelector('[data-testid="erase-tab"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="erase-inpaint-btn"]')).not.toBeNull();
    expect(mattingSpy).not.toHaveBeenCalled();

    // Switch to 换底 -> unified strip with 原图 + 自定义 + solid + gradient, no 边缘柔化 while on 原图
    act(() => {
      (container.querySelector('[data-testid="bg-sub-replace"]') as HTMLButtonElement).click();
    });
    expect(container.querySelector('[data-testid="bg-panel-replace"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="bg-replace-original"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="bg-custom-pick-btn"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="bg-solid-证件蓝"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="bg-feather-slider"]')).toBeNull();

    // Picking 证件蓝 activates solid mode and reveals 边缘柔化 slider
    act(() => {
      (container.querySelector('[data-testid="bg-solid-证件蓝"]') as HTMLButtonElement).click();
    });
    expect(useEditorStore.getState().history.present.bodyBg.background.mode).toBe('solid');
    expect(container.querySelector('[data-testid="bg-feather-slider"]')).not.toBeNull();
  });

  it('supports saving protected snapshots and filtering 全部 / 快照 in HistoryPanel', () => {
    const store = useEditorStore.getState();
    store.selectPreset('portrait-cream');
    store.setColorField('exposure', 0.35, true);

    act(() => {
      root.render(React.createElement(HistoryPanel));
    });

    // Save current step as snapshot
    const saveBtn = container.querySelector('[data-testid="history-save-snapshot-btn"]') as HTMLButtonElement;
    expect(saveBtn).not.toBeNull();
    expect(saveBtn.textContent).toContain('存为快照');

    act(() => {
      saveBtn.click();
    });
    expect(useEditorStore.getState().history.presentMeta?.pinned).toBe(true);
    expect(saveBtn.textContent).toContain('已存快照');

    // Switch filter to 快照 -> shows only Step 0 (原图) and pinned snapshot
    act(() => {
      (container.querySelector('[data-testid="history-filter-snapshots"]') as HTMLButtonElement).click();
    });
    const rows = container.querySelectorAll('[data-testid^="history-step-"]');
    expect(rows.length).toBe(2); // step 0 原图 + step 2 pinned snapshot
    expect(container.querySelector('[data-testid="history-step-0"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="history-step-2"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="history-step-1"]')).toBeNull();
  });
});
