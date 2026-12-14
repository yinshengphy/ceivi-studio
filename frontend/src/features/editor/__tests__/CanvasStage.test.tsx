import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createHistory } from '../../../store/history';
import { resetStoreInternals, useEditorStore } from '../../../store/useEditorStore';
import { createDefaultRecipe } from '../../../types/recipe';

const mockEngine = {
  loadImage: vi.fn(async () => ({ width: 1000, height: 1500 })),
  loadOriginalImage: vi.fn(async () => {}),
  setAiAssets: vi.fn(async () => {}),
  scheduleRender: vi.fn(),
  renderNow: vi.fn(),
  waitForPendingAssets: vi.fn(async () => {}),
  dispose: vi.fn(),
};

vi.mock('../../../engine/CeiviEngine', () => ({
  CeiviEngine: vi.fn(() => mockEngine),
}));

import { CanvasStage } from '../CanvasStage';

describe('CanvasStage — PASS 0 clarity step banner & true original comparison', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    resetStoreInternals();
    vi.clearAllMocks();
    if (typeof ResizeObserver === 'undefined') {
      (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class {
        observe() {}
        disconnect() {}
      };
    }
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);

    useEditorStore.setState({
      route: 'editor',
      activeTab: 'presets',
      history: createHistory(createDefaultRecipe(), '原图'),
      activePhoto: {
        id: 'photo_canvas_test',
        name: 'portrait.jpg',
        width: 1000,
        height: 1500,
        proxyWidth: 1000,
        proxyHeight: 1500,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:orig-proxy',
        thumbUrl: 'blob:thumb',
        createdAt: 1000,
        updatedAt: 1000,
        stats: null,
        aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
        mattingStatus: 'idle',
        clarityStatus: 'loading',
        clarityEnabled: false,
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

  it('displays the top step banner during background PASS 0 AI 超清 (clarityStatus === loading)', async () => {
    act(() => {
      root.render(React.createElement(CanvasStage, { eraseOverlayRef: null }));
    });
    await act(async () => {
      await Promise.resolve();
    });

    const pill = container.querySelector('[data-testid="clarity-loading-pill"]');
    expect(pill).not.toBeNull();
    expect(pill!.textContent).toContain('正在提升画质清晰度');
    expect(container.querySelector('[data-testid="canvas-loading-overlay"]')).not.toBeNull();
  });

  it('loads pre-clarity originalTex while preserving masks, supports click-to-toggle compare, and hides erase overlay', async () => {
    act(() => {
      root.render(React.createElement(CanvasStage, { eraseOverlayRef: null }));
    });
    await act(async () => {
      await Promise.resolve();
    });

    // Simulate PASS 0 AI 超清 completing on the SAME photo -> switches proxyUrl while keeping clarityOriginalProxyUrl
    act(() => {
      useEditorStore.setState((s) => ({
        activeTab: 'background',
        backgroundSubTab: 'erase',
        activePhoto: s.activePhoto
          ? {
              ...s.activePhoto,
              proxyUrl: 'blob:clarity-2x',
              clarityStatus: 'applied',
              clarityEnabled: true,
              clarityProxyUrl: 'blob:clarity-2x',
              clarityOriginalProxyUrl: 'blob:orig-proxy',
            }
          : null,
      }));
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(mockEngine.loadImage).toHaveBeenLastCalledWith('blob:clarity-2x', { preserveMasks: true });
    expect(mockEngine.loadOriginalImage).toHaveBeenLastCalledWith('blob:orig-proxy');

    // Click compare button quickly (<260ms) -> locks true original comparison & schedules bypassEdits: true
    const btn = container.querySelector('[data-testid="compare-original-btn"]') as HTMLButtonElement | null;
    expect(btn).not.toBeNull();
    // jsdom PointerEvent polyfill-safe pointer capture stub
    btn!.setPointerCapture = vi.fn();
    btn!.hasPointerCapture = vi.fn(() => true);
    btn!.releasePointerCapture = vi.fn();

    act(() => {
      btn!.dispatchEvent(new Event('pointerdown', { bubbles: true }));
      btn!.dispatchEvent(new Event('pointerup', { bubbles: true }));
    });

    expect(useEditorStore.getState().comparingOriginal).toBe(true);
    expect(container.querySelector('[data-testid="comparing-original-badge"]')?.textContent).toContain('原图对比');
    const lastRenderCall = mockEngine.scheduleRender.mock.calls.at(-1);
    expect(lastRenderCall?.[1]).toMatchObject({ bypassEdits: true });

    // Clicking the compare button again exits locked compare cleanly
    act(() => {
      btn!.dispatchEvent(new Event('pointerdown', { bubbles: true }));
      btn!.dispatchEvent(new Event('pointerup', { bubbles: true }));
    });
    expect(useEditorStore.getState().comparingOriginal).toBe(false);
    const afterExitCall = mockEngine.scheduleRender.mock.calls.at(-1);
    expect(afterExitCall?.[1]).toMatchObject({ bypassEdits: false });
  });
});
