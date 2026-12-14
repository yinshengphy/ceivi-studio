import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createHistory } from '../../../store/history';
import { resetStoreInternals, useEditorStore } from '../../../store/useEditorStore';
import { createDefaultRecipe } from '../../../types/recipe';
import { BeautyTab } from '../BeautyTab';

describe('BeautyTab — 面部 / 美体 switcher, personalized 自然美颜 & BodySculpt-Pro controls', () => {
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
      activeTab: 'beauty',
      history: createHistory(createDefaultRecipe(), '原图'),
      activePhoto: {
        id: 'photo_beauty_ui_test',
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

  it('switches cleanly between 面部 (no 颧骨 chip) and 美体 (智能美体/瘦臂/瘦腰/天鹅颈/长腿) with independent clear & history', () => {
    act(() => {
      root.render(React.createElement(BeautyTab));
    });

    // Face mode by default: must NOT expose standalone 颧骨 button
    expect(container.querySelector('[data-testid="beauty-sub-face"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="beauty-sub-body"]')).not.toBeNull();
    expect(container.textContent).toContain('自然美颜');
    expect(container.textContent).toContain('瘦脸');
    expect(container.textContent).not.toContain('颧骨');

    // Switch to 美体 mode
    act(() => {
      (container.querySelector('[data-testid="beauty-sub-body"]') as HTMLButtonElement).click();
    });
    expect(container.textContent).toContain('无美体');
    expect(container.textContent).toContain('智能美体');
    expect(container.textContent).toContain('瘦臂');
    expect(container.textContent).toContain('瘦腰');
    expect(container.textContent).toContain('天鹅颈');
    expect(container.textContent).toContain('长腿');

    // Tap 智能美体 chip -> applies default autoShape=60 and records History step
    const buttons = Array.from(container.querySelectorAll('button'));
    const autoBodyBtn = buttons.find((b) => b.textContent?.includes('智能美体'));
    expect(autoBodyBtn).toBeDefined();
    act(() => {
      autoBodyBtn!.click();
    });
    expect(useEditorStore.getState().history.present.bodyBg.body.autoShape).toBe(60);
    expect(container.querySelector('[data-testid="beauty-sub-dot-body"]')).not.toBeNull();

    // Tap 无美体 -> resets all body sculpt fields cleanly
    const clearBodyBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('无美体')
    );
    expect(clearBodyBtn).toBeDefined();
    act(() => {
      clearBodyBtn!.click();
    });
    expect(useEditorStore.getState().history.present.bodyBg.body.autoShape).toBe(0);
    expect(container.querySelector('[data-testid="beauty-sub-dot-body"]')).toBeNull();
  });

  it('syncs AI-linked 瘦脸 value directly onto the slider (instead of 0) and allows reducing cleanly to 0', () => {
    const recipe = createDefaultRecipe();
    recipe.beautyAuto = { amount: 60, touched: [] };
    recipe.portrait.global.liquify.autoSlim = 60;
    useEditorStore.setState({
      history: createHistory(recipe, '自然美颜'),
      activePhoto: {
        ...useEditorStore.getState().activePhoto!,
        aiAssets: {
          status: 'ready',
          faces: [
            {
              id: 'face_1',
              label: '人脸 1',
              role: 'female_adult',
              bbox: [0.3, 0.2, 0.3, 0.3],
              landmarks: [],
              keyPoints: {},
            },
          ],
          pose: null,
          masks: {},
          sculptFlow: {
            faces: [
              {
                faceId: 'face_1',
                cropBox: [0.2, 0.1, 0.5, 0.5],
                gridSize: 48,
                maxShifts: [0.07, 0.04, 0.025],
                flowsI8B64: '',
                childProb: 0.01,
                elderProb: 0.0,
                isChild: false,
                femaleProb: 0.99,
                faceShape: 'round',
                yawAbs: 0.05,
                autoWeights: { slimFace: 0.4, cheekbone: 0.15, bigEyes: 0.2 },
              },
            ],
            body: null,
            bgRevealMaskUrl: null,
          },
        },
      },
    });

    act(() => {
      root.render(React.createElement(BeautyTab));
    });

    // Click 瘦脸 chip
    const slimBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('瘦脸')
    );
    expect(slimBtn).toBeDefined();
    act(() => {
      slimBtn!.click();
    });

    // Slider displays actual synced AI value: 60 * 0.40 = 24 (NOT 0!)
    const sliderRole = container.querySelector('[data-testid="beauty-slider"] [role="slider"]') as HTMLDivElement | null;
    expect(sliderRole).not.toBeNull();
    expect(sliderRole!.getAttribute('aria-valuenow')).toBe('24');
    expect(container.querySelector('[data-testid="beauty-auto-link-hint"]')?.textContent).toContain('AI 按脸型智能设定');

    // Dragging/reducing 瘦脸 to 0 via Home key marks liquify.slimFace as touched & updates slider cleanly to 0
    act(() => {
      sliderRole!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
    });
    expect(useEditorStore.getState().history.present.portrait.global.liquify.slimFace).toBe(0);
    expect(useEditorStore.getState().history.present.beautyAuto?.touched).toContain('liquify.slimFace');
    expect(sliderRole!.getAttribute('aria-valuenow')).toBe('0');
  });
});
