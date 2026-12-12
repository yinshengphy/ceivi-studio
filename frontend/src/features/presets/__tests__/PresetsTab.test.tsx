import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { PresetsTab } from '../PresetsTab';
import { useEditorStore } from '../../../store/useEditorStore';
import { createDefaultRecipe, type PresetItem } from '../../../types/recipe';
import { createHistory } from '../../../store/history';

const makeAiPreset = (id: string, name: string, badge: string): PresetItem => ({
  id,
  name,
  subtitle: `${name}专属调色`,
  category: 'portrait',
  scope: 'all',
  tags: ['AI定制'],
  badge,
  recommendReason: `${name}推荐理由`,
  previewGradient: 'linear-gradient(135deg, #222 0%, #444 100%)',
  color: { exposure: 0.15 },
  adaptive: { exposure: 0, wb: 0, tone: 0 },
  isDynamicAi: true,
});

describe('PresetsTab minimalist AI-only layout', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);

    useEditorStore.setState({
      route: 'editor',
      history: createHistory(createDefaultRecipe(), '原图'),
      aiTaskLoading: null,
      activePhoto: {
        id: 'photo_preset_ui_test',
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
        deepRetouchApplied: false,
        presetRecStatus: 'ready',
        sceneSummary: '自然光人像',
        aiRecommendedPresets: [
          makeAiPreset('ai-rec-s0', 'AI 通透', '最佳'),
          makeAiPreset('ai-rec-s1', 'AI 富士负片', 'AI'),
          makeAiPreset('ai-rec-s2', 'AI 柯达暖调', 'AI'),
        ],
        recommendedBuiltinIds: [{ id: 'film-portra400', score: 0.9, reason: 'legacy' }],
      },
    });
  });

  afterEach(() => {
    act(() => {
      root.unmount();
    });
    container.remove();
  });

  it('renders only 原图 and AI custom presets with no category tabs or static style filters', () => {
    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    const html = container.innerHTML;

    expect(container.querySelector('[data-testid="preset-card-original"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s0"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s1"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s2"]')).not.toBeNull();

    // Category tabs (推荐 / 胶片 / 氛围 / 黑白) and static style complements are completely removed
    expect(container.querySelector('[data-testid^="preset-cat-"]')).toBeNull();
    expect(container.querySelector('[data-testid="preset-rec-divider"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-film-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-mood-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-bw-"]')).toBeNull();
    expect(html).not.toContain('胶片');
    expect(html).not.toContain('氛围');
    expect(html).not.toContain('黑白');
  });

  it('renders 5 shimmer skeletons while AI recommendations are loading', () => {
    useEditorStore.setState((s) => ({
      activePhoto: s.activePhoto
        ? { ...s.activePhoto, presetRecStatus: 'loading', aiRecommendedPresets: [] }
        : null,
    }));

    act(() => {
      root.render(React.createElement(PresetsTab));
    });

    expect(container.querySelectorAll('[data-testid="preset-ai-rec-skeleton"]').length).toBe(5);
    expect(container.querySelector('[data-testid^="preset-cat-"]')).toBeNull();
  });

  it('renders inline retry controls on error without falling back to removed static presets', () => {
    useEditorStore.setState((s) => ({
      activePhoto: s.activePhoto
        ? { ...s.activePhoto, presetRecStatus: 'error', aiRecommendedPresets: [] }
        : null,
    }));

    act(() => {
      root.render(React.createElement(PresetsTab));
    });

    expect(container.querySelector('[data-testid="preset-rec-retry-btn"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-ai-rec-retry-card"]')).not.toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-film-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-mood-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-bw-"]')).toBeNull();
  });
});
