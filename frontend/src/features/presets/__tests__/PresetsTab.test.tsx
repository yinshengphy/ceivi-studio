import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { PresetsTab } from '../PresetsTab';
import { AdjustTab } from '../../adjust/AdjustTab';
import { applyBeautyAuto } from '../../beauty/beautyModel';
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

describe('PresetsTab & AdjustTab consolidated UX layout', () => {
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
        presetRecStatus: 'ready',
        sceneSummary: '自然光人像',
        aiRecommendedPresets: [
          makeAiPreset('ai-rec-s0', 'AI 清透', '最佳'),
          makeAiPreset('ai-rec-s1', 'AI 富士负片', 'AI'),
          makeAiPreset('ai-rec-s2', 'AI 奶油胶片', 'AI'),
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

  it('renders 无预设 + AI custom presets, prominent AI 一键精修 CTA, and zero category tabs or static filters', () => {
    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    const html = container.innerHTML;
    const noneCard = container.querySelector('[data-testid="preset-card-original"]');

    expect(noneCard).not.toBeNull();
    expect(noneCard?.textContent).toContain('无预设');
    expect(noneCard?.textContent).not.toContain('原图');
    expect(container.querySelector('[data-testid="preset-ai-tone-btn"]')?.textContent).toContain('AI 一键精修');
    expect(container.querySelector('[data-testid="preset-status-line"]')?.textContent).toContain(
      '一键应用最佳 AI 调色 + 自然美颜'
    );
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s0"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s1"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="preset-card-ai-rec-s2"]')).not.toBeNull();

    // Category tabs (推荐 / 胶片 / 氛围 / 黑白) and static style complements are completely removed
    expect(container.querySelector('[data-testid^="preset-cat-"]')).toBeNull();
    expect(container.querySelector('[data-testid="preset-rec-divider"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-film-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-mood-"]')).toBeNull();
    expect(container.querySelector('[data-testid^="preset-card-bw-"]')).toBeNull();
    expect(html).not.toContain('氛围');
    expect(html).not.toContain('黑白');
  });

  it('shows accurate orthogonal status when beauty is preserved under 无预设', () => {
    const recipe = createDefaultRecipe();
    applyBeautyAuto(recipe, 60);
    useEditorStore.setState({
      history: createHistory(recipe, '无预设'),
    });

    act(() => {
      root.render(React.createElement(PresetsTab));
    });

    expect(container.querySelector('[data-testid="preset-status-line"]')?.textContent).toBe(
      '调色预设已关闭 · 已保留自然美颜 60%'
    );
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

  it('removes duplicate AI 一键调色 button from AdjustTab', () => {
    act(() => {
      root.render(React.createElement(AdjustTab));
    });

    expect(container.querySelector('[data-testid="adjust-tab"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="auto-color-btn"]')).toBeNull();
    expect(container.innerHTML).not.toContain('AI 一键调色');
  });

  it('shows 自动精修中… while pending and switches between 已一键精修 and AI 一键精修 dynamically', () => {
    useEditorStore.setState((s) => ({
      activePhoto: s.activePhoto
        ? { ...s.activePhoto, autoRetouchPending: true, presetRecStatus: 'loading', aiRecommendedPresets: [] }
        : null,
    }));

    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    expect(container.querySelector('[data-testid="preset-ai-tone-btn"]')?.textContent).toContain('自动精修中…');
    expect(container.querySelector('[data-testid="preset-status-line"]')?.textContent).toContain(
      '正在自动分析画面与人像'
    );

    // Once #1 best preset is active at 100% (no face), CTA shows 已一键精修
    const recipe = createDefaultRecipe();
    recipe.preset = { id: 'ai-rec-s0', name: 'AI 清透', intensity: 100, scope: 'all' };
    act(() => {
      useEditorStore.setState((s) => ({
        history: createHistory(recipe, 'AI 一键精修 · AI 清透'),
        activePhoto: s.activePhoto
          ? {
              ...s.activePhoto,
              autoRetouchPending: false,
              presetRecStatus: 'ready',
              aiRecommendedPresets: [
                makeAiPreset('ai-rec-s0', 'AI 清透', '最佳'),
                makeAiPreset('ai-rec-s1', 'AI 富士负片', 'AI'),
              ],
            }
          : null,
      }));
      root.render(React.createElement(PresetsTab));
    });
    const appliedBtn = container.querySelector('[data-testid="preset-ai-tone-btn"]');
    expect(appliedBtn?.getAttribute('data-applied')).toBe('true');
    expect(appliedBtn?.textContent).toContain('已一键精修');

    // Switching to another preset flips the CTA back to prominent AI 一键精修
    const recipeS1 = createDefaultRecipe();
    recipeS1.preset = { id: 'ai-rec-s1', name: 'AI 富士负片', intensity: 100, scope: 'all' };
    act(() => {
      useEditorStore.setState({ history: createHistory(recipeS1, 'AI 推荐 · AI 富士负片') });
      root.render(React.createElement(PresetsTab));
    });
    const unappliedBtn = container.querySelector('[data-testid="preset-ai-tone-btn"]');
    expect(unappliedBtn?.getAttribute('data-applied')).toBe('false');
    expect(unappliedBtn?.textContent).toContain('AI 一键精修');
  });

  it('hosts AI 超清 toggle in the 精修 Hero Bar when server supports clarityEnhance', () => {
    useEditorStore.setState({ serverFeatures: { clarityEnhance: false } });
    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    expect(container.querySelector('[data-testid="preset-clarity-btn"]')).toBeNull();

    useEditorStore.setState({ serverFeatures: { clarityEnhance: true } });
    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    const idleClarity = container.querySelector('[data-testid="preset-clarity-btn"]');
    expect(idleClarity).not.toBeNull();
    expect(idleClarity?.textContent).toContain('AI 超清');
    expect(idleClarity?.getAttribute('data-enabled')).toBe('false');

    useEditorStore.setState((s) => ({
      activePhoto: s.activePhoto
        ? { ...s.activePhoto, clarityEnabled: true, clarityScale: 2, clarityStatus: 'applied' }
        : null,
    }));
    act(() => {
      root.render(React.createElement(PresetsTab));
    });
    const activeClarity = container.querySelector('[data-testid="preset-clarity-btn"]');
    expect(activeClarity?.getAttribute('data-enabled')).toBe('true');
    expect(activeClarity?.textContent).toContain('超清 2×');
    expect(container.querySelector('[data-testid="preset-status-line"]')?.textContent).toContain('AI 超清 2×');
  });
});
