import { describe, expect, it } from 'vitest';
import { createDefaultRecipe } from '../../../types/recipe';
import {
  applyBeautyAuto,
  applyBeautyTool,
  BEAUTY_BUNDLE,
  BEAUTY_TOOLS,
  clearAllBeauty,
  getBeautyToolValue,
  isBeautyActive,
} from '../beautyModel';

describe('features/beauty/beautyModel — one-tap bundle, 无美颜 & per-tool touch preservation', () => {
  it('places 无美颜 first, labels bundle control 自然美颜, and drives portrait fields proportionally', () => {
    expect(BEAUTY_TOOLS[0]?.id).toBe('none');
    expect(BEAUTY_TOOLS[0]?.label).toBe('无美颜');
    expect(BEAUTY_TOOLS[1]?.id).toBe('auto');
    expect(BEAUTY_TOOLS[1]?.label).toBe('自然美颜');

    const recipe = createDefaultRecipe();
    expect(isBeautyActive(recipe)).toBe(false);

    applyBeautyAuto(recipe, 50);
    expect(recipe.beautyAuto?.amount).toBe(50);
    expect(recipe.portrait.global.skin.neutralGray).toBe(Math.round(BEAUTY_BUNDLE['skin.neutralGray'] * 0.5));
    expect(recipe.portrait.global.blemish.acne).toBe(Math.round(BEAUTY_BUNDLE['blemish.acne'] * 0.5));
    expect(recipe.portrait.global.liquify.slimFace).toBe(Math.round(BEAUTY_BUNDLE['liquify.slimFace'] * 0.5));
    expect(isBeautyActive(recipe)).toBe(true);
  });

  it('writes both neutralGray and 0.6x smooth for 磨皮 and preserves manually touched tools', () => {
    const recipe = createDefaultRecipe();
    const smoothTool = BEAUTY_TOOLS.find((t) => t.id === 'smooth')!;
    const whitenTool = BEAUTY_TOOLS.find((t) => t.id === 'whiten')!;

    applyBeautyTool(recipe, smoothTool, 80);
    expect(recipe.portrait.global.skin.neutralGray).toBe(80);
    expect(recipe.portrait.global.skin.smooth).toBe(48);
    expect(getBeautyToolValue(recipe, smoothTool)).toBe(80);

    // Moving 一键美颜 afterwards must NOT overwrite touched 磨皮 fields, while still driving 美白
    applyBeautyAuto(recipe, 100);
    expect(recipe.portrait.global.skin.neutralGray).toBe(80);
    expect(recipe.portrait.global.skin.smooth).toBe(48);
    expect(recipe.portrait.global.skin.whiten).toBe(BEAUTY_BUNDLE['skin.whiten']);
    expect(getBeautyToolValue(recipe, whitenTool)).toBe(BEAUTY_BUNDLE['skin.whiten']);
  });

  it('clearAllBeauty (无美颜) zeros all beauty fields and beautyAuto while keeping preset color/LUT intact', () => {
    const recipe = createDefaultRecipe();
    recipe.preset = {
      id: 'portrait-cream',
      name: '奶油肌',
      intensity: 80,
      scope: 'all',
      appliedColor: { exposure: 0.2 },
      appliedBeauty: { 'skin.neutralGray': 40, 'skin.whiten': 20 },
    };
    recipe.color.exposure = 0.2;
    recipe.color.lutId = 'cream';
    applyBeautyAuto(recipe, 75);
    expect(isBeautyActive(recipe)).toBe(true);

    clearAllBeauty(recipe);

    expect(isBeautyActive(recipe)).toBe(false);
    expect(recipe.beautyAuto).toEqual({ amount: 0, touched: [] });
    expect(recipe.preset.id).toBe('portrait-cream');
    expect(recipe.preset.appliedColor).toEqual({ exposure: 0.2 });
    expect(recipe.preset.appliedBeauty).toEqual({});
    expect(recipe.color.exposure).toBe(0.2);
    expect(recipe.color.lutId).toBe('cream');

    const noneTool = BEAUTY_TOOLS.find((t) => t.id === 'none')!;
    expect(getBeautyToolValue(recipe, noneTool)).toBe(0);
  });
});
