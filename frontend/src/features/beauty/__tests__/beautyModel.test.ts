import { describe, expect, it } from 'vitest';
import { createDefaultRecipe } from '../../../types/recipe';
import {
  applyBeautyAuto,
  applyBeautyTool,
  BEAUTY_BUNDLE,
  BEAUTY_TOOLS,
  getBeautyToolValue,
  isBeautyActive,
} from '../beautyModel';

describe('features/beauty/beautyModel — one-tap bundle & per-tool touch preservation', () => {
  it('drives all bundled portrait fields proportionally from 一键美颜', () => {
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
});
