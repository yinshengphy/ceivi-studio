import { describe, expect, it } from 'vitest';
import { createDefaultRecipe } from '../../../types/recipe';
import {
  applyBeautyAuto,
  applyBeautyTool,
  applyBodyTool,
  BEAUTY_BUNDLE,
  BEAUTY_TOOLS,
  BODY_TOOLS,
  clearAllBeauty,
  clearAllBodySculpt,
  getBeautyToolValue,
  getBodyToolValue,
  isBeautyActive,
  isBodySculptActive,
  isFaceBeautyActive,
} from '../beautyModel';

describe('features/beauty/beautyModel — one-tap bundle, personalized autoSlim, 无美颜 & 美体 tools', () => {
  it('places 无美颜 first, drives personalized liquify.autoSlim (zero forced slimFace/bigEyes), and keeps 颧骨 hidden', () => {
    expect(BEAUTY_TOOLS[0]?.id).toBe('none');
    expect(BEAUTY_TOOLS[0]?.label).toBe('无美颜');
    expect(BEAUTY_TOOLS[1]?.id).toBe('auto');
    expect(BEAUTY_TOOLS[1]?.label).toBe('自然美颜');
    expect(BEAUTY_TOOLS.some((t) => t.label.includes('颧骨'))).toBe(false);

    const recipe = createDefaultRecipe();
    expect(isBeautyActive(recipe)).toBe(false);

    applyBeautyAuto(recipe, 50);
    expect(recipe.beautyAuto?.amount).toBe(50);
    expect(recipe.portrait.global.skin.neutralGray).toBe(Math.round(BEAUTY_BUNDLE['skin.neutralGray'] * 0.5));
    expect(recipe.portrait.global.blemish.acne).toBe(Math.round(BEAUTY_BUNDLE['blemish.acne'] * 0.5));
    // Personalized FaceSculpt autoSlim is driven while manual slimFace/bigEyes stay 0 (protects children/men!)
    expect(recipe.portrait.global.liquify.autoSlim).toBe(50);
    expect(recipe.portrait.global.liquify.slimFace).toBe(0);
    expect(recipe.portrait.global.liquify.bigEyes).toBe(0);
    expect(isBeautyActive(recipe)).toBe(true);
    expect(isFaceBeautyActive(recipe)).toBe(true);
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

  it('clearAllBeauty (无美颜) zeros all facial beauty fields while keeping preset color/LUT and body sculpt intact', () => {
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
    applyBeautyTool(recipe, BEAUTY_TOOLS.find((t) => t.id === 'slimFace')!, 40);
    applyBodyTool(recipe, BODY_TOOLS.find((t) => t.id === 'slimArms')!, 55);
    expect(isFaceBeautyActive(recipe)).toBe(true);
    expect(isBodySculptActive(recipe)).toBe(true);

    clearAllBeauty(recipe);

    expect(isFaceBeautyActive(recipe)).toBe(false);
    expect(recipe.portrait.global.liquify.autoSlim).toBe(0);
    expect(recipe.portrait.global.liquify.slimFace).toBe(0);
    expect(recipe.beautyAuto).toEqual({ amount: 0, touched: [] });
    expect(recipe.preset.id).toBe('portrait-cream');
    expect(recipe.preset.appliedColor).toEqual({ exposure: 0.2 });
    expect(recipe.preset.appliedBeauty).toEqual({});
    expect(recipe.color.exposure).toBe(0.2);
    expect(recipe.color.lutId).toBe('cream');
    // Body sculpt remains independent until 无美体 is tapped
    expect(isBodySculptActive(recipe)).toBe(true);
    expect(isBeautyActive(recipe)).toBe(true);

    clearAllBodySculpt(recipe);
    expect(isBodySculptActive(recipe)).toBe(false);
    expect(isBeautyActive(recipe)).toBe(false);

    const noneTool = BEAUTY_TOOLS.find((t) => t.id === 'none')!;
    expect(getBeautyToolValue(recipe, noneTool)).toBe(0);
  });

  it('supports BodySculpt-Pro body tools (智能美体 / 瘦臂 / 瘦腰 / 天鹅颈 / 长腿) cleanly with bidirectional override tracking', () => {
    expect(BODY_TOOLS.map((t) => t.label)).toEqual(['无美体', '智能美体', '瘦臂', '瘦腰', '天鹅颈', '长腿']);
    const recipe = createDefaultRecipe();
    const armsTool = BODY_TOOLS.find((t) => t.id === 'slimArms')!;
    const legsTool = BODY_TOOLS.find((t) => t.id === 'longLegs')!;

    applyBodyTool(recipe, armsTool, 65);
    applyBodyTool(recipe, legsTool, 45);
    expect(getBodyToolValue(recipe, armsTool)).toBe(65);
    expect(getBodyToolValue(recipe, legsTool)).toBe(45);
    expect(recipe.bodyBg.body.autoTouched).toEqual(['slimArms', 'longLegs']);
    expect(isBodySculptActive(recipe)).toBe(true);

    applyBodyTool(recipe, BODY_TOOLS[0]!, 0);
    expect(isBodySculptActive(recipe)).toBe(false);
    expect(recipe.bodyBg.body.autoTouched).toBeUndefined();
  });

  it('applies per-portrait recommendedBeauty (千人千面) when provided and falls back cleanly', () => {
    const recipe = createDefaultRecipe();
    const rec = {
      'skin.neutralGray': 40,
      'skin.smooth': 24,
      'skin.whiten': 16,
      'blemish.acne': 30,
      'blemish.darkCircles': 0,
      'blemish.nasolabial': 0,
      'eyesTeeth.eyeBright': 25,
      'eyesTeeth.teethWhiten': 0,
      'liquify.autoSlim': 0,
    };
    applyBeautyAuto(recipe, 60, rec);
    expect(recipe.portrait.global.skin.neutralGray).toBe(24);
    expect(recipe.portrait.global.skin.whiten).toBe(10);
    expect(recipe.portrait.global.eyesTeeth.teethWhiten).toBe(0);
    expect(recipe.portrait.global.liquify.autoSlim).toBe(0);
  });
});
