import {
  createDefaultAiAssets,
  createDefaultRecipe,
  deepClone,
  type EditRecipe,
} from '../types/recipe';

/** Merge a persisted (possibly older) recipe onto current defaults so every field exists. */
export function normalizeRecipe(input: unknown): EditRecipe {
  const def = createDefaultRecipe();
  if (!input || typeof input !== 'object') return def;
  const r = deepClone(input) as Partial<EditRecipe>;
  return {
    ...def,
    ...r,
    preset: { ...def.preset, ...(r.preset ?? {}) },
    geometry: { ...def.geometry, ...(r.geometry ?? {}) },
    color: {
      ...def.color,
      ...(r.color ?? {}),
      curve: { ...def.color.curve, ...(r.color?.curve ?? {}) },
      hsl: { ...def.color.hsl, ...(r.color?.hsl ?? {}) },
      colorGrading: { ...def.color.colorGrading, ...(r.color?.colorGrading ?? {}) },
      colorMatch: { ...def.color.colorMatch, ...(r.color?.colorMatch ?? {}) },
    },
    localMasks: [],
    portrait: {
      activeFaceId: 'all',
      faceOverrides: {},
      global: {
        blemish: { ...def.portrait.global.blemish, ...(r.portrait?.global?.blemish ?? {}) },
        skin: { ...def.portrait.global.skin, ...(r.portrait?.global?.skin ?? {}) },
        liquify: { ...def.portrait.global.liquify, ...(r.portrait?.global?.liquify ?? {}) },
        eyesTeeth: { ...def.portrait.global.eyesTeeth, ...(r.portrait?.global?.eyesTeeth ?? {}) },
        makeup: def.portrait.global.makeup,
        hair: def.portrait.global.hair,
      },
    },
    bodyBg: {
      ...def.bodyBg,
      body: {
        ...def.bodyBg.body,
        ...(r.bodyBg?.body ?? {}),
        ...(r.bodyBg?.body?.autoTouched ? { autoTouched: [...r.bodyBg.body.autoTouched] } : {}),
      },
      background: { ...def.bodyBg.background, ...(r.bodyBg?.background ?? {}) },
      enhance: { ...def.bodyBg.enhance, ...(r.bodyBg?.enhance ?? {}) },
    },
    manual: { ...def.manual, ...(r.manual ?? {}), liquifyStrokes: [], eraseMaskDataUrl: null },
    beautyAuto: r.beautyAuto ? { amount: r.beautyAuto.amount ?? 0, touched: [...(r.beautyAuto.touched ?? [])] } : undefined,
    ai: r.ai ? { ...r.ai } : undefined,
  };
}

export function isRecipeEdited(recipe: EditRecipe): boolean {
  return JSON.stringify(recipe) !== JSON.stringify(createDefaultRecipe());
}

export { createDefaultAiAssets };
