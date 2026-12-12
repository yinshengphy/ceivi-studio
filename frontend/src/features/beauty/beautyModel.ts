import type { EditRecipe, PortraitSettings } from '../../types/recipe';

/**
 * 美颜 tools and the 一键美颜 bundle.
 *
 * One-tap beauty is a single slider (0..100) that drives a curated bundle of portrait
 * fields. As soon as the user moves an individual tool, the fields it writes are added
 * to `recipe.beautyAuto.touched` and the bundle no longer overrides them.
 */

export type BeautyField =
  | 'skin.neutralGray'
  | 'skin.smooth'
  | 'skin.whiten'
  | 'blemish.acne'
  | 'blemish.darkCircles'
  | 'blemish.nasolabial'
  | 'eyesTeeth.eyeBright'
  | 'eyesTeeth.teethWhiten'
  | 'liquify.slimFace'
  | 'liquify.bigEyes';

export type BeautyToolId =
  | 'none'
  | 'auto'
  | 'smooth'
  | 'blemish'
  | 'whiten'
  | 'darkCircles'
  | 'nasolabial'
  | 'eyeBright'
  | 'teeth'
  | 'slimFace'
  | 'bigEyes';

export interface BeautyTool {
  id: BeautyToolId;
  label: string;
  /** Primary field shown on the slider. */
  field?: BeautyField;
  /** Extra fields written proportionally (factor × slider value). */
  extra?: Array<{ field: BeautyField; factor: number }>;
  /** Needs face landmarks from portrait analysis. */
  needsFaces?: boolean;
}

export const BEAUTY_TOOLS: BeautyTool[] = [
  { id: 'none', label: '无美颜' },
  { id: 'auto', label: '自然美颜' },
  { id: 'smooth', label: '磨皮', field: 'skin.neutralGray', extra: [{ field: 'skin.smooth', factor: 0.6 }] },
  { id: 'blemish', label: '祛瑕', field: 'blemish.acne' },
  { id: 'whiten', label: '美白', field: 'skin.whiten' },
  { id: 'darkCircles', label: '黑眼圈', field: 'blemish.darkCircles' },
  { id: 'nasolabial', label: '法令纹', field: 'blemish.nasolabial' },
  { id: 'eyeBright', label: '亮眼', field: 'eyesTeeth.eyeBright' },
  { id: 'teeth', label: '白牙', field: 'eyesTeeth.teethWhiten' },
  { id: 'slimFace', label: '瘦脸', field: 'liquify.slimFace', needsFaces: true },
  { id: 'bigEyes', label: '大眼', field: 'liquify.bigEyes', needsFaces: true },
];

/** Field values at one-tap amount = 100. */
export const BEAUTY_BUNDLE: Record<BeautyField, number> = {
  'skin.neutralGray': 70,
  'skin.smooth': 45,
  'skin.whiten': 35,
  'blemish.acne': 80,
  'blemish.darkCircles': 60,
  'blemish.nasolabial': 40,
  'eyesTeeth.eyeBright': 35,
  'eyesTeeth.teethWhiten': 30,
  'liquify.slimFace': 25,
  'liquify.bigEyes': 15,
};

export const DEFAULT_AUTO_AMOUNT = 60;

export function getPortraitField(p: PortraitSettings, field: BeautyField): number {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  return Number((p[group] as unknown as Record<string, number>)[key] ?? 0);
}

export function setPortraitField(p: PortraitSettings, field: BeautyField, value: number): void {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  (p[group] as unknown as Record<string, number>)[key] = Math.round(value);
}

function ensureAuto(recipe: EditRecipe): NonNullable<EditRecipe['beautyAuto']> {
  if (!recipe.beautyAuto) recipe.beautyAuto = { amount: 0, touched: [] };
  return recipe.beautyAuto;
}

/**
 * Mutating (immer draft friendly): zero all beauty fields & one-tap state while
 * preserving preset color/LUT, background, and geometry settings.
 */
export function clearAllBeauty(recipe: EditRecipe): void {
  for (const field of Object.keys(BEAUTY_BUNDLE) as BeautyField[]) {
    setPortraitField(recipe.portrait.global, field, 0);
  }
  recipe.beautyAuto = { amount: 0, touched: [] };
  if (recipe.preset.appliedBeauty) {
    // Keep empty object so linked-preset color tracking stays intact when preset.id is active
    recipe.preset.appliedBeauty = {};
  }
}

/** Mutating (immer draft friendly): set one-tap amount and re-drive untouched fields. */
export function applyBeautyAuto(recipe: EditRecipe, amount: number): void {
  const auto = ensureAuto(recipe);
  auto.amount = Math.max(0, Math.min(100, Math.round(amount)));
  const touched = new Set(auto.touched);
  for (const field of Object.keys(BEAUTY_BUNDLE) as BeautyField[]) {
    if (touched.has(field)) continue;
    setPortraitField(recipe.portrait.global, field, (BEAUTY_BUNDLE[field] * auto.amount) / 100);
  }
}

/** Mutating: set an individual tool value; marks its fields as user-touched. */
export function applyBeautyTool(recipe: EditRecipe, tool: BeautyTool, value: number): void {
  if (tool.id === 'none') {
    clearAllBeauty(recipe);
    return;
  }
  if (!tool.field) {
    applyBeautyAuto(recipe, value);
    return;
  }
  const auto = ensureAuto(recipe);
  const v = Math.max(0, Math.min(100, value));
  const fields: Array<[BeautyField, number]> = [[tool.field, v]];
  for (const e of tool.extra ?? []) fields.push([e.field, v * e.factor]);
  for (const [field, fv] of fields) {
    setPortraitField(recipe.portrait.global, field, fv);
    if (!auto.touched.includes(field)) auto.touched.push(field);
  }
}

export function getBeautyToolValue(recipe: EditRecipe, tool: BeautyTool): number {
  if (tool.id === 'none') return 0;
  if (!tool.field) return recipe.beautyAuto?.amount ?? 0;
  return getPortraitField(recipe.portrait.global, tool.field);
}

export function isBeautyActive(recipe: EditRecipe): boolean {
  return (Object.keys(BEAUTY_BUNDLE) as BeautyField[]).some(
    (f) => getPortraitField(recipe.portrait.global, f) !== 0
  );
}
