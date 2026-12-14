import type { BodySettings, EditRecipe, PortraitSettings } from '../../types/recipe';

/**
 * 美颜 (面部 + 美体) tools and the 自然美颜 / 智能美体 bundles.
 *
 * One-tap 自然美颜 drives `liquify.autoSlim` (powered by Ceivi-FaceSculpt-Pro's per-face
 * age/gender/shape autoWeights, strictly 0 for children & restrained for men) instead of
 * hardcoding fixed slimFace/bigEyes values. As soon as the user moves an individual tool,
 * its fields are added to `recipe.beautyAuto.touched` and the bundle no longer overrides them.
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
  | 'liquify.autoSlim'
  | 'liquify.slimFace'
  | 'liquify.cheekbone'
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
  { id: 'slimFace', label: '瘦脸', field: 'liquify.slimFace', needsFaces: true },
  { id: 'bigEyes', label: '大眼', field: 'liquify.bigEyes', needsFaces: true },
  { id: 'darkCircles', label: '黑眼圈', field: 'blemish.darkCircles' },
  { id: 'nasolabial', label: '法令纹', field: 'blemish.nasolabial' },
  { id: 'eyeBright', label: '亮眼', field: 'eyesTeeth.eyeBright' },
  { id: 'teeth', label: '白牙', field: 'eyesTeeth.teethWhiten' },
];

export type AutoBeautyField =
  | 'skin.neutralGray'
  | 'skin.smooth'
  | 'skin.whiten'
  | 'blemish.acne'
  | 'blemish.darkCircles'
  | 'blemish.nasolabial'
  | 'eyesTeeth.eyeBright'
  | 'eyesTeeth.teethWhiten'
  | 'liquify.autoSlim';

/**
 * Field values at one-tap 自然美颜 amount = 100.
 * Uses `liquify.autoSlim` (FaceSculpt-Pro personalized per-face autoWeights) so children
 * (`isChild === true`), elders, and slim/male faces are protected automatically instead of
 * receiving hardcoded uniform slimming.
 */
export const BEAUTY_BUNDLE: Record<AutoBeautyField, number> = {
  'skin.neutralGray': 70,
  'skin.smooth': 45,
  'skin.whiten': 35,
  'blemish.acne': 80,
  'blemish.darkCircles': 60,
  'blemish.nasolabial': 40,
  'eyesTeeth.eyeBright': 35,
  'eyesTeeth.teethWhiten': 30,
  'liquify.autoSlim': 100,
};

const ALL_FACE_BEAUTY_FIELDS: BeautyField[] = [
  'skin.neutralGray',
  'skin.smooth',
  'skin.whiten',
  'blemish.acne',
  'blemish.darkCircles',
  'blemish.nasolabial',
  'eyesTeeth.eyeBright',
  'eyesTeeth.teethWhiten',
  'liquify.autoSlim',
  'liquify.slimFace',
  'liquify.cheekbone',
  'liquify.bigEyes',
];

export const DEFAULT_AUTO_AMOUNT = 60;

// ---------------------------------------------------------------------------
// 美体 (Ceivi-BodySculpt-Pro) tools
// ---------------------------------------------------------------------------

export type BodyField = 'autoShape' | 'slimArms' | 'slimWaist' | 'swanNeck' | 'longLegs';

export type BodyToolId = 'bodyNone' | BodyField;

export interface BodyTool {
  id: BodyToolId;
  label: string;
  field?: BodyField;
}

export const BODY_TOOLS: BodyTool[] = [
  { id: 'bodyNone', label: '无美体' },
  { id: 'autoShape', label: '智能美体', field: 'autoShape' },
  { id: 'slimArms', label: '瘦臂', field: 'slimArms' },
  { id: 'slimWaist', label: '瘦腰', field: 'slimWaist' },
  { id: 'swanNeck', label: '天鹅颈', field: 'swanNeck' },
  { id: 'longLegs', label: '长腿', field: 'longLegs' },
];

const ALL_BODY_FIELDS: BodyField[] = ['autoShape', 'slimArms', 'slimWaist', 'swanNeck', 'longLegs'];

export const DEFAULT_BODY_AUTO_AMOUNT = 60;

export function getPortraitField(p: PortraitSettings, field: BeautyField): number {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  return Number((p[group] as unknown as Record<string, number>)[key] ?? 0);
}

export function setPortraitField(p: PortraitSettings, field: BeautyField, value: number): void {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  (p[group] as unknown as Record<string, number>)[key] = Math.round(value);
}

export function getBodyField(b: BodySettings, field: BodyField): number {
  return Number(b[field] ?? 0);
}

export function setBodyField(b: BodySettings, field: BodyField, value: number): void {
  b[field] = Math.max(0, Math.min(100, Math.round(value)));
}

function ensureAuto(recipe: EditRecipe): NonNullable<EditRecipe['beautyAuto']> {
  if (!recipe.beautyAuto) recipe.beautyAuto = { amount: 0, touched: [] };
  return recipe.beautyAuto;
}

/**
 * Mutating (immer draft friendly): zero all facial beauty fields & one-tap state while
 * preserving preset color/LUT, body sculpt, background, and geometry settings.
 */
export function clearAllBeauty(recipe: EditRecipe): void {
  for (const field of ALL_FACE_BEAUTY_FIELDS) {
    setPortraitField(recipe.portrait.global, field, 0);
  }
  recipe.beautyAuto = { amount: 0, touched: [] };
  if (recipe.preset.appliedBeauty) {
    // Keep empty object so linked-preset color tracking stays intact when preset.id is active
    recipe.preset.appliedBeauty = {};
  }
}

/** Mutating (immer draft friendly): zero all body sculpt fields while keeping face beauty & color intact. */
export function clearAllBodySculpt(recipe: EditRecipe): void {
  for (const field of ALL_BODY_FIELDS) {
    setBodyField(recipe.bodyBg.body, field, 0);
  }
}

/** Mutating (immer draft friendly): set one-tap amount and re-drive untouched fields. */
export function applyBeautyAuto(recipe: EditRecipe, amount: number): void {
  const auto = ensureAuto(recipe);
  auto.amount = Math.max(0, Math.min(100, Math.round(amount)));
  const touched = new Set(auto.touched);
  for (const field of Object.keys(BEAUTY_BUNDLE) as AutoBeautyField[]) {
    if (touched.has(field)) continue;
    setPortraitField(recipe.portrait.global, field, (BEAUTY_BUNDLE[field] * auto.amount) / 100);
  }
}

/** Mutating: set an individual facial beauty tool value; marks its fields as user-touched. */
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

/** Mutating: set an individual body sculpt tool value (or clear all body sculpting). */
export function applyBodyTool(recipe: EditRecipe, tool: BodyTool, value: number): void {
  if (tool.id === 'bodyNone' || !tool.field) {
    clearAllBodySculpt(recipe);
    return;
  }
  setBodyField(recipe.bodyBg.body, tool.field, value);
}

export function getBeautyToolValue(recipe: EditRecipe, tool: BeautyTool): number {
  if (tool.id === 'none') return 0;
  if (!tool.field) return recipe.beautyAuto?.amount ?? 0;
  return getPortraitField(recipe.portrait.global, tool.field);
}

export function getBodyToolValue(recipe: EditRecipe, tool: BodyTool): number {
  if (tool.id === 'bodyNone' || !tool.field) return 0;
  return getBodyField(recipe.bodyBg.body, tool.field);
}

export function isFaceBeautyActive(recipe: EditRecipe): boolean {
  return ALL_FACE_BEAUTY_FIELDS.some((f) => getPortraitField(recipe.portrait.global, f) !== 0);
}

export function isBodySculptActive(recipe: EditRecipe): boolean {
  return ALL_BODY_FIELDS.some((f) => getBodyField(recipe.bodyBg.body, f) !== 0);
}

export function isBeautyActive(recipe: EditRecipe): boolean {
  return isFaceBeautyActive(recipe) || isBodySculptActive(recipe);
}
