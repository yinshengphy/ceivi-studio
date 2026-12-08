/**
 * Presets module (colour-only built-in presets, shipped LUT strips, adaptive base).
 * Contract: docs/mobile-redesign/CONTRACT.md §4.
 */

export { BUILTIN_PRESETS, PRESET_CATEGORIES, type PresetCategoryMeta } from './builtinPresets';

export {
  LUT_STRIP_URLS,
  LUT_STYLE_IDS,
  COLOR_LUT_STYLE_IDS,
  getLutStripForStyle,
  isLutStyleId,
  type LutStyleId,
} from './luts';

export {
  DEFAULT_ADAPTIVE_WEIGHTS,
  applyPresetToColor,
  applyPresetToPortrait,
  applyPresetToRecipe,
  resolvePresetBeautyOffsets,
  resolvePresetOffsets,
} from './presetEngine';

export {
  ADAPTIVE_LIMITS,
  computeAdaptiveBase,
  computeImageStats,
  solveWhiteBalance,
  type AdaptiveBase,
  type ImageLike,
  type ImageStats,
} from './imageStats';

export { LUT_3D_SIZE, LUT_STRIP_HEIGHT, LUT_STRIP_WIDTH } from '../types/recipe';
