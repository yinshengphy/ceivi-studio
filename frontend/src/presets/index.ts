/**
 * Barrel exports for Ceivi Studio (曦微影像) Presets & File Parsers module.
 */

export {
  BUILTIN_PRESETS,
  PRESET_CATEGORIES,
  type PresetCategoryMeta,
} from './builtinPresets';

export {
  LUT_STYLE_IDS,
  LUT_STYLE_LABELS,
  isLutStyleId,
  bakeLutRgba,
  evaluateLutStyleRgb,
  getLutStripForStyle,
  clearLutCache,
  type LutStyleId,
} from './lutBakery';

export {
  parseCubeText,
  parseCubeToPreset,
  type ParsedCubeLut,
} from './cubeParser';

export {
  parseXmpText,
  parseXmpToPreset,
  type ParsedXmpPreset,
} from './xmpParser';

export {
  SHARE_CODE_PREFIX,
  applyPresetToRecipe,
  createCustomPresetFromRecipe,
  encodePresetShareCode,
  decodePresetShareCode,
} from './presetEngine';

export {
  LUT_SIZE,
  LUT_3D_SIZE,
  LUT_STRIP_WIDTH,
  LUT_STRIP_HEIGHT,
  encodeRgbaToPngBytes,
  encodeRgbaToPngDataUrl,
  readPngDimensionsFromDataUrl,
} from './pngEncode';
