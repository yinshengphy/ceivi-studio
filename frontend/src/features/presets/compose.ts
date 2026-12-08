import {
  createDefaultColorSettings,
  HSL_COLORS,
  type ColorSettings,
  type CurvePoint,
  type EditRecipe,
} from '../../types/recipe';
import { applyPreset, findPreset, type ImageStatsLike } from './presetApi';

/**
 * Preset layering model (non-destructive):
 *
 *   recipe.color       = the user's own adjustments (what the 调整 tab shows, default = 0)
 *   recipe.preset      = { id, intensity }
 *   render color       = preset applied on a neutral base at `intensity`, then the user's
 *                        adjustments added on top as deltas.
 *
 * This lets the user change presets/intensity at any time without losing manual tweaks,
 * and manual tweaks never fight with the preset's absolute targets.
 */

type NumericColorKey =
  | 'temp'
  | 'tint'
  | 'exposure'
  | 'brightness'
  | 'contrast'
  | 'highlights'
  | 'shadows'
  | 'whites'
  | 'blacks'
  | 'clarity'
  | 'dehaze'
  | 'vibrance'
  | 'saturation'
  | 'sharpen'
  | 'aiDenoise'
  | 'grain'
  | 'vignette';

const NUMERIC_RANGES: Record<NumericColorKey, [number, number]> = {
  temp: [-100, 100],
  tint: [-100, 100],
  exposure: [-3, 3],
  brightness: [-100, 100],
  contrast: [-100, 100],
  highlights: [-100, 100],
  shadows: [-100, 100],
  whites: [-100, 100],
  blacks: [-100, 100],
  clarity: [-100, 100],
  dehaze: [-100, 100],
  vibrance: [-100, 100],
  saturation: [-100, 100],
  sharpen: [0, 100],
  aiDenoise: [0, 100],
  grain: [0, 100],
  vignette: [-100, 100],
};

const clamp = (v: number, [lo, hi]: [number, number]) => Math.max(lo, Math.min(hi, v));

export function isIdentityCurvePoints(pts: CurvePoint[] | undefined): boolean {
  if (!pts || pts.length === 0) return true;
  return pts.every((p) => Math.abs(p.x - p.y) < 1e-4);
}

/** Combine preset color (already intensity-blended) with user deltas relative to defaults. */
export function layerUserColor(presetColor: ColorSettings, user: ColorSettings): ColorSettings {
  const def = createDefaultColorSettings();
  const out: ColorSettings = {
    ...presetColor,
    curve: { ...presetColor.curve },
    hsl: { ...presetColor.hsl },
  };
  for (const key of Object.keys(NUMERIC_RANGES) as NumericColorKey[]) {
    const delta = (user[key] ?? def[key]) - def[key];
    out[key] = clamp((presetColor[key] ?? def[key]) + delta, NUMERIC_RANGES[key]);
  }
  for (const ch of ['rgb', 'r', 'g', 'b'] as const) {
    if (!isIdentityCurvePoints(user.curve[ch])) out.curve[ch] = user.curve[ch];
  }
  for (const c of HSL_COLORS) {
    const p = presetColor.hsl[c];
    const u = user.hsl[c];
    out.hsl[c] = {
      h: clamp(p.h + u.h, [-100, 100]),
      s: clamp(p.s + u.s, [-100, 100]),
      l: clamp(p.l + u.l, [-100, 100]),
    };
  }
  out.bw = Boolean(presetColor.bw || user.bw);
  if (user.wbPreset !== 'as_shot') out.wbPreset = user.wbPreset;
  return out;
}

let cacheKey: { color: ColorSettings; presetId: string; intensity: number; stats: unknown } | null = null;
let cacheValue: ColorSettings | null = null;

/** Recipe actually sent to the engine (preview, thumbnails, export). */
export function composeRenderRecipe(recipe: EditRecipe, stats?: ImageStatsLike | null): EditRecipe {
  const preset = findPreset(recipe.preset?.id);
  const intensity = recipe.preset?.intensity ?? 0;
  if (!preset || intensity <= 0) return recipe;

  if (
    cacheKey &&
    cacheValue &&
    cacheKey.color === recipe.color &&
    cacheKey.presetId === preset.id &&
    cacheKey.intensity === intensity &&
    cacheKey.stats === (stats ?? null)
  ) {
    return { ...recipe, color: cacheValue };
  }

  const neutral: EditRecipe = { ...recipe, color: createDefaultColorSettings() };
  let presetColor: ColorSettings;
  try {
    presetColor = applyPreset(neutral, preset, intensity, stats).color;
  } catch (err) {
    console.warn('[presets] applyPresetToRecipe failed', err);
    return recipe;
  }
  const color = layerUserColor(presetColor, recipe.color);
  cacheKey = { color: recipe.color, presetId: preset.id, intensity, stats: stats ?? null };
  cacheValue = color;
  return { ...recipe, color };
}
