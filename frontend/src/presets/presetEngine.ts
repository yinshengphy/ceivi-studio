/**
 * Preset application engine (color-only).
 *
 *   applyPresetToRecipe(recipe, preset, intensity, scope?, stats?)
 *
 * `recipe` is the PRE-PRESET baseline (the store keeps it per photo). The result is
 *
 *   color = baseline + t · (adaptiveBase(stats) ⊙ preset.adaptive + preset.color offsets)
 *   LUT   = preset LUT at t · preset.lutIntensity
 *
 * with t = intensity / 100. Presets never touch portrait / liquify / bodyBg / geometry.
 * intensity 0 returns the baseline colour unchanged.
 */

import {
  HSL_COLORS,
  deepClone,
  type ColorSettings,
  type EditRecipe,
  type PresetAdaptiveWeights,
  type PresetItem,
  type PresetNumericColorKey,
  type PresetScope,
} from '../types/recipe';
import { computeAdaptiveBase, type AdaptiveBase, type ImageStats } from './imageStats';
import { getLutStripForStyle } from './luts';

/** Slider ranges used to clamp the combined result. */
const RANGES: Record<PresetNumericColorKey, [number, number]> = {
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
  grain: [0, 100],
  vignette: [-100, 100],
};

const NUMERIC_KEYS = Object.keys(RANGES) as PresetNumericColorKey[];

const ADAPTIVE_GROUP: Record<keyof AdaptiveBase, keyof PresetAdaptiveWeights> = {
  exposure: 'exposure',
  temp: 'wb',
  tint: 'wb',
  contrast: 'tone',
  highlights: 'tone',
  shadows: 'tone',
  whites: 'tone',
  blacks: 'tone',
};

export const DEFAULT_ADAPTIVE_WEIGHTS: PresetAdaptiveWeights = { exposure: 1, wb: 1, tone: 1 };

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function roundFor(key: PresetNumericColorKey, v: number): number {
  return key === 'exposure' ? Math.round(v * 100) / 100 : Math.round(v);
}

/**
 * Relative offsets a preset contributes at full intensity for the given image stats
 * (adaptive base weighted by `preset.adaptive` + the preset's own offsets).
 */
export function resolvePresetOffsets(
  preset: PresetItem,
  stats?: ImageStats | null,
): Partial<Record<PresetNumericColorKey, number>> {
  const offsets: Partial<Record<PresetNumericColorKey, number>> = {};
  if (stats) {
    const weights = { ...DEFAULT_ADAPTIVE_WEIGHTS, ...(preset.adaptive ?? {}) };
    const base = computeAdaptiveBase(stats);
    for (const key of Object.keys(base) as Array<keyof AdaptiveBase>) {
      const v = base[key];
      if (v === undefined) continue;
      const w = clamp(weights[ADAPTIVE_GROUP[key]] ?? 1, 0, 1);
      offsets[key] = (offsets[key] ?? 0) + v * w;
    }
  }
  for (const key of NUMERIC_KEYS) {
    const v = preset.color[key];
    if (typeof v === 'number' && Number.isFinite(v)) {
      offsets[key] = (offsets[key] ?? 0) + v;
    }
  }
  return offsets;
}

/** Applies the preset to a copy of `base` colour settings. */
export function applyPresetToColor(
  base: ColorSettings,
  preset: PresetItem,
  intensity = 100,
  stats?: ImageStats | null,
): ColorSettings {
  const t = clamp(Number.isFinite(intensity) ? intensity : 100, 0, 100) / 100;
  const next = deepClone(base);
  if (t <= 0) return next;

  const offsets = resolvePresetOffsets(preset, stats);
  for (const key of NUMERIC_KEYS) {
    const d = offsets[key];
    if (!d) continue;
    const [lo, hi] = RANGES[key];
    next[key] = roundFor(key, clamp(base[key] + d * t, lo, hi));
  }

  const hsl = preset.color.hsl;
  if (hsl) {
    for (const ch of HSL_COLORS) {
      const d = hsl[ch];
      if (!d) continue;
      const cur = base.hsl[ch];
      next.hsl[ch] = {
        h: Math.round(clamp(cur.h + (d.h ?? 0) * t, -100, 100)),
        s: Math.round(clamp(cur.s + (d.s ?? 0) * t, -100, 100)),
        l: Math.round(clamp(cur.l + (d.l ?? 0) * t, -100, 100)),
      };
    }
  }

  if (preset.color.bw) next.bw = true;

  const lutUrl = getLutStripForStyle(preset.lutStyleId);
  if (preset.lutStyleId && lutUrl) {
    next.lutId = preset.lutStyleId;
    next.lutName = preset.name;
    next.lutDataUrl = lutUrl;
    next.lutIntensity = Math.round(clamp(preset.lutIntensity ?? 100, 0, 100) * t);
  }
  return next;
}

/**
 * Apply `preset` to the pre-preset baseline `currentRecipe` with intensity 0..100.
 * Only `recipe.color` (incl. LUT) and `recipe.preset` metadata change.
 * `scope` other than `'all'` / `'color'` leaves the colour untouched (presets are colour-only).
 * `stats` (from `computeImageStats` on the proxy thumbnail) enables the adaptive base.
 */
export function applyPresetToRecipe(
  currentRecipe: EditRecipe,
  preset: PresetItem,
  intensity = 100,
  scope?: PresetScope,
  stats?: ImageStats | null,
): EditRecipe {
  const next = deepClone(currentRecipe);
  const clamped = clamp(Number.isFinite(intensity) ? intensity : 100, 0, 100);
  const requestedScope: PresetScope = scope ?? 'color';
  if (requestedScope === 'all' || requestedScope === 'color') {
    next.color = applyPresetToColor(currentRecipe.color, preset, clamped, stats);
  }
  next.preset = {
    id: preset.id,
    name: preset.name,
    intensity: Math.round(clamped),
    scope: requestedScope,
  };
  return next;
}
