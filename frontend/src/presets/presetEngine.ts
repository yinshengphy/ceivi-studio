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
  type PortraitSettings,
  type PresetAdaptiveWeights,
  type PresetBeautyKey,
  type PresetBeautyOffsets,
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
 * Relative color offsets a preset contributes at full intensity for the given image stats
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

/** Relative portrait beauty offsets a preset contributes at full intensity. */
export function resolvePresetBeautyOffsets(preset: PresetItem): PresetBeautyOffsets {
  const out: PresetBeautyOffsets = {};
  if (!preset.beauty) return out;
  for (const [k, v] of Object.entries(preset.beauty) as Array<[PresetBeautyKey, number | undefined]>) {
    if (typeof v === 'number' && Number.isFinite(v) && v !== 0) {
      out[k] = clamp(v, 0, 100);
    }
  }
  return out;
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

/** Applies a preset's curated beauty offsets to a copy of `base` portrait settings. */
export function applyPresetToPortrait(
  base: PortraitSettings,
  preset: PresetItem,
  intensity = 100,
): PortraitSettings {
  const t = clamp(Number.isFinite(intensity) ? intensity : 100, 0, 100) / 100;
  const next = deepClone(base);
  if (t <= 0) return next;
  const offsets = resolvePresetBeautyOffsets(preset);
  for (const [field, delta] of Object.entries(offsets) as Array<[PresetBeautyKey, number | undefined]>) {
    if (!delta) continue;
    const [group, key] = field.split('.') as [keyof PortraitSettings, string];
    const bucket = next[group] as unknown as Record<string, number>;
    const cur = Number(bucket[key] ?? 0);
    bucket[key] = Math.round(clamp(cur + delta * t, 0, 100));
  }
  return next;
}

/**
 * Apply `preset` to the pre-preset baseline `currentRecipe` with intensity 0..100.
 * - `scope === 'color'`: updates `recipe.color` (incl. LUT) only (leaves portrait untouched).
 * - `scope === 'portrait'`: updates `recipe.portrait.global` beauty fields only.
 * - `scope === 'all'`: updates both `recipe.color` and `recipe.portrait.global`.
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
  const requestedScope: PresetScope = scope ?? preset.scope ?? 'all';
  if (requestedScope === 'all' || requestedScope === 'color') {
    next.color = applyPresetToColor(currentRecipe.color, preset, clamped, stats);
  }
  if (requestedScope === 'all' || requestedScope === 'portrait') {
    next.portrait.global = applyPresetToPortrait(currentRecipe.portrait.global, preset, clamped);
  }
  next.preset = {
    id: preset.id,
    name: preset.name,
    intensity: Math.round(clamped),
    scope: requestedScope,
  };
  return next;
}
