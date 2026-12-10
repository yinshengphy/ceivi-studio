import {
  createDefaultColorSettings,
  HSL_COLORS,
  type ColorSettings,
  type CurvePoint,
  type EditRecipe,
  type HslChannelVal,
  type HslColor,
  type PortraitSettings,
  type PresetBeautyKey,
  type PresetBeautyOffsets,
  type PresetItem,
  type PresetNumericColorKey,
} from '../../types/recipe';
import {
  applyPreset,
  findPreset,
  getLutStripForStyle,
  resolvePresetBeauty,
  resolvePresetColorOffsets,
  type ImageStatsLike,
} from './presetApi';

/**
 * Linked non-destructive preset model (Option A):
 *
 * When the user selects a preset or drags the preset intensity slider, the preset's scaled
 * color offsets (including adaptive base & LUT) AND curated beauty offsets are written DIRECTLY
 * into `recipe.color` and `recipe.portrait.global`, so the 调整 tab and 美颜 tab sliders move
 * live and light up immediately.
 *
 * The exact deltas written by the preset are recorded in `recipe.preset.appliedColor`,
 * `appliedHsl`, `appliedBeauty`, and `appliedBw`. Switching presets, scaling intensity, or
 * tapping 原图 subtracts those exact recorded deltas first — preserving every manual adjustment
 * the user made in 调整 or 美颜!
 *
 * Legacy recipes saved before this upgrade (which have `preset.id` without `appliedColor` /
 * `appliedBeauty`) fall back cleanly to the old render-time layering in `composeRenderRecipe`.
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

const roundColorVal = (key: NumericColorKey, v: number): number =>
  key === 'exposure' ? Math.round(v * 100) / 100 : Math.round(v);

function getBeautyVal(p: PortraitSettings, field: PresetBeautyKey): number {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  return Number((p[group] as unknown as Record<string, number>)[key] ?? 0);
}

function setBeautyVal(p: PortraitSettings, field: PresetBeautyKey, value: number): void {
  const [group, key] = field.split('.') as [keyof PortraitSettings, string];
  (p[group] as unknown as Record<string, number>)[key] = Math.round(clamp(value, [0, 100]));
}

export function isIdentityCurvePoints(pts: CurvePoint[] | undefined): boolean {
  if (!pts || pts.length === 0) return true;
  return pts.every((p) => Math.abs(p.x - p.y) < 1e-4);
}

export function hasLinkedPresetSnapshot(preset: EditRecipe['preset'] | undefined): boolean {
  if (!preset) return false;
  return (
    preset.appliedColor !== undefined ||
    preset.appliedBeauty !== undefined ||
    preset.appliedAiLut !== undefined
  );
}

/**
 * Remove only the previously applied preset color/LUT/bw contribution from `draft` (mutating).
 * Leaves user manual color tweaks and beauty settings intact.
 */
export function stripPresetColorFromRecipe(draft: EditRecipe): void {
  const prevColor = draft.preset.appliedColor;
  if (prevColor) {
    for (const [k, delta] of Object.entries(prevColor) as Array<[PresetNumericColorKey, number | undefined]>) {
      if (!delta) continue;
      const key = k as NumericColorKey;
      const cur = Number(draft.color[key] ?? 0);
      draft.color[key] = roundColorVal(key, clamp(cur - delta, NUMERIC_RANGES[key]));
    }
  }

  const prevHsl = draft.preset.appliedHsl;
  if (prevHsl) {
    for (const ch of HSL_COLORS) {
      const d = prevHsl[ch];
      if (!d) continue;
      const cur = draft.color.hsl[ch];
      draft.color.hsl[ch] = {
        h: Math.round(clamp(cur.h - (d.h ?? 0), [-100, 100])),
        s: Math.round(clamp(cur.s - (d.s ?? 0), [-100, 100])),
        l: Math.round(clamp(cur.l - (d.l ?? 0), [-100, 100])),
      };
    }
  }

  if (draft.preset.appliedBw) {
    draft.color.bw = false;
  }

  // Clear static LUT owned by the previous preset
  const prevPreset = findPreset(draft.preset.id);
  if (prevPreset?.lutStyleId && draft.color.lutId === prevPreset.lutStyleId) {
    draft.color.lutId = null;
    draft.color.lutName = null;
    draft.color.lutDataUrl = null;
    draft.color.lutIntensity = 0;
  }

  // Clear dynamic AI LUT owned by a previous AI recommended preset
  if (draft.preset.appliedAiLut) {
    draft.color.aiLutDataUrl = null;
    draft.color.aiLutIntensity = 0;
  }

  draft.preset.appliedColor = undefined;
  draft.preset.appliedHsl = undefined;
  draft.preset.appliedBw = undefined;
  draft.preset.appliedAiLut = undefined;
}

export function stripPresetBeautyFromRecipe(draft: EditRecipe): void {
  const prevBeauty = draft.preset.appliedBeauty;
  if (!prevBeauty) return;
  for (const [field, delta] of Object.entries(prevBeauty) as Array<[PresetBeautyKey, number | undefined]>) {
    if (!delta) continue;
    const cur = getBeautyVal(draft.portrait.global, field);
    setBeautyVal(draft.portrait.global, field, cur - delta);
  }
  draft.preset.appliedBeauty = undefined;
}

/**
 * Mutating (Immer-friendly): sync `preset` at `intensity` (0..100) directly into `draft.color`
 * and `draft.portrait.global`, preserving user manual adjustments (Option A).
 * Pass `preset = null` to revert back to 原图 (removing only preset contributions).
 */
export function syncPresetSlidersToRecipe(
  draft: EditRecipe,
  preset: PresetItem | null,
  intensity: number,
  stats?: ImageStatsLike | null
): void {
  // 1. Recover the user's manual baseline by subtracting any previously synced preset deltas
  stripPresetColorFromRecipe(draft);
  stripPresetBeautyFromRecipe(draft);

  const clampedIntensity = Math.max(0, Math.min(100, Math.round(intensity)));
  if (!preset) {
    draft.preset = {
      id: null,
      name: null,
      intensity: 0,
      scope: 'all',
    };
    return;
  }

  const t = clampedIntensity / 100;
  const appliedColor: Partial<Record<PresetNumericColorKey, number>> = {};
  const appliedHsl: Partial<Record<HslColor, Partial<HslChannelVal>>> = {};
  const appliedBeauty: PresetBeautyOffsets = {};
  let appliedBw = false;
  let appliedAiLut = false;

  if (t > 0) {
    // 2. Apply scaled color offsets (adaptive base + preset tone) directly onto recipe.color
    const colorOffsets = resolvePresetColorOffsets(preset, stats);
    for (const [k, rawDelta] of Object.entries(colorOffsets)) {
      if (!rawDelta) continue;
      const key = k as PresetNumericColorKey;
      const range = NUMERIC_RANGES[key];
      if (!range) continue;
      const baseVal = Number(draft.color[key] ?? 0);
      const nextVal = roundColorVal(key, clamp(baseVal + rawDelta * t, range));
      const actualDelta = roundColorVal(key, nextVal - baseVal);
      draft.color[key] = nextVal;
      if (Math.abs(actualDelta) > 1e-4) {
        appliedColor[key] = actualDelta;
      }
    }

    // 3. Apply scaled HSL offsets directly onto recipe.color.hsl
    if (preset.color.hsl) {
      for (const ch of HSL_COLORS) {
        const d = preset.color.hsl[ch];
        if (!d) continue;
        const cur = draft.color.hsl[ch];
        const nextH = Math.round(clamp(cur.h + (d.h ?? 0) * t, [-100, 100]));
        const nextS = Math.round(clamp(cur.s + (d.s ?? 0) * t, [-100, 100]));
        const nextL = Math.round(clamp(cur.l + (d.l ?? 0) * t, [-100, 100]));
        const dh = nextH - cur.h;
        const ds = nextS - cur.s;
        const dl = nextL - cur.l;
        draft.color.hsl[ch] = { h: nextH, s: nextS, l: nextL };
        if (dh !== 0 || ds !== 0 || dl !== 0) {
          appliedHsl[ch] = { h: dh, s: ds, l: dl };
        }
      }
    }

    // 4. Monochrome & 3D LUT strip (dynamic AI neural LUT or static shipped LUT)
    if (preset.color.bw && !draft.color.bw) {
      draft.color.bw = true;
      appliedBw = true;
    }
    if (preset.aiLutDataUrl) {
      draft.color.aiLutDataUrl = preset.aiLutDataUrl;
      draft.color.aiLutIntensity = Math.round(clamp((preset.lutIntensity ?? 100) * t, [0, 100]));
      appliedAiLut = true;
    } else {
      const lutUrl = preset.lutStyleId ? getLutStripForStyle(preset.lutStyleId) : null;
      if (preset.lutStyleId && lutUrl) {
        draft.color.lutId = preset.lutStyleId;
        draft.color.lutName = preset.name;
        draft.color.lutDataUrl = lutUrl;
        draft.color.lutIntensity = Math.round(clamp((preset.lutIntensity ?? 100) * t, [0, 100]));
      }
    }

    // 5. Apply curated beauty offsets directly onto recipe.portrait.global (links 美颜 tab sliders!)
    const beautyOffsets = resolvePresetBeauty(preset);
    for (const [k, rawDelta] of Object.entries(beautyOffsets)) {
      if (!rawDelta) continue;
      const field = k as PresetBeautyKey;
      const baseVal = getBeautyVal(draft.portrait.global, field);
      const nextVal = Math.round(clamp(baseVal + rawDelta * t, [0, 100]));
      const actualDelta = nextVal - baseVal;
      setBeautyVal(draft.portrait.global, field, nextVal);
      if (actualDelta !== 0) {
        appliedBeauty[field] = actualDelta;
      }
    }
  }

  draft.preset = {
    id: preset.id,
    name: preset.name,
    intensity: clampedIntensity,
    scope: preset.scope ?? 'all',
    appliedColor,
    appliedHsl: Object.keys(appliedHsl).length > 0 ? appliedHsl : undefined,
    appliedBeauty,
    appliedBw,
    appliedAiLut: appliedAiLut ? true : undefined,
  };
}

/** Combine preset color (already intensity-blended) with user deltas relative to defaults (legacy path). */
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
  if (user.aiLutDataUrl) {
    out.aiLutDataUrl = user.aiLutDataUrl;
    out.aiLutIntensity = user.aiLutIntensity ?? 100;
  }
  return out;
}

let cacheKey: { color: ColorSettings; presetId: string; intensity: number; stats: unknown } | null = null;
let cacheValue: ColorSettings | null = null;

/** Recipe actually sent to the engine (preview, thumbnails, export). */
export function composeRenderRecipe(recipe: EditRecipe, stats?: ImageStatsLike | null): EditRecipe {
  // Linked presets have ALREADY written their exact color/LUT/beauty values directly onto
  // `recipe.color` and `recipe.portrait.global`, so return `recipe` directly (no double-apply!).
  if (hasLinkedPresetSnapshot(recipe.preset)) {
    return recipe;
  }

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
