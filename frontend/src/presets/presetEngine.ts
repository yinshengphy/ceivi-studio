/**
 * Ceivi Studio (曦微影像) — Preset Application, Intensity Interpolation & Share-Code Engine
 *
 * Exports (contract aligned with `useEditorStore.ts` & `ui-workspace`):
 *   - BUILTIN_PRESETS
 *   - PRESET_CATEGORIES
 *   - applyPresetToRecipe(currentRecipe, preset, intensity, scope?)
 *   - createCustomPresetFromRecipe(name, recipe, scope?)
 *   - encodePresetShareCode(preset)
 *   - decodePresetShareCode(code)
 *   - getLutStripForStyle(lutStyleId)
 */

import {
  HSL_COLORS,
  createDefaultBodyBgSettings,
  createDefaultColorSettings,
  createDefaultCurve,
  createDefaultPortraitSettings,
  deepClone,
  type BodyBgSettings,
  type ColorSettings,
  type CurvePoint,
  type DeepPartial,
  type EditRecipe,
  type PortraitSettings,
  type PresetCategory,
  type PresetItem,
  type PresetScope,
} from '../types/recipe';
import { BUILTIN_PRESETS, PRESET_CATEGORIES } from './builtinPresets';
import { getLutStripForStyle, isLutStyleId } from './lutBakery';
import { base64ToUint8Array, uint8ArrayToBase64 } from './pngEncode';

export { BUILTIN_PRESETS, PRESET_CATEGORIES, getLutStripForStyle };

export const SHARE_CODE_PREFIX = 'CEIVI-V1:';

const VALID_SCOPES: ReadonlySet<PresetScope> = new Set([
  'all',
  'color',
  'portrait',
  'bodyBg',
]);

const VALID_CATEGORIES: ReadonlySet<PresetCategory> = new Set([
  'all_in_one',
  'beauty',
  'film',
  'style',
  'commercial',
  'custom',
]);

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpInt(baseVal: number, targetVal: number, t: number): number {
  return Math.round(lerp(baseVal, targetVal, t));
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function evalPiecewiseCurve(points: CurvePoint[], x: number): number {
  if (points.length === 0) return x;
  if (x <= points[0].x) return points[0].y;
  const last = points[points.length - 1];
  if (x >= last.x) return last.y;
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    if (x >= a.x && x <= b.x) {
      const span = b.x - a.x;
      const frac = span > 1e-6 ? (x - a.x) / span : 0;
      return a.y + (b.y - a.y) * frac;
    }
  }
  return x;
}

function interpolateCurve(
  basePoints: CurvePoint[],
  targetPoints: CurvePoint[] | undefined,
  t: number,
): CurvePoint[] {
  if (t <= 0) {
    return deepClone(basePoints);
  }
  const target = targetPoints && targetPoints.length >= 2 ? targetPoints : createDefaultCurve();
  if (t >= 1) {
    return target.map((pt) => ({
      x: round3(clamp(pt.x, 0, 1)),
      y: round3(clamp(pt.y, 0, 1)),
    }));
  }
  // If target is identity but base had custom points, blend base back toward identity
  if (!targetPoints || targetPoints.length < 2) {
    return basePoints.map((pt) => {
      const x = round3(clamp(pt.x, 0, 1));
      const y = round3(clamp(lerp(pt.y, x, t), 0, 1));
      return { x, y };
    });
  }
  return target.map((pt) => {
    const x = round3(clamp(pt.x, 0, 1));
    const yBase = evalPiecewiseCurve(basePoints, x);
    const y = round3(clamp(lerp(yBase, pt.y, t), 0, 1));
    return { x, y };
  });
}

function interpolateColor(
  base: ColorSettings,
  patch: DeepPartial<ColorSettings> | undefined,
  preset: PresetItem,
  t: number,
): ColorSettings {
  if (t <= 0) {
    return deepClone(base);
  }

  const def = createDefaultColorSettings();
  const next = deepClone(base);

  const targetVal = <K extends keyof ColorSettings>(key: K): ColorSettings[K] =>
    patch?.[key] !== undefined ? (patch[key] as ColorSettings[K]) : def[key];

  next.wbPreset = targetVal('wbPreset');
  next.temp = lerpInt(base.temp, targetVal('temp'), t);
  next.tint = lerpInt(base.tint, targetVal('tint'), t);
  next.exposure = round2(clamp(lerp(base.exposure, targetVal('exposure'), t), -3, 3));
  next.brightness = lerpInt(base.brightness, targetVal('brightness'), t);
  next.contrast = lerpInt(base.contrast, targetVal('contrast'), t);
  next.highlights = lerpInt(base.highlights, targetVal('highlights'), t);
  next.shadows = lerpInt(base.shadows, targetVal('shadows'), t);
  next.whites = lerpInt(base.whites, targetVal('whites'), t);
  next.blacks = lerpInt(base.blacks, targetVal('blacks'), t);
  next.clarity = lerpInt(base.clarity, targetVal('clarity'), t);
  next.dehaze = lerpInt(base.dehaze, targetVal('dehaze'), t);
  next.vibrance = lerpInt(base.vibrance, targetVal('vibrance'), t);
  next.saturation = lerpInt(base.saturation, targetVal('saturation'), t);

  // Tone Curves
  next.curve = {
    rgb: interpolateCurve(base.curve.rgb, patch?.curve?.rgb as CurvePoint[] | undefined, t),
    r: interpolateCurve(base.curve.r, patch?.curve?.r as CurvePoint[] | undefined, t),
    g: interpolateCurve(base.curve.g, patch?.curve?.g as CurvePoint[] | undefined, t),
    b: interpolateCurve(base.curve.b, patch?.curve?.b as CurvePoint[] | undefined, t),
  };

  // 8-Color HSL
  for (const ch of HSL_COLORS) {
    const bCh = base.hsl[ch];
    const pCh = patch?.hsl?.[ch];
    next.hsl[ch] = {
      h: lerpInt(bCh.h, pCh?.h ?? 0, t),
      s: lerpInt(bCh.s, pCh?.s ?? 0, t),
      l: lerpInt(bCh.l, pCh?.l ?? 0, t),
    };
  }

  // B&W toggle
  next.bw = Boolean(patch?.bw);

  // 3-Way Color Grading (preserve target hue when target sat > 0, linearly scale sat & lum)
  const cgPatch = patch?.colorGrading;
  for (const zone of ['shadows', 'midtones', 'highlights'] as const) {
    const bWheel = base.colorGrading[zone];
    const pWheel = cgPatch?.[zone];
    const targetSat = pWheel?.sat ?? 0;
    const targetLum = pWheel?.lum ?? 0;
    const targetHue = targetSat > 0 ? (pWheel?.hue ?? bWheel.hue) : bWheel.hue;
    next.colorGrading[zone] = {
      hue: targetHue,
      sat: lerpInt(bWheel.sat, targetSat, t),
      lum: lerpInt(bWheel.lum, targetLum, t),
    };
  }
  next.colorGrading.balance = lerpInt(base.colorGrading.balance, cgPatch?.balance ?? 0, t);

  // Detail & Film Effects
  next.sharpen = lerpInt(base.sharpen, targetVal('sharpen'), t);
  next.aiDenoise = lerpInt(base.aiDenoise, targetVal('aiDenoise'), t);
  next.grain = lerpInt(base.grain, targetVal('grain'), t);
  next.vignette = lerpInt(base.vignette, targetVal('vignette'), t);

  // 3D LUT resolution & intensity scaling
  const resolvedStyleId =
    preset.lutStyleId ||
    (patch?.lutId && isLutStyleId(patch.lutId) ? patch.lutId : undefined);

  if (resolvedStyleId) {
    const baked = getLutStripForStyle(resolvedStyleId);
    next.lutId = resolvedStyleId;
    next.lutName = patch?.lutName ?? preset.name;
    next.lutDataUrl = baked;
    const targetLutInt = patch?.lutIntensity ?? 85;
    next.lutIntensity = Math.round(targetLutInt * t);
  } else if (patch?.lutDataUrl) {
    next.lutId = patch.lutId ?? preset.id;
    next.lutName = patch.lutName ?? preset.name;
    next.lutDataUrl = patch.lutDataUrl;
    const targetLutInt = patch.lutIntensity ?? 85;
    next.lutIntensity = Math.round(targetLutInt * t);
  } else if (t < 1 && base.lutDataUrl) {
    // Gracefully fade out pre-existing base LUT as non-LUT preset reaches 100%
    next.lutId = base.lutId;
    next.lutName = base.lutName;
    next.lutDataUrl = base.lutDataUrl;
    next.lutIntensity = Math.round(base.lutIntensity * (1 - t));
  } else {
    next.lutId = null;
    next.lutName = null;
    next.lutDataUrl = null;
    next.lutIntensity = 0;
  }

  // Color Match
  if (patch?.colorMatch?.lutDataUrl) {
    next.colorMatch = {
      refId: patch.colorMatch.refId ?? null,
      refName: patch.colorMatch.refName ?? null,
      intensity: Math.round((patch.colorMatch.intensity ?? 100) * t),
      skinProtect: patch.colorMatch.skinProtect ?? def.colorMatch.skinProtect,
      lutDataUrl: patch.colorMatch.lutDataUrl,
    };
  } else if (t >= 1) {
    next.colorMatch = deepClone(def.colorMatch);
  } else if (base.colorMatch.lutDataUrl) {
    next.colorMatch = {
      ...deepClone(base.colorMatch),
      intensity: Math.round(base.colorMatch.intensity * (1 - t)),
    };
  }

  return next;
}

function interpolatePortrait(
  base: PortraitSettings,
  patch: DeepPartial<PortraitSettings>,
  t: number,
): PortraitSettings {
  if (t <= 0) {
    return deepClone(base);
  }

  const def = createDefaultPortraitSettings();
  const next = deepClone(base);

  const bPatch = patch.blemish;
  next.blemish.acne = lerpInt(base.blemish.acne, bPatch?.acne ?? def.blemish.acne, t);
  next.blemish.darkCircles = lerpInt(base.blemish.darkCircles, bPatch?.darkCircles ?? def.blemish.darkCircles, t);
  next.blemish.nasolabial = lerpInt(base.blemish.nasolabial, bPatch?.nasolabial ?? def.blemish.nasolabial, t);
  next.blemish.foreheadLines = lerpInt(base.blemish.foreheadLines, bPatch?.foreheadLines ?? def.blemish.foreheadLines, t);
  next.blemish.crowsFeet = lerpInt(base.blemish.crowsFeet, bPatch?.crowsFeet ?? def.blemish.crowsFeet, t);
  next.blemish.neckLines = lerpInt(base.blemish.neckLines, bPatch?.neckLines ?? def.blemish.neckLines, t);
  next.blemish.oilShine = lerpInt(base.blemish.oilShine, bPatch?.oilShine ?? def.blemish.oilShine, t);
  next.blemish.doubleChin = lerpInt(base.blemish.doubleChin, bPatch?.doubleChin ?? def.blemish.doubleChin, t);

  const sPatch = patch.skin;
  next.skin.neutralGray = lerpInt(base.skin.neutralGray, sPatch?.neutralGray ?? def.skin.neutralGray, t);
  next.skin.smooth = lerpInt(base.skin.smooth, sPatch?.smooth ?? def.skin.smooth, t);
  next.skin.skin3D = lerpInt(base.skin.skin3D, sPatch?.skin3D ?? def.skin.skin3D, t);
  next.skin.texturePreserve = lerpInt(base.skin.texturePreserve, sPatch?.texturePreserve ?? def.skin.texturePreserve, t);
  next.skin.toneUnify = lerpInt(base.skin.toneUnify, sPatch?.toneUnify ?? def.skin.toneUnify, t);
  next.skin.whiten = lerpInt(base.skin.whiten, sPatch?.whiten ?? def.skin.whiten, t);
  next.skin.clarity = lerpInt(base.skin.clarity, sPatch?.clarity ?? def.skin.clarity, t);
  next.skin.rosy = lerpInt(base.skin.rosy, sPatch?.rosy ?? def.skin.rosy, t);
  next.skin.warmth = lerpInt(base.skin.warmth, sPatch?.warmth ?? def.skin.warmth, t);

  const lPatch = patch.liquify;
  next.liquify.autoSlim = lerpInt(base.liquify.autoSlim, lPatch?.autoSlim ?? def.liquify.autoSlim, t);
  next.liquify.slimFace = lerpInt(base.liquify.slimFace, lPatch?.slimFace ?? def.liquify.slimFace, t);
  next.liquify.narrowFace = lerpInt(base.liquify.narrowFace, lPatch?.narrowFace ?? def.liquify.narrowFace, t);
  next.liquify.smallFace = lerpInt(base.liquify.smallFace, lPatch?.smallFace ?? def.liquify.smallFace, t);
  next.liquify.jawline = lerpInt(base.liquify.jawline, lPatch?.jawline ?? def.liquify.jawline, t);
  next.liquify.chinLength = lerpInt(base.liquify.chinLength, lPatch?.chinLength ?? def.liquify.chinLength, t);
  next.liquify.cheekbone = lerpInt(base.liquify.cheekbone, lPatch?.cheekbone ?? def.liquify.cheekbone, t);
  next.liquify.temple = lerpInt(base.liquify.temple, lPatch?.temple ?? def.liquify.temple, t);
  next.liquify.forehead = lerpInt(base.liquify.forehead, lPatch?.forehead ?? def.liquify.forehead, t);
  next.liquify.bigEyes = lerpInt(base.liquify.bigEyes, lPatch?.bigEyes ?? def.liquify.bigEyes, t);
  next.liquify.eyeDistance = lerpInt(base.liquify.eyeDistance, lPatch?.eyeDistance ?? def.liquify.eyeDistance, t);
  next.liquify.eyeTilt = lerpInt(base.liquify.eyeTilt, lPatch?.eyeTilt ?? def.liquify.eyeTilt, t);
  next.liquify.lowerEyelid = lerpInt(base.liquify.lowerEyelid, lPatch?.lowerEyelid ?? def.liquify.lowerEyelid, t);
  next.liquify.slimNose = lerpInt(base.liquify.slimNose, lPatch?.slimNose ?? def.liquify.slimNose, t);
  next.liquify.noseWing = lerpInt(base.liquify.noseWing, lPatch?.noseWing ?? def.liquify.noseWing, t);
  next.liquify.noseTip = lerpInt(base.liquify.noseTip, lPatch?.noseTip ?? def.liquify.noseTip, t);
  next.liquify.smile = lerpInt(base.liquify.smile, lPatch?.smile ?? def.liquify.smile, t);
  next.liquify.mouthWidth = lerpInt(base.liquify.mouthWidth, lPatch?.mouthWidth ?? def.liquify.mouthWidth, t);
  next.liquify.lipPlump = lerpInt(base.liquify.lipPlump, lPatch?.lipPlump ?? def.liquify.lipPlump, t);

  const etPatch = patch.eyesTeeth;
  next.eyesTeeth.eyeBright = lerpInt(base.eyesTeeth.eyeBright, etPatch?.eyeBright ?? def.eyesTeeth.eyeBright, t);
  next.eyesTeeth.catchlight = lerpInt(base.eyesTeeth.catchlight, etPatch?.catchlight ?? def.eyesTeeth.catchlight, t);
  next.eyesTeeth.removeRedVein = lerpInt(base.eyesTeeth.removeRedVein, etPatch?.removeRedVein ?? def.eyesTeeth.removeRedVein, t);
  next.eyesTeeth.teethWhiten = lerpInt(base.eyesTeeth.teethWhiten, etPatch?.teethWhiten ?? def.eyesTeeth.teethWhiten, t);
  next.eyesTeeth.teethClean = lerpInt(base.eyesTeeth.teethClean, etPatch?.teethClean ?? def.eyesTeeth.teethClean, t);

  const mPatch = patch.makeup;
  next.makeup.presetId = mPatch?.presetId ?? null;
  next.makeup.lipstick = lerpInt(base.makeup.lipstick, mPatch?.lipstick ?? def.makeup.lipstick, t);
  next.makeup.lipstickColor = mPatch?.lipstickColor ?? def.makeup.lipstickColor;
  next.makeup.lipstickFinish = mPatch?.lipstickFinish ?? def.makeup.lipstickFinish;
  next.makeup.blush = lerpInt(base.makeup.blush, mPatch?.blush ?? def.makeup.blush, t);
  next.makeup.blushColor = mPatch?.blushColor ?? def.makeup.blushColor;
  next.makeup.contour = lerpInt(base.makeup.contour, mPatch?.contour ?? def.makeup.contour, t);
  next.makeup.highlight = lerpInt(base.makeup.highlight, mPatch?.highlight ?? def.makeup.highlight, t);
  next.makeup.eyeshadow = lerpInt(base.makeup.eyeshadow, mPatch?.eyeshadow ?? def.makeup.eyeshadow, t);
  next.makeup.eyeliner = lerpInt(base.makeup.eyeliner, mPatch?.eyeliner ?? def.makeup.eyeliner, t);
  next.makeup.eyebrow = lerpInt(base.makeup.eyebrow, mPatch?.eyebrow ?? def.makeup.eyebrow, t);

  const hPatch = patch.hair;
  next.hair.crownVolume = lerpInt(base.hair.crownVolume, hPatch?.crownVolume ?? def.hair.crownVolume, t);
  next.hair.hairlineFill = lerpInt(base.hair.hairlineFill, hPatch?.hairlineFill ?? def.hair.hairlineFill, t);
  next.hair.glossySmooth = lerpInt(base.hair.glossySmooth, hPatch?.glossySmooth ?? def.hair.glossySmooth, t);

  return next;
}

function interpolateBodyBg(
  base: BodyBgSettings,
  patch: DeepPartial<BodyBgSettings>,
  t: number,
): BodyBgSettings {
  if (t <= 0) {
    return deepClone(base);
  }

  const def = createDefaultBodyBgSettings();
  const next = deepClone(base);

  const bPatch = patch.body;
  next.body.autoShape = lerpInt(base.body.autoShape, bPatch?.autoShape ?? def.body.autoShape, t);
  next.body.slimBody = lerpInt(base.body.slimBody, bPatch?.slimBody ?? def.body.slimBody, t);
  next.body.longLegs = lerpInt(base.body.longLegs, bPatch?.longLegs ?? def.body.longLegs, t);
  next.body.slimWaist = lerpInt(base.body.slimWaist, bPatch?.slimWaist ?? def.body.slimWaist, t);
  next.body.slimArms = lerpInt(base.body.slimArms, bPatch?.slimArms ?? def.body.slimArms, t);
  next.body.smallHead = lerpInt(base.body.smallHead, bPatch?.smallHead ?? def.body.smallHead, t);
  next.body.swanNeck = lerpInt(base.body.swanNeck, bPatch?.swanNeck ?? def.body.swanNeck, t);
  next.body.bgProtect = bPatch?.bgProtect ?? def.body.bgProtect;

  const cPatch = patch.clothing;
  next.clothing.dewrinkle = lerpInt(base.clothing.dewrinkle, cPatch?.dewrinkle ?? def.clothing.dewrinkle, t);
  next.clothing.textureProtect = lerpInt(base.clothing.textureProtect, cPatch?.textureProtect ?? def.clothing.textureProtect, t);

  const bgPatch = patch.background;
  next.background.mode = bgPatch?.mode ?? def.background.mode;
  next.background.solidColor = bgPatch?.solidColor ?? def.background.solidColor;
  next.background.presetBgId = bgPatch?.presetBgId ?? null;
  next.background.customBgUrl = bgPatch?.customBgUrl ?? null;
  next.background.edgeFeather = lerpInt(base.background.edgeFeather, bgPatch?.edgeFeather ?? def.background.edgeFeather, t);
  next.background.decontaminate = lerpInt(base.background.decontaminate, bgPatch?.decontaminate ?? def.background.decontaminate, t);
  next.background.colorMatch = lerpInt(base.background.colorMatch, bgPatch?.colorMatch ?? def.background.colorMatch, t);
  next.background.pureBgClean = lerpInt(base.background.pureBgClean, bgPatch?.pureBgClean ?? def.background.pureBgClean, t);
  next.background.bokehBlur = lerpInt(base.background.bokehBlur, bgPatch?.bokehBlur ?? def.background.bokehBlur, t);
  next.background.bokehStyle = bgPatch?.bokehStyle ?? def.background.bokehStyle;

  const rlPatch = patch.relight;
  next.relight.intensity = lerpInt(base.relight.intensity, rlPatch?.intensity ?? def.relight.intensity, t);
  next.relight.angle = rlPatch?.angle ?? def.relight.angle;
  next.relight.warmth = lerpInt(base.relight.warmth, rlPatch?.warmth ?? def.relight.warmth, t);

  const enPatch = patch.enhance;
  next.enhance.denoise = lerpInt(base.enhance.denoise, enPatch?.denoise ?? def.enhance.denoise, t);
  next.enhance.detail = lerpInt(base.enhance.detail, enPatch?.detail ?? def.enhance.detail, t);

  return next;
}

/**
 * Applies a preset to `currentRecipe` with real-time intensity (0–100) and scope isolation.
 *
 * Guarantees:
 *   - Immutable: never mutates `currentRecipe` or `preset`.
 *   - Scope isolation: selecting `'color'` NEVER alters portrait/bodyBg;
 *     selecting `'portrait'` NEVER alters color/bodyBg; selecting `'bodyBg'` NEVER alters color/portrait.
 *   - Preserves user `geometry` (crop/rotation/flip), `localMasks`, `portrait.activeFaceId`,
 *     `portrait.faceOverrides`, and `manual` strokes/masks.
 *   - Smooth linear blending from `currentRecipe` (0%) to preset target (100%).
 */
export function applyPresetToRecipe(
  currentRecipe: EditRecipe,
  preset: PresetItem,
  intensity = 100,
  scope?: PresetScope,
): EditRecipe {
  const next = deepClone(currentRecipe);
  const clampedIntensity = clamp(Number.isFinite(intensity) ? intensity : 100, 0, 100);
  const t = clampedIntensity / 100;
  const requestedScope: PresetScope = scope ?? preset.scope ?? 'all';

  const hasColorPatch =
    Boolean(preset.recipePatch.color) || Boolean(preset.lutStyleId);
  const hasPortraitPatch = Boolean(preset.recipePatch.portrait?.global);
  const hasBodyBgPatch = Boolean(preset.recipePatch.bodyBg);

  const shouldApplyColor =
    hasColorPatch &&
    (requestedScope === 'color' ||
      (requestedScope === 'all' &&
        (preset.scope === 'all' || preset.scope === 'color')));

  const shouldApplyPortrait =
    hasPortraitPatch &&
    (requestedScope === 'portrait' ||
      (requestedScope === 'all' &&
        (preset.scope === 'all' || preset.scope === 'portrait')));

  const shouldApplyBodyBg =
    hasBodyBgPatch &&
    (requestedScope === 'bodyBg' ||
      (requestedScope === 'all' &&
        (preset.scope === 'all' || preset.scope === 'bodyBg')));

  if (shouldApplyColor) {
    next.color = interpolateColor(currentRecipe.color, preset.recipePatch.color, preset, t);
  }

  if (shouldApplyPortrait && preset.recipePatch.portrait?.global) {
    next.portrait.global = interpolatePortrait(
      currentRecipe.portrait.global,
      preset.recipePatch.portrait.global,
      t,
    );
  }

  if (shouldApplyBodyBg && preset.recipePatch.bodyBg) {
    next.bodyBg = interpolateBodyBg(
      currentRecipe.bodyBg,
      preset.recipePatch.bodyBg,
      t,
    );
  }

  next.preset = {
    id: preset.id,
    name: preset.name,
    intensity: Math.round(clampedIntensity),
    scope: requestedScope,
  };

  return next;
}

// ----------------------------------------------------------------------------
// Sparse Diff Extraction for Custom Presets
// ----------------------------------------------------------------------------

function isDefaultCurve(pts: CurvePoint[]): boolean {
  return (
    pts.length === 2 &&
    Math.abs(pts[0].x) < 1e-4 &&
    Math.abs(pts[0].y) < 1e-4 &&
    Math.abs(pts[1].x - 1) < 1e-4 &&
    Math.abs(pts[1].y - 1) < 1e-4
  );
}

function diffPlainSection<T extends Record<string, unknown>>(
  current: T,
  defaults: T,
): Partial<T> | undefined {
  const out: Partial<T> = {};
  let changed = false;
  for (const key of Object.keys(defaults) as Array<keyof T>) {
    if (current[key] !== defaults[key]) {
      out[key] = current[key];
      changed = true;
    }
  }
  return changed ? out : undefined;
}

function extractColorDiff(color: ColorSettings): {
  patch?: DeepPartial<ColorSettings>;
  lutStyleId?: string;
} {
  const def = createDefaultColorSettings();
  const patch: DeepPartial<ColorSettings> = {};
  let changed = false;
  let lutStyleId: string | undefined;

  const simpleKeys: Array<
    | 'wbPreset'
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
    | 'bw'
    | 'sharpen'
    | 'aiDenoise'
    | 'grain'
    | 'vignette'
  > = [
    'wbPreset',
    'temp',
    'tint',
    'exposure',
    'brightness',
    'contrast',
    'highlights',
    'shadows',
    'whites',
    'blacks',
    'clarity',
    'dehaze',
    'vibrance',
    'saturation',
    'bw',
    'sharpen',
    'aiDenoise',
    'grain',
    'vignette',
  ];

  for (const k of simpleKeys) {
    if (color[k] !== def[k]) {
      (patch as Record<string, unknown>)[k] = color[k];
      changed = true;
    }
  }

  // Curves
  const curveDiff: NonNullable<DeepPartial<ColorSettings>['curve']> = {};
  let curveChanged = false;
  for (const ch of ['rgb', 'r', 'g', 'b'] as const) {
    if (!isDefaultCurve(color.curve[ch])) {
      curveDiff[ch] = deepClone(color.curve[ch]);
      curveChanged = true;
    }
  }
  if (curveChanged) {
    patch.curve = curveDiff;
    changed = true;
  }

  // HSL
  const hslDiff: NonNullable<DeepPartial<ColorSettings>['hsl']> = {};
  let hslChanged = false;
  for (const ch of HSL_COLORS) {
    const val = color.hsl[ch];
    if (val.h !== 0 || val.s !== 0 || val.l !== 0) {
      hslDiff[ch] = { h: val.h, s: val.s, l: val.l };
      hslChanged = true;
    }
  }
  if (hslChanged) {
    patch.hsl = hslDiff;
    changed = true;
  }

  // Color Grading
  const cgDiff: NonNullable<DeepPartial<ColorSettings>['colorGrading']> = {};
  let cgChanged = false;
  for (const zone of ['shadows', 'midtones', 'highlights'] as const) {
    const w = color.colorGrading[zone];
    if (w.sat !== 0 || w.lum !== 0) {
      cgDiff[zone] = { hue: w.hue, sat: w.sat, lum: w.lum };
      cgChanged = true;
    }
  }
  if (color.colorGrading.balance !== 0) {
    cgDiff.balance = color.colorGrading.balance;
    cgChanged = true;
  }
  if (cgChanged) {
    patch.colorGrading = cgDiff;
    changed = true;
  }

  // 3D LUT
  if (color.lutId && isLutStyleId(color.lutId) && color.lutIntensity > 0) {
    lutStyleId = color.lutId;
    patch.lutId = color.lutId;
    patch.lutName = color.lutName;
    patch.lutIntensity = color.lutIntensity;
    changed = true;
  } else if (color.lutDataUrl && color.lutIntensity > 0) {
    patch.lutId = color.lutId;
    patch.lutName = color.lutName;
    patch.lutDataUrl = color.lutDataUrl;
    patch.lutIntensity = color.lutIntensity;
    changed = true;
  }

  return changed ? { patch, lutStyleId } : {};
}

function extractPortraitDiff(
  portrait: PortraitSettings,
): DeepPartial<PortraitSettings> | undefined {
  const def = createDefaultPortraitSettings();
  const patch: DeepPartial<PortraitSettings> = {};
  let changed = false;

  const blemish = diffPlainSection(
    portrait.blemish as unknown as Record<string, unknown>,
    def.blemish as unknown as Record<string, unknown>,
  );
  if (blemish) {
    patch.blemish = blemish;
    changed = true;
  }

  const skin = diffPlainSection(
    portrait.skin as unknown as Record<string, unknown>,
    def.skin as unknown as Record<string, unknown>,
  );
  if (skin) {
    patch.skin = skin;
    changed = true;
  }

  const liquify = diffPlainSection(
    portrait.liquify as unknown as Record<string, unknown>,
    def.liquify as unknown as Record<string, unknown>,
  );
  if (liquify) {
    patch.liquify = liquify;
    changed = true;
  }

  const eyesTeeth = diffPlainSection(
    portrait.eyesTeeth as unknown as Record<string, unknown>,
    def.eyesTeeth as unknown as Record<string, unknown>,
  );
  if (eyesTeeth) {
    patch.eyesTeeth = eyesTeeth;
    changed = true;
  }

  const makeup = diffPlainSection(
    portrait.makeup as unknown as Record<string, unknown>,
    def.makeup as unknown as Record<string, unknown>,
  );
  if (makeup) {
    patch.makeup = makeup;
    changed = true;
  }

  const hair = diffPlainSection(
    portrait.hair as unknown as Record<string, unknown>,
    def.hair as unknown as Record<string, unknown>,
  );
  if (hair) {
    patch.hair = hair;
    changed = true;
  }

  return changed ? patch : undefined;
}

function extractBodyBgDiff(
  bodyBg: BodyBgSettings,
): DeepPartial<BodyBgSettings> | undefined {
  const def = createDefaultBodyBgSettings();
  const patch: DeepPartial<BodyBgSettings> = {};
  let changed = false;

  const body = diffPlainSection(
    bodyBg.body as unknown as Record<string, unknown>,
    def.body as unknown as Record<string, unknown>,
  );
  if (body) {
    patch.body = body;
    changed = true;
  }

  const clothing = diffPlainSection(
    bodyBg.clothing as unknown as Record<string, unknown>,
    def.clothing as unknown as Record<string, unknown>,
  );
  if (clothing) {
    patch.clothing = clothing;
    changed = true;
  }

  const background = diffPlainSection(
    bodyBg.background as unknown as Record<string, unknown>,
    def.background as unknown as Record<string, unknown>,
  );
  if (background) {
    patch.background = background;
    changed = true;
  }

  const relight = diffPlainSection(
    bodyBg.relight as unknown as Record<string, unknown>,
    def.relight as unknown as Record<string, unknown>,
  );
  if (relight) {
    patch.relight = relight;
    changed = true;
  }

  const enhance = diffPlainSection(
    bodyBg.enhance as unknown as Record<string, unknown>,
    def.enhance as unknown as Record<string, unknown>,
  );
  if (enhance) {
    patch.enhance = enhance;
    changed = true;
  }

  return changed ? patch : undefined;
}

function buildCustomGradient(
  recipe: EditRecipe,
  scope: PresetScope,
): string {
  if (scope === 'portrait') {
    return 'linear-gradient(135deg, #F6D8CE 0%, #DF9B92 52%, #8C4E52 100%)';
  }
  if (scope === 'bodyBg') {
    if (recipe.bodyBg.background.mode === 'solid') {
      return `linear-gradient(135deg, ${recipe.bodyBg.background.solidColor} 0%, #334155 100%)`;
    }
    return 'linear-gradient(135deg, #D9C9F5 0%, #7C69B3 52%, #2C2747 100%)';
  }
  if (recipe.color.bw || recipe.color.lutId === 'ilford_hp5') {
    return 'linear-gradient(135deg, #E5E7EB 0%, #6B7280 52%, #18181B 100%)';
  }
  if (recipe.color.temp >= 10) {
    return 'linear-gradient(135deg, #F8D39B 0%, #CC7D49 52%, #572D1F 100%)';
  }
  if (recipe.color.temp <= -10) {
    return 'linear-gradient(135deg, #CBE3F7 0%, #5B8BB8 52%, #1D354D 100%)';
  }
  return 'linear-gradient(135deg, #F5A623 0%, #9E6E3B 52%, #23262C 100%)';
}

/**
 * Captures the user's current `EditRecipe` as a reusable custom `PresetItem`.
 */
export function createCustomPresetFromRecipe(
  name: string,
  recipe: EditRecipe,
  scope: PresetScope = 'all',
): PresetItem {
  const cleanName = name.trim() || '我的自定义预设';
  const recipePatch: DeepPartial<EditRecipe> = {};
  let lutStyleId: string | undefined;
  const parts: string[] = [];

  if (scope === 'all' || scope === 'color') {
    const c = extractColorDiff(recipe.color);
    if (c.patch) {
      recipePatch.color = c.patch;
      parts.push('调色');
    }
    if (c.lutStyleId) {
      lutStyleId = c.lutStyleId;
    }
  }

  if (scope === 'all' || scope === 'portrait') {
    const p = extractPortraitDiff(recipe.portrait.global);
    if (p) {
      recipePatch.portrait = { global: p };
      parts.push('人像');
    }
  }

  if (scope === 'all' || scope === 'bodyBg') {
    const b = extractBodyBgDiff(recipe.bodyBg);
    if (b) {
      recipePatch.bodyBg = b;
      parts.push('美型背景');
    }
  }

  const scopeBadgeMap: Record<PresetScope, string> = {
    all: '自定义全能',
    color: '自定义调色',
    portrait: '自定义美颜',
    bodyBg: '自定义美型',
  };

  return {
    id: `custom_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: cleanName,
    subtitle:
      parts.length > 0
        ? `自定义配方 · 含${parts.join(' / ')}`
        : '自定义配方 · 默认基准',
    category: 'custom',
    scope,
    tags: ['自定义', cleanName, ...parts],
    badge: scopeBadgeMap[scope],
    previewGradient: buildCustomGradient(recipe, scope),
    lutStyleId,
    recipePatch,
    isCustom: true,
    createdAt: Date.now(),
  };
}

// ----------------------------------------------------------------------------
// Preset Share Code Engine (`CEIVI-V1:<base64url>`, also decodes legacy `PIXCAKE-V1:`)
// ----------------------------------------------------------------------------

interface ShareCodePayloadV1 {
  v: 1;
  n: string;
  s: string;
  sc: PresetScope;
  c: PresetCategory;
  b?: string;
  g: string;
  l?: string;
  t?: string[];
  p: DeepPartial<EditRecipe>;
}

function toBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  return uint8ArrayToBase64(bytes)
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/g, '');
}

function fromBase64Url(b64url: string): string {
  let b64 = b64url.replace(/-/g, '+').replace(/_/g, '/');
  const pad = b64.length % 4;
  if (pad === 2) b64 += '==';
  else if (pad === 3) b64 += '=';
  else if (pad === 1) {
    throw new Error('口令编码长度非法');
  }
  const bytes = base64ToUint8Array(b64);
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

/**
 * Encodes a `PresetItem` into a compact Ceivi Studio share code (`CEIVI-V1:<base64url>`).
 * Built-in 3D LUT styles are referenced by `lutStyleId` to keep codes compact and crisp.
 */
export function encodePresetShareCode(preset: PresetItem): string {
  const strippedPatch = deepClone(preset.recipePatch);

  // Strip heavy base64 LUT PNG when lutStyleId can re-bake it identically
  const resolvedStyle =
    preset.lutStyleId ||
    (strippedPatch.color?.lutId && isLutStyleId(strippedPatch.color.lutId)
      ? strippedPatch.color.lutId
      : undefined);

  if (resolvedStyle && strippedPatch.color) {
    delete strippedPatch.color.lutDataUrl;
  }

  // Never serialize geometry or manual masks into share codes
  delete strippedPatch.geometry;
  delete strippedPatch.manual;

  const payload: ShareCodePayloadV1 = {
    v: 1,
    n: preset.name,
    s: preset.subtitle,
    sc: preset.scope,
    c: preset.category,
    g: preset.previewGradient,
    p: strippedPatch,
  };
  if (preset.badge) payload.b = preset.badge;
  if (resolvedStyle) payload.l = resolvedStyle;
  if (preset.tags && preset.tags.length > 0) payload.t = preset.tags.slice(0, 8);

  const json = JSON.stringify(payload);
  return `${SHARE_CODE_PREFIX}${toBase64Url(json)}`;
}

/**
 * Decodes a Ceivi Studio share code (`CEIVI-V1:<base64url>`) back into an importable `PresetItem`.
 */
export function decodePresetShareCode(code: string): PresetItem {
  if (!code || typeof code !== 'string') {
    throw new Error('请输入有效的预设分享口令');
  }

  const trimmed = code.trim();
  // Allow pasting from chat messages that wrap the code with text
  const match = /(?:CEIVI-V1|PIXCAKE-V1):([A-Za-z0-9_-]+)/.exec(trimmed);
  if (!match) {
    throw new Error('口令格式错误：必须以 CEIVI-V1: 开头');
  }

  let parsed: unknown;
  try {
    const json = fromBase64Url(match[1]);
    parsed = JSON.parse(json);
  } catch {
    throw new Error('口令解码失败：内容已损坏或不完整');
  }

  if (!parsed || typeof parsed !== 'object') {
    throw new Error('口令数据结构无效');
  }

  const obj = parsed as Partial<ShareCodePayloadV1>;
  if (obj.v !== 1 || typeof obj.n !== 'string' || !obj.p || typeof obj.p !== 'object') {
    throw new Error('不支持的口令版本或缺少配方内容');
  }

  const scope: PresetScope =
    obj.sc && VALID_SCOPES.has(obj.sc) ? obj.sc : 'all';
  const origCategory: PresetCategory =
    obj.c && VALID_CATEGORIES.has(obj.c) ? obj.c : 'custom';

  const recipePatch = deepClone(obj.p);
  delete recipePatch.geometry;
  delete recipePatch.manual;

  const lutStyleId =
    typeof obj.l === 'string' && isLutStyleId(obj.l) ? obj.l : undefined;

  return {
    id: `imported_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: obj.n.trim() || '口令导入预设',
    subtitle:
      typeof obj.s === 'string' && obj.s.trim()
        ? obj.s.trim()
        : `口令导入 · ${origCategory}`,
    category: 'custom',
    scope,
    tags: Array.isArray(obj.t)
      ? obj.t.filter((x): x is string => typeof x === 'string')
      : ['口令导入'],
    badge: typeof obj.b === 'string' && obj.b ? obj.b : '口令导入',
    previewGradient:
      typeof obj.g === 'string' && obj.g
        ? obj.g
        : 'linear-gradient(135deg, #F5A623 0%, #8C5A2B 52%, #23262C 100%)',
    lutStyleId,
    recipePatch,
    isCustom: true,
    createdAt: Date.now(),
  };
}
