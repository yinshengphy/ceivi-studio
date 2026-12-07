/**
 * Real Color-Science 33×33×33 3D LUT Bakery Engine (1089×33 PNG Strip).
 *
 * Coordinate convention (aligned with webgl-engine & ai-server):
 *   - Dimensions: width = 1089 (33 * 33), height = 33
 *   - Top-left origin: x = bIndex * 33 + rIndex, y = gIndex (y = 0 => G = 0)
 *   - Output pixels: sRGB 8-bit (R, G, B)
 *
 * Each LUT combines:
 *   1. Film characteristic tone curve (black lift, toe density, S-curve contrast, soft highlight shoulder)
 *   2. 3×3 dye-coupler RGB channel crosstalk matrix
 *   3. Selective hue-zone remapping (smooth cosine bell in HSL space: skin protection, foliage, sky, reds)
 *   4. Shadow / midtone / highlight split toning
 *   5. Optional panchromatic silver-halide monochrome conversion (Ilford HP5)
 *
 * Allocation-free inner loop keeps first bake < 10ms on CPU, with in-memory Map caching.
 */

import {
  LUT_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  encodeRgbaToPngDataUrl,
} from './pngEncode';

export const LUT_STYLE_IDS = [
  'fuji_nc',
  'fuji_cc',
  'kodak_portra400',
  'ricoh_gr_pos',
  'leica_m',
  'hasselblad_hncs',
  'wong_kar_wai',
  'cyber_neon',
  'morandi_forest',
  'california_sunset',
  'ilford_hp5',
  'guofeng_cyan',
] as const;

export type LutStyleId = (typeof LUT_STYLE_IDS)[number];

export const LUT_STYLE_LABELS: Record<LutStyleId, string> = {
  fuji_nc: '富士 Classic Neg (NC)',
  fuji_cc: '富士 Classic Chrome (CC)',
  kodak_portra400: '柯达 Portra 400',
  ricoh_gr_pos: '理光 GR 正片',
  leica_m: '徕卡高定德味',
  hasselblad_hncs: '哈苏自然色彩 (HNCS)',
  wong_kar_wai: '王家卫青橙电影',
  cyber_neon: '赛博霓虹夜景',
  morandi_forest: '莫兰迪暗调森系',
  california_sunset: '加州落日暖金',
  ilford_hp5: '黑白大师胶片 (HP5)',
  guofeng_cyan: '工笔画国风青绿',
};

export function isLutStyleId(value: string): value is LutStyleId {
  return (LUT_STYLE_IDS as readonly string[]).includes(value);
}

interface HueZoneShift {
  centerDeg: number; // 0..360
  widthDeg: number; // half-width of cosine bell
  dhDeg: number; // hue shift in degrees
  dsMul: number; // saturation multiplier at peak (e.g. 0.8 or 1.2)
  dlAdd: number; // lightness delta at peak (e.g. -0.05..+0.05)
}

interface FilmColorRecipe {
  // Tone curve parameters
  gamma: number; // midtone gamma (<1 brighter, >1 denser)
  contrast: number; // S-curve strength (1.0 = neutral, >1 punchier, <1 softer)
  pivot: number; // S-curve pivot (typically 0.45..0.52)
  blackLift: number; // matte film toe lift (0..0.06)
  shoulder: number; // highlight roll-off strength (0..0.35)
  whiteGain: number; // highlight ceiling (0.88..1.04)

  // 3×3 RGB dye-coupler crosstalk matrix (row-major 9 floats)
  matrix: readonly [
    number, number, number,
    number, number, number,
    number, number, number,
  ];

  // Global saturation / vibrance in HSL
  saturation: number; // multiplier
  vibrance: number; // boosts low-sat more than high-sat (-0.5..+0.5)

  // Selective hue zone shifts (foliage, sky, skin, reds, etc.)
  hueZones: readonly HueZoneShift[];

  // Split toning (shadow / midtone / highlight RGB offsets)
  shadowTint: readonly [number, number, number];
  midtoneTint: readonly [number, number, number];
  highlightTint: readonly [number, number, number];

  // Optional panchromatic B&W mode
  bwWeights?: readonly [number, number, number];
}

const IDENTITY_MATRIX: readonly [
  number, number, number,
  number, number, number,
  number, number, number,
] = [1, 0, 0, 0, 1, 0, 0, 0, 1];

const FILM_RECIPES: Record<LutStyleId, FilmColorRecipe> = {
  // 1. 富士 Classic Neg：经典青绿阴影 + 低饱和温暖肤色 + 柔和高光滚降
  fuji_nc: {
    gamma: 0.99,
    contrast: 1.24,
    pivot: 0.47,
    blackLift: 0.026,
    shoulder: 0.22,
    whiteGain: 0.97,
    matrix: [
      1.03, -0.02, -0.01,
      -0.02, 1.00, 0.02,
      -0.01, 0.04, 0.97,
    ],
    saturation: 0.90,
    vibrance: -0.04,
    hueZones: [
      // Foliage greens -> cool vintage teal-emerald, desaturated & deeper
      { centerDeg: 122, widthDeg: 46, dhDeg: 22, dsMul: 0.74, dlAdd: -0.045 },
      // Sky blues -> subtly cyan & restrained
      { centerDeg: 215, widthDeg: 38, dhDeg: -14, dsMul: 0.84, dlAdd: -0.015 },
      // Portrait skin orange -> warm low-sat creamy lift
      { centerDeg: 28, widthDeg: 24, dhDeg: -3, dsMul: 0.88, dlAdd: 0.026 },
      // Reds -> classic rich copper-crimson
      { centerDeg: 356, widthDeg: 22, dhDeg: 4, dsMul: 1.08, dlAdd: -0.025 },
    ],
    shadowTint: [-0.032, 0.018, 0.026],
    midtoneTint: [0.008, 0.003, -0.006],
    highlightTint: [0.024, 0.012, -0.020],
  },

  // 2. 富士 Classic Chrome：克制纪实低饱和 + 深沉阴影 + 微青高光
  fuji_cc: {
    gamma: 1.04,
    contrast: 1.28,
    pivot: 0.50,
    blackLift: 0.018,
    shoulder: 0.18,
    whiteGain: 0.96,
    matrix: [
      0.98, 0.02, 0.00,
      -0.01, 0.99, 0.02,
      0.01, 0.03, 0.96,
    ],
    saturation: 0.76,
    vibrance: -0.08,
    hueZones: [
      // Greens heavily muted for documentary look
      { centerDeg: 118, widthDeg: 48, dhDeg: 12, dsMul: 0.62, dlAdd: -0.04 },
      // Yellows muted slightly cool
      { centerDeg: 58, widthDeg: 28, dhDeg: -6, dsMul: 0.68, dlAdd: -0.015 },
      // Blues -> cool slate cyan
      { centerDeg: 212, widthDeg: 40, dhDeg: -12, dsMul: 0.74, dlAdd: -0.025 },
      // Skin preserved clean & natural
      { centerDeg: 26, widthDeg: 22, dhDeg: 2, dsMul: 0.94, dlAdd: 0.012 },
    ],
    shadowTint: [-0.018, -0.004, 0.018],
    midtoneTint: [-0.004, 0.002, 0.004],
    highlightTint: [-0.008, 0.008, 0.016],
  },

  // 3. 柯达 Portra 400：奶油暖调肤色 + 柔美粉橙中间调 + 通透阴影
  kodak_portra400: {
    gamma: 0.94,
    contrast: 1.09,
    pivot: 0.45,
    blackLift: 0.032,
    shoulder: 0.25,
    whiteGain: 0.985,
    matrix: [
      1.04, -0.01, -0.03,
      0.01, 1.00, -0.01,
      -0.02, 0.02, 1.00,
    ],
    saturation: 0.96,
    vibrance: 0.08,
    hueZones: [
      // Warm glowing peach-gold skin tones
      { centerDeg: 28, widthDeg: 26, dhDeg: -2, dsMul: 1.04, dlAdd: 0.034 },
      // Soft rose-pink reds
      { centerDeg: 355, widthDeg: 22, dhDeg: -4, dsMul: 0.96, dlAdd: 0.012 },
      // Soft pastel olive-warm greens
      { centerDeg: 115, widthDeg: 45, dhDeg: -8, dsMul: 0.80, dlAdd: 0.01 },
      // Airy pastel cyan-blue sky
      { centerDeg: 214, widthDeg: 36, dhDeg: -7, dsMul: 0.88, dlAdd: 0.022 },
    ],
    shadowTint: [0.012, 0.009, 0.005],
    midtoneTint: [0.024, 0.006, -0.014],
    highlightTint: [0.028, 0.018, -0.014],
  },

  // 4. 理光 GR 正片：硬朗高对比 + 浓郁暗部 + 高辨识度街头色
  ricoh_gr_pos: {
    gamma: 1.05,
    contrast: 1.42,
    pivot: 0.50,
    blackLift: 0.006,
    shoulder: 0.14,
    whiteGain: 1.01,
    matrix: [
      1.06, -0.04, -0.02,
      -0.02, 1.03, -0.01,
      -0.02, -0.02, 1.04,
    ],
    saturation: 1.15,
    vibrance: 0.12,
    hueZones: [
      // Deep punchy street blues -> slight cyan bite
      { centerDeg: 220, widthDeg: 40, dhDeg: -8, dsMul: 1.18, dlAdd: -0.055 },
      // Vivid crimson reds
      { centerDeg: 2, widthDeg: 24, dhDeg: -3, dsMul: 1.16, dlAdd: -0.035 },
      // Deep street greens
      { centerDeg: 125, widthDeg: 42, dhDeg: 10, dsMul: 0.92, dlAdd: -0.05 },
      // Skin controlled so faces don't turn overly orange
      { centerDeg: 28, widthDeg: 20, dhDeg: 0, dsMul: 0.90, dlAdd: 0.005 },
    ],
    shadowTint: [-0.022, -0.006, 0.024],
    midtoneTint: [0.002, 0.000, -0.002],
    highlightTint: [0.014, 0.009, -0.005],
  },

  // 5. 徕卡高定德味：通透立体明暗 + 沉稳暗调红蓝 + 纯净高光
  leica_m: {
    gamma: 1.02,
    contrast: 1.26,
    pivot: 0.49,
    blackLift: 0.004,
    shoulder: 0.20,
    whiteGain: 1.01,
    matrix: [
      1.03, -0.02, -0.01,
      -0.01, 1.01, 0.00,
      0.00, -0.01, 1.01,
    ],
    saturation: 0.98,
    vibrance: 0.05,
    hueZones: [
      // Deep noble burgundy reds
      { centerDeg: 356, widthDeg: 24, dhDeg: -4, dsMul: 1.12, dlAdd: -0.045 },
      // Deep Prussian blues
      { centerDeg: 222, widthDeg: 38, dhDeg: 4, dsMul: 1.10, dlAdd: -0.052 },
      // Restrained aristocratic olive greens
      { centerDeg: 112, widthDeg: 42, dhDeg: -4, dsMul: 0.80, dlAdd: -0.03 },
      // Clean dimensional skin tone
      { centerDeg: 27, widthDeg: 22, dhDeg: 1, dsMul: 0.96, dlAdd: 0.016 },
    ],
    shadowTint: [-0.014, -0.008, 0.014],
    midtoneTint: [0.004, 0.002, -0.002],
    highlightTint: [0.008, 0.006, 0.004],
  },

  // 6. 哈苏自然色彩 (HNCS)：自然精准人像肤色 + 宽广高光过渡
  hasselblad_hncs: {
    gamma: 0.97,
    contrast: 1.08,
    pivot: 0.48,
    blackLift: 0.010,
    shoulder: 0.30,
    whiteGain: 0.995,
    matrix: [
      1.01, -0.005, -0.005,
      0.005, 1.00, -0.005,
      -0.005, 0.005, 1.00,
    ],
    saturation: 0.99,
    vibrance: 0.06,
    hueZones: [
      // True medium-format skin: removes greenish-yellow cast, subtle luminosity
      { centerDeg: 28, widthDeg: 26, dhDeg: -2, dsMul: 0.98, dlAdd: 0.018 },
      // Clean yellow -> slight warm golden balance
      { centerDeg: 58, widthDeg: 24, dhDeg: -4, dsMul: 0.94, dlAdd: 0.006 },
      // Natural pure greens
      { centerDeg: 120, widthDeg: 42, dhDeg: -4, dsMul: 0.94, dlAdd: 0.005 },
      // True medium-format sky blue
      { centerDeg: 215, widthDeg: 38, dhDeg: -2, dsMul: 0.96, dlAdd: 0.005 },
    ],
    shadowTint: [-0.004, 0.000, 0.006],
    midtoneTint: [0.004, 0.002, -0.002],
    highlightTint: [0.005, 0.005, 0.003],
  },

  // 7. 王家卫青橙电影：复古胶片暗青阴影 + 琥珀暖橙高光
  wong_kar_wai: {
    gamma: 1.03,
    contrast: 1.32,
    pivot: 0.47,
    blackLift: 0.036,
    shoulder: 0.24,
    whiteGain: 0.96,
    matrix: [
      1.07, -0.03, -0.04,
      -0.03, 1.05, -0.02,
      -0.04, 0.08, 0.96,
    ],
    saturation: 1.06,
    vibrance: 0.06,
    hueZones: [
      // Neon-fluorescent jade greens
      { centerDeg: 128, widthDeg: 48, dhDeg: 18, dsMul: 1.14, dlAdd: -0.035 },
      // Blues pushed deeply into Hong Kong cinema cyan-teal
      { centerDeg: 218, widthDeg: 44, dhDeg: -24, dsMul: 1.08, dlAdd: -0.04 },
      // Reds -> warm nostalgic vermilion
      { centerDeg: 358, widthDeg: 25, dhDeg: 6, dsMul: 1.14, dlAdd: -0.015 },
      // Warm amber-honey midtones
      { centerDeg: 34, widthDeg: 26, dhDeg: 2, dsMul: 1.08, dlAdd: 0.018 },
    ],
    shadowTint: [-0.062, 0.040, 0.036],
    midtoneTint: [0.016, 0.014, -0.022],
    highlightTint: [0.068, 0.026, -0.058],
  },

  // 8. 赛博霓虹夜景：冷电蓝品红高反差 + 霓虹暗调
  cyber_neon: {
    gamma: 1.07,
    contrast: 1.40,
    pivot: 0.50,
    blackLift: 0.016,
    shoulder: 0.16,
    whiteGain: 1.02,
    matrix: [
      1.04, -0.06, 0.02,
      -0.03, 0.98, 0.05,
      0.04, 0.05, 1.08,
    ],
    saturation: 1.18,
    vibrance: 0.16,
    hueZones: [
      // Greens/yellows shifted toward electric cyan
      { centerDeg: 110, widthDeg: 52, dhDeg: 42, dsMul: 0.95, dlAdd: -0.03 },
      // Cyans & blues supercharged neon electric
      { centerDeg: 205, widthDeg: 45, dhDeg: 6, dsMul: 1.34, dlAdd: 0.015 },
      // Reds/magentas pushed toward vivid neon magenta-pink
      { centerDeg: 340, widthDeg: 38, dhDeg: -12, dsMul: 1.32, dlAdd: 0.01 },
      // Skin stays readable with subtle cool-magenta edge
      { centerDeg: 24, widthDeg: 20, dhDeg: -6, dsMul: 0.92, dlAdd: 0.012 },
    ],
    shadowTint: [-0.042, -0.012, 0.082],
    midtoneTint: [0.012, -0.016, 0.034],
    highlightTint: [0.046, -0.018, 0.056],
  },

  // 9. 莫兰迪暗调森系：沉稳墨绿暗部 + 低饱和高级灰
  morandi_forest: {
    gamma: 1.11,
    contrast: 1.16,
    pivot: 0.46,
    blackLift: 0.042,
    shoulder: 0.28,
    whiteGain: 0.91,
    matrix: [
      0.95, 0.03, 0.02,
      0.00, 0.99, 0.01,
      0.01, 0.03, 0.94,
    ],
    saturation: 0.66,
    vibrance: -0.10,
    hueZones: [
      // Deep muted pine / moss forest greens
      { centerDeg: 120, widthDeg: 50, dhDeg: 12, dsMul: 0.72, dlAdd: -0.085 },
      // Yellows -> muted antique brown-ochre
      { centerDeg: 56, widthDeg: 30, dhDeg: -16, dsMul: 0.60, dlAdd: -0.055 },
      // Blues -> misty charcoal-slate
      { centerDeg: 215, widthDeg: 40, dhDeg: -10, dsMul: 0.58, dlAdd: -0.04 },
      // Porcelain bright skin stands out against dark woods
      { centerDeg: 26, widthDeg: 24, dhDeg: -2, dsMul: 0.86, dlAdd: 0.032 },
    ],
    shadowTint: [-0.028, 0.018, 0.010],
    midtoneTint: [-0.008, 0.004, -0.002],
    highlightTint: [-0.008, -0.004, -0.006],
  },

  // 10. 加州落日暖金：浓郁焦糖金橙暖光氛围
  california_sunset: {
    gamma: 0.95,
    contrast: 1.18,
    pivot: 0.46,
    blackLift: 0.028,
    shoulder: 0.24,
    whiteGain: 0.99,
    matrix: [
      1.08, 0.02, -0.05,
      0.02, 1.00, -0.03,
      -0.04, -0.01, 0.90,
    ],
    saturation: 1.08,
    vibrance: 0.14,
    hueZones: [
      // Luminous honey-caramel oranges & yellows
      { centerDeg: 38, widthDeg: 34, dhDeg: -4, dsMul: 1.22, dlAdd: 0.028 },
      // Warm golden-olive foliage
      { centerDeg: 112, widthDeg: 44, dhDeg: -22, dsMul: 0.84, dlAdd: -0.01 },
      // Dreamy twilight teal-violet blues
      { centerDeg: 218, widthDeg: 42, dhDeg: -14, dsMul: 0.78, dlAdd: -0.015 },
    ],
    shadowTint: [0.028, -0.004, -0.022],
    midtoneTint: [0.048, 0.018, -0.042],
    highlightTint: [0.082, 0.034, -0.072],
  },

  // 11. 黑白大师高反差 (Ilford HP5)：经典银盐胶片黑白对比与微灰暗部
  ilford_hp5: {
    gamma: 1.01,
    contrast: 1.44,
    pivot: 0.48,
    blackLift: 0.036,
    shoulder: 0.22,
    whiteGain: 0.97,
    matrix: IDENTITY_MATRIX,
    saturation: 0.0,
    vibrance: 0.0,
    hueZones: [],
    shadowTint: [-0.002, 0.000, 0.004],
    midtoneTint: [0.005, 0.002, -0.004],
    highlightTint: [0.004, 0.002, -0.002],
    // Panchromatic red-luminous portrait weighting (smooths skin, deepens blue sky)
    bwWeights: [0.38, 0.48, 0.14],
  },

  // 12. 工笔画国风青绿：清雅靛青 + 素雅米白高光 + 柔和肤色
  guofeng_cyan: {
    gamma: 0.96,
    contrast: 0.96,
    pivot: 0.48,
    blackLift: 0.048,
    shoulder: 0.26,
    whiteGain: 0.94,
    matrix: [
      0.95, 0.03, 0.02,
      0.01, 1.00, 0.01,
      -0.02, 0.06, 0.96,
    ],
    saturation: 0.82,
    vibrance: -0.05,
    hueZones: [
      // Greens shifted into Gongbi malachite/celadon cyan-green
      { centerDeg: 132, widthDeg: 50, dhDeg: 26, dsMul: 0.90, dlAdd: -0.025 },
      // Blues shifted into antique mineral indigo-cyan
      { centerDeg: 215, widthDeg: 44, dhDeg: -18, dsMul: 0.88, dlAdd: -0.035 },
      // Reds softened into classical cinnabar/vermilion
      { centerDeg: 358, widthDeg: 24, dhDeg: 4, dsMul: 0.84, dlAdd: -0.01 },
      // Gentle ivory-porcelain skin
      { centerDeg: 28, widthDeg: 24, dhDeg: -2, dsMul: 0.82, dlAdd: 0.028 },
    ],
    shadowTint: [-0.030, 0.016, 0.028],
    midtoneTint: [0.006, 0.008, 0.002],
    highlightTint: [0.026, 0.020, -0.010],
  },
};

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Film characteristic S-curve with black toe lift and soft highlight shoulder roll-off.
 */
function applyFilmTone(x: number, recipe: FilmColorRecipe): number {
  // 1. Midtone gamma
  let y = Math.pow(clamp01(x), recipe.gamma);

  // 2. Smooth pivoted S-curve contrast
  const c = recipe.contrast;
  if (Math.abs(c - 1.0) > 1e-4) {
    const p = recipe.pivot;
    if (y < p) {
      const t = y / p;
      y = p * Math.pow(t, c);
    } else {
      const t = (1 - y) / (1 - p);
      y = 1 - (1 - p) * Math.pow(t, c);
    }
  }

  // 3. Soft highlight shoulder roll-off (prevents harsh digital clipping)
  if (recipe.shoulder > 0 && y > 0.65) {
    const over = (y - 0.65) / 0.35; // 0..1
    const rolled = over / (1 + recipe.shoulder * over * over);
    const norm = 1 / (1 + recipe.shoulder);
    y = 0.65 + 0.35 * (rolled / norm) * (1 - 0.08 * recipe.shoulder) + 0.35 * over * 0.08 * recipe.shoulder;
  }

  // 4. Black lift & highlight gain
  y = recipe.blackLift + y * (recipe.whiteGain - recipe.blackLift);
  return clamp01(y);
}

/**
 * Circular angular distance in degrees [0..180].
 */
function hueDistanceDeg(hDeg: number, centerDeg: number): number {
  let d = Math.abs(hDeg - centerDeg) % 360;
  if (d > 180) d = 360 - d;
  return d;
}

function hueToRgb(p: number, q: number, t: number): number {
  let tt = t;
  if (tt < 0) tt += 1;
  if (tt > 1) tt -= 1;
  if (tt < 1 / 6) return p + (q - p) * 6 * tt;
  if (tt < 0.5) return q;
  if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
  return p;
}

const TONE_LUT_STEPS = 1024;
const toneTableCache = new Map<FilmColorRecipe, Float32Array>();

function getToneTable(recipe: FilmColorRecipe): Float32Array {
  let tbl = toneTableCache.get(recipe);
  if (!tbl) {
    tbl = new Float32Array(TONE_LUT_STEPS + 1);
    for (let i = 0; i <= TONE_LUT_STEPS; i++) {
      tbl[i] = applyFilmTone(i / TONE_LUT_STEPS, recipe);
    }
    toneTableCache.set(recipe, tbl);
  }
  return tbl;
}

/**
 * Evaluates a single normalized sRGB color (0..1) through the specified film color-science pipeline.
 * Writes result into out[0..2] to avoid per-voxel heap allocation.
 */
function evalFilmColorInto(
  rIn: number,
  gIn: number,
  bIn: number,
  recipe: FilmColorRecipe,
  toneTbl: Float32Array,
  out: Float64Array,
): void {
  // Step 1: Panchromatic monochrome path (e.g. Ilford HP5)
  if (recipe.bwWeights) {
    const lum = clamp01(
      rIn * recipe.bwWeights[0] +
        gIn * recipe.bwWeights[1] +
        bIn * recipe.bwWeights[2],
    );
    const t = toneTbl[(lum * TONE_LUT_STEPS + 0.5) | 0];
    const shW = (1 - t) * (1 - t);
    const hiW = t * t;
    const midW = 4 * t * (1 - t);
    out[0] = clamp01(
      t +
        recipe.shadowTint[0] * shW +
        recipe.midtoneTint[0] * midW +
        recipe.highlightTint[0] * hiW,
    );
    out[1] = clamp01(
      t +
        recipe.shadowTint[1] * shW +
        recipe.midtoneTint[1] * midW +
        recipe.highlightTint[1] * hiW,
    );
    out[2] = clamp01(
      t +
        recipe.shadowTint[2] * shW +
        recipe.midtoneTint[2] * midW +
        recipe.highlightTint[2] * hiW,
    );
    return;
  }

  // Step 2: 3×3 dye-coupler channel crosstalk matrix
  const m = recipe.matrix;
  let r = clamp01(rIn * m[0] + gIn * m[1] + bIn * m[2]);
  let g = clamp01(rIn * m[3] + gIn * m[4] + bIn * m[5]);
  let b = clamp01(rIn * m[6] + gIn * m[7] + bIn * m[8]);

  // Step 3: Film S-curve tone response via precomputed 1024-step LUT (zero Math.pow per voxel)
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const tonedLuma = toneTbl[(luma * TONE_LUT_STEPS + 0.5) | 0];
  const rToned = toneTbl[(r * TONE_LUT_STEPS + 0.5) | 0];
  const gToned = toneTbl[(g * TONE_LUT_STEPS + 0.5) | 0];
  const bToned = toneTbl[(b * TONE_LUT_STEPS + 0.5) | 0];
  // 65% per-channel film density + 35% luma-ratio preserves subtle dye hue twist without clipping
  const ratio = luma > 1e-4 ? tonedLuma / luma : 1;
  r = clamp01(rToned * 0.65 + clamp01(r * ratio) * 0.35);
  g = clamp01(gToned * 0.65 + clamp01(g * ratio) * 0.35);
  b = clamp01(bToned * 0.65 + clamp01(b * ratio) * 0.35);

  // Step 4: Selective hue-zone remapping + global saturation/vibrance in HSL
  const max = r > g ? (r > b ? r : b) : g > b ? g : b;
  const min = r < g ? (r < b ? r : b) : g < b ? g : b;
  let l = 0.5 * (max + min);
  let s = 0;
  let h = 0;
  const d = max - min;

  if (d > 1e-6) {
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    if (max === r) {
      h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
    } else if (max === g) {
      h = ((b - r) / d + 2) / 6;
    } else {
      h = ((r - g) / d + 4) / 6;
    }
  }

  let hDeg = h * 360;
  let dhTotal = 0;
  let dsMulTotal = 1;
  let dlAddTotal = 0;

  // Chroma weight prevents neutral greys from receiving hue-zone luminance bumps
  const chromaMask = s > 0.08 ? 1 : s * 12.5;
  const zones = recipe.hueZones;

  for (let i = 0; i < zones.length; i++) {
    const z = zones[i];
    const dist = hueDistanceDeg(hDeg, z.centerDeg);
    if (dist < z.widthDeg) {
      // C1 Hermite smoothstep bell (matches raised cosine with zero trig overhead)
      const u = dist / z.widthDeg;
      const w = (1 - u * u * (3 - 2 * u)) * chromaMask;
      dhTotal += z.dhDeg * w;
      dsMulTotal *= 1 + (z.dsMul - 1) * w;
      dlAddTotal += z.dlAdd * w;
    }
  }

  hDeg = (hDeg + dhTotal + 360) % 360;
  // Vibrance boosts muted colors more gently than already saturated colors
  const vibBoost = 1 + recipe.vibrance * (1 - s);
  s = clamp01(s * recipe.saturation * dsMulTotal * vibBoost);
  // Protect pure black and pure white when shifting zone luminance
  const midMask = 4 * l * (1 - l);
  l = clamp01(l + dlAddTotal * midMask);

  if (s < 1e-6) {
    r = g = b = l;
  } else {
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    const p = 2 * l - q;
    const hNorm = hDeg / 360;
    r = hueToRgb(p, q, hNorm + 1 / 3);
    g = hueToRgb(p, q, hNorm);
    b = hueToRgb(p, q, hNorm - 1 / 3);
  }

  // Step 5: Split toning (smooth luminance-weighted shadows / midtones / highlights)
  const lumOut = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const shW = (1 - lumOut) * (1 - lumOut);
  const hiW = lumOut * lumOut;
  const midW = 4 * lumOut * (1 - lumOut);

  out[0] = clamp01(
    r +
      recipe.shadowTint[0] * shW +
      recipe.midtoneTint[0] * midW +
      recipe.highlightTint[0] * hiW,
  );
  out[1] = clamp01(
    g +
      recipe.shadowTint[1] * shW +
      recipe.midtoneTint[1] * midW +
      recipe.highlightTint[1] * hiW,
  );
  out[2] = clamp01(
    b +
      recipe.shadowTint[2] * shW +
      recipe.midtoneTint[2] * midW +
      recipe.highlightTint[2] * hiW,
  );
}

/**
 * Evaluates a single sRGB triplet [0..1] for a given LUT style (useful for inspection & unit tests).
 */
export function evaluateLutStyleRgb(
  styleId: LutStyleId | 'identity',
  r: number,
  g: number,
  b: number,
): [number, number, number] {
  if (styleId === 'identity') {
    return [clamp01(r), clamp01(g), clamp01(b)];
  }
  const recipe = FILM_RECIPES[styleId];
  const toneTbl = getToneTable(recipe);
  const scratch = new Float64Array(3);
  evalFilmColorInto(clamp01(r), clamp01(g), clamp01(b), recipe, toneTbl, scratch);
  return [scratch[0], scratch[1], scratch[2]];
}

/**
 * Bakes raw 1089×33 RGBA pixel buffer for a 33×33×33 3D LUT Strip.
 * Layout: x = bIndex * 33 + rIndex, y = gIndex (top-left origin, y = 0 => G = 0).
 */
export function bakeLutRgba(styleId: LutStyleId | 'identity'): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);
  const invMax = 1 / (LUT_SIZE - 1);
  const recipe = styleId === 'identity' ? null : FILM_RECIPES[styleId];
  const toneTbl = recipe ? getToneTable(recipe) : null;
  const scratch = new Float64Array(3);

  for (let gIdx = 0; gIdx < LUT_SIZE; gIdx++) {
    const gIn = gIdx * invMax;
    const rowBase = gIdx * LUT_STRIP_WIDTH;
    for (let bIdx = 0; bIdx < LUT_SIZE; bIdx++) {
      const bIn = bIdx * invMax;
      const sliceBase = rowBase + bIdx * LUT_SIZE;
      for (let rIdx = 0; rIdx < LUT_SIZE; rIdx++) {
        const rIn = rIdx * invMax;
        const off = (sliceBase + rIdx) * 4;
        if (recipe === null || toneTbl === null) {
          rgba[off] = (rIn * 255 + 0.5) | 0;
          rgba[off + 1] = (gIn * 255 + 0.5) | 0;
          rgba[off + 2] = (bIn * 255 + 0.5) | 0;
          rgba[off + 3] = 255;
        } else {
          evalFilmColorInto(rIn, gIn, bIn, recipe, toneTbl, scratch);
          rgba[off] = (scratch[0] * 255 + 0.5) | 0;
          rgba[off + 1] = (scratch[1] * 255 + 0.5) | 0;
          rgba[off + 2] = (scratch[2] * 255 + 0.5) | 0;
          rgba[off + 3] = 255;
        }
      }
    }
  }
  return rgba;
}

// In-memory LRU/Map cache for baked 1089×33 PNG DataURLs
const lutDataUrlCache = new Map<string, string>();

/**
 * Returns a cached `1089×33` 3D LUT Strip PNG DataURL for the specified styleId,
 * or `null` if the styleId is empty or unrecognized.
 * First bake takes < 10ms; subsequent lookups are O(1) instant.
 */
export function getLutStripForStyle(styleId: string): string | null {
  if (!styleId) return null;
  if (styleId !== 'identity' && !isLutStyleId(styleId)) {
    return null;
  }
  const cached = lutDataUrlCache.get(styleId);
  if (cached) return cached;

  const rgba = bakeLutRgba(styleId);
  const dataUrl = encodeRgbaToPngDataUrl(rgba, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT);
  lutDataUrlCache.set(styleId, dataUrl);
  return dataUrl;
}

/**
 * Clears the in-memory LUT DataURL cache (primarily for testing / benchmarking).
 */
export function clearLutCache(): void {
  lutDataUrlCache.clear();
}
