/**
 * Image statistics + adaptive base normalisation for presets.
 *
 * `computeImageStats` is run by the UI on a small (~256px) proxy thumbnail;
 * `computeAdaptiveBase` turns the stats into conservative, clamped `ColorSettings`
 * offsets that pull exposure / white balance / contrast toward a neutral baseline
 * before a preset's own look is applied. Everything here is pure + deterministic.
 */

import type { ColorSettings } from '../types/recipe';

export interface ImageStats {
  /** Number of pixels actually sampled. */
  sampleCount: number;
  /** Mean sRGB-encoded Rec.709 luma (0..1). */
  lumaMean: number;
  /** Luma percentiles (0..1). */
  p1: number;
  p5: number;
  p50: number;
  p95: number;
  p99: number;
  /** Mean OKLab chroma over all sampled pixels. */
  meanChroma: number;
  /** OKLab a / b colour cast measured on near-neutral pixels (≈0 for neutral images). */
  castA: number;
  castB: number;
  /** Mean sRGB-encoded RGB (0..1) of the near-neutral pixels used for white balance. */
  neutralRgb: [number, number, number];
  /** Fraction of sampled pixels considered near-neutral (0..1). */
  neutralFraction: number;
  /** Fraction of pixels with any channel ≥ 250/255 (0..1). */
  highlightClip: number;
  /** Fraction of pixels with luma ≤ 5/255 (0..1). */
  shadowClip: number;
  /** Fraction of pixels whose colour falls in the skin-tone band (0..1). */
  skinFraction: number;
}

export interface ImageLike {
  data: ArrayLike<number>;
  width: number;
  height: number;
}

// ---------------------------------------------------------------------------
// Colour helpers (shared with LUT tests)
// ---------------------------------------------------------------------------

const SRGB_TO_LINEAR = (() => {
  const t = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    t[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return t;
})();

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Linear sRGB -> OKLab. */
export function linearToOklab(r: number, g: number, b: number): [number, number, number] {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** sRGB-encoded (0..1) -> OKLCh [L, C, hueDeg]. */
export function srgbToOklch(r: number, g: number, b: number): [number, number, number] {
  const [L, A, B] = linearToOklab(srgbToLinear(r), srgbToLinear(g), srgbToLinear(b));
  const C = Math.hypot(A, B);
  let h = (Math.atan2(B, A) * 180) / Math.PI;
  if (h < 0) h += 360;
  return [L, C, h];
}

/** Signed hue difference a - b in degrees, wrapped to (-180, 180]. */
export function hueDelta(a: number, b: number): number {
  return ((((a - b + 540) % 360) + 360) % 360) - 180;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/** Skin hue model in OKLCh (measured on pale..deep skin swatches: hue 45..66°, pinkish ≈30°). */
export const SKIN_HUE_CENTER = 52;
export const SKIN_HUE_HALF_WIDTH = 30;

/** Soft skin-likelihood weight (0..1) of an OKLCh colour. */
export function skinWeightOklch(L: number, C: number, h: number): number {
  const d = Math.abs(hueDelta(h, SKIN_HUE_CENTER));
  const wh = 0.5 * (1 + Math.cos(Math.min(1, d / SKIN_HUE_HALF_WIDTH) * Math.PI));
  const wc = smoothstep(0.012, 0.035, C) * (1 - smoothstep(0.15, 0.21, C));
  const wl = smoothstep(0.18, 0.32, L) * (1 - smoothstep(0.94, 0.995, L));
  return wh * wc * wl;
}

function percentileFromHist(hist: Uint32Array, total: number, p: number): number {
  const target = p * total;
  let acc = 0;
  for (let i = 0; i < hist.length; i++) {
    acc += hist[i];
    if (acc >= target) return i / (hist.length - 1);
  }
  return 1;
}

const MAX_SAMPLES = 65536;

/**
 * Compute global statistics of an RGBA (or RGB-in-RGBA) image buffer.
 * Large inputs are strided so at most ~65k pixels are visited.
 */
export function computeImageStats(image: ImageLike | ImageData): ImageStats {
  const { data, width, height } = image;
  const total = Math.max(0, width * height);
  const channels = total > 0 && data.length >= total * 4 ? 4 : 3;
  const stride = Math.max(1, Math.ceil(Math.sqrt(total / MAX_SAMPLES)));

  const BINS = 256;
  const hist = new Uint32Array(BINS);
  const chromaHist = new Uint32Array(64); // OKLab chroma 0..0.32
  let n = 0;
  let lumaSum = 0;
  let chromaSum = 0;
  let hiClip = 0;
  let shClip = 0;
  let skinSum = 0;

  // First pass: per-pixel OKLab, cached for the neutral pass.
  const capacity = Math.ceil(height / stride) * Math.ceil(width / stride);
  const Ls = new Float32Array(capacity);
  const As = new Float32Array(capacity);
  const Bs = new Float32Array(capacity);
  const Cs = new Float32Array(capacity);
  const Ws = new Float32Array(capacity);
  const R8 = new Uint8Array(capacity);
  const G8 = new Uint8Array(capacity);
  const B8 = new Uint8Array(capacity);

  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const i = (y * width + x) * channels;
      const r = Math.max(0, Math.min(255, Math.round(Number(data[i]) || 0)));
      const g = Math.max(0, Math.min(255, Math.round(Number(data[i + 1]) || 0)));
      const b = Math.max(0, Math.min(255, Math.round(Number(data[i + 2]) || 0)));
      const luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
      hist[Math.min(BINS - 1, Math.round(luma * (BINS - 1)))]++;
      lumaSum += luma;
      if (r >= 250 || g >= 250 || b >= 250) hiClip++;
      if (luma <= 5 / 255) shClip++;

      const [L, A, B] = linearToOklab(SRGB_TO_LINEAR[r], SRGB_TO_LINEAR[g], SRGB_TO_LINEAR[b]);
      const C = Math.hypot(A, B);
      let h = (Math.atan2(B, A) * 180) / Math.PI;
      if (h < 0) h += 360;
      const sw = skinWeightOklch(L, C, h);
      chromaSum += C;
      chromaHist[Math.min(63, Math.floor((C / 0.32) * 64))]++;
      skinSum += sw > 0.5 ? 1 : 0;

      Ls[n] = L;
      As[n] = A;
      Bs[n] = B;
      Cs[n] = C;
      Ws[n] = sw;
      R8[n] = r;
      G8[n] = g;
      B8[n] = b;
      n++;
    }
  }

  if (n === 0) {
    return {
      sampleCount: 0,
      lumaMean: 0.5,
      p1: 0,
      p5: 0.05,
      p50: 0.5,
      p95: 0.95,
      p99: 1,
      meanChroma: 0,
      castA: 0,
      castB: 0,
      neutralRgb: [0.5, 0.5, 0.5],
      neutralFraction: 0,
      highlightClip: 0,
      shadowClip: 0,
      skinFraction: 0,
    };
  }

  // Near-neutral threshold adapts to the image: upper edge of the 30th chroma percentile bin,
  // kept in [0.03, 0.07], so pixels inside the 30th-percentile bin are never excluded by flooring.
  const chromaP30 = percentileFromHist(chromaHist, n, 0.3) * 0.32 + 0.32 / 64;
  const neutralC = Math.min(0.07, Math.max(0.03, chromaP30));
  let wSum = 0;
  let aSum = 0;
  let bSum = 0;
  let rSum = 0;
  let gSum = 0;
  let bbSum = 0;
  let neutralCount = 0;
  for (let k = 0; k < n; k++) {
    const L = Ls[k];
    if (L < 0.15 || L > 0.97 || Cs[k] > neutralC) continue;
    // Down-weight likely skin so faces don't masquerade as a warm cast.
    const w = (1 - 0.75 * Ws[k]) * (1 - smoothstep(0.85, 0.97, L) * 0.5);
    wSum += w;
    aSum += As[k] * w;
    bSum += Bs[k] * w;
    rSum += R8[k] * w;
    gSum += G8[k] * w;
    bbSum += B8[k] * w;
    neutralCount++;
  }
  const hasNeutral = wSum > 1e-6;

  return {
    sampleCount: n,
    lumaMean: lumaSum / n,
    p1: percentileFromHist(hist, n, 0.01),
    p5: percentileFromHist(hist, n, 0.05),
    p50: percentileFromHist(hist, n, 0.5),
    p95: percentileFromHist(hist, n, 0.95),
    p99: percentileFromHist(hist, n, 0.99),
    meanChroma: chromaSum / n,
    castA: hasNeutral ? aSum / wSum : 0,
    castB: hasNeutral ? bSum / wSum : 0,
    neutralRgb: hasNeutral
      ? [rSum / wSum / 255, gSum / wSum / 255, bbSum / wSum / 255]
      : [0.5, 0.5, 0.5],
    neutralFraction: neutralCount / n,
    highlightClip: hiClip / n,
    shadowClip: shClip / n,
    skinFraction: skinSum / n,
  };
}

// ---------------------------------------------------------------------------
// Adaptive base
// ---------------------------------------------------------------------------

export type AdaptiveBase = Partial<
  Pick<
    ColorSettings,
    'exposure' | 'temp' | 'tint' | 'contrast' | 'highlights' | 'shadows' | 'whites' | 'blacks'
  >
>;

/** Hard limits of the adaptive base (kept deliberately conservative). */
export const ADAPTIVE_LIMITS = {
  exposure: 0.6,
  exposureDown: 0.3,
  temp: 18,
  tint: 12,
  contrast: 14,
  contrastDown: 10,
  highlights: 16,
  shadows: 28,
  whites: 15,
  blacks: 15,
} as const;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Solve the engine's white-balance model (shaders.ts `applyWhiteBalance`):
 *   R' = R (1 + .24T + .07N), G' = G (1 + .02T - .16N), B' = B (1 - .26T + .09N)
 * for the temp/tint (T, N in -1..1) that makes the given RGB neutral.
 */
export function solveWhiteBalance(rgb: [number, number, number]): { temp: number; tint: number } {
  const [r, g, b] = rgb.map((v) => Math.max(v, 1e-3)) as [number, number, number];
  const a11 = 0.24 * r - 0.02 * g;
  const a12 = 0.07 * r + 0.16 * g;
  const c1 = g - r;
  const a21 = -0.26 * b - 0.02 * g;
  const a22 = 0.09 * b + 0.16 * g;
  const c2 = g - b;
  const det = a11 * a22 - a12 * a21;
  if (Math.abs(det) < 1e-9) return { temp: 0, tint: 0 };
  return {
    temp: ((c1 * a22 - a12 * c2) / det) * 100,
    tint: ((a11 * c2 - a21 * c1) / det) * 100,
  };
}

/**
 * Conservative, clamped normalisation toward a neutral baseline:
 *  - exposure: dead-zone around [0.45, 0.52], highlight-guarded, low-key & high-key aware
 *  - temp/tint: partially neutralises mild casts; strong casts (sunsets, neon) are mostly kept
 *  - contrast/whites/blacks: evaluated against exposure-adjusted percentiles to avoid double-pushing
 *  - highlights/shadows: gentle sRGB highlight roll-off (keeps bright skies/snow/dresses clean)
 */
export function computeAdaptiveBase(stats: ImageStats): AdaptiveBase {
  const out: AdaptiveBase = {};
  if (!stats || stats.sampleCount <= 0) return out;
  const L = ADAPTIVE_LIMITS;

  // ---- Exposure ---------------------------------------------------------
  const p50 = clamp(stats.p50, 0.02, 0.98);
  let ev = 0;
  if (p50 < 0.45) {
    ev = 2.2 * Math.log2(0.45 / p50) * 0.5;
  } else if (p50 > 0.52) {
    ev = 2.2 * Math.log2(0.52 / p50) * 0.45;
  }

  // Low-key scenes with real bright accents (night neon, concert stage, moody interiors):
  // damp exposure lift after clamping so scene mood survives and spotlights don't clip.
  const lowKey =
    Math.max(
      smoothstep(0.75, 0.95, stats.p95),
      smoothstep(0.55, 0.85, stats.p99) * smoothstep(0.08, 0.2, stats.shadowClip),
    ) * smoothstep(0.32, 0.14, stats.p50);

  // High-key scenes (snow with dark subjects, white studio / bridal dress) should stay
  // clean and luminous rather than being pulled down into murky gray.
  const groundedHighKey =
    smoothstep(0.62, 0.8, stats.p50) * smoothstep(0.26, 0.12, stats.p5);
  const whiteHighKey =
    smoothstep(0.55, 0.72, stats.neutralFraction) *
    smoothstep(0.68, 0.82, stats.p50) *
    (1 - smoothstep(0.18, 0.32, stats.highlightClip));
  const highKey = Math.max(groundedHighKey, whiteHighKey);

  if (ev > 0) {
    // Highlight guard: keep p95 under ~0.96 after the gain.
    const headroom = 2.2 * Math.log2(0.96 / Math.max(stats.p95, 0.05));
    ev = Math.min(ev, Math.max(0, headroom), L.exposure);
    ev *= 1 - smoothstep(0.02, 0.08, stats.highlightClip);
    ev *= 1 - 0.5 * lowKey;
  } else if (ev < 0) {
    ev = Math.max(ev, -L.exposureDown);
    ev *= 1 - 0.6 * highKey;
  }
  let evFinal = 0;
  if (Math.abs(ev) >= 0.04) {
    evFinal = Math.round(clamp(ev, -L.exposureDown, L.exposure) * 100) / 100;
    out.exposure = evFinal;
  }

  // ---- White balance ----------------------------------------------------
  const castC = Math.hypot(stats.castA, stats.castB);
  if (stats.neutralFraction > 0.01 && castC > 0.006) {
    const wb = solveWhiteBalance(stats.neutralRgb);
    let k = 0.55;
    k *= 1 - 0.7 * smoothstep(0.035, 0.09, castC); // strong casts are usually intentional
    k *= smoothstep(0.01, 0.06, stats.neutralFraction); // too few neutrals -> unreliable
    const temp = clamp(wb.temp * k, -L.temp, L.temp);
    const tint = clamp(wb.tint * k, -L.tint, L.tint);
    if (Math.abs(temp) >= 1) out.temp = Math.round(temp);
    if (Math.abs(tint) >= 1) out.tint = Math.round(tint);
  }

  // ---- Tone (evaluated on exposure-adjusted percentiles) ----------------
  const evGain = Math.pow(2, evFinal / 2.2);
  const effP1 = clamp(stats.p1 * evGain, 0, 1);
  const effP5 = clamp(stats.p5 * evGain, 0, 1);
  const effP95 = clamp(stats.p95 * evGain, 0, 1);
  const effP99 = stats.p99 * evGain;

  const range = effP95 - effP5;
  let contrast = 0;
  if (range < 0.62) {
    contrast = (0.62 - range) * 40 * (1 - 0.55 * highKey) * (1 - 0.65 * lowKey);
  } else if (range > 0.9) {
    contrast = -(range - 0.9) * 80;
  }
  contrast = clamp(contrast, -L.contrastDown, L.contrast);
  if (Math.abs(contrast) >= 1) out.contrast = Math.round(contrast);

  let hiPull =
    smoothstep(0.01, 0.1, stats.highlightClip) * 11 +
    smoothstep(0.95, 1.06, effP99) * 6;
  if (evFinal < 0) {
    // Exposure pull-down already compresses bright highlights; avoid double-graying skies/whites.
    hiPull *= 1 - 0.45 * Math.min(1, -evFinal / L.exposureDown);
  }
  hiPull *= 1 - 0.5 * highKey;
  const highlights = -clamp(hiPull, 0, L.highlights);
  if (Math.abs(highlights) >= 1) out.highlights = Math.round(highlights);

  const shadows = clamp(
    (smoothstep(0.01, 0.12, stats.shadowClip) * 18 + smoothstep(0.06, 0.015, effP5) * 10) *
      (1 - 0.3 * lowKey),
    0,
    L.shadows,
  );
  if (shadows >= 1) out.shadows = Math.round(shadows);

  const whites = clamp((0.9 - Math.min(effP99, 1)) * 55 * (1 - 0.6 * lowKey), 0, L.whites);
  if (whites >= 1) out.whites = Math.round(whites);

  const blacks = -clamp((effP1 - 0.06) * 65 * (1 - 0.55 * highKey), 0, L.blacks);
  if (Math.abs(blacks) >= 1) out.blacks = Math.round(blacks);

  return out;
}
