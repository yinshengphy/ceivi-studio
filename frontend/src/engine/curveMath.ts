import {
  LUT_3D_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  type ColorSettings,
  type CurvePoint,
} from '../types/recipe';

/**
 * Clamp a number into [min, max].
 */
export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Normalize and sort curve control points so x is strictly increasing in [0, 1].
 */
export function normalizeCurvePoints(points: CurvePoint[]): CurvePoint[] {
  if (!points || points.length === 0) {
    return [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ];
  }

  const sorted = [...points]
    .map((p) => ({
      x: clamp01(Number.isFinite(p.x) ? p.x : 0),
      y: clamp01(Number.isFinite(p.y) ? p.y : 0),
    }))
    .sort((a, b) => a.x - b.x);

  // Deduplicate nearly identical x values (keep the latest y)
  const deduped: CurvePoint[] = [];
  for (const pt of sorted) {
    if (deduped.length > 0 && Math.abs(pt.x - deduped[deduped.length - 1].x) < 1e-4) {
      deduped[deduped.length - 1] = pt;
    } else {
      deduped.push(pt);
    }
  }

  if (deduped.length === 1) {
    const y = deduped[0].y;
    return [
      { x: 0, y },
      { x: 1, y },
    ];
  }

  return deduped;
}

/**
 * Fritsch-Carlson Monotone Cubic Hermite Spline evaluator.
 * Guarantees smooth C1 curves with zero overshoot between control points,
 * matching Lightroom / Photoshop / Ceivi Studio tone curves.
 */
export function createMonotoneCubicSpline(rawPoints: CurvePoint[]): (x: number) => number {
  const pts = normalizeCurvePoints(rawPoints);
  const n = pts.length;

  if (n === 2) {
    const p0 = pts[0];
    const p1 = pts[1];
    const dx = Math.max(p1.x - p0.x, 1e-6);
    const slope = (p1.y - p0.y) / dx;
    return (x: number) => {
      if (x <= p0.x) return clamp01(p0.y);
      if (x >= p1.x) return clamp01(p1.y);
      return clamp01(p0.y + slope * (x - p0.x));
    };
  }

  const dx = new Float64Array(n - 1);
  const dy = new Float64Array(n - 1);
  const secant = new Float64Array(n - 1);

  for (let i = 0; i < n - 1; i++) {
    dx[i] = Math.max(pts[i + 1].x - pts[i].x, 1e-6);
    dy[i] = pts[i + 1].y - pts[i].y;
    secant[i] = dy[i] / dx[i];
  }

  const tangents = new Float64Array(n);
  tangents[0] = secant[0];
  tangents[n - 1] = secant[n - 2];

  for (let i = 1; i < n - 1; i++) {
    if (secant[i - 1] * secant[i] <= 0) {
      tangents[i] = 0;
    } else {
      const w1 = 2 * dx[i] + dx[i - 1];
      const w2 = dx[i] + 2 * dx[i - 1];
      tangents[i] = (w1 + w2) / (w1 / secant[i - 1] + w2 / secant[i]);
    }
  }

  // Fritsch-Carlson monotonicity constraint
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(secant[i]) < 1e-8) {
      tangents[i] = 0;
      tangents[i + 1] = 0;
    } else {
      const alpha = tangents[i] / secant[i];
      const beta = tangents[i + 1] / secant[i];
      const hyp = alpha * alpha + beta * beta;
      if (hyp > 9) {
        const tau = 3 / Math.sqrt(hyp);
        tangents[i] = tau * alpha * secant[i];
        tangents[i + 1] = tau * beta * secant[i];
      }
    }
  }

  return (x: number): number => {
    if (x <= pts[0].x) return clamp01(pts[0].y);
    if (x >= pts[n - 1].x) return clamp01(pts[n - 1].y);

    // Binary search for segment [i, i + 1]
    let lo = 0;
    let hi = n - 2;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (x < pts[mid].x) {
        hi = mid - 1;
      } else if (x > pts[mid + 1].x) {
        lo = mid + 1;
      } else {
        lo = mid;
        break;
      }
    }

    const i = Math.min(Math.max(lo, 0), n - 2);
    const h = dx[i];
    const t = (x - pts[i].x) / h;
    const t2 = t * t;
    const t3 = t2 * t;

    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;

    const val =
      h00 * pts[i].y +
      h10 * h * tangents[i] +
      h01 * pts[i + 1].y +
      h11 * h * tangents[i + 1];

    return clamp01(val);
  };
}

/**
 * Convenience one-shot evaluator for monotone cubic spline at a single x in [0, 1].
 */
export function evaluateMonotoneCubicSpline(points: CurvePoint[], x: number): number {
  return createMonotoneCubicSpline(points)(x);
}

/**
 * Returns true if the curve is indistinguishable from the identity line y = x.
 */
export function isIdentityCurve(points: CurvePoint[]): boolean {
  if (!points || points.length === 0) return true;
  for (const pt of points) {
    if (Math.abs(pt.x - pt.y) > 1e-4) return false;
  }
  return true;
}

/**
 * Build a 256x1 RGBA8 packed texture buffer for all 4 curve channels:
 *   R = red channel curve
 *   G = green channel curve
 *   B = blue channel curve
 *   A = master RGB curve
 */
export function buildCurveLut256(curve: ColorSettings['curve']): Uint8Array {
  const lut = new Uint8Array(256 * 4);
  const evalRgb = createMonotoneCubicSpline(curve.rgb);
  const evalR = createMonotoneCubicSpline(curve.r);
  const evalG = createMonotoneCubicSpline(curve.g);
  const evalB = createMonotoneCubicSpline(curve.b);

  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    const base = i * 4;
    lut[base] = Math.round(evalR(x) * 255);
    lut[base + 1] = Math.round(evalG(x) * 255);
    lut[base + 2] = Math.round(evalB(x) * 255);
    lut[base + 3] = Math.round(evalRgb(x) * 255);
  }
  return lut;
}

/**
 * Unified 3D LUT Strip pixel coordinate mapping (agreed across ai-server, presets-parsers, webgl-engine):
 *   width = 1089 (33 * 33), height = 33
 *   x = bIndex * 33 + rIndex
 *   y = gIndex  (top-left origin: y = 0 corresponds to G = 0)
 */
export function lut3DIndexToPixel(
  rIdx: number,
  gIdx: number,
  bIdx: number,
  size: number = LUT_3D_SIZE
): { x: number; y: number } {
  const max = size - 1;
  const r = Math.min(Math.max(Math.round(rIdx), 0), max);
  const g = Math.min(Math.max(Math.round(gIdx), 0), max);
  const b = Math.min(Math.max(Math.round(bIdx), 0), max);
  return {
    x: b * size + r,
    y: g,
  };
}

/**
 * Compute the exact WebGL2 dual-slice UVs used by the fragment shader for trilinear sampling
 * of a 1089x33 3D LUT Strip uploaded with UNPACK_FLIP_Y_WEBGL = false.
 */
export function computeLut3DSampleCoords(
  r: number,
  g: number,
  b: number,
  size: number = LUT_3D_SIZE
): { u0: number; u1: number; v: number; bFrac: number; b0: number; b1: number } {
  const cr = clamp01(r);
  const cg = clamp01(g);
  const cb = clamp01(b);
  const maxIdx = size - 1;
  const stripWidth = size * size;

  const bVal = cb * maxIdx;
  const b0 = Math.floor(bVal);
  const b1 = Math.min(b0 + 1, maxIdx);
  const bFrac = bVal - b0;

  const rCoord = cr * maxIdx;
  const u0 = (b0 * size + rCoord + 0.5) / stripWidth;
  const u1 = (b1 * size + rCoord + 0.5) / stripWidth;
  const v = (cg * maxIdx + 0.5) / size;

  return { u0, u1, v, bFrac, b0, b1 };
}

/**
 * CPU reference trilinear sampler on an RGBA Uint8ClampedArray / Uint8Array 1089x33 strip.
 * Matches the WebGL2 shader `sampleLut3D` bit-for-bit within 8-bit rounding.
 */
export function sampleLutStripTrilinear(
  stripRgba: Uint8Array | Uint8ClampedArray,
  r: number,
  g: number,
  b: number,
  size: number = LUT_3D_SIZE
): [number, number, number] {
  const stripW = size * size;
  const maxIdx = size - 1;

  const rx = clamp01(r) * maxIdx;
  const gy = clamp01(g) * maxIdx;
  const bz = clamp01(b) * maxIdx;

  const r0 = Math.floor(rx);
  const g0 = Math.floor(gy);
  const b0 = Math.floor(bz);
  const r1 = Math.min(r0 + 1, maxIdx);
  const g1 = Math.min(g0 + 1, maxIdx);
  const b1 = Math.min(b0 + 1, maxIdx);

  const fr = rx - r0;
  const fg = gy - g0;
  const fb = bz - b0;

  const read = (ri: number, gi: number, bi: number): [number, number, number] => {
    const x = bi * size + ri;
    const y = gi;
    const idx = (y * stripW + x) * 4;
    return [
      stripRgba[idx] / 255,
      stripRgba[idx + 1] / 255,
      stripRgba[idx + 2] / 255,
    ];
  };

  const c000 = read(r0, g0, b0);
  const c100 = read(r1, g0, b0);
  const c010 = read(r0, g1, b0);
  const c110 = read(r1, g1, b0);
  const c001 = read(r0, g0, b1);
  const c101 = read(r1, g0, b1);
  const c011 = read(r0, g1, b1);
  const c111 = read(r1, g1, b1);

  const out: [number, number, number] = [0, 0, 0];
  for (let ch = 0; ch < 3; ch++) {
    const c00 = c000[ch] * (1 - fr) + c100[ch] * fr;
    const c10 = c010[ch] * (1 - fr) + c110[ch] * fr;
    const c01 = c001[ch] * (1 - fr) + c101[ch] * fr;
    const c11 = c011[ch] * (1 - fr) + c111[ch] * fr;
    const c0 = c00 * (1 - fg) + c10 * fg;
    const c1 = c01 * (1 - fg) + c11 * fg;
    out[ch] = clamp01(c0 * (1 - fb) + c1 * fb);
  }
  return out;
}

/**
 * Create an identity 1089x33 RGBA8 3D LUT strip buffer (for fallback & testing).
 */
export function createIdentityLutStripRgba(): Uint8Array {
  const data = new Uint8Array(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);
  const maxIdx = LUT_3D_SIZE - 1;
  for (let g = 0; g < LUT_3D_SIZE; g++) {
    for (let b = 0; b < LUT_3D_SIZE; b++) {
      for (let r = 0; r < LUT_3D_SIZE; r++) {
        const x = b * LUT_3D_SIZE + r;
        const y = g;
        const idx = (y * LUT_STRIP_WIDTH + x) * 4;
        data[idx] = Math.round((r / maxIdx) * 255);
        data[idx + 1] = Math.round((g / maxIdx) * 255);
        data[idx + 2] = Math.round((b / maxIdx) * 255);
        data[idx + 3] = 255;
      }
    }
  }
  return data;
}

/**
 * Compose two 33^3 1089x33 RGBA8 3D LUT strips in sequence: `L_out(x) = L_style(L_ai(x))`
 * with independent intensities `aiAlpha` and `styleAlpha` in [0, 1].
 *
 * Implements the Option A composition contract (`stage1b_lut_slot_decision.md`):
 *   y = (1 - aiAlpha) * x + aiAlpha * L_ai(x)
 *   L_out(x) = (1 - styleAlpha) * y + styleAlpha * L_style(y)
 * Runs across all 35,937 grid nodes in < 2ms so `uStyleLutTex` can bind the composed strip
 * at intensity 1.0 with zero shader modifications and zero conflict with `uMatchLutTex`.
 */
export function composeLutStripsRgba(
  aiRgba: Uint8Array | Uint8ClampedArray,
  aiAlpha: number,
  styleRgba: Uint8Array | Uint8ClampedArray,
  styleAlpha: number,
  size: number = LUT_3D_SIZE
): Uint8Array {
  const stripW = size * size;
  const maxIdx = size - 1;
  const a1 = clamp01(aiAlpha);
  const a2 = clamp01(styleAlpha);
  const out = new Uint8Array(stripW * size * 4);

  for (let g = 0; g < size; g++) {
    const xg = g / maxIdx;
    for (let b = 0; b < size; b++) {
      const xb = b / maxIdx;
      for (let r = 0; r < size; r++) {
        const xr = r / maxIdx;
        const xPx = b * size + r;
        const idx = (g * stripW + xPx) * 4;

        // Exact grid node evaluation of L_ai(x)
        const aiR = aiRgba[idx] / 255;
        const aiG = aiRgba[idx + 1] / 255;
        const aiB = aiRgba[idx + 2] / 255;

        const yr = xr * (1 - a1) + aiR * a1;
        const yg = xg * (1 - a1) + aiG * a1;
        const yb = xb * (1 - a1) + aiB * a1;

        let outR = yr;
        let outG = yg;
        let outB = yb;
        if (a2 > 0) {
          const [stR, stG, stB] = sampleLutStripTrilinear(styleRgba, yr, yg, yb, size);
          outR = yr * (1 - a2) + stR * a2;
          outG = yg * (1 - a2) + stG * a2;
          outB = yb * (1 - a2) + stB * a2;
        }

        out[idx] = Math.round(clamp01(outR) * 255);
        out[idx + 1] = Math.round(clamp01(outG) * 255);
        out[idx + 2] = Math.round(clamp01(outB) * 255);
        out[idx + 3] = 255;
      }
    }
  }
  return out;
}

/**
 * Compose a dual FG/BG `1089x66` AI 3D LUT strip (top 33 rows = foreground/person,
 * bottom 33 rows = background, matching ColorNet-Pro-Max) with a `1089x33` style LUT.
 */
export function composeDualLutStripsRgba(
  aiDualRgba: Uint8Array | Uint8ClampedArray,
  aiAlpha: number,
  styleRgba: Uint8Array | Uint8ClampedArray,
  styleAlpha: number,
  size: number = LUT_3D_SIZE
): Uint8Array {
  const bandBytes = size * size * size * 4;
  const fgBand = aiDualRgba.subarray(0, bandBytes);
  const bgBand = aiDualRgba.subarray(bandBytes, bandBytes * 2);
  const outFg = composeLutStripsRgba(fgBand, aiAlpha, styleRgba, styleAlpha, size);
  const outBg = composeLutStripsRgba(bgBand, aiAlpha, styleRgba, styleAlpha, size);
  const out = new Uint8Array(bandBytes * 2);
  out.set(outFg, 0);
  out.set(outBg, bandBytes);
  return out;
}

/**
 * Compose a 3-zone `[skin, cloth, bg]` `1089x99` AI 3D LUT strip (ColorNet-Pro-Max v4:
 * rows 0..32 = skin, 33..65 = cloth/fg, 66..98 = bg) with a `1089x33` style LUT.
 */
export function composeTriLutStripsRgba(
  aiTriRgba: Uint8Array | Uint8ClampedArray,
  aiAlpha: number,
  styleRgba: Uint8Array | Uint8ClampedArray,
  styleAlpha: number,
  size: number = LUT_3D_SIZE
): Uint8Array {
  const bandBytes = size * size * size * 4;
  const skinBand = aiTriRgba.subarray(0, bandBytes);
  const clothBand = aiTriRgba.subarray(bandBytes, bandBytes * 2);
  const bgBand = aiTriRgba.subarray(bandBytes * 2, bandBytes * 3);
  const outSkin = composeLutStripsRgba(skinBand, aiAlpha, styleRgba, styleAlpha, size);
  const outCloth = composeLutStripsRgba(clothBand, aiAlpha, styleRgba, styleAlpha, size);
  const outBg = composeLutStripsRgba(bgBand, aiAlpha, styleRgba, styleAlpha, size);
  const out = new Uint8Array(bandBytes * 3);
  out.set(outSkin, 0);
  out.set(outCloth, bandBytes);
  out.set(outBg, bandBytes * 2);
  return out;
}
