import type { CropRect, GeometrySettings } from '../types/recipe';

/**
 * Geometry helpers that mirror the WebGL PASS5 / BYPASS shader chain exactly:
 *
 *   output uv → crop rect (display frame) → straighten around crop center (aspect-correct)
 *             → flip (display frame) → quarter turns → source uv
 *
 * The *display frame* is the source image turned clockwise `quarterTurns` times and then
 * mirrored by `flipH` / `flipV`. Crop rect and straighten angle are expressed in that frame,
 * which is exactly what the user sees in the crop tool.
 */

export interface Vec2 {
  x: number;
  y: number;
}

/** Canvas 2D `setTransform(a, b, c, d, e, f)` order: x' = a·x + c·y + e, y' = b·x + d·y + f. */
export type Affine = [number, number, number, number, number, number];

export const FULL_CROP: CropRect = { x: 0, y: 0, w: 1, h: 1 };

export function normalizeQuarterTurns(n: number | undefined): 0 | 1 | 2 | 3 {
  const v = (((Math.round(n ?? 0)) % 4) + 4) % 4;
  return v as 0 | 1 | 2 | 3;
}

/** Pixel size of the display frame (source dims, swapped for odd quarter turns). */
export function frameSize(srcW: number, srcH: number, quarterTurns?: number): { w: number; h: number } {
  return normalizeQuarterTurns(quarterTurns) % 2 === 1 ? { w: srcH, h: srcW } : { w: srcW, h: srcH };
}

/** Same clamping the engine applies to `geometry.crop`. */
export function effectiveCrop(geometry: GeometrySettings, ignoreCrop = false): CropRect {
  const c = geometry.crop;
  if (ignoreCrop || !c) return { ...FULL_CROP };
  return {
    x: Math.max(0, Math.min(0.95, c.x)),
    y: Math.max(0, Math.min(0.95, c.y)),
    w: Math.max(0.05, Math.min(1, c.w)),
    h: Math.max(0.05, Math.min(1, c.h)),
  };
}

/** Output pixel size produced by the engine for a given working image size. */
export function outputSize(
  geometry: GeometrySettings,
  srcW: number,
  srcH: number,
  ignoreCrop = false
): { w: number; h: number } {
  const f = frameSize(srcW, srcH, geometry.quarterTurns);
  const c = effectiveCrop(geometry, ignoreCrop);
  return { w: Math.max(1, Math.round(f.w * c.w)), h: Math.max(1, Math.round(f.h * c.h)) };
}

function orientToSource(o: Vec2, qt: 0 | 1 | 2 | 3): Vec2 {
  switch (qt) {
    case 1:
      return { x: o.y, y: 1 - o.x };
    case 2:
      return { x: 1 - o.x, y: 1 - o.y };
    case 3:
      return { x: 1 - o.y, y: o.x };
    default:
      return { x: o.x, y: o.y };
  }
}

/** Map a normalized output uv (0..1 over the rendered canvas) to a normalized source uv. */
export function outputToSource(
  geometry: GeometrySettings,
  srcW: number,
  srcH: number,
  uv: Vec2,
  ignoreCrop = false
): Vec2 {
  const qt = normalizeQuarterTurns(geometry.quarterTurns);
  const f = frameSize(srcW, srcH, qt);
  const aspect = f.w / Math.max(1, f.h);
  const crop = effectiveCrop(geometry, ignoreCrop);

  let o: Vec2 = { x: crop.x + uv.x * crop.w, y: crop.y + uv.y * crop.h };
  const rot = ((geometry.rotation || 0) * Math.PI) / 180;
  if (Math.abs(rot) > 1e-4) {
    const cx = crop.x + crop.w * 0.5;
    const cy = crop.y + crop.h * 0.5;
    const dx = (o.x - cx) * aspect;
    const dy = o.y - cy;
    const c = Math.cos(-rot);
    const s = Math.sin(-rot);
    o = { x: cx + (dx * c - dy * s) / Math.max(aspect, 1e-4), y: cy + (dx * s + dy * c) };
  }
  if (geometry.flipH) o.x = 1 - o.x;
  if (geometry.flipV) o.y = 1 - o.y;
  return orientToSource(o, qt);
}

/** Affine (normalized output uv → normalized source uv). Valid because distortion is not exposed. */
export function outputToSourceAffine(
  geometry: GeometrySettings,
  srcW: number,
  srcH: number,
  ignoreCrop = false
): Affine {
  const p0 = outputToSource(geometry, srcW, srcH, { x: 0, y: 0 }, ignoreCrop);
  const p1 = outputToSource(geometry, srcW, srcH, { x: 1, y: 0 }, ignoreCrop);
  const p2 = outputToSource(geometry, srcW, srcH, { x: 0, y: 1 }, ignoreCrop);
  return [p1.x - p0.x, p1.y - p0.y, p2.x - p0.x, p2.y - p0.y, p0.x, p0.y];
}

export function invertAffine(m: Affine): Affine {
  const [a, b, c, d, e, f] = m;
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-12) return [1, 0, 0, 1, 0, 0];
  const ia = d / det;
  const ib = -b / det;
  const ic = -c / det;
  const id = a / det;
  return [ia, ib, ic, id, -(ia * e + ic * f), -(ib * e + id * f)];
}

export function applyAffine(m: Affine, p: Vec2): Vec2 {
  return { x: m[0] * p.x + m[2] * p.y + m[4], y: m[1] * p.x + m[3] * p.y + m[5] };
}

/** Pre-multiply scale so the affine maps between pixel spaces: out px → src px. */
export function scaleAffine(m: Affine, inW: number, inH: number, outW: number, outH: number): Affine {
  // P_out = S_out · M · S_in^-1 · P_in
  const [a, b, c, d, e, f] = m;
  return [
    (a * outW) / inW,
    (b * outH) / inW,
    (c * outW) / inH,
    (d * outH) / inH,
    e * outW,
    f * outH,
  ];
}

// ---------------------------------------------------------------------------
// Crop tool math
// ---------------------------------------------------------------------------

export interface AspectOption {
  id: string;
  label: string;
}

export const ASPECT_OPTIONS: AspectOption[] = [
  { id: 'free', label: '自由' },
  { id: 'original', label: '原比例' },
  { id: '1:1', label: '1:1' },
  { id: '3:4', label: '3:4' },
  { id: '4:3', label: '4:3' },
  { id: '9:16', label: '9:16' },
  { id: '16:9', label: '16:9' },
];

/** Pixel aspect (w/h) for an aspect option, or null for free-form. */
export function aspectRatioValue(id: string, frameW: number, frameH: number): number | null {
  if (id === 'free') return null;
  if (id === 'original') return frameW / Math.max(1, frameH);
  const m = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(id);
  if (!m) return null;
  return Number(m[1]) / Math.max(1e-6, Number(m[2]));
}

/** Swap an aspect id for a 90° turn ('3:4' ↔ '4:3'). */
export function swapAspectId(id: string): string {
  const m = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(id);
  if (!m) return id;
  return `${m[2]}:${m[1]}`;
}

/** Largest crop with the given pixel aspect, centered on `center` (normalized frame coords). */
export function cropForAspect(
  ratio: number,
  frameW: number,
  frameH: number,
  center: Vec2 = { x: 0.5, y: 0.5 }
): CropRect {
  const frameRatio = frameW / Math.max(1, frameH);
  let w = 1;
  let h = 1;
  if (ratio > frameRatio) {
    h = frameRatio / ratio;
  } else {
    w = ratio / frameRatio;
  }
  const x = Math.max(0, Math.min(1 - w, center.x - w / 2));
  const y = Math.max(0, Math.min(1 - h, center.y - h / 2));
  return { x, y, w, h };
}

/**
 * Shrink a crop around its center so that, after straightening by `rotationDeg`,
 * all of its corners still sample inside the image (no dark matte corners).
 */
export function fitCropToRotation(crop: CropRect, rotationDeg: number, frameAspect: number): CropRect {
  const rot = (rotationDeg * Math.PI) / 180;
  if (Math.abs(rot) < 1e-4) return { ...crop };
  const cx = crop.x + crop.w / 2;
  const cy = crop.y + crop.h / 2;
  const c = Math.cos(-rot);
  const s = Math.sin(-rot);
  let scale = 1;
  const corners: Array<[number, number]> = [
    [-crop.w / 2, -crop.h / 2],
    [crop.w / 2, -crop.h / 2],
    [crop.w / 2, crop.h / 2],
    [-crop.w / 2, crop.h / 2],
  ];
  for (const [hx, hy] of corners) {
    const dx = hx * frameAspect;
    const rx = (dx * c - hy * s) / frameAspect;
    const ry = dx * s + hy * c;
    // Need cx + scale·rx ∈ [0,1] and cy + scale·ry ∈ [0,1]
    if (rx > 1e-9) scale = Math.min(scale, (1 - cx) / rx);
    if (rx < -1e-9) scale = Math.min(scale, cx / -rx);
    if (ry > 1e-9) scale = Math.min(scale, (1 - cy) / ry);
    if (ry < -1e-9) scale = Math.min(scale, cy / -ry);
  }
  scale = Math.max(0.05, Math.min(1, scale));
  const w = crop.w * scale;
  const h = crop.h * scale;
  return { x: cx - w / 2, y: cy - h / 2, w, h };
}

/** Crop rect after turning the display frame 90° clockwise. */
export function rotateCropClockwise(crop: CropRect): CropRect {
  return { x: 1 - crop.y - crop.h, y: crop.x, w: crop.h, h: crop.w };
}

/** Crop rect after mirroring the display frame horizontally. */
export function mirrorCropH(crop: CropRect): CropRect {
  return { x: 1 - crop.x - crop.w, y: crop.y, w: crop.w, h: crop.h };
}

export function clampCrop(crop: CropRect, minSize = 0.05): CropRect {
  const w = Math.max(minSize, Math.min(1, crop.w));
  const h = Math.max(minSize, Math.min(1, crop.h));
  const x = Math.max(0, Math.min(1 - w, crop.x));
  const y = Math.max(0, Math.min(1 - h, crop.y));
  return { x, y, w, h };
}

export function isFullCrop(crop: CropRect | null | undefined): boolean {
  if (!crop) return true;
  return crop.x <= 1e-4 && crop.y <= 1e-4 && crop.w >= 1 - 1e-4 && crop.h >= 1 - 1e-4;
}
