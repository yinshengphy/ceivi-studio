import { describe, expect, it } from 'vitest';
import {
  applyAffine,
  aspectRatioValue,
  cropForAspect,
  fitCropToRotation,
  frameSize,
  invertAffine,
  mirrorCropH,
  normalizeQuarterTurns,
  outputSize,
  outputToSource,
  outputToSourceAffine,
  rotateCropClockwise,
  scaleAffine,
  swapAspectId,
} from '../geometry';
import { createDefaultRecipe } from '../../types/recipe';

describe('lib/geometry — shader-mirrored coordinate & crop math', () => {
  it('normalizes quarterTurns and swaps display frame dims on odd turns', () => {
    expect(normalizeQuarterTurns(-1)).toBe(3);
    expect(normalizeQuarterTurns(5)).toBe(1);
    expect(frameSize(1200, 800, 0)).toEqual({ w: 1200, h: 800 });
    expect(frameSize(1200, 800, 1)).toEqual({ w: 800, h: 1200 });
    expect(frameSize(1200, 800, 2)).toEqual({ w: 1200, h: 800 });
    expect(frameSize(1200, 800, 3)).toEqual({ w: 800, h: 1200 });
  });

  it('matches affine matrix to point-wise outputToSource across quarterTurns, flip, rotation, and crop', () => {
    const base = createDefaultRecipe().geometry;
    for (const qt of [0, 1, 2, 3]) {
      const geom = {
        ...base,
        quarterTurns: qt,
        flipH: qt % 2 === 1,
        rotation: 12.5,
        crop: { x: 0.1, y: 0.15, w: 0.7, h: 0.65 },
      };
      const affine = outputToSourceAffine(geom, 1200, 900, false);
      const inv = invertAffine(affine);

      for (const uv of [
        { x: 0, y: 0 },
        { x: 0.5, y: 0.5 },
        { x: 0.85, y: 0.2 },
        { x: 1, y: 1 },
      ]) {
        const direct = outputToSource(geom, 1200, 900, uv, false);
        const mapped = applyAffine(affine, uv);
        expect(mapped.x).toBeCloseTo(direct.x, 5);
        expect(mapped.y).toBeCloseTo(direct.y, 5);
        const back = applyAffine(inv, mapped);
        expect(back.x).toBeCloseTo(uv.x, 5);
        expect(back.y).toBeCloseTo(uv.y, 5);
      }
    }
  });

  it('scales pixel-space affine cleanly for mask rasterization', () => {
    const geom = {
      ...createDefaultRecipe().geometry,
      crop: { x: 0.25, y: 0, w: 0.5, h: 1 },
    };
    const m = scaleAffine(outputToSourceAffine(geom, 1000, 1000, false), 500, 1000, 1000, 1000);
    expect(applyAffine(m, { x: 0, y: 0 })).toEqual({ x: 250, y: 0 });
    expect(applyAffine(m, { x: 500, y: 1000 })).toEqual({ x: 750, y: 1000 });
  });

  it('keeps rotated crop corners inside [0,1]x[0,1] via fitCropToRotation', () => {
    const geom = createDefaultRecipe().geometry;
    const fitted = fitCropToRotation({ x: 0, y: 0, w: 1, h: 1 }, 18, 4 / 3);
    const fullGeom = { ...geom, crop: fitted, rotation: 18 };
    for (const uv of [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 0, y: 1 },
      { x: 1, y: 1 },
    ]) {
      const src = outputToSource(fullGeom, 1200, 900, uv, false);
      expect(src.x).toBeGreaterThanOrEqual(-1e-4);
      expect(src.x).toBeLessThanOrEqual(1 + 1e-4);
      expect(src.y).toBeGreaterThanOrEqual(-1e-4);
      expect(src.y).toBeLessThanOrEqual(1 + 1e-4);
    }
  });

  it('rotates, mirrors, and computes aspect-locked crops accurately', () => {
    const c = { x: 0.1, y: 0.2, w: 0.4, h: 0.3 };
    const r4 = rotateCropClockwise(
      rotateCropClockwise(rotateCropClockwise(rotateCropClockwise(c)))
    );
    expect(r4.x).toBeCloseTo(c.x, 6);
    expect(r4.y).toBeCloseTo(c.y, 6);
    expect(r4.w).toBeCloseTo(c.w, 6);
    expect(r4.h).toBeCloseTo(c.h, 6);

    const m2 = mirrorCropH(mirrorCropH(c));
    expect(m2.x).toBeCloseTo(c.x, 6);
    expect(m2.y).toBeCloseTo(c.y, 6);
    expect(m2.w).toBeCloseTo(c.w, 6);
    expect(m2.h).toBeCloseTo(c.h, 6);
    expect(swapAspectId('3:4')).toBe('4:3');
    expect(swapAspectId('free')).toBe('free');

    const ratio = aspectRatioValue('1:1', 1200, 800)!;
    const sq = cropForAspect(ratio, 1200, 800);
    const out = outputSize({ ...createDefaultRecipe().geometry, crop: sq }, 1200, 800);
    expect(out.w).toBe(out.h);
  });
});
