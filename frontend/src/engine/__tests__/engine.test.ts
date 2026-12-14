import { describe, expect, it } from 'vitest';
import {
  LUT_3D_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  createDefaultAiAssets,
  createDefaultRecipe,
  resolvePortraitForFace,
  type BodyPose,
  type DetectedFace,
  type PhotoAiAssets,
} from '../../types/recipe';
import {
  buildCurveLut256,
  composeDualLutStripsRgba,
  composeLutStripsRgba,
  composeTriLutStripsRgba,
  computeLut3DSampleCoords,
  createIdentityLutStripRgba,
  evaluateMonotoneCubicSpline,
  isIdentityCurve,
  lut3DIndexToPixel,
  sampleLutStripTrilinear,
} from '../curveMath';
import {
  buildExportFilename,
  computeSafeExportDimensions,
  MAX_SAFE_CANVAS_PIXELS,
} from '../exporter';
import { computeHistogramFromRgba } from '../histogram';
import {
  LIQUIFY_GRID_SIZE,
  buildLiquifyMeshGeometry,
  computeLiquifyDisplacements,
  createBaseLiquifyMesh,
  hasActiveBodyOrManualLiquify,
  hasActiveLiquify,
  resolveEffectiveAutoFaceWeights,
} from '../liquifyMesh';
import { computeMakeupSignature } from '../makeupLayer';
import { CeiviEngine, computeWhiteBalanceFromRgb } from '../CeiviEngine';

function makeMockFace(id: string, cx: number, cy: number, w = 0.24, h = 0.30): DetectedFace {
  return {
    id,
    label: `人物 ${id}`,
    role: 'female_adult',
    bbox: [cx - w / 2, cy - h / 2, w, h],
    landmarks: [],
    keyPoints: {
      forehead: [cx, cy - h * 0.44],
      chin: [cx, cy + h * 0.46],
      leftEye: [cx - w * 0.18, cy - h * 0.11],
      rightEye: [cx + w * 0.18, cy - h * 0.11],
      leftCheek: [cx - w * 0.44, cy],
      rightCheek: [cx + w * 0.44, cy],
      leftJaw: [cx - w * 0.34, cy + h * 0.24],
      rightJaw: [cx + w * 0.34, cy + h * 0.24],
      noseTip: [cx, cy + h * 0.08],
      leftMouth: [cx - w * 0.15, cy + h * 0.26],
      rightMouth: [cx + w * 0.15, cy + h * 0.26],
    },
  };
}

function makeMockPose(): BodyPose {
  const lm: Array<[number, number, number]> = Array.from({ length: 33 }, () => [0.5, 0.5, 0.0]);
  lm[0] = [0.5, 0.14, 0.99]; // nose
  lm[11] = [0.60, 0.26, 0.99]; // subject left shoulder (viewer right)
  lm[12] = [0.40, 0.26, 0.99]; // subject right shoulder (viewer left)
  lm[13] = [0.64, 0.42, 0.95]; // elbow
  lm[14] = [0.36, 0.42, 0.95]; // elbow
  lm[23] = [0.56, 0.52, 0.99]; // hip
  lm[24] = [0.44, 0.52, 0.99]; // hip
  lm[25] = [0.55, 0.72, 0.98]; // knee
  lm[26] = [0.45, 0.72, 0.98]; // knee
  lm[27] = [0.54, 0.92, 0.98]; // ankle
  lm[28] = [0.46, 0.92, 0.98]; // ankle
  return { landmarks: lm };
}

describe('curveMath — Monotone Cubic Spline & 256x1 Curve LUT', () => {
  it('evaluates identity curve accurately', () => {
    const pts = [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ];
    expect(isIdentityCurve(pts)).toBe(true);
    for (let i = 0; i <= 10; i++) {
      const x = i / 10;
      expect(evaluateMonotoneCubicSpline(pts, x)).toBeCloseTo(x, 5);
    }
  });

  it('interpolates S-curve monotonically without overshoot', () => {
    const sCurve = [
      { x: 0, y: 0 },
      { x: 0.25, y: 0.16 },
      { x: 0.5, y: 0.5 },
      { x: 0.75, y: 0.86 },
      { x: 1, y: 1 },
    ];
    expect(isIdentityCurve(sCurve)).toBe(false);
    expect(evaluateMonotoneCubicSpline(sCurve, 0.25)).toBeCloseTo(0.16, 4);
    expect(evaluateMonotoneCubicSpline(sCurve, 0.5)).toBeCloseTo(0.5, 4);
    expect(evaluateMonotoneCubicSpline(sCurve, 0.75)).toBeCloseTo(0.86, 4);

    // Check strict monotonicity across 200 samples
    let prev = -1;
    for (let i = 0; i <= 200; i++) {
      const y = evaluateMonotoneCubicSpline(sCurve, i / 200);
      expect(y).toBeGreaterThanOrEqual(prev - 1e-6);
      expect(y).toBeGreaterThanOrEqual(0);
      expect(y).toBeLessThanOrEqual(1);
      prev = y;
    }
  });

  it('prevents Fritsch-Carlson overshoot on steep flat-step plateaus', () => {
    const plateau = [
      { x: 0, y: 0.1 },
      { x: 0.3, y: 0.1 },
      { x: 0.6, y: 0.9 },
      { x: 1.0, y: 0.9 },
    ];
    for (let i = 0; i <= 100; i++) {
      const y = evaluateMonotoneCubicSpline(plateau, i / 100);
      expect(y).toBeGreaterThanOrEqual(0.099);
      expect(y).toBeLessThanOrEqual(0.901);
    }
  });

  it('packs 4 channels (R, G, B, MasterRGB) into a 256x1 RGBA Uint8Array', () => {
    const recipe = createDefaultRecipe();
    recipe.color.curve.rgb = [
      { x: 0, y: 0 },
      { x: 0.5, y: 0.65 },
      { x: 1, y: 1 },
    ];
    recipe.color.curve.r = [
      { x: 0, y: 0.1 },
      { x: 1, y: 0.9 },
    ];
    const lut = buildCurveLut256(recipe.color.curve);
    expect(lut.length).toBe(256 * 4);
    // Index 0: R ~ 26, G = 0, B = 0, Master(A) = 0
    expect(lut[0]).toBeGreaterThanOrEqual(24);
    expect(lut[0]).toBeLessThanOrEqual(27);
    expect(lut[1]).toBe(0);
    expect(lut[3]).toBe(0);
    // Midtone index 128: Master(A) ~ 0.65 * 255 = 166
    const midIdx = 128 * 4;
    expect(lut[midIdx + 3]).toBeGreaterThan(158);
    expect(lut[midIdx + 3]).toBeLessThan(174);
  });
});

describe('3D LUT Strip (1089x33) Coordinate Mapping & Trilinear Sampling', () => {
  it('matches unified 1089x33 strip coordinate standard (x = b*33 + r, y = g)', () => {
    expect(LUT_3D_SIZE).toBe(33);
    expect(LUT_STRIP_WIDTH).toBe(1089);
    expect(LUT_STRIP_HEIGHT).toBe(33);

    expect(lut3DIndexToPixel(0, 0, 0)).toEqual({ x: 0, y: 0 });
    expect(lut3DIndexToPixel(32, 0, 0)).toEqual({ x: 32, y: 0 });
    expect(lut3DIndexToPixel(0, 32, 0)).toEqual({ x: 0, y: 32 });
    expect(lut3DIndexToPixel(0, 0, 1)).toEqual({ x: 33, y: 0 });
    expect(lut3DIndexToPixel(15, 20, 10)).toEqual({ x: 10 * 33 + 15, y: 20 });
    expect(lut3DIndexToPixel(32, 32, 32)).toEqual({ x: 1088, y: 32 });
  });

  it('keeps shader U coordinates strictly inside each 33px B-slice (zero cross-slice bleed)', () => {
    const rightEdgeSlice0 = computeLut3DSampleCoords(1.0, 0.5, 0.0);
    const leftEdgeSlice1 = computeLut3DSampleCoords(0.0, 0.5, 1 / 32);

    expect(rightEdgeSlice0.b0).toBe(0);
    expect(rightEdgeSlice0.u0).toBeCloseTo(32.5 / 1089, 6);
    expect(leftEdgeSlice1.b0).toBe(1);
    expect(leftEdgeSlice1.u0).toBeCloseTo(33.5 / 1089, 6);
    expect(rightEdgeSlice0.u0).toBeLessThan(33 / 1089);
    expect(leftEdgeSlice1.u0).toBeGreaterThan(33 / 1089);
  });

  it('trilinearly samples identity 1089x33 LUT strip with high accuracy', () => {
    const identity = createIdentityLutStripRgba();
    expect(identity.length).toBe(1089 * 33 * 4);

    const probes: Array<[number, number, number]> = [
      [0, 0, 0],
      [1, 1, 1],
      [0.5, 0.5, 0.5],
      [0.23, 0.67, 0.89],
      [0.91, 0.14, 0.37],
    ];
    for (const [r, g, b] of probes) {
      const [or, og, ob] = sampleLutStripTrilinear(identity, r, g, b);
      expect(or).toBeCloseTo(r, 2);
      expect(og).toBeCloseTo(g, 2);
      expect(ob).toBeCloseTo(b, 2);
    }
  });

  it('trilinearly interpolates a non-trivial channel-remapped 3D LUT', () => {
    const custom = new Uint8Array(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);
    for (let g = 0; g < 33; g++) {
      for (let b = 0; b < 33; b++) {
        for (let r = 0; r < 33; r++) {
          const { x, y } = lut3DIndexToPixel(r, g, b);
          const idx = (y * LUT_STRIP_WIDTH + x) * 4;
          // Swap R and B, invert G
          custom[idx] = Math.round((b / 32) * 255);
          custom[idx + 1] = Math.round((1 - g / 32) * 255);
          custom[idx + 2] = Math.round((r / 32) * 255);
          custom[idx + 3] = 255;
        }
      }
    }
    const [or, og, ob] = sampleLutStripTrilinear(custom, 0.25, 0.4, 0.8);
    expect(or).toBeCloseTo(0.8, 2);
    expect(og).toBeCloseTo(0.6, 2);
    expect(ob).toBeCloseTo(0.25, 2);
  });

  it('composes two 33^3 LUT strips in sequence L_style(L_ai(x)) accurately (Option A)', () => {
    const aiLut = new Uint8Array(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);
    const styleLut = new Uint8Array(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);

    for (let g = 0; g < 33; g++) {
      for (let b = 0; b < 33; b++) {
        for (let r = 0; r < 33; r++) {
          const { x, y } = lut3DIndexToPixel(r, g, b);
          const idx = (y * LUT_STRIP_WIDTH + x) * 4;
          const rn = r / 32;
          const gn = g / 32;
          const bn = b / 32;
          // L_ai: brighten R by +0.15, darken B by -0.10
          aiLut[idx] = Math.round(Math.min(1, rn + 0.15) * 255);
          aiLut[idx + 1] = Math.round(gn * 255);
          aiLut[idx + 2] = Math.round(Math.max(0, bn - 0.1) * 255);
          aiLut[idx + 3] = 255;
          // L_style: swap R and G, keep B
          styleLut[idx] = Math.round(gn * 255);
          styleLut[idx + 1] = Math.round(rn * 255);
          styleLut[idx + 2] = Math.round(bn * 255);
          styleLut[idx + 3] = 255;
        }
      }
    }

    // Full composition: (0.4, 0.2, 0.6) -> L_ai -> (0.55, 0.2, 0.5) -> L_style -> (0.2, 0.55, 0.5)
    const composed = composeLutStripsRgba(aiLut, 1.0, styleLut, 1.0);
    const [cr, cg, cb] = sampleLutStripTrilinear(composed, 0.4, 0.2, 0.6);
    expect(cr).toBeCloseTo(0.2, 2);
    expect(cg).toBeCloseTo(0.55, 2);
    expect(cb).toBeCloseTo(0.5, 2);

    // Partial blend: aiAlpha=1.0, styleAlpha=0.5 -> midpoint between (0.55, 0.2, 0.5) and (0.2, 0.55, 0.5)
    const halfStyle = composeLutStripsRgba(aiLut, 1.0, styleLut, 0.5);
    const [hr, hg, hb] = sampleLutStripTrilinear(halfStyle, 0.4, 0.2, 0.6);
    expect(hr).toBeCloseTo(0.375, 2);
    expect(hg).toBeCloseTo(0.375, 2);
    expect(hb).toBeCloseTo(0.5, 2);
  });

  it('composes 1089x66 dual FG/BG AI LUT strips independently without cross-band bleed', () => {
    const bandBytes = LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4;
    const dualAi = new Uint8Array(bandBytes * 2);
    const identityStyle = createIdentityLutStripRgba();

    for (let g = 0; g < 33; g++) {
      for (let b = 0; b < 33; b++) {
        for (let r = 0; r < 33; r++) {
          const { x, y } = lut3DIndexToPixel(r, g, b);
          const idx = (y * LUT_STRIP_WIDTH + x) * 4;
          const rn = r / 32;
          const gn = g / 32;
          const bn = b / 32;
          // FG band (top 33 rows): warm lift on R (+0.20)
          dualAi[idx] = Math.round(Math.min(1, rn + 0.2) * 255);
          dualAi[idx + 1] = Math.round(gn * 255);
          dualAi[idx + 2] = Math.round(bn * 255);
          dualAi[idx + 3] = 255;
          // BG band (bottom 33 rows): cool lift on B (+0.20)
          const bgIdx = bandBytes + idx;
          dualAi[bgIdx] = Math.round(rn * 255);
          dualAi[bgIdx + 1] = Math.round(gn * 255);
          dualAi[bgIdx + 2] = Math.round(Math.min(1, bn + 0.2) * 255);
          dualAi[bgIdx + 3] = 255;
        }
      }
    }

    const composedDual = composeDualLutStripsRgba(dualAi, 1.0, identityStyle, 0.0);
    expect(composedDual.length).toBe(bandBytes * 2);
    const [fgR, fgG, fgB] = sampleLutStripTrilinear(composedDual.subarray(0, bandBytes), 0.4, 0.4, 0.4);
    const [bgR, bgG, bgB] = sampleLutStripTrilinear(composedDual.subarray(bandBytes), 0.4, 0.4, 0.4);
    expect(fgR).toBeCloseTo(0.6, 2);
    expect(fgB).toBeCloseTo(0.4, 2);
    expect(bgR).toBeCloseTo(0.4, 2);
    expect(bgB).toBeCloseTo(0.6, 2);
    expect(fgG).toBeCloseTo(0.4, 2);
    expect(bgG).toBeCloseTo(0.4, 2);
  });

  it('composes 1089x99 3-zone [skin, cloth, bg] AI LUT strips independently without cross-band bleed', () => {
    const bandBytes = LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4;
    const triAi = new Uint8Array(bandBytes * 3);
    const identityStyle = createIdentityLutStripRgba();

    for (let g = 0; g < 33; g++) {
      for (let b = 0; b < 33; b++) {
        for (let r = 0; r < 33; r++) {
          const { x, y } = lut3DIndexToPixel(r, g, b);
          const idx = (y * LUT_STRIP_WIDTH + x) * 4;
          const rn = r / 32;
          const gn = g / 32;
          const bn = b / 32;
          // Skin band (rows 0..32): +0.20 R
          triAi[idx] = Math.round(Math.min(1, rn + 0.2) * 255);
          triAi[idx + 1] = Math.round(gn * 255);
          triAi[idx + 2] = Math.round(bn * 255);
          triAi[idx + 3] = 255;
          // Cloth band (rows 33..65): +0.20 G
          const clothIdx = bandBytes + idx;
          triAi[clothIdx] = Math.round(rn * 255);
          triAi[clothIdx + 1] = Math.round(Math.min(1, gn + 0.2) * 255);
          triAi[clothIdx + 2] = Math.round(bn * 255);
          triAi[clothIdx + 3] = 255;
          // BG band (rows 66..98): +0.20 B
          const bgIdx = bandBytes * 2 + idx;
          triAi[bgIdx] = Math.round(rn * 255);
          triAi[bgIdx + 1] = Math.round(gn * 255);
          triAi[bgIdx + 2] = Math.round(Math.min(1, bn + 0.2) * 255);
          triAi[bgIdx + 3] = 255;
        }
      }
    }

    const composedTri = composeTriLutStripsRgba(triAi, 1.0, identityStyle, 0.0);
    expect(composedTri.length).toBe(bandBytes * 3);
    const [sR, sG, sB] = sampleLutStripTrilinear(composedTri.subarray(0, bandBytes), 0.4, 0.4, 0.4);
    const [cR, cG, cB] = sampleLutStripTrilinear(composedTri.subarray(bandBytes, bandBytes * 2), 0.4, 0.4, 0.4);
    const [bR, bG, bB] = sampleLutStripTrilinear(composedTri.subarray(bandBytes * 2), 0.4, 0.4, 0.4);
    expect([sR, sG, sB]).toEqual([expect.closeTo(0.6, 2), expect.closeTo(0.4, 2), expect.closeTo(0.4, 2)]);
    expect([cR, cG, cB]).toEqual([expect.closeTo(0.4, 2), expect.closeTo(0.6, 2), expect.closeTo(0.4, 2)]);
    expect([bR, bG, bB]).toEqual([expect.closeTo(0.4, 2), expect.closeTo(0.4, 2), expect.closeTo(0.6, 2)]);
  });
});

describe('liquifyMesh — 96x96 Mesh, Multi-Face Overrides, Body & Manual Strokes', () => {
  it('constructs a valid 96x96 triangle mesh topology', () => {
    const mesh = createBaseLiquifyMesh(LIQUIFY_GRID_SIZE);
    expect(mesh.vertexCount).toBe((LIQUIFY_GRID_SIZE + 1) * (LIQUIFY_GRID_SIZE + 1));
    expect(mesh.indexCount).toBe(LIQUIFY_GRID_SIZE * LIQUIFY_GRID_SIZE * 6);
    expect(mesh.positions.length).toBe(mesh.vertexCount * 2);
    expect(mesh.uvs.length).toBe(mesh.vertexCount * 2);
  });

  it('applies symmetric inward cheek/jaw displacement for slimFace and upward lift for smile, doubleChin, crownVolume', () => {
    const face = makeMockFace('f1', 0.5, 0.45, 0.28, 0.34);
    const recipe = createDefaultRecipe();
    recipe.portrait.global.liquify.slimFace = 80;
    recipe.portrait.global.liquify.smile = 75;
    recipe.portrait.global.blemish.doubleChin = 80;
    recipe.portrait.global.hair.crownVolume = 80;

    expect(hasActiveLiquify(recipe, [face], null)).toBe(true);

    const leftJawPt = { x: face.keyPoints.leftJaw[0], y: face.keyPoints.leftJaw[1] };
    const rightJawPt = { x: face.keyPoints.rightJaw[0], y: face.keyPoints.rightJaw[1] };
    const leftMouthPt = { x: face.keyPoints.leftMouth[0], y: face.keyPoints.leftMouth[1] };
    const subChinPt = { x: 0.5, y: face.keyPoints.chin[1] + 0.03 };
    const crownPt = { x: 0.5, y: face.keyPoints.forehead[1] - 0.06 };

    const [dLJ, dRJ, dLM, dDC, dCR] = computeLiquifyDisplacements(
      [leftJawPt, rightJawPt, leftMouthPt, subChinPt, crownPt],
      recipe,
      [face],
      null,
      0.75
    );

    // Left jaw pulls rightward (+x), right jaw pulls leftward (-x)
    expect(dLJ.x).toBeGreaterThan(0.005);
    expect(dRJ.x).toBeLessThan(-0.005);
    expect(Math.abs(dLJ.x + dRJ.x)).toBeLessThan(0.003);
    // Smile lifts mouth corner upward (-y)
    expect(dLM.y).toBeLessThan(-0.003);
    // Double chin pulls sub-chin upward (-y)
    expect(dDC.y).toBeLessThan(-0.005);
    // Crown volume lifts top of head upward (-y)
    expect(dCR.y).toBeLessThan(-0.008);
  });

  it('distinguishes facial-only sculpting from body/manual liquify so loose hair is never chopped by cutout', () => {
    const face = makeMockFace('f1', 0.5, 0.45, 0.28, 0.34);
    const pose = makeMockPose();
    const recipe = createDefaultRecipe();
    recipe.portrait.global.liquify.slimFace = 40;
    recipe.portrait.global.liquify.bigEyes = 20;

    // Facial-only sculpting activates liquify mesh, NOT separated body background protection
    expect(hasActiveLiquify(recipe, [face], pose)).toBe(true);
    expect(hasActiveBodyOrManualLiquify(recipe, pose)).toBe(false);

    // Body reshaping activates separated background protection
    recipe.bodyBg.body.slimWaist = 50;
    expect(hasActiveBodyOrManualLiquify(recipe, pose)).toBe(true);

    // Manual liquify brush strokes also activate separated background protection
    recipe.bodyBg.body.slimWaist = 0;
    recipe.manual.liquifyStrokes.push({
      id: 'stroke_1',
      mode: 'push',
      radius: 0.08,
      strength: 0.5,
      points: [
        { x: 0.45, y: 0.5 },
        { x: 0.48, y: 0.5 },
      ],
    });
    expect(hasActiveBodyOrManualLiquify(recipe, null)).toBe(true);
  });

  it('enlarges eyes radially outward when bigEyes > 0', () => {
    const face = makeMockFace('f1', 0.5, 0.45, 0.3, 0.36);
    const recipe = createDefaultRecipe();
    recipe.portrait.global.liquify.bigEyes = 90;

    const [ex, ey] = face.keyPoints.leftEye;
    const probeLeft = { x: ex - 0.025, y: ey };
    const probeRight = { x: ex + 0.025, y: ey };

    const [dL, dR] = computeLiquifyDisplacements([probeLeft, probeRight], recipe, [face], null, 1.0);
    // Outward radial bloat pushes left probe further left (-x) and right probe further right (+x)
    expect(dL.x).toBeLessThan(-0.0015);
    expect(dR.x).toBeGreaterThan(0.0015);
  });

  it('isolates per-face overrides cleanly across multiple detected faces', () => {
    const faceLeft = makeMockFace('face_left', 0.28, 0.45, 0.18, 0.24);
    const faceRight = makeMockFace('face_right', 0.74, 0.45, 0.18, 0.24);
    const recipe = createDefaultRecipe();
    // Global is all zeros; override ONLY face_left
    recipe.portrait.faceOverrides['face_left'] = {
      liquify: { slimFace: 90, smile: 80 },
      makeup: { lipstick: 70 },
    };

    const resolvedLeft = resolvePortraitForFace(recipe.portrait, 'face_left');
    const resolvedRight = resolvePortraitForFace(recipe.portrait, 'face_right');
    expect(resolvedLeft.liquify.slimFace).toBe(90);
    expect(resolvedLeft.makeup.lipstick).toBe(70);
    expect(resolvedRight.liquify.slimFace).toBe(0);
    expect(resolvedRight.makeup.lipstick).toBe(0);

    const probeLeftJaw = { x: faceLeft.keyPoints.leftJaw[0], y: faceLeft.keyPoints.leftJaw[1] };
    const probeRightJaw = { x: faceRight.keyPoints.leftJaw[0], y: faceRight.keyPoints.leftJaw[1] };
    const [dLeft, dRight] = computeLiquifyDisplacements(
      [probeLeftJaw, probeRightJaw],
      recipe,
      [faceLeft, faceRight],
      null,
      1.33
    );

    expect(dLeft.x).toBeGreaterThan(0.004);
    expect(Math.abs(dRight.x)).toBeLessThan(1e-5);
    expect(Math.abs(dRight.y)).toBeLessThan(1e-5);

    // Makeup signature should change when face override changes
    const sig1 = computeMakeupSignature(recipe.portrait, [faceLeft, faceRight], 800, 600);
    recipe.portrait.faceOverrides['face_right'] = { makeup: { blush: 50 } };
    const sig2 = computeMakeupSignature(recipe.portrait, [faceLeft, faceRight], 800, 600);
    expect(sig1).not.toBe(sig2);
  });

  it('applies full-body reshaping (slimWaist, longLegs, smallHead) and manual strokes safely', () => {
    const face = makeMockFace('f1', 0.5, 0.15, 0.12, 0.14);
    const pose = makeMockPose();
    const recipe = createDefaultRecipe();
    recipe.bodyBg.body.slimWaist = 90;
    recipe.bodyBg.body.longLegs = 90;
    recipe.manual.liquifyStrokes.push({
      id: 'st_1',
      mode: 'push',
      points: [
        { x: 0.2, y: 0.8 },
        { x: 0.25, y: 0.8 },
      ],
      radius: 0.1,
      strength: 80,
    });

    const waistLeft = { x: 0.41, y: 0.42 };
    const waistRight = { x: 0.59, y: 0.42 };
    const knee = { x: 0.5, y: 0.72 };
    const strokePt = { x: 0.21, y: 0.8 };
    const borderPt = { x: 0.0, y: 0.5 };

    const [dWL, dWR, dKnee, dStroke, dBorder] = computeLiquifyDisplacements(
      [waistLeft, waistRight, knee, strokePt, borderPt],
      recipe,
      [face],
      pose,
      0.75,
      true
    );

    expect(dWL.x).toBeGreaterThan(0.008);
    expect(dWR.x).toBeLessThan(-0.008);
    expect(dKnee.y).toBeGreaterThan(0.01);
    expect(dStroke.x).toBeGreaterThan(0.008);
    // Border vertex stays pinned when pinBorders = true
    expect(Math.abs(dBorder.x)).toBeLessThan(1e-6);
    expect(Math.abs(dBorder.y)).toBeLessThan(1e-6);

    // Build full mesh and verify no NaN or inverted bounds
    const mesh = buildLiquifyMeshGeometry(recipe, [face], pose, 0.75, 32, true);
    for (let i = 0; i < mesh.positions.length; i++) {
      expect(Number.isFinite(mesh.positions[i])).toBe(true);
    }
  });

  it('applies body reshaping across multiple RTMW-x detected persons in a group photo', () => {
    const faceLeft = makeMockFace('face_1', 0.25, 0.22, 0.12);
    const faceRight = makeMockFace('face_2', 0.75, 0.22, 0.12);

    const makePoseAt = (cx: number): BodyPose => {
      const lm: Array<[number, number, number]> = Array.from({ length: 33 }, () => [cx, 0.5, 0.9]);
      lm[0] = [cx, 0.22, 0.95];
      lm[11] = [cx - 0.08, 0.34, 0.95];
      lm[12] = [cx + 0.08, 0.34, 0.95];
      lm[23] = [cx - 0.06, 0.55, 0.95];
      lm[24] = [cx + 0.06, 0.55, 0.95];
      lm[25] = [cx - 0.05, 0.74, 0.9];
      lm[26] = [cx + 0.05, 0.74, 0.9];
      lm[27] = [cx - 0.05, 0.92, 0.9];
      lm[28] = [cx + 0.05, 0.92, 0.9];
      return { landmarks: lm, engine: 'rtmw_x_133', wholebodyCount: 133 };
    };

    const poseLeft = makePoseAt(0.25);
    const poseRight = makePoseAt(0.75);
    const recipe = createDefaultRecipe();
    recipe.bodyBg.body.slimWaist = 90;

    // Waist left-flank points on BOTH person 1 (x=0.25) and person 2 (x=0.75) should pull inward (+x)
    const [dP1Left, dP1Right, dP2Left, dP2Right] = computeLiquifyDisplacements(
      [
        { x: 0.19, y: 0.47 },
        { x: 0.31, y: 0.47 },
        { x: 0.69, y: 0.47 },
        { x: 0.81, y: 0.47 },
      ],
      recipe,
      [faceLeft, faceRight],
      poseLeft,
      0.75,
      true,
      [poseLeft, poseRight]
    );

    expect(dP1Left.x).toBeGreaterThan(0.004);
    expect(dP1Right.x).toBeLessThan(-0.004);
    expect(dP2Left.x).toBeGreaterThan(0.004);
    expect(dP2Right.x).toBeLessThan(-0.004);
  });
});

describe('histogram, white balance & exporter helpers', () => {
  it('computes 256-bin RGB + Luma histogram and clipping indicators', () => {
    // 100 mid-gray pixels + 10 pure white pixels (10% clipped highlights)
    const buf = new Uint8ClampedArray(110 * 4);
    for (let i = 0; i < 100; i++) {
      buf[i * 4] = 120;
      buf[i * 4 + 1] = 140;
      buf[i * 4 + 2] = 160;
      buf[i * 4 + 3] = 255;
    }
    for (let i = 100; i < 110; i++) {
      buf[i * 4] = 255;
      buf[i * 4 + 1] = 255;
      buf[i * 4 + 2] = 255;
      buf[i * 4 + 3] = 255;
    }

    const hist = computeHistogramFromRgba(buf);
    expect(hist.r.length).toBe(256);
    expect(hist.g.length).toBe(256);
    expect(hist.b.length).toBe(256);
    expect(hist.luma.length).toBe(256);
    expect(hist.r[120]).toBeGreaterThan(0.9);
    expect(hist.g[140]).toBeGreaterThan(0.9);
    expect(hist.b[160]).toBeGreaterThan(0.9);
    expect(hist.clippedHighlights).toBe(true);
    expect(hist.clippedShadows).toBe(false);
  });

  it('computes neutralizing white balance temp/tint from sampled RGB', () => {
    const coolCast = computeWhiteBalanceFromRgb(110, 128, 165);
    expect(coolCast.temp).toBeGreaterThan(15); // add warmth to neutralize blue cast

    const warmCast = computeWhiteBalanceFromRgb(170, 130, 100);
    expect(warmCast.temp).toBeLessThan(-15); // add coolness to neutralize yellow cast

    const greenCast = computeWhiteBalanceFromRgb(120, 165, 120);
    expect(greenCast.tint).toBeGreaterThan(15); // add magenta to neutralize green cast

    const neutral = computeWhiteBalanceFromRgb(128, 128, 128);
    expect(neutral.temp).toBe(0);
    expect(neutral.tint).toBe(0);
  });

  it('formats commercial export filenames cleanly', () => {
    expect(buildExportFilename('影棚肖像 · 质感特写.jpg', 'jpeg')).toBe('影棚肖像 · 质感特写_ceivi.jpg');
    expect(buildExportFilename('portrait.CR3', 'png')).toBe('portrait_ceivi.png');
    expect(buildExportFilename('shot.webp', 'webp')).toBe('shot_ceivi.webp');
  });
});

describe('CeiviEngine — Async Photo Switch & Semantic Mask Race Safety', () => {
  interface DeferredImage {
    src: string;
    resolve: () => void;
  }

  function createMockWebGL2() {
    let nextId = 1;
    let boundTex: { id: number } | null = null;
    const uploadedBytes = new Map<number, Uint8Array>();

    const gl: Record<string, unknown> = {
      MAX_TEXTURE_SIZE: 0x0d33,
      TEXTURE_2D: 0x0de1,
      TEXTURE0: 0x84c0,
      RGBA: 0x1908,
      RGBA8: 0x8058,
      RGBA16F: 0x881a,
      HALF_FLOAT: 0x140b,
      UNSIGNED_BYTE: 0x1401,
      FLOAT: 0x1406,
      LINEAR: 0x2601,
      NEAREST: 0x2600,
      CLAMP_TO_EDGE: 0x812f,
      TEXTURE_MIN_FILTER: 0x2801,
      TEXTURE_MAG_FILTER: 0x2800,
      TEXTURE_WRAP_S: 0x2802,
      TEXTURE_WRAP_T: 0x2803,
      UNPACK_FLIP_Y_WEBGL: 0x9240,
      UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
      DEPTH_TEST: 0x0b71,
      CULL_FACE: 0x0b44,
      BLEND: 0x0be2,
      SRC_ALPHA: 0x0302,
      ONE_MINUS_SRC_ALPHA: 0x0303,
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      ARRAY_BUFFER: 0x8892,
      ELEMENT_ARRAY_BUFFER: 0x8893,
      STATIC_DRAW: 0x88e4,
      DYNAMIC_DRAW: 0x88e8,
      FRAMEBUFFER: 0x8d40,
      READ_FRAMEBUFFER: 0x8ca8,
      DRAW_FRAMEBUFFER: 0x8ca9,
      COLOR_ATTACHMENT0: 0x8ce0,
      FRAMEBUFFER_COMPLETE: 0x8cd5,
      COLOR_BUFFER_BIT: 0x4000,
      TRIANGLE_STRIP: 0x0005,
      TRIANGLES: 0x0004,
      UNSIGNED_SHORT: 0x1403,
      getParameter: () => 4096,
      getExtension: () => null,
      pixelStorei: () => {},
      disable: () => {},
      enable: () => {},
      blendFunc: () => {},
      viewport: () => {},
      createShader: () => ({ id: nextId++ }),
      shaderSource: () => {},
      compileShader: () => {},
      getShaderParameter: () => true,
      getShaderInfoLog: () => '',
      deleteShader: () => {},
      createProgram: () => ({ id: nextId++ }),
      attachShader: () => {},
      linkProgram: () => {},
      getProgramParameter: () => true,
      getProgramInfoLog: () => '',
      deleteProgram: () => {},
      useProgram: () => {},
      getUniformLocation: () => ({ id: nextId++ }),
      uniform1i: () => {},
      uniform1iv: () => {},
      uniform1f: () => {},
      uniform2f: () => {},
      uniform3f: () => {},
      uniform3fv: () => {},
      uniform4f: () => {},
      uniform4fv: () => {},
      createVertexArray: () => ({ id: nextId++ }),
      bindVertexArray: () => {},
      deleteVertexArray: () => {},
      createBuffer: () => ({ id: nextId++ }),
      bindBuffer: () => {},
      bufferData: () => {},
      bufferSubData: () => {},
      deleteBuffer: () => {},
      enableVertexAttribArray: () => {},
      vertexAttribPointer: () => {},
      createFramebuffer: () => ({ id: nextId++ }),
      bindFramebuffer: () => {},
      framebufferTexture2D: () => {},
      checkFramebufferStatus: () => 0x8cd5,
      blitFramebuffer: () => {},
      deleteFramebuffer: () => {},
      createTexture: () => ({ id: nextId++ }),
      activeTexture: () => {},
      bindTexture: (_target: number, tex: { id: number } | null) => {
        boundTex = tex;
      },
      texParameteri: () => {},
      texImage2D: (...args: unknown[]) => {
        const last = args[args.length - 1];
        if (boundTex && last instanceof Uint8Array) {
          uploadedBytes.set(boundTex.id, new Uint8Array(last));
        }
      },
      deleteTexture: () => {},
      drawArrays: () => {},
      drawElements: () => {},
      readPixels: () => {},
    };

    return { gl: gl as unknown as WebGL2RenderingContext, uploadedBytes };
  }

  function makeAssets(tag: string): PhotoAiAssets {
    const base = createDefaultAiAssets();
    base.status = 'ready';
    base.photoHash = `hash_${tag}`;
    base.masks = {
      person: `/api/cache/${tag}/mask_person.png`,
      faceSkin: `/api/cache/${tag}/mask_faceSkin.png`,
      background: `/api/cache/${tag}/mask_background.png`,
    };
    return base;
  }

  it('never drops or retains stale semantic masks on setAiAssets(A) -> loadImage(B) + rapid double setAiAssets(B)', async () => {
    const { gl, uploadedBytes } = createMockWebGL2();
    const pendingImages: DeferredImage[] = [];
    const pixelByUrl: Record<string, number> = {
      '/demo/photoA.jpg': 100,
      '/demo/photoB.jpg': 110,
      '/demo/photoC.jpg': 120,
      '/api/cache/A/mask_person.png': 200,
      '/api/cache/A/mask_faceSkin.png': 190,
      '/api/cache/A/mask_background.png': 55,
      '/api/cache/B/mask_person.png': 77,
      '/api/cache/B/mask_faceSkin.png': 66,
      '/api/cache/B/mask_background.png': 188,
      '/api/cache/C/mask_person.png': 144,
      '/api/cache/C/mask_faceSkin.png': 133,
      '/api/cache/C/mask_background.png': 222,
    };

    const origImage = globalThis.Image;
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    const origRaf = globalThis.requestAnimationFrame;

    // Controllable deferred Image mock
    class MockImage {
      crossOrigin = '';
      decoding = '';
      naturalWidth = 16;
      naturalHeight = 16;
      width = 16;
      height = 16;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      private _src = '';
      get src() {
        return this._src;
      }
      set src(val: string) {
        this._src = val;
        pendingImages.push({
          src: val,
          resolve: () => {
            this.onload?.();
          },
        });
      }
    }

    const flushImagesMatching = (substr: string) => {
      for (let i = pendingImages.length - 1; i >= 0; i--) {
        if (pendingImages[i].src.includes(substr)) {
          const [item] = pendingImages.splice(i, 1);
          item.resolve();
        }
      }
    };

    let lastDrawnVal = 0;
    try {
      globalThis.Image = MockImage as unknown as typeof Image;
      globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
        void cb;
        return 1;
      }) as typeof requestAnimationFrame;

      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        contextId: string
      ) {
        if (contextId === 'webgl2') return gl;
        if (contextId === '2d') {
          return {
            imageSmoothingEnabled: true,
            imageSmoothingQuality: 'high',
            clearRect: () => {},
            drawImage: (img: { src?: string }) => {
              lastDrawnVal = pixelByUrl[img.src || ''] ?? 0;
            },
            getImageData: (_x: number, _y: number, w: number, h: number) => {
              const data = new Uint8ClampedArray(w * h * 4);
              for (let i = 0; i < data.length; i += 4) {
                data[i] = lastDrawnVal;
                data[i + 1] = lastDrawnVal;
                data[i + 2] = lastDrawnVal;
                data[i + 3] = 255;
              }
              return { data, width: w, height: h };
            },
          };
        }
        return null;
      } as unknown as typeof HTMLCanvasElement.prototype.getContext;

      const canvas = document.createElement('canvas');
      const engine = new CeiviEngine(canvas);
      const maskPackATexId = (engine as unknown as { maskPackATex: { id: number } }).maskPackATex.id;
      const maskPackBTexId = (engine as unknown as { maskPackBTex: { id: number } }).maskPackBTex.id;

      // 1. Load photo A & its masks
      const loadA = engine.loadImage('/demo/photoA.jpg');
      flushImagesMatching('/demo/photoA.jpg');
      await loadA;

      const assetsA = makeAssets('A');
      const setA = engine.setAiAssets(assetsA);
      flushImagesMatching('/api/cache/A/');
      await setA;

      expect(engine.getMaskState().hasPackedMasks).toBe(true);
      expect(engine.getMaskState().committedMaskPackSignature).toContain('/api/cache/A/mask_person.png');
      expect(uploadedBytes.get(maskPackATexId)?.[0]).toBe(200); // A person
      expect(uploadedBytes.get(maskPackBTexId)?.[1]).toBe(55); // A background

      // 2. Switch to photo B: loadImage(B) immediately clears stale A masks
      const loadB = engine.loadImage('/demo/photoB.jpg');
      expect(engine.getMaskState().hasPackedMasks).toBe(false);
      expect(engine.getMaskState().committedMaskPackSignature).toBe('');
      expect(uploadedBytes.get(maskPackATexId)?.[0]).toBe(0);

      // 3. Reproduce exact race from #49: rapid double setAiAssets(B) BEFORE B masks finish downloading!
      const assetsB = makeAssets('B');
      const setB1 = engine.setAiAssets(assetsB);
      flushImagesMatching('/demo/photoB.jpg');
      await loadB;
      // Second call arrives while first packSemanticMasks(B) is still awaiting PNG downloads
      const setB2 = engine.setAiAssets(assetsB);

      // Now finish downloading B's mask PNGs
      flushImagesMatching('/api/cache/B/');
      await Promise.all([setB1, setB2]);

      // B's masks MUST be uploaded and committed (never dropped or stuck on A's masks!)
      expect(engine.getMaskState().hasPackedMasks).toBe(true);
      expect(engine.getMaskState().hasPersonMask).toBe(true);
      expect(engine.getMaskState().committedMaskPackSignature).toContain('/api/cache/B/mask_person.png');
      expect(uploadedBytes.get(maskPackATexId)?.[0]).toBe(77); // B person
      expect(uploadedBytes.get(maskPackBTexId)?.[1]).toBe(188); // B background

      // 4. Rapid switch B -> C where an older slow mask batch finishes AFTER C's mask batch
      const loadC = engine.loadImage('/demo/photoC.jpg');
      flushImagesMatching('/demo/photoC.jpg');
      await loadC;

      const assetsC = makeAssets('C');
      const setBStale = engine.setAiAssets(assetsB);
      const setC = engine.setAiAssets(assetsC);

      // C finishes FIRST, stale B finishes SECOND
      flushImagesMatching('/api/cache/C/');
      await setC;
      flushImagesMatching('/api/cache/B/');
      await setBStale;

      // C MUST win and never be overwritten by late stale B
      expect(engine.getMaskState().committedMaskPackSignature).toContain('/api/cache/C/mask_person.png');
      expect(uploadedBytes.get(maskPackATexId)?.[0]).toBe(144);
      expect(uploadedBytes.get(maskPackBTexId)?.[1]).toBe(222);

      engine.dispose();
    } finally {
      globalThis.Image = origImage;
      HTMLCanvasElement.prototype.getContext = origGetContext;
      globalThis.requestAnimationFrame = origRaf;
    }
  });

  it('caps full-res export dimensions safely below the mobile 16.7MP canvas area limit', () => {
    const recipe = createDefaultRecipe();
    // 50MP original -> capped cleanly below MAX_SAFE_CANVAS_PIXELS
    const capped = computeSafeExportDimensions(8192, 6144, recipe, 0);
    expect(capped.capped).toBe(true);
    expect(capped.width * capped.height).toBeLessThanOrEqual(MAX_SAFE_CANVAS_PIXELS + 10_000);

    // 12MP iPhone original with 90° quarter turn -> uncapped, dimensions swapped
    recipe.geometry.quarterTurns = 1;
    const iphone = computeSafeExportDimensions(4032, 3024, recipe, 0);
    expect(iphone.capped).toBe(false);
    expect(iphone.width).toBe(3024);
    expect(iphone.height).toBe(4032);

    // 2K target long edge
    const twoK = computeSafeExportDimensions(4032, 3024, recipe, 2048);
    expect(twoK.capped).toBe(false);
    expect(Math.max(twoK.width, twoK.height)).toBe(2048);
  });

  it('handles webglcontextlost and recovers cleanly on webglcontextrestored', () => {
    const { gl } = createMockWebGL2();
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    const origRaf = globalThis.requestAnimationFrame;
    let lost = false;
    let restored = false;

    try {
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        contextId: string
      ) {
        if (contextId === 'webgl2') return gl;
        return null;
      } as unknown as typeof HTMLCanvasElement.prototype.getContext;
      globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
        void cb;
        return 1;
      }) as typeof requestAnimationFrame;

      const canvas = document.createElement('canvas');
      const engine = new CeiviEngine(canvas, {
        onContextLost: () => {
          lost = true;
        },
        onContextRestored: () => {
          restored = true;
        },
      });

      const lostEvent = new Event('webglcontextlost', { cancelable: true });
      canvas.dispatchEvent(lostEvent);
      expect(lostEvent.defaultPrevented).toBe(true);
      expect(lost).toBe(true);
      expect(engine.isContextLost()).toBe(true);

      // Rendering while lost must be a safe no-op
      expect(() => engine.renderNow()).not.toThrow();

      canvas.dispatchEvent(new Event('webglcontextrestored'));
      expect(restored).toBe(true);
      expect(engine.isContextLost()).toBe(false);

      engine.dispose();
    } finally {
      HTMLCanvasElement.prototype.getContext = origGetContext;
      globalThis.requestAnimationFrame = origRaf;
    }
  });
});

describe('SculptFlow-Pro neural flow basis synthesis (FaceSculpt-Pro + BodySculpt-Pro)', () => {
  it('enforces child autoSlim zero restraint and foot-anchored 1D longLegs with zero feet drift', () => {
    const g = 8;
    const rawFace = new Uint8Array(6 * g * g);
    // Non-zero constant slimFace du = +64/127 across face crop
    for (let i = 0; i < g * g; i++) rawFace[i] = 64;
    const faceB64 = btoa(String.fromCharCode(...rawFace));

    const zeroBody = new Uint8Array(6 * g * g);
    const bodyB64 = btoa(String.fromCharCode(...zeroBody));

    const face = makeMockFace('face_1', 0.5, 0.35, 0.25, 0.28);
    const sculptFlow = {
      faces: [
        {
          faceId: 'face_1',
          cropBox: [0.25, 0.15, 0.5, 0.4] as [number, number, number, number],
          gridSize: g,
          maxShifts: [0.07, 0.04, 0.025] as [number, number, number],
          flowsI8B64: faceB64,
          childProb: 0.44,
          elderProb: 0.01,
          isChild: true,
          femaleProb: 0.7,
          faceShape: 'round',
          yawAbs: 0.05,
          autoWeights: { slimFace: 0.3, cheekbone: 0.1, bigEyes: 0.15 },
        },
      ],
      body: {
        gridSize: g,
        maxShifts: [0.055, 0.06, 0.035] as [number, number, number],
        flowsI8B64: bodyB64,
        legParams: {
          yPelvis: 0.52,
          yKnee: 0.72,
          yAnkle: 0.88,
          yGround: 0.93,
          autoLongLegs: 0.25,
        },
        visibility: { arms: 1, waist: 1, neck: 1, legs: 1 },
        autoWeights: { slimArms: 0.2, slimWaist: 0.2, swanNeck: 0.15, longLegs: 0.25 },
      },
      bgRevealMaskUrl: null,
    };

    // 1. Child face with autoSlim=100 MUST produce exact 0 displacement on face!
    const childRecipe = createDefaultRecipe();
    childRecipe.portrait.global.liquify.autoSlim = 100;
    const [dChildFace] = computeLiquifyDisplacements(
      [{ x: 0.5, y: 0.35 }],
      childRecipe,
      [face],
      null,
      1.0,
      true,
      undefined,
      sculptFlow
    );
    expect(Math.abs(dChildFace.x)).toBeLessThan(1e-6);
    expect(Math.abs(dChildFace.y)).toBeLessThan(1e-6);

    // 2. Foot-anchored longLegs=100 lifts waist/pelvis upward (-y) while keeping feet (>= yAnkle=0.88) strictly fixed (0 drift)!
    const legsRecipe = createDefaultRecipe();
    legsRecipe.bodyBg.body.longLegs = 100;
    const [dPelvis, dFeet] = computeLiquifyDisplacements(
      [
        { x: 0.5, y: 0.55 },
        { x: 0.5, y: 0.92 },
      ],
      legsRecipe,
      [face],
      null,
      1.0,
      true,
      undefined,
      sculptFlow
    );
    expect(dPelvis.y).toBeLessThan(-0.005);
    expect(Math.abs(dFeet.y)).toBeLessThan(1e-6);
  });

  it('resolves shape-differentiated auto face weights and respects manual slider overrides down to 0', () => {
    const baseFace = {
      faceId: 'face_1',
      cropBox: [0.53, 0.25, 0.38, 0.25] as [number, number, number, number],
      gridSize: 48,
      maxShifts: [0.07, 0.04, 0.025] as [number, number, number],
      flowsI8B64: '',
      childProb: 0.001,
      elderProb: 0.0,
      isChild: false,
      femaleProb: 0.997,
      faceShape: 'long' as const,
      yawAbs: 0.35,
      autoWeights: { slimFace: 0.0254, cheekbone: 0.0042, bigEyes: 0.0717 },
    };

    const profileLongEff = resolveEffectiveAutoFaceWeights(baseFace);
    expect(profileLongEff.slimFace).toBeGreaterThanOrEqual(0.20);
    expect(profileLongEff.cheekbone).toBeGreaterThanOrEqual(0.08);
    expect(profileLongEff.bigEyes).toBeGreaterThanOrEqual(0.12);

    // True per-face differentiation: fuller round face gets stronger auto slimming than slim frontal long face
    const frontalLongEff = resolveEffectiveAutoFaceWeights({ ...baseFace, yawAbs: 0.05 });
    const roundEff = resolveEffectiveAutoFaceWeights({
      ...baseFace,
      faceShape: 'round',
      yawAbs: 0.05,
      autoWeights: { slimFace: 0.35, cheekbone: 0.14, bigEyes: 0.16 },
    });
    expect(roundEff.slimFace).toBeGreaterThan(frontalLongEff.slimFace + 0.15);

    const maleEff = resolveEffectiveAutoFaceWeights({ ...baseFace, femaleProb: 0.05 });
    expect(maleEff.slimFace).toBeGreaterThanOrEqual(0.06);
    expect(maleEff.slimFace).toBeLessThanOrEqual(0.16);
    expect(maleEff.cheekbone).toBe(0);
    expect(maleEff.bigEyes).toBe(0);

    const childEff = resolveEffectiveAutoFaceWeights({ ...baseFace, isChild: true, childProb: 0.65 });
    expect(childEff).toEqual({ slimFace: 0, cheekbone: 0, bigEyes: 0 });

    // Bidirectional override: touching liquify.slimFace to 0 MUST disable autoSlim displacement on that channel!
    const g = 8;
    const rawFace = new Uint8Array(6 * g * g);
    for (let i = 0; i < g * g; i++) rawFace[i] = 64;
    const faceB64 = btoa(String.fromCharCode(...rawFace));
    const face = makeMockFace('face_1', 0.5, 0.35, 0.25, 0.28);
    const sfAdult = {
      faces: [
        {
          ...baseFace,
          cropBox: [0.25, 0.15, 0.5, 0.4] as [number, number, number, number],
          gridSize: g,
          flowsI8B64: faceB64,
        },
      ],
      body: null,
      bgRevealMaskUrl: null,
    };

    const autoRecipe = createDefaultRecipe();
    autoRecipe.portrait.global.liquify.autoSlim = 60;
    const [dAuto] = computeLiquifyDisplacements([{ x: 0.5, y: 0.35 }], autoRecipe, [face], null, 1.0, true, undefined, sfAdult);
    expect(Math.abs(dAuto.x)).toBeGreaterThan(1e-4);

    // Now user drags 瘦脸 slider left to 0 -> marked in beautyAuto.touched -> displacement becomes 0!
    const overrideZeroRecipe = createDefaultRecipe();
    overrideZeroRecipe.portrait.global.liquify.autoSlim = 60;
    overrideZeroRecipe.portrait.global.liquify.slimFace = 0;
    overrideZeroRecipe.beautyAuto = { amount: 60, touched: ['liquify.slimFace'] };
    const [dZero] = computeLiquifyDisplacements(
      [{ x: 0.5, y: 0.35 }],
      overrideZeroRecipe,
      [face],
      null,
      1.0,
      true,
      undefined,
      sfAdult
    );
    expect(Math.abs(dZero.x)).toBeLessThan(1e-6);
  });
});



