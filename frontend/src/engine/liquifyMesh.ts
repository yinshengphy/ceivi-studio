import {
  resolvePortraitForFace,
  type BodyBgSettings,
  type BodyPose,
  type DetectedFace,
  type EditRecipe,
  type LiquifyStroke,
  type PortraitSettings,
  type SculptFlowAssets,
  type SculptFlowBodyItem,
  type SculptFlowFaceItem,
} from '../types/recipe';

export const LIQUIFY_GRID_SIZE = 96;

export interface Vec2 {
  x: number;
  y: number;
}

export interface LiquifyMeshGeometry {
  gridSize: number;
  vertexCount: number;
  indexCount: number;
  /** Interleaved or separate Float32Arrays: positions (deformed dst in [0,1]) and uvs (rest src in [0,1]) */
  positions: Float32Array;
  uvs: Float32Array;
  indices: Uint16Array;
}

interface PushOp {
  kind: 'push';
  cx: number;
  cy: number;
  dx: number;
  dy: number;
  rx: number;
  ry: number;
}

interface RadialOp {
  kind: 'radial';
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  /** Positive = bloat (outward), Negative = pinch (inward) */
  strength: number;
  /** Optional axis scaling: [scaleX, scaleY] (default 1, 1) */
  sx: number;
  sy: number;
}

interface StretchYOp {
  kind: 'stretchY';
  xMin: number;
  xMax: number;
  yStart: number;
  yEnd: number;
  /** Vertical expansion factor in normalized image coordinates */
  amount: number;
}

type WarpOp = PushOp | RadialOp | StretchYOp;

/**
 * Extract canonical face anchors in normalized [0..1] top-down coordinates
 * from MediaPipe 468/478 landmarks, keyPoints, or bbox fallback.
 */
export interface FaceAnchors {
  center: Vec2;
  faceW: number;
  faceH: number;
  axisX: Vec2; // unit vector pointing viewer-left -> viewer-right
  axisY: Vec2; // unit vector pointing top -> bottom (forehead -> chin)
  foreheadTop: Vec2;
  chin: Vec2;
  leftTemple: Vec2;
  rightTemple: Vec2;
  leftCheek: Vec2;
  rightCheek: Vec2;
  leftJaw: Vec2;
  rightJaw: Vec2;
  leftLowerJaw: Vec2;
  rightLowerJaw: Vec2;
  leftEye: Vec2;
  rightEye: Vec2;
  leftEyeOuter: Vec2;
  rightEyeOuter: Vec2;
  leftEyeLower: Vec2;
  rightEyeLower: Vec2;
  eyeRadius: number;
  noseBridge: Vec2;
  noseTip: Vec2;
  leftNoseWing: Vec2;
  rightNoseWing: Vec2;
  mouthCenter: Vec2;
  leftMouth: Vec2;
  rightMouth: Vec2;
  upperLip: Vec2;
  lowerLip: Vec2;
}

function pt(lm: Array<[number, number]>, idx: number): Vec2 | null {
  if (idx >= 0 && idx < lm.length && lm[idx] && lm[idx].length >= 2) {
    return { x: lm[idx][0], y: lm[idx][1] };
  }
  return null;
}

function kp(map: Record<string, [number, number]> | undefined, ...keys: string[]): Vec2 | null {
  if (!map) return null;
  for (const k of keys) {
    const v = map[k];
    if (v && v.length >= 2) return { x: v[0], y: v[1] };
  }
  return null;
}

function mid(a: Vec2, b: Vec2): Vec2 {
  return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
}

function dist(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function extractFaceAnchors(face: DetectedFace): FaceAnchors {
  const [bx, by, bw, bh] = face.bbox;
  const lm = face.landmarks ?? [];
  const kps = face.keyPoints;
  const hasFullLm = lm.length >= 468;

  const fallback = (rx: number, ry: number): Vec2 => ({
    x: bx + bw * rx,
    y: by + bh * ry,
  });

  const foreheadTop =
    (hasFullLm && pt(lm, 10)) || kp(kps, 'forehead', 'foreheadTop') || fallback(0.5, 0.06);
  const chin = (hasFullLm && pt(lm, 152)) || kp(kps, 'chin') || fallback(0.5, 0.96);

  // Left = viewer's left (smaller x in frontal portrait)
  const leftEyeInner = (hasFullLm && pt(lm, 133)) || fallback(0.41, 0.39);
  const leftEyeOuter = (hasFullLm && pt(lm, 33)) || fallback(0.24, 0.39);
  const leftEyeUpper = (hasFullLm && pt(lm, 159)) || fallback(0.32, 0.36);
  const leftEyeLower = (hasFullLm && pt(lm, 145)) || fallback(0.32, 0.42);
  const leftEye =
    (lm.length >= 478 && pt(lm, 468)) ||
    (hasFullLm && mid(mid(leftEyeInner, leftEyeOuter), mid(leftEyeUpper, leftEyeLower))) ||
    kp(kps, 'leftEye', 'left_eye') ||
    fallback(0.32, 0.39);

  const rightEyeInner = (hasFullLm && pt(lm, 362)) || fallback(0.59, 0.39);
  const rightEyeOuter = (hasFullLm && pt(lm, 263)) || fallback(0.76, 0.39);
  const rightEyeUpper = (hasFullLm && pt(lm, 386)) || fallback(0.68, 0.36);
  const rightEyeLower = (hasFullLm && pt(lm, 374)) || fallback(0.68, 0.42);
  const rightEye =
    (lm.length >= 478 && pt(lm, 473)) ||
    (hasFullLm && mid(mid(rightEyeInner, rightEyeOuter), mid(rightEyeUpper, rightEyeLower))) ||
    kp(kps, 'rightEye', 'right_eye') ||
    fallback(0.68, 0.39);

  const leftTemple = (hasFullLm && pt(lm, 127)) || kp(kps, 'leftTemple') || fallback(0.08, 0.32);
  const rightTemple = (hasFullLm && pt(lm, 356)) || kp(kps, 'rightTemple') || fallback(0.92, 0.32);

  const leftCheek =
    (hasFullLm && pt(lm, 234)) || kp(kps, 'leftCheek', 'leftCheekbone') || fallback(0.06, 0.50);
  const rightCheek =
    (hasFullLm && pt(lm, 454)) || kp(kps, 'rightCheek', 'rightCheekbone') || fallback(0.94, 0.50);

  const leftJaw = (hasFullLm && pt(lm, 172)) || kp(kps, 'leftJaw') || fallback(0.16, 0.74);
  const rightJaw = (hasFullLm && pt(lm, 397)) || kp(kps, 'rightJaw') || fallback(0.84, 0.74);

  const leftLowerJaw = (hasFullLm && pt(lm, 149)) || fallback(0.30, 0.88);
  const rightLowerJaw = (hasFullLm && pt(lm, 378)) || fallback(0.70, 0.88);

  const noseBridge = (hasFullLm && pt(lm, 6)) || fallback(0.5, 0.44);
  const noseTip = (hasFullLm && pt(lm, 1)) || kp(kps, 'noseTip', 'nose') || fallback(0.5, 0.58);
  const leftNoseWing = (hasFullLm && pt(lm, 129)) || fallback(0.41, 0.59);
  const rightNoseWing = (hasFullLm && pt(lm, 358)) || fallback(0.59, 0.59);

  const leftMouth = (hasFullLm && pt(lm, 61)) || kp(kps, 'leftMouth') || fallback(0.35, 0.76);
  const rightMouth = (hasFullLm && pt(lm, 291)) || kp(kps, 'rightMouth') || fallback(0.65, 0.76);
  const upperLip = (hasFullLm && pt(lm, 0)) || fallback(0.5, 0.73);
  const lowerLip = (hasFullLm && pt(lm, 17)) || fallback(0.5, 0.80);
  const mouthCenter = mid(leftMouth, rightMouth);

  // Face local axes (handle tilted heads naturally!)
  const eyeVecX = rightEye.x - leftEye.x;
  const eyeVecY = rightEye.y - leftEye.y;
  const eyeLen = Math.hypot(eyeVecX, eyeVecY) || 1;
  const axisX: Vec2 = { x: eyeVecX / eyeLen, y: eyeVecY / eyeLen };
  const axisY: Vec2 = { x: -axisX.y, y: axisX.x };

  const faceW = Math.max(dist(leftCheek, rightCheek), bw * 0.85, 0.04);
  const faceH = Math.max(dist(foreheadTop, chin), bh * 0.85, 0.05);
  const eyeRadius = Math.max(dist(leftEyeOuter, leftEyeInner) * 0.85, faceW * 0.14);
  const center = mid(foreheadTop, chin);

  return {
    center,
    faceW,
    faceH,
    axisX,
    axisY,
    foreheadTop,
    chin,
    leftTemple,
    rightTemple,
    leftCheek,
    rightCheek,
    leftJaw,
    rightJaw,
    leftLowerJaw,
    rightLowerJaw,
    leftEye,
    rightEye,
    leftEyeOuter,
    rightEyeOuter,
    leftEyeLower,
    rightEyeLower,
    eyeRadius,
    noseBridge,
    noseTip,
    leftNoseWing,
    rightNoseWing,
    mouthCenter,
    leftMouth,
    rightMouth,
    upperLip,
    lowerLip,
  };
}

/**
 * Build warp operations for one face given its resolved PortraitSettings.
 */
function buildFaceWarpOps(
  face: DetectedFace,
  settings: PortraitSettings,
  aspect: number,
  ops: WarpOp[],
  skipNeuralFace: boolean = false,
  faceTouched?: ReadonlySet<string>
): void {
  const a = extractFaceAnchors(face);
  const lq = settings.liquify;
  const auto = skipNeuralFace ? 0 : (lq.autoSlim || 0) / 100;
  const slimOverridden = Boolean(faceTouched?.has('liquify.slimFace'));
  const eyesOverridden = Boolean(faceTouched?.has('liquify.bigEyes'));

  const slimFace = skipNeuralFace
    ? 0
    : Math.max(-1, Math.min(1, slimOverridden ? lq.slimFace / 100 : lq.slimFace / 100 + auto * 0.36));
  const narrowFace = Math.max(-1, Math.min(1, lq.narrowFace / 100 + (slimOverridden ? 0 : auto * 0.14)));
  const smallFace = Math.max(-1, Math.min(1, lq.smallFace / 100 + (slimOverridden ? 0 : auto * 0.14)));
  const jawline = Math.max(-1, Math.min(1, lq.jawline / 100 + (slimOverridden ? 0 : auto * 0.28)));
  const chinLength = lq.chinLength / 100;
  const cheekbone = skipNeuralFace
    ? 0
    : Math.max(-1, Math.min(1, lq.cheekbone / 100 + (slimOverridden ? 0 : auto * 0.16)));
  const temple = lq.temple / 100;
  const forehead = lq.forehead / 100;

  const bigEyes = skipNeuralFace
    ? 0
    : Math.max(-1, Math.min(1, eyesOverridden ? lq.bigEyes / 100 : lq.bigEyes / 100 + auto * 0.16));
  const eyeDistance = lq.eyeDistance / 100;
  const eyeTilt = lq.eyeTilt / 100;
  const lowerEyelid = lq.lowerEyelid / 100;

  const slimNose = Math.max(-1, Math.min(1, lq.slimNose / 100 + auto * 0.15));
  const noseWing = lq.noseWing / 100;
  const noseTip = lq.noseTip / 100;

  const smile = lq.smile / 100;
  const mouthWidth = lq.mouthWidth / 100;
  const lipPlump = lq.lipPlump / 100;

  const doubleChin = (settings.blemish.doubleChin || 0) / 100;
  const crownVolume = (settings.hair.crownVolume || 0) / 100;

  // Helper to convert circular radius in X into (rx, ry) accounting for image aspect
  const circleR = (rNormW: number): { rx: number; ry: number } => ({
    rx: rNormW,
    ry: rNormW * aspect,
  });

  // 1. Slim Face (pull left & right cheeks + jaws gently inward toward midline — natural studio anatomy)
  if (Math.abs(slimFace) > 1e-3) {
    const mag = slimFace * a.faceW * 0.078;
    const r = a.faceW * 0.44;
    ops.push({
      kind: 'push',
      cx: a.leftJaw.x,
      cy: a.leftJaw.y,
      dx: a.axisX.x * mag - a.axisY.x * mag * 0.12,
      dy: a.axisX.y * mag - a.axisY.y * mag * 0.12,
      rx: r,
      ry: a.faceH * 0.34,
    });
    ops.push({
      kind: 'push',
      cx: a.rightJaw.x,
      cy: a.rightJaw.y,
      dx: -a.axisX.x * mag - a.axisY.x * mag * 0.12,
      dy: -a.axisX.y * mag - a.axisY.y * mag * 0.12,
      rx: r,
      ry: a.faceH * 0.34,
    });
    const cheekMidL = mid(a.leftCheek, a.leftJaw);
    const cheekMidR = mid(a.rightCheek, a.rightJaw);
    ops.push({
      kind: 'push',
      cx: cheekMidL.x,
      cy: cheekMidL.y,
      dx: a.axisX.x * mag * 0.72,
      dy: a.axisX.y * mag * 0.72,
      rx: r * 0.85,
      ry: a.faceH * 0.28,
    });
    ops.push({
      kind: 'push',
      cx: cheekMidR.x,
      cy: cheekMidR.y,
      dx: -a.axisX.x * mag * 0.72,
      dy: -a.axisX.y * mag * 0.72,
      rx: r * 0.85,
      ry: a.faceH * 0.28,
    });
  }

  // 2. Narrow Face (horizontal compression across entire face width)
  if (Math.abs(narrowFace) > 1e-3) {
    ops.push({
      kind: 'radial',
      cx: a.center.x,
      cy: a.center.y + a.faceH * 0.05,
      rx: a.faceW * 0.78,
      ry: a.faceH * 0.68,
      strength: -narrowFace * 0.14,
      sx: 1.0,
      sy: 0.15,
    });
  }

  // 3. Small Face (uniform gentle pinch around face center)
  if (Math.abs(smallFace) > 1e-3) {
    ops.push({
      kind: 'radial',
      cx: a.center.x,
      cy: a.center.y,
      rx: a.faceW * 0.85,
      ry: a.faceH * 0.82,
      strength: -smallFace * 0.12,
      sx: 1.0,
      sy: 1.0,
    });
  }

  // 4. Jawline (tighten lower jaw angles cleanly toward chin without pointy chin artifact)
  if (Math.abs(jawline) > 1e-3) {
    const mag = jawline * a.faceW * 0.068;
    ops.push({
      kind: 'push',
      cx: a.leftLowerJaw.x,
      cy: a.leftLowerJaw.y,
      dx: a.axisX.x * mag - a.axisY.x * mag * 0.35,
      dy: a.axisX.y * mag - a.axisY.y * mag * 0.35,
      rx: a.faceW * 0.34,
      ry: a.faceH * 0.24,
    });
    ops.push({
      kind: 'push',
      cx: a.rightLowerJaw.x,
      cy: a.rightLowerJaw.y,
      dx: -a.axisX.x * mag - a.axisY.x * mag * 0.35,
      dy: -a.axisX.y * mag - a.axisY.y * mag * 0.35,
      rx: a.faceW * 0.34,
      ry: a.faceH * 0.24,
    });
  }

  // 5. Chin Length (+ lengthens downward, - shortens upward)
  if (Math.abs(chinLength) > 1e-3) {
    const mag = chinLength * a.faceH * 0.085;
    ops.push({
      kind: 'push',
      cx: a.chin.x,
      cy: a.chin.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: a.faceW * 0.38,
      ry: a.faceH * 0.26,
    });
  }

  // 6. Cheekbone (+ slims prominent cheekbones inward)
  if (Math.abs(cheekbone) > 1e-3) {
    const mag = cheekbone * a.faceW * 0.072;
    ops.push({
      kind: 'push',
      cx: a.leftCheek.x,
      cy: a.leftCheek.y,
      dx: a.axisX.x * mag,
      dy: a.axisX.y * mag,
      rx: a.faceW * 0.32,
      ry: a.faceH * 0.24,
    });
    ops.push({
      kind: 'push',
      cx: a.rightCheek.x,
      cy: a.rightCheek.y,
      dx: -a.axisX.x * mag,
      dy: -a.axisX.y * mag,
      rx: a.faceW * 0.32,
      ry: a.faceH * 0.24,
    });
  }

  // 7. Temple (+ fuller temples outward, - narrower inward)
  if (Math.abs(temple) > 1e-3) {
    const mag = temple * a.faceW * 0.07;
    ops.push({
      kind: 'push',
      cx: a.leftTemple.x,
      cy: a.leftTemple.y,
      dx: -a.axisX.x * mag,
      dy: -a.axisX.y * mag,
      rx: a.faceW * 0.28,
      ry: a.faceH * 0.22,
    });
    ops.push({
      kind: 'push',
      cx: a.rightTemple.x,
      cy: a.rightTemple.y,
      dx: a.axisX.x * mag,
      dy: a.axisX.y * mag,
      rx: a.faceW * 0.28,
      ry: a.faceH * 0.22,
    });
  }

  // 8. Forehead (+ taller forehead pushing hairline up, - shorter hairline down)
  if (Math.abs(forehead) > 1e-3) {
    const mag = -forehead * a.faceH * 0.075;
    ops.push({
      kind: 'push',
      cx: a.foreheadTop.x,
      cy: a.foreheadTop.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: a.faceW * 0.56,
      ry: a.faceH * 0.26,
    });
  }

  // 9. Big Eyes (radial enlargement centered on each eye — refined natural ratio)
  if (Math.abs(bigEyes) > 1e-3) {
    const er = circleR(a.eyeRadius * 1.38);
    const s = bigEyes * 0.18;
    ops.push({ kind: 'radial', cx: a.leftEye.x, cy: a.leftEye.y, rx: er.rx, ry: er.ry, strength: s, sx: 1, sy: 1.06 });
    ops.push({ kind: 'radial', cx: a.rightEye.x, cy: a.rightEye.y, rx: er.rx, ry: er.ry, strength: s, sx: 1, sy: 1.06 });
  }

  // 10. Eye Distance (+ wider apart, - closer together)
  if (Math.abs(eyeDistance) > 1e-3) {
    const mag = eyeDistance * a.faceW * 0.05;
    const er = circleR(a.eyeRadius * 1.4);
    ops.push({
      kind: 'push',
      cx: a.leftEye.x,
      cy: a.leftEye.y,
      dx: -a.axisX.x * mag,
      dy: -a.axisX.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
    ops.push({
      kind: 'push',
      cx: a.rightEye.x,
      cy: a.rightEye.y,
      dx: a.axisX.x * mag,
      dy: a.axisX.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
  }

  // 11. Eye Tilt (+ lifts outer eye corners up for fox/cat eye, - gentle puppy eye)
  if (Math.abs(eyeTilt) > 1e-3) {
    const mag = -eyeTilt * a.faceH * 0.048;
    const er = circleR(a.eyeRadius * 1.15);
    ops.push({
      kind: 'push',
      cx: a.leftEyeOuter.x,
      cy: a.leftEyeOuter.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
    ops.push({
      kind: 'push',
      cx: a.rightEyeOuter.x,
      cy: a.rightEyeOuter.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
  }

  // 12. Lower Eyelid (眼睑下至: subtly lowers outer lower eyelid)
  if (lowerEyelid > 1e-3) {
    const mag = lowerEyelid * a.faceH * 0.032;
    const er = circleR(a.eyeRadius * 0.95);
    const lTarget = mid(a.leftEyeLower, a.leftEyeOuter);
    const rTarget = mid(a.rightEyeLower, a.rightEyeOuter);
    ops.push({
      kind: 'push',
      cx: lTarget.x,
      cy: lTarget.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
    ops.push({
      kind: 'push',
      cx: rTarget.x,
      cy: rTarget.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: er.rx,
      ry: er.ry,
    });
  }

  // 13. Slim Nose (horizontal pinch along nose bridge + tip)
  if (Math.abs(slimNose) > 1e-3) {
    const noseMid = mid(a.noseBridge, a.noseTip);
    ops.push({
      kind: 'radial',
      cx: noseMid.x,
      cy: noseMid.y,
      rx: a.faceW * 0.24,
      ry: a.faceH * 0.22,
      strength: -slimNose * 0.16,
      sx: 1.0,
      sy: 0.1,
    });
  }

  // 14. Nose Wing (pull alar wings inward toward nose tip)
  if (Math.abs(noseWing) > 1e-3) {
    const mag = noseWing * a.faceW * 0.055;
    const r = circleR(a.faceW * 0.16);
    ops.push({
      kind: 'push',
      cx: a.leftNoseWing.x,
      cy: a.leftNoseWing.y,
      dx: a.axisX.x * mag,
      dy: a.axisX.y * mag,
      rx: r.rx,
      ry: r.ry,
    });
    ops.push({
      kind: 'push',
      cx: a.rightNoseWing.x,
      cy: a.rightNoseWing.y,
      dx: -a.axisX.x * mag,
      dy: -a.axisX.y * mag,
      rx: r.rx,
      ry: r.ry,
    });
  }

  // 15. Nose Tip (+ refined & slightly lifted tip)
  if (Math.abs(noseTip) > 1e-3) {
    const r = circleR(a.faceW * 0.14);
    ops.push({
      kind: 'push',
      cx: a.noseTip.x,
      cy: a.noseTip.y,
      dx: -a.axisY.x * noseTip * a.faceH * 0.036,
      dy: -a.axisY.y * noseTip * a.faceH * 0.036,
      rx: r.rx,
      ry: r.ry,
    });
    ops.push({
      kind: 'radial',
      cx: a.noseTip.x,
      cy: a.noseTip.y,
      rx: r.rx,
      ry: r.ry,
      strength: -noseTip * 0.11,
      sx: 1,
      sy: 0.7,
    });
  }

  // 16. Smile (lift mouth corners up & subtly outward)
  if (Math.abs(smile) > 1e-3) {
    const up = -smile * a.faceH * 0.052;
    const out = smile * a.faceW * 0.02;
    const r = circleR(a.faceW * 0.22);
    ops.push({
      kind: 'push',
      cx: a.leftMouth.x,
      cy: a.leftMouth.y,
      dx: a.axisY.x * up - a.axisX.x * out,
      dy: a.axisY.y * up - a.axisX.y * out,
      rx: r.rx,
      ry: r.ry,
    });
    ops.push({
      kind: 'push',
      cx: a.rightMouth.x,
      cy: a.rightMouth.y,
      dx: a.axisY.x * up + a.axisX.x * out,
      dy: a.axisY.y * up + a.axisX.y * out,
      rx: r.rx,
      ry: r.ry,
    });
  }

  // 17. Mouth Width
  if (Math.abs(mouthWidth) > 1e-3) {
    const mag = mouthWidth * a.faceW * 0.058;
    const r = circleR(a.faceW * 0.2);
    ops.push({
      kind: 'push',
      cx: a.leftMouth.x,
      cy: a.leftMouth.y,
      dx: -a.axisX.x * mag,
      dy: -a.axisX.y * mag,
      rx: r.rx,
      ry: r.ry,
    });
    ops.push({
      kind: 'push',
      cx: a.rightMouth.x,
      cy: a.rightMouth.y,
      dx: a.axisX.x * mag,
      dy: a.axisX.y * mag,
      rx: r.rx,
      ry: r.ry,
    });
  }

  // 18. Lip Plump (expand upper/lower lip vertically)
  if (Math.abs(lipPlump) > 1e-3) {
    ops.push({
      kind: 'radial',
      cx: a.mouthCenter.x,
      cy: a.mouthCenter.y,
      rx: a.faceW * 0.26,
      ry: a.faceH * 0.14,
      strength: lipPlump * 0.22,
      sx: 0.25,
      sy: 1.0,
    });
  }

  // 19. Double Chin tightening (pull sub-chin tissue upward toward chin)
  if (doubleChin > 1e-3) {
    const subChin: Vec2 = {
      x: a.chin.x + a.axisY.x * a.faceH * 0.12,
      y: a.chin.y + a.axisY.y * a.faceH * 0.12,
    };
    const mag = -doubleChin * a.faceH * 0.085;
    ops.push({
      kind: 'push',
      cx: subChin.x,
      cy: subChin.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: a.faceW * 0.42,
      ry: a.faceH * 0.22,
    });
  }

  // 20. Crown Volume (高颅顶: gently lift top hair dome upward)
  if (crownVolume > 1e-3) {
    const crownPt: Vec2 = {
      x: a.foreheadTop.x - a.axisY.x * a.faceH * 0.24,
      y: a.foreheadTop.y - a.axisY.y * a.faceH * 0.24,
    };
    const mag = -crownVolume * a.faceH * 0.115;
    ops.push({
      kind: 'push',
      cx: crownPt.x,
      cy: crownPt.y,
      dx: a.axisY.x * mag,
      dy: a.axisY.y * mag,
      rx: a.faceW * 0.68,
      ry: a.faceH * 0.38,
    });
  }
}

/**
 * Build warp operations for full-body reshaping using MediaPipe 33-point Pose landmarks
 * (with smart geometric fallback if Pose is unavailable or partial).
 */
function buildBodyWarpOps(
  body: BodyBgSettings['body'],
  pose: BodyPose | null,
  faces: DetectedFace[],
  aspect: number,
  ops: WarpOp[],
  skipNeuralBody: boolean = false
): void {
  const auto = skipNeuralBody ? 0 : (body.autoShape || 0) / 100;
  const touched = new Set(body.autoTouched ?? []);
  const slimBody = Math.max(-1, Math.min(1, body.slimBody / 100 + auto * 0.35));
  const longLegs = skipNeuralBody
    ? 0
    : Math.max(0, Math.min(1, touched.has('longLegs') ? body.longLegs / 100 : body.longLegs / 100 + auto * 0.45));
  const slimWaist = skipNeuralBody
    ? 0
    : Math.max(0, Math.min(1, touched.has('slimWaist') ? body.slimWaist / 100 : body.slimWaist / 100 + auto * 0.55));
  const slimArms = skipNeuralBody
    ? 0
    : Math.max(0, Math.min(1, touched.has('slimArms') ? body.slimArms / 100 : body.slimArms / 100 + auto * 0.3));
  const smallHead = Math.max(0, Math.min(1, body.smallHead / 100 + auto * 0.2));
  const swanNeck = skipNeuralBody
    ? 0
    : Math.max(0, Math.min(1, touched.has('swanNeck') ? body.swanNeck / 100 : body.swanNeck / 100 + auto * 0.25));

  if (
    Math.abs(slimBody) < 1e-3 &&
    longLegs < 1e-3 &&
    slimWaist < 1e-3 &&
    slimArms < 1e-3 &&
    smallHead < 1e-3 &&
    swanNeck < 1e-3
  ) {
    return;
  }

  const lm = pose?.landmarks ?? [];
  const getPosePt = (idx: number, minVis = 0.2): Vec2 | null => {
    if (idx < lm.length && lm[idx] && lm[idx].length >= 2) {
      const vis = lm[idx].length >= 3 ? lm[idx][2] : 1;
      if (vis >= minVis) return { x: lm[idx][0], y: lm[idx][1] };
    }
    return null;
  };

  // Match this pose to its nearest detected face (for accurate multi-person group reshaping)
  const poseNose = getPosePt(0, 0.15);
  const sh11Init = getPosePt(11, 0.15);
  const sh12Init = getPosePt(12, 0.15);
  const poseHeadHint: Vec2 | null =
    poseNose ??
    (sh11Init && sh12Init
      ? { x: (sh11Init.x + sh12Init.x) * 0.5, y: Math.max(0.05, (sh11Init.y + sh12Init.y) * 0.5 - 0.08) }
      : null);

  let matchedFace: DetectedFace | undefined = faces[0];
  if (poseHeadHint && faces.length > 1) {
    let bestD = Infinity;
    for (const f of faces) {
      const fcx = f.bbox[0] + f.bbox[2] * 0.5;
      const fcy = f.bbox[1] + f.bbox[3] * 0.48;
      const d = Math.hypot(fcx - poseHeadHint.x, fcy - poseHeadHint.y);
      if (d < bestD) {
        bestD = d;
        matchedFace = f;
      }
    }
    if (bestD > 0.28) {
      matchedFace = undefined;
    }
  }

  const headCenter: Vec2 = matchedFace
    ? { x: matchedFace.bbox[0] + matchedFace.bbox[2] * 0.5, y: matchedFace.bbox[1] + matchedFace.bbox[3] * 0.48 }
    : poseHeadHint ?? { x: 0.5, y: 0.2 };
  const headW = matchedFace ? matchedFace.bbox[2] : 0.16;
  const headH = matchedFace ? matchedFace.bbox[3] : 0.16;

  // Note: in MediaPipe Pose, index 11 is person's left shoulder (viewer right), 12 is person's right shoulder (viewer left).
  const sh11 = getPosePt(11);
  const sh12 = getPosePt(12);
  let leftShoulder: Vec2;
  let rightShoulder: Vec2;
  if (sh11 && sh12) {
    leftShoulder = sh11.x < sh12.x ? sh11 : sh12;
    rightShoulder = sh11.x < sh12.x ? sh12 : sh11;
  } else {
    leftShoulder = { x: headCenter.x - headW * 0.95, y: headCenter.y + headH * 0.95 };
    rightShoulder = { x: headCenter.x + headW * 0.95, y: headCenter.y + headH * 0.95 };
  }

  const shoulderMid = mid(leftShoulder, rightShoulder);
  const shoulderW = Math.max(dist(leftShoulder, rightShoulder), headW * 1.4, 0.14);

  const hip23 = getPosePt(23);
  const hip24 = getPosePt(24);
  let leftHip: Vec2;
  let rightHip: Vec2;
  if (hip23 && hip24) {
    leftHip = hip23.x < hip24.x ? hip23 : hip24;
    rightHip = hip23.x < hip24.x ? hip24 : hip23;
  } else {
    leftHip = { x: shoulderMid.x - shoulderW * 0.42, y: Math.min(0.75, shoulderMid.y + shoulderW * 1.55) };
    rightHip = { x: shoulderMid.x + shoulderW * 0.42, y: Math.min(0.75, shoulderMid.y + shoulderW * 1.55) };
  }
  const hipMid = mid(leftHip, rightHip);
  const torsoH = Math.max(hipMid.y - shoulderMid.y, shoulderW * 1.1, 0.14);

  const knee25 = getPosePt(25);
  const knee26 = getPosePt(26);
  const ankle27 = getPosePt(27);
  const ankle28 = getPosePt(28);

  const kneeY =
    knee25 && knee26
      ? (knee25.y + knee26.y) * 0.5
      : knee25?.y ?? knee26?.y ?? Math.min(0.88, hipMid.y + torsoH * 0.72);
  const ankleY =
    ankle27 && ankle28
      ? (ankle27.y + ankle28.y) * 0.5
      : ankle27?.y ?? ankle28?.y ?? Math.min(0.97, kneeY + torsoH * 0.65);

  const waistCenter: Vec2 = {
    x: (shoulderMid.x + hipMid.x) * 0.5,
    y: shoulderMid.y + torsoH * 0.62,
  };
  const waistHalfW = Math.max(dist(leftHip, rightHip) * 0.58, shoulderW * 0.42);

  // 1. Slim Waist (pull left & right waist flanks inward)
  if (slimWaist > 1e-3) {
    const mag = slimWaist * shoulderW * 0.22;
    ops.push({
      kind: 'push',
      cx: waistCenter.x - waistHalfW,
      cy: waistCenter.y,
      dx: mag,
      dy: 0,
      rx: shoulderW * 0.55,
      ry: torsoH * 0.45,
    });
    ops.push({
      kind: 'push',
      cx: waistCenter.x + waistHalfW,
      cy: waistCenter.y,
      dx: -mag,
      dy: 0,
      rx: shoulderW * 0.55,
      ry: torsoH * 0.45,
    });
  }

  // 2. Slim Body (horizontal compression across torso, hips, and upper legs)
  if (Math.abs(slimBody) > 1e-3) {
    ops.push({
      kind: 'radial',
      cx: waistCenter.x,
      cy: (shoulderMid.y + kneeY) * 0.5,
      rx: shoulderW * 1.15,
      ry: Math.max((kneeY - shoulderMid.y) * 0.72, 0.25),
      strength: -slimBody * 0.16,
      sx: 1.0,
      sy: 0.05,
    });
  }

  // 3. Long Legs (smooth vertical elongation across [hipMid.y .. ankleY])
  if (longLegs > 1e-3) {
    const legSpan = Math.max(ankleY - hipMid.y, 0.2);
    ops.push({
      kind: 'stretchY',
      xMin: Math.max(0, hipMid.x - shoulderW * 1.6),
      xMax: Math.min(1, hipMid.x + shoulderW * 1.6),
      yStart: Math.max(0.15, hipMid.y - torsoH * 0.12),
      yEnd: Math.min(0.98, Math.max(ankleY + 0.04, hipMid.y + legSpan)),
      amount: longLegs * 0.075,
    });
  }

  // 4. Slim Arms (pinch upper arms around shoulder -> elbow midpoints)
  if (slimArms > 1e-3) {
    const elbow13 = getPosePt(13);
    const elbow14 = getPosePt(14);
    const armPts: Vec2[] = [];
    if (sh11 && elbow13) armPts.push(mid(sh11, elbow13));
    if (sh12 && elbow14) armPts.push(mid(sh12, elbow14));
    if (armPts.length === 0) {
      armPts.push(
        { x: leftShoulder.x - shoulderW * 0.12, y: leftShoulder.y + torsoH * 0.28 },
        { x: rightShoulder.x + shoulderW * 0.12, y: rightShoulder.y + torsoH * 0.28 }
      );
    }
    for (const ap of armPts) {
      ops.push({
        kind: 'radial',
        cx: ap.x,
        cy: ap.y,
        rx: shoulderW * 0.3,
        ry: torsoH * 0.34,
        strength: -slimArms * 0.18,
        sx: 1.0,
        sy: 0.15,
      });
    }
  }

  // 5. Small Head (radial pinch centered on head)
  if (smallHead > 1e-3) {
    const r = Math.max(headW * 1.05, 0.1);
    ops.push({
      kind: 'radial',
      cx: headCenter.x,
      cy: headCenter.y,
      rx: r,
      ry: r * aspect * 1.1,
      strength: -smallHead * 0.13,
      sx: 1.0,
      sy: 1.0,
    });
  }

  // 6. Swan Neck (slim neck laterally + softly lower trapezius shoulders)
  if (swanNeck > 1e-3) {
    const neckCenter: Vec2 = {
      x: (headCenter.x + shoulderMid.x) * 0.5,
      y: headCenter.y + headH * 0.62,
    };
    ops.push({
      kind: 'radial',
      cx: neckCenter.x,
      cy: neckCenter.y,
      rx: shoulderW * 0.45,
      ry: headH * 0.45,
      strength: -swanNeck * 0.16,
      sx: 1.0,
      sy: 0.15,
    });
    const dropY = swanNeck * headH * 0.16;
    ops.push({
      kind: 'push',
      cx: mid(neckCenter, leftShoulder).x,
      cy: leftShoulder.y,
      dx: 0,
      dy: dropY,
      rx: shoulderW * 0.38,
      ry: headH * 0.45,
    });
    ops.push({
      kind: 'push',
      cx: mid(neckCenter, rightShoulder).x,
      cy: rightShoulder.y,
      dx: 0,
      dy: dropY,
      rx: shoulderW * 0.38,
      ry: headH * 0.45,
    });
  }
}

/**
 * Build warp operations from manual liquify brush strokes (push, bloat, pinch).
 */
function buildManualStrokeOps(
  strokes: LiquifyStroke[],
  aspect: number,
  ops: WarpOp[]
): void {
  for (const stroke of strokes) {
    if (!stroke.points || stroke.points.length === 0) continue;
    const strength = Math.max(0, Math.min(1, (stroke.strength ?? 50) / 100));
    if (strength < 1e-3) continue;
    const r = Math.max(0.015, Math.min(0.45, stroke.radius || 0.08));
    const rx = r;
    const ry = r * aspect;

    if (stroke.mode === 'push') {
      // Subsample dense pointer moves so mesh evaluation stays fast at 60fps
      const pts = stroke.points;
      const step = Math.max(1, Math.floor(pts.length / 28));
      for (let i = 0; i < pts.length - 1; i += step) {
        const p0 = pts[i];
        const p1 = pts[Math.min(i + step, pts.length - 1)];
        const segDx = p1.x - p0.x;
        const segDy = p1.y - p0.y;
        const segLen = Math.hypot(segDx, segDy);
        if (segLen < 1e-4) continue;
        // Clamp per-step push to avoid triangle inversion
        const maxPush = r * 0.55;
        const scale = Math.min(1, maxPush / segLen) * strength * 0.8;
        ops.push({
          kind: 'push',
          cx: p0.x,
          cy: p0.y,
          dx: segDx * scale,
          dy: segDy * scale,
          rx,
          ry,
        });
      }
    } else if (stroke.mode === 'bloat' || stroke.mode === 'pinch') {
      const sign = stroke.mode === 'bloat' ? 1 : -1;
      const pts = stroke.points;
      const step = Math.max(1, Math.floor(pts.length / 16));
      const perPtStrength = (sign * strength * 0.32) / Math.max(1, Math.sqrt(pts.length / step));
      for (let i = 0; i < pts.length; i += step) {
        ops.push({
          kind: 'radial',
          cx: pts[i].x,
          cy: pts[i].y,
          rx,
          ry,
          strength: perPtStrength,
          sx: 1,
          sy: 1,
        });
      }
    }
  }
}

/**
 * Check whether body reshaping or manual liquify strokes are active.
 * Used to decide when to engage foreground/background separation (cleanBgPlate anti-distortion),
 * avoiding unnecessary foreground cutout on close-up portraits with mild facial sculpting only.
 */
export function hasActiveBodyOrManualLiquify(
  recipe: EditRecipe,
  _pose: BodyPose | null
): boolean {
  if (recipe.manual.liquifyStrokes.length > 0) return true;
  const b = recipe.bodyBg.body;
  return (
    Math.abs(b.autoShape) > 0.01 ||
    Math.abs(b.slimBody) > 0.01 ||
    Math.abs(b.longLegs) > 0.01 ||
    Math.abs(b.slimWaist) > 0.01 ||
    Math.abs(b.slimArms) > 0.01 ||
    Math.abs(b.smallHead) > 0.01 ||
    Math.abs(b.swanNeck) > 0.01
  );
}

/**
 * Check whether any liquify parameter (face, body, hair crown, doubleChin, or manual strokes) is non-zero.
 */
export function hasActiveLiquify(
  recipe: EditRecipe,
  faces: DetectedFace[],
  pose: BodyPose | null
): boolean {
  if (hasActiveBodyOrManualLiquify(recipe, pose)) return true;

  if (faces.length === 0) return false;

  const checkPortrait = (p: PortraitSettings): boolean => {
    if (p.blemish.doubleChin > 0.01 || p.hair.crownVolume > 0.01) return true;
    const l = p.liquify;
    return (
      Math.abs(l.autoSlim) > 0.01 ||
      Math.abs(l.slimFace) > 0.01 ||
      Math.abs(l.narrowFace) > 0.01 ||
      Math.abs(l.smallFace) > 0.01 ||
      Math.abs(l.jawline) > 0.01 ||
      Math.abs(l.chinLength) > 0.01 ||
      Math.abs(l.cheekbone) > 0.01 ||
      Math.abs(l.temple) > 0.01 ||
      Math.abs(l.forehead) > 0.01 ||
      Math.abs(l.bigEyes) > 0.01 ||
      Math.abs(l.eyeDistance) > 0.01 ||
      Math.abs(l.eyeTilt) > 0.01 ||
      Math.abs(l.lowerEyelid) > 0.01 ||
      Math.abs(l.slimNose) > 0.01 ||
      Math.abs(l.noseWing) > 0.01 ||
      Math.abs(l.noseTip) > 0.01 ||
      Math.abs(l.smile) > 0.01 ||
      Math.abs(l.mouthWidth) > 0.01 ||
      Math.abs(l.lipPlump) > 0.01
    );
  };

  for (const face of faces) {
    if (checkPortrait(resolvePortraitForFace(recipe.portrait, face.id))) {
      return true;
    }
  }
  return false;
}

/**
 * Evaluate the smooth C2 RBF warp operations at an arbitrary point (u, v) in [0, 1]^2.
 * Returns the deformed destination position (x, y).
 */
export function evaluateWarpOpsAt(
  u: number,
  v: number,
  ops: WarpOp[],
  pinBorders: boolean = true
): Vec2 {
  let x = u;
  let y = v;

  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    if (op.kind === 'push') {
      const dx = (x - op.cx) / Math.max(op.rx, 1e-4);
      const dy = (y - op.cy) / Math.max(op.ry, 1e-4);
      const r2 = dx * dx + dy * dy;
      if (r2 < 1.0) {
        // Smooth C2 Wendland-like falloff: (1 - r^2)^2
        const t = 1.0 - r2;
        const w = t * t;
        x += op.dx * w;
        y += op.dy * w;
      }
    } else if (op.kind === 'radial') {
      const rx = Math.max(op.rx, 1e-4);
      const ry = Math.max(op.ry, 1e-4);
      const nx = (x - op.cx) / rx;
      const ny = (y - op.cy) / ry;
      const r2 = nx * nx + ny * ny;
      if (r2 < 1.0) {
        const t = 1.0 - r2;
        // Smooth radial magnification/contraction: zero at r=0 and r=1, peaks smoothly mid-radius
        const w = t * t * op.strength;
        x += (x - op.cx) * w * op.sx;
        y += (y - op.cy) * w * op.sy;
      }
    } else if (op.kind === 'stretchY') {
      // Smooth horizontal bell inside [xMin, xMax] + smooth vertical expansion inside [yStart, yEnd]
      const xCenter = (op.xMin + op.xMax) * 0.5;
      const xHalf = Math.max((op.xMax - op.xMin) * 0.5, 0.1);
      const nx = Math.abs(x - xCenter) / xHalf;
      if (nx < 1.0) {
        const wx = (1 - nx * nx) * (1 - nx * nx);
        const span = Math.max(op.yEnd - op.yStart, 0.05);
        if (y >= op.yStart && y <= op.yEnd) {
          const t = (y - op.yStart) / span; // 0 at hip, 1 at ankle
          // Sine arch shifts waist/hip slightly up and lower legs downward to visually elongate legs
          const shift = Math.sin(t * Math.PI) * op.amount * (t > 0.35 ? 1.0 : -0.45);
          // Also add monotonic stretch pushing knees/ankles down
          const elong = (t - 0.3) * Math.sin(t * Math.PI) * op.amount * 1.15;
          y += (shift * 0.35 + elong) * wx;
        }
      }
    }
  }

  if (pinBorders) {
    // Softly pin vertices on the outer edge of the frame so the mesh never pulls away from canvas borders
    const edgeMargin = 0.025;
    const edgeX = Math.min(u, 1 - u) / edgeMargin;
    const edgeY = Math.min(v, 1 - v) / edgeMargin;
    const borderWeight = Math.min(1, Math.max(0, edgeX)) * Math.min(1, Math.max(0, edgeY));
    x = u + (x - u) * borderWeight;
    y = v + (y - v) * borderWeight;
  }

  return {
    x: Math.max(-0.05, Math.min(1.05, x)),
    y: Math.max(-0.05, Math.min(1.05, y)),
  };
}

// ---------------------------------------------------------------------------
// Neural SculptFlow-Pro (FaceSculpt-Pro 256px + BodySculpt-Pro 512px) Engine
// ---------------------------------------------------------------------------

const decodedFlowCache = new Map<string, Int8Array>();

function decodeFlowI8B64(b64: string, expectedLen: number): Int8Array | null {
  const cached = decodedFlowCache.get(b64);
  if (cached) return cached;
  try {
    const bin = atob(b64);
    if (bin.length < expectedLen) return null;
    const arr = new Int8Array(expectedLen);
    for (let i = 0; i < expectedLen; i++) {
      const byte = bin.charCodeAt(i);
      arr[i] = byte > 127 ? byte - 256 : byte;
    }
    if (decodedFlowCache.size > 32) {
      const firstKey = decodedFlowCache.keys().next().value;
      if (firstKey !== undefined) decodedFlowCache.delete(firstKey);
    }
    decodedFlowCache.set(b64, arr);
    return arr;
  } catch {
    return null;
  }
}

function sampleFlow6Bilinear(
  data: Int8Array,
  gridSize: number,
  u01: number,
  v01: number,
  w0: number,
  w1: number,
  w2: number
): Vec2 {
  const gx = Math.max(0, Math.min(gridSize - 1, u01 * gridSize - 0.5));
  const gy = Math.max(0, Math.min(gridSize - 1, v01 * gridSize - 0.5));
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(gridSize - 1, x0 + 1);
  const y1 = Math.min(gridSize - 1, y0 + 1);
  const fx = gx - x0;
  const fy = gy - y0;
  const stride = gridSize * gridSize;

  const sampleCh = (ch: number): number => {
    const base = ch * stride;
    const v00 = data[base + y0 * gridSize + x0];
    const v10 = data[base + y0 * gridSize + x1];
    const v01_ = data[base + y1 * gridSize + x0];
    const v11 = data[base + y1 * gridSize + x1];
    const top = v00 + (v10 - v00) * fx;
    const bot = v01_ + (v11 - v01_) * fx;
    return (top + (bot - top) * fy) / 127.0;
  };

  let du = 0;
  let dv = 0;
  if (Math.abs(w0) > 1e-5) {
    du += sampleCh(0) * w0;
    dv += sampleCh(1) * w0;
  }
  if (Math.abs(w1) > 1e-5) {
    du += sampleCh(2) * w1;
    dv += sampleCh(3) * w1;
  }
  if (Math.abs(w2) > 1e-5) {
    du += sampleCh(4) * w2;
    dv += sampleCh(5) * w2;
  }
  return { x: du, y: dv };
}

interface ActiveNeuralFace {
  item: SculptFlowFaceItem;
  data: Int8Array;
  wSlim: number;
  wCheek: number;
  wEyes: number;
}

interface ActiveNeuralBody {
  item: SculptFlowBodyItem;
  data: Int8Array;
  wArms: number;
  wWaist: number;
  wNeck: number;
  longLegsStrength: number;
  headYMin: number | null;
}

interface CompiledNeuralSculpt {
  faces: ActiveNeuralFace[];
  body: ActiveNeuralBody | null;
  hasAny: boolean;
}

/**
 * Resolve effective personalized FaceSculpt-Pro auto weights (at `autoSlim = 100`) for one face.
 *
 * Strategy (true per-person differentiation):
 *   - Strict child (`isChild === true`) & elder (`elderProb >= 0.45`) restraint: strictly 0.0.
 *   - Adult male (`femaleProb < 0.5`): restrained jawline definition (`0.06..0.16`), zero cheekbone/eyes.
 *   - Adult female (`femaleProb >= 0.5`): trusts per-face neural `autoWeights` with a light,
 *     face-shape-differentiated floor (slim oval/long/heart stay delicate `0.14..0.16`; fuller
 *     round/square rise to `0.28..0.30`) plus gentle 3/4 side-profile yaw recovery (`yawAbs > 0.22`).
 */
export function resolveEffectiveAutoFaceWeights(sf: SculptFlowFaceItem): {
  slimFace: number;
  cheekbone: number;
  bigEyes: number;
} {
  if (sf.isChild || (sf.elderProb ?? 0) >= 0.45) {
    return { slimFace: 0, cheekbone: 0, bigEyes: 0 };
  }
  const aw = sf.autoWeights ?? { slimFace: 0, cheekbone: 0, bigEyes: 0 };
  const isFemale = (sf.femaleProb ?? 0.5) >= 0.5;
  if (!isFemale) {
    return {
      slimFace: Math.min(0.16, Math.max(0.06, aw.slimFace || 0)),
      cheekbone: 0,
      bigEyes: 0,
    };
  }
  let floorSlim = 0.16;
  let floorCheek = 0.08;
  let floorEyes = 0.12;
  switch (sf.faceShape) {
    case 'round':
      floorSlim = 0.28;
      floorCheek = 0.10;
      floorEyes = 0.14;
      break;
    case 'square':
      floorSlim = 0.30;
      floorCheek = 0.14;
      floorEyes = 0.12;
      break;
    case 'diamond':
      floorSlim = 0.22;
      floorCheek = 0.20;
      floorEyes = 0.12;
      break;
    case 'long':
      floorSlim = 0.14;
      floorCheek = 0.08;
      floorEyes = 0.12;
      break;
    case 'heart':
    case 'oval':
    default:
      floorSlim = 0.16;
      floorCheek = 0.08;
      floorEyes = 0.12;
      break;
  }
  // Gentle side-profile recovery where regression under-predicts jawline curvature at high yaw
  const yawAbs = Math.max(0, sf.yawAbs ?? 0);
  const yawBoost = Math.max(0, Math.min(0.12, (yawAbs - 0.22) * 0.6));

  return {
    slimFace: Math.min(0.65, Math.max(floorSlim + yawBoost, aw.slimFace || 0)),
    cheekbone: Math.min(0.42, Math.max(floorCheek, Math.max(0, aw.cheekbone || 0))),
    bigEyes: Math.min(0.32, Math.max(floorEyes, aw.bigEyes || 0)),
  };
}

function compileNeuralSculpt(
  recipe: EditRecipe,
  faces: DetectedFace[],
  sculptFlow?: SculptFlowAssets | null
): CompiledNeuralSculpt {
  const empty: CompiledNeuralSculpt = { faces: [], body: null, hasAny: false };
  if (!sculptFlow) return empty;

  const faceTouched = new Set(recipe.beautyAuto?.touched ?? []);
  const slimOverridden = faceTouched.has('liquify.slimFace');
  const eyesOverridden = faceTouched.has('liquify.bigEyes');

  const activeFaces: ActiveNeuralFace[] = [];
  for (const sf of sculptFlow.faces || []) {
    const g = sf.gridSize;
    if (g < 4 || !sf.flowsI8B64) continue;
    const resolved = resolvePortraitForFace(recipe.portrait, sf.faceId);
    const lq = resolved.liquify;
    const autoAmt = Math.max(0, Math.min(1, (lq.autoSlim || 0) / 100));
    // Child & elder protection: auto weights are strictly 0.0 while manual sliders remain user-controllable
    const effAuto = resolveEffectiveAutoFaceWeights(sf);
    const autoSlimW = autoAmt * effAuto.slimFace;
    const autoCheekW = autoAmt * effAuto.cheekbone;
    const autoEyesW = autoAmt * effAuto.bigEyes;

    const manualSlim = (lq.slimFace || 0) / 100;
    const manualEyes = (lq.bigEyes || 0) / 100;
    // Once user touches 瘦脸 / 大眼, slider acts as exact target strength (allowing smooth reduction down to 0)
    const wSlim = Math.max(-1, Math.min(1, slimOverridden ? manualSlim : manualSlim + autoSlimW));
    const coupledCheek =
      Math.abs(lq.cheekbone || 0) < 1e-4 && manualSlim > 0 ? manualSlim * 0.3 : 0;
    const wCheek = Math.max(
      -1,
      Math.min(1, (lq.cheekbone || 0) / 100 + coupledCheek + (slimOverridden ? 0 : autoCheekW))
    );
    const wEyes = Math.max(-1, Math.min(1, eyesOverridden ? manualEyes : manualEyes + autoEyesW));
    if (Math.abs(wSlim) < 1e-4 && Math.abs(wCheek) < 1e-4 && Math.abs(wEyes) < 1e-4) {
      continue;
    }
    const data = decodeFlowI8B64(sf.flowsI8B64, 6 * g * g);
    if (!data) continue;
    activeFaces.push({ item: sf, data, wSlim, wCheek, wEyes });
  }

  let activeBody: ActiveNeuralBody | null = null;
  const sb = sculptFlow.body;
  if (sb && sb.gridSize >= 4 && sb.flowsI8B64) {
    const b = recipe.bodyBg.body;
    const bodyTouched = new Set(b.autoTouched ?? []);
    const autoAmt = Math.max(0, Math.min(1, (b.autoShape || 0) / 100));
    const wArms = Math.max(
      -1,
      Math.min(
        1,
        bodyTouched.has('slimArms')
          ? (b.slimArms || 0) / 100
          : (b.slimArms || 0) / 100 + autoAmt * (sb.autoWeights?.slimArms ?? 0)
      )
    );
    const wWaist = Math.max(
      -1,
      Math.min(
        1,
        bodyTouched.has('slimWaist')
          ? (b.slimWaist || 0) / 100
          : (b.slimWaist || 0) / 100 + autoAmt * (sb.autoWeights?.slimWaist ?? 0)
      )
    );
    const wNeck = Math.max(
      -1,
      Math.min(
        1,
        bodyTouched.has('swanNeck')
          ? (b.swanNeck || 0) / 100
          : (b.swanNeck || 0) / 100 + autoAmt * (sb.autoWeights?.swanNeck ?? 0)
      )
    );
    const longLegsStrength = Math.max(
      0,
      Math.min(
        1,
        bodyTouched.has('longLegs')
          ? (b.longLegs || 0) / 100
          : (b.longLegs || 0) / 100 + autoAmt * (sb.legParams?.autoLongLegs ?? 0)
      )
    );
    if (
      Math.abs(wArms) > 1e-4 ||
      Math.abs(wWaist) > 1e-4 ||
      Math.abs(wNeck) > 1e-4 ||
      longLegsStrength > 1e-4
    ) {
      const data = decodeFlowI8B64(sb.flowsI8B64, 6 * sb.gridSize * sb.gridSize);
      if (data) {
        let headYMin: number | null = null;
        for (const f of faces) {
          const topY = f.bbox[1];
          headYMin = headYMin === null ? topY : Math.min(headYMin, topY);
        }
        activeBody = {
          item: sb,
          data,
          wArms,
          wWaist,
          wNeck,
          longLegsStrength,
          headYMin,
        };
      }
    }
  }

  return {
    faces: activeFaces,
    body: activeBody,
    hasAny: activeFaces.length > 0 || activeBody !== null,
  };
}

// Empirical calibration gains: Stage 1 FaceSculpt-Pro GT targets were conservative ~1.8-2.5%
// editorial warps (~4.5px at 100 on 682px portraits). Scaling keeps 自然美颜 natural & clearly
// visible while manual slider 0..100 provides smooth, responsive sculpting headroom.
const NEURAL_FACE_SLIM_GAIN = 1.9;
const NEURAL_FACE_CHEEK_GAIN = 1.75;
const NEURAL_FACE_EYES_GAIN = 1.65;

/**
 * Evaluate exact backward UV offset delta(u, v) for neural SculptFlow (I_out(u, v) = I_in(u + du, v + dv)).
 */
function evalNeuralBackwardDelta(u: number, v: number, neural: CompiledNeuralSculpt): Vec2 {
  let du = 0;
  let dv = 0;

  for (let i = 0; i < neural.faces.length; i++) {
    const nf = neural.faces[i];
    const [cx0, cy0, cw, ch] = nf.item.cropBox;
    if (u < cx0 || u > cx0 + cw || v < cy0 || v > cy0 + ch || cw <= 1e-5 || ch <= 1e-5) {
      continue;
    }
    const lu = (u - cx0) / cw;
    const lv = (v - cy0) / ch;
    const ms = nf.item.maxShifts;
    const d = sampleFlow6Bilinear(
      nf.data,
      nf.item.gridSize,
      lu,
      lv,
      nf.wSlim * ms[0] * NEURAL_FACE_SLIM_GAIN,
      nf.wCheek * ms[1] * NEURAL_FACE_CHEEK_GAIN,
      nf.wEyes * ms[2] * NEURAL_FACE_EYES_GAIN
    );
    const maxCropShift = 0.095;
    const sx = Math.max(-maxCropShift, Math.min(maxCropShift, d.x));
    const sy = Math.max(-maxCropShift, Math.min(maxCropShift, d.y));
    du += sx * cw;
    dv += sy * ch;
  }

  const nb = neural.body;
  if (nb) {
    const ms = nb.item.maxShifts;
    if (Math.abs(nb.wArms) > 1e-4 || Math.abs(nb.wWaist) > 1e-4 || Math.abs(nb.wNeck) > 1e-4) {
      const d = sampleFlow6Bilinear(
        nb.data,
        nb.item.gridSize,
        u,
        v,
        nb.wArms * ms[0],
        nb.wWaist * ms[1],
        nb.wNeck * ms[2]
      );
      du += d.x;
      dv += d.y;
    }
    // Foot-anchored 1D long-legs vertical remap (feet strictly anchored: dv == 0 for v >= yAnkle!)
    if (nb.longLegsStrength > 1e-4) {
      const yp = nb.item.legParams.yPelvis;
      const ya = nb.item.legParams.yAnkle;
      const legSpan = Math.max(0.05, ya - yp);
      const rawLift = nb.longLegsStrength * 0.12 * legSpan;
      const maxSafeLift =
        nb.headYMin !== null ? Math.max(0, nb.headYMin * 0.55) : Math.max(0, yp * 0.18);
      const lift = Math.min(rawLift, maxSafeLift);
      if (lift > 1e-5 && v < ya) {
        const ypNew = yp - lift;
        if (v >= ypNew) {
          const tLeg = Math.max(0, Math.min(1, (ya - v) / Math.max(1e-4, ya - ypNew)));
          dv += lift * tLeg;
        } else {
          const topPad = Math.max(0.04, ypNew * 0.35);
          const tTop = Math.max(0, Math.min(1, v / topPad));
          dv += lift * (3 * tTop * tTop - 2 * tTop * tTop * tTop);
        }
      }
    }
  }

  return { x: du, y: dv };
}

/**
 * Compile all warp operations for the current recipe, faces, pose, and image aspect ratio.
 */
export function collectWarpOps(
  recipe: EditRecipe,
  faces: DetectedFace[],
  pose: BodyPose | null,
  aspect: number = 1.0,
  poses?: BodyPose[],
  sculptFlow?: SculptFlowAssets | null
): WarpOp[] {
  const ops: WarpOp[] = [];
  const neuralFaceIds = new Set((sculptFlow?.faces ?? []).map((f) => f.faceId));
  const hasNeuralBody = Boolean(sculptFlow?.body);
  const faceTouched = new Set(recipe.beautyAuto?.touched ?? []);

  // Multi-face traversal with per-face overrides!
  for (const face of faces) {
    const resolved = resolvePortraitForFace(recipe.portrait, face.id);
    buildFaceWarpOps(face, resolved, aspect, ops, neuralFaceIds.has(face.id), faceTouched);
  }

  // Body reshaping (neural BodySculpt-Pro handles slimArms/slimWaist/swanNeck/longLegs when active)
  const poseList = poses && poses.length > 0 ? poses : pose ? [pose] : [];
  if (poseList.length > 0) {
    for (const p of poseList) {
      buildBodyWarpOps(recipe.bodyBg.body, p, faces, aspect, ops, hasNeuralBody);
    }
  } else {
    buildBodyWarpOps(recipe.bodyBg.body, null, faces, aspect, ops, hasNeuralBody);
  }

  // Manual liquify brush strokes
  buildManualStrokeOps(recipe.manual.liquifyStrokes, aspect, ops);

  return ops;
}

/**
 * Pure helper to query the displacement (dx, dy) at a normalized point (u, v).
 * Ideal for unit testing and geometric verification.
 */
export function computeLiquifyDisplacements(
  points: Vec2[],
  recipe: EditRecipe,
  faces: DetectedFace[],
  pose: BodyPose | null,
  aspect: number = 1.0,
  pinBorders: boolean = true,
  poses?: BodyPose[],
  sculptFlow?: SculptFlowAssets | null
): Vec2[] {
  const ops = collectWarpOps(recipe, faces, pose, aspect, poses, sculptFlow);
  const neural = compileNeuralSculpt(recipe, faces, sculptFlow);
  return points.map((p) => {
    let x = p.x;
    let y = p.y;
    if (neural.hasAny) {
      // Exact 2-step fixed-point inversion from backward flow to forward mesh displacement
      const d0 = evalNeuralBackwardDelta(x, y, neural);
      const c1x = x - d0.x;
      const c1y = y - d0.y;
      const d1 = evalNeuralBackwardDelta(c1x, c1y, neural);
      x -= d1.x;
      y -= d1.y;
    }
    const dst = ops.length > 0 ? evaluateWarpOpsAt(x, y, ops, pinBorders) : { x, y };
    return { x: dst.x - p.x, y: dst.y - p.y };
  });
}

/**
 * Build static triangle indices & rest UVs for a gridSize x gridSize mesh.
 */
export function createBaseLiquifyMesh(gridSize: number = LIQUIFY_GRID_SIZE): LiquifyMeshGeometry {
  const cols = gridSize + 1;
  const rows = gridSize + 1;
  const vertexCount = cols * rows;
  const indexCount = gridSize * gridSize * 6;

  const positions = new Float32Array(vertexCount * 2);
  const uvs = new Float32Array(vertexCount * 2);
  const indices = new Uint16Array(indexCount);

  let vi = 0;
  for (let r = 0; r < rows; r++) {
    const v = r / gridSize;
    for (let c = 0; c < cols; c++) {
      const u = c / gridSize;
      positions[vi] = u;
      positions[vi + 1] = v;
      uvs[vi] = u;
      uvs[vi + 1] = v;
      vi += 2;
    }
  }

  let ii = 0;
  for (let r = 0; r < gridSize; r++) {
    for (let c = 0; c < gridSize; c++) {
      const i00 = r * cols + c;
      const i10 = i00 + 1;
      const i01 = i00 + cols;
      const i11 = i01 + 1;

      indices[ii++] = i00;
      indices[ii++] = i10;
      indices[ii++] = i01;

      indices[ii++] = i10;
      indices[ii++] = i11;
      indices[ii++] = i01;
    }
  }

  return { gridSize, vertexCount, indexCount, positions, uvs, indices };
}

/**
 * Update `mesh.positions` in-place from the current recipe, faces, pose, and optional neural SculptFlow.
 * Runs in < 1.5ms for a 64x64 mesh (4225 vertices) — easily sustaining 60fps.
 */
export function updateLiquifyMeshPositions(
  mesh: LiquifyMeshGeometry,
  recipe: EditRecipe,
  faces: DetectedFace[],
  pose: BodyPose | null,
  aspect: number = 1.0,
  pinBorders: boolean = true,
  poses?: BodyPose[],
  sculptFlow?: SculptFlowAssets | null
): boolean {
  const ops = collectWarpOps(recipe, faces, pose, aspect, poses, sculptFlow);
  const neural = compileNeuralSculpt(recipe, faces, sculptFlow);
  const { uvs, positions, vertexCount } = mesh;

  if (ops.length === 0 && !neural.hasAny) {
    positions.set(uvs);
    return false;
  }

  for (let i = 0; i < vertexCount; i++) {
    const idx = i * 2;
    const u = uvs[idx];
    const v = uvs[idx + 1];
    let x = u;
    let y = v;
    if (neural.hasAny) {
      // Exact 2-step fixed-point inversion from backward flow to forward mesh displacement
      const d0 = evalNeuralBackwardDelta(u, v, neural);
      const d1 = evalNeuralBackwardDelta(u - d0.x, v - d0.y, neural);
      x = u - d1.x;
      y = v - d1.y;
    }
    if (ops.length > 0) {
      const dst = evaluateWarpOpsAt(x, y, ops, pinBorders);
      x = dst.x;
      y = dst.y;
    } else if (pinBorders) {
      const edgeMargin = 0.025;
      const bw = Math.min(1, Math.max(0, Math.min(u, 1 - u) / edgeMargin)) *
        Math.min(1, Math.max(0, Math.min(v, 1 - v) / edgeMargin));
      x = u + (x - u) * bw;
      y = v + (y - v) * bw;
    }
    positions[idx] = Math.max(-0.05, Math.min(1.05, x));
    positions[idx + 1] = Math.max(-0.05, Math.min(1.05, y));
  }

  // Light Jacobian / foldover damping pass if extreme opposite sliders collide
  const cols = mesh.gridSize + 1;
  const rows = mesh.gridSize + 1;
  const minStep = 0.15 / mesh.gridSize;
  for (let r = 1; r < rows - 1; r++) {
    for (let c = 1; c < cols - 1; c++) {
      const idx = (r * cols + c) * 2;
      const leftX = positions[(r * cols + (c - 1)) * 2];
      const rightX = positions[(r * cols + (c + 1)) * 2];
      const upY = positions[((r - 1) * cols + c) * 2 + 1];
      const downY = positions[((r + 1) * cols + c) * 2 + 1];
      if (rightX - leftX > minStep * 2) {
        if (positions[idx] <= leftX + minStep * 0.5) {
          positions[idx] = (leftX + rightX) * 0.5;
        } else if (positions[idx] >= rightX - minStep * 0.5) {
          positions[idx] = (leftX + rightX) * 0.5;
        }
      }
      if (downY - upY > minStep * 2) {
        if (positions[idx + 1] <= upY + minStep * 0.5) {
          positions[idx + 1] = (upY + downY) * 0.5;
        } else if (positions[idx + 1] >= downY - minStep * 0.5) {
          positions[idx + 1] = (upY + downY) * 0.5;
        }
      }
    }
  }

  return true;
}

/**
 * Pack the PASS3 mesh's inverse UV displacement `(srcUv - dstPos)` into an RGBA8 buffer
 * (`128 == strict 0.0`) so PASS4 semantic masks stay pixel-locked to sculpted silhouettes.
 */
export function fillInverseMaskUvBuffer(
  mesh: LiquifyMeshGeometry,
  outRgba: Uint8Array,
  maxShift: number = 0.15
): void {
  const { positions, uvs, vertexCount } = mesh;
  const invScale = 127.0 / Math.max(1e-4, maxShift);
  for (let i = 0; i < vertexCount; i++) {
    const pIdx = i * 2;
    // Backward offset for output coordinate: approximates srcUv - dstPos smoothly
    const du = uvs[pIdx] - positions[pIdx];
    const dv = uvs[pIdx + 1] - positions[pIdx + 1];
    const o = i * 4;
    outRgba[o] = Math.max(1, Math.min(255, Math.round(128 + du * invScale)));
    outRgba[o + 1] = Math.max(1, Math.min(255, Math.round(128 + dv * invScale)));
    outRgba[o + 2] = 0;
    outRgba[o + 3] = 255;
  }
}

/**
 * Convenience builder returning a fresh deformed mesh geometry.
 */
export function buildLiquifyMeshGeometry(
  recipe: EditRecipe,
  faces: DetectedFace[],
  pose: BodyPose | null,
  aspect: number = 1.0,
  gridSize: number = LIQUIFY_GRID_SIZE,
  pinBorders: boolean = true,
  poses?: BodyPose[],
  sculptFlow?: SculptFlowAssets | null
): LiquifyMeshGeometry {
  const mesh = createBaseLiquifyMesh(gridSize);
  updateLiquifyMeshPositions(mesh, recipe, faces, pose, aspect, pinBorders, poses, sculptFlow);
  return mesh;
}
