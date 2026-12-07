import {
  resolvePortraitForFace,
  type DetectedFace,
  type EditRecipe,
  type PortraitSettings,
} from '../types/recipe';
import { extractFaceAnchors, type Vec2 } from './liquifyMesh';

// Standard MediaPipe FaceMesh 468/478 contour indices
const OUTER_LIP_INDICES = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
];
const INNER_LIP_INDICES = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];
const LEFT_EYE_CONTOUR = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const RIGHT_EYE_CONTOUR = [
  263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];
const LEFT_UPPER_LASH = [33, 246, 161, 160, 159, 158, 157, 173, 133];
const RIGHT_UPPER_LASH = [263, 466, 388, 387, 386, 385, 384, 398, 362];
const LEFT_EYEBROW_POLY = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const RIGHT_EYEBROW_POLY = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];

export interface MakeupLayerBuffers {
  /** Transparent-background RGBA pigment layer (lipstick, blush, eyeshadow, eyeliner, eyebrow, contour, hairline) */
  colorCanvas: HTMLCanvasElement;
  /** Opaque-black additive RGB optical layer: R=highlight/gloss/catchlight, G=eyeBright, B=sclera/teeth whiten */
  lightCanvas: HTMLCanvasElement;
  /** True when at least one makeup/eye/teeth/hair overlay was drawn */
  hasContent: boolean;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = (hex || '#C94A57').replace('#', '').trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) || 200,
      parseInt(clean[1] + clean[1], 16) || 74,
      parseInt(clean[2] + clean[2], 16) || 87,
    ];
  }
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) || 200,
      parseInt(clean.slice(2, 4), 16) || 74,
      parseInt(clean.slice(4, 6), 16) || 87,
    ];
  }
  return [201, 74, 87];
}

function rgbaStr(r: number, g: number, b: number, a: number): string {
  return `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${Math.max(0, Math.min(1, a)).toFixed(4)})`;
}

function getPolyPoints(
  lm: Array<[number, number]>,
  indices: number[],
  w: number,
  h: number
): Vec2[] {
  const pts: Vec2[] = [];
  for (const idx of indices) {
    if (idx < lm.length && lm[idx]) {
      pts.push({ x: lm[idx][0] * w, y: lm[idx][1] * h });
    }
  }
  return pts;
}

function traceSmoothPolygon(ctx: CanvasRenderingContext2D, pts: Vec2[]): void {
  if (pts.length < 3) return;
  const n = pts.length;
  const startMidX = (pts[n - 1].x + pts[0].x) * 0.5;
  const startMidY = (pts[n - 1].y + pts[0].y) * 0.5;
  ctx.moveTo(startMidX, startMidY);
  for (let i = 0; i < n; i++) {
    const curr = pts[i];
    const next = pts[(i + 1) % n];
    const midX = (curr.x + next.x) * 0.5;
    const midY = (curr.y + next.y) * 0.5;
    ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
  }
  ctx.closePath();
}

function tracePolyline(ctx: CanvasRenderingContext2D, pts: Vec2[]): void {
  if (pts.length < 2) return;
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length - 1; i++) {
    const midX = (pts[i].x + pts[i + 1].x) * 0.5;
    const midY = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
  }
  const last = pts[pts.length - 1];
  ctx.lineTo(last.x, last.y);
}

function drawRadialEllipse(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  angleRad: number,
  colorInner: string,
  colorMid: string,
  colorOuter: string
): void {
  if (rx <= 0.5 || ry <= 0.5) return;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angleRad);
  ctx.scale(rx, ry);
  const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
  grad.addColorStop(0, colorInner);
  grad.addColorStop(0.55, colorMid);
  grad.addColorStop(1, colorOuter);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, 1, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/**
 * Compute a compact signature string for caching Pass 2 makeup canvas rasterization.
 */
export function computeMakeupSignature(
  portrait: EditRecipe['portrait'],
  faces: DetectedFace[],
  width: number,
  height: number
): string {
  if (faces.length === 0) return 'empty';
  const parts: string[] = [`${width}x${height}`, `${faces.length}`];
  for (const face of faces) {
    const p = resolvePortraitForFace(portrait, face.id);
    const m = p.makeup;
    const e = p.eyesTeeth;
    const h = p.hair;
    parts.push(
      `${face.id}:${face.bbox.map((v) => v.toFixed(3)).join(',')}:` +
        `${m.lipstick},${m.lipstickColor},${m.lipstickFinish},${m.blush},${m.blushColor},` +
        `${m.contour},${m.highlight},${m.eyeshadow},${m.eyeliner},${m.eyebrow}|` +
        `${e.eyeBright},${e.catchlight},${e.removeRedVein},${e.teethWhiten},${e.teethClean}|` +
        `${h.hairlineFill}`
    );
  }
  return parts.join(';');
}

function hasFaceMakeupActive(p: PortraitSettings): boolean {
  const m = p.makeup;
  const e = p.eyesTeeth;
  const h = p.hair;
  return (
    m.lipstick > 0.5 ||
    m.blush > 0.5 ||
    m.contour > 0.5 ||
    m.highlight > 0.5 ||
    m.eyeshadow > 0.5 ||
    m.eyeliner > 0.5 ||
    m.eyebrow > 0.5 ||
    e.eyeBright > 0.5 ||
    e.catchlight > 0.5 ||
    e.removeRedVein > 0.5 ||
    e.teethWhiten > 0.5 ||
    e.teethClean > 0.5 ||
    h.hairlineFill > 0.5
  );
}

/**
 * Render multi-face procedural beauty / makeup / eyes / teeth / hairline overlays
 * into offscreen Canvas2D buffers for Pass 2 WebGL2 shader optical blending.
 */
export function renderMakeupLayers(
  portrait: EditRecipe['portrait'],
  faces: DetectedFace[],
  texWidth: number,
  texHeight: number,
  existing?: MakeupLayerBuffers | null
): MakeupLayerBuffers {
  // Cap makeup buffer resolution at 1024px long edge for snappy 60fps updates while keeping velvety smoothness
  const maxDim = 1024;
  const scale = Math.min(1, maxDim / Math.max(texWidth, texHeight, 1));
  const w = Math.max(64, Math.round(texWidth * scale));
  const h = Math.max(64, Math.round(texHeight * scale));

  const colorCanvas = existing?.colorCanvas ?? document.createElement('canvas');
  const lightCanvas = existing?.lightCanvas ?? document.createElement('canvas');

  if (colorCanvas.width !== w || colorCanvas.height !== h) {
    colorCanvas.width = w;
    colorCanvas.height = h;
  }
  if (lightCanvas.width !== w || lightCanvas.height !== h) {
    lightCanvas.width = w;
    lightCanvas.height = h;
  }

  const cCtx = colorCanvas.getContext('2d');
  const lCtx = lightCanvas.getContext('2d');
  if (!cCtx || !lCtx) {
    return { colorCanvas, lightCanvas, hasContent: false };
  }

  cCtx.clearRect(0, 0, w, h);
  lCtx.globalCompositeOperation = 'source-over';
  lCtx.fillStyle = '#000000';
  lCtx.fillRect(0, 0, w, h);

  if (faces.length === 0) {
    return { colorCanvas, lightCanvas, hasContent: false };
  }

  let hasContent = false;

  for (const face of faces) {
    const resolved = resolvePortraitForFace(portrait, face.id);
    if (!hasFaceMakeupActive(resolved)) continue;
    hasContent = true;

    const a = extractFaceAnchors(face);
    const lm = face.landmarks ?? [];
    const hasFullLm = lm.length >= 468;
    const faceWpx = a.faceW * w;
    const faceHpx = a.faceH * h;
    const faceAngle = Math.atan2(a.axisX.y * h, a.axisX.x * w);

    const m = resolved.makeup;
    const e = resolved.eyesTeeth;
    const hr = resolved.hair;

    // ------------------------------------------------------------------
    // 1. BLUSH (soft rosy glow on left & right cheekbones)
    // ------------------------------------------------------------------
    if (m.blush > 0.5) {
      const [br, bg, bb] = hexToRgb(m.blushColor);
      const alpha = (m.blush / 100) * 0.42;
      const rx = faceWpx * 0.21;
      const ry = faceHpx * 0.13;

      const leftBlushX = (a.leftCheek.x * 0.55 + a.leftEye.x * 0.45) * w;
      const leftBlushY = (a.leftEye.y * 0.35 + a.noseTip.y * 0.65) * h;
      const rightBlushX = (a.rightCheek.x * 0.55 + a.rightEye.x * 0.45) * w;
      const rightBlushY = (a.rightEye.y * 0.35 + a.noseTip.y * 0.65) * h;

      drawRadialEllipse(
        cCtx,
        leftBlushX,
        leftBlushY,
        rx,
        ry,
        faceAngle - 0.18,
        rgbaStr(br, bg, bb, alpha),
        rgbaStr(br, bg, bb, alpha * 0.45),
        rgbaStr(br, bg, bb, 0)
      );
      drawRadialEllipse(
        cCtx,
        rightBlushX,
        rightBlushY,
        rx,
        ry,
        faceAngle + 0.18,
        rgbaStr(br, bg, bb, alpha),
        rgbaStr(br, bg, bb, alpha * 0.45),
        rgbaStr(br, bg, bb, 0)
      );
    }

    // ------------------------------------------------------------------
    // 2. CONTOUR (nose bridge sides, under cheekbones, jawline sculpting)
    // ------------------------------------------------------------------
    if (m.contour > 0.5) {
      const alpha = (m.contour / 100) * 0.36;
      const [cr, cg, cb] = [110, 74, 58]; // natural warm taupe shadow

      // Nose bridge left & right contour lines
      const noseCenterX = ((a.noseBridge.x + a.noseTip.x) * 0.5) * w;
      const noseCenterY = ((a.noseBridge.y + a.noseTip.y) * 0.5) * h;
      const noseOffset = faceWpx * 0.068;
      const noseRy = faceHpx * 0.14;
      const noseRx = faceWpx * 0.036;
      drawRadialEllipse(
        cCtx,
        noseCenterX - noseOffset,
        noseCenterY,
        noseRx,
        noseRy,
        faceAngle,
        rgbaStr(cr, cg, cb, alpha),
        rgbaStr(cr, cg, cb, alpha * 0.4),
        rgbaStr(cr, cg, cb, 0)
      );
      drawRadialEllipse(
        cCtx,
        noseCenterX + noseOffset,
        noseCenterY,
        noseRx,
        noseRy,
        faceAngle,
        rgbaStr(cr, cg, cb, alpha),
        rgbaStr(cr, cg, cb, alpha * 0.4),
        rgbaStr(cr, cg, cb, 0)
      );

      // Cheekbone / jawline hollows
      drawRadialEllipse(
        cCtx,
        (a.leftJaw.x * 0.72 + a.leftCheek.x * 0.28) * w,
        (a.leftJaw.y * 0.65 + a.leftCheek.y * 0.35) * h,
        faceWpx * 0.11,
        faceHpx * 0.22,
        faceAngle - 0.35,
        rgbaStr(cr, cg, cb, alpha * 0.85),
        rgbaStr(cr, cg, cb, alpha * 0.35),
        rgbaStr(cr, cg, cb, 0)
      );
      drawRadialEllipse(
        cCtx,
        (a.rightJaw.x * 0.72 + a.rightCheek.x * 0.28) * w,
        (a.rightJaw.y * 0.65 + a.rightCheek.y * 0.35) * h,
        faceWpx * 0.11,
        faceHpx * 0.22,
        faceAngle + 0.35,
        rgbaStr(cr, cg, cb, alpha * 0.85),
        rgbaStr(cr, cg, cb, alpha * 0.35),
        rgbaStr(cr, cg, cb, 0)
      );
    }

    // ------------------------------------------------------------------
    // 3. EYESHADOW (warm rose-bronze upper lid gradient)
    // ------------------------------------------------------------------
    if (m.eyeshadow > 0.5) {
      const alpha = (m.eyeshadow / 100) * 0.45;
      const [sr, sg, sb] = [148, 88, 76];
      const rx = a.eyeRadius * w * 1.12;
      const ry = a.eyeRadius * w * 0.52;
      const liftY = a.eyeRadius * h * 0.45;

      drawRadialEllipse(
        cCtx,
        a.leftEye.x * w,
        a.leftEye.y * h - liftY,
        rx,
        ry,
        faceAngle - 0.08,
        rgbaStr(sr, sg, sb, alpha),
        rgbaStr(sr, sg, sb, alpha * 0.45),
        rgbaStr(sr, sg, sb, 0)
      );
      drawRadialEllipse(
        cCtx,
        a.rightEye.x * w,
        a.rightEye.y * h - liftY,
        rx,
        ry,
        faceAngle + 0.08,
        rgbaStr(sr, sg, sb, alpha),
        rgbaStr(sr, sg, sb, alpha * 0.45),
        rgbaStr(sr, sg, sb, 0)
      );
    }

    // ------------------------------------------------------------------
    // 4. EYELINER (crisp feathered upper lashline)
    // ------------------------------------------------------------------
    if (m.eyeliner > 0.5) {
      const alpha = (m.eyeliner / 100) * 0.72;
      const lineW = Math.max(1.2, faceWpx * 0.015);
      cCtx.save();
      cCtx.strokeStyle = rgbaStr(28, 22, 22, alpha);
      cCtx.lineWidth = lineW;
      cCtx.lineCap = 'round';
      cCtx.lineJoin = 'round';
      cCtx.filter = `blur(${Math.max(0.8, lineW * 0.55).toFixed(1)}px)`;

      if (hasFullLm) {
        const leftLash = getPolyPoints(lm, LEFT_UPPER_LASH, w, h);
        const rightLash = getPolyPoints(lm, RIGHT_UPPER_LASH, w, h);
        if (leftLash.length >= 4) {
          cCtx.beginPath();
          tracePolyline(cCtx, leftLash);
          cCtx.stroke();
        }
        if (rightLash.length >= 4) {
          cCtx.beginPath();
          tracePolyline(cCtx, rightLash);
          cCtx.stroke();
        }
      } else {
        const er = a.eyeRadius * w * 0.85;
        for (const eye of [a.leftEye, a.rightEye]) {
          cCtx.beginPath();
          cCtx.ellipse(eye.x * w, eye.y * h, er, er * 0.42, faceAngle, Math.PI * 1.08, Math.PI * 1.92);
          cCtx.stroke();
        }
      }
      cCtx.restore();
    }

    // ------------------------------------------------------------------
    // 5. EYEBROW (soft natural darkening along eyebrow arch)
    // ------------------------------------------------------------------
    if (m.eyebrow > 0.5) {
      const alpha = (m.eyebrow / 100) * 0.48;
      cCtx.save();
      cCtx.fillStyle = rgbaStr(54, 42, 36, alpha);
      cCtx.filter = `blur(${Math.max(1.5, faceWpx * 0.014).toFixed(1)}px)`;

      if (hasFullLm) {
        const leftBrow = getPolyPoints(lm, LEFT_EYEBROW_POLY, w, h);
        const rightBrow = getPolyPoints(lm, RIGHT_EYEBROW_POLY, w, h);
        if (leftBrow.length >= 4) {
          cCtx.beginPath();
          traceSmoothPolygon(cCtx, leftBrow);
          cCtx.fill();
        }
        if (rightBrow.length >= 4) {
          cCtx.beginPath();
          traceSmoothPolygon(cCtx, rightBrow);
          cCtx.fill();
        }
      } else {
        const brx = a.eyeRadius * w * 1.1;
        const bry = faceHpx * 0.028;
        const lift = faceHpx * 0.1;
        for (const eye of [a.leftEye, a.rightEye]) {
          cCtx.beginPath();
          cCtx.ellipse(eye.x * w, eye.y * h - lift, brx, bry, faceAngle, 0, Math.PI * 2);
          cCtx.fill();
        }
      }
      cCtx.restore();
    }

    // ------------------------------------------------------------------
    // 6. LIPSTICK (conforms to outer lips minus inner mouth + finish sheen)
    // ------------------------------------------------------------------
    if (m.lipstick > 0.5) {
      const [lr, lg, lb] = hexToRgb(m.lipstickColor);
      const finishBoost =
        m.lipstickFinish === 'matte' ? 0.78 : m.lipstickFinish === 'glossy' ? 0.68 : 0.72;
      const alpha = (m.lipstick / 100) * finishBoost;
      const blurPx = Math.max(1.2, faceWpx * 0.012);

      cCtx.save();
      cCtx.fillStyle = rgbaStr(lr, lg, lb, alpha);
      cCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
      cCtx.beginPath();

      if (hasFullLm) {
        const outer = getPolyPoints(lm, OUTER_LIP_INDICES, w, h);
        const inner = getPolyPoints(lm, INNER_LIP_INDICES, w, h);
        if (outer.length >= 6) {
          traceSmoothPolygon(cCtx, outer);
          if (inner.length >= 6) {
            traceSmoothPolygon(cCtx, inner);
          }
          cCtx.fill('evenodd');
        }
      } else {
        const mw = Math.hypot((a.rightMouth.x - a.leftMouth.x) * w, (a.rightMouth.y - a.leftMouth.y) * h) * 0.52;
        const mh = Math.max(faceHpx * 0.055, mw * 0.36);
        cCtx.ellipse(a.mouthCenter.x * w, a.mouthCenter.y * h, mw, mh, faceAngle, 0, Math.PI * 2);
        cCtx.fill();
      }
      cCtx.restore();

      // Satin / Glossy specular highlight on lower lip (in lightCanvas R channel)
      if (m.lipstickFinish === 'glossy' || m.lipstickFinish === 'satin') {
        const glossAmt = (m.lipstick / 100) * (m.lipstickFinish === 'glossy' ? 0.52 : 0.24);
        lCtx.save();
        lCtx.globalCompositeOperation = 'lighter';
        const gw = faceWpx * 0.12;
        const gh = faceHpx * 0.022;
        const gx = ((a.mouthCenter.x + a.lowerLip.x) * 0.5) * w;
        const gy = ((a.mouthCenter.y * 0.4 + a.lowerLip.y * 0.6)) * h;
        drawRadialEllipse(
          lCtx,
          gx,
          gy,
          gw,
          gh,
          faceAngle,
          rgbaStr(255, 0, 0, glossAmt),
          rgbaStr(255, 0, 0, glossAmt * 0.35),
          rgbaStr(255, 0, 0, 0)
        );
        lCtx.restore();
      }
    }

    // ------------------------------------------------------------------
    // 7. HAIRLINE FILL (soft natural darkening along top forehead hairline)
    // ------------------------------------------------------------------
    if (hr.hairlineFill > 0.5) {
      const alpha = (hr.hairlineFill / 100) * 0.45;
      drawRadialEllipse(
        cCtx,
        a.foreheadTop.x * w,
        (a.foreheadTop.y - a.faceH * 0.03) * h,
        faceWpx * 0.44,
        faceHpx * 0.085,
        faceAngle,
        rgbaStr(42, 34, 30, alpha),
        rgbaStr(42, 34, 30, alpha * 0.45),
        rgbaStr(42, 34, 30, 0)
      );
    }

    // ------------------------------------------------------------------
    // 8. FACIAL HIGHLIGHT (nose bridge, nose tip, cheekbones -> lightCanvas R)
    // ------------------------------------------------------------------
    lCtx.save();
    lCtx.globalCompositeOperation = 'lighter';

    if (m.highlight > 0.5) {
      const hl = (m.highlight / 100) * 0.45;
      // Nose bridge strip
      drawRadialEllipse(
        lCtx,
        ((a.noseBridge.x + a.noseTip.x) * 0.5) * w,
        ((a.noseBridge.y + a.noseTip.y) * 0.5) * h,
        faceWpx * 0.032,
        faceHpx * 0.13,
        faceAngle,
        rgbaStr(255, 0, 0, hl),
        rgbaStr(255, 0, 0, hl * 0.45),
        rgbaStr(255, 0, 0, 0)
      );
      // Nose tip pinpoint glow
      drawRadialEllipse(
        lCtx,
        a.noseTip.x * w,
        a.noseTip.y * h,
        faceWpx * 0.042,
        faceHpx * 0.035,
        faceAngle,
        rgbaStr(255, 0, 0, hl * 0.9),
        rgbaStr(255, 0, 0, hl * 0.3),
        rgbaStr(255, 0, 0, 0)
      );
      // Upper cheekbone glow
      const lHighX = (a.leftCheek.x * 0.45 + a.leftEyeOuter.x * 0.55) * w;
      const lHighY = (a.leftEyeLower.y * 0.65 + a.noseTip.y * 0.35) * h;
      const rHighX = (a.rightCheek.x * 0.45 + a.rightEyeOuter.x * 0.55) * w;
      const rHighY = (a.rightEyeLower.y * 0.65 + a.noseTip.y * 0.35) * h;
      drawRadialEllipse(
        lCtx,
        lHighX,
        lHighY,
        faceWpx * 0.11,
        faceHpx * 0.055,
        faceAngle - 0.25,
        rgbaStr(255, 0, 0, hl * 0.68),
        rgbaStr(255, 0, 0, hl * 0.25),
        rgbaStr(255, 0, 0, 0)
      );
      drawRadialEllipse(
        lCtx,
        rHighX,
        rHighY,
        faceWpx * 0.11,
        faceHpx * 0.055,
        faceAngle + 0.25,
        rgbaStr(255, 0, 0, hl * 0.68),
        rgbaStr(255, 0, 0, hl * 0.25),
        rgbaStr(255, 0, 0, 0)
      );
    }

    // ------------------------------------------------------------------
    // 9. EYE BRIGHTENING (lightCanvas G) & CATCHLIGHT (lightCanvas R)
    // ------------------------------------------------------------------
    const irisR = Math.max(2.5, a.eyeRadius * w * 0.44);
    if (e.eyeBright > 0.5) {
      const eb = (e.eyeBright / 100) * 0.95;
      for (const eye of [a.leftEye, a.rightEye]) {
        drawRadialEllipse(
          lCtx,
          eye.x * w,
          eye.y * h,
          irisR * 1.15,
          irisR * 1.05,
          faceAngle,
          rgbaStr(0, 255, 0, eb),
          rgbaStr(0, 255, 0, eb * 0.55),
          rgbaStr(0, 255, 0, 0)
        );
      }
    }

    if (e.catchlight > 0.5) {
      const cl = (e.catchlight / 100) * 0.92;
      const dotR = Math.max(1.3, irisR * 0.24);
      for (const eye of [a.leftEye, a.rightEye]) {
        const cx = eye.x * w;
        const cy = eye.y * h;
        // Primary 10:30 studio softbox glint
        drawRadialEllipse(
          lCtx,
          cx - irisR * 0.3,
          cy - irisR * 0.28,
          dotR,
          dotR * 0.9,
          0,
          rgbaStr(255, 0, 0, cl),
          rgbaStr(255, 0, 0, cl * 0.4),
          rgbaStr(255, 0, 0, 0)
        );
        // Subtle 4:30 fill reflection
        drawRadialEllipse(
          lCtx,
          cx + irisR * 0.28,
          cy + irisR * 0.24,
          dotR * 0.55,
          dotR * 0.55,
          0,
          rgbaStr(255, 0, 0, cl * 0.55),
          rgbaStr(255, 0, 0, cl * 0.15),
          rgbaStr(255, 0, 0, 0)
        );
      }
    }

    // ------------------------------------------------------------------
    // 10. SCLERA RED-VEIN REMOVAL & TEETH WHITENING (lightCanvas B)
    // ------------------------------------------------------------------
    if (e.removeRedVein > 0.5) {
      const rv = (e.removeRedVein / 100) * 0.85;
      lCtx.save();
      lCtx.fillStyle = rgbaStr(0, 0, 255, rv);
      lCtx.filter = `blur(${Math.max(1.0, faceWpx * 0.008).toFixed(1)}px)`;
      if (hasFullLm) {
        const lEyePoly = getPolyPoints(lm, LEFT_EYE_CONTOUR, w, h);
        const rEyePoly = getPolyPoints(lm, RIGHT_EYE_CONTOUR, w, h);
        if (lEyePoly.length >= 6) {
          lCtx.beginPath();
          traceSmoothPolygon(lCtx, lEyePoly);
          // Cut out iris center so sclera whitening only touches eye whites
          lCtx.moveTo(a.leftEye.x * w + irisR, a.leftEye.y * h);
          lCtx.arc(a.leftEye.x * w, a.leftEye.y * h, irisR, 0, Math.PI * 2, true);
          lCtx.fill('evenodd');
        }
        if (rEyePoly.length >= 6) {
          lCtx.beginPath();
          traceSmoothPolygon(lCtx, rEyePoly);
          lCtx.moveTo(a.rightEye.x * w + irisR, a.rightEye.y * h);
          lCtx.arc(a.rightEye.x * w, a.rightEye.y * h, irisR, 0, Math.PI * 2, true);
          lCtx.fill('evenodd');
        }
      } else {
        for (const eye of [a.leftEye, a.rightEye]) {
          lCtx.beginPath();
          lCtx.ellipse(eye.x * w, eye.y * h, irisR * 1.8, irisR * 0.85, faceAngle, 0, Math.PI * 2);
          lCtx.moveTo(eye.x * w + irisR, eye.y * h);
          lCtx.arc(eye.x * w, eye.y * h, irisR, 0, Math.PI * 2, true);
          lCtx.fill('evenodd');
        }
      }
      lCtx.restore();
    }

    const teethStrength = Math.max(e.teethWhiten, e.teethClean * 0.85);
    if (teethStrength > 0.5) {
      const tw = (teethStrength / 100) * 0.9;
      lCtx.save();
      lCtx.fillStyle = rgbaStr(0, 0, 255, tw);
      lCtx.filter = `blur(${Math.max(1.2, faceWpx * 0.01).toFixed(1)}px)`;
      if (hasFullLm) {
        const inner = getPolyPoints(lm, INNER_LIP_INDICES, w, h);
        if (inner.length >= 6) {
          lCtx.beginPath();
          traceSmoothPolygon(lCtx, inner);
          lCtx.fill();
        }
      } else {
        const mw = Math.hypot((a.rightMouth.x - a.leftMouth.x) * w, (a.rightMouth.y - a.leftMouth.y) * h) * 0.34;
        const mh = Math.max(2, faceHpx * 0.025);
        lCtx.beginPath();
        lCtx.ellipse(a.mouthCenter.x * w, a.mouthCenter.y * h, mw, mh, faceAngle, 0, Math.PI * 2);
        lCtx.fill();
      }
      lCtx.restore();
    }

    lCtx.restore();
  }

  return { colorCanvas, lightCanvas, hasContent };
}
