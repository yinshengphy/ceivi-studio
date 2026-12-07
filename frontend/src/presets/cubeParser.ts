/**
 * Adobe / DaVinci Resolve `.cube` 3D (and 1D) LUT File Parser
 *
 * Parses standard `.cube` text files:
 *   - `TITLE "..."`
 *   - `LUT_3D_SIZE N` (supports arbitrary N³: 17³, 33³, 64³, 65³, etc.)
 *   - `LUT_1D_SIZE N` (gracefully converts 1D LUT into 33³ 3D LUT strip)
 *   - `DOMAIN_MIN r g b` / `DOMAIN_MAX r g b` / `LUT_3D_INPUT_RANGE min max`
 *   - Performs exact trilinear resampling to 33×33×33 and packs into
 *     1089×33 PNG DataURL using unified layout: x = bIdx * 33 + rIdx, y = gIdx.
 */

import type { PresetItem } from '../types/recipe';
import {
  LUT_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  encodeRgbaToPngDataUrl,
} from './pngEncode';

export interface ParsedCubeLut {
  title: string;
  type: '3d' | '1d';
  sourceSize: number;
  domainMin: [number, number, number];
  domainMax: [number, number, number];
  lutDataUrl: string;
  rgba: Uint8ClampedArray;
  previewGradient: string;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v)))
      .toString(16)
      .padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

function sampleLutStripRgb(
  rgba: Uint8ClampedArray,
  rNorm: number,
  gNorm: number,
  bNorm: number,
): [number, number, number] {
  const rIdx = Math.max(0, Math.min(LUT_SIZE - 1, Math.round(clamp01(rNorm) * (LUT_SIZE - 1))));
  const gIdx = Math.max(0, Math.min(LUT_SIZE - 1, Math.round(clamp01(gNorm) * (LUT_SIZE - 1))));
  const bIdx = Math.max(0, Math.min(LUT_SIZE - 1, Math.round(clamp01(bNorm) * (LUT_SIZE - 1))));
  const off = (gIdx * LUT_STRIP_WIDTH + bIdx * LUT_SIZE + rIdx) * 4;
  return [rgba[off], rgba[off + 1], rgba[off + 2]];
}

function buildPreviewGradientFromLut(rgba: Uint8ClampedArray): string {
  const hi = sampleLutStripRgb(rgba, 0.88, 0.78, 0.68);
  const mid = sampleLutStripRgb(rgba, 0.45, 0.56, 0.54);
  const sh = sampleLutStripRgb(rgba, 0.14, 0.20, 0.28);
  return `linear-gradient(135deg, ${rgbToHex(hi[0], hi[1], hi[2])} 0%, ${rgbToHex(mid[0], mid[1], mid[2])} 52%, ${rgbToHex(sh[0], sh[1], sh[2])} 100%)`;
}

function stripFileExt(name: string): string {
  return name.replace(/\.[^./\\]+$/, '').trim();
}

/**
 * Parses a `.cube` LUT file text into a resampled 33×33×33 (1089×33) PNG Strip DataURL.
 */
export function parseCubeText(
  text: string,
  fallbackName = '自定义 3D LUT',
): ParsedCubeLut {
  if (!text || typeof text !== 'string') {
    throw new Error('无效的 .cube 文件内容（内容为空）');
  }

  const cleaned = text.replace(/^\uFEFF/, '');
  const lines = cleaned.split(/\r?\n/);

  let title = '';
  let size3D = 0;
  let size1D = 0;
  const domainMin: [number, number, number] = [0, 0, 0];
  const domainMax: [number, number, number] = [1, 1, 1];
  const values: number[] = [];

  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    const hashIdx = line.indexOf('#');
    if (hashIdx !== -1) {
      line = line.slice(0, hashIdx);
    }
    line = line.trim();
    if (!line) continue;

    // Fast path: numeric triplet line
    const firstChar = line.charCodeAt(0);
    const looksNumeric =
      (firstChar >= 48 && firstChar <= 57) ||
      firstChar === 45 || // '-'
      firstChar === 43 || // '+'
      firstChar === 46; // '.'

    if (looksNumeric) {
      const parts = line.split(/\s+/);
      if (parts.length >= 3) {
        const r = Number(parts[0]);
        const g = Number(parts[1]);
        const b = Number(parts[2]);
        if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
          values.push(r, g, b);
          continue;
        }
      }
    }

    // Metadata keywords (case-insensitive)
    const upper = line.toUpperCase();
    if (upper.startsWith('TITLE')) {
      const rawTitle = line.slice(5).trim();
      title = rawTitle.replace(/^["']|["']$/g, '').trim();
    } else if (upper.startsWith('LUT_3D_SIZE')) {
      const n = Number.parseInt(line.split(/\s+/)[1] ?? '', 10);
      if (!Number.isFinite(n) || n < 2 || n > 256) {
        throw new Error(`无效的 LUT_3D_SIZE: ${line}`);
      }
      size3D = n;
    } else if (upper.startsWith('LUT_1D_SIZE')) {
      const n = Number.parseInt(line.split(/\s+/)[1] ?? '', 10);
      if (!Number.isFinite(n) || n < 2 || n > 65536) {
        throw new Error(`无效的 LUT_1D_SIZE: ${line}`);
      }
      size1D = n;
    } else if (upper.startsWith('DOMAIN_MIN')) {
      const parts = line.split(/\s+/);
      if (parts.length >= 4) {
        const r = Number(parts[1]);
        const g = Number(parts[2]);
        const b = Number(parts[3]);
        if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
          domainMin[0] = r;
          domainMin[1] = g;
          domainMin[2] = b;
        }
      }
    } else if (upper.startsWith('DOMAIN_MAX')) {
      const parts = line.split(/\s+/);
      if (parts.length >= 4) {
        const r = Number(parts[1]);
        const g = Number(parts[2]);
        const b = Number(parts[3]);
        if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
          domainMax[0] = r;
          domainMax[1] = g;
          domainMax[2] = b;
        }
      }
    } else if (
      upper.startsWith('LUT_3D_INPUT_RANGE') ||
      upper.startsWith('LUT_1D_INPUT_RANGE')
    ) {
      const parts = line.split(/\s+/);
      if (parts.length >= 3) {
        const lo = Number(parts[1]);
        const hi = Number(parts[2]);
        if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) {
          domainMin[0] = domainMin[1] = domainMin[2] = lo;
          domainMax[0] = domainMax[1] = domainMax[2] = hi;
        }
      }
    }
  }

  const tripletCount = Math.floor(values.length / 3);
  if (size3D === 0 && size1D === 0) {
    // Attempt cubic inference if header omitted LUT_3D_SIZE
    const inferred = Math.round(Math.cbrt(tripletCount));
    if (inferred >= 2 && inferred * inferred * inferred === tripletCount) {
      size3D = inferred;
    } else {
      throw new Error('缺少 LUT_3D_SIZE 或 LUT_1D_SIZE 定义，无法解析 .cube 文件');
    }
  }

  const table = new Float32Array(values);
  const rgba = new Uint8ClampedArray(LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 4);
  const invTargetMax = 1 / (LUT_SIZE - 1);

  const spanR = domainMax[0] - domainMin[0] || 1;
  const spanG = domainMax[1] - domainMin[1] || 1;
  const spanB = domainMax[2] - domainMin[2] || 1;

  if (size3D > 0) {
    const expected = size3D * size3D * size3D;
    if (tripletCount < expected) {
      throw new Error(
        `.cube 3D LUT 数据不完整：声明尺寸 ${size3D}³ 需要 ${expected} 组 RGB，实际仅找到 ${tripletCount} 组`,
      );
    }

    const N = size3D;
    const N2 = N * N;
    const maxIdx = N - 1;

    // Adobe .cube spec order: R varies fastest, then G, then B slowest:
    // triplet index = b * N * N + g * N + r
    for (let gIdx = 0; gIdx < LUT_SIZE; gIdx++) {
      const gNorm = gIdx * invTargetMax;
      const uG = clamp01((gNorm - domainMin[1]) / spanG) * maxIdx;
      const g0 = Math.floor(uG);
      const g1 = g0 < maxIdx ? g0 + 1 : maxIdx;
      const fg = uG - g0;
      const invFg = 1 - fg;
      const rowBase = gIdx * LUT_STRIP_WIDTH;

      for (let bIdx = 0; bIdx < LUT_SIZE; bIdx++) {
        const bNorm = bIdx * invTargetMax;
        const uB = clamp01((bNorm - domainMin[2]) / spanB) * maxIdx;
        const b0 = Math.floor(uB);
        const b1 = b0 < maxIdx ? b0 + 1 : maxIdx;
        const fb = uB - b0;
        const invFb = 1 - fb;
        const sliceBase = rowBase + bIdx * LUT_SIZE;

        const b0Off = b0 * N2;
        const b1Off = b1 * N2;
        const g0Off = g0 * N;
        const g1Off = g1 * N;

        for (let rIdx = 0; rIdx < LUT_SIZE; rIdx++) {
          const rNorm = rIdx * invTargetMax;
          const uR = clamp01((rNorm - domainMin[0]) / spanR) * maxIdx;
          const r0 = Math.floor(uR);
          const r1 = r0 < maxIdx ? r0 + 1 : maxIdx;
          const fr = uR - r0;
          const invFr = 1 - fr;

          const i000 = (b0Off + g0Off + r0) * 3;
          const i100 = (b0Off + g0Off + r1) * 3;
          const i010 = (b0Off + g1Off + r0) * 3;
          const i110 = (b0Off + g1Off + r1) * 3;
          const i001 = (b1Off + g0Off + r0) * 3;
          const i101 = (b1Off + g0Off + r1) * 3;
          const i011 = (b1Off + g1Off + r0) * 3;
          const i111 = (b1Off + g1Off + r1) * 3;

          const outOff = (sliceBase + rIdx) * 4;
          for (let ch = 0; ch < 3; ch++) {
            const c00 = table[i000 + ch] * invFr + table[i100 + ch] * fr;
            const c10 = table[i010 + ch] * invFr + table[i110 + ch] * fr;
            const c01 = table[i001 + ch] * invFr + table[i101 + ch] * fr;
            const c11 = table[i011 + ch] * invFr + table[i111 + ch] * fr;

            const c0 = c00 * invFg + c10 * fg;
            const c1 = c01 * invFg + c11 * fg;
            const val = c0 * invFb + c1 * fb;

            rgba[outOff + ch] = Math.round(clamp01(val) * 255);
          }
          rgba[outOff + 3] = 255;
        }
      }
    }

    const lutDataUrl = encodeRgbaToPngDataUrl(rgba, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT);
    const resolvedTitle = title || stripFileExt(fallbackName) || '自定义 3D LUT';
    return {
      title: resolvedTitle,
      type: '3d',
      sourceSize: size3D,
      domainMin,
      domainMax,
      lutDataUrl,
      rgba,
      previewGradient: buildPreviewGradientFromLut(rgba),
    };
  } else {
    // 1D LUT conversion into 33×33×33 3D LUT Strip
    if (tripletCount < size1D) {
      throw new Error(
        `.cube 1D LUT 数据不完整：声明尺寸 ${size1D}，实际仅找到 ${tripletCount} 组`,
      );
    }
    const maxIdx = size1D - 1;
    const sample1D = (uNorm: number, ch: number): number => {
      const pos = clamp01(uNorm) * maxIdx;
      const i0 = Math.floor(pos);
      const i1 = i0 < maxIdx ? i0 + 1 : maxIdx;
      const f = pos - i0;
      return table[i0 * 3 + ch] * (1 - f) + table[i1 * 3 + ch] * f;
    };

    for (let gIdx = 0; gIdx < LUT_SIZE; gIdx++) {
      const gOut = Math.round(
        clamp01(sample1D((gIdx * invTargetMax - domainMin[1]) / spanG, 1)) * 255,
      );
      const rowBase = gIdx * LUT_STRIP_WIDTH;
      for (let bIdx = 0; bIdx < LUT_SIZE; bIdx++) {
        const bOut = Math.round(
          clamp01(sample1D((bIdx * invTargetMax - domainMin[2]) / spanB, 2)) * 255,
        );
        const sliceBase = rowBase + bIdx * LUT_SIZE;
        for (let rIdx = 0; rIdx < LUT_SIZE; rIdx++) {
          const rOut = Math.round(
            clamp01(sample1D((rIdx * invTargetMax - domainMin[0]) / spanR, 0)) * 255,
          );
          const outOff = (sliceBase + rIdx) * 4;
          rgba[outOff] = rOut;
          rgba[outOff + 1] = gOut;
          rgba[outOff + 2] = bOut;
          rgba[outOff + 3] = 255;
        }
      }
    }

    const lutDataUrl = encodeRgbaToPngDataUrl(rgba, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT);
    const resolvedTitle = title || stripFileExt(fallbackName) || '自定义 1D LUT';
    return {
      title: resolvedTitle,
      type: '1d',
      sourceSize: size1D,
      domainMin,
      domainMax,
      lutDataUrl,
      rgba,
      previewGradient: buildPreviewGradientFromLut(rgba),
    };
  }
}

/**
 * Parses a `.cube` file text directly into an importable `PresetItem` ready for `useEditorStore`.
 */
export function parseCubeToPreset(
  text: string,
  fileName = 'imported.cube',
): PresetItem {
  const parsed = parseCubeText(text, stripFileExt(fileName));
  const id = `custom_cube_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const sizeLabel =
    parsed.type === '3d'
      ? `${parsed.sourceSize}³ → 33³ 3D LUT`
      : `${parsed.sourceSize} 点 1D LUT`;

  return {
    id,
    name: parsed.title,
    subtitle: `导入 .cube · ${sizeLabel}`,
    category: 'custom',
    scope: 'color',
    tags: ['CUBE', '3D LUT', '自定义', parsed.title],
    badge: '3D LUT',
    previewGradient: parsed.previewGradient,
    isCustom: true,
    createdAt: Date.now(),
    recipePatch: {
      color: {
        lutId: id,
        lutName: parsed.title,
        lutDataUrl: parsed.lutDataUrl,
        lutIntensity: 85,
      },
    },
  };
}
