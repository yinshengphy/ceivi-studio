import { describe, expect, it } from 'vitest';
import {
  ADAPTIVE_LIMITS,
  BUILTIN_PRESETS,
  COLOR_LUT_STYLE_IDS,
  LUT_3D_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_URLS,
  LUT_STRIP_WIDTH,
  LUT_STYLE_IDS,
  PRESET_CATEGORIES,
  applyPresetToColor,
  applyPresetToRecipe,
  computeAdaptiveBase,
  computeImageStats,
  getLutStripForStyle,
  isLutStyleId,
  resolvePresetOffsets,
  solveWhiteBalance,
  type ImageLike,
  type ImageStats,
} from '../index';
import { hueDelta, srgbToOklch } from '../imageStats';
import {
  createDefaultRecipe,
  deepClone,
  type EditRecipe,
  type PresetCategory,
} from '../../types/recipe';

const INLINE_LUT_PNGS = import.meta.glob<string>('../luts/*.png', {
  query: '?inline',
  import: 'default',
  eager: true,
});

// ---------------------------------------------------------------------------
// Test image helpers
// ---------------------------------------------------------------------------

function makeSolidRgba(
  r: number,
  g: number,
  b: number,
  width = 32,
  height = 32,
): ImageLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  return { data, width, height };
}

/** Smooth horizontal grayscale gradient spanning [lo, hi] in 0..255 with optional RGB gain. */
function makeGradientRgba(
  lo: number,
  hi: number,
  gain: [number, number, number] = [1, 1, 1],
  width = 64,
  height = 32,
): ImageLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const t = width > 1 ? x / (width - 1) : 0.5;
      const base = lo + (hi - lo) * t;
      const idx = (y * width + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round(base * gain[0])));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(base * gain[1])));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(base * gain[2])));
      data[idx + 3] = 255;
    }
  }
  return { data, width, height };
}

function makeRichRecipe(): EditRecipe {
  const r = createDefaultRecipe();
  r.color.exposure = 0.15;
  r.color.contrast = 5;
  r.color.temp = -4;
  r.color.hsl.orange = { h: 2, s: -3, l: 4 };
  r.portrait.global.skin.smooth = 42;
  r.portrait.global.skin.neutralGray = 35;
  r.portrait.global.skin.whiten = 18;
  r.portrait.global.blemish.acne = 55;
  r.portrait.global.liquify.slimFace = 25;
  r.portrait.global.liquify.bigEyes = 15;
  r.portrait.global.eyesTeeth.eyeBright = 30;
  r.portrait.global.makeup.lipstick = 22;
  r.portrait.global.hair.crownVolume = 10;
  r.portrait.faceOverrides['face-1'] = { skin: { smooth: 60 } };
  r.bodyBg.body.slimWaist = 20;
  r.bodyBg.background.mode = 'solid';
  r.bodyBg.background.solidColor = '#336699';
  r.bodyBg.background.bokehBlur = 40;
  r.bodyBg.relight.intensity = 25;
  r.bodyBg.enhance.detail = 15;
  r.geometry.crop = { x: 0.1, y: 0.1, w: 0.8, h: 0.8 };
  r.geometry.rotation = 3.5;
  r.geometry.flipH = true;
  r.geometry.quarterTurns = 1;
  r.manual.liquifyStrokes = [
    {
      id: 'stroke-1',
      mode: 'push',
      points: [
        { x: 0.2, y: 0.3 },
        { x: 0.25, y: 0.35 },
      ],
      radius: 0.08,
      strength: 45,
    },
  ];
  r.manual.eraseMaskDataUrl = 'data:image/png;base64,AAAA';
  r.beautyAuto = { amount: 50, touched: ['skin.smooth'] };
  r.ai = { preservedMeta: true };
  return r;
}

// ---------------------------------------------------------------------------
// Minimal browser-standard PNG decoder (8-bit RGB / RGBA) + trilinear LUT sampler
// ---------------------------------------------------------------------------

interface DecodedPng {
  byteLength: number;
  width: number;
  height: number;
  channels: 3 | 4;
  pixels: Uint8Array;
}

const PNG_SIG = [137, 80, 78, 71, 13, 10, 26, 10];

function dataUrlToBytes(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',');
  if (comma < 0) throw new Error('Expected base64 PNG data URL');
  const bin = atob(dataUrl.slice(comma + 1));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

async function inflateZlib(compressed: Uint8Array): Promise<Uint8Array> {
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  const writePromise = writer.write(compressed as BufferSource).then(() => writer.close());
  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) chunks.push(value);
  }
  await writePromise;
  return concatBytes(chunks);
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

async function decodeLutPng(styleId: string): Promise<DecodedPng> {
  const dataUrl = INLINE_LUT_PNGS[`../luts/${styleId}.png`];
  if (!dataUrl) {
    throw new Error(`Missing bundled PNG strip for style '${styleId}'`);
  }
  const bytes = dataUrlToBytes(dataUrl);
  if (bytes.length < 33 || !PNG_SIG.every((v, i) => bytes[i] === v)) {
    throw new Error(`Invalid PNG signature for style '${styleId}'`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks: Uint8Array[] = [];

  let offset = 8;
  while (offset + 8 <= bytes.length) {
    const length = view.getUint32(offset, false);
    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7],
    );
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (type === 'IHDR') {
      width = view.getUint32(dataStart, false);
      height = view.getUint32(dataStart + 4, false);
      bitDepth = bytes[dataStart + 8];
      colorType = bytes[dataStart + 9];
    } else if (type === 'IDAT') {
      idatChunks.push(bytes.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4; // skip CRC
  }

  if (bitDepth !== 8 || (colorType !== 2 && colorType !== 6)) {
    throw new Error(`Unsupported PNG format (bitDepth=${bitDepth}, colorType=${colorType})`);
  }
  const channels: 3 | 4 = colorType === 6 ? 4 : 3;
  const raw = await inflateZlib(concatBytes(idatChunks));
  const rowBytes = width * channels;
  const pixels = new Uint8Array(height * rowBytes);

  for (let y = 0; y < height; y++) {
    const filter = raw[y * (rowBytes + 1)];
    const srcOff = y * (rowBytes + 1) + 1;
    const dstOff = y * rowBytes;
    const prevOff = (y - 1) * rowBytes;
    for (let x = 0; x < rowBytes; x++) {
      const f = raw[srcOff + x];
      const a = x >= channels ? pixels[dstOff + x - channels] : 0;
      const b = y > 0 ? pixels[prevOff + x] : 0;
      const c = y > 0 && x >= channels ? pixels[prevOff + x - channels] : 0;
      let val = f;
      if (filter === 1) val = (f + a) & 0xff;
      else if (filter === 2) val = (f + b) & 0xff;
      else if (filter === 3) val = (f + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) val = (f + paethPredictor(a, b, c)) & 0xff;
      else if (filter !== 0) throw new Error(`Unsupported PNG filter ${filter}`);
      pixels[dstOff + x] = val;
    }
  }
  return { byteLength: bytes.byteLength, width, height, channels, pixels };
}

/** Trilinear sample of a 1089x33 strip (x = b * 33 + r, y = g), rgb in [0, 1]. */
function sampleLutStrip(png: DecodedPng, rgb: [number, number, number]): [number, number, number] {
  const n = LUT_3D_SIZE;
  const pr = Math.max(0, Math.min(1, rgb[0])) * (n - 1);
  const pg = Math.max(0, Math.min(1, rgb[1])) * (n - 1);
  const pb = Math.max(0, Math.min(1, rgb[2])) * (n - 1);
  const r0 = Math.min(n - 2, Math.floor(pr));
  const g0 = Math.min(n - 2, Math.floor(pg));
  const b0 = Math.min(n - 2, Math.floor(pb));
  const fr = pr - r0;
  const fg = pg - g0;
  const fb = pb - b0;

  let outR = 0;
  let outG = 0;
  let outB = 0;
  for (let dr = 0; dr <= 1; dr++) {
    const wr = dr ? fr : 1 - fr;
    for (let dg = 0; dg <= 1; dg++) {
      const wg = dg ? fg : 1 - fg;
      for (let db = 0; db <= 1; db++) {
        const wb = db ? fb : 1 - fb;
        const w = wr * wg * wb;
        const x = (b0 + db) * n + (r0 + dr);
        const y = g0 + dg;
        const idx = (y * png.width + x) * png.channels;
        outR += (png.pixels[idx] / 255) * w;
        outG += (png.pixels[idx + 1] / 255) * w;
        outB += (png.pixels[idx + 2] / 255) * w;
      }
    }
  }
  return [outR, outG, outB];
}

// ---------------------------------------------------------------------------
// 1. computeImageStats
// ---------------------------------------------------------------------------

describe('computeImageStats', () => {
  it('handles pure black RGBA image accurately', () => {
    const stats = computeImageStats(makeSolidRgba(0, 0, 0));
    expect(stats.sampleCount).toBe(32 * 32);
    expect(stats.lumaMean).toBeCloseTo(0, 5);
    expect(stats.p1).toBe(0);
    expect(stats.p5).toBe(0);
    expect(stats.p50).toBe(0);
    expect(stats.p95).toBe(0);
    expect(stats.p99).toBe(0);
    expect(stats.shadowClip).toBe(1);
    expect(stats.highlightClip).toBe(0);
    expect(stats.meanChroma).toBeCloseTo(0, 5);
  });

  it('handles pure white RGBA image accurately', () => {
    const stats = computeImageStats(makeSolidRgba(255, 255, 255));
    expect(stats.sampleCount).toBe(32 * 32);
    expect(stats.lumaMean).toBeCloseTo(1, 5);
    expect(stats.p50).toBe(1);
    expect(stats.p99).toBe(1);
    expect(stats.highlightClip).toBe(1);
    expect(stats.shadowClip).toBe(0);
    expect(stats.meanChroma).toBeCloseTo(0, 4);
  });

  it('handles mid-gray neutral image with zero cast and no clipping', () => {
    const stats = computeImageStats(makeSolidRgba(128, 128, 128));
    expect(stats.lumaMean).toBeCloseTo(128 / 255, 3);
    expect(stats.p50).toBeCloseTo(128 / 255, 2);
    expect(stats.meanChroma).toBeLessThan(1e-3);
    expect(Math.abs(stats.castA)).toBeLessThan(1e-3);
    expect(Math.abs(stats.castB)).toBeLessThan(1e-3);
    expect(stats.neutralFraction).toBe(1);
    expect(stats.highlightClip).toBe(0);
    expect(stats.shadowClip).toBe(0);
  });

  it('detects warm cast vs cool cast and green cast on near-neutral scenes', () => {
    const warm = computeImageStats(makeSolidRgba(142, 130, 114));
    const cool = computeImageStats(makeSolidRgba(114, 128, 144));
    const green = computeImageStats(makeSolidRgba(118, 136, 120));

    expect(warm.castB).toBeGreaterThan(0.01);
    expect(solveWhiteBalance(warm.neutralRgb).temp).toBeLessThan(0);

    expect(cool.castB).toBeLessThan(-0.01);
    expect(solveWhiteBalance(cool.neutralRgb).temp).toBeGreaterThan(0);

    expect(green.castA).toBeLessThan(-0.01);
    expect(solveWhiteBalance(green.neutralRgb).tint).toBeGreaterThan(0);
  });

  it('measures clipped highlights and clipped shadows proportions accurately', () => {
    const width = 40;
    const height = 20;
    const data = new Uint8ClampedArray(width * height * 4);
    // 25% pure black, 25% pure white, 50% mid-gray
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const v = x < 10 ? 0 : x < 20 ? 255 : 128;
        data[idx] = v;
        data[idx + 1] = v;
        data[idx + 2] = v;
        data[idx + 3] = 255;
      }
    }
    const stats = computeImageStats({ data, width, height });
    expect(stats.shadowClip).toBeCloseTo(0.25, 2);
    expect(stats.highlightClip).toBeCloseTo(0.25, 2);
    expect(stats.p5).toBe(0);
    expect(stats.p95).toBe(1);
    expect(stats.p50).toBeCloseTo(128 / 255, 2);
  });

  it('handles empty images gracefully and strides large inputs deterministically', () => {
    const empty = computeImageStats({ data: new Uint8ClampedArray(0), width: 0, height: 0 });
    expect(empty.sampleCount).toBe(0);
    expect(empty.lumaMean).toBe(0.5);

    const large = makeGradientRgba(10, 240, [1, 1, 1], 512, 512);
    const s1 = computeImageStats(large);
    const s2 = computeImageStats(large);
    expect(s1.sampleCount).toBeGreaterThan(0);
    expect(s1.sampleCount).toBeLessThanOrEqual(65536);
    expect(s1).toEqual(s2);
  });
});

// ---------------------------------------------------------------------------
// 2. computeAdaptiveBase
// ---------------------------------------------------------------------------

describe('computeAdaptiveBase', () => {
  it('returns empty / zero adjustments for a balanced full-range neutral image', () => {
    const balanced = makeGradientRgba(10, 238, [1, 1, 1], 128, 32);
    const stats = computeImageStats(balanced);
    const base = computeAdaptiveBase(stats);
    expect(base.exposure ?? 0).toBe(0);
    expect(base.temp ?? 0).toBe(0);
    expect(base.tint ?? 0).toBe(0);
    expect(base.contrast ?? 0).toBe(0);
    expect(base.highlights ?? 0).toBe(0);
    expect(base.shadows ?? 0).toBe(0);
    expect(base.whites ?? 0).toBe(0);
    expect(base.blacks ?? 0).toBe(0);
  });

  it('respects ADAPTIVE_LIMITS clamping bounds across extreme synthetic stats', () => {
    const extremes: ImageStats[] = [
      computeImageStats(makeSolidRgba(0, 0, 0)),
      computeImageStats(makeSolidRgba(255, 255, 255)),
      computeImageStats(makeSolidRgba(255, 200, 120)),
      computeImageStats(makeSolidRgba(80, 190, 95)),
      computeImageStats(makeSolidRgba(90, 110, 220)),
      computeImageStats(makeSolidRgba(128, 128, 128)),
      computeImageStats(makeGradientRgba(200, 255, [1, 1, 1])),
      computeImageStats(makeGradientRgba(0, 40, [1, 1, 1])),
    ];
    for (const s of extremes) {
      const b = computeAdaptiveBase(s);
      if (b.exposure !== undefined) {
        expect(b.exposure).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.exposureDown);
        expect(b.exposure).toBeLessThanOrEqual(ADAPTIVE_LIMITS.exposure);
      }
      if (b.temp !== undefined) {
        expect(Math.abs(b.temp)).toBeLessThanOrEqual(ADAPTIVE_LIMITS.temp);
      }
      if (b.tint !== undefined) {
        expect(Math.abs(b.tint)).toBeLessThanOrEqual(ADAPTIVE_LIMITS.tint);
      }
      if (b.contrast !== undefined) {
        expect(b.contrast).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.contrastDown);
        expect(b.contrast).toBeLessThanOrEqual(ADAPTIVE_LIMITS.contrast);
      }
      if (b.highlights !== undefined) {
        expect(b.highlights).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.highlights);
        expect(b.highlights).toBeLessThanOrEqual(0);
      }
      if (b.shadows !== undefined) {
        expect(b.shadows).toBeGreaterThanOrEqual(0);
        expect(b.shadows).toBeLessThanOrEqual(ADAPTIVE_LIMITS.shadows);
      }
      if (b.whites !== undefined) {
        expect(b.whites).toBeGreaterThanOrEqual(0);
        expect(b.whites).toBeLessThanOrEqual(ADAPTIVE_LIMITS.whites);
      }
      if (b.blacks !== undefined) {
        expect(b.blacks).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.blacks);
        expect(b.blacks).toBeLessThanOrEqual(0);
      }
    }
  });

  it('boosts underexposed scenes safely without exceeding limits', () => {
    const dark = makeGradientRgba(8, 110, [1, 1, 1]);
    const base = computeAdaptiveBase(computeImageStats(dark));
    expect(base.exposure).toBeDefined();
    expect(base.exposure!).toBeGreaterThan(0.2);
    expect(base.exposure!).toBeLessThanOrEqual(ADAPTIVE_LIMITS.exposure);
  });

  it('reduces overexposed scenes conservatively without crushing bright whites into muddy gray', () => {
    const overexposed = makeGradientRgba(150, 255, [1, 1, 1]);
    const base = computeAdaptiveBase(computeImageStats(overexposed));
    expect(base.exposure).toBeDefined();
    expect(base.exposure!).toBeLessThan(0);
    expect(base.exposure!).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.exposureDown);
    expect(Math.abs(base.highlights ?? 0)).toBeLessThanOrEqual(ADAPTIVE_LIMITS.highlights);
  });

  it('keeps high-key snow/white scenes cleaner than severely overexposed scenes', () => {
    // High-key snow scene: dark subject (15% of pixels near 25) + bright snow (85% near 235)
    const width = 40;
    const height = 20;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < width * height; i++) {
      const v = i % 10 === 0 ? 28 : 235;
      data[i * 4] = v;
      data[i * 4 + 1] = v;
      data[i * 4 + 2] = v;
      data[i * 4 + 3] = 255;
    }
    const snowBase = computeAdaptiveBase(computeImageStats({ data, width, height }));
    const blownBase = computeAdaptiveBase(computeImageStats(makeSolidRgba(255, 255, 255)));
    expect(Math.abs(snowBase.exposure ?? 0)).toBeLessThan(Math.abs(blownBase.exposure ?? 0));
  });

  it('corrects mild warm and green colour casts conservatively in the right direction', () => {
    const warm = makeGradientRgba(25, 225, [1.08, 1.0, 0.88]);
    const warmBase = computeAdaptiveBase(computeImageStats(warm));
    expect(warmBase.temp).toBeDefined();
    expect(warmBase.temp!).toBeLessThan(0);
    expect(warmBase.temp!).toBeGreaterThanOrEqual(-ADAPTIVE_LIMITS.temp);

    const green = makeGradientRgba(25, 225, [0.92, 1.06, 0.94]);
    const greenBase = computeAdaptiveBase(computeImageStats(green));
    expect(greenBase.tint).toBeDefined();
    expect(greenBase.tint!).toBeGreaterThan(0);
    expect(greenBase.tint!).toBeLessThanOrEqual(ADAPTIVE_LIMITS.tint);
  });

  it('returns empty object when stats have sampleCount === 0', () => {
    const empty = computeImageStats({ data: new Uint8ClampedArray(0), width: 0, height: 0 });
    expect(computeAdaptiveBase(empty)).toEqual({});
  });
});

// ---------------------------------------------------------------------------
// 3. applyPresetToRecipe
// ---------------------------------------------------------------------------

describe('applyPresetToRecipe', () => {
  it('respects scope: color-only leaves portrait untouched, while scope=all applies curated beauty without touching non-preset sections', () => {
    const baseline = makeRichRecipe();
    const snapshot = deepClone(baseline);
    const stats = computeImageStats(makeGradientRgba(20, 220, [1.06, 1.0, 0.92]));

    for (const preset of BUILTIN_PRESETS) {
      const colorOnly = applyPresetToRecipe(baseline, preset, 100, 'color', stats);
      // Original baseline must never be mutated
      expect(baseline).toEqual(snapshot);
      // Color-only scope leaves portrait & all other non-color sections identical
      expect(colorOnly.portrait).toEqual(snapshot.portrait);
      expect(colorOnly.bodyBg).toEqual(snapshot.bodyBg);
      expect(colorOnly.geometry).toEqual(snapshot.geometry);
      expect(colorOnly.manual).toEqual(snapshot.manual);
      expect(colorOnly.localMasks).toEqual(snapshot.localMasks);
      expect(colorOnly.beautyAuto).toEqual(snapshot.beautyAuto);
      expect(colorOnly.ai).toEqual(snapshot.ai);

      // Full scope applies curated beauty offsets while keeping bodyBg/geometry/manual/ai intact
      const fullResult = applyPresetToRecipe(baseline, preset, 100, 'all', stats);
      expect(fullResult.bodyBg).toEqual(snapshot.bodyBg);
      expect(fullResult.geometry).toEqual(snapshot.geometry);
      expect(fullResult.manual).toEqual(snapshot.manual);
      expect(fullResult.localMasks).toEqual(snapshot.localMasks);
      expect(fullResult.beautyAuto).toEqual(snapshot.beautyAuto);
      expect(fullResult.ai).toEqual(snapshot.ai);
      if (preset.beauty && Object.keys(preset.beauty).length > 0) {
        expect(fullResult.portrait.global).not.toEqual(snapshot.portrait.global);
      }
      // Preset metadata recorded
      expect(fullResult.preset.id).toBe(preset.id);
      expect(fullResult.preset.name).toBe(preset.name);
      expect(fullResult.preset.intensity).toBe(100);
    }
  });

  it('intensity=0 acts as an exact identity no-op on recipe.color', () => {
    const baseline = makeRichRecipe();
    const stats = computeImageStats(makeGradientRgba(10, 120, [0.9, 1.06, 0.92]));

    for (const preset of BUILTIN_PRESETS) {
      const res = applyPresetToRecipe(baseline, preset, 0, 'color', stats);
      expect(res.color).toEqual(baseline.color);
      expect(res.preset.intensity).toBe(0);
    }
  });

  it('leaves recipe.color untouched when scope is non-color (portrait / bodyBg)', () => {
    const baseline = makeRichRecipe();
    const preset = BUILTIN_PRESETS[1];
    expect(applyPresetToRecipe(baseline, preset, 100, 'portrait').color).toEqual(baseline.color);
    expect(applyPresetToRecipe(baseline, preset, 100, 'bodyBg').color).toEqual(baseline.color);
  });

  it('scales colour offsets and LUT intensity monotonically from 0 -> 50 -> 100', () => {
    const baseline = createDefaultRecipe();
    const stats = computeImageStats(makeGradientRgba(15, 170, [1.07, 1.0, 0.9]));

    for (const preset of BUILTIN_PRESETS) {
      const c0 = applyPresetToRecipe(baseline, preset, 0, 'color', stats).color;
      const c25 = applyPresetToRecipe(baseline, preset, 25, 'color', stats).color;
      const c50 = applyPresetToRecipe(baseline, preset, 50, 'color', stats).color;
      const c100 = applyPresetToRecipe(baseline, preset, 100, 'color', stats).color;

      // At intensity=0 no LUT is attached (identity); for >0 LUT intensity scales monotonically
      expect(c0.lutDataUrl).toBeNull();
      expect(c25.lutDataUrl).toBeTruthy();
      expect(c50.lutDataUrl).toBe(c25.lutDataUrl);
      expect(c100.lutDataUrl).toBe(c25.lutDataUrl);
      expect(c25.lutIntensity).toBe(Math.round((preset.lutIntensity ?? 100) * 0.25));
      expect(c50.lutIntensity).toBe(Math.round((preset.lutIntensity ?? 100) * 0.5));
      expect(c100.lutIntensity).toBe(Math.round(preset.lutIntensity ?? 100));
      expect(c25.lutIntensity).toBeGreaterThan(0);
      expect(c50.lutIntensity).toBeGreaterThanOrEqual(c25.lutIntensity);
      expect(c100.lutIntensity).toBeGreaterThanOrEqual(c50.lutIntensity);

      // Every resolved numeric offset moves monotonically from 0 -> 50 -> 100
      const offsets = resolvePresetOffsets(preset, stats);
      for (const [key, delta] of Object.entries(offsets)) {
        if (!delta) continue;
        const k = key as keyof typeof c0;
        const v0 = c0[k] as number;
        const v50 = c50[k] as number;
        const v100 = c100[k] as number;
        if (delta > 0) {
          expect(v50).toBeGreaterThanOrEqual(v0);
          expect(v100).toBeGreaterThanOrEqual(v50);
        } else {
          expect(v50).toBeLessThanOrEqual(v0);
          expect(v100).toBeLessThanOrEqual(v50);
        }
      }
    }
  });

  it('applies adaptive base only when stats are provided and respects preset.adaptive weights', () => {
    const baseline = createDefaultRecipe();
    // Underexposed + green cast -> adaptive wants positive exposure and positive tint
    const stats = computeImageStats(makeGradientRgba(12, 120, [0.91, 1.07, 0.93]));
    const adaptive = computeAdaptiveBase(stats);
    expect(adaptive.exposure).toBeGreaterThan(0.2);
    expect(adaptive.tint).toBeGreaterThan(2);

    const natural = BUILTIN_PRESETS.find((p) => p.id === 'portrait-natural')!;
    const sunset = BUILTIN_PRESETS.find((p) => p.id === 'mood-sunsetgold')!;
    const darkforest = BUILTIN_PRESETS.find((p) => p.id === 'mood-darkforest')!;
    const bwSoft = BUILTIN_PRESETS.find((p) => p.id === 'bw-soft')!;

    // Omitted stats -> no adaptive exposure/WB offsets
    const natNoStats = applyPresetToColor(baseline.color, natural, 100, undefined);
    const natWithStats = applyPresetToColor(baseline.color, natural, 100, stats);
    expect(natNoStats.exposure).toBe(0);
    expect(natNoStats.tint).toBe(0);
    expect(natWithStats.exposure).toBeGreaterThan(0.2);
    expect(natWithStats.tint).toBeGreaterThan(2);

    // bw-soft sets adaptive.wb = 0 -> tint/temp stay 0 even with green-cast stats
    const bwWithStats = applyPresetToColor(baseline.color, bwSoft, 100, stats);
    expect(bwWithStats.temp).toBe(0);
    expect(bwWithStats.tint).toBe(0);
    expect(bwWithStats.bw).toBe(true);

    // mood-sunsetgold lowers wb weight (0.25) relative to portrait-natural (1.0)
    const sunsetWithStats = applyPresetToColor(baseline.color, sunset, 100, stats);
    expect(Math.abs(sunsetWithStats.tint)).toBeLessThan(Math.abs(natWithStats.tint));

    // mood-darkforest lowers exposure weight (0.6) relative to portrait-natural (1.0)
    const forestWithStats = applyPresetToColor(baseline.color, darkforest, 100, stats);
    expect(forestWithStats.exposure).toBeLessThan(natWithStats.exposure);
  });
});

// ---------------------------------------------------------------------------
// 4. Built-in 16 presets, LUT PNG assets & Fitzpatrick I-VI skin protection
// ---------------------------------------------------------------------------

describe('BUILTIN_PRESETS and shipped 33^3 LUT strips', () => {
  const VALID_CATEGORIES = new Set<PresetCategory>(['portrait', 'film', 'mood', 'bw']);

  it('ships 16 unique presets covering all 4 contract categories with curated beauty profiles', () => {
    expect(BUILTIN_PRESETS).toHaveLength(16);
    expect(PRESET_CATEGORIES.map((c) => c.id)).toEqual(['portrait', 'film', 'mood', 'bw']);

    const ids = new Set<string>();
    const counts: Record<PresetCategory, number> = { portrait: 0, film: 0, mood: 0, bw: 0 };

    for (const preset of BUILTIN_PRESETS) {
      expect(ids.has(preset.id)).toBe(false);
      ids.add(preset.id);
      expect(VALID_CATEGORIES.has(preset.category)).toBe(true);
      counts[preset.category]++;
      expect(preset.scope).toBe('all');
      expect(preset.beauty).toBeDefined();
      const beautyVals = Object.values(preset.beauty ?? {});
      expect(beautyVals.length).toBeGreaterThan(0);
      for (const v of beautyVals) {
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(100);
      }
      expect(preset.name.length).toBeGreaterThan(0);
      expect(preset.subtitle.length).toBeGreaterThan(0);
      expect(preset.previewGradient.length).toBeGreaterThan(0);
      expect(preset.lutStyleId).toBeTruthy();
      expect(isLutStyleId(preset.lutStyleId)).toBe(true);
      expect(getLutStripForStyle(preset.lutStyleId)).toBeTruthy();
    }

    expect(counts).toEqual({ portrait: 5, film: 4, mood: 4, bw: 3 });
    expect(getLutStripForStyle('non-existent-lut')).toBeNull();
    expect(getLutStripForStyle(null)).toBeNull();
    expect(LUT_STYLE_IDS).toHaveLength(16);
    expect(Object.keys(LUT_STRIP_URLS)).toHaveLength(16);
  });

  it('every shipped LUT PNG is a valid 1089x33 strip and total asset size is under 1.5 MB', async () => {
    let totalBytes = 0;

    for (const styleId of LUT_STYLE_IDS) {
      const png = await decodeLutPng(styleId);
      totalBytes += png.byteLength;
      expect(png.width).toBe(LUT_STRIP_WIDTH);
      expect(png.height).toBe(LUT_STRIP_HEIGHT);

      // Verify monotonic neutral ramp (black < mid < white)
      const [blkL] = srgbToOklch(...sampleLutStrip(png, [0, 0, 0]));
      const [midL] = srgbToOklch(...sampleLutStrip(png, [0.5, 0.5, 0.5]));
      const [whtL] = srgbToOklch(...sampleLutStrip(png, [1, 1, 1]));
      expect(blkL).toBeLessThan(0.12);
      expect(midL).toBeGreaterThan(blkL + 0.25);
      expect(whtL).toBeGreaterThan(0.92);
      expect(whtL).toBeGreaterThan(midL + 0.25);
    }

    expect(totalBytes).toBeLessThan(1.5 * 1024 * 1024);
  });

  it('all 13 colour LUT PNGs protect Fitzpatrick I-VI skin tones (bounded OKLCh hue shift & non-clipped)', async () => {
    // Representative Fitzpatrick I–VI skin tones (sRGB 0..255)
    const litSkinSwatches: Array<{ name: string; rgb: [number, number, number] }> = [
      { name: 'F1 fair pink', rgb: [245, 214, 198] },
      { name: 'F1 fair warm', rgb: [240, 210, 185] },
      { name: 'F2 east asian', rgb: [226, 188, 162] },
      { name: 'F3 medium', rgb: [209, 163, 129] },
      { name: 'F4 olive', rgb: [178, 129, 95] },
      { name: 'F5 brown', rgb: [136, 87, 60] },
      { name: 'F6 deep', rgb: [84, 52, 38] },
    ];
    const shadowSkinSwatches: Array<{ name: string; rgb: [number, number, number] }> = [
      { name: 'F2 shadow', rgb: [165, 128, 108] },
      { name: 'F6 deep shadow', rgb: [54, 34, 26] },
    ];

    expect(COLOR_LUT_STYLE_IDS).toHaveLength(13);

    for (const styleId of COLOR_LUT_STYLE_IDS) {
      const png = await decodeLutPng(styleId);

      for (const swatch of litSkinSwatches) {
        const rgbIn: [number, number, number] = [
          swatch.rgb[0] / 255,
          swatch.rgb[1] / 255,
          swatch.rgb[2] / 255,
        ];
        const rgbOut = sampleLutStrip(png, rgbIn);
        // Non-clipped output (neither crushed to black nor blown to white)
        for (const ch of rgbOut) {
          expect(ch, `${styleId} on ${swatch.name}`).toBeGreaterThan(0.03);
          expect(ch, `${styleId} on ${swatch.name}`).toBeLessThan(0.995);
        }

        const [L0, C0, h0] = srgbToOklch(...rgbIn);
        const [L1, C1, h1] = srgbToOklch(...rgbOut);
        const dh = Math.abs(hueDelta(h1, h0));
        const chromaRatio = C1 / C0;
        const dL = Math.abs(L1 - L0);

        expect(dh, `${styleId} hue shift on ${swatch.name}`).toBeLessThanOrEqual(7.0);
        expect(chromaRatio, `${styleId} chroma ratio on ${swatch.name}`).toBeGreaterThanOrEqual(0.75);
        expect(chromaRatio, `${styleId} chroma ratio on ${swatch.name}`).toBeLessThanOrEqual(1.25);
        expect(dL, `${styleId} lightness delta on ${swatch.name}`).toBeLessThanOrEqual(0.1);
      }

      for (const swatch of shadowSkinSwatches) {
        const rgbIn: [number, number, number] = [
          swatch.rgb[0] / 255,
          swatch.rgb[1] / 255,
          swatch.rgb[2] / 255,
        ];
        const rgbOut = sampleLutStrip(png, rgbIn);
        for (const ch of rgbOut) {
          expect(ch, `${styleId} on ${swatch.name}`).toBeGreaterThan(0.02);
          expect(ch, `${styleId} on ${swatch.name}`).toBeLessThan(0.99);
        }
        const [, C0, h0] = srgbToOklch(...rgbIn);
        const [, C1, h1] = srgbToOklch(...rgbOut);
        expect(Math.abs(hueDelta(h1, h0)), `${styleId} hue shift on ${swatch.name}`).toBeLessThanOrEqual(
          11.5,
        );
        expect(C1 / C0, `${styleId} chroma ratio on ${swatch.name}`).toBeGreaterThanOrEqual(0.7);
      }
    }
  });

  it('monochrome LUT strips keep saturated inputs near-neutral monochrome', async () => {
    const bwIds = LUT_STYLE_IDS.filter((id) => id.startsWith('bw'));
    expect(bwIds).toHaveLength(3);
    const probes: Array<[number, number, number]> = [
      [0.85, 0.2, 0.15],
      [0.15, 0.75, 0.25],
      [0.2, 0.35, 0.85],
    ];
    for (const styleId of bwIds) {
      const png = await decodeLutPng(styleId);
      for (const p of probes) {
        const [, C] = srgbToOklch(...sampleLutStrip(png, p));
        // Subtle warm/silver paper split-toning stays under 0.015 OKLab chroma
        expect(C, `${styleId} chroma`).toBeLessThan(0.015);
      }
    }
  });
});
