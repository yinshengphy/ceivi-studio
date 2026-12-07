import { describe, expect, it } from 'vitest';
import {
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  createDefaultLocalMask,
  createDefaultRecipe,
} from '../../types/recipe';
import {
  BUILTIN_PRESETS,
  LUT_STYLE_IDS,
  SHARE_CODE_PREFIX,
  applyPresetToRecipe,
  bakeLutRgba,
  clearLutCache,
  createCustomPresetFromRecipe,
  decodePresetShareCode,
  encodePresetShareCode,
  evaluateLutStyleRgb,
  getLutStripForStyle,
  parseCubeText,
  parseCubeToPreset,
  parseXmpText,
  parseXmpToPreset,
  readPngDimensionsFromDataUrl,
} from '../index';

/** Helper: generates a synthetic .cube text for arbitrary N³ with an analytic RGB transform */
function generateSyntheticCube(
  size: number,
  title: string,
  fn: (r: number, g: number, b: number) => [number, number, number],
  domainMin: [number, number, number] = [0, 0, 0],
  domainMax: [number, number, number] = [1, 1, 1],
): string {
  const lines: string[] = [
    '# Generated synthetic 3D LUT for testing',
    `TITLE "${title}"`,
    `LUT_3D_SIZE ${size}`,
    `DOMAIN_MIN ${domainMin.join(' ')}`,
    `DOMAIN_MAX ${domainMax.join(' ')}`,
    '',
  ];
  const inv = 1 / (size - 1);
  // Adobe .cube order: B outer, G middle, R inner (fastest)
  for (let b = 0; b < size; b++) {
    for (let g = 0; g < size; g++) {
      for (let r = 0; r < size; r++) {
        const [ro, go, bo] = fn(r * inv, g * inv, b * inv);
        lines.push(`${ro.toFixed(6)} ${go.toFixed(6)} ${bo.toFixed(6)}`);
      }
    }
  }
  return lines.join('\n');
}

describe('Builtin Presets Library (31 presets)', () => {
  it('contains all 31 presets across the 5 required categories with exact counts', () => {
    expect(BUILTIN_PRESETS.length).toBe(31);

    const byCat = BUILTIN_PRESETS.reduce<Record<string, number>>((acc, p) => {
      acc[p.category] = (acc[p.category] ?? 0) + 1;
      return acc;
    }, {});

    expect(byCat.all_in_one).toBe(8);
    expect(byCat.beauty).toBe(6);
    expect(byCat.film).toBe(6);
    expect(byCat.style).toBe(6);
    expect(byCat.commercial).toBe(5);
  });

  it('has unique IDs, unique names, valid metadata, and distinct applied recipes', () => {
    const ids = new Set<string>();
    const names = new Set<string>();
    const appliedFingerprints = new Set<string>();

    for (const preset of BUILTIN_PRESETS) {
      expect(ids.has(preset.id)).toBe(false);
      ids.add(preset.id);

      expect(names.has(preset.name)).toBe(false);
      names.add(preset.name);

      expect(preset.name.trim().length).toBeGreaterThan(0);
      expect(preset.subtitle.trim().length).toBeGreaterThan(0);
      expect(preset.previewGradient).toContain('linear-gradient');
      expect(preset.tags.length).toBeGreaterThan(0);

      const applied = applyPresetToRecipe(createDefaultRecipe(), preset, 100);
      // Strip preset name/id/lutDataUrl length when fingerprinting recipe parameters
      const fp = JSON.stringify({
        color: { ...applied.color, lutDataUrl: applied.color.lutDataUrl ? 'LUT' : null },
        portrait: applied.portrait.global,
        bodyBg: applied.bodyBg,
      });
      expect(appliedFingerprints.has(fp)).toBe(false);
      appliedFingerprints.add(fp);
    }
  });

  it('ensures pure beauty presets never alter color parameters', () => {
    const beautyPresets = BUILTIN_PRESETS.filter((p) => p.category === 'beauty');
    expect(beautyPresets.length).toBe(6);

    const base = createDefaultRecipe();
    base.color.temp = 22;
    base.color.exposure = 0.45;
    base.color.contrast = 15;

    for (const preset of beautyPresets) {
      expect(preset.recipePatch.color).toBeUndefined();
      expect(preset.lutStyleId).toBeUndefined();

      const result = applyPresetToRecipe(base, preset, 100, 'all');
      expect(result.color).toEqual(base.color);
    }

    // Full-body preset explicitly enables bgProtect
    const fullBody = beautyPresets.find((p) => p.id === 'beauty_fullbody_ratio');
    expect(fullBody).toBeDefined();
    const appliedBody = applyPresetToRecipe(base, fullBody!, 100);
    expect(appliedBody.bodyBg.body.bgProtect).toBe(true);
    expect(appliedBody.bodyBg.body.longLegs).toBeGreaterThan(40);
    expect(appliedBody.bodyBg.body.slimWaist).toBeGreaterThan(40);
  });

  it('ensures all 12 film and style presets attach valid baked 1089x33 3D LUTs', () => {
    const lutPresets = BUILTIN_PRESETS.filter(
      (p) => p.category === 'film' || p.category === 'style',
    );
    expect(lutPresets.length).toBe(12);

    const usedLutIds = new Set<string>();
    for (const preset of lutPresets) {
      expect(preset.lutStyleId).toBeDefined();
      usedLutIds.add(preset.lutStyleId!);

      const applied = applyPresetToRecipe(createDefaultRecipe(), preset, 100);
      expect(applied.color.lutDataUrl).toBeTruthy();
      expect(applied.color.lutIntensity).toBeGreaterThan(0);

      const dims = readPngDimensionsFromDataUrl(applied.color.lutDataUrl!);
      expect(dims).toEqual({ width: LUT_STRIP_WIDTH, height: LUT_STRIP_HEIGHT });
    }
    expect(usedLutIds.size).toBe(12);
  });

  it('configures commercial presets with accurate background, dewrinkle, and pure-bg parameters', () => {
    const byId = new Map(BUILTIN_PRESETS.map((p) => [p.id, p]));

    const haimaBlue = applyPresetToRecipe(createDefaultRecipe(), byId.get('comm_id_haima_blue')!, 100);
    expect(haimaBlue.bodyBg.background.mode).toBe('solid');
    expect(haimaBlue.bodyBg.background.solidColor).toBe('#4B89DC');
    expect(haimaBlue.bodyBg.clothing.dewrinkle).toBeGreaterThan(50);

    const pureWhite = applyPresetToRecipe(createDefaultRecipe(), byId.get('comm_id_pure_white')!, 100);
    expect(pureWhite.bodyBg.background.mode).toBe('solid');
    expect(pureWhite.bodyBg.background.solidColor).toBe('#FFFFFF');

    const ecom = applyPresetToRecipe(createDefaultRecipe(), byId.get('comm_ecommerce_apparel')!, 100);
    expect(ecom.bodyBg.clothing.dewrinkle).toBeGreaterThanOrEqual(85);
    expect(ecom.bodyBg.clothing.textureProtect).toBeGreaterThanOrEqual(80);
    expect(ecom.color.sharpen).toBeGreaterThanOrEqual(30);

    const studio = applyPresetToRecipe(createDefaultRecipe(), byId.get('comm_studio_solid')!, 100);
    expect(studio.bodyBg.background.pureBgClean).toBeGreaterThanOrEqual(75);
    expect(studio.bodyBg.relight.intensity).toBeGreaterThan(20);
  });
});

describe('33×33×33 3D LUT Bakery (lutBakery.ts)', () => {
  it('bakes all 12 film/cinematic styles into valid 1089×33 PNG DataURLs with caching', () => {
    clearLutCache();
    expect(LUT_STYLE_IDS.length).toBe(12);

    const uniqueDataUrls = new Set<string>();
    for (const styleId of LUT_STYLE_IDS) {
      const url1 = getLutStripForStyle(styleId);
      expect(url1).toBeTruthy();
      expect(url1!.startsWith('data:image/png;base64,')).toBe(true);
      uniqueDataUrls.add(url1!);

      const dims = readPngDimensionsFromDataUrl(url1!);
      expect(dims).toEqual({ width: 1089, height: 33 });

      // Second call hits in-memory cache and returns exact same reference
      const url2 = getLutStripForStyle(styleId);
      expect(url2).toBe(url1);
    }
    expect(uniqueDataUrls.size).toBe(12);

    expect(getLutStripForStyle('')).toBeNull();
    expect(getLutStripForStyle('nonexistent_style')).toBeNull();
  });

  it('strictly obeys unified coordinate layout x = bIdx * 33 + rIdx, y = gIdx', () => {
    const rgba = bakeLutRgba('identity');
    expect(rgba.length).toBe(1089 * 33 * 4);

    const checkPoint = (rIdx: number, gIdx: number, bIdx: number) => {
      const x = bIdx * 33 + rIdx;
      const y = gIdx;
      const off = (y * 1089 + x) * 4;
      expect(rgba[off]).toBe(Math.round((rIdx / 32) * 255));
      expect(rgba[off + 1]).toBe(Math.round((gIdx / 32) * 255));
      expect(rgba[off + 2]).toBe(Math.round((bIdx / 32) * 255));
      expect(rgba[off + 3]).toBe(255);
    };

    checkPoint(0, 0, 0);
    checkPoint(32, 0, 0);
    checkPoint(0, 32, 0);
    checkPoint(0, 0, 32);
    checkPoint(32, 32, 32);
    checkPoint(11, 22, 7);
    checkPoint(29, 5, 19);
  });

  it('produces genuinely distinct film color-science responses across styles', () => {
    // Ilford HP5 should produce monochrome silver output on saturated red/green/blue
    const [hr, hg, hb] = evaluateLutStyleRgb('ilford_hp5', 0.9, 0.2, 0.1);
    expect(Math.abs(hr - hg)).toBeLessThan(0.02);
    expect(Math.abs(hg - hb)).toBeLessThan(0.02);

    // Wong Kar-Wai: dark shadow shifts cyan/teal (G & B > R), bright highlight shifts warm amber (R > B)
    const [wsr, wsg, wsb] = evaluateLutStyleRgb('wong_kar_wai', 0.15, 0.15, 0.15);
    expect(wsg).toBeGreaterThan(wsr);
    expect(wsb).toBeGreaterThan(wsr);

    const [whr, , whb] = evaluateLutStyleRgb('wong_kar_wai', 0.85, 0.85, 0.85);
    expect(whr).toBeGreaterThan(whb + 0.04);

    // California Sunset: warm golden boost on neutral midtones
    const [csr, , csb] = evaluateLutStyleRgb('california_sunset', 0.6, 0.6, 0.6);
    expect(csr).toBeGreaterThan(csb + 0.05);

    // Cyber Neon: deep electric blue shadows
    const [cnr, , cnb] = evaluateLutStyleRgb('cyber_neon', 0.15, 0.15, 0.15);
    expect(cnb).toBeGreaterThan(cnr + 0.05);

    // Kodak Portra 400 lifts black toe cleanly
    const [pr, pg, pb] = evaluateLutStyleRgb('kodak_portra400', 0, 0, 0);
    expect(pr).toBeGreaterThan(0.02);
    expect(pg).toBeGreaterThan(0.02);
    expect(pb).toBeGreaterThan(0.02);
  });
});

describe('.cube 3D LUT Parser (cubeParser.ts)', () => {
  it('parses 17³ .cube and trilinearly resamples accurately to 1089×33 strip', () => {
    const cube17 = generateSyntheticCube(
      17,
      'Warm Swap 17',
      (r, g, b) => [
        Math.min(1, r * 0.9 + 0.08),
        g * 0.85 + 0.05,
        b * 0.75,
      ],
    );

    const parsed = parseCubeText(cube17);
    expect(parsed.title).toBe('Warm Swap 17');
    expect(parsed.type).toBe('3d');
    expect(parsed.sourceSize).toBe(17);

    const dims = readPngDimensionsFromDataUrl(parsed.lutDataUrl);
    expect(dims).toEqual({ width: 1089, height: 33 });

    // Check midpoint (r=0.5, g=0.5, b=0.5) => rIdx=16, gIdx=16, bIdx=16
    const off = (16 * 1089 + 16 * 33 + 16) * 4;
    expect(Math.abs(parsed.rgba[off] - Math.round((0.5 * 0.9 + 0.08) * 255))).toBeLessThanOrEqual(2);
    expect(Math.abs(parsed.rgba[off + 1] - Math.round((0.5 * 0.85 + 0.05) * 255))).toBeLessThanOrEqual(2);
    expect(Math.abs(parsed.rgba[off + 2] - Math.round(0.5 * 0.75 * 255))).toBeLessThanOrEqual(2);
  });

  it('parses 33³ and 65³ .cube preserving Adobe R-fastest / B-slowest channel axis mapping', () => {
    // Channel permutation (R, G, B) -> (B, R, G) specifically tests R/G/B axis correctness!
    const cube33 = generateSyntheticCube(33, 'Axis Test 33', (r, g, b) => [b, r, g]);
    const parsed33 = parseCubeText(cube33);
    expect(parsed33.sourceSize).toBe(33);

    // Pure input R=1, G=0, B=0 => (rIdx=32, gIdx=0, bIdx=0) should output (0, 255, 0)
    const offRed = (0 * 1089 + 0 * 33 + 32) * 4;
    expect(parsed33.rgba[offRed]).toBe(0);
    expect(parsed33.rgba[offRed + 1]).toBe(255);
    expect(parsed33.rgba[offRed + 2]).toBe(0);

    // Pure input R=0, G=0, B=1 => (rIdx=0, gIdx=0, bIdx=32) should output (255, 0, 0)
    const offBlue = (0 * 1089 + 32 * 33 + 0) * 4;
    expect(parsed33.rgba[offBlue]).toBe(255);
    expect(parsed33.rgba[offBlue + 1]).toBe(0);
    expect(parsed33.rgba[offBlue + 2]).toBe(0);

    // Test 65³ downsampling to 33³
    const cube65 = generateSyntheticCube(65, 'Studio 65', (r, g, b) => [r, g, b]);
    const parsed65 = parseCubeText(cube65);
    expect(parsed65.sourceSize).toBe(65);
    expect(readPngDimensionsFromDataUrl(parsed65.lutDataUrl)).toEqual({
      width: 1089,
      height: 33,
    });
    const midOff = (16 * 1089 + 16 * 33 + 16) * 4;
    expect(Math.abs(parsed65.rgba[midOff] - 128)).toBeLessThanOrEqual(1);
  });

  it('converts .cube directly into a PresetItem and rejects invalid .cube files', () => {
    const cube = generateSyntheticCube(5, 'Quick Look', (r, g, b) => [r, g * 0.9, b * 0.8]);
    const preset = parseCubeToPreset(cube, 'quick_look.cube');

    expect(preset.name).toBe('Quick Look');
    expect(preset.category).toBe('custom');
    expect(preset.scope).toBe('color');
    expect(preset.isCustom).toBe(true);
    expect(preset.recipePatch.color?.lutDataUrl).toBeTruthy();

    const applied = applyPresetToRecipe(createDefaultRecipe(), preset, 100);
    expect(applied.color.lutDataUrl).toBe(preset.recipePatch.color?.lutDataUrl);
    expect(applied.color.lutIntensity).toBe(85);

    expect(() => parseCubeText('')).toThrow();
    expect(() => parseCubeText('LUT_3D_SIZE 17\n0 0 0\n')).toThrow(/不完整/);
  });

  it('supports 1D .cube files (LUT_1D_SIZE) and packs them into 1089×33 strip', () => {
    const cube1D = [
      'TITLE "Warm 1D Curve"',
      'LUT_1D_SIZE 3',
      '0.00 0.00 0.00',
      '0.60 0.50 0.40',
      '1.00 0.95 0.90',
    ].join('\n');

    const parsed = parseCubeText(cube1D);
    expect(parsed.type).toBe('1d');
    expect(parsed.sourceSize).toBe(3);
    expect(readPngDimensionsFromDataUrl(parsed.lutDataUrl)).toEqual({
      width: 1089,
      height: 33,
    });
    // Midtone (16, 16, 16) -> R=0.60, G=0.50, B=0.40
    const midOff = (16 * 1089 + 16 * 33 + 16) * 4;
    expect(parsed.rgba[midOff]).toBe(Math.round(0.6 * 255));
    expect(parsed.rgba[midOff + 1]).toBe(Math.round(0.5 * 255));
    expect(parsed.rgba[midOff + 2]).toBe(Math.round(0.4 * 255));
  });
});

describe('Lightroom .xmp Preset Parser (xmpParser.ts)', () => {
  it('parses real Adobe Camera Raw .xmp attributes, HSL, split toning, and ToneCurvePV2012', () => {
    const sampleXmp = `<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
      crs:WhiteBalance="Custom"
      crs:Temperature="6400"
      crs:Tint="+12"
      crs:Exposure2012="+0.65"
      crs:Contrast2012="+18"
      crs:Highlights2012="-35"
      crs:Shadows2012="+42"
      crs:Whites2012="+15"
      crs:Blacks2012="-12"
      crs:Clarity2012="+10"
      crs:Dehaze="+8"
      crs:Vibrance="+22"
      crs:Saturation="-6"
      crs:HueAdjustmentOrange="-4"
      crs:SaturationAdjustmentOrange="-10"
      crs:LuminanceAdjustmentOrange="+14"
      crs:HueAdjustmentBlue="-15"
      crs:SaturationAdjustmentBlue="+20"
      crs:LuminanceAdjustmentBlue="-8"
      crs:SplitToningShadowHue="210"
      crs:SplitToningShadowSaturation="18"
      crs:SplitToningHighlightHue="42"
      crs:SplitToningHighlightSaturation="24"
      crs:SplitToningBalance="-15"
      crs:GrainAmount="25"
      crs:PostCropVignetteAmount="-18">
      <crs:Name>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">法式胶片暖调 LR</rdf:li>
        </rdf:Alt>
      </crs:Name>
      <crs:ToneCurvePV2012>
        <rdf:Seq>
          <rdf:li>0, 12</rdf:li>
          <rdf:li>64, 58</rdf:li>
          <rdf:li>192, 204</rdf:li>
          <rdf:li>255, 248</rdf:li>
        </rdf:Seq>
      </crs:ToneCurvePV2012>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>`;

    const parsed = parseXmpText(sampleXmp);
    expect(parsed.name).toBe('法式胶片暖调 LR');
    expect(parsed.colorPatch.wbPreset).toBe('custom');
    // 6400K relative to 5500K => (6400-5500)/45 = +20
    expect(parsed.colorPatch.temp).toBe(20);
    expect(parsed.colorPatch.tint).toBe(12);
    expect(parsed.colorPatch.exposure).toBe(0.65);
    expect(parsed.colorPatch.contrast).toBe(18);
    expect(parsed.colorPatch.highlights).toBe(-35);
    expect(parsed.colorPatch.shadows).toBe(42);
    expect(parsed.colorPatch.whites).toBe(15);
    expect(parsed.colorPatch.blacks).toBe(-12);
    expect(parsed.colorPatch.clarity).toBe(10);
    expect(parsed.colorPatch.dehaze).toBe(8);
    expect(parsed.colorPatch.vibrance).toBe(22);
    expect(parsed.colorPatch.saturation).toBe(-6);
    expect(parsed.colorPatch.grain).toBe(25);
    expect(parsed.colorPatch.vignette).toBe(-18);

    // HSL checks
    expect(parsed.colorPatch.hsl?.orange).toEqual({ h: -4, s: -10, l: 14 });
    expect(parsed.colorPatch.hsl?.blue).toEqual({ h: -15, s: 20, l: -8 });

    // Color Grading checks
    expect(parsed.colorPatch.colorGrading?.shadows).toEqual({ hue: 210, sat: 18, lum: 0 });
    expect(parsed.colorPatch.colorGrading?.highlights).toEqual({ hue: 42, sat: 24, lum: 0 });
    expect(parsed.colorPatch.colorGrading?.balance).toBe(-15);

    // Curve normalization 0..255 -> 0..1
    const curveRgb = parsed.colorPatch.curve?.rgb;
    expect(curveRgb).toBeDefined();
    expect(curveRgb!.length).toBe(4);
    expect(curveRgb![0].x).toBe(0);
    expect(curveRgb![0].y).toBeCloseTo(12 / 255, 2);
    expect(curveRgb![3].x).toBe(1);
    expect(curveRgb![3].y).toBeCloseTo(248 / 255, 2);

    // Preset conversion & application
    const preset = parseXmpToPreset(sampleXmp, 'french_warm.xmp');
    expect(preset.category).toBe('custom');
    expect(preset.scope).toBe('color');
    const applied = applyPresetToRecipe(createDefaultRecipe(), preset, 100);
    expect(applied.color.exposure).toBe(0.65);
    expect(applied.color.hsl.orange.l).toBe(14);
  });

  it('parses child-element XMP syntax and rejects invalid XML', () => {
    const elemXmp = `<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
      <crs:Exposure2012>-0.40</crs:Exposure2012>
      <crs:IncrementalTemperature>-25</crs:IncrementalTemperature>
      <crs:Contrast2012>30</crs:Contrast2012>
      <crs:ConvertToGrayscale>True</crs:ConvertToGrayscale>
    </rdf:Description>`;

    const preset = parseXmpToPreset(elemXmp, 'mono_cool.xmp');
    expect(preset.name).toBe('mono_cool');
    expect(preset.recipePatch.color?.exposure).toBe(-0.4);
    expect(preset.recipePatch.color?.temp).toBe(-25);
    expect(preset.recipePatch.color?.contrast).toBe(30);
    expect(preset.recipePatch.color?.bw).toBe(true);

    expect(() => parseXmpText('not xml at all')).toThrow();
    expect(() => parseXmpText('<empty></empty>')).toThrow();
  });
});

describe('Preset Engine: Interpolation, Scope Isolation, Custom Presets & Share Codes', () => {
  it('interpolates linearly at 0%, 50%, and 100% intensity across color, portrait, curves, and LUT', () => {
    const preset = BUILTIN_PRESETS.find((p) => p.id === 'all_french_vintage')!;
    expect(preset).toBeDefined();
    const base = createDefaultRecipe();

    const r0 = applyPresetToRecipe(base, preset, 0, 'all');
    const r50 = applyPresetToRecipe(base, preset, 50, 'all');
    const r100 = applyPresetToRecipe(base, preset, 100, 'all');

    // 0% matches base values
    expect(r0.color.temp).toBe(0);
    expect(r0.color.exposure).toBe(0);
    expect(r0.color.grain).toBe(0);
    expect(r0.portrait.global.skin.neutralGray).toBe(0);
    expect(r0.portrait.global.makeup.lipstick).toBe(0);
    expect(r0.preset.intensity).toBe(0);

    // 100% matches full preset target
    expect(r100.color.temp).toBe(18);
    expect(r100.color.exposure).toBe(-0.1);
    expect(r100.color.grain).toBe(28);
    expect(r100.color.lutIntensity).toBe(72);
    expect(r100.portrait.global.skin.neutralGray).toBe(62);
    expect(r100.portrait.global.makeup.lipstick).toBe(58);
    expect(r100.color.colorGrading.shadows.hue).toBe(28);
    expect(r100.color.colorGrading.shadows.sat).toBe(22);

    // 50% sits exactly at the midpoint (and preserves color wheel hue angle!)
    expect(r50.color.temp).toBe(9);
    expect(r50.color.exposure).toBe(-0.05);
    expect(r50.color.grain).toBe(14);
    expect(r50.color.lutIntensity).toBe(36);
    expect(r50.portrait.global.skin.neutralGray).toBe(31);
    expect(r50.portrait.global.makeup.lipstick).toBe(29);
    expect(r50.color.colorGrading.shadows.hue).toBe(28);
    expect(r50.color.colorGrading.shadows.sat).toBe(11);

    // Curve point at x=0 (target y=0.04) should be 0.02 at 50%
    expect(r50.color.curve.rgb[0].y).toBeCloseTo(0.02, 2);
  });

  it('strictly isolates scopes and preserves geometry, localMasks, faceOverrides, and manual strokes', () => {
    const allInOne = BUILTIN_PRESETS.find((p) => p.id === 'all_wedding_couture')!;
    const current = createDefaultRecipe();
    // User's precious existing edits
    current.color.temp = -30;
    current.color.exposure = -0.5;
    current.portrait.activeFaceId = 'face_1';
    current.portrait.global.liquify.slimFace = 45;
    current.portrait.global.skin.neutralGray = 80;
    current.portrait.faceOverrides = { face_1: { liquify: { bigEyes: 33 } } };
    current.bodyBg.body.longLegs = 50;
    current.geometry.crop = { x: 0.1, y: 0.1, w: 0.8, h: 0.8 };
    current.geometry.rotation = 4.5;
    current.geometry.flipH = true;
    current.localMasks = [createDefaultLocalMask('skin', '皮肤提亮', 'm1')];
    current.manual.liquifyStrokes = [
      { id: 's1', mode: 'push', points: [{ x: 0.4, y: 0.5 }], radius: 0.08, strength: 60 },
    ];
    current.manual.inpaintResultUrl = '/api/cache/abc/inpaint.png';
    current.manual.eraseMaskDataUrl = 'data:image/png;base64,AAAA';

    const snapshotBefore = JSON.stringify(current);

    // 1. Scope = 'color': MUST update color ONLY; portrait & bodyBg untouched!
    const colorOnly = applyPresetToRecipe(current, allInOne, 100, 'color');
    expect(colorOnly.color.temp).toBe(8);
    expect(colorOnly.color.exposure).toBe(0.14);
    expect(colorOnly.color.temp).toBe(allInOne.recipePatch.color?.temp);
    expect(colorOnly.color.exposure).toBe(allInOne.recipePatch.color?.exposure);
    expect(colorOnly.portrait).toEqual(current.portrait);
    expect(colorOnly.bodyBg).toEqual(current.bodyBg);
    expect(colorOnly.geometry).toEqual(current.geometry);
    expect(colorOnly.localMasks).toEqual(current.localMasks);
    expect(colorOnly.manual).toEqual(current.manual);

    // 2. Scope = 'portrait': MUST update portrait.global ONLY; color, bodyBg & faceOverrides untouched!
    const portraitOnly = applyPresetToRecipe(current, allInOne, 100, 'portrait');
    expect(portraitOnly.color).toEqual(current.color);
    expect(portraitOnly.bodyBg).toEqual(current.bodyBg);
    expect(portraitOnly.portrait.global.skin.whiten).toBe(24);
    expect(portraitOnly.portrait.global.skin.neutralGray).toBe(84);
    expect(portraitOnly.portrait.global.skin.whiten).toBe(
      allInOne.recipePatch.portrait?.global?.skin?.whiten
    );
    expect(portraitOnly.portrait.activeFaceId).toBe('face_1');
    expect(portraitOnly.portrait.faceOverrides).toEqual(current.portrait.faceOverrides);
    expect(portraitOnly.geometry).toEqual(current.geometry);
    expect(portraitOnly.manual).toEqual(current.manual);

    // 3. Original input object was never mutated
    expect(JSON.stringify(current)).toBe(snapshotBefore);
  });

  it('creates custom presets from edited recipes and roundtrips PIXCAKE-V1 share codes losslessly', () => {
    const filmPreset = BUILTIN_PRESETS.find((p) => p.id === 'film_wong_kar_wai') ??
      BUILTIN_PRESETS.find((p) => p.id === 'style_wong_kar_wai')!;
    let edited = applyPresetToRecipe(createDefaultRecipe(), filmPreset, 100);
    edited.portrait.global.blemish.acne = 72;
    edited.portrait.global.skin.neutralGray = 65;
    edited.portrait.global.liquify.slimFace = 22;
    edited.bodyBg.clothing.dewrinkle = 60;
    edited.geometry.rotation = 12; // must NOT be included in custom preset

    const custom = createCustomPresetFromRecipe('我的港风精修', edited, 'all');
    expect(custom.name).toBe('我的港风精修');
    expect(custom.category).toBe('custom');
    expect(custom.isCustom).toBe(true);
    expect(custom.lutStyleId).toBe('wong_kar_wai');
    expect(custom.recipePatch.geometry).toBeUndefined();
    expect(custom.recipePatch.manual).toBeUndefined();
    expect(custom.recipePatch.portrait?.global?.blemish?.acne).toBe(72);
    expect(custom.recipePatch.bodyBg?.clothing?.dewrinkle).toBe(60);

    // Encode to PIXCAKE-V1 share code
    const code = encodePresetShareCode(custom);
    expect(code.startsWith(SHARE_CODE_PREFIX)).toBe(true);
    // Compact because built-in LUT is referenced by lutStyleId instead of embedding base64 PNG
    expect(code.length).toBeLessThan(1200);

    // Decode even when wrapped in chat text
    const decoded = decodePresetShareCode(`分享给你我的修图口令：${code} 快来试试！`);
    expect(decoded.name).toBe('我的港风精修');
    expect(decoded.scope).toBe('all');
    expect(decoded.lutStyleId).toBe('wong_kar_wai');
    expect(decoded.recipePatch.portrait?.global?.blemish?.acne).toBe(72);
    expect(decoded.recipePatch.portrait?.global?.skin?.neutralGray).toBe(65);
    expect(decoded.recipePatch.bodyBg?.clothing?.dewrinkle).toBe(60);

    // Re-applying decoded preset hydrates the 1089x33 3D LUT and produces identical parameters!
    const reapplied = applyPresetToRecipe(createDefaultRecipe(), decoded, 100);
    expect(reapplied.color.lutDataUrl).toBe(getLutStripForStyle('wong_kar_wai'));
    expect(reapplied.color.lutIntensity).toBe(edited.color.lutIntensity);
    expect(reapplied.color.grain).toBe(edited.color.grain);
    expect(reapplied.portrait.global.blemish.acne).toBe(72);
    expect(reapplied.bodyBg.clothing.dewrinkle).toBe(60);

    // Error handling for bad share codes
    expect(() => decodePresetShareCode('')).toThrow();
    expect(() => decodePresetShareCode('INVALID-CODE')).toThrow(/PIXCAKE-V1:/);
    expect(() => decodePresetShareCode('PIXCAKE-V1:!!!not-valid-base64!!!')).toThrow();
  });
});
