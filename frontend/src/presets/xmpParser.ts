/**
 * Adobe Camera Raw / Lightroom `.xmp` Preset Parser
 *
 * Supports both XML attribute form (`crs:Exposure2012="+0.45"`) and
 * child-element form (`<crs:Exposure2012>+0.45</crs:Exposure2012>`), plus
 * `<rdf:Seq><rdf:li>x, y</rdf:li></rdf:Seq>` tone curves.
 *
 * Maps extracted Camera Raw settings cleanly into Ceivi Studio's `ColorSettings` patch
 * and produces a ready-to-apply `PresetItem`.
 */

import type {
  ColorSettings,
  CurvePoint,
  DeepPartial,
  HslColor,
  PresetItem,
  WbPreset,
} from '../types/recipe';

export interface ParsedXmpPreset {
  name: string;
  colorPatch: DeepPartial<ColorSettings>;
  extractedKeys: string[];
  previewGradient: string;
}

const HSL_XMP_MAP: ReadonlyArray<{ key: HslColor; suffix: string }> = [
  { key: 'red', suffix: 'Red' },
  { key: 'orange', suffix: 'Orange' },
  { key: 'yellow', suffix: 'Yellow' },
  { key: 'green', suffix: 'Green' },
  { key: 'aqua', suffix: 'Aqua' },
  { key: 'blue', suffix: 'Blue' },
  { key: 'purple', suffix: 'Purple' },
  { key: 'magenta', suffix: 'Magenta' },
];

const WB_MAP: Record<string, WbPreset> = {
  'as shot': 'as_shot',
  auto: 'auto',
  daylight: 'daylight',
  cloudy: 'cloudy',
  shade: 'shade',
  tungsten: 'tungsten',
  fluorescent: 'fluorescent',
  custom: 'custom',
};

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function decodeXmlEntities(s: string): string {
  return s
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .trim();
}

function stripFileExt(name: string): string {
  return name.replace(/\.[^./\\]+$/, '').trim();
}

/**
 * Extracts all scalar key/value pairs from both XML attributes (e.g. `crs:Exposure2012="+0.5"`)
 * and leaf elements (e.g. `<crs:Exposure2012>+0.5</crs:Exposure2012>`), keyed by local tag name.
 */
function extractScalarTags(xml: string): Map<string, string> {
  const map = new Map<string, string>();

  // 1. Extract attributes on tags (e.g. crs:Exposure2012="+0.45" or Exposure2012="+0.45")
  const attrRe = /(?:^|[\s<])(?:[A-Za-z_][\w.-]*:)?([A-Za-z_][\w.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let m: RegExpExecArray | null;
  while ((m = attrRe.exec(xml)) !== null) {
    const localName = m[1];
    const rawVal = m[2] !== undefined ? m[2] : m[3] ?? '';
    if (!localName.startsWith('xmlns') && localName !== 'version' && localName !== 'encoding') {
      map.set(localName, decodeXmlEntities(rawVal));
    }
  }

  // 2. Extract simple leaf elements (<crs:TagName>value</crs:TagName>)
  const elemRe = /<(?:[A-Za-z_][\w.-]*:)?([A-Za-z_][\w.-]*)(?:\s[^>]*)?>([^<]+)<\/(?:[A-Za-z_][\w.-]*:)?\1>/g;
  while ((m = elemRe.exec(xml)) !== null) {
    const localName = m[1];
    const val = decodeXmlEntities(m[2]);
    if (val) {
      map.set(localName, val);
    }
  }

  return map;
}

/**
 * Extracts the text inside `<crs:Name><rdf:Alt><rdf:li ...>Name</rdf:li></rdf:Alt></crs:Name>`
 * or `<dc:title>...</dc:title>`.
 */
function extractNestedAltText(xml: string, localTagName: string): string | null {
  const blockRe = new RegExp(
    `<(?:[A-Za-z_][\\w.-]*:)?${localTagName}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/(?:[A-Za-z_][\\w.-]*:)?${localTagName}>`,
    'i',
  );
  const blockMatch = blockRe.exec(xml);
  if (!blockMatch) return null;
  const inner = blockMatch[1];
  const liMatch = /<(?:[A-Za-z_][\w.-]*:)?li(?:\s[^>]*)?>([^<]+)<\/(?:[A-Za-z_][\w.-]*:)?li>/i.exec(
    inner,
  );
  if (liMatch) {
    return decodeXmlEntities(liMatch[1]);
  }
  const stripped = inner.replace(/<[^>]+>/g, '').trim();
  return stripped ? decodeXmlEntities(stripped) : null;
}

/**
 * Extracts Lightroom ToneCurve `<rdf:Seq><rdf:li>x, y</rdf:li>...</rdf:Seq>` points
 * and normalizes them to `[0..1]`.
 */
function extractToneCurve(xml: string, localTagName: string): CurvePoint[] | null {
  const blockRe = new RegExp(
    `<(?:[A-Za-z_][\\w.-]*:)?${localTagName}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/(?:[A-Za-z_][\\w.-]*:)?${localTagName}>`,
    'i',
  );
  const blockMatch = blockRe.exec(xml);
  if (!blockMatch) return null;

  const inner = blockMatch[1];
  const liRe = /<(?:[A-Za-z_][\w.-]*:)?li(?:\s[^>]*)?>([^<]+)<\/(?:[A-Za-z_][\w.-]*:)?li>/gi;
  const rawPoints: Array<{ x: number; y: number }> = [];
  let m: RegExpExecArray | null;
  while ((m = liRe.exec(inner)) !== null) {
    const parts = m[1].trim().split(/[,\s]+/);
    if (parts.length >= 2) {
      const x = Number(parts[0]);
      const y = Number(parts[1]);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        rawPoints.push({ x, y });
      }
    }
  }

  if (rawPoints.length < 2) return null;

  // Determine whether curve points are in 0..255 (standard LR XMP) or already 0..1
  const maxVal = rawPoints.reduce((acc, p) => Math.max(acc, p.x, p.y), 0);
  const scale = maxVal > 1.001 ? 255 : 1;

  const normalized: CurvePoint[] = rawPoints
    .map((p) => ({
      x: Math.round(clamp(p.x / scale, 0, 1) * 1000) / 1000,
      y: Math.round(clamp(p.y / scale, 0, 1) * 1000) / 1000,
    }))
    .sort((a, b) => a.x - b.x);

  // Deduplicate identical x coordinates (keeping latest)
  const deduped: CurvePoint[] = [];
  for (const pt of normalized) {
    if (deduped.length > 0 && Math.abs(deduped[deduped.length - 1].x - pt.x) < 1e-4) {
      deduped[deduped.length - 1] = pt;
    } else {
      deduped.push(pt);
    }
  }
  return deduped.length >= 2 ? deduped : null;
}

function getNumber(tags: Map<string, string>, ...keys: string[]): number | undefined {
  for (const k of keys) {
    const raw = tags.get(k);
    if (raw !== undefined && raw !== '') {
      const n = Number(raw);
      if (Number.isFinite(n)) return n;
    }
  }
  return undefined;
}

function inferPreviewGradient(color: DeepPartial<ColorSettings>): string {
  if (color.bw) {
    return 'linear-gradient(135deg, #E5E7EB 0%, #6B7280 52%, #18181B 100%)';
  }
  const temp = color.temp ?? 0;
  const sat = color.saturation ?? 0;
  const exp = color.exposure ?? 0;

  if (temp >= 12) {
    return 'linear-gradient(135deg, #F6D5A8 0%, #C97D4E 52%, #5A3122 100%)';
  }
  if (temp <= -12) {
    return 'linear-gradient(135deg, #C9E2F5 0%, #5B89B5 52%, #1E324A 100%)';
  }
  if (sat <= -20) {
    return 'linear-gradient(135deg, #D9D6D0 0%, #8C8984 52%, #3B3B3D 100%)';
  }
  if (exp >= 0.35) {
    return 'linear-gradient(135deg, #FAF1E6 0%, #DEC2AE 52%, #9B7F6E 100%)';
  }
  return 'linear-gradient(135deg, #F2C994 0%, #9E7358 52%, #2B2E38 100%)';
}

/**
 * Parses an Adobe Camera Raw / Lightroom `.xmp` XML text into a `ColorSettings` patch.
 */
export function parseXmpText(
  xml: string,
  fallbackName = 'Lightroom 预设',
): ParsedXmpPreset {
  if (!xml || typeof xml !== 'string' || !xml.includes('<')) {
    throw new Error('无效的 .xmp 文件内容（缺少有效 XML 结构）');
  }

  const tags = extractScalarTags(xml);
  const colorPatch: DeepPartial<ColorSettings> = {};
  const extractedKeys: string[] = [];

  // Preset Name
  const nestedName =
    extractNestedAltText(xml, 'Name') ||
    extractNestedAltText(xml, 'title') ||
    tags.get('Name') ||
    tags.get('PresetName');
  const name = (nestedName && nestedName.trim()) || stripFileExt(fallbackName) || 'Lightroom 预设';

  // White Balance preset
  const wbRaw = tags.get('WhiteBalance');
  if (wbRaw) {
    const mapped = WB_MAP[wbRaw.toLowerCase()];
    if (mapped) {
      colorPatch.wbPreset = mapped;
      extractedKeys.push('WhiteBalance');
    }
  }

  // Temperature (supports both relative IncrementalTemperature -100..100 and Kelvin e.g. 6500K)
  const incTemp = getNumber(tags, 'IncrementalTemperature');
  const absTemp = getNumber(tags, 'Temperature');
  if (incTemp !== undefined) {
    colorPatch.temp = Math.round(clamp(incTemp, -100, 100));
    extractedKeys.push('IncrementalTemperature');
  } else if (absTemp !== undefined) {
    if (Math.abs(absTemp) <= 200) {
      colorPatch.temp = Math.round(clamp(absTemp, -100, 100));
    } else {
      // Map Kelvin (5500K neutral) to -100..+100
      colorPatch.temp = Math.round(clamp((absTemp - 5500) / 45, -100, 100));
    }
    extractedKeys.push('Temperature');
  }

  // Tint
  const tint = getNumber(tags, 'IncrementalTint', 'Tint');
  if (tint !== undefined) {
    colorPatch.tint = Math.round(clamp(tint, -100, 100));
    extractedKeys.push('Tint');
  }

  // Exposure2012 (-5..+5 -> -3..+3)
  const exposure = getNumber(tags, 'Exposure2012', 'Exposure');
  if (exposure !== undefined) {
    colorPatch.exposure = Math.round(clamp(exposure, -3, 3) * 100) / 100;
    extractedKeys.push('Exposure2012');
  }

  // Basic sliders
  const scalarBindings: Array<{
    xmpKeys: string[];
    field:
      | 'contrast'
      | 'highlights'
      | 'shadows'
      | 'whites'
      | 'blacks'
      | 'clarity'
      | 'dehaze'
      | 'vibrance'
      | 'saturation';
  }> = [
    { xmpKeys: ['Contrast2012', 'Contrast'], field: 'contrast' },
    { xmpKeys: ['Highlights2012', 'Highlights'], field: 'highlights' },
    { xmpKeys: ['Shadows2012', 'Shadows'], field: 'shadows' },
    { xmpKeys: ['Whites2012', 'Whites'], field: 'whites' },
    { xmpKeys: ['Blacks2012', 'Blacks'], field: 'blacks' },
    { xmpKeys: ['Clarity2012', 'Clarity'], field: 'clarity' },
    { xmpKeys: ['Dehaze'], field: 'dehaze' },
    { xmpKeys: ['Vibrance'], field: 'vibrance' },
    { xmpKeys: ['Saturation'], field: 'saturation' },
  ];

  for (const { xmpKeys, field } of scalarBindings) {
    const val = getNumber(tags, ...xmpKeys);
    if (val !== undefined) {
      colorPatch[field] = Math.round(clamp(val, -100, 100));
      extractedKeys.push(xmpKeys[0]);
    }
  }

  // Grayscale / B&W
  const bwRaw = tags.get('ConvertToGrayscale');
  if (bwRaw !== undefined) {
    const isBw = bwRaw.toLowerCase() === 'true' || bwRaw === '1';
    if (isBw) {
      colorPatch.bw = true;
      extractedKeys.push('ConvertToGrayscale');
    }
  }

  // 8-channel HSL
  const hslPatch: NonNullable<DeepPartial<ColorSettings>['hsl']> = {};
  let hasHsl = false;
  for (const { key, suffix } of HSL_XMP_MAP) {
    const h = getNumber(tags, `HueAdjustment${suffix}`);
    const s = getNumber(tags, `SaturationAdjustment${suffix}`);
    const l = getNumber(tags, `LuminanceAdjustment${suffix}`);
    if (h !== undefined || s !== undefined || l !== undefined) {
      hslPatch[key] = {
        h: Math.round(clamp(h ?? 0, -100, 100)),
        s: Math.round(clamp(s ?? 0, -100, 100)),
        l: Math.round(clamp(l ?? 0, -100, 100)),
      };
      hasHsl = true;
      extractedKeys.push(`HSL_${suffix}`);
    }
  }
  if (hasHsl) {
    colorPatch.hsl = hslPatch;
  }

  // Split Toning / Color Grading
  const shHue = getNumber(tags, 'SplitToningShadowHue');
  const shSat = getNumber(tags, 'SplitToningShadowSaturation');
  const shLum = getNumber(tags, 'ColorGradeShadowLum');
  const midHue = getNumber(tags, 'ColorGradeMidtoneHue');
  const midSat = getNumber(tags, 'ColorGradeMidtoneSat');
  const midLum = getNumber(tags, 'ColorGradeMidtoneLum');
  const hiHue = getNumber(tags, 'SplitToningHighlightHue');
  const hiSat = getNumber(tags, 'SplitToningHighlightSaturation');
  const hiLum = getNumber(tags, 'ColorGradeHighlightLum');
  const balance = getNumber(tags, 'SplitToningBalance');

  if (
    shHue !== undefined ||
    shSat !== undefined ||
    shLum !== undefined ||
    midHue !== undefined ||
    midSat !== undefined ||
    midLum !== undefined ||
    hiHue !== undefined ||
    hiSat !== undefined ||
    hiLum !== undefined ||
    balance !== undefined
  ) {
    colorPatch.colorGrading = {};
    if (shHue !== undefined || shSat !== undefined || shLum !== undefined) {
      colorPatch.colorGrading.shadows = {
        hue: Math.round(((shHue ?? 0) % 360 + 360) % 360),
        sat: Math.round(clamp(shSat ?? 0, 0, 100)),
        lum: Math.round(clamp(shLum ?? 0, -100, 100)),
      };
    }
    if (midHue !== undefined || midSat !== undefined || midLum !== undefined) {
      colorPatch.colorGrading.midtones = {
        hue: Math.round(((midHue ?? 0) % 360 + 360) % 360),
        sat: Math.round(clamp(midSat ?? 0, 0, 100)),
        lum: Math.round(clamp(midLum ?? 0, -100, 100)),
      };
    }
    if (hiHue !== undefined || hiSat !== undefined || hiLum !== undefined) {
      colorPatch.colorGrading.highlights = {
        hue: Math.round(((hiHue ?? 0) % 360 + 360) % 360),
        sat: Math.round(clamp(hiSat ?? 0, 0, 100)),
        lum: Math.round(clamp(hiLum ?? 0, -100, 100)),
      };
    }
    if (balance !== undefined) {
      colorPatch.colorGrading.balance = Math.round(clamp(balance, -100, 100));
    }
    extractedKeys.push('ColorGrading');
  }

  // Sharpness (LR 0..150 -> 0..100), Denoise, Grain, Vignette
  const sharpness = getNumber(tags, 'Sharpness');
  if (sharpness !== undefined) {
    colorPatch.sharpen = Math.round(clamp(sharpness / 1.5, 0, 100));
    extractedKeys.push('Sharpness');
  }

  const lumDenoise = getNumber(tags, 'LuminanceSmoothing');
  if (lumDenoise !== undefined) {
    colorPatch.aiDenoise = Math.round(clamp(lumDenoise, 0, 100));
    extractedKeys.push('LuminanceSmoothing');
  }

  const grain = getNumber(tags, 'GrainAmount');
  if (grain !== undefined) {
    colorPatch.grain = Math.round(clamp(grain, 0, 100));
    extractedKeys.push('GrainAmount');
  }

  const vignette = getNumber(tags, 'PostCropVignetteAmount', 'VignetteAmount');
  if (vignette !== undefined) {
    colorPatch.vignette = Math.round(clamp(vignette, -100, 100));
    extractedKeys.push('PostCropVignetteAmount');
  }

  // Tone Curves (RGB + R/G/B)
  const curveRgb = extractToneCurve(xml, 'ToneCurvePV2012') ?? extractToneCurve(xml, 'ToneCurve');
  const curveR = extractToneCurve(xml, 'ToneCurvePV2012Red') ?? extractToneCurve(xml, 'ToneCurveRed');
  const curveG = extractToneCurve(xml, 'ToneCurvePV2012Green') ?? extractToneCurve(xml, 'ToneCurveGreen');
  const curveB = extractToneCurve(xml, 'ToneCurvePV2012Blue') ?? extractToneCurve(xml, 'ToneCurveBlue');

  if (curveRgb || curveR || curveG || curveB) {
    colorPatch.curve = {};
    if (curveRgb) {
      colorPatch.curve.rgb = curveRgb;
      extractedKeys.push('ToneCurvePV2012');
    }
    if (curveR) {
      colorPatch.curve.r = curveR;
      extractedKeys.push('ToneCurvePV2012Red');
    }
    if (curveG) {
      colorPatch.curve.g = curveG;
      extractedKeys.push('ToneCurvePV2012Green');
    }
    if (curveB) {
      colorPatch.curve.b = curveB;
      extractedKeys.push('ToneCurvePV2012Blue');
    }
  }

  if (extractedKeys.length === 0) {
    throw new Error('未在 .xmp 文件中识别到任何 Camera Raw / Lightroom 调色参数');
  }

  return {
    name,
    colorPatch,
    extractedKeys,
    previewGradient: inferPreviewGradient(colorPatch),
  };
}

/**
 * Parses an Adobe `.xmp` XML preset file directly into a `PresetItem`.
 */
export function parseXmpToPreset(
  xml: string,
  fileName = 'lightroom_preset.xmp',
): PresetItem {
  const parsed = parseXmpText(xml, stripFileExt(fileName));
  const id = `custom_xmp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

  return {
    id,
    name: parsed.name,
    subtitle: `Lightroom .xmp 导入 · ${parsed.extractedKeys.length} 项调色参数`,
    category: 'custom',
    scope: 'color',
    tags: ['XMP', 'Lightroom', 'ACR', '导入', parsed.name],
    badge: 'LR XMP',
    previewGradient: parsed.previewGradient,
    isCustom: true,
    createdAt: Date.now(),
    recipePatch: {
      color: parsed.colorPatch,
    },
  };
}
