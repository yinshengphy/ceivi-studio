/**
 * Registry of the shipped 33³ LUT strips (1089x33 PNG, x = b*33 + r, y = g).
 *
 * The PNGs are generated offline by `tools/presets/build_luts.py` (HaldCLUT film
 * emulation + OKLab synthetic looks, all with skin-tone protection) and imported
 * through Vite so they are bundled as hashed static assets (relative-path safe).
 */

import natural from './luts/natural.png';
import cream from './luts/cream.png';
import coolwhite from './luts/coolwhite.png';
import jfresh from './luts/jfresh.png';
import kmag from './luts/kmag.png';
import portra400 from './luts/portra400.png';
import fuji400h from './luts/fuji400h.png';
import classicchrome from './luts/classicchrome.png';
import cinestill800t from './luts/cinestill800t.png';
import hkwarm from './luts/hkwarm.png';
import sunsetgold from './luts/sunsetgold.png';
import darkforest from './luts/darkforest.png';
import bluehour from './luts/bluehour.png';
import bwsoft from './luts/bwsoft.png';
import bwcontrast from './luts/bwcontrast.png';
import bwsilver from './luts/bwsilver.png';

export const LUT_STRIP_URLS = {
  natural,
  cream,
  coolwhite,
  jfresh,
  kmag,
  portra400,
  fuji400h,
  classicchrome,
  cinestill800t,
  hkwarm,
  sunsetgold,
  darkforest,
  bluehour,
  bwsoft,
  bwcontrast,
  bwsilver,
} as const;

export type LutStyleId = keyof typeof LUT_STRIP_URLS;

export const LUT_STYLE_IDS = Object.keys(LUT_STRIP_URLS) as LutStyleId[];

/** Colour LUTs (everything except the monochrome toning LUTs) — all skin-protected. */
export const COLOR_LUT_STYLE_IDS: LutStyleId[] = LUT_STYLE_IDS.filter((id) => !id.startsWith('bw'));

export function isLutStyleId(id: unknown): id is LutStyleId {
  return typeof id === 'string' && Object.prototype.hasOwnProperty.call(LUT_STRIP_URLS, id);
}

/** Bundled asset URL of the strip for a style id, or `null` for unknown ids. */
export function getLutStripForStyle(styleId: string | null | undefined): string | null {
  return isLutStyleId(styleId) ? LUT_STRIP_URLS[styleId] : null;
}
