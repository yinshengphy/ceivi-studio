/**
 * Pure-TS + Canvas2D PNG DataURL encoder for 3D LUT Strips (1089×33).
 *
 * Coordinate convention (aligned across presets-parsers / webgl-engine / ai-server):
 *   - Dimensions: width = 1089 (33 * 33), height = 33
 *   - Top-left origin: x = bIndex * 33 + rIndex, y = gIndex (y = 0 => G = 0)
 *   - Output pixels: sRGB 8-bit (R, G, B)
 *
 * Uses native Canvas2D in real browsers for compact zlib-compressed PNG (~25-40KB, ~2-5ms),
 * and falls back seamlessly to an RFC-1950 / PNG spec-compliant pure-TS encoder in
 * headless / jsdom / Worker environments where Canvas2D is unavailable.
 */

import {
  LUT_3D_SIZE,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
} from '../types/recipe';

export const LUT_SIZE = LUT_3D_SIZE;
export { LUT_3D_SIZE, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT };

// Precomputed CRC32 lookup table (IEEE 802.3 polynomial)
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(bytes: Uint8Array, offset: number, length: number): number {
  let c = 0xffffffff;
  const end = offset + length;
  for (let i = offset; i < end; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let s1 = 1;
  let s2 = 0;
  const MOD = 65521;
  const NMAX = 5552;
  let i = 0;
  const len = bytes.length;
  while (i < len) {
    const end = i + NMAX < len ? i + NMAX : len;
    for (; i < end; i++) {
      s1 += bytes[i];
      s2 += s1;
    }
    s1 %= MOD;
    s2 %= MOD;
  }
  return ((s2 << 16) | s1) >>> 0;
}

function writeUint32BE(buf: Uint8Array, pos: number, val: number): void {
  buf[pos] = (val >>> 24) & 0xff;
  buf[pos + 1] = (val >>> 16) & 0xff;
  buf[pos + 2] = (val >>> 8) & 0xff;
  buf[pos + 3] = val & 0xff;
}

const BASE64_CHARS =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_CODES = new Uint8Array(64);
for (let i = 0; i < 64; i++) {
  BASE64_CODES[i] = BASE64_CHARS.charCodeAt(i);
}

export function uint8ArrayToBase64(bytes: Uint8Array): string {
  const len = bytes.length;
  if (len === 0) return '';
  const outLen = Math.ceil(len / 3) * 4;
  const out = new Uint8Array(outLen);
  let i = 0;
  let o = 0;
  const limit = len - 2;
  for (; i < limit; i += 3) {
    const triplet = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out[o++] = BASE64_CODES[(triplet >>> 18) & 63];
    out[o++] = BASE64_CODES[(triplet >>> 12) & 63];
    out[o++] = BASE64_CODES[(triplet >>> 6) & 63];
    out[o++] = BASE64_CODES[triplet & 63];
  }
  const rem = len - i;
  if (rem === 1) {
    const b0 = bytes[i];
    out[o++] = BASE64_CODES[(b0 >>> 2) & 63];
    out[o++] = BASE64_CODES[(b0 << 4) & 63];
    out[o++] = 61; // '='
    out[o++] = 61; // '='
  } else if (rem === 2) {
    const b0 = bytes[i];
    const b1 = bytes[i + 1];
    out[o++] = BASE64_CODES[(b0 >>> 2) & 63];
    out[o++] = BASE64_CODES[((b0 << 4) | (b1 >>> 4)) & 63];
    out[o++] = BASE64_CODES[(b1 << 2) & 63];
    out[o++] = 61; // '='
  }

  const CHUNK = 16384;
  if (outLen <= CHUNK) {
    return String.fromCharCode.apply(null, out as unknown as number[]);
  }
  const parts: string[] = [];
  for (let start = 0; start < outLen; start += CHUNK) {
    const end = start + CHUNK < outLen ? start + CHUNK : outLen;
    parts.push(
      String.fromCharCode.apply(null, out.subarray(start, end) as unknown as number[]),
    );
  }
  return parts.join('');
}

export function base64ToUint8Array(b64: string): Uint8Array {
  const clean = b64.replace(/[^A-Za-z0-9+/=]/g, '');
  let pad = 0;
  if (clean.endsWith('==')) pad = 2;
  else if (clean.endsWith('=')) pad = 1;
  const outLen = (clean.length * 3) / 4 - pad;
  const out = new Uint8Array(outLen);
  let p = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const c0 = BASE64_CHARS.indexOf(clean[i]);
    const c1 = BASE64_CHARS.indexOf(clean[i + 1]);
    const c2 = clean[i + 2] === '=' ? 0 : BASE64_CHARS.indexOf(clean[i + 2]);
    const c3 = clean[i + 3] === '=' ? 0 : BASE64_CHARS.indexOf(clean[i + 3]);
    const triplet = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (p < outLen) out[p++] = (triplet >>> 16) & 0xff;
    if (p < outLen) out[p++] = (triplet >>> 8) & 0xff;
    if (p < outLen) out[p++] = triplet & 0xff;
  }
  return out;
}

/**
 * Pure-TS spec-compliant 24-bit RGB PNG encoder (uncompressed DEFLATE stored blocks).
 * Works identically in Node/jsdom/Workers and any browser.
 */
export function encodeRgbaToPngBytes(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8Array {
  const rowBytes = 1 + width * 3;
  const rawLen = rowBytes * height;
  const raw = new Uint8Array(rawLen);

  for (let y = 0; y < height; y++) {
    const rowOff = y * rowBytes;
    raw[rowOff] = 0; // PNG filter type 0 (None)
    let src = y * width * 4;
    let dst = rowOff + 1;
    for (let x = 0; x < width; x++) {
      raw[dst++] = rgba[src];
      raw[dst++] = rgba[src + 1];
      raw[dst++] = rgba[src + 2];
      src += 4;
    }
  }

  // Build zlib stream using RFC 1951 stored blocks (max 65535 bytes each)
  const MAX_BLOCK = 65535;
  const numBlocks = Math.max(1, Math.ceil(rawLen / MAX_BLOCK));
  const zlibLen = 2 + rawLen + numBlocks * 5 + 4;
  const zlib = new Uint8Array(zlibLen);
  let zp = 0;
  // Zlib header: CMF=0x78 (DEFLATE, 32K), FLG=0x01 (no dict, FCHECK valid: 0x7801 % 31 === 0)
  zlib[zp++] = 0x78;
  zlib[zp++] = 0x01;

  let rp = 0;
  for (let b = 0; b < numBlocks; b++) {
    const remaining = rawLen - rp;
    const blockLen = Math.min(MAX_BLOCK, remaining);
    const isFinal = b === numBlocks - 1 ? 1 : 0;
    const nlen = (~blockLen) & 0xffff;
    zlib[zp++] = isFinal;
    zlib[zp++] = blockLen & 0xff;
    zlib[zp++] = (blockLen >>> 8) & 0xff;
    zlib[zp++] = nlen & 0xff;
    zlib[zp++] = (nlen >>> 8) & 0xff;
    zlib.set(raw.subarray(rp, rp + blockLen), zp);
    zp += blockLen;
    rp += blockLen;
  }

  const adler = adler32(raw);
  writeUint32BE(zlib, zp, adler);

  // Assemble PNG: signature (8) + IHDR (25) + IDAT (12 + zlibLen) + IEND (12)
  const totalLen = 8 + 25 + (12 + zlibLen) + 12;
  const png = new Uint8Array(totalLen);
  let pos = 0;

  // PNG magic signature
  png.set([137, 80, 78, 71, 13, 10, 26, 10], pos);
  pos += 8;

  // IHDR chunk
  writeUint32BE(png, pos, 13);
  pos += 4;
  const ihdrTypeStart = pos;
  png[pos++] = 73; // 'I'
  png[pos++] = 72; // 'H'
  png[pos++] = 68; // 'D'
  png[pos++] = 82; // 'R'
  writeUint32BE(png, pos, width);
  pos += 4;
  writeUint32BE(png, pos, height);
  pos += 4;
  png[pos++] = 8; // bit depth = 8
  png[pos++] = 2; // color type = 2 (Truecolor RGB)
  png[pos++] = 0; // compression = 0
  png[pos++] = 0; // filter = 0
  png[pos++] = 0; // interlace = 0
  writeUint32BE(png, pos, crc32(png, ihdrTypeStart, 17));
  pos += 4;

  // IDAT chunk
  writeUint32BE(png, pos, zlibLen);
  pos += 4;
  const idatTypeStart = pos;
  png[pos++] = 73; // 'I'
  png[pos++] = 68; // 'D'
  png[pos++] = 65; // 'A'
  png[pos++] = 84; // 'T'
  png.set(zlib, pos);
  pos += zlibLen;
  writeUint32BE(png, pos, crc32(png, idatTypeStart, 4 + zlibLen));
  pos += 4;

  // IEND chunk
  writeUint32BE(png, pos, 0);
  pos += 4;
  const iendTypeStart = pos;
  png[pos++] = 73; // 'I'
  png[pos++] = 69; // 'E'
  png[pos++] = 78; // 'N'
  png[pos++] = 68; // 'D'
  writeUint32BE(png, pos, crc32(png, iendTypeStart, 4));

  return png;
}

function isJsdomEnvironment(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.userAgent === 'string' &&
    /jsdom/i.test(navigator.userAgent)
  );
}

/**
 * Encodes an RGBA Uint8ClampedArray into a `data:image/png;base64,...` DataURL.
 * Uses Canvas2D when running in a real browser, otherwise uses the pure-TS PNG encoder.
 */
export function encodeRgbaToPngDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): string {
  if (typeof document !== 'undefined' && !isJsdomEnvironment()) {
    try {
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const imgData = ctx.createImageData(width, height);
        imgData.data.set(rgba);
        ctx.putImageData(imgData, 0, 0);
        const url = canvas.toDataURL('image/png');
        if (url && url.startsWith('data:image/png;base64,')) {
          return url;
        }
      }
    } catch {
      // Fall through to pure-TS encoder
    }
  }
  const pngBytes = encodeRgbaToPngBytes(rgba, width, height);
  return `data:image/png;base64,${uint8ArrayToBase64(pngBytes)}`;
}

/**
 * Utility for inspecting PNG dimensions directly from a DataURL's IHDR header.
 */
export function readPngDimensionsFromDataUrl(
  dataUrl: string,
): { width: number; height: number } | null {
  const prefix = 'data:image/png;base64,';
  if (!dataUrl.startsWith(prefix)) return null;
  // First 32 base64 chars decode to 24 bytes, which covers the 8-byte signature + IHDR width/height (bytes 16..23)
  const headerBytes = base64ToUint8Array(dataUrl.slice(prefix.length, prefix.length + 36));
  if (headerBytes.length < 24) return null;
  if (
    headerBytes[0] !== 137 ||
    headerBytes[1] !== 80 ||
    headerBytes[2] !== 78 ||
    headerBytes[3] !== 71
  ) {
    return null;
  }
  const width =
    ((headerBytes[16] << 24) |
      (headerBytes[17] << 16) |
      (headerBytes[18] << 8) |
      headerBytes[19]) >>>
    0;
  const height =
    ((headerBytes[20] << 24) |
      (headerBytes[21] << 16) |
      (headerBytes[22] << 8) |
      headerBytes[23]) >>>
    0;
  return { width, height };
}
