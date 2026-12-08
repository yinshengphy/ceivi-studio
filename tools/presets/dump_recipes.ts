/**
 * Evaluation helper (run by run_eval.py through vite-node so the REAL TS preset code is used):
 *
 *   cd frontend && npx vite-node ../tools/presets/dump_recipes.ts <manifest.json> <out.json> [intensity]
 *
 * manifest: [{ name, width, height, rgba: "<path to raw RGBA8 thumbnail>" }]
 * out:      { presets: [...meta], photos: { [name]: { stats, adaptive, colors: { [presetId]: ColorSettings } } } }
 */
import fs from 'node:fs';
import {
  BUILTIN_PRESETS,
  PRESET_CATEGORIES,
  applyPresetToColor,
  computeAdaptiveBase,
  computeImageStats,
} from '../../frontend/src/presets/index';
import { createDefaultColorSettings } from '../../frontend/src/types/recipe';

const [manifestPath, outPath, intensityArg] = process.argv.slice(2);
const intensity = intensityArg ? Number(intensityArg) : 100;
const manifest: Array<{ name: string; width: number; height: number; rgba: string }> = JSON.parse(
  fs.readFileSync(manifestPath, 'utf8'),
);

const photos: Record<string, unknown> = {};
for (const item of manifest) {
  const buf = fs.readFileSync(item.rgba);
  const stats = computeImageStats({
    data: new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength),
    width: item.width,
    height: item.height,
  });
  const adaptive = computeAdaptiveBase(stats);
  const colors: Record<string, unknown> = {};
  const base = createDefaultColorSettings();
  // "adaptive only" pseudo preset for the contact sheet
  colors['__adaptive'] = applyPresetToColor(
    base,
    {
      id: '__adaptive',
      name: 'adaptive',
      subtitle: '',
      category: 'portrait',
      scope: 'color',
      tags: [],
      previewGradient: '',
      color: {},
    },
    intensity,
    stats,
  );
  for (const p of BUILTIN_PRESETS) {
    colors[p.id] = applyPresetToColor(base, p, intensity, stats);
  }
  photos[item.name] = { stats, adaptive, colors };
}

fs.writeFileSync(
  outPath,
  JSON.stringify(
    {
      intensity,
      categories: PRESET_CATEGORIES,
      presets: BUILTIN_PRESETS.map((p) => ({
        id: p.id,
        name: p.name,
        category: p.category,
        lutStyleId: p.lutStyleId ?? null,
      })),
      photos,
    },
    null,
    1,
  ),
);
console.log(`wrote ${outPath} (${manifest.length} photos x ${BUILTIN_PRESETS.length} presets)`);
