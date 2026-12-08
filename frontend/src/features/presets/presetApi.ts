import * as presetsModule from '../../presets';
import type { ColorSettings, EditRecipe, PresetItem, PresetScope } from '../../types/recipe';

/**
 * Thin adapter over the presets module contract (CONTRACT §4). The presets workflow is
 * rebuilding `frontend/src/presets/` in parallel; everything is accessed through the
 * barrel so this file keeps compiling while their exports land.
 */

export interface ImageStatsLike {
  [key: string]: unknown;
}

export interface PresetCategoryOption {
  id: string;
  label: string;
}

type ApplyFn = (
  recipe: EditRecipe,
  preset: PresetItem,
  intensity?: number,
  scope?: PresetScope,
  stats?: ImageStatsLike
) => EditRecipe;

const mod = presetsModule as unknown as Record<string, unknown>;

export const BUILTIN_PRESETS: PresetItem[] = (mod.BUILTIN_PRESETS as PresetItem[]) ?? [];

/** Mobile category order from the contract; labels come from the presets module when present. */
const CONTRACT_CATEGORIES: PresetCategoryOption[] = [
  { id: 'portrait', label: '人像' },
  { id: 'film', label: '胶片' },
  { id: 'mood', label: '氛围' },
  { id: 'bw', label: '黑白' },
];

export function getPresetCategories(): PresetCategoryOption[] {
  const metas = (mod.PRESET_CATEGORIES as Array<{ id: string; label: string; shortLabel?: string }>) ?? [];
  const usable = metas.filter((m) => m.id !== 'all' && m.id !== 'custom');
  const hasContract = usable.some((m) => CONTRACT_CATEGORIES.some((c) => c.id === m.id));
  if (hasContract) {
    return CONTRACT_CATEGORIES.map((c) => {
      const meta = usable.find((m) => m.id === c.id);
      return { id: c.id, label: meta?.shortLabel ?? meta?.label ?? c.label };
    }).filter((c) => BUILTIN_PRESETS.some((p) => p.category === c.id));
  }
  // TODO(presets-agent): legacy categories until the new taxonomy lands.
  return usable
    .filter((m) => BUILTIN_PRESETS.some((p) => p.category === m.id))
    .map((m) => ({ id: m.id, label: m.shortLabel ?? m.label }));
}

export function presetsForCategory(categoryId: string): PresetItem[] {
  return BUILTIN_PRESETS.filter((p) => p.category === categoryId);
}

export function findPreset(id: string | null | undefined): PresetItem | undefined {
  if (!id) return undefined;
  return BUILTIN_PRESETS.find((p) => p.id === id);
}

export function applyPreset(
  recipe: EditRecipe,
  preset: PresetItem,
  intensity: number,
  stats?: ImageStatsLike | null
): EditRecipe {
  const fn = mod.applyPresetToRecipe as ApplyFn;
  return fn(recipe, preset, intensity, 'color', stats ?? undefined);
}

/**
 * TODO(presets-agent): `computeImageStats` lives in presets/imageStats.ts per contract.
 * Until it is exported from the barrel we return null and presets run non-adaptive.
 */
export function computeImageStats(imageData: ImageData): ImageStatsLike | null {
  const fn = mod.computeImageStats as ((d: ImageData) => ImageStatsLike) | undefined;
  if (typeof fn !== 'function') return null;
  try {
    return fn(imageData);
  } catch (err) {
    console.warn('[presets] computeImageStats failed', err);
    return null;
  }
}

/** TODO(presets-agent): returns null until `computeAdaptiveBase` is exported. */
export function computeAdaptiveBase(stats: ImageStatsLike | null): Partial<ColorSettings> | null {
  const fn = mod.computeAdaptiveBase as ((s: ImageStatsLike) => Partial<ColorSettings>) | undefined;
  if (!stats || typeof fn !== 'function') return null;
  try {
    return fn(stats);
  } catch {
    return null;
  }
}

export function getLutStripForStyle(styleId: string): string | null {
  const fn = mod.getLutStripForStyle as ((id: string) => string | null) | undefined;
  return typeof fn === 'function' ? fn(styleId) : null;
}

export function resolvePresetColorOffsets(
  preset: PresetItem,
  stats?: ImageStatsLike | null
): Record<string, number> {
  const fn = mod.resolvePresetOffsets as
    | ((p: PresetItem, s?: ImageStatsLike | null) => Record<string, number>)
    | undefined;
  return typeof fn === 'function' ? fn(preset, stats ?? undefined) : {};
}

export function resolvePresetBeauty(preset: PresetItem): Record<string, number> {
  const fn = mod.resolvePresetBeautyOffsets as ((p: PresetItem) => Record<string, number>) | undefined;
  return typeof fn === 'function' ? fn(preset) : {};
}
