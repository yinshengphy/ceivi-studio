import { CeiviEngine } from '../../engine/CeiviEngine';
import { createDefaultRecipe, type EditRecipe, type PresetItem } from '../../types/recipe';
import { composeRenderRecipe } from './compose';
import type { ImageStatsLike } from './presetApi';

/**
 * Offscreen 128px WebGL2 thumbnail renderer for live preset previews.
 * Uses a SINGLE reusable tiny CeiviEngine (<1MB VRAM) and lazily caches rendered
 * JPEG data URLs keyed by photo + orientation + preset id.
 */

export const ORIGINAL_THUMB_KEY = '__original__';
const THUMB_MAX_EDGE = 128;
const MAX_CACHE_ENTRIES = 160;

export interface ThumbOrientation {
  quarterTurns?: number;
  flipH?: boolean;
  flipV?: boolean;
}

export class PresetThumbnailRenderer {
  private canvas: HTMLCanvasElement | null = null;
  private engine: CeiviEngine | null = null;
  private loadedPhotoKey: string | null = null;
  private cache = new Map<string, string>();
  private queueToken = 0;
  private failed = false;

  private ensureEngine(): CeiviEngine | null {
    if (this.failed) return null;
    if (this.engine && !this.engine.isContextLost()) return this.engine;
    try {
      this.canvas = document.createElement('canvas');
      this.engine = new CeiviEngine(this.canvas, { maxPreviewEdge: THUMB_MAX_EDGE });
      this.loadedPhotoKey = null;
      return this.engine;
    } catch (err) {
      console.warn('[PresetThumbnailRenderer] Offscreen WebGL2 unavailable, falling back', err);
      this.failed = true;
      return null;
    }
  }

  private orientKey(o: ThumbOrientation): string {
    return `${o.quarterTurns ?? 0}:${o.flipH ? 1 : 0}:${o.flipV ? 1 : 0}`;
  }

  public cacheKey(photoId: string, orient: ThumbOrientation, presetId: string): string {
    return `${photoId}|${this.orientKey(orient)}|${presetId}`;
  }

  public getCached(photoId: string, orient: ThumbOrientation, presetId: string): string | undefined {
    return this.cache.get(this.cacheKey(photoId, orient, presetId));
  }

  private putCache(key: string, dataUrl: string): void {
    if (this.cache.size >= MAX_CACHE_ENTRIES) {
      const oldest = this.cache.keys().next().value;
      if (oldest) this.cache.delete(oldest);
    }
    this.cache.set(key, dataUrl);
  }

  /**
   * Lazily render `presets` (plus the Original thumbnail) for `photoId`, invoking
   * `onThumb(presetId, dataUrl)` as each one finishes. Calling again cancels any prior batch.
   */
  public async renderBatch(params: {
    photoId: string;
    sourceUrl: string;
    orient: ThumbOrientation;
    stats: ImageStatsLike | null;
    presets: PresetItem[];
    onThumb: (id: string, dataUrl: string) => void;
  }): Promise<void> {
    const token = ++this.queueToken;
    const { photoId, sourceUrl, orient, stats, presets, onThumb } = params;

    // Emit any already-cached thumbnails immediately
    const origKey = this.cacheKey(photoId, orient, ORIGINAL_THUMB_KEY);
    const cachedOrig = this.cache.get(origKey);
    if (cachedOrig) onThumb(ORIGINAL_THUMB_KEY, cachedOrig);

    const pendingPresets: PresetItem[] = [];
    for (const p of presets) {
      const hit = this.cache.get(this.cacheKey(photoId, orient, p.id));
      if (hit) onThumb(p.id, hit);
      else pendingPresets.push(p);
    }
    if (cachedOrig && pendingPresets.length === 0) return;

    const engine = this.ensureEngine();
    if (!engine || !this.canvas) {
      if (!cachedOrig) onThumb(ORIGINAL_THUMB_KEY, sourceUrl);
      return;
    }

    const loadKey = `${photoId}|${sourceUrl}`;
    if (this.loadedPhotoKey !== loadKey) {
      try {
        await engine.loadImage(sourceUrl, { maxEdge: THUMB_MAX_EDGE });
        this.loadedPhotoKey = loadKey;
      } catch {
        return;
      }
    }
    if (token !== this.queueToken) return;

    const makeBaseRecipe = (): EditRecipe => {
      const r = createDefaultRecipe();
      r.geometry.quarterTurns = orient.quarterTurns ?? 0;
      r.geometry.flipH = Boolean(orient.flipH);
      r.geometry.flipV = Boolean(orient.flipV);
      return r;
    };

    const yieldFrame = () =>
      new Promise<void>((resolve) => {
        window.setTimeout(resolve, 0);
      });

    // 1. Render original thumbnail if needed
    if (!cachedOrig) {
      engine.renderNow(makeBaseRecipe(), { bypassEdits: true, ignoreCrop: true });
      const dataUrl = this.canvas.toDataURL('image/jpeg', 0.8);
      this.putCache(origKey, dataUrl);
      if (token === this.queueToken) onThumb(ORIGINAL_THUMB_KEY, dataUrl);
      await yieldFrame();
    }

    // 2. Render each preset thumbnail lazily
    for (const preset of pendingPresets) {
      if (token !== this.queueToken) return;
      const base = makeBaseRecipe();
      base.preset = { id: preset.id, name: preset.name, intensity: 100, scope: 'color' };
      const composed = composeRenderRecipe(base, stats);
      engine.setRecipe(composed, { bypassEdits: false, showMaskOverlay: false, ignoreCrop: true });
      await engine.waitForPendingAssets();
      if (token !== this.queueToken) return;
      engine.renderNow(composed, { bypassEdits: false, showMaskOverlay: false, ignoreCrop: true });
      const dataUrl = this.canvas.toDataURL('image/jpeg', 0.78);
      const key = this.cacheKey(photoId, orient, preset.id);
      this.putCache(key, dataUrl);
      if (token === this.queueToken) onThumb(preset.id, dataUrl);
      await yieldFrame();
    }
  }

  public cancel(): void {
    this.queueToken++;
  }

  public clearPhoto(photoId: string): void {
    const prefix = `${photoId}|`;
    for (const key of Array.from(this.cache.keys())) {
      if (key.startsWith(prefix)) this.cache.delete(key);
    }
    if (this.loadedPhotoKey?.startsWith(prefix)) {
      this.loadedPhotoKey = null;
    }
  }

  public dispose(): void {
    this.queueToken++;
    this.engine?.dispose(true);
    this.engine = null;
    if (this.canvas) {
      this.canvas.width = 0;
      this.canvas.height = 0;
      this.canvas = null;
    }
    this.loadedPhotoKey = null;
    this.cache.clear();
  }
}

export const sharedPresetThumbRenderer = new PresetThumbnailRenderer();
