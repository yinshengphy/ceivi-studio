import type {
  EditRecipe,
  ExportFormat,
  ExportOptions,
  PhotoAiAssets,
  PhotoItem,
} from '../types/recipe';
import { PixCakeEngine } from './PixCakeEngine';

export interface ExportPhotoMetadata {
  blob: Blob;
  filename: string;
  width: number;
  height: number;
  mimeType: string;
}

const FORMAT_MIME: Record<ExportFormat, string> = {
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
};

const FORMAT_EXT: Record<ExportFormat, string> = {
  jpeg: 'jpg',
  png: 'png',
  webp: 'webp',
};

/**
 * Generate a clean commercial output filename for an exported photo.
 */
export function buildExportFilename(photoName: string, format: ExportFormat): string {
  const base = (photoName || 'pixcake_export')
    .replace(/\.[^/.]+$/, '')
    .replace(/[\\/:*?"<>|]+/g, '_')
    .trim();
  return `${base || 'pixcake_export'}_pixcake.${FORMAT_EXT[format] ?? 'jpg'}`;
}

function drawWatermark(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  options: ExportOptions
): void {
  const text = (options.watermarkText || '').trim();
  if (!options.watermarkEnabled || !text) return;

  const opacity = Math.max(0.05, Math.min(1, (options.watermarkOpacity ?? 45) / 100));
  const position = options.watermarkPosition ?? 'bottom-right';
  const shortEdge = Math.min(width, height);
  const fontSize = Math.max(14, Math.round(shortEdge * 0.032));
  const padX = Math.max(18, Math.round(width * 0.032));
  const padY = Math.max(16, Math.round(height * 0.028));

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", sans-serif`;
  ctx.fillStyle = '#FFFFFF';
  ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
  ctx.shadowBlur = Math.max(4, Math.round(fontSize * 0.25));
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = Math.max(1, Math.round(fontSize * 0.06));

  if (position === 'center') {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, width * 0.5, height * 0.5);
  } else if (position === 'bottom-left') {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(text, padX, height - padY);
  } else {
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(text, width - padX, height - padY);
  }
  ctx.restore();
}

function canvasToBlob(
  canvas: HTMLCanvasElement,
  mimeType: string,
  quality: number
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Failed to encode exported canvas as ${mimeType}`));
      },
      mimeType,
      mimeType === 'image/png' ? undefined : quality
    );
  });
}

/**
 * High-resolution WYSIWYG offline exporter:
 * Creates an isolated offscreen WebGL2 PixCakeEngine, runs the exact same 5-pass shader
 * pipeline at target resolution (original or `options.maxEdge`), applies optional typography
 * watermark, encodes to JPG/PNG/WebP Blob, and releases all GPU resources immediately.
 */
export async function exportPhotoWithMetadata(
  photo: Pick<PhotoItem, 'originalUrl' | 'name'>,
  recipe: EditRecipe,
  aiAssets: PhotoAiAssets | null,
  options: ExportOptions
): Promise<ExportPhotoMetadata> {
  const glCanvas = document.createElement('canvas');

  // If cropped and maxEdge is set, load source at slightly higher edge so cropped area retains full resolution
  const crop = recipe.geometry.crop;
  const cropScale = crop ? Math.max(0.15, Math.min(crop.w, crop.h)) : 1;
  const loadMaxEdge =
    options.maxEdge && options.maxEdge > 0
      ? Math.min(4096, Math.round(options.maxEdge / cropScale))
      : 4096;

  const engine = new PixCakeEngine(glCanvas, { maxPreviewEdge: loadMaxEdge });
  try {
    await engine.loadImage(photo.originalUrl, { maxEdge: loadMaxEdge });
    if (aiAssets) {
      await engine.setAiAssets(aiAssets);
    }
    engine.setRecipe(recipe, {
      bypassEdits: false,
      showMaskOverlay: false,
      ignoreCrop: false,
    });
    await engine.waitForPendingAssets();
    engine.renderNow();

    // Compute final export dimensions honoring options.maxEdge
    const srcW = Math.max(1, glCanvas.width);
    const srcH = Math.max(1, glCanvas.height);
    let outW = srcW;
    let outH = srcH;
    if (options.maxEdge && options.maxEdge > 0) {
      const longEdge = Math.max(srcW, srcH);
      if (longEdge > options.maxEdge) {
        const ratio = options.maxEdge / longEdge;
        outW = Math.max(1, Math.round(srcW * ratio));
        outH = Math.max(1, Math.round(srcH * ratio));
      }
    }

    const outCanvas = document.createElement('canvas');
    outCanvas.width = outW;
    outCanvas.height = outH;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) {
      throw new Error('Failed to create 2D export canvas context');
    }

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(glCanvas, 0, 0, outW, outH);

    // Optional text watermark
    drawWatermark(ctx, outW, outH, options);

    const mimeType = FORMAT_MIME[options.format] ?? 'image/jpeg';
    const quality = Math.max(0.5, Math.min(1, (options.quality ?? 92) / 100));
    const blob = await canvasToBlob(outCanvas, mimeType, quality);

    return {
      blob,
      filename: buildExportFilename(photo.name, options.format),
      width: outW,
      height: outH,
      mimeType,
    };
  } finally {
    engine.dispose(true);
  }
}

/**
 * Primary WYSIWYG photo exporter returning an encoded JPG/PNG/WebP Blob.
 */
export async function exportPhotoBlob(
  photo: Pick<PhotoItem, 'originalUrl' | 'name'>,
  recipe: EditRecipe,
  aiAssets: PhotoAiAssets | null,
  options: ExportOptions
): Promise<Blob> {
  const res = await exportPhotoWithMetadata(photo, recipe, aiAssets, options);
  return res.blob;
}

/**
 * Trigger a browser file download for any exported Blob.
 */
export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, 1500);
}
