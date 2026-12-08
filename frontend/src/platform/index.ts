import { CapacitorPlatform, isCapacitorNative } from './capacitor';
import { createPhotoStore, type PhotoStore } from './storage';
import type { Platform } from './types';
import { WebPlatform } from './web';

export * from './types';
export * from './device';
export type { PhotoRecord, PhotoStore, PhotoBlobKind } from './storage';

function createPlatform(): Platform {
  if (isCapacitorNative()) return new CapacitorPlatform();
  return new WebPlatform();
}

/** The single platform adapter instance used by all business code. */
export const platform: Platform = createPlatform();

/** Persistent recent-edits library (IndexedDB, memory fallback). */
export const photoStore: PhotoStore = createPhotoStore();
