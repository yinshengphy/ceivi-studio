import { IDBFactory } from 'fake-indexeddb';
import { describe, expect, it } from 'vitest';
import { apiUrl, getApiBase, resolveAssetUrl, setApiBase } from '../../api/config';
import {
  computeExportScale,
  computeProxyLongEdge,
  detectDeviceClass,
  fitLongEdge,
  getExportLimits,
  thumbSize,
} from '../device';
import { IdbPhotoStore, MemoryPhotoStore, type PhotoRecord } from '../storage';
import { createDefaultRecipe } from '../../types/recipe';

function makeRecord(id: string, updatedAt: number): PhotoRecord {
  return {
    id,
    name: `${id}.jpg`,
    width: 4032,
    height: 3024,
    proxyWidth: 2048,
    proxyHeight: 1536,
    mimeType: 'image/jpeg',
    createdAt: updatedAt - 1000,
    updatedAt,
    recipe: createDefaultRecipe(),
  };
}

describe('platform/device — device class, proxy sizing & export limits', () => {
  it('classifies phone, tablet, and desktop accurately', () => {
    expect(detectDeviceClass({ screenWidth: 390, screenHeight: 844, coarsePointer: true })).toBe('phone');
    expect(detectDeviceClass({ screenWidth: 412, screenHeight: 915, coarsePointer: true })).toBe('phone');
    expect(detectDeviceClass({ screenWidth: 820, screenHeight: 1180, coarsePointer: true })).toBe('tablet');
    expect(detectDeviceClass({ screenWidth: 1440, screenHeight: 900, coarsePointer: false })).toBe('desktop');
  });

  it('caps proxy long edge by device class and MAX_TEXTURE_SIZE', () => {
    expect(computeProxyLongEdge('phone', 4096)).toBe(2048);
    expect(computeProxyLongEdge('tablet', 8192)).toBe(3072);
    expect(computeProxyLongEdge('desktop', 8192)).toBe(4096);
    expect(computeProxyLongEdge('desktop', 2048)).toBe(2048);
  });

  it('computes 256px short-edge thumbnails without upscaling', () => {
    expect(thumbSize(4032, 3024)).toEqual({ width: 341, height: 256 });
    expect(thumbSize(120, 160)).toEqual({ width: 120, height: 160 });
    expect(thumbSize(4000, 1000)).toEqual({ width: 512, height: 128 });
  });

  it('caps working export scale for phone 12MP and desktop 16.7MP limits', () => {
    const phoneLimits = getExportLimits('phone', 4096);
    const big = computeExportScale(6000, 4000, phoneLimits, 0, 6000);
    expect(big.capped).toBe(true);
    expect(Math.round(6000 * big.scale) * Math.round(4000 * big.scale)).toBeLessThanOrEqual(
      phoneLimits.maxPixels + 10_000
    );

    const small = computeExportScale(2000, 1500, phoneLimits, 1080, 2000);
    expect(small.capped).toBe(false);
    expect(small.scale).toBeCloseTo(1080 / 2000, 4);
    expect(fitLongEdge(2000, 1000, 1024)).toEqual({ width: 1024, height: 512, scale: 1024 / 2000 });
  });
});

describe('platform/storage — IndexedDB & MemoryPhotoStore', () => {
  it('persists, sorts recent edits, reads blobs, and deletes cleanly in IndexedDB', async () => {
    const store = new IdbPhotoStore(new IDBFactory(), `test-db-${Date.now()}`);
    const r1 = makeRecord('p1', 1000);
    const r2 = makeRecord('p2', 3000);
    const r3 = makeRecord('p3', 2000);
    await store.put(r1);
    await store.put(r2);
    await store.put(r3);

    const list = await store.list();
    expect(list.map((r) => r.id)).toEqual(['p2', 'p3', 'p1']);

    const { Blob: NodeBlob } = await import('node:buffer');
    const blob = new NodeBlob([new Uint8Array([1, 2, 3, 4])], { type: 'image/jpeg' }) as unknown as Blob;
    await store.putBlob('p2', 'thumb', blob);
    const loaded = await store.getBlob('p2', 'thumb');
    expect(loaded).not.toBeNull();
    expect(loaded?.size).toBe(4);

    await store.delete('p2');
    expect(await store.get('p2')).toBeNull();
    expect(await store.getBlob('p2', 'thumb')).toBeNull();
    expect((await store.list()).map((r) => r.id)).toEqual(['p3', 'p1']);
  });

  it('works identically with MemoryPhotoStore fallback', async () => {
    const store = new MemoryPhotoStore();
    await store.put(makeRecord('m1', 500));
    await store.putBlob('m1', 'original', new Blob(['abc']));
    expect((await store.get('m1'))?.id).toBe('m1');
    expect((await store.getBlob('m1', 'original'))?.size).toBe(3);
    await store.delete('m1');
    expect(await store.list()).toEqual([]);
  });
});

describe('api/config — runtime API base & Capacitor asset resolution', () => {
  it('resolves same-origin by default and honors runtime overrides', () => {
    setApiBase(null);
    expect(getApiBase()).toBe('');
    expect(apiUrl('/api/health')).toBe('/api/health');

    setApiBase('https://studio.example.com///');
    expect(getApiBase()).toBe('https://studio.example.com');
    expect(apiUrl('/api/health')).toBe('https://studio.example.com/api/health');
    expect(resolveAssetUrl('/api/cache/abc/mask.png')).toBe('https://studio.example.com/api/cache/abc/mask.png');
    expect(resolveAssetUrl('data:image/png;base64,AA')).toBe('data:image/png;base64,AA');
    expect(resolveAssetUrl('blob:http://localhost/123')).toBe('blob:http://localhost/123');

    setApiBase(null);
  });
});
