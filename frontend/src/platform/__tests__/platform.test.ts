import { IDBFactory } from 'fake-indexeddb';
import { describe, expect, it } from 'vitest';
import { apiUrl, resolveAssetUrl } from '../../api/config';
import { platform } from '..';
import {
  computeExportScale,
  computeProxyLongEdge,
  detectDeviceClass,
  fitLongEdge,
  getExportLimits,
  thumbSize,
} from '../device';
import { IdbPhotoStore, MemoryPhotoStore, type PhotoRecord } from '../storage';
import { WebPlatform } from '../web';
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

  it('preserves full-res 24MP/50MP originals on desktop and caps phones safely at 16.7MP', () => {
    const phoneLimits = getExportLimits('phone', 4096);
    const bigPhone = computeExportScale(6000, 4000, phoneLimits, 0, 6000);
    expect(bigPhone.capped).toBe(true);
    expect(Math.round(6000 * bigPhone.scale) * Math.round(4000 * bigPhone.scale)).toBeLessThanOrEqual(
      phoneLimits.maxPixels + 10_000
    );

    const desktopLimits = getExportLimits('desktop', 16384);
    const full24Mp = computeExportScale(6000, 4000, desktopLimits, 0, 6000);
    expect(full24Mp.capped).toBe(false);
    expect(full24Mp.scale).toBe(1);

    const full50Mp = computeExportScale(8192, 6144, desktopLimits, 0, 8192);
    expect(full50Mp.capped).toBe(false);
    expect(full50Mp.scale).toBe(1);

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

describe('api/config', () => {
  it('keeps API calls and cached masks same-origin with a legacy browser override', () => {
    platform.setSetting('ceivi.apiBase', 'https://studio.example.com');
    try {
      expect(apiUrl('/api/health')).toBe('/api/health');
      expect(resolveAssetUrl('/api/cache/abc/mask.png')).toBe('/api/cache/abc/mask.png');
      expect(resolveAssetUrl('data:image/png;base64,AA')).toBe('data:image/png;base64,AA');
      expect(resolveAssetUrl('blob:http://localhost/123')).toBe('blob:http://localhost/123');
    } finally {
      platform.setSetting('ceivi.apiBase', null);
    }
  });
});

describe('platform/web — persistent file input', () => {
  it('keeps platform-file-input mounted after cancel and routes direct change events', async () => {
    const web = new WebPlatform();
    const directCalls: string[][] = [];
    const unsubscribe = web.onDirectPickedImages((picked) => {
      directCalls.push(picked.map((p) => p.name));
    });

    try {
      const input = document.querySelector('[data-testid="platform-file-input"]') as HTMLInputElement | null;
      expect(input).not.toBeNull();
      expect(document.body.contains(input)).toBe(true);

      // Cancel during pickImages must resolve [] without removing the input from DOM
      const pickPromise = web.pickImages({ multiple: true, source: 'gallery' });
      input!.dispatchEvent(new Event('cancel'));
      expect(await pickPromise).toEqual([]);
      expect(document.body.contains(input)).toBe(true);

      // Direct change event (no pending pickImages) forwards to onDirectPickedImages
      const file = new File([new Uint8Array([0xff, 0xd8, 0xff])], 'real_portrait.jpg', {
        type: 'image/jpeg',
      });
      Object.defineProperty(input!, 'files', {
        configurable: true,
        value: [file],
      });
      input!.dispatchEvent(new Event('change'));
      expect(directCalls).toEqual([['real_portrait.jpg']]);

      // Active pickImages consumes change without double-invoking onDirectPickedImages
      const activePick = web.pickImages({ multiple: false, source: 'gallery' });
      Object.defineProperty(input!, 'files', {
        configurable: true,
        value: [file],
      });
      input!.dispatchEvent(new Event('change'));
      const picked = await activePick;
      expect(picked.map((p) => p.name)).toEqual(['real_portrait.jpg']);
      expect(directCalls).toEqual([['real_portrait.jpg']]);
    } finally {
      unsubscribe();
      document.querySelector('[data-testid="platform-file-input"]')?.remove();
    }
  });

  it('skips navigator.vibrate before user activation to avoid browser intervention warnings', () => {
    const web = new WebPlatform();
    const calls: number[] = [];
    const origVibrate = Object.getOwnPropertyDescriptor(navigator, 'vibrate');
    const origActivation = Object.getOwnPropertyDescriptor(navigator, 'userActivation');

    try {
      Object.defineProperty(navigator, 'vibrate', {
        configurable: true,
        value: (ms: number) => {
          calls.push(ms);
          return true;
        },
      });
      Object.defineProperty(navigator, 'userActivation', {
        configurable: true,
        value: { hasBeenActive: false },
      });
      web.haptic('success');
      expect(calls).toEqual([]);

      Object.defineProperty(navigator, 'userActivation', {
        configurable: true,
        value: { hasBeenActive: true },
      });
      web.haptic('success');
      expect(calls).toEqual([12]);
    } finally {
      if (origVibrate) Object.defineProperty(navigator, 'vibrate', origVibrate);
      else Reflect.deleteProperty(navigator, 'vibrate');
      if (origActivation) Object.defineProperty(navigator, 'userActivation', origActivation);
      else Reflect.deleteProperty(navigator, 'userActivation');
      document.querySelector('[data-testid="platform-file-input"]')?.remove();
    }
  });
});
