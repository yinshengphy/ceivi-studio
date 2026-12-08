import { afterEach, describe, expect, it, vi } from 'vitest';
import { decodeImage, downscaleBlob, ImageDecodeError, importImage } from '../imageProcessing';

describe('lib/imageProcessing — decode, proxy/thumb pipeline & HEIC error handling', () => {
  const origCreateImageBitmap = globalThis.createImageBitmap;
  const origImage = globalThis.Image;
  const origGetContext = HTMLCanvasElement.prototype.getContext;
  const origToBlob = HTMLCanvasElement.prototype.toBlob;
  const origCreateObjectURL = URL.createObjectURL;
  const origRevokeObjectURL = URL.revokeObjectURL;

  afterEach(() => {
    globalThis.createImageBitmap = origCreateImageBitmap;
    globalThis.Image = origImage;
    HTMLCanvasElement.prototype.getContext = origGetContext;
    HTMLCanvasElement.prototype.toBlob = origToBlob;
    URL.createObjectURL = origCreateObjectURL;
    URL.revokeObjectURL = origRevokeObjectURL;
  });

  it('throws ImageDecodeError gracefully when both createImageBitmap and <img> fail (e.g. HEIC)', async () => {
    URL.createObjectURL = vi.fn().mockReturnValue('blob:mock-heic');
    URL.revokeObjectURL = vi.fn();
    globalThis.createImageBitmap = vi.fn().mockRejectedValue(new Error('Unsupported HEIC'));
    class FailingImg {
      decoding = '';
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      set src(_v: string) {
        setTimeout(() => this.onerror?.(), 0);
      }
    }
    globalThis.Image = FailingImg as unknown as typeof Image;

    const fakeHeic = new Blob([new Uint8Array([0, 0, 0, 24])], { type: 'image/heic' });
    await expect(decodeImage(fakeHeic)).rejects.toBeInstanceOf(ImageDecodeError);
  });

  it('imports a large image into device-capped proxy and 256px thumbnail blobs', async () => {
    const closeSpy = vi.fn();
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 4000,
      height: 3000,
      close: closeSpy,
    });

    HTMLCanvasElement.prototype.getContext = vi.fn().mockReturnValue({
      imageSmoothingEnabled: true,
      imageSmoothingQuality: 'high',
      drawImage: vi.fn(),
    }) as unknown as typeof HTMLCanvasElement.prototype.getContext;

    HTMLCanvasElement.prototype.toBlob = function (
      this: HTMLCanvasElement,
      cb: BlobCallback,
      type?: string
    ) {
      cb(new Blob([new Uint8Array(32)], { type: type ?? 'image/jpeg' }));
    };

    const raw = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    const res = await importImage(raw, 2048);

    expect(res.width).toBe(4000);
    expect(res.height).toBe(3000);
    expect(res.proxy.width).toBe(2048);
    expect(res.proxy.height).toBe(1536);
    expect(res.thumb.height).toBe(256);
    expect(res.thumb.width).toBe(341);
    expect(res.original).toBe(raw);
    expect(closeSpy).toHaveBeenCalledTimes(1);

    const scaled = await downscaleBlob(raw, 1024);
    expect(scaled.type).toBe('image/jpeg');
  });
});
