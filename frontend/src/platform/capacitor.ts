import type { BackHandler, HapticKind, Platform, SaveResult, ShareResult } from './types';
import { WebPlatform } from './web';

/**
 * Capacitor (Android) adapter skeleton.
 *
 * It talks to native plugins through the global `window.Capacitor.Plugins` registry so the
 * web bundle has zero Capacitor npm dependencies today. Each capability falls back to the
 * web implementation when the corresponding plugin is not installed. When the Android
 * project is created, install: @capacitor/app, @capacitor/haptics, @capacitor/filesystem,
 * @capacitor/share (and optionally @capacitor-community/media for saving into the gallery).
 */

interface PluginListenerHandle {
  remove: () => void | Promise<void>;
}

type AnyPlugin = Record<string, (...args: unknown[]) => unknown> | undefined;

interface CapacitorGlobal {
  isNativePlatform?: () => boolean;
  getPlatform?: () => string;
  Plugins?: Record<string, AnyPlugin>;
}

function getCapacitor(): CapacitorGlobal | null {
  if (typeof window === 'undefined') return null;
  const cap = (window as unknown as { Capacitor?: CapacitorGlobal }).Capacitor;
  return cap ?? null;
}

export function isCapacitorNative(): boolean {
  const cap = getCapacitor();
  return Boolean(cap?.isNativePlatform?.());
}

function plugin(name: string): AnyPlugin {
  return getCapacitor()?.Plugins?.[name];
}

async function blobToBase64(blob: Blob): Promise<string> {
  const buf = new Uint8Array(await blob.arrayBuffer());
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < buf.length; i += chunk) {
    binary += String.fromCharCode(...buf.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export class CapacitorPlatform implements Platform {
  readonly name = 'capacitor' as const;
  private web = new WebPlatform();

  pickImages = this.web.pickImages.bind(this.web);
  onDirectPickedImages = this.web.onDirectPickedImages.bind(this.web);
  getSetting = this.web.getSetting.bind(this.web);
  setSetting = this.web.setSetting.bind(this.web);

  async saveImage(blob: Blob, filename: string): Promise<SaveResult> {
    const media = plugin('Media');
    const fs = plugin('Filesystem');
    try {
      if (fs?.writeFile) {
        const data = await blobToBase64(blob);
        const written = (await fs.writeFile({ path: filename, data, directory: 'CACHE' })) as {
          uri?: string;
        };
        if (media?.savePhoto && written?.uri) {
          await media.savePhoto({ path: written.uri, albumIdentifier: undefined });
          return 'saved';
        }
        await fs.writeFile({ path: `Pictures/${filename}`, data, directory: 'EXTERNAL_STORAGE', recursive: true });
        return 'saved';
      }
    } catch {
      /* fall through to web download */
    }
    return this.web.saveImage(blob, filename);
  }

  canShareFiles(): boolean {
    return Boolean(plugin('Share')?.share) || this.web.canShareFiles();
  }

  async shareImage(blob: Blob, filename: string, title?: string): Promise<ShareResult> {
    const share = plugin('Share');
    const fs = plugin('Filesystem');
    if (share?.share && fs?.writeFile) {
      try {
        const data = await blobToBase64(blob);
        const written = (await fs.writeFile({ path: filename, data, directory: 'CACHE' })) as {
          uri?: string;
        };
        await share.share({ title, files: written?.uri ? [written.uri] : [] });
        return 'shared';
      } catch {
        return 'cancelled';
      }
    }
    return this.web.shareImage(blob, filename, title);
  }

  haptic(kind: HapticKind = 'light'): void {
    const haptics = plugin('Haptics');
    if (!haptics) {
      this.web.haptic(kind);
      return;
    }
    if (kind === 'selection' && haptics.selectionChanged) {
      void haptics.selectionChanged();
    } else if ((kind === 'success' || kind === 'warning') && haptics.notification) {
      void haptics.notification({ type: kind === 'success' ? 'SUCCESS' : 'WARNING' });
    } else if (haptics.impact) {
      void haptics.impact({ style: kind === 'medium' ? 'MEDIUM' : 'LIGHT' });
    }
  }

  onBackButton(handler: BackHandler): () => void {
    const app = plugin('App');
    if (!app?.addListener) {
      return this.web.onBackButton(handler);
    }
    let handle: PluginListenerHandle | null = null;
    const maybe = app.addListener('backButton', () => {
      const consumed = handler();
      if (!consumed) void app.exitApp?.();
    }) as PluginListenerHandle | Promise<PluginListenerHandle>;
    void Promise.resolve(maybe).then((h) => {
      handle = h;
    });
    return () => {
      void handle?.remove();
    };
  }

  setBackInterceptEnabled(enabled: boolean): void {
    // Native back button is delivered via the App plugin; only the web fallback needs guards.
    if (!plugin('App')?.addListener) this.web.setBackInterceptEnabled(enabled);
  }
}
