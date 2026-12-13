import type {
  BackHandler,
  HapticKind,
  PickedImage,
  PickImagesOptions,
  Platform,
  SaveResult,
  ShareResult,
} from './types';

const GUARD_KEY = '__ceiviBackGuard';

function isGuardState(state: unknown): boolean {
  return Boolean(state && typeof state === 'object' && (state as Record<string, unknown>)[GUARD_KEY]);
}

/**
 * Browser implementation. Hardware/browser back is intercepted with a single
 * "guard" history entry: while the app is away from its root screen a guard entry
 * sits on top of the history stack; `popstate` consumes it, the app handles back,
 * and the guard is re-armed if the app is still not at its root.
 */
export class WebPlatform implements Platform {
  readonly name = 'web' as const;

  private backHandler: BackHandler | null = null;
  private interceptEnabled = false;
  private skipNextPop = false;
  private popListener: ((e: PopStateEvent) => void) | null = null;
  private fileInput: HTMLInputElement | null = null;
  private pendingPickResolve: ((files: PickedImage[]) => void) | null = null;
  private directPickHandler: ((files: PickedImage[]) => void) | null = null;

  private ensureFileInput(): HTMLInputElement | null {
    if (typeof document === 'undefined' || !document.body) return null;
    if (this.fileInput && document.body.contains(this.fileInput)) {
      return this.fileInput;
    }
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'image/*';
    input.multiple = true;
    input.setAttribute('data-testid', 'platform-file-input');
    input.setAttribute('aria-hidden', 'true');
    input.tabIndex = -1;
    input.style.position = 'fixed';
    input.style.left = '-9999px';
    input.style.top = '0';
    input.style.width = '1px';
    input.style.height = '1px';
    input.style.opacity = '0';
    input.addEventListener('change', () => {
      const list = Array.from(input.files ?? []);
      const picked: PickedImage[] = list.map((f) => ({ blob: f, name: f.name || 'photo.jpg' }));
      input.value = '';
      if (this.pendingPickResolve) {
        const resolve = this.pendingPickResolve;
        this.pendingPickResolve = null;
        resolve(picked);
      } else if (picked.length > 0 && this.directPickHandler) {
        this.directPickHandler(picked);
      }
    });
    input.addEventListener('cancel', () => {
      if (this.pendingPickResolve) {
        const resolve = this.pendingPickResolve;
        this.pendingPickResolve = null;
        resolve([]);
      }
    });
    document.body.appendChild(input);
    this.fileInput = input;
    return input;
  }

  onDirectPickedImages(handler: (images: PickedImage[]) => void): () => void {
    this.directPickHandler = handler;
    this.ensureFileInput();
    return () => {
      if (this.directPickHandler === handler) {
        this.directPickHandler = null;
      }
    };
  }

  pickImages(options: PickImagesOptions = {}): Promise<PickedImage[]> {
    return new Promise((resolve) => {
      const input = this.ensureFileInput();
      if (!input) {
        resolve([]);
        return;
      }
      if (this.pendingPickResolve) {
        const prev = this.pendingPickResolve;
        this.pendingPickResolve = null;
        prev([]);
      }
      input.accept = 'image/*';
      input.multiple = Boolean(options.multiple);
      if (options.source === 'camera') {
        input.setAttribute('capture', 'environment');
      } else {
        input.removeAttribute('capture');
      }
      input.value = '';
      this.pendingPickResolve = resolve;
      input.click();
    });
  }

  async saveImage(blob: Blob, filename: string): Promise<SaveResult> {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.rel = 'noopener';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    window.setTimeout(() => {
      a.remove();
      URL.revokeObjectURL(url);
    }, 2000);
    return 'downloaded';
  }

  canShareFiles(): boolean {
    if (typeof navigator === 'undefined' || typeof navigator.share !== 'function') return false;
    if (typeof navigator.canShare !== 'function') return false;
    try {
      const probe = new File([new Uint8Array([0])], 'probe.jpg', { type: 'image/jpeg' });
      return navigator.canShare({ files: [probe] });
    } catch {
      return false;
    }
  }

  async shareImage(blob: Blob, filename: string, title?: string): Promise<ShareResult> {
    if (!this.canShareFiles()) return 'unsupported';
    const file = new File([blob], filename, { type: blob.type || 'image/jpeg' });
    try {
      await navigator.share({ files: [file], title });
      return 'shared';
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return 'cancelled';
      return 'unsupported';
    }
  }

  haptic(kind: HapticKind = 'light'): void {
    if (typeof navigator === 'undefined' || typeof navigator.vibrate !== 'function') return;
    const activation = (navigator as Navigator & { userActivation?: { hasBeenActive?: boolean } })
      .userActivation;
    if (activation && !activation.hasBeenActive) return;
    const ms = kind === 'medium' || kind === 'warning' ? 18 : kind === 'success' ? 12 : 8;
    try {
      navigator.vibrate(ms);
    } catch {
      /* ignore: vibration blocked without user activation */
    }
  }

  onBackButton(handler: BackHandler): () => void {
    this.backHandler = handler;
    if (!this.popListener) {
      this.popListener = () => {
        if (this.skipNextPop) {
          this.skipNextPop = false;
          return;
        }
        const h = this.backHandler;
        const consumed = h ? h() : false;
        // The guard entry was consumed by this pop; re-arm while still away from root.
        if (consumed && this.interceptEnabled) {
          this.pushGuard();
        }
      };
      window.addEventListener('popstate', this.popListener);
    }
    return () => {
      if (this.backHandler === handler) this.backHandler = null;
    };
  }

  /**
   * Called by the app whenever it moves between its root screen (home, no sheets) and
   * any deeper state. Keeps exactly one guard history entry while away from root.
   */
  setBackInterceptEnabled(enabled: boolean): void {
    this.interceptEnabled = enabled;
    if (typeof window === 'undefined') return;
    const onGuard = isGuardState(window.history.state);
    if (enabled && !onGuard) {
      this.pushGuard();
    } else if (!enabled && onGuard) {
      // Silently drop the guard so the next system back leaves the app.
      this.skipNextPop = true;
      window.history.back();
    }
  }

  private pushGuard(): void {
    try {
      window.history.pushState({ [GUARD_KEY]: true }, '', window.location.href);
    } catch {
      /* ignore: some embedded webviews restrict history */
    }
  }

  getSetting(key: string): string | null {
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  setSetting(key: string, value: string | null): void {
    try {
      if (value === null) window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, value);
    } catch {
      /* ignore quota / private mode */
    }
  }
}
