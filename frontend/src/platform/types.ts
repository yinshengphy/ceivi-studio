/**
 * Platform adapter contract. Business code must only touch platform capabilities
 * (file picking, saving, sharing, haptics, hardware back, persistence, safe area)
 * through this interface so the app can be wrapped by Capacitor for Android later.
 */

export interface PickedImage {
  blob: Blob;
  name: string;
}

export interface PickImagesOptions {
  multiple?: boolean;
  /** 'camera' asks the OS to open the camera directly where supported. */
  source?: 'gallery' | 'camera';
}

export type SaveResult = 'saved' | 'downloaded';
export type ShareResult = 'shared' | 'cancelled' | 'unsupported';
export type HapticKind = 'light' | 'medium' | 'selection' | 'success' | 'warning';

/**
 * Back handler. Return `true` when the app consumed the back action (closed a sheet,
 * exited a tool, navigated home) and `false` to let the platform exit/leave the app.
 */
export type BackHandler = () => boolean;

export interface Platform {
  readonly name: 'web' | 'capacitor';
  pickImages(options?: PickImagesOptions): Promise<PickedImage[]>;
  /**
   * Optional hook for web platforms that keep a persistent hidden `<input type="file">`
   * mounted (safe for iOS Safari / Android WebView). Receives files if the input changes
   * outside an active `pickImages()` promise (e.g. direct automation or browser cancel race).
   */
  onDirectPickedImages?(handler: (images: PickedImage[]) => void): () => void;
  saveImage(blob: Blob, filename: string): Promise<SaveResult>;
  shareImage(blob: Blob, filename: string, title?: string): Promise<ShareResult>;
  canShareFiles(): boolean;
  haptic(kind?: HapticKind): void;
  /** Register the single app-level back handler. Returns an unsubscribe function. */
  onBackButton(handler: BackHandler): () => void;
  /**
   * Tell the platform whether the app is away from its root screen. The web adapter
   * keeps a history guard entry only while enabled; native adapters may ignore it.
   */
  setBackInterceptEnabled(enabled: boolean): void;
  /** Persist small string settings (API base URL etc.). */
  getSetting(key: string): string | null;
  setSetting(key: string, value: string | null): void;
}
