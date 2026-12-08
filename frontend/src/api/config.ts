import { platform } from '../platform';

/**
 * API base URL resolution. Priority: runtime setting (Settings page, stored via the
 * platform adapter in localStorage) → build-time `VITE_API_BASE` → same origin ('').
 */

const SETTING_KEY = 'ceivi.apiBase';

function normalizeBase(raw: string | null | undefined): string {
  const v = (raw ?? '').trim();
  if (!v) return '';
  return v.replace(/\/+$/, '');
}

export function getBuildApiBase(): string {
  return normalizeBase((import.meta.env.VITE_API_BASE as string | undefined) ?? '');
}

export function getApiBase(): string {
  const stored = platform.getSetting(SETTING_KEY);
  if (stored !== null) return normalizeBase(stored);
  return getBuildApiBase();
}

/** Persist a runtime override. Pass null to clear and fall back to the build default. */
export function setApiBase(value: string | null): void {
  platform.setSetting(SETTING_KEY, value === null ? null : normalizeBase(value));
}

export function apiUrl(path: string): string {
  const base = getApiBase();
  if (/^https?:\/\//i.test(path)) return path;
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

/**
 * Backend responses return cache asset paths like `/api/cache/...`. Resolve them against
 * the configured base so they also work from `capacitor://localhost`.
 */
export function resolveAssetUrl(url: string | null | undefined): string | undefined {
  if (!url) return undefined;
  if (url.startsWith('data:') || url.startsWith('blob:') || /^https?:\/\//i.test(url)) return url;
  if (url.startsWith('//')) return url;
  if (url.startsWith('/')) return apiUrl(url);
  return url;
}
