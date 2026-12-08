import { platform } from '../platform';

// Browser deployments use the site's API. Native packages can embed a build-time origin.
const nativeApiBase = (import.meta.env.VITE_API_BASE ?? '').trim().replace(/\/+$/, '');

export function apiUrl(path: string): string {
  const base = platform.name === 'capacitor' ? nativeApiBase : '';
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
