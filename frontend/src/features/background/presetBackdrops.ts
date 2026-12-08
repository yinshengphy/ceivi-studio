/**
 * Curated built-in procedural studio backdrops rendered cleanly onto an offscreen canvas
 * and cached as JPEG data URLs. Works 100% offline & inside Capacitor WebView with zero
 * broken external URLs.
 */

export interface PresetBackdropItem {
  id: string;
  name: string;
  previewCss: string;
  render: (ctx: CanvasRenderingContext2D, w: number, h: number) => void;
}

export const SOLID_BG_SWATCHES: Array<{ name: string; hex: string }> = [
  { name: '纯净白', hex: '#F7F8FA' },
  { name: '证件蓝', hex: '#438EDB' },
  { name: '证件红', hex: '#D93B3F' },
  { name: '奶油灰', hex: '#DFD8CE' },
  { name: '影棚灰', hex: '#7C828E' },
  { name: '森系绿', hex: '#738E80' },
  { name: '樱花粉', hex: '#EFCAD1' },
  { name: '深邃黑', hex: '#16181D' },
];

export const PRESET_BACKDROPS: PresetBackdropItem[] = [
  {
    id: 'studio-gray',
    name: '影棚渐变',
    previewCss: 'radial-gradient(circle at 50% 38%, #6c727f 0%, #3a3e47 58%, #1d2026 100%)',
    render(ctx, w, h) {
      const g = ctx.createRadialGradient(w * 0.5, h * 0.36, w * 0.05, w * 0.5, h * 0.45, Math.max(w, h) * 0.78);
      g.addColorStop(0, '#727885');
      g.addColorStop(0.55, '#3b3f48');
      g.addColorStop(1, '#1a1d23');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    },
  },
  {
    id: 'warm-cream',
    name: '奶油柔光',
    previewCss: 'radial-gradient(circle at 42% 30%, #f5ece0 0%, #e1cfba 55%, #b9a189 100%)',
    render(ctx, w, h) {
      const g = ctx.createRadialGradient(w * 0.42, h * 0.3, w * 0.06, w * 0.5, h * 0.5, Math.max(w, h) * 0.8);
      g.addColorStop(0, '#f7efe3');
      g.addColorStop(0.55, '#e2d0bc');
      g.addColorStop(1, '#b69d85');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    },
  },
  {
    id: 'blue-mist',
    name: '清冷蓝调',
    previewCss: 'linear-gradient(155deg, #27374d 0%, #526d82 50%, #9db2bf 100%)',
    render(ctx, w, h) {
      const g = ctx.createLinearGradient(0, 0, w, h);
      g.addColorStop(0, '#25354a');
      g.addColorStop(0.52, '#516c82');
      g.addColorStop(1, '#9ab0be');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      const glow = ctx.createRadialGradient(w * 0.65, h * 0.25, 10, w * 0.65, h * 0.25, w * 0.6);
      glow.addColorStop(0, 'rgba(215, 232, 245, 0.28)');
      glow.addColorStop(1, 'rgba(215, 232, 245, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
    },
  },
  {
    id: 'sunset-amber',
    name: '落日琥珀',
    previewCss: 'linear-gradient(160deg, #3c2632 0%, #9a4f44 52%, #e6a46c 100%)',
    render(ctx, w, h) {
      const g = ctx.createLinearGradient(0, 0, w * 0.4, h);
      g.addColorStop(0, '#36212e');
      g.addColorStop(0.5, '#994e43');
      g.addColorStop(1, '#e8a86f');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      const sun = ctx.createRadialGradient(w * 0.72, h * 0.32, 10, w * 0.72, h * 0.32, w * 0.55);
      sun.addColorStop(0, 'rgba(255, 224, 178, 0.42)');
      sun.addColorStop(1, 'rgba(255, 224, 178, 0)');
      ctx.fillStyle = sun;
      ctx.fillRect(0, 0, w, h);
    },
  },
  {
    id: 'sage-studio',
    name: '莫兰迪绿',
    previewCss: 'radial-gradient(circle at 50% 35%, #99aea1 0%, #63786d 58%, #35443d 100%)',
    render(ctx, w, h) {
      const g = ctx.createRadialGradient(w * 0.5, h * 0.35, w * 0.05, w * 0.5, h * 0.5, Math.max(w, h) * 0.8);
      g.addColorStop(0, '#9cb1a4');
      g.addColorStop(0.55, '#62786c');
      g.addColorStop(1, '#32403a');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    },
  },
  {
    id: 'sakura-blush',
    name: '温柔粉雾',
    previewCss: 'radial-gradient(circle at 48% 30%, #f8e5ea 0%, #e4bcc6 55%, #b28794 100%)',
    render(ctx, w, h) {
      const g = ctx.createRadialGradient(w * 0.48, h * 0.3, w * 0.04, w * 0.5, h * 0.5, Math.max(w, h) * 0.8);
      g.addColorStop(0, '#f9e7ec');
      g.addColorStop(0.55, '#e2bac4');
      g.addColorStop(1, '#ae8391');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    },
  },
];

const renderedBackdropCache = new Map<string, string>();

export function getPresetBackdropDataUrl(id: string): string | null {
  const cached = renderedBackdropCache.get(id);
  if (cached) return cached;
  const item = PRESET_BACKDROPS.find((b) => b.id === id);
  if (!item) return null;
  const c = document.createElement('canvas');
  c.width = 768;
  c.height = 1024;
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  item.render(ctx, c.width, c.height);
  const url = c.toDataURL('image/jpeg', 0.9);
  c.width = c.height = 0;
  renderedBackdropCache.set(id, url);
  return url;
}
