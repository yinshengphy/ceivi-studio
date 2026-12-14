import { PRESET_BACKDROPS, SOLID_BG_SWATCHES } from '../features/background/presetBackdrops';
import { HSL_COLORS, type EditRecipe } from '../types/recipe';

export interface RecipeDiffItem {
  category: string;
  label: string;
  from: string;
  to: string;
}

const COLOR_LABELS: Array<{ key: keyof EditRecipe['color']; label: string; decimals?: number }> = [
  { key: 'exposure', label: '曝光', decimals: 2 },
  { key: 'contrast', label: '对比度' },
  { key: 'highlights', label: '高光' },
  { key: 'shadows', label: '阴影' },
  { key: 'whites', label: '白色' },
  { key: 'blacks', label: '黑色' },
  { key: 'temp', label: '色温' },
  { key: 'tint', label: '色调' },
  { key: 'vibrance', label: '自然饱和度' },
  { key: 'saturation', label: '饱和度' },
  { key: 'clarity', label: '清晰度' },
  { key: 'sharpen', label: '锐化' },
  { key: 'vignette', label: '暗角' },
  { key: 'grain', label: '颗粒' },
];

const BEAUTY_LABELS: Array<{
  group: 'skin' | 'blemish' | 'eyesTeeth' | 'liquify';
  key: string;
  label: string;
}> = [
  { group: 'skin', key: 'neutralGray', label: '磨皮' },
  { group: 'skin', key: 'smooth', label: '质感磨皮' },
  { group: 'skin', key: 'whiten', label: '美白' },
  { group: 'blemish', key: 'acne', label: '祛瑕' },
  { group: 'blemish', key: 'darkCircles', label: '黑眼圈' },
  { group: 'blemish', key: 'nasolabial', label: '法令纹' },
  { group: 'eyesTeeth', key: 'eyeBright', label: '亮眼' },
  { group: 'eyesTeeth', key: 'teethWhiten', label: '白牙' },
  { group: 'liquify', key: 'autoSlim', label: '智能脸型' },
  { group: 'liquify', key: 'slimFace', label: '瘦脸' },
  { group: 'liquify', key: 'bigEyes', label: '大眼' },
];

const BODY_LABELS: Array<{ key: keyof EditRecipe['bodyBg']['body']; label: string }> = [
  { key: 'autoShape', label: '智能美体' },
  { key: 'slimArms', label: '瘦臂' },
  { key: 'slimWaist', label: '瘦腰' },
  { key: 'swanNeck', label: '天鹅颈' },
  { key: 'longLegs', label: '长腿' },
];

export function describeBackgroundSource(bg: EditRecipe['bodyBg']['background']): string {
  if (bg.mode === 'original') return '原图背景';
  if (bg.mode === 'solid') {
    const sw = SOLID_BG_SWATCHES.find((s) => s.hex.toLowerCase() === bg.solidColor.toLowerCase());
    return sw ? `纯色 · ${sw.name}` : `纯色 ${bg.solidColor}`;
  }
  if (bg.mode === 'preset') {
    const p = PRESET_BACKDROPS.find((b) => b.id === bg.presetBgId);
    return p ? p.name : '影棚渐变';
  }
  if (bg.mode === 'custom') return '自定义背景';
  return bg.mode;
}

function fmtNum(v: number, decimals = 0): string {
  if (decimals > 0) {
    const s = v.toFixed(decimals);
    return v > 0 ? `+${s}` : s;
  }
  const r = Math.round(v);
  return r > 0 ? `+${r}` : String(r);
}

/**
 * Compute concise, human-readable parameter differences between any two EditRecipe snapshots.
 */
export function diffRecipes(a: EditRecipe, b: EditRecipe): RecipeDiffItem[] {
  const diffs: RecipeDiffItem[] = [];

  // 0. PASS 0 AI Clarity
  if (Boolean(a.bodyBg.enhance?.clarityEnabled) !== Boolean(b.bodyBg.enhance?.clarityEnabled)) {
    diffs.push({
      category: '精修',
      label: 'AI 超清',
      from: a.bodyBg.enhance?.clarityEnabled ? '已开启' : '关闭',
      to: b.bodyBg.enhance?.clarityEnabled ? '已开启' : '关闭',
    });
  }

  // 1. Preset
  if (a.preset.id !== b.preset.id || (b.preset.id && a.preset.intensity !== b.preset.intensity)) {
    const fromP = a.preset.id ? `${a.preset.name || a.preset.id} (${a.preset.intensity}%)` : '无预设';
    const toP = b.preset.id ? `${b.preset.name || b.preset.id} (${b.preset.intensity}%)` : '无预设';
    diffs.push({ category: '精修', label: '风格预设', from: fromP, to: toP });
  }

  // 2. AI color look
  if ((a.color.aiLutDataUrl ?? null) !== (b.color.aiLutDataUrl ?? null)) {
    diffs.push({
      category: '调色',
      label: 'AI 智能调色',
      from: a.color.aiLutDataUrl ? '已启用' : '未启用',
      to: b.color.aiLutDataUrl ? '已启用' : '未启用',
    });
  }

  // 3. Basic color sliders
  for (const item of COLOR_LABELS) {
    const va = Number(a.color[item.key] ?? 0);
    const vb = Number(b.color[item.key] ?? 0);
    if (Math.abs(va - vb) > 1e-3) {
      diffs.push({
        category: '调色',
        label: item.label,
        from: fmtNum(va, item.decimals ?? 0),
        to: fmtNum(vb, item.decimals ?? 0),
      });
    }
  }

  if (Boolean(a.color.bw) !== Boolean(b.color.bw)) {
    diffs.push({ category: '调色', label: '黑白', from: a.color.bw ? '开' : '关', to: b.color.bw ? '开' : '关' });
  }

  // 4. Curve & HSL summary
  if (JSON.stringify(a.color.curve) !== JSON.stringify(b.color.curve)) {
    diffs.push({ category: '专业', label: '色调曲线', from: '变更前', to: '已调整' });
  }
  const hslChanged = HSL_COLORS.some(
    (c) =>
      a.color.hsl[c].h !== b.color.hsl[c].h ||
      a.color.hsl[c].s !== b.color.hsl[c].s ||
      a.color.hsl[c].l !== b.color.hsl[c].l
  );
  if (hslChanged) {
    diffs.push({ category: '专业', label: 'HSL 调色', from: '变更前', to: '已调整' });
  }

  // 5. Beauty
  for (const item of BEAUTY_LABELS) {
    const va = Number((a.portrait.global[item.group] as unknown as Record<string, number>)[item.key] ?? 0);
    const vb = Number((b.portrait.global[item.group] as unknown as Record<string, number>)[item.key] ?? 0);
    if (Math.round(va) !== Math.round(vb)) {
      diffs.push({
        category: '美颜',
        label: item.label,
        from: String(Math.round(va)),
        to: String(Math.round(vb)),
      });
    } else if (
      item.group === 'liquify' &&
      (item.key === 'slimFace' || item.key === 'bigEyes') &&
      (a.portrait.global.liquify.autoSlim > 0 || b.portrait.global.liquify.autoSlim > 0)
    ) {
      const fk = `liquify.${item.key}`;
      const ta = Boolean(a.beautyAuto?.touched?.includes(fk));
      const tb = Boolean(b.beautyAuto?.touched?.includes(fk));
      if (ta !== tb) {
        diffs.push({
          category: '美颜',
          label: item.label,
          from: ta ? String(Math.round(va)) : '智能联动',
          to: tb ? String(Math.round(vb)) : '智能联动',
        });
      }
    }
  }

  // 5b. Body sculpt (BodySculpt-Pro)
  for (const item of BODY_LABELS) {
    const va = Number(a.bodyBg.body[item.key] ?? 0);
    const vb = Number(b.bodyBg.body[item.key] ?? 0);
    if (Math.round(va) !== Math.round(vb)) {
      diffs.push({
        category: '美体',
        label: item.label,
        from: String(Math.round(va)),
        to: String(Math.round(vb)),
      });
    } else if (
      item.key !== 'autoShape' &&
      (a.bodyBg.body.autoShape > 0 || b.bodyBg.body.autoShape > 0)
    ) {
      const ta = Boolean(a.bodyBg.body.autoTouched?.includes(String(item.key)));
      const tb = Boolean(b.bodyBg.body.autoTouched?.includes(String(item.key)));
      if (ta !== tb) {
        diffs.push({
          category: '美体',
          label: item.label,
          from: ta ? String(Math.round(va)) : '智能联动',
          to: tb ? String(Math.round(vb)) : '智能联动',
        });
      }
    }
  }

  // 6. Background & Bokeh & Feather
  const bgA = a.bodyBg.background;
  const bgB = b.bodyBg.background;
  if (
    bgA.mode !== bgB.mode ||
    (bgB.mode === 'solid' && bgA.solidColor !== bgB.solidColor) ||
    (bgB.mode === 'preset' && bgA.presetBgId !== bgB.presetBgId) ||
    (bgB.mode === 'custom' && bgA.customBgUrl !== bgB.customBgUrl)
  ) {
    diffs.push({
      category: '背景',
      label: '换底',
      from: describeBackgroundSource(bgA),
      to: describeBackgroundSource(bgB),
    });
  }
  if (Math.round(bgA.bokehBlur) !== Math.round(bgB.bokehBlur)) {
    diffs.push({
      category: '背景',
      label: '背景虚化',
      from: String(Math.round(bgA.bokehBlur)),
      to: String(Math.round(bgB.bokehBlur)),
    });
  }
  if (Math.round(bgA.edgeFeather ?? 25) !== Math.round(bgB.edgeFeather ?? 25)) {
    diffs.push({
      category: '背景',
      label: '边缘柔化',
      from: String(Math.round(bgA.edgeFeather ?? 25)),
      to: String(Math.round(bgB.edgeFeather ?? 25)),
    });
  }

  // 7. AI Inpaint / Erase
  if (a.manual.inpaintResultUrl !== b.manual.inpaintResultUrl) {
    diffs.push({
      category: '背景',
      label: 'AI 消除',
      from: a.manual.inpaintResultUrl ? '已消除' : '未消除',
      to: b.manual.inpaintResultUrl ? '已消除' : '已清除',
    });
  }

  return diffs;
}

/**
 * Automatically infer a concise, exact Chinese step label for a committed edit transaction.
 */
export function inferRecipeStepLabel(prev: EditRecipe, next: EditRecipe): string {
  const diffs = diffRecipes(prev, next);
  if (diffs.length === 0) return '参数微调';

  const presetDiff = diffs.find((d) => d.label === '风格预设');
  if (presetDiff) {
    if (!next.preset.id) return '无预设';
    const name = next.preset.name || next.preset.id;
    return next.preset.intensity === 100 ? name : `${name} · ${next.preset.intensity}%`;
  }

  const autoAmtA = prev.beautyAuto?.amount ?? 0;
  const autoAmtB = next.beautyAuto?.amount ?? 0;
  if (autoAmtA !== autoAmtB && diffs.every((d) => d.category === '美颜')) {
    return autoAmtB > 0 ? `自然美颜 ${autoAmtB}%` : '无美颜';
  }

  // Neutral-gray + smooth move together under the 磨皮 tool
  if (
    diffs.length === 2 &&
    diffs.every((d) => d.label === '磨皮' || d.label === '质感磨皮')
  ) {
    const main = diffs.find((d) => d.label === '磨皮') ?? diffs[0];
    return `磨皮 ${main.to}`;
  }

  if (diffs.length === 1) {
    const d = diffs[0];
    if (d.label === '换底') return d.to === '原图背景' ? '还原原图背景' : `换底 · ${d.to}`;
    if (d.label === '背景虚化') return Number(d.to) > 0 ? `背景虚化 ${d.to}` : '关闭背景虚化';
    return `${d.label} ${d.to}`;
  }

  const bgReplace = diffs.find((d) => d.label === '换底');
  if (bgReplace && diffs.every((d) => d.category === '背景')) {
    return bgReplace.to === '原图背景' ? '还原原图背景' : `换底 · ${bgReplace.to}`;
  }

  const cats = Array.from(new Set(diffs.map((d) => d.category)));
  if (cats.length === 1) {
    return `${cats[0]} · ${diffs[0].label}等 ${diffs.length} 项`;
  }
  return `${diffs[0].label}等 ${diffs.length} 项调整`;
}

/**
 * Semantic visual equality for EditRecipe used by smart history auto-deduplication.
 * Ignores inactive cosmetic metadata (e.g. `lutIntensity` when `lutId === null`,
 * `preset.intensity` when `preset.id === null`, `solidColor` when `background.mode === 'original'`,
 * or `clarityEnabled: undefined` vs `false`).
 */
export function recipesEqual(a: EditRecipe, b: EditRecipe): boolean {
  if (a === b) return true;
  if (diffRecipes(a, b).length > 0) return false;
  if ((a.color.lutId ?? null) !== (b.color.lutId ?? null)) return false;
  if (a.color.lutId && Math.round(a.color.lutIntensity ?? 0) !== Math.round(b.color.lutIntensity ?? 0)) {
    return false;
  }
  if (
    a.color.aiLutDataUrl &&
    Math.round(a.color.aiLutIntensity ?? 0) !== Math.round(b.color.aiLutIntensity ?? 0)
  ) {
    return false;
  }
  if (Math.round(a.beautyAuto?.amount ?? 0) !== Math.round(b.beautyAuto?.amount ?? 0)) {
    return false;
  }
  if (JSON.stringify(a.beautyAuto?.touched ?? []) !== JSON.stringify(b.beautyAuto?.touched ?? [])) {
    return false;
  }
  if (JSON.stringify(a.bodyBg.body.autoTouched ?? []) !== JSON.stringify(b.bodyBg.body.autoTouched ?? [])) {
    return false;
  }
  if (JSON.stringify(a.geometry) !== JSON.stringify(b.geometry)) {
    return false;
  }
  return true;
}
