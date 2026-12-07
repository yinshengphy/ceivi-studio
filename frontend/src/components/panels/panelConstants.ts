import type {
  HslColor,
  LipstickFinish,
  LocalMaskType,
  PortraitMakeupSettings,
  WbPreset,
} from '../../types/recipe';

export const WB_PRESET_OPTIONS: Array<{
  value: WbPreset;
  label: string;
  temp?: number;
  tint?: number;
}> = [
  { value: 'as_shot', label: '原片', temp: 0, tint: 0 },
  { value: 'auto', label: '自动' },
  { value: 'daylight', label: '日光', temp: 6, tint: 0 },
  { value: 'cloudy', label: '阴天', temp: 18, tint: 4 },
  { value: 'shade', label: '阴影', temp: 30, tint: 6 },
  { value: 'tungsten', label: '钨丝灯', temp: -34, tint: -8 },
  { value: 'fluorescent', label: '荧光灯', temp: -12, tint: 18 },
  { value: 'custom', label: '自定义' },
];

export const HSL_COLOR_META: Array<{
  id: HslColor;
  label: string;
  swatch: string;
  hueGradient: string;
}> = [
  {
    id: 'red',
    label: '红',
    swatch: '#EF4444',
    hueGradient: 'linear-gradient(90deg, #EC4899 0%, #EF4444 50%, #F97316 100%)',
  },
  {
    id: 'orange',
    label: '橙',
    swatch: '#F97316',
    hueGradient: 'linear-gradient(90deg, #EF4444 0%, #F97316 50%, #EAB308 100%)',
  },
  {
    id: 'yellow',
    label: '黄',
    swatch: '#EAB308',
    hueGradient: 'linear-gradient(90deg, #F97316 0%, #EAB308 50%, #22C55E 100%)',
  },
  {
    id: 'green',
    label: '绿',
    swatch: '#22C55E',
    hueGradient: 'linear-gradient(90deg, #EAB308 0%, #22C55E 50%, #06B6D4 100%)',
  },
  {
    id: 'aqua',
    label: '青',
    swatch: '#06B6D4',
    hueGradient: 'linear-gradient(90deg, #22C55E 0%, #06B6D4 50%, #3B82F6 100%)',
  },
  {
    id: 'blue',
    label: '蓝',
    swatch: '#3B82F6',
    hueGradient: 'linear-gradient(90deg, #06B6D4 0%, #3B82F6 50%, #8B5CF6 100%)',
  },
  {
    id: 'purple',
    label: '紫',
    swatch: '#8B5CF6',
    hueGradient: 'linear-gradient(90deg, #3B82F6 0%, #8B5CF6 50%, #EC4899 100%)',
  },
  {
    id: 'magenta',
    label: '品红',
    swatch: '#EC4899',
    hueGradient: 'linear-gradient(90deg, #8B5CF6 0%, #EC4899 50%, #EF4444 100%)',
  },
];

export const TEMP_GRADIENT =
  'linear-gradient(90deg, #3B82F6 0%, #7C8798 50%, #F59E0B 100%)';

export const TINT_GRADIENT =
  'linear-gradient(90deg, #22C55E 0%, #7C8798 50%, #EC4899 100%)';

export const SKIN_WARMTH_GRADIENT =
  'linear-gradient(90deg, #60A5FA 0%, #C4A796 50%, #F59E0B 100%)';

export const LIPSTICK_SWATCHES: Array<{ name: string; hex: string }> = [
  { name: '豆沙裸粉', hex: '#C97A7E' },
  { name: '元气蜜桃', hex: '#E07568' },
  { name: '复古正红', hex: '#B82936' },
  { name: '车厘子红', hex: '#8F2438' },
  { name: '焦糖奶茶', hex: '#B86B55' },
  { name: '莓果玫瑰', hex: '#C64873' },
];

export const LIPSTICK_FINISH_OPTIONS: Array<{
  value: LipstickFinish;
  label: string;
}> = [
  { value: 'matte', label: '雾面' },
  { value: 'satin', label: '缎面' },
  { value: 'glossy', label: '水光' },
];

export const BLUSH_SWATCHES: Array<{ name: string; hex: string }> = [
  { name: '初恋蜜桃', hex: '#F09499' },
  { name: '日杂杏橘', hex: '#EC9A7B' },
  { name: '玫瑰微醺', hex: '#D97B8E' },
  { name: '氛围裸棕', hex: '#C58A78' },
];

export interface MakeupQuickPreset {
  id: string;
  label: string;
  swatch: string;
  patch: Partial<PortraitMakeupSettings>;
}

export const MAKEUP_QUICK_PRESETS: MakeupQuickPreset[] = [
  {
    id: 'none',
    label: '无妆',
    swatch: '#4B515E',
    patch: {
      presetId: null,
      lipstick: 0,
      blush: 0,
      contour: 0,
      highlight: 0,
      eyeshadow: 0,
      eyeliner: 0,
      eyebrow: 0,
    },
  },
  {
    id: 'nude',
    label: '素颜裸妆',
    swatch: '#D8A29C',
    patch: {
      presetId: 'nude',
      lipstick: 28,
      lipstickColor: '#C97A7E',
      lipstickFinish: 'satin',
      blush: 18,
      blushColor: '#F09499',
      contour: 16,
      highlight: 14,
      eyeshadow: 12,
      eyeliner: 12,
      eyebrow: 20,
    },
  },
  {
    id: 'peach',
    label: '温柔蜜桃',
    swatch: '#F08C82',
    patch: {
      presetId: 'peach',
      lipstick: 48,
      lipstickColor: '#E07568',
      lipstickFinish: 'satin',
      blush: 36,
      blushColor: '#EC9A7B',
      contour: 22,
      highlight: 24,
      eyeshadow: 28,
      eyeliner: 22,
      eyebrow: 24,
    },
  },
  {
    id: 'glossy_pure',
    label: '纯欲水光',
    swatch: '#DF7490',
    patch: {
      presetId: 'glossy_pure',
      lipstick: 52,
      lipstickColor: '#C64873',
      lipstickFinish: 'glossy',
      blush: 40,
      blushColor: '#F09499',
      contour: 20,
      highlight: 36,
      eyeshadow: 24,
      eyeliner: 20,
      eyebrow: 22,
    },
  },
  {
    id: 'vintage_red',
    label: '复古正红',
    swatch: '#B82936',
    patch: {
      presetId: 'vintage_red',
      lipstick: 72,
      lipstickColor: '#B82936',
      lipstickFinish: 'matte',
      blush: 24,
      blushColor: '#D97B8E',
      contour: 38,
      highlight: 26,
      eyeshadow: 38,
      eyeliner: 44,
      eyebrow: 38,
    },
  },
  {
    id: 'editorial_earth',
    label: '质感大地',
    swatch: '#B86B55',
    patch: {
      presetId: 'editorial_earth',
      lipstick: 46,
      lipstickColor: '#B86B55',
      lipstickFinish: 'matte',
      blush: 22,
      blushColor: '#C58A78',
      contour: 46,
      highlight: 34,
      eyeshadow: 44,
      eyeliner: 32,
      eyebrow: 36,
    },
  },
];

export const SOLID_BG_PRESETS: Array<{ name: string; hex: string }> = [
  { name: '海马体蓝', hex: '#4B89DC' },
  { name: '渐变蓝', hex: '#2E6BB5' },
  { name: '经典红', hex: '#C82829' },
  { name: '纯净白', hex: '#FFFFFF' },
  { name: '高级灰', hex: '#8C9199' },
];

export const SEMANTIC_MASK_BUTTONS: Array<{
  type: LocalMaskType;
  label: string;
}> = [
  { type: 'person', label: '人物' },
  { type: 'skin', label: '皮肤' },
  { type: 'hair', label: '头发' },
  { type: 'clothes', label: '衣物' },
  { type: 'background', label: '背景' },
  { type: 'eyes', label: '眼睛' },
  { type: 'lips', label: '嘴唇' },
];

export const GEOMETRIC_MASK_BUTTONS: Array<{
  type: LocalMaskType;
  label: string;
}> = [
  { type: 'linear', label: '线性渐变' },
  { type: 'radial', label: '径向渐变' },
  { type: 'brush', label: '画笔蒙版' },
];

export const MASK_TYPE_LABELS: Record<LocalMaskType, string> = {
  person: '人物',
  skin: '皮肤',
  hair: '头发',
  clothes: '衣物',
  background: '背景',
  eyes: '眼睛',
  lips: '嘴唇',
  brush: '画笔',
  linear: '线性渐变',
  radial: '径向渐变',
};

export function formatFaceRoleLabel(role: string, index: number): string {
  const roleMap: Record<string, string> = {
    female_adult: '女',
    male_adult: '男',
    child: '儿童',
    elder_female: '长辈女',
    elder_male: '长辈男',
  };
  const suffix = roleMap[role];
  return suffix ? `人物 ${index + 1} · ${suffix}` : `人物 ${index + 1}`;
}
