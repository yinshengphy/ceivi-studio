// ============================================================================
// Ceivi Studio (曦微影像) — Single Source of Truth Types & API Contracts
// Owned exclusively by `architect`. Consumed by all frontend & backend modules.
// ============================================================================

export type DeepPartial<T> = T extends (...args: unknown[]) => unknown
  ? T
  : T extends Array<infer U>
    ? Array<U>
    : T extends object
      ? { [K in keyof T]?: DeepPartial<T[K]> }
      : T;

// ----------------------------------------------------------------------------
// 1. Color & Tone Primitive Types
// ----------------------------------------------------------------------------

export type HslColor =
  | 'red'
  | 'orange'
  | 'yellow'
  | 'green'
  | 'aqua'
  | 'blue'
  | 'purple'
  | 'magenta';

export const HSL_COLORS: readonly HslColor[] = [
  'red',
  'orange',
  'yellow',
  'green',
  'aqua',
  'blue',
  'purple',
  'magenta',
] as const;

export interface HslChannelVal {
  h: number; // -100 ~ 100
  s: number; // -100 ~ 100
  l: number; // -100 ~ 100
}

export interface CurvePoint {
  x: number; // 0 ~ 1
  y: number; // 0 ~ 1
}

export type CurveChannel = 'rgb' | 'r' | 'g' | 'b';

export interface ColorWheelVal {
  hue: number; // 0 ~ 360
  sat: number; // 0 ~ 100
  lum: number; // -100 ~ 100
}

export type WbPreset =
  | 'as_shot'
  | 'auto'
  | 'daylight'
  | 'cloudy'
  | 'shade'
  | 'tungsten'
  | 'fluorescent'
  | 'custom';

// ----------------------------------------------------------------------------
// 2. Local Semantic & Geometric Masks
// ----------------------------------------------------------------------------

export type LocalMaskType =
  | 'person'
  | 'skin'
  | 'hair'
  | 'clothes'
  | 'background'
  | 'eyes'
  | 'lips'
  | 'brush'
  | 'linear'
  | 'radial';

export interface LocalMaskGeometry {
  // Linear gradient endpoints (normalized 0 ~ 1)
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
  // Radial gradient ellipse (normalized 0 ~ 1)
  cx?: number;
  cy?: number;
  rx?: number;
  ry?: number;
  rotation?: number; // degrees
}

export interface LocalMaskAdjustments {
  exposure: number; // -3 ~ 3
  temp: number; // -100 ~ 100
  tint: number; // -100 ~ 100
  contrast: number; // -100 ~ 100
  saturation: number; // -100 ~ 100
  clarity: number; // -100 ~ 100
  highlights: number; // -100 ~ 100
  shadows: number; // -100 ~ 100
}

export interface LocalMaskItem {
  id: string;
  name: string;
  type: LocalMaskType;
  enabled: boolean;
  inverted: boolean;
  feather: number; // 0 ~ 100
  opacity: number; // 0 ~ 100
  geometry?: LocalMaskGeometry;
  brushMaskDataUrl?: string | null;
  adjustments: LocalMaskAdjustments;
}

// ----------------------------------------------------------------------------
// 3. Portrait Retouching Settings (Multi-Face Global + Per-Face Override)
// ----------------------------------------------------------------------------

export interface PortraitBlemishSettings {
  acne: number; // 0 ~ 100 祛斑祛痘
  darkCircles: number; // 0 ~ 100 祛黑眼圈
  nasolabial: number; // 0 ~ 100 祛法令纹
  foreheadLines: number; // 0 ~ 100 祛抬头纹
  crowsFeet: number; // 0 ~ 100 祛鱼尾纹
  neckLines: number; // 0 ~ 100 祛颈纹
  oilShine: number; // 0 ~ 100 祛油光
  doubleChin: number; // 0 ~ 100 祛双下巴
}

export interface PortraitSkinSettings {
  neutralGray: number; // 0 ~ 100 中性灰磨皮 (L2 Soft-Light Delta)
  smooth: number; // 0 ~ 100 质感磨皮
  skin3D: number; // 0 ~ 100 面部立体感
  texturePreserve: number; // 0 ~ 100 皮肤纹理保留
  toneUnify: number; // 0 ~ 100 全身肤色统一
  whiten: number; // 0 ~ 100 皮肤美白
  clarity: number; // 0 ~ 100 肤色透亮
  rosy: number; // 0 ~ 100 肤色红润
  warmth: number; // -100 ~ 100 肤色冷暖
}

export interface PortraitLiquifySettings {
  autoSlim: number; // 0 ~ 100 一键小脸
  slimFace: number; // -100 ~ 100 瘦脸
  narrowFace: number; // -100 ~ 100 窄脸
  smallFace: number; // -100 ~ 100 小脸
  jawline: number; // -100 ~ 100 下颌线
  chinLength: number; // -100 ~ 100 下巴长短
  cheekbone: number; // -100 ~ 100 颧骨
  temple: number; // -100 ~ 100 太阳穴
  forehead: number; // -100 ~ 100 额头
  bigEyes: number; // -100 ~ 100 大眼
  eyeDistance: number; // -100 ~ 100 眼距
  eyeTilt: number; // -100 ~ 100 眼角倾斜
  lowerEyelid: number; // 0 ~ 100 眼睑下至
  slimNose: number; // -100 ~ 100 瘦鼻
  noseWing: number; // -100 ~ 100 鼻翼
  noseTip: number; // -100 ~ 100 鼻头
  smile: number; // -100 ~ 100 微笑嘴角
  mouthWidth: number; // -100 ~ 100 嘴宽
  lipPlump: number; // -100 ~ 100 丰唇
}

export interface PortraitEyesTeethSettings {
  eyeBright: number; // 0 ~ 100 亮眼
  catchlight: number; // 0 ~ 100 眼神光
  removeRedVein: number; // 0 ~ 100 眼白祛红血丝
  teethWhiten: number; // 0 ~ 100 牙齿美白
  teethClean: number; // 0 ~ 100 牙齿洁净
}

export type LipstickFinish = 'matte' | 'satin' | 'glossy';

export interface PortraitMakeupSettings {
  presetId: string | null;
  lipstick: number; // 0 ~ 100
  lipstickColor: string; // Hex e.g. '#C84B55'
  lipstickFinish: LipstickFinish;
  blush: number; // 0 ~ 100
  blushColor: string; // Hex e.g. '#E88B8E'
  contour: number; // 0 ~ 100
  highlight: number; // 0 ~ 100
  eyeshadow: number; // 0 ~ 100
  eyeliner: number; // 0 ~ 100
  eyebrow: number; // 0 ~ 100
}

export interface PortraitHairSettings {
  crownVolume: number; // 0 ~ 100 高颅顶蓬松
  hairlineFill: number; // 0 ~ 100 发际线填充
  glossySmooth: number; // 0 ~ 100 头发柔顺光泽
}

export interface PortraitSettings {
  blemish: PortraitBlemishSettings;
  skin: PortraitSkinSettings;
  liquify: PortraitLiquifySettings;
  eyesTeeth: PortraitEyesTeethSettings;
  makeup: PortraitMakeupSettings;
  hair: PortraitHairSettings;
}

// ----------------------------------------------------------------------------
// 4. Body Reshaping, Clothing, Background & Lighting Settings
// ----------------------------------------------------------------------------

export type BackgroundMode = 'original' | 'solid' | 'preset' | 'custom';
export type BokehStyle = 'circle' | 'soft';

export interface BodySettings {
  autoShape: number; // 0 ~ 100 一键美型
  slimBody: number; // -100 ~ 100 全身瘦身
  longLegs: number; // 0 ~ 100 增高长腿
  slimWaist: number; // 0 ~ 100 瘦腰收腹
  slimArms: number; // 0 ~ 100 瘦手臂
  smallHead: number; // 0 ~ 100 小头
  swanNeck: number; // 0 ~ 100 天鹅颈
  bgProtect: boolean; // AI 液化背景防畸变保护 (default true)
  /** Body sub-tools manually adjusted by the user (overrides 智能美体 auto linkage). */
  autoTouched?: string[];
}

export interface ClothingSettings {
  dewrinkle: number; // 0 ~ 100 服装祛褶皱
  textureProtect: number; // 0 ~ 100 面料/印花纹理保护
}

export interface BackgroundSettings {
  mode: BackgroundMode;
  solidColor: string; // Hex or CSS solid color e.g. '#4B89DC'
  presetBgId: string | null; // Built-in background id from demoManifest
  customBgUrl: string | null; // Custom uploaded or resolved URL
  edgeFeather: number; // 0 ~ 100
  decontaminate: number; // 0 ~ 100 边缘去溢色
  colorMatch: number; // 0 ~ 100 人景环境光融合
  pureBgClean: number; // 0 ~ 100 影棚纯色背景祛脏点/褶皱
  bokehBlur: number; // 0 ~ 100 AI 镜头虚化
  bokehStyle: BokehStyle;
}

export interface RelightSettings {
  intensity: number; // 0 ~ 100 AI 立体补光强度
  angle: number; // -180 ~ 180 光源角度 (deg)
  warmth: number; // -100 ~ 100 光源色温
}

export interface EnhanceSettings {
  denoise: number; // 0 ~ 100 AI 降噪
  detail: number; // 0 ~ 100 AI 画质超清细节
  clarityEnabled?: boolean; // PASS 0 AI 超清画质开关（纳入历史记录与撤销）
}

export interface BodyBgSettings {
  body: BodySettings;
  clothing: ClothingSettings;
  background: BackgroundSettings;
  relight: RelightSettings;
  enhance: EnhanceSettings;
}

// ----------------------------------------------------------------------------
// 5. Manual Brush Strokes & Master Non-Destructive EditRecipe
// ----------------------------------------------------------------------------

export type LiquifyStrokeMode = 'push' | 'bloat' | 'pinch';

export interface LiquifyStroke {
  id: string;
  mode: LiquifyStrokeMode;
  points: Array<{ x: number; y: number }>; // normalized 0 ~ 1
  radius: number; // normalized radius 0.01 ~ 0.35
  strength: number; // 0 ~ 100
}

export interface CropRect {
  x: number; // 0 ~ 1
  y: number; // 0 ~ 1
  w: number; // 0 ~ 1
  h: number; // 0 ~ 1
}

export interface GeometrySettings {
  crop: CropRect | null;
  aspectRatio: string; // 'free' | '1:1' | '3:4' | '4:3' | '2:3' | '16:9' | 'id_1inch' | 'id_2inch'
  rotation: number; // -45 ~ 45 (or full degrees)
  flipH: boolean;
  flipV: boolean;
  distortion: number; // -100 ~ 100 镜头畸变校正
  /**
   * Clockwise 90° turns (0..3). Crop rect, straighten rotation and flip are all
   * expressed in the *display frame* (after quarter turns + flip). Optional for
   * backward compatibility with recipes persisted before the mobile redesign.
   */
  quarterTurns?: number;
}

export interface ColorMatchSettings {
  refId: string | null;
  refName: string | null;
  intensity: number; // 0 ~ 200
  skinProtect: number; // 0 ~ 100
  lutDataUrl: string | null; // 1089x33 PNG URL or DataURL
}

export interface ColorSettings {
  wbPreset: WbPreset;
  temp: number; // -100 ~ 100
  tint: number; // -100 ~ 100
  exposure: number; // -3 ~ 3
  brightness: number; // -100 ~ 100
  contrast: number; // -100 ~ 100
  highlights: number; // -100 ~ 100
  shadows: number; // -100 ~ 100
  whites: number; // -100 ~ 100
  blacks: number; // -100 ~ 100
  clarity: number; // -100 ~ 100
  dehaze: number; // -100 ~ 100
  vibrance: number; // -100 ~ 100
  saturation: number; // -100 ~ 100
  curve: {
    rgb: CurvePoint[];
    r: CurvePoint[];
    g: CurvePoint[];
    b: CurvePoint[];
  };
  hsl: Record<HslColor, HslChannelVal>;
  bw: boolean;
  colorGrading: {
    shadows: ColorWheelVal;
    midtones: ColorWheelVal;
    highlights: ColorWheelVal;
    balance: number; // -100 ~ 100
  };
  sharpen: number; // 0 ~ 100
  aiDenoise: number; // 0 ~ 100
  grain: number; // 0 ~ 100
  vignette: number; // -100 ~ 100
  lutId: string | null;
  lutName: string | null;
  lutDataUrl: string | null; // 1089x33 PNG URL or DataURL
  lutIntensity: number; // 0 ~ 100
  /** Optional 1089x33 residual 3D LUT strip emitted by Stage 1b Ceivi-ColorNet-Pro. */
  aiLutDataUrl?: string | null;
  /** Intensity (0 ~ 100) for aiLutDataUrl; defaults to 100 when aiLutDataUrl is set. */
  aiLutIntensity?: number;
  colorMatch: ColorMatchSettings;
}

export type PresetScope = 'all' | 'color' | 'portrait' | 'bodyBg';

export type PresetCategory = 'portrait' | 'film' | 'mood' | 'bw';

export interface EditRecipe {
  preset: {
    id: string | null;
    name: string | null;
    intensity: number; // 0 ~ 100
    scope: PresetScope;
    /** Exact deltas currently applied into recipe.color / recipe.portrait.global by the active preset. */
    appliedColor?: Partial<Record<PresetNumericColorKey, number>>;
    appliedHsl?: Partial<Record<HslColor, Partial<HslChannelVal>>>;
    appliedBeauty?: PresetBeautyOffsets;
    appliedBw?: boolean;
    /** True when the active preset itself wrote color.aiLutDataUrl (e.g. AI custom recommended preset). */
    appliedAiLut?: boolean;
  };
  geometry: GeometrySettings;
  color: ColorSettings;
  localMasks: LocalMaskItem[];
  portrait: {
    activeFaceId: 'all' | string;
    global: PortraitSettings;
    faceOverrides: Record<string, DeepPartial<PortraitSettings>>;
  };
  bodyBg: BodyBgSettings;
  manual: {
    liquifyStrokes: LiquifyStroke[];
    inpaintMaskDataUrl: string | null;
    inpaintResultUrl: string | null;
    eraseMaskDataUrl: string | null;
  };
  /**
   * Mobile 一键美颜: `amount` (0..100) drives a bundle of portrait fields; any field
   * listed in `touched` was set individually by the user and is no longer driven.
   */
  beautyAuto?: {
    amount: number;
    touched: string[];
  };
  /** Reserved extensible per-photo AI metadata bag (retained for backwards recipe compatibility). */
  ai?: Record<string, unknown>;
}

/**
 * Numeric `ColorSettings` fields a preset may offset. Values are RELATIVE deltas
 * (same units as the slider), added on top of the pre-preset recipe and scaled by intensity.
 */
export type PresetNumericColorKey =
  | 'temp'
  | 'tint'
  | 'exposure'
  | 'brightness'
  | 'contrast'
  | 'highlights'
  | 'shadows'
  | 'whites'
  | 'blacks'
  | 'clarity'
  | 'dehaze'
  | 'vibrance'
  | 'saturation'
  | 'sharpen'
  | 'grain'
  | 'vignette';

/** Portrait beauty fields that a preset can link directly into 美颜 tab sliders (0 ~ 100). */
export type PresetBeautyKey =
  | 'skin.neutralGray'
  | 'skin.smooth'
  | 'skin.whiten'
  | 'blemish.acne'
  | 'blemish.darkCircles'
  | 'blemish.nasolabial'
  | 'eyesTeeth.eyeBright'
  | 'eyesTeeth.teethWhiten'
  | 'liquify.autoSlim'
  | 'liquify.slimFace'
  | 'liquify.bigEyes';

export type PresetBeautyOffsets = Partial<Record<PresetBeautyKey, number>>;

/** Relative color offsets stored by a preset (never absolute values). */
export type PresetColorOffsets = Partial<Record<PresetNumericColorKey, number>> & {
  /** Relative 8-color HSL deltas (-100 ~ 100). */
  hsl?: Partial<Record<HslColor, Partial<HslChannelVal>>>;
  /** Monochrome conversion (enabled whenever preset intensity > 0). */
  bw?: boolean;
};

/**
 * How strongly the image-adaptive base (`computeAdaptiveBase`) is applied for this preset
 * (0 = off, 1 = full). Mood presets lower `wb` so intentional warm/cool casts survive.
 */
export interface PresetAdaptiveWeights {
  exposure: number; // exposure normalisation
  wb: number; // temp / tint neutralisation
  tone: number; // contrast / highlights / shadows / whites / blacks
}

export interface PresetItem {
  id: string;
  name: string;
  /** One-line description (UI subtitle). */
  subtitle: string;
  category: PresetCategory;
  /** `'all'` when preset includes linked color + beauty adjustments, or `'color'` for color-only. */
  scope: PresetScope;
  tags: string[];
  badge?: string;
  /** CSS gradient used as a placeholder swatch until the live thumbnail is rendered. */
  previewGradient: string;
  /** Shipped 33³ LUT strip id (see `presets/luts.ts`). */
  lutStyleId?: string;
  /** Dynamic per-image neural 3D LUT PNG Data URL (1089x33 single, 1089x66 dual FG/BG, or 1089x99 3-zone skin/cloth/bg). */
  aiLutDataUrl?: string | null;
  /** True when `aiLutDataUrl` is a 1089x66 dual FG/BG LUT strip (ColorNet-Pro-Max v2). */
  dualLut?: boolean;
  /** Number of semantic LUT zones encoded in `aiLutDataUrl` (1, 2, or 3). */
  lutZones?: number;
  /** LUT strength (0 ~ 100) at preset intensity 100. */
  lutIntensity?: number;
  /** Relative color offsets (scaled by intensity and synced to 调整 tab sliders). */
  color: PresetColorOffsets;
  /** Curated portrait beauty offsets (scaled by intensity and synced to 美颜 tab sliders). */
  beauty?: PresetBeautyOffsets;
  /** Adaptive-base weights; defaults to full (1/1/1) when omitted. */
  adaptive?: Partial<PresetAdaptiveWeights>;
  /** True when dynamically generated for the current photo by the AI recommender. */
  isDynamicAi?: boolean;
  /** Short Chinese explanation for why this preset fits the current photo. */
  recommendReason?: string;
}

// ----------------------------------------------------------------------------
// 6. 3D LUT Strip Shared Specification & Backend API Contracts
// ----------------------------------------------------------------------------

/**
 * Unified 3D LUT Strip layout agreed across `ai-server`, `webgl-engine`, and `presets-parsers`:
 * - Cube dimension: 33 x 33 x 33
 * - Strip image dimensions: width = 1089 (33 * 33), height = 33
 * - Pixel coordinate for (rIdx, gIdx, bIdx) in [0..32]:
 *     x = bIdx * 33 + rIdx
 *     y = gIdx
 */
export const LUT_3D_SIZE = 33;
export const LUT_STRIP_WIDTH = 1089; // 33 * 33
export const LUT_STRIP_HEIGHT = 33;

export const API_ENDPOINTS = {
  HEALTH: '/api/health',
  FREE_STATUS: '/api/free/status',
  FREE_SESSION: '/api/free/session',
  ANALYZE_PORTRAIT: '/api/analyze/portrait',
  ANALYZE_PORTRAIT_JOBS: '/api/analyze/portrait/jobs',
  JOBS: '/api/jobs',
  MATTING: '/api/matting',
  INPAINT: '/api/inpaint',
  ERASE_DETECT: '/api/erase/detect',
  ENHANCE_CLARITY: '/api/enhance-clarity',
  AUTO_COLOR: '/api/auto-color',
  RECOMMEND_PRESETS: '/api/recommend-presets',
} as const;

export type FaceRole =
  | 'female_adult'
  | 'male_adult'
  | 'child'
  | 'elder_female'
  | 'elder_male';

export interface DetectedFace {
  id: string;
  label: string;
  role: FaceRole;
  bbox: [number, number, number, number]; // [x, y, w, h] normalized 0 ~ 1
  landmarks: Array<[number, number]>; // 468 or 478 normalized [x, y]
  keyPoints: Record<string, [number, number]>; // named anchors e.g. leftEye, rightEye, noseTip, chin, ...
  thumbnailDataUrl?: string;
}

export interface BodyPose {
  landmarks: Array<[number, number, number]>; // 33 normalized [x, y, visibility]
  bbox?: [number, number, number, number];
  score?: number;
  engine?: string;
  wholebodyCount?: number;
}

export interface SculptFlowFaceItem {
  faceId: string;
  cropBox: [number, number, number, number]; // [x0, y0, w, h] normalized in full image UV
  gridSize: number;
  maxShifts: [number, number, number]; // [slimFace, cheekbone, bigEyes]
  flowsI8B64: string; // [6, gridSize, gridSize] signed int8 (-127..127, 0 == strict 0.0)
  childProb: number;
  elderProb: number;
  isChild: boolean;
  femaleProb: number;
  faceShape: string;
  yawAbs: number;
  autoWeights: {
    slimFace: number;
    cheekbone: number;
    bigEyes: number;
  };
}

export interface SculptFlowBodyItem {
  gridSize: number;
  maxShifts: [number, number, number]; // [slimArms, slimWaist, swanNeck]
  flowsI8B64: string; // [6, gridSize, gridSize] signed int8
  legParams: {
    yPelvis: number;
    yKnee: number;
    yAnkle: number;
    yGround: number;
    autoLongLegs: number;
  };
  visibility: {
    arms: number;
    waist: number;
    neck: number;
    legs: number;
  };
  autoWeights: {
    slimArms: number;
    slimWaist: number;
    swanNeck: number;
    longLegs: number;
  };
  /** True when the primary subject is a child or elder (auto body sculpting strictly gated to 0). */
  subjectProtected?: boolean;
}

export interface SculptFlowAssets {
  faces: SculptFlowFaceItem[];
  body: SculptFlowBodyItem | null;
  bgRevealMaskUrl?: string | null;
}

export type EraseCandidateCategory =
  | 'protagonist'
  | 'companion'
  | 'passerby'
  | 'protected_prop'
  | 'clutter';

export interface EraseClutterCandidate {
  id: string;
  classId: number;
  label: string;
  zhLabel: string;
  category: EraseCandidateCategory;
  confidence: number;
  bbox: [number, number, number, number]; // [x, y, w, h] normalized 0 ~ 1
  areaRatio: number;
  protected: boolean;
  recommendedRemove: boolean;
  polygon: Array<[number, number]>; // normalized 0 ~ 1
  maskDataUrl: string;
}

export interface EraseDetectResponse {
  photoHash: string;
  width: number;
  height: number;
  engine: string;
  candidates: EraseClutterCandidate[];
  summary: {
    total: number;
    removable: number;
    protected: number;
    passersby: number;
    clutter: number;
  };
  timingMs: number;
}

export type SemanticMaskKey =
  | 'person'
  | 'skin'
  | 'faceSkin'
  | 'bodySkin'
  | 'hair'
  | 'clothes'
  | 'background'
  | 'eyes'
  | 'lips'
  | 'teeth'
  | 'eyebrows'
  | 'undereye'
  | 'nasolabial'
  | 'forehead'
  | 'neck';

export interface PortraitAnalyzeResponse {
  photoHash: string;
  width: number;
  height: number;
  faces: DetectedFace[];
  pose: BodyPose | null;
  poses?: BodyPose[];
  /** Map of SemanticMaskKey -> relative URL (/api/cache/...) or PNG DataURL */
  masks: Record<string, string>;
  deltas: {
    neutralGrayDelta: string;
    blemishDelta: string;
    wrinkleDelta: string;
  };
  cleanBgPlate: string;
  sculptFlow?: SculptFlowAssets | null;
  /** Per-portrait recommended beauty values (at 自然美颜 = 100 scale) derived from neural masks & residuals. */
  recommendedBeauty?: Record<string, number> | null;
  timingMs: number;
}

export interface MattingResponse {
  photoHash: string;
  alphaMatteUrl: string;
  decontaminatedFgUrl: string;
  timingMs: number;
}

export interface InpaintResponse {
  photoHash: string;
  resultUrl: string;
  effectiveMaskUrl?: string;
  engine?: string;
  steps?: number;
  width?: number;
  height?: number;
  timingMs: number;
}

export interface DeltaResponse {
  photoHash: string;
  resultUrl: string;
  timingMs: number;
}

export interface ColorMatchResponse {
  photoHash: string;
  refHash: string;
  lutDataUrl: string;
  suggestedParams: {
    temp: number;
    tint: number;
    exposure: number;
    contrast: number;
    saturation: number;
    vibrance: number;
  };
  timingMs: number;
}

export interface AutoColorResponse {
  photoHash: string;
  temp: number;
  tint: number;
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  vibrance?: number;
  clarity?: number;
  sceneLabel?: string;
  aiLutDataUrl?: string | null;
  dualLut?: boolean;
  lutZones?: number;
  engine?: string;
  style?: number;
  timingMs: number;
}

export interface RecommendedCustomPresetPayload {
  id: string;
  name: string;
  subtitle: string;
  reason?: string;
  badge?: string;
  style: number;
  engine: string;
  dualLut?: boolean;
  lutZones?: number;
  previewGradient: string;
  color: PresetColorOffsets;
  aiLutDataUrl?: string | null;
  lutIntensity?: number;
  beauty?: PresetBeautyOffsets;
}

export interface BuiltinPresetRecommendation {
  id: string;
  score: number;
  reason: string;
}

export interface RecommendPresetsResponse {
  photoHash: string;
  sceneSummary: string;
  sceneTags: string[];
  hasPortrait: boolean;
  engine: string;
  customPresets: RecommendedCustomPresetPayload[];
  builtinRecommendations: BuiltinPresetRecommendation[];
  timingMs: number;
}

export interface PhotoExif {
  camera?: string;
  lens?: string;
  focalLength?: string;
  aperture?: string;
  shutterSpeed?: string;
  iso?: number;
  dateTaken?: string;
  fileFormat?: string;
}

export interface RawDecodeResponse {
  photoHash: string;
  proxyUrl: string;
  width: number;
  height: number;
  exif: PhotoExif;
  timingMs: number;
}

export interface ClarityEnhanceResponse {
  photoHash: string;
  applied: boolean;
  reason: string;
  engine: string;
  scale: number;
  inputWidth: number;
  inputHeight: number;
  outputWidth: number;
  outputHeight: number;
  facesDetected: number;
  facesRestored: number;
  sharpnessBefore: number;
  sharpnessAfter: number;
  faceBlend: number;
  resultUrl: string | null;
  timingMs: number;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  revision?: string;
  authMode?: 'off' | 'account' | 'cloudflare_access' | 'proxy_header' | 'invalid';
  authConfigured?: boolean;
  dbReady?: boolean;
  device?: string;
  cuda_ready?: boolean;
  models?: Record<string, boolean | string>;
  matting_engine?: string;
  face_parsing_engine?: string;
  pose_engine?: string;
  inpaint_engine?: string;
  /** Capability flags (PASS 0 clarity, Pro-Max models, /free trial). */
  features?: {
    clarityEnhance?: boolean;
    proColor?: boolean;
    proParseMatte?: boolean;
    proRetouch?: boolean;
    freeTrial?: boolean;
    [key: string]: boolean | undefined;
  };
  cacheStats?: {
    memoryEntries: number;
    diskEntries: number;
    diskBytes: number;
  };
}

// ----------------------------------------------------------------------------
// 7. Editor Application, Photo & UI Types
// ----------------------------------------------------------------------------

export interface PortraitJobResponse {
  jobId: string;
  kind: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  stage: string;
  stageLabel: string;
  progress: number;
  elapsedMs: number;
  result: PortraitAnalyzeResponse | null;
  error: string | null;
  retryable: boolean;
}

export interface PhotoAiAssets {
  status: 'idle' | 'analyzing' | 'ready' | 'error';
  errorMessage?: string;
  progressPct?: number;
  progressStage?: string;
  progressLabel?: string;
  progressElapsedMs?: number;
  photoHash?: string;
  faces: DetectedFace[];
  sculptFlow?: SculptFlowAssets | null;
  recommendedBeauty?: Record<string, number> | null;
  pose: BodyPose | null;
  poses?: BodyPose[];
  masks: Record<string, string>;
  neutralGrayDelta?: string;
  blemishDelta?: string;
  wrinkleDelta?: string;
  cleanBgPlate?: string;
  alphaMatteUrl?: string;
  decontaminatedFgUrl?: string;
  clothDelta?: string;
  pureBgDelta?: string;
  enhanceDelta?: string;
  timingMs?: number;
}

export type ColorLabel = 'none' | 'red' | 'yellow' | 'green' | 'blue' | 'purple';

export interface PhotoItem {
  id: string;
  name: string;
  originalUrl: string;
  thumbnailUrl: string;
  width: number;
  height: number;
  fileSize?: number;
  fileFormat?: string;
  isRaw?: boolean;
  isVirtualCopy?: boolean;
  parentPhotoId?: string;
  rating: number; // 0 ~ 5
  colorLabel: ColorLabel;
  exif: PhotoExif;
  recipe: EditRecipe;
  aiAssets: PhotoAiAssets;
  createdAt: number;
  updatedAt: number;
}

export interface SyncScopes {
  color: boolean;
  presetLut: boolean;
  portrait: boolean;
  makeupHair: boolean;
  body: boolean;
  clothingBg: boolean;
  crop: boolean;
}

export type ExportFormat = 'jpeg' | 'png' | 'webp';

export interface ExportOptions {
  format: ExportFormat;
  quality: number; // 50 ~ 100
  maxEdge: number; // 0 = original, 3840, 2048, 1080
  scope: 'active' | 'selected' | 'all';
  watermarkEnabled: boolean;
  watermarkText: string;
  watermarkOpacity: number; // 0 ~ 100
  watermarkPosition?: 'bottom-right' | 'bottom-left' | 'center';
}

export interface HistogramData {
  r: number[]; // length 256, normalized 0 ~ 1 or raw counts
  g: number[];
  b: number[];
  luma: number[];
  clippedHighlights: boolean;
  clippedShadows: boolean;
}

export type EditorTool =
  | 'select'
  | 'liquify'
  | 'inpaint'
  | 'erase'
  | 'wbPicker'
  | 'crop';

export type InspectorTab = 'color' | 'portrait' | 'bodyBg' | 'mask';

export type ViewMode = 'single' | 'split' | 'sideBySide';

export interface ToastItem {
  id: string;
  type: 'info' | 'success' | 'warning' | 'error';
  message: string;
  durationMs?: number;
}

export interface DemoReferenceItem {
  id: string;
  name: string;
  subtitle: string;
  url: string;
  tag: string;
}

export interface DemoBackgroundItem {
  id: string;
  name: string;
  subtitle: string;
  url: string;
  tag: string;
}

// ----------------------------------------------------------------------------
// 8. Factory Functions & Deep Utilities
// ----------------------------------------------------------------------------

export function deepClone<T>(value: T): T {
  if (value === null || value === undefined || typeof value !== 'object') {
    return value;
  }
  return JSON.parse(JSON.stringify(value)) as T;
}

export function createDefaultCurve(): CurvePoint[] {
  return [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ];
}

export function createDefaultHsl(): Record<HslColor, HslChannelVal> {
  return {
    red: { h: 0, s: 0, l: 0 },
    orange: { h: 0, s: 0, l: 0 },
    yellow: { h: 0, s: 0, l: 0 },
    green: { h: 0, s: 0, l: 0 },
    aqua: { h: 0, s: 0, l: 0 },
    blue: { h: 0, s: 0, l: 0 },
    purple: { h: 0, s: 0, l: 0 },
    magenta: { h: 0, s: 0, l: 0 },
  };
}

export function createDefaultPortraitSettings(): PortraitSettings {
  return {
    blemish: {
      acne: 0,
      darkCircles: 0,
      nasolabial: 0,
      foreheadLines: 0,
      crowsFeet: 0,
      neckLines: 0,
      oilShine: 0,
      doubleChin: 0,
    },
    skin: {
      neutralGray: 0,
      smooth: 0,
      skin3D: 0,
      texturePreserve: 60,
      toneUnify: 0,
      whiten: 0,
      clarity: 0,
      rosy: 0,
      warmth: 0,
    },
    liquify: {
      autoSlim: 0,
      slimFace: 0,
      narrowFace: 0,
      smallFace: 0,
      jawline: 0,
      chinLength: 0,
      cheekbone: 0,
      temple: 0,
      forehead: 0,
      bigEyes: 0,
      eyeDistance: 0,
      eyeTilt: 0,
      lowerEyelid: 0,
      slimNose: 0,
      noseWing: 0,
      noseTip: 0,
      smile: 0,
      mouthWidth: 0,
      lipPlump: 0,
    },
    eyesTeeth: {
      eyeBright: 0,
      catchlight: 0,
      removeRedVein: 0,
      teethWhiten: 0,
      teethClean: 0,
    },
    makeup: {
      presetId: null,
      lipstick: 0,
      lipstickColor: '#C94A57',
      lipstickFinish: 'satin',
      blush: 0,
      blushColor: '#EA8D92',
      contour: 0,
      highlight: 0,
      eyeshadow: 0,
      eyeliner: 0,
      eyebrow: 0,
    },
    hair: {
      crownVolume: 0,
      hairlineFill: 0,
      glossySmooth: 0,
    },
  };
}

export function createDefaultBodyBgSettings(): BodyBgSettings {
  return {
    body: {
      autoShape: 0,
      slimBody: 0,
      longLegs: 0,
      slimWaist: 0,
      slimArms: 0,
      smallHead: 0,
      swanNeck: 0,
      bgProtect: true,
    },
    clothing: {
      dewrinkle: 0,
      textureProtect: 60,
    },
    background: {
      mode: 'original',
      solidColor: '#4B89DC',
      presetBgId: null,
      customBgUrl: null,
      edgeFeather: 25,
      decontaminate: 50,
      colorMatch: 35,
      pureBgClean: 0,
      bokehBlur: 0,
      bokehStyle: 'circle',
    },
    relight: {
      intensity: 0,
      angle: 35,
      warmth: 10,
    },
    enhance: {
      denoise: 0,
      detail: 0,
    },
  };
}

export function createDefaultColorSettings(): ColorSettings {
  return {
    wbPreset: 'as_shot',
    temp: 0,
    tint: 0,
    exposure: 0,
    brightness: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    clarity: 0,
    dehaze: 0,
    vibrance: 0,
    saturation: 0,
    curve: {
      rgb: createDefaultCurve(),
      r: createDefaultCurve(),
      g: createDefaultCurve(),
      b: createDefaultCurve(),
    },
    hsl: createDefaultHsl(),
    bw: false,
    colorGrading: {
      shadows: { hue: 0, sat: 0, lum: 0 },
      midtones: { hue: 0, sat: 0, lum: 0 },
      highlights: { hue: 0, sat: 0, lum: 0 },
      balance: 0,
    },
    sharpen: 0,
    aiDenoise: 0,
    grain: 0,
    vignette: 0,
    lutId: null,
    lutName: null,
    lutDataUrl: null,
    lutIntensity: 80,
    aiLutDataUrl: null,
    aiLutIntensity: 0,
    colorMatch: {
      refId: null,
      refName: null,
      intensity: 100,
      skinProtect: 70,
      lutDataUrl: null,
    },
  };
}

export function createDefaultGeometrySettings(): GeometrySettings {
  return {
    crop: null,
    aspectRatio: 'free',
    rotation: 0,
    flipH: false,
    flipV: false,
    distortion: 0,
  };
}

export function createDefaultLocalMask(
  type: LocalMaskType,
  name?: string,
  id?: string
): LocalMaskItem {
  const defaultNames: Record<LocalMaskType, string> = {
    person: '人物蒙版',
    skin: '皮肤蒙版',
    hair: '头发蒙版',
    clothes: '衣物蒙版',
    background: '背景蒙版',
    eyes: '眼部蒙版',
    lips: '唇部蒙版',
    brush: '画笔蒙版',
    linear: '线性渐变',
    radial: '径向渐变',
  };

  const geometry: LocalMaskGeometry | undefined =
    type === 'linear'
      ? { x1: 0.5, y1: 0.15, x2: 0.5, y2: 0.85 }
      : type === 'radial'
        ? { cx: 0.5, cy: 0.45, rx: 0.28, ry: 0.32, rotation: 0 }
        : undefined;

  return {
    id: id ?? `mask_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: name ?? defaultNames[type],
    type,
    enabled: true,
    inverted: false,
    feather: type === 'linear' || type === 'radial' ? 40 : 20,
    opacity: 100,
    geometry,
    brushMaskDataUrl: null,
    adjustments: {
      exposure: 0,
      temp: 0,
      tint: 0,
      contrast: 0,
      saturation: 0,
      clarity: 0,
      highlights: 0,
      shadows: 0,
    },
  };
}

export function createDefaultAiAssets(): PhotoAiAssets {
  return {
    status: 'idle',
    faces: [],
    pose: null,
    masks: {},
  };
}

export function createDefaultRecipe(): EditRecipe {
  return {
    preset: {
      id: null,
      name: null,
      intensity: 100,
      scope: 'all',
    },
    geometry: createDefaultGeometrySettings(),
    color: createDefaultColorSettings(),
    localMasks: [],
    portrait: {
      activeFaceId: 'all',
      global: createDefaultPortraitSettings(),
      faceOverrides: {},
    },
    bodyBg: createDefaultBodyBgSettings(),
    manual: {
      liquifyStrokes: [],
      inpaintMaskDataUrl: null,
      inpaintResultUrl: null,
      eraseMaskDataUrl: null,
    },
  };
}

/**
 * Merge global PortraitSettings with a specific face's DeepPartial override.
 * Shared helper so `webgl-engine` and `ui-inspector` evaluate per-face parameters identically.
 */
export function resolvePortraitForFace(
  portrait: EditRecipe['portrait'],
  faceId: string | 'all'
): PortraitSettings {
  const base = deepClone(portrait.global);
  if (faceId === 'all') return base;
  const ov = portrait.faceOverrides[faceId];
  if (!ov) return base;

  if (ov.blemish) Object.assign(base.blemish, ov.blemish);
  if (ov.skin) Object.assign(base.skin, ov.skin);
  if (ov.liquify) Object.assign(base.liquify, ov.liquify);
  if (ov.eyesTeeth) Object.assign(base.eyesTeeth, ov.eyesTeeth);
  if (ov.makeup) Object.assign(base.makeup, ov.makeup);
  if (ov.hair) Object.assign(base.hair, ov.hair);
  return base;
}
