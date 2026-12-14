import { produce } from 'immer';
import { create } from 'zustand';
import {
  accountClient,
  fetchAuthorizedBlob,
  type ProjectItem,
  type TaskDetail,
  type TaskSummary,
} from '../api/accountClient';
import { aiClient, analysisToAssets, isAbortError } from '../api/aiClient';
import {
  DEFAULT_TAB,
  isAtRoot,
  resolveBack,
  type AppRoute,
  type BackgroundSubTab,
  type EditorTab,
  type SheetId,
} from '../app/backNav';
import { registerAccountResetHook, useAuthStore } from './useAuthStore';
import {
  applyBeautyAuto,
  applyBeautyTool,
  applyBodyTool,
  BEAUTY_BUNDLE,
  clearAllBeauty,
  clearAllBodySculpt,
  DEFAULT_AUTO_AMOUNT,
  DEFAULT_AUTO_BODY_INITIAL,
  isBeautyActive,
  isBodySculptActive,
  isFaceBeautyActive,
  type BeautyTool,
  type BodyTool,
} from '../features/beauty/beautyModel';
import {
  stripPresetBeautyFromRecipe,
  stripPresetColorFromRecipe,
  syncPresetSlidersToRecipe,
} from '../features/presets/compose';
import {
  computeImageStats,
  findPreset,
  type ImageStatsLike,
} from '../features/presets/presetApi';
import { sharedPresetThumbRenderer } from '../features/presets/thumbnailRenderer';
import {
  blobToDataUrl,
  blobToImageData,
  decodeImage,
  downscaleBlob,
  ImageDecodeError,
  importImage,
  releaseDecoded,
  resizeToBlob,
  urlToBlob,
} from '../lib/imageProcessing';
import {
  ANALYSIS_LONG_EDGE,
  computeProxyLongEdge,
  detectDeviceClass,
  getMaxTextureSize,
  photoStore,
  platform,
  type PhotoRecord,
  type PickedImage,
} from '../platform';
import {
  createDefaultAiAssets,
  createDefaultColorSettings,
  createDefaultCurve,
  createDefaultHsl,
  createDefaultRecipe,
  type BackgroundMode,
  type BackgroundSettings,
  type BuiltinPresetRecommendation,
  type ColorSettings,
  type CurveChannel,
  type CurvePoint,
  type EditRecipe,
  type HealthResponse,
  type HslColor,
  type PhotoAiAssets,
  type PresetBeautyKey,
  type PresetItem,
  type PresetNumericColorKey,
  type RecommendedCustomPresetPayload,
  type ToastItem,
} from '../types/recipe';
import {
  beginTransaction as historyBegin,
  canRedo as historyCanRedo,
  canUndo as historyCanUndo,
  commitTransaction as historyCommit,
  createHistory,
  jumpToIndex as historyJumpTo,
  MAX_HISTORY,
  redo as historyRedo,
  setPresent as historySetPresent,
  togglePinSnapshot as historyTogglePinSnapshot,
  undo as historyUndo,
  type History,
} from './history';
import {
  describeBackgroundSource,
  diffRecipes,
  inferRecipeStepLabel,
  recipesEqual,
} from './historyDiff';
import { normalizeRecipe } from './recipeUtils';

export interface LibraryEntry {
  record: PhotoRecord;
  thumbUrl: string | null;
}

export interface ActivePhotoSession {
  id: string;
  name: string;
  width: number;
  height: number;
  proxyWidth: number;
  proxyHeight: number;
  mimeType: string;
  proxyUrl: string;
  thumbUrl: string;
  createdAt: number;
  updatedAt: number;
  stats: ImageStatsLike | null;
  aiAssets: PhotoAiAssets;
  mattingStatus: 'idle' | 'loading' | 'ready' | 'error';
  mattingError?: string;
  /** Set when opened from a server-persisted project task. */
  serverTaskId?: string;
  serverProjectId?: string;
  serverOriginalUrl?: string;
  /** Set when opened inside the login-free /free single-photo trial flow (in-memory only). */
  freeTrial?: boolean;
  /** Per-photo AI preset recommendations (AI custom neural presets + scene-ranked built-ins). */
  presetRecStatus?: 'idle' | 'loading' | 'ready' | 'error';
  sceneSummary?: string | null;
  sceneTags?: string[];
  aiRecommendedPresets?: PresetItem[];
  recommendedBuiltinIds?: BuiltinPresetRecommendation[];
  /**
   * True for a freshly opened unedited photo until initial one-shot AI 一键精修 runs
   * (or is cancelled because the user edited first / recommendations failed).
   */
  autoRetouchPending?: boolean;
  /** PASS 0 AI Resolution & Sharpness Enhancement (Real-ESRGAN-2x + GPEN-BFR-512 80%). */
  clarityStatus?: 'idle' | 'loading' | 'applied' | 'skipped' | 'error';
  clarityEnabled?: boolean;
  clarityProxyUrl?: string | null;
  clarityWidth?: number;
  clarityHeight?: number;
  clarityScale?: number;
  clarityOriginalProxyUrl?: string | null;
  clarityOriginalWidth?: number;
  clarityOriginalHeight?: number;
}

export type AiTaskKind = null | 'autoColor' | 'autoRetouch' | 'inpaint' | 'matting' | 'clarity';

interface EditorStoreState {
  // Navigation & sheets
  route: AppRoute;
  activeTab: EditorTab;
  backgroundSubTab: BackgroundSubTab;
  sheets: SheetId[];
  photoActionTargetId: string | null;

  // Server-backed projects & multi-image tasks
  projects: ProjectItem[];
  projectsLoaded: boolean;
  projectsLoading: boolean;
  activeProjectId: string | null;
  projectTasks: TaskSummary[];
  tasksLoading: boolean;

  // Library ("最近编辑" — retained for authMode=off/local tests)
  library: LibraryEntry[];
  libraryLoaded: boolean;
  importing: boolean;

  // Active editing session
  activePhoto: ActivePhotoSession | null;
  history: History<EditRecipe>;
  historyPanelOpen: boolean;
  historyCompareIndex: number | null;
  compareSplitMode: boolean;

  // Viewport transient state
  comparingOriginal: boolean;
  zoom: number;
  pan: { x: number; y: number };

  // Erase tool transient UI state
  eraseMode: 'paint' | 'eraser';
  eraseBrushSize: number;
  eraseHasStrokes: boolean;
  eraseClearSeq: number;
  eraseCandidatesPhotoId: string | null;
  eraseCandidates: import('../types/recipe').EraseClutterCandidate[];
  eraseSelectedIds: string[];
  eraseDetecting: boolean;

  // Backend / server state
  backendStatus: 'checking' | 'online' | 'offline';
  backendInfo: HealthResponse | null;
  serverFeatures: {
    clarityEnhance?: boolean;
    proSculptFlow?: boolean;
    proClutterSeg?: boolean;
    proEraseDiff?: boolean;
  };
  aiTaskLoading: AiTaskKind;
  webglContextLost: boolean;
  /** Transient canvas micro-sweep feedback when a discrete effect is applied. */
  effectFeedback: { seq: number; label: string } | null;

  // Notifications
  toasts: ToastItem[];

  // Actions: Navigation & sheets
  openSheet: (sheet: SheetId, photoTargetId?: string | null) => void;
  closeSheet: (sheet?: SheetId) => void;
  setActiveTab: (tab: EditorTab) => void;
  setBackgroundSubTab: (sub: BackgroundSubTab) => void;
  goHome: () => void;
  goProjectsHome: () => void;
  openSettings: () => void;
  handleBack: () => boolean;
  resetAccountWorkspace: () => void;

  // Actions: Server-backed projects & tasks
  loadProjects: () => Promise<void>;
  createProject: (name: string, description?: string) => Promise<ProjectItem | null>;
  renameProject: (id: string, name: string, description?: string) => Promise<boolean>;
  deleteProject: (id: string) => Promise<boolean>;
  openProject: (id: string) => Promise<void>;
  refreshProjectTasks: (projectId?: string) => Promise<void>;
  importProjectPhotos: (projectId: string, picked: PickedImage[]) => Promise<void>;
  openTask: (taskId: string) => Promise<void>;
  deleteTask: (taskId: string) => Promise<void>;
  requeueTask: (taskId: string) => Promise<void>;

  // Actions: Library & photo lifecycle
  loadLibrary: () => Promise<void>;
  importPhotos: (picked: PickedImage[]) => Promise<void>;
  openFreeTrialPhoto: (picked: PickedImage) => Promise<void>;
  openPhoto: (id: string) => Promise<void>;
  deletePhoto: (id: string) => Promise<void>;

  // Actions: History & recipe mutations
  beginTransaction: (mergeKey?: string) => void;
  commitTransaction: (label?: string, mergeKey?: string) => void;
  undo: () => void;
  redo: () => void;
  canUndo: () => boolean;
  canRedo: () => boolean;
  setHistoryPanelOpen: (open: boolean) => void;
  toggleHistoryPanel: () => void;
  jumpToHistory: (index: number) => void;
  toggleHistorySnapshot: (index?: number, name?: string) => void;
  setHistoryCompareIndex: (index: number | null) => void;
  setCompareSplitMode: (split: boolean) => void;
  mutateRecipe: (
    mutator: (draft: EditRecipe) => void,
    record?: boolean,
    label?: string,
    mergeKey?: string
  ) => void;
  resetRecipe: () => void;

  // Actions: Presets
  selectPreset: (presetId: string | null) => void;
  setPresetIntensity: (intensity: number) => void;
  fetchPresetRecommendations: (force?: boolean) => Promise<void>;

  // Actions: Beauty & Body
  setBeautyToolValue: (tool: BeautyTool, value: number) => void;
  clearBeauty: () => void;
  setBodyToolValue: (tool: BodyTool, value: number) => void;
  clearBodySculpt: () => void;

  // Actions: Adjust & Pro (Curve / HSL)
  setColorField: <K extends keyof ColorSettings>(key: K, value: ColorSettings[K], record?: boolean) => void;
  setCurvePoints: (channel: CurveChannel, points: CurvePoint[], record?: boolean) => void;
  setHslValue: (color: HslColor, prop: 'h' | 's' | 'l', value: number, record?: boolean) => void;
  resetProAdjust: () => void;
  runAutoColor: (opts?: { resetPreset?: boolean; style?: number }) => Promise<void>;
  runAutoRetouch: (opts?: { resetPreset?: boolean; style?: number }) => Promise<void>;

  // Actions: Background (虚化 / 消除 / 换底)
  setBackgroundMode: (mode: BackgroundMode, extra?: Partial<BackgroundSettings>) => void;
  setBackgroundParam: <K extends keyof BackgroundSettings>(
    key: K,
    value: BackgroundSettings[K],
    record?: boolean
  ) => void;
  pickCustomBackground: () => Promise<void>;
  ensureMatting: (force?: boolean) => Promise<void>;

  // Actions: Erase / Inpaint (nested under 背景 → 消除)
  setEraseMode: (mode: 'paint' | 'eraser') => void;
  setEraseBrushSize: (size: number) => void;
  setEraseHasStrokes: (has: boolean) => void;
  requestClearEraseStrokes: () => void;
  detectEraseClutter: (force?: boolean) => Promise<void>;
  toggleEraseCandidate: (id: string) => void;
  selectAllRemovableCandidates: () => void;
  clearEraseCandidateSelection: () => void;
  runInpaint: (maskBlob: Blob, maskDataUrl: string, protectMask?: Blob | null) => Promise<boolean>;
  clearInpaintResult: () => void;

  // Actions: Viewport & AI
  setComparingOriginal: (v: boolean) => void;
  setZoomPan: (zoom: number, pan: { x: number; y: number }) => void;
  resetView: () => void;
  setWebglContextLost: (lost: boolean) => void;
  triggerEffectFeedback: (label: string) => void;
  analyzeCurrentPhoto: (opts?: { force?: boolean }) => Promise<void>;
  enhanceClarityCurrentPhoto: (opts?: { mode?: 'auto' | 'force'; silent?: boolean }) => Promise<boolean>;
  toggleClarityEnhance: () => Promise<void>;

  checkBackendHealth: () => Promise<boolean>;

  // Actions: Export helpers
  getActiveOriginalBlob: () => Promise<Blob | null>;

  // Actions: Toasts
  addToast: (type: ToastItem['type'], message: string, durationMs?: number) => void;
  dismissToast: (id: string) => void;
}

// Module-level transient resources (non-serializable blobs, object URLs, abort controllers)
let activeOriginalBlob: Blob | null = null;
let activeProxyBlob: Blob | null = null;
let activeClarityBlob: Blob | null = null;
let activeAnalysisBlobCache: { photoId: string; blob: Blob } | null = null;
let portraitAbort: AbortController | null = null;
let mattingAbort: AbortController | null = null;
let presetRecAbort: AbortController | null = null;
let clarityAbort: AbortController | null = null;
let healthCheckPromise: Promise<boolean> | null = null;
let saveTimer: ReturnType<typeof setTimeout> | null = null;
let toastSeq = 0;
let effectFeedbackSeq = 0;

function mapRecommendedCustomPreset(item: RecommendedCustomPresetPayload): PresetItem {
  const hasBeauty = Boolean(item.beauty && Object.keys(item.beauty).length > 0);
  return {
    id: item.id,
    name: item.name,
    subtitle: item.subtitle,
    category: 'portrait',
    scope: hasBeauty ? 'all' : 'color',
    tags: ['AI定制'],
    badge: item.badge || 'AI',
    previewGradient: item.previewGradient,
    aiLutDataUrl: item.aiLutDataUrl ?? null,
    dualLut: Boolean(item.dualLut),
    lutZones: item.lutZones,
    lutIntensity: item.lutIntensity ?? (item.aiLutDataUrl ? 100 : 0),
    color: item.color ?? {},
    beauty: hasBeauty ? item.beauty : undefined,
    // Neural sliders already reflect this exact photo's exposure/WB/tone — skip heuristic adaptive double-apply
    adaptive: { exposure: 0, wb: 0, tone: 0 },
    isDynamicAi: true,
    recommendReason: item.reason,
  };
}

function resolvePresetForPhoto(
  presetId: string | null | undefined,
  photo: ActivePhotoSession | null
): PresetItem | undefined {
  if (!presetId) return undefined;
  const dynamicHit = photo?.aiRecommendedPresets?.find((p) => p.id === presetId);
  if (dynamicHit) return dynamicHit;
  return findPreset(presetId);
}

function makeId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

function isLikelyHeic(name: string, mime: string): boolean {
  return /\.(heic|heif)$/i.test(name) || /heic|heif/i.test(mime);
}

function revokeUrlSafe(url: string | null | undefined): void {
  if (url && url.startsWith('blob:')) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      /* ignore */
    }
  }
}

function syncBackIntercept(state: {
  route: AppRoute;
  sheets: SheetId[];
  activeTab: EditorTab;
}): void {
  platform.setBackInterceptEnabled(!isAtRoot(state));
}

function syncPhotoClarityWithRecipe(
  photo: ActivePhotoSession | null,
  recipe: EditRecipe
): ActivePhotoSession | null {
  if (!photo || !photo.clarityProxyUrl || !photo.clarityOriginalProxyUrl) return photo;
  const wantClarity = Boolean(recipe.bodyBg.enhance?.clarityEnabled);
  if (Boolean(photo.clarityEnabled) === wantClarity) return photo;
  const nextW = wantClarity
    ? (photo.clarityWidth ?? photo.width)
    : (photo.clarityOriginalWidth ?? photo.width);
  const nextH = wantClarity
    ? (photo.clarityHeight ?? photo.height)
    : (photo.clarityOriginalHeight ?? photo.height);
  return {
    ...photo,
    clarityEnabled: wantClarity,
    proxyUrl: wantClarity ? photo.clarityProxyUrl : photo.clarityOriginalProxyUrl,
    width: nextW,
    height: nextH,
    proxyWidth: nextW,
    proxyHeight: nextH,
  };
}

function shouldAutoEnableBodySculpt(aiAssets?: PhotoAiAssets | null): boolean {
  const sb = aiAssets?.sculptFlow?.body;
  if (!sb || sb.subjectProtected) return false;
  const aw = sb.autoWeights;
  const maxW = Math.max(
    aw?.slimArms ?? 0,
    aw?.slimWaist ?? 0,
    aw?.swanNeck ?? 0,
    sb.legParams?.autoLongLegs ?? aw?.longLegs ?? 0
  );
  return maxW > 0.03;
}

function hydrateAiAssetsFromTask(task: TaskDetail): {
  aiAssets: PhotoAiAssets;
  mattingStatus: 'idle' | 'loading' | 'ready' | 'error';
} {
  const base = createDefaultAiAssets();
  const raw = task.aiAssets || {};
  const hasMatting = Boolean(raw.alphaMatteUrl && raw.decontaminatedFgUrl);
  if (task.status === 'completed' && (raw.status === 'ready' || raw.blemishDelta || raw.neutralGrayDelta)) {
    return {
      aiAssets: {
        ...base,
        ...raw,
        status: 'ready',
        progressPct: 100,
        faces: raw.faces ?? [],
        masks: raw.masks ?? {},
      },
      mattingStatus: hasMatting ? 'ready' : 'idle',
    };
  }
  if (task.status === 'failed') {
    return {
      aiAssets: {
        ...base,
        ...raw,
        status: 'error',
        errorMessage: task.errorMessage || '人像分析失败',
        faces: raw.faces ?? [],
        masks: raw.masks ?? {},
      },
      mattingStatus: hasMatting ? 'ready' : 'idle',
    };
  }
  if (task.status === 'queued' || task.status === 'running') {
    return {
      aiAssets: {
        ...base,
        ...raw,
        status: 'analyzing',
        progressPct: task.progress || 5,
        progressStage: task.stage,
        progressLabel: task.stageLabel || '正在排队处理…',
        faces: raw.faces ?? [],
        masks: raw.masks ?? {},
      },
      mattingStatus: hasMatting ? 'ready' : 'idle',
    };
  }
  return {
    aiAssets: base,
    mattingStatus: hasMatting ? 'ready' : 'idle',
  };
}

async function getAnalysisBlob(photoId: string): Promise<Blob> {
  if (activeAnalysisBlobCache && activeAnalysisBlobCache.photoId === photoId) {
    return activeAnalysisBlobCache.blob;
  }
  if (!activeProxyBlob) {
    const stored = (await photoStore.getBlob(photoId, 'proxy')) ?? (await photoStore.getBlob(photoId, 'original'));
    if (!stored) throw new Error('图片资源不可用');
    activeProxyBlob = stored;
  }
  const scaled = await downscaleBlob(activeProxyBlob, ANALYSIS_LONG_EDGE, 0.9);
  activeAnalysisBlobCache = { photoId, blob: scaled };
  return scaled;
}

async function mergeCumulativeMask(prevUrl: string | null, nextUrl: string): Promise<string> {
  if (!prevUrl) return nextUrl;
  try {
    const [prevBlob, nextBlob] = await Promise.all([urlToBlob(prevUrl), urlToBlob(nextUrl)]);
    const [prevImg, nextImg] = await Promise.all([decodeImage(prevBlob), decodeImage(nextBlob)]);
    try {
      const w = 'naturalWidth' in nextImg ? nextImg.naturalWidth || nextImg.width : nextImg.width;
      const h = 'naturalHeight' in nextImg ? nextImg.naturalHeight || nextImg.height : nextImg.height;
      const c = document.createElement('canvas');
      c.width = Math.max(1, w);
      c.height = Math.max(1, h);
      const ctx = c.getContext('2d');
      if (!ctx) return nextUrl;
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.globalCompositeOperation = 'lighten';
      ctx.drawImage(prevImg, 0, 0, c.width, c.height);
      ctx.drawImage(nextImg, 0, 0, c.width, c.height);
      const out = c.toDataURL('image/png');
      c.width = c.height = 0;
      return out;
    } finally {
      releaseDecoded(prevImg);
      releaseDecoded(nextImg);
    }
  } catch {
    return nextUrl;
  }
}

function reconcileCompareOnBranch(
  prevHistory: History<EditRecipe>,
  nextHistory: History<EditRecipe>,
  prevCompareIndex: number | null
): Partial<Pick<EditorStoreState, 'historyCompareIndex' | 'compareSplitMode'>> {
  if (prevCompareIndex === null || nextHistory === prevHistory) return {};
  // A new edit branched off and discarded future entries: if pinned A was in future, clear it.
  if (prevCompareIndex > prevHistory.past.length && nextHistory.future.length === 0) {
    return { historyCompareIndex: null, compareSplitMode: false };
  }
  const totalLen = nextHistory.past.length + 1 + nextHistory.future.length;
  // If history reached MAX_HISTORY and dropped the oldest entry from the front, shift index down.
  const oldestDropped =
    prevHistory.past.length >= MAX_HISTORY &&
    nextHistory.past.length >= MAX_HISTORY &&
    nextHistory.past[0] !== prevHistory.past[0] &&
    nextHistory.future.length === 0;
  const adjusted = oldestDropped ? prevCompareIndex - 1 : prevCompareIndex;
  if (adjusted < 0 || adjusted >= totalLen) {
    return { historyCompareIndex: null, compareSplitMode: false };
  }
  return adjusted !== prevCompareIndex ? { historyCompareIndex: adjusted } : {};
}

export const useEditorStore = create<EditorStoreState>((set, get) => {
  const schedulePersistRecipe = () => {
    if (saveTimer !== null) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      saveTimer = null;
      const st = get();
      const photo = st.activePhoto;
      if (!photo || photo.freeTrial) return;
      const now = Date.now();
      if (photo.serverTaskId) {
        void accountClient
          .updateTask(photo.serverTaskId, { recipe: st.history.present })
          .catch((err) => console.warn('[store] persist task recipe failed', err));
        set((s) => ({
          activePhoto: s.activePhoto && s.activePhoto.id === photo.id ? { ...s.activePhoto, updatedAt: now } : s.activePhoto,
        }));
        return;
      }
      const record: PhotoRecord = {
        id: photo.id,
        name: photo.name,
        width: photo.width,
        height: photo.height,
        proxyWidth: photo.proxyWidth,
        proxyHeight: photo.proxyHeight,
        mimeType: photo.mimeType,
        createdAt: photo.createdAt,
        updatedAt: now,
        recipe: st.history.present,
      };
      void photoStore.put(record).catch((err) => console.warn('[store] persist recipe failed', err));
      set((s) => ({
        activePhoto: s.activePhoto && s.activePhoto.id === photo.id ? { ...s.activePhoto, updatedAt: now } : s.activePhoto,
        library: s.library
          .map((item) => (item.record.id === photo.id ? { ...item, record } : item))
          .sort((a, b) => b.record.updatedAt - a.record.updatedAt),
      }));
    }, 320);
  };

  const pollServerTaskUntilDone = async (taskId: string, signal: AbortSignal) => {
    const started = Date.now();
    const maxWait = 240_000;
    while (!signal.aborted && Date.now() - started < maxWait) {
      try {
        const detail = await accountClient.getTask(taskId);
        if (signal.aborted || get().activePhoto?.serverTaskId !== taskId) return;
        const hydrated = hydrateAiAssetsFromTask(detail);
        set((s) => {
          if (!s.activePhoto || s.activePhoto.serverTaskId !== taskId) return s;
          return {
            activePhoto: {
              ...s.activePhoto,
              mattingStatus:
                s.activePhoto.mattingStatus === 'ready' ? 'ready' : hydrated.mattingStatus,
              aiAssets: {
                ...hydrated.aiAssets,
                alphaMatteUrl: s.activePhoto.aiAssets.alphaMatteUrl ?? hydrated.aiAssets.alphaMatteUrl,
                decontaminatedFgUrl:
                  s.activePhoto.aiAssets.decontaminatedFgUrl ?? hydrated.aiAssets.decontaminatedFgUrl,
              },
            },
            projectTasks: s.projectTasks.map((t) =>
              t.id === taskId
                ? {
                    ...t,
                    status: detail.status,
                    stage: detail.stage,
                    stageLabel: detail.stageLabel,
                    progress: detail.progress,
                    errorMessage: detail.errorMessage,
                  }
                : t
            ),
          };
        });
        if (detail.status === 'completed') {
          maybeApplyInitialAutoRetouch(taskId);
          return;
        }
        if (detail.status === 'failed') {
          maybeApplyInitialAutoRetouch(taskId);
          return;
        }
      } catch {
        if (signal.aborted) return;
      }
      await new Promise<void>((resolve) => {
        const t = setTimeout(resolve, 1200);
        signal.addEventListener(
          'abort',
          () => {
            clearTimeout(t);
            resolve();
          },
          { once: true }
        );
      });
    }
  };

  const isUntouchedDefaultRecipe = (recipe: EditRecipe): boolean =>
    diffRecipes(createDefaultRecipe(), recipe).length === 0 &&
    !recipe.geometry.flipV &&
    !recipe.color.lutId &&
    (recipe.beautyAuto?.amount ?? 0) === 0 &&
    !isBeautyActive(recipe);

  /**
   * One-shot auto-activation of AI 一键精修 for freshly opened unedited photos:
   * - Waits until BOTH per-photo AI preset recommendations AND portrait face detection have settled.
   * - Cancels immediately if the user already made any edit, or if recommendations failed.
   * - Commits ONE atomic undoable step (`1 · AI 一键精修 · <best>`) on top of `0 · 原图`,
   *   and consumes `autoRetouchPending` so undoing back to `0 · 原图` NEVER re-triggers it.
   */
  const maybeApplyInitialAutoRetouch = (photoId: string) => {
    const st = get();
    const photo = st.activePhoto;
    if (!photo || photo.id !== photoId || !photo.autoRetouchPending) return;

    // Abort if user already edited or navigated history
    if (
      st.history.past.length > 0 ||
      st.history.future.length > 0 ||
      st.history.txBase !== null ||
      !isUntouchedDefaultRecipe(st.history.present)
    ) {
      set((s) =>
        s.activePhoto && s.activePhoto.id === photoId
          ? { activePhoto: { ...s.activePhoto, autoRetouchPending: false } }
          : s
      );
      return;
    }

    // Abort cleanly if recommendations failed or returned empty
    if (
      photo.presetRecStatus === 'error' ||
      (photo.presetRecStatus === 'ready' && (photo.aiRecommendedPresets?.length ?? 0) === 0)
    ) {
      set((s) =>
        s.activePhoto && s.activePhoto.id === photoId
          ? { activePhoto: { ...s.activePhoto, autoRetouchPending: false } }
          : s
      );
      if (photo.clarityEnabled && !st.history.present.bodyBg.enhance?.clarityEnabled) {
        const scaleTag = (photo.clarityScale ?? 1) > 1 ? ` ${photo.clarityScale}×` : '';
        get().mutateRecipe(
          (draft) => {
            draft.bodyBg.enhance.clarityEnabled = true;
          },
          true,
          `开启 AI 超清${scaleTag}`,
          'clarity'
        );
      }
      return;
    }

    const recReady = photo.presetRecStatus === 'ready' && (photo.aiRecommendedPresets?.length ?? 0) > 0;
    const faceSettled = photo.aiAssets.status === 'ready' || photo.aiAssets.status === 'error';
    if (!recReady || !faceSettled) return;

    // Consume the one-shot flag BEFORE committing so undo/reset will never re-trigger it
    set((s) =>
      s.activePhoto && s.activePhoto.id === photoId
        ? { activePhoto: { ...s.activePhoto, autoRetouchPending: false } }
        : s
    );

    const bestPreset = photo.aiRecommendedPresets![0];
    const hasFace = (photo.aiAssets.faces?.length ?? 0) > 0;
    const autoBodyReady = shouldAutoEnableBodySculpt(photo.aiAssets);
    const stepLabel = `AI 一键精修 · ${bestPreset.name}`;

    get().mutateRecipe(
      (draft) => {
        syncPresetSlidersToRecipe(draft, bestPreset, 100, photo.stats);
        if (hasFace) {
          applyBeautyAuto(draft, DEFAULT_AUTO_AMOUNT, photo.aiAssets.recommendedBeauty);
        }
        if (autoBodyReady) {
          draft.bodyBg.body.autoShape = DEFAULT_AUTO_BODY_INITIAL;
        }
        if (photo.clarityEnabled) {
          draft.bodyBg.enhance.clarityEnabled = true;
        }
      },
      true,
      stepLabel,
      'autoRetouch'
    );

    if (hasFace && autoBodyReady) {
      get().triggerEffectFeedback(`已自动精修 · ${bestPreset.name}`);
      get().addToast('success', `已自动应用 AI 一键精修（${bestPreset.name} + 自然美颜·智能美体）· 可随时撤销`);
    } else if (hasFace) {
      get().triggerEffectFeedback(`已自动精修 · ${bestPreset.name}`);
      get().addToast('success', `已自动应用 AI 一键精修（${bestPreset.name} + 自然美颜）· 可随时撤销`);
    } else {
      get().triggerEffectFeedback(`已自动精修 · ${bestPreset.name}`);
      get().addToast('success', `已自动应用 AI 一键精修（${bestPreset.name}）· 可随时撤销`);
    }
  };

  return {
    route: 'home',
    activeTab: DEFAULT_TAB,
    backgroundSubTab: 'bokeh',
    sheets: [],
    photoActionTargetId: null,

    projects: [],
    projectsLoaded: false,
    projectsLoading: false,
    activeProjectId: null,
    projectTasks: [],
    tasksLoading: false,

    library: [],
    libraryLoaded: false,
    importing: false,

    activePhoto: null,
    history: createHistory(createDefaultRecipe()),
    historyPanelOpen: false,
    historyCompareIndex: null,
    compareSplitMode: false,

    comparingOriginal: false,
    zoom: 1,
    pan: { x: 0, y: 0 },

    eraseMode: 'paint',
    eraseBrushSize: 32,
    eraseHasStrokes: false,
    eraseClearSeq: 0,
    eraseCandidatesPhotoId: null,
    eraseCandidates: [],
    eraseSelectedIds: [],
    eraseDetecting: false,

    backendStatus: 'checking',
    backendInfo: null,
    serverFeatures: {
      clarityEnhance: false,
      proSculptFlow: false,
      proClutterSeg: false,
      proEraseDiff: false,
    },
    aiTaskLoading: null,
    webglContextLost: false,
    effectFeedback: null,

    toasts: [],

    // -----------------------------------------------------------------------
    // Navigation & Sheets
    // -----------------------------------------------------------------------

    openSheet(sheet, photoTargetId = null) {
      set((s) => {
        const sheets = s.sheets.includes(sheet) ? s.sheets : [...s.sheets, sheet];
        syncBackIntercept({ route: s.route, sheets, activeTab: s.activeTab });
        return { sheets, photoActionTargetId: photoTargetId ?? s.photoActionTargetId };
      });
    },

    closeSheet(sheet) {
      set((s) => {
        if (s.sheets.length === 0) return s;
        const sheets = sheet ? s.sheets.filter((id) => id !== sheet) : s.sheets.slice(0, -1);
        syncBackIntercept({ route: s.route, sheets, activeTab: s.activeTab });
        const keepTarget =
          sheets.includes('photoActions') ||
          sheets.includes('projectActions') ||
          sheets.includes('taskActions');
        return {
          sheets,
          photoActionTargetId: keepTarget ? s.photoActionTargetId : null,
        };
      });
    },

    setActiveTab(tab) {
      const prev = get().activeTab;
      if (prev === tab) return;
      platform.haptic('selection');
      set((s) => {
        syncBackIntercept({ route: s.route, sheets: s.sheets, activeTab: tab });
        return { activeTab: tab, ...(s.comparingOriginal ? { comparingOriginal: false } : {}) };
      });
    },

    setBackgroundSubTab(sub) {
      if (get().backgroundSubTab === sub) return;
      platform.haptic('selection');
      set({ backgroundSubTab: sub });
    },

    goHome() {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      clarityAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      clarityAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const cur = get().activePhoto;
      const presentRecipe = get().history.present;
      if (cur) {
        if (cur.serverTaskId) {
          void accountClient.updateTask(cur.serverTaskId, { recipe: presentRecipe }).catch(() => {});
        } else if (!cur.freeTrial) {
          // Flush final recipe synchronously before leaving editor
          const record: PhotoRecord = {
            id: cur.id,
            name: cur.name,
            width: cur.width,
            height: cur.height,
            proxyWidth: cur.proxyWidth,
            proxyHeight: cur.proxyHeight,
            mimeType: cur.mimeType,
            createdAt: cur.createdAt,
            updatedAt: Date.now(),
            recipe: presentRecipe,
          };
          void photoStore.put(record).catch(() => {});
        }
        revokeUrlSafe(cur.proxyUrl);
        revokeUrlSafe(cur.thumbUrl);
        revokeUrlSafe(cur.clarityProxyUrl);
        revokeUrlSafe(cur.clarityOriginalProxyUrl);
      }
      activeOriginalBlob = null;
      activeProxyBlob = null;
      activeClarityBlob = null;
      activeAnalysisBlobCache = null;
      sharedPresetThumbRenderer.cancel();
      const targetProjectId = cur?.serverProjectId ?? null;
      const nextRoute: AppRoute = targetProjectId ? 'project' : 'home';
      set((s) => {
        const next = {
          route: nextRoute,
          sheets: [] as SheetId[],
          activeTab: DEFAULT_TAB,
        };
        syncBackIntercept(next);
        return {
          ...next,
          backgroundSubTab: 'bokeh' as const,
          activeProjectId: targetProjectId ?? (nextRoute === 'home' ? null : s.activeProjectId),
          activePhoto: null,
          historyCompareIndex: null,
          compareSplitMode: false,
          comparingOriginal: false,
          zoom: 1,
          pan: { x: 0, y: 0 },
          aiTaskLoading: null,
          eraseHasStrokes: false,
          library:
            cur && !cur.serverTaskId && !cur.freeTrial
              ? s.library
                  .map((entry) =>
                    entry.record.id === cur.id
                      ? { ...entry, record: { ...entry.record, recipe: s.history.present, updatedAt: Date.now() } }
                      : entry
                  )
                  .sort((a, b) => b.record.updatedAt - a.record.updatedAt)
              : s.library,
        };
      });
      if (targetProjectId) {
        void get().refreshProjectTasks(targetProjectId);
      }
    },

    goProjectsHome() {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      clarityAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      clarityAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const cur = get().activePhoto;
      if (cur) {
        if (cur.serverTaskId) {
          void accountClient.updateTask(cur.serverTaskId, { recipe: get().history.present }).catch(() => {});
        }
        revokeUrlSafe(cur.proxyUrl);
        revokeUrlSafe(cur.thumbUrl);
        revokeUrlSafe(cur.clarityProxyUrl);
        revokeUrlSafe(cur.clarityOriginalProxyUrl);
      }
      activeOriginalBlob = null;
      activeProxyBlob = null;
      activeClarityBlob = null;
      activeAnalysisBlobCache = null;
      sharedPresetThumbRenderer.cancel();
      set(() => {
        const next = {
          route: 'home' as const,
          sheets: [] as SheetId[],
          activeTab: DEFAULT_TAB,
        };
        syncBackIntercept(next);
        return {
          ...next,
          backgroundSubTab: 'bokeh' as const,
          activeProjectId: null,
          projectTasks: [],
          activePhoto: null,
          historyCompareIndex: null,
          compareSplitMode: false,
          comparingOriginal: false,
          zoom: 1,
          pan: { x: 0, y: 0 },
          aiTaskLoading: null,
          eraseHasStrokes: false,
          photoActionTargetId: null,
        };
      });
      if (useAuthStore.getState().authMode === 'account' && useAuthStore.getState().status === 'authenticated') {
        void get().loadProjects();
      }
    },

    openSettings() {
      const cur = get().activePhoto;
      if (cur?.serverTaskId) {
        void accountClient.updateTask(cur.serverTaskId, { recipe: get().history.present }).catch(() => {});
      }
      set(() => {
        const next = {
          route: 'settings' as const,
          sheets: [] as SheetId[],
          activeTab: DEFAULT_TAB,
        };
        syncBackIntercept(next);
        return {
          ...next,
          backgroundSubTab: 'bokeh' as const,
          photoActionTargetId: null,
        };
      });
    },

    handleBack() {
      const s = get();
      const action = resolveBack({
        route: s.route,
        sheets: s.sheets,
        activeTab: s.activeTab,
      });
      if (action === 'closeSheet') {
        get().closeSheet();
        return true;
      }
      if (action === 'exitTool') {
        get().setActiveTab(DEFAULT_TAB);
        return true;
      }
      if (action === 'goHome') {
        if (s.route === 'editor') {
          get().goHome();
        } else {
          get().goProjectsHome();
        }
        return true;
      }
      return false;
    },

    resetAccountWorkspace() {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      clarityAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      clarityAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const cur = get().activePhoto;
      if (cur) {
        revokeUrlSafe(cur.proxyUrl);
        revokeUrlSafe(cur.thumbUrl);
        revokeUrlSafe(cur.clarityProxyUrl);
        revokeUrlSafe(cur.clarityOriginalProxyUrl);
      }
      activeOriginalBlob = null;
      activeProxyBlob = null;
      activeClarityBlob = null;
      activeAnalysisBlobCache = null;
      sharedPresetThumbRenderer.cancel();
      const nav = {
        route: 'home' as const,
        sheets: [] as SheetId[],
        activeTab: DEFAULT_TAB,
      };
      syncBackIntercept(nav);
      set({
        ...nav,
        backgroundSubTab: 'bokeh' as const,
        photoActionTargetId: null,
        projects: [],
        projectsLoaded: false,
        projectsLoading: false,
        activeProjectId: null,
        projectTasks: [],
        tasksLoading: false,
        activePhoto: null,
        history: createHistory(createDefaultRecipe()),
        historyCompareIndex: null,
        compareSplitMode: false,
        comparingOriginal: false,
        zoom: 1,
        pan: { x: 0, y: 0 },
        aiTaskLoading: null,
        eraseHasStrokes: false,
      });
    },

    // -----------------------------------------------------------------------
    // Server-backed Projects & Multi-Image Tasks
    // -----------------------------------------------------------------------

    async loadProjects() {
      set({ projectsLoading: true });
      try {
        const projects = await accountClient.listProjects();
        set({ projects, projectsLoaded: true, projectsLoading: false });
      } catch (err) {
        set({ projectsLoaded: true, projectsLoading: false });
        const msg = err instanceof Error ? err.message : '加载项目列表失败';
        if (!msg.includes('401')) {
          get().addToast('error', msg);
        }
      }
    },

    async createProject(name, description = '') {
      const trimmed = name.trim();
      if (!trimmed) {
        get().addToast('warning', '请输入项目名称');
        return null;
      }
      try {
        const created = await accountClient.createProject(trimmed, description.trim());
        set((s) => ({
          projects: [created, ...s.projects.filter((p) => p.id !== created.id)],
          projectsLoaded: true,
        }));
        platform.haptic('success');
        get().addToast('success', `已创建项目「${created.name}」`);
        return created;
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '创建项目失败');
        return null;
      }
    },

    async renameProject(id, name, description) {
      const trimmed = name.trim();
      if (!trimmed) {
        get().addToast('warning', '项目名称不能为空');
        return false;
      }
      try {
        const updated = await accountClient.updateProject(id, {
          name: trimmed,
          ...(description !== undefined ? { description: description.trim() } : {}),
        });
        set((s) => ({
          projects: s.projects.map((p) => (p.id === id ? updated : p)),
        }));
        get().addToast('success', '项目信息已更新');
        return true;
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '更新项目失败');
        return false;
      }
    },

    async deleteProject(id) {
      try {
        await accountClient.deleteProject(id);
        const wasActive = get().activeProjectId === id;
        set((s) => ({
          projects: s.projects.filter((p) => p.id !== id),
          ...(wasActive ? { activeProjectId: null, projectTasks: [] } : {}),
        }));
        if (wasActive) {
          get().goProjectsHome();
        }
        void useAuthStore.getState().refreshMe();
        get().addToast('info', '已删除项目及其所有图片任务');
        return true;
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '删除项目失败');
        return false;
      }
    },

    async openProject(id) {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const cur = get().activePhoto;
      if (cur) {
        revokeUrlSafe(cur.proxyUrl);
        revokeUrlSafe(cur.thumbUrl);
      }
      activeOriginalBlob = null;
      activeProxyBlob = null;
      activeAnalysisBlobCache = null;
      set(() => {
        const nav = { route: 'project' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
        syncBackIntercept(nav);
        return {
          ...nav,
          activeProjectId: id,
          activePhoto: null,
          historyCompareIndex: null,
          compareSplitMode: false,
          projectTasks: [],
          tasksLoading: true,
          photoActionTargetId: null,
        };
      });
      await get().refreshProjectTasks(id);
    },

    async refreshProjectTasks(projectId) {
      const pid = projectId ?? get().activeProjectId;
      if (!pid) return;
      try {
        const tasks = await accountClient.listProjectTasks(pid);
        set((s) => {
          const completedCount = tasks.filter((t) => t.status === 'completed').length;
          const pendingCount = tasks.filter((t) => t.status === 'queued' || t.status === 'running').length;
          const failedCount = tasks.filter((t) => t.status === 'failed').length;
          const coverThumbUrl = tasks.length > 0 ? tasks[0].thumbUrl : null;
          return {
            ...(s.activeProjectId === pid ? { projectTasks: tasks, tasksLoading: false } : {}),
            projects: s.projects.map((p) =>
              p.id === pid
                ? {
                    ...p,
                    taskCount: tasks.length,
                    completedCount,
                    pendingCount,
                    failedCount,
                    coverThumbUrl,
                  }
                : p
            ),
          };
        });
      } catch (err) {
        if (get().activeProjectId === pid) {
          set({ tasksLoading: false });
        }
        const msg = err instanceof Error ? err.message : '加载任务列表失败';
        if (!msg.includes('401')) {
          get().addToast('error', msg);
        }
      }
    },

    async importProjectPhotos(projectId, picked) {
      if (!picked.length) return;
      set({ importing: true });
      const BATCH_MAX_FILES = 5;
      const BATCH_MAX_BYTES = 35 * 1024 * 1024;
      const batches: Array<Array<{ blob: Blob; name: string }>> = [];
      let currentBatch: Array<{ blob: Blob; name: string }> = [];
      let currentBytes = 0;

      for (const item of picked) {
        const size = item.blob.size || 0;
        if (
          currentBatch.length > 0 &&
          (currentBatch.length >= BATCH_MAX_FILES || currentBytes + size > BATCH_MAX_BYTES)
        ) {
          batches.push(currentBatch);
          currentBatch = [];
          currentBytes = 0;
        }
        currentBatch.push({ blob: item.blob, name: item.name || 'photo.jpg' });
        currentBytes += size;
      }
      if (currentBatch.length > 0) batches.push(currentBatch);

      let createdCount = 0;
      const errors: Array<{ name: string; error: string }> = [];

      try {
        for (const batch of batches) {
          try {
            const res = await accountClient.uploadProjectTasks(projectId, batch);
            createdCount += res.tasks.length;
            if (res.errors.length > 0) {
              errors.push(...res.errors);
            }
          } catch (err) {
            const msg = err instanceof Error ? err.message : '上传失败';
            errors.push({ name: batch.map((b) => b.name).join(', '), error: msg });
          }
        }
      } finally {
        set({ importing: false });
      }

      if (createdCount > 0) {
        platform.haptic('success');
        get().addToast(
          'success',
          `已导入 ${createdCount} 张照片，正在自动排队分析`,
          3200
        );
        await get().refreshProjectTasks(projectId);
        void useAuthStore.getState().refreshMe();
      }
      if (errors.length > 0) {
        const firstErr = errors[0];
        get().addToast(
          'error',
          errors.length === 1
            ? `${firstErr.name}：${firstErr.error}`
            : `有 ${errors.length} 张照片导入失败（${firstErr.error}）`,
          4200
        );
      }
    },

    async openTask(taskId) {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      clarityAbort?.abort();
      clarityAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }

      try {
        const detail = await accountClient.getTask(taskId);
        const [proxyBlob, thumbBlob] = await Promise.all([
          fetchAuthorizedBlob(detail.proxyUrl),
          fetchAuthorizedBlob(detail.thumbUrl).catch(() => null),
        ]);

        const prev = get().activePhoto;
        if (prev) {
          revokeUrlSafe(prev.proxyUrl);
          revokeUrlSafe(prev.thumbUrl);
          revokeUrlSafe(prev.clarityProxyUrl);
          revokeUrlSafe(prev.clarityOriginalProxyUrl);
        }

        activeOriginalBlob = null;
        activeProxyBlob = proxyBlob;
        activeClarityBlob = null;
        activeAnalysisBlobCache = null;

        const proxyUrl = URL.createObjectURL(proxyBlob);
        const thumbUrl = URL.createObjectURL(thumbBlob ?? proxyBlob);
        const recipe = normalizeRecipe(detail.recipe);
        const hydrated = hydrateAiAssetsFromTask(detail);

        const createdTs = detail.createdAt ? Date.parse(detail.createdAt) || Date.now() : Date.now();
        const updatedTs = detail.updatedAt ? Date.parse(detail.updatedAt) || Date.now() : Date.now();

        const session: ActivePhotoSession = {
          id: detail.id,
          name: detail.name,
          width: detail.width || detail.proxyWidth || 1,
          height: detail.height || detail.proxyHeight || 1,
          proxyWidth: detail.proxyWidth || detail.width || 1,
          proxyHeight: detail.proxyHeight || detail.height || 1,
          mimeType: detail.mimeType || 'image/jpeg',
          proxyUrl,
          thumbUrl,
          createdAt: createdTs,
          updatedAt: updatedTs,
          stats: null,
          aiAssets: hydrated.aiAssets,
          mattingStatus: hydrated.mattingStatus,
          serverTaskId: detail.id,
          serverProjectId: detail.projectId,
          serverOriginalUrl: detail.originalUrl,
          autoRetouchPending: isUntouchedDefaultRecipe(recipe),
        };

        set(() => {
          const nav = { route: 'editor' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
          syncBackIntercept(nav);
          return {
            ...nav,
            activeProjectId: detail.projectId,
            activePhoto: session,
            history: createHistory(recipe, isUntouchedDefaultRecipe(recipe) ? '原图' : '已保存版本'),
            historyCompareIndex: null,
            compareSplitMode: false,
            comparingOriginal: false,
            zoom: 1,
            pan: { x: 0, y: 0 },
            backgroundSubTab: 'bokeh' as const,
            eraseMode: 'paint',
            eraseHasStrokes: false,
            aiTaskLoading: null,
            photoActionTargetId: null,
          };
        });

        // Compute image stats from thumbnail for adaptive presets
        void (async () => {
          try {
            const imgData = await blobToImageData(thumbBlob ?? proxyBlob);
            const stats = computeImageStats(imgData);
            if (stats && get().activePhoto?.id === detail.id) {
              set((s) =>
                s.activePhoto && s.activePhoto.id === detail.id
                  ? { activePhoto: { ...s.activePhoto, stats } }
                  : s
              );
            }
          } catch {
            /* non-fatal */
          }
        })();

        // Kick off PASS 0 auto clarity (only on low-res/soft <2200px server tasks) & recommendations
        void (async () => {
          if (healthCheckPromise) {
            await healthCheckPromise;
          }
          if (get().activePhoto?.id !== detail.id) return;
          if (
            get().serverFeatures.clarityEnhance &&
            Math.max(session.width, session.height) < 2200
          ) {
            await get().enhanceClarityCurrentPhoto({ mode: 'auto', silent: true });
          }
          if (get().activePhoto?.id !== detail.id) return;
          void get().fetchPresetRecommendations();
        })();

        // Poll server worker automatically if the task is still queued/running
        if (detail.status === 'queued' || detail.status === 'running') {
          const ctrl = new AbortController();
          portraitAbort = ctrl;
          void pollServerTaskUntilDone(detail.id, ctrl.signal);
        } else if (detail.status === 'idle') {
          void get().analyzeCurrentPhoto();
        }
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '打开图片任务失败');
      }
    },

    async deleteTask(taskId) {
      try {
        await accountClient.deleteTask(taskId);
        sharedPresetThumbRenderer.clearPhoto(taskId);
        const curProjectId = get().activeProjectId;
        set((s) => ({
          projectTasks: s.projectTasks.filter((t) => t.id !== taskId),
        }));
        if (get().activePhoto?.serverTaskId === taskId) {
          get().goHome();
        } else if (curProjectId) {
          void get().refreshProjectTasks(curProjectId);
        }
        void useAuthStore.getState().refreshMe();
        get().addToast('info', '已删除图片任务');
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '删除任务失败');
      }
    },

    async requeueTask(taskId) {
      try {
        const updated = await accountClient.requeueTaskAnalysis(taskId);
        set((s) => ({
          projectTasks: s.projectTasks.map((t) =>
            t.id === taskId
              ? {
                  ...t,
                  status: updated.status,
                  stage: updated.stage,
                  stageLabel: updated.stageLabel,
                  progress: updated.progress,
                  errorMessage: updated.errorMessage,
                }
              : t
          ),
        }));
        get().addToast('info', '已重新加入 AI 分析队列');
      } catch (err) {
        get().addToast('error', err instanceof Error ? err.message : '重新分析失败');
      }
    },

    // -----------------------------------------------------------------------
    // Library & Photo Lifecycle
    // -----------------------------------------------------------------------

    async loadLibrary() {
      try {
        const records = await photoStore.list();
        const prevMap = new Map(get().library.map((e) => [e.record.id, e.thumbUrl]));
        const entries: LibraryEntry[] = [];
        const keepIds = new Set<string>();
        for (const rec of records) {
          keepIds.add(rec.id);
          let thumbUrl = prevMap.get(rec.id) ?? null;
          if (!thumbUrl) {
            const thumbBlob = await photoStore.getBlob(rec.id, 'thumb');
            thumbUrl = thumbBlob ? URL.createObjectURL(thumbBlob) : null;
          }
          entries.push({ record: { ...rec, recipe: normalizeRecipe(rec.recipe) }, thumbUrl });
        }
        // Revoke stale URLs
        for (const [id, url] of prevMap.entries()) {
          if (!keepIds.has(id)) revokeUrlSafe(url);
        }
        set({ library: entries, libraryLoaded: true });
      } catch (err) {
        console.warn('[store] loadLibrary failed', err);
        set({ libraryLoaded: true });
      }
    },

    async importPhotos(picked) {
      if (!picked.length) return;
      set({ importing: true });
      const proxyLongEdge = computeProxyLongEdge(detectDeviceClass(), getMaxTextureSize());
      let firstImportedId: string | null = null;
      let failedCount = 0;
      let heicFailed = false;

      try {
        for (const item of picked) {
          try {
            const imported = await importImage(item.blob, proxyLongEdge);
            const id = makeId('photo');
            const now = Date.now();
            const record: PhotoRecord = {
              id,
              name: item.name || 'photo.jpg',
              width: imported.width,
              height: imported.height,
              proxyWidth: imported.proxy.width,
              proxyHeight: imported.proxy.height,
              mimeType: imported.mimeType,
              createdAt: now,
              updatedAt: now,
              recipe: createDefaultRecipe(),
            };
            await Promise.all([
              photoStore.put(record),
              photoStore.putBlob(id, 'original', imported.original),
              photoStore.putBlob(id, 'proxy', imported.proxy.blob),
              photoStore.putBlob(id, 'thumb', imported.thumb.blob),
            ]);
            const thumbUrl = URL.createObjectURL(imported.thumb.blob);
            set((s) => ({
              library: [{ record, thumbUrl }, ...s.library],
              libraryLoaded: true,
            }));
            if (!firstImportedId) firstImportedId = id;
          } catch (err) {
            failedCount++;
            if (err instanceof ImageDecodeError || isLikelyHeic(item.name, item.blob.type)) {
              heicFailed = true;
            }
          }
        }
      } finally {
        set({ importing: false });
      }

      if (failedCount > 0) {
        get().addToast(
          'error',
          heicFailed
            ? '当前浏览器暂不支持 HEIC 格式，请在相册中转换为 JPG/PNG 后导入'
            : `有 ${failedCount} 张照片无法解码，请确认图片格式正常`,
          4200
        );
      }

      if (firstImportedId) {
        platform.haptic('success');
        await get().openPhoto(firstImportedId);
      }
    },

    async openFreeTrialPhoto(picked) {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }

      set({ importing: true });
      const proxyLongEdge = computeProxyLongEdge(detectDeviceClass(), getMaxTextureSize());
      try {
        const imported = await importImage(picked.blob, proxyLongEdge);
        const id = makeId('free');
        const now = Date.now();

        const prev = get().activePhoto;
        if (prev) {
          revokeUrlSafe(prev.proxyUrl);
          revokeUrlSafe(prev.thumbUrl);
        }

        activeOriginalBlob = imported.original;
        activeProxyBlob = imported.proxy.blob;
        activeAnalysisBlobCache = null;

        const proxyUrl = URL.createObjectURL(imported.proxy.blob);
        const thumbUrl = URL.createObjectURL(imported.thumb.blob);
        const recipe = createDefaultRecipe();

        const session: ActivePhotoSession = {
          id,
          name: picked.name || 'photo.jpg',
          width: imported.width,
          height: imported.height,
          proxyWidth: imported.proxy.width,
          proxyHeight: imported.proxy.height,
          mimeType: imported.mimeType,
          proxyUrl,
          thumbUrl,
          createdAt: now,
          updatedAt: now,
          stats: null,
          aiAssets: createDefaultAiAssets(),
          mattingStatus: 'idle',
          freeTrial: true,
          autoRetouchPending: isUntouchedDefaultRecipe(recipe),
        };

        set(() => {
          const nav = { route: 'editor' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
          syncBackIntercept(nav);
          return {
            ...nav,
            activePhoto: session,
            history: createHistory(recipe),
            historyCompareIndex: null,
            compareSplitMode: false,
            comparingOriginal: false,
            zoom: 1,
            pan: { x: 0, y: 0 },
            backgroundSubTab: 'bokeh' as const,
            eraseMode: 'paint',
            eraseHasStrokes: false,
            aiTaskLoading: null,
          };
        });

        platform.haptic('success');

        // Compute image stats from thumbnail for adaptive presets
        void (async () => {
          try {
            const imgData = await blobToImageData(imported.thumb.blob);
            const stats = computeImageStats(imgData);
            if (stats && get().activePhoto?.id === id) {
              set((s) =>
                s.activePhoto && s.activePhoto.id === id
                  ? { activePhoto: { ...s.activePhoto, stats } }
                  : s
              );
            }
          } catch {
            /* non-fatal */
          }
        })();

        // Run PASS 0 auto clarity enhancement first on low-res/soft photos (<2200px), then portrait + preset analysis
        void (async () => {
          if (healthCheckPromise) {
            await healthCheckPromise;
          }
          if (get().activePhoto?.id !== id) return;
          if (
            get().serverFeatures.clarityEnhance &&
            Math.max(imported.width, imported.height) < 2200
          ) {
            await get().enhanceClarityCurrentPhoto({ mode: 'auto', silent: true });
          }
          if (get().activePhoto?.id !== id) return;
          void get().analyzeCurrentPhoto();
          void get().fetchPresetRecommendations();
        })();
      } catch (err) {
        const heic = err instanceof ImageDecodeError || isLikelyHeic(picked.name, picked.blob.type);
        get().addToast(
          'error',
          heic
            ? '当前浏览器暂不支持 HEIC 格式，请在相册中转换为 JPG/PNG 后导入'
            : '照片无法解码，请确认图片格式正常',
          4200
        );
      } finally {
        set({ importing: false });
      }
    },

    async openPhoto(id) {
      portraitAbort?.abort();
      mattingAbort?.abort();
      presetRecAbort?.abort();
      clarityAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      presetRecAbort = null;
      clarityAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }

      const record = await photoStore.get(id);
      if (!record) {
        get().addToast('error', '找不到该照片，可能已被移除');
        return;
      }
      const [proxyBlob, thumbBlob] = await Promise.all([
        photoStore.getBlob(id, 'proxy').then((b) => b ?? photoStore.getBlob(id, 'original')),
        photoStore.getBlob(id, 'thumb'),
      ]);
      if (!proxyBlob) {
        get().addToast('error', '照片数据已丢失，请重新导入');
        return;
      }

      const prev = get().activePhoto;
      if (prev) {
        revokeUrlSafe(prev.proxyUrl);
        revokeUrlSafe(prev.thumbUrl);
        revokeUrlSafe(prev.clarityProxyUrl);
        revokeUrlSafe(prev.clarityOriginalProxyUrl);
      }

      activeOriginalBlob = null;
      activeProxyBlob = proxyBlob;
      activeClarityBlob = null;
      activeAnalysisBlobCache = null;

      const proxyUrl = URL.createObjectURL(proxyBlob);
      const thumbUrl = URL.createObjectURL(thumbBlob ?? proxyBlob);
      const recipe = normalizeRecipe(record.recipe);

      const session: ActivePhotoSession = {
        id: record.id,
        name: record.name,
        width: record.width,
        height: record.height,
        proxyWidth: record.proxyWidth,
        proxyHeight: record.proxyHeight,
        mimeType: record.mimeType,
        proxyUrl,
        thumbUrl,
        createdAt: record.createdAt,
        updatedAt: record.updatedAt,
        stats: null,
        aiAssets: createDefaultAiAssets(),
        mattingStatus: 'idle',
        autoRetouchPending: isUntouchedDefaultRecipe(recipe),
      };

      set(() => {
        const nav = { route: 'editor' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
        syncBackIntercept(nav);
        return {
          ...nav,
          activePhoto: session,
          history: createHistory(recipe, isUntouchedDefaultRecipe(recipe) ? '原图' : '已保存版本'),
          historyCompareIndex: null,
          compareSplitMode: false,
          comparingOriginal: false,
          zoom: 1,
          pan: { x: 0, y: 0 },
          backgroundSubTab: 'bokeh' as const,
          eraseMode: 'paint',
          eraseHasStrokes: false,
          aiTaskLoading: null,
        };
      });

      // Compute image stats from 256px thumbnail for adaptive presets
      void (async () => {
        try {
          const imgData = await blobToImageData(thumbBlob ?? proxyBlob);
          const stats = computeImageStats(imgData);
          if (stats && get().activePhoto?.id === id) {
            set((s) =>
              s.activePhoto && s.activePhoto.id === id
                ? { activePhoto: { ...s.activePhoto, stats } }
                : s
            );
          }
        } catch {
          /* non-fatal */
        }
      })();

      // Kick off PASS 0 auto clarity (only for low-res/soft <2200px photos), then portrait & preset recommendations
      void (async () => {
        if (healthCheckPromise) {
          await healthCheckPromise;
        }
        if (get().activePhoto?.id !== id) return;
        if (
          get().serverFeatures.clarityEnhance &&
          Math.max(record.width, record.height) < 2200
        ) {
          await get().enhanceClarityCurrentPhoto({ mode: 'auto', silent: true });
        }
        if (get().activePhoto?.id !== id) return;
        void get().analyzeCurrentPhoto();
        void get().fetchPresetRecommendations();
      })();
    },

    async deletePhoto(id) {
      const entry = get().library.find((e) => e.record.id === id);
      if (entry) revokeUrlSafe(entry.thumbUrl);
      sharedPresetThumbRenderer.clearPhoto(id);
      await photoStore.delete(id).catch(() => {});
      set((s) => ({
        library: s.library.filter((e) => e.record.id !== id),
      }));
      if (get().activePhoto?.id === id) {
        get().goHome();
      }
      get().addToast('info', '已从最近编辑中移除');
    },

    // -----------------------------------------------------------------------
    // History & Recipe
    // -----------------------------------------------------------------------

    beginTransaction(mergeKey) {
      set((s) => ({
        history: historyBegin(s.history, undefined, mergeKey),
        ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
        ...(s.activePhoto?.autoRetouchPending
          ? { activePhoto: { ...s.activePhoto, autoRetouchPending: false } }
          : {}),
      }));
    },

    commitTransaction(label, mergeKey) {
      set((s) => {
        if (s.history.txBase === null) return s;
        const resolvedLabel =
          label ||
          s.history.txLabel ||
          (s.history.txBase !== s.history.present
            ? inferRecipeStepLabel(s.history.txBase, s.history.present)
            : undefined);
        const nextHistory = historyCommit(
          s.history,
          undefined,
          resolvedLabel,
          mergeKey,
          recipesEqual
        );
        return {
          history: nextHistory,
          activePhoto: syncPhotoClarityWithRecipe(s.activePhoto, nextHistory.present),
          ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
          ...reconcileCompareOnBranch(s.history, nextHistory, s.historyCompareIndex),
        };
      });
      schedulePersistRecipe();
    },

    undo() {
      if (!historyCanUndo(get().history)) return;
      platform.haptic('light');
      set((s) => {
        const nextHistory = historyUndo(s.history);
        return {
          history: nextHistory,
          activePhoto: syncPhotoClarityWithRecipe(s.activePhoto, nextHistory.present),
          ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
        };
      });
      schedulePersistRecipe();
    },

    redo() {
      if (!historyCanRedo(get().history)) return;
      platform.haptic('light');
      set((s) => {
        const nextHistory = historyRedo(s.history);
        return {
          history: nextHistory,
          activePhoto: syncPhotoClarityWithRecipe(s.activePhoto, nextHistory.present),
          ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
        };
      });
      schedulePersistRecipe();
    },

    canUndo() {
      return historyCanUndo(get().history);
    },

    canRedo() {
      return historyCanRedo(get().history);
    },

    setHistoryPanelOpen(open) {
      set({ historyPanelOpen: open });
    },

    toggleHistoryPanel() {
      set((s) => ({ historyPanelOpen: !s.historyPanelOpen }));
    },

    jumpToHistory(index) {
      set((s) => {
        let baseHistory = s.history;
        if (baseHistory.txBase !== null) {
          const resolvedLabel =
            baseHistory.txLabel ||
            (baseHistory.txBase !== baseHistory.present
              ? inferRecipeStepLabel(baseHistory.txBase, baseHistory.present)
              : undefined);
          baseHistory = historyCommit(baseHistory, undefined, resolvedLabel, undefined, recipesEqual);
        }
        const nextHistory = historyJumpTo(baseHistory, index);
        if (nextHistory === s.history) return s;
        return {
          history: nextHistory,
          activePhoto: syncPhotoClarityWithRecipe(s.activePhoto, nextHistory.present),
          ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
          ...reconcileCompareOnBranch(s.history, nextHistory, s.historyCompareIndex),
        };
      });
      schedulePersistRecipe();
    },

    toggleHistorySnapshot(index, name) {
      platform.haptic('selection');
      let nowPinned = false;
      set((s) => {
        const targetIdx = index ?? s.history.past.length;
        const nextHistory = historyTogglePinSnapshot(s.history, targetIdx, name);
        if (nextHistory === s.history) return s;
        const curIdx = nextHistory.past.length;
        const targetMeta =
          targetIdx < curIdx
            ? nextHistory.pastMeta?.[targetIdx]
            : targetIdx === curIdx
              ? nextHistory.presentMeta
              : nextHistory.futureMeta?.[targetIdx - curIdx - 1];
        nowPinned = Boolean(targetMeta?.pinned);
        return { history: nextHistory };
      });
      get().addToast('info', nowPinned ? '已保存为版本快照（不会被后续微调覆盖）' : '已取消快照标记');
    },

    setHistoryCompareIndex(index) {
      set((s) => {
        if (index === null) {
          return { historyCompareIndex: null, compareSplitMode: false };
        }
        const totalLen = s.history.past.length + 1 + s.history.future.length;
        if (index < 0 || index >= totalLen) return s;
        return { historyCompareIndex: index };
      });
    },

    setCompareSplitMode(split) {
      set((s) => {
        if (split && s.historyCompareIndex === null) {
          return { compareSplitMode: false };
        }
        return { compareSplitMode: split };
      });
    },

    mutateRecipe(mutator, record = true, label, mergeKey) {
      set((s) => {
        const next = produce(s.history.present, mutator);
        if (next === s.history.present) return s;
        const resolvedLabel =
          label ??
          (record && s.history.txBase === null
            ? inferRecipeStepLabel(s.history.present, next)
            : undefined);
        const nextHistory = historySetPresent(
          s.history,
          next,
          record,
          undefined,
          resolvedLabel,
          mergeKey,
          recipesEqual
        );
        const basePhoto = s.activePhoto?.autoRetouchPending
          ? { ...s.activePhoto, autoRetouchPending: false }
          : s.activePhoto;
        return {
          history: nextHistory,
          activePhoto: syncPhotoClarityWithRecipe(basePhoto, nextHistory.present),
          ...(s.comparingOriginal ? { comparingOriginal: false } : {}),
          ...reconcileCompareOnBranch(s.history, nextHistory, s.historyCompareIndex),
        };
      });
      if (get().history.txBase === null) {
        schedulePersistRecipe();
      }
    },

    resetRecipe() {
      get().mutateRecipe(() => createDefaultRecipe(), true, '重置全部调整');
      platform.haptic('medium');
      get().triggerEffectFeedback('已重置全部调整');
      get().addToast('info', '已重置全部调整');
    },

    // -----------------------------------------------------------------------
    // Presets
    // -----------------------------------------------------------------------

    selectPreset(presetId) {
      platform.haptic('selection');
      const photo = get().activePhoto;
      if (!presetId) {
        const curPreset = get().history.present.preset;
        const hasAnyPresetEffect =
          curPreset.id !== null ||
          Boolean(curPreset.appliedAiLut) ||
          Boolean(curPreset.appliedBw) ||
          Boolean(
            curPreset.appliedColor &&
              Object.values(curPreset.appliedColor).some((v) => typeof v === 'number' && Math.abs(v) > 1e-4)
          ) ||
          Boolean(
            curPreset.appliedBeauty &&
              Object.values(curPreset.appliedBeauty).some((v) => typeof v === 'number' && v !== 0)
          );
        if (!hasAnyPresetEffect) return;
        get().mutateRecipe(
          (draft) => {
            syncPresetSlidersToRecipe(draft, null, 0, photo?.stats);
          },
          true,
          '无预设',
          'preset'
        );
        get().triggerEffectFeedback('已清除调色预设');
        return;
      }
      const preset = resolvePresetForPhoto(presetId, photo);
      if (!preset) return;
      get().mutateRecipe(
        (draft) => {
          const same = draft.preset.id === preset.id;
          const defaultIntensity = preset.isDynamicAi ? 100 : 80;
          const targetIntensity = same ? draft.preset.intensity : defaultIntensity;
          syncPresetSlidersToRecipe(draft, preset, targetIntensity, photo?.stats);
        },
        true,
        preset.isDynamicAi ? `AI 推荐 · ${preset.name}` : `预设 · ${preset.name}`,
        'preset'
      );
      get().triggerEffectFeedback(`已应用 · ${preset.name}`);
    },

    setPresetIntensity(intensity) {
      const clamped = Math.max(0, Math.min(100, Math.round(intensity)));
      const photo = get().activePhoto;
      get().mutateRecipe(
        (draft) => {
          const preset = resolvePresetForPhoto(draft.preset.id, photo);
          if (!preset) {
            draft.preset.intensity = clamped;
            return;
          }
          syncPresetSlidersToRecipe(draft, preset, clamped, photo?.stats);
        },
        false,
        undefined,
        'preset'
      );
    },

    async fetchPresetRecommendations(force = false) {
      const photo = get().activePhoto;
      if (!photo) return;
      if (!force && (photo.presetRecStatus === 'loading' || photo.presetRecStatus === 'ready')) {
        return;
      }
      presetRecAbort?.abort();
      const ctrl = new AbortController();
      presetRecAbort = ctrl;

      set((s) =>
        s.activePhoto && s.activePhoto.id === photo.id
          ? { activePhoto: { ...s.activePhoto, presetRecStatus: 'loading' } }
          : s
      );

      try {
        const blob = await getAnalysisBlob(photo.id);
        if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;

        let res: Awaited<ReturnType<typeof aiClient.recommendPresets>> | null = null;
        const retryDelays = [700, 1400];
        for (let attempt = 0; attempt <= retryDelays.length; attempt++) {
          try {
            res = await aiClient.recommendPresets(blob, ctrl.signal);
            break;
          } catch (err) {
            if (isAbortError(err)) throw err;
            const status =
              typeof err === 'object' && err !== null && 'status' in err
                ? Number((err as { status?: unknown }).status)
                : 0;
            const retryable = (status === 503 || status === 429) && attempt < retryDelays.length;
            if (!retryable) throw err;
            await new Promise<void>((resolve) => {
              const t = setTimeout(resolve, retryDelays[attempt]);
              ctrl.signal.addEventListener(
                'abort',
                () => {
                  clearTimeout(t);
                  resolve();
                },
                { once: true }
              );
            });
            if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;
          }
        }
        if (!res || ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;

        const mappedPresets = (res.customPresets ?? []).map(mapRecommendedCustomPreset);
        set((s) =>
          s.activePhoto && s.activePhoto.id === photo.id
            ? {
                activePhoto: {
                  ...s.activePhoto,
                  presetRecStatus: 'ready',
                  sceneSummary: res.sceneSummary || null,
                  sceneTags: res.sceneTags ?? [],
                  aiRecommendedPresets: mappedPresets,
                  recommendedBuiltinIds: res.builtinRecommendations ?? [],
                },
              }
            : s
        );
        maybeApplyInitialAutoRetouch(photo.id);
      } catch (err) {
        if (isAbortError(err)) return;
        set((s) =>
          s.activePhoto && s.activePhoto.id === photo.id
            ? { activePhoto: { ...s.activePhoto, presetRecStatus: 'error' } }
            : s
        );
        maybeApplyInitialAutoRetouch(photo.id);
      }
    },

    // -----------------------------------------------------------------------
    // Beauty
    // -----------------------------------------------------------------------

    setBeautyToolValue(tool, value) {
      const recBeauty = get().activePhoto?.aiAssets.recommendedBeauty;
      get().mutateRecipe(
        (draft) => {
          applyBeautyTool(draft, tool, value, recBeauty);
          // If one-tap beauty overwrote untouched fields, clear stale preset beauty deltas for them
          // so switching presets or reverting to 原图 preserves the one-tap beauty values cleanly.
          if (tool.id === 'auto' && draft.preset.appliedBeauty) {
            const touched = new Set(draft.beautyAuto?.touched ?? []);
            for (const field of Object.keys(BEAUTY_BUNDLE)) {
              if (!touched.has(field)) {
                delete draft.preset.appliedBeauty[field as PresetBeautyKey];
              }
            }
          }
        },
        false,
        undefined,
        `beauty:${tool.id}`
      );
    },

    clearBeauty() {
      const present = get().history.present;
      const hasAppliedBeauty = Boolean(
        present.preset.appliedBeauty &&
          Object.values(present.preset.appliedBeauty).some((v) => v && v !== 0)
      );
      if (!isFaceBeautyActive(present) && (present.beautyAuto?.amount ?? 0) === 0 && !hasAppliedBeauty) {
        return;
      }
      platform.haptic('light');
      get().mutateRecipe(
        (draft) => {
          clearAllBeauty(draft);
        },
        true,
        '无美颜',
        'beauty:clear'
      );
      get().triggerEffectFeedback('已关闭美颜');
    },

    setBodyToolValue(tool, value) {
      get().mutateRecipe(
        (draft) => {
          applyBodyTool(draft, tool, value);
        },
        false,
        undefined,
        `body:${tool.id}`
      );
    },

    clearBodySculpt() {
      const present = get().history.present;
      if (!isBodySculptActive(present)) return;
      platform.haptic('light');
      get().mutateRecipe(
        (draft) => {
          clearAllBodySculpt(draft);
        },
        true,
        '无美体',
        'body:clear'
      );
      get().triggerEffectFeedback('已重置美体');
    },

    // -----------------------------------------------------------------------
    // Adjust & Pro
    // -----------------------------------------------------------------------

    setColorField(key, value, record = false) {
      get().mutateRecipe(
        (draft) => {
          (draft.color as unknown as Record<string, unknown>)[key] = value;
        },
        record,
        undefined,
        `color:${String(key)}`
      );
    },

    setCurvePoints(channel, points, record = false) {
      get().mutateRecipe(
        (draft) => {
          draft.color.curve[channel] = points;
        },
        record,
        undefined,
        `color:curve:${channel}`
      );
    },

    setHslValue(color, prop, value, record = false) {
      get().mutateRecipe(
        (draft) => {
          draft.color.hsl[color][prop] = Math.max(-100, Math.min(100, Math.round(value)));
        },
        record,
        undefined,
        `color:hsl:${color}:${prop}`
      );
    },

    resetProAdjust() {
      platform.haptic('light');
      get().mutateRecipe(
        (draft) => {
          draft.color.curve = {
            rgb: createDefaultCurve(),
            r: createDefaultCurve(),
            g: createDefaultCurve(),
            b: createDefaultCurve(),
          };
          draft.color.hsl = createDefaultHsl();
        },
        true,
        '重置专业调色'
      );
    },

    async runAutoColor(opts = {}) {
      const photo = get().activePhoto;
      if (!photo) return;
      set({ aiTaskLoading: 'autoColor' });
      try {
        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.runAutoColor(blob, undefined, opts.style);
        if (get().activePhoto?.id !== photo.id) return;
        const autoKeys: PresetNumericColorKey[] = [
          'temp',
          'tint',
          'exposure',
          'contrast',
          'highlights',
          'shadows',
          'whites',
          'blacks',
          'vibrance',
          'clarity',
        ];
        const label = res.sceneLabel?.trim();
        get().mutateRecipe(
          (draft) => {
            if (opts.resetPreset) {
              const preservedBeauty = draft.preset.appliedBeauty
                ? { ...draft.preset.appliedBeauty }
                : undefined;
              stripPresetColorFromRecipe(draft);
              draft.preset = {
                id: null,
                name: null,
                intensity: 0,
                scope: 'all',
                appliedBeauty: preservedBeauty,
              };
            } else if (draft.preset.appliedColor) {
              for (const k of autoKeys) {
                delete draft.preset.appliedColor[k];
              }
            }
            const def = createDefaultColorSettings();
            const nextAutoValues: Record<PresetNumericColorKey, number> = {
              temp: Math.round(res.temp ?? def.temp),
              tint: Math.round(res.tint ?? def.tint),
              exposure: Math.round((res.exposure ?? def.exposure) * 100) / 100,
              contrast: Math.round(res.contrast ?? def.contrast),
              highlights: Math.round(res.highlights ?? def.highlights),
              shadows: Math.round(res.shadows ?? def.shadows),
              whites: Math.round(res.whites ?? def.whites),
              blacks: Math.round(res.blacks ?? def.blacks),
              vibrance: Math.round(res.vibrance ?? def.vibrance),
              clarity: Math.round(res.clarity ?? def.clarity),
              brightness: def.brightness,
              dehaze: def.dehaze,
              saturation: def.saturation,
              sharpen: def.sharpen,
              grain: def.grain,
              vignette: def.vignette,
            };
            const recordedAutoColor: Partial<Record<PresetNumericColorKey, number>> = opts.resetPreset
              ? {}
              : { ...(draft.preset.appliedColor ?? {}) };
            for (const k of autoKeys) {
              const v = nextAutoValues[k];
              draft.color[k] = v;
              const deltaFromDefault = k === 'exposure' ? Math.round((v - def[k]) * 100) / 100 : v - def[k];
              if (Math.abs(deltaFromDefault) > 1e-4) {
                recordedAutoColor[k] = deltaFromDefault;
              } else {
                delete recordedAutoColor[k];
              }
            }
            draft.color.aiLutDataUrl = res.aiLutDataUrl ?? null;
            draft.color.aiLutIntensity = res.aiLutDataUrl ? 100 : 0;
            draft.preset.appliedColor = recordedAutoColor;
            draft.preset.appliedAiLut = res.aiLutDataUrl ? true : undefined;
          },
          true,
          label ? `AI 调色 · ${label}` : 'AI 一键调色'
        );
        platform.haptic('success');
        get().triggerEffectFeedback(label ? `AI 调色 · ${label}` : '已完成 AI 一键调色');
        get().addToast('success', label ? `已应用 AI 一键调色 · ${label}` : '已应用 AI 自动色彩优化');
      } catch (err) {
        if (!isAbortError(err)) {
          get().addToast('error', err instanceof Error ? err.message : '自动调整失败');
        }
      } finally {
        set((s) => (s.aiTaskLoading === 'autoColor' ? { aiTaskLoading: null } : s));
      }
    },

    async runAutoRetouch(opts = {}) {
      const photo = get().activePhoto;
      if (!photo) return;
      set((s) => ({
        aiTaskLoading: 'autoRetouch',
        ...(s.activePhoto && s.activePhoto.id === photo.id && s.activePhoto.autoRetouchPending
          ? { activePhoto: { ...s.activePhoto, autoRetouchPending: false } }
          : {}),
      }));
      try {
        // Ensure portrait analysis is running in parallel if it hasn't started yet
        if (photo.aiAssets.status === 'idle') {
          void get().analyzeCurrentPhoto();
        }

        // Wait briefly while portrait face detection or per-photo AI recommendations are finishing
        const waitStart = Date.now();
        while (
          get().activePhoto?.id === photo.id &&
          (get().activePhoto?.aiAssets.status === 'analyzing' ||
            (opts.style === undefined && get().activePhoto?.presetRecStatus === 'loading')) &&
          Date.now() - waitStart < 6000
        ) {
          await new Promise<void>((resolve) => setTimeout(resolve, 80));
        }

        const preCheckPhoto = get().activePhoto;
        if (!preCheckPhoto || preCheckPhoto.id !== photo.id) return;

        // Primary path: link AI 一键精修 directly to the #1 "最佳" AI color preset card so its card
        // highlights immediately, the intensity slider is live, and beauty stays orthogonal to color presets.
        const bestRecommended =
          opts.style === undefined && preCheckPhoto.presetRecStatus === 'ready'
            ? preCheckPhoto.aiRecommendedPresets?.[0]
            : undefined;
        if (bestRecommended) {
          const hasFace = (preCheckPhoto.aiAssets.faces?.length ?? 0) > 0;
          const autoBodyReady = shouldAutoEnableBodySculpt(preCheckPhoto.aiAssets);
          const stepLabel = `AI 一键精修 · ${bestRecommended.name}`;
          get().mutateRecipe(
            (draft) => {
              syncPresetSlidersToRecipe(draft, bestRecommended, 100, preCheckPhoto.stats);
              if (hasFace) {
                applyBeautyAuto(draft, DEFAULT_AUTO_AMOUNT, preCheckPhoto.aiAssets.recommendedBeauty);
              }
              if (autoBodyReady && !isBodySculptActive(draft)) {
                draft.bodyBg.body.autoShape = DEFAULT_AUTO_BODY_INITIAL;
              }
            },
            true,
            stepLabel
          );

          platform.haptic('success');
          if (hasFace && autoBodyReady) {
            get().triggerEffectFeedback(`AI 精修 · ${bestRecommended.name}`);
            get().addToast(
              'success',
              `已应用 AI 一键精修（${bestRecommended.name} + 自然美颜·智能美体）`
            );
          } else if (hasFace) {
            get().triggerEffectFeedback(`AI 精修 · ${bestRecommended.name}`);
            get().addToast(
              'success',
              `已应用 AI 一键精修（${bestRecommended.name} + 自然美颜）`
            );
          } else {
            get().triggerEffectFeedback(`AI 调色 · ${bestRecommended.name}`);
            get().addToast(
              'success',
              `未检测到人脸，已应用 AI 专属调色 · ${bestRecommended.name}`
            );
          }
          return;
        }

        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.runAutoColor(blob, undefined, opts.style);
        if (get().activePhoto?.id !== photo.id) return;

        // Re-check portrait analysis in case it started asynchronously right before runAutoColor
        const faceWaitStart = Date.now();
        while (
          get().activePhoto?.id === photo.id &&
          get().activePhoto?.aiAssets.status === 'analyzing' &&
          Date.now() - faceWaitStart < 6000
        ) {
          await new Promise<void>((resolve) => setTimeout(resolve, 80));
        }

        const latestPhoto = get().activePhoto;
        if (!latestPhoto || latestPhoto.id !== photo.id) return;
        const hasFace = (latestPhoto.aiAssets.faces?.length ?? 0) > 0;

        const autoKeys: PresetNumericColorKey[] = [
          'temp',
          'tint',
          'exposure',
          'contrast',
          'highlights',
          'shadows',
          'whites',
          'blacks',
          'vibrance',
          'clarity',
        ];
        const label = res.sceneLabel?.trim();
        const stepLabel = label ? `AI 一键精修 · ${label}` : 'AI 一键精修';

        get().mutateRecipe(
          (draft) => {
            if (opts.resetPreset) {
              const preservedBeauty = draft.preset.appliedBeauty
                ? { ...draft.preset.appliedBeauty }
                : undefined;
              stripPresetColorFromRecipe(draft);
              if (hasFace) {
                stripPresetBeautyFromRecipe(draft);
              }
              draft.preset = {
                id: null,
                name: null,
                intensity: 0,
                scope: 'all',
                appliedBeauty: hasFace ? undefined : preservedBeauty,
              };
            } else {
              if (draft.preset.appliedColor) {
                for (const k of autoKeys) {
                  delete draft.preset.appliedColor[k];
                }
              }
              if (hasFace && draft.preset.appliedBeauty) {
                const touched = new Set(draft.beautyAuto?.touched ?? []);
                for (const field of Object.keys(BEAUTY_BUNDLE)) {
                  if (!touched.has(field)) {
                    delete draft.preset.appliedBeauty[field as PresetBeautyKey];
                  }
                }
              }
            }

            const def = createDefaultColorSettings();
            const nextAutoValues: Record<PresetNumericColorKey, number> = {
              temp: Math.round(res.temp ?? def.temp),
              tint: Math.round(res.tint ?? def.tint),
              exposure: Math.round((res.exposure ?? def.exposure) * 100) / 100,
              contrast: Math.round(res.contrast ?? def.contrast),
              highlights: Math.round(res.highlights ?? def.highlights),
              shadows: Math.round(res.shadows ?? def.shadows),
              whites: Math.round(res.whites ?? def.whites),
              blacks: Math.round(res.blacks ?? def.blacks),
              vibrance: Math.round(res.vibrance ?? def.vibrance),
              clarity: Math.round(res.clarity ?? def.clarity),
              brightness: def.brightness,
              dehaze: def.dehaze,
              saturation: def.saturation,
              sharpen: def.sharpen,
              grain: def.grain,
              vignette: def.vignette,
            };
            const recordedAutoColor: Partial<Record<PresetNumericColorKey, number>> = opts.resetPreset
              ? {}
              : { ...(draft.preset.appliedColor ?? {}) };
            for (const k of autoKeys) {
              const v = nextAutoValues[k];
              draft.color[k] = v;
              const deltaFromDefault = k === 'exposure' ? Math.round((v - def[k]) * 100) / 100 : v - def[k];
              if (Math.abs(deltaFromDefault) > 1e-4) {
                recordedAutoColor[k] = deltaFromDefault;
              } else {
                delete recordedAutoColor[k];
              }
            }
            draft.color.aiLutDataUrl = res.aiLutDataUrl ?? null;
            draft.color.aiLutIntensity = res.aiLutDataUrl ? 100 : 0;
            draft.preset.appliedColor = recordedAutoColor;
            draft.preset.appliedAiLut = res.aiLutDataUrl ? true : undefined;

            if (hasFace) {
              applyBeautyAuto(draft, DEFAULT_AUTO_AMOUNT, latestPhoto.aiAssets.recommendedBeauty);
            }
            if (shouldAutoEnableBodySculpt(latestPhoto.aiAssets) && !isBodySculptActive(draft)) {
              draft.bodyBg.body.autoShape = DEFAULT_AUTO_BODY_INITIAL;
            }
          },
          true,
          stepLabel
        );

        platform.haptic('success');
        if (hasFace) {
          get().triggerEffectFeedback(label ? `AI 精修 · ${label}` : '已完成 AI 一键精修');
          get().addToast(
            'success',
            label
              ? `已应用 AI 一键精修（调色 + 自然美颜）· ${label}`
              : '已应用 AI 一键精修（调色 + 自然美颜）'
          );
        } else {
          get().triggerEffectFeedback(label ? `AI 调色 · ${label}` : '已完成 AI 智能调色');
          get().addToast(
            'success',
            label
              ? `未检测到人脸，已应用 AI 智能调色 · ${label}`
              : '未检测到人脸，已应用 AI 智能调色'
          );
        }
      } catch (err) {
        if (!isAbortError(err)) {
          get().addToast('error', err instanceof Error ? err.message : 'AI 一键精修失败');
        }
      } finally {
        set((s) => (s.aiTaskLoading === 'autoRetouch' ? { aiTaskLoading: null } : s));
      }
    },

    // -----------------------------------------------------------------------
    // Background (虚化 / 消除 / 换底) — strictly on-demand matting
    // -----------------------------------------------------------------------

    setBackgroundMode(mode, extra) {
      platform.haptic('selection');
      const previewBg: BackgroundSettings = {
        ...get().history.present.bodyBg.background,
        mode,
        ...(mode === 'original' ? { presetBgId: null, customBgUrl: null } : {}),
        ...(mode === 'solid' || mode === 'preset' ? { bokehBlur: 0 } : {}),
        ...(extra ?? {}),
      };
      const desc = describeBackgroundSource(previewBg);
      const stepLabel = mode === 'original' ? '还原原图背景' : `换底 · ${desc}`;
      get().mutateRecipe(
        (draft) => {
          draft.bodyBg.background.mode = mode;
          if (mode === 'original') {
            draft.bodyBg.background.presetBgId = null;
            draft.bodyBg.background.customBgUrl = null;
          } else if (mode === 'solid' || mode === 'preset') {
            // Flat solid / studio gradient backdrops should not inherit accidental bokeh blur
            draft.bodyBg.background.bokehBlur = 0;
          }
          if (extra) {
            Object.assign(draft.bodyBg.background, extra);
          }
        },
        true,
        stepLabel,
        'bg:replace'
      );
      if (mode !== 'original') {
        void get().ensureMatting(false);
      }
      get().triggerEffectFeedback(mode === 'original' ? '已还原原图背景' : `已切换 · ${desc}`);
    },

    setBackgroundParam(key, value, record = false) {
      const mergeKey =
        key === 'bokehBlur'
          ? 'bg:bokeh'
          : key === 'edgeFeather'
            ? 'bg:feather'
            : `bg:${String(key)}`;
      const label =
        record && key === 'bokehBlur'
          ? Number(value) > 0
            ? `背景虚化 ${Math.round(Number(value))}`
            : '关闭背景虚化'
          : record && key === 'edgeFeather'
            ? `边缘柔化 ${Math.round(Number(value))}`
            : undefined;
      get().mutateRecipe(
        (draft) => {
          (draft.bodyBg.background as unknown as Record<string, unknown>)[key] = value;
        },
        record,
        label,
        mergeKey
      );
      if (key === 'bokehBlur' && Number(value) > 0) {
        void get().ensureMatting(false);
      }
    },

    async pickCustomBackground() {
      const picked = await platform.pickImages({ multiple: false, source: 'gallery' });
      if (!picked.length) return;
      try {
        const decoded = await decodeImage(picked[0].blob);
        let dataUrl: string;
        try {
          const resized = await resizeToBlob(decoded, 1920, 'image/jpeg', 0.9);
          dataUrl = await blobToDataUrl(resized.blob);
        } finally {
          releaseDecoded(decoded);
        }
        get().setBackgroundMode('custom', { customBgUrl: dataUrl, presetBgId: null });
        platform.haptic('success');
      } catch {
        get().addToast('error', '无法加载所选背景图，请选择 JPG 或 PNG 图片');
      }
    },

    async ensureMatting(force = false) {
      const photo = get().activePhoto;
      if (!photo) return;
      if (!force && (photo.mattingStatus === 'ready' || photo.mattingStatus === 'loading')) {
        return;
      }
      mattingAbort?.abort();
      const ctrl = new AbortController();
      mattingAbort = ctrl;

      set((s) =>
        s.activePhoto && s.activePhoto.id === photo.id
          ? {
              activePhoto: { ...s.activePhoto, mattingStatus: 'loading', mattingError: undefined },
              aiTaskLoading: 'matting',
            }
          : s
      );

      try {
        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.runMatting(blob, ctrl.signal, photo.serverTaskId);
        if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;
        set((s) => {
          if (!s.activePhoto || s.activePhoto.id !== photo.id) return s;
          return {
            activePhoto: {
              ...s.activePhoto,
              mattingStatus: 'ready',
              mattingError: undefined,
              aiAssets: {
                ...s.activePhoto.aiAssets,
                alphaMatteUrl: res.alphaMatteUrl,
                decontaminatedFgUrl: res.decontaminatedFgUrl,
              },
            },
            aiTaskLoading: s.aiTaskLoading === 'matting' ? null : s.aiTaskLoading,
          };
        });
      } catch (err) {
        if (isAbortError(err)) return;
        const msg = err instanceof Error ? err.message : '人像抠图失败';
        set((s) =>
          s.activePhoto && s.activePhoto.id === photo.id
            ? {
                activePhoto: { ...s.activePhoto, mattingStatus: 'error', mattingError: msg },
                aiTaskLoading: s.aiTaskLoading === 'matting' ? null : s.aiTaskLoading,
              }
            : s
        );
        get().addToast('error', msg);
      }
    },

    // -----------------------------------------------------------------------
    // Erase / Inpaint (nested under 背景 → 消除; never triggers matting)
    // -----------------------------------------------------------------------

    setEraseMode(mode) {
      platform.haptic('selection');
      set({ eraseMode: mode });
    },

    setEraseBrushSize(size) {
      set({ eraseBrushSize: Math.max(8, Math.min(100, Math.round(size))) });
    },

    setEraseHasStrokes(has) {
      set({ eraseHasStrokes: has });
    },

    requestClearEraseStrokes() {
      set((s) => ({
        eraseClearSeq: s.eraseClearSeq + 1,
        eraseHasStrokes: false,
        eraseSelectedIds: [],
      }));
    },

    async detectEraseClutter(force = false) {
      const photo = get().activePhoto;
      if (!photo) return;
      if (!force && get().eraseCandidatesPhotoId === photo.id && !get().eraseDetecting) {
        return;
      }
      if (get().eraseDetecting) return;
      set({
        eraseDetecting: true,
        ...(get().eraseCandidatesPhotoId !== photo.id
          ? { eraseCandidates: [], eraseSelectedIds: [] }
          : {}),
      });
      try {
        const prevResultUrl = get().history.present.manual.inpaintResultUrl;
        const srcBlob = prevResultUrl
          ? await urlToBlob(prevResultUrl).catch(() => getAnalysisBlob(photo.id))
          : await getAnalysisBlob(photo.id);
        const res = await aiClient.detectEraseClutter(srcBlob);
        if (get().activePhoto?.id !== photo.id) return;
        const candidates = res.candidates || [];
        const autoSelected = candidates.filter((c) => c.recommendedRemove).map((c) => c.id);
        set({
          eraseCandidatesPhotoId: photo.id,
          eraseCandidates: candidates,
          eraseSelectedIds: autoSelected,
          eraseDetecting: false,
        });
      } catch {
        if (get().activePhoto?.id === photo.id) {
          set({ eraseCandidatesPhotoId: photo.id, eraseDetecting: false });
        }
      }
    },

    toggleEraseCandidate(id) {
      platform.haptic('selection');
      set((s) => {
        const exists = s.eraseSelectedIds.includes(id);
        return {
          eraseSelectedIds: exists
            ? s.eraseSelectedIds.filter((x) => x !== id)
            : [...s.eraseSelectedIds, id],
        };
      });
    },

    selectAllRemovableCandidates() {
      platform.haptic('selection');
      set((s) => ({
        eraseSelectedIds: s.eraseCandidates.filter((c) => c.recommendedRemove).map((c) => c.id),
      }));
    },

    clearEraseCandidateSelection() {
      set({ eraseSelectedIds: [] });
    },

    async runInpaint(maskBlob, maskDataUrl, protectMask) {
      const photo = get().activePhoto;
      if (!photo) return false;
      set({ aiTaskLoading: 'inpaint' });
      try {
        const prevResultUrl = get().history.present.manual.inpaintResultUrl;
        const prevMaskUrl = get().history.present.manual.inpaintMaskDataUrl;

        // Fast path for cloud project tasks: avoid re-uploading 5MB+ original over public network when
        // the server already has the original image or previous task inpaint artifact on local NVMe.
        let res: Awaited<ReturnType<typeof aiClient.runInpaint>>;
        const serverTaskId = photo.serverTaskId;
        const aiArtifactMatch =
          serverTaskId && prevResultUrl
            ? prevResultUrl.match(/\/api\/tasks\/([^/]+)\/ai\/([^/?#]+)/)
            : null;
        if (serverTaskId && !prevResultUrl) {
          res = await aiClient.runInpaint(null, maskBlob, undefined, serverTaskId, undefined, protectMask);
        } else if (
          serverTaskId &&
          aiArtifactMatch &&
          decodeURIComponent(aiArtifactMatch[1]) === serverTaskId
        ) {
          res = await aiClient.runInpaint(
            null,
            maskBlob,
            undefined,
            serverTaskId,
            decodeURIComponent(aiArtifactMatch[2]),
            protectMask
          );
        } else {
          // Fallback for guest/local photos or non-task cache URLs: feed full-res original/proxy blob
          const srcBlob = prevResultUrl
            ? await urlToBlob(prevResultUrl).catch(() => activeOriginalBlob ?? activeProxyBlob ?? getAnalysisBlob(photo.id))
            : activeOriginalBlob ?? activeProxyBlob ?? (await getAnalysisBlob(photo.id));
          res = await aiClient.runInpaint(srcBlob, maskBlob, undefined, serverTaskId, undefined, protectMask);
        }
        if (get().activePhoto?.id !== photo.id) return false;

        // Prefer the backend's exact dilated + closed + feathered effective alpha mask so WebGL
        // compositing never clips away bokeh-halo dilation or creates jagged silhouette outlines!
        const nextMask = res.effectiveMaskUrl ?? maskDataUrl;
        const mergedMask = await mergeCumulativeMask(prevMaskUrl, nextMask);
        get().mutateRecipe(
          (draft) => {
            draft.manual.inpaintResultUrl = res.resultUrl;
            draft.manual.inpaintMaskDataUrl = mergedMask;
          },
          true,
          'AI 智能消除'
        );
        set((s) => ({
          eraseClearSeq: s.eraseClearSeq + 1,
          eraseHasStrokes: false,
          eraseSelectedIds: [],
          eraseCandidatesPhotoId: null,
          eraseCandidates: [],
        }));
        platform.haptic('success');
        get().triggerEffectFeedback('AI 消除完成');
        get().addToast('success', '消除完成');
        return true;
      } catch (err) {
        if (!isAbortError(err)) {
          get().addToast('error', err instanceof Error ? err.message : '消除失败，请重试');
        }
        return false;
      } finally {
        set((s) => (s.aiTaskLoading === 'inpaint' ? { aiTaskLoading: null } : s));
      }
    },

    clearInpaintResult() {
      platform.haptic('light');
      get().mutateRecipe(
        (draft) => {
          draft.manual.inpaintResultUrl = null;
          draft.manual.inpaintMaskDataUrl = null;
        },
        true,
        '清除消除结果'
      );
      set({ eraseCandidatesPhotoId: null, eraseCandidates: [], eraseSelectedIds: [] });
      get().triggerEffectFeedback('已清除消除结果');
    },

    // -----------------------------------------------------------------------
    // Viewport & AI Portrait Analysis
    // -----------------------------------------------------------------------

    setComparingOriginal(v) {
      set({ comparingOriginal: v });
    },

    setZoomPan(zoom, pan) {
      set({ zoom: Math.max(1, Math.min(6, zoom)), pan });
    },

    resetView() {
      set({ zoom: 1, pan: { x: 0, y: 0 } });
    },

    setWebglContextLost(lost) {
      set({ webglContextLost: lost });
    },

    triggerEffectFeedback(label) {
      set({ effectFeedback: { seq: ++effectFeedbackSeq, label } });
    },

    async analyzeCurrentPhoto(opts = {}) {
      const photo = get().activePhoto;
      if (!photo) return;
      if (!opts.force && photo.aiAssets.status === 'ready') {
        return;
      }

      portraitAbort?.abort();
      const ctrl = new AbortController();
      portraitAbort = ctrl;

      set((s) =>
        s.activePhoto && s.activePhoto.id === photo.id
          ? {
              activePhoto: {
                ...s.activePhoto,
                aiAssets: {
                  ...s.activePhoto.aiAssets,
                  status: 'analyzing',
                  errorMessage: undefined,
                  progressPct: 8,
                  progressLabel: '正在准备人像分析…',
                },
              },
            }
          : s
      );

      try {
        if (photo.serverTaskId) {
          await accountClient.requeueTaskAnalysis(photo.serverTaskId);
          if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;
          await pollServerTaskUntilDone(photo.serverTaskId, ctrl.signal);
          return;
        }
        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.analyzePortrait(blob, {
          signal: ctrl.signal,
          onProgress: (info) => {
            if (ctrl.signal.aborted) return;
            set((s) =>
              s.activePhoto && s.activePhoto.id === photo.id
                ? {
                    activePhoto: {
                      ...s.activePhoto,
                      aiAssets: {
                        ...s.activePhoto.aiAssets,
                        progressPct: info.progress,
                        progressStage: info.stage,
                        progressLabel: info.stageLabel,
                        progressElapsedMs: info.elapsedMs,
                      },
                    },
                  }
                : s
            );
          },
        });
        if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return;

        const mapped = analysisToAssets(res);
        set((s) => {
          if (!s.activePhoto || s.activePhoto.id !== photo.id) return s;
          return {
            activePhoto: {
              ...s.activePhoto,
              aiAssets: {
                ...s.activePhoto.aiAssets,
                ...mapped,
                // Preserve lazily computed matting if it already completed
                alphaMatteUrl: s.activePhoto.aiAssets.alphaMatteUrl,
                decontaminatedFgUrl: s.activePhoto.aiAssets.decontaminatedFgUrl,
                status: 'ready',
                progressPct: 100,
                errorMessage: undefined,
              },
            },
          };
        });
        maybeApplyInitialAutoRetouch(photo.id);
      } catch (err) {
        if (isAbortError(err)) return;
        const msg = err instanceof Error ? err.message : '人像分析失败';
        set((s) =>
          s.activePhoto && s.activePhoto.id === photo.id
            ? {
                activePhoto: {
                  ...s.activePhoto,
                  aiAssets: {
                    ...s.activePhoto.aiAssets,
                    status: 'error',
                    errorMessage: msg,
                  },
                },
              }
            : s
        );
        maybeApplyInitialAutoRetouch(photo.id);
      }
    },

    async enhanceClarityCurrentPhoto(opts = {}) {
      const photo = get().activePhoto;
      if (!photo) return false;
      const mode = opts.mode ?? 'auto';
      const silent = Boolean(opts.silent);

      clarityAbort?.abort();
      const ctrl = new AbortController();
      clarityAbort = ctrl;

      set((s) =>
        s.activePhoto && s.activePhoto.id === photo.id
          ? {
              activePhoto: { ...s.activePhoto, clarityStatus: 'loading' },
              aiTaskLoading: silent ? s.aiTaskLoading : 'clarity',
            }
          : s
      );

      try {
        // Send original (un-enhanced) blob so backend evaluates true native resolution & sharpness
        let srcBlob: Blob | null = null;
        if (photo.freeTrial) {
          srcBlob = activeOriginalBlob ?? activeProxyBlob;
        } else if (photo.serverOriginalUrl) {
          srcBlob = activeProxyBlob;
        } else {
          srcBlob = (await photoStore.getBlob(photo.id, 'original')) ?? activeProxyBlob;
        }
        if (!srcBlob) {
          throw new Error('当前图片数据不可用');
        }

        const res = await aiClient.enhanceClarity(srcBlob, {
          mode,
          faceBlend: 0.8,
          taskId: photo.serverTaskId,
          signal: ctrl.signal,
        });

        if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return false;

        if (!res.applied || !res.resultUrl) {
          set((s) =>
            s.activePhoto && s.activePhoto.id === photo.id
              ? {
                  activePhoto: { ...s.activePhoto, clarityStatus: 'skipped' },
                  aiTaskLoading: s.aiTaskLoading === 'clarity' ? null : s.aiTaskLoading,
                }
              : s
          );
          if (!silent) {
            get().addToast('info', '当前照片已足够高清锐利，无需超清增强');
          }
          return false;
        }

        const enhancedBlob = await fetchAuthorizedBlob(res.resultUrl);
        if (ctrl.signal.aborted || get().activePhoto?.id !== photo.id) return false;

        const enhancedUrl = URL.createObjectURL(enhancedBlob);
        activeClarityBlob = enhancedBlob;
        activeProxyBlob = enhancedBlob;
        activeAnalysisBlobCache = null;

        set((s) => {
          if (!s.activePhoto || s.activePhoto.id !== photo.id) {
            revokeUrlSafe(enhancedUrl);
            return s;
          }
          const origProxyUrl = s.activePhoto.clarityOriginalProxyUrl ?? s.activePhoto.proxyUrl;
          const origW = s.activePhoto.clarityOriginalWidth ?? s.activePhoto.width;
          const origH = s.activePhoto.clarityOriginalHeight ?? s.activePhoto.height;
          if (s.activePhoto.clarityProxyUrl && s.activePhoto.clarityProxyUrl !== enhancedUrl) {
            revokeUrlSafe(s.activePhoto.clarityProxyUrl);
          }
          return {
            activePhoto: {
              ...s.activePhoto,
              proxyUrl: enhancedUrl,
              width: res.outputWidth,
              height: res.outputHeight,
              proxyWidth: res.outputWidth,
              proxyHeight: res.outputHeight,
              clarityStatus: 'applied',
              clarityEnabled: true,
              clarityProxyUrl: enhancedUrl,
              clarityWidth: res.outputWidth,
              clarityHeight: res.outputHeight,
              clarityScale: res.scale,
              clarityOriginalProxyUrl: origProxyUrl,
              clarityOriginalWidth: origW,
              clarityOriginalHeight: origH,
            },
            aiTaskLoading: s.aiTaskLoading === 'clarity' ? null : s.aiTaskLoading,
          };
        });

        const scaleTag = res.scale > 1 ? ` ${res.scale}×` : '';
        // When triggered manually (or if initial auto-retouch isn't pending to fold it into Step 1),
        // record AI 超清 directly into the history timeline so it can be undone/compared!
        const curPhotoAfter = get().activePhoto;
        if (!silent || !curPhotoAfter?.autoRetouchPending) {
          get().mutateRecipe(
            (draft) => {
              draft.bodyBg.enhance.clarityEnabled = true;
            },
            true,
            `开启 AI 超清${scaleTag}`,
            'clarity'
          );
        }

        const dimNote =
          res.scale > 1
            ? `（${res.inputWidth}×${res.inputHeight} → ${res.outputWidth}×${res.outputHeight}）`
            : '（人像锐度增强）';
        get().triggerEffectFeedback(`AI 超清${scaleTag}`);
        get().addToast(
          'success',
          `${silent ? '已自动应用' : '已完成'} AI 超清画质增强${dimNote}`
        );
        return true;
      } catch (err) {
        if (isAbortError(err)) return false;
        set((s) =>
          s.activePhoto && s.activePhoto.id === photo.id
            ? {
                activePhoto: { ...s.activePhoto, clarityStatus: 'error' },
                aiTaskLoading: s.aiTaskLoading === 'clarity' ? null : s.aiTaskLoading,
              }
            : s
        );
        if (!silent) {
          get().addToast('error', err instanceof Error ? err.message : 'AI 超清增强失败');
        }
        return false;
      }
    },

    async toggleClarityEnhance() {
      const photo = get().activePhoto;
      if (!photo) return;
      if (photo.clarityStatus === 'loading') return;

      // Instant zero-cost toggle if already generated for this photo (recorded in history!)
      if (photo.clarityProxyUrl && photo.clarityOriginalProxyUrl) {
        const nextEnabled = !photo.clarityEnabled;
        const scaleTag = (photo.clarityScale ?? 1) > 1 ? ` ${photo.clarityScale}×` : '';
        get().mutateRecipe(
          (draft) => {
            draft.bodyBg.enhance.clarityEnabled = nextEnabled;
          },
          true,
          nextEnabled ? `开启 AI 超清${scaleTag}` : '关闭 AI 超清',
          'clarity'
        );
        platform.haptic('selection');
        get().addToast('info', nextEnabled ? '已开启 AI 超清画质' : '已切回原始清晰度');
        return;
      }

      if (!get().serverFeatures.clarityEnhance) {
        get().addToast('warning', '当前暂未开启 AI 超清功能');
        return;
      }
      await get().enhanceClarityCurrentPhoto({ mode: 'force', silent: false });
    },

    // -----------------------------------------------------------------------
    // Server health
    // -----------------------------------------------------------------------

    async checkBackendHealth() {
      if (healthCheckPromise) return healthCheckPromise;
      set({ backendStatus: 'checking' });
      const run = (async () => {
        try {
          const res = await aiClient.checkHealth();
          set({
            backendStatus: 'online',
            backendInfo: res,
            serverFeatures: {
              clarityEnhance: Boolean(res.features?.clarityEnhance),
              proSculptFlow: Boolean(res.features?.proSculptFlow),
              proClutterSeg: Boolean(res.features?.proClutterSeg),
              proEraseDiff: Boolean(res.features?.proEraseDiff),
            },
          });
          return true;
        } catch {
          set({
            backendStatus: 'offline',
            backendInfo: null,
            serverFeatures: {
              clarityEnhance: false,
              proSculptFlow: false,
              proClutterSeg: false,
              proEraseDiff: false,
            },
          });
          return false;
        }
      })();
      healthCheckPromise = run;
      void run.finally(() => {
        if (healthCheckPromise === run) {
          healthCheckPromise = null;
        }
      });
      return run;
    },

    // -----------------------------------------------------------------------
    // Export helpers
    // -----------------------------------------------------------------------

    async getActiveOriginalBlob() {
      const photo = get().activePhoto;
      if (!photo) return null;
      if (photo.clarityEnabled && activeClarityBlob) {
        return activeClarityBlob;
      }
      if (photo.freeTrial) {
        return activeOriginalBlob ?? activeProxyBlob;
      }
      if (photo.serverOriginalUrl) {
        let lastErr: unknown = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            return await fetchAuthorizedBlob(photo.serverOriginalUrl);
          } catch (err) {
            lastErr = err;
            if (attempt === 0) {
              await new Promise<void>((resolve) => setTimeout(resolve, 450));
            }
          }
        }
        throw new Error(
          lastErr instanceof Error && lastErr.message
            ? `原图下载失败（${lastErr.message}），请重试导出`
            : '原图下载失败，请检查网络后重试导出'
        );
      }
      return (await photoStore.getBlob(photo.id, 'original')) ?? activeProxyBlob;
    },

    // -----------------------------------------------------------------------
    // Toasts
    // -----------------------------------------------------------------------

    addToast(type, message, durationMs = 2600) {
      const id = `toast_${++toastSeq}`;
      set((s) => ({ toasts: [...s.toasts.slice(-2), { id, type, message, durationMs }] }));
      if (durationMs > 0) {
        setTimeout(() => {
          get().dismissToast(id);
        }, durationMs);
      }
    },

    dismissToast(id) {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    },
  };
});

registerAccountResetHook(() => {
  useEditorStore.getState().resetAccountWorkspace();
});

/** Helper for test resets between runs. */
export function resetStoreInternals(): void {
  portraitAbort?.abort();
  mattingAbort?.abort();
  presetRecAbort?.abort();
  portraitAbort = null;
  mattingAbort = null;
  presetRecAbort = null;
  if (saveTimer !== null) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  activeOriginalBlob = null;
  activeProxyBlob = null;
  activeAnalysisBlobCache = null;
}
