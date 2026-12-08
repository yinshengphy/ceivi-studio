import { produce } from 'immer';
import { create } from 'zustand';
import { aiClient, analysisToAssets, isAbortError } from '../api/aiClient';
import { getApiBase, setApiBase } from '../api/config';
import {
  DEFAULT_TAB,
  isAtRoot,
  resolveBack,
  type EditorTab,
  type SheetId,
} from '../app/backNav';
import {
  applyBeautyTool,
  type BeautyTool,
} from '../features/beauty/beautyModel';
import {
  computeImageStats,
  findPreset,
  type ImageStatsLike,
} from '../features/presets/presetApi';
import { sharedPresetThumbRenderer } from '../features/presets/thumbnailRenderer';
import {
  aspectRatioValue,
  cropForAspect,
  effectiveCrop,
  fitCropToRotation,
  frameSize,
  mirrorCropH,
  normalizeQuarterTurns,
  rotateCropClockwise,
  swapAspectId,
} from '../lib/geometry';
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
  type ColorSettings,
  type CropRect,
  type CurveChannel,
  type CurvePoint,
  type EditRecipe,
  type GeometrySettings,
  type HealthResponse,
  type HslColor,
  type PhotoAiAssets,
  type ToastItem,
} from '../types/recipe';
import {
  beginTransaction as historyBegin,
  canRedo as historyCanRedo,
  canUndo as historyCanUndo,
  commitTransaction as historyCommit,
  createHistory,
  redo as historyRedo,
  setPresent as historySetPresent,
  undo as historyUndo,
  type History,
} from './history';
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
  deepRetouchApplied: boolean;
}

export type AiTaskKind = null | 'autoColor' | 'inpaint' | 'matting' | 'deepRetouch';

interface EditorStoreState {
  // Navigation & sheets
  route: 'home' | 'editor';
  activeTab: EditorTab;
  sheets: SheetId[];
  photoActionTargetId: string | null;

  // Library ("最近编辑")
  library: LibraryEntry[];
  libraryLoaded: boolean;
  importing: boolean;

  // Active editing session
  activePhoto: ActivePhotoSession | null;
  history: History<EditRecipe>;

  // Viewport transient state
  comparingOriginal: boolean;
  zoom: number;
  pan: { x: number; y: number };

  // Erase tool transient UI state
  eraseMode: 'paint' | 'eraser';
  eraseBrushSize: number;
  eraseHasStrokes: boolean;
  eraseClearSeq: number;

  // Backend / server state
  apiBase: string;
  backendStatus: 'checking' | 'online' | 'offline';
  backendInfo: HealthResponse | null;
  serverFeatures: {
    deepRetouch: boolean;
  };
  aiTaskLoading: AiTaskKind;
  webglContextLost: boolean;

  // Notifications
  toasts: ToastItem[];

  // Actions: Navigation & sheets
  openSheet: (sheet: SheetId, photoTargetId?: string | null) => void;
  closeSheet: (sheet?: SheetId) => void;
  setActiveTab: (tab: EditorTab) => void;
  goHome: () => void;
  handleBack: () => boolean;

  // Actions: Library & photo lifecycle
  loadLibrary: () => Promise<void>;
  importPhotos: (picked: PickedImage[]) => Promise<void>;
  openPhoto: (id: string) => Promise<void>;
  deletePhoto: (id: string) => Promise<void>;

  // Actions: History & recipe mutations
  beginTransaction: () => void;
  commitTransaction: () => void;
  undo: () => void;
  redo: () => void;
  canUndo: () => boolean;
  canRedo: () => boolean;
  mutateRecipe: (mutator: (draft: EditRecipe) => void, record?: boolean) => void;
  resetRecipe: () => void;

  // Actions: Presets
  selectPreset: (presetId: string | null) => void;
  setPresetIntensity: (intensity: number) => void;

  // Actions: Beauty
  setBeautyToolValue: (tool: BeautyTool, value: number) => void;
  toggleDeepRetouch: (enabled: boolean) => Promise<void>;

  // Actions: Adjust & Pro (Curve / HSL)
  setColorField: <K extends keyof ColorSettings>(key: K, value: ColorSettings[K], record?: boolean) => void;
  setCurvePoints: (channel: CurveChannel, points: CurvePoint[], record?: boolean) => void;
  setHslValue: (color: HslColor, prop: 'h' | 's' | 'l', value: number, record?: boolean) => void;
  resetProAdjust: () => void;
  runAutoColor: () => Promise<void>;

  // Actions: Background
  setBackgroundMode: (mode: BackgroundMode, extra?: Partial<BackgroundSettings>) => void;
  setBackgroundParam: <K extends keyof BackgroundSettings>(
    key: K,
    value: BackgroundSettings[K],
    record?: boolean
  ) => void;
  pickCustomBackground: () => Promise<void>;
  ensureMatting: (force?: boolean) => Promise<void>;

  // Actions: Crop & Geometry
  setCropRect: (crop: CropRect | null, record?: boolean) => void;
  setStraighten: (deg: number, record?: boolean) => void;
  setAspectRatio: (aspectId: string) => void;
  rotate90: () => void;
  flipHorizontal: () => void;
  resetCrop: () => void;

  // Actions: Erase / Inpaint
  setEraseMode: (mode: 'paint' | 'eraser') => void;
  setEraseBrushSize: (size: number) => void;
  setEraseHasStrokes: (has: boolean) => void;
  requestClearEraseStrokes: () => void;
  runInpaint: (maskBlob: Blob, maskDataUrl: string) => Promise<boolean>;
  clearInpaintResult: () => void;

  // Actions: Viewport & AI
  setComparingOriginal: (v: boolean) => void;
  setZoomPan: (zoom: number, pan: { x: number; y: number }) => void;
  resetView: () => void;
  setWebglContextLost: (lost: boolean) => void;
  analyzeCurrentPhoto: (opts?: { deepRetouch?: boolean; force?: boolean }) => Promise<void>;

  // Actions: Server & Settings
  checkBackendHealth: () => Promise<boolean>;
  updateApiBase: (url: string | null) => Promise<boolean>;

  // Actions: Export helpers
  getActiveOriginalBlob: () => Promise<Blob | null>;

  // Actions: Toasts
  addToast: (type: ToastItem['type'], message: string, durationMs?: number) => void;
  dismissToast: (id: string) => void;
}

// Module-level transient resources (non-serializable blobs, object URLs, abort controllers)
let activeProxyBlob: Blob | null = null;
let activeAnalysisBlobCache: { photoId: string; blob: Blob } | null = null;
let portraitAbort: AbortController | null = null;
let mattingAbort: AbortController | null = null;
let saveTimer: ReturnType<typeof setTimeout> | null = null;
let toastSeq = 0;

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

function syncBackIntercept(state: { route: 'home' | 'editor'; sheets: SheetId[]; activeTab: EditorTab }): void {
  platform.setBackInterceptEnabled(!isAtRoot(state));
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
      ctx.globalCompositeOperation = 'lighter';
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

export const useEditorStore = create<EditorStoreState>((set, get) => {
  const schedulePersistRecipe = () => {
    if (saveTimer !== null) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      saveTimer = null;
      const st = get();
      const photo = st.activePhoto;
      if (!photo) return;
      const now = Date.now();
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

  return {
    route: 'home',
    activeTab: DEFAULT_TAB,
    sheets: [],
    photoActionTargetId: null,

    library: [],
    libraryLoaded: false,
    importing: false,

    activePhoto: null,
    history: createHistory(createDefaultRecipe()),

    comparingOriginal: false,
    zoom: 1,
    pan: { x: 0, y: 0 },

    eraseMode: 'paint',
    eraseBrushSize: 32,
    eraseHasStrokes: false,
    eraseClearSeq: 0,

    apiBase: getApiBase(),
    backendStatus: 'checking',
    backendInfo: null,
    serverFeatures: { deepRetouch: false },
    aiTaskLoading: null,
    webglContextLost: false,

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
        return {
          sheets,
          photoActionTargetId: sheets.includes('photoActions') ? s.photoActionTargetId : null,
        };
      });
    },

    setActiveTab(tab) {
      const prev = get().activeTab;
      if (prev === tab) return;
      platform.haptic('selection');
      set((s) => {
        syncBackIntercept({ route: s.route, sheets: s.sheets, activeTab: tab });
        return {
          activeTab: tab,
          // Reset zoom/pan when entering crop so handles align cleanly
          ...(tab === 'crop' ? { zoom: 1, pan: { x: 0, y: 0 } } : {}),
        };
      });
      if (tab === 'background') {
        void get().ensureMatting(false);
      }
    },

    goHome() {
      portraitAbort?.abort();
      mattingAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
      if (saveTimer !== null) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const cur = get().activePhoto;
      if (cur) {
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
          recipe: get().history.present,
        };
        void photoStore.put(record).catch(() => {});
        revokeUrlSafe(cur.proxyUrl);
        revokeUrlSafe(cur.thumbUrl);
      }
      activeProxyBlob = null;
      activeAnalysisBlobCache = null;
      sharedPresetThumbRenderer.cancel();
      set((s) => {
        const next = { route: 'home' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
        syncBackIntercept(next);
        return {
          ...next,
          activePhoto: null,
          comparingOriginal: false,
          zoom: 1,
          pan: { x: 0, y: 0 },
          aiTaskLoading: null,
          eraseHasStrokes: false,
          library: cur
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
    },

    handleBack() {
      const s = get();
      const action = resolveBack({ route: s.route, sheets: s.sheets, activeTab: s.activeTab });
      if (action === 'closeSheet') {
        get().closeSheet();
        return true;
      }
      if (action === 'exitTool') {
        get().setActiveTab(DEFAULT_TAB);
        return true;
      }
      if (action === 'goHome') {
        get().goHome();
        return true;
      }
      return false;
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

    async openPhoto(id) {
      portraitAbort?.abort();
      mattingAbort?.abort();
      portraitAbort = null;
      mattingAbort = null;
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
      }

      activeProxyBlob = proxyBlob;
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
        deepRetouchApplied: false,
      };

      set(() => {
        const nav = { route: 'editor' as const, sheets: [] as SheetId[], activeTab: DEFAULT_TAB };
        syncBackIntercept(nav);
        return {
          ...nav,
          activePhoto: session,
          history: createHistory(recipe),
          comparingOriginal: false,
          zoom: 1,
          pan: { x: 0, y: 0 },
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

      // Kick off lazy portrait analysis (face + parsing + ABPN, optional deep retouch)
      const wantDeep = Boolean(recipe.ai?.deepRetouch) && get().serverFeatures.deepRetouch;
      void get().analyzeCurrentPhoto({ deepRetouch: wantDeep });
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

    beginTransaction() {
      set((s) => ({ history: historyBegin(s.history) }));
    },

    commitTransaction() {
      set((s) => ({ history: historyCommit(s.history) }));
      schedulePersistRecipe();
    },

    undo() {
      if (!historyCanUndo(get().history)) return;
      platform.haptic('light');
      set((s) => ({ history: historyUndo(s.history) }));
      schedulePersistRecipe();
    },

    redo() {
      if (!historyCanRedo(get().history)) return;
      platform.haptic('light');
      set((s) => ({ history: historyRedo(s.history) }));
      schedulePersistRecipe();
    },

    canUndo() {
      return historyCanUndo(get().history);
    },

    canRedo() {
      return historyCanRedo(get().history);
    },

    mutateRecipe(mutator, record = true) {
      set((s) => {
        const next = produce(s.history.present, mutator);
        return { history: historySetPresent(s.history, next, record) };
      });
      if (get().history.txBase === null) {
        schedulePersistRecipe();
      }
    },

    resetRecipe() {
      get().mutateRecipe(() => createDefaultRecipe(), true);
      platform.haptic('medium');
      get().addToast('info', '已重置全部调整');
    },

    // -----------------------------------------------------------------------
    // Presets
    // -----------------------------------------------------------------------

    selectPreset(presetId) {
      platform.haptic('selection');
      if (!presetId) {
        get().mutateRecipe((draft) => {
          draft.preset = { id: null, name: null, intensity: 0, scope: 'color' };
        }, true);
        return;
      }
      const preset = findPreset(presetId);
      if (!preset) return;
      get().mutateRecipe((draft) => {
        const same = draft.preset.id === preset.id;
        draft.preset = {
          id: preset.id,
          name: preset.name,
          intensity: same ? draft.preset.intensity : 80,
          scope: 'color',
        };
      }, true);
    },

    setPresetIntensity(intensity) {
      const clamped = Math.max(0, Math.min(100, Math.round(intensity)));
      get().mutateRecipe((draft) => {
        draft.preset.intensity = clamped;
      }, false);
    },

    // -----------------------------------------------------------------------
    // Beauty
    // -----------------------------------------------------------------------

    setBeautyToolValue(tool, value) {
      get().mutateRecipe((draft) => {
        applyBeautyTool(draft, tool, value);
      }, false);
    },

    async toggleDeepRetouch(enabled) {
      const st = get();
      if (enabled && !st.serverFeatures.deepRetouch) {
        get().addToast('warning', '服务器未启用深度祛瑕模型（RetouchFormer）');
        return;
      }
      platform.haptic('selection');
      get().mutateRecipe((draft) => {
        draft.ai = { ...(draft.ai ?? {}), deepRetouch: enabled };
      }, true);
      await get().analyzeCurrentPhoto({ deepRetouch: enabled, force: true });
    },

    // -----------------------------------------------------------------------
    // Adjust & Pro
    // -----------------------------------------------------------------------

    setColorField(key, value, record = false) {
      get().mutateRecipe((draft) => {
        (draft.color as unknown as Record<string, unknown>)[key] = value;
      }, record);
    },

    setCurvePoints(channel, points, record = false) {
      get().mutateRecipe((draft) => {
        draft.color.curve[channel] = points;
      }, record);
    },

    setHslValue(color, prop, value, record = false) {
      get().mutateRecipe((draft) => {
        draft.color.hsl[color][prop] = Math.max(-100, Math.min(100, Math.round(value)));
      }, record);
    },

    resetProAdjust() {
      platform.haptic('light');
      get().mutateRecipe((draft) => {
        draft.color.curve = {
          rgb: createDefaultCurve(),
          r: createDefaultCurve(),
          g: createDefaultCurve(),
          b: createDefaultCurve(),
        };
        draft.color.hsl = createDefaultHsl();
      }, true);
    },

    async runAutoColor() {
      const photo = get().activePhoto;
      if (!photo) return;
      set({ aiTaskLoading: 'autoColor' });
      try {
        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.runAutoColor(blob);
        if (get().activePhoto?.id !== photo.id) return;
        get().mutateRecipe((draft) => {
          const def = createDefaultColorSettings();
          draft.color.temp = Math.round(res.temp ?? def.temp);
          draft.color.tint = Math.round(res.tint ?? def.tint);
          draft.color.exposure = Math.round((res.exposure ?? def.exposure) * 100) / 100;
          draft.color.contrast = Math.round(res.contrast ?? def.contrast);
          draft.color.highlights = Math.round(res.highlights ?? def.highlights);
          draft.color.shadows = Math.round(res.shadows ?? def.shadows);
          draft.color.whites = Math.round(res.whites ?? def.whites);
          draft.color.blacks = Math.round(res.blacks ?? def.blacks);
        }, true);
        platform.haptic('success');
        get().addToast('success', '已应用 AI 自动色彩优化');
      } catch (err) {
        if (!isAbortError(err)) {
          get().addToast('error', err instanceof Error ? err.message : '自动调整失败');
        }
      } finally {
        set((s) => (s.aiTaskLoading === 'autoColor' ? { aiTaskLoading: null } : s));
      }
    },

    // -----------------------------------------------------------------------
    // Background
    // -----------------------------------------------------------------------

    setBackgroundMode(mode, extra) {
      platform.haptic('selection');
      get().mutateRecipe((draft) => {
        draft.bodyBg.background.mode = mode;
        if (mode === 'original') {
          draft.bodyBg.background.presetBgId = null;
          draft.bodyBg.background.customBgUrl = null;
        }
        if (extra) {
          Object.assign(draft.bodyBg.background, extra);
        }
      }, true);
    },

    setBackgroundParam(key, value, record = false) {
      get().mutateRecipe((draft) => {
        (draft.bodyBg.background as unknown as Record<string, unknown>)[key] = value;
      }, record);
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
        const res = await aiClient.runMatting(blob, ctrl.signal);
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
    // Crop & Geometry
    // -----------------------------------------------------------------------

    setCropRect(crop, record = false) {
      get().mutateRecipe((draft) => {
        draft.geometry.crop = crop;
      }, record);
    },

    setStraighten(deg, record = false) {
      const photo = get().activePhoto;
      const clamped = Math.max(-45, Math.min(45, Math.round(deg * 10) / 10));
      get().mutateRecipe((draft) => {
        draft.geometry.rotation = clamped;
        if (photo && Math.abs(clamped) > 0.05) {
          const f = frameSize(photo.proxyWidth, photo.proxyHeight, draft.geometry.quarterTurns);
          const cur = effectiveCrop(draft.geometry, false);
          draft.geometry.crop = fitCropToRotation(cur, clamped, f.w / Math.max(1, f.h));
        }
      }, record);
    },

    setAspectRatio(aspectId) {
      const photo = get().activePhoto;
      platform.haptic('selection');
      get().mutateRecipe((draft) => {
        draft.geometry.aspectRatio = aspectId;
        if (!photo) return;
        const f = frameSize(photo.proxyWidth, photo.proxyHeight, draft.geometry.quarterTurns);
        const ratio = aspectRatioValue(aspectId, f.w, f.h);
        if (ratio === null) return;
        const cur = effectiveCrop(draft.geometry, false);
        const center = { x: cur.x + cur.w / 2, y: cur.y + cur.h / 2 };
        let nextCrop = cropForAspect(ratio, f.w, f.h, center);
        if (Math.abs(draft.geometry.rotation) > 0.05) {
          nextCrop = fitCropToRotation(nextCrop, draft.geometry.rotation, f.w / Math.max(1, f.h));
        }
        draft.geometry.crop = nextCrop;
      }, true);
    },

    rotate90() {
      platform.haptic('light');
      get().mutateRecipe((draft) => {
        draft.geometry.quarterTurns = normalizeQuarterTurns((draft.geometry.quarterTurns ?? 0) + 1);
        draft.geometry.aspectRatio = swapAspectId(draft.geometry.aspectRatio);
        if (draft.geometry.crop) {
          draft.geometry.crop = rotateCropClockwise(draft.geometry.crop);
        }
      }, true);
    },

    flipHorizontal() {
      platform.haptic('light');
      get().mutateRecipe((draft) => {
        draft.geometry.flipH = !draft.geometry.flipH;
        if (draft.geometry.crop) {
          draft.geometry.crop = mirrorCropH(draft.geometry.crop);
        }
      }, true);
    },

    resetCrop() {
      platform.haptic('light');
      get().mutateRecipe((draft) => {
        const g: GeometrySettings = {
          crop: null,
          aspectRatio: 'free',
          rotation: 0,
          flipH: false,
          flipV: false,
          distortion: 0,
          quarterTurns: 0,
        };
        draft.geometry = g;
      }, true);
    },

    // -----------------------------------------------------------------------
    // Erase / Inpaint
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
      set((s) => ({ eraseClearSeq: s.eraseClearSeq + 1, eraseHasStrokes: false }));
    },

    async runInpaint(maskBlob, maskDataUrl) {
      const photo = get().activePhoto;
      if (!photo) return false;
      set({ aiTaskLoading: 'inpaint' });
      try {
        const prevResultUrl = get().history.present.manual.inpaintResultUrl;
        const prevMaskUrl = get().history.present.manual.inpaintMaskDataUrl;

        // If user already ran inpaint, feed previous inpainted image so multiple erases stack cleanly
        const srcBlob = prevResultUrl
          ? await urlToBlob(prevResultUrl).catch(() => getAnalysisBlob(photo.id))
          : await getAnalysisBlob(photo.id);

        const res = await aiClient.runInpaint(srcBlob, maskBlob);
        if (get().activePhoto?.id !== photo.id) return false;

        const mergedMask = await mergeCumulativeMask(prevMaskUrl, maskDataUrl);
        get().mutateRecipe((draft) => {
          draft.manual.inpaintResultUrl = res.resultUrl;
          draft.manual.inpaintMaskDataUrl = mergedMask;
        }, true);
        set((s) => ({ eraseClearSeq: s.eraseClearSeq + 1, eraseHasStrokes: false }));
        platform.haptic('success');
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
      get().mutateRecipe((draft) => {
        draft.manual.inpaintResultUrl = null;
        draft.manual.inpaintMaskDataUrl = null;
      }, true);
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

    async analyzeCurrentPhoto(opts = {}) {
      const photo = get().activePhoto;
      if (!photo) return;
      const wantDeep = Boolean(opts.deepRetouch);
      if (
        !opts.force &&
        photo.aiAssets.status === 'ready' &&
        photo.deepRetouchApplied === wantDeep
      ) {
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
                  progressLabel: wantDeep ? '深度人像解析中…' : '人像解析中…',
                },
              },
              ...(wantDeep ? { aiTaskLoading: 'deepRetouch' as const } : {}),
            }
          : s
      );

      try {
        const blob = await getAnalysisBlob(photo.id);
        const res = await aiClient.analyzePortrait(blob, {
          deepRetouch: wantDeep,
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

        const mapped = analysisToAssets(res, wantDeep);
        const deepApplied = Boolean(wantDeep && res.deepRetouch?.applied !== false && res.deltas?.deepRetouchDelta);
        set((s) => {
          if (!s.activePhoto || s.activePhoto.id !== photo.id) return s;
          return {
            activePhoto: {
              ...s.activePhoto,
              deepRetouchApplied: deepApplied,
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
            aiTaskLoading: s.aiTaskLoading === 'deepRetouch' ? null : s.aiTaskLoading,
          };
        });
        if (wantDeep && res.deepRetouch?.applied === false && res.deepRetouch?.reason) {
          get().addToast('warning', `深度祛瑕未生效：${res.deepRetouch.reason}`);
        }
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
                aiTaskLoading: s.aiTaskLoading === 'deepRetouch' ? null : s.aiTaskLoading,
              }
            : s
        );
      }
    },

    // -----------------------------------------------------------------------
    // Server Health & Settings
    // -----------------------------------------------------------------------

    async checkBackendHealth() {
      set({ backendStatus: 'checking' });
      try {
        const res = await aiClient.checkHealth();
        set({
          backendStatus: 'online',
          backendInfo: res,
          serverFeatures: {
            deepRetouch: Boolean(res.features?.deepRetouch),
          },
        });
        return true;
      } catch {
        set({
          backendStatus: 'offline',
          backendInfo: null,
          serverFeatures: { deepRetouch: false },
        });
        return false;
      }
    },

    async updateApiBase(url) {
      setApiBase(url);
      set({ apiBase: getApiBase() });
      return get().checkBackendHealth();
    },

    // -----------------------------------------------------------------------
    // Export helpers
    // -----------------------------------------------------------------------

    async getActiveOriginalBlob() {
      const photo = get().activePhoto;
      if (!photo) return null;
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

/** Helper for test resets between runs. */
export function resetStoreInternals(): void {
  portraitAbort?.abort();
  mattingAbort?.abort();
  portraitAbort = null;
  mattingAbort = null;
  if (saveTimer !== null) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  activeProxyBlob = null;
  activeAnalysisBlobCache = null;
}
