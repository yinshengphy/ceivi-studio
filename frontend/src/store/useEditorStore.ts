import { create } from 'zustand';
import { immer } from 'zustand/middleware/immer';
import { aiClient } from '../api/aiClient';
import { DEMO_PHOTO_MANIFEST } from '../data/demoManifest';
import {
  BUILTIN_PRESETS,
  applyPresetToRecipe,
  createCustomPresetFromRecipe,
  decodePresetShareCode,
  encodePresetShareCode,
  getLutStripForStyle,
} from '../presets/presetEngine';
import {
  createDefaultAiAssets,
  createDefaultBodyBgSettings,
  createDefaultColorSettings,
  createDefaultLocalMask,
  createDefaultPortraitSettings,
  createDefaultRecipe,
  deepClone,
  resolvePortraitForFace,
  type BodyBgSettings,
  type ColorLabel,
  type ColorSettings,
  type DeepPartial,
  type EditRecipe,
  type EditorTool,
  type GeometrySettings,
  type HealthResponse,
  type HistogramData,
  type InspectorTab,
  type LiquifyStroke,
  type LiquifyStrokeMode,
  type LocalMaskItem,
  type LocalMaskType,
  type PhotoAiAssets,
  type PhotoItem,
  type PortraitSettings,
  type PresetItem,
  type PresetScope,
  type SyncScopes,
  type ToastItem,
  type ViewMode,
} from '../types/recipe';

const CUSTOM_PRESETS_STORAGE_KEY = 'ceivi_studio_custom_presets_v1';
const LEGACY_CUSTOM_PRESETS_STORAGE_KEY = 'pixcake_web_custom_presets_v1';
const MAX_HISTORY_STEPS = 50;
const RAW_EXTENSIONS = new Set([
  'dng',
  'cr2',
  'cr3',
  'nef',
  'nrw',
  'arw',
  'raf',
  'orf',
  'rw2',
  'pef',
  'srw',
]);

interface HistoryBucket {
  past: EditRecipe[];
  future: EditRecipe[];
}

interface TransactionSnapshot {
  photoId: string;
  recipe: EditRecipe;
}

function loadCustomPresetsFromStorage(): PresetItem[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_PRESETS_STORAGE_KEY) ?? window.localStorage.getItem(LEGACY_CUSTOM_PRESETS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as PresetItem[]) : [];
  } catch {
    return [];
  }
}

function persistCustomPresetsToStorage(presets: PresetItem[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(CUSTOM_PRESETS_STORAGE_KEY, JSON.stringify(presets));
  } catch {
    // Ignore storage quota errors in restricted environments
  }
}

function buildInitialDemoPhotos(): PhotoItem[] {
  const now = Date.now();
  return DEMO_PHOTO_MANIFEST.map((entry, idx) => ({
    id: entry.id,
    name: entry.name,
    originalUrl: entry.url,
    thumbnailUrl: entry.url,
    width: entry.width,
    height: entry.height,
    fileFormat: entry.fileFormat,
    rating: idx === 0 ? 5 : idx < 3 ? 4 : 3,
    colorLabel: 'none',
    exif: { ...entry.exif },
    recipe: createDefaultRecipe(),
    aiAssets: createDefaultAiAssets(),
    createdAt: now - (DEMO_PHOTO_MANIFEST.length - idx) * 60_000,
    updatedAt: now - (DEMO_PHOTO_MANIFEST.length - idx) * 60_000,
  }));
}

function readImageDimensions(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () =>
      resolve({
        width: img.naturalWidth || 1280,
        height: img.naturalHeight || 960,
      });
    img.onerror = () => resolve({ width: 1280, height: 960 });
    img.src = url;
  });
}

function getFileExtension(name: string): string {
  const idx = name.lastIndexOf('.');
  return idx >= 0 ? name.slice(idx + 1).toLowerCase() : '';
}

function diffPortraitGroup<T extends object>(
  before: T,
  after: T
): Partial<T> | undefined {
  const out: Partial<T> = {};
  let changed = false;
  for (const key of Object.keys(after) as Array<keyof T>) {
    if (before[key] !== after[key]) {
      out[key] = after[key];
      changed = true;
    }
  }
  return changed ? out : undefined;
}

function mergePartialGroup<T extends object>(
  existing: Partial<T> | undefined,
  delta: Partial<T> | undefined
): Partial<T> | undefined {
  if (!delta) return existing;
  return { ...(existing ?? {}), ...delta };
}

function isRecipeEdited(recipe: EditRecipe): boolean {
  const def = createDefaultRecipe();
  return JSON.stringify(recipe) !== JSON.stringify(def);
}

const initialPhotos = buildInitialDemoPhotos();

export interface EditorModalsState {
  batchSync: boolean;
  export: boolean;
  shareCode: boolean;
  shortcuts: boolean;
}

export interface EditorState {
  // Photos & selection
  photos: PhotoItem[];
  activePhotoId: string;
  selectedPhotoIds: string[];

  // Per-photo transactional Undo/Redo
  historyByPhoto: Record<string, HistoryBucket>;
  _txSnapshot: TransactionSnapshot | null;

  // Presets & intensity baseline
  customPresets: PresetItem[];
  presetBaseRecipeByPhoto: Record<string, EditRecipe>;

  // Clipboard
  copiedRecipe: EditRecipe | null;

  // Masks & Tools
  activeMaskId: string | null;
  showMaskOverlay: boolean;
  activeTool: EditorTool;
  liquifyBrushMode: LiquifyStrokeMode;
  brushSize: number;
  brushStrength: number;

  // Layout & viewport
  inspectorTab: InspectorTab;
  leftTab: 'presets' | 'library';
  leftSidebarOpen: boolean;
  filmstripOpen: boolean;
  viewMode: ViewMode;
  splitPosition: number;
  comparingOriginal: boolean;
  zoom: number;
  zoomMode: 'fit' | 'custom';
  pan: { x: number; y: number };
  showFaceOverlay: boolean;
  showHistogram: boolean;
  modals: EditorModalsState;

  // Telemetry / Histogram / Health / Tasks / Toasts
  histogram: HistogramData | null;
  backendHealth: {
    connected: boolean;
    checking: boolean;
    info: HealthResponse | null;
  };
  aiTaskLoading: Record<string, boolean>;
  toasts: ToastItem[];

  // ---- Selectors / Helpers ----
  getActivePhoto: () => PhotoItem | undefined;
  getAllPresets: () => PresetItem[];
  canUndo: () => boolean;
  canRedo: () => boolean;
  isPhotoEdited: (photoId: string) => boolean;

  // ---- Photo Management ----
  selectPhoto: (photoId: string) => void;
  toggleSelectPhotoId: (photoId: string) => void;
  selectAllPhotos: () => void;
  createVirtualCopy: (photoId?: string) => string | null;
  deletePhoto: (photoId: string) => void;
  setPhotoRating: (photoId: string, rating: number) => void;
  setPhotoColorLabel: (photoId: string, label: ColorLabel) => void;
  importFiles: (files: FileList | File[]) => Promise<void>;

  // ---- Transactional Recipe Editing & Undo/Redo ----
  beginTransaction: () => void;
  commitTransaction: () => void;
  updateRecipe: (updater: (draft: EditRecipe) => void, recordHistory?: boolean) => void;
  undo: () => void;
  redo: () => void;

  // ---- Domain Updaters ----
  setColorParam: (updater: (color: ColorSettings) => void) => void;
  setGeometryParam: (updater: (geometry: GeometrySettings) => void) => void;
  setPortraitParam: (updater: (portrait: PortraitSettings) => void) => void;
  setActiveFaceId: (faceId: 'all' | string) => void;
  resetFaceOverride: (faceId: string) => void;
  setBodyBgParam: (updater: (bodyBg: BodyBgSettings) => void) => void;
  resetColor: () => void;
  resetPortrait: () => void;
  resetBodyBg: () => void;
  resetAllRecipe: () => void;

  // ---- Local Masks ----
  setActiveMaskId: (id: string | null) => void;
  setShowMaskOverlay: (show: boolean) => void;
  addLocalMask: (type: LocalMaskType, name?: string) => string;
  updateLocalMask: (maskId: string, updater: (mask: LocalMaskItem) => void) => void;
  removeLocalMask: (maskId: string) => void;

  // ---- Manual Brush Strokes & Masks ----
  addLiquifyStroke: (stroke: LiquifyStroke) => void;
  undoLiquifyStroke: () => void;
  clearLiquifyStrokes: () => void;
  setInpaintMask: (dataUrl: string | null) => void;
  clearInpaintResult: () => void;
  setEraseMask: (dataUrl: string | null) => void;

  // ---- Presets ----
  applyPreset: (preset: PresetItem, intensity?: number, scope?: PresetScope) => void;
  setPresetIntensity: (intensity: number) => void;
  setPresetScope: (scope: PresetScope) => void;
  clearPreset: () => void;
  saveCustomPreset: (name: string, scope?: PresetScope, subtitle?: string) => PresetItem;
  deleteCustomPreset: (presetId: string) => void;
  importCustomPreset: (preset: PresetItem) => void;
  exportPresetCode: (preset: PresetItem) => string;
  importPresetCode: (code: string) => PresetItem | null;

  // ---- Copy / Paste / Batch Sync ----
  copyRecipe: (photoId?: string) => void;
  pasteRecipe: (targetPhotoId?: string) => void;
  syncRecipeToPhotos: (targetIds: string[], scopes: SyncScopes) => void;

  // ---- UI & Viewport Controls ----
  setActiveTool: (tool: EditorTool) => void;
  setLiquifyBrushMode: (mode: LiquifyStrokeMode) => void;
  setBrushSize: (size: number) => void;
  setBrushStrength: (strength: number) => void;
  setInspectorTab: (tab: InspectorTab) => void;
  setLeftTab: (tab: 'presets' | 'library') => void;
  setLeftSidebarOpen: (open: boolean) => void;
  setFilmstripOpen: (open: boolean) => void;
  setViewMode: (mode: ViewMode) => void;
  setSplitPosition: (pos: number) => void;
  setComparingOriginal: (comparing: boolean) => void;
  setZoom: (zoom: number, mode?: 'fit' | 'custom') => void;
  setPan: (pan: { x: number; y: number }) => void;
  resetView: () => void;
  setShowFaceOverlay: (show: boolean) => void;
  setShowHistogram: (show: boolean) => void;
  setModalOpen: (modal: keyof EditorModalsState, open: boolean) => void;
  setHistogram: (data: HistogramData | null) => void;

  // ---- AI Backend Triggers ----
  checkBackendHealth: () => Promise<void>;
  setPhotoAiAssets: (photoId: string, patch: Partial<PhotoAiAssets>) => void;
  triggerAnalyzePortrait: (photoId?: string, force?: boolean) => Promise<void>;
  triggerMatting: (photoId?: string) => Promise<void>;
  triggerClothingDewrinkle: (photoId?: string) => Promise<void>;
  triggerPureBgClean: (photoId?: string) => Promise<void>;
  triggerInpaint: (photoId?: string, maskDataUrl?: string) => Promise<void>;
  triggerColorMatch: (
    refSource: File | Blob | string,
    refMeta?: { id?: string; name?: string },
    photoId?: string
  ) => Promise<void>;
  triggerAutoColor: (photoId?: string) => Promise<void>;
  triggerEnhance: (photoId?: string) => Promise<void>;

  // ---- Toasts ----
  addToast: (message: string, type?: ToastItem['type'], durationMs?: number) => void;
  removeToast: (id: string) => void;
}

export const useEditorStore = create<EditorState>()(
  immer((set, get) => {
    const pushHistorySnapshot = (
      state: EditorState,
      photoId: string,
      snapshot: EditRecipe
    ) => {
      if (!state.historyByPhoto[photoId]) {
        state.historyByPhoto[photoId] = { past: [], future: [] };
      }
      const bucket = state.historyByPhoto[photoId];
      bucket.past.push(deepClone(snapshot));
      if (bucket.past.length > MAX_HISTORY_STEPS) {
        bucket.past.shift();
      }
      bucket.future = [];
    };

    const setTaskLoading = (key: string, loading: boolean) => {
      set((draft) => {
        draft.aiTaskLoading[key] = loading;
      });
    };

    return {
      // Initial state
      photos: initialPhotos,
      activePhotoId: initialPhotos[0]?.id ?? '',
      selectedPhotoIds: initialPhotos[0] ? [initialPhotos[0].id] : [],
      historyByPhoto: {},
      _txSnapshot: null,
      customPresets: loadCustomPresetsFromStorage(),
      presetBaseRecipeByPhoto: {},
      copiedRecipe: null,

      activeMaskId: null,
      showMaskOverlay: false,
      activeTool: 'select',
      liquifyBrushMode: 'push',
      brushSize: 48,
      brushStrength: 55,

      inspectorTab: 'portrait',
      leftTab: 'presets',
      leftSidebarOpen: true,
      filmstripOpen: true,
      viewMode: 'single',
      splitPosition: 0.5,
      comparingOriginal: false,
      zoom: 1,
      zoomMode: 'fit',
      pan: { x: 0, y: 0 },
      showFaceOverlay: false,
      showHistogram: true,
      modals: {
        batchSync: false,
        export: false,
        shareCode: false,
        shortcuts: false,
      },

      histogram: null,
      backendHealth: {
        connected: false,
        checking: false,
        info: null,
      },
      aiTaskLoading: {},
      toasts: [],

      // ---- Selectors ----
      getActivePhoto: () => {
        const s = get();
        return s.photos.find((p) => p.id === s.activePhotoId);
      },

      getAllPresets: () => {
        const s = get();
        return [...BUILTIN_PRESETS, ...s.customPresets];
      },

      canUndo: () => {
        const s = get();
        const bucket = s.historyByPhoto[s.activePhotoId];
        return Boolean(bucket && bucket.past.length > 0);
      },

      canRedo: () => {
        const s = get();
        const bucket = s.historyByPhoto[s.activePhotoId];
        return Boolean(bucket && bucket.future.length > 0);
      },

      isPhotoEdited: (photoId: string) => {
        const photo = get().photos.find((p) => p.id === photoId);
        return photo ? isRecipeEdited(photo.recipe) : false;
      },

      // ---- Photo Management ----
      selectPhoto: (photoId) => {
        set((draft) => {
          if (!draft.photos.some((p) => p.id === photoId)) return;
          draft.activePhotoId = photoId;
          draft.selectedPhotoIds = [photoId];
          draft.activeMaskId = null;
          draft._txSnapshot = null;
        });
      },

      toggleSelectPhotoId: (photoId) => {
        set((draft) => {
          const idx = draft.selectedPhotoIds.indexOf(photoId);
          if (idx >= 0) {
            if (draft.selectedPhotoIds.length > 1) {
              draft.selectedPhotoIds.splice(idx, 1);
            }
          } else {
            draft.selectedPhotoIds.push(photoId);
          }
        });
      },

      selectAllPhotos: () => {
        set((draft) => {
          draft.selectedPhotoIds = draft.photos.map((p) => p.id);
        });
      },

      createVirtualCopy: (photoId) => {
        const s = get();
        const targetId = photoId ?? s.activePhotoId;
        const src = s.photos.find((p) => p.id === targetId);
        if (!src) return null;

        const copyId = `copy_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
        const now = Date.now();
        const newPhoto: PhotoItem = {
          ...deepClone(src),
          id: copyId,
          name: `${src.name.replace(/(\.[^.]+)$/, '')} (副本)${src.name.match(/\.[^.]+$/)?.[0] ?? ''}`,
          isVirtualCopy: true,
          parentPhotoId: src.parentPhotoId ?? src.id,
          createdAt: now,
          updatedAt: now,
        };

        set((draft) => {
          const srcIndex = draft.photos.findIndex((p) => p.id === targetId);
          draft.photos.splice(srcIndex + 1, 0, newPhoto);
          draft.activePhotoId = copyId;
          draft.selectedPhotoIds = [copyId];
        });
        get().addToast(`已创建虚拟副本「${newPhoto.name}」`, 'success');
        return copyId;
      },

      deletePhoto: (photoId) => {
        const s = get();
        if (s.photos.length <= 1) {
          s.addToast('项目至少保留 1 张照片', 'warning');
          return;
        }
        const target = s.photos.find((p) => p.id === photoId);
        const canRevokeBlob =
          target &&
          target.originalUrl.startsWith('blob:') &&
          s.photos.filter((p) => p.originalUrl === target.originalUrl).length === 1;

        set((draft) => {
          const idx = draft.photos.findIndex((p) => p.id === photoId);
          if (idx < 0) return;
          draft.photos.splice(idx, 1);
          delete draft.historyByPhoto[photoId];
          delete draft.presetBaseRecipeByPhoto[photoId];
          draft.selectedPhotoIds = draft.selectedPhotoIds.filter((id) => id !== photoId);
          if (draft.activePhotoId === photoId) {
            const next = draft.photos[Math.min(idx, draft.photos.length - 1)];
            draft.activePhotoId = next.id;
            if (draft.selectedPhotoIds.length === 0) {
              draft.selectedPhotoIds = [next.id];
            }
          }
        });
        if (canRevokeBlob && target && typeof URL !== 'undefined') {
          URL.revokeObjectURL(target.originalUrl);
        }
      },

      setPhotoRating: (photoId, rating) => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === photoId);
          if (photo) {
            photo.rating = Math.max(0, Math.min(5, Math.round(rating)));
          }
        });
      },

      setPhotoColorLabel: (photoId, label) => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === photoId);
          if (photo) {
            photo.colorLabel = label;
          }
        });
      },

      importFiles: async (files) => {
        const list = Array.from(files);
        if (list.length === 0) return;

        let importedCount = 0;
        let lastImportedId: string | null = null;

        for (const file of list) {
          const ext = getFileExtension(file.name);
          const isRaw = RAW_EXTENSIONS.has(ext);
          const id = `photo_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

          try {
            if (isRaw) {
              get().addToast(`正在解码 RAW 文件「${file.name}」…`, 'info');
              const decoded = await aiClient.decodeRaw(file, file.name);
              const now = Date.now();
              const newItem: PhotoItem = {
                id,
                name: file.name,
                originalUrl: decoded.proxyUrl,
                thumbnailUrl: decoded.proxyUrl,
                width: decoded.width,
                height: decoded.height,
                fileSize: file.size,
                fileFormat: ext.toUpperCase(),
                isRaw: true,
                rating: 0,
                colorLabel: 'none',
                exif: {
                  ...decoded.exif,
                  fileFormat: ext.toUpperCase(),
                },
                recipe: createDefaultRecipe(),
                aiAssets: createDefaultAiAssets(),
                createdAt: now,
                updatedAt: now,
              };
              set((draft) => {
                draft.photos.push(newItem);
              });
              importedCount += 1;
              lastImportedId = id;
            } else {
              const objectUrl = URL.createObjectURL(file);
              const dims = await readImageDimensions(objectUrl);
              const now = Date.now();
              const newItem: PhotoItem = {
                id,
                name: file.name,
                originalUrl: objectUrl,
                thumbnailUrl: objectUrl,
                width: dims.width,
                height: dims.height,
                fileSize: file.size,
                fileFormat: (ext || 'IMG').toUpperCase(),
                isRaw: false,
                rating: 0,
                colorLabel: 'none',
                exif: {
                  fileFormat: (ext || 'IMG').toUpperCase(),
                },
                recipe: createDefaultRecipe(),
                aiAssets: createDefaultAiAssets(),
                createdAt: now,
                updatedAt: now,
              };
              set((draft) => {
                draft.photos.push(newItem);
              });
              importedCount += 1;
              lastImportedId = id;
            }
          } catch (err) {
            const msg = err instanceof Error ? err.message : '导入失败';
            get().addToast(`导入「${file.name}」失败: ${msg}`, 'error');
          }
        }

        if (importedCount > 0 && lastImportedId) {
          set((draft) => {
            draft.activePhotoId = lastImportedId!;
            draft.selectedPhotoIds = [lastImportedId!];
          });
          get().addToast(`成功导入 ${importedCount} 张照片`, 'success');
        }
      },

      // ---- Transactional Recipe Editing & Undo/Redo ----
      beginTransaction: () => {
        set((draft) => {
          if (draft._txSnapshot) return;
          const active = draft.photos.find((p) => p.id === draft.activePhotoId);
          if (!active) return;
          draft._txSnapshot = {
            photoId: active.id,
            recipe: deepClone(active.recipe),
          };
        });
      },

      commitTransaction: () => {
        set((draft) => {
          const tx = draft._txSnapshot;
          draft._txSnapshot = null;
          if (!tx) return;
          const photo = draft.photos.find((p) => p.id === tx.photoId);
          if (!photo) return;
          if (JSON.stringify(tx.recipe) !== JSON.stringify(photo.recipe)) {
            pushHistorySnapshot(draft, tx.photoId, tx.recipe);
            photo.updatedAt = Date.now();
          }
        });
      },

      updateRecipe: (updater, recordHistory) => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === draft.activePhotoId);
          if (!photo) return;
          const shouldRecord =
            recordHistory !== undefined ? recordHistory : draft._txSnapshot === null;
          const before = shouldRecord ? deepClone(photo.recipe) : null;
          updater(photo.recipe);
          photo.updatedAt = Date.now();
          if (shouldRecord && before && JSON.stringify(before) !== JSON.stringify(photo.recipe)) {
            pushHistorySnapshot(draft, photo.id, before);
          }
        });
      },

      undo: () => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === draft.activePhotoId);
          if (!photo) return;
          const bucket = draft.historyByPhoto[photo.id];
          if (!bucket || bucket.past.length === 0) return;
          const prev = bucket.past.pop()!;
          bucket.future.push(deepClone(photo.recipe));
          photo.recipe = prev;
          photo.updatedAt = Date.now();
          draft._txSnapshot = null;
        });
      },

      redo: () => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === draft.activePhotoId);
          if (!photo) return;
          const bucket = draft.historyByPhoto[photo.id];
          if (!bucket || bucket.future.length === 0) return;
          const next = bucket.future.pop()!;
          bucket.past.push(deepClone(photo.recipe));
          photo.recipe = next;
          photo.updatedAt = Date.now();
          draft._txSnapshot = null;
        });
      },

      // ---- Domain Updaters ----
      setColorParam: (updater) => {
        get().updateRecipe((recipe) => {
          updater(recipe.color);
        });
      },

      setGeometryParam: (updater) => {
        get().updateRecipe((recipe) => {
          updater(recipe.geometry);
        });
      },

      setPortraitParam: (updater) => {
        get().updateRecipe((recipe) => {
          const activeFaceId = recipe.portrait.activeFaceId;
          if (activeFaceId === 'all') {
            updater(recipe.portrait.global);
            return;
          }
          // Per-face override: resolve current face view, apply updater, write changed keys into faceOverrides
          const before = resolvePortraitForFace(recipe.portrait, activeFaceId);
          const after = deepClone(before);
          updater(after);

          const existing: DeepPartial<PortraitSettings> = deepClone(
            recipe.portrait.faceOverrides[activeFaceId] ?? {}
          );
          const nextOverride: DeepPartial<PortraitSettings> = {
            blemish: mergePartialGroup(
              existing.blemish,
              diffPortraitGroup(before.blemish, after.blemish)
            ),
            skin: mergePartialGroup(
              existing.skin,
              diffPortraitGroup(before.skin, after.skin)
            ),
            liquify: mergePartialGroup(
              existing.liquify,
              diffPortraitGroup(before.liquify, after.liquify)
            ),
            eyesTeeth: mergePartialGroup(
              existing.eyesTeeth,
              diffPortraitGroup(before.eyesTeeth, after.eyesTeeth)
            ),
            makeup: mergePartialGroup(
              existing.makeup,
              diffPortraitGroup(before.makeup, after.makeup)
            ),
            hair: mergePartialGroup(
              existing.hair,
              diffPortraitGroup(before.hair, after.hair)
            ),
          };
          // Prune undefined groups
          for (const k of Object.keys(nextOverride) as Array<keyof PortraitSettings>) {
            if (!nextOverride[k]) {
              delete nextOverride[k];
            }
          }
          recipe.portrait.faceOverrides[activeFaceId] = nextOverride;
        });
      },

      setActiveFaceId: (faceId) => {
        get().updateRecipe((recipe) => {
          recipe.portrait.activeFaceId = faceId;
        }, false);
      },

      resetFaceOverride: (faceId) => {
        get().updateRecipe((recipe) => {
          delete recipe.portrait.faceOverrides[faceId];
        });
        get().addToast('已还原该人物跟随全局美颜参数', 'info');
      },

      setBodyBgParam: (updater) => {
        get().updateRecipe((recipe) => {
          updater(recipe.bodyBg);
        });
      },

      resetColor: () => {
        get().updateRecipe((recipe) => {
          recipe.color = createDefaultColorSettings();
          if (recipe.preset.scope === 'color') {
            recipe.preset.id = null;
            recipe.preset.name = null;
          }
        });
        get().addToast('已重置色彩调节参数', 'info');
      },

      resetPortrait: () => {
        get().updateRecipe((recipe) => {
          if (recipe.portrait.activeFaceId === 'all') {
            recipe.portrait.global = createDefaultPortraitSettings();
            recipe.portrait.faceOverrides = {};
          } else {
            delete recipe.portrait.faceOverrides[recipe.portrait.activeFaceId];
          }
        });
        get().addToast('已重置人像美化参数', 'info');
      },

      resetBodyBg: () => {
        get().updateRecipe((recipe) => {
          recipe.bodyBg = createDefaultBodyBgSettings();
        });
        get().addToast('已重置美型与背景参数', 'info');
      },

      resetAllRecipe: () => {
        const activeId = get().activePhotoId;
        get().updateRecipe((recipe) => {
          const def = createDefaultRecipe();
          Object.assign(recipe, def);
        });
        set((draft) => {
          delete draft.presetBaseRecipeByPhoto[activeId];
          draft.activeMaskId = null;
        });
        get().addToast('已还原为原片初始状态', 'info');
      },

      // ---- Local Masks ----
      setActiveMaskId: (id) => {
        set((draft) => {
          draft.activeMaskId = id;
        });
      },

      setShowMaskOverlay: (show) => {
        set((draft) => {
          draft.showMaskOverlay = show;
        });
      },

      addLocalMask: (type, name) => {
        const mask = createDefaultLocalMask(type, name);
        get().updateRecipe((recipe) => {
          recipe.localMasks.push(mask);
        });
        set((draft) => {
          draft.activeMaskId = mask.id;
        });
        return mask.id;
      },

      updateLocalMask: (maskId, updater) => {
        get().updateRecipe((recipe) => {
          const target = recipe.localMasks.find((m) => m.id === maskId);
          if (target) updater(target);
        });
      },

      removeLocalMask: (maskId) => {
        get().updateRecipe((recipe) => {
          recipe.localMasks = recipe.localMasks.filter((m) => m.id !== maskId);
        });
        set((draft) => {
          if (draft.activeMaskId === maskId) {
            draft.activeMaskId = null;
          }
        });
      },

      // ---- Manual Brush Strokes & Masks ----
      addLiquifyStroke: (stroke) => {
        get().updateRecipe((recipe) => {
          recipe.manual.liquifyStrokes.push(stroke);
        });
      },

      undoLiquifyStroke: () => {
        get().updateRecipe((recipe) => {
          recipe.manual.liquifyStrokes.pop();
        });
      },

      clearLiquifyStrokes: () => {
        get().updateRecipe((recipe) => {
          recipe.manual.liquifyStrokes = [];
        });
      },

      setInpaintMask: (dataUrl) => {
        get().updateRecipe((recipe) => {
          recipe.manual.inpaintMaskDataUrl = dataUrl;
        }, false);
      },

      clearInpaintResult: () => {
        get().updateRecipe((recipe) => {
          recipe.manual.inpaintMaskDataUrl = null;
          recipe.manual.inpaintResultUrl = null;
        });
      },

      setEraseMask: (dataUrl) => {
        get().updateRecipe((recipe) => {
          recipe.manual.eraseMaskDataUrl = dataUrl;
        });
      },

      // ---- Presets ----
      applyPreset: (preset, intensity = 100, scope) => {
        const s = get();
        const photo = s.getActivePhoto();
        if (!photo) return;

        const effectiveScope = scope ?? preset.scope ?? 'all';
        const baseRecipe = s.presetBaseRecipeByPhoto[photo.id]
          ? deepClone(s.presetBaseRecipeByPhoto[photo.id])
          : deepClone(photo.recipe);

        // Save pre-preset baseline if switching from non-preset state
        if (!s.presetBaseRecipeByPhoto[photo.id]) {
          set((draft) => {
            draft.presetBaseRecipeByPhoto[photo.id] = deepClone(photo.recipe);
          });
        }

        const nextRecipe = applyPresetToRecipe(baseRecipe, preset, intensity, effectiveScope);
        // Ensure lutDataUrl is populated if preset specifies lutStyleId and scope includes color
        if (
          preset.lutStyleId &&
          !nextRecipe.color.lutDataUrl &&
          (effectiveScope === 'all' || effectiveScope === 'color') &&
          intensity > 0
        ) {
          const strip = getLutStripForStyle(preset.lutStyleId);
          if (strip) {
            nextRecipe.color.lutId = preset.lutStyleId;
            nextRecipe.color.lutName = preset.name;
            nextRecipe.color.lutDataUrl = strip;
          }
        }

        get().updateRecipe((draft) => {
          Object.assign(draft, nextRecipe);
        });

        // Auto-trigger L2 helpers if the preset requests clothing dewrinkle / pure bg clean / matting
        if (nextRecipe.bodyBg.clothing.dewrinkle > 0 && !photo.aiAssets.clothDelta) {
          void get().triggerClothingDewrinkle(photo.id);
        }
        if (nextRecipe.bodyBg.background.pureBgClean > 0 && !photo.aiAssets.pureBgDelta) {
          void get().triggerPureBgClean(photo.id);
        }
        if (
          nextRecipe.bodyBg.background.mode !== 'original' &&
          !photo.aiAssets.alphaMatteUrl
        ) {
          void get().triggerMatting(photo.id);
        }

        get().addToast(`已应用预设「${preset.name}」`, 'success', 2200);
      },

      setPresetIntensity: (intensity) => {
        const s = get();
        const photo = s.getActivePhoto();
        if (!photo || !photo.recipe.preset.id) return;
        const preset = s.getAllPresets().find((p) => p.id === photo.recipe.preset.id);
        if (!preset) return;

        const baseRecipe =
          s.presetBaseRecipeByPhoto[photo.id] ?? createDefaultRecipe();
        const scope = photo.recipe.preset.scope;
        const nextRecipe = applyPresetToRecipe(
          deepClone(baseRecipe),
          preset,
          intensity,
          scope
        );

        get().updateRecipe((draft) => {
          Object.assign(draft, nextRecipe);
        });
      },

      setPresetScope: (scope) => {
        const s = get();
        const photo = s.getActivePhoto();
        if (!photo) return;
        if (!photo.recipe.preset.id) {
          get().updateRecipe((draft) => {
            draft.preset.scope = scope;
          }, false);
          return;
        }
        const preset = s.getAllPresets().find((p) => p.id === photo.recipe.preset.id);
        if (!preset) return;
        const baseRecipe =
          s.presetBaseRecipeByPhoto[photo.id] ?? createDefaultRecipe();
        const nextRecipe = applyPresetToRecipe(
          deepClone(baseRecipe),
          preset,
          photo.recipe.preset.intensity,
          scope
        );
        get().updateRecipe((draft) => {
          Object.assign(draft, nextRecipe);
        });
      },

      clearPreset: () => {
        const s = get();
        const photo = s.getActivePhoto();
        if (!photo) return;
        const base = s.presetBaseRecipeByPhoto[photo.id];
        get().updateRecipe((draft) => {
          if (base) {
            Object.assign(draft, deepClone(base));
          } else {
            draft.preset = { id: null, name: null, intensity: 100, scope: 'all' };
          }
        });
        set((draft) => {
          delete draft.presetBaseRecipeByPhoto[photo.id];
        });
      },

      saveCustomPreset: (name, scope = 'all', subtitle) => {
        const photo = get().getActivePhoto();
        const recipe = photo ? photo.recipe : createDefaultRecipe();
        const preset = createCustomPresetFromRecipe(name.trim() || '自定义预设', recipe, scope);
        if (subtitle) {
          preset.subtitle = subtitle;
        }
        set((draft) => {
          draft.customPresets.unshift(preset);
          persistCustomPresetsToStorage(draft.customPresets);
        });
        get().addToast(`已保存自定义预设「${preset.name}」`, 'success');
        return preset;
      },

      deleteCustomPreset: (presetId) => {
        set((draft) => {
          draft.customPresets = draft.customPresets.filter((p) => p.id !== presetId);
          persistCustomPresetsToStorage(draft.customPresets);
        });
        get().addToast('已删除自定义预设', 'info');
      },

      importCustomPreset: (preset) => {
        const normalized: PresetItem = {
          ...preset,
          id: preset.id || `custom_${Date.now()}`,
          category: 'custom',
          isCustom: true,
          createdAt: preset.createdAt ?? Date.now(),
        };
        set((draft) => {
          const existsIdx = draft.customPresets.findIndex((p) => p.id === normalized.id);
          if (existsIdx >= 0) {
            draft.customPresets[existsIdx] = normalized;
          } else {
            draft.customPresets.unshift(normalized);
          }
          persistCustomPresetsToStorage(draft.customPresets);
        });
        get().addToast(`已导入预设「${normalized.name}」`, 'success');
      },

      exportPresetCode: (preset) => encodePresetShareCode(preset),

      importPresetCode: (code) => {
        try {
          const preset = decodePresetShareCode(code.trim());
          get().importCustomPreset(preset);
          get().applyPreset(preset, 100, preset.scope);
          return preset;
        } catch (err) {
          const msg = err instanceof Error ? err.message : '口令格式无效';
          get().addToast(`口令导入失败: ${msg}`, 'error');
          return null;
        }
      },

      // ---- Copy / Paste / Batch Sync ----
      copyRecipe: (photoId) => {
        const s = get();
        const target = s.photos.find((p) => p.id === (photoId ?? s.activePhotoId));
        if (!target) return;
        set((draft) => {
          draft.copiedRecipe = deepClone(target.recipe);
        });
        get().addToast(`已复制「${target.name}」的精修参数`, 'success', 2000);
      },

      pasteRecipe: (targetPhotoId) => {
        const s = get();
        if (!s.copiedRecipe) {
          s.addToast('剪贴板暂无已复制的参数', 'warning');
          return;
        }
        const targetId = targetPhotoId ?? s.activePhotoId;
        const copied = deepClone(s.copiedRecipe);
        set((draft) => {
          const target = draft.photos.find((p) => p.id === targetId);
          if (!target) return;
          pushHistorySnapshot(draft, target.id, target.recipe);
          // Preserve target's manual strokes & faceOverrides to prevent geometry mismatch
          copied.manual = deepClone(target.recipe.manual);
          copied.portrait.faceOverrides = {};
          copied.portrait.activeFaceId = 'all';
          target.recipe = copied;
          target.updatedAt = Date.now();
        });
        get().addToast('已粘贴精修参数', 'success', 2000);
      },

      syncRecipeToPhotos: (targetIds, scopes) => {
        const s = get();
        const source = s.getActivePhoto();
        if (!source) return;
        const validTargets = targetIds.filter((id) => id !== source.id);
        if (validTargets.length === 0) {
          s.addToast('请选择至少 1 张其他照片进行同步', 'warning');
          return;
        }

        const srcRecipe = source.recipe;
        set((draft) => {
          for (const targetId of validTargets) {
            const target = draft.photos.find((p) => p.id === targetId);
            if (!target) continue;
            pushHistorySnapshot(draft, target.id, target.recipe);

            if (scopes.color) {
              const prevLut = {
                lutId: target.recipe.color.lutId,
                lutName: target.recipe.color.lutName,
                lutDataUrl: target.recipe.color.lutDataUrl,
                lutIntensity: target.recipe.color.lutIntensity,
                colorMatch: deepClone(target.recipe.color.colorMatch),
              };
              target.recipe.color = deepClone(srcRecipe.color);
              if (!scopes.presetLut) {
                target.recipe.color.lutId = prevLut.lutId;
                target.recipe.color.lutName = prevLut.lutName;
                target.recipe.color.lutDataUrl = prevLut.lutDataUrl;
                target.recipe.color.lutIntensity = prevLut.lutIntensity;
                target.recipe.color.colorMatch = prevLut.colorMatch;
              }
            }

            if (scopes.presetLut) {
              target.recipe.preset = deepClone(srcRecipe.preset);
              target.recipe.color.lutId = srcRecipe.color.lutId;
              target.recipe.color.lutName = srcRecipe.color.lutName;
              target.recipe.color.lutDataUrl = srcRecipe.color.lutDataUrl;
              target.recipe.color.lutIntensity = srcRecipe.color.lutIntensity;
              target.recipe.color.colorMatch = deepClone(srcRecipe.color.colorMatch);
            }

            if (scopes.portrait) {
              target.recipe.portrait.global.blemish = deepClone(
                srcRecipe.portrait.global.blemish
              );
              target.recipe.portrait.global.skin = deepClone(
                srcRecipe.portrait.global.skin
              );
              target.recipe.portrait.global.liquify = deepClone(
                srcRecipe.portrait.global.liquify
              );
              target.recipe.portrait.global.eyesTeeth = deepClone(
                srcRecipe.portrait.global.eyesTeeth
              );
            }

            if (scopes.makeupHair) {
              target.recipe.portrait.global.makeup = deepClone(
                srcRecipe.portrait.global.makeup
              );
              target.recipe.portrait.global.hair = deepClone(
                srcRecipe.portrait.global.hair
              );
            }

            if (scopes.body) {
              target.recipe.bodyBg.body = deepClone(srcRecipe.bodyBg.body);
            }

            if (scopes.clothingBg) {
              target.recipe.bodyBg.clothing = deepClone(srcRecipe.bodyBg.clothing);
              target.recipe.bodyBg.background = deepClone(srcRecipe.bodyBg.background);
              target.recipe.bodyBg.relight = deepClone(srcRecipe.bodyBg.relight);
              target.recipe.bodyBg.enhance = deepClone(srcRecipe.bodyBg.enhance);
            }

            if (scopes.crop) {
              target.recipe.geometry = deepClone(srcRecipe.geometry);
            }

            target.updatedAt = Date.now();
          }
        });

        get().addToast(`已将参数批量同步至 ${validTargets.length} 张照片`, 'success');
      },

      // ---- UI & Viewport Controls ----
      setActiveTool: (tool) => {
        set((draft) => {
          draft.activeTool = tool;
        });
      },

      setLiquifyBrushMode: (mode) => {
        set((draft) => {
          draft.liquifyBrushMode = mode;
        });
      },

      setBrushSize: (size) => {
        set((draft) => {
          draft.brushSize = Math.max(8, Math.min(200, Math.round(size)));
        });
      },

      setBrushStrength: (strength) => {
        set((draft) => {
          draft.brushStrength = Math.max(1, Math.min(100, Math.round(strength)));
        });
      },

      setInspectorTab: (tab) => {
        set((draft) => {
          draft.inspectorTab = tab;
        });
      },

      setLeftTab: (tab) => {
        set((draft) => {
          draft.leftTab = tab;
        });
      },

      setLeftSidebarOpen: (open) => {
        set((draft) => {
          draft.leftSidebarOpen = open;
        });
      },

      setFilmstripOpen: (open) => {
        set((draft) => {
          draft.filmstripOpen = open;
        });
      },

      setViewMode: (mode) => {
        set((draft) => {
          draft.viewMode = mode;
        });
      },

      setSplitPosition: (pos) => {
        set((draft) => {
          draft.splitPosition = Math.max(0.02, Math.min(0.98, pos));
        });
      },

      setComparingOriginal: (comparing) => {
        set((draft) => {
          draft.comparingOriginal = comparing;
        });
      },

      setZoom: (zoom, mode = 'custom') => {
        set((draft) => {
          draft.zoom = Math.max(0.1, Math.min(8, zoom));
          draft.zoomMode = mode;
        });
      },

      setPan: (pan) => {
        set((draft) => {
          draft.pan = pan;
        });
      },

      resetView: () => {
        set((draft) => {
          draft.zoom = 1;
          draft.zoomMode = 'fit';
          draft.pan = { x: 0, y: 0 };
        });
      },

      setShowFaceOverlay: (show) => {
        set((draft) => {
          draft.showFaceOverlay = show;
        });
      },

      setShowHistogram: (show) => {
        set((draft) => {
          draft.showHistogram = show;
        });
      },

      setModalOpen: (modal, open) => {
        set((draft) => {
          draft.modals[modal] = open;
        });
      },

      setHistogram: (data) => {
        set((draft) => {
          draft.histogram = data;
        });
      },

      // ---- AI Backend Triggers ----
      checkBackendHealth: async () => {
        set((draft) => {
          draft.backendHealth.checking = true;
        });
        try {
          const info = await aiClient.checkHealth();
          set((draft) => {
            draft.backendHealth = {
              connected: info.status === 'ok' || info.status === 'degraded',
              checking: false,
              info,
            };
          });
        } catch {
          set((draft) => {
            draft.backendHealth = {
              connected: false,
              checking: false,
              info: null,
            };
          });
        }
      },

      setPhotoAiAssets: (photoId, patch) => {
        set((draft) => {
          const photo = draft.photos.find((p) => p.id === photoId);
          if (!photo) return;
          Object.assign(photo.aiAssets, patch);
        });
      },

      triggerAnalyzePortrait: async (photoId, force = false) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo) return;

        if (!force && (photo.aiAssets.status === 'ready' || photo.aiAssets.status === 'analyzing')) {
          return;
        }

        s.setPhotoAiAssets(id, {
          status: 'analyzing',
          errorMessage: undefined,
          progressPct: 5,
          progressStage: 'uploading',
          progressLabel: '提交 AI 神经视觉任务…',
          progressElapsedMs: 0,
        });
        setTaskLoading(`analyze:${id}`, true);
        try {
          const res = await aiClient.analyzePortrait(photo.originalUrl, `${photo.originalUrl}`, {
            force,
            onProgress: (info) => {
              get().setPhotoAiAssets(id, {
                progressPct: info.progress,
                progressStage: info.stage,
                progressLabel: info.stageLabel,
                progressElapsedMs: info.elapsedMs,
              });
            },
          });
          s.setPhotoAiAssets(id, {
            status: 'ready',
            errorMessage: undefined,
            progressPct: 100,
            progressStage: 'completed',
            progressLabel: 'AI 分析完成',
            photoHash: res.photoHash,
            faces: res.faces,
            pose: res.pose,
            poses: res.poses ?? (res.pose ? [res.pose] : []),
            masks: res.masks,
            neutralGrayDelta: res.deltas.neutralGrayDelta,
            blemishDelta: res.deltas.blemishDelta,
            wrinkleDelta: res.deltas.wrinkleDelta,
            cleanBgPlate: res.cleanBgPlate,
            timingMs: res.timingMs,
          });
          // Sync dimensions if backend returned exact image dimensions
          set((draft) => {
            const p = draft.photos.find((item) => item.id === id);
            if (p && res.width > 0 && res.height > 0) {
              p.width = res.width;
              p.height = res.height;
            }
          });
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'AI 人像解析失败';
          s.setPhotoAiAssets(id, {
            status: 'error',
            errorMessage: msg,
            progressStage: 'failed',
            progressLabel: 'AI 分析失败',
          });
        } finally {
          setTaskLoading(`analyze:${id}`, false);
        }
      },

      triggerMatting: async (photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo || s.aiTaskLoading[`matting:${id}`]) return;

        setTaskLoading(`matting:${id}`, true);
        try {
          const res = await aiClient.runMatting(photo.originalUrl, photo.aiAssets.photoHash || photo.originalUrl);
          s.setPhotoAiAssets(id, {
            alphaMatteUrl: res.alphaMatteUrl,
            decontaminatedFgUrl: res.decontaminatedFgUrl,
          });
        } catch (err) {
          const msg = err instanceof Error ? err.message : '发丝抠图失败';
          s.addToast(`发丝抠图失败: ${msg}`, 'error');
        } finally {
          setTaskLoading(`matting:${id}`, false);
        }
      },

      triggerClothingDewrinkle: async (photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo || s.aiTaskLoading[`cloth:${id}`]) return;

        setTaskLoading(`cloth:${id}`, true);
        try {
          const res = await aiClient.runClothingDewrinkle(
            photo.originalUrl,
            photo.aiAssets.masks?.clothes ?? null,
            photo.aiAssets.photoHash || photo.originalUrl
          );
          s.setPhotoAiAssets(id, { clothDelta: res.resultUrl });
        } catch (err) {
          const msg = err instanceof Error ? err.message : '服装祛褶皱失败';
          s.addToast(`AI 服装祛褶皱失败: ${msg}`, 'error');
        } finally {
          setTaskLoading(`cloth:${id}`, false);
        }
      },

      triggerPureBgClean: async (photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo || s.aiTaskLoading[`pureBg:${id}`]) return;

        setTaskLoading(`pureBg:${id}`, true);
        try {
          const res = await aiClient.runPureBgClean(
            photo.originalUrl,
            photo.aiAssets.masks?.person ?? null,
            photo.aiAssets.photoHash || photo.originalUrl
          );
          s.setPhotoAiAssets(id, { pureBgDelta: res.resultUrl });
        } catch (err) {
          const msg = err instanceof Error ? err.message : '背景精修失败';
          s.addToast(`AI 纯色背景精修失败: ${msg}`, 'error');
        } finally {
          setTaskLoading(`pureBg:${id}`, false);
        }
      },

      triggerInpaint: async (photoId, maskDataUrl) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo) return;
        const mask = maskDataUrl ?? photo.recipe.manual.inpaintMaskDataUrl;
        if (!mask) {
          s.addToast('请先用 AI 消除笔在画布上涂抹需要消除的区域', 'warning');
          return;
        }

        setTaskLoading('inpaint', true);
        try {
          const baseImg = photo.recipe.manual.inpaintResultUrl || photo.originalUrl;
          const res = await aiClient.runInpaint(baseImg, mask);
          get().updateRecipe((recipe) => {
            recipe.manual.inpaintResultUrl = res.resultUrl;
            recipe.manual.inpaintMaskDataUrl = null;
          });
          s.addToast(`AI 智能消除完成 (${Math.round(res.timingMs)}ms)`, 'success');
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'AI 消除失败';
          s.addToast(`AI 消除失败: ${msg}`, 'error');
        } finally {
          setTaskLoading('inpaint', false);
        }
      },

      triggerColorMatch: async (refSource, refMeta, photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo) return;

        setTaskLoading('colorMatch', true);
        try {
          const res = await aiClient.runColorMatch(photo.originalUrl, refSource);
          get().updateRecipe((recipe) => {
            recipe.color.colorMatch = {
              refId: refMeta?.id ?? res.refHash,
              refName: refMeta?.name ?? '自定义参考样片',
              intensity: 100,
              skinProtect: recipe.color.colorMatch.skinProtect ?? 70,
              lutDataUrl: res.lutDataUrl,
            };
          });
          s.addToast(
            `AI 追色完成：「${refMeta?.name ?? '参考样片'}」(${Math.round(res.timingMs)}ms)`,
            'success'
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'AI 追色失败';
          s.addToast(`AI 追色失败: ${msg}`, 'error');
        } finally {
          setTaskLoading('colorMatch', false);
        }
      },

      triggerAutoColor: async (photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo) return;

        setTaskLoading('autoColor', true);
        try {
          const res = await aiClient.runAutoColor(
            photo.originalUrl,
            photo.aiAssets.photoHash || photo.originalUrl
          );
          get().updateRecipe((recipe) => {
            recipe.color.wbPreset = 'auto';
            recipe.color.temp = res.temp;
            recipe.color.tint = res.tint;
            recipe.color.exposure = res.exposure;
            recipe.color.contrast = res.contrast;
            recipe.color.highlights = res.highlights;
            recipe.color.shadows = res.shadows;
            recipe.color.whites = res.whites;
            recipe.color.blacks = res.blacks;
          });
          s.addToast(`AI 自动调色完成 (${Math.round(res.timingMs)}ms)`, 'success');
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'AI 自动调色失败';
          s.addToast(`AI 自动调色失败: ${msg}`, 'error');
        } finally {
          setTaskLoading('autoColor', false);
        }
      },

      triggerEnhance: async (photoId) => {
        const s = get();
        const id = photoId ?? s.activePhotoId;
        const photo = s.photos.find((p) => p.id === id);
        if (!photo || s.aiTaskLoading[`enhance:${id}`]) return;

        setTaskLoading(`enhance:${id}`, true);
        try {
          const res = await aiClient.runEnhance(
            photo.originalUrl,
            photo.aiAssets.photoHash || photo.originalUrl
          );
          s.setPhotoAiAssets(id, { enhanceDelta: res.resultUrl });
        } catch (err) {
          const msg = err instanceof Error ? err.message : '画质增强失败';
          s.addToast(`AI 画质增强失败: ${msg}`, 'error');
        } finally {
          setTaskLoading(`enhance:${id}`, false);
        }
      },

      // ---- Toasts ----
      addToast: (message, type = 'info', durationMs = 2800) => {
        const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
        set((draft) => {
          draft.toasts.push({ id, type, message, durationMs });
          if (draft.toasts.length > 5) {
            draft.toasts.shift();
          }
        });
        if (durationMs > 0 && typeof window !== 'undefined') {
          window.setTimeout(() => {
            get().removeToast(id);
          }, durationMs);
        }
      },

      removeToast: (id) => {
        set((draft) => {
          draft.toasts = draft.toasts.filter((t) => t.id !== id);
        });
      },
    };
  })
);
