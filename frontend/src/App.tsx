import { useCallback, useEffect, useMemo, useState } from 'react';
import { CanvasViewport } from './components/canvas/CanvasViewport';
import { ToastContainer } from './components/common/ToastContainer';
import { BottomFilmstrip } from './components/layout/BottomFilmstrip';
import { LeftSidebar } from './components/layout/LeftSidebar';
import { TopBar } from './components/layout/TopBar';
import { BatchSyncModal } from './components/modals/BatchSyncModal';
import { ExportModal } from './components/modals/ExportModal';
import { ShareCodeModal } from './components/modals/ShareCodeModal';
import { ShortcutsModal } from './components/modals/ShortcutsModal';
import { RightInspector } from './components/panels/RightInspector';
import { PresetPanel } from './components/presets/PresetPanel';
import { exportPhotoBlob } from './engine/exporter';
import {
  BUILTIN_PRESETS,
  createCustomPresetFromRecipe,
  parseCubeToPreset,
  parseXmpToPreset,
} from './presets';
import { useEditorStore } from './store/useEditorStore';
import type {
  ExportOptions,
  PhotoItem,
  PresetItem,
  PresetScope,
} from './types/recipe';

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return target.isContentEditable;
}

export function App() {
  const photos = useEditorStore((s) => s.photos);
  const activePhotoId = useEditorStore((s) => s.activePhotoId);
  const selectedPhotoIds = useEditorStore((s) => s.selectedPhotoIds);
  const customPresets = useEditorStore((s) => s.customPresets);
  const copiedRecipe = useEditorStore((s) => s.copiedRecipe);
  const historyByPhoto = useEditorStore((s) => s.historyByPhoto);

  const leftTab = useEditorStore((s) => s.leftTab);
  const leftSidebarOpen = useEditorStore((s) => s.leftSidebarOpen);
  const filmstripOpen = useEditorStore((s) => s.filmstripOpen);
  const viewMode = useEditorStore((s) => s.viewMode);
  const comparingOriginal = useEditorStore((s) => s.comparingOriginal);
  const zoom = useEditorStore((s) => s.zoom);
  const zoomMode = useEditorStore((s) => s.zoomMode);
  const showFaceOverlay = useEditorStore((s) => s.showFaceOverlay);
  const modals = useEditorStore((s) => s.modals);
  const backendHealth = useEditorStore((s) => s.backendHealth);
  const toasts = useEditorStore((s) => s.toasts);

  const selectPhoto = useEditorStore((s) => s.selectPhoto);
  const toggleSelectPhotoId = useEditorStore((s) => s.toggleSelectPhotoId);
  const setPhotoRating = useEditorStore((s) => s.setPhotoRating);
  const createVirtualCopy = useEditorStore((s) => s.createVirtualCopy);
  const deletePhoto = useEditorStore((s) => s.deletePhoto);
  const importFiles = useEditorStore((s) => s.importFiles);

  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);

  const applyPreset = useEditorStore((s) => s.applyPreset);
  const setPresetIntensity = useEditorStore((s) => s.setPresetIntensity);
  const setPresetScope = useEditorStore((s) => s.setPresetScope);
  const clearPreset = useEditorStore((s) => s.clearPreset);
  const saveCustomPreset = useEditorStore((s) => s.saveCustomPreset);
  const deleteCustomPreset = useEditorStore((s) => s.deleteCustomPreset);
  const importCustomPreset = useEditorStore((s) => s.importCustomPreset);
  const exportPresetCode = useEditorStore((s) => s.exportPresetCode);
  const importPresetCode = useEditorStore((s) => s.importPresetCode);

  const copyRecipe = useEditorStore((s) => s.copyRecipe);
  const pasteRecipe = useEditorStore((s) => s.pasteRecipe);
  const syncRecipeToPhotos = useEditorStore((s) => s.syncRecipeToPhotos);

  const setLeftTab = useEditorStore((s) => s.setLeftTab);
  const setLeftSidebarOpen = useEditorStore((s) => s.setLeftSidebarOpen);
  const setFilmstripOpen = useEditorStore((s) => s.setFilmstripOpen);
  const setViewMode = useEditorStore((s) => s.setViewMode);
  const setComparingOriginal = useEditorStore((s) => s.setComparingOriginal);
  const setZoom = useEditorStore((s) => s.setZoom);
  const setPan = useEditorStore((s) => s.setPan);
  const resetView = useEditorStore((s) => s.resetView);
  const setShowFaceOverlay = useEditorStore((s) => s.setShowFaceOverlay);
  const setModalOpen = useEditorStore((s) => s.setModalOpen);
  const checkBackendHealth = useEditorStore((s) => s.checkBackendHealth);
  const addToast = useEditorStore((s) => s.addToast);
  const removeToast = useEditorStore((s) => s.removeToast);

  // Explicit user override when switching '套用范围' to '仅色调' or '仅美颜'
  const [lockedScope, setLockedScope] = useState<'color' | 'portrait' | null>(null);

  const activePhoto = useMemo(
    () => photos.find((p) => p.id === activePhotoId) ?? photos[0] ?? null,
    [photos, activePhotoId]
  );

  const allPresets = useMemo(
    () => [...BUILTIN_PRESETS, ...customPresets],
    [customPresets]
  );

  const activeHistory = activePhoto ? historyByPhoto[activePhoto.id] : undefined;
  const canUndo = Boolean(activeHistory && activeHistory.past.length > 0);
  const canRedo = Boolean(activeHistory && activeHistory.future.length > 0);

  // Check L2 AI backend health on mount & retry if initially offline
  useEffect(() => {
    void checkBackendHealth();
    const timer = window.setInterval(() => {
      if (!useEditorStore.getState().backendHealth.connected) {
        void useEditorStore.getState().checkBackendHealth();
      }
    }, 15_000);
    return () => window.clearInterval(timer);
  }, [checkBackendHealth]);

  // Global darkroom keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const state = useEditorStore.getState();

      if (e.key === 'Escape') {
        if (state.modals.shortcuts) {
          state.setModalOpen('shortcuts', false);
          return;
        }
        if (state.modals.shareCode) {
          state.setModalOpen('shareCode', false);
          return;
        }
        if (state.modals.batchSync) {
          state.setModalOpen('batchSync', false);
          return;
        }
        if (state.modals.export) {
          state.setModalOpen('export', false);
          return;
        }
        if (state.activeTool !== 'select') {
          state.setActiveTool('select');
        }
        return;
      }

      if (isEditableElement(e.target)) return;

      const mod = e.metaKey || e.ctrlKey;
      const lower = e.key.toLowerCase();

      // Undo / Redo
      if (mod && lower === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          state.redo();
        } else {
          state.undo();
        }
        return;
      }
      if (mod && lower === 'y') {
        e.preventDefault();
        state.redo();
        return;
      }

      // Skip other single-key shortcuts while any modal is open
      const anyModalOpen =
        state.modals.batchSync ||
        state.modals.export ||
        state.modals.shareCode ||
        state.modals.shortcuts;
      if (anyModalOpen) {
        if (e.key === '?') {
          e.preventDefault();
          state.setModalOpen('shortcuts', !state.modals.shortcuts);
        }
        return;
      }

      // Hold '\' to compare original
      if (e.key === '\\') {
        if (!e.repeat) {
          state.setComparingOriginal(true);
        }
        return;
      }

      // Tool switching
      if (!mod && !e.altKey) {
        if (lower === 'v') {
          state.setActiveTool('select');
          return;
        }
        if (lower === 'q') {
          state.setActiveTool('liquify');
          return;
        }
        if (lower === 'e') {
          state.setActiveTool('inpaint');
          return;
        }
        if (lower === 'b') {
          state.setActiveTool('erase');
          return;
        }
        if (lower === 'w') {
          state.setActiveTool('wbPicker');
          return;
        }
        if (lower === 'c') {
          state.setActiveTool('crop');
          return;
        }

        // Photo navigation
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.preventDefault();
          const idx = state.photos.findIndex((p) => p.id === state.activePhotoId);
          if (idx >= 0 && state.photos.length > 1) {
            const nextIdx =
              e.key === 'ArrowLeft'
                ? (idx - 1 + state.photos.length) % state.photos.length
                : (idx + 1) % state.photos.length;
            state.selectPhoto(state.photos[nextIdx].id);
          }
          return;
        }

        // Zoom fit / 100%
        if (e.key === '0') {
          state.resetView();
          return;
        }
        if (e.key === '1') {
          state.setZoom(1, 'custom');
          state.setPan({ x: 0, y: 0 });
          return;
        }

        // Brush size [ / ]
        if (e.key === '[') {
          state.setBrushSize(state.brushSize - 8);
          return;
        }
        if (e.key === ']') {
          state.setBrushSize(state.brushSize + 8);
          return;
        }

        // Shortcuts help modal
        if (e.key === '?') {
          e.preventDefault();
          state.setModalOpen('shortcuts', true);
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') {
        useEditorStore.getState().setComparingOriginal(false);
      }
    };

    const onBlur = () => {
      if (useEditorStore.getState().comparingOriginal) {
        useEditorStore.getState().setComparingOriginal(false);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  const handleSelectPreset = useCallback(
    (preset: PresetItem) => {
      if (lockedScope) {
        applyPreset(preset, 100, lockedScope);
      } else {
        applyPreset(preset, 100);
      }
    },
    [applyPreset, lockedScope]
  );

  const handleChangePresetScope = useCallback(
    (scope: PresetScope) => {
      setLockedScope(scope === 'color' || scope === 'portrait' ? scope : null);
      setPresetScope(scope);
    },
    [setPresetScope]
  );

  const handleImportPresetFile = useCallback(
    async (file: File) => {
      const lower = file.name.toLowerCase();
      try {
        const text = await file.text();
        let preset: PresetItem;
        if (lower.endsWith('.cube')) {
          preset = parseCubeToPreset(text, file.name);
        } else if (lower.endsWith('.xmp')) {
          preset = parseXmpToPreset(text, file.name);
        } else {
          addToast('仅支持导入 .cube (3D LUT) 或 .xmp (Lightroom) 预设文件', 'warning');
          return;
        }
        importCustomPreset(preset);
        applyPreset(preset, 100, 'color');
      } catch (err) {
        const msg = err instanceof Error ? err.message : '预设文件解析失败';
        addToast(`导入失败：${msg}`, 'error');
      }
    },
    [addToast, applyPreset, importCustomPreset]
  );

  const handleRenderPhotoBlob = useCallback(
    async (photo: PhotoItem, options: ExportOptions): Promise<Blob> => {
      return exportPhotoBlob(photo, photo.recipe, photo.aiAssets, options);
    },
    []
  );

  const shareCodePayload = useMemo(() => {
    if (!modals.shareCode || !activePhoto) {
      return { code: '', name: '' };
    }
    const name =
      activePhoto.recipe.preset.name ||
      `${activePhoto.name.replace(/\.[^.]+$/, '')} 配方`;
    const tempPreset = createCustomPresetFromRecipe(
      name,
      activePhoto.recipe,
      activePhoto.recipe.preset.scope
    );
    return {
      code: exportPresetCode(tempPreset),
      name,
    };
  }, [modals.shareCode, activePhoto, exportPresetCode]);

  const backendOnline: boolean | null = backendHealth.checking
    ? null
    : backendHealth.connected;

  return (
    <div
      className="h-screen w-screen overflow-hidden flex flex-col bg-[#111214] text-[#ECEEF2] select-none"
      data-testid="pixcake-app"
    >
      {/* 48px Studio TopBar */}
      <TopBar
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={undo}
        onRedo={redo}
        viewMode={viewMode}
        onChangeViewMode={setViewMode}
        comparingOriginal={comparingOriginal}
        onCompareOriginalStart={() => setComparingOriginal(true)}
        onCompareOriginalEnd={() => setComparingOriginal(false)}
        zoom={zoom}
        zoomMode={zoomMode}
        onZoomIn={() => setZoom((zoomMode === 'fit' ? 1 : zoom) * 1.25, 'custom')}
        onZoomOut={() => setZoom((zoomMode === 'fit' ? 1 : zoom) / 1.25, 'custom')}
        onZoom100={() => {
          setZoom(1, 'custom');
          setPan({ x: 0, y: 0 });
        }}
        onZoomFit={resetView}
        showFaceOverlay={showFaceOverlay}
        onToggleFaceOverlay={() => setShowFaceOverlay(!showFaceOverlay)}
        faceCount={activePhoto?.aiAssets.faces.length ?? 0}
        backendHealth={
          backendHealth.info as
            | (typeof backendHealth.info & { device?: string; gpu_name?: string })
            | null
        }
        backendOnline={backendOnline}
        onImportFiles={(files) => {
          void importFiles(files);
        }}
        onOpenBatchSync={() => setModalOpen('batchSync', true)}
        onOpenShortcuts={() => setModalOpen('shortcuts', true)}
        onOpenExport={() => setModalOpen('export', true)}
      />

      {/* Main 3-Column Darkroom Workspace */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left Collapsible Sidebar: Presets & Library */}
        <LeftSidebar
          open={leftSidebarOpen}
          onToggleOpen={() => setLeftSidebarOpen(!leftSidebarOpen)}
          activeTab={leftTab}
          onChangeTab={setLeftTab}
          photos={photos}
          activePhotoId={activePhoto?.id ?? ''}
          onSelectPhoto={selectPhoto}
          onSetRating={setPhotoRating}
          onCreateVirtualCopy={(id) => {
            createVirtualCopy(id);
          }}
          onDeletePhoto={deletePhoto}
          onImportFiles={(files) => {
            void importFiles(files);
          }}
          presetPanel={
            <PresetPanel
              presets={allPresets}
              activePresetId={activePhoto?.recipe.preset.id ?? null}
              activePresetName={activePhoto?.recipe.preset.name ?? null}
              presetIntensity={activePhoto?.recipe.preset.intensity ?? 100}
              presetScope={lockedScope ?? activePhoto?.recipe.preset.scope ?? 'all'}
              onSelectPreset={handleSelectPreset}
              onClearPreset={() => {
                setLockedScope(null);
                clearPreset();
              }}
              onChangeIntensity={setPresetIntensity}
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              onChangeScope={handleChangePresetScope}
              onSaveCustomPreset={(name, scope) => {
                saveCustomPreset(name, scope);
              }}
              onDeleteCustomPreset={deleteCustomPreset}
              onImportPresetFile={(f) => {
                void handleImportPresetFile(f);
              }}
              onOpenShareCode={() => setModalOpen('shareCode', true)}
            />
          }
        />

        {/* Center Interactive WebGL2 Canvas Viewport */}
        <CanvasViewport />

        {/* Right 336px Four-in-One Pro Inspector Panel (from ui-inspector) */}
        <RightInspector />
      </div>

      {/* Collapsible Bottom Filmstrip */}
      <BottomFilmstrip
        photos={photos}
        activePhotoId={activePhoto?.id ?? null}
        selectedPhotoIds={selectedPhotoIds}
        hasCopiedRecipe={Boolean(copiedRecipe)}
        collapsed={!filmstripOpen}
        onToggleCollapse={() => setFilmstripOpen(!filmstripOpen)}
        onSelectPhoto={(photoId, multiToggle) => {
          if (multiToggle) {
            toggleSelectPhotoId(photoId);
          } else {
            selectPhoto(photoId);
          }
        }}
        onSetRating={setPhotoRating}
        onCopyRecipe={() => copyRecipe()}
        onPasteRecipe={() => pasteRecipe()}
        onCreateVirtualCopy={(id) => {
          createVirtualCopy(id);
        }}
        onImportFiles={(files) => {
          void importFiles(files);
        }}
      />

      {/* Studio Toast Notifications */}
      <ToastContainer toasts={toasts} onDismiss={removeToast} />

      {/* Four Pro Studio Modals */}
      <BatchSyncModal
        open={modals.batchSync}
        onClose={() => setModalOpen('batchSync', false)}
        photos={photos}
        activePhoto={activePhoto}
        selectedPhotoIds={selectedPhotoIds}
        onSync={syncRecipeToPhotos}
      />

      <ExportModal
        open={modals.export}
        onClose={() => setModalOpen('export', false)}
        photos={photos}
        activePhoto={activePhoto}
        selectedPhotoIds={selectedPhotoIds}
        onRenderPhotoBlob={handleRenderPhotoBlob}
        onNotify={addToast}
      />

      <ShareCodeModal
        open={modals.shareCode}
        onClose={() => setModalOpen('shareCode', false)}
        currentShareCode={shareCodePayload.code}
        currentPresetName={shareCodePayload.name}
        onImportShareCode={importPresetCode}
      />

      <ShortcutsModal
        open={modals.shortcuts}
        onClose={() => setModalOpen('shortcuts', false)}
      />
    </div>
  );
}

export default App;
