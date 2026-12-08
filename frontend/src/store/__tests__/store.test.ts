import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { aiClient } from '../../api/aiClient';
import { composeRenderRecipe } from '../../features/presets/compose';
import { BUILTIN_PRESETS } from '../../features/presets/presetApi';
import { photoStore } from '../../platform';
import { createDefaultRecipe } from '../../types/recipe';
import {
  beginTransaction,
  canRedo,
  canUndo,
  commitTransaction,
  createHistory,
  redo,
  setPresent,
  undo,
} from '../history';
import { resetStoreInternals, useEditorStore } from '../useEditorStore';

describe('store/history — pure undo/redo transactions', () => {
  it('collapses a drag transaction into a single undoable history entry', () => {
    let h = createHistory(0);
    expect(canUndo(h)).toBe(false);

    h = beginTransaction(h);
    h = setPresent(h, 10, false);
    h = setPresent(h, 25, false);
    h = setPresent(h, 40, false);
    h = commitTransaction(h);

    expect(h.present).toBe(40);
    expect(h.past).toEqual([0]);
    expect(canUndo(h)).toBe(true);

    h = undo(h);
    expect(h.present).toBe(0);
    expect(canRedo(h)).toBe(true);

    h = redo(h);
    expect(h.present).toBe(40);
  });
});

describe('features/presets/compose — non-destructive preset + manual color layering', () => {
  it('layers manual exposure/contrast deltas on top of the selected preset without overwriting them', () => {
    const preset = BUILTIN_PRESETS[0];
    const recipe = createDefaultRecipe();
    recipe.preset = { id: preset.id, name: preset.name, intensity: 100, scope: 'color' };
    recipe.color.exposure = 0.5;
    recipe.color.contrast = 15;

    const composed = composeRenderRecipe(recipe, null);
    expect(composed.color.lutId).toBe(preset.lutStyleId);
    expect(composed.color.exposure).toBeGreaterThanOrEqual(0.5 - 1e-4);
    expect(composed.color.contrast).toBeGreaterThanOrEqual(15 - 1e-4);
  });
});

describe('store/useEditorStore — lazy AI flow, crop actions & multi-step back stack', () => {
  beforeEach(() => {
    resetStoreInternals();
    useEditorStore.setState({
      route: 'home',
      activeTab: 'presets',
      sheets: [],
      library: [],
      libraryLoaded: true,
      activePhoto: null,
      history: createHistory(createDefaultRecipe()),
      serverFeatures: { deepRetouch: true },
      toasts: [],
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('triggers portrait analysis on openPhoto and matting ONLY upon entering background tab', async () => {
    const analyzeSpy = vi.spyOn(aiClient, 'analyzePortrait').mockResolvedValue({
      photoHash: 'h_1',
      width: 1000,
      height: 1500,
      faces: [],
      pose: null,
      masks: { person: '/api/cache/h_1/mask_person.png' },
      deltas: {
        neutralGrayDelta: '/api/cache/h_1/ng.png',
        blemishDelta: '/api/cache/h_1/blem.jpg',
        wrinkleDelta: '/api/cache/h_1/wrinkle.jpg',
      },
      cleanBgPlate: '',
      timingMs: 12,
    });
    const mattingSpy = vi.spyOn(aiClient, 'runMatting').mockResolvedValue({
      photoHash: 'h_1',
      alphaMatteUrl: '/api/cache/h_1/alpha.png',
      decontaminatedFgUrl: '/api/cache/h_1/fg.jpg',
      timingMs: 22,
    });
    const autoColorSpy = vi.spyOn(aiClient, 'runAutoColor').mockResolvedValue({
      photoHash: 'h_1',
      temp: 8,
      tint: -2,
      exposure: 0.25,
      contrast: 10,
      highlights: -15,
      shadows: 12,
      whites: 4,
      blacks: -3,
      timingMs: 9,
    });

    // Seed a stored photo directly in photoStore
    const rec = {
      id: 'photo_test_1',
      name: 'portrait.jpg',
      width: 2000,
      height: 3000,
      proxyWidth: 1000,
      proxyHeight: 1500,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(rec);
    await photoStore.putBlob(rec.id, 'original', fakeJpg);
    await photoStore.putBlob(rec.id, 'proxy', fakeJpg);
    await photoStore.putBlob(rec.id, 'thumb', fakeJpg);

    // Mock createImageBitmap & URL.createObjectURL for jsdom
    const origBmp = globalThis.createImageBitmap;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;
    let urlSeq = 0;
    URL.createObjectURL = vi.fn(() => `blob:test-${++urlSeq}`);
    URL.revokeObjectURL = vi.fn();
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });
    try {
      await useEditorStore.getState().openPhoto(rec.id);
      await vi.waitFor(() => expect(analyzeSpy).toHaveBeenCalledTimes(1));

      // Matting MUST NOT be called when opening a photo!
      expect(mattingSpy).not.toHaveBeenCalled();
      expect(useEditorStore.getState().route).toBe('editor');

      // Entering background tab triggers matting lazily
      useEditorStore.getState().setActiveTab('background');
      await vi.waitFor(() => expect(mattingSpy).toHaveBeenCalledTimes(1));
      await vi.waitFor(() => expect(useEditorStore.getState().activePhoto?.mattingStatus).toBe('ready'));

      // Switching away and back does not re-fetch matting
      useEditorStore.getState().setActiveTab('adjust');
      useEditorStore.getState().setActiveTab('background');
      expect(mattingSpy).toHaveBeenCalledTimes(1);

      // Auto-color applies returned parameters as an undoable step
      await useEditorStore.getState().runAutoColor();
      expect(autoColorSpy).toHaveBeenCalledTimes(1);
      expect(useEditorStore.getState().history.present.color.exposure).toBe(0.25);
      expect(useEditorStore.getState().history.present.color.temp).toBe(8);

      // Crop rotate90 + flipH + undo
      useEditorStore.getState().rotate90();
      expect(useEditorStore.getState().history.present.geometry.quarterTurns).toBe(1);
      useEditorStore.getState().flipHorizontal();
      expect(useEditorStore.getState().history.present.geometry.flipH).toBe(true);
      useEditorStore.getState().undo();
      expect(useEditorStore.getState().history.present.geometry.flipH).toBe(false);

      // Multi-step back: close sheet -> exit tool -> go home -> exit(false)
      useEditorStore.getState().openSheet('export');
      expect(useEditorStore.getState().handleBack()).toBe(true);
      expect(useEditorStore.getState().sheets).toEqual([]);
      expect(useEditorStore.getState().activeTab).toBe('background');

      expect(useEditorStore.getState().handleBack()).toBe(true);
      expect(useEditorStore.getState().activeTab).toBe('presets');
      expect(useEditorStore.getState().route).toBe('editor');

      expect(useEditorStore.getState().handleBack()).toBe(true);
      expect(useEditorStore.getState().route).toBe('home');

      expect(useEditorStore.getState().handleBack()).toBe(false);
    } finally {
      globalThis.createImageBitmap = origBmp;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
      await photoStore.delete(rec.id);
    }
  });
});
