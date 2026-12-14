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
  getHistoryTimeline,
  jumpToIndex,
  redo,
  setPresent,
  undo,
} from '../history';
import { diffRecipes, inferRecipeStepLabel } from '../historyDiff';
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

describe('store/useEditorStore — lazy AI flow, background modes & multi-step back stack', () => {
  beforeEach(() => {
    resetStoreInternals();
    useEditorStore.setState({
      route: 'home',
      activeTab: 'presets',
      backgroundSubTab: 'bokeh',
      historyPanelOpen: false,
      sheets: [],
      library: [],
      libraryLoaded: true,
      activePhoto: null,
      history: createHistory(createDefaultRecipe()),
      toasts: [],
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('triggers portrait analysis on openPhoto and matting ONLY on-demand when bokeh > 0 or non-original backdrop is chosen', async () => {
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

      // Entering 背景 tab or switching to 消除 / 换底 MUST NOT eagerly trigger matting!
      useEditorStore.getState().setActiveTab('background');
      expect(useEditorStore.getState().backgroundSubTab).toBe('bokeh');
      expect(mattingSpy).not.toHaveBeenCalled();

      useEditorStore.getState().setBackgroundSubTab('erase');
      expect(useEditorStore.getState().backgroundSubTab).toBe('erase');
      expect(mattingSpy).not.toHaveBeenCalled();

      useEditorStore.getState().setBackgroundSubTab('replace');
      expect(useEditorStore.getState().backgroundSubTab).toBe('replace');
      expect(mattingSpy).not.toHaveBeenCalled();

      // Matting triggers strictly on-demand when user enables bokeh > 0 or picks a non-original backdrop
      useEditorStore.getState().setBackgroundSubTab('bokeh');
      useEditorStore.getState().setBackgroundParam('bokehBlur', 55, true);
      await vi.waitFor(() => expect(mattingSpy).toHaveBeenCalledTimes(1));
      await vi.waitFor(() => expect(useEditorStore.getState().activePhoto?.mattingStatus).toBe('ready'));

      // Switching to a solid backdrop auto-clears bokehBlur and does NOT re-fetch matting
      useEditorStore.getState().setBackgroundSubTab('replace');
      useEditorStore.getState().setBackgroundMode('solid', { solidColor: '#438EDB' });
      expect(useEditorStore.getState().history.present.bodyBg.background.mode).toBe('solid');
      expect(useEditorStore.getState().history.present.bodyBg.background.bokehBlur).toBe(0);
      expect(mattingSpy).toHaveBeenCalledTimes(1);

      // Undo reverts solid backdrop back to bokeh=55 cleanly
      useEditorStore.getState().undo();
      expect(useEditorStore.getState().history.present.bodyBg.background.mode).toBe('original');
      expect(useEditorStore.getState().history.present.bodyBg.background.bokehBlur).toBe(55);

      // Switching away and back does not re-fetch matting
      useEditorStore.getState().setActiveTab('adjust');
      useEditorStore.getState().setActiveTab('background');
      expect(mattingSpy).toHaveBeenCalledTimes(1);

      // Auto-color applies returned parameters as an undoable step
      await useEditorStore.getState().runAutoColor();
      expect(autoColorSpy).toHaveBeenCalledTimes(1);
      expect(useEditorStore.getState().history.present.color.exposure).toBe(0.25);
      expect(useEditorStore.getState().history.present.color.temp).toBe(8);

      // Multi-step back: close sheet -> exit active tab to presets -> go home -> exit(false)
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

  it('links presets directly to 调整 & 美颜 sliders without double-applying, and preserves manual tweaks (Option A)', () => {
    const store = useEditorStore.getState();

    // Select 奶油肌 (portrait-cream) -> default intensity 80
    store.selectPreset('portrait-cream');
    let recipe = useEditorStore.getState().history.present;
    expect(recipe.preset.id).toBe('portrait-cream');
    expect(recipe.preset.intensity).toBe(80);
    expect(recipe.preset.appliedColor).toBeDefined();
    expect(recipe.preset.appliedBeauty).toBeDefined();

    // Both 调整 sliders and 美颜 sliders reflect the preset directly!
    expect(recipe.color.exposure).toBeGreaterThan(0);
    expect(recipe.color.lutId).toBe('cream');
    expect(recipe.portrait.global.skin.neutralGray).toBeGreaterThan(0);
    expect(recipe.portrait.global.skin.whiten).toBeGreaterThan(0);
    expect(recipe.portrait.global.blemish.acne).toBeGreaterThan(0);
    expect(useEditorStore.getState().effectFeedback?.label).toContain('奶油肌');

    // composeRenderRecipe MUST NOT double-apply linked presets
    const composed = composeRenderRecipe(recipe, null);
    expect(composed).toBe(recipe);

    // Scaling intensity down to 40 scales both color and beauty smoothly
    const exp80 = recipe.color.exposure;
    const whiten80 = recipe.portrait.global.skin.whiten;
    store.setPresetIntensity(40);
    recipe = useEditorStore.getState().history.present;
    expect(recipe.color.exposure).toBeLessThan(exp80);
    expect(recipe.portrait.global.skin.whiten).toBeLessThan(whiten80);
    expect(recipe.portrait.global.skin.whiten).toBeGreaterThan(0);

    // Option A: user manually tweaks 美白 (+15) and 曝光 (+0.4) on top of the preset
    const baseWhiten = recipe.portrait.global.skin.whiten;
    const baseExp = recipe.color.exposure;
    store.setBeautyToolValue({ id: 'whiten', label: '美白', field: 'skin.whiten' }, baseWhiten + 15);
    store.setColorField('exposure', Math.round((baseExp + 0.4) * 100) / 100, true);

    // Switching to another preset (日系清新) preserves manual +15 whiten and +0.4 exposure WITHOUT stacking 奶油肌
    store.selectPreset('portrait-jfresh');
    const jpRecipe = useEditorStore.getState().history.present;
    expect(jpRecipe.preset.id).toBe('portrait-jfresh');
    const jpAppliedWhiten = jpRecipe.preset.appliedBeauty?.['skin.whiten'] ?? 0;
    const jpAppliedExp = jpRecipe.preset.appliedColor?.exposure ?? 0;
    expect(jpRecipe.portrait.global.skin.whiten).toBe(15 + jpAppliedWhiten);
    expect(jpRecipe.portrait.global.skin.neutralGray).toBe(Math.round(34 * 0.8));
    expect(jpRecipe.color.exposure).toBeCloseTo(0.4 + jpAppliedExp, 2);

    // Reverting to 原图 removes ONLY preset offsets, keeping user's manual +15 whiten and +0.4 exposure!
    store.selectPreset(null);
    const origRecipe = useEditorStore.getState().history.present;
    expect(origRecipe.preset.id).toBeNull();
    expect(origRecipe.color.lutId).toBeNull();
    expect(origRecipe.portrait.global.skin.whiten).toBe(15);
    expect(origRecipe.color.exposure).toBeCloseTo(0.4, 2);
    expect(origRecipe.portrait.global.skin.neutralGray).toBe(0);
  });

  it('AI 一键调色 with resetPreset clears preset color/LUT, writes 10 sliders + sceneLabel, and avoids double-stacking beauty on later preset switches', async () => {
    const autoColorSpy = vi.spyOn(aiClient, 'runAutoColor').mockResolvedValue({
      photoHash: 'h_ai_tone',
      temp: -6,
      tint: 3,
      exposure: 0.35,
      contrast: 12,
      highlights: -18,
      shadows: 24,
      whites: 6,
      blacks: -4,
      vibrance: 14,
      clarity: 8,
      sceneLabel: '逆光人像补光',
      timingMs: 14,
    });

    const rec = {
      id: 'photo_ai_tone',
      name: 'portrait.jpg',
      width: 1000,
      height: 1500,
      proxyWidth: 1000,
      proxyHeight: 1500,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(rec);
    await photoStore.putBlob(rec.id, 'proxy', fakeJpg);

    useEditorStore.setState({
      route: 'editor',
      activePhoto: {
        id: rec.id,
        name: rec.name,
        width: 1000,
        height: 1500,
        proxyWidth: 1000,
        proxyHeight: 1500,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:proxy',
        thumbUrl: 'blob:thumb',
        createdAt: 1000,
        updatedAt: 1000,
        stats: null,
        aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
        mattingStatus: 'idle',
      },
    });

    const origBmp = globalThis.createImageBitmap;
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });

    try {
      // First select a preset so both color+LUT and beauty are active, plus a manual whiten bump
      useEditorStore.getState().selectPreset('portrait-cream');
      const creamWhiten = useEditorStore.getState().history.present.portrait.global.skin.whiten;
      expect(creamWhiten).toBeGreaterThan(0);
      expect(useEditorStore.getState().history.present.color.lutId).toBe('cream');
      useEditorStore
        .getState()
        .setBeautyToolValue({ id: 'whiten', label: '美白', field: 'skin.whiten' }, creamWhiten + 20);

      // Run AI 一键调色 from PresetsTab (resetPreset: true)
      await useEditorStore.getState().runAutoColor({ resetPreset: true });
      expect(autoColorSpy).toHaveBeenCalledTimes(1);

      const next = useEditorStore.getState().history.present;
      expect(next.preset.id).toBeNull();
      expect(next.color.lutId).toBeNull();
      expect(next.color.temp).toBe(-6);
      expect(next.color.exposure).toBe(0.35);
      expect(next.color.vibrance).toBe(14);
      expect(next.color.clarity).toBe(8);
      // Beauty settings remain visible while still remembering appliedBeauty
      expect(next.portrait.global.skin.whiten).toBe(creamWhiten + 20);
      expect(useEditorStore.getState().effectFeedback?.label).toContain('逆光人像补光');
      expect(useEditorStore.getState().toasts.some((t) => t.message.includes('逆光人像补光'))).toBe(true);

      // Switching to 日系清新 afterwards MUST NOT double-stack 奶油肌's smooth=42 on top of 日系清新's 27!
      useEditorStore.getState().selectPreset('portrait-jfresh');
      const afterSwitch = useEditorStore.getState().history.present;
      expect(afterSwitch.portrait.global.skin.neutralGray).toBe(Math.round(34 * 0.8));
      expect(afterSwitch.portrait.global.blemish.acne).toBe(Math.round(40 * 0.8));

      // Reverting to 原图 removes ALL preset beauty, preserving ONLY the user's manual +20 whiten!
      useEditorStore.getState().selectPreset(null);
      const afterOrig = useEditorStore.getState().history.present;
      expect(afterOrig.portrait.global.skin.neutralGray).toBe(0);
      expect(afterOrig.portrait.global.blemish.acne).toBe(0);
      expect(afterOrig.portrait.global.skin.whiten).toBe(20);
    } finally {
      globalThis.createImageBitmap = origBmp;
      await photoStore.delete(rec.id);
    }
  });

  it('stores Stage 1b ColorNet-Pro aiLutDataUrl at full 100 intensity on runAutoColor', async () => {
    const fakeAiLut = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const autoColorSpy = vi.spyOn(aiClient, 'runAutoColor').mockResolvedValue({
      photoHash: 'h_pro',
      temp: 4,
      tint: -1,
      exposure: 0.18,
      contrast: 8,
      highlights: -10,
      shadows: 14,
      whites: 3,
      blacks: -2,
      vibrance: 10,
      clarity: 6,
      sceneLabel: '通透影调 · 色彩增强',
      aiLutDataUrl: fakeAiLut,
      engine: 'colornet_pro',
      style: 0,
      timingMs: 7,
    });

    const rec = {
      id: 'photo_pro_lut',
      name: 'portrait.jpg',
      width: 1000,
      height: 1500,
      proxyWidth: 1000,
      proxyHeight: 1500,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(rec);
    await photoStore.putBlob(rec.id, 'proxy', fakeJpg);

    useEditorStore.setState({
      route: 'editor',
      activePhoto: {
        id: rec.id,
        name: rec.name,
        width: 1000,
        height: 1500,
        proxyWidth: 1000,
        proxyHeight: 1500,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:proxy-pro',
        thumbUrl: 'blob:thumb-pro',
        createdAt: 1000,
        updatedAt: 1000,
        stats: null,
        aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
        mattingStatus: 'idle',
      },
    });

    const origBmp = globalThis.createImageBitmap;
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });
    try {
      await useEditorStore.getState().runAutoColor({ resetPreset: true, style: 0 });
      expect(autoColorSpy).toHaveBeenCalledTimes(1);
      const color = useEditorStore.getState().history.present.color;
      expect(color.aiLutDataUrl).toBe(fakeAiLut);
      expect(color.aiLutIntensity).toBe(100);
      expect(color.exposure).toBe(0.18);
    } finally {
      globalThis.createImageBitmap = origBmp;
      await photoStore.delete(rec.id);
    }
  });

  it('opens /free single-photo trial purely in memory, triggers non-deep analysis, supports export blob, and cleans up on goHome', async () => {
    const imgProc = await import('../../lib/imageProcessing');
    const origBlob = new Blob([new Uint8Array(128)], { type: 'image/jpeg' });
    const proxyBlob = new Blob([new Uint8Array(96)], { type: 'image/jpeg' });
    const thumbBlob = new Blob([new Uint8Array(32)], { type: 'image/jpeg' });
    vi.spyOn(imgProc, 'importImage').mockResolvedValue({
      original: origBlob,
      width: 1600,
      height: 2000,
      mimeType: 'image/jpeg',
      proxy: { blob: proxyBlob, width: 800, height: 1000 },
      thumb: { blob: thumbBlob, width: 256, height: 320 },
    });
    vi.spyOn(imgProc, 'downscaleBlob').mockResolvedValue(proxyBlob);
    const analyzeSpy = vi.spyOn(aiClient, 'analyzePortrait').mockResolvedValue({
      photoHash: 'h_free_1',
      width: 800,
      height: 1000,
      faces: [],
      pose: null,
      masks: { person: '/api/cache/g_ip_gid_portrait/mask_person.png' },
      deltas: {
        neutralGrayDelta: '/api/cache/g_ip_gid_portrait/ng.png',
        blemishDelta: '/api/cache/g_ip_gid_portrait/blem.jpg',
        wrinkleDelta: '/api/cache/g_ip_gid_portrait/wrinkle.jpg',
      },
      cleanBgPlate: '',
      timingMs: 10,
    });
    const putSpy = vi.spyOn(photoStore, 'put');

    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;
    let urlSeq = 0;
    URL.createObjectURL = vi.fn(() => `blob:free-${++urlSeq}`);
    URL.revokeObjectURL = vi.fn();

    try {
      await useEditorStore.getState().openFreeTrialPhoto({ blob: origBlob, name: 'guest_shot.jpg' });
      const st = useEditorStore.getState();
      expect(st.route).toBe('editor');
      expect(st.activePhoto?.freeTrial).toBe(true);
      expect(st.activePhoto?.name).toBe('guest_shot.jpg');
      // Must NOT persist free-trial photo into IndexedDB photoStore
      expect(putSpy).not.toHaveBeenCalled();

      await vi.waitFor(() => expect(analyzeSpy).toHaveBeenCalledTimes(1));

      // Export helper returns the in-memory original blob
      const exportBlob = await useEditorStore.getState().getActiveOriginalBlob();
      expect(exportBlob).toBe(origBlob);

      // Leaving editor cleans up cleanly without persisting
      useEditorStore.getState().goHome();
      expect(useEditorStore.getState().route).toBe('home');
      expect(useEditorStore.getState().activePhoto).toBeNull();
      expect(putSpy).not.toHaveBeenCalled();
    } finally {
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
    }
  });

  it('supports arbitrary step jump without discarding future steps, recipe diffing, and safe two-step compare tracking', () => {
    // 1. Pure history jumpToIndex preserves future entries and metadata labels
    let h = createHistory(0, '原图');
    h = setPresent(h, 1, true, 50, '第一步');
    h = setPresent(h, 2, true, 50, '第二步');
    h = setPresent(h, 3, true, 50, '第三步');

    const jumpedBack = jumpToIndex(h, 1);
    expect(jumpedBack.present).toBe(1);
    expect(jumpedBack.past).toEqual([0]);
    expect(jumpedBack.future).toEqual([2, 3]);
    const tl = getHistoryTimeline(jumpedBack);
    expect(tl.currentIndex).toBe(1);
    expect(tl.entries.map((e) => e.meta.label)).toEqual(['原图', '第一步', '第二步', '第三步']);
    expect(tl.entries[2].isFuture).toBe(true);
    expect(tl.entries[3].isFuture).toBe(true);

    const jumpedForward = jumpToIndex(jumpedBack, 3);
    expect(jumpedForward.present).toBe(3);
    expect(jumpedForward.past).toEqual([0, 1, 2]);
    expect(jumpedForward.future).toEqual([]);

    // 2. diffRecipes & inferRecipeStepLabel
    const r0 = createDefaultRecipe();
    const r1 = createDefaultRecipe();
    r1.color.exposure = 0.45;
    r1.portrait.global.skin.whiten = 35;
    const diffs = diffRecipes(r0, r1);
    expect(diffs.some((d) => d.label === '曝光' && d.to === '+0.45')).toBe(true);
    expect(diffs.some((d) => d.label === '美白' && d.to === '35')).toBe(true);
    expect(inferRecipeStepLabel(r0, r1)).toContain('曝光');

    // 3. Store-level history jump + A/B compare pin + split toggle + branch reconciliation
    const store = useEditorStore.getState();
    store.setHistoryCompareIndex(null);
    store.selectPreset('portrait-cream'); // step 1
    store.setColorField('contrast', 18, true); // step 2
    store.setBackgroundParam('bokehBlur', 55, true); // step 3

    let s = useEditorStore.getState();
    const timeline3 = getHistoryTimeline(s.history);
    expect(timeline3.entries.length).toBe(4);
    expect(timeline3.entries[1].meta.label).toContain('奶油肌');
    expect(timeline3.entries[2].meta.label).toContain('对比度');
    expect(timeline3.entries[3].meta.label).toBe('背景虚化 55');

    // Jump back to step 0 (原图) without losing steps 1..3
    store.jumpToHistory(0);
    s = useEditorStore.getState();
    expect(s.history.past.length).toBe(0);
    expect(s.history.future.length).toBe(3);
    expect(s.history.present.preset.id).toBeNull();

    // Pin step 0 as Benchmark A and jump to step 2 as B, then enable split-screen
    store.setHistoryCompareIndex(0);
    store.jumpToHistory(2);
    store.setCompareSplitMode(true);
    s = useEditorStore.getState();
    expect(s.historyCompareIndex).toBe(0);
    expect(s.compareSplitMode).toBe(true);
    expect(s.history.present.color.contrast).toBe(18);
    expect(s.history.future.length).toBe(1);

    // Pin future step 3, then make a new edit from step 2 -> future truncated, stale compare pin clears safely!
    store.setHistoryCompareIndex(3);
    store.setColorField('temp', 12, true);
    s = useEditorStore.getState();
    expect(s.historyCompareIndex).toBeNull();
    expect(s.compareSplitMode).toBe(false);
    expect(s.history.present.color.temp).toBe(12);
  });

  it('AI 一键精修 combines tone + natural beauty into ONE undoable history step when face is detected, and tone-only when no face', async () => {
    const fakeAiLut =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const autoColorSpy = vi.spyOn(aiClient, 'runAutoColor').mockResolvedValue({
      photoHash: 'h_retouch',
      temp: 6,
      tint: -1,
      exposure: 0.22,
      contrast: 9,
      highlights: -12,
      shadows: 16,
      whites: 4,
      blacks: -2,
      vibrance: 11,
      clarity: 5,
      sceneLabel: '自然人像',
      aiLutDataUrl: fakeAiLut,
      engine: 'colornet_pro',
      style: 0,
      timingMs: 8,
    });

    const rec = {
      id: 'photo_auto_retouch',
      name: 'portrait.jpg',
      width: 1000,
      height: 1500,
      proxyWidth: 1000,
      proxyHeight: 1500,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(rec);
    await photoStore.putBlob(rec.id, 'proxy', fakeJpg);

    const origBmp = globalThis.createImageBitmap;
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });

    try {
      // Case A: Face detected -> applies BOTH tone + natural beauty in ONE step
      useEditorStore.setState({
        route: 'editor',
        history: createHistory(createDefaultRecipe(), '原图'),
        activePhoto: {
          id: rec.id,
          name: rec.name,
          width: 1000,
          height: 1500,
          proxyWidth: 1000,
          proxyHeight: 1500,
          mimeType: 'image/jpeg',
          proxyUrl: 'blob:proxy-rt',
          thumbUrl: 'blob:thumb-rt',
          createdAt: 1000,
          updatedAt: 1000,
          stats: null,
          aiAssets: {
            status: 'ready',
            faces: [
              {
                id: 'face_0',
                label: '人像 1',
                role: 'female_adult',
                bbox: [0.2, 0.18, 0.42, 0.44],
                landmarks: [],
                keyPoints: {},
              },
            ],
            pose: null,
            masks: {},
          },
          mattingStatus: 'idle',
        },
      });

      await useEditorStore.getState().runAutoRetouch({ resetPreset: true });
      let st = useEditorStore.getState();
      expect(st.history.past.length).toBe(1);
      expect(st.history.presentMeta?.label).toBe('AI 一键精修 · 自然人像');
      expect(st.history.present.color.exposure).toBe(0.22);
      expect(st.history.present.color.aiLutDataUrl).toBe(fakeAiLut);
      expect(st.history.present.beautyAuto?.amount).toBe(60);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(42);
      expect(st.history.present.portrait.global.blemish.acne).toBe(48);

      // Single undo reverts BOTH tone and beauty together
      st.undo();
      st = useEditorStore.getState();
      expect(st.history.present.color.exposure).toBe(0);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(0);

      // Case B: No face detected -> applies tone only, leaves beauty at 0
      useEditorStore.setState((s) => ({
        history: createHistory(createDefaultRecipe(), '原图'),
        activePhoto: s.activePhoto
          ? {
              ...s.activePhoto,
              aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
            }
          : null,
      }));
      await useEditorStore.getState().runAutoRetouch({ resetPreset: true });
      st = useEditorStore.getState();
      expect(st.history.past.length).toBe(1);
      expect(st.history.present.color.exposure).toBe(0.22);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(0);
      expect(st.history.present.beautyAuto?.amount ?? 0).toBe(0);

      // Case C: clearBeauty (无美颜) zeroes beauty while keeping preset color/LUT intact
      useEditorStore.getState().selectPreset('portrait-cream');
      expect(useEditorStore.getState().history.present.portrait.global.skin.neutralGray).toBeGreaterThan(0);
      const creamExp = useEditorStore.getState().history.present.color.exposure;
      expect(useEditorStore.getState().history.present.color.lutId).toBe('cream');

      const beforeClearPast = useEditorStore.getState().history.past.length;
      useEditorStore.getState().clearBeauty();
      st = useEditorStore.getState();
      expect(st.history.past.length).toBe(beforeClearPast + 1);
      expect(st.history.presentMeta?.label).toBe('无美颜');
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(0);
      expect(st.history.present.portrait.global.skin.whiten).toBe(0);
      expect(st.history.present.portrait.global.blemish.acne).toBe(0);
      expect(st.history.present.color.exposure).toBe(creamExp);
      expect(st.history.present.color.lutId).toBe('cream');
      expect(st.history.present.preset.id).toBe('portrait-cream');

      // Calling clearBeauty again when already 0 is a no-op (no extra history step)
      const afterClearPast = st.history.past.length;
      useEditorStore.getState().clearBeauty();
      expect(useEditorStore.getState().history.past.length).toBe(afterClearPast);

      // Case D (Regression): AI 一键精修 -> switching to an AI preset MUST NOT double-stack exposure/whites!
      const s1Lut = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
      useEditorStore.setState((s) => ({
        history: createHistory(createDefaultRecipe(), '原图'),
        activePhoto: s.activePhoto
          ? {
              ...s.activePhoto,
              aiRecommendedPresets: [
                {
                  id: 'ai-rec-s1',
                  name: 'AI 富士负片',
                  subtitle: '富士经典负片',
                  category: 'portrait',
                  scope: 'color',
                  tags: ['AI定制'],
                  previewGradient: '',
                  aiLutDataUrl: s1Lut,
                  lutZones: 3,
                  lutIntensity: 100,
                  color: { exposure: 0.35, whites: 10, contrast: 12, vibrance: -10 },
                  adaptive: { exposure: 0, wb: 0, tone: 0 },
                  isDynamicAi: true,
                },
              ],
            }
          : null,
      }));
      await useEditorStore.getState().runAutoRetouch({ resetPreset: true });
      expect(useEditorStore.getState().history.present.color.exposure).toBe(0.22);
      expect(useEditorStore.getState().history.present.color.whites).toBe(4);
      expect(useEditorStore.getState().history.present.preset.appliedColor?.exposure).toBe(0.22);
      expect(useEditorStore.getState().history.present.preset.appliedAiLut).toBe(true);

      // Switching to AI 富士负片 replaces AI 一键精修's sliders cleanly (0.35, NOT 0.22 + 0.35 = 0.57!)
      useEditorStore.getState().selectPreset('ai-rec-s1');
      const afterS1 = useEditorStore.getState().history.present;
      expect(afterS1.color.exposure).toBeCloseTo(0.35, 2);
      expect(afterS1.color.whites).toBe(10);
      expect(afterS1.color.contrast).toBe(12);
      expect(afterS1.color.aiLutDataUrl).toBe(s1Lut);

      // Reverting to 无预设 after fallback AI 一键精修 clears AI color sliders & LUT cleanly while preserving manual tweaks
      await useEditorStore.getState().runAutoRetouch({ resetPreset: true });
      useEditorStore.getState().setColorField('exposure', 0.32, true); // +0.10 manual tweak on top of 0.22
      useEditorStore.getState().selectPreset(null);
      const afterOrigAuto = useEditorStore.getState().history.present;
      expect(afterOrigAuto.color.exposure).toBeCloseTo(0.1, 2);
      expect(afterOrigAuto.color.whites).toBe(0);
      expect(afterOrigAuto.color.aiLutDataUrl).toBeNull();
      expect(useEditorStore.getState().history.presentMeta?.label).toBe('无预设');

      // Case E: Production linked flow — when per-photo AI recommendations are ready, AI 一键精修
      // auto-selects the #1 "最佳" AI card (preset.id + intensity=100) + turns on orthogonal natural beauty;
      // switching presets & tapping 无预设 NEVER loses beauty or double-stacks color/beauty!
      const s0Lut = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
      autoColorSpy.mockClear();
      useEditorStore.setState((s) => ({
        history: createHistory(createDefaultRecipe(), '原图'),
        activePhoto: s.activePhoto
          ? {
              ...s.activePhoto,
              presetRecStatus: 'ready',
              aiAssets: {
                status: 'ready',
                faces: [
                  {
                    id: 'face-1',
                    label: '人像 1',
                    role: 'female_adult',
                    bbox: [0.2, 0.18, 0.42, 0.44],
                    landmarks: [],
                    keyPoints: {},
                  },
                ],
                pose: null,
                masks: {},
              },
              aiRecommendedPresets: [
                {
                  id: 'ai-rec-s0',
                  name: 'AI 清透',
                  subtitle: '商业清透',
                  category: 'portrait',
                  scope: 'color',
                  tags: ['AI定制'],
                  badge: '最佳',
                  previewGradient: '',
                  aiLutDataUrl: s0Lut,
                  lutZones: 3,
                  lutIntensity: 100,
                  color: { exposure: 0.18, contrast: 8, vibrance: 6 },
                  adaptive: { exposure: 0, wb: 0, tone: 0 },
                  isDynamicAi: true,
                },
                {
                  id: 'ai-rec-s1',
                  name: 'AI 富士负片',
                  subtitle: '富士经典负片',
                  category: 'portrait',
                  scope: 'color',
                  tags: ['AI定制'],
                  badge: 'AI',
                  previewGradient: '',
                  aiLutDataUrl: s1Lut,
                  lutZones: 3,
                  lutIntensity: 100,
                  color: { exposure: 0.35, whites: 10, contrast: 12, vibrance: -10 },
                  adaptive: { exposure: 0, wb: 0, tone: 0 },
                  isDynamicAi: true,
                },
              ],
            }
          : null,
      }));

      await useEditorStore.getState().runAutoRetouch({ resetPreset: true });
      expect(autoColorSpy).not.toHaveBeenCalled(); // Reuses ready #1 recommendation directly!
      let linked = useEditorStore.getState();
      expect(linked.history.present.preset.id).toBe('ai-rec-s0');
      expect(linked.history.present.preset.name).toBe('AI 清透');
      expect(linked.history.present.preset.intensity).toBe(100);
      expect(linked.history.present.color.exposure).toBeCloseTo(0.18, 2);
      expect(linked.history.present.color.aiLutDataUrl).toBe(s0Lut);
      expect(linked.history.present.beautyAuto?.amount).toBe(60);
      expect(linked.history.present.portrait.global.skin.neutralGray).toBe(42);
      expect(linked.history.presentMeta?.label).toBe('AI 一键精修 · AI 清透');

      // Switch to AI 富士负片 -> replaces color cleanly, keeps beauty untouched
      linked.selectPreset('ai-rec-s1');
      linked = useEditorStore.getState();
      expect(linked.history.present.preset.id).toBe('ai-rec-s1');
      expect(linked.history.present.color.exposure).toBeCloseTo(0.35, 2);
      expect(linked.history.present.color.aiLutDataUrl).toBe(s1Lut);
      expect(linked.history.present.portrait.global.skin.neutralGray).toBe(42);

      // Tap 无预设 -> clears color preset only, preserves natural beauty!
      linked.selectPreset(null);
      linked = useEditorStore.getState();
      expect(linked.history.present.preset.id).toBeNull();
      expect(linked.history.present.color.exposure).toBe(0);
      expect(linked.history.present.color.aiLutDataUrl).toBeNull();
      expect(linked.history.present.portrait.global.skin.neutralGray).toBe(42);
      expect(linked.history.presentMeta?.label).toBe('无预设');

      // Tapping 无预设 again when already clean is a no-op (no duplicate history step)
      const pastLenBeforeNoop = linked.history.past.length;
      linked.selectPreset(null);
      expect(useEditorStore.getState().history.past.length).toBe(pastLenBeforeNoop);

      // Tap back to AI 清透 -> exact AI 一键精修 color + beauty restored cleanly!
      useEditorStore.getState().selectPreset('ai-rec-s0');
      linked = useEditorStore.getState();
      expect(linked.history.present.preset.id).toBe('ai-rec-s0');
      expect(linked.history.present.color.exposure).toBeCloseTo(0.18, 2);
      expect(linked.history.present.color.aiLutDataUrl).toBe(s0Lut);
      expect(linked.history.present.portrait.global.skin.neutralGray).toBe(42);
    } finally {
      globalThis.createImageBitmap = origBmp;
      await photoStore.delete(rec.id);
    }
  });

  it('fetches per-photo AI recommended presets, applies dynamic AI LUT + sliders, scales with intensity, and cleans up on preset switch', async () => {
    const fakeAiLut =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const recSpy = vi.spyOn(aiClient, 'recommendPresets').mockResolvedValue({
      photoHash: 'h_rec_1',
      sceneSummary: '逆光暖调人像',
      sceneTags: ['人像', '逆光'],
      hasPortrait: true,
      engine: 'colornet_pro',
      customPresets: [
        {
          id: 'ai-rec-s0',
          name: 'AI 通透',
          subtitle: 'AI 专属调色 · 清透平衡',
          reason: '逆光提亮 · 肤色校正',
          badge: '最佳',
          style: 0,
          engine: 'colornet_pro',
          dualLut: false,
          previewGradient: 'linear-gradient(135deg, #f3dfd2 0%, #5b4942 100%)',
          color: { exposure: 0.3, shadows: 20, highlights: -14, temp: -4 },
          aiLutDataUrl: fakeAiLut,
          lutIntensity: 100,
          beauty: { 'skin.neutralGray': 36, 'blemish.acne': 44 },
        },
      ],
      builtinRecommendations: [
        { id: 'mood-sunsetgold', score: 0.91, reason: '适配逆光日落暖阳' },
        { id: 'portrait-cream', score: 0.85, reason: '柔和提亮人像' },
      ],
      timingMs: 38,
    });

    const rec = {
      id: 'photo_rec_1',
      name: 'backlit.jpg',
      width: 1000,
      height: 1500,
      proxyWidth: 1000,
      proxyHeight: 1500,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(rec);
    await photoStore.putBlob(rec.id, 'proxy', fakeJpg);

    const origBmp = globalThis.createImageBitmap;
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });

    try {
      useEditorStore.setState({
        route: 'editor',
        history: createHistory(createDefaultRecipe(), '原图'),
        activePhoto: {
          id: rec.id,
          name: rec.name,
          width: 1000,
          height: 1500,
          proxyWidth: 1000,
          proxyHeight: 1500,
          mimeType: 'image/jpeg',
          proxyUrl: 'blob:proxy-rec',
          thumbUrl: 'blob:thumb-rec',
          createdAt: 1000,
          updatedAt: 1000,
          stats: null,
          aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
          mattingStatus: 'idle',
        },
      });

      await useEditorStore.getState().fetchPresetRecommendations();
      expect(recSpy).toHaveBeenCalledTimes(1);

      let st = useEditorStore.getState();
      expect(st.activePhoto?.presetRecStatus).toBe('ready');
      expect(st.activePhoto?.sceneSummary).toBe('逆光暖调人像');
      expect(st.activePhoto?.aiRecommendedPresets?.length).toBe(1);
      expect(st.activePhoto?.recommendedBuiltinIds?.[0]?.id).toBe('mood-sunsetgold');

      // Select dynamic AI custom preset -> defaults to 100% intensity, applies sliders + AI LUT + beauty
      st.selectPreset('ai-rec-s0');
      st = useEditorStore.getState();
      expect(st.history.presentMeta?.label).toBe('AI 推荐 · AI 通透');
      expect(st.history.present.preset.id).toBe('ai-rec-s0');
      expect(st.history.present.preset.intensity).toBe(100);
      expect(st.history.present.preset.appliedAiLut).toBe(true);
      expect(st.history.present.color.exposure).toBe(0.3);
      expect(st.history.present.color.aiLutDataUrl).toBe(fakeAiLut);
      expect(st.history.present.color.aiLutIntensity).toBe(100);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(36);

      // Drag intensity to 50% -> scales sliders, AI LUT intensity, and beauty proportionally
      st.setPresetIntensity(50);
      st = useEditorStore.getState();
      expect(st.history.present.color.exposure).toBe(0.15);
      expect(st.history.present.color.aiLutIntensity).toBe(50);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(18);

      // Pin this AI preset as a protected snapshot before switching to another preset
      st.toggleHistorySnapshot();
      expect(useEditorStore.getState().history.presentMeta?.pinned).toBe(true);

      // Switch to a built-in preset -> strips dynamic AI LUT & old sliders cleanly, creates new step because snapshot is pinned
      st.selectPreset('portrait-cream');
      st = useEditorStore.getState();
      expect(st.history.present.preset.id).toBe('portrait-cream');
      expect(st.history.present.color.aiLutDataUrl).toBeNull();
      expect(st.history.present.color.aiLutIntensity).toBe(0);
      expect(st.history.present.color.lutId).toBe('cream');

      // Undo restores pinned dynamic AI preset cleanly
      st.undo();
      st = useEditorStore.getState();
      expect(st.history.present.preset.id).toBe('ai-rec-s0');
      expect(st.history.present.color.aiLutDataUrl).toBe(fakeAiLut);
    } finally {
      globalThis.createImageBitmap = origBmp;
      await photoStore.delete(rec.id);
    }
  });

  it('exposes only non-overlapping style categories (film/mood/bw) and refuses silent proxy downgrade on server original failure', async () => {
    const { getPresetCategories, findPreset } = await import('../../features/presets/presetApi');
    expect(getPresetCategories().map((c) => c.id)).toEqual(['film', 'mood', 'bw']);
    // Legacy portrait presets still resolve for backward compatibility with saved recipes
    expect(findPreset('portrait-cream')?.id).toBe('portrait-cream');

    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn().mockRejectedValue(new Error('network timeout')) as unknown as typeof fetch;
    try {
      useEditorStore.setState({
        route: 'editor',
        activePhoto: {
          id: 'tsk_orig_fail',
          name: 'dslr.jpg',
          width: 6000,
          height: 4000,
          proxyWidth: 2048,
          proxyHeight: 1365,
          mimeType: 'image/jpeg',
          proxyUrl: 'blob:proxy-2k',
          thumbUrl: 'blob:thumb',
          createdAt: 1000,
          updatedAt: 1000,
          stats: null,
          aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
          mattingStatus: 'idle',
          serverTaskId: 'tsk_orig_fail',
          serverProjectId: 'prj_1',
          serverOriginalUrl: '/api/tasks/tsk_orig_fail/files/original',
        },
      });
      await expect(useEditorStore.getState().getActiveOriginalBlob()).rejects.toThrow(/原图下载失败/);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('auto-activates AI 一键精修 once on fresh photos (undoable to 原图), respects user preemption, and never overwrites edited photos', async () => {
    const autoLut =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
    const analyzeSpy = vi.spyOn(aiClient, 'analyzePortrait').mockResolvedValue({
      photoHash: 'h_auto_init',
      width: 800,
      height: 1000,
      faces: [
        {
          id: 'face-1',
          label: '人像 1',
          role: 'female_adult',
          bbox: [0.2, 0.18, 0.42, 0.44],
          landmarks: [],
          keyPoints: {},
        },
      ],
      pose: null,
      masks: {},
      deltas: { neutralGrayDelta: '', blemishDelta: '', wrinkleDelta: '' },
      cleanBgPlate: '',
      timingMs: 5,
    });
    const recSpy = vi.spyOn(aiClient, 'recommendPresets').mockResolvedValue({
      photoHash: 'h_auto_init',
      sceneSummary: '自然光人像',
      sceneTags: ['portrait'],
      hasPortrait: true,
      engine: 'colornet_promax_v5',
      customPresets: [
        {
          id: 'ai-rec-s0',
          name: 'AI 清透',
          subtitle: '商业清透',
          reason: '清透肤色 · 立体光影',
          badge: '最佳',
          style: 0,
          engine: 'colornet_promax_v5',
          dualLut: true,
          lutZones: 3,
          previewGradient: 'linear-gradient(#111,#222)',
          color: { exposure: 0.24, contrast: 9, vibrance: 6 },
          aiLutDataUrl: autoLut,
          lutIntensity: 100,
          beauty: {},
        },
      ],
      builtinRecommendations: [],
      timingMs: 6,
    });

    const origBmp = globalThis.createImageBitmap;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;
    let urlSeq = 0;
    URL.createObjectURL = vi.fn(() => `blob:auto-${++urlSeq}`);
    URL.revokeObjectURL = vi.fn();
    globalThis.createImageBitmap = vi.fn().mockResolvedValue({
      width: 800,
      height: 1000,
      close: vi.fn(),
    });

    const freshRec = {
      id: 'photo_auto_fresh',
      name: 'fresh.jpg',
      width: 800,
      height: 1000,
      proxyWidth: 800,
      proxyHeight: 1000,
      mimeType: 'image/jpeg',
      createdAt: 1000,
      updatedAt: 1000,
      recipe: createDefaultRecipe(),
    };
    const editedRecipe = createDefaultRecipe();
    editedRecipe.color.exposure = 0.45;
    const editedRec = {
      ...freshRec,
      id: 'photo_auto_edited',
      name: 'edited.jpg',
      recipe: editedRecipe,
    };
    const fakeJpg = new Blob([new Uint8Array(64)], { type: 'image/jpeg' });
    await photoStore.put(freshRec);
    await photoStore.putBlob(freshRec.id, 'proxy', fakeJpg);
    await photoStore.put(editedRec);
    await photoStore.putBlob(editedRec.id, 'proxy', fakeJpg);

    try {
      // 1. Fresh untouched photo -> automatically applies #1 AI preset + natural beauty in ONE undoable step!
      await useEditorStore.getState().openPhoto(freshRec.id);
      await vi.waitFor(() => {
        const s = useEditorStore.getState();
        expect(s.activePhoto?.autoRetouchPending).toBe(false);
        expect(s.history.past.length).toBe(1);
      });

      let st = useEditorStore.getState();
      expect(analyzeSpy).toHaveBeenCalledTimes(1);
      expect(recSpy).toHaveBeenCalledTimes(1);
      expect(st.history.presentMeta?.label).toBe('AI 一键精修 · AI 清透');
      expect(st.history.present.preset.id).toBe('ai-rec-s0');
      expect(st.history.present.preset.intensity).toBe(100);
      expect(st.history.present.color.exposure).toBeCloseTo(0.24, 2);
      expect(st.history.present.color.aiLutDataUrl).toBe(autoLut);
      expect(st.history.present.beautyAuto?.amount).toBe(60);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(42);

      // 2. Single Undo cleanly returns to step 0 原图 and NEVER re-triggers auto-retouch
      st.undo();
      st = useEditorStore.getState();
      expect(st.history.past.length).toBe(0);
      expect(st.history.present.preset.id).toBeNull();
      expect(st.history.present.color.exposure).toBe(0);
      expect(st.history.present.portrait.global.skin.neutralGray).toBe(0);
      expect(st.activePhoto?.autoRetouchPending).toBe(false);

      // 3. Reopening an already-edited photo NEVER triggers auto-retouch or overwrites saved edits
      await useEditorStore.getState().openPhoto(editedRec.id);
      await vi.waitFor(() => expect(useEditorStore.getState().activePhoto?.presetRecStatus).toBe('ready'));
      st = useEditorStore.getState();
      expect(st.activePhoto?.autoRetouchPending).toBe(false);
      expect(st.history.past.length).toBe(0);
      expect(st.history.presentMeta?.label).toBe('已保存版本');
      expect(st.history.present.color.exposure).toBeCloseTo(0.45, 2);
      expect(st.history.present.preset.id).toBeNull();

      // 4. User preemption: manual edit before recommendations finish cancels initial auto-retouch
      let resolveDelayedRec!: (v: Awaited<ReturnType<typeof aiClient.recommendPresets>>) => void;
      recSpy.mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveDelayedRec = resolve;
          })
      );
      await useEditorStore.getState().openPhoto(freshRec.id);
      expect(useEditorStore.getState().activePhoto?.autoRetouchPending).toBe(true);
      // User immediately makes a manual edit
      useEditorStore.getState().setColorField('contrast', 18, true);
      expect(useEditorStore.getState().activePhoto?.autoRetouchPending).toBe(false);

      // Wait for fetchPresetRecommendations to reach recommendPresets(), then resolve it -> must NOT overwrite user's contrast edit!
      await vi.waitFor(() => expect(typeof resolveDelayedRec).toBe('function'));
      resolveDelayedRec({
        photoHash: 'h_auto_delayed',
        sceneSummary: '自然光人像',
        sceneTags: ['portrait'],
        hasPortrait: true,
        engine: 'colornet_promax_v5',
        customPresets: [
          {
            id: 'ai-rec-s0',
            name: 'AI 清透',
            subtitle: '商业清透',
            reason: '清透肤色',
            badge: '最佳',
            style: 0,
            engine: 'colornet_promax_v5',
            dualLut: true,
            lutZones: 3,
            previewGradient: '',
            color: { exposure: 0.24, contrast: 9 },
            aiLutDataUrl: autoLut,
            lutIntensity: 100,
            beauty: {},
          },
        ],
        builtinRecommendations: [],
        timingMs: 6,
      });
      await vi.waitFor(() => expect(useEditorStore.getState().activePhoto?.presetRecStatus).toBe('ready'));
      st = useEditorStore.getState();
      expect(st.history.present.preset.id).toBeNull();
      expect(st.history.present.color.contrast).toBe(18);
      expect(st.history.present.color.exposure).toBe(0);
    } finally {
      globalThis.createImageBitmap = origBmp;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
      await photoStore.delete(freshRec.id);
      await photoStore.delete(editedRec.id);
    }
  });

  it('coalesces repeated same-dimension edits, auto-dedupes reverts to baseline, and protects pinned snapshots', () => {
    const store = useEditorStore.getState();

    // 1. Repeated preset trials coalesce into ONE step instead of flooding History
    store.selectPreset('portrait-cream');
    store.selectPreset('portrait-jfresh');
    store.selectPreset('film-portra400');
    let tl = getHistoryTimeline(useEditorStore.getState().history);
    expect(tl.entries.length).toBe(2); // [原图, 预设 · ...]
    expect(tl.entries[1].meta.mergeKey).toBe('preset');
    expect(useEditorStore.getState().history.present.preset.id).toBe('film-portra400');

    // Reverting preset back to null matches exact step 0 baseline -> auto-dedupes the step!
    store.selectPreset(null);
    tl = getHistoryTimeline(useEditorStore.getState().history);
    expect(tl.entries.length).toBe(1);
    expect(tl.entries[0].meta.label).toBe('原图');

    // 2. Repeated tweaks to the same color slider coalesce; switching slider creates a new step
    store.setColorField('exposure', 0.25, true);
    store.setColorField('exposure', 0.6, true);
    store.setColorField('exposure', 0.85, true);
    tl = getHistoryTimeline(useEditorStore.getState().history);
    expect(tl.entries.length).toBe(2);
    expect(tl.entries[1].meta.label).toBe('曝光 +0.85');

    // Reverting exposure back to 0 auto-dedupes cleanly
    store.setColorField('exposure', 0, true);
    expect(getHistoryTimeline(useEditorStore.getState().history).entries.length).toBe(1);

    // 3. Repeated backdrop color picks coalesce into ONE step with exact swatch label
    store.setBackgroundMode('solid', { solidColor: '#438EDB' });
    store.setBackgroundMode('solid', { solidColor: '#D93B3F' });
    store.setBackgroundMode('solid', { solidColor: '#F7F8FA' });
    tl = getHistoryTimeline(useEditorStore.getState().history);
    expect(tl.entries.length).toBe(2);
    expect(tl.entries[1].meta.label).toBe('换底 · 纯色 · 纯净白');
    expect(tl.entries[1].meta.mergeKey).toBe('bg:replace');

    // 4. Pinning as a Snapshot protects it from being overwritten by subsequent same-dimension edits
    store.toggleHistorySnapshot();
    expect(useEditorStore.getState().history.presentMeta?.pinned).toBe(true);
    expect(useEditorStore.getState().history.presentMeta?.snapshotName).toBe('快照 1');

    store.setBackgroundMode('solid', { solidColor: '#438EDB' });
    tl = getHistoryTimeline(useEditorStore.getState().history);
    expect(tl.entries.length).toBe(3); // [原图, 快照1(纯净白), 换底·证件蓝]
    expect(tl.entries[1].meta.pinned).toBe(true);
    expect(tl.entries[2].meta.label).toBe('换底 · 纯色 · 证件蓝');
  });

  it('tracks AI 超清 (clarityEnabled) in History and syncs activePhoto proxy/clarity state on undo/redo/jump', async () => {
    useEditorStore.setState({
      route: 'editor',
      history: createHistory(createDefaultRecipe(), '原图'),
      activePhoto: {
        id: 'photo_clarity_hist',
        name: 'shot.jpg',
        width: 800,
        height: 1000,
        proxyWidth: 800,
        proxyHeight: 1000,
        mimeType: 'image/jpeg',
        proxyUrl: 'blob:orig-proxy',
        thumbUrl: 'blob:thumb',
        createdAt: 1000,
        updatedAt: 1000,
        stats: null,
        aiAssets: { status: 'ready', faces: [], pose: null, masks: {} },
        mattingStatus: 'idle',
        clarityStatus: 'applied',
        clarityEnabled: false,
        clarityScale: 2,
        clarityProxyUrl: 'blob:clarity-2x',
        clarityOriginalProxyUrl: 'blob:orig-proxy',
        clarityWidth: 1600,
        clarityHeight: 2000,
        clarityOriginalWidth: 800,
        clarityOriginalHeight: 1000,
      },
    });

    // Toggle ON -> creates history step with clarityEnabled = true and switches proxyUrl
    await useEditorStore.getState().toggleClarityEnhance();
    let st = useEditorStore.getState();
    expect(st.history.past.length).toBe(1);
    expect(st.history.present.bodyBg.enhance.clarityEnabled).toBe(true);
    expect(st.history.presentMeta?.label).toBe('开启 AI 超清 2×');
    expect(st.activePhoto?.clarityEnabled).toBe(true);
    expect(st.activePhoto?.proxyUrl).toBe('blob:clarity-2x');
    expect(st.activePhoto?.proxyWidth).toBe(1600);

    // Undo cleanly reverts clarityEnabled & proxyUrl back to original
    st.undo();
    st = useEditorStore.getState();
    expect(Boolean(st.history.present.bodyBg.enhance.clarityEnabled)).toBe(false);
    expect(st.activePhoto?.clarityEnabled).toBe(false);
    expect(st.activePhoto?.proxyUrl).toBe('blob:orig-proxy');
    expect(st.activePhoto?.proxyWidth).toBe(800);

    // Redo restores clarityEnabled & 2x proxyUrl
    st.redo();
    st = useEditorStore.getState();
    expect(st.history.present.bodyBg.enhance.clarityEnabled).toBe(true);
    expect(st.activePhoto?.clarityEnabled).toBe(true);
    expect(st.activePhoto?.proxyUrl).toBe('blob:clarity-2x');

    // Toggle OFF right after ON auto-dedupes back to Step 0 baseline!
    await st.toggleClarityEnhance();
    st = useEditorStore.getState();
    expect(st.history.past.length).toBe(0);
    expect(st.activePhoto?.clarityEnabled).toBe(false);
    expect(st.activePhoto?.proxyUrl).toBe('blob:orig-proxy');
  });
});
