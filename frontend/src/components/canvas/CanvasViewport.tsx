import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FolderUp, ImagePlus, Loader2, MoveHorizontal, Sparkles } from 'lucide-react';
import {
  PixCakeEngine,
  computeWhiteBalanceFromRgb,
} from '../../engine/PixCakeEngine';
import { computeHistogram } from '../../engine/histogram';
import { useEditorStore } from '../../store/useEditorStore';
import {
  deepClone,
  type GeometrySettings,
  type LiquifyStroke,
} from '../../types/recipe';
import { CropOverlay } from './CropOverlay';
import { FaceOverlay } from './FaceOverlay';
import { FloatingToolDock } from './FloatingToolDock';
import { HistogramOverlay } from './HistogramOverlay';

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function drawAlignedOriginal(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  geometry: GeometrySettings,
  ignoreCrop: boolean
): void {
  const natW = img.naturalWidth || img.width || 1;
  const natH = img.naturalHeight || img.height || 1;
  const crop =
    !ignoreCrop && geometry.crop
      ? {
          x: clamp(geometry.crop.x, 0, 0.95),
          y: clamp(geometry.crop.y, 0, 0.95),
          w: clamp(geometry.crop.w, 0.05, 1),
          h: clamp(geometry.crop.h, 0.05, 1),
        }
      : { x: 0, y: 0, w: 1, h: 1 };

  const maxEdge = 1400;
  const scale = Math.min(1, maxEdge / Math.max(natW, natH));
  const workW = Math.max(1, Math.round(natW * scale));
  const workH = Math.max(1, Math.round(natH * scale));
  const outW = Math.max(1, Math.round(workW * crop.w));
  const outH = Math.max(1, Math.round(workH * crop.h));

  if (canvas.width !== outW || canvas.height !== outH) {
    canvas.width = outW;
    canvas.height = outH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.clearRect(0, 0, outW, outH);
  // Apply crop + rotation + flip matching WebGL output
  const cx = outW / 2;
  const cy = outH / 2;
  ctx.translate(cx, cy);
  if (geometry.flipH || geometry.flipV) {
    ctx.scale(geometry.flipH ? -1 : 1, geometry.flipV ? -1 : 1);
  }
  if (geometry.rotation) {
    ctx.rotate((-geometry.rotation * Math.PI) / 180);
  }
  ctx.translate(-cx, -cy);

  const sx = crop.x * natW;
  const sy = crop.y * natH;
  const sw = crop.w * natW;
  const sh = crop.h * natH;
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, outW, outH);
  ctx.restore();
}

export const CanvasViewport: React.FC = () => {
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );
  const activeTool = useEditorStore((s) => s.activeTool);
  const setActiveTool = useEditorStore((s) => s.setActiveTool);
  const liquifyBrushMode = useEditorStore((s) => s.liquifyBrushMode);
  const setLiquifyBrushMode = useEditorStore((s) => s.setLiquifyBrushMode);
  const brushSize = useEditorStore((s) => s.brushSize);
  const setBrushSize = useEditorStore((s) => s.setBrushSize);
  const brushStrength = useEditorStore((s) => s.brushStrength);
  const setBrushStrength = useEditorStore((s) => s.setBrushStrength);

  const viewMode = useEditorStore((s) => s.viewMode);
  const splitPosition = useEditorStore((s) => s.splitPosition);
  const setSplitPosition = useEditorStore((s) => s.setSplitPosition);
  const comparingOriginal = useEditorStore((s) => s.comparingOriginal);
  const zoom = useEditorStore((s) => s.zoom);
  const zoomMode = useEditorStore((s) => s.zoomMode);
  const pan = useEditorStore((s) => s.pan);
  const setPan = useEditorStore((s) => s.setPan);
  const resetView = useEditorStore((s) => s.resetView);
  const showFaceOverlay = useEditorStore((s) => s.showFaceOverlay);
  const showHistogram = useEditorStore((s) => s.showHistogram);
  const showMaskOverlay = useEditorStore((s) => s.showMaskOverlay);
  const activeMaskId = useEditorStore((s) => s.activeMaskId);
  const histogram = useEditorStore((s) => s.histogram);
  const setHistogram = useEditorStore((s) => s.setHistogram);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);

  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const updateRecipe = useEditorStore((s) => s.updateRecipe);
  const setColorParam = useEditorStore((s) => s.setColorParam);
  const setGeometryParam = useEditorStore((s) => s.setGeometryParam);
  const setActiveFaceId = useEditorStore((s) => s.setActiveFaceId);
  const setInspectorTab = useEditorStore((s) => s.setInspectorTab);
  const clearLiquifyStrokes = useEditorStore((s) => s.clearLiquifyStrokes);
  const setInpaintMask = useEditorStore((s) => s.setInpaintMask);
  const clearInpaintResult = useEditorStore((s) => s.clearInpaintResult);
  const setEraseMask = useEditorStore((s) => s.setEraseMask);
  const triggerAnalyzePortrait = useEditorStore((s) => s.triggerAnalyzePortrait);
  const triggerInpaint = useEditorStore((s) => s.triggerInpaint);
  const importFiles = useEditorStore((s) => s.importFiles);
  const addToast = useEditorStore((s) => s.addToast);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const emptyFileInputRef = useRef<HTMLInputElement | null>(null);
  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beforeSplitCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beforeSideCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inpaintVisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inpaintMaskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const eraseVisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const eraseMaskCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const engineRef = useRef<PixCakeEngine | null>(null);
  const origImgRef = useRef<HTMLImageElement | null>(null);
  const loadedPhotoIdRef = useRef<string | null>(null);
  const lastSentAiAssetsRef = useRef<unknown>(null);
  const lastHistTsRef = useRef<number>(0);
  const histTimerRef = useRef<number | null>(null);
  const cropBackupRef = useRef<GeometrySettings | null>(null);

  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({
    w: 800,
    h: 640,
  });
  const [imageDims, setImageDims] = useState<{ w: number; h: number }>({
    w: activePhoto?.width ?? 960,
    h: activePhoto?.height ?? 1280,
  });
  const [engineError, setEngineError] = useState<string | null>(null);
  const [showEraseOverlay, setShowEraseOverlay] = useState<boolean>(true);
  const [hasLocalInpaintStrokes, setHasLocalInpaintStrokes] = useState<boolean>(false);
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number } | null>(null);
  const [wbSampleRgb, setWbSampleRgb] = useState<[number, number, number] | null>(null);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [cropDraftGeometry, setCropDraftGeometry] = useState<GeometrySettings | null>(null);

  // Track pointer dragging for pan / liquify / inpaint / erase
  const pointerStateRef = useRef<{
    active: boolean;
    mode: 'pan' | 'liquify' | 'inpaint' | 'erase' | null;
    startClientX: number;
    startClientY: number;
    startPanX: number;
    startPanY: number;
    lastUv: { x: number; y: number } | null;
  }>({
    active: false,
    mode: null,
    startClientX: 0,
    startClientY: 0,
    startPanX: 0,
    startPanY: 0,
    lastUv: null,
  });

  // Observe viewport dimensions for precise aspect-fit layout
  useEffect(() => {
    const el = viewportRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) {
        setViewportSize({ w: Math.round(width), h: Math.round(height) });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Throttled histogram computation callback
  const scheduleHistogramUpdate = useCallback(
    (canvas: HTMLCanvasElement) => {
      const now = performance.now();
      const run = () => {
        lastHistTsRef.current = performance.now();
        const data = computeHistogram(canvas);
        setHistogram(data);
      };
      if (now - lastHistTsRef.current >= 110) {
        if (histTimerRef.current !== null) {
          window.clearTimeout(histTimerRef.current);
          histTimerRef.current = null;
        }
        run();
      } else if (histTimerRef.current === null) {
        histTimerRef.current = window.setTimeout(() => {
          histTimerRef.current = null;
          run();
        }, 115);
      }
    },
    [setHistogram]
  );

  // Initialize WebGL2 PixCakeEngine once on mount
  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas) return;
    try {
      const engine = new PixCakeEngine(canvas, {
        maxPreviewEdge: 2400,
        onRender: (c) => {
          scheduleHistogramUpdate(c);
        },
      });
      engineRef.current = engine;
      setEngineError(null);
      return () => {
        if (histTimerRef.current !== null) {
          window.clearTimeout(histTimerRef.current);
          histTimerRef.current = null;
        }
        engine.dispose(false);
        engineRef.current = null;
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'WebGL2 渲染引擎初始化失败';
      setEngineError(msg);
      return undefined;
    }
  }, [scheduleHistogramUpdate]);

  // Auto-trigger L2 portrait analysis when switching to a photo whose aiAssets is idle
  useEffect(() => {
    if (!activePhoto) return;
    if (activePhoto.aiAssets.status === 'idle') {
      void triggerAnalyzePortrait(activePhoto.id);
    }
  }, [activePhoto?.id, activePhoto?.aiAssets.status, triggerAnalyzePortrait]);

  // Load photo image into PixCakeEngine & cache original HTMLImageElement for Before canvas
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;

    let cancelled = false;
    const photoId = activePhoto.id;
    const url = activePhoto.originalUrl;
    loadedPhotoIdRef.current = null;
    lastSentAiAssetsRef.current = null;

    engine
      .loadImage(url)
      .then((dims) => {
        if (cancelled) return;
        if (dims.width > 0 && dims.height > 0) {
          setImageDims({ w: dims.width, h: dims.height });
        }
        loadedPhotoIdRef.current = photoId;
        // Inject latest aiAssets + recipe exactly once after image upload finishes
        const latest = useEditorStore
          .getState()
          .photos.find((p) => p.id === photoId);
        if (latest && engineRef.current) {
          lastSentAiAssetsRef.current = latest.aiAssets;
          void engineRef.current.setAiAssets(latest.aiAssets);
          engineRef.current.setRecipe(latest.recipe, {
            bypassEdits: useEditorStore.getState().comparingOriginal,
            showMaskOverlay: useEditorStore.getState().showMaskOverlay,
            activeMaskId: useEditorStore.getState().activeMaskId,
            ignoreCrop: useEditorStore.getState().activeTool === 'crop',
          });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          addToast(
            `图像加载失败：${err instanceof Error ? err.message : url}`,
            'error'
          );
        }
      });

    // Also load HTMLImageElement for lightweight Before comparison canvases
    const img = new Image();
    if (!url.startsWith('data:') && !url.startsWith('blob:')) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => {
      if (cancelled) return;
      origImgRef.current = img;
      const latest = useEditorStore
        .getState()
        .photos.find((p) => p.id === photoId);
      if (latest) {
        const ignoreCrop = useEditorStore.getState().activeTool === 'crop';
        if (beforeSplitCanvasRef.current) {
          drawAlignedOriginal(beforeSplitCanvasRef.current, img, latest.recipe.geometry, ignoreCrop);
        }
        if (beforeSideCanvasRef.current) {
          drawAlignedOriginal(beforeSideCanvasRef.current, img, latest.recipe.geometry, ignoreCrop);
        }
      }
    };
    img.src = url;

    // Reset transient paint canvases when switching photos
    setHasLocalInpaintStrokes(false);
    if (inpaintVisCanvasRef.current) {
      const ctx = inpaintVisCanvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, inpaintVisCanvasRef.current.width, inpaintVisCanvasRef.current.height);
    }
    if (inpaintMaskCanvasRef.current) {
      const ctx = inpaintMaskCanvasRef.current.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, inpaintMaskCanvasRef.current.width, inpaintMaskCanvasRef.current.height);
      }
    }

    return () => {
      cancelled = true;
    };
  }, [activePhoto?.id, activePhoto?.originalUrl, addToast]);

  // Inject updated AI assets into WebGL2 engine only after active photo image has loaded
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;
    if (loadedPhotoIdRef.current !== activePhoto.id) return;
    if (lastSentAiAssetsRef.current === activePhoto.aiAssets) return;
    lastSentAiAssetsRef.current = activePhoto.aiAssets;
    void engine.setAiAssets(activePhoto.aiAssets);
  }, [activePhoto?.id, activePhoto?.aiAssets]);

  // Sync recipe & render options into WebGL2 engine at 60fps
  const effectiveRecipe = useMemo(() => {
    if (!activePhoto) return null;
    if (activeTool === 'crop' && cropDraftGeometry) {
      return {
        ...activePhoto.recipe,
        geometry: cropDraftGeometry,
      };
    }
    return activePhoto.recipe;
  }, [activePhoto, activeTool, cropDraftGeometry]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !effectiveRecipe) return;
    engine.setRecipe(effectiveRecipe, {
      bypassEdits: comparingOriginal,
      showMaskOverlay,
      activeMaskId,
      ignoreCrop: activeTool === 'crop',
    });
  }, [effectiveRecipe, comparingOriginal, showMaskOverlay, activeMaskId, activeTool]);

  // Keep Before canvases aligned when viewMode or geometry changes
  useEffect(() => {
    const img = origImgRef.current;
    if (!img || !effectiveRecipe) return;
    const ignoreCrop = activeTool === 'crop';
    if (viewMode === 'split' && beforeSplitCanvasRef.current) {
      drawAlignedOriginal(beforeSplitCanvasRef.current, img, effectiveRecipe.geometry, ignoreCrop);
    }
    if (viewMode === 'sideBySide' && beforeSideCanvasRef.current) {
      drawAlignedOriginal(beforeSideCanvasRef.current, img, effectiveRecipe.geometry, ignoreCrop);
    }
  }, [viewMode, effectiveRecipe?.geometry, activeTool, imageDims]);

  // Clear magenta inpaint overlay automatically after AI inpaint succeeds or mask is cleared
  useEffect(() => {
    if (!activePhoto?.recipe.manual.inpaintMaskDataUrl) {
      setHasLocalInpaintStrokes(false);
      if (inpaintVisCanvasRef.current) {
        const ctx = inpaintVisCanvasRef.current.getContext('2d');
        ctx?.clearRect(0, 0, inpaintVisCanvasRef.current.width, inpaintVisCanvasRef.current.height);
      }
      if (inpaintMaskCanvasRef.current) {
        const ctx = inpaintMaskCanvasRef.current.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, inpaintMaskCanvasRef.current.width, inpaintMaskCanvasRef.current.height);
        }
      }
    }
  }, [activePhoto?.recipe.manual.inpaintMaskDataUrl]);

  // Sync erase mask visualization when photo changes or eraseMaskDataUrl is cleared
  useEffect(() => {
    const maskUrl = activePhoto?.recipe.manual.eraseMaskDataUrl;
    const vis = eraseVisCanvasRef.current;
    if (!vis) return;
    const ctx = vis.getContext('2d');
    if (!ctx) return;

    if (!maskUrl) {
      ctx.clearRect(0, 0, vis.width, vis.height);
      if (eraseMaskCanvasRef.current) {
        const mctx = eraseMaskCanvasRef.current.getContext('2d');
        if (mctx) {
          mctx.fillStyle = '#000000';
          mctx.fillRect(0, 0, eraseMaskCanvasRef.current.width, eraseMaskCanvasRef.current.height);
        }
      }
    }
  }, [activePhoto?.id, activePhoto?.recipe.manual.eraseMaskDataUrl]);

  // Backup geometry when entering Crop tool
  useEffect(() => {
    if (activeTool === 'crop' && activePhoto) {
      cropBackupRef.current = deepClone(activePhoto.recipe.geometry);
      setCropDraftGeometry(deepClone(activePhoto.recipe.geometry));
    } else {
      cropBackupRef.current = null;
      setCropDraftGeometry(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTool, activePhoto?.id]);

  // Compute displayed canvas frame dimensions with zero distortion
  const frameLayout = useMemo(() => {
    const baseW = Math.max(1, imageDims.w || activePhoto?.width || 960);
    const baseH = Math.max(1, imageDims.h || activePhoto?.height || 1280);
    const crop =
      activeTool !== 'crop' && activePhoto?.recipe.geometry.crop
        ? activePhoto.recipe.geometry.crop
        : { x: 0, y: 0, w: 1, h: 1 };

    const effW = Math.max(1, baseW * crop.w);
    const effH = Math.max(1, baseH * crop.h);
    const aspect = effW / effH;

    const availW =
      viewMode === 'sideBySide'
        ? Math.max(180, (viewportSize.w - 120) / 2 - 24)
        : Math.max(240, viewportSize.w - 136);
    const availH = Math.max(200, viewportSize.h - 92);

    let fitW = availW;
    let fitH = fitW / aspect;
    if (fitH > availH) {
      fitH = availH;
      fitW = fitH * aspect;
    }

    const displayW =
      zoomMode === 'fit' ? Math.round(fitW) : Math.round(effW * zoom);
    const displayH =
      zoomMode === 'fit' ? Math.round(fitH) : Math.round(effH * zoom);

    return {
      displayW: Math.max(80, displayW),
      displayH: Math.max(80, displayH),
      aspect,
      naturalAspect: baseW / baseH,
      fitScale: fitW / effW,
    };
  }, [
    imageDims.w,
    imageDims.h,
    activePhoto?.width,
    activePhoto?.height,
    activePhoto?.recipe.geometry.crop,
    activeTool,
    viewMode,
    viewportSize.w,
    viewportSize.h,
    zoom,
    zoomMode,
  ]);

  // Ensure offscreen mask canvases match photo aspect
  const ensureBrushCanvases = useCallback(
    (kind: 'inpaint' | 'erase') => {
      const aspect = frameLayout.aspect;
      const targetLong = 768;
      const w = aspect >= 1 ? targetLong : Math.max(128, Math.round(targetLong * aspect));
      const h = aspect >= 1 ? Math.max(128, Math.round(targetLong / aspect)) : targetLong;

      const visRef = kind === 'inpaint' ? inpaintVisCanvasRef : eraseVisCanvasRef;
      const maskRef = kind === 'inpaint' ? inpaintMaskCanvasRef : eraseMaskCanvasRef;

      if (visRef.current && (visRef.current.width !== w || visRef.current.height !== h)) {
        visRef.current.width = w;
        visRef.current.height = h;
      }

      if (!maskRef.current) {
        maskRef.current = document.createElement('canvas');
      }
      if (maskRef.current.width !== w || maskRef.current.height !== h) {
        maskRef.current.width = w;
        maskRef.current.height = h;
        const mctx = maskRef.current.getContext('2d');
        if (mctx) {
          mctx.fillStyle = '#000000';
          mctx.fillRect(0, 0, w, h);
        }
      }

      return {
        visCanvas: visRef.current,
        maskCanvas: maskRef.current,
        width: w,
        height: h,
      };
    },
    [frameLayout.aspect]
  );

  // Convert client pointer event to normalized [0, 1] UV on main canvas
  const clientToCanvasUv = useCallback(
    (clientX: number, clientY: number): { u: number; v: number; inside: boolean } => {
      const c = mainCanvasRef.current;
      if (!c) return { u: 0.5, v: 0.5, inside: false };
      const rect = c.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return { u: 0.5, v: 0.5, inside: false };
      const rawU = (clientX - rect.left) / rect.width;
      const rawV = (clientY - rect.top) / rect.height;
      return {
        u: clamp(rawU, 0, 1),
        v: clamp(rawV, 0, 1),
        inside: rawU >= 0 && rawU <= 1 && rawV >= 0 && rawV <= 1,
      };
    },
    []
  );

  const paintBrushSegment = useCallback(
    (
      kind: 'inpaint' | 'erase',
      from: { x: number; y: number },
      to: { x: number; y: number }
    ) => {
      const { visCanvas, maskCanvas, width, height } = ensureBrushCanvases(kind);
      const radiusNorm = brushSize / Math.max(frameLayout.displayW, 120);
      const lineW = Math.max(6, radiusNorm * width);

      const x1 = from.x * width;
      const y1 = from.y * height;
      const x2 = to.x * width;
      const y2 = to.y * height;

      const drawStroke = (ctx: CanvasRenderingContext2D | null, color: string) => {
        if (!ctx) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = lineW;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        if (Math.hypot(x2 - x1, y2 - y1) < 0.5) {
          ctx.arc(x2, y2, lineW * 0.5, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        ctx.restore();
      };

      drawStroke(
        visCanvas?.getContext('2d') ?? null,
        kind === 'inpaint' ? 'rgba(236, 72, 153, 0.52)' : 'rgba(52, 211, 153, 0.45)'
      );
      drawStroke(maskCanvas.getContext('2d'), '#FFFFFF');
    },
    [brushSize, ensureBrushCanvases, frameLayout.displayW]
  );

  // Canvas pointer handlers
  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!activePhoto || activeTool === 'crop') return;
    if (e.button !== 0) return;

    const { u, v, inside } = clientToCanvasUv(e.clientX, e.clientY);

    if (activeTool === 'wbPicker') {
      if (!inside || !engineRef.current) return;
      const [r, g, b] = engineRef.current.samplePixel(u, v, true);
      const wb = computeWhiteBalanceFromRgb(r, g, b);
      setColorParam((c) => {
        c.wbPreset = 'custom';
        c.temp = wb.temp;
        c.tint = wb.tint;
      });
      addToast(
        `白平衡已校准：色温 ${wb.temp > 0 ? '+' : ''}${wb.temp}，色调 ${wb.tint > 0 ? '+' : ''}${wb.tint}`,
        'success',
        2200
      );
      return;
    }

    if (activeTool === 'select') {
      pointerStateRef.current = {
        active: true,
        mode: 'pan',
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: pan.x,
        startPanY: pan.y,
        lastUv: null,
      };
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    if (!inside) return;

    if (activeTool === 'liquify') {
      beginTransaction();
      const normRadius = clamp(
        (brushSize * 0.5) / Math.max(frameLayout.displayW, frameLayout.displayH, 120),
        0.02,
        0.32
      );
      const newStroke: LiquifyStroke = {
        id: `liq_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        mode: liquifyBrushMode,
        points: [{ x: u, y: v }],
        radius: normRadius,
        strength: brushStrength,
      };
      updateRecipe((draft) => {
        draft.manual.liquifyStrokes.push(newStroke);
      }, false);
      pointerStateRef.current = {
        active: true,
        mode: 'liquify',
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: pan.x,
        startPanY: pan.y,
        lastUv: { x: u, y: v },
      };
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    if (activeTool === 'inpaint') {
      paintBrushSegment('inpaint', { x: u, y: v }, { x: u, y: v });
      setHasLocalInpaintStrokes(true);
      pointerStateRef.current = {
        active: true,
        mode: 'inpaint',
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: pan.x,
        startPanY: pan.y,
        lastUv: { x: u, y: v },
      };
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    if (activeTool === 'erase') {
      paintBrushSegment('erase', { x: u, y: v }, { x: u, y: v });
      pointerStateRef.current = {
        active: true,
        mode: 'erase',
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: pan.x,
        startPanY: pan.y,
        lastUv: { x: u, y: v },
      };
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const vp = viewportRef.current;
    if (vp) {
      const vpRect = vp.getBoundingClientRect();
      setCursorPos({ x: e.clientX - vpRect.left, y: e.clientY - vpRect.top });
    }

    if (activeTool === 'wbPicker' && engineRef.current) {
      const { u, v, inside } = clientToCanvasUv(e.clientX, e.clientY);
      if (inside) {
        setWbSampleRgb(engineRef.current.samplePixel(u, v, true));
      } else {
        setWbSampleRgb(null);
      }
    } else if (wbSampleRgb) {
      setWbSampleRgb(null);
    }

    const st = pointerStateRef.current;
    if (!st.active || !st.mode) return;

    if (st.mode === 'pan') {
      const dx = e.clientX - st.startClientX;
      const dy = e.clientY - st.startClientY;
      setPan({ x: st.startPanX + dx, y: st.startPanY + dy });
      return;
    }

    const { u, v } = clientToCanvasUv(e.clientX, e.clientY);
    const prev = st.lastUv ?? { x: u, y: v };
    const dist = Math.hypot(u - prev.x, v - prev.y);
    if (dist < 0.0035) return;

    st.lastUv = { x: u, y: v };

    if (st.mode === 'liquify') {
      updateRecipe((draft) => {
        const list = draft.manual.liquifyStrokes;
        if (list.length > 0) {
          list[list.length - 1].points.push({ x: u, y: v });
        }
      }, false);
    } else if (st.mode === 'inpaint') {
      paintBrushSegment('inpaint', prev, { x: u, y: v });
      setHasLocalInpaintStrokes(true);
    } else if (st.mode === 'erase') {
      paintBrushSegment('erase', prev, { x: u, y: v });
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const st = pointerStateRef.current;
    if (!st.active) return;

    const finishedMode = st.mode;
    st.active = false;
    st.mode = null;
    st.lastUv = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer was not captured
    }

    if (finishedMode === 'liquify') {
      commitTransaction();
    } else if (finishedMode === 'inpaint' && inpaintMaskCanvasRef.current) {
      const dataUrl = inpaintMaskCanvasRef.current.toDataURL('image/png');
      setInpaintMask(dataUrl);
    } else if (finishedMode === 'erase' && eraseMaskCanvasRef.current) {
      const dataUrl = eraseMaskCanvasRef.current.toDataURL('image/png');
      setEraseMask(dataUrl);
    }
  };

  // Mouse wheel smooth zoom (non-passive native listener avoids browser console warnings)
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const onWheelNative = (e: WheelEvent) => {
      if (useEditorStore.getState().activeTool === 'crop') return;
      e.preventDefault();
      const st = useEditorStore.getState();
      const baseZoom = st.zoomMode === 'fit' ? frameLayout.fitScale : st.zoom;
      const factor = e.deltaY < 0 ? 1.1 : 0.9;
      const next = clamp(baseZoom * factor, 0.15, 6);
      st.setZoom(next, 'custom');
    };
    el.addEventListener('wheel', onWheelNative, { passive: false });
    return () => el.removeEventListener('wheel', onWheelNative);
  }, [frameLayout.fitScale]);

  // Split-screen vertical divider dragging
  const handleSplitDividerDown = (e: React.PointerEvent) => {
    e.stopPropagation();
    e.preventDefault();
    setIsDraggingSplit(true);

    const onMove = (ev: PointerEvent) => {
      const c = mainCanvasRef.current;
      if (!c) return;
      const rect = c.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pos = clamp((ev.clientX - rect.left) / rect.width, 0.03, 0.97);
      setSplitPosition(pos);
    };

    const onUp = () => {
      setIsDraggingSplit(false);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  // Clear inpaint mask helper
  const handleClearInpaintMask = () => {
    setHasLocalInpaintStrokes(false);
    setInpaintMask(null);
    if (inpaintVisCanvasRef.current) {
      const ctx = inpaintVisCanvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, inpaintVisCanvasRef.current.width, inpaintVisCanvasRef.current.height);
    }
    if (inpaintMaskCanvasRef.current) {
      const ctx = inpaintMaskCanvasRef.current.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, inpaintMaskCanvasRef.current.width, inpaintMaskCanvasRef.current.height);
      }
    }
  };

  const handleRunInpaint = async () => {
    if (!activePhoto) return;
    const dataUrl =
      inpaintMaskCanvasRef.current?.toDataURL('image/png') ??
      activePhoto.recipe.manual.inpaintMaskDataUrl;
    if (!dataUrl) {
      addToast('请先在画布上涂抹需要消除的区域', 'warning');
      return;
    }
    setInpaintMask(dataUrl);
    await triggerInpaint(activePhoto.id, dataUrl);
  };

  const handleClearEraseMask = () => {
    setEraseMask(null);
    if (eraseVisCanvasRef.current) {
      const ctx = eraseVisCanvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, eraseVisCanvasRef.current.width, eraseVisCanvasRef.current.height);
    }
    if (eraseMaskCanvasRef.current) {
      const ctx = eraseMaskCanvasRef.current.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, eraseMaskCanvasRef.current.width, eraseMaskCanvasRef.current.height);
      }
    }
    addToast('已清除局部擦回保护蒙版', 'info', 1800);
  };

  // Active AI status banner text + optional numeric progress
  const activeAiProgress = useMemo(() => {
    if (!activePhoto) return null;
    if (aiTaskLoading['inpaint']) return { text: 'AI 正在执行无缝智能消除…', pct: null, elapsedSec: null };
    if (aiTaskLoading['colorMatch']) return { text: 'AI 正在计算追色 3D LUT…', pct: null, elapsedSec: null };
    if (aiTaskLoading['autoColor']) return { text: 'AI 正在分析白平衡与影调…', pct: null, elapsedSec: null };
    if (aiTaskLoading[`matting:${activePhoto.id}`])
      return { text: 'AI 正在执行发丝级人像抠图…', pct: null, elapsedSec: null };
    if (aiTaskLoading[`cloth:${activePhoto.id}`])
      return { text: 'AI 正在三频段服装祛褶皱…', pct: null, elapsedSec: null };
    if (aiTaskLoading[`pureBg:${activePhoto.id}`])
      return { text: 'AI 正在精修影棚纯色背景…', pct: null, elapsedSec: null };
    if (aiTaskLoading[`enhance:${activePhoto.id}`])
      return { text: 'AI 正在计算降噪与画质超清…', pct: null, elapsedSec: null };
    if (activePhoto.aiAssets.status === 'analyzing') {
      const label = activePhoto.aiAssets.progressLabel || 'AI 正在解析人像与语义蒙版…';
      const pct =
        typeof activePhoto.aiAssets.progressPct === 'number'
          ? Math.max(0, Math.min(100, Math.round(activePhoto.aiAssets.progressPct)))
          : null;
      const elapsedSec =
        typeof activePhoto.aiAssets.progressElapsedMs === 'number' &&
        activePhoto.aiAssets.progressElapsedMs >= 1000
          ? Math.round(activePhoto.aiAssets.progressElapsedMs / 1000)
          : null;
      return { text: label, pct, elapsedSec };
    }
    return null;
  }, [activePhoto, aiTaskLoading]);

  const activeAiError =
    activePhoto && activePhoto.aiAssets.status === 'error'
      ? activePhoto.aiAssets.errorMessage || 'AI 视觉分析暂时失败（本地调色仍可正常使用）'
      : null;

  const overriddenFaceIds = useMemo(() => {
    const set = new Set<string>();
    if (activePhoto) {
      for (const [fid, ov] of Object.entries(activePhoto.recipe.portrait.faceOverrides)) {
        if (ov && Object.keys(ov).length > 0) set.add(fid);
      }
    }
    return set;
  }, [activePhoto?.recipe.portrait.faceOverrides]);

  const isBrushTool =
    activeTool === 'liquify' || activeTool === 'inpaint' || activeTool === 'erase';

  const stageCursorClass =
    activeTool === 'wbPicker'
      ? 'cursor-crosshair'
      : isBrushTool
      ? 'cursor-none'
      : activeTool === 'select'
      ? 'cursor-grab active:cursor-grabbing'
      : 'cursor-default';

  const transformStyle: React.CSSProperties =
    zoomMode === 'fit' && pan.x === 0 && pan.y === 0
      ? {}
      : { transform: `translate3d(${pan.x}px, ${pan.y}px, 0)` };

  const handleDragOver = (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    if (!isDragOver) setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      void importFiles(e.dataTransfer.files);
    }
  };

  return (
    <main
      ref={viewportRef}
      data-testid="canvas-viewport"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      onPointerLeave={() => {
        setCursorPos(null);
        setWbSampleRgb(null);
      }}
      className="relative flex-1 min-w-0 h-full bg-[#111214] overflow-hidden flex items-center justify-center select-none"
      style={{
        backgroundImage:
          'radial-gradient(circle at 50% 42%, rgba(255,255,255,0.025) 0%, rgba(0,0,0,0) 65%)',
      }}
    >
      {/* Clean Empty / Import Workspace State when no photos are loaded (e.g. sanitized no-demo deployment) */}
      {!activePhoto && (
        <div
          data-testid="empty-workspace-import"
          className="absolute inset-0 z-30 flex items-center justify-center p-6"
        >
          <input
            ref={emptyFileInputRef}
            type="file"
            multiple
            accept="image/jpeg,image/png,image/webp,.dng,.cr2,.cr3,.nef,.arw,.raf,.rw2,.orf"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                void importFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <div
            className={`w-full max-w-[460px] rounded-2xl border border-dashed p-8 text-center transition-all shadow-[0_20px_60px_rgba(0,0,0,0.5)] ${
              isDragOver
                ? 'bg-[#1D1B16]/95 border-[#F5A623] ring-2 ring-[#F5A623]/30 scale-[1.01]'
                : 'bg-[#16181D]/92 border-white/[0.14]'
            }`}
          >
            <div className="mx-auto w-14 h-14 rounded-2xl bg-gradient-to-br from-[#F5A623]/20 to-[#F5A623]/5 border border-[#F5A623]/30 flex items-center justify-center text-[#F5A623] mb-4">
              <ImagePlus className="w-7 h-7" />
            </div>
            <h2 className="text-[16px] font-semibold text-[#F1F3F5] tracking-tight">
              导入照片即可开始 AI 商业精修
            </h2>
            <p className="text-[12px] text-[#8D94A2] mt-2 leading-relaxed">
              将照片拖入此画布，或点击下方按钮选择本地图片。
              <br />
              支持多选 JPG / PNG / WebP 及 RAW（DNG / CR2 / NEF / ARW）。
            </p>
            <div className="mt-5 flex items-center justify-center gap-2.5">
              <button
                type="button"
                data-testid="empty-import-btn"
                onClick={() => emptyFileInputRef.current?.click()}
                className="inline-flex items-center gap-2 h-[38px] px-5 rounded-lg bg-gradient-to-r from-[#F5A623] to-[#FFB84D] hover:brightness-105 text-[#111214] text-[12.5px] font-semibold shadow-[0_4px_16px_rgba(245,166,35,0.32)] transition-all cursor-pointer"
              >
                <FolderUp className="w-4 h-4 stroke-[2.2]" />
                <span>导入照片 / RAW</span>
              </button>
            </div>
            <div className="mt-5 pt-4 border-t border-white/[0.06] flex items-center justify-center gap-2 text-[10.5px] text-[#6E7685]">
              <Sparkles className="w-3 h-3 text-[#F5A623]/80" />
              <span>端侧 WebGL2 实时渲染 · 导入后自动启动 AI 人像与蒙版分析</span>
            </div>
          </div>
        </div>
      )}

      {/* Drag-over highlight overlay when dragging files over an active photo */}
      {activePhoto && isDragOver && (
        <div className="pointer-events-none absolute inset-3 z-50 rounded-xl border-2 border-dashed border-[#F5A623] bg-[#F5A623]/10 backdrop-blur-[2px] flex items-center justify-center">
          <div className="px-4 py-2 rounded-lg bg-[#16181D]/95 border border-[#F5A623]/50 text-[12.5px] font-medium text-[#FFB84D] shadow-lg">
            松开鼠标即可导入照片到工作台
          </div>
        </div>
      )}

      {/* Top-center non-intrusive AI analysis / task progress pill with live stage & % */}
      {activeAiProgress && (
        <div
          data-testid="ai-progress-pill"
          className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-40 inline-flex flex-col gap-1 px-3.5 py-2 rounded-xl bg-[#181A1F]/94 backdrop-blur-md border border-[#F5A623]/40 shadow-[0_6px_22px_rgba(0,0,0,0.55)] text-[11.5px] text-[#ECEEF2] min-w-[230px]"
        >
          <div className="flex items-center justify-between gap-2.5">
            <span className="inline-flex items-center gap-2 min-w-0">
              <Loader2 className="w-3.5 h-3.5 text-[#F5A623] animate-spin shrink-0" />
              <span className="truncate">{activeAiProgress.text}</span>
            </span>
            {activeAiProgress.pct !== null && (
              <span className="text-[10.5px] font-medium tabular-nums text-[#FFB84D] shrink-0">
                {activeAiProgress.pct}%
                {activeAiProgress.elapsedSec !== null ? ` · ${activeAiProgress.elapsedSec}s` : ''}
              </span>
            )}
          </div>
          {activeAiProgress.pct !== null && (
            <div className="w-full h-1 rounded-full bg-white/10 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-[#F5A623] to-[#FFB84D] transition-all duration-300"
                style={{ width: `${Math.max(6, activeAiProgress.pct)}%` }}
              />
            </div>
          )}
        </div>
      )}

      {/* Recoverable AI failure banner — keeps local WebGL2 editor 100% usable & offers 1-click retry */}
      {!activeAiProgress && activeAiError && activePhoto && (
        <div
          data-testid="ai-error-banner"
          className="absolute top-3 left-1/2 -translate-x-1/2 z-40 inline-flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-[#241619]/95 backdrop-blur-md border border-rose-500/45 shadow-[0_6px_22px_rgba(0,0,0,0.6)] text-[11.5px] text-rose-100 max-w-[520px]"
        >
          <span className="truncate" title={activeAiError}>
            AI 分析中断：{activeAiError}（基础调色与导出仍可用）
          </span>
          <button
            type="button"
            data-testid="ai-retry-btn"
            onClick={() => void useEditorStore.getState().triggerAnalyzePortrait(activePhoto.id, true)}
            className="shrink-0 px-2.5 py-1 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] text-[#111214] text-[11px] font-semibold transition-colors cursor-pointer"
          >
            重试 AI 分析
          </button>
          <button
            type="button"
            data-testid="ai-error-dismiss-btn"
            onClick={() =>
              useEditorStore.getState().setPhotoAiAssets(activePhoto.id, {
                status: 'idle',
                errorMessage: undefined,
              })
            }
            className="shrink-0 px-1.5 py-0.5 rounded text-rose-300 hover:text-white hover:bg-white/10 text-[11px] cursor-pointer"
            aria-label="忽略提示"
          >
            ✕
          </button>
        </div>
      )}

      {/* Comparing Original instant badge */}
      {activePhoto && comparingOriginal && (
        <div
          data-testid="comparing-original-badge"
          className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-40 px-3 py-1 rounded-full bg-[#F5A623] text-[#111214] text-[11.5px] font-semibold shadow-lg"
        >
          原图预览 · Before
        </div>
      )}

      {/* Top-right live RGB Histogram */}
      {activePhoto && showHistogram && (
        <HistogramOverlay
          histogram={histogram}
          className="absolute top-3 right-3 z-30"
        />
      )}

      {/* Engine error fallback banner */}
      {engineError && (
        <div className="absolute inset-0 z-40 flex items-center justify-center p-6">
          <div className="max-w-md rounded-xl bg-[#191B1F] border border-rose-500/35 p-4 text-center">
            <div className="text-[13px] font-semibold text-rose-400">WebGL2 渲染不可用</div>
            <div className="text-[11.5px] text-[#9BA1AE] mt-1">{engineError}</div>
          </div>
        </div>
      )}

      {/* Canvas stage layout: Single / Split / Side-by-Side (main <canvas> never unmounts!) */}
      <div
        className={`${
          viewMode === 'sideBySide'
            ? 'flex items-center justify-center gap-3 w-full h-full pl-14 pr-4 py-6'
            : 'relative flex items-center justify-center w-full h-full'
        } ${activePhoto ? '' : 'opacity-0 pointer-events-none'}`}
      >
        {/* Left Original Panel only in Side-by-Side mode */}
        {viewMode === 'sideBySide' && (
          <div
            key="side-before-panel"
            data-testid="side-by-side-before"
            className="relative flex-1 h-full flex items-center justify-center overflow-hidden rounded-lg bg-[#0D0E10] border border-white/[0.06]"
          >
            <span className="pointer-events-none absolute top-2.5 left-2.5 z-20 px-2 py-0.5 rounded bg-black/65 backdrop-blur-sm border border-white/10 text-[10.5px] font-medium text-[#D4D8E1]">
              原图 Before
            </span>
            <div
              className="relative shadow-[0_14px_40px_rgba(0,0,0,0.65)]"
              style={{
                width: `${frameLayout.displayW}px`,
                height: `${frameLayout.displayH}px`,
                ...transformStyle,
              }}
            >
              <canvas
                ref={beforeSideCanvasRef}
                className="w-full h-full block rounded-[2px]"
              />
            </div>
          </div>
        )}

        {/* Main Interactive Stage (stable key keeps WebGL2 context alive across viewMode changes!) */}
        <div
          key="main-editor-stage"
          onPointerDown={handleStagePointerDown}
          onPointerMove={handleStagePointerMove}
          onPointerUp={handleStagePointerUp}
          onDoubleClick={() => {
            if (activeTool === 'select') resetView();
          }}
          className={
            viewMode === 'sideBySide'
              ? `relative flex-1 h-full flex items-center justify-center overflow-hidden rounded-lg bg-[#0D0E10] border border-white/[0.06] ${stageCursorClass}`
              : `relative w-full h-full flex items-center justify-center overflow-hidden ${stageCursorClass}`
          }
        >
          {viewMode === 'sideBySide' && (
            <span className="pointer-events-none absolute top-2.5 left-2.5 z-20 px-2 py-0.5 rounded bg-[#F5A623]/90 text-[#111214] text-[10.5px] font-semibold shadow">
              精修 After
            </span>
          )}

          {/* Exact image frame wrapper */}
          <div
            className="relative shadow-[0_18px_54px_rgba(0,0,0,0.72)] ring-1 ring-white/[0.06] rounded-[2px]"
            style={{
              width: `${frameLayout.displayW}px`,
              height: `${frameLayout.displayH}px`,
              ...transformStyle,
            }}
          >
            {/* Main WebGL2 Edited Canvas */}
            <canvas
              ref={mainCanvasRef}
              data-testid="editor-canvas"
              className="w-full h-full block rounded-[2px] bg-[#16181C]"
            />

            {/* Split-screen Before overlay + draggable vertical divider */}
            {viewMode === 'split' && !comparingOriginal && (
              <>
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden rounded-[2px]"
                  style={{
                    clipPath: `inset(0 ${(1 - splitPosition) * 100}% 0 0)`,
                  }}
                >
                  <canvas
                    ref={beforeSplitCanvasRef}
                    className="w-full h-full block"
                  />
                </div>

                {/* Before / After corner labels (pinned to bottom corners to avoid RGB Histogram overlap) */}
                <span className="pointer-events-none absolute bottom-2.5 left-2.5 z-20 px-2 py-0.5 rounded bg-black/70 backdrop-blur-sm border border-white/15 text-[10.5px] font-medium text-[#ECEEF2] shadow">
                  原图 Before
                </span>
                <span className="pointer-events-none absolute bottom-2.5 right-2.5 z-20 px-2 py-0.5 rounded bg-[#F5A623]/92 text-[#111214] text-[10.5px] font-semibold shadow">
                  精修 After
                </span>

                {/* Vertical draggable split bar */}
                <div
                  data-testid="split-divider-handle"
                  onPointerDown={handleSplitDividerDown}
                  style={{ left: `${splitPosition * 100}%` }}
                  className="absolute top-0 bottom-0 -translate-x-1/2 w-6 z-30 flex items-center justify-center cursor-ew-resize group"
                >
                  <div
                    className={`w-[2px] h-full transition-colors ${
                      isDraggingSplit
                        ? 'bg-[#F5A623] shadow-[0_0_12px_rgba(245,166,35,0.8)]'
                        : 'bg-white/90 group-hover:bg-[#F5A623]'
                    }`}
                  />
                  <div
                    className={`absolute top-1/2 -translate-y-1/2 w-7 h-7 rounded-full flex items-center justify-center border shadow-lg transition-transform ${
                      isDraggingSplit
                        ? 'bg-[#F5A623] border-[#FFB84D] text-[#111214] scale-110'
                        : 'bg-[#181A1F]/95 border-white/40 text-white group-hover:border-[#F5A623] group-hover:text-[#F5A623]'
                    }`}
                  >
                    <MoveHorizontal className="w-3.5 h-3.5" />
                  </div>
                </div>
              </>
            )}

            {/* AI Inpaint translucent magenta stroke overlay */}
            <canvas
              ref={inpaintVisCanvasRef}
              className={`pointer-events-none absolute inset-0 w-full h-full z-20 transition-opacity ${
                activeTool === 'inpaint' || hasLocalInpaintStrokes
                  ? 'opacity-100'
                  : 'opacity-0'
              }`}
            />

            {/* Erase / Restore brush translucent emerald overlay */}
            <canvas
              ref={eraseVisCanvasRef}
              className={`pointer-events-none absolute inset-0 w-full h-full z-20 transition-opacity ${
                activeTool === 'erase' && showEraseOverlay ? 'opacity-100' : 'opacity-0'
              }`}
            />

            {/* Multi-Face Detection Bounding Boxes */}
            {activePhoto && activeTool !== 'crop' && (
              <FaceOverlay
                faces={activePhoto.aiAssets.faces}
                activeFaceId={activePhoto.recipe.portrait.activeFaceId}
                visible={showFaceOverlay}
                overriddenFaceIds={overriddenFaceIds}
                onSelectFace={(faceId) => {
                  setActiveFaceId(faceId);
                  setInspectorTab('portrait');
                  if (faceId !== 'all') {
                    const f = activePhoto.aiAssets.faces.find((item) => item.id === faceId);
                    addToast(
                      `已切换到「${f?.label || '单人'}」独立精修模式`,
                      'info',
                      1800
                    );
                  } else {
                    addToast('已切回「全部人物」全局美颜模式', 'info', 1600);
                  }
                }}
              />
            )}

            {/* Interactive Crop & Rotate Frame */}
            {activeTool === 'crop' && activePhoto && (
              <CropOverlay
                geometry={cropDraftGeometry ?? activePhoto.recipe.geometry}
                imageAspect={frameLayout.naturalAspect}
                onPreviewGeometry={(next) => setCropDraftGeometry(next)}
                onApply={(next) => {
                  setGeometryParam((g) => {
                    g.crop = next.crop;
                    g.aspectRatio = next.aspectRatio;
                    g.rotation = next.rotation;
                    g.flipH = next.flipH;
                    g.flipV = next.flipV;
                  });
                  setCropDraftGeometry(null);
                  setActiveTool('select');
                  addToast('裁剪与旋转已应用', 'success', 1800);
                }}
                onCancel={() => {
                  setCropDraftGeometry(null);
                  setActiveTool('select');
                }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Custom circular brush cursor for Liquify / Inpaint / Erase */}
      {isBrushTool && cursorPos && (
        <div
          className="pointer-events-none absolute z-40 rounded-full -translate-x-1/2 -translate-y-1/2 flex items-center justify-center"
          style={{
            left: `${cursorPos.x}px`,
            top: `${cursorPos.y}px`,
            width: `${brushSize}px`,
            height: `${brushSize}px`,
            border:
              activeTool === 'inpaint'
                ? '1.5px solid rgba(244, 114, 182, 0.95)'
                : activeTool === 'erase'
                ? '1.5px solid rgba(52, 211, 153, 0.95)'
                : '1.5px solid rgba(245, 166, 35, 0.95)',
            boxShadow: '0 0 0 1px rgba(0,0,0,0.65)',
          }}
        >
          <span className="w-1 h-1 rounded-full bg-white/80" />
        </div>
      )}

      {/* White Balance Eyedropper live RGB loupe pill */}
      {activeTool === 'wbPicker' && cursorPos && wbSampleRgb && (
        <div
          className="pointer-events-none absolute z-40 flex items-center gap-1.5 px-2 py-1 rounded-md bg-[#16181C]/95 border border-white/15 shadow-lg text-[10px] tabular-nums text-[#ECEEF2]"
          style={{
            left: `${cursorPos.x + 16}px`,
            top: `${cursorPos.y + 16}px`,
          }}
        >
          <span
            className="w-3.5 h-3.5 rounded-sm border border-white/30"
            style={{
              backgroundColor: `rgb(${wbSampleRgb[0]}, ${wbSampleRgb[1]}, ${wbSampleRgb[2]})`,
            }}
          />
          <span>
            R:{wbSampleRgb[0]} G:{wbSampleRgb[1]} B:{wbSampleRgb[2]}
          </span>
        </div>
      )}

      {/* Floating Left Tool Dock + Contextual Toolbars */}
      {activePhoto && (
        <FloatingToolDock
          activeTool={activeTool}
          onSelectTool={setActiveTool}
          brushSize={brushSize}
          onChangeBrushSize={setBrushSize}
          liquifyMode={liquifyBrushMode}
          onChangeLiquifyMode={setLiquifyBrushMode}
          liquifyStrength={brushStrength}
          onChangeLiquifyStrength={setBrushStrength}
          liquifyStrokeCount={activePhoto.recipe.manual.liquifyStrokes.length}
          onClearLiquifyStrokes={() => {
            clearLiquifyStrokes();
            addToast('已清空手动液化笔触', 'info', 1800);
          }}
          hasInpaintStrokes={
            hasLocalInpaintStrokes || Boolean(activePhoto.recipe.manual.inpaintMaskDataUrl)
          }
          hasInpaintResult={Boolean(activePhoto.recipe.manual.inpaintResultUrl)}
          isInpainting={Boolean(aiTaskLoading['inpaint'])}
          onClearInpaintMask={handleClearInpaintMask}
          onRunInpaint={handleRunInpaint}
          onResetInpaintResult={() => {
            clearInpaintResult();
            handleClearInpaintMask();
            addToast('已重置 AI 消除结果', 'info', 1800);
          }}
          hasEraseMask={Boolean(activePhoto.recipe.manual.eraseMaskDataUrl)}
          showEraseOverlay={showEraseOverlay}
          onToggleEraseOverlay={() => setShowEraseOverlay((v) => !v)}
          onClearEraseMask={handleClearEraseMask}
        />
      )}

      {/* Subtle multi-face hint pill at bottom-right when >= 2 faces detected */}
      {activePhoto &&
        activePhoto.aiAssets.faces.length >= 2 &&
        !showFaceOverlay &&
        activeTool === 'select' && (
          <button
            type="button"
            onClick={() => useEditorStore.getState().setShowFaceOverlay(true)}
            className="absolute bottom-3 right-3 z-30 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#181A1F]/90 hover:bg-[#23262E] border border-[#F5A623]/35 text-[11px] text-[#FFB84D] shadow-md transition-colors cursor-pointer"
          >
            <Sparkles className="w-3 h-3" />
            <span>已识别 {activePhoto.aiAssets.faces.length} 张人脸 · 点击开启单人精修框</span>
          </button>
        )}
    </main>
  );
};

export default CanvasViewport;
