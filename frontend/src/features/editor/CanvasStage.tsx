import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Columns2,
  GitCompareArrows,
  MoveHorizontal,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react';
import { CeiviEngine } from '../../engine/CeiviEngine';
import { outputSize } from '../../lib/geometry';
import {
  computeProxyLongEdge,
  detectDeviceClass,
  getMaxTextureSize,
  platform,
} from '../../platform';
import { getHistoryTimeline } from '../../store/history';
import { useEditorStore } from '../../store/useEditorStore';
import { BrandLogo } from '../../ui';
import { CropStageOverlay } from '../crop/CropStageOverlay';
import { EraseStageOverlay, type EraseOverlayHandle } from '../erase/EraseStageOverlay';
import { composeRenderRecipe } from '../presets/compose';

export interface CanvasStageProps {
  eraseOverlayRef: React.Ref<EraseOverlayHandle>;
}

const AI_TASK_LABELS: Record<string, string> = {
  clarity: 'AI 超清画质增强中（Real-ESRGAN + GPEN）…',
  autoColor: 'AI 一键调色分析中…',
  autoRetouch: 'AI 一键精修中（调色 + 美颜）…',
  matting: 'AI 精细抠图中…',
  inpaint: 'AI 智能消除重绘中…',
};

export const CanvasStage: React.FC<CanvasStageProps> = ({ eraseOverlayRef }) => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const history = useEditorStore((s) => s.history);
  const recipe = history.present;
  const historyCompareIndex = useEditorStore((s) => s.historyCompareIndex);
  const compareSplitMode = useEditorStore((s) => s.compareSplitMode);
  const activeTab = useEditorStore((s) => s.activeTab);
  const toolsSubTab = useEditorStore((s) => s.toolsSubTab);
  const comparingOriginal = useEditorStore((s) => s.comparingOriginal);
  const zoom = useEditorStore((s) => s.zoom);
  const pan = useEditorStore((s) => s.pan);
  const webglContextLost = useEditorStore((s) => s.webglContextLost);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const effectFeedback = useEditorStore((s) => s.effectFeedback);
  const setComparingOriginal = useEditorStore((s) => s.setComparingOriginal);
  const setHistoryCompareIndex = useEditorStore((s) => s.setHistoryCompareIndex);
  const setCompareSplitMode = useEditorStore((s) => s.setCompareSplitMode);
  const setZoomPan = useEditorStore((s) => s.setZoomPan);
  const resetView = useEditorStore((s) => s.resetView);
  const setWebglContextLost = useEditorStore((s) => s.setWebglContextLost);
  const analyzeCurrentPhoto = useEditorStore((s) => s.analyzeCurrentPhoto);

  const stageRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const splitCanvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<CeiviEngine | null>(null);
  const [stageBox, setStageBox] = useState({ width: 360, height: 480 });
  const [engineError, setEngineError] = useState<string | null>(null);
  const [imageLoading, setImageLoading] = useState(false);
  const [enginePendingAssets, setEnginePendingAssets] = useState(false);
  const [activeSweep, setActiveSweep] = useState<{ seq: number; label: string } | null>(null);
  const [splitPct, setSplitPct] = useState(50);

  // Gesture state refs (Pointer Events)
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    pan: { x: number; y: number };
    mid: { x: number; y: number };
  } | null>(null);
  const panStartRef = useRef<{ x: number; y: number; pan: { x: number; y: number } } | null>(null);
  const longPressTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const longPressActiveRef = useRef(false);
  const lastTapRef = useRef(0);
  const splitDraggingRef = useRef(false);

  const isCropActive = activeTab === 'tools' && toolsSubTab === 'crop';
  const isEraseActive = activeTab === 'tools' && toolsSubTab === 'erase';
  const ignoreCrop = isCropActive;
  const renderedRecipe = useMemo(
    () => composeRenderRecipe(recipe, activePhoto?.stats),
    [recipe, activePhoto?.stats]
  );

  // Two-step history comparison state (Benchmark A vs Current B)
  const timeline = useMemo(() => getHistoryTimeline(history), [history]);
  const currentEntry = timeline.entries[timeline.currentIndex] ?? null;
  const compareBaseEntry =
    historyCompareIndex !== null ? timeline.entries[historyCompareIndex] ?? null : null;
  const compareBaseRecipe = useMemo(
    () => (compareBaseEntry ? composeRenderRecipe(compareBaseEntry.state, activePhoto?.stats) : null),
    [compareBaseEntry, activePhoto?.stats]
  );
  const splitActive = Boolean(
    compareSplitMode && compareBaseEntry && compareBaseRecipe && !ignoreCrop && !comparingOriginal
  );

  // Trigger a crisp luminous micro-sweep & feedback pill whenever a discrete effect is applied
  useEffect(() => {
    if (!effectFeedback) return;
    setActiveSweep(effectFeedback);
    const t = window.setTimeout(() => {
      setActiveSweep((cur) => (cur?.seq === effectFeedback.seq ? null : cur));
    }, 900);
    return () => window.clearTimeout(t);
  }, [effectFeedback]);

  // Measure stage box cleanly
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        setStageBox({ width: r.width, height: r.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Initialize single persistent WebGL2 CeiviEngine
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const maxEdge = computeProxyLongEdge(detectDeviceClass(), getMaxTextureSize());
    try {
      const engine = new CeiviEngine(canvas, {
        maxPreviewEdge: maxEdge,
        onContextLost: () => setWebglContextLost(true),
        onContextRestored: () => setWebglContextLost(false),
        onPendingAssetsChange: (pending) => setEnginePendingAssets(pending),
      });
      engineRef.current = engine;
      setEngineError(null);
      return () => {
        engine.dispose(true);
        engineRef.current = null;
      };
    } catch (err) {
      setEngineError(err instanceof Error ? err.message : 'WebGL2 不可用');
      return undefined;
    }
  }, [setWebglContextLost]);

  // Load proxy image when active photo changes
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;
    let cancelled = false;
    setImageLoading(true);
    void engine
      .loadImage(activePhoto.proxyUrl)
      .then(() => {
        if (cancelled) return;
        const st = useEditorStore.getState();
        const tl = getHistoryTimeline(st.history);
        const base =
          st.historyCompareIndex !== null ? tl.entries[st.historyCompareIndex] ?? null : null;
        const stCrop = st.activeTab === 'tools' && st.toolsSubTab === 'crop';
        if (st.comparingOriginal && base) {
          engine.scheduleRender(composeRenderRecipe(base.state, st.activePhoto?.stats), {
            bypassEdits: false,
            ignoreCrop: stCrop,
          });
        } else {
          const composed = composeRenderRecipe(st.history.present, st.activePhoto?.stats);
          engine.scheduleRender(composed, {
            bypassEdits: st.comparingOriginal,
            ignoreCrop: stCrop,
          });
        }
      })
      .finally(() => {
        if (!cancelled) setImageLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activePhoto?.id, activePhoto?.proxyUrl]);

  // Sync AI assets to engine whenever analysis or matting updates
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;
    void engine.setAiAssets(activePhoto.aiAssets);
  }, [activePhoto?.aiAssets]);

  // Render whenever composed recipe, compare mode, pinned Step A, or crop mode changes
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;
    if (comparingOriginal && compareBaseRecipe) {
      engine.scheduleRender(compareBaseRecipe, {
        bypassEdits: false,
        ignoreCrop,
      });
      return;
    }
    engine.scheduleRender(renderedRecipe, {
      bypassEdits: comparingOriginal,
      ignoreCrop,
    });
  }, [activePhoto?.id, renderedRecipe, compareBaseRecipe, comparingOriginal, ignoreCrop]);

  // Synchronously capture Step A into the clipped overlay canvas for zero-flicker split-screen compare
  useEffect(() => {
    if (!splitActive || !compareBaseRecipe || !activePhoto) return;
    const engine = engineRef.current;
    if (!engine) return;

    let cancelled = false;
    const captureBaseFrame = () => {
      if (cancelled) return;
      const eng = engineRef.current;
      const mainCanvas = canvasRef.current;
      const splitCanvas = splitCanvasRef.current;
      if (!eng || !mainCanvas || !splitCanvas) return;

      eng.renderNow(compareBaseRecipe, { bypassEdits: false, ignoreCrop: false });
      const w = mainCanvas.width;
      const h = mainCanvas.height;
      if (w > 0 && h > 0) {
        if (splitCanvas.width !== w || splitCanvas.height !== h) {
          splitCanvas.width = w;
          splitCanvas.height = h;
        }
        const ctx = splitCanvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(mainCanvas, 0, 0, w, h);
        }
      }

      // Immediately restore current Step B synchronously on the main canvas (zero flicker)
      const st = useEditorStore.getState();
      const liveComposed = composeRenderRecipe(st.history.present, st.activePhoto?.stats);
      eng.renderNow(liveComposed, {
        bypassEdits: false,
        ignoreCrop: st.activeTab === 'tools' && st.toolsSubTab === 'crop',
      });
    };

    captureBaseFrame();
    void engine.waitForPendingAssets().then(() => {
      if (!cancelled) captureBaseFrame();
    });

    return () => {
      cancelled = true;
    };
  }, [
    splitActive,
    compareBaseRecipe,
    renderedRecipe,
    activePhoto?.id,
    activePhoto?.aiAssets,
    imageLoading,
  ]);

  // Compute fitted display box matching exact photo aspect ratio
  const fittedBox = useMemo(() => {
    if (!activePhoto) return { width: 300, height: 400 };
    const out = outputSize(
      recipe.geometry,
      activePhoto.proxyWidth,
      activePhoto.proxyHeight,
      ignoreCrop
    );
    const padX = 16;
    const padY = 8;
    const availW = Math.max(80, stageBox.width - padX);
    const availH = Math.max(80, stageBox.height - padY);
    const imgRatio = out.w / Math.max(1, out.h);
    const boxRatio = availW / availH;
    if (imgRatio > boxRatio) {
      return { width: Math.round(availW), height: Math.round(availW / imgRatio) };
    }
    return { width: Math.round(availH * imgRatio), height: Math.round(availH) };
  }, [activePhoto, recipe.geometry, ignoreCrop, stageBox.width, stageBox.height]);

  const cancelLongPress = () => {
    if (longPressTimerRef.current !== null) {
      clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
    if (longPressActiveRef.current) {
      longPressActiveRef.current = false;
      setComparingOriginal(false);
    }
  };

  const clampPan = (z: number, p: { x: number; y: number }) => {
    if (z <= 1.01) return { x: 0, y: 0 };
    const maxX = ((z - 1) * fittedBox.width) / 2 + 40;
    const maxY = ((z - 1) * fittedBox.height) / 2 + 40;
    return {
      x: Math.max(-maxX, Math.min(maxX, p.x)),
      y: Math.max(-maxY, Math.min(maxY, p.y)),
    };
  };

  const interactiveGestureEnabled = !isCropActive && !isEraseActive;

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!interactiveGestureEnabled || splitDraggingRef.current) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 1) {
      const now = Date.now();
      if (now - lastTapRef.current < 280) {
        lastTapRef.current = 0;
        cancelLongPress();
        if (zoom > 1.05) {
          resetView();
        } else {
          setZoomPan(2.2, { x: 0, y: 0 });
        }
        platform.haptic('light');
        return;
      }
      lastTapRef.current = now;

      panStartRef.current = { x: e.clientX, y: e.clientY, pan: { ...pan } };
      longPressTimerRef.current = setTimeout(
        () => {
          longPressTimerRef.current = null;
          longPressActiveRef.current = true;
          platform.haptic('light');
          setComparingOriginal(true);
        },
        zoom > 1.02 ? 320 : 280
      );
    } else if (pointersRef.current.size === 2) {
      cancelLongPress();
      panStartRef.current = null;
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      pinchStartRef.current = { dist, zoom, pan: { ...pan }, mid };
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!interactiveGestureEnabled || splitDraggingRef.current || !pointersRef.current.has(e.pointerId)) {
      return;
    }
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size >= 2 && pinchStartRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      const start = pinchStartRef.current;
      const nextZoom = Math.max(1, Math.min(6, start.zoom * (dist / start.dist)));
      const nextPan = clampPan(nextZoom, {
        x: start.pan.x + (mid.x - start.mid.x),
        y: start.pan.y + (mid.y - start.mid.y),
      });
      setZoomPan(nextZoom, nextPan);
      return;
    }

    if (pointersRef.current.size === 1 && panStartRef.current) {
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      if (Math.hypot(dx, dy) > 7 && longPressTimerRef.current !== null) {
        clearTimeout(longPressTimerRef.current);
        longPressTimerRef.current = null;
      }
      if (zoom > 1.02 && !longPressActiveRef.current) {
        const nextPan = clampPan(zoom, {
          x: panStartRef.current.pan.x + dx,
          y: panStartRef.current.pan.y + dy,
        });
        setZoomPan(zoom, nextPan);
      }
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      panStartRef.current = null;
      cancelLongPress();
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!interactiveGestureEnabled) return;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const nextZoom = Math.max(1, Math.min(6, zoom * factor));
    setZoomPan(nextZoom, clampPan(nextZoom, pan));
  };

  const updateSplitFromClientX = (clientX: number) => {
    const frame = frameRef.current;
    if (!frame) return;
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 1) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(4, Math.min(96, pct)));
  };

  const aiStatus = activePhoto?.aiAssets.status;
  const mattingLoading = activePhoto?.mattingStatus === 'loading';

  // Unified busy state covering every async effect pipeline
  const busyInfo = useMemo(() => {
    if (webglContextLost) {
      return { label: '正在恢复画布渲染…', scan: true, pct: null as number | null };
    }
    if (imageLoading) {
      return { label: '正在加载照片…', scan: true, pct: null as number | null };
    }
    if (aiTaskLoading) {
      return {
        label: AI_TASK_LABELS[aiTaskLoading] ?? 'AI 效果处理中…',
        scan: true,
        pct: null as number | null,
      };
    }
    if (mattingLoading) {
      return { label: 'AI 精细抠图中…', scan: true, pct: null as number | null };
    }
    if (aiStatus === 'analyzing') {
      return {
        label: activePhoto?.aiAssets.progressLabel || '人像解析中…',
        scan: true,
        pct: activePhoto?.aiAssets.progressPct ?? null,
      };
    }
    if (enginePendingAssets) {
      return { label: '正在应用效果…', scan: true, pct: null as number | null };
    }
    return null;
  }, [
    webglContextLost,
    imageLoading,
    aiTaskLoading,
    mattingLoading,
    aiStatus,
    enginePendingAssets,
    activePhoto?.aiAssets.progressLabel,
    activePhoto?.aiAssets.progressPct,
  ]);

  return (
    <div
      ref={stageRef}
      data-testid="canvas-stage"
      onPointerDown={handleStagePointerDown}
      onPointerMove={handleStagePointerMove}
      onPointerUp={handleStagePointerUp}
      onPointerCancel={handleStagePointerUp}
      onWheel={handleWheel}
      className="relative flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden touch-none select-none"
    >
      {/* Top floating status / Two-Step Compare Bar / Original badge */}
      <div className="pointer-events-none absolute top-2 inset-x-0 z-30 flex justify-center px-3">
        {comparingOriginal ? (
          <span
            data-testid="comparing-original-badge"
            className="px-3 py-1 rounded-full bg-black/75 backdrop-blur-md border border-white/15 text-[12px] text-white font-medium max-w-[90%] truncate"
          >
            {compareBaseEntry
              ? `查看基准 A (#${compareBaseEntry.index} ${compareBaseEntry.meta.label})`
              : '原图对比'}
          </span>
        ) : busyInfo ? (
          <span
            data-testid={aiStatus === 'analyzing' ? 'portrait-analyzing-pill' : 'canvas-effect-loading-pill'}
            className="pl-2 pr-3 py-1 rounded-full bg-black/75 backdrop-blur-md border border-[#FF8A65]/35 text-[12px] text-[#F4F5F7] flex items-center gap-1.5 shadow-[0_4px_18px_rgba(0,0,0,0.45)]"
          >
            <BrandLogo size={20} loading variant="mark" />
            <span>{busyInfo.label}</span>
            {typeof busyInfo.pct === 'number' && busyInfo.pct > 0 && busyInfo.pct < 100 && (
              <span className="text-[11px] text-[#FF8A65] tabular-nums">{Math.round(busyInfo.pct)}%</span>
            )}
          </span>
        ) : compareBaseEntry && currentEntry && !ignoreCrop ? (
          <div
            data-testid="history-compare-bar"
            onPointerDown={(e) => e.stopPropagation()}
            className="pointer-events-auto px-2.5 py-1 rounded-full bg-black/75 backdrop-blur-md border border-[#FF8A65]/35 text-[12px] text-white flex items-center gap-2 shadow-[0_4px_18px_rgba(0,0,0,0.5)]"
          >
            <GitCompareArrows className="w-3.5 h-3.5 text-[#FF8A65] shrink-0" />
            <span className="tabular-nums text-[#FFD5C6] font-medium">
              A #{compareBaseEntry.index} ↔ B #{currentEntry.index}
            </span>
            <button
              type="button"
              data-testid="canvas-split-toggle-btn"
              onClick={() => {
                platform.haptic('selection');
                setCompareSplitMode(!compareSplitMode);
              }}
              className={`px-2 py-0.5 rounded-full text-[11px] font-medium transition-colors ${
                compareSplitMode
                  ? 'bg-[#FF8A65] text-[#0E0F12]'
                  : 'bg-white/12 text-white hover:bg-white/20'
              }`}
            >
              {compareSplitMode ? '关闭分屏' : '分屏'}
            </button>
            <button
              type="button"
              aria-label="退出两步对比"
              onClick={() => {
                setHistoryCompareIndex(null);
                setCompareSplitMode(false);
              }}
              className="w-5 h-5 rounded-full flex items-center justify-center text-[#B8BECB] hover:text-white hover:bg-white/15"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        ) : activeSweep ? (
          <span
            key={activeSweep.seq}
            data-testid="canvas-effect-applied-pill"
            className="px-3 py-1 rounded-full bg-black/65 backdrop-blur-md border border-white/12 text-[12px] text-[#FFD5C6] flex items-center gap-1.5"
          >
            <Sparkles className="w-3 h-3 text-[#FF8A65]" />
            <span>{activeSweep.label}</span>
          </span>
        ) : aiStatus === 'error' ? (
          <button
            type="button"
            onPointerDown={(e) => e.stopPropagation()}
            onClick={() => void analyzeCurrentPhoto({ force: true })}
            className="pointer-events-auto px-3 py-1 rounded-full bg-black/70 border border-white/15 text-[12px] text-[#FCA5A5] flex items-center gap-1.5"
          >
            <RefreshCw className="w-3 h-3" />
            <span>人像分析离线 · 点此重试</span>
          </button>
        ) : null}
      </div>

      {/* Fitted WebGL canvas + exact overlays */}
      {engineError ? (
        <div className="px-6 py-4 rounded-2xl bg-[#1A1C20] border border-white/10 text-center max-w-[300px]">
          <p className="text-[14px] text-[#F87171] font-medium mb-1">画布渲染不可用</p>
          <p className="text-[12px] text-[#8E94A3]">{engineError}</p>
        </div>
      ) : (
        <div
          ref={frameRef}
          className="relative rounded-[16px] overflow-hidden bg-[#14161B] shadow-[0_10px_34px_rgba(0,0,0,0.55)]"
          style={{
            width: `${fittedBox.width}px`,
            height: `${fittedBox.height}px`,
            transform:
              !ignoreCrop && (zoom > 1.001 || pan.x !== 0 || pan.y !== 0)
                ? `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`
                : undefined,
            transformOrigin: 'center center',
          }}
        >
          <canvas
            ref={canvasRef}
            data-testid="editor-webgl-canvas"
            className="block w-full h-full touch-none"
          />

          {/* Split-Screen Benchmark A Overlay (left side clipped at splitPct%) */}
          {splitActive && compareBaseEntry && currentEntry && (
            <>
              <canvas
                ref={splitCanvasRef}
                data-testid="history-split-canvas"
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 w-full h-full z-10"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              />
              {/* Draggable Vertical Split Curtain Handle */}
              <div
                data-testid="history-split-handle"
                role="slider"
                aria-label="拖拽分屏对比位置"
                aria-valuemin={4}
                aria-valuemax={96}
                aria-valuenow={Math.round(splitPct)}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  e.preventDefault();
                  splitDraggingRef.current = true;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  updateSplitFromClientX(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (!splitDraggingRef.current) return;
                  e.stopPropagation();
                  updateSplitFromClientX(e.clientX);
                }}
                onPointerUp={(e) => {
                  e.stopPropagation();
                  splitDraggingRef.current = false;
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                    e.currentTarget.releasePointerCapture(e.pointerId);
                  }
                }}
                onPointerCancel={(e) => {
                  e.stopPropagation();
                  splitDraggingRef.current = false;
                }}
                style={{ left: `${splitPct}%` }}
                className="absolute inset-y-0 z-20 -translate-x-1/2 w-[32px] cursor-ew-resize flex items-center justify-center touch-none"
              >
                <div className="w-[2px] h-full bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.85)]" />
                <div
                  style={zoom > 1.01 ? { transform: `scale(${1 / zoom})` } : undefined}
                  className="absolute w-[30px] h-[30px] rounded-full bg-[#FF8A65] text-[#0E0F12] border-2 border-white shadow-[0_2px_10px_rgba(0,0,0,0.65)] flex items-center justify-center"
                >
                  <MoveHorizontal className="w-3.5 h-3.5" strokeWidth={2.3} />
                </div>
              </div>
              {/* Left A / Right B labels */}
              <span
                style={zoom > 1.01 ? { transform: `scale(${1 / zoom})`, transformOrigin: 'top left' } : undefined}
                className="pointer-events-none absolute left-2.5 top-2.5 z-20 px-2 py-0.5 rounded-md bg-black/65 backdrop-blur-sm border border-[#FF8A65]/40 text-[10px] font-semibold text-[#FFD5C6] tabular-nums"
              >
                A #{compareBaseEntry.index}
              </span>
              <span
                style={zoom > 1.01 ? { transform: `scale(${1 / zoom})`, transformOrigin: 'top right' } : undefined}
                className="pointer-events-none absolute right-2.5 top-2.5 z-20 px-2 py-0.5 rounded-md bg-black/65 backdrop-blur-sm border border-white/20 text-[10px] font-semibold text-white tabular-nums"
              >
                B #{currentEntry.index}
              </span>
            </>
          )}

          {/* Studio scan-beam loading animation during any AI / async effect processing */}
          {busyInfo && !comparingOriginal && (
            <div
              data-testid="canvas-loading-overlay"
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 z-20 overflow-hidden bg-black/15 flex items-center justify-center"
            >
              <div className="absolute inset-x-0 h-[42%] bg-gradient-to-b from-transparent via-[#FF8A65]/28 to-transparent ceivi-scan-beam">
                <div className="absolute inset-x-0 top-1/2 h-[2px] bg-gradient-to-r from-transparent via-[#FFD5C6]/85 to-transparent shadow-[0_0_16px_rgba(255,138,101,0.8)]" />
              </div>
              {(aiTaskLoading || imageLoading || mattingLoading) && (
                <div className="relative z-10 flex flex-col items-center gap-2 px-5 py-3.5 rounded-2xl bg-[#0E0F12]/78 backdrop-blur-md border border-[#FF8A65]/30 shadow-[0_12px_36px_rgba(0,0,0,0.6)]">
                  <BrandLogo size={52} loading />
                  <span className="text-[12px] text-[#FFE0D1] font-medium tracking-wide">
                    {busyInfo.label}
                  </span>
                </div>
              )}
              {typeof busyInfo.pct === 'number' && busyInfo.pct > 0 && busyInfo.pct < 100 && (
                <div className="absolute inset-x-4 bottom-3 h-[3px] rounded-full bg-white/15 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[#FF8A65] transition-[width] duration-300"
                    style={{ width: `${Math.max(4, Math.min(100, busyInfo.pct))}%` }}
                  />
                </div>
              )}
            </div>
          )}

          {/* Crisp luminous micro-sweep feedback for instant effects (presets, one-tap beauty, bg switch) */}
          {activeSweep && !busyInfo && !comparingOriginal && (
            <div
              key={activeSweep.seq}
              data-testid="canvas-effect-sweep"
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 z-20 overflow-hidden"
            >
              <div className="absolute inset-y-0 w-[45%] bg-gradient-to-r from-transparent via-white/25 to-transparent ceivi-effect-sweep" />
            </div>
          )}

          {isCropActive && <CropStageOverlay />}

          {isEraseActive && (
            <EraseStageOverlay
              overlayRef={eraseOverlayRef}
              displayWidth={fittedBox.width}
              displayHeight={fittedBox.height}
            />
          )}
        </div>
      )}

      {/* Viewport-pinned bottom-right controls (stay visible & interactive at ANY zoom level 100%..600%) */}
      {!engineError && !isCropActive && (
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="absolute right-3 bottom-3 z-30 flex items-center gap-2"
        >
          {zoom > 1.02 && (
            <button
              type="button"
              aria-label="重置缩放"
              data-testid="canvas-zoom-reset-btn"
              onClick={() => {
                platform.haptic('light');
                resetView();
              }}
              className="h-[36px] px-2.5 rounded-full bg-black/65 hover:bg-black/80 border border-white/15 backdrop-blur-md text-[12px] font-medium text-white/95 tabular-nums shadow-[0_4px_14px_rgba(0,0,0,0.45)]"
            >
              {Math.round(zoom * 100)}%
            </button>
          )}
          <button
            type="button"
            aria-label={compareBaseEntry ? `长按对比基准 A (#${compareBaseEntry.index})` : '长按对比原图'}
            title={compareBaseEntry ? `长按对比基准 A (#${compareBaseEntry.index})` : '长按对比原图'}
            data-testid="compare-original-btn"
            onPointerDown={(e) => {
              e.stopPropagation();
              e.preventDefault();
              e.currentTarget.setPointerCapture(e.pointerId);
              platform.haptic('light');
              setComparingOriginal(true);
            }}
            onPointerUp={(e) => {
              e.stopPropagation();
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }
              setComparingOriginal(false);
            }}
            onPointerCancel={(e) => {
              e.stopPropagation();
              setComparingOriginal(false);
            }}
            className={`w-[40px] h-[40px] rounded-full flex items-center justify-center backdrop-blur-md transition-colors touch-none shadow-[0_4px_14px_rgba(0,0,0,0.45)] ${
              comparingOriginal
                ? 'bg-[#FF8A65] text-[#0E0F12]'
                : compareBaseEntry
                  ? 'bg-black/70 border border-[#FF8A65]/55 text-[#FFD5C6]'
                  : 'bg-black/65 border border-white/15 text-white/95 hover:bg-black/80'
            }`}
          >
            <Columns2 className="w-[18px] h-[18px]" strokeWidth={1.8} />
          </button>
        </div>
      )}
    </div>
  );
};
