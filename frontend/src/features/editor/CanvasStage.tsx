import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Columns2, Loader2, RefreshCw, Sparkles } from 'lucide-react';
import { CeiviEngine } from '../../engine/CeiviEngine';
import { outputSize } from '../../lib/geometry';
import {
  computeProxyLongEdge,
  detectDeviceClass,
  getMaxTextureSize,
  platform,
} from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { CropStageOverlay } from '../crop/CropStageOverlay';
import { EraseStageOverlay, type EraseOverlayHandle } from '../erase/EraseStageOverlay';
import { composeRenderRecipe } from '../presets/compose';

export interface CanvasStageProps {
  eraseOverlayRef: React.Ref<EraseOverlayHandle>;
}

const AI_TASK_LABELS: Record<string, string> = {
  deepRetouch: 'RetouchFormer 深度祛瑕推理中…',
  autoColor: 'AI 一键调色分析中…',
  matting: 'AI 精细抠图中…',
  inpaint: 'AI 智能消除重绘中…',
};

export const CanvasStage: React.FC<CanvasStageProps> = ({ eraseOverlayRef }) => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const activeTab = useEditorStore((s) => s.activeTab);
  const comparingOriginal = useEditorStore((s) => s.comparingOriginal);
  const zoom = useEditorStore((s) => s.zoom);
  const pan = useEditorStore((s) => s.pan);
  const webglContextLost = useEditorStore((s) => s.webglContextLost);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const effectFeedback = useEditorStore((s) => s.effectFeedback);
  const setComparingOriginal = useEditorStore((s) => s.setComparingOriginal);
  const setZoomPan = useEditorStore((s) => s.setZoomPan);
  const resetView = useEditorStore((s) => s.resetView);
  const setWebglContextLost = useEditorStore((s) => s.setWebglContextLost);
  const analyzeCurrentPhoto = useEditorStore((s) => s.analyzeCurrentPhoto);

  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const engineRef = useRef<CeiviEngine | null>(null);
  const [stageBox, setStageBox] = useState({ width: 360, height: 480 });
  const [engineError, setEngineError] = useState<string | null>(null);
  const [imageLoading, setImageLoading] = useState(false);
  const [enginePendingAssets, setEnginePendingAssets] = useState(false);
  const [activeSweep, setActiveSweep] = useState<{ seq: number; label: string } | null>(null);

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

  const ignoreCrop = activeTab === 'crop';
  const renderedRecipe = useMemo(
    () => composeRenderRecipe(recipe, activePhoto?.stats),
    [recipe, activePhoto?.stats]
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
        const composed = composeRenderRecipe(st.history.present, st.activePhoto?.stats);
        engine.scheduleRender(composed, {
          bypassEdits: st.comparingOriginal,
          ignoreCrop: st.activeTab === 'crop',
        });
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

  // Render whenever composed recipe, compare mode, or crop mode changes
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !activePhoto) return;
    engine.scheduleRender(renderedRecipe, {
      bypassEdits: comparingOriginal,
      ignoreCrop,
    });
  }, [activePhoto?.id, renderedRecipe, comparingOriginal, ignoreCrop]);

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

  const interactiveGestureEnabled = activeTab !== 'crop' && activeTab !== 'erase';

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!interactiveGestureEnabled) return;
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
      if (zoom <= 1.02) {
        longPressTimerRef.current = setTimeout(() => {
          longPressTimerRef.current = null;
          longPressActiveRef.current = true;
          platform.haptic('light');
          setComparingOriginal(true);
        }, 280);
      }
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
    if (!interactiveGestureEnabled || !pointersRef.current.has(e.pointerId)) return;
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
        pct: aiTaskLoading === 'deepRetouch' ? (activePhoto?.aiAssets.progressPct ?? null) : null,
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
      {/* Top floating status / Original badge */}
      <div className="pointer-events-none absolute top-2 inset-x-0 z-30 flex justify-center">
        {comparingOriginal ? (
          <span
            data-testid="comparing-original-badge"
            className="px-3 py-1 rounded-full bg-black/70 backdrop-blur-md border border-white/15 text-[12px] text-white font-medium"
          >
            原图对比
          </span>
        ) : busyInfo ? (
          <span
            data-testid={aiStatus === 'analyzing' ? 'portrait-analyzing-pill' : 'canvas-effect-loading-pill'}
            className="px-3 py-1 rounded-full bg-black/70 backdrop-blur-md border border-[#FF8A65]/30 text-[12px] text-[#F4F5F7] flex items-center gap-1.5 shadow-[0_4px_18px_rgba(0,0,0,0.45)]"
          >
            <Loader2 className="w-3.5 h-3.5 text-[#FF8A65] animate-spin" />
            <span>{busyInfo.label}</span>
            {typeof busyInfo.pct === 'number' && busyInfo.pct > 0 && busyInfo.pct < 100 && (
              <span className="text-[11px] text-[#FF8A65] tabular-nums">{Math.round(busyInfo.pct)}%</span>
            )}
          </span>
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

          {/* Studio scan-beam loading animation during any AI / async effect processing */}
          {busyInfo && !comparingOriginal && (
            <div
              data-testid="canvas-loading-overlay"
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 z-20 overflow-hidden bg-black/15"
            >
              <div className="absolute inset-x-0 h-[42%] bg-gradient-to-b from-transparent via-[#FF8A65]/28 to-transparent ceivi-scan-beam">
                <div className="absolute inset-x-0 top-1/2 h-[2px] bg-gradient-to-r from-transparent via-[#FFD5C6]/85 to-transparent shadow-[0_0_16px_rgba(255,138,101,0.8)]" />
              </div>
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

          {activeTab === 'crop' && <CropStageOverlay />}

          {activeTab === 'erase' && (
            <EraseStageOverlay
              overlayRef={eraseOverlayRef}
              displayWidth={fittedBox.width}
              displayHeight={fittedBox.height}
            />
          )}

          {/* Floating Before/After compare button (bottom-right of canvas frame, matches mockups) */}
          {activeTab !== 'crop' && (
            <button
              type="button"
              aria-label="长按对比原图"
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
              className={`absolute right-2.5 bottom-2.5 z-30 w-[40px] h-[40px] rounded-full flex items-center justify-center backdrop-blur-md transition-colors touch-none ${
                comparingOriginal
                  ? 'bg-[#FF8A65] text-[#0E0F12]'
                  : 'bg-black/55 border border-white/15 text-white/95'
              }`}
            >
              <Columns2 className="w-[18px] h-[18px]" strokeWidth={1.8} />
            </button>
          )}
        </div>
      )}
    </div>
  );
};
