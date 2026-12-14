import React, { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { outputSize, outputToSourceAffine, scaleAffine } from '../../lib/geometry';
import { canvasToBlob } from '../../lib/imageProcessing';
import { fitLongEdge } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';

export interface EraseOverlayHandle {
  exportSourceMask: () => Promise<{ blob: Blob; dataUrl: string; protectBlob?: Blob } | null>;
  clear: () => void;
}

export interface EraseStageOverlayProps {
  overlayRef: React.Ref<EraseOverlayHandle>;
  displayWidth: number;
  displayHeight: number;
}

function loadImageElement(src: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

export const EraseStageOverlay: React.FC<EraseStageOverlayProps> = ({
  overlayRef,
  displayWidth,
  displayHeight,
}) => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const geometry = useEditorStore((s) => s.history.present.geometry);
  const eraseMode = useEditorStore((s) => s.eraseMode);
  const eraseBrushSize = useEditorStore((s) => s.eraseBrushSize);
  const eraseClearSeq = useEditorStore((s) => s.eraseClearSeq);
  const eraseCandidates = useEditorStore((s) => s.eraseCandidates);
  const eraseSelectedIds = useEditorStore((s) => s.eraseSelectedIds);
  const setEraseHasStrokes = useEditorStore((s) => s.setEraseHasStrokes);
  const toggleEraseCandidate = useEditorStore((s) => s.toggleEraseCandidate);

  const visibleCanvasRef = useRef<HTMLCanvasElement>(null);
  const candidateCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskImgCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const drawingRef = useRef(false);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);
  const hasInkRef = useRef(false);
  const prevBrushSizeRef = useRef(eraseBrushSize);

  const [cursor, setCursor] = useState<{ x: number; y: number; r: number; isTouch: boolean } | null>(null);
  const [sizePreviewVisible, setSizePreviewVisible] = useState(false);

  const baseDisplayRadius = Math.max(6, eraseBrushSize * 0.55);

  // Show a live centered true-size brush preview whenever the user adjusts the brush size slider
  useEffect(() => {
    if (prevBrushSizeRef.current === eraseBrushSize) return;
    prevBrushSizeRef.current = eraseBrushSize;
    setSizePreviewVisible(true);
    setCursor((prev) => (prev ? { ...prev, r: Math.max(6, eraseBrushSize * 0.55) } : prev));
    const t = window.setTimeout(() => setSizePreviewVisible(false), 850);
    return () => window.clearTimeout(t);
  }, [eraseBrushSize]);

  // Derive backing size from photo output dimensions (immune to viewport height/layout shifts!)
  const backing = useMemo(() => {
    if (!activePhoto) return { width: 512, height: 512 };
    const out = outputSize(geometry, activePhoto.proxyWidth, activePhoto.proxyHeight, false);
    return fitLongEdge(Math.max(1, out.w), Math.max(1, out.h), 768);
  }, [activePhoto, geometry]);

  const syncVisibleOverlay = useCallback(() => {
    const vis = visibleCanvasRef.current;
    const mask = maskCanvasRef.current;
    if (!vis || !mask) return;
    const ctx = vis.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, vis.width, vis.height);
    ctx.save();
    ctx.drawImage(mask, 0, 0, vis.width, vis.height);
    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = 'rgba(255, 118, 86, 0.56)';
    ctx.fillRect(0, 0, vis.width, vis.height);
    ctx.restore();
  }, []);

  const clearCanvas = useCallback(() => {
    const mask = maskCanvasRef.current;
    if (mask) {
      const mctx = mask.getContext('2d');
      mctx?.clearRect(0, 0, mask.width, mask.height);
    }
    const vis = visibleCanvasRef.current;
    if (vis) {
      vis.getContext('2d')?.clearRect(0, 0, vis.width, vis.height);
    }
    hasInkRef.current = false;
    setEraseHasStrokes(false);
  }, [setEraseHasStrokes]);

  // Initialize / resize offscreen mask canvas only when output geometry dimensions change
  useEffect(() => {
    if (!maskCanvasRef.current) {
      maskCanvasRef.current = document.createElement('canvas');
    }
    const mask = maskCanvasRef.current;
    if (mask.width !== backing.width || mask.height !== backing.height) {
      mask.width = backing.width;
      mask.height = backing.height;
      hasInkRef.current = false;
      setEraseHasStrokes(false);
    }
    const vis = visibleCanvasRef.current;
    if (vis && (vis.width !== backing.width || vis.height !== backing.height)) {
      vis.width = backing.width;
      vis.height = backing.height;
    }
    syncVisibleOverlay();
  }, [backing.width, backing.height, setEraseHasStrokes, syncVisibleOverlay]);

  useEffect(() => {
    clearCanvas();
  }, [eraseClearSeq, clearCanvas]);

  const checkHasInk = useCallback((): boolean => {
    const mask = maskCanvasRef.current;
    if (!mask) return false;
    const ctx = mask.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    const data = ctx.getImageData(0, 0, mask.width, mask.height).data;
    for (let i = 3; i < data.length; i += 16) {
      if (data[i] > 10) return true;
    }
    return false;
  }, []);

  useImperativeHandle(
    overlayRef,
    () => ({
      clear: clearCanvas,
      async exportSourceMask() {
        const mask = maskCanvasRef.current;
        if (!activePhoto) return null;
        const selectedCands = eraseCandidates.filter(
          (c) => eraseSelectedIds.includes(c.id) && Boolean(c.maskDataUrl)
        );
        const hasManualInk = Boolean(mask && (hasInkRef.current || checkHasInk()));
        if (!hasManualInk && selectedCands.length === 0) return null;

        // P0 Fix: export source mask up to 2048px (matching high-res EraseDiff crop instead of 1024px cap)
        const srcFit = fitLongEdge(activePhoto.proxyWidth, activePhoto.proxyHeight, 2048);
        const out = document.createElement('canvas');
        out.width = srcFit.width;
        out.height = srcFit.height;
        const ctx = out.getContext('2d');
        if (!ctx) return null;

        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, out.width, out.height);

        // 1. Composite selected Ceivi-ClutterSeg M instance masks directly in source coordinates
        if (selectedCands.length > 0) {
          ctx.save();
          ctx.globalCompositeOperation = 'lighten';
          const imgs = await Promise.all(selectedCands.map((c) => loadImageElement(c.maskDataUrl)));
          for (const img of imgs) {
            if (img) {
              ctx.drawImage(img, 0, 0, out.width, out.height);
            }
          }
          ctx.restore();
        }

        // 2. Composite manual painted brush strokes mapped from display/output space into source space
        if (hasManualInk && mask) {
          const normAffine = outputToSourceAffine(
            geometry,
            activePhoto.proxyWidth,
            activePhoto.proxyHeight,
            false
          );
          const pxAffine = scaleAffine(
            normAffine,
            mask.width,
            mask.height,
            out.width,
            out.height
          );
          ctx.save();
          ctx.setTransform(
            pxAffine[0],
            pxAffine[1],
            pxAffine[2],
            pxAffine[3],
            pxAffine[4],
            pxAffine[5]
          );
          ctx.drawImage(mask, 0, 0);
          ctx.restore();
        }

        const blob = await canvasToBlob(out, 'image/png');
        const dataUrl = out.toDataURL('image/png');
        out.width = out.height = 0;

        // 3. Export optional protagonist/protected-prop mask so backend bokeh dilation never eats protected subjects
        let protectBlob: Blob | undefined;
        const protectedCands = eraseCandidates.filter(
          (c) => c.protected && !eraseSelectedIds.includes(c.id) && Boolean(c.maskDataUrl)
        );
        if (protectedCands.length > 0) {
          const pFit = fitLongEdge(activePhoto.proxyWidth, activePhoto.proxyHeight, 1024);
          const pCanvas = document.createElement('canvas');
          pCanvas.width = pFit.width;
          pCanvas.height = pFit.height;
          const pctx = pCanvas.getContext('2d');
          if (pctx) {
            pctx.fillStyle = '#000000';
            pctx.fillRect(0, 0, pCanvas.width, pCanvas.height);
            pctx.save();
            pctx.globalCompositeOperation = 'lighten';
            const pImgs = await Promise.all(protectedCands.map((c) => loadImageElement(c.maskDataUrl)));
            for (const img of pImgs) {
              if (img) pctx.drawImage(img, 0, 0, pCanvas.width, pCanvas.height);
            }
            pctx.restore();
            // Subtract manually painted strokes so explicit user brush edits always override auto-protection
            if (hasManualInk && mask) {
              const normAffine = outputToSourceAffine(
                geometry,
                activePhoto.proxyWidth,
                activePhoto.proxyHeight,
                false
              );
              const pxAffine = scaleAffine(
                normAffine,
                mask.width,
                mask.height,
                pCanvas.width,
                pCanvas.height
              );
              const tmp = document.createElement('canvas');
              tmp.width = pCanvas.width;
              tmp.height = pCanvas.height;
              const tctx = tmp.getContext('2d');
              if (tctx) {
                tctx.setTransform(
                  pxAffine[0],
                  pxAffine[1],
                  pxAffine[2],
                  pxAffine[3],
                  pxAffine[4],
                  pxAffine[5]
                );
                tctx.drawImage(mask, 0, 0);
                tctx.setTransform(1, 0, 0, 1, 0, 0);
                tctx.globalCompositeOperation = 'source-in';
                tctx.fillStyle = '#000000';
                tctx.fillRect(0, 0, tmp.width, tmp.height);
                pctx.drawImage(tmp, 0, 0);
              }
              tmp.width = tmp.height = 0;
            }
            protectBlob = await canvasToBlob(pCanvas, 'image/png');
          }
          pCanvas.width = pCanvas.height = 0;
        }

        return { blob, dataUrl, protectBlob };
      },
    }),
    [activePhoto, checkHasInk, clearCanvas, eraseCandidates, eraseSelectedIds, geometry]
  );

  const strokeSegment = (
    from: { x: number; y: number },
    to: { x: number; y: number },
    radiusMaskPx: number
  ) => {
    const mask = maskCanvasRef.current;
    if (!mask) return;
    const ctx = mask.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(2, radiusMaskPx * 2);
    if (eraseMode === 'eraser') {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = 'rgba(0,0,0,1)';
    } else {
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = '#FFFFFF';
      if (!hasInkRef.current) {
        hasInkRef.current = true;
        setEraseHasStrokes(true);
      }
    }
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();

    syncVisibleOverlay();
  };

  const toLocalPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const effW = Math.max(1, displayWidth || rect.width);
    const effH = Math.max(1, displayHeight || rect.height);
    const normX = (e.clientX - rect.left) / Math.max(1, rect.width);
    const normY = (e.clientY - rect.top) / Math.max(1, rect.height);
    const localX = normX * effW;
    const localY = normY * effH;
    const scaleX = backing.width / effW;
    const pressureFactor =
      e.pointerType === 'pen' && e.pressure > 0
        ? 0.45 + Math.min(1, e.pressure) * 0.9
        : 1;
    const localRadius = Math.max(6, eraseBrushSize * 0.55 * pressureFactor);
    return {
      localX,
      localY,
      localRadius,
      maskPt: { x: normX * backing.width, y: normY * backing.height },
      maskRadius: localRadius * scaleX,
    };
  };

  const handlePointerEnter = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.pointerType === 'touch') return;
    const pt = toLocalPoint(e);
    setCursor({ x: pt.localX, y: pt.localY, r: pt.localRadius, isTouch: false });
  };

  const handlePointerLeave = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (drawingRef.current) return;
    if (e.pointerType !== 'touch') {
      setCursor(null);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drawingRef.current = true;
    setSizePreviewVisible(false);
    const pt = toLocalPoint(e);
    lastPtRef.current = pt.maskPt;
    setCursor({
      x: pt.localX,
      y: pt.localY,
      r: pt.localRadius,
      isTouch: e.pointerType === 'touch',
    });
    strokeSegment(pt.maskPt, { x: pt.maskPt.x + 0.1, y: pt.maskPt.y + 0.1 }, pt.maskRadius);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = toLocalPoint(e);
    if (!drawingRef.current) {
      if (e.pointerType !== 'touch') {
        setCursor({ x: pt.localX, y: pt.localY, r: pt.localRadius, isTouch: false });
      }
      return;
    }
    e.stopPropagation();
    e.preventDefault();
    setCursor({
      x: pt.localX,
      y: pt.localY,
      r: pt.localRadius,
      isTouch: e.pointerType === 'touch',
    });
    if (lastPtRef.current) {
      strokeSegment(lastPtRef.current, pt.maskPt, pt.maskRadius);
    }
    lastPtRef.current = pt.maskPt;
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    e.stopPropagation();
    drawingRef.current = false;
    lastPtRef.current = null;
    if (e.pointerType === 'touch') {
      setCursor(null);
    } else {
      const pt = toLocalPoint(e);
      setCursor({ x: pt.localX, y: pt.localY, r: pt.localRadius, isTouch: false });
    }
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (eraseMode === 'eraser') {
      const stillHas = checkHasInk();
      hasInkRef.current = stillHas;
      setEraseHasStrokes(stillHas);
    }
  };

  const isEraser = eraseMode === 'eraser';
  const activeRingStyle = isEraser
    ? 'border-2 border-dashed border-white bg-black/15 shadow-[0_0_0_1.5px_rgba(0,0,0,0.85)]'
    : 'border-2 border-[#FF8A65] bg-[#FF8A65]/18 shadow-[0_0_0_1.5px_rgba(0,0,0,0.75)]';

  // Render auto-detected pixel masks/badges when image is uncropped & unrotated (direct normalized mapping)
  const showCandidateOverlay =
    eraseCandidates.length > 0 &&
    !geometry.crop &&
    Math.abs(geometry.rotation || 0) < 0.01 &&
    !geometry.flipH &&
    !geometry.flipV &&
    ((geometry.quarterTurns ?? 0) % 4) === 0;

  // Composite pixel-accurate ClutterSeg M instance masks onto candidateCanvasRef
  useEffect(() => {
    const canvas = candidateCanvasRef.current;
    if (!canvas) return;
    if (canvas.width !== backing.width || canvas.height !== backing.height) {
      canvas.width = backing.width;
      canvas.height = backing.height;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!showCandidateOverlay) return;

    const visibleCands = eraseCandidates.filter(
      (c) => Boolean(c.maskDataUrl) && (!c.protected || eraseSelectedIds.includes(c.id))
    );
    if (visibleCands.length === 0) return;

    let cancelled = false;
    const loadCached = async (url: string): Promise<HTMLImageElement | null> => {
      const hit = maskImgCacheRef.current.get(url);
      if (hit) return hit;
      const loaded = await loadImageElement(url);
      if (loaded) {
        if (maskImgCacheRef.current.size > 48) {
          maskImgCacheRef.current.clear();
        }
        maskImgCacheRef.current.set(url, loaded);
      }
      return loaded;
    };

    const drawTintedGroup = (
      imgs: Array<HTMLImageElement | null>,
      fillStyle: string
    ) => {
      const valid = imgs.filter((im): im is HTMLImageElement => Boolean(im));
      if (valid.length === 0) return;
      const tmp = document.createElement('canvas');
      tmp.width = canvas.width;
      tmp.height = canvas.height;
      const tctx = tmp.getContext('2d');
      if (!tctx) return;
      // Draw grayscale white-on-black masks using 'lighten' so overlapping passerby masks union cleanly
      tctx.fillStyle = '#000000';
      tctx.fillRect(0, 0, tmp.width, tmp.height);
      tctx.globalCompositeOperation = 'lighten';
      for (const im of valid) {
        tctx.drawImage(im, 0, 0, tmp.width, tmp.height);
      }
      // Convert luminance (R channel) into alpha channel for smooth anti-aliased coral tint
      const idata = tctx.getImageData(0, 0, tmp.width, tmp.height);
      const px = idata.data;
      for (let i = 0; i < px.length; i += 4) {
        px[i + 3] = px[i];
      }
      tctx.globalCompositeOperation = 'source-over';
      tctx.putImageData(idata, 0, 0);
      tctx.globalCompositeOperation = 'source-in';
      tctx.fillStyle = fillStyle;
      tctx.fillRect(0, 0, tmp.width, tmp.height);
      ctx.drawImage(tmp, 0, 0);
      tmp.width = tmp.height = 0;
    };

    void (async () => {
      const selCands = visibleCands.filter((c) => eraseSelectedIds.includes(c.id));
      const unselCands = visibleCands.filter((c) => !eraseSelectedIds.includes(c.id));
      const [selImgs, unselImgs] = await Promise.all([
        Promise.all(selCands.map((c) => loadCached(c.maskDataUrl))),
        Promise.all(unselCands.map((c) => loadCached(c.maskDataUrl))),
      ]);
      if (cancelled) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      drawTintedGroup(unselImgs, 'rgba(255, 200, 128, 0.22)');
      drawTintedGroup(selImgs, 'rgba(255, 118, 86, 0.44)');
    })();

    return () => {
      cancelled = true;
    };
  }, [showCandidateOverlay, eraseCandidates, eraseSelectedIds, backing.width, backing.height]);

  return (
    <div className="absolute inset-0 z-20 rounded-[16px] overflow-hidden">
      {/* Pixel-accurate translucent mask overlay for ClutterSeg M candidates */}
      <canvas
        ref={candidateCanvasRef}
        data-testid="erase-candidate-mask-overlay"
        className="pointer-events-none absolute inset-0 w-full h-full"
      />

      {/* Crisp fine contour outline overlay for ClutterSeg M candidates */}
      {showCandidateOverlay && (
        <svg
          className="pointer-events-none absolute inset-0 w-full h-full"
          viewBox="0 0 1 1"
          preserveAspectRatio="none"
        >
          {eraseCandidates.map((cand) => {
            const selected = eraseSelectedIds.includes(cand.id);
            const pts =
              cand.polygon && cand.polygon.length >= 3
                ? cand.polygon.map(([px, py]) => `${px},${py}`).join(' ')
                : (() => {
                    const [bx, by, bw, bh] = cand.bbox;
                    return `${bx},${by} ${bx + bw},${by} ${bx + bw},${by + bh} ${bx},${by + bh}`;
                  })();
            if (!selected && cand.protected) return null;
            return (
              <polygon
                key={cand.id}
                points={pts}
                fill={cand.maskDataUrl ? 'none' : selected ? 'rgba(255, 118, 86, 0.36)' : 'rgba(255, 196, 120, 0.14)'}
                stroke={selected ? 'rgba(255, 138, 101, 0.92)' : 'rgba(255, 255, 255, 0.58)'}
                strokeWidth="0.0026"
                strokeDasharray={selected ? undefined : '0.010 0.007'}
              />
            );
          })}
        </svg>
      )}

      <canvas
        ref={visibleCanvasRef}
        data-testid="erase-canvas-overlay"
        onPointerEnter={handlePointerEnter}
        onPointerLeave={handlePointerLeave}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="w-full h-full touch-none cursor-none"
      />

      {/* Clickable compact corner tags for toggling detected passersby/clutter directly on canvas */}
      {showCandidateOverlay &&
        eraseCandidates
          .filter((c) => !c.protected || eraseSelectedIds.includes(c.id))
          .map((cand) => {
            const selected = eraseSelectedIds.includes(cand.id);
            const [bx, by, bw] = cand.bbox;
            const leftPct = Math.max(2, Math.min(86, (bx + bw * 0.5) * 100));
            const topPct = Math.max(3, Math.min(90, by * 100));
            return (
              <button
                key={`tag-${cand.id}`}
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  toggleEraseCandidate(cand.id);
                }}
                style={{ left: `${leftPct}%`, top: `${topPct}%` }}
                className={`absolute -translate-x-1/2 -translate-y-1/2 px-2 py-0.5 rounded-full text-[10px] font-medium shadow-md backdrop-blur-sm transition-transform active:scale-95 ${
                  selected
                    ? 'bg-[#FF8A65] text-[#0E0F12]'
                    : 'bg-black/65 text-white/90 border border-white/25'
                }`}
              >
                {selected ? `✓ ${cand.zhLabel}` : `+ ${cand.zhLabel}`}
              </button>
            );
          })}

      {/* True-size circular brush cursor while hovering or painting */}
      {cursor && (
        <div
          data-testid="erase-brush-cursor"
          className={`pointer-events-none absolute rounded-full flex items-center justify-center ${activeRingStyle}`}
          style={{
            left: `${cursor.x - cursor.r}px`,
            top: `${cursor.y - cursor.r}px`,
            width: `${cursor.r * 2}px`,
            height: `${cursor.r * 2}px`,
          }}
        >
          <span
            className={`w-[3px] h-[3px] rounded-full ${
              isEraser ? 'bg-white shadow-[0_0_2px_rgba(0,0,0,0.9)]' : 'bg-[#FF8A65] shadow-[0_0_2px_rgba(0,0,0,0.9)]'
            }`}
          />
        </div>
      )}

      {/* Centered live brush-size preview while dragging the brush slider */}
      {sizePreviewVisible && !cursor && (
        <div
          data-testid="erase-brush-size-preview"
          className={`pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full flex items-center justify-center transition-all duration-75 ${activeRingStyle}`}
          style={{
            width: `${baseDisplayRadius * 2}px`,
            height: `${baseDisplayRadius * 2}px`,
          }}
        >
          <span className="px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-white tabular-nums">
            {eraseBrushSize}
          </span>
        </div>
      )}
    </div>
  );
};
