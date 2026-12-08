import React, { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { outputSize, outputToSourceAffine, scaleAffine } from '../../lib/geometry';
import { canvasToBlob } from '../../lib/imageProcessing';
import { ANALYSIS_LONG_EDGE, fitLongEdge } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';

export interface EraseOverlayHandle {
  exportSourceMask: () => Promise<{ blob: Blob; dataUrl: string } | null>;
  clear: () => void;
}

export interface EraseStageOverlayProps {
  overlayRef: React.Ref<EraseOverlayHandle>;
  displayWidth: number;
  displayHeight: number;
}

export const EraseStageOverlay: React.FC<EraseStageOverlayProps> = ({
  overlayRef,
}) => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const geometry = useEditorStore((s) => s.history.present.geometry);
  const eraseMode = useEditorStore((s) => s.eraseMode);
  const eraseBrushSize = useEditorStore((s) => s.eraseBrushSize);
  const eraseClearSeq = useEditorStore((s) => s.eraseClearSeq);
  const setEraseHasStrokes = useEditorStore((s) => s.setEraseHasStrokes);

  const visibleCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);
  const hasInkRef = useRef(false);

  const [cursor, setCursor] = useState<{ x: number; y: number; r: number } | null>(null);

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
        if (!mask || !activePhoto) return null;
        if (!hasInkRef.current && !checkHasInk()) return null;
        const srcFit = fitLongEdge(activePhoto.proxyWidth, activePhoto.proxyHeight, ANALYSIS_LONG_EDGE);
        const out = document.createElement('canvas');
        out.width = srcFit.width;
        out.height = srcFit.height;
        const ctx = out.getContext('2d');
        if (!ctx) return null;

        // Black background; painted mask regions mapped from display/output space into source space
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, out.width, out.height);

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

        const blob = await canvasToBlob(out, 'image/png');
        const dataUrl = out.toDataURL('image/png');
        out.width = out.height = 0;
        return { blob, dataUrl };
      },
    }),
    [activePhoto, checkHasInk, clearCanvas, geometry]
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
    const cssX = e.clientX - rect.left;
    const cssY = e.clientY - rect.top;
    const scaleX = backing.width / Math.max(1, rect.width);
    const scaleY = backing.height / Math.max(1, rect.height);
    // Stylus pen pressure support (pointerType === 'pen')
    const pressureFactor =
      e.pointerType === 'pen' && e.pressure > 0
        ? 0.45 + Math.min(1, e.pressure) * 0.9
        : 1;
    const cssRadius = Math.max(6, eraseBrushSize * 0.55 * pressureFactor);
    return {
      cssX,
      cssY,
      cssRadius,
      maskPt: { x: cssX * scaleX, y: cssY * scaleY },
      maskRadius: cssRadius * scaleX,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drawingRef.current = true;
    const pt = toLocalPoint(e);
    lastPtRef.current = pt.maskPt;
    setCursor({ x: pt.cssX, y: pt.cssY, r: pt.cssRadius });
    strokeSegment(pt.maskPt, { x: pt.maskPt.x + 0.1, y: pt.maskPt.y + 0.1 }, pt.maskRadius);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    e.stopPropagation();
    e.preventDefault();
    const pt = toLocalPoint(e);
    setCursor({ x: pt.cssX, y: pt.cssY, r: pt.cssRadius });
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
    setCursor(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (eraseMode === 'eraser') {
      const stillHas = checkHasInk();
      hasInkRef.current = stillHas;
      setEraseHasStrokes(stillHas);
    }
  };

  return (
    <div className="absolute inset-0 z-20 rounded-[16px] overflow-hidden">
      <canvas
        ref={visibleCanvasRef}
        data-testid="erase-canvas-overlay"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="w-full h-full touch-none cursor-crosshair"
      />

      {/* Brush-size ring preview while painting */}
      {cursor && (
        <div
          className="pointer-events-none absolute rounded-full border-2 border-[#FF8A65] shadow-[0_0_0_1px_rgba(255,255,255,0.6)]"
          style={{
            left: `${cursor.x - cursor.r}px`,
            top: `${cursor.y - cursor.r}px`,
            width: `${cursor.r * 2}px`,
            height: `${cursor.r * 2}px`,
          }}
        />
      )}
    </div>
  );
};
