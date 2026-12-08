import React, { useRef, useState } from 'react';
import {
  aspectRatioValue,
  clampCrop,
  effectiveCrop,
  frameSize,
} from '../../lib/geometry';
import { useEditorStore } from '../../store/useEditorStore';
import type { CropRect } from '../../types/recipe';

type HandleKind = 'move' | 'nw' | 'ne' | 'sw' | 'se' | 'n' | 's' | 'w' | 'e';

const MIN_CROP = 0.08;

export const CropStageOverlay: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const geometry = useEditorStore((s) => s.history.present.geometry);
  const setCropRect = useEditorStore((s) => s.setCropRect);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const containerRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    handle: HandleKind;
    startX: number;
    startY: number;
    startCrop: CropRect;
    width: number;
    height: number;
    lockedRatio: number | null; // normalized w/h in frame coords
  } | null>(null);
  const [dragging, setDragging] = useState(false);

  if (!activePhoto) return null;

  const crop = effectiveCrop(geometry, false);
  const f = frameSize(activePhoto.proxyWidth, activePhoto.proxyHeight, geometry.quarterTurns);
  const frameAspect = f.w / Math.max(1, f.h);
  const pixelRatio = aspectRatioValue(geometry.aspectRatio, f.w, f.h);
  // In normalized [0..1]x[0..1] coords, (crop.w * f.w) / (crop.h * f.h) = pixelRatio
  // => crop.w / crop.h = pixelRatio / frameAspect
  const normRatio = pixelRatio !== null ? pixelRatio / Math.max(1e-4, frameAspect) : null;

  const startDrag = (handle: HandleKind) => (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.preventDefault();
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return;

    e.currentTarget.setPointerCapture(e.pointerId);
    beginTransaction();
    setDragging(true);
    dragRef.current = {
      handle,
      startX: e.clientX,
      startY: e.clientY,
      startCrop: { ...crop },
      width: rect.width,
      height: rect.height,
      lockedRatio: normRatio,
    };
  };

  const handleMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d) return;
    e.stopPropagation();
    e.preventDefault();
    const dx = (e.clientX - d.startX) / d.width;
    const dy = (e.clientY - d.startY) / d.height;
    const s = d.startCrop;
    const ratio = d.lockedRatio;

    if (d.handle === 'move') {
      const x = Math.max(0, Math.min(1 - s.w, s.x + dx));
      const y = Math.max(0, Math.min(1 - s.h, s.y + dy));
      setCropRect({ x, y, w: s.w, h: s.h }, false);
      return;
    }

    let left = s.x;
    let top = s.y;
    let right = s.x + s.w;
    let bottom = s.y + s.h;

    if (d.handle.includes('w')) left = Math.max(0, Math.min(right - MIN_CROP, s.x + dx));
    if (d.handle.includes('e')) right = Math.min(1, Math.max(left + MIN_CROP, s.x + s.w + dx));
    if (d.handle.includes('n')) top = Math.max(0, Math.min(bottom - MIN_CROP, s.y + dy));
    if (d.handle.includes('s')) bottom = Math.min(1, Math.max(top + MIN_CROP, s.y + s.h + dy));

    if (ratio !== null) {
      let w = right - left;
      let h = bottom - top;
      const anchorRight = d.handle.includes('w');
      const anchorBottom = d.handle.includes('n');

      if (d.handle === 'n' || d.handle === 's') {
        w = h * ratio;
        const cx = s.x + s.w / 2;
        if (w > 1) {
          w = 1;
          h = w / ratio;
        }
        left = Math.max(0, Math.min(1 - w, cx - w / 2));
        right = left + w;
        if (anchorBottom) top = bottom - h;
        else bottom = top + h;
      } else if (d.handle === 'w' || d.handle === 'e') {
        h = w / ratio;
        const cy = s.y + s.h / 2;
        if (h > 1) {
          h = 1;
          w = h * ratio;
        }
        top = Math.max(0, Math.min(1 - h, cy - h / 2));
        bottom = top + h;
        if (anchorRight) left = right - w;
        else right = left + w;
      } else {
        // Corner handle: derive height from width, clamp within bounds
        const maxW = anchorRight ? right : 1 - left;
        const maxH = anchorBottom ? bottom : 1 - top;
        const fitW = Math.min(w, maxW, maxH * ratio);
        w = Math.max(MIN_CROP, fitW);
        h = w / ratio;
        if (h < MIN_CROP) {
          h = MIN_CROP;
          w = Math.min(maxW, h * ratio);
        }
        if (anchorRight) left = right - w;
        else right = left + w;
        if (anchorBottom) top = bottom - h;
        else bottom = top + h;
      }
    }

    setCropRect(
      clampCrop({ x: left, y: top, w: right - left, h: bottom - top }, MIN_CROP),
      false
    );
  };

  const endDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    e.stopPropagation();
    dragRef.current = null;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    commitTransaction();
  };

  const pct = (v: number) => `${(v * 100).toFixed(3)}%`;

  return (
    <div
      ref={containerRef}
      data-testid="crop-overlay"
      className="absolute inset-0 z-20 touch-none select-none overflow-hidden rounded-[16px]"
    >
      {/* Dimmed outside scrim via box-shadow on the crop frame */}
      <div
        onPointerDown={startDrag('move')}
        onPointerMove={handleMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        style={{
          left: pct(crop.x),
          top: pct(crop.y),
          width: pct(crop.w),
          height: pct(crop.h),
          boxShadow: '0 0 0 9999px rgba(0, 0, 0, 0.58)',
        }}
        className="absolute border-[1.5px] border-white/95 cursor-move"
      >
        {/* Rule-of-thirds grid */}
        <div
          className={`pointer-events-none absolute inset-0 transition-opacity ${
            dragging ? 'opacity-80' : 'opacity-35'
          }`}
        >
          <span className="absolute top-0 bottom-0 left-1/3 w-px bg-white/70" />
          <span className="absolute top-0 bottom-0 left-2/3 w-px bg-white/70" />
          <span className="absolute left-0 right-0 top-1/3 h-px bg-white/70" />
          <span className="absolute left-0 right-0 top-2/3 h-px bg-white/70" />
        </div>

        {/* 4 Corner handles (44x44 touch zone around crisp coral L-brackets) */}
        {(
          [
            { id: 'nw' as const, pos: '-top-3 -left-3', arm: 'top-3.5 left-3.5 border-t-[3px] border-l-[3px]' },
            { id: 'ne' as const, pos: '-top-3 -right-3', arm: 'top-3.5 right-3.5 border-t-[3px] border-r-[3px]' },
            { id: 'sw' as const, pos: '-bottom-3 -left-3', arm: 'bottom-3.5 left-3.5 border-b-[3px] border-l-[3px]' },
            { id: 'se' as const, pos: '-bottom-3 -right-3', arm: 'bottom-3.5 right-3.5 border-b-[3px] border-r-[3px]' },
          ] as const
        ).map((h) => (
          <div
            key={h.id}
            data-testid={`crop-handle-${h.id}`}
            onPointerDown={startDrag(h.id)}
            onPointerMove={handleMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            className={`absolute ${h.pos} w-[44px] h-[44px] cursor-pointer`}
          >
            <span className={`absolute w-[18px] h-[18px] border-[#FF8A65] ${h.arm}`} />
          </div>
        ))}

        {/* 4 Edge handles */}
        <div
          onPointerDown={startDrag('n')}
          onPointerMove={handleMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="absolute -top-5 left-6 right-6 h-[40px] flex items-center justify-center cursor-ns-resize"
        >
          <span className="w-7 h-[3px] rounded-full bg-white/90" />
        </div>
        <div
          onPointerDown={startDrag('s')}
          onPointerMove={handleMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="absolute -bottom-5 left-6 right-6 h-[40px] flex items-center justify-center cursor-ns-resize"
        >
          <span className="w-7 h-[3px] rounded-full bg-white/90" />
        </div>
        <div
          onPointerDown={startDrag('w')}
          onPointerMove={handleMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="absolute -left-5 top-6 bottom-6 w-[40px] flex items-center justify-center cursor-ew-resize"
        >
          <span className="h-7 w-[3px] rounded-full bg-white/90" />
        </div>
        <div
          onPointerDown={startDrag('e')}
          onPointerMove={handleMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="absolute -right-5 top-6 bottom-6 w-[40px] flex items-center justify-center cursor-ew-resize"
        >
          <span className="h-7 w-[3px] rounded-full bg-white/90" />
        </div>
      </div>
    </div>
  );
};
