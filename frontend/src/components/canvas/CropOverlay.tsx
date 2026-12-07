import React, { useEffect, useRef, useState } from 'react';
import { Check, FlipHorizontal2, FlipVertical2, RotateCcw, X } from 'lucide-react';
import type { CropRect, GeometrySettings } from '../../types/recipe';

export interface CropOverlayProps {
  geometry: GeometrySettings;
  /** Natural image aspect ratio (width / height) */
  imageAspect: number;
  onPreviewGeometry: (next: GeometrySettings) => void;
  onApply: (next: GeometrySettings) => void;
  onCancel: () => void;
}

interface AspectOption {
  id: string;
  label: string;
  ratio: number | null; // width / height, null = free
}

const ASPECT_OPTIONS: AspectOption[] = [
  { id: 'free', label: '自由', ratio: null },
  { id: '1:1', label: '1:1', ratio: 1 },
  { id: '3:4', label: '3:4', ratio: 3 / 4 },
  { id: '4:3', label: '4:3', ratio: 4 / 3 },
  { id: '2:3', label: '2:3', ratio: 2 / 3 },
  { id: '16:9', label: '16:9', ratio: 16 / 9 },
  { id: 'id_1inch', label: '一寸', ratio: 25 / 35 },
  { id: 'id_2inch', label: '二寸', ratio: 35 / 49 },
];

type DragKind = 'move' | 'nw' | 'ne' | 'sw' | 'se' | 'n' | 's' | 'w' | 'e';

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function fitCropToRatio(
  current: CropRect,
  targetRatio: number,
  imageAspect: number
): CropRect {
  // Normalized ratio in UV space: (w * imageAspect) / h = targetRatio => w / h = targetRatio / imageAspect
  const normRatio = targetRatio / Math.max(imageAspect, 0.1);
  const cx = current.x + current.w / 2;
  const cy = current.y + current.h / 2;

  let w = current.w;
  let h = w / normRatio;
  if (h > 1) {
    h = 1;
    w = h * normRatio;
  }
  if (w > 1) {
    w = 1;
    h = w / normRatio;
  }
  w = clamp(w, 0.12, 1);
  h = clamp(h, 0.12, 1);
  const x = clamp(cx - w / 2, 0, 1 - w);
  const y = clamp(cy - h / 2, 0, 1 - h);
  return { x, y, w, h };
}

export const CropOverlay: React.FC<CropOverlayProps> = ({
  geometry,
  imageAspect,
  onPreviewGeometry,
  onApply,
  onCancel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [draftRect, setDraftRect] = useState<CropRect>(
    geometry.crop ?? { x: 0.05, y: 0.05, w: 0.9, h: 0.9 }
  );
  const [aspectRatio, setAspectRatio] = useState<string>(geometry.aspectRatio || 'free');
  const [rotation, setRotation] = useState<number>(geometry.rotation || 0);
  const [flipH, setFlipH] = useState<boolean>(geometry.flipH || false);
  const [flipV, setFlipV] = useState<boolean>(geometry.flipV || false);

  const dragRef = useRef<{
    kind: DragKind;
    startX: number;
    startY: number;
    startRect: CropRect;
  } | null>(null);

  const activeRatioObj = ASPECT_OPTIONS.find((a) => a.id === aspectRatio);
  const lockedRatio = activeRatioObj?.ratio ?? null;

  // Live preview rotation / flip changes without committing crop box until Apply
  useEffect(() => {
    onPreviewGeometry({
      ...geometry,
      crop: null,
      aspectRatio,
      rotation,
      flipH,
      flipV,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rotation, flipH, flipV]);

  const startDrag = (kind: DragKind, e: React.PointerEvent) => {
    e.stopPropagation();
    e.preventDefault();
    dragRef.current = {
      kind,
      startX: e.clientX,
      startY: e.clientY,
      startRect: { ...draftRect },
    };

    const onMove = (ev: PointerEvent) => {
      const st = dragRef.current;
      const el = containerRef.current;
      if (!st || !el) return;
      const bounds = el.getBoundingClientRect();
      if (bounds.width <= 0 || bounds.height <= 0) return;

      const dx = (ev.clientX - st.startX) / bounds.width;
      const dy = (ev.clientY - st.startY) / bounds.height;
      const r = st.startRect;
      const minSize = 0.1;

      if (st.kind === 'move') {
        setDraftRect({
          x: clamp(r.x + dx, 0, 1 - r.w),
          y: clamp(r.y + dy, 0, 1 - r.h),
          w: r.w,
          h: r.h,
        });
        return;
      }

      let x1 = r.x;
      let y1 = r.y;
      let x2 = r.x + r.w;
      let y2 = r.y + r.h;

      if (st.kind.includes('w')) x1 = clamp(r.x + dx, 0, x2 - minSize);
      if (st.kind.includes('e')) x2 = clamp(r.x + r.w + dx, x1 + minSize, 1);
      if (st.kind.includes('n')) y1 = clamp(r.y + dy, 0, y2 - minSize);
      if (st.kind.includes('s')) y2 = clamp(r.y + r.h + dy, y1 + minSize, 1);

      let nextW = x2 - x1;
      let nextH = y2 - y1;

      if (lockedRatio) {
        const normRatio = lockedRatio / Math.max(imageAspect, 0.1);
        if (st.kind === 'n' || st.kind === 's') {
          nextW = nextH * normRatio;
          const cx = (x1 + x2) / 2;
          x1 = clamp(cx - nextW / 2, 0, 1 - nextW);
          x2 = x1 + nextW;
        } else {
          nextH = nextW / normRatio;
          if (st.kind.includes('n')) {
            y1 = clamp(y2 - nextH, 0, y2 - minSize);
            nextH = y2 - y1;
            nextW = nextH * normRatio;
          } else {
            y2 = clamp(y1 + nextH, y1 + minSize, 1);
            nextH = y2 - y1;
            nextW = nextH * normRatio;
          }
          if (st.kind.includes('w')) {
            x1 = clamp(x2 - nextW, 0, x2 - minSize);
          } else {
            x2 = clamp(x1 + nextW, x1 + minSize, 1);
          }
        }
      }

      setDraftRect({
        x: clamp(x1, 0, 1 - minSize),
        y: clamp(y1, 0, 1 - minSize),
        w: clamp(x2 - x1, minSize, 1 - x1),
        h: clamp(y2 - y1, minSize, 1 - y1),
      });
    };

    const onUp = () => {
      dragRef.current = null;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const handleSelectAspect = (opt: AspectOption) => {
    setAspectRatio(opt.id);
    if (opt.ratio) {
      setDraftRect((prev) => fitCropToRatio(prev, opt.ratio!, imageAspect));
    }
  };

  const handleReset = () => {
    setDraftRect({ x: 0, y: 0, w: 1, h: 1 });
    setAspectRatio('free');
    setRotation(0);
    setFlipH(false);
    setFlipV(false);
  };

  const handleApply = () => {
    const isFull =
      draftRect.x < 0.005 &&
      draftRect.y < 0.005 &&
      draftRect.w > 0.99 &&
      draftRect.h > 0.99;
    onApply({
      ...geometry,
      crop: isFull ? null : draftRect,
      aspectRatio,
      rotation,
      flipH,
      flipV,
    });
  };

  return (
    <>
      {/* Interactive rule-of-thirds crop frame over the image */}
      <div
        ref={containerRef}
        className="absolute inset-0 z-30 select-none"
        data-testid="crop-overlay"
      >
        {/* 4 darkened outer masks */}
        <div
          className="absolute left-0 right-0 top-0 bg-black/62 pointer-events-none"
          style={{ height: `${draftRect.y * 100}%` }}
        />
        <div
          className="absolute left-0 right-0 bottom-0 bg-black/62 pointer-events-none"
          style={{ height: `${(1 - draftRect.y - draftRect.h) * 100}%` }}
        />
        <div
          className="absolute left-0 bg-black/62 pointer-events-none"
          style={{
            top: `${draftRect.y * 100}%`,
            height: `${draftRect.h * 100}%`,
            width: `${draftRect.x * 100}%`,
          }}
        />
        <div
          className="absolute right-0 bg-black/62 pointer-events-none"
          style={{
            top: `${draftRect.y * 100}%`,
            height: `${draftRect.h * 100}%`,
            width: `${(1 - draftRect.x - draftRect.w) * 100}%`,
          }}
        />

        {/* Active crop box */}
        <div
          onPointerDown={(e) => startDrag('move', e)}
          style={{
            left: `${draftRect.x * 100}%`,
            top: `${draftRect.y * 100}%`,
            width: `${draftRect.w * 100}%`,
            height: `${draftRect.h * 100}%`,
          }}
          className="absolute border border-white/90 cursor-move shadow-[0_0_0_1px_rgba(0,0,0,0.5)]"
        >
          {/* Rule of thirds grid */}
          <div className="pointer-events-none absolute inset-0">
            <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/30" />
            <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/30" />
            <div className="absolute top-1/3 left-0 right-0 h-px bg-white/30" />
            <div className="absolute top-2/3 left-0 right-0 h-px bg-white/30" />
          </div>

          {/* 4 corner handles */}
          <div
            onPointerDown={(e) => startDrag('nw', e)}
            className="absolute -top-1.5 -left-1.5 w-4 h-4 border-t-[3px] border-l-[3px] border-[#F5A623] cursor-nwse-resize"
          />
          <div
            onPointerDown={(e) => startDrag('ne', e)}
            className="absolute -top-1.5 -right-1.5 w-4 h-4 border-t-[3px] border-r-[3px] border-[#F5A623] cursor-nesw-resize"
          />
          <div
            onPointerDown={(e) => startDrag('sw', e)}
            className="absolute -bottom-1.5 -left-1.5 w-4 h-4 border-b-[3px] border-l-[3px] border-[#F5A623] cursor-nesw-resize"
          />
          <div
            onPointerDown={(e) => startDrag('se', e)}
            className="absolute -bottom-1.5 -right-1.5 w-4 h-4 border-b-[3px] border-r-[3px] border-[#F5A623] cursor-nwse-resize"
          />

          {/* Edge handles */}
          <div
            onPointerDown={(e) => startDrag('n', e)}
            className="absolute -top-1 left-1/2 -translate-x-1/2 w-8 h-2 cursor-ns-resize flex items-center justify-center"
          >
            <span className="w-6 h-[2.5px] rounded-full bg-white/85" />
          </div>
          <div
            onPointerDown={(e) => startDrag('s', e)}
            className="absolute -bottom-1 left-1/2 -translate-x-1/2 w-8 h-2 cursor-ns-resize flex items-center justify-center"
          >
            <span className="w-6 h-[2.5px] rounded-full bg-white/85" />
          </div>
          <div
            onPointerDown={(e) => startDrag('w', e)}
            className="absolute -left-1 top-1/2 -translate-y-1/2 w-2 h-8 cursor-ew-resize flex items-center justify-center"
          >
            <span className="h-6 w-[2.5px] rounded-full bg-white/85" />
          </div>
          <div
            onPointerDown={(e) => startDrag('e', e)}
            className="absolute -right-1 top-1/2 -translate-y-1/2 w-2 h-8 cursor-ew-resize flex items-center justify-center"
          >
            <span className="h-6 w-[2.5px] rounded-full bg-white/85" />
          </div>
        </div>
      </div>

      {/* Floating Crop Control Bar pinned near bottom of viewport */}
      <div
        onClick={(e) => e.stopPropagation()}
        onPointerDown={(e) => e.stopPropagation()}
        className="fixed bottom-[106px] left-1/2 -translate-x-1/2 z-40 flex flex-col gap-2 px-3.5 py-2.5 rounded-xl bg-[#181A1F]/95 backdrop-blur-md border border-white/12 shadow-[0_14px_40px_rgba(0,0,0,0.7)] max-w-[90vw]"
      >
        {/* Aspect ratio capsules */}
        <div className="flex items-center gap-1 flex-wrap justify-center">
          {ASPECT_OPTIONS.map((opt) => {
            const active = aspectRatio === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => handleSelectAspect(opt)}
                className={`px-2 py-1 rounded text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#F5A623] text-[#111214]'
                    : 'bg-[#23262C] text-[#A4ABB8] hover:text-white hover:bg-[#2C3039]'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* Rotation + Flip + Actions */}
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2">
            <span className="text-[11px] text-[#9BA1AE] whitespace-nowrap">旋转</span>
            <input
              type="range"
              aria-label="裁剪旋转角度"
              min={-45}
              max={45}
              step={0.5}
              value={rotation}
              onChange={(e) => setRotation(parseFloat(e.target.value))}
              className="w-28"
            />
            <span className="text-[11px] tabular-nums text-[#ECEEF2] w-9 text-right">
              {rotation > 0 ? `+${rotation.toFixed(1)}°` : `${rotation.toFixed(1)}°`}
            </span>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setFlipH((v) => !v)}
              title="水平翻转"
              className={`p-1.5 rounded transition-colors cursor-pointer ${
                flipH
                  ? 'bg-[#F5A623]/20 text-[#F5A623] border border-[#F5A623]/40'
                  : 'bg-[#23262C] text-[#A4ABB8] hover:text-white'
              }`}
            >
              <FlipHorizontal2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setFlipV((v) => !v)}
              title="垂直翻转"
              className={`p-1.5 rounded transition-colors cursor-pointer ${
                flipV
                  ? 'bg-[#F5A623]/20 text-[#F5A623] border border-[#F5A623]/40'
                  : 'bg-[#23262C] text-[#A4ABB8] hover:text-white'
              }`}
            >
              <FlipVertical2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={handleReset}
              title="重置裁剪与旋转"
              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#23262C] hover:bg-[#2C3039] text-[11px] text-[#A4ABB8] hover:text-white transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>重置</span>
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#23262C] hover:bg-[#2F343E] text-[11.5px] text-[#C9CED8] transition-colors cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
              <span>取消</span>
            </button>
            <button
              type="button"
              onClick={handleApply}
              data-testid="crop-apply-btn"
              className="inline-flex items-center gap-1 px-3 py-1 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] text-[11.5px] font-semibold text-[#111214] transition-colors cursor-pointer"
            >
              <Check className="w-3.5 h-3.5" />
              <span>应用裁剪</span>
            </button>
          </div>
        </div>
      </div>
    </>
  );
};

export default CropOverlay;
