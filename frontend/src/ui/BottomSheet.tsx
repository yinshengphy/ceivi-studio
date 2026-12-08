import React, { useRef, useState } from 'react';

export interface BottomSheetProps {
  open: boolean;
  title?: string;
  headerRight?: React.ReactNode;
  onClose: () => void;
  children: React.ReactNode;
  testId?: string;
}

export const BottomSheet: React.FC<BottomSheetProps> = ({
  open,
  title,
  headerRight,
  onClose,
  children,
  testId,
}) => {
  const dragStartY = useRef<number | null>(null);
  const [dragOffset, setDragOffset] = useState(0);

  if (!open) return null;

  const handleHandleDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStartY.current = e.clientY;
  };

  const handleHandleMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartY.current === null) return;
    const dy = Math.max(0, e.clientY - dragStartY.current);
    setDragOffset(dy);
  };

  const handleHandleUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartY.current === null) return;
    const dy = Math.max(0, e.clientY - dragStartY.current);
    dragStartY.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragOffset(0);
    if (dy > 80) onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center"
      role="dialog"
      aria-modal="true"
      aria-label={title ?? '弹窗'}
      data-testid={testId}
    >
      {/* Backdrop */}
      <button
        type="button"
        aria-label="关闭弹窗"
        onClick={onClose}
        className="absolute inset-0 bg-black/65 transition-opacity"
      />

      {/* Sheet container */}
      <div
        className="relative z-10 w-full max-w-[720px] max-h-[86dvh] flex flex-col rounded-t-[24px] bg-[#1A1C20] border-t border-white/10 shadow-[0_-12px_40px_rgba(0,0,0,0.65)] pb-[max(16px,env(safe-area-inset-bottom))]"
        style={{
          transform: dragOffset > 0 ? `translateY(${dragOffset}px)` : undefined,
          transition: dragOffset === 0 ? 'transform 180ms ease-out' : undefined,
        }}
      >
        {/* Drag handle */}
        <div
          onPointerDown={handleHandleDown}
          onPointerMove={handleHandleMove}
          onPointerUp={handleHandleUp}
          onPointerCancel={handleHandleUp}
          className="w-full py-3 flex items-center justify-center touch-none cursor-grab active:cursor-grabbing"
        >
          <span className="w-10 h-1 rounded-full bg-white/25" />
        </div>

        {(title || headerRight) && (
          <div className="px-5 pb-3 flex items-center justify-between gap-3">
            {title ? (
              <h2 className="text-[16px] font-semibold text-white">{title}</h2>
            ) : (
              <span />
            )}
            {headerRight}
          </div>
        )}

        <div className="px-5 overflow-y-auto flex-1">{children}</div>
      </div>
    </div>
  );
};
