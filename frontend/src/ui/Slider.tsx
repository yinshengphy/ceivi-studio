import React, { useCallback, useRef, useState } from 'react';
import { platform } from '../platform';

export interface SliderProps {
  label?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  /** Always show formatted value inline beside the label (e.g. "强度 80"). */
  showInlineValue?: boolean;
  /** Show value right-aligned as well (e.g. Export quality). */
  showRightValue?: boolean;
  /** Keep bubble visible even when idle (defaults to only while dragging). */
  alwaysShowBubble?: boolean;
  formatValue?: (v: number) => string;
  disabled?: boolean;
  onChange: (value: number) => void;
  onChangeStart?: () => void;
  onChangeEnd?: () => void;
  testId?: string;
}

function quantize(v: number, min: number, max: number, step: number): number {
  const clamped = Math.max(min, Math.min(max, v));
  const steps = Math.round((clamped - min) / step);
  const raw = min + steps * step;
  const decimals = step < 1 ? Math.max(1, Math.ceil(-Math.log10(step))) : 0;
  return Number(Math.max(min, Math.min(max, raw)).toFixed(decimals));
}

export const Slider: React.FC<SliderProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  defaultValue = min,
  showInlineValue = false,
  showRightValue = false,
  alwaysShowBubble = false,
  formatValue,
  disabled = false,
  onChange,
  onChangeStart,
  onChangeEnd,
  testId,
}) => {
  const trackRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);
  const lastTapRef = useRef(0);
  const lastValRef = useRef(value);
  const [dragging, setDragging] = useState(false);

  const fmt = useCallback(
    (v: number) => (formatValue ? formatValue(v) : String(step < 1 ? v.toFixed(1) : Math.round(v))),
    [formatValue, step]
  );

  const pct = max > min ? Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100)) : 0;

  const valueFromClientX = useCallback(
    (clientX: number): number => {
      const rect = trackRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return value;
      const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      return quantize(min + t * (max - min), min, max, step);
    },
    [min, max, step, value]
  );

  const resetToDefault = useCallback(() => {
    if (disabled) return;
    const def = quantize(defaultValue, min, max, step);
    if (def === value) return;
    onChangeStart?.();
    onChange(def);
    onChangeEnd?.();
    platform.haptic('medium');
  }, [defaultValue, disabled, max, min, onChange, onChangeEnd, onChangeStart, step, value]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled) return;
    e.preventDefault();
    const now = Date.now();
    if (now - lastTapRef.current < 300) {
      lastTapRef.current = 0;
      resetToDefault();
      return;
    }
    lastTapRef.current = now;

    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = true;
    setDragging(true);
    onChangeStart?.();
    const next = valueFromClientX(e.clientX);
    lastValRef.current = next;
    if (next !== value) {
      onChange(next);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current || disabled) return;
    e.preventDefault();
    const next = valueFromClientX(e.clientX);
    if (next !== lastValRef.current) {
      const crossedDefault =
        (lastValRef.current < defaultValue && next >= defaultValue) ||
        (lastValRef.current > defaultValue && next <= defaultValue);
      if (crossedDefault || next === min || next === max) {
        platform.haptic('selection');
      }
      lastValRef.current = next;
      onChange(next);
    }
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    onChangeEnd?.();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    let next: number | null = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      next = quantize(value + step, min, max, step);
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      next = quantize(value - step, min, max, step);
    } else if (e.key === 'PageUp') {
      next = quantize(value + step * 5, min, max, step);
    } else if (e.key === 'PageDown') {
      next = quantize(value - step * 5, min, max, step);
    } else if (e.key === 'Home') {
      next = quantize(min, min, max, step);
    } else if (e.key === 'End') {
      next = quantize(max, min, max, step);
    }
    if (next === null) return;
    e.preventDefault();
    if (next !== value) {
      onChangeStart?.();
      onChange(next);
      onChangeEnd?.();
    }
  };

  const showBubble = dragging || alwaysShowBubble;

  return (
    <div
      className={`w-full select-none ${disabled ? 'opacity-40 pointer-events-none' : ''}`}
      data-testid={testId}
    >
      {(label || showRightValue) && !showInlineValue && showRightValue && (
        <div className="flex items-center justify-between mb-1">
          <button
            type="button"
            onDoubleClick={resetToDefault}
            className="text-[14px] text-[#F4F5F7] font-medium text-left"
          >
            {label}
          </button>
          <span className="text-[14px] text-[#A1A6B3] tabular-nums">{fmt(value)}</span>
        </div>
      )}

      <div className="flex items-center gap-3">
        {label && !showRightValue && (
          <button
            type="button"
            onClick={() => {
              const now = Date.now();
              if (now - lastTapRef.current < 320) {
                lastTapRef.current = 0;
                resetToDefault();
              } else {
                lastTapRef.current = now;
              }
            }}
            className="shrink-0 min-h-[44px] flex items-center gap-1.5 text-[14px] text-[#F4F5F7] font-medium whitespace-nowrap"
          >
            <span>{label}</span>
            {showInlineValue && (
              <span className="text-[14px] text-[#D2D6E0] tabular-nums">{fmt(value)}</span>
            )}
          </button>
        )}

        <div
          ref={trackRef}
          role="slider"
          tabIndex={disabled ? -1 : 0}
          aria-label={label ?? '滑杆'}
          aria-valuemin={min}
          aria-valuemax={max}
          aria-valuenow={value}
          onKeyDown={handleKeyDown}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishDrag}
          onPointerCancel={finishDrag}
          className="relative flex-1 min-h-[44px] flex items-center touch-none cursor-pointer"
        >
          {/* Base rail */}
          <div className="relative w-full h-[3px] rounded-full bg-white/18">
            {/* Active coral fill */}
            <div
              className="absolute inset-y-0 left-0 rounded-full bg-[#FF8A65]"
              style={{ width: `${pct}%` }}
            />
          </div>

          {/* Floating value bubble during drag */}
          {showBubble && (
            <div
              className="pointer-events-none absolute -top-[28px] -translate-x-1/2 z-20"
              style={{ left: `${pct}%` }}
            >
              <div className="relative px-2.5 py-0.5 rounded-lg bg-[#FFD5C6] text-[#0E0F12] text-[12px] font-semibold tabular-nums shadow-md whitespace-nowrap">
                {fmt(value)}
                <span className="absolute left-1/2 -bottom-[4px] -translate-x-1/2 w-2 h-2 rotate-45 bg-[#FFD5C6]" />
              </div>
            </div>
          )}

          {/* Thumb */}
          <div
            className={`pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF8A65] shadow-[0_2px_8px_rgba(0,0,0,0.5)] transition-transform duration-100 ${
              dragging ? 'w-[22px] h-[22px] scale-105 ring-4 ring-[#FF8A65]/25' : 'w-[18px] h-[18px]'
            }`}
            style={{ left: `${pct}%` }}
          />
        </div>
      </div>
    </div>
  );
};
