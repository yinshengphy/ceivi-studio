import React, { useCallback, useRef, useState } from 'react';
import { platform } from '../platform';

export interface BipolarSliderProps {
  label?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  defaultValue?: number;
  tickCount?: number;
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

export const BipolarSlider: React.FC<BipolarSliderProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  defaultValue = 0,
  tickCount = 25,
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
    (v: number) => {
      if (formatValue) return formatValue(v);
      const rounded = step < 1 ? Number(v.toFixed(2)) : Math.round(v);
      if (rounded > 0) return `+${step < 1 ? rounded.toFixed(1) : rounded}`;
      return String(step < 1 ? rounded.toFixed(1) : rounded);
    },
    [formatValue, step]
  );

  const span = Math.max(1e-6, max - min);
  const zeroPct = ((defaultValue - min) / span) * 100;
  const valPct = Math.max(0, Math.min(100, ((value - min) / span) * 100));
  const barLeft = Math.min(zeroPct, valPct);
  const barWidth = Math.abs(valPct - zeroPct);

  const valueFromClientX = useCallback(
    (clientX: number): number => {
      const rect = trackRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return value;
      const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      let next = quantize(min + t * (max - min), min, max, step);
      // Soft snap to center defaultValue within ~2.2% of track
      const snapRadius = (max - min) * 0.022;
      if (Math.abs(next - defaultValue) <= snapRadius && Math.abs(next - defaultValue) > 0) {
        next = defaultValue;
      }
      return next;
    },
    [defaultValue, max, min, step, value]
  );

  const resetToDefault = useCallback(() => {
    if (disabled) return;
    if (value === defaultValue) return;
    onChangeStart?.();
    onChange(defaultValue);
    onChangeEnd?.();
    platform.haptic('medium');
  }, [defaultValue, disabled, onChange, onChangeEnd, onChangeStart, value]);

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
    if (next !== value) onChange(next);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current || disabled) return;
    e.preventDefault();
    const next = valueFromClientX(e.clientX);
    if (next !== lastValRef.current) {
      if (next === defaultValue && lastValRef.current !== defaultValue) {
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

  const ticks = Array.from({ length: tickCount }, (_, i) => i);
  const midIdx = Math.floor((tickCount - 1) / 2);

  return (
    <div
      className={`w-full select-none flex items-center gap-3 ${disabled ? 'opacity-40 pointer-events-none' : ''}`}
      data-testid={testId}
    >
      {label && (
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
          className="shrink-0 min-h-[44px] flex items-center text-[14px] text-[#F4F5F7] font-medium whitespace-nowrap"
        >
          {label}
        </button>
      )}

      <div
        ref={trackRef}
        role="slider"
        tabIndex={disabled ? -1 : 0}
        aria-label={label ?? '双向滑杆'}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishDrag}
        onPointerCancel={finishDrag}
        className="relative flex-1 min-h-[44px] flex items-center touch-none cursor-pointer"
      >
        {/* Ruler tick marks */}
        <div className="w-full flex items-center justify-between pointer-events-none">
          {ticks.map((idx) => {
            const isCenter = idx === midIdx;
            const isMajor = idx % 6 === 0;
            return (
              <span
                key={idx}
                className={`w-[1.5px] rounded-full ${
                  isCenter
                    ? 'h-[14px] bg-white/45'
                    : isMajor
                      ? 'h-[11px] bg-white/30'
                      : 'h-[7px] bg-white/18'
                }`}
              />
            );
          })}
        </div>

        {/* Coral center anchor & active range bar */}
        {barWidth > 0.2 && (
          <>
            <div
              className="pointer-events-none absolute top-1/2 -translate-y-1/2 h-[3px] rounded-full bg-[#FF8A65]"
              style={{ left: `${barLeft}%`, width: `${barWidth}%` }}
            />
            <div
              className="pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-[2px] h-[14px] rounded-full bg-[#FF8A65]"
              style={{ left: `${zeroPct}%` }}
            />
          </>
        )}

        {/* Floating value bubble (shown while dragging or when non-zero & focused) */}
        {dragging && (
          <div
            className="pointer-events-none absolute -top-[28px] -translate-x-1/2 z-20"
            style={{ left: `${valPct}%` }}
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
          style={{ left: `${valPct}%` }}
        />
      </div>
    </div>
  );
};
