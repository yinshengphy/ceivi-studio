import React, { useCallback, useEffect, useRef, useState } from 'react';

export interface ProSliderProps {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  defaultValue?: number;
  onChange: (value: number) => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  /** Force bipolar fill from zero/center. Auto-enabled when min < 0 && max > 0. */
  bipolar?: boolean;
  /** Optional custom CSS gradient for track (e.g. temperature blue-to-yellow). */
  trackGradient?: string;
  /** Unit suffix displayed after numeric value (e.g. '%', '°'). */
  unit?: string;
  /** Custom value formatter. */
  formatValue?: (val: number) => string;
  /** Optional pill badge next to label (e.g. '推荐·保毛孔'). */
  badge?: string;
  disabled?: boolean;
  compact?: boolean;
  className?: string;
  testId?: string;
}

function getPrecision(step: number): number {
  const s = String(step);
  const idx = s.indexOf('.');
  return idx === -1 ? 0 : s.length - idx - 1;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export const ProSlider: React.FC<ProSliderProps> = ({
  label,
  value,
  min = 0,
  max = 100,
  step = 1,
  defaultValue,
  onChange,
  onDragStart,
  onDragEnd,
  bipolar,
  trackGradient,
  unit = '',
  formatValue,
  badge,
  disabled = false,
  compact = false,
  className = '',
  testId,
}) => {
  const isBipolar = bipolar ?? (min < 0 && max > 0);
  const resolvedDefault = defaultValue ?? (isBipolar ? 0 : min);
  const precision = getPrecision(step);
  const safeValue = Number.isFinite(value) ? clamp(value, min, max) : resolvedDefault;
  const isModified = Math.abs(safeValue - resolvedDefault) > Math.max(step * 0.01, 1e-4);

  const [isDragging, setIsDragging] = useState(false);
  const [editingNumber, setEditingNumber] = useState(false);
  const [draftText, setDraftText] = useState('');
  const draggingRef = useRef(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const endDrag = useCallback(() => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setIsDragging(false);
    onDragEnd?.();
  }, [onDragEnd]);

  useEffect(() => {
    if (!isDragging) return;
    const handleUp = () => endDrag();
    window.addEventListener('pointerup', handleUp);
    window.addEventListener('pointercancel', handleUp);
    window.addEventListener('mouseup', handleUp);
    return () => {
      window.removeEventListener('pointerup', handleUp);
      window.removeEventListener('pointercancel', handleUp);
      window.removeEventListener('mouseup', handleUp);
    };
  }, [isDragging, endDrag]);

  const handlePointerDown = () => {
    if (disabled) return;
    if (!draggingRef.current) {
      draggingRef.current = true;
      setIsDragging(true);
      onDragStart?.();
    }
  };

  const handleRangeChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (disabled) return;
    const parsed = parseFloat(e.target.value);
    if (!Number.isNaN(parsed)) {
      const rounded = Number(parsed.toFixed(precision));
      onChange(clamp(rounded, min, max));
    }
  };

  const handleReset = () => {
    if (disabled) return;
    if (!isModified) return;
    onDragStart?.();
    onChange(resolvedDefault);
    onDragEnd?.();
  };

  const startNumberEdit = () => {
    if (disabled) return;
    setDraftText(precision > 0 ? safeValue.toFixed(precision) : String(Math.round(safeValue)));
    setEditingNumber(true);
    requestAnimationFrame(() => {
      inputRef.current?.select();
    });
  };

  const commitNumberEdit = () => {
    setEditingNumber(false);
    const parsed = parseFloat(draftText);
    if (!Number.isNaN(parsed)) {
      const next = clamp(Number(parsed.toFixed(precision)), min, max);
      if (Math.abs(next - safeValue) > 1e-6) {
        onDragStart?.();
        onChange(next);
        onDragEnd?.();
      }
    }
  };

  const span = max - min || 1;
  const pct = clamp(((safeValue - min) / span) * 100, 0, 100);
  const zeroPct = isBipolar ? clamp(((0 - min) / span) * 100, 0, 100) : 0;
  const fillLeft = isBipolar ? Math.min(zeroPct, pct) : 0;
  const fillWidth = isBipolar ? Math.abs(pct - zeroPct) : pct;

  const formattedVal = formatValue
    ? formatValue(safeValue)
    : `${isBipolar && safeValue > 0 ? '+' : ''}${
        precision > 0 ? safeValue.toFixed(precision) : Math.round(safeValue)
      }${unit}`;

  return (
    <div
      className={`group flex flex-col ${compact ? 'gap-1' : 'gap-1.5'} ${
        disabled ? 'opacity-45 pointer-events-none' : ''
      } ${className}`}
      data-testid={testId}
    >
      <div className="flex items-center justify-between gap-2 min-h-[16px]">
        <div className="flex items-center gap-1.5 min-w-0">
          <button
            type="button"
            onDoubleClick={handleReset}
            title="双击恢复默认值"
            className={`text-left truncate transition-colors cursor-default ${
              compact ? 'text-[11px]' : 'text-[11.5px]'
            } ${isModified ? 'text-[#ECEEF2]' : 'text-[#9BA1AE] group-hover:text-[#D1D6E0]'}`}
          >
            {label}
          </button>
          {badge && (
            <span className="shrink-0 px-1.5 py-[1px] rounded text-[9.5px] font-medium bg-[#F5A623]/15 text-[#FFB84D] border border-[#F5A623]/25 leading-tight">
              {badge}
            </span>
          )}
        </div>

        {editingNumber ? (
          <input
            ref={inputRef}
            type="text"
            value={draftText}
            onChange={(e) => setDraftText(e.target.value)}
            onBlur={commitNumberEdit}
            onKeyDown={(e) => {
              if (e.key === 'Enter') commitNumberEdit();
              if (e.key === 'Escape') setEditingNumber(false);
            }}
            className="w-12 h-[18px] px-1 text-right text-[11px] tabular-nums bg-[#111214] text-[#ECEEF2] border border-[#F5A623] rounded outline-none"
          />
        ) : (
          <button
            type="button"
            onClick={startNumberEdit}
            onDoubleClick={handleReset}
            title="单击输入精确数值，双击归零"
            className={`shrink-0 px-1 py-0 rounded text-[11px] tabular-nums transition-colors hover:bg-white/[0.06] ${
              isDragging
                ? 'text-[#FFB84D] font-medium'
                : isModified
                ? 'text-[#F5A623]'
                : 'text-[#8C93A0]'
            }`}
          >
            {formattedVal}
          </button>
        )}
      </div>

      {/* Custom visual track with transparent native range input on top */}
      <div
        className={`relative flex items-center w-full ${compact ? 'h-4' : 'h-[18px]'}`}
        onDoubleClick={handleReset}
      >
        {/* Base rail */}
        <div
          className="relative w-full h-[3.5px] rounded-full overflow-hidden"
          style={{
            background: trackGradient || 'rgba(255, 255, 255, 0.12)',
          }}
        >
          {/* Active fill (only when no custom rainbow/gradient track) */}
          {!trackGradient && (
            <div
              className="absolute top-0 bottom-0 rounded-full transition-[background-color] duration-100"
              style={{
                left: `${fillLeft}%`,
                width: `${fillWidth}%`,
                backgroundColor: isDragging
                  ? '#FFB84D'
                  : isModified
                  ? '#F5A623'
                  : 'rgba(236, 238, 242, 0.5)',
              }}
            />
          )}
        </div>

        {/* Center zero tick for bipolar sliders */}
        {isBipolar && (
          <div
            className="pointer-events-none absolute top-1/2 -translate-y-1/2 w-[1.5px] h-[7px] rounded-full bg-white/35"
            style={{ left: `calc(${zeroPct}% - 0.75px)` }}
          />
        )}

        {/* Crisp visual thumb */}
        <div
          className={`pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 rounded-full transition-transform duration-100 ${
            isDragging
              ? 'w-[13px] h-[13px] bg-[#FFB84D] ring-4 ring-[#F5A623]/25 scale-105'
              : 'w-[11px] h-[11px] bg-[#F1F3F5] group-hover:bg-[#F5A623] group-hover:scale-110'
          }`}
          style={{
            left: `${pct}%`,
            boxShadow: '0 1px 4px rgba(0,0,0,0.65), 0 0 0 1.5px #181A1F',
          }}
        />

        {/* Real native range input for accessibility, keyboard, and Playwright fill() */}
        <input
          type="range"
          aria-label={label}
          min={min}
          max={max}
          step={step}
          value={safeValue}
          disabled={disabled}
          onPointerDown={handlePointerDown}
          onMouseDown={handlePointerDown}
          onChange={handleRangeChange}
          onDoubleClick={handleReset}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer m-0"
        />
      </div>
    </div>
  );
};

export default ProSlider;
