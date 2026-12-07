import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { ColorSettings, ColorWheelVal } from '../../types/recipe';
import { ProSlider } from '../common/ProSlider';

export interface SingleColorWheelProps {
  label: string;
  value: ColorWheelVal;
  onChange: (next: ColorWheelVal) => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  size?: number;
  selected?: boolean;
  onSelect?: () => void;
  testId?: string;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function isWheelModified(v: ColorWheelVal): boolean {
  return v.sat > 0.5 || Math.abs(v.lum) > 0.5;
}

export const SingleColorWheel: React.FC<SingleColorWheelProps> = ({
  label,
  value,
  onChange,
  onDragStart,
  onDragEnd,
  size = 86,
  selected = false,
  onSelect,
  testId,
}) => {
  const wheelRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const [dragging, setDragging] = useState(false);
  const valueRef = useRef(value);

  useEffect(() => {
    valueRef.current = value;
  }, [value]);

  const radius = size / 2;
  const usableRadius = radius - 6;

  const updateFromClient = useCallback(
    (clientX: number, clientY: number) => {
      const el = wheelRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const dx = clientX - cx;
      const dy = clientY - cy;
      const maxR = rect.width / 2 - 6;
      const dist = Math.hypot(dx, dy);
      const sat = Math.round(clamp((dist / Math.max(1, maxR)) * 100, 0, 100));
      const hue = Math.round(((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360);
      onChange({
        hue: sat === 0 ? 0 : hue,
        sat,
        lum: valueRef.current.lum,
      });
    },
    [onChange]
  );

  const finishDrag = useCallback(() => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setDragging(false);
    onDragEnd?.();
  }, [onDragEnd]);

  useEffect(() => {
    if (!dragging) return;
    const handleMove = (e: PointerEvent) => {
      updateFromClient(e.clientX, e.clientY);
    };
    const handleUp = () => finishDrag();
    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
    window.addEventListener('pointercancel', handleUp);
    window.addEventListener('mouseup', handleUp);
    return () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
      window.removeEventListener('pointercancel', handleUp);
      window.removeEventListener('mouseup', handleUp);
    };
  }, [dragging, finishDrag, updateFromClient]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    onSelect?.();
    draggingRef.current = true;
    setDragging(true);
    onDragStart?.();
    updateFromClient(e.clientX, e.clientY);
  };

  const handleResetAll = (e?: React.MouseEvent) => {
    e?.stopPropagation();
    onDragStart?.();
    onChange({ hue: 0, sat: 0, lum: 0 });
    onDragEnd?.();
  };

  const rad = (value.hue * Math.PI) / 180;
  const dotR = (clamp(value.sat, 0, 100) / 100) * usableRadius;
  const dotX = radius + Math.cos(rad) * dotR;
  const dotY = radius + Math.sin(rad) * dotR;
  const modified = isWheelModified(value);

  const indicatorColor =
    value.sat > 2 ? `hsl(${value.hue}, ${Math.min(100, 50 + value.sat * 0.5)}%, 58%)` : '#ECEEF2';

  return (
    <div
      className={`flex flex-col items-center gap-1.5 p-1.5 rounded-lg border transition-colors ${
        selected
          ? 'bg-[#20232A] border-[#F5A623]/40'
          : 'bg-[#15171C] border-white/[0.06] hover:border-white/[0.12]'
      }`}
      onClick={onSelect}
    >
      {/* Header row */}
      <div className="w-full flex items-center justify-between px-0.5">
        <span className={`text-[11px] font-medium ${modified ? 'text-[#ECEEF2]' : 'text-[#9BA1AE]'}`}>
          {label}
        </span>
        <button
          type="button"
          onClick={handleResetAll}
          title={`重置${label}`}
          className={`p-0.5 rounded transition-colors cursor-pointer ${
            modified
              ? 'text-[#9BA1AE] hover:text-[#F5A623]'
              : 'text-[#4B515E] opacity-50 hover:opacity-100'
          }`}
        >
          <RotateCcw className="w-2.5 h-2.5" />
        </button>
      </div>

      {/* Circular Interactive Hue/Saturation Wheel */}
      <div
        ref={wheelRef}
        data-testid={testId}
        onPointerDown={handlePointerDown}
        onDoubleClick={handleResetAll}
        title="拖拽调整色相与饱和度，双击归零"
        style={{ width: size, height: size }}
        className="relative rounded-full cursor-crosshair select-none touch-none shadow-[inset_0_0_12px_rgba(0,0,0,0.65)] ring-1 ring-white/15 overflow-hidden"
      >
        {/* Hue ring background */}
        <div
          className="absolute inset-0 rounded-full"
          style={{
            background:
              'conic-gradient(from 90deg, #ff3b30 0deg, #ffcc00 60deg, #34c759 120deg, #00c7be 180deg, #007aff 240deg, #af52de 300deg, #ff3b30 360deg)',
            opacity: 0.72,
          }}
        />
        {/* Radial neutral darkroom center */}
        <div
          className="absolute inset-0 rounded-full"
          style={{
            background:
              'radial-gradient(circle, #20232B 0%, rgba(32,35,43,0.82) 34%, rgba(32,35,43,0.22) 74%, rgba(16,18,22,0.12) 100%)',
          }}
        />

        {/* Crosshair, guide circle & vector line */}
        <svg
          width={size}
          height={size}
          viewBox={`0 0 ${size} ${size}`}
          className="pointer-events-none absolute inset-0"
        >
          <circle
            cx={radius}
            cy={radius}
            r={usableRadius * 0.5}
            fill="none"
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={0.8}
            strokeDasharray="2 2"
          />
          <line
            x1={radius}
            y1={5}
            x2={radius}
            y2={size - 5}
            stroke="rgba(255,255,255,0.16)"
            strokeWidth={0.75}
          />
          <line
            x1={5}
            y1={radius}
            x2={size - 5}
            y2={radius}
            stroke="rgba(255,255,255,0.16)"
            strokeWidth={0.75}
          />
          {value.sat > 1 && (
            <line
              x1={radius}
              y1={radius}
              x2={dotX}
              y2={dotY}
              stroke="rgba(255,255,255,0.55)"
              strokeWidth={1.1}
            />
          )}
          <circle
            cx={dotX}
            cy={dotY}
            r={dragging ? 5.2 : 4.2}
            fill={indicatorColor}
            stroke="#FFFFFF"
            strokeWidth={1.6}
          />
        </svg>
      </div>

      {/* Compact Hue / Sat readout */}
      <div className="w-full flex items-center justify-between text-[9.5px] text-[#7D8594] tabular-nums px-0.5">
        <span>H {Math.round(value.hue)}°</span>
        <span>S {Math.round(value.sat)}</span>
      </div>
    </div>
  );
};

export interface ColorGradingWheelsProps {
  grading: ColorSettings['colorGrading'];
  onChangeWheel: (
    zone: 'shadows' | 'midtones' | 'highlights',
    next: ColorWheelVal
  ) => void;
  onChangeBalance: (balance: number) => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
}

const WHEEL_ZONES: Array<{
  key: 'shadows' | 'midtones' | 'highlights';
  label: string;
}> = [
  { key: 'shadows', label: '阴影' },
  { key: 'midtones', label: '中间调' },
  { key: 'highlights', label: '高光' },
];

export const ColorWheel: React.FC<ColorGradingWheelsProps> = ({
  grading,
  onChangeWheel,
  onChangeBalance,
  onDragStart,
  onDragEnd,
}) => {
  const [selectedZone, setSelectedZone] = useState<'shadows' | 'midtones' | 'highlights'>('shadows');
  const activeWheel = grading[selectedZone];
  const activeLabel = WHEEL_ZONES.find((z) => z.key === selectedZone)?.label ?? '阴影';

  return (
    <div className="flex flex-col gap-2.5" data-testid="color-grading-wheels">
      {/* 3 interactive circular wheels */}
      <div className="grid grid-cols-3 gap-1.5">
        {WHEEL_ZONES.map((zone) => (
          <SingleColorWheel
            key={zone.key}
            label={zone.label}
            value={grading[zone.key]}
            selected={selectedZone === zone.key}
            onSelect={() => setSelectedZone(zone.key)}
            onChange={(next) => onChangeWheel(zone.key, next)}
            onDragStart={onDragStart}
            onDragEnd={onDragEnd}
            size={80}
            testId={`color-wheel-${zone.key}`}
          />
        ))}
      </div>

      {/* Active wheel luminance & global balance */}
      <div className="flex flex-col gap-2 pt-1 border-t border-white/[0.06]">
        <ProSlider
          label={`${activeLabel}明度`}
          value={activeWheel.lum}
          min={-100}
          max={100}
          bipolar
          compact
          onChange={(lum) =>
            onChangeWheel(selectedZone, { ...activeWheel, lum })
          }
          onDragStart={onDragStart}
          onDragEnd={onDragEnd}
          testId={`color-wheel-lum-${selectedZone}`}
        />
        <ProSlider
          label="色彩平衡"
          value={grading.balance}
          min={-100}
          max={100}
          bipolar
          compact
          onChange={onChangeBalance}
          onDragStart={onDragStart}
          onDragEnd={onDragEnd}
          testId="color-grading-balance"
        />
      </div>
    </div>
  );
};

export default ColorWheel;
