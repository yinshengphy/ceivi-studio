import React, { useMemo, useRef, useState } from 'react';
import {
  evaluateMonotoneCubicSpline,
  isIdentityCurve,
  normalizeCurvePoints,
} from '../../engine/curveMath';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import {
  createDefaultCurve,
  HSL_COLORS,
  type CurveChannel,
  type CurvePoint,
  type HslColor,
} from '../../types/recipe';
import { BipolarSlider, BottomSheet, SegmentedControl } from '../../ui';

const CHANNEL_META: Array<{ id: CurveChannel; label: string; stroke: string }> = [
  { id: 'rgb', label: 'RGB', stroke: '#FFFFFF' },
  { id: 'r', label: '红', stroke: '#F87171' },
  { id: 'g', label: '绿', stroke: '#4ADE80' },
  { id: 'b', label: '蓝', stroke: '#60A5FA' },
];

const HSL_SWATCHES: Record<HslColor, { label: string; hex: string }> = {
  red: { label: '红', hex: '#EF4444' },
  orange: { label: '橙', hex: '#F97316' },
  yellow: { label: '黄', hex: '#EAB308' },
  green: { label: '绿', hex: '#22C55E' },
  aqua: { label: '青', hex: '#06B6D4' },
  blue: { label: '蓝', hex: '#3B82F6' },
  purple: { label: '紫', hex: '#A855F7' },
  magenta: { label: '洋红', hex: '#EC4899' },
};

const SVG_SIZE = 240;
const PAD = 12;
const INNER = SVG_SIZE - PAD * 2;

function toSvg(p: CurvePoint): { x: number; y: number } {
  return { x: PAD + p.x * INNER, y: PAD + (1 - p.y) * INNER };
}

export const ProAdjustSheet: React.FC = () => {
  const open = useEditorStore((s) => s.sheets.includes('pro'));
  const closeSheet = useEditorStore((s) => s.closeSheet);
  const color = useEditorStore((s) => s.history.present.color);
  const setCurvePoints = useEditorStore((s) => s.setCurvePoints);
  const setHslValue = useEditorStore((s) => s.setHslValue);
  const resetProAdjust = useEditorStore((s) => s.resetProAdjust);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const [section, setSection] = useState<'curve' | 'hsl'>('curve');
  const [channel, setChannel] = useState<CurveChannel>('rgb');
  const [hslColor, setHslColor] = useState<HslColor>('orange');

  const svgRef = useRef<SVGSVGElement>(null);
  const dragIdxRef = useRef<number | null>(null);
  const lastTapRef = useRef<{ idx: number; time: number }>({ idx: -1, time: 0 });
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  const points = useMemo(() => normalizeCurvePoints(color.curve[channel]), [color.curve, channel]);
  const channelStroke = CHANNEL_META.find((c) => c.id === channel)?.stroke ?? '#FFFFFF';

  const splinePath = useMemo(() => {
    const samples = 48;
    const parts: string[] = [];
    for (let i = 0; i <= samples; i++) {
      const x = i / samples;
      const y = evaluateMonotoneCubicSpline(points, x);
      const s = toSvg({ x, y });
      parts.push(`${i === 0 ? 'M' : 'L'}${s.x.toFixed(1)},${s.y.toFixed(1)}`);
    }
    return parts.join(' ');
  }, [points]);

  const svgPointFromEvent = (e: React.PointerEvent<SVGSVGElement>): CurvePoint => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0.5, y: 0.5 };
    const nx = ((e.clientX - rect.left) / rect.width) * SVG_SIZE;
    const ny = ((e.clientY - rect.top) / rect.height) * SVG_SIZE;
    const x = Math.max(0, Math.min(1, (nx - PAD) / INNER));
    const y = Math.max(0, Math.min(1, 1 - (ny - PAD) / INNER));
    return { x, y };
  };

  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.preventDefault();
    const p = svgPointFromEvent(e);

    // Find closest existing point within generous touch threshold (~0.11 normalized)
    let closest = -1;
    let minDist = 0.11;
    points.forEach((pt, idx) => {
      const d = Math.hypot(pt.x - p.x, pt.y - p.y);
      if (d < minDist) {
        minDist = d;
        closest = idx;
      }
    });

    const now = Date.now();
    if (closest > 0 && closest < points.length - 1) {
      if (lastTapRef.current.idx === closest && now - lastTapRef.current.time < 300) {
        // Double-tap interior point to delete it
        lastTapRef.current = { idx: -1, time: 0 };
        const next = points.filter((_, i) => i !== closest);
        setCurvePoints(channel, next, true);
        platform.haptic('medium');
        return;
      }
      lastTapRef.current = { idx: closest, time: now };
    } else {
      lastTapRef.current = { idx: -1, time: 0 };
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    beginTransaction();

    if (closest !== -1) {
      dragIdxRef.current = closest;
      setActiveIdx(closest);
    } else if (points.length < 7) {
      // Insert a new control point sorted by X
      const next = [...points, { x: Math.max(0.03, Math.min(0.97, p.x)), y: p.y }].sort(
        (a, b) => a.x - b.x
      );
      const insertedIdx = next.findIndex((pt) => pt.y === p.y && Math.abs(pt.x - p.x) < 0.04);
      dragIdxRef.current = insertedIdx >= 0 ? insertedIdx : 1;
      setActiveIdx(dragIdxRef.current);
      setCurvePoints(channel, next, false);
      platform.haptic('selection');
    }
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const idx = dragIdxRef.current;
    if (idx === null) return;
    e.preventDefault();
    const p = svgPointFromEvent(e);
    const next = points.map((pt) => ({ ...pt }));
    if (idx === 0) {
      next[0] = { x: 0, y: p.y };
    } else if (idx === next.length - 1) {
      next[next.length - 1] = { x: 1, y: p.y };
    } else {
      const lo = next[idx - 1].x + 0.03;
      const hi = next[idx + 1].x - 0.03;
      next[idx] = { x: Math.max(lo, Math.min(hi, p.x)), y: p.y };
    }
    setCurvePoints(channel, next, false);
  };

  const handleSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragIdxRef.current === null) return;
    dragIdxRef.current = null;
    setActiveIdx(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    commitTransaction();
  };

  const activeHsl = color.hsl[hslColor];

  return (
    <BottomSheet
      open={open}
      title="专业调色"
      headerRight={
        <button
          type="button"
          data-testid="pro-reset-btn"
          onClick={resetProAdjust}
          className="min-h-[44px] px-2 text-[14px] text-[#FF8A65] font-medium active:opacity-75"
        >
          重置
        </button>
      }
      onClose={() => closeSheet('pro')}
      testId="pro-adjust-sheet"
    >
      <div className="space-y-4 pb-2">
        <SegmentedControl
          value={section}
          onChange={setSection}
          options={[
            { value: 'curve', label: '曲线' },
            { value: 'hsl', label: 'HSL 色彩' },
          ]}
          className="w-full"
          testId="pro-mode-switch"
        />

        {section === 'curve' ? (
          <div data-testid="pro-curve-panel" className="space-y-3">
            {/* Channel selector */}
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {CHANNEL_META.map((ch) => {
                  const selected = ch.id === channel;
                  const edited = !isIdentityCurve(color.curve[ch.id]);
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      data-testid={`curve-channel-${ch.id}`}
                      onClick={() => {
                        platform.haptic('selection');
                        setChannel(ch.id);
                      }}
                      className={`min-h-[38px] px-3.5 rounded-full text-[12px] font-medium flex items-center gap-1.5 border transition-colors ${
                        selected
                          ? 'bg-white/12 border-[#FF8A65] text-white'
                          : 'bg-[#121418] border-white/8 text-[#9CA2B0]'
                      }`}
                    >
                      <span
                        className="w-2.5 h-2.5 rounded-full"
                        style={{ backgroundColor: ch.stroke }}
                      />
                      <span>{ch.label}</span>
                      {edited && <span className="w-1.5 h-1.5 rounded-full bg-[#FF8A65]" />}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => {
                  platform.haptic('light');
                  setCurvePoints(channel, createDefaultCurve(), true);
                }}
                className="min-h-[38px] px-2.5 text-[12px] text-[#8E94A3] active:text-white"
              >
                还原通道
              </button>
            </div>

            {/* Touch-friendly SVG curve canvas */}
            <div className="flex flex-col items-center gap-2">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${SVG_SIZE} ${SVG_SIZE}`}
                data-testid="curve-svg"
                onPointerDown={handleSvgPointerDown}
                onPointerMove={handleSvgPointerMove}
                onPointerUp={handleSvgPointerUp}
                onPointerCancel={handleSvgPointerUp}
                className="w-full max-w-[260px] aspect-square rounded-2xl bg-[#111317] border border-white/10 touch-none select-none"
              >
                {/* 4x4 grid */}
                {[0.25, 0.5, 0.75].map((t) => {
                  const pos = PAD + t * INNER;
                  return (
                    <g key={t} stroke="rgba(255,255,255,0.08)" strokeWidth="1">
                      <line x1={pos} y1={PAD} x2={pos} y2={SVG_SIZE - PAD} />
                      <line x1={PAD} y1={pos} x2={SVG_SIZE - PAD} y2={pos} />
                    </g>
                  );
                })}
                {/* Identity diagonal */}
                <line
                  x1={PAD}
                  y1={SVG_SIZE - PAD}
                  x2={SVG_SIZE - PAD}
                  y2={PAD}
                  stroke="rgba(255,255,255,0.16)"
                  strokeDasharray="4 4"
                  strokeWidth="1"
                />
                {/* Spline path */}
                <path
                  d={splinePath}
                  fill="none"
                  stroke={channelStroke}
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
                {/* Control points */}
                {points.map((pt, idx) => {
                  const s = toSvg(pt);
                  const isAct = activeIdx === idx;
                  return (
                    <g key={idx}>
                      <circle
                        cx={s.x}
                        cy={s.y}
                        r={isAct ? 10 : 7}
                        fill="#0E0F12"
                        stroke={isAct ? '#FF8A65' : channelStroke}
                        strokeWidth={isAct ? 2.5 : 2}
                      />
                    </g>
                  );
                })}
              </svg>
              <p className="text-[12px] text-[#7E8594]">
                点击曲线添加锚点 · 拖动调节影调 · 双击中间锚点删除
              </p>
            </div>
          </div>
        ) : (
          <div data-testid="pro-hsl-panel" className="space-y-4">
            {/* 8 color dots */}
            <div className="flex items-center justify-between px-1">
              {HSL_COLORS.map((c) => {
                const sw = HSL_SWATCHES[c];
                const selected = c === hslColor;
                const chVal = color.hsl[c];
                const edited = chVal.h !== 0 || chVal.s !== 0 || chVal.l !== 0;
                return (
                  <button
                    key={c}
                    type="button"
                    aria-label={sw.label}
                    data-testid={`hsl-dot-${c}`}
                    onClick={() => {
                      platform.haptic('selection');
                      setHslColor(c);
                    }}
                    className="min-w-[36px] min-h-[44px] flex flex-col items-center justify-center gap-1"
                  >
                    <span
                      className={`w-[26px] h-[26px] rounded-full transition-transform ${
                        selected ? 'scale-110 ring-2 ring-white ring-offset-2 ring-offset-[#1A1C20]' : ''
                      }`}
                      style={{ backgroundColor: sw.hex }}
                    />
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        edited ? 'bg-[#FF8A65]' : 'bg-transparent'
                      }`}
                    />
                  </button>
                );
              })}
            </div>

            <div className="space-y-2 pt-1">
              <BipolarSlider
                label="色相"
                value={activeHsl.h}
                min={-100}
                max={100}
                onChangeStart={beginTransaction}
                onChange={(v) => setHslValue(hslColor, 'h', v)}
                onChangeEnd={commitTransaction}
                testId="hsl-slider-h"
              />
              <BipolarSlider
                label="饱和度"
                value={activeHsl.s}
                min={-100}
                max={100}
                onChangeStart={beginTransaction}
                onChange={(v) => setHslValue(hslColor, 's', v)}
                onChangeEnd={commitTransaction}
                testId="hsl-slider-s"
              />
              <BipolarSlider
                label="明度"
                value={activeHsl.l}
                min={-100}
                max={100}
                onChangeStart={beginTransaction}
                onChange={(v) => setHslValue(hslColor, 'l', v)}
                onChangeEnd={commitTransaction}
                testId="hsl-slider-l"
              />
            </div>
          </div>
        )}
      </div>
    </BottomSheet>
  );
};
