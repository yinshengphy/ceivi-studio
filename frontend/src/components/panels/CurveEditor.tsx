import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { ColorSettings, CurveChannel, CurvePoint } from '../../types/recipe';
import { createDefaultCurve } from '../../types/recipe';

export interface CurveEditorProps {
  curve: ColorSettings['curve'];
  onChange: (channel: CurveChannel, points: CurvePoint[]) => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
}

const SVG_W = 240;
const SVG_H = 180;
const PAD = 8;
const PLOT_W = SVG_W - PAD * 2;
const PLOT_H = SVG_H - PAD * 2;
const MIN_X_GAP = 0.025;
const MAX_POINTS = 12;

const CHANNELS: Array<{
  id: CurveChannel;
  label: string;
  stroke: string;
  fill: string;
  dot: string;
}> = [
  {
    id: 'rgb',
    label: 'RGB',
    stroke: '#ECEEF2',
    fill: 'rgba(236, 238, 242, 0.12)',
    dot: '#ECEEF2',
  },
  {
    id: 'r',
    label: '红',
    stroke: '#F87171',
    fill: 'rgba(248, 113, 113, 0.14)',
    dot: '#EF4444',
  },
  {
    id: 'g',
    label: '绿',
    stroke: '#4ADE80',
    fill: 'rgba(74, 222, 128, 0.14)',
    dot: '#22C55E',
  },
  {
    id: 'b',
    label: '蓝',
    stroke: '#60A5FA',
    fill: 'rgba(96, 165, 250, 0.14)',
    dot: '#3B82F6',
  },
];

const CURVE_QUICK_PRESETS: Array<{ label: string; points: CurvePoint[] }> = [
  {
    label: '线性',
    points: [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ],
  },
  {
    label: '柔和 S',
    points: [
      { x: 0, y: 0 },
      { x: 0.25, y: 0.21 },
      { x: 0.5, y: 0.5 },
      { x: 0.75, y: 0.79 },
      { x: 1, y: 1 },
    ],
  },
  {
    label: '哑光胶片',
    points: [
      { x: 0, y: 0.07 },
      { x: 0.22, y: 0.2 },
      { x: 0.72, y: 0.76 },
      { x: 1, y: 0.96 },
    ],
  },
];

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function isCurveModified(points: CurvePoint[]): boolean {
  if (points.length !== 2) return true;
  return (
    Math.abs(points[0].x) > 0.005 ||
    Math.abs(points[0].y) > 0.005 ||
    Math.abs(points[1].x - 1) > 0.005 ||
    Math.abs(points[1].y - 1) > 0.005
  );
}

/**
 * Fritsch-Carlson monotone cubic Hermite spline evaluator.
 * Matches standard darkroom tone-curve smoothness with zero overshoot.
 */
export function evaluateMonotoneSpline(
  rawPoints: CurvePoint[],
  samples = 96
): Array<{ x: number; y: number }> {
  const pts = [...rawPoints]
    .sort((a, b) => a.x - b.x)
    .map((p) => ({ x: clamp(p.x, 0, 1), y: clamp(p.y, 0, 1) }));

  if (pts.length === 0) {
    return [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
    ];
  }
  if (pts.length === 1) {
    return [
      { x: 0, y: pts[0].y },
      { x: 1, y: pts[0].y },
    ];
  }

  const n = pts.length;
  const dx: number[] = [];
  const dy: number[] = [];
  const d: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const h = Math.max(1e-5, pts[i + 1].x - pts[i].x);
    dx.push(h);
    dy.push(pts[i + 1].y - pts[i].y);
    d.push((pts[i + 1].y - pts[i].y) / h);
  }

  const m: number[] = new Array(n).fill(0);
  m[0] = d[0];
  m[n - 1] = d[n - 2];

  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * dx[i] + dx[i - 1];
      const w2 = dx[i] + 2 * dx[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }

  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(d[i]) < 1e-6) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const a = m[i] / d[i];
      const b = m[i + 1] / d[i];
      const norm = Math.hypot(a, b);
      if (norm > 3) {
        const tau = 3 / norm;
        m[i] = tau * a * d[i];
        m[i + 1] = tau * b * d[i];
      }
    }
  }

  const out: Array<{ x: number; y: number }> = [];
  for (let s = 0; s <= samples; s++) {
    const x = s / samples;
    if (x <= pts[0].x) {
      out.push({ x, y: pts[0].y });
      continue;
    }
    if (x >= pts[n - 1].x) {
      out.push({ x, y: pts[n - 1].y });
      continue;
    }

    let seg = 0;
    while (seg < n - 2 && x > pts[seg + 1].x) {
      seg++;
    }
    const h = dx[seg];
    const t = (x - pts[seg].x) / h;
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;

    const y = clamp(
      h00 * pts[seg].y + h10 * h * m[seg] + h01 * pts[seg + 1].y + h11 * h * m[seg + 1],
      0,
      1
    );
    out.push({ x, y });
  }
  return out;
}

function toSvgX(nx: number): number {
  return PAD + clamp(nx, 0, 1) * PLOT_W;
}

function toSvgY(ny: number): number {
  return PAD + (1 - clamp(ny, 0, 1)) * PLOT_H;
}

function buildPaths(points: CurvePoint[]): { linePath: string; areaPath: string } {
  const samples = evaluateMonotoneSpline(points, 96);
  const coords = samples.map((p) => `${toSvgX(p.x).toFixed(2)},${toSvgY(p.y).toFixed(2)}`);
  const linePath = `M ${coords.join(' L ')}`;
  const bottomY = (PAD + PLOT_H).toFixed(2);
  const startX = toSvgX(0).toFixed(2);
  const endX = toSvgX(1).toFixed(2);
  const areaPath = `${linePath} L ${endX},${bottomY} L ${startX},${bottomY} Z`;
  return { linePath, areaPath };
}

export const CurveEditor: React.FC<CurveEditorProps> = ({
  curve,
  onChange,
  onDragStart,
  onDragEnd,
}) => {
  const [channel, setChannel] = useState<CurveChannel>('rgb');
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingIdxRef = useRef<number | null>(null);
  const latestPointsRef = useRef<CurvePoint[]>(curve[channel]);

  const points = useMemo(
    () => [...(curve[channel] || createDefaultCurve())].sort((a, b) => a.x - b.x),
    [curve, channel]
  );

  useEffect(() => {
    latestPointsRef.current = points;
  }, [points]);

  const activeChannelMeta = CHANNELS.find((c) => c.id === channel) ?? CHANNELS[0];

  const { linePath, areaPath } = useMemo(() => buildPaths(points), [points]);

  const ghostPaths = useMemo(() => {
    return CHANNELS.filter((c) => c.id !== channel)
      .filter((c) => isCurveModified(curve[c.id] || []))
      .map((c) => ({
        id: c.id,
        stroke: c.stroke,
        linePath: buildPaths(curve[c.id]).linePath,
      }));
  }, [curve, channel]);

  const clientToNormalized = useCallback((clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return { x: 0.5, y: 0.5 };
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / Math.max(1, rect.width)) * SVG_W;
    const sy = ((clientY - rect.top) / Math.max(1, rect.height)) * SVG_H;
    const nx = clamp((sx - PAD) / PLOT_W, 0, 1);
    const ny = clamp(1 - (sy - PAD) / PLOT_H, 0, 1);
    return {
      x: Number(nx.toFixed(4)),
      y: Number(ny.toFixed(4)),
    };
  }, []);

  const finishDrag = useCallback(() => {
    if (draggingIdxRef.current === null) return;
    draggingIdxRef.current = null;
    setActiveIndex(null);
    onDragEnd?.();
  }, [onDragEnd]);

  useEffect(() => {
    const handleMove = (e: PointerEvent) => {
      const idx = draggingIdxRef.current;
      if (idx === null) return;
      const cur = latestPointsRef.current;
      if (idx < 0 || idx >= cur.length) return;

      const pos = clientToNormalized(e.clientX, e.clientY);
      const minX = idx === 0 ? 0 : cur[idx - 1].x + MIN_X_GAP;
      const maxX = idx === cur.length - 1 ? 1 : cur[idx + 1].x - MIN_X_GAP;

      const next = cur.map((pt, i) =>
        i === idx
          ? {
              x: Number(clamp(pos.x, minX, maxX).toFixed(4)),
              y: Number(clamp(pos.y, 0, 1).toFixed(4)),
            }
          : pt
      );
      latestPointsRef.current = next;
      onChange(channel, next);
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
  }, [channel, clientToNormalized, finishDrag, onChange]);

  const handlePointPointerDown = (idx: number, e: React.PointerEvent) => {
    e.stopPropagation();
    e.preventDefault();
    draggingIdxRef.current = idx;
    setActiveIndex(idx);
    onDragStart?.();
  };

  const handlePointDoubleClick = (idx: number, e: React.MouseEvent) => {
    e.stopPropagation();
    e.preventDefault();
    const cur = latestPointsRef.current;
    onDragStart?.();
    if (idx === 0) {
      const next = cur.map((p, i) => (i === 0 ? { x: 0, y: 0 } : p));
      onChange(channel, next);
    } else if (idx === cur.length - 1) {
      const next = cur.map((p, i) => (i === cur.length - 1 ? { x: 1, y: 1 } : p));
      onChange(channel, next);
    } else if (cur.length > 2) {
      const next = cur.filter((_, i) => i !== idx);
      onChange(channel, next);
    }
    onDragEnd?.();
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const pos = clientToNormalized(e.clientX, e.clientY);
    const cur = latestPointsRef.current;

    // If clicking close to an existing control point, grab it instead of adding
    let nearestIdx = -1;
    let nearestDist = Infinity;
    cur.forEach((pt, i) => {
      const dist = Math.hypot(
        (pt.x - pos.x) * PLOT_W,
        (pt.y - pos.y) * PLOT_H
      );
      if (dist < nearestDist) {
        nearestDist = dist;
        nearestIdx = i;
      }
    });

    if (nearestIdx !== -1 && nearestDist <= 14) {
      draggingIdxRef.current = nearestIdx;
      setActiveIndex(nearestIdx);
      onDragStart?.();
      return;
    }

    if (cur.length >= MAX_POINTS) return;

    // Ensure enough horizontal separation
    const tooClose = cur.some((pt) => Math.abs(pt.x - pos.x) < MIN_X_GAP);
    if (tooClose) return;

    const next = [...cur, { x: pos.x, y: pos.y }].sort((a, b) => a.x - b.x);
    const insertedIdx = next.findIndex(
      (pt) => Math.abs(pt.x - pos.x) < 1e-4 && Math.abs(pt.y - pos.y) < 1e-4
    );

    latestPointsRef.current = next;
    draggingIdxRef.current = insertedIdx;
    setActiveIndex(insertedIdx);
    onDragStart?.();
    onChange(channel, next);
  };

  const handleResetChannel = () => {
    onDragStart?.();
    onChange(channel, createDefaultCurve());
    onDragEnd?.();
  };

  const handleApplyQuickCurve = (presetPts: CurvePoint[]) => {
    onDragStart?.();
    onChange(
      channel,
      presetPts.map((p) => ({ x: p.x, y: p.y }))
    );
    onDragEnd?.();
  };

  const focusPoint =
    activeIndex !== null
      ? points[activeIndex]
      : hoveredIndex !== null
        ? points[hoveredIndex]
        : null;

  const channelDirty = isCurveModified(points);

  return (
    <div className="flex flex-col gap-2" data-testid="curve-editor">
      {/* Channel tabs & channel reset */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1 bg-[#131519] p-[2px] rounded-md border border-white/[0.07] flex-1">
          {CHANNELS.map((ch) => {
            const active = ch.id === channel;
            const modified = isCurveModified(curve[ch.id] || []);
            return (
              <button
                key={ch.id}
                type="button"
                data-testid={`curve-channel-${ch.id}`}
                onClick={() => setChannel(ch.id)}
                className={`relative flex-1 h-[22px] rounded-[4px] flex items-center justify-center gap-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#282C35] text-[#ECEEF2] shadow-[0_1px_2px_rgba(0,0,0,0.4)]'
                    : 'text-[#8D94A2] hover:text-[#D1D6E0]'
                }`}
              >
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{
                    backgroundColor: ch.dot,
                    opacity: active ? 1 : 0.65,
                  }}
                />
                <span>{ch.label}</span>
                {modified && (
                  <span className="w-1 h-1 rounded-full bg-[#F5A623] shrink-0" />
                )}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={handleResetChannel}
          disabled={!channelDirty}
          title="重置当前通道曲线"
          data-testid="curve-reset-channel"
          className={`h-[26px] px-2 rounded-md border text-[10.5px] flex items-center gap-1 transition-colors cursor-pointer ${
            channelDirty
              ? 'bg-[#22252B] border-white/10 text-[#D1D6E0] hover:text-[#F5A623] hover:border-[#F5A623]/40'
              : 'bg-[#191B1F] border-white/[0.05] text-[#555C69] cursor-default'
          }`}
        >
          <RotateCcw className="w-3 h-3" />
          <span>重置</span>
        </button>
      </div>

      {/* Interactive 240x180 Tone Curve Canvas */}
      <div className="relative rounded-lg bg-[#121418] border border-white/[0.08] overflow-hidden shadow-inner">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="w-full h-[180px] block touch-none cursor-crosshair select-none"
          onPointerDown={handleCanvasPointerDown}
          data-testid="curve-svg"
        >
          {/* Plot background */}
          <rect
            x={PAD}
            y={PAD}
            width={PLOT_W}
            height={PLOT_H}
            fill="#15181E"
            rx={3}
          />

          {/* 4x4 darkroom grid */}
          {[0.25, 0.5, 0.75].map((t) => (
            <React.Fragment key={t}>
              <line
                x1={toSvgX(t)}
                y1={PAD}
                x2={toSvgX(t)}
                y2={PAD + PLOT_H}
                stroke={t === 0.5 ? 'rgba(255,255,255,0.11)' : 'rgba(255,255,255,0.055)'}
                strokeWidth={1}
              />
              <line
                x1={PAD}
                y1={toSvgY(t)}
                x2={PAD + PLOT_W}
                y2={toSvgY(t)}
                stroke={t === 0.5 ? 'rgba(255,255,255,0.11)' : 'rgba(255,255,255,0.055)'}
                strokeWidth={1}
              />
            </React.Fragment>
          ))}

          {/* Diagonal identity reference line */}
          <line
            x1={toSvgX(0)}
            y1={toSvgY(0)}
            x2={toSvgX(1)}
            y2={toSvgY(1)}
            stroke="rgba(255,255,255,0.15)"
            strokeWidth={1}
            strokeDasharray="3 3"
          />

          {/* Ghost curves of other modified channels */}
          {ghostPaths.map((g) => (
            <path
              key={g.id}
              d={g.linePath}
              fill="none"
              stroke={g.stroke}
              strokeWidth={1.1}
              strokeOpacity={0.28}
            />
          ))}

          {/* Active channel fill & spline stroke */}
          <path d={areaPath} fill={activeChannelMeta.fill} />
          <path
            d={linePath}
            fill="none"
            stroke={activeChannelMeta.stroke}
            strokeWidth={2}
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Control points */}
          {points.map((pt, idx) => {
            const cx = toSvgX(pt.x);
            const cy = toSvgY(pt.y);
            const isActive = activeIndex === idx;
            const isHovered = hoveredIndex === idx;
            return (
              <g key={idx}>
                {/* Larger invisible hit area */}
                <circle
                  cx={cx}
                  cy={cy}
                  r={10}
                  fill="transparent"
                  className="cursor-grab active:cursor-grabbing"
                  onPointerDown={(e) => handlePointPointerDown(idx, e)}
                  onDoubleClick={(e) => handlePointDoubleClick(idx, e)}
                  onPointerEnter={() => setHoveredIndex(idx)}
                  onPointerLeave={() => setHoveredIndex((prev) => (prev === idx ? null : prev))}
                />
                {/* Outer glow on active */}
                {(isActive || isHovered) && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={7.5}
                    fill="rgba(245, 166, 35, 0.25)"
                    pointerEvents="none"
                  />
                )}
                {/* Visible node */}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isActive ? 4.8 : 4}
                  fill={isActive ? '#F5A623' : '#181A1F'}
                  stroke={isActive ? '#FFFFFF' : activeChannelMeta.stroke}
                  strokeWidth={1.8}
                  pointerEvents="none"
                />
              </g>
            );
          })}
        </svg>

        {/* Bottom-left coordinate readout */}
        <div className="pointer-events-none absolute bottom-1.5 left-2 right-2 flex items-center justify-between text-[10px] text-[#7A8291] tabular-nums">
          <span>
            {focusPoint
              ? `输入 ${Math.round(focusPoint.x * 255)} · 输出 ${Math.round(focusPoint.y * 255)}`
              : '点击加点 · 双击节点删除'}
          </span>
          <span>{points.length} 点</span>
        </div>
      </div>

      {/* Quick curve presets */}
      <div className="flex items-center gap-1">
        {CURVE_QUICK_PRESETS.map((qp) => (
          <button
            key={qp.label}
            type="button"
            onClick={() => handleApplyQuickCurve(qp.points)}
            className="flex-1 h-[22px] rounded bg-[#202329] hover:bg-[#2A2E37] border border-white/[0.06] text-[10.5px] text-[#9BA1AE] hover:text-[#ECEEF2] transition-colors cursor-pointer"
          >
            {qp.label}
          </button>
        ))}
      </div>
    </div>
  );
};

export default CurveEditor;
