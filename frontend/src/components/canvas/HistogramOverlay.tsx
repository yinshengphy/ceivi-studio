import React, { useMemo, useState } from 'react';
import { BarChart3, ChevronDown, ChevronUp } from 'lucide-react';
import type { HistogramData } from '../../types/recipe';

export interface HistogramOverlayProps {
  histogram: HistogramData | null;
  className?: string;
}

function buildAreaPath(bins: number[], width: number, height: number, maxVal: number): string {
  if (!bins || bins.length === 0 || maxVal <= 0) return '';
  const step = 4; // 64 smooth samples across 256 bins
  const pts: string[] = [`M 0 ${height}`];
  for (let i = 0; i < bins.length; i += step) {
    let sum = 0;
    let count = 0;
    for (let j = i; j < Math.min(i + step, bins.length); j++) {
      sum += bins[j];
      count++;
    }
    const avg = sum / Math.max(count, 1);
    const x = ((i + step * 0.5) / 256) * width;
    const norm = Math.min(1, avg / maxVal);
    // Gentle sqrt lift so mid-level channels stay legible like Lightroom/Ceivi Studio
    const y = height - Math.pow(norm, 0.78) * (height - 4);
    pts.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  pts.push(`L ${width} ${height} Z`);
  return pts.join(' ');
}

export const HistogramOverlay: React.FC<HistogramOverlayProps> = ({
  histogram,
  className = '',
}) => {
  const [collapsed, setCollapsed] = useState(false);

  const svgPaths = useMemo(() => {
    if (!histogram || histogram.luma.length === 0) return null;
    const W = 200;
    const H = 64;
    // Use 98th percentile (excluding extreme 0/255 clip spikes) for balanced height
    const allVals: number[] = [];
    for (let i = 3; i < 253; i++) {
      allVals.push(histogram.r[i] ?? 0, histogram.g[i] ?? 0, histogram.b[i] ?? 0, histogram.luma[i] ?? 0);
    }
    allVals.sort((a, b) => a - b);
    const p98 = allVals[Math.floor(allVals.length * 0.985)] || 0;
    const maxPeak = Math.max(
      p98 * 1.15,
      ...histogram.luma.slice(2, 254),
      1e-5
    );

    return {
      r: buildAreaPath(histogram.r, W, H, maxPeak),
      g: buildAreaPath(histogram.g, W, H, maxPeak),
      b: buildAreaPath(histogram.b, W, H, maxPeak),
      luma: buildAreaPath(histogram.luma, W, H, maxPeak),
    };
  }, [histogram]);

  return (
    <div
      data-testid="histogram-overlay"
      className={`rounded-lg bg-[#14161A]/85 backdrop-blur-md border border-white/[0.09] shadow-[0_8px_24px_rgba(0,0,0,0.45)] overflow-hidden select-none transition-all ${
        collapsed ? 'w-[126px]' : 'w-[216px]'
      } ${className}`}
    >
      <div className="flex items-center justify-between px-2 py-1 border-b border-white/[0.06]">
        <div className="flex items-center gap-1.5">
          <BarChart3 className="w-3 h-3 text-[#F5A623]" />
          <span className="text-[10.5px] font-medium text-[#C9CED8]">RGB 直方图</span>
        </div>

        <div className="flex items-center gap-1.5">
          {!collapsed && histogram && (
            <div className="flex items-center gap-1" title="暗部欠曝 / 高光过曝警示">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  histogram.clippedShadows
                    ? 'bg-sky-400 shadow-[0_0_6px_rgba(56,189,248,0.85)]'
                    : 'bg-white/15'
                }`}
                title={histogram.clippedShadows ? '暗部存在死黑裁切' : '暗部正常'}
              />
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  histogram.clippedHighlights
                    ? 'bg-rose-400 shadow-[0_0_6px_rgba(251,113,133,0.85)]'
                    : 'bg-white/15'
                }`}
                title={histogram.clippedHighlights ? '高光存在过曝溢出' : '高光正常'}
              />
            </div>
          )}
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? '展开直方图' : '折叠直方图'}
            className="p-0.5 rounded text-[#7D8594] hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            {collapsed ? (
              <ChevronDown className="w-3 h-3" />
            ) : (
              <ChevronUp className="w-3 h-3" />
            )}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="px-2 py-1.5">
          <svg
            viewBox="0 0 200 64"
            className="w-full h-[64px] block rounded bg-[#0E1013] border border-white/[0.05]"
            preserveAspectRatio="none"
          >
            {/* Subtle vertical quartile guides */}
            <line x1="50" y1="0" x2="50" y2="64" stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
            <line x1="100" y1="0" x2="100" y2="64" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
            <line x1="150" y1="0" x2="150" y2="64" stroke="rgba(255,255,255,0.06)" strokeWidth="1" />

            {svgPaths ? (
              <g style={{ mixBlendMode: 'screen' }}>
                <path d={svgPaths.r} fill="rgba(239, 68, 68, 0.52)" stroke="rgba(248, 113, 113, 0.85)" strokeWidth="0.9" />
                <path d={svgPaths.g} fill="rgba(34, 197, 94, 0.48)" stroke="rgba(74, 222, 128, 0.85)" strokeWidth="0.9" />
                <path d={svgPaths.b} fill="rgba(59, 130, 246, 0.55)" stroke="rgba(96, 165, 250, 0.85)" strokeWidth="0.9" />
                <path d={svgPaths.luma} fill="rgba(236, 238, 242, 0.18)" stroke="rgba(236, 238, 242, 0.5)" strokeWidth="0.8" />
              </g>
            ) : (
              <text
                x="100"
                y="35"
                textAnchor="middle"
                fill="#5A6170"
                fontSize="10"
              >
                计算直方图中…
              </text>
            )}
          </svg>
          <div className="flex items-center justify-between text-[9.5px] text-[#68707E] mt-1 px-0.5 tabular-nums">
            <span>暗部</span>
            <span>中间调</span>
            <span>高光</span>
          </div>
        </div>
      )}
    </div>
  );
};

export default HistogramOverlay;
