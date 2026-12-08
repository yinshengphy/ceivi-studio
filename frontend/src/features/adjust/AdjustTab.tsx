import React, { useMemo, useState } from 'react';
import {
  Activity,
  Aperture,
  CircleDashed,
  Contrast,
  Droplets,
  Flame,
  Loader2,
  Moon,
  Palette,
  Sparkles,
  Sun,
  SunMedium,
  Thermometer,
  Triangle,
} from 'lucide-react';
import { isIdentityCurve } from '../../engine/curveMath';
import { useEditorStore } from '../../store/useEditorStore';
import { HSL_COLORS, type ColorSettings } from '../../types/recipe';
import { BipolarSlider, Slider, ToolChipRow, type ToolChipItem } from '../../ui';

type AdjustKey =
  | 'exposure'
  | 'contrast'
  | 'highlights'
  | 'shadows'
  | 'temp'
  | 'tint'
  | 'saturation'
  | 'vibrance'
  | 'clarity'
  | 'sharpen'
  | 'vignette'
  | 'grain';

interface AdjustToolDef {
  id: AdjustKey;
  label: string;
  min: number;
  max: number;
  step: number;
  bipolar: boolean;
  icon: React.ReactNode;
}

const ADJUST_TOOLS: AdjustToolDef[] = [
  { id: 'exposure', label: '曝光', min: -3, max: 3, step: 0.05, bipolar: true, icon: <Sun className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'contrast', label: '对比度', min: -100, max: 100, step: 1, bipolar: true, icon: <Contrast className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'highlights', label: '高光', min: -100, max: 100, step: 1, bipolar: true, icon: <SunMedium className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'shadows', label: '阴影', min: -100, max: 100, step: 1, bipolar: true, icon: <Moon className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'temp', label: '色温', min: -100, max: 100, step: 1, bipolar: true, icon: <Thermometer className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'tint', label: '色调', min: -100, max: 100, step: 1, bipolar: true, icon: <Droplets className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'saturation', label: '饱和度', min: -100, max: 100, step: 1, bipolar: true, icon: <Palette className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'vibrance', label: '自然饱和度', min: -100, max: 100, step: 1, bipolar: true, icon: <Flame className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'clarity', label: '清晰度', min: -100, max: 100, step: 1, bipolar: true, icon: <Triangle className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'sharpen', label: '锐化', min: 0, max: 100, step: 1, bipolar: false, icon: <Aperture className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'vignette', label: '暗角', min: -100, max: 100, step: 1, bipolar: true, icon: <CircleDashed className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'grain', label: '颗粒', min: 0, max: 100, step: 1, bipolar: false, icon: <Sparkles className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
];

export const AdjustTab: React.FC = () => {
  const color = useEditorStore((s) => s.history.present.color);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const setColorField = useEditorStore((s) => s.setColorField);
  const runAutoColor = useEditorStore((s) => s.runAutoColor);
  const openSheet = useEditorStore((s) => s.openSheet);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const [selectedId, setSelectedId] = useState<AdjustKey>('exposure');
  const activeTool = ADJUST_TOOLS.find((t) => t.id === selectedId) ?? ADJUST_TOOLS[0];
  const value = Number(color[activeTool.id] ?? 0);

  const proEdited = useMemo(() => {
    const curveEdited =
      !isIdentityCurve(color.curve.rgb) ||
      !isIdentityCurve(color.curve.r) ||
      !isIdentityCurve(color.curve.g) ||
      !isIdentityCurve(color.curve.b);
    const hslEdited = HSL_COLORS.some((c) => {
      const v = color.hsl[c];
      return v.h !== 0 || v.s !== 0 || v.l !== 0;
    });
    return curveEdited || hslEdited;
  }, [color.curve, color.hsl]);

  const chipItems: ToolChipItem[] = [
    ...ADJUST_TOOLS.map((t) => ({
      id: t.id,
      label: t.label,
      icon: t.icon,
      activeDot: Math.abs(Number(color[t.id] ?? 0)) > 1e-4,
    })),
    {
      id: 'pro',
      label: '专业',
      icon: <Activity className="w-[20px] h-[20px]" strokeWidth={1.75} />,
      activeDot: proEdited,
    },
  ];

  const handleSelectChip = (id: string) => {
    if (id === 'pro') {
      openSheet('pro');
      return;
    }
    setSelectedId(id as AdjustKey);
  };

  const handleChange = (v: number) => {
    setColorField(activeTool.id as keyof ColorSettings, v, false);
  };

  const formatVal = (v: number) => {
    if (activeTool.id === 'exposure') {
      return v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2);
    }
    if (activeTool.bipolar) {
      const r = Math.round(v);
      return r > 0 ? `+${r}` : String(r);
    }
    return String(Math.round(v));
  };

  const autoLoading = aiTaskLoading === 'autoColor';

  return (
    <div data-testid="adjust-tab" className="w-full pt-1 pb-2 flex flex-col gap-1.5">
      {/* Slider */}
      <div className="px-4">
        {activeTool.bipolar ? (
          <BipolarSlider
            label={activeTool.label}
            value={value}
            min={activeTool.min}
            max={activeTool.max}
            step={activeTool.step}
            formatValue={formatVal}
            onChangeStart={beginTransaction}
            onChange={handleChange}
            onChangeEnd={commitTransaction}
            testId="adjust-slider"
          />
        ) : (
          <Slider
            label={activeTool.label}
            value={value}
            min={activeTool.min}
            max={activeTool.max}
            step={activeTool.step}
            defaultValue={0}
            formatValue={formatVal}
            onChangeStart={beginTransaction}
            onChange={handleChange}
            onChangeEnd={commitTransaction}
            testId="adjust-slider"
          />
        )}
      </div>

      {/* AI One-Tap Auto-color pill */}
      <div className="flex justify-center px-4">
        <button
          type="button"
          disabled={autoLoading}
          data-testid="auto-color-btn"
          onClick={() => void runAutoColor()}
          className="inline-flex items-center gap-1.5 min-h-[38px] px-4 rounded-full bg-[#1C1E24] border border-white/[0.08] text-[#FF8A65] text-[14px] font-medium active:bg-white/10 disabled:opacity-55"
        >
          {autoLoading ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Sparkles className="w-4 h-4" />
          )}
          <span>{autoLoading ? 'AI 调色分析中…' : 'AI 一键调色'}</span>
        </button>
      </div>

      {/* Tool chips */}
      <ToolChipRow
        items={chipItems}
        selectedId={selectedId}
        onSelect={handleSelectChip}
      />
    </div>
  );
};
