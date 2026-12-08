import React from 'react';
import { FlipHorizontal2, RotateCcw, RotateCw } from 'lucide-react';
import { ASPECT_OPTIONS, isFullCrop, normalizeQuarterTurns } from '../../lib/geometry';
import { useEditorStore } from '../../store/useEditorStore';
import { BipolarSlider } from '../../ui';

export const CropTab: React.FC = () => {
  const geometry = useEditorStore((s) => s.history.present.geometry);
  const setStraighten = useEditorStore((s) => s.setStraighten);
  const setAspectRatio = useEditorStore((s) => s.setAspectRatio);
  const rotate90 = useEditorStore((s) => s.rotate90);
  const flipHorizontal = useEditorStore((s) => s.flipHorizontal);
  const resetCrop = useEditorStore((s) => s.resetCrop);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const isEdited =
    !isFullCrop(geometry.crop) ||
    Math.abs(geometry.rotation) > 0.05 ||
    geometry.flipH ||
    geometry.flipV ||
    normalizeQuarterTurns(geometry.quarterTurns) !== 0;

  return (
    <div data-testid="crop-tab" className="w-full pt-1 pb-2 flex flex-col gap-2">
      {/* Straighten tick ruler */}
      <div className="px-4">
        <BipolarSlider
          label="拉直"
          value={geometry.rotation}
          min={-45}
          max={45}
          step={0.5}
          formatValue={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}°`}
          onChangeStart={beginTransaction}
          onChange={(v) => setStraighten(v, false)}
          onChangeEnd={commitTransaction}
          testId="crop-straighten-slider"
        />
      </div>

      {/* Rotate 90 / Flip H / Reset actions */}
      <div className="flex items-center justify-center gap-3 px-4">
        <button
          type="button"
          data-testid="crop-rotate90-btn"
          onClick={rotate90}
          className="min-h-[42px] px-4 rounded-full bg-[#1C1E24] border border-white/[0.08] text-[#ECEEF2] text-[14px] flex items-center gap-1.5 active:bg-white/10"
        >
          <RotateCw className="w-4 h-4 text-[#FF8A65]" />
          <span>旋转 90°</span>
        </button>

        <button
          type="button"
          data-testid="crop-fliph-btn"
          onClick={flipHorizontal}
          className={`min-h-[42px] px-4 rounded-full border text-[14px] flex items-center gap-1.5 active:bg-white/10 ${
            geometry.flipH
              ? 'bg-[#FF8A65]/15 border-[#FF8A65] text-[#FF8A65]'
              : 'bg-[#1C1E24] border-white/[0.08] text-[#ECEEF2]'
          }`}
        >
          <FlipHorizontal2 className="w-4 h-4" />
          <span>水平翻转</span>
        </button>

        {isEdited && (
          <button
            type="button"
            data-testid="crop-reset-btn"
            onClick={resetCrop}
            className="min-h-[42px] px-3.5 rounded-full bg-[#1C1E24] border border-white/[0.08] text-[#A1A6B3] text-[14px] flex items-center gap-1 active:bg-white/10"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>重置</span>
          </button>
        )}
      </div>

      {/* Aspect ratio strip */}
      <div className="flex items-center gap-2 overflow-x-auto no-scrollbar px-4 py-0.5">
        {ASPECT_OPTIONS.map((opt) => {
          const active = (geometry.aspectRatio || 'free') === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              data-testid={`crop-aspect-${opt.id}`}
              onClick={() => setAspectRatio(opt.id)}
              className={`shrink-0 min-h-[38px] px-3.5 rounded-full text-[13px] font-medium border transition-colors ${
                active
                  ? 'bg-[#FF8A65] border-[#FF8A65] text-[#0E0F12] font-semibold'
                  : 'bg-[#1A1C20] border-white/[0.08] text-[#D2D6E0]'
              }`}
            >
              {opt.label}
            </button>
          );
        })}
      </div>
    </div>
  );
};
