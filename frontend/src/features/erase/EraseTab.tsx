import React from 'react';
import { Loader2, RotateCcw, Sparkles, Trash2 } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import { SegmentedControl, Slider } from '../../ui';

export interface EraseTabProps {
  onTriggerInpaint: () => Promise<void>;
}

export const EraseTab: React.FC<EraseTabProps> = ({ onTriggerInpaint }) => {
  const eraseMode = useEditorStore((s) => s.eraseMode);
  const eraseBrushSize = useEditorStore((s) => s.eraseBrushSize);
  const eraseHasStrokes = useEditorStore((s) => s.eraseHasStrokes);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const hasInpaintResult = useEditorStore((s) => Boolean(s.history.present.manual.inpaintResultUrl));
  const setEraseMode = useEditorStore((s) => s.setEraseMode);
  const setEraseBrushSize = useEditorStore((s) => s.setEraseBrushSize);
  const requestClearEraseStrokes = useEditorStore((s) => s.requestClearEraseStrokes);
  const clearInpaintResult = useEditorStore((s) => s.clearInpaintResult);

  const busy = aiTaskLoading === 'inpaint';

  return (
    <div data-testid="erase-tab" className="w-full pt-1 pb-2.5 flex flex-col gap-2.5 px-4">
      {/* Brush size slider */}
      <Slider
        label="画笔大小"
        value={eraseBrushSize}
        min={8}
        max={100}
        defaultValue={32}
        onChange={setEraseBrushSize}
        testId="erase-brush-slider"
      />

      {/* Mode segmented toggle + Coral one-tap erase CTA (matches erase.jpg) */}
      <div className="flex items-center gap-3">
        <SegmentedControl
          variant="outlined"
          value={eraseMode}
          onChange={setEraseMode}
          options={[
            { value: 'paint', label: '涂抹' },
            { value: 'eraser', label: '橡皮' },
          ]}
          className="flex-1"
          testId="erase-mode-switch"
        />

        <button
          type="button"
          disabled={!eraseHasStrokes || busy}
          data-testid="erase-inpaint-btn"
          onClick={() => void onTriggerInpaint()}
          className="shrink-0 min-h-[46px] px-5 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center gap-1.5 shadow-[0_4px_14px_rgba(255,138,101,0.28)] active:scale-[0.98] transition-all disabled:opacity-45"
        >
          {busy ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Sparkles className="w-4 h-4" />
          )}
          <span>{busy ? '消除中…' : '一键消除'}</span>
        </button>
      </div>

      {/* Stable-height utility row so canvas never shifts when first stroke is painted */}
      <div className="h-[32px] flex items-center justify-center gap-5">
        {eraseHasStrokes ? (
          <button
            type="button"
            data-testid="erase-clear-strokes-btn"
            onClick={requestClearEraseStrokes}
            className="min-h-[32px] text-[12px] text-[#9CA2B0] flex items-center gap-1 active:text-white"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>清除涂抹</span>
          </button>
        ) : !hasInpaintResult ? (
          <span className="text-[12px] text-[#6C7280]">在画面上涂抹需要消除的杂物或路人</span>
        ) : null}
        {hasInpaintResult && (
          <button
            type="button"
            data-testid="erase-clear-result-btn"
            onClick={clearInpaintResult}
            className="min-h-[32px] text-[12px] text-[#9CA2B0] flex items-center gap-1 active:text-white"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>清除消除结果</span>
          </button>
        )}
      </div>
    </div>
  );
};
