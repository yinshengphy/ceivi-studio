import React, { useEffect } from 'react';
import { Loader2, RotateCcw, ScanSearch, ShieldCheck, Sparkles, Trash2 } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import { SegmentedControl, Slider } from '../../ui';

export interface EraseTabProps {
  onTriggerInpaint: () => Promise<void>;
}

export const EraseTab: React.FC<EraseTabProps> = ({ onTriggerInpaint }) => {
  const activePhotoId = useEditorStore((s) => s.activePhoto?.id ?? null);
  const eraseMode = useEditorStore((s) => s.eraseMode);
  const eraseBrushSize = useEditorStore((s) => s.eraseBrushSize);
  const eraseHasStrokes = useEditorStore((s) => s.eraseHasStrokes);
  const eraseCandidates = useEditorStore((s) => s.eraseCandidates);
  const eraseSelectedIds = useEditorStore((s) => s.eraseSelectedIds);
  const eraseDetecting = useEditorStore((s) => s.eraseDetecting);
  const proClutterSeg = useEditorStore((s) => Boolean(s.serverFeatures.proClutterSeg));
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const hasInpaintResult = useEditorStore((s) => Boolean(s.history.present.manual.inpaintResultUrl));
  const setEraseMode = useEditorStore((s) => s.setEraseMode);
  const setEraseBrushSize = useEditorStore((s) => s.setEraseBrushSize);
  const requestClearEraseStrokes = useEditorStore((s) => s.requestClearEraseStrokes);
  const clearInpaintResult = useEditorStore((s) => s.clearInpaintResult);
  const detectEraseClutter = useEditorStore((s) => s.detectEraseClutter);
  const toggleEraseCandidate = useEditorStore((s) => s.toggleEraseCandidate);

  // Automatically identify passersby & clutter via Ceivi-ClutterSeg M upon entering Erase tab
  useEffect(() => {
    if (!activePhotoId || !proClutterSeg) return;
    void detectEraseClutter(false);
  }, [activePhotoId, proClutterSeg, detectEraseClutter]);

  const busy = aiTaskLoading === 'inpaint';
  const hasAnySelection = eraseHasStrokes || eraseSelectedIds.length > 0;
  const removableCandidates = eraseCandidates.filter((c) => c.recommendedRemove);
  const protectedCandidates = eraseCandidates.filter((c) => c.protected);

  return (
    <div data-testid="erase-tab" className="w-full pt-1 pb-2.5 flex flex-col gap-2.5 px-4">
      {/* Auto-detected passersby & clutter candidate strip (Ceivi-ClutterSeg M) */}
      {(eraseDetecting || eraseCandidates.length > 0) && (
        <div
          data-testid="erase-clutter-bar"
          className="flex items-center gap-1.5 overflow-x-auto no-scrollbar py-0.5"
        >
          {eraseDetecting ? (
            <span className="inline-flex items-center gap-1.5 text-[11px] text-[#9CA2B0] px-2.5 py-1 rounded-full bg-white/[0.06]">
              <Loader2 className="w-3 h-3 animate-spin text-[#FF8A65]" />
              <span>AI 识别路人与杂物中…</span>
            </span>
          ) : (
            <>
              <button
                type="button"
                data-testid="erase-rescan-btn"
                onClick={() => void detectEraseClutter(true)}
                className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] bg-white/[0.07] text-[#C5CBD8] active:bg-white/[0.14]"
                title="重新识别路人/杂物"
              >
                <ScanSearch className="w-3 h-3 text-[#FF8A65]" />
                <span>
                  {removableCandidates.length > 0
                    ? `识别到 ${removableCandidates.length} 处杂物`
                    : '未检出明显杂物'}
                </span>
              </button>

              {removableCandidates.map((cand) => {
                const selected = eraseSelectedIds.includes(cand.id);
                return (
                  <button
                    key={cand.id}
                    type="button"
                    data-testid={`erase-cand-${cand.id}`}
                    onClick={() => toggleEraseCandidate(cand.id)}
                    className={`shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] border transition-colors ${
                      selected
                        ? 'bg-[#FF8A65]/22 border-[#FF8A65] text-[#FFD3C4] font-medium'
                        : 'bg-white/[0.04] border-white/[0.12] text-[#9CA2B0]'
                    }`}
                  >
                    <span>{cand.zhLabel}</span>
                    <span className="opacity-70">{Math.round(cand.confidence * 100)}%</span>
                  </button>
                );
              })}

              {protectedCandidates.slice(0, 3).map((cand) => {
                const selected = eraseSelectedIds.includes(cand.id);
                return (
                  <button
                    key={cand.id}
                    type="button"
                    data-testid={`erase-cand-${cand.id}`}
                    onClick={() => toggleEraseCandidate(cand.id)}
                    className={`shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-full text-[11px] border transition-colors ${
                      selected
                        ? 'bg-[#FF8A65]/22 border-[#FF8A65] text-[#FFD3C4]'
                        : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300/85'
                    }`}
                    title="已自动保护，点击可手动选中消除"
                  >
                    <ShieldCheck className="w-3 h-3 shrink-0" />
                    <span>{cand.zhLabel}</span>
                  </button>
                );
              })}
            </>
          )}
        </div>
      )}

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

      {/* Mode segmented toggle + Coral one-tap erase CTA */}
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
          disabled={!hasAnySelection || busy}
          data-testid="erase-inpaint-btn"
          onClick={() => void onTriggerInpaint()}
          className="shrink-0 min-h-[46px] px-5 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center gap-1.5 shadow-[0_4px_14px_rgba(255,138,101,0.28)] active:scale-[0.98] transition-all disabled:opacity-45"
        >
          {busy ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Sparkles className="w-4 h-4" />
          )}
          <span>
            {busy
              ? '消除中…'
              : eraseSelectedIds.length > 0 && !eraseHasStrokes
                ? `一键消除 (${eraseSelectedIds.length})`
                : '一键消除'}
          </span>
        </button>
      </div>

      {/* Stable-height utility row so canvas never shifts when first stroke is painted */}
      <div className="h-[32px] flex items-center justify-center gap-5">
        {hasAnySelection ? (
          <button
            type="button"
            data-testid="erase-clear-strokes-btn"
            onClick={requestClearEraseStrokes}
            className="min-h-[32px] text-[12px] text-[#9CA2B0] flex items-center gap-1 active:text-white"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>清除选区</span>
          </button>
        ) : !hasInpaintResult ? (
          <span className="text-[12px] text-[#6C7280]">点击识别到的路人/杂物，或手动涂抹需要消除的区域</span>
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
