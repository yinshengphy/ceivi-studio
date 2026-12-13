import React, { useMemo, useRef } from 'react';
import { Check, ChevronLeft, History, Redo2, Undo2 } from 'lucide-react';
import type { EditorTab, ToolsSubTab } from '../../app/backNav';
import { isIdentityCurve } from '../../engine/curveMath';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import {
  createDefaultColorSettings,
  HSL_COLORS,
  type PresetNumericColorKey,
} from '../../types/recipe';
import { TabBar } from '../../ui';
import { AdjustTab } from '../adjust/AdjustTab';
import { ProAdjustSheet } from '../adjust/ProAdjustSheet';
import { isBeautyActive } from '../beauty/beautyModel';
import { BeautyTab } from '../beauty/BeautyTab';
import type { EraseOverlayHandle } from '../erase/EraseStageOverlay';
import { ExportSheet } from '../export/ExportSheet';
import { PresetsTab } from '../presets/PresetsTab';
import { TOOL_LAUNCHERS, ToolsTab } from '../tools/ToolsTab';
import { CanvasStage } from './CanvasStage';
import { HistoryPanel } from './HistoryPanel';

const MANUAL_COLOR_KEYS: PresetNumericColorKey[] = [
  'exposure',
  'contrast',
  'highlights',
  'shadows',
  'whites',
  'blacks',
  'temp',
  'tint',
  'brightness',
  'dehaze',
  'saturation',
  'vibrance',
  'clarity',
  'sharpen',
  'vignette',
  'grain',
];

export const EditorScreen: React.FC = () => {
  const activeTab = useEditorStore((s) => s.activeTab);
  const toolsSubTab = useEditorStore((s) => s.toolsSubTab);
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const canUndo = useEditorStore((s) => s.history.past.length > 0);
  const canRedo = useEditorStore((s) => s.history.future.length > 0);
  const historyCount = useEditorStore((s) => s.history.past.length + 1 + s.history.future.length);
  const historyPanelOpen = useEditorStore((s) => s.historyPanelOpen);
  const historyCompareActive = useEditorStore((s) => s.historyCompareIndex !== null);
  const setActiveTab = useEditorStore((s) => s.setActiveTab);
  const setToolsSubTab = useEditorStore((s) => s.setToolsSubTab);
  const toggleHistoryPanel = useEditorStore((s) => s.toggleHistoryPanel);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const goHome = useEditorStore((s) => s.goHome);
  const openSheet = useEditorStore((s) => s.openSheet);
  const runInpaint = useEditorStore((s) => s.runInpaint);
  const addToast = useEditorStore((s) => s.addToast);

  const eraseOverlayRef = useRef<EraseOverlayHandle>(null);

  const { tabActiveDots, toolSubDots } = useMemo<{
    tabActiveDots: Partial<Record<EditorTab, boolean>>;
    toolSubDots: Partial<Record<ToolsSubTab, boolean>>;
  }>(() => {
    const def = createDefaultColorSettings();
    const hasColorEdits =
      MANUAL_COLOR_KEYS.some(
        (k) => Math.abs(Number(recipe.color[k] ?? 0) - Number(def[k] ?? 0)) > 0.01
      ) ||
      !isIdentityCurve(recipe.color.curve.rgb) ||
      !isIdentityCurve(recipe.color.curve.r) ||
      !isIdentityCurve(recipe.color.curve.g) ||
      !isIdentityCurve(recipe.color.curve.b) ||
      HSL_COLORS.some((c) => {
        const cur = recipe.color.hsl[c];
        return cur.h !== 0 || cur.s !== 0 || cur.l !== 0;
      }) ||
      Boolean(recipe.color.bw);

    const hasBgEdits =
      recipe.bodyBg.background.mode !== 'original' || recipe.bodyBg.background.bokehBlur > 0;
    const hasCropEdits = Boolean(
      recipe.geometry.crop ||
        Math.abs(recipe.geometry.rotation) > 1e-3 ||
        recipe.geometry.flipH ||
        recipe.geometry.flipV ||
        (recipe.geometry.quarterTurns ?? 0) !== 0
    );
    const hasEraseEdits = Boolean(
      recipe.manual.inpaintResultUrl ||
        recipe.manual.inpaintMaskDataUrl ||
        recipe.manual.eraseMaskDataUrl
    );

    return {
      tabActiveDots: {
        presets: Boolean(
          recipe.preset.id ||
            recipe.color.aiLutDataUrl ||
            recipe.color.lutId ||
            activePhoto?.clarityEnabled
        ),
        beauty: isBeautyActive(recipe),
        adjust: hasColorEdits,
        tools: hasBgEdits || hasCropEdits || hasEraseEdits,
      },
      toolSubDots: {
        background: hasBgEdits,
        crop: hasCropEdits,
        erase: hasEraseEdits,
      },
    };
  }, [recipe, activePhoto?.clarityEnabled]);

  const focusedSubTool =
    activeTab === 'tools' && toolsSubTab
      ? TOOL_LAUNCHERS.find((t) => t.id === toolsSubTab) ?? null
      : null;

  const handleTriggerInpaint = async () => {
    const exported = await eraseOverlayRef.current?.exportSourceMask();
    if (!exported) {
      addToast('info', '请先在画面上涂抹需要消除的区域');
      return;
    }
    await runInpaint(exported.blob, exported.dataUrl);
  };

  return (
    <div
      data-testid="editor-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      {/* Pure session-level Top Bar (safe-area aware) */}
      <header className="w-full shrink-0 pt-[env(safe-area-inset-top)] bg-[#0E0F12] border-b border-white/[0.04]">
        <div className="mx-auto w-full max-w-[1160px] h-[52px] px-3 flex items-center justify-between">
          <button
            type="button"
            aria-label={
              activePhoto?.freeTrial
                ? '返回体验页'
                : activePhoto?.serverProjectId
                  ? '返回项目'
                  : '返回首页'
            }
            data-testid="editor-back-btn"
            onClick={() => {
              platform.haptic('light');
              goHome();
            }}
            className={
              activePhoto?.freeTrial
                ? 'h-[36px] pl-1.5 pr-3 flex items-center gap-0.5 rounded-full text-[#ECEEF2] bg-white/[0.06] border border-white/[0.08] text-[13px] active:bg-white/15'
                : 'w-[44px] h-[44px] flex items-center justify-center rounded-full text-white active:bg-white/10'
            }
          >
            <ChevronLeft className={activePhoto?.freeTrial ? 'w-4 h-4' : 'w-6 h-6'} strokeWidth={1.8} />
            {activePhoto?.freeTrial && <span>换一张</span>}
          </button>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="撤销"
              disabled={!canUndo}
              data-testid="editor-undo-btn"
              onClick={undo}
              className="w-[40px] h-[40px] flex items-center justify-center rounded-full text-white disabled:opacity-30 active:bg-white/10"
            >
              <Undo2 className="w-[20px] h-[20px]" strokeWidth={1.8} />
            </button>
            <button
              type="button"
              aria-label="重做"
              disabled={!canRedo}
              data-testid="editor-redo-btn"
              onClick={redo}
              className="w-[40px] h-[40px] flex items-center justify-center rounded-full text-white disabled:opacity-30 active:bg-white/10"
            >
              <Redo2 className="w-[20px] h-[20px]" strokeWidth={1.8} />
            </button>
            <button
              type="button"
              aria-label="历史记录"
              data-testid="editor-history-btn"
              onClick={() => {
                platform.haptic('selection');
                toggleHistoryPanel();
              }}
              className={`h-[34px] px-2.5 rounded-full flex items-center gap-1.5 text-[12px] font-medium transition-colors border ${
                historyPanelOpen || historyCompareActive
                  ? 'bg-[#FF8A65]/18 border-[#FF8A65]/45 text-[#FFD5C6]'
                  : 'bg-white/[0.05] border-white/[0.08] text-[#D2D6E0] hover:bg-white/10'
              }`}
            >
              <History className="w-3.5 h-3.5" strokeWidth={1.9} />
              <span>历史</span>
              <span className="text-[11px] opacity-80 tabular-nums">{historyCount}</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="editor-export-btn"
            onClick={() => {
              platform.haptic('light');
              openSheet('export');
            }}
            className="min-h-[36px] px-4 rounded-full bg-[#F4F5F7] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center hover:bg-white active:opacity-90 transition-colors"
          >
            导出
          </button>
        </div>
      </header>

      {/* Main full-bleed canvas stage + right-side History panel */}
      <main className="relative flex-1 min-h-0 w-full flex overflow-hidden">
        <div className="flex-1 min-w-0 h-full flex flex-col items-center justify-center overflow-hidden">
          <div className="w-full h-full max-w-[960px] flex flex-col">
            <CanvasStage eraseOverlayRef={eraseOverlayRef} />
          </div>
        </div>
        {historyPanelOpen && <HistoryPanel />}
      </main>

      {/* Active Tool Panel (centered max-w 720px for tablet/PC) */}
      <section className="w-full shrink-0 bg-[#0E0F12] border-t border-white/[0.04]">
        <div className="mx-auto w-full max-w-[720px]">
          {activeTab === 'presets' && <PresetsTab />}
          {activeTab === 'beauty' && <BeautyTab />}
          {activeTab === 'adjust' && <AdjustTab />}
          {activeTab === 'tools' && (
            <ToolsTab onTriggerInpaint={handleTriggerInpaint} subDots={toolSubDots} />
          )}
        </div>
      </section>

      {/* Bottom Bar: 4-Tab Nav OR focused single-row Sub-Tool Footer (zero nesting) */}
      {focusedSubTool ? (
        <nav
          aria-label={`${focusedSubTool.label}操作栏`}
          data-testid="subtool-footer"
          className="w-full border-t border-white/[0.06] bg-[#0E0F12] pb-[env(safe-area-inset-bottom)]"
        >
          <div className="mx-auto max-w-[720px] min-h-[54px] px-4 flex items-center justify-between">
            <button
              type="button"
              data-testid="subtool-back-btn"
              onClick={() => {
                platform.haptic('selection');
                setToolsSubTab(null);
              }}
              className="h-[36px] pl-1.5 pr-3 rounded-full bg-white/[0.05] border border-white/[0.08] text-[#D2D6E0] text-[13px] font-medium flex items-center gap-0.5 hover:bg-white/10 active:scale-[0.97] transition-all"
            >
              <ChevronLeft className="w-4 h-4" strokeWidth={2} />
              <span>工具</span>
            </button>

            <div
              data-testid="subtool-title"
              className="flex items-center gap-1.5 text-[14px] font-semibold text-[#F4F5F7]"
            >
              <span className="text-[#FF8A65]">{focusedSubTool.icon}</span>
              <span>{focusedSubTool.label}</span>
            </div>

            <button
              type="button"
              data-testid="subtool-done-btn"
              onClick={() => {
                platform.haptic('light');
                setToolsSubTab(null);
              }}
              className="h-[36px] px-3.5 rounded-full bg-[#FF8A65]/18 border border-[#FF8A65]/45 text-[#FFD5C6] text-[13px] font-semibold flex items-center gap-1 hover:bg-[#FF8A65]/26 active:scale-[0.97] transition-all"
            >
              <Check className="w-4 h-4 text-[#FF8A65]" strokeWidth={2.4} />
              <span>完成</span>
            </button>
          </div>
        </nav>
      ) : (
        <TabBar activeTab={activeTab} onSelect={setActiveTab} activeDots={tabActiveDots} />
      )}

      {/* Bottom Sheets */}
      <ProAdjustSheet />
      <ExportSheet />
    </div>
  );
};
