import React, { useRef } from 'react';
import { ChevronLeft, Redo2, Undo2 } from 'lucide-react';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { TabBar } from '../../ui';
import { AdjustTab } from '../adjust/AdjustTab';
import { ProAdjustSheet } from '../adjust/ProAdjustSheet';
import { BackgroundTab } from '../background/BackgroundTab';
import { BeautyTab } from '../beauty/BeautyTab';
import { CropTab } from '../crop/CropTab';
import type { EraseOverlayHandle } from '../erase/EraseStageOverlay';
import { EraseTab } from '../erase/EraseTab';
import { ExportSheet } from '../export/ExportSheet';
import { PresetsTab } from '../presets/PresetsTab';
import { CanvasStage } from './CanvasStage';

export const EditorScreen: React.FC = () => {
  const activeTab = useEditorStore((s) => s.activeTab);
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const canUndo = useEditorStore((s) => s.history.past.length > 0);
  const canRedo = useEditorStore((s) => s.history.future.length > 0);
  const setActiveTab = useEditorStore((s) => s.setActiveTab);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const goHome = useEditorStore((s) => s.goHome);
  const openSheet = useEditorStore((s) => s.openSheet);
  const runInpaint = useEditorStore((s) => s.runInpaint);
  const addToast = useEditorStore((s) => s.addToast);

  const eraseOverlayRef = useRef<EraseOverlayHandle>(null);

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
      {/* Top Bar (safe-area aware, centered max-w 720px on tablet/PC) */}
      <header className="w-full shrink-0 pt-[env(safe-area-inset-top)] bg-[#0E0F12]">
        <div className="mx-auto w-full max-w-[720px] h-[52px] px-3 flex items-center justify-between">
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

          <div className="flex items-center gap-2">
            <button
              type="button"
              aria-label="撤销"
              disabled={!canUndo}
              data-testid="editor-undo-btn"
              onClick={undo}
              className="w-[44px] h-[44px] flex items-center justify-center rounded-full text-white disabled:opacity-30 active:bg-white/10"
            >
              <Undo2 className="w-[21px] h-[21px]" strokeWidth={1.8} />
            </button>
            <button
              type="button"
              aria-label="重做"
              disabled={!canRedo}
              data-testid="editor-redo-btn"
              onClick={redo}
              className="w-[44px] h-[44px] flex items-center justify-center rounded-full text-white disabled:opacity-30 active:bg-white/10"
            >
              <Redo2 className="w-[21px] h-[21px]" strokeWidth={1.8} />
            </button>
          </div>

          <button
            type="button"
            data-testid="editor-export-btn"
            onClick={() => {
              platform.haptic('light');
              openSheet('export');
            }}
            className="min-h-[36px] px-4 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center active:opacity-90"
          >
            导出
          </button>
        </div>
      </header>

      {/* Main full-bleed canvas stage */}
      <main className="flex-1 min-h-0 w-full flex flex-col items-center justify-center overflow-hidden">
        <div className="w-full h-full max-w-[960px] flex flex-col">
          <CanvasStage eraseOverlayRef={eraseOverlayRef} />
        </div>
      </main>

      {/* Active Tool Panel (centered max-w 720px for tablet/PC) */}
      <section className="w-full shrink-0 bg-[#0E0F12]">
        <div className="mx-auto w-full max-w-[720px]">
          {activeTab === 'presets' && <PresetsTab />}
          {activeTab === 'beauty' && <BeautyTab />}
          {activeTab === 'adjust' && <AdjustTab />}
          {activeTab === 'background' && <BackgroundTab />}
          {activeTab === 'crop' && <CropTab />}
          {activeTab === 'erase' && <EraseTab onTriggerInpaint={handleTriggerInpaint} />}
        </div>
      </section>

      {/* Bottom 6-Tab Bar */}
      <TabBar activeTab={activeTab} onSelect={setActiveTab} />

      {/* Bottom Sheets */}
      <ProAdjustSheet />
      <ExportSheet />
    </div>
  );
};
