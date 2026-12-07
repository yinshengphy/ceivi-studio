import React, { useRef } from 'react';
import {
  Columns2,
  Copy,
  Download,
  Eye,
  FolderUp,
  HelpCircle,
  Maximize2,
  Redo2,
  ScanFace,
  SplitSquareHorizontal,
  Square,
  Undo2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { HealthResponse, ViewMode } from '../../types/recipe';

export interface TopBarProps {
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  viewMode: ViewMode;
  onChangeViewMode: (mode: ViewMode) => void;
  comparingOriginal: boolean;
  onCompareOriginalStart: () => void;
  onCompareOriginalEnd: () => void;
  zoom: number;
  zoomMode: 'fit' | 'custom';
  onZoomIn: () => void;
  onZoomOut: () => void;
  onZoom100: () => void;
  onZoomFit: () => void;
  showFaceOverlay: boolean;
  onToggleFaceOverlay: () => void;
  faceCount: number;
  backendHealth: (HealthResponse & { device?: string; gpu_name?: string }) | null;
  backendOnline: boolean | null; // null = checking
  onImportFiles: (files: FileList) => void;
  onOpenBatchSync: () => void;
  onOpenShortcuts: () => void;
  onOpenExport: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  viewMode,
  onChangeViewMode,
  comparingOriginal,
  onCompareOriginalStart,
  onCompareOriginalEnd,
  zoom,
  zoomMode,
  onZoomIn,
  onZoomOut,
  onZoom100,
  onZoomFit,
  showFaceOverlay,
  onToggleFaceOverlay,
  faceCount,
  backendHealth,
  backendOnline,
  onImportFiles,
  onOpenBatchSync,
  onOpenShortcuts,
  onOpenExport,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const deviceTag = backendHealth?.device
    ? backendHealth.device.toUpperCase()
    : null;

  const healthTooltip = backendOnline
    ? `L2 AI 后端在线${backendHealth?.gpu_name ? ` · ${backendHealth.gpu_name}` : ''}${
        backendHealth?.models
          ? ` · 模型: ${Object.keys(backendHealth.models).join(', ')}`
          : ''
      }`
    : backendOnline === false
    ? 'L2 AI 后端离线，当前使用本地 WebGL2 GPU 实时渲染引擎'
    : '正在检测 L2 AI 视觉引擎状态…';

  return (
    <header
      data-testid="top-bar"
      className="h-[48px] shrink-0 px-3 bg-[#181A1F] border-b border-white/[0.07] flex items-center justify-between gap-2 select-none z-40"
    >
      {/* Left: Brand Logo + Import */}
      <div className="flex items-center gap-2.5 min-w-0 shrink-0">
        <div className="flex items-center gap-2">
          {/* PixCake Studio Stylized Emblem */}
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-[#FFB84D] via-[#F5A623] to-[#C9790B] flex items-center justify-center shadow-[0_2px_10px_rgba(245,166,35,0.32)] shrink-0">
            <svg viewBox="0 0 24 24" className="w-4 h-4 text-[#111214]" fill="currentColor">
              <path d="M12 2.8L4.2 7.3v9.4L12 21.2l7.8-4.5V7.3L12 2.8zm0 2.3l5.2 3-5.2 3-5.2-3 5.2-3zM6.2 9.9l4.8 2.8v5.5l-4.8-2.8V9.9zm6.8 8.3v-5.5l4.8-2.8v5.5L13 18.2z" />
            </svg>
          </div>
          <div className="flex flex-col leading-none">
            <div className="flex items-center gap-1.5">
              <span className="text-[13px] font-semibold tracking-tight text-[#F1F3F5] whitespace-nowrap">
                像素蛋糕
              </span>
              <span className="text-[10px] font-semibold tracking-wide px-1.5 py-[1.5px] rounded bg-[#F5A623]/15 text-[#FFB84D] border border-[#F5A623]/30 whitespace-nowrap">
                Web Studio
              </span>
            </div>
            <span className="text-[9.5px] text-[#6E7685] mt-0.5 whitespace-nowrap">
              AI 商业人像精修工作台
            </span>
          </div>
        </div>

        <div className="h-5 w-px bg-white/[0.08] mx-0.5" />

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept="image/jpeg,image/png,image/webp,.dng,.cr2,.cr3,.nef,.arw,.raf,.rw2,.orf"
          className="hidden"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              onImportFiles(e.target.files);
              e.target.value = '';
            }
          }}
        />
        <button
          type="button"
          data-testid="import-photo-btn"
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-1.5 h-[30px] px-2.5 rounded-md bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[11.5px] font-medium text-[#ECEEF2] transition-colors cursor-pointer whitespace-nowrap"
          title="支持多选 JPG / PNG / WebP 及 RAW (DNG/CR2/NEF/ARW)"
        >
          <FolderUp className="w-3.5 h-3.5 text-[#F5A623]" />
          <span>导入照片 / RAW</span>
        </button>
      </div>

      {/* Center: Undo/Redo, View Mode, Hold-Compare, Zoom, Face Overlay */}
      <div className="flex items-center gap-1.5 min-w-0">
        {/* Undo / Redo */}
        <div className="flex items-center gap-0.5 bg-[#131519] p-0.5 rounded-md border border-white/[0.07]">
          <button
            type="button"
            data-testid="undo-btn"
            disabled={!canUndo}
            onClick={onUndo}
            title="撤销 (Ctrl/⌘ + Z)"
            className="w-7 h-[26px] rounded flex items-center justify-center text-[#C9CED8] hover:text-white hover:bg-white/[0.08] disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            data-testid="redo-btn"
            disabled={!canRedo}
            onClick={onRedo}
            title="重做 (Ctrl/⌘ + Shift + Z)"
            className="w-7 h-[26px] rounded flex items-center justify-center text-[#C9CED8] hover:text-white hover:bg-white/[0.08] disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* View Mode Switcher */}
        <div
          className="flex items-center gap-0.5 bg-[#131519] p-0.5 rounded-md border border-white/[0.07]"
          role="tablist"
          aria-label="视图对比模式"
        >
          {(
            [
              { id: 'single', label: '单图', icon: Square },
              { id: 'split', label: '分屏', icon: SplitSquareHorizontal },
              { id: 'sideBySide', label: '并排', icon: Columns2 },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const active = viewMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`viewmode-${item.id}`}
                onClick={() => onChangeViewMode(item.id)}
                className={`inline-flex items-center gap-1 h-[26px] px-2 rounded text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#282C35] text-[#F5A623] shadow-sm'
                    : 'text-[#8D94A2] hover:text-[#ECEEF2]'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>

        {/* Hold to Compare Original */}
        <button
          type="button"
          data-testid="compare-original-btn"
          onPointerDown={onCompareOriginalStart}
          onPointerUp={onCompareOriginalEnd}
          onPointerLeave={onCompareOriginalEnd}
          onPointerCancel={onCompareOriginalEnd}
          title="长按或按住键盘 \ 键瞬时对比原图"
          className={`inline-flex items-center gap-1.5 h-[28px] px-2.5 rounded-md border text-[11px] font-medium whitespace-nowrap transition-all cursor-pointer ${
            comparingOriginal
              ? 'bg-[#F5A623] border-[#FFB84D] text-[#111214] shadow-[0_0_12px_rgba(245,166,35,0.4)]'
              : 'bg-[#22252B] border-white/[0.08] text-[#C9CED8] hover:text-white hover:bg-[#2A2E37]'
          }`}
        >
          <Eye className="w-3.5 h-3.5" />
          <span>按住对比原图</span>
          <kbd
            className={`px-1 rounded text-[9.5px] font-mono ${
              comparingOriginal
                ? 'bg-black/20 text-[#111214]'
                : 'bg-[#14161A] text-[#7D8594] border border-white/10'
            }`}
          >
            \
          </kbd>
        </button>

        {/* Zoom Controls */}
        <div className="flex items-center bg-[#131519] p-0.5 rounded-md border border-white/[0.07]">
          <button
            type="button"
            onClick={onZoomOut}
            title="缩小画布"
            className="w-6 h-[26px] rounded flex items-center justify-center text-[#9BA1AE] hover:text-white hover:bg-white/[0.07] cursor-pointer"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onZoom100}
            title="切换 100% 原始像素视图 (1)"
            className={`h-[26px] px-1.5 rounded text-[11px] tabular-nums whitespace-nowrap transition-colors cursor-pointer ${
              zoomMode === 'custom' && Math.abs(zoom - 1) < 0.02
                ? 'bg-[#282C35] text-[#F5A623]'
                : 'text-[#C9CED8] hover:text-white hover:bg-white/[0.05]'
            }`}
          >
            {zoomMode === 'fit' ? '适应' : `${Math.round(zoom * 100)}%`}
          </button>
          <button
            type="button"
            onClick={onZoomFit}
            title="适应窗口 (0)"
            className={`w-6 h-[26px] rounded flex items-center justify-center transition-colors cursor-pointer ${
              zoomMode === 'fit'
                ? 'text-[#F5A623]'
                : 'text-[#9BA1AE] hover:text-white hover:bg-white/[0.07]'
            }`}
          >
            <Maximize2 className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={onZoomIn}
            title="放大画布"
            className="w-6 h-[26px] rounded flex items-center justify-center text-[#9BA1AE] hover:text-white hover:bg-white/[0.07] cursor-pointer"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Face Overlay Toggle */}
        <button
          type="button"
          data-testid="toggle-face-overlay-btn"
          onClick={onToggleFaceOverlay}
          title="显示 / 隐藏 AI 人脸识别框（点击人脸框可切换单人独立精修）"
          className={`inline-flex items-center gap-1 h-[28px] px-2 rounded-md border text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
            showFaceOverlay
              ? 'bg-[#F5A623]/15 border-[#F5A623]/40 text-[#FFB84D]'
              : 'bg-[#22252B] border-white/[0.07] text-[#9BA1AE] hover:text-white'
          }`}
        >
          <ScanFace className="w-3.5 h-3.5" />
          <span>人脸框</span>
          {faceCount > 0 && (
            <span className="px-1 rounded text-[9.5px] tabular-nums bg-black/30 text-[#ECEEF2]">
              {faceCount}
            </span>
          )}
        </button>
      </div>

      {/* Right: L2 AI Status Badge, Batch Sync, Shortcuts, Export */}
      <div className="flex items-center gap-1.5 shrink-0">
        {/* L2 AI Health Status Pill */}
        <div
          data-testid="ai-status-badge"
          title={healthTooltip}
          className={`inline-flex items-center gap-1.5 h-[28px] px-2.5 rounded-full border text-[11px] font-medium whitespace-nowrap ${
            backendOnline
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
              : backendOnline === false
              ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
              : 'bg-white/[0.04] border-white/10 text-[#9BA1AE]'
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
              backendOnline
                ? 'bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]'
                : backendOnline === false
                ? 'bg-amber-400'
                : 'bg-[#9BA1AE] animate-pulse'
            }`}
          />
          <span>
            {backendOnline
              ? deviceTag === 'CUDA'
                ? 'L2 AI · GPU 就绪'
                : 'L2 AI 就绪'
              : backendOnline === false
              ? 'WebGL 本地引擎'
              : '连接 AI 引擎…'}
          </span>
        </div>

        {/* Batch Sync */}
        <button
          type="button"
          data-testid="open-batch-sync-btn"
          onClick={onOpenBatchSync}
          title="将当前修图参数批量同步到其他照片"
          className="inline-flex items-center gap-1.5 h-[30px] px-2.5 rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.08] text-[11.5px] font-medium text-[#ECEEF2] transition-colors cursor-pointer whitespace-nowrap"
        >
          <Copy className="w-3.5 h-3.5 text-[#9BA1AE]" />
          <span>批量同步</span>
        </button>

        {/* Shortcuts Help */}
        <button
          type="button"
          data-testid="open-shortcuts-btn"
          onClick={onOpenShortcuts}
          title="快捷键一览 (?)"
          className="w-[30px] h-[30px] rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.08] flex items-center justify-center text-[#9BA1AE] hover:text-white transition-colors cursor-pointer"
        >
          <HelpCircle className="w-3.5 h-3.5" />
        </button>

        {/* Export Primary CTA */}
        <button
          type="button"
          data-testid="open-export-btn"
          onClick={onOpenExport}
          className="inline-flex items-center gap-1.5 h-[30px] px-3.5 rounded-md bg-gradient-to-r from-[#F5A623] to-[#FFB84D] hover:brightness-105 text-[12px] font-semibold text-[#111214] shadow-[0_2px_12px_rgba(245,166,35,0.35)] transition-all cursor-pointer whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5 stroke-[2.3]" />
          <span>导出成片</span>
        </button>
      </div>
    </header>
  );
};

export default TopBar;
