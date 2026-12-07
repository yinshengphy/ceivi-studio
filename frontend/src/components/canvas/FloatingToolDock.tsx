import React from 'react';
import {
  Crop,
  Eraser,
  Eye,
  EyeOff,
  Loader2,
  MousePointer2,
  Paintbrush,
  Pipette,
  RotateCcw,
  Sparkles,
  Trash2,
  Wand2,
} from 'lucide-react';
import type { EditorTool, LiquifyStrokeMode } from '../../types/recipe';

export interface FloatingToolDockProps {
  activeTool: EditorTool;
  onSelectTool: (tool: EditorTool) => void;
  // Brush settings shared across Liquify / Inpaint / Erase
  brushSize: number;
  onChangeBrushSize: (size: number) => void;
  // Liquify specific
  liquifyMode: LiquifyStrokeMode;
  onChangeLiquifyMode: (mode: LiquifyStrokeMode) => void;
  liquifyStrength: number;
  onChangeLiquifyStrength: (strength: number) => void;
  liquifyStrokeCount: number;
  onClearLiquifyStrokes: () => void;
  // Inpaint specific
  hasInpaintStrokes: boolean;
  hasInpaintResult: boolean;
  isInpainting: boolean;
  onClearInpaintMask: () => void;
  onRunInpaint: () => void;
  onResetInpaintResult: () => void;
  // Erase / restore brush specific
  hasEraseMask: boolean;
  showEraseOverlay: boolean;
  onToggleEraseOverlay: () => void;
  onClearEraseMask: () => void;
}

const TOOLS: Array<{
  id: EditorTool;
  label: string;
  shortcut: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { id: 'select', label: '浏览/抓手', shortcut: 'V', icon: MousePointer2 },
  { id: 'liquify', label: '手动液化', shortcut: 'Q', icon: Wand2 },
  { id: 'inpaint', label: 'AI 消除笔', shortcut: 'E', icon: Eraser },
  { id: 'erase', label: '局部擦回', shortcut: 'B', icon: Paintbrush },
  { id: 'wbPicker', label: '白平衡吸管', shortcut: 'W', icon: Pipette },
  { id: 'crop', label: '裁剪旋转', shortcut: 'C', icon: Crop },
];

export const FloatingToolDock: React.FC<FloatingToolDockProps> = ({
  activeTool,
  onSelectTool,
  brushSize,
  onChangeBrushSize,
  liquifyMode,
  onChangeLiquifyMode,
  liquifyStrength,
  onChangeLiquifyStrength,
  liquifyStrokeCount,
  onClearLiquifyStrokes,
  hasInpaintStrokes,
  hasInpaintResult,
  isInpainting,
  onClearInpaintMask,
  onRunInpaint,
  onResetInpaintResult,
  hasEraseMask,
  showEraseOverlay,
  onToggleEraseOverlay,
  onClearEraseMask,
}) => {
  return (
    <>
      {/* Left vertical floating tool pill inside CanvasViewport */}
      <div
        className="absolute left-3 top-1/2 -translate-y-1/2 z-30 flex flex-col gap-1 p-1.5 rounded-xl bg-[#181A1F]/92 backdrop-blur-md border border-white/[0.09] shadow-[0_12px_32px_rgba(0,0,0,0.55)]"
        data-testid="floating-tool-dock"
      >
        {TOOLS.map((tool) => {
          const Icon = tool.icon;
          const active = activeTool === tool.id;
          return (
            <button
              key={tool.id}
              type="button"
              data-testid={`tool-btn-${tool.id}`}
              onClick={() => onSelectTool(tool.id)}
              title={`${tool.label} (${tool.shortcut})`}
              className={`group relative w-9 h-9 rounded-lg flex items-center justify-center transition-all cursor-pointer ${
                active
                  ? 'bg-[#F5A623] text-[#111214] shadow-[0_2px_10px_rgba(245,166,35,0.4)]'
                  : 'text-[#9BA1AE] hover:text-[#ECEEF2] hover:bg-white/[0.08]'
              }`}
            >
              <Icon className="w-[17px] h-[17px]" />
              <span
                className={`absolute bottom-0.5 right-1 text-[8.5px] font-mono leading-none ${
                  active ? 'text-[#111214]/80 font-bold' : 'text-[#68707E]'
                }`}
              >
                {tool.shortcut}
              </span>
            </button>
          );
        })}
      </div>

      {/* Bottom contextual action bar when an interactive canvas tool is active */}
      {activeTool === 'liquify' && (
        <div
          data-testid="liquify-toolbar"
          className="absolute bottom-3 left-1/2 -translate-x-1/2 z-30 flex items-center gap-3 px-3.5 py-2 rounded-xl bg-[#181A1F]/95 backdrop-blur-md border border-white/12 shadow-[0_12px_32px_rgba(0,0,0,0.65)]"
        >
          <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#111214] border border-white/[0.07]">
            {(
              [
                { id: 'push', label: '推拉' },
                { id: 'bloat', label: '膨胀' },
                { id: 'pinch', label: '收缩' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onChangeLiquifyMode(m.id)}
                className={`px-2 py-1 rounded text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  liquifyMode === m.id
                    ? 'bg-[#F5A623] text-[#111214]'
                    : 'text-[#9BA1AE] hover:text-white'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#9BA1AE] whitespace-nowrap">画笔</span>
            <input
              type="range"
              aria-label="液化画笔大小"
              min={12}
              max={160}
              value={brushSize}
              onChange={(e) => onChangeBrushSize(Number(e.target.value))}
              className="w-20"
            />
            <span className="text-[11px] tabular-nums text-[#ECEEF2] w-7 text-right">
              {brushSize}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#9BA1AE] whitespace-nowrap">力度</span>
            <input
              type="range"
              aria-label="液化力度"
              min={10}
              max={100}
              value={liquifyStrength}
              onChange={(e) => onChangeLiquifyStrength(Number(e.target.value))}
              className="w-20"
            />
            <span className="text-[11px] tabular-nums text-[#ECEEF2] w-7 text-right">
              {liquifyStrength}
            </span>
          </div>

          {liquifyStrokeCount > 0 && (
            <button
              type="button"
              onClick={onClearLiquifyStrokes}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-white/[0.06] hover:bg-rose-500/20 text-[11px] text-[#C9CED8] hover:text-rose-300 transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3 h-3" />
              <span>清空液化 ({liquifyStrokeCount})</span>
            </button>
          )}
        </div>
      )}

      {activeTool === 'inpaint' && (
        <div
          data-testid="inpaint-toolbar"
          className="absolute bottom-3 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-[#181A1F]/95 backdrop-blur-md border border-white/12 shadow-[0_12px_32px_rgba(0,0,0,0.65)]"
        >
          <span className="inline-flex items-center gap-1.5 text-[11px] text-fuchsia-300 whitespace-nowrap">
            <span className="w-2 h-2 rounded-full bg-fuchsia-500" />
            涂抹需消除区域
          </span>

          <div className="h-3.5 w-px bg-white/10" />

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#9BA1AE] whitespace-nowrap">画笔大小</span>
            <input
              type="range"
              aria-label="消除画笔大小"
              min={10}
              max={140}
              value={brushSize}
              onChange={(e) => onChangeBrushSize(Number(e.target.value))}
              className="w-20"
            />
            <span className="text-[11px] tabular-nums text-[#ECEEF2] w-7 text-right">
              {brushSize}
            </span>
          </div>

          <button
            type="button"
            onClick={onClearInpaintMask}
            disabled={!hasInpaintStrokes || isInpainting}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#23262C] hover:bg-[#2E323B] disabled:opacity-40 text-[11px] text-[#C9CED8] transition-colors cursor-pointer whitespace-nowrap"
          >
            <Trash2 className="w-3 h-3" />
            <span>清空涂抹</span>
          </button>

          <button
            type="button"
            data-testid="run-inpaint-btn"
            onClick={onRunInpaint}
            disabled={!hasInpaintStrokes || isInpainting}
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] disabled:opacity-45 text-[11.5px] font-semibold text-[#111214] transition-colors cursor-pointer whitespace-nowrap shadow-[0_2px_10px_rgba(245,166,35,0.3)]"
          >
            {isInpainting ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Sparkles className="w-3.5 h-3.5" />
            )}
            <span>{isInpainting ? 'AI 消除中…' : '执行 AI 智能消除'}</span>
          </button>

          {hasInpaintResult && (
            <button
              type="button"
              onClick={onResetInpaintResult}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-white/[0.06] hover:bg-rose-500/20 text-[11px] text-[#C9CED8] hover:text-rose-300 transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3 h-3" />
              <span>重置消除结果</span>
            </button>
          )}
        </div>
      )}

      {activeTool === 'erase' && (
        <div
          data-testid="erase-toolbar"
          className="absolute bottom-3 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-[#181A1F]/95 backdrop-blur-md border border-white/12 shadow-[0_12px_32px_rgba(0,0,0,0.65)]"
        >
          <span className="inline-flex items-center gap-1.5 text-[11px] text-emerald-300 whitespace-nowrap">
            <span className="w-2 h-2 rounded-full bg-emerald-400" />
            涂抹保护原生细节（擦回磨皮/祛瑕）
          </span>

          <div className="h-3.5 w-px bg-white/10" />

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[#9BA1AE] whitespace-nowrap">画笔大小</span>
            <input
              type="range"
              aria-label="擦回画笔大小"
              min={10}
              max={140}
              value={brushSize}
              onChange={(e) => onChangeBrushSize(Number(e.target.value))}
              className="w-20"
            />
            <span className="text-[11px] tabular-nums text-[#ECEEF2] w-7 text-right">
              {brushSize}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleEraseOverlay}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-colors cursor-pointer whitespace-nowrap ${
              showEraseOverlay
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/35'
                : 'bg-[#23262C] text-[#A4ABB8] hover:text-white'
            }`}
          >
            {showEraseOverlay ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            <span>蒙版预览</span>
          </button>

          {hasEraseMask && (
            <button
              type="button"
              onClick={onClearEraseMask}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-white/[0.06] hover:bg-rose-500/20 text-[11px] text-[#C9CED8] hover:text-rose-300 transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3 h-3" />
              <span>清除保护</span>
            </button>
          )}
        </div>
      )}

      {activeTool === 'wbPicker' && (
        <div
          data-testid="wbpicker-toolbar"
          className="absolute bottom-3 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2 px-3.5 py-2 rounded-xl bg-[#181A1F]/95 backdrop-blur-md border border-[#F5A623]/30 shadow-[0_12px_32px_rgba(0,0,0,0.65)]"
        >
          <Pipette className="w-3.5 h-3.5 text-[#F5A623]" />
          <span className="text-[11.5px] text-[#ECEEF2] whitespace-nowrap">
            点击画面中的中性灰或白色区域（如白衬衫/浅灰背景），自动中和色温与色调
          </span>
        </div>
      )}
    </>
  );
};

export default FloatingToolDock;
