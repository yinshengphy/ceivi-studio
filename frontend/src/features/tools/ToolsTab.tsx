import React from 'react';
import { Crop, Eraser, Image as ImageIcon } from 'lucide-react';
import type { ToolsSubTab } from '../../app/backNav';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { BackgroundTab } from '../background/BackgroundTab';
import { CropTab } from '../crop/CropTab';
import { EraseTab } from '../erase/EraseTab';

export interface ToolsTabProps {
  onTriggerInpaint: () => Promise<void>;
  subDots?: Partial<Record<ToolsSubTab, boolean>>;
}

export interface ToolLauncherMeta {
  id: ToolsSubTab;
  label: string;
  desc: string;
  icon: React.ReactNode;
}

export const TOOL_LAUNCHERS: ToolLauncherMeta[] = [
  {
    id: 'crop',
    label: '裁剪',
    desc: '构图 · 拉直 · 旋转',
    icon: <Crop className="w-[22px] h-[22px]" strokeWidth={1.8} />,
  },
  {
    id: 'erase',
    label: '消除',
    desc: '涂抹去路人杂物',
    icon: <Eraser className="w-[22px] h-[22px]" strokeWidth={1.8} />,
  },
  {
    id: 'background',
    label: '背景',
    desc: '抠图 · 虚化 · 换底',
    icon: <ImageIcon className="w-[22px] h-[22px]" strokeWidth={1.8} />,
  },
];

/**
 * Zero-nesting Tools panel:
 * - When `toolsSubTab === null`, displays a clean 3-card on-demand tool launcher (zero wasted AI matting).
 * - When a tool is tapped, mounts ONLY that tool's controls while EditorScreen swaps the bottom
 *   TabBar into a focused single-row sub-tool footer (`← 工具 | 标题 | 完成`), reclaiming ~48px for canvas.
 */
export const ToolsTab: React.FC<ToolsTabProps> = ({ onTriggerInpaint, subDots }) => {
  const toolsSubTab = useEditorStore((s) => s.toolsSubTab);
  const setToolsSubTab = useEditorStore((s) => s.setToolsSubTab);

  if (toolsSubTab === 'crop') {
    return (
      <div data-testid="tools-tab" className="w-full flex flex-col">
        <CropTab />
      </div>
    );
  }
  if (toolsSubTab === 'erase') {
    return (
      <div data-testid="tools-tab" className="w-full flex flex-col">
        <EraseTab onTriggerInpaint={onTriggerInpaint} />
      </div>
    );
  }
  if (toolsSubTab === 'background') {
    return (
      <div data-testid="tools-tab" className="w-full flex flex-col">
        <BackgroundTab />
      </div>
    );
  }

  return (
    <div data-testid="tools-tab" className="w-full px-4 pt-3 pb-3.5">
      <div
        data-testid="tools-launcher"
        role="group"
        aria-label="实用工具列表"
        className="grid grid-cols-3 gap-2.5"
      >
        {TOOL_LAUNCHERS.map((item) => {
          const hasDot = Boolean(subDots?.[item.id]);
          return (
            <button
              key={item.id}
              type="button"
              data-testid={`tools-sub-${item.id}`}
              onClick={() => {
                platform.haptic('selection');
                setToolsSubTab(item.id);
              }}
              className={`relative flex flex-col items-center justify-center gap-1.5 py-3.5 px-2 rounded-2xl border transition-all active:scale-[0.97] ${
                hasDot
                  ? 'bg-[#FF8A65]/[0.09] border-[#FF8A65]/40 text-[#F4F5F7] hover:bg-[#FF8A65]/[0.14]'
                  : 'bg-[#171920] border-white/[0.07] text-[#E6E9F0] hover:bg-[#1E212B] hover:border-white/[0.14]'
              }`}
            >
              <span
                className={`relative w-10 h-10 rounded-xl flex items-center justify-center ${
                  hasDot ? 'bg-[#FF8A65]/18 text-[#FF8A65]' : 'bg-white/[0.06] text-[#FF8A65]'
                }`}
              >
                {item.icon}
                {hasDot && (
                  <span
                    data-testid={`tools-sub-dot-${item.id}`}
                    aria-hidden="true"
                    className="absolute -top-0.5 -right-0.5 w-[7px] h-[7px] rounded-full bg-[#FF8A65] ring-2 ring-[#171920]"
                  />
                )}
              </span>
              <span className="text-[13px] font-medium leading-tight">{item.label}</span>
              <span className="text-[11px] leading-tight text-[#8E94A3] truncate max-w-full">
                {item.desc}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
