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

const SUB_TOOLS: Array<{ id: ToolsSubTab; label: string; icon: React.ReactNode }> = [
  { id: 'background', label: '背景', icon: <ImageIcon className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
  { id: 'crop', label: '裁剪', icon: <Crop className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
  { id: 'erase', label: '消除', icon: <Eraser className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
];

export const ToolsTab: React.FC<ToolsTabProps> = ({ onTriggerInpaint, subDots }) => {
  const toolsSubTab = useEditorStore((s) => s.toolsSubTab);
  const setToolsSubTab = useEditorStore((s) => s.setToolsSubTab);

  return (
    <div data-testid="tools-tab" className="w-full flex flex-col">
      {/* Compact 3-way sub-tool pill bar */}
      <div className="px-4 pt-2 pb-1 flex justify-center">
        <div
          role="tablist"
          aria-label="实用工具切换"
          className="inline-flex items-center gap-1 p-1 rounded-full bg-[#17191F] border border-white/[0.07]"
        >
          {SUB_TOOLS.map((item) => {
            const active = toolsSubTab === item.id;
            const hasDot = Boolean(subDots?.[item.id]);
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`tools-sub-${item.id}`}
                onClick={() => {
                  platform.haptic('selection');
                  setToolsSubTab(item.id);
                }}
                className={`relative min-h-[32px] px-3.5 rounded-full text-[13px] font-medium flex items-center gap-1.5 transition-colors ${
                  active
                    ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold shadow-[0_2px_10px_rgba(255,138,101,0.28)]'
                    : 'text-[#A8AEBC] hover:text-white active:bg-white/[0.06]'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
                {hasDot && (
                  <span
                    data-testid={`tools-sub-dot-${item.id}`}
                    aria-hidden="true"
                    className={`w-[5px] h-[5px] rounded-full ${
                      active ? 'bg-[#0E0F12]/70' : 'bg-[#FF8A65]'
                    }`}
                  />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Active sub-tool controls */}
      {toolsSubTab === 'background' && <BackgroundTab />}
      {toolsSubTab === 'crop' && <CropTab />}
      {toolsSubTab === 'erase' && <EraseTab onTriggerInpaint={onTriggerInpaint} />}
    </div>
  );
};
