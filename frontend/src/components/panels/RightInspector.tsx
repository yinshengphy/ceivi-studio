import React from 'react';
import { Blend, Layers, Palette, Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import type { InspectorTab } from '../../types/recipe';
import { BodyBgPanel } from './BodyBgPanel';
import { ColorPanel } from './ColorPanel';
import { MaskPanel } from './MaskPanel';
import { PortraitPanel } from './PortraitPanel';

const INSPECTOR_TABS: Array<{
  id: InspectorTab;
  label: string;
  icon: React.ReactNode;
}> = [
  {
    id: 'color',
    label: '色彩调节',
    icon: <Palette className="w-[15px] h-[15px]" />,
  },
  {
    id: 'portrait',
    label: '人像美化',
    icon: <Sparkles className="w-[15px] h-[15px]" />,
  },
  {
    id: 'bodyBg',
    label: '美型背景',
    icon: <Layers className="w-[15px] h-[15px]" />,
  },
  {
    id: 'mask',
    label: '局部蒙版',
    icon: <Blend className="w-[15px] h-[15px]" />,
  },
];

export function RightInspector() {
  const inspectorTab = useEditorStore((s) => s.inspectorTab);
  const setInspectorTab = useEditorStore((s) => s.setInspectorTab);
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );

  const maskCount = activePhoto?.recipe.localMasks.length ?? 0;

  return (
    <aside
      aria-label="右侧专业精修面板"
      data-testid="right-inspector"
      className="w-[336px] shrink-0 h-full bg-[#181A1F] border-l border-white/[0.07] flex flex-col overflow-hidden select-none"
    >
      {/* 4-Tab Studio Header with Amber Gold Bottom Indicator */}
      <nav
        role="tablist"
        aria-label="精修功能分类"
        className="shrink-0 grid grid-cols-4 bg-[#14161A] border-b border-white/[0.08]"
      >
        {INSPECTOR_TABS.map((tab) => {
          const active = inspectorTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`inspector-tab-${tab.id}`}
              onClick={() => setInspectorTab(tab.id)}
              className={`relative h-[50px] px-1 flex flex-col items-center justify-center gap-1 transition-colors cursor-pointer ${
                active
                  ? 'text-[#F5A623] bg-[#1C1F25]'
                  : 'text-[#8D94A2] hover:text-[#DCE0E8] hover:bg-white/[0.025]'
              }`}
            >
              <div className="relative flex items-center justify-center">
                {tab.icon}
                {tab.id === 'mask' && maskCount > 0 && (
                  <span className="absolute -top-1.5 -right-2.5 min-w-[14px] h-[14px] px-1 rounded-full bg-[#F5A623] text-[#141518] text-[9px] font-bold flex items-center justify-center tabular-nums">
                    {maskCount}
                  </span>
                )}
              </div>
              <span className="text-[11px] font-medium leading-none whitespace-nowrap">
                {tab.label}
              </span>
              {active && (
                <span className="absolute bottom-0 left-2 right-2 h-[2px] rounded-t-full bg-[#F5A623] shadow-[0_0_8px_rgba(245,166,35,0.65)]" />
              )}
            </button>
          );
        })}
      </nav>

      {/* Scrollable Active Panel Body */}
      <div className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden pb-6">
        {inspectorTab === 'color' && <ColorPanel />}
        {inspectorTab === 'portrait' && <PortraitPanel />}
        {inspectorTab === 'bodyBg' && <BodyBgPanel />}
        {inspectorTab === 'mask' && <MaskPanel />}
      </div>
    </aside>
  );
}

export default RightInspector;
