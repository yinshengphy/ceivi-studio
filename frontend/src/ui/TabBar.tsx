import React from 'react';
import {
  Crop,
  Eraser,
  Image as ImageIcon,
  Palette,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type { EditorTab } from '../app/backNav';

export interface TabBarProps {
  activeTab: EditorTab;
  onSelect: (tab: EditorTab) => void;
}

const TABS: Array<{ id: EditorTab; label: string; icon: React.ReactNode }> = [
  { id: 'presets', label: '预设', icon: <Palette className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'beauty', label: '美颜', icon: <Sparkles className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'adjust', label: '调整', icon: <SlidersHorizontal className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'background', label: '背景', icon: <ImageIcon className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'crop', label: '裁剪', icon: <Crop className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
  { id: 'erase', label: '消除', icon: <Eraser className="w-[20px] h-[20px]" strokeWidth={1.75} /> },
];

export const TabBar: React.FC<TabBarProps> = ({ activeTab, onSelect }) => {
  return (
    <nav
      aria-label="编辑工具栏"
      className="w-full border-t border-white/[0.06] bg-[#0E0F12] pb-[env(safe-area-inset-bottom)]"
    >
      <div className="mx-auto max-w-[720px] grid grid-cols-6">
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`tab-${tab.id}`}
              onClick={() => onSelect(tab.id)}
              className={`min-h-[54px] flex flex-col items-center justify-center gap-1 transition-colors active:opacity-75 ${
                active ? 'text-[#FF8A65]' : 'text-[#8E94A3]'
              }`}
            >
              {tab.icon}
              <span className={`text-[12px] leading-none ${active ? 'font-medium' : 'font-normal'}`}>
                {tab.label}
              </span>
            </button>
          );
        })}
      </div>
    </nav>
  );
};
