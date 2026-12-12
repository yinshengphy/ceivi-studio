import React from 'react';
import { platform } from '../platform';

export interface ToolChipItem {
  id: string;
  label: string;
  icon: React.ReactNode;
  /** Subtle dot badge indicating a non-zero value. */
  activeDot?: boolean;
  disabled?: boolean;
}

export interface ToolChipRowProps {
  items: ToolChipItem[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  className?: string;
}

export const ToolChipRow: React.FC<ToolChipRowProps> = ({
  items,
  selectedId,
  onSelect,
  className = '',
}) => {
  return (
    <div
      className={`w-full overflow-x-auto no-scrollbar px-4 py-1 ${className}`}
      role="tablist"
    >
      <div className="mx-auto w-fit min-w-0 flex items-center gap-2.5">
        {items.map((item) => {
          const selected = item.id === selectedId;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={selected}
              disabled={item.disabled}
              data-testid={`tool-chip-${item.id}`}
              onClick={() => {
                platform.haptic('selection');
                onSelect(item.id);
              }}
              className={`shrink-0 flex flex-col items-center gap-1.5 min-w-[54px] py-0.5 transition-opacity active:scale-95 ${
                item.disabled ? 'opacity-35 pointer-events-none' : ''
              }`}
            >
              <div
                className={`relative w-[46px] h-[46px] rounded-full flex items-center justify-center transition-colors ${
                  selected
                    ? 'bg-[#FF8A65]/14 border-[1.5px] border-[#FF8A65] text-[#FF8A65]'
                    : 'bg-[#1F2228] border border-white/8 text-[#E2E5EC]'
                }`}
              >
                {item.icon}
                {item.activeDot && (
                  <span className="absolute -top-0.5 right-0.5 w-2 h-2 rounded-full bg-[#FF8A65] ring-2 ring-[#0E0F12]" />
                )}
              </div>
              <span
                className={`text-[12px] leading-none whitespace-nowrap ${
                  selected ? 'text-[#FF8A65] font-medium' : 'text-[#9CA2B0]'
                }`}
              >
                {item.label}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
