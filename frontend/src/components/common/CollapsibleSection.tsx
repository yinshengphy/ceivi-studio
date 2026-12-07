import React, { useState } from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';

export interface CollapsibleSectionProps {
  title: string;
  icon?: React.ReactNode;
  badge?: React.ReactNode;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (open: boolean) => void;
  onReset?: () => void;
  hasChanges?: boolean;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyClassName?: string;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title,
  icon,
  badge,
  defaultOpen = true,
  open,
  onToggle,
  onReset,
  hasChanges = false,
  rightSlot,
  children,
  className = '',
  bodyClassName = '',
}) => {
  const [internalOpen, setInternalOpen] = useState(defaultOpen);
  const isOpen = open !== undefined ? open : internalOpen;

  const handleToggle = () => {
    const next = !isOpen;
    if (open === undefined) {
      setInternalOpen(next);
    }
    onToggle?.(next);
  };

  return (
    <section
      className={`border-b border-white/[0.07] last:border-b-0 ${className}`}
    >
      <div className="flex items-center justify-between gap-1.5 px-3 py-2 hover:bg-white/[0.025] transition-colors">
        <button
          type="button"
          onClick={handleToggle}
          className="flex items-center gap-1.5 flex-1 min-w-0 text-left cursor-pointer"
        >
          <ChevronDown
            className={`w-3.5 h-3.5 shrink-0 text-[#7A8291] transition-transform duration-150 ${
              isOpen ? 'rotate-0' : '-rotate-90'
            }`}
          />
          {icon && <span className="shrink-0 text-[#9BA1AE]">{icon}</span>}
          <span className="text-[12px] font-medium text-[#ECEEF2] tracking-[0.01em] truncate">
            {title}
          </span>
          {hasChanges && (
            <span
              className="w-1.5 h-1.5 rounded-full bg-[#F5A623] shrink-0"
              title="包含已修改参数"
            />
          )}
          {badge && <span className="shrink-0">{badge}</span>}
        </button>

        <div className="flex items-center gap-1 shrink-0">
          {rightSlot}
          {onReset && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onReset();
              }}
              title={`重置「${title}」`}
              className={`p-1 rounded transition-colors cursor-pointer ${
                hasChanges
                  ? 'text-[#9BA1AE] hover:text-[#F5A623] hover:bg-white/[0.06]'
                  : 'text-[#555C69] hover:text-[#9BA1AE] hover:bg-white/[0.04]'
              }`}
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      {isOpen && (
        <div className={`px-3 pb-3 pt-1 flex flex-col gap-2.5 ${bodyClassName}`}>
          {children}
        </div>
      )}
    </section>
  );
};

export default CollapsibleSection;
