import React from 'react';

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  icon?: React.ReactNode;
  title?: string;
  badge?: string;
}

export interface SegmentedControlProps<T extends string> {
  options: Array<SegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  size?: 'xs' | 'sm' | 'md';
  fullWidth?: boolean;
  className?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  size = 'sm',
  fullWidth = true,
  className = '',
}: SegmentedControlProps<T>) {
  const sizeClass =
    size === 'xs'
      ? 'h-[22px] px-1.5 text-[10.5px] gap-1'
      : size === 'md'
      ? 'h-[30px] px-2.5 text-[12px] gap-1.5'
      : 'h-[26px] px-2 text-[11px] gap-1';

  return (
    <div
      role="tablist"
      className={`inline-flex items-center p-[2px] rounded-md bg-[#131519] border border-white/[0.07] ${
        fullWidth ? 'w-full' : ''
      } ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            title={opt.title || opt.label}
            onClick={() => onChange(opt.value)}
            className={`inline-flex items-center justify-center rounded-[4px] font-medium whitespace-nowrap transition-all cursor-pointer ${sizeClass} ${
              fullWidth ? 'flex-1 min-w-0' : ''
            } ${
              active
                ? 'bg-[#282C35] text-[#F5A623] shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_1px_2px_rgba(0,0,0,0.45)]'
                : 'text-[#8D94A2] hover:text-[#DCE0E8] hover:bg-white/[0.03]'
            }`}
          >
            {opt.icon && <span className="shrink-0">{opt.icon}</span>}
            <span className="truncate">{opt.label}</span>
            {opt.badge && (
              <span className="shrink-0 text-[9px] px-1 rounded bg-[#F5A623]/15 text-[#FFB84D]">
                {opt.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export default SegmentedControl;
