import React from 'react';
import { platform } from '../platform';

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  sublabel?: string;
}

export interface SegmentedControlProps<T extends string> {
  options: Array<SegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  /** Pill outline style used in Erase mode switcher vs solid surface in Export sheet. */
  variant?: 'surface' | 'outlined';
  className?: string;
  testId?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  variant = 'surface',
  className = '',
  testId,
}: SegmentedControlProps<T>) {
  return (
    <div
      role="radiogroup"
      data-testid={testId}
      className={`inline-flex items-center rounded-full p-1 ${
        variant === 'outlined'
          ? 'border border-[#FF8A65]/55 bg-[#15171C]'
          : 'bg-[#262930]'
      } ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            data-testid={testId ? `${testId}-${opt.value}` : undefined}
            onClick={() => {
              if (!active) {
                platform.haptic('selection');
                onChange(opt.value);
              }
            }}
            className={`flex-1 min-h-[38px] px-3.5 rounded-full text-[14px] font-medium transition-colors whitespace-nowrap flex items-center justify-center gap-1 ${
              active
                ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold'
                : 'text-[#D6DAE3] active:bg-white/5'
            }`}
          >
            <span>{opt.label}</span>
            {opt.sublabel && (
              <span className={`text-[12px] tabular-nums ${active ? 'text-[#0E0F12]/80' : 'text-[#8E94A3]'}`}>
                {opt.sublabel}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
