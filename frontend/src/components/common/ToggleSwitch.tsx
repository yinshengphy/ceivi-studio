import React from 'react';

export interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label?: string;
  description?: string;
  size?: 'sm' | 'md';
  disabled?: boolean;
  className?: string;
  testId?: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  checked,
  onChange,
  label,
  description,
  size = 'sm',
  disabled = false,
  className = '',
  testId,
}) => {
  const isMd = size === 'md';

  const switchEl = (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label || '开关'}
      disabled={disabled}
      data-testid={testId}
      onClick={() => !disabled && onChange(!checked)}
      className={`relative inline-flex shrink-0 items-center rounded-full border transition-colors duration-150 cursor-pointer ${
        isMd ? 'w-9 h-5' : 'w-[30px] h-[17px]'
      } ${
        checked
          ? 'bg-[#F5A623] border-[#FFB84D]/50 shadow-[0_0_8px_rgba(245,166,35,0.28)]'
          : 'bg-[#2A2E37] border-white/10 hover:border-white/20'
      } ${disabled ? 'opacity-45 cursor-not-allowed' : ''}`}
    >
      <span
        className={`pointer-events-none inline-block rounded-full bg-white shadow-sm transition-transform duration-150 ${
          isMd
            ? `w-3.5 h-3.5 ${checked ? 'translate-x-[17px]' : 'translate-x-[2px]'}`
            : `w-[13px] h-[13px] ${checked ? 'translate-x-[14px]' : 'translate-x-[1.5px]'}`
        }`}
      />
    </button>
  );

  if (!label && !description) {
    return <span className={className}>{switchEl}</span>;
  }

  return (
    <div
      className={`flex items-center justify-between gap-2.5 ${
        disabled ? 'opacity-50' : ''
      } ${className}`}
    >
      <div
        className="flex flex-col min-w-0 cursor-pointer"
        onClick={() => !disabled && onChange(!checked)}
      >
        {label && (
          <span className="text-[11.5px] text-[#ECEEF2] leading-snug truncate">
            {label}
          </span>
        )}
        {description && (
          <span className="text-[10.5px] text-[#7D8594] leading-tight mt-0.5">
            {description}
          </span>
        )}
      </div>
      {switchEl}
    </div>
  );
};

export default ToggleSwitch;
