import React from 'react';
import { platform } from '../platform';

export interface ToggleProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  label?: string;
  testId?: string;
}

export const Toggle: React.FC<ToggleProps> = ({
  checked,
  onChange,
  disabled = false,
  label,
  testId,
}) => {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      data-testid={testId}
      onClick={() => {
        if (disabled) return;
        platform.haptic('selection');
        onChange(!checked);
      }}
      className={`relative inline-flex items-center w-[48px] h-[28px] rounded-full transition-colors duration-150 shrink-0 ${
        checked ? 'bg-[#FF8A65]' : 'bg-[#323640]'
      } ${disabled ? 'opacity-40 cursor-not-allowed' : 'cursor-pointer'}`}
    >
      <span
        className={`inline-block w-[22px] h-[22px] rounded-full bg-white shadow transition-transform duration-150 ${
          checked ? 'translate-x-[23px]' : 'translate-x-[3px]'
        }`}
      />
    </button>
  );
};
