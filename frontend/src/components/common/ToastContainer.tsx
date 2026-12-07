import React from 'react';
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react';
import type { ToastItem } from '../../types/recipe';

export interface ToastContainerProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

const STYLE_MAP: Record<
  ToastItem['type'],
  { border: string; iconColor: string; Icon: React.FC<{ className?: string }> }
> = {
  success: {
    border: 'border-emerald-500/35',
    iconColor: 'text-emerald-400',
    Icon: CheckCircle2,
  },
  info: {
    border: 'border-[#F5A623]/35',
    iconColor: 'text-[#F5A623]',
    Icon: Info,
  },
  warning: {
    border: 'border-amber-400/40',
    iconColor: 'text-amber-300',
    Icon: AlertTriangle,
  },
  error: {
    border: 'border-rose-500/40',
    iconColor: 'text-rose-400',
    Icon: XCircle,
  },
};

export const ToastContainer: React.FC<ToastContainerProps> = ({
  toasts,
  onDismiss,
}) => {
  if (!toasts || toasts.length === 0) return null;

  return (
    <div
      data-testid="toast-container"
      className="pointer-events-none fixed top-[58px] left-1/2 -translate-x-1/2 z-[60] flex flex-col items-center gap-2 max-w-[420px] w-full px-4"
    >
      {toasts.map((toast) => {
        const cfg = STYLE_MAP[toast.type] || STYLE_MAP.info;
        const Icon = cfg.Icon;
        return (
          <div
            key={toast.id}
            role="status"
            className={`pointer-events-auto flex items-center gap-2 px-3 py-2 rounded-lg bg-[#1B1E24]/95 backdrop-blur-md border ${cfg.border} shadow-[0_10px_30px_rgba(0,0,0,0.6)] text-[12px] text-[#ECEEF2] transition-all`}
          >
            <Icon className={`w-4 h-4 shrink-0 ${cfg.iconColor}`} />
            <span className="leading-snug">{toast.message}</span>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              aria-label="关闭通知"
              className="ml-1 p-0.5 rounded text-[#7D8594] hover:text-white hover:bg-white/10 transition-colors cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
};

export default ToastContainer;
