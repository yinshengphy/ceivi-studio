import React from 'react';
import { AlertCircle, CheckCircle2, Info, AlertTriangle } from 'lucide-react';
import { useEditorStore } from '../store/useEditorStore';

const ICON_BY_TYPE = {
  info: <Info className="w-4 h-4 text-[#FF8A65] shrink-0" />,
  success: <CheckCircle2 className="w-4 h-4 text-[#4ADE80] shrink-0" />,
  warning: <AlertTriangle className="w-4 h-4 text-[#FBBF24] shrink-0" />,
  error: <AlertCircle className="w-4 h-4 text-[#F87171] shrink-0" />,
};

export const ToastContainer: React.FC = () => {
  const toasts = useEditorStore((s) => s.toasts);
  const dismissToast = useEditorStore((s) => s.dismissToast);

  if (toasts.length === 0) return null;

  return (
    <div
      aria-live="polite"
      className="fixed top-[max(56px,calc(env(safe-area-inset-top)+52px))] inset-x-0 z-[70] flex flex-col items-center gap-2 px-4 pointer-events-none"
    >
      {toasts.map((t) => (
        <button
          key={t.id}
          type="button"
          onClick={() => dismissToast(t.id)}
          data-testid={`toast-${t.type}`}
          className="pointer-events-auto max-w-[360px] flex items-center gap-2 px-4 py-2.5 rounded-full bg-[#1F2229]/95 border border-white/12 shadow-[0_8px_24px_rgba(0,0,0,0.5)] text-[14px] text-[#F4F5F7] backdrop-blur-md text-left"
        >
          {ICON_BY_TYPE[t.type]}
          <span className="leading-snug">{t.message}</span>
        </button>
      ))}
    </div>
  );
};
