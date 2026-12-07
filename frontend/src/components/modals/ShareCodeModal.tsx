import React, { useEffect, useState } from 'react';
import { Check, ClipboardPaste, Copy, KeyRound, Sparkles, X } from 'lucide-react';
import type { PresetItem } from '../../types/recipe';

export interface ShareCodeModalProps {
  open: boolean;
  onClose: () => void;
  currentShareCode: string;
  currentPresetName: string;
  onImportShareCode: (code: string) => PresetItem | null;
}

export const ShareCodeModal: React.FC<ShareCodeModalProps> = ({
  open,
  onClose,
  currentShareCode,
  currentPresetName,
  onImportShareCode,
}) => {
  const [tab, setTab] = useState<'export' | 'import'>('export');
  const [copied, setCopied] = useState(false);
  const [inputCode, setInputCode] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setCopied(false);
    setErrorMsg(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentShareCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback textarea selection copy
      const ta = document.createElement('textarea');
      ta.value = currentShareCode;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleImport = () => {
    const trimmed = inputCode.trim();
    if (!trimmed) {
      setErrorMsg('请先粘贴 PIXCAKE-V1:... 格式的预设口令');
      return;
    }
    const preset = onImportShareCode(trimmed);
    if (!preset) {
      setErrorMsg('口令格式无效或已损坏，请检查是否完整复制了 PIXCAKE-V1: 开头的内容');
      return;
    }
    setInputCode('');
    setErrorMsg(null);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onClick={onClose}
      data-testid="share-code-modal"
    >
      <div
        className="w-full max-w-[480px] rounded-xl bg-[#191B1F] border border-white/10 shadow-[0_24px_64px_rgba(0,0,0,0.78)] overflow-hidden flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.08] bg-[#1E2026]">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-md bg-[#F5A623]/15 border border-[#F5A623]/30 flex items-center justify-center text-[#F5A623]">
              <KeyRound className="w-3.5 h-3.5" />
            </div>
            <div>
              <h2 className="text-[13px] font-semibold text-[#ECEEF2]">预设口令分享 / 导入</h2>
              <p className="text-[10.5px] text-[#7D8594]">一键打包色彩、美颜、妆容与美型配方</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭口令弹窗"
            className="p-1.5 rounded-md text-[#8D94A2] hover:text-white hover:bg-white/[0.08] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Mode switch */}
        <div className="px-4 pt-3">
          <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-[#131519] border border-white/[0.07]">
            <button
              type="button"
              data-testid="share-tab-export"
              onClick={() => setTab('export')}
              className={`py-1.5 rounded-md text-[12px] font-medium transition-colors cursor-pointer ${
                tab === 'export'
                  ? 'bg-[#272B34] text-[#F5A623]'
                  : 'text-[#8D94A2] hover:text-white'
              }`}
            >
              生成分享口令
            </button>
            <button
              type="button"
              data-testid="share-tab-import"
              onClick={() => setTab('import')}
              className={`py-1.5 rounded-md text-[12px] font-medium transition-colors cursor-pointer ${
                tab === 'import'
                  ? 'bg-[#272B34] text-[#F5A623]'
                  : 'text-[#8D94A2] hover:text-white'
              }`}
            >
              粘贴导入预设
            </button>
          </div>
        </div>

        <div className="p-4 flex flex-col gap-3">
          {tab === 'export' ? (
            <>
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="text-[#9BA1AE]">
                  当前配方：<span className="text-[#ECEEF2] font-medium">{currentPresetName}</span>
                </span>
                <span className="text-[10.5px] text-[#68707E] tabular-nums">
                  {currentShareCode.length} 字符
                </span>
              </div>
              <textarea
                readOnly
                data-testid="share-code-output"
                value={currentShareCode}
                rows={4}
                onFocus={(e) => e.currentTarget.select()}
                className="w-full p-2.5 rounded-lg bg-[#111214] border border-white/10 text-[11px] font-mono text-[#D6DBE5] break-all resize-none outline-none focus:border-[#F5A623]/60 select-text"
              />
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3 py-1.5 rounded-md bg-[#23262C] hover:bg-[#2F343D] text-[12px] text-[#C9CED8] cursor-pointer"
                >
                  关闭
                </button>
                <button
                  type="button"
                  data-testid="copy-share-code-btn"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] text-[12px] font-semibold text-[#111214] transition-colors cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? '已复制到剪贴板' : '复制配方口令'}</span>
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="text-[11.5px] text-[#9BA1AE]">
                粘贴好友分享的 <code className="text-[#FFB84D] font-mono">PIXCAKE-V1:...</code> 口令，将自动保存至「我的预设」并立即应用到当前照片。
              </div>
              <textarea
                data-testid="share-code-input"
                value={inputCode}
                onChange={(e) => {
                  setInputCode(e.target.value);
                  if (errorMsg) setErrorMsg(null);
                }}
                placeholder="在此粘贴 PIXCAKE-V1:... 预设口令"
                rows={4}
                className="w-full p-2.5 rounded-lg bg-[#111214] border border-white/10 text-[11.5px] font-mono text-[#ECEEF2] placeholder:text-[#555C69] resize-none outline-none focus:border-[#F5A623] select-text"
              />
              {errorMsg && (
                <div className="text-[11px] text-rose-400 bg-rose-500/10 border border-rose-500/25 rounded-md px-2.5 py-1.5">
                  {errorMsg}
                </div>
              )}
              <div className="flex items-center justify-between">
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      const clip = await navigator.clipboard.readText();
                      if (clip) setInputCode(clip);
                    } catch {
                      setErrorMsg('浏览器未授予剪贴板读取权限，请使用 Ctrl/Cmd+V 手动粘贴');
                    }
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-[#23262C] hover:bg-[#2F343D] text-[11.5px] text-[#C9CED8] cursor-pointer"
                >
                  <ClipboardPaste className="w-3.5 h-3.5" />
                  <span>读取剪贴板</span>
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={onClose}
                    className="px-3 py-1.5 rounded-md bg-[#23262C] hover:bg-[#2F343D] text-[12px] text-[#C9CED8] cursor-pointer"
                  >
                    取消
                  </button>
                  <button
                    type="button"
                    data-testid="import-share-code-btn"
                    onClick={handleImport}
                    className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] text-[12px] font-semibold text-[#111214] transition-colors cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>导入并立即应用</span>
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default ShareCodeModal;
