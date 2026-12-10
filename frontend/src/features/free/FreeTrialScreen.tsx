import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ImagePlus,
  Loader2,
  LogIn,
  Scissors,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react';
import { aiClient } from '../../api/aiClient';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { BrandLogo } from '../../ui';

interface GuestSessionMeta {
  guestId: string;
  ipTag: string;
  unlimited: boolean;
  maxUploadMb: number;
}

export const FreeTrialScreen: React.FC = () => {
  const importing = useEditorStore((s) => s.importing);
  const openFreeTrialPhoto = useEditorStore((s) => s.openFreeTrialPhoto);
  const addToast = useEditorStore((s) => s.addToast);

  const [session, setSession] = useState<GuestSessionMeta | null>(null);
  const [sessionLoading, setSessionLoading] = useState(true);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const sessionPromiseRef = useRef<Promise<GuestSessionMeta | null> | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const ensureSession = useCallback(async (): Promise<GuestSessionMeta | null> => {
    if (session) return session;
    if (sessionPromiseRef.current) return sessionPromiseRef.current;

    const p = aiClient
      .initFreeTrialSession()
      .then((res) => {
        const meta: GuestSessionMeta = {
          guestId: res.guestId,
          ipTag: res.ipTag,
          unlimited: res.unlimited,
          maxUploadMb: res.maxUploadMb,
        };
        setSession(meta);
        setSessionError(null);
        setSessionLoading(false);
        return meta;
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : '免登录体验暂不可用';
        setSessionError(msg);
        setSessionLoading(false);
        return null;
      })
      .finally(() => {
        sessionPromiseRef.current = null;
      });

    sessionPromiseRef.current = p;
    return p;
  }, [session]);

  useEffect(() => {
    void ensureSession();
  }, [ensureSession]);

  const handleOpenFile = useCallback(
    async (blob: Blob, name: string) => {
      const meta = await ensureSession();
      if (!meta) {
        addToast('error', sessionError || '免登录体验暂不可用，请登录后使用');
        return;
      }
      const maxBytes = (meta.maxUploadMb || 20) * 1024 * 1024;
      if (blob.size > maxBytes) {
        addToast('error', `单张体验图片不能超过 ${meta.maxUploadMb || 20} MB`);
        return;
      }
      await openFreeTrialPhoto({ blob, name: name || 'photo.jpg' });
    },
    [ensureSession, openFreeTrialPhoto, addToast, sessionError]
  );

  const handlePickClick = async () => {
    if (importing || sessionError) return;
    platform.haptic('light');
    // Use hidden input directly on web so single-file picker works reliably with tests & browsers
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
      fileInputRef.current.click();
      return;
    }
    const picked = await platform.pickImages({ multiple: false, source: 'gallery' });
    if (picked.length > 0) {
      await handleOpenFile(picked[0].blob, picked[0].name);
    }
  };

  const handleInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await handleOpenFile(file, file.name);
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (importing || sessionError) return;
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      addToast('warning', '请拖入 JPG、PNG 或 WebP 格式的照片');
      return;
    }
    await handleOpenFile(file, file.name);
  };

  return (
    <div
      data-testid="free-trial-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        data-testid="free-trial-file-input"
        onChange={(e) => void handleInputChange(e)}
        className="hidden"
      />

      <div className="flex-1 overflow-y-auto pt-[env(safe-area-inset-top)] pb-[max(28px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[720px] px-5">
          {/* Header */}
          <header className="h-[60px] flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <BrandLogo size={32} interactive />
              <span className="text-[16px] font-light tracking-[0.14em] text-[#F4F5F7]">
                曦微
              </span>
              <span className="px-2 py-0.5 rounded-full bg-[#FF8A65]/15 border border-[#FF8A65]/30 text-[11px] font-medium text-[#FFB199]">
                免登录体验
              </span>
            </div>

            <a
              href="/"
              data-testid="free-trial-login-link"
              className="h-[36px] px-3.5 rounded-full bg-[#191B21] border border-white/[0.08] flex items-center gap-1.5 text-[13px] text-[#E4E7EE] hover:border-white/[0.18] active:bg-white/10 transition-colors"
            >
              <LogIn className="w-3.5 h-3.5 text-[#FF8A65]" />
              <span>账号登录</span>
            </a>
          </header>

          {/* Hero */}
          <section className="pt-4 pb-5">
            <h1 className="text-[26px] leading-[1.25] font-semibold tracking-tight text-white mb-2">
              即刻体验 AI 人像精修
            </h1>
            <p className="text-[13px] leading-relaxed text-[#8E94A3]">
              无需注册或新建项目，导入单张照片即可在线体验全套 AI 一键精修、人像美颜、发丝抠图、消除笔与原画质导出。
            </p>
          </section>

          {/* Error state when disabled */}
          {sessionError && (
            <div
              data-testid="free-trial-error"
              className="mb-5 rounded-2xl bg-[#F87171]/10 border border-[#F87171]/30 p-4 flex items-start gap-3 text-[13px] text-[#FCA5A5]"
            >
              <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
              <div className="flex-1 space-y-2">
                <p>{sessionError}</p>
                <a
                  href="/"
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[12px] font-semibold"
                >
                  前往账号登录
                </a>
              </div>
            </div>
          )}

          {/* Single-photo dropzone / picker */}
          <div
            data-testid="free-trial-dropzone"
            onDragOver={(e) => {
              e.preventDefault();
              if (!dragging) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => void handleDrop(e)}
            className={`rounded-[24px] border-2 border-dashed p-7 sm:p-10 text-center transition-all ${
              dragging
                ? 'border-[#FF8A65] bg-[#FF8A65]/10 scale-[1.01]'
                : 'border-white/[0.12] bg-[#16181D] hover:border-white/[0.22]'
            }`}
          >
            {importing || sessionLoading ? (
              <div className="mx-auto mb-4 flex items-center justify-center">
                <BrandLogo size={56} loading />
              </div>
            ) : (
              <div className="mx-auto w-14 h-14 rounded-2xl bg-[#22252D] border border-white/[0.06] flex items-center justify-center text-[#FF8A65] mb-4">
                {dragging ? <Upload className="w-6 h-6" /> : <ImagePlus className="w-6 h-6" />}
              </div>
            )}

            <h2 className="text-[16px] font-semibold text-white mb-1.5">
              {importing
                ? '正在导入并准备 AI 分析…'
                : sessionLoading
                  ? '正在初始化免登录会话…'
                  : '选择或拖入单张照片'}
            </h2>
            <p className="text-[12px] text-[#7E8594] mb-6">
              支持 JPG / PNG / WebP · 单张最大 {session?.maxUploadMb ?? 20} MB · 免费不限次数
            </p>

            <button
              type="button"
              disabled={importing || sessionLoading || Boolean(sessionError)}
              data-testid="free-trial-pick-btn"
              onClick={() => void handlePickClick()}
              className="mx-auto min-w-[220px] h-[50px] px-7 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold inline-flex items-center justify-center gap-2 shadow-[0_6px_20px_rgba(255,138,101,0.25)] active:scale-[0.98] transition-transform disabled:opacity-50"
            >
              {importing ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <ImagePlus className="w-4 h-4" strokeWidth={2.2} />
              )}
              <span>{importing ? '正在打开编辑器…' : '选择照片立即修图'}</span>
            </button>
          </div>

          {/* Feature highlights */}
          <section className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-6">
            <div className="rounded-2xl bg-[#16181D] border border-white/[0.06] p-4">
              <div className="w-8 h-8 rounded-xl bg-[#FF8A65]/15 text-[#FF8A65] flex items-center justify-center mb-2.5">
                <Sparkles className="w-4 h-4" />
              </div>
              <h3 className="text-[14px] font-medium text-white mb-1">AI 一键精修</h3>
              <p className="text-[12px] leading-relaxed text-[#7E8594]">
                首屏一键联动智能调色与自然美颜，自动识别人脸五官肤质，支持 3D LUT 与预设微调。
              </p>
            </div>

            <div className="rounded-2xl bg-[#16181D] border border-white/[0.06] p-4">
              <div className="w-8 h-8 rounded-xl bg-[#FF8A65]/15 text-[#FF8A65] flex items-center justify-center mb-2.5">
                <Scissors className="w-4 h-4" />
              </div>
              <h3 className="text-[14px] font-medium text-white mb-1">发丝抠图与无痕消除</h3>
              <p className="text-[12px] leading-relaxed text-[#7E8594]">
                背景虚化、纯色/自定义背景替换与 AI 消除笔，单张体验即可完整使用。
              </p>
            </div>

            <div className="rounded-2xl bg-[#16181D] border border-white/[0.06] p-4">
              <div className="w-8 h-8 rounded-xl bg-[#34D399]/15 text-[#34D399] flex items-center justify-center mb-2.5">
                <ShieldCheck className="w-4 h-4" />
              </div>
              <h3 className="text-[14px] font-medium text-white mb-1">会话隔离 · 原图导出</h3>
              <p className="text-[12px] leading-relaxed text-[#7E8594]">
                按访客会话隔离临时缓存，不建云端项目；需要多图批量归档时可随时登录账号。
              </p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
