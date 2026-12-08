import React, { useState } from 'react';
import { Eye, EyeOff, Loader2, Lock, Sparkles, User } from 'lucide-react';
import { useAuthStore } from '../../store/useAuthStore';

export const LoginScreen: React.FC = () => {
  const login = useAuthStore((s) => s.login);
  const submitting = useAuthStore((s) => s.submitting);
  const error = useAuthStore((s) => s.error);
  const clearError = useAuthStore((s) => s.clearError);

  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!username.trim() || !password) return;
    await login(username, password);
  };

  return (
    <div
      data-testid="login-screen"
      className="min-h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col items-center justify-center px-5 py-8 pt-[max(32px,env(safe-area-inset-top))] pb-[max(32px,env(safe-area-inset-bottom))]"
    >
      <div className="w-full max-w-[400px]">
        {/* Brand header */}
        <div className="flex flex-col items-center text-center mb-8">
          <div className="w-12 h-12 rounded-2xl bg-[#FF8A65]/15 border border-[#FF8A65]/30 flex items-center justify-center text-[#FF8A65] mb-4 shadow-[0_8px_28px_rgba(255,138,101,0.16)]">
            <Sparkles className="w-6 h-6" strokeWidth={1.8} />
          </div>
          <span className="text-[20px] font-light tracking-[0.2em] text-white">曦微影像</span>
          <p className="mt-2 text-[13px] text-[#8E94A3]">
            个人专属人像修图空间 · 登录继续您的项目
          </p>
        </div>

        {/* Login card */}
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="rounded-[24px] bg-[#16181D] border border-white/[0.07] p-6 shadow-[0_18px_48px_rgba(0,0,0,0.45)] space-y-4"
        >
          <div>
            <label htmlFor="login-username" className="block text-[12px] text-[#A1A6B3] mb-1.5 px-1">
              账号
            </label>
            <div className="relative">
              <User className="w-4 h-4 text-[#7E8594] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                id="login-username"
                data-testid="login-username"
                type="text"
                autoComplete="username"
                autoCapitalize="none"
                autoCorrect="off"
                placeholder="请输入用户名"
                value={username}
                onChange={(e) => {
                  if (error) clearError();
                  setUsername(e.target.value);
                }}
                disabled={submitting}
                className="w-full h-[48px] pl-10 pr-4 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[15px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70 transition-colors"
              />
            </div>
          </div>

          <div>
            <label htmlFor="login-password" className="block text-[12px] text-[#A1A6B3] mb-1.5 px-1">
              密码
            </label>
            <div className="relative">
              <Lock className="w-4 h-4 text-[#7E8594] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                id="login-password"
                data-testid="login-password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="current-password"
                placeholder="请输入密码"
                value={password}
                onChange={(e) => {
                  if (error) clearError();
                  setPassword(e.target.value);
                }}
                disabled={submitting}
                className="w-full h-[48px] pl-10 pr-11 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[15px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70 transition-colors"
              />
              <button
                type="button"
                aria-label={showPassword ? '隐藏密码' : '显示密码'}
                onClick={() => setShowPassword((v) => !v)}
                className="absolute right-2 top-1/2 -translate-y-1/2 w-8 h-8 flex items-center justify-center text-[#7E8594] hover:text-white rounded-lg"
              >
                {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {error && (
            <div
              data-testid="login-error"
              role="alert"
              className="rounded-xl bg-[#F87171]/12 border border-[#F87171]/30 px-3.5 py-2.5 text-[13px] text-[#FCA5A5]"
            >
              {error}
            </div>
          )}

          <button
            type="submit"
            data-testid="login-submit"
            disabled={submitting || !username.trim() || !password}
            className="w-full h-[50px] mt-1 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold flex items-center justify-center gap-2 shadow-[0_6px_20px_rgba(255,138,101,0.25)] active:scale-[0.99] transition-transform disabled:opacity-50"
          >
            {submitting && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>{submitting ? '正在登录…' : '登录'}</span>
          </button>
        </form>

        <p className="mt-5 text-center text-[12px] text-[#6E7483] leading-relaxed">
          账号仅由管理员在后台创建，各账号项目与图片数据完全隔离。
          <br />
          如需开通账号或重置密码，请联系管理员。
        </p>
      </div>
    </div>
  );
};
