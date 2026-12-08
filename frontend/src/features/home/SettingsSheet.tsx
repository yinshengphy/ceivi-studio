import React, { useEffect, useState } from 'react';
import { CheckCircle2, Loader2, RefreshCw, WifiOff } from 'lucide-react';
import { getBuildApiBase } from '../../api/config';
import { computeProxyLongEdge, detectDeviceClass, getMaxTextureSize, platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { BottomSheet } from '../../ui';

export const SettingsSheet: React.FC = () => {
  const open = useEditorStore((s) => s.sheets.includes('settings'));
  const closeSheet = useEditorStore((s) => s.closeSheet);
  const apiBase = useEditorStore((s) => s.apiBase);
  const backendStatus = useEditorStore((s) => s.backendStatus);
  const backendInfo = useEditorStore((s) => s.backendInfo);
  const serverFeatures = useEditorStore((s) => s.serverFeatures);
  const updateApiBase = useEditorStore((s) => s.updateApiBase);
  const addToast = useEditorStore((s) => s.addToast);

  const [draftUrl, setDraftUrl] = useState(apiBase);
  const [testing, setTesting] = useState(false);

  useEffect(() => {
    if (open) setDraftUrl(apiBase);
  }, [open, apiBase]);

  const handleSaveAndTest = async (e: React.FormEvent) => {
    e.preventDefault();
    setTesting(true);
    const trimmed = draftUrl.trim();
    const ok = await updateApiBase(trimmed === '' ? null : trimmed);
    setTesting(false);
    addToast(ok ? 'success' : 'warning', ok ? '服务器连接成功' : '已保存地址，但暂无法连接服务器');
  };

  const handleResetDefault = async () => {
    const def = getBuildApiBase();
    setDraftUrl(def);
    setTesting(true);
    await updateApiBase(null);
    setTesting(false);
    addToast('info', '已恢复默认服务器地址');
  };

  const deviceClass = detectDeviceClass();
  const proxyEdge = computeProxyLongEdge(deviceClass, getMaxTextureSize());

  return (
    <BottomSheet
      open={open}
      title="设置"
      onClose={() => closeSheet('settings')}
      testId="settings-sheet"
    >
      <div className="space-y-5 pb-3">
        {/* Server connection */}
        <form onSubmit={handleSaveAndTest} className="space-y-3">
          <div className="flex items-center justify-between">
            <label htmlFor="api-base-input" className="text-[14px] font-medium text-[#F4F5F7]">
              AI 服务器地址
            </label>
            <span className="inline-flex items-center gap-1.5 text-[12px]">
              {backendStatus === 'checking' || testing ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 text-[#FF8A65] animate-spin" />
                  <span className="text-[#A1A6B3]">检测中</span>
                </>
              ) : backendStatus === 'online' ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#4ADE80]" />
                  <span className="text-[#4ADE80]">
                    在线{backendInfo?.version ? ` · v${backendInfo.version}` : ''}
                  </span>
                </>
              ) : (
                <>
                  <WifiOff className="w-3.5 h-3.5 text-[#F87171]" />
                  <span className="text-[#F87171]">未连接</span>
                </>
              )}
            </span>
          </div>

          <input
            id="api-base-input"
            type="url"
            inputMode="url"
            autoCapitalize="none"
            autoCorrect="off"
            value={draftUrl}
            onChange={(e) => setDraftUrl(e.target.value)}
            placeholder="留空默认同源（如 https://your-server.example）"
            className="w-full h-[46px] px-4 rounded-xl bg-[#111317] border border-white/12 text-[14px] text-white placeholder:text-[#6C7280] focus:outline-none focus:border-[#FF8A65]"
          />

          <div className="flex items-center gap-2.5">
            <button
              type="submit"
              disabled={testing}
              data-testid="settings-save-btn"
              className="flex-1 min-h-[44px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center gap-2 active:opacity-90 disabled:opacity-50"
            >
              {testing ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
              <span>保存并测试连接</span>
            </button>
            <button
              type="button"
              onClick={() => void handleResetDefault()}
              className="min-h-[44px] px-4 rounded-full bg-[#262930] text-[#D2D6E0] text-[14px] font-medium active:bg-white/10"
            >
              恢复默认
            </button>
          </div>
        </form>

        {/* Server capability summary */}
        <div className="rounded-2xl bg-[#13151A] border border-white/[0.06] divide-y divide-white/[0.06]">
          <div className="px-4 py-3 flex items-center justify-between text-[14px]">
            <span className="text-[#A1A6B3]">智能祛瑕 · 深度</span>
            <span className={serverFeatures.deepRetouch ? 'text-[#4ADE80]' : 'text-[#8E94A3]'}>
              {serverFeatures.deepRetouch ? '已就绪' : '未启用'}
            </span>
          </div>
          <div className="px-4 py-3 flex items-center justify-between text-[14px]">
            <span className="text-[#A1A6B3]">编辑代理精度</span>
            <span className="text-[#F4F5F7] tabular-nums">{proxyEdge} px</span>
          </div>
          <div className="px-4 py-3 flex items-center justify-between text-[14px]">
            <span className="text-[#A1A6B3]">运行环境</span>
            <span className="text-[#F4F5F7]">
              {platform.name === 'capacitor' ? 'Android App' : 'Mobile Web'}
            </span>
          </div>
        </div>

        {/* About */}
        <div className="rounded-2xl bg-[#13151A] border border-white/[0.06] px-4 py-3.5 space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-[14px] font-medium text-white">关于曦微</span>
            <span className="text-[12px] text-[#8E94A3] tabular-nums">v3.0.0</span>
          </div>
          <p className="text-[12px] text-[#8E94A3] leading-relaxed">
            曦微影像 · 移动优先 AI 人像精修工作室。实时 WebGL2 调色与人像美颜引擎，所有编辑均无损保存在本地，导出时以全分辨率渲染。
          </p>
        </div>
      </div>
    </BottomSheet>
  );
};
