import React, { useEffect, useMemo, useState } from 'react';
import { Check, Copy, Layers, Sparkles, X } from 'lucide-react';
import type { PhotoItem, SyncScopes } from '../../types/recipe';

export interface BatchSyncModalProps {
  open: boolean;
  onClose: () => void;
  photos: PhotoItem[];
  activePhoto: PhotoItem | null;
  selectedPhotoIds: string[];
  onSync: (targetIds: string[], scopes: SyncScopes) => void;
}

const SCOPE_ITEMS: Array<{
  key: keyof SyncScopes;
  label: string;
  desc: string;
}> = [
  { key: 'color', label: '色彩与光影调节', desc: '白平衡、曝光影调、曲线、HSL、三色轮、细节与暗角' },
  { key: 'presetLut', label: '预设、3D LUT 与 AI 追色', desc: '风格预设、LUT 强度与追色参考 LUT' },
  { key: 'portrait', label: '人像祛瑕、磨皮与 3D 液化', desc: '祛斑痘纹路、中性灰磨皮、肤色调节、五官液化、亮眼美牙' },
  { key: 'makeupHair', label: '精致妆容与头发美化', desc: '口红、腮红、修容高光、眼妆、高颅顶与发丝光泽' },
  { key: 'body', label: '全身美型参数', desc: '一键美型、长腿瘦腰、小头天鹅颈与背景防畸变开关' },
  { key: 'clothingBg', label: '服装整理、背景替换与补光', desc: '祛褶皱、纯色背景精修、抠图换底、虚化与立体补光' },
  { key: 'crop', label: '裁剪、旋转与几何矫正', desc: '裁剪比例、旋转角度、水平/垂直翻转与畸变' },
];

export const BatchSyncModal: React.FC<BatchSyncModalProps> = ({
  open,
  onClose,
  photos,
  activePhoto,
  selectedPhotoIds,
  onSync,
}) => {
  const [scopes, setScopes] = useState<SyncScopes>({
    color: true,
    presetLut: true,
    portrait: true,
    makeupHair: true,
    body: true,
    clothingBg: true,
    crop: false,
  });

  const [targetMode, setTargetMode] = useState<'all' | 'selected'>('all');
  const [manualPickedIds, setManualPickedIds] = useState<string[]>([]);

  const otherPhotos = useMemo(
    () => photos.filter((p) => p.id !== activePhoto?.id),
    [photos, activePhoto?.id]
  );

  useEffect(() => {
    if (!open) return;
    const preselected = selectedPhotoIds.filter((id) => id !== activePhoto?.id);
    if (preselected.length > 0) {
      setTargetMode('selected');
      setManualPickedIds(preselected);
    } else {
      setTargetMode('all');
      setManualPickedIds(otherPhotos.map((p) => p.id));
    }
  }, [open, selectedPhotoIds, activePhoto?.id, otherPhotos]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open || !activePhoto) return null;

  const targetIds =
    targetMode === 'all'
      ? otherPhotos.map((p) => p.id)
      : manualPickedIds.filter((id) => otherPhotos.some((p) => p.id === id));

  const selectedScopeCount = Object.values(scopes).filter(Boolean).length;

  const toggleScope = (key: keyof SyncScopes) => {
    setScopes((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const setAllScopes = (checked: boolean) => {
    setScopes({
      color: checked,
      presetLut: checked,
      portrait: checked,
      makeupHair: checked,
      body: checked,
      clothingBg: checked,
      crop: checked,
    });
  };

  const toggleManualPhoto = (id: string) => {
    setManualPickedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleConfirm = () => {
    if (targetIds.length === 0 || selectedScopeCount === 0) return;
    onSync(targetIds, scopes);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onClick={onClose}
      data-testid="batch-sync-modal"
    >
      <div
        className="w-full max-w-[560px] rounded-xl bg-[#191B1F] border border-white/10 shadow-[0_24px_64px_rgba(0,0,0,0.78)] overflow-hidden flex flex-col max-h-[86vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.08] bg-[#1E2026]">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-[#F5A623]/15 border border-[#F5A623]/30 flex items-center justify-center text-[#F5A623]">
              <Copy className="w-3.5 h-3.5" />
            </div>
            <div>
              <h2 className="text-[13.5px] font-semibold text-[#ECEEF2]">批量同步修图参数</h2>
              <p className="text-[11px] text-[#7D8594]">
                来源照片：<span className="text-[#D4D8E1]">{activePhoto.name}</span>
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭批量同步弹窗"
            className="p-1.5 rounded-md text-[#8D94A2] hover:text-white hover:bg-white/[0.08] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-4 overflow-y-auto flex flex-col gap-4">
          {/* Scope checkboxes */}
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-[11.5px] font-medium text-[#D1D6E0] flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-[#F5A623]" />
                选择要同步的参数维度（已选 {selectedScopeCount}/{SCOPE_ITEMS.length}）
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setAllScopes(true)}
                  className="text-[11px] text-[#F5A623] hover:text-[#FFB84D] cursor-pointer"
                >
                  全选
                </button>
                <span className="text-white/15">|</span>
                <button
                  type="button"
                  onClick={() => setAllScopes(false)}
                  className="text-[11px] text-[#8D94A2] hover:text-white cursor-pointer"
                >
                  清空
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-1.5">
              {SCOPE_ITEMS.map((item) => {
                const checked = scopes[item.key];
                return (
                  <button
                    key={item.key}
                    type="button"
                    data-testid={`sync-scope-${item.key}`}
                    onClick={() => toggleScope(item.key)}
                    className={`flex items-start gap-2.5 px-3 py-2 rounded-lg border text-left transition-colors cursor-pointer ${
                      checked
                        ? 'bg-[#F5A623]/[0.08] border-[#F5A623]/35'
                        : 'bg-[#14161A] border-white/[0.06] hover:border-white/15'
                    }`}
                  >
                    <span
                      className={`mt-0.5 w-4 h-4 rounded flex items-center justify-center shrink-0 border transition-colors ${
                        checked
                          ? 'bg-[#F5A623] border-[#F5A623] text-[#111214]'
                          : 'bg-[#1F2228] border-white/20'
                      }`}
                    >
                      {checked && <Check className="w-3 h-3 stroke-[3]" />}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[12px] font-medium text-[#ECEEF2] leading-tight">
                        {item.label}
                      </div>
                      <div className="text-[10.5px] text-[#7D8594] mt-0.5 leading-snug">
                        {item.desc}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Target range */}
          <div className="flex flex-col gap-2">
            <span className="text-[11.5px] font-medium text-[#D1D6E0]">同步目标范围</span>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="sync-target-all"
                onClick={() => setTargetMode('all')}
                className={`px-3 py-2 rounded-lg border text-left transition-colors cursor-pointer ${
                  targetMode === 'all'
                    ? 'bg-[#F5A623]/12 border-[#F5A623]/45 text-[#ECEEF2]'
                    : 'bg-[#14161A] border-white/[0.07] text-[#9BA1AE] hover:border-white/15'
                }`}
              >
                <div className="text-[12px] font-medium">项目全部其他照片</div>
                <div className="text-[10.5px] text-[#7D8594] tabular-nums mt-0.5">
                  共 {otherPhotos.length} 张照片
                </div>
              </button>
              <button
                type="button"
                data-testid="sync-target-selected"
                onClick={() => setTargetMode('selected')}
                className={`px-3 py-2 rounded-lg border text-left transition-colors cursor-pointer ${
                  targetMode === 'selected'
                    ? 'bg-[#F5A623]/12 border-[#F5A623]/45 text-[#ECEEF2]'
                    : 'bg-[#14161A] border-white/[0.07] text-[#9BA1AE] hover:border-white/15'
                }`}
              >
                <div className="text-[12px] font-medium">指定选中照片</div>
                <div className="text-[10.5px] text-[#7D8594] tabular-nums mt-0.5">
                  已勾选 {manualPickedIds.length} 张
                </div>
              </button>
            </div>

            {targetMode === 'selected' && otherPhotos.length > 0 && (
              <div className="grid grid-cols-2 gap-1.5 max-h-[128px] overflow-y-auto p-2 rounded-lg bg-[#131519] border border-white/[0.06]">
                {otherPhotos.map((p) => {
                  const picked = manualPickedIds.includes(p.id);
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => toggleManualPhoto(p.id)}
                      className={`flex items-center gap-2 p-1.5 rounded-md border text-left transition-colors cursor-pointer ${
                        picked
                          ? 'bg-[#252932] border-[#F5A623]/45 text-[#ECEEF2]'
                          : 'bg-[#1A1C21] border-white/[0.05] text-[#8D94A2] hover:border-white/15'
                      }`}
                    >
                      <img
                        src={p.thumbnailUrl || p.originalUrl}
                        alt={p.name}
                        className="w-7 h-7 rounded object-cover shrink-0 bg-[#111214]"
                      />
                      <span className="text-[11px] truncate flex-1">{p.name}</span>
                      {picked && <Check className="w-3.5 h-3.5 text-[#F5A623] shrink-0" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-4 py-3 border-t border-white/[0.08] bg-[#16181C]">
          <span className="text-[11px] text-[#7D8594] tabular-nums">
            将为 <strong className="text-[#F5A623]">{targetIds.length}</strong> 张目标照片同步{' '}
            <strong className="text-[#ECEEF2]">{selectedScopeCount}</strong> 项参数
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-1.5 rounded-md bg-[#23262C] hover:bg-[#2F343D] text-[12px] text-[#C9CED8] transition-colors cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="confirm-batch-sync-btn"
              disabled={targetIds.length === 0 || selectedScopeCount === 0}
              onClick={handleConfirm}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-[#F5A623] hover:bg-[#FFB84D] disabled:opacity-40 text-[12px] font-semibold text-[#111214] transition-colors cursor-pointer shadow-[0_2px_10px_rgba(245,166,35,0.28)]"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>立即同步</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default BatchSyncModal;
