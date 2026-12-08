import React, { useEffect } from 'react';
import { Camera, Clock, ImagePlus, Loader2, MoreHorizontal, Settings, Trash2 } from 'lucide-react';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { BottomSheet } from '../../ui';
import { SettingsSheet } from './SettingsSheet';

function formatDate(ts: number): string {
  const d = new Date(ts);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

export const HomeScreen: React.FC = () => {
  const library = useEditorStore((s) => s.library);
  const libraryLoaded = useEditorStore((s) => s.libraryLoaded);
  const importing = useEditorStore((s) => s.importing);
  const loadLibrary = useEditorStore((s) => s.loadLibrary);
  const importPhotos = useEditorStore((s) => s.importPhotos);
  const openPhoto = useEditorStore((s) => s.openPhoto);
  const deletePhoto = useEditorStore((s) => s.deletePhoto);
  const openSheet = useEditorStore((s) => s.openSheet);
  const closeSheet = useEditorStore((s) => s.closeSheet);
  const sheets = useEditorStore((s) => s.sheets);
  const photoActionTargetId = useEditorStore((s) => s.photoActionTargetId);
  const addToast = useEditorStore((s) => s.addToast);

  useEffect(() => {
    if (!libraryLoaded) {
      void loadLibrary();
    }
  }, [libraryLoaded, loadLibrary]);

  const handleImportGallery = async () => {
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: true, source: 'gallery' });
    if (picked.length > 0) {
      await importPhotos(picked);
    }
  };

  const handleOpenCamera = async () => {
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: false, source: 'camera' });
    if (picked.length > 0) {
      await importPhotos(picked);
    }
  };

  const handleOpenRecent = () => {
    platform.haptic('light');
    if (library.length > 0) {
      void openPhoto(library[0].record.id);
    } else {
      addToast('info', '还没有最近编辑的照片，先导入一张吧');
    }
  };

  const targetPhoto = photoActionTargetId
    ? library.find((item) => item.record.id === photoActionTargetId)
    : null;

  return (
    <div
      data-testid="home-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      <div className="flex-1 overflow-y-auto pt-[env(safe-area-inset-top)] pb-[max(24px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[720px] px-5">
          {/* Header */}
          <header className="h-[56px] flex items-center justify-between">
            <span className="text-[16px] font-light tracking-[0.14em] text-[#F4F5F7]">
              曦微
            </span>
            <button
              type="button"
              aria-label="设置"
              data-testid="home-settings-btn"
              onClick={() => {
                platform.haptic('light');
                openSheet('settings');
              }}
              className="w-[44px] h-[44px] -mr-2 flex items-center justify-center rounded-full text-[#D6DAE3] active:bg-white/10"
            >
              <Settings className="w-[22px] h-[22px]" strokeWidth={1.6} />
            </button>
          </header>

          {/* Hero */}
          <section className="pt-3 pb-5">
            <h1 className="text-[24px] leading-[1.25] font-semibold tracking-tight text-white mb-5">
              让每张人像更好看
            </h1>

            {/* Primary CTA */}
            <button
              type="button"
              disabled={importing}
              data-testid="home-import-btn"
              onClick={() => void handleImportGallery()}
              className="w-full h-[54px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[16px] font-semibold flex items-center justify-center gap-2.5 shadow-[0_6px_20px_rgba(255,138,101,0.25)] active:scale-[0.99] transition-transform disabled:opacity-60"
            >
              {importing ? (
                <Loader2 className="w-5 h-5 animate-spin" />
              ) : (
                <ImagePlus className="w-5 h-5" strokeWidth={2} />
              )}
              <span>{importing ? '正在导入…' : '导入照片'}</span>
            </button>

            {/* Secondary action pills */}
            <div className="mt-3 grid grid-cols-2 gap-3">
              <button
                type="button"
                disabled={importing}
                data-testid="home-camera-btn"
                onClick={() => void handleOpenCamera()}
                className="h-[44px] rounded-full bg-[#1C1E24] border border-white/[0.06] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
              >
                <Camera className="w-4 h-4 text-[#A1A6B3]" strokeWidth={1.8} />
                <span>相机</span>
              </button>
              <button
                type="button"
                data-testid="home-recent-btn"
                onClick={handleOpenRecent}
                className="h-[44px] rounded-full bg-[#24272F] border border-white/[0.08] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
              >
                <Clock className="w-4 h-4 text-[#A1A6B3]" strokeWidth={1.8} />
                <span>最近</span>
              </button>
            </div>
          </section>

          {/* Recent edits */}
          <section className="pt-2 pb-6">
            <div className="flex items-center justify-between mb-3.5">
              <h2 className="text-[16px] font-semibold text-white">最近编辑</h2>
              {library.length > 0 && (
                <span className="text-[12px] text-[#7E8594] tabular-nums">
                  {library.length} 张
                </span>
              )}
            </div>

            {library.length === 0 ? (
              <div
                data-testid="home-empty-state"
                className="rounded-2xl bg-[#16181D] border border-white/[0.06] px-6 py-10 flex flex-col items-center text-center gap-2.5"
              >
                <div className="w-12 h-12 rounded-full bg-[#22252D] flex items-center justify-center text-[#FF8A65]">
                  <ImagePlus className="w-5 h-5" />
                </div>
                <p className="text-[14px] text-[#D2D6E0] font-medium">暂无最近编辑</p>
                <p className="text-[12px] text-[#7E8594] max-w-[240px]">
                  导入一张人像照片开始调色与美颜，进度会自动保存在本地
                </p>
              </div>
            ) : (
              <div
                data-testid="home-recent-grid"
                className="grid grid-cols-2 sm:grid-cols-3 gap-3.5"
              >
                {library.map(({ record, thumbUrl }) => (
                  <div key={record.id} className="flex flex-col gap-1.5">
                    <div className="relative aspect-square rounded-[18px] overflow-hidden bg-[#1A1C20] border border-white/[0.06]">
                      <button
                        type="button"
                        data-testid={`recent-card-${record.id}`}
                        onClick={() => {
                          platform.haptic('light');
                          void openPhoto(record.id);
                        }}
                        className="w-full h-full block active:opacity-85"
                      >
                        {thumbUrl ? (
                          <img
                            src={thumbUrl}
                            alt={record.name}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <div className="w-full h-full bg-[#1F2229]" />
                        )}
                      </button>

                      {/* Action button (delete / details) */}
                      <button
                        type="button"
                        aria-label="更多操作"
                        data-testid={`recent-menu-${record.id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          platform.haptic('light');
                          openSheet('photoActions', record.id);
                        }}
                        className="absolute top-1.5 right-1.5 w-[36px] h-[36px] rounded-full bg-black/50 backdrop-blur-sm text-white/90 flex items-center justify-center active:bg-black/75"
                      >
                        <MoreHorizontal className="w-4 h-4" />
                      </button>
                    </div>
                    <span className="text-[12px] text-[#7E8594] tabular-nums px-0.5 truncate">
                      {formatDate(record.updatedAt)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>

      <SettingsSheet />

      {/* Photo actions sheet */}
      <BottomSheet
        open={sheets.includes('photoActions') && Boolean(targetPhoto)}
        title={targetPhoto?.record.name ?? '照片操作'}
        onClose={() => closeSheet('photoActions')}
        testId="photo-actions-sheet"
      >
        {targetPhoto && (
          <div className="space-y-3 pb-2">
            <div className="text-[12px] text-[#8E94A3] tabular-nums">
              {targetPhoto.record.width} × {targetPhoto.record.height} · 更新于{' '}
              {formatDate(targetPhoto.record.updatedAt)}
            </div>
            <button
              type="button"
              data-testid="photo-action-open"
              onClick={() => {
                closeSheet('photoActions');
                void openPhoto(targetPhoto.record.id);
              }}
              className="w-full min-h-[48px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold active:opacity-90"
            >
              继续编辑
            </button>
            <button
              type="button"
              data-testid="photo-action-delete"
              onClick={() => {
                closeSheet('photoActions');
                void deletePhoto(targetPhoto.record.id);
              }}
              className="w-full min-h-[48px] rounded-full bg-[#262930] text-[#F87171] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
            >
              <Trash2 className="w-4 h-4" />
              <span>从最近编辑中删除</span>
            </button>
          </div>
        )}
      </BottomSheet>
    </div>
  );
};
