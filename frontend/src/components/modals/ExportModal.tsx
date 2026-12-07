import React, { useEffect, useState } from 'react';
import JSZip from 'jszip';
import {
  CheckCircle2,
  Download,
  FileArchive,
  Image as ImageIcon,
  Loader2,
  Type,
  X,
} from 'lucide-react';
import type { ExportFormat, ExportOptions, PhotoItem } from '../../types/recipe';
import { ProSlider } from '../common/ProSlider';
import { SegmentedControl } from '../common/SegmentedControl';
import { ToggleSwitch } from '../common/ToggleSwitch';

export interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  photos: PhotoItem[];
  activePhoto: PhotoItem | null;
  selectedPhotoIds: string[];
  onRenderPhotoBlob: (photo: PhotoItem, options: ExportOptions) => Promise<Blob>;
  onNotify: (msg: string, type?: 'info' | 'success' | 'warning' | 'error') => void;
}

const FORMAT_EXT: Record<ExportFormat, string> = {
  jpeg: 'jpg',
  png: 'png',
  webp: 'webp',
};

function sanitizeBaseName(name: string): string {
  const withoutExt = name.replace(/\.[^.]+$/, '');
  return withoutExt.replace(/[\\/:*?"<>|]+/g, '_').trim() || 'pixcake_photo';
}

function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 15_000);
}

export const ExportModal: React.FC<ExportModalProps> = ({
  open,
  onClose,
  photos,
  activePhoto,
  selectedPhotoIds,
  onRenderPhotoBlob,
  onNotify,
}) => {
  const [format, setFormat] = useState<ExportFormat>('jpeg');
  const [quality, setQuality] = useState<number>(92);
  const [maxEdge, setMaxEdge] = useState<number>(0);
  const [scope, setScope] = useState<'active' | 'selected' | 'all'>('active');
  const [watermarkEnabled, setWatermarkEnabled] = useState<boolean>(false);
  const [watermarkText, setWatermarkText] = useState<string>('PixCake Web Studio');
  const [watermarkOpacity, setWatermarkOpacity] = useState<number>(45);
  const [watermarkPosition, setWatermarkPosition] = useState<
    'bottom-right' | 'bottom-left' | 'center'
  >('bottom-right');

  const [exporting, setExporting] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number; currentName: string }>({
    done: 0,
    total: 0,
    currentName: '',
  });

  useEffect(() => {
    if (!open) return;
    setExporting(false);
    setProgress({ done: 0, total: 0, currentName: '' });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !exporting) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, exporting, onClose]);

  if (!open || !activePhoto) return null;

  const targetPhotos: PhotoItem[] =
    scope === 'active'
      ? [activePhoto]
      : scope === 'selected'
      ? photos.filter((p) => selectedPhotoIds.includes(p.id))
      : photos;

  const effectiveTargets = targetPhotos.length > 0 ? targetPhotos : [activePhoto];
  const willZip = effectiveTargets.length > 1;

  const handleExport = async () => {
    if (exporting) return;
    const options: ExportOptions = {
      format,
      quality,
      maxEdge,
      scope,
      watermarkEnabled,
      watermarkText: watermarkText.trim() || 'PixCake Studio',
      watermarkOpacity,
      watermarkPosition,
    };

    setExporting(true);
    setProgress({
      done: 0,
      total: effectiveTargets.length,
      currentName: effectiveTargets[0]?.name ?? '',
    });

    try {
      const ext = FORMAT_EXT[format];

      if (!willZip) {
        const photo = effectiveTargets[0];
        const blob = await onRenderPhotoBlob(photo, options);
        const filename = `${sanitizeBaseName(photo.name)}_pixcake.${ext}`;
        setProgress({ done: 1, total: 1, currentName: photo.name });
        triggerBrowserDownload(blob, filename);
        onNotify(`导出成功：${filename} (${(blob.size / 1024).toFixed(0)} KB)`, 'success');
        onClose();
        return;
      }

      // Batch ZIP packaging via JSZip
      const zip = new JSZip();
      const usedNames = new Set<string>();
      for (let i = 0; i < effectiveTargets.length; i++) {
        const photo = effectiveTargets[i];
        setProgress({
          done: i,
          total: effectiveTargets.length,
          currentName: photo.name,
        });
        const blob = await onRenderPhotoBlob(photo, options);
        let base = sanitizeBaseName(photo.name);
        let candidate = `${base}_pixcake.${ext}`;
        let suffix = 2;
        while (usedNames.has(candidate)) {
          candidate = `${base}_${suffix}_pixcake.${ext}`;
          suffix++;
        }
        usedNames.add(candidate);
        zip.file(candidate, blob);
      }

      setProgress({
        done: effectiveTargets.length,
        total: effectiveTargets.length,
        currentName: '正在打包 ZIP…',
      });
      const zipBlob = await zip.generateAsync({ type: 'blob' });
      const ts = new Date().toISOString().slice(0, 10);
      const zipName = `pixcake_batch_${ts}_${effectiveTargets.length}张.zip`;
      triggerBrowserDownload(zipBlob, zipName);
      onNotify(
        `批量导出完成：共 ${effectiveTargets.length} 张成片 (${(zipBlob.size / 1024 / 1024).toFixed(2)} MB)`,
        'success'
      );
      onClose();
    } catch (err) {
      const msg = err instanceof Error ? err.message : '渲染导出失败';
      onNotify(`导出失败：${msg}`, 'error');
    } finally {
      setExporting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 backdrop-blur-[2px] p-4"
      onClick={() => !exporting && onClose()}
      data-testid="export-modal"
    >
      <div
        className="w-full max-w-[520px] rounded-xl bg-[#191B1F] border border-white/10 shadow-[0_24px_64px_rgba(0,0,0,0.8)] overflow-hidden flex flex-col max-h-[88vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.08] bg-[#1E2026]">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-[#F5A623]/15 border border-[#F5A623]/30 flex items-center justify-center text-[#F5A623]">
              <Download className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-[13.5px] font-semibold text-[#ECEEF2]">导出商业成片</h2>
              <p className="text-[11px] text-[#7D8594]">
                WebGL2 离线高精渲染 · 所见即所得无色差
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={exporting}
            onClick={onClose}
            aria-label="关闭导出弹窗"
            className="p-1.5 rounded-md text-[#8D94A2] hover:text-white hover:bg-white/[0.08] disabled:opacity-40 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-4 overflow-y-auto flex flex-col gap-4">
          {/* Scope */}
          <div className="flex flex-col gap-1.5">
            <span className="text-[11.5px] font-medium text-[#D1D6E0]">导出范围</span>
            <SegmentedControl
              value={scope}
              onChange={(v) => setScope(v)}
              options={[
                { value: 'active', label: '当前照片 (1张)' },
                {
                  value: 'selected',
                  label: `已选照片 (${Math.max(selectedPhotoIds.length, 1)}张)`,
                },
                { value: 'all', label: `全部打包 ZIP (${photos.length}张)` },
              ]}
            />
          </div>

          {/* Format + Quality */}
          <div className="grid grid-cols-1 gap-3 p-3 rounded-lg bg-[#14161A] border border-white/[0.06]">
            <div className="flex items-center justify-between gap-3">
              <span className="text-[11.5px] text-[#C9CED8] flex items-center gap-1.5 whitespace-nowrap">
                <ImageIcon className="w-3.5 h-3.5 text-[#F5A623]" />
                文件格式
              </span>
              <SegmentedControl
                size="xs"
                fullWidth={false}
                value={format}
                onChange={(v) => setFormat(v)}
                options={[
                  { value: 'jpeg', label: 'JPG' },
                  { value: 'png', label: 'PNG 无损' },
                  { value: 'webp', label: 'WebP' },
                ]}
              />
            </div>

            {format !== 'png' ? (
              <ProSlider
                label="图像质量"
                value={quality}
                min={50}
                max={100}
                step={1}
                defaultValue={92}
                unit="%"
                onChange={setQuality}
              />
            ) : (
              <div className="text-[11px] text-[#7D8594]">
                PNG 采用无损压缩编码，完整保留透明通道与高光细节。
              </div>
            )}

            {/* Resolution limit */}
            <div className="flex flex-col gap-1.5 pt-1 border-t border-white/[0.05]">
              <span className="text-[11.5px] text-[#C9CED8]">长边尺寸限制</span>
              <div className="grid grid-cols-4 gap-1.5">
                {[
                  { val: 0, label: '原始尺寸' },
                  { val: 3840, label: '4K (3840)' },
                  { val: 2048, label: '2K (2048)' },
                  { val: 1080, label: '1080p' },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setMaxEdge(opt.val)}
                    className={`py-1.5 rounded-md text-[11px] font-medium whitespace-nowrap border transition-colors cursor-pointer ${
                      maxEdge === opt.val
                        ? 'bg-[#F5A623]/15 border-[#F5A623]/50 text-[#FFB84D]'
                        : 'bg-[#1D2026] border-white/[0.06] text-[#9BA1AE] hover:text-white'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Watermark */}
          <div className="flex flex-col gap-2.5 p-3 rounded-lg bg-[#14161A] border border-white/[0.06]">
            <ToggleSwitch
              checked={watermarkEnabled}
              onChange={setWatermarkEnabled}
              label="添加自定义文字水印"
              description="导出成片时自动绘制半透明摄影师/工作室角标水印"
              testId="export-watermark-toggle"
            />

            {watermarkEnabled && (
              <div className="flex flex-col gap-2.5 pt-2 border-t border-white/[0.06]">
                <div className="flex items-center gap-2">
                  <Type className="w-3.5 h-3.5 text-[#8D94A2] shrink-0" />
                  <input
                    type="text"
                    data-testid="export-watermark-input"
                    value={watermarkText}
                    onChange={(e) => setWatermarkText(e.target.value)}
                    placeholder="输入水印文字，如 © PixCake Studio"
                    className="flex-1 h-[28px] px-2.5 rounded-md bg-[#111214] border border-white/10 focus:border-[#F5A623] text-[11.5px] text-[#ECEEF2] outline-none select-text"
                  />
                </div>

                <ProSlider
                  label="水印透明度"
                  value={watermarkOpacity}
                  min={10}
                  max={100}
                  step={1}
                  defaultValue={45}
                  unit="%"
                  compact
                  onChange={setWatermarkOpacity}
                />

                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] text-[#9BA1AE]">水印位置</span>
                  <SegmentedControl
                    size="xs"
                    fullWidth={false}
                    value={watermarkPosition}
                    onChange={(v) => setWatermarkPosition(v)}
                    options={[
                      { value: 'bottom-right', label: '右下角' },
                      { value: 'bottom-left', label: '左下角' },
                      { value: 'center', label: '居中' },
                    ]}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Progress bar when exporting */}
          {exporting && (
            <div className="p-3 rounded-lg bg-[#1E2128] border border-[#F5A623]/30 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-[11.5px]">
                <span className="text-[#ECEEF2] flex items-center gap-1.5 truncate">
                  <Loader2 className="w-3.5 h-3.5 text-[#F5A623] animate-spin shrink-0" />
                  <span className="truncate">正在渲染：{progress.currentName}</span>
                </span>
                <span className="text-[#F5A623] tabular-nums shrink-0">
                  {progress.done}/{progress.total}
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-white/10 overflow-hidden">
                <div
                  className="h-full bg-[#F5A623] transition-all duration-150"
                  style={{
                    width: `${
                      progress.total > 0
                        ? Math.max(8, Math.round((progress.done / progress.total) * 100))
                        : 10
                    }%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-4 py-3 border-t border-white/[0.08] bg-[#16181C]">
          <div className="flex items-center gap-1.5 text-[11px] text-[#8D94A2]">
            {willZip ? (
              <FileArchive className="w-3.5 h-3.5 text-[#F5A623]" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
            )}
            <span>
              {willZip
                ? `将打包 ${effectiveTargets.length} 张成片为 ZIP 下载`
                : `导出「${activePhoto.name}」为 ${format.toUpperCase()}`}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={exporting}
              onClick={onClose}
              className="px-3.5 py-1.5 rounded-md bg-[#23262C] hover:bg-[#2F343D] disabled:opacity-40 text-[12px] text-[#C9CED8] cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="confirm-export-btn"
              disabled={exporting}
              onClick={handleExport}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-gradient-to-r from-[#F5A623] to-[#FFB84D] hover:brightness-105 disabled:opacity-50 text-[12px] font-semibold text-[#111214] shadow-[0_2px_12px_rgba(245,166,35,0.3)] transition-all cursor-pointer"
            >
              {exporting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Download className="w-3.5 h-3.5 stroke-[2.3]" />
              )}
              <span>{exporting ? '渲染导出中…' : willZip ? '批量导出 ZIP' : '立即导出'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ExportModal;
