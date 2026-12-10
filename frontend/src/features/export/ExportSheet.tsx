import React, { useMemo, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { exportPhotoWithMetadata } from '../../engine/exporter';
import { outputSize } from '../../lib/geometry';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import type { ExportFormat } from '../../types/recipe';
import { BottomSheet, SegmentedControl, Slider } from '../../ui';
import { composeRenderRecipe } from '../presets/compose';

type SizeChoice = 'original' | '2k' | '1080p';

const SIZE_MAX_EDGE: Record<SizeChoice, number> = {
  original: 0,
  '2k': 2048,
  '1080p': 1080,
};

export const ExportSheet: React.FC = () => {
  const open = useEditorStore((s) => s.sheets.includes('export'));
  const closeSheet = useEditorStore((s) => s.closeSheet);
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const getActiveOriginalBlob = useEditorStore((s) => s.getActiveOriginalBlob);
  const addToast = useEditorStore((s) => s.addToast);

  const [sizeChoice, setSizeChoice] = useState<SizeChoice>('original');
  const [format, setFormat] = useState<ExportFormat>('jpeg');
  const [quality, setQuality] = useState<number>(95);
  const [exporting, setExporting] = useState<null | 'save' | 'share'>(null);

  const origDims = useMemo(() => {
    if (!activePhoto) return { w: 0, h: 0 };
    return outputSize(recipe.geometry, activePhoto.width, activePhoto.height, false);
  }, [activePhoto, recipe.geometry]);

  const runExport = async (action: 'save' | 'share') => {
    if (!activePhoto || exporting) return;
    setExporting(action);
    try {
      const originalBlob = await getActiveOriginalBlob();
      if (sizeChoice === 'original' && !originalBlob) {
        throw new Error('原图暂不可用，请重新打开照片后再导出');
      }
      const renderRecipe = composeRenderRecipe(recipe, activePhoto.stats);
      const res = await exportPhotoWithMetadata(
        {
          originalUrl: activePhoto.proxyUrl,
          originalBlob,
          name: activePhoto.name,
        },
        renderRecipe,
        activePhoto.aiAssets,
        {
          format,
          quality,
          maxEdge: SIZE_MAX_EDGE[sizeChoice],
          scope: 'active',
          watermarkEnabled: false,
          watermarkText: '',
          watermarkOpacity: 40,
        }
      );

      if (action === 'share') {
        const shareResult = await platform.shareImage(res.blob, res.filename, activePhoto.name);
        if (shareResult === 'shared') {
          platform.haptic('success');
          addToast('success', '已调起系统分享');
          closeSheet('export');
        } else if (shareResult === 'unsupported') {
          await platform.saveImage(res.blob, res.filename);
          platform.haptic('success');
          addToast('info', '当前环境不支持系统分享，已为您保存图片');
          closeSheet('export');
        }
      } else {
        const saveRes = await platform.saveImage(res.blob, res.filename);
        platform.haptic('success');
        const capNote = res.capped ? '（已适配设备安全分辨率）' : '';
        addToast(
          'success',
          `${saveRes === 'saved' ? '已保存到相册' : '已导出图片'} · ${res.width}×${res.height}${capNote}`
        );
        closeSheet('export');
      }
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : '导出失败，请重试');
    } finally {
      setExporting(null);
    }
  };

  return (
    <BottomSheet
      open={open}
      title="导出照片"
      onClose={() => closeSheet('export')}
      testId="export-sheet"
    >
      <div className="space-y-5 pb-2">
        {/* Size selector */}
        <div className="flex items-center gap-4">
          <span className="shrink-0 w-[44px] text-[14px] text-[#F4F5F7] font-medium">尺寸</span>
          <SegmentedControl
            value={sizeChoice}
            onChange={setSizeChoice}
            options={[
              {
                value: 'original',
                label: '原图',
                sublabel: origDims.w > 0 ? `${origDims.w}×${origDims.h}` : undefined,
              },
              { value: '2k', label: '2K' },
              { value: '1080p', label: '1080P' },
            ]}
            className="flex-1"
            testId="export-size-switch"
          />
        </div>

        {/* Format selector */}
        <div className="flex items-center gap-4">
          <span className="shrink-0 w-[44px] text-[14px] text-[#F4F5F7] font-medium">格式</span>
          <SegmentedControl
            value={format}
            onChange={setFormat}
            options={[
              { value: 'jpeg', label: 'JPG' },
              { value: 'png', label: 'PNG' },
            ]}
            className="flex-1"
            testId="export-format-switch"
          />
        </div>

        {/* Quality slider (JPG only) */}
        <div className={format === 'png' ? 'opacity-40 pointer-events-none' : ''}>
          <Slider
            label={`画质 ${format === 'png' ? '无损' : quality}`}
            value={quality}
            min={50}
            max={100}
            defaultValue={95}
            showRightValue
            formatValue={(v) => (format === 'png' ? '无损' : String(Math.round(v)))}
            onChange={setQuality}
            testId="export-quality-slider"
          />
        </div>

        {/* Action buttons matching export.jpg */}
        <div className="space-y-3 pt-1">
          <button
            type="button"
            disabled={exporting !== null}
            data-testid="export-save-btn"
            onClick={() => void runExport('save')}
            className="w-full h-[52px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[16px] font-semibold flex items-center justify-center gap-2 shadow-[0_6px_18px_rgba(255,138,101,0.28)] active:scale-[0.99] transition-transform disabled:opacity-60"
          >
            {exporting === 'save' && <Loader2 className="w-5 h-5 animate-spin" />}
            <span>{exporting === 'save' ? '正在渲染全分辨率…' : '保存到相册'}</span>
          </button>

          <button
            type="button"
            disabled={exporting !== null}
            data-testid="export-share-btn"
            onClick={() => void runExport('share')}
            className="w-full h-[52px] rounded-full border border-[#FF8A65]/75 bg-transparent text-[#FF8A65] text-[16px] font-medium flex items-center justify-center gap-2 active:bg-[#FF8A65]/10 disabled:opacity-50"
          >
            {exporting === 'share' && <Loader2 className="w-5 h-5 animate-spin" />}
            <span>{exporting === 'share' ? '准备分享…' : '分享'}</span>
          </button>
        </div>
      </div>
    </BottomSheet>
  );
};
