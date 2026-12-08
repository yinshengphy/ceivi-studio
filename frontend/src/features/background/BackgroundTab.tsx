import React, { useState } from 'react';
import {
  Aperture,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Palette,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { Slider, ToolChipRow, type ToolChipItem } from '../../ui';
import {
  getPresetBackdropDataUrl,
  PRESET_BACKDROPS,
  SOLID_BG_SWATCHES,
} from './presetBackdrops';

type BgSubPanel = 'original' | 'bokeh' | 'solid' | 'preset' | 'custom';

export const BackgroundTab: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const bg = useEditorStore((s) => s.history.present.bodyBg.background);
  const setBackgroundMode = useEditorStore((s) => s.setBackgroundMode);
  const setBackgroundParam = useEditorStore((s) => s.setBackgroundParam);
  const pickCustomBackground = useEditorStore((s) => s.pickCustomBackground);
  const ensureMatting = useEditorStore((s) => s.ensureMatting);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const [subPanel, setSubPanel] = useState<BgSubPanel>(() => {
    if (bg.mode === 'solid') return 'solid';
    if (bg.mode === 'preset') return 'preset';
    if (bg.mode === 'custom') return 'custom';
    if (bg.bokehBlur > 0) return 'bokeh';
    return 'original';
  });

  const mattingStatus = activePhoto?.mattingStatus ?? 'idle';

  const handleSelectChip = (id: string) => {
    const next = id as BgSubPanel;
    setSubPanel(next);
    if (next === 'original') {
      setBackgroundMode('original', { bokehBlur: 0 });
    } else if (next === 'bokeh') {
      if (bg.bokehBlur <= 0) {
        beginTransaction();
        setBackgroundParam('bokehBlur', 45, false);
        commitTransaction();
      }
    } else if (next === 'solid') {
      setBackgroundMode('solid', { solidColor: bg.solidColor || SOLID_BG_SWATCHES[0].hex });
    } else if (next === 'preset') {
      const targetId = bg.presetBgId ?? PRESET_BACKDROPS[0].id;
      const dataUrl = getPresetBackdropDataUrl(targetId);
      setBackgroundMode('preset', { presetBgId: targetId, customBgUrl: dataUrl });
    } else if (next === 'custom') {
      void pickCustomBackground();
    }
  };

  const chipItems: ToolChipItem[] = [
    {
      id: 'original',
      label: '原背景',
      icon: <ImageIcon className="w-[20px] h-[20px]" strokeWidth={1.75} />,
    },
    {
      id: 'bokeh',
      label: '虚化',
      icon: <Aperture className="w-[20px] h-[20px]" strokeWidth={1.75} />,
      activeDot: bg.bokehBlur > 0,
    },
    {
      id: 'solid',
      label: '纯色',
      icon: <Palette className="w-[20px] h-[20px]" strokeWidth={1.75} />,
      activeDot: bg.mode === 'solid',
    },
    {
      id: 'preset',
      label: '预设背景',
      icon: <Sparkles className="w-[20px] h-[20px]" strokeWidth={1.75} />,
      activeDot: bg.mode === 'preset',
    },
    {
      id: 'custom',
      label: '自定义',
      icon: <ImagePlus className="w-[20px] h-[20px]" strokeWidth={1.75} />,
      activeDot: bg.mode === 'custom',
    },
  ];

  return (
    <div data-testid="background-tab" className="w-full pt-1 pb-2 flex flex-col gap-2">
      {/* Matting progress / error pill */}
      {mattingStatus === 'loading' && (
        <div className="flex justify-center px-4">
          <div
            data-testid="matting-loading-pill"
            className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-[#1C1E24] border border-white/10 text-[12px] text-[#ECEEF2]"
          >
            <Loader2 className="w-3.5 h-3.5 text-[#FF8A65] animate-spin" />
            <span>正在精细抠图（保留发丝边缘）…</span>
          </div>
        </div>
      )}
      {mattingStatus === 'error' && (
        <div className="flex justify-center px-4">
          <button
            type="button"
            onClick={() => void ensureMatting(true)}
            className="inline-flex items-center gap-1.5 min-h-[36px] px-3.5 rounded-full bg-[#2A1D1F] border border-[#F87171]/35 text-[12px] text-[#FCA5A5]"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>抠图失败，点击重试</span>
          </button>
        </div>
      )}

      {/* Contextual sub-controls */}
      {subPanel === 'bokeh' && (
        <div className="px-4">
          <Slider
            label="虚化强度"
            value={bg.bokehBlur}
            min={0}
            max={100}
            defaultValue={0}
            showInlineValue
            onChangeStart={beginTransaction}
            onChange={(v) => setBackgroundParam('bokehBlur', v, false)}
            onChangeEnd={commitTransaction}
            testId="bg-bokeh-slider"
          />
        </div>
      )}

      {subPanel === 'solid' && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-3 overflow-x-auto no-scrollbar px-4 py-1">
            {SOLID_BG_SWATCHES.map((sw) => {
              const selected = bg.mode === 'solid' && bg.solidColor.toLowerCase() === sw.hex.toLowerCase();
              return (
                <button
                  key={sw.hex}
                  type="button"
                  data-testid={`bg-solid-${sw.name}`}
                  onClick={() => setBackgroundMode('solid', { solidColor: sw.hex })}
                  className="shrink-0 flex flex-col items-center gap-1 min-w-[44px]"
                >
                  <span
                    className={`w-[34px] h-[34px] rounded-full border border-white/20 transition-transform ${
                      selected ? 'scale-110 ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]' : ''
                    }`}
                    style={{ backgroundColor: sw.hex }}
                  />
                  <span className={`text-[12px] ${selected ? 'text-[#FF8A65]' : 'text-[#8E94A3]'}`}>
                    {sw.name}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {subPanel === 'preset' && (
        <div className="flex items-center gap-2.5 overflow-x-auto no-scrollbar px-4 py-1">
          {PRESET_BACKDROPS.map((item) => {
            const selected = bg.mode === 'preset' && bg.presetBgId === item.id;
            return (
              <button
                key={item.id}
                type="button"
                data-testid={`bg-preset-${item.id}`}
                onClick={() => {
                  const dataUrl = getPresetBackdropDataUrl(item.id);
                  setBackgroundMode('preset', { presetBgId: item.id, customBgUrl: dataUrl });
                }}
                className="shrink-0 flex flex-col items-center gap-1 w-[60px]"
              >
                <span
                  className={`w-[54px] h-[42px] rounded-xl border border-white/15 ${
                    selected ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]' : ''
                  }`}
                  style={{ background: item.previewCss }}
                />
                <span className={`text-[12px] truncate max-w-full ${selected ? 'text-[#FF8A65]' : 'text-[#8E94A3]'}`}>
                  {item.name}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {subPanel === 'custom' && (
        <div className="flex justify-center px-4">
          <button
            type="button"
            data-testid="bg-custom-pick-btn"
            onClick={() => {
              platform.haptic('light');
              void pickCustomBackground();
            }}
            className="min-h-[40px] px-4 rounded-full bg-[#1C1E24] border border-white/10 text-[14px] text-[#FF8A65] font-medium flex items-center gap-2 active:bg-white/10"
          >
            <ImagePlus className="w-4 h-4" />
            <span>{bg.mode === 'custom' && bg.customBgUrl ? '更换背景图片' : '从相册选择背景'}</span>
          </button>
        </div>
      )}

      {/* Mode chip row */}
      <ToolChipRow
        items={chipItems}
        selectedId={subPanel}
        onSelect={handleSelectChip}
      />
    </div>
  );
};
