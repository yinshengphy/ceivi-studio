import React from 'react';
import {
  Aperture,
  Ban,
  Eraser,
  ImagePlus,
  Layers,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import type { BackgroundSubTab } from '../../app/backNav';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { Slider } from '../../ui';
import { EraseTab } from '../erase/EraseTab';
import {
  getPresetBackdropDataUrl,
  PRESET_BACKDROPS,
  SOLID_BG_SWATCHES,
} from './presetBackdrops';

export interface BackgroundTabProps {
  onTriggerInpaint: () => Promise<void>;
  subDots?: Partial<Record<BackgroundSubTab, boolean>>;
}

const SUB_MODES: Array<{ id: BackgroundSubTab; label: string; icon: React.ReactNode }> = [
  { id: 'bokeh', label: '虚化', icon: <Aperture className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
  { id: 'erase', label: '消除', icon: <Eraser className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
  { id: 'replace', label: '换底', icon: <Layers className="w-[15px] h-[15px]" strokeWidth={1.85} /> },
];

const BOKEH_QUICK_PRESETS: Array<{ label: string; value: number }> = [
  { label: '关闭', value: 0 },
  { label: '轻柔', value: 30 },
  { label: '人像', value: 55 },
  { label: '大光圈', value: 85 },
];

/**
 * Redesigned unified Background studio module (`虚化` / `消除` / `换底`):
 * - Orthogonal sub-modes: Bokeh (real-photo depth blur), Erase (MI-GAN/LaMa inpaint, ZERO matting),
 *   and Replace (unified Original + Custom + ID/Solid swatches + Studio Gradients + Edge Feather).
 * - Strict on-demand matting: `/api/matting` is NEVER triggered just by opening this tab or using 消除;
 *   it runs strictly when the user enables bokeh (`> 0`) or picks a non-original backdrop.
 */
export const BackgroundTab: React.FC<BackgroundTabProps> = ({ onTriggerInpaint, subDots }) => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const bg = useEditorStore((s) => s.history.present.bodyBg.background);
  const subTab = useEditorStore((s) => s.backgroundSubTab);
  const setBackgroundSubTab = useEditorStore((s) => s.setBackgroundSubTab);
  const setBackgroundMode = useEditorStore((s) => s.setBackgroundMode);
  const setBackgroundParam = useEditorStore((s) => s.setBackgroundParam);
  const pickCustomBackground = useEditorStore((s) => s.pickCustomBackground);
  const ensureMatting = useEditorStore((s) => s.ensureMatting);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const mattingStatus = activePhoto?.mattingStatus ?? 'idle';
  const showMattingBanner = subTab !== 'erase' && (mattingStatus === 'loading' || mattingStatus === 'error');

  return (
    <div data-testid="background-tab" className="w-full pt-2 pb-2 flex flex-col gap-2">
      {/* Compact 3-way orthogonal sub-mode bar: 虚化 / 消除 / 换底 */}
      <div className="px-4 flex justify-center">
        <div
          role="tablist"
          aria-label="背景功能切换"
          className="inline-flex items-center gap-1 p-1 rounded-full bg-[#17191F] border border-white/[0.07]"
        >
          {SUB_MODES.map((item) => {
            const active = subTab === item.id;
            const hasDot = Boolean(subDots?.[item.id]);
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`bg-sub-${item.id}`}
                onClick={() => setBackgroundSubTab(item.id)}
                className={`relative min-h-[32px] px-4 rounded-full text-[13px] font-medium flex items-center gap-1.5 transition-colors ${
                  active
                    ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold shadow-[0_2px_10px_rgba(255,138,101,0.28)]'
                    : 'text-[#A8AEBC] hover:text-white active:bg-white/[0.06]'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
                {hasDot && (
                  <span
                    data-testid={`bg-sub-dot-${item.id}`}
                    aria-hidden="true"
                    className={`w-[5px] h-[5px] rounded-full ${
                      active ? 'bg-[#0E0F12]/70' : 'bg-[#FF8A65]'
                    }`}
                  />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Matting progress / retry banner (only relevant for 虚化 & 换底, never shown on 消除) */}
      {showMattingBanner && mattingStatus === 'loading' && (
        <div className="flex justify-center px-4">
          <div
            data-testid="matting-loading-pill"
            className="inline-flex items-center gap-2 px-3.5 py-1 rounded-full bg-[#1C1E24] border border-white/10 text-[12px] text-[#ECEEF2]"
          >
            <Loader2 className="w-3.5 h-3.5 text-[#FF8A65] animate-spin" />
            <span>正在精细抠图（保留发丝边缘）…</span>
          </div>
        </div>
      )}
      {showMattingBanner && mattingStatus === 'error' && (
        <div className="flex justify-center px-4">
          <button
            type="button"
            onClick={() => void ensureMatting(true)}
            className="inline-flex items-center gap-1.5 min-h-[34px] px-3.5 rounded-full bg-[#2A1D1F] border border-[#F87171]/35 text-[12px] text-[#FCA5A5]"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>抠图失败，点击重试</span>
          </button>
        </div>
      )}

      {/* Mode 1: 虚化 (Portrait Depth Bokeh — on-demand matting only when > 0) */}
      {subTab === 'bokeh' && (
        <div data-testid="bg-panel-bokeh" className="px-4 flex flex-col gap-2">
          <Slider
            label="虚化强度"
            value={bg.bokehBlur}
            min={0}
            max={100}
            defaultValue={0}
            showInlineValue
            onChangeStart={() => beginTransaction('bg:bokeh')}
            onChange={(v) => setBackgroundParam('bokehBlur', v, false)}
            onChangeEnd={() => commitTransaction()}
            testId="bg-bokeh-slider"
          />
          <div className="flex items-center justify-center gap-2">
            {BOKEH_QUICK_PRESETS.map((p) => {
              const selected = Math.round(bg.bokehBlur) === p.value;
              return (
                <button
                  key={p.value}
                  type="button"
                  data-testid={`bg-bokeh-preset-${p.value}`}
                  onClick={() => {
                    platform.haptic('selection');
                    setBackgroundParam('bokehBlur', p.value, true);
                  }}
                  className={`min-h-[32px] px-3.5 rounded-full text-[12px] font-medium border transition-colors ${
                    selected
                      ? 'bg-[#FF8A65]/18 border-[#FF8A65]/55 text-[#FFD5C6]'
                      : 'bg-[#171920] border-white/[0.08] text-[#A8AEBC] hover:text-white'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Mode 2: 消除 (MI-GAN / LaMa object & passerby eraser — zero matting) */}
      {subTab === 'erase' && (
        <div data-testid="bg-panel-erase" className="w-full">
          <EraseTab onTriggerInpaint={onTriggerInpaint} />
        </div>
      )}

      {/* Mode 3: 换底 (Unified Original + Custom + Solid + Studio Gradients + Edge Feather) */}
      {subTab === 'replace' && (
        <div data-testid="bg-panel-replace" className="flex flex-col gap-1.5">
          {bg.mode !== 'original' && (
            <div className="px-4">
              <Slider
                label="边缘柔化"
                value={bg.edgeFeather ?? 25}
                min={0}
                max={100}
                defaultValue={25}
                showInlineValue
                onChangeStart={() => beginTransaction('bg:feather')}
                onChange={(v) => setBackgroundParam('edgeFeather', v, false)}
                onChangeEnd={() => commitTransaction()}
                testId="bg-feather-slider"
              />
            </div>
          )}

          <div
            data-testid="bg-replace-strip"
            className="w-full overflow-x-auto no-scrollbar px-4 py-1"
          >
            <div className="mx-auto w-fit min-w-0 flex items-start gap-2.5">
              {/* Original backdrop */}
              <button
                type="button"
                data-testid="bg-replace-original"
                onClick={() => setBackgroundMode('original')}
                className="shrink-0 flex flex-col items-center gap-1 w-[52px] active:scale-95 transition-transform"
              >
                <span
                  className={`w-[44px] h-[44px] rounded-xl bg-[#1A1C20] flex items-center justify-center text-[#A8AEBC] border transition-all ${
                    bg.mode === 'original'
                      ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12] border-[#FF8A65]/50 text-[#FF8A65]'
                      : 'border-white/12 hover:border-white/25'
                  }`}
                >
                  <Ban className="w-4 h-4" strokeWidth={2} />
                </span>
                <span
                  className={`text-[11px] leading-tight truncate max-w-full ${
                    bg.mode === 'original' ? 'text-[#FF8A65] font-medium' : 'text-[#8E94A3]'
                  }`}
                >
                  原图
                </span>
              </button>

              {/* Custom image picker tile (only opens file chooser when explicitly tapped) */}
              <button
                type="button"
                data-testid="bg-custom-pick-btn"
                onClick={() => {
                  platform.haptic('light');
                  void pickCustomBackground();
                }}
                className="shrink-0 flex flex-col items-center gap-1 w-[52px] active:scale-95 transition-transform"
              >
                <span
                  className={`relative w-[44px] h-[44px] rounded-xl overflow-hidden flex items-center justify-center border border-dashed transition-all ${
                    bg.mode === 'custom'
                      ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12] border-[#FF8A65] bg-[#1C1E24]'
                      : 'border-white/25 bg-[#171920] text-[#FF8A65] hover:border-[#FF8A65]/60'
                  }`}
                >
                  {bg.mode === 'custom' && bg.customBgUrl ? (
                    <img
                      src={bg.customBgUrl}
                      alt="自定义背景"
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <ImagePlus className="w-4 h-4" strokeWidth={1.9} />
                  )}
                </span>
                <span
                  className={`text-[11px] leading-tight truncate max-w-full ${
                    bg.mode === 'custom' ? 'text-[#FF8A65] font-medium' : 'text-[#A8AEBC]'
                  }`}
                >
                  {bg.mode === 'custom' ? '换图' : '自定义'}
                </span>
              </button>

              <div
                aria-hidden="true"
                className="shrink-0 w-[1px] h-[30px] mt-[7px] bg-white/10 rounded-full"
              />

              {/* ID & studio solid color swatches */}
              {SOLID_BG_SWATCHES.map((sw) => {
                const selected =
                  bg.mode === 'solid' && bg.solidColor.toLowerCase() === sw.hex.toLowerCase();
                return (
                  <button
                    key={sw.hex}
                    type="button"
                    data-testid={`bg-solid-${sw.name}`}
                    onClick={() => setBackgroundMode('solid', { solidColor: sw.hex })}
                    className="shrink-0 flex flex-col items-center gap-1 w-[52px] active:scale-95 transition-transform"
                  >
                    <span
                      className={`w-[44px] h-[44px] rounded-xl border border-white/18 transition-all ${
                        selected
                          ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
                          : ''
                      }`}
                      style={{ backgroundColor: sw.hex }}
                    />
                    <span
                      className={`text-[11px] leading-tight truncate max-w-full ${
                        selected ? 'text-[#FF8A65] font-medium' : 'text-[#8E94A3]'
                      }`}
                    >
                      {sw.name}
                    </span>
                  </button>
                );
              })}

              <div
                aria-hidden="true"
                className="shrink-0 w-[1px] h-[30px] mt-[7px] bg-white/10 rounded-full"
              />

              {/* Studio gradient backdrops */}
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
                    className="shrink-0 flex flex-col items-center gap-1 w-[54px] active:scale-95 transition-transform"
                  >
                    <span
                      className={`w-[46px] h-[44px] rounded-xl border border-white/15 transition-all ${
                        selected
                          ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
                          : ''
                      }`}
                      style={{ background: item.previewCss }}
                    />
                    <span
                      className={`text-[11px] leading-tight truncate max-w-full ${
                        selected ? 'text-[#FF8A65] font-medium' : 'text-[#8E94A3]'
                      }`}
                    >
                      {item.name}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
