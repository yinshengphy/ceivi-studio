import React, { useMemo, useRef, useState } from 'react';
import {
  Aperture,
  Check,
  Droplet,
  Loader2,
  Palette,
  Pipette,
  RotateCcw,
  Sliders,
  Sparkles,
  Sun,
  TrendingUp,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { DEMO_COLOR_REFERENCES } from '../../data/demoManifest';
import { useEditorStore } from '../../store/useEditorStore';
import {
  createDefaultColorSettings,
  createDefaultCurve,
  createDefaultHsl,
  type HslColor,
  type WbPreset,
} from '../../types/recipe';
import { CollapsibleSection } from '../common/CollapsibleSection';
import { ProSlider } from '../common/ProSlider';
import { ToggleSwitch } from '../common/ToggleSwitch';
import { ColorWheel } from './ColorWheel';
import { CurveEditor } from './CurveEditor';
import {
  HSL_COLOR_META,
  TEMP_GRADIENT,
  TINT_GRADIENT,
  WB_PRESET_OPTIONS,
} from './panelConstants';

export const ColorPanel: React.FC = () => {
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );
  const activeTool = useEditorStore((s) => s.activeTool);
  const setActiveTool = useEditorStore((s) => s.setActiveTool);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const setColorParam = useEditorStore((s) => s.setColorParam);
  const resetColor = useEditorStore((s) => s.resetColor);
  const triggerAutoColor = useEditorStore((s) => s.triggerAutoColor);
  const triggerColorMatch = useEditorStore((s) => s.triggerColorMatch);
  const triggerEnhance = useEditorStore((s) => s.triggerEnhance);

  const [activeHslColor, setActiveHslColor] = useState<HslColor>('red');
  const refUploadInputRef = useRef<HTMLInputElement | null>(null);
  const enhanceTriggeredRef = useRef<Record<string, boolean>>({});

  const color = activePhoto?.recipe.color;
  const photoId = activePhoto?.id ?? '';

  const autoColorLoading = Boolean(aiTaskLoading['autoColor']);
  const colorMatchLoading = Boolean(aiTaskLoading['colorMatch']);
  const enhanceLoading = Boolean(aiTaskLoading[`enhance:${photoId}`]);

  const hasWbChanges = useMemo(() => {
    if (!color) return false;
    return color.temp !== 0 || color.tint !== 0 || color.wbPreset !== 'as_shot';
  }, [color]);

  const hasBasicChanges = useMemo(() => {
    if (!color) return false;
    return (
      color.exposure !== 0 ||
      color.brightness !== 0 ||
      color.contrast !== 0 ||
      color.highlights !== 0 ||
      color.shadows !== 0 ||
      color.whites !== 0 ||
      color.blacks !== 0 ||
      color.clarity !== 0 ||
      color.dehaze !== 0 ||
      color.vibrance !== 0 ||
      color.saturation !== 0
    );
  }, [color]);

  const hasCurveChanges = useMemo(() => {
    if (!color) return false;
    const isMod = (pts: Array<{ x: number; y: number }>) =>
      pts.length !== 2 ||
      Math.abs(pts[0].x) > 0.005 ||
      Math.abs(pts[0].y) > 0.005 ||
      Math.abs(pts[1].x - 1) > 0.005 ||
      Math.abs(pts[1].y - 1) > 0.005;
    return (
      isMod(color.curve.rgb) ||
      isMod(color.curve.r) ||
      isMod(color.curve.g) ||
      isMod(color.curve.b)
    );
  }, [color]);

  const hasHslChanges = useMemo(() => {
    if (!color) return false;
    if (color.bw) return true;
    return HSL_COLOR_META.some((m) => {
      const ch = color.hsl[m.id];
      return ch.h !== 0 || ch.s !== 0 || ch.l !== 0;
    });
  }, [color]);

  const hasGradingChanges = useMemo(() => {
    if (!color) return false;
    const g = color.colorGrading;
    return (
      g.shadows.sat > 0 ||
      g.shadows.lum !== 0 ||
      g.midtones.sat > 0 ||
      g.midtones.lum !== 0 ||
      g.highlights.sat > 0 ||
      g.highlights.lum !== 0 ||
      g.balance !== 0
    );
  }, [color]);

  const hasDetailChanges = useMemo(() => {
    if (!color) return false;
    return (
      color.sharpen !== 0 ||
      color.aiDenoise !== 0 ||
      color.grain !== 0 ||
      color.vignette !== 0 ||
      Boolean(color.lutDataUrl)
    );
  }, [color]);

  if (!activePhoto || !color) {
    return (
      <div className="p-6 text-center text-[11.5px] text-[#7D8594]">
        请先选择一张照片以开启色彩精修
      </div>
    );
  }

  const activeHslMeta =
    HSL_COLOR_META.find((c) => c.id === activeHslColor) ?? HSL_COLOR_META[0];
  const activeHslVal = color.hsl[activeHslColor];
  const hasColorMatch = Boolean(color.colorMatch.lutDataUrl);
  const hasLut = Boolean(color.lutId || color.lutDataUrl);

  const handleWbPresetChange = (preset: WbPreset) => {
    if (preset === 'auto') {
      void triggerAutoColor(activePhoto.id);
      return;
    }
    const found = WB_PRESET_OPTIONS.find((o) => o.value === preset);
    setColorParam((c) => {
      c.wbPreset = preset;
      if (found && found.temp !== undefined && found.tint !== undefined) {
        c.temp = found.temp;
        c.tint = found.tint;
      }
    });
  };

  const handleUploadColorMatchRef = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const cleanName = file.name.replace(/\.[^/.]+$/, '').slice(0, 20) || '自定义参考图';
    void triggerColorMatch(file, { id: `custom_ref_${Date.now()}`, name: cleanName }, activePhoto.id);
    e.target.value = '';
  };

  const handleAiDenoiseChange = (val: number) => {
    setColorParam((c) => {
      c.aiDenoise = val;
    });
    if (
      val > 0 &&
      !activePhoto.aiAssets.enhanceDelta &&
      !enhanceLoading &&
      !enhanceTriggeredRef.current[activePhoto.id]
    ) {
      enhanceTriggeredRef.current[activePhoto.id] = true;
      void triggerEnhance(activePhoto.id);
    }
  };

  return (
    <div className="flex flex-col" data-testid="color-panel">
      {/* Top Quick Actions Bar: AI Auto Color + Reset */}
      <div className="px-3 py-2.5 border-b border-white/[0.07] bg-[#16181D] flex items-center gap-2">
        <button
          type="button"
          onClick={() => void triggerAutoColor(activePhoto.id)}
          disabled={autoColorLoading}
          data-testid="btn-auto-color"
          aria-label="AI 自动调色"
          className="flex-1 h-[30px] px-2.5 rounded-md bg-gradient-to-r from-[#F5A623] to-[#E69312] hover:from-[#FFB84D] hover:to-[#F5A623] text-[#141518] font-semibold text-[11.5px] flex items-center justify-center gap-1.5 shadow-[0_2px_10px_rgba(245,166,35,0.25)] transition-all cursor-pointer disabled:opacity-65"
        >
          {autoColorLoading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Wand2 className="w-3.5 h-3.5" />
          )}
          <span>{autoColorLoading ? 'AI 分析调色中...' : 'AI 自动调色'}</span>
        </button>

        <button
          type="button"
          onClick={resetColor}
          data-testid="btn-reset-color"
          title="重置所有色彩调节参数"
          className="h-[30px] px-2.5 rounded-md bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[11.5px] text-[#C5CAD4] hover:text-[#ECEEF2] flex items-center gap-1 transition-colors cursor-pointer shrink-0"
        >
          <RotateCcw className="w-3 h-3" />
          <span>重置调色</span>
        </button>
      </div>

      {/* 1. AI Color Match 1.0 Card */}
      <CollapsibleSection
        title="AI 追色 1.0"
        icon={<Sparkles className="w-3.5 h-3.5 text-[#F5A623]" />}
        badge={
          <span className="px-1.5 py-[1px] rounded text-[9.5px] font-medium bg-[#F5A623]/15 text-[#FFB84D] border border-[#F5A623]/25">
            3D LUT
          </span>
        }
        hasChanges={hasColorMatch}
        defaultOpen={true}
        onReset={
          hasColorMatch
            ? () =>
                setColorParam((c) => {
                  c.colorMatch = createDefaultColorSettings().colorMatch;
                })
            : undefined
        }
      >
        <div className="flex flex-col gap-2.5" data-testid="ai-color-match-card">
          {/* Optional Built-in Reference Thumbnails (shown only in demo-enabled builds) */}
          {DEMO_COLOR_REFERENCES.length > 0 ? (
            <div className="grid grid-cols-3 gap-1.5" data-testid="color-match-demo-refs">
              {DEMO_COLOR_REFERENCES.map((ref) => {
                const isSelected = color.colorMatch.refId === ref.id && hasColorMatch;
                return (
                  <button
                    key={ref.id}
                    type="button"
                    disabled={colorMatchLoading}
                    data-testid={`color-match-ref-${ref.id}`}
                    onClick={() =>
                      void triggerColorMatch(
                        ref.url,
                        { id: ref.id, name: ref.name },
                        activePhoto.id
                      )
                    }
                    title={`${ref.name} · ${ref.subtitle}`}
                    className={`group relative rounded-md overflow-hidden border text-left transition-all cursor-pointer bg-[#14161A] ${
                      isSelected
                        ? 'border-[#F5A623] ring-1 ring-[#F5A623]/50 shadow-[0_0_10px_rgba(245,166,35,0.2)]'
                        : 'border-white/[0.08] hover:border-white/25'
                    }`}
                  >
                    <div className="relative w-full h-[54px] overflow-hidden bg-[#1D2026]">
                      <img
                        src={ref.url}
                        alt={ref.name}
                        loading="lazy"
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                      />
                      <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/15 to-transparent" />
                      {isSelected && (
                        <span className="absolute top-1 right-1 w-4 h-4 rounded-full bg-[#F5A623] text-[#111214] flex items-center justify-center shadow">
                          <Check className="w-2.5 h-2.5 stroke-[3]" />
                        </span>
                      )}
                      <span className="absolute bottom-1 left-1 right-1 text-[10px] font-medium text-white truncate drop-shadow">
                        {ref.name}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div
              className="text-[10.5px] text-[#8D94A2] leading-relaxed"
              data-testid="color-match-no-demo-hint"
            >
              上传任意参考样片即可一键提取 3D LUT 进行 AI 追色。
            </div>
          )}

          {/* Upload custom reference + Clear button */}
          <div className="flex items-center gap-1.5">
            <input
              ref={refUploadInputRef}
              type="file"
              accept="image/*"
              onChange={handleUploadColorMatchRef}
              className="hidden"
            />
            <button
              type="button"
              disabled={colorMatchLoading}
              onClick={() => refUploadInputRef.current?.click()}
              data-testid="btn-upload-color-ref"
              className="flex-1 h-[26px] px-2 rounded-md bg-[#22252B] hover:bg-[#2B2F37] border border-dashed border-white/15 hover:border-[#F5A623]/50 text-[11px] text-[#C5CAD4] hover:text-[#ECEEF2] flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
            >
              {colorMatchLoading ? (
                <>
                  <Loader2 className="w-3 h-3 animate-spin text-[#F5A623]" />
                  <span>生成 3D LUT 追色中...</span>
                </>
              ) : (
                <>
                  <Upload className="w-3 h-3 text-[#F5A623]" />
                  <span>上传自定义参考样片</span>
                </>
              )}
            </button>

            {hasColorMatch && (
              <button
                type="button"
                data-testid="btn-clear-color-match"
                onClick={() =>
                  setColorParam((c) => {
                    c.colorMatch = createDefaultColorSettings().colorMatch;
                  })
                }
                className="h-[26px] px-2 rounded-md bg-[#2A1D1F] hover:bg-[#3A2427] border border-red-400/25 text-[10.5px] text-red-300 flex items-center gap-1 transition-colors cursor-pointer shrink-0"
              >
                <X className="w-3 h-3" />
                <span>清除追色</span>
              </button>
            )}
          </div>

          {/* Active Color Match status + Intensity & Skin Protect sliders */}
          {hasColorMatch && (
            <div className="p-2 rounded-md bg-[#14161B] border border-[#F5A623]/20 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[10.5px]">
                <span className="text-[#9BA1AE]">当前参考</span>
                <span className="text-[#FFB84D] font-medium truncate max-w-[180px]">
                  {color.colorMatch.refName || '参考样片'}
                </span>
              </div>
              <ProSlider
                label="追色强度"
                value={color.colorMatch.intensity}
                min={0}
                max={200}
                defaultValue={100}
                unit="%"
                compact
                onChange={(v) =>
                  setColorParam((c) => {
                    c.colorMatch.intensity = v;
                  })
                }
                onDragStart={beginTransaction}
                onDragEnd={commitTransaction}
                testId="slider-color-match-intensity"
              />
              <ProSlider
                label="肤色保护"
                value={color.colorMatch.skinProtect}
                min={0}
                max={100}
                defaultValue={70}
                unit="%"
                compact
                onChange={(v) =>
                  setColorParam((c) => {
                    c.colorMatch.skinProtect = v;
                  })
                }
                onDragStart={beginTransaction}
                onDragEnd={commitTransaction}
                testId="slider-color-match-skin-protect"
              />
            </div>
          )}
        </div>
      </CollapsibleSection>

      {/* 2. White Balance */}
      <CollapsibleSection
        title="白平衡"
        icon={<Droplet className="w-3.5 h-3.5" />}
        hasChanges={hasWbChanges}
        defaultOpen={true}
        onReset={() =>
          setColorParam((c) => {
            c.wbPreset = 'as_shot';
            c.temp = 0;
            c.tint = 0;
          })
        }
      >
        <div className="flex items-center gap-1.5">
          <select
            aria-label="白平衡预设"
            data-testid="select-wb-preset"
            value={color.wbPreset}
            onChange={(e) => handleWbPresetChange(e.target.value as WbPreset)}
            className="flex-1 h-[26px] px-2 rounded-md bg-[#22252B] border border-white/[0.09] text-[11.5px] text-[#ECEEF2] outline-none focus:border-[#F5A623] cursor-pointer"
          >
            {WB_PRESET_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value} className="bg-[#1C1E24]">
                {opt.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            data-testid="btn-wb-eyedropper"
            title="白平衡吸管工具 (W)：点击画面中性灰区域自动校色"
            onClick={() =>
              setActiveTool(activeTool === 'wbPicker' ? 'select' : 'wbPicker')
            }
            className={`h-[26px] px-2 rounded-md border flex items-center gap-1 text-[11px] transition-colors cursor-pointer shrink-0 ${
              activeTool === 'wbPicker'
                ? 'bg-[#F5A623]/20 border-[#F5A623] text-[#FFB84D]'
                : 'bg-[#22252B] border-white/[0.08] text-[#B8BECA] hover:text-[#ECEEF2] hover:bg-[#2B2F37]'
            }`}
          >
            <Pipette className="w-3 h-3" />
            <span>吸管</span>
          </button>
        </div>

        <ProSlider
          label="色温"
          value={color.temp}
          min={-100}
          max={100}
          bipolar
          trackGradient={TEMP_GRADIENT}
          onChange={(v) =>
            setColorParam((c) => {
              c.temp = v;
              c.wbPreset = 'custom';
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-temp"
        />
        <ProSlider
          label="色调"
          value={color.tint}
          min={-100}
          max={100}
          bipolar
          trackGradient={TINT_GRADIENT}
          onChange={(v) =>
            setColorParam((c) => {
              c.tint = v;
              c.wbPreset = 'custom';
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-tint"
        />
      </CollapsibleSection>

      {/* 3. Basic Tone & Light */}
      <CollapsibleSection
        title="基础光影"
        icon={<Sun className="w-3.5 h-3.5" />}
        hasChanges={hasBasicChanges}
        defaultOpen={true}
        onReset={() =>
          setColorParam((c) => {
            c.exposure = 0;
            c.brightness = 0;
            c.contrast = 0;
            c.highlights = 0;
            c.shadows = 0;
            c.whites = 0;
            c.blacks = 0;
            c.clarity = 0;
            c.dehaze = 0;
            c.vibrance = 0;
            c.saturation = 0;
          })
        }
      >
        <ProSlider
          label="曝光"
          value={color.exposure}
          min={-3}
          max={3}
          step={0.05}
          defaultValue={0}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.exposure = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-exposure"
        />
        <ProSlider
          label="亮度"
          value={color.brightness}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.brightness = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-brightness"
        />
        <ProSlider
          label="对比度"
          value={color.contrast}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.contrast = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-contrast"
        />
        <ProSlider
          label="高光"
          value={color.highlights}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.highlights = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-highlights"
        />
        <ProSlider
          label="阴影"
          value={color.shadows}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.shadows = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-shadows"
        />
        <ProSlider
          label="白色色阶"
          value={color.whites}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.whites = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-whites"
        />
        <ProSlider
          label="黑色色阶"
          value={color.blacks}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.blacks = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-blacks"
        />

        <div className="h-px bg-white/[0.06] my-0.5" />

        <ProSlider
          label="清晰度"
          value={color.clarity}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.clarity = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-clarity"
        />
        <ProSlider
          label="去朦胧"
          value={color.dehaze}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.dehaze = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-dehaze"
        />
        <ProSlider
          label="自然饱和度"
          value={color.vibrance}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.vibrance = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-vibrance"
        />
        <ProSlider
          label="饱和度"
          value={color.saturation}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.saturation = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-saturation"
        />
      </CollapsibleSection>

      {/* 4. Interactive Tone Curve */}
      <CollapsibleSection
        title="色调曲线"
        icon={<TrendingUp className="w-3.5 h-3.5" />}
        hasChanges={hasCurveChanges}
        defaultOpen={false}
        onReset={() =>
          setColorParam((c) => {
            c.curve = {
              rgb: createDefaultCurve(),
              r: createDefaultCurve(),
              g: createDefaultCurve(),
              b: createDefaultCurve(),
            };
          })
        }
      >
        <CurveEditor
          curve={color.curve}
          onChange={(ch, pts) =>
            setColorParam((c) => {
              c.curve[ch] = pts;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
        />
      </CollapsibleSection>

      {/* 5. 8-Color HSL + B&W */}
      <CollapsibleSection
        title="HSL 调色"
        icon={<Palette className="w-3.5 h-3.5" />}
        hasChanges={hasHslChanges}
        defaultOpen={false}
        onReset={() =>
          setColorParam((c) => {
            c.hsl = createDefaultHsl();
            c.bw = false;
          })
        }
      >
        {/* 8 Color Swatch Dots */}
        <div
          className="flex items-center justify-between gap-1 px-1 py-1.5 rounded-md bg-[#13151A] border border-white/[0.06]"
          data-testid="hsl-color-dots"
        >
          {HSL_COLOR_META.map((item) => {
            const val = color.hsl[item.id];
            const modified = val.h !== 0 || val.s !== 0 || val.l !== 0;
            const active = activeHslColor === item.id;
            return (
              <button
                key={item.id}
                type="button"
                title={item.label}
                data-testid={`hsl-dot-${item.id}`}
                onClick={() => setActiveHslColor(item.id)}
                className={`relative flex flex-col items-center justify-center w-7 h-7 rounded-full transition-all cursor-pointer ${
                  active
                    ? 'bg-white/[0.1] ring-1 ring-[#F5A623]'
                    : 'hover:bg-white/[0.05]'
                }`}
              >
                <span
                  className={`w-4 h-4 rounded-full transition-transform ${
                    active ? 'scale-110 ring-2 ring-white/80' : ''
                  }`}
                  style={{ backgroundColor: item.swatch }}
                />
                {modified && (
                  <span className="absolute -bottom-0.5 w-1.5 h-1.5 rounded-full bg-white shadow" />
                )}
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between text-[11px] text-[#9BA1AE] px-0.5">
          <span className="flex items-center gap-1.5">
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: activeHslMeta.swatch }}
            />
            当前通道：<strong className="text-[#ECEEF2] font-medium">{activeHslMeta.label}色</strong>
          </span>
          {(activeHslVal.h !== 0 || activeHslVal.s !== 0 || activeHslVal.l !== 0) && (
            <button
              type="button"
              onClick={() =>
                setColorParam((c) => {
                  c.hsl[activeHslColor] = { h: 0, s: 0, l: 0 };
                })
              }
              className="text-[10.5px] text-[#9BA1AE] hover:text-[#F5A623] cursor-pointer"
            >
              重置{activeHslMeta.label}色
            </button>
          )}
        </div>

        <ProSlider
          label="色相"
          value={activeHslVal.h}
          min={-100}
          max={100}
          bipolar
          trackGradient={activeHslMeta.hueGradient}
          onChange={(v) =>
            setColorParam((c) => {
              c.hsl[activeHslColor].h = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-hsl-h"
        />
        <ProSlider
          label="饱和度"
          value={activeHslVal.s}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.hsl[activeHslColor].s = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-hsl-s"
        />
        <ProSlider
          label="明度"
          value={activeHslVal.l}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.hsl[activeHslColor].l = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-hsl-l"
        />

        <div className="pt-1.5 border-t border-white/[0.06]">
          <ToggleSwitch
            label="黑白模式"
            description="保留影调明暗层次转为高级单色"
            checked={color.bw}
            onChange={(checked) =>
              setColorParam((c) => {
                c.bw = checked;
              })
            }
            testId="toggle-bw-mode"
          />
        </div>
      </CollapsibleSection>

      {/* 6. 3-Way Color Grading Wheels */}
      <CollapsibleSection
        title="色彩分级（三色轮）"
        icon={<Aperture className="w-3.5 h-3.5" />}
        hasChanges={hasGradingChanges}
        defaultOpen={false}
        onReset={() =>
          setColorParam((c) => {
            c.colorGrading = createDefaultColorSettings().colorGrading;
          })
        }
      >
        <ColorWheel
          grading={color.colorGrading}
          onChangeWheel={(zone, next) =>
            setColorParam((c) => {
              c.colorGrading[zone] = next;
            })
          }
          onChangeBalance={(balance) =>
            setColorParam((c) => {
              c.colorGrading.balance = balance;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
        />
      </CollapsibleSection>

      {/* 7. Details, Effects & Loaded Style LUT */}
      <CollapsibleSection
        title="细节与效果"
        icon={<Sliders className="w-3.5 h-3.5" />}
        hasChanges={hasDetailChanges}
        defaultOpen={true}
        onReset={() =>
          setColorParam((c) => {
            c.sharpen = 0;
            c.aiDenoise = 0;
            c.grain = 0;
            c.vignette = 0;
            c.lutId = null;
            c.lutName = null;
            c.lutDataUrl = null;
            c.lutIntensity = 80;
          })
        }
      >
        <ProSlider
          label="锐化"
          value={color.sharpen}
          min={0}
          max={100}
          onChange={(v) =>
            setColorParam((c) => {
              c.sharpen = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-sharpen"
        />

        <div className="flex flex-col gap-1">
          <ProSlider
            label="AI 降噪"
            badge={enhanceLoading ? '处理中...' : 'L2'}
            value={color.aiDenoise}
            min={0}
            max={100}
            onChange={handleAiDenoiseChange}
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-ai-denoise"
          />
          {enhanceLoading && (
            <div className="flex items-center gap-1.5 text-[10.5px] text-[#FFB84D]">
              <Loader2 className="w-3 h-3 animate-spin" />
              <span>正在调用 L2 画质降噪引擎...</span>
            </div>
          )}
        </div>

        <ProSlider
          label="电影颗粒"
          value={color.grain}
          min={0}
          max={100}
          onChange={(v) =>
            setColorParam((c) => {
              c.grain = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-grain"
        />
        <ProSlider
          label="暗角"
          value={color.vignette}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setColorParam((c) => {
              c.vignette = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-vignette"
        />

        {/* Loaded Style LUT card */}
        {hasLut && (
          <div
            className="mt-1 p-2.5 rounded-md bg-[#14161B] border border-[#F5A623]/25 flex flex-col gap-2"
            data-testid="active-lut-card"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="px-1.5 py-[1px] rounded text-[9.5px] font-semibold bg-[#F5A623]/20 text-[#FFB84D] shrink-0">
                  LUT
                </span>
                <span className="text-[11.5px] font-medium text-[#ECEEF2] truncate">
                  {color.lutName || color.lutId}
                </span>
              </div>
              <button
                type="button"
                data-testid="btn-clear-lut"
                onClick={() =>
                  setColorParam((c) => {
                    c.lutId = null;
                    c.lutName = null;
                    c.lutDataUrl = null;
                  })
                }
                title="移除当前风格 LUT"
                className="p-1 rounded text-[#8D94A2] hover:text-red-400 hover:bg-white/[0.06] transition-colors cursor-pointer shrink-0"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
            <ProSlider
              label="LUT 强度"
              value={color.lutIntensity}
              min={0}
              max={100}
              defaultValue={80}
              unit="%"
              compact
              onChange={(v) =>
                setColorParam((c) => {
                  c.lutIntensity = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-lut-intensity"
            />
          </div>
        )}
      </CollapsibleSection>
    </div>
  );
};

export default ColorPanel;
