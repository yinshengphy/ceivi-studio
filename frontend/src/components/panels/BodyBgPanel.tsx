import React, { useMemo, useRef } from 'react';
import {
  Aperture,
  Brush,
  Check,
  Eraser,
  Image as ImageIcon,
  Layers,
  Loader2,
  Move,
  RotateCcw,
  ShieldCheck,
  Shirt,
  Sparkles,
  Sun,
  Upload,
  UserCheck,
} from 'lucide-react';
import { DEMO_BACKGROUNDS } from '../../data/demoManifest';
import { useEditorStore } from '../../store/useEditorStore';
import {
  createDefaultBodyBgSettings,
  type BackgroundMode,
  type BokehStyle,
  type EditorTool,
} from '../../types/recipe';
import { CollapsibleSection } from '../common/CollapsibleSection';
import { ProSlider } from '../common/ProSlider';
import { SegmentedControl } from '../common/SegmentedControl';
import { ToggleSwitch } from '../common/ToggleSwitch';
import { SOLID_BG_PRESETS, TEMP_GRADIENT } from './panelConstants';

const QUICK_TOOLS: Array<{
  tool: EditorTool;
  name: string;
  shortcut: string;
  desc: string;
  icon: React.ReactNode;
}> = [
  {
    tool: 'inpaint',
    name: 'AI 消除笔',
    shortcut: 'E',
    desc: '涂抹去除路人、杂物与背景污渍',
    icon: <Eraser className="w-4 h-4" />,
  },
  {
    tool: 'liquify',
    name: '手动液化',
    shortcut: 'Q',
    desc: '自由推拉、膨胀、收缩精细塑形',
    icon: <Move className="w-4 h-4" />,
  },
  {
    tool: 'erase',
    name: '局部擦回',
    shortcut: 'B',
    desc: '擦除保护不想被美颜覆盖的细节',
    icon: <Brush className="w-4 h-4" />,
  },
];

export const BodyBgPanel: React.FC = () => {
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );
  const activeTool = useEditorStore((s) => s.activeTool);
  const setActiveTool = useEditorStore((s) => s.setActiveTool);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const setBodyBgParam = useEditorStore((s) => s.setBodyBgParam);
  const resetBodyBg = useEditorStore((s) => s.resetBodyBg);
  const triggerClothingDewrinkle = useEditorStore((s) => s.triggerClothingDewrinkle);
  const triggerPureBgClean = useEditorStore((s) => s.triggerPureBgClean);
  const triggerMatting = useEditorStore((s) => s.triggerMatting);
  const triggerEnhance = useEditorStore((s) => s.triggerEnhance);

  const customBgInputRef = useRef<HTMLInputElement | null>(null);
  const triggeredClothRef = useRef<Record<string, boolean>>({});
  const triggeredPureBgRef = useRef<Record<string, boolean>>({});
  const triggeredMattingRef = useRef<Record<string, boolean>>({});
  const triggeredEnhanceRef = useRef<Record<string, boolean>>({});

  const defaults = useMemo(() => createDefaultBodyBgSettings(), []);

  if (!activePhoto) {
    return (
      <div className="p-6 text-center text-[11.5px] text-[#7D8594]">
        请先选择一张照片以调节美型与背景
      </div>
    );
  }

  const bodyBg = activePhoto.recipe.bodyBg;
  const photoId = activePhoto.id;
  const aiAssets = activePhoto.aiAssets;

  const clothLoading = Boolean(aiTaskLoading[`cloth:${photoId}`]);
  const pureBgLoading = Boolean(aiTaskLoading[`pureBg:${photoId}`]);
  const mattingLoading = Boolean(aiTaskLoading[`matting:${photoId}`]);
  const enhanceLoading = Boolean(aiTaskLoading[`enhance:${photoId}`]);

  const ensureMatting = () => {
    if (
      !aiAssets.alphaMatteUrl &&
      !mattingLoading &&
      !triggeredMattingRef.current[photoId]
    ) {
      triggeredMattingRef.current[photoId] = true;
      void triggerMatting(photoId);
    }
  };

  const ensureEnhance = () => {
    if (
      !aiAssets.enhanceDelta &&
      !enhanceLoading &&
      !triggeredEnhanceRef.current[photoId]
    ) {
      triggeredEnhanceRef.current[photoId] = true;
      void triggerEnhance(photoId);
    }
  };

  const handleDewrinkleChange = (val: number) => {
    setBodyBgParam((b) => {
      b.clothing.dewrinkle = val;
    });
    if (
      val > 0 &&
      !aiAssets.clothDelta &&
      !clothLoading &&
      !triggeredClothRef.current[photoId]
    ) {
      triggeredClothRef.current[photoId] = true;
      void triggerClothingDewrinkle(photoId);
    }
  };

  const handlePureBgCleanChange = (val: number) => {
    setBodyBgParam((b) => {
      b.background.pureBgClean = val;
    });
    if (
      val > 0 &&
      !aiAssets.pureBgDelta &&
      !pureBgLoading &&
      !triggeredPureBgRef.current[photoId]
    ) {
      triggeredPureBgRef.current[photoId] = true;
      void triggerPureBgClean(photoId);
    }
  };

  const handleBgModeChange = (mode: BackgroundMode) => {
    setBodyBgParam((b) => {
      b.background.mode = mode;
      if (mode === 'preset' && !b.background.presetBgId && DEMO_BACKGROUNDS[0]) {
        b.background.presetBgId = DEMO_BACKGROUNDS[0].id;
      }
    });
    if (mode !== 'original') {
      ensureMatting();
    }
  };

  const handleBokehChange = (val: number) => {
    setBodyBgParam((b) => {
      b.background.bokehBlur = val;
    });
    if (val > 0) {
      ensureMatting();
    }
  };

  const handleCustomBgUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : null;
      if (!dataUrl) return;
      setBodyBgParam((b) => {
        b.background.mode = 'custom';
        b.background.customBgUrl = dataUrl;
      });
      ensureMatting();
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  const bodyDirty =
    bodyBg.body.autoShape !== 0 ||
    bodyBg.body.slimBody !== 0 ||
    bodyBg.body.longLegs !== 0 ||
    bodyBg.body.slimWaist !== 0 ||
    bodyBg.body.slimArms !== 0 ||
    bodyBg.body.smallHead !== 0 ||
    bodyBg.body.swanNeck !== 0;

  const clothingDirty =
    bodyBg.clothing.dewrinkle !== 0 ||
    bodyBg.clothing.textureProtect !== defaults.clothing.textureProtect;

  const bgDirty =
    bodyBg.background.mode !== 'original' ||
    bodyBg.background.pureBgClean !== 0 ||
    bodyBg.background.bokehBlur !== 0;

  const relightEnhanceDirty =
    bodyBg.relight.intensity !== 0 ||
    bodyBg.enhance.detail !== 0 ||
    bodyBg.enhance.denoise !== 0;

  return (
    <div className="flex flex-col" data-testid="body-bg-panel">
      {/* Compact Header Bar */}
      <div className="px-3 py-2 border-b border-white/[0.07] bg-[#16181D] flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Layers className="w-3.5 h-3.5 text-[#F5A623] shrink-0" />
          <span className="text-[11.5px] font-medium text-[#ECEEF2] truncate">
            美型 · 服装 · 换背景
          </span>
        </div>
        <button
          type="button"
          onClick={resetBodyBg}
          data-testid="btn-reset-body-bg"
          className="h-[22px] px-2 rounded bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[10.5px] text-[#B8BECA] hover:text-[#F5A623] flex items-center gap-1 transition-colors cursor-pointer shrink-0"
        >
          <RotateCcw className="w-2.5 h-2.5" />
          <span>重置全部</span>
        </button>
      </div>

      {/* 1. Full-Body Reshaping */}
      <CollapsibleSection
        title="全身美型"
        icon={<UserCheck className="w-3.5 h-3.5" />}
        hasChanges={bodyDirty}
        defaultOpen={true}
        onReset={() =>
          setBodyBgParam((b) => {
            Object.assign(b.body, createDefaultBodyBgSettings().body);
          })
        }
      >
        {/* Prominent AI Background Distortion Protection Card */}
        <div
          className={`p-2.5 rounded-lg border transition-colors ${
            bodyBg.body.bgProtect
              ? 'bg-[#1D211B] border-[#22C55E]/30'
              : 'bg-[#15171C] border-white/[0.08]'
          }`}
          data-testid="bg-protect-card"
        >
          <div className="flex items-start gap-2">
            <ShieldCheck
              className={`w-4 h-4 mt-0.5 shrink-0 ${
                bodyBg.body.bgProtect ? 'text-[#22C55E]' : 'text-[#68707E]'
              }`}
            />
            <div className="flex-1 min-w-0">
              <ToggleSwitch
                label="AI 液化背景防畸变"
                description="使用干净背景底板防止瘦腰长腿拉弯背景直线"
                checked={bodyBg.body.bgProtect}
                onChange={(checked) =>
                  setBodyBgParam((b) => {
                    b.body.bgProtect = checked;
                  })
                }
                testId="toggle-bg-protect"
              />
            </div>
          </div>
        </div>

        <ProSlider
          label="一键美型"
          badge="智能"
          value={bodyBg.body.autoShape}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.autoShape = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-auto-shape"
        />
        <ProSlider
          label="全身瘦身"
          value={bodyBg.body.slimBody}
          min={-100}
          max={100}
          bipolar
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.slimBody = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-slim-body"
        />
        <ProSlider
          label="增高长腿"
          value={bodyBg.body.longLegs}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.longLegs = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-long-legs"
        />
        <ProSlider
          label="瘦腰收腹"
          value={bodyBg.body.slimWaist}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.slimWaist = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-slim-waist"
        />
        <ProSlider
          label="瘦手臂"
          value={bodyBg.body.slimArms}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.slimArms = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-slim-arms"
        />
        <ProSlider
          label="小头"
          value={bodyBg.body.smallHead}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.smallHead = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-small-head"
        />
        <ProSlider
          label="天鹅颈"
          value={bodyBg.body.swanNeck}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.body.swanNeck = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-swan-neck"
        />
      </CollapsibleSection>

      {/* 2. Clothing Dewrinkle */}
      <CollapsibleSection
        title="服装整理"
        icon={<Shirt className="w-3.5 h-3.5" />}
        badge={
          <span className="px-1.5 py-[1px] rounded text-[9.5px] font-medium bg-[#F5A623]/15 text-[#FFB84D] border border-[#F5A623]/25">
            L2 AI
          </span>
        }
        hasChanges={clothingDirty}
        defaultOpen={true}
        onReset={() =>
          setBodyBgParam((b) => {
            Object.assign(b.clothing, createDefaultBodyBgSettings().clothing);
          })
        }
      >
        <div className="flex flex-col gap-1.5">
          <ProSlider
            label="AI 服装祛褶皱"
            badge={clothLoading ? '生成中...' : undefined}
            value={bodyBg.clothing.dewrinkle}
            min={0}
            max={100}
            onChange={handleDewrinkleChange}
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-clothing-dewrinkle"
          />
          {clothLoading && (
            <div className="flex items-center gap-1.5 px-2 py-1 rounded bg-[#232018] border border-[#F5A623]/25 text-[10.5px] text-[#FFB84D]">
              <Loader2 className="w-3 h-3 animate-spin shrink-0" />
              <span>AI 正在识别衣物并平滑中低频褶皱...</span>
            </div>
          )}
          {!clothLoading && aiAssets.clothDelta && bodyBg.clothing.dewrinkle > 0 && (
            <div className="flex items-center gap-1.5 text-[10.5px] text-[#4ADE80]">
              <Check className="w-3 h-3 shrink-0" />
              <span>已就绪 · 频域分离完整保留面料与印花</span>
            </div>
          )}
        </div>

        <ProSlider
          label="印花/面料纹理保护"
          value={bodyBg.clothing.textureProtect}
          min={0}
          max={100}
          defaultValue={60}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.clothing.textureProtect = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-clothing-texture-protect"
        />
      </CollapsibleSection>

      {/* 3. Background Retouch, Replacement & Bokeh */}
      <CollapsibleSection
        title="背景精修与换背景"
        icon={<ImageIcon className="w-3.5 h-3.5" />}
        hasChanges={bgDirty}
        defaultOpen={true}
        onReset={() =>
          setBodyBgParam((b) => {
            Object.assign(b.background, createDefaultBodyBgSettings().background);
          })
        }
      >
        {/* Studio Pure Backdrop Cleaning */}
        <div className="flex flex-col gap-1.5">
          <ProSlider
            label="影棚纯色背景精修"
            badge={pureBgLoading ? '精修中...' : '祛脏点/褶皱'}
            value={bodyBg.background.pureBgClean}
            min={0}
            max={100}
            onChange={handlePureBgCleanChange}
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-pure-bg-clean"
          />
          {pureBgLoading && (
            <div className="flex items-center gap-1.5 px-2 py-1 rounded bg-[#232018] border border-[#F5A623]/25 text-[10.5px] text-[#FFB84D]">
              <Loader2 className="w-3 h-3 animate-spin shrink-0" />
              <span>AI 正在自动清理背景脏点与纸面褶皱...</span>
            </div>
          )}
          {!pureBgLoading && aiAssets.pureBgDelta && bodyBg.background.pureBgClean > 0 && (
            <div className="flex items-center gap-1.5 text-[10.5px] text-[#4ADE80]">
              <Check className="w-3 h-3 shrink-0" />
              <span>影棚背景精修层已就绪</span>
            </div>
          )}
        </div>

        <div className="h-px bg-white/[0.06] my-0.5" />

        {/* Background Replacement Mode SegmentedControl */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[#C5CAD4]">更换背景</span>
            {mattingLoading && (
              <span className="flex items-center gap-1 text-[10px] text-[#FFB84D]">
                <Loader2 className="w-2.5 h-2.5 animate-spin" />
                发丝抠图中...
              </span>
            )}
          </div>

          <SegmentedControl<BackgroundMode>
            size="xs"
            value={
              bodyBg.background.mode === 'preset' && DEMO_BACKGROUNDS.length === 0
                ? 'custom'
                : bodyBg.background.mode
            }
            onChange={handleBgModeChange}
            options={
              DEMO_BACKGROUNDS.length > 0
                ? [
                    { value: 'original', label: '原背景' },
                    { value: 'solid', label: '纯色底' },
                    { value: 'preset', label: '实景库' },
                    { value: 'custom', label: '自定义' },
                  ]
                : [
                    { value: 'original', label: '原背景' },
                    { value: 'solid', label: '纯色底' },
                    { value: 'custom', label: '自定义' },
                  ]
            }
          />

          {/* Solid Color Presets + Custom Picker */}
          {bodyBg.background.mode === 'solid' && (
            <div
              className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2"
              data-testid="bg-solid-picker"
            >
              <div className="grid grid-cols-5 gap-1.5">
                {SOLID_BG_PRESETS.map((sw) => {
                  const selected =
                    bodyBg.background.solidColor.toLowerCase() === sw.hex.toLowerCase();
                  return (
                    <button
                      key={sw.hex}
                      type="button"
                      data-testid={`bg-solid-${sw.hex.replace('#', '')}`}
                      onClick={() =>
                        setBodyBgParam((b) => {
                          b.background.mode = 'solid';
                          b.background.solidColor = sw.hex;
                        })
                      }
                      title={`${sw.name} (${sw.hex})`}
                      className={`flex flex-col items-center gap-1 p-1 rounded-md border transition-all cursor-pointer ${
                        selected
                          ? 'bg-[#28241C] border-[#F5A623]'
                          : 'bg-[#1C1F26] border-white/[0.06] hover:border-white/20'
                      }`}
                    >
                      <span
                        className="w-6 h-6 rounded-md ring-1 ring-white/20 shadow-inner"
                        style={{ backgroundColor: sw.hex }}
                      />
                      <span className="text-[9.5px] text-[#C5CAD4] truncate w-full text-center">
                        {sw.name}
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center justify-between gap-2 pt-1 border-t border-white/[0.06]">
                <span className="text-[10.5px] text-[#8D94A2]">自定义底色</span>
                <label className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#22252B] border border-white/[0.08] cursor-pointer">
                  <input
                    type="color"
                    aria-label="自定义背景颜色"
                    value={bodyBg.background.solidColor}
                    onChange={(e) =>
                      setBodyBgParam((b) => {
                        b.background.mode = 'solid';
                        b.background.solidColor = e.target.value;
                      })
                    }
                    className="w-4 h-4 rounded border-0 bg-transparent p-0 cursor-pointer"
                  />
                  <span className="text-[10.5px] font-mono text-[#ECEEF2] uppercase tabular-nums">
                    {bodyBg.background.solidColor}
                  </span>
                </label>
              </div>
            </div>
          )}

          {/* Optional Built-in Preset Scenic Backgrounds (shown only when demo assets are present) */}
          {bodyBg.background.mode === 'preset' && DEMO_BACKGROUNDS.length > 0 && (
            <div className="grid grid-cols-3 gap-1.5" data-testid="bg-preset-gallery">
              {DEMO_BACKGROUNDS.map((bg) => {
                const selected = bodyBg.background.presetBgId === bg.id;
                return (
                  <button
                    key={bg.id}
                    type="button"
                    data-testid={`bg-preset-${bg.id}`}
                    onClick={() => {
                      setBodyBgParam((b) => {
                        b.background.mode = 'preset';
                        b.background.presetBgId = bg.id;
                      });
                      ensureMatting();
                    }}
                    title={`${bg.name} · ${bg.subtitle}`}
                    className={`group relative rounded-md overflow-hidden border text-left transition-all cursor-pointer bg-[#14161A] ${
                      selected
                        ? 'border-[#F5A623] ring-1 ring-[#F5A623]/50 shadow-[0_0_8px_rgba(245,166,35,0.2)]'
                        : 'border-white/[0.08] hover:border-white/25'
                    }`}
                  >
                    <div className="relative w-full h-[58px] overflow-hidden bg-[#1D2026]">
                      <img
                        src={bg.url}
                        alt={bg.name}
                        loading="lazy"
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                      />
                      <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/15 to-transparent" />
                      {selected && (
                        <span className="absolute top-1 right-1 w-4 h-4 rounded-full bg-[#F5A623] text-[#111214] flex items-center justify-center shadow">
                          <Check className="w-2.5 h-2.5 stroke-[3]" />
                        </span>
                      )}
                      <span className="absolute bottom-1 left-1 right-1 text-[10px] font-medium text-white truncate drop-shadow">
                        {bg.name}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Custom Background Upload */}
          {bodyBg.background.mode === 'custom' && (
            <div
              className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2"
              data-testid="bg-custom-uploader"
            >
              <input
                ref={customBgInputRef}
                type="file"
                accept="image/*"
                onChange={handleCustomBgUpload}
                className="hidden"
              />
              {bodyBg.background.customBgUrl && (
                <div className="relative w-full h-[76px] rounded overflow-hidden border border-white/10">
                  <img
                    src={bodyBg.background.customBgUrl}
                    alt="自定义背景预览"
                    className="w-full h-full object-cover"
                  />
                </div>
              )}
              <button
                type="button"
                onClick={() => customBgInputRef.current?.click()}
                data-testid="btn-upload-custom-bg"
                className="w-full h-[28px] rounded-md bg-[#22252B] hover:bg-[#2B2F37] border border-dashed border-white/15 hover:border-[#F5A623]/50 text-[11px] text-[#C5CAD4] hover:text-[#ECEEF2] flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5 text-[#F5A623]" />
                <span>
                  {bodyBg.background.customBgUrl ? '更换自定义背景图' : '上传本地背景图片'}
                </span>
              </button>
            </div>
          )}

          {/* Edge Refinement Sliders */}
          {bodyBg.background.mode !== 'original' && (
            <div className="flex flex-col gap-2 pt-1">
              <ProSlider
                label="边缘羽化"
                value={bodyBg.background.edgeFeather}
                min={0}
                max={100}
                defaultValue={25}
                compact
                onChange={(v) =>
                  setBodyBgParam((b) => {
                    b.background.edgeFeather = v;
                  })
                }
                onDragStart={beginTransaction}
                onDragEnd={commitTransaction}
                testId="slider-edge-feather"
              />
              <ProSlider
                label="去边缘溢色"
                value={bodyBg.background.decontaminate}
                min={0}
                max={100}
                defaultValue={50}
                compact
                onChange={(v) =>
                  setBodyBgParam((b) => {
                    b.background.decontaminate = v;
                  })
                }
                onDragStart={beginTransaction}
                onDragEnd={commitTransaction}
                testId="slider-decontaminate"
              />
              <ProSlider
                label="人景色彩融合"
                value={bodyBg.background.colorMatch}
                min={0}
                max={100}
                defaultValue={35}
                compact
                onChange={(v) =>
                  setBodyBgParam((b) => {
                    b.background.colorMatch = v;
                  })
                }
                onDragStart={beginTransaction}
                onDragEnd={commitTransaction}
                testId="slider-bg-color-match"
              />
            </div>
          )}
        </div>

        <div className="h-px bg-white/[0.06] my-0.5" />

        {/* AI Lens Bokeh */}
        <div className="flex flex-col gap-2">
          <ProSlider
            label="AI 镜头虚化"
            badge="大光圈"
            value={bodyBg.background.bokehBlur}
            min={0}
            max={100}
            onChange={handleBokehChange}
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-bokeh-blur"
          />
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] text-[#8D94A2] shrink-0 flex items-center gap-1">
              <Aperture className="w-3 h-3" />
              光斑风格
            </span>
            <div className="w-[156px]">
              <SegmentedControl<BokehStyle>
                size="xs"
                value={bodyBg.background.bokehStyle}
                onChange={(style) =>
                  setBodyBgParam((b) => {
                    b.background.bokehStyle = style;
                  })
                }
                options={[
                  { value: 'circle', label: '圆形光斑' },
                  { value: 'soft', label: '柔焦光斑' },
                ]}
              />
            </div>
          </div>
        </div>
      </CollapsibleSection>

      {/* 4. AI Relight & Ultra Detail Enhancement */}
      <CollapsibleSection
        title="AI 光线重塑与画质超清"
        icon={<Sun className="w-3.5 h-3.5" />}
        hasChanges={relightEnhanceDirty}
        defaultOpen={false}
        onReset={() =>
          setBodyBgParam((b) => {
            Object.assign(b.relight, createDefaultBodyBgSettings().relight);
            Object.assign(b.enhance, createDefaultBodyBgSettings().enhance);
          })
        }
      >
        <ProSlider
          label="补光强度"
          value={bodyBg.relight.intensity}
          min={0}
          max={100}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.relight.intensity = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-relight-intensity"
        />
        <ProSlider
          label="光源方向"
          value={bodyBg.relight.angle}
          min={-180}
          max={180}
          defaultValue={35}
          unit="°"
          bipolar
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.relight.angle = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-relight-angle"
        />
        <ProSlider
          label="补光色温"
          value={bodyBg.relight.warmth}
          min={-100}
          max={100}
          defaultValue={10}
          bipolar
          trackGradient={TEMP_GRADIENT}
          onChange={(v) =>
            setBodyBgParam((b) => {
              b.relight.warmth = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-relight-warmth"
        />

        <div className="h-px bg-white/[0.06] my-0.5" />

        <ProSlider
          label="AI 画质细节增强"
          badge={enhanceLoading ? '增强中...' : '超清'}
          value={bodyBg.enhance.detail}
          min={0}
          max={100}
          onChange={(v) => {
            setBodyBgParam((b) => {
              b.enhance.detail = v;
            });
            if (v > 0) ensureEnhance();
          }}
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-enhance-detail"
        />
        <ProSlider
          label="AI 降噪平滑"
          value={bodyBg.enhance.denoise}
          min={0}
          max={100}
          onChange={(v) => {
            setBodyBgParam((b) => {
              b.enhance.denoise = v;
            });
            if (v > 0) ensureEnhance();
          }}
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-enhance-denoise"
        />
      </CollapsibleSection>

      {/* 5. AI Inpaint / Manual Liquify / Erase Brush Quick Cards */}
      <CollapsibleSection
        title="AI 消除笔与手动精修"
        icon={<Sparkles className="w-3.5 h-3.5 text-[#F5A623]" />}
        defaultOpen={true}
      >
        <div className="flex flex-col gap-1.5" data-testid="quick-tools-section">
          {QUICK_TOOLS.map((item) => {
            const active = activeTool === item.tool;
            return (
              <button
                key={item.tool}
                type="button"
                data-testid={`quick-tool-${item.tool}`}
                onClick={() => setActiveTool(active ? 'select' : item.tool)}
                className={`w-full p-2.5 rounded-lg border text-left flex items-center gap-2.5 transition-all cursor-pointer ${
                  active
                    ? 'bg-[#292217] border-[#F5A623] shadow-[0_0_12px_rgba(245,166,35,0.18)]'
                    : 'bg-[#1D2026] border-white/[0.07] hover:border-white/20 hover:bg-[#23272F]'
                }`}
              >
                <div
                  className={`w-8 h-8 rounded-md flex items-center justify-center shrink-0 ${
                    active
                      ? 'bg-[#F5A623] text-[#141518]'
                      : 'bg-[#14161B] text-[#C5CAD4]'
                  }`}
                >
                  {item.icon}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`text-[11.5px] font-medium ${
                        active ? 'text-[#FFB84D]' : 'text-[#ECEEF2]'
                      }`}
                    >
                      {item.name}
                    </span>
                    <kbd className="px-1.5 py-[1px] rounded bg-[#121418] border border-white/10 text-[9.5px] font-mono text-[#9BA1AE]">
                      {item.shortcut}
                    </kbd>
                  </div>
                  <p className="text-[10.5px] text-[#7D8594] truncate mt-0.5">
                    {item.desc}
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      </CollapsibleSection>
    </div>
  );
};

export default BodyBgPanel;
