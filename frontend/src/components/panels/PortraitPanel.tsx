import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Brush,
  Eye,
  Heart,
  Loader2,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Scissors,
  Smile,
  Sparkles,
  User,
  Users,
  Wand2,
} from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import {
  createDefaultPortraitSettings,
  resolvePortraitForFace,
  type DetectedFace,
  type LipstickFinish,
} from '../../types/recipe';
import { CollapsibleSection } from '../common/CollapsibleSection';
import { ProSlider } from '../common/ProSlider';
import { SegmentedControl } from '../common/SegmentedControl';
import {
  BLUSH_SWATCHES,
  formatFaceRoleLabel,
  LIPSTICK_FINISH_OPTIONS,
  LIPSTICK_SWATCHES,
  MAKEUP_QUICK_PRESETS,
  SKIN_WARMTH_GRADIENT,
} from './panelConstants';

type LiquifySubTab = 'face' | 'eyes' | 'nose' | 'mouth';

function hasNumericChanges<T extends object>(cur: T, def: T): boolean {
  for (const key of Object.keys(def) as Array<keyof T>) {
    if (cur[key] !== def[key]) return true;
  }
  return false;
}

const FaceAvatar: React.FC<{
  face: DetectedFace;
  photoUrl: string;
  label: string;
}> = ({ face, photoUrl, label }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [drawn, setDrawn] = useState(false);

  useEffect(() => {
    if (face.thumbnailDataUrl) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const [bx, by, bw, bh] = face.bbox;
      const padX = bw * 0.22;
      const padY = bh * 0.22;
      const sx = Math.max(0, (bx - padX) * img.naturalWidth);
      const sy = Math.max(0, (by - padY) * img.naturalHeight);
      const sw = Math.min(img.naturalWidth - sx, (bw + padX * 2) * img.naturalWidth);
      const sh = Math.min(img.naturalHeight - sy, (bh + padY * 2) * img.naturalHeight);

      if (sw > 4 && sh > 4) {
        const side = Math.min(sw, sh);
        const cx = sx + (sw - side) / 2;
        const cy = sy + (sh - side) / 2;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, cx, cy, side, side, 0, 0, canvas.width, canvas.height);
        setDrawn(true);
      }
    };
    img.src = photoUrl;
    return () => {
      cancelled = true;
    };
  }, [face.thumbnailDataUrl, face.bbox, photoUrl]);

  if (face.thumbnailDataUrl) {
    return (
      <img
        src={face.thumbnailDataUrl}
        alt={label}
        className="w-full h-full object-cover"
      />
    );
  }

  return (
    <>
      <canvas
        ref={canvasRef}
        width={64}
        height={64}
        className={`w-full h-full object-cover ${drawn ? 'block' : 'hidden'}`}
      />
      {!drawn && <User className="w-4 h-4 text-[#9BA1AE]" />}
    </>
  );
};

export const PortraitPanel: React.FC = () => {
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );
  const activeTool = useEditorStore((s) => s.activeTool);
  const setActiveTool = useEditorStore((s) => s.setActiveTool);
  const showFaceOverlay = useEditorStore((s) => s.showFaceOverlay);
  const setShowFaceOverlay = useEditorStore((s) => s.setShowFaceOverlay);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const setPortraitParam = useEditorStore((s) => s.setPortraitParam);
  const setActiveFaceId = useEditorStore((s) => s.setActiveFaceId);
  const resetFaceOverride = useEditorStore((s) => s.resetFaceOverride);
  const resetPortrait = useEditorStore((s) => s.resetPortrait);
  const triggerAnalyzePortrait = useEditorStore((s) => s.triggerAnalyzePortrait);

  const [liquifyTab, setLiquifyTab] = useState<LiquifySubTab>('face');

  const defaults = useMemo(() => createDefaultPortraitSettings(), []);

  if (!activePhoto) {
    return (
      <div className="p-6 text-center text-[11.5px] text-[#7D8594]">
        请先选择一张人像照片
      </div>
    );
  }

  const portraitRecipe = activePhoto.recipe.portrait;
  const faces = activePhoto.aiAssets.faces ?? [];
  const activeFaceId =
    portraitRecipe.activeFaceId === 'all' ||
    faces.some((f) => f.id === portraitRecipe.activeFaceId)
      ? portraitRecipe.activeFaceId
      : 'all';

  const current = resolvePortraitForFace(portraitRecipe, activeFaceId);
  const isSingleFaceMode = activeFaceId !== 'all';
  const activeOverride = isSingleFaceMode
    ? portraitRecipe.faceOverrides[activeFaceId]
    : undefined;
  const hasActiveFaceOverride = Boolean(
    activeOverride && Object.keys(activeOverride).length > 0
  );

  const isAnalyzing =
    activePhoto.aiAssets.status === 'analyzing' ||
    Boolean(aiTaskLoading[`analyze:${activePhoto.id}`]);

  const blemishDirty = hasNumericChanges(current.blemish, defaults.blemish);
  const skinDirty = hasNumericChanges(current.skin, defaults.skin);
  const liquifyDirty = hasNumericChanges(current.liquify, defaults.liquify);
  const eyesTeethDirty = hasNumericChanges(current.eyesTeeth, defaults.eyesTeeth);
  const makeupDirty =
    current.makeup.lipstick > 0 ||
    current.makeup.blush > 0 ||
    current.makeup.contour > 0 ||
    current.makeup.highlight > 0 ||
    current.makeup.eyeshadow > 0 ||
    current.makeup.eyeliner > 0 ||
    current.makeup.eyebrow > 0;
  const hairDirty = hasNumericChanges(current.hair, defaults.hair);

  const eraseActive = activeTool === 'erase';

  return (
    <div className="flex flex-col" data-testid="portrait-panel">
      {/* Multi-Face Selector & Per-Face Override Header (Signature Ceivi Studio Feature) */}
      <div
        className="px-3 py-2.5 border-b border-white/[0.07] bg-[#16181D] flex flex-col gap-2"
        data-testid="face-selector-bar"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <ScanFace className="w-3.5 h-3.5 text-[#F5A623] shrink-0" />
            <span className="text-[11.5px] font-medium text-[#ECEEF2] truncate">
              人像分角色精修
            </span>
            <span className="px-1.5 py-[1px] rounded text-[10px] bg-white/[0.06] text-[#9BA1AE] tabular-nums shrink-0">
              {isAnalyzing ? '识别中...' : `${faces.length} 张人脸`}
            </span>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => setShowFaceOverlay(!showFaceOverlay)}
              title={showFaceOverlay ? '隐藏画布人脸框' : '在画布显示人脸框'}
              data-testid="btn-toggle-face-overlay"
              className={`h-[22px] px-1.5 rounded border text-[10.5px] flex items-center gap-1 transition-colors cursor-pointer ${
                showFaceOverlay
                  ? 'bg-[#F5A623]/20 border-[#F5A623] text-[#FFB84D]'
                  : 'bg-[#22252B] hover:bg-[#2B2F37] border-white/[0.08] text-[#B8BECA] hover:text-[#ECEEF2]'
              }`}
            >
              <ScanFace className="w-2.5 h-2.5" />
            </button>
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={() => void triggerAnalyzePortrait(activePhoto.id, true)}
              title="重新识别人脸与语义蒙版"
              data-testid="btn-reanalyze-faces"
              className="h-[22px] px-1.5 rounded bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[10.5px] text-[#B8BECA] hover:text-[#ECEEF2] flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-50"
            >
              {isAnalyzing ? (
                <Loader2 className="w-2.5 h-2.5 animate-spin text-[#F5A623]" />
              ) : (
                <RefreshCw className="w-2.5 h-2.5" />
              )}
              <span>重识</span>
            </button>
            <button
              type="button"
              onClick={resetPortrait}
              title={isSingleFaceMode ? '重置当前人物参数' : '一键重置全部人像参数'}
              data-testid="btn-reset-portrait"
              className="h-[22px] px-1.5 rounded bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[10.5px] text-[#B8BECA] hover:text-[#F5A623] flex items-center gap-1 transition-colors cursor-pointer"
            >
              <RotateCcw className="w-2.5 h-2.5" />
              <span>重置</span>
            </button>
          </div>
        </div>

        {/* Avatar Selector Strip: "全部人物" + Detected Face Avatars */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          <button
            type="button"
            data-testid="face-btn-all"
            onClick={() => setActiveFaceId('all')}
            className={`shrink-0 flex flex-col items-center gap-1 p-1.5 rounded-lg border transition-all cursor-pointer min-w-[60px] ${
              activeFaceId === 'all'
                ? 'bg-[#28241C] border-[#F5A623] text-[#FFB84D] shadow-[0_0_8px_rgba(245,166,35,0.2)]'
                : 'bg-[#20232A] border-white/[0.07] text-[#9BA1AE] hover:border-white/20 hover:text-[#ECEEF2]'
            }`}
          >
            <div
              className={`w-8 h-8 rounded-md flex items-center justify-center ${
                activeFaceId === 'all' ? 'bg-[#F5A623]/20 text-[#F5A623]' : 'bg-[#15171C]'
              }`}
            >
              <Users className="w-4 h-4" />
            </div>
            <span className="text-[10px] font-medium whitespace-nowrap">全部人物</span>
          </button>

          {faces.map((face, idx) => {
            const selected = activeFaceId === face.id;
            const faceHasOv = Boolean(
              portraitRecipe.faceOverrides[face.id] &&
                Object.keys(portraitRecipe.faceOverrides[face.id]).length > 0
            );
            const displayLabel = face.label || formatFaceRoleLabel(face.role, idx);
            return (
              <button
                key={face.id}
                type="button"
                data-testid={`face-btn-${face.id}`}
                onClick={() => setActiveFaceId(face.id)}
                title={`点击单独精修：${displayLabel}`}
                className={`relative shrink-0 flex flex-col items-center gap-1 p-1.5 rounded-lg border transition-all cursor-pointer min-w-[66px] max-w-[84px] ${
                  selected
                    ? 'bg-[#28241C] border-[#F5A623] text-[#FFB84D] shadow-[0_0_8px_rgba(245,166,35,0.2)]'
                    : 'bg-[#20232A] border-white/[0.07] text-[#9BA1AE] hover:border-white/20 hover:text-[#ECEEF2]'
                }`}
              >
                <div className="relative w-8 h-8 rounded-md overflow-hidden bg-[#15171C] flex items-center justify-center ring-1 ring-white/10">
                  <FaceAvatar
                    face={face}
                    photoUrl={activePhoto.originalUrl}
                    label={displayLabel}
                  />
                </div>
                <span className="text-[10px] font-medium truncate max-w-[74px]">
                  {displayLabel}
                </span>
                {faceHasOv && (
                  <span
                    className="absolute top-1 right-1 w-2 h-2 rounded-full bg-[#F5A623] ring-2 ring-[#16181D]"
                    title="已独立覆写参数"
                  />
                )}
              </button>
            );
          })}
        </div>

        {/* Single-Face Mode Indicator Banner */}
        {isSingleFaceMode && (
          <div
            className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-md bg-[#262116] border border-[#F5A623]/30 text-[10.5px]"
            data-testid="single-face-override-banner"
          >
            <div className="flex items-center gap-1.5 min-w-0">
              <span className="w-1.5 h-1.5 rounded-full bg-[#F5A623] shrink-0" />
              <span className="text-[#FFD080] truncate">
                {hasActiveFaceOverride ? '已独立覆写此人物参数' : '单人精修模式（当前跟随全局）'}
              </span>
            </div>
            {hasActiveFaceOverride && (
              <button
                type="button"
                data-testid="btn-reset-face-override"
                onClick={() => resetFaceOverride(activeFaceId)}
                className="shrink-0 px-1.5 py-0.5 rounded bg-[#F5A623]/20 hover:bg-[#F5A623]/30 text-[#FFB84D] font-medium transition-colors cursor-pointer"
              >
                还原跟随全局
              </button>
            )}
          </div>
        )}
      </div>

      {/* 1. Blemish Removal */}
      <CollapsibleSection
        title="祛除瑕疵"
        icon={<Wand2 className="w-3.5 h-3.5" />}
        hasChanges={blemishDirty}
        defaultOpen={true}
        rightSlot={
          <button
            type="button"
            data-testid="btn-erase-brush-shortcut"
            title="局部擦回画笔 (快捷键 B)：涂抹保护不想被祛瑕或磨皮覆盖的区域"
            onClick={(e) => {
              e.stopPropagation();
              setActiveTool(eraseActive ? 'select' : 'erase');
            }}
            className={`h-[20px] px-1.5 rounded border text-[10px] flex items-center gap-1 transition-colors cursor-pointer ${
              eraseActive
                ? 'bg-[#F5A623]/20 border-[#F5A623] text-[#FFB84D]'
                : 'bg-[#22252B] border-white/[0.08] text-[#9BA1AE] hover:text-[#ECEEF2]'
            }`}
          >
            <Brush className="w-2.5 h-2.5" />
            <span>擦回 B</span>
          </button>
        }
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.blemish, createDefaultPortraitSettings().blemish);
          })
        }
      >
        <ProSlider
          label="祛斑祛痘"
          value={current.blemish.acne}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.acne = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-acne"
        />
        <ProSlider
          label="祛黑眼圈"
          value={current.blemish.darkCircles}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.darkCircles = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-dark-circles"
        />
        <ProSlider
          label="祛法令纹"
          value={current.blemish.nasolabial}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.nasolabial = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-nasolabial"
        />
        <ProSlider
          label="祛抬头纹"
          value={current.blemish.foreheadLines}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.foreheadLines = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-forehead-lines"
        />
        <ProSlider
          label="祛鱼尾纹"
          value={current.blemish.crowsFeet}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.crowsFeet = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-crows-feet"
        />
        <ProSlider
          label="祛颈纹"
          value={current.blemish.neckLines}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.neckLines = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-neck-lines"
        />
        <ProSlider
          label="祛油光"
          value={current.blemish.oilShine}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.oilShine = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-oil-shine"
        />
        <ProSlider
          label="祛双下巴"
          value={current.blemish.doubleChin}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.blemish.doubleChin = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-double-chin"
        />
      </CollapsibleSection>

      {/* 2. Skin Retouching */}
      <CollapsibleSection
        title="皮肤调整"
        icon={<Sparkles className="w-3.5 h-3.5 text-[#F5A623]" />}
        hasChanges={skinDirty}
        defaultOpen={true}
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.skin, createDefaultPortraitSettings().skin);
          })
        }
      >
        <ProSlider
          label="中性灰磨皮"
          badge="推荐·保毛孔"
          value={current.skin.neutralGray}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.neutralGray = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-neutral-gray"
        />
        <ProSlider
          label="质感磨皮"
          value={current.skin.smooth}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.smooth = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-smooth"
        />
        <ProSlider
          label="面部立体感"
          value={current.skin.skin3D}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.skin3D = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-3d"
        />
        <ProSlider
          label="纹理保留"
          value={current.skin.texturePreserve}
          min={0}
          max={100}
          defaultValue={60}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.texturePreserve = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-texture-preserve"
        />
        <ProSlider
          label="全身肤色统一"
          value={current.skin.toneUnify}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.toneUnify = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-tone-unify"
        />

        <div className="h-px bg-white/[0.06] my-0.5" />

        <ProSlider
          label="皮肤美白"
          value={current.skin.whiten}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.whiten = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-whiten"
        />
        <ProSlider
          label="肤色透亮"
          value={current.skin.clarity}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.clarity = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-clarity"
        />
        <ProSlider
          label="红润"
          value={current.skin.rosy}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.rosy = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-rosy"
        />
        <ProSlider
          label="肤色冷暖"
          value={current.skin.warmth}
          min={-100}
          max={100}
          bipolar
          trackGradient={SKIN_WARMTH_GRADIENT}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.skin.warmth = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-skin-warmth"
        />
      </CollapsibleSection>

      {/* 3. Facial Reshape (3D Liquify) with 4 clean sub-tabs */}
      <CollapsibleSection
        title="面部重塑（3D 液化）"
        icon={<Smile className="w-3.5 h-3.5" />}
        hasChanges={liquifyDirty}
        defaultOpen={true}
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.liquify, createDefaultPortraitSettings().liquify);
          })
        }
      >
        <SegmentedControl<LiquifySubTab>
          value={liquifyTab}
          onChange={setLiquifyTab}
          size="xs"
          options={[
            { value: 'face', label: '脸型' },
            { value: 'eyes', label: '眼睛' },
            { value: 'nose', label: '鼻子' },
            { value: 'mouth', label: '嘴巴' },
          ]}
        />

        {liquifyTab === 'face' && (
          <div className="flex flex-col gap-2.5 pt-0.5" data-testid="liquify-tab-face">
            <ProSlider
              label="一键小脸"
              badge="智能"
              value={current.liquify.autoSlim}
              min={0}
              max={100}
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.autoSlim = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-auto-slim"
            />
            <ProSlider
              label="瘦脸"
              value={current.liquify.slimFace}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.slimFace = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-slim-face"
            />
            <ProSlider
              label="窄脸"
              value={current.liquify.narrowFace}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.narrowFace = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-narrow-face"
            />
            <ProSlider
              label="小脸"
              value={current.liquify.smallFace}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.smallFace = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-small-face"
            />
            <ProSlider
              label="下颌线"
              value={current.liquify.jawline}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.jawline = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-jawline"
            />
            <ProSlider
              label="下巴长短"
              value={current.liquify.chinLength}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.chinLength = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-chin-length"
            />
            <ProSlider
              label="颧骨"
              value={current.liquify.cheekbone}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.cheekbone = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-cheekbone"
            />
            <ProSlider
              label="太阳穴"
              value={current.liquify.temple}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.temple = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-temple"
            />
            <ProSlider
              label="额头"
              value={current.liquify.forehead}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.forehead = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-forehead"
            />
          </div>
        )}

        {liquifyTab === 'eyes' && (
          <div className="flex flex-col gap-2.5 pt-0.5" data-testid="liquify-tab-eyes">
            <ProSlider
              label="大眼"
              value={current.liquify.bigEyes}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.bigEyes = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-big-eyes"
            />
            <ProSlider
              label="眼距"
              value={current.liquify.eyeDistance}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.eyeDistance = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-eye-distance"
            />
            <ProSlider
              label="眼角倾斜"
              value={current.liquify.eyeTilt}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.eyeTilt = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-eye-tilt"
            />
            <ProSlider
              label="眼睑下至"
              value={current.liquify.lowerEyelid}
              min={0}
              max={100}
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.lowerEyelid = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-lower-eyelid"
            />
          </div>
        )}

        {liquifyTab === 'nose' && (
          <div className="flex flex-col gap-2.5 pt-0.5" data-testid="liquify-tab-nose">
            <ProSlider
              label="瘦鼻"
              value={current.liquify.slimNose}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.slimNose = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-slim-nose"
            />
            <ProSlider
              label="鼻翼"
              value={current.liquify.noseWing}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.noseWing = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-nose-wing"
            />
            <ProSlider
              label="鼻头"
              value={current.liquify.noseTip}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.noseTip = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-nose-tip"
            />
          </div>
        )}

        {liquifyTab === 'mouth' && (
          <div className="flex flex-col gap-2.5 pt-0.5" data-testid="liquify-tab-mouth">
            <ProSlider
              label="微笑嘴角"
              value={current.liquify.smile}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.smile = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-smile"
            />
            <ProSlider
              label="嘴宽"
              value={current.liquify.mouthWidth}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.mouthWidth = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mouth-width"
            />
            <ProSlider
              label="丰唇"
              value={current.liquify.lipPlump}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                setPortraitParam((p) => {
                  p.liquify.lipPlump = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-lip-plump"
            />
          </div>
        )}
      </CollapsibleSection>

      {/* 4. Eyes & Teeth */}
      <CollapsibleSection
        title="眼睛与牙齿"
        icon={<Eye className="w-3.5 h-3.5" />}
        hasChanges={eyesTeethDirty}
        defaultOpen={false}
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.eyesTeeth, createDefaultPortraitSettings().eyesTeeth);
          })
        }
      >
        <ProSlider
          label="亮眼"
          value={current.eyesTeeth.eyeBright}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.eyesTeeth.eyeBright = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-eye-bright"
        />
        <ProSlider
          label="眼神光"
          value={current.eyesTeeth.catchlight}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.eyesTeeth.catchlight = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-catchlight"
        />
        <ProSlider
          label="眼白祛红血丝"
          value={current.eyesTeeth.removeRedVein}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.eyesTeeth.removeRedVein = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-remove-red-vein"
        />
        <ProSlider
          label="牙齿美白"
          value={current.eyesTeeth.teethWhiten}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.eyesTeeth.teethWhiten = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-teeth-whiten"
        />
        <ProSlider
          label="牙齿洁净"
          value={current.eyesTeeth.teethClean}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.eyesTeeth.teethClean = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-teeth-clean"
        />
      </CollapsibleSection>

      {/* 5. Exquisite Makeup */}
      <CollapsibleSection
        title="精致妆容"
        icon={<Heart className="w-3.5 h-3.5" />}
        hasChanges={makeupDirty}
        defaultOpen={false}
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.makeup, createDefaultPortraitSettings().makeup);
          })
        }
      >
        {/* One-Click Full Makeup Pills */}
        <div className="flex flex-wrap gap-1.5" data-testid="makeup-quick-presets">
          {MAKEUP_QUICK_PRESETS.map((preset) => {
            const isSelected =
              preset.id === 'none'
                ? current.makeup.presetId === null && !makeupDirty
                : current.makeup.presetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                data-testid={`makeup-preset-${preset.id}`}
                onClick={() =>
                  setPortraitParam((p) => {
                    Object.assign(p.makeup, preset.patch);
                  })
                }
                className={`h-[24px] px-2 rounded-full border text-[10.5px] font-medium flex items-center gap-1.5 transition-all cursor-pointer ${
                  isSelected
                    ? 'bg-[#F5A623]/20 border-[#F5A623] text-[#FFB84D]'
                    : 'bg-[#20232A] border-white/[0.08] text-[#B8BECA] hover:border-white/20 hover:text-[#ECEEF2]'
                }`}
              >
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ backgroundColor: preset.swatch }}
                />
                <span>{preset.label}</span>
              </button>
            );
          })}
        </div>

        {/* Lipstick + 6 Swatches + Finish */}
        <div className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2">
          <ProSlider
            label="口红"
            value={current.makeup.lipstick}
            min={0}
            max={100}
            compact
            onChange={(v) =>
              setPortraitParam((p) => {
                p.makeup.lipstick = v;
              })
            }
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-lipstick"
          />

          <div className="flex items-center justify-between gap-2">
            <span className="text-[10.5px] text-[#8D94A2] shrink-0">色号</span>
            <div className="flex items-center gap-1.5">
              {LIPSTICK_SWATCHES.map((sw) => {
                const active =
                  current.makeup.lipstickColor.toLowerCase() === sw.hex.toLowerCase();
                return (
                  <button
                    key={sw.hex}
                    type="button"
                    title={sw.name}
                    onClick={() =>
                      setPortraitParam((p) => {
                        p.makeup.lipstickColor = sw.hex;
                        if (p.makeup.lipstick === 0) p.makeup.lipstick = 45;
                      })
                    }
                    className={`w-5 h-5 rounded-full transition-transform cursor-pointer ${
                      active
                        ? 'scale-110 ring-2 ring-[#F5A623] ring-offset-1 ring-offset-[#14161B]'
                        : 'ring-1 ring-white/20 hover:scale-105'
                    }`}
                    style={{ backgroundColor: sw.hex }}
                  />
                );
              })}
            </div>
          </div>

          <SegmentedControl<LipstickFinish>
            size="xs"
            value={current.makeup.lipstickFinish}
            onChange={(finish) =>
              setPortraitParam((p) => {
                p.makeup.lipstickFinish = finish;
              })
            }
            options={LIPSTICK_FINISH_OPTIONS}
          />
        </div>

        {/* Blush + 4 Swatches */}
        <div className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2">
          <ProSlider
            label="腮红"
            value={current.makeup.blush}
            min={0}
            max={100}
            compact
            onChange={(v) =>
              setPortraitParam((p) => {
                p.makeup.blush = v;
              })
            }
            onDragStart={beginTransaction}
            onDragEnd={commitTransaction}
            testId="slider-blush"
          />
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10.5px] text-[#8D94A2] shrink-0">颊彩色板</span>
            <div className="flex items-center gap-1.5">
              {BLUSH_SWATCHES.map((sw) => {
                const active =
                  current.makeup.blushColor.toLowerCase() === sw.hex.toLowerCase();
                return (
                  <button
                    key={sw.hex}
                    type="button"
                    title={sw.name}
                    onClick={() =>
                      setPortraitParam((p) => {
                        p.makeup.blushColor = sw.hex;
                        if (p.makeup.blush === 0) p.makeup.blush = 35;
                      })
                    }
                    className={`w-5 h-5 rounded-full transition-transform cursor-pointer ${
                      active
                        ? 'scale-110 ring-2 ring-[#F5A623] ring-offset-1 ring-offset-[#14161B]'
                        : 'ring-1 ring-white/20 hover:scale-105'
                    }`}
                    style={{ backgroundColor: sw.hex }}
                  />
                );
              })}
            </div>
          </div>
        </div>

        <ProSlider
          label="修容"
          value={current.makeup.contour}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.makeup.contour = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-contour"
        />
        <ProSlider
          label="高光"
          value={current.makeup.highlight}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.makeup.highlight = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-highlight"
        />
        <ProSlider
          label="眼影"
          value={current.makeup.eyeshadow}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.makeup.eyeshadow = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-eyeshadow"
        />
        <ProSlider
          label="眼线"
          value={current.makeup.eyeliner}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.makeup.eyeliner = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-eyeliner"
        />
        <ProSlider
          label="眉毛加深"
          value={current.makeup.eyebrow}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.makeup.eyebrow = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-eyebrow"
        />
      </CollapsibleSection>

      {/* 6. Hair Adjustments */}
      <CollapsibleSection
        title="头发调整"
        icon={<Scissors className="w-3.5 h-3.5" />}
        hasChanges={hairDirty}
        defaultOpen={false}
        onReset={() =>
          setPortraitParam((p) => {
            Object.assign(p.hair, createDefaultPortraitSettings().hair);
          })
        }
      >
        <ProSlider
          label="高颅顶蓬松"
          value={current.hair.crownVolume}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.hair.crownVolume = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-crown-volume"
        />
        <ProSlider
          label="发际线填充"
          value={current.hair.hairlineFill}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.hair.hairlineFill = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-hairline-fill"
        />
        <ProSlider
          label="头发柔顺光泽"
          value={current.hair.glossySmooth}
          min={0}
          max={100}
          onChange={(v) =>
            setPortraitParam((p) => {
              p.hair.glossySmooth = v;
            })
          }
          onDragStart={beginTransaction}
          onDragEnd={commitTransaction}
          testId="slider-hair-glossy"
        />
      </CollapsibleSection>
    </div>
  );
};

export default PortraitPanel;
