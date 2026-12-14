import React, { useEffect, useState } from 'react';
import {
  Accessibility,
  ArrowUpDown,
  Ban,
  CircleDot,
  Droplet,
  Dumbbell,
  Eye,
  Focus,
  Hourglass,
  Smile,
  Sparkles,
  Sun,
  User,
  UserRound,
  Wand2,
  Waves,
} from 'lucide-react';
import { resolveEffectiveAutoFaceWeights } from '../../engine/liquifyMesh';
import { useEditorStore } from '../../store/useEditorStore';
import { Slider, ToolChipRow, type ToolChipItem } from '../../ui';
import {
  BEAUTY_TOOLS,
  BODY_TOOLS,
  DEFAULT_AUTO_AMOUNT,
  DEFAULT_BODY_AUTO_AMOUNT,
  getEffectiveBodyToolValue,
  getEffectiveFaceToolValue,
  isBodyFieldOverridden,
  isBodySculptActive,
  isFaceBeautyActive,
  isFaceFieldOverridden,
  type BeautyToolId,
  type BodyToolId,
} from './beautyModel';

type BeautySubMode = 'face' | 'body';

const FACE_TOOL_ICONS: Record<BeautyToolId, React.ReactNode> = {
  none: <Ban className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  auto: <Wand2 className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  smooth: <Droplet className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  blemish: <Sparkles className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  whiten: <Sun className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  darkCircles: <CircleDot className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  nasolabial: <Waves className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  eyeBright: <Eye className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  teeth: <Smile className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  slimFace: <UserRound className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  bigEyes: <Focus className="w-[20px] h-[20px]" strokeWidth={1.75} />,
};

const BODY_TOOL_ICONS: Record<BodyToolId, React.ReactNode> = {
  bodyNone: <Ban className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  autoShape: <Wand2 className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  slimArms: <Dumbbell className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  slimWaist: <Hourglass className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  swanNeck: <User className="w-[20px] h-[20px]" strokeWidth={1.75} />,
  longLegs: <ArrowUpDown className="w-[20px] h-[20px]" strokeWidth={1.75} />,
};

export const BeautyTab: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const setBeautyToolValue = useEditorStore((s) => s.setBeautyToolValue);
  const clearBeauty = useEditorStore((s) => s.clearBeauty);
  const setBodyToolValue = useEditorStore((s) => s.setBodyToolValue);
  const clearBodySculpt = useEditorStore((s) => s.clearBodySculpt);
  const triggerEffectFeedback = useEditorStore((s) => s.triggerEffectFeedback);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const faceActive = isFaceBeautyActive(recipe);
  const bodyActive = isBodySculptActive(recipe);

  const [subMode, setSubMode] = useState<BeautySubMode>('face');
  const [selectedFaceId, setSelectedFaceId] = useState<BeautyToolId>(() =>
    faceActive ? ((recipe.beautyAuto?.amount ?? 0) > 0 ? 'auto' : 'smooth') : 'none'
  );
  const [selectedBodyId, setSelectedBodyId] = useState<BodyToolId>(() =>
    bodyActive ? (recipe.bodyBg.body.autoShape > 0 ? 'autoShape' : 'slimArms') : 'bodyNone'
  );

  // If external actions (e.g. AI 一键精修, presets, redo) enable face beauty while on 无美颜, focus active control
  useEffect(() => {
    if (faceActive && selectedFaceId === 'none') {
      setSelectedFaceId((recipe.beautyAuto?.amount ?? 0) > 0 ? 'auto' : 'smooth');
    }
  }, [faceActive, selectedFaceId, recipe.beautyAuto?.amount]);

  useEffect(() => {
    if (bodyActive && selectedBodyId === 'bodyNone') {
      setSelectedBodyId(recipe.bodyBg.body.autoShape > 0 ? 'autoShape' : 'slimArms');
    }
  }, [bodyActive, selectedBodyId, recipe.bodyBg.body.autoShape]);

  const activeFaceTool =
    BEAUTY_TOOLS.find((t) => t.id === selectedFaceId) ??
    BEAUTY_TOOLS.find((t) => t.id === 'smooth') ??
    BEAUTY_TOOLS[0];
  const activeBodyTool =
    BODY_TOOLS.find((t) => t.id === selectedBodyId) ??
    BODY_TOOLS.find((t) => t.id === 'slimArms') ??
    BODY_TOOLS[0];

  const facesCount = activePhoto?.aiAssets.faces.length ?? 0;
  const analysisReady = activePhoto?.aiAssets.status === 'ready';
  const hasNeuralBody = Boolean(activePhoto?.aiAssets.sculptFlow?.body);
  const missingFacesHint = Boolean(
    subMode === 'face' && activeFaceTool.needsFaces && analysisReady && facesCount === 0
  );
  const missingBodyHint = Boolean(
    subMode === 'body' &&
      activeBodyTool.id !== 'bodyNone' &&
      analysisReady &&
      !hasNeuralBody &&
      facesCount === 0
  );

  const handleSelectFaceChip = (id: string) => {
    const toolId = id as BeautyToolId;
    setSelectedFaceId(toolId);
    if (toolId === 'none') {
      clearBeauty();
      return;
    }
    if (toolId === 'auto' && (recipe.beautyAuto?.amount ?? 0) === 0) {
      const autoTool = BEAUTY_TOOLS.find((t) => t.id === 'auto');
      if (autoTool) {
        beginTransaction('beauty:auto');
        setBeautyToolValue(autoTool, DEFAULT_AUTO_AMOUNT);
        commitTransaction();
        triggerEffectFeedback('已应用自然美颜');
      }
    }
  };

  const handleSelectBodyChip = (id: string) => {
    const toolId = id as BodyToolId;
    setSelectedBodyId(toolId);
    if (toolId === 'bodyNone') {
      clearBodySculpt();
      return;
    }
    if (toolId === 'autoShape' && recipe.bodyBg.body.autoShape === 0) {
      const autoTool = BODY_TOOLS.find((t) => t.id === 'autoShape');
      if (autoTool) {
        beginTransaction('body:autoShape');
        setBodyToolValue(autoTool, DEFAULT_BODY_AUTO_AMOUNT);
        commitTransaction();
        triggerEffectFeedback('已应用智能美体');
      }
    }
  };

  // Compute effective AI auto-linked sculpt values so chips & slider feedback show live 自然美颜 / 智能美体 linkage
  const autoSlimAmt = recipe.portrait.global.liquify.autoSlim || 0;
  const sculptFaces = activePhoto?.aiAssets.sculptFlow?.faces ?? [];
  const allChildFaces =
    sculptFaces.length > 0 && sculptFaces.every((f) => f.isChild || (f.elderProb ?? 0) >= 0.45);
  let autoLinkedSlimPct = 0;
  let autoLinkedEyesPct = 0;
  if (autoSlimAmt > 0 && sculptFaces.length > 0) {
    for (const sf of sculptFaces) {
      const eff = resolveEffectiveAutoFaceWeights(sf);
      autoLinkedSlimPct = Math.max(autoLinkedSlimPct, Math.round((autoSlimAmt * eff.slimFace) / 1));
      autoLinkedEyesPct = Math.max(autoLinkedEyesPct, Math.round((autoSlimAmt * eff.bigEyes) / 1));
    }
  } else if (autoSlimAmt > 0 && facesCount > 0) {
    // Fallback preview when faces exist before SculptFlow metadata arrives
    autoLinkedSlimPct = Math.round(autoSlimAmt * 0.36);
    autoLinkedEyesPct = Math.round(autoSlimAmt * 0.18);
  }

  const autoShapeAmt = recipe.bodyBg.body.autoShape || 0;
  const sb = activePhoto?.aiAssets.sculptFlow?.body;
  const autoLinkedBodyMap: Partial<Record<BodyToolId, number>> =
    autoShapeAmt > 0 && sb
      ? {
          slimArms: Math.round(autoShapeAmt * (sb.autoWeights?.slimArms ?? 0)),
          slimWaist: Math.round(autoShapeAmt * (sb.autoWeights?.slimWaist ?? 0)),
          swanNeck: Math.round(autoShapeAmt * (sb.autoWeights?.swanNeck ?? 0)),
          longLegs: Math.round(autoShapeAmt * (sb.legParams?.autoLongLegs ?? 0)),
        }
      : {};

  const faceChipItems: ToolChipItem[] = BEAUTY_TOOLS.map((tool) => {
    const effVal = getEffectiveFaceToolValue(recipe, tool, autoLinkedSlimPct, autoLinkedEyesPct);
    return {
      id: tool.id,
      label: tool.label,
      icon: FACE_TOOL_ICONS[tool.id],
      activeDot: tool.id === 'none' ? !faceActive : effVal > 0,
    };
  });

  const bodyChipItems: ToolChipItem[] = BODY_TOOLS.map((tool) => {
    const effVal = getEffectiveBodyToolValue(recipe, tool, autoLinkedBodyMap);
    return {
      id: tool.id,
      label: tool.label,
      icon: BODY_TOOL_ICONS[tool.id],
      activeDot: tool.id === 'bodyNone' ? !bodyActive : effVal > 0,
    };
  });

  const isFaceMode = subMode === 'face';
  const sliderLabel = isFaceMode ? activeFaceTool.label : activeBodyTool.label;
  const sliderValue = isFaceMode
    ? getEffectiveFaceToolValue(recipe, activeFaceTool, autoLinkedSlimPct, autoLinkedEyesPct)
    : getEffectiveBodyToolValue(recipe, activeBodyTool, autoLinkedBodyMap);
  const sliderDisabled = isFaceMode
    ? activeFaceTool.id === 'none'
    : activeBodyTool.id === 'bodyNone';

  let autoLinkHint: string | null = null;
  if (isFaceMode && !missingFacesHint) {
    if (
      activeFaceTool.id === 'auto' &&
      (recipe.beautyAuto?.amount ?? 0) > 0 &&
      activePhoto?.aiAssets.recommendedBeauty
    ) {
      autoLinkHint = '已按肤色、肤质与五官定制千人千面方案';
    } else if (autoSlimAmt > 0 && (activeFaceTool.id === 'slimFace' || activeFaceTool.id === 'bigEyes')) {
      const fieldKey = activeFaceTool.id === 'slimFace' ? 'liquify.slimFace' : 'liquify.bigEyes';
      const linkedPct = activeFaceTool.id === 'slimFace' ? autoLinkedSlimPct : autoLinkedEyesPct;
      const overridden = isFaceFieldOverridden(recipe, fieldKey);
      if (allChildFaces && !overridden) {
        autoLinkHint = `儿童/长辈自动保护中（默认 0 · 向右拖动可手动微调）`;
      } else if (!overridden && linkedPct > 0) {
        autoLinkHint = 'AI 按脸型智能设定（向左可减弱至 0，向右可增强）';
      } else if (overridden) {
        autoLinkHint =
          sliderValue === 0
            ? '已手动关闭（点「无美颜」或重新开启自然美颜可恢复）'
            : '已按当前滑块数值生效（独立于自然美颜）';
      }
    }
  } else if (!isFaceMode && !missingBodyHint && autoShapeAmt > 0 && activeBodyTool.field && activeBodyTool.field !== 'autoShape') {
    const linkedBodyPct = autoLinkedBodyMap[activeBodyTool.id] ?? 0;
    const overridden = isBodyFieldOverridden(recipe, activeBodyTool.field);
    const visKeyMap: Record<string, keyof NonNullable<typeof sb>['visibility']> = {
      slimArms: 'arms',
      slimWaist: 'waist',
      swanNeck: 'neck',
      longLegs: 'legs',
    };
    const visKey = visKeyMap[activeBodyTool.id];
    const partVis = visKey && sb?.visibility ? sb.visibility[visKey] : 1;
    if (sb?.subjectProtected && !overridden) {
      autoLinkHint = '儿童/长辈自动保护中（默认 0 · 向右拖动可手动微调）';
    } else if (!overridden && linkedBodyPct > 0) {
      autoLinkHint = 'AI 按身形智能设定（向左可减弱至 0，向右可增强）';
    } else if (!overridden && sb && partVis < 0.35) {
      autoLinkHint = '当前构图未露出该部位（默认 0 · 可手动微调）';
    } else if (overridden) {
      autoLinkHint =
        sliderValue === 0 ? '已手动关闭该部位塑形' : '已按当前滑块数值生效（独立于智能美体）';
    }
  }

  return (
    <div data-testid="beauty-tab" className="w-full pt-1 pb-2 flex flex-col gap-1.5">
      {/* Compact 面部 / 美体 sub-mode pill switcher */}
      <div className="px-4 flex justify-center">
        <div
          role="tablist"
          aria-label="美颜模式切换"
          className="inline-flex items-center gap-1 p-0.5 rounded-full bg-[#17191F] border border-white/[0.07]"
        >
          {(
            [
              { id: 'face' as const, label: '面部', icon: <Sparkles className="w-3.5 h-3.5" />, dot: faceActive },
              { id: 'body' as const, label: '美体', icon: <Accessibility className="w-3.5 h-3.5" />, dot: bodyActive },
            ] as const
          ).map((item) => {
            const active = subMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`beauty-sub-${item.id}`}
                onClick={() => setSubMode(item.id)}
                className={`relative min-h-[28px] px-4 rounded-full text-[12px] font-medium flex items-center gap-1.5 transition-colors ${
                  active
                    ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold shadow-[0_2px_8px_rgba(255,138,101,0.28)]'
                    : 'text-[#A8AEBC] hover:text-white active:bg-white/[0.06]'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
                {item.dot && (
                  <span
                    data-testid={`beauty-sub-dot-${item.id}`}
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

      {/* Single active slider */}
      <div className="px-4">
        <Slider
          label={sliderLabel}
          value={sliderValue}
          min={0}
          max={100}
          defaultValue={0}
          disabled={sliderDisabled}
          onChangeStart={() =>
            beginTransaction(isFaceMode ? `beauty:${activeFaceTool.id}` : `body:${activeBodyTool.id}`)
          }
          onChange={(v) => {
            if (isFaceMode) {
              setBeautyToolValue(activeFaceTool, v);
            } else {
              setBodyToolValue(activeBodyTool, v);
            }
          }}
          onChangeEnd={commitTransaction}
          testId={isFaceMode ? 'beauty-slider' : 'body-slider'}
        />
        {missingFacesHint && (
          <p className="text-[12px] text-[#8E94A3] text-center -mt-1 mb-1">
            未检测到人脸，{activeFaceTool.label}暂不生效
          </p>
        )}
        {missingBodyHint && (
          <p className="text-[12px] text-[#8E94A3] text-center -mt-1 mb-1">
            未检测到人物主体，{activeBodyTool.label}暂不生效
          </p>
        )}
        {autoLinkHint && (
          <p data-testid="beauty-auto-link-hint" className="text-[11px] text-[#FFAD92]/90 text-center -mt-1 mb-1">
            {autoLinkHint}
          </p>
        )}
      </div>

      {/* Tool chips */}
      <ToolChipRow
        items={isFaceMode ? faceChipItems : bodyChipItems}
        selectedId={isFaceMode ? selectedFaceId : selectedBodyId}
        onSelect={isFaceMode ? handleSelectFaceChip : handleSelectBodyChip}
      />
    </div>
  );
};
