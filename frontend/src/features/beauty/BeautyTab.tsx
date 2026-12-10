import React, { useEffect, useState } from 'react';
import {
  Ban,
  CircleDot,
  Droplet,
  Eye,
  Focus,
  Loader2,
  Smile,
  Sparkles,
  Sun,
  UserRound,
  Wand2,
  Waves,
} from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import { Slider, Toggle, ToolChipRow, type ToolChipItem } from '../../ui';
import {
  BEAUTY_TOOLS,
  DEFAULT_AUTO_AMOUNT,
  getBeautyToolValue,
  isBeautyActive,
  type BeautyToolId,
} from './beautyModel';

const TOOL_ICONS: Record<BeautyToolId, React.ReactNode> = {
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

export const BeautyTab: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const serverFeatures = useEditorStore((s) => s.serverFeatures);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const setBeautyToolValue = useEditorStore((s) => s.setBeautyToolValue);
  const clearBeauty = useEditorStore((s) => s.clearBeauty);
  const toggleDeepRetouch = useEditorStore((s) => s.toggleDeepRetouch);
  const triggerEffectFeedback = useEditorStore((s) => s.triggerEffectFeedback);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const addToast = useEditorStore((s) => s.addToast);

  const beautyActive = isBeautyActive(recipe);
  const [selectedId, setSelectedId] = useState<BeautyToolId>(() =>
    beautyActive ? ((recipe.beautyAuto?.amount ?? 0) > 0 ? 'auto' : 'smooth') : 'none'
  );

  // If external actions (e.g. AI 一键精修, presets, redo) enable beauty while on 无美颜, focus the active control
  useEffect(() => {
    if (beautyActive && selectedId === 'none') {
      setSelectedId((recipe.beautyAuto?.amount ?? 0) > 0 ? 'auto' : 'smooth');
    }
  }, [beautyActive, selectedId, recipe.beautyAuto?.amount]);

  const activeTool =
    BEAUTY_TOOLS.find((t) => t.id === selectedId) ??
    BEAUTY_TOOLS.find((t) => t.id === 'smooth') ??
    BEAUTY_TOOLS[0];
  const isNoneSelected = activeTool.id === 'none';
  const currentValue = getBeautyToolValue(recipe, activeTool);

  const deepEnabled = Boolean(recipe.ai?.deepRetouch);
  const deepAvailable = serverFeatures.deepRetouch;
  const deepLoading = aiTaskLoading === 'deepRetouch';

  const facesCount = activePhoto?.aiAssets.faces.length ?? 0;
  const analysisReady = activePhoto?.aiAssets.status === 'ready';
  const missingFacesHint = Boolean(activeTool.needsFaces && analysisReady && facesCount === 0);

  const handleSelectChip = (id: string) => {
    const toolId = id as BeautyToolId;
    setSelectedId(toolId);
    if (toolId === 'none') {
      clearBeauty();
      return;
    }
    // One-tap beauty immediately applies a tasteful default when tapped from 0
    if (toolId === 'auto' && (recipe.beautyAuto?.amount ?? 0) === 0) {
      const autoTool = BEAUTY_TOOLS.find((t) => t.id === 'auto');
      if (autoTool) {
        beginTransaction();
        setBeautyToolValue(autoTool, DEFAULT_AUTO_AMOUNT);
        commitTransaction('一键美颜');
        triggerEffectFeedback('已应用一键美颜');
      }
    }
  };

  const chipItems: ToolChipItem[] = BEAUTY_TOOLS.map((tool) => ({
    id: tool.id,
    label: tool.label,
    icon: TOOL_ICONS[tool.id],
    activeDot: tool.id === 'none' ? !beautyActive : getBeautyToolValue(recipe, tool) > 0,
  }));

  return (
    <div data-testid="beauty-tab" className="w-full pt-1 pb-2 flex flex-col gap-1.5">
      {/* Single active slider */}
      <div className="px-4">
        <Slider
          label={activeTool.label}
          value={currentValue}
          min={0}
          max={100}
          defaultValue={0}
          disabled={isNoneSelected}
          onChangeStart={beginTransaction}
          onChange={(v) => setBeautyToolValue(activeTool, v)}
          onChangeEnd={commitTransaction}
          testId="beauty-slider"
        />
        {missingFacesHint && (
          <p className="text-[12px] text-[#8E94A3] text-center -mt-1 mb-1">
            未检测到人脸，{activeTool.label}暂不生效
          </p>
        )}
      </div>

      {/* Deep retouch pill toggle (hidden in /free guest mode where RetouchFormer eviction is disabled) */}
      {!activePhoto?.freeTrial && (
        <div className="flex justify-center px-4">
          <div
            data-testid="deep-retouch-pill"
            onClick={() => {
              if (!deepAvailable) {
                addToast('info', '服务端未启用深度祛瑕模型（RetouchFormer），当前使用标准祛瑕');
              }
            }}
            className="inline-flex items-center gap-3 px-4 py-1.5 rounded-full bg-[#1C1E24] border border-white/[0.08]"
          >
            <span className="text-[14px] text-[#ECEEF2] flex items-center gap-1.5">
              <span>智能祛瑕 · 深度</span>
              {deepLoading && <Loader2 className="w-3.5 h-3.5 text-[#FF8A65] animate-spin" />}
              {!deepAvailable && (
                <span className="text-[12px] text-[#7E8594]">(服务未启用)</span>
              )}
            </span>
            <Toggle
              checked={deepEnabled && deepAvailable}
              disabled={!deepAvailable || deepLoading}
              label="智能祛瑕 · 深度"
              onChange={(next) => void toggleDeepRetouch(next)}
              testId="deep-retouch-toggle"
            />
          </div>
        </div>
      )}

      {/* Tool chips */}
      <ToolChipRow
        items={chipItems}
        selectedId={selectedId}
        onSelect={handleSelectChip}
      />
    </div>
  );
};
