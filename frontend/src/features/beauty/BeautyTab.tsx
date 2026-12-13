import React, { useEffect, useState } from 'react';
import {
  Ban,
  CircleDot,
  Droplet,
  Eye,
  Focus,
  Smile,
  Sparkles,
  Sun,
  UserRound,
  Wand2,
  Waves,
} from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import { Slider, ToolChipRow, type ToolChipItem } from '../../ui';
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
  const setBeautyToolValue = useEditorStore((s) => s.setBeautyToolValue);
  const clearBeauty = useEditorStore((s) => s.clearBeauty);
  const triggerEffectFeedback = useEditorStore((s) => s.triggerEffectFeedback);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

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
    // Natural beauty immediately applies a tasteful default when tapped from 0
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

      {/* Tool chips */}
      <ToolChipRow
        items={chipItems}
        selectedId={selectedId}
        onSelect={handleSelectChip}
      />
    </div>
  );
};
