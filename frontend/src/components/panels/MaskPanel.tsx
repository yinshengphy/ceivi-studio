import React from 'react';
import {
  Blend,
  Brush,
  Check,
  Circle,
  Contrast,
  Eye,
  EyeOff,
  Layers,
  Plus,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import type { LocalMaskAdjustments, LocalMaskItem, LocalMaskType } from '../../types/recipe';
import { CollapsibleSection } from '../common/CollapsibleSection';
import { ProSlider } from '../common/ProSlider';
import { ToggleSwitch } from '../common/ToggleSwitch';
import {
  GEOMETRIC_MASK_BUTTONS,
  MASK_TYPE_LABELS,
  SEMANTIC_MASK_BUTTONS,
  TEMP_GRADIENT,
  TINT_GRADIENT,
} from './panelConstants';

const SEMANTIC_TYPES = new Set<LocalMaskType>([
  'person',
  'skin',
  'hair',
  'clothes',
  'background',
  'eyes',
  'lips',
]);

function hasMaskAdjustmentChanges(adj: LocalMaskAdjustments): boolean {
  return (
    adj.exposure !== 0 ||
    adj.temp !== 0 ||
    adj.tint !== 0 ||
    adj.contrast !== 0 ||
    adj.saturation !== 0 ||
    adj.clarity !== 0 ||
    adj.highlights !== 0 ||
    adj.shadows !== 0
  );
}

export const MaskPanel: React.FC = () => {
  const activePhoto = useEditorStore((s) =>
    s.photos.find((p) => p.id === s.activePhotoId)
  );
  const activeMaskId = useEditorStore((s) => s.activeMaskId);
  const setActiveMaskId = useEditorStore((s) => s.setActiveMaskId);
  const showMaskOverlay = useEditorStore((s) => s.showMaskOverlay);
  const setShowMaskOverlay = useEditorStore((s) => s.setShowMaskOverlay);
  const addLocalMask = useEditorStore((s) => s.addLocalMask);
  const updateLocalMask = useEditorStore((s) => s.updateLocalMask);
  const removeLocalMask = useEditorStore((s) => s.removeLocalMask);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);
  const triggerAnalyzePortrait = useEditorStore((s) => s.triggerAnalyzePortrait);
  const addToast = useEditorStore((s) => s.addToast);

  if (!activePhoto) {
    return (
      <div className="p-6 text-center text-[11.5px] text-[#7D8594]">
        请先选择一张照片以创建局部蒙版
      </div>
    );
  }

  const localMasks = activePhoto.recipe.localMasks;
  const selectedMask: LocalMaskItem | null =
    localMasks.find((m) => m.id === activeMaskId) ??
    (localMasks.length > 0 ? localMasks[localMasks.length - 1] : null);

  const handleCreateMask = (type: LocalMaskType) => {
    const newId = addLocalMask(type);
    setActiveMaskId(newId);
    if (SEMANTIC_TYPES.has(type) && activePhoto.aiAssets.status === 'idle') {
      void triggerAnalyzePortrait(activePhoto.id);
    }
    addToast(`已新建「${MASK_TYPE_LABELS[type]}蒙版」`, 'success', 1800);
  };

  const handleResetMaskAdjustments = (maskId: string) => {
    updateLocalMask(maskId, (m) => {
      m.adjustments = {
        exposure: 0,
        temp: 0,
        tint: 0,
        contrast: 0,
        saturation: 0,
        clarity: 0,
        highlights: 0,
        shadows: 0,
      };
    });
  };

  return (
    <div className="flex flex-col" data-testid="mask-panel">
      {/* Top Mask Red Overlay Preview Toggle */}
      <div className="px-3 py-2.5 border-b border-white/[0.07] bg-[#16181D]">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className={`w-2.5 h-2.5 rounded-full shrink-0 ${
                showMaskOverlay
                  ? 'bg-red-500 shadow-[0_0_8px_rgba(239,68,68,0.8)]'
                  : 'bg-[#4B515E]'
              }`}
            />
            <span className="text-[11.5px] font-medium text-[#ECEEF2] truncate">
              预览红色蒙版叠层
            </span>
          </div>
          <ToggleSwitch
            checked={showMaskOverlay}
            onChange={setShowMaskOverlay}
            testId="toggle-mask-overlay"
          />
        </div>
      </div>

      {/* 1. Create New Mask Buttons */}
      <CollapsibleSection
        title="新建局部蒙版"
        icon={<Plus className="w-3.5 h-3.5 text-[#F5A623]" />}
        defaultOpen={true}
      >
        {/* AI Semantic Masks */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-1 text-[10.5px] text-[#8D94A2]">
            <Sparkles className="w-3 h-3 text-[#F5A623]" />
            <span>AI 语义蒙版（一键精准选区）</span>
          </div>
          <div className="grid grid-cols-4 gap-1.5" data-testid="semantic-mask-buttons">
            {SEMANTIC_MASK_BUTTONS.map((btn) => (
              <button
                key={btn.type}
                type="button"
                data-testid={`btn-add-mask-${btn.type}`}
                onClick={() => handleCreateMask(btn.type)}
                className="h-[28px] px-1.5 rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.08] hover:border-[#F5A623]/50 text-[11px] font-medium text-[#DCE0E8] hover:text-[#FFB84D] transition-all cursor-pointer truncate"
              >
                + {btn.label}
              </button>
            ))}
          </div>
        </div>

        {/* Manual Geometric / Brush Masks */}
        <div className="flex flex-col gap-1.5 pt-1">
          <div className="flex items-center gap-1 text-[10.5px] text-[#8D94A2]">
            <Blend className="w-3 h-3" />
            <span>手动几何 / 画笔蒙版</span>
          </div>
          <div className="grid grid-cols-3 gap-1.5" data-testid="geometric-mask-buttons">
            {GEOMETRIC_MASK_BUTTONS.map((btn) => (
              <button
                key={btn.type}
                type="button"
                data-testid={`btn-add-mask-${btn.type}`}
                onClick={() => handleCreateMask(btn.type)}
                className="h-[28px] px-1.5 rounded-md bg-[#1C1F26] hover:bg-[#272B34] border border-white/[0.08] hover:border-[#F5A623]/50 text-[10.5px] font-medium text-[#C5CAD4] hover:text-[#FFB84D] flex items-center justify-center gap-1 transition-all cursor-pointer"
              >
                {btn.type === 'brush' ? (
                  <Brush className="w-3 h-3 shrink-0" />
                ) : btn.type === 'radial' ? (
                  <Circle className="w-3 h-3 shrink-0" />
                ) : (
                  <Layers className="w-3 h-3 shrink-0" />
                )}
                <span className="truncate">{btn.label}</span>
              </button>
            ))}
          </div>
        </div>
      </CollapsibleSection>

      {/* 2. Created Mask List */}
      <CollapsibleSection
        title="已创建蒙版"
        icon={<Layers className="w-3.5 h-3.5" />}
        badge={
          <span className="px-1.5 py-[1px] rounded text-[10px] bg-white/[0.07] text-[#B8BECA] tabular-nums">
            {localMasks.length}
          </span>
        }
        defaultOpen={true}
      >
        {localMasks.length === 0 ? (
          <div
            className="py-5 px-3 rounded-lg bg-[#14161B] border border-dashed border-white/[0.09] text-center"
            data-testid="mask-empty-state"
          >
            <p className="text-[11.5px] text-[#9BA1AE]">暂未创建局部蒙版</p>
            <p className="text-[10.5px] text-[#68707E] mt-1">
              点击上方「皮肤 / 背景 / 人物」或渐变蒙版即可单独控光调色
            </p>
          </div>
        ) : (
          <div className="flex flex-col gap-1.5" data-testid="mask-list">
            {localMasks.map((mask) => {
              const isSelected = selectedMask?.id === mask.id;
              const dirty = hasMaskAdjustmentChanges(mask.adjustments);
              const isSemantic = SEMANTIC_TYPES.has(mask.type);
              return (
                <div
                  key={mask.id}
                  data-testid={`mask-item-${mask.id}`}
                  onClick={() => setActiveMaskId(mask.id)}
                  className={`group p-2 rounded-lg border flex items-center justify-between gap-2 transition-all cursor-pointer ${
                    isSelected
                      ? 'bg-[#262218] border-[#F5A623]/70 shadow-[0_0_8px_rgba(245,166,35,0.14)]'
                      : 'bg-[#1C1F26] border-white/[0.07] hover:border-white/20'
                  } ${!mask.enabled ? 'opacity-55' : ''}`}
                >
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    {/* Enable / Disable checkbox button */}
                    <button
                      type="button"
                      data-testid={`mask-toggle-enabled-${mask.id}`}
                      title={mask.enabled ? '禁用此蒙版' : '启用此蒙版'}
                      onClick={(e) => {
                        e.stopPropagation();
                        updateLocalMask(mask.id, (m) => {
                          m.enabled = !m.enabled;
                        });
                      }}
                      className={`w-4 h-4 rounded flex items-center justify-center border transition-colors shrink-0 cursor-pointer ${
                        mask.enabled
                          ? 'bg-[#F5A623] border-[#F5A623] text-[#141518]'
                          : 'bg-[#14161B] border-white/20 text-transparent hover:border-white/40'
                      }`}
                    >
                      <Check className="w-3 h-3 stroke-[3]" />
                    </button>

                    <div className="flex flex-col min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`text-[11.5px] font-medium truncate ${
                            isSelected ? 'text-[#FFD080]' : 'text-[#ECEEF2]'
                          }`}
                        >
                          {mask.name}
                        </span>
                        {dirty && (
                          <span className="w-1.5 h-1.5 rounded-full bg-[#F5A623] shrink-0" />
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 text-[10px] text-[#7D8594]">
                        <span>{isSemantic ? 'AI 语义' : '手动蒙版'}</span>
                        <span>·</span>
                        <span>{MASK_TYPE_LABELS[mask.type]}</span>
                        {mask.inverted && (
                          <span className="px-1 rounded bg-[#F5A623]/15 text-[#FFB84D]">
                            已反转
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Mask item quick actions: Invert, Visibility/Overlay, Delete */}
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      data-testid={`mask-invert-${mask.id}`}
                      title="反转蒙版区域"
                      onClick={(e) => {
                        e.stopPropagation();
                        updateLocalMask(mask.id, (m) => {
                          m.inverted = !m.inverted;
                        });
                      }}
                      className={`p-1 rounded border transition-colors cursor-pointer ${
                        mask.inverted
                          ? 'bg-[#F5A623]/20 border-[#F5A623]/60 text-[#FFB84D]'
                          : 'bg-[#14161B] border-white/[0.07] text-[#8D94A2] hover:text-[#ECEEF2]'
                      }`}
                    >
                      <Contrast className="w-3 h-3" />
                    </button>

                    <button
                      type="button"
                      title={showMaskOverlay ? '隐藏蒙版叠层' : '预览红色蒙版叠层'}
                      onClick={(e) => {
                        e.stopPropagation();
                        setActiveMaskId(mask.id);
                        setShowMaskOverlay(!showMaskOverlay);
                      }}
                      className={`p-1 rounded border transition-colors cursor-pointer ${
                        showMaskOverlay && isSelected
                          ? 'bg-red-500/20 border-red-400/50 text-red-300'
                          : 'bg-[#14161B] border-white/[0.07] text-[#8D94A2] hover:text-[#ECEEF2]'
                      }`}
                    >
                      {showMaskOverlay && isSelected ? (
                        <Eye className="w-3 h-3" />
                      ) : (
                        <EyeOff className="w-3 h-3" />
                      )}
                    </button>

                    <button
                      type="button"
                      data-testid={`mask-delete-${mask.id}`}
                      title="删除此蒙版"
                      onClick={(e) => {
                        e.stopPropagation();
                        removeLocalMask(mask.id);
                      }}
                      className="p-1 rounded bg-[#14161B] border border-white/[0.07] text-[#8D94A2] hover:text-red-400 hover:border-red-400/40 transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </CollapsibleSection>

      {/* 3. Selected Mask Dedicated Parameters */}
      {selectedMask && (
        <CollapsibleSection
          title={`局部参数 · ${selectedMask.name}`}
          icon={<Sliders className="w-3.5 h-3.5 text-[#F5A623]" />}
          hasChanges={hasMaskAdjustmentChanges(selectedMask.adjustments)}
          defaultOpen={true}
          onReset={() => handleResetMaskAdjustments(selectedMask.id)}
        >
          <div className="flex flex-col gap-2.5" data-testid="selected-mask-controls">
            {/* Quick Invert & Reset Bar */}
            <div className="flex items-center justify-between gap-2 p-2 rounded-md bg-[#14161B] border border-white/[0.06]">
              <ToggleSwitch
                label="反转选区"
                checked={selectedMask.inverted}
                onChange={(checked) =>
                  updateLocalMask(selectedMask.id, (m) => {
                    m.inverted = checked;
                  })
                }
                testId="toggle-selected-mask-invert"
              />
              <button
                type="button"
                onClick={() => handleResetMaskAdjustments(selectedMask.id)}
                className="h-[22px] px-2 rounded bg-[#22252B] hover:bg-[#2B2F37] border border-white/[0.08] text-[10.5px] text-[#B8BECA] hover:text-[#F5A623] flex items-center gap-1 cursor-pointer shrink-0"
              >
                <RotateCcw className="w-2.5 h-2.5" />
                <span>重置调色</span>
              </button>
            </div>

            {/* Feather & Opacity */}
            <ProSlider
              label="羽化"
              value={selectedMask.feather}
              min={0}
              max={100}
              defaultValue={
                selectedMask.type === 'linear' || selectedMask.type === 'radial' ? 40 : 20
              }
              unit="%"
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.feather = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-feather"
            />
            <ProSlider
              label="不透明度"
              value={selectedMask.opacity}
              min={0}
              max={100}
              defaultValue={100}
              unit="%"
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.opacity = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-opacity"
            />

            {/* Optional Geometric Position Fine-Tuning */}
            {selectedMask.type === 'radial' && selectedMask.geometry && (
              <div className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2">
                <span className="text-[10.5px] font-medium text-[#9BA1AE]">
                  径向渐变范围
                </span>
                <ProSlider
                  label="水平半径"
                  value={Math.round((selectedMask.geometry.rx ?? 0.28) * 100)}
                  min={5}
                  max={100}
                  defaultValue={28}
                  unit="%"
                  compact
                  onChange={(v) =>
                    updateLocalMask(selectedMask.id, (m) => {
                      m.geometry = { ...(m.geometry ?? {}), rx: v / 100 };
                    })
                  }
                  onDragStart={beginTransaction}
                  onDragEnd={commitTransaction}
                />
                <ProSlider
                  label="垂直半径"
                  value={Math.round((selectedMask.geometry.ry ?? 0.32) * 100)}
                  min={5}
                  max={100}
                  defaultValue={32}
                  unit="%"
                  compact
                  onChange={(v) =>
                    updateLocalMask(selectedMask.id, (m) => {
                      m.geometry = { ...(m.geometry ?? {}), ry: v / 100 };
                    })
                  }
                  onDragStart={beginTransaction}
                  onDragEnd={commitTransaction}
                />
              </div>
            )}

            {selectedMask.type === 'linear' && selectedMask.geometry && (
              <div className="p-2 rounded-md bg-[#14161B] border border-white/[0.06] flex flex-col gap-2">
                <span className="text-[10.5px] font-medium text-[#9BA1AE]">
                  线性渐变位置
                </span>
                <ProSlider
                  label="渐变起点"
                  value={Math.round((selectedMask.geometry.y1 ?? 0.15) * 100)}
                  min={0}
                  max={100}
                  defaultValue={15}
                  unit="%"
                  compact
                  onChange={(v) =>
                    updateLocalMask(selectedMask.id, (m) => {
                      m.geometry = { ...(m.geometry ?? {}), y1: v / 100 };
                    })
                  }
                  onDragStart={beginTransaction}
                  onDragEnd={commitTransaction}
                />
                <ProSlider
                  label="渐变终点"
                  value={Math.round((selectedMask.geometry.y2 ?? 0.85) * 100)}
                  min={0}
                  max={100}
                  defaultValue={85}
                  unit="%"
                  compact
                  onChange={(v) =>
                    updateLocalMask(selectedMask.id, (m) => {
                      m.geometry = { ...(m.geometry ?? {}), y2: v / 100 };
                    })
                  }
                  onDragStart={beginTransaction}
                  onDragEnd={commitTransaction}
                />
              </div>
            )}

            <div className="h-px bg-white/[0.06] my-0.5" />

            {/* Local Color & Tone Adjustments */}
            <ProSlider
              label="局部曝光"
              value={selectedMask.adjustments.exposure}
              min={-3}
              max={3}
              step={0.05}
              defaultValue={0}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.exposure = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-exposure"
            />
            <ProSlider
              label="局部色温"
              value={selectedMask.adjustments.temp}
              min={-100}
              max={100}
              bipolar
              trackGradient={TEMP_GRADIENT}
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.temp = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-temp"
            />
            <ProSlider
              label="局部色调"
              value={selectedMask.adjustments.tint}
              min={-100}
              max={100}
              bipolar
              trackGradient={TINT_GRADIENT}
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.tint = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-tint"
            />
            <ProSlider
              label="局部对比度"
              value={selectedMask.adjustments.contrast}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.contrast = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-contrast"
            />
            <ProSlider
              label="局部饱和度"
              value={selectedMask.adjustments.saturation}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.saturation = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-saturation"
            />
            <ProSlider
              label="局部清晰度"
              value={selectedMask.adjustments.clarity}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.clarity = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-clarity"
            />
            <ProSlider
              label="局部高光"
              value={selectedMask.adjustments.highlights}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.highlights = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-highlights"
            />
            <ProSlider
              label="局部阴影"
              value={selectedMask.adjustments.shadows}
              min={-100}
              max={100}
              bipolar
              onChange={(v) =>
                updateLocalMask(selectedMask.id, (m) => {
                  m.adjustments.shadows = v;
                })
              }
              onDragStart={beginTransaction}
              onDragEnd={commitTransaction}
              testId="slider-mask-shadows"
            />
          </div>
        </CollapsibleSection>
      )}
    </div>
  );
};

export default MaskPanel;
