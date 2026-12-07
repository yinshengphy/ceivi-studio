import React, { useMemo, useRef, useState } from 'react';
import {
  Check,
  FileUp,
  KeyRound,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  X,
} from 'lucide-react';
import type { PresetCategory, PresetItem, PresetScope } from '../../types/recipe';
import { ProSlider } from '../common/ProSlider';
import { SegmentedControl } from '../common/SegmentedControl';
import { PresetCard } from './PresetCard';

export interface PresetPanelProps {
  presets: PresetItem[];
  activePresetId: string | null;
  activePresetName: string | null;
  presetIntensity: number;
  presetScope: PresetScope;
  onSelectPreset: (preset: PresetItem) => void;
  onClearPreset: () => void;
  onChangeIntensity: (intensity: number) => void;
  onDragStart: () => void;
  onDragEnd: () => void;
  onChangeScope: (scope: PresetScope) => void;
  onSaveCustomPreset: (name: string, scope: PresetScope) => void;
  onDeleteCustomPreset: (presetId: string) => void;
  onImportPresetFile: (file: File) => void;
  onOpenShareCode: () => void;
}

type FilterCategory = 'all' | PresetCategory;

const CATEGORY_TABS: Array<{ id: FilterCategory; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'all_in_one', label: '一键精修' },
  { id: 'beauty', label: '美颜专享' },
  { id: 'film', label: '胶片相机' },
  { id: 'style', label: '风格情绪' },
  { id: 'commercial', label: '商业场景' },
  { id: 'custom', label: '我的预设' },
];

export const PresetPanel: React.FC<PresetPanelProps> = ({
  presets,
  activePresetId,
  activePresetName,
  presetIntensity,
  presetScope,
  onSelectPreset,
  onClearPreset,
  onChangeIntensity,
  onDragStart,
  onDragEnd,
  onChangeScope,
  onSaveCustomPreset,
  onDeleteCustomPreset,
  onImportPresetFile,
  onOpenShareCode,
}) => {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<FilterCategory>('all');
  const [savingCustom, setSavingCustom] = useState(false);
  const [customName, setCustomName] = useState('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const customCount = useMemo(
    () => presets.filter((p) => p.category === 'custom' || p.isCustom).length,
    [presets]
  );

  const filteredPresets = useMemo(() => {
    const q = query.trim().toLowerCase();
    return presets.filter((p) => {
      if (category !== 'all') {
        if (category === 'custom') {
          if (!p.isCustom && p.category !== 'custom') return false;
        } else if (p.category !== category) {
          return false;
        }
      }
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.subtitle.toLowerCase().includes(q) ||
        p.tags.some((t) => t.toLowerCase().includes(q)) ||
        (p.badge && p.badge.toLowerCase().includes(q))
      );
    });
  }, [presets, category, query]);

  const handleConfirmSaveCustom = () => {
    const trimmed = customName.trim();
    const finalName = trimmed || `我的预设 ${customCount + 1}`;
    onSaveCustomPreset(finalName, presetScope);
    setCustomName('');
    setSavingCustom(false);
    setCategory('custom');
  };

  // Map 'bodyBg' safely into segmented UI display while preserving 'all' | 'color' | 'portrait'
  const segmentedScope: 'all' | 'color' | 'portrait' =
    presetScope === 'color' || presetScope === 'portrait' ? presetScope : 'all';

  return (
    <div
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
      data-testid="preset-panel"
    >
      {/* Search + Category Pills */}
      <div className="p-2.5 border-b border-white/[0.06] flex flex-col gap-2 shrink-0 bg-[#181A1F]">
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-[#68707E] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            data-testid="preset-search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索 30+ 精选预设、胶片、美颜…"
            className="w-full h-[28px] pl-8 pr-7 rounded-md bg-[#121417] border border-white/[0.08] focus:border-[#F5A623]/65 text-[11.5px] text-[#ECEEF2] placeholder:text-[#636A78] outline-none transition-colors select-text"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              aria-label="清空搜索"
              className="absolute right-1.5 top-1/2 -translate-y-1/2 p-0.5 rounded text-[#7D8594] hover:text-white cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        {/* Category capsules */}
        <div className="flex flex-wrap gap-1">
          {CATEGORY_TABS.map((tab) => {
            const active = category === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                data-testid={`preset-cat-${tab.id}`}
                onClick={() => setCategory(tab.id)}
                className={`px-2 py-[3px] rounded-full text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#F5A623] text-[#111214] shadow-[0_1px_6px_rgba(245,166,35,0.3)]'
                    : 'bg-[#22252B] text-[#9BA1AE] hover:text-[#ECEEF2] hover:bg-[#2A2E36]'
                }`}
              >
                {tab.label}
                {tab.id === 'custom' && customCount > 0 && (
                  <span className="ml-0.5 tabular-nums">({customCount})</span>
                )}
              </button>
            );
          })}
        </div>

        {/* Active preset quick bar */}
        {activePresetId && (
          <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-md bg-[#F5A623]/10 border border-[#F5A623]/25">
            <div className="flex items-center gap-1.5 min-w-0">
              <Sparkles className="w-3 h-3 text-[#F5A623] shrink-0" />
              <span className="text-[11px] text-[#FFB84D] font-medium truncate">
                当前：{activePresetName || activePresetId}
              </span>
            </div>
            <button
              type="button"
              data-testid="clear-preset-btn"
              onClick={onClearPreset}
              title="撤销当前预设效果"
              className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-black/25 hover:bg-black/45 text-[10px] text-[#DCE0E8] whitespace-nowrap cursor-pointer shrink-0"
            >
              <RotateCcw className="w-2.5 h-2.5" />
              <span>还原</span>
            </button>
          </div>
        )}
      </div>

      {/* 2-column Preset Cards Grid */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2.5">
        {filteredPresets.length === 0 ? (
          <div className="py-12 flex flex-col items-center justify-center gap-2 text-center">
            <Sparkles className="w-6 h-6 text-[#4D5361]" />
            <div className="text-[11.5px] text-[#8D94A2]">
              {category === 'custom'
                ? '暂无自定义预设，点击下方「保存预设」创建'
                : '未找到匹配的预设'}
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2" data-testid="preset-grid">
            {filteredPresets.map((preset) => (
              <PresetCard
                key={preset.id}
                preset={preset}
                active={activePresetId === preset.id}
                onSelect={onSelectPreset}
                onDelete={preset.isCustom ? onDeleteCustomPreset : undefined}
              />
            ))}
          </div>
        )}
      </div>

      {/* Bottom Pinned Controls: Intensity, Scope, Save/Import/Share */}
      <div className="shrink-0 p-2.5 border-t border-white/[0.07] bg-[#15171B] flex flex-col gap-2.5">
        <ProSlider
          label="预设强度"
          value={presetIntensity}
          min={0}
          max={100}
          step={1}
          defaultValue={100}
          unit="%"
          compact
          disabled={!activePresetId}
          testId="preset-intensity-slider"
          onDragStart={onDragStart}
          onChange={onChangeIntensity}
          onDragEnd={onDragEnd}
        />

        <div className="flex items-center gap-2">
          <span className="text-[11px] text-[#8D94A2] shrink-0 whitespace-nowrap">
            套用范围
          </span>
          <SegmentedControl
            size="xs"
            value={segmentedScope}
            onChange={(val) => onChangeScope(val)}
            options={[
              { value: 'all', label: '全部' },
              { value: 'color', label: '仅色调' },
              { value: 'portrait', label: '仅美颜' },
            ]}
          />
        </div>

        {/* Inline Custom Preset Save Input */}
        {savingCustom && (
          <div
            className="flex items-center gap-1.5 p-1.5 rounded-md bg-[#1D2026] border border-[#F5A623]/40"
            data-testid="save-custom-preset-form"
          >
            <input
              type="text"
              autoFocus
              data-testid="custom-preset-name-input"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleConfirmSaveCustom();
                if (e.key === 'Escape') setSavingCustom(false);
              }}
              placeholder="输入自定义预设名称…"
              className="flex-1 min-w-0 h-[24px] px-2 rounded bg-[#111214] border border-white/10 text-[11px] text-[#ECEEF2] placeholder:text-[#636A78] outline-none focus:border-[#F5A623] select-text"
            />
            <button
              type="button"
              data-testid="confirm-save-preset-btn"
              onClick={handleConfirmSaveCustom}
              className="h-[24px] px-2 rounded bg-[#F5A623] hover:bg-[#FFB84D] text-[#111214] text-[11px] font-semibold flex items-center gap-0.5 cursor-pointer shrink-0"
            >
              <Check className="w-3 h-3" />
              <span>存</span>
            </button>
            <button
              type="button"
              onClick={() => setSavingCustom(false)}
              className="h-[24px] w-[24px] rounded bg-[#262A33] hover:bg-[#313641] text-[#9BA1AE] hover:text-white flex items-center justify-center cursor-pointer shrink-0"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        )}

        {/* Quick action button bar */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".cube,.xmp"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) {
              onImportPresetFile(f);
              e.target.value = '';
            }
          }}
        />
        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            data-testid="save-custom-preset-btn"
            onClick={() => setSavingCustom((v) => !v)}
            title="将当前全部精修参数保存为自定义预设"
            className="inline-flex items-center justify-center gap-1 h-[28px] px-1.5 rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.07] text-[10.5px] font-medium text-[#D4D8E1] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <Save className="w-3 h-3 text-[#F5A623] shrink-0" />
            <span>保存预设</span>
          </button>

          <button
            type="button"
            data-testid="import-preset-file-btn"
            onClick={() => fileInputRef.current?.click()}
            title="导入专业 .cube 3D LUT 或 Lightroom .xmp 预设"
            className="inline-flex items-center justify-center gap-1 h-[28px] px-1.5 rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.07] text-[10.5px] font-medium text-[#D4D8E1] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <FileUp className="w-3 h-3 text-[#9BA1AE] shrink-0" />
            <span>.cube/.xmp</span>
          </button>

          <button
            type="button"
            data-testid="open-share-code-btn"
            onClick={onOpenShareCode}
            title="生成或导入 PIXCAKE-V1 预设口令"
            className="inline-flex items-center justify-center gap-1 h-[28px] px-1.5 rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.07] text-[10.5px] font-medium text-[#D4D8E1] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <KeyRound className="w-3 h-3 text-[#9BA1AE] shrink-0" />
            <span>口令分享</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export default PresetPanel;
