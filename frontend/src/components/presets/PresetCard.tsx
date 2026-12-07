import React from 'react';
import { Check, Sparkles, Trash2 } from 'lucide-react';
import type { PresetItem } from '../../types/recipe';

export interface PresetCardProps {
  preset: PresetItem;
  active: boolean;
  onSelect: (preset: PresetItem) => void;
  onDelete?: (presetId: string) => void;
}

const CATEGORY_BADGE_FALLBACK: Record<string, string> = {
  all_in_one: '一键精修',
  beauty: '纯美颜',
  film: '3D LUT',
  style: '风格调色',
  commercial: '商业场景',
  custom: '我的预设',
};

export const PresetCard: React.FC<PresetCardProps> = ({
  preset,
  active,
  onSelect,
  onDelete,
}) => {
  const badgeText = preset.badge || CATEGORY_BADGE_FALLBACK[preset.category] || '预设';

  return (
    <div
      role="button"
      tabIndex={0}
      data-testid={`preset-card-${preset.id}`}
      onClick={() => onSelect(preset)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelect(preset);
        }
      }}
      className={`group relative flex flex-col rounded-lg overflow-hidden border text-left transition-all duration-150 cursor-pointer outline-none ${
        active
          ? 'bg-[#262932] border-[#F5A623] ring-1 ring-[#F5A623]/40 shadow-[0_0_16px_rgba(245,166,35,0.2)]'
          : 'bg-[#1F2228] border-white/[0.07] hover:border-white/20 hover:bg-[#252932]'
      }`}
    >
      {/* Visual stylized color header strip */}
      <div
        className="relative h-[54px] w-full overflow-hidden"
        style={{ background: preset.previewGradient }}
      >
        {/* Subtle studio bokeh light sheen */}
        <div
          className="absolute inset-0 opacity-35 mix-blend-overlay"
          style={{
            background:
              'radial-gradient(circle at 24% 28%, rgba(255,255,255,0.7) 0%, transparent 55%), radial-gradient(circle at 82% 76%, rgba(0,0,0,0.45) 0%, transparent 55%)',
          }}
        />
        {/* Bottom vignette into card body */}
        <div className="absolute inset-x-0 bottom-0 h-5 bg-gradient-to-t from-black/55 to-transparent" />

        {/* Badge pill */}
        <span
          className={`absolute top-1.5 left-1.5 inline-flex items-center gap-0.5 px-1.5 py-[1.5px] rounded text-[9.5px] font-medium leading-tight backdrop-blur-md ${
            active
              ? 'bg-[#F5A623] text-[#111214]'
              : 'bg-black/50 text-[#ECEEF2] border border-white/15'
          }`}
        >
          {preset.category === 'all_in_one' && <Sparkles className="w-2.5 h-2.5" />}
          <span>{badgeText}</span>
        </span>

        {/* Active check mark */}
        {active && (
          <span className="absolute top-1.5 right-1.5 w-4 h-4 rounded-full bg-[#F5A623] text-[#111214] flex items-center justify-center shadow">
            <Check className="w-2.5 h-2.5 stroke-[3]" />
          </span>
        )}

        {/* Delete button for custom presets */}
        {preset.isCustom && onDelete && (
          <button
            type="button"
            title="删除自定义预设"
            onClick={(e) => {
              e.stopPropagation();
              onDelete(preset.id);
            }}
            className="absolute bottom-1.5 right-1.5 p-1 rounded bg-black/55 text-[#D1D6E0] hover:bg-rose-500 hover:text-white opacity-0 group-hover:opacity-100 transition-all cursor-pointer"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* Text metadata */}
      <div className="px-2 py-1.5 flex flex-col gap-0.5 min-w-0">
        <div
          className={`text-[11.5px] font-medium truncate leading-tight ${
            active ? 'text-[#FFB84D]' : 'text-[#ECEEF2] group-hover:text-white'
          }`}
        >
          {preset.name}
        </div>
        <div className="text-[10px] text-[#838A98] truncate leading-tight" title={preset.subtitle}>
          {preset.subtitle}
        </div>
      </div>
    </div>
  );
};

export default PresetCard;
