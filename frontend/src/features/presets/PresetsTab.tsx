import React, { useEffect, useMemo, useState } from 'react';
import { Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import { BrandLogo, Slider } from '../../ui';
import {
  findPreset,
  getPresetCategories,
  presetsForCategory,
} from './presetApi';
import {
  ORIGINAL_THUMB_KEY,
  sharedPresetThumbRenderer,
} from './thumbnailRenderer';

export const PresetsTab: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const selectPreset = useEditorStore((s) => s.selectPreset);
  const setPresetIntensity = useEditorStore((s) => s.setPresetIntensity);
  const runAutoRetouch = useEditorStore((s) => s.runAutoRetouch);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const categories = useMemo(() => getPresetCategories(), []);
  const activePreset = findPreset(recipe.preset.id);

  const [activeCategory, setActiveCategory] = useState<string>(() => {
    if (activePreset && categories.some((c) => c.id === activePreset.category)) {
      return activePreset.category;
    }
    return categories[0]?.id ?? 'portrait';
  });

  // Sync category tab if user undoes/redoes into a preset from another category
  useEffect(() => {
    if (activePreset && categories.some((c) => c.id === activePreset.category)) {
      setActiveCategory(activePreset.category);
    }
  }, [activePreset, categories]);

  const categoryPresets = useMemo(
    () => presetsForCategory(activeCategory),
    [activeCategory]
  );

  const [thumbs, setThumbs] = useState<Record<string, string>>({});

  const orient = useMemo(
    () => ({
      quarterTurns: recipe.geometry.quarterTurns ?? 0,
      flipH: recipe.geometry.flipH,
      flipV: recipe.geometry.flipV,
    }),
    [recipe.geometry.quarterTurns, recipe.geometry.flipH, recipe.geometry.flipV]
  );

  const activePhotoId = activePhoto?.id ?? null;
  const activePhotoThumbUrl = activePhoto?.thumbUrl ?? '';
  const activePhotoStats = activePhoto?.stats ?? null;

  const allCategoryPresets = useMemo(
    () => categories.flatMap((c) => presetsForCategory(c.id)),
    [categories]
  );

  // Lazily render live thumbnails for the active category first, then warm remaining categories.
  // Depend only on stable identity/image/orientation fields so background AI/updatedAt ticks never cancel rendering.
  useEffect(() => {
    if (!activePhotoId || !activePhotoThumbUrl) return;
    let cancelled = false;

    // Hydrate from synchronous memory cache first
    const initial: Record<string, string> = {};
    const origHit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, ORIGINAL_THUMB_KEY);
    if (origHit) initial[ORIGINAL_THUMB_KEY] = origHit;
    for (const p of allCategoryPresets) {
      const hit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, p.id);
      if (hit) initial[p.id] = hit;
    }
    setThumbs(initial);

    // Prioritize visible category presets first, then pre-warm the remaining categories in the background
    const activeIds = new Set(categoryPresets.map((p) => p.id));
    const orderedPresets = [
      ...categoryPresets,
      ...allCategoryPresets.filter((p) => !activeIds.has(p.id)),
    ];

    void sharedPresetThumbRenderer.renderBatch({
      photoId: activePhotoId,
      sourceUrl: activePhotoThumbUrl,
      orient,
      stats: activePhotoStats,
      presets: orderedPresets,
      onThumb: (id, dataUrl) => {
        if (cancelled) return;
        setThumbs((prev) => (prev[id] === dataUrl ? prev : { ...prev, [id]: dataUrl }));
      },
    });

    return () => {
      cancelled = true;
      sharedPresetThumbRenderer.cancel();
    };
  }, [activePhotoId, activePhotoThumbUrl, activePhotoStats, orient, categoryPresets, allCategoryPresets]);

  const selectedId = recipe.preset.id;
  const intensity = selectedId ? recipe.preset.intensity : 0;
  const autoLoading = aiTaskLoading === 'autoRetouch' || aiTaskLoading === 'autoColor';

  return (
    <div data-testid="presets-tab" className="w-full pt-1 pb-2 flex flex-col gap-1">
      {/* Intensity slider + AI one-tap retouch (tone + natural beauty) action */}
      <div className="px-4 flex items-center gap-2.5">
        <div className="flex-1 min-w-0">
          <Slider
            label="强度"
            value={intensity}
            min={0}
            max={100}
            defaultValue={80}
            showInlineValue
            disabled={!selectedId}
            onChangeStart={beginTransaction}
            onChange={setPresetIntensity}
            onChangeEnd={commitTransaction}
            testId="preset-intensity-slider"
          />
        </div>
        <button
          type="button"
          disabled={autoLoading}
          data-testid="preset-ai-tone-btn"
          aria-label="AI 一键精修"
          onClick={() => void runAutoRetouch({ resetPreset: true })}
          className="shrink-0 inline-flex items-center gap-1.5 h-[34px] px-3 rounded-full bg-gradient-to-r from-[#FF8A65]/22 to-[#FFB199]/16 border border-[#FF8A65]/40 text-[#FFD5C6] text-[12px] font-medium active:scale-95 transition-transform disabled:opacity-65"
        >
          {autoLoading ? (
            <BrandLogo size={18} loading variant="mark" />
          ) : (
            <Sparkles className="w-3.5 h-3.5 text-[#FF8A65]" />
          )}
          <span>{autoLoading ? '精修中…' : 'AI 一键精修'}</span>
        </button>
      </div>

      {/* Category tabs: 人像 / 胶片 / 氛围 / 黑白 */}
      <div className="flex items-center justify-center gap-6 px-4">
        {categories.map((cat) => {
          const active = cat.id === activeCategory;
          return (
            <button
              key={cat.id}
              type="button"
              data-testid={`preset-cat-${cat.id}`}
              onClick={() => setActiveCategory(cat.id)}
              className={`min-h-[38px] px-1 text-[14px] transition-colors ${
                active ? 'text-[#FF8A65] font-medium' : 'text-[#8E94A3]'
              }`}
            >
              {cat.label}
            </button>
          );
        })}
      </div>

      {/* Horizontal thumbnail strip */}
      <div className="flex items-start gap-2.5 overflow-x-auto no-scrollbar px-4 pt-1 pb-1">
        {/* Original ("原图") card */}
        <button
          type="button"
          data-testid="preset-card-original"
          onClick={() => selectPreset(null)}
          className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
        >
          <div
            className={`w-[62px] h-[62px] rounded-[12px] overflow-hidden bg-[#1A1C20] transition-all ${
              !selectedId
                ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
                : 'border border-white/10'
            }`}
          >
            {thumbs[ORIGINAL_THUMB_KEY] || activePhotoThumbUrl ? (
              <img
                src={thumbs[ORIGINAL_THUMB_KEY] || activePhotoThumbUrl}
                alt="原图"
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full bg-[#24272F]" />
            )}
          </div>
          <span
            className={`text-[12px] leading-tight truncate max-w-full ${
              !selectedId ? 'text-[#FF8A65] font-medium' : 'text-[#9CA2B0]'
            }`}
          >
            原图
          </span>
        </button>

        {/* Category preset cards */}
        {categoryPresets.map((preset) => {
          const isSelected = selectedId === preset.id;
          const thumbSrc = thumbs[preset.id];
          const fallbackSrc = thumbs[ORIGINAL_THUMB_KEY] || activePhotoThumbUrl;
          return (
            <button
              key={preset.id}
              type="button"
              data-testid={`preset-card-${preset.id}`}
              onClick={() => selectPreset(preset.id)}
              className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
            >
              <div
                className={`relative w-[62px] h-[62px] rounded-[12px] overflow-hidden transition-all ${
                  isSelected
                    ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
                    : 'border border-white/10'
                }`}
                style={{ background: preset.previewGradient }}
              >
                {thumbSrc ? (
                  <img
                    src={thumbSrc}
                    alt={preset.name}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <>
                    {fallbackSrc ? (
                      <img
                        src={fallbackSrc}
                        alt={preset.name}
                        className="w-full h-full object-cover opacity-70"
                      />
                    ) : null}
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 bg-gradient-to-r from-transparent via-white/25 to-transparent ceivi-shimmer"
                    />
                  </>
                )}
              </div>
              <span
                className={`text-[12px] leading-tight truncate max-w-full ${
                  isSelected ? 'text-[#FF8A65] font-medium' : 'text-[#9CA2B0]'
                }`}
              >
                {preset.name}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
