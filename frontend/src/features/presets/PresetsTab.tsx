import React, { useEffect, useMemo, useState } from 'react';
import { RefreshCw, Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import type { PresetItem } from '../../types/recipe';
import { BrandLogo, Slider } from '../../ui';
import {
  BUILTIN_PRESETS,
  findPreset,
  getPresetCategories,
  presetsForCategory,
} from './presetApi';
import {
  ORIGINAL_THUMB_KEY,
  sharedPresetThumbRenderer,
} from './thumbnailRenderer';

const RECOMMENDED_CAT_ID = 'recommended';

interface DisplayPresetCard {
  preset: PresetItem;
  cornerBadge?: { text: string; tone: 'best' | 'ai' | 'match' };
  reason?: string;
}

export const PresetsTab: React.FC = () => {
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const recipe = useEditorStore((s) => s.history.present);
  const aiTaskLoading = useEditorStore((s) => s.aiTaskLoading);
  const selectPreset = useEditorStore((s) => s.selectPreset);
  const setPresetIntensity = useEditorStore((s) => s.setPresetIntensity);
  const runAutoRetouch = useEditorStore((s) => s.runAutoRetouch);
  const fetchPresetRecommendations = useEditorStore((s) => s.fetchPresetRecommendations);
  const beginTransaction = useEditorStore((s) => s.beginTransaction);
  const commitTransaction = useEditorStore((s) => s.commitTransaction);

  const baseCategories = useMemo(() => getPresetCategories(), []);
  const categories = useMemo(
    () => [{ id: RECOMMENDED_CAT_ID, label: '推荐' }, ...baseCategories],
    [baseCategories]
  );

  const aiRecommendedPresets = useMemo(
    () => activePhoto?.aiRecommendedPresets ?? [],
    [activePhoto?.aiRecommendedPresets]
  );
  const recommendedBuiltinIds = useMemo(
    () => activePhoto?.recommendedBuiltinIds ?? [],
    [activePhoto?.recommendedBuiltinIds]
  );
  const recStatus = activePhoto?.presetRecStatus ?? 'idle';
  const sceneSummary = activePhoto?.sceneSummary ?? null;

  const activePreset = useMemo(() => {
    if (!recipe.preset.id) return undefined;
    return (
      aiRecommendedPresets.find((p) => p.id === recipe.preset.id) ??
      findPreset(recipe.preset.id)
    );
  }, [recipe.preset.id, aiRecommendedPresets]);

  const [activeCategory, setActiveCategory] = useState<string>(RECOMMENDED_CAT_ID);

  // Sync category tab only when user undoes/redoes into a preset not shown in the current tab
  useEffect(() => {
    if (!activePreset) return;
    if (activeCategory === RECOMMENDED_CAT_ID) return;
    if (activePreset.isDynamicAi) {
      setActiveCategory(RECOMMENDED_CAT_ID);
      return;
    }
    if (baseCategories.some((c) => c.id === activePreset.category) && activeCategory !== activePreset.category) {
      setActiveCategory(activePreset.category);
    }
  }, [activePreset, activeCategory, baseCategories]);

  // Build focused cards for the Recommended tab:
  //   AI Custom Presets (1..3) -> [divider] -> Top 1..2 Non-Overlapping Style Complements (film/mood/bw)
  // (Other style filters live cleanly under 胶片 / 氛围 / 黑白 tabs — no redundant 16-card dump!)
  const recommendedLayout = useMemo(() => {
    const aiCards: DisplayPresetCard[] = aiRecommendedPresets.map((preset, idx) => ({
      preset,
      cornerBadge:
        idx === 0
          ? { text: preset.badge || '最佳', tone: 'best' }
          : { text: preset.badge || 'AI', tone: 'ai' },
      reason: preset.recommendReason,
    }));

    const matchedIds = new Set<string>();
    const styleComplementCards: DisplayPresetCard[] = [];
    for (const rec of recommendedBuiltinIds) {
      const p = findPreset(rec.id);
      if (!p || p.category === 'portrait' || matchedIds.has(p.id)) continue;
      matchedIds.add(p.id);
      styleComplementCards.push({
        preset: p,
        cornerBadge: { text: '风格', tone: 'match' },
        reason: rec.reason,
      });
      if (styleComplementCards.length >= 2) break;
    }

    // Graceful fallback if recommendation API failed so the default tab is never blank
    if (aiCards.length === 0 && styleComplementCards.length === 0 && recStatus === 'error') {
      for (const fallbackId of ['film-portra400', 'mood-sunsetgold', 'bw-soft']) {
        const p = findPreset(fallbackId);
        if (p) {
          styleComplementCards.push({
            preset: p,
            cornerBadge: { text: '风格', tone: 'match' },
          });
        }
      }
    }

    return { aiCards, styleComplementCards };
  }, [aiRecommendedPresets, recommendedBuiltinIds, recStatus]);

  const categoryBuiltins = useMemo(
    () => (activeCategory === RECOMMENDED_CAT_ID ? [] : presetsForCategory(activeCategory)),
    [activeCategory]
  );

  const visiblePresets = useMemo<PresetItem[]>(() => {
    if (activeCategory === RECOMMENDED_CAT_ID) {
      return [
        ...recommendedLayout.aiCards.map((c) => c.preset),
        ...recommendedLayout.styleComplementCards.map((c) => c.preset),
      ];
    }
    return categoryBuiltins;
  }, [activeCategory, recommendedLayout, categoryBuiltins]);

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

  const allPresetsPool = useMemo(() => {
    const seen = new Set<string>();
    const merged: PresetItem[] = [];
    const activeBuiltins = BUILTIN_PRESETS.filter((p) => p.category !== 'portrait');
    for (const p of [...aiRecommendedPresets, ...activeBuiltins]) {
      if (seen.has(p.id)) continue;
      seen.add(p.id);
      merged.push(p);
    }
    return merged;
  }, [aiRecommendedPresets]);

  // Lazily render live thumbnails for visible presets first (AI custom + matched first!),
  // then warm remaining presets in the background.
  useEffect(() => {
    if (!activePhotoId || !activePhotoThumbUrl) return;
    let cancelled = false;

    const initial: Record<string, string> = {};
    const origHit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, ORIGINAL_THUMB_KEY);
    if (origHit) initial[ORIGINAL_THUMB_KEY] = origHit;
    for (const p of allPresetsPool) {
      const hit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, p.id);
      if (hit) initial[p.id] = hit;
    }
    setThumbs(initial);

    const visibleIds = new Set(visiblePresets.map((p) => p.id));
    const orderedPresets = [
      ...visiblePresets,
      ...allPresetsPool.filter((p) => !visibleIds.has(p.id)),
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
  }, [activePhotoId, activePhotoThumbUrl, activePhotoStats, orient, visiblePresets, allPresetsPool]);

  const selectedId = recipe.preset.id;
  const intensity = selectedId ? recipe.preset.intensity : 0;
  const autoLoading = aiTaskLoading === 'autoRetouch' || aiTaskLoading === 'autoColor';

  const selectedReason = useMemo(() => {
    if (!selectedId) return null;
    const aiMatch = aiRecommendedPresets.find((p) => p.id === selectedId);
    if (aiMatch?.recommendReason) return aiMatch.recommendReason;
    const builtinMatch = recommendedBuiltinIds.find((r) => r.id === selectedId);
    if (builtinMatch?.reason) return builtinMatch.reason;
    return null;
  }, [selectedId, aiRecommendedPresets, recommendedBuiltinIds]);

  const showAiSkeletons =
    activeCategory === RECOMMENDED_CAT_ID &&
    aiRecommendedPresets.length === 0 &&
    (recStatus === 'loading' || recStatus === 'idle');

  const hasAiSection = recommendedLayout.aiCards.length > 0 || showAiSkeletons;

  const fallbackSrc = thumbs[ORIGINAL_THUMB_KEY] || activePhotoThumbUrl;

  const renderPresetCard = (card: DisplayPresetCard) => {
    const { preset, cornerBadge } = card;
    const isSelected = selectedId === preset.id;
    const thumbSrc = thumbs[preset.id];
    const badgeClass =
      cornerBadge?.tone === 'best'
        ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold shadow-[0_1px_4px_rgba(0,0,0,0.45)]'
        : cornerBadge?.tone === 'ai'
          ? 'bg-[#0E0F12]/82 text-[#FFD5C6] border border-[#FF8A65]/55 font-medium'
          : 'bg-black/72 text-[#FFD5C6] border border-white/18 font-medium';

    return (
      <button
        key={preset.id}
        type="button"
        data-testid={`preset-card-${preset.id}`}
        data-ai-recommended={cornerBadge ? 'true' : undefined}
        onClick={() => selectPreset(preset.id)}
        className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
      >
        <div
          className={`relative w-[62px] h-[62px] rounded-[12px] overflow-hidden transition-all ${
            isSelected
              ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
              : cornerBadge?.tone === 'best' || cornerBadge?.tone === 'ai'
                ? 'border border-[#FF8A65]/40'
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
          {cornerBadge && (
            <span
              className={`pointer-events-none absolute top-1 left-1 px-1.5 py-[1px] rounded-[5px] text-[9px] leading-[13px] tracking-tight ${badgeClass}`}
            >
              {cornerBadge.text}
            </span>
          )}
        </div>
        <span
          className={`text-[12px] leading-tight truncate max-w-full ${
            isSelected
              ? 'text-[#FF8A65] font-medium'
              : cornerBadge?.tone === 'best' || cornerBadge?.tone === 'ai'
                ? 'text-[#FFD5C6]'
                : 'text-[#9CA2B0]'
          }`}
        >
          {preset.name}
        </span>
      </button>
    );
  };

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
            defaultValue={activePreset?.isDynamicAi ? 100 : 80}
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

      {/* Category tabs: 推荐 / 胶片 / 氛围 / 黑白 */}
      <div className="flex items-center justify-center gap-5 px-4">
        {categories.map((cat) => {
          const active = cat.id === activeCategory;
          const isRecTab = cat.id === RECOMMENDED_CAT_ID;
          return (
            <button
              key={cat.id}
              type="button"
              data-testid={`preset-cat-${cat.id}`}
              onClick={() => setActiveCategory(cat.id)}
              className={`min-h-[34px] px-1 text-[14px] inline-flex items-center gap-1 transition-colors ${
                active ? 'text-[#FF8A65] font-medium' : 'text-[#8E94A3]'
              }`}
            >
              {isRecTab && <Sparkles className="w-3 h-3" />}
              <span>{cat.label}</span>
            </button>
          );
        })}
      </div>

      {/* Compact AI scene diagnosis / recommendation reason bar on 推荐 tab */}
      {activeCategory === RECOMMENDED_CAT_ID && (
        <div
          data-testid="preset-scene-bar"
          className="px-4 flex items-center justify-between gap-2 text-[11px] leading-tight min-h-[16px]"
        >
          <span className="text-[#9CA2B0] truncate">
            {selectedReason ? (
              <>
                <span className="text-[#FF8A65]">推荐理由</span> · {selectedReason}
              </>
            ) : sceneSummary ? (
              <>
                <span className="text-[#FFD5C6]">AI 识别：{sceneSummary}</span> · 专属调色已置顶
              </>
            ) : recStatus === 'loading' || recStatus === 'idle' ? (
              'AI 正在根据照片风格生成专属调色…'
            ) : (
              '精选风格滤镜'
            )}
          </span>
          {recStatus === 'error' && (
            <button
              type="button"
              data-testid="preset-rec-retry-btn"
              onClick={() => void fetchPresetRecommendations(true)}
              className="shrink-0 inline-flex items-center gap-1 text-[#FF8A65] hover:text-[#FFD5C6]"
            >
              <RefreshCw className="w-3 h-3" />
              <span>重试推荐</span>
            </button>
          )}
        </div>
      )}

      {/* Horizontal thumbnail strip */}
      <div
        data-testid="preset-strip"
        className="flex items-start gap-2.5 overflow-x-auto no-scrollbar px-4 pt-1 pb-1"
      >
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
            {fallbackSrc ? (
              <img
                src={fallbackSrc}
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

        {activeCategory === RECOMMENDED_CAT_ID ? (
          <>
            {/* 1. AI custom neural presets (or fixed-width shimmer placeholders while loading) */}
            {showAiSkeletons
              ? [0, 1, 2].map((idx) => (
                  <div
                    key={`ai-skel-${idx}`}
                    data-testid="preset-ai-rec-skeleton"
                    aria-hidden="true"
                    className="shrink-0 flex flex-col items-center gap-1.5 w-[64px]"
                  >
                    <div className="relative w-[62px] h-[62px] rounded-[12px] overflow-hidden bg-[#1D1F26] border border-[#FF8A65]/25">
                      <div className="absolute inset-0 bg-gradient-to-r from-transparent via-[#FF8A65]/18 to-transparent ceivi-shimmer" />
                    </div>
                    <span className="text-[11px] leading-tight text-[#7E8594]">AI 定制</span>
                  </div>
                ))
              : recommendedLayout.aiCards.map(renderPresetCard)}

            {/* 2. Subtle divider between AI custom looks and stylistic filter complements */}
            {hasAiSection && recommendedLayout.styleComplementCards.length > 0 && (
              <div
                aria-hidden="true"
                data-testid="preset-rec-divider"
                className="shrink-0 w-[1px] h-[44px] mt-[9px] bg-white/12 rounded-full"
              />
            )}

            {/* 3. Top 1..2 non-overlapping stylistic complements (film / mood / bw) */}
            {recommendedLayout.styleComplementCards.map(renderPresetCard)}
          </>
        ) : (
          /* Stylistic category view: 胶片 / 氛围 / 黑白 */
          categoryBuiltins.map((preset) => renderPresetCard({ preset }))
        )}
      </div>
    </div>
  );
};
