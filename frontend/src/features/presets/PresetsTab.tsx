import React, { useEffect, useMemo, useState } from 'react';
import { RefreshCw, Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import type { PresetItem } from '../../types/recipe';
import { BrandLogo, Slider } from '../../ui';
import { findPreset } from './presetApi';
import {
  ORIGINAL_THUMB_KEY,
  sharedPresetThumbRenderer,
} from './thumbnailRenderer';

interface DisplayPresetCard {
  preset: PresetItem;
  cornerBadge: { text: string; tone: 'best' | 'ai' };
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

  const aiRecommendedPresets = useMemo(
    () => activePhoto?.aiRecommendedPresets ?? [],
    [activePhoto?.aiRecommendedPresets]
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

  const aiCards = useMemo<DisplayPresetCard[]>(
    () =>
      aiRecommendedPresets.map((preset, idx) => ({
        preset,
        cornerBadge:
          idx === 0
            ? { text: preset.badge || '最佳', tone: 'best' }
            : { text: preset.badge || 'AI', tone: 'ai' },
        reason: preset.recommendReason,
      })),
    [aiRecommendedPresets]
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

  // Render live thumbnails strictly for Original + per-image AI custom presets
  useEffect(() => {
    if (!activePhotoId || !activePhotoThumbUrl) return;
    let cancelled = false;

    const initial: Record<string, string> = {};
    const origHit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, ORIGINAL_THUMB_KEY);
    if (origHit) initial[ORIGINAL_THUMB_KEY] = origHit;
    for (const p of aiRecommendedPresets) {
      const hit = sharedPresetThumbRenderer.getCached(activePhotoId, orient, p.id);
      if (hit) initial[p.id] = hit;
    }
    setThumbs(initial);

    void sharedPresetThumbRenderer.renderBatch({
      photoId: activePhotoId,
      sourceUrl: activePhotoThumbUrl,
      orient,
      stats: activePhotoStats,
      presets: aiRecommendedPresets,
      onThumb: (id, dataUrl) => {
        if (cancelled) return;
        setThumbs((prev) => (prev[id] === dataUrl ? prev : { ...prev, [id]: dataUrl }));
      },
    });

    return () => {
      cancelled = true;
      sharedPresetThumbRenderer.cancel();
    };
  }, [activePhotoId, activePhotoThumbUrl, activePhotoStats, orient, aiRecommendedPresets]);

  const selectedId = recipe.preset.id;
  const intensity = selectedId ? recipe.preset.intensity : 0;
  const autoLoading = aiTaskLoading === 'autoRetouch' || aiTaskLoading === 'autoColor';

  const selectedReason = useMemo(() => {
    if (!selectedId) return null;
    const aiMatch = aiRecommendedPresets.find((p) => p.id === selectedId);
    return aiMatch?.recommendReason ?? null;
  }, [selectedId, aiRecommendedPresets]);

  const showAiSkeletons =
    aiRecommendedPresets.length === 0 && (recStatus === 'loading' || recStatus === 'idle');

  const fallbackSrc = thumbs[ORIGINAL_THUMB_KEY] || activePhotoThumbUrl;

  const renderPresetCard = (card: DisplayPresetCard) => {
    const { preset, cornerBadge } = card;
    const isSelected = selectedId === preset.id;
    const thumbSrc = thumbs[preset.id];
    const badgeClass =
      cornerBadge.tone === 'best'
        ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold shadow-[0_1px_4px_rgba(0,0,0,0.45)]'
        : 'bg-[#0E0F12]/82 text-[#FFD5C6] border border-[#FF8A65]/55 font-medium';

    return (
      <button
        key={preset.id}
        type="button"
        data-testid={`preset-card-${preset.id}`}
        data-ai-recommended="true"
        onClick={() => selectPreset(preset.id)}
        className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
      >
        <div
          className={`relative w-[62px] h-[62px] rounded-[12px] overflow-hidden transition-all ${
            isSelected
              ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
              : 'border border-[#FF8A65]/40'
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
          <span
            className={`pointer-events-none absolute top-1 left-1 px-1.5 py-[1px] rounded-[5px] text-[9px] leading-[13px] tracking-tight ${badgeClass}`}
          >
            {cornerBadge.text}
          </span>
        </div>
        <span
          className={`text-[12px] leading-tight truncate max-w-full ${
            isSelected ? 'text-[#FF8A65] font-medium' : 'text-[#FFD5C6]'
          }`}
        >
          {preset.name}
        </span>
      </button>
    );
  };

  return (
    <div data-testid="presets-tab" className="w-full pt-1.5 pb-2 flex flex-col gap-1.5">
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

      {/* Compact AI scene diagnosis / recommendation reason bar */}
      <div
        data-testid="preset-scene-bar"
        className="px-4 flex items-center justify-between gap-2 text-[11px] leading-tight min-h-[18px]"
      >
        <span className="inline-flex items-center gap-1 text-[#9CA2B0] truncate">
          <Sparkles className="w-3 h-3 shrink-0 text-[#FF8A65]" />
          <span className="truncate">
            {selectedReason ? (
              <>
                <span className="text-[#FF8A65]">推荐理由</span> · {selectedReason}
              </>
            ) : sceneSummary ? (
              <>
                <span className="text-[#FFD5C6]">AI 识别：{sceneSummary}</span> · 专属调色已按画面排序
              </>
            ) : recStatus === 'loading' || recStatus === 'idle' ? (
              'AI 正在根据照片风格生成专属调色…'
            ) : recStatus === 'error' ? (
              'AI 专属推荐加载失败'
            ) : (
              'AI 专属调色推荐'
            )}
          </span>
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

      {/* Horizontal AI custom preset strip */}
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

        {/* AI custom neural presets (or fixed-width shimmer placeholders while loading) */}
        {showAiSkeletons ? (
          [0, 1, 2, 3, 4].map((idx) => (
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
        ) : aiCards.length > 0 ? (
          aiCards.map(renderPresetCard)
        ) : recStatus === 'error' ? (
          <button
            type="button"
            data-testid="preset-ai-rec-retry-card"
            onClick={() => void fetchPresetRecommendations(true)}
            className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
          >
            <div className="w-[62px] h-[62px] rounded-[12px] bg-[#1A1C20] border border-[#FF8A65]/35 flex items-center justify-center text-[#FF8A65]">
              <RefreshCw className="w-5 h-5" />
            </div>
            <span className="text-[12px] leading-tight text-[#FFD5C6] truncate max-w-full">
              重试推荐
            </span>
          </button>
        ) : null}
      </div>
    </div>
  );
};
