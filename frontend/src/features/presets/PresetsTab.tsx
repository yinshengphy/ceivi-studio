import React, { useEffect, useMemo, useState } from 'react';
import { Ban, Check, Loader2, RefreshCw, ScanSearch, Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/useEditorStore';
import type { PresetItem } from '../../types/recipe';
import { BrandLogo, Slider } from '../../ui';
import { isBeautyActive } from '../beauty/beautyModel';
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
  const clarityAvailable = useEditorStore((s) => Boolean(s.serverFeatures.clarityEnhance));
  const selectPreset = useEditorStore((s) => s.selectPreset);
  const setPresetIntensity = useEditorStore((s) => s.setPresetIntensity);
  const runAutoRetouch = useEditorStore((s) => s.runAutoRetouch);
  const toggleClarityEnhance = useEditorStore((s) => s.toggleClarityEnhance);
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
  const initialAutoRetouchRunning =
    Boolean(activePhoto?.autoRetouchPending) &&
    (recStatus === 'loading' ||
      recStatus === 'idle' ||
      activePhoto?.aiAssets.status === 'analyzing');
  const autoLoading =
    aiTaskLoading === 'autoRetouch' ||
    aiTaskLoading === 'autoColor' ||
    initialAutoRetouchRunning;

  const clarityLoading = activePhoto?.clarityStatus === 'loading';
  const clarityEnabled = Boolean(activePhoto?.clarityEnabled);
  const clarityScale = activePhoto?.clarityScale ?? 1;

  const beautyActive = isBeautyActive(recipe);
  const beautyAmount = recipe.beautyAuto?.amount ?? 0;
  const hasFace = (activePhoto?.aiAssets.faces?.length ?? 0) > 0;
  const bestPreset = aiRecommendedPresets[0];
  const isAutoRetouchApplied = Boolean(
    !autoLoading &&
      bestPreset &&
      selectedId === bestPreset.id &&
      intensity === 100 &&
      (!hasFace || beautyActive)
  );

  const selectedReason = useMemo(() => {
    if (!selectedId) return null;
    const aiMatch = aiRecommendedPresets.find((p) => p.id === selectedId);
    return aiMatch?.recommendReason ?? null;
  }, [selectedId, aiRecommendedPresets]);

  const statusLine = useMemo(() => {
    if (clarityLoading) {
      return '正在进行 AI 超清画质增强…';
    }
    if (initialAutoRetouchRunning) {
      return '正在自动分析画面与人像，即将完成一键精修…';
    }
    const claritySuffix = clarityEnabled
      ? clarityScale > 1
        ? ` · 超清 ${clarityScale}×`
        : ' · 已超清'
      : '';
    const beautyLabel = beautyAmount > 0 ? `自然美颜 ${beautyAmount}%` : '人像美颜';
    if (activePreset && beautyActive) {
      return `已启用：${activePreset.name} + ${beautyLabel}${claritySuffix}`;
    }
    if (activePreset) {
      return `已启用调色：${activePreset.name} · 美颜未开启${claritySuffix}`;
    }
    if (beautyActive) {
      return `调色预设已关闭 · 已保留${beautyLabel}${claritySuffix}`;
    }
    if (clarityEnabled) {
      return clarityScale > 1
        ? `已启用 AI 超清 ${clarityScale}× · 可一键叠加调色与美颜`
        : '已启用 AI 超清画质 · 可一键叠加调色与美颜';
    }
    return '一键应用最佳 AI 调色 + 自然美颜';
  }, [
    clarityLoading,
    clarityEnabled,
    clarityScale,
    initialAutoRetouchRunning,
    activePreset,
    beautyActive,
    beautyAmount,
  ]);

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
              : 'border border-[#FF8A65]/35 hover:border-[#FF8A65]/70'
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
    <div data-testid="presets-tab" className="w-full pt-2 pb-2 flex flex-col gap-1.5">
      {/* Zone 1: Unified AI Hub Hero Bar — diagnosis/status + AI 超清 toggle + AI 一键精修 CTA */}
      <div className="mx-4 px-3.5 py-2 rounded-2xl bg-gradient-to-r from-[#171920] via-[#1B1D24] to-[#261C19] border border-[#FF8A65]/22 flex flex-col sm:flex-row sm:items-center justify-between gap-2 sm:gap-3">
        <div className="min-w-0 flex-1 flex flex-col gap-0.5">
          <div
            data-testid="preset-scene-bar"
            className="flex items-center gap-1.5 text-[12px] leading-tight font-medium text-[#F4F5F7] min-w-0"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0 text-[#FF8A65]" />
            <span className="truncate">
              {selectedReason ? (
                <>
                  <span className="text-[#FF8A65]">推荐理由</span>
                  <span className="text-[#D2D6E0] font-normal"> · {selectedReason}</span>
                </>
              ) : sceneSummary ? (
                <span>AI 识别：{sceneSummary}</span>
              ) : recStatus === 'loading' || recStatus === 'idle' ? (
                'AI 正在根据照片风格生成专属调色…'
              ) : recStatus === 'error' ? (
                'AI 专属推荐加载失败'
              ) : (
                'AI 专属调色推荐'
              )}
            </span>
            {recStatus === 'error' && (
              <button
                type="button"
                data-testid="preset-rec-retry-btn"
                onClick={() => void fetchPresetRecommendations(true)}
                className="shrink-0 inline-flex items-center gap-1 text-[11px] text-[#FF8A65] hover:text-[#FFD5C6]"
              >
                <RefreshCw className="w-3 h-3" />
                <span>重试推荐</span>
              </button>
            )}
          </div>
          <p
            data-testid="preset-status-line"
            className="text-[11px] leading-tight text-[#8E94A3] truncate"
          >
            {statusLine}
          </p>
        </div>

        <div className="shrink-0 flex items-center justify-end gap-2">
          {clarityAvailable && (
            <button
              type="button"
              disabled={clarityLoading}
              data-testid="preset-clarity-btn"
              data-enabled={clarityEnabled ? 'true' : 'false'}
              aria-label="AI 超清画质"
              onClick={() => void toggleClarityEnhance()}
              className={`shrink-0 inline-flex items-center gap-1.5 h-[36px] px-3 rounded-full text-[12px] font-medium border transition-all active:scale-[0.97] disabled:opacity-70 ${
                clarityEnabled
                  ? 'bg-[#FF8A65]/18 border-[#FF8A65]/55 text-[#FFD5C6]'
                  : 'bg-white/[0.06] border-white/[0.12] text-[#D8DCE6] hover:bg-white/[0.11] hover:text-white'
              }`}
            >
              {clarityLoading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#FF8A65]" />
              ) : clarityEnabled ? (
                <Check className="w-3.5 h-3.5 text-[#FF8A65]" strokeWidth={2.4} />
              ) : (
                <ScanSearch className="w-3.5 h-3.5 text-[#FF8A65]" strokeWidth={1.9} />
              )}
              <span>
                {clarityLoading
                  ? '超清中'
                  : clarityEnabled
                    ? clarityScale > 1
                      ? `超清 ${clarityScale}×`
                      : '已超清'
                    : 'AI 超清'}
              </span>
            </button>
          )}

          <button
            type="button"
            disabled={autoLoading}
            data-testid="preset-ai-tone-btn"
            data-applied={isAutoRetouchApplied ? 'true' : 'false'}
            aria-label={isAutoRetouchApplied ? '已一键精修' : 'AI 一键精修'}
            onClick={() => void runAutoRetouch({ resetPreset: true })}
            className={
              isAutoRetouchApplied
                ? 'shrink-0 inline-flex items-center gap-1.5 h-[36px] px-3.5 rounded-full bg-[#FF8A65]/16 border border-[#FF8A65]/45 text-[#FFD5C6] text-[12.5px] font-semibold hover:bg-[#FF8A65]/24 active:scale-[0.97] transition-all'
                : 'shrink-0 inline-flex items-center gap-1.5 h-[36px] px-4 rounded-full bg-gradient-to-r from-[#FF7E5F] via-[#FF8A65] to-[#FFB393] text-[#0E0F12] text-[12.5px] font-bold tracking-wide shadow-[0_6px_20px_rgba(255,138,101,0.40)] ring-1 ring-white/30 hover:brightness-105 active:scale-[0.97] transition-all disabled:opacity-75'
            }
          >
            {autoLoading ? (
              <BrandLogo size={17} loading variant="mark" />
            ) : isAutoRetouchApplied ? (
              <Check className="w-3.5 h-3.5 text-[#FF8A65]" strokeWidth={2.5} />
            ) : (
              <Sparkles className="w-3.5 h-3.5 text-[#0E0F12]" strokeWidth={2.2} />
            )}
            <span>
              {initialAutoRetouchRunning
                ? '自动精修中…'
                : autoLoading
                  ? '精修中…'
                  : isAutoRetouchApplied
                    ? '已一键精修'
                    : 'AI 一键精修'}
            </span>
          </button>
        </div>
      </div>

      {/* Zone 2: Preset intensity slider (consistent placement above strip across all tabs) */}
      <div className="px-4">
        <Slider
          label="预设强度"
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

      {/* Zone 3: Horizontally scrollable (desktop-centered) AI preset strip */}
      <div
        data-testid="preset-strip"
        className="w-full overflow-x-auto no-scrollbar px-4 pt-0.5 pb-1"
      >
        <div className="mx-auto w-fit min-w-0 flex items-start gap-2.5">
          {/* None ("无预设") card — clears color preset only, preserving beauty & manual edits */}
          <button
            type="button"
            data-testid="preset-card-original"
            onClick={() => selectPreset(null)}
            className="shrink-0 flex flex-col items-center gap-1.5 w-[64px] active:scale-95 transition-transform"
          >
            <div
              className={`relative w-[62px] h-[62px] rounded-[12px] overflow-hidden bg-[#1A1C20] transition-all ${
                !selectedId
                  ? 'ring-2 ring-[#FF8A65] ring-offset-2 ring-offset-[#0E0F12]'
                  : 'border border-white/10 hover:border-white/25'
              }`}
            >
              {fallbackSrc ? (
                <img
                  src={fallbackSrc}
                  alt="无预设"
                  className="w-full h-full object-cover opacity-85"
                />
              ) : (
                <div className="w-full h-full bg-[#24272F]" />
              )}
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-1 left-1 w-[16px] h-[16px] rounded-[5px] bg-[#0E0F12]/78 border border-white/15 flex items-center justify-center text-[#D2D6E0]"
              >
                <Ban className="w-2.5 h-2.5" strokeWidth={2.2} />
              </span>
            </div>
            <span
              className={`text-[12px] leading-tight truncate max-w-full ${
                !selectedId ? 'text-[#FF8A65] font-medium' : 'text-[#9CA2B0]'
              }`}
            >
              无预设
            </span>
          </button>

          {/* Subtle hairline separating 无预设 from AI custom looks */}
          <div
            aria-hidden="true"
            className="shrink-0 w-[1px] h-[38px] mt-[12px] bg-white/10 rounded-full"
          />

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
    </div>
  );
};
