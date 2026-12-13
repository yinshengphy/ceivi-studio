import React, { useMemo, useState } from 'react';
import {
  Bookmark,
  Check,
  Columns2,
  GitCompareArrows,
  History,
  Pin,
  Redo2,
  RotateCcw,
  Undo2,
  X,
} from 'lucide-react';
import { platform } from '../../platform';
import { getHistoryTimeline } from '../../store/history';
import { diffRecipes } from '../../store/historyDiff';
import { useEditorStore } from '../../store/useEditorStore';

function formatTime(ts: number): string {
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export const HistoryPanel: React.FC = () => {
  const history = useEditorStore((s) => s.history);
  const historyCompareIndex = useEditorStore((s) => s.historyCompareIndex);
  const compareSplitMode = useEditorStore((s) => s.compareSplitMode);
  const canUndo = useEditorStore((s) => s.history.past.length > 0);
  const canRedo = useEditorStore((s) => s.history.future.length > 0);

  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const jumpToHistory = useEditorStore((s) => s.jumpToHistory);
  const toggleHistorySnapshot = useEditorStore((s) => s.toggleHistorySnapshot);
  const setHistoryCompareIndex = useEditorStore((s) => s.setHistoryCompareIndex);
  const setCompareSplitMode = useEditorStore((s) => s.setCompareSplitMode);
  const setHistoryPanelOpen = useEditorStore((s) => s.setHistoryPanelOpen);
  const resetRecipe = useEditorStore((s) => s.resetRecipe);

  const [filterMode, setFilterMode] = useState<'all' | 'snapshots'>('all');

  const timeline = useMemo(() => getHistoryTimeline(history), [history]);
  const currentEntry = timeline.entries[timeline.currentIndex];
  const compareBaseEntry =
    historyCompareIndex !== null ? timeline.entries[historyCompareIndex] ?? null : null;

  const snapshotCount = useMemo(
    () => timeline.entries.filter((e) => e.meta.pinned).length,
    [timeline.entries]
  );

  const visibleEntries = useMemo(() => {
    if (filterMode === 'all') return timeline.entries;
    // Snapshot filter shows Step 0 原图 + all user-pinned snapshots (+ pinned compare base)
    return timeline.entries.filter(
      (e) => e.index === 0 || Boolean(e.meta.pinned) || e.index === historyCompareIndex
    );
  }, [timeline.entries, filterMode, historyCompareIndex]);

  const stepDiffs = useMemo(() => {
    if (!compareBaseEntry || !currentEntry) return [];
    return diffRecipes(compareBaseEntry.state, currentEntry.state);
  }, [compareBaseEntry, currentEntry]);

  const handleToggleCompare = (e: React.MouseEvent, index: number) => {
    e.stopPropagation();
    platform.haptic('selection');
    if (historyCompareIndex === index) {
      setHistoryCompareIndex(null);
      setCompareSplitMode(false);
    } else {
      setHistoryCompareIndex(index);
    }
  };

  const handleToggleSnapshot = (e: React.MouseEvent, index: number) => {
    e.stopPropagation();
    toggleHistorySnapshot(index);
  };

  const currentPinned = Boolean(currentEntry?.meta.pinned);

  return (
    <>
      {/* Mobile backdrop */}
      <div
        data-testid="history-panel-backdrop"
        onClick={() => setHistoryPanelOpen(false)}
        className="fixed inset-0 z-30 bg-black/50 backdrop-blur-[2px] lg:hidden"
      />

      <aside
        data-testid="history-panel"
        aria-label="历史记录"
        className="fixed inset-y-0 right-0 z-40 w-[290px] max-w-[86vw] bg-[#13151A] border-l border-white/[0.08] flex flex-col shadow-2xl lg:static lg:z-10 lg:w-[284px] lg:max-w-none lg:shrink-0 lg:shadow-none"
      >
        {/* Header */}
        <div className="shrink-0 px-3.5 h-[48px] border-b border-white/[0.08] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <History className="w-4 h-4 text-[#FF8A65] shrink-0" />
            <span className="text-[14px] font-semibold text-white truncate">历史记录</span>
            <span className="px-1.5 py-0.5 rounded-full bg-white/[0.07] text-[11px] text-[#9CA2B0] tabular-nums">
              {timeline.entries.length}
            </span>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              aria-label="撤销一步"
              disabled={!canUndo}
              onClick={undo}
              className="w-7 h-7 rounded-lg flex items-center justify-center text-[#D2D6E0] hover:bg-white/10 disabled:opacity-30"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              aria-label="重做一步"
              disabled={!canRedo}
              onClick={redo}
              className="w-7 h-7 rounded-lg flex items-center justify-center text-[#D2D6E0] hover:bg-white/10 disabled:opacity-30"
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              aria-label="关闭历史记录"
              data-testid="history-panel-close"
              onClick={() => setHistoryPanelOpen(false)}
              className="w-7 h-7 rounded-lg flex items-center justify-center text-[#9CA2B0] hover:text-white hover:bg-white/10"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Snapshot Filter & Quick Save Milestone Bar */}
        <div className="shrink-0 px-3 py-2 border-b border-white/[0.06] flex items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="历史筛选"
            className="inline-flex items-center p-0.5 rounded-lg bg-[#1A1C23] border border-white/[0.06]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={filterMode === 'all'}
              data-testid="history-filter-all"
              onClick={() => setFilterMode('all')}
              className={`h-[26px] px-2.5 rounded-md text-[11px] font-medium transition-colors ${
                filterMode === 'all'
                  ? 'bg-white/[0.12] text-white'
                  : 'text-[#8E94A3] hover:text-[#D2D6E0]'
              }`}
            >
              全部 {timeline.entries.length}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={filterMode === 'snapshots'}
              data-testid="history-filter-snapshots"
              onClick={() => setFilterMode('snapshots')}
              className={`h-[26px] px-2.5 rounded-md text-[11px] font-medium transition-colors ${
                filterMode === 'snapshots'
                  ? 'bg-[#FF8A65]/22 text-[#FFD5C6]'
                  : 'text-[#8E94A3] hover:text-[#D2D6E0]'
              }`}
            >
              快照 {snapshotCount}
            </button>
          </div>

          <button
            type="button"
            data-testid="history-save-snapshot-btn"
            onClick={() => toggleHistorySnapshot()}
            className={`h-[28px] px-2.5 rounded-lg text-[11px] font-medium flex items-center gap-1 border transition-colors ${
              currentPinned
                ? 'bg-[#FF8A65]/20 border-[#FF8A65]/50 text-[#FFD5C6]'
                : 'bg-white/[0.05] border-white/[0.1] text-[#D2D6E0] hover:bg-white/[0.1]'
            }`}
          >
            <Bookmark
              className="w-3 h-3 text-[#FF8A65]"
              fill={currentPinned ? 'currentColor' : 'none'}
            />
            <span>{currentPinned ? '已存快照' : '存为快照'}</span>
          </button>
        </div>

        {/* Two-Step Compare Active Card OR Concise Tip */}
        {compareBaseEntry && currentEntry ? (
          <div className="shrink-0 px-3 py-2.5 border-b border-white/[0.06]">
            <div
              data-testid="history-compare-card"
              className="rounded-xl bg-[#FF8A65]/10 border border-[#FF8A65]/30 p-2.5 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12px] font-semibold text-[#FFD5C6] flex items-center gap-1.5">
                  <GitCompareArrows className="w-3.5 h-3.5 text-[#FF8A65]" />
                  <span>两步对比</span>
                </span>
                <button
                  type="button"
                  data-testid="history-compare-exit"
                  onClick={() => {
                    setHistoryCompareIndex(null);
                    setCompareSplitMode(false);
                  }}
                  className="text-[11px] text-[#FFB199] hover:text-white px-1.5 py-0.5 rounded bg-black/25"
                >
                  退出
                </button>
              </div>

              <div className="text-[11px] space-y-1 text-[#ECEEF2]">
                <div className="flex items-center gap-1.5 truncate">
                  <span className="px-1 py-0.2 rounded bg-[#FF8A65] text-[#0E0F12] font-semibold text-[10px] shrink-0">
                    A #{compareBaseEntry.index}
                  </span>
                  <span className="truncate">{compareBaseEntry.meta.label}</span>
                </div>
                <div className="flex items-center gap-1.5 truncate">
                  <span className="px-1 py-0.2 rounded bg-white/20 text-white font-semibold text-[10px] shrink-0">
                    B #{currentEntry.index}
                  </span>
                  <span className="truncate">{currentEntry.meta.label}</span>
                </div>
              </div>

              <button
                type="button"
                data-testid="history-split-toggle"
                onClick={() => {
                  platform.haptic('selection');
                  setCompareSplitMode(!compareSplitMode);
                }}
                className={`w-full h-[30px] rounded-lg text-[12px] font-medium flex items-center justify-center gap-1.5 transition-colors ${
                  compareSplitMode
                    ? 'bg-[#FF8A65] text-[#0E0F12]'
                    : 'bg-black/35 text-[#F4F5F7] border border-white/10 hover:bg-black/50'
                }`}
              >
                <Columns2 className="w-3.5 h-3.5" />
                <span>{compareSplitMode ? '已开启拖拽分屏（点此关闭）' : '开启拖拽分屏对比'}</span>
              </button>

              {/* Parameter diff summary */}
              <div
                data-testid="history-diff-list"
                className="max-h-[120px] overflow-y-auto pt-1 border-t border-white/[0.08] space-y-1"
              >
                {stepDiffs.length === 0 ? (
                  <p className="text-[11px] text-[#9CA2B0]">这两步参数一致（点击其他步骤切换 B）</p>
                ) : (
                  stepDiffs.map((d, i) => (
                    <div
                      key={`${d.category}-${d.label}-${i}`}
                      className="flex items-center justify-between gap-1.5 text-[11px]"
                    >
                      <span className="text-[#B8BECB] truncate">{d.label}</span>
                      <span className="text-[#FFD5C6] tabular-nums shrink-0">
                        {d.from} → {d.to}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="shrink-0 px-3 py-2 border-b border-white/[0.06]">
            <p className="text-[11px] leading-relaxed text-[#7E8594]">
              连续微调同一参数会自动合并为 1 步；点
              <span className="text-[#D2D6E0] mx-0.5">存为快照</span>
              保留关键版本，点
              <span className="text-[#D2D6E0] mx-0.5">对比</span>
              实时分屏查看差距。
            </p>
          </div>
        )}

        {/* Scrollable History Timeline */}
        <div
          data-testid="history-list"
          className="flex-1 min-h-0 overflow-y-auto px-2 py-2 space-y-1"
        >
          {visibleEntries.map((entry) => {
            const isPinnedBase = historyCompareIndex === entry.index;
            const isSnapshot = Boolean(entry.meta.pinned);
            return (
              <div
                key={`${entry.meta.id}-${entry.index}`}
                data-testid={`history-step-${entry.index}`}
                onClick={() => {
                  platform.haptic('light');
                  jumpToHistory(entry.index);
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    jumpToHistory(entry.index);
                  }
                }}
                className={`group flex items-center gap-2 px-2.5 py-2 rounded-xl cursor-pointer transition-colors ${
                  entry.isCurrent
                    ? 'bg-[#FF8A65]/18 border border-[#FF8A65]/40 text-white'
                    : isPinnedBase
                      ? 'bg-white/[0.07] border border-[#FF8A65]/25 text-[#ECEEF2]'
                      : entry.isFuture
                        ? 'bg-transparent border border-transparent text-[#6E7482] hover:bg-white/[0.04]'
                        : 'bg-transparent border border-transparent text-[#C8CDD8] hover:bg-white/[0.05]'
                }`}
              >
                <span
                  className={`w-5 h-5 rounded-md text-[10px] font-semibold flex items-center justify-center shrink-0 tabular-nums ${
                    entry.isCurrent
                      ? 'bg-[#FF8A65] text-[#0E0F12]'
                      : isSnapshot
                        ? 'bg-[#FF8A65]/25 text-[#FFD5C6]'
                        : isPinnedBase
                          ? 'bg-[#FF8A65]/30 text-[#FFD5C6]'
                          : 'bg-white/[0.07] text-[#8E94A3]'
                  }`}
                >
                  {isSnapshot ? (
                    <Bookmark className="w-3 h-3" fill="currentColor" />
                  ) : (
                    entry.index
                  )}
                </span>

                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[12px] font-medium truncate">{entry.meta.label}</span>
                    {entry.isCurrent && (
                      <span className="shrink-0 inline-flex items-center gap-0.5 text-[10px] text-[#FF8A65]">
                        <Check className="w-3 h-3" />
                      </span>
                    )}
                  </div>
                  <div className="text-[10px] text-[#6E7482] tabular-nums flex items-center gap-1.5">
                    <span>{formatTime(entry.meta.at)}</span>
                    {isSnapshot && (
                      <span className="text-[#FFD5C6] font-medium">
                        · {entry.meta.snapshotName || '快照'}
                      </span>
                    )}
                    {isPinnedBase && <span className="text-[#FF8A65] font-medium">· 基准 A</span>}
                    {entry.isCurrent && compareBaseEntry && !isPinnedBase && (
                      <span className="text-[#93C5FD] font-medium">· 对比 B</span>
                    )}
                    {entry.isFuture && <span>· 可恢复</span>}
                  </div>
                </div>

                <div className="shrink-0 flex items-center gap-1">
                  <button
                    type="button"
                    data-testid={`history-snapshot-btn-${entry.index}`}
                    title={isSnapshot ? '取消快照' : '标记为版本快照'}
                    onClick={(e) => handleToggleSnapshot(e, entry.index)}
                    className={`w-[24px] h-[24px] rounded-md flex items-center justify-center transition-colors ${
                      isSnapshot
                        ? 'bg-[#FF8A65]/25 text-[#FF8A65]'
                        : 'text-[#6E7482] opacity-70 hover:opacity-100 hover:bg-white/[0.1] hover:text-[#FFD5C6]'
                    }`}
                  >
                    <Bookmark className="w-3 h-3" fill={isSnapshot ? 'currentColor' : 'none'} />
                  </button>

                  <button
                    type="button"
                    data-testid={`history-compare-btn-${entry.index}`}
                    title={isPinnedBase ? '取消基准对比' : '固定为对比基准 A'}
                    onClick={(e) => handleToggleCompare(e, entry.index)}
                    className={`h-[24px] px-2 rounded-md text-[11px] flex items-center gap-1 transition-colors ${
                      isPinnedBase
                        ? 'bg-[#FF8A65] text-[#0E0F12] font-semibold'
                        : 'bg-white/[0.06] text-[#9CA2B0] hover:text-white hover:bg-white/[0.14]'
                    }`}
                  >
                    <Pin className="w-2.5 h-2.5" />
                    <span>{isPinnedBase ? '基准A' : '对比'}</span>
                  </button>
                </div>
              </div>
            );
          })}
          {filterMode === 'snapshots' && snapshotCount === 0 && (
            <p className="px-3 py-4 text-center text-[11px] text-[#7E8594]">
              暂未保存快照，点击上方「存为快照」记录关键成片版本
            </p>
          )}
        </div>

        {/* Footer quick reset */}
        {timeline.entries.length > 1 && (
          <div className="shrink-0 px-3 py-2 border-t border-white/[0.08] flex items-center justify-between gap-2">
            <button
              type="button"
              data-testid="history-jump-origin-btn"
              onClick={() => {
                platform.haptic('light');
                jumpToHistory(0);
              }}
              className="flex-1 h-[32px] rounded-lg bg-white/[0.05] hover:bg-white/[0.1] text-[12px] text-[#D2D6E0] flex items-center justify-center gap-1.5"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>回到原图</span>
            </button>
            <button
              type="button"
              onClick={resetRecipe}
              className="h-[32px] px-2.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.09] text-[11px] text-[#8E94A3] hover:text-white"
            >
              重置
            </button>
          </div>
        )}
      </aside>
    </>
  );
};
