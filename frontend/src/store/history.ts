/**
 * Pure undo/redo history with:
 *   - Transactions (`beginTransaction` / `commitTransaction`)
 *   - Smart same-dimension coalescing (`mergeKey`): repeated tweaks to the same
 *     control (e.g. trying 5 presets, adjusting exposure 4 times, picking 6 backdrop colors)
 *     update the latest step in place rather than flooding the timeline.
 *   - Auto-deduplication: if a coalesced tweak returns to the exact previous state
 *     (net change = 0), the redundant step is automatically popped cleanly.
 *   - Protected version snapshots (`pinned`): user-saved milestones are never overwritten
 *     by coalescing and can be filtered/compared directly in the History panel.
 *   - Non-destructive `jumpToIndex` for arbitrary rollback & two-step A/B comparison.
 */

export interface HistoryMeta {
  id: string;
  label: string;
  at: number;
  /** Semantic merge bucket (e.g. 'preset', 'color:exposure', 'beauty:smooth', 'bg:replace', 'clarity'). */
  mergeKey?: string;
  /** True when the user explicitly saved/starred this step as a version snapshot. */
  pinned?: boolean;
  /** Optional custom snapshot label (e.g. '版本 1'). */
  snapshotName?: string;
}

export interface History<T> {
  past: T[];
  present: T;
  future: T[];
  /** Snapshot taken at `begin`; non-null while a transaction is open. */
  txBase: T | null;
  /** Parallel step metadata for right-side History panel & arbitrary two-step comparison. */
  pastMeta?: HistoryMeta[];
  presentMeta?: HistoryMeta;
  futureMeta?: HistoryMeta[];
  txBaseMeta?: HistoryMeta | null;
  txLabel?: string | null;
  txMergeKey?: string | null;
}

export interface HistoryTimelineEntry<T> {
  index: number;
  state: T;
  meta: HistoryMeta;
  isCurrent: boolean;
  isFuture: boolean;
}

export const MAX_HISTORY = 50;

let metaSeq = 0;

function makeMeta(label: string, mergeKey?: string | null): HistoryMeta {
  return {
    id: `h_${++metaSeq}_${Date.now().toString(36)}`,
    label,
    at: Date.now(),
    ...(mergeKey ? { mergeKey } : {}),
  };
}

function defaultStatesEqual<T>(a: T, b: T): boolean {
  if (a === b) return true;
  try {
    return JSON.stringify(a) === JSON.stringify(b);
  } catch {
    return false;
  }
}

function ensurePastMeta<T>(h: History<T>): HistoryMeta[] {
  if (h.pastMeta && h.pastMeta.length === h.past.length) return h.pastMeta;
  return h.past.map((_, idx) => makeMeta(idx === 0 ? '原图' : `步骤 ${idx}`));
}

function ensurePresentMeta<T>(h: History<T>): HistoryMeta {
  if (h.presentMeta) return h.presentMeta;
  return makeMeta(h.past.length === 0 ? '原图' : `步骤 ${h.past.length}`);
}

function ensureFutureMeta<T>(h: History<T>): HistoryMeta[] {
  if (h.futureMeta && h.futureMeta.length === h.future.length) return h.futureMeta;
  const baseIdx = h.past.length + 1;
  return h.future.map((_, idx) => makeMeta(`步骤 ${baseIdx + idx}`));
}

export function createHistory<T>(present: T, initialLabel = '原图'): History<T> {
  return {
    past: [],
    present,
    future: [],
    txBase: null,
    pastMeta: [],
    presentMeta: makeMeta(initialLabel),
    futureMeta: [],
    txBaseMeta: null,
    txLabel: null,
    txMergeKey: null,
  };
}

function pushOrCoalesce<T>(
  past: T[],
  pastMeta: HistoryMeta[],
  prevState: T,
  prevMeta: HistoryMeta,
  nextState: T,
  nextLabel: string,
  mergeKey: string | undefined,
  limit: number,
  isEqual: (a: T, b: T) => boolean
): History<T> {
  // Smart coalescing: same mergeKey on an unpinned active tip (not step 0 原图)
  if (
    mergeKey &&
    past.length > 0 &&
    !prevMeta.pinned &&
    prevMeta.mergeKey === mergeKey
  ) {
    const baseline = past[past.length - 1];
    const baselineMeta = pastMeta[pastMeta.length - 1];
    // Auto-dedupe: if repeated tweaks returned back to the exact previous baseline, pop the redundant step!
    if (isEqual(baseline, nextState)) {
      return {
        past: past.slice(0, -1),
        present: baseline,
        future: [],
        txBase: null,
        pastMeta: pastMeta.slice(0, -1),
        presentMeta: baselineMeta,
        futureMeta: [],
        txBaseMeta: null,
        txLabel: null,
        txMergeKey: null,
      };
    }
    // Coalesce in-place: keep original pre-edit baseline in `past` so Undo rolls back cleanly
    return {
      past,
      present: nextState,
      future: [],
      txBase: null,
      pastMeta,
      presentMeta: {
        ...prevMeta,
        label: nextLabel,
        at: Date.now(),
        mergeKey,
      },
      futureMeta: [],
      txBaseMeta: null,
      txLabel: null,
      txMergeKey: null,
    };
  }

  const nextPast = [...past, prevState].slice(-limit);
  const nextPastMeta = [...pastMeta, prevMeta].slice(-limit);
  return {
    past: nextPast,
    present: nextState,
    future: [],
    txBase: null,
    pastMeta: nextPastMeta,
    presentMeta: makeMeta(nextLabel, mergeKey),
    futureMeta: [],
    txBaseMeta: null,
    txLabel: null,
    txMergeKey: null,
  };
}

/** Replace present. With `record` (and no open tx) the previous present becomes undoable (or coalesced). */
export function setPresent<T>(
  h: History<T>,
  next: T,
  record: boolean,
  limit = MAX_HISTORY,
  label?: string,
  mergeKey?: string,
  isEqual: (a: T, b: T) => boolean = defaultStatesEqual
): History<T> {
  if (next === h.present) return h;
  const pastMeta = ensurePastMeta(h);
  const presentMeta = ensurePresentMeta(h);
  const futureMeta = ensureFutureMeta(h);

  if (h.txBase !== null || !record) {
    return {
      ...h,
      present: next,
      pastMeta,
      presentMeta: label ? { ...presentMeta, label } : presentMeta,
      futureMeta,
      txLabel: label ?? h.txLabel ?? null,
      txMergeKey: mergeKey ?? h.txMergeKey ?? null,
    };
  }

  if (isEqual(h.present, next)) {
    return h;
  }

  const effectiveLabel = label || `编辑 #${h.past.length + 1}`;
  return pushOrCoalesce(
    h.past,
    pastMeta,
    h.present,
    presentMeta,
    next,
    effectiveLabel,
    mergeKey,
    limit,
    isEqual
  );
}

export function beginTransaction<T>(h: History<T>, label?: string, mergeKey?: string): History<T> {
  if (h.txBase !== null) return h;
  return {
    ...h,
    txBase: h.present,
    txBaseMeta: ensurePresentMeta(h),
    txLabel: label ?? null,
    txMergeKey: mergeKey ?? null,
  };
}

export function commitTransaction<T>(
  h: History<T>,
  limit = MAX_HISTORY,
  label?: string,
  mergeKey?: string,
  isEqual: (a: T, b: T) => boolean = defaultStatesEqual
): History<T> {
  if (h.txBase === null) return h;
  const pastMeta = ensurePastMeta(h);
  const baseMeta = h.txBaseMeta ?? ensurePresentMeta(h);
  if (h.txBase === h.present || isEqual(h.txBase, h.present)) {
    return {
      ...h,
      txBase: null,
      txBaseMeta: null,
      txLabel: null,
      txMergeKey: null,
      pastMeta,
      presentMeta: baseMeta,
      futureMeta: ensureFutureMeta(h),
    };
  }
  const finalLabel = label || h.txLabel || `调整 #${h.past.length + 1}`;
  const finalMergeKey = mergeKey ?? h.txMergeKey ?? undefined;
  return pushOrCoalesce(
    h.past,
    pastMeta,
    h.txBase,
    baseMeta,
    h.present,
    finalLabel,
    finalMergeKey,
    limit,
    isEqual
  );
}

export function undo<T>(h: History<T>): History<T> {
  const committed = commitTransaction(h);
  if (committed.past.length === 0) return committed;
  const pastMeta = ensurePastMeta(committed);
  const presentMeta = ensurePresentMeta(committed);
  const futureMeta = ensureFutureMeta(committed);
  const prev = committed.past[committed.past.length - 1];
  const prevMeta = pastMeta[pastMeta.length - 1];
  return {
    past: committed.past.slice(0, -1),
    present: prev,
    future: [committed.present, ...committed.future],
    txBase: null,
    pastMeta: pastMeta.slice(0, -1),
    presentMeta: prevMeta,
    futureMeta: [presentMeta, ...futureMeta],
    txBaseMeta: null,
    txLabel: null,
    txMergeKey: null,
  };
}

export function redo<T>(h: History<T>): History<T> {
  const committed = commitTransaction(h);
  if (committed.future.length === 0) return committed;
  const pastMeta = ensurePastMeta(committed);
  const presentMeta = ensurePresentMeta(committed);
  const futureMeta = ensureFutureMeta(committed);
  const [next, ...rest] = committed.future;
  const [nextMeta, ...restMeta] = futureMeta;
  return {
    past: [...committed.past, committed.present],
    present: next,
    future: rest,
    txBase: null,
    pastMeta: [...pastMeta, presentMeta],
    presentMeta: nextMeta,
    futureMeta: restMeta,
    txBaseMeta: null,
    txLabel: null,
    txMergeKey: null,
  };
}

/**
 * Jump directly to any index in the unified timeline `[...past, present, ...future]`
 * without discarding future steps, allowing arbitrary rollback & forward stepping.
 */
export function jumpToIndex<T>(h: History<T>, index: number): History<T> {
  const committed = commitTransaction(h);
  const allStates = [...committed.past, committed.present, ...committed.future];
  const allMeta = [
    ...ensurePastMeta(committed),
    ensurePresentMeta(committed),
    ...ensureFutureMeta(committed),
  ];
  if (index < 0 || index >= allStates.length || index === committed.past.length) {
    return committed;
  }
  return {
    past: allStates.slice(0, index),
    present: allStates[index],
    future: allStates.slice(index + 1),
    txBase: null,
    pastMeta: allMeta.slice(0, index),
    presentMeta: allMeta[index],
    futureMeta: allMeta.slice(index + 1),
    txBaseMeta: null,
    txLabel: null,
    txMergeKey: null,
  };
}

/**
 * Toggle a step's protected Snapshot status (`pinned`).
 * Pinned snapshots are never overwritten by smart coalescing and can be filtered in the History panel.
 */
export function togglePinSnapshot<T>(
  h: History<T>,
  index: number,
  snapshotName?: string
): History<T> {
  const pastMeta = ensurePastMeta(h);
  const presentMeta = ensurePresentMeta(h);
  const futureMeta = ensureFutureMeta(h);
  const allMeta = [...pastMeta, presentMeta, ...futureMeta];
  if (index < 0 || index >= allMeta.length) return h;

  const target = allMeta[index];
  const nextPinned = !target.pinned;
  const existingSnapCount = allMeta.filter((m) => m.pinned).length;
  const nextMetaItem: HistoryMeta = {
    ...target,
    pinned: nextPinned,
    snapshotName: nextPinned
      ? snapshotName || target.snapshotName || `快照 ${existingSnapCount + 1}`
      : undefined,
  };
  const updated = allMeta.map((m, idx) => (idx === index ? nextMetaItem : m));
  const curIdx = h.past.length;
  return {
    ...h,
    pastMeta: updated.slice(0, curIdx),
    presentMeta: updated[curIdx],
    futureMeta: updated.slice(curIdx + 1),
  };
}

export function getHistoryTimeline<T>(h: History<T>): {
  entries: Array<HistoryTimelineEntry<T>>;
  currentIndex: number;
} {
  const pastMeta = ensurePastMeta(h);
  const presentMeta = ensurePresentMeta(h);
  const futureMeta = ensureFutureMeta(h);
  const currentIndex = h.past.length;
  const entries: Array<HistoryTimelineEntry<T>> = [];

  for (let i = 0; i < h.past.length; i++) {
    entries.push({
      index: i,
      state: h.past[i],
      meta: pastMeta[i],
      isCurrent: false,
      isFuture: false,
    });
  }
  entries.push({
    index: currentIndex,
    state: h.present,
    meta: presentMeta,
    isCurrent: true,
    isFuture: false,
  });
  for (let i = 0; i < h.future.length; i++) {
    entries.push({
      index: currentIndex + 1 + i,
      state: h.future[i],
      meta: futureMeta[i],
      isCurrent: false,
      isFuture: true,
    });
  }
  return { entries, currentIndex };
}

export const canUndo = <T>(h: History<T>) =>
  h.past.length > 0 || (h.txBase !== null && h.txBase !== h.present);
export const canRedo = <T>(h: History<T>) => h.future.length > 0;
