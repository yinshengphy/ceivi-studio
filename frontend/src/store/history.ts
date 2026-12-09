/**
 * Pure undo/redo history with transactions, named step metadata, and arbitrary step jumping.
 * Backward-compatible with `past / present / future / txBase` consumers.
 */

export interface HistoryMeta {
  id: string;
  label: string;
  at: number;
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

function makeMeta(label: string): HistoryMeta {
  return {
    id: `h_${++metaSeq}_${Date.now().toString(36)}`,
    label,
    at: Date.now(),
  };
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
  };
}

/** Replace present. With `record` (and no open tx) the previous present becomes undoable. */
export function setPresent<T>(
  h: History<T>,
  next: T,
  record: boolean,
  limit = MAX_HISTORY,
  label?: string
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
    };
  }
  const nextPast = [...h.past, h.present].slice(-limit);
  const nextPastMeta = [...pastMeta, presentMeta].slice(-limit);
  return {
    past: nextPast,
    present: next,
    future: [],
    txBase: null,
    pastMeta: nextPastMeta,
    presentMeta: makeMeta(label || `编辑 #${nextPast.length}`),
    futureMeta: [],
    txBaseMeta: null,
    txLabel: null,
  };
}

export function beginTransaction<T>(h: History<T>, label?: string): History<T> {
  if (h.txBase !== null) return h;
  return {
    ...h,
    txBase: h.present,
    txBaseMeta: ensurePresentMeta(h),
    txLabel: label ?? null,
  };
}

export function commitTransaction<T>(
  h: History<T>,
  limit = MAX_HISTORY,
  label?: string
): History<T> {
  if (h.txBase === null) return h;
  const pastMeta = ensurePastMeta(h);
  const baseMeta = h.txBaseMeta ?? ensurePresentMeta(h);
  if (h.txBase === h.present) {
    return {
      ...h,
      txBase: null,
      txBaseMeta: null,
      txLabel: null,
      pastMeta,
      presentMeta: baseMeta,
      futureMeta: ensureFutureMeta(h),
    };
  }
  const nextPast = [...h.past, h.txBase].slice(-limit);
  const nextPastMeta = [...pastMeta, baseMeta].slice(-limit);
  const finalLabel = label || h.txLabel || `调整 #${nextPast.length}`;
  return {
    past: nextPast,
    present: h.present,
    future: [],
    txBase: null,
    pastMeta: nextPastMeta,
    presentMeta: makeMeta(finalLabel),
    futureMeta: [],
    txBaseMeta: null,
    txLabel: null,
  };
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

export const canUndo = <T>(h: History<T>) => h.past.length > 0 || (h.txBase !== null && h.txBase !== h.present);
export const canRedo = <T>(h: History<T>) => h.future.length > 0;
