/**
 * Pure undo/redo history with transactions (one slider drag = one undo step).
 */

export interface History<T> {
  past: T[];
  present: T;
  future: T[];
  /** Snapshot taken at `begin`; non-null while a transaction is open. */
  txBase: T | null;
}

export const MAX_HISTORY = 50;

export function createHistory<T>(present: T): History<T> {
  return { past: [], present, future: [], txBase: null };
}

/** Replace present. With `record` (and no open tx) the previous present becomes undoable. */
export function setPresent<T>(h: History<T>, next: T, record: boolean, limit = MAX_HISTORY): History<T> {
  if (next === h.present) return h;
  if (h.txBase !== null || !record) {
    return { ...h, present: next };
  }
  return {
    past: [...h.past, h.present].slice(-limit),
    present: next,
    future: [],
    txBase: null,
  };
}

export function beginTransaction<T>(h: History<T>): History<T> {
  if (h.txBase !== null) return h;
  return { ...h, txBase: h.present };
}

export function commitTransaction<T>(h: History<T>, limit = MAX_HISTORY): History<T> {
  if (h.txBase === null) return h;
  if (h.txBase === h.present) return { ...h, txBase: null };
  return {
    past: [...h.past, h.txBase].slice(-limit),
    present: h.present,
    future: [],
    txBase: null,
  };
}

export function undo<T>(h: History<T>): History<T> {
  const committed = commitTransaction(h);
  if (committed.past.length === 0) return committed;
  const prev = committed.past[committed.past.length - 1];
  return {
    past: committed.past.slice(0, -1),
    present: prev,
    future: [committed.present, ...committed.future],
    txBase: null,
  };
}

export function redo<T>(h: History<T>): History<T> {
  const committed = commitTransaction(h);
  if (committed.future.length === 0) return committed;
  const [next, ...rest] = committed.future;
  return {
    past: [...committed.past, committed.present],
    present: next,
    future: rest,
    txBase: null,
  };
}

export const canUndo = <T>(h: History<T>) => h.past.length > 0 || (h.txBase !== null && h.txBase !== h.present);
export const canRedo = <T>(h: History<T>) => h.future.length > 0;
