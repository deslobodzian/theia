import {useEffect, useRef, useState} from 'react';
import type {TagDetection} from '../types';

// Hold recently dropped AprilTag rows briefly so near-threshold flicker stays readable/clickable.
export const TAG_ROW_HOLD_MS = 600;
// Instant-on, brief hold-off for transient alerts so boundary oscillation does not strobe overlays.
export const ALERT_HOLD_MS = 600;
// Hold calibration board-detected indicator across brief motion-blur losses (< 500 ms) so UI never flashes.
export const BOARD_DETECTION_LOSS_HOLD_MS = 500;
// Brief confirm debounce (150 ms) when acquiring a board from sustained searching to filter 1-frame noise spikes.
export const BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS = 150;

export interface BoardDetectionHysteresisState {
  initialized: boolean;
  displayedDetected: boolean;
  pendingState: boolean | null;
  pendingSinceMs: number;
}

export interface HeldTagEntry {
  tag: TagDetection;
  lastSeenMs: number;
}

export interface StabilizedTagRow {
  key: string;
  tag: TagDetection;
  /** True while holding a briefly dropped tag within TAG_ROW_HOLD_MS. */
  isHeld: boolean;
}

export interface KeyedAlertItem {
  id: string;
}

export interface HeldAlertEntry<T extends KeyedAlertItem> {
  item: T;
  lastSeenMs: number;
  order: number;
}

function nowMonotonicMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function compareTagsDeterministically(a: TagDetection, b: TagDetection): number {
  if (a.tag_id !== b.tag_id) return a.tag_id - b.tag_id;
  const aRange = Number.isFinite(a.range_m) ? a.range_m : Number.POSITIVE_INFINITY;
  const bRange = Number.isFinite(b.range_m) ? b.range_m : Number.POSITIVE_INFINITY;
  if (aRange !== bRange) return aRange - bRange;
  const aMargin = Number.isFinite(a.decision_margin) ? a.decision_margin : -Infinity;
  const bMargin = Number.isFinite(b.decision_margin) ? b.decision_margin : -Infinity;
  return bMargin - aMargin;
}

/**
 * Sorts live detections deterministically by tag_id ascending and retains recently
 * seen tags for `holdMs` (marked `isHeld: true`) so 1–2 frame dropouts do not
 * strobe rows out from under the operator's eyes or cursor.
 */
export function mergeAndSortLiveTags(
  liveTags: readonly TagDetection[],
  heldById: Map<number, HeldTagEntry>,
  nowMs: number,
  holdMs = TAG_ROW_HOLD_MS,
): {rows: StabilizedTagRow[]; nextExpiryMs: number | null} {
  const sortedLive = [...liveTags].sort(compareTagsDeterministically);
  const liveIds = new Set<number>();
  const occurrenceById = new Map<number, number>();
  const rows: StabilizedTagRow[] = [];

  for (const tag of sortedLive) {
    const occ = occurrenceById.get(tag.tag_id) ?? 0;
    occurrenceById.set(tag.tag_id, occ + 1);
    if (!liveIds.has(tag.tag_id)) {
      liveIds.add(tag.tag_id);
      heldById.set(tag.tag_id, {tag, lastSeenMs: nowMs});
    }
    rows.push({
      key: `${tag.tag_id}-${occ}`,
      tag,
      isHeld: false,
    });
  }

  let nextExpiryMs: number | null = null;
  for (const [tagId, entry] of heldById.entries()) {
    if (liveIds.has(tagId)) continue;
    const elapsedMs = nowMs - entry.lastSeenMs;
    if (elapsedMs < holdMs) {
      rows.push({
        key: `${tagId}-0`,
        tag: entry.tag,
        isHeld: true,
      });
      const remainingMs = Math.max(1, Math.ceil(holdMs - elapsedMs));
      nextExpiryMs =
        nextExpiryMs === null ? remainingMs : Math.min(nextExpiryMs, remainingMs);
    } else {
      heldById.delete(tagId);
    }
  }

  rows.sort((a, b) => {
    const cmp = compareTagsDeterministically(a.tag, b.tag);
    if (cmp !== 0) return cmp;
    if (a.isHeld !== b.isHeld) return a.isHeld ? 1 : -1;
    return a.key.localeCompare(b.key);
  });

  return {rows, nextExpiryMs};
}

/**
 * Instant-on (0 ms delay) and brief hold-off (`holdMs`) for transient alerts.
 * Keeps safety faults immediate while preserving row order across brief drops
 * so threshold-boundary oscillation never strobes or swaps alert banners.
 */
export function stabilizeAlerts<T extends KeyedAlertItem>(
  liveAlerts: readonly T[],
  heldById: Map<string, HeldAlertEntry<T>>,
  nowMs: number,
  holdMs = ALERT_HOLD_MS,
): {items: T[]; nextExpiryMs: number | null} {
  const liveById = new Map<string, T>();
  for (const item of liveAlerts) {
    liveById.set(item.id, item);
  }

  // 1. Keep previously tracked alerts in their existing display order if still live or within holdMs.
  const previousOrdered = [...heldById.entries()].sort(
    (a, b) => a[1].order - b[1].order,
  );
  const orderedIds: string[] = [];
  let nextExpiryMs: number | null = null;

  for (const [id, entry] of previousOrdered) {
    const liveItem = liveById.get(id);
    if (liveItem) {
      entry.item = liveItem;
      entry.lastSeenMs = nowMs;
      orderedIds.push(id);
      continue;
    }
    const elapsedMs = nowMs - entry.lastSeenMs;
    if (elapsedMs < holdMs) {
      orderedIds.push(id);
      const remainingMs = Math.max(1, Math.ceil(holdMs - elapsedMs));
      nextExpiryMs =
        nextExpiryMs === null ? remainingMs : Math.min(nextExpiryMs, remainingMs);
    } else {
      heldById.delete(id);
    }
  }

  // 2. Insert brand-new live alerts in their live priority position relative to existing live peers.
  for (let i = 0; i < liveAlerts.length; i++) {
    const item = liveAlerts[i];
    if (heldById.has(item.id)) continue;
    heldById.set(item.id, {item, lastSeenMs: nowMs, order: orderedIds.length});

    let insertAt = orderedIds.length;
    for (let j = i + 1; j < liveAlerts.length; j++) {
      const nextPeerIdx = orderedIds.indexOf(liveAlerts[j].id);
      if (nextPeerIdx !== -1) {
        insertAt = nextPeerIdx;
        break;
      }
    }
    orderedIds.splice(insertAt, 0, item.id);
  }

  const items: T[] = [];
  orderedIds.forEach((id, idx) => {
    const entry = heldById.get(id);
    if (!entry) return;
    entry.order = idx;
    items.push(entry.item);
  });

  return {items, nextExpiryMs};
}

export function useStabilizedTags(
  liveTags: readonly TagDetection[],
  resetKey: string,
  holdMs = TAG_ROW_HOLD_MS,
): StabilizedTagRow[] {
  const heldRef = useRef<Map<number, HeldTagEntry>>(new Map());
  const prevResetKeyRef = useRef(resetKey);
  const [, setExpiryTick] = useState(0);

  if (prevResetKeyRef.current !== resetKey) {
    prevResetKeyRef.current = resetKey;
    heldRef.current.clear();
  }

  const {rows, nextExpiryMs} = mergeAndSortLiveTags(
    liveTags,
    heldRef.current,
    nowMonotonicMs(),
    holdMs,
  );

  useEffect(() => {
    if (nextExpiryMs === null) return;
    const timerId = window.setTimeout(() => {
      setExpiryTick((n) => n + 1);
    }, nextExpiryMs);
    return () => window.clearTimeout(timerId);
  }, [nextExpiryMs, rows.length, resetKey]);

  return rows;
}

export function createBoardDetectionHysteresisState(): BoardDetectionHysteresisState {
  return {
    initialized: false,
    displayedDetected: false,
    pendingState: null,
    pendingSinceMs: 0,
  };
}

/**
 * Asymmetric hysteresis for visual calibration board detection feedback:
 * - Initializes immediately to raw detection state on mount or after camera/session reset.
 * - Holds "detected" across brief losses (< lossHoldMs) so 1–3 frame blur never flashes warnings.
 * - Debounces brief 1-frame spikes (< acquireDebounceMs) when transitioning from searching -> detected.
 * Capture eligibility MUST still read raw live_board_detected directly (never this visual state).
 */
export function stabilizeBoardDetection(
  liveDetected: boolean,
  state: BoardDetectionHysteresisState,
  nowMs: number,
  lossHoldMs = BOARD_DETECTION_LOSS_HOLD_MS,
  acquireDebounceMs = BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS,
): {displayedDetected: boolean; nextUpdateMs: number | null} {
  if (!state.initialized) {
    state.initialized = true;
    state.displayedDetected = liveDetected;
    state.pendingState = null;
    state.pendingSinceMs = 0;
    return {displayedDetected: liveDetected, nextUpdateMs: null};
  }

  if (liveDetected === state.displayedDetected) {
    state.pendingState = null;
    state.pendingSinceMs = 0;
    return {displayedDetected: state.displayedDetected, nextUpdateMs: null};
  }

  const requiredDelayMs = liveDetected ? acquireDebounceMs : lossHoldMs;
  if (requiredDelayMs <= 0) {
    state.displayedDetected = liveDetected;
    state.pendingState = null;
    state.pendingSinceMs = 0;
    return {displayedDetected: state.displayedDetected, nextUpdateMs: null};
  }

  if (state.pendingState !== liveDetected) {
    state.pendingState = liveDetected;
    state.pendingSinceMs = nowMs;
    return {
      displayedDetected: state.displayedDetected,
      nextUpdateMs: requiredDelayMs,
    };
  }

  const elapsedMs = nowMs - state.pendingSinceMs;
  if (elapsedMs >= requiredDelayMs) {
    state.displayedDetected = liveDetected;
    state.pendingState = null;
    state.pendingSinceMs = 0;
    return {displayedDetected: state.displayedDetected, nextUpdateMs: null};
  }

  return {
    displayedDetected: state.displayedDetected,
    nextUpdateMs: Math.max(1, Math.ceil(requiredDelayMs - elapsedMs)),
  };
}

export function useStabilizedBoardDetection(
  liveDetected: boolean,
  resetKey: string,
  lossHoldMs = BOARD_DETECTION_LOSS_HOLD_MS,
  acquireDebounceMs = BOARD_DETECTION_ACQUIRE_DEBOUNCE_MS,
): boolean {
  const stateRef = useRef<BoardDetectionHysteresisState>(
    createBoardDetectionHysteresisState(),
  );
  const prevResetKeyRef = useRef(resetKey);
  const [, setTick] = useState(0);

  if (prevResetKeyRef.current !== resetKey) {
    prevResetKeyRef.current = resetKey;
    stateRef.current = createBoardDetectionHysteresisState();
  }

  const {displayedDetected, nextUpdateMs} = stabilizeBoardDetection(
    liveDetected,
    stateRef.current,
    nowMonotonicMs(),
    lossHoldMs,
    acquireDebounceMs,
  );

  useEffect(() => {
    if (nextUpdateMs === null) return;
    const timerId = window.setTimeout(() => {
      setTick((n) => n + 1);
    }, nextUpdateMs);
    return () => window.clearTimeout(timerId);
  }, [nextUpdateMs, liveDetected, resetKey]);

  return displayedDetected;
}

export function useStabilizedAlerts<T extends KeyedAlertItem>(
  liveAlerts: readonly T[],
  resetKey: string,
  holdMs = ALERT_HOLD_MS,
): T[] {
  const heldRef = useRef<Map<string, HeldAlertEntry<T>>>(new Map());
  const prevResetKeyRef = useRef(resetKey);
  const [, setExpiryTick] = useState(0);

  if (prevResetKeyRef.current !== resetKey) {
    prevResetKeyRef.current = resetKey;
    heldRef.current.clear();
  }

  const {items, nextExpiryMs} = stabilizeAlerts(
    liveAlerts,
    heldRef.current,
    nowMonotonicMs(),
    holdMs,
  );

  useEffect(() => {
    if (nextExpiryMs === null) return;
    const timerId = window.setTimeout(() => {
      setExpiryTick((n) => n + 1);
    }, nextExpiryMs);
    return () => window.clearTimeout(timerId);
  }, [nextExpiryMs, items.length, resetKey]);

  return items;
}
