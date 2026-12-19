import {
  BYTES_PER_GIB,
  BYTES_PER_KIB,
  BYTES_PER_MIB,
  MATCH_REC_DEFAULT_TARGET_FPS,
  MATCH_REC_MAX_BITRATE_KBPS,
  MATCH_REC_MAX_DIMENSION_PX,
  MATCH_REC_MAX_DISK_BYTES,
  MATCH_REC_MAX_DISK_GIB,
  MATCH_REC_MAX_FRAGMENT_INTERVAL_S,
  MATCH_REC_MAX_MAX_DURATION_S,
  MATCH_REC_MAX_STOP_GRACE_S,
  MATCH_REC_MAX_TARGET_FPS,
  MATCH_REC_MIN_BITRATE_KBPS,
  MATCH_REC_MIN_DIMENSION_PX,
  MATCH_REC_MIN_DISK_BYTES,
  MATCH_REC_MIN_DISK_GIB,
  MATCH_REC_MIN_FRAGMENT_INTERVAL_S,
  MATCH_REC_MIN_MAX_DURATION_S,
  MATCH_REC_MIN_STOP_GRACE_S,
  MATCH_REC_MIN_TARGET_FPS,
  type FmsState,
  type MatchOverlayFrame,
  type MatchRecordingConfig,
  type MatchRecordingStatus,
  type MatchRecordingTriggerMode,
  type MatchStatus,
  type MatchTelemetrySample,
} from '../types';

export const PLAYBACK_SPEEDS = [0.25, 0.5, 1, 2] as const;
export type PlaybackSpeed = (typeof PLAYBACK_SPEEDS)[number];

/** Maximum allowed secondary camera drift before re-syncing to master playhead (80 ms). */
export const VIDEO_SYNC_DRIFT_THRESHOLD_S = 0.08;
/** Maximum allowed PTS gap between video playhead and nearest overlay frame before clearing (250 ms). */
export const DEFAULT_OVERLAY_SYNC_TOLERANCE_S = 0.25;
/** Coarse skip interval for -5s / +5s transport buttons (5 s). */
export const TIMELINE_SKIP_SECONDS = 5;
/** Minimum gap between rendered scrubber markers of the same event type (0.5 s). */
export const EVENT_MARKER_DEDUP_WINDOW_S = 0.5;
/** Floating-point epsilon for stepping past the current event timestamp when jumping. */
const NEXT_EVENT_EPSILON_S = 0.05;
const SECONDS_PER_MINUTE = 60;
const PERCENT_SCALE = 100;
export const MATCH_DISK_WARN_PCT = 75;
export const MATCH_DISK_FAULT_PCT = 90;

export const MATCH_TRIGGER_MODE_OPTIONS: readonly {
  value: MatchRecordingTriggerMode;
  label: string;
}[] = [
  {value: 'fms_match', label: 'FMS Match (Auto on FMS Enabled)'},
  {value: 'fms_attached', label: 'FMS Attached (Record Entire Match Window)'},
  {value: 'any_enabled', label: 'Any Enabled (Practice / Shop Testing)'},
  {value: 'off', label: 'Manual Only (Off)'},
] as const;

export type MatchEventKind =
  | 'high_ambiguity'
  | 'single_tag_rejected'
  | 'disagreement'
  | 'pose_lost'
  | 'camera_quarantined';

export interface MatchEventDescriptor {
  kind: MatchEventKind;
  label: string;
  shortLabel: string;
  severity: 'warn' | 'fault';
}

export const MATCH_EVENT_DESCRIPTORS: readonly MatchEventDescriptor[] = [
  {
    kind: 'high_ambiguity',
    label: 'High Ambiguity',
    shortLabel: 'Amb',
    severity: 'warn',
  },
  {
    kind: 'single_tag_rejected',
    label: 'Single-Tag Rejected',
    shortLabel: '1-Tag Rej',
    severity: 'warn',
  },
  {
    kind: 'disagreement',
    label: 'Pose Disagreement',
    shortLabel: 'Disagree',
    severity: 'fault',
  },
  {
    kind: 'pose_lost',
    label: 'Pose Lost',
    shortLabel: 'Pose Lost',
    severity: 'fault',
  },
  {
    kind: 'camera_quarantined',
    label: 'Camera Quarantined',
    shortLabel: 'Quarantined',
    severity: 'fault',
  },
] as const;

export type TimelinePhaseKind = 'auto' | 'teleop' | 'disabled';

export interface TimelinePhaseSegment {
  phase: TimelinePhaseKind;
  startS: number;
  endS: number;
  startPct: number;
  widthPct: number;
}

export interface TimelineEventMarker {
  tS: number;
  pct: number;
  event: string;
  label: string;
  severity: 'warn' | 'fault';
}

export interface MatchTelemetryCacheEntry {
  samples: MatchTelemetrySample[];
  status: MatchStatus;
  fetchedForManifestCount: number;
}

export interface MatchOverlayCacheEntry {
  cameras: Record<string, MatchOverlayFrame[]>;
  status: MatchStatus;
  fetchedForManifestCount: number;
  cachedFrameCount: number;
}

export interface ContainedVideoRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Computes the exact `object-fit: contain` letterbox/pillarbox rectangle mapping
 * intrinsic video dimensions (`videoW × videoH`) inside a CSS stage (`stageW × stageH`).
 */
export function computeContainedVideoRect(
  stageW: number,
  stageH: number,
  videoW: number,
  videoH: number,
): ContainedVideoRect {
  if (!Number.isFinite(stageW) || !Number.isFinite(stageH) || stageW <= 0 || stageH <= 0) {
    return {x: 0, y: 0, w: 0, h: 0};
  }
  if (!Number.isFinite(videoW) || !Number.isFinite(videoH) || videoW <= 0 || videoH <= 0) {
    return {x: 0, y: 0, w: stageW, h: stageH};
  }
  const scale = Math.min(stageW / videoW, stageH / videoH);
  const w = videoW * scale;
  const h = videoH * scale;
  return {
    x: (stageW - w) * 0.5,
    y: (stageH - h) * 0.5,
    w,
    h,
  };
}

/**
 * O(log N) binary search returning the nearest overlay frame to `timeS` within
 * `maxLeadLagS` (default 250 ms), or `null` when no frame exists within tolerance
 * so stale quads never stick across missing-frame gaps.
 */
export function findOverlayFrameAtTime(
  frames: readonly MatchOverlayFrame[],
  timeS: number,
  maxLeadLagS = DEFAULT_OVERLAY_SYNC_TOLERANCE_S,
): MatchOverlayFrame | null {
  if (frames.length === 0 || !Number.isFinite(timeS)) return null;
  const tol = Number.isFinite(maxLeadLagS) && maxLeadLagS >= 0 ? maxLeadLagS : 0;

  if (timeS <= frames[0].t_s) {
    return Math.abs(frames[0].t_s - timeS) <= tol ? frames[0] : null;
  }
  const lastIdx = frames.length - 1;
  if (timeS >= frames[lastIdx].t_s) {
    return Math.abs(frames[lastIdx].t_s - timeS) <= tol ? frames[lastIdx] : null;
  }

  let lo = 0;
  let hi = lastIdx;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (frames[mid].t_s <= timeS) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const before = frames[lo];
  const after = frames[lo + 1];
  const dBefore = Math.abs(timeS - before.t_s);
  const dAfter = after ? Math.abs(after.t_s - timeS) : Number.POSITIVE_INFINITY;
  const best = dAfter < dBefore ? after : before;
  const bestDist = Math.min(dBefore, dAfter);
  return bestDist <= tol ? best : null;
}

/**
 * Returns true when the selected match needs an overlays fetch — mirroring
 * `shouldFetchMatchTelemetry` so `'recording'` -> `'complete'`/`'recovered'`
 * transitions and growing overlay counts cleanly refresh without looping.
 */
export function shouldFetchMatchOverlays(
  match:
    | {
        match_id: string;
        status: MatchStatus;
        has_overlays?: boolean;
        overlay_frames?: number;
      }
    | null
    | undefined,
  cacheEntry: MatchOverlayCacheEntry | undefined,
): boolean {
  if (!match) return false;
  const hasOverlays = match.has_overlays;
  const manifestCount = Math.max(0, Math.trunc(match.overlay_frames ?? 0));
  if (hasOverlays === false && match.status !== 'recording') {
    return false;
  }
  if (!cacheEntry) {
    return hasOverlays !== false;
  }
  if (cacheEntry.status === 'recording' && match.status !== 'recording') {
    return hasOverlays !== false;
  }
  if (
    manifestCount > cacheEntry.cachedFrameCount &&
    manifestCount > cacheEntry.fetchedForManifestCount
  ) {
    return true;
  }
  return false;
}

/**
 * Returns true when the selected match needs a telemetry fetch — either because
 * it has not been fetched yet, it transitioned out of `'recording'` into a
 * finalized (`'complete'`/`'recovered'`) state, or the manifest now reports
 * strictly more samples than our last fetch observed (preventing infinite loops
 * when a power-cut recovered file has a truncated final JSONL line).
 */
export function shouldFetchMatchTelemetry(
  match:
    | {
        match_id: string;
        status: MatchStatus;
        has_telemetry: boolean;
        telemetry_samples: number;
      }
    | null
    | undefined,
  cacheEntry: MatchTelemetryCacheEntry | undefined,
): boolean {
  if (!match || !match.has_telemetry) return false;
  if (!cacheEntry) return true;
  if (cacheEntry.status === 'recording' && match.status !== 'recording') {
    return true;
  }
  if (
    match.telemetry_samples > cacheEntry.samples.length &&
    match.telemetry_samples > cacheEntry.fetchedForManifestCount
  ) {
    return true;
  }
  return false;
}

/**
 * Status-aware React key for `<video>` elements so finalizing an active match
 * (`'recording'` -> `'complete'`/`'recovered'`) cleanly remounts `<video>` and
 * reloads complete fMP4 metadata and seekable duration.
 */
export function buildMatchVideoElementKey(
  matchId: string,
  status: MatchStatus,
  cameraKey: string,
): string {
  return `${matchId}:${status}:${cameraKey}`;
}

/**
 * O(log N) binary search locating the telemetry sample active at `timeS`
 * (the last sample with `t_s <= timeS`, or the first sample if `timeS` precedes it).
 */
export function findTelemetrySampleAtTime(
  samples: readonly MatchTelemetrySample[],
  timeS: number,
): MatchTelemetrySample | null {
  if (samples.length === 0) return null;
  if (!Number.isFinite(timeS) || timeS <= samples[0].t_s) {
    return samples[0];
  }
  const lastIdx = samples.length - 1;
  if (timeS >= samples[lastIdx].t_s) {
    return samples[lastIdx];
  }
  let lo = 0;
  let hi = lastIdx;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (samples[mid].t_s <= timeS) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return samples[lo];
}

function classifySamplePhase(sample: MatchTelemetrySample): TimelinePhaseKind {
  if (!sample.fms.enabled) return 'disabled';
  return sample.fms.autonomous ? 'auto' : 'teleop';
}

/**
 * Coalesces contiguous FMS phase spans (`auto`, `teleop`, `disabled`) across
 * the telemetry timeline for scrubber background rendering.
 */
export function extractPhaseSegments(
  samples: readonly MatchTelemetrySample[],
  durationS: number,
): TimelinePhaseSegment[] {
  if (samples.length === 0) return [];
  const totalS = Math.max(
    Number.isFinite(durationS) ? durationS : 0,
    samples[samples.length - 1].t_s,
  );
  if (totalS <= 0) return [];

  const segments: TimelinePhaseSegment[] = [];
  let curPhase = classifySamplePhase(samples[0]);
  let curStartS = samples[0].t_s;

  for (let i = 1; i < samples.length; i++) {
    const nextPhase = classifySamplePhase(samples[i]);
    if (nextPhase !== curPhase) {
      const endS = samples[i].t_s;
      const startPct = Math.max(0, Math.min(PERCENT_SCALE, (curStartS / totalS) * PERCENT_SCALE));
      const endPct = Math.max(startPct, Math.min(PERCENT_SCALE, (endS / totalS) * PERCENT_SCALE));
      segments.push({
        phase: curPhase,
        startS: curStartS,
        endS,
        startPct,
        widthPct: Math.max(0, endPct - startPct),
      });
      curPhase = nextPhase;
      curStartS = endS;
    }
  }
  const finalStartPct = Math.max(
    0,
    Math.min(PERCENT_SCALE, (curStartS / totalS) * PERCENT_SCALE),
  );
  segments.push({
    phase: curPhase,
    startS: curStartS,
    endS: totalS,
    startPct: finalStartPct,
    widthPct: Math.max(0, PERCENT_SCALE - finalStartPct),
  });
  return segments;
}

const EVENT_DESC_MAP = new Map<string, MatchEventDescriptor>(
  MATCH_EVENT_DESCRIPTORS.map((d) => [d.kind, d]),
);

/**
 * Extracts deduplicated clickable event markers positioned along the scrubber.
 */
export function extractEventMarkers(
  samples: readonly MatchTelemetrySample[],
  durationS: number,
): TimelineEventMarker[] {
  if (samples.length === 0) return [];
  const totalS = Math.max(
    Number.isFinite(durationS) ? durationS : 0,
    samples[samples.length - 1].t_s,
  );
  if (totalS <= 0) return [];

  const lastTimeByEvent = new Map<string, number>();
  const markers: TimelineEventMarker[] = [];

  for (const sample of samples) {
    if (!sample.events || sample.events.length === 0) continue;
    for (const ev of sample.events) {
      const prevT = lastTimeByEvent.get(ev);
      if (prevT !== undefined && sample.t_s - prevT < EVENT_MARKER_DEDUP_WINDOW_S) {
        continue;
      }
      lastTimeByEvent.set(ev, sample.t_s);
      const desc = EVENT_DESC_MAP.get(ev);
      markers.push({
        tS: sample.t_s,
        pct: Math.max(0, Math.min(PERCENT_SCALE, (sample.t_s / totalS) * PERCENT_SCALE)),
        event: ev,
        label: desc ? desc.label : ev,
        severity: desc ? desc.severity : 'warn',
      });
    }
  }
  return markers;
}

/**
 * Finds the next telemetry timestamp strictly after `currentTimeS` containing
 * `eventType` (or any event when omitted), wrapping to the first matching event.
 */
export function findNextEventTime(
  samples: readonly MatchTelemetrySample[],
  currentTimeS: number,
  eventType?: string,
): number | null {
  let firstMatch: number | null = null;
  const threshold = Number.isFinite(currentTimeS)
    ? currentTimeS + NEXT_EVENT_EPSILON_S
    : 0;
  for (const s of samples) {
    if (!s.events || s.events.length === 0) continue;
    const matches = eventType ? s.events.includes(eventType) : true;
    if (!matches) continue;
    if (firstMatch === null) {
      firstMatch = s.t_s;
    }
    if (s.t_s > threshold) {
      return s.t_s;
    }
  }
  return firstMatch;
}

export function computeFrameStepSeconds(fps: number): number {
  const safeFps =
    Number.isFinite(fps) && fps >= MATCH_REC_MIN_TARGET_FPS && fps <= MATCH_REC_MAX_TARGET_FPS
      ? fps
      : MATCH_REC_DEFAULT_TARGET_FPS;
  return 1 / safeFps;
}

export function formatMatchClock(seconds: number, showTenths = false): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return showTenths ? '0:00.0' : '0:00';
  }
  const mins = Math.floor(seconds / SECONDS_PER_MINUTE);
  const rem = seconds - mins * SECONDS_PER_MINUTE;
  if (showTenths) {
    const whole = Math.floor(rem);
    const tenths = Math.min(9, Math.floor((rem - whole) * 10));
    return `${mins}:${String(whole).padStart(2, '0')}.${tenths}`;
  }
  const whole = Math.floor(rem);
  return `${mins}:${String(whole).padStart(2, '0')}`;
}

export function formatMatchBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB';
  if (bytes >= BYTES_PER_GIB) {
    return `${(bytes / BYTES_PER_GIB).toFixed(2)} GB`;
  }
  if (bytes >= BYTES_PER_MIB) {
    return `${(bytes / BYTES_PER_MIB).toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / BYTES_PER_KIB))} KB`;
}

export function formatMatchStartedUtc(startedUtc: string): string {
  if (!startedUtc) return '—';
  const trimmed = startedUtc.trim();
  const m = trimmed.match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})/);
  if (m) {
    return `${m[1]} ${m[2]} UTC`;
  }
  return trimmed;
}

export function formatMatchStatusBadge(status: MatchStatus): {
  label: string;
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
} {
  switch (status) {
    case 'recording':
      return {label: 'RECORDING', severity: 'fault'};
    case 'recovered':
      return {label: 'RECOVERED', severity: 'warn'};
    case 'complete':
    default:
      return {label: 'COMPLETE', severity: 'ok'};
  }
}

export function formatMatchTriggerStatus(status: MatchRecordingStatus): {
  label: string;
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
  detail: string;
} {
  if (status.active) {
    const graceNote =
      status.grace_remaining_s > 0
        ? ` · Grace ${status.grace_remaining_s.toFixed(0)}s`
        : '';
    return {
      label: 'RECORDING',
      severity: 'fault',
      detail: `${status.active_match_label || status.active_match_id || 'Active match'}${graceNote}`,
    };
  }
  if (!status.supported) {
    return {
      label: 'PORTABLE',
      severity: 'warn',
      detail: `Non-H.264 backend (${status.encoder_backend || 'portable_raw'})`,
    };
  }
  if (status.config.trigger_mode === 'off') {
    return {
      label: 'MANUAL ONLY',
      severity: 'neutral',
      detail: 'Auto-trigger disabled',
    };
  }
  const modeNote =
    status.config.trigger_mode === 'fms_match'
      ? 'Armed for FMS Match Enabled'
      : status.config.trigger_mode === 'fms_attached'
        ? 'Armed for FMS Attached'
        : 'Armed for Any Enabled';
  return {
    label: 'ARMED',
    severity: 'ok',
    detail: modeNote,
  };
}

export function formatFmsBadge(fms: FmsState): {
  label: string;
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
  detail: string;
} {
  if (!fms.connected) {
    return {
      label: 'FMS OFFLINE',
      severity: 'neutral',
      detail: 'No NT4 /FMSInfo link',
    };
  }
  if (fms.e_stopped) {
    return {
      label: 'FMS E-STOP',
      severity: 'fault',
      detail: fms.match_label || fms.event_name || 'Emergency stopped',
    };
  }
  if (fms.fms_attached && fms.enabled) {
    const phase = fms.autonomous ? 'AUTO' : fms.test_mode ? 'TEST' : 'TELEOP';
    return {
      label: `FMS · ${phase}`,
      severity: 'ok',
      detail: fms.match_label || fms.event_name || 'FMS Enabled',
    };
  }
  if (fms.fms_attached) {
    return {
      label: 'FMS ATTACHED',
      severity: 'warn',
      detail: fms.match_label || fms.event_name || 'Pre-match / Disabled',
    };
  }
  if (fms.enabled) {
    const phase = fms.autonomous ? 'AUTO' : fms.test_mode ? 'TEST' : 'TELEOP';
    return {
      label: `DS · ${phase}`,
      severity: 'ok',
      detail: fms.match_label || 'Driver Station Enabled',
    };
  }
  if (fms.ds_attached) {
    return {
      label: 'DS ATTACHED',
      severity: 'neutral',
      detail: 'Disabled (Practice / Pit)',
    };
  }
  return {
    label: 'FMS IDLE',
    severity: 'neutral',
    detail: fms.event_name || 'Waiting for DS / FMS',
  };
}

export function validateMatchRecordingConfigDraft(
  draft: MatchRecordingConfig,
): {valid: boolean; error: string | null} {
  if (
    draft.trigger_mode !== 'off' &&
    draft.trigger_mode !== 'fms_match' &&
    draft.trigger_mode !== 'fms_attached' &&
    draft.trigger_mode !== 'any_enabled'
  ) {
    return {valid: false, error: 'Unsupported match recording trigger mode.'};
  }
  if (
    !Number.isFinite(draft.target_fps) ||
    draft.target_fps < MATCH_REC_MIN_TARGET_FPS ||
    draft.target_fps > MATCH_REC_MAX_TARGET_FPS
  ) {
    return {
      valid: false,
      error: `Target FPS must be within ${MATCH_REC_MIN_TARGET_FPS}–${MATCH_REC_MAX_TARGET_FPS} fps.`,
    };
  }
  if (
    !Number.isFinite(draft.bitrate_kbps) ||
    draft.bitrate_kbps < MATCH_REC_MIN_BITRATE_KBPS ||
    draft.bitrate_kbps > MATCH_REC_MAX_BITRATE_KBPS
  ) {
    return {
      valid: false,
      error: `Bitrate must be within ${MATCH_REC_MIN_BITRATE_KBPS}–${MATCH_REC_MAX_BITRATE_KBPS} kbps.`,
    };
  }
  if (
    !Number.isFinite(draft.max_dimension_px) ||
    !Number.isInteger(draft.max_dimension_px) ||
    draft.max_dimension_px < MATCH_REC_MIN_DIMENSION_PX ||
    draft.max_dimension_px > MATCH_REC_MAX_DIMENSION_PX
  ) {
    return {
      valid: false,
      error: `Max dimension must be an integer in ${MATCH_REC_MIN_DIMENSION_PX}–${MATCH_REC_MAX_DIMENSION_PX} px.`,
    };
  }
  if (
    !Number.isFinite(draft.stop_grace_s) ||
    draft.stop_grace_s < MATCH_REC_MIN_STOP_GRACE_S ||
    draft.stop_grace_s > MATCH_REC_MAX_STOP_GRACE_S
  ) {
    return {
      valid: false,
      error: `Stop grace must be within ${MATCH_REC_MIN_STOP_GRACE_S}–${MATCH_REC_MAX_STOP_GRACE_S} s.`,
    };
  }
  if (
    !Number.isFinite(draft.max_duration_s) ||
    draft.max_duration_s < MATCH_REC_MIN_MAX_DURATION_S ||
    draft.max_duration_s > MATCH_REC_MAX_MAX_DURATION_S
  ) {
    return {
      valid: false,
      error: `Max duration must be within ${MATCH_REC_MIN_MAX_DURATION_S}–${MATCH_REC_MAX_MAX_DURATION_S} s.`,
    };
  }
  if (
    !Number.isFinite(draft.fragment_interval_s) ||
    draft.fragment_interval_s < MATCH_REC_MIN_FRAGMENT_INTERVAL_S ||
    draft.fragment_interval_s > MATCH_REC_MAX_FRAGMENT_INTERVAL_S
  ) {
    return {
      valid: false,
      error: `Fragment interval must be within ${MATCH_REC_MIN_FRAGMENT_INTERVAL_S}–${MATCH_REC_MAX_FRAGMENT_INTERVAL_S} s.`,
    };
  }
  if (
    !Number.isFinite(draft.max_disk_bytes) ||
    draft.max_disk_bytes < MATCH_REC_MIN_DISK_BYTES ||
    draft.max_disk_bytes > MATCH_REC_MAX_DISK_BYTES
  ) {
    return {
      valid: false,
      error: `Disk quota must be within ${MATCH_REC_MIN_DISK_GIB.toFixed(3)}–${MATCH_REC_MAX_DISK_GIB} GiB.`,
    };
  }
  return {valid: true, error: null};
}
