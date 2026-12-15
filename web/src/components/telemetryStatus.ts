import {
  MS_PER_S,
  STALE_FRAME_THRESHOLD_MS,
  type AppSnapshot,
  type ClockSyncState,
  type FusionState,
  type Nt4State,
  type TalosTransportStatus,
  type TransportMode,
} from '../types';

// Warn when inter-camera clock spread exceeds the header's 50 ms tolerance.
const CLOCK_SPREAD_WARN_MS = 50;

interface Status {
  severity: 'fault' | 'warn' | 'ok' | 'neutral';
  label: string;
}

export function isTalosTransport(
  snapshot?: Pick<AppSnapshot, 'robot_transport'> | null,
): boolean {
  return snapshot?.robot_transport === 'talos';
}

export function sourceMode(snapshot: AppSnapshot, transport: TransportMode) {
  if (transport === 'replay' || snapshot.replay_mode) return 'Replay';
  if (isTalosTransport(snapshot)) {
    if (snapshot.sim_mode || snapshot.talos?.sim_mode) return 'Simulation';
    return snapshot.demo_mode ? 'Demo' : 'Live';
  }
  if (!snapshot.demo_mode) return 'Live';
  // Demo servers can also receive robot poses. Older servers omit sim_mode.
  return snapshot.sim_mode || snapshot.nt4?.sim_pose_active ? 'Simulation' : 'Demo';
}

export function clockNeedsAttention(clock: ClockSyncState, isTalos = false): boolean {
  if (isTalos) {
    return !Number.isFinite(clock.spread_ms) || clock.spread_ms > CLOCK_SPREAD_WARN_MS;
  }
  return !clock.shared_clock || Boolean(clock.warning) ||
    !Number.isFinite(clock.spread_ms) || clock.spread_ms > CLOCK_SPREAD_WARN_MS;
}

export function nt4Status(nt4?: Nt4State | null): Status {
  if (!nt4) return {severity: 'neutral', label: 'Waiting'};
  if (!nt4.enabled) return {severity: 'neutral', label: 'Disabled'};
  if (!nt4.connected) return {severity: 'fault', label: 'Offline'};
  if (nt4.clock_synced === false) return {severity: 'warn', label: 'Wait Sync'};
  if (!nt4.publishing_active) return {severity: 'warn', label: 'No Pub'};
  if (nt4.warning) return {severity: 'warn', label: 'Warning'};
  return {severity: 'ok', label: 'Synced'};
}

export function talosStatus(talos?: TalosTransportStatus | null): Status {
  if (!talos) return {severity: 'neutral', label: 'Waiting'};
  if (!talos.connected) return {severity: 'fault', label: 'Offline'};
  if (talos.sim_mode) {
    return talos.sim_pose_active
      ? {severity: 'ok', label: 'Sim'}
      : {severity: 'warn', label: 'Sim Wait'};
  }
  return {severity: 'ok', label: 'Live'};
}

export function formatTalosPublishAge(ageMs: number | null | undefined): string {
  if (ageMs === null || ageMs === undefined || !Number.isFinite(ageMs) || ageMs < 0) {
    return '—';
  }
  const roundedMs = Math.round(ageMs);
  if (roundedMs >= MS_PER_S) {
    return `${(ageMs / MS_PER_S).toFixed(2)} s`;
  }
  return `${roundedMs} ms`;
}

export function collectTalosPublishedTopics(
  talos?: TalosTransportStatus | null,
): string[] {
  if (!talos) return [];
  const seen = new Set<string>();
  const topics: string[] = [];
  const push = (topic: string | undefined | null) => {
    const trimmed = typeof topic === 'string' ? topic.trim() : '';
    if (!trimmed || seen.has(trimmed)) return;
    seen.add(trimmed);
    topics.push(trimmed);
  };
  for (const topic of talos.published_topics ?? []) {
    push(topic);
  }
  push(talos.status_topic);
  push(talos.detections_topic);
  return topics;
}

// Report observable fusion conditions. No confidence percentage is available.
export function fusionStatus(
  fusion: FusionState,
  stale: boolean,
  clock: ClockSyncState,
  isTalos = false,
): Status {
  if (fusion.disagreement_alert) return {severity: 'fault', label: 'Cameras disagree'};
  if (!fusion.valid || !fusion.contributing_cameras.length) {
    return {severity: 'fault', label: 'No valid pose'};
  }
  if (stale) return {severity: 'fault', label: 'Stale pose'};
  if (clockNeedsAttention(clock, isTalos)) return {severity: 'warn', label: 'Check clock sync'};
  if (fusion.contributing_cameras.length === 1) return {severity: 'warn', label: 'Single camera'};
  return {severity: 'ok', label: 'Cameras agree'};
}

export function staleFusionAge(ageMs: number): boolean {
  return !Number.isFinite(ageMs) || ageMs < 0 || ageMs > STALE_FRAME_THRESHOLD_MS;
}
