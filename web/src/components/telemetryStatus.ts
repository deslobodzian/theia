import {
  STALE_FRAME_THRESHOLD_MS,
  type AppSnapshot,
  type ClockSyncState,
  type FusionState,
  type Nt4State,
  type TransportMode,
} from '../types';

// Warn when inter-camera clock spread exceeds the header's 50 ms tolerance.
const CLOCK_SPREAD_WARN_MS = 50;

interface Status {
  severity: 'fault' | 'warn' | 'ok' | 'neutral';
  label: string;
}

export function sourceMode(snapshot: AppSnapshot, transport: TransportMode) {
  if (transport === 'replay' || snapshot.replay_mode) return 'Replay';
  if (!snapshot.demo_mode) return 'Live';
  // Demo servers can also receive robot poses. Older servers omit sim_mode.
  return snapshot.sim_mode || snapshot.nt4.sim_pose_active ? 'Simulation' : 'Demo';
}

export function clockNeedsAttention(clock: ClockSyncState): boolean {
  return !clock.shared_clock || Boolean(clock.warning) ||
    !Number.isFinite(clock.spread_ms) || clock.spread_ms > CLOCK_SPREAD_WARN_MS;
}

export function nt4Status(nt4?: Nt4State): Status {
  if (!nt4) return {severity: 'neutral', label: 'Waiting'};
  if (!nt4.enabled) return {severity: 'neutral', label: 'Disabled'};
  if (!nt4.connected) return {severity: 'fault', label: 'Offline'};
  if (nt4.clock_synced === false) return {severity: 'warn', label: 'Wait Sync'};
  if (!nt4.publishing_active) return {severity: 'warn', label: 'No Pub'};
  if (nt4.warning) return {severity: 'warn', label: 'Warning'};
  return {severity: 'ok', label: 'Synced'};
}

// Report observable fusion conditions. No confidence percentage is available.
export function fusionStatus(fusion: FusionState, stale: boolean, clock: ClockSyncState): Status {
  if (fusion.disagreement_alert) return {severity: 'fault', label: 'Cameras disagree'};
  if (!fusion.valid || !fusion.contributing_cameras.length) {
    return {severity: 'fault', label: 'No valid pose'};
  }
  if (stale) return {severity: 'fault', label: 'Stale pose'};
  if (clockNeedsAttention(clock)) return {severity: 'warn', label: 'Check clock sync'};
  if (fusion.contributing_cameras.length === 1) return {severity: 'warn', label: 'Single camera'};
  return {severity: 'ok', label: 'Cameras agree'};
}

export function staleFusionAge(ageMs: number): boolean {
  return !Number.isFinite(ageMs) || ageMs < 0 || ageMs > STALE_FRAME_THRESHOLD_MS;
}
