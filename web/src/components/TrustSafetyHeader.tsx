import {useEffect, useId, useRef, useState, type FormEvent} from 'react';
import {
  clockNeedsAttention,
  formatTalosPublishAge,
  isTalosTransport,
  nt4Status,
  sourceMode,
  talosStatus,
} from './telemetryStatus';
import {
  FAULT_SCENARIOS,
  MS_PER_S,
  RECENT_OS_REBOOT_THRESHOLD_S,
  type AppSnapshot,
  type ConnectionState,
  type FaultScenarioId,
  type TransportMode,
} from '../types';
import {
  formatDuration,
  formatThermalSeverity,
  StatusBadge,
} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconArchive,
  IconCrosshair,
  IconGrid,
  IconLock,
  IconMap,
  IconMoon,
  IconRefresh,
  IconSave,
  IconSettings,
  IconSliders,
  IconSun,
  IconTheiaMark,
  IconUnlock,
  IconXOctagon,
} from './Icons';

// Highlight a silent vision server even if its socket has not closed.
const LINK_SILENCE_WARN_MS = 2000;
// Promote long link-silence age readouts (>= 10 s) to seconds so string length stays <= 23 ch.
const LINK_AGE_SECONDS_PROMOTE_MS = 10_000;

export function formatLinkUpdateAge(ageMs: number | null): string {
  if (ageMs === null || !Number.isFinite(ageMs) || ageMs < 0) {
    return 'awaiting heartbeat';
  }
  const roundedMs = Math.round(ageMs);
  if (roundedMs >= LINK_AGE_SECONDS_PROMOTE_MS) {
    return `last update ${(ageMs / MS_PER_S).toFixed(1)} s ago`;
  }
  return `last update ${roundedMs} ms ago`;
}

export interface RecordingsTabSummary {
  matchCount: number;
  snapshotCount: number;
  totalCount: number;
  recordingActive: boolean;
  tooltip: string;
}

/**
 * Computes the combined Recordings nav count (`match_count + frames_written`),
 * breakdown tooltip, and active recording dot state from an AppSnapshot.
 */
export function computeRecordingsTabSummary(
  snapshot: Pick<AppSnapshot, 'recording' | 'match_recording'> | null | undefined,
): RecordingsTabSummary {
  const rawMatches = snapshot?.match_recording?.match_count ?? 0;
  const matchCount =
    Number.isFinite(rawMatches) && rawMatches > 0 ? Math.trunc(rawMatches) : 0;
  const rawSnaps = snapshot?.recording?.frames_written ?? 0;
  const snapshotCount =
    Number.isFinite(rawSnaps) && rawSnaps > 0 ? Math.trunc(rawSnaps) : 0;
  const totalCount = matchCount + snapshotCount;
  const recordingActive = Boolean(snapshot?.match_recording?.active);
  const matchLabel = `${matchCount} match ${matchCount === 1 ? 'video' : 'videos'}`;
  const snapLabel = `${snapshotCount} frame ${snapshotCount === 1 ? 'snapshot' : 'snapshots'}`;
  const tooltip = recordingActive
    ? `Recording match video · ${matchLabel} · ${snapLabel}`
    : `${matchLabel} · ${snapLabel}`;
  return {matchCount, snapshotCount, totalCount, recordingActive, tooltip};
}

export type ActivePage = 'overview' | 'camera' | 'field' | 'match' | 'recordings' | 'setup';

export interface MatchLockAttemptResult {
  ok: boolean;
  tokenRequired?: boolean;
}

const LOOPBACK_HOSTNAMES = new Set(['localhost', '127.0.0.1', '::1', '[::1]']);

/**
 * Matches EvaluateMatchLockAuth loopback semantics on the vision server:
 * loopback connections can toggle Match Lock directly without a token prompt.
 */
export function isLoopbackHostname(hostname: string | null | undefined): boolean {
  if (!hostname) return false;
  return LOOPBACK_HOSTNAMES.has(hostname.trim().toLowerCase());
}

export function shouldPromptForMatchLockTokenBeforeRequest(
  requiresToken: boolean | undefined,
  hostname: string | null | undefined,
): boolean {
  return Boolean(requiresToken) && !isLoopbackHostname(hostname);
}

/**
 * Engaging Match Lock (Off -> ON) stays one-click when no remote token is required,
 * whereas unlocking Match Lock (ON -> Off) ALWAYS opens a native <dialog> confirmation
 * (even on loopback or when no unlock token is configured).
 */
export function shouldConfirmMatchLockAction(
  targetLocked: boolean,
  requiresToken: boolean | undefined,
  hostname: string | null | undefined,
): {openDialog: boolean; requireToken: boolean} {
  const requireToken = shouldPromptForMatchLockTokenBeforeRequest(
    requiresToken,
    hostname,
  );
  if (!targetLocked) {
    return {openDialog: true, requireToken};
  }
  return {openDialog: requireToken, requireToken};
}

export function shouldOpenTokenDialogAfterAttempt(
  result: boolean | MatchLockAttemptResult | void,
): boolean {
  return (
    typeof result === 'object' &&
    result !== null &&
    result.ok === false &&
    Boolean(result.tokenRequired)
  );
}

function didMatchLockAttemptSucceed(
  result: boolean | MatchLockAttemptResult | void,
): boolean {
  if (typeof result === 'boolean') return result;
  if (typeof result === 'object' && result !== null) return result.ok;
  return true;
}

interface TrustSafetyHeaderProps {
  snapshot: AppSnapshot | null;
  connectionState: ConnectionState;
  transportMode: TransportMode;
  lastUpdateLocalMs: number | null;
  serverHost?: string;
  activePage: ActivePage;
  selectedCameraName: string | null;
  lastError: string | null;
  saving: boolean;
  onSelectPage: (page: ActivePage) => void;
  onSwitchTransport: (mode: TransportMode) => void;
  onToggleMatchLock: (
    locked: boolean,
    opts?: {unlockToken?: string; confirm?: boolean},
  ) => Promise<boolean | MatchLockAttemptResult | void>;
  onSaveConfig: () => Promise<void>;
  onTriggerFault: (scenario: FaultScenarioId) => Promise<void>;
  onDismissError: () => void;
}

type ThemePreference = 'light' | 'dark';

function readStoredTheme(): ThemePreference {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') {
    return 'dark';
  }
  try {
    const storage = window.localStorage;
    if (typeof storage.getItem !== 'function') return 'dark';
    const val = storage.getItem('vision-color-scheme');
    if (val === 'light') return 'light';
    if (val === 'dark') return 'dark';
  } catch {
    // Ignore storage access errors
  }
  return 'dark';
}

function applyThemeToDocument(pref: ThemePreference) {
  if (typeof document === 'undefined') return;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute('content', pref);
  document.documentElement.dataset.theme = pref;
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') {
    return;
  }
  try {
    const storage = window.localStorage;
    if (typeof storage.setItem === 'function') {
      storage.setItem('vision-color-scheme', pref);
    }
  } catch {
    // ignore
  }
}

export function TrustSafetyHeader({
  snapshot,
  connectionState,
  transportMode,
  lastUpdateLocalMs,
  serverHost,
  activePage,
  selectedCameraName,
  lastError,
  saving,
  onSelectPage,
  onSwitchTransport,
  onToggleMatchLock,
  onSaveConfig,
  onTriggerFault,
  onDismissError,
}: TrustSafetyHeaderProps) {
  const unlockTitleId = useId();
  const unlockTokenInputId = useId();
  const headerRef = useRef<HTMLElement | null>(null);
  const unlockDialogRef = useRef<HTMLDialogElement | null>(null);
  const statusRef = useRef<HTMLDivElement | null>(null);
  const [themePref, setThemePref] = useState<ThemePreference>(() => readStoredTheme());
  const isDark = themePref === 'dark';
  const [lockBusy, setLockBusy] = useState(false);
  const [unlockDialogOpen, setUnlockDialogOpen] = useState(false);
  const [pendingLockTarget, setPendingLockTarget] = useState(false);
  const [dialogRequiresToken, setDialogRequiresToken] = useState(false);
  const [unlockToken, setUnlockToken] = useState('');

  const resolvedServerHost =
    (serverHost && serverHost.trim()) ||
    (typeof window !== 'undefined' && window.location?.host ? window.location.host : '');

  useEffect(() => {
    const el = headerRef.current;
    if (!el || typeof document === 'undefined') return;
    const syncHeight = () => {
      const h = Math.round(el.getBoundingClientRect().height);
      if (h > 0) {
        document.documentElement.style.setProperty('--header-height', `${h}px`);
      }
    };
    syncHeight();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(syncHeight);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    applyThemeToDocument(themePref);
    const onStorage = (ev: StorageEvent) => {
      if (ev.key === 'vision-color-scheme') {
        setThemePref(readStoredTheme());
      }
    };
    window.addEventListener('storage', onStorage);
    return () => {
      window.removeEventListener('storage', onStorage);
    };
  }, [themePref]);

  useEffect(() => {
    const dlg = unlockDialogRef.current;
    if (!dlg) return;
    if (unlockDialogOpen && !dlg.open) {
      dlg.showModal?.();
    } else if (!unlockDialogOpen && dlg.open) {
      dlg.close?.();
    }
  }, [unlockDialogOpen]);

  useEffect(() => {
    const dlg = unlockDialogRef.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = '';
      setUnlockDialogOpen(false);
    };
    dlg.addEventListener('close', handleClose);
    return () => dlg.removeEventListener('close', handleClose);
  }, []);

  function handleToggleTheme() {
    const nextPref: ThemePreference = isDark ? 'light' : 'dark';
    setThemePref(nextPref);
    applyThemeToDocument(nextPref);
  }

  async function handleMatchLockClick() {
    if (!snapshot || lockBusy) return;
    const targetLocked = !snapshot.match_lock;
    const hostname =
      typeof window !== 'undefined' ? window.location.hostname : '';
    const policy = shouldConfirmMatchLockAction(
      targetLocked,
      snapshot.match_lock_unlock_requires_token,
      hostname,
    );
    if (policy.openDialog) {
      onDismissError();
      setUnlockToken('');
      setPendingLockTarget(targetLocked);
      setDialogRequiresToken(policy.requireToken);
      setUnlockDialogOpen(true);
      return;
    }
    // One-click rapid Match Lock engage (Off -> ON) when no remote token is required.
    setLockBusy(true);
    try {
      const res = await onToggleMatchLock(targetLocked);
      if (shouldOpenTokenDialogAfterAttempt(res)) {
        // Server rejected with 403 / unlock_token_required (e.g., proxied loopback or remote client)
        onDismissError();
        setUnlockToken('');
        setPendingLockTarget(targetLocked);
        setDialogRequiresToken(true);
        setUnlockDialogOpen(true);
      } else if (!didMatchLockAttemptSucceed(res)) {
        setUnlockToken('');
      }
    } finally {
      setLockBusy(false);
    }
  }

  async function handleMatchLockDialogSubmit(e: FormEvent) {
    e.preventDefault();
    if (!snapshot || lockBusy) return;
    const token = unlockToken.trim();
    if (dialogRequiresToken && !token) return;
    setLockBusy(true);
    try {
      const opts: {unlockToken?: string; confirm?: boolean} = {};
      if (!pendingLockTarget) {
        opts.confirm = true;
      }
      if (dialogRequiresToken) {
        opts.unlockToken = token;
      }
      const res = await onToggleMatchLock(pendingLockTarget, opts);
      if (didMatchLockAttemptSucceed(res)) {
        setUnlockToken('');
        setUnlockDialogOpen(false);
      } else if (shouldOpenTokenDialogAfterAttempt(res)) {
        // Server required an unlock token (e.g., proxied loopback): stay open and reveal token input.
        setDialogRequiresToken(true);
        setUnlockToken('');
      }
    } finally {
      setLockBusy(false);
    }
  }

  const health = snapshot?.system_health;
  const osRebooted = (health?.os_uptime_s ?? 0) < RECENT_OS_REBOOT_THRESHOLD_S;
  const isTalos = isTalosTransport(snapshot);
  const nt4 = snapshot?.nt4;
  const talos = snapshot?.talos ?? null;
  const clock = snapshot?.clock_sync;
  const field = snapshot?.field;
  const fieldFullSha = field?.layout_sha256 || field?.layout_hash || '';
  const fieldVersion = field?.layout_version;
  const isLocked = Boolean(snapshot?.match_lock);
  const unsaved = Boolean(snapshot?.unsaved_changes);
  const activeFault = snapshot?.active_fault_scenario ?? 'none';
  const activeFaultDescriptor =
    activeFault !== 'none'
      ? FAULT_SCENARIOS.find((sc) => sc.id === activeFault) ?? null
      : null;
  const activeFaultCameraName =
    snapshot?.active_fault_camera
      ? snapshot.cameras.find((c) => c.stable_key === snapshot.active_fault_camera)
          ?.name ?? snapshot.active_fault_camera
      : null;

  const thermalSev = health ? formatThermalSeverity(health.thermal_state) : 'neutral';
  const clockSev = !clock
    ? isTalos
      ? 'ok'
      : 'neutral'
    : clockNeedsAttention(clock, isTalos)
      ? 'warn'
      : 'ok';
  const ntStatus = nt4Status(nt4);
  const talosBadge = talosStatus(talos);
  const robotAddress = isTalos ? talos?.node_name : nt4?.enabled && nt4.resolved_address;
  const source = snapshot && sourceMode(snapshot, transportMode);
  const simPoseActive =
    source === 'Simulation' &&
    (isTalos ? Boolean(talos?.sim_pose_active) : Boolean(nt4?.sim_pose_active));
  const [expanded, setExpanded] = useState(false);
  const diagnosticsId = useId();
  const ntIssue = !isTalos && (ntStatus.severity === 'fault' || ntStatus.severity === 'warn');
  const talosIssue =
    isTalos && (talosBadge.severity === 'fault' || talosBadge.severity === 'warn');
  const issueCount =
    (snapshot?.config_warnings?.length ?? 0) + (ntIssue || talosIssue ? 1 : 0);
  const monitoring = activePage === 'match';
  const recSummary = computeRecordingsTabSummary(snapshot);
  const lastUpdateAgeMs =
    transportMode === 'live' && lastUpdateLocalMs !== null
      ? Math.max(0, Math.round(performance.now() - lastUpdateLocalMs))
      : null;
  const linkSev: 'ok' | 'warn' | 'fault' | 'neutral' =
    transportMode === 'replay'
      ? 'warn'
      : connectionState === 'connected'
        ? lastUpdateAgeMs !== null && lastUpdateAgeMs > LINK_SILENCE_WARN_MS
          ? 'warn'
          : 'ok'
        : connectionState === 'reconnecting' || connectionState === 'disconnected'
          ? 'fault'
          : 'warn';
  const linkLabel =
    transportMode === 'replay'
      ? 'Replay'
      : connectionState === 'connected'
        ? linkSev === 'warn'
          ? 'Delayed'
          : 'Connected'
        : connectionState === 'reconnecting'
          ? 'Reconnecting'
          : connectionState === 'connecting'
            ? 'Connecting'
            : 'Disconnected';
  const transport = isTalos ? talosBadge : ntStatus;
  // The bar shows the short form; hovering gives where the pictures and pose come from.
  const sourceTitle =
    source === 'Demo'
      ? 'SIMULATED (--demo) · Synthetic cameras'
      : `SIMULATED (--sim) · Synthetic cameras${isTalos ? ' via talOS IPC' : ''} · ${
          simPoseActive
            ? `Sim Pose (${isTalos ? 'talOS IPC' : 'Robot NT4'})`
            : `Waiting for ${isTalos ? 'chassis' : 'robot'} pose`
        }`;

  // Diagnostics overlays the page, so a press outside it or Escape closes it.
  useEffect(() => {
    if (!expanded) return;
    const onPointerDown = (ev: PointerEvent) => {
      if (!statusRef.current?.contains(ev.target as Node)) setExpanded(false);
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key !== 'Escape') return;
      setExpanded(false);
      statusRef.current?.querySelector<HTMLElement>('.diagnostics-toggle')?.focus();
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [expanded]);

  return (
    <header ref={headerRef} className="trust-header">
      <div className="header-top-row">
        <div className="brand-block">
          <span className="brand-mark" aria-hidden="true">
            <IconTheiaMark size={16} />
          </span>
          <h1 className="brand-title">Theia</h1>
        </div>

        <nav className="primary-nav" aria-label="Primary">
          <button
            type="button"
            className={`nav-btn ${activePage === 'overview' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'overview' ? 'page' : undefined}
            onClick={() => onSelectPage('overview')}
          >
            <IconGrid size={14} />
            <span className="short-nav">Rig</span>
            <span>Overview</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${monitoring ? 'nav-btn-active' : ''}`}
            aria-current={monitoring ? 'page' : undefined}
            onClick={() => onSelectPage('match')}
          >
            <IconCrosshair size={14} />
            <span className="short-nav">Match</span>
            <span>Match View</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'camera' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'camera' ? 'page' : undefined}
            onClick={() => onSelectPage('camera')}
          >
            <IconSliders size={14} />
            <span className="short-nav">Camera</span>
            <span title={selectedCameraName ?? undefined}>Camera</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'field' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'field' ? 'page' : undefined}
            onClick={() => onSelectPage('field')}
          >
            <IconMap size={14} />
            <span className="short-nav">Field</span>
            <span>Field &amp; Fusion</span>
          </button>
          <button
            type="button"
            className={`nav-btn nav-btn-recordings ${activePage === 'recordings' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'recordings' ? 'page' : undefined}
            title={recSummary.tooltip}
            onClick={() => onSelectPage('recordings')}
          >
            <span className="nav-rec-icon-wrap" aria-hidden="true">
              <IconArchive size={14} />
              {recSummary.recordingActive && <span className="nav-rec-dot" />}
            </span>
            <span className="short-nav">Rec ({recSummary.totalCount})</span>
            <span className="nav-recordings-label">
              Recordings ({recSummary.totalCount})
            </span>
            {recSummary.recordingActive && (
              <span className="visually-hidden">Match recording active</span>
            )}
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'setup' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'setup' ? 'page' : undefined}
            onClick={() => onSelectPage('setup')}
          >
            <IconSettings size={14} />
            <span className="short-nav">Setup</span>
            <span>Setup &amp; Testing</span>
          </button>
        </nav>

        {/* One line: the data source, the link, the robot connection, then only
            what is wrong. Every reading is behind Diagnostics, which overlays the
            page so opening it never moves the view underneath. */}
        <div ref={statusRef} className="header-status">
          <div
            className="trust-strip"
            role="group"
            aria-label="System trust and safety telemetry"
          >
            {(source === 'Demo' || source === 'Simulation') && (
              <StatusBadge
                className="trust-badge-demo"
                severity={source === 'Simulation' && !simPoseActive ? 'warn' : 'primary'}
                title={sourceTitle}
                label={
                  source === 'Demo'
                    ? 'Demo'
                    : simPoseActive
                      ? 'Simulation'
                      : 'Simulation, no pose yet'
                }
              />
            )}
            <StatusBadge severity={linkSev} label={linkLabel} />
            {snapshot && (
              <StatusBadge
                severity={transport.severity}
                label={`${isTalos ? 'talOS' : 'NT4'} ${transport.label.toLowerCase()}`}
              />
            )}
            {health && (thermalSev === 'warn' || thermalSev === 'fault') && (
              <StatusBadge severity={thermalSev} label={`Thermal ${health.thermal_state}`} />
            )}
            {clock && clockSev === 'warn' && (
              <StatusBadge severity="warn" label={`Sync ${clock.spread_ms.toFixed(0)} ms`} title="Time spread between cameras" />
            )}
            <button
              type="button"
              className="diagnostics-toggle"
              data-warning={issueCount > 0}
              aria-expanded={expanded}
              aria-controls={diagnosticsId}
              onClick={() => setExpanded(!expanded)}
            >
              {issueCount > 0 && <IconAlertTriangle size={14} />}
              Diagnostics{issueCount > 0 ? ` (${issueCount})` : ''}
            </button>
          </div>
          <div id={diagnosticsId} className="diagnostics-panel" hidden={!expanded}>
            <div
              className="trust-readings"
              role="group"
              aria-label="All system readings"
            >
              <div
                className="trust-cell trust-cell-link"
                title={
                  transportMode === 'live' && resolvedServerHost
                    ? `Vision server: ${resolvedServerHost}`
                    : undefined
                }
              >
                <span className="trust-cell-label">Server</span>
                <StatusBadge
                  className="trust-badge-link"
                  severity={linkSev}
                  label={linkLabel}
                />
              </div>
              {transportMode === 'live' && resolvedServerHost && (
                <div className="trust-cell trust-cell-host" title={resolvedServerHost}>
                  <span className="trust-cell-label">Server address</span>
                  <span className="trust-cell-mono trust-link-host">{resolvedServerHost}</span>
                </div>
              )}
              {transportMode === 'live' && (
                <div className="trust-cell trust-cell-age">
                  <span className="trust-cell-label">Heartbeat</span>
                  <span className="trust-cell-mono trust-link-age">
                    {formatLinkUpdateAge(lastUpdateAgeMs)}
                  </span>
                </div>
              )}

              {/* Thermal Health (OS/Process uptime in tooltip & Setup Diagnostics) */}
              <div
                className="trust-cell trust-cell-thermal"
                title={
                  health
                    ? `OS uptime ${formatDuration(health.os_uptime_s)} · Process uptime ${formatDuration(health.process_uptime_s)}`
                    : undefined
                }
              >
                <span className="trust-cell-label">Thermal</span>
                <StatusBadge
                  className="trust-badge-thermal"
                  severity={thermalSev}
                  label={health ? health.thermal_state : '—'}
                />
              </div>

              <div
                className="trust-cell trust-cell-nt4"
                title={
                  isTalos
                    ? talos
                      ? `talOS IPC (${talos.node_name || 'vision'}) · ${
                          talos.connected ? (talos.sim_mode ? 'Simulation' : 'Live') : 'Offline'
                        } · ${talos.frames_published} frames · last publish ${formatTalosPublishAge(talos.last_publish_age_ms)}`
                      : 'talOS IPC · waiting for status'
                    : nt4
                      ? `NT4 ${nt4.resolved_address || '—'}${nt4.team_number > 0 ? ` · Team ${nt4.team_number}` : ''}`
                      : undefined
                }
              >
                <span className="trust-cell-label">{isTalos ? 'talOS IPC' : 'NT4'}</span>
                <StatusBadge className="trust-badge-nt4" {...(isTalos ? talosBadge : ntStatus)} />
              </div>
              {robotAddress && (
                <div className="trust-cell trust-cell-address" title={robotAddress}>
                  <span className="trust-cell-label">{isTalos ? 'Node' : 'Robot address'}</span>
                  <span className="trust-cell-mono trust-nt4-addr">{robotAddress}</span>
                </div>
              )}

              {/* Clock Sync */}
              <div
                className="trust-cell trust-cell-clock"
                title={
                  isTalos
                    ? `Host monotonic clock (shared talOS IPC)${
                        clock && Number.isFinite(clock.spread_ms)
                          ? ` · inter-camera spread ${clock.spread_ms.toFixed(1)} ms`
                          : ''
                      }`
                    : clock
                      ? `${clock.clock_domain} clock · inter-camera spread ${clock.spread_ms.toFixed(1)} ms`
                      : undefined
                }
              >
                <span className="trust-cell-label">{isTalos ? 'Clock' : 'Camera Sync'}</span>
                <StatusBadge
                  className="trust-badge-clock"
                  severity={clockSev}
                  label={
                    isTalos
                      ? 'Host Monotonic'
                      : !clock
                        ? '—'
                        : clock.shared_clock
                          ? `${clock.spread_ms.toFixed(1)} ms`
                          : `Unsynced · ${clock.spread_ms.toFixed(1)} ms`
                  }
                />
              </div>

              {/* Active Field Name (Full version & SHA-256 in tooltip & Setup Diagnostics) */}
              {field && (
                <div
                  className="trust-cell trust-cell-field"
                  title={
                    fieldFullSha
                      ? `${field.name}${fieldVersion ? ` (v${fieldVersion})` : ''} · SHA-256: ${fieldFullSha}`
                      : field.name
                  }
                >
                  <span className="trust-cell-label">Field</span>
                  <span className="trust-cell-mono trust-field-name">
                    {field.name}
                  </span>
                </div>
              )}
            </div>
            {/* talOS IPC Offline / Sim Waiting Warning Banner */}
            {isTalos && talosIssue && (
              <div className="global-banner global-banner-warn" role="alert">
                <div className="banner-lead">
                  <IconAlertTriangle size={14} />
                  <span>
                    {!talos?.connected
                      ? `talOS IPC OFFLINE (${talos?.node_name || 'vision'}): Vision node is not connected to talOS IPC. Pose observations are not reaching pose_estimator.`
                      : `talOS IPC waiting for simulated chassis pose (${talos.node_name || 'vision'}) — synthetic cameras are waiting for /sim/state/chassis.`}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-compact"
                  onClick={() => {
                    setExpanded(false);
                    onSelectPage('setup');
                  }}
                >
                  Check talOS Settings
                </button>
              </div>
            )}

            {/* NT4 Disconnected / Waiting for RTT Clock Sync / Wrong Team Warning Banner */}
            {!isTalos && nt4 && ntIssue && (
              <div className="global-banner global-banner-warn" role="alert">
                <div className="banner-lead">
                  <IconAlertTriangle size={14} />
                  <span>
                    {nt4.connected && nt4.clock_synced === false
                      ? `Waiting for NT4 RTT clock sync (${nt4.resolved_address}) — poses are gated until Mac mini <-> roboRIO timestamp offset stabilizes.`
                      : `NT4 ${!nt4.connected ? 'DISCONNECTED' : nt4.publishing_active ? 'WARNING' : 'NOT PUBLISHING'} (${nt4.resolved_address}${
                          nt4.team_number > 0 ? `, Team ${nt4.team_number}` : ''
                        }): ${
                          nt4.warning ||
                          'Robot code is offline or wrong team number configured. Poses are NOT reaching the roboRIO.'
                        }`}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-compact"
                  onClick={() => {
                    setExpanded(false);
                    onSelectPage('setup');
                  }}
                >
                  Check NT4 Settings
                </button>
              </div>
            )}

            {snapshot?.config_warnings && snapshot.config_warnings.length > 0 && (
              <div className="global-banner global-banner-warn" role="alert">
                <div className="banner-lead">
                  <IconAlertTriangle size={14} />
                  <span>
                    CONFIG WARNING{snapshot.config_warnings.length > 1 ? 'S' : ''} —{' '}
                    {snapshot.config_warnings.join(' · ')}
                  </span>
                </div>
              </div>
            )}

            {!issueCount && (
              <div className="diagnostics-empty">
                {isTalos
                  ? 'No talOS IPC or configuration warnings.'
                  : 'No NT4 or configuration warnings.'}
              </div>
            )}
          </div>
        </div>

        <div className="header-controls">
          <div className="header-save-slot">
            {monitoring ? (
              <span
                className={`header-save-status ${
                  unsaved ? 'header-save-status-dirty' : 'header-save-status-clean'
                }`}
                role="status"
                title={
                  unsaved
                    ? 'Unsaved changes in RAM — switch out of Match View to Save to Mac mini'
                    : 'All changes saved to Mac mini'
                }
              >
                <span
                  className={`status-dot ${
                    unsaved ? 'status-dot-warn status-dot-pulse' : 'status-dot-ok'
                  }`}
                  aria-hidden="true"
                />
                <span className="trust-badge-persistence">
                  {unsaved ? 'Unsaved' : 'Saved'}
                </span>
              </span>
            ) : (
              <button
                type="button"
                className={`btn-save ${unsaved ? 'btn-save-dirty' : 'btn-save-clean'}`}
                aria-label={`${saving ? 'Saving…' : unsaved ? 'Save' : 'Saved'} to Mac mini`}
                title={
                  unsaved
                    ? 'Unsaved changes in RAM — click to Save to Mac mini'
                    : 'All changes saved to Mac mini'
                }
                disabled={!snapshot || isLocked || saving || !unsaved}
                onClick={() => void onSaveConfig()}
              >
                <span
                  className={`status-dot ${
                    unsaved ? 'status-dot-warn status-dot-pulse' : 'status-dot-ok'
                  }`}
                  aria-hidden="true"
                />
                {unsaved && <IconSave size={13} />}
                <span className="trust-badge-persistence">
                  {saving ? 'Saving…' : unsaved ? 'Save' : 'Saved'}
                </span>
              </button>
            )}
          </div>

          <button
            type="button"
            className="match-lock-btn"
            aria-pressed={isLocked}
            disabled={!snapshot || lockBusy}
            onClick={() => void handleMatchLockClick()}
          >
            {isLocked ? <IconLock size={14} /> : <IconUnlock size={14} />}
            <span>{isLocked ? 'MATCH LOCK: ON' : 'Match Lock'}</span>
          </button>

          <button
            type="button"
            className="btn-icon-only"
            onClick={handleToggleTheme}
            aria-label={isDark ? 'Switch to Daylight Arena light theme' : 'Switch to Pit dark theme'}
            title={isDark ? 'Switch to Daylight Arena light theme' : 'Switch to Pit dark theme'}
          >
            {isDark ? <IconSun size={15} /> : <IconMoon size={15} />}
          </button>
        </div>
      </div>

      {/* Slim Compact Alert Bars (shown ONLY when active — zero duplication) */}
      {transportMode === 'replay' && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={14} />
            <span>
              SIMULATED DATA — RECORDED REPLAY MODE (NOT LIVE ROBOT CAMERAS)
            </span>
          </div>
          <button
            type="button"
            className="btn btn-compact"
            onClick={() => onSwitchTransport('live')}
          >
            Return to Live Server
          </button>
        </div>
      )}

      {snapshot?.replay_mode === true && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={14} />
            <span>
              SERVER REPLAY MODE (--replay) — Reading recorded frames from disk. NetworkTables 4 publishing is locked out unless explicitly overridden.
            </span>
          </div>
        </div>
      )}

      {activeFault !== 'none' && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={14} />
            <span>
              INJECTED FAULT ACTIVE —{' '}
              {activeFaultDescriptor ? activeFaultDescriptor.label : activeFault}
              {activeFaultCameraName ? ` (${activeFaultCameraName})` : ''}
            </span>
          </div>
          {!monitoring && <button
            type="button"
            className="btn btn-compact"
            disabled={isLocked}
            onClick={() => void onTriggerFault('none')}
          >
            Clear Fault
          </button>}
        </div>
      )}

      {/* Unmistakable Full-Width Match Lock Banner */}
      {isLocked && (
        <div className="global-banner global-banner-lock" role="status">
          <div className="banner-lead">
            <IconLock size={14} />
            <span>
              {isTalos
                ? 'MATCH LOCK ACTIVE — All camera configuration, calibration, transform, layout, and talOS IPC edits are locked during match play.'
                : 'MATCH LOCK ACTIVE — All camera configuration, calibration, transform, layout, and NetworkTables edits are locked during match play.'}
            </span>
          </div>
          <button
            type="button"
            className="btn btn-inverse btn-compact"
            disabled={lockBusy}
            onClick={() => void handleMatchLockClick()}
          >
            <IconUnlock size={13} />
            <span>Unlock Controls</span>
          </button>
        </div>
      )}

      {/* Prominent Mid-Match Reboot Warning Banner */}
      {health?.rebooted_recently && (
        <div
          className={`global-banner ${osRebooted ? 'global-banner-fault' : 'global-banner-warn'}`}
          role="alert"
        >
          <div className="banner-lead">
            {osRebooted ? <IconXOctagon size={14} /> : <IconAlertTriangle size={14} />}
            <span>
              {osRebooted
                ? `RECENT REBOOT DETECTED — Mac mini OS uptime is ${formatDuration(health.os_uptime_s)} (vision process ${formatDuration(health.process_uptime_s)}).`
                : `VISION SERVICE RESTARTED ${formatDuration(health.process_uptime_s)} ago — the Mac mini itself did not reboot.`}{' '}
              Confirm cameras, calibration, and {isTalos ? 'talOS IPC' : 'NT4'} publishing before match start.
            </span>
          </div>
        </div>
      )}

      {/* Startup Config / Layout Load Fault Banners */}
      {snapshot?.config_load_error && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={14} />
            <span>
              CONFIG LOAD FAULT — {snapshot.config_load_error}. Save configuration after verifying settings.
            </span>
          </div>
        </div>
      )}
      {snapshot?.layout_load_error && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={14} />
            <span>
              FIELD LAYOUT LOAD FAULT — {snapshot.layout_load_error}.
            </span>
          </div>
        </div>
      )}
      {/* Live Server Connection State Banner */}
      {transportMode === 'live' && connectionState !== 'connected' && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconRefresh size={14} />
            <span>
              {connectionState === 'reconnecting'
                ? `Live Server${resolvedServerHost ? ` (${resolvedServerHost})` : ''} connection dropped${
                    lastUpdateAgeMs !== null
                      ? ` (last update ${lastUpdateAgeMs} ms ago)`
                      : ''
                  } — auto-reconnecting with exponential backoff (no page reload needed)…`
                : `Connecting to vision server${resolvedServerHost ? ` (${resolvedServerHost})` : ''}… If running offline without a robot, switch to Recorded Replay mode.`}
            </span>
          </div>
          <button
            type="button"
            className="btn btn-compact"
            onClick={() => onSwitchTransport('replay')}
          >
            Switch to Recorded Replay
          </button>
        </div>
      )}

      {/* Non-flow error toast (e.g. HTTP 423 Locked, 403 Unlock Rejected, or API validation error)
          Positioned out of header document flow so transient errors never resize the camera workspace. */}
      {lastError && !unlockDialogOpen && (
        <div className="global-error-toast" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={14} />
            <span>{lastError}</span>
          </div>
          <button
            type="button"
            className="btn btn-compact"
            onClick={onDismissError}
          >
            Dismiss
          </button>
        </div>
      )}

      <dialog
        ref={unlockDialogRef}
        className="modal-dialog"
        aria-labelledby={unlockTitleId}
      >
        <form onSubmit={(e) => void handleMatchLockDialogSubmit(e)}>
          <div className="modal-header">
            <h2 id={unlockTitleId} className="row-wrap">
              {pendingLockTarget ? <IconLock size={18} /> : <IconUnlock size={18} />}
              <span>
                {pendingLockTarget
                  ? 'Match Lock Token Required'
                  : 'Confirm Match Lock Unlock'}
              </span>
            </h2>
          </div>
          <div className="modal-body">
            <p className="field-hint">
              {pendingLockTarget
                ? 'Enter the Match Lock unlock token to enable Match Lock and lock configuration, calibration, transform, layout, and NetworkTables edits.'
                : dialogRequiresToken
                  ? 'Unlocking Match Lock re-enables live configuration, calibration, transform, layout, and NetworkTables edits. Enter the unlock token to confirm.'
                  : 'Unlocking Match Lock re-enables live configuration, calibration, transform, layout, and NetworkTables edits. Confirm before making changes near a match.'}
            </p>
            {dialogRequiresToken && (
              <div className="field-group">
                <label htmlFor={unlockTokenInputId} className="field-label">
                  Unlock Token
                </label>
                <input
                  id={unlockTokenInputId}
                  type="password"
                  autoComplete="off"
                  className="field-input field-input-mono"
                  value={unlockToken}
                  disabled={lockBusy}
                  autoFocus
                  onChange={(e) => setUnlockToken(e.target.value)}
                />
              </div>
            )}
            {lastError && (
              <div className="alert-banner alert-banner-fault" role="alert">
                <span className="alert-icon">
                  <IconXOctagon size={18} />
                </span>
                <div className="alert-body">
                  <span className="alert-title">Match Lock Change Rejected</span>
                  <p className="alert-detail">{lastError}</p>
                </div>
              </div>
            )}
          </div>
          <div className="modal-footer">
            <button
              type="button"
              className="btn"
              autoFocus={!dialogRequiresToken}
              disabled={lockBusy}
              onClick={() => setUnlockDialogOpen(false)}
            >
              Cancel
            </button>
            <button
              type="submit"
              className={pendingLockTarget ? 'btn btn-primary' : 'btn btn-danger'}
              disabled={
                lockBusy || (dialogRequiresToken && unlockToken.trim().length === 0)
              }
            >
              {pendingLockTarget ? <IconLock size={15} /> : <IconUnlock size={15} />}
              <span>
                {pendingLockTarget
                  ? lockBusy
                    ? 'Locking…'
                    : 'Enable Match Lock'
                  : lockBusy
                    ? 'Unlocking…'
                    : 'Unlock Controls'}
              </span>
            </button>
          </div>
        </form>
      </dialog>
    </header>
  );
}
