import {useEffect, useId, useRef, useState, type FormEvent} from 'react';
import {
  FAULT_SCENARIOS,
  LAYOUT_SHORT_HASH_CHARS,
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
  IconClock,
  IconDownload,
  IconGrid,
  IconLock,
  IconMap,
  IconMoon,
  IconRefresh,
  IconSave,
  IconSliders,
  IconSun,
  IconThermometer,
  IconUnlock,
  IconUpload,
  IconWifi,
  IconWifiOff,
  IconXOctagon,
} from './Icons';

// Header health warning thresholds for inter-camera clock spread and live link silence.
const CLOCK_SPREAD_WARN_MS = 50;
const LINK_SILENCE_WARN_MS = 2000;

export type ActivePage = 'overview' | 'camera' | 'field' | 'recordings';

interface TrustSafetyHeaderProps {
  snapshot: AppSnapshot | null;
  connectionState: ConnectionState;
  transportMode: TransportMode;
  lastUpdateLocalMs: number | null;
  activePage: ActivePage;
  selectedCameraName: string | null;
  lastError: string | null;
  saving: boolean;
  onSelectPage: (page: ActivePage) => void;
  onSwitchTransport: (mode: TransportMode) => void;
  onToggleMatchLock: (
    locked: boolean,
    opts?: {unlockToken?: string; confirm?: boolean},
  ) => Promise<boolean | void>;
  onSaveConfig: () => Promise<void>;
  onExportConfig: () => Promise<void>;
  onOpenImport: () => void;
  onTriggerFault: (scenario: FaultScenarioId) => Promise<void>;
  onDismissError: () => void;
}

type ThemePreference = 'light' | 'dark';

function readStoredTheme(): ThemePreference {
  try {
    const val = localStorage.getItem('vision-color-scheme');
    if (val === 'dark') return 'dark';
  } catch {
    // Ignore storage access errors
  }
  return 'light';
}

function applyThemeToDocument(pref: ThemePreference) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute('content', pref);
  document.documentElement.dataset.theme = pref;
  try {
    localStorage.setItem('vision-color-scheme', pref);
  } catch {
    // ignore
  }
}

export function TrustSafetyHeader({
  snapshot,
  connectionState,
  transportMode,
  lastUpdateLocalMs,
  activePage,
  selectedCameraName,
  lastError,
  saving,
  onSelectPage,
  onSwitchTransport,
  onToggleMatchLock,
  onSaveConfig,
  onExportConfig,
  onOpenImport,
  onTriggerFault,
  onDismissError,
}: TrustSafetyHeaderProps) {
  const faultSelectId = useId();
  const unlockTitleId = useId();
  const unlockTokenInputId = useId();
  const unlockDialogRef = useRef<HTMLDialogElement | null>(null);
  const [themePref, setThemePref] = useState<ThemePreference>(() => readStoredTheme());
  const isDark = themePref === 'dark';
  const [lockBusy, setLockBusy] = useState(false);
  const [unlockDialogOpen, setUnlockDialogOpen] = useState(false);
  const [pendingLockTarget, setPendingLockTarget] = useState(false);
  const [unlockToken, setUnlockToken] = useState('');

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
    if (snapshot.match_lock_unlock_requires_token) {
      onDismissError();
      setUnlockToken('');
      setPendingLockTarget(!snapshot.match_lock);
      setUnlockDialogOpen(true);
      return;
    }
    setLockBusy(true);
    try {
      const ok = await onToggleMatchLock(!snapshot.match_lock);
      if (ok === false) {
        // Server rejected match-lock change (e.g. 403 unlock_token_required on non-loopback)
        setUnlockToken('');
      }
    } finally {
      setLockBusy(false);
    }
  }

  async function handleMatchLockWithTokenSubmit(e: FormEvent) {
    e.preventDefault();
    if (!snapshot || lockBusy) return;
    const token = unlockToken.trim();
    if (!token) return;
    setLockBusy(true);
    try {
      const ok = await onToggleMatchLock(pendingLockTarget, {
        unlockToken: token,
      });
      if (ok !== false) {
        setUnlockToken('');
        setUnlockDialogOpen(false);
      }
    } finally {
      setLockBusy(false);
    }
  }

  const health = snapshot?.system_health;
  const nt4 = snapshot?.nt4;
  const clock = snapshot?.clock_sync;
  const field = snapshot?.field;
  const fieldShortHash =
    field?.layout_hash ||
    (field?.layout_sha256 ? field.layout_sha256.slice(0, LAYOUT_SHORT_HASH_CHARS) : '');
  const fieldFullSha = field?.layout_sha256 || field?.layout_hash || '';
  const fieldVersion = field?.layout_version;
  const isLocked = Boolean(snapshot?.match_lock);
  const unsaved = Boolean(snapshot?.unsaved_changes);
  const activeFault = snapshot?.active_fault_scenario ?? 'none';

  const thermalSev = health ? formatThermalSeverity(health.thermal_state) : 'neutral';
  const clockSev = !clock
    ? 'neutral'
    : !clock.shared_clock || Boolean(clock.warning) || clock.spread_ms > CLOCK_SPREAD_WARN_MS
      ? 'warn'
      : 'ok';

  const nt4ClockWaiting = Boolean(
    nt4?.enabled && nt4?.connected && nt4?.clock_synced === false,
  );
  const nt4Publishing = Boolean(nt4?.connected && nt4?.publishing_active);
  const nt4Sev: 'ok' | 'warn' | 'fault' | 'neutral' = !nt4
    ? 'neutral'
    : !nt4.enabled
      ? 'neutral'
      : nt4ClockWaiting
        ? 'warn'
        : nt4.connected && nt4.publishing_active
          ? 'ok'
          : nt4.connected
            ? 'warn'
            : 'fault';
  const showFaultTester = Boolean(snapshot?.demo_mode) || transportMode === 'replay';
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

  return (
    <header className="trust-header">
      {/* Row 1: Identity, Primary Navigation, Mode Switch, Fault Tester, Theme, Match Lock */}
      <div className="header-top-row">
        <div className="brand-block">
          <span className="brand-mark" aria-hidden="true">AT</span>
          <div>
            <h1 className="brand-title">FRC Vision Console</h1>
          </div>
        </div>

        <nav className="primary-nav" aria-label="Primary">
          <button
            type="button"
            className={`nav-btn ${activePage === 'overview' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'overview' ? 'page' : undefined}
            onClick={() => onSelectPage('overview')}
          >
            <IconGrid size={16} />
            <span>Overview</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'camera' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'camera' ? 'page' : undefined}
            onClick={() => onSelectPage('camera')}
          >
            <IconSliders size={16} />
            <span>Camera{selectedCameraName ? `: ${selectedCameraName}` : ''}</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'field' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'field' ? 'page' : undefined}
            onClick={() => onSelectPage('field')}
          >
            <IconMap size={16} />
            <span>Field &amp; Fusion</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === 'recordings' ? 'nav-btn-active' : ''}`}
            aria-current={activePage === 'recordings' ? 'page' : undefined}
            onClick={() => onSelectPage('recordings')}
          >
            <IconArchive size={16} />
            <span>
              Recordings ({snapshot?.recording.frames_written ?? 0})
            </span>
          </button>
        </nav>

        <div className="header-controls">
          <div
            className="segmented-toggle"
            role="group"
            aria-label="Data source mode"
          >
            <button
              type="button"
              className="seg-btn"
              aria-pressed={transportMode === 'live'}
              onClick={() => onSwitchTransport('live')}
            >
              Live Server
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={transportMode === 'replay'}
              onClick={() => onSwitchTransport('replay')}
            >
              Recorded Replay
            </button>
          </div>

          {showFaultTester && (
            <div className="fault-tester">
              <label htmlFor={faultSelectId}>Fault Test</label>
              <select
                id={faultSelectId}
                className={activeFault !== 'none' ? 'fault-active-select' : undefined}
                value={activeFault}
                disabled={isLocked}
                onChange={(e) =>
                  void onTriggerFault(e.target.value as FaultScenarioId)
                }
              >
                {FAULT_SCENARIOS.map((sc) => (
                  <option key={sc.id} value={sc.id}>
                    {sc.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <button
            type="button"
            className="btn btn-compact"
            onClick={handleToggleTheme}
            aria-label={isDark ? 'Switch to Daylight Arena light theme' : 'Switch to Pit dark theme'}
          >
            {isDark ? <IconSun size={16} /> : <IconMoon size={16} />}
            <span>{isDark ? 'Light' : 'Dark'}</span>
          </button>

          <button
            type="button"
            className="match-lock-btn"
            aria-pressed={isLocked}
            disabled={!snapshot || lockBusy}
            onClick={() => void handleMatchLockClick()}
          >
            {isLocked ? <IconLock size={16} /> : <IconUnlock size={16} />}
            <span>{isLocked ? 'MATCH LOCK: ON' : 'Match Lock: Off'}</span>
          </button>
        </div>
      </div>

      {/* Row 2: Persistent Trust & Safety Strip */}
      <div className="trust-strip" aria-label="System trust and safety telemetry">
        {/* Link Liveness */}
        <div className="trust-cell">
          <span className="trust-cell-label">Link</span>
          <StatusBadge
            severity={linkSev}
            label={
              transportMode === 'replay'
                ? 'SIMULATED REPLAY'
                : connectionState === 'connected'
                  ? 'Connected'
                  : connectionState === 'reconnecting'
                    ? 'Reconnecting'
                    : connectionState === 'connecting'
                      ? 'Connecting'
                      : 'Disconnected'
            }
          />
          {transportMode === 'live' && (
            <span className="trust-cell-mono">
              {lastUpdateAgeMs !== null
                ? `last update ${lastUpdateAgeMs} ms ago`
                : 'awaiting heartbeat'}
            </span>
          )}
        </div>

        {/* Distinct --demo Simulation Indicator */}
        {snapshot?.demo_mode === true && (
          <div className="trust-cell trust-cell-demo">
            <span className="trust-cell-label">Source</span>
            <StatusBadge severity="warn" label="SIMULATED (--demo)" />
          </div>
        )}

        {/* System Health */}
        <div className="trust-cell">
          <IconThermometer size={13} />
          <span className="trust-cell-label">Up</span>
          <span className="trust-cell-mono">
            {health ? formatDuration(health.os_uptime_s) : '—'}
          </span>
          <span className="text-muted" aria-hidden="true">/</span>
          <span className="trust-cell-mono" title="Vision process uptime">
            {health ? formatDuration(health.process_uptime_s) : '—'}
          </span>
          <StatusBadge
            severity={thermalSev}
            label={health ? `${health.thermal_state}` : '—'}
          />
          {health?.rebooted_recently && (
            <StatusBadge severity="fault" label="RECENT REBOOT" />
          )}
        </div>

        {/* NetworkTables 4.1 */}
        <div className="trust-cell">
          {nt4?.connected ? <IconWifi size={15} /> : <IconWifiOff size={15} />}
          <span className="trust-cell-label">NT4</span>
          <StatusBadge
            severity={nt4Sev}
            label={
              !nt4
                ? 'Waiting'
                : !nt4.enabled
                  ? 'Disabled'
                  : nt4ClockWaiting
                    ? 'Wait RTT Sync'
                    : nt4.connected
                      ? nt4Publishing
                        ? 'Publishing'
                        : 'Connected (Not Publishing)'
                      : 'Disconnected'
            }
          />
          <span className="trust-cell-mono">
            {nt4?.resolved_address || '—'}
          </span>
          {nt4 && nt4.team_number > 0 && (
            <span className="badge badge-neutral">Team {nt4.team_number}</span>
          )}
        </div>

        {/* Clock Sync */}
        <div className="trust-cell">
          <IconClock size={15} />
          <span className="trust-cell-label">Clock</span>
          <StatusBadge
            severity={clockSev}
            label={
              !clock
                ? '—'
                : clock.shared_clock
                  ? `Monotonic · ${clock.spread_ms.toFixed(1)} ms`
                  : `Unsynced · ${clock.spread_ms.toFixed(1)} ms`
            }
          />
        </div>

        {/* Field Layout Version & Short Hash */}
        {field && (
          <div
            className="trust-cell"
            title={
              fieldFullSha
                ? `${field.name}${fieldVersion ? ` (v${fieldVersion})` : ''} · SHA-256: ${fieldFullSha}`
                : field.name
            }
          >
            <IconMap size={14} />
            <span className="trust-cell-label">Field</span>
            <span className="trust-cell-mono">
              {fieldVersion ? `v${fieldVersion}` : '—'}
              {fieldShortHash ? ` · ${fieldShortHash}` : ''}
            </span>
          </div>
        )}

        {/* Persistence Bar */}
        <div className="trust-cell trust-cell-persistence">
          {unsaved ? (
            <StatusBadge severity="warn" label="Unsaved changes" />
          ) : (
            <StatusBadge severity="ok" label="Saved" />
          )}
          <button
            type="button"
            className="btn btn-primary btn-trust"
            aria-label="Save configuration to Mac mini"
            disabled={!snapshot || isLocked || saving || !unsaved}
            onClick={() => void onSaveConfig()}
          >
            <IconSave size={13} />
            <span>{saving ? 'Saving…' : 'Save to Mac mini'}</span>
          </button>
          <button
            type="button"
            className="btn btn-trust"
            aria-label="Export configuration JSON"
            disabled={!snapshot}
            onClick={() => void onExportConfig()}
          >
            <IconDownload size={13} />
            <span>Export JSON</span>
          </button>
          <button
            type="button"
            className="btn btn-trust"
            aria-label="Import configuration JSON"
            disabled={!snapshot || isLocked}
            onClick={onOpenImport}
          >
            <IconUpload size={13} />
            <span>Import JSON</span>
          </button>
        </div>
      </div>

      {/* Unmistakable Persistent Simulated Replay / --demo Banners */}
      {transportMode === 'replay' && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={18} />
            <span>
              SIMULATED DATA — RECORDED REPLAY MODE (NOT LIVE ROBOT CAMERAS)
            </span>
          </div>
          <button
            type="button"
            className="btn btn-compact"
            onClick={() => onSwitchTransport('live')}
          >
            Switch to Live Server
          </button>
        </div>
      )}

      {snapshot?.demo_mode === true && transportMode !== 'replay' && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={18} />
            <span>
              SIMULATED (--demo) — Synthetic camera &amp; field telemetry active (NOT live robot hardware)
            </span>
          </div>
        </div>
      )}

      {/* Unmistakable Full-Width Match Lock Banner */}
      {isLocked && (
        <div className="global-banner global-banner-lock" role="status">
          <div className="banner-lead">
            <IconLock size={18} />
            <span>
              MATCH LOCK ACTIVE — All camera configuration, calibration, transform, layout, and NetworkTables edits are locked during match play.
            </span>
          </div>
          <button
            type="button"
            className="btn btn-inverse btn-compact"
            disabled={lockBusy}
            onClick={() => void handleMatchLockClick()}
          >
            <IconUnlock size={15} />
            <span>Unlock Controls</span>
          </button>
        </div>
      )}

      {/* Prominent Mid-Match Reboot Warning Banner */}
      {health?.rebooted_recently && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={18} />
            <span>
              RECENT REBOOT DETECTED — Mac mini OS uptime is {formatDuration(health.os_uptime_s)} (vision process {formatDuration(health.process_uptime_s)}). Confirm cameras, calibration, and NT4 publishing before match start.
            </span>
          </div>
        </div>
      )}

      {/* NT4 Disconnected / Waiting for RTT Clock Sync / Wrong Team Warning Banner */}
      {nt4 &&
        nt4.enabled &&
        (!nt4.connected || !nt4.publishing_active || nt4ClockWaiting || nt4.warning) && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={18} />
            <span>
              {nt4ClockWaiting
                ? `Waiting for NT4 RTT clock sync (${nt4.resolved_address}) — poses are gated until Mac mini <-> roboRIO timestamp offset stabilizes.`
                : `NT4 ${nt4.connected ? 'NOT PUBLISHING' : 'DISCONNECTED'} (${nt4.resolved_address}${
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
            onClick={() => onSelectPage('field')}
          >
            Check NT4 Settings
          </button>
        </div>
      )}

      {/* Startup Config / Layout Load Fault Banners */}
      {snapshot?.config_load_error && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={18} />
            <span>
              CONFIG LOAD FAULT — {snapshot.config_load_error}. Save configuration after verifying settings.
            </span>
          </div>
        </div>
      )}
      {snapshot?.layout_load_error && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={18} />
            <span>
              FIELD LAYOUT LOAD FAULT — {snapshot.layout_load_error}.
            </span>
          </div>
        </div>
      )}
      {snapshot?.config_warnings && snapshot.config_warnings.length > 0 && (
        <div className="global-banner global-banner-warn" role="alert">
          <div className="banner-lead">
            <IconAlertTriangle size={18} />
            <span>
              CONFIG WARNING{snapshot.config_warnings.length > 1 ? 'S' : ''} —{' '}
              {snapshot.config_warnings.join(' · ')}
            </span>
          </div>
        </div>
      )}

      {/* Live Server Connection State Banner */}
      {transportMode === 'live' && connectionState !== 'connected' && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconRefresh size={18} />
            <span>
              {connectionState === 'reconnecting'
                ? `Live Server connection dropped${
                    lastUpdateAgeMs !== null
                      ? ` (last update ${lastUpdateAgeMs} ms ago)`
                      : ''
                  } — auto-reconnecting with exponential backoff (no page reload needed)…`
                : 'Connecting to Mac mini vision server… If running offline without a robot, switch to Recorded Replay mode.'}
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

      {/* Error Toast/Banner (e.g. HTTP 423 Locked, 403 Unlock Rejected, or validation error) */}
      {lastError && !unlockDialogOpen && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconXOctagon size={18} />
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
        <form onSubmit={(e) => void handleMatchLockWithTokenSubmit(e)}>
          <div className="modal-header">
            <h1 id={unlockTitleId} className="row-wrap">
              {pendingLockTarget ? <IconLock size={18} /> : <IconUnlock size={18} />}
              <span>Match Lock Token Required</span>
            </h1>
          </div>
          <div className="modal-body">
            <p className="field-hint">
              {pendingLockTarget
                ? 'Enter the Match Lock unlock token to enable Match Lock and lock configuration, calibration, transform, layout, and NetworkTables edits.'
                : 'Enter the Match Lock unlock token to unlock Match Lock and re-enable configuration and calibration edits.'}
            </p>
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
              disabled={lockBusy}
              onClick={() => setUnlockDialogOpen(false)}
            >
              Cancel
            </button>
            <button
              type="submit"
              className={pendingLockTarget ? 'btn btn-primary' : 'btn btn-danger'}
              disabled={lockBusy || unlockToken.trim().length === 0}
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
