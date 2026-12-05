import {useEffect, useId, useState} from 'react';
import {
  FAULT_SCENARIOS,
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

export type ActivePage = 'overview' | 'camera' | 'field' | 'recordings';

interface TrustSafetyHeaderProps {
  snapshot: AppSnapshot | null;
  connectionState: ConnectionState;
  transportMode: TransportMode;
  activePage: ActivePage;
  selectedCameraName: string | null;
  lastError: string | null;
  saving: boolean;
  onSelectPage: (page: ActivePage) => void;
  onSwitchTransport: (mode: TransportMode) => void;
  onToggleMatchLock: (locked: boolean) => Promise<void>;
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
  const [themePref, setThemePref] = useState<ThemePreference>(() => readStoredTheme());
  const isDark = themePref === 'dark';
  const [lockBusy, setLockBusy] = useState(false);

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

  function handleToggleTheme() {
    const nextPref: ThemePreference = isDark ? 'light' : 'dark';
    setThemePref(nextPref);
    applyThemeToDocument(nextPref);
  }

  async function handleMatchLockClick() {
    if (!snapshot || lockBusy) return;
    setLockBusy(true);
    try {
      await onToggleMatchLock(!snapshot.match_lock);
    } finally {
      setLockBusy(false);
    }
  }

  const health = snapshot?.system_health;
  const nt4 = snapshot?.nt4;
  const clock = snapshot?.clock_sync;
  const isLocked = Boolean(snapshot?.match_lock);
  const unsaved = Boolean(snapshot?.unsaved_changes);
  const activeFault = snapshot?.active_fault_scenario ?? 'none';

  const thermalSev = health ? formatThermalSeverity(health.thermal_state) : 'neutral';
  const clockSev = !clock
    ? 'neutral'
    : !clock.shared_clock || Boolean(clock.warning) || clock.spread_ms > 50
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

      {/* Live Server Connection State Banner */}
      {transportMode === 'live' && connectionState !== 'connected' && (
        <div className="global-banner global-banner-fault" role="alert">
          <div className="banner-lead">
            <IconRefresh size={18} />
            <span>
              {connectionState === 'reconnecting'
                ? 'Live Server connection dropped — auto-reconnecting with exponential backoff (no page reload needed)…'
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

      {/* Error Toast/Banner (e.g. HTTP 423 Locked or validation error) */}
      {lastError && (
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
    </header>
  );
}
