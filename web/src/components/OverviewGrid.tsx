import {useId, useRef, useState} from 'react';
import {CameraThumbnail} from './CameraThumbnail';
import {sourceMode} from './telemetryStatus';
import type {VisionStore} from '../store/visionStore';
import {
  BANDWIDTH_FAULT_RATIO,
  BANDWIDTH_WARN_RATIO,
  DEFAULT_BANDWIDTH_CAP_KBPS,
  FMS_LOW_BW_MAX_FPS,
  FMS_LOW_BW_MAX_WIDTH_PX,
  isCameraConfigured,
  KBPS_PER_MBPS,
  resolveFmsStreamActiveMode,
  resolveRadioBandwidthLimitKbps,
  type AppSnapshot,
  type CameraConfigPatch,
  type CameraRebindResponse,
  type CameraState,
} from '../types';
import {
  getCameraFeedback,
  formatFrameAge,
  getCameraStatusDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconCamera,
  IconCameraOff,
  IconCrosshair,
  IconRefresh,
  IconSliders,
  IconTrash,
} from './Icons';
import {useStabilizedAlerts} from './uiStability';

interface OverviewGridProps {
  snapshot: AppSnapshot;
  store: VisionStore;
  disabled: boolean;
  onSelectCamera: (stableKey: string) => void;
  onUpdateCameraConfig: (stableKey: string, patch: CameraConfigPatch) => Promise<boolean | void>;
  onIdentifyCamera: (stableKey: string) => Promise<void>;
  onRescanCameras: () => Promise<void>;
  onRequestDeleteCamera: (camera: CameraState) => void;
  onClearOfflineCameras?: () => Promise<void>;
  onRebindCamera?: (
    sourceKey: string,
    targetStableKey: string,
    includeCalibrations: boolean,
  ) => Promise<CameraRebindResponse | null>;
  getLastError?: () => string | null;
}

const SHORT_CAMERA_KEY_MAX_CHARS = 18;
const SHORT_CAMERA_KEY_PREFIX_CHARS = 8;
const SHORT_CAMERA_KEY_SUFFIX_CHARS = 8;

export function formatShortCameraKey(stableKey: string): string {
  if (stableKey.length <= SHORT_CAMERA_KEY_MAX_CHARS) {
    return stableKey;
  }
  return `${stableKey.slice(0, SHORT_CAMERA_KEY_PREFIX_CHARS)}…${stableKey.slice(-SHORT_CAMERA_KEY_SUFFIX_CHARS)}`;
}

export function pickDefaultRebindTargetKey(
  liveCameras: readonly CameraState[],
): string {
  const unconfigured = liveCameras.find((c) => !isCameraConfigured(c));
  return unconfigured?.stable_key ?? liveCameras[0]?.stable_key ?? '';
}

export interface SavedCameraConfigBadge {
  label: string;
  severity: 'ok' | 'warn' | 'neutral';
  configured: boolean;
}

export function describeSavedCameraConfig(
  cam: Pick<
    CameraState,
    'extrinsics' | 'extrinsics_valid' | 'calibrations' | 'raw_invalid_extrinsics'
  >,
): SavedCameraConfigBadge {
  const hasCal = Object.keys(cam.calibrations ?? {}).length > 0;
  const hasMount =
    cam.extrinsics_valid === true ||
    (cam.extrinsics_valid !== false && cam.extrinsics !== null);
  if (hasCal && hasMount) {
    return {label: 'Calibrated · Mounted', severity: 'ok', configured: true};
  }
  if (hasCal) {
    return {label: 'Calibrated', severity: 'ok', configured: true};
  }
  if (hasMount) {
    return {label: 'Mounted', severity: 'ok', configured: true};
  }
  if (cam.raw_invalid_extrinsics) {
    return {label: 'Invalid Mount', severity: 'warn', configured: true};
  }
  return {label: 'Unconfigured', severity: 'neutral', configured: false};
}

// Maximum inline alerts displayed per overview card before showing "+N more".
const MAX_CARD_ALERTS_SHOWN = 2;
// Minimum denominator for the field radio bandwidth meter.
const MIN_BANDWIDTH_CAP_KBPS = 1000;
const BANDWIDTH_WARN_PCT = BANDWIDTH_WARN_RATIO * 100;
const BANDWIDTH_FAULT_PCT = BANDWIDTH_FAULT_RATIO * 100;

function CameraOverviewCard({
  camera,
  fieldName,
  store,
  disabled,
  onSelectCamera,
  onToggleEnabled,
  onIdentify,
  source,
}: {
  camera: CameraState;
  fieldName: string;
  store: VisionStore;
  disabled: boolean;
  onSelectCamera: () => void;
  onToggleEnabled: () => void;
  onIdentify: () => void;
  source: ReturnType<typeof sourceMode>;
}) {
  const ageSpanRef = useRef<HTMLSpanElement | null>(null);
  const liveAgeMs = store.computedFrameAgeMs(camera.stable_key);
  const staleThresholdMs = store.staleThresholdMsForCamera(camera.stable_key);
  const videoDelayed = store.isVideoDelayed(camera.stable_key);
  const statusDisp = getCameraStatusDisplay(camera, liveAgeMs, staleThresholdMs, videoDelayed);
  const {alerts, poseTrust} = getCameraFeedback(
    camera,
    liveAgeMs,
    fieldName,
    staleThresholdMs,
    videoDelayed,
  );
  const visibleAlerts = useStabilizedAlerts(alerts, camera.stable_key);
  const hasFault = visibleAlerts.some((a) => a.severity === 'fault');
  const hasWarn = !hasFault && visibleAlerts.length > 0;
  const cardTone = camera.identify_active
    ? 'cam-card cam-card-identify'
    : hasFault
      ? 'cam-card cam-card-fault'
      : hasWarn
        ? 'cam-card cam-card-warn'
        : 'cam-card';

  const modeFlagged = camera.mode_mismatch || camera.fps_degraded;
  const ageFlagged =
    camera.enabled &&
    (camera.status === 'stale' || (liveAgeMs > staleThresholdMs && !videoDelayed));

  return (
    <article className={cardTone} aria-label={`Camera ${camera.name}`}>
      <div className="cam-card-header">
        <div className="cam-card-title-row">
          <div className="cam-card-identity">
            <h3 className="cam-card-name">{camera.name}</h3>
          </div>
          <StatusBadge
            severity={statusDisp.severity === 'ok' && source !== 'Live' ? 'primary' : statusDisp.severity}
            label={statusDisp.severity === 'ok' ? source.toUpperCase() : statusDisp.label}
          />
        </div>
        <div className="cam-card-port" title={camera.stable_key}>
          <span className="camera-port-name">{camera.usb_port || camera.stable_key} · </span>
          {camera.negotiated_mode.width}×{camera.negotiated_mode.height}
          {' · '}{camera.stream.enabled ? `${Math.round(camera.estimated_bitrate_kbps)} kbps` : 'Stream paused'}
        </div>
      </div>

      <div className="cam-thumb-stage">
        <button
          type="button"
          className="cam-thumb-button"
          aria-label={`Open tuning view for ${camera.name}`}
          onClick={onSelectCamera}
        >
          <CameraThumbnail camera={camera} store={store} ageSpanRef={ageSpanRef} />
        </button>
        {visibleAlerts.length > 0 && (
          <div className="viewport-alert-overlay cam-card-alert-overlay">
            <div className="alert-stack">
              {visibleAlerts.slice(0, MAX_CARD_ALERTS_SHOWN).map((alert) => (
                <div
                  key={alert.id}
                  className={`alert-banner ${
                    alert.severity === 'fault' ? 'alert-banner-fault' : 'alert-banner-warn'
                  }`}
                >
                  <span className="alert-icon">
                    <IconAlertTriangle size={14} />
                  </span>
                  <span className="alert-title">{alert.title}</span>
                </div>
              ))}
              {visibleAlerts.length > MAX_CARD_ALERTS_SHOWN && (
                <span className="cam-card-alert-more">
                  +{visibleAlerts.length - MAX_CARD_ALERTS_SHOWN} more alert(s)
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="cam-card-metrics">
        <div className={`metric-cell ${modeFlagged ? 'metric-cell-warn' : ''}`}>
          <span className="metric-label">Frame rate</span>
          <span className="metric-val">
            {camera.enabled ? `${camera.actual_fps.toFixed(1)} fps` : 'Disabled'}
          </span>
          <span
            className="metric-sub"
            title={`Req ${camera.requested_mode.width}x${camera.requested_mode.height}@${camera.requested_mode.fps}${modeFlagged ? ' MISMATCH' : ''}`}
          >
            Req {camera.requested_mode.width}x{camera.requested_mode.height}@{camera.requested_mode.fps}
            {modeFlagged ? ' MISMATCH' : ''}
          </span>
        </div>

        <div className={`metric-cell ${ageFlagged ? 'metric-cell-fault' : ''}`}>
          <span className="metric-label">Latency</span>
          <span className="metric-val">
            {camera.enabled ? `${camera.latency_ms.toFixed(1)} ms` : '—'}
          </span>
          <span className="metric-sub">
            Age:{' '}
            <span ref={ageSpanRef} className="metric-age-val">
              {formatFrameAge(liveAgeMs, camera.enabled, 1)}
            </span>
          </span>
        </div>

        <div className="metric-cell">
          <span className="metric-label">Tags</span>
          <span className="metric-val">{camera.visible_tag_count}</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Pose trust</span>
          <StatusBadge {...poseTrust} />
        </div>
      </div>

      <div className="cam-card-footer">
        <button
          type="button"
          className="btn btn-compact cam-card-action-btn"
          disabled={disabled}
          aria-pressed={camera.enabled}
          aria-label={`${camera.enabled ? 'Enabled' : 'Disabled'}: ${camera.name}`}
          title={camera.enabled ? `Disable ${camera.name}` : `Enable ${camera.name}`}
          onClick={onToggleEnabled}
        >
          {camera.enabled ? <IconCamera size={15} /> : <IconCameraOff size={15} />}
          <span>{camera.enabled ? 'Enabled' : 'Disabled'}</span>
        </button>

        <button
          type="button"
          className="btn btn-compact cam-card-action-btn"
          aria-label={`${camera.identify_active ? 'Identifying…' : 'Identify'} ${camera.name}`}
          onClick={onIdentify}
        >
          <IconCrosshair size={15} />
          <span>{camera.identify_active ? 'Identifying…' : 'Identify'}</span>
        </button>

        <button
          type="button"
          className="btn btn-compact cam-card-tune-btn"
          onClick={onSelectCamera}
        >
          <IconSliders size={14} />
          <span>Tune</span>
        </button>
      </div>
    </article>
  );
}

export function OverviewGrid({
  snapshot,
  store,
  disabled,
  onSelectCamera,
  onUpdateCameraConfig,
  onIdentifyCamera,
  onRescanCameras,
  onRequestDeleteCamera,
  onClearOfflineCameras,
  onRebindCamera,
  getLastError,
}: OverviewGridProps) {
  const headingId = useId();
  const swapSourceId = useId();
  const swapTargetId = useId();
  const swapCalId = useId();
  const [rescanBusy, setRescanBusy] = useState(false);
  const [clearOfflineBusy, setClearOfflineBusy] = useState(false);
  const [disagreementCollapsed, setDisagreementCollapsed] = useState(false);
  const [rebindTargets, setRebindTargets] = useState<Record<string, string>>({});
  const [rebindKeepCal, setRebindKeepCal] = useState<Record<string, boolean>>({});
  const [rebindBusyKey, setRebindBusyKey] = useState<string | null>(null);
  const [rebindFeedback, setRebindFeedback] = useState<{
    tone: 'ok' | 'fault';
    message: string;
  } | null>(null);
  const [swapSourceKey, setSwapSourceKey] = useState('');
  const [swapTargetKey, setSwapTargetKey] = useState('');
  const [swapIncludeCals, setSwapIncludeCals] = useState(true);
  const [swapBusy, setSwapBusy] = useState(false);
  const [swapFeedback, setSwapFeedback] = useState<{
    tone: 'ok' | 'fault';
    message: string;
  } | null>(null);
  const source = sourceMode(snapshot, store.getUiState().transportMode);
  const liveDisagreementAlerts = snapshot.fusion.disagreement_alert
    ? [
        {
          id: 'overview-disagreement',
          title: `Multi-Camera Pose Disagreement (${snapshot.fusion.max_disagreement_m.toFixed(2)} m / ${snapshot.fusion.max_disagreement_deg.toFixed(1)} deg)`,
          detail: `Cameras disagree beyond the ${snapshot.fusion.disagreement_threshold_m.toFixed(2)} m threshold. Check camera mounts, transforms, or swapped USB ports in Field & Fusion view.`,
        },
      ]
    : [];
  const visibleDisagreementAlerts = useStabilizedAlerts(
    liveDisagreementAlerts,
    snapshot.field.name,
  );
  const cameras = snapshot.cameras.filter((c) => !c.persisted_offline);
  const saved = snapshot.cameras.filter((c) => c.persisted_offline);
  const defaultRebindTargetKey = pickDefaultRebindTargetKey(cameras);
  const effectiveSwapA = cameras.some((c) => c.stable_key === swapSourceKey)
    ? swapSourceKey
    : (cameras[0]?.stable_key ?? '');
  const effectiveSwapB =
    cameras.some(
      (c) => c.stable_key === swapTargetKey && c.stable_key !== effectiveSwapA,
    )
      ? swapTargetKey
      : (cameras.find((c) => c.stable_key !== effectiveSwapA)?.stable_key ?? '');
  const enabledCount = cameras.filter((c) => c.enabled).length;
  const healthyCount = cameras.filter(
    (c) =>
      c.enabled &&
      c.os_fault === 'none' &&
      c.status === 'ok' &&
      c.calibrated_for_resolution &&
      (store.isVideoDelayed(c.stable_key) ||
        store.computedFrameAgeMs(c.stable_key) <= store.staleThresholdMsForCamera(c.stable_key)),
  ).length;

  const bwKbps = snapshot.bandwidth_kbps;
  const capKbps = Math.max(
    MIN_BANDWIDTH_CAP_KBPS,
    snapshot.bandwidth_cap_kbps || DEFAULT_BANDWIDTH_CAP_KBPS,
  );
  const radioLimitKbps = resolveRadioBandwidthLimitKbps(snapshot);
  const bwPct = Math.min(100, (bwKbps / capKbps) * 100);
  const bwSeverity =
    bwPct >= BANDWIDTH_FAULT_PCT
      ? 'fault'
      : bwPct >= BANDWIDTH_WARN_PCT
        ? 'warn'
        : 'ok';
  const fmsActiveMode = resolveFmsStreamActiveMode(snapshot);
  const visionCapMbps = (capKbps / KBPS_PER_MBPS).toFixed(1);
  const radioLimitMbps = (radioLimitKbps / KBPS_PER_MBPS).toFixed(1);
  const bwBudgetTooltip = `Vision stream budget: ${visionCapMbps} Mbps (${Math.round(capKbps)} kbps) inside the ${radioLimitMbps} Mbps VH-109 Rule R704(A) radio cap.`;

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Compact Inline Rig Toolbar (~36px) */}
      <div className="overview-toolbar">
        <div className="overview-toolbar-lead">
          <h2 id={headingId} className="overview-toolbar-title">
            Camera Rig
          </h2>
          <span className="overview-toolbar-stat mono">
            <strong>{healthyCount}/{enabledCount}</strong> active
          </span>
          <span className="overview-toolbar-stat overview-toolbar-fusion-stat mono">
            {snapshot.fusion.disagreement_alert ? (
              <StatusBadge severity="fault" label="DISAGREE" />
            ) : (
              <>
                <strong>{snapshot.fusion.contributing_cameras.length}</strong> fused
              </>
            )}
          </span>
          {fmsActiveMode === 'shed' && (
            <StatusBadge
              className="fms-shed-badge"
              severity="warn"
              label="FMS Match — Video Paused"
              title="Browser video encoding is paused during FMS-attached enabled matches; detection and NT4 remain live."
            />
          )}
          {fmsActiveMode === 'low_bw' && (
            <StatusBadge
              className="fms-shed-badge"
              severity="warn"
              label={`FMS Match — Low-BW (${FMS_LOW_BW_MAX_FPS} fps)`}
              title={`Browser video is throttled to compact ${FMS_LOW_BW_MAX_WIDTH_PX}px previews at ≤${FMS_LOW_BW_MAX_FPS} fps during FMS-attached enabled matches; detection and NT4 remain live.`}
            />
          )}
        </div>

        <div className="bandwidth-bar-actions">
          <div className="bandwidth-meter-block" title={bwBudgetTooltip}>
            <span className="bandwidth-label">Bandwidth</span>
            <div
              className="meter-track"
              role="meter"
              aria-label={`Estimated vision stream bandwidth versus ${visionCapMbps} Mbps vision budget (${radioLimitMbps} Mbps VH-109 radio limit)`}
              aria-valuemin={0}
              aria-valuemax={capKbps}
              aria-valuenow={Math.round(bwKbps)}
            >
              <div
                className={`meter-fill ${
                  bwSeverity === 'fault'
                    ? 'meter-fill-fault'
                    : bwSeverity === 'warn'
                      ? 'meter-fill-warn'
                      : ''
                }`}
                style={{inlineSize: `${bwPct.toFixed(1)}%`}}
              />
            </div>
            <StatusBadge
              className="bandwidth-badge"
              severity={bwSeverity}
              label={`${Math.round(bwKbps)} / ${Math.round(capKbps)} kbps`}
              title={bwBudgetTooltip}
            />
          </div>

          <button
            type="button"
            className="btn btn-compact"
            disabled={disabled || rescanBusy}
            onClick={async () => {
              setRescanBusy(true);
              try {
                await onRescanCameras();
              } finally {
                setRescanBusy(false);
              }
            }}
          >
            <IconRefresh size={14} />
            <span>{rescanBusy ? 'Rescanning…' : 'Rescan USB Cameras'}</span>
          </button>
        </div>
      </div>

      <div className="overview-grid-stage">
        {visibleDisagreementAlerts.length > 0 && (
          <div
            className="viewport-alert-overlay overview-alert-overlay"
            data-collapsed={disagreementCollapsed}
          >
            {disagreementCollapsed ? (
              <button
                type="button"
                className="viewport-alert-pill viewport-alert-pill-fault"
                aria-expanded={false}
                onClick={() => setDisagreementCollapsed(false)}
              >
                <IconAlertTriangle size={14} />
                <span>Pose Disagreement</span>
              </button>
            ) : (
              <div className="viewport-alert-sheet">
                <div className="alert-stack" role="alert" aria-live="polite">
                  {visibleDisagreementAlerts.map((alert) => (
                    <div key={alert.id} className="alert-banner alert-banner-fault">
                      <span className="alert-icon">
                        <IconAlertTriangle size={18} />
                      </span>
                      <div className="alert-body">
                        <span className="alert-title">{alert.title}</span>
                        <p className="alert-detail">{alert.detail}</p>
                      </div>
                    </div>
                  ))}
                </div>
                <button
                  type="button"
                  className="btn btn-compact viewport-alert-collapse-btn"
                  aria-expanded={true}
                  aria-label="Hide disagreement alert banner"
                  title="Collapse alert to a compact corner pill"
                  onClick={() => setDisagreementCollapsed(true)}
                >
                  Hide
                </button>
              </div>
            )}
          </div>
        )}

        {cameras.length === 0 ? (
          <div className="empty-state">
            <IconCameraOff size={28} />
            <p>
              <strong>No cameras detected on this Mac mini.</strong>
            </p>
            <p>
              Plug in USB cameras or switch to <strong>Recorded Replay</strong> in <strong>Setup &amp; Testing</strong> to test the multi-camera dashboard offline.
            </p>
          </div>
        ) : (
          <div className="overview-grid">
            {cameras.map((cam) => (
              <CameraOverviewCard
                key={cam.stable_key}
                camera={cam}
                fieldName={snapshot.field.name}
                store={store}
                disabled={disabled}
                onSelectCamera={() => onSelectCamera(cam.stable_key)}
                onToggleEnabled={() =>
                  void onUpdateCameraConfig(cam.stable_key, {enabled: !cam.enabled})
                }
                onIdentify={() => void onIdentifyCamera(cam.stable_key)}
                source={source}
              />
            ))}
          </div>
        )}
      </div>
      {saved.length > 0 && (
        <details className="saved-cameras saved-offline-drawer panel-disclosure">
          <summary>Saved cameras · {saved.length} offline</summary>
          <div className="row-between saved-cameras-toolbar">
            <span className="field-hint">
              Offline saved entries preserved on disk. Reconnect USB, move onto a new live port, or clear unused ports.
            </span>
            <button
              type="button"
              className="btn btn-compact btn-danger saved-cameras-clear-btn"
              disabled={disabled || clearOfflineBusy || !onClearOfflineCameras}
              onClick={async () => {
                if (!onClearOfflineCameras || disabled || clearOfflineBusy) return;
                setClearOfflineBusy(true);
                try {
                  await onClearOfflineCameras();
                } finally {
                  setClearOfflineBusy(false);
                }
              }}
            >
              <IconTrash size={14} />
              <span>{clearOfflineBusy ? 'Clearing…' : 'Clear All Offline'}</span>
            </button>
          </div>
          {saved.map((cam) => {
            const cfgBadge = describeSavedCameraConfig(cam);
            const selectedTarget = rebindTargets[cam.stable_key];
            const effectiveTarget = cameras.some(
              (live) => live.stable_key === selectedTarget,
            )
              ? selectedTarget
              : defaultRebindTargetKey;
            const keepCals = rebindKeepCal[cam.stable_key] ?? true;
            const rowBusy = rebindBusyKey === cam.stable_key;
            return (
              <div key={cam.stable_key} className="saved-camera">
                <div className="row-between saved-camera-top">
                  <div className="saved-camera-meta">
                    <div className="row-wrap saved-camera-title-row">
                      <strong>{cam.name}</strong>
                      <StatusBadge
                        className="saved-camera-config-chip"
                        severity={cfgBadge.severity}
                        label={cfgBadge.label}
                      />
                    </div>
                    <div className="field-hint mono">
                      {cam.stable_key}
                      {cam.hardware_id ? ` · ${cam.hardware_id}` : ''}
                    </div>
                  </div>
                  <div className="row-wrap">
                    <button
                      type="button"
                      className="btn btn-compact"
                      onClick={() => onSelectCamera(cam.stable_key)}
                    >
                      Inspect
                    </button>
                    <button
                      type="button"
                      className="btn btn-compact btn-danger"
                      aria-label={`Remove saved camera ${cam.name}`}
                      disabled={disabled || clearOfflineBusy || rebindBusyKey !== null}
                      onClick={() => onRequestDeleteCamera(cam)}
                    >
                      <IconTrash size={15} /> Remove Saved Camera
                    </button>
                  </div>
                </div>
                {cameras.length > 0 && (
                  <div className="saved-camera-rebind-row">
                    <span className="field-label saved-camera-rebind-label">
                      Move Config to Live Bus
                    </span>
                    <select
                      name="rebind_target_key"
                      aria-label={`Target live USB camera for ${cam.name}`}
                      className="field-select saved-camera-rebind-select mono"
                      value={effectiveTarget}
                      disabled={disabled || rebindBusyKey !== null}
                      onChange={(e) =>
                        setRebindTargets((prev) => ({
                          ...prev,
                          [cam.stable_key]: e.target.value,
                        }))
                      }
                    >
                      {cameras.map((live) => (
                        <option key={live.stable_key} value={live.stable_key}>
                          {`${live.name} · ${formatShortCameraKey(live.stable_key)}`}
                        </option>
                      ))}
                    </select>
                    <label
                      className="check-label saved-camera-rebind-check"
                      title="Keep saved lens calibration when moving the same camera to a new USB port. Uncheck if using a different spare lens."
                    >
                      <input
                        type="checkbox"
                        name="rebind_keep_calibrations"
                        checked={keepCals}
                        disabled={disabled || rebindBusyKey !== null}
                        onChange={(e) =>
                          setRebindKeepCal((prev) => ({
                            ...prev,
                            [cam.stable_key]: e.target.checked,
                          }))
                        }
                      />
                      <span>Keep calibrations</span>
                    </label>
                    <button
                      type="button"
                      className="btn btn-compact btn-primary saved-camera-rebind-btn"
                      disabled={disabled || rebindBusyKey !== null || !effectiveTarget}
                      title={
                        disabled
                          ? 'Match Lock is ON — unlock to move saved camera configs.'
                          : `Move ${cam.name} configuration onto the selected live USB bus.`
                      }
                      onClick={async () => {
                        if (!onRebindCamera || !effectiveTarget || disabled) return;
                        setRebindBusyKey(cam.stable_key);
                        setRebindFeedback(null);
                        try {
                          const res = await onRebindCamera(
                            cam.stable_key,
                            effectiveTarget,
                            keepCals,
                          );
                          if (res?.ok) {
                            const calNote = keepCals
                              ? ` (${res.calibrations_copied ?? 0} calibration${(res.calibrations_copied ?? 0) === 1 ? '' : 's'} kept)`
                              : ' (calibrations unchanged)';
                            setRebindFeedback({
                              tone: 'ok',
                              message: `Moved ${res.camera_name || cam.name} onto ${formatShortCameraKey(res.target_stable_key)}${calNote}.`,
                            });
                          } else {
                            setRebindFeedback({
                              tone: 'fault',
                              message:
                                getLastError?.() ||
                                `Failed to move ${cam.name} onto live USB bus.`,
                            });
                          }
                        } catch (err) {
                          setRebindFeedback({
                            tone: 'fault',
                            message:
                              err instanceof Error
                                ? err.message
                                : `Failed to move ${cam.name} onto live USB bus.`,
                          });
                        } finally {
                          setRebindBusyKey(null);
                        }
                      }}
                    >
                      <span>{rowBusy ? 'Moving…' : 'Move Config'}</span>
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </details>
      )}
      {cameras.length >= 2 && (
        <details className="saved-cameras saved-offline-drawer panel-disclosure swap-cameras-drawer">
          <summary>Swap USB Ports · {cameras.length} live cameras</summary>
          <div className="swap-cameras-body">
            <span className="field-hint">
              Swap logical camera names, transforms, controls, and calibrations between two live USB bus IDs when identical cameras were plugged into swapped ports.
            </span>
            <div className="swap-cameras-controls">
              <div className="swap-camera-select-group">
                <label htmlFor={swapSourceId} className="field-label">
                  Camera A
                </label>
                <select
                  id={swapSourceId}
                  name="swap_source_key"
                  className="field-select saved-camera-rebind-select mono"
                  value={effectiveSwapA}
                  disabled={disabled || swapBusy}
                  onChange={(e) => {
                    const nextA = e.target.value;
                    setSwapSourceKey(nextA);
                    if (nextA === effectiveSwapB) {
                      const alt = cameras.find((c) => c.stable_key !== nextA);
                      if (alt) setSwapTargetKey(alt.stable_key);
                    }
                  }}
                >
                  {cameras.map((live) => (
                    <option key={live.stable_key} value={live.stable_key}>
                      {`${live.name} · ${formatShortCameraKey(live.stable_key)}`}
                    </option>
                  ))}
                </select>
              </div>
              <div className="swap-camera-select-group">
                <label htmlFor={swapTargetId} className="field-label">
                  Camera B
                </label>
                <select
                  id={swapTargetId}
                  name="swap_target_key"
                  className="field-select saved-camera-rebind-select mono"
                  value={effectiveSwapB}
                  disabled={disabled || swapBusy}
                  onChange={(e) => setSwapTargetKey(e.target.value)}
                >
                  {cameras
                    .filter((live) => live.stable_key !== effectiveSwapA)
                    .map((live) => (
                      <option key={live.stable_key} value={live.stable_key}>
                        {`${live.name} · ${formatShortCameraKey(live.stable_key)}`}
                      </option>
                    ))}
                </select>
              </div>
              <label
                htmlFor={swapCalId}
                className="check-label saved-camera-rebind-check"
                title="Swap saved lens calibrations along with camera names and mounting transforms. Uncheck if each physical lens stays calibrated on its current USB port."
              >
                <input
                  id={swapCalId}
                  type="checkbox"
                  name="swap_include_calibrations"
                  checked={swapIncludeCals}
                  disabled={disabled || swapBusy}
                  onChange={(e) => setSwapIncludeCals(e.target.checked)}
                />
                <span>Swap calibrations</span>
              </label>
              <button
                type="button"
                className="btn btn-compact btn-primary saved-camera-rebind-btn"
                disabled={
                  disabled ||
                  swapBusy ||
                  !effectiveSwapA ||
                  !effectiveSwapB ||
                  effectiveSwapA === effectiveSwapB
                }
                title={
                  disabled
                    ? 'Match Lock is ON — unlock to swap live camera USB ports.'
                    : 'Swap saved names, transforms, controls, and calibrations between Camera A and Camera B.'
                }
                onClick={async () => {
                  if (
                    !onRebindCamera ||
                    disabled ||
                    !effectiveSwapA ||
                    !effectiveSwapB ||
                    effectiveSwapA === effectiveSwapB
                  ) {
                    return;
                  }
                  setSwapBusy(true);
                  setSwapFeedback(null);
                  try {
                    const res = await onRebindCamera(
                      effectiveSwapA,
                      effectiveSwapB,
                      swapIncludeCals,
                    );
                    if (res?.ok) {
                      setSwapFeedback({
                        tone: 'ok',
                        message: `Swapped ${res.source_camera_name || 'Camera A'} ↔ ${res.target_camera_name || 'Camera B'} across USB ports${swapIncludeCals ? ' (calibrations swapped)' : ' (calibrations kept on bus)'}.`,
                      });
                    } else {
                      setSwapFeedback({
                        tone: 'fault',
                        message:
                          getLastError?.() ||
                          'Failed to swap live camera configurations.',
                      });
                    }
                  } catch (err) {
                    setSwapFeedback({
                      tone: 'fault',
                      message:
                        err instanceof Error
                          ? err.message
                          : 'Failed to swap live camera configurations.',
                    });
                  } finally {
                    setSwapBusy(false);
                  }
                }}
              >
                <span>{swapBusy ? 'Swapping…' : 'Swap Configs'}</span>
              </button>
            </div>
            <div className="rebind-feedback-slot" role="status" aria-live="polite">
              {swapFeedback && (
                <span
                  className={
                    swapFeedback.tone === 'fault'
                      ? 'field-hint rebind-feedback-fault'
                      : 'field-hint rebind-feedback-ok'
                  }
                >
                  {swapFeedback.message}
                </span>
              )}
            </div>
          </div>
        </details>
      )}
      <div className="rebind-feedback-slot" role="status" aria-live="polite">
        {rebindFeedback && (
          <span
            className={
              rebindFeedback.tone === 'fault'
                ? 'field-hint rebind-feedback-fault'
                : 'field-hint rebind-feedback-ok'
            }
          >
            {rebindFeedback.message}
          </span>
        )}
      </div>
    </section>
  );
}
