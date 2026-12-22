import type {ReactNode} from 'react';
import {
  isCameraPoseCapable,
  MS_PER_S,
  STALE_FRAME_THRESHOLD_MS,
  type CameraState,
  type PoseTrust,
  type ThermalState,
} from '../types';
import {
  IconAlertTriangle,
  IconSave,
  IconXOctagon,
} from './Icons';

export interface FaultAlertItem {
  id: string;
  severity: 'fault' | 'warn';
  title: string;
  detail: string;
}

const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_HOUR = 3600;
const CM_PER_M = 100;

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.floor(seconds);
  const h = Math.floor(total / SECONDS_PER_HOUR);
  const m = Math.floor((total % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
  const s = total % SECONDS_PER_MINUTE;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  if (m > 0) return `${m}m ${String(s).padStart(2, '0')}s`;
  return `${s}s`;
}

/**
 * Formats live camera/pose age consistently across both React renders and
 * requestAnimationFrame DOM updates so values never flicker between ms and s.
 */
export function formatFrameAge(
  ageMs: number,
  enabled: boolean,
  secondsDecimals = 1,
): string {
  if (!enabled) return 'Paused';
  if (!Number.isFinite(ageMs) || ageMs < 0) return '—';
  const roundedMs = Math.round(ageMs);
  if (roundedMs >= MS_PER_S) {
    return `${(ageMs / MS_PER_S).toFixed(secondsDecimals)} s`;
  }
  return `${roundedMs} ms`;
}

export function formatThermalSeverity(state: ThermalState): 'ok' | 'warn' | 'fault' {
  const norm = state.toLowerCase();
  if (norm === 'nominal') return 'ok';
  if (norm === 'fair') return 'warn';
  return 'fault';
}

export function getPoseTrustDisplay(trust: PoseTrust): {
  label: string;
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
} {
  switch (trust) {
    case 'multi_tag':
      return {label: 'MULTI-TAG', severity: 'ok'};
    case 'single_tag_low_trust':
      return {label: 'SINGLE-TAG LOW TRUST', severity: 'warn'};
    case 'single_tag_rejected':
      return {label: 'SINGLE-TAG REJECTED', severity: 'warn'};
    case 'high_ambiguity':
      return {label: 'HIGH AMBIGUITY', severity: 'warn'};
    case 'uncalibrated':
      return {label: 'UNCALIBRATED', severity: 'fault'};
    case 'no_apriltag':
      return {label: 'ML / NON-POSE', severity: 'neutral'};
    case 'invalid':
    default:
      return {label: 'NO POSE', severity: 'neutral'};
  }
}

export function getCameraStatusDisplay(
  cam: CameraState,
  liveAgeMs: number,
  staleThresholdMs = STALE_FRAME_THRESHOLD_MS,
  videoDelayed = false,
): {
  label: string;
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
} {
  if (!cam.enabled || cam.status === 'disabled') {
    return {label: 'DISABLED', severity: 'neutral'};
  }
  if (cam.persisted_offline) {
    return {label: 'OFFLINE (SAVED)', severity: 'fault'};
  }
  if (cam.os_fault === 'permission_denied') {
    return {label: 'PERMISSION DENIED', severity: 'fault'};
  }
  if (cam.os_fault === 'device_in_use') {
    return {label: 'DEVICE IN USE', severity: 'fault'};
  }
  if (cam.os_fault === 'bus_dropped' || cam.status === 'disconnected') {
    return {label: 'UNPLUGGED', severity: 'fault'};
  }
  if (cam.os_fault === 'open_failed' || cam.status === 'fault') {
    return {label: 'FAULT', severity: 'fault'};
  }
  if (cam.status === 'stale' || (liveAgeMs > staleThresholdMs && !videoDelayed)) {
    return {label: 'STALE / FROZEN', severity: 'fault'};
  }
  if (cam.os_fault === 'unknown' || cam.status === 'unknown') {
    return {label: 'UNKNOWN', severity: 'warn'};
  }
  if (cam.quarantined) {
    return {label: 'QUARANTINED', severity: 'fault'};
  }
  const poseCapable = isCameraPoseCapable(cam);
  if (poseCapable && (cam.extrinsics_valid === false || cam.extrinsics === null)) {
    return {label: 'INVALID EXTRINSICS', severity: 'fault'};
  }
  if (poseCapable && !cam.calibrated_for_resolution) {
    return {label: 'UNCALIBRATED', severity: 'warn'};
  }
  if (
    cam.port_swapped ||
    cam.mode_mismatch ||
    cam.fps_degraded ||
    cam.exposure_ignored ||
    cam.gain_ignored ||
    (cam.latest_result?.unknown_tag_ids.length ?? 0) > 0 ||
    cam.status === 'degraded'
  ) {
    return {label: 'DEGRADED', severity: 'warn'};
  }
  if (videoDelayed) {
    return {label: 'VIDEO DELAYED', severity: 'warn'};
  }
  return {label: 'LIVE', severity: 'ok'};
}

/** Collect all plain-language actionable fault alerts for a single camera. */
export function collectCameraAlerts(
  cam: CameraState,
  liveAgeMs: number,
  fieldName: string,
  staleThresholdMs = STALE_FRAME_THRESHOLD_MS,
  videoDelayed = false,
): FaultAlertItem[] {
  const alerts: FaultAlertItem[] = [];

  if (!cam.enabled || cam.status === 'disabled') {
    alerts.push({
      id: 'disabled',
      severity: 'warn',
      title: 'Camera disabled in software',
      detail: 'Capture and pose contribution are paused without unplugging the USB cable. Re-enable below to resume.',
    });
    return alerts;
  }

  if (cam.os_fault === 'permission_denied') {
    alerts.push({
      id: 'permission_denied',
      severity: 'fault',
      title: 'macOS Camera Permission Denied',
      detail:
        cam.fault_message ||
        'AVFoundation blocked video access. Open macOS System Settings -> Privacy & Security -> Camera and allow vision_server, then restart the vision service.',
    });
  }

  if (cam.os_fault === 'device_in_use') {
    alerts.push({
      id: 'device_in_use',
      severity: 'fault',
      title: 'Camera Device In Use by Another Process',
      detail:
        cam.fault_message ||
        'Another application holds exclusive capture access to this camera. Close competing capture apps or restart the Mac mini.',
    });
  }

  if (cam.persisted_offline) {
    alerts.push({
      id: 'persisted_offline',
      severity: 'fault',
      title: 'Saved Camera Offline — Config Preserved',
      detail: `Saved config & calibration for "${cam.name}" (${cam.stable_key}) are preserved on disk. Plug the camera back in (or click Rescan USB Cameras) to resume, or remove it if permanently retired.`,
    });
  } else if (cam.os_fault === 'bus_dropped' || cam.status === 'disconnected') {
    alerts.push({
      id: 'bus_dropped',
      severity: 'fault',
      title: 'Camera Unplugged / USB Bus Drop',
      detail:
        cam.fault_message ||
        `No signal on ${cam.usb_port || cam.stable_key}. Check USB-C cable strain relief, hub power, and reconnect — the stream recovers automatically.`,
    });
  } else if (cam.os_fault === 'open_failed' || cam.status === 'fault') {
    alerts.push({
      id: 'open_failed',
      severity: 'fault',
      title: 'Camera Failed to Open',
      detail: cam.fault_message || 'Driver failed to open capture stream for this device.',
    });
  } else if (cam.status === 'stale' || (liveAgeMs > staleThresholdMs && !videoDelayed)) {
    alerts.push({
      id: 'stale',
      severity: 'fault',
      title: `Stream Stale / Frozen (${Math.round(liveAgeMs)} ms since last frame)`,
      detail: 'Frames stopped arriving. This camera is excluded from pose fusion until fresh frames resume.',
    });
  } else if (cam.os_fault === 'unknown' || cam.status === 'unknown') {
    alerts.push({
      id: 'unknown_status',
      severity: 'warn',
      title: 'Camera Telemetry Status Unknown',
      detail: 'Camera status or OS fault field is missing from server telemetry. Do not assume the stream is healthy.',
    });
  }

  if (videoDelayed) {
    alerts.push({
      id: 'video_delayed',
      severity: 'warn',
      title: 'Video Preview Delayed',
      detail:
        'Preview frames are reaching this browser late, but the server reports the camera is capturing normally. Close other dashboard tabs or lower stream FPS or scale.',
    });
  }

  if (cam.port_swapped) {
    alerts.push({
      id: 'port_swapped',
      severity: 'warn',
      title: 'USB Port Swap Detected',
      detail: `Camera "${cam.name}" moved to USB port "${cam.usb_port}". Config stayed bound to stable key "${cam.stable_key}", but click Identify to confirm the physical camera matches this mount transform!`,
    });
  }

  if (cam.quarantined) {
    const hasResM =
      typeof cam.quarantine_residual_m === 'number' &&
      Number.isFinite(cam.quarantine_residual_m);
    const hasResDeg =
      typeof cam.quarantine_residual_deg === 'number' &&
      Number.isFinite(cam.quarantine_residual_deg);
    const residualNote =
      hasResM || hasResDeg
        ? ` (residual ${hasResM ? `${(cam.quarantine_residual_m! * CM_PER_M).toFixed(1)} cm` : '—'} / ${hasResDeg ? `${cam.quarantine_residual_deg!.toFixed(1)} deg` : '—'})`
        : '';
    const reasonNote = cam.quarantine_reason ? ` [${cam.quarantine_reason}]` : '';
    alerts.push({
      id: 'quarantined',
      severity: 'fault',
      title: 'BUMPED MOUNT — QUARANTINED',
      detail: `Camera "${cam.name}" was auto-quarantined from pose fusion and NT4 publishing${residualNote}${reasonNote}. Inspect the physical camera mount and re-verify extrinsics before clearing quarantine.`,
    });
  }

  const poseCapable = isCameraPoseCapable(cam);

  if (poseCapable) {
    if (!cam.calibrated_for_resolution) {
      const resKey = `${cam.negotiated_mode.width || cam.requested_mode.width}x${cam.negotiated_mode.height || cam.requested_mode.height}`;
      alerts.push({
        id: 'uncalibrated',
        severity: 'fault',
        title: `No Calibration for Active Resolution (${resKey})`,
        detail: `3D pose estimation is suppressed for "${cam.name}" at ${resKey}. Switch back to a calibrated resolution or run Guided Calibration in the Calibration tab.`,
      });
    } else {
      const resKey = `${cam.negotiated_mode.width || cam.requested_mode.width}x${cam.negotiated_mode.height || cam.requested_mode.height}`;
      const activeCal = cam.calibrations?.[resKey];
      if (
        activeCal &&
        (activeCal.quality_label === 'Unknown' ||
          !Number.isFinite(activeCal.reproj_error_px) ||
          activeCal.reproj_error_px < 0)
      ) {
        alerts.push({
          id: 'calibration_unknown_rms',
          severity: 'warn',
          title: `Imported Calibration RMS Unknown (${resKey})`,
          detail: `The active calibration for "${cam.name}" at ${resKey} was imported without a reprojection RMS error. Verify pose accuracy on a known target before competition.`,
        });
      }
    }

    if (cam.extrinsics_valid === false || cam.extrinsics === null) {
      alerts.push({
        id: 'extrinsics_invalid',
        severity: 'fault',
        title: 'Invalid Saved Camera Extrinsics',
        detail: cam.extrinsics_error
          ? `Invalid saved camera extrinsics (${cam.extrinsics_error}) — pose publishing blocked until fixed in Transform tab.`
          : 'Invalid saved camera extrinsics — pose publishing blocked until fixed in Transform tab.',
      });
    }
  }

  if (cam.mode_mismatch || cam.fps_degraded) {
    alerts.push({
      id: 'mode_mismatch',
      severity: 'warn',
      title: 'Half FPS / Capture Mode Mismatch',
      detail: `Requested ${cam.requested_mode.width}x${cam.requested_mode.height} @ ${cam.requested_mode.fps} fps (${cam.requested_mode.format}), but camera is delivering ${cam.negotiated_mode.width}x${cam.negotiated_mode.height} @ ${cam.actual_fps.toFixed(1)} fps (negotiated ${cam.negotiated_mode.fps} fps ${cam.negotiated_mode.format}). Check USB bandwidth or auto-exposure low-light throttling.`,
    });
  }

  if (cam.exposure_ignored || (!cam.capabilities.manual_exposure_supported && !cam.requested_controls.auto_exposure)) {
    alerts.push({
      id: 'exposure_ignored',
      severity: 'warn',
      title: !cam.capabilities.manual_exposure_supported
        ? 'Manual Exposure Unsupported by macOS AVFoundation'
        : 'Exposure Setting Silently Ignored by Camera',
      detail:
        cam.capabilities.notice ||
        `Requested ${cam.requested_controls.exposure_ms.toFixed(1)} ms manual exposure, but camera reports ${cam.actual_controls.auto_exposure ? 'Auto Exposure' : `${cam.actual_controls.exposure_ms.toFixed(1)} ms`}. Motion blur may occur in bright/fast motion.`,
    });
  }

  const unknownIds = cam.latest_result?.unknown_tag_ids ?? [];
  if (unknownIds.length > 0) {
    alerts.push({
      id: 'unknown_tags',
      severity: 'fault',
      title: `Unknown AprilTags Detected (${unknownIds.map((id) => `#${id}`).join(', ')}) — Wrong Field Layout?`,
      detail: `Tags detected are NOT in the loaded field layout "${fieldName}". Verify the correct FRC field layout is selected in Setup & Testing.`,
    });
  }

  if (cam.latest_result?.pose_trust === 'high_ambiguity') {
    alerts.push({
      id: 'high_ambiguity',
      severity: 'warn',
      title: `High Pose Ambiguity (ratio ${cam.latest_result.pose.ambiguity_ratio.toFixed(2)})`,
      detail: 'Single tag observed at a steep oblique angle; pose can flip between two mirrored solutions. Robot pose estimator should down-weight or wait for a second tag.',
    });
  } else if (cam.latest_result?.pose_trust === 'single_tag_rejected') {
    alerts.push({
      id: 'single_tag_rejected',
      severity: 'warn',
      title: 'Single-Tag Pose Rejected',
      detail: 'Single-tag pose rejection is enabled in Detection settings; waiting for 2+ visible tags.',
    });
    if (cam.latest_result.high_ambiguity_warning) {
      alerts.push({
        id: 'high_ambiguity_warning',
        severity: 'warn',
        title: `High Ambiguity Warning (ratio ${cam.latest_result.pose.ambiguity_ratio.toFixed(2)})`,
        detail: 'Tag observation has elevated IPPE ambiguity near the rejection threshold. Verify camera angle or add a second visible tag for stronger pose stability.',
      });
    }
  } else {
    if (cam.latest_result?.high_ambiguity_warning) {
      alerts.push({
        id: 'high_ambiguity_warning',
        severity: 'warn',
        title: `High Ambiguity Warning (ratio ${cam.latest_result.pose.ambiguity_ratio.toFixed(2)})`,
        detail: 'Tag observation has elevated IPPE ambiguity near the rejection threshold. Verify camera angle or add a second visible tag for stronger pose stability.',
      });
    }
    if (cam.latest_result?.pose_trust === 'single_tag_low_trust') {
      alerts.push({
        id: 'single_tag',
        severity: 'warn',
        title: 'Single-Tag Pose (Low Trust)',
        detail: 'Only one tag contributed to this pose. A second tag can help resolve pose ambiguity.',
      });
    }
  }

  return alerts;
}

// Tag count can change every frame. Keep low trust in the existing telemetry
// slot so the preview stays put, while independent alerts still get banners.
export function getCameraFeedback(
  cam: CameraState,
  liveAgeMs: number,
  fieldName: string,
  staleThresholdMs = STALE_FRAME_THRESHOLD_MS,
  videoDelayed = false,
) {
  const alerts = collectCameraAlerts(
    cam,
    liveAgeMs,
    fieldName,
    staleThresholdMs,
    videoDelayed,
  );
  const singleTag = alerts.find((alert) => alert.id === 'single_tag');
  const trust = getPoseTrustDisplay(cam.latest_result?.pose_trust ?? 'invalid');
  if (!singleTag) return {alerts, poseTrust: {...trust, title: trust.label}};
  return {
    alerts: alerts.filter((alert) => alert !== singleTag),
    poseTrust: {
      severity: singleTag.severity,
      label: 'LOW TRUST',
      title: `${singleTag.title}. ${singleTag.detail}`,
    },
  };
}

export function StatusBadge({
  severity,
  label,
  className,
  title,
}: {
  severity: 'ok' | 'warn' | 'fault' | 'primary' | 'neutral';
  label: ReactNode;
  className?: string;
  title?: string;
}) {
  return (
    <span
      className={
        className ? `badge badge-${severity} ${className}` : `badge badge-${severity}`
      }
      title={title}
    >
      <span className="badge-indicator" aria-hidden="true">
        {(severity === 'ok' || severity === 'neutral' || severity === 'primary') && (
          <span className={`status-dot status-dot-${severity}`} />
        )}
        {severity === 'warn' && <IconAlertTriangle size={12} />}
        {severity === 'fault' && <IconXOctagon size={12} />}
      </span>
      <span className="badge-label">{label}</span>
    </span>
  );
}

export function CameraFaultBanners({
  alerts,
  onClearQuarantine,
  clearQuarantineDisabled = false,
  clearQuarantineBusy = false,
  clearQuarantineDisabledTitle,
}: {
  alerts: FaultAlertItem[];
  onClearQuarantine?: () => Promise<void>;
  clearQuarantineDisabled?: boolean;
  clearQuarantineBusy?: boolean;
  clearQuarantineDisabledTitle?: string;
}) {
  if (alerts.length === 0) return null;
  return (
    <div className="alert-stack" role="alert" aria-live="polite">
      {alerts.map((a) => (
        <div
          key={a.id}
          className={`alert-banner ${
            a.severity === 'fault' ? 'alert-banner-fault' : 'alert-banner-warn'
          }`}
        >
          <span className="alert-icon">
            {a.severity === 'fault' ? (
              <IconXOctagon size={18} />
            ) : (
              <IconAlertTriangle size={18} />
            )}
          </span>
          <div className="alert-body">
            <span className="alert-title">{a.title}</span>
            <p className="alert-detail">{a.detail}</p>
          </div>
          {a.id === 'quarantined' && onClearQuarantine && (
            <button
              type="button"
              className="btn btn-compact btn-danger quarantine-clear-btn"
              disabled={clearQuarantineDisabled || clearQuarantineBusy}
              title={
                clearQuarantineDisabled
                  ? clearQuarantineDisabledTitle ||
                    'Match Lock is active — unlock before clearing camera quarantine'
                  : 'Clear camera quarantine latch and return this camera to pose fusion'
              }
              onClick={() => void onClearQuarantine()}
            >
              {clearQuarantineBusy ? 'Clearing…' : 'Clear Quarantine'}
            </button>
          )}
        </div>
      ))}
    </div>
  );
}

export function UnsavedChangesBanner({
  unsaved,
  disabled,
  saving,
  onSave,
  context,
}: {
  unsaved: boolean;
  disabled: boolean;
  saving: boolean;
  onSave: () => Promise<void>;
  context?: string;
}) {
  if (!unsaved) return null;
  return (
    <div className="alert-banner alert-banner-warn" role="status">
      <span className="alert-icon">
        <IconAlertTriangle size={18} />
      </span>
      <div className="alert-body stack-sm">
        <span className="alert-title">
          Unsaved changes in RAM — Save to Mac mini
        </span>
        <p className="alert-detail">
          {context ||
            'Changes take effect immediately in memory, but will be lost on power cycle until saved to config.json.'}
        </p>
      </div>
      <button
        type="button"
        className="btn btn-primary btn-compact"
        disabled={disabled || saving}
        onClick={() => void onSave()}
      >
        <IconSave size={14} />
        <span>{saving ? 'Saving…' : 'Save to Mac mini'}</span>
      </button>
    </div>
  );
}
