import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import {
  CameraFaultBanners,
  collectCameraAlerts,
  formatFrameAge,
  getCameraFeedback,
  getCameraStatusDisplay,
  getPoseTrustDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import type {CameraState} from '../types';

function makeCamera(overrides: Partial<CameraState> = {}): CameraState {
  return {
    stable_key: 'cam-0',
    camera_id: 0,
    name: 'front',
    usb_port: 'usb-1',
    device_id: 'dev-1',
    enabled: true,
    status: 'ok',
    os_fault: 'none',
    fault_message: '',
    port_swapped: false,
    identify_active: false,
    identify_remaining_ms: 0,
    active_backend: 'gpu-metal-dense',
    requested_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 1.8,
    frame_age_ms: 15,
    estimated_bitrate_kbps: 0,
    frames_captured: 100,
    frames_processed: 100,
    frames_dropped: 0,
    visible_tag_count: 1,
    requested_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    capabilities: {
      manual_exposure_supported: true,
      manual_gain_supported: true,
      min_exposure_ms: 0.1,
      max_exposure_ms: 100,
      min_gain: 0,
      max_gain: 100,
      notice: '',
    },
    exposure_ignored: false,
    gain_ignored: false,
    calibrated_for_resolution: true,
    active_calibration_key: '1280x720',
    calibrations: {},
    calibration_session: {
      active: false,
      resolution_key: '1280x720',
      samples_captured: 0,
      min_samples: 10,
      coverage_grid: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 0, mid: 0, far: 0},
      skew_diversity_ok: false,
      ready_to_solve: false,
      guidance: '',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
    },
    extrinsics: {
      x_m: 0,
      y_m: 0,
      z_m: 0.5,
      roll_rad: 0,
      pitch_rad: 0,
      yaw_rad: 0,
      roll_deg: 0,
      pitch_deg: 0,
      yaw_deg: 0,
    },
    detector: {
      backend: 'auto',
      family: 'tag36h11',
      quad_decimate: 1,
      quad_sigma: 0,
      cpu_threads: 2,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: false,
      max_hamming: 1,
      min_decision_margin: 20,
      min_tag_px: 10,
      gpu_pipeline_mode: 'dense',
      gpu_roi_mode: 'auto_tile',
    },
    stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    latest_result: null,
    ...overrides,
  };
}

describe('CameraFaultBanners paused-stream & unknown-status trust signals', () => {
  it('flags STALE / FROZEN even when video stream is paused (stream.enabled === false)', () => {
    const cam = makeCamera({
      status: 'stale',
      frame_age_ms: 4000,
      stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    });

    expect(getCameraStatusDisplay(cam, 4000)).toEqual({
      label: 'STALE / FROZEN',
      severity: 'fault',
    });

    const alerts = collectCameraAlerts(cam, 4000, '2026 FRC Rebuilt Welded');
    expect(alerts.some((a) => a.id === 'stale' && a.severity === 'fault')).toBe(true);
  });

  it('flags STALE / FROZEN when liveAgeMs > 500 with paused stream even if status string is ok', () => {
    const cam = makeCamera({
      status: 'ok',
      stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    });

    expect(getCameraStatusDisplay(cam, 650)).toEqual({
      label: 'STALE / FROZEN',
      severity: 'fault',
    });
    expect(collectCameraAlerts(cam, 650, 'Field').some((a) => a.id === 'stale')).toBe(true);
    // Late video from a server-verified camera is a warning, never a stale fault.
    const delayed = collectCameraAlerts(cam, 650, 'Field', undefined, true);
    expect(delayed.some((a) => a.id === 'stale')).toBe(false);
    expect(delayed.find((a) => a.id === 'video_delayed')?.severity).toBe('warn');
  });

  it('shows LIVE when stream is paused and fresh', () => {
    const cam = makeCamera({
      status: 'ok',
      stream: {enabled: false, max_fps: 15, scale: 0.5, quality: 72},
    });
    expect(getCameraStatusDisplay(cam, 25)).toEqual({
      label: 'LIVE',
      severity: 'ok',
    });
  });

  it('never shows LIVE when status or os_fault is unknown', () => {
    const cam = makeCamera({status: 'unknown', os_fault: 'unknown'});
    expect(getCameraStatusDisplay(cam, 20)).toEqual({
      label: 'UNKNOWN',
      severity: 'warn',
    });
    expect(collectCameraAlerts(cam, 20, 'Field').some((a) => a.id === 'unknown_status')).toBe(
      true,
    );
  });

  it('surfaces high_ambiguity_warning while preserving single_tag_low_trust PoseTrust', () => {
    const cam = makeCamera({
      status: 'ok',
      latest_result: {
        camera_id: 0,
        camera_name: 'front',
        sequence: 12,
        capture_ns: 1000,
        frame_age_ms: 15,
        process_us: 1000,
        gpu_us: 500,
        width: 1280,
        height: 720,
        backend: 'cpu',
        tracked_with_esm: false,
        success: true,
        error: '',
        calibrated_for_resolution: true,
        unknown_tag_ids: [],
        is_single_tag: true,
        pose_trust: 'single_tag_low_trust',
        high_ambiguity_warning: true,
        tags: [],
        objects: [],
        pose: {
          valid: true,
          timestamp_ns: 1000,
          x_m: 1,
          y_m: 1,
          z_m: 0,
          yaw_rad: 0,
          qw: 1,
          qx: 0,
          qy: 0,
          qz: 0,
          x_std_m: 0.1,
          y_std_m: 0.1,
          yaw_std_rad: 0.05,
          reproj_rms_px: 0.3,
          ambiguity_ratio: 0.18,
          tag_count: 1,
          rejected_tag_count: 0,
          used_imu_prior: false,
        },
      },
    });
    const alerts = collectCameraAlerts(cam, 15, 'Field');
    expect(alerts.some((a) => a.id === 'high_ambiguity_warning')).toBe(true);
    expect(alerts.some((a) => a.id === 'single_tag')).toBe(true);
  });

  it('surfaces fault alert and INVALID EXTRINSICS status when extrinsics_valid is false', () => {
    const invalidCam = makeCamera({status: 'ok', extrinsics_valid: false});
    expect(getCameraStatusDisplay(invalidCam, 15)).toEqual({
      label: 'INVALID EXTRINSICS',
      severity: 'fault',
    });
    const alerts = collectCameraAlerts(invalidCam, 15, 'Field');
    const extAlert = alerts.find((a) => a.id === 'extrinsics_invalid');
    expect(extAlert).toBeDefined();
    expect(extAlert?.severity).toBe('fault');
    expect(extAlert?.detail).toContain(
      'Invalid saved camera extrinsics — pose publishing blocked until fixed in Transform tab.',
    );

    const validCam = makeCamera({status: 'ok', extrinsics_valid: true});
    expect(getCameraStatusDisplay(validCam, 15)).toEqual({
      label: 'LIVE',
      severity: 'ok',
    });
    expect(
      collectCameraAlerts(validCam, 15, 'Field').some((a) => a.id === 'extrinsics_invalid'),
    ).toBe(false);

    const nullCam = makeCamera({
      status: 'ok',
      extrinsics: null,
      extrinsics_error: 'extrinsics.x_m out of range',
    });
    expect(getCameraStatusDisplay(nullCam, 15)).toEqual({
      label: 'INVALID EXTRINSICS',
      severity: 'fault',
    });
    const nullAlert = collectCameraAlerts(nullCam, 15, 'Field').find(
      (a) => a.id === 'extrinsics_invalid',
    );
    expect(nullAlert?.detail).toContain('extrinsics.x_m out of range');
  });

  it('surfaces a warning alert when the active calibration has Unknown RMS and stays quiet for Good/Fair', () => {
    const unknownCalCam = makeCamera({
      status: 'ok',
      calibrated_for_resolution: true,
      calibrations: {
        '1280x720': {
          width: 1280,
          height: 720,
          distortion_model: 'brown_conrady',
          fx: 800,
          fy: 800,
          cx: 640,
          cy: 360,
          reproj_error_px: -1,
          quality_label: 'Unknown',
          timestamp_iso: '2026-12-08T00:00:00Z',
          imported: true,
        },
      },
    });
    const alerts = collectCameraAlerts(unknownCalCam, 15, 'Field');
    const warn = alerts.find((a) => a.id === 'calibration_unknown_rms');
    expect(warn).toBeDefined();
    expect(warn?.severity).toBe('warn');
    expect(warn?.title).toContain('Unknown');

    const goodCalCam = makeCamera({
      status: 'ok',
      calibrated_for_resolution: true,
      calibrations: {
        '1280x720': {
          width: 1280,
          height: 720,
          distortion_model: 'brown_conrady',
          fx: 800,
          fy: 800,
          cx: 640,
          cy: 360,
          reproj_error_px: 0.22,
          quality_label: 'Good',
          timestamp_iso: '2026-12-08T00:00:00Z',
        },
      },
    });
    expect(
      collectCameraAlerts(goodCalCam, 15, 'Field').some(
        (a) => a.id === 'calibration_unknown_rms',
      ),
    ).toBe(false);
  });

  it('formats frame age consistently across sub-second ms, rounding boundaries, seconds, disabled, and invalid values', () => {
    expect(formatFrameAge(14, false, 1)).toBe('Paused');
    expect(formatFrameAge(14, false, 2)).toBe('Paused');
    expect(formatFrameAge(Number.NaN, true, 1)).toBe('—');
    expect(formatFrameAge(-5, true, 1)).toBe('—');
    expect(formatFrameAge(0, true, 1)).toBe('0 ms');
    expect(formatFrameAge(14.4, true, 1)).toBe('14 ms');
    expect(formatFrameAge(999.4, true, 1)).toBe('999 ms');
    // Rounding boundary: 999.6 ms must promote to seconds instead of displaying 1000 ms.
    expect(formatFrameAge(999.6, true, 1)).toBe('1.0 s');
    expect(formatFrameAge(999.6, true, 2)).toBe('1.00 s');
    expect(formatFrameAge(2450, true, 1)).toBe('2.5 s');
    expect(formatFrameAge(2450, true, 2)).toBe('2.45 s');
  });

  it('renders calm quiet-dot StatusBadge for nominal ok states and icon-backed badges for warn/fault', () => {
    const okHtml = renderToStaticMarkup(
      createElement(StatusBadge, {severity: 'ok', label: 'LIVE'}),
    );
    expect(okHtml).toContain('badge badge-ok');
    expect(okHtml).toContain('status-dot status-dot-ok');
    expect(okHtml).toContain('LIVE');
    expect(okHtml).not.toContain('<svg');

    const warnHtml = renderToStaticMarkup(
      createElement(StatusBadge, {severity: 'warn', label: 'DEGRADED'}),
    );
    expect(warnHtml).toContain('badge badge-warn');
    expect(warnHtml).toContain('<svg');
    expect(warnHtml).toContain('DEGRADED');

    const faultHtml = renderToStaticMarkup(
      createElement(StatusBadge, {severity: 'fault', label: 'STALE / FROZEN'}),
    );
    expect(faultHtml).toContain('badge badge-fault');
    expect(faultHtml).toContain('<svg');
    expect(faultHtml).toContain('STALE / FROZEN');
  });

  it('displays ML / NON-POSE neutral badge for pose_trust=no_apriltag and suppresses extrinsics/calibration faults when pose_capable is false', () => {
    expect(getPoseTrustDisplay('no_apriltag')).toEqual({
      label: 'ML / NON-POSE',
      severity: 'neutral',
    });

    const mlOnlyCam = makeCamera({
      status: 'ok',
      pose_capable: false,
      calibrated_for_resolution: false,
      extrinsics: null,
      extrinsics_valid: false,
      pipeline_stages: [
        {
          id: 'ml_object',
          kind: 'ml_object',
          enabled: true,
          execution_mode: 'sync',
          max_result_age_ms: 1000,
          config: {runtime: 'coreml'},
        },
      ],
    });
    expect(getCameraStatusDisplay(mlOnlyCam, 15)).toEqual({
      label: 'LIVE',
      severity: 'ok',
    });
    const alerts = collectCameraAlerts(mlOnlyCam, 15, 'Field');
    expect(alerts.some((a) => a.id === 'uncalibrated')).toBe(false);
    expect(alerts.some((a) => a.id === 'extrinsics_invalid')).toBe(false);

    // Hardware/stream faults MUST still fire on non-pose cameras!
    const staleMlCam = makeCamera({
      ...mlOnlyCam,
      status: 'stale',
      frame_age_ms: 900,
    });
    expect(getCameraStatusDisplay(staleMlCam, 900)).toEqual({
      label: 'STALE / FROZEN',
      severity: 'fault',
    });
    expect(collectCameraAlerts(staleMlCam, 900, 'Field').some((a) => a.id === 'stale')).toBe(
      true,
    );
  });

  it('displays SINGLE-TAG REJECTED warning badge and alert in getPoseTrustDisplay and getCameraFeedback', () => {
    expect(getPoseTrustDisplay('single_tag_rejected')).toEqual({
      label: 'SINGLE-TAG REJECTED',
      severity: 'warn',
    });

    const rejectedCam = makeCamera({
      status: 'ok',
      latest_result: {
        camera_id: 0,
        camera_name: 'front',
        sequence: 20,
        capture_ns: 2000,
        frame_age_ms: 14,
        process_us: 1200,
        gpu_us: 600,
        width: 1280,
        height: 720,
        backend: 'gpu-metal-dense',
        tracked_with_esm: false,
        success: true,
        error: '',
        calibrated_for_resolution: true,
        unknown_tag_ids: [],
        is_single_tag: true,
        pose_trust: 'single_tag_rejected',
        high_ambiguity_warning: false,
        tags: [],
        objects: [],
        pose: {
          valid: false,
          timestamp_ns: 2000,
          x_m: 0,
          y_m: 0,
          z_m: 0,
          yaw_rad: 0,
          qw: 1,
          qx: 0,
          qy: 0,
          qz: 0,
          x_std_m: 0,
          y_std_m: 0,
          yaw_std_rad: 0,
          reproj_rms_px: 0.25,
          ambiguity_ratio: 0.05,
          tag_count: 1,
          rejected_tag_count: 0,
          used_imu_prior: false,
        },
      },
    });

    const feedback = getCameraFeedback(rejectedCam, 14, '2026 FRC Rebuilt Welded');
    expect(feedback.poseTrust.label).toBe('SINGLE-TAG REJECTED');
    expect(feedback.poseTrust.severity).toBe('warn');
    const rejAlert = feedback.alerts.find((a) => a.id === 'single_tag_rejected');
    expect(rejAlert).toBeDefined();
    expect(rejAlert?.severity).toBe('warn');
    expect(rejAlert?.title).toBe('Single-Tag Pose Rejected');
    expect(rejAlert?.detail).toContain('Single-tag pose rejection is enabled in Detection settings');
  });

  it('displays QUARANTINED status, BUMPED MOUNT — QUARANTINED banner with residuals, and Match-Lock-aware Clear Quarantine button', () => {
    const quarantinedCam = makeCamera({
      status: 'ok',
      quarantined: true,
      quarantine_reason: 'sustained_pose_bias',
      quarantine_residual_m: 0.245,
      quarantine_residual_deg: 7.4,
    });

    expect(getCameraStatusDisplay(quarantinedCam, 15)).toEqual({
      label: 'QUARANTINED',
      severity: 'fault',
    });

    const alerts = collectCameraAlerts(quarantinedCam, 15, '2026 FRC Rebuilt Welded');
    const qAlert = alerts.find((a) => a.id === 'quarantined');
    expect(qAlert).toBeDefined();
    expect(qAlert?.severity).toBe('fault');
    expect(qAlert?.title).toBe('BUMPED MOUNT — QUARANTINED');
    expect(qAlert?.detail).toContain('24.5 cm');
    expect(qAlert?.detail).toContain('7.4 deg');
    expect(qAlert?.detail).toContain('sustained_pose_bias');

    const unlockedHtml = renderToStaticMarkup(
      createElement(CameraFaultBanners, {
        alerts,
        onClearQuarantine: async () => {},
        clearQuarantineDisabled: false,
      }),
    );
    expect(unlockedHtml).toContain('BUMPED MOUNT — QUARANTINED');
    expect(unlockedHtml).toContain('Clear Quarantine');
    const unlockedBtn = unlockedHtml.match(/<button[^>]*quarantine-clear-btn[^>]*>/);
    expect(unlockedBtn?.[0]).toBeTruthy();
    expect(unlockedBtn?.[0]).not.toContain('disabled=""');

    const lockedHtml = renderToStaticMarkup(
      createElement(CameraFaultBanners, {
        alerts,
        onClearQuarantine: async () => {},
        clearQuarantineDisabled: true,
        clearQuarantineDisabledTitle: 'Unlock Match Lock first',
      }),
    );
    const lockedBtn = lockedHtml.match(/<button[^>]*quarantine-clear-btn[^>]*>/);
    expect(lockedBtn?.[0]).toContain('disabled=""');
    expect(lockedBtn?.[0]).toContain('Unlock Match Lock first');
  });
});
