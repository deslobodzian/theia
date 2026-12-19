import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import type {CameraState} from '../types';
import {initMountInputs, TransformTab, validateMountInputs} from './TransformTab';

function makeCameraWithExtrinsics(
  extrinsics: CameraState['extrinsics'],
  overrides: Partial<CameraState> = {},
): CameraState {
  return {
    stable_key: 'cam-front',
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
    active_backend: 'cpu',
    requested_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 2,
    frame_age_ms: 10,
    estimated_bitrate_kbps: 200,
    frames_captured: 10,
    frames_processed: 10,
    frames_dropped: 0,
    visible_tag_count: 1,
    requested_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    capabilities: {
      manual_exposure_supported: true,
      manual_gain_supported: true,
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
    extrinsics,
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
    stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
    latest_result: null,
    ...overrides,
  };
}

describe('TransformTab mount input initialization & validation (#499.1)', () => {
  it('formats valid non-null extrinsics with fixed decimals (3 for meters, 1 for deg)', () => {
    const inputs = initMountInputs({
      x_m: 0.25,
      y_m: -0.15,
      z_m: 0.5,
      roll_rad: 0,
      pitch_rad: (-6 * Math.PI) / 180,
      yaw_rad: (15.25 * Math.PI) / 180,
      roll_deg: 0,
      pitch_deg: -6,
      yaw_deg: 15.25,
    });
    expect(inputs).toEqual({
      x_m: '0.250',
      y_m: '-0.150',
      z_m: '0.500',
      roll_deg: '0.0',
      pitch_deg: '-6.0',
      yaw_deg: '15.3',
    });
  });

  it('leaves all six inputs empty ("") when extrinsics is null and raw_invalid_extrinsics is absent (never 0.0)', () => {
    expect(initMountInputs(null)).toEqual({
      x_m: '',
      y_m: '',
      z_m: '',
      roll_deg: '',
      pitch_deg: '',
      yaw_deg: '',
    });
    expect(initMountInputs(null, null)).toEqual({
      x_m: '',
      y_m: '',
      z_m: '',
      roll_deg: '',
      pitch_deg: '',
      yaw_deg: '',
    });
  });

  it('displays raw_invalid_extrinsics values (converting *_rad to deg when *_deg absent) and keeps missing fields empty', () => {
    const inputs = initMountInputs(null, {
      x_m: 99,
      y_m: 0.25,
      z_m: Number.NaN,
      pitch_rad: -Math.PI / 18, // -10 deg
      yaw_deg: 12.5,
      yaw_rad: 0, // *_deg takes precedence over *_rad
    });
    expect(inputs).toEqual({
      x_m: '99',
      y_m: '0.25',
      z_m: '',
      roll_deg: '',
      pitch_deg: '-10',
      yaw_deg: '12.5',
    });

    const withRawStrings = initMountInputs(null, {
      x_m: 'bad_value',
      roll_deg: 'invalid_deg',
      pitch_rad: '0.5235987756', // 30 deg
    });
    expect(withRawStrings).toEqual({
      x_m: 'bad_value',
      y_m: '',
      z_m: '',
      roll_deg: 'invalid_deg',
      pitch_deg: '30',
      yaw_deg: '',
    });
  });

  it('rejects empty string "", whitespace, and non-finite strings (guarding against Number("") === 0)', () => {
    const baseValid = {
      x_m: '0.25',
      y_m: '0.10',
      z_m: '0.50',
      roll_deg: '0',
      pitch_deg: '-6',
      yaw_deg: '15',
    };

    for (const field of ['x_m', 'y_m', 'z_m', 'roll_deg', 'pitch_deg', 'yaw_deg'] as const) {
      const emptyRes = validateMountInputs({...baseValid, [field]: ''});
      expect(emptyRes.valid).toBe(false);
      expect(emptyRes.values).toBeNull();
      expect(emptyRes.errors[field]).toBe('Required');

      const wsRes = validateMountInputs({...baseValid, [field]: '   '});
      expect(wsRes.valid).toBe(false);
      expect(wsRes.values).toBeNull();
      expect(wsRes.errors[field]).toBe('Required');

      for (const bad of ['NaN', 'Infinity', '-Infinity', 'abc']) {
        const nonFin = validateMountInputs({...baseValid, [field]: bad});
        expect(nonFin.valid).toBe(false);
        expect(nonFin.values).toBeNull();
      }
    }
  });

  it('rejects |x_m| > 20, |y_m| > 20, |z_m| > 20 and accepts boundary ±20 m and 6 valid finite fields', () => {
    const baseValid = {
      x_m: '0.25',
      y_m: '-0.18',
      z_m: '0.45',
      roll_deg: '180',
      pitch_deg: '-12.5',
      yaw_deg: '35',
    };

    for (const field of ['x_m', 'y_m', 'z_m'] as const) {
      for (const outOfRange of ['20.001', '-20.001', '99', '-999']) {
        const res = validateMountInputs({...baseValid, [field]: outOfRange});
        expect(res.valid).toBe(false);
        expect(res.values).toBeNull();
        expect(res.errors[field]).toContain('20');
      }
      for (const atBoundary of ['20', '-20']) {
        const res = validateMountInputs({...baseValid, [field]: atBoundary});
        expect(res.valid).toBe(true);
        expect(res.values?.[field]).toBe(Number(atBoundary));
      }
    }

    const accepted = validateMountInputs(baseValid);
    expect(accepted.valid).toBe(true);
    expect(accepted.values).toEqual({
      x_m: 0.25,
      y_m: -0.18,
      z_m: 0.45,
      roll_deg: 180,
      pitch_deg: -12.5,
      yaw_deg: 35,
    });
  });

  it('renders TransformTab safely with extrinsics: null, showing inline notice, raw_invalid_extrinsics, and disabled submit', () => {
    const cam = makeCameraWithExtrinsics(null, {
      extrinsics_valid: false,
      raw_invalid_extrinsics: {x_m: 99},
      extrinsics_error: 'extrinsics.x_m out of range',
    });

    const html = renderToStaticMarkup(
      createElement(TransformTab, {
        camera: cam,
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onUpdateConfig: async () => {},
      }),
    );

    expect(html).toContain('Invalid or missing camera mount extrinsics');
    expect(html).toContain('extrinsics.x_m out of range');
    expect(html).toContain('All six mount values');
    expect(html).toContain('value="99"');
    expect(html).toContain('Must be within ±20 m');
    expect(html).not.toContain('value="0.000"');
    expect(html).toMatch(/<button[^>]*type="submit"[^>]*disabled=""/);
  });

  it('renders Spin-Test Latency Calibration card in idle, active, offline, and Match Locked states', () => {
    const baseCam = makeCameraWithExtrinsics(
      {
        x_m: 0.2,
        y_m: 0,
        z_m: 0.5,
        roll_rad: 0,
        pitch_rad: 0,
        yaw_rad: 0,
        roll_deg: 0,
        pitch_deg: 0,
        yaw_deg: 0,
      },
      {latency_offset_ms: 12.5},
    );

    // Idle unlocked online camera -> Start Spin Test enabled
    const idleHtml = renderToStaticMarkup(
      createElement(TransformTab, {
        camera: baseCam,
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onUpdateConfig: async () => {},
        onStartLatencyCal: async () => ({ok: true, stable_key: baseCam.stable_key, active: true, sample_count: 0}),
        onFinishLatencyCal: async () => ({ok: true, solved_latency_offset_ms: 18.0, r_squared: 0.95, peak_omega_deg_s: 70, sample_count: 40, applied: true}),
        onCancelLatencyCal: async () => ({ok: true, stable_key: baseCam.stable_key, active: false}),
      }),
    );
    expect(idleHtml).toContain('Spin-Test Latency Calibration');
    expect(idleHtml).toContain('Offset 12.5 ms');
    expect(idleHtml).toContain('Start Spin Test');
    expect(idleHtml).toContain('30 deg/s');
    const startBtnUnlocked = idleHtml.match(/<button[^>]*latency-cal-start-btn[^>]*>/);
    expect(startBtnUnlocked?.[0]).not.toContain('disabled=""');

    // Match Locked -> Start Spin Test disabled
    const lockedHtml = renderToStaticMarkup(
      createElement(TransformTab, {
        camera: baseCam,
        disabled: true,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onUpdateConfig: async () => {},
        onStartLatencyCal: async () => null,
      }),
    );
    const startBtnLocked = lockedHtml.match(/<button[^>]*latency-cal-start-btn[^>]*>/);
    expect(startBtnLocked?.[0]).toContain('disabled=""');

    // Offline camera -> Start Spin Test disabled
    const offlineHtml = renderToStaticMarkup(
      createElement(TransformTab, {
        camera: {...baseCam, persisted_offline: true},
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onUpdateConfig: async () => {},
        onStartLatencyCal: async () => null,
      }),
    );
    const startBtnOffline = offlineHtml.match(/<button[^>]*latency-cal-start-btn[^>]*>/);
    expect(startBtnOffline?.[0]).toContain('disabled=""');

    // Active state -> shows live vision/gyro/elapsed counters + Solve & Apply / Solve Only / Cancel
    const activeHtml = renderToStaticMarkup(
      createElement(TransformTab, {
        camera: {
          ...baseCam,
          latency_calibration: {
            active: true,
            sample_count: 42,
            gyro_sample_count: 85,
            elapsed_s: 2.4,
          },
        },
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onUpdateConfig: async () => {},
        onFinishLatencyCal: async () => null,
        onCancelLatencyCal: async () => null,
      }),
    );
    expect(activeHtml).toContain('latency-cal-live-strip');
    expect(activeHtml).toContain('42');
    expect(activeHtml).toContain('85');
    expect(activeHtml).toContain('2.4 s');
    expect(activeHtml).toContain('Solve &amp; Apply');
    expect(activeHtml).toContain('Solve Only');
    expect(activeHtml).toContain('Cancel');
  });
});
