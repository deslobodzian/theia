import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import type {CameraState, DetectorSettings} from '../types';
import {DetectionTab} from './DetectionTab';

function makeCamera(detOverrides: Partial<DetectorSettings> = {}): CameraState {
  return {
    stable_key: 'cam-front',
    camera_id: 0,
    name: 'front-left',
    usb_port: 'usb-1-1',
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
    latency_ms: 2.1,
    frame_age_ms: 12,
    estimated_bitrate_kbps: 400,
    frames_captured: 100,
    frames_processed: 100,
    frames_dropped: 0,
    visible_tag_count: 2,
    requested_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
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
      min_samples: 12,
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
      x_m: 0.25,
      y_m: 0.15,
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
      quad_sigma: 0.6,
      cpu_threads: 4,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: true,
      max_hamming: 1,
      min_decision_margin: 25,
      min_tag_px: 18,
      gpu_pipeline_mode: 'sparse',
      gpu_roi_mode: 'direct_esm',
      ...detOverrides,
    },
    stream: {enabled: true, max_fps: 20, scale: 0.5, quality: 75},
    latest_result: null,
  };
}

function renderDetectionTab(camera: CameraState, disabled = false): string {
  return renderToStaticMarkup(
    createElement(DetectionTab, {
      camera,
      disabled,
      onUpdateConfig: async () => {},
    }),
  );
}

describe('DetectionTab Advanced Detector Settings disclosure', () => {
  it('renders a collapsed-by-default <details> section exposing all 6 advanced DetectorSettings controls with backend bounds', () => {
    const html = renderDetectionTab(makeCamera(), false);

    // Collapsed by default (no open attribute on <details>)
    expect(html).toContain('<details');
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
    expect(html).toContain('Advanced Detector Settings');

    // 1. gpu_pipeline_mode select
    const pipeSelect = html.match(/<select[^>]*name="gpu_pipeline_mode"[^>]*>[\s\S]*?<\/select>/);
    expect(pipeSelect).not.toBeNull();
    expect(pipeSelect![0]).toContain('value="dense"');
    expect(pipeSelect![0]).toContain('value="sparse"');

    // 2. gpu_roi_mode select
    const roiSelect = html.match(/<select[^>]*name="gpu_roi_mode"[^>]*>[\s\S]*?<\/select>/);
    expect(roiSelect).not.toBeNull();
    expect(roiSelect![0]).toContain('value="auto_tile"');
    expect(roiSelect![0]).toContain('value="direct_esm"');
    expect(roiSelect![0]).toContain('value="temporal"');
    expect(roiSelect![0]).toContain('value="disabled"');

    // 3. min_tag_px bounded to [6, 200]
    const minTagInput = html.match(/<input[^>]*name="min_tag_px"[^>]*>/);
    expect(minTagInput).not.toBeNull();
    expect(minTagInput![0]).toContain('min="6"');
    expect(minTagInput![0]).toContain('max="200"');
    expect(minTagInput![0]).toContain('value="18"');

    // 4. quad_sigma bounded to [0, 5]
    const sigmaInput = html.match(/<input[^>]*name="quad_sigma"[^>]*>/);
    expect(sigmaInput).not.toBeNull();
    expect(sigmaInput![0]).toContain('min="0"');
    expect(sigmaInput![0]).toContain('max="5"');
    expect(sigmaInput![0]).toContain('value="0.6"');

    // 5. cpu_threads bounded to [1, 16]
    const threadsInput = html.match(/<input[^>]*name="cpu_threads"[^>]*>/);
    expect(threadsInput).not.toBeNull();
    expect(threadsInput![0]).toContain('min="1"');
    expect(threadsInput![0]).toContain('max="16"');
    expect(threadsInput![0]).toContain('value="4"');

    // 6. allow_contiguous_3bit checkbox
    const contigInput = html.match(/<input[^>]*name="allow_contiguous_3bit"[^>]*>/);
    expect(contigInput).not.toBeNull();
    expect(contigInput![0]).toContain('type="checkbox"');
    expect(contigInput![0]).toContain('checked=""');
  });

  it('guards all 6 advanced detector controls with Match Lock disabled state', () => {
    const lockedHtml = renderDetectionTab(makeCamera({allow_contiguous_3bit: false}), true);
    const unlockedHtml = renderDetectionTab(makeCamera({allow_contiguous_3bit: false}), false);

    for (const controlName of [
      'gpu_pipeline_mode',
      'gpu_roi_mode',
      'min_tag_px',
      'quad_sigma',
      'cpu_threads',
      'allow_contiguous_3bit',
    ]) {
      const lockedTag = lockedHtml.match(
        new RegExp(`<(?:input|select)[^>]*name="${controlName}"[^>]*>`),
      );
      const unlockedTag = unlockedHtml.match(
        new RegExp(`<(?:input|select)[^>]*name="${controlName}"[^>]*>`),
      );
      expect(lockedTag, `missing locked control ${controlName}`).not.toBeNull();
      expect(lockedTag![0]).toContain('disabled=""');
      expect(unlockedTag, `missing unlocked control ${controlName}`).not.toBeNull();
      expect(unlockedTag![0]).not.toContain('disabled=""');
    }
  });

  it('clamps out-of-range numeric values cleanly when rendering advanced detector sliders', () => {
    const html = renderDetectionTab(
      makeCamera({
        min_tag_px: 2,
        quad_sigma: 9.5,
        cpu_threads: 99,
      }),
      false,
    );
    expect(html.match(/<input[^>]*name="min_tag_px"[^>]*>/)?.[0]).toContain('value="6"');
    expect(html.match(/<input[^>]*name="quad_sigma"[^>]*>/)?.[0]).toContain('value="5"');
    expect(html.match(/<input[^>]*name="cpu_threads"[^>]*>/)?.[0]).toContain('value="16"');
  });

  it('uses compact .panel-disclosure and inline .label-help-tip tooltips inside .field-label-group', () => {
    const html = renderDetectionTab(makeCamera(), false);
    expect(html).toContain('<details class="panel-disclosure">');
    expect(html).toContain('class="field-label-group"');
    expect(html).toContain('class="label-help-tip"');
  });

  it('renders transient High Ambiguity Warning below interactive controls so detector inputs never shift vertically', () => {
    const cam = makeCamera();
    cam.latest_result = {
      camera_id: 0,
      camera_name: 'front-left',
      sequence: 10,
      capture_ns: 1000,
      frame_age_ms: 12,
      process_us: 1000,
      gpu_us: 500,
      width: 1280,
      height: 720,
      backend: 'gpu-metal-dense',
      tracked_with_esm: false,
      success: true,
      error: '',
      calibrated_for_resolution: true,
      unknown_tag_ids: [],
      is_single_tag: true,
      pose_trust: 'high_ambiguity',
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
        ambiguity_ratio: 0.28,
        tag_count: 1,
        rejected_tag_count: 0,
        used_imu_prior: false,
      },
    };
    const html = renderDetectionTab(cam, false);
    const engineIdx = html.indexOf('AprilTag Detector Engine');
    const detailsEndIdx = html.indexOf('</details>');
    const warnIdx = html.indexOf('High Ambiguity Warning');
    expect(engineIdx).toBeGreaterThan(-1);
    expect(detailsEndIdx).toBeGreaterThan(engineIdx);
    expect(warnIdx).toBeGreaterThan(detailsEndIdx);
  });
});
