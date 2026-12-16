import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import type {CameraCalibrationEntry, CameraState} from '../types';
import {
  AUTO_CAPTURE_INTERVAL_MS,
  buildCalibrationStartPayload,
  CalibrationTab,
  formatCalibrationRms,
  formatHeldOutRms,
  formatImportCalibrationNotice,
  hasKnownRms,
  resolveCalibrationQuality,
  shouldAutoCaptureRemainEnabled,
  shouldTriggerAutoCapture,
  verdictSeverity,
} from './CalibrationTab';

function makeCalibrationEntry(
  overrides: Partial<CameraCalibrationEntry> = {},
): CameraCalibrationEntry {
  return {
    width: 1280,
    height: 720,
    distortion_model: 'brown_conrady',
    fx: 824.5,
    fy: 823.8,
    cx: 640.0,
    cy: 360.0,
    reproj_error_px: 0.22,
    held_out_reproj_error_px: 0.26,
    max_corner_uncertainty_px: 0.42,
    fx_uncertainty_px: 1.5,
    fy_uncertainty_px: 1.48,
    cx_uncertainty_px: 0.8,
    cy_uncertainty_px: 0.78,
    quality_label: 'Good',
    timestamp_iso: '2026-04-01T12:00:00Z',
    ...overrides,
  };
}

function makeCamera(overrides: Partial<CameraState> = {}): CameraState {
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
    frames_captured: 120,
    frames_processed: 120,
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
    calibrations: {'1280x720': makeCalibrationEntry()},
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
      quad_sigma: 0,
      cpu_threads: 2,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: true,
      max_hamming: 1,
      min_decision_margin: 25,
      min_tag_px: 14,
      gpu_pipeline_mode: 'dense',
      gpu_roi_mode: 'auto_tile',
    },
    stream: {enabled: true, max_fps: 20, scale: 0.5, quality: 75},
    latest_result: null,
    ...overrides,
  };
}

function renderCalibrationTab(
  camera: CameraState,
  overrides: {disabled?: boolean; unsavedChanges?: boolean; saving?: boolean} = {},
): string {
  return renderToStaticMarkup(
    createElement(CalibrationTab, {
      camera,
      disabled: overrides.disabled ?? false,
      unsavedChanges: overrides.unsavedChanges ?? false,
      saving: overrides.saving ?? false,
      onSaveConfig: async () => {},
      onStart: async () => {},
      onCapture: async () => {},
      onSolve: async () => {},
      onCancel: async () => {},
      onDeleteSample: async () => {},
      onExportJson: async () => null,
      onImportJson: async () => null,
    }),
  );
}

describe('CalibrationTab unknown RMS (< 0) and Poor vs Good verdict rendering', () => {
  it('renders unknown RMS (reproj_error_px < 0) as "unknown" with warning UNKNOWN badge and never "-1.000 px"', () => {
    const cam = makeCamera({
      calibrations: {
        '1280x720': makeCalibrationEntry({
          reproj_error_px: -1,
          held_out_reproj_error_px: -1,
          quality_label: 'Unknown',
          imported: true,
        }),
      },
    });
    const html = renderCalibrationTab(cam);

    expect(html).toContain('unknown');
    expect(html).toContain('unknown RMS');
    expect(html).not.toContain('-1.000 px');
    expect(html).toMatch(/badge-warn[^>]*>[\s\S]*?UNKNOWN/);
    expect(html).not.toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);
  });

  it('fails closed when unknown RMS (reproj_error_px < 0) is paired with stale quality_label "Good"', () => {
    const cam = makeCamera({
      calibrations: {
        '1280x720': makeCalibrationEntry({
          reproj_error_px: -1,
          held_out_reproj_error_px: -1,
          quality_label: 'Good',
        }),
      },
    });
    const html = renderCalibrationTab(cam);

    expect(html).toContain('unknown');
    expect(html).not.toContain('-1.000 px');
    expect(html).toMatch(/badge-warn[^>]*>[\s\S]*?UNKNOWN/);
    expect(html).not.toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);
    expect(html).not.toContain('saved <strong>Good</strong>');
  });

  it('renders Poor calibration with fault badge and fails closed when Poor RMS (>= 0.80 px) has stale "Good" label', () => {
    const poorExplicit = renderCalibrationTab(
      makeCamera({
        calibrated_for_resolution: false,
        calibrations: {
          '1280x720': makeCalibrationEntry({
            reproj_error_px: 0.95,
            held_out_reproj_error_px: 1.05,
            quality_label: 'Poor',
          }),
        },
      }),
    );
    expect(poorExplicit).toContain('0.950 px');
    expect(poorExplicit).toMatch(/badge-fault[^>]*>[\s\S]*?POOR/);
    expect(poorExplicit).not.toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);

    // Stale "Good" label with train RMS >= 0.80 px must still fail closed to POOR fault badge.
    const poorTrainMismatch = renderCalibrationTab(
      makeCamera({
        calibrated_for_resolution: false,
        calibrations: {
          '1280x720': makeCalibrationEntry({
            reproj_error_px: 1.15,
            held_out_reproj_error_px: -1,
            quality_label: 'Good',
          }),
        },
      }),
    );
    expect(poorTrainMismatch).toContain('1.150 px');
    expect(poorTrainMismatch).toMatch(/badge-fault[^>]*>[\s\S]*?POOR/);
    expect(poorTrainMismatch).not.toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);

    // Stale "Good" label with held-out CV RMS >= 0.80 px must also fail closed to POOR fault badge.
    const poorHeldOutMismatch = renderCalibrationTab(
      makeCamera({
        calibrated_for_resolution: false,
        calibrations: {
          '1280x720': makeCalibrationEntry({
            reproj_error_px: 0.24,
            held_out_reproj_error_px: 0.88,
            quality_label: 'Good',
          }),
        },
      }),
    );
    expect(poorHeldOutMismatch).toMatch(/badge-fault[^>]*>[\s\S]*?POOR/);
    expect(poorHeldOutMismatch).not.toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);
  });

  it('renders Good calibration with ok badge and numeric RMS', () => {
    const html = renderCalibrationTab(
      makeCamera({
        calibrations: {
          '1280x720': makeCalibrationEntry({
            reproj_error_px: 0.22,
            held_out_reproj_error_px: 0.27,
            quality_label: 'Good',
          }),
        },
      }),
    );
    expect(html).toContain('0.220 px');
    expect(html).toContain('0.270 px');
    expect(html).toMatch(/badge-ok[^>]*>[\s\S]*?GOOD/);
  });

  it('handles unknown RMS (< 0) and Poor verdict cleanly in the post-solve verdict card', () => {
    const unknownSolveHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          active: false,
          resolution_key: '1280x720',
          samples_captured: 12,
          min_samples: 12,
          coverage_grid: [2, 2, 2, 2, 2, 2, 2, 2, 2],
          scale_buckets: {near: 4, mid: 4, far: 4},
          skew_diversity_ok: true,
          ready_to_solve: false,
          guidance: '',
          last_reproj_error_px: -1,
          held_out_reproj_error_px: -1,
          last_quality_label: 'Unknown',
          error: null,
        },
      }),
    );
    expect(unknownSolveHtml).toContain('Last Solve Result: unknown');
    expect(unknownSolveHtml).toContain('UNKNOWN');
    expect(unknownSolveHtml).not.toContain('-1.000 px');
    expect(unknownSolveHtml).toContain('cal-verdict-warn');
    expect(unknownSolveHtml).not.toContain('cal-verdict-ok');
    expect(unknownSolveHtml).not.toContain('Reprojection error &gt;= 0.80 px');

    const poorSolveHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          active: false,
          resolution_key: '1280x720',
          samples_captured: 12,
          min_samples: 12,
          coverage_grid: [2, 2, 2, 2, 2, 2, 2, 2, 2],
          scale_buckets: {near: 4, mid: 4, far: 4},
          skew_diversity_ok: true,
          ready_to_solve: false,
          guidance: '',
          last_reproj_error_px: 1.12,
          held_out_reproj_error_px: 1.24,
          last_quality_label: 'Poor',
          applied_to_config: false,
          apply_rejected_reason: 'RMS exceeds 0.80 px gate',
          error: null,
        },
      }),
    );
    expect(poorSolveHtml).toContain('1.120 px');
    expect(poorSolveHtml).toContain('REJECTED');
    expect(poorSolveHtml).toContain('NOT applied to active config');
    expect(poorSolveHtml).toContain('RMS exceeds 0.80 px gate');
    expect(poorSolveHtml).toContain('Previous active calibration for 1280x720');
    expect(poorSolveHtml).toContain('cal-verdict-fault');
    expect(poorSolveHtml).toContain('role="alert"');
  });

  it('validates exported pure helpers across Good, Fair, Poor, Unknown, and boundary RMS values', () => {
    expect(hasKnownRms(0)).toBe(true);
    expect(hasKnownRms(0.25)).toBe(true);
    expect(hasKnownRms(-1)).toBe(false);
    expect(hasKnownRms(-0.001)).toBe(false);
    expect(hasKnownRms(Number.NaN)).toBe(false);
    expect(hasKnownRms(Number.POSITIVE_INFINITY)).toBe(false);
    expect(hasKnownRms(null)).toBe(false);
    expect(hasKnownRms(undefined)).toBe(false);

    expect(formatCalibrationRms(0.22)).toBe('0.220 px');
    expect(formatCalibrationRms(-1)).toBe('unknown');
    expect(formatCalibrationRms(-1, {unknownLabel: 'unknown RMS'})).toBe('unknown RMS');
    expect(formatHeldOutRms(-1)).toBe('Unavailable');
    expect(formatHeldOutRms(0.31)).toBe('0.310 px');

    expect(resolveCalibrationQuality({quality_label: 'Good', reproj_error_px: 0.34})).toBe('Good');
    expect(resolveCalibrationQuality({quality_label: 'Good', reproj_error_px: 0.35})).toBe('Fair');
    expect(resolveCalibrationQuality({quality_label: 'Fair', reproj_error_px: 0.2})).toBe('Fair');
    expect(resolveCalibrationQuality({quality_label: 'Good', reproj_error_px: 0.8})).toBe('Poor');
    expect(resolveCalibrationQuality({quality_label: 'Good', reproj_error_px: 0.2, held_out_reproj_error_px: 0.8})).toBe('Poor');
    expect(resolveCalibrationQuality({quality_label: 'Good', reproj_error_px: -1})).toBe('Unknown');
    expect(resolveCalibrationQuality({quality_label: 'Poor', reproj_error_px: -1})).toBe('Poor');
    expect(resolveCalibrationQuality({quality_label: 'Uncalibrated', reproj_error_px: 0.2})).toBe('Poor');

    expect(verdictSeverity('Good')).toBe('ok');
    expect(verdictSeverity('Fair')).toBe('warn');
    expect(verdictSeverity('Unknown')).toBe('warn');
    expect(verdictSeverity('Poor')).toBe('fault');

    const unknownNotice = formatImportCalibrationNotice({
      ok: true,
      resolution: '1280x720',
      calibration_record: makeCalibrationEntry({
        reproj_error_px: -1,
        quality_label: 'Unknown',
      }),
    });
    expect(unknownNotice.severity).toBe('warn');
    expect(unknownNotice.message).toContain('unknown RMS');
    expect(unknownNotice.message).not.toContain('-1.000');

    const goodNotice = formatImportCalibrationNotice({
      ok: true,
      resolution: '1280x720',
      calibration_record: makeCalibrationEntry({
        reproj_error_px: 0.22,
        quality_label: 'Good',
      }),
    });
    expect(goodNotice.severity).toBe('ok');
    expect(goodNotice.message).toContain('0.220 px RMS');
  });
});

describe('CalibrationTab Checkerboard (Printable Paper) UX', () => {
  it('lists AprilGrid, Checkerboard, and Single AprilTag in the Target Board selector', () => {
    const html = renderCalibrationTab(makeCamera());
    expect(html).toContain('AprilGrid (Multi-Tag)');
    expect(html).toContain('Checkerboard (Printable Paper)');
    expect(html).toContain('Single AprilTag (Quick)');
  });

  it('shows normal-paper presets, Paper Size, Inner Corners, Square Size (mm), Fits US Letter & A4 badge, and Print/Download buttons while hiding AprilTag controls', () => {
    const cam = makeCamera({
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
        board_spec: {
          board_type: 'checkerboard',
          cols: 9,
          rows: 6,
          tag_size_m: 0.024,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.024,
        },
      },
    });
    const html = renderCalibrationTab(cam);

    expect(html).toContain('9×6 · 24 mm — Letter/A4');
    expect(html).toContain('8×5 · 25 mm — Compact');
    expect(html).toContain('Paper Size');
    expect(html).toContain('US Letter (8.5×11&quot;)');
    expect(html).toContain('A4 (210×297 mm)');
    expect(html).toContain('Inner Corners (Cols)');
    expect(html).toContain('Inner Corners (Rows)');
    expect(html).toContain('Square Size (mm)');
    expect(html).toContain('Fits US Letter &amp; A4');
    expect(html).toContain('10×7 squares, 54 corners');
    expect(html).toContain('Print Target');
    expect(html).toContain('Download SVG');

    // AprilTag-only controls must be hidden when Checkerboard is active.
    expect(html).not.toContain('First Tag ID');
    expect(html).not.toContain('Spacing Ratio');
    expect(html).not.toContain('Tag Size (m)');
  });

  it('shows paper-overflow warning and Fit to Paper quick button when checkerboard exceeds paper bounds', () => {
    const cam = makeCamera({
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
        board_spec: {
          board_type: 'checkerboard',
          cols: 9,
          rows: 6,
          tag_size_m: 0.035,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.035,
        },
      },
    });
    const html = renderCalibrationTab(cam);
    expect(html).toContain('Exceeds US Letter');
    expect(html).toContain('Fit to Paper (25.4 mm)');
    expect(html).not.toContain('Fits US Letter &amp; A4');
  });

  it('renders compact checkerboard live detection indicators during active sessions without amber flash or AprilTag copy', () => {
    const baseSession = {
      active: true,
      resolution_key: '1280x720',
      samples_captured: 2,
      min_samples: 12,
      coverage_grid: [1, 1, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 1, mid: 1, far: 0},
      skew_diversity_ok: false,
      ready_to_solve: false,
      guidance: 'Move checkerboard to top-right zone.',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
      board_spec: {
        board_type: 'checkerboard' as const,
        cols: 9,
        rows: 6,
        tag_size_m: 0.024,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: 0.024,
      },
    };

    const detectedHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...baseSession,
          live_board_detected: true,
          live_matched_tags: 0,
          live_matched_corners: 54,
        },
      }),
    );
    expect(detectedHtml).toContain('cal-detect-row');
    expect(detectedHtml).toContain('data-detected="true"');
    expect(detectedHtml).toContain('Board detected');
    expect(detectedHtml).toContain('54/54 corners');
    expect(detectedHtml).toContain('Checkerboard 9×6');
    expect(detectedHtml).not.toContain('tag36h11 IDs');

    const missingHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...baseSession,
          live_board_detected: false,
          live_matched_tags: 0,
          live_matched_corners: 0,
        },
      }),
    );
    expect(missingHtml).toContain('data-detected="false"');
    expect(missingHtml).toContain('Searching for board');
    // Searching is normal: never flashes an amber warning banner
    expect(missingHtml).not.toContain('alert-banner-warn');
    expect(missingHtml).toContain('data-tone="neutral"');
    expect(missingHtml).not.toContain('tag36h11 IDs');
  });

  it('builds /calibrate/start payload with square_size_m for checkerboard while preserving independent AprilGrid values', () => {
    const cbPayload = buildCalibrationStartPayload({
      boardType: 'checkerboard',
      aprilCols: 6,
      aprilRows: 4,
      tagSizeM: 0.04,
      spacingRatio: 0.3,
      firstTagId: 0,
      cbCols: 9,
      cbRows: 6,
      cbSquareSizeMm: 24,
      distortionModel: 'brown_conrady',
    });
    expect(cbPayload).toEqual({
      board_type: 'checkerboard',
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      distortion_model: 'brown_conrady',
    });

    const aprilPayload = buildCalibrationStartPayload({
      boardType: 'aprilgrid',
      aprilCols: 6,
      aprilRows: 4,
      tagSizeM: 0.04,
      spacingRatio: 0.3,
      firstTagId: 0,
      cbCols: 9,
      cbRows: 6,
      cbSquareSizeMm: 24,
      distortionModel: 'kannala_brandt',
    });
    expect(aprilPayload).toEqual({
      board_type: 'aprilgrid',
      cols: 6,
      rows: 4,
      tag_size_m: 0.04,
      tag_spacing_ratio: 0.3,
      first_tag_id: 0,
      distortion_model: 'kannala_brandt',
    });
  });
});

describe('CalibrationTab ChArUco, Asymmetric Circles Grid & Auto-Capture UX', () => {
  it('lists all 5 calibration target boards in the Target Board selector', () => {
    const html = renderCalibrationTab(makeCamera());
    expect(html).toContain('AprilGrid (Multi-Tag)');
    expect(html).toContain('Checkerboard (Printable Paper)');
    expect(html).toContain('ChArUco (Partial-Occlusion / OpenCV)');
    expect(html).toContain('Asymmetric Circles Grid (Defocus-Tolerant)');
    expect(html).toContain('Single AprilTag (Quick)');
  });

  it('renders ChArUco presets, dictionary, legacy checkbox, paper-fit badge, and overflow/capacity warnings', () => {
    const defaultCharucoCam = makeCamera({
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
        board_spec: {
          board_type: 'charuco',
          cols: 9,
          rows: 6,
          tag_size_m: 0.025,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.025,
          marker_size_m: 0.01875,
          aruco_dictionary: '5x5_100',
          legacy_pattern: false,
        },
      },
    });
    const html = renderCalibrationTab(defaultCharucoCam);
    expect(html).toContain('9×6 · 25 mm Letter/A4');
    expect(html).toContain('7×5 · 30 mm PhotonVision');
    expect(html).toContain('Squares X');
    expect(html).toContain('Squares Y');
    expect(html).toContain('Square Size (mm)');
    expect(html).toContain('Marker Size (mm)');
    expect(html).toContain('DICT_5X5_100');
    expect(html).toContain('DICT_4X4_50');
    expect(html).toContain('DICT_6X6_250');
    expect(html).toContain('DICT_APRILTAG_36h11');
    expect(html).toContain('Legacy Pattern (OpenCV &lt;= 4.6 / PhotonVision)');
    expect(html).toContain('Fits US Letter &amp; A4');
    expect(html).toContain('Print Target');
    expect(html).toContain('Download SVG');
    expect(html).not.toContain('First Tag ID');
    expect(html).not.toContain('Spacing Ratio');

    // Oversized ChArUco shows Fit to Paper quick button
    const oversizedHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCharucoCam.calibration_session,
          board_spec: {
            ...defaultCharucoCam.calibration_session.board_spec!,
            square_size_m: 0.04,
            marker_size_m: 0.03,
          },
        },
      }),
    );
    expect(oversizedHtml).toContain('Exceeds US Letter');
    expect(oversizedHtml).toContain('Fit to Paper (29.2 mm)');

    // Dictionary capacity overflow (12x10 = 60 markers > DICT_4X4_50's 50) warns and blocks start
    const overflowHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCharucoCam.calibration_session,
          board_spec: {
            ...defaultCharucoCam.calibration_session.board_spec!,
            cols: 12,
            rows: 10,
            aruco_dictionary: '4x4_50',
          },
        },
      }),
    );
    expect(overflowHtml).toContain('Exceeds DICT_4X4_50 marker capacity');

    // Large-format wire ceiling (0.75 m & 1.0 m squares) renders paper-fit warning without throwing
    const largeSquareHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCharucoCam.calibration_session,
          board_spec: {
            ...defaultCharucoCam.calibration_session.board_spec!,
            square_size_m: 0.75,
            marker_size_m: 0.5625,
          },
        },
      }),
    );
    expect(largeSquareHtml).toContain('Exceeds US Letter');
    expect(largeSquareHtml).toContain('Fit to Paper (29.2 mm)');

    // Invalid marker ratio warns gracefully instead of throwing inside checkCharucoPaperFit
    const badMarkerRatioHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCharucoCam.calibration_session,
          board_spec: {
            ...defaultCharucoCam.calibration_session.board_spec!,
            square_size_m: 0.025,
            marker_size_m: 0.0245,
          },
        },
      }),
    );
    expect(badMarkerRatioHtml).toContain('Marker size out of square bounds');
  });

  it('renders Asymmetric Circles Grid presets, controls, paper-fit badge, and Fit to Paper warning', () => {
    const defaultCirclesCam = makeCamera({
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
        board_spec: {
          board_type: 'asymmetric_circles',
          cols: 4,
          rows: 11,
          tag_size_m: 0.018,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          spacing_m: 0.018,
          circle_diameter_m: 0.011,
        },
      },
    });
    const html = renderCalibrationTab(defaultCirclesCam);
    expect(html).toContain('4×11 · 18 mm Letter/A4');
    expect(html).toContain('Spacing (mm)');
    expect(html).toContain('Dot Diameter (mm)');
    expect(html).toContain('44 circles');
    expect(html).toContain('Fits US Letter &amp; A4');
    expect(html).toContain('Print Target');
    expect(html).toContain('Download SVG');
    expect(html).not.toContain('First Tag ID');
    expect(html).not.toContain('Spacing Ratio');

    const oversizedHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCirclesCam.calibration_session,
          board_spec: {
            ...defaultCirclesCam.calibration_session.board_spec!,
            spacing_m: 0.032,
            circle_diameter_m: 0.02,
          },
        },
      }),
    );
    expect(oversizedHtml).toContain('Exceeds US Letter');
    expect(oversizedHtml).toContain('Fit to Paper');

    // Large-format wire ceiling (0.5 m & 1.0 m spacing) renders paper-fit warning without throwing
    const largeSpacingHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCirclesCam.calibration_session,
          board_spec: {
            ...defaultCirclesCam.calibration_session.board_spec!,
            spacing_m: 0.5,
            circle_diameter_m: 0.3,
          },
        },
      }),
    );
    expect(largeSpacingHtml).toContain('Exceeds US Letter');
    expect(largeSpacingHtml).toContain('Fit to Paper');

    // Invalid dot diameter ratio warns gracefully instead of throwing inside checkAsymmetricCirclesPaperFit
    const badDiaRatioHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...defaultCirclesCam.calibration_session,
          board_spec: {
            ...defaultCirclesCam.calibration_session.board_spec!,
            spacing_m: 0.018,
            circle_diameter_m: 0.017,
          },
        },
      }),
    );
    expect(badDiaRatioHtml).toContain('Dot diameter out of spacing bounds');
  });

  it('renders compact live detection metrics and accessible Auto-Capture switch during active ChArUco and Asymmetric Circles sessions', () => {
    const activeCharucoHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          active: true,
          resolution_key: '1280x720',
          samples_captured: 4,
          min_samples: 12,
          coverage_grid: [1, 1, 1, 1, 0, 0, 0, 0, 0],
          scale_buckets: {near: 2, mid: 1, far: 1},
          skew_diversity_ok: false,
          ready_to_solve: false,
          guidance: 'Move ChArUco board to bottom-right zone.',
          last_reproj_error_px: null,
          last_quality_label: null,
          error: null,
          board_spec: {
            board_type: 'charuco',
            cols: 9,
            rows: 6,
            tag_size_m: 0.025,
            tag_spacing_ratio: 0,
            first_tag_id: 0,
            square_size_m: 0.025,
            marker_size_m: 0.01875,
            aruco_dictionary: '5x5_100',
            legacy_pattern: false,
          },
          live_board_detected: true,
          live_matched_tags: 22,
          live_matched_corners: 36,
        },
      }),
    );
    expect(activeCharucoHtml).toContain('Board detected');
    expect(activeCharucoHtml).toContain('22 markers · 36 corners');
    expect(activeCharucoHtml).toContain('Auto-Capture');
    expect(activeCharucoHtml).toContain('role="switch"');
    expect(activeCharucoHtml).toContain('aria-checked="false"');

    const activeCirclesHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          active: true,
          resolution_key: '1280x720',
          samples_captured: 12,
          min_samples: 12,
          coverage_grid: [2, 2, 1, 1, 2, 1, 1, 1, 1],
          scale_buckets: {near: 4, mid: 4, far: 4},
          skew_diversity_ok: true,
          ready_to_solve: true,
          guidance: 'Coverage complete!',
          last_reproj_error_px: null,
          last_quality_label: null,
          error: null,
          board_spec: {
            board_type: 'asymmetric_circles',
            cols: 4,
            rows: 11,
            tag_size_m: 0.018,
            tag_spacing_ratio: 0,
            first_tag_id: 0,
            spacing_m: 0.018,
            circle_diameter_m: 0.011,
          },
          live_board_detected: true,
          live_matched_tags: 0,
          live_matched_corners: 44,
        },
      }),
    );
    expect(activeCirclesHtml).toContain('44/44 centers');
    // Auto-Capture switch is disabled once ready_to_solve is true, and Solve gains prominent styling
    expect(activeCirclesHtml).toMatch(/<button[^>]*role="switch"[^>]*disabled=""/);
    expect(activeCirclesHtml).toContain('cal-btn-solve-ready');

    // Auto-Capture switch is disabled under Match Lock
    const lockedActiveHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          active: true,
          resolution_key: '1280x720',
          samples_captured: 2,
          min_samples: 12,
          coverage_grid: [1, 1, 0, 0, 0, 0, 0, 0, 0],
          scale_buckets: {near: 1, mid: 1, far: 0},
          skew_diversity_ok: false,
          ready_to_solve: false,
          guidance: 'Move board',
          last_reproj_error_px: null,
          last_quality_label: null,
          error: null,
          live_board_detected: true,
        },
      }),
      {disabled: true},
    );
    expect(lockedActiveHtml).toMatch(/<button[^>]*role="switch"[^>]*disabled=""/);
  });

  it('builds /calibrate/start payloads cleanly for ChArUco and Asymmetric Circles', () => {
    const charucoPayload = buildCalibrationStartPayload({
      boardType: 'charuco',
      aprilCols: 6,
      aprilRows: 4,
      tagSizeM: 0.04,
      spacingRatio: 0.3,
      firstTagId: 0,
      cbCols: 9,
      cbRows: 6,
      cbSquareSizeMm: 24,
      charucoCols: 7,
      charucoRows: 5,
      charucoSquareSizeMm: 30,
      charucoMarkerSizeMm: 22.5,
      charucoDictionary: '5x5_100',
      charucoLegacyPattern: true,
      distortionModel: 'kannala_brandt',
    });
    expect(charucoPayload).toEqual({
      board_type: 'charuco',
      cols: 7,
      rows: 5,
      square_size_m: 0.03,
      marker_size_m: 0.0225,
      aruco_dictionary: '5x5_100',
      legacy_pattern: true,
      distortion_model: 'kannala_brandt',
    });

    const circlesPayload = buildCalibrationStartPayload({
      boardType: 'asymmetric_circles',
      aprilCols: 6,
      aprilRows: 4,
      tagSizeM: 0.04,
      spacingRatio: 0.3,
      firstTagId: 0,
      cbCols: 9,
      cbRows: 6,
      cbSquareSizeMm: 24,
      circlesCols: 4,
      circlesRows: 11,
      circlesSpacingMm: 18,
      circlesDiameterMm: 11,
      distortionModel: 'brown_conrady',
    });
    expect(circlesPayload).toEqual({
      board_type: 'asymmetric_circles',
      cols: 4,
      rows: 11,
      spacing_m: 0.018,
      circle_diameter_m: 0.011,
      distortion_model: 'brown_conrady',
    });
  });

  it('enforces Auto-Capture gating invariants (off by default, Match Lock, ready_to_solve, in-flight non-overlap, live detection)', () => {
    expect(AUTO_CAPTURE_INTERVAL_MS).toBe(1500);

    const activeReady = {
      autoCaptureEnabled: true,
      sessionActive: true,
      disabled: false,
      busy: false,
      inFlight: false,
      readyToSolve: false,
      liveBoardDetected: true,
    };
    expect(shouldAutoCaptureRemainEnabled(activeReady)).toBe(true);
    expect(shouldTriggerAutoCapture(activeReady)).toBe(true);

    // Auto-disables when off, inactive, Match Locked, or ready_to_solve
    expect(shouldAutoCaptureRemainEnabled({...activeReady, autoCaptureEnabled: false})).toBe(false);
    expect(shouldAutoCaptureRemainEnabled({...activeReady, sessionActive: false})).toBe(false);
    expect(shouldAutoCaptureRemainEnabled({...activeReady, disabled: true})).toBe(false);
    expect(shouldAutoCaptureRemainEnabled({...activeReady, readyToSolve: true})).toBe(false);

    // Does NOT trigger when busy, inFlight, or no board detected
    expect(shouldTriggerAutoCapture({...activeReady, busy: true})).toBe(false);
    expect(shouldTriggerAutoCapture({...activeReady, inFlight: true})).toBe(false);
    expect(shouldTriggerAutoCapture({...activeReady, liveBoardDetected: false})).toBe(false);
    expect(shouldTriggerAutoCapture({...activeReady, disabled: true})).toBe(false);
    expect(shouldTriggerAutoCapture({...activeReady, readyToSolve: true})).toBe(false);
  });

  it('unifies Print Target / Download SVG in .btn-row-split across all board types, pins Start Calibration in .drawer-sticky-footer, and collapses JSON Import/Export with .file-picker-btn', () => {
    const boardSpecs = [
      {
        board_type: 'aprilgrid' as const,
        cols: 6,
        rows: 4,
        tag_size_m: 0.04,
        tag_spacing_ratio: 0.3,
        first_tag_id: 0,
      },
      {
        board_type: 'checkerboard' as const,
        cols: 9,
        rows: 6,
        tag_size_m: 0.024,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: 0.024,
      },
      {
        board_type: 'charuco' as const,
        cols: 9,
        rows: 6,
        tag_size_m: 0.025,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: 0.025,
        marker_size_m: 0.01875,
        aruco_dictionary: '5x5_100' as const,
        legacy_pattern: false,
      },
      {
        board_type: 'asymmetric_circles' as const,
        cols: 4,
        rows: 11,
        tag_size_m: 0.018,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        spacing_m: 0.018,
        circle_diameter_m: 0.011,
      },
    ];

    for (const board_spec of boardSpecs) {
      const html = renderCalibrationTab(
        makeCamera({
          calibration_session: {
            ...makeCamera().calibration_session,
            active: false,
            board_spec,
          },
        }),
      );
      expect(html, `board=${board_spec.board_type}`).toMatch(
        /<div class="btn-row-split">[\s\S]*?Print Target[\s\S]*?Download SVG[\s\S]*?<\/div>/,
      );
      expect(html, `board=${board_spec.board_type}`).toMatch(
        /<div class="drawer-sticky-footer">[\s\S]*?Start Calibration \(1280x720\)[\s\S]*?<\/div>/,
      );
      expect(html, `board=${board_spec.board_type}`).toContain(
        '<details class="panel-disclosure">',
      );
      expect(html, `board=${board_spec.board_type}`).not.toMatch(
        /<details[^>]*\bopen\b/,
      );
      expect(html, `board=${board_spec.board_type}`).toContain(
        'Import / Export Calibration JSON',
      );
      expect(html, `board=${board_spec.board_type}`).toContain(
        'class="file-picker-btn"',
      );
      if (board_spec.board_type !== 'aprilgrid') {
        expect(html, `board=${board_spec.board_type}`).toContain(
          'class="cal-preset-list"',
        );
      }
    }
  });

  it('renders a compact zero-shift active session layout with pinned controls, 1-sample required vs extra coverage, collapsed disclosures, and cancel discard protection', () => {
    const activeBase = {
      active: true,
      resolution_key: '1280x720',
      samples_captured: 3,
      min_samples: 12,
      // Cell (0,0)=2 (extra), (0,1)=1 (required covered), (1,1)=1 (required covered), (0,2)=0 (next target corner!)
      coverage_grid: [2, 1, 0, 0, 1, 0, 0, 0, 0],
      scale_buckets: {near: 1, mid: 1, far: 1},
      skew_diversity_ok: false,
      ready_to_solve: false,
      guidance: 'Move checkerboard to Top-R',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
      board_spec: {
        board_type: 'checkerboard' as const,
        cols: 9,
        rows: 6,
        tag_size_m: 0.024,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: 0.024,
      },
      samples: [
        {id: 1, cell_row: 0, cell_col: 0, scale_bucket: 'near' as const, skewed: false, reproj_error_px: -1},
      ],
    };

    for (const liveDetected of [false, true]) {
      const html = renderCalibrationTab(
        makeCamera({
          calibration_session: {
            ...activeBase,
            live_board_detected: liveDetected,
            live_matched_corners: liveDetected ? 54 : 0,
            skew_diversity_ok: liveDetected,
            ready_to_solve: liveDetected,
          },
        }),
      );

      // Compact active layout classes (no redundant nested Active Calibration Session fieldset)
      expect(html).toContain('class="cal-active-panel"');
      expect(html).not.toContain('Active Calibration Session');
      expect(html).toContain('class="cal-session-header"');
      expect(html).toContain('class="cal-detect-row"');
      expect(html).toContain('class="cal-instruction"');
      expect(html).toContain('class="cal-progress-bar"');
      expect(html).toContain('class="cal-coverage-row"');
      expect(html).toContain('class="cal-checklist"');
      expect(html).toContain('cal-delete-btn');

      // Backend 1-sample coverage (.cal-cell-covered) vs optional extra depth (.cal-cell-extra)
      expect(html).toContain('cal-cell-covered');
      expect(html).toContain('cal-cell-extra');
      if (!liveDetected) {
        // Next uncovered corner (0,2) highlighted as target when not ready_to_solve
        expect(html).toContain('cal-cell-target');
      }

      // Secondary disclosures collapsed by default during capture
      expect(html).toContain('Captured samples (1)');
      expect(html).toContain('Board settings');
      expect(html).toContain('Saved calibrations (1)');
      expect(html).not.toMatch(/<details[^>]*\bopen\b/);

      // Pinned footer contains Auto-Capture switch, reserved status slot, full-width Capture Sample, and 2-col Solve/Cancel
      expect(html).toMatch(
        /<div class="drawer-sticky-footer cal-session-footer">[\s\S]*?Auto-Capture[\s\S]*?role="switch"[\s\S]*?cal-footer-status[\s\S]*?cal-btn-capture[\s\S]*?cal-spinner[\s\S]*?Capture Sample[\s\S]*?cal-secondary-actions[\s\S]*?Solve Calibration[\s\S]*?cal-btn-cancel[\s\S]*?Cancel[\s\S]*?<\/div>/,
      );

      // Discard confirmation dialog guards against accidentally discarding captured samples
      expect(html).toContain('Discard Captured Samples?');
      expect(html).toContain('Keep Capturing');
      expect(html).toContain('Discard &amp; Cancel');
    }

    // When min_samples is reached but ready_to_solve is false, remaining requirement is clearly explained
    const needTiltHtml = renderCalibrationTab(
      makeCamera({
        calibration_session: {
          ...activeBase,
          samples_captured: 12,
          min_samples: 12,
          coverage_grid: [2, 1, 2, 1, 2, 1, 2, 0, 1],
          scale_buckets: {near: 4, mid: 8, far: 0},
          skew_diversity_ok: false,
          ready_to_solve: false,
          live_board_detected: true,
          live_matched_corners: 54,
        },
      }),
    );
    expect(needTiltHtml).toContain('Tilt the board 25–35°');
  });

  it('orders the Review stage verdict immediately at the top above board settings and sample history, distinguishes RAM vs saved vs rejected, and collapses residuals', () => {
    const solvedSession = {
      active: false,
      resolution_key: '1280x720',
      samples_captured: 12,
      min_samples: 12,
      coverage_grid: [2, 1, 2, 1, 2, 1, 2, 1, 1],
      scale_buckets: {near: 4, mid: 4, far: 4},
      skew_diversity_ok: true,
      ready_to_solve: false,
      guidance: '',
      last_reproj_error_px: 0.21,
      held_out_reproj_error_px: 0.25,
      max_corner_uncertainty_px: 0.34,
      fx_uncertainty_px: 1.1,
      fy_uncertainty_px: 1.08,
      cx_uncertainty_px: 0.55,
      cy_uncertainty_px: 0.52,
      per_view_errors_px: [0.19, 0.24, 0.2],
      last_quality_label: 'Good' as const,
      applied_to_config: true,
      error: null,
      samples: [
        {id: 1, cell_row: 0, cell_col: 0, scale_bucket: 'near' as const, skewed: true, reproj_error_px: 0.19},
      ],
    };

    // 1. Applied in RAM (unsaved) -> verdict first, Save to Mac mini inline CTA, residuals inside collapsed <details>
    const ramHtml = renderCalibrationTab(
      makeCamera({calibration_session: solvedSession}),
      {unsavedChanges: true},
    );
    const verdictIdx = ramHtml.indexOf('class="cal-verdict-card');
    const samplesIdx = ramHtml.indexOf('Captured samples (1)');
    const boardIdx = ramHtml.indexOf('Board settings');
    expect(verdictIdx).toBeGreaterThan(-1);
    expect(verdictIdx).toBeLessThan(samplesIdx);
    expect(verdictIdx).toBeLessThan(boardIdx);
    expect(ramHtml).toContain('Applied in memory (unsaved)');
    expect(ramHtml).toContain('Save to Mac mini');
    expect(ramHtml).toContain('Residuals &amp; uncertainty');
    expect(ramHtml).not.toMatch(/<details[^>]*\bopen\b/);

    // 2. Saved to disk -> clear persisted state with no unsaved CTA
    const savedHtml = renderCalibrationTab(
      makeCamera({calibration_session: solvedSession}),
      {unsavedChanges: false},
    );
    expect(savedHtml).toContain('Applied and saved to disk on Mac mini.');
    expect(savedHtml).not.toContain('Applied in memory (unsaved)');

    // 3. Rejected when no prior calibration exists -> explains pose remains disabled
    const rejectedNoPriorHtml = renderCalibrationTab(
      makeCamera({
        calibrated_for_resolution: false,
        calibrations: {},
        calibration_session: {
          ...solvedSession,
          last_reproj_error_px: 1.05,
          last_quality_label: 'Poor',
          applied_to_config: false,
          apply_rejected_reason: 'Poor reprojection error',
        },
      }),
    );
    expect(rejectedNoPriorHtml).toContain('Rejected — NOT applied to active config.');
    expect(rejectedNoPriorHtml).toContain('Poor reprojection error');
    expect(rejectedNoPriorHtml).toContain('No previous calibration exists for 1280x720');
  });
});
