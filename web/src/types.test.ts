import {describe, expect, it} from 'vitest';
import {
  clampCpuThreads,
  clampDecisionMargin,
  clampHighAmbiguityWarn,
  clampMaxHamming,
  clampMaxReprojErrorPx,
  clampMaxSingleTagAmbiguity,
  clampMaxTagRangeM,
  clampMinTagPx,
  clampQuadDecimate,
  clampQuadSigmaPx,
  clampSingleTagTrustScale,
  clampToBounds,
  decodeVis2Packet,
  DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
  DEFAULT_ASYNC_ML_TARGET_FPS,
  DEFAULT_BANDWIDTH_CAP_KBPS,
  DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS,
  DEFAULT_CHARUCO_COLS,
  DEFAULT_CHARUCO_MARKER_SIZE_M,
  DEFAULT_CHARUCO_ROWS,
  DEFAULT_CHARUCO_SQUARE_SIZE_M,
  DEFAULT_CHECKERBOARD_COLS,
  DEFAULT_CHECKERBOARD_ROWS,
  DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
  DEFAULT_CIRCLES_COLS,
  DEFAULT_CIRCLES_DIAMETER_M,
  DEFAULT_CIRCLES_ROWS,
  DEFAULT_CIRCLES_SPACING_M,
  DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
  DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
  DEFAULT_FMS_STREAM_POLICY,
  DEFAULT_HIGH_AMBIGUITY_WARN,
  DEFAULT_HTTP_PORT,
  DEFAULT_MAX_REPROJ_ERROR_PX,
  DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
  DEFAULT_MAX_TAG_RANGE_M,
  DEFAULT_ML_CONFIDENCE_THRESHOLD,
  DEFAULT_ML_INPUT_HEIGHT_PX,
  DEFAULT_ML_INPUT_WIDTH_PX,
  DEFAULT_ML_MAX_DETECTIONS,
  DEFAULT_ML_NMS_IOU_THRESHOLD,
  DEFAULT_NT4_PORT,
  DEFAULT_SINGLE_TAG_TRUST_SCALE,
  DEFAULT_SLAM_EDGE_GRAD,
  DEFAULT_SLAM_MAP_CONFIG,
  DEFAULT_SLAM_SAMPLE_STRIDE_PX,
  DEFAULT_SLAM_VOXEL_HITS,
  DEFAULT_SLAM_VOXEL_SIZE_M,
  FRC_APRILTAG_SIZE_M,
  FRC_VH109_RADIO_LIMIT_KBPS,
  getCameraDisplayRotationDeg,
  getFieldBounds,
  GOOD_CALIBRATION_RMS_PX,
  inferFieldOriginConvention,
  isCameraConfigured,
  isCameraPoseCapable,
  isCameraUpsideDown,
  isFusionState,
  isValidFmsStreamPolicy,
  MAX_BLUR_CAPPED_MAX_EXPOSURE_MS,
  MAX_CHARUCO_DIM,
  MAX_CHARUCO_MARKER_RATIO,
  MAX_CHARUCO_SQUARE_SIZE_M,
  MAX_CHECKERBOARD_DIM,
  MAX_CHECKERBOARD_SQUARE_SIZE_M,
  MAX_CIRCLES_COLS,
  MAX_CIRCLES_ROWS,
  MAX_CIRCLES_SPACING_M,
  MAX_CPU_THREADS,
  MAX_DECISION_MARGIN,
  MAX_HAMMING_BITS,
  MAX_IMAGE_DIMENSION_PX,
  MAX_MODEL_UPLOAD_BYTES,
  MAX_QUAD_DECIMATE,
  MAX_QUAD_SIGMA_PX,
  MAX_SLAM_EDGE_GRAD,
  MAX_SLAM_VOXEL_HITS,
  MAX_STAGE_TARGET_FPS,
  MAX_TAG_SIZE_PX,
  MIN_BLUR_CAPPED_MAX_EXPOSURE_MS,
  MIN_CHARUCO_DIM,
  MIN_CHARUCO_SQUARE_SIZE_M,
  MIN_CHECKERBOARD_DIM,
  MIN_CHECKERBOARD_SQUARE_SIZE_M,
  MIN_CIRCLES_COLS,
  MIN_CIRCLES_ROWS,
  MIN_CIRCLES_SPACING_M,
  MIN_CPU_THREADS,
  MIN_DECISION_MARGIN,
  MIN_HAMMING_BITS,
  MIN_QUAD_DECIMATE,
  MIN_QUAD_SIGMA_PX,
  MIN_SLAM_EDGE_GRAD,
  MIN_SLAM_VOXEL_HITS,
  MIN_STAGE_TARGET_FPS,
  MIN_TAG_SIZE_PX,
  normalizeAssetCatalog,
  normalizeCameraState,
  normalizeDepthMapResult,
  normalizeDetectorSettings,
  normalizeField3dState,
  normalizeFmsState,
  normalizeFmsStreamPolicy,
  normalizeFusionState,
  normalizeMatchListResponse,
  normalizeMatchManifest,
  normalizeMatchOverlaysResponse,
  normalizeMatchRecordingConfig,
  normalizeMatchRecordingStatus,
  normalizeMatchTelemetryResponse,
  normalizeMlCapabilities,
  normalizePipelineStages,
  normalizeSlamMapConfig,
  normalizeSlamScaleMethod,
  normalizeStageResults,
  pipelineNeedsColorFrames,
  POOR_CALIBRATION_RMS_PX,
  resolveCapabilityBounds,
  resolveFmsStreamActiveMode,
  resolveRadioBandwidthLimitKbps,
  STALE_FRAME_THRESHOLD_MS,
  UNKNOWN_REPROJ_ERROR_PX,
  VIS2_FLAG_JPEG,
  VIS2_FLAG_THUMB,
  VIS2_HEADER_BYTES,
  VIS2_MAGIC,
  VIS2_OFFSET_FLAGS,
  VIS2_OFFSET_HEIGHT,
  VIS2_OFFSET_JSON_LEN,
  VIS2_OFFSET_MAGIC,
  VIS2_OFFSET_PIXEL_LEN,
  VIS2_OFFSET_WIDTH,
  type AppSnapshot,
  type CalibrationSampleEntry,
  type CameraCalibrationEntry,
  type CameraState,
  type FieldSpec,
} from './types';

function encodeVis2Packet(
  meta: unknown,
  pixels: Uint8Array,
  opts: {width?: number; height?: number; flags?: number; magic?: number} = {},
): ArrayBuffer {
  const jsonStr = typeof meta === 'string' ? meta : JSON.stringify(meta);
  const jsonBytes = new TextEncoder().encode(jsonStr);
  const total = VIS2_HEADER_BYTES + jsonBytes.byteLength + pixels.byteLength;
  const buf = new ArrayBuffer(total);
  const view = new DataView(buf);
  view.setUint32(VIS2_OFFSET_MAGIC, opts.magic ?? VIS2_MAGIC, true);
  view.setUint32(VIS2_OFFSET_FLAGS, opts.flags ?? 0, true);
  view.setUint32(VIS2_OFFSET_WIDTH, opts.width ?? 640, true);
  view.setUint32(VIS2_OFFSET_HEIGHT, opts.height ?? 360, true);
  view.setUint32(VIS2_OFFSET_JSON_LEN, jsonBytes.byteLength, true);
  view.setUint32(VIS2_OFFSET_PIXEL_LEN, pixels.byteLength, true);
  const bytes = new Uint8Array(buf);
  bytes.set(jsonBytes, VIS2_HEADER_BYTES);
  bytes.set(pixels, VIS2_HEADER_BYTES + jsonBytes.byteLength);
  return buf;
}

describe('getCameraDisplayRotationDeg & isCameraUpsideDown', () => {
  it('returns 0 (and false) for null, undefined, or non-finite extrinsics', () => {
    expect(getCameraDisplayRotationDeg(null)).toBe(0);
    expect(getCameraDisplayRotationDeg(undefined)).toBe(0);
    expect(getCameraDisplayRotationDeg({})).toBe(0);
    expect(getCameraDisplayRotationDeg({roll_deg: Number.NaN})).toBe(0);
    expect(getCameraDisplayRotationDeg({roll_rad: Number.POSITIVE_INFINITY})).toBe(0);
    expect(getCameraDisplayRotationDeg({pitch_deg: Number.NaN, roll_deg: 180})).toBe(0);
    expect(isCameraUpsideDown(null)).toBe(false);
    expect(isCameraUpsideDown({roll_deg: Number.NaN})).toBe(false);
  });

  it('snaps 0°, +90° (portrait CW), 180°, and -90° (270° portrait) mounts accurately', () => {
    expect(getCameraDisplayRotationDeg({roll_deg: 0, pitch_deg: 0, yaw_deg: 0})).toBe(0);
    expect(getCameraDisplayRotationDeg({roll_deg: 360})).toBe(0);
    expect(getCameraDisplayRotationDeg({roll_deg: 90})).toBe(90);
    expect(getCameraDisplayRotationDeg({roll_deg: -90})).toBe(270);
    expect(getCameraDisplayRotationDeg({roll_deg: 270})).toBe(270);
    expect(getCameraDisplayRotationDeg({roll_deg: 180})).toBe(180);
    expect(getCameraDisplayRotationDeg({roll_deg: -180})).toBe(180);
    expect(getCameraDisplayRotationDeg({roll_deg: 540})).toBe(180);

    expect(isCameraUpsideDown({roll_deg: 0})).toBe(false);
    expect(isCameraUpsideDown({roll_deg: 90})).toBe(false);
    expect(isCameraUpsideDown({roll_deg: -90})).toBe(false);
    expect(isCameraUpsideDown({roll_deg: 180})).toBe(true);
    expect(isCameraUpsideDown({roll_deg: -180})).toBe(true);
    expect(isCameraUpsideDown({roll_deg: 540})).toBe(true);
  });

  it('produces identical display rotation for equivalent Euler angles (roll+180, 180-pitch, yaw+180)', () => {
    const cases: Array<[number, number, number, 0 | 90 | 180 | 270]> = [
      [0, 0, 0, 0],
      [0, 15, 30, 0],
      [90, 10, -25, 90],
      [180, -12, 45, 180],
      [-90, 8, 120, 270],
    ];
    for (const [roll, pitch, yaw, expected] of cases) {
      const a = getCameraDisplayRotationDeg({
        roll_deg: roll,
        pitch_deg: pitch,
        yaw_deg: yaw,
      });
      const b = getCameraDisplayRotationDeg({
        roll_deg: roll + 180,
        pitch_deg: 180 - pitch,
        yaw_deg: yaw + 180,
      });
      expect(a).toBe(expected);
      expect(b).toBe(expected);
    }
    // Specifically: (180, 180, 180) is an upright camera, not upside-down!
    expect(isCameraUpsideDown({roll_deg: 180, pitch_deg: 180, yaw_deg: 180})).toBe(false);
  });

  it('returns 0 when camera looks nearly straight up/down (pitch ≈ ±90°) regardless of roll', () => {
    for (const pitch of [90, -90, 85, -85, 80, -80]) {
      for (const roll of [0, 90, 180, -90]) {
        expect(
          getCameraDisplayRotationDeg({
            roll_deg: roll,
            pitch_deg: pitch,
            yaw_deg: 42,
          }),
        ).toBe(0);
      }
    }
  });

  it('falls back to radians when *_deg fields are absent', () => {
    expect(getCameraDisplayRotationDeg({roll_rad: 0})).toBe(0);
    expect(getCameraDisplayRotationDeg({roll_rad: Math.PI / 2})).toBe(90);
    expect(getCameraDisplayRotationDeg({roll_rad: -Math.PI / 2})).toBe(270);
    expect(getCameraDisplayRotationDeg({roll_rad: Math.PI})).toBe(180);
    expect(isCameraUpsideDown({roll_rad: Math.PI})).toBe(true);
    expect(isCameraUpsideDown({roll_rad: Math.PI / 2})).toBe(false);
  });
});

describe('resolveCapabilityBounds & clampToBounds', () => {
  it('uses safe defaults when capability bounds are absent or non-finite', () => {
    const b = resolveCapabilityBounds(undefined);
    expect(b.minExposureMs).toBe(0.1);
    expect(b.maxExposureMs).toBe(100);
    expect(b.exposureStepMs).toBe(0.1);
    expect(b.minGain).toBe(0);
    expect(b.maxGain).toBe(100);
    expect(b.gainStep).toBe(1);

    const bBad = resolveCapabilityBounds({
      min_exposure_ms: Number.NaN,
      max_exposure_ms: Number.POSITIVE_INFINITY,
      min_gain: Number.NaN,
      max_gain: Number.NEGATIVE_INFINITY,
    });
    expect(bBad.minExposureMs).toBe(0.1);
    expect(bBad.maxExposureMs).toBe(100);
    expect(bBad.minGain).toBe(0);
    expect(bBad.maxGain).toBe(100);
  });

  it('enforces minimum floor and non-degenerate max > min, and clamps out-of-range/non-finite values', () => {
    const b = resolveCapabilityBounds({
      manual_exposure_supported: true,
      manual_gain_supported: true,
      min_exposure_ms: 0.001, // clamped up to 0.05 floor
      max_exposure_ms: 0.02, // bumped above minExposureMs
      min_gain: 12,
      max_gain: 10, // inverted -> bumped to minGain + 1 = 13
      notice: '',
    });
    expect(b.minExposureMs).toBe(0.05);
    expect(b.maxExposureMs).toBeCloseTo(0.15, 6);
    expect(b.minGain).toBe(12);
    expect(b.maxGain).toBe(13);
    expect(b.gainStep).toBe(0.5);

    expect(b.clampExposureMs(0.01)).toBe(0.05);
    expect(b.clampExposureMs(999)).toBeCloseTo(0.15, 6);
    expect(b.clampExposureMs(Number.NaN)).toBe(0.05);
    expect(b.clampGain(12.5)).toBe(12.5);
    expect(b.clampGain(-5)).toBe(12);
    expect(b.clampGain(50)).toBe(13);
    expect(clampToBounds(Number.POSITIVE_INFINITY, 1, 10)).toBe(10);
    expect(clampToBounds(Number.NEGATIVE_INFINITY, 1, 10)).toBe(1);
  });
});

describe('clampMaxHamming', () => {
  it('preserves valid hamming values 0 through 3 without clamping 3 down to 2', () => {
    expect(MAX_HAMMING_BITS).toBe(3);
    expect(clampMaxHamming(0)).toBe(0);
    expect(clampMaxHamming(1)).toBe(1);
    expect(clampMaxHamming(2)).toBe(2);
    expect(clampMaxHamming(3)).toBe(3);
  });

  it('clamps values above 3 to 3 and invalid/negative values to 0', () => {
    expect(clampMaxHamming(4)).toBe(3);
    expect(clampMaxHamming(99)).toBe(3);
    expect(clampMaxHamming(Number.POSITIVE_INFINITY)).toBe(3);
    expect(clampMaxHamming(-1)).toBe(0);
    expect(clampMaxHamming(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(clampMaxHamming(Number.NaN)).toBe(0);
    expect(clampMaxHamming(2.6)).toBe(3);
    expect(clampMaxHamming(1.4)).toBe(1);
  });
});

describe('normalizeCameraState', () => {
  const baseCam = {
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
    stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
    latest_result: null,
  } as CameraState;

  it('defaults missing status to unknown and enforces disabled/fault/stale precedence', () => {
    expect(
      normalizeCameraState({
        ...baseCam,
        status: undefined as unknown as CameraState['status'],
      }).status,
    ).toBe('unknown');

    expect(
      normalizeCameraState({...baseCam, enabled: false, status: 'ok'}).status,
    ).toBe('disabled');

    expect(
      normalizeCameraState({
        ...baseCam,
        status: 'ok',
        os_fault: 'permission_denied',
      }).status,
    ).toBe('fault');

    expect(
      normalizeCameraState({
        ...baseCam,
        status: 'ok',
        frame_age_ms: 501,
      }).status,
    ).toBe('stale');
  });

  it('preserves high_ambiguity_warning on normalized latest_result', () => {
    const normalized = normalizeCameraState({
      ...baseCam,
      latest_result: {
        high_ambiguity_warning: true,
        pose_trust: 'single_tag_low_trust',
        calibrated_for_resolution: true,
        frame_age_ms: 12,
      } as unknown as CameraState['latest_result'],
    });
    expect(normalized.latest_result?.high_ambiguity_warning).toBe(true);
    expect(normalized.latest_result?.pose_trust).toBe('single_tag_low_trust');
  });

  it('preserves calibration held-out CV, Schur uncertainty, and per-snapshot sample metrics', () => {
    const sample: CalibrationSampleEntry = {
      id: 3,
      cell_row: 1,
      cell_col: 2,
      scale_bucket: 'mid',
      skewed: true,
      reproj_error_px: 0.28,
    };
    const record: CameraCalibrationEntry = {
      width: 1280,
      height: 720,
      distortion_model: 'brown_conrady',
      fx: 825.0,
      fy: 824.5,
      cx: 640.0,
      cy: 360.0,
      reproj_error_px: 0.22,
      held_out_reproj_error_px: 0.27,
      max_corner_uncertainty_px: 0.45,
      fx_uncertainty_px: 1.75,
      fy_uncertainty_px: 1.72,
      cx_uncertainty_px: 0.89,
      cy_uncertainty_px: 0.84,
      quality_label: 'Good',
      timestamp_iso: '2026-04-01T00:00:00Z',
    };
    const normalized = normalizeCameraState({
      ...baseCam,
      calibrations: {'1280x720': record},
      calibration_session: {
        ...baseCam.calibration_session,
        held_out_reproj_error_px: -1,
        max_corner_uncertainty_px: 0.45,
        fx_uncertainty_px: 1.75,
        fy_uncertainty_px: 1.72,
        cx_uncertainty_px: 0.89,
        cy_uncertainty_px: 0.84,
        samples: [sample],
        board_spec: {
          board_type: 'checkerboard',
          cols: DEFAULT_CHECKERBOARD_COLS,
          rows: DEFAULT_CHECKERBOARD_ROWS,
          tag_size_m: DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: DEFAULT_CHECKERBOARD_SQUARE_SIZE_M,
        },
        live_preview_corners: [
          [100.5, 200.25],
          [140.5, 200.25],
        ],
        live_preview_corner_ids: [0, 1],
      },
    });

    expect(normalized.calibrations['1280x720'].held_out_reproj_error_px).toBe(0.27);
    expect(normalized.calibrations['1280x720'].max_corner_uncertainty_px).toBe(0.45);
    expect(normalized.calibrations['1280x720'].fx_uncertainty_px).toBe(1.75);
    expect(normalized.calibrations['1280x720'].cy_uncertainty_px).toBe(0.84);
    expect(normalized.calibration_session.held_out_reproj_error_px).toBe(-1);
    expect(normalized.calibration_session.samples).toEqual([sample]);
    expect(normalized.calibration_session.board_spec?.board_type).toBe('checkerboard');
    expect(normalized.calibration_session.board_spec?.square_size_m).toBe(0.024);
    expect(normalized.calibration_session.live_preview_corners).toEqual([
      [100.5, 200.25],
      [140.5, 200.25],
    ]);
    expect(normalized.calibration_session.live_preview_corner_ids).toEqual([0, 1]);
  });

  it('preserves extrinsics: null, raw_invalid_extrinsics, and extrinsics_error without substituting zeros', () => {
    const normalized = normalizeCameraState({
      ...baseCam,
      extrinsics: null,
      extrinsics_valid: false,
      raw_invalid_extrinsics: {x_m: 99, y_m: 0.2},
      extrinsics_error: 'extrinsics.x_m out of range',
    });
    expect(normalized.extrinsics).toBeNull();
    expect(normalized.extrinsics_valid).toBe(false);
    expect(normalized.raw_invalid_extrinsics).toEqual({x_m: 99, y_m: 0.2});
    expect(normalized.extrinsics_error).toBe('extrinsics.x_m out of range');
  });

  it('supports layout_sha256, layout_hash, layout_version, origin_convention, and field_image on FieldSpec / AppSnapshot.field', () => {
    const field: FieldSpec = {
      name: '2026 FRC Rebuilt Welded',
      length_m: 16.541,
      width_m: 8.069,
      origin_convention: 'field_center',
      field_image: {
        path: '2026-rebuilt.png',
        top_px: 121,
        left_px: 254,
        bottom_px: 1917,
        right_px: 3951,
      },
      layout_sha256: '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
      layout_hash: '0123456789abcdef',
      layout_version: '2026.1',
      tags: [],
    };
    const partialSnap: Pick<AppSnapshot, 'field'> = {field};
    expect(partialSnap.field.layout_hash).toHaveLength(16);
    expect(partialSnap.field.layout_sha256).toHaveLength(64);
    expect(partialSnap.field.layout_version).toBe('2026.1');
    expect(partialSnap.field.origin_convention).toBe('field_center');
    expect(partialSnap.field.field_image?.path).toBe('2026-rebuilt.png');
  });

  it('infers field origin convention and bounds accurately across explicit, 2027 center, legacy blue-wall, and empty layouts', () => {
    // Explicit origin_convention always wins
    expect(
      inferFieldOriginConvention({
        length_m: 16.541,
        width_m: 8.069,
        origin_convention: 'blue_wall',
        tags: [{id: 1, x_m: -3.6, y_m: -3.4, z_m: 0.9, yaw_rad: 0, size_m: 0.1651}],
      }),
    ).toBe('blue_wall');

    // Negative tag coordinate infers field_center
    const centerBounds = getFieldBounds({
      length_m: 16.541,
      width_m: 8.069,
      tags: [{id: 1, x_m: -3.6, y_m: 0.2, z_m: 0.9, yaw_rad: 0, size_m: 0.1651}],
    });
    expect(centerBounds).toEqual({
      minX: -16.541 / 2,
      maxX: 16.541 / 2,
      minY: -8.069 / 2,
      maxY: 8.069 / 2,
      lengthM: 16.541,
      widthM: 8.069,
      origin: 'field_center',
    });

    // Legacy positive-only tag beyond L/2 or W/2 infers blue_wall
    const legacyBounds = getFieldBounds({
      length_m: 16.541,
      width_m: 8.069,
      tags: [{id: 13, x_m: 16.53, y_m: 7.4, z_m: 0.55, yaw_rad: Math.PI, size_m: 0.1651}],
    });
    expect(legacyBounds).toEqual({
      minX: 0,
      maxX: 16.541,
      minY: 0,
      maxY: 8.069,
      lengthM: 16.541,
      widthM: 8.069,
      origin: 'blue_wall',
    });

    // Empty / null field defaults to 2027 field_center
    expect(inferFieldOriginConvention(null)).toBe('field_center');
    expect(
      inferFieldOriginConvention({length_m: 16.541, width_m: 8.069, tags: []}),
    ).toBe('field_center');
  });
});

describe('decodeVis2Packet', () => {
  it('round-trips valid Gray8 and JPEG packets over varied lengths', () => {
    for (let i = 0; i < 20; i++) {
      const width = 160 + i * 32;
      const height = 120 + i * 16;
      const isThumb = i % 2 === 0;
      const isJpeg = i % 3 === 0;
      const flags = (isThumb ? VIS2_FLAG_THUMB : 0) | (isJpeg ? VIS2_FLAG_JPEG : 0);
      const pixels = new Uint8Array(64 + i * 13);
      for (let k = 0; k < pixels.length; k++) pixels[k] = (i * 17 + k) & 0xff;

      const meta = {
        stable_key: `cam-${i}`,
        camera_name: `Camera ${i}`,
        is_thumb: isThumb,
        is_jpeg: isJpeg,
        source_width: 1280,
        source_height: 720,
        frame_age_ms: 14,
        actual_fps: 59.8,
        latency_ms: 1.9,
        estimated_bitrate_kbps: 420,
        status: 'ok',
        os_fault: 'none',
        identify_active: false,
        calibrated_for_resolution: true,
        result: {
          sequence: 100 + i,
          calibrated_for_resolution: true,
          pose_trust: 'multi_tag',
          frame_age_ms: 14,
          tags: [],
          objects: [],
        },
      };

      const pkt = decodeVis2Packet(encodeVis2Packet(meta, pixels, {width, height, flags}));
      expect(pkt).not.toBeNull();
      expect(pkt!.width).toBe(width);
      expect(pkt!.height).toBe(height);
      expect(pkt!.isThumb).toBe(isThumb);
      expect(pkt!.isJpeg).toBe(isJpeg);
      expect(pkt!.pixels).toEqual(pixels);
      expect(pkt!.meta.stable_key).toBe(`cam-${i}`);
      expect(pkt!.meta.status).toBe('ok');
      expect(pkt!.meta.os_fault).toBe('none');
      expect(pkt!.meta.calibrated_for_resolution).toBe(true);
    }
  });

  it('rejects truncated, invalid-magic, overflow, and non-object JSON metadata cleanly without throwing', () => {
    expect(decodeVis2Packet(new ArrayBuffer(0))).toBeNull();
    expect(decodeVis2Packet(new ArrayBuffer(VIS2_HEADER_BYTES - 1))).toBeNull();

    // Bad magic
    expect(
      decodeVis2Packet(encodeVis2Packet({}, new Uint8Array(0), {magic: 0x31534956})),
    ).toBeNull();

    // Truncated payload / overflow lengths
    const valid = encodeVis2Packet({stable_key: 'a'}, new Uint8Array(10));
    expect(decodeVis2Packet(valid.slice(0, valid.byteLength - 1))).toBeNull();

    const overflowBuf = new ArrayBuffer(VIS2_HEADER_BYTES + 4);
    const dv = new DataView(overflowBuf);
    dv.setUint32(VIS2_OFFSET_MAGIC, VIS2_MAGIC, true);
    dv.setUint32(VIS2_OFFSET_JSON_LEN, 0xffffffff, true);
    dv.setUint32(VIS2_OFFSET_PIXEL_LEN, 10, true);
    expect(decodeVis2Packet(overflowBuf)).toBeNull();

    // Malformed JSON and non-object JSON (null, array, number, string, boolean)
    for (const badMeta of ['{not json', 'null', '[]', '123', '"hello"', 'true']) {
      expect(decodeVis2Packet(encodeVis2Packet(badMeta, new Uint8Array(0)))).toBeNull();
    }
  });

  it('never defaults missing critical fields (calibrated_for_resolution, status, os_fault, frame_age_ms) to healthy', () => {
    const pkt = decodeVis2Packet(
      encodeVis2Packet({stable_key: 'cam-drift', result: null}, new Uint8Array(0)),
    );
    expect(pkt).not.toBeNull();
    expect(pkt!.meta.calibrated_for_resolution).toBe(false);
    expect(pkt!.meta.result.calibrated_for_resolution).toBe(false);
    expect(pkt!.meta.status).toBe('unknown');
    expect(pkt!.meta.os_fault).toBe('unknown');
    expect(pkt!.meta.frame_age_ms).toBeGreaterThan(500);
    expect(pkt!.meta.result.pose.valid).toBe(false);
  });

  it('filters out null and non-object elements from result.tags and result.objects', () => {
    const pkt = decodeVis2Packet(
      encodeVis2Packet(
        {
          stable_key: 'cam-0',
          status: 'ok',
          os_fault: 'none',
          calibrated_for_resolution: true,
          frame_age_ms: 10,
          result: {
            calibrated_for_resolution: true,
            frame_age_ms: 10,
            unknown_tag_ids: [null, 'bad', 4],
            tags: [
              null,
              'bad',
              123,
              [],
              {
                tag_id: 4,
                valid: true,
                corners_px: [10, 10, 20, 10, 20, 20, 10, 20],
                center_px: [15, 15],
                range_m: 1.5,
                ambiguity: 0.05,
              },
            ],
            objects: [
              null,
              'bad',
              {label: 'missing-bbox'},
              {label: 'Fuel', confidence: 0.9, bbox_px: [1, 2, 3, 4]},
            ],
          },
        },
        new Uint8Array(0),
      ),
    );
    expect(pkt).not.toBeNull();
    expect(pkt!.meta.result.tags).toHaveLength(1);
    expect(pkt!.meta.result.tags[0].tag_id).toBe(4);
    expect(pkt!.meta.result.objects).toHaveLength(1);
    expect(pkt!.meta.result.objects[0].label).toBe('Fuel');
    expect(pkt!.meta.result.unknown_tag_ids).toEqual([4]);

    const onlyNulls = decodeVis2Packet(
      encodeVis2Packet(
        {
          stable_key: 'cam-0',
          result: {tags: [null], objects: [null]},
        },
        new Uint8Array(0),
      ),
    );
    expect(onlyNulls).not.toBeNull();
    expect(onlyNulls!.meta.result.tags).toEqual([]);
    expect(onlyNulls!.meta.result.objects).toEqual([]);
  });

  it('keeps VIS2 header layout offsets and shared domain constants synchronized with C++ server', () => {
    expect(VIS2_HEADER_BYTES).toBe(24);
    expect(VIS2_OFFSET_MAGIC).toBe(0);
    expect(VIS2_OFFSET_FLAGS).toBe(4);
    expect(VIS2_OFFSET_WIDTH).toBe(8);
    expect(VIS2_OFFSET_HEIGHT).toBe(12);
    expect(VIS2_OFFSET_JSON_LEN).toBe(16);
    expect(VIS2_OFFSET_PIXEL_LEN).toBe(20);
    expect(STALE_FRAME_THRESHOLD_MS).toBe(500);
    expect(DEFAULT_HTTP_PORT).toBe(5805);
    expect(DEFAULT_NT4_PORT).toBe(5810);
    expect(FRC_VH109_RADIO_LIMIT_KBPS).toBe(7000);
    expect(DEFAULT_BANDWIDTH_CAP_KBPS).toBe(5000);
    expect(DEFAULT_FMS_STREAM_POLICY).toBe('low_bw');
    expect(FRC_APRILTAG_SIZE_M).toBe(0.1651);
    expect(GOOD_CALIBRATION_RMS_PX).toBe(0.35);
    expect(POOR_CALIBRATION_RMS_PX).toBe(0.8);
    expect(UNKNOWN_REPROJ_ERROR_PX).toBe(-1);
    expect(MAX_IMAGE_DIMENSION_PX).toBe(16384);
    expect(MIN_QUAD_DECIMATE).toBe(1);
    expect(MAX_QUAD_DECIMATE).toBe(8);
    expect(MIN_QUAD_SIGMA_PX).toBe(0);
    expect(MAX_QUAD_SIGMA_PX).toBe(5);
    expect(MIN_CPU_THREADS).toBe(1);
    expect(MAX_CPU_THREADS).toBe(16);
    expect(MIN_HAMMING_BITS).toBe(0);
    expect(MAX_HAMMING_BITS).toBe(3);
    expect(MIN_DECISION_MARGIN).toBe(0);
    expect(MAX_DECISION_MARGIN).toBe(200);
    expect(MIN_TAG_SIZE_PX).toBe(6);
    expect(MAX_TAG_SIZE_PX).toBe(200);
    expect(DEFAULT_CHECKERBOARD_COLS).toBe(9);
    expect(DEFAULT_CHECKERBOARD_ROWS).toBe(6);
    expect(MIN_CHECKERBOARD_DIM).toBe(3);
    expect(MAX_CHECKERBOARD_DIM).toBe(20);
    expect(DEFAULT_CHECKERBOARD_SQUARE_SIZE_M).toBe(0.024);
    expect(MIN_CHECKERBOARD_SQUARE_SIZE_M).toBe(0.005);
    expect(MAX_CHECKERBOARD_SQUARE_SIZE_M).toBe(1.0);
    expect(DEFAULT_CHARUCO_COLS).toBe(9);
    expect(DEFAULT_CHARUCO_ROWS).toBe(6);
    expect(MIN_CHARUCO_DIM).toBe(3);
    expect(MAX_CHARUCO_DIM).toBe(20);
    expect(DEFAULT_CHARUCO_SQUARE_SIZE_M).toBe(0.025);
    expect(DEFAULT_CHARUCO_MARKER_SIZE_M).toBe(0.01875);
    expect(MIN_CHARUCO_SQUARE_SIZE_M).toBe(0.005);
    expect(MAX_CHARUCO_SQUARE_SIZE_M).toBe(1.0);
    expect(MAX_CHARUCO_MARKER_RATIO).toBe(0.95);
    expect(DEFAULT_CIRCLES_COLS).toBe(4);
    expect(DEFAULT_CIRCLES_ROWS).toBe(11);
    expect(MIN_CIRCLES_COLS).toBe(3);
    expect(MAX_CIRCLES_COLS).toBe(15);
    expect(MIN_CIRCLES_ROWS).toBe(3);
    expect(MAX_CIRCLES_ROWS).toBe(20);
    expect(DEFAULT_CIRCLES_SPACING_M).toBe(0.018);
    expect(DEFAULT_CIRCLES_DIAMETER_M).toBe(0.011);
    expect(MIN_CIRCLES_SPACING_M).toBe(0.005);
    expect(MAX_CIRCLES_SPACING_M).toBe(1.0);

    expect(clampQuadDecimate(0.5)).toBe(1);
    expect(clampQuadDecimate(12)).toBe(8);
    expect(clampQuadSigmaPx(-1)).toBe(0);
    expect(clampQuadSigmaPx(9.5)).toBe(5);
    expect(clampCpuThreads(0)).toBe(1);
    expect(clampCpuThreads(99)).toBe(16);
    expect(clampCpuThreads(Number.NaN)).toBe(1);
    expect(clampDecisionMargin(-5)).toBe(0);
    expect(clampDecisionMargin(999)).toBe(200);
    expect(clampMinTagPx(2)).toBe(6);
    expect(clampMinTagPx(500)).toBe(200);
    expect(clampMinTagPx(Number.NaN)).toBe(6);
    expect(DEFAULT_ML_INPUT_WIDTH_PX).toBe(640);
    expect(DEFAULT_ML_INPUT_HEIGHT_PX).toBe(640);
    expect(DEFAULT_ML_CONFIDENCE_THRESHOLD).toBe(0.5);
    expect(DEFAULT_ML_NMS_IOU_THRESHOLD).toBe(0.45);
    expect(DEFAULT_ML_MAX_DETECTIONS).toBe(32);
    expect(DEFAULT_DEPTH_PREVIEW_WIDTH_PX).toBe(48);
    expect(DEFAULT_DEPTH_PREVIEW_HEIGHT_PX).toBe(27);
    expect(DEFAULT_ASYNC_MAX_RESULT_AGE_MS).toBe(1000);
    expect(MIN_STAGE_TARGET_FPS).toBe(0);
    expect(MAX_STAGE_TARGET_FPS).toBe(240);
    expect(DEFAULT_ASYNC_ML_TARGET_FPS).toBe(15);
    expect(DEFAULT_SLAM_VOXEL_SIZE_M).toBe(0.05);
    expect(DEFAULT_SLAM_SAMPLE_STRIDE_PX).toBe(4);
    expect(MIN_SLAM_EDGE_GRAD).toBe(0);
    expect(MAX_SLAM_EDGE_GRAD).toBe(1);
    expect(DEFAULT_SLAM_EDGE_GRAD).toBe(0.1);
    expect(MIN_SLAM_VOXEL_HITS).toBe(1);
    expect(MAX_SLAM_VOXEL_HITS).toBe(20);
    expect(DEFAULT_SLAM_VOXEL_HITS).toBe(2);
    expect(MAX_MODEL_UPLOAD_BYTES).toBe(256 * 1024 * 1024);
  });

  it('normalizes pipeline_stages, pose_capable, no_apriltag, depth, stage_results, points_px, and ml_capabilities defensively', () => {
    const stages = normalizePipelineStages([
      null,
      {id: '', kind: 'apriltag', enabled: true, config: {}},
      {
        id: 'ml_depth',
        kind: 'ml_depth',
        enabled: true,
        execution_mode: 'async',
        max_result_age_ms: 800,
        target_fps: 15,
        config: {runtime: 'coreml', compute_units: 'cpu_and_ne'},
      },
      {
        id: 'color_1',
        kind: 'color',
        enabled: false,
        execution_mode: 'bogus',
        max_result_age_ms: -10,
        target_fps: 999,
        config: null,
      },
    ]);
    expect(stages).toEqual([
      {
        id: 'ml_depth',
        kind: 'ml_depth',
        enabled: true,
        execution_mode: 'async',
        max_result_age_ms: 800,
        target_fps: 15,
        config: {runtime: 'coreml', compute_units: 'cpu_and_ne'},
      },
      {
        id: 'color_1',
        kind: 'color',
        enabled: false,
        execution_mode: 'sync',
        max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
        target_fps: MAX_STAGE_TARGET_FPS,
        config: {},
      },
    ]);
    expect(pipelineNeedsColorFrames(stages)).toBe(true);
    expect(isCameraPoseCapable({pipeline_stages: stages})).toBe(false);

    // Depth normalization: clamps valid bytes & valid_roi, rejects mismatched length or NaN preview grids
    const goodDepth = normalizeDepthMapResult({
      valid: true,
      stage_id: 'ml_depth',
      runtime: 'coreml',
      source_sequence: 41,
      source_capture_ns: 99000,
      infer_time_us: 4500,
      width: 518,
      height: 518,
      unit: 'm',
      min_value: 0.5,
      max_value: 6.2,
      center_value: 2.1,
      p10_value: 0.9,
      p50_value: 2.0,
      p90_value: 4.8,
      valid_roi: [0, 0.125, 1, 0.75],
      preview_width: 2,
      preview_height: 2,
      preview_grid: [0, 128, 255, 300],
    });
    expect(goodDepth?.valid).toBe(true);
    expect(goodDepth?.valid_roi).toEqual([0, 0.125, 1, 0.75]);
    expect(goodDepth?.preview_grid).toEqual([0, 128, 255, 255]);

    const badRoiDepth = normalizeDepthMapResult({
      valid: true,
      width: 320,
      height: 180,
      min_value: 0.5,
      max_value: 5.0,
      center_value: 2.0,
      valid_roi: [0, Number.NaN, 1, 1],
    });
    expect(badRoiDepth?.valid_roi).toBeUndefined();

    // stage_results actual_fps normalization
    const normStages = normalizeStageResults([
      {
        stage_id: 'ml_depth',
        kind: 'ml_depth',
        execution_mode: 'async',
        success: true,
        error: '',
        process_us: 4500,
        actual_fps: 14.8,
        source_sequence: 49,
        source_capture_ns: 99000,
        output_count: 1,
      },
      {
        stage_id: 'bad_fps',
        kind: 'apriltag',
        execution_mode: 'sync',
        success: true,
        error: '',
        process_us: 1000,
        actual_fps: -5,
        source_sequence: 50,
        source_capture_ns: 100000,
        output_count: 2,
      },
    ]);
    expect(normStages?.[0].actual_fps).toBeCloseTo(14.8, 5);
    expect(normStages?.[1].actual_fps).toBeUndefined();

    // SLAM scale_method ('apriltag_floor') and SlamMapConfig crisp defaults + bounds
    expect(normalizeSlamScaleMethod('apriltag_floor')).toBe('apriltag_floor');
    expect(normalizeSlamMapConfig(undefined)).toEqual(DEFAULT_SLAM_MAP_CONFIG);
    const clampedSlamCfg = normalizeSlamMapConfig({
      max_depth_edge_grad: 2.5,
      min_voxel_hits: 99,
    });
    expect(clampedSlamCfg.max_depth_edge_grad).toBe(MAX_SLAM_EDGE_GRAD);
    expect(clampedSlamCfg.min_voxel_hits).toBe(MAX_SLAM_VOXEL_HITS);

    const badGridDepth = normalizeDepthMapResult({
      valid: true,
      width: 320,
      height: 180,
      min_value: 0.5,
      max_value: 5.0,
      center_value: 2.0,
      preview_width: 2,
      preview_height: 2,
      preview_grid: [10, Number.NaN, 20, 30],
    });
    expect(badGridDepth?.valid).toBe(true);
    expect(badGridDepth?.preview_grid).toBeUndefined();
    expect(badGridDepth?.preview_width).toBe(0);

    const nanStatsDepth = normalizeDepthMapResult({
      valid: true,
      width: 320,
      height: 180,
      min_value: Number.NaN,
      max_value: 5.0,
      center_value: 2.0,
    });
    expect(nanStatsDepth?.valid).toBe(false);

    // VIS2 packet with no_apriltag + depth + stage_results + filtered keypoints
    const pkt = decodeVis2Packet(
      encodeVis2Packet(
        {
          stable_key: 'cam-ml',
          status: 'ok',
          os_fault: 'none',
          calibrated_for_resolution: false,
          frame_age_ms: 12,
          result: {
            sequence: 50,
            calibrated_for_resolution: false,
            frame_age_ms: 12,
            pose_trust: 'no_apriltag',
            tags: [],
            objects: [
              {
                kind: 2,
                id: 1,
                label: 'note',
                confidence: 0.94,
                bbox_px: [10, 20, 30, 40],
                points_px: [[15, 25], ['bad', 10], [Number.NaN, 5], [22, 33]],
              },
            ],
            depth: goodDepth,
            stage_results: [
              null,
              {
                stage_id: 'ml_depth',
                kind: 'ml_depth',
                execution_mode: 'async',
                success: true,
                error: '',
                process_us: 4500,
                source_sequence: 49,
                source_capture_ns: 99000,
                output_count: 1,
              },
            ],
          },
        },
        new Uint8Array(0),
      ),
    );
    expect(pkt).not.toBeNull();
    expect(pkt!.meta.result.pose_trust).toBe('no_apriltag');
    expect(pkt!.meta.result.objects[0].points_px).toEqual([
      [15, 25],
      [22, 33],
    ]);
    expect(pkt!.meta.result.depth?.valid).toBe(true);
    expect(pkt!.meta.result.depth?.preview_grid).toEqual([0, 128, 255, 255]);
    expect(pkt!.meta.result.stage_results).toHaveLength(1);
    expect(pkt!.meta.result.stage_results?.[0]).toMatchObject({
      stage_id: 'ml_depth',
      execution_mode: 'async',
      source_sequence: 49,
    });

    const caps = normalizeMlCapabilities({
      models_dir: '/Users/frc/.config/frc-vision/models',
      runtimes: [
        {
          runtime: 'coreml',
          display_name: 'Apple CoreML',
          available: true,
          supported_extensions: ['.mlpackage', 123],
          status_note: 'Ready',
        },
      ],
      compute_units: ['cpu_and_ne', 'all'],
      models: [
        {
          name: 'yolo.mlpackage',
          path: 'yolo.mlpackage',
          runtime: 'coreml',
          format: '.mlpackage',
          size_bytes: 123456,
          modified_iso: '2026-04-01T00:00:00Z',
        },
      ],
    });
    expect(caps).toEqual({
      models_dir: '/Users/frc/.config/frc-vision/models',
      runtimes: [
        {
          runtime: 'coreml',
          display_name: 'Apple CoreML',
          available: true,
          supported_extensions: ['.mlpackage'],
          status_note: 'Ready',
        },
      ],
      compute_units: ['cpu_and_ne', 'all'],
      models: [
        {
          name: 'yolo.mlpackage',
          path: 'yolo.mlpackage',
          runtime: 'coreml',
          format: '.mlpackage',
          size_bytes: 123456,
          modified_iso: '2026-04-01T00:00:00Z',
        },
      ],
    });
  });

  it('normalizes Field3dState defensively and rejects non-objects', () => {
    expect(normalizeField3dState(null)).toBeUndefined();
    expect(normalizeField3dState('bad')).toBeUndefined();

    const parsed = normalizeField3dState({
      fields_dir: '/Users/frc/.config/frc-vision/fields',
      active_mesh: '2026_rebuilt.glb',
      metal_renderer_available: true,
      meshes: [
        {
          name: '2026_rebuilt.glb',
          path: '2026_rebuilt.glb',
          size_bytes: 4_200_000,
          modified_iso: '2026-04-15T00:00:00Z',
        },
        {name: '', path: 'invalid.glb', size_bytes: -5},
      ],
    });
    expect(parsed).toEqual({
      fields_dir: '/Users/frc/.config/frc-vision/fields',
      active_mesh: '2026_rebuilt.glb',
      metal_renderer_available: true,
      meshes: [
        {
          name: '2026_rebuilt.glb',
          path: '2026_rebuilt.glb',
          size_bytes: 4_200_000,
          modified_iso: '2026-04-15T00:00:00Z',
        },
      ],
    });
  });

  it('normalizes asset_catalog entries defensively, clamps progress_pct, and filters malformed entries', () => {
    expect(normalizeAssetCatalog(null)).toBeUndefined();
    expect(normalizeAssetCatalog('bad')).toBeUndefined();

    const parsed = normalizeAssetCatalog({
      assets: [
        null,
        {id: '', name: 'missing_id.mlpackage'},
        {
          id: 'depth_p6',
          name: 'DepthAnythingV2SmallF16P6.mlpackage',
          display_name: 'DepthAnything v2 P6',
          description: '6-bit palettized depth',
          kind: 'ml_depth',
          runtime: 'coreml',
          target_dir: 'models',
          default_sync: true,
          size_bytes: 19_000_000,
          installed: false,
          state: 'downloading',
          progress_pct: 145,
          error: '',
          recommended_config: {input_width: 518, input_height: 392},
        },
        {
          id: 'field_2026',
          name: '2026_rebuilt.glb',
          kind: 'field_3d',
          target_dir: 'fields',
          installed: true,
          state: 'bogus_state',
          size_bytes: -10,
        },
      ],
    });

    expect(parsed).toEqual([
      {
        id: 'depth_p6',
        name: 'DepthAnythingV2SmallF16P6.mlpackage',
        display_name: 'DepthAnything v2 P6',
        description: '6-bit palettized depth',
        kind: 'ml_depth',
        runtime: 'coreml',
        target_dir: 'models',
        default_sync: true,
        size_bytes: 19_000_000,
        installed: false,
        state: 'downloading',
        progress_pct: 100,
        error: '',
        recommended_config: {input_width: 518, input_height: 392},
      },
      {
        id: 'field_2026',
        name: '2026_rebuilt.glb',
        display_name: '2026_rebuilt.glb',
        description: '',
        kind: 'field_3d',
        runtime: '',
        target_dir: 'fields',
        default_sync: false,
        size_bytes: 0,
        installed: true,
        state: 'installed',
        progress_pct: 100,
        error: '',
      },
    ]);
  });

  it('clamps and normalizes pose-validation & single-tag trust detector settings and preserves single_tag_rejected pose_trust', () => {
    expect(clampMaxSingleTagAmbiguity(0)).toBe(0.01);
    expect(clampMaxSingleTagAmbiguity(2.5)).toBe(1.0);
    expect(clampMaxSingleTagAmbiguity(Number.NaN)).toBe(DEFAULT_MAX_SINGLE_TAG_AMBIGUITY);
    expect(clampHighAmbiguityWarn(-0.2)).toBe(0.0);
    expect(clampHighAmbiguityWarn(1.4)).toBe(1.0);
    expect(clampHighAmbiguityWarn(Number.NaN)).toBe(DEFAULT_HIGH_AMBIGUITY_WARN);
    expect(clampSingleTagTrustScale(0.01)).toBe(0.05);
    expect(clampSingleTagTrustScale(3.0)).toBe(1.0);
    expect(clampSingleTagTrustScale(Number.NaN)).toBe(DEFAULT_SINGLE_TAG_TRUST_SCALE);
    expect(clampMaxTagRangeM(0.1)).toBe(0.5);
    expect(clampMaxTagRangeM(99)).toBe(20.0);
    expect(clampMaxTagRangeM(Number.NaN)).toBe(DEFAULT_MAX_TAG_RANGE_M);
    expect(clampMaxReprojErrorPx(0.1)).toBe(0.5);
    expect(clampMaxReprojErrorPx(100)).toBe(25.0);
    expect(clampMaxReprojErrorPx(Number.NaN)).toBe(DEFAULT_MAX_REPROJ_ERROR_PX);

    // Defaults fill cleanly when omitted
    const defaulted = normalizeDetectorSettings({});
    expect(defaulted.max_single_tag_ambiguity).toBe(DEFAULT_MAX_SINGLE_TAG_AMBIGUITY);
    expect(defaulted.high_ambiguity_warning_threshold).toBe(DEFAULT_HIGH_AMBIGUITY_WARN);
    expect(defaulted.reject_single_tag_poses).toBe(false);
    expect(defaulted.single_tag_trust_scale).toBe(DEFAULT_SINGLE_TAG_TRUST_SCALE);
    expect(defaulted.max_tag_range_m).toBe(DEFAULT_MAX_TAG_RANGE_M);
    expect(defaulted.max_reproj_error_px).toBe(DEFAULT_MAX_REPROJ_ERROR_PX);

    // Out-of-range values clamp defensively
    const clamped = normalizeDetectorSettings({
      max_single_tag_ambiguity: 5,
      high_ambiguity_warning_threshold: -1,
      reject_single_tag_poses: true,
      single_tag_trust_scale: 0.001,
      max_tag_range_m: 120,
      max_reproj_error_px: 0.01,
    });
    expect(clamped.max_single_tag_ambiguity).toBe(1.0);
    expect(clamped.high_ambiguity_warning_threshold).toBe(0.0);
    expect(clamped.reject_single_tag_poses).toBe(true);
    expect(clamped.single_tag_trust_scale).toBe(0.05);
    expect(clamped.max_tag_range_m).toBe(20.0);
    expect(clamped.max_reproj_error_px).toBe(0.5);

    // VIS2 packet preserves pose_trust === 'single_tag_rejected'
    const pkt = decodeVis2Packet(
      encodeVis2Packet(
        {
          stable_key: 'cam-0',
          status: 'ok',
          os_fault: 'none',
          calibrated_for_resolution: true,
          frame_age_ms: 14,
          result: {
            sequence: 11,
            calibrated_for_resolution: true,
            frame_age_ms: 14,
            is_single_tag: true,
            pose_trust: 'single_tag_rejected',
            high_ambiguity_warning: false,
            pose: {valid: false, tag_count: 1, ambiguity_ratio: 0.06},
            tags: [],
            objects: [],
          },
        },
        new Uint8Array(0),
      ),
    );
    expect(pkt).not.toBeNull();
    expect(pkt!.meta.result.pose_trust).toBe('single_tag_rejected');
    expect(pkt!.meta.result.pose.valid).toBe(false);
  });

  it('normalizes FMS state, match recording config/status, match archive lists, and telemetry samples defensively', () => {
    const fmsDef = normalizeFmsState(null);
    expect(fmsDef.connected).toBe(false);
    expect(fmsDef.match_type_label).toBe('None');

    const cfgClamped = normalizeMatchRecordingConfig({
      trigger_mode: 'bogus_mode',
      target_fps: 200,
      bitrate_kbps: 100,
      max_dimension_px: 5000,
      stop_grace_s: -10,
      max_duration_s: 9999,
      fragment_interval_s: 0.1,
      max_disk_bytes: 1024,
      record_telemetry: false,
    });
    expect(cfgClamped.trigger_mode).toBe('fms_match');
    expect(cfgClamped.target_fps).toBe(60);
    expect(cfgClamped.bitrate_kbps).toBe(500);
    expect(cfgClamped.max_dimension_px).toBe(1920);
    expect(cfgClamped.stop_grace_s).toBe(0);
    expect(cfgClamped.max_duration_s).toBe(1800);
    expect(cfgClamped.fragment_interval_s).toBe(0.5);
    expect(cfgClamped.max_disk_bytes).toBe(64 * 1024 * 1024);
    expect(cfgClamped.record_telemetry).toBe(false);

    const status = normalizeMatchRecordingStatus({active: true, elapsed_s: -5, frames_written: 120.8});
    expect(status.active).toBe(true);
    expect(status.elapsed_s).toBe(0);
    expect(status.frames_written).toBe(120);

    const list = normalizeMatchListResponse({
      matches: [
        null,
        {match_id: ''},
        {
          match_id: 'match_01',
          label: '2026onwin Q1',
          status: 'recovered',
          duration_s: 42,
          tracks: [{camera_key: 'cam0', filename: 'cam0.mp4', playable_in_browser: true}],
        },
      ],
      disk_used_bytes: 5_000_000,
      max_disk_bytes: 10 * 1024 * 1024 * 1024,
      active_match_id: '',
    });
    expect(list.matches).toHaveLength(1);
    expect(list.matches[0].status).toBe('recovered');
    expect(list.matches[0].tracks[0].video_url).toBe('/api/matches/match_01/video/cam0.mp4');

    // Unsorted and malformed telemetry samples are filtered and sorted ascending by t_s
    const tele = normalizeMatchTelemetryResponse(
      {
        match_id: 'match_01',
        samples: [
          null,
          {t_s: -1},
          {t_s: 5.0, events: ['pose_lost'], cameras: [{key: 'c0', pose_trust: 'single_tag_rejected'}]},
          {t_s: 1.0, events: ['high_ambiguity'], cameras: [{key: 'c0', pose_trust: 'bogus'}]},
        ],
      },
      'fallback',
    );
    expect(tele.samples.map((s) => s.t_s)).toEqual([1.0, 5.0]);
    expect(tele.samples[0].cameras[0].pose_trust).toBe('invalid');
    expect(tele.samples[1].cameras[0].pose_trust).toBe('single_tag_rejected');

    // Overlay normalizer filters non-finite entries, computes fallback centers, and sorts ascending
    const overlays = normalizeMatchOverlaysResponse(
      {
        match_id: 'match_01',
        cameras: {
          cam0: [
            null,
            {t_s: -2},
            {
              t_s: 2.0,
              width: 1280,
              height: 720,
              pose_trust: 'multi_tag',
              tags: [
                {
                  id: 7,
                  corners: [
                    [100, 100],
                    [200, 100],
                    [200, 200],
                    [100, 200],
                  ],
                  valid: true,
                },
              ],
              objects: [
                {label: 'coral', confidence: 1.5, x_min: 10, y_min: 20, x_max: 50, y_max: 60},
                {label: 'bad', x_min: Number.NaN, y_min: 0, x_max: 10, y_max: 10},
              ],
            },
            {t_s: 0.5, width: 1280, height: 720, tags: [], objects: []},
          ],
        },
      },
      'fallback',
    );
    expect(overlays.cameras.cam0.map((f) => f.t_s)).toEqual([0.5, 2.0]);
    expect(overlays.cameras.cam0[1].tags[0].center).toEqual([150, 150]);
    expect(overlays.cameras.cam0[1].objects).toHaveLength(1);
    expect(overlays.cameras.cam0[1].objects[0].confidence).toBe(1);
  });

  it('normalizes optional CameraState.hardware_id and classifies configured vs unconfigured cameras', () => {
    const normalized = normalizeCameraState({
      stable_key: '0x21240000af12076',
      camera_id: 0,
      name: 'Front_Right',
      usb_port: 'usb-1',
      device_id: '0x21240000af12076',
      hardware_id: 'usb:0af1:2076',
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
      latency_ms: 2,
      frame_age_ms: 10,
      estimated_bitrate_kbps: 400,
      frames_captured: 10,
      frames_processed: 10,
      frames_dropped: 0,
      visible_tag_count: 1,
      requested_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
      actual_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
      capabilities: {manual_exposure_supported: true, manual_gain_supported: true, notice: ''},
      exposure_ignored: false,
      gain_ignored: false,
      calibrated_for_resolution: false,
      active_calibration_key: '',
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
      extrinsics: null,
      extrinsics_valid: false,
      detector: {} as never,
      stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
      latest_result: null,
    });
    expect(normalized.hardware_id).toBe('usb:0af1:2076');
    expect(isCameraConfigured(normalized)).toBe(false);
    expect(
      isCameraConfigured({
        extrinsics: {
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
        extrinsics_valid: true,
        calibrations: {},
      }),
    ).toBe(true);
    expect(
      isCameraConfigured({
        extrinsics: null,
        extrinsics_valid: false,
        calibrations: {
          '1280x720': {
            width: 1280,
            height: 720,
            distortion_model: 'radtan',
            fx: 800,
            fy: 800,
            cx: 640,
            cy: 360,
            reproj_error_px: 0.25,
            quality_label: 'Good',
            timestamp_iso: '2026-04-01T00:00:00Z',
          },
        },
      }),
    ).toBe(true);
    expect(
      isCameraConfigured({
        extrinsics: null,
        extrinsics_valid: false,
        calibrations: {},
        raw_invalid_extrinsics: {x_m: 'nan'},
      }),
    ).toBe(true);
  });

  it('defaults refine_photometric_interior to true, exports blur-capped AE bounds, and normalizes quarantine/latency_calibration/camera_quarantined', () => {
    expect(MIN_BLUR_CAPPED_MAX_EXPOSURE_MS).toBe(0.2);
    expect(MAX_BLUR_CAPPED_MAX_EXPOSURE_MS).toBe(20.0);
    expect(DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS).toBe(2.5);

    expect(normalizeDetectorSettings({}).refine_photometric_interior).toBe(true);
    expect(
      normalizeDetectorSettings({refine_photometric_interior: false})
        .refine_photometric_interior,
    ).toBe(false);

    const cam = normalizeCameraState({
      stable_key: 'cam-q',
      camera_id: 1,
      name: 'Front_Left',
      usb_port: 'usb-2',
      device_id: 'dev-2',
      enabled: true,
      quarantined: true,
      quarantine_reason: 'sustained_pose_bias',
      quarantine_residual_m: 0.24,
      quarantine_residual_deg: 6.5,
      latency_calibration: {
        active: true,
        sample_count: 35,
        gyro_sample_count: 70,
        elapsed_s: 2.3,
      },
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
      latency_ms: 2,
      frame_age_ms: 10,
      estimated_bitrate_kbps: 400,
      frames_captured: 10,
      frames_processed: 10,
      frames_dropped: 0,
      visible_tag_count: 1,
      requested_controls: {
        auto_exposure: false,
        exposure_ms: 2.5,
        auto_gain: false,
        gain: 10,
        blur_capped_ae: true,
        max_auto_exposure_ms: 2.5,
      },
      actual_controls: {
        auto_exposure: false,
        exposure_ms: 2.5,
        auto_gain: false,
        gain: 10,
      },
      capabilities: {manual_exposure_supported: true, manual_gain_supported: true, notice: ''},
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
      extrinsics: null,
      detector: {} as never,
      stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
      latest_result: null,
    });
    expect(cam.quarantined).toBe(true);
    expect(cam.quarantine_reason).toBe('sustained_pose_bias');
    expect(cam.quarantine_residual_m).toBeCloseTo(0.24);
    expect(cam.quarantine_residual_deg).toBeCloseTo(6.5);
    expect(cam.latency_calibration).toEqual({
      active: true,
      sample_count: 35,
      gyro_sample_count: 70,
      elapsed_s: 2.3,
    });

    const manifest = normalizeMatchManifest({
      match_id: 'q10',
      event_counts: {
        high_ambiguity: 1,
        single_tag_rejected: 0,
        disagreement: 2,
        pose_lost: 0,
        camera_quarantined: 3,
      },
      tracks: [],
    });
    expect(manifest?.event_counts.camera_quarantined).toBe(3);

    const legacyManifest = normalizeMatchManifest({
      match_id: 'q09',
      event_counts: {high_ambiguity: 0, single_tag_rejected: 0, disagreement: 0, pose_lost: 0},
      tracks: [],
    });
    expect(legacyManifest?.event_counts.camera_quarantined).toBe(0);

    // 2026 VH-109 bandwidth limit + FMS stream policy helpers
    expect(isValidFmsStreamPolicy('low_bw')).toBe(true);
    expect(isValidFmsStreamPolicy('shed')).toBe(true);
    expect(isValidFmsStreamPolicy('normal')).toBe(true);
    expect(isValidFmsStreamPolicy('turbo')).toBe(false);
    expect(normalizeFmsStreamPolicy('shed')).toBe('shed');
    expect(normalizeFmsStreamPolicy('unknown')).toBe('low_bw');
    expect(resolveFmsStreamActiveMode({fms_stream_mode_active: 'low_bw'})).toBe('low_bw');
    expect(resolveFmsStreamActiveMode({fms_stream_mode_active: 'shed'})).toBe('shed');
    expect(resolveFmsStreamActiveMode({fms_stream_mode_active: 'none', stream_shed_for_fms: true})).toBe('none');
    expect(resolveFmsStreamActiveMode({stream_shed_for_fms: true})).toBe('shed');
    expect(resolveFmsStreamActiveMode({})).toBe('none');
    expect(resolveRadioBandwidthLimitKbps({radio_bandwidth_limit_kbps: 7000})).toBe(7000);
    expect(resolveRadioBandwidthLimitKbps({})).toBe(FRC_VH109_RADIO_LIMIT_KBPS);

    // Event-driven fusion rate & latency metrics normalization & validation
    const baseFusion = {
      valid: true,
      timestamp_ns: 123_456_789,
      pose_2d: {x_m: 3.1, y_m: 2.2, yaw_rad: 0.4},
      pose_3d: {x_m: 3.1, y_m: 2.2, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      x_std_m: 0.02,
      y_std_m: 0.02,
      yaw_std_rad: 0.01,
      contributing_cameras: ['front'],
      contributing_camera_keys: ['cam-1'],
      per_camera_poses: [],
      max_disagreement_m: 0.01,
      max_disagreement_deg: 0.3,
      disagreement_threshold_m: 0.25,
      disagreement_threshold_deg: 8.0,
      disagreement_alert: false,
    };
    expect(isFusionState(baseFusion)).toBe(true);
    expect(normalizeFusionState(baseFusion)).toMatchObject({
      fusion_hz: 0,
      fusion_compute_us: 0,
      capture_to_fusion_ms: 0,
    });
    expect(
      normalizeFusionState({
        ...baseFusion,
        fusion_hz: 118.4,
        fusion_compute_us: 52.0,
        capture_to_fusion_ms: 4.7,
      }),
    ).toMatchObject({
      fusion_hz: 118.4,
      fusion_compute_us: 52.0,
      capture_to_fusion_ms: 4.7,
    });
    expect(
      normalizeFusionState({
        ...baseFusion,
        fusion_hz: Number.NaN,
        fusion_compute_us: -10,
        capture_to_fusion_ms: Number.POSITIVE_INFINITY,
      }),
    ).toMatchObject({
      fusion_hz: 0,
      fusion_compute_us: 0,
      capture_to_fusion_ms: 0,
    });
    expect(isFusionState({...baseFusion, fusion_hz: Number.NaN})).toBe(false);
    expect(isFusionState({...baseFusion, capture_to_fusion_ms: Number.POSITIVE_INFINITY})).toBe(false);
  });

  it('decodeVis2Packet rejects oversized image dimensions and malformed fusion/truth payloads', () => {
    const oversized = encodeVis2Packet(
      {stable_key: 'cam-big'},
      new Uint8Array(0),
      {width: MAX_IMAGE_DIMENSION_PX + 1, height: 720},
    );
    expect(decodeVis2Packet(oversized)).toBeNull();

    const badPayloads = encodeVis2Packet(
      {
        stable_key: 'cam-0',
        status: 'ok',
        os_fault: 'none',
        calibrated_for_resolution: true,
        frame_age_ms: 10,
        fusion: {pose_2d: {x_m: 1, y_m: 2, yaw_rad: 0}}, // missing required FusionState fields
        truth: {x_m: 1, y_m: 'bad', yaw_rad: 0}, // invalid Pose2d
      },
      new Uint8Array(0),
      {width: 320, height: 180},
    );
    const pkt = decodeVis2Packet(badPayloads);
    expect(pkt).not.toBeNull();
    expect(pkt!.meta.fusion).toBeUndefined();
    expect(pkt!.meta.truth).toBeUndefined();
  });
});
