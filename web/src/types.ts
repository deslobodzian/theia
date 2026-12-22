// Shared types, VIS2 binary packet decoder (Gray8 + JPEG), and visual style constants
// for the FRC Mac mini Multi-Camera AprilTag Vision Dashboard.

// VIS2 binary WebSocket packet header layout (24 bytes total, little-endian uint32 fields;
// matches vision::server::EncodeVis2Packet in server/stream_utils.hpp).
export const VIS2_MAGIC = 0x32534956; // "VIS2" little-endian
export const VIS2_HEADER_BYTES = 24;
export const VIS2_OFFSET_MAGIC = 0;
export const VIS2_OFFSET_FLAGS = 4;
export const VIS2_OFFSET_WIDTH = 8;
export const VIS2_OFFSET_HEIGHT = 12;
export const VIS2_OFFSET_JSON_LEN = 16;
export const VIS2_OFFSET_PIXEL_LEN = 20;
export const VIS2_FLAG_THUMB = 1 << 0; // 0x01: downsampled overview thumbnail
export const VIS2_FLAG_JPEG = 1 << 1; // 0x02: compressed JPEG payload

// Network ports, FRC team IPv4 limits & radio bandwidth defaults (FRC team-use ports 5800-5810;
// 2026 FRC Game Manual Rule R704(A) Vivid-Hosting VH-109 7.0 Mbps total radio link cap).
export const DEFAULT_HTTP_PORT = 5805;
export const DEFAULT_NT4_PORT = 5810;
export const MIN_TCP_PORT = 1;
export const MAX_TCP_PORT = 65535;
export const MAX_FRC_TEAM_NUMBER = 25599; // 10.TE.AM.2 IPv4 octet limit (TE <= 255, AM <= 99)
export const FRC_TEAM_IP_OCTET_DIVISOR = 100; // Splits team number into TE (hi) and AM (lo) IPv4 octets
export const DEFAULT_NT4_LOOPBACK_HOSTS: ReadonlySet<string> = new Set([
  '127.0.0.1',
  'localhost',
]);

/**
 * Formats a valid FRC team number (1..MAX_FRC_TEAM_NUMBER) into its standard roboRIO
 * static IPv4 address (`10.TE.AM.2`). Returns null for 0, non-integers, or out-of-range values.
 */
export function formatFrcTeamIp(team: number): string | null {
  if (!Number.isInteger(team) || team <= 0 || team > MAX_FRC_TEAM_NUMBER) {
    return null;
  }
  const hi = Math.floor(team / FRC_TEAM_IP_OCTET_DIVISOR);
  const lo = team % FRC_TEAM_IP_OCTET_DIVISOR;
  return `10.${hi}.${lo}.2`;
}

/** Returns true when `host` is a default loopback NT4 placeholder (`127.0.0.1` or `localhost`). */
export function isDefaultLoopbackHost(host: string | null | undefined): boolean {
  if (!host) return false;
  return DEFAULT_NT4_LOOPBACK_HOSTS.has(host.trim().toLowerCase());
}

export const DEFAULT_SIM_ROBOT_POSE_TOPIC = '/vision/sim/robot_pose';
// 2026 FRC Game Manual Rule R704(A) Vivid-Hosting VH-109 total wireless bridge cap.
export const KBPS_PER_MBPS = 1000;
export const FRC_VH109_RADIO_LIMIT_KBPS = 7000;
// Default aggregate Theia browser video budget leaving ~2.0 Mbps headroom inside the 7.0 Mbps VH-109 cap
// for Driver Station control, NT4/AdvantageKit telemetry, and an optional driver camera.
export const DEFAULT_BANDWIDTH_CAP_KBPS = 5000;
// The server lowers JPEG quality to hold video near 75% of budget, so warn only once that is not enough.
export const BANDWIDTH_WARN_RATIO = 0.85;
export const BANDWIDTH_FAULT_RATIO = 0.9; // Fault above 90% of radio bandwidth budget

// Configurable FMS match-mode browser video policy (matches core/persistence.hpp kFmsStreamPolicy*).
export type FmsStreamPolicy = 'low_bw' | 'shed' | 'normal';
export type FmsStreamActiveMode = 'none' | 'low_bw' | 'shed';
export const DEFAULT_FMS_STREAM_POLICY: FmsStreamPolicy = 'low_bw';
export const FMS_LOW_BW_MAX_FPS = 4; // Cap during FMS low_bw mode (matches server kFmsLowBwMaxFps)
export const FMS_LOW_BW_MAX_WIDTH_PX = 320; // Thumbnail width cap during FMS low_bw mode

export interface FmsStreamPolicyResponse {
  ok: boolean;
  fms_stream_policy: FmsStreamPolicy;
  fms_stream_mode_active: FmsStreamActiveMode;
  stream_shed_for_fms: boolean;
}

export function isValidFmsStreamPolicy(value: unknown): value is FmsStreamPolicy {
  return value === 'low_bw' || value === 'shed' || value === 'normal';
}

export function normalizeFmsStreamPolicy(raw: unknown): FmsStreamPolicy {
  return isValidFmsStreamPolicy(raw) ? raw : DEFAULT_FMS_STREAM_POLICY;
}

export function resolveFmsStreamActiveMode(
  snap: Pick<AppSnapshot, 'fms_stream_mode_active' | 'stream_shed_for_fms'> | null | undefined,
): FmsStreamActiveMode {
  if (!snap) return 'none';
  if (
    snap.fms_stream_mode_active === 'none' ||
    snap.fms_stream_mode_active === 'low_bw' ||
    snap.fms_stream_mode_active === 'shed'
  ) {
    return snap.fms_stream_mode_active;
  }
  return snap.stream_shed_for_fms === true ? 'shed' : 'none';
}

export function resolveRadioBandwidthLimitKbps(
  snap: Pick<AppSnapshot, 'radio_bandwidth_limit_kbps'> | null | undefined,
): number {
  const raw = snap?.radio_bandwidth_limit_kbps;
  return typeof raw === 'number' && Number.isFinite(raw) && raw > 0
    ? raw
    : FRC_VH109_RADIO_LIMIT_KBPS;
}

// Multi-camera pose disagreement limits (matches server/vision_server.cc kMin/kMaxRuntimeDisagreementThreshold*).
export const MIN_DISAGREEMENT_THRESHOLD_M = 0.02;
export const MAX_DISAGREEMENT_THRESHOLD_M = 5.0;
export const MIN_DISAGREEMENT_THRESHOLD_DEG = 0.5;
export const MAX_DISAGREEMENT_THRESHOLD_DEG = 90.0;

// Timing & staleness thresholds (matches core/time.hpp kStaleFrameThresholdMs & core/frame.hpp kMaxLatencyOffsetMs).
export const RECENT_OS_REBOOT_THRESHOLD_S = 180; // Matches core/system_health.hpp kRecentOsRebootThresholdS
export const STALE_FRAME_THRESHOLD_MS = 500; // Max frame age before health, fusion, and UI flag stale
export const THUMB_STALE_THRESHOLD_MS = 2000; // Max browser WS receive gap for throttled is_thumb previews before flagging frozen
export const UNKNOWN_FRAME_AGE_MS = 1000; // Fail-closed fallback age (> STALE_FRAME_THRESHOLD_MS) when omitted
export const MIN_LATENCY_OFFSET_MS = -500; // Symmetric manual latency calibration lower bound (<= 0.5 s)
export const MAX_LATENCY_OFFSET_MS = 500; // Symmetric manual latency calibration upper bound (<= 0.5 s)
// Motion-blur-capped venue auto-exposure bounds (matches core/camera_source.hpp).
export const MIN_BLUR_CAPPED_MAX_EXPOSURE_MS = 0.2;
export const MAX_BLUR_CAPPED_MAX_EXPOSURE_MS = 20.0;
export const DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS = 2.5;
export const BLUR_CAPPED_EXPOSURE_STEP_MS = 0.1;
export const MS_PER_S = 1000;
export const US_PER_MS = 1000;

// FRC field & AprilTag physical specs.
export const FRC_APRILTAG_SIZE_M = 0.1651; // Official FRC 6.5 in AprilTag black-border width
export const DEFAULT_FIELD_LENGTH_M = 16.541; // 2026 FRC Rebuilt Welded field length
export const DEFAULT_FIELD_WIDTH_M = 8.069; // 2026 FRC Rebuilt Welded field width
export const FIELD_ORIGIN_INFERENCE_EPSILON_M = 1e-6; // Tolerance when inferring center vs Blue-wall tag bounds
export const LAYOUT_SHORT_HASH_CHARS = 16; // Leading hex chars displayed for field layout SHA-256

// Lens calibration quality & pose/mount bounds (matches core/persistence.hpp & core/field_layout.hpp).
export const GOOD_CALIBRATION_RMS_PX = 0.35; // Reprojection RMS ceiling for "Good" verdict
export const POOR_CALIBRATION_RMS_PX = 0.8; // Reprojection RMS floor rejected as "Poor"
export const UNKNOWN_REPROJ_ERROR_PX = -1; // Sentinel for calibration with no recorded reprojection RMS
export const MAX_IMAGE_DIMENSION_PX = 16384; // Matches core/persistence.hpp kMaxImageDimensionPx
export const HIGH_AMBIGUITY_RATIO_THRESHOLD = 0.2; // Single-tag IPPE ambiguity ratio degrade threshold
export const MAX_EXTRINSIC_TRANSLATION_M = 20; // Sanity bound on robot-to-camera mount offsets (±20 m)
export const CALIBRATION_GRID_DIM = 3; // 3x3 spatial coverage grid per axis
export const CALIBRATION_GRID_CELLS = CALIBRATION_GRID_DIM * CALIBRATION_GRID_DIM; // 9 zones
export const CALIBRATION_CELL_REQUIRED_SAMPLES = 1; // Matches CalibrationSession::CellsCoveredLocked (c > 0)
export const CALIBRATION_CELL_COVERED_SAMPLES = 2; // Optional extra depth per zone beyond required coverage
export const CALIBRATION_MIN_CELLS_COVERED = 7; // Matches kDefaultMinCellsCovered in core/calibration_session.hpp
export const CALIBRATION_MIN_SCALE_BUCKETS = 2; // Matches kMinScaleBucketsRequired in core/calibration_session.hpp

// Traditional checkerboard calibration defaults & bounds (matches core/calibration_session.hpp).
export const DEFAULT_CHECKERBOARD_COLS = 9; // Inner corners (10x7 squares, asymmetric)
export const DEFAULT_CHECKERBOARD_ROWS = 6;
export const MIN_CHECKERBOARD_DIM = 3;
export const MAX_CHECKERBOARD_DIM = 20;
export const DEFAULT_CHECKERBOARD_SQUARE_SIZE_M = 0.024; // 24 mm: 240x168 mm fits US Letter & A4 landscape
export const MIN_CHECKERBOARD_SQUARE_SIZE_M = 0.005; // 5 mm minimum printable square
export const MAX_CHECKERBOARD_SQUARE_SIZE_M = 1.0; // 1 m maximum large-format square

// ChArUco calibration defaults & bounds (matches core/charuco_detector.hpp & core/calibration_session.hpp).
export const DEFAULT_CHARUCO_COLS = 9; // Chessboard squares X (8 inner corner cols)
export const DEFAULT_CHARUCO_ROWS = 6; // Chessboard squares Y (5 inner corner rows -> 40 corners, 27 markers)
export const MIN_CHARUCO_DIM = 3;
export const MAX_CHARUCO_DIM = 20;
export const DEFAULT_CHARUCO_SQUARE_SIZE_M = 0.025; // 25 mm: 225x150 mm fits US Letter & A4 landscape
export const DEFAULT_CHARUCO_MARKER_SIZE_M = 0.01875; // 0.75x square size (18.75 mm)
export const MIN_CHARUCO_SQUARE_SIZE_M = 0.005; // 5 mm minimum printable square
export const MAX_CHARUCO_SQUARE_SIZE_M = 1.0; // 1 m maximum large-format square
export const MAX_CHARUCO_MARKER_RATIO = 0.95; // Leaves >= 2.5% white quiet zone per side inside square

// Asymmetric circles grid defaults & bounds (matches core/circles_grid_detector.hpp & OpenCV CALIB_CB_ASYMMETRIC_GRID).
export const DEFAULT_CIRCLES_COLS = 4; // Circles per row
export const DEFAULT_CIRCLES_ROWS = 11; // Staggered rows (44 circles total)
export const MIN_CIRCLES_COLS = 3;
export const MAX_CIRCLES_COLS = 15;
export const MIN_CIRCLES_ROWS = 3;
export const MAX_CIRCLES_ROWS = 20;
export const DEFAULT_CIRCLES_SPACING_M = 0.018; // 18 mm half-pitch: 137x191 mm fits US Letter & A4 portrait
export const DEFAULT_CIRCLES_DIAMETER_M = 0.011; // 11 mm dot diameter (~0.61x spacing)
export const MIN_CIRCLES_SPACING_M = 0.005; // 5 mm minimum half-pitch
export const MAX_CIRCLES_SPACING_M = 1.0; // 1 m maximum large-format half-pitch

// AprilTag detector tuning bounds (matches core/detector.hpp kMin*/kMax* constants).
export const MIN_QUAD_DECIMATE = 1;
export const MAX_QUAD_DECIMATE = 8;
export const QUAD_DECIMATE_STEP = 0.5;
export const MIN_QUAD_SIGMA_PX = 0;
export const MAX_QUAD_SIGMA_PX = 5;
export const QUAD_SIGMA_STEP_PX = 0.1;
export const MIN_CPU_THREADS = 1;
export const MAX_CPU_THREADS = 16;
export const DEFAULT_CPU_THREADS = 4;
export const MIN_HAMMING_BITS = 0;
export const MAX_HAMMING_BITS = 3;
export const DEFAULT_MAX_HAMMING = 1;
export const MIN_DECISION_MARGIN = 0;
export const MAX_DECISION_MARGIN = 200;
export const DEFAULT_MIN_DECISION_MARGIN = 20;
export const MIN_TAG_SIZE_PX = 6;
export const MAX_TAG_SIZE_PX = 200;
export const DEFAULT_MIN_TAG_PX = 10;

// AprilTag pose-validation & single-tag trust bounds (matches core/detector.hpp).
export const MIN_SINGLE_TAG_AMBIGUITY = 0.01; // Lowest configurable IPPE ambiguity ceiling
export const MAX_SINGLE_TAG_AMBIGUITY = 1.0; // Upper ambiguity ratio bound
export const DEFAULT_MAX_SINGLE_TAG_AMBIGUITY = 0.25; // Rejects ambiguous single-tag solutions above 0.25
export const SINGLE_TAG_AMBIGUITY_STEP = 0.01;
export const MIN_HIGH_AMBIGUITY_WARN = 0.0; // Warn threshold lower bound
export const MAX_HIGH_AMBIGUITY_WARN = 1.0; // Warn threshold upper bound
export const DEFAULT_HIGH_AMBIGUITY_WARN = 0.15; // Warns before hitting 0.25 rejection threshold
export const HIGH_AMBIGUITY_WARN_STEP = 0.01;
export const MIN_SINGLE_TAG_TRUST_SCALE = 0.05; // Minimum multi-camera fusion weight for single-tag poses (5%)
export const MAX_SINGLE_TAG_TRUST_SCALE = 1.0; // Full multi-camera fusion weight (100%)
export const DEFAULT_SINGLE_TAG_TRUST_SCALE = 0.35; // Default single-tag fusion weight (35%)
export const SINGLE_TAG_TRUST_SCALE_STEP = 0.05;
export const MIN_MAX_TAG_RANGE_M = 0.5; // Closest tag range cutoff (0.5 m)
export const MAX_MAX_TAG_RANGE_M = 20.0; // Farthest tag range cutoff (20.0 m; full FRC field diagonal)
export const DEFAULT_MAX_TAG_RANGE_M = 8.0; // Default tag range cutoff (8.0 m)
export const MAX_TAG_RANGE_STEP_M = 0.5;
export const MIN_MAX_REPROJ_ERROR_PX = 0.5; // Tightest tag reprojection error gate (0.5 px)
export const MAX_MAX_REPROJ_ERROR_PX = 25.0; // Loosest tag reprojection error gate (25.0 px)
export const DEFAULT_MAX_REPROJ_ERROR_PX = 3.5; // Default tag reprojection error gate (3.5 px)
export const MAX_REPROJ_ERROR_STEP_PX = 0.5;

// ML object detection, monocular depth, async lane, and upload bounds
// (matches core/ml_backend.hpp, core/pipeline_stage.hpp, and server/model_store.hpp).
export const DEFAULT_ML_INPUT_WIDTH_PX = 640;
export const DEFAULT_ML_INPUT_HEIGHT_PX = 640;
export const MIN_ML_INPUT_DIMENSION_PX = 16;
export const MAX_ML_INPUT_DIMENSION_PX = 4096;
export const DEFAULT_ML_CONFIDENCE_THRESHOLD = 0.5;
export const DEFAULT_ML_NMS_IOU_THRESHOLD = 0.45;
export const DEFAULT_ML_MAX_DETECTIONS = 32;
export const MAX_ML_DETECTIONS = 512;
export const DEFAULT_DEPTH_PREVIEW_WIDTH_PX = 48;
export const DEFAULT_DEPTH_PREVIEW_HEIGHT_PX = 27;
export const MIN_DEPTH_PREVIEW_DIMENSION_PX = 4;
export const MAX_DEPTH_PREVIEW_DIMENSION_PX = 128;
export const DEFAULT_ASYNC_MAX_RESULT_AGE_MS = 1000;
export const MIN_ASYNC_MAX_RESULT_AGE_MS = 10;
export const MAX_ASYNC_MAX_RESULT_AGE_MS = 60000;
export const MIN_STAGE_TARGET_FPS = 0; // 0 = unlimited / full camera FPS (matches core/detector.hpp)
export const MAX_STAGE_TARGET_FPS = 240; // Upper cap matching core/detector.hpp kMaxStageTargetFps
export const DEFAULT_ASYNC_ML_TARGET_FPS = 15; // Balanced ANE/GPU budget for async ML & depth stages
export const MAX_MODEL_UPLOAD_BYTES = 256 * 1024 * 1024; // 256 MiB ML model upload cap
export const MAX_FIELD_MESH_UPLOAD_BYTES = 128 * 1024 * 1024; // 128 MiB .glb CAD upload cap (matches server/field_mesh_store.hpp)
export const MIN_CATALOG_PROGRESS_PCT = 0; // Download progress lower bound (%)
export const MAX_CATALOG_PROGRESS_PCT = 100; // Download progress upper bound (%)

// Color blob detector defaults & channel bounds (matches core/backends/color_blob_stage.hpp).
export const MIN_HSV_HUE_DEG = 0;
export const MAX_HSV_HUE_DEG = 360;
export const MIN_BYTE_CHANNEL = 0;
export const MAX_BYTE_CHANNEL = 255;
export const MIN_COLOR_BLOB_DECIMATE = 1;
export const MAX_COLOR_BLOB_DECIMATE = 8;
export const DEFAULT_COLOR_BLOB_MIN_AREA_PX = 64;
export const DEFAULT_COLOR_BLOB_MAX_DETECTIONS = 16;
export const MAX_COLOR_BLOB_DETECTIONS = 256;

// Hybrid 2D/3D monocular SLAM map bounds, defaults, and occupancy cell encoding
// (matches core/slam_mapper.hpp SlamMapConfig and GetGridJson encoding).
export const SLAM_GRID_RESOLUTION_MIN_M = 0.05;
export const SLAM_GRID_RESOLUTION_MAX_M = 0.5;
export const DEFAULT_SLAM_GRID_RESOLUTION_M = 0.1;
export const SLAM_VOXEL_SIZE_MIN_M = 0.04;
export const SLAM_VOXEL_SIZE_MAX_M = 0.5;
export const DEFAULT_SLAM_VOXEL_SIZE_M = 0.05; // Crisp 5 cm 3D voxel size (matches core/slam_mapper.hpp)
export const SLAM_MAX_VOXELS_MIN = 500;
export const SLAM_MAX_VOXELS_MAX = 100000;
export const DEFAULT_SLAM_MAX_VOXELS = 24000;
export const SLAM_MIN_OBSTACLE_Z_MIN_M = -0.5;
export const SLAM_MIN_OBSTACLE_Z_MAX_M = 2.0;
export const DEFAULT_SLAM_MIN_OBSTACLE_Z_M = 0.1;
export const SLAM_MAX_OBSTACLE_Z_MIN_M = 0.2;
export const SLAM_MAX_OBSTACLE_Z_MAX_M = 5.0;
export const DEFAULT_SLAM_MAX_OBSTACLE_Z_M = 1.85;
export const SLAM_MIN_RANGE_MIN_M = 0.05;
export const SLAM_MIN_RANGE_MAX_M = 5.0;
export const DEFAULT_SLAM_MIN_RANGE_M = 0.35;
export const SLAM_MAX_RANGE_MIN_M = 0.5;
export const SLAM_MAX_RANGE_MAX_M = 20.0;
export const DEFAULT_SLAM_MAX_RANGE_M = 6.5;
export const SLAM_DECAY_HALF_LIFE_MIN_S = 0.0;
export const SLAM_DECAY_HALF_LIFE_MAX_S = 300.0;
export const DEFAULT_SLAM_DECAY_HALF_LIFE_S = 8.0;
export const SLAM_SAMPLE_STRIDE_MIN_PX = 1;
export const SLAM_SAMPLE_STRIDE_MAX_PX = 32;
export const DEFAULT_SLAM_SAMPLE_STRIDE_PX = 4; // Dense 4 px depth stride (matches core/slam_mapper.hpp)
export const SLAM_FALLBACK_DEPTH_SCALE_MIN_M = 0.2;
export const SLAM_FALLBACK_DEPTH_SCALE_MAX_M = 20.0;
export const DEFAULT_SLAM_FALLBACK_DEPTH_SCALE_M = 2.5;
export const MIN_SLAM_EDGE_GRAD = 0; // 0 disables flying-pixel depth-edge discontinuity filter
export const MAX_SLAM_EDGE_GRAD = 1; // 1.0 = 100% max relative neighbor depth jump
export const DEFAULT_SLAM_EDGE_GRAD = 0.1; // 10% neighbor jump rejects silhouette flying pixels
export const MIN_SLAM_VOXEL_HITS = 1; // Minimum observations required before emitting a voxel
export const MAX_SLAM_VOXEL_HITS = 20;
export const DEFAULT_SLAM_VOXEL_HITS = 2; // Suppress single-frame transient noise (matches core/slam_mapper.hpp)
export const SLAM_CELL_UNKNOWN = 0; // Unobserved cell
export const SLAM_CELL_FREE_MAX = 90; // 1..90 rendered as free space
export const SLAM_CELL_OCCUPIED_MIN = 165; // 165..255 rendered as occupied obstacle
export const SLAM_CELL_MAX_ENCODED = 255;
export const SLAM_LOCAL_GRID_SPAN_M = 8.0; // Local camera-frame grid extent (8 m x 8 m)
export const SLAM_POLL_INTERVAL_MS = 250; // ~4 Hz grid/cloud polling while Field & Fusion is active

// FMS Match Video Recorder settings bounds & defaults (matches core/persistence.hpp MatchRecordingSettings).
export const BYTES_PER_KIB = 1024;
export const BYTES_PER_MIB = 1024 * BYTES_PER_KIB;
export const BYTES_PER_GIB = 1024 * BYTES_PER_MIB;
export const MATCH_REC_MIN_TARGET_FPS = 5.0; // Lower recording framerate cap (fps)
export const MATCH_REC_MAX_TARGET_FPS = 60.0; // Upper recording framerate cap (fps)
export const MATCH_REC_DEFAULT_TARGET_FPS = 30.0; // Balanced 30 fps match recording
export const MATCH_REC_MIN_BITRATE_KBPS = 500; // Minimum H.264 target bitrate (kbps)
export const MATCH_REC_MAX_BITRATE_KBPS = 12000; // Maximum H.264 target bitrate (kbps)
export const MATCH_REC_DEFAULT_BITRATE_KBPS = 2500; // Default 2.5 Mbps per camera track
export const MATCH_REC_MIN_DIMENSION_PX = 320; // Minimum scaled video edge (px)
export const MATCH_REC_MAX_DIMENSION_PX = 1920; // Maximum scaled video edge (px)
export const MATCH_REC_DEFAULT_DIMENSION_PX = 1280; // Default 720p/1280px cap
export const MATCH_REC_MIN_STOP_GRACE_S = 0.0; // Immediate stop on disable
export const MATCH_REC_MAX_STOP_GRACE_S = 60.0; // Maximum Auto->Teleop/post-match grace window (s)
export const MATCH_REC_DEFAULT_STOP_GRACE_S = 12.0; // Bridges Auto->Teleop disable gap + post-buzzer
export const MATCH_REC_MIN_MAX_DURATION_S = 30.0; // Minimum safety duration cap (s)
export const MATCH_REC_MAX_MAX_DURATION_S = 1800.0; // Maximum 30-minute single-session cap (s)
export const MATCH_REC_DEFAULT_MAX_DURATION_S = 300.0; // Default 5-minute safety cap
export const MATCH_REC_MIN_FRAGMENT_INTERVAL_S = 0.5; // Minimum fMP4 moof flush interval (s)
export const MATCH_REC_MAX_FRAGMENT_INTERVAL_S = 5.0; // Maximum fMP4 moof flush interval (s)
export const MATCH_REC_DEFAULT_FRAGMENT_INTERVAL_S = 2.0; // Default 2 s power-cut-safe fragment flush
export const MATCH_REC_MIN_DISK_BYTES = 64 * BYTES_PER_MIB; // 64 MiB minimum FIFO disk quota
export const MATCH_REC_MAX_DISK_BYTES = 512 * BYTES_PER_GIB; // 512 GiB maximum FIFO disk quota
export const MATCH_REC_DEFAULT_DISK_BYTES = 10 * BYTES_PER_GIB; // 10 GiB default FIFO disk quota
export const MATCH_REC_MIN_DISK_GIB = MATCH_REC_MIN_DISK_BYTES / BYTES_PER_GIB;
export const MATCH_REC_MAX_DISK_GIB = MATCH_REC_MAX_DISK_BYTES / BYTES_PER_GIB;
export const MATCH_REC_DEFAULT_DISK_GIB = MATCH_REC_DEFAULT_DISK_BYTES / BYTES_PER_GIB;

// Default thumbnail & fallback stream dimensions.
export const DEFAULT_THUMB_WIDTH_PX = 320;
export const DEFAULT_THUMB_HEIGHT_PX = 180;
export const DEFAULT_STREAM_WIDTH_PX = 1280;
export const DEFAULT_STREAM_HEIGHT_PX = 720;

// Angular unit conversions.
export const DEG_TO_RAD = Math.PI / 180;
export const RAD_TO_DEG = 180 / Math.PI;

export type ThermalState =
  | 'Nominal'
  | 'Fair'
  | 'Serious'
  | 'Critical'
  | 'nominal'
  | 'fair'
  | 'serious'
  | 'critical';

export interface SystemHealth {
  os_uptime_s: number;
  process_uptime_s: number;
  rebooted_recently: boolean;
  thermal_state: ThermalState;
  cpu_pct: number;
  process_cpu_pct?: number;
  load_avg_1m?: number;
  memory_mb: number;
}

export type CameraStatus =
  | 'ok'
  | 'degraded'
  | 'stale'
  | 'disconnected'
  | 'fault'
  | 'disabled'
  | 'unknown';

export type CameraOsFault =
  | 'none'
  | 'permission_denied'
  | 'device_in_use'
  | 'bus_dropped'
  | 'open_failed'
  | 'unknown';

export type PoseTrust =
  | 'multi_tag'
  | 'single_tag_low_trust'
  | 'single_tag_rejected'
  | 'high_ambiguity'
  | 'uncalibrated'
  | 'no_apriltag'
  | 'invalid';

export type StageExecutionMode = 'sync' | 'async';
export type PipelineStageKind = 'apriltag' | 'ml_object' | 'ml_depth' | 'color' | string;
export type MlRuntimeId = 'coreml' | 'onnx' | 'stub' | string;
export type MlComputeUnits = 'all' | 'cpu_and_ne' | 'cpu_and_gpu' | 'cpu_only';
export type MlResizeMode = 'letterbox' | 'stretch';
export type MlObjectOutputFormat = 'auto' | 'coreml_nms' | 'yolov8' | 'yolov5' | 'rtdetr';
export type MlDepthOutputFormat = 'auto' | 'inverse_depth' | 'metric_m' | 'relative';
export type ColorBlobSpace = 'hsv' | 'rgb' | 'luma';

export interface PipelineStageSpec {
  id: string;
  kind: PipelineStageKind;
  enabled: boolean;
  execution_mode?: StageExecutionMode;
  max_result_age_ms?: number;
  /** Per-stage dispatch rate cap in Hz (`0` = unlimited / full camera FPS, range `[0, 240]`). */
  target_fps?: number;
  config: Record<string, unknown>;
}

export interface DepthMapResult {
  valid: boolean;
  stage_id: string;
  runtime: string;
  source_sequence: number;
  source_capture_ns: number;
  infer_time_us: number;
  width: number;
  height: number;
  unit: string;
  min_value: number;
  max_value: number;
  center_value: number;
  p10_value: number;
  p50_value: number;
  p90_value: number;
  /** Normalized `[x, y, w, h]` valid camera ROI inside letterboxed depth output (`[0, 1]`). */
  valid_roi?: [number, number, number, number];
  preview_width: number;
  preview_height: number;
  /** Row-major uint8 values in [0, 255] where 255 = nearest, 0 = farthest. */
  preview_grid?: number[];
}

export interface StageExecutionTelemetry {
  stage_id: string;
  kind: string;
  execution_mode: StageExecutionMode;
  success: boolean;
  error: string;
  process_us: number;
  /** Measured stage completion rate in Hz (EMA over inter-completion intervals). */
  actual_fps?: number;
  source_sequence: number;
  source_capture_ns: number;
  output_count: number;
}

export interface MlRuntimeInfo {
  runtime: string;
  display_name: string;
  available: boolean;
  supported_extensions: string[];
  status_note: string;
}

export interface MlModelEntry {
  name: string;
  path: string;
  runtime: string;
  format: string;
  size_bytes: number;
  modified_iso: string;
}

export interface MlCapabilities {
  models_dir: string;
  runtimes: MlRuntimeInfo[];
  compute_units: string[];
  models: MlModelEntry[];
}

export interface MlModelUploadResponse {
  model: MlModelEntry;
  models: MlModelEntry[];
}

export interface FieldMeshEntry {
  name: string;
  path: string;
  size_bytes: number;
  modified_iso: string;
}

export interface Field3dState {
  fields_dir: string;
  /** Active `.glb` filename inside `fields_dir`, or `""` when no 3D field model is active. */
  active_mesh: string;
  metal_renderer_available: boolean;
  meshes: FieldMeshEntry[];
}

export interface FieldMeshUploadResponse {
  mesh: FieldMeshEntry;
  field_3d: Field3dState;
}

export type CatalogAssetKind = 'ml_depth' | 'ml_object' | 'field_3d' | string;
export type CatalogAssetTargetDir = 'models' | 'fields' | string;
export type CatalogAssetState = 'installed' | 'not_installed' | 'downloading' | 'error';

export interface CatalogAssetStatus {
  id: string;
  name: string;
  display_name: string;
  description: string;
  kind: CatalogAssetKind;
  runtime: string;
  target_dir: CatalogAssetTargetDir;
  default_sync: boolean;
  size_bytes: number;
  installed: boolean;
  state: CatalogAssetState;
  progress_pct: number;
  error: string;
  recommended_config?: Record<string, unknown>;
}

export interface CatalogListResponse {
  assets: CatalogAssetStatus[];
}

export interface CatalogDownloadRequest {
  id?: string;
  sync_defaults?: boolean;
}

export interface CatalogDownloadResponse {
  accepted: boolean;
  asset?: CatalogAssetStatus;
  assets: CatalogAssetStatus[];
}

export type SlamFrameMode = 'field' | 'local_camera' | 'inactive';
export type SlamScaleMethod =
  | 'metric'
  | 'apriltag'
  | 'apriltag_floor'
  | 'floor_plane'
  | 'uncalibrated_relative';

export interface SlamMapConfig {
  grid_resolution_m: number;
  voxel_size_m: number;
  max_voxels: number;
  min_obstacle_z_m: number;
  max_obstacle_z_m: number;
  min_range_m: number;
  max_range_m: number;
  decay_half_life_s: number;
  sample_stride_px: number;
  fallback_depth_scale_m: number;
  max_depth_edge_grad: number;
  min_voxel_hits: number;
}

export type SlamMapConfigPatch = Partial<SlamMapConfig>;

export const DEFAULT_SLAM_MAP_CONFIG: Readonly<SlamMapConfig> = {
  grid_resolution_m: DEFAULT_SLAM_GRID_RESOLUTION_M,
  voxel_size_m: DEFAULT_SLAM_VOXEL_SIZE_M,
  max_voxels: DEFAULT_SLAM_MAX_VOXELS,
  min_obstacle_z_m: DEFAULT_SLAM_MIN_OBSTACLE_Z_M,
  max_obstacle_z_m: DEFAULT_SLAM_MAX_OBSTACLE_Z_M,
  min_range_m: DEFAULT_SLAM_MIN_RANGE_M,
  max_range_m: DEFAULT_SLAM_MAX_RANGE_M,
  decay_half_life_s: DEFAULT_SLAM_DECAY_HALF_LIFE_S,
  sample_stride_px: DEFAULT_SLAM_SAMPLE_STRIDE_PX,
  fallback_depth_scale_m: DEFAULT_SLAM_FALLBACK_DEPTH_SCALE_M,
  max_depth_edge_grad: DEFAULT_SLAM_EDGE_GRAD,
  min_voxel_hits: DEFAULT_SLAM_VOXEL_HITS,
};

export interface SlamSummary {
  active: boolean;
  has_depth_pipeline: boolean;
  enabled_depth_cameras: string[];
  frame_mode: SlamFrameMode;
  scale_method: SlamScaleMethod;
  scale_confidence: number;
  scale_factor: number;
  scale_shift: number;
  integrated_frames: number;
  voxel_count: number;
  occupied_cells: number;
  version: number;
  last_update_ns: number;
  config: SlamMapConfig;
}

export type SlamTrailPoint = [number, number, number]; // [x_m, y_m, yaw_rad]

export interface SlamGridPayload {
  version: number;
  active: boolean;
  frame_mode: SlamFrameMode;
  scale_method: SlamScaleMethod;
  scale_confidence: number;
  scale_factor: number;
  scale_shift: number;
  origin_x_m: number;
  origin_y_m: number;
  resolution_m: number;
  width: number;
  height: number;
  occupied_cells: number;
  voxel_count: number;
  integrated_frames: number;
  trail: SlamTrailPoint[];
  cells_b64: string;
}

export interface SlamGridData extends Omit<SlamGridPayload, 'cells_b64'> {
  /** Row-major occupancy grid (row * width + col): 0=unknown, 1..90=free, 165..255=occupied. */
  cells: Uint8Array;
}

export interface SlamCloudData {
  frame_mode: SlamFrameMode;
  version: number;
  point_count: number;
  voxel_size_m: number;
  min_z_m: number;
  max_z_m: number;
  /** Zero-copy view of packed 16-byte interleaved SLM1 point records for direct WebGL2 upload. */
  pointBytes: Uint8Array;
  /** Zero-copy DataView over point records (float32 x,y,z + uint8 r,g,b,confidence). */
  pointView: DataView;
}

export type CalibrationQuality = 'Good' | 'Fair' | 'Poor' | 'Unknown';
export type DistortionModel = 'pinhole' | 'brown_conrady' | 'kannala_brandt';
export type CalibrationBoardType =
  | 'aprilgrid'
  | 'checkerboard'
  | 'charuco'
  | 'asymmetric_circles'
  | 'single_tag';
export type ArucoDictionaryId = '4x4_50' | '5x5_100' | '6x6_250' | 'apriltag_36h11';

export interface CalibrationBoardSpec {
  board_type: CalibrationBoardType;
  cols: number;
  rows: number;
  tag_size_m: number;
  tag_spacing_ratio: number;
  first_tag_id: number;
  square_size_m?: number;
  marker_size_m?: number;
  aruco_dictionary?: ArucoDictionaryId;
  legacy_pattern?: boolean;
  spacing_m?: number;
  circle_diameter_m?: number;
}

export interface CalibrationStartRequest {
  board_type?: CalibrationBoardType;
  cols?: number;
  rows?: number;
  tag_size_m?: number;
  tag_spacing_ratio?: number;
  first_tag_id?: number;
  square_size_m?: number;
  marker_size_m?: number;
  aruco_dictionary?: ArucoDictionaryId;
  legacy_pattern?: boolean;
  spacing_m?: number;
  circle_diameter_m?: number;
  distortion_model?: DistortionModel;
}

export type FaultScenarioId =
  | 'none'
  | 'unplug'
  | 'swap_ports'
  | 'half_fps'
  | 'ignore_exposure'
  | 'permission_denied'
  | 'device_in_use'
  | 'robot_offline'
  | 'wrong_team'
  | 'no_calibration'
  | 'wrong_layout'
  | 'steep_angle'
  | 'pose_disagree'
  | 'reboot_mid_match';

export type StreamViewMode = 'overview' | 'detail' | 'field' | 'match';
export type TransportMode = 'live' | 'replay';
export type ConnectionState =
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'disconnected'
  | 'replay';

export interface FaultScenarioDescriptor {
  id: FaultScenarioId;
  label: string;
  shortLabel: string;
  description: string;
  requiresCamera: boolean;
}

export const FAULT_SCENARIOS: readonly FaultScenarioDescriptor[] = [
  {
    id: 'none',
    label: 'Normal Operation (No Fault)',
    shortLabel: 'Normal',
    description: 'All cameras healthy, calibrated, synchronized, and publishing.',
    requiresCamera: false,
  },
  {
    id: 'unplug',
    label: '1. Camera Unplugged / USB Bus Drop',
    shortLabel: 'Unplugged / Bus Drop',
    description: 'Target camera stops delivering frames and drops off the USB bus.',
    requiresCamera: true,
  },
  {
    id: 'swap_ports',
    label: '2. Identical Cameras Swapped USB Ports',
    shortLabel: 'Swapped Ports',
    description: 'Two cameras swap physical USB ports; stable keys stay bound with warning.',
    requiresCamera: false,
  },
  {
    id: 'half_fps',
    label: '3. Camera Delivering Half Requested FPS',
    shortLabel: 'Half FPS / Mode Mismatch',
    description: 'Driver negotiates or delivers half the requested frame rate.',
    requiresCamera: true,
  },
  {
    id: 'ignore_exposure',
    label: '4. Exposure Ignored / Unsupported (AVFoundation)',
    shortLabel: 'Exposure Ignored',
    description: 'Manual exposure request is unsupported or silently overridden by auto-exposure.',
    requiresCamera: true,
  },
  {
    id: 'permission_denied',
    label: '5. macOS Camera Permission Revoked',
    shortLabel: 'Permission Denied',
    description: 'AVFoundation authorization denied in macOS Privacy & Security.',
    requiresCamera: true,
  },
  {
    id: 'device_in_use',
    label: '5b. Camera Device In Use by Another App',
    shortLabel: 'Device In Use',
    description: 'Another process holds exclusive capture access to the camera.',
    requiresCamera: true,
  },
  {
    id: 'robot_offline',
    label: '6. Robot Code Not Running (NT4 Offline)',
    shortLabel: 'Robot Offline',
    description: 'NetworkTables 4.1 target unreachable; not publishing poses.',
    requiresCamera: false,
  },
  {
    id: 'wrong_team',
    label: '7. Wrong FRC Team Number Configured',
    shortLabel: 'Wrong Team #',
    description: 'NT4 resolves to the wrong 10.TE.AM.2 address and cannot connect.',
    requiresCamera: false,
  },
  {
    id: 'no_calibration',
    label: '8. No Calibration for Current Resolution',
    shortLabel: 'Uncalibrated Resolution',
    description: 'Camera switched to a resolution without intrinsics; pose suppressed.',
    requiresCamera: true,
  },
  {
    id: 'wrong_layout',
    label: '9. Wrong Field Layout / Unknown Tags',
    shortLabel: 'Wrong Field Layout',
    description: 'Detected AprilTag IDs are missing from the loaded field layout.',
    requiresCamera: false,
  },
  {
    id: 'steep_angle',
    label: '10. Steep-Angle Single Tag (High Ambiguity)',
    shortLabel: 'High Ambiguity Tag',
    description: 'Single tag observed at steep angle with high IPPE pose ambiguity.',
    requiresCamera: true,
  },
  {
    id: 'pose_disagree',
    label: '11. Multi-Camera Pose Disagreement',
    shortLabel: 'Pose Disagreement',
    description: 'Cameras report robot poses disagreeing beyond the configured threshold.',
    requiresCamera: false,
  },
  {
    id: 'reboot_mid_match',
    label: '12. Mac mini Rebooted Mid-Match',
    shortLabel: 'Mid-Match Reboot',
    description: 'Low OS/process uptime triggers recent reboot alert and reconnect.',
    requiresCamera: false,
  },
] as const;

export interface CameraMode {
  width: number;
  height: number;
  fps: number;
  format: string;
}

export interface CameraControls {
  auto_exposure: boolean;
  exposure_ms: number;
  auto_gain: boolean;
  gain: number;
  blur_capped_ae?: boolean;
  max_auto_exposure_ms?: number;
}

export interface ControlCapabilities {
  manual_exposure_supported: boolean;
  manual_gain_supported: boolean;
  min_exposure_ms?: number;
  max_exposure_ms?: number;
  min_gain?: number;
  max_gain?: number;
  notice: string;
}

export interface StreamSettings {
  enabled?: boolean;
  max_fps: number;
  scale: number;
  quality: number;
}

export interface CameraExtrinsics {
  x_m: number;
  y_m: number;
  z_m: number;
  roll_rad: number;
  pitch_rad: number;
  yaw_rad: number;
  roll_deg: number;
  pitch_deg: number;
  yaw_deg: number;
}

export interface CameraCalibrationEntry {
  width: number;
  height: number;
  distortion_model: string;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  reproj_error_px: number;
  held_out_reproj_error_px?: number;
  max_corner_uncertainty_px?: number;
  fx_uncertainty_px?: number;
  fy_uncertainty_px?: number;
  cx_uncertainty_px?: number;
  cy_uncertainty_px?: number;
  quality_label: CalibrationQuality;
  timestamp_iso: string;
  imported?: boolean;
}

export interface CalibrationScaleBuckets {
  near: number;
  mid: number;
  far: number;
}

export interface CalibrationSampleEntry {
  id: number;
  cell_row: number;
  cell_col: number;
  scale_bucket: string;
  skewed: boolean;
  reproj_error_px: number;
}

export type CalibrationIoFormat = 'opencv' | 'photonvision';
export type CalibrationImportFormat = CalibrationIoFormat | 'auto';

export interface DeleteCalibrationSampleResponse {
  ok: boolean;
  calibration: CalibrationSessionState;
}

export interface ImportCalibrationResponse {
  ok: boolean;
  resolution: string;
  calibration_record: CameraCalibrationEntry;
  quality_warning?: string;
}

export interface CalibrationSessionState {
  active: boolean;
  resolution_key: string;
  samples_captured: number;
  min_samples: number;
  /** Row-major 3x3 grid counts (length 9: [r0c0, r0c1, r0c2, r1c0, ...]). */
  coverage_grid: number[];
  /** Number of 3x3 cells with >= 1 accepted sample (matches CalibrationSession::CellsCoveredLocked). */
  cells_covered?: number;
  scale_buckets: CalibrationScaleBuckets;
  skew_diversity_ok: boolean;
  ready_to_solve: boolean;
  guidance: string;
  last_reproj_error_px: number | null;
  held_out_reproj_error_px?: number;
  max_corner_uncertainty_px?: number;
  fx_uncertainty_px?: number;
  fy_uncertainty_px?: number;
  cx_uncertainty_px?: number;
  cy_uncertainty_px?: number;
  last_quality_label: CalibrationQuality | null;
  error: string | null;
  per_view_errors_px?: number[];
  samples?: CalibrationSampleEntry[];
  board_spec?: CalibrationBoardSpec;
  distortion_model?: DistortionModel;
  live_board_detected?: boolean;
  live_matched_tags?: number;
  live_matched_corners?: number;
  /** Row-major [u, v] source-pixel inner corners/centers for live calibration target overlay. */
  live_preview_corners?: [number, number][];
  /** Optional canonical corner IDs (ir * (cols - 1) + ic) parallel to live_preview_corners for partial ChArUco grids. */
  live_preview_corner_ids?: number[];
  applied_to_config?: boolean;
  apply_rejected_reason?: string;
}

export interface TagDetection {
  tag_id: number;
  family: string;
  hamming: number;
  decision_margin: number;
  /** [x0, y0, x1, y1, x2, y2, x3, y3] in source frame pixels */
  corners_px: number[];
  center_px: [number, number];
  valid: boolean;
  reject_reason: string | null;
  reprojection_error_px: number;
  ambiguity: number;
  range_m: number;
  t_cam_tag?: [number, number, number];
  in_layout?: boolean;
}

export interface GenericDetection {
  kind: number;
  id: number;
  label: string;
  confidence: number;
  bbox_px: [number, number, number, number];
  points_px: [number, number][];
  metrics: Record<string, number>;
}

export interface Pose2d {
  x_m: number;
  y_m: number;
  yaw_rad: number;
}

export interface Pose3d {
  x_m: number;
  y_m: number;
  z_m: number;
  qw: number;
  qx: number;
  qy: number;
  qz: number;
}

export interface PoseEstimate {
  valid: boolean;
  timestamp_ns: number;
  x_m: number;
  y_m: number;
  z_m: number;
  yaw_rad: number;
  qw: number;
  qx: number;
  qy: number;
  qz: number;
  x_std_m: number;
  y_std_m: number;
  yaw_std_rad: number;
  reproj_rms_px: number;
  ambiguity_ratio: number;
  tag_count: number;
  rejected_tag_count: number;
  used_imu_prior: boolean;
}

export interface FrameResult {
  camera_id: number;
  camera_name: string;
  sequence: number;
  capture_ns: number;
  frame_age_ms: number;
  process_us: number;
  gpu_us: number;
  width: number;
  height: number;
  backend: string;
  tracked_with_esm: boolean;
  success: boolean;
  error: string;
  calibrated_for_resolution: boolean;
  unknown_tag_ids: number[];
  is_single_tag: boolean;
  pose_trust: PoseTrust;
  high_ambiguity_warning?: boolean;
  tags: TagDetection[];
  objects: GenericDetection[];
  pose: PoseEstimate;
  depth?: DepthMapResult | null;
  stage_results?: StageExecutionTelemetry[];
}

export interface DetectorSettings {
  backend: string;
  family: string;
  quad_decimate: number;
  quad_sigma: number;
  cpu_threads: number;
  refine_edges: boolean;
  refine_photometric_interior: boolean;
  allow_contiguous_3bit: boolean;
  max_hamming: number;
  min_decision_margin: number;
  min_tag_px: number;
  gpu_pipeline_mode: string;
  gpu_roi_mode: string;
  /** Maximum single-tag IPPE ambiguity ratio accepted before rejection (0.01–1.0, default 0.25). */
  max_single_tag_ambiguity?: number;
  /** Ambiguity ratio above which a high-ambiguity warning is raised (0.0–1.0, default 0.15). */
  high_ambiguity_warning_threshold?: number;
  /** Require 2+ visible AprilTags for pose output; single-tag frames become 'single_tag_rejected'. */
  reject_single_tag_poses?: boolean;
  /** Relative multi-camera fusion weight applied to single-tag poses (0.05–1.0, default 0.35). */
  single_tag_trust_scale?: number;
  /** Maximum tag observation distance in meters (0.5–20.0 m, default 8.0 m). */
  max_tag_range_m?: number;
  /** Maximum PnP corner reprojection error in pixels (0.5–25.0 px, default 3.5 px). */
  max_reproj_error_px?: number;
}

export interface LatencyCalibrationStatus {
  active: boolean;
  sample_count: number;
  gyro_sample_count: number;
  elapsed_s: number;
}

export interface LatencyCalibrationStartResponse {
  ok: boolean;
  stable_key: string;
  active: boolean;
  sample_count: number;
}

export interface LatencyCalibrationFinishResponse {
  ok: boolean;
  stable_key?: string;
  solved_latency_offset_ms?: number;
  delta_latency_ms?: number;
  r_squared?: number;
  peak_omega_deg_s?: number;
  sample_count?: number;
  applied?: boolean;
  error?: string;
}

export interface LatencyCalibrationCancelResponse {
  ok: boolean;
  stable_key: string;
  active: boolean;
}

export interface QuarantineClearResponse {
  ok: boolean;
  stable_key: string;
  quarantined: boolean;
}

export interface CameraRebindResponse {
  ok: boolean;
  action: 'moved' | 'swapped';
  source_stable_key: string;
  target_stable_key: string;
  camera_name?: string;
  calibrations_copied?: number;
  source_camera_name?: string;
  target_camera_name?: string;
  calibrations_swapped?: boolean;
}

export interface CameraState {
  stable_key: string;
  camera_id: number;
  name: string;
  usb_port: string;
  device_id: string;
  hardware_id?: string;
  enabled: boolean;
  persisted_offline?: boolean;
  quarantined?: boolean;
  quarantine_reason?: string;
  quarantine_residual_m?: number;
  quarantine_residual_deg?: number;
  latency_calibration?: LatencyCalibrationStatus;
  status: CameraStatus;
  os_fault: CameraOsFault;
  fault_message: string;
  port_swapped: boolean;
  identify_active: boolean;
  identify_remaining_ms: number;
  active_backend: string;
  requested_mode: CameraMode;
  negotiated_mode: CameraMode;
  supported_modes?: CameraMode[];
  mode_mismatch: boolean;
  fps_degraded: boolean;
  actual_fps: number;
  latency_ms: number;
  frame_age_ms: number;
  estimated_bitrate_kbps: number;
  frames_captured: number;
  frames_processed: number;
  frames_dropped: number;
  visible_tag_count: number;
  requested_controls: CameraControls;
  actual_controls: CameraControls;
  capabilities: ControlCapabilities;
  exposure_ignored: boolean;
  gain_ignored: boolean;
  calibrated_for_resolution: boolean;
  active_calibration_key: string;
  calibrations: Record<string, CameraCalibrationEntry>;
  calibration_session: CalibrationSessionState;
  extrinsics: CameraExtrinsics | null;
  extrinsics_valid?: boolean;
  raw_invalid_extrinsics?: Record<string, unknown> | null;
  extrinsics_error?: string;
  latency_offset_ms?: number;
  detector: DetectorSettings;
  stream: StreamSettings;
  pipeline_stages?: PipelineStageSpec[];
  pose_capable?: boolean;
  latest_result: FrameResult | null;
}

export interface PerCameraPose {
  visible_tag_ids?: number[];
  stable_key: string;
  name: string;
  valid: boolean;
  included_in_fusion: boolean;
  exclude_reason: string | null;
  pose_2d: Pose2d;
  pose_3d: Pose3d;
  tag_count: number;
  pose_trust: PoseTrust;
  ambiguity_ratio: number;
  reproj_rms_px: number;
  frame_age_ms: number;
}

export interface FusionState {
  valid: boolean;
  timestamp_ns?: number;
  pose_2d: Pose2d;
  pose_3d: Pose3d;
  x_std_m: number;
  y_std_m: number;
  yaw_std_rad: number;
  cov_xy_m2?: number;
  contributing_cameras: string[];
  contributing_camera_keys: string[];
  quarantined_cameras?: string[];
  quarantined_camera_keys?: string[];
  per_camera_poses: PerCameraPose[];
  max_disagreement_m: number;
  max_disagreement_deg: number;
  disagreement_threshold_m: number;
  disagreement_threshold_deg: number;
  disagreement_alert: boolean;
  /** Rolling fused-pose publish rate (Hz) from event-driven fusion loop. */
  fusion_hz?: number;
  /** Wall compute time of ComputeMultiCameraFusion (microseconds). */
  fusion_compute_us?: number;
  /** Host latency from camera exposure midpoint to fused output (milliseconds). */
  capture_to_fusion_ms?: number;
  truth?: Pose2d;
}

/** Defensively normalizes optional fusion rate & latency metrics to non-negative finite numbers (default 0). */
export function normalizeFusionState(fusion: FusionState): FusionState {
  const nonNegFinite = (val: unknown): number =>
    typeof val === 'number' && Number.isFinite(val) && val > 0 ? val : 0;
  return {
    ...fusion,
    fusion_hz: nonNegFinite(fusion.fusion_hz),
    fusion_compute_us: nonNegFinite(fusion.fusion_compute_us),
    capture_to_fusion_ms: nonNegFinite(fusion.capture_to_fusion_ms),
  };
}

export function isPose2d(p: unknown): p is Pose2d {
  return isPlainObject(p) && [p.x_m, p.y_m, p.yaw_rad].every(Number.isFinite);
}

function isPose3d(p: unknown): p is Pose3d {
  return isPlainObject(p) &&
    [p.x_m, p.y_m, p.z_m, p.qw, p.qx, p.qy, p.qz].every(Number.isFinite);
}

export function isFusionState(f: unknown): f is FusionState {
  return isPlainObject(f) && typeof f.valid === 'boolean' &&
    typeof f.disagreement_alert === 'boolean' &&
    isPose2d(f.pose_2d) && isPose3d(f.pose_3d) &&
    (f.truth === undefined || isPose2d(f.truth)) &&
    [f.timestamp_ns, f.x_std_m, f.y_std_m, f.yaw_std_rad, f.max_disagreement_m,
      f.max_disagreement_deg, f.disagreement_threshold_m,
      f.disagreement_threshold_deg].every(Number.isFinite) &&
    (f.cov_xy_m2 === undefined || Number.isFinite(f.cov_xy_m2)) &&
    (f.fusion_hz === undefined || Number.isFinite(f.fusion_hz)) &&
    (f.fusion_compute_us === undefined || Number.isFinite(f.fusion_compute_us)) &&
    (f.capture_to_fusion_ms === undefined || Number.isFinite(f.capture_to_fusion_ms)) &&
    [f.contributing_cameras, f.contributing_camera_keys].every(
      (keys) => Array.isArray(keys) && keys.every((key) => typeof key === 'string'),
    ) &&
    Array.isArray(f.per_camera_poses) && f.per_camera_poses.every((p) =>
      isPlainObject(p) && typeof p.stable_key === 'string' && typeof p.name === 'string' &&
      typeof p.valid === 'boolean' && typeof p.included_in_fusion === 'boolean' &&
      (p.exclude_reason === null || typeof p.exclude_reason === 'string') &&
      isPose2d(p.pose_2d) && isPose3d(p.pose_3d) &&
      (p.visible_tag_ids === undefined ||
        (Array.isArray(p.visible_tag_ids) && p.visible_tag_ids.every(Number.isInteger))) &&
      VALID_POSE_TRUST.has(p.pose_trust as PoseTrust) &&
      [p.tag_count, p.ambiguity_ratio, p.reproj_rms_px, p.frame_age_ms].every(Number.isFinite),
    );
}

export interface ClockSyncState {
  shared_clock: boolean;
  clock_domain: string;
  spread_ms: number;
  warning: string | null;
}

export type RobotTransportKind = 'nt4' | 'talos';

export interface TalosTransportStatus {
  node_name: string;
  connected: boolean;
  published_topics: string[];
  status_topic: string;
  detections_topic: string;
  frames_published: number;
  last_publish_age_ms: number | null;
  sim_mode: boolean;
  sim_pose_active: boolean;
  sim_occlusion_active: boolean;
  use_imu_prior: boolean;
  imu_yaw_topic: string;
}

export interface Nt4State {
  enabled: boolean;
  connected: boolean;
  clock_synced?: boolean;
  publish_detections_json?: boolean;
  use_imu_prior?: boolean;
  resolved_address: string;
  server_host: string;
  server_port: number;
  team_number: number;
  table_prefix: string;
  gyro_rotation2d_topic?: string;
  sim_robot_pose_topic?: string;
  sim_pose_active?: boolean;
  publishing_active: boolean;
  last_publish_age_ms: number;
  server_offset_us: number;
  frames_published: number;
  warning: string | null;
}

export interface FieldTagSpec {
  id: number;
  x_m: number;
  y_m: number;
  z_m: number;
  yaw_rad: number;
  size_m: number;
  qw?: number;
  qx?: number;
  qy?: number;
  qz?: number;
}

export type FieldOriginConvention = 'field_center' | 'blue_wall';

export interface FieldImageSpec {
  path: string;
  top_px: number;
  left_px: number;
  bottom_px: number;
  right_px: number;
}

export interface FieldSpec {
  name: string;
  length_m: number;
  width_m: number;
  origin_convention?: FieldOriginConvention;
  field_image?: FieldImageSpec | null;
  layout_sha256?: string;
  layout_hash?: string;
  layout_version?: string;
  tags: FieldTagSpec[];
}

export interface FieldBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  lengthM: number;
  widthM: number;
  origin: FieldOriginConvention;
}

/**
 * Resolves the WPILib field coordinate origin convention:
 * - 'field_center': Official WPILib 2027+ convention (allwpilib PR #9590), origin at field center,
 *   +X toward Blue alliance wall, +Y left when facing +X, bounds [-L/2, +L/2] x [-W/2, +W/2].
 * - 'blue_wall': Legacy pre-2027 Blue alliance wall origin, +X toward Red, bounds [0, L] x [0, W].
 */
export function inferFieldOriginConvention(
  field:
    | Pick<FieldSpec, 'origin_convention' | 'length_m' | 'width_m' | 'tags'>
    | null
    | undefined,
): FieldOriginConvention {
  if (
    field?.origin_convention === 'field_center' ||
    field?.origin_convention === 'blue_wall'
  ) {
    return field.origin_convention;
  }
  const lengthM =
    field && Number.isFinite(field.length_m) && field.length_m > 0
      ? field.length_m
      : DEFAULT_FIELD_LENGTH_M;
  const widthM =
    field && Number.isFinite(field.width_m) && field.width_m > 0
      ? field.width_m
      : DEFAULT_FIELD_WIDTH_M;
  const tags = field?.tags ?? [];
  for (const tag of tags) {
    if (
      (Number.isFinite(tag.x_m) && tag.x_m < -FIELD_ORIGIN_INFERENCE_EPSILON_M) ||
      (Number.isFinite(tag.y_m) && tag.y_m < -FIELD_ORIGIN_INFERENCE_EPSILON_M)
    ) {
      return 'field_center';
    }
  }
  const halfLen = lengthM * 0.5;
  const halfWid = widthM * 0.5;
  for (const tag of tags) {
    if (
      (Number.isFinite(tag.x_m) && tag.x_m > halfLen + FIELD_ORIGIN_INFERENCE_EPSILON_M) ||
      (Number.isFinite(tag.y_m) && tag.y_m > halfWid + FIELD_ORIGIN_INFERENCE_EPSILON_M)
    ) {
      return 'blue_wall';
    }
  }
  return 'field_center';
}

export function getFieldBounds(
  field:
    | Pick<FieldSpec, 'origin_convention' | 'length_m' | 'width_m' | 'tags'>
    | null
    | undefined,
): FieldBounds {
  const lengthM =
    field && Number.isFinite(field.length_m) && field.length_m > 0
      ? field.length_m
      : DEFAULT_FIELD_LENGTH_M;
  const widthM =
    field && Number.isFinite(field.width_m) && field.width_m > 0
      ? field.width_m
      : DEFAULT_FIELD_WIDTH_M;
  const origin = inferFieldOriginConvention(field);
  if (origin === 'field_center') {
    const halfLen = lengthM * 0.5;
    const halfWid = widthM * 0.5;
    return {
      minX: -halfLen,
      maxX: halfLen,
      minY: -halfWid,
      maxY: halfWid,
      lengthM,
      widthM,
      origin,
    };
  }
  return {
    minX: 0,
    maxX: lengthM,
    minY: 0,
    maxY: widthM,
    lengthM,
    widthM,
    origin,
  };
}

export interface RecordingSummary {
  output_dir: string;
  dir?: string;
  frames_written: number;
  bytes_written: number;
  max_bytes?: number;
}

export type RecordingState = RecordingSummary;

export type MatchRecordingTriggerMode =
  | 'off'
  | 'fms_match'
  | 'fms_attached'
  | 'any_enabled';

export type MatchStatus = 'recording' | 'complete' | 'recovered';

export interface FmsState {
  connected: boolean;
  control_word: number;
  enabled: boolean;
  autonomous: boolean;
  test_mode: boolean;
  e_stopped: boolean;
  fms_attached: boolean;
  ds_attached: boolean;
  event_name: string;
  match_type: number;
  match_type_label: string;
  match_number: number;
  replay_number: number;
  is_red_alliance: boolean;
  match_label: string;
}

export interface MatchRecordingConfig {
  trigger_mode: MatchRecordingTriggerMode;
  target_fps: number;
  bitrate_kbps: number;
  max_dimension_px: number;
  stop_grace_s: number;
  max_duration_s: number;
  fragment_interval_s: number;
  max_disk_bytes: number;
  record_telemetry: boolean;
}

export type MatchRecordingConfigPatch = Partial<MatchRecordingConfig>;

export interface MatchRecordingStatus {
  config: MatchRecordingConfig;
  active: boolean;
  active_match_id: string;
  active_match_label: string;
  trigger_reason: string;
  elapsed_s: number;
  grace_remaining_s: number;
  frames_written: number;
  frames_dropped: number;
  bytes_written: number;
  disk_used_bytes: number;
  match_count: number;
  encoder_backend: string;
  supported: boolean;
  last_error: string;
}

export interface MatchEventCounts {
  high_ambiguity: number;
  single_tag_rejected: number;
  disagreement: number;
  pose_lost: number;
  camera_quarantined?: number;
}

export interface MatchTrackManifest {
  camera_key: string;
  camera_name: string;
  filename: string;
  video_url: string;
  width: number;
  height: number;
  fps: number;
  frames_written: number;
  frames_dropped: number;
  bytes_written: number;
  codec: string;
  mime_type: string;
  playable_in_browser: boolean;
}

export interface MatchManifest {
  match_id: string;
  label: string;
  status: MatchStatus;
  trigger_reason: string;
  started_utc: string;
  ended_utc: string;
  duration_s: number;
  total_bytes: number;
  target_fps: number;
  bitrate_kbps: number;
  fragment_interval_s: number;
  fms: FmsState;
  has_telemetry: boolean;
  telemetry_samples: number;
  has_overlays?: boolean;
  overlay_frames?: number;
  event_counts: MatchEventCounts;
  tracks: MatchTrackManifest[];
}

export interface MatchOverlayTag {
  id: number;
  corners: [number, number][];
  center: [number, number];
  valid: boolean;
  rejected_reason: string;
  decision_margin: number;
  distance_m: number;
  reproj_error_px: number;
}

export interface MatchOverlayObject {
  label: string;
  class_id: number;
  confidence: number;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface MatchOverlayFrame {
  t_s: number;
  width: number;
  height: number;
  pose_trust: string;
  high_ambiguity_warning: boolean;
  tags: MatchOverlayTag[];
  objects: MatchOverlayObject[];
}

export interface MatchOverlaysResponse {
  match_id: string;
  cameras: Record<string, MatchOverlayFrame[]>;
}

export interface MatchListResponse {
  matches: MatchManifest[];
  disk_used_bytes: number;
  max_disk_bytes: number;
  active_match_id: string;
}

export interface MatchStartStopResponse {
  ok: boolean;
  match?: MatchManifest;
  match_recording?: MatchRecordingStatus;
}

export interface MatchDeleteResponse {
  ok: boolean;
  deleted: string;
}

export interface MatchTelemetryCameraSample {
  key: string;
  name: string;
  valid: boolean;
  pose_trust: PoseTrust;
  tag_count: number;
  tag_ids: number[];
  ambiguity: number;
  reproj_error_px: number;
  fps: number;
  high_ambiguity_warning: boolean;
}

export interface MatchTelemetrySample {
  t_s: number;
  fms: {
    enabled: boolean;
    autonomous: boolean;
    fms_attached: boolean;
    e_stopped: boolean;
  };
  fusion: {
    valid: boolean;
    x_m: number;
    y_m: number;
    yaw_deg: number;
    tag_count: number;
    max_disagreement_m: number;
    disagreement_alert: boolean;
    contributing_cameras: string[];
  };
  cameras: MatchTelemetryCameraSample[];
  events: string[];
}

export interface MatchTelemetryResponse {
  match_id: string;
  samples: MatchTelemetrySample[];
}

export const DEFAULT_FMS_STATE: FmsState = {
  connected: false,
  control_word: 0,
  enabled: false,
  autonomous: false,
  test_mode: false,
  e_stopped: false,
  fms_attached: false,
  ds_attached: false,
  event_name: '',
  match_type: 0,
  match_type_label: 'None',
  match_number: 0,
  replay_number: 0,
  is_red_alliance: false,
  match_label: '',
};

export const DEFAULT_MATCH_RECORDING_CONFIG: MatchRecordingConfig = {
  trigger_mode: 'fms_match',
  target_fps: MATCH_REC_DEFAULT_TARGET_FPS,
  bitrate_kbps: MATCH_REC_DEFAULT_BITRATE_KBPS,
  max_dimension_px: MATCH_REC_DEFAULT_DIMENSION_PX,
  stop_grace_s: MATCH_REC_DEFAULT_STOP_GRACE_S,
  max_duration_s: MATCH_REC_DEFAULT_MAX_DURATION_S,
  fragment_interval_s: MATCH_REC_DEFAULT_FRAGMENT_INTERVAL_S,
  max_disk_bytes: MATCH_REC_DEFAULT_DISK_BYTES,
  record_telemetry: true,
};

export const DEFAULT_MATCH_RECORDING_STATUS: MatchRecordingStatus = {
  config: {...DEFAULT_MATCH_RECORDING_CONFIG},
  active: false,
  active_match_id: '',
  active_match_label: '',
  trigger_reason: '',
  elapsed_s: 0,
  grace_remaining_s: 0,
  frames_written: 0,
  frames_dropped: 0,
  bytes_written: 0,
  disk_used_bytes: 0,
  match_count: 0,
  encoder_backend: 'h264_fmp4',
  supported: true,
  last_error: '',
};

export interface DeviceDescriptor {
  id: string;
  name: string;
}

export interface AppSnapshot {
  version: string;
  bundle_id?: string;
  binary_sha256?: string;
  config_load_error?: string;
  config_warnings?: string[];
  layout_load_error?: string;
  gpu_available: boolean;
  demo_mode?: boolean;
  /** Robot-driven simulation requested, independent of NT4 pose availability. */
  sim_mode?: boolean;
  replay_mode?: boolean;
  fms_stream_policy?: FmsStreamPolicy;
  fms_stream_mode_active?: FmsStreamActiveMode;
  stream_shed_for_fms?: boolean;
  match_lock: boolean;
  match_lock_unlock_requires_token?: boolean;
  unsaved_changes: boolean;
  config_path: string;
  bandwidth_kbps: number;
  bandwidth_cap_kbps: number;
  radio_bandwidth_limit_kbps?: number;
  active_fault_scenario: FaultScenarioId;
  active_fault_camera: string | null;
  system_health: SystemHealth;
  field: FieldSpec;
  robot_transport?: RobotTransportKind;
  nt4: Nt4State;
  talos?: TalosTransportStatus | null;
  clock_sync: ClockSyncState;
  fusion: FusionState;
  devices: DeviceDescriptor[];
  recording: RecordingSummary;
  fms?: FmsState;
  match_recording?: MatchRecordingStatus;
  ml_capabilities?: MlCapabilities;
  field_3d?: Field3dState;
  asset_catalog?: CatalogAssetStatus[];
  slam?: SlamSummary;
  cameras: CameraState[];
}

export interface RecordedEntry {
  id: string;
  image_url: string;
  metadata: Record<string, unknown>;
}

export interface OverlayOptions {
  showQuads: boolean;
  showCornerIndices: boolean;
  showTagIds: boolean;
  showRejected: boolean;
  showObjects: boolean;
  showDepth: boolean;
  showCrosshair: boolean;
}

export interface CameraConfigPatch {
  name?: string;
  enabled?: boolean;
  requested_mode?: Partial<CameraMode>;
  controls?: Partial<CameraControls>;
  detector?: Partial<DetectorSettings>;
  stream?: Partial<StreamSettings>;
  extrinsics?: Partial<CameraExtrinsics>;
  latency_offset_ms?: number;
  pipeline_stages?: PipelineStageSpec[];
}

export interface CopyFromCameraRequest {
  source_key: string;
  copy_detector: boolean;
  copy_stream: boolean;
  copy_controls: boolean;
  copy_calibration: boolean;
  confirm_calibration_warning: boolean;
}

export interface Nt4ConfigPatch {
  enabled?: boolean;
  server_host?: string;
  server_port?: number;
  team_number?: number;
  table_prefix?: string;
  publish_detections_json?: boolean;
  use_imu_prior?: boolean;
  gyro_rotation2d_topic?: string;
  sim_robot_pose_topic?: string;
}

export interface TalosConfigPatch {
  use_imu_prior: boolean;
}

export interface FusionConfigPatch {
  disagreement_threshold_m?: number;
  disagreement_threshold_deg?: number;
}

export type FieldLayoutRequest =
  | { preset: '2026-rebuilt-welded' | '2026-rebuilt-andymark' | 'demo-arena' }
  | { json: unknown; name?: string };

export interface SnapshotCaptureResponse {
  saved: boolean;
  frames_written: number;
}

export interface Vis2PacketMeta {
  stable_key: string;
  camera_name: string;
  is_thumb: boolean;
  is_jpeg?: boolean;
  source_width: number;
  source_height: number;
  stream_width: number;
  stream_height: number;
  frame_age_ms: number;
  actual_fps: number;
  latency_ms: number;
  estimated_bitrate_kbps: number;
  total_bandwidth_kbps?: number;
  status: CameraStatus;
  os_fault: CameraOsFault;
  identify_active: boolean;
  calibrated_for_resolution: boolean;
  result: FrameResult;
  fusion?: FusionState;
  truth?: Pose2d;
}

export interface Vis2Packet {
  version: 2;
  flags: number;
  isThumb: boolean;
  isJpeg: boolean;
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  /** Raw Gray8 bytes (when !isJpeg) or compressed JPEG bytes (when isJpeg). */
  pixels: Uint8Array;
  meta: Vis2PacketMeta;
}

export type CameraDisplayRotation = 0 | 90 | 180 | 270;

const FULL_CIRCLE_DEG = 360;
const QUADRANT_STEP_DEG = 90;
const UPSIDE_DOWN_ROTATION_DEG = 180;
// Minimum image-plane projection of world +Z before camera is considered pitched nearly straight up/down.
const MIN_VERTICAL_UP_PROJECTION = 0.25;

function resolveExtrinsicAngleRad(
  deg: number | undefined,
  rad: number | undefined,
): number | null {
  if (deg !== undefined) {
    return typeof deg === 'number' && Number.isFinite(deg)
      ? deg * DEG_TO_RAD
      : null;
  }
  if (rad !== undefined) {
    return typeof rad === 'number' && Number.isFinite(rad) ? rad : null;
  }
  return 0;
}

function mat3Mul(a: readonly number[], b: readonly number[]): number[] {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

// Optical (+X right, +Y down, +Z forward) -> NWU (+X forward, +Y left, +Z up)
const K_R_NWU_OPT: readonly number[] = [0, 0, 1, -1, 0, 0, 0, -1, 0];

/**
 * Computes the clockwise display rotation (0 | 90 | 180 | 270 deg) needed to show
 * the camera stream upright, matching CameraExtrinsics::ToRobotFromCamera()
 * in core/field_layout.cc.
 */
export function getCameraDisplayRotationDeg(
  extrinsics?: Partial<CameraExtrinsics> | null,
): CameraDisplayRotation {
  if (!extrinsics) return 0;
  const roll = resolveExtrinsicAngleRad(extrinsics.roll_deg, extrinsics.roll_rad);
  const pitch = resolveExtrinsicAngleRad(extrinsics.pitch_deg, extrinsics.pitch_rad);
  const yaw = resolveExtrinsicAngleRad(extrinsics.yaw_deg, extrinsics.yaw_rad);
  if (roll === null || pitch === null || yaw === null) {
    return 0;
  }

  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);

  const rx = [1, 0, 0, 0, cr, -sr, 0, sr, cr];
  const ry = [cp, 0, sp, 0, 1, 0, -sp, 0, cp];
  const rz = [cy, -sy, 0, sy, cy, 0, 0, 0, 1];

  const rMount = mat3Mul(rz, mat3Mul(ry, rx));
  const r = mat3Mul(rMount, K_R_NWU_OPT);

  // World +Z projected onto camera image right (+X_cam = R[6]) and image up (-Y_cam = -R[7])
  const uUp = r[6];
  const vUp = -r[7];
  if (Math.hypot(uUp, vUp) < MIN_VERTICAL_UP_PROJECTION) {
    return 0;
  }

  const deg = -Math.atan2(uUp, vUp) * RAD_TO_DEG;
  const wrapped = ((deg % FULL_CIRCLE_DEG) + FULL_CIRCLE_DEG) % FULL_CIRCLE_DEG;
  const quadrant = Math.round(wrapped / QUADRANT_STEP_DEG) % 4;
  return ([0, 90, 180, 270] as const)[quadrant];
}

export function isCameraUpsideDown(
  extrinsics?: Partial<CameraExtrinsics> | null,
): boolean {
  return getCameraDisplayRotationDeg(extrinsics) === UPSIDE_DOWN_ROTATION_DEG;
}

export interface ResolvedCapabilityBounds {
  minExposureMs: number;
  maxExposureMs: number;
  exposureStepMs: number;
  minGain: number;
  maxGain: number;
  gainStep: number;
  clampExposureMs: (value: number) => number;
  clampGain: (value: number) => number;
}

export function clampToBounds(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  if (value === Infinity) return max;
  if (value === -Infinity) return min;
  return Math.max(min, Math.min(max, value));
}

export function clampMaxHamming(value: number): number {
  if (Number.isNaN(value)) return MIN_HAMMING_BITS;
  return clampToBounds(Math.round(value), MIN_HAMMING_BITS, MAX_HAMMING_BITS);
}

export function clampQuadDecimate(value: number): number {
  return clampToBounds(value, MIN_QUAD_DECIMATE, MAX_QUAD_DECIMATE);
}

export function clampQuadSigmaPx(value: number): number {
  return clampToBounds(value, MIN_QUAD_SIGMA_PX, MAX_QUAD_SIGMA_PX);
}

export function clampCpuThreads(value: number): number {
  if (Number.isNaN(value)) return MIN_CPU_THREADS;
  return clampToBounds(Math.round(value), MIN_CPU_THREADS, MAX_CPU_THREADS);
}

export function clampDecisionMargin(value: number): number {
  return clampToBounds(value, MIN_DECISION_MARGIN, MAX_DECISION_MARGIN);
}

export function clampMinTagPx(value: number): number {
  if (Number.isNaN(value)) return MIN_TAG_SIZE_PX;
  return clampToBounds(Math.round(value), MIN_TAG_SIZE_PX, MAX_TAG_SIZE_PX);
}

export function clampMaxSingleTagAmbiguity(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_MAX_SINGLE_TAG_AMBIGUITY;
  return clampToBounds(value, MIN_SINGLE_TAG_AMBIGUITY, MAX_SINGLE_TAG_AMBIGUITY);
}

export function clampHighAmbiguityWarn(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_HIGH_AMBIGUITY_WARN;
  return clampToBounds(value, MIN_HIGH_AMBIGUITY_WARN, MAX_HIGH_AMBIGUITY_WARN);
}

export function clampSingleTagTrustScale(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_SINGLE_TAG_TRUST_SCALE;
  return clampToBounds(value, MIN_SINGLE_TAG_TRUST_SCALE, MAX_SINGLE_TAG_TRUST_SCALE);
}

export function clampMaxTagRangeM(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_MAX_TAG_RANGE_M;
  return clampToBounds(value, MIN_MAX_TAG_RANGE_M, MAX_MAX_TAG_RANGE_M);
}

export function clampMaxReprojErrorPx(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_MAX_REPROJ_ERROR_PX;
  return clampToBounds(value, MIN_MAX_REPROJ_ERROR_PX, MAX_MAX_REPROJ_ERROR_PX);
}

// Fallback exposure/gain slider bounds & stepping when hardware capabilities omit limits.
const MIN_SUPPORTED_EXPOSURE_MS = 0.05;
const DEFAULT_MIN_EXPOSURE_MS = 0.1;
const DEFAULT_MAX_EXPOSURE_MS = 100;
const MIN_EXPOSURE_SPAN_MS = 0.1;
const COARSE_EXPOSURE_RANGE_MS = 100;
const COARSE_EXPOSURE_STEP_MS = 0.5;
const FINE_EXPOSURE_STEP_MS = 0.1;
const DEFAULT_MIN_GAIN = 0;
const DEFAULT_MAX_GAIN = 100;
const FINE_GAIN_RANGE_THRESHOLD = 20;
const FINE_GAIN_STEP = 0.5;
const COARSE_GAIN_STEP = 1;

export function resolveCapabilityBounds(
  capabilities?: Partial<ControlCapabilities> | null,
): ResolvedCapabilityBounds {
  const minExposureMs =
    typeof capabilities?.min_exposure_ms === 'number' &&
    Number.isFinite(capabilities.min_exposure_ms)
      ? Math.max(MIN_SUPPORTED_EXPOSURE_MS, capabilities.min_exposure_ms)
      : DEFAULT_MIN_EXPOSURE_MS;
  const maxExposureMs =
    typeof capabilities?.max_exposure_ms === 'number' &&
    Number.isFinite(capabilities.max_exposure_ms)
      ? Math.max(minExposureMs + MIN_EXPOSURE_SPAN_MS, capabilities.max_exposure_ms)
      : DEFAULT_MAX_EXPOSURE_MS;
  const exposureStepMs =
    maxExposureMs - minExposureMs >= COARSE_EXPOSURE_RANGE_MS
      ? COARSE_EXPOSURE_STEP_MS
      : FINE_EXPOSURE_STEP_MS;

  const minGain =
    typeof capabilities?.min_gain === 'number' &&
    Number.isFinite(capabilities.min_gain)
      ? capabilities.min_gain
      : DEFAULT_MIN_GAIN;
  const maxGain =
    typeof capabilities?.max_gain === 'number' &&
    Number.isFinite(capabilities.max_gain)
      ? Math.max(minGain + 1, capabilities.max_gain)
      : DEFAULT_MAX_GAIN;
  const gainStep =
    maxGain - minGain <= FINE_GAIN_RANGE_THRESHOLD ? FINE_GAIN_STEP : COARSE_GAIN_STEP;

  return {
    minExposureMs,
    maxExposureMs,
    exposureStepMs,
    minGain,
    maxGain,
    gainStep,
    clampExposureMs: (value: number) =>
      clampToBounds(value, minExposureMs, maxExposureMs),
    clampGain: (value: number) => clampToBounds(value, minGain, maxGain),
  };
}

export type CameraMarkerShape = 'circle' | 'triangle' | 'square' | 'diamond';

export interface CameraVisualIdentity {
  colorLight: string;
  colorDark: string;
  shape: CameraMarkerShape;
  shapeLabel: string;
}

/** Deterministic per-camera color + shape pairing so cameras are never distinguished by color alone. */
export const CAMERA_VISUAL_IDENTITIES: readonly CameraVisualIdentity[] = [
  {
    colorLight: '#005FCC',
    colorDark: '#60A5FA',
    shape: 'circle',
    shapeLabel: 'Circle',
  },
  {
    colorLight: '#0A7A59',
    colorDark: '#2DD4A8',
    shape: 'triangle',
    shapeLabel: 'Triangle',
  },
  {
    colorLight: '#B45309',
    colorDark: '#F59E0B',
    shape: 'square',
    shapeLabel: 'Square',
  },
  {
    colorLight: '#7C3AED',
    colorDark: '#C084FC',
    shape: 'diamond',
    shapeLabel: 'Diamond',
  },
] as const;

export function getCameraVisualIdentity(index: number): CameraVisualIdentity {
  const safe = ((index % CAMERA_VISUAL_IDENTITIES.length) + CAMERA_VISUAL_IDENTITIES.length) %
    CAMERA_VISUAL_IDENTITIES.length;
  return CAMERA_VISUAL_IDENTITIES[safe];
}

// Reusable decoder to prevent per-frame heap allocation.
const utf8Decoder = new TextDecoder();

const VALID_CAMERA_STATUSES = new Set<CameraStatus>([
  'ok',
  'degraded',
  'stale',
  'disconnected',
  'fault',
  'disabled',
  'unknown',
]);

const VALID_CAMERA_OS_FAULTS = new Set<CameraOsFault>([
  'none',
  'permission_denied',
  'device_in_use',
  'bus_dropped',
  'open_failed',
  'unknown',
]);

const VALID_POSE_TRUST = new Set<PoseTrust>([
  'multi_tag',
  'single_tag_low_trust',
  'single_tag_rejected',
  'high_ambiguity',
  'uncalibrated',
  'no_apriltag',
  'invalid',
]);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

function finiteNumberOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

export function normalizePipelineStages(raw: unknown): PipelineStageSpec[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const stages: PipelineStageSpec[] = [];
  for (const entry of raw) {
    if (!isPlainObject(entry)) continue;
    const id = typeof entry.id === 'string' ? entry.id.trim() : '';
    const kind = typeof entry.kind === 'string' ? entry.kind.trim() : '';
    if (!id || !kind) continue;
    const executionMode: StageExecutionMode =
      entry.execution_mode === 'async' ? 'async' : 'sync';
    const rawAge = entry.max_result_age_ms;
    const maxResultAgeMs =
      typeof rawAge === 'number' && Number.isFinite(rawAge) && rawAge > 0
        ? clampToBounds(rawAge, MIN_ASYNC_MAX_RESULT_AGE_MS, MAX_ASYNC_MAX_RESULT_AGE_MS)
        : DEFAULT_ASYNC_MAX_RESULT_AGE_MS;
    const rawTargetFps = entry.target_fps;
    const targetFps =
      typeof rawTargetFps === 'number' && Number.isFinite(rawTargetFps)
        ? clampToBounds(rawTargetFps, MIN_STAGE_TARGET_FPS, MAX_STAGE_TARGET_FPS)
        : MIN_STAGE_TARGET_FPS;
    const config = isPlainObject(entry.config) ? {...entry.config} : {};
    stages.push({
      id,
      kind,
      enabled: Boolean(entry.enabled),
      execution_mode: executionMode,
      max_result_age_ms: maxResultAgeMs,
      target_fps: targetFps,
      config,
    });
  }
  return stages;
}

export function isCameraPoseCapable(
  cam: Pick<CameraState, 'pose_capable' | 'pipeline_stages'> | null | undefined,
): boolean {
  if (!cam) return true;
  if (typeof cam.pose_capable === 'boolean') return cam.pose_capable;
  if (Array.isArray(cam.pipeline_stages) && cam.pipeline_stages.length > 0) {
    return cam.pipeline_stages.some((s) => s.enabled && s.kind === 'apriltag');
  }
  return true;
}

export function pipelineNeedsColorFrames(
  stages: readonly PipelineStageSpec[] | undefined,
): boolean {
  if (!Array.isArray(stages)) return false;
  return stages.some(
    (s) =>
      s.enabled &&
      (s.kind === 'ml_object' || s.kind === 'ml_depth' || s.kind === 'color'),
  );
}

export function normalizeDepthMapResult(raw: unknown): DepthMapResult | null {
  if (!isPlainObject(raw)) return null;
  const width = Math.max(0, Math.trunc(finiteNumberOr(raw.width, 0)));
  const height = Math.max(0, Math.trunc(finiteNumberOr(raw.height, 0)));
  const previewWidth = Math.max(0, Math.trunc(finiteNumberOr(raw.preview_width, 0)));
  const previewHeight = Math.max(0, Math.trunc(finiteNumberOr(raw.preview_height, 0)));
  const expectedPreviewLen = previewWidth * previewHeight;
  let previewGrid: number[] | undefined;
  if (
    expectedPreviewLen > 0 &&
    Array.isArray(raw.preview_grid) &&
    raw.preview_grid.length === expectedPreviewLen
  ) {
    const normalizedGrid = new Array<number>(expectedPreviewLen);
    let allFinite = true;
    for (let i = 0; i < expectedPreviewLen; i++) {
      const v = raw.preview_grid[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        allFinite = false;
        break;
      }
      normalizedGrid[i] = Math.round(clampToBounds(v, MIN_BYTE_CHANNEL, MAX_BYTE_CHANNEL));
    }
    if (allFinite) {
      previewGrid = normalizedGrid;
    }
  }
  const minVal = finiteNumberOr(raw.min_value, Number.NaN);
  const maxVal = finiteNumberOr(raw.max_value, Number.NaN);
  const centerVal = finiteNumberOr(raw.center_value, Number.NaN);
  const p10Val = finiteNumberOr(raw.p10_value, Number.NaN);
  const p50Val = finiteNumberOr(raw.p50_value, Number.NaN);
  const p90Val = finiteNumberOr(raw.p90_value, Number.NaN);
  let validRoi: [number, number, number, number] | undefined;
  if (
    Array.isArray(raw.valid_roi) &&
    raw.valid_roi.length === 4 &&
    raw.valid_roi.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    const rx = clampToBounds(raw.valid_roi[0] as number, 0, 1);
    const ry = clampToBounds(raw.valid_roi[1] as number, 0, 1);
    const rw = clampToBounds(raw.valid_roi[2] as number, 0, 1 - rx);
    const rh = clampToBounds(raw.valid_roi[3] as number, 0, 1 - ry);
    if (rw > 0 && rh > 0) {
      validRoi = [rx, ry, rw, rh];
    }
  }
  const statsFinite =
    Number.isFinite(minVal) &&
    Number.isFinite(maxVal) &&
    Number.isFinite(centerVal);
  return {
    valid: Boolean(raw.valid) && width > 0 && height > 0 && statsFinite,
    stage_id: typeof raw.stage_id === 'string' ? raw.stage_id : '',
    runtime: typeof raw.runtime === 'string' ? raw.runtime : '',
    source_sequence: Math.max(0, Math.trunc(finiteNumberOr(raw.source_sequence, 0))),
    source_capture_ns: Math.max(0, finiteNumberOr(raw.source_capture_ns, 0)),
    infer_time_us: Math.max(0, finiteNumberOr(raw.infer_time_us, 0)),
    width,
    height,
    unit: typeof raw.unit === 'string' && raw.unit.trim() ? raw.unit : 'relative',
    min_value: Number.isFinite(minVal) ? minVal : 0,
    max_value: Number.isFinite(maxVal) ? maxVal : 0,
    center_value: Number.isFinite(centerVal) ? centerVal : 0,
    p10_value: Number.isFinite(p10Val) ? p10Val : 0,
    p50_value: Number.isFinite(p50Val) ? p50Val : 0,
    p90_value: Number.isFinite(p90Val) ? p90Val : 0,
    ...(validRoi ? {valid_roi: validRoi} : {}),
    preview_width: previewGrid ? previewWidth : 0,
    preview_height: previewGrid ? previewHeight : 0,
    ...(previewGrid ? {preview_grid: previewGrid} : {}),
  };
}

export function normalizeStageResults(raw: unknown): StageExecutionTelemetry[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const results: StageExecutionTelemetry[] = [];
  for (const item of raw) {
    if (!isPlainObject(item)) continue;
    const stageId = typeof item.stage_id === 'string' ? item.stage_id : '';
    const kind = typeof item.kind === 'string' ? item.kind : '';
    if (!stageId && !kind) continue;
    const rawActualFps = item.actual_fps;
    const actualFps =
      typeof rawActualFps === 'number' && Number.isFinite(rawActualFps) && rawActualFps >= 0
        ? rawActualFps
        : undefined;
    results.push({
      stage_id: stageId,
      kind,
      execution_mode: item.execution_mode === 'async' ? 'async' : 'sync',
      success: Boolean(item.success),
      error: typeof item.error === 'string' ? item.error : '',
      process_us: Math.max(0, finiteNumberOr(item.process_us, 0)),
      ...(actualFps !== undefined ? {actual_fps: actualFps} : {}),
      source_sequence: Math.max(0, Math.trunc(finiteNumberOr(item.source_sequence, 0))),
      source_capture_ns: Math.max(0, finiteNumberOr(item.source_capture_ns, 0)),
      output_count: Math.max(0, Math.trunc(finiteNumberOr(item.output_count, 0))),
    });
  }
  return results;
}

export function normalizeMlCapabilities(raw: unknown): MlCapabilities | undefined {
  if (!isPlainObject(raw)) return undefined;
  const runtimes: MlRuntimeInfo[] = Array.isArray(raw.runtimes)
    ? raw.runtimes.filter(isPlainObject).map((rt) => ({
        runtime: typeof rt.runtime === 'string' ? rt.runtime : '',
        display_name:
          typeof rt.display_name === 'string'
            ? rt.display_name
            : typeof rt.runtime === 'string'
              ? rt.runtime
              : 'Unknown',
        available: Boolean(rt.available),
        supported_extensions: Array.isArray(rt.supported_extensions)
          ? rt.supported_extensions.filter((ext): ext is string => typeof ext === 'string')
          : [],
        status_note: typeof rt.status_note === 'string' ? rt.status_note : '',
      })).filter((rt) => rt.runtime.length > 0)
    : [];
  const computeUnits: string[] = Array.isArray(raw.compute_units)
    ? raw.compute_units.filter((u): u is string => typeof u === 'string' && u.length > 0)
    : ['all', 'cpu_and_ne', 'cpu_and_gpu', 'cpu_only'];
  const models: MlModelEntry[] = Array.isArray(raw.models)
    ? raw.models.filter(isPlainObject).map((m) => ({
        name: typeof m.name === 'string' ? m.name : '',
        path: typeof m.path === 'string' ? m.path : '',
        runtime: typeof m.runtime === 'string' ? m.runtime : '',
        format: typeof m.format === 'string' ? m.format : '',
        size_bytes: Math.max(0, Math.trunc(finiteNumberOr(m.size_bytes, 0))),
        modified_iso: typeof m.modified_iso === 'string' ? m.modified_iso : '',
      })).filter((m) => m.name.length > 0 && m.path.length > 0)
    : [];
  return {
    models_dir: typeof raw.models_dir === 'string' ? raw.models_dir : '',
    runtimes,
    compute_units: computeUnits,
    models,
  };
}

const VALID_CATALOG_ASSET_STATES = new Set<CatalogAssetState>([
  'installed',
  'not_installed',
  'downloading',
  'error',
]);

export function normalizeCatalogAssetStatus(raw: unknown): CatalogAssetStatus | null {
  if (!isPlainObject(raw)) return null;
  const id = typeof raw.id === 'string' ? raw.id.trim() : '';
  const name = typeof raw.name === 'string' ? raw.name.trim() : '';
  if (!id || !name) return null;
  const installed = Boolean(raw.installed);
  const rawState = typeof raw.state === 'string' ? raw.state : '';
  const state: CatalogAssetState = VALID_CATALOG_ASSET_STATES.has(rawState as CatalogAssetState)
    ? (rawState as CatalogAssetState)
    : installed
      ? 'installed'
      : 'not_installed';
  const rawPct = finiteNumberOr(
    raw.progress_pct,
    installed && state === 'installed' ? MAX_CATALOG_PROGRESS_PCT : MIN_CATALOG_PROGRESS_PCT,
  );
  const progressPct = clampToBounds(rawPct, MIN_CATALOG_PROGRESS_PCT, MAX_CATALOG_PROGRESS_PCT);
  const recommendedConfig = isPlainObject(raw.recommended_config)
    ? {...raw.recommended_config}
    : undefined;
  return {
    id,
    name,
    display_name:
      typeof raw.display_name === 'string' && raw.display_name.trim()
        ? raw.display_name.trim()
        : name,
    description: typeof raw.description === 'string' ? raw.description : '',
    kind: typeof raw.kind === 'string' ? raw.kind : '',
    runtime: typeof raw.runtime === 'string' ? raw.runtime : '',
    target_dir: typeof raw.target_dir === 'string' ? raw.target_dir : 'models',
    default_sync: Boolean(raw.default_sync),
    size_bytes: Math.max(0, Math.trunc(finiteNumberOr(raw.size_bytes, 0))),
    installed,
    state,
    progress_pct: progressPct,
    error: typeof raw.error === 'string' ? raw.error : '',
    ...(recommendedConfig ? {recommended_config: recommendedConfig} : {}),
  };
}

export function normalizeAssetCatalog(raw: unknown): CatalogAssetStatus[] | undefined {
  const arr = Array.isArray(raw)
    ? raw
    : isPlainObject(raw) && Array.isArray(raw.assets)
      ? raw.assets
      : null;
  if (!arr) return undefined;
  const assets: CatalogAssetStatus[] = [];
  for (const item of arr) {
    const normalized = normalizeCatalogAssetStatus(item);
    if (normalized) assets.push(normalized);
  }
  return assets;
}

export function normalizeField3dState(raw: unknown): Field3dState | undefined {
  if (!isPlainObject(raw)) return undefined;
  const meshes: FieldMeshEntry[] = Array.isArray(raw.meshes)
    ? raw.meshes
        .filter(isPlainObject)
        .map((m) => ({
          name: typeof m.name === 'string' ? m.name : '',
          path: typeof m.path === 'string' ? m.path : '',
          size_bytes: Math.max(0, Math.trunc(finiteNumberOr(m.size_bytes, 0))),
          modified_iso: typeof m.modified_iso === 'string' ? m.modified_iso : '',
        }))
        .filter((m) => m.name.length > 0)
    : [];
  return {
    fields_dir: typeof raw.fields_dir === 'string' ? raw.fields_dir : '',
    active_mesh: typeof raw.active_mesh === 'string' ? raw.active_mesh : '',
    metal_renderer_available: Boolean(raw.metal_renderer_available),
    meshes,
  };
}

const VALID_SLAM_FRAME_MODES = new Set<SlamFrameMode>(['field', 'local_camera', 'inactive']);
const VALID_SLAM_SCALE_METHODS = new Set<SlamScaleMethod>([
  'metric',
  'apriltag',
  'apriltag_floor',
  'floor_plane',
  'uncalibrated_relative',
]);

export function normalizeSlamFrameMode(raw: unknown): SlamFrameMode {
  return typeof raw === 'string' && VALID_SLAM_FRAME_MODES.has(raw as SlamFrameMode)
    ? (raw as SlamFrameMode)
    : 'inactive';
}

export function normalizeSlamScaleMethod(raw: unknown): SlamScaleMethod {
  return typeof raw === 'string' && VALID_SLAM_SCALE_METHODS.has(raw as SlamScaleMethod)
    ? (raw as SlamScaleMethod)
    : 'uncalibrated_relative';
}

export function normalizeSlamMapConfig(raw: unknown): SlamMapConfig {
  const c = isPlainObject(raw) ? raw : {};
  const minObsZ = finiteNumberOr(c.min_obstacle_z_m, DEFAULT_SLAM_MIN_OBSTACLE_Z_M);
  const rawMaxObsZ = finiteNumberOr(c.max_obstacle_z_m, DEFAULT_SLAM_MAX_OBSTACLE_Z_M);
  const minRange = finiteNumberOr(c.min_range_m, DEFAULT_SLAM_MIN_RANGE_M);
  const rawMaxRange = finiteNumberOr(c.max_range_m, DEFAULT_SLAM_MAX_RANGE_M);
  return {
    grid_resolution_m: finiteNumberOr(c.grid_resolution_m, DEFAULT_SLAM_GRID_RESOLUTION_M),
    voxel_size_m: finiteNumberOr(c.voxel_size_m, DEFAULT_SLAM_VOXEL_SIZE_M),
    max_voxels: Math.max(
      SLAM_MAX_VOXELS_MIN,
      Math.trunc(finiteNumberOr(c.max_voxels, DEFAULT_SLAM_MAX_VOXELS)),
    ),
    min_obstacle_z_m: minObsZ,
    max_obstacle_z_m: rawMaxObsZ > minObsZ ? rawMaxObsZ : Math.max(minObsZ + 0.1, DEFAULT_SLAM_MAX_OBSTACLE_Z_M),
    min_range_m: minRange,
    max_range_m: rawMaxRange > minRange ? rawMaxRange : Math.max(minRange + 0.5, DEFAULT_SLAM_MAX_RANGE_M),
    decay_half_life_s: Math.max(0, finiteNumberOr(c.decay_half_life_s, DEFAULT_SLAM_DECAY_HALF_LIFE_S)),
    sample_stride_px: Math.max(
      SLAM_SAMPLE_STRIDE_MIN_PX,
      Math.trunc(finiteNumberOr(c.sample_stride_px, DEFAULT_SLAM_SAMPLE_STRIDE_PX)),
    ),
    fallback_depth_scale_m: finiteNumberOr(
      c.fallback_depth_scale_m,
      DEFAULT_SLAM_FALLBACK_DEPTH_SCALE_M,
    ),
    max_depth_edge_grad: clampToBounds(
      finiteNumberOr(c.max_depth_edge_grad, DEFAULT_SLAM_EDGE_GRAD),
      MIN_SLAM_EDGE_GRAD,
      MAX_SLAM_EDGE_GRAD,
    ),
    min_voxel_hits: Math.trunc(
      clampToBounds(
        finiteNumberOr(c.min_voxel_hits, DEFAULT_SLAM_VOXEL_HITS),
        MIN_SLAM_VOXEL_HITS,
        MAX_SLAM_VOXEL_HITS,
      ),
    ),
  };
}

const VALID_MATCH_TRIGGER_MODES = new Set<MatchRecordingTriggerMode>([
  'off',
  'fms_match',
  'fms_attached',
  'any_enabled',
]);

const VALID_MATCH_STATUSES = new Set<MatchStatus>(['recording', 'complete', 'recovered']);

export function normalizeFmsState(raw: unknown): FmsState {
  if (!isPlainObject(raw)) return {...DEFAULT_FMS_STATE};
  return {
    connected: Boolean(raw.connected),
    control_word: Math.trunc(finiteNumberOr(raw.control_word, 0)),
    enabled: Boolean(raw.enabled),
    autonomous: Boolean(raw.autonomous),
    test_mode: Boolean(raw.test_mode),
    e_stopped: Boolean(raw.e_stopped),
    fms_attached: Boolean(raw.fms_attached),
    ds_attached: Boolean(raw.ds_attached),
    event_name: typeof raw.event_name === 'string' ? raw.event_name : '',
    match_type: Math.max(0, Math.trunc(finiteNumberOr(raw.match_type, 0))),
    match_type_label:
      typeof raw.match_type_label === 'string' ? raw.match_type_label : 'None',
    match_number: Math.max(0, Math.trunc(finiteNumberOr(raw.match_number, 0))),
    replay_number: Math.max(0, Math.trunc(finiteNumberOr(raw.replay_number, 0))),
    is_red_alliance: Boolean(raw.is_red_alliance),
    match_label: typeof raw.match_label === 'string' ? raw.match_label : '',
  };
}

export function normalizeMatchRecordingConfig(raw: unknown): MatchRecordingConfig {
  if (!isPlainObject(raw)) return {...DEFAULT_MATCH_RECORDING_CONFIG};
  const rawMode = typeof raw.trigger_mode === 'string' ? raw.trigger_mode : '';
  const triggerMode: MatchRecordingTriggerMode = VALID_MATCH_TRIGGER_MODES.has(
    rawMode as MatchRecordingTriggerMode,
  )
    ? (rawMode as MatchRecordingTriggerMode)
    : DEFAULT_MATCH_RECORDING_CONFIG.trigger_mode;
  return {
    trigger_mode: triggerMode,
    target_fps: clampToBounds(
      finiteNumberOr(raw.target_fps, MATCH_REC_DEFAULT_TARGET_FPS),
      MATCH_REC_MIN_TARGET_FPS,
      MATCH_REC_MAX_TARGET_FPS,
    ),
    bitrate_kbps: Math.round(
      clampToBounds(
        finiteNumberOr(raw.bitrate_kbps, MATCH_REC_DEFAULT_BITRATE_KBPS),
        MATCH_REC_MIN_BITRATE_KBPS,
        MATCH_REC_MAX_BITRATE_KBPS,
      ),
    ),
    max_dimension_px: Math.round(
      clampToBounds(
        finiteNumberOr(raw.max_dimension_px, MATCH_REC_DEFAULT_DIMENSION_PX),
        MATCH_REC_MIN_DIMENSION_PX,
        MATCH_REC_MAX_DIMENSION_PX,
      ),
    ),
    stop_grace_s: clampToBounds(
      finiteNumberOr(raw.stop_grace_s, MATCH_REC_DEFAULT_STOP_GRACE_S),
      MATCH_REC_MIN_STOP_GRACE_S,
      MATCH_REC_MAX_STOP_GRACE_S,
    ),
    max_duration_s: clampToBounds(
      finiteNumberOr(raw.max_duration_s, MATCH_REC_DEFAULT_MAX_DURATION_S),
      MATCH_REC_MIN_MAX_DURATION_S,
      MATCH_REC_MAX_MAX_DURATION_S,
    ),
    fragment_interval_s: clampToBounds(
      finiteNumberOr(raw.fragment_interval_s, MATCH_REC_DEFAULT_FRAGMENT_INTERVAL_S),
      MATCH_REC_MIN_FRAGMENT_INTERVAL_S,
      MATCH_REC_MAX_FRAGMENT_INTERVAL_S,
    ),
    max_disk_bytes: Math.round(
      clampToBounds(
        finiteNumberOr(raw.max_disk_bytes, MATCH_REC_DEFAULT_DISK_BYTES),
        MATCH_REC_MIN_DISK_BYTES,
        MATCH_REC_MAX_DISK_BYTES,
      ),
    ),
    record_telemetry:
      typeof raw.record_telemetry === 'boolean'
        ? raw.record_telemetry
        : DEFAULT_MATCH_RECORDING_CONFIG.record_telemetry,
  };
}

export function normalizeMatchRecordingStatus(raw: unknown): MatchRecordingStatus {
  if (!isPlainObject(raw)) {
    return {
      ...DEFAULT_MATCH_RECORDING_STATUS,
      config: {...DEFAULT_MATCH_RECORDING_CONFIG},
    };
  }
  return {
    config: normalizeMatchRecordingConfig(raw.config),
    active: Boolean(raw.active),
    active_match_id: typeof raw.active_match_id === 'string' ? raw.active_match_id : '',
    active_match_label:
      typeof raw.active_match_label === 'string' ? raw.active_match_label : '',
    trigger_reason: typeof raw.trigger_reason === 'string' ? raw.trigger_reason : '',
    elapsed_s: Math.max(0, finiteNumberOr(raw.elapsed_s, 0)),
    grace_remaining_s: Math.max(0, finiteNumberOr(raw.grace_remaining_s, 0)),
    frames_written: Math.max(0, Math.trunc(finiteNumberOr(raw.frames_written, 0))),
    frames_dropped: Math.max(0, Math.trunc(finiteNumberOr(raw.frames_dropped, 0))),
    bytes_written: Math.max(0, Math.trunc(finiteNumberOr(raw.bytes_written, 0))),
    disk_used_bytes: Math.max(0, Math.trunc(finiteNumberOr(raw.disk_used_bytes, 0))),
    match_count: Math.max(0, Math.trunc(finiteNumberOr(raw.match_count, 0))),
    encoder_backend:
      typeof raw.encoder_backend === 'string' ? raw.encoder_backend : 'h264_fmp4',
    supported: typeof raw.supported === 'boolean' ? raw.supported : true,
    last_error: typeof raw.last_error === 'string' ? raw.last_error : '',
  };
}

export function normalizeMatchTrackManifest(
  raw: unknown,
  matchId = '',
): MatchTrackManifest | null {
  if (!isPlainObject(raw)) return null;
  const filename = typeof raw.filename === 'string' ? raw.filename.trim() : '';
  const cameraKey = typeof raw.camera_key === 'string' ? raw.camera_key.trim() : '';
  if (!filename && !cameraKey) return null;
  const videoUrl =
    typeof raw.video_url === 'string' && raw.video_url.trim()
      ? raw.video_url.trim()
      : matchId && filename
        ? `/api/matches/${encodeURIComponent(matchId)}/video/${encodeURIComponent(filename)}`
        : '';
  return {
    camera_key: cameraKey || filename,
    camera_name:
      typeof raw.camera_name === 'string' && raw.camera_name.trim()
        ? raw.camera_name.trim()
        : cameraKey || filename,
    filename,
    video_url: videoUrl,
    width: Math.max(0, Math.trunc(finiteNumberOr(raw.width, 0))),
    height: Math.max(0, Math.trunc(finiteNumberOr(raw.height, 0))),
    fps: Math.max(0, finiteNumberOr(raw.fps, MATCH_REC_DEFAULT_TARGET_FPS)),
    frames_written: Math.max(0, Math.trunc(finiteNumberOr(raw.frames_written, 0))),
    frames_dropped: Math.max(0, Math.trunc(finiteNumberOr(raw.frames_dropped, 0))),
    bytes_written: Math.max(0, Math.trunc(finiteNumberOr(raw.bytes_written, 0))),
    codec: typeof raw.codec === 'string' ? raw.codec : '',
    mime_type: typeof raw.mime_type === 'string' ? raw.mime_type : 'video/mp4',
    playable_in_browser: Boolean(raw.playable_in_browser),
  };
}

export function normalizeMatchManifest(raw: unknown): MatchManifest | null {
  if (!isPlainObject(raw)) return null;
  const matchId = typeof raw.match_id === 'string' ? raw.match_id.trim() : '';
  if (!matchId) return null;
  const rawStatus = typeof raw.status === 'string' ? raw.status : '';
  const status: MatchStatus = VALID_MATCH_STATUSES.has(rawStatus as MatchStatus)
    ? (rawStatus as MatchStatus)
    : 'complete';
  const rawEvents = isPlainObject(raw.event_counts) ? raw.event_counts : {};
  const tracks: MatchTrackManifest[] = Array.isArray(raw.tracks)
    ? raw.tracks
        .map((t) => normalizeMatchTrackManifest(t, matchId))
        .filter((t): t is MatchTrackManifest => t !== null)
    : [];
  return {
    match_id: matchId,
    label:
      typeof raw.label === 'string' && raw.label.trim() ? raw.label.trim() : matchId,
    status,
    trigger_reason: typeof raw.trigger_reason === 'string' ? raw.trigger_reason : '',
    started_utc: typeof raw.started_utc === 'string' ? raw.started_utc : '',
    ended_utc: typeof raw.ended_utc === 'string' ? raw.ended_utc : '',
    duration_s: Math.max(0, finiteNumberOr(raw.duration_s, 0)),
    total_bytes: Math.max(0, Math.trunc(finiteNumberOr(raw.total_bytes, 0))),
    target_fps: Math.max(0, finiteNumberOr(raw.target_fps, MATCH_REC_DEFAULT_TARGET_FPS)),
    bitrate_kbps: Math.max(
      0,
      Math.trunc(finiteNumberOr(raw.bitrate_kbps, MATCH_REC_DEFAULT_BITRATE_KBPS)),
    ),
    fragment_interval_s: Math.max(
      0,
      finiteNumberOr(raw.fragment_interval_s, MATCH_REC_DEFAULT_FRAGMENT_INTERVAL_S),
    ),
    fms: normalizeFmsState(raw.fms),
    has_telemetry: Boolean(raw.has_telemetry),
    telemetry_samples: Math.max(0, Math.trunc(finiteNumberOr(raw.telemetry_samples, 0))),
    has_overlays: Boolean(raw.has_overlays),
    overlay_frames: Math.max(0, Math.trunc(finiteNumberOr(raw.overlay_frames, 0))),
    event_counts: {
      high_ambiguity: Math.max(
        0,
        Math.trunc(finiteNumberOr(rawEvents.high_ambiguity, 0)),
      ),
      single_tag_rejected: Math.max(
        0,
        Math.trunc(finiteNumberOr(rawEvents.single_tag_rejected, 0)),
      ),
      disagreement: Math.max(0, Math.trunc(finiteNumberOr(rawEvents.disagreement, 0))),
      pose_lost: Math.max(0, Math.trunc(finiteNumberOr(rawEvents.pose_lost, 0))),
      camera_quarantined: Math.max(
        0,
        Math.trunc(finiteNumberOr(rawEvents.camera_quarantined, 0)),
      ),
    },
    tracks,
  };
}

export function normalizeMatchListResponse(raw: unknown): MatchListResponse {
  if (!isPlainObject(raw)) {
    return {
      matches: [],
      disk_used_bytes: 0,
      max_disk_bytes: MATCH_REC_DEFAULT_DISK_BYTES,
      active_match_id: '',
    };
  }
  const matches = Array.isArray(raw.matches)
    ? raw.matches
        .map(normalizeMatchManifest)
        .filter((m): m is MatchManifest => m !== null)
    : [];
  return {
    matches,
    disk_used_bytes: Math.max(0, Math.trunc(finiteNumberOr(raw.disk_used_bytes, 0))),
    max_disk_bytes: Math.max(
      MATCH_REC_MIN_DISK_BYTES,
      Math.trunc(finiteNumberOr(raw.max_disk_bytes, MATCH_REC_DEFAULT_DISK_BYTES)),
    ),
    active_match_id: typeof raw.active_match_id === 'string' ? raw.active_match_id : '',
  };
}

export function normalizeMatchTelemetryResponse(
  raw: unknown,
  fallbackMatchId = '',
): MatchTelemetryResponse {
  if (!isPlainObject(raw)) {
    return {match_id: fallbackMatchId, samples: []};
  }
  const matchId =
    typeof raw.match_id === 'string' && raw.match_id.trim()
      ? raw.match_id.trim()
      : fallbackMatchId;
  const rawSamples = Array.isArray(raw.samples) ? raw.samples : [];
  const samples: MatchTelemetrySample[] = [];
  for (const item of rawSamples) {
    if (!isPlainObject(item)) continue;
    const tS = finiteNumberOr(item.t_s, Number.NaN);
    if (!Number.isFinite(tS) || tS < 0) continue;
    const rawFms = isPlainObject(item.fms) ? item.fms : {};
    const rawFusion = isPlainObject(item.fusion) ? item.fusion : {};
    const rawCams = Array.isArray(item.cameras) ? item.cameras : [];
    const cameras: MatchTelemetryCameraSample[] = [];
    for (const c of rawCams) {
      if (!isPlainObject(c)) continue;
      const key = typeof c.key === 'string' ? c.key : '';
      const name = typeof c.name === 'string' ? c.name : key;
      const rawTrust = typeof c.pose_trust === 'string' ? c.pose_trust : '';
      const poseTrust: PoseTrust = VALID_POSE_TRUST.has(rawTrust as PoseTrust)
        ? (rawTrust as PoseTrust)
        : 'invalid';
      cameras.push({
        key: key || name,
        name: name || key || 'camera',
        valid: Boolean(c.valid),
        pose_trust: poseTrust,
        tag_count: Math.max(0, Math.trunc(finiteNumberOr(c.tag_count, 0))),
        tag_ids: Array.isArray(c.tag_ids)
          ? c.tag_ids
              .filter((id): id is number => typeof id === 'number' && Number.isFinite(id))
              .map((id) => Math.trunc(id))
          : [],
        ambiguity: Math.max(0, finiteNumberOr(c.ambiguity, 0)),
        reproj_error_px: Math.max(0, finiteNumberOr(c.reproj_error_px, 0)),
        fps: Math.max(0, finiteNumberOr(c.fps, 0)),
        high_ambiguity_warning: Boolean(c.high_ambiguity_warning),
      });
    }
    const events = Array.isArray(item.events)
      ? item.events.filter((ev): ev is string => typeof ev === 'string' && ev.length > 0)
      : [];
    samples.push({
      t_s: tS,
      fms: {
        enabled: Boolean(rawFms.enabled),
        autonomous: Boolean(rawFms.autonomous),
        fms_attached: Boolean(rawFms.fms_attached),
        e_stopped: Boolean(rawFms.e_stopped),
      },
      fusion: {
        valid: Boolean(rawFusion.valid),
        x_m: finiteNumberOr(rawFusion.x_m, 0),
        y_m: finiteNumberOr(rawFusion.y_m, 0),
        yaw_deg: finiteNumberOr(rawFusion.yaw_deg, 0),
        tag_count: Math.max(0, Math.trunc(finiteNumberOr(rawFusion.tag_count, 0))),
        max_disagreement_m: Math.max(0, finiteNumberOr(rawFusion.max_disagreement_m, 0)),
        disagreement_alert: Boolean(rawFusion.disagreement_alert),
        contributing_cameras: Array.isArray(rawFusion.contributing_cameras)
          ? rawFusion.contributing_cameras.filter(
              (c): c is string => typeof c === 'string' && c.length > 0,
            )
          : [],
      },
      cameras,
      events,
    });
  }
  samples.sort((a, b) => a.t_s - b.t_s);
  return {match_id: matchId, samples};
}

export function normalizeMatchOverlaysResponse(
  raw: unknown,
  fallbackMatchId = '',
): MatchOverlaysResponse {
  if (!isPlainObject(raw)) {
    return {match_id: fallbackMatchId, cameras: {}};
  }
  const matchId =
    typeof raw.match_id === 'string' && raw.match_id.trim()
      ? raw.match_id.trim()
      : fallbackMatchId;
  const cameras: Record<string, MatchOverlayFrame[]> = {};
  if (!isPlainObject(raw.cameras)) {
    return {match_id: matchId, cameras};
  }
  for (const [camKey, rawFrames] of Object.entries(raw.cameras)) {
    if (!camKey || !Array.isArray(rawFrames)) continue;
    const frames: MatchOverlayFrame[] = [];
    for (const item of rawFrames) {
      if (!isPlainObject(item)) continue;
      const tS = finiteNumberOr(item.t_s, Number.NaN);
      if (!Number.isFinite(tS) || tS < 0) continue;
      const width = Math.max(0, Math.trunc(finiteNumberOr(item.width, 0)));
      const height = Math.max(0, Math.trunc(finiteNumberOr(item.height, 0)));
      const tags: MatchOverlayTag[] = [];
      if (Array.isArray(item.tags)) {
        for (const t of item.tags) {
          if (!isPlainObject(t)) continue;
          const id = Math.trunc(finiteNumberOr(t.id, Number.NaN));
          if (!Number.isFinite(id)) continue;
          const corners: [number, number][] = [];
          if (Array.isArray(t.corners)) {
            for (const pt of t.corners) {
              if (
                Array.isArray(pt) &&
                pt.length >= 2 &&
                typeof pt[0] === 'number' &&
                typeof pt[1] === 'number' &&
                Number.isFinite(pt[0]) &&
                Number.isFinite(pt[1])
              ) {
                corners.push([pt[0], pt[1]]);
              }
            }
          }
          let center: [number, number] = [0, 0];
          if (
            Array.isArray(t.center) &&
            t.center.length >= 2 &&
            typeof t.center[0] === 'number' &&
            typeof t.center[1] === 'number' &&
            Number.isFinite(t.center[0]) &&
            Number.isFinite(t.center[1])
          ) {
            center = [t.center[0], t.center[1]];
          } else if (corners.length > 0) {
            let sx = 0;
            let sy = 0;
            for (const [cx, cy] of corners) {
              sx += cx;
              sy += cy;
            }
            center = [sx / corners.length, sy / corners.length];
          }
          tags.push({
            id,
            corners,
            center,
            valid: Boolean(t.valid),
            rejected_reason:
              typeof t.rejected_reason === 'string' ? t.rejected_reason : '',
            decision_margin: finiteNumberOr(t.decision_margin, 0),
            distance_m: finiteNumberOr(t.distance_m, 0),
            reproj_error_px: finiteNumberOr(t.reproj_error_px, 0),
          });
        }
      }
      const objects: MatchOverlayObject[] = [];
      if (Array.isArray(item.objects)) {
        for (const o of item.objects) {
          if (!isPlainObject(o)) continue;
          const xMin = finiteNumberOr(o.x_min, Number.NaN);
          const yMin = finiteNumberOr(o.y_min, Number.NaN);
          const xMax = finiteNumberOr(o.x_max, Number.NaN);
          const yMax = finiteNumberOr(o.y_max, Number.NaN);
          if (
            !Number.isFinite(xMin) ||
            !Number.isFinite(yMin) ||
            !Number.isFinite(xMax) ||
            !Number.isFinite(yMax)
          ) {
            continue;
          }
          objects.push({
            label: typeof o.label === 'string' ? o.label : 'object',
            class_id: Math.trunc(finiteNumberOr(o.class_id, 0)),
            confidence: Math.max(0, Math.min(1, finiteNumberOr(o.confidence, 0))),
            x_min: xMin,
            y_min: yMin,
            x_max: xMax,
            y_max: yMax,
          });
        }
      }
      frames.push({
        t_s: tS,
        width,
        height,
        pose_trust:
          typeof item.pose_trust === 'string' && item.pose_trust
            ? item.pose_trust
            : 'invalid',
        high_ambiguity_warning: Boolean(item.high_ambiguity_warning),
        tags,
        objects,
      });
    }
    frames.sort((a, b) => a.t_s - b.t_s);
    cameras[camKey] = frames;
  }
  return {match_id: matchId, cameras};
}

export function normalizeSlamSummary(raw: unknown): SlamSummary | undefined {
  if (!isPlainObject(raw)) return undefined;
  const enabledDepthCameras = Array.isArray(raw.enabled_depth_cameras)
    ? raw.enabled_depth_cameras.filter((k): k is string => typeof k === 'string' && k.length > 0)
    : [];
  const hasDepthPipeline =
    typeof raw.has_depth_pipeline === 'boolean'
      ? raw.has_depth_pipeline
      : enabledDepthCameras.length > 0;
  return {
    active: Boolean(raw.active),
    has_depth_pipeline: hasDepthPipeline,
    enabled_depth_cameras: enabledDepthCameras,
    frame_mode: normalizeSlamFrameMode(raw.frame_mode),
    scale_method: normalizeSlamScaleMethod(raw.scale_method),
    scale_confidence: Math.max(0, Math.min(1, finiteNumberOr(raw.scale_confidence, 0))),
    scale_factor: finiteNumberOr(raw.scale_factor, 1),
    scale_shift: finiteNumberOr(raw.scale_shift, 0),
    integrated_frames: Math.max(0, Math.trunc(finiteNumberOr(raw.integrated_frames, 0))),
    voxel_count: Math.max(0, Math.trunc(finiteNumberOr(raw.voxel_count, 0))),
    occupied_cells: Math.max(0, Math.trunc(finiteNumberOr(raw.occupied_cells, 0))),
    version: Math.max(0, Math.trunc(finiteNumberOr(raw.version, 0))),
    last_update_ns: Math.max(0, finiteNumberOr(raw.last_update_ns, 0)),
    config: normalizeSlamMapConfig(raw.config),
  };
}

/**
 * Returns true strictly when at least one enabled, non-offline camera runs an
 * enabled `ml_depth` pipeline stage (respecting authoritative `snapshot.slam.has_depth_pipeline`
 * when present, falling back to inspecting `cameras[].pipeline_stages` otherwise).
 */
export function hasActiveSlamPipeline(
  snapshot: Pick<AppSnapshot, 'slam' | 'cameras'> | null | undefined,
): boolean {
  if (!snapshot) return false;
  if (typeof snapshot.slam?.has_depth_pipeline === 'boolean') {
    return snapshot.slam.has_depth_pipeline;
  }
  const cameras = Array.isArray(snapshot.cameras) ? snapshot.cameras : [];
  return cameras.some(
    (cam) =>
      Boolean(cam.enabled) &&
      !cam.persisted_offline &&
      Array.isArray(cam.pipeline_stages) &&
      cam.pipeline_stages.some((stage) => Boolean(stage.enabled) && stage.kind === 'ml_depth'),
  );
}

function normalizeFrameResult(raw: unknown): {result: FrameResult; hasAge: boolean} {
  const r = (isPlainObject(raw) ? raw : {}) as Partial<FrameResult>;
  const tags: TagDetection[] = Array.isArray(r.tags)
    ? r.tags.filter(isPlainObject).map((t) => {
        const corners = Array.isArray(t.corners_px)
          ? t.corners_px.map((n) => Number(n ?? 0))
          : [];
        const center: [number, number] =
          Array.isArray(t.center_px) && t.center_px.length >= 2
            ? [Number(t.center_px[0] ?? 0), Number(t.center_px[1] ?? 0)]
            : [0, 0];
        return {
          ...(t as unknown as Partial<TagDetection>),
          tag_id: Number(t.tag_id ?? -1),
          family: String(t.family ?? 'tag36h11'),
          hamming: Number(t.hamming ?? 0),
          decision_margin: Number(t.decision_margin ?? 0),
          corners_px: corners,
          center_px: center,
          valid: Boolean(t.valid),
          reject_reason:
            typeof t.reject_reason === 'string' ? t.reject_reason : null,
          reprojection_error_px:
            typeof t.reprojection_error_px === 'number'
              ? t.reprojection_error_px
              : Number.NaN,
          ambiguity:
            typeof t.ambiguity === 'number' ? t.ambiguity : Number.NaN,
          range_m: typeof t.range_m === 'number' ? t.range_m : Number.NaN,
        };
      })
    : [];
  const objects: GenericDetection[] = Array.isArray(r.objects)
    ? r.objects
        .filter(isPlainObject)
        .filter((o) => Array.isArray(o.bbox_px) && o.bbox_px.length >= 4)
        .map((o) => {
          const bbox = o.bbox_px as unknown[];
          return {
            kind: Number(o.kind ?? 1),
            id: Number(o.id ?? -1),
            label: String(o.label ?? 'object'),
            confidence: Number(o.confidence ?? 0),
            bbox_px: [
              Number(bbox[0] ?? 0),
              Number(bbox[1] ?? 0),
              Number(bbox[2] ?? 0),
              Number(bbox[3] ?? 0),
            ],
            points_px: Array.isArray(o.points_px)
              ? o.points_px
                  .filter(
                    (pt): pt is [number, number] =>
                      Array.isArray(pt) &&
                      pt.length >= 2 &&
                      typeof pt[0] === 'number' &&
                      typeof pt[1] === 'number' &&
                      Number.isFinite(pt[0]) &&
                      Number.isFinite(pt[1]),
                  )
                  .map((pt) => [pt[0], pt[1]] as [number, number])
              : [],
            metrics: isPlainObject(o.metrics)
              ? (o.metrics as Record<string, number>)
              : {},
          };
        })
    : [];
  const unknownIds = Array.isArray(r.unknown_tag_ids)
    ? r.unknown_tag_ids.filter(
        (id): id is number => typeof id === 'number' && Number.isFinite(id),
      )
    : [];
  const validTagCount = tags.filter((t) => t.valid).length;
  const poseRaw = isPlainObject(r.pose) ? (r.pose as Partial<PoseEstimate>) : null;
  const pose: PoseEstimate = {
    valid: Boolean(poseRaw?.valid),
    timestamp_ns: Number(poseRaw?.timestamp_ns ?? 0),
    x_m: Number(poseRaw?.x_m ?? 0),
    y_m: Number(poseRaw?.y_m ?? 0),
    z_m: Number(poseRaw?.z_m ?? 0),
    yaw_rad: Number(poseRaw?.yaw_rad ?? 0),
    qw: Number(poseRaw?.qw ?? 1),
    qx: Number(poseRaw?.qx ?? 0),
    qy: Number(poseRaw?.qy ?? 0),
    qz: Number(poseRaw?.qz ?? 0),
    x_std_m: Number(poseRaw?.x_std_m ?? 0),
    y_std_m: Number(poseRaw?.y_std_m ?? 0),
    yaw_std_rad: Number(poseRaw?.yaw_std_rad ?? 0),
    reproj_rms_px: Number(poseRaw?.reproj_rms_px ?? 0),
    ambiguity_ratio: Number(poseRaw?.ambiguity_ratio ?? 0),
    tag_count: Number(poseRaw?.tag_count ?? 0),
    rejected_tag_count: Number(poseRaw?.rejected_tag_count ?? 0),
    used_imu_prior: Boolean(poseRaw?.used_imu_prior),
  };
  const calibrated =
    typeof r.calibrated_for_resolution === 'boolean'
      ? r.calibrated_for_resolution
      : false;
  const isSingle =
    typeof r.is_single_tag === 'boolean' ? r.is_single_tag : validTagCount === 1;
  let trust: PoseTrust =
    typeof r.pose_trust === 'string' && VALID_POSE_TRUST.has(r.pose_trust as PoseTrust)
      ? (r.pose_trust as PoseTrust)
      : 'invalid';
  if (!r.pose_trust) {
    if (!calibrated) {
      trust = 'uncalibrated';
    } else if (!pose.valid || validTagCount === 0) {
      trust = 'invalid';
    } else if (pose.ambiguity_ratio > HIGH_AMBIGUITY_RATIO_THRESHOLD) {
      trust = 'high_ambiguity';
    } else if (isSingle) {
      trust = 'single_tag_low_trust';
    } else {
      trust = 'multi_tag';
    }
  }
  const hasAge =
    typeof r.frame_age_ms === 'number' && Number.isFinite(r.frame_age_ms);
  const depth =
    'depth' in r ? normalizeDepthMapResult(r.depth) : undefined;
  const stageResults =
    'stage_results' in r ? normalizeStageResults(r.stage_results) : undefined;
  const result: FrameResult = {
    camera_id: Number(r.camera_id ?? 0),
    camera_name: String(r.camera_name ?? 'camera'),
    sequence: Number(r.sequence ?? 0),
    capture_ns: Number(r.capture_ns ?? 0),
    frame_age_ms: hasAge ? Number(r.frame_age_ms) : UNKNOWN_FRAME_AGE_MS,
    process_us: Number(r.process_us ?? 0),
    gpu_us: Number(r.gpu_us ?? 0),
    width: Number(r.width ?? 0),
    height: Number(r.height ?? 0),
    backend: String(r.backend ?? ''),
    tracked_with_esm: Boolean(r.tracked_with_esm),
    success: Boolean(r.success),
    error: String(r.error ?? ''),
    calibrated_for_resolution: calibrated,
    unknown_tag_ids: unknownIds,
    is_single_tag: isSingle,
    pose_trust: trust,
    ...(typeof r.high_ambiguity_warning === 'boolean'
      ? {high_ambiguity_warning: r.high_ambiguity_warning}
      : {}),
    tags,
    objects,
    pose,
    ...(depth !== undefined ? {depth} : {}),
    ...(stageResults !== undefined ? {stage_results: stageResults} : {}),
  };
  return {
    hasAge,
    result,
  };
}

export function normalizeCameraStatus(
  rawStatus: unknown,
  enabled: boolean,
  osFault: CameraOsFault,
  frameAgeMs: number,
): CameraStatus {
  const validStatus: CameraStatus =
    typeof rawStatus === 'string' &&
    VALID_CAMERA_STATUSES.has(rawStatus as CameraStatus)
      ? (rawStatus as CameraStatus)
      : 'unknown';
  if (!enabled) {
    return 'disabled';
  }
  if (osFault !== 'none') {
    if (osFault === 'unknown') {
      return validStatus === 'disconnected' ||
        validStatus === 'fault' ||
        validStatus === 'stale'
        ? validStatus
        : 'unknown';
    }
    return osFault === 'bus_dropped' && validStatus === 'disconnected'
      ? 'disconnected'
      : 'fault';
  }
  if (frameAgeMs > STALE_FRAME_THRESHOLD_MS) {
    return validStatus === 'disconnected' ? 'disconnected' : 'stale';
  }
  return validStatus;
}

export function normalizeCameraOsFault(rawOsFault: unknown): CameraOsFault {
  return typeof rawOsFault === 'string' &&
    VALID_CAMERA_OS_FAULTS.has(rawOsFault as CameraOsFault)
    ? (rawOsFault as CameraOsFault)
    : 'unknown';
}

export function normalizeDetectorSettings(raw: unknown): DetectorSettings {
  const d = (isPlainObject(raw) ? raw : {}) as Partial<DetectorSettings>;
  return {
    backend: typeof d.backend === 'string' && d.backend ? d.backend : 'auto',
    family: typeof d.family === 'string' && d.family ? d.family : 'tag36h11',
    quad_decimate: clampQuadDecimate(finiteNumberOr(d.quad_decimate, MIN_QUAD_DECIMATE)),
    quad_sigma: clampQuadSigmaPx(finiteNumberOr(d.quad_sigma, MIN_QUAD_SIGMA_PX)),
    cpu_threads: clampCpuThreads(finiteNumberOr(d.cpu_threads, DEFAULT_CPU_THREADS)),
    refine_edges: typeof d.refine_edges === 'boolean' ? d.refine_edges : true,
    refine_photometric_interior:
      typeof d.refine_photometric_interior === 'boolean'
        ? d.refine_photometric_interior
        : true,
    allow_contiguous_3bit: Boolean(d.allow_contiguous_3bit),
    max_hamming: clampMaxHamming(finiteNumberOr(d.max_hamming, DEFAULT_MAX_HAMMING)),
    min_decision_margin: clampDecisionMargin(
      finiteNumberOr(d.min_decision_margin, DEFAULT_MIN_DECISION_MARGIN),
    ),
    min_tag_px: clampMinTagPx(finiteNumberOr(d.min_tag_px, DEFAULT_MIN_TAG_PX)),
    gpu_pipeline_mode:
      typeof d.gpu_pipeline_mode === 'string' && d.gpu_pipeline_mode
        ? d.gpu_pipeline_mode
        : 'dense',
    gpu_roi_mode:
      typeof d.gpu_roi_mode === 'string' && d.gpu_roi_mode ? d.gpu_roi_mode : 'auto_tile',
    max_single_tag_ambiguity: clampMaxSingleTagAmbiguity(
      finiteNumberOr(d.max_single_tag_ambiguity, DEFAULT_MAX_SINGLE_TAG_AMBIGUITY),
    ),
    high_ambiguity_warning_threshold: clampHighAmbiguityWarn(
      finiteNumberOr(d.high_ambiguity_warning_threshold, DEFAULT_HIGH_AMBIGUITY_WARN),
    ),
    reject_single_tag_poses: Boolean(d.reject_single_tag_poses),
    single_tag_trust_scale: clampSingleTagTrustScale(
      finiteNumberOr(d.single_tag_trust_scale, DEFAULT_SINGLE_TAG_TRUST_SCALE),
    ),
    max_tag_range_m: clampMaxTagRangeM(
      finiteNumberOr(d.max_tag_range_m, DEFAULT_MAX_TAG_RANGE_M),
    ),
    max_reproj_error_px: clampMaxReprojErrorPx(
      finiteNumberOr(d.max_reproj_error_px, DEFAULT_MAX_REPROJ_ERROR_PX),
    ),
  };
}

/**
 * Normalizes a CameraState from /api/state or WS state snapshots using the
 * exact same fail-closed trust rules as decodeVis2Packet / ingestPacket.
 */
export function normalizeCameraState(cam: CameraState): CameraState {
  const enabled = Boolean(cam.enabled);
  const osFault = normalizeCameraOsFault(cam.os_fault);
  const frameAgeMs =
    typeof cam.frame_age_ms === 'number' && Number.isFinite(cam.frame_age_ms)
      ? cam.frame_age_ms
      : UNKNOWN_FRAME_AGE_MS;
  const status = normalizeCameraStatus(cam.status, enabled, osFault, frameAgeMs);
  const calibrated =
    typeof cam.calibrated_for_resolution === 'boolean'
      ? cam.calibrated_for_resolution
      : false;
  const latestResult =
    cam.latest_result !== null && cam.latest_result !== undefined
      ? normalizeFrameResult(cam.latest_result).result
      : null;
  const pipelineStages = normalizePipelineStages(cam.pipeline_stages);
  const poseCapable =
    typeof cam.pose_capable === 'boolean'
      ? cam.pose_capable
      : pipelineStages && pipelineStages.length > 0
        ? pipelineStages.some((s) => s.enabled && s.kind === 'apriltag')
        : undefined;
  const hardwareId =
    typeof cam.hardware_id === 'string' ? cam.hardware_id : undefined;
  const quarantined =
    typeof cam.quarantined === 'boolean' ? cam.quarantined : undefined;
  const quarantineReason =
    typeof cam.quarantine_reason === 'string' ? cam.quarantine_reason : undefined;
  const quarantineResidualM =
    typeof cam.quarantine_residual_m === 'number' &&
    Number.isFinite(cam.quarantine_residual_m)
      ? cam.quarantine_residual_m
      : undefined;
  const quarantineResidualDeg =
    typeof cam.quarantine_residual_deg === 'number' &&
    Number.isFinite(cam.quarantine_residual_deg)
      ? cam.quarantine_residual_deg
      : undefined;
  const rawLatCal = cam.latency_calibration;
  const latencyCalibration: LatencyCalibrationStatus | undefined = isPlainObject(rawLatCal)
    ? {
        active: Boolean(rawLatCal.active),
        sample_count: Math.max(
          0,
          Math.trunc(finiteNumberOr(rawLatCal.sample_count, 0)),
        ),
        gyro_sample_count: Math.max(
          0,
          Math.trunc(finiteNumberOr(rawLatCal.gyro_sample_count, 0)),
        ),
        elapsed_s: Math.max(0, finiteNumberOr(rawLatCal.elapsed_s, 0)),
      }
    : undefined;

  return {
    ...cam,
    ...(hardwareId !== undefined ? {hardware_id: hardwareId} : {}),
    ...(quarantined !== undefined ? {quarantined} : {}),
    ...(quarantineReason !== undefined ? {quarantine_reason: quarantineReason} : {}),
    ...(quarantineResidualM !== undefined
      ? {quarantine_residual_m: quarantineResidualM}
      : {}),
    ...(quarantineResidualDeg !== undefined
      ? {quarantine_residual_deg: quarantineResidualDeg}
      : {}),
    ...(latencyCalibration !== undefined
      ? {latency_calibration: latencyCalibration}
      : {}),
    enabled,
    os_fault: osFault,
    frame_age_ms: frameAgeMs,
    status,
    calibrated_for_resolution: calibrated,
    extrinsics: cam.extrinsics ?? null,
    detector: normalizeDetectorSettings(cam.detector),
    ...(pipelineStages !== undefined ? {pipeline_stages: pipelineStages} : {}),
    ...(poseCapable !== undefined ? {pose_capable: poseCapable} : {}),
    latest_result: latestResult,
  };
}

/**
 * Returns true when a saved camera entry has real robot configuration (valid extrinsics,
 * at least one lens calibration, or a saved raw_invalid_extrinsics record) as opposed to
 * an unconfigured bench camera. Matches core/persistence.cc IsCameraEntryConfigured().
 */
export function isCameraConfigured(
  cam: Pick<
    CameraState,
    'extrinsics' | 'extrinsics_valid' | 'calibrations' | 'raw_invalid_extrinsics'
  >,
): boolean {
  const hasValidExtrinsics =
    cam.extrinsics_valid === true ||
    (cam.extrinsics_valid !== false && cam.extrinsics !== null);
  const hasCalibrations = Object.keys(cam.calibrations ?? {}).length > 0;
  return hasValidExtrinsics || hasCalibrations || Boolean(cam.raw_invalid_extrinsics);
}

/**
 * Decodes a VIS2 binary WebSocket packet from the multi-camera C++ server.
 * Header layout (24 bytes, little-endian):
 *   0..3:   magic = 0x32534956 ("VIS2")
 *   4..7:   flags (bit 0 = is_thumb, bit 1 = is_jpeg)
 *   8..11:  width (stream pixel width)
 *   12..15: height (stream pixel height)
 *   16..19: json_len
 *   20..23: pixel_len (0, width*height Gray8 bytes, or compressed JPEG byte length)
 */
export function decodeVis2Packet(buf: ArrayBuffer): Vis2Packet | null {
  if (buf.byteLength < VIS2_HEADER_BYTES) return null;
  const view = new DataView(buf);
  const magic = view.getUint32(VIS2_OFFSET_MAGIC, true);
  if (magic !== VIS2_MAGIC) return null;

  const flags = view.getUint32(VIS2_OFFSET_FLAGS, true);
  const width = view.getUint32(VIS2_OFFSET_WIDTH, true);
  const height = view.getUint32(VIS2_OFFSET_HEIGHT, true);
  const jsonLen = view.getUint32(VIS2_OFFSET_JSON_LEN, true);
  const pixelLen = view.getUint32(VIS2_OFFSET_PIXEL_LEN, true);

  if (width > MAX_IMAGE_DIMENSION_PX || height > MAX_IMAGE_DIMENSION_PX) {
    return null;
  }
  if (VIS2_HEADER_BYTES + jsonLen + pixelLen > buf.byteLength) {
    return null;
  }

  let rawMeta: unknown;
  try {
    const jsonBytes = new Uint8Array(buf, VIS2_HEADER_BYTES, jsonLen);
    rawMeta = JSON.parse(utf8Decoder.decode(jsonBytes));
  } catch {
    return null;
  }

  if (!isPlainObject(rawMeta)) {
    return null;
  }
  const parsed = rawMeta as Partial<Vis2PacketMeta>;

  const isThumb = ((flags & VIS2_FLAG_THUMB) !== 0) || Boolean(parsed.is_thumb);
  const isJpeg = ((flags & VIS2_FLAG_JPEG) !== 0) || Boolean(parsed.is_jpeg);
  const {result, hasAge: hasResultAge} = normalizeFrameResult(parsed.result);
  const finiteOr = (val: unknown, fallback: number): number => {
    const n = Number(val);
    return Number.isFinite(n) ? n : fallback;
  };
  const sourceWidth = finiteOr(parsed.source_width || result.width || width, width);
  const sourceHeight = finiteOr(parsed.source_height || result.height || height, height);
  const pixels =
    pixelLen > 0
      ? new Uint8Array(buf, VIS2_HEADER_BYTES + jsonLen, pixelLen)
      : new Uint8Array(0);

  const hasMetaAge =
    typeof parsed.frame_age_ms === 'number' && Number.isFinite(parsed.frame_age_ms);
  const frameAgeMs = hasMetaAge
    ? Number(parsed.frame_age_ms)
    : hasResultAge
      ? result.frame_age_ms
      : UNKNOWN_FRAME_AGE_MS;

  const osFault = normalizeCameraOsFault(parsed.os_fault);
  const status = normalizeCameraStatus(parsed.status, true, osFault, frameAgeMs);

  const calibratedForRes =
    typeof parsed.calibrated_for_resolution === 'boolean'
      ? parsed.calibrated_for_resolution
      : result.calibrated_for_resolution;

  const rawTotalBw =
    parsed.total_bandwidth_kbps !== undefined
      ? Number(parsed.total_bandwidth_kbps)
      : undefined;

  const meta: Vis2PacketMeta = {
    stable_key: String(parsed.stable_key ?? result.camera_name ?? 'camera-0'),
    camera_name: String(parsed.camera_name ?? result.camera_name ?? 'camera'),
    is_thumb: isThumb,
    is_jpeg: isJpeg,
    source_width: sourceWidth,
    source_height: sourceHeight,
    stream_width: finiteOr(parsed.stream_width ?? width, width),
    stream_height: finiteOr(parsed.stream_height ?? height, height),
    frame_age_ms: frameAgeMs,
    actual_fps: finiteOr(parsed.actual_fps ?? 0, 0),
    latency_ms: finiteOr(parsed.latency_ms ?? result.process_us / US_PER_MS, 0),
    estimated_bitrate_kbps: finiteOr(parsed.estimated_bitrate_kbps ?? 0, 0),
    total_bandwidth_kbps:
      rawTotalBw !== undefined && Number.isFinite(rawTotalBw)
        ? rawTotalBw
        : undefined,
    status,
    os_fault: osFault,
    identify_active: Boolean(parsed.identify_active),
    calibrated_for_resolution: calibratedForRes,
    result,
    fusion: isFusionState(parsed.fusion) ? parsed.fusion : undefined,
    truth: isPose2d(parsed.truth) ? parsed.truth : undefined,
  };

  return {
    version: 2,
    flags,
    isThumb,
    isJpeg,
    width,
    height,
    sourceWidth,
    sourceHeight,
    pixels,
    meta,
  };
}
