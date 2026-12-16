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

// Network ports, FRC team IPv4 limits & radio bandwidth defaults (FRC team-use ports 5800-5810; ~4 Mbps FMS radio cap).
export const DEFAULT_HTTP_PORT = 5805;
export const DEFAULT_NT4_PORT = 5810;
export const MIN_TCP_PORT = 1;
export const MAX_TCP_PORT = 65535;
export const MAX_FRC_TEAM_NUMBER = 25599; // 10.TE.AM.2 IPv4 octet limit (TE <= 255, AM <= 99)
export const DEFAULT_SIM_ROBOT_POSE_TOPIC = '/vision/sim/robot_pose';
export const DEFAULT_BANDWIDTH_CAP_KBPS = 4000;
export const BANDWIDTH_WARN_RATIO = 0.65; // Warn above 65% of radio bandwidth budget
export const BANDWIDTH_FAULT_RATIO = 0.9; // Fault above 90% of radio bandwidth budget

// Multi-camera pose disagreement limits (matches server/vision_server.cc kMin/kMaxRuntimeDisagreementThreshold*).
export const MIN_DISAGREEMENT_THRESHOLD_M = 0.02;
export const MAX_DISAGREEMENT_THRESHOLD_M = 5.0;
export const MIN_DISAGREEMENT_THRESHOLD_DEG = 0.5;
export const MAX_DISAGREEMENT_THRESHOLD_DEG = 90.0;

// Timing & staleness thresholds (matches core/time.hpp kStaleFrameThresholdMs & core/frame.hpp kMaxLatencyOffsetMs).
export const STALE_FRAME_THRESHOLD_MS = 500; // Max frame age before health, fusion, and UI flag stale
export const THUMB_STALE_THRESHOLD_MS = 2000; // Max browser WS receive gap for throttled is_thumb previews before flagging frozen
export const UNKNOWN_FRAME_AGE_MS = 1000; // Fail-closed fallback age (> STALE_FRAME_THRESHOLD_MS) when omitted
export const MIN_LATENCY_OFFSET_MS = -500; // Symmetric manual latency calibration lower bound (<= 0.5 s)
export const MAX_LATENCY_OFFSET_MS = 500; // Symmetric manual latency calibration upper bound (<= 0.5 s)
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
export const MIN_HAMMING_BITS = 0;
export const MAX_HAMMING_BITS = 3;
export const MIN_DECISION_MARGIN = 0;
export const MAX_DECISION_MARGIN = 200;
export const MIN_TAG_SIZE_PX = 6;
export const MAX_TAG_SIZE_PX = 200;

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
  | 'high_ambiguity'
  | 'uncalibrated'
  | 'invalid';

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
}

export interface CameraState {
  stable_key: string;
  camera_id: number;
  name: string;
  usb_port: string;
  device_id: string;
  enabled: boolean;
  persisted_offline?: boolean;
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
  per_camera_poses: PerCameraPose[];
  max_disagreement_m: number;
  max_disagreement_deg: number;
  disagreement_threshold_m: number;
  disagreement_threshold_deg: number;
  disagreement_alert: boolean;
  truth?: Pose2d;
}

function isPose2d(p: unknown): p is Pose2d {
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
  match_lock: boolean;
  match_lock_unlock_requires_token?: boolean;
  unsaved_changes: boolean;
  config_path: string;
  bandwidth_kbps: number;
  bandwidth_cap_kbps: number;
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
  'high_ambiguity',
  'uncalibrated',
  'invalid',
]);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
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
              ? (o.points_px as [number, number][])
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

  return {
    ...cam,
    enabled,
    os_fault: osFault,
    frame_age_ms: frameAgeMs,
    status,
    calibrated_for_resolution: calibrated,
    extrinsics: cam.extrinsics ?? null,
    latest_result: latestResult,
  };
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
  const sourceWidth = Number(parsed.source_width || result.width || width);
  const sourceHeight = Number(parsed.source_height || result.height || height);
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

  const meta: Vis2PacketMeta = {
    stable_key: String(parsed.stable_key ?? result.camera_name ?? 'camera-0'),
    camera_name: String(parsed.camera_name ?? result.camera_name ?? 'camera'),
    is_thumb: isThumb,
    is_jpeg: isJpeg,
    source_width: sourceWidth,
    source_height: sourceHeight,
    stream_width: Number(parsed.stream_width ?? width),
    stream_height: Number(parsed.stream_height ?? height),
    frame_age_ms: frameAgeMs,
    actual_fps: Number(parsed.actual_fps ?? 0),
    latency_ms: Number(parsed.latency_ms ?? result.process_us / US_PER_MS),
    estimated_bitrate_kbps: Number(parsed.estimated_bitrate_kbps ?? 0),
    total_bandwidth_kbps:
      parsed.total_bandwidth_kbps !== undefined
        ? Number(parsed.total_bandwidth_kbps)
        : undefined,
    status,
    os_fault: osFault,
    identify_active: Boolean(parsed.identify_active),
    calibrated_for_resolution: calibratedForRes,
    result,
    fusion:
      isPlainObject(parsed.fusion) && isPlainObject(parsed.fusion.pose_2d)
        ? (parsed.fusion as FusionState)
        : undefined,
    truth:
      isPlainObject(parsed.truth) && typeof parsed.truth.x_m === 'number'
        ? (parsed.truth as Pose2d)
        : undefined,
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
