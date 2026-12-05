// Shared types, VIS2 binary packet decoder (Gray8 + JPEG), and visual style constants
// for the FRC Mac mini Multi-Camera AprilTag Vision Dashboard.

export const VIS1_MAGIC = 0x31534956; // "VIS1" little-endian
export const VIS2_MAGIC = 0x32534956; // "VIS2" little-endian
export const VIS2_HEADER_BYTES = 24;
export const VIS2_FLAG_THUMB = 1 << 0; // 0x01
export const VIS2_FLAG_JPEG = 1 << 1; // 0x02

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
  | 'disabled';

export type CameraOsFault =
  | 'none'
  | 'permission_denied'
  | 'device_in_use'
  | 'bus_dropped'
  | 'open_failed';

export type PoseTrust =
  | 'multi_tag'
  | 'single_tag_low_trust'
  | 'high_ambiguity'
  | 'uncalibrated'
  | 'invalid';

export type CalibrationQuality = 'Good' | 'Fair' | 'Poor';
export type DistortionModel = 'pinhole' | 'brown_conrady' | 'kannala_brandt';
export type CalibrationBoardType = 'aprilgrid' | 'single_tag';

export interface CalibrationBoardSpec {
  board_type: CalibrationBoardType;
  cols: number;
  rows: number;
  tag_size_m: number;
  tag_spacing_ratio: number;
  first_tag_id: number;
}

export interface CalibrationStartRequest {
  board_type?: CalibrationBoardType;
  cols?: number;
  rows?: number;
  tag_size_m?: number;
  tag_spacing_ratio?: number;
  first_tag_id?: number;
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

export type StreamViewMode = 'overview' | 'detail';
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
  quality_label: CalibrationQuality;
  timestamp_iso: string;
}

export interface CalibrationScaleBuckets {
  near: number;
  mid: number;
  far: number;
}

export interface CalibrationSessionState {
  active: boolean;
  resolution_key: string;
  samples_captured: number;
  min_samples: number;
  /** Row-major 3x3 grid counts (length 9: [r0c0, r0c1, r0c2, r1c0, ...]). */
  coverage_grid: number[];
  scale_buckets: CalibrationScaleBuckets;
  skew_diversity_ok: boolean;
  ready_to_solve: boolean;
  guidance: string;
  last_reproj_error_px: number | null;
  last_quality_label: CalibrationQuality | null;
  error: string | null;
  board_spec?: CalibrationBoardSpec;
  distortion_model?: DistortionModel;
  live_board_detected?: boolean;
  live_matched_tags?: number;
  live_matched_corners?: number;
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
  extrinsics: CameraExtrinsics;
  detector: DetectorSettings;
  stream: StreamSettings;
  latest_result: FrameResult | null;
}

export interface PerCameraPose {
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
  pose_2d: Pose2d;
  pose_3d: Pose3d;
  x_std_m: number;
  y_std_m: number;
  yaw_std_rad: number;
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

export interface ClockSyncState {
  shared_clock: boolean;
  clock_domain: string;
  spread_ms: number;
  warning: string | null;
}

export interface Nt4State {
  enabled: boolean;
  connected: boolean;
  clock_synced?: boolean;
  publish_detections_json?: boolean;
  resolved_address: string;
  server_host: string;
  server_port: number;
  team_number: number;
  table_prefix: string;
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
}

export interface FieldSpec {
  name: string;
  length_m: number;
  width_m: number;
  tags: FieldTagSpec[];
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
  gpu_available: boolean;
  demo_mode: boolean;
  match_lock: boolean;
  unsaved_changes: boolean;
  config_path: string;
  bandwidth_kbps: number;
  bandwidth_cap_kbps: number;
  active_fault_scenario: FaultScenarioId;
  active_fault_camera: string | null;
  system_health: SystemHealth;
  field: FieldSpec;
  nt4: Nt4State;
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
}

export interface FusionConfigPatch {
  disagreement_threshold_m?: number;
  disagreement_threshold_deg?: number;
}

export type FieldLayoutRequest =
  | { preset: '2026-rebuilt-welded' | 'demo-arena' }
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

// Legacy VIS1 support types
export interface CameraTelemetry {
  healthy: boolean;
  fps: number;
  latency_ms: number;
  frames_captured: number;
  frames_processed: number;
  frames_dropped: number;
  visible_tag_count: number;
}

export interface StreamPacket {
  width: number;
  height: number;
  pixels: Uint8Array;
  result: FrameResult;
  telemetry: CameraTelemetry;
  truth?: Pose2d;
  nt4_connected: boolean;
  nt4_frames: number;
  recording_count: number;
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

function normalizeFrameResult(raw: unknown): FrameResult {
  const r = (raw ?? {}) as Partial<FrameResult>;
  const tags = Array.isArray(r.tags) ? r.tags : [];
  const unknownIds = Array.isArray(r.unknown_tag_ids) ? r.unknown_tag_ids : [];
  const validTagCount = tags.filter((t) => t && t.valid).length;
  const pose = r.pose ?? {
    valid: false,
    timestamp_ns: 0,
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
    reproj_rms_px: 0,
    ambiguity_ratio: 0,
    tag_count: 0,
    rejected_tag_count: 0,
    used_imu_prior: false,
  };
  const calibrated = r.calibrated_for_resolution ?? true;
  const isSingle = r.is_single_tag ?? validTagCount === 1;
  let trust: PoseTrust = r.pose_trust ?? 'invalid';
  if (!r.pose_trust) {
    if (!calibrated) {
      trust = 'uncalibrated';
    } else if (!pose.valid || validTagCount === 0) {
      trust = 'invalid';
    } else if (pose.ambiguity_ratio > 0.2) {
      trust = 'high_ambiguity';
    } else if (isSingle) {
      trust = 'single_tag_low_trust';
    } else {
      trust = 'multi_tag';
    }
  }
  return {
    camera_id: Number(r.camera_id ?? 0),
    camera_name: String(r.camera_name ?? 'camera'),
    sequence: Number(r.sequence ?? 0),
    capture_ns: Number(r.capture_ns ?? 0),
    frame_age_ms: Number(r.frame_age_ms ?? 0),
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
    tags,
    objects: Array.isArray(r.objects) ? r.objects : [],
    pose,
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
  const magic = view.getUint32(0, true);
  if (magic !== VIS2_MAGIC) return null;

  const flags = view.getUint32(4, true);
  const width = view.getUint32(8, true);
  const height = view.getUint32(12, true);
  const jsonLen = view.getUint32(16, true);
  const pixelLen = view.getUint32(20, true);

  if (VIS2_HEADER_BYTES + jsonLen + pixelLen > buf.byteLength) {
    return null;
  }

  let parsed: Partial<Vis2PacketMeta>;
  try {
    const jsonBytes = new Uint8Array(buf, VIS2_HEADER_BYTES, jsonLen);
    parsed = JSON.parse(utf8Decoder.decode(jsonBytes)) as Partial<Vis2PacketMeta>;
  } catch {
    return null;
  }

  const isThumb = ((flags & VIS2_FLAG_THUMB) !== 0) || Boolean(parsed.is_thumb);
  const isJpeg = ((flags & VIS2_FLAG_JPEG) !== 0) || Boolean(parsed.is_jpeg);
  const result = normalizeFrameResult(parsed.result);
  const sourceWidth = Number(parsed.source_width || result.width || width);
  const sourceHeight = Number(parsed.source_height || result.height || height);
  const pixels =
    pixelLen > 0
      ? new Uint8Array(buf, VIS2_HEADER_BYTES + jsonLen, pixelLen)
      : new Uint8Array(0);

  const meta: Vis2PacketMeta = {
    stable_key: String(parsed.stable_key ?? result.camera_name ?? 'camera-0'),
    camera_name: String(parsed.camera_name ?? result.camera_name ?? 'camera'),
    is_thumb: isThumb,
    is_jpeg: isJpeg,
    source_width: sourceWidth,
    source_height: sourceHeight,
    stream_width: Number(parsed.stream_width ?? width),
    stream_height: Number(parsed.stream_height ?? height),
    frame_age_ms: Number(parsed.frame_age_ms ?? result.frame_age_ms ?? 0),
    actual_fps: Number(parsed.actual_fps ?? 0),
    latency_ms: Number(parsed.latency_ms ?? result.process_us / 1000),
    estimated_bitrate_kbps: Number(parsed.estimated_bitrate_kbps ?? 0),
    total_bandwidth_kbps:
      parsed.total_bandwidth_kbps !== undefined
        ? Number(parsed.total_bandwidth_kbps)
        : undefined,
    status: parsed.status ?? 'ok',
    os_fault: parsed.os_fault ?? 'none',
    identify_active: Boolean(parsed.identify_active),
    calibrated_for_resolution:
      parsed.calibrated_for_resolution ?? result.calibrated_for_resolution,
    result,
    fusion: parsed.fusion,
    truth: parsed.truth,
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

/** Legacy VIS1 binary WebSocket decoder (kept for backward compatibility). */
export function decodeVis1Packet(buf: ArrayBuffer): StreamPacket | null {
  if (buf.byteLength < 20) return null;
  const view = new DataView(buf);
  const magic = view.getUint32(0, true);
  if (magic !== VIS1_MAGIC) return null;
  const width = view.getUint32(8, true);
  const height = view.getUint32(12, true);
  const jsonLen = view.getUint32(16, true);
  if (buf.byteLength < 20 + jsonLen + width * height) return null;

  try {
    const jsonBytes = new Uint8Array(buf, 20, jsonLen);
    const meta = JSON.parse(utf8Decoder.decode(jsonBytes));
    const pixels = new Uint8Array(buf, 20 + jsonLen, width * height);
    return {
      width,
      height,
      pixels,
      result: normalizeFrameResult(meta.result),
      telemetry: meta.telemetry as CameraTelemetry,
      truth: meta.truth as Pose2d | undefined,
      nt4_connected: Boolean(meta.nt4_connected),
      nt4_frames: Number(meta.nt4_frames ?? 0),
      recording_count: Number(meta.recording_count ?? 0),
    };
  } catch {
    return null;
  }
}

/** Converts a legacy VIS1 packet into a VIS2 packet structure so the store only has one path. */
export function decodeVisPacket(buf: ArrayBuffer): Vis2Packet | null {
  const v2 = decodeVis2Packet(buf);
  if (v2) return v2;
  const v1 = decodeVis1Packet(buf);
  if (!v1) return null;
  return {
    version: 2,
    flags: 0,
    isThumb: false,
    isJpeg: false,
    width: v1.width,
    height: v1.height,
    sourceWidth: v1.result.width || v1.width,
    sourceHeight: v1.result.height || v1.height,
    pixels: v1.pixels,
    meta: {
      stable_key: v1.result.camera_name || `camera-${v1.result.camera_id}`,
      camera_name: v1.result.camera_name || 'camera',
      is_thumb: false,
      is_jpeg: false,
      source_width: v1.result.width || v1.width,
      source_height: v1.result.height || v1.height,
      stream_width: v1.width,
      stream_height: v1.height,
      frame_age_ms: 0,
      actual_fps: v1.telemetry?.fps ?? 0,
      latency_ms: v1.telemetry?.latency_ms ?? 0,
      estimated_bitrate_kbps: 0,
      status: v1.telemetry?.healthy ? 'ok' : 'degraded',
      os_fault: 'none',
      identify_active: false,
      calibrated_for_resolution: v1.result.calibrated_for_resolution,
      result: v1.result,
      truth: v1.truth,
    },
  };
}
