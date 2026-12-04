export interface TagDetection {
  tag_id: number;
  family: string;
  hamming: number;
  decision_margin: number;
  corners_px: number[];  // [x0, y0, x1, y1, x2, y2, x3, y3]
  center_px: [number, number];
  valid: boolean;
  reject_reason: string | null;
  reprojection_error_px: number;
  ambiguity: number;
  range_m: number;
  t_cam_tag?: [number, number, number];
}

export interface GenericDetection {
  kind: number;
  id: number;
  label: string;
  confidence: number;
  bbox_px: [number, number, number, number];  // [x, y, w, h]
  points_px: [number, number][];
  metrics: Record<string, number>;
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
  process_us: number;
  gpu_us: number;
  width: number;
  height: number;
  backend: string;
  tracked_with_esm: boolean;
  success: boolean;
  error: string;
  tags: TagDetection[];
  objects: GenericDetection[];
  pose: PoseEstimate;
}

export interface CameraTelemetry {
  healthy: boolean;
  fps: number;
  latency_ms: number;
  frames_captured: number;
  frames_processed: number;
  frames_dropped: number;
  visible_tag_count: number;
}

export interface Pose2d {
  x_m: number;
  y_m: number;
  yaw_rad: number;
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

export interface Nt4Status {
  enabled: boolean;
  connected: boolean;
  server_host: string;
  server_port: number;
  team_number: number;
  table_prefix: string;
  server_offset_us: number;
  frames_published: number;
}

export interface StatusPayload {
  version: string;
  uptime_s: number;
  gpu_available: boolean;
  active_backend: string;
  demo_mode: boolean;
  demo_objects_enabled: boolean;
  auto_record: boolean;
  devices: {id: string; name: string}[];
  field: FieldSpec;
  detector: DetectorSettings;
  camera_model: {
    distortion_model: string;
    width: number;
    height: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
  nt4: Nt4Status;
  recording: {
    output_dir: string;
    frames_written: number;
    bytes_written: number;
  };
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

// Decodes a VIS1 binary WebSocket packet from the embedded C++ server.
export function decodeVis1Packet(buf: ArrayBuffer): StreamPacket | null {
  if (buf.byteLength < 20) return null;
  const view = new DataView(buf);
  const magic = view.getUint32(0, true);
  if (magic !== 0x31534956) return null;  // "VIS1"
  const width = view.getUint32(8, true);
  const height = view.getUint32(12, true);
  const jsonLen = view.getUint32(16, true);
  if (buf.byteLength < 20 + jsonLen + width * height) return null;

  const jsonBytes = new Uint8Array(buf, 20, jsonLen);
  const meta = JSON.parse(new TextDecoder().decode(jsonBytes));
  const pixels = new Uint8Array(buf, 20 + jsonLen, width * height);
  return {
    width,
    height,
    pixels,
    result: meta.result as FrameResult,
    telemetry: meta.telemetry as CameraTelemetry,
    truth: meta.truth as Pose2d | undefined,
    nt4_connected: Boolean(meta.nt4_connected),
    nt4_frames: Number(meta.nt4_frames ?? 0),
    recording_count: Number(meta.recording_count ?? 0),
  };
}
