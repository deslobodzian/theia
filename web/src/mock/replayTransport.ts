import {
  TransportError,
  type VisionTransport,
  type VisionTransportCallbacks,
} from '../protocol/visionClient';
import {
  applyDetectorSettingsPatch,
  cleanZero,
  describeReplayBackend,
  formatCanonicalDouble,
  generateSyntheticCharucoPreview,
  generateSyntheticCheckerboardCorners,
  generateSyntheticCirclesGridCorners,
  isPoorCalibrationRecord,
  parseAndValidateCalibrationImport,
  parseAndValidateCalibrationStart,
  resolveReplayEffectiveAprilTagDetector,
} from './replayParity';
export {formatCanonicalDouble} from './replayParity';
import {
  GLB_HEADER_BYTES,
  GLB_MAGIC,
  GLB_VERSION_2,
} from '../render/gltfMesh3d';
import {
  buildSyntheticFieldGlb,
  generateSyntheticSlamBundle,
  validateAndApplySlamConfigPatch,
  type SyntheticSlamBundle,
} from './replaySlam';
import {
  buildSampleReplayMatchArchive,
  validateAndApplyReplayMatchConfig,
} from './replayMatchRecorder';
import {
  CALIBRATION_GRID_CELLS,
  CALIBRATION_GRID_DIM,
  clampToBounds,
  DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
  DEFAULT_BANDWIDTH_CAP_KBPS,
  DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS,
  DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
  DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
  DEFAULT_FIELD_LENGTH_M,
  DEFAULT_FIELD_WIDTH_M,
  DEFAULT_FMS_STATE,
  DEFAULT_FMS_STREAM_POLICY,
  DEFAULT_HIGH_AMBIGUITY_WARN,
  DEFAULT_MATCH_RECORDING_CONFIG,
  DEFAULT_MAX_REPROJ_ERROR_PX,
  DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
  DEFAULT_MAX_TAG_RANGE_M,
  DEFAULT_NT4_PORT,
  DEFAULT_SINGLE_TAG_TRUST_SCALE,
  DEFAULT_SLAM_MAP_CONFIG,
  DEFAULT_STREAM_HEIGHT_PX,
  DEFAULT_STREAM_WIDTH_PX,
  DEFAULT_THUMB_HEIGHT_PX,
  DEFAULT_THUMB_WIDTH_PX,
  DEG_TO_RAD,
  formatFrcTeamIp,
  FRC_APRILTAG_SIZE_M,
  FRC_VH109_RADIO_LIMIT_KBPS,
  GOOD_CALIBRATION_RMS_PX,
  HIGH_AMBIGUITY_RATIO_THRESHOLD,
  inferFieldOriginConvention,
  isDefaultLoopbackHost,
  isValidFmsStreamPolicy,
  LAYOUT_SHORT_HASH_CHARS,
  MAX_BLUR_CAPPED_MAX_EXPOSURE_MS,
  MAX_DISAGREEMENT_THRESHOLD_DEG,
  MAX_DISAGREEMENT_THRESHOLD_M,
  MAX_EXTRINSIC_TRANSLATION_M,
  MAX_FIELD_MESH_UPLOAD_BYTES,
  MAX_FRC_TEAM_NUMBER,
  MAX_LATENCY_OFFSET_MS,
  MAX_MODEL_UPLOAD_BYTES,
  MAX_STAGE_TARGET_FPS,
  MAX_TCP_PORT,
  MIN_BLUR_CAPPED_MAX_EXPOSURE_MS,
  MIN_DISAGREEMENT_THRESHOLD_DEG,
  MIN_DISAGREEMENT_THRESHOLD_M,
  MIN_LATENCY_OFFSET_MS,
  MIN_STAGE_TARGET_FPS,
  MIN_TCP_PORT,
  MS_PER_S,
  normalizePipelineStages,
  POOR_CALIBRATION_RMS_PX,
  RAD_TO_DEG,
  STALE_FRAME_THRESHOLD_MS,
  US_PER_MS,
  VIS2_FLAG_THUMB,
  type AppSnapshot,
  type CalibrationBoardSpec,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationQuality,
  type CalibrationSampleEntry,
  type CalibrationSessionState,
  type CalibrationStartRequest,
  type CameraCalibrationEntry,
  type CameraConfigPatch,
  type CameraExtrinsics,
  type CameraMode,
  type CameraRebindResponse,
  type CameraState,
  type CatalogAssetStatus,
  type CatalogDownloadResponse,
  type CopyFromCameraRequest,
  type DeleteCalibrationSampleResponse,
  type DepthMapResult,
  type DetectorSettings,
  type FaultScenarioId,
  type Field3dState,
  type FmsState,
  type FmsStreamActiveMode,
  type FmsStreamPolicy,
  type FmsStreamPolicyResponse,
  type MatchDeleteResponse,
  type MatchListResponse,
  type MatchManifest,
  type MatchOverlayFrame,
  type MatchOverlaysResponse,
  type MatchRecordingConfig,
  type MatchRecordingConfigPatch,
  type MatchRecordingStatus,
  type MatchStartStopResponse,
  type MatchTelemetryResponse,
  type MatchTelemetrySample,
  type FieldImageSpec,
  type FieldLayoutRequest,
  type FieldMeshEntry,
  type FieldMeshUploadResponse,
  type FieldOriginConvention,
  type FieldSpec,
  type FieldTagSpec,
  type FrameResult,
  type FusionConfigPatch,
  type FusionState,
  type GenericDetection,
  type ImportCalibrationResponse,
  type LatencyCalibrationCancelResponse,
  type LatencyCalibrationFinishResponse,
  type LatencyCalibrationStartResponse,
  type MlCapabilities,
  type MlModelEntry,
  type MlModelUploadResponse,
  type Nt4ConfigPatch,
  type PerCameraPose,
  type Pose2d,
  type Pose3d,
  type PoseTrust,
  type QuarantineClearResponse,
  type SlamCloudData,
  type SlamGridData,
  type SlamMapConfig,
  type SlamMapConfigPatch,
  type SlamSummary,
  type SlamTrailPoint,
  type RecordedEntry,
  type RobotTransportKind,
  type SnapshotCaptureResponse,
  type StageExecutionTelemetry,
  type StreamViewMode,
  type TagDetection,
  type TalosConfigPatch,
  type TalosTransportStatus,
  type Vis2Packet,
} from '../types';

// Replay simulation timing, network, recording, and synthetic physics constants.
const QUAT_NORM_EPSILON = 1e-12;
const ANDYMARK_FIELD_LENGTH_M = 16.518; // 2026 FRC Rebuilt AndyMark field length
const ANDYMARK_FIELD_WIDTH_M = 8.043; // 2026 FRC Rebuilt AndyMark field width
const DEMO_FIELD_LENGTH_M = 10.0;
const DEMO_FIELD_WIDTH_M = 6.0;
// Official WPILib 2026 FRC Rebuilt field graphic crop bounds (4196x2035 px reference PNG).
const REBUILT_2026_FIELD_IMAGE: FieldImageSpec = {
  path: '2026-rebuilt.png',
  top_px: 121,
  left_px: 254,
  bottom_px: 1917,
  right_px: 3951,
};
const DEFAULT_REPLAY_TEAM_NUMBER = 5687;
const WRONG_TEAM_FAULT_NUMBER = 9999;
const SIM_TICK_INTERVAL_MS = 50; // 20 Hz simulation loop
const SNAPSHOT_PUSH_INTERVAL_MS = 500; // 2 Hz periodic snapshot push
const IDENTIFY_PULSE_DURATION_MS = 5000; // Matches server/vision_server.cc kIdentifyPulseDurationNs
const NT4_PUBLISH_TIMEOUT_MS = 2000; // Drop publishing_active if fusion invalid > 2 s
const RECENT_OS_REBOOT_THRESHOLD_S = 180; // Matches core/system_health.hpp kRecentOsRebootThresholdS
const RECENT_PROCESS_RESTART_THRESHOLD_S = 30; // Matches core/system_health.hpp kRecentProcessRestartThresholdS
const STEADY_OS_UPTIME_OFFSET_S = 14_820; // ~4h 07m steady uptime
const STEADY_PROCESS_UPTIME_OFFSET_S = 3420; // ~57m steady uptime
const DEFAULT_DISAGREEMENT_THRESHOLD_M = 0.25;
const DEFAULT_REPLAY_FIELD_MESH_NAME = '2026_rebuilt.glb';
const DEFAULT_REPLAY_FIELD_MESH_ISO = '2026-04-15T00:00:00Z';
const REPLAY_CATALOG_DOWNLOAD_COMPLETE_MS = 20; // Fast deterministic completion in Replay mode
const REPLAY_CATALOG_PROGRESS_MID_PCT = 48;
const REPLAY_CATALOG_PROGRESS_DONE_PCT = 100;
const DEFAULT_DISAGREEMENT_THRESHOLD_DEG = 8.0;
const BYTES_PER_MB = 1024 * 1024;
const RECORDING_MAX_BYTES = 512 * BYTES_PER_MB;
const INITIAL_RECORDING_BYTES = 1_420_800;
const SNAPSHOT_ESTIMATED_BYTES = 460_800;
const PIXEL_SCRATCH_INIT_WIDTH_PX = 640;
const PIXEL_SCRATCH_INIT_HEIGHT_PX = 360;
const PRIMARY_MAX_STREAM_FPS = 20;
const PRIMARY_MIN_STREAM_FPS = 2;
const THUMB_STREAM_FPS = 3; // Low-rate thumbnails in overview or non-selected cameras
const FRAME_INTERVAL_JITTER_MARGIN_MS = 4;
const MIN_PRIMARY_STREAM_WIDTH_PX = 160;
const MIN_PRIMARY_STREAM_HEIGHT_PX = 90;
const STREAM_DIM_ALIGN_PX = 8;
const NS_PER_MS = 1_000_000;
const DEFAULT_FRAME_AGE_MS = 16;
const DEFAULT_PUBLISH_AGE_MS = 18;
// Synthetic event-driven fusion performance telemetry baselines for Replay parity.
const REPLAY_FUSION_RATE_PER_CAM_HZ = 60.0;
const REPLAY_FUSION_COMPUTE_BASE_US = 38.0;
const REPLAY_FUSION_COMPUTE_PER_CAM_US = 14.0;
const REPLAY_CAPTURE_TO_FUSION_BASE_MS = 4.2;
// Printable ASCII bounds for NT4 topic validation (0x20 space .. 0x7E tilde).
const ASCII_PRINTABLE_MIN_CODE = 0x20;
const ASCII_DEL_CODE = 0x7f;

function isValidOptionalNtTopic(topic: string): boolean {
  if (topic.length === 0) return true;
  if (topic.trim() !== topic) return false;
  for (let i = 0; i < topic.length; i++) {
    const code = topic.charCodeAt(i);
    if (code < ASCII_PRINTABLE_MIN_CODE || code === ASCII_DEL_CODE) {
      return false;
    }
  }
  return true;
}
const DEFAULT_FALLBACK_FOCAL_RATIO = 0.64;
const MIN_TAG_Z_RANGE_M = 0.35;
const MAX_TAG_Z_RANGE_M = 9.5;
const MIN_TAG_DIST_M = 0.45;
const MAX_TAG_DIST_M = 6.8;
const MIN_TAG_FACING_COS = 0.22;
const TAG_BORDER_MARGIN_PX = 10;
const MIN_CALIBRATION_SAMPLES = 12;
const MIN_SOLVE_SAMPLES = 4;
const MIN_SKEWED_SAMPLES = 4;
const MIN_SCALE_BUCKET_SAMPLES = 2;
const MIN_CHARUCO_PREVIEW_CORNERS = 6; // Matches core/charuco_detector.hpp kMinCharucoDetectedCorners
const HTTP_STATUS_BAD_REQUEST = 400;
const HTTP_STATUS_NOT_FOUND = 404;
const HTTP_STATUS_CONFLICT = 409;
const HTTP_STATUS_LOCKED = 423;

function quatYaw(w: number, x: number, y: number, z: number): number {
  const qn = Math.sqrt(w * w + x * x + y * y + z * z);
  if (!Number.isFinite(qn) || qn <= QUAT_NORM_EPSILON) return 0;
  const nw = w / qn;
  const nx = x / qn;
  const ny = y / qn;
  const nz = z / qn;
  return Math.atan2(2 * (nw * nz + nx * ny), 1 - 2 * (ny * ny + nz * nz));
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256HexSync(input: string): string {
  const bytes = new TextEncoder().encode(input);
  const bitLen = bytes.length * 8;
  const totalLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(totalLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(totalLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(totalLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  const rotr = (v: number, n: number) => ((v >>> n) | (v << (32 - n))) >>> 0;

  for (let off = 0; off < totalLen; off += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(off + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3)) >>> 0;
      const s1 = (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10)) >>> 0;
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) >>> 0;
      const ch = ((e & f) ^ (~e & g)) >>> 0;
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const temp2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

interface CanonicalFieldTag {
  id: number;
  size: number;
  x: number;
  y: number;
  z: number;
  qw: number;
  qx: number;
  qy: number;
  qz: number;
}

function canonicalizeFieldTag(t: FieldTagSpec): CanonicalFieldTag {
  const hasQuat =
    t.qw !== undefined ||
    t.qx !== undefined ||
    t.qy !== undefined ||
    t.qz !== undefined;
  let qw: number;
  let qx: number;
  let qy: number;
  let qz: number;
  if (hasQuat) {
    qw = Number(t.qw ?? 0);
    qx = Number(t.qx ?? 0);
    qy = Number(t.qy ?? 0);
    qz = Number(t.qz ?? 0);
  } else {
    const halfYaw = (Number.isFinite(t.yaw_rad) ? t.yaw_rad : 0) * 0.5;
    qw = Math.cos(halfYaw);
    qx = 0.0;
    qy = 0.0;
    qz = Math.sin(halfYaw);
  }
  const qn = Math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (Number.isFinite(qn) && qn > QUAT_NORM_EPSILON) {
    qw /= qn;
    qx /= qn;
    qy /= qn;
    qz /= qn;
    // Canonicalize double-cover sign (q == -q) matching FieldLayout::layout_sha256().
    const firstNonzero =
      Math.abs(qw) > QUAT_NORM_EPSILON
        ? qw
        : Math.abs(qx) > QUAT_NORM_EPSILON
          ? qx
          : Math.abs(qy) > QUAT_NORM_EPSILON
            ? qy
            : qz;
    if (firstNonzero < 0.0) {
      qw = -qw;
      qx = -qx;
      qy = -qy;
      qz = -qz;
    }
  } else {
    qw = 1.0;
    qx = 0.0;
    qy = 0.0;
    qz = 0.0;
  }
  const id = Number.isFinite(t.id) ? cleanZero(Math.trunc(t.id)) : 0;
  return {
    id,
    size: cleanZero(t.size_m),
    x: cleanZero(t.x_m),
    y: cleanZero(t.y_m),
    z: cleanZero(t.z_m),
    qw: cleanZero(qw),
    qx: cleanZero(qx),
    qy: cleanZero(qy),
    qz: cleanZero(qz),
  };
}

/**
 * Builds the exact UTF-8 canonical payload hashed by C++ FieldLayout::layout_sha256()
 * in core/field_layout.cc.
 */
export function buildCanonicalFieldLayoutPayload(
  lengthM: number,
  widthM: number,
  tags: readonly FieldTagSpec[],
): string {
  const sorted = tags.map(canonicalizeFieldTag);
  sorted.sort((a, b) => {
    if (a.id !== b.id) return a.id - b.id;
    if (a.size !== b.size) return a.size - b.size;
    if (a.x !== b.x) return a.x - b.x;
    if (a.y !== b.y) return a.y - b.y;
    if (a.z !== b.z) return a.z - b.z;
    if (a.qw !== b.qw) return a.qw - b.qw;
    if (a.qx !== b.qx) return a.qx - b.qx;
    if (a.qy !== b.qy) return a.qy - b.qy;
    return a.qz - b.qz;
  });

  const lines: string[] = [
    'talos.vision.field_layout.v1',
    `${formatCanonicalDouble(lengthM)},${formatCanonicalDouble(widthM)},${sorted.length}`,
  ];
  for (const t of sorted) {
    lines.push(
      `${t.id}:${formatCanonicalDouble(t.size)}:${formatCanonicalDouble(t.x)},${formatCanonicalDouble(t.y)},${formatCanonicalDouble(t.z)}:${formatCanonicalDouble(t.qw)},${formatCanonicalDouble(t.qx)},${formatCanonicalDouble(t.qy)},${formatCanonicalDouble(t.qz)}`,
    );
  }
  return `${lines.join('\n')}\n`;
}

export function computeReplayLayoutHashes(
  lengthM: number,
  widthM: number,
  tags: readonly FieldTagSpec[],
): {layout_sha256: string; layout_hash: string} {
  const canonical = buildCanonicalFieldLayoutPayload(lengthM, widthM, tags);
  const hex = sha256HexSync(canonical);
  return {layout_sha256: hex, layout_hash: hex.slice(0, LAYOUT_SHORT_HASH_CHARS)};
}

const REBUILT_TAGS: FieldTagSpec[] = [
  {id: 1, x_m: -3.6074798000000112, y_m: -3.3902756000000087, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 2, x_m: -3.644919400000011, y_m: -0.603540000000009, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 3, x_m: -3.041364600000011, y_m: -0.355737600000009, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 4, x_m: -3.041364600000011, y_m: -0.000137600000009, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 5, x_m: -3.644919400000011, y_m: 0.6032647999999909, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 6, x_m: -3.6074798000000112, y_m: 3.3900003999999906, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 7, x_m: -3.6823844000000108, y_m: 3.3900003999999906, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 8, x_m: -4.000519400000011, y_m: 0.6032647999999909, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 9, x_m: -4.248677400000012, y_m: 0.355462399999991, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 10, x_m: -4.248677400000012, y_m: -0.000137600000009, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 11, x_m: -4.000519400000011, y_m: -0.603540000000009, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 12, x_m: -3.6823844000000108, y_m: -3.3902756000000087, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 13, x_m: -8.262817200000011, y_m: -3.368812600000009, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 14, x_m: -8.262817200000011, y_m: -2.937012600000009, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 15, x_m: -8.26246160000001, y_m: -0.28906260000000894, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 16, x_m: -8.26246160000001, y_m: 0.142737399999991, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 17, x_m: 3.607415599999989, y_m: 3.3900003999999906, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 18, x_m: 3.6448805999999885, y_m: 0.6032647999999909, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 19, x_m: 3.0413257999999885, y_m: 0.355462399999991, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 20, x_m: 3.0413257999999885, y_m: -0.000137600000009, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 21, x_m: 3.6448805999999885, y_m: -0.603540000000009, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 22, x_m: 3.607415599999989, y_m: -3.3902756000000087, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 23, x_m: 3.6823201999999884, y_m: -3.3902756000000087, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 24, x_m: 4.000480599999989, y_m: -0.603540000000009, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 25, x_m: 4.248638599999989, y_m: -0.355737600000009, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 26, x_m: 4.248638599999989, y_m: -0.000137600000009, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 27, x_m: 4.000480599999989, y_m: 0.6032647999999909, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 28, x_m: 3.6823201999999884, y_m: 3.3900003999999906, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 29, x_m: 8.26275299999999, y_m: 3.368537399999991, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 30, x_m: 8.26275299999999, y_m: 2.936737399999991, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 31, x_m: 8.262422799999987, y_m: 0.28878739999999103, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 32, x_m: 8.262422799999987, y_m: -0.14301260000000898, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
];

/** Exact 2026 FRC Rebuilt Welded field tags in WPILib 2027 center-origin frame (matches core/data/2026-rebuilt-welded.json). */
export const FIELD_2026_REBUILT: FieldSpec = {
  name: '2026 FRC Rebuilt Welded',
  length_m: DEFAULT_FIELD_LENGTH_M,
  width_m: DEFAULT_FIELD_WIDTH_M,
  origin_convention: 'field_center',
  field_image: REBUILT_2026_FIELD_IMAGE,
  layout_version: '1',
  ...computeReplayLayoutHashes(DEFAULT_FIELD_LENGTH_M, DEFAULT_FIELD_WIDTH_M, REBUILT_TAGS),
  tags: REBUILT_TAGS,
};

const REBUILT_ANDYMARK_TAGS: FieldTagSpec[] = [
  {id: 1, x_m: -3.6049589999999903, y_m: -3.3899914000000075, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 2, x_m: -3.6423985999999906, y_m: -0.6032558000000078, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 3, x_m: -3.0388437999999907, y_m: -0.3554534000000078, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 4, x_m: -3.0388437999999907, y_m: 0.0001465999999922, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 5, x_m: -3.6423985999999906, y_m: 0.6035489999999922, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 6, x_m: -3.6049589999999903, y_m: 3.390284599999992, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 7, x_m: -3.6798635999999902, y_m: 3.390284599999992, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 8, x_m: -3.9979985999999905, y_m: 0.6035489999999922, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 9, x_m: -4.24615659999999, y_m: 0.3557465999999922, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 10, x_m: -4.24615659999999, y_m: 0.0001465999999922, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 11, x_m: -3.9979985999999905, y_m: -0.6032558000000078, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 12, x_m: -3.6798635999999902, y_m: -3.3899914000000075, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 13, x_m: -8.24033199999999, y_m: -3.370408000000008, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 14, x_m: -8.24033199999999, y_m: -2.938608000000008, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 15, x_m: -8.239976399999989, y_m: -0.29098820000000775, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 16, x_m: -8.239976399999989, y_m: 0.1408117999999922, z_m: 0.55245, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 17, x_m: 3.6099364000000094, y_m: 3.390284599999992, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 18, x_m: 3.647401400000009, y_m: 0.6035489999999922, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 19, x_m: 3.043846600000009, y_m: 0.3557465999999922, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 20, x_m: 3.043846600000009, y_m: 0.0001465999999922, z_m: 1.12395, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 21, x_m: 3.647401400000009, y_m: -0.6032558000000078, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 22, x_m: 3.6099364000000094, y_m: -3.3899914000000075, z_m: 0.889, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 23, x_m: 3.6848410000000094, y_m: -3.3899914000000075, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 24, x_m: 4.003001400000009, y_m: -0.6032558000000078, z_m: 1.12395, yaw_rad: -Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 25, x_m: 4.251134000000009, y_m: -0.3554534000000078, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 26, x_m: 4.251134000000009, y_m: 0.0001465999999922, z_m: 1.12395, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 27, x_m: 4.003001400000009, y_m: 0.6035489999999922, z_m: 1.12395, yaw_rad: Math.PI / 2, size_m: FRC_APRILTAG_SIZE_M},
  {id: 28, x_m: 3.6848410000000094, y_m: 3.390284599999992, z_m: 0.889, yaw_rad: 0, size_m: FRC_APRILTAG_SIZE_M},
  {id: 29, x_m: 8.245309400000009, y_m: 3.370726599999992, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 30, x_m: 8.245309400000009, y_m: 2.938926599999992, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 31, x_m: 8.244953800000008, y_m: 0.29130679999999215, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
  {id: 32, x_m: 8.244953800000008, y_m: -0.14049320000000778, z_m: 0.55245, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
];

/** Exact 2026 FRC Rebuilt AndyMark field tags in WPILib 2027 center-origin frame (matches core/data/2026-rebuilt-andymark.json). */
export const FIELD_2026_REBUILT_ANDYMARK: FieldSpec = {
  name: '2026 FRC Rebuilt AndyMark',
  length_m: ANDYMARK_FIELD_LENGTH_M,
  width_m: ANDYMARK_FIELD_WIDTH_M,
  origin_convention: 'field_center',
  field_image: REBUILT_2026_FIELD_IMAGE,
  layout_version: '1',
  ...computeReplayLayoutHashes(
    ANDYMARK_FIELD_LENGTH_M,
    ANDYMARK_FIELD_WIDTH_M,
    REBUILT_ANDYMARK_TAGS,
  ),
  tags: REBUILT_ANDYMARK_TAGS,
};

const DEMO_TAGS: FieldTagSpec[] = [
    {id: 1, x_m: 4.2, y_m: 2.1, z_m: 0.9, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
    {id: 2, x_m: 4.2, y_m: 2.7, z_m: 0.9, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
    {id: 3, x_m: 4.2, y_m: 3.3, z_m: 0.9, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
    {id: 4, x_m: 4.2, y_m: 3.9, z_m: 0.9, yaw_rad: Math.PI, size_m: FRC_APRILTAG_SIZE_M},
];

export const FIELD_DEMO_ARENA: FieldSpec = {
  name: 'Demo Arena (4-Tag Practice Wall)',
  length_m: DEMO_FIELD_LENGTH_M,
  width_m: DEMO_FIELD_WIDTH_M,
  origin_convention: 'blue_wall',
  field_image: null,
  layout_version: '1',
  ...computeReplayLayoutHashes(DEMO_FIELD_LENGTH_M, DEMO_FIELD_WIDTH_M, DEMO_TAGS),
  tags: DEMO_TAGS,
};

function makeExtrinsics(
  x: number,
  y: number,
  z: number,
  rollDeg: number,
  pitchDeg: number,
  yawDeg: number,
): CameraExtrinsics {
  return {
    x_m: x,
    y_m: y,
    z_m: z,
    roll_deg: rollDeg,
    pitch_deg: pitchDeg,
    yaw_deg: yawDeg,
    roll_rad: rollDeg * DEG_TO_RAD,
    pitch_rad: pitchDeg * DEG_TO_RAD,
    yaw_rad: yawDeg * DEG_TO_RAD,
  };
}

function defaultDetector(): DetectorSettings {
  return {
    backend: 'metal',
    family: 'tag36h11',
    quad_decimate: 1.0,
    quad_sigma: 0.0,
    cpu_threads: 4,
    refine_edges: true,
    refine_photometric_interior: true,
    allow_contiguous_3bit: true,
    max_hamming: 1,
    min_decision_margin: 22.0,
    min_tag_px: 14,
    gpu_pipeline_mode: 'sparse',
    gpu_roi_mode: 'direct_esm',
    max_single_tag_ambiguity: DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
    high_ambiguity_warning_threshold: DEFAULT_HIGH_AMBIGUITY_WARN,
    reject_single_tag_poses: false,
    single_tag_trust_scale: DEFAULT_SINGLE_TAG_TRUST_SCALE,
    max_tag_range_m: DEFAULT_MAX_TAG_RANGE_M,
    max_reproj_error_px: DEFAULT_MAX_REPROJ_ERROR_PX,
  };
}

const OV9281_SUPPORTED_MODES: readonly CameraMode[] = [
  {width: 1280, height: 800, fps: 120, format: 'Gray8'},
  {width: 1280, height: 800, fps: 60, format: 'Gray8'},
  {width: 1280, height: 720, fps: 60, format: 'Gray8'},
  {width: 640, height: 400, fps: 120, format: 'Gray8'},
  {width: 1280, height: 720, fps: 30, format: 'Yuyv'},
];

const DEFAULT_APRILGRID_SPEC: CalibrationBoardSpec = {
  board_type: 'aprilgrid',
  cols: 6,
  rows: 4,
  tag_size_m: 0.04,
  tag_spacing_ratio: 0.3,
  first_tag_id: 0,
};

function idleCalibrationSession(): CalibrationSessionState {
  return {
    active: false,
    resolution_key: '',
    samples_captured: 0,
    min_samples: MIN_CALIBRATION_SAMPLES,
    coverage_grid: new Array<number>(CALIBRATION_GRID_CELLS).fill(0),
    scale_buckets: {near: 0, mid: 0, far: 0},
    skew_diversity_ok: false,
    ready_to_solve: false,
    guidance: 'Start calibration to capture AprilGrid (tag36h11) views across all 9 zones.',
    last_reproj_error_px: null,
    held_out_reproj_error_px: -1,
    max_corner_uncertainty_px: 0,
    fx_uncertainty_px: 0,
    fy_uncertainty_px: 0,
    cx_uncertainty_px: 0,
    cy_uncertainty_px: 0,
    last_quality_label: null,
    error: null,
    samples: [],
    board_spec: {...DEFAULT_APRILGRID_SPEC},
    distortion_model: 'brown_conrady',
    live_board_detected: false,
    live_matched_tags: 0,
    live_matched_corners: 0,
    live_preview_corners: [],
    live_preview_corner_ids: [],
  };
}

function makePose3d(x: number, y: number, z: number, yawRad: number): Pose3d {
  return {
    x_m: x,
    y_m: y,
    z_m: z,
    qw: Math.cos(yawRad * 0.5),
    qx: 0,
    qy: 0,
    qz: Math.sin(yawRad * 0.5),
  };
}

function wrapAngleRad(a: number): number {
  let r = (a + Math.PI) % (2 * Math.PI);
  if (r < 0) r += 2 * Math.PI;
  return r - Math.PI;
}

function resolveNt4Address(team: number, host: string, port: number): string {
  if (host.trim().length > 0) {
    return `${host.trim()}:${port}`;
  }
  const teamIp = formatFrcTeamIp(team);
  if (teamIp !== null) {
    return `${teamIp}:${port}`;
  }
  return `127.0.0.1:${port}`;
}

interface InternalCam {
  state: CameraState;
  defaultUsbPort: string;
  /** Reusable grayscale buffer so Replay produces flat memory over hours. */
  pixelScratch: Uint8Array;
  pixelScratchCapacity: number;
  lastSentMs: number;
  sequence: number;
  biasX: number;
  biasY: number;
  biasYaw: number;
  latencyCalStartedMs: number | null;
}

const REPLAY_LATENCY_CAL_MIN_SAMPLES = 20;
const REPLAY_LATENCY_CAL_SOLVED_OFFSET_MS = 14.5;
const REPLAY_LATENCY_CAL_R_SQUARED = 0.96;
const REPLAY_LATENCY_CAL_PEAK_OMEGA_DEG_S = 84.0;
const REPLAY_PROCESS_CPU_BASE_PCT = 16.2;
const REPLAY_LOAD_AVG_1M = 1.24;

const GRID_ZONE_NAMES = [
  'top-left',
  'top-center',
  'top-right',
  'middle-left',
  'center',
  'middle-right',
  'bottom-left',
  'bottom-center',
  'bottom-right',
];

function computeCalibrationGuidance(session: CalibrationSessionState): string {
  const g = session.coverage_grid;
  const bt = session.board_spec?.board_type;
  const targetLabel =
    bt === 'checkerboard'
      ? 'checkerboard'
      : bt === 'charuco'
        ? 'ChArUco board'
        : bt === 'asymmetric_circles'
          ? 'circles grid'
          : 'calibration board';
  let minIdx = 0;
  let minVal = g[0] ?? 0;
  for (let i = 1; i < CALIBRATION_GRID_CELLS; i++) {
    if ((g[i] ?? 0) < minVal) {
      minVal = g[i] ?? 0;
      minIdx = i;
    }
  }
  if (minVal === 0) {
    return `Move ${targetLabel} to ${GRID_ZONE_NAMES[minIdx]} zone and press Capture.`;
  }
  if (session.scale_buckets.near < MIN_SCALE_BUCKET_SAMPLES) {
    return `Move ${targetLabel} closer (near distance) toward ${GRID_ZONE_NAMES[minIdx]} and Capture.`;
  }
  if (session.scale_buckets.far < MIN_SCALE_BUCKET_SAMPLES) {
    return `Step back (far distance) in ${GRID_ZONE_NAMES[minIdx]} and Capture.`;
  }
  if (!session.skew_diversity_ok) {
    return `Tilt ${targetLabel} 30° left/right in ${GRID_ZONE_NAMES[minIdx]} for focal length accuracy.`;
  }
  if (session.samples_captured < session.min_samples) {
    return `Capture ${session.min_samples - session.samples_captured} more frame(s) in ${GRID_ZONE_NAMES[minIdx]}.`;
  }
  return 'Coverage complete! Press Solve Calibration to compute intrinsics.';
}

export function parseUploadedLayout(raw: unknown, fallbackName?: string): FieldSpec {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Field layout JSON must be an object.');
  }
  const obj = raw as Record<string, unknown>;
  const dims = (obj['field-dimensions'] ?? obj.field ?? {}) as Record<string, unknown>;
  const length_m = Number(dims.length ?? obj.length_m ?? DEFAULT_FIELD_LENGTH_M);
  const width_m = Number(dims.width ?? obj.width_m ?? DEFAULT_FIELD_WIDTH_M);
  const name = String(obj.name ?? fallbackName ?? 'Custom Uploaded Field Layout');
  const rawTags = (obj['field-tags'] ?? obj.tags) as unknown;
  if (!Array.isArray(rawTags)) {
    throw new Error('Field layout JSON is missing "field-tags" or "tags" array.');
  }
  const tags: FieldTagSpec[] = [];
  for (const item of rawTags) {
    if (!item || typeof item !== 'object') continue;
    const t = item as Record<string, unknown>;
    const id = Number(t.ID ?? t.id);
    if (!Number.isFinite(id)) continue;
    const rawSize = Number(t.size ?? t.size_m ?? FRC_APRILTAG_SIZE_M);
    const size_m = Number.isFinite(rawSize) ? rawSize : FRC_APRILTAG_SIZE_M;
    if (t.pose && typeof t.pose === 'object') {
      const pose = t.pose as Record<string, unknown>;
      const tr = (pose.translation ?? {}) as Record<string, unknown>;
      const rot = (pose.rotation ?? {}) as Record<string, unknown>;
      const q = (rot.quaternion ?? {}) as Record<string, unknown>;
      const qw = Number(q.W ?? q.w ?? 1);
      const qx = Number(q.X ?? q.x ?? 0);
      const qy = Number(q.Y ?? q.y ?? 0);
      const qz = Number(q.Z ?? q.z ?? 0);
      tags.push({
        id,
        x_m: Number(tr.x ?? 0),
        y_m: Number(tr.y ?? 0),
        z_m: Number(tr.z ?? 1.0),
        yaw_rad: quatYaw(qw, qx, qy, qz),
        size_m,
        qw,
        qx,
        qy,
        qz,
      });
    } else {
      const hasQuat =
        t.qw !== undefined || t.qx !== undefined || t.qy !== undefined || t.qz !== undefined;
      const qw = hasQuat ? Number(t.qw ?? 0) : undefined;
      const qx = hasQuat ? Number(t.qx ?? 0) : undefined;
      const qy = hasQuat ? Number(t.qy ?? 0) : undefined;
      const qz = hasQuat ? Number(t.qz ?? 0) : undefined;
      const yaw_rad =
        t.yaw_rad !== undefined
          ? Number(t.yaw_rad)
          : hasQuat
            ? quatYaw(qw!, qx!, qy!, qz!)
            : 0;
      tags.push({
        id,
        x_m: Number(t.x_m ?? 0),
        y_m: Number(t.y_m ?? 0),
        z_m: Number(t.z_m ?? 1.0),
        yaw_rad,
        size_m,
        ...(hasQuat ? {qw, qx, qy, qz} : {}),
      });
    }
  }
  if (tags.length === 0) {
    throw new Error('Field layout JSON contains no valid AprilTag poses.');
  }
  const hasFieldImage =
    'field-image' in obj || 'field_image' in obj;
  const rawImg = 'field-image' in obj ? obj['field-image'] : obj.field_image;
  let field_image: FieldImageSpec | null = null;
  if (hasFieldImage && rawImg !== null && rawImg !== undefined) {
    if (typeof rawImg !== 'object' || Array.isArray(rawImg)) {
      throw new Error("Field layout 'field-image' must be an object.");
    }
    const imgObj = rawImg as Record<string, unknown>;
    if (typeof imgObj.path !== 'string' || imgObj.path.trim().length === 0) {
      throw new Error("Field layout 'field-image.path' must be a non-empty string.");
    }
    const path = imgObj.path.trim();
    const topRaw = imgObj.top_px ?? imgObj.top;
    const leftRaw = imgObj.left_px ?? imgObj.left;
    const bottomRaw = imgObj.bottom_px ?? imgObj.bottom;
    const rightRaw = imgObj.right_px ?? imgObj.right;
    if (
      typeof topRaw !== 'number' ||
      typeof leftRaw !== 'number' ||
      typeof bottomRaw !== 'number' ||
      typeof rightRaw !== 'number' ||
      !Number.isInteger(topRaw) ||
      !Number.isInteger(leftRaw) ||
      !Number.isInteger(bottomRaw) ||
      !Number.isInteger(rightRaw) ||
      leftRaw < 0 ||
      topRaw < 0 ||
      rightRaw <= leftRaw ||
      bottomRaw <= topRaw
    ) {
      throw new Error(
        "Field layout 'field-image' crop bounds must be valid integers (left >= 0, top >= 0, right > left, bottom > top).",
      );
    }
    field_image = {
      path,
      top_px: topRaw,
      left_px: leftRaw,
      bottom_px: bottomRaw,
      right_px: rightRaw,
    };
  }
  const hasOrigin = 'origin_convention' in obj || 'origin' in obj;
  const rawOrigin = 'origin_convention' in obj ? obj.origin_convention : obj.origin;
  let explicitOrigin: FieldOriginConvention | undefined;
  if (hasOrigin && rawOrigin !== undefined) {
    if (rawOrigin === 'field_center' || rawOrigin === 'blue_wall') {
      explicitOrigin = rawOrigin;
    } else {
      throw new Error(
        `Field layout unknown 'origin' value '${String(rawOrigin)}' (expected 'field_center' or 'blue_wall').`,
      );
    }
  }
  const origin_convention = inferFieldOriginConvention({
    origin_convention: explicitOrigin,
    length_m,
    width_m,
    tags,
  });
  const layoutVersion =
    typeof obj.layout_version === 'string' || typeof obj.layout_version === 'number'
      ? String(obj.layout_version)
      : typeof obj.version === 'string' || typeof obj.version === 'number'
        ? String(obj.version)
        : '1';
  const hashes = computeReplayLayoutHashes(length_m, width_m, tags);
  return {
    name,
    length_m,
    width_m,
    origin_convention,
    field_image,
    layout_version: layoutVersion,
    ...hashes,
    tags,
  };
}

/**
 * Offline synthetic multi-camera + 12-fault-scenario transport.
 * Allows running the entire FRC dashboard without a physical robot or C++ server.
 */
export class ReplayVisionTransport implements VisionTransport {
  readonly mode = 'replay' as const;

  private callbacks: VisionTransportCallbacks | null = null;
  private tickTimer: number | null = null;
  private stopped = true;
  private startWallMs = 0;
  private simTimeS = 0;
  private lastTickMs = 0;

  private selectedCameraKey: string | null = 'usb-macmini-port1';
  private viewMode: StreamViewMode = 'overview';

  private matchLock = false;
  private unsavedChanges = false;
  private activeFault: FaultScenarioId = 'none';
  private activeFaultCamera: string | null = null;
  private field: FieldSpec = FIELD_2026_REBUILT;

  private osUptimeOffsetS = STEADY_OS_UPTIME_OFFSET_S;
  private procUptimeOffsetS = STEADY_PROCESS_UPTIME_OFFSET_S;
  private thermalState: AppSnapshot['system_health']['thermal_state'] = 'Nominal';

  private robotTransport: RobotTransportKind = 'nt4';
  private talos: TalosTransportStatus | null = null;

  private nt4 = {
    enabled: true,
    connected: true,
    clock_synced: true,
    publish_detections_json: false,
    use_imu_prior: false,
    resolved_address: resolveNt4Address(DEFAULT_REPLAY_TEAM_NUMBER, '', DEFAULT_NT4_PORT),
    server_host: '',
    server_port: DEFAULT_NT4_PORT,
    team_number: DEFAULT_REPLAY_TEAM_NUMBER,
    table_prefix: '/Vision',
    gyro_rotation2d_topic: '',
    sim_robot_pose_topic: '',
    sim_pose_active: false,
    publishing_active: true,
    last_publish_age_ms: DEFAULT_PUBLISH_AGE_MS,
    server_offset_us: 340,
    frames_published: 12480,
    warning: null as string | null,
  };

  private disagreementThresholdM = DEFAULT_DISAGREEMENT_THRESHOLD_M;
  private disagreementThresholdDeg = DEFAULT_DISAGREEMENT_THRESHOLD_DEG;
  private readonly recordingMaxBytes = RECORDING_MAX_BYTES;
  private recordingBytes = INITIAL_RECORDING_BYTES;
  private recordings: RecordedEntry[] = [
    {
      id: 'replay-sample-001',
      image_url: '',
      metadata: {
        camera: 'front-left',
        tags: [25, 26],
        pose_trust: 'multi_tag',
        note: 'Offline replay sample snapshot',
      },
    },
  ];

  private cams: InternalCam[] = [];
  private latestFusion: FusionState;
  private lastSnapshotPushMs = 0;
  private slamConfig: SlamMapConfig = {...DEFAULT_SLAM_MAP_CONFIG};
  private slamVersion = 0;
  private slamIntegratedFrames = 0;
  private slamCleared = false;
  private slamClearedPauseTicks = 0;
  private slamTrail: SlamTrailPoint[] = [];
  private cachedSlamBundle: {version: number; bundle: SyntheticSlamBundle} | null = null;
  private field3dState: Field3dState = {
    fields_dir: '~/.config/frc-vision/fields',
    active_mesh: '',
    metal_renderer_available: true,
    meshes: [],
  };
  private readonly fieldMeshBuffers = new Map<string, ArrayBuffer>();
  private readonly catalogDownloadTimers = new Set<ReturnType<typeof globalThis.setTimeout>>();
  private fmsState: FmsState = {
    ...DEFAULT_FMS_STATE,
    connected: true,
    control_word: 0x30,
    fms_attached: true,
    ds_attached: true,
    event_name: '2026onwin',
    match_type: 2,
    match_type_label: 'Qualification',
    match_number: 43,
    match_label: '2026onwin Q43',
  };
  private fmsStreamPolicy: FmsStreamPolicy = DEFAULT_FMS_STREAM_POLICY;
  private matchRecConfig: MatchRecordingConfig = {...DEFAULT_MATCH_RECORDING_CONFIG};
  private matchActive = false;
  private activeMatchId = '';
  private activeMatchLabel = '';
  private activeMatchStartMs = 0;
  private matchArchive: MatchManifest[] = [];
  private matchTelemetryById = new Map<string, MatchTelemetrySample[]>();
  private matchOverlaysById = new Map<string, Record<string, MatchOverlayFrame[]>>();
  private matchSeqCounter = 1;
  private assetCatalog: CatalogAssetStatus[] = [
    {
      id: 'depth_anything_v2_small_f16p6',
      name: 'DepthAnythingV2SmallF16P6.mlpackage',
      display_name: 'DepthAnything v2 Small (FP16-P6)',
      description: 'Apple CoreML 6-bit palettized monocular depth model (39 FPS ANE, 18.2 MB).',
      kind: 'ml_depth',
      runtime: 'coreml',
      target_dir: 'models',
      default_sync: true,
      size_bytes: 19_084_083,
      installed: false,
      state: 'not_installed',
      progress_pct: 0,
      error: '',
      recommended_config: {
        runtime: 'coreml',
        model_path: 'DepthAnythingV2SmallF16P6.mlpackage',
        compute_units: 'all',
        resize_mode: 'stretch',
        output_format: 'inverse_depth',
        input_width: 518,
        input_height: 392,
        execution_mode: 'async',
        target_fps: 30,
      },
    },
    {
      id: 'yolo26n_depth_768x576_f16',
      name: 'yolo26n-depth-768x576-f16.mlpackage',
      display_name: 'YOLO26n Depth 768×576 (FP16)',
      description: 'Fast CoreML FP16 monocular depth model tuned for Apple Neural Engine.',
      kind: 'ml_depth',
      runtime: 'coreml',
      target_dir: 'models',
      default_sync: true,
      size_bytes: 10_485_760,
      installed: false,
      state: 'not_installed',
      progress_pct: 0,
      error: '',
      recommended_config: {
        runtime: 'coreml',
        model_path: 'yolo26n-depth-768x576-f16.mlpackage',
        compute_units: 'all',
        resize_mode: 'stretch',
        output_format: 'metric_m',
        input_width: 768,
        input_height: 576,
        execution_mode: 'async',
        target_fps: 30,
      },
    },
    {
      id: 'field_2026_rebuilt_glb',
      name: DEFAULT_REPLAY_FIELD_MESH_NAME,
      display_name: '2026 FRC Rebuilt Field CAD (.glb)',
      description: 'Official 2026 FRC Rebuilt 3D field model for WebGL2 SLAM overlay and Metal 3D PBR.',
      kind: 'field_3d',
      runtime: '',
      target_dir: 'fields',
      default_sync: true,
      size_bytes: 70_281_464,
      installed: true,
      state: 'installed',
      progress_pct: REPLAY_CATALOG_PROGRESS_DONE_PCT,
      error: '',
    },
  ];
  private mlCapabilities: MlCapabilities = {
    models_dir: '~/.config/frc-vision/models',
    runtimes: [
      {
        runtime: 'coreml',
        display_name: 'Apple CoreML',
        available: true,
        supported_extensions: ['.mlpackage', '.mlmodelc', '.mlmodel'],
        status_note: 'Apple Silicon Neural Engine / GPU / CPU inference (Simulated Replay).',
      },
      {
        runtime: 'onnx',
        display_name: 'ONNX Runtime',
        available: false,
        supported_extensions: ['.onnx'],
        status_note: 'Planned — convert ONNX models to CoreML (.mlpackage) for ANE acceleration.',
      },
      {
        runtime: 'stub',
        display_name: 'Synthetic Test Stub',
        available: true,
        supported_extensions: [],
        status_note: 'Built-in deterministic stub backend for pipeline verification.',
      },
    ],
    compute_units: ['all', 'cpu_and_ne', 'cpu_and_gpu', 'cpu_only'],
    models: [
      {
        name: 'yolov8n_frc_gamepiece.mlpackage',
        path: 'yolov8n_frc_gamepiece.mlpackage',
        runtime: 'coreml',
        format: '.mlpackage',
        size_bytes: 6_480_000,
        modified_iso: '2026-03-14T14:22:00Z',
      },
      {
        name: 'depth_anything_v2_small.mlpackage',
        path: 'depth_anything_v2_small.mlpackage',
        runtime: 'coreml',
        format: '.mlpackage',
        size_bytes: 49_200_000,
        modified_iso: '2026-03-14T14:25:00Z',
      },
    ],
  };

  constructor(options?: {
    robotTransport?: RobotTransportKind;
    talos?: Partial<TalosTransportStatus>;
  }) {
    this.cams = this.createInitialCameras();
    if (options?.robotTransport === 'talos') {
      this.robotTransport = 'talos';
      this.talos = {
        node_name: 'vision',
        connected: true,
        published_topics: this.cams.map((c) => `/vision/state/${c.state.name}`),
        status_topic: '/vision/status',
        detections_topic: '/vision/event/detections',
        frames_published: 12480,
        last_publish_age_ms: DEFAULT_PUBLISH_AGE_MS,
        sim_mode: true,
        sim_pose_active: true,
        sim_occlusion_active: true,
        use_imu_prior: false,
        imu_yaw_topic: '',
        ...options.talos,
      };
    }
    this.latestFusion = this.createEmptyFusion();
    const defaultGlb = buildSyntheticFieldGlb(this.field);
    this.fieldMeshBuffers.set(DEFAULT_REPLAY_FIELD_MESH_NAME, defaultGlb);
    this.field3dState = {
      fields_dir: '~/.config/frc-vision/fields',
      active_mesh: DEFAULT_REPLAY_FIELD_MESH_NAME,
      metal_renderer_available: true,
      meshes: [
        {
          name: DEFAULT_REPLAY_FIELD_MESH_NAME,
          path: DEFAULT_REPLAY_FIELD_MESH_NAME,
          size_bytes: defaultGlb.byteLength,
          modified_iso: DEFAULT_REPLAY_FIELD_MESH_ISO,
        },
      ],
    };
    const sampleArchive = buildSampleReplayMatchArchive();
    this.matchArchive = sampleArchive.matches;
    this.matchTelemetryById = sampleArchive.telemetryById;
    this.matchOverlaysById = sampleArchive.overlaysById;
  }

  private createInitialCameras(): InternalCam[] {
    const mkCam = (
      id: number,
      stableKey: string,
      name: string,
      usbPort: string,
      extrinsics: CameraExtrinsics,
      reprojErr: number,
      extra640: boolean,
    ): InternalCam => {
      const calibrations: Record<string, CameraCalibrationEntry> = {
        '1280x720': {
          width: 1280,
          height: 720,
          distortion_model: 'brown_conrady',
          fx: 824.5,
          fy: 823.8,
          cx: 640.0,
          cy: 360.0,
          reproj_error_px: reprojErr,
          held_out_reproj_error_px: reprojErr + 0.04,
          max_corner_uncertainty_px: 0.48,
          fx_uncertainty_px: 1.85,
          fy_uncertainty_px: 1.82,
          cx_uncertainty_px: 0.94,
          cy_uncertainty_px: 0.88,
          quality_label: 'Good',
          timestamp_iso: '2026-03-14T14:22:00Z',
        },
      };
      if (extra640) {
        calibrations['640x480'] = {
          width: 640,
          height: 480,
          distortion_model: 'brown_conrady',
          fx: 492.0,
          fy: 491.5,
          cx: 320.0,
          cy: 240.0,
          reproj_error_px: 0.44,
          held_out_reproj_error_px: 0.51,
          max_corner_uncertainty_px: 0.92,
          fx_uncertainty_px: 2.6,
          fy_uncertainty_px: 2.55,
          cx_uncertainty_px: 1.4,
          cy_uncertainty_px: 1.32,
          quality_label: 'Fair',
          timestamp_iso: '2026-03-10T18:05:00Z',
        };
      }
      const state: CameraState = {
        stable_key: stableKey,
        camera_id: id,
        name,
        usb_port: usbPort,
        device_id: `avf://${stableKey}`,
        enabled: true,
        persisted_offline: false,
        status: 'ok',
        os_fault: 'none',
        fault_message: '',
        port_swapped: false,
        identify_active: false,
        identify_remaining_ms: 0,
        active_backend: 'Apple Metal GPU (Sparse+ESM)',
        requested_mode: {
          width: DEFAULT_STREAM_WIDTH_PX,
          height: DEFAULT_STREAM_HEIGHT_PX,
          fps: 60,
          format: 'Gray8',
        },
        negotiated_mode: {
          width: DEFAULT_STREAM_WIDTH_PX,
          height: DEFAULT_STREAM_HEIGHT_PX,
          fps: 60,
          format: 'Gray8',
        },
        supported_modes: OV9281_SUPPORTED_MODES.map((m) => ({...m})),
        mode_mismatch: false,
        fps_degraded: false,
        actual_fps: 59.6,
        latency_ms: 4.2 + id * 0.4,
        frame_age_ms: DEFAULT_FRAME_AGE_MS,
        estimated_bitrate_kbps: 240,
        frames_captured: 4200 + id * 130,
        frames_processed: 4200 + id * 130,
        frames_dropped: 0,
        visible_tag_count: 2,
        requested_controls: {
          auto_exposure: false,
          exposure_ms: 4.0,
          auto_gain: false,
          gain: 12,
          blur_capped_ae: false,
          max_auto_exposure_ms: DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS,
        },
        actual_controls: {
          auto_exposure: false,
          exposure_ms: 4.0,
          auto_gain: false,
          gain: 12,
          blur_capped_ae: false,
          max_auto_exposure_ms: DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS,
        },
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
        calibrations,
        calibration_session: idleCalibrationSession(),
        quarantined: false,
        quarantine_reason: '',
        quarantine_residual_m: 0,
        quarantine_residual_deg: 0,
        latency_calibration: {
          active: false,
          sample_count: 0,
          gyro_sample_count: 0,
          elapsed_s: 0,
        },
        extrinsics,
        latency_offset_ms: 0,
        detector: defaultDetector(),
        stream: {enabled: true, max_fps: 20, scale: 0.5, quality: 75},
        pipeline_stages: [
          {
            id: 'apriltag',
            kind: 'apriltag',
            enabled: true,
            execution_mode: 'sync',
            max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
            target_fps: MIN_STAGE_TARGET_FPS,
            config: {},
          },
        ],
        pose_capable: true,
        latest_result: null,
      };
      const scratchBytes = PIXEL_SCRATCH_INIT_WIDTH_PX * PIXEL_SCRATCH_INIT_HEIGHT_PX;
      return {
        state,
        defaultUsbPort: usbPort,
        pixelScratch: new Uint8Array(scratchBytes),
        pixelScratchCapacity: scratchBytes,
        lastSentMs: 0,
        sequence: 0,
        biasX: 0,
        biasY: 0,
        biasYaw: 0,
        latencyCalStartedMs: null,
      };
    };

    return [
      mkCam(
        0,
        'usb-macmini-port1',
        'front-left',
        'USB-C Port 1 (Bus 0x01)',
        makeExtrinsics(0.28, 0.24, 0.52, 0, -6, 16),
        0.22,
        true,
      ),
      mkCam(
        1,
        'usb-macmini-port2',
        'front-right',
        'USB-C Port 2 (Bus 0x01)',
        makeExtrinsics(0.28, -0.24, 0.52, 0, -6, -16),
        0.26,
        false,
      ),
      mkCam(
        2,
        'usb-macmini-port3',
        'rear-left',
        'USB-C Port 3 (Bus 0x02)',
        makeExtrinsics(-0.28, 0.18, 0.56, 0, -5, 172),
        0.29,
        false,
      ),
    ];
  }

  private createEmptyFusion(): FusionState {
    return {
      valid: false,
      pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
      pose_3d: makePose3d(0, 0, 0, 0),
      x_std_m: 0,
      y_std_m: 0,
      yaw_std_rad: 0,
      contributing_cameras: [],
      contributing_camera_keys: [],
      per_camera_poses: [],
      max_disagreement_m: 0,
      max_disagreement_deg: 0,
      disagreement_threshold_m: this.disagreementThresholdM,
      disagreement_threshold_deg: this.disagreementThresholdDeg,
      disagreement_alert: false,
      fusion_hz: 0,
      fusion_compute_us: 0,
      capture_to_fusion_ms: 0,
    };
  }

  start(callbacks: VisionTransportCallbacks): void {
    this.stop();
    this.callbacks = callbacks;
    this.stopped = false;
    this.startWallMs = performance.now();
    this.lastTickMs = this.startWallMs;
    this.lastSnapshotPushMs = 0;

    callbacks.onConnectionChange('replay');
    // Produce an immediate first frame + snapshot so UI paints instantaneously.
    this.stepSimulation(this.startWallMs, true);
    callbacks.onSnapshot(this.buildSnapshot(this.startWallMs));

    if (typeof window !== 'undefined') {
      this.tickTimer = window.setInterval(() => {
        if (!this.stopped) {
          this.stepSimulation(performance.now(), false);
        }
      }, SIM_TICK_INTERVAL_MS);
    }
  }

  stop(): void {
    this.stopped = true;
    if (this.tickTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.tickTimer);
      this.tickTimer = null;
    }
    for (const timer of this.catalogDownloadTimers) {
      globalThis.clearTimeout(timer);
    }
    this.catalogDownloadTimers.clear();
    this.callbacks = null;
  }

  setStreamSelection(stableKey: string | null, view: StreamViewMode): void {
    this.selectedCameraKey = stableKey;
    this.viewMode = view;
  }

  private assertUnlocked(): void {
    if (this.matchLock) {
      throw new TransportError(
        HTTP_STATUS_LOCKED,
        'Match Lock is active — unlock before modifying vision settings or calibrations.',
        true,
      );
    }
  }

  private findCam(stableKey: string): InternalCam {
    const c = this.cams.find((x) => x.state.stable_key === stableKey);
    if (!c) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown camera stable_key: ${stableKey}`,
        false,
      );
    }
    return c;
  }

  private robotTruthAt(t: number): Pose2d {
    if (this.field.name.includes('Demo Arena')) {
      return {
        x_m: 1.9 + 0.32 * Math.sin(t * 0.45),
        y_m: 3.0 + 0.45 * Math.cos(t * 0.35),
        yaw_rad: 0.14 * Math.sin(t * 0.5),
      };
    }
    if (inferFieldOriginConvention(this.field) === 'field_center') {
      // Orbit in Red alliance zone between Red wall (x~-8.26) and Red hub (x~-4.25),
      // giving front cameras clean multi-tag sightlines to tags 9/10 and rear camera to 15/16.
      return {
        x_m: -6.22 + 0.42 * Math.sin(t * 0.38),
        y_m: -0.06 + 0.62 * Math.cos(t * 0.29),
        yaw_rad: 0.18 * Math.sin(t * 0.44),
      };
    }
    // Legacy pre-2027 Blue-wall origin: glide between Blue alliance wall (x~0) and Blue hub (x~4.0..5.2).
    return {
      x_m: 2.05 + 0.42 * Math.sin(t * 0.38),
      y_m: 3.95 + 0.62 * Math.cos(t * 0.29),
      yaw_rad: 0.18 * Math.sin(t * 0.44),
    };
  }

  private ensureScratch(cam: InternalCam, len: number): Uint8Array {
    if (cam.pixelScratchCapacity < len) {
      cam.pixelScratch = new Uint8Array(len);
      cam.pixelScratchCapacity = len;
    }
    return cam.pixelScratch.subarray(0, len);
  }

  /** Projects field tags into camera pixels and renders a realistic synthetic Gray8 frame. */
  private synthesizeCameraFrame(
    cam: InternalCam,
    truth: Pose2d,
    nowMs: number,
    outW: number,
    outH: number,
    isThumb: boolean,
  ): {result: FrameResult; pixels: Uint8Array} {
    const s = cam.state;
    const srcW = s.negotiated_mode.width;
    const srcH = s.negotiated_mode.height;
    const resKey = `${srcW}x${srcH}`;
    const cal = s.calibrations[resKey];
    const isCalibrated = Boolean(cal) && !isPoorCalibrationRecord(cal);
    s.calibrated_for_resolution = isCalibrated;
    s.active_calibration_key = isCalibrated ? resKey : '';

    const fx = isCalibrated && cal ? cal.fx : srcW * DEFAULT_FALLBACK_FOCAL_RATIO;
    const fy = isCalibrated && cal ? cal.fy : srcW * DEFAULT_FALLBACK_FOCAL_RATIO;
    const cx = isCalibrated && cal ? cal.cx : srcW * 0.5;
    const cy = isCalibrated && cal ? cal.cy : srcH * 0.5;

    // Camera pose in field frame (2D heading + height + pitch)
    const ext = s.extrinsics;
    const cosR = Math.cos(truth.yaw_rad);
    const sinR = Math.sin(truth.yaw_rad);
    const camFieldX = ext ? truth.x_m + cosR * ext.x_m - sinR * ext.y_m : truth.x_m;
    const camFieldY = ext ? truth.y_m + sinR * ext.x_m + cosR * ext.y_m : truth.y_m;
    const camFieldZ = ext ? ext.z_m : 0;
    const camYaw = ext ? truth.yaw_rad + ext.yaw_rad : truth.yaw_rad;
    const camPitch = ext ? ext.pitch_rad : 0;

    const cY = Math.cos(camYaw);
    const sY = Math.sin(camYaw);
    const cP = Math.cos(camPitch);
    const sP = Math.sin(camPitch);

    const projectWorldPoint = (wx: number, wy: number, wz: number): [number, number, number] | null => {
      const dx = wx - camFieldX;
      const dy = wy - camFieldY;
      const dz = wz - camFieldZ;
      // Rotate into camera NWU (forward Xn, left Yn, up Zn)
      const xn0 = cY * dx + sY * dy;
      const yn0 = -sY * dx + cY * dy;
      const zn0 = dz;
      // Apply pitch (positive pitch tilts down in WPILib)
      const xn = cP * xn0 - sP * zn0;
      const zn = sP * xn0 + cP * zn0;
      const yn = yn0;
      // Optical frame: +Z forward, +X right (-yn), +Y down (-zn)
      const oz = xn;
      if (oz < MIN_TAG_Z_RANGE_M || oz > MAX_TAG_Z_RANGE_M) return null;
      const ox = -yn;
      const oy = -zn;
      const u = fx * (ox / oz) + cx;
      const v = fy * (oy / oz) + cy;
      return [u, v, oz];
    };

    const tags: TagDetection[] = [];
    const unknownTagIds: number[] = [];
    const isFaultTarget =
      this.activeFaultCamera === null || this.activeFaultCamera === s.stable_key;

    if (this.activeFault === 'wrong_layout') {
      // Emit tags whose IDs are NOT in the currently loaded layout!
      const fakeIds = [42, 43];
      for (let i = 0; i < fakeIds.length; i++) {
        const id = fakeIds[i];
        const px = srcW * (0.34 + i * 0.32) + Math.sin(this.simTimeS + i) * 18;
        const py = srcH * 0.48 + Math.cos(this.simTimeS * 0.7 + i) * 12;
        const half = srcW * 0.062;
        const corners = [
          px - half, py + half,
          px + half, py + half,
          px + half, py - half,
          px - half, py - half,
        ];
        unknownTagIds.push(id);
        tags.push({
          tag_id: id,
          family: s.detector.family,
          hamming: 0,
          decision_margin: 68.4,
          corners_px: corners,
          center_px: [px, py],
          valid: false,
          reject_reason: 'not_in_layout',
          reprojection_error_px: 0,
          ambiguity: 0.05,
          range_m: 2.35 + i * 0.4,
          in_layout: false,
        });
      }
    } else if (this.activeFault === 'steep_angle' && isFaultTarget) {
      // Single tag observed at steep angle -> high IPPE ambiguity!
      const ft = this.field.tags[0];
      const px = srcW * 0.68 + Math.sin(this.simTimeS * 0.8) * 16;
      const py = srcH * 0.46;
      const halfH = srcH * 0.085;
      const halfW = srcW * 0.022; // foreshortened horizontally (steep grazing angle)
      const skew = 14;
      tags.push({
        tag_id: ft ? ft.id : 25,
        family: s.detector.family,
        hamming: 0,
        decision_margin: 34.2,
        corners_px: [
          px - halfW, py + halfH + skew,
          px + halfW, py + halfH - skew,
          px + halfW, py - halfH + skew,
          px - halfW, py - halfH - skew,
        ],
        center_px: [px, py],
        valid: true,
        reject_reason: null,
        reprojection_error_px: 1.42,
        ambiguity: 0.44,
        range_m: 4.18,
        in_layout: true,
      });
    } else if (ext) {
      // Project genuine visible field tags
      for (const ft of this.field.tags) {
        // Check tag faces camera
        const toCamX = camFieldX - ft.x_m;
        const toCamY = camFieldY - ft.y_m;
        const dist = Math.hypot(toCamX, toCamY);
        if (dist < MIN_TAG_DIST_M || dist > MAX_TAG_DIST_M) continue;
        const facingCos =
          (Math.cos(ft.yaw_rad) * toCamX + Math.sin(ft.yaw_rad) * toCamY) / dist;
        if (facingCos < MIN_TAG_FACING_COS) continue;

        const half = ft.size_m * 0.5;
        // Tag local right vector in field XY (tag +Y is left when facing out, so right is -Y_tag)
        const rx = Math.sin(ft.yaw_rad);
        const ry = -Math.cos(ft.yaw_rad);
        // Corners: BL, BR, TR, TL
        const c0 = projectWorldPoint(ft.x_m - rx * half, ft.y_m - ry * half, ft.z_m - half);
        const c1 = projectWorldPoint(ft.x_m + rx * half, ft.y_m + ry * half, ft.z_m - half);
        const c2 = projectWorldPoint(ft.x_m + rx * half, ft.y_m + ry * half, ft.z_m + half);
        const c3 = projectWorldPoint(ft.x_m - rx * half, ft.y_m - ry * half, ft.z_m + half);
        if (!c0 || !c1 || !c2 || !c3) continue;

        const xs = [c0[0], c1[0], c2[0], c3[0]];
        const ys = [c0[1], c1[1], c2[1], c3[1]];
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        if (
          minX < TAG_BORDER_MARGIN_PX ||
          maxX > srcW - TAG_BORDER_MARGIN_PX ||
          minY < TAG_BORDER_MARGIN_PX ||
          maxY > srcH - TAG_BORDER_MARGIN_PX
        ) {
          continue;
        }
        const edgePx = Math.min(maxX - minX, maxY - minY);
        if (edgePx < s.detector.min_tag_px) continue;

        const centerU = (xs[0] + xs[1] + xs[2] + xs[3]) * 0.25;
        const centerV = (ys[0] + ys[1] + ys[2] + ys[3]) * 0.25;
        const range = Math.hypot(
          ft.x_m - camFieldX,
          ft.y_m - camFieldY,
          ft.z_m - camFieldZ,
        );
        const amb = Math.max(0.015, Math.min(0.18, (1 - facingCos) * 0.16 + range * 0.008));

        tags.push({
          tag_id: ft.id,
          family: s.detector.family,
          hamming: 0,
          decision_margin: Math.max(28, 92 - range * 8),
          corners_px: [c0[0], c0[1], c1[0], c1[1], c2[0], c2[1], c3[0], c3[1]],
          center_px: [centerU, centerV],
          valid: true,
          reject_reason: null,
          reprojection_error_px: 0.24 + (s.camera_id * 0.05) + range * 0.03,
          ambiguity: amb,
          range_m: range,
          in_layout: true,
        });
      }
    }

    const stages = s.pipeline_stages ?? [
      {
        id: 'apriltag',
        kind: 'apriltag',
        enabled: true,
        execution_mode: 'sync',
        max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
        config: {},
      },
    ];
    const hasAprilTagStage = stages.some((st) => st.enabled && st.kind === 'apriltag');
    const effDet = resolveReplayEffectiveAprilTagDetector(s.detector, stages);
    const effMaxRangeM = effDet.max_tag_range_m ?? DEFAULT_MAX_TAG_RANGE_M;
    const effMaxReprojPx = effDet.max_reproj_error_px ?? DEFAULT_MAX_REPROJ_ERROR_PX;
    const effMaxAmb = effDet.max_single_tag_ambiguity ?? DEFAULT_MAX_SINGLE_TAG_AMBIGUITY;
    const effWarnAmb = Math.min(
      effDet.high_ambiguity_warning_threshold ?? DEFAULT_HIGH_AMBIGUITY_WARN,
      effMaxAmb,
    );
    const effRejectSingle = Boolean(effDet.reject_single_tag_poses);

    if (hasAprilTagStage) {
      for (const t of tags) {
        if (!t.valid) continue;
        if (t.range_m > effMaxRangeM) {
          t.valid = false;
          t.reject_reason = 'max_range';
        } else if (t.reprojection_error_px > effMaxReprojPx) {
          t.valid = false;
          t.reject_reason = 'reproj_error';
        }
      }
    }

    const validTags = hasAprilTagStage ? tags.filter((t) => t.valid) : [];
    const activeTags = hasAprilTagStage ? tags : [];
    const activeUnknownIds = hasAprilTagStage ? unknownTagIds : [];
    const isSingleTag = validTags.length === 1;
    const maxAmb = validTags.reduce((m, t) => Math.max(m, t.ambiguity), 0);
    const highAmbiguityWarning = hasAprilTagStage && isSingleTag && maxAmb > effWarnAmb;

    const extrinsicsOk = s.extrinsics !== null && s.extrinsics_valid !== false;
    let poseTrust: PoseTrust = 'invalid';
    let poseValid = false;
    if (!hasAprilTagStage) {
      poseTrust = 'no_apriltag';
      poseValid = false;
    } else if (!isCalibrated) {
      poseTrust = 'uncalibrated';
      poseValid = false;
    } else if (!extrinsicsOk) {
      poseTrust = 'invalid';
      poseValid = false;
    } else if (validTags.length === 0) {
      poseTrust = 'invalid';
      poseValid = false;
    } else if (isSingleTag && maxAmb > effMaxAmb) {
      poseTrust = 'high_ambiguity';
      poseValid = true;
    } else if (isSingleTag && effRejectSingle) {
      poseTrust = 'single_tag_rejected';
      poseValid = false;
    } else if (isSingleTag) {
      poseTrust = 'single_tag_low_trust';
      poseValid = true;
    } else {
      poseTrust = 'multi_tag';
      poseValid = true;
    }

    // Add tiny realistic measurement noise + any pose_disagree fault bias
    const jitterScale = poseTrust === 'multi_tag' ? 0.012 : 0.045;
    const noiseX = Math.sin(this.simTimeS * 2.7 + s.camera_id * 1.9) * jitterScale;
    const noiseY = Math.cos(this.simTimeS * 2.1 + s.camera_id * 2.3) * jitterScale;
    const noiseYaw = Math.sin(this.simTimeS * 1.6 + s.camera_id) * 0.008;

    const estX = truth.x_m + noiseX + cam.biasX;
    const estY = truth.y_m + noiseY + cam.biasY;
    const estYaw = wrapAngleRad(truth.yaw_rad + noiseYaw + cam.biasYaw);

    const stdXy =
      poseTrust === 'multi_tag'
        ? 0.025
        : poseTrust === 'single_tag_low_trust'
          ? 0.085
          : 0.22;
    const stdYaw = poseTrust === 'multi_tag' ? 0.018 : 0.095;
    const reprojRms =
      validTags.length > 0
        ? validTags.reduce((acc, t) => acc + t.reprojection_error_px, 0) / validTags.length
        : 0;

    // Render synthetic grayscale image into reusable pre-allocated buffer
    const pixels = this.ensureScratch(cam, outW * outH);
    this.renderSyntheticGray8(pixels, outW, outH, srcW, srcH, activeTags, s, isThumb);

    cam.sequence += 1;
    s.frames_captured += 1;
    s.frames_processed += 1;
    s.visible_tag_count = validTags.length;

    const captureNs = Math.round(nowMs * NS_PER_MS);
    const objects: GenericDetection[] = [];
    let depth: DepthMapResult | null = null;
    const stageResults: StageExecutionTelemetry[] = [];

    for (const st of stages) {
      if (!st.enabled) continue;
      const mode = st.execution_mode === 'async' ? 'async' : 'sync';
      const asyncLag = mode === 'async' && cam.sequence > 1 ? 1 : 0;
      const srcSeq = Math.max(1, cam.sequence - asyncLag);
      const srcCaptureNs = Math.max(0, captureNs - asyncLag * 16 * NS_PER_MS);
      const stageTargetFps =
        typeof st.target_fps === 'number' && Number.isFinite(st.target_fps) && st.target_fps > 0
          ? st.target_fps
          : 0;
      const stageActualFps =
        stageTargetFps > 0 ? Math.min(s.actual_fps, stageTargetFps) : s.actual_fps;

      if (st.kind === 'apriltag') {
        stageResults.push({
          stage_id: st.id,
          kind: st.kind,
          execution_mode: mode,
          success: true,
          error: '',
          process_us: Math.round(s.latency_ms * US_PER_MS),
          actual_fps: stageActualFps,
          source_sequence: cam.sequence,
          source_capture_ns: captureNs,
          output_count: validTags.length,
        });
      } else if (st.kind === 'ml_object') {
        const labels =
          Array.isArray(st.config.labels) && st.config.labels.length > 0
            ? (st.config.labels as string[])
            : ['gamepiece'];
        const cx = srcW * (0.48 + 0.16 * Math.sin(this.simTimeS * 0.9 + s.camera_id));
        const cy = srcH * (0.68 + 0.05 * Math.cos(this.simTimeS * 0.7));
        const bw = srcW * 0.11;
        const bh = srcH * 0.14;
        objects.push({
          kind: 2,
          id: 0,
          label: String(labels[0] ?? 'gamepiece'),
          confidence: 0.91,
          bbox_px: [cx - bw * 0.5, cy - bh * 0.5, bw, bh],
          points_px: [
            [cx, cy],
            [cx - bw * 0.25, cy - bh * 0.2],
            [cx + bw * 0.25, cy - bh * 0.2],
          ],
          metrics: {source_sequence: srcSeq},
        });
        stageResults.push({
          stage_id: st.id,
          kind: st.kind,
          execution_mode: mode,
          success: true,
          error: '',
          process_us: 3800,
          actual_fps: stageActualFps,
          source_sequence: srcSeq,
          source_capture_ns: srcCaptureNs,
          output_count: 1,
        });
      } else if (st.kind === 'color') {
        const label = typeof st.config.label === 'string' && st.config.label ? st.config.label : 'blob';
        const cx = srcW * (0.3 + 0.12 * Math.cos(this.simTimeS * 0.8));
        const cy = srcH * 0.62;
        objects.push({
          kind: 1,
          id: Number(st.config.class_id ?? 0),
          label,
          confidence: 0.86,
          bbox_px: [cx - 36, cy - 28, 72, 56],
          points_px: [[cx, cy]],
          metrics: {area_px: 2680},
        });
        stageResults.push({
          stage_id: st.id,
          kind: st.kind,
          execution_mode: mode,
          success: true,
          error: '',
          process_us: 1100,
          actual_fps: stageActualFps,
          source_sequence: srcSeq,
          source_capture_ns: srcCaptureNs,
          output_count: 1,
        });
      } else if (st.kind === 'ml_depth') {
        const genPrev = st.config.generate_preview !== false;
        const pw =
          typeof st.config.preview_width === 'number' && Number.isFinite(st.config.preview_width)
            ? Math.max(4, Math.min(128, Math.trunc(st.config.preview_width)))
            : DEFAULT_DEPTH_PREVIEW_WIDTH_PX;
        const ph =
          typeof st.config.preview_height === 'number' && Number.isFinite(st.config.preview_height)
            ? Math.max(4, Math.min(128, Math.trunc(st.config.preview_height)))
            : DEFAULT_DEPTH_PREVIEW_HEIGHT_PX;
        const grid = genPrev ? new Array<number>(pw * ph) : undefined;
        const blobU = 0.5 + 0.18 * Math.sin(this.simTimeS * 0.85 + s.camera_id);
        const blobV = 0.62;
        if (grid) {
          for (let y = 0; y < ph; y++) {
            const v = y / Math.max(1, ph - 1);
            // Perspective gradient: bottom floor nearest (~225), top ceiling farthest (~35)
            const baseNearness = 35 + v * 175;
            for (let x = 0; x < pw; x++) {
              const u = x / Math.max(1, pw - 1);
              const d2 = (u - blobU) * (u - blobU) + (v - blobV) * (v - blobV);
              const bump = Math.exp(-d2 / 0.018) * 95;
              grid[y * pw + x] = Math.max(0, Math.min(255, Math.round(baseNearness + bump)));
            }
          }
        }
        const isMetric =
          st.config.output_format === 'metric_m' || Boolean(st.config.inverse_depth_to_meters);
        const inW = typeof st.config.input_width === 'number' && st.config.input_width > 0 ? st.config.input_width : 640;
        const inH = typeof st.config.input_height === 'number' && st.config.input_height > 0 ? st.config.input_height : 640;
        let validRoi: [number, number, number, number] = [0, 0, 1, 1];
        if (st.config.resize_mode === 'letterbox' && srcW > 0 && srcH > 0) {
          const scale = Math.min(inW / srcW, inH / srcH);
          const rw = Math.max(0, Math.min(1, (srcW * scale) / inW));
          const rh = Math.max(0, Math.min(1, (srcH * scale) / inH));
          validRoi = [(1 - rw) * 0.5, (1 - rh) * 0.5, rw, rh];
        }
        depth = {
          valid: true,
          stage_id: st.id,
          runtime: typeof st.config.runtime === 'string' ? st.config.runtime : 'coreml',
          source_sequence: srcSeq,
          source_capture_ns: srcCaptureNs,
          infer_time_us: 6400,
          width: inW,
          height: inH,
          unit: isMetric ? 'm' : 'relative',
          min_value: isMetric ? 0.68 : 0.12,
          max_value: isMetric ? 6.45 : 0.96,
          center_value: isMetric ? 2.15 + 0.22 * Math.sin(this.simTimeS * 0.7) : 0.56,
          p10_value: isMetric ? 1.05 : 0.24,
          p50_value: isMetric ? 2.4 : 0.54,
          p90_value: isMetric ? 4.9 : 0.84,
          valid_roi: validRoi,
          preview_width: genPrev ? pw : 0,
          preview_height: genPrev ? ph : 0,
          ...(grid ? {preview_grid: grid} : {}),
        };
        stageResults.push({
          stage_id: st.id,
          kind: st.kind,
          execution_mode: mode,
          success: true,
          error: '',
          process_us: 6400,
          actual_fps: stageActualFps,
          source_sequence: srcSeq,
          source_capture_ns: srcCaptureNs,
          output_count: 1,
        });
      }
    }

    const result: FrameResult = {
      camera_id: s.camera_id,
      camera_name: s.name,
      sequence: cam.sequence,
      capture_ns: captureNs,
      frame_age_ms: 14 + s.camera_id * 2,
      process_us: Math.round(s.latency_ms * US_PER_MS),
      gpu_us: s.detector.backend === 'cpu' ? 0 : Math.round(s.latency_ms * 620),
      width: srcW,
      height: srcH,
      backend: s.active_backend,
      tracked_with_esm: s.detector.gpu_roi_mode === 'direct_esm',
      success: true,
      error: '',
      calibrated_for_resolution: isCalibrated,
      unknown_tag_ids: activeUnknownIds,
      is_single_tag: isSingleTag,
      pose_trust: poseTrust,
      high_ambiguity_warning: highAmbiguityWarning,
      tags: activeTags,
      objects,
      pose: {
        valid: poseValid,
        timestamp_ns: captureNs,
        x_m: estX,
        y_m: estY,
        z_m: 0,
        yaw_rad: estYaw,
        qw: Math.cos(estYaw * 0.5),
        qx: 0,
        qy: 0,
        qz: Math.sin(estYaw * 0.5),
        x_std_m: stdXy,
        y_std_m: stdXy,
        yaw_std_rad: stdYaw,
        reproj_rms_px: reprojRms,
        ambiguity_ratio: maxAmb,
        tag_count: validTags.length,
        rejected_tag_count: activeTags.length - validTags.length,
        used_imu_prior: false,
      },
      depth,
      stage_results: stageResults,
    };
    return {result, pixels};
  }

  private renderSyntheticGray8(
    buf: Uint8Array,
    w: number,
    h: number,
    srcW: number,
    srcH: number,
    tags: TagDetection[],
    camState: CameraState,
    _isThumb: boolean,
  ): void {
    // Exposure affects brightness slightly so exposure_ignored vs manual is visibly intuitive.
    const expFactor = camState.actual_controls.auto_exposure
      ? 1.05
      : Math.max(0.45, Math.min(1.4, camState.actual_controls.exposure_ms / 4.2));
    const horizon = Math.floor(h * 0.54);

    // Subtle arena wall + carpet floor grayscale background
    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      const isFloor = y >= horizon;
      const base = isFloor
        ? Math.min(240, Math.round((54 + ((y - horizon) / Math.max(1, h - horizon)) * 28) * expFactor))
        : Math.min(240, Math.round((88 + (y / Math.max(1, horizon)) * 34) * expFactor));
      buf.fill(base, rowOff, rowOff + w);
    }

    // Arena wall structural seam lines (subtle vertical/horizontal cues)
    const wallLineY = Math.floor(h * 0.26);
    if (wallLineY > 0 && wallLineY < h) {
      buf.fill(64, wallLineY * w, wallLineY * w + w);
    }
    buf.fill(44, horizon * w, horizon * w + w);

    const sx = w / Math.max(1, srcW);
    const sy = h / Math.max(1, srcH);

    // Draw each AprilTag quad with authentic black outer border + white quiet zone + bit pattern
    for (const tag of tags) {
      const c = tag.corners_px;
      if (c.length < 8) continue;
      const minX = Math.max(2, Math.floor(Math.min(c[0], c[2], c[4], c[6]) * sx) - 3);
      const maxX = Math.min(w - 3, Math.ceil(Math.max(c[0], c[2], c[4], c[6]) * sx) + 3);
      const minY = Math.max(2, Math.floor(Math.min(c[1], c[3], c[5], c[7]) * sy) - 3);
      const maxY = Math.min(h - 3, Math.ceil(Math.max(c[1], c[3], c[5], c[7]) * sy) + 3);
      const tw = maxX - minX;
      const th = maxY - minY;
      if (tw < 4 || th < 4) continue;

      // White quiet border around tag
      const white = Math.min(248, Math.round(230 * expFactor));
      const black = Math.max(12, Math.round(20 * expFactor));
      for (let y = minY; y <= maxY; y++) {
        buf.fill(white, y * w + minX, y * w + maxX + 1);
      }

      // Inner 8x8 AprilTag bit grid (1-cell black ring + deterministic 6x6 code from tag_id)
      const padX = Math.max(1, Math.floor(tw * 0.08));
      const padY = Math.max(1, Math.floor(th * 0.08));
      const ix0 = minX + padX;
      const iy0 = minY + padY;
      const iw = Math.max(2, tw - padX * 2);
      const ih = Math.max(2, th - padY * 2);

      for (let gy = 0; gy < 8; gy++) {
        const py0 = iy0 + Math.floor((gy * ih) / 8);
        const py1 = iy0 + Math.floor(((gy + 1) * ih) / 8);
        for (let gx = 0; gx < 8; gx++) {
          const isBorder = gx === 0 || gx === 7 || gy === 0 || gy === 7;
          const bitHash = ((tag.tag_id * 2654435761) ^ (gx * 73856093) ^ (gy * 19349663)) >>> 0;
          const isDark = isBorder || (bitHash & 3) !== 0;
          const val = isDark ? black : white;
          const px0 = ix0 + Math.floor((gx * iw) / 8);
          const px1 = ix0 + Math.floor(((gx + 1) * iw) / 8);
          for (let py = py0; py < py1; py++) {
            buf.fill(val, py * w + px0, py * w + px1);
          }
        }
      }
    }
  }

  private computeFusion(truth: Pose2d): FusionState {
    const perCam: PerCameraPose[] = [];
    const included: PerCameraPose[] = [];

    for (const cam of this.cams) {
      const s = cam.state;
      const res = s.latest_result;
      let valid = false;
      let include = false;
      let excludeReason: string | null = null;

      if (!s.enabled) {
        excludeReason = 'Camera disabled';
      } else if (s.quarantined) {
        valid = Boolean(res?.pose.valid);
        excludeReason = 'quarantined';
      } else if (s.os_fault !== 'none') {
        excludeReason = s.fault_message || `OS fault (${s.os_fault})`;
      } else if (
        s.status === 'disconnected' ||
        s.status === 'stale' ||
        s.frame_age_ms > STALE_FRAME_THRESHOLD_MS
      ) {
        excludeReason = `Stale / disconnected (${Math.round(s.frame_age_ms)} ms)`;
      } else if (!s.calibrated_for_resolution) {
        excludeReason = `Uncalibrated for ${s.negotiated_mode.width}x${s.negotiated_mode.height}`;
      } else if (!s.extrinsics || s.extrinsics_valid === false) {
        excludeReason = 'invalid_extrinsics';
      } else if (!res || !res.pose.valid) {
        excludeReason =
          res?.pose_trust === 'single_tag_rejected'
            ? 'Single-tag pose rejected'
            : res && res.unknown_tag_ids.length > 0
              ? 'Detected tags not in field layout'
              : 'No valid AprilTags visible';
      } else if (res.pose_trust === 'high_ambiguity') {
        valid = true;
        excludeReason = `High pose ambiguity (${res.pose.ambiguity_ratio.toFixed(2)})`;
      } else {
        valid = true;
        include = true;
      }

      const p2: Pose2d = res
        ? {x_m: res.pose.x_m, y_m: res.pose.y_m, yaw_rad: res.pose.yaw_rad}
        : {x_m: 0, y_m: 0, yaw_rad: 0};

      const entry: PerCameraPose = {
        stable_key: s.stable_key,
        name: s.name,
        valid,
        included_in_fusion: include,
        exclude_reason: excludeReason,
        pose_2d: p2,
        pose_3d: makePose3d(p2.x_m, p2.y_m, 0, p2.yaw_rad),
        tag_count: res ? res.pose.tag_count : 0,
        pose_trust: res ? res.pose_trust : 'invalid',
        ambiguity_ratio: res ? res.pose.ambiguity_ratio : 0,
        reproj_rms_px: res ? res.pose.reproj_rms_px : 0,
        frame_age_ms: s.frame_age_ms,
      };
      perCam.push(entry);
      if (include) included.push(entry);
    }

    // Compute pairwise max disagreement across included cameras
    let maxDist = 0;
    let maxYawDeg = 0;
    for (let i = 0; i < included.length; i++) {
      for (let j = i + 1; j < included.length; j++) {
        const a = included[i].pose_2d;
        const b = included[j].pose_2d;
        const d = Math.hypot(a.x_m - b.x_m, a.y_m - b.y_m);
        const dy = Math.abs(wrapAngleRad(a.yaw_rad - b.yaw_rad)) * RAD_TO_DEG;
        if (d > maxDist) maxDist = d;
        if (dy > maxYawDeg) maxYawDeg = dy;
      }
    }

    const disagreementAlert =
      included.length >= 2 &&
      (maxDist > this.disagreementThresholdM || maxYawDeg > this.disagreementThresholdDeg);

    if (included.length === 0) {
      return {
        valid: false,
        pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
        pose_3d: makePose3d(0, 0, 0, 0),
        x_std_m: 0,
        y_std_m: 0,
        yaw_std_rad: 0,
        contributing_cameras: [],
        contributing_camera_keys: [],
        per_camera_poses: perCam,
        max_disagreement_m: 0,
        max_disagreement_deg: 0,
        disagreement_threshold_m: this.disagreementThresholdM,
        disagreement_threshold_deg: this.disagreementThresholdDeg,
        disagreement_alert: false,
        fusion_hz: 0,
        fusion_compute_us: REPLAY_FUSION_COMPUTE_BASE_US,
        capture_to_fusion_ms: 0,
        truth,
      };
    }

    // Inverse-variance weighted fusion
    let wSum = 0;
    let fx = 0;
    let fy = 0;
    let sinSum = 0;
    let cosSum = 0;
    for (const p of included) {
      const camObj = this.cams.find((c) => c.state.stable_key === p.stable_key);
      const effDet = camObj
        ? resolveReplayEffectiveAprilTagDetector(
            camObj.state.detector,
            camObj.state.pipeline_stages,
          )
        : null;
      const singleWeight =
        effDet?.single_tag_trust_scale ?? DEFAULT_SINGLE_TAG_TRUST_SCALE;
      const w = p.pose_trust === 'multi_tag' ? 4.0 : 4.0 * singleWeight;
      wSum += w;
      fx += p.pose_2d.x_m * w;
      fy += p.pose_2d.y_m * w;
      sinSum += Math.sin(p.pose_2d.yaw_rad) * w;
      cosSum += Math.cos(p.pose_2d.yaw_rad) * w;
    }
    const fusedX = fx / wSum;
    const fusedY = fy / wSum;
    const fusedYaw = Math.atan2(sinSum, cosSum);
    const replayFusionHz =
      included.length * REPLAY_FUSION_RATE_PER_CAM_HZ + Math.sin(this.simTimeS * 0.8) * 1.2;
    const replayComputeUs =
      REPLAY_FUSION_COMPUTE_BASE_US +
      included.length * REPLAY_FUSION_COMPUTE_PER_CAM_US +
      Math.abs(Math.cos(this.simTimeS * 0.6)) * 6.0;
    const replayCaptureToFusionMs =
      REPLAY_CAPTURE_TO_FUSION_BASE_MS + Math.abs(Math.sin(this.simTimeS * 0.9)) * 0.6;

    return {
      valid: true,
      pose_2d: {x_m: fusedX, y_m: fusedY, yaw_rad: fusedYaw},
      pose_3d: makePose3d(fusedX, fusedY, 0, fusedYaw),
      x_std_m: disagreementAlert ? Math.max(0.18, maxDist * 0.5) : 0.021 / Math.sqrt(included.length),
      y_std_m: disagreementAlert ? Math.max(0.18, maxDist * 0.5) : 0.021 / Math.sqrt(included.length),
      yaw_std_rad: disagreementAlert ? 0.12 : 0.015 / Math.sqrt(included.length),
      contributing_cameras: included.map((p) => p.name),
      contributing_camera_keys: included.map((p) => p.stable_key),
      quarantined_cameras: this.cams
        .filter((c) => c.state.quarantined)
        .map((c) => c.state.name),
      quarantined_camera_keys: this.cams
        .filter((c) => c.state.quarantined)
        .map((c) => c.state.stable_key),
      per_camera_poses: perCam,
      max_disagreement_m: maxDist,
      max_disagreement_deg: maxYawDeg,
      disagreement_threshold_m: this.disagreementThresholdM,
      disagreement_threshold_deg: this.disagreementThresholdDeg,
      disagreement_alert: disagreementAlert,
      fusion_hz: replayFusionHz,
      fusion_compute_us: replayComputeUs,
      capture_to_fusion_ms: replayCaptureToFusionMs,
      truth,
    };
  }

  private stepSimulation(nowMs: number, forceAll: boolean): void {
    const dtMs = Math.max(1, nowMs - this.lastTickMs);
    this.lastTickMs = nowMs;
    this.simTimeS += dtMs / MS_PER_S;

    const truth = this.robotTruthAt(this.simTimeS);
    const packetsToSend: Vis2Packet[] = [];

    // Update identify countdowns & frame generation per camera
    for (const cam of this.cams) {
      const s = cam.state;
      if (s.identify_active) {
        s.identify_remaining_ms = Math.max(0, s.identify_remaining_ms - dtMs);
        if (s.identify_remaining_ms <= 0) {
          s.identify_active = false;
        }
      }
      if (s.latency_calibration?.active && cam.latencyCalStartedMs !== null) {
        const elapsedS = Math.max(0, (nowMs - cam.latencyCalStartedMs) / MS_PER_S);
        s.latency_calibration.elapsed_s = elapsedS;
        s.latency_calibration.sample_count += 1;
        s.latency_calibration.gyro_sample_count += 2;
      }

      const canProduceFrames =
        s.enabled &&
        s.os_fault === 'none' &&
        s.status !== 'disconnected' &&
        s.status !== 'fault';

      if (!canProduceFrames) {
        s.estimated_bitrate_kbps = 0;
        if (s.enabled) {
          s.frame_age_ms += dtMs;
        }
        continue;
      }

      const isPrimary =
        this.viewMode === 'detail' && this.selectedCameraKey === s.stable_key;
      // Replay synthesizes the poses and video together on each camera tick.
      const mapView = this.viewMode === 'match' || this.viewMode === 'field';
      const targetStreamFps = isPrimary || mapView
        ? Math.min(PRIMARY_MAX_STREAM_FPS, Math.max(PRIMARY_MIN_STREAM_FPS, s.stream.max_fps))
        : THUMB_STREAM_FPS;
      const intervalMs = MS_PER_S / targetStreamFps;

      if (!forceAll && nowMs - cam.lastSentMs < intervalMs - FRAME_INTERVAL_JITTER_MARGIN_MS) {
        continue;
      }
      cam.lastSentMs = nowMs;

      const outW = isPrimary
        ? Math.max(
            MIN_PRIMARY_STREAM_WIDTH_PX,
            Math.round((s.negotiated_mode.width * s.stream.scale) / STREAM_DIM_ALIGN_PX) *
              STREAM_DIM_ALIGN_PX,
          )
        : DEFAULT_THUMB_WIDTH_PX;
      const outH = isPrimary
        ? Math.max(
            MIN_PRIMARY_STREAM_HEIGHT_PX,
            Math.round((s.negotiated_mode.height * s.stream.scale) / STREAM_DIM_ALIGN_PX) *
              STREAM_DIM_ALIGN_PX,
          )
        : DEFAULT_THUMB_HEIGHT_PX;

      const {result, pixels} = this.synthesizeCameraFrame(
        cam,
        truth,
        nowMs,
        outW,
        outH,
        !isPrimary,
      );
      s.latest_result = result;
      s.frame_age_ms = result.frame_age_ms;

      // Update live calibration board detection preview while a calibration session is active
      if (s.calibration_session.active) {
        const spec = s.calibration_session.board_spec ?? DEFAULT_APRILGRID_SPEC;
        if (spec.board_type === 'checkerboard') {
          const corners = generateSyntheticCheckerboardCorners(
            spec.cols,
            spec.rows,
            result.width,
            result.height,
            this.simTimeS,
          );
          s.calibration_session.live_board_detected = corners.length === spec.cols * spec.rows;
          s.calibration_session.live_matched_tags = 0;
          s.calibration_session.live_matched_corners = corners.length;
          s.calibration_session.live_preview_corners = corners;
          s.calibration_session.live_preview_corner_ids = [];
        } else if (spec.board_type === 'charuco') {
          const preview = generateSyntheticCharucoPreview(
            spec.cols,
            spec.rows,
            result.width,
            result.height,
            this.simTimeS,
          );
          s.calibration_session.live_board_detected =
            preview.corners.length >= MIN_CHARUCO_PREVIEW_CORNERS;
          s.calibration_session.live_matched_tags = preview.matchedMarkers;
          s.calibration_session.live_matched_corners = preview.corners.length;
          s.calibration_session.live_preview_corners = preview.corners;
          s.calibration_session.live_preview_corner_ids = preview.cornerIds;
        } else if (spec.board_type === 'asymmetric_circles') {
          const centers = generateSyntheticCirclesGridCorners(
            spec.cols,
            spec.rows,
            result.width,
            result.height,
            this.simTimeS,
          );
          s.calibration_session.live_board_detected = centers.length === spec.cols * spec.rows;
          s.calibration_session.live_matched_tags = 0;
          s.calibration_session.live_matched_corners = centers.length;
          s.calibration_session.live_preview_corners = centers;
          s.calibration_session.live_preview_corner_ids = [];
        } else {
          const maxTags =
            spec.board_type === 'single_tag' ? 1 : Math.max(1, spec.cols * spec.rows);
          const matchedTags =
            spec.board_type === 'single_tag'
              ? 1
              : Math.max(
                  4,
                  Math.min(
                    maxTags,
                    Math.round(maxTags * (0.75 + 0.15 * Math.sin(this.simTimeS))),
                  ),
                );
          s.calibration_session.live_board_detected = true;
          s.calibration_session.live_matched_tags = matchedTags;
          s.calibration_session.live_matched_corners = matchedTags * 4;
          s.calibration_session.live_preview_corners = [];
          s.calibration_session.live_preview_corner_ids = [];
        }
      }

      const streamEnabled = s.stream.enabled !== false;
      if (!streamEnabled) {
        s.estimated_bitrate_kbps = 0;
        continue;
      }

      // Realistic JPEG-equivalent bitrate estimate based on resolution, FPS, and quality factor
      const qualityFactor = 0.03 + (s.stream.quality / 100) * 0.055;
      s.estimated_bitrate_kbps = Math.round(
        (outW * outH * targetStreamFps * 8 * qualityFactor) / 1000,
      );

      packetsToSend.push({
        version: 2,
        flags: isPrimary ? 0 : VIS2_FLAG_THUMB,
        isThumb: !isPrimary,
        isJpeg: false,
        width: outW,
        height: outH,
        sourceWidth: result.width,
        sourceHeight: result.height,
        pixels,
        meta: {
          stable_key: s.stable_key,
          camera_name: s.name,
          is_thumb: !isPrimary,
          is_jpeg: false,
          source_width: result.width,
          source_height: result.height,
          stream_width: outW,
          stream_height: outH,
          frame_age_ms: s.frame_age_ms,
          actual_fps: s.actual_fps,
          latency_ms: s.latency_ms,
          estimated_bitrate_kbps: s.estimated_bitrate_kbps,
          status: s.status,
          os_fault: s.os_fault,
          identify_active: s.identify_active,
          calibrated_for_resolution: s.calibrated_for_resolution,
          result,
          truth,
        },
      });
    }

    this.latestFusion = this.computeFusion(truth);

    const depthKeys = this.enabledDepthCameraKeys();
    if (depthKeys.length > 0) {
      if (this.slamCleared) {
        if (this.slamClearedPauseTicks > 0) {
          this.slamClearedPauseTicks -= 1;
        } else {
          this.slamCleared = false;
        }
      }
      if (!this.slamCleared) {
        this.slamIntegratedFrames += 1;
        if (this.latestFusion.valid) {
          const px = this.latestFusion.pose_2d.x_m;
          const py = this.latestFusion.pose_2d.y_m;
          const pyaw = this.latestFusion.pose_2d.yaw_rad;
          const lastPt = this.slamTrail[this.slamTrail.length - 1];
          const minTrailSpacingM = 0.1;
          const maxTrailPoints = 200;
          if (!lastPt || Math.hypot(px - lastPt[0], py - lastPt[1]) >= minTrailSpacingM) {
            this.slamTrail.push([px, py, pyaw]);
            if (this.slamTrail.length > maxTrailPoints) {
              this.slamTrail.shift();
            }
          }
        }
        this.slamVersion += 1;
        this.cachedSlamBundle = null;
      }
    }

    if (this.robotTransport === 'talos' && this.talos) {
      if (this.talos.connected) {
        if (this.latestFusion.valid) {
          this.talos.frames_published += 1;
          this.talos.last_publish_age_ms = DEFAULT_PUBLISH_AGE_MS;
        } else if (this.talos.last_publish_age_ms !== null) {
          this.talos.last_publish_age_ms += dtMs;
        }
      } else if (this.talos.last_publish_age_ms !== null) {
        this.talos.last_publish_age_ms += dtMs;
      }
    }

    if (this.nt4.enabled && this.nt4.connected) {
      if (this.latestFusion.valid) {
        this.nt4.frames_published += 1;
        this.nt4.publishing_active = true;
        this.nt4.last_publish_age_ms = DEFAULT_PUBLISH_AGE_MS;
      } else {
        this.nt4.last_publish_age_ms += dtMs;
        if (this.nt4.last_publish_age_ms > NT4_PUBLISH_TIMEOUT_MS) {
          this.nt4.publishing_active = false;
        }
      }
    } else {
      this.nt4.publishing_active = false;
      this.nt4.last_publish_age_ms += dtMs;
    }

    const totalBw = this.cams.reduce((acc, c) => acc + c.state.estimated_bitrate_kbps, 0);
    for (const pkt of packetsToSend) {
      pkt.meta.fusion = this.latestFusion;
      pkt.meta.total_bandwidth_kbps = totalBw;
      this.callbacks?.onPacket(pkt);
    }

    if (nowMs - this.lastSnapshotPushMs >= SNAPSHOT_PUSH_INTERVAL_MS) {
      this.lastSnapshotPushMs = nowMs;
      this.callbacks?.onSnapshot(this.buildSnapshot(nowMs));
    }
  }

  private activeFmsStreamMode(): FmsStreamActiveMode {
    if (!(this.fmsState.fms_attached && this.fmsState.enabled)) {
      return 'none';
    }
    if (this.fmsStreamPolicy === 'shed') {
      return 'shed';
    }
    if (this.fmsStreamPolicy === 'low_bw') {
      return 'low_bw';
    }
    return 'none';
  }

  private buildSnapshot(nowMs = performance.now()): AppSnapshot {
    const elapsedS = Math.max(0, (nowMs - this.startWallMs) / MS_PER_S);
    const osUptimeS = this.osUptimeOffsetS + elapsedS;
    const procUptimeS = this.procUptimeOffsetS + elapsedS;
    const totalBw = this.cams.reduce((acc, c) => acc + c.state.estimated_bitrate_kbps, 0);
    const fmsActiveMode = this.activeFmsStreamMode();

    return {
      version: '0.2.0-replay',
      gpu_available: true,
      demo_mode: true,
      replay_mode: false,
      fms_stream_policy: this.fmsStreamPolicy,
      fms_stream_mode_active: fmsActiveMode,
      stream_shed_for_fms: fmsActiveMode === 'shed',
      match_lock: this.matchLock,
      unsaved_changes: this.unsavedChanges,
      config_path: '/Users/frc/vision/config.json (Replay)',
      bandwidth_kbps: totalBw,
      bandwidth_cap_kbps: DEFAULT_BANDWIDTH_CAP_KBPS,
      radio_bandwidth_limit_kbps: FRC_VH109_RADIO_LIMIT_KBPS,
      active_fault_scenario: this.activeFault,
      active_fault_camera: this.activeFaultCamera,
      system_health: {
        os_uptime_s: osUptimeS,
        process_uptime_s: procUptimeS,
        rebooted_recently:
          osUptimeS < RECENT_OS_REBOOT_THRESHOLD_S ||
          procUptimeS < RECENT_PROCESS_RESTART_THRESHOLD_S,
        thermal_state: this.thermalState,
        cpu_pct: 21.4 + Math.sin(this.simTimeS * 0.5) * 2.1,
        process_cpu_pct: REPLAY_PROCESS_CPU_BASE_PCT + Math.cos(this.simTimeS * 0.5) * 1.4,
        load_avg_1m: REPLAY_LOAD_AVG_1M,
        memory_mb: 164.2,
      },
      field: this.field,
      robot_transport: this.robotTransport,
      nt4: {...this.nt4},
      talos: this.talos
        ? {
            ...this.talos,
            published_topics: [...this.talos.published_topics],
          }
        : null,
      clock_sync: {
        shared_clock: true,
        clock_domain: 'macOS mach_continuous_time (shared monotonic)',
        spread_ms: 1.4 + Math.abs(Math.sin(this.simTimeS * 0.7)) * 0.6,
        warning: null,
      },
      fusion: this.latestFusion,
      devices: this.cams.map((c) => ({
        id: c.state.stable_key,
        name: `${c.state.name} (${c.state.usb_port})`,
      })),
      recording: {
        output_dir: '~/.config/frc-vision/recordings',
        dir: '~/.config/frc-vision/recordings',
        frames_written: this.recordings.length,
        bytes_written: this.recordingBytes,
        max_bytes: this.recordingMaxBytes,
      },
      fms: {...this.fmsState},
      match_recording: this.buildMatchRecordingStatus(),
      ml_capabilities: {
        models_dir: this.mlCapabilities.models_dir,
        runtimes: this.mlCapabilities.runtimes.map((r) => ({
          ...r,
          supported_extensions: [...r.supported_extensions],
        })),
        compute_units: [...this.mlCapabilities.compute_units],
        models: this.mlCapabilities.models.map((m) => ({...m})),
      },
      field_3d: this.cloneField3dState(),
      asset_catalog: this.cloneAssetCatalog(),
      slam: this.getSlamBundle().summary,
      cameras: this.cams.map((c) => ({
        ...c.state,
        pipeline_stages: c.state.pipeline_stages?.map((st) => ({
          ...st,
          config: {...st.config},
        })),
        pose_capable: c.state.pose_capable,
        requested_mode: {...c.state.requested_mode},
        negotiated_mode: {...c.state.negotiated_mode},
        supported_modes: c.state.supported_modes?.map((m) => ({...m})),
        requested_controls: {...c.state.requested_controls},
        actual_controls: {...c.state.actual_controls},
        ...(c.state.latency_calibration
          ? {latency_calibration: {...c.state.latency_calibration}}
          : {}),
        capabilities: {...c.state.capabilities},
        extrinsics: c.state.extrinsics ? {...c.state.extrinsics} : null,
        ...(c.state.raw_invalid_extrinsics !== undefined
          ? {
              raw_invalid_extrinsics: c.state.raw_invalid_extrinsics
                ? {...c.state.raw_invalid_extrinsics}
                : null,
            }
          : {}),
        detector: {...c.state.detector},
        stream: {...c.state.stream},
        calibrations: {...c.state.calibrations},
        calibration_session: {
          ...c.state.calibration_session,
          coverage_grid: [...c.state.calibration_session.coverage_grid],
          scale_buckets: {...c.state.calibration_session.scale_buckets},
          samples: c.state.calibration_session.samples?.map((s) => ({...s})),
          per_view_errors_px: c.state.calibration_session.per_view_errors_px
            ? [...c.state.calibration_session.per_view_errors_px]
            : undefined,
          board_spec: c.state.calibration_session.board_spec
            ? {...c.state.calibration_session.board_spec}
            : undefined,
          live_preview_corners: c.state.calibration_session.live_preview_corners
            ? c.state.calibration_session.live_preview_corners.map(
                ([u, v]) => [u, v] as [number, number],
              )
            : undefined,
          live_preview_corner_ids: c.state.calibration_session.live_preview_corner_ids
            ? [...c.state.calibration_session.live_preview_corner_ids]
            : undefined,
        },
      })),
    };
  }

  private emitSnapshot(): AppSnapshot {
    const snap = this.buildSnapshot(performance.now());
    this.callbacks?.onSnapshot(snap);
    return snap;
  }

  async refreshState(): Promise<AppSnapshot> {
    return this.emitSnapshot();
  }

  async rescanCameras(): Promise<AppSnapshot> {
    this.assertUnlocked();
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async deleteCamera(stableKey: string): Promise<AppSnapshot> {
    this.assertUnlocked();
    const idx = this.cams.findIndex((c) => c.state.stable_key === stableKey);
    if (idx < 0) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown camera stable_key: ${stableKey}`,
        false,
      );
    }
    if (!this.cams[idx].state.persisted_offline) {
      throw new TransportError(
        HTTP_STATUS_CONFLICT,
        `Cannot remove live camera "${this.cams[idx].state.name}" — only offline persisted cameras can be deleted.`,
        false,
      );
    }
    this.cams.splice(idx, 1);
    this.unsavedChanges = true;
    return this.emitSnapshot();
  }

  async clearOfflineCameras(): Promise<AppSnapshot> {
    this.assertUnlocked();
    const remaining = this.cams.filter((c) => !c.state.persisted_offline);
    if (remaining.length !== this.cams.length) {
      this.cams.splice(0, this.cams.length, ...remaining);
      this.unsavedChanges = true;
      this.stepSimulation(performance.now(), true);
    }
    return this.emitSnapshot();
  }

  async updateCameraConfig(
    stableKey: string,
    patch: CameraConfigPatch,
  ): Promise<AppSnapshot> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    const s = cam.state;

    if (patch.name !== undefined && patch.name.trim().length > 0) {
      s.name = patch.name.trim();
    }
    if (patch.enabled !== undefined) {
      s.enabled = patch.enabled;
      if (!s.enabled) {
        s.status = 'disabled';
        s.estimated_bitrate_kbps = 0;
      } else if (s.os_fault === 'none') {
        s.status = 'ok';
        s.frame_age_ms = DEFAULT_FRAME_AGE_MS;
      }
    }
    if (patch.requested_mode) {
      s.requested_mode = {...s.requested_mode, ...patch.requested_mode};
      s.negotiated_mode = {...s.requested_mode};
      const key = `${s.negotiated_mode.width}x${s.negotiated_mode.height}`;
      const cal = s.calibrations[key];
      s.calibrated_for_resolution = Boolean(cal) && !isPoorCalibrationRecord(cal);
      s.active_calibration_key = s.calibrated_for_resolution ? key : '';
      s.mode_mismatch = false;
      s.fps_degraded = false;
      s.actual_fps = s.negotiated_mode.fps - 0.4;
      if (!s.calibrated_for_resolution && s.enabled && s.os_fault === 'none') {
        s.status = 'degraded';
        s.fault_message = `No lens calibration saved for ${key} — pose output disabled.`;
      } else if (s.enabled && s.os_fault === 'none') {
        s.status = 'ok';
        s.fault_message = '';
      }
    }
    if (patch.controls) {
      if (patch.controls.max_auto_exposure_ms !== undefined) {
        const ceiling = patch.controls.max_auto_exposure_ms;
        if (
          typeof ceiling !== 'number' ||
          !Number.isFinite(ceiling) ||
          ceiling < MIN_BLUR_CAPPED_MAX_EXPOSURE_MS ||
          ceiling > MAX_BLUR_CAPPED_MAX_EXPOSURE_MS
        ) {
          throw new TransportError(
            HTTP_STATUS_BAD_REQUEST,
            `controls.max_auto_exposure_ms must be within [${MIN_BLUR_CAPPED_MAX_EXPOSURE_MS}, ${MAX_BLUR_CAPPED_MAX_EXPOSURE_MS}] ms`,
            false,
          );
        }
      }
      const nextControls = {...s.requested_controls, ...patch.controls};
      if (nextControls.blur_capped_ae) {
        nextControls.auto_exposure = false;
        nextControls.auto_gain = false;
        nextControls.max_auto_exposure_ms =
          nextControls.max_auto_exposure_ms ?? DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS;
      }
      s.requested_controls = nextControls;
      if (s.capabilities.manual_exposure_supported) {
        const effExposure = nextControls.blur_capped_ae
          ? Math.min(
              nextControls.exposure_ms,
              nextControls.max_auto_exposure_ms ?? DEFAULT_BLUR_CAPPED_MAX_EXPOSURE_MS,
            )
          : nextControls.exposure_ms;
        s.actual_controls = {...s.requested_controls, exposure_ms: effExposure};
        s.exposure_ignored = false;
      } else {
        s.actual_controls = {
          ...s.actual_controls,
          auto_exposure: true,
          exposure_ms: 16.7,
          auto_gain: s.requested_controls.auto_gain,
          gain: s.requested_controls.gain,
          blur_capped_ae: false,
        };
        s.exposure_ignored = !s.requested_controls.auto_exposure;
      }
    }
    if (patch.detector) {
      s.detector = applyDetectorSettingsPatch(s.detector, patch.detector);
      s.active_backend = describeReplayBackend(s.detector);
    }
    if (patch.stream) {
      s.stream = {...s.stream, ...patch.stream};
    }
    if (patch.latency_offset_ms !== undefined) {
      if (
        typeof patch.latency_offset_ms !== 'number' ||
        !Number.isFinite(patch.latency_offset_ms)
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'camera.latency_offset_ms must be a finite number',
          false,
        );
      }
      s.latency_offset_ms = clampToBounds(
        patch.latency_offset_ms,
        MIN_LATENCY_OFFSET_MS,
        MAX_LATENCY_OFFSET_MS,
      );
    }
    if (patch.extrinsics) {
      const extPatch = patch.extrinsics;
      if (s.extrinsics === null || s.extrinsics_valid === false) {
        const hasX =
          typeof extPatch.x_m === 'number' &&
          Number.isFinite(extPatch.x_m) &&
          Math.abs(extPatch.x_m) <= MAX_EXTRINSIC_TRANSLATION_M;
        const hasY =
          typeof extPatch.y_m === 'number' &&
          Number.isFinite(extPatch.y_m) &&
          Math.abs(extPatch.y_m) <= MAX_EXTRINSIC_TRANSLATION_M;
        const hasZ =
          typeof extPatch.z_m === 'number' &&
          Number.isFinite(extPatch.z_m) &&
          Math.abs(extPatch.z_m) <= MAX_EXTRINSIC_TRANSLATION_M;
        const hasRoll =
          (typeof extPatch.roll_deg === 'number' && Number.isFinite(extPatch.roll_deg)) ||
          (typeof extPatch.roll_rad === 'number' && Number.isFinite(extPatch.roll_rad));
        const hasPitch =
          (typeof extPatch.pitch_deg === 'number' && Number.isFinite(extPatch.pitch_deg)) ||
          (typeof extPatch.pitch_rad === 'number' && Number.isFinite(extPatch.pitch_rad));
        const hasYaw =
          (typeof extPatch.yaw_deg === 'number' && Number.isFinite(extPatch.yaw_deg)) ||
          (typeof extPatch.yaw_rad === 'number' && Number.isFinite(extPatch.yaw_rad));
        if (!hasX || !hasY || !hasZ || !hasRoll || !hasPitch || !hasYaw) {
          throw new TransportError(
            HTTP_STATUS_BAD_REQUEST,
            'All six finite in-range extrinsics fields are required to clear an invalid mount.',
            false,
          );
        }
      }
      const base: CameraExtrinsics = s.extrinsics ?? {
        x_m: 0,
        y_m: 0,
        z_m: 0,
        roll_rad: 0,
        pitch_rad: 0,
        yaw_rad: 0,
        roll_deg: 0,
        pitch_deg: 0,
        yaw_deg: 0,
      };
      const e = {...base, ...extPatch};
      if (extPatch.roll_deg !== undefined) e.roll_rad = extPatch.roll_deg * DEG_TO_RAD;
      else if (extPatch.roll_rad !== undefined) e.roll_deg = extPatch.roll_rad * RAD_TO_DEG;
      if (extPatch.pitch_deg !== undefined) e.pitch_rad = extPatch.pitch_deg * DEG_TO_RAD;
      else if (extPatch.pitch_rad !== undefined) e.pitch_deg = extPatch.pitch_rad * RAD_TO_DEG;
      if (extPatch.yaw_deg !== undefined) e.yaw_rad = extPatch.yaw_deg * DEG_TO_RAD;
      else if (extPatch.yaw_rad !== undefined) e.yaw_deg = extPatch.yaw_rad * RAD_TO_DEG;
      s.extrinsics = e;
      s.extrinsics_valid = true;
      s.raw_invalid_extrinsics = null;
      s.extrinsics_error = undefined;
      s.quarantined = false;
      s.quarantine_reason = '';
      s.quarantine_residual_m = 0;
      s.quarantine_residual_deg = 0;
    }
    if (patch.pipeline_stages !== undefined) {
      if (Array.isArray(patch.pipeline_stages)) {
        for (const rawSt of patch.pipeline_stages) {
          if (
            rawSt &&
            typeof rawSt === 'object' &&
            rawSt.target_fps !== undefined &&
            (typeof rawSt.target_fps !== 'number' ||
              !Number.isFinite(rawSt.target_fps) ||
              rawSt.target_fps < MIN_STAGE_TARGET_FPS ||
              rawSt.target_fps > MAX_STAGE_TARGET_FPS)
          ) {
            throw new TransportError(
              HTTP_STATUS_BAD_REQUEST,
              `pipeline_stages target_fps must be within [${MIN_STAGE_TARGET_FPS}, ${MAX_STAGE_TARGET_FPS}].`,
              false,
            );
          }
          if (
            rawSt &&
            typeof rawSt === 'object' &&
            rawSt.kind === 'apriltag' &&
            rawSt.config &&
            typeof rawSt.config === 'object'
          ) {
            applyDetectorSettingsPatch(
              s.detector,
              rawSt.config as Partial<DetectorSettings>,
            );
          }
        }
      }
      const normalized = normalizePipelineStages(patch.pipeline_stages);
      if (!normalized || normalized.length === 0 || !normalized.some((st) => st.enabled)) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'pipeline_stages must include at least one enabled stage.',
          false,
        );
      }
      s.pipeline_stages = normalized;
      s.pose_capable = normalized.some((st) => st.enabled && st.kind === 'apriltag');
      if (!s.pose_capable && s.enabled && s.os_fault === 'none' && s.status === 'degraded' && !s.calibrated_for_resolution) {
        s.status = 'ok';
        s.fault_message = '';
      }
      this.slamCleared = false;
      this.slamVersion += 1;
      this.cachedSlamBundle = null;
    }

    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async identifyCamera(stableKey: string): Promise<AppSnapshot> {
    const cam = this.findCam(stableKey);
    cam.state.identify_active = true;
    cam.state.identify_remaining_ms = IDENTIFY_PULSE_DURATION_MS;
    return this.emitSnapshot();
  }

  async copyCameraSettings(
    targetKey: string,
    request: CopyFromCameraRequest,
  ): Promise<AppSnapshot> {
    this.assertUnlocked();
    const src = this.findCam(request.source_key);
    const dst = this.findCam(targetKey);
    if (request.copy_calibration && !request.confirm_calibration_warning) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Copying lens calibration between different physical cameras requires explicit confirmation (lenses vary unit-to-unit).',
        false,
      );
    }
    if (request.copy_detector) {
      dst.state.detector = {...src.state.detector};
    }
    if (request.copy_stream) {
      dst.state.stream = {...src.state.stream};
    }
    if (request.copy_controls) {
      dst.state.requested_controls = {...src.state.requested_controls};
      if (dst.state.capabilities.manual_exposure_supported) {
        dst.state.actual_controls = {...src.state.requested_controls};
      }
    }
    if (request.copy_calibration) {
      dst.state.calibrations = {};
      for (const [k, v] of Object.entries(src.state.calibrations)) {
        dst.state.calibrations[k] = {...v};
      }
      const key = `${dst.state.negotiated_mode.width}x${dst.state.negotiated_mode.height}`;
      const cal = dst.state.calibrations[key];
      dst.state.calibrated_for_resolution = Boolean(cal) && !isPoorCalibrationRecord(cal);
      dst.state.active_calibration_key = dst.state.calibrated_for_resolution ? key : '';
    }
    this.unsavedChanges = true;
    return this.emitSnapshot();
  }

  async captureSnapshot(stableKey: string): Promise<SnapshotCaptureResponse> {
    this.assertUnlocked();
    const cam = this.cams.find((c) => c.state.stable_key === stableKey) ?? this.cams[0];
    const id = `replay-${cam?.state.name ?? 'cam'}-${Date.now()}`;
    this.recordings.unshift({
      id,
      image_url: '',
      metadata: {
        camera: cam?.state.name ?? stableKey,
        tags: cam?.state.latest_result?.tags.map((t) => t.tag_id) ?? [],
        pose_trust: cam?.state.latest_result?.pose_trust ?? 'invalid',
        captured_at: new Date().toISOString(),
      },
    });
    this.recordingBytes += SNAPSHOT_ESTIMATED_BYTES;
    this.emitSnapshot();
    return {saved: true, frames_written: this.recordings.length};
  }

  async clearCameraQuarantine(stableKey: string): Promise<QuarantineClearResponse> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    cam.state.quarantined = false;
    cam.state.quarantine_reason = '';
    cam.state.quarantine_residual_m = 0;
    cam.state.quarantine_residual_deg = 0;
    this.stepSimulation(performance.now(), true);
    this.emitSnapshot();
    return {ok: true, stable_key: stableKey, quarantined: false};
  }

  async rebindCamera(
    sourceKey: string,
    targetStableKey: string,
    includeCalibrations = true,
  ): Promise<CameraRebindResponse> {
    this.assertUnlocked();
    if (typeof targetStableKey !== 'string' || targetStableKey.trim().length === 0) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'target_stable_key must be a non-empty string.',
        false,
      );
    }
    if (typeof includeCalibrations !== 'boolean') {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'include_calibrations must be a boolean.',
        false,
      );
    }
    if (targetStableKey === sourceKey) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'target_stable_key must differ from source camera key.',
        false,
      );
    }
    const srcIdx = this.cams.findIndex((c) => c.state.stable_key === sourceKey);
    const dstIdx = this.cams.findIndex((c) => c.state.stable_key === targetStableKey);
    if (srcIdx < 0 || dstIdx < 0) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Camera not found for rebind (${srcIdx < 0 ? sourceKey : targetStableKey}).`,
        false,
      );
    }
    const src = this.cams[srcIdx];
    const dst = this.cams[dstIdx];
    if (dst.state.persisted_offline) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Target camera must be a live connected camera.',
        false,
      );
    }

    const cloneCalibrations = (
      cals: Record<string, CameraCalibrationEntry>,
    ): Record<string, CameraCalibrationEntry> =>
      Object.fromEntries(
        Object.entries(cals).map(([k, v]) => [k, {...v}]),
      );

    const snapshotLogical = (s: CameraState) => ({
      name: s.name,
      enabled: s.enabled,
      requested_mode: {...s.requested_mode},
      requested_controls: {...s.requested_controls},
      actual_controls: {...s.actual_controls},
      detector: {...s.detector},
      stream: {...s.stream},
      extrinsics: s.extrinsics ? {...s.extrinsics} : null,
      extrinsics_valid: s.extrinsics_valid,
      raw_invalid_extrinsics: s.raw_invalid_extrinsics,
      extrinsics_error: s.extrinsics_error,
      latency_offset_ms: s.latency_offset_ms ?? 0,
      pipeline_stages: s.pipeline_stages
        ? s.pipeline_stages.map((st) => ({...st, config: {...st.config}}))
        : undefined,
      pose_capable: s.pose_capable,
      calibrations: cloneCalibrations(s.calibrations),
    });

    const applyLogical = (
      target: CameraState,
      logical: ReturnType<typeof snapshotLogical>,
      copyCals: boolean,
    ) => {
      target.name = logical.name;
      target.enabled = logical.enabled;
      target.requested_mode = logical.requested_mode;
      target.requested_controls = logical.requested_controls;
      target.actual_controls = logical.actual_controls;
      target.detector = logical.detector;
      target.stream = logical.stream;
      target.extrinsics = logical.extrinsics;
      target.extrinsics_valid = logical.extrinsics_valid;
      target.raw_invalid_extrinsics = logical.raw_invalid_extrinsics;
      target.extrinsics_error = logical.extrinsics_error;
      target.latency_offset_ms = logical.latency_offset_ms;
      target.pipeline_stages = logical.pipeline_stages;
      target.pose_capable = logical.pose_capable;
      if (copyCals) {
        target.calibrations = logical.calibrations;
      }
      const resKey = `${target.negotiated_mode.width}x${target.negotiated_mode.height}`;
      const cal = target.calibrations[resKey];
      const isCal = Boolean(cal) && !isPoorCalibrationRecord(cal);
      target.calibrated_for_resolution = isCal;
      target.active_calibration_key = isCal ? resKey : '';
      target.quarantined = false;
      target.quarantine_reason = '';
      target.quarantine_residual_m = 0;
      target.quarantine_residual_deg = 0;
    };

    if (src.state.persisted_offline) {
      const srcLogical = snapshotLogical(src.state);
      applyLogical(dst.state, srcLogical, includeCalibrations);
      const copiedCount = includeCalibrations
        ? Object.keys(srcLogical.calibrations).length
        : 0;
      this.cams.splice(srcIdx, 1);
      this.unsavedChanges = true;
      this.stepSimulation(performance.now(), true);
      this.emitSnapshot();
      return {
        ok: true,
        action: 'moved',
        source_stable_key: sourceKey,
        target_stable_key: targetStableKey,
        camera_name: dst.state.name,
        calibrations_copied: copiedCount,
      };
    }

    const srcLogical = snapshotLogical(src.state);
    const dstLogical = snapshotLogical(dst.state);
    applyLogical(dst.state, srcLogical, includeCalibrations);
    applyLogical(src.state, dstLogical, includeCalibrations);
    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    this.emitSnapshot();
    return {
      ok: true,
      action: 'swapped',
      source_stable_key: sourceKey,
      target_stable_key: targetStableKey,
      source_camera_name: src.state.name,
      target_camera_name: dst.state.name,
      calibrations_swapped: includeCalibrations,
    };
  }

  async setFmsStreamPolicy(
    policy: FmsStreamPolicy,
  ): Promise<FmsStreamPolicyResponse> {
    this.assertUnlocked();
    if (!isValidFmsStreamPolicy(policy)) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        `Invalid fms_stream_policy "${String(policy)}": expected "low_bw", "shed", or "normal".`,
        false,
      );
    }
    this.fmsStreamPolicy = policy;
    this.unsavedChanges = true;
    this.emitSnapshot();
    const activeMode = this.activeFmsStreamMode();
    return {
      ok: true,
      fms_stream_policy: this.fmsStreamPolicy,
      fms_stream_mode_active: activeMode,
      stream_shed_for_fms: activeMode === 'shed',
    };
  }

  async startLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationStartResponse> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    cam.latencyCalStartedMs = performance.now();
    cam.state.latency_calibration = {
      active: true,
      sample_count: 0,
      gyro_sample_count: 0,
      elapsed_s: 0,
    };
    this.emitSnapshot();
    return {ok: true, stable_key: stableKey, active: true, sample_count: 0};
  }

  async finishLatencyCalibration(
    stableKey: string,
    apply: boolean,
  ): Promise<LatencyCalibrationFinishResponse> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    const cal = cam.state.latency_calibration;
    const sampleCount = cal?.sample_count ?? 0;
    cam.latencyCalStartedMs = null;
    cam.state.latency_calibration = {
      active: false,
      sample_count: 0,
      gyro_sample_count: 0,
      elapsed_s: 0,
    };
    if (!cal?.active || sampleCount < REPLAY_LATENCY_CAL_MIN_SAMPLES) {
      this.emitSnapshot();
      return {
        ok: false,
        stable_key: stableKey,
        sample_count: sampleCount,
        peak_omega_deg_s: 0,
        r_squared: 0,
        error: `Insufficient spin samples (${sampleCount} < ${REPLAY_LATENCY_CAL_MIN_SAMPLES}); spin robot >= 30 deg/s while viewing AprilTags.`,
      };
    }
    const baseOffset = cam.state.latency_offset_ms ?? 0;
    const solved = clampToBounds(
      REPLAY_LATENCY_CAL_SOLVED_OFFSET_MS,
      MIN_LATENCY_OFFSET_MS,
      MAX_LATENCY_OFFSET_MS,
    );
    const delta = solved - baseOffset;
    if (apply) {
      cam.state.latency_offset_ms = solved;
      this.unsavedChanges = true;
    }
    this.emitSnapshot();
    return {
      ok: true,
      stable_key: stableKey,
      solved_latency_offset_ms: solved,
      delta_latency_ms: delta,
      r_squared: REPLAY_LATENCY_CAL_R_SQUARED,
      peak_omega_deg_s: REPLAY_LATENCY_CAL_PEAK_OMEGA_DEG_S,
      sample_count: sampleCount,
      applied: apply,
    };
  }

  async cancelLatencyCalibration(
    stableKey: string,
  ): Promise<LatencyCalibrationCancelResponse> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    cam.latencyCalStartedMs = null;
    cam.state.latency_calibration = {
      active: false,
      sample_count: 0,
      gyro_sample_count: 0,
      elapsed_s: 0,
    };
    this.emitSnapshot();
    return {ok: true, stable_key: stableKey, active: false};
  }

  async calibrateStart(
    stableKey: string,
    opts?: CalibrationStartRequest,
  ): Promise<AppSnapshot> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    const {boardSpec, distortionModel} = parseAndValidateCalibrationStart(opts);
    const w = cam.state.negotiated_mode.width;
    const h = cam.state.negotiated_mode.height;
    const resKey = `${w}x${h}`;
    const sess = idleCalibrationSession();
    sess.active = true;
    sess.resolution_key = resKey;
    sess.board_spec = boardSpec;
    sess.distortion_model = distortionModel;
    if (boardSpec.board_type === 'checkerboard') {
      const corners = generateSyntheticCheckerboardCorners(
        boardSpec.cols,
        boardSpec.rows,
        w,
        h,
        this.simTimeS,
      );
      sess.live_board_detected = corners.length === boardSpec.cols * boardSpec.rows;
      sess.live_matched_tags = 0;
      sess.live_matched_corners = corners.length;
      sess.live_preview_corners = corners;
      sess.live_preview_corner_ids = [];
    } else if (boardSpec.board_type === 'charuco') {
      const preview = generateSyntheticCharucoPreview(
        boardSpec.cols,
        boardSpec.rows,
        w,
        h,
        this.simTimeS,
      );
      sess.live_board_detected =
        preview.corners.length >= MIN_CHARUCO_PREVIEW_CORNERS;
      sess.live_matched_tags = preview.matchedMarkers;
      sess.live_matched_corners = preview.corners.length;
      sess.live_preview_corners = preview.corners;
      sess.live_preview_corner_ids = preview.cornerIds;
    } else if (boardSpec.board_type === 'asymmetric_circles') {
      const centers = generateSyntheticCirclesGridCorners(
        boardSpec.cols,
        boardSpec.rows,
        w,
        h,
        this.simTimeS,
      );
      sess.live_board_detected = centers.length === boardSpec.cols * boardSpec.rows;
      sess.live_matched_tags = 0;
      sess.live_matched_corners = centers.length;
      sess.live_preview_corners = centers;
      sess.live_preview_corner_ids = [];
    } else {
      const matchedTags =
        boardSpec.board_type === 'single_tag'
          ? 1
          : Math.max(4, Math.round(boardSpec.cols * boardSpec.rows * 0.8));
      sess.live_board_detected = true;
      sess.live_matched_tags = matchedTags;
      sess.live_matched_corners = matchedTags * 4;
      sess.live_preview_corners = [];
      sess.live_preview_corner_ids = [];
    }
    sess.guidance = computeCalibrationGuidance(sess);
    cam.state.calibration_session = sess;
    return this.emitSnapshot();
  }

  async calibrateCapture(stableKey: string): Promise<AppSnapshot> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    const sess = cam.state.calibration_session;
    if (!sess.active) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Calibration session is not active.', false);
    }
    // Fill lowest-count 3x3 cell deterministically so user sees live coverage progress.
    let targetCell = 0;
    let minCount = sess.coverage_grid[0];
    for (let i = 1; i < CALIBRATION_GRID_CELLS; i++) {
      if (sess.coverage_grid[i] < minCount) {
        minCount = sess.coverage_grid[i];
        targetCell = i;
      }
    }
    sess.coverage_grid[targetCell] += 1;
    sess.samples_captured += 1;
    const scaleBucket =
      sess.samples_captured % 3 === 1
        ? 'near'
        : sess.samples_captured % 3 === 2
          ? 'mid'
          : 'far';
    if (scaleBucket === 'near') sess.scale_buckets.near += 1;
    else if (scaleBucket === 'mid') sess.scale_buckets.mid += 1;
    else sess.scale_buckets.far += 1;
    const isSkewed = sess.samples_captured % 2 === 0;
    const nextSamples: CalibrationSampleEntry[] = [...(sess.samples ?? [])];
    const nextId =
      nextSamples.reduce((m, s) => Math.max(m, s.id), 0) + 1;
    nextSamples.push({
      id: nextId,
      cell_row: Math.floor(targetCell / CALIBRATION_GRID_DIM),
      cell_col: targetCell % CALIBRATION_GRID_DIM,
      scale_bucket: scaleBucket,
      skewed: isSkewed,
      reproj_error_px: -1,
    });
    sess.samples = nextSamples;
    sess.skew_diversity_ok =
      nextSamples.filter((s) => s.skewed).length >= MIN_SKEWED_SAMPLES &&
      sess.samples_captured >= CALIBRATION_GRID_CELLS;
    const allCellsCovered = sess.coverage_grid.every((c) => c >= 1);
    sess.ready_to_solve =
      allCellsCovered &&
      sess.samples_captured >= sess.min_samples &&
      sess.scale_buckets.near >= MIN_SCALE_BUCKET_SAMPLES &&
      sess.scale_buckets.far >= MIN_SCALE_BUCKET_SAMPLES &&
      sess.skew_diversity_ok;
    sess.guidance = computeCalibrationGuidance(sess);
    sess.error = null;
    return this.emitSnapshot();
  }

  async calibrateSolve(stableKey: string): Promise<AppSnapshot> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    const sess = cam.state.calibration_session;
    if (!sess.active || sess.samples_captured < MIN_SOLVE_SAMPLES) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        `Capture at least ${MIN_SOLVE_SAMPLES} calibration frames across the image before solving.`,
        false,
      );
    }
    const w = cam.state.negotiated_mode.width;
    const h = cam.state.negotiated_mode.height;
    const resKey = `${w}x${h}`;
    const reproj = sess.ready_to_solve ? 0.24 : 0.62;
    const heldOut = sess.ready_to_solve ? 0.29 : 0.74;
    const maxCornerUnc = sess.ready_to_solve ? 0.45 : 1.35;
    const fxUnc = sess.ready_to_solve ? 1.6 : 4.4;
    const fyUnc = sess.ready_to_solve ? 1.58 : 4.35;
    const cxUnc = sess.ready_to_solve ? 0.88 : 2.1;
    const cyUnc = sess.ready_to_solve ? 0.84 : 1.95;
    const quality: CalibrationQuality =
      reproj < GOOD_CALIBRATION_RMS_PX
        ? 'Good'
        : reproj < POOR_CALIBRATION_RMS_PX
          ? 'Fair'
          : 'Poor';
    cam.state.calibrations[resKey] = {
      width: w,
      height: h,
      distortion_model: sess.distortion_model ?? 'brown_conrady',
      fx: w * 0.644,
      fy: w * 0.643,
      cx: w * 0.5,
      cy: h * 0.5,
      reproj_error_px: reproj,
      held_out_reproj_error_px: heldOut,
      max_corner_uncertainty_px: maxCornerUnc,
      fx_uncertainty_px: fxUnc,
      fy_uncertainty_px: fyUnc,
      cx_uncertainty_px: cxUnc,
      cy_uncertainty_px: cyUnc,
      quality_label: quality,
      timestamp_iso: new Date().toISOString(),
    };
    cam.state.calibrated_for_resolution = true;
    cam.state.active_calibration_key = resKey;
    if (cam.state.os_fault === 'none' && cam.state.enabled) {
      cam.state.status = 'ok';
      cam.state.fault_message = '';
    }
    if (sess.samples) {
      sess.samples = sess.samples.map((s, idx) => ({
        ...s,
        reproj_error_px: Number((reproj * (0.82 + (idx % 4) * 0.12)).toFixed(3)),
      }));
      sess.per_view_errors_px = sess.samples.map((s) => s.reproj_error_px);
    }
    sess.active = false;
    sess.live_preview_corners = [];
    sess.live_preview_corner_ids = [];
    sess.last_reproj_error_px = reproj;
    sess.held_out_reproj_error_px = heldOut;
    sess.max_corner_uncertainty_px = maxCornerUnc;
    sess.fx_uncertainty_px = fxUnc;
    sess.fy_uncertainty_px = fyUnc;
    sess.cx_uncertainty_px = cxUnc;
    sess.cy_uncertainty_px = cyUnc;
    sess.last_quality_label = quality;
    sess.applied_to_config = true;
    sess.guidance = `Calibration saved for ${resKey}: ${reproj.toFixed(2)} px RMS (${quality}).`;
    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async calibrateCancel(stableKey: string): Promise<AppSnapshot> {
    this.assertUnlocked();
    const cam = this.findCam(stableKey);
    cam.state.calibration_session = idleCalibrationSession();
    return this.emitSnapshot();
  }

  async deleteCalibrationSample(
    cameraKey: string,
    sampleId: number,
  ): Promise<DeleteCalibrationSampleResponse> {
    this.assertUnlocked();
    const cam = this.findCam(cameraKey);
    const sess = cam.state.calibration_session;
    const samples = sess.samples ?? [];
    const idx = samples.findIndex((s) => s.id === sampleId);
    if (idx < 0) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Calibration sample #${sampleId} not found.`,
        false,
      );
    }
    const nextSamples = samples.filter((s) => s.id !== sampleId);
    const grid = new Array<number>(CALIBRATION_GRID_CELLS).fill(0);
    const buckets = {near: 0, mid: 0, far: 0};
    let skewedCount = 0;
    for (const s of nextSamples) {
      const cell = Math.max(
        0,
        Math.min(CALIBRATION_GRID_CELLS - 1, s.cell_row * CALIBRATION_GRID_DIM + s.cell_col),
      );
      grid[cell] += 1;
      if (s.scale_bucket === 'near') buckets.near += 1;
      else if (s.scale_bucket === 'mid') buckets.mid += 1;
      else buckets.far += 1;
      if (s.skewed) skewedCount += 1;
    }
    sess.samples = nextSamples;
    sess.samples_captured = nextSamples.length;
    sess.coverage_grid = grid;
    sess.scale_buckets = buckets;
    sess.skew_diversity_ok =
      skewedCount >= MIN_SKEWED_SAMPLES && nextSamples.length >= CALIBRATION_GRID_CELLS;
    sess.ready_to_solve =
      grid.every((c) => c >= 1) &&
      nextSamples.length >= sess.min_samples &&
      buckets.near >= MIN_SCALE_BUCKET_SAMPLES &&
      buckets.far >= MIN_SCALE_BUCKET_SAMPLES &&
      sess.skew_diversity_ok;
    sess.guidance = computeCalibrationGuidance(sess);
    this.emitSnapshot();
    return {
      ok: true,
      calibration: {
        ...sess,
        coverage_grid: [...sess.coverage_grid],
        scale_buckets: {...sess.scale_buckets},
        samples: nextSamples.map((s) => ({...s})),
        board_spec: sess.board_spec ? {...sess.board_spec} : undefined,
        live_preview_corners: sess.live_preview_corners
          ? sess.live_preview_corners.map(([u, v]) => [u, v] as [number, number])
          : undefined,
        live_preview_corner_ids: sess.live_preview_corner_ids
          ? [...sess.live_preview_corner_ids]
          : undefined,
      },
    };
  }

  async exportCalibrationJson(
    cameraKey: string,
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ): Promise<Record<string, unknown>> {
    const cam = this.findCam(cameraKey);
    const key =
      width !== undefined && height !== undefined
        ? `${Math.round(width)}x${Math.round(height)}`
        : cam.state.active_calibration_key || Object.keys(cam.state.calibrations)[0] || '';
    const rec = cam.state.calibrations[key];
    if (!rec) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `No calibration stored for ${cam.state.name} (${key || 'any resolution'}).`,
        false,
      );
    }
    const dist =
      rec.distortion_model === 'kannala_brandt' ? [0, 0, 0, 0] : [0, 0, 0, 0, 0];
    const mat = [rec.fx, 0, rec.cx, 0, rec.fy, rec.cy, 0, 0, 1];
    if (format === 'photonvision') {
      return {
        resolution: {width: rec.width, height: rec.height},
        cameraIntrinsics: {rows: 3, cols: 3, type: 6, data: mat},
        distCoeffs: {rows: 1, cols: dist.length, type: 6, data: dist},
        calRMSE: rec.reproj_error_px,
        lensModel:
          rec.distortion_model === 'kannala_brandt'
            ? 'LENSMODEL_OPENCV_FISHEYE'
            : 'LENSMODEL_OPENCV',
      };
    }
    return {
      image_width: rec.width,
      image_height: rec.height,
      camera_matrix: {rows: 3, cols: 3, data: mat},
      dist_coeffs: {rows: 1, cols: dist.length, data: dist},
      distortion_model: rec.distortion_model,
    };
  }

  async importCalibrationJson(
    cameraKey: string,
    format: CalibrationImportFormat,
    data: unknown,
  ): Promise<ImportCalibrationResponse> {
    this.assertUnlocked();
    const cam = this.findCam(cameraKey);
    const {resKey, record, qualityWarning} = parseAndValidateCalibrationImport(
      format,
      data,
    );
    cam.state.calibrations[resKey] = record;
    const activeKey = `${cam.state.negotiated_mode.width}x${cam.state.negotiated_mode.height}`;
    if (resKey === activeKey) {
      cam.state.calibrated_for_resolution = !isPoorCalibrationRecord(record);
      cam.state.active_calibration_key = cam.state.calibrated_for_resolution ? resKey : '';
      if (cam.state.calibrated_for_resolution && cam.state.os_fault === 'none' && cam.state.enabled) {
        cam.state.status = 'ok';
        cam.state.fault_message = '';
      }
    }
    // Live vision_server immediately persists config on /calibrate/import, clearing unsaved_changes.
    this.unsavedChanges = false;
    this.stepSimulation(performance.now(), true);
    this.emitSnapshot();
    return {
      ok: true,
      resolution: resKey,
      calibration_record: record,
      ...(qualityWarning ? {quality_warning: qualityWarning} : {}),
    };
  }

  async saveConfig(): Promise<AppSnapshot> {
    this.assertUnlocked();
    this.unsavedChanges = false;
    return this.emitSnapshot();
  }

  async exportConfig(): Promise<Record<string, unknown>> {
    return {
      schema_version: 1,
      match_lock: this.matchLock,
      fms_stream_policy: this.fmsStreamPolicy,
      disagreement_threshold_m: this.disagreementThresholdM,
      disagreement_threshold_deg: this.disagreementThresholdDeg,
      field_layout_path: '',
      nt4: {
        enabled: this.nt4.enabled,
        server_host: this.nt4.server_host,
        server_port: this.nt4.server_port,
        team_number: this.nt4.team_number,
        table_prefix: this.nt4.table_prefix,
        publish_detections_json: this.nt4.publish_detections_json,
        use_imu_prior: this.nt4.use_imu_prior,
        gyro_rotation2d_topic: this.nt4.gyro_rotation2d_topic,
        sim_robot_pose_topic: this.nt4.sim_robot_pose_topic,
      },
      cameras: Object.fromEntries(
        this.cams.map((c) => [
          c.state.stable_key,
          {
            stable_key: c.state.stable_key,
            name: c.state.name,
            usb_port: c.state.usb_port,
            enabled: c.state.enabled,
            requested_mode: c.state.requested_mode,
            controls: c.state.requested_controls,
            detector: c.state.detector,
            stream: c.state.stream,
            extrinsics: c.state.extrinsics ? {...c.state.extrinsics} : null,
            latency_offset_ms: c.state.latency_offset_ms ?? 0,
            pipeline_stages: c.state.pipeline_stages,
            calibrations: c.state.calibrations,
          },
        ]),
      ),
    };
  }

  async importConfig(config: Record<string, unknown>): Promise<AppSnapshot> {
    this.assertUnlocked();
    if (!config || typeof config !== 'object' || Array.isArray(config)) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, 'Invalid configuration JSON object.', false);
    }
    if (typeof config.match_lock === 'boolean') {
      this.matchLock = config.match_lock;
    }
    if (config.fms_stream_policy !== undefined) {
      if (!isValidFmsStreamPolicy(config.fms_stream_policy)) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'Invalid fms_stream_policy in config JSON: expected "low_bw", "shed", or "normal".',
          false,
        );
      }
      this.fmsStreamPolicy = config.fms_stream_policy;
    }
    if (config.disagreement_threshold_m !== undefined) {
      if (
        typeof config.disagreement_threshold_m !== 'number' ||
        !Number.isFinite(config.disagreement_threshold_m)
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'disagreement_threshold_m must be a finite number.',
          false,
        );
      }
      this.disagreementThresholdM = clampToBounds(
        config.disagreement_threshold_m,
        MIN_DISAGREEMENT_THRESHOLD_M,
        MAX_DISAGREEMENT_THRESHOLD_M,
      );
    }
    if (config.disagreement_threshold_deg !== undefined) {
      if (
        typeof config.disagreement_threshold_deg !== 'number' ||
        !Number.isFinite(config.disagreement_threshold_deg)
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'disagreement_threshold_deg must be a finite number.',
          false,
        );
      }
      this.disagreementThresholdDeg = clampToBounds(
        config.disagreement_threshold_deg,
        MIN_DISAGREEMENT_THRESHOLD_DEG,
        MAX_DISAGREEMENT_THRESHOLD_DEG,
      );
    }
    if (config.nt4 && typeof config.nt4 === 'object' && !Array.isArray(config.nt4)) {
      const n = config.nt4 as Partial<Nt4ConfigPatch>;
      if (n.team_number !== undefined) {
        const teamNum = Number(n.team_number);
        if (!Number.isInteger(teamNum) || teamNum < 0 || teamNum > MAX_FRC_TEAM_NUMBER) {
          throw new TransportError(
            HTTP_STATUS_BAD_REQUEST,
            `nt4.team_number must be an integer in 0..${MAX_FRC_TEAM_NUMBER}.`,
            false,
          );
        }
        this.nt4.team_number = teamNum;
      }
      if (n.server_port !== undefined) {
        const portNum = Number(n.server_port);
        if (!Number.isInteger(portNum) || portNum < MIN_TCP_PORT || portNum > MAX_TCP_PORT) {
          throw new TransportError(
            HTTP_STATUS_BAD_REQUEST,
            `nt4.server_port must be an integer in ${MIN_TCP_PORT}..${MAX_TCP_PORT}.`,
            false,
          );
        }
        this.nt4.server_port = portNum;
      }
      if (n.enabled !== undefined) this.nt4.enabled = Boolean(n.enabled);
      if (n.server_host !== undefined) this.nt4.server_host = String(n.server_host);
      if (n.table_prefix !== undefined) this.nt4.table_prefix = String(n.table_prefix);
      if (n.publish_detections_json !== undefined) {
        this.nt4.publish_detections_json = Boolean(n.publish_detections_json);
      }
      if (n.use_imu_prior !== undefined) {
        this.nt4.use_imu_prior = Boolean(n.use_imu_prior);
      }
      if (n.gyro_rotation2d_topic !== undefined) {
        this.nt4.gyro_rotation2d_topic = String(n.gyro_rotation2d_topic);
      }
      if (n.sim_robot_pose_topic !== undefined) {
        const topic = String(n.sim_robot_pose_topic);
        if (!isValidOptionalNtTopic(topic)) {
          throw new TransportError(
            HTTP_STATUS_BAD_REQUEST,
            'nt4.sim_robot_pose_topic must be empty or a non-blank topic without leading/trailing whitespace or control characters.',
            false,
          );
        }
        this.nt4.sim_robot_pose_topic = topic;
      }
      this.nt4.resolved_address = resolveNt4Address(
        this.nt4.team_number,
        this.nt4.server_host,
        this.nt4.server_port,
      );
    }
    if (config.cameras && typeof config.cameras === 'object') {
      const camMap = config.cameras as Record<string, Record<string, unknown>>;
      for (const cam of this.cams) {
        const imported = camMap[cam.state.stable_key];
        if (!imported) continue;
        if (typeof imported.name === 'string') cam.state.name = imported.name;
        if (typeof imported.enabled === 'boolean') cam.state.enabled = imported.enabled;
        if (imported.detector && typeof imported.detector === 'object') {
          cam.state.detector = applyDetectorSettingsPatch(
            cam.state.detector,
            imported.detector as Partial<DetectorSettings>,
          );
          cam.state.active_backend = describeReplayBackend(cam.state.detector);
        }
        if (imported.stream && typeof imported.stream === 'object') {
          cam.state.stream = {
            ...cam.state.stream,
            ...(imported.stream as Partial<CameraState['stream']>),
          };
        }
        if (
          typeof imported.latency_offset_ms === 'number' &&
          Number.isFinite(imported.latency_offset_ms)
        ) {
          cam.state.latency_offset_ms = clampToBounds(
            imported.latency_offset_ms,
            MIN_LATENCY_OFFSET_MS,
            MAX_LATENCY_OFFSET_MS,
          );
        }
        if (imported.extrinsics === null) {
          cam.state.extrinsics = null;
          cam.state.extrinsics_valid = false;
        } else if (imported.extrinsics && typeof imported.extrinsics === 'object') {
          const imp = imported.extrinsics as Partial<CameraExtrinsics>;
          const base: CameraExtrinsics = cam.state.extrinsics ?? {
            x_m: 0,
            y_m: 0,
            z_m: 0,
            roll_rad: 0,
            pitch_rad: 0,
            yaw_rad: 0,
            roll_deg: 0,
            pitch_deg: 0,
            yaw_deg: 0,
          };
          const e = {...base, ...imp};
          if (imp.roll_deg !== undefined && imp.roll_rad === undefined) e.roll_rad = imp.roll_deg * DEG_TO_RAD;
          else if (imp.roll_rad !== undefined && imp.roll_deg === undefined) e.roll_deg = imp.roll_rad * RAD_TO_DEG;
          if (imp.pitch_deg !== undefined && imp.pitch_rad === undefined) e.pitch_rad = imp.pitch_deg * DEG_TO_RAD;
          else if (imp.pitch_rad !== undefined && imp.pitch_deg === undefined) e.pitch_deg = imp.pitch_rad * RAD_TO_DEG;
          if (imp.yaw_deg !== undefined && imp.yaw_rad === undefined) e.yaw_rad = imp.yaw_deg * DEG_TO_RAD;
          else if (imp.yaw_rad !== undefined && imp.yaw_deg === undefined) e.yaw_deg = imp.yaw_rad * RAD_TO_DEG;
          if (
            ![
              e.x_m,
              e.y_m,
              e.z_m,
              e.roll_rad,
              e.pitch_rad,
              e.yaw_rad,
              e.roll_deg,
              e.pitch_deg,
              e.yaw_deg,
            ].every((v) => typeof v === 'number' && Number.isFinite(v))
          ) {
            throw new TransportError(
              HTTP_STATUS_BAD_REQUEST,
              `Camera ${cam.state.stable_key} extrinsics must contain finite numbers.`,
              false,
            );
          }
          cam.state.extrinsics = e;
          cam.state.extrinsics_valid = true;
          cam.state.raw_invalid_extrinsics = null;
          cam.state.extrinsics_error = undefined;
        }
        if (imported.pipeline_stages !== undefined) {
          const normalized = normalizePipelineStages(imported.pipeline_stages);
          if (normalized && normalized.some((st) => st.enabled)) {
            cam.state.pipeline_stages = normalized;
            cam.state.pose_capable = normalized.some(
              (st) => st.enabled && st.kind === 'apriltag',
            );
          }
        }
        if (imported.calibrations && typeof imported.calibrations === 'object') {
          cam.state.calibrations = {
            ...(imported.calibrations as Record<string, CameraCalibrationEntry>),
          };
        }
      }
    }
    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async setMatchLock(
    locked: boolean,
    _opts?: {unlockToken?: string; confirm?: boolean},
  ): Promise<AppSnapshot> {
    this.matchLock = locked;
    return this.emitSnapshot();
  }

  async updateNt4(patch: Nt4ConfigPatch): Promise<AppSnapshot> {
    this.assertUnlocked();
    if (patch.team_number !== undefined) {
      if (
        typeof patch.team_number !== 'number' ||
        !Number.isInteger(patch.team_number) ||
        patch.team_number < 0 ||
        patch.team_number > MAX_FRC_TEAM_NUMBER
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          `team_number must be an integer in 0..${MAX_FRC_TEAM_NUMBER}.`,
          false,
        );
      }
    }
    if (patch.server_port !== undefined) {
      if (
        typeof patch.server_port !== 'number' ||
        !Number.isInteger(patch.server_port) ||
        patch.server_port < MIN_TCP_PORT ||
        patch.server_port > MAX_TCP_PORT
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          `server_port must be an integer in ${MIN_TCP_PORT}..${MAX_TCP_PORT}.`,
          false,
        );
      }
    }
    if (patch.enabled !== undefined) this.nt4.enabled = patch.enabled;
    if (patch.server_host !== undefined) {
      this.nt4.server_host = patch.server_host;
    } else if (
      patch.team_number !== undefined &&
      patch.team_number > 0 &&
      isDefaultLoopbackHost(this.nt4.server_host)
    ) {
      // Clear default loopback host on team-only patches so team_number resolves to 10.TE.AM.2
      // (mirrors server/vision_server.cc POST /api/nt4 behavior).
      this.nt4.server_host = '';
    }
    if (patch.server_port !== undefined) this.nt4.server_port = patch.server_port;
    if (patch.team_number !== undefined) this.nt4.team_number = patch.team_number;
    if (patch.table_prefix !== undefined) this.nt4.table_prefix = patch.table_prefix;
    if (patch.publish_detections_json !== undefined) {
      this.nt4.publish_detections_json = patch.publish_detections_json;
    }
    if (patch.use_imu_prior !== undefined) {
      this.nt4.use_imu_prior = patch.use_imu_prior;
    }
    if (patch.gyro_rotation2d_topic !== undefined) {
      this.nt4.gyro_rotation2d_topic = patch.gyro_rotation2d_topic;
    }
    if (patch.sim_robot_pose_topic !== undefined) {
      const topic = patch.sim_robot_pose_topic;
      if (!isValidOptionalNtTopic(topic)) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'sim_robot_pose_topic must be empty (for default) or a non-blank topic without leading/trailing whitespace or control characters.',
          false,
        );
      }
      this.nt4.sim_robot_pose_topic = topic;
    }
    this.nt4.resolved_address = resolveNt4Address(
      this.nt4.team_number,
      this.nt4.server_host,
      this.nt4.server_port,
    );
    if (!this.nt4.enabled) {
      this.nt4.connected = false;
      this.nt4.clock_synced = false;
      this.nt4.publishing_active = false;
      this.nt4.warning = 'NetworkTables 4 publishing is disabled.';
    } else if (this.nt4.team_number === WRONG_TEAM_FAULT_NUMBER && !this.nt4.server_host) {
      this.nt4.connected = false;
      this.nt4.clock_synced = false;
      this.nt4.publishing_active = false;
      this.nt4.warning = `No NT4 server answered at ${this.nt4.resolved_address} (Team ${this.nt4.team_number}).`;
    } else {
      this.nt4.connected = true;
      this.nt4.clock_synced = true;
      this.nt4.publishing_active = this.latestFusion.valid;
      this.nt4.warning = null;
    }
    this.unsavedChanges = true;
    return this.emitSnapshot();
  }

  async updateTalos(patch: TalosConfigPatch): Promise<AppSnapshot> {
    this.assertUnlocked();
    if (this.talos) {
      this.talos.use_imu_prior = Boolean(patch.use_imu_prior);
    }
    this.unsavedChanges = true;
    return this.emitSnapshot();
  }

  async updateFusion(patch: FusionConfigPatch): Promise<AppSnapshot> {
    this.assertUnlocked();
    if (patch.disagreement_threshold_m !== undefined) {
      if (
        typeof patch.disagreement_threshold_m !== 'number' ||
        !Number.isFinite(patch.disagreement_threshold_m)
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'disagreement_threshold_m must be finite',
          false,
        );
      }
      this.disagreementThresholdM = clampToBounds(
        patch.disagreement_threshold_m,
        MIN_DISAGREEMENT_THRESHOLD_M,
        MAX_DISAGREEMENT_THRESHOLD_M,
      );
    }
    if (patch.disagreement_threshold_deg !== undefined) {
      if (
        typeof patch.disagreement_threshold_deg !== 'number' ||
        !Number.isFinite(patch.disagreement_threshold_deg)
      ) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          'disagreement_threshold_deg must be finite',
          false,
        );
      }
      this.disagreementThresholdDeg = clampToBounds(
        patch.disagreement_threshold_deg,
        MIN_DISAGREEMENT_THRESHOLD_DEG,
        MAX_DISAGREEMENT_THRESHOLD_DEG,
      );
    }
    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async setFieldLayout(request: FieldLayoutRequest): Promise<AppSnapshot> {
    this.assertUnlocked();
    if ('preset' in request) {
      if (request.preset === 'demo-arena') {
        this.field = FIELD_DEMO_ARENA;
      } else if (request.preset === '2026-rebuilt-andymark') {
        this.field = FIELD_2026_REBUILT_ANDYMARK;
      } else {
        this.field = FIELD_2026_REBUILT;
      }
    } else {
      try {
        this.field = parseUploadedLayout(request.json, request.name);
      } catch (err) {
        throw new TransportError(
          HTTP_STATUS_BAD_REQUEST,
          err instanceof Error ? err.message : 'Invalid field layout JSON',
          false,
        );
      }
    }
    if (this.activeFault === 'wrong_layout') {
      this.activeFault = 'none';
    }
    this.unsavedChanges = true;
    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  private resetAllFaults(): void {
    this.activeFault = 'none';
    this.activeFaultCamera = null;
    this.osUptimeOffsetS = STEADY_OS_UPTIME_OFFSET_S;
    this.procUptimeOffsetS = STEADY_PROCESS_UPTIME_OFFSET_S;
    this.thermalState = 'Nominal';
    this.nt4.enabled = true;
    this.nt4.team_number = DEFAULT_REPLAY_TEAM_NUMBER;
    this.nt4.server_host = '';
    this.nt4.server_port = DEFAULT_NT4_PORT;
    this.nt4.resolved_address = resolveNt4Address(
      DEFAULT_REPLAY_TEAM_NUMBER,
      '',
      DEFAULT_NT4_PORT,
    );
    this.nt4.connected = true;
    this.nt4.clock_synced = true;
    this.nt4.publishing_active = true;
    this.nt4.last_publish_age_ms = DEFAULT_PUBLISH_AGE_MS;
    this.nt4.warning = null;

    for (const cam of this.cams) {
      const s = cam.state;
      cam.biasX = 0;
      cam.biasY = 0;
      cam.biasYaw = 0;
      s.usb_port = cam.defaultUsbPort;
      s.persisted_offline = false;
      s.port_swapped = false;
      s.os_fault = 'none';
      s.fault_message = '';
      s.status = s.enabled ? 'ok' : 'disabled';
      s.requested_mode = {
        width: DEFAULT_STREAM_WIDTH_PX,
        height: DEFAULT_STREAM_HEIGHT_PX,
        fps: 60,
        format: 'Gray8',
      };
      s.negotiated_mode = {
        width: DEFAULT_STREAM_WIDTH_PX,
        height: DEFAULT_STREAM_HEIGHT_PX,
        fps: 60,
        format: 'Gray8',
      };
      s.mode_mismatch = false;
      s.fps_degraded = false;
      s.actual_fps = 59.6;
      s.frame_age_ms = DEFAULT_FRAME_AGE_MS;
      s.capabilities = {
        manual_exposure_supported: true,
        manual_gain_supported: true,
        min_exposure_ms: 0.1,
        max_exposure_ms: 100,
        min_gain: 0,
        max_gain: 100,
        notice: '',
      };
      s.requested_controls = {
        auto_exposure: false,
        exposure_ms: 4.0,
        auto_gain: false,
        gain: 12,
      };
      s.actual_controls = {...s.requested_controls};
      s.exposure_ignored = false;
      s.gain_ignored = false;
      const cal1280 = s.calibrations['1280x720'];
      s.calibrated_for_resolution = Boolean(cal1280) && !isPoorCalibrationRecord(cal1280);
      s.active_calibration_key = s.calibrated_for_resolution ? '1280x720' : '';
    }
  }

  async triggerFaultScenario(
    scenario: FaultScenarioId,
    cameraKey?: string,
  ): Promise<AppSnapshot> {
    this.assertUnlocked();
    this.resetAllFaults();
    this.activeFault = scenario;
    const targetKey =
      cameraKey || this.selectedCameraKey || this.cams[0].state.stable_key;
    const target = this.cams.find((c) => c.state.stable_key === targetKey) ?? this.cams[0];
    this.activeFaultCamera = target.state.stable_key;

    switch (scenario) {
      case 'none':
        this.activeFaultCamera = null;
        break;

      case 'unplug':
        target.state.status = 'disconnected';
        target.state.os_fault = 'bus_dropped';
        target.state.actual_fps = 0;
        target.state.estimated_bitrate_kbps = 0;
        target.state.frame_age_ms = 850;
        target.state.fault_message = `Camera "${target.state.name}" unplugged / USB bus drop on ${target.state.usb_port}.`;
        break;

      case 'swap_ports': {
        this.activeFaultCamera = null;
        if (this.cams.length >= 2) {
          const a = this.cams[0];
          const b = this.cams[1];
          a.state.usb_port = b.defaultUsbPort;
          b.state.usb_port = a.defaultUsbPort;
          a.state.port_swapped = true;
          b.state.port_swapped = true;
          a.state.status = 'degraded';
          b.state.status = 'degraded';
          a.state.fault_message = `USB port changed (${a.defaultUsbPort} → ${a.state.usb_port}). Identity & calibration stayed bound to stable key ${a.state.stable_key}.`;
          b.state.fault_message = `USB port changed (${b.defaultUsbPort} → ${b.state.usb_port}). Identity & calibration stayed bound to stable key ${b.state.stable_key}.`;
        }
        break;
      }

      case 'half_fps':
        target.state.requested_mode = {width: 1280, height: 720, fps: 60, format: 'Gray8'};
        target.state.negotiated_mode = {width: 1280, height: 720, fps: 30, format: 'Yuyv'};
        target.state.actual_fps = 28.4;
        target.state.mode_mismatch = true;
        target.state.fps_degraded = true;
        target.state.status = 'degraded';
        target.state.fault_message =
          'Camera delivering 28.4 FPS (half of requested 60 FPS) — negotiated YUYV @ 30 FPS due to USB bandwidth or auto-exposure.';
        break;

      case 'ignore_exposure':
        target.state.capabilities = {
          manual_exposure_supported: false,
          manual_gain_supported: true,
          min_exposure_ms: 0.1,
          max_exposure_ms: 100,
          min_gain: 0,
          max_gain: 100,
          notice:
            'macOS AVFoundation UVC driver does not expose manual exposure duration for this webcam.',
        };
        target.state.requested_controls = {
          auto_exposure: false,
          exposure_ms: 2.5,
          auto_gain: false,
          gain: 12,
        };
        target.state.actual_controls = {
          auto_exposure: true,
          exposure_ms: 16.7,
          auto_gain: false,
          gain: 12,
        };
        target.state.exposure_ignored = true;
        target.state.status = 'degraded';
        target.state.fault_message =
          'Manual exposure (2.5 ms) is ignored by AVFoundation — camera is running auto-exposure (16.7 ms).';
        break;

      case 'permission_denied':
        target.state.status = 'fault';
        target.state.os_fault = 'permission_denied';
        target.state.actual_fps = 0;
        target.state.estimated_bitrate_kbps = 0;
        target.state.frame_age_ms = 1200;
        target.state.fault_message =
          'macOS Camera Permission Denied — open System Settings > Privacy & Security > Camera and enable vision_server.';
        break;

      case 'device_in_use':
        target.state.status = 'fault';
        target.state.os_fault = 'device_in_use';
        target.state.actual_fps = 0;
        target.state.estimated_bitrate_kbps = 0;
        target.state.frame_age_ms = 1200;
        target.state.fault_message =
          'Camera is already open in another macOS application — close conflicting apps to resume capture.';
        break;

      case 'robot_offline':
        this.activeFaultCamera = null;
        this.nt4.connected = false;
        this.nt4.clock_synced = false;
        this.nt4.publishing_active = false;
        this.nt4.last_publish_age_ms = 14800;
        this.nt4.warning = `Robot NT4 server unreachable at ${this.nt4.resolved_address} — robot code is not running or RoboRIO is offline.`;
        break;

      case 'wrong_team': {
        this.activeFaultCamera = null;
        this.nt4.team_number = WRONG_TEAM_FAULT_NUMBER;
        this.nt4.server_host = '';
        this.nt4.resolved_address = resolveNt4Address(
          WRONG_TEAM_FAULT_NUMBER,
          '',
          DEFAULT_NT4_PORT,
        );
        this.nt4.connected = false;
        this.nt4.clock_synced = false;
        this.nt4.publishing_active = false;
        this.nt4.last_publish_age_ms = 22400;
        this.nt4.warning = `Wrong FRC team number? Targeting ${this.nt4.resolved_address} (Team ${WRONG_TEAM_FAULT_NUMBER}) — no NetworkTables 4 server responded.`;
        break;
      }

      case 'no_calibration':
        target.state.requested_mode = {width: 1920, height: 1080, fps: 30, format: 'Gray8'};
        target.state.negotiated_mode = {width: 1920, height: 1080, fps: 30, format: 'Gray8'};
        target.state.actual_fps = 29.8;
        target.state.calibrated_for_resolution = false;
        target.state.active_calibration_key = '';
        target.state.status = 'degraded';
        target.state.fault_message =
          'No calibration stored for 1920x1080 — pose estimation is disabled until calibrated for this resolution.';
        break;

      case 'wrong_layout':
        this.activeFaultCamera = null;
        for (const c of this.cams) {
          c.state.status = 'degraded';
          c.state.fault_message =
            'Detected AprilTag IDs [42, 43] are not in the loaded field layout ("2026 FRC Rebuilt Welded").';
        }
        break;

      case 'steep_angle':
        target.state.status = 'degraded';
        target.state.fault_message = `Single AprilTag observed at steep grazing angle (ambiguity 0.44 > ${HIGH_AMBIGUITY_RATIO_THRESHOLD.toFixed(2)}) — low pose trust.`;
        break;

      case 'pose_disagree':
        this.activeFaultCamera = null;
        if (this.cams.length >= 2) {
          this.cams[1].biasX = 0.62;
          this.cams[1].biasY = 0.24;
          this.cams[1].biasYaw = 14.5 * DEG_TO_RAD;
          this.cams[1].state.status = 'degraded';
          this.cams[1].state.fault_message =
            'Extrinsics or mount shift suspected: pose disagrees with other cameras by > 0.65 m / 14.5°.';
        }
        break;

      case 'reboot_mid_match':
        this.activeFaultCamera = null;
        this.startWallMs = performance.now();
        this.osUptimeOffsetS = 14;
        this.procUptimeOffsetS = 6;
        this.thermalState = 'Fair';
        break;
    }

    this.stepSimulation(performance.now(), true);
    return this.emitSnapshot();
  }

  async listRecordings(): Promise<RecordedEntry[]> {
    return this.recordings.map((r) => ({...r, metadata: {...r.metadata}}));
  }

  async deleteRecording(filename: string): Promise<void> {
    this.assertUnlocked();
    const idx = this.recordings.findIndex((r) => r.id === filename);
    if (idx < 0) {
      throw new TransportError(HTTP_STATUS_NOT_FOUND, `Recording not found: ${filename}`, false);
    }
    this.recordings.splice(idx, 1);
    this.recordingBytes = Math.max(0, this.recordingBytes - SNAPSHOT_ESTIMATED_BYTES);
    this.emitSnapshot();
  }

  recordingDownloadUrl(imageUrlOrFilename: string): string {
    const trimmed = imageUrlOrFilename.trim();
    if (!trimmed) return '';
    if (/^(?:https?:|data:|blob:)/i.test(trimmed) || trimmed.startsWith('/')) {
      return trimmed;
    }
    return `/api/recordings/${encodeURIComponent(trimmed)}`;
  }

  async listModels(): Promise<MlCapabilities> {
    return {
      models_dir: this.mlCapabilities.models_dir,
      runtimes: this.mlCapabilities.runtimes.map((r) => ({
        ...r,
        supported_extensions: [...r.supported_extensions],
      })),
      compute_units: [...this.mlCapabilities.compute_units],
      models: this.mlCapabilities.models.map((m) => ({...m})),
    };
  }

  async uploadModel(file: File): Promise<MlModelUploadResponse> {
    this.assertUnlocked();
    const rawName = file.name?.trim() ?? '';
    if (
      !rawName ||
      rawName.includes('/') ||
      rawName.includes('\\') ||
      rawName.includes('..') ||
      rawName.startsWith('.')
    ) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Invalid model filename.',
        false,
      );
    }
    if (file.size <= 0 || file.size > MAX_MODEL_UPLOAD_BYTES) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Model file must be non-empty and within the 256 MB size limit.',
        false,
      );
    }
    const lower = rawName.toLowerCase();
    let finalName = rawName;
    let runtime = 'coreml';
    let format = '.mlmodel';
    if (lower.endsWith('.mlpackage.zip')) {
      finalName = rawName.slice(0, -4);
      format = '.mlpackage';
    } else if (lower.endsWith('.mlmodelc.zip')) {
      finalName = rawName.slice(0, -4);
      format = '.mlmodelc';
    } else if (lower.endsWith('.mlmodel')) {
      format = '.mlmodel';
    } else if (lower.endsWith('.onnx')) {
      runtime = 'onnx';
      format = '.onnx';
    } else {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Unsupported model format. Expected .mlmodel, .onnx, .mlpackage.zip, or .mlmodelc.zip.',
        false,
      );
    }
    const entry: MlModelEntry = {
      name: finalName,
      path: finalName,
      runtime,
      format,
      size_bytes: file.size,
      modified_iso: new Date().toISOString(),
    };
    this.mlCapabilities.models = [
      ...this.mlCapabilities.models.filter((m) => m.name !== finalName),
      entry,
    ];
    this.emitSnapshot();
    return {
      model: {...entry},
      models: this.mlCapabilities.models.map((m) => ({...m})),
    };
  }

  private cloneField3dState(): Field3dState {
    return {
      fields_dir: this.field3dState.fields_dir,
      active_mesh: this.field3dState.active_mesh,
      metal_renderer_available: this.field3dState.metal_renderer_available,
      meshes: this.field3dState.meshes.map((m) => ({...m})),
    };
  }

  async listFieldMeshes(): Promise<Field3dState> {
    return this.cloneField3dState();
  }

  async fetchActiveFieldMeshGlb(): Promise<ArrayBuffer | null> {
    const active = this.field3dState.active_mesh;
    if (!active) return null;
    const buf = this.fieldMeshBuffers.get(active);
    return buf ? buf.slice(0) : null;
  }

  async uploadFieldMesh(
    file: File,
    activate = true,
  ): Promise<FieldMeshUploadResponse> {
    this.assertUnlocked();
    const rawName = file.name?.trim() ?? '';
    if (
      !rawName ||
      rawName.includes('/') ||
      rawName.includes('\\') ||
      rawName.includes('..') ||
      rawName.startsWith('.') ||
      !rawName.toLowerCase().endsWith('.glb')
    ) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Invalid 3D field filename. Expected a plain .glb basename.',
        false,
      );
    }
    if (file.size <= 0 || file.size > MAX_FIELD_MESH_UPLOAD_BYTES) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        '3D field mesh must be non-empty and within the 128 MiB upload limit.',
        false,
      );
    }
    const buf = await file.arrayBuffer();
    if (buf.byteLength < GLB_HEADER_BYTES) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Invalid glTF 2.0 .glb binary header.',
        false,
      );
    }
    const view = new DataView(buf);
    if (
      view.getUint32(0, true) !== GLB_MAGIC ||
      view.getUint32(4, true) !== GLB_VERSION_2
    ) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        'Uploaded file is not a valid glTF 2.0 .glb binary.',
        false,
      );
    }
    this.fieldMeshBuffers.set(rawName, buf);
    const entry: FieldMeshEntry = {
      name: rawName,
      path: rawName,
      size_bytes: buf.byteLength,
      modified_iso: new Date().toISOString(),
    };
    this.field3dState.meshes = [
      ...this.field3dState.meshes.filter((m) => m.name !== rawName),
      entry,
    ];
    if (activate) {
      this.field3dState.active_mesh = rawName;
    }
    this.emitSnapshot();
    return {
      mesh: {...entry},
      field_3d: this.cloneField3dState(),
    };
  }

  async selectFieldMesh(mesh: string): Promise<Field3dState> {
    this.assertUnlocked();
    const trimmed = mesh.trim();
    if (
      trimmed !== '' &&
      !this.field3dState.meshes.some((m) => m.name === trimmed)
    ) {
      throw new TransportError(
        HTTP_STATUS_BAD_REQUEST,
        `Unknown 3D field mesh "${trimmed}".`,
        false,
      );
    }
    this.field3dState.active_mesh = trimmed;
    this.emitSnapshot();
    return this.cloneField3dState();
  }

  private cloneAssetCatalog(): CatalogAssetStatus[] {
    return this.assetCatalog.map((a) => ({
      ...a,
      ...(a.recommended_config ? {recommended_config: {...a.recommended_config}} : {}),
    }));
  }

  private completeCatalogDownload(assetId: string): void {
    const asset = this.assetCatalog.find((a) => a.id === assetId);
    if (!asset) return;
    asset.installed = true;
    asset.state = 'installed';
    asset.progress_pct = REPLAY_CATALOG_PROGRESS_DONE_PCT;
    asset.error = '';

    if (asset.target_dir === 'fields') {
      if (!this.fieldMeshBuffers.has(asset.name)) {
        const glb = buildSyntheticFieldGlb(this.field);
        this.fieldMeshBuffers.set(asset.name, glb);
        this.field3dState.meshes = [
          ...this.field3dState.meshes.filter((m) => m.name !== asset.name),
          {
            name: asset.name,
            path: asset.name,
            size_bytes: glb.byteLength,
            modified_iso: new Date().toISOString(),
          },
        ];
      }
      if (!this.field3dState.active_mesh) {
        this.field3dState.active_mesh = asset.name;
      }
    } else if (!this.mlCapabilities.models.some((m) => m.name === asset.name)) {
      const extMatch = asset.name.match(/(\.[a-z0-9]+)$/i);
      this.mlCapabilities.models.push({
        name: asset.name,
        path: asset.name,
        runtime: asset.runtime || 'coreml',
        format: extMatch ? extMatch[1].toLowerCase() : '.mlpackage',
        size_bytes: asset.size_bytes,
        modified_iso: new Date().toISOString(),
      });
    }
    this.emitSnapshot();
  }

  private startCatalogDownloadForAsset(asset: CatalogAssetStatus): boolean {
    if (asset.installed && asset.state === 'installed') return false;
    if (asset.state === 'downloading') return true;
    asset.state = 'downloading';
    asset.progress_pct = REPLAY_CATALOG_PROGRESS_MID_PCT;
    asset.error = '';
    const timer = globalThis.setTimeout(() => {
      this.catalogDownloadTimers.delete(timer);
      if (!this.stopped) {
        this.completeCatalogDownload(asset.id);
      }
    }, REPLAY_CATALOG_DOWNLOAD_COMPLETE_MS);
    this.catalogDownloadTimers.add(timer);
    return true;
  }

  async listAssetCatalog(): Promise<CatalogAssetStatus[]> {
    return this.cloneAssetCatalog();
  }

  async downloadCatalogAsset(id: string): Promise<CatalogDownloadResponse> {
    this.assertUnlocked();
    const trimmed = id.trim();
    const asset = this.assetCatalog.find((a) => a.id === trimmed);
    if (!asset) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown catalog asset "${trimmed}".`,
        false,
      );
    }
    const accepted = this.startCatalogDownloadForAsset(asset);
    this.emitSnapshot();
    const cloned = this.cloneAssetCatalog();
    return {
      accepted,
      asset: cloned.find((a) => a.id === asset.id),
      assets: cloned,
    };
  }

  async syncDefaultCatalogAssets(): Promise<CatalogDownloadResponse> {
    this.assertUnlocked();
    let anyAccepted = false;
    for (const asset of this.assetCatalog) {
      if (asset.default_sync && !asset.installed) {
        if (this.startCatalogDownloadForAsset(asset)) {
          anyAccepted = true;
        }
      }
    }
    this.emitSnapshot();
    return {
      accepted: anyAccepted,
      assets: this.cloneAssetCatalog(),
    };
  }

  private enabledDepthCameraKeys(): string[] {
    return this.cams
      .filter(
        (c) =>
          c.state.enabled &&
          !c.state.persisted_offline &&
          Boolean(
            c.state.pipeline_stages?.some(
              (st) => st.enabled && st.kind === 'ml_depth',
            ),
          ),
      )
      .map((c) => c.state.stable_key);
  }

  private getSlamBundle(): SyntheticSlamBundle {
    if (this.cachedSlamBundle && this.cachedSlamBundle.version === this.slamVersion) {
      return this.cachedSlamBundle.bundle;
    }
    const bundle = generateSyntheticSlamBundle({
      field: this.field,
      fusion: this.latestFusion,
      enabledDepthCameras: this.enabledDepthCameraKeys(),
      config: this.slamConfig,
      version: this.slamVersion,
      integratedFrames: this.slamIntegratedFrames,
      cleared: this.slamCleared,
      trail: this.slamTrail,
      nowNs: Math.round(performance.now() * NS_PER_MS),
    });
    this.cachedSlamBundle = {version: this.slamVersion, bundle};
    return bundle;
  }

  async fetchSlamGrid(): Promise<SlamGridData> {
    const g = this.getSlamBundle().grid;
    return {
      ...g,
      trail: g.trail.map((pt) => [pt[0], pt[1], pt[2]]),
      cells: new Uint8Array(g.cells),
    };
  }

  async fetchSlamCloud(): Promise<SlamCloudData> {
    return this.getSlamBundle().cloud;
  }

  async resetSlamMap(): Promise<SlamSummary> {
    this.assertUnlocked();
    this.slamCleared = true;
    this.slamClearedPauseTicks = 6;
    this.slamIntegratedFrames = 0;
    this.slamTrail = [];
    this.slamVersion += 1;
    this.cachedSlamBundle = null;
    const summary = this.getSlamBundle().summary;
    this.emitSnapshot();
    return summary;
  }

  async updateSlamConfig(patch: SlamMapConfigPatch): Promise<SlamSummary> {
    this.assertUnlocked();
    const res = validateAndApplySlamConfigPatch(this.slamConfig, patch);
    if (!res.ok) {
      throw new TransportError(HTTP_STATUS_BAD_REQUEST, res.error, false);
    }
    this.slamConfig = res.config;
    this.slamVersion += 1;
    this.cachedSlamBundle = null;
    const summary = this.getSlamBundle().summary;
    this.emitSnapshot();
    return summary;
  }

  private cloneMatchManifest(m: MatchManifest): MatchManifest {
    return {
      ...m,
      fms: {...m.fms},
      event_counts: {...m.event_counts},
      tracks: m.tracks.map((t) => ({...t})),
    };
  }

  private totalMatchDiskBytes(): number {
    return this.matchArchive.reduce((acc, m) => acc + Math.max(0, m.total_bytes), 0);
  }

  private buildMatchRecordingStatus(): MatchRecordingStatus {
    const elapsedS = this.matchActive
      ? Math.max(0, (performance.now() - this.activeMatchStartMs) / MS_PER_S)
      : 0;
    const estFrames = this.matchActive
      ? Math.round(elapsedS * this.matchRecConfig.target_fps * Math.max(1, this.cams.length))
      : 0;
    const estBytes = this.matchActive
      ? Math.round((elapsedS * this.matchRecConfig.bitrate_kbps * 1000) / 8) *
        Math.max(1, this.cams.length)
      : 0;
    return {
      config: {...this.matchRecConfig},
      active: this.matchActive,
      active_match_id: this.matchActive ? this.activeMatchId : '',
      active_match_label: this.matchActive ? this.activeMatchLabel : '',
      trigger_reason: this.matchActive ? 'manual' : '',
      elapsed_s: elapsedS,
      grace_remaining_s: 0,
      frames_written: estFrames,
      frames_dropped: 0,
      bytes_written: estBytes,
      disk_used_bytes: this.totalMatchDiskBytes() + estBytes,
      match_count: this.matchArchive.length,
      encoder_backend: 'h264_fmp4',
      supported: true,
      last_error: '',
    };
  }

  async listMatches(): Promise<MatchListResponse> {
    return {
      matches: this.matchArchive.map((m) => this.cloneMatchManifest(m)),
      disk_used_bytes: this.totalMatchDiskBytes(),
      max_disk_bytes: this.matchRecConfig.max_disk_bytes,
      active_match_id: this.matchActive ? this.activeMatchId : '',
    };
  }

  async getMatch(matchId: string): Promise<MatchManifest> {
    const found = this.matchArchive.find((m) => m.match_id === matchId);
    if (!found) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown match recording "${matchId}".`,
        false,
      );
    }
    return this.cloneMatchManifest(found);
  }

  async getMatchTelemetry(matchId: string): Promise<MatchTelemetryResponse> {
    const found = this.matchArchive.find((m) => m.match_id === matchId);
    if (!found) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown match recording "${matchId}".`,
        false,
      );
    }
    const samples = this.matchTelemetryById.get(matchId) ?? [];
    return {
      match_id: matchId,
      samples: samples.map((s) => ({
        ...s,
        fms: {...s.fms},
        fusion: {
          ...s.fusion,
          contributing_cameras: [...s.fusion.contributing_cameras],
        },
        cameras: s.cameras.map((c) => ({...c, tag_ids: [...c.tag_ids]})),
        events: [...s.events],
      })),
    };
  }

  async getMatchOverlays(matchId: string): Promise<MatchOverlaysResponse> {
    const found = this.matchArchive.find((m) => m.match_id === matchId);
    if (!found) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown match recording "${matchId}".`,
        false,
      );
    }
    const rawCameras = this.matchOverlaysById.get(matchId) ?? {};
    const cameras: Record<string, MatchOverlayFrame[]> = {};
    for (const [camKey, frames] of Object.entries(rawCameras)) {
      cameras[camKey] = frames.map((f) => ({
        ...f,
        tags: f.tags.map((t) => ({
          ...t,
          corners: t.corners.map((pt) => [pt[0], pt[1]] as [number, number]),
          center: [t.center[0], t.center[1]] as [number, number],
        })),
        objects: f.objects.map((o) => ({...o})),
      }));
    }
    return {match_id: matchId, cameras};
  }

  async startMatchRecording(label?: string): Promise<MatchStartStopResponse> {
    if (this.matchActive) {
      throw new TransportError(
        HTTP_STATUS_CONFLICT,
        'A match recording is already active.',
        false,
      );
    }
    const seq = this.matchSeqCounter++;
    const cleanLabel = label?.trim() || `Manual ${seq}`;
    const slug =
      cleanLabel.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') ||
      'manual';
    const matchId = `2026-03-14_1500${String(seq).padStart(2, '0')}_${slug}`;
    this.matchActive = true;
    this.activeMatchId = matchId;
    this.activeMatchLabel = cleanLabel;
    this.activeMatchStartMs = performance.now();

    const manifest: MatchManifest = {
      match_id: matchId,
      label: cleanLabel,
      status: 'recording',
      trigger_reason: 'manual',
      started_utc: new Date().toISOString(),
      ended_utc: '',
      duration_s: 0,
      total_bytes: 0,
      target_fps: this.matchRecConfig.target_fps,
      bitrate_kbps: this.matchRecConfig.bitrate_kbps,
      fragment_interval_s: this.matchRecConfig.fragment_interval_s,
      fms: {...this.fmsState},
      has_telemetry: this.matchRecConfig.record_telemetry,
      telemetry_samples: 1,
      has_overlays: this.matchRecConfig.record_telemetry,
      overlay_frames: this.matchRecConfig.record_telemetry
        ? this.cams.filter((c) => c.state.enabled).length
        : 0,
      event_counts: {
        high_ambiguity: 0,
        single_tag_rejected: 0,
        disagreement: 0,
        pose_lost: 0,
        camera_quarantined: 0,
      },
      tracks: this.cams
        .filter((c) => c.state.enabled)
        .map((c) => ({
          camera_key: c.state.stable_key,
          camera_name: c.state.name,
          filename: `${c.state.name}.mp4`,
          video_url: '',
          width: c.state.negotiated_mode.width,
          height: c.state.negotiated_mode.height,
          fps: this.matchRecConfig.target_fps,
          frames_written: 0,
          frames_dropped: 0,
          bytes_written: 0,
          codec: 'replay_synthetic',
          mime_type: 'video/mp4',
          playable_in_browser: false,
        })),
    };
    this.matchArchive = [manifest, ...this.matchArchive];
    this.matchTelemetryById.set(matchId, [
      {
        t_s: 0,
        fms: {
          enabled: this.fmsState.enabled,
          autonomous: this.fmsState.autonomous,
          fms_attached: this.fmsState.fms_attached,
          e_stopped: this.fmsState.e_stopped,
        },
        fusion: {
          valid: this.latestFusion.valid,
          x_m: this.latestFusion.pose_2d.x_m,
          y_m: this.latestFusion.pose_2d.y_m,
          yaw_deg: this.latestFusion.pose_2d.yaw_rad * RAD_TO_DEG,
          tag_count: this.cams.reduce((a, c) => a + c.state.visible_tag_count, 0),
          max_disagreement_m: this.latestFusion.max_disagreement_m,
          disagreement_alert: this.latestFusion.disagreement_alert,
          contributing_cameras: [...this.latestFusion.contributing_cameras],
        },
        cameras: this.cams.map((c) => ({
          key: c.state.stable_key,
          name: c.state.name,
          valid: Boolean(c.state.latest_result?.pose.valid),
          pose_trust: c.state.latest_result?.pose_trust ?? 'invalid',
          tag_count: c.state.visible_tag_count,
          tag_ids:
            c.state.latest_result?.tags.filter((t) => t.valid).map((t) => t.tag_id) ?? [],
          ambiguity: c.state.latest_result?.pose.ambiguity_ratio ?? 0,
          reproj_error_px: c.state.latest_result?.pose.reproj_rms_px ?? 0,
          fps: c.state.actual_fps,
          high_ambiguity_warning: Boolean(c.state.latest_result?.high_ambiguity_warning),
        })),
        events: [],
      },
    ]);
    if (this.matchRecConfig.record_telemetry) {
      const overlayCams: Record<string, MatchOverlayFrame[]> = {};
      for (const c of this.cams) {
        if (!c.state.enabled) continue;
        const res = c.state.latest_result;
        overlayCams[c.state.stable_key] = [
          {
            t_s: 0,
            width: res?.width || c.state.negotiated_mode.width,
            height: res?.height || c.state.negotiated_mode.height,
            pose_trust: res?.pose_trust ?? 'invalid',
            high_ambiguity_warning: Boolean(res?.high_ambiguity_warning),
            tags: (res?.tags ?? []).map((t) => ({
              id: t.tag_id,
              corners:
                t.corners_px.length >= 8
                  ? [
                      [t.corners_px[0], t.corners_px[1]],
                      [t.corners_px[2], t.corners_px[3]],
                      [t.corners_px[4], t.corners_px[5]],
                      [t.corners_px[6], t.corners_px[7]],
                    ]
                  : [],
              center: [t.center_px[0], t.center_px[1]],
              valid: t.valid,
              rejected_reason: t.reject_reason ?? '',
              decision_margin: t.decision_margin,
              distance_m: Number.isFinite(t.range_m) ? t.range_m : 0,
              reproj_error_px: Number.isFinite(t.reprojection_error_px)
                ? t.reprojection_error_px
                : 0,
            })),
            objects: (res?.objects ?? []).map((o) => ({
              label: o.label,
              class_id: o.id,
              confidence: o.confidence,
              x_min: o.bbox_px[0],
              y_min: o.bbox_px[1],
              x_max: o.bbox_px[0] + o.bbox_px[2],
              y_max: o.bbox_px[1] + o.bbox_px[3],
            })),
          },
        ];
      }
      this.matchOverlaysById.set(matchId, overlayCams);
    }
    const status = this.buildMatchRecordingStatus();
    this.emitSnapshot();
    return {
      ok: true,
      match: this.cloneMatchManifest(manifest),
      match_recording: status,
    };
  }

  async stopMatchRecording(): Promise<MatchStartStopResponse> {
    if (!this.matchActive) {
      throw new TransportError(
        HTTP_STATUS_CONFLICT,
        'No match recording is currently active.',
        false,
      );
    }
    const elapsedS = Math.max(
      1,
      Number(((performance.now() - this.activeMatchStartMs) / MS_PER_S).toFixed(1)),
    );
    const matchId = this.activeMatchId;
    this.matchActive = false;
    this.activeMatchId = '';
    this.activeMatchLabel = '';

    const idx = this.matchArchive.findIndex((m) => m.match_id === matchId);
    let finalized: MatchManifest | undefined;
    if (idx >= 0) {
      const m = this.matchArchive[idx];
      const bytesPerTrack = Math.round((elapsedS * m.bitrate_kbps * 1000) / 8);
      const updatedTracks = m.tracks.map((t) => ({
        ...t,
        frames_written: Math.max(1, Math.round(elapsedS * m.target_fps)),
        bytes_written: bytesPerTrack,
      }));
      finalized = {
        ...m,
        status: 'complete',
        ended_utc: new Date().toISOString(),
        duration_s: elapsedS,
        total_bytes: bytesPerTrack * updatedTracks.length,
        tracks: updatedTracks,
      };
      this.matchArchive[idx] = finalized;
    }
    const status = this.buildMatchRecordingStatus();
    this.emitSnapshot();
    return {
      ok: true,
      ...(finalized ? {match: this.cloneMatchManifest(finalized)} : {}),
      match_recording: status,
    };
  }

  async updateMatchRecordingConfig(
    patch: MatchRecordingConfigPatch,
  ): Promise<AppSnapshot> {
    this.assertUnlocked();
    this.matchRecConfig = validateAndApplyReplayMatchConfig(this.matchRecConfig, patch);
    this.unsavedChanges = true;
    return this.emitSnapshot();
  }

  async deleteMatch(matchId: string): Promise<MatchDeleteResponse> {
    this.assertUnlocked();
    if (this.matchActive && this.activeMatchId === matchId) {
      throw new TransportError(
        HTTP_STATUS_CONFLICT,
        'Cannot delete an active match recording.',
        false,
      );
    }
    const idx = this.matchArchive.findIndex((m) => m.match_id === matchId);
    if (idx < 0) {
      throw new TransportError(
        HTTP_STATUS_NOT_FOUND,
        `Unknown match recording "${matchId}".`,
        false,
      );
    }
    this.matchArchive.splice(idx, 1);
    this.matchTelemetryById.delete(matchId);
    this.matchOverlaysById.delete(matchId);
    this.emitSnapshot();
    return {ok: true, deleted: matchId};
  }

  getMatchVideoUrl(matchIdOrUrl: string, filename?: string): string {
    if (!matchIdOrUrl) return '';
    if (matchIdOrUrl.startsWith('/') || /^(?:https?:|data:|blob:)/i.test(matchIdOrUrl)) {
      return matchIdOrUrl;
    }
    if (filename) {
      return `/api/matches/${encodeURIComponent(matchIdOrUrl)}/video/${encodeURIComponent(filename)}`;
    }
    return '';
  }
}
