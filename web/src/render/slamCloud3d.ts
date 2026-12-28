// Native zero-dependency WebGL2 3D voxel point cloud & field geometry renderer
// with automatic Canvas 2D software projection fallback.
//
// Coordinate frame: WPILib NWU (+X downfield, +Y left, +Z up).
// Point cloud input: zero-copy interleaved 16-byte `SLM1` records (`SlamCloudData`).

import {
  SLM1_POINT_OFFSET_B,
  SLM1_POINT_OFFSET_CONFIDENCE,
  SLM1_POINT_OFFSET_G,
  SLM1_POINT_OFFSET_R,
  SLM1_POINT_OFFSET_X_M,
  SLM1_POINT_OFFSET_Y_M,
  SLM1_POINT_OFFSET_Z_M,
  SLM1_POINT_STRIDE_BYTES,
} from '../protocol/slamBinary';
import {
  DEFAULT_SLAM_MIN_OBSTACLE_Z_M,
  DEG_TO_RAD,
  FRC_APRILTAG_SIZE_M,
  getFieldBounds,
  isCameraPoseCapable,
  MAX_BYTE_CHANNEL,
  SLAM_LOCAL_GRID_SPAN_M,
  type CameraState,
  type FieldSpec,
  type FusionState,
  type SlamCloudData,
  type SlamFrameMode,
  type SlamTrailPoint,
} from '../types';
import {sampleTurboRgb} from './cameraCanvas';
import {
  FIELD_MESH_VERTEX_FLOATS,
  FIELD_MESH_VERTEX_STRIDE_BYTES,
  type FieldMesh3d,
} from './gltfMesh3d';

export type SlamColorMode = 'height' | 'rgb' | 'confidence';
export type SlamCameraPreset = 'orbit' | 'top_down' | 'chase' | 'reset';
export type SlamFieldMeshMode = 'off' | 'ghost' | 'solid';

export const SLAM_FIELD_MESH_OPACITY_OFF = 0;
export const SLAM_FIELD_MESH_OPACITY_GHOST = 0.35;
export const SLAM_FIELD_MESH_OPACITY_SOLID = 0.85;
const SOLID_DEPTH_WRITE_OPACITY_THRESHOLD = 0.7;
const MAX_SOFTWARE_FIELD_TRIANGLES = 3500;
const MESH_POS_OFFSET_BYTES = 0;
const MESH_NORMAL_OFFSET_BYTES = 3 * Float32Array.BYTES_PER_ELEMENT;
const MESH_COLOR_OFFSET_BYTES = 6 * Float32Array.BYTES_PER_ELEMENT;

export function fieldMeshOpacityForMode(mode: SlamFieldMeshMode): number {
  if (mode === 'solid') return SLAM_FIELD_MESH_OPACITY_SOLID;
  if (mode === 'ghost') return SLAM_FIELD_MESH_OPACITY_GHOST;
  return SLAM_FIELD_MESH_OPACITY_OFF;
}

export interface SlamCameraState {
  target: [number, number, number];
  azimuthRad: number;
  elevationRad: number;
  distanceM: number;
}

export interface SlamRender3dOptions {
  theme: 'light' | 'dark';
  colorMode: SlamColorMode;
  pointSizePx: number;
  logicalWidth: number;
  logicalHeight: number;
  dpr: number;
  seenTagIds?: ReadonlySet<number>;
  trail?: readonly SlamTrailPoint[];
  fieldMesh?: FieldMesh3d | null;
  fieldOpacity?: number;
  /** Cull floor points (`z < minObstacleZM`) directly on GPU / 2D fallback without server round-trip. */
  hideFloor?: boolean;
  minObstacleZM?: number;
  /** Live camera states for rendering 3D camera FOV frustum pyramids attached to robot pose. */
  cameras?: readonly CameraState[];
  showFrustums?: boolean;
}

export type SlamRendererBackend = 'webgl2' | 'canvas2d';

// Camera interaction bounds, sensitivity, and perspective projection constants.
export const MIN_SLAM_CAMERA_ELEVATION_RAD = 0.06;
export const MAX_SLAM_CAMERA_ELEVATION_RAD = Math.PI * 0.5 - 0.02;
export const MIN_SLAM_CAMERA_DISTANCE_M = 1.2;
export const MAX_SLAM_CAMERA_DISTANCE_M = 42.0;
export const DEFAULT_SLAM_POINT_SIZE_PX = 3.0;
export const MIN_SLAM_POINT_SIZE_PX = 1.5;
export const MAX_SLAM_POINT_SIZE_PX = 10.0;
const POINT_PERSPECTIVE_SCALE_M = 6.5; // Calibrates perspective disk size across 1.5 m close-up to 18 m orbit
const FLOOR_CULL_DISABLED_Z_M = -10.0; // Sentinel Z cutoff when Hide Floor is unchecked
const CAMERA_FRUSTUM_DEPTH_M = 1.6; // Length of 3D camera FOV wireframe pyramids in field view
const DEFAULT_CAMERA_HFOV_RAD = 68 * DEG_TO_RAD;
const DEFAULT_CAMERA_VFOV_RAD = 42 * DEG_TO_RAD;
const MIN_CAMERA_FOV_RAD = 35 * DEG_TO_RAD;
const MAX_CAMERA_FOV_RAD = 115 * DEG_TO_RAD;
const FRUSTUM_UP_NOTCH_RATIO = 1.18;
const ORBIT_RAD_PER_PX = 0.0065;
const PAN_SCALE_PER_PX = 0.0014;
const ZOOM_EXP_PER_PX = 0.0012;
const PERSPECTIVE_FOV_Y_RAD = (46 * Math.PI) / 180;
const PERSPECTIVE_NEAR_M = 0.1;
const PERSPECTIVE_FAR_M = 120.0;
const CLIP_W_EPSILON = 0.05;

// 3D scene geometry constants (meters).
const FIELD_GRID_STEP_M = 2.0;
const LOCAL_GRID_STEP_M = 1.0;
const LOCAL_GRID_ORIGIN_X_M = -1.0;
const LOCAL_GRID_ORIGIN_Y_M = -SLAM_LOCAL_GRID_SPAN_M * 0.5;
const ORIGIN_TRIAD_LEN_M = 1.0;
const ORIGIN_TRIAD_Z_M = 0.02;
const TRAIL_Z_M = 0.04;
const ROBOT_LENGTH_M = 0.78;
const ROBOT_WIDTH_M = 0.78;
const ROBOT_HEIGHT_M = 0.52;
const TAG_NORMAL_LEN_M = 0.35;
const LOCAL_CAMERA_Z_M = 0.32;
const LOCAL_FRUSTUM_DEPTH_M = 0.45;
const LOCAL_FRUSTUM_HALF_W_M = 0.24;
const LOCAL_FRUSTUM_HALF_H_M = 0.15;
const LINE_VERTEX_FLOATS = 7; // x, y, z, r, g, b, a
const LINE_VERTEX_STRIDE_BYTES = LINE_VERTEX_FLOATS * Float32Array.BYTES_PER_ELEMENT;
const MAX_SOFTWARE_RENDER_POINTS = 12000;
const MIN_Z_SPAN_M = 0.05;
const DEFAULT_CLOUD_MIN_Z_M = 0.0;
const DEFAULT_CLOUD_MAX_Z_M = 2.0;

// Camera preset framing constants.
const FIELD_ORBIT_AZIMUTH_RAD = -Math.PI * 0.5;
const FIELD_ORBIT_ELEVATION_RAD = 0.58;
const FIELD_ORBIT_DISTANCE_M = 16.5;
const FIELD_ORBIT_TARGET_Z_M = 0.35;
const FIELD_TOPDOWN_DISTANCE_M = 19.5;
const LOCAL_ORBIT_AZIMUTH_RAD = -2.45;
const LOCAL_ORBIT_ELEVATION_RAD = 0.42;
const LOCAL_ORBIT_DISTANCE_M = 6.2;
const LOCAL_ORBIT_TARGET_X_M = 2.2;
const LOCAL_ORBIT_TARGET_Z_M = 0.3;
const LOCAL_TOPDOWN_DISTANCE_M = 9.5;
const LOCAL_TOPDOWN_TARGET_X_M = 2.6;
const CHASE_LOOKAHEAD_M = 1.4;
const CHASE_TARGET_Z_M = 0.45;
const CHASE_ELEVATION_RAD = 0.34;
const CHASE_DISTANCE_M = 4.6;

/** Creates a preset camera state tuned for field or local-camera SLAM framing. */
export function createSlamCameraPreset(
  preset: SlamCameraPreset,
  frameMode: SlamFrameMode,
  field: FieldSpec | null | undefined,
  fusion: FusionState | null | undefined,
): SlamCameraState {
  const effectivePreset: Exclude<SlamCameraPreset, 'reset'> =
    preset === 'reset' ? 'orbit' : preset;

  if (frameMode === 'local_camera') {
    if (effectivePreset === 'top_down') {
      return {
        target: [LOCAL_TOPDOWN_TARGET_X_M, 0, 0],
        azimuthRad: FIELD_ORBIT_AZIMUTH_RAD,
        elevationRad: MAX_SLAM_CAMERA_ELEVATION_RAD,
        distanceM: LOCAL_TOPDOWN_DISTANCE_M,
      };
    }
    if (effectivePreset === 'chase') {
      return {
        target: [LOCAL_ORBIT_TARGET_X_M, 0, LOCAL_ORBIT_TARGET_Z_M],
        azimuthRad: Math.PI,
        elevationRad: CHASE_ELEVATION_RAD,
        distanceM: CHASE_DISTANCE_M,
      };
    }
    return {
      target: [LOCAL_ORBIT_TARGET_X_M, 0, LOCAL_ORBIT_TARGET_Z_M],
      azimuthRad: LOCAL_ORBIT_AZIMUTH_RAD,
      elevationRad: LOCAL_ORBIT_ELEVATION_RAD,
      distanceM: LOCAL_ORBIT_DISTANCE_M,
    };
  }

  const bounds = getFieldBounds(field);
  const centerX = (bounds.minX + bounds.maxX) * 0.5;
  const centerY = (bounds.minY + bounds.maxY) * 0.5;

  if (effectivePreset === 'chase' && fusion?.valid) {
    const yaw = fusion.pose_2d.yaw_rad;
    return {
      target: [
        fusion.pose_2d.x_m + Math.cos(yaw) * CHASE_LOOKAHEAD_M,
        fusion.pose_2d.y_m + Math.sin(yaw) * CHASE_LOOKAHEAD_M,
        CHASE_TARGET_Z_M,
      ],
      azimuthRad: yaw + Math.PI,
      elevationRad: CHASE_ELEVATION_RAD,
      distanceM: CHASE_DISTANCE_M,
    };
  }

  if (effectivePreset === 'top_down') {
    return {
      target: [centerX, centerY, 0],
      azimuthRad: FIELD_ORBIT_AZIMUTH_RAD,
      elevationRad: MAX_SLAM_CAMERA_ELEVATION_RAD,
      distanceM: FIELD_TOPDOWN_DISTANCE_M,
    };
  }

  return {
    target: [centerX, centerY, FIELD_ORBIT_TARGET_Z_M],
    azimuthRad: FIELD_ORBIT_AZIMUTH_RAD,
    elevationRad: FIELD_ORBIT_ELEVATION_RAD,
    distanceM: FIELD_ORBIT_DISTANCE_M,
  };
}

/** Computes world-space eye coordinates in WPILib NWU from an orbit camera state. */
export function computeCameraEye(cam: SlamCameraState): [number, number, number] {
  const cosEl = Math.cos(cam.elevationRad);
  const sinEl = Math.sin(cam.elevationRad);
  return [
    cam.target[0] + cam.distanceM * cosEl * Math.cos(cam.azimuthRad),
    cam.target[1] + cam.distanceM * cosEl * Math.sin(cam.azimuthRad),
    cam.target[2] + cam.distanceM * sinEl,
  ];
}

/** Orbits camera azimuth/elevation in response to pointer drag deltas (px). */
export function orbitCamera(
  cam: SlamCameraState,
  deltaXPx: number,
  deltaYPx: number,
): SlamCameraState {
  const nextEl = Math.max(
    MIN_SLAM_CAMERA_ELEVATION_RAD,
    Math.min(MAX_SLAM_CAMERA_ELEVATION_RAD, cam.elevationRad + deltaYPx * ORBIT_RAD_PER_PX),
  );
  return {
    ...cam,
    azimuthRad: cam.azimuthRad - deltaXPx * ORBIT_RAD_PER_PX,
    elevationRad: nextEl,
  };
}

/** Pans the camera target parallel to screen right/up axes in response to drag deltas (px). */
export function panCamera(
  cam: SlamCameraState,
  deltaXPx: number,
  deltaYPx: number,
): SlamCameraState {
  const eye = computeCameraEye(cam);
  const fx = cam.target[0] - eye[0];
  const fy = cam.target[1] - eye[1];
  const fz = cam.target[2] - eye[2];
  const fLen = Math.hypot(fx, fy, fz) || 1;
  const fnx = fx / fLen;
  const fny = fy / fLen;
  const fnz = fz / fLen;

  // right = normalize(forward x worldUp(0, 0, 1)) = (fny, -fnx, 0)
  let rx = fny;
  let ry = -fnx;
  const rLen = Math.hypot(rx, ry);
  if (rLen > 1e-5) {
    rx /= rLen;
    ry /= rLen;
  } else {
    rx = 1;
    ry = 0;
  }
  // camUp = right x forward
  const ux = ry * fnz;
  const uy = -rx * fnz;
  const uz = rx * fny - ry * fnx;

  const scale = cam.distanceM * PAN_SCALE_PER_PX;
  return {
    ...cam,
    target: [
      cam.target[0] - rx * deltaXPx * scale + ux * deltaYPx * scale,
      cam.target[1] - ry * deltaXPx * scale + uy * deltaYPx * scale,
      Math.max(-1.0, Math.min(4.0, cam.target[2] + uz * deltaYPx * scale)),
    ],
  };
}

/** Zooms orbit camera distance smoothly with clamping. */
export function zoomCamera(cam: SlamCameraState, deltaYPx: number): SlamCameraState {
  const nextDist = Math.max(
    MIN_SLAM_CAMERA_DISTANCE_M,
    Math.min(MAX_SLAM_CAMERA_DISTANCE_M, cam.distanceM * Math.exp(deltaYPx * ZOOM_EXP_PER_PX)),
  );
  return {
    ...cam,
    distanceM: nextDist,
  };
}

function multiplyMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col += 1) {
    for (let row = 0; row < 4; row += 1) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

/** Builds column-major OpenGL clip-space View-Projection matrix for WPILib NWU (+Z up). */
export function buildViewProjectionMatrix(
  cam: SlamCameraState,
  aspectRatio: number,
): Float32Array {
  const safeAspect = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 16 / 9;
  const f = 1.0 / Math.tan(PERSPECTIVE_FOV_Y_RAD * 0.5);
  const nf = 1.0 / (PERSPECTIVE_NEAR_M - PERSPECTIVE_FAR_M);
  const proj = new Float32Array(16);
  proj[0] = f / safeAspect;
  proj[5] = f;
  proj[10] = (PERSPECTIVE_FAR_M + PERSPECTIVE_NEAR_M) * nf;
  proj[11] = -1;
  proj[14] = 2 * PERSPECTIVE_FAR_M * PERSPECTIVE_NEAR_M * nf;

  const eye = computeCameraEye(cam);
  let zx = eye[0] - cam.target[0];
  let zy = eye[1] - cam.target[1];
  let zz = eye[2] - cam.target[2];
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  // side = normalize(worldUp(0, 0, 1) x zAxis) = (-zy, zx, 0)
  let xx = -zy;
  let xy = zx;
  const xLen = Math.hypot(xx, xy);
  if (xLen > 1e-5) {
    xx /= xLen;
    xy /= xLen;
  } else {
    xx = 1;
    xy = 0;
  }
  const xz = 0;

  // up = zAxis x side
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const view = new Float32Array(16);
  view[0] = xx;
  view[4] = xy;
  view[8] = xz;
  view[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);

  view[1] = yx;
  view[5] = yy;
  view[9] = yz;
  view[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);

  view[2] = zx;
  view[6] = zy;
  view[10] = zz;
  view[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);

  view[15] = 1;

  return multiplyMat4(proj, view);
}

/** Projects a 3D world point through `mvp` into CSS pixel coordinates `[x, y, depthNdc, clipW]`. */
export function projectPointToScreen(
  mvp: Float32Array,
  x: number,
  y: number,
  z: number,
  widthPx: number,
  heightPx: number,
): [number, number, number, number] | null {
  const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
  const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (!Number.isFinite(cw) || cw <= CLIP_W_EPSILON) return null;
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  const sx = (ndcX * 0.5 + 0.5) * widthPx;
  const sy = (0.5 - ndcY * 0.5) * heightPx;
  return [sx, sy, ndcZ, cw];
}

function pushLineSegment(
  out: number[],
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  r: number,
  g: number,
  b: number,
  a: number,
): void {
  out.push(x0, y0, z0, r, g, b, a, x1, y1, z1, r, g, b, a);
}

function resolveCameraFovHalfExtents(cam: CameraState, depthM: number): [number, number] {
  const cal = cam.calibrations?.[cam.active_calibration_key];
  let hfov = DEFAULT_CAMERA_HFOV_RAD;
  let vfov = DEFAULT_CAMERA_VFOV_RAD;
  if (
    cal &&
    Number.isFinite(cal.fx) &&
    cal.fx > 0 &&
    Number.isFinite(cal.fy) &&
    cal.fy > 0 &&
    Number.isFinite(cal.width) &&
    cal.width > 0 &&
    Number.isFinite(cal.height) &&
    cal.height > 0
  ) {
    hfov = Math.max(
      MIN_CAMERA_FOV_RAD,
      Math.min(MAX_CAMERA_FOV_RAD, 2 * Math.atan(cal.width / (2 * cal.fx))),
    );
    vfov = Math.max(
      MIN_CAMERA_FOV_RAD,
      Math.min(MAX_CAMERA_FOV_RAD, 2 * Math.atan(cal.height / (2 * cal.fy))),
    );
  }
  return [depthM * Math.tan(hfov * 0.5), depthM * Math.tan(vfov * 0.5)];
}

function appendCameraFrustumWireframe(
  v: number[],
  cam: CameraState,
  rx: number,
  ry: number,
  robotYawRad: number,
  color: readonly [number, number, number, number],
): void {
  const ext = cam.extrinsics;
  if (!ext || cam.extrinsics_valid === false) return;
  const ex = ext.x_m;
  const ey = ext.y_m;
  const ez = ext.z_m;
  const roll = Number.isFinite(ext.roll_rad) ? ext.roll_rad : (ext.roll_deg ?? 0) * DEG_TO_RAD;
  const pitch = Number.isFinite(ext.pitch_rad) ? ext.pitch_rad : (ext.pitch_deg ?? 0) * DEG_TO_RAD;
  const yaw = Number.isFinite(ext.yaw_rad) ? ext.yaw_rad : (ext.yaw_deg ?? 0) * DEG_TO_RAD;
  if (
    !Number.isFinite(ex) ||
    !Number.isFinite(ey) ||
    !Number.isFinite(ez) ||
    !Number.isFinite(roll) ||
    !Number.isFinite(pitch) ||
    !Number.isFinite(yaw)
  ) {
    return;
  }

  // ZYX Euler mount matrix R_robot_camNwu = Rz(yaw) * Ry(pitch) * Rx(roll)
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);

  const r00 = cy * cp;
  const r01 = cy * sp * sr - sy * cr;
  const r02 = cy * sp * cr + sy * sr;
  const r10 = sy * cp;
  const r11 = sy * sp * sr + cy * cr;
  const r12 = sy * sp * cr - cy * sr;
  const r20 = -sp;
  const r21 = cp * sr;
  const r22 = cp * cr;

  const crb = Math.cos(robotYawRad);
  const srb = Math.sin(robotYawRad);
  const camLocalToField = (lx: number, ly: number, lz: number): [number, number, number] => {
    const rbx = ex + r00 * lx + r01 * ly + r02 * lz;
    const rby = ey + r10 * lx + r11 * ly + r12 * lz;
    const rbz = ez + r20 * lx + r21 * ly + r22 * lz;
    return [rx + rbx * crb - rby * srb, ry + rbx * srb + rby * crb, rbz];
  };

  const [halfW, halfH] = resolveCameraFovHalfExtents(cam, CAMERA_FRUSTUM_DEPTH_M);
  const apex = camLocalToField(0, 0, 0);
  const corners: [number, number, number][] = [
    camLocalToField(CAMERA_FRUSTUM_DEPTH_M, halfW, halfH), // Top-left
    camLocalToField(CAMERA_FRUSTUM_DEPTH_M, -halfW, halfH), // Top-right
    camLocalToField(CAMERA_FRUSTUM_DEPTH_M, -halfW, -halfH), // Bottom-right
    camLocalToField(CAMERA_FRUSTUM_DEPTH_M, halfW, -halfH), // Bottom-left
  ];
  for (let i = 0; i < 4; i += 1) {
    const c = corners[i];
    const next = corners[(i + 1) % 4];
    pushLineSegment(v, apex[0], apex[1], apex[2], c[0], c[1], c[2], ...color);
    pushLineSegment(v, c[0], c[1], c[2], next[0], next[1], next[2], ...color);
  }
  // Up-orientation chevron above far-plane top edge so mounted roll is readable at a glance
  const upTip = camLocalToField(CAMERA_FRUSTUM_DEPTH_M, 0, halfH * FRUSTUM_UP_NOTCH_RATIO);
  const topLeftMid = camLocalToField(CAMERA_FRUSTUM_DEPTH_M, halfW * 0.28, halfH);
  const topRightMid = camLocalToField(CAMERA_FRUSTUM_DEPTH_M, -halfW * 0.28, halfH);
  pushLineSegment(v, topLeftMid[0], topLeftMid[1], topLeftMid[2], upTip[0], upTip[1], upTip[2], ...color);
  pushLineSegment(v, topRightMid[0], topRightMid[1], topRightMid[2], upTip[0], upTip[1], upTip[2], ...color);
}

/**
 * Generates shared interleaved `[x, y, z, r, g, b, a]` line vertices for BOTH
 * the WebGL2 renderer and Canvas 2D software fallback:
 * floor grid, field walls, NWU origin triad, 3D AprilTag markers, fused robot chassis,
 * live 3D camera FOV frustums, and trajectory trail.
 */
export function buildSlamSceneLineVertices(
  frameMode: SlamFrameMode,
  field: FieldSpec | null | undefined,
  fusion: FusionState | null | undefined,
  theme: 'light' | 'dark',
  seenTagIds?: ReadonlySet<number>,
  trail?: readonly SlamTrailPoint[],
  cameras?: readonly CameraState[],
  showFrustums = true,
): Float32Array {
  const isDark = theme === 'dark';
  const v: number[] = [];

  const gridCol: [number, number, number, number] = isDark
    ? [0.42, 0.5, 0.62, 0.26]
    : [0.35, 0.42, 0.52, 0.25];
  const borderCol: [number, number, number, number] = isDark
    ? [0.68, 0.76, 0.88, 0.55]
    : [0.22, 0.3, 0.42, 0.6];
  const blueCol: [number, number, number, number] = isDark
    ? [0.38, 0.65, 0.98, 0.92]
    : [0.0, 0.37, 0.8, 0.9];
  const redCol: [number, number, number, number] = isDark
    ? [0.97, 0.44, 0.44, 0.92]
    : [0.78, 0.12, 0.23, 0.9];
  const okCol: [number, number, number, number] = isDark
    ? [0.18, 0.83, 0.66, 0.95]
    : [0.04, 0.48, 0.35, 0.92];
  const warnCol: [number, number, number, number] = isDark
    ? [0.96, 0.62, 0.04, 0.85]
    : [0.71, 0.33, 0.04, 0.85];
  const cyanCol: [number, number, number, number] = isDark
    ? [0.22, 0.74, 0.97, 0.85]
    : [0.01, 0.52, 0.78, 0.85];
  const tagMutedCol: [number, number, number, number] = isDark
    ? [0.46, 0.55, 0.68, 0.55]
    : [0.42, 0.49, 0.58, 0.55];
  const robotCol: [number, number, number, number] = isDark
    ? [0.93, 0.95, 0.97, 0.95]
    : [0.07, 0.09, 0.12, 0.92];
  const trailCol: [number, number, number, number] = isDark
    ? [0.22, 0.74, 0.97, 0.85]
    : [0.01, 0.52, 0.78, 0.82];

  if (frameMode === 'local_camera') {
    const minX = LOCAL_GRID_ORIGIN_X_M;
    const maxX = LOCAL_GRID_ORIGIN_X_M + SLAM_LOCAL_GRID_SPAN_M;
    const minY = LOCAL_GRID_ORIGIN_Y_M;
    const maxY = LOCAL_GRID_ORIGIN_Y_M + SLAM_LOCAL_GRID_SPAN_M;
    for (let x = minX; x <= maxX + 1e-4; x += LOCAL_GRID_STEP_M) {
      pushLineSegment(v, x, minY, 0, x, maxY, 0, ...gridCol);
    }
    for (let y = minY; y <= maxY + 1e-4; y += LOCAL_GRID_STEP_M) {
      pushLineSegment(v, minX, y, 0, maxX, y, 0, ...gridCol);
    }
    pushLineSegment(v, minX, minY, 0, maxX, minY, 0, ...borderCol);
    pushLineSegment(v, maxX, minY, 0, maxX, maxY, 0, ...borderCol);
    pushLineSegment(v, maxX, maxY, 0, minX, maxY, 0, ...borderCol);
    pushLineSegment(v, minX, maxY, 0, minX, minY, 0, ...borderCol);

    // Local camera frustum wireframe at (0, 0, LOCAL_CAMERA_Z_M) pointing +X
    const cz = LOCAL_CAMERA_Z_M;
    const fx = LOCAL_FRUSTUM_DEPTH_M;
    const hw = LOCAL_FRUSTUM_HALF_W_M;
    const hh = LOCAL_FRUSTUM_HALF_H_M;
    const corners: [number, number, number][] = [
      [fx, hw, cz + hh],
      [fx, -hw, cz + hh],
      [fx, -hw, cz - hh],
      [fx, hw, cz - hh],
    ];
    for (let i = 0; i < corners.length; i += 1) {
      const c = corners[i];
      const next = corners[(i + 1) % corners.length];
      pushLineSegment(v, 0, 0, cz, c[0], c[1], c[2], ...blueCol);
      pushLineSegment(v, c[0], c[1], c[2], next[0], next[1], next[2], ...blueCol);
    }
  } else {
    const bounds = getFieldBounds(field);
    const isCenter = bounds.origin === 'field_center';
    const startX = Math.ceil(bounds.minX / FIELD_GRID_STEP_M) * FIELD_GRID_STEP_M;
    for (let x = startX; x <= bounds.maxX + 1e-4; x += FIELD_GRID_STEP_M) {
      pushLineSegment(v, x, bounds.minY, 0, x, bounds.maxY, 0, ...gridCol);
    }
    const startY = Math.ceil(bounds.minY / FIELD_GRID_STEP_M) * FIELD_GRID_STEP_M;
    for (let y = startY; y <= bounds.maxY + 1e-4; y += FIELD_GRID_STEP_M) {
      pushLineSegment(v, bounds.minX, y, 0, bounds.maxX, y, 0, ...gridCol);
    }

    // Field floor perimeter + alliance wall accents
    const leftWall = isCenter ? redCol : blueCol;
    const rightWall = isCenter ? blueCol : redCol;
    pushLineSegment(v, bounds.minX, bounds.minY, 0, bounds.maxX, bounds.minY, 0, ...borderCol);
    pushLineSegment(v, bounds.minX, bounds.maxY, 0, bounds.maxX, bounds.maxY, 0, ...borderCol);
    pushLineSegment(v, bounds.minX, bounds.minY, 0, bounds.minX, bounds.maxY, 0, ...leftWall);
    pushLineSegment(v, bounds.maxX, bounds.minY, 0, bounds.maxX, bounds.maxY, 0, ...rightWall);

    // AprilTag 3D upright markers + facing normals
    const halfTag = FRC_APRILTAG_SIZE_M * 0.5;
    for (const tag of field?.tags ?? []) {
      const seen = Boolean(seenTagIds?.has(tag.id));
      const col = seen ? okCol : tagMutedCol;
      const nx = Math.cos(tag.yaw_rad);
      const ny = Math.sin(tag.yaw_rad);
      // Tag tangent lies perpendicular to normal in XY plane
      const tx = -ny * halfTag;
      const ty = nx * halfTag;
      const z0 = tag.z_m - halfTag;
      const z1 = tag.z_m + halfTag;
      pushLineSegment(v, tag.x_m - tx, tag.y_m - ty, z0, tag.x_m + tx, tag.y_m + ty, z0, ...col);
      pushLineSegment(v, tag.x_m + tx, tag.y_m + ty, z0, tag.x_m + tx, tag.y_m + ty, z1, ...col);
      pushLineSegment(v, tag.x_m + tx, tag.y_m + ty, z1, tag.x_m - tx, tag.y_m - ty, z1, ...col);
      pushLineSegment(v, tag.x_m - tx, tag.y_m - ty, z1, tag.x_m - tx, tag.y_m - ty, z0, ...col);
      pushLineSegment(
        v,
        tag.x_m,
        tag.y_m,
        tag.z_m,
        tag.x_m + nx * TAG_NORMAL_LEN_M,
        tag.y_m + ny * TAG_NORMAL_LEN_M,
        tag.z_m,
        ...col,
      );
    }

    // Fused 3D robot chassis wireframe + forward heading arrow
    if (fusion?.valid) {
      const rx = fusion.pose_2d.x_m;
      const ry = fusion.pose_2d.y_m;
      const yaw = fusion.pose_2d.yaw_rad;
      const c = Math.cos(yaw);
      const s = Math.sin(yaw);
      const hl = ROBOT_LENGTH_M * 0.5;
      const hw = ROBOT_WIDTH_M * 0.5;
      const toWorld = (lx: number, ly: number, lz: number): [number, number, number] => [
        rx + lx * c - ly * s,
        ry + lx * s + ly * c,
        lz,
      ];
      const basePts = [
        toWorld(hl, hw, 0.02),
        toWorld(-hl, hw, 0.02),
        toWorld(-hl, -hw, 0.02),
        toWorld(hl, -hw, 0.02),
      ];
      const topPts = [
        toWorld(hl, hw, ROBOT_HEIGHT_M),
        toWorld(-hl, hw, ROBOT_HEIGHT_M),
        toWorld(-hl, -hw, ROBOT_HEIGHT_M),
        toWorld(hl, -hw, ROBOT_HEIGHT_M),
      ];
      const chassisCol = fusion.disagreement_alert ? redCol : robotCol;
      for (let i = 0; i < 4; i += 1) {
        const next = (i + 1) % 4;
        pushLineSegment(v, ...basePts[i], ...basePts[next], ...chassisCol);
        pushLineSegment(v, ...topPts[i], ...topPts[next], ...chassisCol);
        pushLineSegment(v, ...basePts[i], ...topPts[i], ...chassisCol);
      }
      // Forward heading chevron on robot top deck
      const nose = toWorld(hl + 0.32, 0, ROBOT_HEIGHT_M);
      const tail = toWorld(0, 0, ROBOT_HEIGHT_M);
      const wingL = toWorld(hl * 0.55, hw * 0.45, ROBOT_HEIGHT_M);
      const wingR = toWorld(hl * 0.55, -hw * 0.45, ROBOT_HEIGHT_M);
      pushLineSegment(v, ...tail, ...nose, ...okCol);
      pushLineSegment(v, ...nose, ...wingL, ...okCol);
      pushLineSegment(v, ...nose, ...wingR, ...okCol);

      // Live 3D camera FOV frustums attached to the fused robot pose
      if (showFrustums && cameras && cameras.length > 0) {
        const poseByKey = new Map<string, (typeof fusion.per_camera_poses)[number]>();
        for (const pcp of fusion.per_camera_poses ?? []) {
          poseByKey.set(pcp.stable_key, pcp);
        }
        const frustumOk: [number, number, number, number] = [okCol[0], okCol[1], okCol[2], 0.78];
        const frustumWarn: [number, number, number, number] = [warnCol[0], warnCol[1], warnCol[2], 0.78];
        const frustumCyan: [number, number, number, number] = [cyanCol[0], cyanCol[1], cyanCol[2], 0.78];
        for (const cam of cameras) {
          if (!cam.enabled || cam.persisted_offline || !cam.extrinsics || cam.extrinsics_valid === false) {
            continue;
          }
          const poseCapable = isCameraPoseCapable(cam);
          const pcp = poseByKey.get(cam.stable_key);
          const trust = pcp?.pose_trust ?? cam.latest_result?.pose_trust;
          let col: [number, number, number, number];
          if (!poseCapable || trust === 'no_apriltag') {
            col = frustumCyan;
          } else if (
            trust === 'multi_tag' ||
            (pcp?.included_in_fusion &&
              cam.status === 'ok' &&
              trust !== 'single_tag_low_trust' &&
              trust !== 'single_tag_rejected' &&
              trust !== 'high_ambiguity')
          ) {
            col = frustumOk;
          } else {
            col = frustumWarn;
          }
          appendCameraFrustumWireframe(v, cam, rx, ry, yaw, col);
        }
      }
    }

    // Robot trajectory trail polyline
    if (trail && trail.length >= 2) {
      for (let i = 1; i < trail.length; i += 1) {
        pushLineSegment(
          v,
          trail[i - 1][0],
          trail[i - 1][1],
          TRAIL_Z_M,
          trail[i][0],
          trail[i][1],
          TRAIL_Z_M,
          ...trailCol,
        );
      }
    }
  }

  // WPILib NWU Origin Triad (+X red, +Y green, +Z blue)
  pushLineSegment(v, 0, 0, ORIGIN_TRIAD_Z_M, ORIGIN_TRIAD_LEN_M, 0, ORIGIN_TRIAD_Z_M, ...redCol);
  pushLineSegment(v, 0, 0, ORIGIN_TRIAD_Z_M, 0, ORIGIN_TRIAD_LEN_M, ORIGIN_TRIAD_Z_M, ...okCol);
  pushLineSegment(v, 0, 0, ORIGIN_TRIAD_Z_M, 0, 0, ORIGIN_TRIAD_Z_M + ORIGIN_TRIAD_LEN_M, ...blueCol);

  return new Float32Array(v);
}

const LINE_VERT_SHADER_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_color;
uniform mat4 u_mvp;
out vec4 v_color;
void main() {
  gl_Position = u_mvp * vec4(a_pos, 1.0);
  v_color = a_color;
}
`;

const LINE_FRAG_SHADER_SRC = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 outColor;
void main() {
  outColor = v_color;
}
`;

// Lit 3D field triangle mesh shader (key + fill directional + hemisphere ambient).
const MESH_VERT_SHADER_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec4 a_color;
uniform mat4 u_mvp;
out vec3 v_normal;
out vec4 v_color;
void main() {
  gl_Position = u_mvp * vec4(a_pos, 1.0);
  v_normal = a_normal;
  v_color = a_color;
}
`;

const MESH_FRAG_SHADER_SRC = `#version 300 es
precision mediump float;
in vec3 v_normal;
in vec4 v_color;
uniform float u_opacity;
out vec4 outColor;
void main() {
  vec3 n = normalize(v_normal);
  if (!gl_FrontFacing) n = -n;
  vec3 keyDir = normalize(vec3(0.42, -0.35, 0.84));
  vec3 fillDir = normalize(vec3(-0.55, 0.50, 0.67));
  float keyDiff = max(dot(n, keyDir), 0.0);
  float fillDiff = max(dot(n, fillDir), 0.0);
  float hemi = 0.5 + 0.5 * n.z;
  vec3 ambient = mix(vec3(0.20, 0.22, 0.26), vec3(0.42, 0.46, 0.52), hemi);
  vec3 lit = v_color.rgb * (ambient + keyDiff * 0.60 + fillDiff * 0.24);
  outColor = vec4(clamp(lit, 0.0, 1.0), clamp(v_color.a * u_opacity, 0.0, 1.0));
}
`;

// Point shader reads zero-copy 16-byte interleaved SLM1 records directly:
//   loc 0: vec3 a_pos (float32 x, y, z)
//   loc 1: vec4 a_rgba (uint8 r, g, b, confidence normalized to [0..1])
// Supports live GPU floor culling (`u_minZ`) and perspective-attenuated circular disks.
const POINT_VERT_SHADER_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_rgba;
uniform mat4 u_mvp;
uniform float u_pointScale;
uniform int u_colorMode;
uniform float u_minZ;
uniform float u_colorMinZ;
uniform float u_colorMaxZ;
out vec4 v_color;

vec3 turboColormap(float x) {
  float t = clamp(x, 0.0, 1.0);
  float r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  float g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  float b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

void main() {
  if (a_pos.z < u_minZ) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    v_color = vec4(0.0);
    return;
  }
  vec4 clip = u_mvp * vec4(a_pos, 1.0);
  gl_Position = clip;
  gl_PointSize = clamp(u_pointScale / max(clip.w, 0.5), 1.5, 18.0);
  if (u_colorMode == 1) {
    v_color = vec4(a_rgba.rgb, 0.96);
  } else if (u_colorMode == 2) {
    v_color = vec4(turboColormap(a_rgba.a), 0.96);
  } else {
    float normZ = (a_pos.z - u_colorMinZ) / max(0.05, u_colorMaxZ - u_colorMinZ);
    v_color = vec4(turboColormap(normZ), 0.96);
  }
}
`;

const POINT_FRAG_SHADER_SRC = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 outColor;
void main() {
  float r = length(gl_PointCoord - vec2(0.5));
  if (r > 0.5) discard;
  float shade = 1.0 - smoothstep(0.28, 0.5, r) * 0.20;
  float edgeAlpha = 1.0 - smoothstep(0.42, 0.5, r);
  outColor = vec4(v_color.rgb * shade, v_color.a * edgeAlpha);
}
`;

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function linkProgram(
  gl: WebGL2RenderingContext,
  vertSrc: string,
  fragSrc: string,
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

export class SlamWebGl2Renderer {
  private readonly gl: WebGL2RenderingContext;
  private readonly lineProg: WebGLProgram;
  private readonly meshProg: WebGLProgram;
  private readonly pointProg: WebGLProgram;
  private readonly lineVao: WebGLVertexArrayObject;
  private readonly lineVbo: WebGLBuffer;
  private readonly meshVao: WebGLVertexArrayObject;
  private readonly meshVbo: WebGLBuffer;
  private readonly pointVao: WebGLVertexArrayObject;
  private readonly pointVbo: WebGLBuffer;

  private readonly uLineMvp: WebGLUniformLocation | null;
  private readonly uMeshMvp: WebGLUniformLocation | null;
  private readonly uMeshOpacity: WebGLUniformLocation | null;
  private readonly uPointMvp: WebGLUniformLocation | null;
  private readonly uPointScale: WebGLUniformLocation | null;
  private readonly uColorMode: WebGLUniformLocation | null;
  private readonly uMinZ: WebGLUniformLocation | null;
  private readonly uColorMinZ: WebGLUniformLocation | null;
  private readonly uColorMaxZ: WebGLUniformLocation | null;

  private uploadedPointBytes: Uint8Array | null = null;
  private uploadedPointCount = 0;
  private uploadedMeshTriangles: Float32Array | null = null;
  private uploadedMeshVertexCount = 0;

  private constructor(
    gl: WebGL2RenderingContext,
    lineProg: WebGLProgram,
    meshProg: WebGLProgram,
    pointProg: WebGLProgram,
    lineVao: WebGLVertexArrayObject,
    lineVbo: WebGLBuffer,
    meshVao: WebGLVertexArrayObject,
    meshVbo: WebGLBuffer,
    pointVao: WebGLVertexArrayObject,
    pointVbo: WebGLBuffer,
  ) {
    this.gl = gl;
    this.lineProg = lineProg;
    this.meshProg = meshProg;
    this.pointProg = pointProg;
    this.lineVao = lineVao;
    this.lineVbo = lineVbo;
    this.meshVao = meshVao;
    this.meshVbo = meshVbo;
    this.pointVao = pointVao;
    this.pointVbo = pointVbo;

    this.uLineMvp = gl.getUniformLocation(lineProg, 'u_mvp');
    this.uMeshMvp = gl.getUniformLocation(meshProg, 'u_mvp');
    this.uMeshOpacity = gl.getUniformLocation(meshProg, 'u_opacity');
    this.uPointMvp = gl.getUniformLocation(pointProg, 'u_mvp');
    this.uPointScale = gl.getUniformLocation(pointProg, 'u_pointScale');
    this.uColorMode = gl.getUniformLocation(pointProg, 'u_colorMode');
    this.uMinZ = gl.getUniformLocation(pointProg, 'u_minZ');
    this.uColorMinZ = gl.getUniformLocation(pointProg, 'u_colorMinZ');
    this.uColorMaxZ = gl.getUniformLocation(pointProg, 'u_colorMaxZ');
  }

  static tryCreate(canvas: HTMLCanvasElement): SlamWebGl2Renderer | null {
    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      depth: true,
      preserveDrawingBuffer: false,
    });
    if (!gl) return null;

    const lineProg = linkProgram(gl, LINE_VERT_SHADER_SRC, LINE_FRAG_SHADER_SRC);
    const meshProg = linkProgram(gl, MESH_VERT_SHADER_SRC, MESH_FRAG_SHADER_SRC);
    const pointProg = linkProgram(gl, POINT_VERT_SHADER_SRC, POINT_FRAG_SHADER_SRC);
    if (!lineProg || !meshProg || !pointProg) {
      if (lineProg) gl.deleteProgram(lineProg);
      if (meshProg) gl.deleteProgram(meshProg);
      if (pointProg) gl.deleteProgram(pointProg);
      return null;
    }

    const lineVao = gl.createVertexArray();
    const lineVbo = gl.createBuffer();
    const meshVao = gl.createVertexArray();
    const meshVbo = gl.createBuffer();
    const pointVao = gl.createVertexArray();
    const pointVbo = gl.createBuffer();
    if (!lineVao || !lineVbo || !meshVao || !meshVbo || !pointVao || !pointVbo) {
      if (lineVao) gl.deleteVertexArray(lineVao);
      if (lineVbo) gl.deleteBuffer(lineVbo);
      if (meshVao) gl.deleteVertexArray(meshVao);
      if (meshVbo) gl.deleteBuffer(meshVbo);
      if (pointVao) gl.deleteVertexArray(pointVao);
      if (pointVbo) gl.deleteBuffer(pointVbo);
      gl.deleteProgram(lineProg);
      gl.deleteProgram(meshProg);
      gl.deleteProgram(pointProg);
      return null;
    }

    // Line VAO: [x, y, z, r, g, b, a] float32
    gl.bindVertexArray(lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, LINE_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(
      1,
      4,
      gl.FLOAT,
      false,
      LINE_VERTEX_STRIDE_BYTES,
      3 * Float32Array.BYTES_PER_ELEMENT,
    );

    // 3D Field Mesh VAO: [x, y, z, nx, ny, nz, r, g, b, a] float32
    gl.bindVertexArray(meshVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, meshVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FIELD_MESH_VERTEX_STRIDE_BYTES, MESH_POS_OFFSET_BYTES);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FIELD_MESH_VERTEX_STRIDE_BYTES, MESH_NORMAL_OFFSET_BYTES);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, FIELD_MESH_VERTEX_STRIDE_BYTES, MESH_COLOR_OFFSET_BYTES);

    // Point VAO: zero-copy interleaved 16-byte SLM1 records
    gl.bindVertexArray(pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, pointVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(
      0,
      3,
      gl.FLOAT,
      false,
      SLM1_POINT_STRIDE_BYTES,
      SLM1_POINT_OFFSET_X_M,
    );
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(
      1,
      4,
      gl.UNSIGNED_BYTE,
      true,
      SLM1_POINT_STRIDE_BYTES,
      SLM1_POINT_OFFSET_R,
    );
    gl.bindVertexArray(null);

    return new SlamWebGl2Renderer(
      gl,
      lineProg,
      meshProg,
      pointProg,
      lineVao,
      lineVbo,
      meshVao,
      meshVbo,
      pointVao,
      pointVbo,
    );
  }

  private drawFieldMeshRange(
    mvp: Float32Array,
    fieldMesh: FieldMesh3d,
    opacity: number,
    writeDepth: boolean,
    firstVertex: number,
    vertexCount: number,
  ): void {
    const gl = this.gl;
    if (fieldMesh.vertexCount <= 0 || vertexCount <= 0 || opacity <= 0) return;
    if (this.uploadedMeshTriangles !== fieldMesh.triangles) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.meshVbo);
      gl.bufferData(gl.ARRAY_BUFFER, fieldMesh.triangles, gl.STATIC_DRAW);
      this.uploadedMeshTriangles = fieldMesh.triangles;
      this.uploadedMeshVertexCount = fieldMesh.vertexCount;
    }
    const clampedFirst = Math.max(0, Math.min(firstVertex, this.uploadedMeshVertexCount));
    const clampedCount = Math.max(
      0,
      Math.min(vertexCount, this.uploadedMeshVertexCount - clampedFirst),
    );
    if (clampedCount <= 0) return;

    gl.depthMask(writeDepth);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.0, 1.0);
    gl.useProgram(this.meshProg);
    gl.uniformMatrix4fv(this.uMeshMvp, false, mvp);
    gl.uniform1f(this.uMeshOpacity, opacity);
    gl.bindVertexArray(this.meshVao);
    gl.drawArrays(gl.TRIANGLES, clampedFirst, clampedCount);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);
  }

  render(
    cam: SlamCameraState,
    cloud: SlamCloudData | null,
    frameMode: SlamFrameMode,
    field: FieldSpec | null | undefined,
    fusion: FusionState | null | undefined,
    options: SlamRender3dOptions,
  ): void {
    const gl = this.gl;
    if (gl.isContextLost()) return;

    const pixelW = Math.max(1, Math.round(options.logicalWidth * options.dpr));
    const pixelH = Math.max(1, Math.round(options.logicalHeight * options.dpr));
    if (gl.canvas.width !== pixelW || gl.canvas.height !== pixelH) {
      gl.canvas.width = pixelW;
      gl.canvas.height = pixelH;
    }
    gl.viewport(0, 0, pixelW, pixelH);

    if (options.theme === 'dark') {
      gl.clearColor(0.067, 0.071, 0.075, 1.0); // Matches #111213
    } else {
      gl.clearColor(0.957, 0.961, 0.969, 1.0); // Matches #F4F5F7
    }
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const mvp = buildViewProjectionMatrix(cam, options.logicalWidth / Math.max(1, options.logicalHeight));

    const fieldOpacity =
      frameMode === 'field' && typeof options.fieldOpacity === 'number'
        ? Math.max(0, Math.min(1, options.fieldOpacity))
        : 0;
    const activeFieldMesh =
      fieldOpacity > 0 && options.fieldMesh && options.fieldMesh.vertexCount > 0
        ? options.fieldMesh
        : null;
    const solidFieldFirst =
      activeFieldMesh !== null && fieldOpacity >= SOLID_DEPTH_WRITE_OPACITY_THRESHOLD;

    const opaqueVerts =
      activeFieldMesh !== null
        ? Math.max(
            0,
            Math.min(
              activeFieldMesh.vertexCount,
              activeFieldMesh.opaqueVertexCount ?? activeFieldMesh.vertexCount,
            ),
          )
        : 0;
    const blendVerts = activeFieldMesh !== null ? activeFieldMesh.vertexCount - opaqueVerts : 0;

    // 1a. Solid opaque 3D field mesh first (writes depth so occluded SLAM points test cleanly,
    // while keeping translucent polycarbonate glass for pass 3 so voxels stay visible behind glass)
    if (activeFieldMesh && solidFieldFirst && opaqueVerts > 0) {
      this.drawFieldMeshRange(mvp, activeFieldMesh, fieldOpacity, true, 0, opaqueVerts);
    }

    // 1b. Field grid, walls, NWU origin triad, AprilTags, robot wireframe, camera frustums, trail
    const lineVerts = buildSlamSceneLineVertices(
      frameMode,
      field,
      fusion,
      options.theme,
      options.seenTagIds,
      options.trail,
      options.cameras,
      options.showFrustums !== false,
    );
    if (lineVerts.length > 0) {
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.uLineMvp, false, mvp);
      gl.bindVertexArray(this.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
      gl.bufferData(gl.ARRAY_BUFFER, lineVerts, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, lineVerts.length / LINE_VERTEX_FLOATS);
    }

    // 2. Zero-copy SLM1 voxel point cloud
    if (cloud && cloud.point_count > 0) {
      if (this.uploadedPointBytes !== cloud.pointBytes) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.pointVbo);
        gl.bufferData(gl.ARRAY_BUFFER, cloud.pointBytes, gl.DYNAMIC_DRAW);
        this.uploadedPointBytes = cloud.pointBytes;
        this.uploadedPointCount = cloud.point_count;
      }
      const modeInt =
        options.colorMode === 'rgb' ? 1 : options.colorMode === 'confidence' ? 2 : 0;
      const colorMinZ = Number.isFinite(cloud.min_z_m) ? cloud.min_z_m : DEFAULT_CLOUD_MIN_Z_M;
      const colorMaxZ =
        Number.isFinite(cloud.max_z_m) && cloud.max_z_m > colorMinZ + MIN_Z_SPAN_M
          ? cloud.max_z_m
          : Math.max(colorMinZ + 1.0, DEFAULT_CLOUD_MAX_Z_M);
      const minObstacleZ =
        typeof options.minObstacleZM === 'number' && Number.isFinite(options.minObstacleZM)
          ? options.minObstacleZM
          : DEFAULT_SLAM_MIN_OBSTACLE_Z_M;
      const cullMinZ = options.hideFloor ? minObstacleZ : FLOOR_CULL_DISABLED_Z_M;
      const pointScale = options.pointSizePx * options.dpr * POINT_PERSPECTIVE_SCALE_M;

      gl.useProgram(this.pointProg);
      gl.uniformMatrix4fv(this.uPointMvp, false, mvp);
      gl.uniform1f(this.uPointScale, pointScale);
      gl.uniform1i(this.uColorMode, modeInt);
      gl.uniform1f(this.uMinZ, cullMinZ);
      gl.uniform1f(this.uColorMinZ, colorMinZ);
      gl.uniform1f(this.uColorMaxZ, colorMaxZ);
      gl.bindVertexArray(this.pointVao);
      gl.drawArrays(gl.POINTS, 0, this.uploadedPointCount);
    }

    // 3. Translucent field pass last (no depth write):
    // - Ghost mode renders the full field mesh translucent over voxels.
    // - Solid mode renders blended glass/polycarbonate panels so SLAM voxels behind glass stay bright.
    if (activeFieldMesh && !solidFieldFirst) {
      this.drawFieldMeshRange(
        mvp,
        activeFieldMesh,
        fieldOpacity,
        false,
        0,
        activeFieldMesh.vertexCount,
      );
    } else if (activeFieldMesh && solidFieldFirst && blendVerts > 0) {
      this.drawFieldMeshRange(
        mvp,
        activeFieldMesh,
        fieldOpacity,
        false,
        opaqueVerts,
        blendVerts,
      );
    }

    gl.bindVertexArray(null);
  }

  destroy(): void {
    const gl = this.gl;
    gl.deleteVertexArray(this.lineVao);
    gl.deleteBuffer(this.lineVbo);
    gl.deleteVertexArray(this.meshVao);
    gl.deleteBuffer(this.meshVbo);
    gl.deleteVertexArray(this.pointVao);
    gl.deleteBuffer(this.pointVbo);
    gl.deleteProgram(this.lineProg);
    gl.deleteProgram(this.meshProg);
    gl.deleteProgram(this.pointProg);
    this.uploadedPointBytes = null;
    this.uploadedPointCount = 0;
    this.uploadedMeshTriangles = null;
    this.uploadedMeshVertexCount = 0;
  }
}

/**
 * Software Canvas 2D projection fallback when WebGL2 is unavailable (e.g. headless
 * browsers without GPU or restricted environments). Projects identical scene lines
 * and SLM1 point cloud records in WPILib NWU.
 */
export function renderSlamCloud2dFallback(
  ctx: CanvasRenderingContext2D,
  cam: SlamCameraState,
  cloud: SlamCloudData | null,
  frameMode: SlamFrameMode,
  field: FieldSpec | null | undefined,
  fusion: FusionState | null | undefined,
  options: SlamRender3dOptions,
): void {
  const cw = options.logicalWidth;
  const ch = options.logicalHeight;
  if (cw <= 0 || ch <= 0) return;

  ctx.fillStyle = options.theme === 'dark' ? '#111213' : '#F4F5F7';
  ctx.fillRect(0, 0, cw, ch);

  const mvp = buildViewProjectionMatrix(cam, cw / Math.max(1, ch));

  // 0. Optional lightweight lit 3D field mesh triangles in Canvas 2D software mode
  const fieldOpacity =
    frameMode === 'field' && typeof options.fieldOpacity === 'number'
      ? Math.max(0, Math.min(1, options.fieldOpacity))
      : 0;
  const mesh = options.fieldMesh;
  if (mesh && fieldOpacity > 0 && mesh.triangleCount > 0) {
    const triStride = Math.max(1, Math.ceil(mesh.triangleCount / MAX_SOFTWARE_FIELD_TRIANGLES));
    const tris = mesh.triangles;
    const floatsPerTri = FIELD_MESH_VERTEX_FLOATS * 3;
    for (let t = 0; t < mesh.triangleCount; t += triStride) {
      const base = t * floatsPerTri;
      const p0 = projectPointToScreen(mvp, tris[base], tris[base + 1], tris[base + 2], cw, ch);
      const p1 = projectPointToScreen(
        mvp,
        tris[base + FIELD_MESH_VERTEX_FLOATS],
        tris[base + FIELD_MESH_VERTEX_FLOATS + 1],
        tris[base + FIELD_MESH_VERTEX_FLOATS + 2],
        cw,
        ch,
      );
      const p2 = projectPointToScreen(
        mvp,
        tris[base + FIELD_MESH_VERTEX_FLOATS * 2],
        tris[base + FIELD_MESH_VERTEX_FLOATS * 2 + 1],
        tris[base + FIELD_MESH_VERTEX_FLOATS * 2 + 2],
        cw,
        ch,
      );
      if (!p0 || !p1 || !p2) continue;
      const nx = tris[base + 3];
      const ny = tris[base + 4];
      const nz = tris[base + 5];
      const shade = Math.max(0.28, Math.min(1.0, 0.36 + Math.max(0, nx * 0.42 - ny * 0.35 + nz * 0.84) * 0.62));
      const r = Math.round(tris[base + 6] * shade * MAX_BYTE_CHANNEL);
      const g = Math.round(tris[base + 7] * shade * MAX_BYTE_CHANNEL);
      const b = Math.round(tris[base + 8] * shade * MAX_BYTE_CHANNEL);
      const a = Math.max(0, Math.min(1, tris[base + 9] * fieldOpacity));
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${a.toFixed(2)})`;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.closePath();
      if (typeof ctx.fill === 'function') {
        ctx.fill();
      }
    }
  }

  // 1. Project shared 3D scene line segments
  const lineVerts = buildSlamSceneLineVertices(
    frameMode,
    field,
    fusion,
    options.theme,
    options.seenTagIds,
    options.trail,
    options.cameras,
    options.showFrustums !== false,
  );
  ctx.lineWidth = 1.25;
  for (let i = 0; i + LINE_VERTEX_FLOATS * 2 <= lineVerts.length; i += LINE_VERTEX_FLOATS * 2) {
    const p0 = projectPointToScreen(
      mvp,
      lineVerts[i],
      lineVerts[i + 1],
      lineVerts[i + 2],
      cw,
      ch,
    );
    const p1 = projectPointToScreen(
      mvp,
      lineVerts[i + LINE_VERTEX_FLOATS],
      lineVerts[i + LINE_VERTEX_FLOATS + 1],
      lineVerts[i + LINE_VERTEX_FLOATS + 2],
      cw,
      ch,
    );
    if (!p0 || !p1) continue;
    const r = Math.round(lineVerts[i + 3] * MAX_BYTE_CHANNEL);
    const g = Math.round(lineVerts[i + 4] * MAX_BYTE_CHANNEL);
    const b = Math.round(lineVerts[i + 5] * MAX_BYTE_CHANNEL);
    const a = lineVerts[i + 6];
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${a.toFixed(2)})`;
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
  }

  // 2. Project SLM1 voxel points
  if (!cloud || cloud.point_count <= 0) return;
  const stride = Math.max(1, Math.ceil(cloud.point_count / MAX_SOFTWARE_RENDER_POINTS));
  const view = cloud.pointView;
  const minZ = Number.isFinite(cloud.min_z_m) ? cloud.min_z_m : DEFAULT_CLOUD_MIN_Z_M;
  const maxZ =
    Number.isFinite(cloud.max_z_m) && cloud.max_z_m > minZ + MIN_Z_SPAN_M
      ? cloud.max_z_m
      : Math.max(minZ + 1.0, DEFAULT_CLOUD_MAX_Z_M);
  const invZSpan = 1.0 / Math.max(MIN_Z_SPAN_M, maxZ - minZ);
  const baseSize = Math.max(1.5, options.pointSizePx);
  const minObstacleZ =
    typeof options.minObstacleZM === 'number' && Number.isFinite(options.minObstacleZM)
      ? options.minObstacleZM
      : DEFAULT_SLAM_MIN_OBSTACLE_Z_M;
  const cullMinZ = options.hideFloor ? minObstacleZ : FLOOR_CULL_DISABLED_Z_M;
  const canDrawArc = typeof ctx.arc === 'function' && typeof ctx.fill === 'function';

  for (let idx = 0; idx < cloud.point_count; idx += stride) {
    const off = idx * SLM1_POINT_STRIDE_BYTES;
    const x = view.getFloat32(off + SLM1_POINT_OFFSET_X_M, true);
    const y = view.getFloat32(off + SLM1_POINT_OFFSET_Y_M, true);
    const z = view.getFloat32(off + SLM1_POINT_OFFSET_Z_M, true);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (z < cullMinZ) continue;
    const proj = projectPointToScreen(mvp, x, y, z, cw, ch);
    if (!proj) continue;
    if (proj[0] < -baseSize || proj[0] > cw + baseSize || proj[1] < -baseSize || proj[1] > ch + baseSize) {
      continue;
    }

    let r: number;
    let g: number;
    let b: number;
    if (options.colorMode === 'rgb') {
      r = view.getUint8(off + SLM1_POINT_OFFSET_R);
      g = view.getUint8(off + SLM1_POINT_OFFSET_G);
      b = view.getUint8(off + SLM1_POINT_OFFSET_B);
    } else if (options.colorMode === 'confidence') {
      const conf = view.getUint8(off + SLM1_POINT_OFFSET_CONFIDENCE);
      [r, g, b] = sampleTurboRgb(conf);
    } else {
      const normZ = Math.max(0, Math.min(1, (z - minZ) * invZSpan));
      [r, g, b] = sampleTurboRgb(Math.round(normZ * MAX_BYTE_CHANNEL));
    }
    const sz = Math.max(1.5, Math.min(18, (baseSize * POINT_PERSPECTIVE_SCALE_M) / Math.max(0.5, proj[3])));
    ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    if (canDrawArc) {
      ctx.beginPath();
      ctx.arc(proj[0], proj[1], sz * 0.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillRect(proj[0] - sz * 0.5, proj[1] - sz * 0.5, sz, sz);
    }
  }
}
