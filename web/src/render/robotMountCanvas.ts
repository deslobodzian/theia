import {DEG_TO_RAD} from '../types';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface MountPosePreview {
  x_m: number;
  y_m: number;
  z_m: number;
  roll_deg: number;
  pitch_deg: number;
  yaw_deg: number;
}

export interface OrbitCameraAngles {
  azimuth_deg: number;
  elevation_deg: number;
}

export type MountViewPresetId = 'iso' | 'top' | 'side' | 'front';

export const MOUNT_VIEW_PRESETS: Record<
  MountViewPresetId,
  {label: string; angles: OrbitCameraAngles}
> = {
  iso: {label: '3D', angles: {azimuth_deg: -42, elevation_deg: 28}},
  top: {label: 'Top', angles: {azimuth_deg: -90, elevation_deg: 89}},
  side: {label: 'Side', angles: {azimuth_deg: -90, elevation_deg: 4}},
  front: {label: 'Front', angles: {azimuth_deg: 0, elevation_deg: 8}},
};

// Typical FRC swerve robot chassis dimensions (meters, WPILib NWU origin at carpet center).
const ROBOT_LENGTH_M = 0.76;
const ROBOT_WIDTH_M = 0.76;
const BUMPER_BOTTOM_Z_M = 0.04;
const BUMPER_TOP_Z_M = 0.17;
const DECK_INSET_M = 0.08;
const DECK_TOP_Z_M = 0.19;

// Carpet reference grid and NWU origin axis triad sizing (meters).
const FLOOR_HALF_EXTENT_M = 0.75;
const FLOOR_GRID_STEP_M = 0.25;
const ORIGIN_AXIS_LEN_M = 0.56;

// Camera enclosure & FOV frustum preview sizing (meters / degrees).
const CAM_BODY_LENGTH_M = 0.055;
const CAM_BODY_WIDTH_M = 0.07;
const CAM_BODY_HEIGHT_M = 0.05;
const CAM_LENS_OFFSET_M = 0.042;
const CAM_UP_FIN_HEIGHT_M = 0.055;
const FRUSTUM_DEPTH_M = 0.52;
const FRUSTUM_HALF_HFOV_DEG = 34;
const FRUSTUM_HALF_VFOV_DEG = 21;
const OPTICAL_RAY_LEN_M = 0.62;

// Perspective projection constants.
const BASE_SCENE_RADIUS_M = 0.82;
const CAMERA_DISTANCE_SCALE = 3.1;
const PERSPECTIVE_FOCAL_FACTOR = 1.65;
const MIN_DEPTH_CLAMP_M = 0.1;

interface ThemeColors {
  canvasBg: string;
  gridLine: string;
  chassisFill: string;
  chassisTop: string;
  chassisStroke: string;
  frontAccent: string;
  axisX: string;
  axisY: string;
  axisZ: string;
  ink: string;
  inkMuted: string;
  camBody: string;
  camStroke: string;
  frustumFill: string;
  frustumStroke: string;
  rayAccent: string;
}

interface ProjectedPoint {
  sx: number;
  sy: number;
  depth: number;
}

interface DrawableFace {
  points: ProjectedPoint[];
  fill: string;
  stroke: string;
  lineWidth: number;
  depth: number;
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return {x: a.x + b.x, y: a.y + b.y, z: a.z + b.z};
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return {x: a.x - b.x, y: a.y - b.y, z: a.z - b.z};
}

function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function norm3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-9) return {x: 0, y: 0, z: 0};
  return {x: v.x / len, y: v.y / len, z: v.z / len};
}

/**
 * Applies WPILib NWU intrinsic ZYX (extrinsic XYZ) rotation Rz(yaw) * Ry(pitch) * Rx(roll)
 * to a local vector in the camera's NWU frame (+X optical forward, +Y left, +Z up).
 */
export function applyWpiRotation(
  local: Vec3,
  roll_deg: number,
  pitch_deg: number,
  yaw_deg: number,
): Vec3 {
  const r = roll_deg * DEG_TO_RAD;
  const p = pitch_deg * DEG_TO_RAD;
  const y = yaw_deg * DEG_TO_RAD;

  // 1. Rx(roll)
  const cr = Math.cos(r);
  const sr = Math.sin(r);
  const x1 = local.x;
  const y1 = cr * local.y - sr * local.z;
  const z1 = sr * local.y + cr * local.z;

  // 2. Ry(pitch): +pitch tilts +X down toward -Z
  const cp = Math.cos(p);
  const sp = Math.sin(p);
  const x2 = cp * x1 + sp * z1;
  const y2 = y1;
  const z2 = -sp * x1 + cp * z1;

  // 3. Rz(yaw): +yaw rotates +X counter-clockwise toward +Y
  const cy = Math.cos(y);
  const sy = Math.sin(y);
  return {
    x: cy * x2 - sy * y2,
    y: sy * x2 + cy * y2,
    z: z2,
  };
}

function readThemeColors(canvas: HTMLCanvasElement): ThemeColors {
  const isDark = document.documentElement.dataset.theme === 'dark';
  const cs = getComputedStyle(canvas);
  const readVar = (name: string, fallback: string) =>
    cs.getPropertyValue(name).trim() || fallback;

  return {
    canvasBg: readVar('--surface-alt', isDark ? '#19212c' : '#f1f3f6'),
    gridLine: isDark ? 'rgba(147, 163, 184, 0.14)' : 'rgba(82, 96, 113, 0.14)',
    chassisFill: isDark ? '#233040' : '#dce3ec',
    chassisTop: isDark ? '#2b3a4d' : '#e8edf4',
    chassisStroke: isDark ? '#4a5d75' : '#94a3b8',
    frontAccent: readVar('--primary', isDark ? '#60a5fa' : '#005fcc'),
    axisX: readVar('--fault', isDark ? '#f87171' : '#c81e3a'),
    axisY: readVar('--ok', isDark ? '#2dd4a8' : '#0a7a59'),
    axisZ: readVar('--primary', isDark ? '#60a5fa' : '#005fcc'),
    ink: readVar('--ink', isDark ? '#edf2f7' : '#111827'),
    inkMuted: readVar('--ink-muted', isDark ? '#93a3b8' : '#526071'),
    camBody: isDark ? '#e2e8f0' : '#1e293b',
    camStroke: isDark ? '#0f172a' : '#0f172a',
    frustumFill: isDark ? 'rgba(96, 165, 250, 0.18)' : 'rgba(0, 95, 204, 0.14)',
    frustumStroke: isDark ? 'rgba(147, 197, 253, 0.62)' : 'rgba(0, 95, 204, 0.48)',
    rayAccent: readVar('--warn', isDark ? '#f59e0b' : '#b45309'),
  };
}

function makeProjector(
  width: number,
  height: number,
  angles: OrbitCameraAngles,
  target: Vec3,
  sceneRadius: number,
): (p: Vec3) => ProjectedPoint {
  const az = angles.azimuth_deg * DEG_TO_RAD;
  const el = angles.elevation_deg * DEG_TO_RAD;
  const dist = sceneRadius * CAMERA_DISTANCE_SCALE;

  // Viewer position in WPILib NWU around target.
  const camPos: Vec3 = {
    x: target.x + dist * Math.cos(el) * Math.cos(az),
    y: target.y + dist * Math.cos(el) * Math.sin(az),
    z: target.z + dist * Math.sin(el),
  };

  const forward = norm3(sub3(target, camPos));
  // Keep top-down view stable when looking straight down along -Z.
  const worldUp: Vec3 =
    Math.abs(forward.z) > 0.99 ? {x: 1, y: 0, z: 0} : {x: 0, y: 0, z: 1};
  const right = norm3(cross3(forward, worldUp));
  const up = cross3(right, forward);

  const focal = Math.min(width, height) * PERSPECTIVE_FOCAL_FACTOR;
  const cx = width * 0.5;
  const cy = height * 0.54;

  return (world: Vec3): ProjectedPoint => {
    const rel = sub3(world, camPos);
    const depth = Math.max(MIN_DEPTH_CLAMP_M, dot3(rel, forward));
    const rx = dot3(rel, right);
    const ry = dot3(rel, up);
    const scale = focal / depth;
    return {
      sx: cx + rx * scale,
      sy: cy - ry * scale,
      depth,
    };
  };
}

function buildBoxFaces(
  corners: Vec3[],
  project: (p: Vec3) => ProjectedPoint,
  fill: string,
  topFill: string,
  stroke: string,
  lineWidth: number,
): DrawableFace[] {
  // corners: 0..3 bottom (counter-clockwise), 4..7 top (matching indices)
  const projected = corners.map(project);
  const faceIndices: [number[], string][] = [
    [[0, 1, 2, 3], fill],
    [[4, 5, 6, 7], topFill],
    [[0, 1, 5, 4], fill],
    [[1, 2, 6, 5], fill],
    [[2, 3, 7, 6], fill],
    [[3, 0, 4, 7], fill],
  ];

  return faceIndices.map(([idxs, f]) => {
    const pts = idxs.map((i) => projected[i]);
    const depth = pts.reduce((acc, p) => acc + p.depth, 0) / pts.length;
    return {points: pts, fill: f, stroke, lineWidth, depth};
  });
}

function drawFace(ctx: CanvasRenderingContext2D, face: DrawableFace) {
  ctx.beginPath();
  face.points.forEach((pt, idx) => {
    if (idx === 0) ctx.moveTo(pt.sx, pt.sy);
    else ctx.lineTo(pt.sx, pt.sy);
  });
  ctx.closePath();
  if (face.fill) {
    ctx.fillStyle = face.fill;
    ctx.fill();
  }
  if (face.stroke) {
    ctx.strokeStyle = face.stroke;
    ctx.lineWidth = face.lineWidth;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }
}

function drawArrow3D(
  ctx: CanvasRenderingContext2D,
  project: (p: Vec3) => ProjectedPoint,
  from: Vec3,
  to: Vec3,
  color: string,
  label: string,
  lineWidth = 2,
) {
  const p0 = project(from);
  const p1 = project(to);
  const dx = p1.sx - p0.sx;
  const dy = p1.sy - p0.sy;
  const len = Math.hypot(dx, dy);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(p0.sx, p0.sy);
  ctx.lineTo(p1.sx, p1.sy);
  ctx.stroke();

  if (len > 8) {
    const ux = dx / len;
    const uy = dy / len;
    const headLen = 7;
    const headW = 3.5;
    ctx.beginPath();
    ctx.moveTo(p1.sx, p1.sy);
    ctx.lineTo(p1.sx - ux * headLen - uy * headW, p1.sy - uy * headLen + ux * headW);
    ctx.lineTo(p1.sx - ux * headLen + uy * headW, p1.sy - uy * headLen - ux * headW);
    ctx.closePath();
    ctx.fill();

    if (label) {
      ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, p1.sx + ux * 13, p1.sy + uy * 13);
    }
  }
  ctx.restore();
}

export function renderRobotMount3D(
  canvas: HTMLCanvasElement,
  mount: MountPosePreview | null,
  angles: OrbitCameraAngles,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 360;
  const cssH = canvas.clientHeight || 220;
  const targetW = Math.max(1, Math.round(cssW * dpr));
  const targetH = Math.max(1, Math.round(cssH * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  ctx.save();
  ctx.scale(dpr, dpr);

  const colors = readThemeColors(canvas);
  ctx.fillStyle = colors.canvasBg;
  ctx.fillRect(0, 0, cssW, cssH);

  // Expand scene radius smoothly if camera mount is far outside the standard robot footprint.
  const camExtent = mount
    ? Math.max(Math.abs(mount.x_m), Math.abs(mount.y_m), Math.abs(mount.z_m)) + 0.45
    : BASE_SCENE_RADIUS_M;
  const sceneRadius = Math.max(BASE_SCENE_RADIUS_M, Math.min(camExtent, 3.2));
  const target: Vec3 = {
    x: mount ? mount.x_m * 0.22 : 0,
    y: mount ? mount.y_m * 0.22 : 0,
    z: mount ? Math.max(0.14, Math.min(mount.z_m * 0.45, 0.8)) : 0.16,
  };

  const project = makeProjector(cssW, cssH, angles, target, sceneRadius);

  // 1. Carpet floor grid (Z = 0)
  const floorExtent = Math.max(
    FLOOR_HALF_EXTENT_M,
    Math.ceil(sceneRadius / FLOOR_GRID_STEP_M) * FLOOR_GRID_STEP_M,
  );
  ctx.save();
  ctx.strokeStyle = colors.gridLine;
  ctx.lineWidth = 1;
  for (let g = -floorExtent; g <= floorExtent + 1e-6; g += FLOOR_GRID_STEP_M) {
    const a1 = project({x: g, y: -floorExtent, z: 0});
    const a2 = project({x: g, y: floorExtent, z: 0});
    ctx.beginPath();
    ctx.moveTo(a1.sx, a1.sy);
    ctx.lineTo(a2.sx, a2.sy);
    ctx.stroke();

    const b1 = project({x: -floorExtent, y: g, z: 0});
    const b2 = project({x: floorExtent, y: g, z: 0});
    ctx.beginPath();
    ctx.moveTo(b1.sx, b1.sy);
    ctx.lineTo(b2.sx, b2.sy);
    ctx.stroke();
  }
  ctx.restore();

  // 2. Robot chassis bumper + inner deck
  const hx = ROBOT_LENGTH_M / 2;
  const hy = ROBOT_WIDTH_M / 2;
  const bumperCorners: Vec3[] = [
    {x: -hx, y: -hy, z: BUMPER_BOTTOM_Z_M},
    {x: hx, y: -hy, z: BUMPER_BOTTOM_Z_M},
    {x: hx, y: hy, z: BUMPER_BOTTOM_Z_M},
    {x: -hx, y: hy, z: BUMPER_BOTTOM_Z_M},
    {x: -hx, y: -hy, z: BUMPER_TOP_Z_M},
    {x: hx, y: -hy, z: BUMPER_TOP_Z_M},
    {x: hx, y: hy, z: BUMPER_TOP_Z_M},
    {x: -hx, y: hy, z: BUMPER_TOP_Z_M},
  ];
  const ix = hx - DECK_INSET_M;
  const iy = hy - DECK_INSET_M;
  const deckCorners: Vec3[] = [
    {x: -ix, y: -iy, z: BUMPER_TOP_Z_M},
    {x: ix, y: -iy, z: BUMPER_TOP_Z_M},
    {x: ix, y: iy, z: BUMPER_TOP_Z_M},
    {x: -ix, y: iy, z: BUMPER_TOP_Z_M},
    {x: -ix, y: -iy, z: DECK_TOP_Z_M},
    {x: ix, y: -iy, z: DECK_TOP_Z_M},
    {x: ix, y: iy, z: DECK_TOP_Z_M},
    {x: -ix, y: iy, z: DECK_TOP_Z_M},
  ];

  const faces: DrawableFace[] = [
    ...buildBoxFaces(
      bumperCorners,
      project,
      colors.chassisFill,
      colors.chassisTop,
      colors.chassisStroke,
      1,
    ),
    ...buildBoxFaces(
      deckCorners,
      project,
      colors.chassisFill,
      colors.chassisTop,
      colors.chassisStroke,
      1,
    ),
  ];

  // 3. Camera body & translucent FOV frustum faces (if mount pose is valid)
  let camPos: Vec3 | null = null;
  let camFwd: Vec3 | null = null;
  let camUp: Vec3 | null = null;

  if (mount) {
    camPos = {x: mount.x_m, y: mount.y_m, z: mount.z_m};
    const toWorld = (local: Vec3) =>
      add3(
        camPos!,
        applyWpiRotation(local, mount.roll_deg, mount.pitch_deg, mount.yaw_deg),
      );

    camFwd = applyWpiRotation(
      {x: 1, y: 0, z: 0},
      mount.roll_deg,
      mount.pitch_deg,
      mount.yaw_deg,
    );
    camUp = applyWpiRotation(
      {x: 0, y: 0, z: 1},
      mount.roll_deg,
      mount.pitch_deg,
      mount.yaw_deg,
    );

    const cl = CAM_BODY_LENGTH_M / 2;
    const cw = CAM_BODY_WIDTH_M / 2;
    const ch = CAM_BODY_HEIGHT_M / 2;
    const camCorners = [
      {x: -cl, y: -cw, z: -ch},
      {x: cl, y: -cw, z: -ch},
      {x: cl, y: cw, z: -ch},
      {x: -cl, y: cw, z: -ch},
      {x: -cl, y: -cw, z: ch},
      {x: cl, y: -cw, z: ch},
      {x: cl, y: cw, z: ch},
      {x: -cl, y: cw, z: ch},
    ].map(toWorld);

    faces.push(
      ...buildBoxFaces(
        camCorners,
        project,
        colors.camBody,
        colors.camBody,
        colors.camStroke,
        1,
      ),
    );

    // Translucent 3D camera FOV frustum pyramid from lens center
    const lensOrigin = toWorld({x: CAM_LENS_OFFSET_M, y: 0, z: 0});
    const halfW = FRUSTUM_DEPTH_M * Math.tan(FRUSTUM_HALF_HFOV_DEG * DEG_TO_RAD);
    const halfH = FRUSTUM_DEPTH_M * Math.tan(FRUSTUM_HALF_VFOV_DEG * DEG_TO_RAD);
    const fTL = toWorld({x: FRUSTUM_DEPTH_M, y: halfW, z: halfH});
    const fTR = toWorld({x: FRUSTUM_DEPTH_M, y: -halfW, z: halfH});
    const fBR = toWorld({x: FRUSTUM_DEPTH_M, y: -halfW, z: -halfH});
    const fBL = toWorld({x: FRUSTUM_DEPTH_M, y: halfW, z: -halfH});

    const pO = project(lensOrigin);
    const pTL = project(fTL);
    const pTR = project(fTR);
    const pBR = project(fBR);
    const pBL = project(fBL);

    const frustumTris: ProjectedPoint[][] = [
      [pO, pTL, pTR],
      [pO, pTR, pBR],
      [pO, pBR, pBL],
      [pO, pBL, pTL],
    ];
    for (const tri of frustumTris) {
      const depth = tri.reduce((acc, p) => acc + p.depth, 0) / tri.length;
      faces.push({
        points: tri,
        fill: colors.frustumFill,
        stroke: colors.frustumStroke,
        lineWidth: 1,
        depth,
      });
    }
  }

  // Painter's algorithm: farthest first
  faces.sort((a, b) => b.depth - a.depth);
  for (const face of faces) {
    drawFace(ctx, face);
  }

  // 4. Front bumper accent stripe & forward chevron on top deck
  const fL = project({x: hx, y: hy, z: BUMPER_TOP_Z_M});
  const fR = project({x: hx, y: -hy, z: BUMPER_TOP_Z_M});
  ctx.save();
  ctx.strokeStyle = colors.frontAccent;
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(fL.sx, fL.sy);
  ctx.lineTo(fR.sx, fR.sy);
  ctx.stroke();

  const chevTip = project({x: ix * 0.78, y: 0, z: DECK_TOP_Z_M + 0.002});
  const chevL = project({x: ix * 0.45, y: 0.09, z: DECK_TOP_Z_M + 0.002});
  const chevR = project({x: ix * 0.45, y: -0.09, z: DECK_TOP_Z_M + 0.002});
  ctx.fillStyle = colors.frontAccent;
  ctx.beginPath();
  ctx.moveTo(chevTip.sx, chevTip.sy);
  ctx.lineTo(chevL.sx, chevL.sy);
  ctx.lineTo(chevR.sx, chevR.sy);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // 5. WPILib NWU Origin Axis Triad at carpet center (0, 0, 0)
  const origin: Vec3 = {x: 0, y: 0, z: 0.005};
  drawArrow3D(ctx, project, origin, {x: ORIGIN_AXIS_LEN_M, y: 0, z: 0.005}, colors.axisX, '+X');
  drawArrow3D(ctx, project, origin, {x: 0, y: ORIGIN_AXIS_LEN_M, z: 0.005}, colors.axisY, '+Y');
  drawArrow3D(ctx, project, origin, {x: 0, y: 0, z: ORIGIN_AXIS_LEN_M}, colors.axisZ, '+Z');

  // 6. Camera height drop-line, optical centerline ray, and camera-up roll indicator
  if (mount && camPos && camFwd && camUp) {
    const floorPt = project({x: camPos.x, y: camPos.y, z: 0});
    const camPt = project(camPos);

    // Vertical drop-line from camera to carpet floor
    ctx.save();
    ctx.strokeStyle = colors.inkMuted;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(floorPt.sx, floorPt.sy);
    ctx.lineTo(camPt.sx, camPt.sy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = colors.inkMuted;
    ctx.beginPath();
    ctx.arc(floorPt.sx, floorPt.sy, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Dashed optical axis ray
    const rayEnd: Vec3 = {
      x: camPos.x + camFwd.x * OPTICAL_RAY_LEN_M,
      y: camPos.y + camFwd.y * OPTICAL_RAY_LEN_M,
      z: camPos.z + camFwd.z * OPTICAL_RAY_LEN_M,
    };
    const pRayEnd = project(rayEnd);
    ctx.save();
    ctx.strokeStyle = colors.rayAccent;
    ctx.lineWidth = 1.75;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(camPt.sx, camPt.sy);
    ctx.lineTo(pRayEnd.sx, pRayEnd.sy);
    ctx.stroke();
    ctx.restore();

    // Camera-local +Z ("UP") tick so Roll (portrait / inverted) is immediately visible
    const upTip: Vec3 = {
      x: camPos.x + camUp.x * CAM_UP_FIN_HEIGHT_M,
      y: camPos.y + camUp.y * CAM_UP_FIN_HEIGHT_M,
      z: camPos.z + camUp.z * CAM_UP_FIN_HEIGHT_M,
    };
    drawArrow3D(ctx, project, camPos, upTip, colors.frontAccent, '', 2);
  }

  ctx.restore();
}
