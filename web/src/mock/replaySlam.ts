// Synthetic hybrid 2D occupancy grid + SLM1 3D voxel point cloud generator
// and strict SlamMapConfig validator for Replay / Demo mode.

import {
  encodeSlamCloudBinary,
  parseSlamCloudBinary,
  type SlamCloudPointInput,
} from '../protocol/slamBinary';
import {
  GLB_CHUNK_HEADER_BYTES,
  GLB_CHUNK_TYPE_BIN,
  GLB_CHUNK_TYPE_JSON,
  GLB_HEADER_BYTES,
  GLB_MAGIC,
  GLB_VERSION_2,
} from '../render/gltfMesh3d';
import {
  getFieldBounds,
  MAX_SLAM_EDGE_GRAD,
  MAX_SLAM_VOXEL_HITS,
  MIN_SLAM_EDGE_GRAD,
  MIN_SLAM_VOXEL_HITS,
  SLAM_CELL_OCCUPIED_MIN,
  SLAM_DECAY_HALF_LIFE_MAX_S,
  SLAM_DECAY_HALF_LIFE_MIN_S,
  SLAM_FALLBACK_DEPTH_SCALE_MAX_M,
  SLAM_FALLBACK_DEPTH_SCALE_MIN_M,
  SLAM_GRID_RESOLUTION_MAX_M,
  SLAM_GRID_RESOLUTION_MIN_M,
  SLAM_LOCAL_GRID_SPAN_M,
  SLAM_MAX_OBSTACLE_Z_MAX_M,
  SLAM_MAX_OBSTACLE_Z_MIN_M,
  SLAM_MAX_RANGE_MAX_M,
  SLAM_MAX_RANGE_MIN_M,
  SLAM_MAX_VOXELS_MAX,
  SLAM_MAX_VOXELS_MIN,
  SLAM_MIN_OBSTACLE_Z_MAX_M,
  SLAM_MIN_OBSTACLE_Z_MIN_M,
  SLAM_MIN_RANGE_MAX_M,
  SLAM_MIN_RANGE_MIN_M,
  SLAM_SAMPLE_STRIDE_MAX_PX,
  SLAM_SAMPLE_STRIDE_MIN_PX,
  SLAM_VOXEL_SIZE_MAX_M,
  SLAM_VOXEL_SIZE_MIN_M,
  type FieldSpec,
  type FusionState,
  type SlamCloudData,
  type SlamFrameMode,
  type SlamGridData,
  type SlamMapConfig,
  type SlamMapConfigPatch,
  type SlamScaleMethod,
  type SlamSummary,
  type SlamTrailPoint,
} from '../types';

const SYNTHETIC_FREE_CELL_VALUE = 36;
const SYNTHETIC_WALL_CELL_VALUE = 242;
const SYNTHETIC_OBSTACLE_CELL_VALUE = 228;
const SYNTHETIC_CLEAR_RADIUS_M = 2.6;
const SYNTHETIC_WALL_HEIGHT_M = 1.05;
const SYNTHETIC_PILLAR_HEIGHT_M = 1.72;
const SYNTHETIC_BOX_HEIGHT_M = 0.88;
const SYNTHETIC_LOCAL_ORIGIN_X_M = -1.0;
const SYNTHETIC_LOCAL_ORIGIN_Y_M = -SLAM_LOCAL_GRID_SPAN_M * 0.5;
const SYNTHETIC_GRID_MAX_CELLS_DIM = 400;
const MAX_SYNTHETIC_CLOUD_POINTS = 4000;
const SYNTHETIC_CONFIDENCE_HIGH = 235;
const SYNTHETIC_CONFIDENCE_MID = 185;
const SYNTHETIC_FIELD_SCALE_CONF = 0.92;
const SYNTHETIC_LOCAL_SCALE_CONF = 0.68;
const SYNTHETIC_AFFINE_SCALE_A = 0.42;
const SYNTHETIC_AFFINE_SHIFT_B = 0.08;

function checkFiniteRange(
  val: unknown,
  min: number,
  max: number,
  name: string,
): {ok: true; value: number} | {ok: false; error: string} {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    return {ok: false, error: `${name} must be a finite number.`};
  }
  if (val < min || val > max) {
    return {ok: false, error: `${name} must be within [${min}, ${max}].`};
  }
  return {ok: true, value: val};
}

/** Fail-closed SlamMapConfig patch validator matching `core/slam_mapper.hpp` bounds. */
export function validateAndApplySlamConfigPatch(
  current: SlamMapConfig,
  patch: SlamMapConfigPatch,
): {ok: true; config: SlamMapConfig} | {ok: false; error: string} {
  const next: SlamMapConfig = {...current};

  if (patch.grid_resolution_m !== undefined) {
    const r = checkFiniteRange(
      patch.grid_resolution_m,
      SLAM_GRID_RESOLUTION_MIN_M,
      SLAM_GRID_RESOLUTION_MAX_M,
      'grid_resolution_m',
    );
    if (!r.ok) return r;
    next.grid_resolution_m = r.value;
  }
  if (patch.voxel_size_m !== undefined) {
    const r = checkFiniteRange(
      patch.voxel_size_m,
      SLAM_VOXEL_SIZE_MIN_M,
      SLAM_VOXEL_SIZE_MAX_M,
      'voxel_size_m',
    );
    if (!r.ok) return r;
    next.voxel_size_m = r.value;
  }
  if (patch.max_voxels !== undefined) {
    const r = checkFiniteRange(
      patch.max_voxels,
      SLAM_MAX_VOXELS_MIN,
      SLAM_MAX_VOXELS_MAX,
      'max_voxels',
    );
    if (!r.ok) return r;
    next.max_voxels = Math.trunc(r.value);
  }
  if (patch.min_obstacle_z_m !== undefined) {
    const r = checkFiniteRange(
      patch.min_obstacle_z_m,
      SLAM_MIN_OBSTACLE_Z_MIN_M,
      SLAM_MIN_OBSTACLE_Z_MAX_M,
      'min_obstacle_z_m',
    );
    if (!r.ok) return r;
    next.min_obstacle_z_m = r.value;
  }
  if (patch.max_obstacle_z_m !== undefined) {
    const r = checkFiniteRange(
      patch.max_obstacle_z_m,
      SLAM_MAX_OBSTACLE_Z_MIN_M,
      SLAM_MAX_OBSTACLE_Z_MAX_M,
      'max_obstacle_z_m',
    );
    if (!r.ok) return r;
    next.max_obstacle_z_m = r.value;
  }
  if (next.max_obstacle_z_m <= next.min_obstacle_z_m) {
    return {ok: false, error: 'max_obstacle_z_m must be greater than min_obstacle_z_m.'};
  }
  if (patch.min_range_m !== undefined) {
    const r = checkFiniteRange(
      patch.min_range_m,
      SLAM_MIN_RANGE_MIN_M,
      SLAM_MIN_RANGE_MAX_M,
      'min_range_m',
    );
    if (!r.ok) return r;
    next.min_range_m = r.value;
  }
  if (patch.max_range_m !== undefined) {
    const r = checkFiniteRange(
      patch.max_range_m,
      SLAM_MAX_RANGE_MIN_M,
      SLAM_MAX_RANGE_MAX_M,
      'max_range_m',
    );
    if (!r.ok) return r;
    next.max_range_m = r.value;
  }
  if (next.max_range_m <= next.min_range_m) {
    return {ok: false, error: 'max_range_m must be greater than min_range_m.'};
  }
  if (patch.decay_half_life_s !== undefined) {
    const r = checkFiniteRange(
      patch.decay_half_life_s,
      SLAM_DECAY_HALF_LIFE_MIN_S,
      SLAM_DECAY_HALF_LIFE_MAX_S,
      'decay_half_life_s',
    );
    if (!r.ok) return r;
    next.decay_half_life_s = r.value;
  }
  if (patch.sample_stride_px !== undefined) {
    const r = checkFiniteRange(
      patch.sample_stride_px,
      SLAM_SAMPLE_STRIDE_MIN_PX,
      SLAM_SAMPLE_STRIDE_MAX_PX,
      'sample_stride_px',
    );
    if (!r.ok) return r;
    next.sample_stride_px = Math.trunc(r.value);
  }
  if (patch.fallback_depth_scale_m !== undefined) {
    const r = checkFiniteRange(
      patch.fallback_depth_scale_m,
      SLAM_FALLBACK_DEPTH_SCALE_MIN_M,
      SLAM_FALLBACK_DEPTH_SCALE_MAX_M,
      'fallback_depth_scale_m',
    );
    if (!r.ok) return r;
    next.fallback_depth_scale_m = r.value;
  }
  if (patch.max_depth_edge_grad !== undefined) {
    const r = checkFiniteRange(
      patch.max_depth_edge_grad,
      MIN_SLAM_EDGE_GRAD,
      MAX_SLAM_EDGE_GRAD,
      'max_depth_edge_grad',
    );
    if (!r.ok) return r;
    next.max_depth_edge_grad = r.value;
  }
  if (patch.min_voxel_hits !== undefined) {
    const r = checkFiniteRange(
      patch.min_voxel_hits,
      MIN_SLAM_VOXEL_HITS,
      MAX_SLAM_VOXEL_HITS,
      'min_voxel_hits',
    );
    if (!r.ok) return r;
    if (!Number.isInteger(r.value)) {
      return {ok: false, error: 'min_voxel_hits must be an integer.'};
    }
    next.min_voxel_hits = r.value;
  }

  return {ok: true, config: next};
}

interface ObstacleBox {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  heightM: number;
  rgb: [number, number, number];
}

function addBoxPoints(
  points: SlamCloudPointInput[],
  box: ObstacleBox,
  stepM: number,
  maxPoints: number,
): void {
  const zStep = Math.max(stepM, 0.14);
  const xyStep = Math.max(stepM, 0.14);
  for (let z = 0.06; z <= box.heightM + 1e-4; z += zStep) {
    for (let x = box.minX; x <= box.maxX + 1e-4; x += xyStep) {
      if (points.length >= maxPoints) return;
      points.push({
        x_m: x,
        y_m: box.minY,
        z_m: z,
        r: box.rgb[0],
        g: box.rgb[1],
        b: box.rgb[2],
        confidence: SYNTHETIC_CONFIDENCE_HIGH,
      });
      if (points.length >= maxPoints) return;
      points.push({
        x_m: x,
        y_m: box.maxY,
        z_m: z,
        r: box.rgb[0],
        g: box.rgb[1],
        b: box.rgb[2],
        confidence: SYNTHETIC_CONFIDENCE_HIGH,
      });
    }
    for (let y = box.minY + xyStep; y < box.maxY - 1e-4; y += xyStep) {
      if (points.length >= maxPoints) return;
      points.push({
        x_m: box.minX,
        y_m: y,
        z_m: z,
        r: box.rgb[0],
        g: box.rgb[1],
        b: box.rgb[2],
        confidence: SYNTHETIC_CONFIDENCE_HIGH,
      });
      if (points.length >= maxPoints) return;
      points.push({
        x_m: box.maxX,
        y_m: y,
        z_m: z,
        r: box.rgb[0],
        g: box.rgb[1],
        b: box.rgb[2],
        confidence: SYNTHETIC_CONFIDENCE_HIGH,
      });
    }
  }
}

export interface SyntheticSlamInput {
  field: FieldSpec;
  fusion: FusionState;
  enabledDepthCameras: string[];
  config: SlamMapConfig;
  version: number;
  integratedFrames: number;
  cleared: boolean;
  trail: readonly SlamTrailPoint[];
  nowNs: number;
}

export interface SyntheticSlamBundle {
  summary: SlamSummary;
  grid: SlamGridData;
  cloud: SlamCloudData;
}

/** Generates coherent synthetic SlamSummary, 2D occupancy grid, and SLM1 binary cloud. */
export function generateSyntheticSlamBundle(
  input: SyntheticSlamInput,
): SyntheticSlamBundle {
  const hasDepth = input.enabledDepthCameras.length > 0;
  const frameMode: SlamFrameMode = !hasDepth
    ? 'inactive'
    : input.fusion.valid
      ? 'field'
      : 'local_camera';
  const scaleMethod: SlamScaleMethod =
    frameMode === 'field' ? 'apriltag_floor' : 'floor_plane';
  const scaleFactor = frameMode === 'field' ? SYNTHETIC_AFFINE_SCALE_A : 1.0;
  const scaleShift = frameMode === 'field' ? SYNTHETIC_AFFINE_SHIFT_B : 0.0;
  const scaleConfidence =
    frameMode === 'field'
      ? SYNTHETIC_FIELD_SCALE_CONF
      : frameMode === 'local_camera'
        ? SYNTHETIC_LOCAL_SCALE_CONF
        : 0;

  if (!hasDepth || input.cleared) {
    const emptyBuf = encodeSlamCloudBinary({
      frame_mode: frameMode,
      version: input.version,
      voxel_size_m: input.config.voxel_size_m,
      min_z_m: 0,
      max_z_m: input.config.max_obstacle_z_m,
      points: [],
    });
    const cloud = parseSlamCloudBinary(emptyBuf);
    const bounds = getFieldBounds(input.field);
    const originX = frameMode === 'local_camera' ? SYNTHETIC_LOCAL_ORIGIN_X_M : bounds.minX;
    const originY = frameMode === 'local_camera' ? SYNTHETIC_LOCAL_ORIGIN_Y_M : bounds.minY;
    const res = Math.max(SLAM_GRID_RESOLUTION_MIN_M, input.config.grid_resolution_m);
    const spanX = frameMode === 'local_camera' ? SLAM_LOCAL_GRID_SPAN_M : bounds.lengthM;
    const spanY = frameMode === 'local_camera' ? SLAM_LOCAL_GRID_SPAN_M : bounds.widthM;
    const width = Math.min(SYNTHETIC_GRID_MAX_CELLS_DIM, Math.max(1, Math.ceil(spanX / res)));
    const height = Math.min(SYNTHETIC_GRID_MAX_CELLS_DIM, Math.max(1, Math.ceil(spanY / res)));
    const grid: SlamGridData = {
      version: input.version,
      active: hasDepth,
      frame_mode: frameMode,
      scale_method: scaleMethod,
      scale_confidence: scaleConfidence,
      scale_factor: 1.0,
      scale_shift: 0.0,
      origin_x_m: originX,
      origin_y_m: originY,
      resolution_m: res,
      width,
      height,
      occupied_cells: 0,
      voxel_count: 0,
      integrated_frames: input.cleared ? 0 : input.integratedFrames,
      trail: [],
      cells: new Uint8Array(width * height),
    };
    const summary: SlamSummary = {
      active: hasDepth,
      has_depth_pipeline: hasDepth,
      enabled_depth_cameras: [...input.enabledDepthCameras],
      frame_mode: frameMode,
      scale_method: scaleMethod,
      scale_confidence: scaleConfidence,
      scale_factor: 1.0,
      scale_shift: 0.0,
      integrated_frames: grid.integrated_frames,
      voxel_count: 0,
      occupied_cells: 0,
      version: input.version,
      last_update_ns: input.nowNs,
      config: {...input.config},
    };
    return {summary, grid, cloud};
  }

  const res = Math.max(SLAM_GRID_RESOLUTION_MIN_M, input.config.grid_resolution_m);
  const bounds = getFieldBounds(input.field);
  const originX = frameMode === 'local_camera' ? SYNTHETIC_LOCAL_ORIGIN_X_M : bounds.minX;
  const originY = frameMode === 'local_camera' ? SYNTHETIC_LOCAL_ORIGIN_Y_M : bounds.minY;
  const spanX = frameMode === 'local_camera' ? SLAM_LOCAL_GRID_SPAN_M : bounds.lengthM;
  const spanY = frameMode === 'local_camera' ? SLAM_LOCAL_GRID_SPAN_M : bounds.widthM;
  const width = Math.min(SYNTHETIC_GRID_MAX_CELLS_DIM, Math.max(1, Math.ceil(spanX / res)));
  const height = Math.min(SYNTHETIC_GRID_MAX_CELLS_DIM, Math.max(1, Math.ceil(spanY / res)));
  const cells = new Uint8Array(width * height);

  const cx = (bounds.minX + bounds.maxX) * 0.5;
  const cy = (bounds.minY + bounds.maxY) * 0.5;

  // Build synthetic FRC structures (reef/tower hubs + midfield obstacles) or local obstacle boxes.
  const obstacles: ObstacleBox[] =
    frameMode === 'local_camera'
      ? [
          {minX: 1.8, maxX: 2.5, minY: -0.6, maxY: 0.5, heightM: SYNTHETIC_BOX_HEIGHT_M, rgb: [245, 158, 11]},
          {minX: 3.6, maxX: 4.3, minY: -2.0, maxY: -0.9, heightM: SYNTHETIC_PILLAR_HEIGHT_M, rgb: [96, 165, 250]},
          {minX: 3.4, maxX: 4.1, minY: 1.2, maxY: 2.2, heightM: SYNTHETIC_WALL_HEIGHT_M, rgb: [248, 113, 113]},
        ]
      : [
          // Symmetric reef/hub towers on Red and Blue sides
          {
            minX: cx - 4.2,
            maxX: cx - 3.1,
            minY: cy - 0.65,
            maxY: cy + 0.65,
            heightM: SYNTHETIC_PILLAR_HEIGHT_M,
            rgb: [239, 68, 68],
          },
          {
            minX: cx + 3.1,
            maxX: cx + 4.2,
            minY: cy - 0.65,
            maxY: cy + 0.65,
            heightM: SYNTHETIC_PILLAR_HEIGHT_M,
            rgb: [59, 130, 246],
          },
          // Midfield trench/barge structural pillars
          {
            minX: cx - 0.35,
            maxX: cx + 0.35,
            minY: cy - 2.3,
            maxY: cy - 1.5,
            heightM: SYNTHETIC_BOX_HEIGHT_M,
            rgb: [245, 158, 11],
          },
          {
            minX: cx - 0.35,
            maxX: cx + 0.35,
            minY: cy + 1.5,
            maxY: cy + 2.3,
            heightM: SYNTHETIC_BOX_HEIGHT_M,
            rgb: [245, 158, 11],
          },
        ];

  const markCell = (wx: number, wy: number, val: number) => {
    const col = Math.floor((wx - originX) / res);
    const row = Math.floor((wy - originY) / res);
    if (col < 0 || col >= width || row < 0 || row >= height) return;
    const idx = row * width + col;
    if (val > cells[idx] || cells[idx] === 0) {
      cells[idx] = val;
    }
  };

  // Mark free-space corridor around robot pose and trail points.
  const freeCenters: [number, number][] =
    frameMode === 'local_camera'
      ? [[1.6, 0]]
      : [
          [input.fusion.pose_2d.x_m, input.fusion.pose_2d.y_m],
          ...input.trail.map((t): [number, number] => [t[0], t[1]]),
        ];
  const clearR2 = SYNTHETIC_CLEAR_RADIUS_M * SYNTHETIC_CLEAR_RADIUS_M;
  for (let row = 0; row < height; row += 1) {
    const wy = originY + (row + 0.5) * res;
    for (let col = 0; col < width; col += 1) {
      const wx = originX + (col + 0.5) * res;
      for (const [fx, fy] of freeCenters) {
        const dx = wx - fx;
        const dy = wy - fy;
        if (dx * dx + dy * dy <= clearR2) {
          cells[row * width + col] = SYNTHETIC_FREE_CELL_VALUE;
          break;
        }
      }
    }
  }

  // Mark perimeter walls in field mode if wall height intersects obstacle Z slice.
  const wallIntersectsSlice =
    SYNTHETIC_WALL_HEIGHT_M >= input.config.min_obstacle_z_m &&
    0.05 <= input.config.max_obstacle_z_m;
  if (frameMode === 'field' && wallIntersectsSlice) {
    for (let col = 0; col < width; col += 1) {
      cells[col] = SYNTHETIC_WALL_CELL_VALUE;
      cells[(height - 1) * width + col] = SYNTHETIC_WALL_CELL_VALUE;
    }
    for (let row = 0; row < height; row += 1) {
      cells[row * width] = SYNTHETIC_WALL_CELL_VALUE;
      cells[row * width + (width - 1)] = SYNTHETIC_WALL_CELL_VALUE;
    }
  }

  // Mark obstacle boxes on 2D grid when their height intersects the Z slice.
  for (const box of obstacles) {
    if (box.heightM < input.config.min_obstacle_z_m || 0.05 > input.config.max_obstacle_z_m) {
      continue;
    }
    for (let wx = box.minX; wx <= box.maxX; wx += res * 0.6) {
      for (let wy = box.minY; wy <= box.maxY; wy += res * 0.6) {
        markCell(wx, wy, SYNTHETIC_OBSTACLE_CELL_VALUE);
      }
    }
  }

  let occupiedCells = 0;
  for (let i = 0; i < cells.length; i += 1) {
    if (cells[i] >= SLAM_CELL_OCCUPIED_MIN) occupiedCells += 1;
  }

  // Build synthetic 3D voxel point cloud (field perimeter + obstacles + carpet floor samples).
  const points: SlamCloudPointInput[] = [];
  const stepM = Math.max(SLAM_VOXEL_SIZE_MIN_M, input.config.voxel_size_m);
  const maxPts = Math.min(input.config.max_voxels, MAX_SYNTHETIC_CLOUD_POINTS);

  for (const box of obstacles) {
    addBoxPoints(points, box, stepM, maxPts);
  }

  if (frameMode === 'field') {
    const wallStep = Math.max(stepM * 3, 0.35);
    for (let z = 0.15; z <= SYNTHETIC_WALL_HEIGHT_M; z += 0.3) {
      for (let x = bounds.minX; x <= bounds.maxX; x += wallStep) {
        if (points.length + 2 > maxPts) break;
        points.push(
          {x_m: x, y_m: bounds.minY, z_m: z, r: 148, g: 163, b: 184, confidence: SYNTHETIC_CONFIDENCE_MID},
          {x_m: x, y_m: bounds.maxY, z_m: z, r: 148, g: 163, b: 184, confidence: SYNTHETIC_CONFIDENCE_MID},
        );
      }
      for (let y = bounds.minY; y <= bounds.maxY; y += wallStep) {
        if (points.length + 2 > maxPts) break;
        points.push(
          {x_m: bounds.minX, y_m: y, z_m: z, r: 239, g: 68, b: 68, confidence: SYNTHETIC_CONFIDENCE_HIGH},
          {x_m: bounds.maxX, y_m: y, z_m: z, r: 59, g: 130, b: 246, confidence: SYNTHETIC_CONFIDENCE_HIGH},
        );
      }
    }
  }

  // Sparse floor carpet points around active focus so Height colormap has ground reference.
  const floorStep = Math.max(stepM * 4, 0.45);
  const focusX = frameMode === 'local_camera' ? 2.4 : input.fusion.pose_2d.x_m;
  const focusY = frameMode === 'local_camera' ? 0 : input.fusion.pose_2d.y_m;
  for (let dx = -2.2; dx <= 2.2; dx += floorStep) {
    for (let dy = -2.2; dy <= 2.2; dy += floorStep) {
      if (points.length >= maxPts) break;
      const fx = focusX + dx;
      const fy = focusY + dy;
      if (fx < originX || fx > originX + spanX || fy < originY || fy > originY + spanY) continue;
      points.push({
        x_m: fx,
        y_m: fy,
        z_m: 0.02,
        r: 71,
        g: 85,
        b: 105,
        confidence: SYNTHETIC_CONFIDENCE_MID,
      });
    }
  }

  let minZ = 0;
  let maxZ = SYNTHETIC_PILLAR_HEIGHT_M;
  if (points.length > 0) {
    minZ = points[0].z_m;
    maxZ = points[0].z_m;
    for (const p of points) {
      if (p.z_m < minZ) minZ = p.z_m;
      if (p.z_m > maxZ) maxZ = p.z_m;
    }
  }

  const cloudBuf = encodeSlamCloudBinary({
    frame_mode: frameMode,
    version: input.version,
    voxel_size_m: input.config.voxel_size_m,
    min_z_m: minZ,
    max_z_m: maxZ,
    points,
  });
  const cloud = parseSlamCloudBinary(cloudBuf);

    const grid: SlamGridData = {
      version: input.version,
      active: true,
      frame_mode: frameMode,
      scale_method: scaleMethod,
      scale_confidence: scaleConfidence,
      scale_factor: scaleFactor,
      scale_shift: scaleShift,
      origin_x_m: originX,
      origin_y_m: originY,
      resolution_m: res,
      width,
      height,
      occupied_cells: occupiedCells,
      voxel_count: points.length,
      integrated_frames: Math.max(1, input.integratedFrames),
      trail: frameMode === 'field' ? [...input.trail] : [],
      cells,
    };

    const summary: SlamSummary = {
      active: true,
      has_depth_pipeline: true,
      enabled_depth_cameras: [...input.enabledDepthCameras],
      frame_mode: frameMode,
      scale_method: scaleMethod,
      scale_confidence: scaleConfidence,
      scale_factor: scaleFactor,
      scale_shift: scaleShift,
    integrated_frames: grid.integrated_frames,
    voxel_count: points.length,
    occupied_cells: occupiedCells,
    version: input.version,
    last_update_ns: input.nowNs,
    config: {...input.config},
  };

  return {summary, grid, cloud};
}

// Minimal valid glTF 2.0 (.glb) FRC field CAD generator for offline Replay / Demo mode.
const REPLAY_GLB_COMPONENT_FLOAT = 5126;
const REPLAY_GLB_MODE_TRIANGLES = 4;
const REPLAY_GLB_CARPET_THICKNESS_M = 0.02;
const REPLAY_GLB_WALL_THICKNESS_M = 0.08;
const REPLAY_GLB_WALL_LOWER_H_M = 0.92;
const REPLAY_GLB_GLASS_TOP_H_M = 1.98;
const REPLAY_GLB_GLASS_THICKNESS_M = 0.03;
const REPLAY_GLB_GUARDRAIL_THICKNESS_M = 0.07;
const REPLAY_GLB_GUARDRAIL_H_M = 0.52;
const REPLAY_GLB_HUB_OFFSET_X_M = 3.65;
const REPLAY_GLB_HUB_HALF_X_M = 0.58;
const REPLAY_GLB_HUB_HALF_Y_M = 0.64;
const REPLAY_GLB_HUB_HEIGHT_M = 1.72;
const REPLAY_GLB_JSON_PAD_BYTE = 0x20;
const REPLAY_GLB_UTF8_ENCODER = new TextEncoder();

interface GlbBoxPart {
  min: [number, number, number];
  max: [number, number, number];
  rgba: [number, number, number, number];
  blend?: boolean;
}

function appendGlbBoxGeometry(
  pos: number[],
  norm: number[],
  min: readonly [number, number, number],
  max: readonly [number, number, number],
): void {
  const [x0, y0, z0] = min;
  const [x1, y1, z1] = max;
  const pushFace = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number],
    n: [number, number, number],
  ) => {
    pos.push(...a, ...b, ...c, ...a, ...c, ...d);
    for (let i = 0; i < 6; i += 1) norm.push(...n);
  };
  pushFace([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1]);
  pushFace([x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [0, 0, -1]);
  pushFace([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [1, 0, 0]);
  pushFace([x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [-1, 0, 0]);
  pushFace([x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [0, 1, 0]);
  pushFace([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0]);
}

function pad4Bytes(bytes: Uint8Array, padByte: number): Uint8Array {
  const rem = bytes.byteLength % 4;
  if (rem === 0) return bytes;
  const out = new Uint8Array(bytes.byteLength + (4 - rem));
  out.set(bytes, 0);
  out.fill(padByte, bytes.byteLength);
  return out;
}

/**
 * Generates a lightweight, spec-compliant glTF 2.0 `.glb` binary representing
 * the FRC field carpet, alliance walls, translucent polycarbonate glass, guardrails,
 * and midfield hubs in native WPILib Z-up meters for Replay mode.
 */
export function buildSyntheticFieldGlb(field: FieldSpec | null | undefined): ArrayBuffer {
  const bounds = getFieldBounds(field);
  const halfL = bounds.lengthM * 0.5;
  const halfW = bounds.widthM * 0.5;
  const hubX = Math.min(REPLAY_GLB_HUB_OFFSET_X_M, bounds.lengthM * 0.25);

  const parts: GlbBoxPart[] = [
    // Carpet floor centered at (0, 0, 0)
    {
      min: [-halfL, -halfW, -REPLAY_GLB_CARPET_THICKNESS_M],
      max: [halfL, halfW, 0],
      rgba: [0.22, 0.25, 0.3, 1.0],
    },
    // Red (-X) & Blue (+X) alliance lower walls
    {
      min: [-halfL - REPLAY_GLB_WALL_THICKNESS_M, -halfW, 0],
      max: [-halfL, halfW, REPLAY_GLB_WALL_LOWER_H_M],
      rgba: [0.76, 0.16, 0.22, 1.0],
    },
    {
      min: [halfL, -halfW, 0],
      max: [halfL + REPLAY_GLB_WALL_THICKNESS_M, halfW, REPLAY_GLB_WALL_LOWER_H_M],
      rgba: [0.12, 0.42, 0.82, 1.0],
    },
    // Sideline guardrails
    {
      min: [-halfL, -halfW - REPLAY_GLB_GUARDRAIL_THICKNESS_M, 0],
      max: [halfL, -halfW, REPLAY_GLB_GUARDRAIL_H_M],
      rgba: [0.46, 0.52, 0.6, 1.0],
    },
    {
      min: [-halfL, halfW, 0],
      max: [halfL, halfW + REPLAY_GLB_GUARDRAIL_THICKNESS_M, REPLAY_GLB_GUARDRAIL_H_M],
      rgba: [0.46, 0.52, 0.6, 1.0],
    },
    // Red & Blue midfield scoring hubs
    {
      min: [-hubX - REPLAY_GLB_HUB_HALF_X_M, -REPLAY_GLB_HUB_HALF_Y_M, 0],
      max: [-hubX + REPLAY_GLB_HUB_HALF_X_M, REPLAY_GLB_HUB_HALF_Y_M, REPLAY_GLB_HUB_HEIGHT_M],
      rgba: [0.76, 0.16, 0.22, 1.0],
    },
    {
      min: [hubX - REPLAY_GLB_HUB_HALF_X_M, -REPLAY_GLB_HUB_HALF_Y_M, 0],
      max: [hubX + REPLAY_GLB_HUB_HALF_X_M, REPLAY_GLB_HUB_HALF_Y_M, REPLAY_GLB_HUB_HEIGHT_M],
      rgba: [0.12, 0.42, 0.82, 1.0],
    },
    // Translucent polycarbonate alliance wall glass
    {
      min: [-halfL - REPLAY_GLB_GLASS_THICKNESS_M, -halfW, REPLAY_GLB_WALL_LOWER_H_M],
      max: [-halfL, halfW, REPLAY_GLB_GLASS_TOP_H_M],
      rgba: [0.68, 0.82, 0.94, 0.24],
      blend: true,
    },
    {
      min: [halfL, -halfW, REPLAY_GLB_WALL_LOWER_H_M],
      max: [halfL + REPLAY_GLB_GLASS_THICKNESS_M, halfW, REPLAY_GLB_GLASS_TOP_H_M],
      rgba: [0.68, 0.82, 0.94, 0.24],
      blend: true,
    },
  ];

  const materials: Array<Record<string, unknown>> = [];
  const primitives: Array<Record<string, unknown>> = [];
  const bufferViews: Array<Record<string, unknown>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  const binChunks: Uint8Array[] = [];
  let binOffset = 0;

  for (let i = 0; i < parts.length; i += 1) {
    const part = parts[i];
    const pos: number[] = [];
    const norm: number[] = [];
    appendGlbBoxGeometry(pos, norm, part.min, part.max);
    const posArr = new Float32Array(pos);
    const normArr = new Float32Array(norm);
    const posBytes = new Uint8Array(posArr.buffer, posArr.byteOffset, posArr.byteLength);
    const normBytes = new Uint8Array(normArr.buffer, normArr.byteOffset, normArr.byteLength);

    const posBvIdx = bufferViews.length;
    bufferViews.push({buffer: 0, byteOffset: binOffset, byteLength: posBytes.byteLength});
    binChunks.push(posBytes);
    binOffset += posBytes.byteLength;

    const normBvIdx = bufferViews.length;
    bufferViews.push({buffer: 0, byteOffset: binOffset, byteLength: normBytes.byteLength});
    binChunks.push(normBytes);
    binOffset += normBytes.byteLength;

    const posAccIdx = accessors.length;
    accessors.push({
      bufferView: posBvIdx,
      componentType: REPLAY_GLB_COMPONENT_FLOAT,
      count: pos.length / 3,
      type: 'VEC3',
      min: part.min,
      max: part.max,
    });
    const normAccIdx = accessors.length;
    accessors.push({
      bufferView: normBvIdx,
      componentType: REPLAY_GLB_COMPONENT_FLOAT,
      count: norm.length / 3,
      type: 'VEC3',
    });

    const matIdx = materials.length;
    materials.push({
      ...(part.blend ? {alphaMode: 'BLEND'} : {}),
      doubleSided: true,
      pbrMetallicRoughness: {baseColorFactor: part.rgba},
    });
    primitives.push({
      attributes: {POSITION: posAccIdx, NORMAL: normAccIdx},
      material: matIdx,
      mode: REPLAY_GLB_MODE_TRIANGLES,
    });
  }

  const rawBin = new Uint8Array(binOffset);
  let writeOff = 0;
  for (const chunk of binChunks) {
    rawBin.set(chunk, writeOff);
    writeOff += chunk.byteLength;
  }
  const binPadded = pad4Bytes(rawBin, 0);

  const gltfDoc = {
    asset: {version: '2.0', extras: {upAxis: 'Z'}},
    scene: 0,
    scenes: [{nodes: [0]}],
    nodes: [{mesh: 0}],
    materials,
    meshes: [{primitives}],
    buffers: [{byteLength: rawBin.byteLength}],
    bufferViews,
    accessors,
  };
  const jsonPadded = pad4Bytes(
    REPLAY_GLB_UTF8_ENCODER.encode(JSON.stringify(gltfDoc)),
    REPLAY_GLB_JSON_PAD_BYTE,
  );

  const totalBytes =
    GLB_HEADER_BYTES +
    GLB_CHUNK_HEADER_BYTES +
    jsonPadded.byteLength +
    GLB_CHUNK_HEADER_BYTES +
    binPadded.byteLength;
  const out = new ArrayBuffer(totalBytes);
  const outBytes = new Uint8Array(out);
  const view = new DataView(out);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, GLB_VERSION_2, true);
  view.setUint32(8, totalBytes, true);

  let off = GLB_HEADER_BYTES;
  view.setUint32(off, jsonPadded.byteLength, true);
  view.setUint32(off + 4, GLB_CHUNK_TYPE_JSON, true);
  outBytes.set(jsonPadded, off + GLB_CHUNK_HEADER_BYTES);
  off += GLB_CHUNK_HEADER_BYTES + jsonPadded.byteLength;

  view.setUint32(off, binPadded.byteLength, true);
  view.setUint32(off + 4, GLB_CHUNK_TYPE_BIN, true);
  outBytes.set(binPadded, off + GLB_CHUNK_HEADER_BYTES);
  return out;
}
