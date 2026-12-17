// Zero-copy binary parsers & encoders for Theia SLAM wire formats:
// - `SLM1` little-endian 3D voxel point cloud (`GET /api/slam/cloud`)
// - Base64 2D occupancy grid (`GET /api/slam/grid`)
//
// Byte layout matches `core/slam_mapper.hpp` & `core/slam_mapper.cc`.

import {
  MAX_BYTE_CHANNEL,
  normalizeSlamFrameMode,
  normalizeSlamScaleMethod,
  type SlamCloudData,
  type SlamFrameMode,
  type SlamGridData,
  type SlamTrailPoint,
} from '../types';

// SLM1 little-endian header layout (32 bytes total) + 16-byte packed point records.
export const SLM1_MAGIC = 0x314d4c53; // "SLM1" little-endian
export const SLM1_HEADER_BYTES = 32;
export const SLM1_POINT_STRIDE_BYTES = 16;

// Header field byte offsets (matches `static_assert` offsets in `core/slam_mapper.hpp`).
export const SLM1_OFFSET_MAGIC = 0;
export const SLM1_OFFSET_FRAME_MODE_ID = 4;
export const SLM1_OFFSET_VERSION_LO = 8;
export const SLM1_OFFSET_VERSION_HI = 12;
export const SLM1_OFFSET_POINT_COUNT = 16;
export const SLM1_OFFSET_VOXEL_SIZE_M = 20;
export const SLM1_OFFSET_MIN_Z_M = 24;
export const SLM1_OFFSET_MAX_Z_M = 28;

// Interleaved point record field byte offsets (16 bytes per point).
export const SLM1_POINT_OFFSET_X_M = 0;
export const SLM1_POINT_OFFSET_Y_M = 4;
export const SLM1_POINT_OFFSET_Z_M = 8;
export const SLM1_POINT_OFFSET_R = 12;
export const SLM1_POINT_OFFSET_G = 13;
export const SLM1_POINT_OFFSET_B = 14;
export const SLM1_POINT_OFFSET_CONFIDENCE = 15;

export const SLM1_FRAME_MODE_INACTIVE_ID = 0;
export const SLM1_FRAME_MODE_FIELD_ID = 1;
export const SLM1_FRAME_MODE_LOCAL_CAMERA_ID = 2;

const UINT32_MODULO = 0x100000000;
const BASE64_CHUNK_BYTES = 8192;
const MAX_SLM1_GRID_DIM = 4096;

function frameModeFromId(id: number): SlamFrameMode | null {
  switch (id) {
    case SLM1_FRAME_MODE_INACTIVE_ID:
      return 'inactive';
    case SLM1_FRAME_MODE_FIELD_ID:
      return 'field';
    case SLM1_FRAME_MODE_LOCAL_CAMERA_ID:
      return 'local_camera';
    default:
      return null;
  }
}

function frameModeToId(mode: SlamFrameMode): number {
  switch (mode) {
    case 'field':
      return SLM1_FRAME_MODE_FIELD_ID;
    case 'local_camera':
      return SLM1_FRAME_MODE_LOCAL_CAMERA_ID;
    default:
      return SLM1_FRAME_MODE_INACTIVE_ID;
  }
}

/**
 * Parses an `SLM1` binary point cloud payload zero-copy.
 * Throws a descriptive error (fail-closed) on invalid magic, unknown frame mode,
 * truncated header/points, or non-finite header floats.
 */
export function parseSlamCloudBinary(buf: ArrayBuffer): SlamCloudData {
  if (buf.byteLength < SLM1_HEADER_BYTES) {
    throw new Error(
      `SLM1 buffer truncated (${buf.byteLength} bytes < ${SLM1_HEADER_BYTES}-byte header).`,
    );
  }
  const view = new DataView(buf);
  const magic = view.getUint32(SLM1_OFFSET_MAGIC, true);
  if (magic !== SLM1_MAGIC) {
    throw new Error(`Invalid SLM1 magic: 0x${magic.toString(16)}.`);
  }

  const frameModeId = view.getUint32(SLM1_OFFSET_FRAME_MODE_ID, true);
  const frameMode = frameModeFromId(frameModeId);
  if (!frameMode) {
    throw new Error(`Unknown SLM1 frame_mode_id: ${frameModeId}.`);
  }

  const versionLo = view.getUint32(SLM1_OFFSET_VERSION_LO, true);
  const versionHi = view.getUint32(SLM1_OFFSET_VERSION_HI, true);
  const version = versionLo + versionHi * UINT32_MODULO;

  const pointCount = view.getUint32(SLM1_OFFSET_POINT_COUNT, true);
  const voxelSizeM = view.getFloat32(SLM1_OFFSET_VOXEL_SIZE_M, true);
  const minZM = view.getFloat32(SLM1_OFFSET_MIN_Z_M, true);
  const maxZM = view.getFloat32(SLM1_OFFSET_MAX_Z_M, true);

  if (
    !Number.isFinite(voxelSizeM) ||
    voxelSizeM <= 0 ||
    !Number.isFinite(minZM) ||
    !Number.isFinite(maxZM)
  ) {
    throw new Error('SLM1 header contains non-finite or invalid geometry bounds.');
  }

  const payloadBytes = pointCount * SLM1_POINT_STRIDE_BYTES;
  if (SLM1_HEADER_BYTES + payloadBytes > buf.byteLength) {
    throw new Error(
      `SLM1 point payload truncated: expected ${SLM1_HEADER_BYTES + payloadBytes} bytes, got ${buf.byteLength}.`,
    );
  }

  return {
    frame_mode: frameMode,
    version,
    point_count: pointCount,
    voxel_size_m: voxelSizeM,
    min_z_m: minZM,
    max_z_m: maxZM,
    pointBytes: new Uint8Array(buf, SLM1_HEADER_BYTES, payloadBytes),
    pointView: new DataView(buf, SLM1_HEADER_BYTES, payloadBytes),
  };
}

export interface SlamCloudPointInput {
  x_m: number;
  y_m: number;
  z_m: number;
  r: number;
  g: number;
  b: number;
  confidence: number;
}

export interface EncodeSlamCloudSpec {
  frame_mode: SlamFrameMode;
  version: number;
  voxel_size_m: number;
  min_z_m: number;
  max_z_m: number;
  points: readonly SlamCloudPointInput[];
}

/** Encodes a point cloud into the exact `SLM1` little-endian binary wire format. */
export function encodeSlamCloudBinary(spec: EncodeSlamCloudSpec): ArrayBuffer {
  const count = spec.points.length;
  const buf = new ArrayBuffer(SLM1_HEADER_BYTES + count * SLM1_POINT_STRIDE_BYTES);
  const view = new DataView(buf);
  view.setUint32(SLM1_OFFSET_MAGIC, SLM1_MAGIC, true);
  view.setUint32(SLM1_OFFSET_FRAME_MODE_ID, frameModeToId(spec.frame_mode), true);
  const safeVersion = Math.max(0, Math.trunc(spec.version));
  view.setUint32(SLM1_OFFSET_VERSION_LO, safeVersion >>> 0, true);
  view.setUint32(
    SLM1_OFFSET_VERSION_HI,
    Math.floor(safeVersion / UINT32_MODULO) >>> 0,
    true,
  );
  view.setUint32(SLM1_OFFSET_POINT_COUNT, count, true);
  view.setFloat32(SLM1_OFFSET_VOXEL_SIZE_M, spec.voxel_size_m, true);
  view.setFloat32(SLM1_OFFSET_MIN_Z_M, spec.min_z_m, true);
  view.setFloat32(SLM1_OFFSET_MAX_Z_M, spec.max_z_m, true);

  let offset = SLM1_HEADER_BYTES;
  for (let i = 0; i < count; i += 1) {
    const p = spec.points[i];
    view.setFloat32(offset + SLM1_POINT_OFFSET_X_M, p.x_m, true);
    view.setFloat32(offset + SLM1_POINT_OFFSET_Y_M, p.y_m, true);
    view.setFloat32(offset + SLM1_POINT_OFFSET_Z_M, p.z_m, true);
    view.setUint8(offset + SLM1_POINT_OFFSET_R, Math.max(0, Math.min(MAX_BYTE_CHANNEL, Math.round(p.r))));
    view.setUint8(offset + SLM1_POINT_OFFSET_G, Math.max(0, Math.min(MAX_BYTE_CHANNEL, Math.round(p.g))));
    view.setUint8(offset + SLM1_POINT_OFFSET_B, Math.max(0, Math.min(MAX_BYTE_CHANNEL, Math.round(p.b))));
    view.setUint8(
      offset + SLM1_POINT_OFFSET_CONFIDENCE,
      Math.max(0, Math.min(MAX_BYTE_CHANNEL, Math.round(p.confidence))),
    );
    offset += SLM1_POINT_STRIDE_BYTES;
  }
  return buf;
}

/** Encodes occupancy grid bytes to standard base64 (for replay/tests). */
export function encodeSlamGridCells(cells: Uint8Array): string {
  if (cells.byteLength === 0) return '';
  let binary = '';
  for (let i = 0; i < cells.byteLength; i += BASE64_CHUNK_BYTES) {
    const slice = cells.subarray(i, Math.min(cells.byteLength, i + BASE64_CHUNK_BYTES));
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

/**
 * Decodes base64-encoded occupancy grid cells and enforces exact `expectedLen` fail-closed.
 */
export function decodeSlamGridCells(b64: string, expectedLen: number): Uint8Array {
  if (!Number.isInteger(expectedLen) || expectedLen < 0) {
    throw new Error(`Invalid expected grid cell count: ${expectedLen}.`);
  }
  if (expectedLen === 0) {
    if (b64.trim().length === 0) return new Uint8Array(0);
  }
  if (typeof b64 !== 'string') {
    throw new Error('Occupancy grid cells_b64 must be a string.');
  }
  let binary: string;
  try {
    binary = atob(b64);
  } catch {
    throw new Error('Invalid base64 encoding in SLAM occupancy grid.');
  }
  if (binary.length !== expectedLen) {
    throw new Error(
      `Decoded SLAM occupancy grid length mismatch: expected ${expectedLen}, got ${binary.length}.`,
    );
  }
  const out = new Uint8Array(expectedLen);
  for (let i = 0; i < expectedLen; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function isPlainObj(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Validates and decodes a raw `GET /api/slam/grid` JSON payload into `SlamGridData`.
 * Returns `null` fail-closed on malformed geometry or base64 mismatch.
 */
export function normalizeSlamGridPayload(raw: unknown): SlamGridData | null {
  if (!isPlainObj(raw)) return null;
  const width =
    typeof raw.width === 'number' && Number.isInteger(raw.width) && raw.width >= 0
      ? raw.width
      : -1;
  const height =
    typeof raw.height === 'number' && Number.isInteger(raw.height) && raw.height >= 0
      ? raw.height
      : -1;
  if (width < 0 || height < 0 || width > MAX_SLM1_GRID_DIM || height > MAX_SLM1_GRID_DIM) {
    return null;
  }
  const resolutionM =
    typeof raw.resolution_m === 'number' && Number.isFinite(raw.resolution_m)
      ? raw.resolution_m
      : NaN;
  const originXM =
    typeof raw.origin_x_m === 'number' && Number.isFinite(raw.origin_x_m)
      ? raw.origin_x_m
      : NaN;
  const originYM =
    typeof raw.origin_y_m === 'number' && Number.isFinite(raw.origin_y_m)
      ? raw.origin_y_m
      : NaN;
  if (!Number.isFinite(resolutionM) || resolutionM <= 0 || !Number.isFinite(originXM) || !Number.isFinite(originYM)) {
    return null;
  }

  const expectedCells = width * height;
  let cells: Uint8Array;
  try {
    cells = decodeSlamGridCells(
      typeof raw.cells_b64 === 'string' ? raw.cells_b64 : '',
      expectedCells,
    );
  } catch {
    return null;
  }

  const trail: SlamTrailPoint[] = [];
  if (Array.isArray(raw.trail)) {
    for (const pt of raw.trail) {
      if (
        Array.isArray(pt) &&
        pt.length >= 3 &&
        typeof pt[0] === 'number' &&
        Number.isFinite(pt[0]) &&
        typeof pt[1] === 'number' &&
        Number.isFinite(pt[1]) &&
        typeof pt[2] === 'number' &&
        Number.isFinite(pt[2])
      ) {
        trail.push([pt[0], pt[1], pt[2]]);
      }
    }
  }

  const finiteOrZero = (v: unknown) =>
    typeof v === 'number' && Number.isFinite(v) ? v : 0;

  return {
    version: Math.max(0, Math.trunc(finiteOrZero(raw.version))),
    active: Boolean(raw.active),
    frame_mode: normalizeSlamFrameMode(raw.frame_mode),
    scale_method: normalizeSlamScaleMethod(raw.scale_method),
    scale_confidence: Math.max(0, Math.min(1, finiteOrZero(raw.scale_confidence))),
    scale_factor: typeof raw.scale_factor === 'number' && Number.isFinite(raw.scale_factor) ? raw.scale_factor : 1,
    scale_shift: finiteOrZero(raw.scale_shift),
    origin_x_m: originXM,
    origin_y_m: originYM,
    resolution_m: resolutionM,
    width,
    height,
    occupied_cells: Math.max(0, Math.trunc(finiteOrZero(raw.occupied_cells))),
    voxel_count: Math.max(0, Math.trunc(finiteOrZero(raw.voxel_count))),
    integrated_frames: Math.max(0, Math.trunc(finiteOrZero(raw.integrated_frames))),
    trail,
    cells,
  };
}
