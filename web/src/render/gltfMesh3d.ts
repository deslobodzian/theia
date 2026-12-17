// Zero-dependency glTF 2.0 (.glb) binary mesh parser + procedural 3D FRC field mesh generator.
// Output format: flat interleaved triangle soup `[x, y, z, nx, ny, nz, r, g, b, a]` (10 floats/vert)
// in WPILib NWU Z-up coordinates (+X downfield, +Y left, +Z up), ready for direct WebGL2 upload.

import {getFieldBounds, type FieldSpec} from '../types';

export const FIELD_MESH_VERTEX_FLOATS = 10; // x, y, z, nx, ny, nz, r, g, b, a
export const FIELD_MESH_VERTEX_STRIDE_BYTES =
  FIELD_MESH_VERTEX_FLOATS * Float32Array.BYTES_PER_ELEMENT;

// glTF 2.0 binary container (.glb) header & chunk constants (Khronos glTF 2.0 §4.4).
export const GLB_MAGIC = 0x46546c67; // "glTF" little-endian
export const GLB_VERSION_2 = 2;
export const GLB_HEADER_BYTES = 12;
export const GLB_CHUNK_HEADER_BYTES = 8;
export const GLB_CHUNK_TYPE_JSON = 0x4e4f534a; // "JSON"
export const GLB_CHUNK_TYPE_BIN = 0x004e4942; // "BIN\0"

// glTF 2.0 accessor component types, topology, and CAD decimation budget constants.
const GLTF_COMPONENT_UNSIGNED_BYTE = 5121;
const GLTF_COMPONENT_UNSIGNED_SHORT = 5123;
const GLTF_COMPONENT_UNSIGNED_INT = 5125;
const GLTF_COMPONENT_FLOAT = 5126;
const GLTF_MODE_TRIANGLES = 4;
// Caps browser WebGL2 vertex buffer at ~40 MiB (350k tris * 3 verts * 40 B) while preserving
// 94%–100% physical surface area on multi-million-triangle Onshape CAD assemblies via
// surface-area-preserving log-histogram decimation.
export const MAX_GLB_TRIANGLES = 350_000;
const AREA_HIST_BINS = 64;
const AREA_HIST_MIN_M2 = 1e-8; // 0.0001 cm^2 lower bound for log-spaced area bins
const AREA_HIST_MAX_M2 = 1e2; // 100 m^2 upper bound for log-spaced area bins
const AREA_HIST_LOG_MIN = Math.log(AREA_HIST_MIN_M2);
const AREA_HIST_LOG_SPAN = Math.log(AREA_HIST_MAX_M2) - AREA_HIST_LOG_MIN;
const UNIT_SCALE_TOLERANCE = 1e-4;
const OPAQUE_ALPHA_THRESHOLD = 0.99;
const MIN_VISIBLE_ALPHA = 0.01;
const MAX_NODE_RECURSION_DEPTH = 64;
const NORMAL_EPSILON = 1e-8;
const DET_EPSILON = 1e-12;

// Coordinate & field alignment heuristics (aligned 1:1 with core/capture/gltf_loader.cc):
// - Standard glTF Y-up CAD exports whose long axis is authored along glTF +X rotate -90 deg Z.
// - Onshape/CAD Z-up full-field exports (horizontal footprint >= 4 m, floor near Z=0, Z strictly
//   smallest <= 12 m) auto-detect Z-up even when `asset.extras` omits `z_up`/`upAxis`.
const FIELD_ASPECT_ALIGN_RATIO = 1.15;
const MIN_FIELD_FOOTPRINT_EXTENT_M = 1.0;
const AUTO_Z_UP_MIN_HORIZONTAL_EXTENT_M = 4.0;
const AUTO_Z_UP_MIN_VERTICAL_EXTENT_M = 0.1;
const AUTO_Z_UP_MAX_VERTICAL_EXTENT_M = 12.0;
const AUTO_Z_UP_HEIGHT_RATIO = 0.65;
const AUTO_Z_UP_FLOOR_TOL_M = 0.5;
const ORIGIN_CENTERED_FIELD_FRACTION = 0.25;
const ORIGIN_CENTERED_FLOOR_TOL_M = 0.2;
const Z_UP_AXIS_VALUES = new Set(['Z', 'z', '+Z']);

// Default glTF material RGBA: white [1,1,1,1] per glTF 2.0 §3.9.2 when material omits baseColorFactor,
// neutral metallic slate when a primitive has no material binding at all.
const GLTF_SPEC_DEFAULT_BASE_COLOR: readonly [number, number, number, number] = [1.0, 1.0, 1.0, 1.0];
const DEFAULT_UNBOUND_MATERIAL_RGBA: readonly [number, number, number, number] = [0.72, 0.76, 0.82, 1.0];

// Procedural 3D FRC field architectural dimensions (meters, WPILib NWU Z-up).
const CARPET_DECK_THICKNESS_M = 0.02;
const TAPE_Z_M = 0.004;
const TAPE_WIDTH_M = 0.07;
const ALLIANCE_ZONE_DEPTH_M = 3.2;
const ALLIANCE_WALL_THICKNESS_M = 0.08;
const ALLIANCE_LOWER_HEIGHT_M = 0.92;
const ALLIANCE_GLASS_TOP_M = 1.98;
const ALLIANCE_GLASS_THICKNESS_M = 0.03;
const STANCHION_POST_SIZE_M = 0.09;
const STANCHION_POST_HEIGHT_M = 2.02;
const STANCHION_SPACING_M = 2.0;
const GUARDRAIL_HEIGHT_M = 0.52;
const GUARDRAIL_THICKNESS_M = 0.07;
const HUB_OFFSET_X_M = 3.65;
const HUB_BASE_HALF_X_M = 0.62;
const HUB_BASE_HALF_Y_M = 0.68;
const HUB_BASE_HEIGHT_M = 0.36;
const HUB_TOWER_HALF_X_M = 0.48;
const HUB_TOWER_HALF_Y_M = 0.54;
const HUB_TOWER_HEIGHT_M = 1.72;
const HUB_CAP_OVERHANG_M = 0.06;
const HUB_CAP_THICKNESS_M = 0.09;
const TRENCH_OFFSET_Y_M = 1.9;
const TRENCH_PILLAR_HALF_X_M = 0.35;
const TRENCH_PILLAR_HALF_Y_M = 0.38;
const TRENCH_PILLAR_HEIGHT_M = 0.92;
const TRENCH_BEAM_HALF_X_M = 0.24;
const TRENCH_BEAM_BOTTOM_Z_M = 0.92;
const TRENCH_BEAM_TOP_Z_M = 1.12;

export interface FieldMesh3d {
  /** Interleaved `[x, y, z, nx, ny, nz, r, g, b, a]` per vertex (3 vertices per triangle). */
  triangles: Float32Array;
  vertexCount: number;
  /** Number of leading opaque vertices before translucent/blended glass triangles. */
  opaqueVertexCount?: number;
  triangleCount: number;
  source: 'glb' | 'procedural';
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
}

export interface ParseGlbOptions {
  /** Preserve native Z-up coordinates instead of rotating glTF Y-up -> WPILib NWU Z-up. */
  preserveZUp?: boolean;
  /** Maximum triangles emitted into WebGL2 VBO (defaults to MAX_GLB_TRIANGLES). */
  maxTriangles?: number;
}

const UTF8_DECODER = new TextDecoder();

function identityMat4(): Float64Array {
  const m = new Float64Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

function mulMat4(a: Float64Array, b: Float64Array): Float64Array {
  const out = new Float64Array(16);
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

function composeTrsMat4(
  translation: readonly number[] | undefined,
  rotation: readonly number[] | undefined,
  scale: readonly number[] | undefined,
): Float64Array {
  const tx = translation && translation.length === 3 ? translation[0] : 0;
  const ty = translation && translation.length === 3 ? translation[1] : 0;
  const tz = translation && translation.length === 3 ? translation[2] : 0;

  let qx = rotation && rotation.length === 4 ? rotation[0] : 0;
  let qy = rotation && rotation.length === 4 ? rotation[1] : 0;
  let qz = rotation && rotation.length === 4 ? rotation[2] : 0;
  let qw = rotation && rotation.length === 4 ? rotation[3] : 1;
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > NORMAL_EPSILON) {
    qx /= qLen;
    qy /= qLen;
    qz /= qLen;
    qw /= qLen;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  const sx = scale && scale.length === 3 ? scale[0] : 1;
  const sy = scale && scale.length === 3 ? scale[1] : 1;
  const sz = scale && scale.length === 3 ? scale[2] : 1;

  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  const m = new Float64Array(16);
  m[0] = (1 - 2 * (yy + zz)) * sx;
  m[1] = (2 * (xy + wz)) * sx;
  m[2] = (2 * (xz - wy)) * sx;
  m[3] = 0;

  m[4] = (2 * (xy - wz)) * sy;
  m[5] = (1 - 2 * (xx + zz)) * sy;
  m[6] = (2 * (yz + wx)) * sy;
  m[7] = 0;

  m[8] = (2 * (xz + wy)) * sz;
  m[9] = (2 * (yz - wx)) * sz;
  m[10] = (1 - 2 * (xx + yy)) * sz;
  m[11] = 0;

  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  m[15] = 1;
  return m;
}

function transformPoint(
  m: Float64Array,
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

function upper3x3Det(m: Float64Array): number {
  const c0x = m[0];
  const c0y = m[1];
  const c0z = m[2];
  const c1x = m[4];
  const c1y = m[5];
  const c1z = m[6];
  const c2x = m[8];
  const c2y = m[9];
  const c2z = m[10];
  return (
    c0x * (c1y * c2z - c1z * c2y) +
    c0y * (c1z * c2x - c1x * c2z) +
    c0z * (c1x * c2y - c1y * c2x)
  );
}

// Signed cofactor normal transform (matches core/capture/gltf_loader.cc Mat4TransformNormal)
// so non-uniformly scaled or mirrored CAD sub-assemblies retain outward unit normals.
function transformNormal(
  m: Float64Array,
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  const c0x = m[0];
  const c0y = m[1];
  const c0z = m[2];
  const c1x = m[4];
  const c1y = m[5];
  const c1z = m[6];
  const c2x = m[8];
  const c2y = m[9];
  const c2z = m[10];

  const cof0x = c1y * c2z - c1z * c2y;
  const cof0y = c1z * c2x - c1x * c2z;
  const cof0z = c1x * c2y - c1y * c2x;

  const cof1x = c2y * c0z - c2z * c0y;
  const cof1y = c2z * c0x - c2x * c0z;
  const cof1z = c2x * c0y - c2y * c0x;

  const cof2x = c0y * c1z - c0z * c1y;
  const cof2y = c0z * c1x - c0x * c1z;
  const cof2z = c0x * c1y - c0y * c1x;

  const det = c0x * cof0x + c0y * cof0y + c0z * cof0z;
  const sign = det < 0 ? -1 : 1;
  const vx = sign * (cof0x * x + cof1x * y + cof2x * z);
  const vy = sign * (cof0y * x + cof1y * y + cof2y * z);
  const vz = sign * (cof0z * x + cof1z * y + cof2z * z);
  const len = Math.hypot(vx, vy, vz);
  if (len > NORMAL_EPSILON) {
    return [vx / len, vy / len, vz / len];
  }
  return [0, 0, 1];
}

function areaToHistBin(areaM2: number): number {
  if (!(areaM2 > AREA_HIST_MIN_M2)) return 0;
  const t = (Math.log(areaM2) - AREA_HIST_LOG_MIN) / AREA_HIST_LOG_SPAN;
  return Math.max(0, Math.min(AREA_HIST_BINS - 1, Math.floor(t * (AREA_HIST_BINS - 1))));
}

// Proper right-handed rotation (det = +1) mapping glTF (+X left, +Y up, +Z forward)
// to WPILib NWU (+X forward, +Y left, +Z up): (gx, gy, gz) -> (gz, gx, gy).
function gltfToWpiNwu(
  x: number,
  y: number,
  z: number,
  preserveZUp: boolean,
): [number, number, number] {
  return preserveZUp ? [x, y, z] : [z, x, y];
}

interface GltfBufferView {
  buffer?: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: string;
  min?: number[];
  max?: number[];
}

interface GltfMaterial {
  alphaMode?: string;
  pbrMetallicRoughness?: {
    baseColorFactor?: number[];
  };
}

interface GltfPrimitive {
  attributes?: Record<string, number>;
  indices?: number;
  material?: number;
  mode?: number;
}

interface GltfMesh {
  primitives?: GltfPrimitive[];
}

interface GltfNode {
  mesh?: number;
  children?: number[];
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}

interface GltfScene {
  nodes?: number[];
}

interface GltfDocument {
  asset?: {
    version?: string;
    extras?: Record<string, unknown>;
  };
  scene?: number;
  scenes?: GltfScene[];
  nodes?: GltfNode[];
  meshes?: GltfMesh[];
  materials?: GltfMaterial[];
  accessors?: GltfAccessor[];
  bufferViews?: GltfBufferView[];
}

interface DecodedPrimitive {
  positions: Float32Array;
  normals: Float32Array | null;
  indices: Uint32Array | null;
  triCount: number;
  rgba: [number, number, number, number];
  triAreas: Float32Array | null;
  maxTriArea: number;
}

interface DecodedMesh {
  primitives: DecodedPrimitive[];
  totalTris: number;
  localMin: [number, number, number];
  localMax: [number, number, number];
}

function readVec3Accessor(
  gltf: GltfDocument,
  accessorIdx: number,
  binView: DataView,
  binByteLength: number,
): Float32Array | null {
  const acc = gltf.accessors?.[accessorIdx];
  if (
    !acc ||
    acc.type !== 'VEC3' ||
    acc.componentType !== GLTF_COMPONENT_FLOAT ||
    !Number.isInteger(acc.count) ||
    acc.count < 0 ||
    typeof acc.bufferView !== 'number'
  ) {
    return null;
  }
  const bv = gltf.bufferViews?.[acc.bufferView];
  if (!bv || !Number.isInteger(bv.byteLength) || bv.byteLength < 0) return null;
  const bvOffset = bv.byteOffset ?? 0;
  const accOffset = acc.byteOffset ?? 0;
  if (bvOffset < 0 || accOffset < 0 || bvOffset + bv.byteLength > binByteLength) {
    return null;
  }
  const elemBytes = 3 * Float32Array.BYTES_PER_ELEMENT;
  const stride = bv.byteStride ?? elemBytes;
  if (stride < elemBytes) return null;
  if (acc.count > 0 && accOffset + (acc.count - 1) * stride + elemBytes > bv.byteLength) {
    return null;
  }

  const out = new Float32Array(acc.count * 3);
  const base = bvOffset + accOffset;
  for (let i = 0; i < acc.count; i += 1) {
    const off = base + i * stride;
    const x = binView.getFloat32(off, true);
    const y = binView.getFloat32(off + 4, true);
    const z = binView.getFloat32(off + 8, true);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return null;
    }
    out[i * 3] = x;
    out[i * 3 + 1] = y;
    out[i * 3 + 2] = z;
  }
  return out;
}

function readIndicesAccessor(
  gltf: GltfDocument,
  accessorIdx: number,
  binView: DataView,
  binByteLength: number,
  vertexCount: number,
): Uint32Array | null {
  const acc = gltf.accessors?.[accessorIdx];
  if (
    !acc ||
    acc.type !== 'SCALAR' ||
    !Number.isInteger(acc.count) ||
    acc.count < 0 ||
    typeof acc.bufferView !== 'number'
  ) {
    return null;
  }
  const bv = gltf.bufferViews?.[acc.bufferView];
  if (!bv || !Number.isInteger(bv.byteLength) || bv.byteLength < 0) return null;
  const bvOffset = bv.byteOffset ?? 0;
  const accOffset = acc.byteOffset ?? 0;
  if (bvOffset < 0 || accOffset < 0 || bvOffset + bv.byteLength > binByteLength) {
    return null;
  }

  let compBytes = 0;
  if (acc.componentType === GLTF_COMPONENT_UNSIGNED_BYTE) compBytes = 1;
  else if (acc.componentType === GLTF_COMPONENT_UNSIGNED_SHORT) compBytes = 2;
  else if (acc.componentType === GLTF_COMPONENT_UNSIGNED_INT) compBytes = 4;
  else return null;

  const stride = bv.byteStride ?? compBytes;
  if (stride < compBytes) return null;
  if (acc.count > 0 && accOffset + (acc.count - 1) * stride + compBytes > bv.byteLength) {
    return null;
  }

  const out = new Uint32Array(acc.count);
  const base = bvOffset + accOffset;
  for (let i = 0; i < acc.count; i += 1) {
    const off = base + i * stride;
    let idx: number;
    if (acc.componentType === GLTF_COMPONENT_UNSIGNED_BYTE) {
      idx = binView.getUint8(off);
    } else if (acc.componentType === GLTF_COMPONENT_UNSIGNED_SHORT) {
      idx = binView.getUint16(off, true);
    } else {
      idx = binView.getUint32(off, true);
    }
    if (idx >= vertexCount) return null;
    out[i] = idx;
  }
  return out;
}

function readMaterialRgba(
  gltf: GltfDocument,
  materialIdx: number | undefined,
): [number, number, number, number] {
  if (typeof materialIdx !== 'number') {
    return [...DEFAULT_UNBOUND_MATERIAL_RGBA];
  }
  const mat = gltf.materials?.[materialIdx];
  if (!mat) {
    return [...DEFAULT_UNBOUND_MATERIAL_RGBA];
  }
  const factor = mat.pbrMetallicRoughness?.baseColorFactor;
  if (!Array.isArray(factor) || factor.length < 3) {
    return [...GLTF_SPEC_DEFAULT_BASE_COLOR];
  }
  const clamp01 = (v: unknown, fb: number) =>
    typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : fb;
  return [
    clamp01(factor[0], GLTF_SPEC_DEFAULT_BASE_COLOR[0]),
    clamp01(factor[1], GLTF_SPEC_DEFAULT_BASE_COLOR[1]),
    clamp01(factor[2], GLTF_SPEC_DEFAULT_BASE_COLOR[2]),
    clamp01(factor[3], GLTF_SPEC_DEFAULT_BASE_COLOR[3]),
  ];
}

function computeFaceNormal(
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
): [number, number, number] {
  const e1x = p1[0] - p0[0];
  const e1y = p1[1] - p0[1];
  const e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0];
  const e2y = p2[1] - p0[1];
  const e2z = p2[2] - p0[2];
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const len = Math.hypot(nx, ny, nz);
  if (len > NORMAL_EPSILON) {
    return [nx / len, ny / len, nz / len];
  }
  return [0, 0, 1];
}

function decodeUniqueMesh(
  gltf: GltfDocument,
  meshIdx: number,
  binView: DataView,
  binLength: number,
): DecodedMesh | null {
  const mesh = gltf.meshes?.[meshIdx];
  if (!mesh || !Array.isArray(mesh.primitives)) {
    return {
      primitives: [],
      totalTris: 0,
      localMin: [0, 0, 0],
      localMax: [0, 0, 0],
    };
  }
  const primitives: DecodedPrimitive[] = [];
  let totalTris = 0;
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (const prim of mesh.primitives) {
    const mode = prim.mode ?? GLTF_MODE_TRIANGLES;
    if (mode !== GLTF_MODE_TRIANGLES) continue;
    const posAccIdx = prim.attributes?.POSITION;
    if (typeof posAccIdx !== 'number') return null;
    const positions = readVec3Accessor(gltf, posAccIdx, binView, binLength);
    if (!positions) return null;
    const vCount = positions.length / 3;

    const normAccIdx = prim.attributes?.NORMAL;
    const normals =
      typeof normAccIdx === 'number'
        ? readVec3Accessor(gltf, normAccIdx, binView, binLength)
        : null;
    if (typeof normAccIdx === 'number' && !normals) return null;

    let indices: Uint32Array | null = null;
    if (typeof prim.indices === 'number') {
      indices = readIndicesAccessor(gltf, prim.indices, binView, binLength, vCount);
      if (!indices) return null;
    }

    const triCount = Math.floor((indices ? indices.length : vCount) / 3);
    if (triCount <= 0) continue;

    const rgba = readMaterialRgba(gltf, prim.material);
    const mat = typeof prim.material === 'number' ? gltf.materials?.[prim.material] : undefined;
    if (mat?.alphaMode === 'BLEND' && rgba[3] < MIN_VISIBLE_ALPHA) {
      continue;
    }

    for (let i = 0; i < vCount; i += 1) {
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }

    primitives.push({
      positions,
      normals,
      indices,
      triCount,
      rgba,
      triAreas: null,
      maxTriArea: 0,
    });
    totalTris += triCount;
  }

  return {
    primitives,
    totalTris,
    localMin: Number.isFinite(minX) ? [minX, minY, minZ] : [0, 0, 0],
    localMax: Number.isFinite(maxX) ? [maxX, maxY, maxZ] : [0, 0, 0],
  };
}

function ensurePrimitiveTriAreas(prim: DecodedPrimitive): Float32Array {
  if (prim.triAreas) return prim.triAreas;
  const areas = new Float32Array(prim.triCount);
  const posArr = prim.positions;
  const idxArr = prim.indices;
  let maxArea = 0;
  for (let t = 0; t < prim.triCount; t += 1) {
    const baseIdx = t * 3;
    const i0 = idxArr ? idxArr[baseIdx] : baseIdx;
    const i1 = idxArr ? idxArr[baseIdx + 1] : baseIdx + 1;
    const i2 = idxArr ? idxArr[baseIdx + 2] : baseIdx + 2;
    const x0 = posArr[i0 * 3];
    const y0 = posArr[i0 * 3 + 1];
    const z0 = posArr[i0 * 3 + 2];
    const e1x = posArr[i1 * 3] - x0;
    const e1y = posArr[i1 * 3 + 1] - y0;
    const e1z = posArr[i1 * 3 + 2] - z0;
    const e2x = posArr[i2 * 3] - x0;
    const e2y = posArr[i2 * 3 + 1] - y0;
    const e2z = posArr[i2 * 3 + 2] - z0;
    const area =
      0.5 *
      Math.hypot(
        e1y * e2z - e1z * e2y,
        e1z * e2x - e1x * e2z,
        e1x * e2y - e1y * e2x,
      );
    areas[t] = area;
    if (area > maxArea) maxArea = area;
  }
  prim.triAreas = areas;
  prim.maxTriArea = maxArea;
  return areas;
}

/**
 * Parses a standard glTF 2.0 `.glb` binary into a flat WPILib NWU Z-up `FieldMesh3d`
 * aligned to the active `FieldSpec` origin (`field_center` vs `blue_wall`).
 * Uses two-pass instanced caching with automatic Z-up/aspect-ratio detection and
 * proportional triangle budgeting so multi-million-triangle Onshape FRC CAD assemblies
 * render smoothly across the entire field in WebGL2.
 * Returns `null` fail-closed on invalid magic, unsupported version, truncated chunks,
 * out-of-bounds accessors, non-finite coordinates, or empty meshes.
 */
export function parseGlbFieldMesh(
  buf: ArrayBuffer,
  field: FieldSpec | null | undefined,
  options: ParseGlbOptions = {},
): FieldMesh3d | null {
  if (buf.byteLength < GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES) {
    return null;
  }
  const view = new DataView(buf);
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  const totalLength = view.getUint32(8, true);
  if (
    magic !== GLB_MAGIC ||
    version !== GLB_VERSION_2 ||
    totalLength < GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES ||
    totalLength > buf.byteLength
  ) {
    return null;
  }

  let cursor = GLB_HEADER_BYTES;
  let jsonBytes: Uint8Array | null = null;
  let binOffset = 0;
  let binLength = 0;

  while (cursor + GLB_CHUNK_HEADER_BYTES <= totalLength) {
    const chunkLen = view.getUint32(cursor, true);
    const chunkType = view.getUint32(cursor + 4, true);
    cursor += GLB_CHUNK_HEADER_BYTES;
    if (cursor + chunkLen > totalLength) {
      return null;
    }
    if (chunkType === GLB_CHUNK_TYPE_JSON && jsonBytes === null) {
      jsonBytes = new Uint8Array(buf, cursor, chunkLen);
    } else if (chunkType === GLB_CHUNK_TYPE_BIN && binLength === 0) {
      binOffset = cursor;
      binLength = chunkLen;
    }
    cursor += chunkLen;
  }
  if (!jsonBytes) return null;

  let gltf: GltfDocument;
  try {
    const parsed = JSON.parse(UTF8_DECODER.decode(jsonBytes)) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    gltf = parsed as GltfDocument;
  } catch {
    return null;
  }

  const maxTriangles =
    typeof options.maxTriangles === 'number' &&
    Number.isInteger(options.maxTriangles) &&
    options.maxTriangles > 0
      ? options.maxTriangles
      : MAX_GLB_TRIANGLES;

  const extras = gltf.asset?.extras;
  const upAxisStr = typeof extras?.upAxis === 'string' ? extras.upAxis : '';
  const explicitPreserveZUp =
    options.preserveZUp !== undefined
      ? options.preserveZUp
      : extras?.coordinateSystem === 'z_up' ||
          extras?.z_up === true ||
          Z_UP_AXIS_VALUES.has(upAxisStr)
        ? true
        : undefined;

  const binView = new DataView(buf, binOffset, binLength);
  const nodes = gltf.nodes ?? [];
  const meshes = gltf.meshes ?? [];
  if (meshes.length === 0) return null;

  // Pass 1: Walk scene graph once, decode each unique mesh at most once, collect instances & full raw AABB.
  const decodedCache = new Map<number, DecodedMesh>();
  interface MeshInstance {
    meshIdx: number;
    mesh: DecodedMesh;
    worldMat: Float64Array;
    det: number;
    areaScale: number;
  }
  const instances: MeshInstance[] = [];
  let totalSceneTris = 0;
  let failed = false;

  let rawMinX = Number.POSITIVE_INFINITY;
  let rawMinY = Number.POSITIVE_INFINITY;
  let rawMinZ = Number.POSITIVE_INFINITY;
  let rawMaxX = Number.NEGATIVE_INFINITY;
  let rawMaxY = Number.NEGATIVE_INFINITY;
  let rawMaxZ = Number.NEGATIVE_INFINITY;

  const getDecodedMesh = (meshIdx: number): DecodedMesh | null => {
    const cached = decodedCache.get(meshIdx);
    if (cached) return cached;
    const decoded = decodeUniqueMesh(gltf, meshIdx, binView, binLength);
    if (!decoded) return null;
    decodedCache.set(meshIdx, decoded);
    return decoded;
  };

  const recordInstance = (meshIdx: number, worldMat: Float64Array) => {
    const dm = getDecodedMesh(meshIdx);
    if (!dm) {
      failed = true;
      return;
    }
    if (dm.totalTris === 0) return;

    for (let dx = 0; dx < 2; dx += 1) {
      const lx = dx === 0 ? dm.localMin[0] : dm.localMax[0];
      for (let dy = 0; dy < 2; dy += 1) {
        const ly = dy === 0 ? dm.localMin[1] : dm.localMax[1];
        for (let dz = 0; dz < 2; dz += 1) {
          const lz = dz === 0 ? dm.localMin[2] : dm.localMax[2];
          const [wx, wy, wz] = transformPoint(worldMat, lx, ly, lz);
          if (wx < rawMinX) rawMinX = wx;
          if (wy < rawMinY) rawMinY = wy;
          if (wz < rawMinZ) rawMinZ = wz;
          if (wx > rawMaxX) rawMaxX = wx;
          if (wy > rawMaxY) rawMaxY = wy;
          if (wz > rawMaxZ) rawMaxZ = wz;
        }
      }
    }

    const det = upper3x3Det(worldMat);
    const absDet = Math.abs(det);
    const areaScale = absDet > DET_EPSILON ? Math.cbrt(absDet * absDet) : 0;
    instances.push({meshIdx, mesh: dm, worldMat, det, areaScale});
    totalSceneTris += dm.totalTris;
  };

  const walkNode = (
    nodeIdx: number,
    parentMat: Float64Array,
    activeStack: Set<number>,
    depth: number,
  ) => {
    if (failed || depth > MAX_NODE_RECURSION_DEPTH || activeStack.has(nodeIdx)) return;
    const node = nodes[nodeIdx];
    if (!node) return;
    activeStack.add(nodeIdx);

    let localMat: Float64Array;
    if (
      Array.isArray(node.matrix) &&
      node.matrix.length === 16 &&
      node.matrix.every((n) => typeof n === 'number' && Number.isFinite(n))
    ) {
      localMat = Float64Array.from(node.matrix);
    } else {
      localMat = composeTrsMat4(node.translation, node.rotation, node.scale);
    }
    const worldMat = mulMat4(parentMat, localMat);

    if (typeof node.mesh === 'number') {
      recordInstance(node.mesh, worldMat);
    }
    if (Array.isArray(node.children)) {
      for (const childIdx of node.children) {
        walkNode(childIdx, worldMat, activeStack, depth + 1);
      }
    }
    activeStack.delete(nodeIdx);
  };

  const sceneIdx = typeof gltf.scene === 'number' ? gltf.scene : 0;
  const sceneNodes = gltf.scenes?.[sceneIdx]?.nodes;
  if (Array.isArray(sceneNodes) && sceneNodes.length > 0) {
    for (const rootIdx of sceneNodes) {
      walkNode(rootIdx, identityMat4(), new Set(), 0);
    }
  } else if (nodes.length > 0) {
    for (let i = 0; i < nodes.length; i += 1) {
      walkNode(i, identityMat4(), new Set(), 0);
    }
  } else {
    for (let m = 0; m < meshes.length; m += 1) {
      recordInstance(m, identityMat4());
    }
  }

  if (failed || totalSceneTris === 0 || instances.length === 0) return null;

  // Auto-detect native Z-up full-field CAD exports (e.g. Onshape PTC) when extras omit up-axis.
  // Exact 1:1 parity with core/capture/gltf_loader.cc.
  const rawExtX = rawMaxX - rawMinX;
  const rawExtY = rawMaxY - rawMinY;
  const rawExtZ = rawMaxZ - rawMinZ;
  const autoDetectedZUp =
    explicitPreserveZUp === undefined &&
    rawExtX >= AUTO_Z_UP_MIN_HORIZONTAL_EXTENT_M &&
    rawExtY >= AUTO_Z_UP_MIN_HORIZONTAL_EXTENT_M &&
    rawExtZ >= AUTO_Z_UP_MIN_VERTICAL_EXTENT_M &&
    rawExtZ <= AUTO_Z_UP_MAX_VERTICAL_EXTENT_M &&
    rawExtZ < AUTO_Z_UP_HEIGHT_RATIO * Math.min(rawExtX, rawExtY) &&
    rawMinZ >= -AUTO_Z_UP_FLOOR_TOL_M;
  const preserveZUp = explicitPreserveZUp === true || autoDetectedZUp;

  // When a CAD assembly exceeds the WebGL2 triangle budget, use a 64-bin log-area histogram
  // to keep 100% of large structural surfaces solid (walls, carpet, hubs, trenches, bumps, glass)
  // while culling microscopic bolt/rivet/fillet triangles instead of striding holes into panels.
  const overBudget = totalSceneTris > maxTriangles;
  let cutoffBin = -1;
  let cutoffBinTotal = 0;
  let cutoffBinBudget = 0;
  let cutoffAcc = 0;

  if (overBudget) {
    const areaHist = new Float64Array(AREA_HIST_BINS);
    const rigidMeshCounts = new Map<number, number>();
    const scaledInstances: MeshInstance[] = [];

    for (const inst of instances) {
      if (Math.abs(inst.areaScale - 1) <= UNIT_SCALE_TOLERANCE) {
        rigidMeshCounts.set(inst.meshIdx, (rigidMeshCounts.get(inst.meshIdx) ?? 0) + 1);
      } else {
        scaledInstances.push(inst);
      }
    }

    for (const [meshIdx, count] of rigidMeshCounts) {
      const dm = decodedCache.get(meshIdx);
      if (!dm) continue;
      for (const prim of dm.primitives) {
        const areas = ensurePrimitiveTriAreas(prim);
        for (let t = 0; t < prim.triCount; t += 1) {
          areaHist[areaToHistBin(areas[t])] += count;
        }
      }
    }

    for (const inst of scaledInstances) {
      const scale = inst.areaScale;
      for (const prim of inst.mesh.primitives) {
        const areas = ensurePrimitiveTriAreas(prim);
        for (let t = 0; t < prim.triCount; t += 1) {
          areaHist[areaToHistBin(areas[t] * scale)] += 1;
        }
      }
    }

    let strictlyAboveTris = 0;
    cutoffBin = 0;
    for (let b = AREA_HIST_BINS - 1; b >= 0; b -= 1) {
      if (strictlyAboveTris + areaHist[b] > maxTriangles) {
        cutoffBin = b;
        cutoffBinTotal = areaHist[b];
        cutoffBinBudget = Math.max(0, maxTriangles - strictlyAboveTris);
        break;
      }
      strictlyAboveTris += areaHist[b];
    }
  }

  // Pass 2: Emit opaque and translucent triangles into pre-allocated Float32Arrays (zero GC spikes).
  const allocTris = Math.min(totalSceneTris, maxTriangles);
  const floatsPerTri = FIELD_MESH_VERTEX_FLOATS * 3;
  const opaqueBuf = new Float32Array(allocTris * floatsPerTri);
  const blendBuf = new Float32Array(allocTris * floatsPerTri);
  let opaqueTris = 0;
  let blendTris = 0;

  for (const inst of instances) {
    if (opaqueTris + blendTris >= maxTriangles) break;
    const wm = inst.worldMat;
    const flipWinding = inst.det < -DET_EPSILON;
    const areaScale = inst.areaScale;

    for (const prim of inst.mesh.primitives) {
      if (opaqueTris + blendTris >= maxTriangles) break;
      const areas = overBudget ? ensurePrimitiveTriAreas(prim) : null;
      if (overBudget) {
        const maxBin = areaToHistBin(prim.maxTriArea * areaScale);
        if (maxBin < cutoffBin || (maxBin === cutoffBin && cutoffBinBudget <= 0)) {
          continue;
        }
      }

      const posArr = prim.positions;
      const normArr = prim.normals;
      const idxArr = prim.indices;
      const rgba = prim.rgba;
      const isOpaque = rgba[3] >= OPAQUE_ALPHA_THRESHOLD;

      for (let t = 0; t < prim.triCount; t += 1) {
        if (opaqueTris + blendTris >= maxTriangles) break;
        if (overBudget && areas) {
          const bin = areaToHistBin(areas[t] * areaScale);
          if (bin < cutoffBin) continue;
          if (bin === cutoffBin) {
            if (cutoffBinBudget <= 0 || cutoffBinTotal <= 0) continue;
            cutoffAcc += cutoffBinBudget;
            if (cutoffAcc < cutoffBinTotal) continue;
            cutoffAcc -= cutoffBinTotal;
          }
        }

        const baseIdx = t * 3;
        const i0 = idxArr ? idxArr[baseIdx] : baseIdx;
        const i1Raw = idxArr ? idxArr[baseIdx + 1] : baseIdx + 1;
        const i2Raw = idxArr ? idxArr[baseIdx + 2] : baseIdx + 2;
        const i1 = flipWinding ? i2Raw : i1Raw;
        const i2 = flipWinding ? i1Raw : i2Raw;

        const w0 = transformPoint(wm, posArr[i0 * 3], posArr[i0 * 3 + 1], posArr[i0 * 3 + 2]);
        const w1 = transformPoint(wm, posArr[i1 * 3], posArr[i1 * 3 + 1], posArr[i1 * 3 + 2]);
        const w2 = transformPoint(wm, posArr[i2 * 3], posArr[i2 * 3 + 1], posArr[i2 * 3 + 2]);

        const p0 = gltfToWpiNwu(w0[0], w0[1], w0[2], preserveZUp);
        const p1 = gltfToWpiNwu(w1[0], w1[1], w1[2], preserveZUp);
        const p2 = gltfToWpiNwu(w2[0], w2[1], w2[2], preserveZUp);

        let n0: [number, number, number];
        let n1: [number, number, number];
        let n2: [number, number, number];
        if (normArr) {
          const vn0 = transformNormal(wm, normArr[i0 * 3], normArr[i0 * 3 + 1], normArr[i0 * 3 + 2]);
          const vn1 = transformNormal(wm, normArr[i1 * 3], normArr[i1 * 3 + 1], normArr[i1 * 3 + 2]);
          const vn2 = transformNormal(wm, normArr[i2 * 3], normArr[i2 * 3 + 1], normArr[i2 * 3 + 2]);
          n0 = gltfToWpiNwu(vn0[0], vn0[1], vn0[2], preserveZUp);
          n1 = gltfToWpiNwu(vn1[0], vn1[1], vn1[2], preserveZUp);
          n2 = gltfToWpiNwu(vn2[0], vn2[1], vn2[2], preserveZUp);
        } else {
          const fn = computeFaceNormal(p0, p1, p2);
          n0 = fn;
          n1 = fn;
          n2 = fn;
        }

        const dst = isOpaque ? opaqueBuf : blendBuf;
        const outOff = (isOpaque ? opaqueTris++ : blendTris++) * floatsPerTri;
        dst[outOff] = p0[0];
        dst[outOff + 1] = p0[1];
        dst[outOff + 2] = p0[2];
        dst[outOff + 3] = n0[0];
        dst[outOff + 4] = n0[1];
        dst[outOff + 5] = n0[2];
        dst[outOff + 6] = rgba[0];
        dst[outOff + 7] = rgba[1];
        dst[outOff + 8] = rgba[2];
        dst[outOff + 9] = rgba[3];

        dst[outOff + 10] = p1[0];
        dst[outOff + 11] = p1[1];
        dst[outOff + 12] = p1[2];
        dst[outOff + 13] = n1[0];
        dst[outOff + 14] = n1[1];
        dst[outOff + 15] = n1[2];
        dst[outOff + 16] = rgba[0];
        dst[outOff + 17] = rgba[1];
        dst[outOff + 18] = rgba[2];
        dst[outOff + 19] = rgba[3];

        dst[outOff + 20] = p2[0];
        dst[outOff + 21] = p2[1];
        dst[outOff + 22] = p2[2];
        dst[outOff + 23] = n2[0];
        dst[outOff + 24] = n2[1];
        dst[outOff + 25] = n2[2];
        dst[outOff + 26] = rgba[0];
        dst[outOff + 27] = rgba[1];
        dst[outOff + 28] = rgba[2];
        dst[outOff + 29] = rgba[3];
      }
    }
  }

  const triangleCount = opaqueTris + blendTris;
  if (triangleCount === 0) return null;

  // Concatenate opaque geometry first, translucent glass/covers last for clean alpha blending.
  const triangles = new Float32Array(triangleCount * floatsPerTri);
  if (opaqueTris > 0) {
    triangles.set(opaqueBuf.subarray(0, opaqueTris * floatsPerTri), 0);
  }
  if (blendTris > 0) {
    triangles.set(
      blendBuf.subarray(0, blendTris * floatsPerTri),
      opaqueTris * floatsPerTri,
    );
  }
  const vertexCount = triangleCount * 3;

  const computeBounds = () => {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < vertexCount; i += 1) {
      const off = i * FIELD_MESH_VERTEX_FLOATS;
      const x = triangles[off];
      const y = triangles[off + 1];
      const z = triangles[off + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    return {minX, minY, minZ, maxX, maxY, maxZ};
  };

  let {minX, minY, minZ, maxX, maxY, maxZ} = computeBounds();
  const fieldBounds = getFieldBounds(field);
  const extentX = maxX - minX;
  const extentY = maxY - minY;
  if (
    explicitPreserveZUp !== true &&
    extentX >= MIN_FIELD_FOOTPRINT_EXTENT_M &&
    extentY >= MIN_FIELD_FOOTPRINT_EXTENT_M &&
    fieldBounds.lengthM > fieldBounds.widthM * FIELD_ASPECT_ALIGN_RATIO &&
    extentY > extentX * FIELD_ASPECT_ALIGN_RATIO
  ) {
    // Field CAD exported with long axis along glTF +X -> rotate -90 deg around Z (det = +1)
    // so field length aligns with WPILib NWU +X (exact parity with core/capture/gltf_loader.cc).
    for (let i = 0; i < vertexCount; i += 1) {
      const off = i * FIELD_MESH_VERTEX_FLOATS;
      const px = triangles[off];
      const py = triangles[off + 1];
      triangles[off] = py;
      triangles[off + 1] = -px;

      const nx = triangles[off + 3];
      const ny = triangles[off + 4];
      triangles[off + 3] = ny;
      triangles[off + 4] = -nx;
    }
    ({minX, minY, minZ, maxX, maxY, maxZ} = computeBounds());
  }

  // If a full-field CAD mesh already spans the WPILib origin (0, 0) in both X and Y
  // (e.g. Onshape 2026 Rebuilt with an asymmetric +Y scoring table outside the guardrails),
  // preserve its native (0, 0) center rather than shifting by the asymmetric AABB midpoint.
  const targetCenterX = (fieldBounds.minX + fieldBounds.maxX) * 0.5;
  const targetCenterY = (fieldBounds.minY + fieldBounds.maxY) * 0.5;
  const alreadyCenteredOnOrigin =
    minX < -fieldBounds.lengthM * ORIGIN_CENTERED_FIELD_FRACTION &&
    maxX > fieldBounds.lengthM * ORIGIN_CENTERED_FIELD_FRACTION &&
    minY < -fieldBounds.widthM * ORIGIN_CENTERED_FIELD_FRACTION &&
    maxY > fieldBounds.widthM * ORIGIN_CENTERED_FIELD_FRACTION &&
    minZ >= -ORIGIN_CENTERED_FLOOR_TOL_M &&
    minZ <= ORIGIN_CENTERED_FLOOR_TOL_M;
  const shiftX = alreadyCenteredOnOrigin ? targetCenterX : targetCenterX - (minX + maxX) * 0.5;
  const shiftY = alreadyCenteredOnOrigin ? targetCenterY : targetCenterY - (minY + maxY) * 0.5;
  if (Math.abs(shiftX) > NORMAL_EPSILON || Math.abs(shiftY) > NORMAL_EPSILON) {
    for (let i = 0; i < vertexCount; i += 1) {
      const off = i * FIELD_MESH_VERTEX_FLOATS;
      triangles[off] += shiftX;
      triangles[off + 1] += shiftY;
    }
    minX += shiftX;
    maxX += shiftX;
    minY += shiftY;
    maxY += shiftY;
  }

  return {
    triangles,
    vertexCount,
    opaqueVertexCount: opaqueTris * 3,
    triangleCount,
    source: 'glb',
    boundsMin: [minX, minY, minZ],
    boundsMax: [maxX, maxY, maxZ],
  };
}

function pushQuad(
  out: number[],
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  n: [number, number, number],
  rgba: readonly [number, number, number, number],
): void {
  out.push(
    p0[0], p0[1], p0[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
    p1[0], p1[1], p1[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
    p2[0], p2[1], p2[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
    p0[0], p0[1], p0[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
    p2[0], p2[1], p2[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
    p3[0], p3[1], p3[2], n[0], n[1], n[2], rgba[0], rgba[1], rgba[2], rgba[3],
  );
}

function pushAxisAlignedBox(
  out: number[],
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  rgba: readonly [number, number, number, number],
): void {
  // +Z top
  pushQuad(out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], rgba);
  // -Z bottom
  pushQuad(out, [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [0, 0, -1], rgba);
  // +X front
  pushQuad(out, [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [1, 0, 0], rgba);
  // -X back
  pushQuad(out, [x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [-1, 0, 0], rgba);
  // +Y left
  pushQuad(out, [x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [0, 1, 0], rgba);
  // -Y right
  pushQuad(out, [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], rgba);
}

/**
 * Generates a realistic, lit 3D procedural FRC field mesh aligned to `field`
 * (`field_center` or legacy `blue_wall`), including carpet deck, alliance walls + glass,
 * stanchions, side guardrails, symmetric scoring hubs/towers, and midfield trench arches.
 */
export function buildProceduralFieldMesh3d(
  field: FieldSpec | null | undefined,
): FieldMesh3d {
  const bounds = getFieldBounds(field);
  const isCenter = bounds.origin === 'field_center';
  const minX = bounds.minX;
  const maxX = bounds.maxX;
  const minY = bounds.minY;
  const maxY = bounds.maxY;
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;

  const verts: number[] = [];

  const carpetNeutral: [number, number, number, number] = [0.22, 0.25, 0.3, 1.0];
  const carpetRedZone: [number, number, number, number] = [0.32, 0.21, 0.23, 1.0];
  const carpetBlueZone: [number, number, number, number] = [0.19, 0.24, 0.34, 1.0];
  const tapeWhite: [number, number, number, number] = [0.9, 0.92, 0.95, 1.0];
  const redWall: [number, number, number, number] = [0.76, 0.16, 0.22, 1.0];
  const blueWall: [number, number, number, number] = [0.12, 0.42, 0.82, 1.0];
  const glassTint: [number, number, number, number] = [0.68, 0.82, 0.94, 0.32];
  const aluminum: [number, number, number, number] = [0.64, 0.69, 0.76, 1.0];
  const guardrail: [number, number, number, number] = [0.46, 0.52, 0.6, 0.78];
  const hubBase: [number, number, number, number] = [0.3, 0.34, 0.4, 1.0];
  const trenchAmber: [number, number, number, number] = [0.85, 0.56, 0.14, 1.0];

  const leftWallCol = isCenter ? redWall : blueWall;
  const rightWallCol = isCenter ? blueWall : redWall;
  const leftZoneCol = isCenter ? carpetRedZone : carpetBlueZone;
  const rightZoneCol = isCenter ? carpetBlueZone : carpetRedZone;

  // 1. Carpet floor deck + subtle alliance end zones + crisp white field lines
  const zoneDepth = Math.min(ALLIANCE_ZONE_DEPTH_M, bounds.lengthM * 0.24);
  pushAxisAlignedBox(verts, minX, minY, -CARPET_DECK_THICKNESS_M, minX + zoneDepth, maxY, 0, leftZoneCol);
  pushAxisAlignedBox(verts, minX + zoneDepth, minY, -CARPET_DECK_THICKNESS_M, maxX - zoneDepth, maxY, 0, carpetNeutral);
  pushAxisAlignedBox(verts, maxX - zoneDepth, minY, -CARPET_DECK_THICKNESS_M, maxX, maxY, 0, rightZoneCol);

  // Center line & alliance zone tape accents
  const halfTape = TAPE_WIDTH_M * 0.5;
  pushQuad(
    verts,
    [cx - halfTape, minY, TAPE_Z_M],
    [cx + halfTape, minY, TAPE_Z_M],
    [cx + halfTape, maxY, TAPE_Z_M],
    [cx - halfTape, maxY, TAPE_Z_M],
    [0, 0, 1],
    tapeWhite,
  );
  pushQuad(
    verts,
    [minX + zoneDepth - halfTape, minY, TAPE_Z_M],
    [minX + zoneDepth + halfTape, minY, TAPE_Z_M],
    [minX + zoneDepth + halfTape, maxY, TAPE_Z_M],
    [minX + zoneDepth - halfTape, maxY, TAPE_Z_M],
    [0, 0, 1],
    leftWallCol,
  );
  pushQuad(
    verts,
    [maxX - zoneDepth - halfTape, minY, TAPE_Z_M],
    [maxX - zoneDepth + halfTape, minY, TAPE_Z_M],
    [maxX - zoneDepth + halfTape, maxY, TAPE_Z_M],
    [maxX - zoneDepth - halfTape, maxY, TAPE_Z_M],
    [0, 0, 1],
    rightWallCol,
  );

  // 2. Alliance walls (lower solid base + translucent polycarbonate upper glass + aluminum stanchions)
  pushAxisAlignedBox(
    verts,
    minX - ALLIANCE_WALL_THICKNESS_M,
    minY,
    0,
    minX,
    maxY,
    ALLIANCE_LOWER_HEIGHT_M,
    leftWallCol,
  );
  pushAxisAlignedBox(
    verts,
    maxX,
    minY,
    0,
    maxX + ALLIANCE_WALL_THICKNESS_M,
    maxY,
    ALLIANCE_LOWER_HEIGHT_M,
    rightWallCol,
  );

  // Stanchions along both alliance walls
  const halfPost = STANCHION_POST_SIZE_M * 0.5;
  for (let y = minY; y <= maxY + 1e-4; y += STANCHION_SPACING_M) {
    const py = Math.min(maxY, y);
    pushAxisAlignedBox(
      verts,
      minX - ALLIANCE_WALL_THICKNESS_M,
      py - halfPost,
      0,
      minX + 0.02,
      py + halfPost,
      STANCHION_POST_HEIGHT_M,
      aluminum,
    );
    pushAxisAlignedBox(
      verts,
      maxX - 0.02,
      py - halfPost,
      0,
      maxX + ALLIANCE_WALL_THICKNESS_M,
      py + halfPost,
      STANCHION_POST_HEIGHT_M,
      aluminum,
    );
  }

  // 3. Side guardrails
  pushAxisAlignedBox(
    verts,
    minX,
    minY - GUARDRAIL_THICKNESS_M,
    0,
    maxX,
    minY,
    GUARDRAIL_HEIGHT_M,
    guardrail,
  );
  pushAxisAlignedBox(
    verts,
    minX,
    maxY,
    0,
    maxX,
    maxY + GUARDRAIL_THICKNESS_M,
    GUARDRAIL_HEIGHT_M,
    guardrail,
  );

  // 4. Symmetric scoring hubs / towers (aligned with 2026 FRC Rebuilt midfield hubs)
  const hubOffsetX = Math.min(HUB_OFFSET_X_M, bounds.lengthM * 0.25);
  for (const [hx, col] of [
    [cx - hubOffsetX, leftWallCol],
    [cx + hubOffsetX, rightWallCol],
  ] as const) {
    pushAxisAlignedBox(
      verts,
      hx - HUB_BASE_HALF_X_M,
      cy - HUB_BASE_HALF_Y_M,
      0,
      hx + HUB_BASE_HALF_X_M,
      cy + HUB_BASE_HALF_Y_M,
      HUB_BASE_HEIGHT_M,
      hubBase,
    );
    pushAxisAlignedBox(
      verts,
      hx - HUB_TOWER_HALF_X_M,
      cy - HUB_TOWER_HALF_Y_M,
      HUB_BASE_HEIGHT_M,
      hx + HUB_TOWER_HALF_X_M,
      cy + HUB_TOWER_HALF_Y_M,
      HUB_TOWER_HEIGHT_M - HUB_CAP_THICKNESS_M,
      col,
    );
    pushAxisAlignedBox(
      verts,
      hx - HUB_TOWER_HALF_X_M - HUB_CAP_OVERHANG_M,
      cy - HUB_TOWER_HALF_Y_M - HUB_CAP_OVERHANG_M,
      HUB_TOWER_HEIGHT_M - HUB_CAP_THICKNESS_M,
      hx + HUB_TOWER_HALF_X_M + HUB_CAP_OVERHANG_M,
      cy + HUB_TOWER_HALF_Y_M + HUB_CAP_OVERHANG_M,
      HUB_TOWER_HEIGHT_M,
      aluminum,
    );
  }

  // 5. Midfield trench / truss pillars + overhead crossbar
  const trenchY = Math.min(TRENCH_OFFSET_Y_M, bounds.widthM * 0.28);
  for (const ty of [cy - trenchY, cy + trenchY]) {
    pushAxisAlignedBox(
      verts,
      cx - TRENCH_PILLAR_HALF_X_M,
      ty - TRENCH_PILLAR_HALF_Y_M,
      0,
      cx + TRENCH_PILLAR_HALF_X_M,
      ty + TRENCH_PILLAR_HALF_Y_M,
      TRENCH_PILLAR_HEIGHT_M,
      trenchAmber,
    );
  }
  pushAxisAlignedBox(
    verts,
    cx - TRENCH_BEAM_HALF_X_M,
    cy - trenchY - TRENCH_PILLAR_HALF_Y_M,
    TRENCH_BEAM_BOTTOM_Z_M,
    cx + TRENCH_BEAM_HALF_X_M,
    cy + trenchY + TRENCH_PILLAR_HALF_Y_M,
    TRENCH_BEAM_TOP_Z_M,
    aluminum,
  );

  // 6. Translucent upper driver-station polycarbonate glass (appended last for clean alpha blending)
  const opaqueVertexCount = verts.length / FIELD_MESH_VERTEX_FLOATS;
  pushAxisAlignedBox(
    verts,
    minX - ALLIANCE_GLASS_THICKNESS_M,
    minY,
    ALLIANCE_LOWER_HEIGHT_M,
    minX,
    maxY,
    ALLIANCE_GLASS_TOP_M,
    glassTint,
  );
  pushAxisAlignedBox(
    verts,
    maxX,
    minY,
    ALLIANCE_LOWER_HEIGHT_M,
    maxX + ALLIANCE_GLASS_THICKNESS_M,
    maxY,
    ALLIANCE_GLASS_TOP_M,
    glassTint,
  );

  const triangles = new Float32Array(verts);
  const vertexCount = triangles.length / FIELD_MESH_VERTEX_FLOATS;
  return {
    triangles,
    vertexCount,
    opaqueVertexCount,
    triangleCount: vertexCount / 3,
    source: 'procedural',
    boundsMin: [minX - ALLIANCE_WALL_THICKNESS_M, minY - GUARDRAIL_THICKNESS_M, -CARPET_DECK_THICKNESS_M],
    boundsMax: [maxX + ALLIANCE_WALL_THICKNESS_M, maxY + GUARDRAIL_THICKNESS_M, STANCHION_POST_HEIGHT_M],
  };
}
