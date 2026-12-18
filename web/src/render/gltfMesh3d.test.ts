import {describe, expect, it} from 'vitest';
import {buildSyntheticFieldGlb} from '../mock/replaySlam';
import type {FieldSpec} from '../types';
import {
  FIELD_MESH_VERTEX_FLOATS,
  GLB_CHUNK_HEADER_BYTES,
  GLB_CHUNK_TYPE_BIN,
  GLB_CHUNK_TYPE_JSON,
  GLB_HEADER_BYTES,
  GLB_MAGIC,
  GLB_VERSION_2,
  parseGlbFieldMesh,
} from './gltfMesh3d';

const UTF8_ENCODER = new TextEncoder();

function pad4(bytes: Uint8Array, padByte: number): Uint8Array {
  const rem = bytes.byteLength % 4;
  if (rem === 0) return bytes;
  const out = new Uint8Array(bytes.byteLength + (4 - rem));
  out.set(bytes, 0);
  out.fill(padByte, bytes.byteLength);
  return out;
}

/** Builds a spec-compliant glTF 2.0 `.glb` binary for hermetic unit tests. */
export function buildTestGlb(
  gltf: Record<string, unknown>,
  binData: Uint8Array,
): ArrayBuffer {
  const jsonChunk = pad4(UTF8_ENCODER.encode(JSON.stringify(gltf)), 0x20);
  const binChunk = pad4(binData, 0x00);
  const totalLength =
    GLB_HEADER_BYTES +
    GLB_CHUNK_HEADER_BYTES +
    jsonChunk.byteLength +
    GLB_CHUNK_HEADER_BYTES +
    binChunk.byteLength;

  const out = new ArrayBuffer(totalLength);
  const bytes = new Uint8Array(out);
  const view = new DataView(out);

  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, GLB_VERSION_2, true);
  view.setUint32(8, totalLength, true);

  let off = GLB_HEADER_BYTES;
  view.setUint32(off, jsonChunk.byteLength, true);
  view.setUint32(off + 4, GLB_CHUNK_TYPE_JSON, true);
  bytes.set(jsonChunk, off + GLB_CHUNK_HEADER_BYTES);
  off += GLB_CHUNK_HEADER_BYTES + jsonChunk.byteLength;

  view.setUint32(off, binChunk.byteLength, true);
  view.setUint32(off + 4, GLB_CHUNK_TYPE_BIN, true);
  bytes.set(binChunk, off + GLB_CHUNK_HEADER_BYTES);

  return out;
}

function makeField(origin: 'field_center' | 'blue_wall' = 'field_center'): FieldSpec {
  return {
    name: '2026 FRC Rebuilt Welded',
    length_m: 16.541,
    width_m: 8.069,
    origin_convention: origin,
    tags: [],
  };
}

describe('gltfMesh3d zero-dependency glTF 2.0 .glb parser', () => {
  it('parses an indexed .glb mesh, applies node transforms, converts glTF Y-up to WPILib NWU Z-up, computes normals, and aligns to field origin', () => {
    // Triangle in glTF Y-up:
    //   v0 = (0, 0, 0), v1 = (2, 0, 0), v2 = (0, 1, 4)
    // With node translation [1, 0.5, 2] -> glTF world:
    //   w0 = (1, 0.5, 2), w1 = (3, 0.5, 2), w2 = (1, 1.5, 6)
    // glTF Y-up -> WPILib NWU (gz, gx, gy):
    //   p0 = (2, 1, 0.5), p1 = (2, 3, 0.5), p2 = (6, 1, 1.5)
    // Bounds before XY center shift: X in [2, 6] (center 4), Y in [1, 3] (center 2), Z in [0.5, 1.5]
    const posFloats = new Float32Array([0, 0, 0, 2, 0, 0, 0, 1, 4]);
    const idxU16 = new Uint16Array([0, 1, 2]);
    const bin = new Uint8Array(posFloats.byteLength + 8);
    bin.set(new Uint8Array(posFloats.buffer), 0);
    bin.set(new Uint8Array(idxU16.buffer), posFloats.byteLength);

    const glb = buildTestGlb(
      {
        asset: {version: '2.0'},
        scene: 0,
        scenes: [{nodes: [0]}],
        nodes: [{children: [1], translation: [1, 0.5, 2]}, {mesh: 0}],
        materials: [
          {pbrMetallicRoughness: {baseColorFactor: [0.8, 0.2, 0.1, 0.9]}},
        ],
        meshes: [
          {
            primitives: [
              {attributes: {POSITION: 0}, indices: 1, material: 0, mode: 4},
            ],
          },
        ],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: posFloats.byteLength},
          {buffer: 0, byteOffset: posFloats.byteLength, byteLength: idxU16.byteLength},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR'},
        ],
      },
      bin,
    );

    // 1. field_center alignment centers XY on (0, 0) while keeping Z in [0.5, 1.5]
    const centered = parseGlbFieldMesh(glb, makeField('field_center'));
    expect(centered).not.toBeNull();
    expect(centered!.source).toBe('glb');
    expect(centered!.triangleCount).toBe(1);
    expect(centered!.vertexCount).toBe(3);
    expect(centered!.boundsMin[0]).toBeCloseTo(-2.0, 5);
    expect(centered!.boundsMax[0]).toBeCloseTo(2.0, 5);
    expect(centered!.boundsMin[1]).toBeCloseTo(-1.0, 5);
    expect(centered!.boundsMax[1]).toBeCloseTo(1.0, 5);
    expect(centered!.boundsMin[2]).toBeCloseTo(0.5, 5);
    expect(centered!.boundsMax[2]).toBeCloseTo(1.5, 5);

    // Auto-computed face normal is unit length and material RGBA propagated
    const t = centered!.triangles;
    const nLen = Math.hypot(t[3], t[4], t[5]);
    expect(nLen).toBeCloseTo(1.0, 5);
    expect(t[6]).toBeCloseTo(0.8, 5);
    expect(t[7]).toBeCloseTo(0.2, 5);
    expect(t[8]).toBeCloseTo(0.1, 5);
    expect(t[9]).toBeCloseTo(0.9, 5);

    // 2. blue_wall alignment centers XY on (length/2, width/2)
    const blueField = makeField('blue_wall');
    const blueMesh = parseGlbFieldMesh(glb, blueField);
    expect(blueMesh).not.toBeNull();
    expect((blueMesh!.boundsMin[0] + blueMesh!.boundsMax[0]) * 0.5).toBeCloseTo(
      blueField.length_m * 0.5,
      4,
    );
    expect((blueMesh!.boundsMin[1] + blueMesh!.boundsMax[1]) * 0.5).toBeCloseTo(
      blueField.width_m * 0.5,
      4,
    );

    // 3. preserveZUp keeps native Z without rotating Y->Z
    const zUp = parseGlbFieldMesh(glb, makeField('field_center'), {preserveZUp: true});
    expect(zUp).not.toBeNull();
    expect(zUp!.boundsMin[2]).toBeCloseTo(2.0, 5);
    expect(zUp!.boundsMax[2]).toBeCloseTo(6.0, 5);
  });

  it('supports explicit NORMAL accessors, U8/U32 indices, and node matrix transforms', () => {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const norm = new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]);
    const idx = new Uint8Array([0, 1, 2]);
    const bin = new Uint8Array(pos.byteLength + norm.byteLength + 4);
    bin.set(new Uint8Array(pos.buffer), 0);
    bin.set(new Uint8Array(norm.buffer), pos.byteLength);
    bin.set(idx, pos.byteLength + norm.byteLength);

    const scale2Mat = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1];
    const glb = buildTestGlb(
      {
        asset: {version: '2.0'},
        nodes: [{mesh: 0, matrix: scale2Mat}],
        meshes: [
          {primitives: [{attributes: {POSITION: 0, NORMAL: 1}, indices: 2}]},
        ],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: pos.byteLength},
          {buffer: 0, byteOffset: pos.byteLength, byteLength: norm.byteLength},
          {buffer: 0, byteOffset: pos.byteLength + norm.byteLength, byteLength: 3},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 1, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 2, componentType: 5121, count: 3, type: 'SCALAR'},
        ],
      },
      bin,
    );

    const mesh = parseGlbFieldMesh(glb, makeField('field_center'));
    expect(mesh).not.toBeNull();
    // glTF normal (0, 1, 0) maps to WPILib +Z up (0, 0, 1)
    expect(mesh!.triangles[3]).toBeCloseTo(0, 5);
    expect(mesh!.triangles[4]).toBeCloseTo(0, 5);
    expect(mesh!.triangles[5]).toBeCloseTo(1, 5);
    expect(mesh!.boundsMax[0] - mesh!.boundsMin[0]).toBeCloseTo(2.0, 5);
  });

  it('rotates standard glTF FRC CAD exports (long axis along glTF +X) by -90 deg around Z to align with WPILib NWU +X and honors asset.extras.upAxis', () => {
    // 16.54 m long along glTF +X, 8.07 m wide along glTF +Z, wall normal along glTF +X (1, 0, 0).
    // After initial (gx, gy, gz) -> (gz, gx, gy): extentX = 8.07, extentY = 16.54, normal = (0, 1, 0).
    // Aspect-ratio guard rotates -90 deg around Z ((x, y) -> (y, -x)):
    //   extentX = 16.54, extentY = 8.07, normal = (1, 0, 0)!
    const pos = new Float32Array([
      -8.27, 0.0, -4.035,
      8.27, 0.0, -4.035,
      8.27, 1.2, 4.035,
    ]);
    const norm = new Float32Array([
      1, 0, 0,
      1, 0, 0,
      1, 0, 0,
    ]);
    const bin = new Uint8Array(pos.byteLength + norm.byteLength);
    bin.set(new Uint8Array(pos.buffer), 0);
    bin.set(new Uint8Array(norm.buffer), pos.byteLength);

    const glb = buildTestGlb(
      {
        asset: {version: '2.0'},
        meshes: [{primitives: [{attributes: {POSITION: 0, NORMAL: 1}}]}],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: pos.byteLength},
          {buffer: 0, byteOffset: pos.byteLength, byteLength: norm.byteLength},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 1, componentType: 5126, count: 3, type: 'VEC3'},
        ],
      },
      bin,
    );

    const aligned = parseGlbFieldMesh(glb, makeField('field_center'));
    expect(aligned).not.toBeNull();
    expect(aligned!.boundsMax[0] - aligned!.boundsMin[0]).toBeCloseTo(16.54, 4);
    expect(aligned!.boundsMax[1] - aligned!.boundsMin[1]).toBeCloseTo(8.07, 4);
    expect(aligned!.boundsMin[2]).toBeCloseTo(0.0, 4);
    expect(aligned!.boundsMax[2]).toBeCloseTo(1.2, 4);
    // Normal rotated cleanly alongside positions: glTF +X -> NWU +Y -> (-90 deg Z) -> NWU +X
    expect(aligned!.triangles[3]).toBeCloseTo(1.0, 5);
    expect(aligned!.triangles[4]).toBeCloseTo(0.0, 5);
    expect(aligned!.triangles[5]).toBeCloseTo(0.0, 5);

    // asset.extras.upAxis ('Z' | 'z' | '+Z') preserves native Z-up coordinates without Y-up rotation
    for (const upAxis of ['Z', 'z', '+Z']) {
      const zUpPos = new Float32Array([0, 0, 0, 2, 0, 0, 0, 1, 3.5]);
      const zUpGlb = buildTestGlb(
        {
          asset: {version: '2.0', extras: {upAxis}},
          meshes: [{primitives: [{attributes: {POSITION: 0}}]}],
          bufferViews: [{buffer: 0, byteOffset: 0, byteLength: zUpPos.byteLength}],
          accessors: [{bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'}],
        },
        new Uint8Array(zUpPos.buffer),
      );
      const parsed = parseGlbFieldMesh(zUpGlb, makeField('field_center'));
      expect(parsed, `upAxis="${upAxis}" should parse`).not.toBeNull();
      expect(parsed!.boundsMin[2]).toBeCloseTo(0.0, 5);
      expect(parsed!.boundsMax[2]).toBeCloseTo(3.5, 5);
    }
  });

  it('fails closed (returns null) on bad magic, unsupported version, truncation, corrupt JSON, OOB accessors, or NaN vertices', () => {
    const field = makeField('field_center');
    expect(parseGlbFieldMesh(new ArrayBuffer(8), field)).toBeNull();

    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const validGlb = buildTestGlb(
      {
        asset: {version: '2.0'},
        meshes: [{primitives: [{attributes: {POSITION: 0}}]}],
        bufferViews: [{buffer: 0, byteOffset: 0, byteLength: pos.byteLength}],
        accessors: [{bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'}],
      },
      new Uint8Array(pos.buffer),
    );
    expect(parseGlbFieldMesh(validGlb, field)).not.toBeNull();

    // Bad magic
    const badMagic = validGlb.slice(0);
    new DataView(badMagic).setUint32(0, 0x12345678, true);
    expect(parseGlbFieldMesh(badMagic, field)).toBeNull();

    // Wrong glTF version (1 instead of 2)
    const badVersion = validGlb.slice(0);
    new DataView(badVersion).setUint32(4, 1, true);
    expect(parseGlbFieldMesh(badVersion, field)).toBeNull();

    // Truncated buffer
    expect(parseGlbFieldMesh(validGlb.slice(0, validGlb.byteLength - 4), field)).toBeNull();

    // OOB index
    const badIdxBin = new Uint8Array(pos.byteLength + 4);
    badIdxBin.set(new Uint8Array(pos.buffer), 0);
    badIdxBin.set(new Uint8Array([0, 1, 99]), pos.byteLength);
    const oobGlb = buildTestGlb(
      {
        asset: {version: '2.0'},
        meshes: [{primitives: [{attributes: {POSITION: 0}, indices: 1}]}],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: pos.byteLength},
          {buffer: 0, byteOffset: pos.byteLength, byteLength: 3},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 1, componentType: 5121, count: 3, type: 'SCALAR'},
        ],
      },
      badIdxBin,
    );
    expect(parseGlbFieldMesh(oobGlb, field)).toBeNull();

    // NaN vertex coordinate
    const nanPos = new Float32Array([0, Number.NaN, 0, 1, 0, 0, 0, 1, 0]);
    const nanGlb = buildTestGlb(
      {
        asset: {version: '2.0'},
        meshes: [{primitives: [{attributes: {POSITION: 0}}]}],
        bufferViews: [{buffer: 0, byteOffset: 0, byteLength: nanPos.byteLength}],
        accessors: [{bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'}],
      },
      new Uint8Array(nanPos.buffer),
    );
    expect(parseGlbFieldMesh(nanGlb, field)).toBeNull();
  });

  it('round-trips synthetic Replay FRC field .glb through parseGlbFieldMesh for both field_center and blue_wall origins', () => {
    for (const origin of ['field_center', 'blue_wall'] as const) {
      const field = makeField(origin);
      const glb = buildSyntheticFieldGlb(field);
      const mesh = parseGlbFieldMesh(glb, field);
      expect(mesh).not.toBeNull();
      expect(mesh!.source).toBe('glb');
      expect(mesh!.triangleCount).toBeGreaterThan(50);
      expect(mesh!.vertexCount).toBe(mesh!.triangleCount * 3);
      expect(mesh!.triangles.length).toBe(mesh!.vertexCount * FIELD_MESH_VERTEX_FLOATS);

      for (let i = 0; i < mesh!.vertexCount; i += 1) {
        const off = i * FIELD_MESH_VERTEX_FLOATS;
        expect(Number.isFinite(mesh!.triangles[off])).toBe(true);
        expect(Number.isFinite(mesh!.triangles[off + 1])).toBe(true);
        expect(Number.isFinite(mesh!.triangles[off + 2])).toBe(true);
        const nLen = Math.hypot(
          mesh!.triangles[off + 3],
          mesh!.triangles[off + 4],
          mesh!.triangles[off + 5],
        );
        expect(nLen).toBeCloseTo(1.0, 4);
      }

      const cx = (mesh!.boundsMin[0] + mesh!.boundsMax[0]) * 0.5;
      const cy = (mesh!.boundsMin[1] + mesh!.boundsMax[1]) * 0.5;
      if (origin === 'field_center') {
        expect(cx).toBeCloseTo(0, 3);
        expect(cy).toBeCloseTo(0, 3);
      } else {
        expect(cx).toBeCloseTo(field.length_m * 0.5, 3);
        expect(cy).toBeCloseTo(field.width_m * 0.5, 3);
      }
      expect(mesh!.boundsMax[2]).toBeGreaterThan(1.9);
      expect(mesh!.opaqueVertexCount).toBeGreaterThan(0);
      expect(mesh!.opaqueVertexCount!).toBeLessThan(mesh!.vertexCount);
    }
  });

  it('auto-detects native Z-up full-field CAD exports without asset.extras and preserves (0, 0) center despite asymmetric sideline props', () => {
    // Mirrors Onshape PTC 2026 REBUILT layout in native WPILib Z-up meters without asset.extras:
    // - Carpet spans X in [-11.28, +11.28], Y in [-4.57, +4.57], Z = 0
    // - Red Hub marker triangle centered at X = -4.25, Y = 0, Z = [0, 3.08]
    // - Asymmetric Scoring Table outside +Y guardrail at Y in [+5.49, +6.25], skewing raw AABB Y center to +0.84 m
    const pos = new Float32Array([
      // Carpet (2 tris)
      -11.28, -4.57, 0.0,
      11.28, -4.57, 0.0,
      11.28, 4.57, 0.0,
      -11.28, -4.57, 0.0,
      11.28, 4.57, 0.0,
      -11.28, 4.57, 0.0,
      // Red Hub vertical face at X = -4.25, Y in [-0.5, +0.5], Z in [0, 3.08]
      -4.25, -0.5, 0.0,
      -4.25, 0.5, 0.0,
      -4.25, 0.0, 3.08,
      // Asymmetric +Y Scoring Table at Y in [+5.49, +6.25], Z = 0.90
      -3.0, 5.49, 0.9,
      3.0, 5.49, 0.9,
      0.0, 6.25, 0.9,
    ]);
    const glb = buildTestGlb(
      {
        asset: {version: '2.0', generator: 'ONSHAPE BY PTC INC'},
        scene: 0,
        scenes: [{nodes: [0]}],
        nodes: [{mesh: 0}],
        meshes: [{primitives: [{attributes: {POSITION: 0}, mode: 4}]}],
        bufferViews: [{buffer: 0, byteOffset: 0, byteLength: pos.byteLength}],
        accessors: [{bufferView: 0, componentType: 5126, count: 12, type: 'VEC3'}],
      },
      new Uint8Array(pos.buffer),
    );

    const fieldCenter = parseGlbFieldMesh(glb, makeField('field_center'));
    expect(fieldCenter).not.toBeNull();
    // Auto Z-up kept Z in [0, 3.08] (not rotated sideways)
    expect(fieldCenter!.boundsMin[2]).toBeCloseTo(0.0, 4);
    expect(fieldCenter!.boundsMax[2]).toBeCloseTo(3.08, 4);
    // Exact (0, 0) center preserved — zero -0.84 m Scoring Table drift
    expect(fieldCenter!.boundsMin[0]).toBeCloseTo(-11.28, 4);
    expect(fieldCenter!.boundsMax[0]).toBeCloseTo(11.28, 4);
    expect(fieldCenter!.boundsMin[1]).toBeCloseTo(-4.57, 4);
    expect(fieldCenter!.boundsMax[1]).toBeCloseTo(6.25, 4);

    // Hub peak vertex remains at (-4.25, 0.0, 3.08)
    let foundHubPeak = false;
    for (let v = 0; v < fieldCenter!.vertexCount; v += 1) {
      const b = v * FIELD_MESH_VERTEX_FLOATS;
      if (Math.abs(fieldCenter!.triangles[b + 2] - 3.08) < 1e-3) {
        expect(fieldCenter!.triangles[b]).toBeCloseTo(-4.25, 4);
        expect(fieldCenter!.triangles[b + 1]).toBeCloseTo(0.0, 4);
        foundHubPeak = true;
      }
    }
    expect(foundHubPeak).toBe(true);

    // blue_wall shifts exact CAD (0, 0, 0) by (+length_m/2, +width_m/2, 0)
    const blueSpec = makeField('blue_wall');
    const blueWall = parseGlbFieldMesh(glb, blueSpec);
    expect(blueWall).not.toBeNull();
    expect(blueWall!.boundsMin[0] - fieldCenter!.boundsMin[0]).toBeCloseTo(
      blueSpec.length_m * 0.5,
      4,
    );
    expect(blueWall!.boundsMin[1] - fieldCenter!.boundsMin[1]).toBeCloseTo(
      blueSpec.width_m * 0.5,
      4,
    );
    expect(blueWall!.boundsMin[2]).toBeCloseTo(0.0, 4);
  });

  it('uses surface-area-preserving decimation under tight budgets, sorts opaque before translucent glass, and culls invisible BLEND primitives', () => {
    // 4 large opaque structural tris (area = 2.0 m^2 each)
    const bigOpaquePos = new Float32Array([
      0, 0, 0, 2, 0, 0, 0, 2, 0,
      0, 0, 0, 2, 0, 0, 0, 2, 0,
      0, 0, 1, 2, 0, 1, 0, 2, 1,
      0, 0, 2, 2, 0, 2, 0, 2, 2,
    ]);
    // 2 large translucent polycarbonate window tris (area = 1.5 m^2 each, alpha = 0.15)
    const bigGlassPos = new Float32Array([
      -3, 0, 0, -1, 0, 0, -3, 0, 1.5,
      3, 0, 0, 5, 0, 0, 3, 0, 1.5,
    ]);
    // 1 invisible alphaMode BLEND tri (alpha = 0.0 -> must be culled completely)
    const invisiblePos = new Float32Array([0, 0, 0, 5, 0, 0, 0, 5, 0]);
    // 20 tiny bolt/fastener tris (area = 0.00005 m^2 each) instanced 10x -> 200 tiny tris
    const tinyCount = 20;
    const tinyPos = new Float32Array(tinyCount * 9);
    for (let i = 0; i < tinyCount; i += 1) {
      const o = i * 9;
      tinyPos[o] = i * 0.02;
      tinyPos[o + 1] = 0;
      tinyPos[o + 2] = 0;
      tinyPos[o + 3] = i * 0.02 + 0.01;
      tinyPos[o + 4] = 0;
      tinyPos[o + 5] = 0;
      tinyPos[o + 6] = i * 0.02;
      tinyPos[o + 7] = 0.01;
      tinyPos[o + 8] = 0;
    }

    const totalBytes =
      bigOpaquePos.byteLength +
      bigGlassPos.byteLength +
      invisiblePos.byteLength +
      tinyPos.byteLength;
    const bin = new Uint8Array(totalBytes);
    let off = 0;
    const offOpaque = off;
    bin.set(new Uint8Array(bigOpaquePos.buffer), off);
    off += bigOpaquePos.byteLength;
    const offGlass = off;
    bin.set(new Uint8Array(bigGlassPos.buffer), off);
    off += bigGlassPos.byteLength;
    const offInvis = off;
    bin.set(new Uint8Array(invisiblePos.buffer), off);
    off += invisiblePos.byteLength;
    const offTiny = off;
    bin.set(new Uint8Array(tinyPos.buffer), off);

    const nodes: Array<Record<string, unknown>> = [{mesh: 0}];
    for (let k = 0; k < 10; k += 1) {
      nodes.push({mesh: 1, translation: [k * 0.1, 0, 0]});
    }

    const glb = buildTestGlb(
      {
        asset: {version: '2.0', extras: {z_up: true}},
        scene: 0,
        scenes: [{nodes: nodes.map((_, idx) => idx)}],
        nodes,
        materials: [
          {pbrMetallicRoughness: {baseColorFactor: [0.9, 0.2, 0.2, 1.0]}},
          {alphaMode: 'BLEND', pbrMetallicRoughness: {baseColorFactor: [0.7, 0.85, 1.0, 0.15]}},
          {alphaMode: 'BLEND', pbrMetallicRoughness: {baseColorFactor: [1.0, 1.0, 1.0, 0.0]}},
          {pbrMetallicRoughness: {}}, // Spec default white [1, 1, 1, 1] when baseColorFactor omitted
        ],
        meshes: [
          {
            primitives: [
              // Put translucent glass BEFORE opaque in source glTF to verify opaque-first sorting
              {attributes: {POSITION: 1}, material: 1, mode: 4},
              {attributes: {POSITION: 2}, material: 2, mode: 4},
              {attributes: {POSITION: 0}, material: 0, mode: 4},
            ],
          },
          {
            primitives: [{attributes: {POSITION: 3}, material: 3, mode: 4}],
          },
        ],
        bufferViews: [
          {buffer: 0, byteOffset: offOpaque, byteLength: bigOpaquePos.byteLength},
          {buffer: 0, byteOffset: offGlass, byteLength: bigGlassPos.byteLength},
          {buffer: 0, byteOffset: offInvis, byteLength: invisiblePos.byteLength},
          {buffer: 0, byteOffset: offTiny, byteLength: tinyPos.byteLength},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 12, type: 'VEC3'},
          {bufferView: 1, componentType: 5126, count: 6, type: 'VEC3'},
          {bufferView: 2, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 3, componentType: 5126, count: tinyCount * 3, type: 'VEC3'},
        ],
      },
      bin,
    );

    const parsed = parseGlbFieldMesh(glb, makeField('field_center'), {maxTriangles: 12});
    expect(parsed).not.toBeNull();
    expect(parsed!.triangleCount).toBe(12);
    expect(parsed!.opaqueVertexCount).toBe(10 * 3); // 4 big opaque + 6 sampled tiny opaque white

    // Verify ALL 10 leading opaque tris precede ALL 2 trailing glass tris, zero invisible tris,
    // and spec-default white [1,1,1,1] applied to material 3
    let redOpaqueCount = 0;
    let whiteFastenerCount = 0;
    let glassCount = 0;
    for (let t = 0; t < parsed!.triangleCount; t += 1) {
      const b = t * FIELD_MESH_VERTEX_FLOATS * 3;
      const r = parsed!.triangles[b + 6];
      const g = parsed!.triangles[b + 7];
      const bl = parsed!.triangles[b + 8];
      const a = parsed!.triangles[b + 9];
      expect(a).toBeGreaterThan(0.05);
      if (t < 10) {
        expect(a).toBeCloseTo(1.0, 5);
        if (r > 0.85 && g < 0.3) redOpaqueCount += 1;
        if (r > 0.99 && g > 0.99 && bl > 0.99) whiteFastenerCount += 1;
      } else {
        expect(a).toBeCloseTo(0.15, 5);
        glassCount += 1;
      }
    }
    expect(redOpaqueCount).toBe(4);
    expect(glassCount).toBe(2);
    expect(whiteFastenerCount).toBe(6);
  });

  it('applies cofactor normal transforms and flips winding on mirrored negative-determinant CAD instances', () => {
    // Triangle in Z-up XY plane with explicit +Z normal; mirrored across X (scale [-1, 1, 1], det = -1)
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const norm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const bin = new Uint8Array(pos.byteLength + norm.byteLength);
    bin.set(new Uint8Array(pos.buffer), 0);
    bin.set(new Uint8Array(norm.buffer), pos.byteLength);

    const glb = buildTestGlb(
      {
        asset: {version: '2.0', extras: {z_up: true}},
        scene: 0,
        scenes: [{nodes: [0]}],
        nodes: [{mesh: 0, scale: [-1, 1, 1]}],
        meshes: [{primitives: [{attributes: {POSITION: 0, NORMAL: 1}, mode: 4}]}],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: pos.byteLength},
          {buffer: 0, byteOffset: pos.byteLength, byteLength: norm.byteLength},
        ],
        accessors: [
          {bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'},
          {bufferView: 1, componentType: 5126, count: 3, type: 'VEC3'},
        ],
      },
      bin,
    );

    const mesh = parseGlbFieldMesh(glb, makeField('field_center'));
    expect(mesh).not.toBeNull();
    const t = mesh!.triangles;
    // Winding flipped so geometric cross product (p1-p0)x(p2-p0) still points +Z!
    const e1x = t[10] - t[0];
    const e1y = t[11] - t[1];
    const e2x = t[20] - t[0];
    const e2y = t[21] - t[1];
    const crossZ = e1x * e2y - e1y * e2x;
    expect(crossZ).toBeGreaterThan(0.5);
    // Cofactor normal remains unit +Z
    expect(t[3]).toBeCloseTo(0, 5);
    expect(t[4]).toBeCloseTo(0, 5);
    expect(t[5]).toBeCloseTo(1, 5);
  });
});
