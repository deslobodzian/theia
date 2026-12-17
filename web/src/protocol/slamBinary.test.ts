import {describe, expect, it} from 'vitest';
import {
  DEFAULT_SLAM_MAP_CONFIG,
  hasActiveSlamPipeline,
  normalizeSlamSummary,
  type AppSnapshot,
} from '../types';
import {
  decodeSlamGridCells,
  encodeSlamCloudBinary,
  encodeSlamGridCells,
  normalizeSlamGridPayload,
  parseSlamCloudBinary,
  SLM1_HEADER_BYTES,
  SLM1_MAGIC,
  SLM1_OFFSET_FRAME_MODE_ID,
  SLM1_OFFSET_MAGIC,
  SLM1_OFFSET_POINT_COUNT,
  SLM1_OFFSET_VOXEL_SIZE_M,
  SLM1_POINT_OFFSET_B,
  SLM1_POINT_OFFSET_CONFIDENCE,
  SLM1_POINT_OFFSET_G,
  SLM1_POINT_OFFSET_R,
  SLM1_POINT_OFFSET_X_M,
  SLM1_POINT_OFFSET_Y_M,
  SLM1_POINT_OFFSET_Z_M,
  SLM1_POINT_STRIDE_BYTES,
} from './slamBinary';

describe('SLM1 binary point cloud codec & occupancy grid decoder', () => {
  it('round-trips SLM1 binary header (32 B) and interleaved point records (16 B) zero-copy', () => {
    const version64 = 0x1_0000_002a; // Exercises both uint32 low and high words
    const buf = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: version64,
      voxel_size_m: 0.08,
      min_z_m: 0.05,
      max_z_m: 1.85,
      points: [
        {x_m: 1.5, y_m: -2.25, z_m: 0.75, r: 240, g: 120, b: 30, confidence: 210},
        {x_m: -4.0, y_m: 3.125, z_m: 1.4, r: 10, g: 200, b: 255, confidence: 255},
      ],
    });

    expect(buf.byteLength).toBe(SLM1_HEADER_BYTES + 2 * SLM1_POINT_STRIDE_BYTES);
    const headerView = new DataView(buf);
    expect(headerView.getUint32(SLM1_OFFSET_MAGIC, true)).toBe(SLM1_MAGIC);

    const parsed = parseSlamCloudBinary(buf);
    expect(parsed.frame_mode).toBe('field');
    expect(parsed.version).toBe(version64);
    expect(parsed.point_count).toBe(2);
    expect(parsed.voxel_size_m).toBeCloseTo(0.08, 5);
    expect(parsed.min_z_m).toBeCloseTo(0.05, 5);
    expect(parsed.max_z_m).toBeCloseTo(1.85, 5);
    // Zero-copy view points straight into the original ArrayBuffer
    expect(parsed.pointBytes.buffer).toBe(buf);
    expect(parsed.pointBytes.byteOffset).toBe(SLM1_HEADER_BYTES);
    expect(parsed.pointBytes.byteLength).toBe(2 * SLM1_POINT_STRIDE_BYTES);

    // Point 0
    expect(parsed.pointView.getFloat32(SLM1_POINT_OFFSET_X_M, true)).toBeCloseTo(1.5, 5);
    expect(parsed.pointView.getFloat32(SLM1_POINT_OFFSET_Y_M, true)).toBeCloseTo(-2.25, 5);
    expect(parsed.pointView.getFloat32(SLM1_POINT_OFFSET_Z_M, true)).toBeCloseTo(0.75, 5);
    expect(parsed.pointView.getUint8(SLM1_POINT_OFFSET_R)).toBe(240);
    expect(parsed.pointView.getUint8(SLM1_POINT_OFFSET_G)).toBe(120);
    expect(parsed.pointView.getUint8(SLM1_POINT_OFFSET_B)).toBe(30);
    expect(parsed.pointView.getUint8(SLM1_POINT_OFFSET_CONFIDENCE)).toBe(210);

    // Point 1
    const p1 = SLM1_POINT_STRIDE_BYTES;
    expect(parsed.pointView.getFloat32(p1 + SLM1_POINT_OFFSET_X_M, true)).toBeCloseTo(-4.0, 5);
    expect(parsed.pointView.getFloat32(p1 + SLM1_POINT_OFFSET_Y_M, true)).toBeCloseTo(3.125, 5);
    expect(parsed.pointView.getFloat32(p1 + SLM1_POINT_OFFSET_Z_M, true)).toBeCloseTo(1.4, 5);
    expect(parsed.pointView.getUint8(p1 + SLM1_POINT_OFFSET_B)).toBe(255);
    expect(parsed.pointView.getUint8(p1 + SLM1_POINT_OFFSET_CONFIDENCE)).toBe(255);
  });

  it('parses local_camera and inactive frame modes cleanly', () => {
    for (const mode of ['inactive', 'field', 'local_camera'] as const) {
      const buf = encodeSlamCloudBinary({
        frame_mode: mode,
        version: 7,
        voxel_size_m: 0.1,
        min_z_m: 0,
        max_z_m: 2,
        points: [],
      });
      const parsed = parseSlamCloudBinary(buf);
      expect(parsed.frame_mode).toBe(mode);
      expect(parsed.point_count).toBe(0);
    }
  });

  it('fails closed on invalid SLM1 magic, truncated buffer, unknown frame_mode_id, or non-finite header', () => {
    expect(() => parseSlamCloudBinary(new ArrayBuffer(12))).toThrow(/truncated/i);

    const badMagic = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 1,
      voxel_size_m: 0.08,
      min_z_m: 0,
      max_z_m: 2,
      points: [],
    });
    new DataView(badMagic).setUint32(SLM1_OFFSET_MAGIC, 0xdeadbeef, true);
    expect(() => parseSlamCloudBinary(badMagic)).toThrow(/magic/i);

    const badMode = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 1,
      voxel_size_m: 0.08,
      min_z_m: 0,
      max_z_m: 2,
      points: [],
    });
    new DataView(badMode).setUint32(SLM1_OFFSET_FRAME_MODE_ID, 99, true);
    expect(() => parseSlamCloudBinary(badMode)).toThrow(/frame_mode_id/i);

    const badVoxel = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 1,
      voxel_size_m: 0.08,
      min_z_m: 0,
      max_z_m: 2,
      points: [],
    });
    new DataView(badVoxel).setFloat32(SLM1_OFFSET_VOXEL_SIZE_M, Number.NaN, true);
    expect(() => parseSlamCloudBinary(badVoxel)).toThrow(/non-finite/i);

    const truncatedPoints = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 1,
      voxel_size_m: 0.08,
      min_z_m: 0,
      max_z_m: 2,
      points: [{x_m: 1, y_m: 2, z_m: 0.5, r: 1, g: 2, b: 3, confidence: 200}],
    });
    new DataView(truncatedPoints).setUint32(SLM1_OFFSET_POINT_COUNT, 4, true);
    expect(() => parseSlamCloudBinary(truncatedPoints)).toThrow(/truncated/i);
  });

  it('round-trips base64 occupancy grid cells and rejects malformed payloads fail-closed', () => {
    const rawCells = new Uint8Array([0, 1, 45, 90, 128, 165, 220, 255, 0, 30, 200, 255]);
    const b64 = encodeSlamGridCells(rawCells);
    const decoded = decodeSlamGridCells(b64, rawCells.length);
    expect(Array.from(decoded)).toEqual(Array.from(rawCells));

    expect(() => decodeSlamGridCells(b64, rawCells.length + 1)).toThrow(/mismatch/i);
    expect(() => decodeSlamGridCells('!!!not-base64!!!', 4)).toThrow(/base64/i);

    const normalized = normalizeSlamGridPayload({
      version: 14,
      active: true,
      frame_mode: 'field',
      scale_method: 'apriltag',
      scale_confidence: 0.91,
      scale_factor: 1.02,
      scale_shift: 0.01,
      origin_x_m: -8.27,
      origin_y_m: -4.03,
      resolution_m: 0.1,
      width: 4,
      height: 3,
      occupied_cells: 4,
      voxel_count: 120,
      integrated_frames: 15,
      trail: [
        [0, 0, 0],
        [0.5, 0.2, 0.1],
        ['bad', 0, 0],
      ],
      cells_b64: b64,
    });
    expect(normalized).not.toBeNull();
    expect(normalized!.width).toBe(4);
    expect(normalized!.height).toBe(3);
    expect(normalized!.trail).toEqual([
      [0, 0, 0],
      [0.5, 0.2, 0.1],
    ]);
    expect(Array.from(normalized!.cells)).toEqual(Array.from(rawCells));

    // Malformed geometry / length mismatch rejected as null
    expect(
      normalizeSlamGridPayload({width: 4, height: 3, resolution_m: 0, origin_x_m: 0, origin_y_m: 0, cells_b64: b64}),
    ).toBeNull();
    expect(
      normalizeSlamGridPayload({width: 5, height: 3, resolution_m: 0.1, origin_x_m: 0, origin_y_m: 0, cells_b64: b64}),
    ).toBeNull();
  });

  it('determines hasActiveSlamPipeline strictly from slam.has_depth_pipeline or enabled non-offline ml_depth stages', () => {
    const baseCam = {
      enabled: true,
      persisted_offline: false,
      pipeline_stages: [{id: 'apriltag', kind: 'apriltag', enabled: true, config: {}}],
    } as unknown as AppSnapshot['cameras'][number];

    expect(hasActiveSlamPipeline(null)).toBe(false);
    expect(hasActiveSlamPipeline({cameras: [baseCam]})).toBe(false);

    const depthCam = {
      enabled: true,
      persisted_offline: false,
      pipeline_stages: [{id: 'ml_depth', kind: 'ml_depth', enabled: true, config: {}}],
    } as unknown as AppSnapshot['cameras'][number];
    expect(hasActiveSlamPipeline({cameras: [depthCam]})).toBe(true);

    // Offline or disabled camera with ml_depth does NOT enable SLAM
    const offlineDepthCam = {...depthCam, persisted_offline: true};
    const disabledDepthCam = {...depthCam, enabled: false};
    expect(hasActiveSlamPipeline({cameras: [offlineDepthCam, disabledDepthCam]})).toBe(false);

    // Authoritative server slam.has_depth_pipeline wins
    const summaryOff = normalizeSlamSummary({
      active: false,
      has_depth_pipeline: false,
      enabled_depth_cameras: [],
      frame_mode: 'inactive',
      scale_method: 'uncalibrated_relative',
      config: DEFAULT_SLAM_MAP_CONFIG,
    });
    expect(hasActiveSlamPipeline({slam: summaryOff, cameras: [depthCam]})).toBe(false);

    const summaryOn = normalizeSlamSummary({
      active: true,
      has_depth_pipeline: true,
      enabled_depth_cameras: ['cam-front'],
      frame_mode: 'field',
      scale_method: 'apriltag',
      scale_confidence: 0.9,
      config: DEFAULT_SLAM_MAP_CONFIG,
    });
    expect(hasActiveSlamPipeline({slam: summaryOn, cameras: [baseCam]})).toBe(true);
  });
});
