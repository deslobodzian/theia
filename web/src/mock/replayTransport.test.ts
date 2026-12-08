import {describe, expect, it} from 'vitest';
import type {FieldTagSpec} from '../types';
import {
  buildCanonicalFieldLayoutPayload,
  computeReplayLayoutHashes,
  parseUploadedLayout,
  ReplayVisionTransport,
} from './replayTransport';

describe('FieldLayout canonical payload & SHA-256 parity (#498.4)', () => {
  const tag1: FieldTagSpec = {
    id: 1,
    x_m: 1.0,
    y_m: 2.0,
    z_m: 0.5,
    yaw_rad: 0, // ignored for hash when 4D quaternion is present
    size_m: 0.1651,
    qw: 0.5,
    qx: -0.5,
    qy: 0.5,
    qz: 0.5,
  };

  const tag2: FieldTagSpec = {
    id: 2,
    x_m: 3.0,
    y_m: 4.0,
    z_m: 1.0,
    yaw_rad: Math.PI / 2, // derives (cos(pi/4), 0, 0, sin(pi/4))
    size_m: 0.2,
  };

  const expectedCanonical =
    'talos.vision.field_layout.v1\n' +
    '16.500000000,8.000000000,2\n' +
    '1:0.165100000:1.000000000,2.000000000,0.500000000:0.500000000,-0.500000000,0.500000000,0.500000000\n' +
    '2:0.200000000:3.000000000,4.000000000,1.000000000:0.707106781,0.000000000,0.000000000,0.707106781\n';

  const expectedSha256 =
    'd0db4cbf343f9ffc74c5823567c61b7b3abbc7e3b9c970f3544302ad1239cd25';

  it('produces exact canonical UTF-8 payload, 64-hex SHA-256, and 16-hex layout_hash for multi-tag 3D layout', () => {
    const canonical = buildCanonicalFieldLayoutPayload(16.5, 8.0, [tag1, tag2]);
    expect(canonical).toBe(expectedCanonical);

    const hashes = computeReplayLayoutHashes(16.5, 8.0, [tag1, tag2]);
    expect(hashes.layout_sha256).toBe(expectedSha256);
    expect(hashes.layout_sha256).toHaveLength(64);
    expect(hashes.layout_hash).toBe(expectedSha256.slice(0, 16));
    expect(hashes.layout_hash).toHaveLength(16);
  });

  it('treats sign-flipped quaternion -q and unnormalized scale as identical', () => {
    const flippedScaledTag1: FieldTagSpec = {
      ...tag1,
      qw: -1.0,
      qx: 1.0,
      qy: -1.0,
      qz: -1.0,
    };
    const explicitTag2Neg: FieldTagSpec = {
      ...tag2,
      qw: -Math.SQRT1_2,
      qx: 0,
      qy: 0,
      qz: -Math.SQRT1_2,
    };
    const canonical = buildCanonicalFieldLayoutPayload(16.5, 8.0, [
      flippedScaledTag1,
      explicitTag2Neg,
    ]);
    expect(canonical).toBe(expectedCanonical);
    expect(computeReplayLayoutHashes(16.5, 8.0, [flippedScaledTag1, explicitTag2Neg]).layout_sha256).toBe(
      expectedSha256,
    );
  });

  it('sorts unsorted tags lexicographically so input tag order does not change SHA-256', () => {
    const reordered = [tag2, tag1];
    expect(buildCanonicalFieldLayoutPayload(16.5, 8.0, reordered)).toBe(expectedCanonical);
    expect(computeReplayLayoutHashes(16.5, 8.0, reordered).layout_sha256).toBe(expectedSha256);
  });

  it('normalizes -0.0 and non-finite components to 0.000000000 with identical SHA-256', () => {
    const tagZeroPos: FieldTagSpec = {
      id: 7,
      x_m: 0,
      y_m: 0,
      z_m: 0,
      yaw_rad: 0,
      size_m: 0.1651,
      qw: 1,
      qx: 0,
      qy: 0,
      qz: 0,
    };
    const tagNegZero: FieldTagSpec = {
      id: 7,
      x_m: -0.0,
      y_m: Number.NaN,
      z_m: Number.POSITIVE_INFINITY,
      yaw_rad: -0.0,
      size_m: 0.1651,
      qw: 1.0,
      qx: -0.0,
      qy: -0.0,
      qz: -0.0,
    };

    const canonicalPos = buildCanonicalFieldLayoutPayload(10.0, 5.0, [tagZeroPos]);
    const canonicalNeg = buildCanonicalFieldLayoutPayload(10.0, 5.0, [tagNegZero]);
    expect(canonicalNeg).toBe(canonicalPos);
    expect(canonicalNeg).toContain('7:0.165100000:0.000000000,0.000000000,0.000000000:1.000000000,0.000000000,0.000000000,0.000000000\n');
    expect(computeReplayLayoutHashes(10.0, 5.0, [tagNegZero]).layout_sha256).toBe(
      computeReplayLayoutHashes(10.0, 5.0, [tagZeroPos]).layout_sha256,
    );

    // Zero-norm quaternion defaults to identity (1, 0, 0, 0)
    const zeroNormQuat: FieldTagSpec = {
      ...tagZeroPos,
      qw: 0,
      qx: 0,
      qy: 0,
      qz: 0,
    };
    expect(buildCanonicalFieldLayoutPayload(10.0, 5.0, [zeroNormQuat])).toBe(canonicalPos);
  });

  it('parseUploadedLayout preserves full 4D quaternions and reads WPILib "size" before "size_m" and 0.1651', () => {
    const parsed = parseUploadedLayout({
      name: 'Uploaded 3D Arena',
      'field-dimensions': {length: 16.5, width: 8.0},
      'field-tags': [
        {
          ID: 2,
          size: 0.2,
          pose: {
            translation: {x: 3.0, y: 4.0, z: 1.0},
            rotation: {
              quaternion: {
                W: Math.SQRT1_2,
                X: 0,
                Y: 0,
                Z: Math.SQRT1_2,
              },
            },
          },
        },
        {
          ID: 1,
          size_m: 0.1651, // fallback when "size" absent
          pose: {
            translation: {x: 1.0, y: 2.0, z: 0.5},
            rotation: {
              quaternion: {W: 0.5, X: -0.5, Y: 0.5, Z: 0.5},
            },
          },
        },
        {
          ID: 3, // fallback to 0.1651 when both "size" and "size_m" absent
          pose: {
            translation: {x: 2.0, y: 1.0, z: 0.8},
            rotation: {
              quaternion: {W: 1, X: 0, Y: 0, Z: 0},
            },
          },
        },
      ],
    });

    const t1 = parsed.tags.find((t) => t.id === 1)!;
    const t2 = parsed.tags.find((t) => t.id === 2)!;
    const t3 = parsed.tags.find((t) => t.id === 3)!;
    expect(t1.size_m).toBe(0.1651);
    expect(t1.qw).toBe(0.5);
    expect(t1.qx).toBe(-0.5);
    expect(t1.qy).toBe(0.5);
    expect(t1.qz).toBe(0.5);
    expect(t2.size_m).toBe(0.2);
    expect(t3.size_m).toBe(0.1651);

    // Without tag 3, uploaded JSON matches the exact expected SHA-256 above
    const twoTagParsed = parseUploadedLayout({
      'field-dimensions': {length: 16.5, width: 8.0},
      tags: [
        {
          ID: 2,
          size: 0.2,
          pose: {
            translation: {x: 3.0, y: 4.0, z: 1.0},
            rotation: {quaternion: {W: -Math.SQRT1_2, X: 0, Y: 0, Z: -Math.SQRT1_2}},
          },
        },
        {
          ID: 1,
          size: 0.1651,
          pose: {
            translation: {x: 1.0, y: 2.0, z: 0.5},
            rotation: {quaternion: {W: 0.5, X: -0.5, Y: 0.5, Z: 0.5}},
          },
        },
      ],
    });
    expect(twoTagParsed.layout_sha256).toBe(expectedSha256);
    expect(twoTagParsed.layout_hash).toBe(expectedSha256.slice(0, 16));
  });
});

describe('ReplayVisionTransport null extrinsics safety (#499.1)', () => {
  it('handles imported extrinsics: null without crashing, blocks partial mount updates, and clears on full 6-field update', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const key = initial.cameras[0].stable_key;

    const afterNullImport = await replay.importConfig({
      cameras: {
        [key]: {extrinsics: null},
      },
    });
    const camAfterNull = afterNullImport.cameras.find((c) => c.stable_key === key)!;
    expect(camAfterNull.extrinsics).toBeNull();
    expect(camAfterNull.extrinsics_valid).toBe(false);
    expect(camAfterNull.latest_result?.pose.valid).toBe(false);
    expect(
      afterNullImport.fusion.per_camera_poses.find((p) => p.stable_key === key)?.exclude_reason,
    ).toBe('invalid_extrinsics');

    // Partial mount patch while extrinsics is null must be rejected
    await expect(
      replay.updateCameraConfig(key, {extrinsics: {yaw_deg: 5}}),
    ).rejects.toThrow(/All six/);

    // Complete 6-field finite in-range mount patch restores valid extrinsics
    const repaired = await replay.updateCameraConfig(key, {
      extrinsics: {
        x_m: 0.25,
        y_m: 0.1,
        z_m: 0.45,
        roll_deg: 0,
        pitch_deg: -5,
        yaw_deg: 10,
      },
    });
    const camRepaired = repaired.cameras.find((c) => c.stable_key === key)!;
    expect(camRepaired.extrinsics_valid).toBe(true);
    expect(camRepaired.extrinsics).not.toBeNull();
    expect(camRepaired.extrinsics?.x_m).toBe(0.25);
  });
});
