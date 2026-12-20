import {describe, expect, it} from 'vitest';
import type {FieldTagSpec} from '../types';
import {
  buildCanonicalFieldLayoutPayload,
  computeReplayLayoutHashes,
  FIELD_2026_REBUILT,
  FIELD_2026_REBUILT_ANDYMARK,
  FIELD_DEMO_ARENA,
  formatCanonicalDouble,
  parseUploadedLayout,
  ReplayVisionTransport,
} from './replayTransport';

async function readLocalText(relativePath: string): Promise<string> {
  const fsSpecifier = 'node:fs';
  const fsMod = (await import(/* @vite-ignore */ fsSpecifier)) as {
    readFileSync(path: URL, encoding: 'utf8'): string;
  };
  return fsMod.readFileSync(new URL(relativePath, import.meta.url), 'utf8');
}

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

describe('FieldLayout C++ %.9f banker rounding & 2026 welded JSON parity', () => {
  it('formats exact half-way IEEE-754 binary64 midpoints with round-half-to-even matching C++ snprintf("%.9f")', () => {
    // k / 1024 has exact decimal expansion ending in ...5 at the 10th fractional digit:
    // 1/1024 = 0.0009765625 -> %.9f = 0.000976562 (even), whereas JS toFixed(9) = 0.000976563.
    const midpointTagPos: FieldTagSpec = {
      id: 1,
      x_m: 1 / 1024,
      y_m: 3 / 1024,
      z_m: 5 / 1024,
      yaw_rad: 0,
      size_m: 0.1651,
      qw: 1,
      qx: 0,
      qy: 0,
      qz: 0,
    };
    const midpointTagNeg: FieldTagSpec = {
      id: 2,
      x_m: -1 / 1024,
      y_m: -3 / 1024,
      z_m: -5 / 1024,
      yaw_rad: 0,
      size_m: 0.1651,
      qw: 1,
      qx: 0,
      qy: 0,
      qz: 0,
    };
    const expectedPayload =
      'talos.vision.field_layout.v1\n' +
      '1.000976562,1.002929688,2\n' +
      '1:0.165100000:0.000976562,0.002929688,0.004882812:1.000000000,0.000000000,0.000000000,0.000000000\n' +
      '2:0.165100000:-0.000976562,-0.002929688,-0.004882812:1.000000000,0.000000000,0.000000000,0.000000000\n';
    const expectedHash =
      'f24f28180ae2d660d7b94f8abf44fa762eb3aec09d3d92782fffaba1ae9aac97';

    const payload = buildCanonicalFieldLayoutPayload(1025 / 1024, 1027 / 1024, [
      midpointTagPos,
      midpointTagNeg,
    ]);
    expect(payload).toBe(expectedPayload);

    const hashes = computeReplayLayoutHashes(1025 / 1024, 1027 / 1024, [
      midpointTagPos,
      midpointTagNeg,
    ]);
    expect(hashes.layout_sha256).toBe(expectedHash);
    expect(hashes.layout_hash).toBe(expectedHash.slice(0, 16));

    // Direct formatCanonicalDouble edge-case checks matching libc snprintf("%.9f")
    expect(formatCanonicalDouble(0)).toBe('0.000000000');
    expect(formatCanonicalDouble(-0)).toBe('0.000000000');
    expect(formatCanonicalDouble(Number.NaN)).toBe('0.000000000');
    expect(formatCanonicalDouble(Number.POSITIVE_INFINITY)).toBe('0.000000000');
    expect(formatCanonicalDouble(Number.MIN_VALUE)).toBe('0.000000000');
    expect(formatCanonicalDouble(-1e-12)).toBe('-0.000000000');
    expect(formatCanonicalDouble(1e12)).toBe('1000000000000.000000000');
    expect(formatCanonicalDouble(7 / 1024)).toBe('0.006835938');
  });

  it('matches core/data/2026-rebuilt-welded.json and 2026-rebuilt-andymark.json coordinates, origin_convention, field_image, and C++ layout_sha256 exactly', async () => {
    const cases = [
      {
        relPath: '../../../core/data/2026-rebuilt-welded.json',
        builtIn: FIELD_2026_REBUILT,
        expectedSha256:
          '4c4c06762ae2bf86d5c0cd476f19bd0ee736b00d666c774a89b3f29dde4814bb',
      },
      {
        relPath: '../../../core/data/2026-rebuilt-andymark.json',
        builtIn: FIELD_2026_REBUILT_ANDYMARK,
        expectedSha256:
          '8e2f4e9809b668ac58515ebf2c1252f6b311e6b8fcd12300358201554570de19',
      },
    ] as const;

    for (const tc of cases) {
      const rawJson = JSON.parse(await readLocalText(tc.relPath)) as unknown;
      const diskLayout = parseUploadedLayout(rawJson);

      expect(tc.builtIn.length_m).toBe(diskLayout.length_m);
      expect(tc.builtIn.width_m).toBe(diskLayout.width_m);
      expect(tc.builtIn.origin_convention).toBe('field_center');
      expect(diskLayout.origin_convention).toBe('field_center');
      expect(tc.builtIn.field_image).toEqual({
        path: '2026-rebuilt.png',
        top_px: 121,
        left_px: 254,
        bottom_px: 1917,
        right_px: 3951,
      });
      expect(diskLayout.field_image).toEqual(tc.builtIn.field_image);
      expect(tc.builtIn.tags).toHaveLength(diskLayout.tags.length);

      for (const diskTag of diskLayout.tags) {
        const builtInTag = tc.builtIn.tags.find((t) => t.id === diskTag.id);
        expect(builtInTag, `missing built-in tag ${diskTag.id}`).toBeDefined();
        expect(builtInTag!.x_m).toBe(diskTag.x_m);
        expect(builtInTag!.y_m).toBe(diskTag.y_m);
        expect(builtInTag!.z_m).toBe(diskTag.z_m);
        expect(builtInTag!.size_m).toBe(diskTag.size_m);
        expect(builtInTag!.yaw_rad).toBeCloseTo(diskTag.yaw_rad, 12);
      }

      expect(diskLayout.layout_sha256).toBe(tc.expectedSha256);
      expect(tc.builtIn.layout_sha256).toBe(tc.expectedSha256);
      expect(tc.builtIn.layout_hash).toBe(tc.expectedSha256.slice(0, 16));
    }

    // Demo Arena explicitly retains legacy blue_wall origin and no bundled graphic
    expect(FIELD_DEMO_ARENA.origin_convention).toBe('blue_wall');
    expect(FIELD_DEMO_ARENA.field_image).toBeNull();

    // Replay transport supports switching to AndyMark preset and simulates valid multi-tag Red-zone fusion
    const replay = new ReplayVisionTransport();
    const weldedSnap = await replay.rescanCameras();
    expect(weldedSnap.field.name).toBe('2026 FRC Rebuilt Welded');
    expect(weldedSnap.fusion.valid).toBe(true);
    expect(weldedSnap.fusion.pose_2d.x_m).toBeLessThan(0);
    expect(weldedSnap.fusion.contributing_cameras.length).toBeGreaterThanOrEqual(2);

    const andySnap = await replay.setFieldLayout({preset: '2026-rebuilt-andymark'});
    expect(andySnap.field.name).toBe('2026 FRC Rebuilt AndyMark');
    expect(andySnap.field.layout_sha256).toBe(FIELD_2026_REBUILT_ANDYMARK.layout_sha256);
    expect(andySnap.fusion.valid).toBe(true);
    expect(andySnap.fusion.pose_2d.x_m).toBeLessThan(0);

    // Fail closed with HTTP 400 on unknown origin or malformed field-image crop (C++ parity)
    const minimalTag = {
      ID: 1,
      pose: {
        translation: {x: 0, y: 0, z: 1},
        rotation: {quaternion: {W: 1, X: 0, Y: 0, Z: 0}},
      },
    };
    await expect(
      replay.setFieldLayout({
        json: {
          origin: 'invalid_origin',
          'field-dimensions': {length: 16.5, width: 8.0},
          'field-tags': [minimalTag],
        },
      }),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});
    await expect(
      replay.setFieldLayout({
        json: {
          'field-image': {path: 'bad.png', top: 500, left: 100, bottom: 200, right: 300},
          'field-dimensions': {length: 16.5, width: 8.0},
          'field-tags': [minimalTag],
        },
      }),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});
  });
});

describe('ReplayVisionTransport calibration import Poor & bounds validation parity', () => {
  const validOpenCv = {
    image_width: 1280,
    image_height: 720,
    camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]},
    dist_coeffs: {rows: 1, cols: 5, data: [0.01, -0.02, 0, 0, 0]},
    distortion_model: 'brown_conrady',
  };

  const validPhotonVision = {
    resolution: {width: 1280, height: 720},
    cameraIntrinsics: {rows: 3, cols: 3, type: 6, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]},
    distCoeffs: {rows: 1, cols: 5, type: 6, data: [0.01, -0.02, 0, 0, 0]},
    lensModel: 'LENSMODEL_OPENCV',
  };

  it('rejects Poor calibrations (>= 0.80 px) and negative/non-finite RMS in both OpenCV and PhotonVision formats without mutating state', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const camKey = initial.cameras[0].stable_key;
    const originalFx = initial.cameras[0].calibrations['1280x720'].fx;

    for (const badRms of [0.8, 0.81, 1.45, -0.1, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(
        replay.importCalibrationJson(camKey, 'opencv', {
          ...validOpenCv,
          reproj_error_px: badRms,
        }),
      ).rejects.toMatchObject({name: 'TransportError', status: 400});

      await expect(
        replay.importCalibrationJson(camKey, 'photonvision', {
          ...validPhotonVision,
          calRMSE: badRms,
        }),
      ).rejects.toMatchObject({name: 'TransportError', status: 400});
    }

    const after = await replay.refreshState();
    expect(after.cameras[0].calibrations['1280x720'].fx).toBe(originalFx);
  });

  it('rejects out-of-bounds dimensions, implausible intrinsics, malformed matrices, bad dist_coeffs, and unknown distortion models', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const invalidPayloads: Array<{fmt: 'opencv' | 'photonvision'; data: Record<string, unknown>}> = [
      // Dimensions exceeding kMaxImageDimensionPx (16384)
      {fmt: 'opencv', data: {...validOpenCv, image_width: 16385}},
      {fmt: 'photonvision', data: {...validPhotonVision, resolution: {width: 1280, height: 20000}}},
      // Non-positive or implausible focal length (must be in [0.15, 10.0] * dim)
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [0, 0, 640, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [-800, 0, 640, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [100, 0, 640, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [20000, 0, 640, 0, 814, 360, 0, 0, 1]}},
      },
      // Principal point outside [-0.25, 1.25] * dim
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [812, 0, -400, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 1200, 0, 0, 1]}},
      },
      // Invalid camera_matrix shape / skew / bottom row
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 2, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [812, 0.2, 640, 0, 814, 360, 0, 0, 1]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 2]}},
      },
      // Missing or invalid dist_coeffs / distCoeffs
      {
        fmt: 'opencv',
        data: {image_width: 1280, image_height: 720, camera_matrix: validOpenCv.camera_matrix},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, dist_coeffs: {rows: 1, cols: 3, data: [0.1, 0.2, 0.3]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, distortion_model: 'kannala_brandt', dist_coeffs: {rows: 1, cols: 5, data: [0, 0, 0, 0, 0]}},
      },
      {
        fmt: 'opencv',
        data: {...validOpenCv, distortion_model: 'pinhole', dist_coeffs: {rows: 1, cols: 5, data: [0.05, 0, 0, 0, 0]}},
      },
      // Unknown distortion model / lensModel (fail closed)
      {fmt: 'opencv', data: {...validOpenCv, distortion_model: 'unknown_lens'}},
      {fmt: 'photonvision', data: {...validPhotonVision, lensModel: 'LENSMODEL_UNSUPPORTED'}},
    ];

    for (const tc of invalidPayloads) {
      await expect(
        replay.importCalibrationJson(camKey, tc.fmt, tc.data),
      ).rejects.toMatchObject({name: 'TransportError', status: 400});
    }
  });

  it('returns quality_warning when importing Unknown-RMS calibration and round-trips fisheye export/import', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const unknownRes = await replay.importCalibrationJson(camKey, 'opencv', validOpenCv);
    expect(unknownRes.ok).toBe(true);
    expect(unknownRes.calibration_record.reproj_error_px).toBe(-1);
    expect(unknownRes.calibration_record.quality_label).toBe('Unknown');
    expect(unknownRes.quality_warning).toMatch(/unknown RMS/i);

    const fisheyeImport = await replay.importCalibrationJson(camKey, 'opencv', {
      image_width: 1280,
      image_height: 720,
      camera_matrix: {rows: 3, cols: 3, data: [640, 0, 640, 0, 640, 360, 0, 0, 1]},
      dist_coeffs: {rows: 1, cols: 4, data: [0.01, -0.005, 0, 0]},
      distortion_model: 'kannala_brandt',
      reproj_error_px: 0.28,
    });
    expect(fisheyeImport.calibration_record.distortion_model).toBe('kannala_brandt');
    expect(fisheyeImport.calibration_record.quality_label).toBe('Good');

    const exportedPv = await replay.exportCalibrationJson(camKey, 'photonvision', 1280, 720);
    const reimported = await replay.importCalibrationJson(camKey, 'auto', exportedPv);
    expect(reimported.calibration_record.distortion_model).toBe('kannala_brandt');
    expect(reimported.calibration_record.quality_label).toBe('Good');
  });
});

describe('ReplayVisionTransport Match Lock enforcement parity (HTTP 423)', () => {
  it('rejects every mutating action with TransportError(423, locked=true) while allowing read-only and identify', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const camKey = initial.cameras[0].stable_key;
    const cam2Key = initial.cameras[1].stable_key;

    await replay.setMatchLock(true);

    const lockedExpectation = {name: 'TransportError', status: 423, locked: true};
    await expect(replay.captureSnapshot(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.calibrateCancel(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.saveConfig()).rejects.toMatchObject(lockedExpectation);
    await expect(replay.rescanCameras()).rejects.toMatchObject(lockedExpectation);
    await expect(replay.deleteCamera(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.clearOfflineCameras()).rejects.toMatchObject(lockedExpectation);
    await expect(replay.updateCameraConfig(camKey, {name: 'blocked'})).rejects.toMatchObject(lockedExpectation);
    await expect(
      replay.copyCameraSettings(camKey, {
        source_key: cam2Key,
        copy_detector: true,
        copy_stream: false,
        copy_controls: false,
        copy_calibration: false,
        confirm_calibration_warning: false,
      }),
    ).rejects.toMatchObject(lockedExpectation);
    await expect(replay.calibrateStart(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.calibrateCapture(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.calibrateSolve(camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.deleteCalibrationSample(camKey, 1)).rejects.toMatchObject(lockedExpectation);
    await expect(
      replay.importCalibrationJson(camKey, 'opencv', {
        image_width: 1280,
        image_height: 720,
        camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]},
        dist_coeffs: {rows: 1, cols: 5, data: [0, 0, 0, 0, 0]},
      }),
    ).rejects.toMatchObject(lockedExpectation);
    await expect(replay.importConfig({})).rejects.toMatchObject(lockedExpectation);
    await expect(replay.updateNt4({team_number: 1234})).rejects.toMatchObject(lockedExpectation);
    await expect(replay.updateFusion({disagreement_threshold_m: 0.4})).rejects.toMatchObject(lockedExpectation);
    await expect(replay.setFieldLayout({preset: 'demo-arena'})).rejects.toMatchObject(lockedExpectation);
    await expect(replay.triggerFaultScenario('half_fps', camKey)).rejects.toMatchObject(lockedExpectation);
    await expect(replay.deleteRecording('replay-sample-001')).rejects.toMatchObject(lockedExpectation);

    // Read-only actions & camera identify remain allowed under Match Lock (matching vision_server.cc).
    await expect(replay.refreshState()).resolves.toMatchObject({match_lock: true});
    await expect(replay.exportConfig()).resolves.toMatchObject({match_lock: true});
    await expect(replay.exportCalibrationJson(camKey, 'opencv')).resolves.toMatchObject({
      image_width: 1280,
    });
    await expect(replay.listRecordings()).resolves.toHaveLength(1);
    await expect(replay.identifyCamera(camKey)).resolves.toMatchObject({match_lock: true});

    // Unlocking restores mutating actions
    await replay.setMatchLock(false);
    await expect(replay.captureSnapshot(camKey)).resolves.toMatchObject({saved: true});
    await expect(replay.calibrateCancel(camKey)).resolves.toMatchObject({match_lock: false});
    await expect(replay.saveConfig()).resolves.toMatchObject({unsaved_changes: false});
  });
});

describe('ReplayVisionTransport advanced DetectorSettings clamping & round-trip', () => {
  it('clamps detector bounds matching core/detector.hpp, rejects non-finite numbers, and round-trips export/import', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const updated = await replay.updateCameraConfig(camKey, {
      detector: {
        gpu_pipeline_mode: 'dense',
        gpu_roi_mode: 'temporal',
        min_tag_px: 28,
        quad_sigma: 1.5,
        cpu_threads: 6,
        allow_contiguous_3bit: false,
      },
    });
    const det = updated.cameras[0].detector;
    expect(det.gpu_pipeline_mode).toBe('dense');
    expect(det.gpu_roi_mode).toBe('temporal');
    expect(det.min_tag_px).toBe(28);
    expect(det.quad_sigma).toBe(1.5);
    expect(det.cpu_threads).toBe(6);
    expect(det.allow_contiguous_3bit).toBe(false);

    // Out-of-bounds finite values clamp to backend limits
    const clampedHigh = await replay.updateCameraConfig(camKey, {
      detector: {
        min_tag_px: 999,
        quad_sigma: 12.0,
        cpu_threads: 64,
        quad_decimate: 25,
        min_decision_margin: 500,
        max_hamming: 9,
      },
    });
    expect(clampedHigh.cameras[0].detector.min_tag_px).toBe(200);
    expect(clampedHigh.cameras[0].detector.quad_sigma).toBe(5);
    expect(clampedHigh.cameras[0].detector.cpu_threads).toBe(16);
    expect(clampedHigh.cameras[0].detector.quad_decimate).toBe(8);
    expect(clampedHigh.cameras[0].detector.min_decision_margin).toBe(200);
    expect(clampedHigh.cameras[0].detector.max_hamming).toBe(3);

    const clampedLow = await replay.updateCameraConfig(camKey, {
      detector: {
        min_tag_px: 1,
        quad_sigma: -2.0,
        cpu_threads: 0,
        quad_decimate: 0.2,
        min_decision_margin: -5,
        max_hamming: -1,
      },
    });
    expect(clampedLow.cameras[0].detector.min_tag_px).toBe(6);
    expect(clampedLow.cameras[0].detector.quad_sigma).toBe(0);
    expect(clampedLow.cameras[0].detector.cpu_threads).toBe(1);
    expect(clampedLow.cameras[0].detector.quad_decimate).toBe(1);
    expect(clampedLow.cameras[0].detector.min_decision_margin).toBe(0);
    expect(clampedLow.cameras[0].detector.max_hamming).toBe(0);

    // Non-finite detector values fail closed
    await expect(
      replay.updateCameraConfig(camKey, {detector: {quad_sigma: Number.NaN}}),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});

    // Export and import into a fresh transport
    await replay.updateCameraConfig(camKey, {
      detector: {
        gpu_pipeline_mode: 'dense',
        gpu_roi_mode: 'disabled',
        min_tag_px: 32,
        quad_sigma: 0.8,
        cpu_threads: 8,
        allow_contiguous_3bit: false,
      },
    });
    const exported = await replay.exportConfig();
    const replay2 = new ReplayVisionTransport();
    const imported = await replay2.importConfig(exported);
    const det2 = imported.cameras[0].detector;
    expect(det2.gpu_pipeline_mode).toBe('dense');
    expect(det2.gpu_roi_mode).toBe('disabled');
    expect(det2.min_tag_px).toBe(32);
    expect(det2.quad_sigma).toBe(0.8);
    expect(det2.cpu_threads).toBe(8);
    expect(det2.allow_contiguous_3bit).toBe(false);
  });
});

describe('ReplayVisionTransport checkerboard calibration parity', () => {
  it('runs start -> live preview corners -> capture -> solve -> apply intrinsics for checkerboard', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const camKey = initial.cameras[0].stable_key;

    const started = await replay.calibrateStart(camKey, {
      board_type: 'checkerboard',
      cols: 9,
      rows: 6,
      square_size_m: 0.024,
      distortion_model: 'kannala_brandt',
    });
    const sess = started.cameras[0].calibration_session;
    expect(sess.active).toBe(true);
    expect(sess.board_spec?.board_type).toBe('checkerboard');
    expect(sess.board_spec?.cols).toBe(9);
    expect(sess.board_spec?.rows).toBe(6);
    expect(sess.board_spec?.square_size_m).toBe(0.024);
    expect(sess.distortion_model).toBe('kannala_brandt');
    expect(sess.live_board_detected).toBe(true);
    expect(sess.live_matched_tags).toBe(0);
    expect(sess.live_matched_corners).toBe(54);
    expect(sess.live_preview_corners).toHaveLength(54);
    for (const [u, v] of sess.live_preview_corners!) {
      expect(Number.isFinite(u)).toBe(true);
      expect(Number.isFinite(v)).toBe(true);
      expect(u).toBeGreaterThan(0);
      expect(u).toBeLessThan(1280);
      expect(v).toBeGreaterThan(0);
      expect(v).toBeLessThan(720);
    }

    // Verify simulation tick refreshes synthetic checkerboard preview corners cleanly
    const ticked = await replay.rescanCameras();
    expect(ticked.cameras[0].calibration_session.live_board_detected).toBe(true);
    expect(ticked.cameras[0].calibration_session.live_preview_corners).toHaveLength(54);

    let snap = ticked;
    for (let i = 0; i < 12; i++) {
      snap = await replay.calibrateCapture(camKey);
    }
    expect(snap.cameras[0].calibration_session.samples_captured).toBe(12);
    expect(snap.cameras[0].calibration_session.ready_to_solve).toBe(true);

    const solved = await replay.calibrateSolve(camKey);
    const solvedCam = solved.cameras[0];
    expect(solvedCam.calibration_session.active).toBe(false);
    expect(solvedCam.calibration_session.applied_to_config).toBe(true);
    expect(solvedCam.calibration_session.last_quality_label).toBe('Good');
    expect(solvedCam.calibration_session.live_preview_corners).toEqual([]);
    expect(solvedCam.calibrated_for_resolution).toBe(true);
    expect(solvedCam.calibrations['1280x720'].distortion_model).toBe('kannala_brandt');
    expect(solvedCam.calibrations['1280x720'].quality_label).toBe('Good');
  });

  it('rejects invalid board_type and out-of-range checkerboard dimensions with HTTP 400', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const badRequests = [
      {board_type: 'unknown_board' as unknown as 'checkerboard'},
      {board_type: 'checkerboard' as const, cols: 2, rows: 6, square_size_m: 0.024},
      {board_type: 'checkerboard' as const, cols: 21, rows: 6, square_size_m: 0.024},
      {board_type: 'checkerboard' as const, cols: 9, rows: 2, square_size_m: 0.024},
      {board_type: 'checkerboard' as const, cols: 9, rows: 6, square_size_m: 0.001},
      {board_type: 'checkerboard' as const, cols: 9, rows: 6, square_size_m: 1.5},
      {board_type: 'checkerboard' as const, cols: 9, rows: 6, square_size_m: Number.NaN},
    ];

    for (const req of badRequests) {
      await expect(replay.calibrateStart(camKey, req)).rejects.toMatchObject({
        name: 'TransportError',
        status: 400,
      });
    }
  });

  it('runs start -> partial-occlusion live preview -> capture -> solve -> apply for ChArUco', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const started = await replay.calibrateStart(camKey, {
      board_type: 'charuco',
      cols: 9,
      rows: 6,
      square_size_m: 0.025,
      marker_size_m: 0.01875,
      aruco_dictionary: '5x5_100',
      legacy_pattern: true,
      distortion_model: 'kannala_brandt',
    });
    const sess = started.cameras[0].calibration_session;
    expect(sess.active).toBe(true);
    expect(sess.board_spec?.board_type).toBe('charuco');
    expect(sess.board_spec?.cols).toBe(9);
    expect(sess.board_spec?.rows).toBe(6);
    expect(sess.board_spec?.square_size_m).toBe(0.025);
    expect(sess.board_spec?.marker_size_m).toBe(0.01875);
    expect(sess.board_spec?.aruco_dictionary).toBe('5x5_100');
    expect(sess.board_spec?.legacy_pattern).toBe(true);
    expect(sess.live_board_detected).toBe(true);
    expect(sess.live_matched_tags).toBeGreaterThan(0);
    // Partial-occlusion synthetic preview omits a 2-corner edge wedge on 8x5=40 inner corners -> 38 corners
    expect(sess.live_preview_corners).toHaveLength(38);
    expect(sess.live_preview_corner_ids).toHaveLength(38);
    expect(sess.live_matched_corners).toBe(38);
    expect(new Set(sess.live_preview_corner_ids).size).toBe(38);

    const ticked = await replay.rescanCameras();
    expect(ticked.cameras[0].calibration_session.live_preview_corner_ids).toHaveLength(38);

    for (let i = 0; i < 12; i++) {
      await replay.calibrateCapture(camKey);
    }
    const solved = await replay.calibrateSolve(camKey);
    const solvedCam = solved.cameras[0];
    expect(solvedCam.calibration_session.active).toBe(false);
    expect(solvedCam.calibration_session.applied_to_config).toBe(true);
    expect(solvedCam.calibration_session.last_quality_label).toBe('Good');
    expect(solvedCam.calibration_session.live_preview_corners).toEqual([]);
    expect(solvedCam.calibration_session.live_preview_corner_ids).toEqual([]);
    expect(solvedCam.calibrations['1280x720'].distortion_model).toBe('kannala_brandt');
  });

  it('runs start -> staggered preview -> capture -> solve -> apply for Asymmetric Circles Grid', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const started = await replay.calibrateStart(camKey, {
      board_type: 'asymmetric_circles',
      cols: 4,
      rows: 11,
      spacing_m: 0.018,
      circle_diameter_m: 0.011,
      distortion_model: 'brown_conrady',
    });
    const sess = started.cameras[0].calibration_session;
    expect(sess.active).toBe(true);
    expect(sess.board_spec?.board_type).toBe('asymmetric_circles');
    expect(sess.board_spec?.cols).toBe(4);
    expect(sess.board_spec?.rows).toBe(11);
    expect(sess.board_spec?.spacing_m).toBe(0.018);
    expect(sess.board_spec?.circle_diameter_m).toBe(0.011);
    expect(sess.live_board_detected).toBe(true);
    expect(sess.live_matched_tags).toBe(0);
    expect(sess.live_matched_corners).toBe(44);
    expect(sess.live_preview_corners).toHaveLength(44);
    expect(sess.live_preview_corner_ids).toEqual([]);

    const ticked = await replay.rescanCameras();
    expect(ticked.cameras[0].calibration_session.live_preview_corners).toHaveLength(44);

    for (let i = 0; i < 12; i++) {
      await replay.calibrateCapture(camKey);
    }
    const solved = await replay.calibrateSolve(camKey);
    expect(solved.cameras[0].calibration_session.applied_to_config).toBe(true);
    expect(solved.cameras[0].calibration_session.last_quality_label).toBe('Good');
    expect(solved.cameras[0].calibration_session.live_preview_corners).toEqual([]);
  });

  it('fails closed with HTTP 400 on invalid ChArUco and Asymmetric Circles start parameters', async () => {
    const replay = new ReplayVisionTransport();
    const camKey = (await replay.refreshState()).cameras[0].stable_key;

    const badRequests = [
      // ChArUco: marker >= 0.95*square, unknown dict, marker capacity overflow, non-boolean legacy
      {
        board_type: 'charuco' as const,
        cols: 9,
        rows: 6,
        square_size_m: 0.025,
        marker_size_m: 0.0245,
      },
      {
        board_type: 'charuco' as const,
        cols: 9,
        rows: 6,
        aruco_dictionary: '7x7_1000' as unknown as '5x5_100',
      },
      {
        board_type: 'charuco' as const,
        cols: 12,
        rows: 10,
        aruco_dictionary: '4x4_50' as const,
      },
      {
        board_type: 'charuco' as const,
        cols: 9,
        rows: 6,
        legacy_pattern: 'yes' as unknown as boolean,
      },
      // Asymmetric circles: cols > 15, rows < 3, spacing out of range, diameter outside [0.25, 0.85]*spacing
      {board_type: 'asymmetric_circles' as const, cols: 16, rows: 11, spacing_m: 0.018},
      {board_type: 'asymmetric_circles' as const, cols: 4, rows: 2, spacing_m: 0.018},
      {board_type: 'asymmetric_circles' as const, cols: 4, rows: 11, spacing_m: 0.002},
      {
        board_type: 'asymmetric_circles' as const,
        cols: 4,
        rows: 11,
        spacing_m: 0.018,
        circle_diameter_m: 0.017,
      },
      {
        board_type: 'asymmetric_circles' as const,
        cols: 4,
        rows: 11,
        spacing_m: 0.018,
        circle_diameter_m: 0.002,
      },
    ];

    for (const req of badRequests) {
      await expect(replay.calibrateStart(camKey, req)).rejects.toMatchObject({
        name: 'TransportError',
        status: 400,
      });
    }
  });
});

describe('ReplayVisionTransport sim_robot_pose_topic & sim_pose_active parity', () => {
  it('exposes sim_pose_active: false, validates and round-trips sim_robot_pose_topic across update/export/import, and enforces Match Lock', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    expect(initial.nt4.sim_robot_pose_topic).toBe('');
    expect(initial.nt4.sim_pose_active).toBe(false);

    const updated = await replay.updateNt4({
      sim_robot_pose_topic: '/SmartDashboard/RobotPose',
    });
    expect(updated.nt4.sim_robot_pose_topic).toBe('/SmartDashboard/RobotPose');
    expect(updated.nt4.sim_pose_active).toBe(false);

    // Rejects whitespace-only, leading/trailing-whitespace, or control-char topics
    for (const badTopic of ['   ', ' /vision/sim/robot_pose', '/vision/sim/robot_pose ', '/vision/sim\npose']) {
      await expect(
        replay.updateNt4({sim_robot_pose_topic: badTopic}),
      ).rejects.toMatchObject({name: 'TransportError', status: 400});
    }

    // Export & import into a fresh replay transport preserves sim_robot_pose_topic
    const exported = await replay.exportConfig();
    expect((exported.nt4 as Record<string, unknown>).sim_robot_pose_topic).toBe(
      '/SmartDashboard/RobotPose',
    );
    const replay2 = new ReplayVisionTransport();
    const imported = await replay2.importConfig(exported);
    expect(imported.nt4.sim_robot_pose_topic).toBe('/SmartDashboard/RobotPose');
    expect(imported.nt4.sim_pose_active).toBe(false);

    // Clearing topic back to '' (default <prefix>/sim/robot_pose) succeeds
    const cleared = await replay2.updateNt4({sim_robot_pose_topic: ''});
    expect(cleared.nt4.sim_robot_pose_topic).toBe('');

    // Match Lock rejects sim_robot_pose_topic mutations with HTTP 423
    await replay2.setMatchLock(true);
    await expect(
      replay2.updateNt4({sim_robot_pose_topic: '/Robot/Locked'}),
    ).rejects.toMatchObject({name: 'TransportError', status: 423, locked: true});
  });

  it('maintains stem-only recording IDs, live-parity fusion clamps [0.02..5.0 m, 0.5..90 deg], and unsaved_changes=false on importCalibrationJson', async () => {
    const replay = new ReplayVisionTransport();
    const initialSnap = await replay.refreshState();
    const camKey = initialSnap.cameras[0].stable_key;

    // Initial + captured recording IDs are stem-only (no file extension, matching core/recording.cc)
    const initialList = await replay.listRecordings();
    expect(initialList[0].id).toBe('replay-sample-001');
    expect(initialList[0].id).not.toMatch(/\.(?:png|bmp|json)$/i);

    await replay.captureSnapshot(camKey);
    const afterCapture = await replay.listRecordings();
    expect(afterCapture[0].id).not.toMatch(/\.(?:png|bmp|json)$/i);

    // Fusion disagreement clamps match server/vision_server.cc [0.02, 5.0] m and [0.5, 90.0] deg
    const lowClamped = await replay.updateFusion({
      disagreement_threshold_m: 0.001,
      disagreement_threshold_deg: 0.1,
    });
    expect(lowClamped.fusion.disagreement_threshold_m).toBe(0.02);
    expect(lowClamped.fusion.disagreement_threshold_deg).toBe(0.5);

    const highClamped = await replay.updateFusion({
      disagreement_threshold_m: 25.0,
      disagreement_threshold_deg: 180.0,
    });
    expect(highClamped.fusion.disagreement_threshold_m).toBe(5.0);
    expect(highClamped.fusion.disagreement_threshold_deg).toBe(90.0);

    await expect(
      replay.updateFusion({disagreement_threshold_m: Number.NaN}),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});

    // updateFusion marked unsaved_changes = true; importCalibrationJson persists immediately (unsaved_changes = false)
    expect(highClamped.unsaved_changes).toBe(true);
    await replay.importCalibrationJson(camKey, 'opencv', {
      image_width: 1280,
      image_height: 720,
      camera_matrix: {rows: 3, cols: 3, data: [812, 0, 640, 0, 814, 360, 0, 0, 1]},
      dist_coeffs: {rows: 1, cols: 5, data: [0, 0, 0, 0, 0]},
      reproj_error_px: 0.24,
    });
    const afterCalImport = await replay.refreshState();
    expect(afterCalImport.unsaved_changes).toBe(false);
  });

  it('auto-clears default loopback server_host on team-only updateNt4 patches while honoring explicit overrides', async () => {
    const replay = new ReplayVisionTransport();

    // Start from default loopback host + team 0
    const loopbackSnap = await replay.updateNt4({team_number: 0, server_host: '127.0.0.1'});
    expect(loopbackSnap.nt4.server_host).toBe('127.0.0.1');
    expect(loopbackSnap.nt4.resolved_address).toBe('127.0.0.1:5810');

    // Team-only patch with nonzero team auto-clears default 127.0.0.1 -> resolves 10.56.87.2:5810
    const teamOnly = await replay.updateNt4({team_number: 5687});
    expect(teamOnly.nt4.server_host).toBe('');
    expect(teamOnly.nt4.resolved_address).toBe('10.56.87.2:5810');

    // Also auto-clears localhost on team-only patch
    await replay.updateNt4({team_number: 0, server_host: 'localhost'});
    const fromLocalhost = await replay.updateNt4({team_number: 254});
    expect(fromLocalhost.nt4.server_host).toBe('');
    expect(fromLocalhost.nt4.resolved_address).toBe('10.2.54.2:5810');

    // Explicit server_host in the same patch IS honored (even 127.0.0.1)
    const explicitLoopback = await replay.updateNt4({
      team_number: 5687,
      server_host: '127.0.0.1',
    });
    expect(explicitLoopback.nt4.server_host).toBe('127.0.0.1');
    expect(explicitLoopback.nt4.resolved_address).toBe('127.0.0.1:5810');

    // Non-loopback custom host is preserved across team-only patches
    await replay.updateNt4({team_number: 0, server_host: '10.56.87.9'});
    const customPreserved = await replay.updateNt4({team_number: 1234});
    expect(customPreserved.nt4.server_host).toBe('10.56.87.9');
    expect(customPreserved.nt4.resolved_address).toBe('10.56.87.9:5810');
  });

  it('removes only persisted_offline cameras on clearOfflineCameras while preserving live cameras and Match Lock parity', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const initialCount = initial.cameras.length;
    expect(initialCount).toBeGreaterThanOrEqual(2);

    // No offline cameras initially -> clean no-op keeping all live cameras
    const noopSnap = await replay.clearOfflineCameras();
    expect(noopSnap.cameras).toHaveLength(initialCount);

    // Mark the second camera as persisted_offline (simulating a saved offline port entry)
    const internalCams = (replay as unknown as {cams: Array<{state: {persisted_offline?: boolean; stable_key: string}}>}).cams;
    const liveKey = internalCams[0].state.stable_key;
    const offlineKey = internalCams[1].state.stable_key;
    internalCams[1].state.persisted_offline = true;

    // Blocked under Match Lock (423)
    await replay.setMatchLock(true);
    await expect(replay.clearOfflineCameras()).rejects.toMatchObject({
      name: 'TransportError',
      status: 423,
      locked: true,
    });
    await replay.setMatchLock(false);

    // Removes ONLY the persisted_offline camera and preserves all live cameras
    const cleared = await replay.clearOfflineCameras();
    expect(cleared.cameras.map((c) => c.stable_key)).toContain(liveKey);
    expect(cleared.cameras.map((c) => c.stable_key)).not.toContain(offlineKey);
    expect(cleared.cameras).toHaveLength(initialCount - 1);
    expect(cleared.unsaved_changes).toBe(true);
  });

  it('supports blur_capped_ae validation, quarantine clear, spin-test latency calibration, Stage 6.5 default, and CPU/load/FMS shed parity in Replay', async () => {
    const replay = new ReplayVisionTransport();
    const snap = await replay.refreshState();
    const cam = snap.cameras[0];
    const camKey = cam.stable_key;

    // Default Stage 6.5 photometric interior is true + system_health exposes finite process_cpu_pct & load_avg_1m
    // + 2026 VH-109 7000 kbps radio limit / 5000 kbps vision cap + default low_bw FMS stream policy.
    expect(cam.detector.refine_photometric_interior).toBe(true);
    expect(typeof snap.system_health.process_cpu_pct).toBe('number');
    expect(Number.isFinite(snap.system_health.process_cpu_pct)).toBe(true);
    expect(typeof snap.system_health.load_avg_1m).toBe('number');
    expect(Number.isFinite(snap.system_health.load_avg_1m)).toBe(true);
    expect(snap.bandwidth_cap_kbps).toBe(5000);
    expect(snap.radio_bandwidth_limit_kbps).toBe(7000);
    expect(snap.fms_stream_policy).toBe('low_bw');
    expect(snap.fms_stream_mode_active).toBe('none');
    expect(snap.stream_shed_for_fms).toBe(false);
    expect(snap.fusion.fusion_hz).toBe(0);
    expect(snap.fusion.fusion_compute_us).toBe(0);
    expect(snap.fusion.capture_to_fusion_ms).toBe(0);

    // Blur-capped AE enforces auto_exposure=false, auto_gain=false, clamps readback <= ceiling, rejects invalid bounds
    const capped = await replay.updateCameraConfig(camKey, {
      controls: {
        blur_capped_ae: true,
        auto_exposure: true,
        auto_gain: true,
        exposure_ms: 8.0,
        max_auto_exposure_ms: 2.0,
      },
    });
    const updatedCam = capped.cameras.find((c) => c.stable_key === camKey)!;
    expect(updatedCam.requested_controls.blur_capped_ae).toBe(true);
    expect(updatedCam.requested_controls.auto_exposure).toBe(false);
    expect(updatedCam.requested_controls.auto_gain).toBe(false);
    expect(updatedCam.requested_controls.max_auto_exposure_ms).toBe(2.0);
    expect(updatedCam.actual_controls.exposure_ms).toBeLessThanOrEqual(2.0);

    await expect(
      replay.updateCameraConfig(camKey, {controls: {max_auto_exposure_ms: 0.1}}),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});
    await expect(
      replay.updateCameraConfig(camKey, {controls: {max_auto_exposure_ms: 25.0}}),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});

    // Quarantine clear + fusion exclusion + Match Lock 423
    const internalCams = (replay as unknown as {
      cams: Array<{state: {quarantined?: boolean; quarantine_reason?: string; latency_calibration?: {active: boolean; sample_count: number; gyro_sample_count: number; elapsed_s: number}}}>;
    }).cams;
    internalCams[0].state.quarantined = true;
    internalCams[0].state.quarantine_reason = 'sustained_pose_bias';
    await replay.setMatchLock(true);
    await expect(replay.clearCameraQuarantine(camKey)).rejects.toMatchObject({
      status: 423,
      locked: true,
    });
    await expect(replay.startLatencyCalibration(camKey)).rejects.toMatchObject({
      status: 423,
      locked: true,
    });
    await replay.setMatchLock(false);

    const qCleared = await replay.clearCameraQuarantine(camKey);
    expect(qCleared).toEqual({ok: true, stable_key: camKey, quarantined: false});
    const postSimSnap = await replay.refreshState();
    expect(postSimSnap.cameras[0].quarantined).toBe(false);
    expect(postSimSnap.fusion.valid).toBe(true);
    expect(postSimSnap.fusion.fusion_hz).toBeGreaterThan(0);
    expect(postSimSnap.fusion.fusion_compute_us).toBeGreaterThan(0);
    expect(postSimSnap.fusion.capture_to_fusion_ms).toBeGreaterThan(0);

    // Spin-test latency calibration: immediate finish with < 20 samples returns ok: false
    const startRes = await replay.startLatencyCalibration(camKey);
    expect(startRes.active).toBe(true);
    const tooEarly = await replay.finishLatencyCalibration(camKey, true);
    expect(tooEarly.ok).toBe(false);
    expect(tooEarly.error).toContain('Insufficient');

    // Collect >= 20 samples -> solve-only previews without mutating offset, solve-and-apply updates offset
    await replay.startLatencyCalibration(camKey);
    internalCams[0].state.latency_calibration = {
      active: true,
      sample_count: 30,
      gyro_sample_count: 60,
      elapsed_s: 3.1,
    };
    const preview = await replay.finishLatencyCalibration(camKey, false);
    expect(preview.ok).toBe(true);
    expect(preview.applied).toBe(false);
    expect(preview.solved_latency_offset_ms).toBeCloseTo(14.5);
    expect((await replay.refreshState()).cameras[0].latency_offset_ms).toBe(0);

    await replay.startLatencyCalibration(camKey);
    internalCams[0].state.latency_calibration = {
      active: true,
      sample_count: 35,
      gyro_sample_count: 70,
      elapsed_s: 3.5,
    };
    const applied = await replay.finishLatencyCalibration(camKey, true);
    expect(applied.ok).toBe(true);
    expect(applied.applied).toBe(true);
    expect((await replay.refreshState()).cameras[0].latency_offset_ms).toBeCloseTo(14.5);

    // Cancel clears active flag cleanly
    await replay.startLatencyCalibration(camKey);
    const cancelled = await replay.cancelLatencyCalibration(camKey);
    expect(cancelled.active).toBe(false);
    expect((await replay.refreshState()).cameras[0].latency_calibration?.active).toBe(false);

    // FMS match video policy switching, active-mode derivation, Match Lock 423, and config import/export parity
    const internalFms = (replay as unknown as {
      fmsState: {fms_attached: boolean; enabled: boolean};
    }).fmsState;
    internalFms.fms_attached = true;
    internalFms.enabled = true;
    const lowBwSnap = await replay.refreshState();
    expect(lowBwSnap.fms_stream_policy).toBe('low_bw');
    expect(lowBwSnap.fms_stream_mode_active).toBe('low_bw');
    expect(lowBwSnap.stream_shed_for_fms).toBe(false);

    const shedRes = await replay.setFmsStreamPolicy('shed');
    expect(shedRes).toEqual({
      ok: true,
      fms_stream_policy: 'shed',
      fms_stream_mode_active: 'shed',
      stream_shed_for_fms: true,
    });
    const normalRes = await replay.setFmsStreamPolicy('normal');
    expect(normalRes).toEqual({
      ok: true,
      fms_stream_policy: 'normal',
      fms_stream_mode_active: 'none',
      stream_shed_for_fms: false,
    });
    await expect(
      replay.setFmsStreamPolicy('turbo' as never),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});

    await replay.setMatchLock(true);
    await expect(replay.setFmsStreamPolicy('low_bw')).rejects.toMatchObject({
      status: 423,
      locked: true,
    });
    await replay.setMatchLock(false);

    const exported = await replay.exportConfig();
    expect(exported.fms_stream_policy).toBe('normal');
    await replay.importConfig({...exported, fms_stream_policy: 'low_bw'});
    expect((await replay.refreshState()).fms_stream_policy).toBe('low_bw');
    await expect(
      replay.importConfig({...exported, fms_stream_policy: 'invalid_mode'}),
    ).rejects.toMatchObject({name: 'TransportError', status: 400});
  });

  it('supports offline->live rebind (with and without calibrations), live<->live swap, and fail-closed validation in Replay', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    expect(initial.cameras.length).toBeGreaterThanOrEqual(2);
    const liveAKey = initial.cameras[0].stable_key;
    const liveBKey = initial.cameras[1].stable_key;
    const liveAUsbPort = initial.cameras[0].usb_port;
    const liveBUsbPort = initial.cameras[1].usb_port;

    // Seed distinct latency offsets & extrinsics on live A and live B
    await replay.updateCameraConfig(liveAKey, {
      name: 'Front_Left',
      latency_offset_ms: 12.5,
      extrinsics: {x_m: 0.31, y_m: 0.19, z_m: 0.42, roll_deg: 0, pitch_deg: -15, yaw_deg: 10},
    });
    await replay.updateCameraConfig(liveBKey, {
      name: 'Front_Right',
      latency_offset_ms: 21.0,
      extrinsics: {x_m: 0.31, y_m: -0.19, z_m: 0.42, roll_deg: 0, pitch_deg: -15, yaw_deg: -10},
    });

    // Inject two persisted offline saved cameras into Replay state
    const internal = replay as unknown as {
      cams: Array<{state: typeof initial.cameras[0]}>;
    };
    const cloneCam = (src: typeof initial.cameras[0], overrides: Partial<typeof initial.cameras[0]>) => ({
      ...src,
      requested_mode: {...src.requested_mode},
      negotiated_mode: {...src.negotiated_mode},
      requested_controls: {...src.requested_controls},
      actual_controls: {...src.actual_controls},
      detector: {...src.detector},
      stream: {...src.stream},
      extrinsics: src.extrinsics ? {...src.extrinsics} : null,
      calibrations: Object.fromEntries(
        Object.entries(src.calibrations).map(([k, v]) => [k, {...v}]),
      ),
      ...overrides,
    });

    const offlineKeepKey = 'offline-usb-old-1';
    const offlineNoCalKey = 'offline-usb-old-2';
    const baseTemplate = internal.cams[0];
    internal.cams.push(
      {
        ...baseTemplate,
        state: cloneCam(baseTemplate.state, {
          stable_key: offlineKeepKey,
          usb_port: 'usb-old-1',
          name: 'Saved_Port_Moved',
          persisted_offline: true,
          status: 'disconnected',
          latency_offset_ms: 33.5,
          extrinsics: {
            x_m: -0.25,
            y_m: 0.15,
            z_m: 0.55,
            roll_deg: 1,
            pitch_deg: -12,
            yaw_deg: 180,
            roll_rad: Math.PI / 180,
            pitch_rad: (-12 * Math.PI) / 180,
            yaw_rad: Math.PI,
          },
          calibrations: {
            '1280x720': {
              ...baseTemplate.state.calibrations['1280x720'],
              fx: 912.3,
              fy: 913.4,
            },
          },
        }),
      },
      {
        ...baseTemplate,
        state: cloneCam(baseTemplate.state, {
          stable_key: offlineNoCalKey,
          usb_port: 'usb-old-2',
          name: 'Saved_Spare_Lens',
          persisted_offline: true,
          status: 'disconnected',
          latency_offset_ms: 7.0,
          extrinsics: {
            x_m: 0.12,
            y_m: 0.05,
            z_m: 0.60,
            roll_deg: 0,
            pitch_deg: -8,
            yaw_deg: 0,
            roll_rad: 0,
            pitch_rad: (-8 * Math.PI) / 180,
            yaw_rad: 0,
          },
          calibrations: {
            '1280x720': {
              ...baseTemplate.state.calibrations['1280x720'],
              fx: 777.0,
              fy: 777.0,
            },
          },
        }),
      },
    );

    // Fail-closed validation checks: Match Lock 423, self-target 400, offline target 400, unknown 404
    await replay.setMatchLock(true);
    await expect(replay.rebindCamera(offlineKeepKey, liveAKey, true)).rejects.toMatchObject({
      status: 423,
      locked: true,
    });
    await replay.setMatchLock(false);

    await expect(replay.rebindCamera(liveAKey, liveAKey, true)).rejects.toMatchObject({status: 400});
    await expect(replay.rebindCamera(liveAKey, offlineKeepKey, true)).rejects.toMatchObject({status: 400});
    await expect(replay.rebindCamera(liveAKey, '', true)).rejects.toMatchObject({status: 400});
    await expect(replay.rebindCamera('missing-key', liveAKey, true)).rejects.toMatchObject({status: 404});
    await expect(replay.rebindCamera(liveAKey, 'missing-key', true)).rejects.toMatchObject({status: 404});

    // Mode A (include_calibrations: true): offline config moves onto liveAKey, old offline key removed
    const movedKeep = await replay.rebindCamera(offlineKeepKey, liveAKey, true);
    expect(movedKeep).toEqual({
      ok: true,
      action: 'moved',
      source_stable_key: offlineKeepKey,
      target_stable_key: liveAKey,
      camera_name: 'Saved_Port_Moved',
      calibrations_copied: 1,
    });
    const afterKeep = await replay.refreshState();
    expect(afterKeep.cameras.some((c) => c.stable_key === offlineKeepKey)).toBe(false);
    const liveAAfterKeep = afterKeep.cameras.find((c) => c.stable_key === liveAKey)!;
    expect(liveAAfterKeep.usb_port).toBe(liveAUsbPort);
    expect(liveAAfterKeep.name).toBe('Saved_Port_Moved');
    expect(liveAAfterKeep.latency_offset_ms).toBeCloseTo(33.5);
    expect(liveAAfterKeep.extrinsics?.x_m).toBeCloseTo(-0.25);
    expect(liveAAfterKeep.calibrations['1280x720']?.fx).toBeCloseTo(912.3);

    // Mode A (include_calibrations: false): target keeps its existing calibration (fx 912.3)
    const movedNoCal = await replay.rebindCamera(offlineNoCalKey, liveAKey, false);
    expect(movedNoCal).toEqual({
      ok: true,
      action: 'moved',
      source_stable_key: offlineNoCalKey,
      target_stable_key: liveAKey,
      camera_name: 'Saved_Spare_Lens',
      calibrations_copied: 0,
    });
    const afterNoCal = await replay.refreshState();
    expect(afterNoCal.cameras.some((c) => c.stable_key === offlineNoCalKey)).toBe(false);
    const liveAAfterNoCal = afterNoCal.cameras.find((c) => c.stable_key === liveAKey)!;
    expect(liveAAfterNoCal.name).toBe('Saved_Spare_Lens');
    expect(liveAAfterNoCal.latency_offset_ms).toBeCloseTo(7.0);
    expect(liveAAfterNoCal.calibrations['1280x720']?.fx).toBeCloseTo(912.3);

    // Mode B (live <-> live swap): physical bus IDs stay fixed while names, transforms, & calibrations swap
    const fxBeforeA = liveAAfterNoCal.calibrations['1280x720']?.fx;
    const fxBeforeB = afterNoCal.cameras.find((c) => c.stable_key === liveBKey)!.calibrations['1280x720']?.fx;
    const swapped = await replay.rebindCamera(liveAKey, liveBKey, true);
    expect(swapped).toEqual({
      ok: true,
      action: 'swapped',
      source_stable_key: liveAKey,
      target_stable_key: liveBKey,
      source_camera_name: 'Front_Right',
      target_camera_name: 'Saved_Spare_Lens',
      calibrations_swapped: true,
    });
    const afterSwap = await replay.refreshState();
    const swappedA = afterSwap.cameras.find((c) => c.stable_key === liveAKey)!;
    const swappedB = afterSwap.cameras.find((c) => c.stable_key === liveBKey)!;
    expect(swappedA.usb_port).toBe(liveAUsbPort);
    expect(swappedB.usb_port).toBe(liveBUsbPort);
    expect(swappedA.name).toBe('Front_Right');
    expect(swappedB.name).toBe('Saved_Spare_Lens');
    expect(swappedA.latency_offset_ms).toBeCloseTo(21.0);
    expect(swappedB.latency_offset_ms).toBeCloseTo(7.0);
    expect(swappedA.calibrations['1280x720']?.fx).toBeCloseTo(fxBeforeB);
    expect(swappedB.calibrations['1280x720']?.fx).toBeCloseTo(fxBeforeA);
  });

  it('importConfig and updateNt4 fail closed on non-finite and out-of-range inputs', async () => {
    const replay = new ReplayVisionTransport();
    await expect(
      replay.importConfig({disagreement_threshold_m: Number.NaN}),
    ).rejects.toMatchObject({status: 400});
    await expect(
      replay.importConfig({nt4: {team_number: 99999}}),
    ).rejects.toMatchObject({status: 400});
    await expect(
      replay.importConfig({nt4: {server_port: 70000}}),
    ).rejects.toMatchObject({status: 400});
    await expect(
      replay.updateNt4({team_number: -1}),
    ).rejects.toMatchObject({status: 400});
    await expect(
      replay.updateNt4({server_port: 0}),
    ).rejects.toMatchObject({status: 400});
  });
});
