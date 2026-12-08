import {describe, expect, it} from 'vitest';
import {
  canvasPointToSourcePoint,
  computeFitRect,
  getCameraDisplayRotationDeg,
  hitTestCameraTag,
  isCameraUpsideDown,
  renderCameraCanvas,
  sourcePointToCanvasPoint,
} from './cameraCanvas';
import type {CameraFrameBuffer} from '../store/visionStore';
import type {CameraDisplayRotation, CameraState, FrameResult, OverlayOptions} from '../types';

interface RecordedText {
  text: string;
  x: number;
  y: number;
  rotationRad: number;
}

interface RecordedDrawImage {
  x: number;
  y: number;
  w: number;
  h: number;
  rotationRad: number;
}

interface RecordedPathOp {
  op: 'moveTo' | 'lineTo';
  x: number;
  y: number;
  rotationRad: number;
}

interface RecordedRect {
  op: 'fillRect' | 'strokeRect';
  x: number;
  y: number;
  w: number;
  h: number;
  rotationRad: number;
}

function createMockCanvasContext(width: number, height: number) {
  let rotationRad = 0;
  const stack: number[] = [];
  const texts: RecordedText[] = [];
  const drawImages: RecordedDrawImage[] = [];
  const paths: RecordedPathOp[] = [];
  const rects: RecordedRect[] = [];

  const ctx = {
    canvas: {width, height},
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    imageSmoothingEnabled: true,
    save() {
      stack.push(rotationRad);
    },
    restore() {
      rotationRad = stack.pop() ?? 0;
    },
    translate(_x: number, _y: number) {},
    rotate(rad: number) {
      rotationRad += rad;
    },
    fillRect(x: number, y: number, w: number, h: number) {
      rects.push({op: 'fillRect', x, y, w, h, rotationRad});
    },
    strokeRect(x: number, y: number, w: number, h: number) {
      rects.push({op: 'strokeRect', x, y, w, h, rotationRad});
    },
    beginPath() {},
    closePath() {},
    moveTo(x: number, y: number) {
      paths.push({op: 'moveTo', x, y, rotationRad});
    },
    lineTo(x: number, y: number) {
      paths.push({op: 'lineTo', x, y, rotationRad});
    },
    arc() {},
    arcTo() {},
    setLineDash() {},
    fill() {},
    stroke() {},
    drawImage(_img: unknown, x: number, y: number, w: number, h: number) {
      drawImages.push({x, y, w, h, rotationRad});
    },
    putImageData() {},
    measureText(text: string) {
      return {width: text.length * 7};
    },
    fillText(text: string, x: number, y: number) {
      texts.push({text, x, y, rotationRad});
    },
    strokeText(_text: string, _x: number, _y: number) {},
  } as unknown as CanvasRenderingContext2D;

  return {ctx, texts, drawImages, paths, rects};
}

function makeTestCamera(rollDeg: number): CameraState {
  const result: FrameResult = {
    camera_id: 0,
    camera_name: 'front',
    sequence: 10,
    capture_ns: 1000,
    frame_age_ms: 12,
    process_us: 1500,
    gpu_us: 700,
    width: 1280,
    height: 720,
    backend: 'gpu-metal-dense',
    tracked_with_esm: false,
    success: true,
    error: '',
    calibrated_for_resolution: true,
    unknown_tag_ids: [],
    is_single_tag: false,
    pose_trust: 'multi_tag',
    tags: [
      {
        tag_id: 7,
        family: 'tag36h11',
        hamming: 0,
        decision_margin: 45,
        // Top-left quadrant of sensor: [100..200, 80..180], center at (150, 130)
        corners_px: [100, 80, 200, 80, 200, 180, 100, 180],
        center_px: [150, 130],
        valid: true,
        reject_reason: null,
        reprojection_error_px: 0.25,
        ambiguity: 0.05,
        range_m: 2.1,
      },
    ],
    objects: [
      {
        kind: 1,
        id: 1,
        label: 'Fuel',
        confidence: 0.92,
        bbox_px: [80, 60, 100, 80],
        points_px: [],
        metrics: {},
      },
    ],
    pose: {
      valid: true,
      timestamp_ns: 1000,
      x_m: 3,
      y_m: 2,
      z_m: 0,
      yaw_rad: 0,
      qw: 1,
      qx: 0,
      qy: 0,
      qz: 0,
      x_std_m: 0.03,
      y_std_m: 0.03,
      yaw_std_rad: 0.02,
      reproj_rms_px: 0.25,
      ambiguity_ratio: 0.05,
      tag_count: 2,
      rejected_tag_count: 0,
      used_imu_prior: false,
    },
  };

  return {
    stable_key: 'cam-front',
    camera_id: 0,
    name: 'front',
    usb_port: 'usb-1',
    device_id: 'dev-1',
    enabled: true,
    status: 'ok',
    os_fault: 'none',
    fault_message: '',
    port_swapped: false,
    identify_active: true,
    identify_remaining_ms: 4000,
    active_backend: 'gpu-metal-dense',
    requested_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 1.5,
    frame_age_ms: 12,
    estimated_bitrate_kbps: 500,
    frames_captured: 100,
    frames_processed: 100,
    frames_dropped: 0,
    visible_tag_count: 1,
    requested_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 5, auto_gain: false, gain: 10},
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
    calibrations: {},
    calibration_session: {
      active: true,
      resolution_key: '1280x720',
      samples_captured: 3,
      min_samples: 10,
      // Top-left sensor cell (r=0,c=0) has 4 samples; bottom-right (r=2,c=2) has 0
      coverage_grid: [4, 0, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 1, mid: 1, far: 1},
      skew_diversity_ok: true,
      ready_to_solve: false,
      guidance: 'Move board',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
    },
    extrinsics: {
      x_m: 0.2,
      y_m: 0,
      z_m: 0.5,
      roll_rad: (rollDeg * Math.PI) / 180,
      pitch_rad: 0,
      yaw_rad: 0,
      roll_deg: rollDeg,
      pitch_deg: 0,
      yaw_deg: 0,
    },
    detector: {
      backend: 'auto',
      family: 'tag36h11',
      quad_decimate: 1,
      quad_sigma: 0,
      cpu_threads: 2,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: false,
      max_hamming: 1,
      min_decision_margin: 20,
      min_tag_px: 10,
      gpu_pipeline_mode: 'dense',
      gpu_roi_mode: 'auto_tile',
    },
    stream: {enabled: true, max_fps: 30, scale: 0.5, quality: 75},
    latest_result: result,
  };
}

const DEFAULT_OVERLAYS: OverlayOptions = {
  showQuads: true,
  showCornerIndices: true,
  showTagIds: true,
  showRejected: true,
  showObjects: true,
  showCrosshair: true,
};

describe('cameraCanvas 180° extrinsics orientation (R2)', () => {
  it('rotates blitted image, tag quads, object boxes, and 3x3 calibration grid by 180° while keeping ALL text upright', () => {
    expect(isCameraUpsideDown({roll_deg: 180})).toBe(true);
    const cam = makeTestCamera(180);
    const fakeBitmap = {width: 1280, height: 720, close() {}} as unknown as ImageBitmap;
    const buf = {
      stableKey: 'cam-front',
      cameraName: 'front',
      width: 1280,
      height: 720,
      sourceWidth: 1280,
      sourceHeight: 720,
      isThumb: false,
      pixels: new Uint8Array(0),
      pixelCapacity: 0,
      pixelLength: 0,
      bitmap: fakeBitmap,
      bitmapWidth: 1280,
      bitmapHeight: 720,
      isJpegFrame: true,
      decodeInFlight: false,
      pendingJpeg: new Uint8Array(0),
      pendingJpegCapacity: 0,
      pendingJpegLength: 0,
      pendingJpegWidth: 0,
      pendingJpegHeight: 0,
      generation: 0,
      rgba: new Uint8ClampedArray(0),
      rgbaWidth: 0,
      rgbaHeight: 0,
      imageData: null,
      scratchCanvas: null,
      scratchCtx: null,
      pixelVersion: 1,
      lastUploadedPixelVersion: 1,
      lastPacketLocalMs: 1000,
      serverFrameAgeMs: 10,
      sequence: 10,
      result: cam.latest_result,
      estimatedBitrateKbps: 500,
      actualFps: 60,
      latencyMs: 1.5,
      status: 'ok',
      osFault: 'none',
      identifyActive: true,
      calibratedForResolution: true,
    } as CameraFrameBuffer;

    // Canvas is exact 16:9 (1280x720) -> videoRect = {0, 0, 1280, 720}, scaleX = 1, scaleY = 1
    const mock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      mock.ctx,
      buf,
      cam,
      {...DEFAULT_OVERLAYS, frameAgeMs: 12},
      1012,
    );

    // 1. Video frame blitted under Math.PI rotation
    expect(mock.drawImages).toHaveLength(1);
    expect(mock.drawImages[0].rotationRad).toBeCloseTo(Math.PI, 6);

    // 2. Tag quad corner 0 (100, 80) rotated 180° -> (1280 - 100, 720 - 80) = (1180, 640)
    const quadMoves = mock.paths.filter((p) => p.op === 'moveTo' && p.x === 1180 && p.y === 640);
    expect(quadMoves.length).toBeGreaterThan(0);

    // 3. ALL text labels (tag pill, corner digits 0..3, object pill, calibration OK (4), CALIBRATING bar, IDENTIFYING)
    //    must be drawn in UNROTATED canvas orientation (rotationRad === 0)!
    expect(mock.texts.length).toBeGreaterThan(5);
    for (const t of mock.texts) {
      expect(t.rotationRad).toBe(0);
    }

    // Tag pill center (150, 130) -> rotated anchor (1130, 590) (+0.5 optical baseline offset in drawPill)
    const tagPill = mock.texts.find((t) => t.text.includes('#7'));
    expect(tagPill).toBeDefined();
    expect(tagPill!.x).toBeCloseTo(1130, 0);
    expect(tagPill!.y).toBeCloseTo(590.5, 0);

    // Corner index '0' near rotated corner 0 (1180, 640)
    const corner0 = mock.texts.find((t) => t.text === '0');
    expect(corner0).toBeDefined();
    expect(corner0!.x).toBeGreaterThan(1100);
    expect(corner0!.y).toBeGreaterThan(600);

    // Object pill for Fuel bbox [80, 60, 100, 80] -> rotated top-left (1100, 580)
    const objPill = mock.texts.find((t) => t.text.includes('Fuel'));
    expect(objPill).toBeDefined();
    expect(objPill!.x).toBeCloseTo(1150, 0);
    expect(objPill!.y).toBeCloseTo(568.5, 0);

    // 3x3 calibration grid cell (r=0, c=0, count=4 -> "OK (4)") rotated to bottom-right (c=2, r=2)
    // Center of bottom-right cell in 1280x720 = (1280 * 5/6, 720 * 5/6) = (1066.7, 600)
    const calOk = mock.texts.find((t) => t.text === 'OK (4)');
    expect(calOk).toBeDefined();
    expect(calOk!.x).toBeCloseTo((1280 * 5) / 6, 1);
    // Note: drawPill may nudge vertically if overlapping tagPill at y=590, so check bottom-right quadrant
    expect(calOk!.x).toBeGreaterThan(850);
    expect(calOk!.y).toBeGreaterThan(480);

    // Screen-space CALIBRATING bottom bar and IDENTIFYING pill remain unrotated
    expect(mock.texts.some((t) => t.text.startsWith('CALIBRATING'))).toBe(true);
    expect(mock.texts.some((t) => t.text.startsWith('IDENTIFYING:'))).toBe(true);
  });

  it('hitTestCameraTag maps clicks accurately for both upright and 180°-inverted cameras (including letterboxed canvas)', () => {
    const camUpright = makeTestCamera(0);
    const camInverted = makeTestCamera(180);

    // Canvas 1280x800 (letterboxed 1280x720 -> videoRect y=40, h=720)
    // Tag center in sensor coords = (150, 130)
    // Upright canvas coords: (150, 40 + 130) = (150, 170)
    expect(hitTestCameraTag(undefined, camUpright, 1280, 800, 150, 170)).toBe(7);
    expect(hitTestCameraTag(undefined, camUpright, 1280, 800, 1130, 630)).toBeNull();

    // Inverted canvas coords: (1280 - 150, 40 + 720 - 130) = (1130, 630)
    expect(hitTestCameraTag(undefined, camInverted, 1280, 800, 1130, 630)).toBe(7);
    expect(hitTestCameraTag(undefined, camInverted, 1280, 800, 150, 170)).toBeNull();
  });
});

describe('cameraCanvas 90° and 270° portrait mount support', () => {
  it('swaps aspect ratio in computeFitRect for 90°/270° and roundtrips points & hitTestCameraTag', () => {
    const rotations: CameraDisplayRotation[] = [0, 90, 180, 270];
    const srcW = 1280;
    const srcH = 720;
    const canvasW = 1280;
    const canvasH = 720;

    // Portrait fit inside 1280x720 landscape canvas -> width = 720 * (720/1280) = 405, x = 437.5
    const rect90 = computeFitRect(canvasW, canvasH, srcW, srcH, 90);
    expect(rect90.h).toBe(720);
    expect(rect90.w).toBeCloseTo(405, 5);
    expect(rect90.x).toBeCloseTo(437.5, 5);
    expect(rect90.y).toBe(0);

    const rect270 = computeFitRect(canvasW, canvasH, srcW, srcH, 270);
    expect(rect270).toEqual(rect90);

    for (const rot of rotations) {
      const vr = computeFitRect(canvasW, canvasH, srcW, srcH, rot);
      const pts: Array<[number, number]> = [
        [0, 0],
        [150, 130],
        [1280, 720],
        [640, 360],
      ];
      for (const [px, py] of pts) {
        const cPt = sourcePointToCanvasPoint(px, py, srcW, srcH, vr, rot);
        const back = canvasPointToSourcePoint(cPt.x, cPt.y, srcW, srcH, vr, rot);
        expect(back.x).toBeCloseTo(px, 6);
        expect(back.y).toBeCloseTo(py, 6);
      }
    }

    // Hit-test roundtrip for +90° (CW) and -90° (270°) cameras
    const cam90 = makeTestCamera(90);
    expect(getCameraDisplayRotationDeg(cam90.extrinsics)).toBe(90);
    const hit90 = sourcePointToCanvasPoint(150, 130, srcW, srcH, rect90, 90);
    expect(hitTestCameraTag(undefined, cam90, canvasW, canvasH, hit90.x, hit90.y)).toBe(7);
    expect(hitTestCameraTag(undefined, cam90, canvasW, canvasH, 150, 130)).toBeNull();

    const cam270 = makeTestCamera(-90);
    expect(getCameraDisplayRotationDeg(cam270.extrinsics)).toBe(270);
    const hit270 = sourcePointToCanvasPoint(150, 130, srcW, srcH, rect270, 270);
    expect(hitTestCameraTag(undefined, cam270, canvasW, canvasH, hit270.x, hit270.y)).toBe(7);
    expect(hitTestCameraTag(undefined, cam270, canvasW, canvasH, hit90.x, hit90.y)).toBeNull();
  });

  it('renders 90° and 270° rotated image, overlays, and 3x3 grid while keeping text upright', () => {
    const fakeBitmap = {width: 1280, height: 720, close() {}} as unknown as ImageBitmap;
    const makeBuf = (cam: CameraState) =>
      ({
        stableKey: 'cam-front',
        cameraName: 'front',
        width: 1280,
        height: 720,
        sourceWidth: 1280,
        sourceHeight: 720,
        isThumb: false,
        pixels: new Uint8Array(0),
        pixelCapacity: 0,
        pixelLength: 0,
        bitmap: fakeBitmap,
        bitmapWidth: 1280,
        bitmapHeight: 720,
        isJpegFrame: true,
        decodeInFlight: false,
        pendingJpeg: new Uint8Array(0),
        pendingJpegCapacity: 0,
        pendingJpegLength: 0,
        pendingJpegWidth: 0,
        pendingJpegHeight: 0,
        generation: 0,
        rgba: new Uint8ClampedArray(0),
        rgbaWidth: 0,
        rgbaHeight: 0,
        imageData: null,
        scratchCanvas: null,
        scratchCtx: null,
        pixelVersion: 1,
        lastUploadedPixelVersion: 1,
        lastPacketLocalMs: 1000,
        serverFrameAgeMs: 10,
        sequence: 10,
        result: cam.latest_result,
        estimatedBitrateKbps: 500,
        actualFps: 60,
        latencyMs: 1.5,
        status: 'ok',
        osFault: 'none',
        identifyActive: true,
        calibratedForResolution: true,
      }) as CameraFrameBuffer;

    for (const [rollDeg, expectedRot] of [
      [90, 90],
      [-90, 270],
    ] as const) {
      const cam = makeTestCamera(rollDeg);
      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(
        mock.ctx,
        makeBuf(cam),
        cam,
        {...DEFAULT_OVERLAYS, frameAgeMs: 12},
        1012,
      );

      expect(mock.drawImages).toHaveLength(1);
      expect(mock.drawImages[0].rotationRad).toBeCloseTo(
        (expectedRot * Math.PI) / 180,
        6,
      );
      // Pre-rotation drawImage uses swapped dimensions (720 x 405) inside portrait videoRect (405 x 720)
      expect(mock.drawImages[0].w).toBeCloseTo(720, 4);
      expect(mock.drawImages[0].h).toBeCloseTo(405, 4);

      for (const t of mock.texts) {
        expect(t.rotationRad).toBe(0);
      }

      const vr = computeFitRect(1280, 720, 1280, 720, expectedRot);
      const expectedCorner0 = sourcePointToCanvasPoint(100, 80, 1280, 720, vr, expectedRot);
      expect(
        mock.paths.some(
          (p) =>
            p.op === 'moveTo' &&
            Math.abs(p.x - expectedCorner0.x) < 1e-4 &&
            Math.abs(p.y - expectedCorner0.y) < 1e-4,
        ),
      ).toBe(true);

      // Tag pill anchored at rotated tag center (clamped horizontally inside narrow portrait videoRect)
      const expectedCenter = sourcePointToCanvasPoint(150, 130, 1280, 720, vr, expectedRot);
      const tagPill = mock.texts.find((t) => t.text.includes('#7'));
      expect(tagPill).toBeDefined();
      expect(tagPill!.x).toBeGreaterThanOrEqual(vr.x);
      expect(tagPill!.x).toBeLessThanOrEqual(vr.x + vr.w);
      expect(Math.abs(tagPill!.x - expectedCenter.x)).toBeLessThan(20);
      expect(tagPill!.y).toBeCloseTo(expectedCenter.y + 0.5, 4);
    }
  });
});
