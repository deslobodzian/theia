import {describe, expect, it} from 'vitest';
import {
  canvasPointToSourcePoint,
  computeFitRect,
  formatDepthStatsLabel,
  getCameraDisplayRotationDeg,
  hitTestCameraTag,
  isCameraUpsideDown,
  renderCameraCanvas,
  resolveDepthValidRoi,
  sampleTurboRgb,
  sourcePointToCanvasPoint,
} from './cameraCanvas';
import {MAX_CANVAS_DPR, syncCanvasBackingStore} from './canvasMetrics';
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

interface RecordedArc {
  x: number;
  y: number;
  radius: number;
  rotationRad: number;
}

function createMockCanvasContext(width: number, height: number) {
  let rotationRad = 0;
  const stack: number[] = [];
  const texts: RecordedText[] = [];
  const drawImages: RecordedDrawImage[] = [];
  const paths: RecordedPathOp[] = [];
  const rects: RecordedRect[] = [];
  const arcs: RecordedArc[] = [];

  const ctx = {
    canvas: {width, height},
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    lineCap: 'butt',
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
    arc(x: number, y: number, radius: number) {
      arcs.push({x, y, radius, rotationRad});
    },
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

  return {ctx, texts, drawImages, paths, rects, arcs};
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
      active: false,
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
  showDepth: true,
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

    // Screen-space IDENTIFYING pill remains unrotated
    expect(mock.texts.some((t) => t.text.startsWith('IDENTIFYING:'))).toBe(true);
  });

  it('renders clean active calibration coverage grid across 0°/90°/180°/270°, suppresses unrelated clutter, and preserves critical camera faults', () => {
    for (const [rollDeg, expectedRot, expQuad] of [
      // Sensor cell (0,0) has 4 samples -> maps to display cell (0,0)=TL at 0°, (0,2)=TR at 90°, (2,2)=BR at 180°, (2,0)=BL at 270°
      [0, 0, {minX: 0, maxX: 0.4, minY: 0, maxY: 0.4}],
      [90, 90, {minX: 0.6, maxX: 1.0, minY: 0, maxY: 0.4}],
      [180, 180, {minX: 0.6, maxX: 1.0, minY: 0.6, maxY: 1.0}],
      [-90, 270, {minX: 0, maxX: 0.4, minY: 0.6, maxY: 1.0}],
    ] as const) {
      const cam = makeTestCamera(rollDeg);
      cam.identify_active = false;
      cam.calibrated_for_resolution = false;
      cam.latest_result!.unknown_tag_ids = [99];
      cam.calibration_session = {
        ...cam.calibration_session,
        active: true,
        coverage_grid: [4, 1, 0, 0, 0, 0, 0, 0, 0],
        board_spec: {
          board_type: 'checkerboard',
          cols: 9,
          rows: 6,
          tag_size_m: 0.024,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.024,
        },
      };

      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(
        mock.ctx,
        undefined,
        cam,
        {...DEFAULT_OVERLAYS, frameAgeMs: 12},
        1012,
      );

      // All canvas text remains upright
      for (const t of mock.texts) {
        expect(t.rotationRad).toBe(0);
      }

      // Corner checkmarks (✓ 4 for extra, ✓ for 1-sample required coverage) are drawn in the rotated cell quadrant
      const vr = computeFitRect(1280, 720, 1280, 720, expectedRot);
      const extraMark = mock.texts.find((t) => t.text === '✓ 4');
      expect(extraMark).toBeDefined();
      const normX = (extraMark!.x - vr.x) / vr.w;
      const normY = (extraMark!.y - vr.y) / vr.h;
      expect(normX).toBeGreaterThanOrEqual(expQuad.minX);
      expect(normX).toBeLessThanOrEqual(expQuad.maxX);
      expect(normY).toBeGreaterThanOrEqual(expQuad.minY);
      expect(normY).toBeLessThanOrEqual(expQuad.maxY);
      expect(mock.texts.some((t) => t.text === '✓')).toBe(true);

      // Opaque bottom CALIBRATING bar and unrelated object/tag/pose clutter are suppressed during calibration
      expect(mock.texts.some((t) => t.text.startsWith('CALIBRATING'))).toBe(false);
      expect(mock.texts.some((t) => t.text.includes('Fuel'))).toBe(false);
      expect(mock.texts.some((t) => t.text.includes('#7'))).toBe(false);
      expect(mock.texts.some((t) => t.text.includes('UNCALIBRATED'))).toBe(false);
      expect(mock.texts.some((t) => t.text.includes('WRONG FIELD LAYOUT'))).toBe(false);
    }

    // Critical camera health warnings MUST still render immediately during active calibration
    const staleCam = makeTestCamera(0);
    staleCam.identify_active = false;
    staleCam.status = 'stale';
    staleCam.calibration_session.active = true;
    const staleMock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      staleMock.ctx,
      undefined,
      staleCam,
      {...DEFAULT_OVERLAYS, frameAgeMs: 1200},
      2000,
    );
    expect(staleMock.texts.some((t) => t.text.includes('STALE / FROZEN'))).toBe(true);

    const unpluggedCam = makeTestCamera(0);
    unpluggedCam.identify_active = false;
    unpluggedCam.os_fault = 'bus_dropped';
    unpluggedCam.status = 'disconnected';
    unpluggedCam.calibration_session.active = true;
    const unpluggedMock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      unpluggedMock.ctx,
      undefined,
      unpluggedCam,
      {...DEFAULT_OVERLAYS, frameAgeMs: 12},
      1012,
    );
    expect(unpluggedMock.texts.some((t) => t.text.includes('UNPLUGGED / BUS DROP'))).toBe(true);
  });

  it('keeps tag labels compact until selected and reveals selected corner indices', () => {
    const cam = makeTestCamera(0);
    const labels = (selectedTagId: number | null) => {
      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(mock.ctx, undefined, cam, {
        ...DEFAULT_OVERLAYS, showCornerIndices: false, selectedTagId, frameAgeMs: 12,
      }, 1012);
      return mock.texts.map((t) => t.text);
    };
    expect(labels(null)).toContain('#7');
    expect(labels(7)).toContain('1');
    expect(labels(7).some((label) => label.includes('#7') && label.includes('amb'))).toBe(true);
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

describe('cameraCanvas live checkerboard lattice overlay', () => {
  it('renders rotated checkerboard lattice lines, corner dots, and upright origin marker across 0°, 90°, 180°, and 270°', () => {
    const cols = 4;
    const rows = 3;
    const corners: [number, number][] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        corners.push([300 + c * 80, 200 + r * 80]);
      }
    }

    const noOverlayOpts: OverlayOptions = {
      showQuads: false,
      showCornerIndices: false,
      showTagIds: false,
      showRejected: false,
      showObjects: false,
      showDepth: false,
      showCrosshair: false,
    };

    for (const [rollDeg, expectedRot] of [
      [0, 0],
      [90, 90],
      [180, 180],
      [-90, 270],
    ] as const) {
      const cam = makeTestCamera(rollDeg);
      cam.latest_result = {...cam.latest_result!, tags: [], objects: []};
      cam.identify_active = false;
      cam.calibration_session = {
        ...cam.calibration_session,
        active: true,
        board_spec: {
          board_type: 'checkerboard',
          cols,
          rows,
          tag_size_m: 0.024,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.024,
        },
        live_board_detected: true,
        live_matched_tags: 0,
        live_matched_corners: corners.length,
        live_preview_corners: corners,
      };

      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(mock.ctx, undefined, cam, {...noOverlayOpts, frameAgeMs: 12}, 1012);

      const vr = computeFitRect(1280, 720, 1280, 720, expectedRot);
      const originCanvas = sourcePointToCanvasPoint(
        corners[0][0],
        corners[0][1],
        1280,
        720,
        vr,
        expectedRot,
      );
      const lastCornerCanvas = sourcePointToCanvasPoint(
        corners[corners.length - 1][0],
        corners[corners.length - 1][1],
        1280,
        720,
        vr,
        expectedRot,
      );

      // Lattice path connects origin corner and reaches the last corner
      expect(
        mock.paths.some(
          (p) =>
            p.op === 'moveTo' &&
            Math.abs(p.x - originCanvas.x) < 1e-4 &&
            Math.abs(p.y - originCanvas.y) < 1e-4,
        ),
      ).toBe(true);
      expect(
        mock.paths.some(
          (p) =>
            p.op === 'lineTo' &&
            Math.abs(p.x - lastCornerCanvas.x) < 1e-4 &&
            Math.abs(p.y - lastCornerCanvas.y) < 1e-4,
        ),
      ).toBe(true);

      // Origin marker ring drawn at rotated corner 0 (radius > corner dot)
      expect(
        mock.arcs.some(
          (a) =>
            Math.abs(a.x - originCanvas.x) < 1e-4 &&
            Math.abs(a.y - originCanvas.y) < 1e-4 &&
            a.radius >= 8,
        ),
      ).toBe(true);

      // Upright origin '0' label drawn in unrotated canvas coordinates near rotated corner 0
      const originLabel = mock.texts.find(
        (t) =>
          t.text === '0' &&
          Math.abs(t.x - (originCanvas.x + 10)) < 1e-4 &&
          Math.abs(t.y - (originCanvas.y - 8)) < 1e-4,
      );
      expect(originLabel).toBeDefined();
      expect(originLabel!.rotationRad).toBe(0);
    }
  });

  it('skips checkerboard lattice drawing when inactive or when board_type is aprilgrid', () => {
    const cam = makeTestCamera(0);
    cam.latest_result = {...cam.latest_result!, tags: [], objects: []};
    cam.identify_active = false;
    cam.calibration_session = {
      ...cam.calibration_session,
      active: true,
      board_spec: {
        board_type: 'aprilgrid',
        cols: 6,
        rows: 4,
        tag_size_m: 0.04,
        tag_spacing_ratio: 0.3,
        first_tag_id: 0,
      },
      live_preview_corners: [
        [300, 200],
        [400, 200],
      ],
    };

    const mock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      mock.ctx,
      undefined,
      cam,
      {
        showQuads: false,
        showCornerIndices: false,
        showTagIds: false,
        showRejected: false,
        showObjects: false,
        showDepth: false,
        showCrosshair: false,
        frameAgeMs: 12,
      },
      1012,
    );
    expect(mock.arcs).toHaveLength(0);
  });
});

describe('cameraCanvas live ChArUco (partial occlusion) & Asymmetric Circles Grid overlays', () => {
  const noOverlayOpts: OverlayOptions = {
    showQuads: false,
    showCornerIndices: false,
    showTagIds: false,
    showRejected: false,
    showObjects: false,
    showDepth: false,
    showCrosshair: false,
  };

  it('connects ONLY adjacent detected ChArUco corners via live_preview_corner_ids with no criss-cross lines across gaps across 0°/90°/180°/270°', () => {
    // 5x4 squares -> 4x3 inner corners (IDs 0..11).
    // Omit corner ID 1 (middle of row 0) and corner ID 0 (so anchor falls back to lowest detected ID #2? Or keep ID 0 and omit ID 1!).
    // With IDs [0, 2, 3, 4, 5, 6, 7]:
    //   Row 0 has (0,0)=ID0, GAP at (1,0)=ID1, (2,0)=ID2, (3,0)=ID3 -> ID0 MUST NOT connect horizontally to ID2!
    //   ID2 MUST connect horizontally to ID3; ID0 MUST connect vertically to ID4!
    const innerCols = 4;
    const gridPt = (id: number): [number, number] => [
      300 + (id % innerCols) * 100,
      200 + Math.floor(id / innerCols) * 100,
    ];
    const cornerIds = [0, 2, 3, 4, 5, 6, 7];
    const corners = cornerIds.map(gridPt);

    for (const [rollDeg, expectedRot] of [
      [0, 0],
      [90, 90],
      [180, 180],
      [-90, 270],
    ] as const) {
      const cam = makeTestCamera(rollDeg);
      cam.latest_result = {...cam.latest_result!, tags: [], objects: []};
      cam.identify_active = false;
      cam.calibration_session = {
        ...cam.calibration_session,
        active: true,
        board_spec: {
          board_type: 'charuco',
          cols: 5,
          rows: 4,
          tag_size_m: 0.025,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          square_size_m: 0.025,
          marker_size_m: 0.01875,
          aruco_dictionary: '5x5_100',
          legacy_pattern: false,
        },
        live_board_detected: true,
        live_matched_tags: 8,
        live_matched_corners: corners.length,
        live_preview_corners: corners,
        live_preview_corner_ids: cornerIds,
      };

      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(mock.ctx, undefined, cam, {...noOverlayOpts, frameAgeMs: 12}, 1012);

      const vr = computeFitRect(1280, 720, 1280, 720, expectedRot);
      const mapId = (id: number) => {
        const [u, v] = gridPt(id);
        return sourcePointToCanvasPoint(u, v, 1280, 720, vr, expectedRot);
      };

      const p0 = mapId(0);
      const p2 = mapId(2);
      const p3 = mapId(3);
      const p4 = mapId(4);

      const hasSegment = (a: {x: number; y: number}, b: {x: number; y: number}) => {
        for (let i = 0; i + 1 < mock.paths.length; i++) {
          const cur = mock.paths[i];
          const nxt = mock.paths[i + 1];
          if (cur.op !== 'moveTo' || nxt.op !== 'lineTo') continue;
          const fwd =
            Math.abs(cur.x - a.x) < 1e-4 &&
            Math.abs(cur.y - a.y) < 1e-4 &&
            Math.abs(nxt.x - b.x) < 1e-4 &&
            Math.abs(nxt.y - b.y) < 1e-4;
          const rev =
            Math.abs(cur.x - b.x) < 1e-4 &&
            Math.abs(cur.y - b.y) < 1e-4 &&
            Math.abs(nxt.x - a.x) < 1e-4 &&
            Math.abs(nxt.y - a.y) < 1e-4;
          if (fwd || rev) return true;
        }
        return false;
      };

      // Adjacent horizontal (2 <-> 3) and vertical (0 <-> 4) MUST be drawn
      expect(hasSegment(p2, p3)).toBe(true);
      expect(hasSegment(p0, p4)).toBe(true);
      // Non-adjacent across missing corner ID 1 (0 <-> 2) MUST NOT be drawn!
      expect(hasSegment(p0, p2)).toBe(false);

      // Upright origin label '0' near rotated corner 0
      const originLabel = mock.texts.find(
        (t) =>
          t.text === '0' &&
          Math.abs(t.x - (p0.x + 10)) < 1e-4 &&
          Math.abs(t.y - (p0.y - 8)) < 1e-4,
      );
      expect(originLabel).toBeDefined();
      expect(originLabel!.rotationRad).toBe(0);
    }

    // When corner ID 0 itself is occluded, reticle anchors on lowest detected ID ('#2') upright
    const croppedCam = makeTestCamera(180);
    croppedCam.latest_result = {...croppedCam.latest_result!, tags: [], objects: []};
    croppedCam.identify_active = false;
    croppedCam.calibration_session = {
      ...croppedCam.calibration_session,
      active: true,
      board_spec: {
        board_type: 'charuco',
        cols: 5,
        rows: 4,
        tag_size_m: 0.025,
        tag_spacing_ratio: 0,
        first_tag_id: 0,
        square_size_m: 0.025,
        marker_size_m: 0.01875,
        aruco_dictionary: '5x5_100',
        legacy_pattern: false,
      },
      live_board_detected: true,
      live_matched_tags: 6,
      live_matched_corners: 6,
      live_preview_corners: [2, 3, 4, 5, 6, 7].map(gridPt),
      live_preview_corner_ids: [2, 3, 4, 5, 6, 7],
    };
    const mockCropped = createMockCanvasContext(1280, 720);
    renderCameraCanvas(mockCropped.ctx, undefined, croppedCam, {...noOverlayOpts, frameAgeMs: 12}, 1012);
    const anchorLabel = mockCropped.texts.find((t) => t.text === '#2');
    expect(anchorLabel).toBeDefined();
    expect(anchorLabel!.rotationRad).toBe(0);
  });

  it('renders staggered Asymmetric Circles Grid connectors, target rings, and upright origin reticle across 0°/90°/180°/270°', () => {
    const cols = 3;
    const rows = 4;
    const centers: [number, number][] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        centers.push([360 + (2 * c + (r % 2)) * 45, 180 + r * 45]);
      }
    }

    for (const [rollDeg, expectedRot] of [
      [0, 0],
      [90, 90],
      [180, 180],
      [-90, 270],
    ] as const) {
      const cam = makeTestCamera(rollDeg);
      cam.latest_result = {...cam.latest_result!, tags: [], objects: []};
      cam.identify_active = false;
      cam.calibration_session = {
        ...cam.calibration_session,
        active: true,
        board_spec: {
          board_type: 'asymmetric_circles',
          cols,
          rows,
          tag_size_m: 0.018,
          tag_spacing_ratio: 0,
          first_tag_id: 0,
          spacing_m: 0.018,
          circle_diameter_m: 0.011,
        },
        live_board_detected: true,
        live_matched_tags: 0,
        live_matched_corners: centers.length,
        live_preview_corners: centers,
      };

      const mock = createMockCanvasContext(1280, 720);
      renderCameraCanvas(mock.ctx, undefined, cam, {...noOverlayOpts, frameAgeMs: 12}, 1012);

      const vr = computeFitRect(1280, 720, 1280, 720, expectedRot);
      const originCanvas = sourcePointToCanvasPoint(
        centers[0][0],
        centers[0][1],
        1280,
        720,
        vr,
        expectedRot,
      );
      const diagNeighbor = sourcePointToCanvasPoint(
        centers[cols][0], // (c=0, r=1)
        centers[cols][1],
        1280,
        720,
        vr,
        expectedRot,
      );

      // Diagonal connector links (0, 0) -> (0, 1)
      expect(
        mock.paths.some(
          (p, i) =>
            i + 1 < mock.paths.length &&
            p.op === 'moveTo' &&
            mock.paths[i + 1].op === 'lineTo' &&
            Math.abs(p.x - originCanvas.x) < 1e-4 &&
            Math.abs(p.y - originCanvas.y) < 1e-4 &&
            Math.abs(mock.paths[i + 1].x - diagNeighbor.x) < 1e-4 &&
            Math.abs(mock.paths[i + 1].y - diagNeighbor.y) < 1e-4,
        ),
      ).toBe(true);

      // Target rings drawn for all 12 centers + origin reticle at (0,0)
      expect(mock.arcs.length).toBeGreaterThanOrEqual(centers.length * 3);
      const originLabel = mock.texts.find(
        (t) =>
          t.text === '0' &&
          Math.abs(t.x - (originCanvas.x + 10)) < 1e-4 &&
          Math.abs(t.y - (originCanvas.y - 8)) < 1e-4,
      );
      expect(originLabel).toBeDefined();
      expect(originLabel!.rotationRad).toBe(0);
    }
  });

  it('scales backing store by capped Retina DPR and renders camera canvas in logical CSS coordinates', () => {
    const transforms: number[][] = [];
    const canvas = {width: 0, height: 0} as HTMLCanvasElement;
    const mock = createMockCanvasContext(1280, 720);
    const ctx = mock.ctx as unknown as {
      canvas: HTMLCanvasElement;
      setTransform: (...args: number[]) => void;
    };
    ctx.canvas = canvas;
    ctx.setTransform = (...args: number[]) => {
      transforms.push(args);
    };

    // DPR 3 caps to MAX_CANVAS_DPR (2): backing store is 1920x1080 for 960x540 logical CSS size
    const resized = syncCanvasBackingStore(canvas, mock.ctx, 960, 540, 3);
    expect(resized).toBe(true);
    expect(canvas.width).toBe(960 * MAX_CANVAS_DPR);
    expect(canvas.height).toBe(540 * MAX_CANVAS_DPR);
    expect(transforms[0]).toEqual([MAX_CANVAS_DPR, 0, 0, MAX_CANVAS_DPR, 0, 0]);

    // Second sync with unchanged dimensions does not reallocate backing store
    expect(syncCanvasBackingStore(canvas, mock.ctx, 960, 540, 3)).toBe(false);

    // Drawing with logicalWidth/logicalHeight fills logical 960x540 instead of overflowing 1920x1080
    renderCameraCanvas(
      mock.ctx,
      undefined,
      makeTestCamera(0),
      {
        ...DEFAULT_OVERLAYS,
        frameAgeMs: 10,
        logicalWidth: 960,
        logicalHeight: 540,
      },
      1000,
    );
    expect(mock.rects[0]).toMatchObject({op: 'fillRect', x: 0, y: 0, w: 960, h: 540});
  });
});

describe('cameraCanvas Turbo depth heatmap overlay, object keypoints, and non-pose cameras', () => {
  it('maps Turbo colormap smoothly from cool far (0) to warm near (255) and formats depth stats with async lag', () => {
    const far = sampleTurboRgb(0);
    const coolBlue = sampleTurboRgb(48);
    const mid = sampleTurboRgb(128);
    const warmOrange = sampleTurboRgb(190);
    const nearCrimson = sampleTurboRgb(255);
    // Turbo: deep indigo (0) -> bright blue (48) -> vibrant green (128) -> orange-red peak (190) -> deep crimson (255)
    expect(far[0]).toBeLessThan(60);
    expect(coolBlue[2]).toBeGreaterThan(200);
    expect(mid[1]).toBeGreaterThan(200);
    expect(warmOrange[0]).toBeGreaterThan(235);
    expect(nearCrimson[0]).toBeGreaterThan(100);
    expect(nearCrimson[1]).toBeLessThan(20);
    expect(nearCrimson[2]).toBeLessThan(20);

    expect(
      formatDepthStatsLabel(
        {
          valid: true,
          stage_id: 'ml_depth',
          runtime: 'coreml',
          source_sequence: 40,
          source_capture_ns: 1000,
          infer_time_us: 4500,
          width: 518,
          height: 518,
          unit: 'm',
          min_value: 0.65,
          max_value: 6.4,
          center_value: 2.14,
          p10_value: 1.0,
          p50_value: 2.2,
          p90_value: 5.0,
          preview_width: 2,
          preview_height: 2,
          preview_grid: [0, 64, 192, 255],
        },
        42,
      ),
    ).toBe('DEPTH 2.14 m (0.65–6.40 m) · Δ2f');
  });

  it('renders rotated Turbo depth heatmap + upright stats pill when showDepth is true, and skips when showDepth is false', () => {
    for (const rollDeg of [0, 90, 180, -90] as const) {
      const cam = makeTestCamera(rollDeg);
      cam.latest_result = {
        ...cam.latest_result!,
        sequence: 55,
        tags: [],
        objects: [],
        depth: {
          valid: true,
          stage_id: 'ml_depth',
          runtime: 'coreml',
          source_sequence: 53,
          source_capture_ns: 1000,
          infer_time_us: 5200,
          width: 640,
          height: 360,
          unit: 'm',
          min_value: 0.8,
          max_value: 5.5,
          center_value: 2.35,
          p10_value: 1.1,
          p50_value: 2.4,
          p90_value: 4.8,
          preview_width: 4,
          preview_height: 3,
          preview_grid: [20, 40, 60, 80, 100, 130, 160, 190, 210, 225, 240, 255],
        },
      };
      cam.identify_active = false;

      const withDepth = createMockCanvasContext(1280, 720);
      renderCameraCanvas(
        withDepth.ctx,
        undefined,
        cam,
        {
          showQuads: false,
          showCornerIndices: false,
          showTagIds: false,
          showRejected: false,
          showObjects: false,
          showDepth: true,
          showCrosshair: false,
          frameAgeMs: 12,
        },
        1012,
      );
      // 1 background rect + 4*3=12 Turbo cells
      expect(withDepth.rects.filter((r) => r.op === 'fillRect').length).toBeGreaterThanOrEqual(13);
      const statsText = withDepth.texts.find((t) =>
        t.text.includes('DEPTH 2.35 m (0.80–5.50 m) · Δ2f'),
      );
      expect(statsText).toBeDefined();
      expect(statsText!.rotationRad).toBe(0);

      const withoutDepth = createMockCanvasContext(1280, 720);
      renderCameraCanvas(
        withoutDepth.ctx,
        undefined,
        cam,
        {
          showQuads: false,
          showCornerIndices: false,
          showTagIds: false,
          showRejected: false,
          showObjects: false,
          showDepth: false,
          showCrosshair: false,
          frameAgeMs: 12,
        },
        1012,
      );
      expect(withoutDepth.rects.filter((r) => r.op === 'fillRect')).toHaveLength(1);
      expect(withoutDepth.texts.some((t) => t.text.includes('DEPTH '))).toBe(false);
    }
  });

  it('renders object keypoints (points_px) and suppresses UNCALIBRATED canvas ribbon when pose_capable is false', () => {
    const cam = makeTestCamera(0);
    cam.pose_capable = false;
    cam.calibrated_for_resolution = false;
    cam.identify_active = false;
    cam.latest_result = {
      ...cam.latest_result!,
      calibrated_for_resolution: false,
      pose_trust: 'no_apriltag',
      tags: [],
      objects: [
        {
          kind: 2,
          id: 1,
          label: 'gamepiece',
          confidence: 0.92,
          bbox_px: [200, 150, 120, 100],
          points_px: [
            [260, 200],
            [230, 175],
          ],
          metrics: {},
        },
      ],
    };

    const mock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      mock.ctx,
      undefined,
      cam,
      {
        ...DEFAULT_OVERLAYS,
        showCrosshair: false,
        frameAgeMs: 12,
      },
      1012,
    );

    // 2 keypoints * 2 concentric arcs (halo + dot) = 4 arcs
    expect(mock.arcs).toHaveLength(4);
    expect(mock.texts.some((t) => t.text.includes('gamepiece 92%'))).toBe(true);
    expect(mock.texts.some((t) => t.text.includes('UNCALIBRATED'))).toBe(false);
  });

  it('un-letterboxes depth heatmap strictly within depth.valid_roi so padding bars never skew 2D overlay alignment', () => {
    expect(resolveDepthValidRoi(undefined)).toEqual([0, 0, 1, 1]);
    expect(resolveDepthValidRoi({valid_roi: [0, 0.25, 1, 0.5]})).toEqual([0, 0.25, 1, 0.5]);
    expect(resolveDepthValidRoi({valid_roi: [0, 0, 0, 0.5]})).toEqual([0, 0, 1, 1]);

    // 4x4 preview grid where top row (y=0) and bottom row (y=3) are letterbox padding (valid_roi = [0, 0.25, 1, 0.5]).
    // Only the 2 middle rows (8 cells) should be drawn, stretched cleanly across the full 1280x720 video rect!
    const cam = makeTestCamera(0);
    cam.identify_active = false;
    cam.latest_result = {
      ...cam.latest_result!,
      sequence: 60,
      tags: [],
      objects: [],
      depth: {
        valid: true,
        stage_id: 'ml_depth',
        runtime: 'coreml',
        source_sequence: 60,
        source_capture_ns: 1000,
        infer_time_us: 4000,
        width: 518,
        height: 518,
        unit: 'm',
        min_value: 0.5,
        max_value: 5.0,
        center_value: 2.0,
        p10_value: 1.0,
        p50_value: 2.0,
        p90_value: 4.5,
        valid_roi: [0, 0.25, 1, 0.5],
        preview_width: 4,
        preview_height: 4,
        preview_grid: [
          0, 0, 0, 0,
          120, 140, 160, 180,
          200, 220, 240, 255,
          0, 0, 0, 0,
        ],
      },
    };

    const mock = createMockCanvasContext(1280, 720);
    renderCameraCanvas(
      mock.ctx,
      undefined,
      cam,
      {
        showQuads: false,
        showCornerIndices: false,
        showTagIds: false,
        showRejected: false,
        showObjects: false,
        showDepth: true,
        showCrosshair: false,
        frameAgeMs: 12,
      },
      1012,
    );

    const fillRects = mock.rects.filter((r) => r.op === 'fillRect');
    // 1 background rect + exactly 8 valid ROI cells (top/bottom padding rows completely skipped!)
    expect(fillRects).toHaveLength(9);
    const cellRects = fillRects.slice(1);
    const minY = Math.min(...cellRects.map((r) => r.y));
    const maxBottom = Math.max(...cellRects.map((r) => r.y + r.h));
    expect(minY).toBeCloseTo(0, 2);
    expect(maxBottom).toBeCloseTo(720.5, 1);
    // Each of the 2 valid rows covers half of 720 px = 360 px (+0.5 overlap)
    expect(cellRects[0].h).toBeCloseTo(360.5, 2);
  });
});
