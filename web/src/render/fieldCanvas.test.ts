import {describe, expect, it, vi} from 'vitest';
import {
  classifySlamCellRgba,
  computeCovarianceEllipse,
  renderFieldCanvas,
} from './fieldCanvas';
import {
  hasBundledFieldGraphic,
  resolveFieldGraphicCrop,
} from './fieldImages';
import type {CameraState, FieldSpec, FusionState, SlamGridData} from '../types';

function makeField(overrides: Partial<FieldSpec> = {}): FieldSpec {
  return {
    name: '2026 FRC Rebuilt Welded',
    length_m: 16.541,
    width_m: 8.069,
    origin_convention: 'field_center',
    field_image: {
      path: '2026-rebuilt.png',
      top_px: 121,
      left_px: 254,
      bottom_px: 1917,
      right_px: 3951,
    },
    tags: [],
    ...overrides,
  };
}

interface DrawImageCall {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

function makeMockCtx(width = 900, height = 500) {
  const ellipses: {x: number; y: number; rx: number; ry: number; rot: number}[] = [];
  const texts: {text: string; x: number; y: number}[] = [];
  const strokedTexts: {text: string; x: number; y: number}[] = [];
  const drawImageCalls: DrawImageCall[] = [];
  const rotations: number[] = [];
  const ctx = {
    canvas: {width, height},
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    globalAlpha: 1,
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    save() {},
    restore() {},
    translate() {},
    rotate(rad: number) {
      rotations.push(rad);
    },
    fillRect() {},
    strokeRect() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    rect() {},
    arc() {},
    arcTo() {},
    setLineDash() {},
    fill() {},
    stroke() {},
    ellipse(x: number, y: number, rx: number, ry: number, rot: number) {
      ellipses.push({x, y, rx, ry, rot});
    },
    drawImage(
      _img: CanvasImageSource,
      sx: number,
      sy: number,
      sw: number,
      sh: number,
      dx: number,
      dy: number,
      dw: number,
      dh: number,
    ) {
      drawImageCalls.push({sx, sy, sw, sh, dx, dy, dw, dh});
    },
    measureText(t: string) {
      return {width: t.length * 7};
    },
    fillText(t: string, x: number, y: number) {
      texts.push({text: t, x, y});
    },
    strokeText(t: string, x: number, y: number) {
      strokedTexts.push({text: t, x, y});
    },
  } as unknown as CanvasRenderingContext2D;
  return {ctx, ellipses, texts, strokedTexts, drawImageCalls, rotations};
}

function makeFusion(overrides: Partial<FusionState> = {}): FusionState {
  return {
    valid: true,
    pose_2d: {x_m: 4.0, y_m: 3.0, yaw_rad: 0.4},
    pose_3d: {x_m: 4.0, y_m: 3.0, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
    x_std_m: 0.1,
    y_std_m: 0.1,
    yaw_std_rad: 0.05,
    contributing_cameras: ['front'],
    contributing_camera_keys: ['cam-front'],
    per_camera_poses: [],
    max_disagreement_m: 0,
    max_disagreement_deg: 0,
    disagreement_threshold_m: 0.35,
    disagreement_threshold_deg: 8,
    disagreement_alert: false,
    ...overrides,
  };
}

describe('fieldCanvas covariance & staleness veil', () => {
  it('updates sightlines with the pose even before a video frame arrives', () => {
    const field = makeField({
      tags: [{id: 9, x_m: -4, y_m: 0, z_m: 1, yaw_rad: 0, size_m: 0.1651}],
    });
    const fusion = makeFusion();
    const pose = {
      stable_key: 'front', name: 'Front', valid: true, included_in_fusion: true,
      pose_2d: fusion.pose_2d, pose_3d: fusion.pose_3d, exclude_reason: null,
      tag_count: 1, pose_trust: 'single_tag_low_trust' as const, ambiguity_ratio: 0,
      reproj_rms_px: 0, frame_age_ms: 15, visible_tag_ids: [9],
    };
    fusion.per_camera_poses = [pose];
    const {ctx} = makeMockCtx();
    const stroke = vi.spyOn(ctx, 'stroke');
    renderFieldCanvas(ctx, field, fusion, [], 1000, {showSightlines: true});
    const visible = stroke.mock.calls.length;
    stroke.mockClear();
    pose.visible_tag_ids = [];
    renderFieldCanvas(ctx, field, fusion, [], 1040, {showSightlines: true});
    expect(visible).toBeGreaterThan(stroke.mock.calls.length);
  });

  it('draws 3-sigma covariance ellipse unclamped (even > 1.8 m) and rotates with covariance', () => {
    const pxPerMeter = 50;
    // x_std_m = 1.5 m -> 3*sigma = 4.5 m (previously clamped to 1.8 m!)
    const geom = computeCovarianceEllipse(
      {x_std_m: 1.5, y_std_m: 0.4, cov_xy_m2: 0.3},
      pxPerMeter,
    );
    expect(geom.rxMeters).toBeGreaterThan(4.5);
    expect(geom.rxPx).toBeGreaterThan(4.5 * pxPerMeter);
    expect(geom.rotationCanvasRad).not.toBe(0);

    const ellipses: {rx: number; ry: number; rot: number}[] = [];
    const texts: string[] = [];
    const ctx = {
      canvas: {width: 900, height: 500},
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
      globalAlpha: 1,
      font: '',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      save() {},
      restore() {},
      translate() {},
      rotate() {},
      fillRect() {},
      strokeRect() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      rect() {},
      arc() {},
      arcTo() {},
      setLineDash() {},
      fill() {},
      stroke() {},
      ellipse(_x: number, _y: number, rx: number, ry: number, rot: number) {
        ellipses.push({rx, ry, rot});
      },
      measureText(t: string) {
        return {width: t.length * 7};
      },
      fillText(t: string) {
        texts.push(t);
      },
    } as unknown as CanvasRenderingContext2D;

    renderFieldCanvas(
      ctx,
      makeField(),
      makeFusion({x_std_m: 1.5, y_std_m: 0.4, cov_xy_m2: 0.3}),
      [] as CameraState[],
      1000,
      {fusedAgeMs: 20},
    );

    expect(ellipses).toHaveLength(1);
    // Compute actual pxPerMeter used for 900x500 canvas on 16.541x8.069 field
    const availW = 900 - 40 - 24;
    const availH = 500 - 26 - 46;
    const expectedScale = Math.min(availW / 16.541, availH / 8.069);
    expect(ellipses[0].rx).toBeGreaterThan(4.5 * expectedScale);
    expect(ellipses[0].rot).toBeCloseTo(geom.rotationCanvasRad, 6);
    expect(texts.some((t) => t.includes('STALE FUSED POSE'))).toBe(false);
  });

  it('draws a staleness veil when fusedAgeMs exceeds threshold', () => {
    const texts: string[] = [];
    const ctx = {
      canvas: {width: 900, height: 500},
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
      globalAlpha: 1,
      font: '',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      save() {},
      restore() {},
      translate() {},
      rotate() {},
      fillRect() {},
      strokeRect() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      rect() {},
      arc() {},
      arcTo() {},
      setLineDash() {},
      fill() {},
      stroke() {},
      ellipse() {},
      measureText(t: string) {
        return {width: t.length * 7};
      },
      fillText(t: string) {
        texts.push(t);
      },
    } as unknown as CanvasRenderingContext2D;

    renderFieldCanvas(
      ctx,
      makeField(),
      makeFusion(),
      [] as CameraState[],
      2000,
      {fusedAgeMs: 1200},
    );

    expect(texts.some((t) => t === 'STALE FUSED POSE (1200 ms)')).toBe(true);
  });
});

describe('fieldCanvas 2027 center-origin, legacy blue-wall, and bundled field graphic', () => {
  it('renders 2027 center-origin headers, symmetric ticks, footer caption, and plots negative robot poses left of center', () => {
    const field = makeField({origin_convention: 'field_center'});
    const mock = makeMockCtx(900, 500);
    renderFieldCanvas(
      mock.ctx,
      field,
      makeFusion({pose_2d: {x_m: -5.0, y_m: 1.5, yaw_rad: 0}}),
      [] as CameraState[],
      1000,
      {showFieldGraphic: false},
    );

    const textStrings = mock.texts.map((t) => t.text);
    const leftHeader = mock.texts.find((t) => t.text === 'RED ALLIANCE (X = -8.3 m)');
    const rightHeader = mock.texts.find((t) => t.text === 'BLUE ALLIANCE (X = +8.3 m)');
    expect(leftHeader).toBeDefined();
    expect(rightHeader).toBeDefined();
    expect(leftHeader!.x).toBeLessThan(rightHeader!.x);

    // Symmetric ticks on both X (-8m..+8m) and Y (-4m..+4m)
    for (const tick of ['-8m', '-4m', '0m', '+4m', '+8m']) {
      expect(textStrings).toContain(tick);
    }
    expect(textStrings).toContain(
      '2027 Center origin: +X toward Blue, +Y left, +Z up',
    );

    // Negative X robot pose (-5.0 m) must plot strictly left of the 0m centerline
    const availW = 900 - 40 - 24;
    const availH = 500 - 26 - 46;
    const pxPerMeter = Math.min(availW / 16.541, availH / 8.069);
    const drawW = 16.541 * pxPerMeter;
    const fieldLeft = 40 + (availW - drawW) * 0.5;
    const centerX = fieldLeft + drawW * 0.5;
    expect(mock.ellipses).toHaveLength(1);
    expect(mock.ellipses[0].x).toBeLessThan(centerX);
    expect(mock.ellipses[0].x).toBeCloseTo(centerX - 5.0 * pxPerMeter, 4);
  });

  it('renders legacy blue_wall headers, non-negative ticks, and legacy footer caption', () => {
    const legacyField = makeField({
      name: 'Demo Arena (4-Tag Practice Wall)',
      length_m: 16.541,
      width_m: 8.069,
      origin_convention: 'blue_wall',
      field_image: null,
    });
    const mock = makeMockCtx(900, 500);
    renderFieldCanvas(
      mock.ctx,
      legacyField,
      makeFusion({pose_2d: {x_m: 2.0, y_m: 3.0, yaw_rad: 0}}),
      [] as CameraState[],
      1000,
    );

    const textStrings = mock.texts.map((t) => t.text);
    const leftHeader = mock.texts.find((t) => t.text === 'BLUE ALLIANCE (X = 0 m)');
    const rightHeader = mock.texts.find((t) => t.text === 'RED ALLIANCE (X = 16.5 m)');
    expect(leftHeader).toBeDefined();
    expect(rightHeader).toBeDefined();
    expect(leftHeader!.x).toBeLessThan(rightHeader!.x);
    expect(textStrings).toContain('16m');
    expect(textStrings).not.toContain('-8m');
    expect(textStrings).toContain(
      'Blue Wall origin (legacy): +X toward Red, +Y left, +Z up',
    );
    expect(hasBundledFieldGraphic(legacyField)).toBe(false);
  });

  it('draws scaled WPILib crop rect when showFieldGraphic is true, skips drawImage when false, rotates 180° for legacy blue_wall 2026 JSON, and halos all tag labels', () => {
    const dummyImg = {} as CanvasImageSource;
    const naturalW = 2098;
    const naturalH = 1018;
    const field2027 = makeField({
      tags: [
        {id: 9, x_m: -4.25, y_m: 0.35, z_m: 1.12, yaw_rad: Math.PI, size_m: 0.1651},
        {id: 10, x_m: -4.25, y_m: 0.0, z_m: 1.12, yaw_rad: Math.PI, size_m: 0.1651},
      ],
    });

    const expectedCrop = resolveFieldGraphicCrop(field2027, naturalW, naturalH);
    expect(expectedCrop).not.toBeNull();
    expect(expectedCrop!.rotate180).toBe(false);
    expect(expectedCrop!.sx).toBeCloseTo((254 * naturalW) / 4196, 6);
    expect(expectedCrop!.sy).toBeCloseTo((121 * naturalH) / 2035, 6);
    expect(expectedCrop!.sw).toBeCloseTo(((3951 - 254) * naturalW) / 4196, 6);
    expect(expectedCrop!.sh).toBeCloseTo(((1917 - 121) * naturalH) / 2035, 6);

    // showFieldGraphic: true -> calls drawImage with exact scaled WPILib crop rect & no 180° flip
    const withGraphic = makeMockCtx(900, 500);
    renderFieldCanvas(
      withGraphic.ctx,
      field2027,
      makeFusion({pose_2d: {x_m: -6.0, y_m: 0, yaw_rad: 0}}),
      [] as CameraState[],
      1000,
      {
        showFieldGraphic: true,
        fieldGraphicImage: {
          image: dummyImg,
          naturalWidth: naturalW,
          naturalHeight: naturalH,
        },
      },
    );
    expect(withGraphic.drawImageCalls).toHaveLength(1);
    const call = withGraphic.drawImageCalls[0];
    expect(call.sx).toBeCloseTo(expectedCrop!.sx, 6);
    expect(call.sy).toBeCloseTo(expectedCrop!.sy, 6);
    expect(call.sw).toBeCloseTo(expectedCrop!.sw, 6);
    expect(call.sh).toBeCloseTo(expectedCrop!.sh, 6);
    expect(withGraphic.rotations.some((r) => Math.abs(r - Math.PI) < 1e-6)).toBe(false);
    // Both unseen tag IDs receive halo strokeText calls for crisp legibility over the graphic
    expect(withGraphic.strokedTexts.map((t) => t.text).sort()).toEqual(['10', '9']);

    // showFieldGraphic: false -> NEVER calls drawImage even when image is provided
    const withoutGraphic = makeMockCtx(900, 500);
    renderFieldCanvas(
      withoutGraphic.ctx,
      field2027,
      makeFusion({pose_2d: {x_m: -6.0, y_m: 0, yaw_rad: 0}}),
      [] as CameraState[],
      1000,
      {
        showFieldGraphic: false,
        fieldGraphicImage: {
          image: dummyImg,
          naturalWidth: naturalW,
          naturalHeight: naturalH,
        },
      },
    );
    expect(withoutGraphic.drawImageCalls).toHaveLength(0);

    // Legacy pre-2027 blue_wall 2026 layout with 2026-rebuilt.png -> rotate180 === true & ctx.rotate(Math.PI)
    const legacy2026Field = makeField({origin_convention: 'blue_wall'});
    const legacyCrop = resolveFieldGraphicCrop(legacy2026Field, naturalW, naturalH);
    expect(legacyCrop).not.toBeNull();
    expect(legacyCrop!.rotate180).toBe(true);

    const legacyMock = makeMockCtx(900, 500);
    renderFieldCanvas(
      legacyMock.ctx,
      legacy2026Field,
      makeFusion({pose_2d: {x_m: 2.0, y_m: 3.0, yaw_rad: 0}}),
      [] as CameraState[],
      1000,
      {
        showFieldGraphic: true,
        fieldGraphicImage: {
          image: dummyImg,
          naturalWidth: naturalW,
          naturalHeight: naturalH,
        },
      },
    );
    expect(legacyMock.drawImageCalls).toHaveLength(1);
    expect(legacyMock.rotations.some((r) => Math.abs(r - Math.PI) < 1e-6)).toBe(true);
    expect(legacyMock.drawImageCalls[0].dx).toBeCloseTo(
      -legacyMock.drawImageCalls[0].dw * 0.5,
      6,
    );
    expect(legacyMock.drawImageCalls[0].dy).toBeCloseTo(
      -legacyMock.drawImageCalls[0].dh * 0.5,
      6,
    );
  });

  it('draws using logicalWidth/logicalHeight when the backing store is DPR-scaled', () => {
    const filledRects: {w: number; h: number}[] = [];
    const ctx = {
      canvas: {width: 1800, height: 1000},
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
      globalAlpha: 1,
      font: '',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      save() {},
      restore() {},
      translate() {},
      rotate() {},
      fillRect(_x: number, _y: number, w: number, h: number) {
        filledRects.push({w, h});
      },
      strokeRect() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      rect() {},
      arc() {},
      arcTo() {},
      setLineDash() {},
      fill() {},
      stroke() {},
      ellipse() {},
      measureText(t: string) {
        return {width: t.length * 7};
      },
      fillText() {},
    } as unknown as CanvasRenderingContext2D;

    renderFieldCanvas(ctx, makeField(), makeFusion(), [] as CameraState[], 1000, {
      fusedAgeMs: 15,
      logicalWidth: 900,
      logicalHeight: 500,
    });

    // Background fill uses logical 900x500, not physical 1800x1000
    expect(filledRects[0]).toEqual({w: 900, h: 500});
  });

  it('renders 2D SLAM occupancy costmap cells + robot trail in field mode and local 8m x 8m grid in local_camera mode', () => {
    expect(classifySlamCellRgba(0, true)).toBeNull();
    expect(classifySlamCellRgba(128, true)).toBeNull();
    const freeDark = classifySlamCellRgba(30, true);
    const occDark = classifySlamCellRgba(240, true);
    expect(freeDark).not.toBeNull();
    expect(occDark).not.toBeNull();
    expect(freeDark![1]).toBeGreaterThan(freeDark![0]); // Emerald/cyan free tint
    expect(occDark![0]).toBeGreaterThan(occDark![2]); // Warm amber/red obstacle tint

    const gridField: SlamGridData = {
      version: 3,
      active: true,
      frame_mode: 'field',
      scale_method: 'apriltag',
      scale_confidence: 0.92,
      scale_factor: 1,
      scale_shift: 0,
      origin_x_m: -8.0,
      origin_y_m: -4.0,
      resolution_m: 1.0,
      width: 16,
      height: 8,
      occupied_cells: 2,
      voxel_count: 20,
      integrated_frames: 5,
      trail: [
        [-2.0, 0.0, 0],
        [-1.0, 0.5, 0.2],
        [0.0, 1.0, 0.3],
      ],
      cells: new Uint8Array(16 * 8),
    };
    gridField.cells[2 * 16 + 4] = 25; // Free cell
    gridField.cells[5 * 16 + 10] = 240; // Occupied obstacle cell
    gridField.cells[5 * 16 + 11] = 200; // Occupied obstacle cell

    const mockOff = makeMockCtx(900, 500);
    const fillRectOff = vi.spyOn(mockOff.ctx, 'fillRect');
    renderFieldCanvas(mockOff.ctx, makeField(), makeFusion(), [], 1000, {
      showFieldGraphic: false,
      showSlamCostmap: false,
      slamGrid: gridField,
    });
    const baseFillCount = fillRectOff.mock.calls.length;

    const mockOn = makeMockCtx(900, 500);
    const fillRectOn = vi.spyOn(mockOn.ctx, 'fillRect');
    const strokeOn = vi.spyOn(mockOn.ctx, 'stroke');
    renderFieldCanvas(mockOn.ctx, makeField(), makeFusion(), [], 1000, {
      showFieldGraphic: false,
      showSlamCostmap: true,
      slamGrid: gridField,
    });
    // 3 non-neutral cells rendered via fillRect fallback + trail stroke
    expect(fillRectOn.mock.calls.length).toBe(baseFillCount + 3);
    expect(strokeOn.mock.calls.length).toBeGreaterThan(0);

    // Local camera fallback renders 8m x 8m inset label & cells cleanly
    const gridLocal: SlamGridData = {
      ...gridField,
      frame_mode: 'local_camera',
      origin_x_m: -1.0,
      origin_y_m: -4.0,
      width: 8,
      height: 8,
      trail: [],
      cells: new Uint8Array(64).fill(230, 10, 14),
    };
    const mockLocal = makeMockCtx(900, 500);
    renderFieldCanvas(mockLocal.ctx, makeField(), makeFusion({valid: false}), [], 1000, {
      showFieldGraphic: false,
      showSlamCostmap: true,
      slamGrid: gridLocal,
    });
    expect(mockLocal.texts.some((t) => t.text.includes('LOCAL CAMERA MAP (8m × 8m)'))).toBe(
      true,
    );
  });
});
