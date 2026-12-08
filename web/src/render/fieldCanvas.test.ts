import {describe, expect, it} from 'vitest';
import {computeCovarianceEllipse, renderFieldCanvas} from './fieldCanvas';
import type {CameraState, FieldSpec, FusionState} from '../types';

function makeField(): FieldSpec {
  return {
    name: '2026 FRC Rebuilt Welded',
    length_m: 16.541,
    width_m: 8.069,
    tags: [],
  };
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
