import {describe, expect, it} from 'vitest';
import {applyWpiRotation} from './robotMountCanvas';

describe('WPILib NWU camera mount 3D rotation (Rz(yaw) * Ry(pitch) * Rx(roll))', () => {
  it('maps identity rotation to unchanged axes', () => {
    const fwd = applyWpiRotation({x: 1, y: 0, z: 0}, 0, 0, 0);
    expect(fwd.x).toBeCloseTo(1, 6);
    expect(fwd.y).toBeCloseTo(0, 6);
    expect(fwd.z).toBeCloseTo(0, 6);
  });

  it('tilts optical axis DOWN (-Z) for positive pitch and UP (+Z) for negative pitch', () => {
    const down = applyWpiRotation({x: 1, y: 0, z: 0}, 0, 30, 0);
    expect(down.x).toBeCloseTo(Math.cos(Math.PI / 6), 6);
    expect(down.y).toBeCloseTo(0, 6);
    expect(down.z).toBeCloseTo(-0.5, 6);

    const up = applyWpiRotation({x: 1, y: 0, z: 0}, 0, -30, 0);
    expect(up.z).toBeCloseTo(0.5, 6);
  });

  it('rotates optical axis counter-clockwise (+Y left) for positive yaw', () => {
    const left = applyWpiRotation({x: 1, y: 0, z: 0}, 0, 0, 90);
    expect(left.x).toBeCloseTo(0, 6);
    expect(left.y).toBeCloseTo(1, 6);
    expect(left.z).toBeCloseTo(0, 6);
  });

  it('rotates camera-local +Z up clockwise looking forward (-Y right) for positive roll', () => {
    const rolledUp = applyWpiRotation({x: 0, y: 0, z: 1}, 90, 0, 0);
    expect(rolledUp.x).toBeCloseTo(0, 6);
    expect(rolledUp.y).toBeCloseTo(-1, 6);
    expect(rolledUp.z).toBeCloseTo(0, 6);
  });

  it('preserves unit vector length and orthogonality for combined roll/pitch/yaw', () => {
    const ex = applyWpiRotation({x: 1, y: 0, z: 0}, 15, -22, 35);
    const ey = applyWpiRotation({x: 0, y: 1, z: 0}, 15, -22, 35);
    const ez = applyWpiRotation({x: 0, y: 0, z: 1}, 15, -22, 35);
    expect(Math.hypot(ex.x, ex.y, ex.z)).toBeCloseTo(1, 6);
    expect(Math.hypot(ey.x, ey.y, ey.z)).toBeCloseTo(1, 6);
    expect(Math.hypot(ez.x, ez.y, ez.z)).toBeCloseTo(1, 6);
    expect(ex.x * ey.x + ex.y * ey.y + ex.z * ey.z).toBeCloseTo(0, 6);
    expect(ex.x * ez.x + ex.y * ez.y + ex.z * ez.z).toBeCloseTo(0, 6);
    expect(ey.x * ez.x + ey.y * ez.y + ey.z * ez.z).toBeCloseTo(0, 6);
  });
});
