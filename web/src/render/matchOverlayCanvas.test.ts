import {describe, expect, it, vi} from 'vitest';
import type {MatchOverlayFrame} from '../types';
import {
  DEFAULT_MATCH_OVERLAY_OPTIONS,
  renderMatchOverlayCanvas,
} from './matchOverlayCanvas';

function makeMockCtx() {
  const calls: Array<{op: string; args: unknown[]}> = [];
  const ctx = {
    save: vi.fn(() => calls.push({op: 'save', args: []})),
    restore: vi.fn(() => calls.push({op: 'restore', args: []})),
    clearRect: vi.fn((...args: number[]) => calls.push({op: 'clearRect', args})),
    beginPath: vi.fn(() => calls.push({op: 'beginPath', args: []})),
    closePath: vi.fn(() => calls.push({op: 'closePath', args: []})),
    moveTo: vi.fn((...args: number[]) => calls.push({op: 'moveTo', args})),
    lineTo: vi.fn((...args: number[]) => calls.push({op: 'lineTo', args})),
    arc: vi.fn((...args: unknown[]) => calls.push({op: 'arc', args})),
    rect: vi.fn((...args: number[]) => calls.push({op: 'rect', args})),
    roundRect: vi.fn((...args: unknown[]) => calls.push({op: 'roundRect', args})),
    stroke: vi.fn(() => calls.push({op: 'stroke', args: []})),
    fill: vi.fn(() => calls.push({op: 'fill', args: []})),
    strokeRect: vi.fn((...args: number[]) => calls.push({op: 'strokeRect', args})),
    setLineDash: vi.fn((dash: number[]) => calls.push({op: 'setLineDash', args: [dash]})),
    fillText: vi.fn((text: string, x: number, y: number) =>
      calls.push({op: 'fillText', args: [text, x, y]}),
    ),
    measureText: vi.fn((text: string) => ({width: text.length * 7})),
    strokeStyle: '',
    fillStyle: '',
    lineWidth: 1,
    lineJoin: 'miter',
    lineCap: 'butt',
    font: '',
    textAlign: 'start',
    textBaseline: 'alphabetic',
  };
  return {ctx: ctx as unknown as CanvasRenderingContext2D, calls};
}

const SAMPLE_FRAME: MatchOverlayFrame = {
  t_s: 12.4,
  width: 640,
  height: 480,
  pose_trust: 'multi_tag',
  high_ambiguity_warning: false,
  tags: [
    {
      id: 7,
      corners: [
        [100, 100],
        [200, 100],
        [200, 200],
        [100, 200],
      ],
      center: [150, 150],
      valid: true,
      rejected_reason: '',
      decision_margin: 80,
      distance_m: 2.5,
      reproj_error_px: 0.25,
    },
    {
      id: 42,
      corners: [
        [400, 120],
        [480, 120],
        [480, 200],
        [400, 200],
      ],
      center: [440, 160],
      valid: false,
      rejected_reason: 'not_in_layout',
      decision_margin: 15,
      distance_m: 4.1,
      reproj_error_px: 1.9,
    },
  ],
  objects: [
    {
      label: 'coral',
      class_id: 0,
      confidence: 0.92,
      x_min: 320,
      y_min: 240,
      x_max: 480,
      y_max: 360,
    },
  ],
};

describe('renderMatchOverlayCanvas', () => {
  it('always clears the canvas even when overlays are disabled or frame is null', () => {
    const m1 = makeMockCtx();
    renderMatchOverlayCanvas(m1.ctx, 800, 450, SAMPLE_FRAME, {
      ...DEFAULT_MATCH_OVERLAY_OPTIONS,
      enabled: false,
    });
    expect(m1.calls).toEqual([{op: 'clearRect', args: [0, 0, 800, 450]}]);

    const m2 = makeMockCtx();
    renderMatchOverlayCanvas(m2.ctx, 800, 450, null, DEFAULT_MATCH_OVERLAY_OPTIONS);
    expect(m2.calls).toEqual([{op: 'clearRect', args: [0, 0, 800, 450]}]);
  });

  it('draws quads, rejected dashed quads + reasons, object boxes, and corner indices mapped into contained video rect', () => {
    // 4:3 frame (640x480) inside 16:9 stage (800x450) -> pillarboxed to w=600, h=450, x=100, y=0
    const m = makeMockCtx();
    renderMatchOverlayCanvas(
      m.ctx,
      800,
      450,
      SAMPLE_FRAME,
      {...DEFAULT_MATCH_OVERLAY_OPTIONS, showCorners: true},
      640,
      480,
    );

    expect(m.calls[0]).toEqual({op: 'clearRect', args: [0, 0, 800, 450]});

    // Object bbox [320..480, 240..360] maps to x=100+(320/640)*600=400, w=150, y=225, h=112.5
    const rectCalls = m.calls.filter((c) => c.op === 'strokeRect');
    expect(rectCalls.length).toBeGreaterThanOrEqual(2);
    expect(rectCalls[0].args).toEqual([400, 225, 150, 112.5]);

    // Dashed line pattern applied for rejected tag
    expect(
      m.calls.some(
        (c) => c.op === 'setLineDash' && Array.isArray(c.args[0]) && c.args[0].length === 2,
      ),
    ).toBe(true);

    // Drawn labels include object confidence, valid tag ID + distance, rejected tag ID + reason, and corner indices 0..3
    const texts = m.calls.filter((c) => c.op === 'fillText').map((c) => String(c.args[0]));
    expect(texts).toContain('coral 92%');
    expect(texts).toContain('#7 · 2.5m');
    expect(texts).toContain('#42');
    expect(texts).toContain('NOT_IN_LAYOUT');
    expect(texts).toContain('0');
    expect(texts).toContain('3');

    // Hiding rejected & objects omits them cleanly
    const filtered = makeMockCtx();
    renderMatchOverlayCanvas(filtered.ctx, 800, 450, SAMPLE_FRAME, {
      ...DEFAULT_MATCH_OVERLAY_OPTIONS,
      showRejected: false,
      showObjects: false,
    });
    const filteredTexts = filtered.calls
      .filter((c) => c.op === 'fillText')
      .map((c) => String(c.args[0]));
    expect(filteredTexts).toContain('#7 · 2.5m');
    expect(filteredTexts).not.toContain('#42');
    expect(filteredTexts).not.toContain('coral 92%');
  });

  it('prevents adjacent paired AprilTag pills (#9 and #10) from overlapping each other or covering tag centers', () => {
    const adjacentFrame: MatchOverlayFrame = {
      t_s: 2.0,
      width: 640,
      height: 360,
      pose_trust: 'multi_tag',
      high_ambiguity_warning: false,
      tags: [
        {
          id: 9,
          corners: [
            [260, 150],
            [305, 150],
            [305, 195],
            [260, 195],
          ],
          center: [282.5, 172.5],
          valid: true,
          rejected_reason: '',
          decision_margin: 85,
          distance_m: 1.6,
          reproj_error_px: 0.25,
        },
        {
          id: 10,
          corners: [
            [312, 150],
            [357, 150],
            [357, 195],
            [312, 195],
          ],
          center: [334.5, 172.5],
          valid: true,
          rejected_reason: '',
          decision_margin: 82,
          distance_m: 1.5,
          reproj_error_px: 0.26,
        },
      ],
      objects: [],
    };

    const m = makeMockCtx();
    renderMatchOverlayCanvas(m.ctx, 480, 270, adjacentFrame, DEFAULT_MATCH_OVERLAY_OPTIONS, 640, 360);

    const pills = m.calls
      .filter((c) => c.op === 'roundRect')
      .map((c) => ({
        x: Number(c.args[0]),
        y: Number(c.args[1]),
        w: Number(c.args[2]),
        h: Number(c.args[3]),
      }));
    expect(pills).toHaveLength(2);
    const [p1, p2] = pills;
    const overlapX = p1.x < p2.x + p2.w && p1.x + p1.w > p2.x;
    const overlapY = p1.y < p2.y + p2.h && p1.y + p1.h > p2.y;
    expect(overlapX && overlapY).toBe(false);

    // Neither pill sits over the mapped quad center y = (172.5 / 360) * 270 = 129.375
    const centerY = (172.5 / 360) * 270;
    for (const p of pills) {
      expect(centerY < p.y || centerY > p.y + p.h).toBe(true);
    }
  });
});
