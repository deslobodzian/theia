import {
  computeContainedVideoRect,
  type ContainedVideoRect,
} from '../components/matchPlaybackHelpers';
import type {MatchOverlayFrame} from '../types';

export interface MatchOverlayOptions {
  enabled: boolean;
  showQuads: boolean;
  showIds: boolean;
  showRejected: boolean;
  showCorners: boolean;
  showObjects: boolean;
}

export const DEFAULT_MATCH_OVERLAY_OPTIONS: MatchOverlayOptions = {
  enabled: true,
  showQuads: true,
  showIds: true,
  showRejected: true,
  showCorners: false,
  showObjects: true,
};

interface PillRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const QUAD_MIN_CORNERS = 4;
const QUAD_LINE_WIDTH_PX = 2.4;
const HALO_LINE_WIDTH_PX = 4.6;
const REJECTED_DASH_PATTERN: readonly number[] = [6, 4];
const CORNER_DOT_RADIUS_PX = 4.5;
const PILL_PAD_X_PX = 6;
const PILL_HEIGHT_PX = 18;
const PILL_RADIUS_PX = 4;
const PILL_MARGIN_PX = 2;
const PILL_QUAD_GAP_PX = 4;
const PILL_STACK_GAP_PX = 3;
const PILL_OVERLAP_PAD_PX = 2;
const NARROW_QUAD_COMPACT_LABEL_PX = 64;
const PILL_LEADER_THRESHOLD_PX = 10;
const PILL_FONT = '700 11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
const CORNER_FONT = '700 9px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
const PERCENT_SCALE = 100;

const COLOR_VALID_MULTI = '#10B981';
const COLOR_VALID_WARN = '#F59E0B';
const COLOR_REJECTED = '#EF4444';
const COLOR_OBJECT = '#0EA5E9';
const COLOR_HALO = 'rgba(5, 8, 15, 0.85)';
const COLOR_PILL_BG = 'rgba(11, 17, 29, 0.9)';
const COLOR_PILL_REJECTED_BG = 'rgba(153, 27, 27, 0.92)';
const COLOR_PILL_TEXT = '#FFFFFF';
const CORNER_COLORS: readonly string[] = ['#F87171', '#34D399', '#60A5FA', '#FBBF24'];

function mapPoint(
  px: number,
  py: number,
  srcW: number,
  srcH: number,
  rect: ContainedVideoRect,
): [number, number] {
  return [
    rect.x + (px / srcW) * rect.w,
    rect.y + (py / srcH) * rect.h,
  ];
}

function rectsOverlap(a: PillRect, b: PillRect, padPx: number): boolean {
  return (
    a.x < b.x + b.w + padPx &&
    a.x + a.w + padPx > b.x &&
    a.y < b.y + b.h + padPx &&
    a.y + a.h + padPx > b.y
  );
}

function drawRoundedPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  cx: number,
  candidateCentersY: readonly number[],
  bgColor: string,
  borderColor: string,
  stageW: number,
  stageH: number,
  placedPills: PillRect[],
  leaderAnchor?: {x: number; y: number},
): PillRect {
  ctx.font = PILL_FONT;
  const textW = ctx.measureText(text).width;
  const w = Math.ceil(textW + PILL_PAD_X_PX * 2);
  const h = PILL_HEIGHT_PX;
  const x = Math.max(
    PILL_MARGIN_PX,
    Math.min(stageW - w - PILL_MARGIN_PX, cx - w * 0.5),
  );
  const clampY = (topY: number) =>
    Math.max(PILL_MARGIN_PX, Math.min(stageH - h - PILL_MARGIN_PX, topY));

  const primaryCenterY = candidateCentersY[0] ?? h * 0.5;
  let y = clampY(primaryCenterY - h * 0.5);

  if (placedPills.length > 0) {
    const step = h + PILL_STACK_GAP_PX;
    const tried: number[] = [];
    for (const cy of candidateCentersY) {
      tried.push(clampY(cy - h * 0.5));
    }
    const baseAbove = candidateCentersY[0] ?? primaryCenterY;
    const baseBelow = candidateCentersY[1] ?? primaryCenterY;
    for (let mult = 1; mult <= 4; mult++) {
      tried.push(clampY(baseAbove - h * 0.5 - mult * step));
      tried.push(clampY(baseBelow - h * 0.5 + mult * step));
    }
    for (const candY of tried) {
      const cand: PillRect = {x, y: candY, w, h};
      if (!placedPills.some((r) => rectsOverlap(cand, r, PILL_OVERLAP_PAD_PX))) {
        y = candY;
        break;
      }
    }
  }

  const placed: PillRect = {x, y, w, h};
  placedPills.push(placed);

  if (leaderAnchor) {
    const pillCenterY = y + h * 0.5;
    if (Math.abs(pillCenterY - primaryCenterY) > PILL_LEADER_THRESHOLD_PX) {
      const edgeY = pillCenterY < leaderAnchor.y ? y + h : y;
      ctx.save();
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(leaderAnchor.x, leaderAnchor.y);
      ctx.lineTo(x + w * 0.5, edgeY);
      ctx.stroke();
      ctx.restore();
    }
  }

  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, PILL_RADIUS_PX);
  } else {
    ctx.rect(x, y, w, h);
  }
  ctx.fillStyle = bgColor;
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = borderColor;
  ctx.stroke();

  ctx.fillStyle = COLOR_PILL_TEXT;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + w * 0.5, y + h * 0.5 + 0.5);
  return placed;
}

/**
 * Pure Canvas 2D renderer for frame-synced match playback detection overlays.
 * Always clears the canvas first so empty frames or disabled overlays never leave
 * stale AprilTag quads or object boxes on top of video playback.
 */
export function renderMatchOverlayCanvas(
  ctx: CanvasRenderingContext2D,
  stageW: number,
  stageH: number,
  frame: MatchOverlayFrame | null,
  options: MatchOverlayOptions,
  videoNaturalW = 0,
  videoNaturalH = 0,
): void {
  if (!Number.isFinite(stageW) || !Number.isFinite(stageH) || stageW <= 0 || stageH <= 0) {
    return;
  }
  ctx.clearRect(0, 0, stageW, stageH);
  if (!options.enabled || !frame) return;

  const srcW = frame.width > 0 ? frame.width : videoNaturalW > 0 ? videoNaturalW : stageW;
  const srcH = frame.height > 0 ? frame.height : videoNaturalH > 0 ? videoNaturalH : stageH;
  if (srcW <= 0 || srcH <= 0) return;

  const aspectW = videoNaturalW > 0 ? videoNaturalW : srcW;
  const aspectH = videoNaturalH > 0 ? videoNaturalH : srcH;
  const rect = computeContainedVideoRect(stageW, stageH, aspectW, aspectH);
  if (rect.w <= 0 || rect.h <= 0) return;

  const placedPills: PillRect[] = [];

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  // 1. Object detection bounding boxes
  if (options.showObjects && frame.objects.length > 0) {
    for (const obj of frame.objects) {
      const [x0, y0] = mapPoint(obj.x_min, obj.y_min, srcW, srcH, rect);
      const [x1, y1] = mapPoint(obj.x_max, obj.y_max, srcW, srcH, rect);
      const bx = Math.min(x0, x1);
      const by = Math.min(y0, y1);
      const bw = Math.abs(x1 - x0);
      const bh = Math.abs(y1 - y0);
      if (bw < 1 || bh < 1) continue;

      ctx.setLineDash([]);
      ctx.strokeStyle = COLOR_HALO;
      ctx.lineWidth = HALO_LINE_WIDTH_PX;
      ctx.strokeRect(bx, by, bw, bh);

      ctx.strokeStyle = COLOR_OBJECT;
      ctx.lineWidth = QUAD_LINE_WIDTH_PX;
      ctx.strokeRect(bx, by, bw, bh);

      const pct = Math.round(obj.confidence * PERCENT_SCALE);
      const label = `${obj.label || `cls ${obj.class_id}`} ${pct}%`;
      const aboveY = by - PILL_HEIGHT_PX * 0.5 - PILL_QUAD_GAP_PX;
      const belowY = by + bh + PILL_HEIGHT_PX * 0.5 + PILL_QUAD_GAP_PX;
      drawRoundedPill(
        ctx,
        label,
        bx + bw * 0.5,
        [aboveY, belowY],
        COLOR_PILL_BG,
        COLOR_OBJECT,
        stageW,
        stageH,
        placedPills,
      );
    }
  }

  // 2. AprilTag quads, corners, IDs & rejected badges
  const warnTrust =
    frame.high_ambiguity_warning ||
    frame.pose_trust === 'high_ambiguity' ||
    frame.pose_trust === 'single_tag_low_trust' ||
    frame.pose_trust === 'single_tag_rejected';

  for (const tag of frame.tags) {
    if (!tag.valid && !options.showRejected) continue;
    if (tag.corners.length < QUAD_MIN_CORNERS) continue;

    const mapped = tag.corners
      .slice(0, QUAD_MIN_CORNERS)
      .map(([cx, cy]) => mapPoint(cx, cy, srcW, srcH, rect));
    const [centerX, centerY] = mapPoint(tag.center[0], tag.center[1], srcW, srcH, rect);
    let minX = mapped[0][0];
    let maxX = mapped[0][0];
    let minY = mapped[0][1];
    let maxY = mapped[0][1];
    for (let i = 1; i < mapped.length; i++) {
      if (mapped[i][0] < minX) minX = mapped[i][0];
      if (mapped[i][0] > maxX) maxX = mapped[i][0];
      if (mapped[i][1] < minY) minY = mapped[i][1];
      if (mapped[i][1] > maxY) maxY = mapped[i][1];
    }
    const quadW = maxX - minX;
    const strokeColor = !tag.valid
      ? COLOR_REJECTED
      : warnTrust
        ? COLOR_VALID_WARN
        : COLOR_VALID_MULTI;

    if (options.showQuads) {
      const trace = () => {
        ctx.beginPath();
        ctx.moveTo(mapped[0][0], mapped[0][1]);
        ctx.lineTo(mapped[1][0], mapped[1][1]);
        ctx.lineTo(mapped[2][0], mapped[2][1]);
        ctx.lineTo(mapped[3][0], mapped[3][1]);
        ctx.closePath();
      };

      ctx.setLineDash(tag.valid ? [] : [...REJECTED_DASH_PATTERN]);
      trace();
      ctx.strokeStyle = COLOR_HALO;
      ctx.lineWidth = HALO_LINE_WIDTH_PX;
      ctx.stroke();

      trace();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = QUAD_LINE_WIDTH_PX;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (options.showCorners) {
      ctx.font = CORNER_FONT;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < mapped.length; i++) {
        const [px, py] = mapped[i];
        ctx.beginPath();
        ctx.arc(px, py, CORNER_DOT_RADIUS_PX, 0, Math.PI * 2);
        ctx.fillStyle = CORNER_COLORS[i % CORNER_COLORS.length];
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = COLOR_HALO;
        ctx.stroke();
        ctx.fillStyle = '#0B111D';
        ctx.fillText(String(i), px, py + 0.5);
      }
    }

    if (options.showIds) {
      const distLabel =
        tag.valid &&
        quadW >= NARROW_QUAD_COMPACT_LABEL_PX &&
        Number.isFinite(tag.distance_m) &&
        tag.distance_m > 0
          ? ` · ${tag.distance_m.toFixed(1)}m`
          : '';
      const aboveY = minY - PILL_HEIGHT_PX * 0.5 - PILL_QUAD_GAP_PX;
      const belowY = maxY + PILL_HEIGHT_PX * 0.5 + PILL_QUAD_GAP_PX;
      const mainPill = drawRoundedPill(
        ctx,
        `#${tag.id}${distLabel}`,
        centerX,
        [aboveY, belowY],
        tag.valid ? COLOR_PILL_BG : COLOR_PILL_REJECTED_BG,
        strokeColor,
        stageW,
        stageH,
        placedPills,
        {x: centerX, y: centerY},
      );
      if (!tag.valid && tag.rejected_reason) {
        const subBelowY = mainPill.y + mainPill.h + PILL_STACK_GAP_PX + PILL_HEIGHT_PX * 0.5;
        const subAboveY = mainPill.y - PILL_STACK_GAP_PX - PILL_HEIGHT_PX * 0.5;
        drawRoundedPill(
          ctx,
          tag.rejected_reason.toUpperCase(),
          centerX,
          [subBelowY, subAboveY],
          COLOR_PILL_REJECTED_BG,
          COLOR_REJECTED,
          stageW,
          stageH,
          placedPills,
        );
      }
    }
  }

  ctx.restore();
}
