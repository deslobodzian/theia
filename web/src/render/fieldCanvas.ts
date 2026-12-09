import {
  DEFAULT_FIELD_LENGTH_M,
  DEFAULT_FIELD_WIDTH_M,
  getCameraVisualIdentity,
  STALE_FRAME_THRESHOLD_MS,
  type CameraMarkerShape,
  type CameraState,
  type FieldSpec,
  type FusionState,
  type PerCameraPose,
  type Pose2d,
} from '../types';

export interface FieldRenderOptions {
  selectedCameraKey?: string | null;
  selectedTagId?: number | null;
  theme?: 'light' | 'dark';
  showSightlines?: boolean;
  showCovariance?: boolean;
  showCameraPoses?: boolean;
  truth?: Pose2d | null;
  /** Live monotonic fused pose age in ms; triggers staleness veil above staleThresholdMs. */
  fusedAgeMs?: number;
  /** Threshold in ms before a valid fused pose is veiled as stale (default 500). */
  staleThresholdMs?: number;
}

export interface CovarianceEllipseGeometry {
  rxMeters: number;
  ryMeters: number;
  rxPx: number;
  ryPx: number;
  rotationCanvasRad: number;
}

// 3-sigma confidence ellipse scale and minimum visible canvas pixel radius.
const COVARIANCE_SIGMA_SCALE = 3;
const MIN_COVARIANCE_RADIUS_PX = 2;

// Field map layout margins, grid spacing, and marker/callout pixel dimensions.
const DEFAULT_PILL_OVERLAP_PAD_PX = 4;
const PILL_EDGE_MARGIN_PX = 6;
const PILL_STACK_GAP_PX = 5;
const FIELD_MARGIN_TOP_ALERT_PX = 44;
const FIELD_MARGIN_TOP_NORMAL_PX = 26;
const FIELD_MARGIN_BOTTOM_PX = 46;
const FIELD_MARGIN_LEFT_PX = 40;
const FIELD_MARGIN_RIGHT_PX = 24;
const MIN_FIELD_DRAW_WIDTH_PX = 80;
const MIN_FIELD_DRAW_HEIGHT_PX = 60;
const FIELD_GRID_STEP_M = 2;
const FIELD_GRID_EPSILON_M = 0.001;
const TAG_NORMAL_LENGTH_M = 0.34;
const MIN_TAG_NORMAL_PX = 8;
const TRUTH_ROBOT_SIDE_M = 0.72;
const MIN_TRUTH_ROBOT_SIDE_PX = 14;
const FUSED_ROBOT_SIDE_M = 0.78;
const MIN_FUSED_ROBOT_SIDE_PX = 16;
const FUSED_CALLOUT_OFFSET_M = 0.62;
const MIN_FUSED_CALLOUT_OFFSET_PX = 28;
const CAMERA_HEADING_STEM_PX = 17;
const CAMERA_LABEL_BASE_OFFSET_PX = 18;
const CAMERA_LABEL_STAGGER_SLOTS = 3;
const CAMERA_LABEL_STAGGER_STEP_PX = 18;
const DISAGREEMENT_ENDCAP_RADIUS_PX = 12;
const DISAGREEMENT_CHIP_OFFSET_Y_PX = 24;
const DISAGREEMENT_BANNER_Y_PX = 16;
const ORIGIN_ARROW_SCALE_M = 0.75;
const MIN_ORIGIN_ARROW_PX = 20;
const MAX_ORIGIN_ARROW_PX = 34;
const FOOTER_BASELINE_OFFSET_PX = 13;
const FOOTER_LEGEND_MIN_CANVAS_WIDTH_PX = 480;

export function computeCovarianceEllipse(
  fusion: Pick<FusionState, 'x_std_m' | 'y_std_m' | 'cov_xy_m2'>,
  pxPerMeter: number,
): CovarianceEllipseGeometry {
  const sx = Math.max(0, Number.isFinite(fusion.x_std_m) ? fusion.x_std_m : 0);
  const sy = Math.max(0, Number.isFinite(fusion.y_std_m) ? fusion.y_std_m : 0);
  const cxy =
    typeof fusion.cov_xy_m2 === 'number' && Number.isFinite(fusion.cov_xy_m2)
      ? fusion.cov_xy_m2
      : 0;
  const cxx = sx * sx;
  const cyy = sy * sy;
  const trace = cxx + cyy;
  const diff = cxx - cyy;
  const disc = Math.hypot(diff, 2 * cxy);
  const lambda1 = Math.max(0, (trace + disc) * 0.5);
  const lambda2 = Math.max(0, (trace - disc) * 0.5);
  const rxMeters = COVARIANCE_SIGMA_SCALE * Math.sqrt(lambda1);
  const ryMeters = COVARIANCE_SIGMA_SCALE * Math.sqrt(lambda2);
  const rotationCanvasRad =
    cxy === 0 && cxx >= cyy ? 0 : -0.5 * Math.atan2(2 * cxy, diff);
  return {
    rxMeters,
    ryMeters,
    rxPx: Math.max(MIN_COVARIANCE_RADIUS_PX, rxMeters * pxPerMeter),
    ryPx: Math.max(MIN_COVARIANCE_RADIUS_PX, ryMeters * pxPerMeter),
    rotationCanvasRad,
  };
}

interface FieldPalette {
  bg: string;
  floor: string;
  border: string;
  grid: string;
  centerLine: string;
  inkPrimary: string;
  inkSecondary: string;
  blueAccent: string;
  redAccent: string;
  okColor: string;
  cautionColor: string;
  faultColor: string;
  tagUnseenFill: string;
  tagUnseenStroke: string;
  tagUnseenText: string;
  fusedFill: string;
  fusedStroke: string;
  covFill: string;
  covStroke: string;
  pillBg: string;
  pillBorder: string;
  truthStroke: string;
}

const LIGHT_PALETTE: FieldPalette = {
  bg: '#F4F5F7',
  floor: '#FFFFFF',
  border: '#94A3B8',
  grid: '#E2E8F0',
  centerLine: '#CBD2DA',
  inkPrimary: '#11161D',
  inkSecondary: '#4B5563',
  blueAccent: '#005FCC',
  redAccent: '#C81E3A',
  okColor: '#0A7A59',
  cautionColor: '#B45309',
  faultColor: '#C81E3A',
  tagUnseenFill: '#E2E8F0',
  tagUnseenStroke: '#94A3B8',
  tagUnseenText: '#64748B',
  fusedFill: 'rgba(17, 22, 29, 0.14)',
  fusedStroke: '#11161D',
  covFill: 'rgba(10, 122, 89, 0.12)',
  covStroke: '#0A7A59',
  pillBg: 'rgba(255, 255, 255, 0.94)',
  pillBorder: '#CBD2DA',
  truthStroke: '#64748B',
};

const DARK_PALETTE: FieldPalette = {
  bg: '#0E1319',
  floor: '#151C24',
  border: '#3B4C61',
  grid: '#1F2A37',
  centerLine: '#334155',
  inkPrimary: '#E9EEF4',
  inkSecondary: '#98A6B8',
  blueAccent: '#60A5FA',
  redAccent: '#F87171',
  okColor: '#2DD4A8',
  cautionColor: '#F59E0B',
  faultColor: '#F87171',
  tagUnseenFill: '#1F2A37',
  tagUnseenStroke: '#475569',
  tagUnseenText: '#64748B',
  fusedFill: 'rgba(233, 238, 244, 0.16)',
  fusedStroke: '#E9EEF4',
  covFill: 'rgba(45, 212, 168, 0.14)',
  covStroke: '#2DD4A8',
  pillBg: 'rgba(14, 19, 25, 0.92)',
  pillBorder: '#2A3646',
  truthStroke: '#98A6B8',
};

const MONO_FONT = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
const SANS_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.arcTo(x + w, y, x + w, y + rad, rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.arcTo(x + w, y + h, x + w - rad, y + h, rad);
  ctx.lineTo(x + rad, y + h);
  ctx.arcTo(x, y + h, x, y + h - rad, rad);
  ctx.lineTo(x, y + rad);
  ctx.arcTo(x, y, x + rad, y, rad);
  ctx.closePath();
}

function drawMarkerShape(
  ctx: CanvasRenderingContext2D,
  shape: CameraMarkerShape,
  x: number,
  y: number,
  radius: number,
): void {
  ctx.beginPath();
  switch (shape) {
    case 'circle':
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      break;
    case 'triangle':
      ctx.moveTo(x, y - radius * 1.15);
      ctx.lineTo(x + radius * 1.05, y + radius * 0.85);
      ctx.lineTo(x - radius * 1.05, y + radius * 0.85);
      ctx.closePath();
      break;
    case 'square':
      ctx.rect(x - radius * 0.9, y - radius * 0.9, radius * 1.8, radius * 1.8);
      break;
    case 'diamond':
      ctx.moveTo(x, y - radius * 1.15);
      ctx.lineTo(x + radius * 1.15, y);
      ctx.lineTo(x, y + radius * 1.15);
      ctx.lineTo(x - radius * 1.15, y);
      ctx.closePath();
      break;
  }
}

interface PillRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function pillRectsOverlap(a: PillRect, b: PillRect, pad = DEFAULT_PILL_OVERLAP_PAD_PX): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

function drawLabelPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  cx: number,
  cy: number,
  bg: string,
  fg: string,
  border: string,
  fontSize: number,
  fontFamily: string,
  maxW: number,
  maxH: number,
  placedRects?: PillRect[],
  minTopY = PILL_EDGE_MARGIN_PX,
  maxBottomY = maxH - PILL_EDGE_MARGIN_PX,
): PillRect {
  ctx.font = `700 ${fontSize}px ${fontFamily}`;
  const m = ctx.measureText(text);
  const padX = 6;
  const padY = 3;
  const w = Math.ceil(m.width + padX * 2);
  const h = Math.ceil(fontSize + padY * 2);
  const rx = Math.max(
    PILL_EDGE_MARGIN_PX,
    Math.min(maxW - w - PILL_EDGE_MARGIN_PX, cx - w * 0.5),
  );
  const clampY = (y: number) =>
    Math.max(minTopY, Math.min(maxBottomY - h, y));
  let ry = clampY(cy - h * 0.5);

  if (placedRects && placedRects.length > 0) {
    const step = h + PILL_STACK_GAP_PX;
    const offsets = [0, step, -step, 2 * step, -2 * step, 3 * step, -3 * step, 4 * step, -4 * step];
    for (const dy of offsets) {
      const candY = clampY(cy - h * 0.5 + dy);
      const cand: PillRect = {x: rx, y: candY, w, h};
      if (!placedRects.some((r) => pillRectsOverlap(cand, r, DEFAULT_PILL_OVERLAP_PAD_PX))) {
        ry = candY;
        break;
      }
    }
  }

  const placed: PillRect = {x: rx, y: ry, w, h};
  if (placedRects) {
    placedRects.push(placed);
  }

  drawRoundedRect(ctx, rx, ry, w, h, 4);
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 1.25;
  ctx.stroke();

  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, rx + w * 0.5, ry + h * 0.5 + 0.5);
  return placed;
}

function findDisagreeingPair(
  poses: PerCameraPose[],
): [PerCameraPose, PerCameraPose] | null {
  const active = poses.filter((p) => p.valid && p.included_in_fusion);
  if (active.length < 2) return null;
  let best: [PerCameraPose, PerCameraPose] = [active[0], active[1]];
  let bestDist = -1;
  for (let i = 0; i < active.length; i++) {
    for (let j = i + 1; j < active.length; j++) {
      const d = Math.hypot(
        active[i].pose_2d.x_m - active[j].pose_2d.x_m,
        active[i].pose_2d.y_m - active[j].pose_2d.y_m,
      );
      if (d > bestDist) {
        bestDist = d;
        best = [active[i], active[j]];
      }
    }
  }
  return best;
}

/**
 * Pure Canvas 2D top-down WPILib field & multi-camera pose fusion renderer.
 * Draws field perimeter, explicit WPILib Blue origin axes, seen/unseen field tags,
 * per-camera sightlines, distinct color+shape+label per-camera pose estimates,
 * fused pose with contributing cameras, and bold disagreement callout when cameras disagree.
 */
export function renderFieldCanvas(
  ctx: CanvasRenderingContext2D,
  field: FieldSpec | null | undefined,
  fusion: FusionState | null | undefined,
  cameras: readonly CameraState[],
  _nowMs: number,
  options: FieldRenderOptions = {},
): void {
  const cw = ctx.canvas.width;
  const ch = ctx.canvas.height;
  if (cw <= 0 || ch <= 0) return;

  const isDark = options.theme === 'dark';
  const pal = isDark ? DARK_PALETTE : LIGHT_PALETTE;
  const showSightlines = options.showSightlines ?? true;
  const showCovariance = options.showCovariance ?? true;
  const showCameraPoses = options.showCameraPoses ?? true;

  // Flat matte background
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, cw, ch);

  const fieldLen = field?.length_m ?? DEFAULT_FIELD_LENGTH_M;
  const fieldWid = field?.width_m ?? DEFAULT_FIELD_WIDTH_M;

  // Margins reserve space for top alert banner, axis ticks, and bottom origin/legend bar
  const marginTop = fusion?.disagreement_alert
    ? FIELD_MARGIN_TOP_ALERT_PX
    : FIELD_MARGIN_TOP_NORMAL_PX;
  const marginBottom = FIELD_MARGIN_BOTTOM_PX;
  const marginLeft = FIELD_MARGIN_LEFT_PX;
  const marginRight = FIELD_MARGIN_RIGHT_PX;
  const availW = Math.max(MIN_FIELD_DRAW_WIDTH_PX, cw - marginLeft - marginRight);
  const availH = Math.max(MIN_FIELD_DRAW_HEIGHT_PX, ch - marginTop - marginBottom);

  const pxPerMeter = Math.min(availW / fieldLen, availH / fieldWid);
  const drawW = fieldLen * pxPerMeter;
  const drawH = fieldWid * pxPerMeter;
  const originX = marginLeft + (availW - drawW) * 0.5;
  const originY = marginTop + (availH - drawH) * 0.5 + drawH; // y=0 at bottom-left!

  // Map WPILib field (x right, y up) -> Canvas (x right, y down)
  const fx = (xM: number) => originX + xM * pxPerMeter;
  const fy = (yM: number) => originY - yM * pxPerMeter;

  // 1. Field floor & perimeter
  ctx.save();
  ctx.fillStyle = pal.floor;
  ctx.fillRect(originX, originY - drawH, drawW, drawH);

  // Metric 2m grid + ticks
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.font = `500 10px ${MONO_FONT}`;
  ctx.fillStyle = pal.inkSecondary;

  for (let gx = 0; gx <= fieldLen + FIELD_GRID_EPSILON_M; gx += FIELD_GRID_STEP_M) {
    const x = fx(gx);
    ctx.beginPath();
    ctx.moveTo(x, fy(0));
    ctx.lineTo(x, fy(fieldWid));
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(`${gx}m`, x, originY + 5);
  }
  for (let gy = 0; gy <= fieldWid + FIELD_GRID_EPSILON_M; gy += FIELD_GRID_STEP_M) {
    const y = fy(gy);
    ctx.beginPath();
    ctx.moveTo(fx(0), y);
    ctx.lineTo(fx(fieldLen), y);
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${gy}m`, originX - 6, y);
  }

  // Centerline
  ctx.strokeStyle = pal.centerLine;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(fx(fieldLen * 0.5), fy(0));
  ctx.lineTo(fx(fieldLen * 0.5), fy(fieldWid));
  ctx.stroke();
  ctx.setLineDash([]);

  // Field outer boundary + Blue (left) / Red (right) alliance wall accent lines
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(originX, originY - drawH, drawW, drawH);

  ctx.strokeStyle = pal.blueAccent;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(originX, originY);
  ctx.lineTo(originX, originY - drawH);
  ctx.stroke();

  ctx.strokeStyle = pal.redAccent;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(originX + drawW, originY);
  ctx.lineTo(originX + drawW, originY - drawH);
  ctx.stroke();

  // Alliance labels at top corners
  ctx.font = `700 10px ${MONO_FONT}`;
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'left';
  ctx.fillStyle = pal.blueAccent;
  ctx.fillText('BLUE ALLIANCE (X = 0 m)', originX + 4, originY - drawH - 4);
  ctx.textAlign = 'right';
  ctx.fillStyle = pal.redAccent;
  ctx.fillText(
    `RED ALLIANCE (X = ${fieldLen.toFixed(1)} m)`,
    originX + drawW - 4,
    originY - drawH - 4,
  );
  ctx.restore();

  // Map camera stable_key -> index/color/shape
  const camIndexByKey = new Map<string, number>();
  cameras.forEach((c, idx) => camIndexByKey.set(c.stable_key, idx));

  // Build seen tag sets per camera
  const seenTagIds = new Set<number>();
  const camSeenTags = new Map<string, Set<number>>();
  for (const cam of cameras) {
    if (!cam.enabled || cam.os_fault !== 'none' || cam.status === 'disconnected') continue;
    const res = cam.latest_result;
    if (!res) continue;
    const set = new Set<number>();
    for (const tag of res.tags) {
      if (tag.valid && tag.in_layout !== false) {
        seenTagIds.add(tag.tag_id);
        set.add(tag.tag_id);
      }
    }
    camSeenTags.set(cam.stable_key, set);
  }

  const perCamPoses = fusion?.per_camera_poses ?? [];
  const fieldTags = field?.tags ?? [];
  const fieldTagById = new Map(fieldTags.map((t) => [t.id, t]));

  // 2. Sightlines from each seeing camera's pose estimate (or fused pose) to seen tags
  if (showSightlines) {
    ctx.save();
    for (let i = 0; i < perCamPoses.length; i++) {
      const pcp = perCamPoses[i];
      const seen = camSeenTags.get(pcp.stable_key);
      if (!seen || seen.size === 0) continue;
      const srcPose = pcp.valid ? pcp.pose_2d : fusion?.valid ? fusion.pose_2d : null;
      if (!srcPose) continue;
      const idx = camIndexByKey.get(pcp.stable_key) ?? i;
      const idStyle = getCameraVisualIdentity(idx);
      const color = isDark ? idStyle.colorDark : idStyle.colorLight;

      for (const tagId of seen) {
        const ft = fieldTagById.get(tagId);
        if (!ft) continue;
        const isSel = options.selectedTagId === tagId;
        ctx.strokeStyle = color;
        ctx.globalAlpha = isSel ? 0.95 : 0.42;
        ctx.lineWidth = isSel ? 2.5 : 1.35;
        ctx.setLineDash(pcp.included_in_fusion ? [] : [4, 4]);
        ctx.beginPath();
        ctx.moveTo(fx(srcPose.x_m), fy(srcPose.y_m));
        ctx.lineTo(fx(ft.x_m), fy(ft.y_m));
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // 3. Field AprilTags (dimmed unseen vs bright seen + ID)
  ctx.save();
  for (const ft of fieldTags) {
    const seen = seenTagIds.has(ft.id);
    const isSel = options.selectedTagId === ft.id;
    const tx = fx(ft.x_m);
    const ty = fy(ft.y_m);
    const normalLenPx = Math.max(MIN_TAG_NORMAL_PX, TAG_NORMAL_LENGTH_M * pxPerMeter);
    const nx = Math.cos(ft.yaw_rad) * normalLenPx;
    const ny = -Math.sin(ft.yaw_rad) * normalLenPx;

    // Tag facing normal line
    ctx.strokeStyle = isSel
      ? pal.blueAccent
      : seen
        ? pal.okColor
        : pal.tagUnseenStroke;
    ctx.lineWidth = seen || isSel ? 2.2 : 1.1;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx + nx, ty + ny);
    ctx.stroke();

    // Tag dot
    const r = isSel ? 6.5 : seen ? 5.2 : 3.2;
    ctx.beginPath();
    ctx.arc(tx, ty, r, 0, Math.PI * 2);
    ctx.fillStyle = isSel
      ? pal.blueAccent
      : seen
        ? pal.okColor
        : pal.tagUnseenFill;
    ctx.fill();
    ctx.strokeStyle = seen || isSel ? pal.floor : pal.tagUnseenStroke;
    ctx.lineWidth = seen || isSel ? 1.5 : 1;
    ctx.stroke();

    // Tag ID label
    ctx.font = `${seen || isSel ? '700 11px' : '500 9px'} ${MONO_FONT}`;
    ctx.fillStyle = isSel
      ? pal.blueAccent
      : seen
        ? pal.inkPrimary
        : pal.tagUnseenText;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(String(ft.id), tx, ty - r - 2);
  }
  ctx.restore();

  // 4. Optional ground-truth robot ghost (replay/demo mode)
  const truth = options.truth ?? fusion?.truth ?? null;
  if (truth) {
    ctx.save();
    ctx.translate(fx(truth.x_m), fy(truth.y_m));
    ctx.rotate(-truth.yaw_rad);
    const side = Math.max(MIN_TRUTH_ROBOT_SIDE_PX, TRUTH_ROBOT_SIDE_M * pxPerMeter);
    ctx.strokeStyle = pal.truthStroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(-side * 0.5, -side * 0.5, side, side);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(side * 0.65, 0);
    ctx.stroke();
    ctx.restore();
  }

  // Track placed callout pill rects so FUSED, camera labels, and disagreement chip never overlap.
  const placedPills: PillRect[] = [];
  const labelMinY = marginTop + 4;
  const labelMaxY = ch - 26;

  // 5. Fused Pose + Unclamped Rotated 3-sigma Covariance Ellipse
  const staleThreshold = options.staleThresholdMs ?? STALE_FRAME_THRESHOLD_MS;
  const isFusedStale = Boolean(
    fusion?.valid &&
      options.fusedAgeMs !== undefined &&
      options.fusedAgeMs > staleThreshold,
  );

  if (fusion?.valid) {
    const rx = fx(fusion.pose_2d.x_m);
    const ry = fy(fusion.pose_2d.y_m);

    if (showCovariance) {
      const cov = computeCovarianceEllipse(fusion, pxPerMeter);
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(
        rx,
        ry,
        cov.rxPx,
        cov.ryPx,
        cov.rotationCanvasRad,
        0,
        Math.PI * 2,
      );
      ctx.fillStyle =
        fusion.disagreement_alert || isFusedStale
          ? 'rgba(200, 30, 58, 0.14)'
          : pal.covFill;
      ctx.fill();
      ctx.strokeStyle =
        fusion.disagreement_alert || isFusedStale
          ? pal.faultColor
          : pal.covStroke;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }

    // Fused robot chassis + heading chevron
    ctx.save();
    ctx.translate(rx, ry);
    ctx.rotate(-fusion.pose_2d.yaw_rad);
    const side = Math.max(MIN_FUSED_ROBOT_SIDE_PX, FUSED_ROBOT_SIDE_M * pxPerMeter);
    drawRoundedRect(ctx, -side * 0.5, -side * 0.5, side, side, 4);
    ctx.fillStyle = pal.fusedFill;
    ctx.fill();
    ctx.strokeStyle =
      fusion.disagreement_alert || isFusedStale
        ? pal.faultColor
        : pal.fusedStroke;
    ctx.lineWidth = 2.4;
    if (isFusedStale) {
      ctx.setLineDash([5, 3]);
    }
    ctx.stroke();

    // Forward chevron pointing +X
    ctx.beginPath();
    ctx.moveTo(side * 0.58, 0);
    ctx.lineTo(side * 0.14, -side * 0.25);
    ctx.lineTo(side * 0.14, side * 0.25);
    ctx.closePath();
    ctx.fillStyle =
      fusion.disagreement_alert || isFusedStale
        ? pal.faultColor
        : pal.fusedStroke;
    ctx.fill();
    ctx.restore();

    // Fused pose contributing-cameras callout
    const contribLabel =
      fusion.contributing_cameras.length > 0
        ? `FUSED: ${fusion.contributing_cameras.join(' + ')}`
        : 'FUSED POSE';
    drawLabelPill(
      ctx,
      contribLabel,
      rx,
      ry - Math.max(MIN_FUSED_CALLOUT_OFFSET_PX, FUSED_CALLOUT_OFFSET_M * pxPerMeter),
      pal.pillBg,
      pal.inkPrimary,
      fusion.disagreement_alert || isFusedStale
        ? pal.faultColor
        : pal.fusedStroke,
      11,
      MONO_FONT,
      cw,
      ch,
      placedPills,
      labelMinY,
      labelMaxY,
    );
  } else {
    drawLabelPill(
      ctx,
      'NO VALID FUSED POSE',
      originX + drawW * 0.5,
      originY - drawH * 0.5,
      isDark ? 'rgba(200, 30, 58, 0.90)' : '#C81E3A',
      '#FFFFFF',
      '#FFFFFF',
      12,
      MONO_FONT,
      cw,
      ch,
      placedPills,
      labelMinY,
      labelMaxY,
    );
  }

  // 6. Per-Camera Individual Pose Estimates (distinct color + distinct shape + label)
  if (showCameraPoses && perCamPoses.length > 0) {
    ctx.save();
    for (let i = 0; i < perCamPoses.length; i++) {
      const pcp = perCamPoses[i];
      if (!pcp.valid) continue;
      const idx = camIndexByKey.get(pcp.stable_key) ?? i;
      const style = getCameraVisualIdentity(idx);
      const color = isDark ? style.colorDark : style.colorLight;
      const px = fx(pcp.pose_2d.x_m);
      const py = fy(pcp.pose_2d.y_m);
      const isSelected = options.selectedCameraKey === pcp.stable_key;
      const r = isSelected ? 8.5 : 7;

      // Heading stem
      const hLen = CAMERA_HEADING_STEM_PX;
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 2.6 : 2;
      ctx.setLineDash(pcp.included_in_fusion ? [] : [3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(
        px + Math.cos(pcp.pose_2d.yaw_rad) * hLen,
        py - Math.sin(pcp.pose_2d.yaw_rad) * hLen,
      );
      ctx.stroke();
      ctx.setLineDash([]);

      // Distinct marker shape
      drawMarkerShape(ctx, style.shape, px, py, r);
      ctx.fillStyle = pcp.included_in_fusion ? color : pal.floor;
      ctx.fill();
      ctx.strokeStyle = pcp.included_in_fusion ? pal.floor : color;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Offset camera text label vertically per index + collision avoidance
      const yOffset =
        CAMERA_LABEL_BASE_OFFSET_PX +
        (idx % CAMERA_LABEL_STAGGER_SLOTS) * CAMERA_LABEL_STAGGER_STEP_PX;
      const text = pcp.included_in_fusion ? pcp.name : `${pcp.name} (excl)`;
      drawLabelPill(
        ctx,
        text,
        px,
        py + yOffset,
        pal.pillBg,
        color,
        color,
        10,
        MONO_FONT,
        cw,
        ch,
        placedPills,
        labelMinY,
        labelMaxY,
      );
    }
    ctx.restore();
  }

  // 7. Bold Disagreement Line & High-Contrast Callout when cameras disagree
  if (fusion?.disagreement_alert) {
    const pair = findDisagreeingPair(perCamPoses);
    if (pair) {
      const [a, b] = pair;
      const ax = fx(a.pose_2d.x_m);
      const ay = fy(a.pose_2d.y_m);
      const bx = fx(b.pose_2d.x_m);
      const by = fy(b.pose_2d.y_m);

      ctx.save();
      ctx.strokeStyle = pal.faultColor;
      ctx.lineWidth = 3.2;
      ctx.setLineDash([8, 4]);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.setLineDash([]);

      // Endcap warning rings
      for (const [ex, ey] of [
        [ax, ay],
        [bx, by],
      ]) {
        ctx.beginPath();
        ctx.arc(ex, ey, DISAGREEMENT_ENDCAP_RADIUS_PX, 0, Math.PI * 2);
        ctx.strokeStyle = pal.faultColor;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }

      // Midpoint distance chip offset BELOW midpoint and collision-checked against FUSED & camera labels
      const mx = (ax + bx) * 0.5;
      const midY = (ay + by) * 0.5;
      const placedChip = drawLabelPill(
        ctx,
        `Δ ${fusion.max_disagreement_m.toFixed(2)} m / ${fusion.max_disagreement_deg.toFixed(1)}°`,
        mx,
        midY + DISAGREEMENT_CHIP_OFFSET_Y_PX,
        pal.faultColor,
        '#FFFFFF',
        '#FFFFFF',
        11,
        MONO_FONT,
        cw,
        ch,
        placedPills,
        labelMinY,
        labelMaxY,
      );
      // Leader tick connecting disagreement midpoint to the chip
      const chipEdgeY =
        placedChip.y + placedChip.h * 0.5 > midY
          ? placedChip.y
          : placedChip.y + placedChip.h;
      ctx.strokeStyle = pal.faultColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(mx, midY);
      ctx.lineTo(placedChip.x + placedChip.w * 0.5, chipEdgeY);
      ctx.stroke();
      ctx.restore();
    }

    // Top-center unmistakable disagreement callout banner
    const bannerText = `POSE DISAGREEMENT: ${fusion.max_disagreement_m.toFixed(2)} m / ${fusion.max_disagreement_deg.toFixed(1)}° (threshold ${fusion.disagreement_threshold_m.toFixed(2)} m)`;
    drawLabelPill(
      ctx,
      bannerText,
      cw * 0.5,
      DISAGREEMENT_BANNER_Y_PX,
      pal.faultColor,
      '#FFFFFF',
      '#FFFFFF',
      11,
      MONO_FONT,
      cw,
      ch,
    );
  }

  // 7b. Staleness Veil when valid fused pose stops updating
  if (isFusedStale) {
    ctx.save();
    ctx.fillStyle = 'rgba(14, 19, 25, 0.46)';
    ctx.fillRect(originX, originY - drawH, drawW, drawH);
    ctx.strokeStyle = pal.faultColor;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(originX, originY - drawH, drawW, drawH);
    ctx.restore();

    drawLabelPill(
      ctx,
      `STALE FUSED POSE (${Math.round(options.fusedAgeMs!)} ms)`,
      originX + drawW * 0.5,
      originY - drawH * 0.5,
      isDark ? 'rgba(200, 30, 58, 0.94)' : '#C81E3A',
      '#FFFFFF',
      '#FFFFFF',
      12,
      MONO_FONT,
      cw,
      ch,
      placedPills,
      labelMinY,
      labelMaxY,
    );
  }

  // 8. Explicit WPILib Blue Origin Coordinate Triad at (0, 0)
  ctx.save();
  const ox = fx(0);
  const oy = fy(0);
  const arrowLen = Math.min(
    MAX_ORIGIN_ARROW_PX,
    Math.max(MIN_ORIGIN_ARROW_PX, pxPerMeter * ORIGIN_ARROW_SCALE_M),
  );
  // +X arrow (downfield right)
  ctx.strokeStyle = pal.redAccent;
  ctx.fillStyle = pal.redAccent;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(ox + arrowLen, oy);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(ox + arrowLen + 4, oy);
  ctx.lineTo(ox + arrowLen - 3, oy - 4);
  ctx.lineTo(ox + arrowLen - 3, oy + 4);
  ctx.closePath();
  ctx.fill();

  // +Y arrow (left / up on canvas)
  ctx.strokeStyle = pal.okColor;
  ctx.fillStyle = pal.okColor;
  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(ox, oy - arrowLen);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(ox, oy - arrowLen - 4);
  ctx.lineTo(ox - 4, oy - arrowLen + 3);
  ctx.lineTo(ox + 4, oy - arrowLen + 3);
  ctx.closePath();
  ctx.fill();

  // Origin dot (+Z out of page)
  ctx.beginPath();
  ctx.arc(ox, oy, 4, 0, Math.PI * 2);
  ctx.fillStyle = pal.blueAccent;
  ctx.fill();
  ctx.strokeStyle = pal.floor;
  ctx.lineWidth = 1.25;
  ctx.stroke();

  // Explicit origin convention caption in bottom bar
  const footerY = ch - FOOTER_BASELINE_OFFSET_PX;
  ctx.font = `600 11px ${SANS_FONT}`;
  ctx.fillStyle = pal.inkSecondary;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(
    'Blue origin: +X downfield, +Y left, +Z up',
    marginLeft,
    footerY,
  );

  // Right-aligned compact camera shape+color legend in bottom bar
  if (cameras.length > 0 && cw >= FOOTER_LEGEND_MIN_CANVAS_WIDTH_PX) {
    ctx.font = `600 10px ${MONO_FONT}`;
    let cursorX = cw - marginRight;
    for (let i = cameras.length - 1; i >= 0; i--) {
      const cam = cameras[i];
      const style = getCameraVisualIdentity(i);
      const color = isDark ? style.colorDark : style.colorLight;
      const label = cam.name;
      const tw = ctx.measureText(label).width;
      cursorX -= tw;
      ctx.fillStyle = pal.inkPrimary;
      ctx.textAlign = 'left';
      ctx.fillText(label, cursorX, footerY);
      cursorX -= 10;
      drawMarkerShape(ctx, style.shape, cursorX, footerY, 4.5);
      ctx.fillStyle = color;
      ctx.fill();
      cursorX -= 16;
    }
  }
  ctx.restore();
}
