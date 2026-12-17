import {
  getCameraVisualIdentity,
  getFieldBounds,
  SLAM_CELL_FREE_MAX,
  SLAM_CELL_MAX_ENCODED,
  SLAM_CELL_OCCUPIED_MIN,
  SLAM_CELL_UNKNOWN,
  STALE_FRAME_THRESHOLD_MS,
  type CameraMarkerShape,
  type CameraState,
  type FieldSpec,
  type FusionState,
  type PerCameraPose,
  type Pose2d,
  type SlamGridData,
} from '../types';
import {
  getLoadedFieldGraphic,
  resolveFieldGraphicCrop,
  type LoadedFieldGraphic,
} from './fieldImages';

export interface FieldRenderOptions {
  selectedCameraKey?: string | null;
  selectedTagId?: number | null;
  theme?: 'light' | 'dark';
  showSightlines?: boolean;
  showCovariance?: boolean;
  showCameraPoses?: boolean;
  showFieldGraphic?: boolean;
  fieldGraphicImage?: LoadedFieldGraphic | null;
  truth?: Pose2d | null;
  /** Live monotonic fused pose age in ms; triggers staleness veil above staleThresholdMs. */
  fusedAgeMs?: number;
  /** Threshold in ms before a valid fused pose is veiled as stale (default 500). */
  staleThresholdMs?: number;
  /** Show 2D SLAM occupancy costmap & robot trail under tags/markers when slamGrid is available. */
  showSlamCostmap?: boolean;
  /** Latest decoded 2D occupancy grid from VisionStore.getSlamGrid(). */
  slamGrid?: SlamGridData | null;
  /** Logical CSS width in px when ctx is DPR-scaled via ctx.setTransform(dpr, ...). */
  logicalWidth?: number;
  /** Logical CSS height in px when ctx is DPR-scaled via ctx.setTransform(dpr, ...). */
  logicalHeight?: number;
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
const TAG_DOT_RADIUS_SELECTED_PX = 6.2;
const TAG_DOT_RADIUS_SEEN_PX = 4.8;
const TAG_DOT_RADIUS_UNSEEN_PX = 3.0;
const TAG_LABEL_FONT_SEEN_PX = 11;
const TAG_LABEL_FONT_UNSEEN_PX = 10;
const TAG_LABEL_PAD_X_PX = 2;
const TAG_LABEL_PAD_Y_PX = 1;
const TAG_LABEL_NORMAL_GAP_PX = 3;
const TAG_LABEL_COLLISION_PAD_PX = 2;
const TAG_LABEL_FIELD_INSET_PX = 2;
const TAG_LABEL_LEADER_THRESHOLD_PX = 14;
const TAG_DOT_AVOID_HALF_PX = 4;
const TRUTH_ROBOT_SIDE_M = 0.72;
const MIN_TRUTH_ROBOT_SIDE_PX = 14;
const FUSED_ROBOT_SIDE_M = 0.78;
const MIN_FUSED_ROBOT_SIDE_PX = 16;
const FUSED_CALLOUT_OFFSET_M = 0.62;
const MIN_FUSED_CALLOUT_OFFSET_PX = 28;
const CAMERA_HEADING_STEM_PX = 16;
const CAMERA_OUTLIER_LABEL_DIST_PX = 18;
const CAMERA_LEADER_OFFSET_PX = 26;
const DISAGREEMENT_ENDCAP_RADIUS_PX = 12;
const DISAGREEMENT_CHIP_OFFSET_Y_PX = 24;
const DISAGREEMENT_BANNER_Y_PX = 16;
const ORIGIN_ARROW_SCALE_M = 0.75;
const MIN_ORIGIN_ARROW_PX = 20;
const MAX_ORIGIN_ARROW_PX = 34;
const FOOTER_BASELINE_OFFSET_PX = 13;
const FOOTER_LEGEND_MIN_CANVAS_WIDTH_PX = 360;
const FOOTER_COMPACT_CAPTION_WIDTH_PX = 680;
// Reserve space between the caption and the leftmost camera marker.
const LEGEND_MARKER_OFFSET_PX = 10;
const LEGEND_ITEM_GAP_PX = 16;
const LEGEND_ITEM_COMPACT_GAP_PX = 10;
const TAG_HALO_LINE_WIDTH_PRIORITY_PX = 3.2;
const TAG_HALO_LINE_WIDTH_UNSEEN_PX = 2.6;
const TAG_HALO_LINE_WIDTH_GRAPHIC_PRIORITY_PX = 3.6;
const TAG_HALO_LINE_WIDTH_GRAPHIC_UNSEEN_PX = 3.2;
const FIELD_CENTER_HORIZONTAL_LINE_ALPHA = 0.72;
const FIELD_GRAPHIC_VEIL_DARK = 'rgba(10, 13, 18, 0.34)';
const FIELD_GRAPHIC_VEIL_LIGHT = 'rgba(255, 255, 255, 0.14)';

// 2D SLAM occupancy costmap rendering constants (RGBA channels & local-camera inset).
const RGBA_CHANNELS = 4;
const SLAM_LOCAL_VIEW_FILL_RATIO = 0.88;
const SLAM_LOCAL_CAMERA_MARKER_RADIUS_PX = 6;
const SLAM_LOCAL_CAMERA_HEADING_LEN_PX = 16;
const SLAM_TRAIL_LINE_WIDTH_PX = 2.2;
const SLAM_TRAIL_DARK_STROKE = 'rgba(56, 189, 248, 0.72)';
const SLAM_TRAIL_LIGHT_STROKE = 'rgba(2, 132, 199, 0.68)';

// Reusable module-level scratch canvas for zero-allocation occupancy grid blitting.
let slamScratchCanvas: HTMLCanvasElement | null = null;
let slamScratchCtx: CanvasRenderingContext2D | null = null;
let slamScratchImageData: ImageData | null = null;
let slamScratchW = 0;
let slamScratchH = 0;
let slamScratchCellsRef: Uint8Array | null = null;
let slamScratchTheme: 'light' | 'dark' | null = null;

export function classifySlamCellRgba(
  val: number,
  isDark: boolean,
): [number, number, number, number] | null {
  if (val === SLAM_CELL_UNKNOWN) return null;
  if (val <= SLAM_CELL_FREE_MAX) {
    const t = (SLAM_CELL_FREE_MAX - val) / Math.max(1, SLAM_CELL_FREE_MAX - 1);
    const alpha = isDark ? Math.round(22 + 42 * t) : Math.round(18 + 38 * t);
    return isDark ? [45, 212, 168, alpha] : [10, 122, 89, alpha];
  }
  if (val >= SLAM_CELL_OCCUPIED_MIN) {
    const t =
      (val - SLAM_CELL_OCCUPIED_MIN) /
      Math.max(1, SLAM_CELL_MAX_ENCODED - SLAM_CELL_OCCUPIED_MIN);
    const r = isDark ? Math.round(245 + (239 - 245) * t) : Math.round(217 + (200 - 217) * t);
    const g = isDark ? Math.round(158 + (68 - 158) * t) : Math.round(119 + (30 - 119) * t);
    const b = isDark ? Math.round(11 + (68 - 11) * t) : Math.round(6 + (58 - 6) * t);
    const alpha = Math.round(132 + 92 * t);
    return [r, g, b, alpha];
  }
  return null;
}

function syncSlamScratchCanvas(
  grid: SlamGridData,
  theme: 'light' | 'dark',
): HTMLCanvasElement | null {
  if (
    typeof document === 'undefined' ||
    grid.width <= 0 ||
    grid.height <= 0 ||
    grid.cells.length < grid.width * grid.height
  ) {
    return null;
  }
  if (!slamScratchCanvas) {
    slamScratchCanvas = document.createElement('canvas');
    slamScratchCtx = slamScratchCanvas.getContext('2d');
  }
  const sc = slamScratchCanvas;
  const sctx = slamScratchCtx;
  if (!sc || !sctx) return null;

  if (
    sc.width !== grid.width ||
    sc.height !== grid.height ||
    slamScratchW !== grid.width ||
    slamScratchH !== grid.height
  ) {
    sc.width = grid.width;
    sc.height = grid.height;
    slamScratchW = grid.width;
    slamScratchH = grid.height;
    slamScratchImageData = sctx.createImageData(grid.width, grid.height);
    slamScratchCellsRef = null;
  }
  if (!slamScratchImageData) {
    slamScratchImageData = sctx.createImageData(grid.width, grid.height);
  }
  if (slamScratchCellsRef !== grid.cells || slamScratchTheme !== theme) {
    const dst = slamScratchImageData.data;
    const isDark = theme === 'dark';
    const w = grid.width;
    const h = grid.height;
    // Flip Y so WPILib +Y (higher grid row) draws at the top of the 2D canvas.
    for (let row = 0; row < h; row += 1) {
      const srcRowOffset = row * w;
      const dstRowOffset = (h - 1 - row) * w * RGBA_CHANNELS;
      for (let col = 0; col < w; col += 1) {
        const val = grid.cells[srcRowOffset + col];
        const rgba = classifySlamCellRgba(val, isDark);
        const dstIdx = dstRowOffset + col * RGBA_CHANNELS;
        if (rgba) {
          dst[dstIdx] = rgba[0];
          dst[dstIdx + 1] = rgba[1];
          dst[dstIdx + 2] = rgba[2];
          dst[dstIdx + 3] = rgba[3];
        } else {
          dst[dstIdx] = 0;
          dst[dstIdx + 1] = 0;
          dst[dstIdx + 2] = 0;
          dst[dstIdx + 3] = 0;
        }
      }
    }
    sctx.putImageData(slamScratchImageData, 0, 0);
    slamScratchCellsRef = grid.cells;
    slamScratchTheme = theme;
  }
  return sc;
}

function drawSlamCostmapCells(
  ctx: CanvasRenderingContext2D,
  grid: SlamGridData,
  dstX: number,
  dstY: number,
  dstW: number,
  dstH: number,
  theme: 'light' | 'dark',
): void {
  if (grid.width <= 0 || grid.height <= 0 || dstW <= 0 || dstH <= 0) return;
  const scratch = syncSlamScratchCanvas(grid, theme);
  if (scratch && typeof ctx.drawImage === 'function') {
    const prevSmoothing = ctx.imageSmoothingEnabled;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, 0, 0, grid.width, grid.height, dstX, dstY, dstW, dstH);
    ctx.imageSmoothingEnabled = prevSmoothing;
    return;
  }

  // Headless / mock-context software fallback when DOM document is absent.
  const isDark = theme === 'dark';
  const cellW = dstW / grid.width;
  const cellH = dstH / grid.height;
  for (let row = 0; row < grid.height; row += 1) {
    const rowOff = row * grid.width;
    const py = dstY + (grid.height - 1 - row) * cellH;
    for (let col = 0; col < grid.width; col += 1) {
      const rgba = classifySlamCellRgba(grid.cells[rowOff + col], isDark);
      if (!rgba) continue;
      ctx.fillStyle = `rgba(${rgba[0]}, ${rgba[1]}, ${rgba[2]}, ${(rgba[3] / SLAM_CELL_MAX_ENCODED).toFixed(3)})`;
      ctx.fillRect(dstX + col * cellW, py, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
}

function formatMeterTick(meters: number, signed: boolean): string {
  if (Math.abs(meters) < FIELD_GRID_EPSILON_M) return '0m';
  if (signed && meters > 0) return `+${meters}m`;
  return `${meters}m`;
}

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
  gridOverGraphic: string;
  centerLine: string;
  centerLineOverGraphic: string;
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
  tagUnseenTextOverGraphic: string;
  tagHaloOverGraphic: string;
  fusedFill: string;
  fusedFillOverGraphic: string;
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
  gridOverGraphic: 'rgba(17, 22, 29, 0.10)',
  centerLine: '#CBD2DA',
  centerLineOverGraphic: 'rgba(17, 22, 29, 0.24)',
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
  tagUnseenTextOverGraphic: '#1E293B',
  tagHaloOverGraphic: 'rgba(255, 255, 255, 0.92)',
  fusedFill: 'rgba(17, 22, 29, 0.14)',
  fusedFillOverGraphic: 'rgba(17, 22, 29, 0.32)',
  fusedStroke: '#11161D',
  covFill: 'rgba(10, 122, 89, 0.12)',
  covStroke: '#0A7A59',
  pillBg: 'rgba(255, 255, 255, 0.94)',
  pillBorder: '#CBD2DA',
  truthStroke: '#64748B',
};

const DARK_PALETTE: FieldPalette = {
  bg: '#0a0d12',
  floor: '#11161f',
  border: 'rgba(255, 255, 255, 0.14)',
  grid: 'rgba(255, 255, 255, 0.05)',
  gridOverGraphic: 'rgba(255, 255, 255, 0.08)',
  centerLine: 'rgba(255, 255, 255, 0.14)',
  centerLineOverGraphic: 'rgba(255, 255, 255, 0.24)',
  inkPrimary: '#edf2f7',
  inkSecondary: '#94a3b8',
  blueAccent: '#60A5FA',
  redAccent: '#F87171',
  okColor: '#2DD4A8',
  cautionColor: '#F59E0B',
  faultColor: '#F87171',
  tagUnseenFill: '#1a2230',
  tagUnseenStroke: '#475569',
  tagUnseenText: '#7a8a9e',
  tagUnseenTextOverGraphic: '#e2e8f0',
  tagHaloOverGraphic: 'rgba(10, 13, 18, 0.94)',
  fusedFill: 'rgba(237, 242, 247, 0.14)',
  fusedFillOverGraphic: 'rgba(237, 242, 247, 0.28)',
  fusedStroke: '#edf2f7',
  covFill: 'rgba(45, 212, 168, 0.14)',
  covStroke: '#2DD4A8',
  pillBg: 'rgba(17, 22, 31, 0.92)',
  pillBorder: 'rgba(255, 255, 255, 0.16)',
  truthStroke: '#94a3b8',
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

export interface PillRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface TagLabelLayoutInput {
  id: number;
  xPx: number;
  yPx: number;
  yawRad: number;
  seen: boolean;
  selected: boolean;
  textWidthPx: number;
}

export interface PlacedTagLabel {
  id: number;
  xPx: number;
  yPx: number;
  anchorXPx: number;
  anchorYPx: number;
  rect: PillRect;
  fontSizePx: number;
  seen: boolean;
  selected: boolean;
  needsLeader: boolean;
}

function pillRectsOverlap(a: PillRect, b: PillRect, pad = DEFAULT_PILL_OVERLAP_PAD_PX): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

function pillOverlapArea(a: PillRect, b: PillRect, pad = 0): number {
  const ox = Math.max(0, Math.min(a.x + a.w + pad, b.x + b.w + pad) - Math.max(a.x, b.x));
  const oy = Math.max(0, Math.min(a.y + a.h + pad, b.y + b.h + pad) - Math.max(a.y, b.y));
  return ox * oy;
}

/**
 * Computes deterministic, non-overlapping tag-ID label placements anchored along each
 * tag's outward facing normal first, then nudging tangentially/radially so back-to-back
 * and adjacent tags (e.g. 22/23, 6/7, 17/28, 18/27) never collide into unreadable text.
 */
export function layoutFieldTagLabels(
  tags: readonly TagLabelLayoutInput[],
  bounds: {minX: number; maxX: number; minY: number; maxY: number},
  normalLenPx: number,
): PlacedTagLabel[] {
  // Place selected and seen tags first so high-priority tags claim ideal normal-aligned slots.
  const ordered = [...tags].sort((a, b) => {
    const pa = a.selected ? 0 : a.seen ? 1 : 2;
    const pb = b.selected ? 0 : b.seen ? 1 : 2;
    if (pa !== pb) return pa - pb;
    return a.id - b.id;
  });

  const dotRects: PillRect[] = tags.map((t) => ({
    x: t.xPx - TAG_DOT_AVOID_HALF_PX,
    y: t.yPx - TAG_DOT_AVOID_HALF_PX,
    w: TAG_DOT_AVOID_HALF_PX * 2,
    h: TAG_DOT_AVOID_HALF_PX * 2,
  }));

  const placedRects: PillRect[] = [];
  const results: PlacedTagLabel[] = [];

  for (const tag of ordered) {
    const fontSizePx = tag.seen || tag.selected ? TAG_LABEL_FONT_SEEN_PX : TAG_LABEL_FONT_UNSEEN_PX;
    const w = Math.ceil(tag.textWidthPx + TAG_LABEL_PAD_X_PX * 2);
    const h = Math.ceil(fontSizePx + TAG_LABEL_PAD_Y_PX * 2);
    const ux = Math.cos(tag.yawRad);
    const uy = -Math.sin(tag.yawRad);
    const tx = -uy;
    const ty = ux;

    const halfExtentNormal = Math.abs(ux) * (w * 0.5) + Math.abs(uy) * (h * 0.5);
    const halfExtentTan = Math.abs(tx) * (w * 0.5) + Math.abs(ty) * (h * 0.5);
    const dist1 = normalLenPx + halfExtentNormal + TAG_LABEL_NORMAL_GAP_PX;
    const dist2 = dist1 + halfExtentNormal * 2 + TAG_LABEL_COLLISION_PAD_PX;
    const dist3 = dist2 + halfExtentNormal * 1.6 + TAG_LABEL_COLLISION_PAD_PX;
    const tanStep = halfExtentTan * 1.35 + TAG_LABEL_COLLISION_PAD_PX;

    const candidates: [number, number][] = [
      // 1. Ideal slot directly ahead of the tag's outward facing normal
      [tag.xPx + ux * dist1, tag.yPx + uy * dist1],
      // 2. Tangential nudges on the facing side (cleanly separates same-wall pairs)
      [tag.xPx + ux * dist1 + tx * tanStep, tag.yPx + uy * dist1 + ty * tanStep],
      [tag.xPx + ux * dist1 - tx * tanStep, tag.yPx + uy * dist1 - ty * tanStep],
      // 3. Second outward ring along normal + tangential offsets
      [tag.xPx + ux * dist2, tag.yPx + uy * dist2],
      [tag.xPx + ux * dist2 + tx * tanStep, tag.yPx + uy * dist2 + ty * tanStep],
      [tag.xPx + ux * dist2 - tx * tanStep, tag.yPx + uy * dist2 - ty * tanStep],
      [tag.xPx + ux * dist1 + tx * (tanStep * 2), tag.yPx + uy * dist1 + ty * (tanStep * 2)],
      [tag.xPx + ux * dist1 - tx * (tanStep * 2), tag.yPx + uy * dist1 - ty * (tanStep * 2)],
      // 4. Tangential slots beside the tag dot
      [tag.xPx + tx * (halfExtentTan + 7), tag.yPx + ty * (halfExtentTan + 7)],
      [tag.xPx - tx * (halfExtentTan + 7), tag.yPx - ty * (halfExtentTan + 7)],
      // 5. Third outward ring & back-side fallback
      [tag.xPx + ux * dist3, tag.yPx + uy * dist3],
      [tag.xPx - ux * (halfExtentNormal + 7), tag.yPx - uy * (halfExtentNormal + 7)],
      [tag.xPx - ux * (halfExtentNormal + 7) + tx * tanStep, tag.yPx - uy * (halfExtentNormal + 7) + ty * tanStep],
      [tag.xPx - ux * (halfExtentNormal + 7) - tx * tanStep, tag.yPx - uy * (halfExtentNormal + 7) - ty * tanStep],
      // 6. Cardinal / diagonal outer fallbacks for densely clustered custom maps
      [tag.xPx, tag.yPx - h - 10],
      [tag.xPx, tag.yPx + h + 10],
      [tag.xPx + w + 8, tag.yPx],
      [tag.xPx - w - 8, tag.yPx],
    ];

    const clampRect = (cx: number, cy: number): PillRect => {
      const minLeft = bounds.minX;
      const maxLeft = Math.max(bounds.minX, bounds.maxX - w);
      const minTop = bounds.minY;
      const maxTop = Math.max(bounds.minY, bounds.maxY - h);
      return {
        x: Math.max(minLeft, Math.min(maxLeft, cx - w * 0.5)),
        y: Math.max(minTop, Math.min(maxTop, cy - h * 0.5)),
        w,
        h,
      };
    };

    let bestRect = clampRect(candidates[0][0], candidates[0][1]);
    let bestScore = Number.POSITIVE_INFINITY;

    for (let ci = 0; ci < candidates.length; ci++) {
      const rect = clampRect(candidates[ci][0], candidates[ci][1]);
      let labelOverlap = 0;
      for (const prev of placedRects) {
        labelOverlap += pillOverlapArea(rect, prev, TAG_LABEL_COLLISION_PAD_PX);
      }
      let dotOverlap = 0;
      for (const dot of dotRects) {
        dotOverlap += pillOverlapArea(rect, dot, 1);
      }
      if (labelOverlap === 0 && dotOverlap === 0) {
        bestRect = rect;
        bestScore = 0;
        break;
      }
      // Heavily penalize label-on-label overlap over dot overlap and minor distance drift
      const score = labelOverlap * 1000 + dotOverlap * 10 + ci * 0.01;
      if (score < bestScore) {
        bestScore = score;
        bestRect = rect;
      }
    }

    placedRects.push(bestRect);
    const centerX = bestRect.x + bestRect.w * 0.5;
    const centerY = bestRect.y + bestRect.h * 0.5;
    const distFromDot = Math.hypot(centerX - tag.xPx, centerY - tag.yPx);
    results.push({
      id: tag.id,
      xPx: centerX,
      yPx: centerY,
      anchorXPx: tag.xPx,
      anchorYPx: tag.yPx,
      rect: bestRect,
      fontSizePx,
      seen: tag.seen,
      selected: tag.selected,
      needsLeader: distFromDot > dist1 + TAG_LABEL_LEADER_THRESHOLD_PX,
    });
  }

  return results;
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
 * Supports both official WPILib 2027 center-origin and legacy Blue-wall layouts,
 * optional cropped offline field graphic underlay, seen/unseen field tags,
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
  const cw = options.logicalWidth ?? ctx.canvas.width;
  const ch = options.logicalHeight ?? ctx.canvas.height;
  if (cw <= 0 || ch <= 0) return;

  const isDark = options.theme === 'dark';
  const pal = isDark ? DARK_PALETTE : LIGHT_PALETTE;
  const showSightlines = options.showSightlines ?? true;
  const showCovariance = options.showCovariance ?? true;
  const showCameraPoses = options.showCameraPoses ?? true;
  const showFieldGraphic = options.showFieldGraphic ?? true;
  const showSlamCostmap = options.showSlamCostmap ?? false;
  const slamGrid = showSlamCostmap ? (options.slamGrid ?? null) : null;

  // Flat matte background
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, cw, ch);

  const bounds = getFieldBounds(field);
  const fieldLen = bounds.lengthM;
  const fieldWid = bounds.widthM;
  const isCenterOrigin = bounds.origin === 'field_center';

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
  const fieldLeft = marginLeft + (availW - drawW) * 0.5;
  const fieldTop = marginTop + (availH - drawH) * 0.5;
  const fieldBottom = fieldTop + drawH;

  // Map WPILib field (+X right, +Y up) -> Canvas (+X right, +Y down)
  const fx = (xM: number) => fieldLeft + (xM - bounds.minX) * pxPerMeter;
  const fy = (yM: number) => fieldTop + (bounds.maxY - yM) * pxPerMeter;

  const loadedGraphic = showFieldGraphic
    ? options.fieldGraphicImage !== undefined
      ? options.fieldGraphicImage
      : getLoadedFieldGraphic(field)
    : null;
  const graphicCrop = loadedGraphic
    ? resolveFieldGraphicCrop(
        field,
        loadedGraphic.naturalWidth,
        loadedGraphic.naturalHeight,
      )
    : null;
  const hasActiveGraphic = Boolean(
    loadedGraphic && graphicCrop && typeof ctx.drawImage === 'function',
  );

  // 1. Field floor, optional official field graphic + veil, grid & perimeter
  ctx.save();
  ctx.fillStyle = pal.floor;
  ctx.fillRect(fieldLeft, fieldTop, drawW, drawH);

  if (hasActiveGraphic && loadedGraphic && graphicCrop) {
    ctx.save();
    if (graphicCrop.rotate180) {
      ctx.translate(fieldLeft + drawW * 0.5, fieldTop + drawH * 0.5);
      ctx.rotate(Math.PI);
      ctx.drawImage(
        loadedGraphic.image,
        graphicCrop.sx,
        graphicCrop.sy,
        graphicCrop.sw,
        graphicCrop.sh,
        -drawW * 0.5,
        -drawH * 0.5,
        drawW,
        drawH,
      );
    } else {
      ctx.drawImage(
        loadedGraphic.image,
        graphicCrop.sx,
        graphicCrop.sy,
        graphicCrop.sw,
        graphicCrop.sh,
        fieldLeft,
        fieldTop,
        drawW,
        drawH,
      );
    }
    ctx.restore();

    ctx.fillStyle = isDark ? FIELD_GRAPHIC_VEIL_DARK : FIELD_GRAPHIC_VEIL_LIGHT;
    ctx.fillRect(fieldLeft, fieldTop, drawW, drawH);
  }

  // 1b. Optional 2D SLAM occupancy costmap underlay (clipped to field floor, under grid/tags/robot)
  const hasSlamCells = Boolean(
    slamGrid &&
      slamGrid.frame_mode !== 'inactive' &&
      slamGrid.width > 0 &&
      slamGrid.height > 0 &&
      slamGrid.resolution_m > 0 &&
      slamGrid.cells.length >= slamGrid.width * slamGrid.height,
  );
  if (hasSlamCells && slamGrid) {
    ctx.save();
    if (typeof ctx.clip === 'function') {
      ctx.beginPath();
      ctx.rect(fieldLeft, fieldTop, drawW, drawH);
      ctx.clip();
    }
    const gridSpanXM = slamGrid.width * slamGrid.resolution_m;
    const gridSpanYM = slamGrid.height * slamGrid.resolution_m;
    const themeKey: 'light' | 'dark' = isDark ? 'dark' : 'light';
    if (slamGrid.frame_mode === 'local_camera') {
      const localPxPerM = Math.min(
        (drawW * SLAM_LOCAL_VIEW_FILL_RATIO) / gridSpanXM,
        (drawH * SLAM_LOCAL_VIEW_FILL_RATIO) / gridSpanYM,
      );
      const gw = gridSpanXM * localPxPerM;
      const gh = gridSpanYM * localPxPerM;
      const gx0 = fieldLeft + (drawW - gw) * 0.5;
      const gy0 = fieldTop + (drawH - gh) * 0.5;

      ctx.fillStyle = isDark ? 'rgba(7, 10, 14, 0.56)' : 'rgba(248, 250, 252, 0.72)';
      ctx.fillRect(gx0, gy0, gw, gh);
      drawSlamCostmapCells(ctx, slamGrid, gx0, gy0, gw, gh, themeKey);

      ctx.strokeStyle = pal.cautionColor;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(gx0, gy0, gw, gh);
      ctx.setLineDash([]);

      // Camera origin marker at local (0, 0), facing +X right
      const camX = gx0 + (0 - slamGrid.origin_x_m) * localPxPerM;
      const camY = gy0 + (slamGrid.origin_y_m + gridSpanYM - 0) * localPxPerM;
      ctx.strokeStyle = pal.blueAccent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(camX, camY);
      ctx.lineTo(camX + SLAM_LOCAL_CAMERA_HEADING_LEN_PX, camY);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(camX, camY, SLAM_LOCAL_CAMERA_MARKER_RADIUS_PX, 0, Math.PI * 2);
      ctx.fillStyle = pal.blueAccent;
      ctx.fill();
      ctx.strokeStyle = pal.floor;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.font = `700 10px ${MONO_FONT}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = pal.cautionColor;
      ctx.fillText(
        `LOCAL CAMERA MAP (${gridSpanXM.toFixed(0)}m × ${gridSpanYM.toFixed(0)}m)`,
        gx0 + 6,
        gy0 + 5,
      );
    } else {
      const gx0 = fx(slamGrid.origin_x_m);
      const gyTop = fy(slamGrid.origin_y_m + gridSpanYM);
      const gw = gridSpanXM * pxPerMeter;
      const gh = gridSpanYM * pxPerMeter;
      drawSlamCostmapCells(ctx, slamGrid, gx0, gyTop, gw, gh, themeKey);
    }
    ctx.restore();
  }

  // Metric 2m grid + ticks
  ctx.strokeStyle = hasActiveGraphic ? pal.gridOverGraphic : pal.grid;
  ctx.lineWidth = 1;
  ctx.font = `500 10px ${MONO_FONT}`;
  ctx.fillStyle = pal.inkSecondary;

  if (isCenterOrigin) {
    const maxTickX =
      Math.floor((bounds.maxX + FIELD_GRID_EPSILON_M) / FIELD_GRID_STEP_M) *
      FIELD_GRID_STEP_M;
    for (
      let gx = -maxTickX;
      gx <= maxTickX + FIELD_GRID_EPSILON_M;
      gx += FIELD_GRID_STEP_M
    ) {
      const x = fx(gx);
      ctx.beginPath();
      ctx.moveTo(x, fieldBottom);
      ctx.lineTo(x, fieldTop);
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(formatMeterTick(gx, true), x, fieldBottom + 5);
    }

    const maxTickY =
      Math.floor((bounds.maxY + FIELD_GRID_EPSILON_M) / FIELD_GRID_STEP_M) *
      FIELD_GRID_STEP_M;
    for (
      let gy = -maxTickY;
      gy <= maxTickY + FIELD_GRID_EPSILON_M;
      gy += FIELD_GRID_STEP_M
    ) {
      const y = fy(gy);
      ctx.beginPath();
      ctx.moveTo(fieldLeft, y);
      ctx.lineTo(fieldLeft + drawW, y);
      ctx.stroke();

      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatMeterTick(gy, true), fieldLeft - 6, y);
    }
  } else {
    for (
      let gx = 0;
      gx <= fieldLen + FIELD_GRID_EPSILON_M;
      gx += FIELD_GRID_STEP_M
    ) {
      const x = fx(gx);
      ctx.beginPath();
      ctx.moveTo(x, fieldBottom);
      ctx.lineTo(x, fieldTop);
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(formatMeterTick(gx, false), x, fieldBottom + 5);
    }
    for (
      let gy = 0;
      gy <= fieldWid + FIELD_GRID_EPSILON_M;
      gy += FIELD_GRID_STEP_M
    ) {
      const y = fy(gy);
      ctx.beginPath();
      ctx.moveTo(fieldLeft, y);
      ctx.lineTo(fieldLeft + drawW, y);
      ctx.stroke();

      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatMeterTick(gy, false), fieldLeft - 6, y);
    }
  }

  // Centerlines
  ctx.strokeStyle = hasActiveGraphic ? pal.centerLineOverGraphic : pal.centerLine;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  const centerX = isCenterOrigin ? fx(0) : fx(fieldLen * 0.5);
  ctx.beginPath();
  ctx.moveTo(centerX, fieldBottom);
  ctx.lineTo(centerX, fieldTop);
  ctx.stroke();

  if (isCenterOrigin) {
    ctx.save();
    ctx.globalAlpha = FIELD_CENTER_HORIZONTAL_LINE_ALPHA;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 5]);
    const centerY = fy(0);
    ctx.beginPath();
    ctx.moveTo(fieldLeft, centerY);
    ctx.lineTo(fieldLeft + drawW, centerY);
    ctx.stroke();
    ctx.restore();
  }
  ctx.setLineDash([]);

  // Field outer boundary + alliance wall accent lines
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(fieldLeft, fieldTop, drawW, drawH);

  const leftWallColor = isCenterOrigin ? pal.redAccent : pal.blueAccent;
  const rightWallColor = isCenterOrigin ? pal.blueAccent : pal.redAccent;

  ctx.strokeStyle = leftWallColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(fieldLeft, fieldBottom);
  ctx.lineTo(fieldLeft, fieldTop);
  ctx.stroke();

  ctx.strokeStyle = rightWallColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(fieldLeft + drawW, fieldBottom);
  ctx.lineTo(fieldLeft + drawW, fieldTop);
  ctx.stroke();

  // Alliance labels at top corners
  const halfLenLabel = (fieldLen * 0.5).toFixed(1);
  const leftHeader = isCenterOrigin
    ? `RED ALLIANCE (X = -${halfLenLabel} m)`
    : 'BLUE ALLIANCE (X = 0 m)';
  const rightHeader = isCenterOrigin
    ? `BLUE ALLIANCE (X = +${halfLenLabel} m)`
    : `RED ALLIANCE (X = ${fieldLen.toFixed(1)} m)`;

  ctx.font = `700 10px ${MONO_FONT}`;
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'left';
  ctx.fillStyle = leftWallColor;
  ctx.fillText(leftHeader, fieldLeft + 4, fieldTop - 4);
  ctx.textAlign = 'right';
  ctx.fillStyle = rightWallColor;
  ctx.fillText(rightHeader, fieldLeft + drawW - 4, fieldTop - 4);
  ctx.restore();

  // 1c. SLAM robot trajectory trail (field mode, drawn under AprilTags and robot markers)
  if (
    slamGrid &&
    slamGrid.frame_mode === 'field' &&
    slamGrid.trail.length >= 2
  ) {
    ctx.save();
    ctx.strokeStyle = isDark ? SLAM_TRAIL_DARK_STROKE : SLAM_TRAIL_LIGHT_STROKE;
    ctx.lineWidth = SLAM_TRAIL_LINE_WIDTH_PX;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(fx(slamGrid.trail[0][0]), fy(slamGrid.trail[0][1]));
    for (let i = 1; i < slamGrid.trail.length; i += 1) {
      ctx.lineTo(fx(slamGrid.trail[i][0]), fy(slamGrid.trail[i][1]));
    }
    ctx.stroke();
    ctx.restore();
  }

  // Map camera stable_key -> index/color/shape
  const camIndexByKey = new Map<string, number>();
  cameras.forEach((c, idx) => camIndexByKey.set(c.stable_key, idx));

  // Build seen tag sets per camera
  const seenTagIds = new Set<number>();
  const camSeenTags = new Map<string, Set<number>>();
  const perCamPoses = fusion?.per_camera_poses ?? [];
  for (const pose of perCamPoses) {
    if (!Array.isArray(pose.visible_tag_ids)) continue;
    camSeenTags.set(pose.stable_key, new Set(pose.visible_tag_ids));
    for (const id of pose.visible_tag_ids) seenTagIds.add(id);
  }
  // Replay and older servers only carry tag IDs in the camera packets.
  for (const cam of cameras) {
    if (camSeenTags.has(cam.stable_key)) continue;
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

  // 3. Field AprilTags (dimmed unseen vs bright seen + de-collided normal-aligned ID labels)
  ctx.save();
  const normalLenPx = Math.max(MIN_TAG_NORMAL_PX, TAG_NORMAL_LENGTH_M * pxPerMeter);
  const tagLabelInputs: TagLabelLayoutInput[] = [];
  for (const ft of fieldTags) {
    const seen = seenTagIds.has(ft.id);
    const isSel = options.selectedTagId === ft.id;
    const tx = fx(ft.x_m);
    const ty = fy(ft.y_m);
    const nx = Math.cos(ft.yaw_rad) * normalLenPx;
    const ny = -Math.sin(ft.yaw_rad) * normalLenPx;

    // Tag facing normal line
    ctx.strokeStyle = isSel
      ? pal.blueAccent
      : seen
        ? pal.okColor
        : pal.tagUnseenStroke;
    ctx.lineWidth = seen || isSel ? 2.1 : 1.1;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx + nx, ty + ny);
    ctx.stroke();

    // Tag dot
    const r = isSel
      ? TAG_DOT_RADIUS_SELECTED_PX
      : seen
        ? TAG_DOT_RADIUS_SEEN_PX
        : TAG_DOT_RADIUS_UNSEEN_PX;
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

    const fontSize = seen || isSel ? TAG_LABEL_FONT_SEEN_PX : TAG_LABEL_FONT_UNSEEN_PX;
    ctx.font = `${seen || isSel ? '700' : '500'} ${fontSize}px ${MONO_FONT}`;
    tagLabelInputs.push({
      id: ft.id,
      xPx: tx,
      yPx: ty,
      yawRad: ft.yaw_rad,
      seen,
      selected: isSel,
      textWidthPx: ctx.measureText(String(ft.id)).width,
    });
  }

  const placedTagLabels = layoutFieldTagLabels(
    tagLabelInputs,
    {
      minX: fieldLeft + TAG_LABEL_FIELD_INSET_PX,
      maxX: fieldLeft + drawW - TAG_LABEL_FIELD_INSET_PX,
      minY: fieldTop + TAG_LABEL_FIELD_INSET_PX,
      maxY: fieldBottom - TAG_LABEL_FIELD_INSET_PX,
    },
    normalLenPx,
  );

  // Draw unseen labels first so seen/selected labels render cleanly on top
  for (let pass = 0; pass < 2; pass++) {
    for (const lbl of placedTagLabels) {
      const highPriority = lbl.seen || lbl.selected;
      if ((pass === 0 && highPriority) || (pass === 1 && !highPriority)) continue;
      if (lbl.needsLeader) {
        ctx.strokeStyle = lbl.selected
          ? pal.blueAccent
          : lbl.seen
            ? pal.okColor
            : pal.tagUnseenStroke;
        ctx.globalAlpha = highPriority ? 0.55 : 0.35;
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.moveTo(lbl.anchorXPx, lbl.anchorYPx);
        ctx.lineTo(lbl.xPx, lbl.yPx);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      ctx.font = `${highPriority ? '700' : hasActiveGraphic ? '600' : '500'} ${lbl.fontSizePx}px ${MONO_FONT}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      if (typeof ctx.strokeText === 'function') {
        ctx.lineJoin = 'round';
        ctx.lineWidth = hasActiveGraphic
          ? highPriority
            ? TAG_HALO_LINE_WIDTH_GRAPHIC_PRIORITY_PX
            : TAG_HALO_LINE_WIDTH_GRAPHIC_UNSEEN_PX
          : highPriority
            ? TAG_HALO_LINE_WIDTH_PRIORITY_PX
            : TAG_HALO_LINE_WIDTH_UNSEEN_PX;
        ctx.strokeStyle = hasActiveGraphic ? pal.tagHaloOverGraphic : pal.floor;
        ctx.strokeText(String(lbl.id), lbl.xPx, lbl.yPx + 0.5);
      }
      ctx.fillStyle = lbl.selected
        ? pal.blueAccent
        : lbl.seen
          ? pal.inkPrimary
          : hasActiveGraphic
            ? pal.tagUnseenTextOverGraphic
            : pal.tagUnseenText;
      ctx.fillText(String(lbl.id), lbl.xPx, lbl.yPx + 0.5);
    }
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
    ctx.fillStyle = hasActiveGraphic ? pal.fusedFillOverGraphic : pal.fusedFill;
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

    // Compact fused pose callout (avoid oversized concatenated camera lists across the field)
    const contribCount = fusion.contributing_cameras.length;
    const contribLabel =
      contribCount > 0
        ? `FUSED · ${contribCount} ${contribCount === 1 ? 'cam' : 'cams'}`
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
        : pal.pillBorder,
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
      fieldLeft + drawW * 0.5,
      fieldTop + drawH * 0.5,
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

  // 6. Per-Camera Individual Pose Estimates (clean geometric markers + outlier/excluded leader labels)
  if (showCameraPoses && perCamPoses.length > 0) {
    const fusedXPx = fusion?.valid ? fx(fusion.pose_2d.x_m) : null;
    const fusedYPx = fusion?.valid ? fy(fusion.pose_2d.y_m) : null;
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
      const r = isSelected ? 7.2 : 5.8;

      // Heading stem
      const hLen = CAMERA_HEADING_STEM_PX;
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 2.4 : 1.8;
      ctx.setLineDash(pcp.included_in_fusion ? [] : [3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(
        px + Math.cos(pcp.pose_2d.yaw_rad) * hLen,
        py - Math.sin(pcp.pose_2d.yaw_rad) * hLen,
      );
      ctx.stroke();
      ctx.setLineDash([]);

      // Subtle selection halo without noisy floating boxes
      if (isSelected) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(px, py, r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      }

      // Distinct marker shape (mapped cleanly in bottom legend & per-camera table)
      drawMarkerShape(ctx, style.shape, px, py, r);
      ctx.fillStyle = pcp.included_in_fusion ? color : pal.floor;
      ctx.fill();
      ctx.strokeStyle = pcp.included_in_fusion ? pal.floor : color;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      // Only draw an on-field leader label when a camera diverges, is excluded, or disagreement alerts;
      // agreeing cameras stay crisp and rely on the bottom color+shape legend and pose table.
      const distFromFused =
        fusedXPx !== null && fusedYPx !== null
          ? Math.hypot(px - fusedXPx, py - fusedYPx)
          : Number.POSITIVE_INFINITY;
      const showLeaderLabel =
        !pcp.included_in_fusion ||
        Boolean(fusion?.disagreement_alert) ||
        !fusion?.valid ||
        distFromFused > CAMERA_OUTLIER_LABEL_DIST_PX;

      if (showLeaderLabel) {
        const dx = fusedXPx !== null ? px - fusedXPx : Math.cos((idx * Math.PI) / 2);
        const dy = fusedYPx !== null ? py - fusedYPx : Math.sin((idx * Math.PI) / 2);
        const norm = Math.hypot(dx, dy);
        const dirX = norm > 1 ? dx / norm : (idx % 2 === 0 ? 1 : -1);
        const dirY = norm > 1 ? dy / norm : 1;
        const text = pcp.included_in_fusion ? pcp.name : `${pcp.name} (excl)`;
        const placed = drawLabelPill(
          ctx,
          text,
          px + dirX * CAMERA_LEADER_OFFSET_PX,
          py + dirY * CAMERA_LEADER_OFFSET_PX,
          pal.pillBg,
          color,
          pal.pillBorder,
          10,
          MONO_FONT,
          cw,
          ch,
          placedPills,
          labelMinY,
          labelMaxY,
        );
        // Subtle leader line connecting marker to its non-overlapping label
        const lx = Math.max(placed.x, Math.min(placed.x + placed.w, px));
        const ly = Math.max(placed.y, Math.min(placed.y + placed.h, py));
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(lx, ly);
        ctx.stroke();
        ctx.restore();
      }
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
    ctx.fillRect(fieldLeft, fieldTop, drawW, drawH);
    ctx.strokeStyle = pal.faultColor;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(fieldLeft, fieldTop, drawW, drawH);
    ctx.restore();

    drawLabelPill(
      ctx,
      `STALE FUSED POSE (${Math.round(options.fusedAgeMs!)} ms)`,
      fieldLeft + drawW * 0.5,
      fieldTop + drawH * 0.5,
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

  // 8. Explicit WPILib Origin Coordinate Triad at (0, 0)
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

  // Explicit origin convention caption + active camera legend in bottom bar
  const footerY = ch - FOOTER_BASELINE_OFFSET_PX;
  const compactFooter = cw < FOOTER_COMPACT_CAPTION_WIDTH_PX;
  const activeLegendCams: Array<{index: number; cam: CameraState}> = [];
  if (cameras.length > 0 && cw >= FOOTER_LEGEND_MIN_CANVAS_WIDTH_PX) {
    for (let i = 0; i < cameras.length; i++) {
      const cam = cameras[i];
      // Keep original indices so shapes and colors still match the pose table.
      if (!cam.enabled || cam.persisted_offline || cam.status === 'disconnected') continue;
      activeLegendCams.push({index: i, cam});
    }
  }

  const legendGap = compactFooter ? LEGEND_ITEM_COMPACT_GAP_PX : LEGEND_ITEM_GAP_PX;
  ctx.font = `600 10px ${MONO_FONT}`;
  let legendTotalW = 0;
  for (let idx = 0; idx < activeLegendCams.length; idx++) {
    const tw = ctx.measureText(activeLegendCams[idx].cam.name).width;
    legendTotalW += tw + LEGEND_MARKER_OFFSET_PX + 6 + (idx > 0 ? legendGap : 0);
  }

  const fullCaption = isCenterOrigin
    ? '2027 Center origin: +X toward Blue, +Y left, +Z up'
    : 'Blue Wall origin (legacy): +X toward Red, +Y left, +Z up';
  const shortCaption = isCenterOrigin
    ? '2027 Origin: +X Blue, +Y Left'
    : 'Blue Origin: +X Red, +Y Left';

  ctx.font = `600 ${compactFooter ? 10 : 11}px ${SANS_FONT}`;
  const fullCaptionW = ctx.measureText(fullCaption).width;
  const shortCaptionW = ctx.measureText(shortCaption).width;
  const availCaptionW = cw - marginLeft - marginRight - (legendTotalW > 0 ? legendTotalW + 12 : 0);

  let chosenCaption = '';
  if (!compactFooter && fullCaptionW <= availCaptionW) {
    chosenCaption = fullCaption;
  } else if (shortCaptionW <= availCaptionW) {
    chosenCaption = shortCaption;
  } else if (legendTotalW === 0) {
    chosenCaption = compactFooter ? shortCaption : fullCaption;
  }

  let captionEnd = marginLeft;
  if (chosenCaption) {
    ctx.fillStyle = pal.inkSecondary;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(chosenCaption, marginLeft, footerY);
    captionEnd = marginLeft + ctx.measureText(chosenCaption).width + 8;
  }

  // Right-aligned compact camera shape+color legend in bottom bar (all enabled cameras prioritized)
  if (activeLegendCams.length > 0) {
    ctx.font = `600 10px ${MONO_FONT}`;
    let cursorX = cw - marginRight;
    for (let idx = activeLegendCams.length - 1; idx >= 0; idx--) {
      const {index: camIdx, cam} = activeLegendCams[idx];
      const style = getCameraVisualIdentity(camIdx);
      const color = isDark ? style.colorDark : style.colorLight;
      const label = cam.name;
      const tw = ctx.measureText(label).width;
      if (cursorX - tw - LEGEND_MARKER_OFFSET_PX - 6 < captionEnd) break;
      cursorX -= tw;
      ctx.fillStyle = pal.inkPrimary;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, cursorX, footerY);
      cursorX -= LEGEND_MARKER_OFFSET_PX;
      drawMarkerShape(ctx, style.shape, cursorX, footerY, 4.5);
      ctx.fillStyle = color;
      ctx.fill();
      cursorX -= legendGap;
    }
  }
  ctx.restore();
}
