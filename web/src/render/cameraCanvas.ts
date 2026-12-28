import {
  findHighlightedTargetCell,
  flattenCoverageGrid,
  sensorToDisplayCell,
} from '../components/calibrationGuidance';
import type {CameraFrameBuffer} from '../store/visionStore';
import {
  CALIBRATION_CELL_COVERED_SAMPLES,
  CALIBRATION_CELL_REQUIRED_SAMPLES,
  CALIBRATION_GRID_DIM,
  DEFAULT_STREAM_HEIGHT_PX,
  DEFAULT_STREAM_WIDTH_PX,
  DEG_TO_RAD,
  getCameraDisplayRotationDeg,
  HIGH_AMBIGUITY_RATIO_THRESHOLD,
  isCameraPoseCapable,
  isCameraUpsideDown,
  MS_PER_S,
  STALE_FRAME_THRESHOLD_MS,
  type CameraDisplayRotation,
  type CameraState,
  type DepthMapResult,
  type FrameResult,
  type OverlayOptions,
  type TagDetection,
} from '../types';

export {getCameraDisplayRotationDeg, isCameraUpsideDown};

export interface CameraRenderOptions extends OverlayOptions {
  selectedTagId?: number | null;
  /** Compact mode for overview grid thumbnails (fewer labels, full alerts/quads). */
  compact?: boolean;
  theme?: 'light' | 'dark';
  reducedMotion?: boolean;
  /** Threshold in ms before a live camera is flagged STALE / FROZEN (default 500). */
  staleThresholdMs?: number;
  /** Live monotonic frame age from VisionStore.computedFrameAgeMs. */
  frameAgeMs?: number;
  /** Logical CSS width in px when ctx is DPR-scaled via ctx.setTransform(dpr, ...). */
  logicalWidth?: number;
  /** Logical CSS height in px when ctx is DPR-scaled via ctx.setTransform(dpr, ...). */
  logicalHeight?: number;
}

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const MONO_FONT = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
const SANS_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";

// Canvas geometry, overlay layout, and animation constants.
const ASPECT_MATCH_EPSILON = 0.015; // Avoid hairline letterbox bars for near-matching aspect ratios
const AGE_COARSE_SECONDS_THRESHOLD_MS = 10_000; // Switch from 2-decimal to 1-decimal seconds >= 10 s
const RGBA_CHANNELS = 4;
const GRAY8_ALPHA_OPAQUE = 255;
const DEFAULT_PILL_OVERLAP_PAD_PX = 3;
const PILL_MARGIN_PX = 4;
const PILL_RADIUS_PX = 4;
const PILL_STACK_GAP_PX = 4;
const PILL_NUDGE_LEADER_RATIO = 0.65;
const QUAD_CORNER_COUNT = 4;
const QUAD_CORNER_COORDS = QUAD_CORNER_COUNT * 2;
const PLACEHOLDER_GRID_STEP_COMPACT_PX = 32;
const PLACEHOLDER_GRID_STEP_DETAIL_PX = 48;
const CROSSHAIR_ARM_PX = 18;
const CROSSHAIR_RADIUS_PX = 7;
const IDENTIFY_PULSE_BASE_ALPHA = 0.55;
const IDENTIFY_PULSE_AMP_ALPHA = 0.45;
const IDENTIFY_PULSE_RAD_PER_MS = 0.012;
const TAG_HIT_PADDING_PX = 14; // Generous touch radius around tag quads for canvas click hit-testing

// Translucent Turbo depth heatmap overlay & object keypoint marker constants.
const DEPTH_HEATMAP_ALPHA = 0.48;
const DEPTH_LUT_ENTRIES = 256;
const DEPTH_LUT_STRIDE = 3;
const DEPTH_STATS_PILL_INSET_X_PX = 12;
const DEPTH_STATS_PILL_INSET_Y_PX = 16;
const OBJECT_BOX_HALO_EXTRA_PX = 2.0;
const OBJECT_KEYPOINT_HALO_RADIUS_COMPACT_PX = 3.0;
const OBJECT_KEYPOINT_HALO_RADIUS_DETAIL_PX = 4.4;
const OBJECT_KEYPOINT_DOT_RADIUS_COMPACT_PX = 1.8;
const OBJECT_KEYPOINT_DOT_RADIUS_DETAIL_PX = 2.8;

/**
 * Precomputed 256-entry Google Research Turbo colormap LUT (Anton Mikhailov, 2019).
 * Maps preview_grid uint8 [0 = farthest .. 255 = nearest] smoothly from deep indigo
 * through cyan/green/yellow to warm orange/red with zero per-frame allocations.
 */
const TURBO_RGB_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(DEPTH_LUT_ENTRIES * DEPTH_LUT_STRIDE);
  for (let i = 0; i < DEPTH_LUT_ENTRIES; i++) {
    const x = i / (DEPTH_LUT_ENTRIES - 1);
    const r =
      0.13572138 +
      x *
        (4.6153926 +
          x *
            (-42.66032258 +
              x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
    const g =
      0.09140261 +
      x *
        (2.19418839 +
          x *
            (4.84296658 +
              x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
    const b =
      0.1066733 +
      x *
        (12.64194608 +
          x *
            (-60.58204836 +
              x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
    const off = i * DEPTH_LUT_STRIDE;
    lut[off] = Math.max(0, Math.min(255, Math.round(r * 255)));
    lut[off + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
    lut[off + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
  }
  return lut;
})();

export function sampleTurboRgb(value: number): [number, number, number] {
  const clamped = Number.isFinite(value)
    ? Math.max(0, Math.min(DEPTH_LUT_ENTRIES - 1, Math.round(value)))
    : 0;
  const off = clamped * DEPTH_LUT_STRIDE;
  return [TURBO_RGB_LUT[off], TURBO_RGB_LUT[off + 1], TURBO_RGB_LUT[off + 2]];
}

// Reusable module-level offscreen canvas for smooth bilinear Turbo depth heatmaps.
let depthScratchCanvas: HTMLCanvasElement | null = null;
let depthScratchCtx: CanvasRenderingContext2D | null = null;
let depthScratchImageData: ImageData | null = null;
let depthScratchWidth = 0;
let depthScratchHeight = 0;
let depthScratchLastGrid: readonly number[] | null = null;

function syncDepthScratchCanvas(
  grid: readonly number[],
  w: number,
  h: number,
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || w <= 0 || h <= 0 || grid.length < w * h) {
    return null;
  }
  if (!depthScratchCanvas) {
    depthScratchCanvas = document.createElement('canvas');
    depthScratchCtx = depthScratchCanvas.getContext('2d');
  }
  const sc = depthScratchCanvas;
  const sctx = depthScratchCtx;
  if (!sc || !sctx) return null;

  if (sc.width !== w || sc.height !== h || depthScratchWidth !== w || depthScratchHeight !== h) {
    sc.width = w;
    sc.height = h;
    depthScratchWidth = w;
    depthScratchHeight = h;
    depthScratchImageData = sctx.createImageData(w, h);
    depthScratchLastGrid = null;
  }
  if (!depthScratchImageData) {
    depthScratchImageData = sctx.createImageData(w, h);
  }
  if (depthScratchLastGrid !== grid) {
    const dst = depthScratchImageData.data;
    const total = w * h;
    for (let i = 0, j = 0; i < total; i++, j += RGBA_CHANNELS) {
      const v = grid[i];
      const idx =
        typeof v === 'number' && Number.isFinite(v)
          ? Math.max(0, Math.min(DEPTH_LUT_ENTRIES - 1, Math.round(v)))
          : 0;
      const off = idx * DEPTH_LUT_STRIDE;
      dst[j] = TURBO_RGB_LUT[off];
      dst[j + 1] = TURBO_RGB_LUT[off + 1];
      dst[j + 2] = TURBO_RGB_LUT[off + 2];
      dst[j + 3] = GRAY8_ALPHA_OPAQUE;
    }
    sctx.putImageData(depthScratchImageData, 0, 0);
    depthScratchLastGrid = grid;
  }
  return sc;
}

function formatDepthUnitLabel(unit: string): string {
  const norm = unit.trim().toLowerCase();
  if (norm === 'm' || norm === 'meters' || norm === 'metric_m') return 'm';
  if (norm === 'inverse_depth') return 'inv';
  if (norm === 'relative') return 'rel';
  return unit.trim() || 'rel';
}

export function formatDepthStatsLabel(
  depth: DepthMapResult,
  frameSequence: number,
): string {
  const unitLabel = formatDepthUnitLabel(depth.unit);
  const centerStr = Number.isFinite(depth.center_value)
    ? depth.center_value.toFixed(2)
    : '—';
  const minStr = Number.isFinite(depth.min_value)
    ? depth.min_value.toFixed(2)
    : '—';
  const maxStr = Number.isFinite(depth.max_value)
    ? depth.max_value.toFixed(2)
    : '—';
  const lagFrames =
    depth.source_sequence > 0 && frameSequence > depth.source_sequence
      ? frameSequence - depth.source_sequence
      : 0;
  const lagSuffix = lagFrames > 0 ? ` · Δ${lagFrames}f` : '';
  return `DEPTH ${centerStr} ${unitLabel} (${minStr}–${maxStr} ${unitLabel})${lagSuffix}`;
}

/**
 * Resolves normalized `[x, y, w, h]` valid camera ROI inside a depth map (un-letterboxing).
 * Falls back to full frame `[0, 0, 1, 1]` when omitted or degenerate.
 */
export function resolveDepthValidRoi(
  depth: Pick<DepthMapResult, 'valid_roi'> | null | undefined,
): [number, number, number, number] {
  const roi = depth?.valid_roi;
  if (
    Array.isArray(roi) &&
    roi.length === 4 &&
    roi.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    const rx = Math.max(0, Math.min(1, roi[0]));
    const ry = Math.max(0, Math.min(1, roi[1]));
    const rw = Math.max(0, Math.min(1 - rx, roi[2]));
    const rh = Math.max(0, Math.min(1 - ry, roi[3]));
    if (rw > 0 && rh > 0) {
      return [rx, ry, rw, rh];
    }
  }
  return [0, 0, 1, 1];
}

function drawDepthHeatmapOverlay(
  ctx: CanvasRenderingContext2D,
  depth: DepthMapResult,
  videoRect: Rect,
  rotDeg: CameraDisplayRotation,
): void {
  const grid = depth.preview_grid;
  const gw = depth.preview_width;
  const gh = depth.preview_height;
  if (!grid || gw <= 0 || gh <= 0 || grid.length < gw * gh) return;

  const [rx, ry, rw, rh] = resolveDepthValidRoi(depth);
  const vcx = videoRect.x + videoRect.w * 0.5;
  const vcy = videoRect.y + videoRect.h * 0.5;
  const drawW = rotDeg === 90 || rotDeg === 270 ? videoRect.h : videoRect.w;
  const drawH = rotDeg === 90 || rotDeg === 270 ? videoRect.w : videoRect.h;
  const originX = vcx - drawW * 0.5;
  const originY = vcy - drawH * 0.5;

  const scratch = syncDepthScratchCanvas(grid, gw, gh);
  ctx.save();
  if (rotDeg !== 0) {
    ctx.translate(vcx, vcy);
    ctx.rotate(rotDeg * DEG_TO_RAD);
    ctx.translate(-vcx, -vcy);
  }
  ctx.globalAlpha = DEPTH_HEATMAP_ALPHA;
  if (scratch) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(
      scratch,
      rx * gw,
      ry * gh,
      rw * gw,
      rh * gh,
      originX,
      originY,
      drawW,
      drawH,
    );
  } else {
    // Headless / non-DOM canvas fallback (exact valid_roi crop, rotation & Turbo colors)
    const xStart = Math.max(0, Math.floor(rx * gw));
    const xEnd = Math.min(gw, Math.ceil((rx + rw) * gw));
    const yStart = Math.max(0, Math.floor(ry * gh));
    const yEnd = Math.min(gh, Math.ceil((ry + rh) * gh));
    for (let gy = yStart; gy < yEnd; gy++) {
      const v0 = Math.max(0, (gy / gh - ry) / rh);
      const v1 = Math.min(1, ((gy + 1) / gh - ry) / rh);
      if (v1 <= v0) continue;
      const y = originY + v0 * drawH;
      const cellH = (v1 - v0) * drawH;
      for (let gx = xStart; gx < xEnd; gx++) {
        const u0 = Math.max(0, (gx / gw - rx) / rw);
        const u1 = Math.min(1, ((gx + 1) / gw - rx) / rw);
        if (u1 <= u0) continue;
        const x = originX + u0 * drawW;
        const cellW = (u1 - u0) * drawW;
        const [r, g, b] = sampleTurboRgb(grid[gy * gw + gx]);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(x, y, cellW + 0.5, cellH + 0.5);
      }
    }
  }
  ctx.restore();
}

function drawDepthStatsPill(
  ctx: CanvasRenderingContext2D,
  depth: DepthMapResult,
  frameSequence: number,
  videoRect: Rect,
): void {
  const text = formatDepthStatsLabel(depth, frameSequence);
  const fontSize = 11;
  ctx.save();
  ctx.font = `700 ${fontSize}px ${MONO_FONT}`;
  const textW = ctx.measureText(text).width;
  const padX = Math.max(5, Math.round(fontSize * 0.5));
  const pillHalfW = Math.ceil(textW + padX * 2) * 0.5;
  drawPill(
    ctx,
    text,
    videoRect.x + DEPTH_STATS_PILL_INSET_X_PX + pillHalfW,
    videoRect.y + videoRect.h - DEPTH_STATS_PILL_INSET_Y_PX,
    'rgba(14, 19, 25, 0.88)',
    '#FFFFFF',
    '#38BDF8',
    fontSize,
    MONO_FONT,
    videoRect,
  );
  ctx.restore();
}

// Live checkerboard calibration lattice overlay palette & sizing (row-by-row rainbow coding).
const CHECKERBOARD_ROW_COLORS: readonly string[] = [
  '#EF4444', // Red (origin row 0)
  '#F97316', // Orange
  '#EAB308', // Yellow
  '#22C55E', // Green
  '#06B6D4', // Cyan
  '#3B82F6', // Blue
  '#8B5CF6', // Violet
  '#EC4899', // Magenta
];
const CHECKERBOARD_COL_LINE_WIDTH_COMPACT_PX = 1.0;
const CHECKERBOARD_COL_LINE_WIDTH_DETAIL_PX = 1.5;
const CHECKERBOARD_ROW_HALO_WIDTH_COMPACT_PX = 2.8;
const CHECKERBOARD_ROW_HALO_WIDTH_DETAIL_PX = 4.5;
const CHECKERBOARD_ROW_LINE_WIDTH_COMPACT_PX = 1.5;
const CHECKERBOARD_ROW_LINE_WIDTH_DETAIL_PX = 2.5;
const CHECKERBOARD_CORNER_HALO_RADIUS_COMPACT_PX = 3.0;
const CHECKERBOARD_CORNER_HALO_RADIUS_DETAIL_PX = 4.6;
const CHECKERBOARD_CORNER_DOT_RADIUS_COMPACT_PX = 1.9;
const CHECKERBOARD_CORNER_DOT_RADIUS_DETAIL_PX = 3.0;
const CHECKERBOARD_ORIGIN_RING_RADIUS_COMPACT_PX = 5.5;
const CHECKERBOARD_ORIGIN_RING_RADIUS_DETAIL_PX = 8.5;
const CHECKERBOARD_ORIGIN_RING_HALO_EXTRA_PX = 1.6;
const CHECKERBOARD_ORIGIN_RING_WIDTH_COMPACT_PX = 1.8;
const CHECKERBOARD_ORIGIN_RING_WIDTH_DETAIL_PX = 2.6;
const CHECKERBOARD_ORIGIN_LABEL_OFFSET_X_PX = 10;
const CHECKERBOARD_ORIGIN_LABEL_OFFSET_Y_PX = -8;
const CHECKERBOARD_ORIGIN_LABEL_FONT_PX = 11;
const CHECKERBOARD_ORIGIN_LABEL_STROKE_PX = 3;

// Asymmetric circles grid live preview overlay sizing.
const CIRCLES_DIAG_LINE_WIDTH_COMPACT_PX = 1.0;
const CIRCLES_DIAG_LINE_WIDTH_DETAIL_PX = 1.6;
const CIRCLES_ROW_HALO_WIDTH_COMPACT_PX = 2.6;
const CIRCLES_ROW_HALO_WIDTH_DETAIL_PX = 4.0;
const CIRCLES_ROW_LINE_WIDTH_COMPACT_PX = 1.4;
const CIRCLES_ROW_LINE_WIDTH_DETAIL_PX = 2.2;
const CIRCLES_TARGET_RING_RADIUS_COMPACT_PX = 4.2;
const CIRCLES_TARGET_RING_RADIUS_DETAIL_PX = 6.5;
const CIRCLES_TARGET_RING_WIDTH_COMPACT_PX = 1.4;
const CIRCLES_TARGET_RING_WIDTH_DETAIL_PX = 2.0;
const CIRCLES_TARGET_CENTER_RADIUS_COMPACT_PX = 1.4;
const CIRCLES_TARGET_CENTER_RADIUS_DETAIL_PX = 2.2;

export function computeFitRect(
  canvasW: number,
  canvasH: number,
  srcW: number,
  srcH: number,
  rotDeg: CameraDisplayRotation = 0,
): Rect {
  const effW = rotDeg === 90 || rotDeg === 270 ? srcH : srcW;
  const effH = rotDeg === 90 || rotDeg === 270 ? srcW : srcH;
  if (effW <= 0 || effH <= 0) {
    return {x: 0, y: 0, w: canvasW, h: canvasH};
  }
  const canvasAspect = canvasW / Math.max(1, canvasH);
  const srcAspect = effW / effH;
  if (Math.abs(canvasAspect - srcAspect) < ASPECT_MATCH_EPSILON) {
    return {x: 0, y: 0, w: canvasW, h: canvasH};
  }
  if (canvasAspect > srcAspect) {
    const h = canvasH;
    const w = h * srcAspect;
    return {x: (canvasW - w) * 0.5, y: 0, w, h};
  }
  const w = canvasW;
  const h = w / srcAspect;
  return {x: 0, y: (canvasH - h) * 0.5, w, h};
}

export function sourcePointToCanvasPoint(
  px: number,
  py: number,
  srcW: number,
  srcH: number,
  videoRect: Rect,
  rotDeg: CameraDisplayRotation,
): {x: number; y: number} {
  const u = px / Math.max(1, srcW);
  const v = py / Math.max(1, srcH);
  if (rotDeg === 90) {
    return {
      x: videoRect.x + (1 - v) * videoRect.w,
      y: videoRect.y + u * videoRect.h,
    };
  }
  if (rotDeg === 180) {
    return {
      x: videoRect.x + (1 - u) * videoRect.w,
      y: videoRect.y + (1 - v) * videoRect.h,
    };
  }
  if (rotDeg === 270) {
    return {
      x: videoRect.x + v * videoRect.w,
      y: videoRect.y + (1 - u) * videoRect.h,
    };
  }
  return {
    x: videoRect.x + u * videoRect.w,
    y: videoRect.y + v * videoRect.h,
  };
}

export function canvasPointToSourcePoint(
  cx: number,
  cy: number,
  srcW: number,
  srcH: number,
  videoRect: Rect,
  rotDeg: CameraDisplayRotation,
): {x: number; y: number} {
  const uPrime = (cx - videoRect.x) / Math.max(1, videoRect.w);
  const vPrime = (cy - videoRect.y) / Math.max(1, videoRect.h);
  let u = uPrime;
  let v = vPrime;
  if (rotDeg === 90) {
    u = vPrime;
    v = 1 - uPrime;
  } else if (rotDeg === 180) {
    u = 1 - uPrime;
    v = 1 - vPrime;
  } else if (rotDeg === 270) {
    u = 1 - vPrime;
    v = uPrime;
  }
  return {x: u * srcW, y: v * srcH};
}

function formatAgeMs(ageMs: number): string {
  if (ageMs >= AGE_COARSE_SECONDS_THRESHOLD_MS) return `${(ageMs / MS_PER_S).toFixed(1)} s`;
  if (ageMs >= MS_PER_S) return `${(ageMs / MS_PER_S).toFixed(2)} s`;
  return `${Math.round(ageMs)} ms`;
}

/**
 * Ensures the camera buffer's reusable RGBA ImageData + scratch canvas holds the
 * latest Gray8 pixels. Performs zero allocations on steady-state frames and skips
 * Gray8->RGBA conversion altogether if the frame has not changed.
 */
function syncBufferScratchCanvas(buf: CameraFrameBuffer): HTMLCanvasElement | null {
  const {width, height, pixels, pixelLength} = buf;
  if (width <= 0 || height <= 0 || pixelLength < width * height) return null;

  if (typeof document === 'undefined') {
    return null;
  }

  if (!buf.scratchCanvas) {
    buf.scratchCanvas = document.createElement('canvas');
    buf.scratchCtx = buf.scratchCanvas.getContext('2d', {alpha: false});
  }
  const sc = buf.scratchCanvas;
  const sctx = buf.scratchCtx;
  if (!sc || !sctx) return null;

  if (sc.width !== width || sc.height !== height) {
    sc.width = width;
    sc.height = height;
    buf.imageData = null;
    buf.rgbaWidth = 0;
    buf.rgbaHeight = 0;
    buf.lastUploadedPixelVersion = -1;
  }

  if (buf.lastUploadedPixelVersion !== buf.pixelVersion) {
    if (!buf.imageData || buf.rgbaWidth !== width || buf.rgbaHeight !== height) {
      buf.imageData = sctx.createImageData(width, height);
      buf.rgba = buf.imageData.data;
      buf.rgbaWidth = width;
      buf.rgbaHeight = height;
    }
    const dst = buf.imageData.data;
    const n = width * height;
    for (let i = 0, j = 0; i < n; i++, j += RGBA_CHANNELS) {
      const g = pixels[i];
      dst[j] = g;
      dst[j + 1] = g;
      dst[j + 2] = g;
      dst[j + 3] = GRAY8_ALPHA_OPAQUE;
    }
    sctx.putImageData(buf.imageData, 0, 0);
    buf.lastUploadedPixelVersion = buf.pixelVersion;
  }

  return sc;
}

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

function rectsOverlap(a: Rect, b: Rect, pad = DEFAULT_PILL_OVERLAP_PAD_PX): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

function drawPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  centerX: number,
  centerY: number,
  bgColor: string,
  textColor: string,
  borderColor: string | null,
  fontSize: number,
  fontFamily: string,
  bounds: Rect,
  placedRects?: Rect[],
): Rect {
  ctx.font = `700 ${fontSize}px ${fontFamily}`;
  const metrics = ctx.measureText(text);
  const padX = Math.max(5, Math.round(fontSize * 0.5));
  const padY = Math.max(3, Math.round(fontSize * 0.28));
  const bw = Math.ceil(metrics.width + padX * 2);
  const bh = Math.ceil(fontSize + padY * 2);

  const clampX = (x: number) =>
    Math.max(bounds.x + PILL_MARGIN_PX, Math.min(bounds.x + bounds.w - bw - PILL_MARGIN_PX, x));
  const clampY = (y: number) =>
    Math.max(bounds.y + PILL_MARGIN_PX, Math.min(bounds.y + bounds.h - bh - PILL_MARGIN_PX, y));

  const rx = clampX(centerX - bw * 0.5);
  let ry = clampY(centerY - bh * 0.5);

  if (placedRects && placedRects.length > 0) {
    const step = bh + PILL_STACK_GAP_PX;
    const offsets = [0, -step, step, -2 * step, 2 * step, -3 * step, 3 * step, -4 * step, 4 * step];
    for (const dy of offsets) {
      const candY = clampY(centerY - bh * 0.5 + dy);
      const cand: Rect = {x: rx, y: candY, w: bw, h: bh};
      if (!placedRects.some((r) => rectsOverlap(cand, r, DEFAULT_PILL_OVERLAP_PAD_PX))) {
        ry = candY;
        break;
      }
    }
  }

  const placed: Rect = {x: rx, y: ry, w: bw, h: bh};
  if (placedRects) {
    placedRects.push(placed);
  }

  // Draw crisp leader tick if pill was nudged away from anchor center
  const pillMidY = ry + bh * 0.5;
  if (placedRects && Math.abs(pillMidY - centerY) > bh * PILL_NUDGE_LEADER_RATIO) {
    const edgeY = pillMidY < centerY ? ry + bh : ry;
    ctx.save();
    ctx.strokeStyle = borderColor ?? 'rgba(255, 255, 255, 0.75)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(rx + bw * 0.5, edgeY);
    ctx.stroke();
    ctx.restore();
  }

  drawRoundedRect(ctx, rx, ry, bw, bh, PILL_RADIUS_PX);
  ctx.fillStyle = bgColor;
  ctx.fill();
  if (borderColor) {
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }

  ctx.fillStyle = textColor;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, rx + bw * 0.5, ry + bh * 0.5 + 0.5);
  return placed;
}

function drawCalibrationOriginReticle(
  ctx: CanvasRenderingContext2D,
  origin: {x: number; y: number},
  label: string,
  compact: boolean,
): void {
  const ringR = compact
    ? CHECKERBOARD_ORIGIN_RING_RADIUS_COMPACT_PX
    : CHECKERBOARD_ORIGIN_RING_RADIUS_DETAIL_PX;
  const ringW = compact
    ? CHECKERBOARD_ORIGIN_RING_WIDTH_COMPACT_PX
    : CHECKERBOARD_ORIGIN_RING_WIDTH_DETAIL_PX;
  ctx.beginPath();
  ctx.arc(origin.x, origin.y, ringR, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(14, 19, 25, 0.90)';
  ctx.lineWidth = ringW + CHECKERBOARD_ORIGIN_RING_HALO_EXTRA_PX;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(origin.x, origin.y, ringR, 0, Math.PI * 2);
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = ringW;
  ctx.stroke();

  if (!compact) {
    ctx.font = `700 ${CHECKERBOARD_ORIGIN_LABEL_FONT_PX}px ${MONO_FONT}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    const lx = origin.x + CHECKERBOARD_ORIGIN_LABEL_OFFSET_X_PX;
    const ly = origin.y + CHECKERBOARD_ORIGIN_LABEL_OFFSET_Y_PX;
    ctx.lineWidth = CHECKERBOARD_ORIGIN_LABEL_STROKE_PX;
    ctx.strokeStyle = 'rgba(14, 19, 25, 0.92)';
    ctx.strokeText(label, lx, ly);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, lx, ly);
  }
}

function drawRegularLatticePreview(
  ctx: CanvasRenderingContext2D,
  mapped: ReadonlyArray<{x: number; y: number} | null>,
  cols: number,
  rows: number,
  compact: boolean,
): void {
  const hasFullLattice =
    cols >= 2 &&
    rows >= 2 &&
    mapped.length === cols * rows &&
    mapped.every((p) => p !== null);

  if (hasFullLattice) {
    const pts = mapped as Array<{x: number; y: number}>;

    // Subtle column connectors reveal radial/tangential distortion along vertical grid lines.
    ctx.strokeStyle = 'rgba(233, 238, 244, 0.45)';
    ctx.lineWidth = compact
      ? CHECKERBOARD_COL_LINE_WIDTH_COMPACT_PX
      : CHECKERBOARD_COL_LINE_WIDTH_DETAIL_PX;
    ctx.beginPath();
    for (let c = 0; c < cols; c++) {
      ctx.moveTo(pts[c].x, pts[c].y);
      for (let r = 1; r < rows; r++) {
        const pt = pts[r * cols + c];
        ctx.lineTo(pt.x, pt.y);
      }
    }
    ctx.stroke();

    // Row-by-row color-coded lattice lines with dark contrast halo beneath.
    const haloW = compact
      ? CHECKERBOARD_ROW_HALO_WIDTH_COMPACT_PX
      : CHECKERBOARD_ROW_HALO_WIDTH_DETAIL_PX;
    const lineW = compact
      ? CHECKERBOARD_ROW_LINE_WIDTH_COMPACT_PX
      : CHECKERBOARD_ROW_LINE_WIDTH_DETAIL_PX;
    for (let r = 0; r < rows; r++) {
      const rowColor = CHECKERBOARD_ROW_COLORS[r % CHECKERBOARD_ROW_COLORS.length];
      const traceRow = () => {
        ctx.beginPath();
        const first = pts[r * cols];
        ctx.moveTo(first.x, first.y);
        for (let c = 1; c < cols; c++) {
          const pt = pts[r * cols + c];
          ctx.lineTo(pt.x, pt.y);
        }
      };
      traceRow();
      ctx.strokeStyle = 'rgba(14, 19, 25, 0.84)';
      ctx.lineWidth = haloW;
      ctx.stroke();

      traceRow();
      ctx.strokeStyle = rowColor;
      ctx.lineWidth = lineW;
      ctx.stroke();
    }
  }

  // Crisp corner circles color-coded by row.
  const haloR = compact
    ? CHECKERBOARD_CORNER_HALO_RADIUS_COMPACT_PX
    : CHECKERBOARD_CORNER_HALO_RADIUS_DETAIL_PX;
  const dotR = compact
    ? CHECKERBOARD_CORNER_DOT_RADIUS_COMPACT_PX
    : CHECKERBOARD_CORNER_DOT_RADIUS_DETAIL_PX;
  for (let i = 0; i < mapped.length; i++) {
    const pt = mapped[i];
    if (!pt) continue;
    const rowIdx = cols > 0 ? Math.floor(i / cols) : 0;
    const color = CHECKERBOARD_ROW_COLORS[rowIdx % CHECKERBOARD_ROW_COLORS.length];
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, haloR, 0, Math.PI * 2);
    ctx.fillStyle = '#0c0d0e';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, dotR, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  const origin = mapped[0];
  if (origin) {
    drawCalibrationOriginReticle(ctx, origin, '0', compact);
  }
}

function drawCharucoPreview(
  ctx: CanvasRenderingContext2D,
  mapped: ReadonlyArray<{x: number; y: number} | null>,
  cornerIds: readonly number[] | undefined,
  innerCols: number,
  innerRows: number,
  compact: boolean,
): void {
  const hasValidIds =
    Array.isArray(cornerIds) &&
    cornerIds.length === mapped.length &&
    innerCols >= 2 &&
    innerRows >= 2;
  if (!hasValidIds) {
    drawRegularLatticePreview(ctx, mapped, innerCols, innerRows, compact);
    return;
  }

  const maxCornerId = innerCols * innerRows;
  const byId = new Map<number, {x: number; y: number; ic: number; ir: number}>();
  let minDetectedId = Infinity;
  for (let i = 0; i < mapped.length; i++) {
    const pt = mapped[i];
    const id = cornerIds[i];
    if (
      !pt ||
      typeof id !== 'number' ||
      !Number.isInteger(id) ||
      id < 0 ||
      id >= maxCornerId
    ) {
      continue;
    }
    byId.set(id, {x: pt.x, y: pt.y, ic: id % innerCols, ir: Math.floor(id / innerCols)});
    if (id < minDetectedId) minDetectedId = id;
  }

  if (byId.size === 0) return;

  // Vertical neighbor segments (ic, ir) <-> (ic, ir + 1) ONLY where both corners are detected.
  ctx.strokeStyle = 'rgba(233, 238, 244, 0.45)';
  ctx.lineWidth = compact
    ? CHECKERBOARD_COL_LINE_WIDTH_COMPACT_PX
    : CHECKERBOARD_COL_LINE_WIDTH_DETAIL_PX;
  ctx.beginPath();
  for (const [id, pt] of byId) {
    if (pt.ir + 1 < innerRows) {
      const below = byId.get(id + innerCols);
      if (below) {
        ctx.moveTo(pt.x, pt.y);
        ctx.lineTo(below.x, below.y);
      }
    }
  }
  ctx.stroke();

  // Horizontal neighbor segments (ic, ir) <-> (ic + 1, ir) color-coded per row, skipping gaps.
  const haloW = compact
    ? CHECKERBOARD_ROW_HALO_WIDTH_COMPACT_PX
    : CHECKERBOARD_ROW_HALO_WIDTH_DETAIL_PX;
  const lineW = compact
    ? CHECKERBOARD_ROW_LINE_WIDTH_COMPACT_PX
    : CHECKERBOARD_ROW_LINE_WIDTH_DETAIL_PX;
  for (let ir = 0; ir < innerRows; ir++) {
    const rowColor = CHECKERBOARD_ROW_COLORS[ir % CHECKERBOARD_ROW_COLORS.length];
    const segments: Array<[{x: number; y: number}, {x: number; y: number}]> = [];
    for (let ic = 0; ic + 1 < innerCols; ic++) {
      const a = byId.get(ir * innerCols + ic);
      const b = byId.get(ir * innerCols + ic + 1);
      if (a && b) {
        segments.push([a, b]);
      }
    }
    if (segments.length === 0) continue;

    const traceRowSegments = () => {
      ctx.beginPath();
      for (const [a, b] of segments) {
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
    };
    traceRowSegments();
    ctx.strokeStyle = 'rgba(14, 19, 25, 0.84)';
    ctx.lineWidth = haloW;
    ctx.stroke();

    traceRowSegments();
    ctx.strokeStyle = rowColor;
    ctx.lineWidth = lineW;
    ctx.stroke();
  }

  // Crisp corner markers color-coded by board row.
  const haloR = compact
    ? CHECKERBOARD_CORNER_HALO_RADIUS_COMPACT_PX
    : CHECKERBOARD_CORNER_HALO_RADIUS_DETAIL_PX;
  const dotR = compact
    ? CHECKERBOARD_CORNER_DOT_RADIUS_COMPACT_PX
    : CHECKERBOARD_CORNER_DOT_RADIUS_DETAIL_PX;
  for (const pt of byId.values()) {
    const color = CHECKERBOARD_ROW_COLORS[pt.ir % CHECKERBOARD_ROW_COLORS.length];
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, haloR, 0, Math.PI * 2);
    ctx.fillStyle = '#0c0d0e';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, dotR, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  // Origin reticle at corner ID 0 if visible, else at the lowest detected corner ID.
  const anchorId = byId.has(0) ? 0 : minDetectedId;
  const anchor = byId.get(anchorId);
  if (anchor) {
    drawCalibrationOriginReticle(
      ctx,
      anchor,
      anchorId === 0 ? '0' : `#${anchorId}`,
      compact,
    );
  }
}

function drawAsymmetricCirclesPreview(
  ctx: CanvasRenderingContext2D,
  mapped: ReadonlyArray<{x: number; y: number} | null>,
  cols: number,
  rows: number,
  compact: boolean,
): void {
  const hasFullGrid =
    cols >= 2 &&
    rows >= 2 &&
    mapped.length === cols * rows &&
    mapped.every((p) => p !== null);

  if (hasFullGrid) {
    const pts = mapped as Array<{x: number; y: number}>;

    // Staggered diagonal connectors matching OpenCV CALIB_CB_ASYMMETRIC_GRID topology:
    // even row r connects (c, r) -> (c, r+1) and (c-1, r+1); odd row r -> (c, r+1) and (c+1, r+1).
    ctx.strokeStyle = 'rgba(45, 212, 168, 0.55)';
    ctx.lineWidth = compact
      ? CIRCLES_DIAG_LINE_WIDTH_COMPACT_PX
      : CIRCLES_DIAG_LINE_WIDTH_DETAIL_PX;
    ctx.beginPath();
    for (let r = 0; r + 1 < rows; r++) {
      const isEvenRow = r % 2 === 0;
      for (let c = 0; c < cols; c++) {
        const src = pts[r * cols + c];
        const sameColNext = pts[(r + 1) * cols + c];
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(sameColNext.x, sameColNext.y);
        const diagCol = isEvenRow ? c - 1 : c + 1;
        if (diagCol >= 0 && diagCol < cols) {
          const diagNext = pts[(r + 1) * cols + diagCol];
          ctx.moveTo(src.x, src.y);
          ctx.lineTo(diagNext.x, diagNext.y);
        }
      }
    }
    ctx.stroke();

    // Within-row horizontal connectors (2*spacing pitch) with contrast halo.
    const traceRows = () => {
      ctx.beginPath();
      for (let r = 0; r < rows; r++) {
        const first = pts[r * cols];
        ctx.moveTo(first.x, first.y);
        for (let c = 1; c < cols; c++) {
          const pt = pts[r * cols + c];
          ctx.lineTo(pt.x, pt.y);
        }
      }
    };
    traceRows();
    ctx.strokeStyle = 'rgba(14, 19, 25, 0.80)';
    ctx.lineWidth = compact
      ? CIRCLES_ROW_HALO_WIDTH_COMPACT_PX
      : CIRCLES_ROW_HALO_WIDTH_DETAIL_PX;
    ctx.stroke();

    traceRows();
    ctx.strokeStyle = '#06B6D4';
    ctx.lineWidth = compact
      ? CIRCLES_ROW_LINE_WIDTH_COMPACT_PX
      : CIRCLES_ROW_LINE_WIDTH_DETAIL_PX;
    ctx.stroke();
  }

  // Cyan/emerald target rings around every detected circle center.
  const targetR = compact
    ? CIRCLES_TARGET_RING_RADIUS_COMPACT_PX
    : CIRCLES_TARGET_RING_RADIUS_DETAIL_PX;
  const targetW = compact
    ? CIRCLES_TARGET_RING_WIDTH_COMPACT_PX
    : CIRCLES_TARGET_RING_WIDTH_DETAIL_PX;
  const centerR = compact
    ? CIRCLES_TARGET_CENTER_RADIUS_COMPACT_PX
    : CIRCLES_TARGET_CENTER_RADIUS_DETAIL_PX;
  for (let i = 0; i < mapped.length; i++) {
    const pt = mapped[i];
    if (!pt) continue;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, targetR, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(14, 19, 25, 0.88)';
    ctx.lineWidth = targetW + CHECKERBOARD_ORIGIN_RING_HALO_EXTRA_PX;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, targetR, 0, Math.PI * 2);
    ctx.strokeStyle = '#2DD4A8';
    ctx.lineWidth = targetW;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, centerR, 0, Math.PI * 2);
    ctx.fillStyle = '#06B6D4';
    ctx.fill();
  }

  const origin = mapped[0];
  if (origin) {
    drawCalibrationOriginReticle(ctx, origin, '0', compact);
  }
}

function drawCalibrationTargetPreviewOverlay(
  ctx: CanvasRenderingContext2D,
  videoRect: Rect,
  srcW: number,
  srcH: number,
  cameraState: CameraState,
  compact: boolean,
  rotDeg: CameraDisplayRotation,
): void {
  const sess = cameraState.calibration_session;
  const boardType = sess?.board_spec?.board_type;
  if (
    !sess?.active ||
    (boardType !== 'checkerboard' &&
      boardType !== 'charuco' &&
      boardType !== 'asymmetric_circles')
  ) {
    return;
  }
  const rawCorners = sess.live_preview_corners;
  if (!Array.isArray(rawCorners) || rawCorners.length === 0) return;

  const mapped: Array<{x: number; y: number} | null> = rawCorners.map((pt) => {
    if (
      !Array.isArray(pt) ||
      pt.length < 2 ||
      typeof pt[0] !== 'number' ||
      typeof pt[1] !== 'number' ||
      !Number.isFinite(pt[0]) ||
      !Number.isFinite(pt[1])
    ) {
      return null;
    }
    return sourcePointToCanvasPoint(pt[0], pt[1], srcW, srcH, videoRect, rotDeg);
  });

  const cols = Math.trunc(sess.board_spec!.cols);
  const rows = Math.trunc(sess.board_spec!.rows);

  ctx.save();
  ctx.setLineDash([]);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (boardType === 'charuco') {
    drawCharucoPreview(
      ctx,
      mapped,
      sess.live_preview_corner_ids,
      Math.max(0, cols - 1),
      Math.max(0, rows - 1),
      compact,
    );
  } else if (boardType === 'asymmetric_circles') {
    drawAsymmetricCirclesPreview(ctx, mapped, cols, rows, compact);
  } else {
    drawRegularLatticePreview(ctx, mapped, cols, rows, compact);
  }

  ctx.restore();
}

// Subtle calibration grid corner bracket sizing and non-occluding cell mark padding.
const CAL_TARGET_BRACKET_MIN_PX = 10;
const CAL_TARGET_BRACKET_MAX_PX = 20;
const CAL_TARGET_BRACKET_RATIO = 0.18;
const CAL_CELL_INSET_PX = 2;
const CAL_CELL_MARK_PAD_PX = 8;

function drawCalibrationOverlay(
  ctx: CanvasRenderingContext2D,
  videoRect: Rect,
  srcW: number,
  srcH: number,
  cameraState: CameraState,
  compact: boolean,
  rotDeg: CameraDisplayRotation,
): void {
  const sess = cameraState.calibration_session;
  if (!sess?.active) return;

  const grid = flattenCoverageGrid(sess.coverage_grid);
  const cellW = videoRect.w / CALIBRATION_GRID_DIM;
  const cellH = videoRect.h / CALIBRATION_GRID_DIM;
  const targetCell = findHighlightedTargetCell(sess, rotDeg);

  ctx.save();
  // 1. Subtle cell tints (required >= 1 vs optional extra >= 2) and crisp target zone highlight.
  for (let sr = 0; sr < CALIBRATION_GRID_DIM; sr++) {
    for (let sc = 0; sc < CALIBRATION_GRID_DIM; sc++) {
      const idx = sr * CALIBRATION_GRID_DIM + sc;
      const count = grid[idx] ?? 0;
      const disp = sensorToDisplayCell(sr, sc, rotDeg);
      const x = videoRect.x + disp.col * cellW;
      const y = videoRect.y + disp.row * cellH;
      const isTarget =
        targetCell !== null &&
        targetCell.displayRow === disp.row &&
        targetCell.displayCol === disp.col;

      if (count >= CALIBRATION_CELL_COVERED_SAMPLES) {
        ctx.fillStyle = 'rgba(45, 212, 168, 0.10)';
        ctx.fillRect(x, y, cellW, cellH);
      } else if (count >= CALIBRATION_CELL_REQUIRED_SAMPLES) {
        ctx.fillStyle = 'rgba(45, 212, 168, 0.05)';
        ctx.fillRect(x, y, cellW, cellH);
      } else if (isTarget) {
        ctx.fillStyle = 'rgba(96, 165, 250, 0.09)';
        ctx.fillRect(x, y, cellW, cellH);
      }

      if (!compact && count >= CALIBRATION_CELL_REQUIRED_SAMPLES) {
        // Tuck small coverage indicator softly into the top-left corner of the cell
        // so the center of every cell stays clear for the physical board.
        const markText = count >= CALIBRATION_CELL_COVERED_SAMPLES ? `✓ ${count}` : '✓';
        ctx.font = `600 11px ${MONO_FONT}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(14, 19, 25, 0.72)';
        ctx.strokeText(markText, x + CAL_CELL_MARK_PAD_PX, y + CAL_CELL_MARK_PAD_PX);
        ctx.fillStyle =
          count >= CALIBRATION_CELL_COVERED_SAMPLES
            ? 'rgba(45, 212, 168, 0.92)'
            : 'rgba(45, 212, 168, 0.72)';
        ctx.fillText(markText, x + CAL_CELL_MARK_PAD_PX, y + CAL_CELL_MARK_PAD_PX);
      }
    }
  }

  // 2. Low-opacity interior 3x3 guide hairlines (keeps edges & corners unobstructed).
  ctx.setLineDash([]);
  ctx.strokeStyle = 'rgba(233, 238, 244, 0.22)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < CALIBRATION_GRID_DIM; i++) {
    const gx = videoRect.x + i * cellW;
    ctx.moveTo(gx, videoRect.y);
    ctx.lineTo(gx, videoRect.y + videoRect.h);
    const gy = videoRect.y + i * cellH;
    ctx.moveTo(videoRect.x, gy);
    ctx.lineTo(videoRect.x + videoRect.w, gy);
  }
  ctx.stroke();

  // 3. Highlight the next requested zone cleanly with thin corner brackets & subtle outline.
  if (targetCell) {
    const tx = videoRect.x + targetCell.displayCol * cellW + CAL_CELL_INSET_PX;
    const ty = videoRect.y + targetCell.displayRow * cellH + CAL_CELL_INSET_PX;
    const tw = Math.max(0, cellW - CAL_CELL_INSET_PX * 2);
    const th = Math.max(0, cellH - CAL_CELL_INSET_PX * 2);
    const arm = Math.max(
      CAL_TARGET_BRACKET_MIN_PX,
      Math.min(CAL_TARGET_BRACKET_MAX_PX, Math.min(tw, th) * CAL_TARGET_BRACKET_RATIO),
    );

    ctx.strokeStyle = 'rgba(96, 165, 250, 0.45)';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(tx, ty, tw, th);

    ctx.setLineDash([]);
    ctx.strokeStyle = '#60A5FA';
    ctx.lineWidth = compact ? 1.5 : 2.2;
    ctx.beginPath();
    // Top-left bracket
    ctx.moveTo(tx, ty + arm);
    ctx.lineTo(tx, ty);
    ctx.lineTo(tx + arm, ty);
    // Top-right bracket
    ctx.moveTo(tx + tw - arm, ty);
    ctx.lineTo(tx + tw, ty);
    ctx.lineTo(tx + tw, ty + arm);
    // Bottom-right bracket
    ctx.moveTo(tx + tw, ty + th - arm);
    ctx.lineTo(tx + tw, ty + th);
    ctx.lineTo(tx + tw - arm, ty + th);
    // Bottom-left bracket
    ctx.moveTo(tx + arm, ty + th);
    ctx.lineTo(tx, ty + th);
    ctx.lineTo(tx, ty + th - arm);
    ctx.stroke();
  }

  // 4. Live calibration target overlay (checkerboard, partial-occlusion ChArUco, asymmetric circles)
  drawCalibrationTargetPreviewOverlay(
    ctx,
    videoRect,
    srcW,
    srcH,
    cameraState,
    compact,
    rotDeg,
  );
  ctx.restore();
}

function drawCriticalBanner(
  ctx: CanvasRenderingContext2D,
  bounds: Rect,
  title: string,
  subtitle: string,
  accentColor: string,
  compact: boolean,
): void {
  ctx.save();
  // Darkened frame veil so stale/disconnected video never looks live
  ctx.fillStyle = 'rgba(11, 15, 22, 0.86)';
  ctx.fillRect(bounds.x, bounds.y, bounds.w, bounds.h);

  // High-contrast top & bottom hazard bars
  const stripeH = compact ? 4 : 6;
  ctx.fillStyle = accentColor;
  ctx.fillRect(bounds.x, bounds.y, bounds.w, stripeH);
  ctx.fillRect(bounds.x, bounds.y + bounds.h - stripeH, bounds.w, stripeH);

  // Centered high-contrast status placard (nudged slightly down in compact thumbnails to balance top card alert bar)
  const cardW = Math.min(bounds.w - (compact ? 24 : 48), compact ? 268 : 520);
  const cardH = compact ? (subtitle ? 50 : 34) : subtitle ? 74 : 46;
  const cx = bounds.x + (bounds.w - cardW) * 0.5;
  const minCy = bounds.y + stripeH + 6;
  const maxCy = Math.max(minCy, bounds.y + bounds.h - stripeH - cardH - 6);
  const rawCy = bounds.y + (bounds.h - cardH) * 0.5 + (compact ? 12 : 0);
  const cy = Math.max(minCy, Math.min(maxCy, rawCy));

  drawRoundedRect(ctx, cx, cy, cardW, cardH, 6);
  ctx.fillStyle = 'rgba(17, 22, 29, 0.96)';
  ctx.fill();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 1.75;
  ctx.stroke();

  ctx.fillStyle = '#FFFFFF';
  ctx.font = `700 ${compact ? 12 : 16}px ${MONO_FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(
    title,
    cx + cardW * 0.5,
    subtitle ? cy + (compact ? 17 : 26) : cy + cardH * 0.5,
    cardW - 20,
  );

  if (subtitle) {
    ctx.fillStyle = '#CBD2DA';
    ctx.font = `500 ${compact ? 10 : 12}px ${SANS_FONT}`;
    ctx.fillText(
      subtitle,
      cx + cardW * 0.5,
      cy + (compact ? 35 : 52),
      cardW - 22,
    );
  }
  ctx.restore();
}

function drawTagOverlay(
  ctx: CanvasRenderingContext2D,
  tag: TagDetection,
  result: FrameResult,
  unknownSet: Set<number>,
  videoRect: Rect,
  srcW: number,
  srcH: number,
  rotDeg: CameraDisplayRotation,
  options: CameraRenderOptions,
  placedLabelRects: Rect[],
  calibrationMinimal = false,
): void {
  const isUnknown =
    !calibrationMinimal &&
    (tag.in_layout === false ||
      tag.reject_reason === 'not_in_layout' ||
      unknownSet.has(tag.tag_id));
  const isHighAmbiguity =
    !calibrationMinimal &&
    !isUnknown &&
    (tag.reject_reason === 'ambiguity' ||
      tag.ambiguity > HIGH_AMBIGUITY_RATIO_THRESHOLD ||
      (tag.valid && result.pose_trust === 'high_ambiguity'));
  const isRejected = !calibrationMinimal && !isUnknown && !isHighAmbiguity && !tag.valid;
  if (isRejected && !options.showRejected) return;

  const c = tag.corners_px;
  if (!c || c.length < QUAD_CORNER_COORDS) return;

  const isSingleTagRejected =
    !calibrationMinimal &&
    !isUnknown &&
    tag.valid &&
    !isHighAmbiguity &&
    result.pose_trust === 'single_tag_rejected';
  const isSingleTag =
    !calibrationMinimal &&
    !isUnknown &&
    tag.valid &&
    !isHighAmbiguity &&
    !isSingleTagRejected &&
    (result.is_single_tag || result.pose_trust === 'single_tag_low_trust');
  const isSelected = !calibrationMinimal && options.selectedTagId === tag.tag_id;
  const compact = Boolean(options.compact);

  const p0 = sourcePointToCanvasPoint(c[0], c[1], srcW, srcH, videoRect, rotDeg);
  const p1 = sourcePointToCanvasPoint(c[2], c[3], srcW, srcH, videoRect, rotDeg);
  const p2 = sourcePointToCanvasPoint(c[4], c[5], srcW, srcH, videoRect, rotDeg);
  const p3 = sourcePointToCanvasPoint(c[6], c[7], srcW, srcH, videoRect, rotDeg);
  const p0x = p0.x;
  const p0y = p0.y;
  const p1x = p1.x;
  const p1y = p1.y;
  const p2x = p2.x;
  const p2y = p2.y;
  const p3x = p3.x;
  const p3y = p3.y;

  const traceQuad = () => {
    ctx.beginPath();
    ctx.moveTo(p0x, p0y);
    ctx.lineTo(p1x, p1y);
    ctx.lineTo(p2x, p2y);
    ctx.lineTo(p3x, p3y);
    ctx.closePath();
  };

  ctx.save();
  if (options.showQuads) {
    // Dark contrast halo beneath stroke so outline is legible over bright white or dark black
    traceQuad();
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(14, 19, 25, 0.88)';
    ctx.lineWidth = (compact ? 3.5 : 5.2) + (isSelected ? 2 : 0);
    ctx.lineJoin = 'round';
    ctx.stroke();

    // Semantic stroke (dashed amber for high ambiguity / single-tag; dashed red for unknown)
    traceQuad();
    if (isUnknown) {
      ctx.strokeStyle = '#F87171';
      ctx.setLineDash([7, 4]);
      ctx.lineWidth = compact ? 2.2 : 3.2;
    } else if (isHighAmbiguity || isSingleTag) {
      ctx.strokeStyle = '#F59E0B';
      ctx.setLineDash([8, 5]);
      ctx.lineWidth = compact ? 2.2 : 3.2;
    } else if (isRejected) {
      ctx.strokeStyle = '#EF4444';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = compact ? 1.5 : 2.0;
    } else {
      ctx.strokeStyle = isSelected ? '#60A5FA' : '#2DD4A8';
      ctx.setLineDash([]);
      ctx.lineWidth = compact ? 2.0 : isSelected ? 3.5 : 2.8;
    }
    ctx.stroke();

    if (isSelected) {
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(96, 165, 250, 0.14)';
      ctx.fill();
    }
  }

  // Corner indices 0..3 (detail mode)
  ctx.setLineDash([]);
  if ((options.showCornerIndices || isSelected) && !compact) {
    const pts: [number, number][] = [
      [p0x, p0y],
      [p1x, p1y],
      [p2x, p2y],
      [p3x, p3y],
    ];
    ctx.font = `700 11px ${MONO_FONT}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    for (let i = 0; i < QUAD_CORNER_COUNT; i++) {
      const [px, py] = pts[i];
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#0c0d0e';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = isHighAmbiguity || isSingleTag ? '#F59E0B' : isUnknown ? '#F87171' : '#2DD4A8';
      ctx.fill();

      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(14, 19, 25, 0.92)';
      ctx.strokeText(String(i), px + 5, py - 3);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(String(i), px + 5, py - 3);
    }
  }

  // Tag ID + distance (m) + pose ambiguity + trust warning badges (suppressed during calibration)
  if (options.showTagIds && !calibrationMinimal) {
    const center = sourcePointToCanvasPoint(
      tag.center_px[0],
      tag.center_px[1],
      srcW,
      srcH,
      videoRect,
      rotDeg,
    );
    const cx = center.x;
    const cy = center.y;

    const mainBg = isUnknown
      ? 'rgba(200, 30, 58, 0.94)'
      : isHighAmbiguity || isSingleTag
        ? 'rgba(180, 83, 9, 0.94)'
        : isRejected
          ? 'rgba(75, 85, 99, 0.92)'
          : isSelected
            ? 'rgba(0, 95, 204, 0.95)'
            : 'rgba(17, 22, 29, 0.90)';
    const mainBorder = isUnknown
      ? '#FCA5A5'
      : isHighAmbiguity || isSingleTag
        ? '#FCD34D'
        : isRejected
          ? '#9CA3AF'
          : '#2DD4A8';

    const rangeStr = Number.isFinite(tag.range_m) ? tag.range_m.toFixed(2) : '—';
    const ambStr = Number.isFinite(tag.ambiguity) ? tag.ambiguity.toFixed(2) : '—';
    const mainLabel = compact || !isSelected
      ? `#${tag.tag_id}`
      : `#${tag.tag_id}  ${rangeStr} m  amb ${ambStr}`;

    const mainRect = drawPill(
      ctx,
      mainLabel,
      cx,
      cy,
      mainBg,
      '#FFFFFF',
      mainBorder,
      compact || !isSelected ? 11 : 12,
      MONO_FONT,
      videoRect,
      placedLabelRects,
    );

    // Explicit warning sub-pill for untrusted / unknown tags
    let warnText: string | null = null;
    let warnBg = 'rgba(180, 83, 9, 0.96)';
    if (isUnknown) {
      warnText = 'NOT IN LAYOUT';
      warnBg = 'rgba(200, 30, 58, 0.96)';
    } else if (isHighAmbiguity) {
      warnText =
        result.is_single_tag || result.tags.length === 1
          ? 'HIGH AMBIGUITY · SINGLE-TAG'
          : 'HIGH AMBIGUITY';
      warnBg = 'rgba(180, 83, 9, 0.96)';
    } else if (isSingleTagRejected) {
      warnText = 'SINGLE-TAG REJECTED';
      warnBg = 'rgba(180, 83, 9, 0.96)';
    } else if (isSingleTag) {
      warnText = 'SINGLE-TAG';
      warnBg = 'rgba(180, 83, 9, 0.95)';
    } else if (isRejected && tag.reject_reason && !compact) {
      warnText = tag.reject_reason.toUpperCase();
      warnBg = 'rgba(127, 29, 29, 0.94)';
    }

    if (warnText) {
      drawPill(
        ctx,
        warnText,
        mainRect.x + mainRect.w * 0.5,
        mainRect.y + mainRect.h + (compact ? 10 : 12),
        warnBg,
        '#FFFFFF',
        '#FFFFFF',
        compact ? 9 : 10,
        MONO_FONT,
        videoRect,
        placedLabelRects,
      );
    }
  }

  ctx.restore();
}

/**
 * Pure Canvas 2D renderer for live/thumbnail camera streams.
 * Draws grayscale pixels, AprilTag overlays, calibration 3x3 coverage grid,
 * identify pulse frame, and unmistakable fault/stale status banners with ZERO DOM nodes per tag.
 */
export function renderCameraCanvas(
  ctx: CanvasRenderingContext2D,
  cameraBuffer: CameraFrameBuffer | undefined,
  cameraState: CameraState | null | undefined,
  options: CameraRenderOptions,
  nowMs: number,
): void {
  const cw = options.logicalWidth ?? ctx.canvas.width;
  const ch = options.logicalHeight ?? ctx.canvas.height;
  if (cw <= 0 || ch <= 0) return;

  const compact = Boolean(options.compact);
  const staleThreshold = options.staleThresholdMs ?? STALE_FRAME_THRESHOLD_MS;
  const result = cameraBuffer?.result ?? cameraState?.latest_result ?? null;

  const srcW =
    cameraBuffer?.sourceWidth ||
    result?.width ||
    cameraState?.negotiated_mode.width ||
    DEFAULT_STREAM_WIDTH_PX;
  const srcH =
    cameraBuffer?.sourceHeight ||
    result?.height ||
    cameraState?.negotiated_mode.height ||
    DEFAULT_STREAM_HEIGHT_PX;

  // Matte instrument background
  ctx.fillStyle = '#0c0d0e';
  ctx.fillRect(0, 0, cw, ch);

  const rotDeg = getCameraDisplayRotationDeg(cameraState?.extrinsics);
  const videoRect = computeFitRect(cw, ch, srcW, srcH, rotDeg);

  const isStreamPaused = cameraState?.stream?.enabled === false;
  const vcx = videoRect.x + videoRect.w * 0.5;
  const vcy = videoRect.y + videoRect.h * 0.5;
  const drawW = rotDeg === 90 || rotDeg === 270 ? videoRect.h : videoRect.w;
  const drawH = rotDeg === 90 || rotDeg === 270 ? videoRect.w : videoRect.h;

  // 1. Blit camera frame: decoded JPEG ImageBitmap when present, else Gray8 scratch canvas
  let hasImage = false;
  if (!isStreamPaused && cameraBuffer) {
    if (cameraBuffer.isJpegFrame && cameraBuffer.bitmap) {
      ctx.save();
      if (rotDeg !== 0) {
        ctx.translate(vcx, vcy);
        ctx.rotate(rotDeg * DEG_TO_RAD);
        ctx.translate(-vcx, -vcy);
      }
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(
        cameraBuffer.bitmap,
        vcx - drawW * 0.5,
        vcy - drawH * 0.5,
        drawW,
        drawH,
      );
      ctx.restore();
      hasImage = true;
    } else if (
      !cameraBuffer.isJpegFrame &&
      cameraBuffer.pixelLength > 0 &&
      cameraBuffer.width > 0 &&
      cameraBuffer.height > 0
    ) {
      const scratch = syncBufferScratchCanvas(cameraBuffer);
      if (scratch) {
        ctx.save();
        if (rotDeg !== 0) {
          ctx.translate(vcx, vcy);
          ctx.rotate(rotDeg * DEG_TO_RAD);
          ctx.translate(-vcx, -vcy);
        }
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(
          scratch,
          vcx - drawW * 0.5,
          vcy - drawH * 0.5,
          drawW,
          drawH,
        );
        ctx.restore();
        hasImage = true;
      } else if (cameraBuffer.imageData) {
        ctx.putImageData(cameraBuffer.imageData, 0, 0);
        hasImage = true;
      }
    }
  }

  if (!hasImage) {
    // Subtle neutral grid placeholder before first frame arrives
    ctx.strokeStyle = 'rgba(152, 166, 184, 0.10)';
    ctx.lineWidth = 1;
    const step = compact
      ? PLACEHOLDER_GRID_STEP_COMPACT_PX
      : PLACEHOLDER_GRID_STEP_DETAIL_PX;
    ctx.beginPath();
    for (let x = videoRect.x + step; x < videoRect.x + videoRect.w; x += step) {
      ctx.moveTo(x, videoRect.y);
      ctx.lineTo(x, videoRect.y + videoRect.h);
    }
    for (let y = videoRect.y + step; y < videoRect.y + videoRect.h; y += step) {
      ctx.moveTo(videoRect.x, y);
      ctx.lineTo(videoRect.x + videoRect.w, y);
    }
    ctx.stroke();
  }

  const isCalibrating = Boolean(cameraState?.calibration_session?.active);
  const activeCalBoard = cameraState?.calibration_session?.board_spec?.board_type;
  const isImageBasedCalBoard =
    isCalibrating &&
    (activeCalBoard === 'checkerboard' ||
      activeCalBoard === 'charuco' ||
      activeCalBoard === 'asymmetric_circles');

  // Compute live frame age & blocking hardware/disabled fault states upfront so offline streams
  // never render stale AprilTag/object pills underneath the centered critical status placard.
  const ageMs =
    options.frameAgeMs !== undefined
      ? options.frameAgeMs
      : cameraBuffer && cameraBuffer.lastPacketLocalMs > 0
        ? Math.max(cameraBuffer.serverFrameAgeMs, nowMs - cameraBuffer.lastPacketLocalMs)
        : cameraState?.frame_age_ms ?? 0;

  const isDisabled = cameraState ? !cameraState.enabled : false;
  const osFault = cameraState?.os_fault ?? cameraBuffer?.osFault ?? 'none';
  const isPermissionDenied = osFault === 'permission_denied';
  const isDeviceInUse = osFault === 'device_in_use';
  const isDisconnected =
    osFault === 'bus_dropped' || cameraState?.status === 'disconnected';
  const isOpenFailed = osFault === 'open_failed';
  const isStale =
    !isDisabled &&
    !isPermissionDenied &&
    !isDeviceInUse &&
    !isDisconnected &&
    !isOpenFailed &&
    (cameraState?.status === 'stale' || ageMs > staleThreshold);
  const hasBlockingOfflineFault =
    isDisabled || isPermissionDenied || isDeviceInUse || isDisconnected || isOpenFailed;

  // 1.5. Smooth translucent Turbo depth heatmap overlay (beneath detections/tags)
  if (
    options.showDepth &&
    !isCalibrating &&
    !hasBlockingOfflineFault &&
    result?.depth?.valid &&
    result.depth.preview_grid &&
    result.depth.preview_grid.length > 0
  ) {
    drawDepthHeatmapOverlay(ctx, result.depth, videoRect, rotDeg);
  }

  // 2. Optical center crosshair reticle (detail view, hidden during active calibration or offline faults)
  if (options.showCrosshair && !compact && !isCalibrating && !hasBlockingOfflineFault) {
    const cx = videoRect.x + videoRect.w * 0.5;
    const cy = videoRect.y + videoRect.h * 0.5;
    ctx.save();
    if (rotDeg !== 0) {
      ctx.translate(cx, cy);
      ctx.rotate(rotDeg * DEG_TO_RAD);
      ctx.translate(-cx, -cy);
    }
    ctx.strokeStyle = 'rgba(233, 238, 244, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(cx - CROSSHAIR_ARM_PX, cy);
    ctx.lineTo(cx + CROSSHAIR_ARM_PX, cy);
    ctx.moveTo(cx, cy - CROSSHAIR_ARM_PX);
    ctx.lineTo(cx, cy + CROSSHAIR_ARM_PX);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, CROSSHAIR_RADIUS_PX, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // 3. Generic 2D object & keypoint overlays (suppressed during active calibration or offline faults)
  if (
    options.showObjects &&
    !isCalibrating &&
    !hasBlockingOfflineFault &&
    result &&
    result.objects.length > 0
  ) {
    const placedObjectRects: Rect[] = [];
    const kpHaloR = compact
      ? OBJECT_KEYPOINT_HALO_RADIUS_COMPACT_PX
      : OBJECT_KEYPOINT_HALO_RADIUS_DETAIL_PX;
    const kpDotR = compact
      ? OBJECT_KEYPOINT_DOT_RADIUS_COMPACT_PX
      : OBJECT_KEYPOINT_DOT_RADIUS_DETAIL_PX;
    ctx.save();
    for (const obj of result.objects) {
      const [bx, by, bw, bh] = obj.bbox_px;
      const p1 = sourcePointToCanvasPoint(bx, by, srcW, srcH, videoRect, rotDeg);
      const p2 = sourcePointToCanvasPoint(
        bx + bw,
        by + bh,
        srcW,
        srcH,
        videoRect,
        rotDeg,
      );
      const x = Math.min(p1.x, p2.x);
      const y = Math.min(p1.y, p2.y);
      const w = Math.abs(p2.x - p1.x);
      const h = Math.abs(p2.y - p1.y);
      const strokeW = compact ? 1.8 : 2.2;
      drawRoundedRect(ctx, x, y, w, h, 4);
      ctx.strokeStyle = 'rgba(14, 19, 25, 0.85)';
      ctx.lineWidth = strokeW + OBJECT_BOX_HALO_EXTRA_PX;
      ctx.stroke();
      drawRoundedRect(ctx, x, y, w, h, 4);
      ctx.strokeStyle = '#60A5FA';
      ctx.lineWidth = strokeW;
      ctx.stroke();

      if (obj.points_px.length > 0) {
        for (const pt of obj.points_px) {
          if (
            !Array.isArray(pt) ||
            pt.length < 2 ||
            !Number.isFinite(pt[0]) ||
            !Number.isFinite(pt[1])
          ) {
            continue;
          }
          const kp = sourcePointToCanvasPoint(pt[0], pt[1], srcW, srcH, videoRect, rotDeg);
          ctx.beginPath();
          ctx.arc(kp.x, kp.y, kpHaloR, 0, Math.PI * 2);
          ctx.fillStyle = '#0c0d0e';
          ctx.fill();
          ctx.beginPath();
          ctx.arc(kp.x, kp.y, kpDotR, 0, Math.PI * 2);
          ctx.fillStyle = '#38BDF8';
          ctx.fill();
        }
      }

      if (!compact) {
        drawPill(
          ctx,
          `${obj.label} ${(obj.confidence * 100).toFixed(0)}%`,
          x + w * 0.5,
          Math.max(videoRect.y + 14, y - 12),
          'rgba(0, 95, 204, 0.90)',
          '#FFFFFF',
          '#93C5FD',
          11,
          SANS_FONT,
          videoRect,
          placedObjectRects,
        );
      }
    }
    ctx.restore();
  }

  // 4. AprilTag detection overlays (suppressed for image-based calibration boards and offline faults;
  //    kept minimal without noisy pose/layout diagnostics during tag-based calibration)
  const unknownIds = result?.unknown_tag_ids ?? [];
  const unknownSet = new Set<number>(unknownIds);
  if (result && result.tags.length > 0 && !isImageBasedCalBoard && !hasBlockingOfflineFault) {
    const placedLabelRects: Rect[] = [];
    const sortedTags =
      result.tags.length > 1
        ? [...result.tags].sort((a, b) => a.tag_id - b.tag_id)
        : result.tags;
    for (const tag of sortedTags) {
      drawTagOverlay(
        ctx,
        tag,
        result,
        unknownSet,
        videoRect,
        srcW,
        srcH,
        rotDeg,
        options,
        placedLabelRects,
        isCalibrating,
      );
    }
  }

  // 4.5. Depth stats pill (detail view, bottom-left inside videoRect)
  if (
    options.showDepth &&
    !compact &&
    !isCalibrating &&
    !hasBlockingOfflineFault &&
    !isStale &&
    result?.depth?.valid
  ) {
    drawDepthStatsPill(ctx, result.depth, result.sequence, videoRect);
  }

  // 5. Guided 3x3 calibration coverage grid & live checkerboard lattice overlay
  if (cameraState?.calibration_session?.active) {
    drawCalibrationOverlay(ctx, videoRect, srcW, srcH, cameraState, compact, rotDeg);
  }

  // 6. Blocking fault & status banners

  if (isDisabled) {
    drawCriticalBanner(
      ctx,
      videoRect,
      'CAMERA DISABLED',
      compact ? '' : 'Disabled in software — toggle Enable to resume',
      '#64748B',
      compact,
    );
  } else if (isPermissionDenied) {
    drawCriticalBanner(
      ctx,
      videoRect,
      'PERMISSION DENIED',
      compact
        ? 'Check macOS Camera Privacy'
        : 'Grant camera access in macOS System Settings > Privacy & Security > Camera',
      '#C81E3A',
      compact,
    );
  } else if (isDeviceInUse) {
    drawCriticalBanner(
      ctx,
      videoRect,
      'DEVICE IN USE',
      compact
        ? 'Locked by another app'
        : 'Camera is open in another application — close conflicting apps',
      '#C81E3A',
      compact,
    );
  } else if (isDisconnected) {
    drawCriticalBanner(
      ctx,
      videoRect,
      'UNPLUGGED / BUS DROP',
      compact
        ? `Age ${formatAgeMs(ageMs)}`
        : `Camera disconnected (${formatAgeMs(ageMs)} since last frame) — check USB cable`,
      '#C81E3A',
      compact,
    );
  } else if (isOpenFailed) {
    drawCriticalBanner(
      ctx,
      videoRect,
      'CAMERA OPEN FAILED',
      compact ? 'Hardware open error' : cameraState?.fault_message || 'Unable to open capture device',
      '#C81E3A',
      compact,
    );
  } else if (isStale) {
    drawCriticalBanner(
      ctx,
      videoRect,
      `STALE / FROZEN (${formatAgeMs(ageMs)})`,
      compact
        ? 'No fresh frames'
        : `Last new frame received ${formatAgeMs(ageMs)} ago (limit ${staleThreshold} ms)`,
      '#C81E3A',
      compact,
    );
  } else if (isStreamPaused) {
    drawPill(
      ctx,
      compact
        ? 'VIDEO PAUSED (0 kbps)'
        : 'VIDEO STREAM PAUSED (0 kbps) · DETECTION & NT4 ACTIVE',
      videoRect.x + videoRect.w * 0.5,
      videoRect.y + videoRect.h - (compact ? 16 : 24),
      'rgba(0, 95, 204, 0.90)',
      '#FFFFFF',
      '#60A5FA',
      compact ? 10 : 12,
      MONO_FONT,
      videoRect,
    );
  } else if (!hasImage) {
    drawPill(
      ctx,
      'WAITING FOR VIDEO STREAM…',
      videoRect.x + videoRect.w * 0.5,
      videoRect.y + videoRect.h * 0.5,
      'rgba(17, 22, 29, 0.90)',
      '#CBD2DA',
      '#3d4043',
      compact ? 11 : 13,
      MONO_FONT,
      videoRect,
    );
  }

  // 7. Persistent non-blocking warning ribbons for degraded live states
  const poseCapable =
    isCameraPoseCapable(cameraState) && result?.pose_trust !== 'no_apriltag';
  const calibrated =
    cameraState?.calibrated_for_resolution ??
    cameraBuffer?.calibratedForResolution ??
    result?.calibrated_for_resolution ??
    false;
  let topRibbonY = videoRect.y + (compact ? 14 : 20);

  if (
    poseCapable &&
    !isCalibrating &&
    !isDisabled &&
    !isDisconnected &&
    !isPermissionDenied &&
    !isDeviceInUse &&
    !calibrated
  ) {
    const resStr = `${srcW}×${srcH}`;
    drawPill(
      ctx,
      compact ? `UNCALIBRATED ${resStr}` : `UNCALIBRATED FOR ${resStr} — POSE OUTPUT DISABLED`,
      videoRect.x + videoRect.w * 0.5,
      topRibbonY,
      'rgba(180, 83, 9, 0.95)',
      '#FFFFFF',
      '#FCD34D',
      compact ? 10 : 12,
      MONO_FONT,
      videoRect,
    );
    topRibbonY += compact ? 22 : 28;
  }

  if (!isCalibrating && unknownIds.length > 0 && !isDisabled && !isDisconnected) {
    drawPill(
      ctx,
      compact
        ? `NOT IN LAYOUT (${unknownIds.length})`
        : `WRONG FIELD LAYOUT — UNKNOWN TAGS ${unknownIds.map((id) => `#${id}`).join(', ')}`,
      videoRect.x + videoRect.w * 0.5,
      topRibbonY,
      'rgba(200, 30, 58, 0.95)',
      '#FFFFFF',
      '#FCA5A5',
      compact ? 10 : 12,
      MONO_FONT,
      videoRect,
    );
  }

  // 8. Identify pulse frame (high-visibility hardware identification indicator)
  if (cameraState?.identify_active || cameraBuffer?.identifyActive) {
    ctx.save();
    const pulse = options.reducedMotion
      ? 1.0
      : IDENTIFY_PULSE_BASE_ALPHA +
        IDENTIFY_PULSE_AMP_ALPHA * Math.sin(nowMs * IDENTIFY_PULSE_RAD_PER_MS);
    ctx.strokeStyle = `rgba(96, 165, 250, ${pulse.toFixed(2)})`;
    ctx.lineWidth = compact ? 5 : 8;
    ctx.strokeRect(
      videoRect.x + 3,
      videoRect.y + 3,
      videoRect.w - 6,
      videoRect.h - 6,
    );
    drawPill(
      ctx,
      `IDENTIFYING: ${cameraState?.name ?? cameraBuffer?.cameraName ?? ''}`,
      videoRect.x + videoRect.w * 0.5,
      videoRect.y + videoRect.h - (compact ? 16 : 26),
      'rgba(0, 95, 204, 0.96)',
      '#FFFFFF',
      '#FFFFFF',
      compact ? 10 : 13,
      MONO_FONT,
      videoRect,
    );
    ctx.restore();
  }
}

/**
 * Hit-tests a canvas click (in canvas pixel coordinates) against detected AprilTag quads
 * so tag selection works directly on Canvas 2D with zero DOM elements per tag.
 */
export function hitTestCameraTag(
  cameraBuffer: CameraFrameBuffer | undefined,
  cameraState: CameraState | null | undefined,
  canvasWidth: number,
  canvasHeight: number,
  clickX: number,
  clickY: number,
): number | null {
  const result = cameraBuffer?.result ?? cameraState?.latest_result;
  if (!result || result.tags.length === 0) return null;

  const srcW =
    cameraBuffer?.sourceWidth ||
    result.width ||
    cameraState?.negotiated_mode.width ||
    DEFAULT_STREAM_WIDTH_PX;
  const srcH =
    cameraBuffer?.sourceHeight ||
    result.height ||
    cameraState?.negotiated_mode.height ||
    DEFAULT_STREAM_HEIGHT_PX;
  const rotDeg = getCameraDisplayRotationDeg(cameraState?.extrinsics);
  const videoRect = computeFitRect(canvasWidth, canvasHeight, srcW, srcH, rotDeg);
  const mapPt = (px: number, py: number) =>
    sourcePointToCanvasPoint(px, py, srcW, srcH, videoRect, rotDeg);

  // Check bounding box + generous touch radius around each tag
  let bestId: number | null = null;
  let bestDist = Infinity;
  for (const tag of result.tags) {
    const c = tag.corners_px;
    if (!c || c.length < QUAD_CORNER_COORDS) continue;
    const p0 = mapPt(c[0], c[1]);
    const p1 = mapPt(c[2], c[3]);
    const p2 = mapPt(c[4], c[5]);
    const p3 = mapPt(c[6], c[7]);
    const xs = [p0.x, p1.x, p2.x, p3.x];
    const ys = [p0.y, p1.y, p2.y, p3.y];
    const minX = Math.min(...xs) - TAG_HIT_PADDING_PX;
    const maxX = Math.max(...xs) + TAG_HIT_PADDING_PX;
    const minY = Math.min(...ys) - TAG_HIT_PADDING_PX;
    const maxY = Math.max(...ys) + TAG_HIT_PADDING_PX;
    if (clickX >= minX && clickX <= maxX && clickY >= minY && clickY <= maxY) {
      const center = mapPt(tag.center_px[0], tag.center_px[1]);
      const d = Math.hypot(clickX - center.x, clickY - center.y);
      if (d < bestDist) {
        bestDist = d;
        bestId = tag.tag_id;
      }
    }
  }
  return bestId;
}
