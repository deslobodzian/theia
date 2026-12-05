import type {CameraFrameBuffer} from '../store/visionStore';
import type {CameraState, FrameResult, OverlayOptions, TagDetection} from '../types';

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
}

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const MONO_FONT = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
const SANS_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";

function computeFitRect(
  canvasW: number,
  canvasH: number,
  srcW: number,
  srcH: number,
): Rect {
  if (srcW <= 0 || srcH <= 0) {
    return {x: 0, y: 0, w: canvasW, h: canvasH};
  }
  const canvasAspect = canvasW / Math.max(1, canvasH);
  const srcAspect = srcW / srcH;
  if (Math.abs(canvasAspect - srcAspect) < 0.015) {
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

function formatAgeMs(ageMs: number): string {
  if (ageMs >= 10000) return `${(ageMs / 1000).toFixed(1)} s`;
  if (ageMs >= 1000) return `${(ageMs / 1000).toFixed(2)} s`;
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
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const g = pixels[i];
      dst[j] = g;
      dst[j + 1] = g;
      dst[j + 2] = g;
      dst[j + 3] = 255;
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

function rectsOverlap(a: Rect, b: Rect, pad = 3): boolean {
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
    Math.max(bounds.x + 4, Math.min(bounds.x + bounds.w - bw - 4, x));
  const clampY = (y: number) =>
    Math.max(bounds.y + 4, Math.min(bounds.y + bounds.h - bh - 4, y));

  const rx = clampX(centerX - bw * 0.5);
  let ry = clampY(centerY - bh * 0.5);

  if (placedRects && placedRects.length > 0) {
    const step = bh + 4;
    const offsets = [0, -step, step, -2 * step, 2 * step, -3 * step, 3 * step, -4 * step, 4 * step];
    for (const dy of offsets) {
      const candY = clampY(centerY - bh * 0.5 + dy);
      const cand: Rect = {x: rx, y: candY, w: bw, h: bh};
      if (!placedRects.some((r) => rectsOverlap(cand, r, 3))) {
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
  if (placedRects && Math.abs(pillMidY - centerY) > bh * 0.65) {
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

  drawRoundedRect(ctx, rx, ry, bw, bh, 4);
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

function normalizeCoverageGrid(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [0, 0, 0, 0, 0, 0, 0, 0, 0];
  if (raw.length === 9 && typeof raw[0] === 'number') {
    return raw as number[];
  }
  if (raw.length === 3 && Array.isArray(raw[0])) {
    const flat: number[] = [];
    for (const row of raw as number[][]) {
      for (const v of row) flat.push(Number(v ?? 0));
    }
    while (flat.length < 9) flat.push(0);
    return flat.slice(0, 9);
  }
  const out = raw.map((v) => Number(v ?? 0));
  while (out.length < 9) out.push(0);
  return out.slice(0, 9);
}

function drawCalibrationOverlay(
  ctx: CanvasRenderingContext2D,
  videoRect: Rect,
  cameraState: CameraState,
  compact: boolean,
): void {
  const sess = cameraState.calibration_session;
  if (!sess?.active) return;

  const grid = normalizeCoverageGrid(sess.coverage_grid);
  const cellW = videoRect.w / 3;
  const cellH = videoRect.h / 3;

  ctx.save();
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const idx = r * 3 + c;
      const count = grid[idx] ?? 0;
      const x = videoRect.x + c * cellW;
      const y = videoRect.y + r * cellH;

      if (count >= 2) {
        ctx.fillStyle = 'rgba(45, 212, 168, 0.16)';
        ctx.strokeStyle = '#2DD4A8';
        ctx.setLineDash([]);
      } else if (count === 1) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
        ctx.strokeStyle = '#F59E0B';
        ctx.setLineDash([]);
      } else {
        ctx.fillStyle = 'rgba(14, 19, 25, 0.18)';
        ctx.strokeStyle = 'rgba(233, 238, 244, 0.55)';
        ctx.setLineDash([6, 4]);
      }

      ctx.fillRect(x + 2, y + 2, cellW - 4, cellH - 4);
      ctx.lineWidth = compact ? 1 : 1.5;
      ctx.strokeRect(x + 2, y + 2, cellW - 4, cellH - 4);

      if (!compact) {
        const label = count >= 2 ? `OK (${count})` : `${count}`;
        const bg =
          count >= 2
            ? 'rgba(10, 122, 89, 0.92)'
            : count === 1
              ? 'rgba(180, 83, 9, 0.92)'
              : 'rgba(17, 22, 29, 0.84)';
        drawPill(
          ctx,
          label,
          x + cellW * 0.5,
          y + cellH * 0.5,
          bg,
          '#FFFFFF',
          null,
          12,
          MONO_FONT,
          videoRect,
        );
      }
    }
  }

  // Bottom guidance banner
  ctx.setLineDash([]);
  const barH = compact ? 24 : 36;
  const barY = videoRect.y + videoRect.h - barH;
  ctx.fillStyle = 'rgba(14, 19, 25, 0.92)';
  ctx.fillRect(videoRect.x, barY, videoRect.w, barH);
  ctx.fillStyle = sess.ready_to_solve ? '#2DD4A8' : '#60A5FA';
  ctx.fillRect(videoRect.x, barY, videoRect.w, 2);

  ctx.fillStyle = '#FFFFFF';
  ctx.font = `600 ${compact ? 11 : 13}px ${SANS_FONT}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const prefix = `CALIBRATING ${sess.resolution_key || ''} (${sess.samples_captured}/${sess.min_samples}): `;
  const msg = compact ? `CALIBRATING ${sess.samples_captured}/${sess.min_samples}` : `${prefix}${sess.guidance}`;
  ctx.fillText(msg, videoRect.x + 10, barY + barH * 0.5 + 1, videoRect.w - 20);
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
  ctx.fillStyle = 'rgba(14, 19, 25, 0.62)';
  ctx.fillRect(bounds.x, bounds.y, bounds.w, bounds.h);

  // High-contrast top & bottom hazard bars
  const stripeH = compact ? 4 : 6;
  ctx.fillStyle = accentColor;
  ctx.fillRect(bounds.x, bounds.y, bounds.w, stripeH);
  ctx.fillRect(bounds.x, bounds.y + bounds.h - stripeH, bounds.w, stripeH);

  // Centered high-contrast status placard
  const cardW = Math.min(bounds.w - (compact ? 16 : 48), compact ? 280 : 520);
  const cardH = compact ? (subtitle ? 52 : 34) : subtitle ? 74 : 46;
  const cx = bounds.x + (bounds.w - cardW) * 0.5;
  const cy = bounds.y + (bounds.h - cardH) * 0.5;

  drawRoundedRect(ctx, cx, cy, cardW, cardH, 6);
  ctx.fillStyle = 'rgba(17, 22, 29, 0.95)';
  ctx.fill();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Left accent bar
  ctx.fillStyle = accentColor;
  ctx.fillRect(cx, cy + 2, 5, cardH - 4);

  ctx.fillStyle = '#FFFFFF';
  ctx.font = `700 ${compact ? 12 : 16}px ${MONO_FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(
    title,
    cx + cardW * 0.5 + 2,
    subtitle ? cy + (compact ? 18 : 26) : cy + cardH * 0.5,
    cardW - 20,
  );

  if (subtitle) {
    ctx.fillStyle = '#CBD2DA';
    ctx.font = `500 ${compact ? 10 : 12}px ${SANS_FONT}`;
    ctx.fillText(
      subtitle,
      cx + cardW * 0.5 + 2,
      cy + (compact ? 37 : 52),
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
  scaleX: number,
  scaleY: number,
  options: CameraRenderOptions,
  placedLabelRects: Rect[],
): void {
  const isUnknown =
    tag.in_layout === false ||
    tag.reject_reason === 'not_in_layout' ||
    unknownSet.has(tag.tag_id);
  const isHighAmbiguity =
    !isUnknown &&
    (tag.reject_reason === 'ambiguity' ||
      tag.ambiguity > 0.2 ||
      (tag.valid && result.pose_trust === 'high_ambiguity'));
  const isRejected = !isUnknown && !isHighAmbiguity && !tag.valid;
  if (isRejected && !options.showRejected) return;

  const c = tag.corners_px;
  if (!c || c.length < 8) return;

  const isSingleTag =
    !isUnknown &&
    tag.valid &&
    !isHighAmbiguity &&
    (result.is_single_tag || result.pose_trust === 'single_tag_low_trust');
  const isSelected = options.selectedTagId === tag.tag_id;
  const compact = Boolean(options.compact);

  const p0x = videoRect.x + c[0] * scaleX;
  const p0y = videoRect.y + c[1] * scaleY;
  const p1x = videoRect.x + c[2] * scaleX;
  const p1y = videoRect.y + c[3] * scaleY;
  const p2x = videoRect.x + c[4] * scaleX;
  const p2y = videoRect.y + c[5] * scaleY;
  const p3x = videoRect.x + c[6] * scaleX;
  const p3y = videoRect.y + c[7] * scaleY;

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
  if (options.showCornerIndices && !compact) {
    const pts: [number, number][] = [
      [p0x, p0y],
      [p1x, p1y],
      [p2x, p2y],
      [p3x, p3y],
    ];
    ctx.font = `700 11px ${MONO_FONT}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    for (let i = 0; i < 4; i++) {
      const [px, py] = pts[i];
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#11161D';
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

  // Tag ID + distance (m) + pose ambiguity + trust warning badges
  if (options.showTagIds) {
    const cx = videoRect.x + tag.center_px[0] * scaleX;
    const cy = videoRect.y + tag.center_px[1] * scaleY;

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

    const mainLabel = compact
      ? `#${tag.tag_id}`
      : `#${tag.tag_id}  ${tag.range_m.toFixed(2)} m  amb ${tag.ambiguity.toFixed(2)}`;

    const mainRect = drawPill(
      ctx,
      mainLabel,
      cx,
      cy,
      mainBg,
      '#FFFFFF',
      mainBorder,
      compact ? 11 : 12,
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
  const cw = ctx.canvas.width;
  const ch = ctx.canvas.height;
  if (cw <= 0 || ch <= 0) return;

  const compact = Boolean(options.compact);
  const staleThreshold = options.staleThresholdMs ?? 500;
  const result = cameraBuffer?.result ?? cameraState?.latest_result ?? null;

  const srcW =
    cameraBuffer?.sourceWidth ||
    result?.width ||
    cameraState?.negotiated_mode.width ||
    1280;
  const srcH =
    cameraBuffer?.sourceHeight ||
    result?.height ||
    cameraState?.negotiated_mode.height ||
    720;

  // Matte instrument background
  ctx.fillStyle = '#11161D';
  ctx.fillRect(0, 0, cw, ch);

  const videoRect = computeFitRect(cw, ch, srcW, srcH);

  const isStreamPaused = cameraState?.stream?.enabled === false;

  // 1. Blit camera frame: decoded JPEG ImageBitmap when present, else Gray8 scratch canvas
  let hasImage = false;
  if (!isStreamPaused && cameraBuffer) {
    if (cameraBuffer.isJpegFrame && cameraBuffer.bitmap) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(cameraBuffer.bitmap, videoRect.x, videoRect.y, videoRect.w, videoRect.h);
      hasImage = true;
    } else if (
      !cameraBuffer.isJpegFrame &&
      cameraBuffer.pixelLength > 0 &&
      cameraBuffer.width > 0 &&
      cameraBuffer.height > 0
    ) {
      const scratch = syncBufferScratchCanvas(cameraBuffer);
      if (scratch) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(scratch, videoRect.x, videoRect.y, videoRect.w, videoRect.h);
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
    const step = compact ? 32 : 48;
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

  const scaleX = videoRect.w / Math.max(1, srcW);
  const scaleY = videoRect.h / Math.max(1, srcH);

  // 2. Optical center crosshair reticle (detail view)
  if (options.showCrosshair && !compact) {
    const cx = videoRect.x + videoRect.w * 0.5;
    const cy = videoRect.y + videoRect.h * 0.5;
    ctx.save();
    ctx.strokeStyle = 'rgba(233, 238, 244, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(cx - 18, cy);
    ctx.lineTo(cx + 18, cy);
    ctx.moveTo(cx, cy - 18);
    ctx.lineTo(cx, cy + 18);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // 3. Generic 2D object overlays
  if (options.showObjects && result && result.objects.length > 0) {
    ctx.save();
    for (const obj of result.objects) {
      const [bx, by, bw, bh] = obj.bbox_px;
      const x = videoRect.x + bx * scaleX;
      const y = videoRect.y + by * scaleY;
      const w = bw * scaleX;
      const h = bh * scaleY;
      drawRoundedRect(ctx, x, y, w, h, 4);
      ctx.strokeStyle = '#60A5FA';
      ctx.lineWidth = 2;
      ctx.stroke();
      if (!compact) {
        drawPill(
          ctx,
          `${obj.label} ${(obj.confidence * 100).toFixed(0)}%`,
          x + w * 0.5,
          Math.max(videoRect.y + 14, y - 12),
          'rgba(0, 95, 204, 0.90)',
          '#FFFFFF',
          null,
          11,
          SANS_FONT,
          videoRect,
        );
      }
    }
    ctx.restore();
  }

  // 4. AprilTag detection overlays (sorted deterministically by tag_id for flicker-free pill placement)
  const unknownIds = result?.unknown_tag_ids ?? [];
  const unknownSet = new Set<number>(unknownIds);
  if (result && result.tags.length > 0) {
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
        scaleX,
        scaleY,
        options,
        placedLabelRects,
      );
    }
  }

  // 5. Guided 3x3 calibration coverage grid overlay
  if (cameraState?.calibration_session?.active) {
    drawCalibrationOverlay(ctx, videoRect, cameraState, compact);
  }

  // 6. Compute live frame age & detect blocking faults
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
    (cameraState?.status === 'stale' ||
      (hasImage && ageMs > staleThreshold) ||
      (!hasImage && ageMs > staleThreshold));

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
      '#2A3646',
      compact ? 11 : 13,
      MONO_FONT,
      videoRect,
    );
  }

  // 7. Persistent non-blocking warning ribbons for degraded live states
  const calibrated =
    cameraState?.calibrated_for_resolution ??
    cameraBuffer?.calibratedForResolution ??
    result?.calibrated_for_resolution ??
    true;
  let topRibbonY = videoRect.y + (compact ? 14 : 20);

  if (!isDisabled && !isDisconnected && !isPermissionDenied && !isDeviceInUse && !calibrated) {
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

  if (unknownIds.length > 0 && !isDisabled && !isDisconnected) {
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
      : 0.55 + 0.45 * Math.sin(nowMs * 0.012);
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
    1280;
  const srcH =
    cameraBuffer?.sourceHeight ||
    result.height ||
    cameraState?.negotiated_mode.height ||
    720;
  const videoRect = computeFitRect(canvasWidth, canvasHeight, srcW, srcH);
  const scaleX = videoRect.w / Math.max(1, srcW);
  const scaleY = videoRect.h / Math.max(1, srcH);

  // Check bounding box + generous 14px touch radius around each tag
  let bestId: number | null = null;
  let bestDist = Infinity;
  for (const tag of result.tags) {
    const c = tag.corners_px;
    if (!c || c.length < 8) continue;
    const minX = videoRect.x + Math.min(c[0], c[2], c[4], c[6]) * scaleX - 14;
    const maxX = videoRect.x + Math.max(c[0], c[2], c[4], c[6]) * scaleX + 14;
    const minY = videoRect.y + Math.min(c[1], c[3], c[5], c[7]) * scaleY - 14;
    const maxY = videoRect.y + Math.max(c[1], c[3], c[5], c[7]) * scaleY + 14;
    if (clickX >= minX && clickX <= maxX && clickY >= minY && clickY <= maxY) {
      const cx = videoRect.x + tag.center_px[0] * scaleX;
      const cy = videoRect.y + tag.center_px[1] * scaleY;
      const d = Math.hypot(clickX - cx, clickY - cy);
      if (d < bestDist) {
        bestDist = d;
        bestId = tag.tag_id;
      }
    }
  }
  return bestId;
}
