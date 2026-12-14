// Shared Retina DPR backing-store sizing and ResizeObserver tracking for 60 Hz Canvas 2D views.
// Keeps canvas.getBoundingClientRect() completely out of requestAnimationFrame loops to avoid
// forced layout reflows, while rendering crisp tag quads, pills, and field geometry on HiDPI screens.

export const MAX_CANVAS_DPR = 2;

export interface CanvasLogicalSize {
  width: number;
  height: number;
}

export function resolveCanvasDpr(): number {
  if (typeof window === 'undefined') return 1;
  const raw = window.devicePixelRatio;
  if (!Number.isFinite(raw) || raw <= 0) return 1;
  return Math.min(raw, MAX_CANVAS_DPR);
}

export function clampLogicalCanvasSize(
  rawWidth: number,
  rawHeight: number,
  minWidth: number,
  minHeight: number,
  fallbackWidth: number,
  fallbackHeight: number,
): CanvasLogicalSize {
  const width = Math.max(
    minWidth,
    Math.round(rawWidth > 0 ? rawWidth : fallbackWidth),
  );
  const height = Math.max(
    minHeight,
    Math.round(rawHeight > 0 ? rawHeight : fallbackHeight),
  );
  return {width, height};
}

/**
 * Resizes the canvas backing store to (logicalW * dpr) x (logicalH * dpr) only when
 * dimensions or DPR change, and applies ctx.setTransform(dpr, 0, 0, dpr, 0, 0) so
 * subsequent Canvas 2D draw calls operate cleanly in logical CSS pixels.
 * Returns true if the backing store was resized.
 */
export function syncCanvasBackingStore(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  logicalWidth: number,
  logicalHeight: number,
  dpr = resolveCanvasDpr(),
): boolean {
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? Math.min(dpr, MAX_CANVAS_DPR) : 1;
  const backingW = Math.max(1, Math.round(logicalWidth * safeDpr));
  const backingH = Math.max(1, Math.round(logicalHeight * safeDpr));
  let resized = false;
  if (canvas.width !== backingW || canvas.height !== backingH) {
    canvas.width = backingW;
    canvas.height = backingH;
    resized = true;
  }
  ctx.setTransform(safeDpr, 0, 0, safeDpr, 0, 0);
  return resized;
}

/**
 * Observes a canvas element's CSS layout size via ResizeObserver (falling back to a
 * one-time initial measurement when ResizeObserver is unavailable) so rAF loops can
 * read cached logical dimensions with zero layout reflow.
 */
export function observeCanvasCssSize(
  canvas: HTMLCanvasElement,
  minWidth: number,
  minHeight: number,
  fallbackWidth: number,
  fallbackHeight: number,
  onChange: (size: CanvasLogicalSize) => void,
): () => void {
  const emit = (rawW: number, rawH: number) => {
    onChange(
      clampLogicalCanvasSize(
        rawW,
        rawH,
        minWidth,
        minHeight,
        fallbackWidth,
        fallbackHeight,
      ),
    );
  };

  // Seed initial cached size once on mount (outside rAF).
  const initialRect = canvas.getBoundingClientRect?.();
  emit(
    initialRect?.width || canvas.clientWidth || 0,
    initialRect?.height || canvas.clientHeight || 0,
  );

  if (typeof ResizeObserver === 'undefined') {
    return () => {};
  }

  const ro = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const box = entry.contentRect;
      emit(box.width, box.height);
    }
  });
  ro.observe(canvas);
  return () => ro.disconnect();
}
