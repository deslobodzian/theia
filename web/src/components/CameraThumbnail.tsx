import {useEffect, useRef, type RefObject} from 'react';
import {renderCameraCanvas} from '../render/cameraCanvas';
import {
  observeCanvasCssSize,
  resolveCanvasDpr,
  syncCanvasBackingStore,
  type CanvasLogicalSize,
} from '../render/canvasMetrics';
import type {VisionStore} from '../store/visionStore';
import {
  DEFAULT_THUMB_HEIGHT_PX,
  DEFAULT_THUMB_WIDTH_PX,
  type CameraState,
} from '../types';
import {formatFrameAge} from './CameraFaultBanners';

// Overview thumbnail redraw throttle (~15 Hz) to keep multi-camera grid CPU/GPU load light.
const OVERVIEW_REDRAW_INTERVAL_MS = 66;
// Minimum thumbnail canvas dimensions so compact Match View feed boxes render at native aspect without letterboxing.
const MIN_THUMB_WIDTH_PX = 160;
const MIN_THUMB_HEIGHT_PX = 90;
const THUMB_OVERLAYS = {
  showQuads: true,
  showCornerIndices: false,
  showTagIds: true,
  showRejected: false,
  showObjects: true,
  showDepth: true,
  showCrosshair: false,
};

export function CameraThumbnail({
  camera,
  store,
  ageSpanRef,
}: {
  camera: CameraState;
  store: VisionStore;
  ageSpanRef?: RefObject<HTMLSpanElement | null>;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logicalSizeRef = useRef<CanvasLogicalSize>({
    width: DEFAULT_THUMB_WIDTH_PX,
    height: DEFAULT_THUMB_HEIGHT_PX,
  });
  const cameraRef = useRef<CameraState>(camera);
  cameraRef.current = camera;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', {alpha: false});
    if (!ctx) return;

    let rafId = 0;
    let lastDrawMs = 0;
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let lastAgeText = '';
    let hasDrawnOnce = false;
    let lastLogicalW = -1;
    let lastLogicalH = -1;
    let lastDpr = -1;
    let lastPixelVersion = -1;
    let lastBufRef: unknown = null;
    let lastResultRef: unknown = null;
    let lastCamRef: CameraState | null = null;
    let lastStaleAgeKey = '';
    let lastBufStatus: unknown = null;
    let lastBufOsFault: unknown = null;
    let lastBufIdentify = false;
    let lastBufCalibrated = false;

    const disconnectResize = observeCanvasCssSize(
      canvas,
      MIN_THUMB_WIDTH_PX,
      MIN_THUMB_HEIGHT_PX,
      DEFAULT_THUMB_WIDTH_PX,
      DEFAULT_THUMB_HEIGHT_PX,
      (nextSize) => {
        logicalSizeRef.current = nextSize;
      },
    );

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      // Throttle overview thumbnail repaints to ~15 Hz to keep CPU/GPU light for multi-cam grids.
      if (nowMs - lastDrawMs < OVERVIEW_REDRAW_INTERVAL_MS) return;
      lastDrawMs = nowMs;

      const cam = cameraRef.current;
      const ageMs = store.computedFrameAgeMs(cam.stable_key, nowMs);
      // Late video from a healthy camera must not be painted over as a frozen camera.
      const staleThresholdMs = store.isVideoDelayed(cam.stable_key, nowMs)
        ? Number.POSITIVE_INFINITY
        : store.staleThresholdMsForCamera(cam.stable_key);
      const ageText = formatFrameAge(ageMs, cam.enabled, 1);

      if (ageSpanRef?.current && ageText !== lastAgeText) {
        ageSpanRef.current.textContent = ageText;
        lastAgeText = ageText;
      }

      const {width: logicalW, height: logicalH} = logicalSizeRef.current;
      const dpr = resolveCanvasDpr();
      const resized =
        logicalW !== lastLogicalW ||
        logicalH !== lastLogicalH ||
        dpr !== lastDpr;
      if (resized) {
        syncCanvasBackingStore(canvas, ctx, logicalW, logicalH, dpr);
      }

      const buf = store.getCameraBuffer(cam.stable_key);
      const pixelVersion = buf?.pixelVersion ?? -1;
      const resultRef = buf?.result ?? cam.latest_result ?? null;
      const bufStatus = buf?.status ?? null;
      const bufOsFault = buf?.osFault ?? null;
      const bufIdentify = Boolean(buf?.identifyActive);
      const bufCalibrated = Boolean(buf?.calibratedForResolution);
      const identifyActive = Boolean(cam.identify_active || bufIdentify);
      const identifyAnimating = identifyActive && !reducedMotion;
      const isDisconnected =
        cam.os_fault === 'bus_dropped' ||
        bufOsFault === 'bus_dropped' ||
        cam.status === 'disconnected';
      const isStale =
        cam.enabled &&
        !isDisconnected &&
        (cam.status === 'stale' || ageMs > staleThresholdMs);
      const staleAgeKey = isStale || isDisconnected ? ageText : '';

      const dirty =
        !hasDrawnOnce ||
        resized ||
        identifyAnimating ||
        pixelVersion !== lastPixelVersion ||
        buf !== lastBufRef ||
        resultRef !== lastResultRef ||
        cam !== lastCamRef ||
        staleAgeKey !== lastStaleAgeKey ||
        bufStatus !== lastBufStatus ||
        bufOsFault !== lastBufOsFault ||
        bufIdentify !== lastBufIdentify ||
        bufCalibrated !== lastBufCalibrated;

      if (!dirty) return;

      if (!resized) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      renderCameraCanvas(
        ctx,
        buf,
        cam,
        {
          ...THUMB_OVERLAYS,
          compact: true,
          reducedMotion,
          staleThresholdMs,
          frameAgeMs: ageMs,
          logicalWidth: logicalW,
          logicalHeight: logicalH,
        },
        nowMs,
      );

      hasDrawnOnce = true;
      lastLogicalW = logicalW;
      lastLogicalH = logicalH;
      lastDpr = dpr;
      lastPixelVersion = pixelVersion;
      lastBufRef = buf;
      lastResultRef = resultRef;
      lastCamRef = cam;
      lastStaleAgeKey = staleAgeKey;
      lastBufStatus = bufStatus;
      lastBufOsFault = bufOsFault;
      lastBufIdentify = bufIdentify;
      lastBufCalibrated = bufCalibrated;
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      disconnectResize();
    };
  }, [store, camera.stable_key, ageSpanRef]);

  return <canvas ref={canvasRef} className="cam-thumb-canvas" aria-hidden="true" />;
}
