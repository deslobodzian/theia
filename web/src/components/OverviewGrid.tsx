import {useEffect, useId, useRef, useState} from 'react';
import {renderCameraCanvas} from '../render/cameraCanvas';
import {
  observeCanvasCssSize,
  resolveCanvasDpr,
  syncCanvasBackingStore,
  type CanvasLogicalSize,
} from '../render/canvasMetrics';
import type {VisionStore} from '../store/visionStore';
import {
  BANDWIDTH_FAULT_RATIO,
  BANDWIDTH_WARN_RATIO,
  DEFAULT_BANDWIDTH_CAP_KBPS,
  DEFAULT_THUMB_HEIGHT_PX,
  DEFAULT_THUMB_WIDTH_PX,
  STALE_FRAME_THRESHOLD_MS,
  type AppSnapshot,
  type CameraConfigPatch,
  type CameraState,
} from '../types';
import {
  collectCameraAlerts,
  formatFrameAge,
  getCameraStatusDisplay,
  getPoseTrustDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconCamera,
  IconCameraOff,
  IconCrosshair,
  IconRefresh,
  IconSliders,
  IconTrash,
} from './Icons';

interface OverviewGridProps {
  snapshot: AppSnapshot;
  store: VisionStore;
  disabled: boolean;
  onSelectCamera: (stableKey: string) => void;
  onUpdateCameraConfig: (stableKey: string, patch: CameraConfigPatch) => Promise<boolean | void>;
  onIdentifyCamera: (stableKey: string) => Promise<void>;
  onRescanCameras: () => Promise<void>;
  onRequestDeleteCamera: (camera: CameraState) => void;
}

// Overview thumbnail redraw throttle (~15 Hz) to keep multi-camera grid CPU/GPU load light.
const OVERVIEW_REDRAW_INTERVAL_MS = 66;
// Maximum inline alerts displayed per overview card before showing "+N more".
const MAX_CARD_ALERTS_SHOWN = 2;
// Minimum denominator for the field radio bandwidth meter.
const MIN_BANDWIDTH_CAP_KBPS = 1000;
const BANDWIDTH_WARN_PCT = BANDWIDTH_WARN_RATIO * 100;
const BANDWIDTH_FAULT_PCT = BANDWIDTH_FAULT_RATIO * 100;

const THUMB_OVERLAYS = {
  showQuads: true,
  showCornerIndices: false,
  showTagIds: true,
  showRejected: false,
  showObjects: true,
  showCrosshair: false,
};

function CameraOverviewCard({
  camera,
  fieldName,
  store,
  disabled,
  onSelectCamera,
  onToggleEnabled,
  onIdentify,
  onRequestDelete,
}: {
  camera: CameraState;
  fieldName: string;
  store: VisionStore;
  disabled: boolean;
  onSelectCamera: () => void;
  onToggleEnabled: () => void;
  onIdentify: () => void;
  onRequestDelete: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logicalSizeRef = useRef<CanvasLogicalSize>({
    width: DEFAULT_THUMB_WIDTH_PX,
    height: DEFAULT_THUMB_HEIGHT_PX,
  });
  const ageSpanRef = useRef<HTMLSpanElement | null>(null);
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
      DEFAULT_THUMB_WIDTH_PX,
      DEFAULT_THUMB_HEIGHT_PX,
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
      const ageText = formatFrameAge(ageMs, cam.enabled, 1);

      if (ageSpanRef.current && ageText !== lastAgeText) {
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
        (cam.status === 'stale' || ageMs > STALE_FRAME_THRESHOLD_MS);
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
  }, [store, camera.stable_key]);

  const liveAgeMs = store.computedFrameAgeMs(camera.stable_key);
  const statusDisp = getCameraStatusDisplay(camera, liveAgeMs);
  const alerts = collectCameraAlerts(camera, liveAgeMs, fieldName);
  const poseTrust = camera.latest_result
    ? getPoseTrustDisplay(camera.latest_result.pose_trust)
    : {label: 'NO POSE', severity: 'neutral' as const};

  const hasFault = alerts.some((a) => a.severity === 'fault');
  const hasWarn = !hasFault && alerts.length > 0;
  const cardTone = camera.identify_active
    ? 'cam-card cam-card-identify'
    : hasFault
      ? 'cam-card cam-card-fault'
      : hasWarn
        ? 'cam-card cam-card-warn'
        : 'cam-card';

  const modeFlagged = camera.mode_mismatch || camera.fps_degraded;
  const ageFlagged = camera.enabled && liveAgeMs > STALE_FRAME_THRESHOLD_MS;

  return (
    <article className={cardTone} aria-label={`Camera ${camera.name}`}>
      <div className="cam-card-header">
        <div className="cam-card-identity">
          <h3 className="cam-card-name">{camera.name}</h3>
          <div className="cam-card-port" title={camera.stable_key}>
            {camera.usb_port && camera.usb_port !== camera.stable_key
              ? `${camera.usb_port} · `
              : ''}
            {camera.stable_key}
          </div>
        </div>
        <StatusBadge severity={statusDisp.severity} label={statusDisp.label} />
      </div>

      <button
        type="button"
        className="cam-thumb-button"
        aria-label={`Open tuning view for ${camera.name}`}
        onClick={onSelectCamera}
      >
        <canvas
          ref={canvasRef}
          className="cam-thumb-canvas"
          aria-hidden="true"
        />
      </button>

      <div className="cam-card-metrics">
        <div className={`metric-cell ${modeFlagged ? 'metric-cell-warn' : ''}`}>
          <span className="metric-label">FPS / Mode</span>
          <span className="metric-val">
            {camera.enabled ? `${camera.actual_fps.toFixed(1)} fps` : 'Disabled'}
          </span>
          <span
            className="metric-sub"
            title={`Req ${camera.requested_mode.width}x${camera.requested_mode.height}@${camera.requested_mode.fps}${modeFlagged ? ' MISMATCH' : ''}`}
          >
            Req {camera.requested_mode.width}x{camera.requested_mode.height}@{camera.requested_mode.fps}
            {modeFlagged ? ' MISMATCH' : ''}
          </span>
        </div>

        <div className={`metric-cell ${ageFlagged ? 'metric-cell-fault' : ''}`}>
          <span className="metric-label">Latency / Age</span>
          <span className="metric-val">
            {camera.enabled ? `${camera.latency_ms.toFixed(1)} ms` : '—'}
          </span>
          <span className="metric-sub">
            Age:{' '}
            <span ref={ageSpanRef} className="metric-age-val">
              {formatFrameAge(liveAgeMs, camera.enabled, 1)}
            </span>
          </span>
        </div>

        <div className="metric-cell">
          <span className="metric-label">Tags &amp; Pose Trust</span>
          <span className="metric-val">
            {camera.visible_tag_count} {camera.visible_tag_count === 1 ? 'tag' : 'tags'}
          </span>
          <span className="metric-sub" title={poseTrust.label}>
            {poseTrust.label}
          </span>
        </div>

        <div className="metric-cell">
          <span className="metric-label">Stream / Resolution</span>
          <span className="metric-val">
            {camera.stream.enabled === false
              ? 'Paused (0 kbps)'
              : `${Math.round(camera.estimated_bitrate_kbps)} kbps`}
          </span>
          <span className="metric-sub">
            Neg {camera.negotiated_mode.width}x{camera.negotiated_mode.height}
          </span>
        </div>
      </div>

      {camera.persisted_offline ? (
        <div className="cam-card-alerts">
          <div className="alert-banner alert-banner-fault">
            <span className="alert-icon">
              <IconAlertTriangle size={14} />
            </span>
            <span className="alert-title">
              Saved config preserved — plug camera back in to resume
            </span>
          </div>
        </div>
      ) : (
        alerts.length > 0 && (
          <div className="cam-card-alerts">
            {alerts.slice(0, MAX_CARD_ALERTS_SHOWN).map((alert) => (
              <div
                key={alert.id}
                className={`alert-banner ${
                  alert.severity === 'fault' ? 'alert-banner-fault' : 'alert-banner-warn'
                }`}
              >
                <span className="alert-icon">
                  <IconAlertTriangle size={14} />
                </span>
                <span className="alert-title">{alert.title}</span>
              </div>
            ))}
            {alerts.length > MAX_CARD_ALERTS_SHOWN && (
              <span className="field-hint">
                +{alerts.length - MAX_CARD_ALERTS_SHOWN} more alert(s) — open camera to inspect
              </span>
            )}
          </div>
        )
      )}

      <div className="cam-card-footer">
        {camera.persisted_offline ? (
          <button
            type="button"
            className="btn btn-danger btn-compact"
            disabled={disabled}
            aria-label={`Remove saved camera ${camera.name}`}
            onClick={onRequestDelete}
          >
            <IconTrash size={15} />
            <span>Remove Saved Camera</span>
          </button>
        ) : (
          <>
            <button
              type="button"
              className="btn btn-compact btn-ghost"
              disabled={disabled}
              aria-pressed={camera.enabled}
              aria-label={camera.enabled ? `Disable ${camera.name}` : `Enable ${camera.name}`}
              onClick={onToggleEnabled}
            >
              {camera.enabled ? <IconCamera size={15} /> : <IconCameraOff size={15} />}
              <span>{camera.enabled ? 'Enabled' : 'Disabled'}</span>
            </button>

            <button
              type="button"
              className="btn btn-compact btn-ghost"
              aria-label={`Identify ${camera.name}`}
              onClick={onIdentify}
            >
              <IconCrosshair size={15} />
              <span>{camera.identify_active ? 'Identifying…' : 'Identify'}</span>
            </button>
          </>
        )}

        <button
          type="button"
          className="btn btn-compact cam-card-tune-btn"
          onClick={onSelectCamera}
        >
          <IconSliders size={14} />
          <span>Tune</span>
        </button>
      </div>
    </article>
  );
}

export function OverviewGrid({
  snapshot,
  store,
  disabled,
  onSelectCamera,
  onUpdateCameraConfig,
  onIdentifyCamera,
  onRescanCameras,
  onRequestDeleteCamera,
}: OverviewGridProps) {
  const headingId = useId();
  const [rescanBusy, setRescanBusy] = useState(false);
  const enabledCount = snapshot.cameras.filter((c) => c.enabled && !c.persisted_offline).length;
  const healthyCount = snapshot.cameras.filter(
    (c) =>
      c.enabled &&
      c.os_fault === 'none' &&
      c.status === 'ok' &&
      c.calibrated_for_resolution &&
      store.computedFrameAgeMs(c.stable_key) <= STALE_FRAME_THRESHOLD_MS,
  ).length;

  const bwKbps = snapshot.bandwidth_kbps;
  const capKbps = Math.max(
    MIN_BANDWIDTH_CAP_KBPS,
    snapshot.bandwidth_cap_kbps || DEFAULT_BANDWIDTH_CAP_KBPS,
  );
  const bwPct = Math.min(100, (bwKbps / capKbps) * 100);
  const bwSeverity =
    bwPct >= BANDWIDTH_FAULT_PCT
      ? 'fault'
      : bwPct >= BANDWIDTH_WARN_PCT
        ? 'warn'
        : 'ok';

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Compact Inline Rig Toolbar (~36px) */}
      <div className="overview-toolbar">
        <div className="overview-toolbar-lead">
          <h2 id={headingId} className="overview-toolbar-title">
            Camera Rig
          </h2>
          <span className="overview-toolbar-stat mono">
            <strong>{healthyCount}/{enabledCount}</strong> active
          </span>
          <span className="overview-toolbar-stat mono">
            {snapshot.fusion.disagreement_alert ? (
              <StatusBadge severity="fault" label="DISAGREE" />
            ) : (
              <>
                <strong>{snapshot.fusion.contributing_cameras.length}</strong> fused
              </>
            )}
          </span>
        </div>

        <div className="bandwidth-bar-actions">
          <div className="bandwidth-meter-block">
            <span className="bandwidth-label">Bandwidth</span>
            <div
              className="meter-track"
              role="meter"
              aria-label="Estimated vision stream bandwidth versus FRC field cap"
              aria-valuemin={0}
              aria-valuemax={capKbps}
              aria-valuenow={Math.round(bwKbps)}
            >
              <div
                className={`meter-fill ${
                  bwSeverity === 'fault'
                    ? 'meter-fill-fault'
                    : bwSeverity === 'warn'
                      ? 'meter-fill-warn'
                      : ''
                }`}
                style={{inlineSize: `${bwPct.toFixed(1)}%`}}
              />
            </div>
            <StatusBadge
              className="bandwidth-badge"
              severity={bwSeverity}
              label={`${Math.round(bwKbps)} / ${Math.round(capKbps)} kbps`}
            />
          </div>

          <button
            type="button"
            className="btn btn-compact"
            disabled={disabled || rescanBusy}
            onClick={async () => {
              setRescanBusy(true);
              try {
                await onRescanCameras();
              } finally {
                setRescanBusy(false);
              }
            }}
          >
            <IconRefresh size={14} />
            <span>{rescanBusy ? 'Rescanning…' : 'Rescan USB Cameras'}</span>
          </button>
        </div>
      </div>

      {snapshot.fusion.disagreement_alert && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <span className="alert-icon">
            <IconAlertTriangle size={18} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              Multi-Camera Pose Disagreement ({snapshot.fusion.max_disagreement_m.toFixed(2)} m / {snapshot.fusion.max_disagreement_deg.toFixed(1)} deg)
            </span>
            <p className="alert-detail">
              Cameras disagree beyond the {snapshot.fusion.disagreement_threshold_m.toFixed(2)} m threshold. Check camera mounts, transforms, or swapped USB ports in Field &amp; Fusion view.
            </p>
          </div>
        </div>
      )}

      {snapshot.cameras.length === 0 ? (
        <div className="empty-state">
          <IconCameraOff size={28} />
          <p>
            <strong>No cameras detected on this Mac mini.</strong>
          </p>
          <p>
            Plug in USB cameras or switch to <strong>Recorded Replay</strong> in <strong>Setup &amp; Testing</strong> to test the multi-camera dashboard offline.
          </p>
        </div>
      ) : (
        <div className="overview-grid">
          {snapshot.cameras.map((cam) => (
            <CameraOverviewCard
              key={cam.stable_key}
              camera={cam}
              fieldName={snapshot.field.name}
              store={store}
              disabled={disabled}
              onSelectCamera={() => onSelectCamera(cam.stable_key)}
              onToggleEnabled={() =>
                void onUpdateCameraConfig(cam.stable_key, {enabled: !cam.enabled})
              }
              onIdentify={() => void onIdentifyCamera(cam.stable_key)}
              onRequestDelete={() => onRequestDeleteCamera(cam)}
            />
          ))}
        </div>
      )}
    </section>
  );
}
