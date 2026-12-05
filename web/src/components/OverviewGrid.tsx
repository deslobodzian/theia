import {useEffect, useId, useRef, useState} from 'react';
import {renderCameraCanvas} from '../render/cameraCanvas';
import type {VisionStore} from '../store/visionStore';
import type {AppSnapshot, CameraConfigPatch, CameraState} from '../types';
import {
  collectCameraAlerts,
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
  onUpdateCameraConfig: (stableKey: string, patch: CameraConfigPatch) => Promise<void>;
  onIdentifyCamera: (stableKey: string) => Promise<void>;
  onRescanCameras: () => Promise<void>;
  onRequestDeleteCamera: (camera: CameraState) => void;
}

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
  const ageSpanRef = useRef<HTMLSpanElement | null>(null);
  const cameraRef = useRef<CameraState>(camera);
  cameraRef.current = camera;

  useEffect(() => {
    let rafId = 0;
    let lastDrawMs = 0;
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      // Throttle overview thumbnail repaints to ~15 Hz to keep CPU/GPU light for multi-cam grids.
      if (nowMs - lastDrawMs < 66) return;
      lastDrawMs = nowMs;

      const cam = cameraRef.current;
      const ageMs = store.computedFrameAgeMs(cam.stable_key, nowMs);

      if (ageSpanRef.current) {
        if (!cam.enabled) {
          ageSpanRef.current.textContent = 'Paused';
        } else if (ageMs >= 1000) {
          ageSpanRef.current.textContent = `${(ageMs / 1000).toFixed(1)} s`;
        } else {
          ageSpanRef.current.textContent = `${Math.round(ageMs)} ms`;
        }
      }

      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(320, Math.round(rect.width || 320));
      const targetH = Math.max(180, Math.round(rect.height || 180));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d', {alpha: false});
      if (!ctx) return;

      const buf = store.getCameraBuffer(cam.stable_key);
      renderCameraCanvas(
        ctx,
        buf,
        cam,
        {
          ...THUMB_OVERLAYS,
          compact: true,
          reducedMotion,
          frameAgeMs: ageMs,
        },
        nowMs,
      );
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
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
  const ageFlagged = camera.enabled && liveAgeMs > 500;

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
          <span className="metric-sub">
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
            <span ref={ageSpanRef}>
              {camera.enabled ? `${Math.round(liveAgeMs)} ms` : 'Paused'}
            </span>
          </span>
        </div>

        <div className="metric-cell">
          <span className="metric-label">Tags &amp; Pose Trust</span>
          <span className="metric-val">
            {camera.visible_tag_count} {camera.visible_tag_count === 1 ? 'tag' : 'tags'}
          </span>
          <span className="metric-sub">{poseTrust.label}</span>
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
          <div
            className="alert-banner alert-banner-fault"
            style={{padding: '6px 8px', fontSize: '0.8rem'}}
          >
            <span className="alert-icon">
              <IconAlertTriangle size={14} />
            </span>
            <span className="alert-title" style={{margin: 0}}>
              Saved config preserved — plug camera back in to resume
            </span>
          </div>
        </div>
      ) : (
        alerts.length > 0 && (
          <div className="cam-card-alerts">
            {alerts.slice(0, 2).map((alert) => (
              <div
                key={alert.id}
                className={`alert-banner ${
                  alert.severity === 'fault' ? 'alert-banner-fault' : 'alert-banner-warn'
                }`}
                style={{padding: '6px 8px', fontSize: '0.8rem'}}
              >
                <span className="alert-icon">
                  <IconAlertTriangle size={14} />
                </span>
                <span className="alert-title" style={{margin: 0}}>
                  {alert.title}
                </span>
              </div>
            ))}
            {alerts.length > 2 && (
              <span className="field-hint">
                +{alerts.length - 2} more alert(s) — open camera to inspect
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
              className="btn btn-compact"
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
              className="btn btn-compact"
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
          className="btn btn-primary btn-compact"
          onClick={onSelectCamera}
        >
          <IconSliders size={15} />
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
      store.computedFrameAgeMs(c.stable_key) <= 500,
  ).length;

  const bwKbps = snapshot.bandwidth_kbps;
  const capKbps = Math.max(1000, snapshot.bandwidth_cap_kbps || 4000);
  const bwPct = Math.min(100, (bwKbps / capKbps) * 100);
  const bwSeverity =
    bwPct >= 90 ? 'fault' : bwPct >= 65 ? 'warn' : 'ok';

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Top KPI & Field Bandwidth Bar */}
      <div className="bandwidth-bar-panel">
        <div className="kpi-focal-group">
          <div style={{flex: '1 1 220px'}}>
            <h2 id={headingId} className="panel-heading">
              Multi-Camera Rig Overview
            </h2>
            <p className="field-hint">
              Low-rate thumbnails conserve radio bandwidth. Click any camera for full-rate tuning.
            </p>
          </div>

          <div className="kpi-focal">
            <span className="kpi-focal-label">Cameras Healthy</span>
            <span className="kpi-focal-value">
              {healthyCount}
              <span className="kpi-focal-unit">/ {enabledCount} active</span>
            </span>
          </div>

          <div className="kpi-focal">
            <span className="kpi-focal-label">Fused Contributors</span>
            <span className="kpi-focal-value">
              {snapshot.fusion.contributing_cameras.length}
              <span className="kpi-focal-unit">
                {snapshot.fusion.disagreement_alert ? 'DISAGREE' : 'fused'}
              </span>
            </span>
          </div>
        </div>

        <div className="row-wrap" style={{alignItems: 'center', gap: '12px'}}>
          <div className="stack-sm" style={{minInlineSize: 'min(240px, 100%)'}}>
            <div className="row-between">
              <span className="kpi-focal-label">Field Stream Bandwidth</span>
              <StatusBadge
                severity={bwSeverity}
                label={`${Math.round(bwKbps)} / ${Math.round(capKbps)} kbps`}
              />
            </div>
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
          </div>

          <button
            type="button"
            className="btn"
            disabled={rescanBusy}
            onClick={async () => {
              setRescanBusy(true);
              try {
                await onRescanCameras();
              } finally {
                setRescanBusy(false);
              }
            }}
          >
            <IconRefresh size={15} />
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
            Plug in USB cameras or switch to <strong>Recorded Replay</strong> in the header to test the multi-camera dashboard offline.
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
