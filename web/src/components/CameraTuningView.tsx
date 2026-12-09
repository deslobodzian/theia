import {useEffect, useId, useRef, useState, type KeyboardEvent, type MouseEvent} from 'react';
import {hitTestCameraTag, renderCameraCanvas} from '../render/cameraCanvas';
import type {VisionStore} from '../store/visionStore';
import {
  DEFAULT_BANDWIDTH_CAP_KBPS,
  STALE_FRAME_THRESHOLD_MS,
  US_PER_MS,
  type AppSnapshot,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationStartRequest,
  type CameraConfigPatch,
  type CameraState,
  type ImportCalibrationResponse,
  type OverlayOptions,
} from '../types';
import {CalibrationTab} from './CalibrationTab';
import {
  CameraFaultBanners,
  collectCameraAlerts,
  formatFrameAge,
  getCameraStatusDisplay,
  getPoseTrustDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {CaptureStreamTab} from './CaptureStreamTab';
import {DetectionTab} from './DetectionTab';
import {IconCamera, IconCrosshair} from './Icons';
import {TagsTable} from './TagsTable';
import {TransformTab} from './TransformTab';

// Minimum and fallback 16:9 detail viewport canvas dimensions.
const MIN_VIEWPORT_WIDTH_PX = 640;
const MIN_VIEWPORT_HEIGHT_PX = 360;
const FALLBACK_VIEWPORT_WIDTH_PX = 960;
const FALLBACK_VIEWPORT_HEIGHT_PX = 540;

type ControlTabId = 'capture' | 'detection' | 'transform' | 'calibration';

const CONTROL_TABS: readonly {id: ControlTabId; label: string}[] = [
  {id: 'capture', label: 'Capture & Stream'},
  {id: 'detection', label: 'Detection'},
  {id: 'transform', label: 'Transform'},
  {id: 'calibration', label: 'Calibration'},
];

interface CameraTuningViewProps {
  snapshot: AppSnapshot;
  camera: CameraState | null;
  store: VisionStore;
  disabled: boolean;
  saving: boolean;
  overlays: OverlayOptions;
  selectedTagId: number | null;
  onSelectCamera: (stableKey: string) => void;
  onSelectTag: (tagId: number | null) => void;
  onToggleOverlay: (key: keyof OverlayOptions) => void;
  onUpdateConfig: (stableKey: string, patch: CameraConfigPatch) => Promise<void>;
  onSaveConfig: () => Promise<void>;
  onIdentify: (stableKey: string) => Promise<void>;
  onCaptureSnapshot: (stableKey: string) => Promise<void>;
  onOpenCopyDialog: () => void;
  onCalibrateStart: (stableKey: string, opts?: CalibrationStartRequest) => Promise<void>;
  onCalibrateCapture: (stableKey: string) => Promise<void>;
  onCalibrateSolve: (stableKey: string) => Promise<void>;
  onCalibrateCancel: (stableKey: string) => Promise<void>;
  onCalibrateDeleteSample: (stableKey: string, sampleId: number) => Promise<void>;
  onCalibrateExportJson: (
    stableKey: string,
    format: CalibrationIoFormat,
    width?: number,
    height?: number,
  ) => Promise<Record<string, unknown> | null>;
  onCalibrateImportJson: (
    stableKey: string,
    format: CalibrationImportFormat,
    data: unknown,
  ) => Promise<ImportCalibrationResponse | null>;
}

export function CameraTuningView({
  snapshot,
  camera,
  store,
  disabled,
  saving,
  overlays,
  selectedTagId,
  onSelectCamera,
  onSelectTag,
  onToggleOverlay,
  onUpdateConfig,
  onSaveConfig,
  onIdentify,
  onCaptureSnapshot,
  onOpenCopyDialog,
  onCalibrateStart,
  onCalibrateCapture,
  onCalibrateSolve,
  onCalibrateCancel,
  onCalibrateDeleteSample,
  onCalibrateExportJson,
  onCalibrateImportJson,
}: CameraTuningViewProps) {
  const headingId = useId();
  const [activeTab, setActiveTab] = useState<ControlTabId>('capture');
  const [snapBusy, setSnapBusy] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const ageReadoutRef = useRef<HTMLSpanElement | null>(null);
  const tabRefs = useRef<Record<ControlTabId, HTMLButtonElement | null>>({
    capture: null,
    detection: null,
    transform: null,
    calibration: null,
  });

  // Refs read by the 60 Hz requestAnimationFrame loop without re-subscribing React effects
  const cameraRef = useRef<CameraState | null>(camera);
  cameraRef.current = camera;
  const overlaysRef = useRef<OverlayOptions>(overlays);
  overlaysRef.current = overlays;
  const selectedTagRef = useRef<number | null>(selectedTagId);
  selectedTagRef.current = selectedTagId;

  useEffect(() => {
    if (!camera) return;
    let rafId = 0;
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      const cam = cameraRef.current;
      if (!cam) return;

      const ageMs = store.computedFrameAgeMs(cam.stable_key, nowMs);
      if (ageReadoutRef.current) {
        ageReadoutRef.current.textContent = formatFrameAge(ageMs, cam.enabled, 2);
      }

      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(
        MIN_VIEWPORT_WIDTH_PX,
        Math.round(rect.width || FALLBACK_VIEWPORT_WIDTH_PX),
      );
      const targetH = Math.max(
        MIN_VIEWPORT_HEIGHT_PX,
        Math.round(rect.height || FALLBACK_VIEWPORT_HEIGHT_PX),
      );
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
          ...overlaysRef.current,
          selectedTagId: selectedTagRef.current,
          compact: false,
          reducedMotion,
          frameAgeMs: ageMs,
        },
        nowMs,
      );
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [store, camera?.stable_key]);

  function handleCanvasClick(ev: MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas || !camera) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const clickX = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const clickY = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    const buf = store.getCameraBuffer(camera.stable_key);
    const hitId = hitTestCameraTag(
      buf,
      camera,
      canvas.width,
      canvas.height,
      clickX,
      clickY,
    );
    onSelectTag(hitId === selectedTagId ? null : hitId);
  }

  function handleTabKeyDown(ev: KeyboardEvent<HTMLDivElement>) {
    const idx = CONTROL_TABS.findIndex((t) => t.id === activeTab);
    let nextIdx = idx;
    if (ev.key === 'ArrowRight') nextIdx = (idx + 1) % CONTROL_TABS.length;
    else if (ev.key === 'ArrowLeft')
      nextIdx = (idx - 1 + CONTROL_TABS.length) % CONTROL_TABS.length;
    else if (ev.key === 'Home') nextIdx = 0;
    else if (ev.key === 'End') nextIdx = CONTROL_TABS.length - 1;
    else return;

    ev.preventDefault();
    const nextTab = CONTROL_TABS[nextIdx].id;
    setActiveTab(nextTab);
    tabRefs.current[nextTab]?.focus();
  }

  if (!camera) {
    return (
      <section className="empty-state" aria-labelledby={headingId}>
        <h2 id={headingId} className="panel-heading">
          No Camera Selected
        </h2>
        <p>Select a camera from the Overview Grid to begin tuning.</p>
      </section>
    );
  }

  const liveAgeMs = store.computedFrameAgeMs(camera.stable_key);
  const alerts = collectCameraAlerts(camera, liveAgeMs, snapshot.field.name);
  const poseTrust = camera.latest_result
    ? getPoseTrustDisplay(camera.latest_result.pose_trust)
    : {label: 'NO POSE', severity: 'neutral' as const};
  const fpsWarn = camera.mode_mismatch || camera.fps_degraded;
  const ageFault = camera.enabled && liveAgeMs > STALE_FRAME_THRESHOLD_MS;

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Camera Switcher Bar */}
      <div className="cam-switcher" role="group" aria-label="Switch active camera">
        {snapshot.cameras.map((cam) => {
          const camAge = store.computedFrameAgeMs(cam.stable_key);
          const st = getCameraStatusDisplay(cam, camAge);
          const isActive = cam.stable_key === camera.stable_key;
          return (
            <button
              key={cam.stable_key}
              type="button"
              className={`cam-switch-btn ${isActive ? 'cam-switch-btn-active' : ''}`}
              aria-pressed={isActive}
              onClick={() => onSelectCamera(cam.stable_key)}
            >
              <span>{cam.name}</span>
              <StatusBadge severity={st.severity} label={st.label} />
            </button>
          );
        })}
      </div>

      {/* Contextual Fault Banners directly above the primary viewport */}
      <CameraFaultBanners alerts={alerts} />

      <div className="tuning-layout">
        {/* Left Primary Column: Dominant Canvas + Key Telemetry Bar + Live Tags Table */}
        <div className="stack-md">
          <div className="panel panel-tight">
            <div className="panel-header">
              <div className="row-wrap">
                <h2 id={headingId} className="panel-heading">
                  {camera.name}
                </h2>
                <span className="badge badge-neutral">
                  {camera.stable_key}
                </span>
                <span className="badge badge-neutral">
                  {camera.negotiated_mode.width}x{camera.negotiated_mode.height} · {camera.active_backend}
                </span>
              </div>

              <div className="row-wrap">
                <button
                  type="button"
                  className="btn btn-compact"
                  onClick={() => void onIdentify(camera.stable_key)}
                >
                  <IconCrosshair size={15} />
                  <span>{camera.identify_active ? 'Identifying…' : 'Identify (5s)'}</span>
                </button>
                <button
                  type="button"
                  className="btn btn-compact"
                  disabled={disabled || snapBusy}
                  onClick={async () => {
                    setSnapBusy(true);
                    try {
                      await onCaptureSnapshot(camera.stable_key);
                    } finally {
                      setSnapBusy(false);
                    }
                  }}
                >
                  <IconCamera size={15} />
                  <span>{snapBusy ? 'Saving…' : 'Capture Snapshot'}</span>
                </button>
              </div>
            </div>

            {/* Dominant Pure Canvas 2D Stream (ZERO DOM nodes per tag!) */}
            <div className="viewport-frame">
              <canvas
                ref={canvasRef}
                className="viewport-canvas"
                role="img"
                aria-label={`Live grayscale camera stream and AprilTag overlays for ${camera.name}`}
                onClick={handleCanvasClick}
              />
            </div>

            {/* Immediate Key-Number Readout Bar (3x+ focal contrast, tabular-nums, explicit units) */}
            <div className="telemetry-bar" aria-label="Camera live key numbers">
              <div className={`telemetry-kpi ${fpsWarn ? 'telemetry-kpi-warn' : ''}`}>
                <span className="kpi-focal-label">Actual FPS</span>
                <span className="telemetry-kpi-val">
                  {camera.enabled ? `${camera.actual_fps.toFixed(1)}` : '—'}
                  <span className="kpi-focal-unit">fps</span>
                </span>
                <span className="metric-sub">
                  Req {camera.requested_mode.fps} fps
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Pipeline Latency</span>
                <span className="telemetry-kpi-val">
                  {camera.enabled ? `${camera.latency_ms.toFixed(1)}` : '—'}
                  <span className="kpi-focal-unit">ms</span>
                </span>
                <span className="metric-sub">
                  {camera.latest_result?.gpu_us
                    ? `GPU ${(camera.latest_result.gpu_us / US_PER_MS).toFixed(1)} ms`
                    : 'CPU/Metal'}
                </span>
              </div>

              <div className={`telemetry-kpi ${ageFault ? 'telemetry-kpi-fault' : ''}`}>
                <span className="kpi-focal-label">Frame Age</span>
                <span className="telemetry-kpi-val">
                  <span ref={ageReadoutRef} className="telemetry-age-val">
                    {formatFrameAge(liveAgeMs, camera.enabled, 2)}
                  </span>
                </span>
                <span className="metric-sub">
                  {ageFault
                    ? `STALE (>${STALE_FRAME_THRESHOLD_MS} ms)`
                    : `Fresh (<${STALE_FRAME_THRESHOLD_MS} ms)`}
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Stream Bitrate</span>
                <span className="telemetry-kpi-val">
                  {camera.stream.enabled === false
                    ? '0'
                    : Math.round(camera.estimated_bitrate_kbps)}
                  <span className="kpi-focal-unit">kbps</span>
                </span>
                <span
                  className="metric-sub"
                  title={
                    camera.stream.enabled === false
                      ? 'Stream paused (Zero BW)'
                      : `Scale ${Math.round(camera.stream.scale * 100)}% · Max ${camera.stream.max_fps} fps`
                  }
                >
                  {camera.stream.enabled === false
                    ? 'Stream paused (Zero BW)'
                    : `Scale ${Math.round(camera.stream.scale * 100)}% · Max ${camera.stream.max_fps} fps`}
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Pose Trust</span>
                <div className="telemetry-kpi-badge-slot">
                  <StatusBadge
                    severity={poseTrust.severity}
                    label={poseTrust.label}
                    title={poseTrust.label}
                  />
                </div>
                <span className="metric-sub">
                  {camera.visible_tag_count} valid tag(s)
                </span>
              </div>
            </div>

            {/* Canvas Overlay Controls */}
            <div
              className="overlay-controls"
              role="group"
              aria-label="Canvas overlay toggles"
            >
              {(
                [
                  ['showQuads', 'Tag Quads'],
                  ['showTagIds', 'Tag IDs & Range'],
                  ['showCornerIndices', 'Corners 0–3'],
                  ['showRejected', 'Rejected'],
                  ['showObjects', 'Objects'],
                  ['showCrosshair', 'Center Reticle'],
                ] as [keyof OverlayOptions, string][]
              ).map(([key, label]) => (
                <label key={key} className="check-label" htmlFor={`cam-ov-${key}`}>
                  <input
                    id={`cam-ov-${key}`}
                    type="checkbox"
                    checked={overlays[key]}
                    onChange={() => onToggleOverlay(key)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>

          {/* Live Detected Tags Table */}
          <TagsTable
            camera={camera}
            selectedTagId={selectedTagId}
            onSelectTag={onSelectTag}
          />
        </div>

        {/* Right Controls Column: Accessible Tabbed Tuning Sidebar */}
        <aside className="panel panel-tight" aria-label={`Tuning controls for ${camera.name}`}>
          <div className="tabs-container">
            <div
              className="tablist"
              role="tablist"
              aria-label="Camera tuning sections"
              onKeyDown={handleTabKeyDown}
            >
              {CONTROL_TABS.map((tab) => {
                const selected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    ref={(el) => {
                      tabRefs.current[tab.id] = el;
                    }}
                    type="button"
                    role="tab"
                    id={`tab-${tab.id}`}
                    className="tab-btn"
                    aria-selected={selected}
                    aria-controls={`tabpanel-${tab.id}`}
                    tabIndex={selected ? 0 : -1}
                    onClick={() => setActiveTab(tab.id)}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            <div
              id="tabpanel-capture"
              role="tabpanel"
              aria-labelledby="tab-capture"
              hidden={activeTab !== 'capture'}
            >
              {activeTab === 'capture' && (
                <CaptureStreamTab
                  camera={camera}
                  totalBandwidthKbps={snapshot.bandwidth_kbps}
                  bandwidthCapKbps={snapshot.bandwidth_cap_kbps || DEFAULT_BANDWIDTH_CAP_KBPS}
                  disabled={disabled}
                  onUpdateConfig={(patch) => onUpdateConfig(camera.stable_key, patch)}
                  onIdentify={() => onIdentify(camera.stable_key)}
                  onOpenCopyDialog={onOpenCopyDialog}
                />
              )}
            </div>

            <div
              id="tabpanel-detection"
              role="tabpanel"
              aria-labelledby="tab-detection"
              hidden={activeTab !== 'detection'}
            >
              {activeTab === 'detection' && (
                <DetectionTab
                  camera={camera}
                  disabled={disabled}
                  onUpdateConfig={(patch) => onUpdateConfig(camera.stable_key, patch)}
                />
              )}
            </div>

            <div
              id="tabpanel-transform"
              role="tabpanel"
              aria-labelledby="tab-transform"
              hidden={activeTab !== 'transform'}
            >
              {activeTab === 'transform' && (
                <TransformTab
                  camera={camera}
                  disabled={disabled}
                  unsavedChanges={snapshot.unsaved_changes}
                  saving={saving}
                  onSaveConfig={onSaveConfig}
                  onUpdateConfig={(patch) => onUpdateConfig(camera.stable_key, patch)}
                />
              )}
            </div>

            <div
              id="tabpanel-calibration"
              role="tabpanel"
              aria-labelledby="tab-calibration"
              hidden={activeTab !== 'calibration'}
            >
              {activeTab === 'calibration' && (
                <CalibrationTab
                  camera={camera}
                  disabled={disabled}
                  unsavedChanges={snapshot.unsaved_changes}
                  saving={saving}
                  onSaveConfig={onSaveConfig}
                  onStart={(opts) => onCalibrateStart(camera.stable_key, opts)}
                  onCapture={() => onCalibrateCapture(camera.stable_key)}
                  onSolve={() => onCalibrateSolve(camera.stable_key)}
                  onCancel={() => onCalibrateCancel(camera.stable_key)}
                  onDeleteSample={(sampleId) =>
                    onCalibrateDeleteSample(camera.stable_key, sampleId)
                  }
                  onExportJson={(format, width, height) =>
                    onCalibrateExportJson(camera.stable_key, format, width, height)
                  }
                  onImportJson={(format, data) =>
                    onCalibrateImportJson(camera.stable_key, format, data)
                  }
                />
              )}
            </div>
          </div>
        </aside>
      </div>
    </section>
  );
}
