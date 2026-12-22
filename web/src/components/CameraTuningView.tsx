import {useCallback, useEffect, useId, useRef, useState, type KeyboardEvent, type MouseEvent} from 'react';
import {hitTestCameraTag, renderCameraCanvas} from '../render/cameraCanvas';
import {
  observeCanvasCssSize,
  resolveCanvasDpr,
  syncCanvasBackingStore,
  type CanvasLogicalSize,
} from '../render/canvasMetrics';
import type {CalibrationCaptureOutcome, VisionStore} from '../store/visionStore';
import {
  DEFAULT_BANDWIDTH_CAP_KBPS,
  FMS_LOW_BW_MAX_FPS,
  FMS_LOW_BW_MAX_WIDTH_PX,
  resolveFmsStreamActiveMode,
  resolveRadioBandwidthLimitKbps,
  STALE_FRAME_THRESHOLD_MS,
  US_PER_MS,
  type AppSnapshot,
  type CalibrationImportFormat,
  type CalibrationIoFormat,
  type CalibrationStartRequest,
  type CameraConfigPatch,
  type CameraState,
  type ImportCalibrationResponse,
  type LatencyCalibrationCancelResponse,
  type LatencyCalibrationFinishResponse,
  type LatencyCalibrationStartResponse,
  type MlCapabilities,
  type MlModelUploadResponse,
  type OverlayOptions,
  type QuarantineClearResponse,
} from '../types';
import {CalibrationTab} from './CalibrationTab';
import {
  CameraFaultBanners,
  getCameraFeedback,
  formatFrameAge,
  getCameraStatusDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {CaptureStreamTab} from './CaptureStreamTab';
import {DetectionTab} from './DetectionTab';
import {
  IconAlertTriangle,
  IconCamera,
  IconCrosshair,
  IconXOctagon,
} from './Icons';
import {PipelinesTab} from './PipelinesTab';
import {sourceMode} from './telemetryStatus';
import {TagsTable} from './TagsTable';
import {TransformTab} from './TransformTab';
import {useStabilizedAlerts} from './uiStability';

// Minimum and fallback 16:9 detail viewport canvas dimensions.
const MIN_VIEWPORT_WIDTH_PX = 640;
const MIN_VIEWPORT_HEIGHT_PX = 360;
const FALLBACK_VIEWPORT_WIDTH_PX = 960;
const FALLBACK_VIEWPORT_HEIGHT_PX = 540;

const CLEAN_OVERLAYS: OverlayOptions = {
  showQuads: false,
  showTagIds: false,
  showCornerIndices: false,
  showRejected: false,
  showObjects: false,
  showDepth: false,
  showCrosshair: false,
};

export type ControlTabId = 'capture' | 'pipelines' | 'detection' | 'transform' | 'calibration';

const CONTROL_TABS: readonly {id: ControlTabId; label: string}[] = [
  {id: 'capture', label: 'Capture & Stream'},
  {id: 'pipelines', label: 'Pipelines'},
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
  onUpdateConfig: (stableKey: string, patch: CameraConfigPatch) => Promise<boolean | void>;
  onSaveConfig: () => Promise<void>;
  onIdentify: (stableKey: string) => Promise<void>;
  onCaptureSnapshot: (stableKey: string) => Promise<void>;
  onOpenCopyDialog: () => void;
  onCalibrateStart: (stableKey: string, opts?: CalibrationStartRequest) => Promise<void>;
  onCalibrateCapture: (stableKey: string) => Promise<CalibrationCaptureOutcome | void>;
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
  onRefreshModels?: () => Promise<MlCapabilities | null>;
  onUploadModel?: (file: File) => Promise<MlModelUploadResponse | null>;
  onClearQuarantine?: (stableKey: string) => Promise<QuarantineClearResponse | null>;
  onStartLatencyCal?: (stableKey: string) => Promise<LatencyCalibrationStartResponse | null>;
  onFinishLatencyCal?: (
    stableKey: string,
    apply: boolean,
  ) => Promise<LatencyCalibrationFinishResponse | null>;
  onCancelLatencyCal?: (stableKey: string) => Promise<LatencyCalibrationCancelResponse | null>;
  initialTab?: ControlTabId;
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
  onRefreshModels,
  onUploadModel,
  onClearQuarantine,
  onStartLatencyCal,
  onFinishLatencyCal,
  onCancelLatencyCal,
  initialTab = 'capture',
}: CameraTuningViewProps) {
  const headingId = useId();
  const [activeTab, setActiveTab] = useState<ControlTabId>(initialTab);
  const [snapBusy, setSnapBusy] = useState(false);
  const [quarantineBusy, setQuarantineBusy] = useState(false);
  const [clean, setClean] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [alertsCollapsed, setAlertsCollapsed] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const drawerBodyRef = useRef<HTMLDivElement | null>(null);

  // Reset manual alert-overlay collapse when switching cameras.
  useEffect(() => {
    setAlertsCollapsed(false);
  }, [camera?.stable_key]);

  // Reset drawer scroll position when switching tabs or cameras so top headers are never sliced.
  useEffect(() => {
    if (drawerBodyRef.current) {
      drawerBodyRef.current.scrollTop = 0;
    }
  }, [activeTab, camera?.stable_key]);

  useEffect(() => {
    const sync = () => setFullscreen(Boolean(document.fullscreenElement));
    const escape = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape' && !document.fullscreenElement) setFullscreen(false);
    };
    document.addEventListener('fullscreenchange', sync);
    document.addEventListener('keydown', escape);
    return () => {
      document.removeEventListener('fullscreenchange', sync);
      document.removeEventListener('keydown', escape);
    };
  }, []);

  async function toggleFullscreen() {
    if (fullscreen) {
      if (document.fullscreenElement) await document.exitFullscreen();
      setFullscreen(false);
      return;
    }
    // Browsers without element fullscreen can still expand to the viewport.
    setFullscreen(true);
    await stageRef.current?.requestFullscreen?.().catch(() => {});
  }

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logicalSizeRef = useRef<CanvasLogicalSize>({
    width: FALLBACK_VIEWPORT_WIDTH_PX,
    height: FALLBACK_VIEWPORT_HEIGHT_PX,
  });
  const ageReadoutRef = useRef<HTMLSpanElement | null>(null);
  const tabRefs = useRef<Record<ControlTabId, HTMLButtonElement | null>>({
    capture: null,
    pipelines: null,
    detection: null,
    transform: null,
    calibration: null,
  });

  // Refs read by the 60 Hz requestAnimationFrame loop without re-subscribing React effects
  const cameraRef = useRef<CameraState | null>(camera);
  cameraRef.current = camera;
  const overlaysRef = useRef<OverlayOptions>(overlays);
  overlaysRef.current = clean ? CLEAN_OVERLAYS : overlays;
  const selectedTagRef = useRef<number | null>(selectedTagId);
  selectedTagRef.current = clean ? null : selectedTagId;

  useEffect(() => {
    if (!camera) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', {alpha: false});
    if (!ctx) return;

    let rafId = 0;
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
    let lastOverlaysRef: OverlayOptions | null = null;
    let lastSelectedTag: number | null = null;
    let lastStaleAgeKey = '';
    let lastBufStatus: unknown = null;
    let lastBufOsFault: unknown = null;
    let lastBufIdentify = false;
    let lastBufCalibrated = false;

    const disconnectResize = observeCanvasCssSize(
      canvas,
      MIN_VIEWPORT_WIDTH_PX,
      MIN_VIEWPORT_HEIGHT_PX,
      FALLBACK_VIEWPORT_WIDTH_PX,
      FALLBACK_VIEWPORT_HEIGHT_PX,
      (nextSize) => {
        logicalSizeRef.current = nextSize;
      },
    );

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      const cam = cameraRef.current;
      if (!cam) return;

      const ageMs = store.computedFrameAgeMs(cam.stable_key, nowMs);
      // Late video from a healthy camera must not be painted over as a frozen camera.
      const staleThresholdMs = store.isVideoDelayed(cam.stable_key, nowMs)
        ? Number.POSITIVE_INFINITY
        : store.staleThresholdMsForCamera(cam.stable_key);
      const ageText = formatFrameAge(ageMs, cam.enabled, 2);
      if (ageReadoutRef.current && ageText !== lastAgeText) {
        ageReadoutRef.current.textContent = ageText;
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
      const ov = overlaysRef.current;
      const selTag = selectedTagRef.current;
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
        ov !== lastOverlaysRef ||
        selTag !== lastSelectedTag ||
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
          ...ov,
          selectedTagId: selTag,
          compact: false,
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
      lastOverlaysRef = ov;
      lastSelectedTag = selTag;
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
  }, [store, camera?.stable_key]);

  function handleCanvasClick(ev: MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas || !camera || clean) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const {width: logicalW, height: logicalH} = logicalSizeRef.current;
    const clickX = ((ev.clientX - rect.left) / rect.width) * logicalW;
    const clickY = ((ev.clientY - rect.top) / rect.height) * logicalH;
    const buf = store.getCameraBuffer(camera.stable_key);
    const hitId = hitTestCameraTag(
      buf,
      camera,
      logicalW,
      logicalH,
      clickX,
      clickY,
    );
    onSelectTag(hitId === selectedTagId ? null : hitId);
  }

  const activeCameraKey = camera?.stable_key ?? '';
  const handleUpdateCurrentCamera = useCallback(
    (patch: CameraConfigPatch) => onUpdateConfig(activeCameraKey, patch),
    [onUpdateConfig, activeCameraKey],
  );
  const handleCalStart = useCallback(
    (opts: CalibrationStartRequest) => onCalibrateStart(activeCameraKey, opts),
    [onCalibrateStart, activeCameraKey],
  );
  const handleCalCapture = useCallback(
    () => onCalibrateCapture(activeCameraKey),
    [onCalibrateCapture, activeCameraKey],
  );
  const handleCalSolve = useCallback(
    () => onCalibrateSolve(activeCameraKey),
    [onCalibrateSolve, activeCameraKey],
  );
  const handleCalCancel = useCallback(
    () => onCalibrateCancel(activeCameraKey),
    [onCalibrateCancel, activeCameraKey],
  );
  const handleCalDeleteSample = useCallback(
    (sampleId: number) => onCalibrateDeleteSample(activeCameraKey, sampleId),
    [onCalibrateDeleteSample, activeCameraKey],
  );
  const handleCalExportJson = useCallback(
    (format: CalibrationIoFormat, width?: number, height?: number) =>
      onCalibrateExportJson(activeCameraKey, format, width, height),
    [onCalibrateExportJson, activeCameraKey],
  );
  const handleCalImportJson = useCallback(
    (format: CalibrationImportFormat, data: unknown) =>
      onCalibrateImportJson(activeCameraKey, format, data),
    [onCalibrateImportJson, activeCameraKey],
  );
  const getLastError = useCallback(
    () => store.getUiState().lastError,
    [store],
  );
  const handleRefreshModels = useCallback(
    () => (onRefreshModels ? onRefreshModels() : store.refreshModels()),
    [onRefreshModels, store],
  );
  const handleUploadModel = useCallback(
    (file: File) => (onUploadModel ? onUploadModel(file) : store.uploadModel(file)),
    [onUploadModel, store],
  );
  const handleDownloadCatalogAsset = useCallback(
    (id: string) => store.downloadCatalogAsset(id),
    [store],
  );
  const handleSyncDefaultCatalogAssets = useCallback(
    () => store.syncDefaultCatalogAssets(),
    [store],
  );
  const handleClearQuarantine = useCallback(async () => {
    if (!activeCameraKey || disabled || quarantineBusy) return;
    setQuarantineBusy(true);
    try {
      if (onClearQuarantine) {
        await onClearQuarantine(activeCameraKey);
      } else {
        await store.clearCameraQuarantine(activeCameraKey);
      }
    } finally {
      setQuarantineBusy(false);
    }
  }, [activeCameraKey, disabled, quarantineBusy, onClearQuarantine, store]);
  const handleStartLatencyCal = useCallback(
    () =>
      onStartLatencyCal
        ? onStartLatencyCal(activeCameraKey)
        : store.startLatencyCalibration(activeCameraKey),
    [onStartLatencyCal, store, activeCameraKey],
  );
  const handleFinishLatencyCal = useCallback(
    (apply: boolean) =>
      onFinishLatencyCal
        ? onFinishLatencyCal(activeCameraKey, apply)
        : store.finishLatencyCalibration(activeCameraKey, apply),
    [onFinishLatencyCal, store, activeCameraKey],
  );
  const handleCancelLatencyCal = useCallback(
    () =>
      onCancelLatencyCal
        ? onCancelLatencyCal(activeCameraKey)
        : store.cancelLatencyCalibration(activeCameraKey),
    [onCancelLatencyCal, store, activeCameraKey],
  );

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

  const liveAgeMs = camera ? store.computedFrameAgeMs(camera.stable_key) : 0;
  const activeStaleThresholdMs = camera
    ? store.staleThresholdMsForCamera(camera.stable_key)
    : STALE_FRAME_THRESHOLD_MS;
  const videoDelayed = camera ? store.isVideoDelayed(camera.stable_key) : false;
  const feedback = camera
    ? getCameraFeedback(
        camera,
        liveAgeMs,
        snapshot.field.name,
        activeStaleThresholdMs,
        videoDelayed,
      )
    : null;
  const isCalibratingCamera = Boolean(camera?.calibration_session.active);
  // During active calibration, suppress non-critical pose/calibration reminders on the video
  // overlay so the board and corners stay clear while keeping all camera health faults immediate.
  const rawViewportAlerts = feedback
    ? isCalibratingCamera
      ? feedback.alerts.filter(
          (a) =>
            a.id !== 'uncalibrated' &&
            a.id !== 'unknown_tags' &&
            a.id !== 'high_ambiguity' &&
            a.id !== 'high_ambiguity_warning' &&
            a.id !== 'single_tag_rejected' &&
            a.id !== 'extrinsics_invalid',
        )
      : feedback.alerts
    : [];
  const visibleAlerts = useStabilizedAlerts(
    rawViewportAlerts,
    camera?.stable_key ?? '',
  );

  if (!camera || !feedback) {
    return (
      <section className="empty-state" aria-labelledby={headingId}>
        <h2 id={headingId} className="panel-heading">
          No Camera Selected
        </h2>
        <p>Select a camera from the Overview Grid to begin tuning.</p>
      </section>
    );
  }

  const {poseTrust} = feedback;
  const hasFaultAlert = visibleAlerts.some((alert) => alert.severity === 'fault');
  const fpsWarn = camera.mode_mismatch || camera.fps_degraded;
  const ageFault =
    camera.enabled &&
    (camera.status === 'stale' || (liveAgeMs > activeStaleThresholdMs && !videoDelayed));

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      <h2 id={headingId} className="visually-hidden">
        Camera Tuning: {camera.name}
      </h2>

      {/* Viewport-Locked Split-Pane: Pinned Live Video Stage + Independently Scrolling Tuning Drawer */}
      <div className="camera-workspace">
        {/* Left Stage: Inline Switcher + Live Video + 5-KPI Hairline Bar + Inline Overlays */}
        <div className="camera-stage">
          <div ref={stageRef} className="panel panel-tight camera-stage-panel" data-fullscreen={fullscreen}>
            <div className="panel-header camera-stage-header">
              <div className="camera-stage-header-lead">
                <div
                  className="camera-stage-switcher"
                  role="group"
                  aria-label="Switch active camera"
                >
                  {snapshot.cameras.filter((cam) => !cam.persisted_offline ||
                    cam.stable_key === camera.stable_key).map((cam) => {
                    const camAge = store.computedFrameAgeMs(cam.stable_key);
                    const camStaleThreshold = store.staleThresholdMsForCamera(cam.stable_key);
                    const st = getCameraStatusDisplay(cam, camAge, camStaleThreshold);
                    const isActive = cam.stable_key === camera.stable_key;
                    return (
                      <button
                        key={cam.stable_key}
                        type="button"
                        className={`camera-stage-switch-btn${isActive ? ' camera-stage-switch-btn-active' : ''}`}
                        data-severity={st.severity}
                        aria-pressed={isActive}
                        aria-label={`${cam.name}, status ${st.label}`}
                        title={`${cam.name} (${st.label}) · ${cam.negotiated_mode.width}×${cam.negotiated_mode.height} · ${cam.active_backend}`}
                        onClick={() => onSelectCamera(cam.stable_key)}
                      >
                        <span
                          className={`status-dot status-dot-${st.severity}`}
                          aria-hidden="true"
                        />
                        <span>{cam.name}</span>
                      </button>
                    );
                  })}
                </div>
                <span className="field-hint camera-stage-source" title={`${camera.negotiated_mode.width}×${camera.negotiated_mode.height} · ${camera.active_backend}`}>
                  {sourceMode(snapshot, store.getUiState().transportMode)}
                </span>
                {(() => {
                  const fmsActiveMode = resolveFmsStreamActiveMode(snapshot);
                  if (fmsActiveMode === 'shed') {
                    return (
                      <StatusBadge
                        className="fms-shed-badge"
                        severity="warn"
                        label="FMS Match — Video Paused"
                        title="Browser JPEG video encoding is intentionally paused during FMS-attached enabled matches to preserve Mac mini CPU and VH-109 radio headroom. AprilTag detection and NT4 pose publishing remain live at full rate."
                      />
                    );
                  }
                  if (fmsActiveMode === 'low_bw') {
                    return (
                      <StatusBadge
                        className="fms-shed-badge"
                        severity="warn"
                        label={`FMS Match — Low-BW (${FMS_LOW_BW_MAX_FPS} fps)`}
                        title={`Browser JPEG video is throttled to compact ${FMS_LOW_BW_MAX_WIDTH_PX}px previews at ≤${FMS_LOW_BW_MAX_FPS} fps during FMS-attached enabled matches to preserve VH-109 radio headroom. AprilTag detection and NT4 pose publishing remain live at full rate.`}
                      />
                    );
                  }
                  return null;
                })()}
              </div>

              <div className="camera-stage-header-actions">
                <button
                  type="button"
                  className="btn btn-compact"
                  onClick={() => void onIdentify(camera.stable_key)}
                >
                  <IconCrosshair size={14} />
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
                  <IconCamera size={14} />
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
                aria-label={`Grayscale camera stream for ${camera.name}`}
                onClick={handleCanvasClick}
              />
              {/* Non-flow alert overlay keeps video, KPIs, and tuning drawer vertically pinned */}
              {visibleAlerts.length > 0 && (
                <div
                  className="viewport-alert-overlay"
                  data-collapsed={alertsCollapsed}
                >
                  {alertsCollapsed ? (
                    <button
                      type="button"
                      className={`viewport-alert-pill ${
                        hasFaultAlert
                          ? 'viewport-alert-pill-fault'
                          : 'viewport-alert-pill-warn'
                      }`}
                      aria-expanded={false}
                      onClick={() => setAlertsCollapsed(false)}
                    >
                      {hasFaultAlert ? (
                        <IconXOctagon size={14} />
                      ) : (
                        <IconAlertTriangle size={14} />
                      )}
                      <span>
                        {visibleAlerts.length} {visibleAlerts.length === 1 ? 'Alert' : 'Alerts'}
                      </span>
                    </button>
                  ) : (
                    <div className="viewport-alert-sheet">
                      <CameraFaultBanners
                        alerts={visibleAlerts}
                        onClearQuarantine={handleClearQuarantine}
                        clearQuarantineDisabled={disabled}
                        clearQuarantineBusy={quarantineBusy}
                        clearQuarantineDisabledTitle="Match Lock is active — unlock before clearing camera quarantine"
                      />
                      <button
                        type="button"
                        className="btn btn-compact viewport-alert-collapse-btn"
                        aria-expanded={true}
                        aria-label="Hide camera alert banners"
                        title="Collapse alerts to a compact corner pill"
                        onClick={() => setAlertsCollapsed(true)}
                      >
                        Hide
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Compact Single-Row 5-KPI Hairline Bar (tabular-nums, explicit units) */}
            <div className="telemetry-bar telemetry-bar-5" aria-label="Camera live key numbers">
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
                    ? `STALE (>${activeStaleThresholdMs} ms)`
                    : videoDelayed
                      ? 'Video delayed'
                      : `Fresh (<${activeStaleThresholdMs} ms)`}
                </span>
              </div>

              <div className="telemetry-kpi">
                {(() => {
                  const fmsActiveMode = resolveFmsStreamActiveMode(snapshot);
                  const isShed = fmsActiveMode === 'shed';
                  const isLowBw = fmsActiveMode === 'low_bw';
                  return (
                    <>
                      <span className="kpi-focal-label">Stream Bitrate</span>
                      <span className="telemetry-kpi-val">
                        {isShed || camera.stream.enabled === false
                          ? '0'
                          : Math.round(camera.estimated_bitrate_kbps)}
                        <span className="kpi-focal-unit">kbps</span>
                      </span>
                      <span
                        className="metric-sub"
                        title={
                          isShed
                            ? 'FMS Match — Video Paused (detection & NT4 live)'
                            : isLowBw
                              ? `FMS Match — Low-BW (${FMS_LOW_BW_MAX_FPS} fps · ${FMS_LOW_BW_MAX_WIDTH_PX}px; detection & NT4 live)`
                              : camera.stream.enabled === false
                                ? 'Stream paused (Zero BW)'
                                : `Scale ${Math.round(camera.stream.scale * 100)}% · Max ${camera.stream.max_fps} fps`
                        }
                      >
                        {isShed
                          ? 'FMS Video Paused'
                          : isLowBw
                            ? `FMS Low-BW (${FMS_LOW_BW_MAX_FPS} fps)`
                            : camera.stream.enabled === false
                              ? 'Paused (Zero BW)'
                              : `${Math.round(camera.stream.scale * 100)}% · ${camera.stream.max_fps} fps`}
                      </span>
                    </>
                  );
                })()}
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Pose Trust</span>
                <div className="telemetry-kpi-badge-slot">
                  <StatusBadge {...poseTrust} />
                </div>
                <span className="metric-sub">
                  {camera.visible_tag_count} valid {camera.visible_tag_count === 1 ? 'tag' : 'tags'}
                </span>
              </div>
            </div>

            {/* Compact Inline Overlay Toggles */}
            <div
              className="overlay-controls"
              role="group"
              aria-label="Canvas overlay toggles"
            >
              <button type="button" className="btn btn-compact" aria-pressed={clean}
                onClick={() => setClean(!clean)}>Clean View</button>
              {!clean && (
                [
                  ['showQuads', 'Quads'],
                  ['showTagIds', 'Tag IDs'],
                  ['showCornerIndices', 'All corners'],
                  ['showRejected', 'Rejected'],
                  ['showObjects', 'Objects'],
                  ['showDepth', 'Depth'],
                  ['showCrosshair', 'Crosshair'],
                ] as [keyof OverlayOptions, string][]
              ).map(([key, label]) => (
                <label key={key} className="check-label overlay-toggle-chip" htmlFor={`cam-ov-${key}`}>
                  <input
                    id={`cam-ov-${key}`}
                    type="checkbox"
                    checked={overlays[key]}
                    onChange={() => onToggleOverlay(key)}
                  />
                  <span>{label}</span>
                </label>
              ))}
              <button type="button" className="btn btn-compact fullscreen-button"
                aria-pressed={fullscreen} onClick={() => void toggleFullscreen()}>
                {fullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
              </button>
            </div>
          </div>
        </div>

        {/* Right Controls Drawer: Sticky Tabs + Independently Scrolling Tab Panel */}
        <aside className="tuning-drawer" aria-label={`Tuning controls for ${camera.name}`}>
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

          <div ref={drawerBodyRef} className="tuning-drawer-body">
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
                  radioLimitKbps={resolveRadioBandwidthLimitKbps(snapshot)}
                  disabled={disabled}
                  onUpdateConfig={handleUpdateCurrentCamera}
                  onOpenCopyDialog={onOpenCopyDialog}
                />
              )}
            </div>

            <div
              id="tabpanel-pipelines"
              role="tabpanel"
              aria-labelledby="tab-pipelines"
              hidden={activeTab !== 'pipelines'}
            >
              {activeTab === 'pipelines' && (
                <PipelinesTab
                  camera={camera}
                  mlCapabilities={snapshot.ml_capabilities}
                  assetCatalog={snapshot.asset_catalog}
                  disabled={disabled}
                  unsavedChanges={snapshot.unsaved_changes}
                  saving={saving}
                  onUpdateConfig={handleUpdateCurrentCamera}
                  onSaveConfig={onSaveConfig}
                  onRefreshModels={handleRefreshModels}
                  onUploadModel={handleUploadModel}
                  onDownloadCatalogAsset={handleDownloadCatalogAsset}
                  onSyncDefaultCatalogAssets={handleSyncDefaultCatalogAssets}
                  getLastError={getLastError}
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
                  onUpdateConfig={handleUpdateCurrentCamera}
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
                  onUpdateConfig={handleUpdateCurrentCamera}
                  onStartLatencyCal={handleStartLatencyCal}
                  onFinishLatencyCal={handleFinishLatencyCal}
                  onCancelLatencyCal={handleCancelLatencyCal}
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
                  onStart={handleCalStart}
                  onCapture={handleCalCapture}
                  onSolve={handleCalSolve}
                  onCancel={handleCalCancel}
                  onDeleteSample={handleCalDeleteSample}
                  onExportJson={handleCalExportJson}
                  onImportJson={handleCalImportJson}
                  getLastError={getLastError}
                />
              )}
            </div>
          </div>
        </aside>

        {/* Live Detected Tags Table docked under the camera stage on desktop (zero outer scroll) */}
        <TagsTable
          camera={camera}
          selectedTagId={selectedTagId}
          onSelectTag={onSelectTag}
        />
      </div>
    </section>
  );
}
