import {useEffect, useId, useRef, useState} from 'react';
import {
  observeCanvasCssSize,
  resolveCanvasDpr,
  syncCanvasBackingStore,
  type CanvasLogicalSize,
} from '../render/canvasMetrics';
import {renderFieldCanvas} from '../render/fieldCanvas';
import {
  getLoadedFieldGraphic,
  hasBundledFieldGraphic,
} from '../render/fieldImages';
import type {VisionStore} from '../store/visionStore';
import {
  getCameraVisualIdentity,
  LAYOUT_SHORT_HASH_CHARS,
  RAD_TO_DEG,
  type AppSnapshot,
} from '../types';
import {MatchFeeds} from './MatchFeeds';
import {clockNeedsAttention, fusionStatus, staleFusionAge} from './telemetryStatus';
import {
  formatFrameAge,
  getPoseTrustDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {
  CameraMarkerSwatch,
  IconAlertTriangle,
  IconSettings,
  IconXOctagon,
} from './Icons';

interface FieldFusionViewProps {
  matchView?: boolean;
  snapshot: AppSnapshot;
  store: VisionStore;
  selectedCameraKey: string | null;
  selectedTagId: number | null;
  onSelectCamera: (stableKey: string) => void;
  onOpenSetup: () => void;
}

// Field map canvas minimum & fallback dimensions.
const MIN_FIELD_CANVAS_WIDTH_PX = 540;
const MIN_FIELD_CANVAS_HEIGHT_PX = 280;
const FALLBACK_FIELD_CANVAS_WIDTH_PX = 900;
const FALLBACK_FIELD_CANVAS_HEIGHT_PX = 480;
const STALE_VEIL_REDRAW_BUCKET_MS = 100; // Quantize stale fused pose canvas redraws to 10 Hz
const CM_PER_M = 100;
const FIELD_GRAPHIC_STORAGE_KEY = 'theia.showFieldGraphic';

function readStoredShowFieldGraphic(): boolean {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') {
    return true;
  }
  try {
    const storage = window.localStorage;
    if (typeof storage.getItem !== 'function') return true;
    const raw = storage.getItem(FIELD_GRAPHIC_STORAGE_KEY);
    if (raw === 'false') return false;
    if (raw === 'true') return true;
  } catch {
    // Ignore storage access errors in restricted/private browser contexts
  }
  return true;
}

function writeStoredShowFieldGraphic(show: boolean): void {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') {
    return;
  }
  try {
    const storage = window.localStorage;
    if (typeof storage.setItem === 'function') {
      storage.setItem(FIELD_GRAPHIC_STORAGE_KEY, String(show));
    }
  } catch {
    // Ignore storage write errors
  }
}

function detectDocumentDarkTheme(): boolean {
  if (typeof document === 'undefined') return false;
  const attr = document.documentElement.dataset.theme;
  if (attr === 'dark') return true;
  if (attr === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

export function FieldFusionView({
  matchView = false,
  snapshot,
  store,
  selectedCameraKey,
  selectedTagId,
  onSelectCamera,
  onOpenSetup,
}: FieldFusionViewProps) {
  const headingId = useId();
  const perCamTableId = useId();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logicalSizeRef = useRef<CanvasLogicalSize>({
    width: FALLBACK_FIELD_CANVAS_WIDTH_PX,
    height: FALLBACK_FIELD_CANVAS_HEIGHT_PX,
  });
  const [showFieldGraphic, setShowFieldGraphic] = useState<boolean>(
    readStoredShowFieldGraphic,
  );
  const [showSightlines, setShowSightlines] = useState(true);
  const [showCovariance, setShowCovariance] = useState(true);
  const [showCameraPoses, setShowCameraPoses] = useState(true);
  const [graphicLoadTick, setGraphicLoadTick] = useState(0);

  const graphicAvailable = hasBundledFieldGraphic(snapshot.field);

  // Refs for rAF Field Canvas loop
  const snapRef = useRef(snapshot);
  snapRef.current = snapshot;
  const graphicLoadTickRef = useRef(graphicLoadTick);
  graphicLoadTickRef.current = graphicLoadTick;
  const optsRef = useRef({
    selectedCameraKey,
    selectedTagId,
    showFieldGraphic,
    showSightlines,
    showCovariance,
    showCameraPoses,
  });
  optsRef.current = {
    selectedCameraKey,
    selectedTagId,
    showFieldGraphic,
    showSightlines,
    showCovariance,
    showCameraPoses,
  };

  useEffect(() => {
    if (!showFieldGraphic || !hasBundledFieldGraphic(snapshot.field)) return;
    let cancelled = false;
    getLoadedFieldGraphic(snapshot.field, () => {
      if (!cancelled) {
        setGraphicLoadTick((n) => n + 1);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [snapshot.field, showFieldGraphic]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', {alpha: false});
    if (!ctx) return;

    let rafId = 0;
    let hasDrawnOnce = false;
    let lastLogicalW = -1;
    let lastLogicalH = -1;
    let lastDpr = -1;
    let lastFieldRef: unknown = null;
    let lastCamerasRef: unknown = null;
    let lastFusionRef: unknown = null;
    let lastTruthRef: unknown = null;
    let lastTheme: 'light' | 'dark' | null = null;
    let lastSelectedCameraKey: string | null = null;
    let lastSelectedTagId: number | null = null;
    let lastShowFieldGraphic = true;
    let lastGraphicLoadTick = -1;
    let lastShowSightlines = true;
    let lastShowCovariance = true;
    let lastShowCameraPoses = true;
    let lastStaleAgeBucket = -1;

    const disconnectResize = observeCanvasCssSize(
      canvas,
      MIN_FIELD_CANVAS_WIDTH_PX,
      MIN_FIELD_CANVAS_HEIGHT_PX,
      FALLBACK_FIELD_CANVAS_WIDTH_PX,
      FALLBACK_FIELD_CANVAS_HEIGHT_PX,
      (nextSize) => {
        logicalSizeRef.current = nextSize;
      },
    );

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);

      const {width: logicalW, height: logicalH} = logicalSizeRef.current;
      const dpr = resolveCanvasDpr();
      const resized =
        logicalW !== lastLogicalW ||
        logicalH !== lastLogicalH ||
        dpr !== lastDpr;
      if (resized) {
        syncCanvasBackingStore(canvas, ctx, logicalW, logicalH, dpr);
      }

      const snap = snapRef.current;
      const fusion = store.getLatestFusion() ?? snap.fusion;
      const truth = store.getLatestTruth() ?? null;
      const fusedAgeMs = store.computedFusionAgeMs(nowMs);
      const theme: 'light' | 'dark' = detectDocumentDarkTheme() ? 'dark' : 'light';
      const opts = optsRef.current;
      const loadTick = graphicLoadTickRef.current;
      const isFusedStale = Boolean(
        fusion.valid && staleFusionAge(fusedAgeMs),
      );
      // Quantize stale veil redraws to 100 ms steps while stale; -1 when fresh.
      const staleAgeBucket = isFusedStale
        ? Math.floor(fusedAgeMs / STALE_VEIL_REDRAW_BUCKET_MS)
        : -1;

      const dirty =
        !hasDrawnOnce ||
        resized ||
        snap.field !== lastFieldRef ||
        snap.cameras !== lastCamerasRef ||
        fusion !== lastFusionRef ||
        truth !== lastTruthRef ||
        theme !== lastTheme ||
        opts.selectedCameraKey !== lastSelectedCameraKey ||
        opts.selectedTagId !== lastSelectedTagId ||
        opts.showFieldGraphic !== lastShowFieldGraphic ||
        loadTick !== lastGraphicLoadTick ||
        opts.showSightlines !== lastShowSightlines ||
        opts.showCovariance !== lastShowCovariance ||
        opts.showCameraPoses !== lastShowCameraPoses ||
        staleAgeBucket !== lastStaleAgeBucket;

      if (!dirty) return;

      if (!resized) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      renderFieldCanvas(ctx, snap.field, fusion, snap.cameras, nowMs, {
        ...opts,
        theme,
        truth,
        fusedAgeMs,
        logicalWidth: logicalW,
        logicalHeight: logicalH,
      });

      hasDrawnOnce = true;
      lastLogicalW = logicalW;
      lastLogicalH = logicalH;
      lastDpr = dpr;
      lastFieldRef = snap.field;
      lastCamerasRef = snap.cameras;
      lastFusionRef = fusion;
      lastTruthRef = truth;
      lastTheme = theme;
      lastSelectedCameraKey = opts.selectedCameraKey;
      lastSelectedTagId = opts.selectedTagId;
      lastShowFieldGraphic = opts.showFieldGraphic;
      lastGraphicLoadTick = loadTick;
      lastShowSightlines = opts.showSightlines;
      lastShowCovariance = opts.showCovariance;
      lastShowCameraPoses = opts.showCameraPoses;
      lastStaleAgeBucket = staleAgeBucket;
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      disconnectResize();
    };
  }, [store]);

  const fusion = snapshot.fusion;
  const clock = snapshot.clock_sync;
  const fieldVersion = snapshot.field.layout_version;
  const fieldShortHash =
    snapshot.field.layout_hash ||
    (snapshot.field.layout_sha256
      ? snapshot.field.layout_sha256.slice(0, LAYOUT_SHORT_HASH_CHARS)
      : '');
  const fieldFullSha =
    snapshot.field.layout_sha256 || snapshot.field.layout_hash || '';
  const isDark = detectDocumentDarkTheme();

  const allUnknownTags = Array.from(
    new Set(
      snapshot.cameras.flatMap((c) => c.latest_result?.unknown_tag_ids ?? []),
    ),
  );

  const fusedAgeMs = store.computedFusionAgeMs();
  const fusedStale = fusion.valid && staleFusionAge(fusedAgeMs);
  const poseStatus = fusionStatus(fusion, fusedStale, clock);

  const camIndexByKey = new Map<string, number>();
  snapshot.cameras.forEach((c, i) => camIndexByKey.set(c.stable_key, i));

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Bold Disagreement Alert */}
      {fusion.disagreement_alert && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <span className="alert-icon">
            <IconXOctagon size={20} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              CAMERAS DISAGREE ON ROBOT POSE — Spread {fusion.max_disagreement_m.toFixed(2)} m / {fusion.max_disagreement_deg.toFixed(1)} deg (Threshold {fusion.disagreement_threshold_m.toFixed(2)} m / {fusion.disagreement_threshold_deg.toFixed(1)} deg)
            </span>
            <p className="alert-detail">
              At least two active cameras disagree on robot field position. Inspect camera extrinsics (especially Pitch/Yaw sign), verify USB ports were not swapped, and check camera mount rigidity.
            </p>
          </div>
        </div>
      )}

      {/* Unknown Tags / Wrong Field Layout Alert */}
      {allUnknownTags.length > 0 && (
        <div className="alert-banner alert-banner-fault" role="alert">
          <span className="alert-icon">
            <IconAlertTriangle size={20} />
          </span>
          <div className="alert-body">
            <span className="alert-title">
              WRONG FIELD LAYOUT DETECTED — Unknown Tag IDs Seen: {allUnknownTags.map((id) => `#${id}`).join(', ')}
            </span>
            <p className="alert-detail">
              These AprilTags are not defined in &ldquo;{snapshot.field.name}&rdquo;. Select the matching official FRC field layout or upload your custom WPILib field JSON in Setup &amp; Testing.
            </p>
          </div>
          {!matchView && <button
            type="button"
            className="btn btn-compact"
            onClick={onOpenSetup}
          >
            <IconSettings size={14} />
            <span>Configure Field / NT4</span>
          </button>}
        </div>
      )}

      {/* Asymmetric 2-Column Field & Fusion Cockpit */}
      <div className={matchView ? 'match-layout' : 'field-cockpit'}>
        {/* Left Primary Column: Proportional 2D Field Map */}
        <div className="panel panel-tight field-cockpit-map">
          <div className="panel-header">
            <div>
              <h2 id={headingId} className="panel-heading">
                {matchView ? 'Match View' : 'Field & Fusion'}
              </h2>
              <p className="field-hint">
                <strong>{snapshot.field.name}</strong> ({snapshot.field.length_m.toFixed(2)} m &times;{' '}
                {snapshot.field.width_m.toFixed(2)} m, {snapshot.field.tags.length} tags)
                {!matchView && (fieldVersion || fieldShortHash) && (
                  <>
                    {' · '}
                    <span
                      className="badge badge-neutral mono"
                      title={
                        fieldFullSha
                          ? `Field Layout SHA-256: ${fieldFullSha}`
                          : undefined
                      }
                    >
                      {fieldVersion ? `v${fieldVersion}` : 'layout'}
                      {fieldShortHash ? ` · ${fieldShortHash}` : ''}
                    </span>
                  </>
                )}
              </p>
            </div>
          </div>

          <div className="field-canvas-stage">
            <canvas
              ref={canvasRef}
              className="field-canvas"
              role="img"
              aria-label={`Top-down FRC field map showing fused robot pose and per-camera poses on ${snapshot.field.name}`}
            />
          </div>

          <div className="row-between">
            <div className="row-wrap">
              {fusion.valid && (
                <StatusBadge
                  className="field-pose-age-badge"
                  severity={fusedStale ? 'fault' : 'ok'}
                  label={
                    fusedStale
                      ? `Pose Stale (${formatFrameAge(fusedAgeMs, true, 1)})`
                      : `Pose Age ${formatFrameAge(fusedAgeMs, true, 1)}`
                  }
                />
              )}
            </div>
            <StatusBadge
              className="field-clock-badge"
              severity={clockNeedsAttention(clock) ? 'warn' : 'ok'}
              label={
                <>
                  Clock: {clock.clock_domain} · Spread{' '}
                  <span className="num-slot-ms">{clock.spread_ms.toFixed(1)} ms</span>
                </>
              }
            />
          </div>
        </div>

        {/* Keep pose quality visible independently of the camera table. */}
        <div className="stack-md field-cockpit-side">
          <div className="panel panel-tight">
            <div className="row-between">
              <h3 className="panel-heading">Fused pose</h3>
              <StatusBadge {...poseStatus} />
            </div>
            <div
              className="telemetry-bar telemetry-bar-2x2"
              aria-label="Fused multi-camera robot pose"
            >
              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused X</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? fusion.pose_2d.x_m.toFixed(2) : '—'}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span className="metric-sub">
                  {fusion.valid ? `±${(fusion.x_std_m * CM_PER_M).toFixed(1)} cm` : '—'}
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused Y</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? fusion.pose_2d.y_m.toFixed(2) : '—'}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span className="metric-sub">
                  {fusion.valid ? `±${(fusion.y_std_m * CM_PER_M).toFixed(1)} cm` : '—'}
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused Yaw</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? (fusion.pose_2d.yaw_rad * RAD_TO_DEG).toFixed(1) : '—'}
                  <span className="kpi-focal-unit">deg</span>
                </span>
                <span className="metric-sub">
                  {fusion.valid ? `±${(fusion.yaw_std_rad * RAD_TO_DEG).toFixed(1)} deg` : '—'}
                </span>
              </div>

              <div
                className={`telemetry-kpi ${
                  fusion.disagreement_alert ? 'telemetry-kpi-fault' : ''
                }`}
              >
                <span className="kpi-focal-label" title="Camera Disagreement">
                  Disagreement
                </span>
                <span className="telemetry-kpi-val">
                  {fusion.max_disagreement_m.toFixed(2)}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span
                  className="metric-sub"
                  title={`${fusion.max_disagreement_deg.toFixed(1)} deg (limit ${fusion.disagreement_threshold_m.toFixed(2)} m)`}
                >
                  {fusion.max_disagreement_deg.toFixed(1)}° · max {fusion.disagreement_threshold_m.toFixed(2)} m
                </span>
              </div>
            </div>

            <div className="row-wrap">
              <span className="section-subheading">Contributing cameras:</span>
              {fusion.contributing_cameras.length > 0 ? (
                fusion.contributing_cameras.map((name) => (
                  <StatusBadge key={name} severity="ok" label={name} />
                ))
              ) : (
                <StatusBadge severity="fault" label="None contributing" />
              )}
            </div>
          </div>
          {!matchView && (
            <div className="panel panel-tight">
              <h3 className="panel-heading">Map overlays</h3>
              <div className="field-map-controls">
                <label
                  className="check-label"
                  htmlFor="fm-graphic"
                  title={
                    !graphicAvailable
                      ? 'No bundled graphic for this layout'
                      : undefined
                  }
                >
                  <input
                    id="fm-graphic"
                    type="checkbox"
                    checked={graphicAvailable && showFieldGraphic}
                    disabled={!graphicAvailable}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setShowFieldGraphic(next);
                      writeStoredShowFieldGraphic(next);
                    }}
                  />
                  <span>Field Graphic</span>
                </label>
                <label className="check-label" htmlFor="fm-sight">
                  <input
                    id="fm-sight"
                    type="checkbox"
                    checked={showSightlines}
                    onChange={(e) => setShowSightlines(e.target.checked)}
                  />
                  <span>Sightlines</span>
                </label>
                <label className="check-label" htmlFor="fm-cov">
                  <input
                    id="fm-cov"
                    type="checkbox"
                    checked={showCovariance}
                    onChange={(e) => setShowCovariance(e.target.checked)}
                  />
                  <span>Covariance</span>
                </label>
                <label className="check-label" htmlFor="fm-cams">
                  <input
                    id="fm-cams"
                    type="checkbox"
                    checked={showCameraPoses}
                    onChange={(e) => setShowCameraPoses(e.target.checked)}
                  />
                  <span>Per-Camera Poses</span>
                </label>
              </div>
              <button
                type="button"
                className="btn btn-compact"
                onClick={onOpenSetup}
              >
                <IconSettings size={14} />
                <span>Configure Field / NT4</span>
              </button>
            </div>
          )}
        </div>

        {matchView ? <MatchFeeds snapshot={snapshot} store={store} /> : (
          <div className="panel panel-tight pose-table-panel">
            <h3 id={perCamTableId} className="panel-heading">
              Per-Camera Pose Estimates
            </h3>
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={perCamTableId}
              className="table-wrapper"
            >
              <table className="data-table data-table-responsive field-poses-table">
                <caption className="visually-hidden">
                  Individual camera robot pose estimates and fusion contribution status
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Camera</th>
                    <th scope="col" className="col-pose-val">X (m)</th>
                    <th scope="col" className="col-pose-val">Y (m)</th>
                    <th scope="col" className="col-pose-val">Yaw</th>
                    <th scope="col" className="col-trust">Tags / Trust</th>
                    <th scope="col" className="col-age-ms">Age</th>
                    <th scope="col" className="col-fusion">Fusion</th>
                  </tr>
                </thead>
                <tbody>
                  {fusion.per_camera_poses.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="text-muted">
                        No camera pose estimates available yet.
                      </td>
                    </tr>
                  ) : (
                    fusion.per_camera_poses.map((pcp, idx) => {
                      const camIdx = camIndexByKey.get(pcp.stable_key) ?? idx;
                      const idStyle = getCameraVisualIdentity(camIdx);
                      const color = isDark ? idStyle.colorDark : idStyle.colorLight;
                      const trust = getPoseTrustDisplay(pcp.pose_trust);
                      const age = store.computedCameraPoseAgeMs(pcp.stable_key, pcp.frame_age_ms);
                      const rowClass = !pcp.included_in_fusion
                        ? 'row-warn'
                        : selectedCameraKey === pcp.stable_key
                          ? 'row-active'
                          : undefined;

                      return (
                        <tr
                          key={pcp.stable_key}
                          className={rowClass}
                          onClick={() => onSelectCamera(pcp.stable_key)}
                        >
                          <th scope="row">
                            <button
                              type="button"
                              className="btn btn-compact btn-ghost"
                              title={`Inspect ${pcp.name} (${idStyle.shapeLabel} marker)`}
                              onClick={(ev) => {
                                ev.stopPropagation();
                                onSelectCamera(pcp.stable_key);
                              }}
                            >
                              <CameraMarkerSwatch index={camIdx} color={color} />
                              <span>{pcp.name}</span>
                            </button>
                          </th>
                          <td data-label="X (m)" className="mono col-pose-val">
                            {pcp.valid ? pcp.pose_2d.x_m.toFixed(2) : '—'}
                          </td>
                          <td data-label="Y (m)" className="mono col-pose-val">
                            {pcp.valid ? pcp.pose_2d.y_m.toFixed(2) : '—'}
                          </td>
                          <td data-label="Yaw" className="mono col-pose-val">
                            {pcp.valid
                              ? `${(pcp.pose_2d.yaw_rad * RAD_TO_DEG).toFixed(1)}°`
                              : '—'}
                          </td>
                          <td data-label="Tags / Trust" className="col-trust">
                            <span className="table-inline-group">
                              <span className="mono col-tag-count">{pcp.tag_count}</span>
                              <StatusBadge severity={trust.severity} label={trust.label} />
                            </span>
                          </td>
                          <td data-label="Age" className="mono col-age-ms">
                            {Math.round(age)} ms
                          </td>
                          <td data-label="Fusion" className="col-fusion">
                            {pcp.included_in_fusion ? (
                              <StatusBadge severity="ok" label="Included" />
                            ) : (
                              <StatusBadge
                                severity="warn"
                                label={pcp.exclude_reason || 'Excluded'}
                              />
                            )}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
