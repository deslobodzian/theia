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
  hasActiveSlamPipeline,
  isCameraConfigured,
  LAYOUT_SHORT_HASH_CHARS,
  normalizeFusionState,
  RAD_TO_DEG,
  SLAM_POLL_INTERVAL_MS,
  type AppSnapshot,
  type CameraState,
  type PerCameraPose,
  type SlamMapConfigPatch,
} from '../types';
import {MatchFeeds} from './MatchFeeds';
import {
  clockNeedsAttention,
  fusionStatus,
  isTalosTransport,
  staleFusionAge,
} from './telemetryStatus';
import {
  formatFrameAge,
  getPoseTrustDisplay,
  StatusBadge,
} from './CameraFaultBanners';
import {
  CameraMarkerSwatch,
  IconAlertTriangle,
  IconSettings,
  IconTrash,
  IconXOctagon,
} from './Icons';
import {
  formatSlamScaleBadge,
  SlamMapSettingsCard,
} from './SlamMapSettingsCard';
import {SlamViewport3D} from './SlamViewport3D';
import {useStabilizedAlerts} from './uiStability';

interface FieldFusionViewProps {
  matchView?: boolean;
  disabled?: boolean;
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

export interface ContributingCameraSlot {
  key: string;
  name: string;
  active: boolean;
  quarantined?: boolean;
}

/**
 * Keeps every enabled live camera (including cameras that dropped mid-session) in a
 * permanent, stable-order slot while excluding boot-offline (`persisted_offline`) entries
 * so stale saved ports never inflate or clutter Contributing Cameras.
 */
export function buildContributingCameraSlots(
  cameras: readonly AppSnapshot['cameras'][number][],
  fusion: AppSnapshot['fusion'],
): ContributingCameraSlot[] {
  const activeKeySet = new Set(fusion.contributing_camera_keys ?? []);
  const activeNameSet = new Set(fusion.contributing_cameras ?? []);
  const quarantinedKeySet = new Set(fusion.quarantined_camera_keys ?? []);
  const quarantinedNameSet = new Set(fusion.quarantined_cameras ?? []);
  const hasKeyParity =
    activeKeySet.size > 0 && activeKeySet.size === activeNameSet.size;
  const persistedOfflineKeys = new Set<string>();
  const persistedOfflineNames = new Set<string>();
  const seenKeys = new Set<string>();
  const seenNames = new Set<string>();
  const slots: ContributingCameraSlot[] = [];

  for (const cam of cameras) {
    if (cam.persisted_offline) {
      persistedOfflineKeys.add(cam.stable_key);
      persistedOfflineNames.add(cam.name);
      continue;
    }
    if (!cam.enabled) continue;
    seenKeys.add(cam.stable_key);
    seenNames.add(cam.name);
    const quarantined = Boolean(
      cam.quarantined ||
        quarantinedKeySet.has(cam.stable_key) ||
        quarantinedNameSet.has(cam.name),
    );
    const active =
      !quarantined &&
      activeNameSet.size > 0 &&
      (hasKeyParity
        ? activeKeySet.has(cam.stable_key)
        : activeNameSet.has(cam.name));
    slots.push({
      key: cam.stable_key,
      name: cam.name,
      active,
      ...(quarantined ? {quarantined: true} : {}),
    });
  }

  for (const pcp of fusion.per_camera_poses) {
    if (seenKeys.has(pcp.stable_key) || persistedOfflineKeys.has(pcp.stable_key)) {
      continue;
    }
    seenKeys.add(pcp.stable_key);
    seenNames.add(pcp.name);
    const quarantined = Boolean(
      quarantinedKeySet.has(pcp.stable_key) ||
        quarantinedNameSet.has(pcp.name) ||
        pcp.exclude_reason?.toLowerCase() === 'quarantined',
    );
    const active =
      !quarantined &&
      activeNameSet.size > 0 &&
      (pcp.included_in_fusion ||
        (hasKeyParity
          ? activeKeySet.has(pcp.stable_key)
          : activeNameSet.has(pcp.name)));
    slots.push({
      key: pcp.stable_key,
      name: pcp.name,
      active,
      ...(quarantined ? {quarantined: true} : {}),
    });
  }

  for (const name of fusion.contributing_cameras) {
    if (seenNames.has(name) || persistedOfflineNames.has(name)) continue;
    seenNames.add(name);
    slots.push({key: `name:${name}`, name, active: true});
  }

  return slots;
}

/**
 * Excludes boot-offline (`persisted_offline`) cameras from Per-Camera Pose rows while
 * preserving all live cameras (including cameras that drop mid-session) in stable order.
 */
export function filterOrderedPerCameraPoses(
  cameras: readonly CameraState[],
  perCameraPoses: readonly PerCameraPose[],
): PerCameraPose[] {
  const camIndexByKey = new Map<string, number>();
  const persistedOfflineKeys = new Set<string>();
  cameras.forEach((c, i) => {
    camIndexByKey.set(c.stable_key, i);
    if (c.persisted_offline) {
      persistedOfflineKeys.add(c.stable_key);
    }
  });
  return perCameraPoses
    .filter((pcp) => !persistedOfflineKeys.has(pcp.stable_key))
    .sort((a, b) => {
      const aIdx = camIndexByKey.get(a.stable_key) ?? Number.MAX_SAFE_INTEGER;
      const bIdx = camIndexByKey.get(b.stable_key) ?? Number.MAX_SAFE_INTEGER;
      if (aIdx !== bIdx) return aIdx - bIdx;
      return a.name.localeCompare(b.name);
    });
}

/**
 * Returns enabled boot-offline cameras that have real saved configuration (valid extrinsics
 * or saved calibrations). Unconfigured bench leftovers are silently ignored in Field/Match views.
 */
export function getConfiguredOfflineCameras(
  cameras: readonly CameraState[],
): CameraState[] {
  return cameras.filter(
    (c) => Boolean(c.persisted_offline) && c.enabled && isCameraConfigured(c),
  );
}

export function formatConfiguredOfflineNotice(
  offlineCameras: readonly CameraState[],
): string | null {
  if (offlineCameras.length === 0) return null;
  const names = offlineCameras.map((c) => c.name).join(', ');
  if (offlineCameras.length === 1) {
    return `Configured camera offline at boot: ${names}`;
  }
  return `${offlineCameras.length} configured cameras offline at boot: ${names}`;
}

interface FieldOverlayAlert {
  id: 'disagreement' | 'unknown_tags';
  kind: 'disagreement' | 'unknown_tags';
  title: string;
  detail: string;
}

export function FieldFusionView({
  matchView = false,
  disabled,
  snapshot,
  store,
  selectedCameraKey,
  selectedTagId,
  onSelectCamera,
  onOpenSetup,
}: FieldFusionViewProps) {
  const headingId = useId();
  const perCamTableId = useId();
  const slamCostmapId = useId();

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
  const [showSlamCostmap, setShowSlamCostmap] = useState(true);
  const [viewMode, setViewMode] = useState<'2d' | '3d'>('2d');
  const [slamResetBusy, setSlamResetBusy] = useState(false);
  const [graphicLoadTick, setGraphicLoadTick] = useState(0);
  const [alertsCollapsed, setAlertsCollapsed] = useState(false);

  const effectiveDisabled = disabled ?? Boolean(snapshot.match_lock);
  const slamEnabled = !matchView && hasActiveSlamPipeline(snapshot);
  const activeViewMode: '2d' | '3d' = slamEnabled ? viewMode : '2d';
  const graphicAvailable = hasBundledFieldGraphic(snapshot.field);

  // Auto-reset back to 2D Field view if depth pipeline is turned off.
  useEffect(() => {
    if (!slamEnabled && viewMode !== '2d') {
      setViewMode('2d');
    }
  }, [slamEnabled, viewMode]);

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
    showSlamCostmap: slamEnabled && showSlamCostmap,
  });
  optsRef.current = {
    selectedCameraKey,
    selectedTagId,
    showFieldGraphic,
    showSightlines,
    showCovariance,
    showCameraPoses,
    showSlamCostmap: slamEnabled && showSlamCostmap,
  };

  // Single-in-flight version-checked SLAM grid/cloud polling (~4 Hz) strictly while
  // Field & Fusion is mounted and at least one camera runs an enabled ml_depth stage.
  const lastFetchedGridVersionRef = useRef<number>(-1);
  const lastFetchedCloudVersionRef = useRef<number>(-1);
  useEffect(() => {
    if (!slamEnabled) {
      lastFetchedGridVersionRef.current = -1;
      lastFetchedCloudVersionRef.current = -1;
      return;
    }

    let cancelled = false;
    const poll = () => {
      if (cancelled) return;
      const summaryVersion = snapRef.current.slam?.version;
      if (activeViewMode === '3d') {
        const curCloud = store.getSlamCloud();
        const cloudVersionStale =
          !curCloud ||
          summaryVersion === undefined ||
          summaryVersion !== lastFetchedCloudVersionRef.current;
        if (cloudVersionStale) {
          void store.fetchSlamCloud().then((cloud) => {
            if (!cancelled && cloud) {
              lastFetchedCloudVersionRef.current = cloud.version;
            }
          });
        }
        const curGrid = store.getSlamGrid();
        const trailVersionStale =
          !curGrid ||
          (summaryVersion !== undefined &&
            summaryVersion !== lastFetchedGridVersionRef.current);
        if (trailVersionStale) {
          void store.fetchSlamGrid().then((grid) => {
            if (!cancelled && grid) {
              lastFetchedGridVersionRef.current = grid.version;
            }
          });
        }
      } else if (showSlamCostmap) {
        const curGrid = store.getSlamGrid();
        const gridVersionStale =
          !curGrid ||
          summaryVersion === undefined ||
          summaryVersion !== lastFetchedGridVersionRef.current;
        if (gridVersionStale) {
          void store.fetchSlamGrid().then((grid) => {
            if (!cancelled && grid) {
              lastFetchedGridVersionRef.current = grid.version;
            }
          });
        }
      }
    };

    poll();
    const timer = globalThis.setInterval(poll, SLAM_POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      globalThis.clearInterval(timer);
    };
  }, [slamEnabled, activeViewMode, showSlamCostmap, store]);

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
    if (activeViewMode !== '2d') return;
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
    let lastShowSlamCostmap = false;
    let lastSlamBufferSeq = -1;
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
      const slamSeq = opts.showSlamCostmap ? store.getSlamBufferSeq() : -1;
      const slamGrid = opts.showSlamCostmap ? store.getSlamGrid() : null;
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
        opts.showSlamCostmap !== lastShowSlamCostmap ||
        slamSeq !== lastSlamBufferSeq ||
        staleAgeBucket !== lastStaleAgeBucket;

      if (!dirty) return;

      if (!resized) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      renderFieldCanvas(ctx, snap.field, fusion, snap.cameras, nowMs, {
        ...opts,
        slamGrid,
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
      lastShowSlamCostmap = opts.showSlamCostmap;
      lastSlamBufferSeq = slamSeq;
      lastStaleAgeBucket = staleAgeBucket;
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      disconnectResize();
    };
  }, [store, activeViewMode]);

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

  const isTalos = isTalosTransport(snapshot);
  const fusedAgeMs = store.computedFusionAgeMs();
  const fusedStale = fusion.valid && staleFusionAge(fusedAgeMs);
  const poseStatus = fusionStatus(fusion, fusedStale, clock, isTalos);

  const camIndexByKey = new Map<string, number>();
  const camByKey = new Map<string, CameraState>();
  snapshot.cameras.forEach((c, i) => {
    camIndexByKey.set(c.stable_key, i);
    camByKey.set(c.stable_key, c);
  });
  const quarantinedKeySet = new Set(fusion.quarantined_camera_keys ?? []);

  const liveFieldAlerts: FieldOverlayAlert[] = [];
  if (fusion.disagreement_alert) {
    liveFieldAlerts.push({
      id: 'disagreement',
      kind: 'disagreement',
      title: `CAMERAS DISAGREE ON ROBOT POSE — Spread ${fusion.max_disagreement_m.toFixed(2)} m / ${fusion.max_disagreement_deg.toFixed(1)} deg (Threshold ${fusion.disagreement_threshold_m.toFixed(2)} m / ${fusion.disagreement_threshold_deg.toFixed(1)} deg)`,
      detail:
        'At least two active cameras disagree on robot field position. Inspect camera extrinsics (especially Pitch/Yaw sign), verify USB ports were not swapped, and check camera mount rigidity.',
    });
  }
  if (allUnknownTags.length > 0) {
    liveFieldAlerts.push({
      id: 'unknown_tags',
      kind: 'unknown_tags',
      title: `WRONG FIELD LAYOUT DETECTED — Unknown Tag IDs Seen: ${allUnknownTags.map((id) => `#${id}`).join(', ')}`,
      detail: `These AprilTags are not defined in “${snapshot.field.name}”. Select the matching official FRC field layout or upload your custom WPILib field JSON in Setup & Testing.`,
    });
  }
  const visibleFieldAlerts = useStabilizedAlerts(
    liveFieldAlerts,
    snapshot.field.name,
  );
  const contributingSlots = buildContributingCameraSlots(
    snapshot.cameras,
    fusion,
  );
  const configuredOfflineCameras = getConfiguredOfflineCameras(snapshot.cameras);
  const configuredOfflineNotice = formatConfiguredOfflineNotice(
    configuredOfflineCameras,
  );
  const contributingCount = fusion.contributing_cameras.length;
  const totalCameraSlots = Math.max(contributingSlots.length, contributingCount);
  const orderedPerCameraPoses = filterOrderedPerCameraPoses(
    snapshot.cameras,
    fusion.per_camera_poses,
  );

  const slamScaleBadge = slamEnabled ? formatSlamScaleBadge(snapshot.slam) : null;

  async function handleResetSlamMap() {
    if (effectiveDisabled || slamResetBusy) return;
    setSlamResetBusy(true);
    try {
      await store.resetSlamMap();
      lastFetchedGridVersionRef.current = -1;
      lastFetchedCloudVersionRef.current = -1;
    } finally {
      setSlamResetBusy(false);
    }
  }

  async function handleUpdateSlamConfig(patch: SlamMapConfigPatch): Promise<boolean> {
    if (effectiveDisabled) return false;
    const updated = await store.updateSlamConfig(patch);
    if (updated) {
      lastFetchedGridVersionRef.current = -1;
      lastFetchedCloudVersionRef.current = -1;
      return true;
    }
    return false;
  }

  return (
    <section className="stack-md" aria-labelledby={headingId}>
      {/* Asymmetric 2-Column Field & Fusion Cockpit */}
      <div className={matchView ? 'match-layout' : 'field-cockpit'}>
        {/* Left Primary Column: Proportional 2D Field Map */}
        <div className="panel panel-tight field-cockpit-map">
          <div className="field-cockpit-map-header">
            <h2 id={headingId} className="panel-heading">
              {matchView ? 'Match View' : 'Field & Fusion'}
            </h2>
            <p className="field-hint field-cockpit-map-meta">
              <span>
                <strong>{snapshot.field.name}</strong> ({snapshot.field.length_m.toFixed(2)} m &times;{' '}
                {snapshot.field.width_m.toFixed(2)} m, {snapshot.field.tags.length} tags)
              </span>
              {!matchView && (fieldVersion || fieldShortHash) && (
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
              )}
            </p>
          </div>

          {slamEnabled && slamScaleBadge && (
            <div className="slam-field-toolbar" aria-label="SLAM visualization controls">
              <div className="seg-group" role="group" aria-label="Field view mode">
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={activeViewMode === '2d'}
                  onClick={() => setViewMode('2d')}
                >
                  2D Field
                </button>
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={activeViewMode === '3d'}
                  onClick={() => setViewMode('3d')}
                >
                  3D SLAM
                </button>
              </div>

              <label
                className="check-label slam-costmap-toggle"
                htmlFor={slamCostmapId}
              >
                <input
                  id={slamCostmapId}
                  type="checkbox"
                  checked={showSlamCostmap}
                  disabled={activeViewMode !== '2d'}
                  onChange={(e) => setShowSlamCostmap(e.target.checked)}
                />
                <span>SLAM Costmap</span>
              </label>

              <button
                type="button"
                className="btn btn-compact"
                disabled={effectiveDisabled || slamResetBusy}
                onClick={() => void handleResetSlamMap()}
              >
                <IconTrash size={13} />
                <span>Clear Map</span>
              </button>

              <StatusBadge
                className="slam-scale-badge"
                severity={slamScaleBadge.severity}
                label={slamScaleBadge.label}
              />
            </div>
          )}

          <div className="field-canvas-stage">
            {activeViewMode === '3d' ? (
              <SlamViewport3D
                snapshot={snapshot}
                store={store}
                theme={isDark ? 'dark' : 'light'}
              />
            ) : (
              <canvas
                ref={canvasRef}
                className="field-canvas"
                role="img"
                aria-label={`Top-down FRC field map showing fused robot pose and per-camera poses on ${snapshot.field.name}`}
              />
            )}
            {/* Non-flow alert overlay keeps field map, KPIs, overlays, and pose table vertically pinned */}
            {visibleFieldAlerts.length > 0 && (
              <div
                className="viewport-alert-overlay"
                data-collapsed={alertsCollapsed}
              >
                {alertsCollapsed ? (
                  <button
                    type="button"
                    className="viewport-alert-pill viewport-alert-pill-fault"
                    aria-expanded={false}
                    onClick={() => setAlertsCollapsed(false)}
                  >
                    <IconXOctagon size={14} />
                    <span>
                      {visibleFieldAlerts.length}{' '}
                      {visibleFieldAlerts.length === 1 ? 'Alert' : 'Alerts'}
                    </span>
                  </button>
                ) : (
                  <div className="viewport-alert-sheet">
                    <div className="alert-stack" role="alert" aria-live="polite">
                      {visibleFieldAlerts.map((alert) => (
                        <div key={alert.id} className="alert-banner alert-banner-fault">
                          <span className="alert-icon">
                            {alert.kind === 'disagreement' ? (
                              <IconXOctagon size={20} />
                            ) : (
                              <IconAlertTriangle size={20} />
                            )}
                          </span>
                          <div className="alert-body">
                            <span className="alert-title">{alert.title}</span>
                            <p className="alert-detail">{alert.detail}</p>
                          </div>
                          {alert.kind === 'unknown_tags' && !matchView && (
                            <button
                              type="button"
                              className="btn btn-compact"
                              onClick={onOpenSetup}
                            >
                              <IconSettings size={14} />
                              <span>{isTalos ? 'Configure Field / talOS' : 'Configure Field / NT4'}</span>
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                    <button
                      type="button"
                      className="btn btn-compact viewport-alert-collapse-btn"
                      aria-expanded={true}
                      aria-label="Hide field alert banners"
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

          <div className="row-between field-map-footer">
            <div className="row-wrap">
              {fusion.valid ? (
                <StatusBadge
                  className="field-pose-age-badge"
                  severity={fusedStale ? 'fault' : 'ok'}
                  label={
                    fusedStale
                      ? `Pose Stale (${formatFrameAge(fusedAgeMs, true, 1)})`
                      : `Pose Age ${formatFrameAge(fusedAgeMs, true, 1)}`
                  }
                />
              ) : (
                <StatusBadge
                  className="field-pose-age-badge"
                  severity="neutral"
                  label="Pose Age —"
                />
              )}
            </div>
            <StatusBadge
              className="field-clock-badge"
              severity={clockNeedsAttention(clock, isTalos) ? 'warn' : 'ok'}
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
            <div className="row-between field-fused-header">
              <h3 className="panel-heading">Fused pose</h3>
              <StatusBadge className="field-pose-status-badge" {...poseStatus} />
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

            {(() => {
              const normFusion = normalizeFusionState(fusion);
              const fusionHz = normFusion.fusion_hz ?? 0;
              const fusionComputeUs = normFusion.fusion_compute_us ?? 0;
              const captureToFusionMs = normFusion.capture_to_fusion_ms ?? 0;
              const showLatency = captureToFusionMs > 0 || (fusion.valid && fusionHz > 0);
              return (
                <div
                  className="field-fusion-perf-strip"
                  aria-label="Live fusion rate and latency"
                >
                  <div
                    className="field-fusion-perf-item"
                    title={
                      fusionComputeUs > 0
                        ? `Event-driven fusion publish rate · compute ${fusionComputeUs.toFixed(0)} µs`
                        : 'Event-driven multi-camera fusion publish rate'
                    }
                  >
                    <span className="field-fusion-perf-label">Fusion Rate</span>
                    <span className="field-fusion-perf-val mono">
                      {fusionHz > 0 ? `${fusionHz.toFixed(1)} Hz` : '—'}
                    </span>
                  </div>
                  <div
                    className="field-fusion-perf-item"
                    title="Host latency from camera exposure midpoint to fused robot pose output"
                  >
                    <span className="field-fusion-perf-label">Capture → Fusion</span>
                    <span className="field-fusion-perf-val mono">
                      {showLatency ? `${captureToFusionMs.toFixed(1)} ms` : '—'}
                    </span>
                  </div>
                </div>
              );
            })()}

            <div className="field-contributing-section">
              <div className="row-between field-contributing-header">
                <span className="section-subheading">Contributing cameras</span>
                <StatusBadge
                  className="field-contributing-summary"
                  severity={contributingCount > 0 ? 'ok' : 'fault'}
                  label={
                    contributingCount > 0
                      ? `${contributingCount} / ${totalCameraSlots} active`
                      : 'None contributing'
                  }
                />
              </div>
              {contributingSlots.length > 0 && (
                <div className="field-contributing-grid">
                  {contributingSlots.map((slot) => (
                    <StatusBadge
                      key={slot.key}
                      className="field-contributing-chip"
                      severity={
                        slot.quarantined ? 'fault' : slot.active ? 'ok' : 'neutral'
                      }
                      label={
                        slot.quarantined ? `${slot.name} · Quarantined` : slot.name
                      }
                      title={
                        slot.quarantined
                          ? `${slot.name} is auto-quarantined from pose fusion`
                          : slot.active
                            ? `${slot.name} is contributing to fused pose`
                            : `${slot.name} is currently not contributing to fused pose`
                      }
                    />
                  ))}
                </div>
              )}
              {configuredOfflineNotice && (
                <div className="field-offline-notice" role="status">
                  <IconAlertTriangle size={14} />
                  <span>{configuredOfflineNotice}</span>
                </div>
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
                <span>{isTalos ? 'Configure Field / talOS' : 'Configure Field / NT4'}</span>
              </button>
            </div>
          )}
          {slamEnabled && (
            <SlamMapSettingsCard
              slam={snapshot.slam}
              disabled={effectiveDisabled}
              onResetMap={handleResetSlamMap}
              onUpdateConfig={handleUpdateSlamConfig}
              getLastError={() => store.getUiState().lastError}
            />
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
              className="table-wrapper pose-table-wrapper"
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
                  {orderedPerCameraPoses.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="text-muted">
                        No camera pose estimates available yet.
                      </td>
                    </tr>
                  ) : (
                    orderedPerCameraPoses.map((pcp, idx) => {
                      const camIdx = camIndexByKey.get(pcp.stable_key) ?? idx;
                      const idStyle = getCameraVisualIdentity(camIdx);
                      const color = isDark ? idStyle.colorDark : idStyle.colorLight;
                      const trust = getPoseTrustDisplay(pcp.pose_trust);
                      const age = store.computedCameraPoseAgeMs(pcp.stable_key, pcp.frame_age_ms);
                      const isQuarantined = Boolean(
                        camByKey.get(pcp.stable_key)?.quarantined ||
                          quarantinedKeySet.has(pcp.stable_key) ||
                          pcp.exclude_reason?.toLowerCase() === 'quarantined',
                      );
                      const rowClass = isQuarantined
                        ? 'row-fault'
                        : !pcp.included_in_fusion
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
                            {formatFrameAge(age, true, 1)}
                          </td>
                          <td data-label="Fusion" className="col-fusion">
                            {isQuarantined ? (
                              <StatusBadge severity="fault" label="Quarantined" />
                            ) : pcp.included_in_fusion ? (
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
