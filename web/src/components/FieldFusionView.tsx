import {useEffect, useId, useRef, useState, type FormEvent} from 'react';
import {renderFieldCanvas} from '../render/fieldCanvas';
import type {VisionStore} from '../store/visionStore';
import {
  DEFAULT_NT4_PORT,
  getCameraVisualIdentity,
  LAYOUT_SHORT_HASH_CHARS,
  RAD_TO_DEG,
  STALE_FRAME_THRESHOLD_MS,
  type AppSnapshot,
  type FieldLayoutRequest,
  type FusionConfigPatch,
  type Nt4ConfigPatch,
} from '../types';
import {
  getPoseTrustDisplay,
  StatusBadge,
  UnsavedChangesBanner,
} from './CameraFaultBanners';
import {
  CameraMarkerSwatch,
  IconAlertTriangle,
  IconUpload,
  IconWifi,
  IconWifiOff,
  IconXOctagon,
} from './Icons';

interface FieldFusionViewProps {
  snapshot: AppSnapshot;
  store: VisionStore;
  disabled: boolean;
  saving: boolean;
  selectedCameraKey: string | null;
  selectedTagId: number | null;
  onSelectCamera: (stableKey: string) => void;
  onSaveConfig: () => Promise<void>;
  onUpdateNt4: (patch: Nt4ConfigPatch) => Promise<void>;
  onUpdateFusion: (patch: FusionConfigPatch) => Promise<void>;
  onSetFieldLayout: (req: FieldLayoutRequest) => Promise<void>;
}

// Field map canvas minimum & fallback dimensions.
const MIN_FIELD_CANVAS_WIDTH_PX = 540;
const MIN_FIELD_CANVAS_HEIGHT_PX = 280;
const FALLBACK_FIELD_CANVAS_WIDTH_PX = 900;
const FALLBACK_FIELD_CANVAS_HEIGHT_PX = 480;

// FRC team IPv4 octet split (10.TE.AM.2) and config team number upper bound.
const FRC_TEAM_IP_OCTET_DIVISOR = 100;
const MAX_CONFIG_FRC_TEAM_NUMBER = 99999;
const CM_PER_M = 100;

// Multi-camera pose disagreement input limits (matches server/vision_server.cc bounds).
const MIN_DISAGREEMENT_M = 0.02;
const MAX_DISAGREEMENT_M = 5.0;
const DISAGREEMENT_STEP_M = 0.02;
const MIN_DISAGREEMENT_DEG = 0.5;
const MAX_DISAGREEMENT_DEG = 90;
const DISAGREEMENT_STEP_DEG = 0.5;

function detectDocumentDarkTheme(): boolean {
  if (typeof document === 'undefined') return false;
  const attr = document.documentElement.dataset.theme;
  if (attr === 'dark') return true;
  if (attr === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

function previewTeamIp(teamStr: string, hostStr: string, portStr: string): string {
  const port = Number(portStr) || DEFAULT_NT4_PORT;
  if (hostStr.trim()) return `${hostStr.trim()}:${port}`;
  const team = Number(teamStr);
  if (Number.isFinite(team) && team > 0) {
    const hi = Math.floor(team / FRC_TEAM_IP_OCTET_DIVISOR);
    const lo = team % FRC_TEAM_IP_OCTET_DIVISOR;
    return `10.${hi}.${lo}.2:${port}`;
  }
  return `127.0.0.1:${port}`;
}

export function FieldFusionView({
  snapshot,
  store,
  disabled,
  saving,
  selectedCameraKey,
  selectedTagId,
  onSelectCamera,
  onSaveConfig,
  onUpdateNt4,
  onUpdateFusion,
  onSetFieldLayout,
}: FieldFusionViewProps) {
  const headingId = useId();
  const perCamTableId = useId();
  const layoutSelectId = useId();
  const layoutUploadId = useId();
  const ntEnabledId = useId();
  const ntDetJsonId = useId();
  const ntTeamId = useId();
  const ntHostId = useId();
  const ntPortId = useId();
  const ntPrefixId = useId();
  const threshMId = useId();
  const threshDegId = useId();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showSightlines, setShowSightlines] = useState(true);
  const [showCovariance, setShowCovariance] = useState(true);
  const [showCameraPoses, setShowCameraPoses] = useState(true);

  const [ntEnabled, setNtEnabled] = useState(snapshot.nt4.enabled);
  const [ntPublishDetJson, setNtPublishDetJson] = useState(
    Boolean(snapshot.nt4.publish_detections_json),
  );
  const [ntTeam, setNtTeam] = useState(String(snapshot.nt4.team_number));
  const [ntHost, setNtHost] = useState(snapshot.nt4.server_host);
  const [ntPort, setNtPort] = useState(String(snapshot.nt4.server_port));
  const [ntPrefix, setNtPrefix] = useState(snapshot.nt4.table_prefix);
  const [ntBusy, setNtBusy] = useState(false);

  const [threshM, setThreshM] = useState(
    snapshot.fusion.disagreement_threshold_m.toFixed(2),
  );
  const [threshDeg, setThreshDeg] = useState(
    snapshot.fusion.disagreement_threshold_deg.toFixed(1),
  );
  const [fusionBusy, setFusionBusy] = useState(false);
  const [layoutError, setLayoutError] = useState<string | null>(null);

  useEffect(() => {
    setNtEnabled(snapshot.nt4.enabled);
    setNtPublishDetJson(Boolean(snapshot.nt4.publish_detections_json));
    setNtTeam(String(snapshot.nt4.team_number));
    setNtHost(snapshot.nt4.server_host);
    setNtPort(String(snapshot.nt4.server_port));
    setNtPrefix(snapshot.nt4.table_prefix);
  }, [
    snapshot.nt4.enabled,
    snapshot.nt4.publish_detections_json,
    snapshot.nt4.team_number,
    snapshot.nt4.server_host,
    snapshot.nt4.server_port,
    snapshot.nt4.table_prefix,
  ]);

  useEffect(() => {
    setThreshM(snapshot.fusion.disagreement_threshold_m.toFixed(2));
    setThreshDeg(snapshot.fusion.disagreement_threshold_deg.toFixed(1));
  }, [
    snapshot.fusion.disagreement_threshold_m,
    snapshot.fusion.disagreement_threshold_deg,
  ]);

  // Refs for rAF Field Canvas loop
  const snapRef = useRef(snapshot);
  snapRef.current = snapshot;
  const optsRef = useRef({
    selectedCameraKey,
    selectedTagId,
    showSightlines,
    showCovariance,
    showCameraPoses,
  });
  optsRef.current = {
    selectedCameraKey,
    selectedTagId,
    showSightlines,
    showCovariance,
    showCameraPoses,
  };

  useEffect(() => {
    let rafId = 0;
    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(
        MIN_FIELD_CANVAS_WIDTH_PX,
        Math.round(rect.width || FALLBACK_FIELD_CANVAS_WIDTH_PX),
      );
      const targetH = Math.max(
        MIN_FIELD_CANVAS_HEIGHT_PX,
        Math.round(rect.height || FALLBACK_FIELD_CANVAS_HEIGHT_PX),
      );
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d', {alpha: false});
      if (!ctx) return;

      const snap = snapRef.current;
      const fusion = store.getLatestFusion() ?? snap.fusion;
      const truth = store.getLatestTruth() ?? null;
      const fusedAgeMs = store.computedFusionAgeMs(nowMs);
      const dark = detectDocumentDarkTheme();

      renderFieldCanvas(ctx, snap.field, fusion, snap.cameras, nowMs, {
        ...optsRef.current,
        theme: dark ? 'dark' : 'light',
        truth,
        fusedAgeMs,
      });
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [store]);

  async function handleNt4Submit(e: FormEvent) {
    e.preventDefault();
    if (disabled || ntBusy) return;
    setNtBusy(true);
    try {
      await onUpdateNt4({
        enabled: ntEnabled,
        publish_detections_json: ntPublishDetJson,
        team_number: Number(ntTeam) || 0,
        server_host: ntHost.trim(),
        server_port: Number(ntPort) || DEFAULT_NT4_PORT,
        table_prefix: ntPrefix.trim() || '/vision',
      });
    } finally {
      setNtBusy(false);
    }
  }

  async function handleFusionThresholdSubmit(e: FormEvent) {
    e.preventDefault();
    if (disabled || fusionBusy) return;
    const m = Number(threshM);
    const deg = Number(threshDeg);
    if (!Number.isFinite(m) || !Number.isFinite(deg)) return;
    setFusionBusy(true);
    try {
      await onUpdateFusion({
        disagreement_threshold_m: m,
        disagreement_threshold_deg: deg,
      });
    } finally {
      setFusionBusy(false);
    }
  }

  async function handleUploadLayout(file: File | null) {
    if (!file) return;
    setLayoutError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      await onSetFieldLayout({json: parsed, name: file.name});
    } catch (err) {
      setLayoutError(
        `Could not load field JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  const fusion = snapshot.fusion;
  const clock = snapshot.clock_sync;
  const nt4 = snapshot.nt4;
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

  const normFieldName = snapshot.field.name.trim().toLowerCase();
  const currentLayoutPreset =
    normFieldName === 'demo arena (4-tag practice wall)'
      ? 'demo-arena'
      : normFieldName === '2026 frc rebuilt welded'
        ? '2026-rebuilt-welded'
        : 'custom';
  const fusedAgeMs = store.computedFusionAgeMs();
  const fusedStale = fusion.valid && fusedAgeMs > STALE_FRAME_THRESHOLD_MS;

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
              These AprilTags are not defined in &ldquo;{snapshot.field.name}&rdquo;. Select the matching official FRC field layout below or upload your custom WPILib field JSON.
            </p>
          </div>
        </div>
      )}

      <div className="field-layout">
        {/* Left Dominant Column: Field Canvas + Fused Pose Readout + Per-Camera Pose Table */}
        <div className="stack-md">
          <div className="panel panel-tight">
            <div className="panel-header">
              <div>
                <h2 id={headingId} className="panel-heading">
                  Multi-Camera Field Map &amp; Pose Fusion
                </h2>
                <p className="field-hint">
                  <strong>WPILib Blue Origin:</strong> +X downfield, +Y left, +Z up · Active Field:{' '}
                  <strong>{snapshot.field.name}</strong> ({snapshot.field.length_m.toFixed(2)} m x{' '}
                  {snapshot.field.width_m.toFixed(2)} m, {snapshot.field.tags.length} tags)
                  {(fieldVersion || fieldShortHash) && (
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

              <div className="row-wrap">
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
            </div>

            <div className="field-canvas-stage">
              <canvas
                ref={canvasRef}
                className="field-canvas"
                role="img"
                aria-label={`Top-down FRC field map showing fused robot pose and per-camera poses on ${snapshot.field.name}`}
              />
            </div>

            {/* Fused Pose KPI Strip */}
            <div className="telemetry-bar" aria-label="Fused multi-camera robot pose">
              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused X</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? fusion.pose_2d.x_m.toFixed(2) : '—'}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span className="metric-sub">
                  ±{(fusion.x_std_m * CM_PER_M).toFixed(1)} cm
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused Y</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? fusion.pose_2d.y_m.toFixed(2) : '—'}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span className="metric-sub">
                  ±{(fusion.y_std_m * CM_PER_M).toFixed(1)} cm
                </span>
              </div>

              <div className="telemetry-kpi">
                <span className="kpi-focal-label">Fused Yaw</span>
                <span className="telemetry-kpi-val">
                  {fusion.valid ? (fusion.pose_2d.yaw_rad * RAD_TO_DEG).toFixed(1) : '—'}
                  <span className="kpi-focal-unit">deg</span>
                </span>
                <span className="metric-sub">
                  ±{(fusion.yaw_std_rad * RAD_TO_DEG).toFixed(1)} deg
                </span>
              </div>

              <div
                className={`telemetry-kpi ${
                  fusion.disagreement_alert ? 'telemetry-kpi-fault' : ''
                }`}
              >
                <span className="kpi-focal-label">Camera Disagreement</span>
                <span className="telemetry-kpi-val">
                  {fusion.max_disagreement_m.toFixed(2)}
                  <span className="kpi-focal-unit">m</span>
                </span>
                <span className="metric-sub">
                  {fusion.max_disagreement_deg.toFixed(1)} deg (limit {fusion.disagreement_threshold_m.toFixed(2)} m)
                </span>
              </div>
            </div>

            <div className="row-between">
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
              <div className="row-wrap">
                {fusion.valid && (
                  <StatusBadge
                    severity={fusedStale ? 'fault' : 'ok'}
                    label={
                      fusedStale
                        ? `Pose Stale (${Math.round(fusedAgeMs)} ms)`
                        : `Pose Age ${Math.round(fusedAgeMs)} ms`
                    }
                  />
                )}
                <StatusBadge
                  severity={clock.shared_clock && !clock.warning ? 'ok' : 'warn'}
                  label={`Clock Sync: ${clock.clock_domain} · Spread ${clock.spread_ms.toFixed(1)} ms`}
                />
              </div>
            </div>
          </div>

          {/* Per-Camera Pose Table (Color + Distinct Shape + Label) */}
          <div className="panel panel-tight">
            <h3 id={perCamTableId} className="panel-heading">
              Per-Camera Pose Estimates
            </h3>
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={perCamTableId}
              className="table-wrapper"
            >
              <table className="data-table data-table-responsive">
                <caption className="visually-hidden">
                  Individual camera robot pose estimates and fusion contribution status
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Camera (Marker)</th>
                    <th scope="col">X (m)</th>
                    <th scope="col">Y (m)</th>
                    <th scope="col">Yaw (deg)</th>
                    <th scope="col">Tags / Trust</th>
                    <th scope="col">Age (ms)</th>
                    <th scope="col">Fusion</th>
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
                      const age = store.computedFrameAgeMs(pcp.stable_key);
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
                              className="btn btn-compact"
                              onClick={(ev) => {
                                ev.stopPropagation();
                                onSelectCamera(pcp.stable_key);
                              }}
                            >
                              <CameraMarkerSwatch index={camIdx} color={color} />
                              <span>{pcp.name}</span>
                              <span className="text-muted" style={{fontSize: '0.72rem'}}>
                                ({idStyle.shapeLabel})
                              </span>
                            </button>
                          </th>
                          <td data-label="X (m)" className="mono">
                            {pcp.valid ? `${pcp.pose_2d.x_m.toFixed(2)} m` : '—'}
                          </td>
                          <td data-label="Y (m)" className="mono">
                            {pcp.valid ? `${pcp.pose_2d.y_m.toFixed(2)} m` : '—'}
                          </td>
                          <td data-label="Yaw (deg)" className="mono">
                            {pcp.valid
                              ? `${(pcp.pose_2d.yaw_rad * RAD_TO_DEG).toFixed(1)}°`
                              : '—'}
                          </td>
                          <td data-label="Tags / Trust">
                            <span className="row-wrap" style={{gap: '4px'}}>
                              <span className="mono">{pcp.tag_count}</span>
                              <StatusBadge severity={trust.severity} label={trust.label} />
                            </span>
                          </td>
                          <td data-label="Age" className="mono">
                            {Math.round(age)} ms
                          </td>
                          <td data-label="Fusion">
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
        </div>

        {/* Right Sidebar: Field Layout Selector, Fusion Thresholds, and NT4 Settings */}
        <aside className="stack-md" aria-label="Field layout and NetworkTables configuration">
          <UnsavedChangesBanner
            unsaved={snapshot.unsaved_changes}
            disabled={disabled}
            saving={saving}
            onSave={onSaveConfig}
            context="Save Field Layout, Disagreement Limits, and NT4 team settings to Mac mini disk."
          />

          {/* Field Layout Selector */}
          <section className="panel panel-tight">
            <div className="panel-header">
              <h3 className="panel-heading">Field Layout</h3>
              {(fieldVersion || fieldShortHash) && (
                <span
                  className="badge badge-neutral mono"
                  title={
                    fieldFullSha
                      ? `Full SHA-256: ${fieldFullSha}`
                      : undefined
                  }
                >
                  {fieldVersion ? `v${fieldVersion}` : 'layout'}
                  {fieldShortHash ? ` · ${fieldShortHash}` : ''}
                </span>
              )}
            </div>
            {(fieldVersion || fieldFullSha) && (
              <div className="row-between field-hint mono">
                <span>Version: {fieldVersion ? `v${fieldVersion}` : '—'}</span>
                <span
                  title={
                    fieldFullSha
                      ? `Full SHA-256: ${fieldFullSha}`
                      : undefined
                  }
                >
                  Hash: {fieldShortHash || '—'}
                </span>
              </div>
            )}
            <div className="field-group">
              <label htmlFor={layoutSelectId} className="field-label">
                Active AprilTag Field Map
              </label>
              <span className="field-hint">
                Must match the official game year layout or practice arena so tag IDs resolve to true field coordinates.
              </span>
              <select
                id={layoutSelectId}
                className="field-select"
                disabled={disabled}
                value={currentLayoutPreset}
                onChange={(e) => {
                  const val = e.target.value;
                  if (val === '2026-rebuilt-welded' || val === 'demo-arena') {
                    setLayoutError(null);
                    void onSetFieldLayout({preset: val});
                  }
                }}
              >
                <option value="2026-rebuilt-welded">2026 Rebuilt Welded (Official 32 tags)</option>
                <option value="demo-arena">Demo Arena (4-Tag Practice Wall)</option>
                {currentLayoutPreset === 'custom' && (
                  <option value="custom">Custom: {snapshot.field.name}</option>
                )}
              </select>
            </div>

            <div className="field-group">
              <label htmlFor={layoutUploadId} className="field-label">
                <span className="row-wrap" style={{gap: '6px'}}>
                  <IconUpload size={14} />
                  <span>Upload Custom WPILib Field JSON</span>
                </span>
              </label>
              <input
                id={layoutUploadId}
                type="file"
                accept=".json,application/json"
                className="field-input"
                disabled={disabled}
                onChange={(e) => void handleUploadLayout(e.target.files?.[0] ?? null)}
              />
            </div>

            {layoutError && (
              <div className="alert-banner alert-banner-fault" role="alert">
                <p className="alert-detail">{layoutError}</p>
              </div>
            )}
          </section>

          {/* Disagreement Thresholds */}
          <section className="panel panel-tight">
            <h3 className="panel-heading">Fusion Disagreement Alert Limits</h3>
            <form onSubmit={(e) => void handleFusionThresholdSubmit(e)} className="stack-sm">
              <p className="field-hint">
                Alerts pit crew when two cameras report robot poses farther apart than these limits.
              </p>
              <div className="grid-2">
                <div className="field-group">
                  <label htmlFor={threshMId} className="field-label">
                    Position (m)
                  </label>
                  <input
                    id={threshMId}
                    type="number"
                    step={DISAGREEMENT_STEP_M}
                    min={MIN_DISAGREEMENT_M}
                    max={MAX_DISAGREEMENT_M}
                    className="field-input field-input-mono"
                    value={threshM}
                    disabled={disabled || fusionBusy}
                    onChange={(e) => setThreshM(e.target.value)}
                  />
                </div>
                <div className="field-group">
                  <label htmlFor={threshDegId} className="field-label">
                    Heading (deg)
                  </label>
                  <input
                    id={threshDegId}
                    type="number"
                    step={DISAGREEMENT_STEP_DEG}
                    min={MIN_DISAGREEMENT_DEG}
                    max={MAX_DISAGREEMENT_DEG}
                    className="field-input field-input-mono"
                    value={threshDeg}
                    disabled={disabled || fusionBusy}
                    onChange={(e) => setThreshDeg(e.target.value)}
                  />
                </div>
              </div>
              <button
                type="submit"
                className="btn"
                disabled={disabled || fusionBusy}
              >
                {fusionBusy ? 'Updating…' : 'Update Disagreement Thresholds'}
              </button>
            </form>
          </section>

          {/* NetworkTables 4.1 Settings */}
          <section className="panel panel-tight">
            <div className="panel-header">
              <h3 className="panel-heading row-wrap">
                {nt4.connected ? <IconWifi size={16} /> : <IconWifiOff size={16} />}
                <span>NetworkTables 4.1</span>
              </h3>
              <StatusBadge
                severity={
                  !nt4.enabled
                    ? 'neutral'
                    : nt4.connected && nt4.clock_synced === false
                      ? 'warn'
                      : nt4.connected && nt4.publishing_active
                        ? 'ok'
                        : nt4.connected
                          ? 'warn'
                          : 'fault'
                }
                label={
                  !nt4.enabled
                    ? 'Disabled'
                    : nt4.connected && nt4.clock_synced === false
                      ? 'Wait RTT Sync'
                      : nt4.connected && nt4.publishing_active
                        ? 'Publishing'
                        : nt4.connected
                          ? 'Not Publishing'
                          : 'Disconnected'
                }
              />
            </div>

            {nt4.enabled && nt4.connected && nt4.clock_synced === false && (
              <div className="alert-banner alert-banner-warn" role="alert">
                <span className="alert-icon">
                  <IconAlertTriangle size={16} />
                </span>
                <div className="alert-body">
                  <span className="alert-title">Waiting for NT4 RTT clock sync</span>
                  <p className="alert-detail">
                    Pose publishing is gated until Mac mini &lt;-&gt; roboRIO RTT clock sync stabilizes so unsynced timestamps cannot corrupt SwerveDrivePoseEstimator.
                  </p>
                </div>
              </div>
            )}

            {nt4.warning && (
              <div className="alert-banner alert-banner-warn" role="alert">
                <span className="alert-icon">
                  <IconAlertTriangle size={16} />
                </span>
                <p className="alert-detail">{nt4.warning}</p>
              </div>
            )}

            <form onSubmit={(e) => void handleNt4Submit(e)} className="stack-sm">
              <label className="check-label" htmlFor={ntEnabledId}>
                <input
                  id={ntEnabledId}
                  type="checkbox"
                  checked={ntEnabled}
                  disabled={disabled || ntBusy}
                  onChange={(e) => setNtEnabled(e.target.checked)}
                />
                <span>Publish poses to roboRIO via NT4</span>
              </label>

              <div className="field-group">
                <label className="check-label" htmlFor={ntDetJsonId}>
                  <input
                    id={ntDetJsonId}
                    type="checkbox"
                    checked={ntPublishDetJson}
                    disabled={disabled || ntBusy}
                    onChange={(e) => setNtPublishDetJson(e.target.checked)}
                  />
                  <span>Publish raw detections JSON (debug, ≤ 1 Hz)</span>
                </label>
                <span className="field-hint">
                  Keep OFF during matches to save FMS radio bandwidth; Pose3d/Pose2d structs always publish at full rate.
                </span>
              </div>

              <div className="grid-2">
                <div className="field-group">
                  <label htmlFor={ntTeamId} className="field-label">
                    FRC Team #
                  </label>
                  <input
                    id={ntTeamId}
                    type="number"
                    min={0}
                    max={MAX_CONFIG_FRC_TEAM_NUMBER}
                    className="field-input field-input-mono"
                    value={ntTeam}
                    disabled={disabled || ntBusy}
                    onChange={(e) => setNtTeam(e.target.value)}
                  />
                </div>

                <div className="field-group">
                  <label htmlFor={ntPortId} className="field-label">
                    NT4 Port
                  </label>
                  <input
                    id={ntPortId}
                    type="number"
                    className="field-input field-input-mono"
                    value={ntPort}
                    disabled={disabled || ntBusy}
                    onChange={(e) => setNtPort(e.target.value)}
                  />
                </div>
              </div>

              <div className="field-group">
                <label htmlFor={ntHostId} className="field-label">
                  Server Host Override (optional)
                </label>
                <span className="field-hint">
                  Leave blank to auto-resolve team IP (<code>10.TE.AM.2</code>). Preview:{' '}
                  <strong>{previewTeamIp(ntTeam, ntHost, ntPort)}</strong>
                </span>
                <input
                  id={ntHostId}
                  type="text"
                  className="field-input field-input-mono"
                  value={ntHost}
                  disabled={disabled || ntBusy}
                  spellCheck={false}
                  autoCapitalize="none"
                  autoCorrect="off"
                  onChange={(e) => setNtHost(e.target.value)}
                />
              </div>

              <div className="field-group">
                <label htmlFor={ntPrefixId} className="field-label">
                  Table Prefix
                </label>
                <input
                  id={ntPrefixId}
                  type="text"
                  className="field-input field-input-mono"
                  value={ntPrefix}
                  disabled={disabled || ntBusy}
                  spellCheck={false}
                  autoCapitalize="none"
                  autoCorrect="off"
                  onChange={(e) => setNtPrefix(e.target.value)}
                />
              </div>

              <div className="row-between field-hint mono">
                <span>Target: {nt4.resolved_address || '—'}</span>
                <span>Frames: {nt4.frames_published}</span>
                <span>Offset: {nt4.server_offset_us} us</span>
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={disabled || ntBusy}
              >
                {ntBusy ? 'Applying NT4…' : 'Apply NT4 Settings'}
              </button>
            </form>
          </section>
        </aside>
      </div>
    </section>
  );
}
