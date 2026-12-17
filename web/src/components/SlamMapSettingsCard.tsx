import {useEffect, useId, useRef, useState, type FormEvent} from 'react';
import {
  DEFAULT_SLAM_MAP_CONFIG,
  MAX_SLAM_EDGE_GRAD,
  MAX_SLAM_VOXEL_HITS,
  MIN_SLAM_EDGE_GRAD,
  MIN_SLAM_VOXEL_HITS,
  SLAM_DECAY_HALF_LIFE_MAX_S,
  SLAM_DECAY_HALF_LIFE_MIN_S,
  SLAM_MAX_OBSTACLE_Z_MAX_M,
  SLAM_MAX_OBSTACLE_Z_MIN_M,
  SLAM_MAX_RANGE_MAX_M,
  SLAM_MAX_RANGE_MIN_M,
  SLAM_MIN_OBSTACLE_Z_MAX_M,
  SLAM_MIN_OBSTACLE_Z_MIN_M,
  SLAM_VOXEL_SIZE_MAX_M,
  SLAM_VOXEL_SIZE_MIN_M,
  type SlamMapConfig,
  type SlamMapConfigPatch,
  type SlamSummary,
} from '../types';
import {StatusBadge} from './CameraFaultBanners';
import {IconTrash} from './Icons';

export interface SlamScaleBadgeDisplay {
  severity: 'ok' | 'warn' | 'fault' | 'neutral';
  label: string;
}

export function formatSlamScaleBadge(
  slam: SlamSummary | undefined,
): SlamScaleBadgeDisplay {
  if (!slam || !slam.active || slam.frame_mode === 'inactive') {
    return {severity: 'neutral', label: 'Awaiting Depth'};
  }
  if (slam.frame_mode === 'local_camera') {
    return {severity: 'warn', label: 'Local Camera'};
  }
  switch (slam.scale_method) {
    case 'metric':
      return {severity: 'ok', label: 'Metric · Native'};
    case 'apriltag_floor':
      return {severity: 'ok', label: 'Metric · Tag+Floor'};
    case 'apriltag':
      return {severity: 'ok', label: 'Metric · AprilTag'};
    case 'floor_plane':
      return {severity: 'ok', label: 'Metric · Floor'};
    default:
      return {severity: 'warn', label: 'Relative Scale'};
  }
}

export interface SlamSettingsDraft {
  min_obstacle_z_m: number;
  max_obstacle_z_m: number;
  max_range_m: number;
  voxel_size_m: number;
  decay_half_life_s: number;
  max_depth_edge_grad: number;
  min_voxel_hits: number;
}

export function extractSlamSettingsDraft(
  cfg: SlamMapConfig | undefined,
): SlamSettingsDraft {
  const src = cfg ?? DEFAULT_SLAM_MAP_CONFIG;
  return {
    min_obstacle_z_m: src.min_obstacle_z_m,
    max_obstacle_z_m: src.max_obstacle_z_m,
    max_range_m: src.max_range_m,
    voxel_size_m: src.voxel_size_m,
    decay_half_life_s: src.decay_half_life_s,
    max_depth_edge_grad: src.max_depth_edge_grad,
    min_voxel_hits: src.min_voxel_hits,
  };
}

export function validateSlamSettingsDraft(
  draft: SlamSettingsDraft,
  minRangeM = DEFAULT_SLAM_MAP_CONFIG.min_range_m,
): {valid: boolean; error: string | null} {
  if (
    !Number.isFinite(draft.min_obstacle_z_m) ||
    draft.min_obstacle_z_m < SLAM_MIN_OBSTACLE_Z_MIN_M ||
    draft.min_obstacle_z_m > SLAM_MIN_OBSTACLE_Z_MAX_M
  ) {
    return {
      valid: false,
      error: `Floor Slice Z must be ${SLAM_MIN_OBSTACLE_Z_MIN_M} to ${SLAM_MIN_OBSTACLE_Z_MAX_M} m.`,
    };
  }
  if (
    !Number.isFinite(draft.max_obstacle_z_m) ||
    draft.max_obstacle_z_m < SLAM_MAX_OBSTACLE_Z_MIN_M ||
    draft.max_obstacle_z_m > SLAM_MAX_OBSTACLE_Z_MAX_M
  ) {
    return {
      valid: false,
      error: `Ceiling Slice Z must be ${SLAM_MAX_OBSTACLE_Z_MIN_M} to ${SLAM_MAX_OBSTACLE_Z_MAX_M} m.`,
    };
  }
  if (draft.max_obstacle_z_m <= draft.min_obstacle_z_m) {
    return {
      valid: false,
      error: 'Ceiling Slice Z must be greater than Floor Slice Z.',
    };
  }
  if (
    !Number.isFinite(draft.max_range_m) ||
    draft.max_range_m < SLAM_MAX_RANGE_MIN_M ||
    draft.max_range_m > SLAM_MAX_RANGE_MAX_M ||
    draft.max_range_m <= minRangeM
  ) {
    return {
      valid: false,
      error: `Max Range must be > ${minRangeM.toFixed(2)} m and within ${SLAM_MAX_RANGE_MIN_M}–${SLAM_MAX_RANGE_MAX_M} m.`,
    };
  }
  if (
    !Number.isFinite(draft.voxel_size_m) ||
    draft.voxel_size_m < SLAM_VOXEL_SIZE_MIN_M ||
    draft.voxel_size_m > SLAM_VOXEL_SIZE_MAX_M
  ) {
    return {
      valid: false,
      error: `Voxel Size must be ${SLAM_VOXEL_SIZE_MIN_M}–${SLAM_VOXEL_SIZE_MAX_M} m.`,
    };
  }
  if (
    !Number.isFinite(draft.decay_half_life_s) ||
    draft.decay_half_life_s < SLAM_DECAY_HALF_LIFE_MIN_S ||
    draft.decay_half_life_s > SLAM_DECAY_HALF_LIFE_MAX_S
  ) {
    return {
      valid: false,
      error: `Decay Half-Life must be ${SLAM_DECAY_HALF_LIFE_MIN_S}–${SLAM_DECAY_HALF_LIFE_MAX_S} s (0 = off).`,
    };
  }
  if (
    !Number.isFinite(draft.max_depth_edge_grad) ||
    draft.max_depth_edge_grad < MIN_SLAM_EDGE_GRAD ||
    draft.max_depth_edge_grad > MAX_SLAM_EDGE_GRAD
  ) {
    return {
      valid: false,
      error: `Edge Filter must be ${MIN_SLAM_EDGE_GRAD}–${MAX_SLAM_EDGE_GRAD} (0 = off).`,
    };
  }
  if (
    !Number.isInteger(draft.min_voxel_hits) ||
    draft.min_voxel_hits < MIN_SLAM_VOXEL_HITS ||
    draft.min_voxel_hits > MAX_SLAM_VOXEL_HITS
  ) {
    return {
      valid: false,
      error: `Min Hits must be an integer in ${MIN_SLAM_VOXEL_HITS}–${MAX_SLAM_VOXEL_HITS}.`,
    };
  }
  return {valid: true, error: null};
}

function draftsEqual(a: SlamSettingsDraft, b: SlamSettingsDraft): boolean {
  return (
    a.min_obstacle_z_m === b.min_obstacle_z_m &&
    a.max_obstacle_z_m === b.max_obstacle_z_m &&
    a.max_range_m === b.max_range_m &&
    a.voxel_size_m === b.voxel_size_m &&
    a.decay_half_life_s === b.decay_half_life_s &&
    a.max_depth_edge_grad === b.max_depth_edge_grad &&
    a.min_voxel_hits === b.min_voxel_hits
  );
}

function parseFinite(raw: string, fallback: number): number {
  const t = raw.trim();
  if (!t) return fallback;
  const n = Number(t);
  return Number.isFinite(n) ? n : fallback;
}

const PCT_MULTIPLIER = 100;

interface SlamMapSettingsCardProps {
  slam: SlamSummary | undefined;
  disabled: boolean;
  onResetMap: () => Promise<void>;
  onUpdateConfig: (patch: SlamMapConfigPatch) => Promise<boolean>;
  getLastError?: () => string | null;
}

export function SlamMapSettingsCard({
  slam,
  disabled,
  onResetMap,
  onUpdateConfig,
  getLastError,
}: SlamMapSettingsCardProps) {
  const baseId = useId();
  const serverDraft = extractSlamSettingsDraft(slam?.config);
  const serverDraftJson = JSON.stringify(serverDraft);

  const [draft, setDraft] = useState<SlamSettingsDraft>(() => serverDraft);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{tone: 'neutral' | 'ok' | 'fault'; text: string}>({
    tone: 'neutral',
    text: '',
  });
  const prevServerJsonRef = useRef(serverDraftJson);

  useEffect(() => {
    if (prevServerJsonRef.current !== serverDraftJson) {
      const wasClean = JSON.stringify(draft) === prevServerJsonRef.current;
      prevServerJsonRef.current = serverDraftJson;
      if (wasClean) {
        setDraft(extractSlamSettingsDraft(slam?.config));
      }
    }
  }, [serverDraftJson, draft, slam?.config]);

  const minRangeM = slam?.config.min_range_m ?? DEFAULT_SLAM_MAP_CONFIG.min_range_m;
  const validation = validateSlamSettingsDraft(draft, minRangeM);
  const isDirty = !draftsEqual(draft, serverDraft);
  const scaleBadge = formatSlamScaleBadge(slam);
  const voxelCount = slam?.voxel_count ?? 0;
  const occupiedCells = slam?.occupied_cells ?? 0;
  const frameModeLabel =
    slam?.frame_mode === 'field'
      ? 'Field NWU'
      : slam?.frame_mode === 'local_camera'
        ? 'Local Camera'
        : 'Inactive';
  const scaleConfPct = Math.round((slam?.scale_confidence ?? 0) * PCT_MULTIPLIER);
  const scaleA = Number.isFinite(slam?.scale_factor) ? slam!.scale_factor : 1;
  const scaleB = Number.isFinite(slam?.scale_shift) ? slam!.scale_shift : 0;
  const affineReadout = `a=${scaleA.toFixed(3)} b=${scaleB >= 0 ? '+' : ''}${scaleB.toFixed(3)}`;

  async function handleSubmit(ev: FormEvent) {
    ev.preventDefault();
    if (disabled || busy) return;
    if (!validation.valid) {
      setStatus({tone: 'fault', text: validation.error ?? 'Invalid SLAM settings.'});
      return;
    }
    setBusy(true);
    setStatus({tone: 'neutral', text: 'Applying SLAM settings…'});
    try {
      const ok = await onUpdateConfig({
        min_obstacle_z_m: draft.min_obstacle_z_m,
        max_obstacle_z_m: draft.max_obstacle_z_m,
        max_range_m: draft.max_range_m,
        voxel_size_m: draft.voxel_size_m,
        decay_half_life_s: draft.decay_half_life_s,
        max_depth_edge_grad: draft.max_depth_edge_grad,
        min_voxel_hits: draft.min_voxel_hits,
      });
      if (ok) {
        setStatus({tone: 'ok', text: 'SLAM map settings applied.'});
      } else {
        setStatus({
          tone: 'fault',
          text: getLastError?.() || 'Failed updating SLAM settings.',
        });
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleClearClick() {
    if (disabled || busy) return;
    setBusy(true);
    setStatus({tone: 'neutral', text: 'Clearing SLAM map…'});
    try {
      await onResetMap();
      setStatus({tone: 'ok', text: 'Cleared 2D costmap & 3D voxels.'});
    } finally {
      setBusy(false);
    }
  }

  const statusText =
    (!validation.valid && validation.error) ||
    status.text ||
    (isDirty
      ? 'Draft modified — click Apply to update.'
      : `Scale conf ${scaleConfPct}% · ${slam?.integrated_frames ?? 0} frames`);
  const statusTone = !validation.valid ? 'fault' : status.tone;

  return (
    <details className="panel panel-tight panel-disclosure slam-settings-card">
      <summary className="slam-settings-summary">
        <span className="panel-heading">SLAM Map Settings</span>
        <span className="mono text-muted slam-summary-voxels">
          {voxelCount.toLocaleString()} vox
        </span>
      </summary>

      <div className="panel-disclosure-body stack-sm">
        <div className="slam-stats-grid" aria-label="Live SLAM map metrics">
          <div className="slam-stat-cell">
            <span className="metric-label">Voxels</span>
            <span className="mono slam-stat-val">{voxelCount.toLocaleString()}</span>
          </div>
          <div className="slam-stat-cell">
            <span className="metric-label">Occupied</span>
            <span className="mono slam-stat-val">{occupiedCells.toLocaleString()}</span>
          </div>
          <div className="slam-stat-cell">
            <span className="metric-label">Frame</span>
            <span className="mono slam-stat-val">{frameModeLabel}</span>
          </div>
          <div className="slam-stat-cell">
            <span className="metric-label">Scale</span>
            <StatusBadge
              className="slam-stat-badge"
              severity={scaleBadge.severity}
              label={scaleBadge.label}
            />
            <span className="mono text-muted slam-stat-sub" title={`Fitted affine depth calibration: 1/Z = ${affineReadout}`}>
              {affineReadout}
            </span>
          </div>
        </div>

        <form
          className="stack-sm"
          aria-label="SLAM map configuration"
          noValidate
          onSubmit={(e) => void handleSubmit(e)}
        >
          <div className="grid-2">
            <div className="field-group">
              <label htmlFor={`${baseId}-floor-z`} className="field-label">
                Floor Slice Z (m)
              </label>
              <input
                id={`${baseId}-floor-z`}
                type="number"
                min={SLAM_MIN_OBSTACLE_Z_MIN_M}
                max={SLAM_MIN_OBSTACLE_Z_MAX_M}
                step="any"
                className="field-input field-input-mono"
                value={draft.min_obstacle_z_m}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    min_obstacle_z_m: parseFinite(e.target.value, d.min_obstacle_z_m),
                  }));
                }}
              />
            </div>

            <div className="field-group">
              <label htmlFor={`${baseId}-ceil-z`} className="field-label">
                Ceiling Slice Z (m)
              </label>
              <input
                id={`${baseId}-ceil-z`}
                type="number"
                min={SLAM_MAX_OBSTACLE_Z_MIN_M}
                max={SLAM_MAX_OBSTACLE_Z_MAX_M}
                step="any"
                className="field-input field-input-mono"
                value={draft.max_obstacle_z_m}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    max_obstacle_z_m: parseFinite(e.target.value, d.max_obstacle_z_m),
                  }));
                }}
              />
            </div>
          </div>

          <div className="grid-3">
            <div className="field-group">
              <label htmlFor={`${baseId}-max-range`} className="field-label">
                Max Range (m)
              </label>
              <input
                id={`${baseId}-max-range`}
                type="number"
                min={SLAM_MAX_RANGE_MIN_M}
                max={SLAM_MAX_RANGE_MAX_M}
                step="any"
                className="field-input field-input-mono"
                value={draft.max_range_m}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    max_range_m: parseFinite(e.target.value, d.max_range_m),
                  }));
                }}
              />
            </div>

            <div className="field-group">
              <label htmlFor={`${baseId}-voxel`} className="field-label">
                Voxel Size (m)
              </label>
              <input
                id={`${baseId}-voxel`}
                type="number"
                min={SLAM_VOXEL_SIZE_MIN_M}
                max={SLAM_VOXEL_SIZE_MAX_M}
                step="any"
                className="field-input field-input-mono"
                value={draft.voxel_size_m}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    voxel_size_m: parseFinite(e.target.value, d.voxel_size_m),
                  }));
                }}
              />
            </div>

            <div className="field-group">
              <label htmlFor={`${baseId}-decay`} className="field-label">
                Decay (s)
              </label>
              <input
                id={`${baseId}-decay`}
                type="number"
                min={SLAM_DECAY_HALF_LIFE_MIN_S}
                max={SLAM_DECAY_HALF_LIFE_MAX_S}
                step="any"
                className="field-input field-input-mono"
                value={draft.decay_half_life_s}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    decay_half_life_s: parseFinite(e.target.value, d.decay_half_life_s),
                  }));
                }}
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="field-group">
              <label htmlFor={`${baseId}-edge-grad`} className="field-label">
                Edge Filter
              </label>
              <input
                id={`${baseId}-edge-grad`}
                type="number"
                min={MIN_SLAM_EDGE_GRAD}
                max={MAX_SLAM_EDGE_GRAD}
                step="any"
                className="field-input field-input-mono"
                title="Max relative neighbor depth jump before rejecting flying silhouette pixels (0 = off)"
                value={draft.max_depth_edge_grad}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    max_depth_edge_grad: parseFinite(e.target.value, d.max_depth_edge_grad),
                  }));
                }}
              />
            </div>

            <div className="field-group">
              <label htmlFor={`${baseId}-min-hits`} className="field-label">
                Min Hits
              </label>
              <input
                id={`${baseId}-min-hits`}
                type="number"
                min={MIN_SLAM_VOXEL_HITS}
                max={MAX_SLAM_VOXEL_HITS}
                step={1}
                className="field-input field-input-mono"
                title="Minimum voxel observations before display (suppresses single-frame noise)"
                value={draft.min_voxel_hits}
                disabled={disabled || busy}
                onChange={(e) => {
                  setStatus({tone: 'neutral', text: ''});
                  setDraft((d) => ({
                    ...d,
                    min_voxel_hits: Math.trunc(parseFinite(e.target.value, d.min_voxel_hits)),
                  }));
                }}
              />
            </div>
          </div>

          <div
            className={`slam-settings-status ${
              statusTone === 'fault'
                ? 'text-fault'
                : statusTone === 'ok'
                  ? 'pipe-status-ok'
                  : 'text-muted'
            }`}
            role="status"
            aria-live="polite"
            title={statusText}
          >
            {statusText}
          </div>

          <div className="slam-settings-actions">
            <button
              type="submit"
              className="btn btn-compact btn-primary"
              disabled={disabled || busy || !validation.valid || !isDirty}
            >
              {busy ? 'Applying…' : 'Apply'}
            </button>
            <button
              type="button"
              className="btn btn-compact"
              disabled={disabled || busy || !isDirty}
              onClick={() => {
                setDraft(extractSlamSettingsDraft(slam?.config));
                setStatus({tone: 'neutral', text: ''});
              }}
            >
              Reset
            </button>
            <button
              type="button"
              className="btn btn-compact"
              disabled={disabled || busy}
              onClick={() => void handleClearClick()}
            >
              <IconTrash size={13} />
              <span>Clear Map</span>
            </button>
          </div>
        </form>
      </div>
    </details>
  );
}
