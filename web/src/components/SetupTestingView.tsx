import {memo, useEffect, useId, useState, type ChangeEvent, type FormEvent} from 'react';
import {
  DEFAULT_NT4_PORT,
  DEFAULT_SIM_ROBOT_POSE_TOPIC,
  FAULT_SCENARIOS,
  FMS_LOW_BW_MAX_FPS,
  FMS_LOW_BW_MAX_WIDTH_PX,
  formatFrcTeamIp,
  inferFieldOriginConvention,
  isDefaultLoopbackHost,
  isValidFmsStreamPolicy,
  LAYOUT_SHORT_HASH_CHARS,
  MAX_DISAGREEMENT_THRESHOLD_DEG,
  MAX_DISAGREEMENT_THRESHOLD_M,
  MAX_FRC_TEAM_NUMBER,
  MAX_TCP_PORT,
  MIN_DISAGREEMENT_THRESHOLD_DEG,
  MIN_DISAGREEMENT_THRESHOLD_M,
  MIN_TCP_PORT,
  normalizeFmsStreamPolicy,
  normalizeFusionState,
  resolveFmsStreamActiveMode,
  type AppSnapshot,
  type CatalogAssetStatus,
  type CatalogDownloadResponse,
  type FaultScenarioId,
  type Field3dState,
  type FieldLayoutRequest,
  type FieldMeshUploadResponse,
  type FmsStreamPolicy,
  type FmsStreamPolicyResponse,
  RECENT_OS_REBOOT_THRESHOLD_S,
  type FusionConfigPatch,
  type Nt4ConfigPatch,
  type TalosConfigPatch,
  type TransportMode,
} from '../types';
import {formatModelSize} from './pipelineHelpers';
import {
  collectTalosPublishedTopics,
  formatTalosPublishAge,
  isTalosTransport,
  talosStatus,
} from './telemetryStatus';
import {
  formatDuration,
  formatThermalSeverity,
  StatusBadge,
  UnsavedChangesBanner,
} from './CameraFaultBanners';
import {
  IconAlertTriangle,
  IconDownload,
  IconRefresh,
  IconSave,
  IconUpload,
  IconWifi,
  IconWifiOff,
} from './Icons';

interface SetupTestingViewProps {
  snapshot: AppSnapshot;
  transportMode: TransportMode;
  disabled: boolean;
  saving: boolean;
  onSaveConfig: () => Promise<void>;
  onExportConfig: () => Promise<void>;
  onOpenImport: () => void;
  onRescanCameras: () => Promise<void>;
  onUpdateNt4: (patch: Nt4ConfigPatch) => Promise<boolean | void>;
  onUpdateTalos?: (patch: TalosConfigPatch) => Promise<boolean | void>;
  onUpdateFusion: (patch: FusionConfigPatch) => Promise<void>;
  onSetFmsStreamPolicy?: (
    policy: FmsStreamPolicy,
  ) => Promise<FmsStreamPolicyResponse | null | void>;
  onSetFieldLayout: (req: FieldLayoutRequest) => Promise<void>;
  onSelectFieldMesh?: (mesh: string) => Promise<Field3dState | null>;
  onUploadFieldMesh?: (file: File) => Promise<FieldMeshUploadResponse | null>;
  onRefreshFieldMeshes?: () => Promise<Field3dState | null>;
  onDownloadCatalogAsset?: (id: string) => Promise<CatalogDownloadResponse | null>;
  getLastError?: () => string | null;
  onSwitchTransport: (mode: TransportMode) => void;
  onTriggerFault: (scenario: FaultScenarioId) => Promise<void>;
}

export {formatFrcTeamIp};

// Multi-camera pose disagreement input step sizes (bounds imported from types.ts).
// Step 0.01 m ensures default 0.25 m and every centimeter increment passes HTML5 stepMismatch validation.
const DISAGREEMENT_STEP_M = 0.01;
const DISAGREEMENT_STEP_DEG = 0.5;

export function previewTeamIp(teamStr: string, hostStr: string, portStr: string): string {
  const rawPort = Number(portStr);
  const port =
    Number.isInteger(rawPort) && rawPort >= MIN_TCP_PORT && rawPort <= MAX_TCP_PORT
      ? rawPort
      : DEFAULT_NT4_PORT;
  if (hostStr.trim()) return `${hostStr.trim()}:${port}`;
  const team = Number(teamStr);
  if (Number.isFinite(team) && team > MAX_FRC_TEAM_NUMBER) {
    return `Invalid team # (max ${MAX_FRC_TEAM_NUMBER} for 10.TE.AM.2 — set Host Override)`;
  }
  const teamIp = formatFrcTeamIp(team);
  if (teamIp !== null) {
    return `${teamIp}:${port}`;
  }
  return `127.0.0.1:${port}`;
}

/**
 * Computes the next NT4 Server Host draft value when the user edits FRC Team #.
 * Automatically clears a default loopback host (`127.0.0.1` / `localhost`) when entering
 * a valid nonzero team number unless the operator explicitly typed a host override during
 * the current editing session.
 */
export function resolveNextNtHostOnTeamChange(
  nextTeamStr: string,
  currentHost: string,
  hostManuallyEdited: boolean,
): string {
  if (hostManuallyEdited) return currentHost;
  const trimmedTeam = nextTeamStr.trim();
  if (!trimmedTeam) return currentHost;
  const team = Number(trimmedTeam);
  if (formatFrcTeamIp(team) !== null && isDefaultLoopbackHost(currentHost)) {
    return '';
  }
  return currentHost;
}

export interface Nt4HostHint {
  text: string;
  tone: 'neutral' | 'warn' | 'fault';
}

export function formatNt4ServerHostHint(
  teamStr: string,
  hostStr: string,
): Nt4HostHint {
  const host = hostStr.trim();
  const team = Number(teamStr.trim());
  const validPositiveInt = Number.isInteger(team) && team > 0;
  const teamIp = validPositiveInt ? formatFrcTeamIp(team) : null;

  if (validPositiveInt && teamIp === null) {
    if (host) {
      return {
        text: `Using explicit host "${host}" (Team ${team} exceeds 10.TE.AM.2 max ${MAX_FRC_TEAM_NUMBER})`,
        tone: 'neutral',
      };
    }
    return {
      text: `Team ${team} exceeds 10.TE.AM.2 max (${MAX_FRC_TEAM_NUMBER}) — enter an explicit host override`,
      tone: 'fault',
    };
  }

  if (teamIp !== null) {
    if (!host) {
      return {
        text: `Resolves to ${teamIp} (Team ${team})`,
        tone: 'neutral',
      };
    }
    return {
      text: `Explicit host "${host}" overrides Team ${team} (clear host to use ${teamIp})`,
      tone: 'warn',
    };
  }

  if (host) {
    return {
      text: `Using explicit host "${host}" (set Team # > 0 and clear host for 10.TE.AM.2)`,
      tone: 'neutral',
    };
  }
  return {
    text: 'Blank resolves to 127.0.0.1 when Team # is 0 (enter FRC Team # for 10.TE.AM.2)',
    tone: 'neutral',
  };
}

const SETUP_SECTIONS = [
  {id: 'robot', label: 'Robot & field'},
  {id: 'fusion', label: 'Fusion & backup'},
  {id: 'diagnostics', label: 'Diagnostics'},
  {id: 'testing', label: 'Testing'},
] as const;
type SetupSection = (typeof SETUP_SECTIONS)[number]['id'];

export const SetupTestingView = memo(function SetupTestingView({
  snapshot,
  transportMode,
  disabled,
  saving,
  onSaveConfig,
  onExportConfig,
  onOpenImport,
  onRescanCameras,
  onUpdateNt4,
  onUpdateTalos,
  onUpdateFusion,
  onSetFmsStreamPolicy,
  onSetFieldLayout,
  onSelectFieldMesh,
  onUploadFieldMesh,
  onRefreshFieldMeshes,
  onDownloadCatalogAsset,
  getLastError,
  onSwitchTransport,
  onTriggerFault,
}: SetupTestingViewProps) {
  const headingId = useId();
  const robotFieldHeadingId = useId();
  const fusionBackupHeadingId = useId();
  const diagnosticsHeadingId = useId();
  const testingHeadingId = useId();
  const layoutSelectId = useId();
  const layoutUploadId = useId();
  const field3dSelectId = useId();
  const field3dUploadId = useId();
  const ntEnabledId = useId();
  const ntUseImuId = useId();
  const ntUseImuHintId = useId();
  const ntDetJsonId = useId();
  const ntTeamId = useId();
  const ntHostId = useId();
  const ntHostHintId = useId();
  const ntPortId = useId();
  const ntPrefixId = useId();
  const ntGyroTopicId = useId();
  const ntGyroHintId = useId();
  const ntSimPoseTopicId = useId();
  const ntSimPoseHintId = useId();
  const talosImuId = useId();
  const talosImuHintId = useId();
  const threshMId = useId();
  const threshDegId = useId();
  const fmsPolicyId = useId();
  const faultSelectId = useId();

  const nt4 = snapshot.nt4 ?? null;
  const isTalos = isTalosTransport(snapshot);
  const talos = snapshot.talos ?? null;

  const [section, setSection] = useState<SetupSection>('robot');
  const [ntEnabled, setNtEnabled] = useState(Boolean(nt4?.enabled));
  const [fmsPolicyBusy, setFmsPolicyBusy] = useState(false);
  const [ntUseImuPrior, setNtUseImuPrior] = useState(
    Boolean(nt4?.use_imu_prior),
  );
  const [ntPublishDetJson, setNtPublishDetJson] = useState(
    Boolean(nt4?.publish_detections_json),
  );
  const [ntTeam, setNtTeam] = useState(String(nt4?.team_number ?? 0));
  const [ntHost, setNtHost] = useState(nt4?.server_host ?? '');
  const [ntHostDirty, setNtHostDirty] = useState(false);
  const [ntPort, setNtPort] = useState(String(nt4?.server_port ?? DEFAULT_NT4_PORT));
  const [ntPrefix, setNtPrefix] = useState(nt4?.table_prefix ?? '/vision');
  const [ntGyroTopic, setNtGyroTopic] = useState(
    nt4?.gyro_rotation2d_topic ?? '',
  );
  const [ntGyroDirty, setNtGyroDirty] = useState(false);
  const [ntSimPoseTopic, setNtSimPoseTopic] = useState(
    nt4?.sim_robot_pose_topic ?? '',
  );
  const [ntSimPoseDirty, setNtSimPoseDirty] = useState(false);
  const [ntBusy, setNtBusy] = useState(false);
  const [talosBusy, setTalosBusy] = useState(false);

  const [threshM, setThreshM] = useState(
    snapshot.fusion.disagreement_threshold_m.toFixed(2),
  );
  const [threshDeg, setThreshDeg] = useState(
    snapshot.fusion.disagreement_threshold_deg.toFixed(1),
  );
  const [fusionBusy, setFusionBusy] = useState(false);
  const [rescanBusy, setRescanBusy] = useState(false);
  const [layoutFileName, setLayoutFileName] = useState('');
  const [layoutError, setLayoutError] = useState<string | null>(null);
  const [field3dBusy, setField3dBusy] = useState(false);
  const [field3dStatus, setField3dStatus] = useState<{
    tone: 'neutral' | 'ok' | 'fault';
    text: string;
  }>({tone: 'neutral', text: ''});

  useEffect(() => {
    if (!nt4) return;
    setNtEnabled(nt4.enabled);
    setNtUseImuPrior(Boolean(nt4.use_imu_prior));
    setNtPublishDetJson(Boolean(nt4.publish_detections_json));
    setNtTeam(String(nt4.team_number));
    setNtHost(nt4.server_host);
    setNtHostDirty(false);
    setNtPort(String(nt4.server_port));
    setNtPrefix(nt4.table_prefix);
    if (nt4.gyro_rotation2d_topic !== undefined) {
      setNtGyroTopic(nt4.gyro_rotation2d_topic);
      setNtGyroDirty(false);
    }
    if (nt4.sim_robot_pose_topic !== undefined) {
      setNtSimPoseTopic(nt4.sim_robot_pose_topic);
      setNtSimPoseDirty(false);
    }
  }, [
    nt4?.enabled,
    nt4?.use_imu_prior,
    nt4?.publish_detections_json,
    nt4?.team_number,
    nt4?.server_host,
    nt4?.server_port,
    nt4?.table_prefix,
    nt4?.gyro_rotation2d_topic,
    nt4?.sim_robot_pose_topic,
  ]);

  useEffect(() => {
    setThreshM(snapshot.fusion.disagreement_threshold_m.toFixed(2));
    setThreshDeg(snapshot.fusion.disagreement_threshold_deg.toFixed(1));
  }, [
    snapshot.fusion.disagreement_threshold_m,
    snapshot.fusion.disagreement_threshold_deg,
  ]);

  async function handleNt4Submit(e: FormEvent) {
    e.preventDefault();
    if (disabled || ntBusy) return;
    setNtBusy(true);
    try {
      const patch: Nt4ConfigPatch = {
        enabled: ntEnabled,
        use_imu_prior: ntUseImuPrior,
        publish_detections_json: ntPublishDetJson,
        team_number: Number(ntTeam) || 0,
        server_host: ntHost.trim(),
        server_port: Number(ntPort) || DEFAULT_NT4_PORT,
        table_prefix: ntPrefix.trim() || '/vision',
      };
      if (ntGyroDirty || nt4?.gyro_rotation2d_topic !== undefined) {
        patch.gyro_rotation2d_topic = ntGyroTopic.trim();
      }
      if (ntSimPoseDirty || nt4?.sim_robot_pose_topic !== undefined) {
        patch.sim_robot_pose_topic = ntSimPoseTopic.trim();
      }
      const ok = await onUpdateNt4(patch);
      if (ok !== false) {
        setNtHostDirty(false);
        setNtGyroDirty(false);
        setNtSimPoseDirty(false);
      }
    } finally {
      setNtBusy(false);
    }
  }

  async function handleTalosImuToggle(nextChecked: boolean) {
    if (disabled || talosBusy || !onUpdateTalos) return;
    setTalosBusy(true);
    try {
      await onUpdateTalos({use_imu_prior: nextChecked});
    } finally {
      setTalosBusy(false);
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

  async function handleSelectField3d(meshName: string) {
    if (disabled || field3dBusy || !onSelectFieldMesh) return;
    setField3dBusy(true);
    setField3dStatus({
      tone: 'neutral',
      text: meshName ? `Selecting ${meshName}…` : 'Disabling 3D field CAD model…',
    });
    try {
      const res = await onSelectFieldMesh(meshName);
      if (res) {
        setField3dStatus({
          tone: 'ok',
          text: res.active_mesh
            ? `Active 3D field: ${res.active_mesh}`
            : '3D field CAD model: None (Off)',
        });
      } else {
        setField3dStatus({
          tone: 'fault',
          text: getLastError?.() || 'Failed selecting 3D field mesh.',
        });
      }
    } finally {
      setField3dBusy(false);
    }
  }

  async function handleUploadField3d(ev: ChangeEvent<HTMLInputElement>) {
    const file = ev.target.files?.[0] ?? null;
    ev.target.value = '';
    if (!file || disabled || field3dBusy || !onUploadFieldMesh) return;
    setField3dBusy(true);
    setField3dStatus({tone: 'neutral', text: `Uploading ${file.name}…`});
    try {
      const res = await onUploadFieldMesh(file);
      if (res?.mesh) {
        setField3dStatus({
          tone: 'ok',
          text: `Uploaded & activated ${res.mesh.name} (${formatModelSize(res.mesh.size_bytes)}).`,
        });
      } else {
        setField3dStatus({
          tone: 'fault',
          text: getLastError?.() || `Upload failed for ${file.name}.`,
        });
      }
    } finally {
      setField3dBusy(false);
    }
  }

  async function handleRefreshField3d() {
    if (field3dBusy || !onRefreshFieldMeshes) return;
    setField3dBusy(true);
    setField3dStatus({tone: 'neutral', text: 'Refreshing 3D field meshes…'});
    try {
      const res = await onRefreshFieldMeshes();
      if (res) {
        setField3dStatus({
          tone: 'ok',
          text: `Found ${res.meshes.length} ${res.meshes.length === 1 ? '.glb mesh' : '.glb meshes'}.`,
        });
      } else {
        setField3dStatus({
          tone: 'fault',
          text: getLastError?.() || 'Failed refreshing 3D field meshes.',
        });
      }
    } finally {
      setField3dBusy(false);
    }
  }

  async function handleDownloadCatalogField(asset: CatalogAssetStatus) {
    if (disabled || field3dBusy || !onDownloadCatalogAsset) return;
    setField3dBusy(true);
    setField3dStatus({tone: 'neutral', text: `Starting download: ${asset.display_name}…`});
    try {
      const res = await onDownloadCatalogAsset(asset.id);
      if (res) {
        const updated = res.asset ?? res.assets.find((a) => a.id === asset.id);
        if (updated?.state === 'error') {
          setField3dStatus({
            tone: 'fault',
            text: updated.error || `Download failed for ${asset.display_name}.`,
          });
        } else if (updated?.installed) {
          setField3dStatus({
            tone: 'ok',
            text: `Installed ${asset.display_name} (${formatModelSize(asset.size_bytes)}).`,
          });
        } else {
          setField3dStatus({
            tone: 'ok',
            text: `Downloading ${asset.display_name} (SHA-256 verified)…`,
          });
        }
      } else {
        setField3dStatus({
          tone: 'fault',
          text: getLastError?.() || `Download failed for ${asset.display_name} (check connectivity).`,
        });
      }
    } finally {
      setField3dBusy(false);
    }
  }

  const health = snapshot.system_health;
  const clock = snapshot.clock_sync;
  const talosBadge = talosStatus(talos);
  const talosTopics = collectTalosPublishedTopics(talos);
  const talosImuTopic = talos?.imu_yaw_topic?.trim() ?? '';
  const fieldVersion = snapshot.field.layout_version;
  const fieldShortHash =
    snapshot.field.layout_hash ||
    (snapshot.field.layout_sha256
      ? snapshot.field.layout_sha256.slice(0, LAYOUT_SHORT_HASH_CHARS)
      : '');
  const fieldFullSha =
    snapshot.field.layout_sha256 || snapshot.field.layout_hash || '';

  const binaryFullSha = snapshot.binary_sha256 || '';
  const binaryShortSha =
    binaryFullSha.length > LAYOUT_SHORT_HASH_CHARS
      ? `${binaryFullSha.slice(0, LAYOUT_SHORT_HASH_CHARS)}…`
      : binaryFullSha;

  const normFieldName = snapshot.field.name.trim().toLowerCase();
  const currentLayoutPreset =
    normFieldName === 'demo arena (4-tag practice wall)' ||
    normFieldName === 'demo arena (6 tags)'
      ? 'demo-arena'
      : normFieldName === '2026 frc rebuilt welded'
        ? '2026-rebuilt-welded'
        : normFieldName === '2026 frc rebuilt andymark'
          ? '2026-rebuilt-andymark'
          : 'custom';
  const fieldOriginConvention = inferFieldOriginConvention(snapshot.field);

  const allUnknownTags = Array.from(
    new Set(
      snapshot.cameras.flatMap((c) => c.latest_result?.unknown_tag_ids ?? []),
    ),
  );

  const showFaultTester =
    Boolean(snapshot.demo_mode) || transportMode === 'replay';
  const activeFault = snapshot.active_fault_scenario ?? 'none';
  const activeFaultDescriptor =
    FAULT_SCENARIOS.find((sc) => sc.id === activeFault) ?? null;

  const thermalSev = formatThermalSeverity(health.thermal_state);
  const nt4ClockSyncLabel = !nt4 || !nt4.enabled
    ? 'Disabled'
    : !nt4.connected
      ? 'Disconnected'
      : nt4.clock_synced === false
        ? 'Waiting RTT Sync'
        : `Synced (offset ${nt4.server_offset_us} us)`;

  return (
    <section className="stack-lg" aria-labelledby={headingId}>
      <h2 id={headingId} className="visually-hidden">
        Setup &amp; Testing
      </h2>
      {/* Every section stays mounted, so switching never drops a half-typed setting. */}
      <div className="tablist" role="tablist" aria-label="Setup sections">
        {SETUP_SECTIONS.map(({id, label}) => (
          <button
            key={id}
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={section === id}
            aria-controls={`${headingId}-${id}`}
            onClick={() => setSection(id)}
          >
            {label}
          </button>
        ))}
      </div>

      <UnsavedChangesBanner
        unsaved={snapshot.unsaved_changes}
        disabled={disabled}
        saving={saving}
        onSave={onSaveConfig}
        context={
          isTalos
            ? 'Save Field Layout, Disagreement Limits, and vision runtime settings to disk.'
            : 'Save Field Layout, Disagreement Limits, and NT4 team settings to Mac mini disk.'
        }
      />

      {/* Section 1: Robot & Field Setup */}
      <section
        id={`${headingId}-robot`}
        className="stack-sm"
        role="tabpanel"
        aria-labelledby={robotFieldHeadingId}
        hidden={section !== 'robot'}
      >
        <h2 id={robotFieldHeadingId} className="visually-hidden">
          1. Robot &amp; Field Setup
        </h2>

        {allUnknownTags.length > 0 && (
          <div className="alert-banner alert-banner-fault" role="alert">
            <span className="alert-icon">
              <IconAlertTriangle size={18} />
            </span>
            <div className="alert-body">
              <span className="alert-title">
                Unknown AprilTag IDs Seen: {allUnknownTags.map((id) => `#${id}`).join(', ')}
              </span>
              <p className="alert-detail">
                These tags are missing from &ldquo;{snapshot.field.name}&rdquo;. Select the matching official FRC field layout below or upload your custom WPILib JSON.
              </p>
            </div>
          </div>
        )}

        <div className="setup-grid-2">
          {/* Field Layout Card */}
          <div className="panel panel-tight">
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

            <dl className="diag-compact-list">
              <div className="diag-compact-row">
                <dt>Active Map</dt>
                <dd>
                  {snapshot.field.name} ({snapshot.field.length_m.toFixed(2)} m &times;{' '}
                  {snapshot.field.width_m.toFixed(2)} m, {snapshot.field.tags.length} tags)
                </dd>
              </div>
              <div className="diag-compact-row">
                <dt>Coordinates</dt>
                <dd>
                  {fieldOriginConvention === 'field_center'
                    ? '2027 Center (+X Blue)'
                    : 'Blue Wall (Legacy)'}
                </dd>
              </div>
              <div className="diag-compact-row">
                <dt>Version</dt>
                <dd className="mono">{fieldVersion ? `v${fieldVersion}` : '—'}</dd>
              </div>
              <div className="diag-compact-row">
                <dt>SHA-256</dt>
                <dd
                  className="mono diag-wrap-value"
                  title={fieldFullSha || undefined}
                >
                  {fieldFullSha || '—'}
                </dd>
              </div>
            </dl>

            <div className="field-group">
              <div className="field-label-group">
                <span className="field-label-group-lead">
                  <label htmlFor={layoutSelectId} className="field-label">
                    Active AprilTag Field Map
                  </label>
                  <span
                    className="label-help-tip"
                    title="Must match the official game year layout or practice arena so tag IDs resolve to true field coordinates."
                    aria-label="Must match the official game year layout or practice arena so tag IDs resolve to true field coordinates."
                  >
                    ?
                  </span>
                </span>
              </div>
              <select
                id={layoutSelectId}
                className="field-select"
                disabled={disabled}
                value={currentLayoutPreset}
                onChange={(e) => {
                  const val = e.target.value;
                  if (
                    val === '2026-rebuilt-welded' ||
                    val === '2026-rebuilt-andymark' ||
                    val === 'demo-arena'
                  ) {
                    setLayoutError(null);
                    void onSetFieldLayout({preset: val});
                  }
                }}
              >
                <option value="2026-rebuilt-welded">
                  2026 Rebuilt Welded (Official 32 tags)
                </option>
                <option value="2026-rebuilt-andymark">
                  2026 Rebuilt AndyMark (Official 32 tags)
                </option>
                <option value="demo-arena">
                  Demo Arena (4-Tag Practice Wall)
                </option>
                {currentLayoutPreset === 'custom' && (
                  <option value="custom">Custom: {snapshot.field.name}</option>
                )}
              </select>
            </div>

            <div className="field-group">
              <span className="field-label">Upload Custom WPILib Field JSON</span>
              <div className="file-picker-row">
                <label className="file-picker-btn" htmlFor={layoutUploadId}>
                  <IconUpload size={14} />
                  <span>Choose JSON…</span>
                  <input
                    id={layoutUploadId}
                    type="file"
                    accept=".json,application/json"
                    disabled={disabled}
                    onChange={(e) => {
                      const file = e.target.files?.[0] ?? null;
                      setLayoutFileName(file?.name ?? '');
                      void handleUploadLayout(file);
                    }}
                  />
                </label>
                <span className="file-picker-name">
                  {layoutFileName || 'No file selected'}
                </span>
              </div>
            </div>

            {layoutError && (
              <div className="alert-banner alert-banner-fault" role="alert">
                <p className="alert-detail">{layoutError}</p>
              </div>
            )}

            {/* 3D Field CAD Model (.glb) for 3D SLAM overlay & Metal 3D PBR sim */}
            {(() => {
              const field3d = snapshot.field_3d;
              const activeMesh = field3d?.active_mesh ?? '';
              const discoveredMeshes = field3d?.meshes ?? [];
              const catalogFields = (snapshot.asset_catalog ?? []).filter(
                (a) => a.target_dir === 'fields',
              );
              const catalogFieldError = catalogFields.find((a) => a.state === 'error' && a.error);
              const hasActiveInList =
                !activeMesh || discoveredMeshes.some((m) => m.name === activeMesh);
              const metalReady = Boolean(field3d?.metal_renderer_available);
              const effectiveStatusTone =
                field3dStatus.text
                  ? field3dStatus.tone
                  : catalogFieldError
                    ? 'fault'
                    : 'neutral';
              const statusLine =
                field3dStatus.text ||
                (catalogFieldError
                  ? `${catalogFieldError.display_name}: ${catalogFieldError.error}`
                  : field3d?.fields_dir
                    ? `3D SLAM overlay & sim renderer · ${field3d.fields_dir}`
                    : 'Used by 3D SLAM overlay & Metal 3D PBR sim (glTF 2.0 .glb, max 128 MiB)');
              return (
                <div className="field-3d-cad-section stack-sm">
                  <div className="field-label-group">
                    <label htmlFor={field3dSelectId} className="field-label">
                      3D Field CAD Model (.glb)
                    </label>
                    <StatusBadge
                      className="field-3d-renderer-badge"
                      severity={metalReady ? 'ok' : 'neutral'}
                      label={metalReady ? 'Metal 3D PBR' : 'CPU Sim Fallback'}
                      title={
                        metalReady
                          ? 'Apple Silicon Metal 3D PBR renderer active for --demo / --sim color frames'
                          : 'Metal 3D PBR unavailable on this host; 3D SLAM browser WebGL2 still active'
                      }
                    />
                  </div>

                  <select
                    id={field3dSelectId}
                    className="field-select mono"
                    value={activeMesh}
                    disabled={disabled || field3dBusy || !onSelectFieldMesh}
                    onChange={(e) => void handleSelectField3d(e.target.value)}
                  >
                    <option value="">
                      {discoveredMeshes.length > 0
                        ? 'None (Off)'
                        : 'No .glb models installed — upload one'}
                    </option>
                    {discoveredMeshes.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name} ({formatModelSize(m.size_bytes)})
                      </option>
                    ))}
                    {!hasActiveInList && (
                      <option value={activeMesh}>{activeMesh}</option>
                    )}
                  </select>

                  <div className="field-3d-cad-actions">
                    <label
                      className="file-picker-btn"
                      htmlFor={field3dUploadId}
                      title="Upload a standard glTF 2.0 binary (.glb) field CAD export"
                    >
                      <IconUpload size={14} />
                      <span>Upload .glb</span>
                      <input
                        id={field3dUploadId}
                        type="file"
                        accept=".glb,model/gltf-binary"
                        disabled={disabled || field3dBusy || !onUploadFieldMesh}
                        onChange={(e) => void handleUploadField3d(e)}
                      />
                    </label>
                    {onRefreshFieldMeshes && (
                      <button
                        type="button"
                        className="btn btn-compact"
                        disabled={field3dBusy}
                        aria-label="Refresh 3D field meshes"
                        onClick={() => void handleRefreshField3d()}
                      >
                        <IconRefresh size={14} />
                        <span>Refresh</span>
                      </button>
                    )}
                  </div>

                  {catalogFields.length > 0 && (
                    <div
                      className="field-3d-catalog-list"
                      role="list"
                      aria-label="Downloadable 3D field models"
                    >
                      {catalogFields.map((asset) => {
                        const isDownloading = asset.state === 'downloading';
                        const isInstalled = asset.installed && asset.state === 'installed';
                        const isError = asset.state === 'error';
                        const pct = Math.round(asset.progress_pct);
                        return (
                          <div
                            key={asset.id}
                            className="pipe-catalog-row"
                            role="listitem"
                            title={asset.description || asset.name}
                          >
                            <div className="pipe-catalog-info">
                              <span className="pipe-catalog-title">{asset.display_name}</span>
                              <span className="pipe-catalog-meta mono">
                                {formatModelSize(asset.size_bytes)}
                                {asset.default_sync ? ' · Recommended' : ''}
                              </span>
                            </div>
                            <div className="pipe-catalog-actions">
                              {isInstalled ? (
                                <>
                                  <span className="badge badge-ok pipe-catalog-badge">
                                    Installed
                                  </span>
                                  {activeMesh !== asset.name && onSelectFieldMesh && (
                                    <button
                                      type="button"
                                      className="btn btn-compact pipe-mini-btn"
                                      disabled={disabled || field3dBusy}
                                      onClick={() => void handleSelectField3d(asset.name)}
                                    >
                                      Use
                                    </button>
                                  )}
                                </>
                              ) : isDownloading ? (
                                <button
                                  type="button"
                                  className="btn btn-compact pipe-mini-btn pipe-catalog-progress-btn mono"
                                  disabled
                                >
                                  Downloading {pct}%
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="btn btn-compact pipe-mini-btn"
                                  disabled={disabled || field3dBusy || !onDownloadCatalogAsset}
                                  title={
                                    isError && asset.error
                                      ? `Retry download (${asset.error})`
                                      : `Download ${asset.display_name} (${formatModelSize(asset.size_bytes)})`
                                  }
                                  onClick={() => void handleDownloadCatalogField(asset)}
                                >
                                  {isError ? 'Retry' : 'Download'}
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  <div
                    className={`field-3d-status ${
                      effectiveStatusTone === 'fault'
                        ? 'text-fault'
                        : effectiveStatusTone === 'ok'
                          ? 'pipe-status-ok'
                          : 'text-muted'
                    }`}
                    role="status"
                    aria-live="polite"
                    title={statusLine}
                  >
                    {statusLine}
                  </div>
                </div>
              );
            })()}
          </div>

          {/* Robot Transport Card: talOS IPC vs NetworkTables 4.1 */}
          {isTalos ? (
            <div className="panel panel-tight" aria-label="talOS IPC status and settings">
              <div className="panel-header">
                <h3 className="panel-heading row-wrap">
                  {talos?.connected ? <IconWifi size={16} /> : <IconWifiOff size={16} />}
                  <span>talOS IPC</span>
                </h3>
                <StatusBadge
                  severity={talosBadge.severity}
                  label={talosBadge.label}
                />
              </div>

              {!talos && (
                <div className="alert-banner alert-banner-warn" role="alert">
                  <span className="alert-icon">
                    <IconAlertTriangle size={16} />
                  </span>
                  <p className="alert-detail">
                    Waiting for talOS IPC transport status from the vision node.
                  </p>
                </div>
              )}

              {talos && !talos.connected && (
                <div className="alert-banner alert-banner-fault" role="alert">
                  <span className="alert-icon">
                    <IconAlertTriangle size={16} />
                  </span>
                  <p className="alert-detail">
                    talOS IPC is offline — vision observations are not reaching{' '}
                    <code>pose_estimator</code>.
                  </p>
                </div>
              )}

              <dl className="diag-compact-list">
                <div className="diag-compact-row">
                  <dt>Node</dt>
                  <dd className="mono">{talos?.node_name || '—'}</dd>
                </div>
                <div className="diag-compact-row">
                  <dt>Mode</dt>
                  <dd>
                    {!talos
                      ? 'Waiting'
                      : !talos.connected
                        ? 'Offline'
                        : talos.sim_mode
                          ? 'Connected · Simulation IPC'
                          : 'Connected · Live IPC'}
                  </dd>
                </div>
                <div className="diag-compact-row">
                  <dt>Clock</dt>
                  <dd className="mono">Host Monotonic (shared IPC)</dd>
                </div>
                <div className="diag-compact-row">
                  <dt>Frames</dt>
                  <dd className="mono">
                    {talos
                      ? `${talos.frames_published} published · age ${formatTalosPublishAge(talos.last_publish_age_ms)}`
                      : '—'}
                  </dd>
                </div>
              </dl>

              {talos?.sim_mode && (
                <div className="field-group">
                  <span className="field-label">Simulation Inputs</span>
                  <div className="talos-sim-status">
                    <div className="row-between">
                      <span className="field-hint">Chassis Pose</span>
                      <StatusBadge
                        severity={talos.sim_pose_active ? 'ok' : 'warn'}
                        label={talos.sim_pose_active ? 'Active' : 'Waiting'}
                      />
                    </div>
                    <div className="row-between">
                      <span className="field-hint">MuJoCo Occlusion</span>
                      <StatusBadge
                        severity={talos.sim_occlusion_active ? 'ok' : 'neutral'}
                        label={talos.sim_occlusion_active ? 'Active' : 'Off'}
                      />
                    </div>
                  </div>
                </div>
              )}

              <div className="field-group">
                <span className="field-label">Published Topics</span>
                {talosTopics.length > 0 ? (
                  <ul className="talos-topic-list">
                    {talosTopics.map((topic) => (
                      <li key={topic} className="talos-topic-item mono">
                        {topic}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <span className="field-hint">No published topics reported.</span>
                )}
              </div>

              <div className="field-group">
                <label className="check-label" htmlFor={talosImuId}>
                  <input
                    id={talosImuId}
                    name="talos_use_imu_prior"
                    type="checkbox"
                    checked={Boolean(talos?.use_imu_prior)}
                    aria-describedby={talosImuHintId}
                    disabled={disabled || talosBusy || !onUpdateTalos}
                    onChange={(e) => void handleTalosImuToggle(e.target.checked)}
                  />
                  <span>Use IMU Heading Prior</span>
                </label>
                <span id={talosImuHintId} className="field-hint">
                  IMU yaw topic:{' '}
                  {talosImuTopic ? (
                    <code>{talosImuTopic}</code>
                  ) : (
                    'None configured'
                  )}
                  . Off by default (pure visual AprilTag pose).
                  {disabled ? ' Locked while Match Lock is active.' : ''}
                </span>
              </div>
            </div>
          ) : nt4 ? (
          <div className="panel panel-tight">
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

            {snapshot.replay_mode === true && (
              <div className="alert-banner alert-banner-warn" role="alert">
                <span className="alert-icon">
                  <IconAlertTriangle size={16} />
                </span>
                <p className="alert-detail">
                  Server is running in <code>--replay</code> mode; NT4 publishing is locked out unless started with <code>--replay-publish-nt</code>.
                </p>
              </div>
            )}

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

            <form
              onSubmit={(e) => void handleNt4Submit(e)}
              aria-label="NetworkTables 4.1 configuration"
              className="stack-sm"
            >
              <label className="check-label" htmlFor={ntEnabledId}>
                <input
                  id={ntEnabledId}
                  name="nt4_enabled"
                  type="checkbox"
                  checked={ntEnabled}
                  disabled={disabled || ntBusy}
                  onChange={(e) => setNtEnabled(e.target.checked)}
                />
                <span>Publish poses to roboRIO via NT4</span>
              </label>

              <div className="grid-2">
                <div className="field-group">
                  <label htmlFor={ntTeamId} className="field-label">
                    FRC Team #
                  </label>
                  <input
                    id={ntTeamId}
                    name="team_number"
                    type="number"
                    min={0}
                    max={MAX_FRC_TEAM_NUMBER}
                    className="field-input field-input-mono"
                    value={ntTeam}
                    disabled={disabled || ntBusy}
                    onChange={(e) => {
                      const nextTeam = e.target.value;
                      setNtTeam(nextTeam);
                      setNtHost((prev) =>
                        resolveNextNtHostOnTeamChange(nextTeam, prev, ntHostDirty),
                      );
                    }}
                  />
                </div>

                <div className="field-group">
                  <label htmlFor={ntPortId} className="field-label">
                    NT4 Port
                  </label>
                  <input
                    id={ntPortId}
                    name="server_port"
                    type="number"
                    min={MIN_TCP_PORT}
                    max={MAX_TCP_PORT}
                    className="field-input field-input-mono"
                    value={ntPort}
                    disabled={disabled || ntBusy}
                    onChange={(e) => setNtPort(e.target.value)}
                  />
                </div>
              </div>

              <div className="field-group">
                <div className="field-label-group">
                  <label htmlFor={ntPrefixId} className="field-label">
                    Table Prefix
                  </label>
                  <span className="field-hint mono">
                    Target:{' '}
                    <span
                      className={
                        !ntHost.trim() && Number(ntTeam) > MAX_FRC_TEAM_NUMBER
                          ? 'text-fault'
                          : undefined
                      }
                    >
                      {previewTeamIp(ntTeam, ntHost, ntPort)}
                    </span>
                  </span>
                </div>
                <input
                  id={ntPrefixId}
                  name="table_prefix"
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

              <div className="field-group">
                <label className="check-label" htmlFor={ntUseImuId}>
                  <input
                    id={ntUseImuId}
                    name="nt4_use_imu_prior"
                    type="checkbox"
                    checked={ntUseImuPrior}
                    aria-describedby={ntUseImuHintId}
                    disabled={disabled || ntBusy}
                    onChange={(e) => setNtUseImuPrior(e.target.checked)}
                  />
                  <span>Use robot IMU heading prior for pose estimation</span>
                </label>
                <span id={ntUseImuHintId} className="field-hint">
                  Off by default (pure visual AprilTag pose). Only enable when the
                  robot gyro is accurately zeroed and low-drift — a biased IMU
                  will bias estimated poses.
                </span>
              </div>

              {snapshot.demo_mode === true && (
                <div className="row-between">
                  <span className="field-label">Sim Pose</span>
                  <StatusBadge
                    severity={nt4.sim_pose_active ? 'ok' : 'neutral'}
                    label={
                      nt4.sim_pose_active
                        ? 'Robot NT4 Pose Active'
                        : 'Waiting / Scripted Orbit'
                    }
                  />
                </div>
              )}

              <details className="panel-disclosure">
                <summary>
                  <span>Advanced NT4 &amp; Sim Topics</span>
                </summary>
                <div className="panel-disclosure-body stack-sm">
                  <div className="field-group">
                    <div className="field-label-group">
                      <span className="field-label-group-lead">
                        <label htmlFor={ntHostId} className="field-label">
                          Server Host Override (optional)
                        </label>
                        <span
                          className="label-help-tip"
                          title="Leave blank to auto-resolve team IP (10.TE.AM.2)."
                          aria-label="Leave blank to auto-resolve team IP (10.TE.AM.2)."
                        >
                          ?
                        </span>
                      </span>
                    </div>
                    <input
                      id={ntHostId}
                      name="server_host"
                      type="text"
                      className="field-input field-input-mono"
                      value={ntHost}
                      placeholder={previewTeamIp(ntTeam, '', ntPort)}
                      aria-describedby={ntHostHintId}
                      disabled={disabled || ntBusy}
                      spellCheck={false}
                      autoCapitalize="none"
                      autoCorrect="off"
                      onChange={(e) => {
                        setNtHost(e.target.value);
                        setNtHostDirty(true);
                      }}
                    />
                    {(() => {
                      const hostHint = formatNt4ServerHostHint(ntTeam, ntHost);
                      return (
                        <span
                          id={ntHostHintId}
                          className={`field-hint nt4-host-hint${
                            hostHint.tone === 'warn'
                              ? ' text-warn'
                              : hostHint.tone === 'fault'
                                ? ' text-fault'
                                : ''
                          }`}
                        >
                          {hostHint.text}
                        </span>
                      );
                    })()}
                  </div>

                  <div className="field-group">
                    <div className="field-label-group">
                      <span className="field-label-group-lead">
                        <label htmlFor={ntGyroTopicId} className="field-label">
                          Gyro Rotation2d Topic (optional)
                        </label>
                        <span
                          className="label-help-tip"
                          title="Optional custom NT4 struct:Rotation2d topic when IMU heading prior is enabled (blank uses <prefix>/gyro_rotation2d)."
                          aria-label="Optional custom NT4 struct:Rotation2d topic when IMU heading prior is enabled (blank uses <prefix>/gyro_rotation2d)."
                        >
                          ?
                        </span>
                      </span>
                    </div>
                    <input
                      id={ntGyroTopicId}
                      name="gyro_rotation2d_topic"
                      type="text"
                      className="field-input field-input-mono"
                      value={ntGyroTopic}
                      placeholder={`${ntPrefix.trim() || '/vision'}/gyro_rotation2d`}
                      aria-describedby={ntGyroHintId}
                      disabled={disabled || ntBusy || !ntUseImuPrior}
                      spellCheck={false}
                      autoCapitalize="none"
                      autoCorrect="off"
                      onChange={(e) => {
                        setNtGyroTopic(e.target.value);
                        setNtGyroDirty(true);
                      }}
                    />
                    <span id={ntGyroHintId} className="field-hint">
                      {ntUseImuPrior ? (
                        <>
                          Custom <code>struct:Rotation2d</code> topic (blank uses{' '}
                          <code>{`${ntPrefix.trim() || '/vision'}/gyro_rotation2d`}</code>)
                        </>
                      ) : (
                        <>
                          Inactive while IMU heading prior is off (enable above to subscribe)
                        </>
                      )}
                    </span>
                  </div>

                  <div className="field-group">
                    <div className="field-label-group">
                      <span className="field-label-group-lead">
                        <label htmlFor={ntSimPoseTopicId} className="field-label">
                          Sim Robot Pose Topic (optional)
                        </label>
                        <span
                          className="label-help-tip"
                          title="NT4 struct:Pose3d / struct:Pose2d topic driving synthetic cameras in --sim / --demo mode (blank uses <prefix>/sim/robot_pose)."
                          aria-label="NT4 struct:Pose3d / struct:Pose2d topic driving synthetic cameras in --sim / --demo mode."
                        >
                          ?
                        </span>
                      </span>
                    </div>
                    <input
                      id={ntSimPoseTopicId}
                      name="sim_robot_pose_topic"
                      type="text"
                      className="field-input field-input-mono"
                      value={ntSimPoseTopic}
                      placeholder={DEFAULT_SIM_ROBOT_POSE_TOPIC}
                      aria-describedby={ntSimPoseHintId}
                      disabled={disabled || ntBusy}
                      spellCheck={false}
                      autoCapitalize="none"
                      autoCorrect="off"
                      onChange={(e) => {
                        setNtSimPoseTopic(e.target.value);
                        setNtSimPoseDirty(true);
                      }}
                    />
                    <span id={ntSimPoseHintId} className="field-hint">
                      <code>--sim</code> / <code>--demo</code> robot pose topic
                    </span>
                  </div>

                  <label className="check-label" htmlFor={ntDetJsonId}>
                    <input
                      id={ntDetJsonId}
                      name="nt4_publish_detections_json"
                      type="checkbox"
                      checked={ntPublishDetJson}
                      disabled={disabled || ntBusy}
                      onChange={(e) => setNtPublishDetJson(e.target.checked)}
                    />
                    <span>Publish raw detections JSON (debug, &le; 1 Hz)</span>
                    <span
                      className="label-help-tip"
                      title="Keep OFF during matches to save FMS radio bandwidth; Pose3d/Pose2d structs always publish at full rate."
                      aria-label="Keep OFF during matches to save FMS radio bandwidth; Pose3d/Pose2d structs always publish at full rate."
                    >
                      ?
                    </span>
                  </label>
                </div>
              </details>

              <div className="row-between field-hint mono">
                <span>Live: {nt4.resolved_address || '—'}</span>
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
          </div>
          ) : null}
        </div>
      </section>

      {/* Section 2: Fusion Thresholds & Configuration Backup */}
      <section
        id={`${headingId}-fusion`}
        className="stack-sm"
        role="tabpanel"
        aria-labelledby={fusionBackupHeadingId}
        hidden={section !== 'fusion'}
      >
        <h2 id={fusionBackupHeadingId} className="visually-hidden">
          2. Fusion Thresholds &amp; Configuration Backup
        </h2>

        <div className="setup-grid-2">
          {/* Multi-Camera Fusion Disagreement Limits */}
          <div className="panel panel-tight">
            <h3 className="panel-heading">Multi-Camera Fusion Disagreement Limits</h3>
            <form
              onSubmit={(e) => void handleFusionThresholdSubmit(e)}
              aria-label="Fusion disagreement limits"
              className="stack-sm"
            >
              <p className="field-hint">
                Alerts pit crew when two active cameras report robot poses farther apart than these position or heading limits.
              </p>
              <div className="grid-2">
                <div className="field-group">
                  <label htmlFor={threshMId} className="field-label">
                    Max Position (m)
                  </label>
                  <input
                    id={threshMId}
                    name="disagreement_threshold_m"
                    type="number"
                    step={DISAGREEMENT_STEP_M}
                    min={MIN_DISAGREEMENT_THRESHOLD_M}
                    max={MAX_DISAGREEMENT_THRESHOLD_M}
                    className="field-input field-input-mono"
                    value={threshM}
                    disabled={disabled || fusionBusy}
                    onChange={(e) => setThreshM(e.target.value)}
                  />
                </div>
                <div className="field-group">
                  <label htmlFor={threshDegId} className="field-label">
                    Max Heading (deg)
                  </label>
                  <input
                    id={threshDegId}
                    name="disagreement_threshold_deg"
                    type="number"
                    step={DISAGREEMENT_STEP_DEG}
                    min={MIN_DISAGREEMENT_THRESHOLD_DEG}
                    max={MAX_DISAGREEMENT_THRESHOLD_DEG}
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
          </div>

          {/* Configuration Backup & Hardware Actions */}
          <div className="panel panel-tight">
            <div className="panel-header">
              <h3 className="panel-heading">Configuration Backup &amp; Hardware</h3>
              <StatusBadge
                severity={snapshot.unsaved_changes ? 'warn' : 'ok'}
                label={snapshot.unsaved_changes ? 'Unsaved changes' : 'Saved'}
              />
            </div>
            <p className="field-hint">
              Persist live settings to the Mac mini disk, archive or restore full JSON backups between events, or trigger an immediate USB camera bus rescan.
            </p>
            <div className="setup-action-grid">
              <button
                type="button"
                className="btn btn-primary"
                disabled={disabled || saving || !snapshot.unsaved_changes}
                onClick={() => void onSaveConfig()}
              >
                <IconSave size={15} />
                <span>{saving ? 'Saving…' : 'Save to Mac mini'}</span>
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => void onExportConfig()}
              >
                <IconDownload size={15} />
                <span>Export JSON</span>
              </button>
              <button
                type="button"
                className="btn"
                disabled={disabled}
                onClick={onOpenImport}
              >
                <IconUpload size={15} />
                <span>Import JSON</span>
              </button>
              <button
                type="button"
                className="btn"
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
                <IconRefresh size={15} />
                <span>{rescanBusy ? 'Rescanning…' : 'Rescan USB Cameras'}</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: System Diagnostics (Read-Only) */}
      <section
        id={`${headingId}-diagnostics`}
        className="stack-sm"
        role="tabpanel"
        aria-labelledby={diagnosticsHeadingId}
        hidden={section !== 'diagnostics'}
      >
        <h2 id={diagnosticsHeadingId} className="visually-hidden">
          3. System Diagnostics (Read-Only)
        </h2>

        <div className="panel panel-tight">
          <dl className="diagnostics-grid">
            <div className="diag-item">
              <dt>Server Version</dt>
              <dd className="mono">{snapshot.version || '—'}</dd>
            </div>
            <div className="diag-item">
              <dt>Bundle ID</dt>
              <dd
                className="mono diag-wrap-value"
                title={snapshot.bundle_id || undefined}
              >
                {snapshot.bundle_id || '—'}
              </dd>
            </div>
            <div className="diag-item">
              <dt>Binary SHA-256</dt>
              <dd
                className="mono diag-wrap-value"
                title={binaryFullSha || undefined}
              >
                {binaryShortSha || '—'}
              </dd>
            </div>
            <div className="diag-item">
              <dt>Thermal State</dt>
              <dd>
                <StatusBadge
                  severity={thermalSev}
                  label={health.thermal_state}
                />
              </dd>
            </div>
            <div className="diag-item">
              <dt>GPU Acceleration</dt>
              <dd>
                <StatusBadge
                  severity={snapshot.gpu_available ? 'ok' : 'warn'}
                  label={
                    snapshot.gpu_available
                      ? 'Apple Metal GPU Available'
                      : 'CPU Fallback Only'
                  }
                />
              </dd>
            </div>
            <div className="diag-item">
              <dt>CPU / Memory</dt>
              <dd className="mono">
                {health.cpu_pct.toFixed(1)}% &middot; {health.memory_mb.toFixed(0)} MB
              </dd>
            </div>
            <div className="diag-item">
              <dt>Process CPU</dt>
              <dd className="mono">
                {typeof health.process_cpu_pct === 'number' &&
                Number.isFinite(health.process_cpu_pct)
                  ? `${health.process_cpu_pct.toFixed(1)}%`
                  : '—'}
              </dd>
            </div>
            <div className="diag-item">
              <dt>1m Load</dt>
              <dd className="mono">
                {typeof health.load_avg_1m === 'number' &&
                Number.isFinite(health.load_avg_1m)
                  ? health.load_avg_1m.toFixed(2)
                  : '—'}
              </dd>
            </div>
            <div className="diag-item">
              <dt>Dashboard Video</dt>
              <dd>
                {(() => {
                  const fmsActiveMode = resolveFmsStreamActiveMode(snapshot);
                  if (fmsActiveMode === 'shed') {
                    return (
                      <StatusBadge
                        className="fms-shed-badge"
                        severity="warn"
                        label="FMS Match — Video Paused (0 fps)"
                      />
                    );
                  }
                  if (fmsActiveMode === 'low_bw') {
                    return (
                      <StatusBadge
                        className="fms-shed-badge"
                        severity="warn"
                        label={`FMS Match — Low-BW (${FMS_LOW_BW_MAX_FPS} fps)`}
                      />
                    );
                  }
                  return <StatusBadge severity="ok" label="Active" />;
                })()}
              </dd>
            </div>
            <div className="diag-item">
              <dt>
                <label htmlFor={fmsPolicyId}>FMS Match Video</label>
              </dt>
              <dd>
                <select
                  id={fmsPolicyId}
                  name="fms_stream_policy"
                  className="field-select fms-policy-select"
                  aria-label="FMS Match Video policy"
                  value={normalizeFmsStreamPolicy(snapshot.fms_stream_policy)}
                  disabled={disabled || fmsPolicyBusy}
                  title={
                    disabled
                      ? 'Match Lock is ON — unlock to change FMS match video policy.'
                      : `Controls browser JPEG video during FMS-attached enabled matches (default Low-BW caps previews at ${FMS_LOW_BW_MAX_FPS} fps · ${FMS_LOW_BW_MAX_WIDTH_PX}px inside the 7.0 Mbps VH-109 radio limit). AprilTag detection and NT4 pose publishing always run at full rate.`
                  }
                  onChange={async (e) => {
                    const next = e.target.value;
                    if (!isValidFmsStreamPolicy(next) || !onSetFmsStreamPolicy) return;
                    setFmsPolicyBusy(true);
                    try {
                      await onSetFmsStreamPolicy(next);
                    } finally {
                      setFmsPolicyBusy(false);
                    }
                  }}
                >
                  <option value="low_bw">
                    {`Low-BW (${FMS_LOW_BW_MAX_FPS} fps · ${FMS_LOW_BW_MAX_WIDTH_PX}px)`}
                  </option>
                  <option value="shed">Pause Video (0 fps)</option>
                  <option value="normal">Full Stream</option>
                </select>
              </dd>
            </div>
            {(() => {
              const normFusion = snapshot.fusion
                ? normalizeFusionState(snapshot.fusion)
                : null;
              const fusionHz = normFusion?.fusion_hz ?? 0;
              const fusionComputeUs = normFusion?.fusion_compute_us ?? 0;
              const captureToFusionMs = normFusion?.capture_to_fusion_ms ?? 0;
              const showLatency =
                captureToFusionMs > 0 || (Boolean(normFusion?.valid) && fusionHz > 0);
              return (
                <>
                  <div
                    className="diag-item"
                    title={
                      fusionComputeUs > 0
                        ? `Event-driven fusion rate · compute ${fusionComputeUs.toFixed(0)} µs`
                        : 'Event-driven multi-camera fusion publish rate'
                    }
                  >
                    <dt>Fusion Rate</dt>
                    <dd className="mono">
                      {fusionHz > 0 ? `${fusionHz.toFixed(1)} Hz` : '—'}
                    </dd>
                  </div>
                  <div
                    className="diag-item"
                    title="Host latency from camera exposure midpoint to fused robot pose output"
                  >
                    <dt>Capture → Fusion</dt>
                    <dd className="mono">
                      {showLatency ? `${captureToFusionMs.toFixed(1)} ms` : '—'}
                    </dd>
                  </div>
                </>
              );
            })()}
            <div className="diag-item">
              <dt>OS / Process Uptime</dt>
              <dd className="mono row-wrap">
                <span>
                  {formatDuration(health.os_uptime_s)} /{' '}
                  {formatDuration(health.process_uptime_s)}
                </span>
                {health.rebooted_recently && (
                  health.os_uptime_s < RECENT_OS_REBOOT_THRESHOLD_S ? (
                    <StatusBadge severity="fault" label="RECENT REBOOT" />
                  ) : (
                    <StatusBadge severity="warn" label="SERVICE RESTARTED" />
                  )
                )}
              </dd>
            </div>
            {isTalos ? (
              <>
                <div className="diag-item">
                  <dt>Robot Transport</dt>
                  <dd className="mono diag-wrap-value">
                    talOS IPC{talos?.node_name ? ` (${talos.node_name})` : ''}
                  </dd>
                </div>
                <div className="diag-item">
                  <dt>Transport Clock</dt>
                  <dd className="mono">Host Monotonic</dd>
                </div>
              </>
            ) : (
              <>
                <div className="diag-item">
                  <dt>NT4 Resolved Address</dt>
                  <dd className="mono diag-wrap-value">
                    {nt4?.resolved_address || '—'}
                  </dd>
                </div>
                <div className="diag-item">
                  <dt>NT4 Clock Sync</dt>
                  <dd className="mono">{nt4ClockSyncLabel}</dd>
                </div>
              </>
            )}
            <div className="diag-item">
              <dt>Camera Clock Domain</dt>
              <dd className="mono">
                {clock.clock_domain} &middot; spread {clock.spread_ms.toFixed(1)} ms
              </dd>
            </div>
            <div className="diag-item diag-item-wide">
              <dt>Config Path</dt>
              <dd
                className="mono diag-wrap-value"
                title={snapshot.config_path || undefined}
              >
                {snapshot.config_path || '—'}
              </dd>
            </div>
            <div className="diag-item diag-item-wide">
              <dt>Field Layout SHA-256</dt>
              <dd
                className="mono diag-wrap-value"
                title={fieldFullSha || undefined}
              >
                {fieldFullSha || '—'}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Section 4: Testing & Simulation (Quarantined at bottom) */}
      <section
        id={`${headingId}-testing`}
        className="stack-sm"
        role="tabpanel"
        aria-labelledby={testingHeadingId}
        hidden={section !== 'testing'}
      >
        <h2 id={testingHeadingId} className="visually-hidden">
          4. Testing &amp; Simulation
        </h2>

        <div className="panel panel-tight panel-testing-quarantine">
          <div className="panel-header">
            <h3 className="panel-heading row-wrap">
              <IconAlertTriangle size={17} />
              <span>Testing &amp; Simulation (Non-Competition Tools)</span>
            </h3>
            <StatusBadge
              severity={
                transportMode === 'replay' || activeFault !== 'none'
                  ? 'warn'
                  : 'neutral'
              }
              label={
                transportMode === 'replay'
                  ? 'REPLAY ACTIVE'
                  : activeFault !== 'none'
                    ? 'FAULT ACTIVE'
                    : 'Standby'
              }
            />
          </div>

          <p className="field-hint">
            Isolated pit-testing and offline browser simulation controls. Never enable Recorded Replay or fault injection during competition matches.
          </p>

          {/* Data Source Mode (moved out of global header) */}
          <div className="field-group">
            <span className="field-label">Data Source Mode</span>
            <span className="field-hint">
              Switch between the live Mac mini vision server and the built-in offline Recorded Replay browser simulator.
            </span>
            <div className="row-wrap">
              <div
                className="segmented-toggle"
                role="group"
                aria-label="Data source mode"
              >
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={transportMode === 'live'}
                  onClick={() => onSwitchTransport('live')}
                >
                  Live Server
                </button>
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={transportMode === 'replay'}
                  onClick={() => onSwitchTransport('replay')}
                >
                  Recorded Replay
                </button>
              </div>
            </div>
          </div>

          {/* Fault Scenario Injector inside collapsed-by-default native <details> */}
          <details className="testing-disclosure">
            <summary className="testing-disclosure-summary">
              Fault Scenario Injector (Demo / Replay Only)
            </summary>

            <div className="testing-disclosure-body stack-sm">
              {!showFaultTester ? (
                <p className="field-hint">
                  Fault injection is unavailable on live non-demo servers. Start the Mac mini server with{' '}
                  <code>--demo</code> or switch Data Source Mode above to{' '}
                  <strong>Recorded Replay</strong> to test fault handling.
                </p>
              ) : (
                <>
                  <div className="field-group">
                    <label htmlFor={faultSelectId} className="field-label">
                      Injected Fault Scenario
                    </label>
                    <select
                      id={faultSelectId}
                      className={`field-select ${
                        activeFault !== 'none' ? 'fault-active-select' : ''
                      }`}
                      value={activeFault}
                      disabled={disabled}
                      onChange={(e) =>
                        void onTriggerFault(e.target.value as FaultScenarioId)
                      }
                    >
                      {FAULT_SCENARIOS.map((sc) => (
                        <option key={sc.id} value={sc.id}>
                          {sc.label}
                        </option>
                      ))}
                    </select>
                    {activeFaultDescriptor && (
                      <span className="field-hint">
                        {activeFaultDescriptor.description}
                      </span>
                    )}
                  </div>

                  {disabled && (
                    <span className="field-hint">
                      Match Lock is active — unlock Match Lock before triggering or clearing simulated faults.
                    </span>
                  )}

                  {activeFault !== 'none' && (
                    <div className="row-wrap">
                      <button
                        type="button"
                        className="btn btn-danger"
                        disabled={disabled}
                        onClick={() => void onTriggerFault('none')}
                      >
                        Clear Active Fault
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
          </details>
        </div>
      </section>
    </section>
  );
});
