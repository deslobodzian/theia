import {
  memo,
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from 'react';
import {
  DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
  DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
  DEFAULT_COLOR_BLOB_MIN_AREA_PX,
  DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
  DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
  DEFAULT_ML_CONFIDENCE_THRESHOLD,
  DEFAULT_ML_INPUT_HEIGHT_PX,
  DEFAULT_ML_INPUT_WIDTH_PX,
  DEFAULT_ML_MAX_DETECTIONS,
  DEFAULT_ML_NMS_IOU_THRESHOLD,
  MAX_ASYNC_MAX_RESULT_AGE_MS,
  MAX_BYTE_CHANNEL,
  MAX_COLOR_BLOB_DECIMATE,
  MAX_COLOR_BLOB_DETECTIONS,
  MAX_HIGH_AMBIGUITY_WARN,
  MAX_HSV_HUE_DEG,
  MAX_MAX_REPROJ_ERROR_PX,
  MAX_MAX_TAG_RANGE_M,
  MAX_ML_DETECTIONS,
  MAX_ML_INPUT_DIMENSION_PX,
  MAX_SINGLE_TAG_AMBIGUITY,
  MAX_SINGLE_TAG_TRUST_SCALE,
  MAX_STAGE_TARGET_FPS,
  MIN_ASYNC_MAX_RESULT_AGE_MS,
  MIN_BYTE_CHANNEL,
  MIN_COLOR_BLOB_DECIMATE,
  MIN_HIGH_AMBIGUITY_WARN,
  MIN_HSV_HUE_DEG,
  MIN_MAX_REPROJ_ERROR_PX,
  MIN_MAX_TAG_RANGE_M,
  MIN_ML_INPUT_DIMENSION_PX,
  MIN_SINGLE_TAG_AMBIGUITY,
  MIN_SINGLE_TAG_TRUST_SCALE,
  MIN_STAGE_TARGET_FPS,
  pipelineNeedsColorFrames,
  type CameraConfigPatch,
  type CameraState,
  type CatalogAssetStatus,
  type CatalogDownloadResponse,
  type ColorBlobSpace,
  type MlCapabilities,
  type MlModelUploadResponse,
  type PipelineStageKind,
  type PipelineStageSpec,
  type StageExecutionMode,
  type StageExecutionTelemetry,
} from '../types';
import {UnsavedChangesBanner} from './CameraFaultBanners';
import {IconFolder, IconRefresh, IconTrash, IconUpload} from './Icons';
import {
  applyCatalogModelToStages,
  buildPresetStages,
  clearAprilTagPoseOverrides,
  clonePipelineStages,
  COLOR_SPACE_OPTIONS,
  COMPUTE_UNIT_OPTIONS,
  createStageByKind,
  CUSTOM_MODEL_OPTION_VALUE,
  DEFAULT_HSV_S_MIN,
  DEFAULT_HSV_V_MIN,
  DEFAULT_LUMA_MIN,
  DEPTH_PREVIEW_RESOLUTION_OPTIONS,
  editLabelsDraftText,
  EXECUTION_MODE_OPTIONS,
  filterModelsForRuntime,
  formatModelSize,
  formatStageTelemetry,
  getStageKindLabel,
  ML_DEPTH_OUTPUT_FORMAT_OPTIONS,
  ML_OBJECT_OUTPUT_FORMAT_OPTIONS,
  ML_RESIZE_MODE_OPTIONS,
  parseLabelsCsv,
  PIPELINE_PRESETS,
  readBooleanConfig,
  readNumberConfig,
  readStringArrayConfig,
  readStringConfig,
  readTripletConfig,
  resolveAvailableRuntimes,
  resolveEffectiveAprilTagPoseConfig,
  resolveSelectedModelOption,
  runModelFileUpload,
  runModelFolderUpload,
  STAGE_KIND_OPTIONS,
  stagesEqual,
  syncLabelsDraftText,
  validatePipelineStages,
  type PipelinePresetId,
  type UploadStatusState,
} from './pipelineHelpers';

export {
  applyCatalogModelToStages,
  buildPresetStages,
  clearAprilTagPoseOverrides,
  clonePipelineStages,
  createStageByKind,
  editLabelsDraftText,
  parseLabelsCsv,
  PIPELINE_PRESETS,
  resolveEffectiveAprilTagPoseConfig,
  resolveSelectedModelOption,
  runModelFileUpload,
  runModelFolderUpload,
  syncLabelsDraftText,
  validatePipelineStages,
  type PipelinePresetId,
} from './pipelineHelpers';

interface PipelinesTabProps {
  camera: CameraState;
  mlCapabilities?: MlCapabilities;
  assetCatalog?: readonly CatalogAssetStatus[];
  disabled: boolean;
  unsavedChanges: boolean;
  saving: boolean;
  onUpdateConfig: (patch: CameraConfigPatch) => Promise<boolean | void>;
  onSaveConfig: () => Promise<void>;
  onRefreshModels: () => Promise<MlCapabilities | null>;
  onUploadModel: (file: File) => Promise<MlModelUploadResponse | null>;
  onDownloadCatalogAsset?: (id: string) => Promise<CatalogDownloadResponse | null>;
  onSyncDefaultCatalogAssets?: () => Promise<CatalogDownloadResponse | null>;
  getLastError?: () => string | null;
}

const DEFAULT_NORM_MEAN: readonly [number, number, number] = [0, 0, 0];
const DEFAULT_NORM_STD: readonly [number, number, number] = [1, 1, 1];
const MODEL_FILE_ACCEPT = '.mlmodel,.onnx,.zip';
const DIRECTORY_PICKER_INPUT_ATTRS: Record<string, string> = {
  webkitdirectory: '',
  directory: '',
};
const MIN_NORM_STD = 0.0001;

interface LabelsCsvInputProps {
  id: string;
  labels: readonly string[];
  resetKey: string;
  disabled: boolean;
  onChangeLabels: (labels: string[]) => void;
}

function LabelsCsvInput({
  id,
  labels,
  resetKey,
  disabled,
  onChangeLabels,
}: LabelsCsvInputProps) {
  const [text, setText] = useState(() => labels.join(', '));
  const lastEmittedJsonRef = useRef<string>(JSON.stringify(labels));
  const prevResetKeyRef = useRef<string>(resetKey);

  useEffect(() => {
    const forceReset = prevResetKeyRef.current !== resetKey;
    prevResetKeyRef.current = resetKey;
    const synced = syncLabelsDraftText(
      text,
      lastEmittedJsonRef.current,
      labels,
      forceReset,
    );
    lastEmittedJsonRef.current = synced.emittedJson;
    if (synced.text !== text) {
      setText(synced.text);
    }
  }, [labels, resetKey, text]);

  return (
    <input
      id={id}
      type="text"
      className="field-input field-input-mono"
      value={text}
      placeholder="gamepiece, robot"
      autoCorrect="off"
      autoCapitalize="none"
      spellCheck={false}
      disabled={disabled}
      onChange={(e) => {
        const edited = editLabelsDraftText(e.target.value);
        setText(edited.text);
        lastEmittedJsonRef.current = edited.emittedJson;
        onChangeLabels(edited.labels);
      }}
      onBlur={() => {
        const cleaned = parseLabelsCsv(text);
        const formatted = cleaned.join(', ');
        lastEmittedJsonRef.current = JSON.stringify(cleaned);
        setText(formatted);
      }}
    />
  );
}

function parseFiniteInput(raw: string, fallback: number): number {
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : fallback;
}

function parseIntInput(raw: string, fallback: number): number {
  const n = parseFiniteInput(raw, fallback);
  return Math.trunc(n);
}

interface StageNormalizationFieldsProps {
  idPrefix: string;
  config: Record<string, unknown>;
  disabled: boolean;
  onPatchConfig: (patch: Record<string, unknown>) => void;
}

function StageNormalizationFields({
  idPrefix,
  config,
  disabled,
  onPatchConfig,
}: StageNormalizationFieldsProps) {
  const inputName = readStringConfig(config, 'input_name', '');
  const outputName = readStringConfig(config, 'output_name', '');
  const normMean = readTripletConfig(config, 'norm_mean', DEFAULT_NORM_MEAN);
  const normStd = readTripletConfig(config, 'norm_std', DEFAULT_NORM_STD);
  const bgrInput = readBooleanConfig(config, 'bgr_input', false);

  const updateTriplet = (
    key: 'norm_mean' | 'norm_std',
    current: [number, number, number],
    channelIdx: 0 | 1 | 2,
    raw: string,
  ) => {
    const next: [number, number, number] = [...current];
    next[channelIdx] = parseFiniteInput(raw, current[channelIdx]);
    onPatchConfig({[key]: next});
  };

  return (
    <details className="panel-disclosure pipe-advanced-disclosure">
      <summary>
        <span>Advanced Normalization &amp; Tensor Names</span>
      </summary>
      <div className="panel-disclosure-body stack-sm">
        <div className="grid-2">
          <div className="field-group">
            <label htmlFor={`${idPrefix}-in-name`} className="field-label">
              Input Tensor Name
            </label>
            <input
              id={`${idPrefix}-in-name`}
              type="text"
              className="field-input field-input-mono"
              value={inputName}
              placeholder="auto"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              disabled={disabled}
              onChange={(e) => onPatchConfig({input_name: e.target.value})}
            />
          </div>
          <div className="field-group">
            <label htmlFor={`${idPrefix}-out-name`} className="field-label">
              Output Tensor Name
            </label>
            <input
              id={`${idPrefix}-out-name`}
              type="text"
              className="field-input field-input-mono"
              value={outputName}
              placeholder="auto"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              disabled={disabled}
              onChange={(e) => onPatchConfig({output_name: e.target.value})}
            />
          </div>
        </div>

        <div className="grid-3">
          {(['R', 'G', 'B'] as const).map((ch, idx) => (
            <div key={`mean-${ch}`} className="field-group">
              <label htmlFor={`${idPrefix}-mean-${ch}`} className="field-label">
                Mean {ch}
              </label>
              <input
                id={`${idPrefix}-mean-${ch}`}
                type="number"
                step="any"
                className="field-input field-input-mono"
                value={normMean[idx]}
                disabled={disabled}
                onChange={(e) =>
                  updateTriplet('norm_mean', normMean, idx as 0 | 1 | 2, e.target.value)
                }
              />
            </div>
          ))}
        </div>

        <div className="grid-3">
          {(['R', 'G', 'B'] as const).map((ch, idx) => (
            <div key={`std-${ch}`} className="field-group">
              <label htmlFor={`${idPrefix}-std-${ch}`} className="field-label">
                Std {ch}
              </label>
              <input
                id={`${idPrefix}-std-${ch}`}
                type="number"
                step="any"
                min={MIN_NORM_STD}
                className="field-input field-input-mono"
                value={normStd[idx]}
                disabled={disabled}
                onChange={(e) =>
                  updateTriplet('norm_std', normStd, idx as 0 | 1 | 2, e.target.value)
                }
              />
            </div>
          ))}
        </div>

        <label className="check-label" htmlFor={`${idPrefix}-bgr`}>
          <input
            id={`${idPrefix}-bgr`}
            type="checkbox"
            checked={bgrInput}
            disabled={disabled}
            onChange={(e) => onPatchConfig({bgr_input: e.target.checked})}
          />
          <span>BGR Input Channel Order</span>
        </label>
      </div>
    </details>
  );
}

export const PipelinesTab = memo(function PipelinesTab({
  camera,
  mlCapabilities,
  assetCatalog,
  disabled,
  unsavedChanges,
  saving,
  onUpdateConfig,
  onSaveConfig,
  onRefreshModels,
  onUploadModel,
  onDownloadCatalogAsset,
  onSyncDefaultCatalogAssets,
  getLastError,
}: PipelinesTabProps) {
  const baseId = useId();
  const serverStages = clonePipelineStages(camera.pipeline_stages);
  const serverStagesJson = JSON.stringify(serverStages);

  const [draftStages, setDraftStages] = useState<PipelineStageSpec[]>(() => serverStages);
  const [draftResetVersion, setDraftResetVersion] = useState(0);
  const [busy, setBusy] = useState(false);
  const [modelsBusy, setModelsBusy] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<UploadStatusState>({
    tone: 'neutral',
    text: '',
  });
  const [applyFeedback, setApplyFeedback] = useState<{
    tone: 'neutral' | 'ok' | 'fault';
    text: string;
  } | null>(null);

  const prevCameraKeyRef = useRef<string>(camera.stable_key);
  const prevServerJsonRef = useRef<string>(serverStagesJson);
  const justAppliedRef = useRef<boolean>(false);

  // Sync draft when switching cameras, after an accepted Apply, or when server updates while clean.
  useEffect(() => {
    const camChanged = prevCameraKeyRef.current !== camera.stable_key;
    const serverChanged = prevServerJsonRef.current !== serverStagesJson;
    if (camChanged) {
      prevCameraKeyRef.current = camera.stable_key;
      prevServerJsonRef.current = serverStagesJson;
      justAppliedRef.current = false;
      setDraftStages(clonePipelineStages(camera.pipeline_stages));
      setDraftResetVersion((v) => v + 1);
      setApplyFeedback(null);
      return;
    }
    if (serverChanged) {
      const wasClean =
        justAppliedRef.current ||
        JSON.stringify(draftStages) === prevServerJsonRef.current;
      prevServerJsonRef.current = serverStagesJson;
      justAppliedRef.current = false;
      if (wasClean) {
        setDraftStages(clonePipelineStages(camera.pipeline_stages));
        setDraftResetVersion((v) => v + 1);
      }
    }
  }, [camera.stable_key, camera.pipeline_stages, serverStagesJson, draftStages]);

  const isDirty = !stagesEqual(draftStages, serverStages);
  const validation = validatePipelineStages(draftStages);
  const runtimes = resolveAvailableRuntimes(mlCapabilities);
  const discoveredModels = mlCapabilities?.models ?? [];
  const catalogModels = (assetCatalog ?? []).filter((a) => a.target_dir === 'models');
  const installedCatalogModelCount = catalogModels.filter((a) => a.installed).length;
  const missingDefaultModels = catalogModels.filter((a) => a.default_sync && !a.installed);
  const anyCatalogDownloading = catalogModels.some((a) => a.state === 'downloading');
  const catalogModelError = catalogModels.find((a) => a.state === 'error' && a.error);
  const needsColor = pipelineNeedsColorFrames(draftStages);
  const enabledCount = draftStages.filter((s) => s.enabled).length;
  const latestResult = camera.latest_result;
  const telemetryByStageId = new Map<string, StageExecutionTelemetry>();
  for (const t of latestResult?.stage_results ?? []) {
    telemetryByStageId.set(t.stage_id, t);
  }

  function updateStage(index: number, updater: (stage: PipelineStageSpec) => PipelineStageSpec) {
    setApplyFeedback(null);
    setDraftStages((prev) =>
      prev.map((stage, i) => (i === index ? updater(stage) : stage)),
    );
  }

  function patchStageConfig(index: number, patch: Record<string, unknown>) {
    updateStage(index, (stage) => ({
      ...stage,
      config: {...stage.config, ...patch},
    }));
  }

  function handleMoveStage(index: number, delta: -1 | 1) {
    const target = index + delta;
    if (target < 0 || target >= draftStages.length) return;
    setApplyFeedback(null);
    setDraftStages((prev) => {
      const next = [...prev];
      const [item] = next.splice(index, 1);
      next.splice(target, 0, item);
      return next;
    });
    setDraftResetVersion((v) => v + 1);
  }

  function handleRemoveStage(index: number) {
    setApplyFeedback(null);
    setDraftStages((prev) => prev.filter((_, i) => i !== index));
    setDraftResetVersion((v) => v + 1);
  }

  function handleAddStage(kind: PipelineStageKind) {
    setApplyFeedback(null);
    setDraftStages((prev) => [...prev, createStageByKind(kind, prev, mlCapabilities)]);
  }

  function handleApplyPreset(presetId: PipelinePresetId) {
    setApplyFeedback(null);
    setDraftStages((prev) => buildPresetStages(presetId, mlCapabilities, prev));
    setDraftResetVersion((v) => v + 1);
  }

  function handleResetDraft() {
    setApplyFeedback(null);
    setDraftStages(clonePipelineStages(camera.pipeline_stages));
    setDraftResetVersion((v) => v + 1);
  }

  async function handleRefreshModelsClick() {
    if (modelsBusy) return;
    setModelsBusy(true);
    setUploadStatus({tone: 'neutral', text: 'Refreshing models…'});
    try {
      const caps = await onRefreshModels();
      if (caps) {
        setUploadStatus({
          tone: 'ok',
          text: `Loaded ${caps.models.length} ${caps.models.length === 1 ? 'model' : 'models'} from server.`,
        });
      } else {
        setUploadStatus({
          tone: 'fault',
          text: getLastError?.() || 'Failed to refresh models.',
        });
      }
    } finally {
      setModelsBusy(false);
    }
  }

  function makeUploadCallbacks(targetStageIndex?: number) {
    return {
      onUploadModel,
      onRefreshModels,
      onStatus: setUploadStatus,
      onSelectModel:
        targetStageIndex !== undefined
          ? (patch: {model_path: string; runtime?: string}) =>
              patchStageConfig(targetStageIndex, patch)
          : undefined,
      getLastError,
    };
  }

  async function handleModelFileChange(
    ev: ChangeEvent<HTMLInputElement>,
    targetStageIndex?: number,
  ) {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    if (!file || disabled || modelsBusy) return;
    setModelsBusy(true);
    try {
      await runModelFileUpload(file, makeUploadCallbacks(targetStageIndex));
    } finally {
      setModelsBusy(false);
    }
  }

  async function handleModelFolderChange(
    ev: ChangeEvent<HTMLInputElement>,
    targetStageIndex?: number,
  ) {
    const files = ev.target.files ? Array.from(ev.target.files) : [];
    ev.target.value = '';
    if (files.length === 0 || disabled || modelsBusy) return;
    setModelsBusy(true);
    try {
      await runModelFolderUpload(files, makeUploadCallbacks(targetStageIndex));
    } finally {
      setModelsBusy(false);
    }
  }

  async function handleCatalogDownload(asset: CatalogAssetStatus) {
    if (disabled || modelsBusy || !onDownloadCatalogAsset) return;
    setModelsBusy(true);
    setUploadStatus({tone: 'neutral', text: `Starting download: ${asset.display_name}…`});
    try {
      const res = await onDownloadCatalogAsset(asset.id);
      if (res) {
        const updated = res.asset ?? res.assets.find((a) => a.id === asset.id);
        if (updated?.state === 'error') {
          setUploadStatus({
            tone: 'fault',
            text: updated.error || `Download failed for ${asset.display_name}.`,
          });
        } else if (updated?.installed) {
          setUploadStatus({
            tone: 'ok',
            text: `Installed ${asset.display_name} (${formatModelSize(asset.size_bytes)}).`,
          });
        } else {
          setUploadStatus({
            tone: 'ok',
            text: `Downloading ${asset.display_name} (SHA-256 verified)…`,
          });
        }
      } else {
        setUploadStatus({
          tone: 'fault',
          text: getLastError?.() || `Download failed for ${asset.display_name} (check connectivity).`,
        });
      }
    } finally {
      setModelsBusy(false);
    }
  }

  async function handleSyncRecommendedModels() {
    if (disabled || modelsBusy || !onSyncDefaultCatalogAssets) return;
    setModelsBusy(true);
    setUploadStatus({tone: 'neutral', text: 'Syncing recommended models…'});
    try {
      const res = await onSyncDefaultCatalogAssets();
      if (res) {
        setUploadStatus({
          tone: 'ok',
          text: res.accepted
            ? 'Syncing recommended catalog assets (SHA-256 verified)…'
            : 'Recommended catalog assets are already installed.',
        });
      } else {
        setUploadStatus({
          tone: 'fault',
          text: getLastError?.() || 'Failed syncing recommended models (offline or Match Locked).',
        });
      }
    } finally {
      setModelsBusy(false);
    }
  }

  function handleUseCatalogModel(asset: CatalogAssetStatus) {
    if (disabled || busy) return;
    const targetKind: PipelineStageKind =
      asset.kind === 'ml_depth' || asset.kind === 'ml_object' ? asset.kind : 'ml_depth';
    setApplyFeedback(null);
    setDraftStages((prev) => applyCatalogModelToStages(prev, asset, mlCapabilities).stages);
    setUploadStatus({
      tone: 'ok',
      text: `Loaded ${asset.display_name} into ${targetKind} draft — click Apply Pipeline.`,
    });
  }

  async function handleSubmitPipeline(ev: FormEvent) {
    ev.preventDefault();
    if (disabled || busy) return;
    if (!validation.valid) {
      setApplyFeedback({
        tone: 'fault',
        text: validation.error || 'Fix validation errors before applying.',
      });
      return;
    }
    setBusy(true);
    setApplyFeedback(null);
    try {
      const payload = draftStages.map((s) => ({
        ...s,
        id: s.id.trim(),
      }));
      const ok = await onUpdateConfig({pipeline_stages: payload});
      if (ok !== false) {
        justAppliedRef.current = true;
        setApplyFeedback({
          tone: 'ok',
          text: `Applied ${payload.filter((s) => s.enabled).length} enabled stage(s).`,
        });
      } else {
        setApplyFeedback({
          tone: 'fault',
          text: getLastError?.() || 'Server rejected pipeline configuration.',
        });
      }
    } finally {
      setBusy(false);
    }
  }

  // Determine calm fixed-slot footer message without shifting buttons
  let footerTone: 'neutral' | 'ok' | 'warn' | 'fault' = 'neutral';
  let footerMessage = `Pipeline active · ${enabledCount} enabled ${enabledCount === 1 ? 'stage' : 'stages'}`;
  if (busy) {
    footerTone = 'neutral';
    footerMessage = 'Applying pipeline stages atomically…';
  } else if (!validation.valid && validation.error) {
    footerTone = 'fault';
    footerMessage = validation.error;
  } else if (applyFeedback?.tone === 'fault') {
    footerTone = 'fault';
    footerMessage = applyFeedback.text;
  } else if (isDirty) {
    footerTone = 'warn';
    footerMessage = `Draft modified (${enabledCount} enabled) — click Apply Pipeline to activate.`;
  } else if (applyFeedback?.tone === 'ok') {
    footerTone = 'ok';
    footerMessage = applyFeedback.text;
  }

  return (
    <form
      className="tabpanel-inner pipe-form"
      aria-label={`Pipeline stages for ${camera.name}`}
      noValidate
      onSubmit={(e) => void handleSubmitPipeline(e)}
    >
      <UnsavedChangesBanner
        unsaved={unsavedChanges}
        disabled={disabled}
        saving={saving}
        onSave={onSaveConfig}
        context="Save to Mac mini after editing pipelines so stages persist across power cycles."
      />

      {/* Single-capture architecture notice */}
      <div className="pipe-capture-notice" role="note">
        <span className="pipe-capture-notice-title">Single-Capture Shared Frame</span>
        <p className="field-hint">
          All enabled stages share one camera exposure and hardware timestamp (
          <code className="mono">capture_ns</code>).
          {needsColor
            ? ' Color capture (BGRA8) is auto-negotiated for ML/depth/color while AprilTag derives luma from the exact same frame.'
            : ' Grayscale capture is used when only AprilTag is enabled; adding ML/depth/color auto-switches to shared color capture.'}
        </p>
      </div>

      {/* Quick 1-click Pipeline Presets */}
      <fieldset className="fieldset-box">
        <legend>Quick Pipeline Presets</legend>
        <div className="pipe-preset-grid" role="group" aria-label="Quick pipeline presets">
          {PIPELINE_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="btn btn-compact pipe-preset-btn"
              disabled={disabled || busy}
              title={preset.shortDesc}
              onClick={() => handleApplyPreset(preset.id)}
            >
              <span className="pipe-preset-title">{preset.label}</span>
              <span className="pipe-preset-sub">{preset.shortDesc}</span>
            </button>
          ))}
        </div>
      </fieldset>

      {/* Shared Model Store & Runtime Capabilities */}
      <fieldset className="fieldset-box">
        <legend>ML Runtimes &amp; Model Store</legend>
        <div className="pipe-runtime-strip" aria-label="Available ML runtimes">
          {runtimes.map((rt) => (
            <span
              key={rt.runtime}
              className={`badge ${rt.available ? 'badge-ok' : 'badge-neutral'} pipe-runtime-badge`}
              title={rt.status_note}
            >
              <span className="badge-indicator" aria-hidden="true">
                <span
                  className={`status-dot ${rt.available ? 'status-dot-ok' : 'status-dot-neutral'}`}
                />
              </span>
              <span className="badge-label">
                {rt.display_name} {rt.available ? 'Ready' : 'Planned'}
              </span>
            </span>
          ))}
        </div>

        <div className="pipe-model-store-bar">
          <label
            className="file-picker-btn pipe-store-picker"
            htmlFor={`${baseId}-store-upload`}
            title="Upload a .mlmodel, .onnx, .mlpackage.zip, or .mlmodelc.zip file"
          >
            <IconUpload size={14} />
            <span>Upload File / Zip</span>
            <input
              id={`${baseId}-store-upload`}
              type="file"
              accept={MODEL_FILE_ACCEPT}
              disabled={disabled || modelsBusy}
              onChange={(e) => void handleModelFileChange(e)}
            />
          </label>
          <label
            className="file-picker-btn pipe-store-picker"
            htmlFor={`${baseId}-store-folder-upload`}
            title="Select a macOS .mlpackage or .mlmodelc folder directly (auto-zipped before upload)"
          >
            <IconFolder size={14} />
            <span>Upload .mlpackage Folder</span>
            <input
              id={`${baseId}-store-folder-upload`}
              type="file"
              multiple
              {...DIRECTORY_PICKER_INPUT_ATTRS}
              disabled={disabled || modelsBusy}
              onChange={(e) => void handleModelFolderChange(e)}
            />
          </label>
          <button
            type="button"
            className="btn btn-compact"
            disabled={modelsBusy}
            onClick={() => void handleRefreshModelsClick()}
          >
            <IconRefresh size={14} />
            <span>Refresh Models</span>
          </button>
          {missingDefaultModels.length > 0 && onSyncDefaultCatalogAssets && (
            <button
              type="button"
              className="btn btn-compact"
              disabled={disabled || modelsBusy || anyCatalogDownloading}
              title="Download all recommended SHA-256 verified models"
              onClick={() => void handleSyncRecommendedModels()}
            >
              <span>
                {anyCatalogDownloading ? 'Syncing…' : 'Sync Recommended'}
              </span>
            </button>
          )}
          <span
            className="field-hint mono pipe-models-count"
            title={mlCapabilities?.models_dir || 'Server models directory'}
          >
            {discoveredModels.length} {discoveredModels.length === 1 ? 'model' : 'models'}
          </span>
        </div>

        {/* Fixed-height status line for upload/refresh/catalog download feedback (zero layout shift) */}
        {(() => {
          const effectiveTone =
            uploadStatus.text
              ? uploadStatus.tone
              : catalogModelError
                ? 'fault'
                : 'neutral';
          const statusLineText =
            uploadStatus.text ||
            (catalogModelError
              ? `${catalogModelError.display_name}: ${catalogModelError.error}`
              : mlCapabilities?.models_dir
                ? `Accepts .mlpackage/.mlmodelc folders or .mlmodel/.onnx/.zip · ${mlCapabilities.models_dir}`
                : 'Accepts .mlpackage/.mlmodelc folders or .mlmodel, .onnx, .mlpackage.zip, .mlmodelc.zip');
          return (
            <div
              className={`pipe-upload-status ${
                effectiveTone === 'fault'
                  ? 'text-fault'
                  : effectiveTone === 'ok'
                    ? 'pipe-status-ok'
                    : 'text-muted'
              }`}
              role="status"
              aria-live="polite"
              title={statusLineText}
            >
              {statusLineText}
            </div>
          );
        })()}

        {catalogModels.length > 0 && (
          <details className="panel-disclosure pipe-catalog-disclosure">
            <summary>
              <span>
                Downloadable Models ({installedCatalogModelCount}/{catalogModels.length} installed)
              </span>
            </summary>
            <div className="panel-disclosure-body pipe-catalog-list" role="list">
              {catalogModels.map((asset) => {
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
                          <span className="badge badge-ok pipe-catalog-badge">Installed</span>
                          <button
                            type="button"
                            className="btn btn-compact pipe-mini-btn"
                            disabled={disabled || busy}
                            title={`Load ${asset.display_name} with recommended settings into draft`}
                            onClick={() => handleUseCatalogModel(asset)}
                          >
                            Use
                          </button>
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
                          disabled={disabled || modelsBusy || !onDownloadCatalogAsset}
                          title={
                            isError && asset.error
                              ? `Retry download (${asset.error})`
                              : `Download ${asset.display_name} (${formatModelSize(asset.size_bytes)})`
                          }
                          onClick={() => void handleCatalogDownload(asset)}
                        >
                          {isError ? 'Retry' : 'Download'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </details>
        )}
      </fieldset>

      {/* Stage List & Add Stage Toolbar */}
      <fieldset className="fieldset-box">
        <legend>Pipeline Stages ({draftStages.length})</legend>
        <div className="pipe-add-bar" role="group" aria-label="Add pipeline stage">
          {STAGE_KIND_OPTIONS.map((opt) => (
            <button
              key={opt.kind}
              type="button"
              className="btn btn-compact"
              disabled={disabled || busy}
              onClick={() => handleAddStage(opt.kind)}
            >
              + {opt.label}
            </button>
          ))}
        </div>

        <ol className="pipe-stage-list" role="list">
          {draftStages.map((stage, idx) => {
            const stagePrefix = `${baseId}-stage-${idx}`;
            const execMode: StageExecutionMode =
              stage.execution_mode === 'async' ? 'async' : 'sync';
            const maxAgeMs =
              typeof stage.max_result_age_ms === 'number' &&
              Number.isFinite(stage.max_result_age_ms)
                ? stage.max_result_age_ms
                : DEFAULT_ASYNC_MAX_RESULT_AGE_MS;
            const targetFps =
              typeof stage.target_fps === 'number' && Number.isFinite(stage.target_fps)
                ? stage.target_fps
                : MIN_STAGE_TARGET_FPS;
            const telemetry = formatStageTelemetry(
              telemetryByStageId.get(stage.id),
              latestResult?.sequence ?? 0,
              targetFps,
            );
            const stageErr = validation.stageErrors[idx];
            const cfg = stage.config ?? {};

            const runtimeVal = readStringConfig(cfg, 'runtime', 'coreml');
            const selectedRuntimeInfo = runtimes.find((r) => r.runtime === runtimeVal);
            const modelPathVal = readStringConfig(cfg, 'model_path', '');
            const computeUnitsVal = readStringConfig(cfg, 'compute_units', 'cpu_and_ne');
            const resizeModeVal = readStringConfig(cfg, 'resize_mode', 'letterbox');
            const outputFormatVal = readStringConfig(cfg, 'output_format', 'auto');
            const inputWVal = readNumberConfig(cfg, 'input_width', DEFAULT_ML_INPUT_WIDTH_PX);
            const inputHVal = readNumberConfig(cfg, 'input_height', DEFAULT_ML_INPUT_HEIGHT_PX);
            const runtimeModels = filterModelsForRuntime(discoveredModels, runtimeVal);
            const selectedKnownModel = resolveSelectedModelOption(
              runtimeModels,
              modelPathVal,
            );

            return (
              <li
                key={`${stage.kind}-${idx}`}
                className={`pipe-stage-card ${stage.enabled ? '' : 'pipe-stage-card-disabled'} ${stageErr ? 'pipe-stage-card-invalid' : ''}`}
              >
                {/* Stage Card Header: Kind badge + Stage ID + Enable + Reorder + Remove */}
                <div className="pipe-stage-header">
                  <span className="pipe-stage-kind-pill">
                    {getStageKindLabel(stage.kind)}
                  </span>

                  <label className="visually-hidden" htmlFor={`${stagePrefix}-id`}>
                    Stage ID for stage {idx + 1}
                  </label>
                  <input
                    id={`${stagePrefix}-id`}
                    type="text"
                    className="field-input field-input-mono pipe-stage-id-input"
                    value={stage.id}
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    disabled={disabled || busy}
                    aria-invalid={Boolean(stageErr)}
                    onChange={(e) =>
                      updateStage(idx, (s) => ({...s, id: e.target.value}))
                    }
                  />

                  <label className="check-label pipe-stage-enable" htmlFor={`${stagePrefix}-en`}>
                    <input
                      id={`${stagePrefix}-en`}
                      type="checkbox"
                      checked={stage.enabled}
                      disabled={disabled || busy}
                      onChange={(e) =>
                        updateStage(idx, (s) => ({...s, enabled: e.target.checked}))
                      }
                    />
                    <span>On</span>
                  </label>

                  <div className="pipe-stage-order-btns">
                    <button
                      type="button"
                      className="btn btn-compact pipe-icon-btn"
                      disabled={disabled || busy || idx === 0}
                      aria-label={`Move stage ${stage.id || idx + 1} up`}
                      title="Move stage up"
                      onClick={() => handleMoveStage(idx, -1)}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      className="btn btn-compact pipe-icon-btn"
                      disabled={disabled || busy || idx === draftStages.length - 1}
                      aria-label={`Move stage ${stage.id || idx + 1} down`}
                      title="Move stage down"
                      onClick={() => handleMoveStage(idx, 1)}
                    >
                      ↓
                    </button>
                    <button
                      type="button"
                      className="btn btn-compact pipe-icon-btn pipe-remove-btn"
                      disabled={disabled || busy}
                      aria-label={`Remove stage ${stage.id || idx + 1}`}
                      title="Remove stage"
                      onClick={() => handleRemoveStage(idx)}
                    >
                      <IconTrash size={13} />
                    </button>
                  </div>
                </div>

                {/* Live Per-Stage Telemetry Strip (fixed tabular-nums slots, zero shift) */}
                <div
                  className="pipe-stage-telemetry"
                  data-severity={telemetry.severity}
                  aria-label={`Live telemetry for stage ${stage.id}`}
                >
                  <span className="pipe-tel-mode mono">{telemetry.modeText}</span>
                  <span className="pipe-tel-fps mono">{telemetry.fpsText}</span>
                  <span className="pipe-tel-latency mono">{telemetry.latencyText}</span>
                  <span className="pipe-tel-lag mono">{telemetry.lagText}</span>
                  <span className="pipe-tel-out mono">{telemetry.outputText}</span>
                  <span
                    className={`pipe-tel-err ${telemetry.errorText ? 'text-fault' : 'text-muted'}`}
                    title={telemetry.errorText || 'Nominal'}
                  >
                    {telemetry.errorText || (stage.enabled ? 'OK' : 'Disabled')}
                  </span>
                </div>

                {/* Execution Mode, Target FPS, and Max Result Age (ms) — in-place disable prevents shift */}
                <div className="pipe-exec-grid">
                  <div className="field-group">
                    <label htmlFor={`${stagePrefix}-exec`} className="field-label">
                      Execution Mode
                    </label>
                    <select
                      id={`${stagePrefix}-exec`}
                      className="field-select"
                      value={execMode}
                      disabled={disabled || busy}
                      onChange={(e) =>
                        updateStage(idx, (s) => ({
                          ...s,
                          execution_mode: e.target.value === 'async' ? 'async' : 'sync',
                        }))
                      }
                    >
                      {EXECUTION_MODE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field-group">
                    <label htmlFor={`${stagePrefix}-target-fps`} className="field-label">
                      Target FPS
                    </label>
                    <input
                      id={`${stagePrefix}-target-fps`}
                      type="number"
                      min={MIN_STAGE_TARGET_FPS}
                      max={MAX_STAGE_TARGET_FPS}
                      step={1}
                      className="field-input field-input-mono"
                      value={targetFps}
                      title="0 = Full Camera FPS"
                      aria-label={`Target FPS for stage ${stage.id || idx + 1} (0 = Full Camera FPS)`}
                      disabled={disabled || busy}
                      onChange={(e) =>
                        updateStage(idx, (s) => ({
                          ...s,
                          target_fps: parseFiniteInput(e.target.value, MIN_STAGE_TARGET_FPS),
                        }))
                      }
                    />
                  </div>

                  <div className="field-group">
                    <label htmlFor={`${stagePrefix}-age`} className="field-label">
                      Max Result Age (ms)
                    </label>
                    <input
                      id={`${stagePrefix}-age`}
                      type="number"
                      min={MIN_ASYNC_MAX_RESULT_AGE_MS}
                      max={MAX_ASYNC_MAX_RESULT_AGE_MS}
                      step={1}
                      className="field-input field-input-mono"
                      value={maxAgeMs}
                      disabled={disabled || busy || execMode !== 'async'}
                      onChange={(e) =>
                        updateStage(idx, (s) => ({
                          ...s,
                          max_result_age_ms: parseFiniteInput(
                            e.target.value,
                            DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
                          ),
                        }))
                      }
                    />
                  </div>
                </div>

                {/* Stage-specific configuration */}
                {stage.kind === 'apriltag' && (() => {
                  const effPose = resolveEffectiveAprilTagPoseConfig(cfg, camera.detector);
                  const hasOverrides = effPose.overrideCount > 0;
                  return (
                    <div className="stack-sm">
                      <p className="field-hint">
                        Backend <code className="mono">{camera.detector.backend}</code> · Family{' '}
                        <code className="mono">{camera.detector.family}</code>. Fine-tune quad decimation, margin, and edge refinement in the <strong>Detection</strong> tab.
                      </p>
                      <details className="panel-disclosure pipe-advanced-disclosure">
                        <summary>
                          <span>
                            Pose &amp; Single-Tag Trust Settings
                            {hasOverrides
                              ? ` (${effPose.overrideCount} stage ${effPose.overrideCount === 1 ? 'override' : 'overrides'})`
                              : ' (Inheriting camera defaults)'}
                          </span>
                        </summary>
                        <div className="panel-disclosure-body stack-sm">
                          <div className="pipe-apriltag-pose-bar">
                            <label className="check-label" htmlFor={`${stagePrefix}-reject-single`}>
                              <input
                                id={`${stagePrefix}-reject-single`}
                                name="apriltag_reject_single_tag_poses"
                                type="checkbox"
                                checked={effPose.reject_single_tag_poses}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    reject_single_tag_poses: e.target.checked,
                                  })
                                }
                              />
                              <span>Reject Single-Tag Poses</span>
                              <span
                                className="label-help-tip"
                                title="Require 2+ visible AprilTags for pose output; single-tag frames are marked SINGLE-TAG REJECTED."
                                aria-label="Require 2+ visible AprilTags for pose output; single-tag frames are marked SINGLE-TAG REJECTED."
                              >
                                ?
                              </span>
                            </label>
                            <button
                              type="button"
                              className="btn btn-compact pipe-mini-btn"
                              disabled={disabled || busy || !hasOverrides}
                              onClick={() =>
                                updateStage(idx, (s) => ({
                                  ...s,
                                  config: clearAprilTagPoseOverrides(s.config),
                                }))
                              }
                            >
                              Reset to camera defaults
                            </button>
                          </div>

                          <div className="grid-3">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-max-amb`} className="field-label">
                                Max Ambiguity
                              </label>
                              <input
                                id={`${stagePrefix}-max-amb`}
                                name="apriltag_max_single_tag_ambiguity"
                                type="number"
                                min={MIN_SINGLE_TAG_AMBIGUITY}
                                max={MAX_SINGLE_TAG_AMBIGUITY}
                                step="any"
                                className="field-input field-input-mono"
                                value={effPose.max_single_tag_ambiguity}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    max_single_tag_ambiguity: parseFiniteInput(
                                      e.target.value,
                                      effPose.max_single_tag_ambiguity,
                                    ),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-warn-amb`} className="field-label">
                                Ambiguity Warn
                              </label>
                              <input
                                id={`${stagePrefix}-warn-amb`}
                                name="apriltag_high_ambiguity_warning_threshold"
                                type="number"
                                min={MIN_HIGH_AMBIGUITY_WARN}
                                max={MAX_HIGH_AMBIGUITY_WARN}
                                step="any"
                                className="field-input field-input-mono"
                                value={effPose.high_ambiguity_warning_threshold}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    high_ambiguity_warning_threshold: parseFiniteInput(
                                      e.target.value,
                                      effPose.high_ambiguity_warning_threshold,
                                    ),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-trust-scale`} className="field-label">
                                Single-Tag Weight
                              </label>
                              <input
                                id={`${stagePrefix}-trust-scale`}
                                name="apriltag_single_tag_trust_scale"
                                type="number"
                                min={MIN_SINGLE_TAG_TRUST_SCALE}
                                max={MAX_SINGLE_TAG_TRUST_SCALE}
                                step="any"
                                className="field-input field-input-mono"
                                value={effPose.single_tag_trust_scale}
                                disabled={
                                  disabled || busy || effPose.reject_single_tag_poses
                                }
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    single_tag_trust_scale: parseFiniteInput(
                                      e.target.value,
                                      effPose.single_tag_trust_scale,
                                    ),
                                  })
                                }
                              />
                            </div>
                          </div>

                          <div className="grid-2">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-max-range`} className="field-label">
                                Max Tag Range (m)
                              </label>
                              <input
                                id={`${stagePrefix}-max-range`}
                                name="apriltag_max_tag_range_m"
                                type="number"
                                min={MIN_MAX_TAG_RANGE_M}
                                max={MAX_MAX_TAG_RANGE_M}
                                step="any"
                                className="field-input field-input-mono"
                                value={effPose.max_tag_range_m}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    max_tag_range_m: parseFiniteInput(
                                      e.target.value,
                                      effPose.max_tag_range_m,
                                    ),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-max-reproj`} className="field-label">
                                Max Reproj Error (px)
                              </label>
                              <input
                                id={`${stagePrefix}-max-reproj`}
                                name="apriltag_max_reproj_error_px"
                                type="number"
                                min={MIN_MAX_REPROJ_ERROR_PX}
                                max={MAX_MAX_REPROJ_ERROR_PX}
                                step="any"
                                className="field-input field-input-mono"
                                value={effPose.max_reproj_error_px}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    max_reproj_error_px: parseFiniteInput(
                                      e.target.value,
                                      effPose.max_reproj_error_px,
                                    ),
                                  })
                                }
                              />
                            </div>
                          </div>
                        </div>
                      </details>
                    </div>
                  );
                })()}

                {(stage.kind === 'ml_object' || stage.kind === 'ml_depth') && (
                  <div className="stack-sm">
                    <div className="grid-2">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-runtime`} className="field-label">
                          Runtime
                        </label>
                        <select
                          id={`${stagePrefix}-runtime`}
                          className="field-select"
                          value={runtimeVal}
                          disabled={disabled || busy}
                          onChange={(e) => patchStageConfig(idx, {runtime: e.target.value})}
                        >
                          {runtimes.map((rt) => (
                            <option key={rt.runtime} value={rt.runtime}>
                              {rt.display_name} ({rt.available ? 'Available' : 'Planned'})
                            </option>
                          ))}
                          {!runtimes.some((rt) => rt.runtime === runtimeVal) && (
                            <option value={runtimeVal}>{runtimeVal}</option>
                          )}
                        </select>
                        {selectedRuntimeInfo && !selectedRuntimeInfo.available && (
                          <span className="field-hint text-fault">
                            {selectedRuntimeInfo.status_note || 'Runtime unavailable on this host.'}
                          </span>
                        )}
                      </div>

                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-compute`} className="field-label">
                          Compute Units
                        </label>
                        <select
                          id={`${stagePrefix}-compute`}
                          className="field-select"
                          value={computeUnitsVal}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {compute_units: e.target.value})
                          }
                        >
                          {COMPUTE_UNIT_OPTIONS.map((cu) => (
                            <option key={cu.value} value={cu.value}>
                              {cu.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    {/* Model dropdown + inline upload/refresh + custom path */}
                    <div className="field-group">
                      <div className="field-label-group">
                        <label htmlFor={`${stagePrefix}-model-sel`} className="field-label">
                          Model File
                        </label>
                        <div className="pipe-inline-model-actions">
                          <label
                            className="file-picker-btn pipe-mini-btn"
                            htmlFor={`${stagePrefix}-model-upload`}
                            title="Upload a .mlmodel, .onnx, or .zip model file for this stage"
                          >
                            <IconUpload size={12} />
                            <span>
                              File
                              <span className="visually-hidden">
                                {' '}
                                upload for stage {stage.id || idx + 1}
                              </span>
                            </span>
                            <input
                              id={`${stagePrefix}-model-upload`}
                              type="file"
                              accept={MODEL_FILE_ACCEPT}
                              disabled={disabled || modelsBusy}
                              onChange={(e) => void handleModelFileChange(e, idx)}
                            />
                          </label>
                          <label
                            className="file-picker-btn pipe-mini-btn"
                            htmlFor={`${stagePrefix}-folder-upload`}
                            title="Select a .mlpackage or .mlmodelc folder for this stage"
                          >
                            <IconFolder size={12} />
                            <span>
                              Folder
                              <span className="visually-hidden">
                                {' '}
                                (.mlpackage / .mlmodelc) upload for stage {stage.id || idx + 1}
                              </span>
                            </span>
                            <input
                              id={`${stagePrefix}-folder-upload`}
                              type="file"
                              multiple
                              {...DIRECTORY_PICKER_INPUT_ATTRS}
                              disabled={disabled || modelsBusy}
                              onChange={(e) => void handleModelFolderChange(e, idx)}
                            />
                          </label>
                          <button
                            type="button"
                            className="btn btn-compact pipe-mini-btn"
                            disabled={modelsBusy}
                            aria-label={`Refresh models for stage ${stage.id || idx + 1}`}
                            onClick={() => void handleRefreshModelsClick()}
                          >
                            <IconRefresh size={12} />
                          </button>
                        </div>
                      </div>
                      <select
                        id={`${stagePrefix}-model-sel`}
                        className="field-select mono"
                        value={selectedKnownModel}
                        disabled={disabled || busy}
                        onChange={(e) => {
                          if (e.target.value !== CUSTOM_MODEL_OPTION_VALUE) {
                            patchStageConfig(idx, {model_path: e.target.value});
                          }
                        }}
                      >
                        <option value={CUSTOM_MODEL_OPTION_VALUE}>
                          {runtimeModels.length > 0
                            ? 'Custom path…'
                            : 'No discovered models — enter custom path or upload'}
                        </option>
                        {runtimeModels.map((m) => (
                          <option key={m.path} value={m.path}>
                            {m.name} ({m.runtime || m.format}, {formatModelSize(m.size_bytes)})
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="field-group">
                      <label htmlFor={`${stagePrefix}-model-path`} className="field-label">
                        Model Path
                      </label>
                      <input
                        id={`${stagePrefix}-model-path`}
                        type="text"
                        className="field-input field-input-mono"
                        value={modelPathVal}
                        placeholder="model.mlpackage or /path/to/model.mlmodelc"
                        autoCorrect="off"
                        autoCapitalize="none"
                        spellCheck={false}
                        disabled={disabled || busy}
                        onChange={(e) => patchStageConfig(idx, {model_path: e.target.value})}
                      />
                    </div>

                    <div className="grid-2">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-outfmt`} className="field-label">
                          {stage.kind === 'ml_object'
                            ? 'Output Decoder'
                            : 'Depth Interpretation'}
                        </label>
                        <select
                          id={`${stagePrefix}-outfmt`}
                          className="field-select"
                          value={outputFormatVal}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {output_format: e.target.value})
                          }
                        >
                          {(stage.kind === 'ml_object'
                            ? ML_OBJECT_OUTPUT_FORMAT_OPTIONS
                            : ML_DEPTH_OUTPUT_FORMAT_OPTIONS
                          ).map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-resize`} className="field-label">
                          Resize Mode
                        </label>
                        <select
                          id={`${stagePrefix}-resize`}
                          className="field-select"
                          value={resizeModeVal}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {resize_mode: e.target.value})
                          }
                        >
                          {ML_RESIZE_MODE_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="grid-2">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-inw`} className="field-label">
                          Input Width (px)
                        </label>
                        <input
                          id={`${stagePrefix}-inw`}
                          type="number"
                          min={MIN_ML_INPUT_DIMENSION_PX}
                          max={MAX_ML_INPUT_DIMENSION_PX}
                          step={1}
                          className="field-input field-input-mono"
                          value={inputWVal}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              input_width: parseIntInput(
                                e.target.value,
                                DEFAULT_ML_INPUT_WIDTH_PX,
                              ),
                            })
                          }
                        />
                      </div>
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-inh`} className="field-label">
                          Input Height (px)
                        </label>
                        <input
                          id={`${stagePrefix}-inh`}
                          type="number"
                          min={MIN_ML_INPUT_DIMENSION_PX}
                          max={MAX_ML_INPUT_DIMENSION_PX}
                          step={1}
                          className="field-input field-input-mono"
                          value={inputHVal}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              input_height: parseIntInput(
                                e.target.value,
                                DEFAULT_ML_INPUT_HEIGHT_PX,
                              ),
                            })
                          }
                        />
                      </div>
                    </div>

                    {stage.kind === 'ml_object' && (
                      <>
                        <div className="grid-3">
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-conf`} className="field-label">
                              Confidence
                            </label>
                            <input
                              id={`${stagePrefix}-conf`}
                              type="number"
                              min={0}
                              max={1}
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(
                                cfg,
                                'confidence_threshold',
                                DEFAULT_ML_CONFIDENCE_THRESHOLD,
                              )}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  confidence_threshold: parseFiniteInput(
                                    e.target.value,
                                    DEFAULT_ML_CONFIDENCE_THRESHOLD,
                                  ),
                                })
                              }
                            />
                          </div>
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-iou`} className="field-label">
                              NMS IoU
                            </label>
                            <input
                              id={`${stagePrefix}-iou`}
                              type="number"
                              min={0}
                              max={1}
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(
                                cfg,
                                'nms_iou_threshold',
                                DEFAULT_ML_NMS_IOU_THRESHOLD,
                              )}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  nms_iou_threshold: parseFiniteInput(
                                    e.target.value,
                                    DEFAULT_ML_NMS_IOU_THRESHOLD,
                                  ),
                                })
                              }
                            />
                          </div>
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-maxdet`} className="field-label">
                              Max Det
                            </label>
                            <input
                              id={`${stagePrefix}-maxdet`}
                              type="number"
                              min={1}
                              max={MAX_ML_DETECTIONS}
                              step={1}
                              className="field-input field-input-mono"
                              value={readNumberConfig(
                                cfg,
                                'max_detections',
                                DEFAULT_ML_MAX_DETECTIONS,
                              )}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  max_detections: parseIntInput(
                                    e.target.value,
                                    DEFAULT_ML_MAX_DETECTIONS,
                                  ),
                                })
                              }
                            />
                          </div>
                        </div>

                        <div className="field-group">
                          <label htmlFor={`${stagePrefix}-labels`} className="field-label">
                            Class Labels (comma-separated)
                          </label>
                          <LabelsCsvInput
                            id={`${stagePrefix}-labels`}
                            labels={readStringArrayConfig(cfg, 'labels')}
                            resetKey={`${camera.stable_key}:${draftResetVersion}:${idx}`}
                            disabled={disabled || busy}
                            onChangeLabels={(parsed) =>
                              patchStageConfig(idx, {labels: parsed})
                            }
                          />
                        </div>
                      </>
                    )}

                    {stage.kind === 'ml_depth' && (
                      <>
                        <div className="grid-2">
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-dscale`} className="field-label">
                              Depth Scale
                            </label>
                            <input
                              id={`${stagePrefix}-dscale`}
                              type="number"
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(cfg, 'depth_scale', 1)}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  depth_scale: parseFiniteInput(e.target.value, 1),
                                })
                              }
                            />
                          </div>
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-dshift`} className="field-label">
                              Depth Shift
                            </label>
                            <input
                              id={`${stagePrefix}-dshift`}
                              type="number"
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(cfg, 'depth_shift', 0)}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  depth_shift: parseFiniteInput(e.target.value, 0),
                                })
                              }
                            />
                          </div>
                        </div>

                        <label className="check-label" htmlFor={`${stagePrefix}-inv2m`}>
                          <input
                            id={`${stagePrefix}-inv2m`}
                            type="checkbox"
                            checked={readBooleanConfig(cfg, 'inverse_depth_to_meters', false)}
                            disabled={disabled || busy}
                            onChange={(e) =>
                              patchStageConfig(idx, {
                                inverse_depth_to_meters: e.target.checked,
                              })
                            }
                          />
                          <span>Convert Inverse Depth to Meters (scale / (val + shift))</span>
                        </label>

                        <div className="grid-2">
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-dmin`} className="field-label">
                              Min Depth Clamp
                            </label>
                            <input
                              id={`${stagePrefix}-dmin`}
                              type="number"
                              min={0}
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(cfg, 'min_depth_clamp', 0)}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  min_depth_clamp: parseFiniteInput(e.target.value, 0),
                                })
                              }
                            />
                          </div>
                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-dmax`} className="field-label">
                              Max Depth Clamp (0 = off)
                            </label>
                            <input
                              id={`${stagePrefix}-dmax`}
                              type="number"
                              min={0}
                              step="any"
                              className="field-input field-input-mono"
                              value={readNumberConfig(cfg, 'max_depth_clamp', 0)}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {
                                  max_depth_clamp: parseFiniteInput(e.target.value, 0),
                                })
                              }
                            />
                          </div>
                        </div>

                        <div className="grid-2">
                          <label className="check-label" htmlFor={`${stagePrefix}-prev`}>
                            <input
                              id={`${stagePrefix}-prev`}
                              type="checkbox"
                              checked={readBooleanConfig(cfg, 'generate_preview', true)}
                              disabled={disabled || busy}
                              onChange={(e) =>
                                patchStageConfig(idx, {generate_preview: e.target.checked})
                              }
                            />
                            <span>Preview Heatmap Grid</span>
                          </label>

                          <div className="field-group">
                            <label htmlFor={`${stagePrefix}-prevres`} className="field-label">
                              Preview Grid
                            </label>
                            {(() => {
                              const pw = readNumberConfig(
                                cfg,
                                'preview_width',
                                DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
                              );
                              const ph = readNumberConfig(
                                cfg,
                                'preview_height',
                                DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
                              );
                              const curKey = `${pw}x${ph}`;
                              const hasPreset = DEPTH_PREVIEW_RESOLUTION_OPTIONS.some(
                                (o) => `${o.width}x${o.height}` === curKey,
                              );
                              return (
                                <select
                                  id={`${stagePrefix}-prevres`}
                                  className="field-select mono"
                                  value={curKey}
                                  disabled={
                                    disabled ||
                                    busy ||
                                    !readBooleanConfig(cfg, 'generate_preview', true)
                                  }
                                  onChange={(e) => {
                                    const [wStr, hStr] = e.target.value.split('x');
                                    patchStageConfig(idx, {
                                      preview_width: parseIntInput(
                                        wStr,
                                        DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
                                      ),
                                      preview_height: parseIntInput(
                                        hStr,
                                        DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
                                      ),
                                    });
                                  }}
                                >
                                  {DEPTH_PREVIEW_RESOLUTION_OPTIONS.map((opt) => (
                                    <option
                                      key={`${opt.width}x${opt.height}`}
                                      value={`${opt.width}x${opt.height}`}
                                    >
                                      {opt.label}
                                    </option>
                                  ))}
                                  {!hasPreset && (
                                    <option value={curKey}>
                                      {pw} × {ph} (Custom)
                                    </option>
                                  )}
                                </select>
                              );
                            })()}
                          </div>
                        </div>
                      </>
                    )}

                    <StageNormalizationFields
                      idPrefix={stagePrefix}
                      config={cfg}
                      disabled={disabled || busy}
                      onPatchConfig={(patch) => patchStageConfig(idx, patch)}
                    />
                  </div>
                )}

                {stage.kind === 'color' && (
                  <div className="stack-sm">
                    <div className="grid-3">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-clabel`} className="field-label">
                          Label
                        </label>
                        <input
                          id={`${stagePrefix}-clabel`}
                          type="text"
                          className="field-input"
                          value={readStringConfig(cfg, 'label', 'blob')}
                          autoCorrect="off"
                          spellCheck={false}
                          disabled={disabled || busy}
                          onChange={(e) => patchStageConfig(idx, {label: e.target.value})}
                        />
                      </div>
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-cid`} className="field-label">
                          Class ID
                        </label>
                        <input
                          id={`${stagePrefix}-cid`}
                          type="number"
                          step={1}
                          className="field-input field-input-mono"
                          value={readNumberConfig(cfg, 'class_id', 0)}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              class_id: parseIntInput(e.target.value, 0),
                            })
                          }
                        />
                      </div>
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-cspace`} className="field-label">
                          Color Space
                        </label>
                        <select
                          id={`${stagePrefix}-cspace`}
                          className="field-select"
                          value={readStringConfig(cfg, 'color_space', 'hsv')}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              color_space: e.target.value as ColorBlobSpace,
                            })
                          }
                        >
                          {COLOR_SPACE_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    {(() => {
                      const cs = readStringConfig(cfg, 'color_space', 'hsv');
                      if (cs === 'rgb') {
                        return (
                          <div className="stack-sm">
                            {(
                              [
                                ['r_min', 'r_max', 'Red'],
                                ['g_min', 'g_max', 'Green'],
                                ['b_min', 'b_max', 'Blue'],
                              ] as const
                            ).map(([kMin, kMax, chName]) => (
                              <div key={kMin} className="grid-2">
                                <div className="field-group">
                                  <label
                                    htmlFor={`${stagePrefix}-${kMin}`}
                                    className="field-label"
                                  >
                                    {chName} Min (0–255)
                                  </label>
                                  <input
                                    id={`${stagePrefix}-${kMin}`}
                                    type="number"
                                    min={MIN_BYTE_CHANNEL}
                                    max={MAX_BYTE_CHANNEL}
                                    className="field-input field-input-mono"
                                    value={readNumberConfig(cfg, kMin, MIN_BYTE_CHANNEL)}
                                    disabled={disabled || busy}
                                    onChange={(e) =>
                                      patchStageConfig(idx, {
                                        [kMin]: parseIntInput(e.target.value, MIN_BYTE_CHANNEL),
                                      })
                                    }
                                  />
                                </div>
                                <div className="field-group">
                                  <label
                                    htmlFor={`${stagePrefix}-${kMax}`}
                                    className="field-label"
                                  >
                                    {chName} Max (0–255)
                                  </label>
                                  <input
                                    id={`${stagePrefix}-${kMax}`}
                                    type="number"
                                    min={MIN_BYTE_CHANNEL}
                                    max={MAX_BYTE_CHANNEL}
                                    className="field-input field-input-mono"
                                    value={readNumberConfig(cfg, kMax, MAX_BYTE_CHANNEL)}
                                    disabled={disabled || busy}
                                    onChange={(e) =>
                                      patchStageConfig(idx, {
                                        [kMax]: parseIntInput(e.target.value, MAX_BYTE_CHANNEL),
                                      })
                                    }
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        );
                      }
                      if (cs === 'luma') {
                        return (
                          <div className="grid-2">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-lmin`} className="field-label">
                                Luma Min (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-lmin`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'luma_min', DEFAULT_LUMA_MIN)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    luma_min: parseIntInput(e.target.value, DEFAULT_LUMA_MIN),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-lmax`} className="field-label">
                                Luma Max (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-lmax`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'luma_max', MAX_BYTE_CHANNEL)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    luma_max: parseIntInput(e.target.value, MAX_BYTE_CHANNEL),
                                  })
                                }
                              />
                            </div>
                          </div>
                        );
                      }
                      return (
                        <div className="stack-sm">
                          <div className="grid-2">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-hmin`} className="field-label">
                                Hue Min (deg)
                              </label>
                              <input
                                id={`${stagePrefix}-hmin`}
                                type="number"
                                min={MIN_HSV_HUE_DEG}
                                max={MAX_HSV_HUE_DEG}
                                step="any"
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'h_min', MIN_HSV_HUE_DEG)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    h_min: parseFiniteInput(e.target.value, MIN_HSV_HUE_DEG),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-hmax`} className="field-label">
                                Hue Max (deg, wraps)
                              </label>
                              <input
                                id={`${stagePrefix}-hmax`}
                                type="number"
                                min={MIN_HSV_HUE_DEG}
                                max={MAX_HSV_HUE_DEG}
                                step="any"
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'h_max', MAX_HSV_HUE_DEG)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    h_max: parseFiniteInput(e.target.value, MAX_HSV_HUE_DEG),
                                  })
                                }
                              />
                            </div>
                          </div>

                          <div className="grid-2">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-smin`} className="field-label">
                                Sat Min (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-smin`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 's_min', DEFAULT_HSV_S_MIN)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    s_min: parseIntInput(e.target.value, DEFAULT_HSV_S_MIN),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-smax`} className="field-label">
                                Sat Max (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-smax`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 's_max', MAX_BYTE_CHANNEL)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    s_max: parseIntInput(e.target.value, MAX_BYTE_CHANNEL),
                                  })
                                }
                              />
                            </div>
                          </div>

                          <div className="grid-2">
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-vmin`} className="field-label">
                                Val Min (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-vmin`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'v_min', DEFAULT_HSV_V_MIN)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    v_min: parseIntInput(e.target.value, DEFAULT_HSV_V_MIN),
                                  })
                                }
                              />
                            </div>
                            <div className="field-group">
                              <label htmlFor={`${stagePrefix}-vmax`} className="field-label">
                                Val Max (0–255)
                              </label>
                              <input
                                id={`${stagePrefix}-vmax`}
                                type="number"
                                min={MIN_BYTE_CHANNEL}
                                max={MAX_BYTE_CHANNEL}
                                className="field-input field-input-mono"
                                value={readNumberConfig(cfg, 'v_max', MAX_BYTE_CHANNEL)}
                                disabled={disabled || busy}
                                onChange={(e) =>
                                  patchStageConfig(idx, {
                                    v_max: parseIntInput(e.target.value, MAX_BYTE_CHANNEL),
                                  })
                                }
                              />
                            </div>
                          </div>
                        </div>
                      );
                    })()}

                    <div className="grid-2">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-minarea`} className="field-label">
                          Min Area (px²)
                        </label>
                        <input
                          id={`${stagePrefix}-minarea`}
                          type="number"
                          min={0}
                          className="field-input field-input-mono"
                          value={readNumberConfig(
                            cfg,
                            'min_area_px',
                            DEFAULT_COLOR_BLOB_MIN_AREA_PX,
                          )}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              min_area_px: parseIntInput(
                                e.target.value,
                                DEFAULT_COLOR_BLOB_MIN_AREA_PX,
                              ),
                            })
                          }
                        />
                      </div>
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-maxarea`} className="field-label">
                          Max Area (px², 0 = off)
                        </label>
                        <input
                          id={`${stagePrefix}-maxarea`}
                          type="number"
                          min={0}
                          className="field-input field-input-mono"
                          value={readNumberConfig(cfg, 'max_area_px', 0)}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              max_area_px: parseIntInput(e.target.value, 0),
                            })
                          }
                        />
                      </div>
                    </div>

                    <div className="grid-2">
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-dec`} className="field-label">
                          Decimate ({MIN_COLOR_BLOB_DECIMATE}–{MAX_COLOR_BLOB_DECIMATE})
                        </label>
                        <input
                          id={`${stagePrefix}-dec`}
                          type="number"
                          min={MIN_COLOR_BLOB_DECIMATE}
                          max={MAX_COLOR_BLOB_DECIMATE}
                          className="field-input field-input-mono"
                          value={readNumberConfig(cfg, 'decimate', MIN_COLOR_BLOB_DECIMATE)}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              decimate: parseIntInput(
                                e.target.value,
                                MIN_COLOR_BLOB_DECIMATE,
                              ),
                            })
                          }
                        />
                      </div>
                      <div className="field-group">
                        <label htmlFor={`${stagePrefix}-cmaxdet`} className="field-label">
                          Max Detections
                        </label>
                        <input
                          id={`${stagePrefix}-cmaxdet`}
                          type="number"
                          min={1}
                          max={MAX_COLOR_BLOB_DETECTIONS}
                          className="field-input field-input-mono"
                          value={readNumberConfig(
                            cfg,
                            'max_detections',
                            DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
                          )}
                          disabled={disabled || busy}
                          onChange={(e) =>
                            patchStageConfig(idx, {
                              max_detections: parseIntInput(
                                e.target.value,
                                DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
                              ),
                            })
                          }
                        />
                      </div>
                    </div>
                  </div>
                )}

                {stageErr && (
                  <p className="field-hint text-fault pipe-stage-error" role="alert">
                    {stageErr}
                  </p>
                )}
              </li>
            );
          })}
        </ol>
      </fieldset>

      {/* Pinned Atomic Apply / Reset Footer (fixed status height -> ZERO button shift) */}
      <div className="drawer-sticky-footer pipe-sticky-footer">
        <div
          className={`pipe-footer-status pipe-footer-status-${footerTone}`}
          role="status"
          aria-live="polite"
        >
          {footerMessage}
        </div>
        <div className="btn-row-split pipe-footer-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={disabled || busy || !validation.valid}
          >
            {busy ? 'Applying…' : 'Apply Pipeline'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={disabled || busy || !isDirty}
            onClick={handleResetDraft}
          >
            Reset
          </button>
        </div>
      </div>
    </form>
  );
});
