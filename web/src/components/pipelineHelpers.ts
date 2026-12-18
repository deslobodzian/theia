import {
  packageModelBundleDirectory,
  type PackageBundleOptions,
} from '../protocol/zipBundle';
import {
  DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
  DEFAULT_ASYNC_ML_TARGET_FPS,
  DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
  DEFAULT_COLOR_BLOB_MIN_AREA_PX,
  DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
  DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
  DEFAULT_HIGH_AMBIGUITY_WARN,
  DEFAULT_MAX_REPROJ_ERROR_PX,
  DEFAULT_MAX_SINGLE_TAG_AMBIGUITY,
  DEFAULT_MAX_TAG_RANGE_M,
  DEFAULT_ML_CONFIDENCE_THRESHOLD,
  DEFAULT_ML_INPUT_HEIGHT_PX,
  DEFAULT_ML_INPUT_WIDTH_PX,
  DEFAULT_ML_MAX_DETECTIONS,
  DEFAULT_ML_NMS_IOU_THRESHOLD,
  DEFAULT_SINGLE_TAG_TRUST_SCALE,
  MAX_ASYNC_MAX_RESULT_AGE_MS,
  MAX_BYTE_CHANNEL,
  MAX_COLOR_BLOB_DECIMATE,
  MAX_COLOR_BLOB_DETECTIONS,
  MAX_DEPTH_PREVIEW_DIMENSION_PX,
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
  MIN_DEPTH_PREVIEW_DIMENSION_PX,
  MIN_HIGH_AMBIGUITY_WARN,
  MIN_HSV_HUE_DEG,
  MIN_MAX_REPROJ_ERROR_PX,
  MIN_MAX_TAG_RANGE_M,
  MIN_ML_INPUT_DIMENSION_PX,
  MIN_SINGLE_TAG_AMBIGUITY,
  MIN_SINGLE_TAG_TRUST_SCALE,
  MIN_STAGE_TARGET_FPS,
  US_PER_MS,
  type CatalogAssetStatus,
  type ColorBlobSpace,
  type DetectorSettings,
  type MlCapabilities,
  type MlComputeUnits,
  type MlDepthOutputFormat,
  type MlModelEntry,
  type MlModelUploadResponse,
  type MlObjectOutputFormat,
  type MlResizeMode,
  type MlRuntimeInfo,
  type PipelineStageKind,
  type PipelineStageSpec,
  type StageExecutionMode,
  type StageExecutionTelemetry,
} from '../types';

export type PipelinePresetId =
  | 'apriltag_only'
  | 'apriltag_ml_object'
  | 'apriltag_ml_depth'
  | 'full_stack'
  | 'ml_object_only'
  | 'ml_depth_only';

export interface PipelinePresetDescriptor {
  id: PipelinePresetId;
  label: string;
  shortDesc: string;
}

export const PIPELINE_PRESETS: readonly PipelinePresetDescriptor[] = [
  {
    id: 'apriltag_only',
    label: 'AprilTag Pose Only',
    shortDesc: 'Sync AprilTag 3D pose estimation',
  },
  {
    id: 'apriltag_ml_object',
    label: 'AprilTag + ML Object (Parallel Async)',
    shortDesc: 'Sync Metal tags + async ANE object detection',
  },
  {
    id: 'apriltag_ml_depth',
    label: 'AprilTag + Monocular Depth / SLAM (Parallel Async)',
    shortDesc: 'Sync Metal tags + async ANE depth map',
  },
  {
    id: 'full_stack',
    label: 'Full Stack (AprilTag + Object + Depth)',
    shortDesc: 'Single capture feeding pose, objects & depth',
  },
  {
    id: 'ml_object_only',
    label: 'ML Object Only',
    shortDesc: 'Dedicated 2D object detection (non-pose)',
  },
  {
    id: 'ml_depth_only',
    label: 'Monocular Depth Only',
    shortDesc: 'Dedicated monocular depth / SLAM (non-pose)',
  },
] as const;

export const STAGE_KIND_OPTIONS: readonly {kind: PipelineStageKind; label: string}[] = [
  {kind: 'apriltag', label: 'AprilTag'},
  {kind: 'ml_object', label: 'ML Object'},
  {kind: 'ml_depth', label: 'ML Depth'},
  {kind: 'color', label: 'Color Blob'},
] as const;

export const EXECUTION_MODE_OPTIONS: readonly {
  value: StageExecutionMode;
  label: string;
}[] = [
  {value: 'sync', label: 'Sync Parallel (Fork/Join)'},
  {value: 'async', label: 'Async Newest-Wins Lane'},
] as const;

export const COMPUTE_UNIT_OPTIONS: readonly {
  value: MlComputeUnits;
  label: string;
}[] = [
  {
    value: 'cpu_and_ne',
    label: 'CPU + Neural Engine (Recommended — keeps GPU free for Metal AprilTags)',
  },
  {value: 'all', label: 'All (CPU + GPU + Neural Engine)'},
  {value: 'cpu_and_gpu', label: 'CPU + GPU'},
  {value: 'cpu_only', label: 'CPU Only'},
] as const;

export const ML_RESIZE_MODE_OPTIONS: readonly {
  value: MlResizeMode;
  label: string;
}[] = [
  {value: 'letterbox', label: 'Letterbox (Keep Aspect)'},
  {value: 'stretch', label: 'Stretch'},
] as const;

export const ML_OBJECT_OUTPUT_FORMAT_OPTIONS: readonly {
  value: MlObjectOutputFormat;
  label: string;
}[] = [
  {value: 'auto', label: 'Auto-Detect'},
  {value: 'coreml_nms', label: 'CoreML Built-in NMS'},
  {value: 'yolov8', label: 'YOLOv8 / YOLO11'},
  {value: 'yolov5', label: 'YOLOv5'},
  {value: 'rtdetr', label: 'RT-DETR'},
] as const;

export const ML_DEPTH_OUTPUT_FORMAT_OPTIONS: readonly {
  value: MlDepthOutputFormat;
  label: string;
}[] = [
  {value: 'auto', label: 'Auto'},
  {value: 'inverse_depth', label: 'Inverse Depth (Disparity)'},
  {value: 'metric_m', label: 'Metric Depth (meters)'},
  {value: 'relative', label: 'Relative Depth'},
] as const;

export const COLOR_SPACE_OPTIONS: readonly {
  value: ColorBlobSpace;
  label: string;
}[] = [
  {value: 'hsv', label: 'HSV (Hue 0–360°, S/V 0–255)'},
  {value: 'rgb', label: 'RGB (0–255)'},
  {value: 'luma', label: 'Luma / Grayscale (0–255)'},
] as const;

export const DEPTH_PREVIEW_RESOLUTION_OPTIONS: readonly {
  width: number;
  height: number;
  label: string;
}[] = [
  {width: 32, height: 18, label: '32 × 18 (Low BW)'},
  {
    width: DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
    height: DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
    label: `${DEFAULT_DEPTH_PREVIEW_WIDTH_PX} × ${DEFAULT_DEPTH_PREVIEW_HEIGHT_PX} (Default)`,
  },
  {width: 64, height: 36, label: '64 × 36 (Medium)'},
  {width: 96, height: 54, label: '96 × 54 (High)'},
  {width: 128, height: 72, label: '128 × 72 (Max)'},
] as const;

export const FALLBACK_ML_RUNTIMES: readonly MlRuntimeInfo[] = [
  {
    runtime: 'coreml',
    display_name: 'Apple CoreML',
    available: true,
    supported_extensions: ['.mlpackage', '.mlmodelc', '.mlmodel'],
    status_note: 'Apple Silicon Neural Engine / GPU / CPU inference.',
  },
  {
    runtime: 'onnx',
    display_name: 'ONNX Runtime',
    available: false,
    supported_extensions: ['.onnx'],
    status_note: 'Planned — convert ONNX models to CoreML (.mlpackage) for ANE acceleration.',
  },
  {
    runtime: 'stub',
    display_name: 'Synthetic Test Stub',
    available: true,
    supported_extensions: [],
    status_note: 'Built-in deterministic stub backend for testing.',
  },
] as const;

// Default color blob HSV/luma channel starting thresholds (matches core/backends/color_blob_stage.hpp).
export const DEFAULT_HSV_S_MIN = 80;
export const DEFAULT_HSV_V_MIN = 50;
export const DEFAULT_LUMA_MIN = 180;
const BYTES_PER_KB = 1024;
const BYTES_PER_MB = 1024 * 1024;

export const CUSTOM_MODEL_OPTION_VALUE = '__custom__';

export function parseLabelsCsv(raw: string): string[] {
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

export function editLabelsDraftText(rawInput: string): {
  text: string;
  labels: string[];
  emittedJson: string;
} {
  const labels = parseLabelsCsv(rawInput);
  return {
    text: rawInput,
    labels,
    emittedJson: JSON.stringify(labels),
  };
}

export function syncLabelsDraftText(
  prevText: string,
  prevEmittedJson: string,
  nextLabels: readonly string[],
  forceReset: boolean,
): {text: string; emittedJson: string} {
  const nextJson = JSON.stringify(nextLabels);
  if (forceReset || nextJson !== prevEmittedJson) {
    return {
      text: nextLabels.join(', '),
      emittedJson: nextJson,
    };
  }
  return {
    text: prevText,
    emittedJson: prevEmittedJson,
  };
}

export function resolveSelectedModelOption(
  runtimeModels: readonly MlModelEntry[],
  modelPath: string,
): string {
  return runtimeModels.some((m) => m.path === modelPath)
    ? modelPath
    : CUSTOM_MODEL_OPTION_VALUE;
}

export function getStageKindLabel(kind: string): string {
  const found = STAGE_KIND_OPTIONS.find((k) => k.kind === kind);
  return found ? found.label : kind;
}

export function resolveAvailableRuntimes(
  mlCapabilities?: MlCapabilities,
): readonly MlRuntimeInfo[] {
  if (mlCapabilities && mlCapabilities.runtimes.length > 0) {
    return mlCapabilities.runtimes;
  }
  return FALLBACK_ML_RUNTIMES;
}

export function pickPreferredMlRuntime(mlCapabilities?: MlCapabilities): string {
  const runtimes = resolveAvailableRuntimes(mlCapabilities);
  const coreml = runtimes.find((r) => r.runtime === 'coreml' && r.available);
  if (coreml) return coreml.runtime;
  const anyAvail = runtimes.find((r) => r.available);
  return anyAvail ? anyAvail.runtime : 'coreml';
}

export function pickSuggestedModelPath(
  kind: 'ml_object' | 'ml_depth',
  runtime: string,
  mlCapabilities?: MlCapabilities,
  existingStages?: readonly PipelineStageSpec[],
): string {
  const existing = existingStages?.find(
    (s) =>
      s.kind === kind &&
      typeof s.config.model_path === 'string' &&
      s.config.model_path.trim().length > 0,
  );
  if (existing && typeof existing.config.model_path === 'string') {
    return existing.config.model_path;
  }
  const models = mlCapabilities?.models ?? [];
  if (models.length === 0) return '';
  const compatible = models.filter(
    (m) => !m.runtime || m.runtime === runtime || runtime === 'stub',
  );
  const pool = compatible.length > 0 ? compatible : models;
  if (kind === 'ml_depth') {
    const depthMatch = pool.find((m) => /depth|midas|dpt|slam/i.test(m.name));
    if (depthMatch) return depthMatch.path;
  } else {
    const objMatch = pool.find((m) => !/depth|midas|dpt/i.test(m.name));
    if (objMatch) return objMatch.path;
  }
  return '';
}

export function createAprilTagStage(id = 'apriltag'): PipelineStageSpec {
  return {
    id,
    kind: 'apriltag',
    enabled: true,
    execution_mode: 'sync',
    max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
    target_fps: MIN_STAGE_TARGET_FPS,
    config: {},
  };
}

export function createMlObjectStage(
  id = 'ml_object',
  opts?: {
    executionMode?: StageExecutionMode;
    runtime?: string;
    modelPath?: string;
    targetFps?: number;
  },
): PipelineStageSpec {
  const executionMode: StageExecutionMode = opts?.executionMode ?? 'async';
  const defaultFps =
    executionMode === 'async' ? DEFAULT_ASYNC_ML_TARGET_FPS : MIN_STAGE_TARGET_FPS;
  return {
    id,
    kind: 'ml_object',
    enabled: true,
    execution_mode: executionMode,
    max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
    target_fps: opts?.targetFps ?? defaultFps,
    config: {
      runtime: opts?.runtime ?? 'coreml',
      model_path: opts?.modelPath ?? '',
      compute_units: 'cpu_and_ne',
      resize_mode: 'letterbox',
      output_format: 'auto',
      input_width: DEFAULT_ML_INPUT_WIDTH_PX,
      input_height: DEFAULT_ML_INPUT_HEIGHT_PX,
      input_name: '',
      output_name: '',
      confidence_threshold: DEFAULT_ML_CONFIDENCE_THRESHOLD,
      nms_iou_threshold: DEFAULT_ML_NMS_IOU_THRESHOLD,
      max_detections: DEFAULT_ML_MAX_DETECTIONS,
      labels: [],
      norm_mean: [0, 0, 0],
      norm_std: [1, 1, 1],
      bgr_input: false,
    },
  };
}

export function createMlDepthStage(
  id = 'ml_depth',
  opts?: {
    executionMode?: StageExecutionMode;
    runtime?: string;
    modelPath?: string;
    targetFps?: number;
  },
): PipelineStageSpec {
  const executionMode: StageExecutionMode = opts?.executionMode ?? 'async';
  const defaultFps =
    executionMode === 'async' ? DEFAULT_ASYNC_ML_TARGET_FPS : MIN_STAGE_TARGET_FPS;
  return {
    id,
    kind: 'ml_depth',
    enabled: true,
    execution_mode: executionMode,
    max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
    target_fps: opts?.targetFps ?? defaultFps,
    config: {
      runtime: opts?.runtime ?? 'coreml',
      model_path: opts?.modelPath ?? '',
      compute_units: 'cpu_and_ne',
      resize_mode: 'stretch',
      output_format: 'auto',
      input_width: DEFAULT_ML_INPUT_WIDTH_PX,
      input_height: DEFAULT_ML_INPUT_HEIGHT_PX,
      input_name: '',
      output_name: '',
      norm_mean: [0, 0, 0],
      norm_std: [1, 1, 1],
      bgr_input: false,
      depth_scale: 1,
      depth_shift: 0,
      inverse_depth_to_meters: false,
      min_depth_clamp: 0,
      max_depth_clamp: 0,
      generate_preview: true,
      preview_width: DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
      preview_height: DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
    },
  };
}

export function createColorBlobStage(
  id = 'color',
  opts?: {executionMode?: StageExecutionMode; targetFps?: number},
): PipelineStageSpec {
  return {
    id,
    kind: 'color',
    enabled: true,
    execution_mode: opts?.executionMode ?? 'sync',
    max_result_age_ms: DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
    target_fps: opts?.targetFps ?? MIN_STAGE_TARGET_FPS,
    config: {
      label: 'blob',
      class_id: 0,
      color_space: 'hsv',
      h_min: MIN_HSV_HUE_DEG,
      h_max: MAX_HSV_HUE_DEG,
      s_min: DEFAULT_HSV_S_MIN,
      s_max: MAX_BYTE_CHANNEL,
      v_min: DEFAULT_HSV_V_MIN,
      v_max: MAX_BYTE_CHANNEL,
      r_min: MIN_BYTE_CHANNEL,
      r_max: MAX_BYTE_CHANNEL,
      g_min: MIN_BYTE_CHANNEL,
      g_max: MAX_BYTE_CHANNEL,
      b_min: MIN_BYTE_CHANNEL,
      b_max: MAX_BYTE_CHANNEL,
      luma_min: DEFAULT_LUMA_MIN,
      luma_max: MAX_BYTE_CHANNEL,
      min_area_px: DEFAULT_COLOR_BLOB_MIN_AREA_PX,
      max_area_px: 0,
      decimate: MIN_COLOR_BLOB_DECIMATE,
      max_detections: DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
    },
  };
}

export function generateUniqueStageId(
  baseKind: PipelineStageKind,
  existing: readonly PipelineStageSpec[],
): string {
  const used = new Set(existing.map((s) => s.id));
  if (!used.has(baseKind)) return baseKind;
  let n = 2;
  while (used.has(`${baseKind}_${n}`)) n++;
  return `${baseKind}_${n}`;
}

export function createStageByKind(
  kind: PipelineStageKind,
  existing: readonly PipelineStageSpec[],
  mlCapabilities?: MlCapabilities,
): PipelineStageSpec {
  const id = generateUniqueStageId(kind, existing);
  if (kind === 'apriltag') return createAprilTagStage(id);
  if (kind === 'ml_object') {
    const runtime = pickPreferredMlRuntime(mlCapabilities);
    return createMlObjectStage(id, {
      executionMode: existing.some((s) => s.enabled && s.kind === 'apriltag')
        ? 'async'
        : 'sync',
      runtime,
      modelPath: pickSuggestedModelPath('ml_object', runtime, mlCapabilities, existing),
    });
  }
  if (kind === 'ml_depth') {
    const runtime = pickPreferredMlRuntime(mlCapabilities);
    return createMlDepthStage(id, {
      executionMode: existing.some((s) => s.enabled && s.kind === 'apriltag')
        ? 'async'
        : 'sync',
      runtime,
      modelPath: pickSuggestedModelPath('ml_depth', runtime, mlCapabilities, existing),
    });
  }
  return createColorBlobStage(id);
}

export function buildPresetStages(
  presetId: PipelinePresetId,
  mlCapabilities?: MlCapabilities,
  existingStages?: readonly PipelineStageSpec[],
): PipelineStageSpec[] {
  const runtime = pickPreferredMlRuntime(mlCapabilities);
  const objPath = pickSuggestedModelPath(
    'ml_object',
    runtime,
    mlCapabilities,
    existingStages,
  );
  const depthPath = pickSuggestedModelPath(
    'ml_depth',
    runtime,
    mlCapabilities,
    existingStages,
  );

  switch (presetId) {
    case 'apriltag_only':
      return [createAprilTagStage('apriltag')];
    case 'apriltag_ml_object':
      return [
        createAprilTagStage('apriltag'),
        createMlObjectStage('ml_object', {
          executionMode: 'async',
          runtime,
          modelPath: objPath,
        }),
      ];
    case 'apriltag_ml_depth':
      return [
        createAprilTagStage('apriltag'),
        createMlDepthStage('ml_depth', {
          executionMode: 'async',
          runtime,
          modelPath: depthPath,
        }),
      ];
    case 'full_stack':
      return [
        createAprilTagStage('apriltag'),
        createMlObjectStage('ml_object', {
          executionMode: 'async',
          runtime,
          modelPath: objPath,
        }),
        createMlDepthStage('ml_depth', {
          executionMode: 'async',
          runtime,
          modelPath: depthPath,
        }),
      ];
    case 'ml_object_only':
      return [
        createMlObjectStage('ml_object', {
          executionMode: 'sync',
          runtime,
          modelPath: objPath,
        }),
      ];
    case 'ml_depth_only':
      return [
        createMlDepthStage('ml_depth', {
          executionMode: 'sync',
          runtime,
          modelPath: depthPath,
        }),
      ];
  }
}

export function clonePipelineStages(
  stages: readonly PipelineStageSpec[] | undefined,
): PipelineStageSpec[] {
  if (!Array.isArray(stages) || stages.length === 0) {
    return [createAprilTagStage('apriltag')];
  }
  return stages.map((stage) => {
    const cfg: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(stage.config ?? {})) {
      if (Array.isArray(v)) {
        cfg[k] = [...v];
      } else if (v !== null && typeof v === 'object') {
        cfg[k] = {...(v as Record<string, unknown>)};
      } else {
        cfg[k] = v;
      }
    }
    return {
      id: stage.id,
      kind: stage.kind,
      enabled: stage.enabled,
      execution_mode: stage.execution_mode === 'async' ? 'async' : 'sync',
      max_result_age_ms:
        typeof stage.max_result_age_ms === 'number' &&
        Number.isFinite(stage.max_result_age_ms)
          ? stage.max_result_age_ms
          : DEFAULT_ASYNC_MAX_RESULT_AGE_MS,
      target_fps:
        typeof stage.target_fps === 'number' && Number.isFinite(stage.target_fps)
          ? stage.target_fps
          : MIN_STAGE_TARGET_FPS,
      config: cfg,
    };
  });
}

export function stagesEqual(
  a: readonly PipelineStageSpec[],
  b: readonly PipelineStageSpec[],
): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function readStringConfig(
  config: Record<string, unknown>,
  key: string,
  fallback: string,
): string {
  const v = config[key];
  return typeof v === 'string' ? v : fallback;
}

export function readNumberConfig(
  config: Record<string, unknown>,
  key: string,
  fallback: number,
): number {
  const v = config[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

export function readBooleanConfig(
  config: Record<string, unknown>,
  key: string,
  fallback: boolean,
): boolean {
  const v = config[key];
  return typeof v === 'boolean' ? v : fallback;
}

export function readTripletConfig(
  config: Record<string, unknown>,
  key: string,
  fallback: readonly [number, number, number],
): [number, number, number] {
  const v = config[key];
  if (Array.isArray(v) && v.length >= 3) {
    return [
      typeof v[0] === 'number' && Number.isFinite(v[0]) ? v[0] : fallback[0],
      typeof v[1] === 'number' && Number.isFinite(v[1]) ? v[1] : fallback[1],
      typeof v[2] === 'number' && Number.isFinite(v[2]) ? v[2] : fallback[2],
    ];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

export function readStringArrayConfig(
  config: Record<string, unknown>,
  key: string,
): string[] {
  const v = config[key];
  if (!Array.isArray(v)) return [];
  return v.filter((item): item is string => typeof item === 'string');
}

export const APRILTAG_POSE_OVERRIDE_KEYS = [
  'reject_single_tag_poses',
  'max_single_tag_ambiguity',
  'high_ambiguity_warning_threshold',
  'single_tag_trust_scale',
  'max_tag_range_m',
  'max_reproj_error_px',
] as const;

export interface EffectiveAprilTagPoseConfig {
  reject_single_tag_poses: boolean;
  max_single_tag_ambiguity: number;
  high_ambiguity_warning_threshold: number;
  single_tag_trust_scale: number;
  max_tag_range_m: number;
  max_reproj_error_px: number;
  overrideCount: number;
}

export function resolveEffectiveAprilTagPoseConfig(
  stageConfig: Record<string, unknown>,
  detector: Partial<DetectorSettings> | undefined,
): EffectiveAprilTagPoseConfig {
  let overrideCount = 0;
  for (const key of APRILTAG_POSE_OVERRIDE_KEYS) {
    if (stageConfig[key] !== undefined) overrideCount += 1;
  }
  const baseReject = Boolean(detector?.reject_single_tag_poses);
  const baseMaxAmb =
    typeof detector?.max_single_tag_ambiguity === 'number' &&
    Number.isFinite(detector.max_single_tag_ambiguity)
      ? detector.max_single_tag_ambiguity
      : DEFAULT_MAX_SINGLE_TAG_AMBIGUITY;
  const baseWarnAmb =
    typeof detector?.high_ambiguity_warning_threshold === 'number' &&
    Number.isFinite(detector.high_ambiguity_warning_threshold)
      ? detector.high_ambiguity_warning_threshold
      : DEFAULT_HIGH_AMBIGUITY_WARN;
  const baseTrustScale =
    typeof detector?.single_tag_trust_scale === 'number' &&
    Number.isFinite(detector.single_tag_trust_scale)
      ? detector.single_tag_trust_scale
      : DEFAULT_SINGLE_TAG_TRUST_SCALE;
  const baseMaxRangeM =
    typeof detector?.max_tag_range_m === 'number' &&
    Number.isFinite(detector.max_tag_range_m)
      ? detector.max_tag_range_m
      : DEFAULT_MAX_TAG_RANGE_M;
  const baseMaxReprojPx =
    typeof detector?.max_reproj_error_px === 'number' &&
    Number.isFinite(detector.max_reproj_error_px)
      ? detector.max_reproj_error_px
      : DEFAULT_MAX_REPROJ_ERROR_PX;

  return {
    reject_single_tag_poses: readBooleanConfig(
      stageConfig,
      'reject_single_tag_poses',
      baseReject,
    ),
    max_single_tag_ambiguity: readNumberConfig(
      stageConfig,
      'max_single_tag_ambiguity',
      baseMaxAmb,
    ),
    high_ambiguity_warning_threshold: readNumberConfig(
      stageConfig,
      'high_ambiguity_warning_threshold',
      baseWarnAmb,
    ),
    single_tag_trust_scale: readNumberConfig(
      stageConfig,
      'single_tag_trust_scale',
      baseTrustScale,
    ),
    max_tag_range_m: readNumberConfig(stageConfig, 'max_tag_range_m', baseMaxRangeM),
    max_reproj_error_px: readNumberConfig(
      stageConfig,
      'max_reproj_error_px',
      baseMaxReprojPx,
    ),
    overrideCount,
  };
}

export function clearAprilTagPoseOverrides(
  stageConfig: Record<string, unknown>,
): Record<string, unknown> {
  const next: Record<string, unknown> = {...stageConfig};
  for (const key of APRILTAG_POSE_OVERRIDE_KEYS) {
    delete next[key];
  }
  return next;
}

export interface PipelineValidationResult {
  valid: boolean;
  error: string | null;
  stageErrors: Record<number, string>;
}

export function validatePipelineStages(
  stages: readonly PipelineStageSpec[],
): PipelineValidationResult {
  const stageErrors: Record<number, string> = {};
  if (stages.length === 0) {
    return {
      valid: false,
      error: 'Pipeline must contain at least one stage.',
      stageErrors,
    };
  }
  if (!stages.some((s) => s.enabled)) {
    return {
      valid: false,
      error: 'Enable at least one pipeline stage before applying.',
      stageErrors,
    };
  }

  const seenIds = new Set<string>();
  let firstError: string | null = null;
  const recordErr = (idx: number, msg: string) => {
    if (!stageErrors[idx]) stageErrors[idx] = msg;
    if (!firstError) firstError = msg;
  };

  for (let i = 0; i < stages.length; i++) {
    const s = stages[i];
    const trimmedId = s.id.trim();
    if (!trimmedId) {
      recordErr(i, `Stage #${i + 1}: stage ID cannot be empty.`);
    } else if (seenIds.has(trimmedId)) {
      recordErr(i, `Duplicate stage ID "${trimmedId}" — IDs must be unique.`);
    } else {
      seenIds.add(trimmedId);
    }

    if (s.target_fps !== undefined) {
      if (
        typeof s.target_fps !== 'number' ||
        !Number.isFinite(s.target_fps) ||
        s.target_fps < MIN_STAGE_TARGET_FPS ||
        s.target_fps > MAX_STAGE_TARGET_FPS
      ) {
        recordErr(
          i,
          `${trimmedId || `Stage #${i + 1}`}: Target FPS must be ${MIN_STAGE_TARGET_FPS}–${MAX_STAGE_TARGET_FPS} (0 = full camera FPS).`,
        );
      }
    }

    if (s.execution_mode === 'async') {
      const age = s.max_result_age_ms;
      if (
        typeof age !== 'number' ||
        !Number.isFinite(age) ||
        age < MIN_ASYNC_MAX_RESULT_AGE_MS ||
        age > MAX_ASYNC_MAX_RESULT_AGE_MS
      ) {
        recordErr(
          i,
          `${trimmedId || `Stage #${i + 1}`}: Max Result Age must be ${MIN_ASYNC_MAX_RESULT_AGE_MS}–${MAX_ASYNC_MAX_RESULT_AGE_MS} ms.`,
        );
      }
    }

    const cfg = s.config ?? {};
    if (s.kind === 'apriltag') {
      if (
        cfg.reject_single_tag_poses !== undefined &&
        typeof cfg.reject_single_tag_poses !== 'boolean'
      ) {
        recordErr(i, `${trimmedId}: Reject Single-Tag Poses must be a boolean.`);
      }
      if (cfg.max_single_tag_ambiguity !== undefined) {
        const v = cfg.max_single_tag_ambiguity;
        if (
          typeof v !== 'number' ||
          !Number.isFinite(v) ||
          v < MIN_SINGLE_TAG_AMBIGUITY ||
          v > MAX_SINGLE_TAG_AMBIGUITY
        ) {
          recordErr(
            i,
            `${trimmedId}: Max Single-Tag Ambiguity must be in ${MIN_SINGLE_TAG_AMBIGUITY.toFixed(2)}–${MAX_SINGLE_TAG_AMBIGUITY.toFixed(2)}.`,
          );
        }
      }
      if (cfg.high_ambiguity_warning_threshold !== undefined) {
        const v = cfg.high_ambiguity_warning_threshold;
        if (
          typeof v !== 'number' ||
          !Number.isFinite(v) ||
          v < MIN_HIGH_AMBIGUITY_WARN ||
          v > MAX_HIGH_AMBIGUITY_WARN
        ) {
          recordErr(
            i,
            `${trimmedId}: Ambiguity Warning Threshold must be in ${MIN_HIGH_AMBIGUITY_WARN.toFixed(2)}–${MAX_HIGH_AMBIGUITY_WARN.toFixed(2)}.`,
          );
        }
      }
      if (cfg.single_tag_trust_scale !== undefined) {
        const v = cfg.single_tag_trust_scale;
        if (
          typeof v !== 'number' ||
          !Number.isFinite(v) ||
          v < MIN_SINGLE_TAG_TRUST_SCALE ||
          v > MAX_SINGLE_TAG_TRUST_SCALE
        ) {
          recordErr(
            i,
            `${trimmedId}: Single-Tag Fusion Weight must be in ${MIN_SINGLE_TAG_TRUST_SCALE.toFixed(2)}–${MAX_SINGLE_TAG_TRUST_SCALE.toFixed(2)}.`,
          );
        }
      }
      if (cfg.max_tag_range_m !== undefined) {
        const v = cfg.max_tag_range_m;
        if (
          typeof v !== 'number' ||
          !Number.isFinite(v) ||
          v < MIN_MAX_TAG_RANGE_M ||
          v > MAX_MAX_TAG_RANGE_M
        ) {
          recordErr(
            i,
            `${trimmedId}: Max Tag Range must be in ${MIN_MAX_TAG_RANGE_M.toFixed(1)}–${MAX_MAX_TAG_RANGE_M.toFixed(1)} m.`,
          );
        }
      }
      if (cfg.max_reproj_error_px !== undefined) {
        const v = cfg.max_reproj_error_px;
        if (
          typeof v !== 'number' ||
          !Number.isFinite(v) ||
          v < MIN_MAX_REPROJ_ERROR_PX ||
          v > MAX_MAX_REPROJ_ERROR_PX
        ) {
          recordErr(
            i,
            `${trimmedId}: Max Reprojection Error must be in ${MIN_MAX_REPROJ_ERROR_PX.toFixed(1)}–${MAX_MAX_REPROJ_ERROR_PX.toFixed(1)} px.`,
          );
        }
      }
    } else if (s.kind === 'ml_object' || s.kind === 'ml_depth') {
      const inW = readNumberConfig(cfg, 'input_width', DEFAULT_ML_INPUT_WIDTH_PX);
      const inH = readNumberConfig(cfg, 'input_height', DEFAULT_ML_INPUT_HEIGHT_PX);
      if (
        !Number.isInteger(inW) ||
        inW < MIN_ML_INPUT_DIMENSION_PX ||
        inW > MAX_ML_INPUT_DIMENSION_PX ||
        !Number.isInteger(inH) ||
        inH < MIN_ML_INPUT_DIMENSION_PX ||
        inH > MAX_ML_INPUT_DIMENSION_PX
      ) {
        recordErr(
          i,
          `${trimmedId}: Input dimensions must be integers in ${MIN_ML_INPUT_DIMENSION_PX}–${MAX_ML_INPUT_DIMENSION_PX} px.`,
        );
      }

      const rawStd = cfg.norm_std;
      if (Array.isArray(rawStd) && rawStd.length === 3) {
        if (rawStd.some((v) => typeof v !== 'number' || !Number.isFinite(v) || v <= 0)) {
          recordErr(i, `${trimmedId}: Normalization std values must be finite and > 0.`);
        }
      }
      const rawMean = cfg.norm_mean;
      if (Array.isArray(rawMean) && rawMean.length === 3) {
        if (rawMean.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
          recordErr(i, `${trimmedId}: Normalization mean values must be finite numbers.`);
        }
      }

      if (s.kind === 'ml_object') {
        const conf = readNumberConfig(
          cfg,
          'confidence_threshold',
          DEFAULT_ML_CONFIDENCE_THRESHOLD,
        );
        const iou = readNumberConfig(
          cfg,
          'nms_iou_threshold',
          DEFAULT_ML_NMS_IOU_THRESHOLD,
        );
        const maxDet = readNumberConfig(
          cfg,
          'max_detections',
          DEFAULT_ML_MAX_DETECTIONS,
        );
        if (conf < 0 || conf > 1) {
          recordErr(i, `${trimmedId}: Confidence threshold must be between 0.0 and 1.0.`);
        }
        if (iou < 0 || iou > 1) {
          recordErr(i, `${trimmedId}: NMS IoU threshold must be between 0.0 and 1.0.`);
        }
        if (!Number.isInteger(maxDet) || maxDet < 1 || maxDet > MAX_ML_DETECTIONS) {
          recordErr(
            i,
            `${trimmedId}: Max detections must be an integer in 1–${MAX_ML_DETECTIONS}.`,
          );
        }
      } else {
        const scale = readNumberConfig(cfg, 'depth_scale', 1);
        const minClamp = readNumberConfig(cfg, 'min_depth_clamp', 0);
        const maxClamp = readNumberConfig(cfg, 'max_depth_clamp', 0);
        const prevW = readNumberConfig(
          cfg,
          'preview_width',
          DEFAULT_DEPTH_PREVIEW_WIDTH_PX,
        );
        const prevH = readNumberConfig(
          cfg,
          'preview_height',
          DEFAULT_DEPTH_PREVIEW_HEIGHT_PX,
        );
        if (scale === 0) {
          recordErr(i, `${trimmedId}: Depth scale cannot be 0.`);
        }
        if (minClamp < 0 || maxClamp < 0 || (maxClamp > 0 && maxClamp < minClamp)) {
          recordErr(
            i,
            `${trimmedId}: Min/Max depth clamps must be >= 0 with Max >= Min (or 0 to disable).`,
          );
        }
        if (
          !Number.isInteger(prevW) ||
          prevW < MIN_DEPTH_PREVIEW_DIMENSION_PX ||
          prevW > MAX_DEPTH_PREVIEW_DIMENSION_PX ||
          !Number.isInteger(prevH) ||
          prevH < MIN_DEPTH_PREVIEW_DIMENSION_PX ||
          prevH > MAX_DEPTH_PREVIEW_DIMENSION_PX
        ) {
          recordErr(
            i,
            `${trimmedId}: Preview grid dimensions must be ${MIN_DEPTH_PREVIEW_DIMENSION_PX}–${MAX_DEPTH_PREVIEW_DIMENSION_PX}.`,
          );
        }
      }
    } else if (s.kind === 'color') {
      const hMin = readNumberConfig(cfg, 'h_min', MIN_HSV_HUE_DEG);
      const hMax = readNumberConfig(cfg, 'h_max', MAX_HSV_HUE_DEG);
      if (
        hMin < MIN_HSV_HUE_DEG ||
        hMin > MAX_HSV_HUE_DEG ||
        hMax < MIN_HSV_HUE_DEG ||
        hMax > MAX_HSV_HUE_DEG
      ) {
        recordErr(i, `${trimmedId}: Hue bounds must be in 0–360°.`);
      }
      const bytePairs: [string, string, string][] = [
        ['s_min', 's_max', 'Saturation'],
        ['v_min', 'v_max', 'Value'],
        ['r_min', 'r_max', 'Red'],
        ['g_min', 'g_max', 'Green'],
        ['b_min', 'b_max', 'Blue'],
        ['luma_min', 'luma_max', 'Luma'],
      ];
      for (const [kMin, kMax, chLabel] of bytePairs) {
        const lo = readNumberConfig(cfg, kMin, MIN_BYTE_CHANNEL);
        const hi = readNumberConfig(cfg, kMax, MAX_BYTE_CHANNEL);
        if (
          lo < MIN_BYTE_CHANNEL ||
          lo > MAX_BYTE_CHANNEL ||
          hi < MIN_BYTE_CHANNEL ||
          hi > MAX_BYTE_CHANNEL ||
          lo > hi
        ) {
          recordErr(
            i,
            `${trimmedId}: ${chLabel} bounds must be in 0–255 with Min <= Max.`,
          );
        }
      }
      const minArea = readNumberConfig(
        cfg,
        'min_area_px',
        DEFAULT_COLOR_BLOB_MIN_AREA_PX,
      );
      const maxArea = readNumberConfig(cfg, 'max_area_px', 0);
      const decimate = readNumberConfig(cfg, 'decimate', MIN_COLOR_BLOB_DECIMATE);
      const maxDet = readNumberConfig(
        cfg,
        'max_detections',
        DEFAULT_COLOR_BLOB_MAX_DETECTIONS,
      );
      if (minArea < 0 || maxArea < 0 || (maxArea > 0 && maxArea < minArea)) {
        recordErr(
          i,
          `${trimmedId}: Area bounds must be >= 0 with Max >= Min (or 0 for unlimited).`,
        );
      }
      if (
        !Number.isInteger(decimate) ||
        decimate < MIN_COLOR_BLOB_DECIMATE ||
        decimate > MAX_COLOR_BLOB_DECIMATE
      ) {
        recordErr(
          i,
          `${trimmedId}: Decimate must be ${MIN_COLOR_BLOB_DECIMATE}–${MAX_COLOR_BLOB_DECIMATE}.`,
        );
      }
      if (!Number.isInteger(maxDet) || maxDet < 1 || maxDet > MAX_COLOR_BLOB_DETECTIONS) {
        recordErr(
          i,
          `${trimmedId}: Max detections must be 1–${MAX_COLOR_BLOB_DETECTIONS}.`,
        );
      }
    }
  }

  return {
    valid: firstError === null,
    error: firstError,
    stageErrors,
  };
}

export function formatModelSize(sizeBytes: number): string {
  if (!Number.isFinite(sizeBytes) || sizeBytes <= 0) return '0 B';
  if (sizeBytes >= BYTES_PER_MB) {
    return `${(sizeBytes / BYTES_PER_MB).toFixed(1)} MB`;
  }
  if (sizeBytes >= BYTES_PER_KB) {
    return `${Math.round(sizeBytes / BYTES_PER_KB)} KB`;
  }
  return `${Math.round(sizeBytes)} B`;
}

function formatTargetFpsCap(targetFps: number): string {
  return Number.isInteger(targetFps) ? String(targetFps) : targetFps.toFixed(1);
}

export function formatStageTelemetry(
  telemetry: StageExecutionTelemetry | undefined,
  frameSeq: number,
  targetFps = MIN_STAGE_TARGET_FPS,
): {
  latencyText: string;
  fpsText: string;
  modeText: string;
  lagText: string;
  outputText: string;
  errorText: string;
  severity: 'ok' | 'fault' | 'neutral';
} {
  const hasCap = Number.isFinite(targetFps) && targetFps > 0;
  if (!telemetry) {
    return {
      latencyText: '— ms',
      fpsText: hasCap ? `— / ${formatTargetFpsCap(targetFps)} fps` : '— fps',
      modeText: 'IDLE',
      lagText: 'Δseq —',
      outputText: '— out',
      errorText: '',
      severity: 'neutral',
    };
  }
  const ms = telemetry.process_us / US_PER_MS;
  const hasActualFps =
    typeof telemetry.actual_fps === 'number' &&
    Number.isFinite(telemetry.actual_fps) &&
    telemetry.actual_fps > 0;
  const fpsText = hasActualFps
    ? hasCap
      ? `${telemetry.actual_fps!.toFixed(1)} / ${formatTargetFpsCap(targetFps)} fps`
      : `${telemetry.actual_fps!.toFixed(1)} fps`
    : hasCap
      ? `— / ${formatTargetFpsCap(targetFps)} fps`
      : '— fps';
  const lag =
    telemetry.source_sequence > 0 && frameSeq >= telemetry.source_sequence
      ? frameSeq - telemetry.source_sequence
      : 0;
  const outputUnit =
    telemetry.kind === 'apriltag'
      ? telemetry.output_count === 1
        ? 'tag'
        : 'tags'
      : telemetry.kind === 'ml_depth'
        ? telemetry.output_count > 0
          ? 'depth'
          : 'no depth'
        : telemetry.output_count === 1
          ? 'det'
          : 'dets';
  return {
    latencyText: `${ms.toFixed(1)} ms`,
    fpsText,
    modeText: telemetry.execution_mode === 'async' ? 'ASYNC' : 'SYNC',
    lagText: `Δseq ${lag}`,
    outputText:
      telemetry.kind === 'ml_depth'
        ? outputUnit
        : `${telemetry.output_count} ${outputUnit}`,
    errorText: telemetry.error,
    severity: telemetry.success ? 'ok' : 'fault',
  };
}

const CATALOG_STAGE_TOP_LEVEL_KEYS = new Set<string>([
  'execution_mode',
  'target_fps',
  'max_result_age_ms',
  'id',
  'kind',
  'enabled',
  'config',
]);

/**
 * Applies an installed catalog model asset and its `recommended_config` onto
 * the pipeline draft, lifting top-level `PipelineStageSpec` scheduling keys
 * (`execution_mode`, `target_fps`, `max_result_age_ms`) onto the stage itself
 * so they apply cleanly without leaking into `stage.config`.
 */
export function applyCatalogModelToStages(
  stages: readonly PipelineStageSpec[],
  asset: CatalogAssetStatus,
  mlCapabilities?: MlCapabilities,
): {stages: PipelineStageSpec[]; targetKind: PipelineStageKind} {
  const targetKind: PipelineStageKind =
    asset.kind === 'ml_depth' || asset.kind === 'ml_object'
      ? asset.kind
      : 'ml_depth';

  const topLevelPatch: Partial<
    Pick<PipelineStageSpec, 'execution_mode' | 'target_fps' | 'max_result_age_ms'>
  > = {};
  const configPatch: Record<string, unknown> = {};

  const recommended = asset.recommended_config;
  if (recommended) {
    if (
      recommended.execution_mode === 'sync' ||
      recommended.execution_mode === 'async'
    ) {
      topLevelPatch.execution_mode = recommended.execution_mode;
    }
    if (
      typeof recommended.target_fps === 'number' &&
      Number.isFinite(recommended.target_fps) &&
      recommended.target_fps >= MIN_STAGE_TARGET_FPS &&
      recommended.target_fps <= MAX_STAGE_TARGET_FPS
    ) {
      topLevelPatch.target_fps = recommended.target_fps;
    }
    if (
      typeof recommended.max_result_age_ms === 'number' &&
      Number.isFinite(recommended.max_result_age_ms) &&
      recommended.max_result_age_ms >= MIN_ASYNC_MAX_RESULT_AGE_MS &&
      recommended.max_result_age_ms <= MAX_ASYNC_MAX_RESULT_AGE_MS
    ) {
      topLevelPatch.max_result_age_ms = recommended.max_result_age_ms;
    }

    for (const [k, v] of Object.entries(recommended)) {
      if (CATALOG_STAGE_TOP_LEVEL_KEYS.has(k)) continue;
      if (Array.isArray(v)) {
        configPatch[k] = [...v];
      } else if (v !== null && typeof v === 'object') {
        configPatch[k] = {...(v as Record<string, unknown>)};
      } else {
        configPatch[k] = v;
      }
    }
  }

  configPatch.model_path = asset.name;
  if (asset.runtime) {
    configPatch.runtime = asset.runtime;
  }

  const mergeCleanConfig = (
    baseConfig: Record<string, unknown>,
  ): Record<string, unknown> => {
    const merged: Record<string, unknown> = {...baseConfig, ...configPatch};
    delete merged.execution_mode;
    delete merged.target_fps;
    delete merged.max_result_age_ms;
    return merged;
  };

  const matchIdx = stages.findIndex((s) => s.kind === targetKind);
  if (matchIdx >= 0) {
    return {
      targetKind,
      stages: stages.map((stage, i) =>
        i === matchIdx
          ? {
              ...stage,
              enabled: true,
              ...topLevelPatch,
              config: mergeCleanConfig(stage.config),
            }
          : stage,
      ),
    };
  }

  const nextStage = createStageByKind(targetKind, stages, mlCapabilities);
  return {
    targetKind,
    stages: [
      ...stages,
      {
        ...nextStage,
        enabled: true,
        ...topLevelPatch,
        config: mergeCleanConfig(nextStage.config),
      },
    ],
  };
}

export function filterModelsForRuntime(
  models: readonly MlModelEntry[],
  runtime: string,
): readonly MlModelEntry[] {
  if (!runtime || runtime === 'stub') return models;
  return models.filter((m) => !m.runtime || m.runtime === runtime);
}

export interface UploadStatusState {
  tone: 'neutral' | 'ok' | 'fault';
  text: string;
}

export interface ModelUploadFlowCallbacks {
  onUploadModel: (file: File) => Promise<MlModelUploadResponse | null>;
  onRefreshModels: () => Promise<MlCapabilities | null>;
  onStatus: (status: UploadStatusState) => void;
  onSelectModel?: (patch: {model_path: string; runtime?: string}) => void;
  getLastError?: () => string | null;
}

export async function runModelFileUpload(
  file: File,
  callbacks: ModelUploadFlowCallbacks,
): Promise<MlModelUploadResponse | null> {
  callbacks.onStatus({tone: 'neutral', text: `Uploading ${file.name}…`});
  try {
    const res = await callbacks.onUploadModel(file);
    if (res?.model) {
      callbacks.onStatus({
        tone: 'ok',
        text: `Uploaded ${res.model.name} (${formatModelSize(res.model.size_bytes)}).`,
      });
      if (
        !Array.isArray(res.models) ||
        !res.models.some((m) => m.path === res.model.path)
      ) {
        await callbacks.onRefreshModels();
      }
      callbacks.onSelectModel?.({
        model_path: res.model.path,
        ...(res.model.runtime ? {runtime: res.model.runtime} : {}),
      });
      return res;
    }
    callbacks.onStatus({
      tone: 'fault',
      text: callbacks.getLastError?.() || `Upload failed for ${file.name}.`,
    });
    return null;
  } catch (err) {
    const msg =
      err instanceof Error && err.message
        ? err.message
        : `Upload failed for ${file.name}.`;
    callbacks.onStatus({tone: 'fault', text: msg});
    return null;
  }
}

export async function runModelFolderUpload(
  files: FileList | readonly File[],
  callbacks: ModelUploadFlowCallbacks,
  options?: PackageBundleOptions,
): Promise<MlModelUploadResponse | null> {
  const fileArray = Array.from(files);
  if (fileArray.length === 0) return null;
  callbacks.onStatus({
    tone: 'neutral',
    text: `Packaging ${fileArray.length} ${fileArray.length === 1 ? 'file' : 'files'} as ZIP…`,
  });
  let zipFile: File;
  try {
    zipFile = await packageModelBundleDirectory(fileArray, options);
  } catch (err) {
    const msg =
      err instanceof Error && err.message
        ? err.message
        : 'Failed packaging model folder.';
    callbacks.onStatus({tone: 'fault', text: msg});
    return null;
  }
  return runModelFileUpload(zipFile, callbacks);
}
