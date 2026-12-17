import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import {ReplayVisionTransport} from '../mock/replayTransport';
import {createVisionStore, DEFAULT_OVERLAY_OPTIONS} from '../store/visionStore';
import type {AppSnapshot, CameraState, MlCapabilities, PipelineStageSpec} from '../types';
import {CameraTuningView} from './CameraTuningView';
import {
  buildPresetStages,
  createStageByKind,
  editLabelsDraftText,
  parseLabelsCsv,
  PIPELINE_PRESETS,
  PipelinesTab,
  resolveSelectedModelOption,
  runModelFolderUpload,
  syncLabelsDraftText,
  validatePipelineStages,
} from './PipelinesTab';

function makeMlCapabilities(): MlCapabilities {
  return {
    models_dir: '/Users/frc/.config/frc-vision/models',
    runtimes: [
      {
        runtime: 'coreml',
        display_name: 'Apple CoreML',
        available: true,
        supported_extensions: ['.mlpackage', '.mlmodelc', '.mlmodel'],
        status_note: 'Apple Silicon ANE / GPU ready.',
      },
      {
        runtime: 'onnx',
        display_name: 'ONNX Runtime',
        available: false,
        supported_extensions: ['.onnx'],
        status_note: 'Planned — convert to CoreML.',
      },
      {
        runtime: 'stub',
        display_name: 'Synthetic Test Stub',
        available: true,
        supported_extensions: [],
        status_note: 'Deterministic test stub.',
      },
    ],
    compute_units: ['all', 'cpu_and_ne', 'cpu_and_gpu', 'cpu_only'],
    models: [
      {
        name: 'yolov8n_frc.mlpackage',
        path: 'yolov8n_frc.mlpackage',
        runtime: 'coreml',
        format: '.mlpackage',
        size_bytes: 6_400_000,
        modified_iso: '2026-04-01T00:00:00Z',
      },
      {
        name: 'depth_anything_v2.mlpackage',
        path: 'depth_anything_v2.mlpackage',
        runtime: 'coreml',
        format: '.mlpackage',
        size_bytes: 49_200_000,
        modified_iso: '2026-04-01T00:00:00Z',
      },
    ],
  };
}

function makeCamera(overrides: Partial<CameraState> = {}): CameraState {
  return {
    stable_key: 'cam-front',
    camera_id: 0,
    name: 'front-left',
    usb_port: 'usb-1-1',
    device_id: 'dev-1',
    enabled: true,
    status: 'ok',
    os_fault: 'none',
    fault_message: '',
    port_swapped: false,
    identify_active: false,
    identify_remaining_ms: 0,
    active_backend: 'gpu-metal-dense',
    requested_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Bgra8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 2.8,
    frame_age_ms: 12,
    estimated_bitrate_kbps: 420,
    frames_captured: 200,
    frames_processed: 200,
    frames_dropped: 0,
    visible_tag_count: 2,
    requested_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    capabilities: {
      manual_exposure_supported: true,
      manual_gain_supported: true,
      notice: '',
    },
    exposure_ignored: false,
    gain_ignored: false,
    calibrated_for_resolution: true,
    active_calibration_key: '1280x720',
    calibrations: {},
    calibration_session: {
      active: false,
      resolution_key: '1280x720',
      samples_captured: 0,
      min_samples: 12,
      coverage_grid: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      scale_buckets: {near: 0, mid: 0, far: 0},
      skew_diversity_ok: false,
      ready_to_solve: false,
      guidance: '',
      last_reproj_error_px: null,
      last_quality_label: null,
      error: null,
    },
    extrinsics: {
      x_m: 0.25,
      y_m: 0.15,
      z_m: 0.5,
      roll_rad: 0,
      pitch_rad: 0,
      yaw_rad: 0,
      roll_deg: 0,
      pitch_deg: 0,
      yaw_deg: 0,
    },
    detector: {
      backend: 'metal',
      family: 'tag36h11',
      quad_decimate: 1,
      quad_sigma: 0,
      cpu_threads: 2,
      refine_edges: true,
      refine_photometric_interior: false,
      allow_contiguous_3bit: false,
      max_hamming: 1,
      min_decision_margin: 20,
      min_tag_px: 10,
      gpu_pipeline_mode: 'dense',
      gpu_roi_mode: 'auto_tile',
    },
    stream: {enabled: true, max_fps: 15, scale: 0.5, quality: 72},
    pose_capable: true,
    pipeline_stages: [
      {
        id: 'apriltag',
        kind: 'apriltag',
        enabled: true,
        execution_mode: 'sync',
        max_result_age_ms: 1000,
        target_fps: 0,
        config: {},
      },
      {
        id: 'ml_object',
        kind: 'ml_object',
        enabled: true,
        execution_mode: 'async',
        max_result_age_ms: 800,
        target_fps: 15,
        config: {
          runtime: 'coreml',
          model_path: 'yolov8n_frc.mlpackage',
          compute_units: 'cpu_and_ne',
          resize_mode: 'letterbox',
          output_format: 'yolov8',
          input_width: 640,
          input_height: 640,
          confidence_threshold: 0.45,
          nms_iou_threshold: 0.45,
          max_detections: 32,
          labels: ['gamepiece', 'robot'],
          norm_mean: [0, 0, 0],
          norm_std: [1, 1, 1],
          bgr_input: false,
        },
      },
      {
        id: 'ml_depth',
        kind: 'ml_depth',
        enabled: true,
        execution_mode: 'async',
        max_result_age_ms: 1000,
        config: {
          runtime: 'coreml',
          model_path: 'depth_anything_v2.mlpackage',
          compute_units: 'cpu_and_ne',
          resize_mode: 'letterbox',
          output_format: 'inverse_depth',
          input_width: 518,
          input_height: 518,
          depth_scale: 1.5,
          depth_shift: 0.1,
          inverse_depth_to_meters: true,
          min_depth_clamp: 0.3,
          max_depth_clamp: 10.0,
          generate_preview: true,
          preview_width: 48,
          preview_height: 27,
          norm_mean: [0.485, 0.456, 0.406],
          norm_std: [0.229, 0.224, 0.225],
          bgr_input: false,
        },
      },
      {
        id: 'color',
        kind: 'color',
        enabled: true,
        execution_mode: 'sync',
        max_result_age_ms: 1000,
        config: {
          label: 'orange_note',
          class_id: 3,
          color_space: 'hsv',
          h_min: 10,
          h_max: 35,
          s_min: 100,
          s_max: 255,
          v_min: 80,
          v_max: 255,
          min_area_px: 80,
          max_area_px: 0,
          decimate: 2,
          max_detections: 12,
        },
      },
    ],
    latest_result: {
      camera_id: 0,
      camera_name: 'front-left',
      sequence: 100,
      capture_ns: 500000,
      frame_age_ms: 12,
      process_us: 2800,
      gpu_us: 1200,
      width: 1280,
      height: 720,
      backend: 'gpu-metal-dense',
      tracked_with_esm: false,
      success: true,
      error: '',
      calibrated_for_resolution: true,
      unknown_tag_ids: [],
      is_single_tag: false,
      pose_trust: 'multi_tag',
      tags: [],
      objects: [],
      pose: {
        valid: true,
        timestamp_ns: 500000,
        x_m: 1,
        y_m: 2,
        z_m: 0,
        yaw_rad: 0,
        qw: 1,
        qx: 0,
        qy: 0,
        qz: 0,
        x_std_m: 0.03,
        y_std_m: 0.03,
        yaw_std_rad: 0.02,
        reproj_rms_px: 0.25,
        ambiguity_ratio: 0.04,
        tag_count: 2,
        rejected_tag_count: 0,
        used_imu_prior: false,
      },
      stage_results: [
        {
          stage_id: 'apriltag',
          kind: 'apriltag',
          execution_mode: 'sync',
          success: true,
          error: '',
          process_us: 1900,
          actual_fps: 59.8,
          source_sequence: 100,
          source_capture_ns: 500000,
          output_count: 2,
        },
        {
          stage_id: 'ml_object',
          kind: 'ml_object',
          execution_mode: 'async',
          success: true,
          error: '',
          process_us: 4200,
          actual_fps: 14.8,
          source_sequence: 98,
          source_capture_ns: 468000,
          output_count: 3,
        },
        {
          stage_id: 'ml_depth',
          kind: 'ml_depth',
          execution_mode: 'async',
          success: false,
          error: 'model_not_found',
          process_us: 200,
          source_sequence: 99,
          source_capture_ns: 484000,
          output_count: 0,
        },
      ],
    },
    ...overrides,
  };
}

function makeSnapshot(camera: CameraState): AppSnapshot {
  return {
    version: '1.0.0',
    gpu_available: true,
    match_lock: false,
    unsaved_changes: false,
    config_path: '/tmp/config.json',
    bandwidth_kbps: 420,
    bandwidth_cap_kbps: 4000,
    active_fault_scenario: 'none',
    active_fault_camera: null,
    system_health: {
      os_uptime_s: 14820,
      process_uptime_s: 3420,
      rebooted_recently: false,
      thermal_state: 'Nominal',
      cpu_pct: 12,
      memory_mb: 256,
    },
    field: {
      name: '2026 FRC Rebuilt Welded',
      length_m: 16.541,
      width_m: 8.069,
      tags: [],
    },
    nt4: {
      enabled: true,
      connected: true,
      clock_synced: true,
      resolved_address: '10.56.87.2:5810',
      server_host: '',
      server_port: 5810,
      team_number: 5687,
      table_prefix: '/vision',
      publishing_active: true,
      last_publish_age_ms: 15,
      server_offset_us: 0,
      frames_published: 120,
      warning: null,
    },
    clock_sync: {
      shared_clock: true,
      clock_domain: 'Monotonic',
      spread_ms: 1.4,
      warning: null,
    },
    fusion: {
      valid: true,
      pose_2d: {x_m: 1, y_m: 2, yaw_rad: 0},
      pose_3d: {x_m: 1, y_m: 2, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      x_std_m: 0.03,
      y_std_m: 0.03,
      yaw_std_rad: 0.02,
      contributing_cameras: [camera.name],
      contributing_camera_keys: [camera.stable_key],
      per_camera_poses: [],
      max_disagreement_m: 0,
      max_disagreement_deg: 0,
      disagreement_threshold_m: 0.25,
      disagreement_threshold_deg: 8,
      disagreement_alert: false,
    },
    devices: [],
    recording: {output_dir: '/tmp/rec', frames_written: 0, bytes_written: 0},
    ml_capabilities: makeMlCapabilities(),
    cameras: [camera],
  };
}

describe('PipelinesTab presets, validation, rendering, and CameraTuningView integration', () => {
  it('builds valid stage lists for all 6 Quick Pipeline Presets and auto-suggests matching discovered models', () => {
    const caps = makeMlCapabilities();
    expect(PIPELINE_PRESETS).toHaveLength(6);

    const aprilOnly = buildPresetStages('apriltag_only', caps);
    expect(aprilOnly.map((s) => [s.kind, s.execution_mode])).toEqual([['apriltag', 'sync']]);
    expect(aprilOnly[0].target_fps).toBe(0);

    const tagObj = buildPresetStages('apriltag_ml_object', caps);
    expect(tagObj.map((s) => [s.kind, s.execution_mode])).toEqual([
      ['apriltag', 'sync'],
      ['ml_object', 'async'],
    ]);
    expect(tagObj[0].target_fps).toBe(0);
    expect(tagObj[1].target_fps).toBe(15);
    expect(tagObj[1].config.compute_units).toBe('cpu_and_ne');
    expect(tagObj[1].config.model_path).toBe('yolov8n_frc.mlpackage');

    const tagDepth = buildPresetStages('apriltag_ml_depth', caps);
    expect(tagDepth.map((s) => [s.kind, s.execution_mode])).toEqual([
      ['apriltag', 'sync'],
      ['ml_depth', 'async'],
    ]);
    expect(tagDepth[0].target_fps).toBe(0);
    expect(tagDepth[1].target_fps).toBe(15);
    expect(tagDepth[1].config.resize_mode).toBe('stretch');
    expect(tagDepth[1].config.model_path).toBe('depth_anything_v2.mlpackage');

    const fullStack = buildPresetStages('full_stack', caps);
    expect(fullStack.map((s) => [s.kind, s.execution_mode])).toEqual([
      ['apriltag', 'sync'],
      ['ml_object', 'async'],
      ['ml_depth', 'async'],
    ]);
    expect(fullStack.map((s) => s.target_fps)).toEqual([0, 15, 15]);
    expect(fullStack[2].config.resize_mode).toBe('stretch');

    const objOnly = buildPresetStages('ml_object_only', caps);
    expect(objOnly.map((s) => [s.kind, s.execution_mode])).toEqual([['ml_object', 'sync']]);

    const depthOnly = buildPresetStages('ml_depth_only', caps);
    expect(depthOnly.map((s) => [s.kind, s.execution_mode])).toEqual([['ml_depth', 'sync']]);

    for (const preset of PIPELINE_PRESETS) {
      const stages = buildPresetStages(preset.id, caps);
      expect(validatePipelineStages(stages).valid).toBe(true);
    }
  });

  it('fails closed on empty stages, all-disabled stages, duplicate/empty IDs, and out-of-range ML/depth/color fields', () => {
    expect(validatePipelineStages([]).valid).toBe(false);
    expect(
      validatePipelineStages([
        {id: 'apriltag', kind: 'apriltag', enabled: false, execution_mode: 'sync', config: {}},
      ]).valid,
    ).toBe(false);

    // Duplicate IDs rejected
    const dup: PipelineStageSpec[] = [
      {id: 'stage_a', kind: 'apriltag', enabled: true, execution_mode: 'sync', config: {}},
      {id: 'stage_a', kind: 'color', enabled: true, execution_mode: 'sync', config: {}},
    ];
    expect(validatePipelineStages(dup).valid).toBe(false);
    expect(validatePipelineStages(dup).error).toMatch(/Duplicate stage ID/i);

    // Zero norm_std rejected
    const badNorm = buildPresetStages('ml_object_only');
    badNorm[0].config.norm_std = [1, 0, 1];
    expect(validatePipelineStages(badNorm).valid).toBe(false);
    expect(validatePipelineStages(badNorm).error).toMatch(/Normalization std/i);

    // Invalid async max_result_age_ms rejected
    const badAge = buildPresetStages('apriltag_ml_object');
    badAge[1].max_result_age_ms = 2;
    expect(validatePipelineStages(badAge).valid).toBe(false);

    // Out-of-range target_fps rejected fail-closed
    const badFpsLow = buildPresetStages('apriltag_ml_depth');
    badFpsLow[1].target_fps = -1;
    expect(validatePipelineStages(badFpsLow).valid).toBe(false);
    expect(validatePipelineStages(badFpsLow).error).toMatch(/Target FPS/i);
    const badFpsHigh = buildPresetStages('apriltag_ml_depth');
    badFpsHigh[1].target_fps = 300;
    expect(validatePipelineStages(badFpsHigh).valid).toBe(false);

    // Hue wrap (h_min > h_max) is ALLOWED for red targets, while s_min > s_max is rejected
    const colorWrap = [createStageByKind('color', [])];
    colorWrap[0].config.h_min = 340;
    colorWrap[0].config.h_max = 20;
    expect(validatePipelineStages(colorWrap).valid).toBe(true);

    colorWrap[0].config.s_min = 200;
    colorWrap[0].config.s_max = 100;
    expect(validatePipelineStages(colorWrap).valid).toBe(false);
  });

  it('renders presets, single-capture notice, runtime badges, model store, live per-stage telemetry, and all 4 stage editors', () => {
    const cam = makeCamera();
    const caps = makeMlCapabilities();
    const html = renderToStaticMarkup(
      createElement(PipelinesTab, {
        camera: cam,
        mlCapabilities: caps,
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onUpdateConfig: async () => true,
        onSaveConfig: async () => {},
        onRefreshModels: async () => caps,
        onUploadModel: async () => null,
      }),
    );

    // Single-capture notice & presets
    expect(html).toContain('Single-Capture Shared Frame');
    expect(html).toContain('capture_ns');
    for (const preset of PIPELINE_PRESETS) {
      expect(html).toContain(preset.label);
    }

    // Runtimes & model store (file/zip + direct .mlpackage/.mlmodelc folder picker)
    expect(html).toContain('Apple CoreML Ready');
    expect(html).toContain('ONNX Runtime Planned');
    expect(html).toContain('Upload File / Zip');
    expect(html).toContain('Upload .mlpackage Folder');
    expect(html).toContain('webkitdirectory=""');
    expect(html).toContain('Accepts .mlpackage/.mlmodelc folders or .mlmodel/.onnx/.zip');
    expect(html).toContain('Refresh Models');
    expect(html).toContain('yolov8n_frc.mlpackage');
    expect(html).toContain('depth_anything_v2.mlpackage');
    // Inline stage file + folder upload pickers for ML stages
    expect(html).toContain('(.mlpackage / .mlmodelc) upload for stage ml_object');
    expect(html).toContain('(.mlpackage / .mlmodelc) upload for stage ml_depth');

    // Live per-stage telemetry (latency, actual/target FPS, SYNC/ASYNC, Δseq lag, output counts, error note)
    expect(html).toContain('1.9 ms');
    expect(html).toContain('59.8 fps');
    expect(html).toContain('14.8 / 15 fps');
    expect(html).toContain('4.2 ms');
    expect(html).toContain('Δseq 0');
    expect(html).toContain('Δseq 2');
    expect(html).toContain('3 dets');
    expect(html).toContain('model_not_found');

    // Full controls for Execution Mode, Target FPS, ML Object, ML Depth, Color Blob, and Normalization
    expect(html).toContain('Sync Parallel (Fork/Join)');
    expect(html).toContain('Async Newest-Wins Lane');
    expect(html).toContain('Target FPS');
    expect(html).toContain('0 = Full Camera FPS');
    expect(html).toContain('Max Result Age (ms)');
    expect(html).toContain('CPU + Neural Engine');
    expect(html).toContain('Output Decoder');
    expect(html).toContain('Depth Interpretation');
    expect(html).toContain('Convert Inverse Depth to Meters');
    expect(html).toContain('Preview Heatmap Grid');
    expect(html).toContain('Advanced Normalization &amp; Tensor Names');
    expect(html).toContain('BGR Input Channel Order');
    expect(html).toContain('orange_note');
    expect(html).toContain('Apply Pipeline');
    expect(html).toContain('Reset');
  });

  it('wires Pipelines tab between Capture & Stream and Detection plus Depth overlay chip in CameraTuningView', () => {
    const cam = makeCamera();
    const snapshot = makeSnapshot(cam);
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const html = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot,
        camera: cam,
        store,
        disabled: false,
        saving: false,
        overlays: DEFAULT_OVERLAY_OPTIONS,
        selectedTagId: null,
        initialTab: 'pipelines',
        onSelectCamera: () => {},
        onSelectTag: () => {},
        onToggleOverlay: () => {},
        onUpdateConfig: async () => true,
        onSaveConfig: async () => {},
        onIdentify: async () => {},
        onCaptureSnapshot: async () => {},
        onOpenCopyDialog: () => {},
        onCalibrateStart: async () => {},
        onCalibrateCapture: async () => {},
        onCalibrateSolve: async () => {},
        onCalibrateCancel: async () => {},
        onCalibrateDeleteSample: async () => {},
        onCalibrateExportJson: async () => null,
        onCalibrateImportJson: async () => null,
      }),
    );

    const captureIdx = html.indexOf('id="tab-capture"');
    const pipelinesIdx = html.indexOf('id="tab-pipelines"');
    const detectionIdx = html.indexOf('id="tab-detection"');
    expect(captureIdx).toBeGreaterThan(-1);
    expect(pipelinesIdx).toBeGreaterThan(captureIdx);
    expect(detectionIdx).toBeGreaterThan(pipelinesIdx);

    // Depth overlay toggle chip present & checked by default
    expect(html).toContain('id="cam-ov-showDepth"');
    expect(html).toContain('>Depth<');
    // Pipelines tab panel renders PipelinesTab content
    expect(html).toContain('Quick Pipeline Presets');
  });

  it('supports pipeline_stages, synthetic depth, non-pose mode, and model upload in ReplayVisionTransport', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    expect(initial.ml_capabilities?.models.length).toBeGreaterThanOrEqual(2);
    const camKey = initial.cameras[0].stable_key;

    // Empty / all-disabled stage lists rejected fail-closed
    await expect(
      replay.updateCameraConfig(camKey, {pipeline_stages: []}),
    ).rejects.toThrow(/at least one enabled stage/i);

    // Out-of-range target_fps rejected fail-closed in Replay transport
    const badTargetStages = buildPresetStages('apriltag_ml_depth', initial.ml_capabilities);
    badTargetStages[1].target_fps = 500;
    await expect(
      replay.updateCameraConfig(camKey, {pipeline_stages: badTargetStages}),
    ).rejects.toThrow(/target_fps/i);

    // Full stack preset synthesizes depth preview + valid_roi + objects + stage telemetry with actual_fps
    const fullStages = buildPresetStages('full_stack', initial.ml_capabilities);
    const updated = await replay.updateCameraConfig(camKey, {
      pipeline_stages: fullStages,
    });
    const cam = updated.cameras[0];
    expect(cam.pose_capable).toBe(true);
    expect(cam.latest_result?.depth?.valid).toBe(true);
    expect(cam.latest_result?.depth?.valid_roi).toEqual([0, 0, 1, 1]);
    expect(cam.latest_result?.depth?.preview_grid?.length).toBe(48 * 27);
    expect(cam.latest_result?.objects.length).toBeGreaterThanOrEqual(1);
    expect(cam.latest_result?.stage_results?.length).toBe(3);
    expect(cam.latest_result?.stage_results?.[0].actual_fps).toBeGreaterThan(0);
    expect(cam.latest_result?.stage_results?.[2].actual_fps).toBeLessThanOrEqual(15);

    // Depth-only mode sets pose_capable=false and pose_trust=no_apriltag
    const depthOnly = await replay.updateCameraConfig(camKey, {
      pipeline_stages: buildPresetStages('ml_depth_only', initial.ml_capabilities),
    });
    expect(depthOnly.cameras[0].pose_capable).toBe(false);
    expect(depthOnly.cameras[0].latest_result?.pose_trust).toBe('no_apriltag');
    expect(depthOnly.cameras[0].latest_result?.pose.valid).toBe(false);

    // Model upload works and rejects bad paths
    const uploaded = await replay.uploadModel(
      new File([new Uint8Array([1, 2, 3, 4])], 'custom_det.mlpackage.zip'),
    );
    expect(uploaded.model.name).toBe('custom_det.mlpackage');
    expect(uploaded.models.some((m) => m.name === 'custom_det.mlpackage')).toBe(true);

    await expect(
      replay.uploadModel(new File([new Uint8Array([1])], '../escape.mlmodel')),
    ).rejects.toThrow(/Invalid model filename/i);
  });

  it('preserves trailing commas and spaces while interactively editing Class Labels and resets cleanly on external sync', () => {
    // Simulate interactive keystrokes: "gamepiece" -> "gamepiece," -> "gamepiece, " -> "gamepiece, robot"
    let text = '';
    let emittedJson = JSON.stringify([]);

    const step1 = editLabelsDraftText('gamepiece');
    expect(step1.labels).toEqual(['gamepiece']);
    ({text, emittedJson} = syncLabelsDraftText(step1.text, step1.emittedJson, step1.labels, false));
    expect(text).toBe('gamepiece');

    const step2 = editLabelsDraftText('gamepiece,');
    expect(step2.labels).toEqual(['gamepiece']);
    ({text, emittedJson} = syncLabelsDraftText(step2.text, step2.emittedJson, step2.labels, false));
    expect(text).toBe('gamepiece,');

    const step3 = editLabelsDraftText('gamepiece, ');
    expect(step3.labels).toEqual(['gamepiece']);
    ({text, emittedJson} = syncLabelsDraftText(step3.text, step3.emittedJson, step3.labels, false));
    expect(text).toBe('gamepiece, ');

    const step4 = editLabelsDraftText('gamepiece, robot');
    expect(step4.labels).toEqual(['gamepiece', 'robot']);
    ({text, emittedJson} = syncLabelsDraftText(step4.text, step4.emittedJson, step4.labels, false));
    expect(text).toBe('gamepiece, robot');

    // External reset / preset change overwrites local draft text
    const reset = syncLabelsDraftText(text, emittedJson, ['coral', 'algae'], false);
    expect(reset.text).toBe('coral, algae');

    // Explicit forceReset (e.g. Reset button with unchanged labels) re-normalizes trailing punctuation
    const stepTrailing = editLabelsDraftText('coral, algae, ');
    const forced = syncLabelsDraftText(
      stepTrailing.text,
      stepTrailing.emittedJson,
      stepTrailing.labels,
      true,
    );
    expect(forced.text).toBe('coral, algae');
    expect(parseLabelsCsv('  note , , robot , ')).toEqual(['note', 'robot']);
  });

  it('falls back model dropdown selection to __custom__ when model_path belongs to a different runtime', () => {
    const caps = makeMlCapabilities();
    caps.models.push({
      name: 'alt_detector.onnx',
      path: 'alt_detector.onnx',
      runtime: 'onnx',
      format: '.onnx',
      size_bytes: 4_000_000,
      modified_iso: '2026-04-01T00:00:00Z',
    });

    const coremlOnlyModels = caps.models.filter((m) => m.runtime === 'coreml');
    expect(resolveSelectedModelOption(coremlOnlyModels, 'yolov8n_frc.mlpackage')).toBe(
      'yolov8n_frc.mlpackage',
    );
    expect(resolveSelectedModelOption(coremlOnlyModels, 'alt_detector.onnx')).toBe('__custom__');

    const cam = makeCamera({
      pipeline_stages: [
        {
          id: 'ml_object',
          kind: 'ml_object',
          enabled: true,
          execution_mode: 'sync',
          max_result_age_ms: 1000,
          config: {
            runtime: 'coreml',
            model_path: 'alt_detector.onnx',
            compute_units: 'cpu_and_ne',
            resize_mode: 'letterbox',
            output_format: 'auto',
            input_width: 640,
            input_height: 640,
            confidence_threshold: 0.5,
            nms_iou_threshold: 0.45,
            max_detections: 32,
            labels: ['gamepiece', 'robot'],
            norm_mean: [0, 0, 0],
            norm_std: [1, 1, 1],
            bgr_input: false,
          },
        },
      ],
    });

    const html = renderToStaticMarkup(
      createElement(PipelinesTab, {
        camera: cam,
        mlCapabilities: caps,
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onUpdateConfig: async () => true,
        onSaveConfig: async () => {},
        onRefreshModels: async () => caps,
        onUploadModel: async () => null,
      }),
    );
    // Select matches the rendered __custom__ option (not an absent onnx option), while Model Path preserves alt_detector.onnx
    expect(html).toContain('<option value="__custom__" selected="">');
    expect(html).not.toContain('value="alt_detector.onnx" selected');
    expect(html).toContain('value="alt_detector.onnx"');
    expect(html).toContain('value="gamepiece, robot"');
  });

  it('sets noValidate on the pipeline form and ensures zero HTML5 stepMismatch/range errors across all default and preset numeric inputs', () => {
    const caps = makeMlCapabilities();
    const cases: PipelineStageSpec[][] = [
      makeCamera().pipeline_stages!,
      ...PIPELINE_PRESETS.map((p) => buildPresetStages(p.id, caps)),
    ];

    for (const stages of cases) {
      const cam = makeCamera({pipeline_stages: stages});
      const html = renderToStaticMarkup(
        createElement(PipelinesTab, {
          camera: cam,
          mlCapabilities: caps,
          disabled: false,
          unsavedChanges: false,
          saving: false,
          onUpdateConfig: async () => true,
          onSaveConfig: async () => {},
          onRefreshModels: async () => caps,
          onUploadModel: async () => null,
        }),
      );

      expect(html).toMatch(/<form[^>]*\bnovalidate=""[^>]*>/i);

      const numberInputs = [...html.matchAll(/<input\b[^>]*type="number"[^>]*>/g)];
      expect(numberInputs.length).toBeGreaterThan(0);

      for (const [tag] of numberInputs) {
        const valMatch = tag.match(/\bvalue="([^"]*)"/);
        const minMatch = tag.match(/\bmin="([^"]*)"/);
        const maxMatch = tag.match(/\bmax="([^"]*)"/);
        const stepMatch = tag.match(/\bstep="([^"]*)"/);

        expect(valMatch, `numeric input missing value: ${tag}`).not.toBeNull();
        const value = Number(valMatch![1]);
        expect(Number.isFinite(value), `non-finite value in ${tag}`).toBe(true);

        if (minMatch) {
          expect(value, `value < min in ${tag}`).toBeGreaterThanOrEqual(Number(minMatch[1]));
        }
        if (maxMatch) {
          expect(value, `value > max in ${tag}`).toBeLessThanOrEqual(Number(maxMatch[1]));
        }

        const stepAttr = stepMatch ? stepMatch[1] : '1';
        if (stepAttr !== 'any') {
          const step = Number(stepAttr);
          const stepBase = minMatch ? Number(minMatch[1]) : 0;
          const stepsFromBase = (value - stepBase) / step;
          const remainder = Math.abs(stepsFromBase - Math.round(stepsFromBase));
          expect(
            remainder,
            `HTML5 stepMismatch on ${tag}: (value=${value} - base=${stepBase}) / step=${step} = ${stepsFromBase}`,
          ).toBeLessThan(1e-9);
        }
      }
    }
  });

  it('packages a .mlpackage folder into a ZIP, uploads via store/transport, refreshes models, and auto-selects on the target stage', async () => {
    const replay = new ReplayVisionTransport();
    const store = createVisionStore({
      initialMode: 'replay',
      uiThrottleMs: 0,
      createReplayTransport: () => replay,
    });
    store.start();
    try {
      const initial = await replay.refreshState();
      store.applySnapshot(initial, 1000);

      const makeBundleFile = (relPath: string, payload: string | Uint8Array): File => {
        const bytes =
          typeof payload === 'string' ? new TextEncoder().encode(payload) : payload;
        const f = new File([bytes as BlobPart], relPath.split('/').pop() || 'file');
        Object.defineProperty(f, 'webkitRelativePath', {value: relPath, configurable: true});
        return f;
      };

      const folderFiles = [
        makeBundleFile('DepthAnythingV2SmallF16.mlpackage/.DS_Store', 'junk'),
        makeBundleFile(
          'DepthAnythingV2SmallF16.mlpackage/Manifest.json',
          '{"fileFormatVersion":"1.0.0"}',
        ),
        makeBundleFile(
          'DepthAnythingV2SmallF16.mlpackage/Data/com.apple.CoreML/model.mlmodel',
          new Uint8Array([1, 2, 3, 4, 5, 6]),
        ),
      ];

      const statuses: Array<{tone: string; text: string}> = [];
      const selectedPatches: Array<{model_path: string; runtime?: string}> = [];
      let uploadedZipName = '';
      let uploadedZipMagic = 0;

      const result = await runModelFolderUpload(folderFiles, {
        onUploadModel: async (file) => {
          uploadedZipName = file.name;
          const buf = new Uint8Array(await file.arrayBuffer());
          uploadedZipMagic = new DataView(buf.buffer).getUint32(0, true);
          return store.uploadModel(file);
        },
        onRefreshModels: async () => store.refreshModels(),
        onStatus: (s) => statuses.push(s),
        onSelectModel: (patch) => selectedPatches.push(patch),
      });

      expect(result?.model.name).toBe('DepthAnythingV2SmallF16.mlpackage');
      expect(uploadedZipName).toBe('DepthAnythingV2SmallF16.mlpackage.zip');
      expect(uploadedZipMagic).toBe(0x04034b50); // PKZIP Local File Header magic
      expect(selectedPatches).toEqual([
        {model_path: 'DepthAnythingV2SmallF16.mlpackage', runtime: 'coreml'},
      ]);
      expect(
        store
          .getUiState()
          .snapshot?.ml_capabilities?.models.some(
            (m) => m.name === 'DepthAnythingV2SmallF16.mlpackage',
          ),
      ).toBe(true);
      expect(statuses[0].text).toMatch(/Packaging 3 files as ZIP/i);
      expect(statuses[1].text).toContain('Uploading DepthAnythingV2SmallF16.mlpackage.zip');
      expect(statuses[statuses.length - 1].tone).toBe('ok');
      expect(statuses[statuses.length - 1].text).toContain(
        'Uploaded DepthAnythingV2SmallF16.mlpackage',
      );
    } finally {
      store.stop();
    }
  });

  it('refreshes models when upload response omits the updated list and fails closed on invalid folders', async () => {
    const makeBundleFile = (relPath: string, payload: string): File => {
      const f = new File([new TextEncoder().encode(payload)], relPath.split('/').pop() || 'f');
      Object.defineProperty(f, 'webkitRelativePath', {value: relPath, configurable: true});
      return f;
    };

    // Fallback refresh when upload response does not list the newly uploaded model
    let refreshCalls = 0;
    const statusesOk: Array<{tone: string; text: string}> = [];
    const okRes = await runModelFolderUpload(
      [makeBundleFile('NoteDet.mlmodelc/coremldata.bin', 'abc')],
      {
        onUploadModel: async () => ({
          model: {
            name: 'NoteDet.mlmodelc',
            path: 'NoteDet.mlmodelc',
            runtime: 'coreml',
            format: '.mlmodelc',
            size_bytes: 128,
            modified_iso: '2026-04-15T00:00:00Z',
          },
          models: [],
        }),
        onRefreshModels: async () => {
          refreshCalls += 1;
          return makeMlCapabilities();
        },
        onStatus: (s) => statusesOk.push(s),
      },
    );
    expect(okRes?.model.name).toBe('NoteDet.mlmodelc');
    expect(refreshCalls).toBe(1);
    expect(statusesOk[statusesOk.length - 1].tone).toBe('ok');

    // Invalid folder extension fails closed before upload
    let uploadCalled = false;
    let selectCalled = false;
    const statusesErr: Array<{tone: string; text: string}> = [];
    const badRes = await runModelFolderUpload(
      [makeBundleFile('random_dir/model.bin', 'abc')],
      {
        onUploadModel: async () => {
          uploadCalled = true;
          return null;
        },
        onRefreshModels: async () => null,
        onStatus: (s) => statusesErr.push(s),
        onSelectModel: () => {
          selectCalled = true;
        },
      },
    );
    expect(badRes).toBeNull();
    expect(uploadCalled).toBe(false);
    expect(selectCalled).toBe(false);
    expect(statusesErr[statusesErr.length - 1].tone).toBe('fault');
    expect(statusesErr[statusesErr.length - 1].text).toMatch(/\.mlpackage or \.mlmodelc/i);
  });
});
