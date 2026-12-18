import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it} from 'vitest';
import {buildSyntheticFieldGlb} from '../mock/replaySlam';
import {ReplayVisionTransport} from '../mock/replayTransport';
import {encodeSlamCloudBinary, parseSlamCloudBinary} from '../protocol/slamBinary';
import {
  GLB_CHUNK_HEADER_BYTES,
  GLB_CHUNK_TYPE_BIN,
  GLB_CHUNK_TYPE_JSON,
  GLB_HEADER_BYTES,
  GLB_MAGIC,
  GLB_VERSION_2,
  parseGlbFieldMesh,
} from '../render/gltfMesh3d';
import {
  buildSlamSceneLineVertices,
  buildViewProjectionMatrix,
  computeCameraEye,
  createSlamCameraPreset,
  DEFAULT_SLAM_POINT_SIZE_PX,
  fieldMeshOpacityForMode,
  MAX_SLAM_CAMERA_DISTANCE_M,
  MAX_SLAM_CAMERA_ELEVATION_RAD,
  MIN_SLAM_CAMERA_DISTANCE_M,
  MIN_SLAM_CAMERA_ELEVATION_RAD,
  orbitCamera,
  panCamera,
  projectPointToScreen,
  renderSlamCloud2dFallback,
  SLAM_FIELD_MESH_OPACITY_GHOST,
  SLAM_FIELD_MESH_OPACITY_SOLID,
  zoomCamera,
} from '../render/slamCloud3d';
import {createVisionStore} from '../store/visionStore';
import {
  DEFAULT_SLAM_MAP_CONFIG,
  type AppSnapshot,
  type CameraState,
  type FieldSpec,
  type FusionState,
  type SlamSummary,
} from '../types';
import {FieldFusionView} from './FieldFusionView';
import {buildPresetStages} from './PipelinesTab';
import {SetupTestingView} from './SetupTestingView';
import {
  extractSlamSettingsDraft,
  formatSlamScaleBadge,
  validateSlamSettingsDraft,
} from './SlamMapSettingsCard';
import {SlamViewport3D} from './SlamViewport3D';

function makeField(): FieldSpec {
  return {
    name: '2026 FRC Rebuilt Welded',
    length_m: 16.541,
    width_m: 8.069,
    origin_convention: 'field_center',
    tags: [
      {id: 1, x_m: -4.0, y_m: 1.5, z_m: 1.2, yaw_rad: 0, size_m: 0.1651},
      {id: 2, x_m: 4.0, y_m: -1.5, z_m: 1.2, yaw_rad: Math.PI, size_m: 0.1651},
    ],
  };
}

function makeFusion(valid = true): FusionState {
  return {
    valid,
    pose_2d: {x_m: -1.5, y_m: 0.8, yaw_rad: 0.25},
    pose_3d: {x_m: -1.5, y_m: 0.8, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
    x_std_m: 0.04,
    y_std_m: 0.04,
    yaw_std_rad: 0.02,
    contributing_cameras: valid ? ['front-left'] : [],
    contributing_camera_keys: valid ? ['cam-front'] : [],
    per_camera_poses: [],
    max_disagreement_m: 0,
    max_disagreement_deg: 0,
    disagreement_threshold_m: 0.25,
    disagreement_threshold_deg: 8,
    disagreement_alert: false,
  };
}

function makeCamera(withDepth: boolean): CameraState {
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
    latency_ms: 2.5,
    frame_age_ms: 12,
    estimated_bitrate_kbps: 420,
    frames_captured: 100,
    frames_processed: 100,
    frames_dropped: 0,
    visible_tag_count: 2,
    requested_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    actual_controls: {auto_exposure: false, exposure_ms: 4, auto_gain: false, gain: 10},
    capabilities: {manual_exposure_supported: true, manual_gain_supported: true, notice: ''},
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
      y_m: 0,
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
    pipeline_stages: withDepth
      ? [
          {id: 'apriltag', kind: 'apriltag', enabled: true, execution_mode: 'sync', config: {}},
          {id: 'ml_depth', kind: 'ml_depth', enabled: true, execution_mode: 'async', config: {}},
        ]
      : [{id: 'apriltag', kind: 'apriltag', enabled: true, execution_mode: 'sync', config: {}}],
    latest_result: null,
  };
}

function makeSnapshot(withDepth: boolean, overrides: Partial<AppSnapshot> = {}): AppSnapshot {
  const slam: SlamSummary = {
    active: withDepth,
    has_depth_pipeline: withDepth,
    enabled_depth_cameras: withDepth ? ['cam-front'] : [],
    frame_mode: withDepth ? 'field' : 'inactive',
    scale_method: withDepth ? 'apriltag' : 'uncalibrated_relative',
    scale_confidence: withDepth ? 0.92 : 0,
    scale_factor: 1,
    scale_shift: 0,
    integrated_frames: withDepth ? 42 : 0,
    voxel_count: withDepth ? 1280 : 0,
    occupied_cells: withDepth ? 310 : 0,
    version: withDepth ? 10 : 0,
    last_update_ns: 1_000_000,
    config: {...DEFAULT_SLAM_MAP_CONFIG},
  };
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
      os_uptime_s: 1000,
      process_uptime_s: 500,
      rebooted_recently: false,
      thermal_state: 'Nominal',
      cpu_pct: 12,
      memory_mb: 256,
    },
    field: makeField(),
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
      last_publish_age_ms: 12,
      server_offset_us: 0,
      frames_published: 50,
      warning: null,
    },
    clock_sync: {
      shared_clock: true,
      clock_domain: 'Monotonic',
      spread_ms: 1.0,
      warning: null,
    },
    fusion: makeFusion(true),
    devices: [],
    recording: {output_dir: '/tmp/rec', frames_written: 0, bytes_written: 0},
    slam,
    cameras: [makeCamera(withDepth)],
    ...overrides,
  };
}

describe('SlamViewport3D, 3D camera/projection math, and conditional Field & Fusion SLAM integration', () => {
  it('orbits, pans, zooms with strict clamping and projects WPILib NWU points accurately', () => {
    const field = makeField();
    const fusion = makeFusion(true);
    const orbit = createSlamCameraPreset('orbit', 'field', field, fusion);
    const eye = computeCameraEye(orbit);
    expect(eye[2]).toBeGreaterThan(2);

    // Elevation and distance clamp safely against gimbal lock and inversion
    const steep = orbitCamera(orbit, 100, 10000);
    expect(steep.elevationRad).toBe(MAX_SLAM_CAMERA_ELEVATION_RAD);
    const shallow = orbitCamera(orbit, -100, -10000);
    expect(shallow.elevationRad).toBe(MIN_SLAM_CAMERA_ELEVATION_RAD);

    const zoomedIn = zoomCamera(orbit, -50000);
    expect(zoomedIn.distanceM).toBe(MIN_SLAM_CAMERA_DISTANCE_M);
    const zoomedOut = zoomCamera(orbit, 50000);
    expect(zoomedOut.distanceM).toBe(MAX_SLAM_CAMERA_DISTANCE_M);

    const panned = panCamera(orbit, 120, -40);
    expect(panned.target[0]).not.toBeCloseTo(orbit.target[0], 3);

    // Default orbit preset faces +Y so +X maps rightward on screen and +Z maps upward
    const mvp = buildViewProjectionMatrix(orbit, 16 / 9);
    const originPx = projectPointToScreen(mvp, 0, 0, 0, 900, 500);
    const plusXPx = projectPointToScreen(mvp, 2, 0, 0, 900, 500);
    const plusZPx = projectPointToScreen(mvp, 0, 0, 1.5, 900, 500);
    expect(originPx).not.toBeNull();
    expect(plusXPx).not.toBeNull();
    expect(plusZPx).not.toBeNull();
    expect(plusXPx![0]).toBeGreaterThan(originPx![0]); // +X right
    expect(plusZPx![1]).toBeLessThan(originPx![1]); // +Z up (smaller screen Y)

    // Chase preset positions behind the robot looking along robot yaw
    const chase = createSlamCameraPreset('chase', 'field', field, fusion);
    expect(chase.azimuthRad).toBeCloseTo(fusion.pose_2d.yaw_rad + Math.PI, 5);
  });

  it('renders 3D field lines, AprilTags, robot chassis, trail, and voxel points in Canvas 2D software fallback across all color modes', () => {
    const field = makeField();
    const fusion = makeFusion(true);
    const cloudBuf = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 5,
      voxel_size_m: 0.08,
      min_z_m: 0,
      max_z_m: 1.8,
      points: [
        {x_m: 0, y_m: 0, z_m: 0.2, r: 220, g: 50, b: 40, confidence: 240},
        {x_m: 1.5, y_m: 1.0, z_m: 1.2, r: 40, g: 180, b: 250, confidence: 120},
        {x_m: -2.0, y_m: -1.0, z_m: 1.6, r: 80, g: 240, b: 90, confidence: 200},
      ],
    });
    const cloud = parseSlamCloudBinary(cloudBuf);

    const lineVertsField = buildSlamSceneLineVertices(
      'field',
      field,
      fusion,
      'dark',
      new Set([1]),
      [
        [-2.0, 0.5, 0],
        [-1.5, 0.8, 0.25],
      ],
    );
    expect(lineVertsField.length).toBeGreaterThan(100);

    const lineVertsLocal = buildSlamSceneLineVertices('local_camera', field, null, 'light');
    expect(lineVertsLocal.length).toBeGreaterThan(50);

    for (const colorMode of ['height', 'rgb', 'confidence'] as const) {
      let strokes = 0;
      let rects = 0;
      const fillColors: string[] = [];
      const mockCtxObj = {
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        fillRect() {
          rects += 1;
          fillColors.push(String(mockCtxObj.fillStyle));
        },
        beginPath() {},
        moveTo() {},
        lineTo() {},
        stroke() {
          strokes += 1;
        },
      };
      const mockCtx = mockCtxObj as unknown as CanvasRenderingContext2D;

      const cam = createSlamCameraPreset('orbit', 'field', field, fusion);
      renderSlamCloud2dFallback(mockCtx, cam, cloud, 'field', field, fusion, {
        theme: 'dark',
        colorMode,
        pointSizePx: 4.5,
        logicalWidth: 900,
        logicalHeight: 500,
        dpr: 1,
        seenTagIds: new Set([1]),
        trail: [
          [-2.0, 0.5, 0],
          [-1.5, 0.8, 0.25],
        ],
      });
      expect(strokes).toBeGreaterThan(20);
      // 1 background clear + 3 voxel points
      expect(rects).toBe(4);
      if (colorMode === 'rgb') {
        expect(fillColors).toContain('rgb(220, 50, 40)');
      }
    }
  });

  it('renders SlamViewport3D interactive toolbar presets, shading selector, and point size slider', () => {
    const snap = makeSnapshot(true);
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snap, 1000);
    const html = renderToStaticMarkup(
      createElement(SlamViewport3D, {snapshot: snap, store, theme: 'dark'}),
    );
    expect(html).toContain('Orbit');
    expect(html).toContain('Top-Down');
    expect(html).toContain('Chase Robot');
    expect(html).toContain('Reset View');
    expect(html).toContain('Height (Turbo)');
    expect(html).toContain('Camera RGB');
    expect(html).toContain('Confidence');
    expect(html).toContain('<option value="rgb" selected="">Camera RGB</option>');
    expect(html).toContain('Hide Floor');
    expect(html).toContain('Frustums');
    // When no .glb is active, 3D Field selector is disabled in-place with "3D Field: No .glb" (no procedural fallback)
    expect(html).toContain('3D Field: No .glb');
    expect(html).toContain('Select or upload a .glb CAD model in Setup &amp; Testing');
    expect(html).not.toContain('Procedural 3D');
    expect(html).toContain('1,280 pts');
    expect(html).toContain('aria-label="3D point size"');
    expect(DEFAULT_SLAM_POINT_SIZE_PX).toBe(3.0);
    expect(html).toContain(`value="${DEFAULT_SLAM_POINT_SIZE_PX}"`);

    // When an active .glb is selected, 3D Field overlay options enable and HUD displays filename
    const snapCustom = makeSnapshot(true, {
      field_3d: {
        fields_dir: '~/.config/frc-vision/fields',
        active_mesh: '2026_rebuilt.glb',
        metal_renderer_available: true,
        meshes: [
          {
            name: '2026_rebuilt.glb',
            path: '2026_rebuilt.glb',
            size_bytes: 2_400_000,
            modified_iso: '2026-04-15T00:00:00Z',
          },
        ],
      },
    });
    const htmlCustom = renderToStaticMarkup(
      createElement(SlamViewport3D, {snapshot: snapCustom, store, theme: 'dark'}),
    );
    expect(htmlCustom).toContain('3D Field: Off');
    expect(htmlCustom).toContain('3D Field: 35% Ghost');
    expect(htmlCustom).toContain('3D Field: 85% Solid');
    expect(htmlCustom).toContain('2026_rebuilt.glb');
    expect(htmlCustom).not.toContain('3D Field: No .glb');
  });

  it('draws lit 3D .glb field mesh triangles in Canvas 2D fallback when fieldOpacity > 0 in field mode', () => {
    const field = makeField();
    const fusion = makeFusion(true);
    const mesh = parseGlbFieldMesh(buildSyntheticFieldGlb(field), field)!;
    expect(mesh).not.toBeNull();
    const cam = createSlamCameraPreset('orbit', 'field', field, fusion);

    expect(fieldMeshOpacityForMode('off')).toBe(0);
    expect(fieldMeshOpacityForMode('ghost')).toBe(SLAM_FIELD_MESH_OPACITY_GHOST);
    expect(fieldMeshOpacityForMode('solid')).toBe(SLAM_FIELD_MESH_OPACITY_SOLID);

    let fills = 0;
    const mockCtx = {
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
      fillRect() {},
      beginPath() {},
      moveTo() {},
      lineTo() {},
      closePath() {},
      fill() {
        fills += 1;
      },
      stroke() {},
    } as unknown as CanvasRenderingContext2D;

    renderSlamCloud2dFallback(mockCtx, cam, null, 'field', field, fusion, {
      theme: 'dark',
      colorMode: 'height',
      pointSizePx: 4.5,
      logicalWidth: 900,
      logicalHeight: 500,
      dpr: 1,
      fieldMesh: mesh,
      fieldOpacity: SLAM_FIELD_MESH_OPACITY_GHOST,
    });
    expect(fills).toBeGreaterThan(50);

    // Local camera mode suppresses field-anchored 3D mesh
    fills = 0;
    renderSlamCloud2dFallback(mockCtx, cam, null, 'local_camera', field, null, {
      theme: 'dark',
      colorMode: 'height',
      pointSizePx: 4.5,
      logicalWidth: 900,
      logicalHeight: 500,
      dpr: 1,
      fieldMesh: mesh,
      fieldOpacity: SLAM_FIELD_MESH_OPACITY_SOLID,
    });
    expect(fills).toBe(0);
  });

  it('renders 3D Field CAD Model (.glb) selector, Upload .glb, and Metal PBR badge in SetupTestingView and wires Replay/Store .glb lifecycle', async () => {
    const snap = makeSnapshot(true, {
      field_3d: {
        fields_dir: '~/.config/frc-vision/fields',
        active_mesh: 'custom_field.glb',
        metal_renderer_available: true,
        meshes: [
          {
            name: 'custom_field.glb',
            path: 'custom_field.glb',
            size_bytes: 1_500_000,
            modified_iso: '2026-04-15T00:00:00Z',
          },
        ],
      },
    });
    const html = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: snap,
        transportMode: 'replay',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => true,
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSelectFieldMesh: async () => snap.field_3d!,
        onUploadFieldMesh: async () => null,
        onRefreshFieldMeshes: async () => snap.field_3d!,
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(html).toContain('3D Field CAD Model (.glb)');
    expect(html).toContain('None (Off)');
    expect(html).not.toContain('Built-in Procedural 3D Field');
    expect(html).toContain('custom_field.glb');
    expect(html).toContain('Upload .glb');
    expect(html).toContain('Metal 3D PBR');

    // Empty meshes list shows "No .glb models installed — upload one" instead of procedural option
    const snapEmpty = makeSnapshot(true, {
      field_3d: {
        fields_dir: '~/.config/frc-vision/fields',
        active_mesh: '',
        metal_renderer_available: true,
        meshes: [],
      },
    });
    const htmlEmpty = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: snapEmpty,
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => true,
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSelectFieldMesh: async () => snapEmpty.field_3d!,
        onUploadFieldMesh: async () => null,
        onRefreshFieldMeshes: async () => snapEmpty.field_3d!,
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(htmlEmpty).toContain('No .glb models installed — upload one');
    expect(htmlEmpty).not.toContain('Built-in Procedural 3D Field');

    // Replay + VisionStore end-to-end default synthetic .glb, upload, cache fetch, turn off, Match Lock 423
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
      expect(initial.field_3d?.active_mesh).toBe('2026_rebuilt.glb');
      expect(initial.field_3d?.meshes.some((m) => m.name === '2026_rebuilt.glb')).toBe(true);
      expect(initial.field_3d?.metal_renderer_available).toBe(true);
      const defaultGlbBuf = await store.fetchActiveFieldMeshGlb('2026_rebuilt.glb');
      expect(defaultGlbBuf).not.toBeNull();
      const parsedDefault = parseGlbFieldMesh(defaultGlbBuf!, initial.field);
      expect(parsedDefault).not.toBeNull();
      expect(parsedDefault!.source).toBe('glb');
      expect(parsedDefault!.triangleCount).toBeGreaterThan(50);

      const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
      const jsonRaw = new TextEncoder().encode(
        JSON.stringify({
          asset: {version: '2.0'},
          meshes: [{primitives: [{attributes: {POSITION: 0}}]}],
          bufferViews: [{buffer: 0, byteOffset: 0, byteLength: pos.byteLength}],
          accessors: [{bufferView: 0, componentType: 5126, count: 3, type: 'VEC3'}],
        }),
      );
      const jsonLen = (jsonRaw.byteLength + 3) & ~3;
      const binLen = (pos.byteLength + 3) & ~3;
      const glbBuf = new ArrayBuffer(
        GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES + jsonLen + GLB_CHUNK_HEADER_BYTES + binLen,
      );
      const dv = new DataView(glbBuf);
      const u8 = new Uint8Array(glbBuf);
      dv.setUint32(0, GLB_MAGIC, true);
      dv.setUint32(4, GLB_VERSION_2, true);
      dv.setUint32(8, glbBuf.byteLength, true);
      dv.setUint32(GLB_HEADER_BYTES, jsonLen, true);
      dv.setUint32(GLB_HEADER_BYTES + 4, GLB_CHUNK_TYPE_JSON, true);
      u8.fill(0x20, GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES, GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES + jsonLen);
      u8.set(jsonRaw, GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES);
      const binOff = GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES + jsonLen;
      dv.setUint32(binOff, binLen, true);
      dv.setUint32(binOff + 4, GLB_CHUNK_TYPE_BIN, true);
      u8.set(new Uint8Array(pos.buffer), binOff + GLB_CHUNK_HEADER_BYTES);
      const glbFile = new File([glbBuf], 'arena_2026.glb', {type: 'model/gltf-binary'});
      const uploaded = await store.uploadFieldMesh(glbFile, true);
      expect(uploaded?.mesh.name).toBe('arena_2026.glb');
      expect(store.getUiState().snapshot?.field_3d?.active_mesh).toBe('arena_2026.glb');

      const fetchedBuf = await store.fetchActiveFieldMeshGlb('arena_2026.glb');
      expect(fetchedBuf?.byteLength).toBe(glbBuf.byteLength);
      expect(store.getCachedFieldMeshGlb('arena_2026.glb')).toBe(fetchedBuf);

      // Clear active 3D field mesh ("None (Off)")
      const cleared = await store.selectFieldMesh('');
      expect(cleared?.active_mesh).toBe('');
      expect(store.getCachedFieldMeshGlb('arena_2026.glb')).toBeNull();

      // Invalid .glb magic rejected fail-closed
      await expect(
        replay.uploadFieldMesh(new File([new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])], 'bad.glb')),
      ).rejects.toThrow(/valid glTF 2\.0/i);

      // Match Lock rejects upload & select
      await replay.setMatchLock(true);
      await expect(replay.selectFieldMesh('arena_2026.glb')).rejects.toThrow(/Match Lock/i);
      await expect(replay.uploadFieldMesh(glbFile)).rejects.toThrow(/Match Lock/i);
    } finally {
      store.stop();
    }
  });

  it('strictly hides ALL SLAM controls in FieldFusionView when no camera runs ml_depth and in Match View, and shows them when ml_depth is active', () => {
    const store = createVisionStore({initialMode: 'live'});

    // 1. No ml_depth pipeline -> ZERO SLAM controls or settings card rendered
    const snapNoDepth = makeSnapshot(false);
    store.applySnapshot(snapNoDepth, 1000);
    const htmlNoDepth = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot: snapNoDepth,
        store,
        selectedCameraKey: 'cam-front',
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(htmlNoDepth).not.toContain('3D SLAM');
    expect(htmlNoDepth).not.toContain('SLAM Costmap');
    expect(htmlNoDepth).not.toContain('SLAM Map Settings');
    expect(htmlNoDepth).not.toContain('Clear Map');
    expect(htmlNoDepth).not.toContain('slam-field-toolbar');

    // 2. Active ml_depth pipeline in Field & Fusion -> full SLAM toolbar + collapsible settings card
    const snapDepth = makeSnapshot(true);
    store.applySnapshot(snapDepth, 1100);
    const htmlDepth = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot: snapDepth,
        store,
        selectedCameraKey: 'cam-front',
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(htmlDepth).toContain('2D Field');
    expect(htmlDepth).toContain('3D SLAM');
    expect(htmlDepth).toContain('SLAM Costmap');
    expect(htmlDepth).toContain('Clear Map');
    expect(htmlDepth).toContain('Metric · AprilTag');
    expect(htmlDepth).toContain('SLAM Map Settings');
    expect(htmlDepth).toContain('Floor Slice Z (m)');
    expect(htmlDepth).toContain('Ceiling Slice Z (m)');
    expect(htmlDepth).toContain('Max Range (m)');
    expect(htmlDepth).toContain('Voxel Size (m)');
    expect(htmlDepth).toContain('Decay (s)');
    expect(htmlDepth).toContain('Edge Filter');
    expect(htmlDepth).toContain('Min Hits');
    expect(htmlDepth).toContain('a=1.000 b=+0.000');
    expect(htmlDepth).toMatch(/<form[^>]*aria-label="SLAM map configuration"[^>]*novalidate=""/i);

    // 3. Match View stays clean and hides SLAM toolbar/settings even when depth is active
    const htmlMatch = renderToStaticMarkup(
      createElement(FieldFusionView, {
        matchView: true,
        snapshot: snapDepth,
        store,
        selectedCameraKey: 'cam-front',
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(htmlMatch).not.toContain('slam-field-toolbar');
    expect(htmlMatch).not.toContain('SLAM Map Settings');

    // 4. Match Lock disables Clear Map and SLAM settings inputs
    const snapLocked = makeSnapshot(true, {match_lock: true});
    const htmlLocked = renderToStaticMarkup(
      createElement(FieldFusionView, {
        disabled: true,
        snapshot: snapLocked,
        store,
        selectedCameraKey: 'cam-front',
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(htmlLocked).toMatch(/<button[^>]*disabled=""[^>]*>[\s\S]*?Clear Map/);
  });

  it('validates SLAM settings drafts fail-closed and formats all scale badges', () => {
    const validDraft = extractSlamSettingsDraft(DEFAULT_SLAM_MAP_CONFIG);
    expect(validateSlamSettingsDraft(validDraft).valid).toBe(true);
    expect(
      validateSlamSettingsDraft({...validDraft, min_obstacle_z_m: 1.9, max_obstacle_z_m: 1.5})
        .valid,
    ).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, voxel_size_m: 0.01}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, max_range_m: 0.2}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, decay_half_life_s: -1}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, max_depth_edge_grad: 1.5}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, max_depth_edge_grad: -0.1}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, min_voxel_hits: 0}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, min_voxel_hits: 25}).valid).toBe(false);
    expect(validateSlamSettingsDraft({...validDraft, min_voxel_hits: 2.5}).valid).toBe(false);

    expect(formatSlamScaleBadge(undefined).label).toBe('Awaiting Depth');
    expect(
      formatSlamScaleBadge({...makeSnapshot(true).slam!, frame_mode: 'local_camera'}).label,
    ).toBe('Local Camera');
    expect(
      formatSlamScaleBadge({...makeSnapshot(true).slam!, scale_method: 'apriltag_floor'}).label,
    ).toBe('Metric · Tag+Floor');
    expect(
      formatSlamScaleBadge({...makeSnapshot(true).slam!, scale_method: 'floor_plane'}).label,
    ).toBe('Metric · Floor');
    expect(
      formatSlamScaleBadge({...makeSnapshot(true).slam!, scale_method: 'metric'}).label,
    ).toBe('Metric · Native');
    expect(
      formatSlamScaleBadge({...makeSnapshot(true).slam!, scale_method: 'uncalibrated_relative'})
        .label,
    ).toBe('Relative Scale');
  });

  it('generates realistic synthetic SLAM 2D grid + SLM1 3D cloud in ReplayVisionTransport and updates VisionStore off-React buffers', async () => {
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
      // Default AprilTag-only replay has SLAM strictly inactive
      expect(initial.slam?.has_depth_pipeline).toBe(false);
      expect(initial.slam?.active).toBe(false);

      // Enabling AprilTag + Monocular Depth activates SLAM
      const camKey = initial.cameras[0].stable_key;
      const depthStages = buildPresetStages('apriltag_ml_depth', initial.ml_capabilities);
      const updated = await store.updateCameraConfig(camKey, {pipeline_stages: depthStages});
      expect(updated?.slam?.has_depth_pipeline).toBe(true);
      expect(updated?.slam?.enabled_depth_cameras).toContain(camKey);
      expect(updated?.slam?.voxel_count).toBeGreaterThan(50);

      const grid = await store.fetchSlamGrid();
      expect(grid).not.toBeNull();
      expect(grid!.frame_mode).toBe('field');
      expect(grid!.occupied_cells).toBeGreaterThan(20);
      expect(store.getSlamGrid()).toBe(grid);

      const cloud = await store.fetchSlamCloud();
      expect(cloud).not.toBeNull();
      expect(cloud!.point_count).toBeGreaterThan(50);
      expect(store.getSlamCloud()).toBe(cloud);

      // Valid SLAM config patch succeeds; invalid patch fails closed
      expect(updated?.slam?.scale_method).toBe('apriltag_floor');
      const patched = await store.updateSlamConfig({
        min_obstacle_z_m: 0.2,
        max_obstacle_z_m: 1.6,
        voxel_size_m: 0.12,
        max_depth_edge_grad: 0.15,
        min_voxel_hits: 3,
      });
      expect(patched?.config.voxel_size_m).toBeCloseTo(0.12, 5);
      expect(patched?.config.min_obstacle_z_m).toBeCloseTo(0.2, 5);
      expect(patched?.config.max_depth_edge_grad).toBeCloseTo(0.15, 5);
      expect(patched?.config.min_voxel_hits).toBe(3);

      await expect(
        replay.updateSlamConfig({min_obstacle_z_m: 1.8, max_obstacle_z_m: 1.0}),
      ).rejects.toThrow(/greater than/i);
      await expect(
        replay.updateSlamConfig({max_depth_edge_grad: 2.0}),
      ).rejects.toThrow(/max_depth_edge_grad/i);
      await expect(
        replay.updateSlamConfig({min_voxel_hits: 0}),
      ).rejects.toThrow(/min_voxel_hits/i);

      // Reset clears grid & cloud immediately while preserving has_depth_pipeline
      const resetSummary = await store.resetSlamMap();
      expect(resetSummary?.voxel_count).toBe(0);
      expect(store.getUiState().snapshot?.slam?.has_depth_pipeline).toBe(true);
      const clearedCloud = await store.fetchSlamCloud();
      expect(clearedCloud?.point_count).toBe(0);

      // Match Lock blocks reset & config updates
      await replay.setMatchLock(true);
      await expect(replay.resetSlamMap()).rejects.toThrow(/Match Lock/i);
      await expect(replay.updateSlamConfig({voxel_size_m: 0.1})).rejects.toThrow(/Match Lock/i);
    } finally {
      store.stop();
    }
  });

  it('culls floor voxels when hideFloor is enabled and renders color-coded 3D camera FOV frustums', () => {
    const field = makeField();
    const fusion = makeFusion(true);
    const cloudBuf = encodeSlamCloudBinary({
      frame_mode: 'field',
      version: 9,
      voxel_size_m: 0.05,
      min_z_m: 0.0,
      max_z_m: 1.5,
      points: [
        {x_m: 0, y_m: 0, z_m: 0.02, r: 100, g: 100, b: 100, confidence: 200}, // Floor (z < 0.10)
        {x_m: 1, y_m: 0.5, z_m: 0.45, r: 220, g: 50, b: 40, confidence: 240}, // Obstacle
        {x_m: -1, y_m: -0.5, z_m: 1.1, r: 40, g: 180, b: 250, confidence: 220}, // Hub
      ],
    });
    const cloud = parseSlamCloudBinary(cloudBuf);
    const camState = createSlamCameraPreset('orbit', 'field', field, fusion);

    const drawCount = (hideFloor: boolean) => {
      let arcs = 0;
      const ctx = {
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        fillRect() {},
        beginPath() {},
        moveTo() {},
        lineTo() {},
        stroke() {},
        arc() {
          arcs += 1;
        },
        fill() {},
      } as unknown as CanvasRenderingContext2D;
      renderSlamCloud2dFallback(ctx, camState, cloud, 'field', field, fusion, {
        theme: 'dark',
        colorMode: 'rgb',
        pointSizePx: DEFAULT_SLAM_POINT_SIZE_PX,
        logicalWidth: 900,
        logicalHeight: 500,
        dpr: 1,
        hideFloor,
        minObstacleZM: 0.1,
      });
      return arcs;
    };

    expect(drawCount(false)).toBe(3);
    expect(drawCount(true)).toBe(2);

    // 3D camera FOV frustums emit 10 line segments (20 vertices * 7 floats = 140 floats) per enabled camera
    const camMulti = makeCamera(true);
    camMulti.stable_key = 'cam-multi';
    const camMlOnly = makeCamera(true);
    camMlOnly.stable_key = 'cam-ml';
    camMlOnly.pose_capable = false;
    const camDisabled = makeCamera(false);
    camDisabled.stable_key = 'cam-off';
    camDisabled.enabled = false;

    const noFrustumVerts = buildSlamSceneLineVertices(
      'field',
      field,
      fusion,
      'dark',
      undefined,
      undefined,
      [camMulti, camMlOnly, camDisabled],
      false,
    );
    const withFrustumVerts = buildSlamSceneLineVertices(
      'field',
      field,
      fusion,
      'dark',
      undefined,
      undefined,
      [camMulti, camMlOnly, camDisabled],
      true,
    );
    // Exactly 2 enabled cameras * 10 segments * 2 verts * 7 floats = 280 extra floats
    expect(withFrustumVerts.length - noFrustumVerts.length).toBe(2 * 10 * 2 * 7);
  });
});
