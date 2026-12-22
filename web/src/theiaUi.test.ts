import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {
  buildConfigExportFilename,
  ConnectingState,
  formatDocumentTitle,
  buildPageUrl,
  parsePageFromSearch,
} from './App';
import {CalibrationTab} from './components/CalibrationTab';
import {CameraTuningView} from './components/CameraTuningView';
import {CaptureStreamTab} from './components/CaptureStreamTab';
import {CommittedRangeSlider} from './components/CommittedRangeSlider';
import {
  buildContributingCameraSlots,
  FieldFusionView,
  filterOrderedPerCameraPoses,
  formatConfiguredOfflineNotice,
  getConfiguredOfflineCameras,
} from './components/FieldFusionView';
import {
  CopySettingsDialog,
  DeleteCameraDialog,
  ImportConfigDialog,
} from './components/Modals';
import {
  describeSavedCameraConfig,
  formatShortCameraKey,
  OverviewGrid,
  pickDefaultRebindTargetKey,
} from './components/OverviewGrid';
import {extractRecordingDownloadFilename} from './components/RecordingsView';
import {
  formatFrcTeamIp,
  formatNt4ServerHostHint,
  previewTeamIp,
  resolveNextNtHostOnTeamChange,
  SetupTestingView,
} from './components/SetupTestingView';
import {
  isLoopbackHostname,
  shouldConfirmMatchLockAction,
  shouldOpenTokenDialogAfterAttempt,
  shouldPromptForMatchLockTokenBeforeRequest,
  TrustSafetyHeader,
} from './components/TrustSafetyHeader';
import {
  FIELD_2026_REBUILT,
  FIELD_2026_REBUILT_ANDYMARK,
  FIELD_DEMO_ARENA,
  ReplayVisionTransport,
} from './mock/replayTransport';
import {LiveVisionTransport} from './protocol/visionClient';
import {
  layoutFieldTagLabels,
  renderFieldCanvas,
} from './render/fieldCanvas';
import {createVisionStore} from './store/visionStore';
import {
  DEFAULT_SIM_ROBOT_POSE_TOPIC,
  getFieldBounds,
  isDefaultLoopbackHost,
  MAX_FRC_TEAM_NUMBER,
  MAX_LATENCY_OFFSET_MS,
  MAX_TCP_PORT,
  MIN_LATENCY_OFFSET_MS,
  MIN_TCP_PORT,
  type AppSnapshot,
  type CameraState,
  type OverlayOptions,
} from './types';

function findButtonOpeningTag(html: string, buttonText: string): string | null {
  const buttonMatches = html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g);
  for (const m of buttonMatches) {
    if (m[2].includes(buttonText)) {
      return m[1];
    }
  }
  return null;
}

async function readLocalText(relativePath: string): Promise<string> {
  const fsSpecifier = 'node:fs';
  const fsMod = (await import(/* @vite-ignore */ fsSpecifier)) as {
    readFileSync(path: URL, encoding: 'utf8'): string;
  };
  return fsMod.readFileSync(new URL(relativePath, import.meta.url), 'utf8');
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
    negotiated_mode: {width: 1280, height: 720, fps: 60, format: 'Gray8'},
    mode_mismatch: false,
    fps_degraded: false,
    actual_fps: 60,
    latency_ms: 2.4,
    frame_age_ms: 14,
    estimated_bitrate_kbps: 420,
    frames_captured: 100,
    frames_processed: 100,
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
      min_samples: 10,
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
    latency_offset_ms: 12.5,
    detector: {
      backend: 'auto',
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
    latest_result: null,
    ...overrides,
  };
}

function makeSnapshot(overrides: Partial<AppSnapshot> = {}): AppSnapshot {
  const cam = makeCamera();
  return {
    version: '1.1.0',
    bundle_id: 'com.frc.vision.server',
    binary_sha256:
      'abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789',
    gpu_available: true,
    demo_mode: false,
    replay_mode: false,
    match_lock: false,
    match_lock_unlock_requires_token: true,
    unsaved_changes: false,
    config_path: '/opt/frc-vision/config.json',
    bandwidth_kbps: 420,
    bandwidth_cap_kbps: 4000,
    active_fault_scenario: 'none',
    active_fault_camera: null,
    system_health: {
      os_uptime_s: 14820,
      process_uptime_s: 3420,
      rebooted_recently: false,
      thermal_state: 'Nominal',
      cpu_pct: 18.4,
      memory_mb: 248,
    },
    field: {
      name: '2026 FRC Rebuilt Welded',
      length_m: 16.541,
      width_m: 8.069,
      layout_version: '2026',
      layout_sha256:
        '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
      layout_hash: '0123456789abcdef',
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
      gyro_rotation2d_topic: '/Drive/GyroRotation',
      publishing_active: true,
      last_publish_age_ms: 15,
      server_offset_us: 120,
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
      pose_2d: {x_m: 4.12, y_m: 2.34, yaw_rad: 0.5},
      pose_3d: {x_m: 4.12, y_m: 2.34, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      x_std_m: 0.03,
      y_std_m: 0.03,
      yaw_std_rad: 0.02,
      contributing_cameras: [cam.name],
      contributing_camera_keys: [cam.stable_key],
      per_camera_poses: [],
      max_disagreement_m: 0.04,
      max_disagreement_deg: 0.6,
      disagreement_threshold_m: 0.25,
      disagreement_threshold_deg: 8.0,
      disagreement_alert: false,
    },
    devices: [],
    recording: {
      output_dir: '/tmp/recordings',
      frames_written: 3,
      bytes_written: 1024,
    },
    cameras: [cam],
    ...overrides,
  };
}

describe('Theia branding, routing, and export naming', () => {
  it('brands index.html as Theia with clean noscript and zero external CDN URLs', async () => {
    const indexHtml = await readLocalText('../index.html');
    expect(indexHtml).toContain('<title>Theia — FRC Vision Console</title>');
    expect(indexHtml).toContain('<noscript>');
    expect(indexHtml).toContain('Theia');
    expect(indexHtml).not.toMatch(/https?:\/\//i);
  });

  it('supports ?view=setup routing alongside all existing views', () => {
    expect(parsePageFromSearch('?view=match')).toBe('match');
    expect(parsePageFromSearch('?view=setup')).toBe('setup');
    expect(parsePageFromSearch('?view=overview')).toBe('overview');
    expect(parsePageFromSearch('?view=camera')).toBe('camera');
    expect(buildPageUrl('http://mini:5805/?debug=1#x', 'setup')).toBe('/?debug=1&view=setup#x');
    expect(parsePageFromSearch('?view=field')).toBe('field');
    expect(parsePageFromSearch('?view=recordings')).toBe('recordings');
    expect(parsePageFromSearch('?view=unknown')).toBe('overview');
    expect(parsePageFromSearch('')).toBe('overview');
  });

  it('formats SPA document titles and config export filename with Theia branding', () => {
    expect(formatDocumentTitle('overview', null)).toBe('Overview | Theia');
    expect(formatDocumentTitle('camera', 'front-left')).toBe(
      'Camera front-left | Theia',
    );
    expect(formatDocumentTitle('camera', null)).toBe('Camera Tuning | Theia');
    expect(formatDocumentTitle('field', null)).toBe('Field & Fusion | Theia');
    expect(formatDocumentTitle('recordings', null)).toBe('Recordings | Theia');
    expect(formatDocumentTitle('setup', null)).toBe('Setup & Testing | Theia');
    expect(
      buildConfigExportFilename(new Date('2026-04-12T15:30:00.000Z')),
    ).toBe('theia-vision-config-2026-04-12.json');
  });
});

describe('Decluttered TrustSafetyHeader & safety banners', () => {
  it('renders Theia title, Setup & Testing nav tab, and excludes Fault Test / Recorded Replay / Export / Import from the header', () => {
    const snapshot = makeSnapshot({demo_mode: true});
    const html = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot,
        connectionState: 'connected',
        transportMode: 'live',
        lastUpdateLocalMs: 950,
        activePage: 'setup',
        selectedCameraName: 'front-left',
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );

    expect(html).toContain('>Theia</h1>');
    expect(html).not.toContain('FRC Vision Console');
    expect(html).toContain('Setup &amp; Testing');
    expect(html).toContain('aria-current="page"');
    // Decluttered Row 1 & Row 2 checks:
    expect(html).not.toContain('Fault Test');
    expect(html).not.toContain('Recorded Replay');
    expect(html).not.toContain('Export JSON');
    expect(html).not.toContain('Import JSON');
    expect(html).toContain('aria-label="Saved to Mac mini"');
    expect(html).toContain('trust-badge-persistence');
  });

  it('renders unmistakable global warning banners for browser replay, server --replay mode, and active injected fault', () => {
    const replayHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot: makeSnapshot({
          replay_mode: true,
          active_fault_scenario: 'half_fps',
          active_fault_camera: 'cam-front',
        }),
        connectionState: 'replay',
        transportMode: 'replay',
        lastUpdateLocalMs: null,
        activePage: 'overview',
        selectedCameraName: 'front-left',
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );

    expect(replayHtml).toContain('RECORDED REPLAY MODE');
    expect(replayHtml).toContain('Return to Live Server');
    expect(replayHtml).toContain('SERVER REPLAY MODE (--replay)');
    expect(replayHtml).toContain('INJECTED FAULT ACTIVE');
    expect(replayHtml).toContain('3. Camera Delivering Half Requested FPS');
    expect(replayHtml).toContain('Clear Fault');
  });

  it('shows layout-stable Sim Pose (Robot NT4) indicator in TrustSafetyHeader only when demo_mode and sim_pose_active are both true', () => {
    const baseNt4 = makeSnapshot().nt4;
    const renderHeader = (snapshot: AppSnapshot) =>
      renderToStaticMarkup(
        createElement(TrustSafetyHeader, {
          snapshot,
          connectionState: 'connected',
          transportMode: 'live',
          lastUpdateLocalMs: 950,
          activePage: 'overview',
          selectedCameraName: 'front-left',
          lastError: null,
          saving: false,
          onSelectPage: () => {},
          onSwitchTransport: () => {},
          onToggleMatchLock: async () => {},
          onSaveConfig: async () => {},
          onTriggerFault: async () => {},
          onDismissError: () => {},
        }),
      );

    const activeSimHtml = renderHeader(
      makeSnapshot({
        demo_mode: true,
        nt4: {...baseNt4, sim_pose_active: true},
      }),
    );
    expect(activeSimHtml).toContain('trust-badge-demo');
    expect(activeSimHtml).toContain('Sim Pose (Robot NT4)');
    expect(activeSimHtml).toContain('SIMULATED (--sim)');

    const waitingSimHtml = renderHeader(makeSnapshot({
      demo_mode: true,
      sim_mode: true,
      config_warnings: ['Missing extrinsics'],
      nt4: {...baseNt4, connected: false, sim_pose_active: false},
    }));
    expect(waitingSimHtml).toContain('Waiting for robot pose');
    expect(waitingSimHtml).not.toContain('--demo');
    expect(waitingSimHtml).toContain('Diagnostics');
    expect(waitingSimHtml).toContain('Missing extrinsics');

    const waitingDemoHtml = renderHeader(
      makeSnapshot({
        demo_mode: true,
        nt4: {...baseNt4, sim_pose_active: false},
      }),
    );
    expect(waitingDemoHtml).toContain('trust-badge-demo');
    expect(waitingDemoHtml).toContain('SIMULATED (--demo)');
    expect(waitingDemoHtml).not.toContain('Sim Pose (Robot NT4)');

    // Fail-closed: live non-demo mode never shows sim-pose indicators even if flag were set.
    const liveHtml = renderHeader(
      makeSnapshot({
        demo_mode: false,
        nt4: {...baseNt4, sim_pose_active: true},
      }),
    );
    expect(liveHtml).not.toContain('Sim Pose (Robot NT4)');
    expect(liveHtml).not.toContain('trust-cell-demo');
  });
});

describe('Match Lock loopback unlock policy', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('attempts direct Match Lock toggle on loopback hosts even when unlock token is configured, and prompts remotely or on 403', () => {
    for (const host of ['localhost', '127.0.0.1', '::1', '[::1]', ' LOCALHOST ']) {
      expect(isLoopbackHostname(host)).toBe(true);
      expect(shouldPromptForMatchLockTokenBeforeRequest(true, host)).toBe(false);
    }
    for (const host of ['10.56.87.11', 'macmini.local', '', null, undefined]) {
      expect(isLoopbackHostname(host)).toBe(false);
      expect(shouldPromptForMatchLockTokenBeforeRequest(true, host)).toBe(true);
      expect(shouldPromptForMatchLockTokenBeforeRequest(false, host)).toBe(false);
    }

    expect(shouldOpenTokenDialogAfterAttempt({ok: false, tokenRequired: true})).toBe(
      true,
    );
    expect(
      shouldOpenTokenDialogAfterAttempt({ok: false, tokenRequired: false}),
    ).toBe(false);
    expect(shouldOpenTokenDialogAfterAttempt({ok: true})).toBe(false);
    expect(shouldOpenTokenDialogAfterAttempt(false)).toBe(false);
  });

  it('captures 403 unlock_token_required metadata in VisionStore so loopback proxy fallback can open the token dialog', async () => {
    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async () => {
      return new Response(JSON.stringify({error: 'unlock_token_required'}), {
        status: 403,
        headers: {'Content-Type': 'application/json'},
      });
    }) as typeof fetch;

    try {
      const store = createVisionStore({
        initialMode: 'live',
        createLiveTransport: () =>
          new LiveVisionTransport({
            httpBaseUrl: 'http://127.0.0.1:5805',
            statePollMs: 0,
            wsSilenceTimeoutMs: 0,
          }),
      });
      store.start();
      const result = await store.setMatchLock(false);
      expect(result).toBeNull();
      expect(store.getUiState().lastErrorStatus).toBe(403);
      expect(store.getUiState().lastErrorCode).toBe('unlock_token_required');
      store.stop();
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});

describe('SetupTestingView & decluttered FieldFusionView', () => {
  it('renders all 4 Setup & Testing sections including gyro topic, diagnostics, data source toggle, and collapsed <details> fault injector', () => {
    const snapshot = makeSnapshot({
      demo_mode: true,
      active_fault_scenario: 'robot_offline',
    });
    const html = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot,
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );

    // Section 1: Robot & Field Setup + IMU toggle (off by default) + gyro_rotation2d_topic
    expect(html).toContain('1. Robot &amp; Field Setup');
    expect(html).toContain('Active AprilTag Field Map');
    expect(html).toContain('name="nt4_use_imu_prior"');
    expect(html).toContain('Use robot IMU heading prior for pose estimation');
    expect(html).toContain('name="gyro_rotation2d_topic"');
    expect(html).toContain('/Drive/GyroRotation');
    const imuCheckboxOff = html.match(/<input[^>]*name="nt4_use_imu_prior"[^>]*>/);
    expect(imuCheckboxOff?.[0]).not.toContain('checked=""');
    const gyroInputOff = html.match(/<input[^>]*name="gyro_rotation2d_topic"[^>]*>/);
    expect(gyroInputOff?.[0]).toContain('disabled=""');
    expect(html).toContain('Inactive while IMU heading prior is off');

    // Enabling use_imu_prior enables gyro_rotation2d_topic input and updates hint
    const imuEnabledHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: {
          ...snapshot,
          nt4: {...snapshot.nt4, use_imu_prior: true},
        },
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    const imuCheckboxOn = imuEnabledHtml.match(/<input[^>]*name="nt4_use_imu_prior"[^>]*>/);
    expect(imuCheckboxOn?.[0]).toContain('checked=""');
    const gyroInputOn = imuEnabledHtml.match(/<input[^>]*name="gyro_rotation2d_topic"[^>]*>/);
    expect(gyroInputOn?.[0]).not.toContain('disabled=""');
    expect(imuEnabledHtml).toContain('Custom <code>struct:Rotation2d</code> topic');

    // Section 2: Fusion Thresholds & Backup/Hardware
    expect(html).toContain('2. Fusion Thresholds &amp; Configuration Backup');
    expect(html).toContain('Save to Mac mini');
    expect(html).toContain('Export JSON');
    expect(html).toContain('Import JSON');
    expect(html).toContain('Rescan USB Cameras');

    // Section 3: System Diagnostics (Read-Only)
    expect(html).toContain('3. System Diagnostics (Read-Only)');
    expect(html).toContain('com.frc.vision.server');
    expect(html).toContain(snapshot.binary_sha256!);
    expect(html).toContain('/opt/frc-vision/config.json');
    expect(html).toContain('Apple Metal GPU Available');
    expect(html).toContain('18.4%');
    expect(html).toContain('248 MB');
    expect(html).toContain(snapshot.field.layout_sha256!);

    // Section 4: Quarantined Testing & Simulation with collapsed-by-default <details>
    expect(html).toContain('Testing &amp; Simulation (Non-Competition Tools)');
    expect(html).toContain('Live Server');
    expect(html).toContain('Recorded Replay');
    expect(html).toContain('<details class="testing-disclosure">');
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
    expect(html).toContain('Fault Scenario Injector (Demo / Replay Only)');
    expect(html).toContain('Clear Active Fault');
  });

  it('explains fault injection is unavailable on live non-demo servers', () => {
    const html = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: makeSnapshot({demo_mode: false}),
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );

    expect(html).toContain('Fault injection is unavailable on live non-demo servers');
  });

  it('exposes Match-Lock guarded Sim Robot Pose Topic input and live Sim Pose status in SetupTestingView', () => {
    const baseNt4 = makeSnapshot().nt4;
    const renderSetup = (snapshot: AppSnapshot, disabled: boolean) =>
      renderToStaticMarkup(
        createElement(SetupTestingView, {
          snapshot,
          transportMode: 'live',
          disabled,
          saving: false,
          onSaveConfig: async () => {},
          onExportConfig: async () => {},
          onOpenImport: () => {},
          onRescanCameras: async () => {},
          onUpdateNt4: async () => true,
          onUpdateFusion: async () => {},
          onSetFieldLayout: async () => {},
          onSwitchTransport: () => {},
          onTriggerFault: async () => {},
        }),
      );

    const activeHtml = renderSetup(
      makeSnapshot({
        demo_mode: true,
        nt4: {
          ...baseNt4,
          sim_robot_pose_topic: '/SmartDashboard/RobotPose',
          sim_pose_active: true,
        },
      }),
      false,
    );
    const activeInput = activeHtml.match(
      /<input[^>]*name="sim_robot_pose_topic"[^>]*>/,
    );
    expect(activeInput).not.toBeNull();
    expect(activeInput?.[0]).toContain(
      `placeholder="${DEFAULT_SIM_ROBOT_POSE_TOPIC}"`,
    );
    expect(activeInput?.[0]).toContain('value="/SmartDashboard/RobotPose"');
    expect(activeInput?.[0]).not.toContain('disabled=""');
    expect(activeHtml).toContain('Sim Pose');
    expect(activeHtml).toContain('Robot NT4 Pose Active');
    expect(activeHtml).not.toContain('Waiting / Scripted Orbit');

    const waitingHtml = renderSetup(
      makeSnapshot({
        demo_mode: true,
        nt4: {
          ...baseNt4,
          sim_robot_pose_topic: '',
          sim_pose_active: false,
        },
      }),
      true,
    );
    const lockedInput = waitingHtml.match(
      /<input[^>]*name="sim_robot_pose_topic"[^>]*>/,
    );
    expect(lockedInput).not.toBeNull();
    expect(lockedInput?.[0]).toContain('disabled=""');
    expect(waitingHtml).toContain('Waiting / Scripted Orbit');
    expect(waitingHtml).not.toContain('Robot NT4 Pose Active');

    const liveHtml = renderSetup(
      makeSnapshot({
        demo_mode: false,
        nt4: {
          ...baseNt4,
          sim_robot_pose_topic: '',
          sim_pose_active: false,
        },
      }),
      false,
    );
    expect(liveHtml).toContain('name="sim_robot_pose_topic"');
    expect(liveHtml).not.toContain('Robot NT4 Pose Active');
    expect(liveHtml).not.toContain('Waiting / Scripted Orbit');
  });

  it('enforces Match Lock disabled state across SetupTestingView and OverviewGrid including Rescan USB Cameras', async () => {
    const snapshot = makeSnapshot({
      demo_mode: true,
      match_lock: true,
      unsaved_changes: true,
      active_fault_scenario: 'half_fps',
    });
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const setupLockedHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot,
        transportMode: 'live',
        disabled: true,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => true,
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );

    expect(findButtonOpeningTag(setupLockedHtml, 'Rescan USB Cameras')).toContain(
      'disabled=""',
    );
    expect(findButtonOpeningTag(setupLockedHtml, 'Import JSON')).toContain(
      'disabled=""',
    );
    expect(findButtonOpeningTag(setupLockedHtml, 'Save to Mac mini')).toContain(
      'disabled=""',
    );
    expect(findButtonOpeningTag(setupLockedHtml, 'Apply NT4 Settings')).toContain(
      'disabled=""',
    );
    expect(
      findButtonOpeningTag(setupLockedHtml, 'Update Disagreement Thresholds'),
    ).toContain('disabled=""');
    expect(findButtonOpeningTag(setupLockedHtml, 'Clear Active Fault')).toContain(
      'disabled=""',
    );
    // Export JSON is read-only and remains enabled under Match Lock.
    const exportBtnAttrs = findButtonOpeningTag(setupLockedHtml, 'Export JSON');
    expect(exportBtnAttrs).not.toBeNull();
    expect(exportBtnAttrs).not.toContain('disabled=""');

    const overviewLockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot,
        store,
        disabled: true,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(
      findButtonOpeningTag(overviewLockedHtml, 'Rescan USB Cameras'),
    ).toContain('disabled=""');

    const overviewUnlockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: makeSnapshot({match_lock: false}),
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    const unlockedRescanAttrs = findButtonOpeningTag(
      overviewUnlockedHtml,
      'Rescan USB Cameras',
    );
    expect(unlockedRescanAttrs).not.toBeNull();
    expect(unlockedRescanAttrs).not.toContain('disabled=""');

    const replay = new ReplayVisionTransport();
    await replay.setMatchLock(true);
    await expect(replay.rescanCameras()).rejects.toMatchObject({
      name: 'TransportError',
      status: 423,
      locked: true,
    });
    await replay.setMatchLock(false);
    await expect(replay.rescanCameras()).resolves.toMatchObject({
      match_lock: false,
    });

    const stylesCss = await readLocalText('./styles.css');
    expect(stylesCss).toMatch(
      /\.field-range:disabled\s*\{[^}]*opacity:\s*0\.45;[^}]*cursor:\s*not-allowed;/s,
    );
  });

  it('declutters FieldFusionView to full-width map + telemetry + Configure Field / NT4 button', () => {
    const snapshot = makeSnapshot();
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);
    const html = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot,
        store,
        selectedCameraKey: snapshot.cameras[0].stable_key,
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );

    expect(html).toContain('Configure Field / NT4');
    expect(html).toContain('Per-Camera Pose Estimates');
    expect(html).not.toContain('Apply NT4 Settings');
    expect(html).not.toContain('Update Disagreement Thresholds');
    expect(html).not.toContain('Active AprilTag Field Map');
  });
});

describe('Camera tuning Match Lock & latency_offset_ms parity', () => {
  const overlays: OverlayOptions = {
    showQuads: true,
    showCornerIndices: false,
    showTagIds: true,
    showRejected: false,
    showObjects: true,
    showDepth: true,
    showCrosshair: false,
  };

  it('disables Capture Snapshot button in CameraTuningView when Match Lock is active', () => {
    const snapshot = makeSnapshot({match_lock: true});
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const lockedHtml = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot,
        camera: snapshot.cameras[0],
        store,
        disabled: true,
        saving: false,
        overlays,
        selectedTagId: null,
        onSelectCamera: () => {},
        onSelectTag: () => {},
        onToggleOverlay: () => {},
        onUpdateConfig: async () => {},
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

    const unlockedHtml = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot: makeSnapshot({match_lock: false}),
        camera: snapshot.cameras[0],
        store,
        disabled: false,
        saving: false,
        overlays,
        selectedTagId: null,
        onSelectCamera: () => {},
        onSelectTag: () => {},
        onToggleOverlay: () => {},
        onUpdateConfig: async () => {},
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

    expect(findButtonOpeningTag(lockedHtml, 'Capture Snapshot')).toContain(
      'disabled=""',
    );
    const unlockedCaptureAttrs = findButtonOpeningTag(
      unlockedHtml,
      'Capture Snapshot',
    );
    expect(unlockedCaptureAttrs).not.toBeNull();
    expect(unlockedCaptureAttrs).not.toContain('disabled=""');
  });

  it('exposes bounded latency_offset_ms control in CaptureStreamTab and respects Match Lock disabled state', () => {
    const cam = makeCamera({latency_offset_ms: 18.5});
    const lockedHtml = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: cam,
        totalBandwidthKbps: 420,
        bandwidthCapKbps: 4000,
        disabled: true,
        onUpdateConfig: async () => {},
        onIdentify: async () => {},
        onOpenCopyDialog: () => {},
      }),
    );

    const lockedInputMatch = lockedHtml.match(
      /<input[^>]*name="latency_offset_ms"[^>]*>/,
    );
    expect(lockedInputMatch).not.toBeNull();
    expect(lockedInputMatch?.[0]).toContain(`min="${MIN_LATENCY_OFFSET_MS}"`);
    expect(lockedInputMatch?.[0]).toContain(`max="${MAX_LATENCY_OFFSET_MS}"`);
    expect(lockedInputMatch?.[0]).toContain('value="18.5"');
    expect(lockedInputMatch?.[0]).toContain('disabled=""');
    expect(lockedHtml).toMatch(
      /<button[^>]*type="submit"[^>]*disabled=""[^>]*>Apply Offset<\/button>/,
    );

    const unlockedHtml = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: cam,
        totalBandwidthKbps: 420,
        bandwidthCapKbps: 4000,
        disabled: false,
        onUpdateConfig: async () => {},
        onIdentify: async () => {},
        onOpenCopyDialog: () => {},
      }),
    );
    const unlockedInputMatch = unlockedHtml.match(
      /<input[^>]*name="latency_offset_ms"[^>]*>/,
    );
    expect(unlockedInputMatch).not.toBeNull();
    expect(unlockedInputMatch?.[0]).not.toContain('disabled=""');
    expect(unlockedHtml).not.toMatch(
      /<button[^>]*type="submit"[^>]*disabled=""[^>]*>Apply Offset<\/button>/,
    );
  });

  it('persists latency_offset_ms and gyro_rotation2d_topic through ReplayVisionTransport updates, export, and import', async () => {
    const replay = new ReplayVisionTransport();
    const initial = await replay.refreshState();
    const camKey = initial.cameras[0].stable_key;

    expect(initial.replay_mode).toBe(false);
    expect(initial.cameras[0].latency_offset_ms).toBe(0);
    expect(initial.nt4.use_imu_prior).toBe(false);
    expect(initial.nt4.gyro_rotation2d_topic).toBe('');

    const updatedCam = await replay.updateCameraConfig(camKey, {
      latency_offset_ms: -22.5,
    });
    expect(updatedCam.cameras[0].latency_offset_ms).toBe(-22.5);

    // Rejects non-finite latency_offset_ms
    await expect(
      replay.updateCameraConfig(camKey, {latency_offset_ms: Number.NaN}),
    ).rejects.toThrow(/finite number/i);

    // Clamps out-of-range latency_offset_ms to [-500, 500]
    const clamped = await replay.updateCameraConfig(camKey, {
      latency_offset_ms: 999,
    });
    expect(clamped.cameras[0].latency_offset_ms).toBe(MAX_LATENCY_OFFSET_MS);

    const updatedNt4 = await replay.updateNt4({
      use_imu_prior: true,
      gyro_rotation2d_topic: '/AdvantageKit/RealOutputs/Drive/Gyro',
    });
    expect(updatedNt4.nt4.use_imu_prior).toBe(true);
    expect(updatedNt4.nt4.gyro_rotation2d_topic).toBe(
      '/AdvantageKit/RealOutputs/Drive/Gyro',
    );

    const exported = await replay.exportConfig();
    expect((exported.nt4 as Record<string, unknown>).use_imu_prior).toBe(true);
    expect(
      (exported.nt4 as Record<string, unknown>).gyro_rotation2d_topic,
    ).toBe('/AdvantageKit/RealOutputs/Drive/Gyro');
    expect(
      (
        (exported.cameras as Record<string, Record<string, unknown>>)[camKey]
      ).latency_offset_ms,
    ).toBe(MAX_LATENCY_OFFSET_MS);

    // Import into a fresh replay transport and confirm persistence
    const replay2 = new ReplayVisionTransport();
    const imported = await replay2.importConfig({
      nt4: {use_imu_prior: true, gyro_rotation2d_topic: '/Robot/Heading'},
      cameras: {[camKey]: {latency_offset_ms: 14.5}},
    });
    expect(imported.nt4.use_imu_prior).toBe(true);
    expect(imported.nt4.gyro_rotation2d_topic).toBe('/Robot/Heading');
    expect(imported.cameras[0].latency_offset_ms).toBe(14.5);
  });
});

describe('UI Visual Audit Fixes: Workspace, Pit-First Forms, Field Cockpit, Tag De-Collision & Setup Balance', () => {
  const overlays: OverlayOptions = {
    showQuads: true,
    showCornerIndices: false,
    showTagIds: true,
    showRejected: false,
    showObjects: true,
    showDepth: true,
    showCrosshair: false,
  };

  it('uses viewport-locked .camera-workspace with inline .camera-stage-switcher and 5-KPI hairline bar in CameraTuningView', () => {
    const snapshot = makeSnapshot();
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);
    const html = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot,
        camera: snapshot.cameras[0],
        store,
        disabled: false,
        saving: false,
        overlays,
        selectedTagId: null,
        onSelectCamera: () => {},
        onSelectTag: () => {},
        onToggleOverlay: () => {},
        onUpdateConfig: async () => {},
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

    expect(html).toContain('Clean View');
    expect(html).toContain('Fullscreen');
    expect(html).toContain('class="camera-workspace"');
    expect(html).toContain('class="camera-stage-switcher"');
    expect(html).not.toContain('class="cam-switcher"');
    expect(html).toContain('telemetry-bar telemetry-bar-5');
    expect(html).toContain('class="tuning-drawer"');
    expect(html).toContain('class="tuning-drawer-body"');
  });

  it('orders Exposure & Gain and Stream Bandwidth first in CaptureStreamTab, collapses low-frequency groups, and removes duplicate Identify Camera', () => {
    const html = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: makeCamera(),
        totalBandwidthKbps: 420,
        bandwidthCapKbps: 4000,
        disabled: false,
        onUpdateConfig: async () => {},
        onOpenCopyDialog: () => {},
      }),
    );

    const expIdx = html.indexOf('Exposure &amp; Gain');
    const streamIdx = html.indexOf('Stream Bandwidth');
    const modeIdx = html.indexOf('Capture Mode &amp; Readback');
    const latencyIdx = html.indexOf('Timestamp Latency Offset');
    const identityIdx = html.indexOf('Camera Identity &amp; Power');

    expect(expIdx).toBeGreaterThan(-1);
    expect(streamIdx).toBeGreaterThan(expIdx);
    expect(modeIdx).toBeGreaterThan(streamIdx);
    expect(latencyIdx).toBeGreaterThan(modeIdx);
    expect(identityIdx).toBeGreaterThan(latencyIdx);

    // Low-frequency sections sit in collapsed-by-default disclosures
    expect(html).toContain('<details class="panel-disclosure">');
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
    // Duplicate Identify button removed (lives in CameraTuningView video header)
    expect(html).not.toContain('Identify Camera');
  });

  it('keeps saved cameras separate and shows the actual source on healthy streams', () => {
    const cam = makeCamera();
    const saved = makeCamera({stable_key: 'saved', name: 'Desk', persisted_offline: true});
    const snapshot = makeSnapshot({demo_mode: true, sim_mode: true, cameras: [saved, cam]});
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, performance.now());
    const html = renderToStaticMarkup(createElement(OverviewGrid, {
      snapshot, store, disabled: false, onSelectCamera: vi.fn(),
      onUpdateCameraConfig: vi.fn(), onIdentifyCamera: vi.fn(),
      onRescanCameras: vi.fn(), onRequestDeleteCamera: vi.fn(),
    }));
    expect(html).toContain('>SIMULATION<');
    expect(html).not.toContain('>LIVE<');
    expect(html).toMatch(/front-left[\s\S]*<details[^>]*>[\s\S]*Saved cameras[\s\S]*Desk/);
    expect(html.match(/<canvas/g)).toHaveLength(1);
  });

  it('shows field, pose quality and camera feeds without configuration in Match View', () => {
    const snapshot = makeSnapshot();
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, performance.now());
    const render = () => renderToStaticMarkup(createElement(FieldFusionView, {
      snapshot, store, matchView: true, selectedCameraKey: null, selectedTagId: null,
      onSelectCamera: vi.fn(), onOpenSetup: vi.fn(),
    }));
    const html = render();
    expect(html).toContain('Single camera');
    expect(html).toContain('cam-thumb-canvas');
    expect(html).toContain('field-canvas');
    expect(html).not.toContain('Configure Field');
    expect(html).not.toContain('Identify');
    expect(html).not.toContain('Tune');
    snapshot.clock_sync.spread_ms = 75;
    expect(render()).toContain('Check clock sync');
    snapshot.clock_sync.spread_ms = 0;
    vi.spyOn(store, 'computedFusionAgeMs').mockReturnValue(600);
    expect(render()).toContain('Stale pose');
    snapshot.fusion.valid = false;
    expect(render()).toContain('No valid pose');
    snapshot.fusion.disagreement_alert = true;
    expect(render()).toContain('CAMERAS DISAGREE');
  });

  it('renders FieldFusionView in asymmetric .field-cockpit with 2x2 KPIs and without duplicated WPILib Blue Origin header text', () => {
    const snapshot = makeSnapshot();
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);
    const html = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot,
        store,
        selectedCameraKey: snapshot.cameras[0].stable_key,
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );

    expect(html).toContain('class="field-cockpit"');
    expect(html).toContain('field-cockpit-map');
    expect(html).toContain('field-cockpit-side');
    expect(html).toContain('telemetry-bar telemetry-bar-2x2');
    expect(html).not.toContain('WPILib Blue Origin:');
    // Field Graphic toggle renders enabled and checked by default for 2026 Rebuilt
    expect(html).toContain('Field Graphic');
    const graphicInputMatch = html.match(/<input[^>]*id="fm-graphic"[^>]*>/);
    expect(graphicInputMatch).not.toBeNull();
    expect(graphicInputMatch?.[0]).toContain('checked=""');
    expect(graphicInputMatch?.[0]).not.toContain('disabled=""');

    // Demo Arena (no bundled graphic) disables the Field Graphic toggle with helpful tooltip
    const demoHtml = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot: makeSnapshot({field: FIELD_DEMO_ARENA}),
        store,
        selectedCameraKey: snapshot.cameras[0].stable_key,
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(demoHtml).toContain('title="No bundled graphic for this layout"');
    const demoGraphicInput = demoHtml.match(/<input[^>]*id="fm-graphic"[^>]*>/);
    expect(demoGraphicInput).not.toBeNull();
    expect(demoGraphicInput?.[0]).toContain('disabled=""');
  });

  it('de-collides all 32 tag ID labels of 2026 FRC Rebuilt Welded with zero bounding-box overlaps across desktop canvas sizes', () => {
    const bounds = getFieldBounds(FIELD_2026_REBUILT);
    const sizes: [number, number][] = [
      [760, 400],
      [900, 500],
      [1100, 560],
    ];
    for (const [cw, ch] of sizes) {
      const availW = cw - 40 - 24;
      const availH = ch - 26 - 46;
      const pxPerMeter = Math.min(
        availW / bounds.lengthM,
        availH / bounds.widthM,
      );
      const drawW = bounds.lengthM * pxPerMeter;
      const drawH = bounds.widthM * pxPerMeter;
      const fieldLeft = 40 + (availW - drawW) * 0.5;
      const fieldTop = 26 + (availH - drawH) * 0.5;
      const fieldBottom = fieldTop + drawH;

      const inputs = FIELD_2026_REBUILT.tags.map((ft) => ({
        id: ft.id,
        xPx: fieldLeft + (ft.x_m - bounds.minX) * pxPerMeter,
        yPx: fieldTop + (bounds.maxY - ft.y_m) * pxPerMeter,
        yawRad: ft.yaw_rad,
        seen: ft.id === 22 || ft.id === 23 || ft.id === 6 || ft.id === 7,
        selected: false,
        textWidthPx: String(ft.id).length * 6.6,
      }));

      const placed = layoutFieldTagLabels(
        inputs,
        {
          minX: fieldLeft + 2,
          maxX: fieldLeft + drawW - 2,
          minY: fieldTop + 2,
          maxY: fieldBottom - 2,
        },
        Math.max(8, 0.34 * pxPerMeter),
      );
      expect(placed).toHaveLength(FIELD_2026_REBUILT.tags.length);

      for (let i = 0; i < placed.length; i++) {
        for (let j = i + 1; j < placed.length; j++) {
          const a = placed[i].rect;
          const b = placed[j].rect;
          const overlaps =
            a.x < b.x + b.w &&
            a.x + a.w > b.x &&
            a.y < b.y + b.h &&
            a.y + a.h > b.y;
          expect(
            overlaps,
            `tags ${placed[i].id} and ${placed[j].id} overlapped at ${cw}x${ch}`,
          ).toBe(false);
        }
      }
    }
  });

  it('suppresses floating mid-field camera name pills when cameras agree, while drawing leader labels for excluded or disagreeing cameras', () => {
    const makeCtx = () => {
      const drawnTexts: {text: string; y: number}[] = [];
      const ctx = {
        canvas: {width: 900, height: 480},
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        globalAlpha: 1,
        font: '',
        textAlign: 'left',
        textBaseline: 'alphabetic',
        save() {},
        restore() {},
        translate() {},
        rotate() {},
        fillRect() {},
        strokeRect() {},
        beginPath() {},
        closePath() {},
        moveTo() {},
        lineTo() {},
        rect() {},
        arc() {},
        arcTo() {},
        setLineDash() {},
        fill() {},
        stroke() {},
        strokeText() {},
        ellipse() {},
        measureText(t: string) {
          return {width: t.length * 6.5};
        },
        fillText(t: string, _x: number, y: number) {
          drawnTexts.push({text: t, y});
        },
      } as unknown as CanvasRenderingContext2D;
      return {ctx, drawnTexts};
    };

    const cams = [
      makeCamera({stable_key: 'cam-fl', name: 'front-left'}),
      makeCamera({stable_key: 'cam-fr', name: 'front-right'}),
      makeCamera({stable_key: 'cam-rl', name: 'rear-left'}),
    ];
    const basePose = {x_m: 6.0, y_m: 4.0, yaw_rad: 0.2};
    const agreeingFusion = makeSnapshot({cameras: cams}).fusion;
    agreeingFusion.pose_2d = basePose;
    agreeingFusion.contributing_cameras = ['front-left', 'front-right', 'rear-left'];
    agreeingFusion.per_camera_poses = cams.map((c) => ({
      stable_key: c.stable_key,
      name: c.name,
      valid: true,
      included_in_fusion: true,
      exclude_reason: null,
      pose_2d: {...basePose},
      pose_3d: {x_m: 6, y_m: 4, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
      tag_count: 2,
      pose_trust: 'multi_tag',
      ambiguity_ratio: 0.04,
      reproj_rms_px: 0.2,
      frame_age_ms: 12,
    }));

    const legend = makeCtx();
    renderFieldCanvas(legend.ctx, FIELD_2026_REBUILT, agreeingFusion, [
      ...cams,
      makeCamera({stable_key: 'saved', name: 'Saved', persisted_offline: true}),
      makeCamera({stable_key: 'disabled', name: 'Disabled', enabled: false}),
    ], 1000);
    const names = legend.drawnTexts.filter((t) => t.y > 440).map((t) => t.text);
    expect(names).toContain('front-right');
    expect(names).not.toContain('Saved');
    expect(names).not.toContain('Disabled');

    const agree = makeCtx();
    renderFieldCanvas(agree.ctx, FIELD_2026_REBUILT, agreeingFusion, cams, 1000);
    // Compact fused pill (not giant concatenated list)
    expect(agree.drawnTexts.some((t) => t.text === 'FUSED · 3 cams')).toBe(true);
    expect(
      agree.drawnTexts.some((t) => t.text.includes('front-left + front-right')),
    ).toBe(false);
    // Agreeing camera names appear ONLY in the bottom footer bar (y > 440), not floating mid-field
    const midFieldCamLabels = agree.drawnTexts.filter(
      (t) =>
        (t.text === 'front-left' ||
          t.text === 'front-right' ||
          t.text === 'rear-left') &&
        t.y < 440,
    );
    expect(midFieldCamLabels).toHaveLength(0);

    // Excluded camera DOES receive an on-field leader label
    const excludedFusion = {
      ...agreeingFusion,
      per_camera_poses: agreeingFusion.per_camera_poses.map((p, idx) =>
        idx === 2 ? {...p, included_in_fusion: false, exclude_reason: 'stale'} : p,
      ),
    };
    const excl = makeCtx();
    renderFieldCanvas(excl.ctx, FIELD_2026_REBUILT, excludedFusion, cams, 1000);
    expect(
      excl.drawnTexts.some((t) => t.text === 'rear-left (excl)' && t.y < 440),
    ).toBe(true);
  });

  it('fixes SetupTestingView Max Position step="0.01", collapses Advanced NT4 & Sim Topics, styles file picker, and removes redundant header badge', () => {
    const html = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: makeSnapshot({unsaved_changes: false}),
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );

    const maxPosInput = html.match(
      /<input[^>]*name="disagreement_threshold_m"[^>]*>/,
    );
    expect(maxPosInput).not.toBeNull();
    expect(maxPosInput?.[0]).toContain('step="0.01"');
    expect(maxPosInput?.[0]).toContain('value="0.25"');

    // Advanced NT4 & Sim Topics collapsed disclosure + styled file picker
    expect(html).toContain('Advanced NT4 &amp; Sim Topics');
    expect(html).toContain('<details class="panel-disclosure">');
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
    expect(html).toContain('class="file-picker-btn"');
    // Redundant header "Config saved" badge removed; Config Path exposes full path via title tooltip
    expect(html).not.toContain('Config saved');
    expect(html).toContain('title="/opt/frc-vision/config.json"');
    // SetupTestingView exposes AndyMark preset option & Coordinates row
    expect(html).toContain('value="2026-rebuilt-andymark"');
    expect(html).toContain('2026 Rebuilt AndyMark (Official 32 tags)');
    expect(html).toContain('<dt>Coordinates</dt>');
    expect(html).toContain('2027 Center (+X Blue)');

    // AndyMark preset selects 2026-rebuilt-andymark and Demo Arena selects demo-arena + Blue Wall (Legacy)
    const andyHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: makeSnapshot({field: FIELD_2026_REBUILT_ANDYMARK}),
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(andyHtml).toContain('value="2026-rebuilt-andymark" selected=""');
    expect(andyHtml).toContain('2027 Center (+X Blue)');

    const demoSetupHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: makeSnapshot({
          field: {...FIELD_DEMO_ARENA, name: 'Demo Arena (6 Tags)'},
        }),
        transportMode: 'live',
        disabled: false,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => {},
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(demoSetupHtml).toContain('value="demo-arena" selected=""');
    expect(demoSetupHtml).toContain('Blue Wall (Legacy)');
  });
});

describe('Audit fixes: Match Lock confirmation, Recordings download, accessibility, & Setup validation', () => {
  it('keeps Match Lock engage one-click on loopback while ALWAYS requiring dialog confirmation on unlock', () => {
    // Engaging (Off -> ON): one-click on loopback or when no token is configured
    expect(shouldConfirmMatchLockAction(true, false, '10.56.87.11')).toEqual({
      openDialog: false,
      requireToken: false,
    });
    expect(shouldConfirmMatchLockAction(true, true, '127.0.0.1')).toEqual({
      openDialog: false,
      requireToken: false,
    });
    expect(shouldConfirmMatchLockAction(true, true, '10.56.87.11')).toEqual({
      openDialog: true,
      requireToken: true,
    });

    // Unlocking (ON -> Off): ALWAYS opens confirmation dialog even on loopback or without token
    expect(shouldConfirmMatchLockAction(false, false, 'localhost')).toEqual({
      openDialog: true,
      requireToken: false,
    });
    expect(shouldConfirmMatchLockAction(false, true, '127.0.0.1')).toEqual({
      openDialog: true,
      requireToken: false,
    });
    expect(shouldConfirmMatchLockAction(false, false, '10.56.87.11')).toEqual({
      openDialog: true,
      requireToken: false,
    });
    expect(shouldConfirmMatchLockAction(false, true, '10.56.87.11')).toEqual({
      openDialog: true,
      requireToken: true,
    });
  });

  it('derives recording download filename with extension from image_url basename', () => {
    expect(
      extractRecordingDownloadFilename(
        '/api/recordings/00001_cam0_snap.bmp',
        '00001_cam0_snap',
      ),
    ).toBe('00001_cam0_snap.bmp');
    expect(
      extractRecordingDownloadFilename(
        'http://10.56.87.11:5805/api/recordings/frame%2042.png?download=1',
        'frame 42',
      ),
    ).toBe('frame 42.png');
    expect(extractRecordingDownloadFilename('', 'fallback-stem')).toBe('fallback-stem');
  });

  it('surfaces target vision server host in Link telemetry & reconnecting banner and keeps a single <h1> across modals', () => {
    const snapshot = makeSnapshot();
    const headerHtml = renderToStaticMarkup(
      createElement(TrustSafetyHeader, {
        snapshot,
        connectionState: 'reconnecting',
        transportMode: 'live',
        lastUpdateLocalMs: 900,
        serverHost: '10.56.87.11:5805',
        activePage: 'overview',
        selectedCameraName: 'front-left',
        lastError: null,
        saving: false,
        onSelectPage: () => {},
        onSwitchTransport: () => {},
        onToggleMatchLock: async () => {},
        onSaveConfig: async () => {},
        onTriggerFault: async () => {},
        onDismissError: () => {},
      }),
    );

    expect(headerHtml).toContain('trust-link-host');
    expect(headerHtml).toContain('10.56.87.11:5805');
    expect(headerHtml).toContain('Live Server (10.56.87.11:5805) connection dropped');
    // Only the brand title is <h1>; dialog heading is <h2>
    expect(headerHtml.match(/<h1\b/g)).toHaveLength(1);
    expect(headerHtml).toMatch(/<dialog[\s\S]*?<h2\b/);

    const cam = makeCamera();
    const copyHtml = renderToStaticMarkup(
      createElement(CopySettingsDialog, {
        open: false,
        targetCamera: cam,
        allCameras: [cam],
        disabled: false,
        onClose: () => {},
        onConfirm: async () => {},
      }),
    );
    const importHtml = renderToStaticMarkup(
      createElement(ImportConfigDialog, {
        open: false,
        disabled: false,
        onClose: () => {},
        onImport: async () => {},
      }),
    );
    const deleteHtml = renderToStaticMarkup(
      createElement(DeleteCameraDialog, {
        camera: cam,
        disabled: false,
        onClose: () => {},
        onConfirm: async () => {},
      }),
    );
    const calHtml = renderToStaticMarkup(
      createElement(CalibrationTab, {
        camera: cam,
        disabled: false,
        unsavedChanges: false,
        saving: false,
        onSaveConfig: async () => {},
        onStart: async () => {},
        onCapture: async () => {},
        onSolve: async () => {},
        onCancel: async () => {},
        onDeleteSample: async () => {},
        onExportJson: async () => null,
        onImportJson: async () => null,
      }),
    );

    for (const html of [copyHtml, importHtml, deleteHtml, calHtml]) {
      expect(html).not.toMatch(/<h1\b/);
      expect(html).toMatch(/<dialog[\s\S]*?<h2\b/);
    }

    // Calibration import <input type="file"> stays a single accessible focus stop inside .file-picker-btn
    expect(calHtml).toMatch(/<label class="file-picker-btn"[^>]*>[\s\S]*?<input[^>]*type="file"[^>]*>/);
  });

  it('points OverviewGrid empty state to Setup & Testing, validates team IP/port bounds, and renders CommittedRangeSlider', () => {
    const emptySnapshot = makeSnapshot({cameras: []});
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(emptySnapshot, 1000);
    const overviewHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: emptySnapshot,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(overviewHtml).toContain('Setup &amp; Testing');
    expect(overviewHtml).not.toContain('in the header');

    // previewTeamIp caps/warns above MAX_FRC_TEAM_NUMBER (25599) while allowing explicit host override
    expect(previewTeamIp('5687', '', '5810')).toBe('10.56.87.2:5810');
    expect(previewTeamIp(String(MAX_FRC_TEAM_NUMBER), '', '5810')).toBe('10.255.99.2:5810');
    expect(previewTeamIp(String(MAX_FRC_TEAM_NUMBER + 1), '', '5810')).toMatch(/Invalid team #/i);
    expect(previewTeamIp('30000', '10.0.0.2', '5810')).toBe('10.0.0.2:5810');

    const setupHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: makeSnapshot(),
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
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    const teamInput = setupHtml.match(/<input[^>]*name="team_number"[^>]*>/);
    expect(teamInput?.[0]).toContain(`max="${MAX_FRC_TEAM_NUMBER}"`);
    const portInput = setupHtml.match(/<input[^>]*name="server_port"[^>]*>/);
    expect(portInput?.[0]).toContain(`min="${MIN_TCP_PORT}"`);
    expect(portInput?.[0]).toContain(`max="${MAX_TCP_PORT}"`);

    const sliderHtml = renderToStaticMarkup(
      createElement(CommittedRangeSlider, {
        id: 'test-slider',
        name: 'exposure_ms',
        label: 'Exposure',
        helpTip: 'Short shutter reduces blur',
        hint: '2–6 ms',
        min: 1,
        max: 20,
        step: 0.5,
        value: 4.5,
        formatValue: (v) => `${v.toFixed(1)} ms`,
        disabled: true,
        onCommit: async () => true,
      }),
    );
    expect(sliderHtml).toContain('for="test-slider"');
    expect(sliderHtml).toContain('4.5 ms');
    expect(sliderHtml).toContain('disabled=""');
    expect(sliderHtml).toContain('label-help-tip');
  });
});

describe('Transport-aware talOS IPC vs NT4 rendering & POST /api/talos', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  function makeTalosSnapshot(
    talosOverrides: Partial<NonNullable<AppSnapshot['talos']>> = {},
    snapOverrides: Partial<AppSnapshot> = {},
  ): AppSnapshot {
    return makeSnapshot({
      robot_transport: 'talos',
      // Verify full crash-safety even when backend sends nt4: null in talos mode.
      nt4: null as unknown as AppSnapshot['nt4'],
      talos: {
        node_name: 'vision',
        connected: true,
        published_topics: [
          '/vision/state/front_left',
          '/vision/state/front_right',
        ],
        status_topic: '/vision/status',
        detections_topic: '/vision/event/detections',
        frames_published: 482,
        last_publish_age_ms: 14,
        sim_mode: false,
        sim_pose_active: false,
        sim_occlusion_active: false,
        use_imu_prior: false,
        imu_yaw_topic: '/imu/state',
        ...talosOverrides,
      },
      ...snapOverrides,
    });
  }

  it('renders talOS IPC status pills and Host Monotonic clock in TrustSafetyHeader while suppressing NT4 clock warnings', () => {
    const renderHeader = (snapshot: AppSnapshot) =>
      renderToStaticMarkup(
        createElement(TrustSafetyHeader, {
          snapshot,
          connectionState: 'connected',
          transportMode: 'live',
          lastUpdateLocalMs: 950,
          activePage: 'overview',
          selectedCameraName: 'front-left',
          lastError: null,
          saving: false,
          onSelectPage: () => {},
          onSwitchTransport: () => {},
          onToggleMatchLock: async () => {},
          onSaveConfig: async () => {},
          onTriggerFault: async () => {},
          onDismissError: () => {},
        }),
      );

    // Live talOS IPC with simulated stale NT4-like clock_sync warning suppressed
    const liveTalosHtml = renderHeader(
      makeTalosSnapshot(
        {connected: true, sim_mode: false, frames_published: 482, last_publish_age_ms: 14},
        {
          clock_sync: {
            shared_clock: false,
            clock_domain: 'CLOCK_MONOTONIC',
            spread_ms: 1.2,
            warning: 'NT4 RTT offset not synced',
          },
        },
      ),
    );
    expect(liveTalosHtml).toContain('talOS IPC');
    expect(liveTalosHtml).toContain('>Live<');
    expect(liveTalosHtml).toContain('482 frames');
    expect(liveTalosHtml).toContain('last publish 14 ms');
    expect(liveTalosHtml).toContain('>Host Monotonic<');
    expect(liveTalosHtml).not.toContain('Waiting for NT4 RTT clock sync');
    expect(liveTalosHtml).not.toContain('>NT4<');
    expect(liveTalosHtml).toContain('No talOS IPC or configuration warnings.');

    // Sim talOS IPC (active chassis pose)
    const simTalosHtml = renderHeader(
      makeTalosSnapshot({
        connected: true,
        sim_mode: true,
        sim_pose_active: true,
        sim_occlusion_active: true,
      }),
    );
    expect(simTalosHtml).toContain('>Sim<');
    expect(simTalosHtml).toContain('Sim Pose (talOS IPC)');
    expect(simTalosHtml).not.toContain('Robot NT4');

    // Offline talOS IPC surfaces fault clearly
    const offlineTalosHtml = renderHeader(
      makeTalosSnapshot({connected: false, last_publish_age_ms: null}),
    );
    expect(offlineTalosHtml).toContain('>Offline<');
    expect(offlineTalosHtml).toContain('talOS IPC OFFLINE');
    expect(offlineTalosHtml).toContain('Check talOS Settings');

    // NT4 mode (undefined robot_transport) remains 100% unchanged
    const nt4Html = renderHeader(makeSnapshot());
    expect(nt4Html).toContain('>NT4<');
    expect(nt4Html).toContain('>Synced<');
    expect(nt4Html).toContain('10.56.87.2:5810');
    expect(nt4Html).not.toContain('talOS IPC');
  });

  it('replaces the NT4 form with the talOS IPC panel in SetupTestingView and updates FieldFusionView label', () => {
    const renderSetup = (snapshot: AppSnapshot, disabled = false) =>
      renderToStaticMarkup(
        createElement(SetupTestingView, {
          snapshot,
          transportMode: 'live',
          disabled,
          saving: false,
          onSaveConfig: async () => {},
          onExportConfig: async () => {},
          onOpenImport: () => {},
          onRescanCameras: async () => {},
          onUpdateNt4: async () => true,
          onUpdateTalos: async () => true,
          onUpdateFusion: async () => {},
          onSetFieldLayout: async () => {},
          onSwitchTransport: () => {},
          onTriggerFault: async () => {},
        }),
      );

    // Sim mode ON: shows Chassis Pose, MuJoCo Occlusion, published topics, and IMU toggle
    const simSnap = makeTalosSnapshot({
      sim_mode: true,
      sim_pose_active: true,
      sim_occlusion_active: true,
      use_imu_prior: false,
      imu_yaw_topic: '/odometry/imu',
    });
    const simHtml = renderSetup(simSnap, false);
    expect(simHtml).toContain('talOS IPC');
    expect(simHtml).toContain('Host Monotonic (shared IPC)');
    expect(simHtml).toContain('482 published');
    expect(simHtml).toContain('/vision/state/front_left');
    expect(simHtml).toContain('/vision/state/front_right');
    expect(simHtml).toContain('/vision/status');
    expect(simHtml).toContain('/vision/event/detections');
    expect(simHtml).toContain('Chassis Pose');
    expect(simHtml).toContain('MuJoCo Occlusion');
    expect(simHtml).toContain('Use IMU Heading Prior');
    expect(simHtml).toContain('/odometry/imu');
    expect(simHtml).toContain('Robot Transport');
    expect(simHtml).toContain('Transport Clock');
    // NT4 form controls must not appear in talos mode
    expect(simHtml).not.toContain('name="team_number"');
    expect(simHtml).not.toContain('name="server_port"');
    expect(simHtml).not.toContain('name="table_prefix"');
    expect(simHtml).not.toContain('Apply NT4 Settings');
    // Field Layout, Fusion Limits, Backup/Export/Import, Diagnostics stay intact
    expect(simHtml).toContain('Active AprilTag Field Map');
    expect(simHtml).toContain('Multi-Camera Fusion Disagreement Limits');
    expect(simHtml).toContain('Export JSON');
    expect(simHtml).toContain('Import JSON');
    const imuUnlocked = simHtml.match(/<input[^>]*name="talos_use_imu_prior"[^>]*>/);
    expect(imuUnlocked).not.toBeNull();
    expect(imuUnlocked?.[0]).not.toContain('checked=""');
    expect(imuUnlocked?.[0]).not.toContain('disabled=""');

    // Live non-sim mode, empty imu_yaw_topic, Match Lock enabled
    const lockedSnap = makeTalosSnapshot(
      {
        sim_mode: false,
        use_imu_prior: true,
        imu_yaw_topic: '',
      },
      {match_lock: true},
    );
    const lockedHtml = renderSetup(lockedSnap, true);
    expect(lockedHtml).not.toContain('Simulation Inputs');
    expect(lockedHtml).not.toContain('MuJoCo Occlusion');
    expect(lockedHtml).toContain('None configured');
    expect(lockedHtml).toContain('Locked while Match Lock is active.');
    const imuLocked = lockedHtml.match(/<input[^>]*name="talos_use_imu_prior"[^>]*>/);
    expect(imuLocked?.[0]).toContain('checked=""');
    expect(imuLocked?.[0]).toContain('disabled=""');

    // FieldFusionView uses transport-aware setup button label
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(simSnap, 1000);
    const fieldTalosHtml = renderToStaticMarkup(
      createElement(FieldFusionView, {
        snapshot: simSnap,
        store,
        selectedCameraKey: simSnap.cameras[0].stable_key,
        selectedTagId: null,
        onSelectCamera: () => {},
        onOpenSetup: () => {},
      }),
    );
    expect(fieldTalosHtml).toContain('Configure Field / talOS');
    expect(fieldTalosHtml).not.toContain('Configure Field / NT4');
  });

  it('sends POST /api/talos for IMU toggle and enforces Match Lock in both live and replay transports', async () => {
    const talosRequests: Array<{url: string; method?: string; body?: string}> = [];
    const updatedSnap = makeTalosSnapshot({use_imu_prior: true});
    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/talos')) {
        talosRequests.push({
          url,
          method: init?.method,
          body: typeof init?.body === 'string' ? init.body : undefined,
        });
        if (talosRequests.length === 1) {
          return new Response(JSON.stringify(updatedSnap), {
            status: 200,
            headers: {'Content-Type': 'application/json'},
          });
        }
        return new Response(
          JSON.stringify({error: 'match_lock_active', match_lock: true}),
          {status: 423, headers: {'Content-Type': 'application/json'}},
        );
      }
      return new Response(JSON.stringify(makeTalosSnapshot()), {
        status: 200,
        headers: {'Content-Type': 'application/json'},
      });
    }) as typeof fetch;

    try {
      const store = createVisionStore({
        initialMode: 'live',
        createLiveTransport: () =>
          new LiveVisionTransport({
            httpBaseUrl: 'http://127.0.0.1:5806',
            statePollMs: 0,
            wsSilenceTimeoutMs: 0,
          }),
      });
      store.start();
      const okSnap = await store.updateTalos({use_imu_prior: true});
      expect(okSnap?.talos?.use_imu_prior).toBe(true);
      expect(talosRequests[0]).toEqual({
        url: 'http://127.0.0.1:5806/api/talos',
        method: 'POST',
        body: JSON.stringify({use_imu_prior: true}),
      });

      const lockedRes = await store.updateTalos({use_imu_prior: false});
      expect(lockedRes).toBeNull();
      expect(store.getUiState().lastErrorLocked).toBe(true);
      expect(store.getUiState().lastErrorStatus).toBe(423);
      store.stop();
    } finally {
      globalThis.fetch = origFetch;
    }

    // Replay transport in talos mode mirrors POST /api/talos & Match Lock 423
    const replayTalos = new ReplayVisionTransport({robotTransport: 'talos'});
    const toggled = await replayTalos.updateTalos({use_imu_prior: true});
    expect(toggled.robot_transport).toBe('talos');
    expect(toggled.talos?.use_imu_prior).toBe(true);
    await replayTalos.setMatchLock(true);
    await expect(replayTalos.updateTalos({use_imu_prior: false})).rejects.toMatchObject({
      name: 'TransportError',
      status: 423,
      locked: true,
    });
  });

  it('prevents false Stream Stale / Frozen banners on healthy Overview thumbnails while tripping on genuine freezes and server stalls', () => {
    const nowSpy = vi.spyOn(performance, 'now');
    let callbacks: {onConnectionChange: (s: 'connected' | 'reconnecting') => void} | null = null;
    const dummyTransport = {
      mode: 'live' as const,
      start(cb: {onConnectionChange: (s: 'connected' | 'reconnecting') => void}) {
        callbacks = cb;
        cb.onConnectionChange('connected');
      },
      stop() {},
      setStreamSelection() {},
    };

    const store = createVisionStore({
      initialMode: 'live',
      uiThrottleMs: 0,
      createLiveTransport: () => dummyTransport as never,
    });
    store.start();

    try {
      const cams = [
        makeCamera({stable_key: 'cam-fl', name: 'front_left', actual_fps: 53, frame_age_ms: 40}),
        makeCamera({stable_key: 'cam-fr', name: 'front_right', actual_fps: 53, frame_age_ms: 40}),
        makeCamera({stable_key: 'cam-rl', name: 'rear_left', actual_fps: 53, frame_age_ms: 40}),
        makeCamera({stable_key: 'cam-rr', name: 'rear_right', actual_fps: 53, frame_age_ms: 40}),
      ];
      const snap = makeSnapshot({cameras: cams});
      nowSpy.mockReturnValue(1000);
      store.applySnapshot(snap, 1000);
      store.setStreamSelection('cam-fl', 'overview');

      // Ingest healthy Overview thumbnail packets at t=1000
      for (const cam of cams) {
        store.ingestPacket(
          {
            version: 2,
            flags: 1,
            isThumb: true,
            isJpeg: false,
            width: 320,
            height: 180,
            sourceWidth: 1280,
            sourceHeight: 720,
            pixels: new Uint8Array(0),
            meta: {
              stable_key: cam.stable_key,
              camera_name: cam.name,
              is_thumb: true,
              source_width: 1280,
              source_height: 720,
              stream_width: 320,
              stream_height: 180,
              frame_age_ms: 40,
              actual_fps: 53,
              latency_ms: 2.1,
              estimated_bitrate_kbps: 140,
              status: 'ok',
              os_fault: 'none',
              identify_active: false,
              calibrated_for_resolution: true,
              result: {
                camera_id: cam.camera_id,
                camera_name: cam.name,
                sequence: 10,
                capture_ns: 1_000_000_000,
                frame_age_ms: 40,
                process_us: 2100,
                gpu_us: 0,
                width: 1280,
                height: 720,
                backend: 'cpu',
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
                  timestamp_ns: 1_000_000_000,
                  x_m: 2,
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
                  reproj_rms_px: 0.2,
                  ambiguity_ratio: 0.03,
                  tag_count: 2,
                  rejected_tag_count: 0,
                  used_imu_prior: false,
                },
              },
            },
          },
          1000,
        );
      }

      const renderOverview = () =>
        renderToStaticMarkup(
          createElement(OverviewGrid, {
            snapshot: store.getUiState().snapshot!,
            store,
            disabled: false,
            onSelectCamera: () => {},
            onUpdateCameraConfig: async () => {},
            onIdentifyCamera: async () => {},
            onRescanCameras: async () => {},
            onRequestDeleteCamera: () => {},
          }),
        );

      // 800 ms gap on healthy Overview thumbnails -> ZERO false stale warnings, 4/4 active
      nowSpy.mockReturnValue(1800);
      const jitterHtml = renderOverview();
      expect(jitterHtml).toContain('<strong>4/4</strong> active');
      expect(jitterHtml).not.toContain('Stream Stale / Frozen');
      expect(jitterHtml).not.toContain('STALE / FROZEN');

      // Genuine thumbnail freeze past 2000 ms (t=3100 -> 2140 ms) -> surfaces STALE / FROZEN
      nowSpy.mockReturnValue(3100);
      const frozenHtml = renderOverview();
      expect(frozenHtml).toContain('<strong>0/4</strong> active');
      expect(frozenHtml).toContain('Stream Stale / Frozen');
      expect(frozenHtml).toContain('STALE / FROZEN');

      // Server-reported single-camera stall while others are fresh -> only stalled camera flags
      nowSpy.mockReturnValue(1200);
      const stalledSnap = makeSnapshot({
        cameras: [
          makeCamera({
            stable_key: 'cam-fl',
            name: 'front_left',
            status: 'stale',
            frame_age_ms: 900,
          }),
          ...cams.slice(1),
        ],
      });
      store.applySnapshot(stalledSnap, 1200);
      const partialStallHtml = renderOverview();
      expect(partialStallHtml).toContain('<strong>3/4</strong> active');
      expect(partialStallHtml).toContain('Stream Stale / Frozen');
      expect(callbacks).not.toBeNull();
    } finally {
      store.stop();
    }
  });
});

describe('NT4 team loopback auto-clear & initial 403 connection diagnostics', () => {
  it('formats FRC team IPs cleanly and auto-clears default loopback hosts on team changes while preserving explicit overrides', () => {
    expect(formatFrcTeamIp(1)).toBe('10.0.1.2');
    expect(formatFrcTeamIp(42)).toBe('10.0.42.2');
    expect(formatFrcTeamIp(5687)).toBe('10.56.87.2');
    expect(formatFrcTeamIp(MAX_FRC_TEAM_NUMBER)).toBe('10.255.99.2');
    expect(formatFrcTeamIp(0)).toBeNull();
    expect(formatFrcTeamIp(-5)).toBeNull();
    expect(formatFrcTeamIp(MAX_FRC_TEAM_NUMBER + 1)).toBeNull();
    expect(formatFrcTeamIp(56.87)).toBeNull();
    expect(formatFrcTeamIp(Number.NaN)).toBeNull();

    expect(isDefaultLoopbackHost('127.0.0.1')).toBe(true);
    expect(isDefaultLoopbackHost('localhost')).toBe(true);
    expect(isDefaultLoopbackHost(' LOCALHOST ')).toBe(true);
    expect(isDefaultLoopbackHost('')).toBe(false);
    expect(isDefaultLoopbackHost('10.56.87.2')).toBe(false);
    expect(isDefaultLoopbackHost('roborio-5687-frc.local')).toBe(false);

    // Changing Team 0 -> 5687 auto-clears default loopback placeholder when host wasn't manually edited in this session.
    expect(resolveNextNtHostOnTeamChange('5687', '127.0.0.1', false)).toBe('');
    expect(resolveNextNtHostOnTeamChange('5687', 'localhost', false)).toBe('');
    expect(resolveNextNtHostOnTeamChange('5687', ' 127.0.0.1 ', false)).toBe('');

    // Explicit host edit in the current session is ALWAYS preserved (including explicit loopback override).
    expect(resolveNextNtHostOnTeamChange('5687', '127.0.0.1', true)).toBe('127.0.0.1');
    expect(resolveNextNtHostOnTeamChange('5687', 'localhost', true)).toBe('localhost');

    // Non-loopback custom host is never auto-cleared when changing team number.
    expect(resolveNextNtHostOnTeamChange('5687', '10.56.87.9', false)).toBe('10.56.87.9');
    expect(resolveNextNtHostOnTeamChange('5687', 'roborio-5687-frc.local', false)).toBe(
      'roborio-5687-frc.local',
    );

    // Zero, empty, or out-of-range team numbers do not clear the host.
    expect(resolveNextNtHostOnTeamChange('0', '127.0.0.1', false)).toBe('127.0.0.1');
    expect(resolveNextNtHostOnTeamChange('', '127.0.0.1', false)).toBe('127.0.0.1');
    expect(
      resolveNextNtHostOnTeamChange(String(MAX_FRC_TEAM_NUMBER + 1), '127.0.0.1', false),
    ).toBe('127.0.0.1');
  });

  it('renders clear fixed-height Server Host resolution hints in SetupTestingView for both auto-resolved and overridden states', () => {
    expect(formatNt4ServerHostHint('5687', '')).toEqual({
      text: 'Resolves to 10.56.87.2 (Team 5687)',
      tone: 'neutral',
    });
    expect(formatNt4ServerHostHint('5687', '127.0.0.1')).toEqual({
      text: 'Explicit host "127.0.0.1" overrides Team 5687 (clear host to use 10.56.87.2)',
      tone: 'warn',
    });
    expect(formatNt4ServerHostHint(String(MAX_FRC_TEAM_NUMBER + 1), '')).toMatchObject({
      tone: 'fault',
    });

    const baseNt4 = makeSnapshot().nt4;
    const renderSetup = (teamNumber: number, serverHost: string) =>
      renderToStaticMarkup(
        createElement(SetupTestingView, {
          snapshot: makeSnapshot({
            nt4: {
              ...baseNt4,
              team_number: teamNumber,
              server_host: serverHost,
              resolved_address: serverHost
                ? `${serverHost}:5810`
                : `${formatFrcTeamIp(teamNumber) ?? '127.0.0.1'}:5810`,
            },
          }),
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
          onSwitchTransport: () => {},
          onTriggerFault: async () => {},
        }),
      );

    const autoHtml = renderSetup(5687, '');
    expect(autoHtml).toContain('nt4-host-hint');
    expect(autoHtml).toContain('Resolves to 10.56.87.2 (Team 5687)');

    const overrideHtml = renderSetup(5687, '127.0.0.1');
    expect(overrideHtml).toContain('nt4-host-hint text-warn');
    expect(overrideHtml).toContain(
      'Explicit host &quot;127.0.0.1&quot; overrides Team 5687 (clear host to use 10.56.87.2)',
    );
  });

  it('surfaces HTTP 403 and network errors cleanly below action buttons in ConnectingState', () => {
    const idleHtml = renderToStaticMarkup(
      createElement(ConnectingState, {
        serverHost: 'outlierss-mac-mini.local:5805',
        lastError: null,
        lastErrorStatus: null,
        onLaunchReplay: () => {},
        onRetryLive: () => {},
      }),
    );
    expect(idleHtml).toContain('Connecting to Theia Vision Engine…');
    expect(idleHtml).toContain('outlierss-mac-mini.local:5805');
    expect(idleHtml).toContain('class="connecting-error-slot"');
    expect(idleHtml).not.toContain('role="alert"');

    const forbiddenHtml = renderToStaticMarkup(
      createElement(ConnectingState, {
        serverHost: 'outlierss-mac-mini.local:5805',
        lastError:
          'Host header rejected (403): forbidden Host header. Connect using the Mac mini IP address, localhost, or its configured .local hostname.',
        lastErrorStatus: 403,
        onLaunchReplay: () => {},
        onRetryLive: () => {},
      }),
    );
    expect(forbiddenHtml).toContain('role="alert"');
    expect(forbiddenHtml).toContain('HTTP 403 — Request Rejected');
    expect(forbiddenHtml).toContain('forbidden Host header');
    // Error diagnostic slot stays strictly below action buttons so buttons never shift when an initial error arrives.
    expect(forbiddenHtml.indexOf('Retry Live Server')).toBeLessThan(
      forbiddenHtml.indexOf('connecting-error-slot'),
    );

    const unreachableHtml = renderToStaticMarkup(
      createElement(ConnectingState, {
        serverHost: '10.56.87.11:5805',
        lastError: 'Vision server unreachable: Failed to fetch',
        lastErrorStatus: 0,
        onLaunchReplay: () => {},
        onRetryLive: () => {},
      }),
    );
    expect(unreachableHtml).toContain('Connection Error');
    expect(unreachableHtml).toContain('Vision server unreachable: Failed to fetch');
  });
});

describe('Boot-offline camera decluttering in Field/Match views & Clear All Offline in Overview', () => {
  it('excludes persisted_offline cameras from Contributing Cameras and Per-Camera Poses while preserving mid-session drops and showing a single configured-offline notice', () => {
    const liveFrontRight = makeCamera({
      stable_key: '0x21240000af12076',
      name: 'Front_Right',
      hardware_id: 'usb:0af1:2076',
      persisted_offline: false,
      enabled: true,
      status: 'ok',
    });
    const midSessionDrop = makeCamera({
      stable_key: '0x2111000012345678',
      name: 'Rear_Left',
      persisted_offline: false,
      enabled: true,
      status: 'disconnected',
      os_fault: 'bus_dropped',
    });
    const configuredOffline = makeCamera({
      stable_key: '0x21210000edc2076',
      name: 'Front_Left',
      hardware_id: 'usb:0edc:2076',
      persisted_offline: true,
      enabled: true,
      extrinsics_valid: true,
      latest_result: null,
    });
    const unconfiguredBenchOffline = makeCamera({
      stable_key: '0x999900000c456366',
      name: 'Bench_Cam',
      persisted_offline: true,
      enabled: true,
      extrinsics: null,
      extrinsics_valid: false,
      calibrations: {},
      latest_result: null,
    });

    const baseSnap = makeSnapshot({
      cameras: [
        liveFrontRight,
        midSessionDrop,
        configuredOffline,
        unconfiguredBenchOffline,
      ],
    });
    baseSnap.fusion = {
      ...baseSnap.fusion,
      contributing_cameras: ['Front_Right'],
      contributing_camera_keys: [liveFrontRight.stable_key],
      per_camera_poses: [
        {
          stable_key: liveFrontRight.stable_key,
          name: 'Front_Right',
          valid: true,
          included_in_fusion: true,
          exclude_reason: null,
          pose_2d: {x_m: 2.1, y_m: 3.2, yaw_rad: 0},
          pose_3d: {x_m: 2.1, y_m: 3.2, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 2,
          pose_trust: 'multi_tag',
          ambiguity_ratio: 0.04,
          reproj_rms_px: 0.25,
          frame_age_ms: 14,
        },
        {
          stable_key: midSessionDrop.stable_key,
          name: 'Rear_Left',
          valid: false,
          included_in_fusion: false,
          exclude_reason: 'Disconnected',
          pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
          pose_3d: {x_m: 0, y_m: 0, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 0,
          pose_trust: 'invalid',
          ambiguity_ratio: 0,
          reproj_rms_px: 0,
          frame_age_ms: 1800,
        },
        {
          stable_key: configuredOffline.stable_key,
          name: 'Front_Left',
          valid: false,
          included_in_fusion: false,
          exclude_reason: 'Offline',
          pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
          pose_3d: {x_m: 0, y_m: 0, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 0,
          pose_trust: 'invalid',
          ambiguity_ratio: 0,
          reproj_rms_px: 0,
          frame_age_ms: 99999,
        },
        {
          stable_key: unconfiguredBenchOffline.stable_key,
          name: 'Bench_Cam',
          valid: false,
          included_in_fusion: false,
          exclude_reason: 'Offline',
          pose_2d: {x_m: 0, y_m: 0, yaw_rad: 0},
          pose_3d: {x_m: 0, y_m: 0, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 0,
          pose_trust: 'invalid',
          ambiguity_ratio: 0,
          reproj_rms_px: 0,
          frame_age_ms: 99999,
        },
      ],
    };

    // Pure helpers exclude boot-offline cameras while keeping live + mid-session dropped cameras
    const slots = buildContributingCameraSlots(baseSnap.cameras, baseSnap.fusion);
    expect(slots).toEqual([
      {key: liveFrontRight.stable_key, name: 'Front_Right', active: true},
      {key: midSessionDrop.stable_key, name: 'Rear_Left', active: false},
    ]);
    const orderedPoses = filterOrderedPerCameraPoses(
      baseSnap.cameras,
      baseSnap.fusion.per_camera_poses,
    );
    expect(orderedPoses.map((p) => p.name)).toEqual(['Front_Right', 'Rear_Left']);

    const configuredOfflineList = getConfiguredOfflineCameras(baseSnap.cameras);
    expect(configuredOfflineList.map((c) => c.name)).toEqual(['Front_Left']);
    expect(formatConfiguredOfflineNotice(configuredOfflineList)).toBe(
      'Configured camera offline at boot: Front_Left',
    );
    expect(
      formatConfiguredOfflineNotice([
        configuredOffline,
        makeCamera({stable_key: 'cam-3', name: 'Side_Right', persisted_offline: true}),
      ]),
    ).toBe('2 configured cameras offline at boot: Front_Left, Side_Right');

    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(baseSnap, 1000);

    for (const matchView of [false, true]) {
      const html = renderToStaticMarkup(
        createElement(FieldFusionView, {
          matchView,
          snapshot: baseSnap,
          store,
          selectedCameraKey: liveFrontRight.stable_key,
          selectedTagId: null,
          onSelectCamera: () => {},
          onOpenSetup: () => {},
        }),
      );
      expect(html).toContain('1 / 2 active');
      expect(html).toContain('Front_Right');
      expect(html).toContain('Rear_Left');
      expect(html).toContain('class="field-offline-notice"');
      expect(html).toContain('Configured camera offline at boot: Front_Left');
      expect(html).not.toContain('Bench_Cam');
      if (!matchView) {
        // Per-Camera Pose Estimates table contains ONLY live + mid-session drop rows, zero boot-offline rows
        const tableSection = html.slice(html.indexOf('Per-Camera Pose Estimates'));
        expect(tableSection).toContain('Front_Right');
        expect(tableSection).toContain('Rear_Left');
        expect(tableSection).not.toContain('Front_Left');
        expect(tableSection).not.toContain('Bench_Cam');
      }
    }

    // Unconfigured-only boot-offline camera produces ZERO notice in Field & Match views
    const benchOnlySnap = makeSnapshot({
      cameras: [liveFrontRight, unconfiguredBenchOffline],
    });
    store.applySnapshot(benchOnlySnap, 1000);
    for (const matchView of [false, true]) {
      const html = renderToStaticMarkup(
        createElement(FieldFusionView, {
          matchView,
          snapshot: benchOnlySnap,
          store,
          selectedCameraKey: liveFrontRight.stable_key,
          selectedTagId: null,
          onSelectCamera: () => {},
          onOpenSetup: () => {},
        }),
      );
      expect(html).not.toContain('field-offline-notice');
      expect(html).not.toContain('Bench_Cam');
    }
  });

  it('renders Clear All Offline and Configured vs Unconfigured chips in OverviewGrid saved drawer and enforces Match Lock', () => {
    const liveCam = makeCamera({stable_key: 'live-1', name: 'Front_Right'});
    const calMountedOffline = makeCamera({
      stable_key: 'off-1',
      name: 'Front_Left',
      hardware_id: 'usb:0edc:2076',
      persisted_offline: true,
      extrinsics_valid: true,
      calibrations: {
        '1280x720': {
          width: 1280,
          height: 720,
          distortion_model: 'radtan',
          fx: 800,
          fy: 800,
          cx: 640,
          cy: 360,
          reproj_error_px: 0.22,
          quality_label: 'Good',
          timestamp_iso: '2026-04-01T00:00:00Z',
        },
      },
    });
    const unconfiguredOffline = makeCamera({
      stable_key: 'off-2',
      name: 'Bench_Cam',
      persisted_offline: true,
      extrinsics: null,
      extrinsics_valid: false,
      calibrations: {},
    });

    expect(describeSavedCameraConfig(calMountedOffline)).toEqual({
      label: 'Calibrated · Mounted',
      severity: 'ok',
      configured: true,
    });
    expect(
      describeSavedCameraConfig({...calMountedOffline, extrinsics: null, extrinsics_valid: false}),
    ).toEqual({
      label: 'Calibrated',
      severity: 'ok',
      configured: true,
    });
    expect(describeSavedCameraConfig({...calMountedOffline, calibrations: {}})).toEqual({
      label: 'Mounted',
      severity: 'ok',
      configured: true,
    });
    expect(
      describeSavedCameraConfig({
        ...unconfiguredOffline,
        raw_invalid_extrinsics: {x_m: 'bad'},
      }),
    ).toEqual({
      label: 'Invalid Mount',
      severity: 'warn',
      configured: true,
    });
    expect(describeSavedCameraConfig(unconfiguredOffline)).toEqual({
      label: 'Unconfigured',
      severity: 'neutral',
      configured: false,
    });

    const snapshot = makeSnapshot({
      cameras: [liveCam, calMountedOffline, unconfiguredOffline],
    });
    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snapshot, 1000);

    const onClear = vi.fn(async () => {});
    const unlockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
        onClearOfflineCameras: onClear,
      }),
    );
    expect(unlockedHtml).toContain('Saved cameras · 2 offline');
    expect(unlockedHtml).toContain('Clear All Offline');
    expect(unlockedHtml).toContain('Calibrated · Mounted');
    expect(unlockedHtml).toContain('Unconfigured');
    expect(unlockedHtml).toContain('usb:0edc:2076');
    const unlockedClearBtn = unlockedHtml.match(
      /<button[^>]*saved-cameras-clear-btn[^>]*>/,
    );
    expect(unlockedClearBtn?.[0]).toBeTruthy();
    expect(unlockedClearBtn?.[0]).not.toContain('disabled=""');

    const lockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: {...snapshot, match_lock: true},
        store,
        disabled: true,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
        onClearOfflineCameras: onClear,
      }),
    );
    const lockedClearBtn = lockedHtml.match(
      /<button[^>]*saved-cameras-clear-btn[^>]*>/,
    );
    expect(lockedClearBtn?.[0]).toContain('disabled=""');
  });
});

describe('2027 upgrades UI: Blur-Capped AE, Quarantine, CPU/Load, & FMS Stream Shedding', () => {
  it('renders Blur-Capped Auto-Exposure toggle, shutter ceiling slider, disables raw AE/AG when ON, and respects Match Lock', () => {
    const camOff = makeCamera({
      requested_controls: {
        auto_exposure: false,
        exposure_ms: 4.0,
        auto_gain: false,
        gain: 10,
        blur_capped_ae: false,
        max_auto_exposure_ms: 2.5,
      },
      actual_controls: {
        auto_exposure: false,
        exposure_ms: 4.0,
        auto_gain: false,
        gain: 10,
      },
    });
    const offHtml = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: camOff,
        totalBandwidthKbps: 300,
        bandwidthCapKbps: 4000,
        disabled: false,
        onUpdateConfig: async () => true,
        onOpenCopyDialog: () => {},
      }),
    );
    expect(offHtml).toContain('Blur-Capped Auto-Exposure');
    expect(offHtml).not.toContain('name="max_auto_exposure_ms"');

    const camOn = makeCamera({
      requested_controls: {
        auto_exposure: false,
        exposure_ms: 2.5,
        auto_gain: false,
        gain: 14,
        blur_capped_ae: true,
        max_auto_exposure_ms: 2.5,
      },
      actual_controls: {
        auto_exposure: false,
        exposure_ms: 2.3,
        auto_gain: false,
        gain: 18,
      },
    });
    const onHtml = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: camOn,
        totalBandwidthKbps: 300,
        bandwidthCapKbps: 4000,
        disabled: false,
        onUpdateConfig: async () => true,
        onOpenCopyDialog: () => {},
      }),
    );
    expect(onHtml).toContain('Max Shutter Ceiling (ms)');
    expect(onHtml).toContain('name="max_auto_exposure_ms"');
    expect(onHtml).toContain('min="0.2"');
    expect(onHtml).toContain('max="20"');
    expect(onHtml).toContain('step="0.1"');
    expect(onHtml).toContain('Holds exposure ≤ ceiling, ramps gain if darker');
    expect(onHtml).toContain('Cap ≤ 2.5 ms');
    expect(onHtml).toContain('2.3 ms');
    expect(onHtml).toContain('>18<');
    // Raw Auto Exposure & Auto Sensor Gain checkboxes are disabled when blur_capped_ae is ON
    const autoExpMatch = onHtml.match(/<input[^>]*type="checkbox"[^>]*><span>Auto Exposure<\/span>/);
    expect(autoExpMatch?.[0]).toContain('disabled=""');
    const autoGainMatch = onHtml.match(/<input[^>]*type="checkbox"[^>]*><span>Auto Sensor Gain<\/span>/);
    expect(autoGainMatch?.[0]).toContain('disabled=""');

    // Match Lock disables Blur-Capped AE toggle and ceiling slider
    const lockedHtml = renderToStaticMarkup(
      createElement(CaptureStreamTab, {
        camera: camOn,
        totalBandwidthKbps: 300,
        bandwidthCapKbps: 4000,
        disabled: true,
        onUpdateConfig: async () => true,
        onOpenCopyDialog: () => {},
      }),
    );
    const lockedToggle = lockedHtml.match(/<input[^>]*name="blur_capped_ae"[^>]*>/);
    expect(lockedToggle?.[0]).toContain('disabled=""');
  });

  it('renders Quarantined badge in Field & Fusion and Match View and wires Clear Quarantine + FMS Video Paused in CameraTuningView, OverviewGrid, and SetupTestingView', () => {
    const okCam = makeCamera({stable_key: 'cam-ok', name: 'Front_Right'});
    const qCam = makeCamera({
      stable_key: 'cam-q',
      name: 'Front_Left',
      quarantined: true,
      quarantine_reason: 'sustained_pose_bias',
      quarantine_residual_m: 0.22,
      quarantine_residual_deg: 6.1,
    });
    const snap = makeSnapshot({
      stream_shed_for_fms: true,
      cameras: [okCam, qCam],
      system_health: {
        os_uptime_s: 3600,
        process_uptime_s: 1200,
        rebooted_recently: false,
        thermal_state: 'Nominal',
        cpu_pct: 24.5,
        process_cpu_pct: 18.4,
        load_avg_1m: 1.45,
        memory_mb: 180,
      },
    });
    snap.fusion = {
      ...snap.fusion,
      fusion_hz: 120.5,
      fusion_compute_us: 48.0,
      capture_to_fusion_ms: 4.3,
      contributing_cameras: ['Front_Right'],
      contributing_camera_keys: ['cam-ok'],
      quarantined_cameras: ['Front_Left'],
      quarantined_camera_keys: ['cam-q'],
      per_camera_poses: [
        {
          stable_key: 'cam-ok',
          name: 'Front_Right',
          valid: true,
          included_in_fusion: true,
          exclude_reason: null,
          pose_2d: {x_m: 2, y_m: 2, yaw_rad: 0},
          pose_3d: {x_m: 2, y_m: 2, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 2,
          pose_trust: 'multi_tag',
          ambiguity_ratio: 0.04,
          reproj_rms_px: 0.2,
          frame_age_ms: 12,
        },
        {
          stable_key: 'cam-q',
          name: 'Front_Left',
          valid: true,
          included_in_fusion: false,
          exclude_reason: 'quarantined',
          pose_2d: {x_m: 2.3, y_m: 2.1, yaw_rad: 0.12},
          pose_3d: {x_m: 2.3, y_m: 2.1, z_m: 0, qw: 1, qx: 0, qy: 0, qz: 0},
          tag_count: 2,
          pose_trust: 'multi_tag',
          ambiguity_ratio: 0.05,
          reproj_rms_px: 0.22,
          frame_age_ms: 14,
        },
      ],
    };

    const store = createVisionStore({initialMode: 'live'});
    store.applySnapshot(snap, 1000);

    // 1. Field & Fusion and Match View both show Quarantined badge
    for (const matchView of [false, true]) {
      const fieldHtml = renderToStaticMarkup(
        createElement(FieldFusionView, {
          matchView,
          snapshot: snap,
          store,
          selectedCameraKey: 'cam-ok',
          selectedTagId: null,
          onSelectCamera: () => {},
          onOpenSetup: () => {},
        }),
      );
      expect(fieldHtml).toContain('Front_Left · Quarantined');
      expect(fieldHtml).toContain('Fusion Rate');
      expect(fieldHtml).toContain('120.5 Hz');
      expect(fieldHtml).toContain('Capture → Fusion');
      expect(fieldHtml).toContain('4.3 ms');
      expect(fieldHtml).toContain('48 µs');
      if (!matchView) {
        expect(fieldHtml).toContain('class="row-fault"');
        expect(fieldHtml).toContain('>Quarantined<');
      } else {
        expect(fieldHtml).toContain('BUMPED MOUNT — QUARANTINED');
      }
    }

    // 2. SetupTestingView renders Process CPU, 1m Load, and FMS Match — Video Paused
    const setupHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: snap,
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
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(setupHtml).toContain('>Process CPU<');
    expect(setupHtml).toContain('18.4%');
    expect(setupHtml).toContain('>1m Load<');
    expect(setupHtml).toContain('1.45');
    expect(setupHtml).toContain('>Fusion Rate<');
    expect(setupHtml).toContain('120.5 Hz');
    expect(setupHtml).toContain('>Capture → Fusion<');
    expect(setupHtml).toContain('4.3 ms');
    expect(setupHtml).toContain('FMS Match — Video Paused (0 fps)');
    expect(setupHtml).toContain('FMS Match Video');
    expect(setupHtml).toContain('Low-BW (4 fps · 320px)');
    expect(setupHtml).toContain('Pause Video (0 fps)');
    expect(setupHtml).toContain('Full Stream');
    const unlockedSelect = setupHtml.match(/<select[^>]*name="fms_stream_policy"[^>]*>/);
    expect(unlockedSelect).not.toBeNull();
    expect(unlockedSelect?.[0]).not.toContain('disabled=""');

    // Match Lock disables the FMS Match Video selector with explanatory tooltip
    const lockedSetupHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: {...snap, match_lock: true},
        transportMode: 'live',
        disabled: true,
        saving: false,
        onSaveConfig: async () => {},
        onExportConfig: async () => {},
        onOpenImport: () => {},
        onRescanCameras: async () => {},
        onUpdateNt4: async () => true,
        onUpdateFusion: async () => {},
        onSetFieldLayout: async () => {},
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    const lockedSelect = lockedSetupHtml.match(/<select[^>]*name="fms_stream_policy"[^>]*>/);
    expect(lockedSelect).not.toBeNull();
    expect(lockedSelect?.[0]).toContain('disabled=""');

    // Low-BW active mode shows FMS Match — Low-BW (4 fps) across Setup, Overview, and CameraTuningView
    const lowBwSnap = {
      ...snap,
      bandwidth_cap_kbps: 5000,
      radio_bandwidth_limit_kbps: 7000,
      fms_stream_policy: 'low_bw' as const,
      fms_stream_mode_active: 'low_bw' as const,
      stream_shed_for_fms: false,
    };
    const lowBwSetupHtml = renderToStaticMarkup(
      createElement(SetupTestingView, {
        snapshot: lowBwSnap,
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
        onSwitchTransport: () => {},
        onTriggerFault: async () => {},
      }),
    );
    expect(lowBwSetupHtml).toContain('FMS Match — Low-BW (4 fps)');

    // 3. OverviewGrid and CameraTuningView show FMS Match — Video Paused, Low-BW, VH-109 7.0 Mbps / 5.0 Mbps tooltip, & Clear Quarantine
    const overviewHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: snap,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(overviewHtml).toContain('FMS Match — Video Paused');
    expect(overviewHtml).toContain('QUARANTINED');

    const lowBwOverviewHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: lowBwSnap,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(lowBwOverviewHtml).toContain('FMS Match — Low-BW (4 fps)');
    expect(lowBwOverviewHtml).toContain('5.0 Mbps');
    expect(lowBwOverviewHtml).toContain('7.0 Mbps VH-109');

    const tuningHtml = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot: snap,
        camera: qCam,
        store,
        disabled: false,
        saving: false,
        overlays: {
          showQuads: true,
          showCornerIndices: false,
          showTagIds: true,
          showRejected: true,
          showObjects: true,
          showDepth: true,
          showCrosshair: false,
        },
        selectedTagId: null,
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
    expect(tuningHtml).toContain('FMS Match — Video Paused');
    expect(tuningHtml).toContain('BUMPED MOUNT — QUARANTINED');
    expect(tuningHtml).toContain('Clear Quarantine');
    expect(tuningHtml).toContain('22.0 cm');
    expect(tuningHtml).toContain('6.1 deg');

    const lowBwTuningHtml = renderToStaticMarkup(
      createElement(CameraTuningView, {
        snapshot: lowBwSnap,
        camera: okCam,
        store,
        disabled: false,
        saving: false,
        overlays: {
          showQuads: true,
          showCornerIndices: false,
          showTagIds: true,
          showRejected: true,
          showObjects: true,
          showDepth: true,
          showCrosshair: false,
        },
        selectedTagId: null,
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
    expect(lowBwTuningHtml).toContain('FMS Match — Low-BW (4 fps)');
    expect(lowBwTuningHtml).toContain('FMS Low-BW (4 fps)');
    expect(lowBwTuningHtml).toContain('5.0 Mbps');
    expect(lowBwTuningHtml).toContain('7.0 Mbps VH-109');
  });

  it('renders Move Config to Live Bus inside Saved cameras offline drawer and Swap USB Ports drawer in OverviewGrid with Match Lock gating', () => {
    expect(formatShortCameraKey('cam-short')).toBe('cam-short');
    expect(formatShortCameraKey('0x21240000af1207601234')).toBe('0x212400…07601234');

    const configuredLive = makeCamera({
      stable_key: '0x142000001111222233',
      name: 'Front_Right',
      persisted_offline: false,
    });
    const unconfiguredLive = makeCamera({
      stable_key: '0x142000009999888877',
      name: 'Arducam_OV9281_New',
      persisted_offline: false,
      extrinsics: null,
      extrinsics_valid: undefined,
      calibrations: {},
      calibrated_for_resolution: false,
    });
    const offlineSaved = makeCamera({
      stable_key: '0x21240000af12076000',
      name: 'Front_Left',
      persisted_offline: true,
      status: 'disconnected',
    });

    // Defaults rebind target to the first unconfigured live camera; falls back to first live camera when all configured.
    expect(pickDefaultRebindTargetKey([configuredLive, unconfiguredLive])).toBe(
      unconfiguredLive.stable_key,
    );
    expect(pickDefaultRebindTargetKey([configuredLive])).toBe(configuredLive.stable_key);
    expect(pickDefaultRebindTargetKey([])).toBe('');

    const store = createVisionStore({initialMode: 'live'});
    const snap = makeSnapshot({
      cameras: [configuredLive, unconfiguredLive, offlineSaved],
    });
    store.applySnapshot(snap, 1000);

    const unlockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: snap,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
        onRebindCamera: async () => null,
      }),
    );

    // Offline drawer includes Move Config to Live Bus, Keep calibrations (checked), Move Config button,
    // and selects the unconfigured live camera by default.
    expect(unlockedHtml).toContain('Saved cameras · 1 offline');
    expect(unlockedHtml).toContain('Move Config to Live Bus');
    expect(unlockedHtml).toContain('Keep calibrations');
    expect(unlockedHtml).toContain('Move Config');
    expect(unlockedHtml).toContain(
      `value="${unconfiguredLive.stable_key}" selected=""`,
    );
    const keepCalCheckbox = unlockedHtml.match(/<input[^>]*name="rebind_keep_calibrations"[^>]*>/);
    expect(keepCalCheckbox?.[0]).toContain('checked=""');
    expect(keepCalCheckbox?.[0]).not.toContain('disabled=""');

    // Swap USB Ports collapsible drawer renders when >= 2 live cameras are connected
    expect(unlockedHtml).toContain('Swap USB Ports · 2 live cameras');
    expect(unlockedHtml).toContain('Camera A');
    expect(unlockedHtml).toContain('Camera B');
    expect(unlockedHtml).toContain('Swap calibrations');
    expect(unlockedHtml).toContain('Swap Configs');

    // Match Lock disables Move Config and Swap Configs controls
    const lockedHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: {...snap, match_lock: true},
        store,
        disabled: true,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
        onRebindCamera: async () => null,
      }),
    );
    const lockedMoveSelect = lockedHtml.match(/<select[^>]*name="rebind_target_key"[^>]*>/);
    const lockedSwapSelect = lockedHtml.match(/<select[^>]*name="swap_source_key"[^>]*>/);
    expect(lockedMoveSelect?.[0]).toContain('disabled=""');
    expect(lockedSwapSelect?.[0]).toContain('disabled=""');
    expect(lockedHtml).toContain('Match Lock is ON — unlock to move saved camera configs.');
    expect(lockedHtml).toContain('Match Lock is ON — unlock to swap live camera USB ports.');

    // With only 1 live camera, Swap USB Ports drawer is omitted while Move Config still renders
    const oneLiveSnap = makeSnapshot({cameras: [configuredLive, offlineSaved]});
    const oneLiveHtml = renderToStaticMarkup(
      createElement(OverviewGrid, {
        snapshot: oneLiveSnap,
        store,
        disabled: false,
        onSelectCamera: () => {},
        onUpdateCameraConfig: async () => {},
        onIdentifyCamera: async () => {},
        onRescanCameras: async () => {},
        onRequestDeleteCamera: () => {},
      }),
    );
    expect(oneLiveHtml).toContain('Move Config to Live Bus');
    expect(oneLiveHtml).not.toContain('Swap USB Ports');
  });
});
